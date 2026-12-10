"""Ablación controlada de la estrategia de balanceo.

Compara, con todo lo demás idéntico, las cuatro formas de tratar el
desbalance de clases de la tarea principal:

  sin_balanceo : entropía cruzada binaria sin ponderar
  pos_weight   : ponderación de la clase positiva por n_neg/n_pos (la empleada)
  oversample   : muestreo con reemplazo y peso inverso a la frecuencia
  doble        : pos_weight Y oversample a la vez (el error del script original)

Diseño reducido y declarado: configuración de derivación II a 250 Hz, que
es la que se usó en la validación externa, con la partición determinista
del proyecto. Se reduce la resolución y el número de canales para que la
ablación sea ejecutable; la comparación entre las cuatro ramas es válida
porque las cuatro comparten exactamente el mismo conjunto, la misma
semilla y la misma receta.

REQUISITO
---------
Esta ablación entrena cuatro redes y por tanto necesita la base
Chapman-Shaoxing descargada y su caché construida. Sin eso no hay nada que
entrenar, y el script se detiene diciéndolo.

    python datos/chapman_shaoxing/descargar.py --verificar
    python scripts/ablacion_balanceo.py --preparar     # construye la caché
    python scripts/ablacion_balanceo.py --epocas 8     # entrena las 4 ramas

En un Apple M2, en CPU, con 8 épocas por rama: unas dos horas. El resultado
ya calculado viaja en el repositorio (`resultados/ablacion_balanceo.json`) y
se puede ver sin entrenar nada:

    python experimentos/08_comparar_balanceo.py --solo-tabla
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from afdet.models import SEResNet1D, MultimodalNet, count_parameters
from afdet.metrics import threshold_metrics

CACHE = REPO / "cache"
PROPIO = CACHE / "ablacion_balanceo"
SENALES = PROPIO / "ii_250.npy"
META = PROPIO / "meta_ii.csv"
#: La caché de la tarea principal, que construye `afdet.data.build_cache`.
CACHE_TAREA = CACHE / "afib_vs_rest__denoised"
HRV = CACHE_TAREA / "hrv_II.npy"
SPLITS = CACHE_TAREA / "splits.json"

SALIDA = REPO / "resultados" / "ablacion_balanceo.json"

SEMILLA = 1
LOTE = 64


class Datos(Dataset):
    def __init__(self, idx, senales, hrv, y, entrenar):
        self.idx, self.s, self.h, self.y = np.asarray(idx), senales, hrv, y
        self.entrenar = entrenar

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        x = np.asarray(self.s[j], dtype=np.float32)[None, :]      # (1, 2500)
        if self.entrenar:
            # Mismo aumento que el proyecto, sin lead_dropout (un solo canal).
            if np.random.rand() < 0.5:
                x = x + np.random.normal(0, 0.02 * x.std(), x.shape).astype(np.float32)
            if np.random.rand() < 0.5:
                x = np.roll(x, np.random.randint(-250, 251), axis=-1)
            if np.random.rand() < 0.5:
                x = x * np.float32(np.random.uniform(0.85, 1.15))
        mu, sd = x.mean(-1, keepdims=True), x.std(-1, keepdims=True)
        x = (x - mu) / (sd + 1e-6)
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(self.h[j]),
                torch.tensor(self.y[j], dtype=torch.float32))


def construir():
    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)
    bb = SEResNet1D(n_leads=1, channels=(64, 128, 192, 256),
                    blocks_per_stage=2, dropout=0.3)
    return MultimodalNet(bb, 13, hrv_hidden=32, dropout=0.3)


@torch.no_grad()
def evaluar(modelo, cargador):
    modelo.eval()
    ys, ps = [], []
    for x, h, y in cargador:
        ps.append(torch.sigmoid(modelo(x, h)).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def correr(estrategia, senales, hrv, y, splits):
    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)

    tr, va, te = splits["train"], splits["val"], splits["test"]
    d_tr = Datos(tr, senales, hrv, y, True)
    d_va = Datos(va, senales, hrv, y, False)
    d_te = Datos(te, senales, hrv, y, False)

    y_tr = y[tr]
    n_pos, n_neg = float(y_tr.sum()), float(len(y_tr) - y_tr.sum())
    pw = n_neg / max(n_pos, 1.0)

    usar_pw = estrategia in ("pos_weight", "doble")
    usar_os = estrategia in ("oversample", "doble")

    if usar_os:
        frec = np.bincount(y_tr.astype(int), minlength=2)
        w = (1.0 / frec)[y_tr.astype(int)]
        muestreador = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                            num_samples=len(y_tr), replacement=True)
        c_tr = DataLoader(d_tr, batch_size=LOTE, sampler=muestreador, drop_last=True)
    else:
        c_tr = DataLoader(d_tr, batch_size=LOTE, shuffle=True, drop_last=True)
    c_va = DataLoader(d_va, batch_size=128)
    c_te = DataLoader(d_te, batch_size=128)

    modelo = construir()
    # Estadisticos de estandarizacion: solo entrenamiento.
    modelo.set_hrv_stats(hrv[tr].mean(0), hrv[tr].std(0))

    crit = (nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw)) if usar_pw
            else nn.BCEWithLogitsLoss())
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=EPOCAS,
                                              steps_per_epoch=len(c_tr), pct_start=0.2)

    mejor = {"auprc": -1}
    historia = []
    for ep in range(1, EPOCAS + 1):
        t0 = time.time()
        modelo.train()
        acum, n = 0.0, 0
        for x, h, yy in c_tr:
            opt.zero_grad(set_to_none=True)
            p = crit(modelo(x, h), yy)
            p.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            opt.step(); sch.step()
            acum += p.item() * len(yy); n += len(yy)
        yv, pv = evaluar(modelo, c_va)
        auprc = average_precision_score(yv, pv)
        auroc = roc_auc_score(yv, pv)
        historia.append({"epoca": ep, "perdida": acum / n, "val_auprc": auprc,
                         "val_auroc": auroc, "s": round(time.time() - t0, 1)})
        print(f"   [{estrategia:11s}] ep {ep:2d}/{EPOCAS}  perdida {acum/n:.4f}  "
              f"val_auprc {auprc:.4f}  val_auroc {auroc:.4f}  ({time.time()-t0:.0f}s)",
              flush=True)
        if auprc > mejor["auprc"]:
            mejor = {"auprc": auprc, "epoca": ep,
                     "estado": {k: v.clone() for k, v in modelo.state_dict().items()}}

    modelo.load_state_dict(mejor["estado"])
    yv, pv = evaluar(modelo, c_va)
    fpr, tpr, umbrales = roc_curve(yv, pv)
    tau = float(umbrales[np.argmax(tpr - fpr)])          # Youden sobre validacion

    yt, pt = evaluar(modelo, c_te)
    m = threshold_metrics(yt, pt, tau)
    m["auroc"] = float(roc_auc_score(yt, pt))
    m["auprc"] = float(average_precision_score(yt, pt))
    m["umbral"] = tau
    m["pos_weight_aplicado"] = pw if usar_pw else 1.0
    m["factor_efectivo"] = (pw if usar_pw else 1.0) * ((n_neg / n_pos) if usar_os else 1.0)
    m["mejor_epoca"] = mejor["epoca"]
    m["val_auprc"] = mejor["auprc"]
    m["historia"] = historia
    # Con umbral fijo de 0,5, que es lo que se usa si nadie lo elige.
    m05 = threshold_metrics(yt, pt, 0.5)
    m["en_0.5"] = {k: m05[k] for k in ("sensitivity", "specificity", "ppv", "f1", "mcc")}
    return m


def preparar() -> None:
    """Construye la caché que esta ablación necesita, a partir de la base.

    Dos piezas: la caché de la tarea principal (señal de 12 derivaciones a
    500 Hz, descriptores de RR y particiones), que es la misma que usa el
    entrenamiento normal, y de ahí la derivación II remuestreada a 250 Hz,
    que es la configuración reducida de esta ablación.
    """
    from scipy.signal import decimate

    from afdet.config import Config
    from afdet.data import build_cache, build_hrv_cache, make_splits

    print("== Preparando la cache")
    cfg = Config(task="afib_vs_rest", signal_source="denoised",
                 leads=("II",), use_hrv=True, seed=SEMILLA)

    print("-> cache de senal (puede tardar varios minutos la primera vez)")
    ruta = build_cache(cfg)
    print(f"   {ruta}")

    print("-> cache de descriptores de RR")
    build_hrv_cache(ruta)

    print("-> particiones deterministas")
    splits = make_splits(cfg)
    (ruta / "splits.json").write_text(
        json.dumps({k: np.asarray(v).tolist() for k, v in splits.items()}))
    for k, v in splits.items():
        print(f"   {k:5s} n={len(v)}")

    print("-> derivacion II a 250 Hz para esta ablacion")
    PROPIO.mkdir(parents=True, exist_ok=True)
    senales = np.load(ruta / "signals.npy", mmap_mode="r")
    meta = pd.read_csv(ruta / "meta.csv")
    idx_ii = 1 if senales.shape[1] == 12 else 0      # orden canonico: I, II, ...
    ii = np.asarray(senales[:, idx_ii, :], dtype=np.float32)
    ii250 = decimate(ii, 2, axis=-1, zero_phase=True).astype(np.float32)
    np.save(SENALES, ii250)
    meta.to_csv(META, index=False)
    print(f"   {SENALES.name}  {ii250.shape}  {ii250.nbytes / 1e6:.0f} MB")
    print(f"   {META.name}     {len(meta)} filas")
    print("\nListo. Ahora: python scripts/ablacion_balanceo.py --epocas 8")


def _faltan() -> list[str]:
    return [str(p.relative_to(REPO)) for p in (SENALES, META, HRV, SPLITS)
            if not p.exists()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preparar", action="store_true",
                    help="construir la cache que la ablacion necesita")
    ap.add_argument("--epocas", type=int, default=8,
                    help="epocas por rama (el resultado publicado usa 8)")
    args = ap.parse_args()
    EPOCAS = args.epocas

    if args.preparar:
        preparar()
        raise SystemExit(0)

    pendientes = _faltan()
    if pendientes:
        print("No puedo entrenar: falta la cache.\n")
        for p in pendientes:
            print(f"  falta  {p}")
        print("\n1. Descargue la base:")
        print("     python datos/chapman_shaoxing/descargar.py")
        print("2. Construya la cache:")
        print("     python scripts/ablacion_balanceo.py --preparar")
        print("\nPara ver el resultado ya calculado, sin entrenar:")
        print("     python experimentos/08_comparar_balanceo.py --solo-tabla")
        raise SystemExit(1)

    senales = np.load(SENALES, mmap_mode="r")
    hrv = np.load(HRV).astype(np.float32)
    meta = pd.read_csv(META)
    y = meta["label"].to_numpy().astype(np.float32)
    splits = {k: np.array(v) for k, v in json.loads(SPLITS.read_text()).items()}

    print(f"registros {len(y)}  positivos {int(y.sum())}  "
          f"prevalencia {y.mean():.4f}")
    for k, v in splits.items():
        print(f"  {k:5s} n={len(v):5d}  positivos={int(y[v].sum()):4d} "
              f"({y[v].mean():.4f})")
    print(f"parametros del modelo: {count_parameters(construir()):,}")
    print(f"epocas por rama: {EPOCAS}\n")

    resultados = {}
    for est in ["sin_balanceo", "pos_weight", "oversample", "doble"]:
        print(f"== {est}")
        resultados[est] = correr(est, senales, hrv, y, splits)
        # Se escribe tras cada rama: una ablacion de dos horas no deberia
        # perderse entera porque la cuarta rama falle.
        SALIDA.parent.mkdir(parents=True, exist_ok=True)
        SALIDA.write_text(json.dumps(resultados, indent=2, default=float))
        r = resultados[est]
        print(f"   -> test: AUROC {r['auroc']:.4f}  AUPRC {r['auprc']:.4f}  "
              f"umbral {r['umbral']:.4f}  sens {r['sensitivity']:.4f}  "
              f"espec {r['specificity']:.4f}  VPP {r['ppv']:.4f}  MCC {r['mcc']:.4f}\n",
              flush=True)

    print("\n=== TABLA ===")
    print(f"{'estrategia':14s} {'factor':>7s} {'umbral':>7s} {'AUROC':>7s} "
          f"{'AUPRC':>7s} {'sens':>7s} {'espec':>7s} {'VPP':>7s} {'MCC':>7s}")
    for k, r in resultados.items():
        print(f"{k:14s} {r['factor_efectivo']:7.2f} {r['umbral']:7.4f} "
              f"{r['auroc']:7.4f} {r['auprc']:7.4f} {r['sensitivity']:7.4f} "
              f"{r['specificity']:7.4f} {r['ppv']:7.4f} {r['mcc']:7.4f}")
