"""Instrumenta el modelo real y produce la tabla capa por capa del documento.

La tabla de 74 filas del Anexo A no se escribio a mano: la escribio este
script, registrando con ganchos de PyTorch lo que ocurre en una pasada hacia
delante real de MultimodalNet(SEResNet1D) con una entrada (1, 12, 5000) y un
vector de 13 descriptores. De cada modulo con parametros anota la forma de
entrada, la forma de salida, sus hiperparametros y su numero de parametros
entrenables, y de la rama convolucional calcula el campo receptivo acumulado.

La diferencia importa: una tabla escrita a mano documenta lo que el autor cree
que construyo; esta documenta lo que construyo.

    python scripts/tabla_arquitectura.py
    python scripts/tabla_arquitectura.py > docs/evidencias/tabla_arquitectura.txt
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from afdet.models import SEResNet1D, MultimodalNet, BaselineCNN, count_parameters

N_HRV = 13


def construir(leads=12):
    bb = SEResNet1D(n_leads=leads, channels=(64, 128, 192, 256),
                    blocks_per_stage=2, dropout=0.3)
    return MultimodalNet(bb, N_HRV, hrv_hidden=32, dropout=0.3)


def recorrer(modelo, leads=12):
    filas = []
    ganchos = []

    def hook(nombre):
        def f(mod, entrada, salida):
            ent = tuple(entrada[0].shape) if isinstance(entrada, tuple) else None
            sal = tuple(salida.shape)
            p = sum(q.numel() for q in mod.parameters(recurse=False) if q.requires_grad)
            filas.append({
                "nombre": nombre,
                "tipo": type(mod).__name__,
                "entrada": ent,
                "salida": sal,
                "params": p,
                "mod": mod,
            })
        return f

    for nombre, mod in modelo.named_modules():
        if len(list(mod.children())) == 0:          # solo hojas
            ganchos.append(mod.register_forward_hook(hook(nombre)))

    modelo.eval()
    with torch.no_grad():
        modelo(torch.zeros(1, leads, 5000), torch.zeros(1, N_HRV))
    for g in ganchos:
        g.remove()
    return filas


def descripcion(f):
    m, t = f["mod"], f["tipo"]
    if t == "Conv1d":
        return (f"k={m.kernel_size[0]}, s={m.stride[0]}, p={m.padding[0]}, "
                f"bias={'si' if m.bias is not None else 'no'}")
    if t == "BatchNorm1d":
        return f"canales={m.num_features}"
    if t == "MaxPool1d":
        return f"k={m.kernel_size}, s={m.stride}, p={m.padding}"
    if t == "Linear":
        return f"{m.in_features} -> {m.out_features}"
    if t == "Dropout":
        return f"p={m.p}"
    return ""


def campo_receptivo(modelo, leads=12):
    """RF acumulado siguiendo la ruta principal de la rama convolucional."""
    rf, salto = 1, 1
    tramos = []

    def aplicar(nombre, k, s):
        nonlocal rf, salto
        rf = rf + (k - 1) * salto
        salto = salto * s
        tramos.append((nombre, k, s, rf, salto))

    # stem
    aplicar("stem.conv", 15, 2)
    aplicar("stem.maxpool", 3, 2)
    # cuatro etapas, dos bloques cada una; la ruta principal son dos conv k=7
    for etapa in range(4):
        for bloque in range(2):
            s1 = 2 if (bloque == 0 and etapa > 0) else 1
            aplicar(f"etapa{etapa + 1}.bloque{bloque + 1}.conv1", 7, s1)
            aplicar(f"etapa{etapa + 1}.bloque{bloque + 1}.conv2", 7, 1)
    return tramos


if __name__ == "__main__":
    for leads, etiqueta in ((12, "doce derivaciones"), (1, "derivacion II")):
        modelo = construir(leads)
        filas = recorrer(modelo, leads)
        total = count_parameters(modelo)
        print(f"\n{'=' * 100}")
        print(f"MultimodalNet / SE-ResNet1D - {etiqueta}  |  parametros entrenables: {total:,}")
        print(f"{'=' * 100}")
        print(f"{'modulo':<42} {'tipo':<13} {'entrada':<18} {'salida':<18} {'params':>10}")
        print("-" * 100)
        for f in filas:
            if f["params"] == 0 and f["tipo"] in ("ReLU", "Sigmoid", "Identity"):
                continue
            e = "x".join(str(v) for v in f["entrada"]) if f["entrada"] else ""
            s = "x".join(str(v) for v in f["salida"])
            print(f"{f['nombre']:<42} {f['tipo']:<13} {e:<18} {s:<18} {f['params']:>10,}")

        # Parametros por sub-bloque
        print("-" * 100)
        grupos = {}
        for n, p in modelo.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("backbone.stem"):
                g = "stem"
            elif n.startswith("backbone.features"):
                g = f"etapa de bloque {int(n.split('.')[2]) // 2 + 1}"
            elif n.startswith("backbone.head"):
                g = "cabeza del backbone (sin usar en MultimodalNet)"
            elif n.startswith("hrv_branch"):
                g = "rama densa de HRV"
            elif n.startswith("head"):
                g = "cabeza de fusion"
            else:
                g = "otros"
            grupos[g] = grupos.get(g, 0) + p.numel()
        for g, v in grupos.items():
            print(f"  {g:<50} {v:>12,}  ({100 * v / total:5.1f} %)")

    print(f"\n{'=' * 100}")
    print("CAMPO RECEPTIVO DE LA RAMA CONVOLUCIONAL (ruta principal)")
    print(f"{'=' * 100}")
    print(f"{'capa':<40} {'k':>3} {'s':>3} {'RF (muestras)':>15} {'salto':>8} {'RF (ms)':>10}")
    print("-" * 100)
    for nombre, k, s, rf, salto in campo_receptivo(construir(12), 12):
        print(f"{nombre:<40} {k:>3} {s:>3} {rf:>15,} {salto:>8} {1000 * rf / 500:>10.1f}")

    # Baseline, para la tabla comparativa
    print(f"\n{'=' * 100}")
    bl = BaselineCNN(n_leads=12, dropout=0.5, dilation=(1, 1, 1))
    print(f"BaselineCNN  |  parametros entrenables: {count_parameters(bl):,}")
    rf, salto = 1, 1
    for nombre, k, s in (("conv1", 15, 1), ("pool1", 2, 2), ("conv2", 11, 1),
                         ("pool2", 2, 2), ("conv3", 7, 1)):
        rf = rf + (k - 1) * salto
        salto *= s
        print(f"  {nombre:<10} k={k:<3} s={s}  RF={rf:>6,} muestras = {1000 * rf / 500:6.1f} ms")
    blh = MultimodalNet(BaselineCNN(n_leads=12, dropout=0.5), N_HRV, hrv_hidden=32, dropout=0.3)
    print(f"BaselineCNN + HRV  |  parametros: {count_parameters(blh):,}")
    bb_solo = SEResNet1D(n_leads=12)
    print(f"SE-ResNet1D sin HRV  |  parametros: {count_parameters(bb_solo):,}")
    bb_ii = SEResNet1D(n_leads=1)
    print(f"SE-ResNet1D sin HRV, derivacion II  |  parametros: {count_parameters(bb_ii):,}")
