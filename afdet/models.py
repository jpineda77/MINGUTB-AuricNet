"""Arquitecturas. Todas reciben (B, 12, T) y devuelven un logit por registro.

Se devuelve el logit y no la probabilidad a proposito: `BCEWithLogitsLoss`
combina sigmoide y entropia cruzada en una sola operacion estable, mientras que
aplicar `sigmoid` y despues log satura y pierde gradiente con logits grandes.
La probabilidad se obtiene con `torch.sigmoid` en evaluacion.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config, N_LEADS


# --------------------------------------------------------------------------
# Baseline: port fiel del modelo Keras del trabajo original
# --------------------------------------------------------------------------

class BaselineCNN(nn.Module):
    """Reproduce la CNN de `CODIGO FA MAESTRIA.py` para poder comparar.

    Misma profundidad, mismos kernels (15/11/7), mismos anchos (64/128/256),
    global average pooling y una densa de 64 con dropout 0.5. Se conserva tal
    cual para que la mejora que aporte la arquitectura nueva sea atribuible a
    la arquitectura y no a un cambio de receta de entrenamiento.

    `dilation` reproduce la variante propuesta en la revision del asesor
    (`dilation_rate` 2 y 4 en los dos primeros bloques). Dilatar amplia el
    campo receptivo sin añadir parametros ni reducir la resolucion, que es
    justo lo que le falta a esta red para abarcar varios ciclos RR seguidos.
    Se deja como opcion, no por defecto, para que la comparacion contra el
    script original siga siendo limpia.
    """

    feature_dim = 256

    def __init__(self, n_leads: int = N_LEADS, dropout: float = 0.5,
                 dilation: tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        d1, d2, d3 = dilation
        self.features = nn.Sequential(
            # padding = dilation * (kernel - 1) / 2 conserva la longitud.
            nn.Conv1d(n_leads, 64, kernel_size=15, padding=7 * d1, dilation=d1),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=11, padding=5 * d2, dilation=d2),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=7, padding=3 * d3, dilation=d3),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x: torch.Tensor, hrv: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.forward_features(x)).squeeze(-1)


# --------------------------------------------------------------------------
# SE-ResNet 1D
# --------------------------------------------------------------------------

class SqueezeExcite(nn.Module):
    """Recalibra la importancia de cada canal segun el contexto global.

    En un ECG de 12 derivaciones no todas aportan lo mismo para distinguir
    flutter de fibrilacion: las ondas F en dientes de sierra del flutter se ven
    sobre todo en II, III, aVF y V1. El bloque aprende a ponderar los canales
    en lugar de tratarlos por igual.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)              # (B, C)
        w = self.fc(w).unsqueeze(-1)    # (B, C, 1)
        return x * w


class ResidualBlock(nn.Module):
    """Bloque residual pre-activacion con SE.

    La conexion residual permite apilar mas capas sin degradar el gradiente,
    que es lo que limita a la CNN baseline: con solo tres bloques su campo
    receptivo no llega a cubrir varios ciclos RR consecutivos, y la
    irregularidad del intervalo RR es precisamente el rasgo que separa la
    fibrilacion (RR irregularmente irregular) del flutter (RR regular, o
    regularmente irregular con conduccion variable).
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7,
                 stride: int = 1, dropout: float = 0.3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SqueezeExcite(out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)

        self.shortcut: nn.Module
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        z = self.act(self.bn1(self.conv1(x)))
        z = self.drop(z)
        z = self.bn2(self.conv2(z))
        z = self.se(z)
        return self.act(z + identity)


class SEResNet1D(nn.Module):
    """Red residual 1D con atencion de canal, para señal de 12 derivaciones."""

    def __init__(self, n_leads: int = N_LEADS,
                 channels: tuple[int, ...] = (64, 128, 192, 256),
                 blocks_per_stage: int = 2, dropout: float = 0.3):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, channels[0], kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(channels[0]), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        stages: list[nn.Module] = []
        in_ch = channels[0]
        for stage_i, out_ch in enumerate(channels):
            for block_i in range(blocks_per_stage):
                # Se reduce la resolucion temporal al entrar en cada etapa
                # (menos en la primera, que ya viene reducida por el stem).
                stride = 2 if (block_i == 0 and stage_i > 0) else 1
                stages.append(ResidualBlock(in_ch, out_ch, stride=stride, dropout=dropout))
                in_ch = out_ch
        self.features = nn.Sequential(*stages)

        # Promedio y maximo concatenados: el promedio recoge el comportamiento
        # sostenido del ritmo y el maximo la evidencia puntual mas fuerte.
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.feature_dim = in_ch * 2
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(self.stem(x))
        return torch.cat([self.avg_pool(z).flatten(1), self.max_pool(z).flatten(1)], dim=1)

    def forward(self, x: torch.Tensor, hrv: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.forward_features(x)).squeeze(-1)


# --------------------------------------------------------------------------
# Modelo multimodal: señal + variabilidad del RR
# --------------------------------------------------------------------------

class MultimodalNet(nn.Module):
    """Combina una rama convolucional sobre la señal con una rama densa sobre
    las features de variabilidad del RR.

    Recoge la propuesta del asesor, con tres cambios respecto a su version:

    1. La rama convolucional es el backbone completo, no una sola capa. En su
       codigo el modelo multimodal reducia la CNN a un unico `Conv1D` antes del
       pooling, de modo que la comparacion contra la CNN de tres bloques medía
       a la vez el efecto del HRV y el de haber recortado la red; con eso no se
       puede atribuir la diferencia a la fusion.
    2. Las features de HRV se estandarizan dentro del modelo. Sin estandarizar,
       `rr_medio` (~650) y `pnn50` (~0,7) entran a la misma capa densa con tres
       ordenes de magnitud de diferencia: la inicializacion estandar hace que
       la primera domine el gradiente y la segunda no se aprenda, y `pnn50` es
       precisamente la feature mas discriminativa (d de Cohen = 1,21).
    3. La media y la desviacion se calculan **solo sobre entrenamiento** y
       viajan como buffers dentro del checkpoint, asi que en despliegue se
       aplican solas y no hay forma de que se filtren estadisticos del test.
    """

    def __init__(self, backbone: nn.Module, n_hrv: int,
                 hrv_hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.backbone = backbone
        self.n_hrv = n_hrv

        self.register_buffer("hrv_mean", torch.zeros(n_hrv))
        self.register_buffer("hrv_std", torch.ones(n_hrv))

        self.hrv_branch = nn.Sequential(
            nn.Linear(n_hrv, hrv_hidden), nn.BatchNorm1d(hrv_hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hrv_hidden, hrv_hidden), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(backbone.feature_dim + hrv_hidden, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def set_hrv_stats(self, mean, std) -> None:
        """Fija los estadisticos de estandarizacion. Solo con datos de entrenamiento."""
        self.hrv_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        # El minimo evita dividir por cero en features casi constantes.
        self.hrv_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def forward(self, x: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        z_sig = self.backbone.forward_features(x)
        z_hrv = self.hrv_branch((hrv - self.hrv_mean) / self.hrv_std)
        return self.head(torch.cat([z_sig, z_hrv], dim=1)).squeeze(-1)


# --------------------------------------------------------------------------

def build_backbone(cfg: Config) -> nn.Module:
    if cfg.model == "baseline_cnn":
        return BaselineCNN(n_leads=cfg.n_leads, dropout=max(cfg.dropout, 0.5),
                           dilation=tuple(cfg.baseline_dilation))
    if cfg.model == "se_resnet1d":
        return SEResNet1D(
            n_leads=cfg.n_leads,
            channels=tuple(cfg.resnet_channels),
            blocks_per_stage=cfg.resnet_blocks_per_stage,
            dropout=cfg.dropout,
        )
    raise ValueError(f"modelo desconocido: {cfg.model!r}")


def build_model(cfg: Config) -> nn.Module:
    backbone = build_backbone(cfg)
    if not cfg.use_hrv:
        return backbone
    from .features import N_FEATURES
    return MultimodalNet(backbone, N_FEATURES,
                         hrv_hidden=cfg.hrv_hidden, dropout=cfg.dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
