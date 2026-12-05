"""ResNet18 y ajuste fino por etapas según el notebook de arquitectura."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .dataset import CANALES


def inicializar_pesos_conv1(pesos_rgb, n_canales):
    """Aplica la inicialización same-scaled de Yeh et al. (2020)."""
    if n_canales < 3:
        raise ValueError("Se requieren al menos tres canales.")
    if n_canales == 3:
        return pesos_rgb.clone()
    promedio = pesos_rgb.mean(dim=1, keepdim=True)
    adicionales = promedio.repeat(1, n_canales - 3, 1, 1)
    return torch.cat([pesos_rgb, adicionales], dim=1) * (3 / n_canales)


class RegresionConDropout(nn.Linear):
    """Aplica dropout antes de la proyección y conserva las claves de una capa lineal."""

    def __init__(self, entradas, probabilidad):
        super().__init__(entradas, 1)
        self.dropout = nn.Dropout(p=probabilidad)

    def forward(self, entradas):
        return super().forward(self.dropout(entradas))


def construir_modelo(especificacion, semilla=42, preentrenado=True, *, dropout=0.0):
    """Inicializa la misma cabeza en A, B y C con un estado aleatorio aislado."""
    canales = CANALES[especificacion]
    pesos = ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None
    modelo = resnet18(weights=pesos)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(semilla)
        entradas = modelo.fc.in_features
        modelo.fc = RegresionConDropout(entradas, dropout) if dropout else nn.Linear(entradas, 1)
    if canales != 3:
        original = modelo.conv1
        nueva = nn.Conv2d(
            canales, original.out_channels, original.kernel_size,
            stride=original.stride, padding=original.padding, bias=False,
        )
        with torch.no_grad():
            nueva.weight.copy_(inicializar_pesos_conv1(original.weight, canales))
        modelo.conv1 = nueva
    return modelo


def configurar_transferencia(modelo, etapa):
    """Fija los únicos bloques entrenables de la etapa activa."""
    if etapa == 3:
        modelo.requires_grad_(True)
        return
    capas = {1: ("conv1", "bn1", "layer1", "layer2", "fc"), 2: ("layer4", "fc")}
    modelo.requires_grad_(False)
    for nombre in capas[etapa]:
        getattr(modelo, nombre).requires_grad_(True)


def configurar_modo_entrenamiento(modelo):
    """Mantiene fijas las estadísticas de las capas BatchNorm congeladas."""
    modelo.train()
    for capa in modelo.modules():
        if isinstance(capa, nn.BatchNorm2d) and not any(p.requires_grad for p in capa.parameters()):
            capa.eval()


def construir_optimizador(modelo, tasas, weight_decay):
    base = [p for n, p in modelo.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    return torch.optim.AdamW(
        [{"params": base, "lr": tasas["base"]},
         {"params": modelo.fc.parameters(), "lr": tasas["cabeza"]}],
        weight_decay=weight_decay,
    )


def seleccionar_dispositivo(nombre):
    if nombre == "auto":
        nombre = "mps" if torch.backends.mps.is_available() else "cpu"
    if nombre == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS no está disponible. Usa --dispositivo cpu.")
    return torch.device(nombre)
