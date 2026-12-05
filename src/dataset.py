"""Integración de los insumos y transformaciones para las CNN."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import interpolate
from torch.utils.data import Dataset, get_worker_info

RAIZ = Path(__file__).resolve().parents[1]
CONFIG_PREDETERMINADA = RAIZ / "configs/experimento_2020.json"
BANDAS_ORIGINALES = ("blue", "green", "red", "nir", "swir1", "swir2")
BANDAS_RGB = ("red", "green", "blue", "nir", "swir1", "swir2")
CANALES = {"A": 3, "B": 6, "C": 7}
VIIRS = "radiancia_mediana_ponderada"
GIROS_AUMENTO = (0, 1, 2, 3)
PROB_REFLEXION = 0.5


def ruta_salida(config, tipo, ejecucion=None):
    """Construye la ruta de una ejecución dentro de la estructura del repositorio."""
    nombre = ejecucion or config["ejecucion"]
    if nombre in {"", ".", ".."} or Path(nombre).name != nombre:
        raise ValueError("La ejecución debe ser un único nombre de directorio.")
    return RAIZ / config["salidas"][tipo] / nombre


def leer_config(ruta):
    """Lee la configuración. Las rutas internas son relativas al repositorio."""
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


@dataclass
class Datos:
    tabla: pd.DataFrame
    chips: np.ndarray
    normalizacion: dict

    def conjunto(self, nombre):
        return self.tabla.loc[self.tabla["conjunto"].eq(nombre)].reset_index(drop=True)


def cargar_datos(config):
    """Comprueba las claves e índices antes de excluir el amortiguamiento."""
    rutas = config["datos"]
    base = pd.read_parquet(
        RAIZ / rutas["base"],
        columns=["CVEGEO", "indice_chip", "idsm", "e_idsm", VIIRS, "elegible_modelado"],
    )
    manifiesto = pd.read_parquet(RAIZ / rutas["particiones"])
    with np.load(RAIZ / rutas["chips"], allow_pickle=False) as archivo:
        chips = archivo["chips_procesados"]
        claves = archivo["cvegeo"]
        bandas = tuple(archivo["bandas"])
    if (
        claves.ndim != 1
        or chips.shape != (len(claves), 6, 40, 40)
        or bandas != BANDAS_ORIGINALES
        or not np.isfinite(chips).all()
    ):
        raise ValueError("Dimensiones, bandas o valores inválidos en los chips procesados.")
    for tabla in (base, manifiesto):
        indices = tabla["indice_chip"]
        if (
            tabla["CVEGEO"].isna().any()
            or not tabla["CVEGEO"].is_unique
            or not pd.api.types.is_integer_dtype(indices)
            or indices.isna().any()
            or not indices.between(0, len(claves) - 1).all()
            or not indices.is_unique
            or not np.array_equal(claves[indices.to_numpy(dtype=int)], tabla["CVEGEO"].to_numpy())
        ):
            raise ValueError("Las claves CVEGEO y los índices no corresponden al NPZ.")
    if len(base) != len(claves):
        raise ValueError("La base maestra debe cubrir todos los chips.")
    elegibles = base.loc[base["elegible_modelado"]]
    if set(manifiesto["CVEGEO"]) != set(elegibles["CVEGEO"]):
        raise ValueError("El manifiesto debe cubrir todas las AGEB elegibles.")
    if not (
        manifiesto["tamano_bloque_m"].eq(rutas["tamano_bloque_m"]).all()
        and manifiesto["semilla"].eq(rutas["semilla_particion"]).all()
        and manifiesto["conjunto"].isin(rutas["conteos"]).all()
        and pd.api.types.is_bool_dtype(manifiesto["excluido_amortiguamiento"])
        and manifiesto["excluido_amortiguamiento"].notna().all()
    ):
        raise ValueError("Los metadatos del manifiesto no corresponden al experimento.")
    tabla = manifiesto.loc[~manifiesto["excluido_amortiguamiento"]].merge(
        elegibles, on=["CVEGEO", "indice_chip"], validate="one_to_one"
    )
    if tabla["conjunto"].value_counts().to_dict() != rutas["conteos"]:
        raise ValueError("Los tamaños de las particiones difieren de los esperados.")
    if not np.isfinite(tabla[["idsm", VIIRS]].to_numpy()).all():
        raise ValueError("El IDS y la radiancia de las AGEB incluidas deben ser finitos.")
    if not tabla["CVEGEO"].str.fullmatch(r"09[0-9]{10}[0-9A-Z]").all():
        raise ValueError("Se esperaban claves AGEB de la Ciudad de México.")
    tabla["clave_alcaldia"] = tabla["CVEGEO"].str[:5]
    stats = leer_config(RAIZ / rutas["normalizacion"])
    if (
        stats["metodo"] != "z_score"
        or stats["ddof"] != 0
        or stats["n_ageb_train"] != rutas["conteos"]["entrenamiento"]
        or stats["tamano_bloque_m"] != rutas["tamano_bloque_m"]
        or stats["semilla_particion"] != rutas["semilla_particion"]
    ):
        raise ValueError("Las estadísticas no corresponden a la partición de entrenamiento.")
    for resumen in [*(stats["bandas"][b] for b in BANDAS_RGB), stats["viirs"], stats["ids"]]:
        if not np.isfinite([resumen["media"], resumen["std"]]).all() or resumen["std"] <= 0:
            raise ValueError("Las estadísticas de normalización deben ser finitas y tener std positiva.")
    return Datos(tabla, chips, stats)


def indices_bandas(especificacion):
    bandas = BANDAS_RGB[:min(CANALES[especificacion], len(BANDAS_RGB))]
    return [BANDAS_ORIGINALES.index(banda) for banda in bandas]


class DatasetAGEB(Dataset):
    """Devuelve un chip CHW, un IDS estandarizado de forma (1,) y su CVEGEO."""

    def __init__(self, datos, conjunto, especificacion, tamano, *, semilla_aumento=None):
        self.tabla = datos.conjunto(conjunto)
        self.chips = datos.chips
        self.indices = indices_bandas(especificacion)
        self.tamano = tamano
        self.usar_viirs = especificacion == "C"
        self.semilla_aumento = semilla_aumento if conjunto == "entrenamiento" else None
        self.generador_aumento = None
        stats = datos.normalizacion
        bandas = [stats["bandas"][BANDAS_ORIGINALES[i]] for i in self.indices]
        self.media = torch.tensor([b["media"] for b in bandas], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor([b["std"] for b in bandas], dtype=torch.float32)[:, None, None]
        self.ids = stats["ids"]
        self.viirs = stats["viirs"]

    def __len__(self):
        return len(self.tabla)

    def aumentar(self, imagen):
        """Permuta las posiciones espaciales con la misma geometría en todos los canales."""
        if self.generador_aumento is None:
            worker = get_worker_info()
            semilla = self.semilla_aumento if worker is None else worker.seed
            self.generador_aumento = torch.Generator().manual_seed(semilla)
        generador = self.generador_aumento
        giros = GIROS_AUMENTO[torch.randint(len(GIROS_AUMENTO), (), generator=generador).item()]
        reflexiones = torch.rand(2, generator=generador) < PROB_REFLEXION
        imagen = torch.rot90(imagen, giros, dims=(-2, -1))
        ejes = tuple(eje for eje, reflejar in zip((-1, -2), reflexiones) if reflejar)
        return torch.flip(imagen, ejes) if ejes else imagen

    def __getitem__(self, indice):
        fila = self.tabla.iloc[indice]
        imagen = torch.from_numpy(self.chips[fila["indice_chip"], self.indices]).float()
        imagen = (imagen - self.media) / self.std
        imagen = interpolate(
            imagen.unsqueeze(0), size=(self.tamano, self.tamano),
            mode="bilinear", align_corners=False,
        ).squeeze(0)
        if self.usar_viirs:
            radiancia = (fila[VIIRS] - self.viirs["media"]) / self.viirs["std"]
            imagen = torch.cat((imagen, imagen.new_full((1, self.tamano, self.tamano), radiancia)))
        if self.semilla_aumento is not None:
            imagen = self.aumentar(imagen)
        objetivo = (fila["idsm"] - self.ids["media"]) / self.ids["std"]
        return imagen, torch.tensor([objetivo], dtype=torch.float32), fila["CVEGEO"]
