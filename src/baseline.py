"""Líneas base Random Forest con medias de los chips originales de 40 × 40."""

import argparse
import json
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import (
    BANDAS_ORIGINALES, CANALES, CONFIG_PREDETERMINADA, VIIRS,
    cargar_datos, indices_bandas, leer_config, ruta_salida,
)


def construir_predictores(datos, conjunto, especificacion):
    """Usa exactamente las AGEB del manifiesto y mantiene las unidades originales."""
    tabla = datos.conjunto(conjunto)
    indices = indices_bandas(especificacion)
    chips = datos.chips[tabla["indice_chip"].to_numpy()[:, None], indices]
    medias = chips.mean(axis=(2, 3), dtype=np.float64)
    predictores = pd.DataFrame(medias, columns=[BANDAS_ORIGINALES[i] for i in indices])
    if especificacion == "C":
        predictores[VIIRS] = tabla[VIIRS]
    return predictores, tabla


def entrenar(config, especificaciones, salida, logs, parametros):
    """Ajusta los bosques solo con las AGEB de entrenamiento."""
    from joblib import dump
    from sklearn import __version__ as version_sklearn
    from sklearn.ensemble import RandomForestRegressor

    datos = cargar_datos(config)
    salida.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    archivos = [(letra, salida / f"RF-{letra}.joblib", logs / f"RF-{letra}.json")
                for letra in especificaciones]
    for _, ruta, registro in archivos:
        for archivo in (ruta, registro):
            if archivo.exists():
                raise FileExistsError(archivo)
    for letra, ruta, registro in archivos:
        inicio = perf_counter()
        x, tabla = construir_predictores(datos, "entrenamiento", letra)
        modelo = RandomForestRegressor(**parametros)
        modelo.fit(x, tabla["idsm"])
        metadata = {
            "especificacion": letra,
            "configuracion": config,
            "predictores": list(x.columns),
            "segundos": perf_counter() - inicio,
            "version_sklearn": version_sklearn,
        }
        with ruta.open("xb") as archivo:
            dump({**metadata, "modelo": modelo}, archivo)
        with registro.open("x", encoding="utf-8") as archivo:
            json.dump(metadata, archivo, ensure_ascii=False, indent=2)
        print(f"RF-{letra} guardado en {ruta}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PREDETERMINADA)
    parser.add_argument("--modelo", choices=(*CANALES, "todos"), default="todos")
    parser.add_argument("--ejecucion", help="Identificador común para los seis modelos.")
    args = parser.parse_args()
    config = leer_config(args.config)
    parametros = config.get("random_forest")
    if not isinstance(parametros, dict) or not parametros:
        parser.error("Define los hiperparámetros acordados en random_forest antes de entrenar.")
    salida = ruta_salida(config, "modelos", args.ejecucion)
    logs = ruta_salida(config, "logs", args.ejecucion)
    try:
        entrenar(config, CANALES if args.modelo == "todos" else (args.modelo,), salida, logs, parametros)
    except ModuleNotFoundError as error:
        if error.name not in {"sklearn", "joblib"}:
            raise
        parser.exit(1, "Random Forest requiere scikit-learn y su dependencia joblib.\n")


if __name__ == "__main__":
    main()
