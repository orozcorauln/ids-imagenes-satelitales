"""Predicción y métricas de regresión en la escala original del IDS."""

import argparse
import json
from os.path import relpath
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .baseline import construir_predictores
from .dataset import CANALES, CONFIG_PREDETERMINADA, RAIZ, DatasetAGEB, cargar_datos, leer_config, ruta_salida
from .model import construir_modelo, seleccionar_dispositivo


def predecir_cnn(datos, conjunto, ruta, dispositivo, opciones):
    """Restaura una CNN guardada y revierte la estandarización del IDS."""
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    if datos.normalizacion != checkpoint["normalizacion"]:
        raise ValueError("La normalización del checkpoint difiere de la configuración actual.")
    letra = checkpoint["especificacion"]
    dataset = DatasetAGEB(datos, conjunto, letra, checkpoint["tamano_imagen"])
    lotes = DataLoader(dataset, batch_size=opciones["batch_size"],
                       num_workers=opciones["num_workers"], shuffle=False)
    dropout = checkpoint.get("dropout", opciones.get("dropout", 0.0))
    modelo = construir_modelo(letra, preentrenado=False, dropout=dropout)
    modelo.load_state_dict(checkpoint["estado_modelo"])
    modelo.to(dispositivo).eval()
    with torch.inference_mode():
        predicciones = [
            modelo(imagen.to(dispositivo)).squeeze(1).cpu().numpy()
            for imagen, _, _ in lotes
        ]
    stats = datos.normalizacion["ids"]
    ids_original = np.concatenate(predicciones).astype(np.float64) * stats["std"] + stats["media"]
    return dataset.tabla, ids_original, f"CNN-{letra}"


def predecir_rf(datos, conjunto, ruta):
    """Aplica un bosque guardado previamente a la partición seleccionada."""
    import joblib

    # joblib se reserva para artefactos de confianza generados por baseline.py.
    checkpoint = joblib.load(ruta)
    letra = checkpoint["especificacion"]
    x, tabla = construir_predictores(datos, conjunto, letra)
    return tabla, checkpoint["modelo"].predict(x), f"RF-{letra}"


def calcular_metricas(observado, predicho):
    """Calcula las métricas en unidades originales con error predicho menos observado."""
    observado = np.asarray(observado, dtype=np.float64)
    predicho = np.asarray(predicho, dtype=np.float64)
    if (
        observado.ndim != 1
        or observado.shape != predicho.shape
        or observado.size == 0
        or not np.isfinite(observado).all()
        or not np.isfinite(predicho).all()
    ):
        raise ValueError("Las métricas requieren pares finitos de IDS observado y predicho.")
    error = predicho - observado
    mse = float(np.mean(error**2))
    varianza = float(np.var(observado))
    return {
        "n": observado.size,
        "r2": 1 - mse / varianza if observado.size >= 2 and varianza > 0 else None,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(mse)),
        "sesgo": float(np.mean(error)),
        "std_error": float(np.std(error, ddof=0)),
        "std_error_absoluto": float(np.std(np.abs(error), ddof=0)),
    }


def resumir(predicciones):
    """Genera una fila global y una fila por estrato y alcaldía para cada modelo."""
    filas = []
    for modelo, grupo in predicciones.groupby("modelo", sort=False):
        conjunto = grupo["conjunto"].iloc[0]
        for nivel in ("global", "e_idsm", "clave_alcaldia"):
            grupos = [("total", grupo)] if nivel == "global" else grupo.groupby(nivel, dropna=False)
            for clave, filas_grupo in grupos:
                filas.append({
                    "modelo": modelo,
                    "conjunto": conjunto,
                    "nivel": nivel,
                    "grupo": clave,
                    **calcular_metricas(filas_grupo["idsm"], filas_grupo["idsm_predicho"]),
                })
    return pd.DataFrame(filas)


def comparar_hipotesis(metricas):
    """Devuelve las diferencias de R² y el sentido observado de cada hipótesis."""
    globales = pd.to_numeric(
        metricas.loc[metricas["nivel"].eq("global")].set_index("modelo")["r2"]
    )
    a, b, c = (globales[f"CNN-{letra}"] for letra in CANALES)
    diferencias = {
        "H1": b - a,
        "H2": c - b,
        "H3": (c - b) - (b - a),
        **{f"H4-{letra}": globales[f"CNN-{letra}"] - globales[f"RF-{letra}"]
           for letra in CANALES if f"RF-{letra}" in globales},
    }
    return pd.DataFrame([
        {"hipotesis": nombre, "diferencia_r2": diferencia,
         "superior": bool(diferencia > 0) if pd.notna(diferencia) else None}
        for nombre, diferencia in diferencias.items()
    ])


def evaluar(config, conjunto, dispositivo, modelos, salida, *, solo_cnn=False, modelos_rf=None):
    """Evalúa los artefactos sobre las mismas claves del manifiesto."""
    if salida.exists():
        raise FileExistsError(salida)
    rutas_cnn = {letra: modelos / f"CNN-{letra}" / "mejor_global.pt" for letra in CANALES}
    directorio_rf = modelos if modelos_rf is None else modelos_rf
    rutas_rf = {} if solo_cnn else {letra: directorio_rf / f"RF-{letra}.joblib" for letra in CANALES}
    faltantes = [str(ruta) for ruta in (*rutas_cnn.values(), *rutas_rf.values()) if not ruta.is_file()]
    if faltantes:
        raise FileNotFoundError("Faltan artefactos: " + ", ".join(faltantes))

    datos = cargar_datos(config)
    observaciones = datos.conjunto(conjunto)[["CVEGEO", "conjunto", "e_idsm", "clave_alcaldia", "idsm"]]
    resultados = []
    for familia, rutas in (("CNN", rutas_cnn), ("RF", rutas_rf)):
        for letra, ruta in rutas.items():
            if familia == "CNN":
                tabla, predicho, modelo = predecir_cnn(datos, conjunto, ruta, dispositivo, config["cnn"])
            else:
                tabla, predicho, modelo = predecir_rf(datos, conjunto, ruta)
            if modelo != f"{familia}-{letra}":
                raise ValueError(f"El artefacto {ruta} contiene una especificación inesperada.")
            if not np.array_equal(tabla["CVEGEO"], observaciones["CVEGEO"]):
                raise ValueError(f"{modelo} devolvió AGEB distintas a las esperadas.")
            resultados.append(observaciones.assign(
                modelo=modelo, idsm_predicho=predicho, error=predicho - observaciones["idsm"]
            ))
    predicciones = pd.concat(resultados, ignore_index=True)
    metricas = resumir(predicciones)
    comparaciones = comparar_hipotesis(metricas)
    salida.mkdir(parents=True, exist_ok=False)
    predicciones.to_csv(salida / "predicciones.csv", index=False)
    metricas.to_csv(salida / "metricas.csv", index=False)
    comparaciones.to_csv(salida / "hipotesis.csv", index=False)
    (salida / "evaluacion.json").write_text(
        json.dumps({"conjunto": conjunto, "configuracion": config,
                    "artefactos": [Path(relpath(r, RAIZ)).as_posix()
                                   for r in (*rutas_cnn.values(), *rutas_rf.values())]},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(metricas.loc[metricas["nivel"].eq("global")].to_string(index=False))


def resumir_regularizacion(config):
    """Lee el mejor MSE de validación de cada registro de etapas de E0–E4."""
    ejecuciones = ("ids2020_v2", "ids2020_e1", "ids2020_e2", "ids2020_e3", "ids2020_e4")
    filas = []
    for numero, ejecucion in enumerate(ejecuciones):
        logs = ruta_salida(config, "logs", ejecucion)
        for letra in CANALES:
            modelo = f"CNN-{letra}"
            ruta = logs / modelo / "etapas.csv"
            fila = {
                "experimento": f"E{numero}", "ejecucion": ejecucion, "modelo": modelo,
                "estado": "pendiente", "mejor_mse_validacion": None, "etapa": None, "epoca": None,
            }
            if ruta.is_file():
                etapas = pd.read_csv(ruta)
                if etapas["etapa"].tolist() == [1, 2, 3]:
                    mejor = etapas.loc[etapas["mejor_mse_validacion"].idxmin()]
                    fila.update(
                        estado="completo", mejor_mse_validacion=mejor["mejor_mse_validacion"],
                        etapa=int(mejor["etapa"]), epoca=int(mejor["mejor_epoca"]),
                    )
                else:
                    fila["estado"] = "incompleto"
            filas.append(fila)
    return pd.DataFrame(filas).astype({"etapa": "Int64", "epoca": "Int64"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PREDETERMINADA)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--conjunto", choices=("validacion", "prueba"))
    modo.add_argument("--resumen-regularizacion", action="store_true",
                      help="Emite a stdout un CSV de MSE de validación de E0–E4.")
    parser.add_argument("--dispositivo", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--ejecucion", help="Identificador común para los seis modelos.")
    bosques = parser.add_mutually_exclusive_group()
    bosques.add_argument("--solo-cnn", action="store_true", help="Evalúa CNN-A, CNN-B y CNN-C.")
    bosques.add_argument("--referencia-rf", metavar="EJECUCION",
                         help="Lee los Random Forest de otra ejecución, por ejemplo ids2020_v1.")
    args = parser.parse_args()
    config = leer_config(args.config)
    if args.resumen_regularizacion:
        print(resumir_regularizacion(config).to_csv(index=False), end="")
        return
    modelos = ruta_salida(config, "modelos", args.ejecucion)
    modelos_rf = ruta_salida(config, "modelos", args.referencia_rf) if args.referencia_rf else None
    salida = ruta_salida(config, "metricas", args.ejecucion) / args.conjunto
    try:
        evaluar(config, args.conjunto, seleccionar_dispositivo(args.dispositivo), modelos, salida,
                solo_cnn=args.solo_cnn, modelos_rf=modelos_rf)
    except ModuleNotFoundError as error:
        if error.name not in {"sklearn", "joblib"}:
            raise
        parser.exit(1, "La evaluación de los bosques requiere scikit-learn y joblib.\n")


if __name__ == "__main__":
    main()
