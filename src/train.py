"""Entrena una CNN por etapas y selecciona checkpoints por MSE de validación."""

import argparse
import csv
import json
import math
import random
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import (
    CANALES, CONFIG_PREDETERMINADA, GIROS_AUMENTO, PROB_REFLEXION,
    DatasetAGEB, cargar_datos, leer_config, ruta_salida,
)
from .model import (
    configurar_modo_entrenamiento,
    configurar_transferencia,
    construir_modelo,
    construir_optimizador,
    seleccionar_dispositivo,
)


def recorrer_lotes(modelo, cargador, dispositivo, optimizador=None, limite=None):
    """Devuelve la MSE ponderada por observación y el número de lotes."""
    entrenar = optimizador is not None
    if entrenar:
        configurar_modo_entrenamiento(modelo)
    else:
        modelo.eval()
    criterio = nn.MSELoss()
    suma, n, lotes = 0.0, 0, 0
    with torch.set_grad_enabled(entrenar):
        for imagenes, objetivo, _ in islice(cargador, limite):
            imagenes, objetivo = imagenes.to(dispositivo), objetivo.to(dispositivo)
            if entrenar:
                optimizador.zero_grad(set_to_none=True)
            prediccion = modelo(imagenes)
            if prediccion.shape != objetivo.shape:
                raise ValueError(f"Formas incompatibles: {prediccion.shape} y {objetivo.shape}.")
            perdida = criterio(prediccion, objetivo)
            valor = perdida.item()
            if not math.isfinite(valor):
                raise ValueError("Se obtuvo una pérdida no finita.")
            if entrenar:
                perdida.backward()
                optimizador.step()
            suma += valor * len(objetivo)
            n += len(objetivo)
            lotes += 1
    if n == 0:
        raise ValueError("Se necesita al menos una observación por época.")
    return suma / n, lotes


def guardar_checkpoint(ruta, checkpoint):
    """Publica el checkpoint completo mediante un reemplazo en el mismo directorio."""
    temporal = ruta.with_suffix(".tmp")
    torch.save(checkpoint, temporal)
    temporal.replace(ruta)


def ejecutar_piloto(modelo, cargadores, dispositivo, opciones):
    """Cronometra entrenamiento y validación en cada etapa obligatoria."""
    limites = opciones["lotes_piloto"]
    for etapa in (1, 2):
        inicio_etapa = perf_counter()
        configurar_transferencia(modelo, etapa)
        optimizador = construir_optimizador(
            modelo, opciones["tasas"][str(etapa)], opciones["weight_decay"]
        )
        for conjunto, cargador, opt in zip(
            ("entrenamiento", "validacion"), cargadores, (optimizador, None)
        ):
            inicio = perf_counter()
            mse, lotes = recorrer_lotes(modelo, cargador, dispositivo, opt, limites[conjunto])
            if dispositivo.type == "mps":
                torch.mps.synchronize()
            segundos = perf_counter() - inicio
            print(f"Piloto | etapa {etapa} | {conjunto} | {lotes} lotes | MSE {mse:.6f} | "
                  f"{segundos:.3f} s en total | {segundos / lotes:.3f} s/lote", flush=True)
        print(f"Piloto | etapa {etapa} | tiempo total {perf_counter() - inicio_etapa:.3f} s",
              flush=True)


def entrenar(config, especificacion, dispositivo, salida, logs, piloto=False, etapa_3=False):
    """Entrena con el manifiesto fijo y selecciona checkpoints por validación."""
    opciones = config["cnn"]
    semilla = opciones["semilla"]
    semilla_aumento = semilla if opciones.get("aumento_geometrico", False) else None
    dropout = opciones.get("dropout", 0.0)
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    datos = cargar_datos(config)
    cargadores = [
        DataLoader(
            DatasetAGEB(
                datos, conjunto, especificacion, opciones["tamano_imagen"],
                semilla_aumento=semilla_aumento,
            ),
            batch_size=opciones["batch_size"],
            num_workers=opciones["num_workers"],
            shuffle=conjunto == "entrenamiento",
            generator=torch.Generator().manual_seed(semilla),
        )
        for conjunto in ("entrenamiento", "validacion")
    ]
    modo = "Piloto" if piloto else "Entrenamiento definitivo"
    print(f"{modo} CNN-{especificacion} | dispositivo {dispositivo}", flush=True)
    modelo = construir_modelo(especificacion, semilla, dropout=dropout).to(dispositivo)
    etapas = [1, 2, 3] if etapa_3 or opciones["etapa_3"] else [1, 2]

    if piloto:
        ejecutar_piloto(modelo, cargadores, dispositivo, opciones)
        return

    if salida.exists() or logs.exists():
        raise FileExistsError("Ya existen resultados para este modelo y ejecución.")
    salida.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=False)
    metadata = {
        "modelo": f"CNN-{especificacion}",
        "configuracion": config,
        "etapas": etapas,
        "dispositivo": str(dispositivo),
        "optimizador": "AdamW",
        "perdida": "MSE sobre IDS estandarizado",
        "dropout": dropout,
        "transformaciones": {
            "tamano_imagen": opciones["tamano_imagen"],
            "redimensionamiento": "bilineal",
            "normalizacion": datos.normalizacion,
            "aumento_geometrico": (
                {
                    "conjunto": "entrenamiento",
                    "semilla": semilla_aumento,
                    "rotaciones_grados": [90 * giros for giros in GIROS_AUMENTO],
                    "prob_reflexion_horizontal": PROB_REFLEXION,
                    "prob_reflexion_vertical": PROB_REFLEXION,
                }
                if semilla_aumento is not None else None
            ),
        },
        "pesos_iniciales": "ResNet18_Weights.IMAGENET1K_V1",
        "version_torch": str(torch.__version__),
    }
    (logs / "configuracion.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    mejor_global = math.inf
    anterior = None
    campos = ["etapa", "epoca", "mse_entrenamiento", "mse_validacion", "segundos"]
    with (logs / "historial.csv").open("w", encoding="utf-8", newline="") as archivo:
        historial = csv.DictWriter(archivo, fieldnames=campos)
        historial.writeheader()
        with (logs / "etapas.csv").open("w", encoding="utf-8", newline="") as resumen:
            etapas_csv = csv.writer(resumen)
            etapas_csv.writerow(["etapa", "epocas", "mejor_epoca", "mejor_mse_validacion", "segundos"])
            for etapa in etapas:
                inicio_etapa = perf_counter()
                ruta_etapa = salida / f"mejor_etapa_{etapa}.pt"
                mejor_etapa, mejor_epoca = math.inf, 0
                if anterior is not None:
                    checkpoint = torch.load(anterior, map_location="cpu", weights_only=True)
                    modelo.load_state_dict(checkpoint["estado_modelo"])
                    # El estado heredado ya se midió sobre la misma validación.
                    mejor_etapa = checkpoint["mse_validacion"]
                    guardar_checkpoint(ruta_etapa, {**checkpoint, "etapa": etapa, "epoca": 0})
                configurar_transferencia(modelo, etapa)
                optimizador = construir_optimizador(
                    modelo, opciones["tasas"][str(etapa)], opciones["weight_decay"]
                )
                anterior = ruta_etapa
                sin_mejora = 0
                for epoca in range(1, opciones["epocas_por_etapa"] + 1):
                    inicio = perf_counter()
                    mse_train, _ = recorrer_lotes(modelo, cargadores[0], dispositivo, optimizador)
                    mse_val, _ = recorrer_lotes(modelo, cargadores[1], dispositivo)
                    segundos = perf_counter() - inicio
                    historial.writerow(dict(zip(campos, [etapa, epoca, mse_train, mse_val, segundos])))
                    archivo.flush()
                    print(f"Etapa {etapa} | época {epoca} | MSE entrenamiento {mse_train:.6f} | "
                          f"MSE validación {mse_val:.6f} | {segundos:.2f} s", flush=True)
                    if mse_val < mejor_etapa:
                        mejor_etapa, mejor_epoca, sin_mejora = mse_val, epoca, 0
                        checkpoint = {
                            "estado_modelo": modelo.state_dict(),
                            "especificacion": especificacion,
                            "etapa": etapa,
                            "epoca": epoca,
                            "mse_validacion": mse_val,
                            "tamano_imagen": opciones["tamano_imagen"],
                            "dropout": dropout,
                            "normalizacion": datos.normalizacion,
                        }
                        guardar_checkpoint(anterior, checkpoint)
                        if mse_val < mejor_global:
                            mejor_global = mse_val
                            guardar_checkpoint(salida / "mejor_global.pt", checkpoint)
                    else:
                        sin_mejora += 1
                        if sin_mejora >= opciones["paciencia"]:
                            break
                segundos = perf_counter() - inicio_etapa
                etapas_csv.writerow([etapa, epoca, mejor_epoca, mejor_etapa, segundos])
                resumen.flush()
                print(f"Etapa {etapa} completada en {segundos:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", choices=CANALES, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PREDETERMINADA)
    parser.add_argument("--dispositivo", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--ejecucion", help="Identificador común para los seis modelos.")
    parser.add_argument("--piloto", action="store_true")
    parser.add_argument("--etapa-3", action="store_true")
    args = parser.parse_args()
    config = leer_config(args.config)
    nombre = f"CNN-{args.modelo}"
    salida = ruta_salida(config, "modelos", args.ejecucion) / nombre
    logs = ruta_salida(config, "logs", args.ejecucion) / nombre
    entrenar(config, args.modelo, seleccionar_dispositivo(args.dispositivo),
             salida, logs, args.piloto, args.etapa_3)


if __name__ == "__main__":
    main()
