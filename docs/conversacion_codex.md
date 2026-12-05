# Inspeccionar estructura del repositorio

> Inspecciona la estructura del repositorio local ids-imagenes-satelitales. Identifica los notebooks, los archivos de datos procesados, el entorno virtual y el archivo pyproject.toml. Por el momento, únicamente realiza una inspección. No modifiques ningún archivo ni inicies ningún entrenamiento.

<details><summary>1 previous message</summary>

> Voy a revisar la estructura del repositorio y ubicar los notebooks, los datos procesados, el entorno virtual y `pyproject.toml`.
</details>

El repositorio `ids-imagenes-satelitales` contiene **9 notebooks, 6 archivos de datos procesados y un entorno virtual local de Python 3.12**. `pyproject.toml` está en la raíz.

### Notebooks

En [notebooks/](./notebooks), en orden numérico:

1. `exploración_ids_01.ipynb`
2. `exploracion_imagenes_02.ipynb`
3. `exploracion_VIIRS_03.ipynb`
4. `04_procesamiento_VIIRS.ipynb`
5. `05_procesamiento_geomediana.ipynb`
6. `06_integracion_datos.ipynb`
7. `07_particion_espacial.ipynb`
8. `08_arquitectura_cnn.ipynb`
9. `09_normalizacion.ipynb`

### Datos procesados

En [data/processed/](./data/processed):

| Archivo | Tamaño aproximado |
|---|---:|
| `base_maestra_2020.parquet` | 313 KB |
| `estadisticas_normalizacion_2020.json` | 991 B |
| `geomediana_2020_chips.npz` | 74 MB |
| `geomediana_2020_ventanas.parquet` | 258 KB |
| `particiones_espaciales_2020.parquet` | 37 KB |
| `viirs_2020_ageb.parquet` | 32 KB |

`data/` también contiene los directorios `raw/` e `interim/`.

### Entorno virtual

El entorno está en [.venv/](./.venv). Su archivo `pyvenv.cfg` indica CPython 3.12 y registra `uv` 0.13.10. El archivo `.python-version` de la raíz también indica `3.12`.

### Configuración del proyecto

[pyproject.toml](./pyproject.toml) declara la versión `0.1.0` del proyecto, requiere Python `>=3.12,<3.13` y lista dependencias como GeoPandas, Rasterio, PyTorch y TorchVision. Incluye `ipykernel` en el grupo de desarrollo. El archivo `uv.lock` también está en la raíz.

La inspección fue de solo lectura. No se modificaron archivos, se ejecutaron notebooks ni se inició ningún entrenamiento.

> User context
>
> Attachments:
> - # Implementación del entrenamiento de modelos para la predicción del IDS median…: `~/.codex/attachments/3a9265ca-fc02-49f0-acf6-47d5f8de8362/Texto pegado.txt`

<details><summary>3 previous messages</summary>

> Voy a leer la solicitud adjunta y revisar los archivos del repositorio que indique.
>
> El adjunto termina en «Hiperparámetros iniciales comunes» de Random Forest. ¿Puedes pegar el resto de la solicitud, incluidas las instrucciones de evaluación y entrega si las hay?
>
> El NPZ confirma el orden original de las seis bandas y el manifiesto registra bloques de 4 km, semilla 5826 y 373 exclusiones por amortiguamiento. El adjunto se corta al comenzar los hiperparámetros de Random Forest. Mientras tanto, avanzaré con la carga de datos y las CNN, que sí están especificadas.
</details>

Implementé los seis archivos solicitados. La carga de datos, los modelos CNN y el entrenamiento por etapas quedaron verificados con los insumos locales. **Queda pendiente completar la configuración de Random Forest** porque el adjunto termina justo al comenzar la lista de hiperparámetros.

- [dataset.py](./src/dataset.py) verifica la correspondencia entre `CVEGEO`, `indice_chip` y el NPZ. Confirmé 1,510 AGEB de entrenamiento, 241 de validación y 275 de prueba tras excluir el amortiguamiento.
- [model.py](./src/model.py) y [train.py](./src/train.py) implementan las tres ResNet18, el ajuste fino por etapas y la selección de checkpoints por MSE de validación. Verifiqué las entradas de 3, 6 y 7 canales y ejecuté un piloto de CNN-C en CPU con dos lotes de entrenamiento y dos de validación.
- [baseline.py](./src/baseline.py) construye los predictores de los tres bosques. Verifiqué las matrices de entrada. El ajuste quedó pendiente de los hiperparámetros y de `scikit-learn`, que no está instalado en `.venv`.
- [evaluate.py](./src/evaluate.py) exporta predicciones por AGEB y calcula MAE, RMSE y R² en la escala original del IDS. Elegí esas métricas como configuración provisional porque el adjunto no incluye la sección de evaluación.
- [experimento_2020.json](./configs/experimento_2020.json) centraliza las rutas y los parámetros. `random_forest` quedó pendiente.

No ejecuté entrenamientos definitivos ni modifiqué notebooks, datos procesados o dependencias. Tampoco hice commits ni pushes. Para cerrar la implementación según tu metodología, necesito el resto del texto a partir de «Hiperparámetros iniciales comunes».

> te paso el prompt completo. Revisa que todo lo que te solicito esté completo tomando como referencia este último prompt
>
> User context
>
> Attachments:
> - # Implementación del entrenamiento de modelos para la predicción del IDS median…: `~/.codex/attachments/40aba9b8-76c0-4a38-95f5-5a409c48f726/Texto pegado.txt`

<details><summary>2 previous messages</summary>

> Voy a comparar la implementación con el prompt completo, corregir lo que falte y verificarlo sin ejecutar entrenamientos definitivos.
>
> Ya incorporé los hiperparámetros de Random Forest y las rutas solicitadas para modelos, registros y métricas. La evaluación reunirá los seis modelos por `CVEGEO` y calculará los resultados globales, por estrato y por alcaldía. La verificación usará observaciones de validación.
</details>

Revisé y actualicé los seis archivos según el prompt completo. **La implementación está lista para tu revisión. Para ejecutar Random Forest queda pendiente tu autorización para instalar `scikit-learn` y su dependencia `joblib`.** No instalé librerías, ejecuté entrenamientos definitivos ni evalué el conjunto de prueba. Tampoco modifiqué notebooks o datos procesados, ni hice commits o pushes.

### Archivos para revisar

| Archivo | Implementación |
|---|---|
| [dataset.py](./src/dataset.py) | Cruce por `CVEGEO` e `indice_chip`, exclusión por amortiguamiento, normalización con el JSON existente y transformación de imágenes. |
| [model.py](./src/model.py) | Tres ResNet18 preentrenadas, inicialización *same-scaled*, cabeza de regresión equivalente y congelamiento por etapa, incluido BatchNorm. |
| [train.py](./src/train.py) | Ajuste fino por etapas, parada temprana, mejor checkpoint por etapa y global, tiempos y modo piloto. |
| [baseline.py](./src/baseline.py) | Tres Random Forest con los hiperparámetros indicados y medias espectrales de los chips de 40 × 40. |
| [evaluate.py](./src/evaluate.py) | Evaluación de los seis modelos sobre las mismas AGEB, métricas en escala original, desglose por estrato y alcaldía, predicciones individuales y diferencias de R² para H1–H4. |
| [experimento_2020.json](./configs/experimento_2020.json) | Rutas, semillas, hiperparámetros e identificador de ejecución. Los modelos van a `models/`, los registros a `outputs/logs/` y la evaluación a `outputs/metrics/`. Las visualizaciones posteriores tienen reservada la ruta `outputs/figures/`. |

### Comprobaciones realizadas

- Confirmé **1,510 AGEB de entrenamiento, 241 de validación y 275 de prueba** en el manifiesto de 4 km con semilla 5826.
- Verifiqué el orden RGB, la normalización con el JSON existente, el canal constante de VIIRS y las entradas de 3, 6 y 7 canales a 128 × 128. Las tres CNN devuelven una salida de forma `(lote, 1)`.
- Verifiqué los bloques entrenables, el modo de BatchNorm y el número de parámetros entrenables en las tres etapas. El piloto de CNN-C completó dos lotes de entrenamiento y dos de validación en CPU.
- Comprobé la sintaxis y los puntos de entrada con `uv run`. Con predicciones sintéticas sobre las 241 AGEB de validación, comprobé la exportación de las seis especificaciones, los desgloses y el manejo de R² indefinido. Usé desviaciones estándar poblacionales (`ddof=0`) para resumir los errores de cada grupo.

### Comandos desde la raíz

El primer comando ejecuta solo el piloto. Los demás quedan para después de tu revisión. Usa el mismo identificador de ejecución para los seis modelos. `--etapa-3` activa explícitamente la tercera etapa si decides incluirla.

```bash
# Piloto
uv run --no-sync python -m src.train --modelo C --piloto

# CNN, después de la revisión
for modelo in A B C; do
  uv run --no-sync python -m src.train --modelo "$modelo" --ejecucion ids2020_v1
done

# Random Forest, una vez autorizada e instalada la dependencia
uv run --no-sync python -m src.baseline --modelo todos --ejecucion ids2020_v1

# Evaluación conjunta, una vez generados los seis artefactos
uv run --no-sync python -m src.evaluate --conjunto validacion --ejecucion ids2020_v1
uv run --no-sync python -m src.evaluate --conjunto prueba --ejecucion ids2020_v1
```

> Revisamos los scripts generados y aprobamos la implementación general. Las dependencias scikit-learn y joblib ya fueron instaladas mediante uv.
>
> Realiza únicamente los siguientes ajustes en train.py y, cuando sea necesario, en el archivo de configuración:
>
> 1. En las etapas posteriores a la primera, considera el checkpoint inicial recuperado de la etapa anterior como candidato al mejor checkpoint de la nueva etapa. Si ninguna época mejora su MSE de validación, conserva el estado inicial de esa etapa.
> 2. Amplía el modo piloto para ejecutar diez lotes de entrenamiento y cinco de validación en cada una de las dos etapas obligatorias. Registra los tiempos por etapa y los tiempos promedio por lote, distinguiendo entrenamiento y validación.
> 3. Muestra explícitamente en la consola el dispositivo utilizado durante el piloto y durante el entrenamiento definitivo.
>
> No modifiques dataset.py, model.py, baseline.py ni evaluate.py. No ejecutes todavía los entrenamientos definitivos, no evalúes el conjunto de prueba y no hagas commits ni pushes.
>
> Al finalizar, reporta los cambios realizados.

<details><summary>1 previous message</summary>

> Voy a ajustar `train.py` y la configuración del piloto. Verificaré los cambios sin ejecutar el entrenamiento definitivo ni evaluar el conjunto de prueba.
</details>

Ajusté únicamente [train.py](./src/train.py) y [experimento_2020.json](./configs/experimento_2020.json).

- Desde la etapa 2, el checkpoint heredado compite como **época 0**. Si ninguna época obtiene una MSE de validación estrictamente menor, se conserva ese estado.
- El piloto ejecuta **10 lotes de entrenamiento y 5 de validación en cada una de las etapas 1 y 2**. Informa en consola el tiempo total por etapa y el tiempo promedio por lote, separado para entrenamiento y validación.
- La consola muestra el dispositivo seleccionado al iniciar tanto el piloto como el entrenamiento definitivo.

Verifiqué el piloto de CNN-C en CPU y comprobé con pérdidas simuladas los casos de empate, empeoramiento y mejora del checkpoint. No ejecuté entrenamientos definitivos, no evalué el conjunto de prueba y no hice commits ni pushes.

> Necesito implementar la ronda experimental final de regularización del proyecto `ids-imagenes-satelitales`.
>
> Antes de modificar cualquier archivo, revisa los scripts y las configuraciones actuales del repositorio.
>
> **Objetivo**
>
> Evaluar cuatro modificaciones independientes orientadas a mejorar la generalización espacial de CNN-A, CNN-B y CNN-C. La configuración de referencia es `ids2020_v2`, que contempla las tres etapas de ajuste fino.
>
> **Diseño experimental**
>
> - E1: data augmentation mediante rotaciones y reflexiones.
> - E2: dropout con probabilidad de 0.3.
> - E3: incrementar weight decay de 0.0005 a 0.005.
> - E4: incrementar batch size de 16 a 32.
> - E5: combinación de las modificaciones favorables. Se definirá posteriormente, por lo que todavía no debe ejecutarse.
>
> Cada experimento debe modificar exclusivamente el factor correspondiente respecto a la configuración de referencia.
>
> **Requisitos de implementación**
>
> 1. Data augmentation:
>    - Rotaciones aleatorias de 0°, 90°, 180° o 270°.
>    - Reflexión horizontal y vertical, cada una con probabilidad de 0.5.
>    - Aplicar las mismas transformaciones geométricas simultáneamente a todos los canales.
>    - No modificar los valores espectrales, el IDS ni el valor de VIIRS.
>    - Aplicar las transformaciones dinámicamente y exclusivamente al conjunto de entrenamiento.
>    - Utilizar operaciones que no requieran interpolación, como `torch.rot90` y `torch.flip`.
>    - Garantizar la reproducibilidad mediante semillas y, preferentemente, un generador aleatorio independiente para las transformaciones.
> 2. Dropout:
>    - Incorporar dropout inmediatamente antes de la capa lineal de regresión de ResNet18.
>    - Hacer configurable su probabilidad.
>    - Garantizar que permanezca desactivado durante validación y prueba.
>    - Mantener la compatibilidad con los checkpoints anteriores, cuya configuración no contempla dropout.
> 3. Configuraciones:
>    - Crear configuraciones independientes para E1, E2, E3 y E4.
>    - Mantener la configuración original sin modificaciones.
>    - Conservar las tres etapas de ajuste fino, las tasas de aprendizaje, el optimizador, las semillas, la paciencia, el máximo de épocas y la función de pérdida.
>    - Permitir posteriormente una

<details><summary>3 previous messages</summary>

> Voy a revisar los scripts y las configuraciones actuales antes de editar. También comprobaré cómo está definida la referencia `ids2020_v2` y cómo se restauran los checkpoints.
>
> Tu mensaje termina en «Permitir posteriormente una». ¿Puedes enviar la parte que falta para que pueda cerrar la implementación con todos tus requisitos?
>
> Los registros de `ids2020_v2` confirman la misma configuración para CNN-A, CNN-B y CNN-C, con las tres etapas activadas. Ya creé las cuatro variantes a partir de esa referencia y estoy comprobando el aislamiento de cada factor y la carga de checkpoints anteriores.
</details>

Implementé **E1–E4** a partir de la configuración efectiva de `ids2020_v2`. Las cuatro variantes conservan las tres etapas de ajuste fino y cambian un solo factor experimental. La [configuración original](./configs/experimento_2020.json) quedó intacta.

| Experimento | Cambio |
|---|---|
| [E1](./configs/ids2020_v2_E1.json) | Rotaciones en múltiplos de 90° y reflexiones horizontal y vertical, cada una con probabilidad de 0.5. Se aplican a todos los canales durante el entrenamiento con un generador independiente. |
| [E2](./configs/ids2020_v2_E2.json) | Dropout de 0.3 inmediatamente antes de la capa lineal, desactivado durante la evaluación. |
| [E3](./configs/ids2020_v2_E3.json) | `weight_decay=0.005`. |
| [E4](./configs/ids2020_v2_E4.json) | `batch_size=32`. |

Verifiqué que el aumento es reproducible, conserva los valores espectrales, el IDS y VIIRS, y queda desactivado en validación. Los tres checkpoints de `ids2020_v2` cargaron correctamente y produjeron predicciones idénticas en modo evaluación con y sin la capa de dropout. También completé pilotos de E1 y E2 con CNN-C en CPU.

Añadí `--solo-cnn` a [evaluate.py](./src/evaluate.py) para evaluar cada variante sin repetir Random Forest. **E5 sigue pendiente de definición.** No ejecuté entrenamientos definitivos ni evalué el conjunto de prueba.

Tu mensaje termina en «Permitir posteriormente una». Queda pendiente revisar cualquier requisito que siguiera a esa frase.

> va el prompt completo. Ajusta los archivos que modificaste&#x20;
>
> Necesito implementar la ronda experimental final de regularización del proyecto `ids-imagenes-satelitales`.
>
> Antes de modificar cualquier archivo, revisa los scripts y las configuraciones actuales del repositorio.
>
> **Objetivo**
>
> Evaluar cuatro modificaciones independientes orientadas a mejorar la generalización espacial de CNN-A, CNN-B y CNN-C. La configuración de referencia es `ids2020_v2`, que contempla las tres etapas de ajuste fino.
>
> **Diseño experimental**
>
> - E1: data augmentation mediante rotaciones y reflexiones.
> - E2: dropout con probabilidad de 0.3.
> - E3: incrementar weight decay de 0.0005 a 0.005.
> - E4: incrementar batch size de 16 a 32.
> - E5: combinación de las modificaciones favorables. Se definirá posteriormente, por lo que todavía no debe ejecutarse.
>
> Cada experimento debe modificar exclusivamente el factor correspondiente respecto a la configuración de referencia.
>
> **Requisitos de implementación**
>
> 1. Data augmentation:
>    - Rotaciones aleatorias de 0°, 90°, 180° o 270°.
>    - Reflexión horizontal y vertical, cada una con probabilidad de 0.5.
>    - Aplicar las mismas transformaciones geométricas simultáneamente a todos los canales.
>    - No modificar los valores espectrales, el IDS ni el valor de VIIRS.
>    - Aplicar las transformaciones dinámicamente y exclusivamente al conjunto de entrenamiento.
>    - Utilizar operaciones que no requieran interpolación, como `torch.rot90` y `torch.flip`.
>    - Garantizar la reproducibilidad mediante semillas y, preferentemente, un generador aleatorio independiente para las transformaciones.
> 2. Dropout:
>    - Incorporar dropout inmediatamente antes de la capa lineal de regresión de ResNet18.
>    - Hacer configurable su probabilidad.
>    - Garantizar que permanezca desactivado durante validación y prueba.
>    - Mantener la compatibilidad con los checkpoints anteriores, cuya configuración no contempla dropout.
> 3. Configuraciones:
>    - Crear configuraciones independientes para E1, E2, E3 y E4.
>    - Mantener la configuración original sin modificaciones.
>    - Conservar las tres etapas de ajuste fino, las tasas de aprendizaje, el optimizador, las semillas, la paciencia, el máximo de épocas y la función de pérdida.
>    - Permitir posteriormente una configuración combinada sin modificar nuevamente el código fuente.
> 4. Entrenamiento:
>    - Mantener la ejecución mediante `python -m src.train`.
>    - Utilizar identificadores independientes: `ids2020_e1`, `ids2020_e2`, `ids2020_e3` e `ids2020_e4`.
>    - Conservar los mecanismos actuales de early stopping, selección del mejor checkpoint por etapa y selección del mejor checkpoint global.
>    - Registrar todos los hiperparámetros y las transformaciones utilizadas.
>    - Mantener la protección contra la sobrescritura de resultados anteriores.
> 5. Evaluación:
>    - Garantizar que `evaluate.py` reconstruya correctamente cada modelo a partir de su configuración y checkpoint.
>    - Permitir reutilizar los Random Forest de `ids2020_v1` sin reentrenarlos ni duplicar innecesariamente sus archivos.
>    - Mantener las métricas y los desgloses territoriales existentes.
>    - Facilitar la comparación de los mejores MSE de validación de E0–E4 mediante un resumen reproducible.
>
> **Restricciones**
>
> - No modificar las particiones espaciales ni los datos procesados.
> - No recalcular las estadísticas de normalización.
> - No modificar la arquitectura base de ResNet18, salvo la incorporación configurable de dropout.
> - No alterar los resultados de `ids2020_v1` ni `ids2020_v2`.
> - No ejecutar entrenamientos definitivos.
> - No realizar ninguna evaluación sobre el conjunto de prueba.
> - No seleccionar automáticamente la configuración definitiva.
> - No realizar commits ni push.
>
> **Validaciones requeridas**
>
> - Verificar que las dimensiones de entrada y salida de CNN-A, CNN-B y CNN-C permanezcan correctas.
> - Verificar que las transformaciones geométricas sean consistentes entre canales.
> - Verificar que VIIRS permanezca constante en el séptimo canal de CNN-C.
> - Verificar que validación no utilice data augmentation.
> - Verificar que dropout se active exclusivamente durante entrenamiento.
> - Verificar que los checkpoints anteriores puedan seguir cargándose.
> - Ejecutar pruebas piloto breves para comprobar el funcionamiento de las nuevas configuraciones.
>
> Al finalizar, entrega un reporte de los archivos modificados, las decisiones de implementación, las pruebas realizadas y los comandos exactos necesarios para ejecutar los doce entrenamientos definitivos.
>
> No introduzcas modificaciones metodológicas adicionales sin consultarme.

<details><summary>2 previous messages</summary>

> Voy a revisar los cambios actuales y los artefactos de `ids2020_v1` y `ids2020_v2`. Después ajustaré los identificadores, la reutilización de los bosques y el resumen reproducible de MSE de validación.
>
> La prueba de validación combinó las CNN de `ids2020_v2` con los Random Forest de `ids2020_v1` y confirmó que los seis modelos produjeron predicciones para las mismas 241 AGEB. El resumen de MSE ya lee E0 de los registros existentes y marca E1–E4 como pendientes hasta que se entrenen.
</details>

La ronda de regularización **E1–E4 quedó implementada y verificada con pilotos**. Cada variante cambia un solo factor respecto a `ids2020_v2` y conserva las tres etapas de ajuste fino, las tasas de aprendizaje, AdamW, la pérdida MSE, las semillas, la paciencia y el máximo de épocas.

| Configuración | Factor experimental |
|---|---|
| [ids2020_e1.json](./configs/ids2020_e1.json) | Rotaciones de 0°, 90°, 180° y 270°, con reflexiones horizontal y vertical independientes de probabilidad 0.5 |
| [ids2020_e2.json](./configs/ids2020_e2.json) | Dropout de 0.3 antes de la capa lineal |
| [ids2020_e3.json](./configs/ids2020_e3.json) | `weight_decay=0.005` |
| [ids2020_e4.json](./configs/ids2020_e4.json) | `batch_size=32` |

### Archivos modificados y decisiones

- [dataset.py](./src/dataset.py) aplica el aumento después del redimensionamiento habitual. `rot90` y `flip` permutan las posiciones de todos los canales juntos, sin interpolación adicional. El aumento usa un generador independiente y se activa exclusivamente en entrenamiento.
- [model.py](./src/model.py) incorpora el dropout configurable y conserva las claves de los pesos de la capa lineal para cargar checkpoints anteriores.
- [train.py](./src/train.py) registra los hiperparámetros y las transformaciones. Conserva la parada temprana, la selección de checkpoints por etapa y global, y la protección contra sobrescritura. Los factores pueden combinarse posteriormente en un JSON para E5.
- [evaluate.py](./src/evaluate.py) recupera el dropout desde el checkpoint, con respaldo en la configuración. Puede reutilizar los Random Forest de `ids2020_v1` directamente y emitir un CSV de los mejores MSE de validación de E0–E4 a partir de los registros.

### Verificación

Comprobé las entradas de 3, 6 y 7 canales a 128 × 128 y la salida `(lote, 1)` de las tres CNN. Verifiqué la geometría compartida entre canales, la reproducibilidad del aumento, la conservación de los valores espectrales y del IDS, y que VIIRS permanece constante. Confirmé que la validación prescinde del aumento, que el dropout se activa solo en entrenamiento y que los tres checkpoints de `ids2020_v2` reproducen las mismas predicciones en modo evaluación.

Completé un piloto en CPU por variante, con 10 lotes de entrenamiento y 5 de validación en cada una de las dos etapas obligatorias. También verifiqué en un directorio temporal que las CNN de E0 y los bosques de `ids2020_v1` generan métricas globales, por estrato y por alcaldía sobre las mismas 241 AGEB de validación.

### Comandos para los doce entrenamientos definitivos

Desde la raíz del repositorio, este bloque ejecuta las tres CNN para cada una de las cuatro variantes. Usa MPS, el dispositivo registrado en la referencia.

```bash
for experimento in e1 e2 e3 e4; do
  for modelo in A B C; do
    uv --no-cache run --no-sync python -B -m src.train \
      --config "configs/ids2020_${experimento}.json" \
      --modelo "$modelo" --dispositivo mps || exit 1
  done
done
```

Para generar el resumen reproducible y, por ejemplo, evaluar E1 en validación reutilizando los bosques de `ids2020_v1`:

```bash
uv --no-cache run --no-sync python -B -m src.evaluate --resumen-regularizacion

uv --no-cache run --no-sync python -B -m src.evaluate \
  --config configs/ids2020_e1.json --conjunto validacion \
  --referencia-rf ids2020_v1 --dispositivo mps
```

La configuración original, los datos, las particiones, las estadísticas y los resultados de `ids2020_v1` y `ids2020_v2` quedaron intactos. No ejecuté entrenamientos definitivos, no evalué el conjunto de prueba, no seleccioné una variante final y no hice commits ni pushes. **E5 queda pendiente de definición.**

> User context
>
> Attachments:
> - Hemos concluido la fase de entrenamiento, selección de hiperparámetros y evalua…: `~/.codex/attachments/6509876a-7298-4deb-bda3-44f230c2be79/Texto pegado.txt`

<details><summary>4 previous messages</summary>

> Voy a leer la solicitud adjunta y contrastarla con los archivos y resultados disponibles en el repositorio.
>
> Usaré la habilidad de PDF para generar y revisar el reporte técnico. Primero comprobaré qué resultados, registros y geometrías están disponibles.
>
> Encontré la capa original de las 2,431 AGEB en la ruta que documentan los notebooks, y sus claves coinciden con la base maestra. También están disponibles los registros de validación de E0–E5 y las predicciones de prueba de los seis modelos. El script comprobará esas correspondencias antes de generar los productos.
>
> Las tablas derivadas coinciden con las métricas originales. Hay una limitación importante para el diagnóstico: ninguna de las 275 AGEB de prueba tiene píxeles imputados, así que no se puede comparar el error por presencia de imputación ni calcular su correlación. Ya quedó indicado en el reporte.
</details>

Completé el análisis final del IDS 2020. El reporte técnico tiene **12 páginas** y se generó a partir de las predicciones guardadas de E1 y los Random Forest de `ids2020_v1`, sobre las mismas **275 AGEB de prueba**. La comparación E0–E5 usa exclusivamente los registros de validación.

:codex-file-citation{path="/Users/raulorozco/proyectos_cd/ids-imagenes-satelitales/docs/reporte_resultados.pdf" purpose="output"}

### Entregables

- [Reporte técnico en Markdown](./docs/reporte_resultados.md)
- [Notebook ejecutado](./notebooks/10_analisis_resultados.ipynb)
- [Script reproducible](./src/visualize.py)
- [14 gráficas y mapas a 300 dpi](./outputs/figures) y [11 tablas derivadas](./outputs/analisis_resultados)

### Hallazgos y límites

- E1 redujo **15.24%** el mejor MSE medio de validación frente a E0. El promedio asigna el mismo peso a las tres CNN. [Tabla de regularización](./outputs/analisis_resultados/regularizacion.csv)
- En prueba, CNN-B obtuvo el mayor **R², 0.6050**, y el menor **MAE, 0.0439**, de los seis modelos. Cada CNN superó a su bosque equivalente en R². [Métricas globales](./outputs/analisis_resultados/metricas_globales.csv)
- Los seis modelos sobreestimaron en promedio el estrato **Muy bajo** y subestimaron el **Muy alto**. Dos alcaldías tuvieron solo dos AGEB de prueba cada una, y ninguna AGEB de prueba presentó píxeles imputados. Por ello, el análisis por alcaldía es descriptivo y el contraste por imputación quedó indefinido. [Métricas por estrato](./outputs/analisis_resultados/metricas_estrato.csv) · [Métricas por alcaldía](./outputs/analisis_resultados/metricas_alcaldia.csv) · [Diagnóstico de imputación](./outputs/analisis_resultados/diagnostico_imputacion.csv)

### Reproducción y validación

Desde la raíz del repositorio, ejecuta el script con la capa original de AGEB que referencian los notebooks. Después puedes ejecutar todas las celdas del notebook con el kernel de `.venv`.

```bash
uv --no-cache run --no-sync python -B -m src.visualize \
  --geometrias "$HOME/Documents/DeepLearing/Datos/pol_agebs_cdmx_2020/poligono_ageb_urbanas_cdmx.shp"
```

Ejecuté el script y las seis celdas de código del notebook, cotejé las tablas con las métricas originales y revisé visualmente las 12 páginas renderizadas del PDF. **No añadí dependencias, reentrené modelos, generé nuevas predicciones ni modifiqué los resultados originales.** La capa cartográfica se leyó desde su ubicación externa al repositorio.

> Realiza los siguientes ajustes finales en el script de visualizaciones, notebook y reporte técnico:
>
> 1. Corrige la descripción de E5: combina data augmentation geométrico, dropout de 0.3, weight decay de 0.005 y batch size de 32.
> 2. Sustituye las claves de alcaldía por sus nombres oficiales en las tablas y gráficas.
> 3. Incorpora una tabla completa del MAE por estrato del IDS para los seis modelos.
> 4. Incorpora una tabla con el número y porcentaje de AGEB sobreestimadas y subestimadas por modelo y estrato.
> 5. Compara la desviación estándar y el rango del IDS observado con los de las predicciones de cada modelo.
> 6. Reporta el número de predicciones fuera del intervalo [0, 1], sin recortarlas ni modificarlas.
> 7. Mejora la legibilidad de los mapas territoriales mediante un acercamiento complementario a la región de prueba y límites de alcaldías, si están disponibles.
> 8. Aprovecha mejor el espacio vertical de las páginas del reporte, ampliando las gráficas y mapas cuando sea posible.
>
> Mantén intactos los modelos, las predicciones, las particiones y los resultados originales. Regenera los productos y verifica su consistencia.

<details><summary>1 previous message</summary>

> Voy a revisar la configuración de E5 y las fuentes cartográficas, añadir las tablas solicitadas y regenerar los productos. Usaré la habilidad de PDF para comprobar la legibilidad del reporte actualizado.
</details>

Actualicé [el script](./src/visualize.py), reejecuté las ocho celdas de código del [notebook](./notebooks/10_analisis_resultados.ipynb) y regeneré el [reporte en Markdown](./docs/reporte_resultados.md). Revisé visualmente las 15 páginas del PDF actualizado.

:codex-file-citation{path="/Users/raulorozco/proyectos_cd/ids-imagenes-satelitales/docs/reporte_resultados.pdf" purpose="output"}

- Corregí la descripción de E5 para incluir aumento geométrico, dropout de 0.3, `weight_decay=0.005` y lote de 32. Las tablas y gráficas territoriales ahora muestran los nombres oficiales de las alcaldías.
- Añadí la [tabla completa de MAE por estrato](./outputs/analisis_resultados/mae_estrato.csv) y los [conteos y porcentajes de sobreestimación y subestimación](./outputs/analisis_resultados/direccion_estrato.csv) para los seis modelos.
- Verifiqué que los seis modelos tienen menor desviación estándar y menor rango que el IDS observado. **Una sola predicción quedó fuera de [0, 1]**: CNN-A predijo **1.0125**. El análisis conserva el valor original. [Tabla de dispersión y valores fuera de escala](./outputs/analisis_resultados/distribuciones_ids.csv)
- Amplié las figuras según el espacio disponible de cada página y añadí un [acercamiento a la región de prueba](./outputs/figures/15_acercamiento_prueba.png) con las mismas escalas de color. Al faltar una capa oficial independiente de límites, los trazos muestran los contactos entre alcaldías derivados de los polígonos de AGEB urbanas. El script admite una capa oficial mediante `--limites-alcaldias`.

Cotejé las tablas nuevas con las predicciones y métricas guardadas. Los modelos, las predicciones, las particiones y los resultados originales quedaron intactos.

> User context
>
> Attachments:
> - Realiza una auditoría final de portabilidad y reproducibilidad del repositorio …: `~/.codex/attachments/a8bfae3e-7b52-42a7-a22a-e7fbcf918821/Texto pegado.txt`

<details><summary>2 previous messages</summary>

> Voy a leer la solicitud adjunta y revisar el repositorio según el alcance de la auditoría.
>
> Encontré rutas locales en seis notebooks, incluida información de rutas guardada en algunas salidas. También comprobé que el notebook de normalización solo cargaba los insumos. Verifiqué en memoria que la fórmula documentada reproduce las estadísticas guardadas, así que añadiré el paso de cálculo sin sobrescribir el JSON existente.
</details>

Completé la auditoría de portabilidad. El repositorio quedó documentado para reproducir el estudio una vez descargados los insumos. Los modelos, las predicciones, las métricas y las particiones existentes quedaron intactos.

### Cambios

- Creé [data/README.md](./data/README.md) con los enlaces oficiales, los nombres exactos de los archivos y el orden de ejecución. La estructura espera los libros del IDS en `data/raw/` y los insumos geográficos en `data/raw/ageb/`, `data/raw/landsat/` y `data/raw/viirs/`.
- Actualicé el [README principal](./README.md) para explicar qué excluye el repositorio, qué requiere una clonación nueva y cómo consultar los resultados publicados.
- Sustituí rutas personales y externas en los notebooks por rutas relativas al proyecto. Limpié esas referencias de las salidas guardadas y conservé las figuras y tablas. El notebook de resultados ahora apunta a las figuras versionadas en `docs/figuras/`.
- Completé el cálculo de normalización en [el notebook 09](./notebooks/09_normalizacion.ipynb). [evaluate.py](./src/evaluate.py) registra rutas relativas en las evaluaciones futuras.
- Declaré Seaborn en [pyproject.toml](./pyproject.toml) y [uv.lock](./uv.lock). Verifiqué que [.gitignore](./.gitignore) excluye datos, modelos, salidas locales, temporales y entornos, y permite publicar `data/README.md` y `docs/`.

### Verificado y pendiente

Sincronicé el entorno con `uv sync --locked` y comprobé la sintaxis, las importaciones, los comandos de ayuda y los enlaces a las figuras. Verifiqué que la normalización reproduce los valores guardados y que el JSON original conserva el mismo hash. El mayor archivo versionado es el PDF del reporte, de aproximadamente 8 MiB.

Los nombres de los insumos se cotejaron con los archivos locales y los notebooks. Queda pendiente confirmar todas las descargas desde una instalación limpia y reproducir el flujo completo en otro equipo. El historial de Git aún puede conservar rutas personales de versiones anteriores y metadatos de autoría. La limpieza se aplicó a los archivos de trabajo actuales.

No reentrené modelos, no generé predicciones, no moví ni dupliqué datos originales y no hice commits ni pushes.

