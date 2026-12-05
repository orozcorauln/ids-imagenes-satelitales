# Predicción del Índice de Desarrollo Social mediante imágenes satelitales

## Descripción del proyecto

Este proyecto explora el uso de imágenes satelitales y técnicas de aprendizaje profundo (*Deep Learning*) para predecir el Índice de Desarrollo Social (IDS) de las Áreas Geoestadísticas Básicas (AGEB) urbanas de la Ciudad de México.

La investigación busca contribuir al desarrollo de herramientas de ciencia de datos aplicadas al análisis territorial y a las políticas públicas, explorando el potencial de fuentes alternativas de información para estimar indicadores de desarrollo social con un elevado nivel de desagregación geográfica.

El proyecto se desarrolla en el marco de la Maestría en Ciencia de Datos y Políticas Públicas.

## Objetivo

Evaluar la capacidad predictiva de las redes neuronales convolucionales para estimar el IDS 2020 de las AGEB urbanas de la Ciudad de México mediante imágenes satelitales multiespectrales e información sobre luminosidad nocturna.

## Fuentes de información

| Fuente | Información utilizada |
|---|---|
| Evalúa Ciudad de México | Índice de Desarrollo Social 2020 por AGEB |
| INEGI – Marco Geoestadístico | Delimitación territorial de las AGEB urbanas |
| INEGI – Geomediana Landsat 2020 | Imágenes satelitales multiespectrales con resolución espacial de 30 metros |
| Earth Observation Group – VIIRS | Información anual sobre luminosidad nocturna |

## Metodología

### Procesamiento e integración de datos

- Extracción de ventanas de imágenes satelitales de 40 × 40 píxeles, equivalentes a una superficie de 1.44 km², centradas en los centroides de las AGEB.
- Identificación e imputación de valores faltantes mediante ponderación por distancia inversa (IDW).
- Escalamiento de los valores de reflectancia.
- Cálculo de la mediana de luminosidad nocturna ponderada por superficie de intersección para cada AGEB.
- Integración de información satelital, geográfica y socioeconómica.
- Estandarización de los predictores y de la variable objetivo para las redes neuronales utilizando exclusivamente estadísticas del conjunto de entrenamiento.

### Validación espacial

Para reducir el riesgo de fuga de información derivado de la proximidad geográfica y del solapamiento entre imágenes satelitales, se utiliza una estrategia de partición espacial basada en bloques de 4 × 4 kilómetros.

Se construyen tres regiones espacialmente contiguas y se aplica una exclusión simétrica de las observaciones cuyos chips presentan solapamientos de superficie entre diferentes conjuntos.

| Conjunto | AGEB |
|---|---:|
| Entrenamiento | 1,510 |
| Validación | 241 |
| Prueba | 275 |
| **Total** | **2,026** |

### Configuraciones de entrada

Las CNN y sus líneas base Random Forest (RF) usan la misma información satelital por configuración.

| Configuración | Información de entrada | Canales CNN / variables RF |
|---|---|---:|
| A | Bandas RGB | 3 |
| B | RGB, NIR, SWIR1 y SWIR2 | 6 |
| C | Las seis bandas espectrales y la mediana ponderada de luminosidad nocturna VIIRS | 7 |

Las CNN reciben un tensor que conserva la distribución espacial de cada banda. Los RF reciben un vector con la media de reflectancia de cada banda del chip procesado de 40 × 40 y, en RF-C, la mediana de radiancia VIIRS ponderada por superficie de intersección para la AGEB. La agregación elimina la estructura espacial interna del chip.

### Arquitectura de las CNN

Se usa ResNet-18 de TorchVision con los pesos `IMAGENET1K_V1`. Los chips originales de 40 × 40 píxeles se redimensionan a 128 × 128 por interpolación bilineal (`align_corners=False`). CNN-A conserva intacta la inicialización preentrenada de la primera convolución. En CNN-B y CNN-C, la inicialización *same-scaled* de Yeh et al. (2020) conserva los pesos RGB como punto de partida, inicializa cada canal nuevo con el promedio de los tres pesos RGB para cada filtro y posición del núcleo, y multiplica todos los pesos adaptados por 3/C, donde C es el número de canales de entrada.

En CNN-C, el valor estandarizado de VIIRS se replica en cada píxel del séptimo canal. Una capa lineal de 512 entradas y una salida continua reemplaza el clasificador de ImageNet. Cuando se activa el dropout, se aplica inmediatamente antes de esa capa durante el entrenamiento.

| Modelo | Entrada como canales × alto × ancho | Parámetros totales |
|---|---|---:|
| CNN-A | 3 × 128 × 128 | 11 177 025 |
| CNN-B | 6 × 128 × 128 | 11 186 433 |
| CNN-C | 7 × 128 × 128 | 11 189 569 |

Las bandas, VIIRS y el IDS se estandarizan con la media y la desviación estándar poblacional calculadas exclusivamente con las 1,510 AGEB de entrenamiento. Para las bandas se usan los píxeles de los chips procesados. En la evaluación se recupera el IDS en su escala original mediante `predicción_estandarizada × desviación_IDS + media_IDS`.

### Entrenamiento y ajuste fino

| Etapa | Capas entrenables | Capas congeladas | Tasa del backbone | Tasa de la cabeza |
|---|---|---|---:|---:|
| 1 | Stem (`conv1`, `bn1`), `layer1`, `layer2` y cabeza (`fc`) | `layer3`, `layer4` | 0.0001 | 0.0002 |
| 2 | `layer4` y cabeza (`fc`) | Stem, `layer1`, `layer2`, `layer3` | 0.0001 | 0.0002 |
| 3 | Toda la red | Ninguna | 0.00001 | 0.00002 |

El descongelamiento de las dos primeras etapas es **no acumulativo**. Al pasar a la etapa 2 se vuelven a congelar el stem, `layer1` y `layer2`. Las capas Batch Normalization congeladas se mantienen en modo evaluación durante el entrenamiento, con estadísticas móviles fijas. Las entrenables actualizan sus parámetros y sus estadísticas móviles. En validación toda la red se pone en modo evaluación.

Cada etapa comienza con un AdamW nuevo. Las etapas 2 y 3 recuperan el mejor checkpoint de la etapa anterior y toman su MSE de validación como referencia en la época 0. Se permiten hasta 30 épocas por etapa y se detiene tras 7 épocas consecutivas sin una mejora estricta del MSE de validación. El mejor checkpoint global es el de menor MSE de validación entre todas las etapas. Ante un empate se conserva el primero.

La ejecución preliminar `ids2020_v1` usó las etapas 1 y 2. En la referencia definitiva E0 (`ids2020_v2`), la tercera etapa se activó con `--etapa-3`, aunque el JSON base la deja desactivada por defecto. Las configuraciones E1–E5 la activan en sus JSON.

### Hiperparámetros de referencia

| Hiperparámetro | E0 | En E1–E5 |
|---|---|---|
| Pérdida | MSE sobre el IDS estandarizado | Constante |
| Optimizador | AdamW, reiniciado por etapa | Constante |
| Tasa backbone / cabeza, etapas 1 y 2 | 0.0001 / 0.0002 | Constante |
| Tasa backbone / cabeza, etapa 3 | 0.00001 / 0.00002 | Constante |
| Weight decay | 0.0005 | Sube a 0.005 en E3 y E5 |
| Tamaño de lote | 16 | Sube a 32 en E4 y E5 |
| Dropout | 0.0 | Sube a 0.3 en E2 y E5 |
| Aumento de datos | Desactivado | Se activa en E1 y E5 |
| Máximo de épocas por etapa | 30 | Constante |
| Paciencia de parada temprana | 7 épocas | Constante |
| Semilla de entrenamiento | 42 | Constante |
| Entrada espacial | 128 × 128, con 3, 6 o 7 canales según configuración | Constante para cada configuración |
| Selección del checkpoint | Menor MSE de validación | Constante |

### Diseño experimental E0–E5

| Experimento | Ejecución | Configuración JSON | Aumento de datos | Dropout | Weight decay | Lote |
|---|---|---|---|---:|---:|---:|
| E0 | `ids2020_v2` | [experimento_2020.json](configs/experimento_2020.json) + `--etapa-3` | No | 0.0 | 0.0005 | 16 |
| E1 | `ids2020_e1` | [ids2020_e1.json](configs/ids2020_e1.json) | Sí | 0.0 | 0.0005 | 16 |
| E2 | `ids2020_e2` | [ids2020_e2.json](configs/ids2020_e2.json) | No | 0.3 | 0.0005 | 16 |
| E3 | `ids2020_e3` | [ids2020_e3.json](configs/ids2020_e3.json) | No | 0.0 | 0.005 | 16 |
| E4 | `ids2020_e4` | [ids2020_e4.json](configs/ids2020_e4.json) | No | 0.0 | 0.0005 | 32 |
| E5 | `ids2020_e5` | [ids2020_e5.json](configs/ids2020_e5.json) | Sí | 0.3 | 0.005 | 32 |

E0 es la referencia de tres etapas. E1 cambia únicamente el aumento geométrico, E2 el dropout, E3 el weight decay y E4 el tamaño de lote. E5 combina los cuatro cambios. Cada variante se entrenó para CNN-A, CNN-B y CNN-C, con **18 entrenamientos** en el diseño definitivo, además de los ejercicios preliminares. El diseño compara cuatro cambios individuales y una combinación específica.

En E1 y E5, para cada entrada de entrenamiento se elige uniformemente una rotación de 0°, 90°, 180° o 270°. Se decide de forma independiente si se aplica una reflexión horizontal y una vertical, cada una con probabilidad de 0.5. Las mismas transformaciones se aplican a todos los canales del chip, incluido el canal constante de VIIRS. Validación y prueba usan el preprocesamiento sin aumento.

### Selección de la configuración definitiva

| Experimento | Mejor MSE CNN-A | Mejor MSE CNN-B | Mejor MSE CNN-C | Promedio | Variación frente a E0 |
|---|---:|---:|---:|---:|---:|
| E0 | 0.539947 | 0.587832 | 0.565894 | 0.564557 | 0.00% |
| E1 | 0.442435 | 0.513690 | 0.479445 | 0.478524 | −15.24% |
| E2 | 0.467413 | 0.588073 | 0.575252 | 0.543580 | −3.72% |
| E3 | 0.490499 | 0.558649 | 0.564210 | 0.537786 | −4.74% |
| E4 | 0.555141 | 0.560313 | 0.523856 | 0.546436 | −3.21% |
| E5 | 0.470510 | 0.579471 | 0.580006 | 0.543329 | −3.76% |

Los MSE de esta tabla corresponden al **IDS estandarizado**. El promedio da el mismo peso a las tres CNN. La variación se calcula como `100 × (promedio del experimento / promedio de E0 − 1)`, por lo que las reducciones aparecen con signo negativo. El reporte técnico presenta las mismas reducciones con signo positivo.

1. **Selección de checkpoints.** Para cada combinación de experimento y modelo se guardó el checkpoint de menor MSE de validación entre sus etapas.
2. **Selección de hiperparámetros.** E1 se eligió exclusivamente con validación, antes de abrir el conjunto de prueba, porque obtuvo el MSE más bajo para cada CNN y el mejor promedio. E5 redujo el promedio frente a E0, pero quedó por encima de E1 en las tres CNN.
3. **Evaluación definitiva.** Los tres checkpoints globales de E1 y sus RF de referencia se evaluaron sobre las mismas 275 AGEB de prueba. Las métricas de error del reporte se calcularon sobre el IDS en su escala original.

### Random Forest de referencia

Los tres bosques se entrenaron en `ids2020_v1` sobre las mismas AGEB de entrenamiento que las CNN. RF-A usa tres medias de reflectancia, RF-B usa seis y RF-C añade la mediana ponderada de VIIRS. Tanto los predictores como el IDS se usan en sus escalas de entrada, sin estandarización. La configuración de los bosques es común a las tres especificaciones.

| Hiperparámetro | Valor |
|---|---|
| Número de árboles | 500 |
| Profundidad máxima | Sin límite explícito (`max_depth=None`) |
| Mínimo para dividir un nodo | 10 observaciones |
| Mínimo por hoja | 5 observaciones |
| Variables candidatas por división | Todas (`max_features=1.0`), 3, 6 o 7 según el modelo |
| Criterio de división | Error cuadrático (`squared_error`) |
| Semilla | 42 |

### Hipótesis de investigación

1. La incorporación de bandas infrarrojas mejorará la capacidad predictiva respecto al uso exclusivo de bandas RGB.
2. La incorporación de luminosidad nocturna mejorará la capacidad predictiva respecto al uso exclusivo de las seis bandas espectrales.
3. La contribución predictiva de la luminosidad nocturna será superior a la de las bandas infrarrojas adicionales.
4. Las redes neuronales convolucionales presentarán un desempeño predictivo superior al de sus respectivas líneas base Random Forest.

### Evaluación

El desempeño predictivo se evaluará mediante:

- Coeficiente de determinación (R²).
- Error absoluto medio (MAE).
- Raíz del error cuadrático medio (RMSE).
- Error medio o sesgo.
- Desviación estándar del error.
- Desviación estándar del error absoluto.

Además de la evaluación global, se analizará la heterogeneidad de los errores por estrato del IDS y alcaldía.

## Estructura del repositorio

| Directorio | Contenido |
|---|---|
| `configs/` | Configuraciones experimentales |
| `data/raw/` | Datos originales |
| `data/interim/` | Datos intermedios |
| `data/processed/` | Datos procesados para el modelado |
| `docs/` | Documentación metodológica |
| `models/` | Modelos entrenados y checkpoints |
| `notebooks/` | Exploración, procesamiento y análisis de datos |
| `outputs/` | Métricas, predicciones, registros y visualizaciones |
| `src/` | Scripts de entrenamiento y evaluación |

Los archivos de datos, pesos de los modelos y resultados generados se mantienen fuera del control de versiones.

## Herramientas y tecnologías

- Python 3.12
- PyTorch y torchvision
- Scikit-learn
- NumPy y pandas
- GeoPandas y Rasterio
- SciPy
- Jupyter Notebooks
- uv
- Git y GitHub

## Disponibilidad de datos y reproducibilidad

El repositorio excluye los datos originales, intermedios y procesados, así como los checkpoints de los modelos. El pipeline completo requiere descargar los insumos originales, colocarlos en las ubicaciones indicadas y ejecutar los procedimientos en el orden documentado después de clonar el repositorio. Consulta [fuentes, estructura de datos y pasos de reproducción](data/README.md).

El [reporte técnico](docs/reporte_resultados.md), su [versión PDF](docs/reporte_resultados.pdf) y las figuras de `docs/figuras/` permiten consultar los principales hallazgos sin volver a entrenar los modelos.

El proyecto utiliza uv para administrar el entorno virtual y las dependencias.

La configuración del entorno puede realizarse mediante:

```bash
uv sync --locked
```

El procesamiento y la exploración de datos se documentan mediante Jupyter Notebooks. El entrenamiento y la evaluación de los modelos se implementan mediante scripts independientes de Python, con configuraciones experimentales centralizadas.

## Referencias seleccionadas

Jean, N., Burke, M., Xie, M., Davis, W. M., Lobell, D. B., & Ermon, S. (2016). Combining satellite imagery and machine learning to predict poverty. *Science, 353*(6301), 790–794. https://doi.org/10.1126/science.aaf7894

Yeh, C., Perez, A., Driscoll, A., Azzari, G., Tang, Z., Lobell, D., Ermon, S., & Burke, M. (2020). Using publicly available satellite imagery and deep learning to understand economic well-being in Africa. *Nature Communications, 11*, 2583. https://doi.org/10.1038/s41467-020-16185-w

## Alcance y limitaciones

El proyecto tiene un carácter académico y experimental. Las predicciones obtenidas no pretenden sustituir las mediciones oficiales del desarrollo social, sino explorar el potencial de las imágenes satelitales como fuente complementaria de información para el análisis socioeconómico territorial.
