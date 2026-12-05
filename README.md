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

### Diseño experimental

Se comparan dos familias de modelos: redes neuronales convolucionales (CNN) y Random Forest (RF).

Ambas familias utilizan tres especificaciones de información satelital:

| Especificación | Información de entrada |
|---|---|
| A | Bandas del espectro visible (RGB) |
| B | RGB, infrarrojo cercano (NIR) e infrarrojo de onda corta (SWIR1 y SWIR2) |
| C | Seis bandas espectrales y luminosidad nocturna (VIIRS) |

Las redes neuronales convolucionales utilizan una arquitectura ResNet18 preentrenada en ImageNet, adaptada a un problema de regresión mediante transferencia de aprendizaje.

La incorporación de canales adicionales se realiza mediante la estrategia de inicialización *same-scaled*, siguiendo a Yeh et al. (2020).

Para los modelos Random Forest se utilizan las medias de reflectancia de las bandas correspondientes y, cuando procede, la mediana ponderada de luminosidad nocturna.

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
