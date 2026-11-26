# Estimación del Índice de Desarrollo Social en la Ciudad de México mediante imágenes satelitales y aprendizaje profundo

**Autor:** Raúl Orozco Núñez

## 1. Planteamiento del problema

La disponibilidad de información territorial sobre las condiciones de vida de la población es fundamental para identificar desigualdades socioespaciales y orientar las políticas públicas. En la Ciudad de México, el Índice de Desarrollo Social (IDS), elaborado por Evalúa CDMX, permite analizar distintas dimensiones del bienestar mediante una medida sintética construida a partir de indicadores asociados con las Necesidades Básicas Insatisfechas (NBI). Sin embargo, su actualización depende de la disponibilidad y procesamiento de información censal, lo que limita la frecuencia de las estimaciones territoriales.

Ante esta limitación, las imágenes satelitales y las técnicas de aprendizaje profundo representan una alternativa para producir estimaciones indirectas del desarrollo social. Investigaciones recientes, como las de Ramírez-González et al. (2025, 2026), han utilizado redes neuronales convolucionales (CNN) e imágenes multiespectrales y de luminosidad nocturna para predecir indicadores socioeconómicos en México. El presente proyecto retoma esta aproximación y propone utilizar las estimaciones oficiales del IDS de 2020 para entrenar y evaluar modelos predictivos a nivel AGEB urbana en la Ciudad de México.

## 2. Objetivo

Estimar el Índice de Desarrollo Social (IDS) de la Ciudad de México a nivel AGEB urbana, mediante el desarrollo y evaluación de modelos de aprendizaje profundo que utilicen imágenes satelitales multiespectrales e información de luminosidad nocturna. Se utilizarán las estimaciones oficiales de 2020 realizadas por Evalúa CDMX para el entrenamiento y la evaluación del desempeño predictivo de los modelos mediante particiones espaciales.

## 3. Preguntas de investigación

1. ¿En qué medida las imágenes satelitales permiten estimar el Índice de Desarrollo Social a nivel AGEB urbana en la Ciudad de México?

2. ¿En qué medida la incorporación de bandas del espectro no visible mejora el desempeño predictivo de las redes neuronales convolucionales respecto de modelos que utilizan exclusivamente imágenes RGB?

3. ¿En qué medida la incorporación de información de luminosidad nocturna mejora el desempeño predictivo de los modelos que utilizan imágenes multiespectrales?

4. ¿En qué medida las redes neuronales convolucionales presentan un mejor desempeño predictivo respecto de una línea base que utiliza información satelital agregada por AGEB?

## 4. Datos y variable objetivo

La variable objetivo será el valor numérico global del IDS elaborado por Evalúa CDMX para 2020, a nivel AGEB urbana. Se utilizarán las estimaciones oficiales como etiquetas de entrenamiento, sin reconstruir el índice a partir de los microdatos censales.

Las fuentes de información consideradas son:

- Estimaciones oficiales del IDS 2020 por AGEB urbana.
- Imágenes multiespectrales Landsat-8, preferentemente de la Geomediana del Cubo de Datos Geoespaciales de México del INEGI, con una resolución espacial de 30 metros por píxel.
- Imágenes de luminosidad nocturna del sensor VIIRS.
- Información geográfica correspondiente a las AGEB urbanas de la Ciudad de México.

En caso de que no sea posible acceder oportunamente a los productos de la Geomediana del INEGI, se considerará la generación de un compuesto anual de imágenes Landsat-8 mediante Google Earth Engine.

Previo al procesamiento de las imágenes, se verificará la disponibilidad, correspondencia territorial y características de las fuentes de información, particularmente la disponibilidad del IDS como variable numérica continua.

## 5. Arquitectura y configuraciones experimentales

Se utilizará ResNet-18, una red neuronal convolucional preentrenada que será adaptada mediante técnicas de aprendizaje por transferencia para realizar una tarea de regresión.

Se compararán tres configuraciones experimentales:

| Configuración | Información de entrada |
|---|---|
| A | Tres bandas Landsat-8 correspondientes al espectro visible (RGB), conservando la primera capa preentrenada. |
| B | Seis bandas Landsat-8, adaptando la primera capa de la red para incorporar los canales adicionales. |
| C | Seis bandas Landsat-8 e información de luminosidad nocturna mediana por AGEB. |

La comparación entre las configuraciones permitirá analizar la contribución de las bandas adicionales y de la información de luminosidad nocturna al desempeño predictivo de los modelos.

Adicionalmente, se utilizará como línea base un modelo de regresión ridge o un bosque aleatorio, empleando la media de cada banda Landsat-8 y la luminosidad nocturna mediana por AGEB.

## 6. Procesamiento de imágenes satelitales

Las imágenes se procesarán mediante recortes georreferenciados asociados con las AGEB urbanas.

Previo al entrenamiento, se establecerá una especificación experimental que determine:

- Las dimensiones de las ventanas de imágenes y su relación con los centroides de las AGEB.
- El tratamiento de los píxeles ubicados fuera de los polígonos.
- La estrategia de separación espacial para evitar el traslape de imágenes entre los conjuntos de entrenamiento, validación y prueba.
- La normalización de las bandas espectrales.
- La estandarización de la variable objetivo.

Las estadísticas utilizadas para la normalización y estandarización se calcularán exclusivamente a partir del conjunto de entrenamiento.

## 7. Entrenamiento y validación

Se utilizarán datos correspondientes a 2020, con una división aproximada de 70% para entrenamiento, 15% para validación y 15% para prueba.

Las particiones se realizarán mediante agrupaciones espaciales para reducir la dependencia entre unidades territoriales vecinas y evitar la fuga de información entre conjuntos. Se verificará que las distribuciones del IDS sean similares entre las particiones.

Se mantendrán los mismos conjuntos de datos y la misma semilla aleatoria entre configuraciones experimentales, modificando únicamente el factor experimental correspondiente.

Previo a la implementación de los modelos, se definirán explícitamente los siguientes elementos:

- Tamaño de los bloques espaciales y semilla aleatoria.
- Inicialización de los parámetros correspondientes a los canales adicionales.
- Estrategia de aprendizaje por transferencia.
- Función de pérdida y optimizador.
- Tasa de aprendizaje y tamaño de lote.
- Número de épocas y criterio de parada.

La especificación experimental se conservará como versión inicial y cualquier modificación posterior se documentará explícitamente.

## 8. Evaluación del desempeño predictivo

El desempeño de los modelos se evaluará mediante las siguientes métricas:

- Error absoluto medio (MAE).
- Raíz del error cuadrático medio (RMSE).
- Coeficiente de determinación (R²).

Se analizarán las curvas de entrenamiento y validación, así como la distribución de los errores por AGEB y su agregación por alcaldía y niveles del IDS.

Los resultados de las redes neuronales convolucionales se compararán con los de la línea base, utilizando las mismas particiones espaciales.

## 9. Resultados esperados

Se espera que las imágenes satelitales permitan identificar patrones territoriales asociados con el desarrollo social y que la incorporación de bandas espectrales adicionales e información de luminosidad nocturna contribuya a mejorar el desempeño predictivo de los modelos.

Previo al entrenamiento, se establecerán expectativas cuantitativas respecto del desempeño predictivo, la contribución de la luminosidad nocturna y las características de las AGEB en las que se espera observar mayores errores.

La superioridad de las redes neuronales convolucionales respecto de la línea base no se asumirá como un resultado necesario de la investigación.

## 10. Extensión opcional: aplicación temporal

En caso de concluir satisfactoriamente las etapas de procesamiento, entrenamiento y evaluación correspondientes a 2020, se explorará la aplicación de la configuración con mejor desempeño predictivo a imágenes satelitales correspondientes a 2025.

Las estimaciones tendrán carácter exploratorio, dado que su precisión temporal no podrá verificarse sin mediciones oficiales comparables del IDS para ese año.

## 11. Estado del proyecto

En desarrollo. Actualmente se realiza la revisión de literatura, la verificación de la disponibilidad de las fuentes de información y la definición de la especificación experimental. Asimismo, se determinarán los recursos computacionales necesarios para el procesamiento de los datos y el entrenamiento de los modelos.
