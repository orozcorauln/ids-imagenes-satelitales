# Resultados de predicción del IDS 2020

Ciudad de México · Análisis descriptivo de la generalización espacial.

El estudio estima el Índice de Desarrollo Social (IDS) de las AGEB urbanas con imágenes Landsat y luminosidad VIIRS. CNN-A usa RGB, CNN-B añade NIR, SWIR1 y SWIR2, y CNN-C añade VIIRS. Cada Random Forest usa el promedio de los canales espectrales correspondientes y, en RF-C, la misma radiancia ponderada.

La partición espacial se formó con bloques de 4 km y semilla 5826. De 2,399 AGEB elegibles, 373 quedaron excluidas por amortiguamiento. Las 2,026 restantes se distribuyeron en 1,510 de entrenamiento, 241 de validación y 275 de prueba. La capa original y la base maestra contienen 2,431 AGEB.

E1, la configuración previamente seleccionada, redujo 15.24% el mejor MSE medio de validación respecto de E0. En prueba, los R² de CNN-A, CNN-B y CNN-C fueron 0.554, 0.605 y 0.603. Cada CNN superó a su bosque correspondiente en R².

![Partición espacial e IDS observado en la base maestra. Fuente cartográfica: polígonos originales de AGEB del proyecto.](figuras/09_particiones_ids.png)

*Partición espacial e IDS observado en la base maestra. Fuente cartográfica: polígonos originales de AGEB del proyecto.*

## Entrenamiento y selección por validación

ResNet18 se ajustó en tres etapas. Los fondos de cada curva identifican las etapas y la estrella señala la primera época que alcanzó el mejor MSE global. En etapas posteriores, época 0 representa el estado heredado. El MSE se calcula sobre IDS estandarizado.

![Curvas de entrenamiento y validación para la referencia E0 y la variante E1.](figuras/01_curvas.png)

*Curvas de entrenamiento y validación para la referencia E0 y la variante E1.*

| Experimento | Modelo | Etapa | Época | MSE |
| --- | --- | --- | --- | --- |
| E0 | CNN-A | 1 | 4 | 0.5399 |
| E0 | CNN-B | 3 | 4 | 0.5878 |
| E0 | CNN-C | 2 | 23 | 0.5659 |
| E1 | CNN-A | 2 | 8 | 0.4424 |
| E1 | CNN-B | 2 | 20 | 0.5137 |
| E1 | CNN-C | 3 | 7 | 0.4794 |

## Comparación de regularización

E0 (ids2020_v2) es la referencia de tres etapas, con aumento desactivado, dropout de 0.0, weight decay de 0.0005 y lote de 16. E1 activa solo el aumento geométrico, E2 aplica solo dropout de 0.3, E3 sube solo el weight decay a 0.005 y E4 eleva solo el lote a 32. E5 combina los cuatro cambios. Cada experimento se ejecutó para las tres CNN, con 18 entrenamientos en total.

| Exp. | CNN-A | CNN-B | CNN-C | Promedio | Reducción |
| --- | --- | --- | --- | --- | --- |
| E0 | 0.5399 | 0.5878 | 0.5659 | 0.5646 | +0.00% |
| E1 | 0.4424 | 0.5137 | 0.4794 | 0.4785 | +15.24% |
| E2 | 0.4674 | 0.5881 | 0.5753 | 0.5436 | +3.72% |
| E3 | 0.4905 | 0.5586 | 0.5642 | 0.5378 | +4.74% |
| E4 | 0.5551 | 0.5603 | 0.5239 | 0.5464 | +3.21% |
| E5 | 0.4705 | 0.5795 | 0.5800 | 0.5433 | +3.76% |

![Comparación exclusivamente en validación. El promedio pondera por igual las tres CNN. Reducción = 100 × (1 − promedio / promedio de E0).](figuras/02_regularizacion.png)

*Comparación exclusivamente en validación. El promedio pondera por igual las tres CNN. Reducción = 100 × (1 − promedio / promedio de E0).*

Se seleccionó E1 antes de evaluar en prueba. Obtuvo el menor MSE sobre IDS estandarizado en las tres CNN y el mejor promedio (0.4785). La combinación E5 quedó por encima (0.5433). La evaluación de prueba usa los mejores checkpoints de E1 y los bosques de ids2020_v1.

## Desempeño global en prueba

Las métricas predictivas usan la escala original del IDS. Error = IDS predicho menos IDS observado. DE indica desviación estándar poblacional. Cada modelo se evaluó sobre las mismas 275 AGEB.

| Modelo | n | R² | MAE | RMSE | Sesgo | DE error | DE abs. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN-A | 275 | 0.5543 | 0.0524 | 0.0635 | -0.0222 | 0.0595 | 0.0358 |
| CNN-B | 275 | 0.6050 | 0.0439 | 0.0598 | -0.0023 | 0.0597 | 0.0406 |
| CNN-C | 275 | 0.6026 | 0.0459 | 0.0600 | -0.0122 | 0.0587 | 0.0386 |
| RF-A | 275 | -0.2465 | 0.0840 | 0.1062 | -0.0380 | 0.0992 | 0.0650 |
| RF-B | 275 | 0.2424 | 0.0666 | 0.0828 | 0.0033 | 0.0827 | 0.0492 |
| RF-C | 275 | 0.2515 | 0.0639 | 0.0823 | 0.0026 | 0.0823 | 0.0519 |

![Las seis métricas globales, con el mismo color por modelo en todo el reporte.](figuras/03_metricas_globales.png)

*Las seis métricas globales, con el mismo color por modelo en todo el reporte.*

CNN-B presentó el menor MAE y RMSE globales de los seis modelos. RF-A tuvo R² negativo, lo que indica una suma de errores cuadrados mayor que la obtenida con la media observada de prueba como predicción constante.

## Predicciones e hipótesis

![IDS observado frente al predicho. La diagonal indica concordancia y las escalas son idénticas.](figuras/04_observado_predicho.png)

*IDS observado frente al predicho. La diagonal indica concordancia y las escalas son idénticas.*

| Hipótesis | Contraste descriptivo | Δ R² | A favor |
| --- | --- | --- | --- |
| H1 | CNN-B − CNN-A | +0.0507 | Sí |
| H2 | CNN-C − CNN-B | -0.0025 | No |
| H3 | Incremento B→C menos A→B | -0.0532 | No |
| H4-A | CNN-A − RF-A | +0.8008 | Sí |
| H4-B | CNN-B − RF-B | +0.3627 | Sí |
| H4-C | CNN-C − RF-C | +0.3511 | Sí |

Los contrastes de R² son descriptivos. H4 se presenta por cada par de modelos equivalentes.

## Distribución de los errores

![Histogramas con cortes comunes y diagramas de caja de errores con signo y absolutos.](figuras/05_distribuciones.png)

*Histogramas con cortes comunes y diagramas de caja de errores con signo y absolutos.*

El sesgo global fue negativo para las tres CNN. CNN-B tuvo el sesgo más cercano a cero entre ellas. La dispersión y las colas de error complementan los promedios y muestran la variación individual entre AGEB.

## Dispersión del IDS y valores fuera de escala

El IDS observado se contabiliza una vez por AGEB. La desviación estándar es poblacional y el rango es el máximo menos el mínimo. Los conteos fuera del intervalo [0, 1] se calculan con los valores originales de los archivos de prueba.

| Serie | n | DE | Mín. | Máx. | Rango | < 0 | > 1 | Fuera |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Observado | 275 | 0.0951 | 0.5761 | 0.9885 | 0.4124 | 0 | 0 | 0 |
| CNN-A | 275 | 0.0808 | 0.6223 | 1.0125 | 0.3902 | 0 | 1 | 1 |
| CNN-B | 275 | 0.0796 | 0.6370 | 0.9991 | 0.3621 | 0 | 0 | 0 |
| CNN-C | 275 | 0.0820 | 0.6150 | 0.9858 | 0.3708 | 0 | 0 | 0 |
| RF-A | 275 | 0.0800 | 0.6331 | 0.9468 | 0.3137 | 0 | 0 | 0 |
| RF-B | 275 | 0.0615 | 0.6593 | 0.9492 | 0.2899 | 0 | 0 | 0 |
| RF-C | 275 | 0.0708 | 0.6551 | 0.9553 | 0.3001 | 0 | 0 | 0 |

La desviación estándar del IDS observado fue 0.0951, con un rango de 0.4124. Las seis series predichas tuvieron menor desviación estándar y menor rango que la serie observada. Solo una predicción quedó fuera del intervalo: CNN-A alcanzó 1.0125. El análisis conserva ese valor.

## Desempeño por estrato del IDS

| Estrato | n | CNN-A | CNN-B | CNN-C | RF-A | RF-B | RF-C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muy bajo | 33 | 0.0388 | 0.0485 | 0.0377 | 0.0654 | 0.1349 | 0.1137 |
| Bajo | 87 | 0.0429 | 0.0327 | 0.0408 | 0.0526 | 0.0539 | 0.0560 |
| Medio | 60 | 0.0541 | 0.0388 | 0.0461 | 0.0885 | 0.0483 | 0.0468 |
| Alto | 54 | 0.0561 | 0.0568 | 0.0499 | 0.0983 | 0.0531 | 0.0449 |
| Muy alto | 41 | 0.0764 | 0.0543 | 0.0579 | 0.1405 | 0.0833 | 0.0905 |

En el estrato Muy bajo, 6 de 6 modelos presentaron sesgo positivo. En Muy alto, 6 de 6 presentaron sesgo negativo. El sesgo resume la dirección media del error en cada estrato.

![MAE, RMSE y sesgo, con estratos ordenados por nivel de IDS. La primera tabla muestra el MAE de los seis modelos.](figuras/06_metricas_estrato.png)

*MAE, RMSE y sesgo, con estratos ordenados por nivel de IDS. La primera tabla muestra el MAE de los seis modelos.*

| Estrato | Δ MAE CNN-B − A | Δ MAE CNN-C − B |
| --- | --- | --- |
| Muy bajo | 0.0098 | -0.0109 |
| Bajo | -0.0102 | 0.0081 |
| Medio | -0.0154 | 0.0073 |
| Alto | 0.0006 | -0.0069 |
| Muy alto | -0.0221 | 0.0036 |

Un Δ MAE negativo favorece al modelo ampliado. B − A corresponde a añadir infrarrojo y C − B a añadir VIIRS. Las diferencias se calcularon sobre las mismas AGEB dentro de cada estrato.

## Sobreestimación y subestimación por estrato

Cada celda muestra el número de AGEB y el porcentaje respecto del total de su estrato. La sobreestimación corresponde a un error positivo y la subestimación a uno negativo.

| Estrato | Dirección | CNN-A | CNN-B | CNN-C | RF-A | RF-B | RF-C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muy bajo | Sobre | 20 (60.6%) | 30 (90.9%) | 25 (75.8%) | 29 (87.9%) | 32 (97.0%) | 32 (97.0%) |
| Muy bajo | Sub | 13 (39.4%) | 3 (9.1%) | 8 (24.2%) | 4 (12.1%) | 1 (3.0%) | 1 (3.0%) |
| Bajo | Sobre | 45 (51.7%) | 61 (70.1%) | 44 (50.6%) | 43 (49.4%) | 66 (75.9%) | 59 (67.8%) |
| Bajo | Sub | 42 (48.3%) | 26 (29.9%) | 43 (49.4%) | 44 (50.6%) | 21 (24.1%) | 28 (32.2%) |
| Medio | Sobre | 20 (33.3%) | 31 (51.7%) | 29 (48.3%) | 16 (26.7%) | 23 (38.3%) | 30 (50.0%) |
| Medio | Sub | 40 (66.7%) | 29 (48.3%) | 31 (51.7%) | 44 (73.3%) | 37 (61.7%) | 30 (50.0%) |
| Alto | Sobre | 7 (13.0%) | 19 (35.2%) | 13 (24.1%) | 12 (22.2%) | 12 (22.2%) | 18 (33.3%) |
| Alto | Sub | 47 (87.0%) | 35 (64.8%) | 41 (75.9%) | 42 (77.8%) | 42 (77.8%) | 36 (66.7%) |
| Muy alto | Sobre | 1 (2.4%) | 8 (19.5%) | 1 (2.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Muy alto | Sub | 40 (97.6%) | 33 (80.5%) | 40 (97.6%) | 41 (100.0%) | 41 (100.0%) | 41 (100.0%) |

Se registraron 0 coincidencias exactas entre predicción y observación. Las coincidencias forman parte del denominador de los porcentajes.

## Dispersión de errores por estrato

![Errores con signo y absolutos para los seis modelos. Cada columna indica su tamaño muestral.](figuras/07_cajas_estrato.png)

*Errores con signo y absolutos para los seis modelos. Cada columna indica su tamaño muestral.*

Los R² por estrato se conservan en la tabla derivada. Su interpretación depende de la variación del IDS dentro de cada grupo. Las métricas indefinidas se dejan vacías en el CSV y se leen como indefinidas, no como cero.

## Predicción y error territorial

![IDS predicho en prueba por las tres CNN. Se comparte la escala con el mapa del IDS observado.](figuras/10_ids_predicho.png)

*IDS predicho en prueba por las tres CNN. Se comparte la escala con el mapa del IDS observado.*

![Error con signo. La escala divergente es simétrica respecto de cero y se comparte entre las tres CNN.](figuras/11_error_signo.png)

*Error con signo. La escala divergente es simétrica respecto de cero y se comparte entre las tres CNN.*

Las AGEB grises carecen de predicción de prueba. El mapa del IDS observado de la primera página distingue las AGEB sin IDS.

## Errores absolutos y diferencias pareadas

![Magnitud del error de las tres CNN, con escala secuencial común.](figuras/12_error_absoluto.png)

*Magnitud del error de las tres CNN, con escala secuencial común.*

![Diferencias de error absoluto. Un valor negativo favorece al primer modelo del título.](figuras/13_diferencias_territoriales.png)

*Diferencias de error absoluto. Un valor negativo favorece al primer modelo del título.*

## Acercamiento a la región de prueba

![Detalle de las AGEB de prueba. Se conservan las escalas de los mapas generales. Trazos oscuros: contactos entre alcaldías derivados de las ageb urbanas.](figuras/15_acercamiento_prueba.png)

*Detalle de las AGEB de prueba. Se conservan las escalas de los mapas generales. Trazos oscuros: contactos entre alcaldías derivados de las ageb urbanas.*

El recuadro se delimita con la extensión conjunta de las AGEB de prueba y un margen del 9% en cada eje.

## Desempeño por alcaldía

La prueba abarca 6 alcaldías. El tamaño muestral por alcaldía observada varía entre 2 y 129 AGEB. Los resultados en grupos pequeños son sensibles a observaciones individuales.

| Alcaldía | n | CNN-A | CNN-B | CNN-C | RF-A | RF-B | RF-C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Benito Juárez | 2 | 0.0549 | 0.0651 | 0.0632 | 0.0205 | 0.0398 | 0.0353 |
| Coyoacán | 2 | 0.0983 | 0.1306 | 0.0969 | 0.1336 | 0.0832 | 0.0838 |
| Cuajimalpa de Morelos | 30 | 0.0603 | 0.0375 | 0.0463 | 0.0884 | 0.0708 | 0.0573 |
| La Magdalena Contreras | 52 | 0.0418 | 0.0348 | 0.0375 | 0.0897 | 0.0685 | 0.0697 |
| Tlalpan | 60 | 0.0560 | 0.0413 | 0.0457 | 0.0805 | 0.0735 | 0.0584 |
| Álvaro Obregón | 129 | 0.0525 | 0.0485 | 0.0482 | 0.0826 | 0.0618 | 0.0658 |

![MAE, RMSE y sesgo por alcaldía. La tabla muestra MAE. Nombres del catálogo del Censo 2020 (INEGI).](figuras/08_metricas_alcaldia.png)

*MAE, RMSE y sesgo por alcaldía. La tabla muestra MAE. Nombres del catálogo del Censo 2020 (INEGI).*

La tabla derivada por alcaldía conserva las seis métricas y el conteo. Las alcaldías sin AGEB de prueba quedan fuera del cálculo.

## Diagnóstico descriptivo y limitaciones

![Error absoluto frente a características de la AGEB y del chip. Las escalas de error se expresan en unidades originales del IDS.](figuras/14_diagnostico.png)

*Error absoluto frente a características de la AGEB y del chip. Las escalas de error se expresan en unidades originales del IDS.*

| Variable | CNN-A | CNN-B | CNN-C |
| --- | --- | --- | --- |
| Superficie de la AGEB (m²) | 0.1088 | 0.1001 | -0.0072 |
| Cobertura de la AGEB (%) | -0.1149 | -0.1394 | -0.0084 |
| Ocupación del chip (%) | 0.1057 | 0.0815 | -0.0188 |
| Radiancia VIIRS ponderada | -0.0812 | 0.0003 | -0.0025 |
| IDS observado | 0.3354 | 0.0844 | 0.1315 |
| Píxeles imputados (%) | Indef. | Indef. | Indef. |

Las celdas muestran correlaciones de Spearman. 0 de las 275 AGEB de prueba tuvieron píxeles imputados, según los campos de nodata de la base maestra. La proporción de imputación es constante y su correlación es indefinida. Tampoco existe un grupo con imputación para comparar. Las tablas derivadas incluyen MAE por cuartil y resultados de los Random Forest.

Las diferencias son descriptivas para esta partición espacial de 2020. Los tamaños de grupo, la dependencia espacial y la distribución del IDS condicionan la interpretación. Este análisis carece de un contraste de significancia y de un diseño de identificación causal.
