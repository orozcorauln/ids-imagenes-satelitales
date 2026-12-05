# Fuentes de datos y reproducción

Coloca los insumos descargados en `data/raw/` con los nombres indicados. Las rutas de esta guía parten de la raíz del repositorio. `data/interim/` recibe el recorte de VIIRS y `data/processed/`, los productos de integración, partición y normalización. Git excluye esos insumos y productos.

## Insumos originales

```text
data/raw/
├── base_ageb.xlsx
├── base_mza.xlsx                                      # solo exploración del IDS
├── ageb/
│   ├── poligono_ageb_urbanas_cdmx.shp
│   ├── poligono_ageb_urbanas_cdmx.shx
│   ├── poligono_ageb_urbanas_cdmx.dbf
│   ├── poligono_ageb_urbanas_cdmx.prj
│   └── poligono_ageb_urbanas_cdmx.cpg
├── landsat/
│   ├── gm_2020-01-01-2020_11_30_MX_016011.tif
│   └── Metadatos_2020_MX_016011.xml
└── viirs/
    ├── VNL_v21_npp_2020_global_vcmslcfg_c202205302300.median_masked.dat.tif
    └── VNL_v21_npp_2020_global_vcmslcfg_c202205302300.average_masked.dat.tif
```

### IDS 2020 por AGEB y manzana

El Consejo de Evaluación de la Ciudad de México (Evalúa CDMX) publica el Índice de Desarrollo Social 2020. Descarga `base_ageb.xlsx` directamente en `data/raw/`. El notebook `exploración_ids_01.ipynb` utiliza esta base y el archivo auxiliar `base_mza.xlsx` de la sección de bases de datos. Conserva ambos libros sin descomprimir. `06_integracion_datos.ipynb` usa la base por AGEB para integrar `idsm` y `e_idsm`. [Descarga de la base por AGEB](https://www.evalua.cdmx.gob.mx/storage/app/media/2024/die/ids/2/base_ageb.xlsx) · [Documentación de Evalúa CDMX](https://www.evalua.cdmx.gob.mx/principales-atribuciones/medicion-del-indice-de-desarrollo-social-de-las-unidades-territoriales/medicion-del-indice-de-desarrollo-social-de-las-unidades-territoriales)

### Geomediana Landsat 2020

El INEGI distribuye el mosaico **MX_016011** de la geomediana Landsat 2020. El GeoTIFF empleado tiene resolución espacial de **30 m** y seis bandas en orden azul, verde, rojo, infrarrojo cercano, SWIR1 y SWIR2. Descarga `gm_2020_MX_016011_t.zip` y extrae el GeoTIFF y el XML de metadatos en `data/raw/landsat/`. Los usan `exploracion_imagenes_02.ipynb`, `04_procesamiento_VIIRS.ipynb` y `05_procesamiento_geomediana.ipynb`. [Descarga del mosaico](https://www.inegi.org.mx/contenido/productos/prod_serv/contenidos/espanol/bvinegi/productos/geografia/imagen_terri/geomediana_landsat/gm_2020_MX_016011_t.zip) · [Ficha oficial del INEGI](https://www.inegi.org.mx/app/biblioteca/ficha.html?upc=998880004191)

### Luminosidad nocturna VIIRS 2020

El Earth Observation Group (EOG, Colorado School of Mines) publica los compuestos anuales VIIRS Nighttime Lights. El proyecto usa el producto global NPP de **2020, versión 2.1**, configuración `vcmslcfg`, variante `median_masked`. Selecciona los dos nombres exactos de la estructura anterior en el repositorio anual y descomprime los archivos `.gz` hasta obtener los GeoTIFF `.dat.tif` en `data/raw/viirs/`. `exploracion_VIIRS_03.ipynb` usa `average_masked` para contrastar los productos y obtener la ventana común. La mediana se guarda en el recorte y se usa para calcular las variables del modelo en `04_procesamiento_VIIRS.ipynb`. Cada GeoTIFF global descomprimido ocupa alrededor de 11.6 GB. [Repositorio de descarga V2.1](https://eogdata.mines.edu/nighttime_light/annual/v21/) · [Ficha de productos anuales](https://eogdata.mines.edu/products/vnl/#annual_v2)

### Geometrías originales de AGEB urbanas

El Portal de Datos Abiertos de la Ciudad de México distribuye la capa de polígonos originales de AGEB urbanas usada por el proyecto con el IDS de referencia 2020. La copia utilizada contiene 2,431 polígonos en EPSG:4326 y la clave `CVEGEO`. Descarga el recurso y extrae sus componentes en `data/raw/ageb/`. Mantén juntos `.shp` (geometrías), `.shx` (índice), `.dbf` (atributos), `.prj` (CRS) y `.cpg` (codificación). El `.qmd` de metadatos de QGIS es prescindible para la lectura. La capa se usa en los notebooks 02–05 y en `src.visualize`. El reporte publicado usa contactos entre AGEB urbanas de alcaldías distintas. Una capa poligonal oficial adicional puede pasarse con `--limites-alcaldias`. [Recurso de descarga y referencia de Datos Abiertos CDMX](https://datos.cdmx.gob.mx/dataset/ageb-urbanas-areas-geoestadisticas-basicas-urbanas/resource/b2e17ed0-f2d9-4540-94a1-e57e988b6668)

## Preparación del entorno

```bash
uv python install 3.12
uv sync --locked
```

Abre los notebooks en Jupyter o un editor compatible y selecciona el Python 3.12 de `.venv` como kernel. Ejecuta sus celdas en orden. Las rutas funcionan con el kernel en la raíz o en `notebooks/`. La primera inicialización de ResNet18 también requiere acceso a los pesos ImageNet de TorchVision o su caché local.

## Orden de ejecución

| Orden | Notebook | Producto o propósito |
| --- | --- | --- |
| 1 | `exploración_ids_01.ipynb` | Exploración de IDS por AGEB y manzana, independiente del modelado. |
| 2 | `exploracion_imagenes_02.ipynb` | Exploración de geometrías y geomediana. |
| 3 | `exploracion_VIIRS_03.ipynb` | Genera `data/interim/viirs_2020_median_masked_cdmx.tif`. |
| 4 | `04_procesamiento_VIIRS.ipynb` | Genera `viirs_2020_ageb.parquet`. |
| 5 | `05_procesamiento_geomediana.ipynb` | Genera `geomediana_2020_chips.npz` y `geomediana_2020_ventanas.parquet`. |
| 6 | `06_integracion_datos.ipynb` | Genera `base_maestra_2020.parquet`. |
| 7 | `07_particion_espacial.ipynb` | Genera `particiones_espaciales_2020.parquet`. Comprueba bloques de 4 km, semilla 5826 y 1,510, 241 y 275 AGEB en entrenamiento, validación y prueba tras amortiguamiento. |
| 8 | `08_arquitectura_cnn.ipynb` | Inspección de ResNet18. El entrenamiento experimental se realiza con `src.train`. |
| 9 | `09_normalizacion.ipynb` | Genera `estadisticas_normalizacion_2020.json` con medias y desviaciones poblacionales usando chips procesados y solo entrenamiento. Si el JSON existe, verifica la concordancia y conserva el archivo. |

Los productos de las etapas 4–9 se guardan en `data/processed/`. Para reproducir el flujo con archivos existentes, usa una copia de trabajo limpia, ya que los notebooks de procesamiento pueden sobrescribir sus salidas.

### Entrenamiento con scripts

Desde la raíz, en una copia sin resultados previos para estos identificadores:

```bash
# Random Forest de referencia
uv run --locked python -m src.baseline --modelo todos --ejecucion ids2020_v1

# E0. La tercera etapa se activó por argumento en la referencia.
for modelo in A B C; do
  uv run --locked python -m src.train --modelo "$modelo" \
    --ejecucion ids2020_v2 --etapa-3 --dispositivo auto || exit 1
done

# E1–E5. Cada configuración activa las tres etapas.
for experimento in e1 e2 e3 e4 e5; do
  for modelo in A B C; do
    uv run --locked python -m src.train --modelo "$modelo" \
      --config "configs/ids2020_${experimento}.json" --dispositivo auto || exit 1
  done
done
```

Las CNN originales se ejecutaron en MPS. `--dispositivo auto` usa MPS cuando está disponible y CPU en caso contrario. El dispositivo y las bibliotecas numéricas pueden producir diferencias entre ejecuciones aun con las mismas semillas. Los checkpoints quedan bajo `models/` y los registros en `outputs/logs/`. Para comparar E0–E5 usa el mejor MSE por CNN en `etapas.csv` o la tabla de regularización de `src.visualize`.

### Evaluación definitiva y visualización

```bash
uv run --locked python -m src.evaluate --config configs/ids2020_e1.json \
  --conjunto prueba --referencia-rf ids2020_v1 --dispositivo auto

uv run --locked python -m src.visualize \
  --geometrias data/raw/ageb/poligono_ageb_urbanas_cdmx.shp
```

La evaluación usa E1, seleccionada previamente por validación, y los tres bosques entrenados. Escribe predicciones, métricas y su procedencia en `outputs/metrics/ids2020_e1/prueba/`. La visualización lee esos archivos y los registros de E0–E5. Genera gráficas en `outputs/figures/`, tablas en `outputs/analisis_resultados/` y el reporte en `docs/`. Después ejecuta `notebooks/10_analisis_resultados.ipynb` para explorar las tablas y gráficas regeneradas.

El [reporte publicado](../docs/reporte_resultados.md) y sus figuras pueden consultarse directamente. La regeneración de los productos exige los insumos y artefactos indicados en cada etapa.
