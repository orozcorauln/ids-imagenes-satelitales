"""Genera el análisis descriptivo a partir de registros y predicciones guardadas."""

import argparse
import json
from pathlib import Path
import shutil
import textwrap

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
FIG = RAIZ / "outputs/figures"
TAB = RAIZ / "outputs/analisis_resultados"
DOC = RAIZ / "docs"
MODELOS = ["CNN-A", "CNN-B", "CNN-C", "RF-A", "RF-B", "RF-C"]
CNN = MODELOS[:3]
COLORES = dict(zip(MODELOS, ["#245c98", "#13806f", "#764591", "#ba642a", "#a63848", "#6d6038"]))
ESTRATOS = ["Muy bajo", "Bajo", "Medio", "Alto", "Muy alto"]
ALCALDIAS = dict(zip(
    (f"09{i:03d}" for i in range(2, 18)),
    ("Azcapotzalco", "Coyoacán", "Cuajimalpa de Morelos", "Gustavo A. Madero",
     "Iztacalco", "Iztapalapa", "La Magdalena Contreras", "Milpa Alta", "Álvaro Obregón",
     "Tláhuac", "Tlalpan", "Xochimilco", "Benito Juárez", "Cuauhtémoc", "Miguel Hidalgo",
     "Venustiano Carranza"),
))
METRICAS = ["r2", "mae", "rmse", "sesgo", "std_error", "std_error_absoluto"]
TITULOS = ["R²", "MAE", "RMSE", "Sesgo", "DE del error", "DE del error absoluto"]
VARIABLES = {
    "area_ageb_m2": "Superficie de la AGEB (m²)",
    "cobertura_real": "Cobertura de la AGEB (%)",
    "ocupacion_real": "Ocupación del chip (%)",
    "radiancia_mediana_ponderada": "Radiancia VIIRS ponderada",
    "idsm": "IDS observado",
    "porcentaje_nodata": "Píxeles imputados (%)",
}
EXPERIMENTOS = ["ids2020_v2", *(f"ids2020_e{i}" for i in range(1, 6))]


def guardar_tabla(nombre, tabla):
    tabla.to_csv(TAB / f"{nombre}.csv", index=False)


def guardar_figura(nombre, figura):
    figura.savefig(FIG / f"{nombre}.png", dpi=300, facecolor="white")
    plt.close(figura)


def leer_fuentes(geometrias):
    datos = RAIZ / "data/processed"
    fuente = RAIZ / "outputs/metrics/ids2020_e1/prueba"
    base = pd.read_parquet(datos / "base_maestra_2020.parquet").drop(columns="geometry")
    manifiesto = pd.read_parquet(datos / "particiones_espaciales_2020.parquet")
    prueba = manifiesto.loc[manifiesto.conjunto.eq("prueba") & ~manifiesto.excluido_amortiguamiento]
    pred = pd.read_csv(fuente / "predicciones.csv", dtype={"CVEGEO": str, "clave_alcaldia": str})
    geo = gpd.read_file(geometrias)[["CVEGEO", "geometry"]]
    if (
        set(pred.modelo) != set(MODELOS) or set(pred.conjunto) != {"prueba"}
        or len(prueba) != 275 or not prueba.CVEGEO.is_unique
        or pred.duplicated(["modelo", "CVEGEO"]).any()
        or any(set(grupo.CVEGEO) != set(prueba.CVEGEO) for _, grupo in pred.groupby("modelo"))
    ):
        raise ValueError("Las predicciones deben cubrir las mismas 275 AGEB de prueba por modelo.")
    if not geo.CVEGEO.is_unique or geo.crs is None or not set(base.CVEGEO) <= set(geo.CVEGEO):
        raise ValueError("La capa original no cubre inequívocamente las AGEB de la base.")
    comparacion = pred.merge(base[["CVEGEO", "idsm", "e_idsm"]], on="CVEGEO",
                             suffixes=("", "_base"), validate="many_to_one")
    if (
        len(comparacion) != len(pred)
        or not np.allclose(comparacion.idsm, comparacion.idsm_base)
        or not comparacion.e_idsm.eq(comparacion.e_idsm_base).all()
        or not pred.clave_alcaldia.eq(pred.CVEGEO.str[:5]).all()
        or not np.allclose(pred.error, pred.idsm_predicho - pred.idsm)
    ):
        raise ValueError("Los valores observados, claves o errores difieren de sus fuentes.")
    met = pd.read_csv(fuente / "metricas.csv", dtype={"grupo": str})
    evaluacion = json.loads((fuente / "evaluacion.json").read_text(encoding="utf-8"))
    rutas = [Path(r) for r in evaluacion["artefactos"]]
    fuentes_esperadas = {
        *((f"CNN-{l}", "ids2020_e1", "mejor_global.pt") for l in "ABC"),
        *((f"RF-{l}", "ids2020_v1", f"RF-{l}.joblib") for l in "ABC"),
    }
    fuentes_reales = {
        (r.parent.name, r.parent.parent.name, r.name) if r.suffix == ".pt"
        else (r.stem, r.parent.name, r.name) for r in rutas
    }
    if fuentes_reales != fuentes_esperadas:
        raise ValueError("Los artefactos registrados difieren de E1 y los bosques de referencia.")
    for fila in met.itertuples():
        grupo = pred.loc[pred.modelo.eq(fila.modelo)]
        if fila.nivel != "global":
            grupo = grupo.loc[grupo[fila.nivel].eq(fila.grupo)]
        error = grupo.error
        varianza = grupo.idsm.var(ddof=0)
        rmse = np.sqrt(error.pow(2).mean())
        esperado = [1 - rmse**2 / varianza if len(grupo) > 1 and varianza > 0 else np.nan,
                    error.abs().mean(), rmse, error.mean(), error.std(ddof=0), error.abs().std(ddof=0)]
        if len(grupo) != fila.n or not np.allclose(
            esperado, [getattr(fila, m) for m in METRICAS], equal_nan=True
        ):
            raise ValueError(f"Métricas inconsistentes para {fila.modelo}, {fila.grupo}.")
    hip = pd.read_csv(fuente / "hipotesis.csv")
    r2 = met.loc[met.nivel.eq("global")].set_index("modelo").r2
    a, b, c = r2.loc[CNN]
    contrastes = {"H1": b-a, "H2": c-b, "H3": (c-b)-(b-a),
                  **{f"H4-{letra}": r2[f"CNN-{letra}"] - r2[f"RF-{letra}"] for letra in "ABC"}}
    esperado = hip.hipotesis.map(contrastes)
    if not np.allclose(esperado, hip.diferencia_r2) or not hip.superior.eq(esperado.gt(0)).all():
        raise ValueError("Los contrastes guardados difieren del R² global.")
    pred["error_abs"] = pred.error.abs()
    geo = geo.to_crs(32614).merge(base[["CVEGEO", "idsm"]], on="CVEGEO", how="left",
                                validate="one_to_one")
    mapa = geo.merge(manifiesto[["CVEGEO", "conjunto", "excluido_amortiguamiento"]],
                     on="CVEGEO", how="left", validate="one_to_one")
    return base, mapa, pred, met, hip


def entrenamiento():
    filas = []
    figura, ejes = plt.subplots(2, 3, figsize=(11, 5.5), sharey=True, layout="constrained")
    for i, ejecucion in enumerate(EXPERIMENTOS):
        for j, modelo in enumerate(CNN):
            carpeta = RAIZ / "outputs/logs" / ejecucion / modelo
            etapas = pd.read_csv(carpeta / "etapas.csv")
            mejor = etapas.loc[etapas.mejor_mse_validacion.idxmin()]
            filas.append(dict(experimento=f"E{i}", modelo=modelo, etapa=int(mejor.etapa),
                              epoca=int(mejor.mejor_epoca), mse=mejor.mejor_mse_validacion))
            if i < 2:
                h = pd.read_csv(carpeta / "historial.csv")
                ax = ejes[i, j]
                for etapa, grupo in h.groupby("etapa"):
                    ax.axvspan(grupo.index[0]+.5, grupo.index[-1]+1.5,
                               color=["#dceafa", "#e5f4ed", "#f6ebdb"][etapa-1], alpha=.66)
                    ax.text(grupo.index.to_numpy().mean()+1, .98, f"Etapa {etapa}",
                            ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=7)
                ax.plot(h.index+1, h.mse_entrenamiento, label="Entrenamiento", color="#64748b")
                ax.plot(h.index+1, h.mse_validacion, label="Validación", color=COLORES[modelo])
                punto = h.index[h.etapa.eq(mejor.etapa) & h.epoca.eq(mejor.mejor_epoca)]
                ax.scatter(punto+1, [mejor.mejor_mse_validacion], marker="*", s=75, color="#1b2532")
                ax.set_title(f"E{i} · {modelo}")
                ax.set_xlabel("Época acumulada")
                if j == 0:
                    ax.set_ylabel("MSE estandarizado")
    ejes[0, 0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1,.86))
    guardar_figura("01_curvas", figura)
    detalle = pd.DataFrame(filas)
    resumen = detalle.pivot(index="experimento", columns="modelo", values="mse").reset_index()
    resumen["promedio"] = resumen[CNN].mean(axis=1)
    resumen["reduccion_e0_pct"] = 100 * (1 - resumen.promedio / resumen.promedio.iloc[0])
    guardar_tabla("mejores_epocas", detalle)
    guardar_tabla("regularizacion", resumen)
    figura, ejes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for modelo in CNN:
        ejes[0].plot(resumen.experimento, resumen[modelo], "o-", color=COLORES[modelo], label=modelo)
    ejes[0].set_ylabel("Mejor MSE de validación")
    ejes[0].legend()
    ejes[1].bar(resumen.experimento, resumen.reduccion_e0_pct, color="#13806f")
    ejes[1].axhline(0, color="#334155", lw=.8)
    ejes[1].set_ylabel("Reducción del MSE medio vs. E0 (%)")
    guardar_figura("02_regularizacion", figura)


def barras_globales(globales):
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.3), layout="constrained")
    for ax, variable, titulo in zip(axs.flat, METRICAS, TITULOS):
        ax.bar(MODELOS, globales.set_index("modelo").loc[MODELOS, variable],
               color=[COLORES[m] for m in MODELOS])
        ax.axhline(0, color="#475569", lw=.65)
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
        ax.set_title(titulo)
    guardar_figura("03_metricas_globales", fig)


def graficas_globales(pred):
    fig, axs = plt.subplots(2, 3, figsize=(9, 6.3), sharex=True, sharey=True, layout="constrained")
    extremos = pred[["idsm", "idsm_predicho"]].to_numpy()
    limites = [extremos.min()-.01, extremos.max()+.01]
    for ax, modelo in zip(axs.flat, MODELOS):
        d = pred.loc[pred.modelo.eq(modelo)]
        ax.scatter(d.idsm, d.idsm_predicho, s=9, alpha=.56, color=COLORES[modelo])
        ax.plot(limites, limites, "--", color="#475569", lw=.8)
        ax.set(xlim=limites, ylim=limites, title=modelo, aspect="equal")
    fig.supxlabel("IDS observado")
    fig.supylabel("IDS predicho")
    guardar_figura("04_observado_predicho", fig)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for columna, variable in enumerate(["error", "error_abs"]):
        titulo = "Error con signo" if columna == 0 else "Error absoluto"
        cortes = np.linspace(pred[variable].min(), pred[variable].max(), 25)
        for modelo in MODELOS:
            axs[0, columna].hist(pred.loc[pred.modelo.eq(modelo), variable], bins=cortes,
                                 histtype="step", color=COLORES[modelo], label=modelo)
        axs[0, columna].set(title=titulo, ylabel="AGEB")
        caja = axs[1, columna].boxplot(
            [pred.loc[pred.modelo.eq(m), variable] for m in MODELOS], tick_labels=MODELOS,
            patch_artist=True, flierprops={"markersize": 2},
        )
        for parche, modelo in zip(caja["boxes"], MODELOS):
            parche.set_facecolor(COLORES[modelo])
            parche.set_alpha(.55)
        axs[1, columna].set_ylabel(titulo)
    axs[0, 0].legend(fontsize=7, ncol=2)
    guardar_figura("05_distribuciones", fig)


def graficas_grupos(pred, met, nivel, grupos, nombre):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, variable, titulo in zip(axs, ["mae", "rmse", "sesgo"], ["MAE", "RMSE", "Sesgo"]):
        for modelo in MODELOS:
            serie = met.loc[met.modelo.eq(modelo)].set_index("grupo").reindex(grupos)
            ax.plot(grupos, serie[variable], "o-", ms=4, color=COLORES[modelo], label=modelo)
        ax.set_title(titulo)
        ax.tick_params(axis="x", labelrotation=34)
        if variable == "sesgo":
            ax.axhline(0, color="#475569", lw=.8)
    axs[0].legend(fontsize=7, ncol=2)
    guardar_figura(nombre, fig)
    if nivel != "e_idsm":
        return
    fig, axs = plt.subplots(2, len(grupos), figsize=(13, 5.4), sharey="row", layout="constrained")
    for j, grupo in enumerate(grupos):
        for i, variable in enumerate(["error", "error_abs"]):
            d = pred.loc[pred[nivel].eq(grupo)]
            ax = axs[i, j]
            cajas = ax.boxplot([d.loc[d.modelo.eq(m), variable] for m in MODELOS],
                               tick_labels=MODELOS, patch_artist=True, flierprops={"markersize": 2})
            for caja, modelo in zip(cajas["boxes"], MODELOS):
                caja.set_facecolor(COLORES[modelo])
                caja.set_alpha(.6)
            ax.tick_params(axis="x", labelrotation=65, labelsize=7)
            if i == 0:
                ax.set_title(f"{grupo} · n={d.CVEGEO.nunique()}")
                ax.axhline(0, lw=.6, color="#475569")
            if j == 0:
                ax.set_ylabel(["Error con signo", "Error absoluto"][i])
    guardar_figura("07_cajas_estrato", fig)


def diferencias(pred, nivel):
    wide = pred.pivot(index=["CVEGEO", nivel], columns="modelo", values="error_abs").reset_index()
    pares = [("CNN-A", "CNN-B"), ("CNN-B", "CNN-C"), *zip(MODELOS[3:], CNN)]
    return pd.concat([
        wide.assign(comparacion=f"{nuevo} − {referencia}", diferencia=wide[nuevo]-wide[referencia])
        .groupby([nivel, "comparacion"], as_index=False)
        .agg(n=("diferencia", "size"), diferencia_mae=("diferencia", "mean"))
        for referencia, nuevo in pares
    ], ignore_index=True)


def mapas(mapa, pred, limites=None):
    gris = "#dddddf"
    if limites is None:
        # Los contactos entre alcaldías se derivan solo de la cobertura urbana disponible.
        uniones = mapa.assign(alcaldia=mapa.CVEGEO.str[:5]).dissolve(by="alcaldia").boundary
        contactos = [a.intersection(b) for i, a in enumerate(uniones) for b in uniones.iloc[i+1:]]
        limites = gpd.GeoSeries([linea for linea in contactos if linea.length > 0], crs=mapa.crs)
        fuente_limites = "Contactos entre alcaldías derivados de las AGEB urbanas"
    else:
        limites = gpd.read_file(limites).to_crs(mapa.crs).boundary
        fuente_limites = "Límites de alcaldía de la capa proporcionada"

    def dibujar(ax, datos, variable, titulo, cmap, norma, zoom=None):
        mapa.plot(ax=ax, color=np.where(mapa.idsm.isna(), "#f1d9ac", gris), linewidth=0)
        datos.dropna(subset=[variable]).plot(ax=ax, column=variable, cmap=cmap, norm=norma, linewidth=0)
        if not limites.empty:
            limites.plot(ax=ax, color="#26364c", linewidth=.48, alpha=.8)
        if zoom is not None:
            ax.set(xlim=zoom[:2], ylim=zoom[2:])
        ax.set_title(titulo, fontsize=10)
        ax.set_axis_off()

    fig, axs = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    clases = {
        "entrenamiento": ("Entrenamiento", "#36908f"), "validacion": ("Validación", "#d69132"),
        "prueba": ("Prueba", "#6554a4"), "amortiguamiento": ("Excluida por amortiguamiento", "#bd5360"),
        "sin_particion": ("Fuera del manifiesto", gris),
    }
    categoria = mapa.conjunto.fillna("sin_particion").mask(
        mapa.excluido_amortiguamiento.eq(True), "amortiguamiento"
    )
    mapa.plot(ax=axs[0], color=categoria.map({k: par[1] for k, par in clases.items()}), linewidth=0)
    axs[0].legend(handles=[Patch(color=c, label=f"{nombre} ({categoria.eq(k).sum():,})")
                           for k, (nombre, c) in clases.items()], loc="upper left", fontsize=7)
    axs[0].set_title("Partición espacial y amortiguamiento")
    axs[0].set_axis_off()
    ids = np.r_[mapa.idsm.dropna(), pred.loc[pred.modelo.isin(CNN), "idsm_predicho"]]
    norma_ids = Normalize(ids.min(), ids.max())
    dibujar(axs[1], mapa, "idsm", "IDS observado · base maestra", "viridis", norma_ids)
    fig.colorbar(plt.cm.ScalarMappable(norm=norma_ids, cmap="viridis"), ax=axs[1],
                 shrink=.63, label="IDS")
    axs[1].legend(handles=[Patch(color="#f1d9ac", label="Sin IDS observado")], loc="upper left", fontsize=7)
    guardar_figura("09_particiones_ids", fig)

    valores = {m: mapa.merge(pred.loc[pred.modelo.eq(m), ["CVEGEO", "idsm_predicho", "error", "error_abs"]],
                             on="CVEGEO", how="left", validate="one_to_one") for m in CNN}
    maximo = pred.loc[pred.modelo.isin(CNN), "error_abs"].max()
    for variable, nombre, cmap, norma, unidad in [
        ("idsm_predicho", "10_ids_predicho", "viridis", norma_ids, "IDS"),
        ("error", "11_error_signo", "RdBu_r", TwoSlopeNorm(0, -maximo, maximo), "Predicho − observado"),
        ("error_abs", "12_error_absoluto", "magma_r", Normalize(0, maximo), "Error absoluto"),
    ]:
        fig, axs = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
        for ax, modelo in zip(axs, CNN):
            dibujar(ax, valores[modelo], variable, modelo, cmap, norma)
        fig.colorbar(plt.cm.ScalarMappable(norm=norma, cmap=cmap), ax=axs, shrink=.68, label=unidad)
        fig.legend(handles=[Patch(color=gris, label="Sin predicción de prueba"),
                            Patch(color="#f1d9ac", label="Sin IDS observado")],
                   loc="lower center", fontsize=8, ncol=2)
        guardar_figura(nombre, fig)
    pareados = pred.pivot(index="CVEGEO", columns="modelo", values="error_abs")
    pares = [*zip(CNN, MODELOS[3:]), ("CNN-C", "CNN-B")]
    delta = pd.DataFrame({f"{a} − {b}": pareados[a] - pareados[b] for a, b in pares})
    dif = mapa.merge(delta, on="CVEGEO", how="left", validate="one_to_one")
    limite = np.abs(delta.to_numpy()).max()
    norma = TwoSlopeNorm(0, -limite, limite)
    fig, axs = plt.subplots(2, 2, figsize=(8.5, 7), layout="constrained")
    for ax, columna in zip(axs.flat, delta.columns):
        dibujar(ax, dif, columna, columna, "RdBu_r", norma)
    fig.colorbar(plt.cm.ScalarMappable(norm=norma, cmap="RdBu_r"), ax=axs, shrink=.58,
                 label="Diferencia de error absoluto")
    fig.legend(handles=[Patch(color=gris, label="Sin predicción de prueba"),
                        Patch(color="#f1d9ac", label="Sin IDS observado")],
               loc="lower center", fontsize=8, ncol=2)
    guardar_figura("13_diferencias_territoriales", fig)
    xmin, ymin, xmax, ymax = mapa.loc[mapa.CVEGEO.isin(pred.CVEGEO)].total_bounds
    dx, dy = (xmax-xmin)*.09, (ymax-ymin)*.09
    zoom = (xmin-dx, xmax+dx, ymin-dy, ymax+dy)
    fig, ejes = plt.subplots(3, 3, figsize=(9, 9), layout="constrained")
    for fila, (variable, titulo, cmap, norma) in enumerate([
        ("idsm_predicho", "IDS predicho", "viridis", norma_ids),
        ("error", "Error con signo", "RdBu_r", TwoSlopeNorm(0, -maximo, maximo)),
        ("error_abs", "Error absoluto", "magma_r", Normalize(0, maximo)),
    ]):
        for ax, modelo in zip(ejes[fila], CNN):
            dibujar(ax, valores[modelo], variable, modelo if fila == 0 else "", cmap, norma, zoom)
        fig.colorbar(plt.cm.ScalarMappable(norm=norma, cmap=cmap), ax=ejes[fila],
                     shrink=.75, label=titulo)
    fig.legend(handles=[Patch(color=gris, label="Sin predicción de prueba"),
                        Patch(color="#f1d9ac", label="Sin IDS observado")],
               loc="outside lower center", ncol=2)
    guardar_figura("15_acercamiento_prueba", fig)
    return fuente_limites


def diagnostico(base, pred):
    columnas = ["CVEGEO", "pixeles_nodata", *[v for v in VARIABLES if v != "idsm"]]
    datos = pred.merge(base[columnas], on="CVEGEO", validate="many_to_one")
    datos["imputacion"] = np.where(datos.pixeles_nodata.gt(0), "Con imputación", "Sin imputación")
    filas = []
    cuartiles = []
    figura, axs = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax, (variable, titulo) in zip(axs.flat, VARIABLES.items()):
        for modelo in MODELOS:
            d = datos.loc[datos.modelo.eq(modelo), [variable, "error_abs"]].dropna().copy()
            rho = d[variable].rank().corr(d.error_abs.rank()) if d[variable].nunique() > 1 else np.nan
            filas.append(dict(modelo=modelo, variable=variable, n=len(d), spearman=rho))
            if variable != "porcentaje_nodata" and d[variable].nunique() > 1:
                d["grupo"] = pd.qcut(d[variable], 4, duplicates="drop").astype(str)
                cuartiles.append(d.groupby("grupo", as_index=False).agg(
                    n=("error_abs", "size"), mae=("error_abs", "mean")
                ).assign(variable=variable, modelo=modelo))
            ax.scatter(d[variable], d.error_abs, s=7, alpha=.25, color=COLORES[modelo], label=modelo)
        ax.set(xlabel=titulo, ylabel="Error absoluto")
        if datos[variable].nunique() == 1:
            ax.set_xticks(datos[variable].unique())
            ax.set_title("Variable constante en prueba")
    axs[0, 0].legend(fontsize=7, ncol=2)
    guardar_figura("14_diagnostico", figura)
    guardar_tabla("diagnostico_spearman", pd.DataFrame(filas))
    guardar_tabla("diagnostico_cuartiles", pd.concat(cuartiles, ignore_index=True))
    grupos = datos.groupby(["modelo", "imputacion"], as_index=False).agg(
        n=("error_abs", "size"), mae=("error_abs", "mean"), mediana=("error_abs", "median")
    )
    guardar_tabla("diagnostico_imputacion", grupos)


def distribuciones_ids(pred):
    """Resume dispersión y valores fuera de escala usando las predicciones intactas."""
    series = {"Observado": pred.drop_duplicates("CVEGEO").idsm}
    series.update({m: pred.loc[pred.modelo.eq(m), "idsm_predicho"] for m in MODELOS})
    filas = []
    for nombre, serie in series.items():
        minimo, maximo = serie.min(), serie.max()
        debajo, encima = int(serie.lt(0).sum()), int(serie.gt(1).sum())
        filas.append(dict(serie=nombre, n=len(serie), desviacion_estandar=serie.std(ddof=0),
                          minimo=minimo, maximo=maximo, rango=maximo-minimo,
                          debajo_de_0=debajo, encima_de_1=encima, fuera_0_1=debajo+encima))
    return pd.DataFrame(filas)


def direccion_estrato(pred):
    """Cuenta por signo del error con el total del estrato como denominador."""
    datos = pred.assign(sobre=pred.error.gt(0), sub=pred.error.lt(0), exactas=pred.error.eq(0))
    datos["estrato"] = pd.Categorical(datos.e_idsm, categories=ESTRATOS, ordered=True)
    filas = datos.groupby(["estrato", "modelo"], as_index=False, observed=True).agg(
        n=("error", "size"), sobreestimadas=("sobre", "sum"), subestimadas=("sub", "sum"),
        exactas=("exactas", "sum"),
    )
    for tipo in ("sobreestimadas", "subestimadas", "exactas"):
        filas[f"pct_{tipo}"] = 100 * filas[tipo] / filas.n
    return filas


def generar(geometrias, limites=None):
    for carpeta in (FIG, TAB):
        carpeta.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    base, mapa, pred, met, hip = leer_fuentes(geometrias)
    entrenamiento()
    globales = met.loc[met.nivel.eq("global")]
    estrato = met.loc[met.nivel.eq("e_idsm")].copy()
    estrato["grupo"] = pd.Categorical(estrato.grupo, categories=ESTRATOS, ordered=True)
    estrato = estrato.sort_values(["grupo", "modelo"])
    alcaldia = met.loc[met.nivel.eq("clave_alcaldia")].copy()
    alcaldia["grupo"] = alcaldia.grupo.map(ALCALDIAS)
    if alcaldia.grupo.isna().any():
        raise ValueError("Hay claves de alcaldía sin nombre en el catálogo del Censo 2020.")
    alcaldia = alcaldia.assign(nivel="alcaldia").sort_values(["grupo", "modelo"])
    mae_estrato = estrato.pivot(index="grupo", columns="modelo", values="mae").loc[ESTRATOS, MODELOS]
    for nombre, tabla in [
        ("metricas_globales", globales), ("metricas_estrato", estrato), ("metricas_alcaldia", alcaldia),
        ("hipotesis", hip), ("diferencias_estrato", diferencias(pred, "e_idsm")),
        ("comparaciones_cnn_rf", diferencias(pred, "conjunto").iloc[2:]),
        ("mae_estrato", mae_estrato.reset_index()),
        ("direccion_estrato", direccion_estrato(pred)),
        ("distribuciones_ids", distribuciones_ids(pred)),
    ]:
        guardar_tabla(nombre, tabla)
    barras_globales(globales)
    graficas_globales(pred)
    graficas_grupos(pred, estrato, "e_idsm", ESTRATOS, "06_metricas_estrato")
    graficas_grupos(pred, alcaldia, "alcaldia", sorted(alcaldia.grupo.unique()), "08_metricas_alcaldia")
    fuente_limites = mapas(mapa, pred, limites)
    diagnostico(base, pred)
    reporte(fuente_limites)


def reporte(fuente_limites):
    """Produce ambos formatos desde los mismos textos, tablas y figuras."""
    def tabla(nombre):
        return pd.read_csv(TAB / f"{nombre}.csv", dtype={"grupo": str})

    def numero(valor):
        return f"{valor:.4f}" if pd.notna(valor) else "Indef."

    reg = tabla("regularizacion")
    epocas = tabla("mejores_epocas")
    glob = tabla("metricas_globales").set_index("modelo").loc[MODELOS].reset_index()
    estr = tabla("metricas_estrato")
    alc = tabla("metricas_alcaldia")
    hip = tabla("hipotesis")
    incr = tabla("diferencias_estrato")
    rho = tabla("diagnostico_spearman")
    imp = tabla("diagnostico_imputacion")
    dispersion = tabla("distribuciones_ids")
    direccion = tabla("direccion_estrato").set_index(["estrato", "modelo"])
    mae = tabla("mae_estrato").set_index("grupo")
    print_reg = [[r.experimento, *[numero(r[m]) for m in CNN], numero(r.promedio),
                  f"{r.reduccion_e0_pct:+.2f}%"] for _, r in reg.iterrows()]
    print_glob = [[r.modelo, str(r.n), *[numero(getattr(r, m)) for m in METRICAS]]
                  for r in glob.itertuples()]
    mejor_e1 = reg.loc[reg.experimento.eq("E1")].iloc[0]
    e5 = reg.loc[reg.experimento.eq("E5")].iloc[0]
    sesgos = estr.pivot(index="grupo", columns="modelo", values="sesgo").reindex(ESTRATOS)
    n_estr = estr.loc[estr.modelo.eq("CNN-A")].set_index("grupo").reindex(ESTRATOS).n
    n_alc = alc.loc[alc.modelo.eq("CNN-A")].set_index("grupo").n
    p_imput = imp.loc[imp.modelo.eq("CNN-A") & imp.imputacion.eq("Con imputación"), "n"]
    imputadas = int(p_imput.sum())
    descripcion_estratos = (
        f"En el estrato Muy bajo, {int((sesgos.loc['Muy bajo'] > 0).sum())} de 6 modelos "
        f"presentaron sesgo positivo. En Muy alto, {int((sesgos.loc['Muy alto'] < 0).sum())} de 6 "
        "presentaron sesgo negativo. El sesgo resume la dirección media del error en cada estrato."
    )
    deltas = incr.pivot(index="e_idsm", columns="comparacion", values="diferencia_mae").reindex(ESTRATOS)
    pages = [
        ("Resultados de predicción del IDS 2020", [
            ("p", "Ciudad de México · Análisis descriptivo de la generalización espacial."),
            ("p", "El estudio estima el Índice de Desarrollo Social (IDS) de las AGEB urbanas con imágenes Landsat y luminosidad VIIRS. CNN-A usa RGB, CNN-B añade NIR, SWIR1 y SWIR2, y CNN-C añade VIIRS. Cada Random Forest usa el promedio de los canales espectrales correspondientes y, en RF-C, la misma radiancia ponderada."),
            ("p", "La partición espacial se formó con bloques de 4 km y semilla 5826. De 2,399 AGEB elegibles, 373 quedaron excluidas por amortiguamiento. Las 2,026 restantes se distribuyeron en 1,510 de entrenamiento, 241 de validación y 275 de prueba. La capa original y la base maestra contienen 2,431 AGEB."),
            ("p", f"E1, la configuración previamente seleccionada, redujo {mejor_e1.reduccion_e0_pct:.2f}% el mejor MSE medio de validación respecto de E0. En prueba, los R² de CNN-A, CNN-B y CNN-C fueron {glob.iloc[0].r2:.3f}, {glob.iloc[1].r2:.3f} y {glob.iloc[2].r2:.3f}. Cada CNN superó a su bosque correspondiente en R²."),
            ("f", ("09_particiones_ids", "Partición espacial e IDS observado en la base maestra. Fuente cartográfica: polígonos originales de AGEB del proyecto.")),
        ]),
        ("Entrenamiento y selección por validación", [
            ("p", "ResNet18 se ajustó en tres etapas. Los fondos de cada curva identifican las etapas y la estrella señala la primera época que alcanzó el mejor MSE global. En etapas posteriores, época 0 representa el estado heredado. El MSE se calcula sobre IDS estandarizado."),
            ("f", ("01_curvas", "Curvas de entrenamiento y validación para la referencia E0 y la variante E1.")),
            ("t", (["Experimento", "Modelo", "Etapa", "Época", "MSE"], [
                [r.experimento, r.modelo, str(r.etapa), str(r.epoca), numero(r.mse)]
                for r in epocas.loc[epocas.experimento.isin(["E0", "E1"])].itertuples()
            ])),
        ]),
        ("Comparación de regularización", [
            ("p", "E0 (ids2020_v2) es la referencia de tres etapas, con aumento desactivado, dropout de 0.0, weight decay de 0.0005 y lote de 16. E1 activa solo el aumento geométrico, E2 aplica solo dropout de 0.3, E3 sube solo el weight decay a 0.005 y E4 eleva solo el lote a 32. E5 combina los cuatro cambios. Cada experimento se ejecutó para las tres CNN, con 18 entrenamientos en total."),
            ("t", (["Exp.", *CNN, "Promedio", "Reducción"], print_reg)),
            ("f", ("02_regularizacion", "Comparación exclusivamente en validación. El promedio pondera por igual las tres CNN. Reducción = 100 × (1 − promedio / promedio de E0).")),
            ("p", f"Se seleccionó E1 antes de evaluar en prueba. Obtuvo el menor MSE sobre IDS estandarizado en las tres CNN y el mejor promedio ({mejor_e1.promedio:.4f}). La combinación E5 quedó por encima ({e5.promedio:.4f}). La evaluación de prueba usa los mejores checkpoints de E1 y los bosques de ids2020_v1."),
        ]),
        ("Desempeño global en prueba", [
            ("p", "Las métricas predictivas usan la escala original del IDS. Error = IDS predicho menos IDS observado. DE indica desviación estándar poblacional. Cada modelo se evaluó sobre las mismas 275 AGEB."),
            ("t", (["Modelo", "n", "R²", "MAE", "RMSE", "Sesgo", "DE error", "DE abs."], print_glob)),
            ("f", ("03_metricas_globales", "Las seis métricas globales, con el mismo color por modelo en todo el reporte.")),
            ("p", "CNN-B presentó el menor MAE y RMSE globales de los seis modelos. RF-A tuvo R² negativo, lo que indica una suma de errores cuadrados mayor que la obtenida con la media observada de prueba como predicción constante."),
        ]),
        ("Predicciones e hipótesis", [
            ("f", ("04_observado_predicho", "IDS observado frente al predicho. La diagonal indica concordancia y las escalas son idénticas.")),
            ("t", (["Hipótesis", "Contraste descriptivo", "Δ R²", "A favor"], [
                [r.hipotesis, {"H1": "CNN-B − CNN-A", "H2": "CNN-C − CNN-B",
                 "H3": "Incremento B→C menos A→B"}.get(r.hipotesis, f"CNN-{r.hipotesis[-1]} − RF-{r.hipotesis[-1]}"),
                 f"{r.diferencia_r2:+.4f}", "Sí" if r.superior else "No"] for r in hip.itertuples()
            ])),
            ("p", "Los contrastes de R² son descriptivos. H4 se presenta por cada par de modelos equivalentes."),
        ]),
        ("Distribución de los errores", [
            ("f", ("05_distribuciones", "Histogramas con cortes comunes y diagramas de caja de errores con signo y absolutos.")),
            ("p", "El sesgo global fue negativo para las tres CNN. CNN-B tuvo el sesgo más cercano a cero entre ellas. La dispersión y las colas de error complementan los promedios y muestran la variación individual entre AGEB."),
        ]),
        ("Dispersión del IDS y valores fuera de escala", [
            ("p", "El IDS observado se contabiliza una vez por AGEB. La desviación estándar es poblacional y el rango es el máximo menos el mínimo. Los conteos fuera del intervalo [0, 1] se calculan con los valores originales de los archivos de prueba."),
            ("t", (["Serie", "n", "DE", "Mín.", "Máx.", "Rango", "< 0", "> 1", "Fuera"], [
                [r.serie, str(r.n), *[numero(getattr(r, c)) for c in
                  ("desviacion_estandar", "minimo", "maximo", "rango")],
                 str(r.debajo_de_0), str(r.encima_de_1), str(r.fuera_0_1)]
                for r in dispersion.itertuples()
            ])),
            ("p", f"La desviación estándar del IDS observado fue {dispersion.iloc[0].desviacion_estandar:.4f}, con un rango de {dispersion.iloc[0].rango:.4f}. Las seis series predichas tuvieron menor desviación estándar y menor rango que la serie observada. Solo una predicción quedó fuera del intervalo: CNN-A alcanzó {dispersion.loc[dispersion.serie.eq('CNN-A'), 'maximo'].iloc[0]:.4f}. El análisis conserva ese valor."),
        ]),
        ("Desempeño por estrato del IDS", [
            ("t", (["Estrato", "n", *MODELOS], [[e, str(n_estr[e]), *[numero(mae.loc[e, m]) for m in MODELOS]]
                                                for e in ESTRATOS])),
            ("p", descripcion_estratos),
            ("f", ("06_metricas_estrato", "MAE, RMSE y sesgo, con estratos ordenados por nivel de IDS. La primera tabla muestra el MAE de los seis modelos.")),
            ("t", (["Estrato", "Δ MAE CNN-B − A", "Δ MAE CNN-C − B"], [
                [e, numero(deltas.loc[e, "CNN-B − CNN-A"]), numero(deltas.loc[e, "CNN-C − CNN-B"])]
                for e in ESTRATOS
            ])),
            ("p", "Un Δ MAE negativo favorece al modelo ampliado. B − A corresponde a añadir infrarrojo y C − B a añadir VIIRS. Las diferencias se calcularon sobre las mismas AGEB dentro de cada estrato."),
        ]),
        ("Sobreestimación y subestimación por estrato", [
            ("p", "Cada celda muestra el número de AGEB y el porcentaje respecto del total de su estrato. La sobreestimación corresponde a un error positivo y la subestimación a uno negativo."),
            ("t", (["Estrato", "Dirección", *MODELOS], [
                [e, etiqueta, *[
                    f"{direccion.loc[(e, m), tipo]} ({direccion.loc[(e, m), 'pct_'+tipo]:.1f}%)"
                    for m in MODELOS]]
                for e in ESTRATOS
                for tipo, etiqueta in [("sobreestimadas", "Sobre"), ("subestimadas", "Sub")]
            ])),
            ("p", f"Se registraron {direccion.exactas.sum()} coincidencias exactas entre predicción y observación. Las coincidencias forman parte del denominador de los porcentajes."),
        ]),
        ("Dispersión de errores por estrato", [
            ("f", ("07_cajas_estrato", "Errores con signo y absolutos para los seis modelos. Cada columna indica su tamaño muestral.")),
            ("p", "Los R² por estrato se conservan en la tabla derivada. Su interpretación depende de la variación del IDS dentro de cada grupo. Las métricas indefinidas se dejan vacías en el CSV y se leen como indefinidas, no como cero."),
        ]),
        ("Predicción y error territorial", [
            ("f", ("10_ids_predicho", "IDS predicho en prueba por las tres CNN. Se comparte la escala con el mapa del IDS observado.")),
            ("f", ("11_error_signo", "Error con signo. La escala divergente es simétrica respecto de cero y se comparte entre las tres CNN.")),
            ("p", "Las AGEB grises carecen de predicción de prueba. El mapa del IDS observado de la primera página distingue las AGEB sin IDS."),
        ]),
        ("Errores absolutos y diferencias pareadas", [
            ("f", ("12_error_absoluto", "Magnitud del error de las tres CNN, con escala secuencial común.")),
            ("f", ("13_diferencias_territoriales", "Diferencias de error absoluto. Un valor negativo favorece al primer modelo del título.")),
        ]),
        ("Acercamiento a la región de prueba", [
            ("f", ("15_acercamiento_prueba", f"Detalle de las AGEB de prueba. Se conservan las escalas de los mapas generales. Trazos oscuros: {fuente_limites.lower()}.")),
            ("p", "El recuadro se delimita con la extensión conjunta de las AGEB de prueba y un margen del 9% en cada eje."),
        ]),
        ("Desempeño por alcaldía", [
            ("p", f"La prueba abarca {len(n_alc)} alcaldías. El tamaño muestral por alcaldía observada varía entre {n_alc.min()} y {n_alc.max()} AGEB. Los resultados en grupos pequeños son sensibles a observaciones individuales."),
            ("t", (["Alcaldía", "n", *MODELOS], [
                [k, str(n), *[numero(alc.loc[alc.grupo.eq(k) & alc.modelo.eq(m), "mae"].iloc[0]) for m in MODELOS]]
                for k, n in n_alc.items()
            ])),
            ("f", ("08_metricas_alcaldia", "MAE, RMSE y sesgo por alcaldía. La tabla muestra MAE. Nombres del catálogo del Censo 2020 (INEGI).")),
            ("p", "La tabla derivada por alcaldía conserva las seis métricas y el conteo. Las alcaldías sin AGEB de prueba quedan fuera del cálculo."),
        ]),
        ("Diagnóstico descriptivo y limitaciones", [
            ("f", ("14_diagnostico", "Error absoluto frente a características de la AGEB y del chip. Las escalas de error se expresan en unidades originales del IDS.")),
            ("t", (["Variable", *CNN], [
                [VARIABLES[v], *[numero(rho.loc[rho.variable.eq(v) & rho.modelo.eq(m), "spearman"].iloc[0]) for m in CNN]]
                for v in VARIABLES
            ])),
            ("p", f"Las celdas muestran correlaciones de Spearman. {imputadas} de las 275 AGEB de prueba tuvieron píxeles imputados, según los campos de nodata de la base maestra. La proporción de imputación es constante y su correlación es indefinida. Tampoco existe un grupo con imputación para comparar. Las tablas derivadas incluyen MAE por cuartil y resultados de los Random Forest."),
            ("p", "Las diferencias son descriptivas para esta partición espacial de 2020. Los tamaños de grupo, la dependencia espacial y la distribución del IDS condicionan la interpretación. Este análisis carece de un contraste de significancia y de un diseño de identificación causal."),
        ]),
    ]
    escribir_reporte(pages)


def escribir_reporte(pages):
    figuras = DOC / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    lineas = []
    with PdfPages(DOC / "reporte_resultados.pdf", metadata={"Title": "Resultados de predicción del IDS 2020"}) as pdf:
        for pagina, (titulo, bloques) in enumerate(pages, 1):
            lineas.extend([f"{'#' if pagina == 1 else '##'} {titulo}", ""])
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            fig.text(.08, .958, "IDS 2020  /  CIUDAD DE MÉXICO", fontsize=9, color="#13766c", weight="bold")
            fig.text(.08, .92, titulo, fontsize=20, color="#16263c", weight="bold")
            fig.text(.08, .045, "Resultados descriptivos · AGEB urbanas", fontsize=8, color="#526173")
            fig.text(.92, .045, f"{pagina:02d} / {len(pages):02d}", ha="right", fontsize=8, color="#526173")
            y = .888
            imagenes = {}
            fijo = 0
            for tipo, valor in bloques:
                if tipo == "p":
                    fijo += .017 * len(textwrap.wrap(valor, 97)) + .013
                elif tipo == "t":
                    fijo += .024 * (len(valor[1]) + 1) + .019
                else:
                    nombre, pie = valor
                    pixeles = plt.imread(FIG / f"{nombre}.png")
                    imagenes[nombre] = pixeles
                    fijo += .021 + .013 * len(textwrap.wrap(pie, 115))
            natural = sum(.90 * im.shape[0] / im.shape[1] * 8.27 / 11.69
                          for im in imagenes.values())
            escala = min(1, (.81 - fijo) / natural) if natural else 1
            for tipo, valor in bloques:
                if tipo == "p":
                    lineas.extend([valor, ""])
                    texto = textwrap.wrap(valor, 97)
                    for linea in texto:
                        fig.text(.08, y, linea, va="top", fontsize=9.5, color="#223247")
                        y -= .017
                    y -= .013
                elif tipo == "t":
                    encabezado, filas = valor
                    lineas += ["| " + " | ".join(encabezado) + " |",
                               "| " + " | ".join(["---"] * len(encabezado)) + " |"]
                    lineas += ["| " + " | ".join(fila) + " |" for fila in filas] + [""]
                    alto = .024 * (len(filas) + 1)
                    ax = fig.add_axes([.08, y-alto, .84, alto])
                    ax.axis("off")
                    anchos = {
                        "Hipótesis": [.16, .47, .18, .19],
                        "Variable": [.34, .22, .22, .22],
                        "Alcaldía": [.26, .06, *([.68/6]*6)],
                        "Serie": [.17, .07, *([.76/7]*7)],
                    }.get(encabezado[0])
                    grid = ax.table(cellText=filas, colLabels=encabezado, cellLoc="left",
                                    colLoc="left", colWidths=anchos, bbox=(0, 0, 1, 1))
                    grid.auto_set_font_size(False)
                    grid.set_fontsize(8)
                    for (fila, _), celda in grid.get_celld().items():
                        celda.set_edgecolor("white")
                        celda.set_facecolor("#dceeee" if fila == 0 else ("#f0f4f8" if fila % 2 else "#f8fafc"))
                        if fila == 0:
                            celda.get_text().set_weight("bold")
                    y -= alto + .019
                else:
                    nombre, pie = valor
                    archivo = f"{nombre}.png"
                    shutil.copyfile(FIG / archivo, figuras / archivo)
                    lineas.extend([f"![{pie}](figuras/{archivo})", "", f"*{pie}*", ""])
                    pixeles = imagenes[nombre]
                    alto = .90 * pixeles.shape[0] / pixeles.shape[1] * 8.27 / 11.69 * escala
                    ax = fig.add_axes([.05, y-alto, .90, alto])
                    ax.imshow(pixeles)
                    ax.axis("off")
                    y -= alto + .008
                    for linea in textwrap.wrap(pie, 115):
                        fig.text(.08, y, linea, fontsize=8, color="#526173", va="top")
                        y -= .013
                    y -= .013
            if y < .062:
                raise ValueError(f"La página {pagina} excede el área del reporte: {y:.3f}.")
            pdf.savefig(fig, dpi=300)
            plt.close(fig)
    (DOC / "reporte_resultados.md").write_text("\n".join(lineas), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometrias", type=Path, required=True, help="Capa original de AGEB con CVEGEO.")
    parser.add_argument("--limites-alcaldias", type=Path, help="Capa poligonal oficial opcional.")
    argumentos = parser.parse_args()
    ruta = argumentos.geometrias
    limites = argumentos.limites_alcaldias
    generar(RAIZ / ruta, RAIZ / limites if limites else None)
    print("Productos generados en outputs/figures, outputs/analisis_resultados y docs.")


if __name__ == "__main__":
    main()
