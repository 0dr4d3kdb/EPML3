"""Genera los gráficos de la Unidad 3 (clustering) del laboratorio PARCIAL1.

Reproduce el tratamiento previo del notebook y corrige dos puntos:
  * la variable objetivo `target` NO se usa para agrupar;
  * la cantidad de clústeres se fija en 3 (criterio del profesor), tras revisar codo y silueta.

Además compara el "nivel de éxito" de K-Means, DBSCAN, clustering jerárquico
y Gaussian Mixture mediante Silhouette Score sobre una muestra común.

Salidas:
  - graficos_parcial1/*.png
  - resultados_clustering.json
  - resultados_finales.json
  - perfil_clusters.csv
"""

import argparse
import base64
import io
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_EXCEL = os.path.join(BASE, "Base_clientes_Monopoly.xlsx")
CARPETA_GRAFICOS = os.path.join(BASE, "graficos_parcial1")
ARCHIVO_METRICAS = os.path.join(BASE, "resultados_clustering.json")
ARCHIVO_PERFIL = os.path.join(BASE, "perfil_clusters.csv")

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})


def guardar_figura(fig, nombre):
    """Guarda el PNG y devuelve una versión base64 para incrustar en el notebook."""
    ruta = os.path.join(CARPETA_GRAFICOS, nombre)
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    imagen_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    plt.close(fig)
    return ruta, imagen_b64


def preparar_datos():
    """Aplica el tratamiento previo del laboratorio, sin usar la etiqueta."""
    df = pd.read_excel(ARCHIVO_EXCEL)
    filas_originales, columnas_originales = df.shape

    # Fase 1: eliminar variables sin información y con demasiados nulos.
    df = df.loc[:, df.nunique() > 1]
    df = df.loc[:, df.isnull().mean() < 0.4]

    # Fase 2: imputación de las variables que el laboratorio trata explícitamente.
    df["Renta"] = df["Renta"].fillna(df["Renta"].median())
    df["Sexo"] = df["Sexo"].fillna("SinDato")

    # Fase 3: agregados temporales de transacciones T01..T12.
    txs_cols = [col for col in df.columns if "Txs_T" in col]
    df["Txs_promedio"] = df[txs_cols].mean(axis=1)
    df["Txs_max"] = df[txs_cols].max(axis=1)
    df["Txs_std"] = df[txs_cols].std(axis=1)

    # Clustering: sin identificador y SIN target.
    df_cluster = df.drop(
        columns=[c for c in ["Id", "target"] if c in df.columns], errors="ignore"
    )
    df_numerico = df_cluster.select_dtypes(include=["int64", "float64"])

    imputer = SimpleImputer(strategy="median")
    X_imputado = imputer.fit_transform(df_numerico)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_imputado)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "df": df,
        "df_cluster": df_cluster,
        "df_numerico": df_numerico,
        "X": X,
        "columnas": df_numerico.columns.tolist(),
        "filas_originales": int(filas_originales),
        "columnas_originales": int(columnas_originales),
        "filas_cluster": int(X.shape[0]),
        "variables_cluster": int(X.shape[1]),
    }


def barrido_k(X):
    """Inercia (k=1..10) y silueta (k=2..10, muestra fija por coste computacional)."""
    modelos = {}
    inercias = []
    for k in range(1, 11):
        modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
        modelo.fit(X)
        modelos[k] = modelo
        inercias.append(float(modelo.inertia_))

    siluetas = []
    for k in range(2, 11):
        score = silhouette_score(
            X, modelos[k].labels_, sample_size=3000, random_state=42
        )
        siluetas.append(float(score))

    ks = np.arange(1, 11, dtype=float)
    curva = np.array(inercias, dtype=float)
    x1, y1, x2, y2 = ks[0], curva[0], ks[-1], curva[-1]
    # Distancia de cada punto a la recta que une el primero y el último.
    distancias = np.abs((y2 - y1) * ks - (x2 - x1) * curva + x2 * y1 - y2 * x1)
    k_codo = int(ks[np.argmax(distancias)])
    k_silueta = int(np.argmax(siluetas) + 2)

    return {
        "inercias": inercias,
        "siluetas": siluetas,
        "k_codo": k_codo,
        "k_silueta": k_silueta,
        "siluetas_por_k": {str(k): float(s) for k, s in zip(range(2, 11), siluetas)},
    }


def cargar_o_calcular_metricas(X, forzar=False):
    if os.path.exists(ARCHIVO_METRICAS) and not forzar:
        with open(ARCHIVO_METRICAS, "r", encoding="utf-8") as f:
            return json.load(f)
    metricas = barrido_k(X)
    with open(ARCHIVO_METRICAS, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    return metricas


def comparar_modelos(X, k=3, n_muestra=2000):
    """Compara cuatro algoritmos con Silhouette Score sobre una muestra común.

    La comparación se hace en el espacio de 2 componentes PCA: en 561 dimensiones
    DBSCAN no encuentra más de un clúster por concentración de las distancias,
    y el clustering jerárquico es costoso. El modelo final de la presentación
    se entrena igualmente sobre las 561 variables completas.
    """
    idx = np.random.default_rng(42).choice(len(X), size=min(n_muestra, len(X)), replace=False)
    Xs = X[idx]
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)

    modelos = []

    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Z)
    modelos.append(
        {
            "nombre": "K-Means",
            "silueta": float(silhouette_score(Z, km.labels_, random_state=42)),
            "clusters": int(k),
            "ruido": 0.0,
        }
    )

    # DBSCAN: la distancia al vecino más cercano da una escala de eps y una
    # pequeña grilla permite quedarse con 3 clústeres (criterio del profesor).
    min_samples = 10
    vecinos = NearestNeighbors(n_neighbors=min_samples).fit(Z)
    distancias, _ = vecinos.kneighbors(Z)
    kdist = np.sort(distancias[:, -1])
    eps_base = float(np.percentile(kdist, 90))

    mejores = []
    for factor in [0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0]:
        eps = eps_base * factor
        etiquetas = DBSCAN(
            eps=eps, min_samples=min_samples, algorithm="brute", n_jobs=-1
        ).fit_predict(Z)
        n_clusters = len(set(etiquetas)) - (1 if -1 in etiquetas else 0)
        fraccion_ruido = float(np.mean(etiquetas == -1))
        mascara = etiquetas != -1
        score = np.nan
        if n_clusters >= 2 and mascara.sum() > 50:
            score = float(
                silhouette_score(Z[mascara], etiquetas[mascara], random_state=42)
            )
        mejores.append(
            {
                "nombre": "DBSCAN",
                "silueta": score,
                "clusters": int(n_clusters),
                "ruido": fraccion_ruido * 100,
                "eps": eps,
            }
        )

    exactos = [m for m in mejores if m["clusters"] == k and not np.isnan(m["silueta"])]
    validos = [m for m in mejores if not np.isnan(m["silueta"])]
    mejor = max(exactos or validos, key=lambda m: m["silueta"])
    modelos.append(mejor)

    jer = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    modelos.append(
        {
            "nombre": "Jerárquico (Ward)",
            "silueta": float(silhouette_score(Z, jer.labels_, random_state=42)),
            "clusters": int(k),
            "ruido": 0.0,
        }
    )

    gmm = GaussianMixture(
        n_components=k, covariance_type="diag", random_state=42, n_init=3
    ).fit(Z)
    etiquetas_gmm = gmm.predict(Z)
    modelos.append(
        {
            "nombre": "Gaussian Mixture",
            "silueta": float(silhouette_score(Z, etiquetas_gmm, random_state=42)),
            "clusters": int(k),
            "ruido": 0.0,
        }
    )

    # Gráfico 7: nivel de éxito (Silhouette Score) de los cuatro modelos.
    nombres = [m["nombre"] for m in modelos]
    valores = [0.0 if np.isnan(m["silueta"]) else m["silueta"] for m in modelos]
    colores = ["#1E8449" if m["nombre"] == "K-Means" else "#5B8FB9" for m in modelos]

    fig, ax = plt.subplots(figsize=(9, 5))
    barras = ax.bar(nombres, valores, color=colores)
    for barra, modelo in zip(barras, modelos):
        texto = "N/D" if np.isnan(modelo["silueta"]) else f"{modelo['silueta']:.4f}"
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            texto,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Nivel de éxito de los modelos de clustering (muestra común de 2.000 clientes)")
    ax.set_ylim(0, max(valores + [0.01]) * 1.25)
    ax.text(
        0.02,
        0.95,
        f"Evaluación en el espacio PCA 2D | k={k}\n"
        f"DBSCAN: eps={mejor['eps']:.2f}, min_samples={min_samples}, "
        f"ruido={mejor['ruido']:.1f}%\nLa silueta de DBSCAN excluye los puntos de ruido.",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    fig.tight_layout()
    _, imagen_comparacion = guardar_figura(fig, "07_comparacion_modelos.png")

    # Gráfico 8: distancia al vecino más cercano usada para elegir eps en DBSCAN.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(kdist) + 1), kdist, color="#7F8C8D", linewidth=1)
    ax.axhline(
        mejor["eps"],
        color="#E74C3C",
        linestyle="--",
        linewidth=1.5,
        label=f"eps elegido = {mejor['eps']:.2f}",
    )
    ax.set_xlabel("Clientes ordenados por distancia")
    ax.set_ylabel(f"Distancia al vecino {min_samples} (espacio PCA 2D)")
    ax.set_title("Selección de eps para DBSCAN")
    ax.legend()
    fig.tight_layout()
    _, imagen_eps = guardar_figura(fig, "08_dbscan_eps.png")

    return {
        "modelos": modelos,
        "n_muestra": len(Xs),
        "eps_dbscan": mejor["eps"],
        "min_samples": min_samples,
        "varianza_pca_comparacion": float(pca.explained_variance_ratio_.sum()),
        "imagenes": {
            "07_comparacion_modelos.png": imagen_comparacion,
            "08_dbscan_eps.png": imagen_eps,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3, help="Cantidad de clústeres a usar")
    parser.add_argument("--forzar", action="store_true", help="Recalcular el barrido de k")
    args = parser.parse_args()

    os.makedirs(CARPETA_GRAFICOS, exist_ok=True)
    datos = preparar_datos()
    X = datos["X"]
    df_cluster = datos["df_cluster"]
    df_numerico = datos["df_numerico"]

    print("Filas originales:", datos["filas_originales"])
    print("Columnas originales:", datos["columnas_originales"])
    print("Filas usadas en clustering:", datos["filas_cluster"])
    print("Variables numéricas usadas:", datos["variables_cluster"])
    print("¿target incluido?", "target" in df_numerico.columns)

    metricas = cargar_o_calcular_metricas(X, forzar=args.forzar)
    print("\nInercias:")
    for k, valor in enumerate(metricas["inercias"], start=1):
        print(f"  k={k}: {valor:,.0f}")
    print("\nSiluetas (muestra de 3.000):")
    for k, valor in metricas["siluetas_por_k"].items():
        print(f"  k={k}: {valor:.4f}")
    print("\nRodilla del codo: k =", metricas["k_codo"])
    print("Mejor silueta: k =", metricas["k_silueta"])

    k_final = args.k if args.k is not None else 3
    modelo = KMeans(n_clusters=k_final, random_state=42, n_init=10)
    etiquetas = modelo.fit_predict(X)
    sil_final = float(silhouette_score(X, etiquetas, sample_size=3000, random_state=42))
    conteos = pd.Series(etiquetas).value_counts().sort_index()
    print(f"\nModelo final: k={k_final}, silueta={sil_final:.4f}")
    print("Registros por clúster:", conteos.to_dict())

    imagenes = {}

    # ---------- Gráfico 1: dispersión de los datos originales ----------
    df_cluster = df_cluster.copy()
    df_cluster["_cluster"] = etiquetas
    muestra = df_cluster.sample(n=min(5000, len(df_cluster)), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ejes = [
        ("Renta", "Txs_promedio", "Renta vs. promedio de transacciones"),
        ("Edad", "Antiguedad", "Edad vs. antigüedad"),
    ]
    for ax, (xcol, ycol, titulo) in zip(axes, ejes):
        if xcol in muestra.columns and ycol in muestra.columns:
            ax.scatter(muestra[xcol], muestra[ycol], alpha=0.35, s=12, color="#2874A6")
            qx = muestra[xcol].quantile([0.01, 0.99])
            qy = muestra[ycol].quantile([0.01, 0.99])
            ax.set_xlim(qx.iloc[0], qx.iloc[1])
            ax.set_ylim(qy.iloc[0], qy.iloc[1])
            ax.set_xlabel(xcol)
            ax.set_ylabel(ycol)
            ax.set_title(titulo)
    fig.suptitle(
        f"Dispersión de los datos originales (muestra de {len(muestra):,} de "
        f"{len(df_cluster):,} clientes)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    _, imagenes["01_dispersion_datos.png"] = guardar_figura(fig, "01_dispersion_datos.png")

    # ---------- Gráfico 2: método del codo ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = list(range(1, 11))
    ax.plot(ks, metricas["inercias"], marker="o", color="#2874A6", linewidth=2)
    ax.axvline(
        k_final,
        color="#E74C3C",
        linestyle="--",
        linewidth=1.5,
        label=f"k seleccionado = {k_final}",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Número de clústeres (k)")
    ax.set_ylabel("Inercia (suma de distancias al cuadrado)")
    ax.set_title("Método del codo: inercia por número de clústeres")
    ax.legend()
    fig.tight_layout()
    _, imagenes["02_metodo_codo.png"] = guardar_figura(fig, "02_metodo_codo.png")

    # ---------- Gráfico 3: silueta por k ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    ks_sil = list(range(2, 11))
    ax.plot(
        ks_sil,
        metricas["siluetas"],
        marker="o",
        color="#1E8449",
        linewidth=2,
    )
    ax.axvline(
        metricas["k_silueta"],
        color="#7F8C8D",
        linestyle=":",
        linewidth=1.2,
        label=f"máximo = k {metricas['k_silueta']}",
    )
    ax.axvline(
        k_final,
        color="#E74C3C",
        linestyle="--",
        linewidth=1.5,
        label=f"k seleccionado = {k_final}",
    )
    ax.set_xticks(ks_sil)
    ax.set_xlabel("Número de clústeres (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Selección de clústeres: Silhouette Score (muestra de 3.000)")
    ax.legend()
    fig.tight_layout()
    _, imagenes["03_silueta_k.png"] = guardar_figura(fig, "03_silueta_k.png")

    # ---------- Gráfico 4: clústeres en PCA 2D ----------
    pca = PCA(n_components=2, random_state=42)
    componentes = pca.fit_transform(X)
    df_pca = pd.DataFrame(componentes, columns=["PCA1", "PCA2"])
    df_pca["Cluster"] = etiquetas
    muestra_pca = df_pca.sample(n=min(8000, len(df_pca)), random_state=42)
    centros = df_pca.groupby("Cluster")[["PCA1", "PCA2"]].mean()

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=muestra_pca,
        x="PCA1",
        y="PCA2",
        hue="Cluster",
        palette="Set2",
        alpha=0.45,
        s=14,
        ax=ax,
    )
    ax.scatter(
        centros["PCA1"],
        centros["PCA2"],
        marker="X",
        s=180,
        c="black",
        edgecolor="white",
        label="Centroides",
        zorder=5,
    )
    ax.set_title(
        f"Clientes agrupados por K-Means (k={k_final}) proyectados con PCA\n"
        f"Varianza explicada: {pca.explained_variance_ratio_.sum() * 100:.1f}%"
    )
    ax.legend(title="Clúster", loc="best")
    fig.tight_layout()
    _, imagenes["04_clusters_pca.png"] = guardar_figura(fig, "04_clusters_pca.png")

    # ---------- Gráfico 5: cantidad de registros por clúster ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    barras = ax.bar(
        [f"Clúster {i}" for i in conteos.index],
        conteos.values,
        color="#2874A6",
    )
    for barra, valor in zip(barras, conteos.values):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            f"{valor:,}\n({valor / len(etiquetas) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Cantidad de clientes")
    ax.set_title(f"Distribución de clientes por clúster (k={k_final})")
    ax.set_ylim(0, conteos.max() * 1.18)
    fig.tight_layout()
    _, imagenes["05_distribucion_clusters.png"] = guardar_figura(
        fig, "05_distribucion_clusters.png"
    )

    # ---------- Gráfico 6: perfil de clústeres ----------
    variables_perfil = [
        "Edad",
        "Renta",
        "Antiguedad",
        "Txs_promedio",
        "Txs_max",
        "Txs_std",
        "Consumo",
        "Cuentas",
        "TC",
        "Ctacte",
    ]
    variables_perfil = [v for v in variables_perfil if v in df_numerico.columns]
    perfil_z = pd.DataFrame(X, columns=df_numerico.columns, index=etiquetas)
    perfil_z = perfil_z.groupby(level=0)[variables_perfil].mean()
    perfil_original = df_cluster.groupby("_cluster")[variables_perfil].mean()
    perfil_original.index.name = "Cluster"
    perfil_original.to_csv(ARCHIVO_PERFIL, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(
        perfil_z,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Desviaciones estándar respecto de la media"},
    )
    ax.set_title(
        "Perfil de clústeres (valores estandarizados por variable)",
        fontweight="bold",
    )
    ax.set_xlabel("Variable")
    ax.set_ylabel("Clúster")
    fig.tight_layout()
    _, imagenes["06_perfil_clusters.png"] = guardar_figura(fig, "06_perfil_clusters.png")

    # ---------- Comparación de modelos ----------
    comparacion = comparar_modelos(X, k=k_final)
    imagenes.update(comparacion["imagenes"])
    print("\nComparación de modelos (muestra de", comparacion["n_muestra"], "clientes):")
    for modelo in comparacion["modelos"]:
        valor = "N/D" if np.isnan(modelo["silueta"]) else f"{modelo['silueta']:.4f}"
        print(
            f"  {modelo['nombre']:<18} silueta={valor} "
            f"clusters={modelo['clusters']} ruido={modelo['ruido']:.1f}%"
        )

    resultado = {
        "k_final": int(k_final),
        "k_codo": metricas["k_codo"],
        "k_silueta": metricas["k_silueta"],
        "silueta_final": sil_final,
        "varianza_pca": float(pca.explained_variance_ratio_.sum()),
        "conteos": {int(k): int(v) for k, v in conteos.items()},
        "filas_originales": datos["filas_originales"],
        "columnas_originales": datos["columnas_originales"],
        "filas_cluster": datos["filas_cluster"],
        "variables_cluster": datos["variables_cluster"],
        "variables_perfil": variables_perfil,
        "perfil_original": perfil_original.round(4).to_dict(orient="index"),
        "comparacion": {
            "modelos": comparacion["modelos"],
            "n_muestra": comparacion["n_muestra"],
            "eps_dbscan": comparacion["eps_dbscan"],
            "min_samples": comparacion["min_samples"],
            "varianza_pca": comparacion["varianza_pca_comparacion"],
        },
        "imagenes": imagenes,
    }
    with open(os.path.join(BASE, "resultados_finales.json"), "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    print("\nGráficos guardados en:", CARPETA_GRAFICOS)
    print("Perfil (valores originales):")
    print(perfil_original.round(2).to_string())


if __name__ == "__main__":
    main()
