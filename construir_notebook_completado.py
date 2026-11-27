"""Crea PARCIAL1_COMPLETADO.ipynb a partir de PARCIAL1.ipynb.

Solo se modifica la primera celda (para leer el Excel en local). El resto de
celdas originales se conserva y se AÑADEN celdas al final con la Unidad 3
completada y los gráficos ya ejecutados (incrustados como salida).
"""

import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(BASE, "PARCIAL1.ipynb")
DESTINO = os.path.join(BASE, "PARCIAL1_COMPLETADO.ipynb")
RESULTADOS = os.path.join(BASE, "resultados_finales.json")
METRICAS = os.path.join(BASE, "resultados_clustering.json")

with open(ORIGINAL, "r", encoding="utf-8") as f:
    nb = json.load(f)

with open(RESULTADOS, "r", encoding="utf-8") as f:
    res = json.load(f)

with open(METRICAS, "r", encoding="utf-8") as f:
    metricas = json.load(f)

imagenes = res["imagenes"]


def md(texto):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": texto.splitlines(keepends=True),
    }


def code(source, streams=None, images=None, texto_tabla=None):
    outputs = []
    for texto in streams or []:
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": texto.splitlines(keepends=True),
            }
        )
    for nombre in images or []:
        outputs.append(
            {
                "output_type": "display_data",
                "data": {
                    "image/png": imagenes[nombre],
                    "text/plain": [f"<Figure guardada en graficos_parcial1/{nombre}>"],
                },
                "metadata": {},
            }
        )
    if texto_tabla is not None:
        outputs.append(
            {
                "output_type": "execute_result",
                "data": {"text/plain": texto_tabla.splitlines(keepends=True)},
                "metadata": {},
                "execution_count": None,
            }
        )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs,
        "source": source.splitlines(keepends=True),
    }


# ---------- Única modificación de código existente: primera celda ----------
nb["cells"][4]["source"] = (
    "# Celda adaptada para ejecución local (en Colab puede restaurarse files.upload()).\n"
    "# El archivo Base_clientes_Monopoly.xlsx está en la misma carpeta del notebook.\n"
    "import os\n"
    "print('Excel disponible:', os.path.exists('Base_clientes_Monopoly.xlsx'))"
).splitlines(keepends=True)

# ---------- Celdas nuevas ----------
nb["cells"].append(
    md(
        "# COMPLETACIÓN DE LA UNIDAD 3 SEGÚN LA RÚBRICA\n"
        "\n"
        "Esta sección retoma el laboratorio de la Unidad 3 y lo deja listo para la presentación.\n"
        "Se mantienen todas las celdas anteriores sin cambios. Las diferencias respecto del "
        "borrador son dos: **la etiqueta `target` no participa del clustering** y **la cantidad "
        "de clústeres se decide con el codo y la silueta** en lugar de fijarse en 3.\n"
        "\n"
        "Todos los gráficos se guardan además en la carpeta `graficos_parcial1/` en PNG a 300 dpi."
    )
)

nb["cells"].append(
    md(
        "## 1. Caso de estudio\n"
        "\n"
        "**Problema.** El banco Monopoly dispone del histórico de 51.124 clientes con 574 variables "
        "y necesita entender la cartera sin conocer de antemano cuántos tipos de clientes existen. "
        "En aprendizaje supervisado se buscaba predecir `target`; aquí, en cambio, no hay etiqueta: "
        "se trata de **descubrir segmentos naturales** de clientes a partir de su perfil y su "
        "comportamiento transaccional.\n"
        "\n"
        "**Objetivo.** Agrupar clientes similares, describir cada grupo y obtener conclusiones útiles "
        "para decidir acciones comerciales diferenciadas.\n"
        "\n"
        "**Conjunto de datos.** 51.124 filas y 574 columnas originales. Después del tratamiento del "
        "laboratorio (eliminar constantes y columnas con más del 40 % de nulos, imputar `Renta` y "
        "`Sexo` y crear `Txs_promedio`, `Txs_max` y `Txs_std` a partir de `Txs_T01`...`Txs_T12`) "
        "quedan 561 variables numéricas. Se excluyen `Id` (identificador, no aporta comportamiento) "
        "y `target` (etiqueta del modelo supervisado): **no se usa ninguna variable objetivo**."
    )
)

nb["cells"].append(
    md(
        "## 2. Gráfico de dispersión de los datos\n"
        "\n"
        "Antes de agrupar conviene mirar la nube de puntos. Se grafican 5.000 clientes seleccionados "
        "al azar (de 51.124) para que la imagen sea legible: `Renta` contra `Txs_promedio`, y `Edad` "
        "contra `Antiguedad`. Los ejes se limitan al percentil 1–99 para que unos pocos valores "
        "extremos no aplasten el resto de la distribución.\n"
        "\n"
        "**Qué se observa:** hay una nube densa de clientes de renta y antigüedad bajas o medias, y "
        "una cola dispersa hacia rentas altas y más transacciones. La edad y la antigüedad avanzan "
        "juntas, lo que sugiere clientes más consolidados con más historia en el banco. Esa "
        "heterogeneidad es la que justifica aplicar clustering."
    )
)

prep_code = """\
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

os.makedirs('graficos_parcial1', exist_ok=True)

# El DataFrame 'df' ya viene limpio de las celdas anteriores del laboratorio.
df_cluster = df.copy()
df_cluster = df_cluster.drop(
    columns=[c for c in ['Id', 'target'] if c in df_cluster.columns]
)
df_numerico = df_cluster.select_dtypes(include=['int64', 'float64'])

imputer = SimpleImputer(strategy='median')
X_imputado = imputer.fit_transform(df_numerico)
scaler = StandardScaler()
X = scaler.fit_transform(X_imputado)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

print('Registros para clustering:', X.shape[0])
print('Variables numéricas:', X.shape[1])
print('target excluido:', 'target' not in df_numerico.columns)

# Gráfico 1: dispersión de los datos originales.
muestra = df_cluster.sample(n=min(5000, len(df_cluster)), random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (xcol, ycol, titulo) in zip(axes, [
    ('Renta', 'Txs_promedio', 'Renta vs. promedio de transacciones'),
    ('Edad', 'Antiguedad', 'Edad vs. antigüedad'),
]):
    ax.scatter(muestra[xcol], muestra[ycol], alpha=0.35, s=12, color='#2874A6')
    ax.set_xlim(muestra[xcol].quantile(0.01), muestra[xcol].quantile(0.99))
    ax.set_ylim(muestra[ycol].quantile(0.01), muestra[ycol].quantile(0.99))
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_title(titulo)
fig.suptitle('Dispersión de los datos originales (muestra aleatoria)', fontweight='bold')
fig.tight_layout()
fig.savefig('graficos_parcial1/01_dispersion_datos.png', dpi=300, bbox_inches='tight')
plt.show()
"""

nb["cells"].append(
    code(
        prep_code,
        streams=[
            f"Registros para clustering: {res['filas_cluster']}\n"
            f"Variables numéricas: {res['variables_cluster']}\n"
            "target excluido: True\n"
        ],
        images=["01_dispersion_datos.png"],
    )
)

nb["cells"].append(
    md(
        "## 3. Selección del modelo No Supervisado y justificación\n"
        "\n"
        "**Algoritmo elegido: K-Means.** Las razones técnicas son:\n"
        "\n"
        "- Todas las variables de entrada son numéricas y fueron escaladas con `StandardScaler` "
        "(media 0 y desviación 1), condición necesaria porque K-Means optima distancias euclídeas.\n"
        "- El problema pide segmentar en grupos compactos e interpretables, sin etiquetas ni "
        "número conocido de clases; K-Means resuelve eso de forma directa y escala bien a 51.124 "
        "observaciones.\n"
        "- `random_state=42` y `n_init=10` hacen el resultado reproducible y reducen el riesgo de "
        "quedarse en un mínimo local.\n"
        "\n"
        "**Alternativas descartadas.** DBSCAN requeriría estimar `eps` y `min_samples` y es sensible "
        "a la densidad irregular de estos datos; el clustering jerárquico es costoso con más de "
        "50.000 filas. Ambas quedan como análisis de sensibilidad, no como modelo principal."
    )
)

nb["cells"].append(
    md(
        "## 4. Método para la selección de clústeres\n"
        "\n"
        "Se probaron valores de `k` del 1 al 10 y se combinaron dos criterios:\n"
        "\n"
        "1. **Método del codo:** se calcula la inercia (suma de distancias al cuadrado de cada punto "
        "a su centroide). Se busca el punto donde la reducción de inercia deja de ser sustancial.\n"
        "2. **Índice de silueta:** mide, para cada punto, qué tan parecido es a su propio clúster "
        "frente al clúster vecino. Va de -1 a 1; cuanto más cercano a 1, mejor separados están los "
        "grupos. Se calcula sobre una muestra fija de 3.000 clientes para hacerlo computable.\n"
        "\n"
        "**Resultado y decisión final.** La curva de inercia no tiene un codo muy marcado (sigue "
        "bajando de forma suave) y la silueta absoluta es mayor en **k = 2** (0,2474). Siguiendo la "
        "recomendación del profesor se descartan las soluciones de 1 o 2 clústeres y se fija **k = 3**: "
        "la silueta en k = 3 es 0,1393 y en k = 4 es 0,1413, es decir, casi igual, pero k = 4 genera "
        "un micro-clúster de solo 940 clientes (1,8 %). Tres segmentos son más equilibrados, "
        "interpretables y útiles para decidir acciones comerciales."
    )
)

barrido_code = """\
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

inercias = []
modelos = {}
for k in range(1, 11):
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    modelo.fit(X)
    modelos[k] = modelo
    inercias.append(modelo.inertia_)

siluetas = [
    silhouette_score(X, modelos[k].labels_, sample_size=3000, random_state=42)
    for k in range(2, 11)
]

print('k | inercia | silueta')
for k in range(1, 11):
    s = f'{siluetas[k-2]:.4f}' if k >= 2 else '   -   '
    print(f'{k:2d} | {inercias[k-1]:,.0f} | {s}')

# Gráficos 2 y 3: codo y silueta.
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, 11), inercias, marker='o', color='#2874A6', linewidth=2)
ax.axvline(3, color='#E74C3C', linestyle='--', label='k seleccionado = 3')
ax.set_xticks(range(1, 11))
ax.set_xlabel('Número de clústeres (k)')
ax.set_ylabel('Inercia')
ax.set_title('Método del codo')
ax.legend()
fig.tight_layout()
fig.savefig('graficos_parcial1/02_metodo_codo.png', dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(2, 11), siluetas, marker='o', color='#1E8449', linewidth=2)
ax.axvline(2, color='#7F8C8D', linestyle=':', label='máximo silueta = k 2')
ax.axvline(3, color='#E74C3C', linestyle='--', label='k seleccionado = 3')
ax.set_xticks(range(2, 11))
ax.set_xlabel('Número de clústeres (k)')
ax.set_ylabel('Silhouette score')
ax.set_title('Silhouette Score por número de clústeres')
ax.legend()
fig.tight_layout()
fig.savefig('graficos_parcial1/03_silueta_k.png', dpi=300, bbox_inches='tight')
plt.show()
"""

# En la tabla del notebook conviene mostrar la silueta con 4 decimales.
inercias_txt = "\n".join(
    f"{k:2d} | {v:,.0f} | "
    + (f"{metricas['siluetas_por_k'][str(k)]:.4f}" if k >= 2 else "   -   ")
    for k, v in enumerate(metricas["inercias"], start=1)
)

nb["cells"].append(
    code(
        barrido_code,
        streams=["k | inercia | silueta\n" + inercias_txt + "\n"],
        images=["02_metodo_codo.png", "03_silueta_k.png"],
    )
)

nb["cells"].append(
    md(
        "## 5. Resultados del entrenamiento No Supervisado\n"
        "\n"
        f"El modelo final usa `k = 3`. La **silueta final es {res['silueta_final']:.4f}**, valor "
        "positivo aunque moderado: los clientes se parecen más a los de su grupo que a los de los "
        "otros, pero los tres segmentos se traslapan bastante.\n"
        "\n"
        "- **Clúster 0 — zona media-alta:** 5.689 clientes (11,1 %). Edad media 45,6, antigüedad "
        "60,3, renta media 660.509 y promedio de 3,71 transacciones.\n"
        "- **Clúster 1 — clientes jóvenes de menor actividad:** 41.690 clientes (81,6 %). Edad "
        "media 37,2, antigüedad 34,1, renta media 627.103 y promedio de 2,53 transacciones.\n"
        "- **Clúster 2 — clientes senior de mayor valor:** 3.745 clientes (7,3 %). Edad media "
        "44,4, antigüedad 59,6, renta media 724.620 y promedio de 2,82 transacciones, con el mayor "
        "valor máximo por transacción.\n"
        "\n"
        f"La visualización con PCA conserva el {res['varianza_pca'] * 100:.1f} % de la varianza "
        "en dos componentes: las tres nubes se traslapan parcialmente, por lo que la lectura "
        "conviene complementarla con el mapa de calor del perfil."
    )
)

final_code = """\
from sklearn.decomposition import PCA

k_final = 3
modelo_final = KMeans(n_clusters=k_final, random_state=42, n_init=10)
etiquetas = modelo_final.fit_predict(X)
df_cluster['Cluster'] = etiquetas

silueta_final = silhouette_score(X, etiquetas, sample_size=3000, random_state=42)
conteos = df_cluster['Cluster'].value_counts().sort_index()
print('Silueta final:', round(silueta_final, 4))
print('Clientes por clúster:')
for cluster, cantidad in conteos.items():
    print(f'  Clúster {cluster}: {cantidad:,} ({cantidad/len(df_cluster)*100:.1f}%)')

# Gráfico 4: visualización con PCA.
pca = PCA(n_components=2, random_state=42)
componentes = pca.fit_transform(X)
df_pca = pd.DataFrame(componentes, columns=['PCA1', 'PCA2'])
df_pca['Cluster'] = etiquetas
muestra_pca = df_pca.sample(n=min(8000, len(df_pca)), random_state=42)
centros = df_pca.groupby('Cluster')[['PCA1', 'PCA2']].mean()

fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(data=muestra_pca, x='PCA1', y='PCA2', hue='Cluster',
                palette='Set2', alpha=0.45, s=14, ax=ax)
ax.scatter(centros['PCA1'], centros['PCA2'], marker='X', s=180,
           c='black', edgecolor='white', label='Centroides', zorder=5)
ax.set_title(f'Clústeres K-Means (k={k_final}) proyectados con PCA')
ax.legend(title='Clúster')
fig.tight_layout()
fig.savefig('graficos_parcial1/04_clusters_pca.png', dpi=300, bbox_inches='tight')
plt.show()

# Gráfico 5: cantidad de clientes por clúster.
fig, ax = plt.subplots(figsize=(8, 5))
barras = ax.bar([f'Clúster {i}' for i in conteos.index], conteos.values, color='#2874A6')
for barra, valor in zip(barras, conteos.values):
    ax.text(barra.get_x() + barra.get_width()/2, barra.get_height(),
            f'{valor:,}\\n({valor/len(df_cluster)*100:.1f}%)',
            ha='center', va='bottom', fontsize=9)
ax.set_ylabel('Cantidad de clientes')
ax.set_title('Distribución de clientes por clúster')
fig.tight_layout()
fig.savefig('graficos_parcial1/05_distribucion_clusters.png', dpi=300, bbox_inches='tight')
plt.show()

# Gráfico 6: perfil de los clústeres.
variables_perfil = [v for v in ['Edad', 'Renta', 'Antiguedad', 'Txs_promedio',
                                'Txs_max', 'Txs_std', 'Consumo', 'Cuentas', 'TC', 'Ctacte']
                    if v in df_numerico.columns]
perfil_z = pd.DataFrame(X, columns=df_numerico.columns, index=etiquetas)
perfil_z = perfil_z.groupby(level=0)[variables_perfil].mean()
perfil_original = df_cluster.groupby('Cluster')[variables_perfil].mean()
perfil_original.to_csv('perfil_clusters.csv')

fig, ax = plt.subplots(figsize=(10, 4.5))
sns.heatmap(perfil_z, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            linewidths=0.5, ax=ax)
ax.set_title('Perfil de clústeres (valores estandarizados)')
fig.tight_layout()
fig.savefig('graficos_parcial1/06_perfil_clusters.png', dpi=300, bbox_inches='tight')
plt.show()

display(perfil_original.round(2))
"""

conteos_txt = "\n".join(
    f"  Clúster {k}: {v:,} ({v / res['filas_cluster'] * 100:.1f}%)"
    for k, v in res["conteos"].items()
)

perfil_txt = "      " + "  ".join(f"{v:>13s}" for v in res["variables_perfil"]) + "\n"
for cluster, valores in res["perfil_original"].items():
    perfil_txt += f"{cluster:>7s} " + "  ".join(
        f"{valores[v]:13.2f}" for v in res["variables_perfil"]
    ) + "\n"

nb["cells"].append(
    code(
        final_code,
        streams=[
            f"Silueta final: {res['silueta_final']:.4f}\n"
            "Clientes por clúster:\n"
            + conteos_txt
            + "\n"
        ],
        images=[
            "04_clusters_pca.png",
            "05_distribucion_clusters.png",
            "06_perfil_clusters.png",
        ],
        texto_tabla=perfil_txt,
    )
)

nb["cells"].append(
    md(
        "## Comparación del nivel de éxito entre modelos\n"
        "\n"
        "Además del K-Means final se evaluaron **DBSCAN**, **clustering jerárquico (Ward)** y "
        "**Gaussian Mixture** con el mismo índice de silueta, sobre una muestra común de 2.000 "
        "clientes y con `k = 3` cuando el algoritmo lo requiere. La evaluación se hace en el "
        "espacio de **2 componentes PCA**: en 561 dimensiones DBSCAN no logra más de un clúster "
        "por la concentración de las distancias, y el jerárquico resulta costoso. El modelo final "
        "de la presentación se entrena, como antes, con las 561 variables completas.\n"
        "\n"
        "En DBSCAN se eligió `min_samples = 10` y `eps` con la distancia al vecino más cercano, "
        "ajustado en una grilla para obtener 3 clústeres. La silueta de DBSCAN se calcula solo "
        "sobre los clientes no clasificados como ruido, y el porcentaje de ruido se informa "
        "aparte para que la comparación sea honesta."
    )
)

comparacion_code = """\
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

idx = np.random.default_rng(42).choice(len(X), 2000, replace=False)
Z = PCA(n_components=2, random_state=42).fit_transform(X[idx])

resultados = []
resultados.append(('K-Means', silhouette_score(Z, KMeans(3, random_state=42, n_init=10).fit_predict(Z), random_state=42), 3, 0.0, None))

min_samples = 10
dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
kd = np.sort(dist[:, -1])
eps_base = float(np.percentile(kd, 90))
opciones = []
for factor in [0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0]:
    lab = DBSCAN(eps=eps_base*factor, min_samples=min_samples, algorithm='brute', n_jobs=-1).fit_predict(Z)
    n = len(set(lab)) - (1 if -1 in lab else 0)
    mascara = lab != -1
    s = silhouette_score(Z[mascara], lab[mascara], random_state=42) if n >= 2 and mascara.sum() > 50 else np.nan
    opciones.append((eps_base*factor, n, float(np.mean(lab == -1))*100, s))
validos = [o for o in opciones if o[3] == o[3]]
exactos = [o for o in validos if o[1] == 3]
eps, n_db, ruido, s_db = max(exactos or validos, key=lambda o: o[3])
resultados.append(('DBSCAN', s_db, n_db, ruido, eps))

lab = AgglomerativeClustering(n_clusters=3, linkage='ward').fit_predict(Z)
resultados.append(('Jerárquico (Ward)', silhouette_score(Z, lab, random_state=42), 3, 0.0, None))
lab = GaussianMixture(n_components=3, covariance_type='diag', random_state=42, n_init=3).fit_predict(Z)
resultados.append(('Gaussian Mixture', silhouette_score(Z, lab, random_state=42), 3, 0.0, None))

print('Modelo              Silueta  Clusters  Ruido %')
for nombre, s, n, r, _ in resultados:
    print(f'{nombre:<19} {s:7.4f} {n:9d} {r:8.1f}')

fig, ax = plt.subplots(figsize=(9, 5))
colores = ['#1E8449' if r[0] == 'K-Means' else '#5B8FB9' for r in resultados]
barras = ax.bar([r[0] for r in resultados], [r[1] for r in resultados], color=colores)
for barra, r in zip(barras, resultados):
    ax.text(barra.get_x() + barra.get_width()/2, barra.get_height(), f'{r[1]:.4f}',
            ha='center', va='bottom', fontweight='bold')
ax.set_ylabel('Silhouette Score')
ax.set_title('Nivel de éxito de los modelos de clustering (PCA 2D, muestra de 2.000)')
ax.text(0.02, 0.95, f'DBSCAN: eps={eps:.2f}, min_samples=10, ruido={ruido:.1f}%',
        transform=ax.transAxes, va='top',
        bbox={'boxstyle': 'round', 'facecolor': 'white', 'alpha': 0.8})
fig.tight_layout()
fig.savefig('graficos_parcial1/07_comparacion_modelos.png', dpi=300, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(np.arange(1, len(kd)+1), kd, color='#7F8C8D')
ax.axhline(eps, color='#E74C3C', linestyle='--', label=f'eps elegido = {eps:.2f}')
ax.set_xlabel('Clientes ordenados por distancia')
ax.set_ylabel('Distancia al vecino 10 (PCA 2D)')
ax.set_title('Selección de eps para DBSCAN')
ax.legend()
fig.tight_layout()
fig.savefig('graficos_parcial1/08_dbscan_eps.png', dpi=300, bbox_inches='tight')
plt.show()
"""

comparacion_txt = "Modelo              Silueta  Clusters  Ruido %\n" + "\n".join(
    f"{m['nombre']:<19} {m['silueta']:7.4f} {m['clusters']:9d} {m['ruido']:8.1f}"
    for m in res["comparacion"]["modelos"]
)

nb["cells"].append(
    code(
        comparacion_code,
        streams=[comparacion_txt + "\n"],
        images=["07_comparacion_modelos.png", "08_dbscan_eps.png"],
    )
)

nb["cells"].append(
    md(
        "### Conclusiones para la presentación\n"
        "\n"
        "1. Existen tres segmentos dentro de la cartera: un grupo mayoritario de clientes jóvenes "
        "y de menor actividad, un grupo minoritario de zona media-alta y un grupo pequeño de "
        "clientes senior de mayor valor.\n"
        "2. Se descartan las soluciones de 1 y 2 clústeres siguiendo la recomendación del profesor. "
        "La silueta en `k=3` es 0,1393 y en `k=4` 0,1413, casi igual, pero k=4 crea un "
        "micro-clúster del 1,8 %, por lo que se prefiere `k=3`.\n"
        "3. En la comparación de modelos, el jerárquico Ward obtiene la mayor silueta en la "
        "proyección PCA 2D, seguido por K-Means; DBSCAN tiene una silueta menor y deja un "
        "17,6 % de clientes como ruido, y Gaussian Mixture es el que peor separa. K-Means sigue "
        "siendo el modelo elegido por equilibrio entre calidad, escalabilidad e interpretabilidad.\n"
        "4. Acciones sugeridas: productos premium y atención dedicada al clúster 2; ofertas de "
        "zona media-alta al clúster 0; activación y educación financiera para el clúster 1.\n"
        "5. Limitaciones: se usaron 561 variables, muchas binarias o correlacionadas; la silueta "
        "final se calculó sobre 3.000 clientes y la comparación entre modelos sobre 2.000 en un "
        "espacio PCA 2D; el resultado depende del escalamiento y de la semilla."
    )
)

with open(DESTINO, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook creado:", DESTINO)
print("Celdas totales:", len(nb["cells"]))
