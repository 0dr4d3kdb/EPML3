# Guía de estudio — Presentación de Machine Learning No Supervisado (Unidad 3)

Material para estudiar y armar las diapositivas. Todos los números salieron de la ejecución real sobre `Base_clientes_Monopoly.xlsx`.

## Resumen para memorizar

| Dato | Valor |
|---|---|
| Clientes | 51.124 |
| Columnas originales | 574 |
| Variables usadas en el clustering | 561 numéricas (sin `Id` ni `target`) |
| Modelo final | K-Means (`random_state=42`, `n_init=10`) |
| Cantidad de clústeres elegida | **k = 3** (recomendación del profesor: descartar 1 y 2) |
| Silueta final | **0,1393** |
| Clúster 0 | 5.689 clientes (11,1 %) — zona media-alta, más transacciones |
| Clúster 1 | 41.690 clientes (81,6 %) — clientes jóvenes de menor actividad |
| Clúster 2 | 3.745 clientes (7,3 %) — clientes senior de mayor valor |
| Varianza conservada por PCA (2 componentes) | 11,6 % |
| Comparación de modelos (PCA 2D, 2.000 clientes) | Ward 0,6329 > K-Means 0,5871 > DBSCAN 0,4684 > GMM 0,4090 |

---

## 1. Caso de estudio

### Qué problema se analiza

En las unidades anteriores el objetivo era **supervisado**: se quería predecir la variable `target` (cliente potencial o no) usando clasificadores y, después, regresores. En esta unidad cambia la pregunta: ya no hay una respuesta conocida. Se busca **descubrir patrones ocultos** en la cartera de clientes del banco Monopoly, sin decirle al algoritmo qué grupo debería formar.

> Frase para decir: *"No queremos predecir una etiqueta, queremos descubrir cuántos tipos de clientes hay y cómo se diferencian"*.

### Objetivo del análisis

1. Agrupar clientes con perfiles y comportamientos similares.
2. Describir cada grupo con variables entendibles (edad, renta, antigüedad, transacciones).
3. Sacar conclusiones accionables para el banco (a quién ofrecer productos premium, a quién activar).

### Características del conjunto de datos

- **51.124 filas** (clientes) y **574 columnas** originales.
- Variables demográficas y de producto: `Edad`, `Renta`, `Antiguedad`, `Sexo`, `Region`, `Subsegmento`, `Cuentas`, `TC`, `Ctacte`, `Consumo`, `Hipotecario`, etc.
- Historial mensual de 12 períodos (`T01` a `T12`): transacciones (`Txs_*`), importes (`Fac_*`), uso de canales (`UsoL1`, `UsoL2`), flags de actividad, pagos, etc.
- Variable objetivo `target`: **no se usa en esta etapa**.

### Tratamiento previo (heredado del laboratorio)

1. Se eliminan columnas constantes (`nunique() > 1`) y columnas con más del 40 % de nulos.
2. Se imputan los nulos de `Renta` con la **mediana** y los de `Sexo` con la categoría `SinDato`.
3. Se reducen los 12 períodos a tres indicadores agregados: `Txs_promedio`, `Txs_max` y `Txs_std` (promedio, máximo y desviación de `Txs_T01`...`Txs_T12`).

**Conteos exactos:** solo se eliminó una columna constante (`CambioPin`): 574 → 573. Ninguna columna superó el 40 % de nulos (el máximo fue 37,9 %). De esas 573 columnas, 13 son categóricas (`Sexo` e `IndRev_T01`...`IndRev_T12`) y no entran al clustering; restando también `Id` y `target` quedan 558 variables numéricas, a las que se suman los 3 agregados de transacciones → **561**.

### Preparación específica para clustering

- Se descarta `Id` (identificador: no describe comportamiento).
- Se descarta `target` (es una etiqueta; usarla sería "filtrar" la respuesta).
- Se seleccionan solo variables numéricas → **561 variables**.
- Se imputan los nulos restantes con la mediana y se aplica `StandardScaler` (media 0, desviación 1).

> Matriz final de entrenamiento no supervisado: **51.124 × 561**.

---

## 2. Gráfico de dispersión de los datos

**Archivo:** `graficos_parcial3/01_dispersion_datos.png`

### Qué muestra

Dos paneles con una muestra aleatoria de 5.000 clientes (de 51.124) para que la nube sea legible:

1. **Renta vs. `Txs_promedio`** (eje X: renta; eje Y: promedio de transacciones).
2. **Edad vs. `Antiguedad`**.

Los ejes se cortan en el percentil 1 y 99 para que unos pocos valores extremos no destruyan la escala visual.

### Patrones que se pueden comentar

- Hay una **nube densa** en valores bajos/medios de renta y pocas transacciones: es la mayoría de los clientes.
- Existe una **cola dispersa** hacia rentas altas y más transacciones: clientes con mayor actividad.
- Edad y antigüedad avanzan juntas: los clientes de más edad suelen tener más años en el banco.
- Esa heterogeneidad (nube densa + cola + relación entre variables) es la señal de que puede haber **agrupaciones naturales** y justifica pasar a clustering.

> Frase para decir: *"A simple vista ya se intuyen zonas distintas: una concentración de clientes de baja actividad y una cola de clientes más activos; el clustering nos permite confirmarlo con criterios numéricos"*.

---

## 3. Selección del modelo No Supervisado y justificación

### Algoritmo elegido: K-Means

K-Means divide los datos en `k` grupos buscando que cada cliente quede lo más cerca posible del centroide de su grupo. Itera entre dos pasos:

1. **Asignar** cada observación al centroide más cercano (distancia euclídea).
2. **Actualizar** los centroides con la media de los clientes asignados.

Repite hasta que las asignaciones dejan de cambiar. Lo que minimiza es la **inercia**: la suma de distancias al cuadrado dentro de cada clúster.

### Por qué K-Means en este caso

| Razón | Explicación |
|---|---|
| Naturaleza de los datos | Después del tratamiento, todas las variables de entrada son numéricas. |
| Escalamiento | Se aplicó `StandardScaler`, indispensable porque K-Means usa distancias: sin escalar, `Renta` dominaría por su magnitud. |
| Escalabilidad | 51.124 filas y 561 variables son manejables para K-Means; no hace falta una matriz de distancias completa. |
| Interpretabilidad | Los centroides se traducen directamente en el "cliente promedio" de cada segmento. |
| Reproducibilidad | `random_state=42` y `n_init=10` (10 inicializaciones) reducen el efecto de empezar en un mal punto. |

### Alternativas evaluadas

- **DBSCAN:** agrupa por densidad y detecta outliers, pero exige elegir `eps` y `min_samples`; con densidades tan dispares deja un 17,7 % de clientes como ruido (ver sección 6).
- **Clustering jerárquico (Ward):** da la mejor silueta en la comparación en 2D, pero calcular y almacenar distancias para 51.124 clientes en 561 dimensiones es costoso.
- **Gaussian Mixture:** modelo probabilístico; en la comparación tuvo la silueta más baja.

> K-Means sigue siendo el modelo principal por equilibrio entre calidad, velocidad e interpretabilidad. Los otros se usan como contraste.

---

## 4. Método para la selección de clústeres

Se probaron valores de `k` entre 1 y 10 con dos criterios complementarios.

### 4.1 Método del codo

La **inercia** es la suma, para todos los clientes, del cuadrado de la distancia entre el cliente y el centroide de su clúster. Siempre baja al aumentar `k`, así que no sirve elegir "el menor". Se busca el **codo**: el punto donde la bajada deja de ser grande.

| k | Inercia |
|---:|---:|
| 1 | 28.680.564 |
| 2 | 27.493.033 |
| 3 | 26.592.392 |
| 4 | 25.831.416 |
| 5 | 25.179.095 |
| 6 | 24.572.583 |
| 7 | 24.185.917 |
| 8 | 23.923.337 |
| 9 | 23.668.803 |
| 10 | 23.460.508 |

**Lectura:** la curva baja de forma suave, sin un quiebre evidente. El criterio automático de "mayor distancia a la recta que une los extremos" ubica la rodilla en `k = 6`, pero las ganancias a partir de `k = 3` son pequeñas.

### 4.2 Índice de silueta

Para cada cliente `i`:

- `a(i)` = distancia media a los demás clientes de **su** clúster (cohesión).
- `b(i)` = distancia media al clúster vecino más cercano (separación).
- `s(i) = (b(i) - a(i)) / max(a(i), b(i))`.

El promedio de `s(i)` es el Silhouette Score: cercano a **1** = grupos bien separados; cercano a **0** = grupos mezclados; negativo = clientes mal asignados.

Valores obtenidos (muestra fija de 3.000 clientes, `random_state=42`):

| k | Silueta |
|---:|---:|
| 2 | 0,2474 (máximo absoluto) |
| 3 | **0,1393 (seleccionado)** |
| 4 | 0,1413 |
| 5 | 0,1227 |
| 6 | 0,1166 |
| 7 | 0,1084 |
| 8 | 0,0351 |
| 9 | 0,0364 |
| 10 | 0,0247 |

### 4.3 Decisión final: k = 3

El profesor aconsejó **descartar las soluciones de 1 y 2 clústeres** y trabajar entre 3 y 4. Se aplicó ese consejo:

1. Se descarta `k = 2` aunque tenga la silueta más alta (0,2474), porque un solo cambio de grupo apenas distingue perfiles de negocio.
2. Se comparan `k = 3` (silueta 0,1393) y `k = 4` (silueta 0,1413): la diferencia es de solo 0,0020.
3. Con `k = 4` aparece un **micro-clúster de 940 clientes (1,8 %)**, difícil de gestionar y poco estable. Con `k = 3` los tamaños son 11,1 %, 81,6 % y 7,3 %, más equilibrados.
4. Tres segmentos son suficientes para accionar comercialmente sin sobresegmentar.

> Guion para decir: *"La silueta pura favorecía k=2, pero siguiendo la observación del profesor nos quedamos entre 3 y 4; entre ambos elegimos 3 porque k=4 prácticamente no mejora la métrica y crea un grupo minúsculo"*.

---

## 5. Resultados del entrenamiento No Supervisado

### Métrica final

- **Silueta del modelo final (`k=3`): 0,1393.**
- Interpretación: valor positivo pero moderado. Los clientes se parecen más a los de su grupo que a los de los otros, aunque los tres segmentos se traslapan bastante.

### Tamaño de los clústeres

| Clúster | Clientes | Porcentaje |
|---:|---:|---:|
| 0 | 5.689 | 11,1 % |
| 1 | 41.690 | 81,6 % |
| 2 | 3.745 | 7,3 % |

### Perfil promedio (valores originales)

| Variable | Clúster 0 | Clúster 1 | Clúster 2 |
|---|---:|---:|---:|
| Edad | 45,63 | 37,24 | 44,44 |
| Renta | 660.509,23 | 627.102,50 | 724.620,21 |
| Antiguedad | 60,28 | 34,12 | 59,63 |
| Txs_promedio | 3,71 | 2,53 | 2,82 |
| Txs_max | 7,77 | 7,17 | 8,56 |
| Txs_std | 1,96 | 2,25 | 2,62 |

### Interpretación

**Clúster 0 — "zona media-alta" (11,1 %).** Edad y antigüedad altas, renta intermedia-alta y **el mayor promedio de transacciones (3,71)**. Son clientes consolidados y muy activos.

**Clúster 1 — "clientes jóvenes de menor actividad" (81,6 %).** Más jóvenes, menos antigüedad, menor renta y la menor actividad transaccional. Es el grueso de la cartera.

**Clúster 2 — "clientes senior de mayor valor" (7,3 %).** Renta más alta (724.620), antigüedad elevada y **el mayor valor máximo por transacción (8,56)**, aunque su promedio de transacciones es menor que el del clúster 0. Grupo pequeño y valioso.

### Visualizaciones

- `04_clusters_pca.png`: proyección PCA 2D coloreada por clúster. Conserva el **11,6 %** de la varianza; por eso las tres nubes se traslapan: la separación real ocurre en las 561 dimensiones.
- `05_distribucion_clusters.png`: barras con tamaños y porcentajes de los tres clústeres.
- `06_perfil_clusters.png`: mapa de calor con medias estandarizadas; rojo = por encima de la media general, azul = por debajo.

### Conclusiones finales

1. La cartera no es homogénea: existen **tres segmentos** con perfiles distintos.
2. `k = 3` es la decisión acordada con la recomendación del profesor y es útil para el negocio, sin caer en micro-clústeres.
3. Acciones concretas:
   - **Clúster 2:** productos premium, beneficios por antigüedad y atención dedicada.
   - **Clúster 0:** ofertas de zona media-alta y estímulo a la frecuencia de uso.
   - **Clúster 1:** campañas de activación, educación financiera y *cross-selling* de bajo riesgo.
4. Limitaciones:
   - Se usaron 561 variables, muchas binarias y correlacionadas.
   - La silueta final se calculó sobre 3.000 clientes por coste computacional.
   - El resultado depende del escalamiento y de la semilla.
   - `target` no intervino en el entrenamiento; podría usarse después como **validación externa**, nunca para formar los clústeres.

---

## 6. Extra: comparación del "nivel de éxito" entre modelos

**Archivos:** `graficos_parcial3/07_comparacion_modelos.png` y `graficos_parcial3/08_dbscan_eps.png`.

Se evaluaron cuatro algoritmos con el **mismo índice (Silhouette Score)** sobre una **muestra común de 2.000 clientes** escalados y proyectados a **2 componentes PCA** (12,8 % de varianza en esa muestra). Se usa PCA 2D porque en 561 dimensiones DBSCAN no consigue más de un clúster —las distancias se concentran— y el jerárquico es muy costoso. El modelo final de la presentación se entrena igualmente con las 561 variables completas.

| Modelo | Silueta (PCA 2D) | Clústeres | Ruido |
|---|---:|---:|---:|
| Jerárquico (Ward) | **0,6329** | 3 | 0 % |
| K-Means (elegido) | 0,5871 | 3 | 0 % |
| DBSCAN | 0,4684 | 3 | 17,7 % |
| Gaussian Mixture | 0,4090 | 3 | 0 % |

- DBSCAN usó `min_samples = 10` y `eps ≈ 0,70`, elegido con el gráfico de distancia al vecino 10 y ajustado en una grilla para obtener 3 clústeres (ver `08_dbscan_eps.png`). Su silueta se calcula **excluyendo los puntos de ruido**, y el 17,7 % de ruido se informa aparte para que la comparación sea honesta.
- Ward obtiene la silueta más alta en 2D, pero no escala bien a los 51.124 clientes en 561 dimensiones. K-Means queda muy cerca y es el modelo final por equilibrio entre calidad, velocidad e interpretabilidad.
- Gaussian Mixture queda último: sus componentes gaussianas no se ajustan bien a esta nube de clientes.

> Frase para decir: *"Comparamos los modelos con la misma métrica y la misma muestra: Ward y K-Means lideran, DBSCAN deja ruido y GMM separa peor; aun así elegimos K-Means por ser escalable y fácil de explicar al banco"*.

---

## Guion sugerido por diapositiva

| Diapositiva | Título | Qué mostrar | Qué decir en 30 segundos |
|---|---|---|---|
| 1 | Caso de estudio | Logo + resumen del dataset | "Segmentamos 51.124 clientes del banco sin usar la etiqueta; el objetivo es descubrir tipos de clientes". |
| 2 | Dispersión de datos | `01_dispersion_datos.png` | "Ya se ve una nube densa y una cola de mayor actividad; eso motiva el clustering". |
| 3 | Modelo elegido | K-Means + lista de razones | "Elegimos K-Means porque los datos son numéricos y escalados, escala bien y da centroides interpretables". |
| 4 | Selección de clústeres | `02_metodo_codo.png` + `03_silueta_k.png` | "Probamos k de 1 a 10; por consejo del profesor descartamos 1 y 2 y elegimos k=3: k=4 no mejora la silueta y crea un micro-clúster". |
| 5 | Resultados | `04_clusters_pca.png`, `05_distribucion_clusters.png`, `06_perfil_clusters.png` | "Tres segmentos: 82 % jóvenes de baja actividad, 11 % zona media-alta y 7 % senior de mayor valor; acciones para cada uno". |
| 6 | Comparación de modelos | `07_comparacion_modelos.png` (+ `08_dbscan_eps.png` si preguntan) | "Comparamos con silueta sobre una muestra común: Ward y K-Means lideran, DBSCAN deja 18 % de ruido y GMM separa peor; nos quedamos con K-Means". |

## Posibles preguntas del profesor y respuestas cortas

- **¿Por qué no usaron `target`?** Porque es aprendizaje no supervisado: usarlo sería filtrar la respuesta y los clústeres dejarían de ser naturales.
- **¿Qué es la inercia?** La suma de distancias al cuadrado de cada punto a su centroide. Cuanto menor, más compactos los grupos, pero siempre baja al aumentar `k`.
- **¿Por qué k=3 si la silueta máxima era k=2?** Siguiendo su recomendación de descartar 1 y 2 clústeres; además, k=2 solo separa dos perfiles muy generales, mientras que k=3 permite acciones comerciales diferenciadas sin sobresegmentar.
- **¿Por qué no k=4?** La silueta sube solo de 0,1393 a 0,1413 y aparece un micro-clúster de 940 clientes (1,8 %), poco estable y difícil de accionar.
- **¿Qué significa silueta 0,1393?** Separación positiva pero moderada: los puntos se parecen más a su grupo que al vecino, aunque los grupos se traslapan.
- **¿Por qué escalaron los datos?** K-Means usa distancias euclídeas; sin escalamiento, `Renta` dominaría la distancia por su magnitud.
- **¿Por qué la comparación de modelos se hizo en PCA 2D y no en las 561 variables?** Para que DBSCAN y el jerárquico fueran computables y la comparación justa; el modelo final sí se entrenó con las 561 variables.
- **¿Qué modelo tuvo mejor silueta en la comparación?** Ward (0,6329), seguido muy de cerca por K-Means (0,5871). Se eligió K-Means por escalabilidad e interpretabilidad.
- **¿Cómo se eligió `eps` en DBSCAN?** Con el gráfico de distancia al vecino 10 y una grilla; el valor final ≈ 0,70 produce 3 clústeres con 17,7 % de ruido.
- **¿Qué significa que PCA conserve solo el 11,6 %?** Que dos dimensiones no bastan para resumir 561 variables; el gráfico es una ventana visual, el clustering se hizo en el espacio completo.
- **¿Qué harían para mejorar?** Reducir variables correlacionadas antes de agrupar, probar otras semillas y validar los segmentos con `target` como control externo.

---

## Archivos generados

| Archivo | Contenido |
|---|---|
| `PARCIAL_COMPLETADO.ipynb` | Copia del laboratorio con la Unidad 3 completada (`k=3`), comparación de modelos y figuras incrustadas. `PARCIAL1.ipynb` queda intacto. |
| `graficos_parcial3/01_dispersion_datos.png` | Dispersión de los datos originales. |
| `graficos_parcial3/02_metodo_codo.png` | Inercia vs. k (línea en k=3). |
| `graficos_parcial3/03_silueta_k.png` | Silueta vs. k (máximo en k=2, selección en k=3). |
| `graficos_parcial3/04_clusters_pca.png` | Clústeres K-Means (k=3) proyectados con PCA. |
| `graficos_parcial3/05_distribucion_clusters.png` | Cantidad de clientes por clúster. |
| `graficos_parcial3/06_perfil_clusters.png` | Perfil estandarizado de los clústeres. |
| `graficos_parcial3/07_comparacion_modelos.png` | Silueta de K-Means, DBSCAN, Ward y Gaussian Mixture. |
| `graficos_parcial3/08_dbscan_eps.png` | Distancia al vecino 10 usada para elegir `eps` en DBSCAN. |
| `resultados_clustering.json` | Inercias y siluetas del barrido de k. |
| `resultados_finales.json` | Métricas finales, perfiles, comparación y figuras en base64. |
| `perfil_clusters.csv` | Medias originales por clúster. |
| `generar_graficos_parcial1.py` | Script ejecutable que reproduce todo el análisis. |
| `construir_notebook_completado.py` | Script que creó el notebook completado. |
