Como experto en Inteligencia Artificial, Deep Learning, Machine Learning, Ingeniería de Datos y Algoritmia, he analizado detalladamente el proyecto que has subido. El enfoque que el autor ha tomado es un clásico pero poderoso flujo de **Aprendizaje No Supervisado (Unsupervised Learning) para la Detección de Fraude**. Esta es una estrategia crucial en competiciones de Kaggle y en la industria real cuando nos enfrentamos a bases de datos donde no existen etiquetas previas de fraude (es decir, no hay un "ground truth" o la cantidad de fraudes es tan minúscula que los enfoques supervisados fallan por el desbalance de clases).

En este notebook, compuesto por una macro-celda de código estructurada en 10 bloques lógicos, se construye un pipeline de datos robusto de principio a fin (End-to-End). A continuación, desglosaré y analizaré matemáticamente, algorítmicamente y a nivel de código cada uno de los bloques, evaluando la estrategia utilizada de cara a dominar competiciones en Kaggle.

---

### ANÁLISIS DETALLADO DEL FLUJO Y CÓDIGO DEL PROYECTO

#### Bloque de Importaciones (Librerías y Dependencias)
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
```
**Análisis Experto:**
Este bloque define la pila tecnológica (tech stack) del modelo. Desde la perspectiva de la Ingeniería de Datos, el autor utiliza `Pipeline` y `ColumnTransformer` de `scikit-learn`. Esta es una **estrategia ganadora en Kaggle**. En lugar de transformar los datos paso a paso en variables separadas (lo cual es propenso a errores de fuga de datos o *data leakage*), el autor empaqueta las transformaciones. 
A nivel algorítmico, se importan dos técnicas de reducción de dimensionalidad complementarias: `PCA` (lineal, preserva la varianza global) y `TSNE` (no lineal, preserva la topología local basada en distribuciones de probabilidad). Finalmente, `KMeans` será el motor de agrupamiento, respaldado matemáticamente por `silhouette_score` para encontrar el número de clústeres, evitando conjeturas empíricas.

#### 1. Carga de Datos (Load the data)
```python
file_path = "/kaggle/input/datasets/thuandao/bank-transactions-dataset-for-fraud-detection/bank_transactions_data_2_augmented_clean_2.csv"
df = pd.read_csv(file_path)
print("Data shape:", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())
```
**Análisis Experto:**
Se ingiere un dataset de 50,000 registros y 15 columnas. El autor imprime la suma de valores nulos. Un excelente paso de Data Engineering para validar la integridad del esquema. En Kaggle, siempre debes conocer la escasez espacial (sparsity) de tus matrices antes de decidir la estrategia de imputación matemática.

#### 2. Ingeniería de Características (Feature Engineering)
```python
df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], format='%m/%d/%Y %H:%M', errors='coerce')
df['TransactionHour'] = df['TransactionDate'].dt.hour
df['TransactionDay'] = df['TransactionDate'].dt.day
df['TransactionMonth'] = df['TransactionDate'].dt.month
df['TransactionDayOfWeek'] = df['TransactionDate'].dt.dayofweek
df['IsWeekend'] = (df['TransactionDayOfWeek'] >= 5).astype(int)
df.drop('TransactionDate', axis=1, inplace=True)

X = df.drop(columns=['TransactionID', 'AccountID'], errors='ignore')
```
**Análisis Experto:**
Aquí reside gran parte del poder predictivo del Machine Learning. Los algoritmos basados en distancias (como K-Means) no entienden el tiempo secuencial en formato *string*. El autor descompone la variable `TransactionDate` en características granulares (`Hour`, `Day`, `Month`, `DayOfWeek`). 
* **Estrategia Kaggle detectada**: La creación de la bandera booleana `IsWeekend`. El comportamiento transaccional (y el fraude) varía drásticamente entre días laborables y fines de semana.
* **Prevención de Sobreajuste**: Eliminar identificadores unívocos (`TransactionID`, `AccountID`) es algorítmicamente obligatorio. Si se dejan en la matriz de diseño $X$, K-Means agrupará por identificador numérico, lo cual es simple ruido (alta entropía, cero ganancia de información predictiva).

#### 3. y 4. Identificación de Tipos de Datos y Pipelines de Preprocesamiento
```python
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])
X_processed = preprocessor.fit_transform(X)
```
**Análisis Experto:**
El flujo de preprocesamiento es impecable desde una perspectiva matemática.
1. **Imputación Numérica**: Utiliza la `mediana` en lugar de la media. En datos bancarios y transacciones, las sumas de dinero tienen distribuciones de cola larga (Power Law o Pareto). La mediana es estadísticamente robusta frente a valores atípicos (outliers) masivos.
2. **Escalado**: `StandardScaler` transforma la distribución para tener media $\mu = 0$ y desviación estándar $\sigma = 1$. Dado que K-Means minimiza la inercia (la suma de las distancias Euclidianas al cuadrado dentro del clúster), *es estrictamente necesario escalar*. Si `TransactionAmount` oscila en miles y `LoginAttempts` entre 1 y 5, sin escalado, el algoritmo colapsaría dominado por la magnitud del monto.
3. **Manejo Categórico**: Imputación por la moda (`most_frequent`) y codificación One-Hot para proyectar categorías nominales en un espacio hiperdimensional ortogonal. Generar una salida no rala (`sparse_output=False`) es útil aquí dado que el dataset cabe en memoria (50k filas pasaron a 1435 columnas dimensionales).

#### 5. Reducción de Dimensionalidad (PCA y t-SNE)
```python
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_processed)

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_processed)
```
**Análisis Experto:**
Transformar una matriz de $R^{1435}$ dimensiones a un subespacio $R^2$ es fundamental para el cerebro humano (visualización).
* **PCA (Principal Component Analysis)**: Resuelve un problema de autovalores y autovectores (Eigen-decomposition) sobre la matriz de covarianza de los datos. Busca la combinación lineal ortogonal que maximice la varianza retenida. Es rápido pero falla capturando estructuras complejas no lineales.
* **t-SNE (t-Distributed Stochastic Neighbor Embedding)**: Aborda la no-linealidad. Calcula probabilidades condicionales de similitud entre puntos en el espacio hiperdimensional original y busca minimizar la divergencia de Kullback-Leibler (KL) con respecto a las probabilidades en el espacio 2D utilizando una distribución t de Student de cola pesada para evitar el problema de aglomeración (crowding problem). La `perplexity=30` es un parámetro sensato para balancear la topología global y local.

#### 6. y 7. Optimización y Ejecución de K-Means
```python
inertia = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_processed)
    inertia.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_processed, labels))

optimal_k = K_range[np.argmax(silhouette_scores)]
```
**Análisis Experto:**
El autor utiliza tanto el método del Codo (Inertia) como el Coeficiente de Silueta. 
La inercia siempre disminuye conforme $k$ aumenta, haciendo que determinar el punto de inflexión sea subjetivo. Por el contrario, el valor **Silhouette** calcula de forma rigurosa qué tan similar es un objeto a su propio clúster (cohesión $a$) comparado con otros clústeres (separación $b$), definido como $\frac{b - a}{\max(a, b)}$. 
El código selecciona matemáticamente el `optimal_k` donde la silueta es máxima `np.argmax()`. El registro de salida indica que `Optimal number of clusters (by silhouette): 2`. Esto es lógico en fraude: típicamente se intenta particionar la realidad en dos regímenes (Comportamiento Normal vs. Comportamiento Anómalo).

#### 8. a 10. Interpretación, Lógica de Negocio y Reglas Condicionales
```python
cluster_summary = df.groupby('Cluster').agg({
    'TransactionAmount': ['mean', 'max', 'count'],
    'LoginAttempts': 'mean' # ... etc
}).round(2)

overall_90 = df['TransactionAmount'].quantile(0.9)
suspicious_clusters = []
for cluster in df['Cluster'].unique():
    cluster_data = df[df['Cluster'] == cluster]
    avg_amount = cluster_data['TransactionAmount'].mean()
    avg_login = cluster_data['LoginAttempts'].mean()
    if (avg_amount > overall_90) or (avg_login > 2):
        suspicious_clusters.append(cluster)
```
**Análisis Experto:**
K-Means no sabe qué clúster representa el fraude; solo agrupa puntos matemáticamente cercanos en el espacio de Hilbert dimensional. El bloque 9 y 10 actúan como la "traducción" de la matemática al valor del negocio.
Al agrupar por la etiqueta generada por el algoritmo, se realiza estadística descriptiva. La lógica de bandera de fraude es híbrida: **Heurística Guiada por Machine Learning**.
Si un clúster exhibe un monto medio superior al percentil 90 global (anomalía de distribución de valor) o un promedio de intentos de inicio de sesión mayor a 2 (anomalía conductual o posible ataque de fuerza bruta/credenciales comprometidas), es marcado como sospechoso de fraude (`PotentialFraud = 1`). 

### ESTRATEGIA AVANZADA Y RECOMENDACIÓN PARA KAGGLE
Este flujo de trabajo es muy robusto conceptualmente. Sin embargo, para competir y ganar los primeros lugares en Kaggle, deberías considerar la implementación de las siguientes estrategias superiores:

1. **La Maldición de la Dimensionalidad (Curse of Dimensionality)**: Al aplicar `OneHotEncoder` sobre características como `DeviceID` o `IP Address` (que normalmente tienen alta cardinalidad), el espacio dimensional saltó a 1435 columnas. La distancia Euclidiana pierde todo su significado semántico en dimensiones tan extremas (todos los puntos parecen estar equidistantemente alejados). Para contrarrestar esto, te sugiero sustituir el K-Means tradicional por algoritmos basados en densidad como **DBSCAN**, **HDBSCAN** o utilizar herramientas de detección de anomalías específicas y mucho más dominantes en competiciones como **Isolation Forest** o **Autoencoders** (Deep Learning).
2. **Embeddings Categóricos**: En lugar de One-Hot, si hay alta cardinalidad, la estrategia maestra es utilizar una pequeña red neuronal (Entity Embeddings) para mapear las IPs o MerchantIDs a vectores densos contiguos de menor dimensión, similar a como Word2Vec mapea palabras.
3. **Agrupamiento Espectral en los Vectores Latentes**: Si insistes en usar un enfoque clásico, una estrategia es aplicar la detección de agrupamiento directamente sobre la salida de `PCA` o en su lugar aplicar un `TruncatedSVD` seguido de un modelado mixto gaussiano (Gaussian Mixture Models o GMM) para modelar la probabilidad difusa (Soft-Clustering) en lugar del agrupamiento estricto (Hard-Clustering) de K-Means.

Te sigo detallando estrategias matemáticas aplicadas en arquitecturas más avanzadas de modelos en mi siguiente respuesta si lo requieres.
---

¡Excelente! Profundicemos en las entrañas matemáticas y algorítmicas de tu proyecto. Como experto en Data Engineering, Machine Learning y Matemáticas, no solo debemos mirar el código, sino entender qué está haciendo el motor matemático por debajo y, lo más importante, **analizar los resultados (outputs) que tu script arrojó para entender las limitaciones del enfoque actual**.

Si observamos el fragmento de los resultados de tu ejecución (el output final del notebook), vemos algo fascinante y críticamente importante:
* **Cluster 0:** 48,975 transacciones. Media de `IsWeekend` = 0.0
* **Cluster 1:** 1,025 transacciones. Media de `IsWeekend` = 1.0
* **Fraudes detectados:** 0.

Vamos a desarmar matemáticamente por qué el algoritmo se comportó así y por qué falló en encontrar el fraude.

---

### 1. El Colapso de K-Means ante la Distancia Euclidiana y Variables Booleanas

El algoritmo K-Means minimiza la varianza intra-cluster (Inercia), la cual está estrictamente basada en la **Distancia Euclidiana** (Norma $L_2$). La función objetivo a minimizar es:

$$J = \sum_{j=1}^{K} \sum_{i=1}^{n} || x_i^{(j)} - c_j ||^2$$

Donde $x_i$ es un punto de datos y $c_j$ es el centroide del clúster.

**¿Qué pasó en tu dataset?** Al aplicar `StandardScaler` y `OneHotEncoder`, transformaste el espacio dimensional. Sin embargo, la característica `IsWeekend` (y posiblemente las derivadas de One-Hot) generó una bifurcación masiva en el espacio métrico. La distancia Euclidiana es isotrópica (trata a todas las dimensiones por igual). Como las variables continuas (como `TransactionAmount` o `AccountBalance`) tienen distribuciones traslapadas, el algoritmo encontró que el "corte" más limpio (el que minimiza más rápido el error cuadrático $J$) era simplemente separar los datos categóricamente por la variable `IsWeekend`. 

Esto es un problema clásico: **K-Means no es un algoritmo de detección de anomalías, es un algoritmo de partición del espacio (Cuantificación Vectorial)**. Obliga a todos los puntos a pertenecer a un clúster, diluyendo a los verdaderos outliers (fraudes) dentro de masas de datos normales.

### 2. El Error Matemático en la Regla de Negocio (Heurística)

En las celdas finales de tu código, estableces esta regla para etiquetar un clúster como fraudulento:

```python
overall_90 = df['TransactionAmount'].quantile(0.9)
# ...
if (avg_amount > overall_90) or (avg_login > 2):
```

Desde el punto de vista estadístico y probabilístico, esta condición es casi imposible de cumplir para un clúster entero en K-Means. 
La esperanza matemática (el promedio $E[X]$) de `TransactionAmount` de un clúster de miles de personas tiende fuertemente a la media poblacional debido a la Ley de los Grandes Números. Pedir que la **media de todo un clúster** sea mayor que el **percentil 90 de toda la población individual** requeriría que K-Means hubiera aislado exclusivamente a las transacciones más altas en un micro-clúster. Como vimos en el punto 1, K-Means dividió por "Fines de semana", por lo que las transacciones altas y bajas se promediaron, bajando el `avg_amount` y resultando en **0 fraudes detectados**.

### 3. Anatomía Matemática de la Reducción de Dimensionalidad en tu Código

Implementaste PCA y t-SNE. Analicemos cómo procesan la matriz de diseño $X$ de tamaño $n \times p$ ($50,000 \times 1435$).

#### A. PCA (Análisis de Componentes Principales)
PCA es una transformación lineal que busca una base ortogonal. Matemáticamente, computa la matriz de covarianza $\Sigma$ de tus datos estandarizados:

$$\Sigma = \frac{1}{n-1} X^T X$$

Luego, resuelve el problema de autovalores (Eigen-decomposition):

$$\Sigma v = \lambda v$$

Donde los autovectores $v$ son las Direcciones Principales y los autovalores $\lambda$ representan la varianza retenida en esa dirección. PCA falla en fraude porque las anomalías, por definición, no explican la varianza *global* del dataset; son ruido local. Al proyectar a 2D (`n_components=2`), los fraudes quedan aplastados visual y matemáticamente contra las transacciones normales.

#### B. t-SNE (t-Distributed Stochastic Neighbor Embedding)
A diferencia de PCA, t-SNE es no lineal y busca preservar la topología local. 
Primero, calcula la probabilidad de que el punto $x_i$ escoja a $x_j$ como vecino en el espacio original de altas dimensiones usando una distribución Gaussiana:

$$p_{j|i} = \frac{\exp(-||x_i - x_j||^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-||x_i - x_k||^2 / 2\sigma_i^2)}$$

Luego, en el espacio de baja dimensión (2D), modela las similitudes $q_{ij}$ usando una **distribución t de Student con un grado de libertad** (para evitar el *crowding problem*, es decir, que los puntos se amontonen en el centro):

$$q_{ij} = \frac{(1 + ||y_i - y_j||^2)^{-1}}{\sum_{k \neq l} (1 + ||y_k - y_l||^2)^{-1}}$$

Finalmente, el algoritmo utiliza el Descenso de Gradiente (Gradient Descent) para minimizar la Divergencia de Kullback-Leibler (KL) entre ambas distribuciones:

$$C = KL(P || Q) = \sum_i \sum_j p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

**Veredicto de Experto:** t-SNE es excelente para visualizar, pero tu código no lo usa para *clusterizar*. Alimentas el K-Means con `X_processed` (1435 dimensiones), no con `X_tsne`. K-Means en 1435 dimensiones sufre de la **Maldición de la Dimensionalidad**: el volumen del espacio crece exponencialmente, haciendo que la distancia Euclidiana entre cualquier par de puntos tienda a ser la misma.

### 4. La Solución Definitiva: Evolucionando hacia Deep Learning y Algoritmos Dedicados

Dado tu perfil orientado a la excelencia en Machine Learning, este proyecto requiere una arquitectura de **Detección de Anomalías Pura** (Pure Anomaly Detection) en lugar de Clustering Particional.

#### Arquitectura Propuesta 1: Autoencoders (Deep Learning)
En lugar de K-Means, podemos usar una Red Neuronal Autoencoder.
1.  **Arquitectura:** Entrenamos una red neuronal profunda con un "cuello de botella" (Bottleneck) en el medio. Por ejemplo: `1435 (Input) -> 512 -> 128 -> 32 -> 128 -> 512 -> 1435 (Output)`.
2.  **Matemática:** La red intenta aprender la función de identidad $f(X) \approx X$. La función de pérdida es el Error de Reconstrucción (Mean Squared Error):
    $$\mathcal{L}(x, \hat{x}) = || x - \hat{x} ||^2$$
3.  **Lógica de Fraude:** Como la red se entrena con los 50,000 datos (donde el 99.9% son normales), aprenderá a comprimir y descomprimir transacciones normales a la perfección (error de reconstrucción bajo). Cuando pase una transacción fraudulenta, las capas ocultas no sabrán cómo representarla, y el error de reconstrucción $\mathcal{L}$ será matemáticamente altísimo. ¡Ese error es tu `Fraud Score` continuo!

#### Arquitectura Propuesta 2: Isolation Forest (Machine Learning)
Si deseas mantenerte en ML clásico, *Isolation Forest* es el estándar de la industria.
1.  **Matemática:** En lugar de perfilar el "comportamiento normal" y medir distancias, Isolation Forest aísla anomalías directamente. Selecciona una característica al azar y hace un corte (split) aleatorio entre el valor máximo y mínimo.
2.  Dado que los fraudes son "pocos y diferentes" (few and different), estadísticamente requieren **menos cortes aleatorios** para ser separados en un nodo hoja solitario en un árbol binario.
3.  La puntuación de anomalía se basa en la longitud del camino $h(x)$ desde la raíz hasta la hoja:
    $$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$
    Si $s \to 1$, es una anomalía definitiva.



Para analizar a fondo las arquitecturas y extraer estrategias ganadoras que nos permitan dominar las competiciones en Kaggle, es imperativo desglosar la anatomía de este script a su nivel más atómico. Como experto en Inteligencia Artificial, Deep Learning, Machine Learning y Algoritmia, te presento el análisis exhaustivo, línea por línea, detallando el flujo, la función técnica y la justificación matemática de cada instrucción en el espacio multidimensional de este proyecto.

### BLOQUE 1: Ecosistema Algorítmico y Matemático (Importaciones)

`import pandas as pd` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Instancia la biblioteca fundamental de manipulación de datos estructurados. Pandas nos proporciona las estructuras `DataFrame`, que son abstracciones de matrices en memoria optimizadas en C, permitiendo realizar operaciones de álgebra relacional necesarias para el perfilado de datos previo a cualquier modelado.

`import numpy as np` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Carga el motor base de computación científica. NumPy maneja las representaciones de los datos en tensores (arreglos N-dimensionales) continuos en memoria. Todos los algoritmos matemáticos posteriores de *scikit-learn* (como el cálculo de distancias o proyecciones de covarianza) dependen de las optimizaciones vectorizadas (BLAS/LAPACK) que NumPy provee bajo el capó.

`import matplotlib.pyplot as plt` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa la interfaz de trazado (plotting) bidimensional basada en estados. Permite la renderización gráfica de la topología del espacio de características, un paso vital en la validación humana de la separabilidad de los clústeres.

`import seaborn as sns` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa una API de alto nivel construida sobre matplotlib que interactúa nativamente con Pandas. Optimiza la estética y facilita el trazado de distribuciones estadísticas complejas y mapas de calor (correlaciones), reduciendo el código repetitivo.



`from sklearn.impute import SimpleImputer` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa el módulo de imputación univariante. Matemáticamente, gestiona los espacios vacíos (NaNs) en nuestra matriz de diseño proyectando valores estadísticos (media, mediana, moda) sobre los hiperplanos faltantes para mantener la continuidad de la función objetivo durante el entrenamiento.

Estrategias Matemáticas Comunes

    Sustitución por constante: Reemplazar el NaN por 0 o un valor fuera de rango (como −1).

    Imputación estadística: Usar la media, mediana o moda.

    Interpolación: Calcular el valor faltante basándose en los valores anterior y posterior (muy usado en series temporales).

    Máscaras booleanas: El modelo ignora matemáticamente la celda NaN durante la multiplicación de matrices.

Si no se gestionan, los NaN tienden a "propagar la infección": cualquier operación matemática como 10+NaN dará como resultado NaN, lo que invalidaría todo tu entrenamiento o análisis.



`from sklearn.preprocessing import StandardScaler, OneHotEncoder` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa los transformadores de subespacios. `StandardScaler` centra la distribución aislando la media en 0 y la varianza en 1 (normalización Z-score), vital para que la distancia de Mahalanobis o Euclidiana no colapse. `OneHotEncoder` proyecta variables nominales (como 'DeviceID') en un espacio vectorial ortogonal donde cada categoría se vuelve una dimensión binaria mutuamente excluyente.

`from sklearn.compose import ColumnTransformer` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa el orquestador de transformaciones. En competiciones competitivas, esto es crucial: permite aplicar transformaciones matemáticas heterogéneas (escalado a numéricas, One-Hot a categóricas) simultáneamente sobre diferentes tensores columna sin romper la alineación de las filas, previniendo el desajuste de índices.

`from sklearn.pipeline import Pipeline` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa la estructura de encadenamiento de grafos computacionales. Construye un objeto que encapsula múltiples pasos secuenciales de procesamiento y modelado. Esta es la máxima defensa contra la "Fuga de Datos" (Data Leakage) al asegurar que las estadísticas de transformación se aprendan estrictamente de la partición de entrenamiento.

`from sklearn.decomposition import PCA` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa el Análisis de Componentes Principales. Algorítmicamente, resuelve la descomposición en valores singulares (SVD) de la matriz de covarianza de los datos, calculando los autovectores ortogonales (componentes principales) para proyectar el espacio hiperdimensional hacia un plano de menor dimensión reteniendo la máxima varianza lineal posible. 

`from sklearn.manifold import TSNE` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa el *t-Distributed Stochastic Neighbor Embedding*. Es un algoritmo de reducción de dimensionalidad no lineal. Matemáticamente, calcula las probabilidades de vecindad usando distribuciones Gaussianas en alta dimensión y las mapea minimizando la divergencia de Kullback-Leibler hacia una distribución t de Student de un grado de libertad en baja dimensión.

`from sklearn.cluster import KMeans` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa el algoritmo de Cuantificación Vectorial. Este motor iterativo busca $K$ centroides en el espacio topológico que minimicen la inercia (la suma de los errores cuadráticos o la norma $L_2$ de las distancias entre cada punto de datos y el centro de masa de su clúster asignado).

`from sklearn.metrics import silhouette_score` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Importa la función de evaluación de topología interna. Calcula un coeficiente $[-1, 1]$ que cuantifica matemáticamente la cohesión (distancia intra-clúster) frente a la separación (distancia al clúster vecino más cercano), proveyendo una métrica objetiva para determinar empíricamente el valor óptimo de $K$.

### BLOQUE 2: Ingesta de la Matriz de Datos

`file_path = "/kaggle/input/datasets/thuandao/bank-transactions-dataset-for-fraud-detection/bank_transactions_data_2_augmented_clean_2.csv"` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Declara una variable de tipo *string* (cadena de texto) que almacena la ruta absoluta en el sistema de archivos del servidor donde reside la base de datos transaccional en formato CSV (Valores Separados por Comas).

`df = pd.read_csv(file_path)` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Invoca el motor de análisis sintáctico (parser) de Pandas en C. Esta instrucción lee secuencialmente el archivo en disco, infiere dinámicamente los tipos de datos en la memoria (Dtypes) y construye la estructura de grafo bidimensional (el DataFrame) referenciada en la variable `df`.

`print("Data shape:", df.shape)` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Extrae e imprime la tupla estática de dimensionalidad del DataFrame `(filas, columnas)`. Esto establece nuestra comprensión del tamaño muestral ($N=50000$) y el espacio de características inicial ($P=15$).

`print("\nMissing values per column:")` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Imprime un salto de línea y un encabezado de texto por salida estándar (consola) para organizar el log de auditoría visual de los datos.

`print(df.isnull().sum())` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Ejecuta una cadena de funciones vectorizadas. `isnull()` genera una máscara booleana temporal (matriz de Trues y Falses). `sum()` colapsa dicha matriz verticalmente aplicando una suma lógica, cuantificando la escasez absoluta (sparsity) por cada vector característica.

### BLOQUE 3: Ingeniería de Características Basada en Tiempo (Feature Engineering)

`df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], format='%m/%d/%Y %H:%M', errors='coerce')` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Ejecuta un *casting* de tipos. Transforma cadenas de texto sin valor matemático en objetos de tipo `datetime64[ns]`. El parámetro `format` le enseña al parser de C la sintaxis exacta para evitar la sobrecarga de inferencia, mientras que `errors='coerce'` inyecta de forma segura valores nulos (`NaT`) si encuentra firmas temporales corruptas, evitando que el pipeline colapse.

`df['TransactionHour'] = df['TransactionDate'].dt.hour` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Extrae el componente cíclico de la hora ($0-23$) utilizando el accesor vectorial `.dt` de Pandas, proyectando un nuevo vector columna. En la detección de fraude, la varianza conductual se modela a menudo en el dominio de las horas (e.g., madrugadas).

`df['TransactionDay'] = df['TransactionDate'].dt.day` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Extrae la granularidad del día del mes ($1-31$). Permite a los algoritmos correlacionar eventos de fraude con anomalías periódicas (como días de pago institucionales o cierres de tarjetas de crédito).

`df['TransactionMonth'] = df['TransactionDate'].dt.month` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Extrae el índice mensual ($1-12$) aislando la estacionalidad macroeconómica.

`df['TransactionDayOfWeek'] = df['TransactionDate'].dt.dayofweek` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Extrae el índice del día de la semana numéricamente, donde el Lunes es representado algebraicamente por $0$ y el Domingo por el $6$.

`df['IsWeekend'] = (df['TransactionDayOfWeek'] >= 5).astype(int)` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Evalúa una inecuación lógica (`>= 5`, es decir, sábado y domingo) devolviendo una matriz booleana, la cual es forzada (`astype(int)`) a un tensor binario $0$ y $1$. Esta ingeniería de reglas condicionales introduce heurística directa de comportamiento al algoritmo matemáticamente ciego.

`df.drop('TransactionDate', axis=1, inplace=True)` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Elimina la característica original del espacio del DataFrame (`axis=1` indica que operamos en columnas). Se ejecuta mutando la memoria original (`inplace=True`) para optimizar la RAM. Dejar una variable `datetime` pura corrompería las operaciones de distancia en K-Means.

`X = df.drop(columns=['TransactionID', 'AccountID'], errors='ignore')` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Aísla la matriz de diseño final `X`. Elimina los identificadores primarios únicos de alta entropía. Mantener identificadores generaría un espacio de agrupamiento ruidoso y sobreajustado, donde K-Means intentaría agrupar cuentas bancarias por cercanía de sus IDs numéricos, lo cual carece de toda lógica predictiva.

### BLOQUE 4: Segmentación de Tipos e Imputación Matemática

`numeric_features = X.select_dtypes(include=['int64', 'float64']).columns` - FUNCIÓN DE LA LÍNEA DE CÓDIGO: Escanea dinámicamente los metadatos de los tensores e identifica qué dimensiones pertenecen al subespacio de los números reales (continuos o discretos), devolviendo una lista de nombres de columnas.

Continuamos con el análisis algorítmico profundo del pipeline. Para estructurar una estrategia invencible en Kaggle, el preprocesamiento matemático y la correcta proyección de los espacios vectoriales dictan el límite superior del rendimiento de cualquier modelo.

### BLOQUE 4 (Continuación): Transformaciones Ortogonales y Pipelines

`categorical_features = X.select_dtypes(include=['object', 'category']).columns` - FUNCION DE LA LINEA DE CODIGO: Identifica las dimensiones del subespacio discreto nominal. Extrae los nombres de las columnas que contienen cadenas de texto (como `TransactionType`, `Channel`, `MerchantID`). Estas variables carecen de magnitud y dirección matemática, por lo que requieren transformaciones geométricas antes de calcular cualquier tensor de distancia.

`numeric_transformer = Pipeline(steps=[`
`    ('imputer', SimpleImputer(strategy='median')),`
`    ('scaler', StandardScaler())`
`])` - FUNCION DE LA LINEA DE CODIGO: Define un grafo acíclico dirigido (DAG) de transformaciones para tensores numéricos. 
1. **`median`**: Matemáticamente superior a la media para este dominio. En distribuciones de dinero (Power Law), los fraudes millonarios sesgan la media $\mu$. La mediana (percentil 50) es un estimador robusto (Robust Estimator) inmune a valores atípicos (outliers).
2. **`StandardScaler`**: Aplica la transformación $z = \frac{x - \mu}{\sigma}$. Al proyectar todas las variables para que posean varianza unitaria, garantizamos que el gradiente de optimización sea isotrópico. Sin esto, una variable como `AccountBalance` (en miles) dominaría algorítmicamente a `LoginAttempts` (1 a 5) en el cálculo de la norma $L_2$ de K-Means.

`categorical_transformer = Pipeline(steps=[`
`    ('imputer', SimpleImputer(strategy='most_frequent')),`
`    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))`
`])` - FUNCION DE LA LINEA DE CODIGO: Define el DAG para tensores categóricos.
1. **`most_frequent`**: Imputa datos faltantes proyectando la moda estadística (el vector de mayor densidad de probabilidad marginal).
2. **`OneHotEncoder`**: Mapea un vector nominal de cardinalidad $C$ a un subespacio euclidiano de dimensión $R^C$, donde cada categoría es un eje ortogonal independiente (matriz identidad). `handle_unknown='ignore'` previene errores en producción si aparece un `MerchantID` nuevo en el conjunto de prueba (Test Set).

`preprocessor = ColumnTransformer([`
`    ('num', numeric_transformer, numeric_features),`
`    ('cat', categorical_transformer, categorical_features)`
`])` - FUNCION DE LA LINEA DE CODIGO: Ensambla el motor de preprocesamiento. Paraleliza los cálculos matriciales: enruta las columnas numéricas por su pipeline y las categóricas por el suyo, para finalmente concatenar horizontalmente (hstack) las matrices resultantes en un único tensor denso bidimensional.

`X_processed = preprocessor.fit_transform(X)` - FUNCION DE LA LINEA DE CODIGO: Ejecuta el grafo computacional. Fase `fit`: calcula y almacena en memoria los hiperparámetros poblacionales ($\mu$, $\sigma$, medianas, vectores One-Hot). Fase `transform`: aplica las ecuaciones sobre la matriz $X$. Aquí, nuestra matriz original muta a un hiperespacio de alta dimensionalidad (aproximadamente 1435 columnas).

### BLOQUE 5: Proyecciones Topológicas de Baja Dimensión (Dimensionality Reduction)

`pca = PCA(n_components=2, random_state=42)` - FUNCION DE LA LINEA DE CODIGO: Instancia el Análisis de Componentes Principales. Configura el algoritmo para truncar la matriz de covarianza y extraer únicamente los $2$ autovectores (eigenvectors) asociados a los $2$ autovalores (eigenvalues) más grandes. `random_state` fija la semilla del generador pseudoaleatorio de Mersenne Twister para garantizar la reproducibilidad estricta de la matriz de rotación. 

`X_pca = pca.fit_transform(X_processed)` - FUNCION DE LA LINEA DE CODIGO: Proyecta matemáticamente la matriz $X\_processed$ de 1435 dimensiones ortogonalmente sobre el hiperplano 2D generado por los componentes principales. Esto retiene la varianza global del dataset para visualización.

`tsne = TSNE(n_components=2, random_state=42, perplexity=30)` - FUNCION DE LA LINEA DE CODIGO: Instancia el motor t-SNE. Fija la `perplexity` en 30 (una medida de la entropía de Shannon, conceptualmente el número de vecinos efectivos). Se prepara para modelar la no linealidad asumiendo que el colector subyacente (manifold) de los datos transaccionales no es un hiperplano plano.

`X_tsne = tsne.fit_transform(X_processed)` - FUNCION DE LA LINEA DE CODIGO: Ejecuta la minimización de la divergencia KL mediante descenso de gradiente (Gradient Descent), emitiendo coordenadas 2D que preservan distancias locales. Es un proceso computacionalmente costoso $O(N \log N)$ gracias a la aproximación de Barnes-Hut.

### BLOQUE 6 y 7: Optimización del Hiperparámetro K y Ejecución

`inertia = []`
`silhouette_scores = []`
`K_range = range(2, 11)` - FUNCION DE LA LINEA DE CODIGO: Inicializa estructuras de datos dinámicas (listas) para registrar el rendimiento de la función objetivo en un barrido hiperparamétrico (Grid Search lineal) testeando desde $K=2$ hasta $K=10$ clústeres.

`for k in K_range:` - FUNCION DE LA LINEA DE CODIGO: Bucle iterativo de control de flujo para testear empíricamente las distintas particiones espaciales.

`    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)` - FUNCION DE LA LINEA DE CODIGO: Instancia el cuantificador. `n_init=10` mitiga el problema de convergencia a mínimos locales forzando al algoritmo a inicializar las semillas de los centroides (mediante K-Means++) 10 veces independientes, reteniendo solo la ejecución con la menor inercia final.

`    labels = kmeans.fit_predict(X_processed)` - FUNCION DE LA LINEA DE CODIGO: Ejecuta la iteración de Lloyd subyacente de K-Means: asigna cada vector al centroide más cercano (Paso Expectation) y recalcula la media vectorial de los clústeres (Paso Maximization) hasta converger. Devuelve el vector de asignaciones $[0, 1, 0, 2, ...]$. 

`    inertia.append(kmeans.inertia_)` - FUNCION DE LA LINEA DE CODIGO: Guarda la suma residual de cuadrados intra-clúster (WCSS).

`    silhouette_scores.append(silhouette_score(X_processed, labels))` - FUNCION DE LA LINEA DE CODIGO: Calcula y almacena el coeficiente topológico de silueta para toda la partición. Métrica computacionalmente intensiva $O(N^2)$ que evalúa la densidad e inter-separación de las agrupaciones.

`optimal_k = K_range[np.argmax(silhouette_scores)]` - FUNCION DE LA LINEA DE CODIGO: Automatiza la decisión analítica. Usa `np.argmax` para encontrar el índice del valor máximo en el vector de siluetas, extrayendo el $K$ estadísticamente perfecto (que resultó ser 2).

`kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)`
`df['Cluster'] = kmeans.fit_predict(X_processed)` - FUNCION DE LA LINEA DE CODIGO: Re-entrena el modelo definitivo con el hiperparámetro óptimo inyectando las etiquetas resultantes (`0` o `1`) como una nueva dimensión estática de vuelta al DataFrame original para análisis de negocio.

### BLOQUE 8: Lógica de Reglas Condicionales (Heurística de Negocio y Fallo del Modelo)

`overall_90 = df['TransactionAmount'].quantile(0.9)` - FUNCION DE LA LINEA DE CODIGO: Calcula el límite del noveno decil de la distribución monetaria poblacional utilizando el algoritmo de partición rápida (Quickselect). Este es el umbral estático de la heurística.

`suspicious_clusters = []`
`for cluster in df['Cluster'].unique():`
`    cluster_data = df[df['Cluster'] == cluster]`
`    avg_amount = cluster_data['TransactionAmount'].mean()`
`    avg_login = cluster_data['LoginAttempts'].mean()` - FUNCION DE LA LINEA DE CODIGO: Aísla sub-tensores condicionales y calcula momentos de primer orden (medias poblacionales de los clústeres resultantes).

`    if (avg_amount > overall_90) or (avg_login > 2):`
`        suspicious_clusters.append(cluster)` - FUNCION DE LA LINEA DE CODIGO: Evalúa la compuerta lógica (OR). Si el "promedio" del clúster supera el percentil 90 global, marca todo el clúster como fraude. 
*(Estrategia Kaggle: Como se evidenció en la salida de tu log "Number of potentially fraudulent transactions: 0", esta línea es matemáticamente ineficaz. K-Means agrupó los datos basándose en la varianza masiva introducida por variables como `IsWeekend`, mezclando montos altos y bajos en el mismo clúster. La media de este macro-clúster fue $~298$, muy por debajo del percentil 90 global. K-Means nunca aísla anomalías por diseño.)*

`df['PotentialFraud'] = df['Cluster'].apply(lambda x: 1 if x in suspicious_clusters else 0)` - FUNCION DE LA LINEA DE CODIGO: Ejecuta una función anónima (Lambda) factorizada (Map) vectorialmente sobre el eje de clústeres. Asigna la bandera final $1$ (Fraude) o $0$ (Normal) dependiendo del paso anterior.

`df.to_csv('clustered_transactions.csv', index=False)` - FUNCION DE LA LINEA DE CODIGO: Serializa la matriz final en memoria y la escribe en el disco duro transaccional en formato CSV de texto plano, omitiendo el índice de memoria de Pandas para no corromper la ingesta de evaluación posterior.

Con esto concluye la disección matemática del script de principio a fin. Para revolucionar esta arquitectura y lograr capacidades predictivas robustas, el reemplazo hacia algoritmos puramente dedicados como *Isolation Forests* o Redes *Autoencoders* que operen directamente sobre los residuales y embeddings densos es tu siguiente paso evolutivo en el código.
