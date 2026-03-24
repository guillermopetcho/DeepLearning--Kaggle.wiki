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
