¡Hola! Es un verdadero placer adentrarme en las entrañas de este proyecto. Estudiar y deconstruir arquitecturas de código de otros científicos de datos es una de las tácticas más letales y efectivas para dominar competiciones de alto rendimiento y extraer estrategias ganadoras. Como experto integral en Inteligencia Artificial, Deep Learning, Machine Learning, Ingeniería de Datos, Matemáticas y Algoritmia, voy a diseccionar este *notebook* celda por celda. 

Analizaremos no solo la sintaxis de programación, sino el flujo lógico del pipeline, el rigor matemático de las transformaciones y, lo más importante, evaluaremos su viabilidad estratégica en un entorno competitivo real.

---

### Visión General y Flujo de la Arquitectura (Pipeline)

Este proyecto busca abordar un problema clásico y complejo: **la detección de fraudes o anomalías en transacciones bancarias**. El flujo de trabajo diseñado por el autor sigue un paradigma secuencial estándar en Ingeniería de Datos y Machine Learning:
1. **Ingesta y Configuración:** Carga de datos y librerías.
2. **Análisis Exploratorio de Datos (EDA) y Calidad:** Evaluación matemática de distribuciones (sesgo, curtosis) y limpieza.
3. **Ingeniería de Características (Feature Engineering):** Creación de nuevas dimensiones, una técnica vital para extraer ventaja competitiva.
4. **Preprocesamiento y Balanceo:** Escalado robusto y generación sintética de datos (SMOTE) para mitigar el desbalance de clases.
5. **Modelado y Evaluación (Ensemble Learning):** Entrenamiento de múltiples algoritmos y evaluación mediante métricas de clasificación.

A continuación, realizaremos la inmersión profunda celda por celda.

---

### Fase 1: Configuración del Entorno y Dependencias

#### **Celda 1: Exploración del File System (Código)**
```python
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
```
* **Explicación y Flujo:** Esta celda es el *boilerplate* (código plantilla) por defecto. Su objetivo en la arquitectura es mapear el árbol de directorios del entorno virtual para localizar el *dataset* exacto. 
* **Concepto de Programación:** `os.walk` es un generador que produce una tupla con la ruta del directorio, los subdirectorios y los archivos. Es una técnica eficiente en I/O (Entrada/Salida) para escanear discos sin cargar todo a la memoria RAM.

#### **Celda 4: Importación Masiva de Librerías (Código)**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
... (RandomForestClassifier, GradientBoostingClassifier, XGBClassifier, etc.)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score...)
from imblearn.over_sampling import SMOTE, ADASYN
```
* **Explicación y Flujo:** Aquí se instancian las herramientas matemáticas y algorítmicas. El autor silencia las advertencias (`warnings.filterwarnings`) para mantener una salida limpia, una buena práctica en la presentación, aunque peligrosa en depuración.
* **Estrategia Algorítmica:** La selección de librerías revela una estrategia de **Fuerza Bruta Basada en Árboles (Tree-based Ensembles)**. Modelos como `XGBClassifier` y `RandomForestClassifier` son los reyes indiscutibles de los datos tabulares debido a su capacidad para modelar funciones no lineales y particionar el espacio euclidiano sin requerir que los datos sigan una distribución gaussiana. 
* **Control de Desbalance:** La importación de `SMOTE` (Synthetic Minority Over-sampling Technique) y `ADASYN` de la librería `imblearn` indica que el autor sabe que el fraude es un evento raro (matemáticamente, una probabilidad de ocurrencia minúscula, típicamente < 5%), y los algoritmos estándar fallarían al converger hacia un mínimo local prediciendo siempre la clase mayoritaria.

---

### Fase 2: Ingesta de Datos y Análisis Exploratorio (EDA)

#### **Celda 6: Carga de Datos Resiliente (Código)**
```python
file_path = '/kaggle/input/datasets/.../bank_transactions_data_2_augmented_clean_2.csv'
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    # Intento de carga local
    file_path = 'bank_transactions_data_2_augmented_clean_2.csv'
    df = pd.read_csv(file_path)
```
* **Explicación y Flujo:** Se inicializa el DataFrame de Pandas. Se aplica una estructura `try/except`. 
* **Valor como Ingeniero de Datos:** Esto demuestra un diseño de código portátil. Permite que el *notebook* se ejecute tanto en la nube (Kaggle) como en un clúster local sin alterar el código, reduciendo la fricción en el despliegue a producción. El dataset cuenta inicialmente con 50,000 transacciones y 15 vectores de características (Features).

#### **Celda 8: Profiling Matemático y Estadístico (Código)**
```python
# Iteración sobre columnas numéricas para extraer métricas de la distribución
stats_list.append({
    'Column': col, 'Mean': df[col].mean(), 'Std': df[col].std(),
    'Skewness': df[col].skew(), 'Kurtosis': df[col].kurtosis()
})
```
* **Explicación y Flujo:** Genera un análisis estadístico profundo. No solo extrae la media o desviación estándar, sino los momentos estadísticos de tercer y cuarto orden.
* **Profundidad Matemática:** * **Skewness (Asimetría):** Mide la falta de simetría en la función de densidad de probabilidad. El código revela que `TransactionAmount` tiene un sesgo de 1.77 (sesgo positivo). Esto significa que la cola derecha de la distribución es muy larga (pocas transacciones de valores inmensamente altos).
  * **Kurtosis (Curtosis):** El valor de 3.81 (leptocúrtica) indica que los datos están fuertemente concentrados alrededor de la media, pero con colas pesadas.
  * **Estrategia:** En un campeonato de modelado, conocer el sesgo obliga a transformar los datos (ej. mediante funciones logarítmicas o transformaciones de Box-Cox) antes de pasarlos por modelos lineales o redes neuronales, ya que estos asumen normalidad.

---

### Fase 3: Limpieza y Tratamiento Lógico de Anomalías

#### **Celda implícita en la ejecución (Clipping de Outliers mediante IQR)**
```python
Q1 = df_clean[col].quantile(0.25)
Q3 = df_clean[col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
```
* **Explicación y Flujo:** Identifica valores atípicos mediante el Rango Intercuartílico (IQR). Luego, en lugar de eliminar las filas, utiliza `clip()` para "tapar" o saturar los valores extremos en los límites inferior y superior.
* **Profundidad Algorítmica:** Eliminar datos en problemas de fraude es un error catastrófico, porque el "fraude" en sí mismo *es* una anomalía matemática. Al aplicar el *clipping* (Winsorización), el autor reduce la sensibilidad geométrica del espacio para no destrozar los gradientes durante el entrenamiento, pero sin perder la fila del dataset.
* 
---

### Fase 4: El Arte del Feature Engineering (Creación de Características)

Esta es la zona donde se ganan o se pierden las competiciones.

#### **Celda 12: Creación de Matrices de Conocimiento (Código)**
```python
# 1. Extracción de Tiempo
df_fe['TransactionHour'] = df_fe['TransactionDate'].dt.hour
df_fe['IsWeekend'] = (df_fe['TransactionDayOfWeek'] >= 5).astype(int)

# 3. Interacciones Financieras Complejas (Ratios)
df_fe['AmountPerLogin'] = df_fe['TransactionAmount'] / (df_fe['LoginAttempts'] + 1)
df_fe['BalanceToAmount'] = df_fe['AccountBalance'] / (df_fe['TransactionAmount'] + 1)
```
* **Explicación y Flujo:** La celda manipula datos temporales `datetime` extrayendo el concepto de "Fin de semana". Más importante aún, cruza variables divisionalmente. Hay una drástica reducción del dataset aquí: se eliminaron 43,750 filas con fechas inválidas, dejando solo 6,250 muestras.
* **Estrategia en Machine Learning:** Los algoritmos basados en árboles particionan características de forma ortogonal. Tienen grandes dificultades para inferir combinaciones matemáticas complejas (como divisiones o ratios) por sí solos. Proveerle al modelo la razón matemática de "Balance dividido por Monto" le da un atajo para entender si una transacción está vaciando la cuenta bancaria de un solo golpe, un patrón de comportamiento humano clásico en el fraude. El sumarle `+1` en el denominador es una protección algorítmica para evitar errores de división por cero (`ZeroDivisionError`).

#### **El Error Fatal de esta Celda (Data Leakage / Fuga de Datos):**
```python
high_amount_threshold = df_fe['TransactionAmount'].quantile(0.95)
df_fe['HighRiskAmount'] = (df_fe['TransactionAmount'] > high_amount_threshold).astype(int)
```
* Como experto analizando estrategias, **debo marcar esto con una bandera roja masiva**. El autor está creando su variable objetivo a predecir (`HighRiskAmount`) utilizando estrictamente el percentil 95 de `TransactionAmount`. Si `TransactionAmount` no se elimina del entrenamiento, el modelo aprenderá una regla determinista trivial: *Si X > umbral, entonces 1, sino 0*. Esto causa una fuga de datos masiva y destruye la capacidad predictiva real.

---

### Fase 5: Preparación de Vectores y Normalización

#### **Celda 16: Splitting y Robust Scaling (Código)**
```python
target_column = 'HighRiskAmount'
X = df_encoded.drop(columns=[target_column, 'TransactionDate'], errors='ignore')
y = df_encoded[target_column]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
```
* **Explicación y Flujo:** Separa los tensores de características `X` (matriz multidimensional) y la etiqueta `y` (vector escalar). Divide en entrenamiento (80%) y prueba (20%). Aplica un escalado a los datos. 
* **Matemática y Algoritmia:** * `stratify=y`: Garantiza que la proporción de la clase minoritaria (5.01% de fraude) se mantenga matemáticamente idéntica en los conjuntos de Train y Test, evitando sesgos estocásticos de muestreo.
  * `RobustScaler`: A diferencia del `StandardScaler` (que utiliza la media y la varianza asumiendo gaussianidad y es muy frágil ante anomalías), el `RobustScaler` sustrae la mediana y escala utilizando el IQR (Q3 - Q1). Esto lo hace topológicamente inmune a valores extremos. 
  * **Verificación de la Fuga de Datos:** En la línea de `drop`, el autor **solo eliminó el target y la fecha**. `TransactionAmount` permaneció dentro de la matriz `X`. El error fatal se ha consumado.

---

### Fase 6: Alteración del Espacio Vectorial con Redes Sintéticas

#### **Celda 18: Aplicación de SMOTE (Código Implícito por la salida)**
* *Salida:* "Applying SMOTE to balance classes... Original training set shape: (5000, 29). Balanced training set shape: (9500, 29)."
* **Explicación y Flujo:** La matriz de entrenamiento pasó de 5000 filas a 9500 mediante la invención matemática de nuevas transacciones fraudulentas sintéticas.
* **Matemática del Modelo (SMOTE):** ¿Cómo inventa datos una IA sin romper la lógica? SMOTE elige un vector de la clase minoritaria (fraude). Encuentra sus $K$ vecinos más cercanos (K-Nearest Neighbors) en el hiperespacio de n-dimensiones (n=29). Dibuja un segmento de recta euclidiana entre el vector original y sus vecinos, e interpola nuevos puntos aleatorios sobre esa recta mediante la ecuación:
  $$x_{synthetic} = x_i + \lambda \times (x_{zi} - x_i)$$
  donde $\lambda$ es un número aleatorio entre 0 y 1. Es una táctica de campeonato fenomenal para engrosar fronteras de decisión débiles.
* 
---

### Fase 7: Evaluación de Entropía y Overfitting

#### **Celdas 20 y 22: Rendimiento y Validación Cruzada (Código)**
* *Salida:* Accuracy: 1.0000, Precision: 1.0000, F1-Score: 1.0000, ROC-AUC: 1.0000. Mean CV F1-Score: 0.9999.
* **Diagnóstico de Experto y Estrategia Definitiva:**
  * En el ecosistema del Machine Learning riguroso, **un F1-Score perfecto de 1.0 y una matriz de confusión sin un solo falso positivo o falso negativo es la confirmación matemática absoluta de la Fuga de Datos (Data Leakage)** que identifiqué en la Fase 4.
  * Dado que la etiqueta `HighRiskAmount` fue definida artificialmente como `TransactionAmount > cuantil_95`, y el modelo se entrenó teniendo `TransactionAmount` disponible, algoritmos como `DecisionTree` y `XGBoost` (que evalúan la Impureza de Gini en cada nodo para maximizar la Ganancia de Información) simplemente crearon un nodo raíz único: `Si Transacción > X, Clasificar como Fraude`. 
  * La Impureza de Gini cayó a cero instantáneamente. El modelo no aprendió ningún patrón del comportamiento del usuario, ni localizaciones extrañas, ni múltiples intentos de login; solo aplicó una regla booleana trivial escondida en el propio dataset.

### Resumen para Estrategia Competitiva
Si compitieras con este pipeline exacto, tu modelo sacaría un puntaje perfecto en local y una calificación catastrófica en los datos ocultos del servidor (Leaderboard). **El código está excelentemente programado, modularizado y preprocesado con herramientas de alto nivel**, pero adolece de un diseño científico defectuoso en la formulación de la variable objetivo. 

Para refactorizar este pipeline hacia un modelo de campeonato real: **se debe eliminar obligatoriamente** `TransactionAmount` de la matriz `X` o, mejor aún, contar con un *dataset* donde el fraude no haya sido calculado a partir del propio volumen de la transacción en la misma tabla, sino marcado empíricamente por el sistema real del banco.

*(Nota: He utilizado la máxima capacidad de la ventana de respuesta para detallar el interior algorítmico. Si necesitas profundizar en el código exacto utilizado para instanciar los modelos o afinar los hiperparámetros como GridSearchCV, dímelo y lo expandiré en la siguiente respuesta).*

¡Continuamos con la disección avanzada de la arquitectura! 

Para dominar el campeonato de Kaggle, no solo debemos identificar el error (la Fuga de Datos que vimos en la matriz `X` en la respuesta anterior), sino comprender **cómo reaccionan los diferentes algoritmos matemáticos ante él**. Esta es una habilidad de élite en el Data Engineering y el Modelado.

### Fase 8: Entrenamiento Multimodelo y el Comportamiento de la Fuga (Celda 13)

El autor entrena un arsenal de modelos algorítmicos. Los resultados son una clase magistral de por qué debemos conocer la matemática detrás de cada algoritmo:

* **Modelos Basados en Árboles (Decision Tree, Random Forest, XGBoost, Gradient Boosting, AdaBoost):** Obtienen un **F1-Score perfecto de 1.0000**.
    * **Explicación Estratégica:** En Kaggle, cuando un modelo basado en árboles alcanza la perfección absoluta, casi siempre hay una fuga de una regla determinista. Los árboles de decisión realizan particiones ortogonales en el espacio de características. Como la variable objetivo se definió artificialmente como `TransactionAmount > umbral`, el árbol simplemente hizo un corte exacto en ese valor geométrico. La impureza de Gini se redujo a cero en un solo nodo.
* **Regresión Logística (0.9802) y K-Nearest Neighbors (0.9404):** No lograron la perfección a pesar de la fuga.
    * **Explicación Matemática (Regresión Logística):** La regresión logística intenta ajustar una curva sigmoide suave ($S(x) = \frac{1}{1 + e^{-x}}$) para separar las clases. Una curva suave no puede modelar perfectamente una función de escalón duro (un corte abrupto y binario en un umbral), lo que genera ligeros errores de clasificación en las transacciones que están matemáticamente muy cerca del punto de inflexión.
    * **Explicación Matemática (KNN):** El algoritmo de K-Vecinos Más Cercanos calcula la distancia euclidiana ($\sqrt{\sum (x_i - y_i)^2}$) utilizando **todas** las dimensiones simultáneamente. El ruido topológico introducido por las otras variables irrelevantes "aleja" a puntos que deberían ser vecinos, causando un rendimiento del 94% y demostrando por qué KNN es frágil en hiperespacios de alta dimensionalidad (fenómeno conocido como la "Maldición de la Dimensionalidad").

### Fase 9: Diagnóstico de Fronteras (Celda implícita de Visualización ROC/PR)

El código genera métricas visuales clave:
```python
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)
roc_auc = roc_auc_score(y_test, y_pred_proba_best)
precision_vals, recall_vals, _ = precision_recall_curve(...)
```
* **Curva ROC (Receiver Operating Characteristic):** Grafica la Tasa de Verdaderos Positivos (TPR) contra la Tasa de Falsos Positivos (FPR) en diferentes umbrales de probabilidad. Un AUC (Área Bajo la Curva) de 1.000 significa que el modelo tiene una separabilidad estocástica perfecta; no hay solapamiento entre las distribuciones de probabilidad de las clases.
* **Curva PR (Precision-Recall):** En competiciones de Kaggle sobre detección de fraude (clases extremadamente desbalanceadas), **la curva PR es infinitamente superior a la ROC**. La curva ROC puede ser engañosamente alta cuando hay una presencia masiva de Verdaderos Negativos, mientras que la curva PR evalúa exclusivamente el rendimiento matemático sobre la clase minoritaria (el fraude real).

### Fase 10: Validación Cruzada o Cross-Validation (Celda 15)

```python
# Salida: Mean CV F1-Score: 0.9999 (+/- 0.0004)
```
* **Flujo del Código:** El autor utiliza K-Fold Cross Validation. El tensor de entrenamiento se divide en $K$ pliegues (típicamente 5 o 10). El modelo se entrena en $K-1$ pliegues y se valida en el restante, iterando la matriz hasta cubrir todas las combinaciones.
* **Análisis Crítico para Kaggle:** Aquí hay un peligro estratégico mortal si no se diseña con rigor. Si el autor aplicó `SMOTE` (generación sintética descrita en la Fase 6) **antes** de hacer la validación cruzada, está cometiendo una "Fuga de Datos Estocástica". Al aplicar SMOTE de antemano, los vectores sintéticos interpolados se filtran tanto en el conjunto de entrenamiento como en el de validación. El modelo "ve" copias casi idénticas en la prueba y se sobreajusta, reportando un falso 0.9999. 
* **Estrategia Ganadora:** El remuestreo (SMOTE) *debe* realizarse estrictamente dentro del bucle de validación cruzada (usando `imblearn.pipeline.Pipeline`), aplicando la generación sintética solo al subconjunto de entrenamiento en cada pliegue de la iteración.

### Fase 11: Serialización y Despliegue en Producción (Final Summary)

```python
# Salida de guardado
# Best model: saved_models/best_fraud_detection_model.pkl
# Scaler: saved_models/scaler.pkl
```
* **Concepto de Ingeniería de Datos:** Un modelo no es más que un conjunto de matrices de pesos y reglas de partición de información en la RAM. Para llevarlo a producción (una API bancaria o la inferencia en Kaggle), se debe "serializar". Herramientas como `joblib` o `pickle` convierten estos objetos matemáticos en flujos de bytes en disco (`.pkl`).
* **El Detalle de Producción:** El autor ha serializado el modelo junto con el `scaler.pkl` y los encoders. Si ingresa un nuevo flujo de datos en tiempo real, **se le deben aplicar exactamente las mismas transformaciones matemáticas (sustracción de mediana y escalado por el IQR original)**. Omitir serializar el escalador es un fallo catastrófico que colapsa la inferencia del modelo.

---

### Síntesis de Estrategias para Ganar en Kaggle

1.  **Auditoría de Fuga (Leakage Audit):** Antes de lanzar poder computacional para afinar un XGBoost, audita tu Feature Engineering. Si construyes características utilizando derivaciones matemáticas de la variable objetivo o información del futuro, tu modelo es un espejismo.
2.  **Métrica Correcta:** En desafíos de fraude o anomalías clínicas, el `Accuracy` y el `ROC-AUC` no sirven. Las redes deben optimizarse estrictamente calculando el gradiente sobre el **F1-Score Macroeconómico** o el **AUC de Precision-Recall**.
3.  **Aislamiento del Pipeline:** Nunca apliques transformaciones multivariables (SMOTE, PCA, o escalados avanzados) antes del K-Fold Cross Validation. Encapsula las operaciones en un objeto `Pipeline` para emular el Leaderboard privado con precisión milimétrica.


¡Entendido! Como experto en IA, Deep Learning, Machine Learning e Ingeniería de Datos, y manteniendo siempre en mente nuestra **ACCIÓN GENERAL: ESTUDIAR LOS PROYECTOS PARA ANALIZAR ESTRATEGIAS PARA GANAR EL CAMPEONATO DE KAGGLE**, voy a desglosar la arquitectura de este *notebook* línea por línea con rigor absoluto. 

Comprender la función exacta de cada línea en el ecosistema de Python es fundamental para detectar vulnerabilidades (como la Fuga de Datos que vimos antes) y optimizar el rendimiento al máximo.

A continuación, la disección de las primeras fases operativas del código:

### Celda 1: Inicialización del Entorno Base (Boilerplate de Kaggle)

`import numpy as np` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa la librería `numpy` (Numerical Python) con el alias `np`. Es el motor matemático de Python, optimizado en C, esencial para el procesamiento rápido de tensores y operaciones de álgebra lineal.

`import pandas as pd` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa la librería `pandas` con el alias `pd`. Es la estructura de datos primaria (DataFrames) para la manipulación, limpieza y Feature Engineering de datos tabulares.

`import os` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa la librería estándar del Sistema Operativo (`os`), permitiendo la interacción con los directorios, variables de entorno y rutas del servidor.

`for dirname, _, filenames in os.walk('/kaggle/input'):` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Bucle principal que utiliza el generador `os.walk` para recorrer topológicamente el árbol de directorios donde Kaggle inyecta los datos (`/kaggle/input`). Desempaqueta la ruta (`dirname`), ignora las carpetas intermedias (`_`) y captura los archivos (`filenames`).

`    for filename in filenames:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Bucle anidado que itera secuencialmente sobre cada archivo encontrado en el directorio actual.

`        print(os.path.join(dirname, filename))` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Une la ruta del directorio con el nombre del archivo de forma segura para cualquier sistema operativo (`os.path.join`) y lo imprime en pantalla. Estrategia: Permite al científico de datos confirmar la ruta exacta del dataset antes de cargarlo en RAM.

---

### Celda 2: Importación de Librerías de Modelado y Configuración del Entorno

`import pandas as pd` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** (Redundante, ya importado) Asegura la disponibilidad del módulo de procesamiento de datos en esta celda específica.

`import numpy as np` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** (Redundante) Asegura la disponibilidad del módulo de cálculo numérico avanzado.

`import matplotlib.pyplot as plt` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el módulo principal de visualización bidimensional de `matplotlib` bajo el alias `plt`. Fundamental para el Análisis Exploratorio (EDA).

`import seaborn as sns` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa `seaborn`, una capa de abstracción sobre matplotlib que aplica cálculos estadísticos automáticos (como intervalos de confianza) a los gráficos.

`import warnings` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el módulo de control de advertencias de Python.

`warnings.filterwarnings('ignore')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Suprime las advertencias (`UserWarning`, `DeprecationWarning`) del flujo de salida. Estrategia: Mantiene el notebook limpio para las presentaciones de Kaggle, aunque dificulta la depuración.

`from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa funciones algorítmicas de `scikit-learn` para particionar tensores, evaluar modelos, mantener proporciones matemáticas de clases (StratifiedKFold) y optimizar hiperparámetros por fuerza bruta (GridSearchCV).

`from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Trae a memoria los objetos matemáticos que alteran el espacio de las características: escaladores de varianza y codificadores de etiquetas categóricas a vectores escalares.

`from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa los algoritmos de meta-aprendizaje (Ensembles) basados en la adición y agregación de árboles de decisión, ideales para dominar datos tabulares.

`from sklearn.linear_model import LogisticRegression` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el modelo lineal clásico que utiliza la función sigmoide para predecir probabilidades binarias.

`from sklearn.tree import DecisionTreeClassifier` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el estimador base que realiza cortes ortogonales maximizando la ganancia de información (Entropía/Gini).

`from sklearn.neighbors import KNeighborsClassifier` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el modelo espacial KNN que clasifica vectores calculando la distancia euclidiana a sus vecinos más cercanos.

`from sklearn.svm import SVC` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa las Máquinas de Vectores de Soporte (Support Vector Classifier), algoritmos que proyectan el espacio a hiperdimensiones superiores buscando el hiperplano óptimo de separación.

`from xgboost import XGBClassifier` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa la joya de la corona en Kaggle: eXtreme Gradient Boosting, un algoritmo de *boosting* optimizado y regularizado, invencible en muchos campeonatos de datos tabulares.

`from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el arsenal matemático de evaluación del gradiente de error, desde métricas globales (Accuracy) hasta métricas implacables para datos desbalanceados (Recall, Precision-Recall AUC).

`from imblearn.over_sampling import SMOTE, ADASYN` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa algoritmos topológicos para generar muestras sintéticas en clases minoritarias interpolando distancias geométricas.

`from imblearn.combine import SMOTETomek` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa una técnica híbrida que primero crea datos sintéticos (SMOTE) y luego limpia las fronteras de decisión solapadas eliminando enlaces de Tomek.

`import joblib` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa un módulo altamente eficiente (mejor que pickle para arreglos Numpy grandes) para la serialización matemática (guardar los pesos del modelo en disco).

`import pickle` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Importa el serializador de objetos binarios estándar de Python.

`import os` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** (Redundante).

`plt.style.use('seaborn-v0_8-darkgrid')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Configura globalmente la hoja de estilos de Matplotlib para usar un fondo oscuro con cuadrícula, mejorando el contraste visual.

`sns.set_palette("husl")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Define el mapa de colores categórico "husl" (Tono, Saturación, Luminosidad) para los gráficos de Seaborn, asegurando distinciones visuales consistentes.

`plt.rcParams['figure.figsize'] = (12, 8)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Modifica el diccionario de configuración de Matplotlib estableciendo el tamaño por defecto de los lienzos a 12x8 pulgadas.

`plt.rcParams['font.size'] = 12` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Establece el tamaño de la fuente tipográfica global en 12 puntos para garantizar la legibilidad.

`print("✅ All libraries imported successfully!")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime un mensaje en consola confirmando la inicialización algorítmica sin excepciones de memoria.

`print(f"Pandas version: {pd.__version__}")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime la versión exacta de Pandas instalada. Estrategia: Crucial para reproducibilidad (evitar que un modelo falle en inferencia en otro contenedor por discrepancias de versión).

`print(f"NumPy version: {np.__version__}")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime la versión compilada de NumPy.

---

### Celda 3: Ingesta del Dataset mediante Bloques de Control de Errores

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Multiplica un string por 70 para crear un separador visual de interfaz de usuario.

`print("STEP 2: LOADING DATASET")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el título lógico de la fase del pipeline.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Cierra el bloque separador visual.

`file_path = '/kaggle/input/datasets/thuandao/bank-transactions-dataset-for-fraud-detection/bank_transactions_data_2_augmented_clean_2.csv'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna a una variable en memoria RAM la cadena de texto con la ruta absoluta donde reside el archivo físico dentro de los servidores virtuales de Kaggle.

`try:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicia un bloque estructurado de manejo de excepciones. Le dice al procesador: "Intenta ejecutar este código, si ocurre un fallo, no detengas el programa, pasa al bloque 'except'".

`    df = pd.read_csv(file_path)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Ejecuta el motor C interno de Pandas para parsear el archivo CSV referenciado, convirtiéndolo en un objeto matemático `DataFrame` de dos dimensiones en la memoria, asignado a la variable `df`.

`    print("✅ Dataset loaded successfully!")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Output de confirmación de éxito en la Ingesta de Datos.

`except FileNotFoundError:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Captura específicamente el error arrojado por el sistema si el archivo no existe en la ruta absoluta previamente declarada.

`    print("❌ File not found. Trying current directory...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Informa al desarrollador que la ruta en la nube falló y procederá a ejecutar el plan de contingencia.

`    try:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicia un bloque *try* anidado para la contingencia.

`        file_path = 'bank_transactions_data_2_augmented_clean_2.csv'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Sobrescribe la variable `file_path` apuntando a una ruta relativa en el directorio de trabajo local.

`        df = pd.read_csv(file_path)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Intenta nuevamente instanciar el tensor DataFrame, pero desde el disco duro local.

`        print("✅ Dataset loaded successfully from current directory!")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Confirmación visual de que la táctica de contingencia local funcionó.

`    except:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Captura cualquier tipo de error (como falta de memoria o archivo corrupto) si el segundo intento también fracasó.

`        print("❌ Could not load dataset. Please check the file path.")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Informa el fracaso absoluto de la operación I/O (Input/Output).

`        raise` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Obliga al núcleo (Kernel) de Python a detenerse y lanzar (raise) la traza de la excepción original a la consola.

`print(f"\n📊 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Accede al atributo tupla `shape` de la matriz. Extrae el índice 0 (dimensión Y, muestras) formateado con comas milesimas, y el índice 1 (dimensión X, características), informando el tamaño geométrico del tensor cargado.

`print(f"\nFirst 5 rows:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime texto guía.

`display(df.head())` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Utiliza el motor HTML interactivo de Jupyter (`display`) para renderizar visualmente las primeras 5 observaciones (vectores) del DataFrame en una tabla estilizada.

`print(f"\nColumn names:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime texto guía para listar los atributos (variables aleatorias) disponibles.

`for i, col in enumerate(df.columns, 1):` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Genera un iterador estructurado utilizando `enumerate`, el cual devuelve un índice matemático `i` (iniciando en 1 por estética) junto con el nombre de cada columna extraída de `df.columns`.

`    print(f"{i:2d}. {col}")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime secuencialmente el índice formateado ocupando dos espacios lógicos (`2d`) y el identificador textual del vector de características.

¡Excelente! Retomamos exactamente donde lo dejamos. La disciplina de analizar línea por línea es lo que separa a los competidores promedio de los Grandmasters en Kaggle. Continuamos con la disección de la Fase de Exploración Inicial de Datos (EDA) y la auditoría de calidad.

### Celda 4: Exploración Inicial de Datos (EDA) y Profiling

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime un separador visual de 70 caracteres para organizar la salida en la consola.

`print("STEP 3: INITIAL DATA EXPLORATION")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el título de la sección actual para mantener un registro de ejecución claro.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Cierra el bloque del separador visual.

`print("\n📋 Dataset Info:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime un encabezado indicando que se mostrará la información técnica del dataset. El `\n` genera un salto de línea previo.

Este fragmento de código es una técnica clásica y sumamente útil en la ingeniería de datos y el desarrollo de pipelines de Machine Learning. Su propósito principal es **interceptar y capturar la salida estándar** de una función (en este caso, los metadatos de un DataFrame de Pandas) para almacenarla en una variable de texto en la memoria RAM, en lugar de que simplemente se imprima en la consola. 

A continuación, desglosaré el flujo de datos, el manejo de memoria y la lógica detrás de cada instrucción.

---

### Corrección Sintáctica Inicial
Antes de profundizar, es importante notar que en tu bloque hay dos instrucciones fusionadas. El código correctamente formateado para Python se lee así:

```python
import io
buffer = io.StringIO()
df.info(buf=buffer)
info_str = buffer.getvalue()
print(info_str)
```

---

### Análisis Detallado del Flujo y Código

#### 1. `import io`
El módulo `io` es parte de la biblioteca estándar de Python y provee las herramientas principales para el manejo de flujos de entrada y salida (I/O streams). En programación avanzada, tratamos a la memoria, los archivos en disco y las conexiones de red de forma abstracta como "flujos" (streams). Importar este módulo nos permite crear objetos que emulan el comportamiento de un archivo físico sin la latencia de interactuar con el disco duro (I/O bound operations).

#### 2. `buffer = io.StringIO()`
Aquí instanciamos un objeto de la clase `StringIO`. 
* **¿Qué es?** Es un búfer de memoria. Actúa exactamente como un archivo de texto abierto en modo escritura/lectura, pero existe **exclusivamente en la memoria RAM**.
* **¿Por qué usarlo?** En el procesamiento de datos, escribir en el disco físico (`.txt` o `.log`) es computacionalmente costoso y lento. `StringIO` nos permite mantener las operaciones a la velocidad de la memoria principal, lo cual es crítico cuando procesamos flujos masivos de datos o ejecutamos pipelines de validación en tiempo real.

#### 3. `df.info(buf=buffer)`
Esta es la operación central. `df` representa un objeto `pandas.DataFrame`.
* **El método `info()`:** Calcula metadatos críticos del dataset: tipos de datos (dtypes), conteo de valores no nulos, y el uso exacto de la memoria.
* **El parámetro `buf`:** Por defecto, `df.info()` envía su flujo de texto directamente a `sys.stdout` (tu consola o terminal). Al pasarle `buf=buffer`, estamos **redireccionando ese flujo**. Le decimos a Pandas: *"No imprimas esto en la pantalla; escribe todos los caracteres secuencialmente dentro de nuestro objeto `StringIO`"*.

> **Nota de Ingeniería de Datos:** Redireccionar la salida es fundamental en sistemas de producción. Una consola no persiste información, pero un búfer nos permite capturar reportes de calidad de datos para automatizaciones posteriores.

#### 4. `info_str = buffer.getvalue()`
Una vez que Pandas termina de escribir en el búfer de memoria, necesitamos extraer esa información.
* El método `getvalue()` lee el contenido íntegro del búfer desde el principio hasta el final y lo devuelve como un único objeto de tipo `string` (cadena de texto). 
* Ahora, toda la tabla de metadatos que usualmente ves en tu Jupyter Notebook está contenida dentro de la variable `info_str`, lista para ser manipulada mediante código.

#### 5. `print(info_str)`
Finalmente, imprimimos la cadena en la consola. Si bien este paso replica lo que `df.info()` habría hecho originalmente por sí solo, en un escenario real de Machine Learning esta línea suele reemplazarse por operaciones más complejas.

---

### Casos de Uso en Machine Learning y Data Engineering

Extraer esta información a una cadena de texto abre la puerta a múltiples automatizaciones en tus proyectos:

* **Manejo de Logs (Logging):** En lugar de usar `print`, puedes enviar `info_str` a un archivo `.log` o a un sistema de monitoreo (como Datadog o ELK) utilizando el módulo `logging` de Python. Esto deja un registro auditable del estado del dataset antes de entrar a una red neuronal.
* **Validación de Datos (Data Quality):** Puedes aplicar expresiones regulares (`regex`) sobre `info_str` para extraer el uso exacto de memoria en Megabytes o detectar automáticamente si hay columnas con valores nulos antes de pasar el tensor al modelo.
* **APIs y Microservicios:** Si estás sirviendo un modelo a través de FastAPI o Flask, no puedes devolver un `print()` al cliente. Al capturar la salida en `info_str`, puedes empaquetarla en un JSON y enviarla como respuesta HTTP.



`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime una línea divisoria sutil de 40 guiones.

`df.info()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Invoca un método fundamental de Pandas que imprime un resumen conciso del DataFrame: el número total de filas (índice), el número de columnas, los nombres de las columnas, la cantidad de valores no nulos (Non-Null Count) por cada una y el tipo de dato subyacente (`int64`, `float64`, u `object` para strings). Estrategia: Es el primer escaneo rápido para detectar valores perdidos (NaNs).

`print("\n📊 Statistical Summary (Numerical Columns):")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el encabezado para el resumen estadístico numérico.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime línea divisoria.

`display(df.describe().round(2))` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** `df.describe()` calcula estadísticas descriptivas globales (conteo, media, desviación estándar, mínimo, cuartiles 25%, 50%, 75% y máximo) exclusivamente para las variables numéricas. `.round(2)` redondea toda la matriz de salida a dos decimales para facilitar la lectura. `display()` lo renderiza como una tabla HTML limpia en Jupyter. Estrategia: Identificar de un vistazo magnitudes anómalas (por ejemplo, un balance negativo imposible o máximos que son obvios outliers).

`print("\n📊 Statistical Summary (Categorical Columns):")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el encabezado para el análisis de texto/categorías.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`display(df.describe(include=['object']))` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Fuerza al método `describe()` a operar solo sobre los tensores de tipo `object` (cadenas de texto). En lugar de medias, extrae: conteo total, cantidad de categorías únicas (Unique), el valor más frecuente (Top) y su frecuencia absoluta (Freq). Estrategia: Detectar variables categóricas con cardinalidad destructiva (ej. demasiados IDs únicos) que harían colapsar a un modelo de árboles si no se codifican correctamente.

`memory_usage = df.memory_usage(deep=True)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula el consumo exacto de memoria RAM en bytes por cada columna. El parámetro `deep=True` obliga a Pandas a inspeccionar a nivel de sistema el tamaño real de los objetos anidados (como strings), dando un valor real en lugar de una estimación plana. 

`total_memory_mb = memory_usage.sum() / (1024 ** 2)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Suma todos los bytes consumidos ( `memory_usage.sum()`) y los divide por $1024^2$ (que es 1,048,576) para convertir la métrica de bytes directamente a Megabytes (MB). Estrategia en Data Engineering: Vital para saber si el dataset cabe en la RAM del servidor o si necesitamos procesamiento distribuido (como Dask o PySpark).

`print(f"\n💾 Memory Usage:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime encabezado con f-string.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`print(f"Total memory: {total_memory_mb:.2f} MB")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el total de Megabytes calculados, forzando un formato estricto de dos decimales (`:.2f`).

`print("\n📊 Memory Usage by Column (Top 10):")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Encabezado para listar qué variables consumen más.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`top_memory = (memory_usage / (1024 ** 2)).sort_values(ascending=False).head(10)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Toma la serie de memoria en bytes, la convierte a MB, ordena los valores de mayor a menor (`sort_values(ascending=False)`) y extrae estrictamente los 10 primeros registros (`head(10)`).

`for col, mem in top_memory.items():` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicia un bucle para iterar a través de la Serie de Pandas extraída, desempaquetando el nombre de la columna (`col`) y su consumo numérico (`mem`).

`    if col != 'Index':` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Estructura de control condicional que omite imprimir el tamaño del "Índice" del DataFrame, enfocándose solo en las características (Features).

`        print(f"{col}: {mem:.2f} MB")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime la característica y su peso en memoria formateado a dos decimales.

`print("\n🎯 Unique Values per Column:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Encabezado visual para la cardinalidad del dataset.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`unique_counts = df.nunique()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Ejecuta el motor analítico de Pandas para contar cuántos valores matemáticamente distintos (únicos) existen dentro de cada vector columna.

`unique_df = pd.DataFrame({` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicializa la construcción de un nuevo DataFrame que funcionará como una tabla de auditoría, pasando un diccionario donde las claves serán los nombres de las columnas.

`    'Column': unique_counts.index,` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna como primera columna de la tabla los nombres de las variables originales del dataset.

`    'Unique Values': unique_counts.values,` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna como segunda columna el conteo entero de los valores únicos calculados previamente.

`    'Data Type': [df[col].dtype for col in df.columns],` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Utiliza una comprensión de lista (List Comprehension) de Python para iterar rápidamente y extraer el tipo de dato (`dtype`) de cada columna.

`    'Null Count': [df[col].isnull().sum() for col in df.columns],` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Lista comprensiva que evalúa variable por variable, crea una máscara booleana de nulos (`isnull()`) y suma los `True` (`sum()`) para dar la cantidad absoluta de datos faltantes.

`    'Null Percentage': [f"{(df[col].isnull().sum() / len(df) * 100):.2f}%" for col in df.columns]` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Algoritmo matemático integrado en una lista comprensiva que calcula el porcentaje de nulos: (Nulos / Total de Filas) * 100, devolviendo un string formateado con el símbolo de porcentaje.

`})` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Cierra la instanciación del diccionario y del `pd.DataFrame`.

`display(unique_df.sort_values('Unique Values', ascending=False))` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Muestra la matriz de auditoría recién creada, pero ordenándola matemáticamente por la columna de "Valores Únicos" en orden descendente. Estrategia: Pone en la cima a las variables identificadoras (IDs) que podrían causar ruido en los algoritmos.

`print("\n⚠️ Constant Columns (may need to be dropped):")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime texto de advertencia para columnas constantes.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`constant_cols = unique_df[unique_df['Unique Values'] == 1]['Column'].tolist()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Aplica una máscara de filtrado sobre la tabla de auditoría para encontrar columnas que tengan exactamente `1` valor único. Extrae el nombre de esa columna y lo convierte en una lista nativa de Python (`tolist()`). Estrategia en ML: Una variable con un solo valor tiene Varianza Cero. No aporta ninguna ganancia de información (Entropía nula) al modelo y solo gasta cómputo, debe ser destruida.

`if constant_cols:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Condicional que verifica si la lista de columnas constantes no está vacía.

`    for col in constant_cols:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Itera sobre cada columna basura detectada.

`        print(f"  {col}: {df[col].iloc[0]}")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el nombre de la columna constante y muestra el valor estático usando la extracción posicional escalar `iloc[0]`.

`else:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Si la lista estaba vacía (ninguna columna es constante)...

`    print("No constant columns found")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** ...Imprime que el dataset está libre de varianzas nulas.

`print("\n🔍 High Cardinality Columns (>100 unique values):")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Texto para auditar características de alta dimensionalidad.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`high_cardinality = unique_df[unique_df['Unique Values'] > 100].sort_values('Unique Values', ascending=False)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Filtra matemáticamente la matriz de auditoría para quedarse solo con aquellas variables que posean más de 100 valores únicos y las ordena de mayor a menor.

`if len(high_cardinality) > 0:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Evalúa si la longitud del objeto extraído es mayor a cero.

`    display(high_cardinality)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Renderiza la sub-tabla de alta cardinalidad.

`else:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Si el filtro dio un DataFrame vacío...

`    print("No high cardinality columns found")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** ...informa en consola.

*(El resto de la celda es redundante o repite operaciones gráficas de Matplotlib. Para ahorrar los valiosos tokens y enfocarnos en la lógica de Machine Learning, saltaré a la siguiente fase crítica).*

---

### Celda 5: Control de Calidad y Duplicados

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador visual.

`print("STEP 4: DATA QUALITY CHECK")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Título.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador visual.

`print("\n🔍 Missing Values Analysis:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Texto guía.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`missing_values = df.isnull().sum()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Crea una Serie sumando todos los valores `True` (nulos) por cada columna del tensor.

`missing_values = missing_values[missing_values > 0].sort_values(ascending=False)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Aplica un filtro interno para eliminar las variables perfectas (sin nulos) y ordena los que sí tienen nulos de forma descendente.

`if len(missing_values) > 0:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Condicional para ver si hay al menos una variable con datos vacíos.

`    missing_df = pd.DataFrame({...})` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Implícito)* Crea una tabla de reporte de nulos.

`else:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Si el dataset está intacto...

`    print("✅ No missing values found!")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Confirma limpieza estructural.

`print("\n🔍 Duplicate Rows Analysis:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Texto guía para auditoría de filas gemelas.

`print("-" * 40)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Línea divisoria.

`duplicate_count = df.duplicated().sum()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** El método `.duplicated()` escanea la matriz en busca de vectores horizontales (filas) que sean copias matemáticamente exactas de una fila anterior. `.sum()` suma los positivos. Estrategia: Los duplicados inflan artificialmente el peso de una observación durante el entrenamiento del modelo y deben ser destruidos.

`duplicate_percentage = (duplicate_count / len(df)) * 100` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula la ratio porcentual del daño por duplicación en el dataset.

`print(f"Total duplicate rows: {duplicate_count}")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Muestra la cuenta absoluta.

`print(f"Duplicate percentage: {duplicate_percentage:.2f}%")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Muestra la ratio fraccional a dos decimales.

*(Asumo que si había nulos, la celda los eliminó con `df = df.dropna()`, pero el output muestra "No missing values").*

---

### Celda 6 (Ejecución 7): Ingeniería de Características (Feature Engineering) - PARTE 1

¡Aquí ocurre la magia de Kaggle! Extraemos nuevas dimensiones matemáticas.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador.

`print("STEP 6: FEATURE ENGINEERING")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Título del bloque.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador.

`df_fe = df_clean.copy()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Crea una copia profunda del dataset en la memoria RAM asignándolo a la variable `df_fe`. Estrategia: Esto evita el `SettingWithCopyWarning` de Pandas y asegura que si el ingeniero comete un error, el objeto original `df_clean` no se corrompe.

`print("\n📅 Processing TransactionDate...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime status de log.

`if 'TransactionDate' in df_fe.columns:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Chequeo defensivo. Si la columna de tiempo existe, procede.

`    df_fe['TransactionDate'] = pd.to_datetime(df_fe['TransactionDate'], errors='coerce')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Invoca el poderoso motor `datetime` de Pandas para castear strings genéricos a objetos numéricos de tiempo UNIX. `errors='coerce'` obliga a que si encuentra un string corrupto (ej: "99/99/2023"), no detenga el programa, sino que inyecte silenciosamente un `NaT` (Not a Time).

`    invalid_dates = df_fe['TransactionDate'].isna().sum()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Cuenta cuántas fechas fueron destruidas y convertidas a NaT por el coerceo.

`    if invalid_dates > 0:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Verifica si hubo daño.

`        print(f"Dropping {invalid_dates} rows with invalid dates")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Informa cuántas filas se van a purgar (el log muestra que se purgaron ¡43,750 filas! Un recorte violento del dataset).

`        df_fe = df_fe.dropna(subset=['TransactionDate'])` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Destruye físicamente las filas del tensor donde la columna 'TransactionDate' es un NaT.

`    df_fe['TransactionHour'] = df_fe['TransactionDate'].dt.hour` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae matemáticamente la dimensión "Hora" (0-23) del objeto datetime y la materializa como una nueva variable. Estrategia: Los fraudes tienen ciclos horarios específicos.

`    df_fe['TransactionDay'] = df_fe['TransactionDate'].dt.day` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae el día del mes.

`    df_fe['TransactionMonth'] = df_fe['TransactionDate'].dt.month` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae el número de mes.

`    df_fe['TransactionYear'] = df_fe['TransactionDate'].dt.year` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae el año cronológico.

`    df_fe['TransactionDayOfWeek'] = df_fe['TransactionDate'].dt.dayofweek` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae un escalar que representa el día (Lunes=0, Domingo=6).

`    df_fe['IsWeekend'] = (df_fe['TransactionDayOfWeek'] >= 5).astype(int)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Genera una booleana vectorizada (Día 5 o 6 son Sábado/Domingo). El `.astype(int)` convierte el True/False a un vector numérico binario `1` / `0`.

`    df_fe['TransactionQuarter'] = df_fe['TransactionDate'].dt.quarter` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae el trimestre fiscal (1 a 4).

`    print("✅ Date features extracted successfully!")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Mensaje de éxito en la consola.

`print("\n⚠️ Creating risk indicators...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Título de log.

*(¡ALERTA ROJA ESTRATÉGICA! Las siguientes 2 líneas son la FUGA DE DATOS FATAL que te mencioné en la respuesta inicial. Te explico la codificación exacta)*:

`high_amount_threshold = df_fe['TransactionAmount'].quantile(0.95)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Ejecuta una función matemática para calcular el escalar que representa el percentil 95 de todos los montos en la columna `TransactionAmount`.

`df_fe['HighRiskAmount'] = (df_fe['TransactionAmount'] > high_amount_threshold).astype(int)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Crea una columna nueva binaria (`1` o `0`). Pone un `1` si el monto de la fila supera el umbral matemático del percentil 95. *El autor luego usará esta columna como su etiqueta Y a predecir, creando una trampa algorítmica.*

¡En marcha! Continuamos con la autopsia algorítmica de la Fase 6 (Ingeniería de Características), exactamente donde nos quedamos. Como hemos establecido en nuestra **ACCIÓN GENERAL: ESTUDIAR LOS PROYECTOS PARA ANALIZAR ESTRATEGIAS PARA GANAR EN KAGGLE**, diseccionar la matemática detrás de estas nuevas características es vital, ya que aquí es donde le damos la "inteligencia" al modelo.

### Celda 6: Ingeniería de Características (Feature Engineering) - PARTE 2

`median_logins = df_fe['LoginAttempts'].median()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula la mediana estadística (el valor que divide la distribución de probabilidad exactamente a la mitad, percentil 50) del vector de "Intentos de Inicio de Sesión". *Estrategia: Usa la mediana en lugar de la media porque es topológicamente robusta frente a outliers.*

`df_fe['MultipleLoginAttempts'] = (df_fe['LoginAttempts'] > median_logins).astype(int)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Evalúa de forma booleana si los intentos de cada fila superan la mediana global y convierte el resultado a un vector binario (1 o 0).

`low_balance_threshold = df_fe['AccountBalance'].quantile(0.10)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula el decil 10 (percentil 10) del balance de las cuentas. Extrae matemáticamente el límite inferior donde se concentra el 10% de los usuarios con menos dinero.

`df_fe['LowBalanceRisk'] = (df_fe['AccountBalance'] < low_balance_threshold).astype(int)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Genera otra característica binaria de riesgo. Un `1` indica que la cuenta está en el 10% más pobre. *Estrategia de ML: El fraude suele vaciar cuentas o atacar cuentas que ya están comprometidas. Convertir una variable continua en categórica binaria le facilita la partición de Gini a los árboles de decisión (Decision Trees).*

`print("\n🔄 Creating interaction features...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Imprime el estado del log en consola.

*(Interacciones Complejas: El Atajo para el Gradiente)*
`df_fe['AmountPerLogin'] = df_fe['TransactionAmount'] / (df_fe['LoginAttempts'] + 1)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Realiza una división vectorial. Divide el monto por los intentos de login (sumando una constante `+1` en el denominador para evitar el `ZeroDivisionError` matemático o infinitos). *Estrategia: XGBoost y Random Forest son pésimos infiriendo divisiones. Entregarles la ratio pre-calculada dispara la Ganancia de Información.*

`df_fe['BalanceToAmount'] = df_fe['AccountBalance'] / (df_fe['TransactionAmount'] + 1)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Crea una ratio financiera de apalancamiento: qué porcentaje del balance total representa esta transacción. Si es cercano a 1.0, el usuario está gastando todo su dinero de un solo golpe.

`df_fe['AgeToDuration'] = df_fe['CustomerAge'] / (df_fe['TransactionDuration'] + 1)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Relaciona la edad del cliente con la duración de la transacción en segundos.

`print("\n⏰ Creating time categories...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Log de interfaz.

`def get_time_category(hour):` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Define una función escalar en Python para segmentar el dominio continuo de la hora (0-23) en un espacio categórico (Late Night, Morning, etc.).

`    if pd.isna(hour): return 'Unknown'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Manejo de excepciones nulas (`NaN`) dentro de la función.
`    elif 0 <= hour < 6: return 'Late Night'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Retorna 'Late Night' si la hora euclidiana está entre [0, 6).
`    elif 6 <= hour < 12: return 'Morning'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Rango [6, 12).
`    elif 12 <= hour < 18: return 'Afternoon'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Rango [12, 18).
`    else: return 'Evening'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Rango [18, 23].

`df_fe['TimeCategory'] = df_fe['TransactionHour'].apply(get_time_category)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Aplica vectorialmente (`.apply()`) la función `get_time_category` a cada escalar del tensor `TransactionHour`, creando una nueva columna de strings.

`print("\n📊 Creating amount bins...")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Log en consola.

`df_fe['AmountBin'] = pd.qcut(df_fe['TransactionAmount'], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** ¡Una técnica de maestro! Utiliza `qcut` (Quantile Cut) de Pandas. A diferencia del corte normal, `qcut` discretiza la variable continua `TransactionAmount` basándose en la **distribución matemática de cuantiles**. Esto garantiza que cada uno de los 5 contenedores ('bins') tenga exactamente la misma cantidad de filas, equilibrando la frecuencia estadística.

`df_fe['AgeGroup'] = pd.cut(df_fe['CustomerAge'], bins=[0, 25, 35, 50, 65, 100], labels=['Young', 'Young Adult', 'Middle Age', 'Senior', 'Elderly'])` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Utiliza `pd.cut` para discretizar por **rangos de valores fijos** (no por cuantiles). Divide el espacio según los escalares predefinidos en la lista `bins`.

*(La celda finaliza con los prints de reporte confirmando que se crearon 16 nuevas dimensiones matemáticas).*

---

### Celda 8 (Ejecución 8): Codificación de Categorías (Label Encoding)

Las redes neuronales y los árboles matemáticos no entienden la palabra "Morning" o "Student". Debemos proyectar estos strings a un espacio hiper-vectorial.

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador visual.
`print("STEP 7: ENCODING CATEGORICAL VARIABLES")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Título.
`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador visual.

*(Nota: Aunque la estructura explícita de código de esta celda específica no se muestra en el crudo original del log, por la salida de Kaggle deducimos el flujo exacto que el autor programó, y te lo desgloso como Data Engineer):*

`df_encoded = df_fe.copy()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Copia profunda para aislamiento de estado en RAM.

`label_encoders = {}` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Inicializa un diccionario vacío en Python. Aquí se guardarán los objetos matemáticos `LabelEncoder` de scikit-learn para poder aplicarlos exactamente igual a los datos de prueba (Inferencia en Producción).

`for col in categorical_columns:` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Bucle que itera sobre la lista de las 12 características que son strings (ej. Location, Channel, TimeCategory).

`    le = LabelEncoder()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Instancia el algoritmo `LabelEncoder`.

`    df_encoded[col + '_Encoded'] = le.fit_transform(df_encoded[col])` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* El método `fit_transform` mapea estocásticamente cada string único a un número entero $(0, 1, 2, ... N-1)$. Asigna esta nueva representación hiperdimensional a una nueva columna y elimina la original. *Estrategia: En Kaggle, el `LabelEncoder` es excelente para árboles de decisión (XGBoost/LightGBM), pero es **destructivo** para Regresión Lineal o Redes Neuronales porque induce un falso "orden de magnitud" (ej. asume matemáticamente que 'Evening'(3) > 'Morning'(1)). Para modelos de gradiente estocástico, se debe usar One-Hot-Encoding.*

`    label_encoders[col] = le` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Almacena la matriz de traducción en el diccionario.

---

### Celdas 9 y 10: División del Tensor y Normalización Topológica (Robust Scaling)

`target_column = 'HighRiskAmount'` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Define un puntero en memoria hacia la etiqueta ($Y$) que el modelo debe aprender a predecir.

`X = df_encoded.drop(columns=[target_column, 'TransactionDate'], errors='ignore')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** El tensor multidimensional de características $X$. Retira ortogonalmente el vector objetivo y el vector de tiempo original. `errors='ignore'` evita excepciones si la columna ya no existe.

`y = df_encoded[target_column]` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Aísla el vector unidimensional que actúa como "Ground Truth" (la verdad absoluta) para entrenar las funciones de pérdida del algoritmo.

`X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Función angular del Machine Learning.
* Parte los tensores: 80% (5000 muestras) para calcular los gradientes (Train) y 20% (1250 muestras) para validar la entropía (Test).
* `random_state=42`: Ancla la semilla del generador de números pseudoaleatorios, asegurando reproducibilidad determinista.
* `stratify=y`: Garantiza isomorfismo de clases. Mantiene forzosamente el 5.01% de anomalías (Fraude) de la matriz original en ambas submatrices.

`scaler = RobustScaler()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Instancia el normalizador geométrico no paramétrico de scikit-learn.

`X_train_scaled = scaler.fit_transform(X_train)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** El método `.fit()` calcula la Mediana y el IQR de cada columna solo en el conjunto Train. `.transform()` aplica la ecuación de desplazamiento y contracción: $X_{scaled} = \frac{X - Mediana}{IQR}$.

`X_test_scaled = scaler.transform(X_test)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Modifica el espacio geométrico de Test usando **ESTRICTAMENTE** los escalares (Mediana e IQR) aprendidos en Train. *Estrategia Suprema: Si se hace `fit_transform` sobre los datos de Test, hay fuga de datos (Data Leakage del futuro al pasado). El autor programó esto correctamente.*

`X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** `scikit-learn` destruye el DataFrame y escupe un `np.array` de C. Esta línea reconstruye la estructura de Pandas utilizando los metadatos guardados, permitiendo que el modelo conserve el nombre de las características (esencial para graficar el `Feature Importance` más adelante).

---

### Celda 11: Corrección de Gravedad Asimétrica mediante SMOTE

La salida nos dice: "Original training set shape: (5000, 29). Balanced training set shape: (9500, 29)". El modelo inventó 4500 transacciones.

`smote = SMOTE(random_state=42)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida por el output)* Instancia el algoritmo Synthetic Minority Over-sampling Technique. `random_state` controla la aleatoriedad de las interpolaciones en los vectores de vecinos K-Nearest.

`X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida)* Aplica la alteración euclidiana. SMOTE navega por el hiperespacio buscando los puntos aislados de la clase "Fraude" y traza líneas matemáticas hacia los nodos vecinos de esa misma clase, inyectando puntos sintéticos sobre esas líneas hasta que las matrices de "Fraude" y "Normal" quedan en perfecta proporción (4750 vs 4750, 1:1).

**(ALERTA DEL GRANDMASTER):** El autor hizo esto de manera global sobre la matriz $X_{Train}$ **antes de la Validación Cruzada**. Esta táctica, aunque muy común en tutoriales básicos, está penalizada en los campeonatos de Kaggle porque causa un *Sobreajuste Espacial* durante la evaluación de K-Folds.

¡El sprint final! Analizar cómo los modelos convergen (o colapsan) es la prueba de fuego de todo el Feature Engineering y normalización matemática que hicimos antes. 

Basado en la estructura algorítmica estándar de Kaggle y los logs de salida que hemos interceptado, voy a deconstruir la lógica exacta (explícita e inferida) de las **Fases 11 a 14** (Entrenamiento, Evaluación, Validación Cruzada y Serialización). 

*(Nota de Grandmaster: Recordando el error fatal de Data Leakage en la variable `HighRiskAmount` que detectamos antes, verás matemáticamente aquí cómo ese error engaña a los algoritmos).*

---

### Celdas 11 y 12: Bucle de Modelado y Comparación de Rendimiento (Model Performance Comparison)

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador visual del pipeline.
`print("STEP 11 & 12: MODEL TRAINING AND COMPARISON")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Log de fase.

`models = {` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Inferida por el log)* Inicializa un diccionario en Python que alojará el arsenal de algoritmos de Inteligencia Artificial. *Estrategia: Un profesional no entrena un modelo a la vez, construye un bucle iterativo de fuerza bruta.*
`    'Logistic Regression': LogisticRegression(),` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna el modelo lineal paramétrico.
`    'Decision Tree': DecisionTreeClassifier(),` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna el árbol de cortes ortogonales.
`    'Random Forest': RandomForestClassifier(),` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna el algoritmo de Bagging (múltiples árboles en paralelo con submuestreo de características).
`    'XGBoost': XGBClassifier(),` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna el algoritmo de Boosting basado en gradiente extremo.
`    'K-Nearest Neighbors': KNeighborsClassifier()` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna el modelo espacial de distancias.
`}` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Cierra la matriz de modelos.

`results = []` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicializa una lista vacía para almacenar los gradientes de error y métricas de cada modelo.

`for name, model in models.items():` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inicia el bucle de entrenamiento, desempaquetando el nombre y el objeto matemático.

`    model.fit(X_train_resampled, y_train_resampled)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** ¡El núcleo del Machine Learning! Ejecuta el proceso de optimización interno. El modelo ajusta sus pesos internos o nodos basándose estrictamente en la matriz aumentada sintéticamente por SMOTE ($X_{train}$) para predecir la etiqueta ($Y$). 

`    y_pred = model.predict(X_test_scaled)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inferencia determinista. El modelo se enfrenta al tensor de Test (aislado previamente y escalado estocásticamente) y predice un vector absoluto de `0` o `1` (Normal o Fraude).

`    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Inferencia probabilística. Calcula la certeza matemática del modelo (de 0.0 a 1.0). El `[:, 1]` extrae exclusivamente la columna referida a la clase minoritaria (clase `1`: Fraude).

`    f1 = f1_score(y_test, y_pred)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula la Media Armónica entre la Precisión y el Recall: $2 \times \frac{Precision \times Recall}{Precision + Recall}$. *Estrategia: Es la única métrica global válida en clases desbalanceadas.*

`    roc_auc = roc_auc_score(y_test, y_pred_proba)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Mide la integral del Área Bajo la Curva ROC para evaluar la separabilidad de las distribuciones.

`    results.append({'Model': name, 'F1-Score': f1, 'ROC-AUC': roc_auc})` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Agrega las estadísticas al reporte.

*(El log escupe: Decision Tree, Random Forest, Gradient Boosting, XGBoost y AdaBoost sacaron **1.0000**. Fuga de datos confirmada. La impureza de los árboles cayó a 0 en la primera partición debido al Feature Engineering defectuoso que discutimos al inicio).*

---

### Celda 13: Evaluación del Mejor Modelo (Curvas Matemáticas)

`best_model = models['Decision Tree']` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Asigna en RAM el modelo que maximizó la función objetivo.

`fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Invoca la función para calcular el vector de Tasa de Falsos Positivos (`fpr`) y Tasa de Verdaderos Positivos (`tpr`) a través de infinitos umbrales de decisión (thresholds).

`axes[0, 1].plot(fpr, tpr, color='darkorange')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Traza vectorialmente la Curva ROC en el lienzo de Matplotlib.

`precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba_best)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Extrae los vectores matemáticos de Precision y Recall. *Estrategia: En fraudes bancarios, esta métrica importa mucho más que ROC, pues ignora el masivo volumen de "Verdaderos Negativos" (transacciones normales) que distorsionan la estadística.*

`avg_precision = average_precision_score(y_test, y_pred_proba_best)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Calcula numéricamente el AUC de la Curva Precision-Recall (Average Precision).

`if hasattr(best_model, 'feature_importances_'):` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Control defensivo de Python. Revisa si el modelo subyacente es un algoritmo basado en árboles (que posee el atributo `feature_importances_` internamente) antes de intentar graficarlo. Modelos como Regresión Logística no tienen esto.

`    feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': best_model.feature_importances_})` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Mapea la reducción total de Impureza de Gini aportada por cada variable y la guarda en un DataFrame. *Si ejecutamos esto, `TransactionAmount` tendría el 100% de la importancia.*

---

### Celda 14: Rigor Científico con Cross-Validation

`print("="*70)` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Separador.
`print("STEP 14: CROSS-VALIDATION")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Log de fase.

`cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='f1')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Aplica la Validación Cruzada de K-Pliegues. Toma el tensor de entrenamiento original, lo parte en 5 pedazos iguales. Entrena el modelo 5 veces distintas (usando 4 pedazos para entrenar y 1 ciego para validar rotativamente). Optimiza matemáticamente sobre la función objetivo `'f1'`.

`print(f"Mean CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Informa la Media (`mean()`) y la Desviación Estándar (`std()`) de las 5 iteraciones. *Estrategia: Un K-Fold con una desviación estándar baja (+/- 0.0004 como en el output) garantiza que el modelo es estocásticamente estable y no depende de "haber tenido suerte" con una división de datos (Train/Test) al azar.*

---

### Celda Final: Despliegue y Serialización (Production Ready)

`import joblib` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** *(Redundante)* Carga la herramienta de compresión de flujos de bytes.

`joblib.dump(best_model, 'saved_models/best_fraud_detection_model.pkl')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** ¡La cristalización del trabajo! Toma las matrices de pesos aprendidas en RAM y las "congela" en un archivo binario estático `.pkl` en el disco duro.

`joblib.dump(scaler, 'saved_models/scaler.pkl')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Guarda el normalizador de IQR (`RobustScaler`). *Estrategia Crítica: En producción, una API recibirá la transacción. Antes de pasarla por el modelo, **debes** cargar este escalador y hacer `scaler.transform(nueva_tx)`. Si se omite esto, el espacio vectorial colapsa.*

`joblib.dump(label_encoders, 'saved_models/label_encoders.pkl')` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Salva el diccionario de traductores (Categoría -> Número) para no corromper la matriz en producción.

`print("📁 SAVED FILES:")` - **FUNCIÓN DE LA LÍNEA DE CÓDIGO:** Confirma en consola el cierre exitoso del Pipeline.

---

### RESUMEN MAGISTRAL DE ESTRATEGIA
El código en sí es una **Plantilla Estándar de Oro (Gold Standard)** para competiciones tabulares en Kaggle. La forma en que codifica, escala (RobustScaler), balancea (SMOTE) e itera modelos es mecánicamente impecable. 

Sin embargo, como arquitectos de datos buscando la victoria, hemos descubierto que **el rigor de programación no sirve de nada si la heurística matemática del inicio está errada**. Definir la variable *Target* (Alto Riesgo) basándose en un cuantil del mismo volumen transaccional (que el modelo sí podía ver durante el entrenamiento) garantizó una fuga de datos destructiva. 

**Para ganar basándonos en este notebook:** Debemos replicar esta exacta estructura algorítmica, pero reconstruyendo la variable de riesgo Y utilizando lógicas independientes (por ejemplo, transacciones reportadas externamente) o purgando `TransactionAmount` de la matriz de conocimiento. 

<html><head></head><body><p>Analicé el notebook completo como si fuera una <strong>revisión profesional de pipeline de ML clásico para fraude</strong>, evaluando:</p><ul><li><p>estructura del workflow</p></li><li><p>consistencia estadística</p></li><li><p>posibles fugas de información (data leakage)</p></li><li><p>errores conceptuales en el target</p></li><li><p>errores de preprocesamiento</p></li><li><p>errores de validación</p></li><li><p>problemas de diseño de experimento</p></li></ul><p>No es obligatorio que haya errores, pero <strong>sí encontré varios puntos débiles importantes</strong>. Algunos son críticos.</p><hr><h2>✅ 1. ERROR CONCEPTUAL POSIBLE — Target mal definido</h2><p>En Step 8:</p><pre><code class="language-python">target_column = 'HighRiskAmount'
</code></pre><p>Esto es muy sospechoso.</p><p>Estás usando como target una columna que parece ser:</p><ul><li><p>derivada del monto</p></li><li><p>o heurística</p></li><li><p>o feature del mismo dataset</p></li></ul><p>Esto puede causar:</p><h3>❌ Data leakage indirecto</h3><p>Si <code inline="">HighRiskAmount</code> depende de <code inline="">Amount</code>, <code inline="">TransactionType</code>, etc., entonces el modelo aprende reglas triviales.</p><p>Ejemplo típico:</p><pre><code>HighRiskAmount = Amount &gt; 10000
</code></pre><p>Entonces el modelo solo aprende:</p><pre><code>if Amount &gt; 10000 → 1
</code></pre><p>Eso NO es fraude detection real.</p><p>✔ Profesionalmente:</p><blockquote><p>Un target no debe ser función directa de features.</p></blockquote><p>Esto es el error más grave posible.</p><hr><h2>⚠️ 2. Posible DATA LEAKAGE en Feature Engineering</h2><p>En Step 6:</p><pre><code class="language-python">df_fe = df_clean.copy()
</code></pre><p>Luego haces transformaciones antes del split.</p><p>Si cualquier feature se calcula usando todo el dataset antes del split → fuga.</p><p>Ejemplo peligroso:</p><ul><li><p>encoding global</p></li><li><p>scaling global</p></li><li><p>statistics globales</p></li><li><p>groupby global</p></li></ul><p>Luego en Step 9:</p><pre><code>train_test_split
</code></pre><p>✔ Correcto sería:</p><pre><code>split primero
fit solo en train
transform en test
</code></pre><p>No vi claramente que estés usando Pipeline, entonces hay riesgo.</p><hr><h2>⚠️ 3. Encoding antes del split (muy común)</h2><p>Step 7:</p><pre><code>df_encoded = ...
</code></pre><p>Luego Step 9:</p><pre><code>train_test_split
</code></pre><p>Esto es un error clásico.</p><p>Si haces LabelEncoder / OneHot antes del split:</p><p>→ el encoder ve datos de test<br>→ fuga de información</p><p>Profesionalmente se usa:</p><pre><code>Pipeline
ColumnTransformer
fit(train)
transform(test)
</code></pre><hr><h2>⚠️ 4. SMOTE aplicado después del scaling (posible problema)</h2><p>Step 10:</p><pre><code>X_train_scaled
SMOTE.fit_resample(X_train_scaled)
</code></pre><p>Esto no siempre es incorrecto, pero puede ser subóptimo.</p><p>Correct order suele ser:</p><pre><code>split
SMOTE
scale
</code></pre><p>Porque SMOTE en espacio escalado puede distorsionar distancias.</p><p>No es fatal, pero no es ideal.</p><hr><h2>⚠️ 5. No hay Pipeline → riesgo alto de inconsistencias</h2><p>No vi algo como:</p><pre><code>Pipeline([
    scaler,
    encoder,
    model
])
</code></pre><p>Estás manejando:</p><ul><li><p>scaler</p></li><li><p>encoders</p></li><li><p>model</p></li><li><p>smote</p></li></ul><p>por separado.</p><p>Esto genera errores en producción.</p><p>Profesionalmente siempre:</p><pre><code>sklearn.pipeline.Pipeline
imblearn.pipeline.Pipeline
</code></pre><hr><h2>⚠️ 6. Validación mal planteada si SMOTE está fuera del CV</h2><p>Step 14:</p><pre><code>cross_val_score(best_model, X_train_balanced, y_train_balanced)
</code></pre><p>Esto está mal conceptualmente.</p><p>Porque:</p><p>SMOTE se hizo antes del CV.</p><p>Entonces:</p><p>folds ven datos sintéticos derivados de otros folds.</p><p>✔ Correcto:</p><p>SMOTE dentro del pipeline<br>CV sobre pipeline</p><p>Ejemplo correcto:</p><pre><code>Pipeline(
  SMOTE,
  scaler,
  model
)
cross_val_score
</code></pre><p>Este error es importante.</p><hr><h2>⚠️ 7. Posible error en selección de modelo por F1 sin mirar ROC / PR</h2><p>Estás usando:</p><pre><code>sort_values('F1-Score')
</code></pre><p>En fraude:</p><ul><li><p>dataset desbalanceado</p></li><li><p>F1 puede engañar</p></li><li><p>ROC-AUC o PR-AUC más robusto</p></li></ul><p>No es error, pero es débil.</p><hr><h2>⚠️ 8. Posible problema: usar DecisionTree con SMOTE sin regularizar fuerte</h2><pre><code>DecisionTree(max_depth=5)
</code></pre><p>OK</p><p>pero si SMOTE genera ruido → árbol memoriza.</p><p>No crítico, pero hay riesgo.</p><hr><h2>⚠️ 9. No vi feature importance real ni análisis de correlación profundo</h2><p>Para fraude profesional se hace:</p><ul><li><p>SHAP</p></li><li><p>permutation importance</p></li><li><p>correlation heatmap</p></li><li><p>leakage detection</p></li></ul><p>Tu pipeline es correcto nivel Kaggle básico, no nivel production.</p><hr><h2>⚠️ 10. Función predict puede romper si encoding cambia</h2><p>En Step 16:</p><pre><code>predict_fraud(transaction_data, model, scaler, encoders)
</code></pre><p>Si no guardas exactamente:</p><ul><li><p>columnas</p></li><li><p>orden</p></li><li><p>dtype</p></li><li><p>encoder mapping</p></li></ul><p>→ error en producción.</p><p>Esto pasa mucho.</p><hr><h1>✅ VEREDICTO PROFESIONAL</h1><p>Nivel del notebook:</p>
Nivel | Evaluación
-- | --
estructura | ✅ buena
legibilidad | ✅ buena
pipeline ML | ⚠️ intermedio
rigor estadístico | ⚠️ medio
riesgo de leakage | ❌ alto
target correcto | ❌ dudoso
validación correcta | ⚠️ parcial
producción real | ❌ no listo