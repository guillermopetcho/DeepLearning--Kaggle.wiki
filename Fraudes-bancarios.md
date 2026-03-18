Este proyecto de análisis de transacciones bancarias se enfoca en la **detección de anomalías y patrones de fraude** utilizando técnicas de Ingeniería de Datos (Feature Engineering) y Ciencia de Datos.

A continuación, la explicación detallada del flujo y el código celda por celda:

### Fase 1: Importación y Configuración del Entorno
**Celda 1: Importación de Librerías**
* **Librerías Base:** `os`, `pandas` (manejo de datos), `datetime` (tiempo), `requests`, `numpy` (cálculos numéricos).
* **Visualización:** `seaborn` y `matplotlib` para gráficos estáticos; `plotly.express` para gráficos interactivos. * **Machine Learning (Scikit-Learn):**
    * `ColumnTransformer`: Para aplicar diferentes preprocesamientos a distintas columnas.
    * `RobustScaler`: Escala datos siendo resistente a *outliers* (valores atípicos), ideal en fraude.
    * `IsolationForest`: Algoritmo de detección de anomalías (identifica puntos aislados).
* **Deep Learning (TensorFlow/Keras):** Importa la arquitectura para crear Redes Neuronales (Autoencoders probablemente) con capas `Input`, `Dense` y `Dropout`, además de `EarlyStopping` para evitar el sobreentrenamiento (*overfitting*). 
---

### Fase 2: Carga y Exploración de Datos (EDA)
El flujo aquí busca entender la estructura de la base de datos de 50,000 transacciones.

**Celdas 2 a 12: Carga y Diagnóstico**
* `pd.read_csv(...)`: Carga el dataset.
* `estafas.info()` y `estafas.shape`: Determinan que hay 15 columnas originales (IDs, montos, fechas, balances, ocupación, intentos de login, etc.).
* `estafas.isnull().sum()`: Confirma que el dataset está limpio (0 valores nulos).
* `estafas[['Fecha', 'Horario']] = ...str.split(...)`: **Primera transformación crítica.** Separa la columna `TransactionDate` (que era un texto con fecha y hora) en dos columnas distintas para analizarlas por separado.
* `estafas.drop(columns=['TransactionDate'])`: Elimina la columna original para evitar redundancia.

---

### Fase 3: Procesamiento de Tiempo (Ingeniería de Características)
Para que un modelo de IA entienda el tiempo, no podemos pasarle "16:29", debemos convertirlo a números.

**Celdas 13 a 17: Conversión a Formato Numérico y Categórico**
* `pd.to_datetime(estafas['Fecha'])`: Convierte el texto de fecha en un objeto de tiempo real de Python.
* **Cálculo de Hora Decimal (`Hora`):**
    ```python
    estafas['Hora'] = temp_time.hour + (temp_time.minute / 60)
    ```
    Transforma "16:30" en `16.5`. Esto es fundamental para que el modelo entienda que las 16:59 están "cerca" de las 17:01 matemáticamente.
* **Creación de Turnos:**
    `pd.cut(...)`: Agrupa las horas en categorías: 'Madrugada', 'Mañana', 'Tarde', 'Noche'. Esto ayuda a segmentar el riesgo operativo según el momento del día.

---

### Fase 4: Análisis Demográfico y Geográfico
**Celdas 18 a 20: Ubicaciones y Visualización**
* `value_counts()`: Identifica que ciudades como **Fort Worth, Charlotte y Oklahoma City** tienen el mayor volumen de reportes.
* `groupby('Location')['Hora'].mean()`: Revela patrones horarios por ciudad (ej: en Indianapolis las estafas ocurren más temprano, promedio 5:86 AM).
* **Gráfico de Barras (`kind='barh'`):** Visualiza las 10 ciudades con más casos para identificar focos rojos geográficos.

---

### Fase 5: Feature Engineering Avanzado (Detección de Patrones)
Aquí es donde el flujo pasa de "describir" a "preparar" la inteligencia para detectar fraude.

**Celda 21: Riesgo Operativo**
* Calcula el promedio de intentos de login por canal (`Branch`, `ATM`, `Online`).
* `estafas['Alerta_Login'] = estafas['LoginAttempts'] > 3`: Crea una regla de negocio donde más de 3 intentos fallidos marcan la transacción como sospechosa.

**Celda 23: Detección de Bots (Fuerza Bruta)**
* **Fórmula de Velocidad de Riesgo:** $\frac{\text{Intentos de Login}}{\text{Duración de la Transacción}}$
* **Lógica:** Un humano tarda tiempo en escribir; un bot de fuerza bruta hace muchos intentos en pocos segundos.
* `Flag_Bot_BruteForce`: Marca transacciones donde la velocidad supera 0.5 intentos/segundo. Aunque en este dataset específico da 0%, la métrica está lista para detectar ataques automatizados.

### Resumen del Flujo General:
1.  **Ingesta:** Lectura de datos crudos.
2.  **Limpieza:** Separación de fechas y eliminación de columnas obsoletas.
3.  **Cuantificación:** Transformación de horas a valores decimales para la IA.
4.  **Categorización:** Creación de turnos (mañana/noche) y alertas (fallos de login).
5.  **Heurística:** Creación de variables de velocidad para separar humanos de bots.

Continuamos con el análisis técnico profundo de tu notebook, pasando de la ingeniería de variables básicas a la **segmentación avanzada** y el **modelado de Machine Learning** para la detección de anomalías.

---

### Fase 6: Vulnerabilidad Demográfica
En esta etapa, el flujo busca identificar qué perfiles (edad y ocupación) son los objetivos más frecuentes o lucrativos para el fraude.

**Celda 24: Mapa de Calor de Riesgo**
* **`pd.cut(estafas['CustomerAge'], bins=[0, 18, 30, 50, 70, 100])`**: Crea rangos etarios (Niños/Jóvenes, Adultos Jóvenes, Adultos, etc.). Esto es vital porque el comportamiento de gasto de un estudiante de 20 años es distinto al de un jubilado.
* **`pivot_table(...)`**: Cruza las ocupaciones con los rangos de edad, calculando el promedio de `TransactionAmount`.
* **`sns.heatmap(...)`**: Visualiza la "intensidad" del monto transaccionado. 
    * *Lógica de detección:* Si un grupo que normalmente tiene ingresos bajos (ej. estudiantes) presenta un "punto caliente" de montos altos, el modelo de IA marcará esto como una anomalía demográfica.

---

### Fase 7: Patrón de Fuga (Vaciado de Cuenta)
Aquí el flujo se centra en el **comportamiento del saldo**, una de las señales más fuertes de fraude en tiempo real.

**Celda 25: Ratio de Vaciado**
```python
estafas['Ratio_Vaciado'] = estafas['TransactionAmount'] / (estafas['AccountBalance'] + epsilon)
```
* **Línea por línea:** Se divide el monto de la transacción por el saldo actual de la cuenta. Se suma un `epsilon` (valor mínimo como $10^{-5}$) para evitar el error matemático de división por cero si el saldo es 0.
* *Significado:* Un ratio de **0.95** significa que la transacción está intentando retirar el **95% del dinero total**. En ciberseguridad bancaria, esto se conoce como *"Cash-out"* y suele ocurrir segundos después de que un atacante toma control de una cuenta.

**Celda 26: Visualización de Outliers**
* Utilizas un histograma (`sns.histplot`) para ver la distribución. La mayoría de los usuarios normales transaccionan pequeñas fracciones de su saldo (ratio < 0.1). Las barras que aparezcan cerca del 1.0 son tus **anomalías críticas**. 
---

### Fase 8: Consistencia Digital (Huella Digital)
El flujo analiza aquí si una cuenta está siendo operada desde múltiples frentes, lo cual indica robo de credenciales.

**Celda 27: Análisis de Multidispositivo**
```python
huella_digital = estafas.groupby('AccountID').agg({
    'IP Address': 'nunique',
    'DeviceID': 'nunique',
    'Location': 'nunique'
})
```
* **`nunique`**: Cuenta cuántos valores **únicos** hay por cada cuenta. 
* *Lógica de Riesgo:* Si un `AccountID` registra 5 direcciones IP y 3 ciudades diferentes en el dataset, el sistema detecta un **"Viaje Imposible"**. Es una técnica de *Data Engineering* para crear perfiles de usuario estables vs. perfiles comprometidos.

---

### Fase 9: Preparación para Machine Learning (Preprocesamiento)
Antes de entrenar la IA, los datos deben "limpiarse" para que el algoritmo los entienda.

**Celda 28: Selección de Variables**
* **`drop(...)`**: Eliminas columnas como `TransactionID`, `IP Address`, `DeviceID` y `Fecha`. 
* *¿Por qué?* Estos son identificadores únicos o textos que el modelo no puede procesar matemáticamente. Mantenerlos causaría un "ruido" que impediría al modelo generalizar.

**Celda 30: El Transformador de Columnas (`ColumnTransformer`)**
Esta es la celda más compleja y profesional del notebook:
1.  **`RobustScaler()`**: Se aplica a variables numéricas (`TransactionAmount`, `Hora`, `Ratio_Vaciado`). A diferencia del StandardScalar, este es resistente a los *outliers*, lo cual es perfecto para fraude porque no permite que los valores extremos de las estafas "arruinen" la escala del resto de los datos. 2.  **`OneHotEncoder()`**: Transforma categorías (como `Channel` o `TransactionType`) en columnas de ceros y unos. Si el canal es "Online", crea una columna que es 1 para Online y 0 para los demás.

---

### Fase 10: Modelado con Isolation Forest
El flujo llega a su punto culminante: la **detección automática**.

**Celda 31: Entrenamiento del Modelo**
```python
model = IsolationForest(contamination=0.05, random_state=42)
estafas['Anomaly_IF'] = model.fit_predict(X_processed)
```
* **`IsolationForest`**: Este algoritmo no busca "qué es un fraude", sino que busca "qué puntos están aislados". Funciona creando particiones de datos; las anomalías se separan (aíslan) mucho más rápido que los datos normales.
* **`contamination=0.05`**: Le dices a la IA: "Espero que aproximadamente el 5% de mis datos sean transacciones extrañas".
* **`fit_predict`**: El modelo aprende la estructura de tus datos y asigna `-1` a las anomalías y `1` a las transacciones normales.

---

**Resumen del Flujo hasta ahora:**
Has pasado de datos crudos a crear indicadores de "Ratio de Vaciado" y "Velocidad de Bots", has normalizado los datos para que no haya sesgos y has entrenado una IA que ahora es capaz de etiquetar cada transacción como sospechosa o segura de forma autónoma.

Continuamos con el análisis técnico. Tras haber detectado anomalías mediante el algoritmo de **Isolation Forest**, el flujo del proyecto asciende a un nivel de sofisticación mayor: el uso de **Deep Learning** para modelar comportamientos complejos y detectar fraudes sutiles que las reglas heurísticas no logran captar.

Aquí tienes la explicación detallada de las fases de **Redes Neuronales y Evaluación Final**:

---

### Fase 11: Implementación de Deep Learning (Autoencoders)
El flujo utiliza una arquitectura de **Autoencoder**. A diferencia de una red neuronal tradicional que clasifica (fraude vs. no fraude), el Autoencoder intenta "reconstruir" la entrada. Si una transacción es normal, la red la reconstruirá bien; si es un fraude (anomalía), la red fallará en reconstruirla, generando un **Error de Reconstrucción** alto.

**Celda de Arquitectura del Modelo (Keras/TensorFlow)**
```python
input_dim = X_train.shape[1]
input_layer = Input(shape=(input_dim,))

# Encoder (Compresión)
encoder = Dense(32, activation="relu")(input_layer)
encoder = Dropout(0.2)(encoder)
encoder = Dense(16, activation="relu")(encoder)

# Decoder (Reconstrucción)
decoder = Dense(16, activation="relu")(encoder)
decoder = Dense(32, activation="relu")(decoder)
decoder = Dense(input_dim, activation="linear")(decoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)
```
* **`Input(shape=(input_dim,))`**: Define la entrada basándose en el número de variables (features) que procesamos tras el `ColumnTransformer`. * **`Dense(32 ... 16)`**: Son capas densas que reducen la dimensionalidad. Esto obliga a la red a aprender solo los patrones más importantes (la "esencia" de una transacción normal).
* **`Dropout(0.2)`**: Técnica de regularización que "apaga" el 20% de las neuronas al azar. Esto evita que la red se memorice los datos (*overfitting*) y la obliga a generalizar.
* **`activation="relu"`**: Función de activación que permite aprender relaciones no lineales entre las variables (como que el riesgo no sube linealmente con el monto, sino que explota a partir de cierto umbral).

---

### Fase 12: Entrenamiento y Prevención de Sobreajuste
**Celda de Compilación y Entrenamiento**
```python
autoencoder.compile(optimizer='adam', loss='mse')
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = autoencoder.fit(X_train_normal, X_train_normal, 
                          epochs=100, batch_size=64, 
                          validation_data=(X_test, X_test),
                          callbacks=[early_stopping])
```
* **`loss='mse'` (Mean Squared Error)**: La red intenta minimizar la diferencia al cuadrado entre la transacción original y su reconstrucción.
* **`EarlyStopping`**: Es un "freno de mano" automático. Si el error en los datos de validación deja de bajar durante 5 épocas, el entrenamiento se detiene. Esto garantiza que el modelo no pierda su capacidad de detectar datos nuevos.
* **`X_train_normal, X_train_normal`**: Nota que la entrada y la salida son las mismas. El objetivo es que la red aprenda a decir: "He visto miles de transacciones normales, así es como se ven".

---

### Fase 13: Detección de Anomalías por Umbral
Una vez entrenada, el flujo calcula qué tan mal reconstruye cada transacción.

**Celda de Cálculo de Error**
```python
predictions = autoencoder.predict(X_test)
mse = np.mean(np.power(X_test - predictions, 2), axis=1)
threshold = np.percentile(mse, 95)  # Definimos el 5% con más error como fraude
```
* **`np.power(..., 2)`**: Calcula el error de reconstrucción. Las transacciones que la red "no reconoce" (fraudes potenciales) tendrán un MSE muy alto.
* **`threshold`**: Estableces un punto de corte. Cualquier transacción por encima del percentil 95 se etiqueta como **Anomalía de Deep Learning**.

---

### Fase 14: Evaluación y Conclusiones de Negocio
El flujo termina comparando los resultados de los modelos y extrayendo "inteligencia de fraude".

**Celda de Informe Final (Patrón de Mulas)**
En esta parte del notebook, extraes una conclusión crítica:
> *"Patrón de mulas bancarias operado a través de identidades de estudiantes menores de 35 años... Si una transacción supera el 90% del saldo de la cuenta siendo el cliente un estudiante, debemos aplicar un bloqueo preventivo."*

* **Lógica:** El modelo detectó que el ratio de vaciado de cuenta en jóvenes es la señal más pura de fraude de "mulas" (cuentas usadas para mover dinero robado rápidamente).
* **Resultado:** Has convertido un modelo de código complejo en una **Regla de Negocio** accionable para el banco: **Monto > 90% Saldo + Estudiante = Bloqueo Inmediato**.

---

### Resumen del Flujo Final:
1.  **Reducción de Dimensión:** El Autoencoder comprime los datos para entender qué es "normal".
2.  **Detección:** El error de reconstrucción delata lo "anormal".
3.  **Refinamiento:** Se cruzan los resultados con la ingeniería de variables inicial (como la edad y ocupación).
4.  **Acción:** Se genera la regla biométrica o de bloqueo preventivo.


Para dominar el desarrollo de sistemas de detección de fraudes, no basta con saber programar; hay que entender la **física de los datos**. Como experto en IA y Data Engineering, te desgloso el proyecto analizando la arquitectura lógica, la necesidad matemática de cada bloque y cómo cada transformación altera el "espacio de características" (Feature Space) para que los modelos puedan "ver" el delito.

---

### Bloque 1: Configuración del Ecosistema de Datos
**La Necesidad:** Un entorno de IA requiere tres pilares: manipulación masiva (`Pandas/NumPy`), visualización científica (`Seaborn/Plotly`) y motores de inferencia (`Scikit-Learn/TensorFlow`).
* **Comentario de Experto:** Nota la inclusión de `RobustScaler`. En fraude, los valores extremos (outliers) no son errores, son el objetivo. Un escalador estándar (StandardScaler) se vería sesgado por los montos masivos de un fraude, mientras que el `Robust` usa la mediana y los cuartiles, manteniendo la integridad de la distribución.
* **Cambio en la Implementación:** Pasamos de un entorno de Python puro a un entorno de cálculo tensorial y matricial optimizado.

---

### Bloque 2: Ingesta y Descomposición Temporal
**La Necesidad:** Los modelos de Machine Learning son "ciegos" al tiempo si se entrega como texto (String).
* **El Cambio:** Separar `TransactionDate` en `Fecha` y `Horario`. 
* **Comentario de Experto:** Un error de novato es dejar la fecha como un ID único. Al descomponerla, permitimos que el modelo busque estacionalidad (ej. ¿hay más fraudes los viernes?). La conversión a **Hora Decimal** (ej. 14:30 $\rightarrow$ 14.5) es brillante porque transforma un concepto cíclico en una magnitud lineal continua que la red neuronal puede procesar mediante funciones de activación.


---

### Bloque 3: Feature Engineering (Ingeniería de Características)
Este es el bloque más importante desde el punto de vista del **Data Engineering**.

1.  **Ratio de Vaciado (`TransactionAmount / AccountBalance`):**
    * **Necesidad:** Un gasto de \$10,000 es normal para un millonario, pero sospechoso para alguien con \$10,500 en la cuenta.
    * **Comentario de Experto:** Aquí aplicas una **Invarianza de Escala**. El modelo ya no mira "dólares", mira "porcentaje de daño". Un ratio cercano a 1.0 es una señal de "fuga de capital" (Cash-out).
2.  **Velocidad de Login (`LoginAttempts / Duration`):**
    * **Necesidad:** Detectar ataques de fuerza bruta o bots.
    * **Comentario de Experto:** Los humanos tenemos una latencia biológica. Al crear esta variable, estás inyectando **conocimiento de ciberseguridad** directamente en la matriz de datos.


---

### Bloque 4: Preprocesamiento con `ColumnTransformer`
**La Necesidad:** Los algoritmos matemáticos no pueden sumar "Nueva York" + \$500. Todo debe ser número.
* **El Cambio:** * `OneHotEncoder` para categorías (Ciudad, Canal, Ocupación).
    * `RobustScaler` para montos y edades.
* **Comentario de Experto:** El uso de un `Pipeline` o `ColumnTransformer` evita el **Data Leakage** (fuga de datos). Si escalaras todo el dataset junto antes de dividirlo, la información del test "contaminaría" al entrenamiento. Este bloque asegura que el modelo sea evaluado con datos que "nunca ha visto".

---

### Bloque 5: Detección No Supervisada (Isolation Forest)
**La Necesidad:** En fraude, a menudo no tienes etiquetas de "esto fue estafa" (porque el fraude evoluciona). Necesitas que la IA aprenda qué es "lo normal".
* **Comentario de Experto:** Isolation Forest funciona bajo el principio de que las anomalías son "pocas y diferentes". Es más fácil aislar un punto extraño con pocos cortes en un árbol de decisión que un punto normal que está rodeado de otros. 
* **Implementación:** El parámetro `contamination=0.05` es tu "sensibilidad política"; determina cuántas transacciones estás dispuesto a marcar como sospechosas para revisión manual.


---

### Bloque 6: Deep Learning (Autoencoders en Keras)
**La Necesidad:** El Isolation Forest mira relaciones lineales simples. El **Autoencoder** (Red Neuronal Profunda) mira patrones ocultos en dimensiones superiores.
* **El Cambio (Arquitectura):** Entrada (32) $\rightarrow$ Compresión (16) $\rightarrow$ Descompresión (32).
* **Comentario de Experto:** Esto es una "Prueba de Esfuerzo". Obligamos a la red a pasar toda la información por un cuello de botella (Bottleneck). 
    * Una transacción normal fluye bien porque la red conoce el patrón. 
    * Un fraude, al ser "nuevo" para la red, genera un **Error de Reconstrucción** alto. Ese error es tu métrica de detección. Es como si la red intentara dibujar una cara humana (normal) y de repente le pides que dibuje un alien (fraude); el dibujo saldrá mal.


---

### Bloque 7: Síntesis y Reglas de Negocio
**La Necesidad:** El código debe traducirse en dinero ahorrado para el banco.
* **Comentario de Experto:** La celda final donde identificas el "Patrón de Mulas" en estudiantes es donde la IA se vuelve **Inteligencia Accionable**. Has pasado de bits y tensores a una directiva de seguridad: *"Si es joven y vacía la cuenta, pide biometría"*. Esto reduce el costo operativo eliminando falsos positivos en otros segmentos.

---

**Nota para tu aprendizaje:**
Para profundizar, te recomiendo investigar sobre **SMOTE** (para balancear clases si tuvieras etiquetas de fraude) y **SHAP values** (para explicar *por qué* la IA decidió que una transacción era fraude). 
