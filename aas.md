Este bloque implementa un modelo de **detección de anomalías** usando *Isolation Forest*. Te lo explico paso a paso, con el “por qué” de cada línea y lo que está pasando internamente.

---

## 🔹 1. Mensaje inicial

```python
print("\nEntrenando Isolation Forest solo con datos de Train...")
```

Simplemente informa que el modelo se va a entrenar **solo con el conjunto de entrenamiento (Train)**.
Esto es una buena práctica en machine learning: **nunca se entrena con Test**, para evitar fuga de información (*data leakage*).

---

## 🔹 2. Creación del modelo

```python
iso_forest = IsolationForest(
    n_estimators=200, 
    contamination=0.05, 
    random_state=42, 
    n_jobs=-1
)
```

Aquí defines el modelo con sus hiperparámetros:

### 📌 ¿Qué es Isolation Forest?

Es un algoritmo de detección de anomalías basado en árboles.
La idea clave:

> Las anomalías son más fáciles de aislar que los datos normales.

Funciona creando árboles aleatorios que separan datos.

* Los puntos normales necesitan muchas divisiones.
* Los outliers se aíslan rápidamente.

---

### 📌 Parámetros:

* **`n_estimators=200`**
  Número de árboles en el bosque.
  Más árboles → mayor estabilidad, pero más costo computacional.

* **`contamination=0.05`**
  Indica que aproximadamente el **5% de los datos son anomalías**.
  Esto define el umbral de decisión.

* **`random_state=42`**
  Hace el resultado reproducible (misma “aleatoriedad” siempre).

* **`n_jobs=-1`**
  Usa todos los núcleos del CPU → entrenamiento más rápido.

---

## 🔹 3. Entrenamiento del modelo

```python
iso_forest.fit(X_train_procesada)
```

Aquí el modelo:

* Aprende la “estructura normal” de los datos.
* Construye múltiples árboles aleatorios.
* No necesita etiquetas (es **no supervisado**).

⚠️ Importante:

* Solo usa `X_train_procesada`
* No ve `Test` en esta etapa

---

## 🔹 4. Copia de los DataFrames

```python
df_train = df_train.copy()
df_test = df_test.copy()
```

Esto evita el famoso warning de Pandas:

> `SettingWithCopyWarning`

Básicamente asegura que estás trabajando sobre una copia independiente y no una vista.

---

## 🔹 5. Predicciones (clasificación)

```python
df_train['IF_Prediccion'] = iso_forest.predict(X_train_procesada)
df_test['IF_Prediccion'] = iso_forest.predict(X_test_procesada)
```

### 📌 ¿Qué devuelve `predict()`?

* `1` → dato normal
* `-1` → anomalía

El modelo decide esto en base a qué tan “fácil” fue aislar cada punto en los árboles.

---

## 🔹 6. Score de anomalía (más importante que la predicción)

```python
df_train['IF_Score_Anomalia'] = iso_forest.decision_function(X_train_procesada)
df_test['IF_Score_Anomalia'] = iso_forest.decision_function(X_test_procesada)
```

### 📌 ¿Qué es `decision_function()`?

Devuelve un valor continuo:

* Valores **altos (positivos)** → normales
* Valores **bajos (negativos)** → anomalías

💡 Es más informativo que `predict()` porque:

* Permite ranking de anomalías
* Puedes ajustar el umbral manualmente

---

## 🔹 7. Conteo de anomalías

```python
print(f"Anomalías detectadas en Train: {(df_train['IF_Prediccion'] == -1).sum()}")
print(f"Anomalías detectadas en Test: {(df_test['IF_Prediccion'] == -1).sum()}")
```

Cuenta cuántos datos fueron clasificados como anomalías (`-1`).

Esto sirve para:

* Validar si el porcentaje coincide con `contamination`
* Comparar comportamiento entre Train y Test

---

# 🧠 Resumen conceptual (clave para entrevistas)

Este bloque hace lo siguiente:

1. Define un modelo de detección de anomalías (*Isolation Forest*)
2. Lo entrena solo con datos de entrenamiento
3. Clasifica datos en normales o anómalos
4. Calcula un score continuo de anomalía
5. Cuenta cuántos outliers detectó

---

# ⚠️ Detalles importantes (nivel avanzado)

* Isolation Forest **no necesita escalado obligatorio**, pero ayuda si las variables están en distintas escalas.
* `contamination` influye directamente en cuántos outliers detecta.
* El modelo asume que:

  * Los outliers son pocos
  * Son diferentes estructuralmente

---

# 🔥 Insight clave

Aunque uses `predict()`, en la práctica profesional se trabaja más con:

👉 `decision_function()` + umbral personalizado

Porque te da control total sobre qué consideras anomalía.




<html><head></head><body><p>Este bloque implementa un <strong>modelo de detección de anomalías con Deep Learning (Autoencoder)</strong> y luego define un <strong>criterio estadístico para detectar outliers</strong>. Te lo explico en profundidad, desde arquitectura hasta lógica matemática.</p><hr><h1>🔹 1. Idea general del Autoencoder</h1><p>Un <strong>autoencoder</strong> es una red neuronal que aprende a:</p><blockquote><p><strong>comprimir y reconstruir los datos normales</strong></p></blockquote><ul><li><p>Si un dato es <strong>normal</strong> → lo reconstruye bien → error bajo</p></li><li><p>Si es <strong>anómalo</strong> → lo reconstruye mal → error alto</p></li></ul><p>👉 La detección de anomalías se basa en el <strong>error de reconstrucción (MSE)</strong></p><hr><h1>🔹 2. Definición de la arquitectura</h1><pre><code class="language-python">input_dim = X_train_procesada.shape[1]
</code></pre><ul><li><p>Número de variables (features)</p></li><li><p>Define el tamaño de entrada y salida</p></li></ul><hr><h2>🔸 Encoder (compresión)</h2><pre><code class="language-python">entrada = Input(shape=(input_dim,))
encoded = Dense(16, activation='relu')(entrada)
encoded = Dropout(0.2)(encoded)
encoded = Dense(8, activation='relu')(encoded)
espacio_latente = Dense(4, activation='relu')(encoded)
</code></pre><p>Aquí ocurre la <strong>compresión progresiva</strong>:</p><pre><code>input_dim → 16 → 8 → 4
</code></pre><h3>📌 Capas:</h3><ul><li><p><strong>Dense(16, relu)</strong> → aprende patrones iniciales</p></li><li><p><strong>Dropout(0.2)</strong> → apaga 20% de neuronas (evita overfitting)</p></li><li><p><strong>Dense(8)</strong> → más compresión</p></li><li><p><strong>Dense(4)</strong> → espacio latente</p></li></ul><hr><h3>🧠 Espacio latente</h3><pre><code class="language-python">espacio_latente = Dense(4, activation='relu')(encoded)
</code></pre><p>Es el <strong>“cuello de botella”</strong>:</p><ul><li><p>Representa los datos en forma comprimida</p></li><li><p>Obliga al modelo a aprender lo esencial</p></li><li><p>Es clave para detectar anomalías</p></li></ul><hr><h2>🔸 Decoder (reconstrucción)</h2><pre><code class="language-python">decoded = Dense(8, activation='relu')(espacio_latente)
decoded = Dense(16, activation='relu')(decoded)
salida = Dense(input_dim, activation='linear')(decoded)
</code></pre><p>Reconstruye los datos:</p><pre><code>4 → 8 → 16 → input_dim
</code></pre><h3>📌 Última capa:</h3><pre><code class="language-python">activation='linear'
</code></pre><p>Porque es un problema de <strong>regresión</strong> (reconstrucción de valores reales)</p><hr><h1>🔹 3. Construcción del modelo</h1><pre><code class="language-python">autoencoder = Model(inputs=entrada, outputs=salida)
autoencoder.compile(optimizer='adam', loss='mse')
</code></pre><h3>📌 Componentes:</h3><ul><li><p><strong>Optimizer: <code>adam</code></strong></p><ul><li><p>Ajusta los pesos automáticamente</p></li><li><p>Muy eficiente para deep learning</p></li></ul></li><li><p><strong>Loss: <code>mse</code> (Mean Squared Error)</strong></p><ul><li><p>Mide qué tan bien reconstruye:</p></li></ul></li></ul><p>[<br>MSE = \frac{1}{n} \sum (x - \hat{x})^2<br>]</p><hr><h1>🔹 4. Early Stopping (clave en producción)</h1><pre><code class="language-python">early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
</code></pre><h3>📌 Qué hace:</h3><ul><li><p>Monitorea el error en validación</p></li><li><p>Si no mejora en 3 épocas → detiene entrenamiento</p></li><li><p>Restaura los mejores pesos</p></li></ul><p>👉 Evita <strong>overfitting</strong></p><hr><h1>🔹 5. Entrenamiento</h1><pre><code class="language-python">historial = autoencoder.fit(
    X_train_procesada, X_train_procesada,
</code></pre><h3>📌 Detalle CRÍTICO:</h3><ul><li><p>Input = Output<br>👉 Porque el modelo aprende a <strong>reconstruir</strong></p></li></ul><hr><h3>Parámetros:</h3><ul><li><p><strong>epochs=20</strong> → máximo de iteraciones</p></li><li><p><strong>batch_size=256</strong> → tamaño de lote</p></li><li><p><strong>validation_split=0.1</strong> → 10% para validación</p></li><li><p><strong>callbacks=[early_stop]</strong> → control automático</p></li></ul><hr><p>⚠️ IMPORTANTE:</p><blockquote><p>Solo se entrena con <code>Train</code></p></blockquote><p>Esto es fundamental en detección de anomalías:</p><ul><li><p>Se aprende qué es “normal”</p></li><li><p>No se “contamina” con datos de test</p></li></ul><hr><h1>🔹 6. Cálculo del error de reconstrucción</h1><pre><code class="language-python">mse_train = np.mean(np.power(X_train_procesada - autoencoder.predict(X_train_procesada), 2), axis=1)
</code></pre><p>Esto calcula el error por fila:</p><h3>📌 Paso a paso:</h3><ol><li><p>Predicción:</p></li></ol><pre><code class="language-python">autoencoder.predict(X)
</code></pre><ol start="2"><li><p>Diferencia:</p></li></ol><pre><code>real - reconstruido
</code></pre><ol start="3"><li><p>Cuadrado:</p></li></ol><pre><code>(error)^2
</code></pre><ol start="4"><li><p>Promedio por fila:</p></li></ol><pre><code>axis=1
</code></pre><hr><h2>📊 Resultado:</h2><ul><li><p>Un valor MSE por cada observación</p></li></ul><hr><h1>🔹 7. Guardado en DataFrame</h1><pre><code class="language-python">df_train['Autoencoder_MSE'] = mse_train
df_test['Autoencoder_MSE'] = mse_test
</code></pre><p>Ahora cada fila tiene su “nivel de anomalía”</p><hr><h1>🔹 8. Definición del umbral (CRÍTICO)</h1><pre><code class="language-python">umbral_mse = np.percentile(mse_train, 95)
</code></pre><h3>📌 Qué significa:</h3><ul><li><p>Toma el percentil 95 del error en TRAIN</p></li><li><p>Define que:</p><ul><li><p>El 5% con mayor error = anomalías</p></li></ul></li></ul><hr><h3>⚠️ MUY IMPORTANTE (ÉTICA DE DATOS)</h3><pre><code class="language-python"># SOLO usando Train
</code></pre><p>Esto evita:</p><blockquote><p>❌ usar información futura (Test)<br>❌ data leakage<br>❌ sobreoptimismo en resultados</p></blockquote><hr><h1>🔹 9. Clasificación final</h1><pre><code class="language-python">df_train['AE_Prediccion'] = df_train['Autoencoder_MSE'] &gt; umbral_mse
df_test['AE_Prediccion'] = df_test['Autoencoder_MSE'] &gt; umbral_mse
</code></pre><h3>📌 Resultado:</h3><ul><li><p><code>True</code> → anomalía</p></li><li><p><code>False</code> → normal</p></li></ul><hr><h1>🧠 Resumen conceptual fuerte</h1><p>Este pipeline hace:</p><ol><li><p>Aprende representación comprimida de datos normales</p></li><li><p>Reconstruye los datos</p></li><li><p>Calcula error de reconstrucción</p></li><li><p>Define umbral estadístico (percentil 95)</p></li><li><p>Detecta anomalías como:</p><blockquote><p>“datos difíciles de reconstruir”</p></blockquote></li></ol><hr><h1>🔥 Comparación con Isolation Forest</h1>
Método | Idea
-- | --
Isolation Forest | Aísla outliers
Autoencoder | No puede reconstruir outliers

<p>👉 Son complementarios (muy buena práctica usar ambos, como hiciste)</p><hr><h1>⚠️ Detalles avanzados (nivel pro)</h1><ul><li><p>Si los datos no están escalados → el MSE se distorsiona</p></li><li><p>El tamaño del espacio latente (4) es crítico:</p><ul><li><p>Muy grande → no detecta anomalías</p></li><li><p>Muy chico → pierde información</p></li></ul></li><li><p>Dropout ayuda a generalizar</p></li><li><p>El umbral puede mejorarse con:</p><ul><li><p>Z-score</p></li><li><p>IQR</p></li><li><p>ROC (si hay labels)</p></li></ul></li></ul><hr><h1>🚀 Insight clave (esto es nivel entrevista top)</h1><blockquote><p>El Autoencoder no detecta anomalías directamente<br><strong>Detecta qué tan mal puede reconstruir un dato</strong></p></blockquote><p>Y eso se traduce en:</p><p>👉 <strong>error alto = comportamiento raro</strong></p><hr><p>Si quieres, puedo llevar esto un nivel más arriba y explicarte:</p><ul><li><p>Cómo combinar Autoencoder + Isolation Forest en un <strong>ensemble profesional</strong></p></li><li><p>Cómo elegir el mejor umbral automáticamente</p></li><li><p>O cómo visualizar anomalías en 2D (PCA / t-SNE)</p></li></ul></body></html>



<html><head></head><body><p>Este bloque es uno de los más importantes de todo tu pipeline, porque transforma dos modelos no supervisados en un <strong>sistema supervisado listo para producción</strong>. Aquí estás creando un <strong>target (etiqueta)</strong> a partir de consenso algorítmico. Vamos paso a paso.</p><hr><h1>🔹 1. Idea central: consenso entre modelos</h1><p>Tienes dos detectores de anomalías:</p><ul><li><p><strong>Isolation Forest (IF)</strong> → detecta puntos “aislables”</p></li><li><p><strong>Autoencoder (AE)</strong> → detecta puntos “difíciles de reconstruir”</p></li></ul><p>Ahora haces esto:</p><blockquote><p>👉 Solo consideras fraude cuando <strong>AMBOS modelos están de acuerdo</strong></p></blockquote><hr><h1>🔹 2. Creación del target (etiqueta)</h1><pre><code class="language-python">df_train['Fraude_Alta_Probabilidad'] = (
    (df_train['IF_Prediccion'] == -1) &amp; 
    (df_train['AE_Prediccion'] == True)
)
</code></pre><h3>📌 Traducción lógica:</h3><ul><li><p><code>IF_Prediccion == -1</code> → Isolation Forest dice “anomalía”</p></li><li><p><code>AE_Prediccion == True</code> → Autoencoder dice “anomalía”</p></li><li><p><code>&amp;</code> → operador AND (intersección)</p></li></ul><hr><h2>🧠 Esto es:</h2><p>[<br>Fraude = IF \cap AE<br>]</p><p>👉 Solo si ambos coinciden → es fraude</p><hr><h2>🔥 ¿Por qué esto es poderoso?</h2><p>Porque reduces falsos positivos:</p>
Caso | IF | AE | Resultado
-- | -- | -- | --
Normal | 0 | 0 | ❌
Dudoso | 1 | 0 | ❌
Dudoso | 0 | 1 | ❌
Sospechoso real | 1 | 1 | ✅

<p>👉 Estás siendo <strong>conservador pero preciso</strong></p><hr><h1>🔹 3. Aplicación en Train y Test</h1><pre><code class="language-python">df_test['Fraude_Alta_Probabilidad'] = ...
</code></pre><p>💡 Importante:</p><ul><li><p>Usas <strong>la misma regla lógica</strong></p></li><li><p>No recalculas nada con Test</p></li><li><p>Solo aplicas lo aprendido</p></li></ul><p>👉 Esto mantiene integridad del experimento</p><hr><h1>🔹 4. Conteo de fraudes</h1><pre><code class="language-python">fraudes_train = df_train['Fraude_Alta_Probabilidad'].sum()
fraudes_test = df_test['Fraude_Alta_Probabilidad'].sum()
</code></pre><p>Como la columna es booleana:</p><ul><li><p><code>True = 1</code></p></li><li><p><code>False = 0</code></p></li></ul><p>👉 <code>.sum()</code> cuenta los <code>True</code></p><hr><h2>📊 Impresión de resultados</h2><pre><code class="language-python">print(f"Fraudes en Train: {fraudes_train} ({(fraudes_train/len(df_train))*100:.2f}%)")
</code></pre><p>Esto te da:</p><ul><li><p>Cantidad absoluta</p></li><li><p>Porcentaje de fraudes</p></li></ul><hr><h2>🔍 Qué deberías analizar aquí</h2><ul><li><p>¿Es muy bajo (&lt;1%)? → modelo muy conservador</p></li><li><p>¿Es muy alto (&gt;10%)? → modelo muy permisivo</p></li></ul><p>👉 Idealmente cercano al <code>contamination</code> pero más refinado</p><hr><h1>🔹 5. Interpretación conceptual</h1><p>Este paso convierte:</p><pre><code class="language-text">Anomaly Detection (no supervisado)
            ↓
Pseudo-labeling
            ↓
Clasificación supervisada
</code></pre><p>👉 Estás creando un dataset etiquetado <strong>sin etiquetas reales</strong></p><hr><h1>🔹 6. Preparación para XGBoost</h1><pre><code class="language-python">y_train = df_train['Fraude_Alta_Probabilidad'].astype(int).values
y_test = df_test['Fraude_Alta_Probabilidad'].astype(int).values
</code></pre><h3>📌 Qué haces aquí:</h3><ol><li><p><code>astype(int)</code></p><ul><li><p><code>True → 1</code></p></li><li><p><code>False → 0</code></p></li></ul></li><li><p><code>.values</code></p><ul><li><p>Convierte a array de NumPy</p></li><li><p>Formato ideal para modelos ML</p></li></ul></li></ol><hr><h2>🧠 Resultado final:</h2><p>Tienes:</p><ul><li><p><code>X_train_procesada</code> → features</p></li><li><p><code>y_train</code> → etiquetas (fraude/no fraude)</p></li></ul><p>👉 Dataset listo para entrenamiento supervisado</p><hr><h1>🔥 7. Lo más importante (nivel experto)</h1><h2>🚀 Esto es un patrón avanzado:</h2><h3>👉 <strong>Self-supervised anomaly labeling pipeline</strong></h3><p>Estás haciendo:</p><ol><li><p>Detectores no supervisados generan señales</p></li><li><p>Combinas señales (ensemble lógico)</p></li><li><p>Creas etiquetas confiables</p></li><li><p>Entrenas modelo supervisado (XGBoost)</p></li></ol><hr><h1>🔹 8. ¿Por qué usar XGBoost después?</h1><p>Porque:</p><ul><li><p>Aprende <strong>fronteras complejas</strong></p></li><li><p>Generaliza mejor que IF o AE solos</p></li><li><p>Permite:</p><ul><li><p>Feature importance</p></li><li><p>SHAP (explicabilidad)</p></li><li><p>Optimización supervisada</p></li></ul></li></ul><hr><h1>🔥 Insight clave (MUY IMPORTANTE)</h1><blockquote><p>Isolation Forest y Autoencoder detectan anomalías<br><strong>XGBoost aprende a predecirlas de forma generalizable</strong></p></blockquote><hr><h1>⚠️ Trade-offs del consenso</h1><h2>✔️ Ventajas</h2><ul><li><p>Alta precisión</p></li><li><p>Menos falsos positivos</p></li><li><p>Etiquetas más confiables</p></li></ul><h2>❌ Desventajas</h2><ul><li><p>Puede perder anomalías reales (falsos negativos)</p></li><li><p>Dataset desbalanceado</p></li></ul><hr><h1>🧠 Alternativas más avanzadas</h1><p>Podrías mejorar esto con:</p><h3>🔸 Votación suave</h3><pre><code class="language-python">score_total = w1 * IF_score + w2 * AE_score
</code></pre><h3>🔸 Regla OR (más recall)</h3><pre><code class="language-python">IF OR AE
</code></pre><h3>🔸 Meta-modelo</h3><ul><li><p>Usar IF_score + AE_MSE como features en XGBoost</p></li></ul><hr><h1>🚀 Resumen final</h1><p>Este bloque:</p><ol><li><p>Combina dos modelos distintos</p></li><li><p>Genera etiquetas de fraude de alta confianza</p></li><li><p>Evita data leakage</p></li><li><p>Prepara datos para ML supervisado</p></li><li><p>Cierra el pipeline completo de detección</p></li></ol><hr><p>Si quieres, el siguiente paso más potente sería:<br>👉 cómo entrenar <strong>XGBoost + SHAP</strong> sobre esto y explicarlo como un pipeline de nivel empresa (esto ya está muy cerca de un proyecto real de fintech).</p></body></html>
