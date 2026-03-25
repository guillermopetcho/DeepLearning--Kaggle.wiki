Con el rápido crecimiento de la banca digital y las transacciones en línea, las instituciones financieras dependen cada vez más de los datos para comprender el comportamiento de las transacciones, detectar actividades sospechosas y mejorar la gestión de riesgos.

Este conjunto de datos contiene 50 000 registros de transacciones bancarias que simulan la actividad bancaria real. Incluye información sobre detalles de las transacciones, datos demográficos de los clientes, metadatos de dispositivos y canales, así como indicadores relacionados con la seguridad.

El conjunto de datos se puede utilizar para explorar diversas cuestiones financieras y de comportamiento, tales como:

¿Qué tipos de transacciones se producen con mayor frecuencia?

¿Cómo varían los importes de las transacciones según los canales y las ubicaciones?

¿Existen patrones en el uso de dispositivos o en los intentos de inicio de sesión?

¿Cómo se relacionan los atributos del cliente con el comportamiento de las transacciones?

¿Qué características de las transacciones pueden indicar actividad inusual?

Este conjunto de datos es adecuado para:

Análisis Exploratorio de Datos (AED)
Proyectos de Aprendizaje Automático
Detección de Anomalías
Análisis de Transacciones Financieras
Almacenamiento de Datos y Modelado de Datos

⚠️ Nota sobre el Uso en Aprendizaje Automático

Este conjunto de datos no incluye una etiqueta objetivo predefinida (como un indicador de fraude). Por este motivo, no está diseñado para tareas de aprendizaje supervisado tradicionales.

En cambio, el conjunto de datos es idóneo para el aprendizaje no supervisado y la detección de anomalías, cuyo objetivo es descubrir patrones o comportamientos inusuales en las transacciones.

Entre las técnicas comunes que se pueden explorar se incluyen:

Algoritmos de agrupamiento (p. ej., K-Means) para agrupar patrones de transacciones similares.
Bosque de aislamiento para la detección de anomalías.
Factor de valores atípicos locales (LOF) para la detección de valores atípicos basada en la densidad.
Análisis de patrones de comportamiento utilizando el importe de la transacción, el uso del dispositivo y los intentos de inicio de sesión.

Estas técnicas pueden ayudar a identificar transacciones que se desvían del comportamiento normal y que podrían representar anomalías potenciales.

📚 Metadatos

ID de transacción → Identificador único de cada transacción.

ID de cuenta → Identificador único de la cuenta bancaria involucrada en la transacción.

Importe de la transacción → Cantidad de dinero transferida en la transacción.

Fecha de la transacción → Fecha en que se realizó la transacción.

Tipo de transacción → Tipo de transacción (p. ej., retiro, depósito, transferencia, pago).

Duración de la transacción → Tiempo que tardó en completarse la transacción.

Saldo de la cuenta → Saldo de la cuenta después de la transacción.

Canal → Canal utilizado para realizar la transacción (cajero automático, banca móvil, banca en línea, etc.).

Ubicación → Ubicación geográfica donde se inició la transacción.

ID del dispositivo → Identificador del dispositivo utilizado para la transacción.

Dirección IP → Dirección IP asociada a la sesión de la transacción.

ID del comercio → Identificador del comercio involucrado en la transacción (si corresponde).

Edad del cliente → Edad del titular de la cuenta.

Ocupación del cliente → Categoría ocupacional del cliente.

Intentos de inicio de sesión → Número de intentos de inicio de sesión registrados antes de completar la transacción.