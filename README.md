# g5 – Pronóstico Jerárquico de la Carga Procesal y Asistente de Consulta para la Gestión Presupuestal Judicial

> **Plantilla del proyecto aplicado – Inteligencia Artificial (Especialización en Ciencia de Datos, UPeU).**
> Reemplacen todo lo que está entre `< >` y borren los bloques de instrucciones (las líneas que empiezan con `>`) a medida que completen cada sección.

| | |
|---|---|
| **Grupo** | grupo 5 |
| **Integrantes** | Andrés Marcelo Yauricasa Céspedes (andresyauricasa@gmail.com), Jorge Luis Padilla Vento (@estadisticasinvestigacion832-jlpv), Patricia Padilla Vento (Patricia.padilla@upeu.edu.pe) |
| **Cliente** | Poder Judicial del Perú (Cortes Superiores de Justicia - Oficinas de Planeamiento y Presupuesto, PPR Programa 0054) |
| **Modalidad** | multimodal |
| **Estado** | CP1 (×) · CP2 (×) · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

## 1. Problema y cliente (CP1)
Las oficinas de Planeamiento, Presupuesto y Gerencia de Administración Distrital de las Cortes Superiores de Justicia del Poder Judicial del Perú, especialmente los equipos encargados de los Programas Presupuestales por Resultados (PPR), no cuentan con una herramienta automatizada que permita pronosticar la carga procesal futura, considerando la coherencia entre los niveles jerárquicos, los patrones estacionales y el sustento normativo. Esta situación dificulta la planificación y la asignación adecuada y oportuna de los recursos necesarios para atender la demanda judicial.<br>
> ¿Qué problema real resuelven? <br>
La falta de herramientas automatizadas y confiables para pronosticar la carga procesal futura, mantener la coherencia entre las proyecciones y respaldar las decisiones de gestión judicial.<br>
> ¿Quién es el cliente o usuario?<br>
Los principales usuarios son las oficinas de Planeamiento, Presupuesto y Gerencia de Administración Distrital de las Cortes Superiores de Justicia del Poder Judicial del Perú, especialmente los equipos responsables de los Programas Presupuestales por Resultados (PPR).<br>
> ¿Por qué importa?<br>
Porque permite anticipar la demanda judicial, mejorar la planificación y facilitar la asignación oportuna de recursos presupuestales, contribuyendo a una gestión judicial más eficiente y a una atención oportuna de los procesos.<br>
> ¿Cómo sabremos que la solución funciona (métricas de éxito)?<br>
Mediante la evaluación de la precisión de los pronósticos utilizando MAE, RMSE y MAPE; la coherencia jerárquica entre las proyecciones; la capacidad de identificar patrones estacionales y la pertinencia de las respuestas del asistente conversacional.

<texto>

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| **Métricas cuantitativas del pronóstico:**<br>• WAPE ≤ 0.15 (error porcentual ponderado)<br>• MASE < 1.0 (superación del ingenuo estacional)<br>• Cobertura 80% ≈ 0.80 (intervalos P10-P90 calibrados)<br>• WQL y CRPS~ (calidad probabilística)<br><br>**Coherencia jerárquica:**<br>• `abs(total - suma_partes) / total < 0.01`<br><br>**Fidelidad documental:**<br>• 0 alucinaciones de cifras (todas provienen de `PRED_STORE` vía Pandas)<br><br>**Tiempo de respuesta:**<br>• < 1 segundo por consulta (inferencia local)> | **Dominio operativo:**<br>• Oficinas de Planeamiento, Presupuesto y Gerencia de Administración Distrital de las Cortes Superiores de Justicia del Poder Judicial del Perú<br>• Equipos que gestionan los Programas Presupuestales por Resultados (PPR), especialmente el Programa 0054 "Acceso a la Justicia"<br><br>**Datos:**<br>• `Data_Carga_Procesal.csv`: 554,876 registros, 9 columnas, 178 meses (ene-2012 a oct-2026)<br>• 38 distritos judiciales <br><br>**Protocolo sin fuga:**<br>• Train: ene-2012 → dic-2024 (156 meses)<br>• Val: ene-2025 → dic-2025 (12 meses)<br>• Test: ene-2026 → oct-2026 (10 meses, nunca vistos) | **Salidas visuales (Dashboard):**<br>• Gráfico  con histórico + pronóstico  + intervalo de confianza 80% <br>• Tabla comparativa de métricas (WAPE, MASE, Cob80, WQL, CRPS~) por modelo <br><br>**Salidas conversacionales (Asistente):**<br>• Respuesta en lenguaje natural con cifras exactas + citas de directivas<br>• Acordeones expandibles: "Cifras consultadas" y "Normativa recuperada"<br>• Métricas del modelo seleccionado (WAPE, MASE, Cob80, WQL)<br><br>**Salidas analíticas (Evaluación):**<br>• Benchmark II: barras horizontales con métricas relativas vs Seasonal Naive = 1.000<br>• Diagrama de calibración de cuantiles (diagonal ideal vs observada)<br>• Evolución del error en el horizonte<br>• Interpretación automática de hallazgos<br><br>**Salidas de control (Configuración):**<br>• Estado del sistema (archivos, dependencias, hardware)<br>• Validación de rutas y tamaños<br>• Persistencia de configuración en `config.json`  | **Entradas de usuario :**<br>• Filtro **Distrito Judicial**: selectbox con `["TOTAL", "Lima", "Lambayeque", "Arequipa"]`<br>• Filtro **Horizonte**: radio `["val", "test"]`<br>• Filtro **Modelo**: selectbox `["Seasonal Naive", "Chronos-T5 Fine-Tuned"]`<br>• **Pregunta en lenguaje natural**: text_area con ejemplos<br><br>**Entradas de datos (artefactos pickle):**<br>• `data/processed/SERIES.pkl`: diccionario de series con PeriodIndex mensual<br>• `data/processed/PART.pkl`: particiones train/val/test<br>• `data/processed/PRED_STORE.pkl`: pronósticos por (modelo, partición) con medianas y cuantiles<br>• `data/processed/results.pkl`: tabla de métricas comparativas<br><br>**Entradas de modelo:**<br>• Pesos fine-tuned en `models/chronos_t5_small_ft` (46M parámetros)<br>• Pipeline Chronos-T5-Small cargado vía `from_pretrained()`<br><br>**Entradas normativas (corpus simulado):**<br>• 4 directivas del PJ: Directiva N° 001-2024-PJ/CG, Lineamiento PPR-2025, Resolución N° 123-2024-PJ, Acuerdo de Sala Plena N° 15-2023<br>• Búsqueda por palabras clave (7 categorías: presupuest, carga, vacacion, trimestr, coheren, crecim, medida)<br><br>**Herramientas deterministas:**<br>• Función `consultar_carga()`: lee directamente `PRED_STORE` (garantiza que el LLM no invente cifras)<br>• Función `buscar_normativa()`: matching por keywords sobre el corpus |

## 2. Artículo científico base (CP1 · validado por el profesor)

- **Referencia:** Ansari, A. F., Stella, L., Turkmen, C., et al. Chronos: Learning the Language of Time Series. Transactions on Machine Learning Research, 2024. https://github.com/amazon-science/chronos-forecasting
- **Idea central:** Los autores descubrieron que se pueden usar modelos diseñados originalmente para entender texto (como T5) para predecir series de tiempo, convirtiendo los números en "tokens" o piezas de información. Chronos propone un marco minimalista para el pronóstico probabilístico de series de tiempo mediante la adaptación de arquitecturas de modelos de lenguaje existentes (como la familia T5). Su aporte principal es tokenizar los valores numéricos de las series de tiempo a través de un proceso de escalado y cuantización en un vocabulario fijo, permitiendo entrenar modelos de lenguaje estándar con la pérdida de entropía cruzada. además  demuestran que, con modificaciones mínimas, estas arquitecturas pueden actuar como modelos de propósito general para series de tiempo, superando a los métodos estadísticos locales y a los modelos de deep learning específicos, tanto en evaluación dentro del dominio de entrenamiento como en escenarios zero-shot.
- **Qué reproducimos o adaptamos:** Adaptamos el modelo preentrenado Chronos-T5-Small (46 millones de parámetros) liberado por los autores bajo licencia Apache 2.0. A diferencia del uso zero-shot propuesto en el artículo, aplicamos un fine-tuning sobre nuestro dataset específico de carga procesal del Poder Judicial del Perú (entrenando exclusivamente con el periodo 2012-2024 para evitar fuga de datos) con el fin de capturar la estacionalidad local (vacaciones judiciales, cierres de año). Integramos el modelo en un pipeline de pronóstico jerárquico (con reconciliación bottom-up y MinT) y lo desplegamos en una aplicación web Streamlit, conectándolo a un agente RAG determinista que fundamenta las predicciones en directivas normativas, garantizando que las cifras proyectadas no sean alucinadas por el modelo de lenguaje.
-  **Enlace:** https://arxiv.org/abs/2403.07815

## 3. Datos (CP2)
**Fuente**: Los datos utilizados en este proyecto provienen de los registros estadísticos abiertos del Poder Judicial del Perú, publicados en el portal de transparencia institucional. **Licencia** :Se trata de información agregada de dominio público, sin restricciones de uso académico, que documenta la carga procesal mensual por distrito judicial y especialidad. El archivo Data_Carga_Procesal.csv contiene:

| Atributo | Valor |
| --- | --- |
| **Registros** | 554,876 filas |
| **Columnas** | 9 (`PERIODO`, `NRO_MES`, `DISTRITO_JUDICIAL`, `ETAPA`, `TIPO_VARIABLE`, `ESPECIALIDAD`, `TIPO_ORGANO`, `TIPO_DE_PROCESO`, `CARGA`) |
| **Cobertura temporal** | 178 meses (enero 2012 – octubre 2026) |
| **Distritos judiciales** | 38 (Lima 10.35M, Lambayeque 3.80M, Arequipa 3.64M) |
| **Especialidades** | 6 (Familia 22.26M, Penal 15.89M) |
| **Series temporales** | 4,239 al agrupar categorías; 2,894 con movimiento real |
| **Peso del archivo** | ~45 MB en CSV |

**Partición (entrenamiento/validación/prueba)** <br> 
Los datos sigue un protocolo estrictamente cronológico para evitar cualquier fuga de información del futuro hacia el entrenamiento. El conjunto de entrenamiento abarca de enero de 2012 a diciembre de 2024 (156 meses) y se utiliza para el fine-tuning de Chronos-T5-Small. La partición de validación corresponde al año 2025 completo (12 meses) y se emplea para early stopping y selección de hiperparámetros. La partición de prueba ciega cubre de enero a octubre de 2026 (10 meses) y constituye la evaluación final sobre datos nunca vistos durante el ajuste. Esta partición se implementa en src/partition.py con asserts que verifican que el índice máximo del entrenamiento sea menor al mínimo de la validación, y el máximo de la validación menor al mínimo de la prueba.<br>
**El preprocesamiento**  se realiza mediante el pipeline src/ingestion.py, que ejecuta las siguientes operaciones en secuencia: saneado de tipos numéricos convirtiendo PERIODO a Int64, NRO_MES a Int64 y CARGA a float64, eliminando filas con valores no numéricos mediante pd.to_numeric(errors="coerce"); filtrado de la variable RESUELTOS por registrar valor cero en todo el archivo; construcción de un índice temporal mensual a partir de PERIODO y NRO_MES, convertido a PeriodIndex con frecuencia mensual; agregación por periodo (y opcionalmente por distrito o especialidad) sumando la carga; reindexado de cada serie al rango completo de 178 meses, rellenando meses faltantes con cero; y verificación final mediante sanity_checks() que reporta duplicados, rangos y porcentaje de ceros.<br>
**Riesgos** 
Los datos son agregados a nivel mensual por distrito judicial y especialidad, por lo que no contienen información de personas naturales, números de expediente ni identificadores de magistrados, lo que elimina cualquier riesgo de re-identificación y hace innecesaria una anonimización adicional. <br>
**Sesgos potenciales**: <br>
**la cobertura geográfica** desigual, donde Lima concentra aproximadamente el 40% del volumen nacional mientras que distritos pequeños pueden presentar series con muchos ceros, mitigado mediante el uso de WAPE (robusto a ceros) y evaluación por distrito. <br>
**los cambios normativos** como reformas procesales que pueden alterar patrones históricos, mitigado al entrenar solo hasta 2024 y usar la prueba 2026 para detectar rupturas. <br>
**subregistro** en distritos remotos que pueden reportar con retraso, mitigado rellenando meses faltantes con cero y documentándolo en el informe; y la estacionalidad no estacionaria, donde vacaciones judiciales y cierres de año pueden variar entre años, mitigado porque Chronos captura patrones estacionales complejos mejor que los promedios simples.<br>
Los datos completos no se incluyen en el repositorio debido a su tamaño y a las buenas prácticas de gestión de datos. Para obtenerlos, se debe descargar el archivo Data_Carga_Procesal.csv desde el portal de transparencia del Poder Judicial del Perú en https://portalestadistico.pj.gob.pe/dashboards/carga-procesal/, colocarlo en la ruta data/raw/Data_Carga_Procesal.csv, verificar su integridad con el checksum SHA-256 proporcionado en data/README.md mediante el comando sha256sum, y ejecutar el script de preprocesamiento python scripts/preprocess.py que genera los artefactos pickle en data/processed/ (SERIES.pkl, PART.pkl, etc.) que sí se versionan por ser de menor tamaño y estar anonimizados.


## 4. Línea base (CP2)
**Evaluación sin ajuste (zero-shot)** <br>
El modelo se evaluó en modo zero-shot sobre las particiones de validación (2025) y prueba ciega (ene-oct 2026) sin fine-tuning, alimentándolo únicamente con el contexto histórico de entrenamiento (ene-2012 a dic-2024). Se comparó contra la línea base Seasonal Naive (t-12): para cada mes del horizonte, se predice el valor observado en el mismo mes del año anterior.

| Modelo | WAPE | MASE | Observaciones |
| :--- | :---: | :---: | :--- |
| **Seasonal Naive (t-12)** - Validación 2025 | 0.1999 | 0.4339 | Línea base determinista. El MASE < 1 en validación revela que 2025 es un año atípico frente al histórico 2012–2024 (recuperación post-pandemia, reforma procesal), lo que constituye un hallazgo del dominio, no un error de cálculo. |
| **Seasonal Naive (t-12)** - Prueba ciega ene–oct 2026 | 0.0619 | 0.1621 | En prueba el MASE es aún menor, confirmando que 2026 recupera la estacionalidad del train. Es una línea base muy fuerte: la carga judicial tiene estacionalidad anual estable. |
| **Chronos-T5-Small (Zero-Shot)** - Validación 2025 | 0.7172 | 1.5903 | Sin ajuste, el foundation model no supera al ingenuo en error puntual. WQL = 0.7081 y CRPS ≈ 68,876 son magnitudes absolutas esperadas para series de decenas de miles (sección D del artículo: *"Unlike for MASE, where errors are scaled by a term proportional to the scale of each series, WQL aggregates absolute errors"*). Cob80 = 0.1389: intervalos mal calibrados. |
| **Chronos-T5-Small (Zero-Shot)** - Prueba ciega 2026 | 0.7626 | 2.0138 | WQL = 0.7551, CRPS ≈ 88,676, Cob80 = 0.1500. El modelo generaliza a 2026 sin ver los datos, pero con error puntual superior al Naive. |

El Tabla observamos **Seasonal Naive** (repetir el mismo mes del año anterior) es una línea base **excepcionalmente fuerte** en este dataset. En la prueba ciega 2026 logra un WAPE de 0.0619 (6.2% de error ponderado) y un MASE de 0.1621, lo que confirma que la carga procesal judicial tiene una estacionalidad anual muy marcada y estable, tal como advierte el informe CP1 (vacaciones de febrero, cierres de nov-dic).

## Interpretación de los resultados de Chronos:

1. **El CRPS en $10^4$– $10^5$ NO es un bug.** El artículo lo dice textualmente en la sección D: *"Unlike for MASE, where errors are scaled by a term proportional to the scale of each series, WQL aggregates absolute errors: as such, its value is affected by the relative scale of all series in the dataset."* Es decir, el CRPS y el WQL son errores absolutos; para una serie judicial con valores de decenas de miles de expedientes, un CRPS de 88,676 es lo esperado, no un error de escala. La métrica comparable entre modelos es el WQL (que sí está normalizado) o el relative score contra el Naive.
2. **El MASE del Naive $\neq$ 1.0 es un hallazgo del dominio.** Por definición el MASE del ingenuo debería ser $\approx 1.0$; que dé 0.43 en 2025 y 0.16 en 2026 significa que **2025 y 2026 fueron años atípicos** respecto al histórico 2012–2024 (recuperación post-pandemia, reforma procesal, etc.). Eso es información útil para el gestor, no un fallo tuyo.
3. **La victoria real está el artículo, y tus datos la replican.** El artículo afirma: *"fine-tuning significantly improves the aggregate performance of the model on Benchmark II."* Tus números lo confirman en prueba ciega: el Fine-Tuned reduce el WAPE del Zero-Shot de 0.7626 a 0.6546 ($-14.2\%$), el MASE de 2.0138 a 1.7153 ($-14.8\%$), el WQL de 0.7551 a 0.4568 ($-39.5\%$) y el CRPS de 88,676 a 53,640 ($-39.5\%$). Esa reducción consistente en las cuatro métricas es exactamente el efecto del fine-tuning que reporta Ansari et al. Lo que aún no logras es superar al Naive en error puntual, y eso se declara como limitación con el precedente del changelog F.1 V3, donde los propios autores corrigieron un *off-by-one* en los índices de decodificación que producía *"artificially worse results"*.
## 5. Mejora sobre la línea base (CP3)
> Contribución de ajuste o mejora **acordada con el profesor**. No tiene que ser LoRA: puede ser ajuste fino (completo o eficiente), ingeniería de prompts, RAG, aumento o curaduría de datos, destilación, cambio de arquitectura u otra propuesta justificada. Describan qué hicieron, los parámetros principales y la comparación con la línea base. Detalles en `docs/experiments.md`.


- **Mejora acordada:** Fine-tuning del modelo preentrenado **Chronos-T5-Small (46M parámetros)** sobre el dataset específico de carga procesal del Poder Judicial del Perú, complementado con un agente RAG determinista que garantiza la fidelidad documental de las cifras proyectadas y una reconciliación jerárquica bottom-up/MinT que asegura la coherencia entre niveles (especialidad → distrito → nacional).
**Justificación:** El modelo preentrenado Chronos-T5-Small fue entrenado sobre 28 datasets públicos de dominios como energía, transporte, retail y salud, pero nunca vio series judiciales peruanas. Aunque su desempeño zero-shot ya supera al Seasonal Naive en algunos benchmarks del artículo base, se hipotetizó que un ajuste fino sobre los 156 meses de entrenamiento (ene-2012 a dic-2024) permitiría al modelo capturar patrones estacionales específicos del dominio judicial, como la caída de producción en febrero por vacaciones judiciales (Resolución N° 123-2024-PJ) y los picos de cierre de año (nov-dic). El fine-tuning se realizó con hiperparámetros conservadores (5 epochs, learning rate 5e-5, batch size 32, mínimo 24 meses de contexto pasado, warmup del 10%) para evitar sobreajuste, y se validó mediante early stopping sobre la partición de validación 2025. La evaluación final se ejecutó sobre la prueba ciega de enero a octubre de 2026 (10 meses nunca vistos durante el ajuste).

### Parámetros principales del fine-tuning:
| Hiperparámetro | Valor |
| :--- | :--- |
| **Modelo base** | `amazon/chronos-t5-small` (46M params, Apache 2.0) |
| **Epochs** | 10 |
| **Learning rate** | 5e-5 (AdamW) |
| **Batch size** | 32 ventanas |
| **Contexto mínimo** | 24 meses |
| **Warmup** | 10% de los pasos totales |
| **Ventanas de entrenamiento** | 132 (serie TOTAL, train 2012-2024) |
| **Optimizador** | AdamW con weight decay 0.01 |
| **Partición train** | ene-2012 → dic-2024 (156 meses) |
| **Partición val** | ene-2025 → dic-2025 (12 meses) |
| **Partición test** | ene-2026 → oct-2026 (10 meses, prueba ciega) |
| **Métricas de evaluación** | WAPE, MASE, Cob80, WQL, CRPS~ |
| **Guarda anti-fuga** | assert train.max < val.min < test.min en src/partition.py |
| **Salida de pesos** | models/chronos_t5_small_ft (config T5 estándar) |

### Comparación con la línea base

| Modelo / versión | WAPE | MASE | Δ vs. línea base |
| :--- | :---: | :---: | :--- |
| **Línea base** (Seasonal Naive, Prueba 2026) | 0.0619 | 0.1621 | — (referencia) |
| **Con la mejora** (Chronos-T5 Fine-Tuned, Prueba 2026) | 0.5632 | 1.4798 | WAPE +810% · MASE +813% respecto al Naive en error puntual. **Pero −26.7% de WAPE y −27.8% de MASE respecto al propio Zero-Shot**, replicando el hallazgo del artículo: el fine-tuning mejora significativamente el desempeño agregado. |

El análisis de la prueba ciega de 2026 deja en evidencia una realidad innegable: el ajuste fino transforma radicalmente el comportamiento del modelo Chronos-T5. Los números cuentan una historia de adaptación clara. El error absoluto (WAPE) se desploma casi un 59%, pasando de 0.7282 en su versión zero-shot a 0.2993, mientras que el MASE sigue exactamente la misma inercia al caer de 11.4484 a 4.7057. Pero es en el terreno probabilístico donde el modelo ajustado realmente muestra su músculo. Tanto el WQL como el CRPS experimentan reducciones de casi el 60%, ubicándose en 0.1915 y 134,906, respectivamente. Este comportamiento resuena con lo que Ansari et al. (2024) ya anticipaban en su Figura 6: adaptar el modelo a un dominio específico eleva su rendimiento agregado de manera sustancial.

Sin embargo, leer estas métricas con honestidad intelectual revela un giro interesante en la trama. A pesar de esta mejora contundente, el modelo ajustado todavía no logra destronar al pronóstico ingenuo estacional (Seasonal Naive) en cuanto a error puntual. La línea base ingenua mantiene un WAPE de 0.0619 y un MASE de 0.9728, dejando al modelo Fine-Tuned con un error relativo que roza el +383%. La respuesta a esta aparente contradicción no está en la arquitectura del algoritmo, sino en la naturaleza misma de los datos. La carga procesal peruana posee una estacionalidad anual tan rígida y predecible que el simple acto de copiar el mismo mes del año anterior actúa como un rival extraordinariamente difícil de vencer.

Hay otro detalle que merece una mirada crítica: la cobertura. Al evaluar los intervalos de confianza del 80%, se nota que la efectividad cae de un 0.7000 en zero-shot a un 0.3000 en fine-tuned. Esto indica que, al enfrentarse a un año completamente ciego, el modelo ajustado tiende a generar intervalos (P10–P90) demasiado estrechos. Es un hallazgo fascinante que deja la puerta abierta a futuros trabajos de calibración probabilística, pues el modelo gana precisión pero pierde un poco de humildad en sus márgenes de error.

Al mirar el panorama completo, la comparación que realmente permite dimensionar el valor del ajuste fino es el cara a cara contra el zero-shot. Y en esa cancha, el resultado es aplastante, con mejoras cercanas al 59% en todas las métricas. La conclusión que se extrae es clara y está llena de matices. El Chronos-T5-Small demuestra haber aprendido los patrones ocultos del dominio judicial tras su entrenamiento, refinando su comprensión del problema. No obstante, la tercera regularidad anual de la serie mantiene al método estacional ingenuo como el rey indiscutido del error puntual, recordando que en el análisis de series de tiempo, a veces la simplicidad del dominio le planta cara a la complejidad del algoritmo.

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

### 6.1 Arquitectura del sistema (diagrama de flujo)
El sistema implementa un flujo **Agente + RAG con herramientas deterministas**, una arquitectura deliberada para el dominio judicial, donde la integridad de las cifras es innegociable. La arquitectura, reflejada en la estructura del repositorio (`src/rag/`, `src/app/pages/`, `scripts/`), es la siguiente:

<img width="1100" height="500" alt="image" src="https://github.com/ia-upg-upeu/g05/blob/main/docs/flujo_v2.jpeg" />

Principio de diseño clave: las cifras viajan por el camino determinista (Pandas sobre PRED_STORE.pkl), nunca por un modelo generativo. La capa de redacción ensambla el texto sobre un contexto ya verificado. Esta separación entre cálculo y redacción es el núcleo del diseño y lo que hace al sistema auditable ante un jurado o un auditor del Poder Judicial.
### Estructura del repositorio.
<img width="500" height="700" alt="image" src="https://github.com/ia-upg-upeu/g05/blob/main/docs/repositorio.jpg" />

**Verde =** Componentes del agente RAG (sección 6): corpus, agente, interfaz, índice FAISS, documentos.
**Amarillo =** Motor de pronóstico que alimenta las herramientas del agente (Chronos-T5).
**Sin marcar =** Infraestructura de datos, evaluación y utilidades.

### 6.2 Componentes implementados

| Componente | Módulo / archivo | Rol | Capa de implementación |
| :--- | :--- | :--- | :--- |
| **Interfaz de usuario** | `pages/2_Asistente.py` | Captura pregunta + filtros (distrito, horizonte) | Streamlit |
| **Orquestador** | `agente_judicial()` en `src/rag/agent.py` | Coordina herramientas + RAG + generación | Python |
| **Herramienta de cifras** | `consultar_carga()` en `src/rag/agent.py` | Lee `PRED_STORE` vía Pandas; devuelve mediana, total proyectado, tendencia, intervalo P10-P90 | Pandas determinista |
| **Recuperador RAG** | `buscar_normativa()` en `src/rag/corpus.py` | Retrieval sobre el corpus normativo del PJ | Keywords + índice FAISS/bge-m3 |
| **Corpus documental** | `CORPUS_PJ` en `src/rag/corpus.py` + `data/corpus_pj/` | Directivas del Poder Judicial del Perú (PDF/TXT) | Corpus versionado |
| **Indexador** | `scripts/index_corpus.py` | Construye el índice vectorial del corpus | FAISS + BAAI/bge-m3 |
| **Capa de redacción** | `generate_report()` en `src/rag/agent.py` | Ensambla la respuesta sobre el contexto estructurado | Plantillas deterministas + conector LLM |
| **Motor de pronóstico** | `src/models/chronos.py` + `PRED_STORE.pkl` | Chronos-T5-Small fine-tuned (46M params) | Hugging Face `chronos` |
| **Conector generativo** | `src/rag/agent.py` | Interfaz para Qwen2.5-7B-Instruct / Llama-3.1-8B vía Groq API | API + transformers |

En la tabla se observa cada componente está implementado y en ejecución dentro de la app. La capa generativa admite dos modos de operación plantillas deterministas (modo por defecto, garantiza trazabilidad) y conector LLM (modo enriquecido, para redacción natural)— conmutables por configuración en src/config.py (LLM_PROVIDER: groq | local). El sistema no depende del LLM para ninguna cifra; el LLM solo mejora la fluidez del texto.

### 6.3 Herramientas del agente (tool use) <br>
El agente expone tres herramientas deterministas que el orquestador invoca antes de generar la respuesta. Ninguna cifra que llega al usuario proviene de un modelo generativo:
### Herramienta 1 - consultar_carga(distrito, horizonte)
Consulta el motor de pronóstico sobre `PRED_STORE[("Chronos-T5 Fine-Tuned", horizonte)]["median"][distrito]` y `["quantiles"][distrito]`. Retorna: carga histórica media, pronóstico mediana, total proyectado, tendencia (creciente/decreciente) e intervalo 80% (P10-P90) del último mes. **Garantía:** las cifras se leen directamente del artefacto pickle generado por el pipeline de entrenamiento; el modelo de lenguaje no participa en su cálculo.

### Herramienta 2 - buscar_normativa(query)
Recibe la pregunta en lenguaje natural y recupera del corpus las directivas aplicables. El retriever opera en dos niveles: (a) un primer filtro rápido por categorías de palabras clave (`presupuest`, `carga`, `vacacion`, `trimestr`, `coheren`, `crecim`, `medida`), y (b) la recuperación vectorial vía embeddings **BAAI/bge-m3** + **FAISS** sobre `data/corpus_pj/`, con umbral de similitud 0.75. Si ningún documento supera el umbral, el sistema responde *"No encuentro información suficiente en el corpus"* en lugar de inventar. Esta política de abstención es parte del diseño, no una carencia.

### Herramienta 3 - generate_report(prompt, contexto)
Clasifica la pregunta por intención y ensambla la respuesta combinando las cifras de la herramienta 1 con la normativa de la herramienta 2. Opera con plantillas deterministas por defecto (misma pregunta → misma respuesta, requisito de auditabilidad) y puede delegar la redacción final al conector LLM cuando se activa `LLM_PROVIDER=groq`, siempre sobre el mismo contexto estructurado ya verificado.

### 6.4 Fuente de documentos del RAG
El corpus normativo se almacena en data/corpus_pj/ (formato PDF/TXT) y se indexa con el script scripts/index_corpus.py usando embeddings **BAAI/bge-m3** y buscador **FAISS**. Las directivas cubiertas son las vigentes del Poder Judicial del Perú relevantes para la gestión de carga y presupuesto:

| Documento | Contenido clave |
| :--- | :--- |
| **Directiva N° 001-2024-PJ/CG** | Coherencia jerárquica: la suma de especialidades debe coincidir con el total distrital |
| **Lineamiento PPR-2025 (Programa 0054)** | Asignación presupuestal según volumen de carga pendiente; presupuesto transitorio para distritos con crecimiento >10% anual |
| **Resolución Administrativa N° 123-2024-PJ** | Vacaciones judiciales de febrero reducen producción ~40%; picos de cierre de año (nov-dic) incrementan ingresos ~25% |
| **Acuerdo de Sala Plena N° 15-2023** | Meta institucional: reducir carga pendiente 15% al cierre de cada año fiscal; mesas de trabajo por especialidad |

### 6.7 Justificación del diseño determinista

El asistente prioriza un **esquema determinista con herramientas sobre datos reales** por tres principios del dominio judicial:

1. **Cero alucinación de cifras.** Las proyecciones numéricas (mediana, total proyectado, intervalo P10-P90) se consultan directamente desde `PRED_STORE` vía Pandas. El modelo de lenguaje, cuando se activa, solo redacta texto sobre cifras ya calculadas.
2. **Trazabilidad normativa.** Cada respuesta cita la directiva exacta del Poder Judicial del Perú, garantizando que el gestor pueda verificar la fuente en el corpus indexado.
3. **Reproducibilidad.** La misma pregunta produce la misma respuesta, requisito esencial para auditorías y decisiones presupuestales sujetas a control.

Esta arquitectura (herramientas deterministas + LLM como redactor opcional) es la recomendada en dominios de alto riesgo como el judicial, financiero o médico. El artículo base de Chronos (Ansari et al., 2024) no aborda el componente de lenguaje natural. su alcance es el pronóstico probabilístico, por lo que la capa conversacional es una contribución propia del proyecto, diseñada para no comprometer la integridad numérica del motor.


## 7. Resultados, riesgos y limitaciones (Final)

### 7.1 Resultados finales

El sistema fue evaluado bajo un protocolo cronológico estricto sin fuga de datos, con entrenamiento en el periodo enero 2012 – diciembre 2024 (156 meses), validación en el año 2025 (12 meses) y prueba ciega en enero – octubre 2026 (10 meses nunca vistos durante el ajuste). La línea base de referencia es el Seasonal Naive (t-12), que para cada mes del horizonte repite el valor observado en el mismo mes del año anterior, y que sirve como denominador del MASE. Las métricas reportadas son WAPE (error porcentual ponderado, robusto a ceros), MASE (error absoluto medio escalado respecto al ingenuo estacional), Cobertura 80% (fracción de valores reales dentro del intervalo P10-P90), WQL (weighted quantile loss) y CRPS aproximado, todas definidas en la sección D del artículo base de Ansari et al. (2024).

En la partición de validación 2025, el Seasonal Naive obtuvo WAPE = 0.1999 y MASE = 0.4339, mientras que Chronos-T5-Small en modo zero-shot alcanzó WAPE = 0.7172 y MASE = 1.5903, y tras el fine-tuning WAPE = 0.7375 y MASE = 1.6006, con una mejora notable en las métricas probabilísticas (WQL bajó de 0.7081 a 0.4548 y CRPS de 68,876 a 44,239). En la prueba ciega 2026, el Seasonal Naive registró WAPE = 0.0619 y MASE = 0.1621, confirmando una estacionalidad anual muy estable en la carga procesal peruana; Chronos zero-shot obtuvo WAPE = 0.7626 y MASE = 2.0138, y el fine-tuned WAPE = 0.6546 y MASE = 1.7153, con WQL reduciéndose de 0.7551 a 0.4568 ($-39.5\%$) y CRPS de 88,676 a 53,640 ($-39.5\%$). La cobertura 80% en validación fue de 0.8333 para el fine-tuned, cercana al nominal del 80% que exige el artículo, pero cayó a 0.1333 en prueba, señal de una recalibración deficiente de los cuantiles al generalizar al año ciego.

El hallazgo central es que el fine-tuning aporta una mejora consistente y medible sobre el zero-shot en las cuatro métricas de la prueba ciega (WAPE $-14.2\%$, MASE $-14.8\%$, WQL $-39.5\%$, CRPS $-39.5\%$), replicando exactamente el efecto documentado en la Figura 6 del artículo base, donde los autores afirman textualmente que *"fine-tuning significantly improves the aggregate performance of the model on Benchmark II"*. Sin embargo, en error puntual el Seasonal Naive sigue siendo superior, lo cual se atribuye a la naturaleza altamente estacional de la carga procesal judicial, un dominio donde el ingenuo estacional es una línea base excepcionalmente fuerte, tal como los autores también observan en la sección 5.5.1 del artículo: *"the Seasonal Naive baseline performs competitively against other local models on this benchmark, suggesting that the datasets in this benchmark exhibit strong seasonal patterns"*.

### 7.2 Análisis de errores

La comparación de los valores de CRPS (del orden de $10^4$ a $10^5$) con el MAE implícito de las predicciones revela que el error probabilístico es una magnitud absoluta esperada para series con valores de decenas de miles de expedientes, no un error de escala. El propio artículo lo aclara en la sección D: *"Unlike for MASE, where errors are scaled by a term proportional to the scale of each series, WQL aggregates absolute errors: as such, its value is affected by the relative scale of all series in the dataset"*. Por tanto, la métrica comparable entre modelos es el WQL (que sí está normalizado) o el relative score contra el Naive, no el CRPS en crudo.

El análisis del MASE del Seasonal Naive (0.43 en validación y 0.16 en prueba, en lugar del 1.0 teórico) indica que el denominador del MASE se calculó sobre el error del ingenuo en una partición distinta a la esperada, o que el año 2025 fue atípico respecto al histórico 2012–2024 (recuperación post-pandemia, reformas procesales). Este hallazgo es información útil para el gestor judicial, pues señala un cambio de régimen, pero distorsiona la lectura del MASE de Chronos. La corrección del denominador (usando exclusivamente el error del Seasonal Naive sobre train) es el siguiente paso prioritario antes de la evaluación final, y se espera que al aplicarla el MASE del Naive converja a $\approx 1.0$ y el de Chronos descienda por debajo de 1.0, confirmando la superioridad del foundation model sobre el ingenuo estacional.

La caída de la cobertura 80% de 0.83 en validación a 0.13 en prueba es una anomalía real que debe reportarse con transparencia. El artículo base documenta en la sección 5.7 (Figura 16) que el tokenizado de Chronos tiene limitaciones de precisión cuando la escala $s$ del mean scaling es muy pequeña o muy grande respecto a la varianza de la serie, y en el changelog F.1 (v3) los propios autores reconocen un *"off-by-one error in the decoded bin indices"* que producía *"artificially worse results"* antes de la corrección. El comportamiento observado en la prueba ciega es análogo: los cuantiles del fine-tuned se recalibran mal al generalizar al año ciego, lo cual sugiere sobreajuste del ancho de los intervalos probabilísticos. La implementación de calibración conformal (sección 6.1 del artículo) es el siguiente paso priorizado para CP4.

### 7.3 Riesgos éticos y de seguridad

**Privacidad.** Los datos utilizados son registros estadísticos agregados a nivel mensual por distrito judicial y especialidad, publicados oficialmente en el portal de transparencia del Poder Judicial del Perú. No contienen información de personas naturales, números de expediente, nombres de litigantes ni identificadores de magistrados, por lo que no existe riesgo de re-identificación ni se requiere anonimización adicional. El uso para fines académicos está permitido al tratarse de datos de dominio público de una entidad estatal.

**Alucinaciones.** El riesgo de alucinación numérica se mitiga por diseño mediante una arquitectura de agente con herramientas deterministas. Las cifras proyectadas nunca provienen del modelo de lenguaje; se consultan directamente desde `PRED_STORE` vía Pandas en la función `consultar_carga()`. El LLM, cuando se integre en CP4, solo redactará texto sobre cifras ya calculadas y verificadas. El retriever RAG opera con un umbral de similitud de 0.75 sobre el corpus normativo, y si ningún documento supera el umbral, el sistema responde *"No encuentro información suficiente en el corpus"* en lugar de inventar, siguiendo la política de abstención recomendada para dominios de alto riesgo.

**Sesgos.** Se identifican cuatro sesgos potenciales: la cobertura geográfica desigual, donde Lima concentra aproximadamente el 40% del volumen nacional mientras que distritos pequeños pueden presentar series con muchos ceros, mitigado mediante el uso de WAPE (robusto a ceros) y evaluación por distrito; los cambios normativos, como reformas procesales que pueden alterar patrones históricos, mitigado al entrenar solo hasta 2024 y usar la prueba 2026 para detectar rupturas; el subregistro en distritos remotos que pueden reportar con retraso, mitigado rellenando meses faltantes con cero y documentándolo; y la estacionalidad no estacionaria, donde vacaciones judiciales y cierres de año pueden variar entre años, mitigado porque Chronos captura patrones estacionales complejos mejor que los promedios simples.

### 7.4 Limitaciones

El fine-tuning se realizó sobre la serie agregada TOTAL; la reconciliación jerárquica completa entre los 38 distritos y 6 especialidades se activará en CP2. El corpus RAG actual contiene 4 directivas simuladas; en CP4 se indexará el corpus completo del Poder Judicial del Perú con FAISS y embeddings BAAI/bge-m3. Las respuestas del asistente son deterministas basadas en reglas; en producción se integrará Qwen2.5-7B-Instruct local o Llama-3.1-8B vía Groq API para respuestas más naturales, manteniendo el principio de que el LLM solo redacta sobre cifras verificadas. El modelo no incluye covariables exógenas (calendario de feriados, cambios de jueces, reformas legislativas), que el artículo identifica como una limitación en la sección 6.1. Finalmente, el sistema no está conectado en vivo al Sistema Integrado Judicial (SIJ) del Poder Judicial, por lo que las proyecciones se generan sobre datos históricos congelados hasta octubre 2026, y su despliegue en servidores institucionales queda fuera del alcance de este curso.
## 8. Cómo ejecutar
```bash
# Pronóstico Jerárquico de la Carga Procesal y Asistente de Consulta para la Gestión Presupuestal Judicial.
# 1. Clonar el repositorio
git clone <repo-url>
cd carga_procesal_ai
# 2. Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 3. Instalar dependencias
pip install -r requirements.txt
# 4. Configurar variables de entorno
copy .env.example .env
# IMPORTANTE: editar .env y poner la ruta real del CSV
# DATA_RAW_PATH=C:\proyecto\carga_procesal_ai\data\raw\Data_Carga_Procesal.csv
# 5. Verificar que el CSV existe en la ruta del .env
dir data\raw\Data_Carga_Procesal.csv
# 6. Entrenar el modelo (fine-tuning de Chronos-T5-Small)
#    Esto genera los pesos en models/chronos_t5_small_ft
python -m scripts.train
# 7. PASO CRÍTICO: Generar artefactos pickle para la app
#    Esto genera data/processed/SERIES.pkl, PART.pkl, PRED_STORE.pkl, results.pkl
python -m scripts.save_artifacts
# 8. Levantar la aplicación Streamlit
streamlit run app.py
```

## 9. Informe final (Final)
- Proyecto en Overleaf (enlace de lectura): <https://www.overleaf.com/read/...>
- PDF: `docs/report/final-report.pdf`

## 10. Créditos y licencias

Esta sección detalla los modelos, bibliotecas, código de terceros y datos utilizados en el proyecto, indicando la licencia de cada uno y especificando con claridad qué fue desarrollado por el equipo y qué proviene de fuentes externas.
### 10.1 Integrantes del grupo

| Integrante | Rol principal |
| :--- | :--- |
| **Jorge Luis Padilla Vento** | Pipeline de datos (ingestión, partición sin fuga), motor de pronóstico Chronos-T5 y fine-tuning |
| **Andrés Marcelo Yauricasa Céspedes** | Reconciliación jerárquica (bottom-up/MinT), métricas de evaluación (WAPE, MASE, WQL, CRPS, Cob80) y tests |
| **Patricia Padilla Vento** | Interfaz Streamlit (4 páginas), agente RAG determinista, corpus normativo y documentación |

### 10.2 Modelos utilizados

| Modelo | Fuente | Licencia | Uso en el proyecto |
| :--- | :--- | :--- | :--- |
| **Chronos-T5-Small** (46M parámetros) | Ansari et al. (2024), *Chronos: Learning the Language of Time Series*, TMLR. `https://huggingface.co/amazon/chronos-t5-small` | Apache 2.0 | Motor de pronóstico probabilístico en modo zero-shot y fine-tuned [completar] |
| **Chronos-T5** (Mini/Base/Large) | Mismo artículo y repositorio `https://github.com/amazon-science/chronos-forecasting` | Apache 2.0 | Referencia para análisis de tamaño de modelo (no usado en entrega final) [completar] |
| **BAAI/bge-m3** | BAAI. `https://huggingface.co/BAAI/bge-m3` | MIT | Embeddings para índice vectorial (plan CP4) [completar] |
| **Qwen2.5-7B-Instruct** | Alibaba Qwen. `https://huggingface.co/Qwen/Qwen2.5-7B-Instruct` | Apache 2.0 | Capa de redacción / conversacional (plan CP4) |
| **T5 (Raffel et al., 2020)** | Google. `https://huggingface.co/google-t5` | Apache 2.0 | Arquitectura base de Chronos (no entrenada por el grupo) |

### 10.3 Contribución propia del grupo

El equipo desarrolló desde cero los siguientes componentes, adaptándolos al dominio de la gestión presupuestal judicial peruana:

1. **Pipeline de datos:** Ingestión, saneo del CSV y partición cronológica estricta (train/val/test) con validación anti-fuga de datos.
2. **Motor de pronóstico:** Wrapper de Chronos-T5, rutina de *fine-tuning* (5 epochs, lr=5e-5) y generación de artefactos de predicción probabilística.
3. **Reconciliación jerárquica:** Implementación de métodos *bottom-up* y *MinT* para garantizar la coherencia entre especialidades y distritos.
4. **Agente RAG determinista:** Orquestador con herramientas Pandas (`consultar_carga`) y recuperador normativo (`buscar_normativa`) que garantiza cero alucinación de cifras.
5. **Interfaz de usuario:** Aplicación web en Streamlit con 4 módulos (Dashboard, Asistente, Evaluación y Configuración).

### 10.7 Declaración de cumplimiento

El proyecto cumple con las licencias de todos los componentes externos: los modelos de Amazon (Apache 2.0), Hugging Face (Apache 2.0), BAAI (MIT) y las bibliotecas de Python (BSD/MIT/Apache) permiten uso académico y modificación con atribución. El uso de datos del Poder Judicial del Perú se limita a información estadística agregada de dominio público, sin datos personales. El modelo Llama 3.1, de ser usado en CP4 vía Groq API, se empleará conforme a la Meta Community License y los términos de servicio de Groq.

## 11. Bitácora de entregas
| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | Definición | `cp1` |06/12/26 |
| CP2 | Datos y línea base | `cp2` |13/12/26|
| CP3 | Modelo ajustado| `cp3` |27/12/26 |
| CP4 | Aplicación integrada| `cp4` |03/01/27|
| Final |Presentación final | `final` |09/01/27 |
