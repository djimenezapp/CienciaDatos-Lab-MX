# Material recuperado y mapa hacia el libro

Inventario del material de ciencia de datos trabajado hasta diciembre de 2026 y capítulo del libro donde se integrará. El texto del libro se redacta de nuevo; los materiales institucionales (Tecmilenio, IPN) no se copian al repositorio.

## 1. Curso del CIC-IPN: *Introducción a la Ciencia de Datos* (eje del libro)

Departamento de Diplomados y Extensión Profesional. 35 h (7 sesiones de 5 h: 1.5 teóricas y 3.5 prácticas). Primera impartición: 24 de enero al 7 de marzo de 2026, salón 4111. Presentación de 164 diapositivas (versión 28-02-26).

| Unidad del curso | Diapositivas | Capítulos |
|---|---|---|
| U1. Introducción a la ciencia de datos (1.1–1.8: datos como producto, qué es, fuentes, escala, historia, científicos de datos, evaluación, anteproyecto) | 15–35 | 1, 2 |
| U1. CRISP-DM, modelo de ciencia de datos, prácticas en Python 1–4 | 27–35 | 2, 4 |
| U2. Conociendo los datos (historia, escalas nominal/ordinal/intervalo/razón, objetos y datos, estadística básica, visualización, distancias euclidiana/Manhattan/coseno, ejercicios 2.1.1–2.4.3, mini-reto) | 36–76 | 5, 6, 7, 8 |
| U3. Preprocesamiento (pipeline, faltantes, eliminación, imputación, KNN a mano, outliers con z-score, Mahalanobis e Isolation Forest, duplicados con hashing, integración, reducción, transformación, discretización) | 77–113 | 9–14 |
| U4. Bodegas de datos (arquitectura multinivel, OLTP vs OLAP con el ejemplo de encuestas del centro de contacto, modelado, cubos y cuboides 0-D a 3-D, slice, dice, drill-down, roll-up, pivot, diseño, implementación, tipos de carga) | 114–146 | 15–18 |
| Proyecto final (entorno virtual, Streamlit, Iris: EDA, balance de clases, correlaciones) | 147–163 | 24, 28 |

Bibliografía del programa: Bruce y Bruce (2020); EMC Education Services (2015); Nelli (2018); Ryza y Laserson (2018); Runkler (2020).

## 2. Tecmilenio: *Aplicaciones avanzadas en ciencia de datos* (MTCA2406)

Los ocho temas se recibieron en .rar (HTML del curso; el 5 y el 7 llegaron duplicados). Se usan como guía temática; los casos de estudio se reconstruyen con datos simulados propios o con conjuntos incluidos en scikit-learn.

| Tema | Contenido | Capítulos |
|---|---|---|
| 1. Diseño de soluciones analíticas | CRISP-DM, ASUM-DM, Scrum (roles, sprints, *Definition of Done*), integración híbrida por sprints, canvas analítico, KPI/OKR, pruebas A/B, ROI, caso CompraFácil | 2, 3 |
| 2. Integración de datos | Estructurados, semiestructurados y no estructurados; TF-IDF; imágenes; `json_normalize`; VIF; pipelines con `ColumnTransformer`; caso RetailMax (ventas + clima + reseñas + imágenes) | 12, 13, 14, 23 |
| 3. Ensambles y optimización supervisada | Bagging, Random Forest, boosting (GBM, XGBoost, LightGBM, HistGradientBoosting), validación cruzada, Grid/RandomizedSearch, F1, ROC-AUC; caso TelcoMax (abandono) | 19, 20 |
| 4. Modelos no supervisados | K-Means, jerárquico, DBSCAN (pasos para contar clústeres y ruido), codo y silueta, PCA y t-SNE, reglas de asociación, anomalías | **21 (escrito)** |
| 5. Redes neuronales y aprendizaje profundo | Neurona, activaciones, MLP, pérdida, retropropagación, SGD y Adam, sobreajuste, dropout, parada temprana; Keras con Breast Cancer; comparación con logística y Random Forest | **22 (escrito)** |
| 6. MLOps | Ciclo de vida, roles, versionado y registro, MLflow (experimentos y parrilla de hiperparámetros con California Housing), empaquetado con FastAPI/Flask, monitoreo | **24 (escrito)** |
| 7. Modelos explicables | Interpretabilidad global y local, LIME, SHAP (force, waterfall, beeswarm), permutación, PDP, sensibilidad; caso de clínica oncológica con Breast Cancer | **25 (escrito)** |
| 8. Aplicaciones sectoriales y comunicación ejecutiva | Retail, salud, finanzas y manufactura; transacciones atípicas; caso ServiCore B2B (churn): de la probabilidad a prioridades de atención y visualización ejecutiva | **26 (escrito)** |

## 3. Trabajos previos (conversaciones)

| Material | Qué contiene | Capítulos |
|---|---|---|
| Presentaciones Tecmilenio Temas 1, 2, 3, 4 y 7 (estilo CLARA) | CRISP-DM + ágil, integración y VIF (con nota sobre fuga de información), ensambles TelcoMax, clustering RetailMax, IA generativa | 2, 3, 12, 20, 21 |
| Práctica NovaCredit (notebook + Word) | Preparación de datos de crédito: faltantes MNAR, imputación por segmento, IQR, winsorización, codificación ordinal y one-hot | 10, 11, 14 |
| Clase de regresión CIC (notebook, 11 ejercicios a mano) | MCO, descenso de gradiente, logística, Poisson/BN, Moran, GWR, validación espacial | 19, 27 |
| California Housing (CIC) | EDA, ingeniería de características, pipeline, validación cruzada, comparación de modelos | 7, 14, 19 |
| Bagging y boosting (práctica 2 h, California Housing) | Árbol 0.595, bagging 0.802, RF 0.809, GB 0.806, MLP 0.785 (R² en CV) | 20 |
| Clustering Breast Cancer Wisconsin | K-Means (pureza 91 %), Ward, DBSCAN, K=3, exportación a Excel | 21 |
| Iris con árboles de decisión | Duplicados, IQR, árbol, métricas | 11, 24 |
| Tesis, artículos y trabajos terminales | Ciencia de datos espaciales y COVID-19, SEIRD, islas de calor, avalúo inmobiliario, socavones, Metro CDMX | 27, 28 (casos) |

## 4. Decisiones editoriales

- El libro sigue la secuencia del curso del CIC (Unidades 1–4 + proyecto final), que corresponde a los capítulos 1–4 de Han, Kamber y Pei.
- Los algoritmos se presentan desde la óptica del proyecto; su desarrollo matemático completo está en *Machine Learning con Python*.
- Los datos de ejemplo son simulados o abiertos (datos.gob.mx, INEGI, SINAICA, DGE, datos CDMX) y se declara cuando son simulados.
- Estructura, estilo y flujo de compilación iguales a MachineLearning-Lab-MX.

## 5. Adaptaciones al integrar los temas 4 a 8

- Tema 5: TensorFlow no se ejecuta en el entorno de compilación; los resultados del capítulo 22 se obtuvieron con `MLPClassifier` de scikit-learn y la versión en Keras se incluye como código para Colab.
- Tema 6: `fetch_california_housing` requiere descarga; el capítulo 24 usa el conjunto `diabetes`, incluido en scikit-learn. Se agregó el monitoreo de deriva con PSI y prueba KS.
- Tema 8: el caso de abandono se reconstruyó con datos simulados y se añadió el caso de negocio (beneficio, costo y retorno).
- Se agregó el capítulo 22 al índice, que pasa de 28 a 29 capítulos.
- Capítulo 5 (escrito): sigue las diapositivas 41 a 48 del curso del CIC (escalas, objetos, datos, tipos cualitativos y cuantitativos) y las diapositivas 3 a 24 y 81 del capítulo 2 de Tan *et al.* (*Introduction to Data Mining*, 2.ª ed.): atributos y valores, escalas de Stevens, transformaciones permitidas, atributos asimétricos, críticas a la clasificación, características y tipos de conjuntos de datos, maldición de la dimensionalidad. Las diapositivas 25 a 61 (calidad, similitud, entropía) y 62 a 87 (preprocesamiento) de Tan alimentarán los capítulos 8 a 14.
- Capítulos 6 a 8 (escritos): siguen las diapositivas 49 a 76 del curso del CIC y usan como hilo los ocho estudiantes de los ejercicios 2.1.1 a 2.4.3 y el mini-reto integrador. El capítulo 8 reproduce y verifica los ejemplos numéricos de las diapositivas 31 a 61 de Tan *et al.* (Minkowski, Mahalanobis, SMC/Jaccard, coseno, correlación, entropía, información mutua y similitud combinada).
- Capítulos 9 a 14 (escritos): siguen las diapositivas 77 a 113 del curso del CIC (pipeline, MCAR/MAR/MNAR, eliminación e imputación, ejemplo de KNN a mano, IQR, z-score, Mahalanobis, Isolation Forest, hashing y llaves primarias, integración, reducción, transformación, discretización e impacto en modelos) y las diapositivas 25 a 30 y 62 a 87 de Tan *et al.* (calidad de datos, agregación, muestreo, discretización, transformación, PCA y selección de atributos). Integran también la práctica NovaCredit (imputación, IQR, winsorización, codificación).
- Capítulos 15 a 18 (escritos): siguen las diapositivas 114 a 146 del curso del CIC (definición de Inmon, OLTP frente a OLAP con el ejemplo de encuestas de un centro de atención, ventajas, modelo dimensional, arquitectura multinivel, retícula de cuboides, slice, dice, drill-down, roll-up, pivot y drill-across, diseño en cuatro pasos, ETL con SSIS y procedimientos almacenados, cargas completa e incremental, SCD tipo 1 y 2, generalización). El caso es un centro de atención simulado implementado en DuckDB.

## 8. Versión 1.0: capítulos 19, 20, 23, 27, 28 y 29

- Capítulo 19: flujo de modelado supervisado con `diabetes` y `breast_cancer` (incluidos en scikit-learn).
- Capítulo 20: tema 3 (ensambles); el caso de abandono de telecomunicaciones se simuló con nombre genérico. La regresión logística resulta competitiva porque la simulación es casi lineal: se usa como lección.
- Capítulo 23: tema 2 (texto e imágenes); reseñas simuladas en español y dígitos de scikit-learn.
- Capítulo 27: ciencia de datos espaciales con GeoPandas: haversine, UTM 14N, unión espacial, Moran global, LISA y validación por bloques sobre una ciudad simulada.
- Capítulo 28: proyecto final Iris (diapositivas 147 a 163 del curso del CIC). La aplicación está en `codigo/apps/iris.py` y se prueba con `streamlit.testing`.
- Capítulo 29: guía del proyecto integrador, rúbrica y ejemplo de inasistencias a citas médicas (datos simulados).
