# Ciencia de Datos con Python

**Del dato a la decisión: exploración, preprocesamiento, bodegas de datos y modelos**

Daniel Jiménez Alcantar · Versión 0.1 · Diciembre de 2026

Libro y manual del alumno del curso *Introducción a la Ciencia de Datos* del Centro de Investigación en Computación (CIC) del IPN. Cada capítulo combina explicación conceptual, ejemplos resueltos a mano, código en Python ejecutado, interpretación de resultados y ejercicios.

## Apuntes en PDF

- 📘 [Libro completo](pdf/Ciencia_de_Datos_con_Python.pdf)
- [Capítulo 1. Introducción a la ciencia de datos](pdf/Capitulo_01_Introduccion_a_la_ciencia_de_datos.pdf)
- [Respuestas de los ejercicios a mano](pdf/Respuestas_ejercicios.pdf)

GitHub muestra los PDF en el navegador y permite descargarlos.

## Contenido

| Cap. | Tema | Unidad CIC | Estado | Notebook |
|---|---|---|---|---|
| | **Parte I. Fundamentos de la ciencia de datos** | | | |
| 1 | Introducción a la ciencia de datos | U1 | ✅ | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/CienciaDatos-Lab-MX/blob/main/notebooks/01_introduccion_a_la_ciencia_de_datos.ipynb) |
| 2 | Metodologías: CRISP-DM, ASUM-DM y marcos ágiles | U1 | Plan | |
| 3 | Del problema a la pregunta analítica: indicadores, experimentos y ética | | Plan | |
| 4 | Python para ciencia de datos: entorno, NumPy y pandas | | Plan | |
| | **Parte II. Conociendo los datos** | | | |
| 5 | Objetos, atributos y tipos de datos | U2 | Plan | |
| 6 | Estadística descriptiva | U2 | Plan | |
| 7 | Visualización de datos | U2 | Plan | |
| 8 | Medidas de similitud y distancia | U2 | Plan | |
| | **Parte III. Preprocesamiento de datos** | | | |
| 9 | Calidad de datos y panorama del preprocesamiento | U3 | Plan | |
| 10 | Datos faltantes e imputación | U3 | Plan | |
| 11 | Valores atípicos y registros duplicados | U3 | Plan | |
| 12 | Integración de datos de múltiples fuentes | U3 | Plan | |
| 13 | Reducción de datos | U3 | Plan | |
| 14 | Transformación, discretización y pipelines | U3 | Plan | |
| | **Parte IV. Bodegas de datos y análisis multidimensional** | | | |
| 15 | Bodegas de datos: conceptos y arquitectura | U4 | Plan | |
| 16 | Modelado multidimensional y cubos de datos | U4 | Plan | |
| 17 | Operaciones OLAP | U4 | Plan | |
| 18 | Diseño e implementación: ETL y tipos de carga | U4 | Plan | |
| | **Parte V. Del dato al modelo** | | | |
| 19 | Modelado predictivo en un proyecto de ciencia de datos | | Plan | |
| 20 | Ensambles y optimización supervisada | | Plan | |
| 21 | Segmentación y detección de patrones | | Plan | |
| 22 | Datos no estructurados: texto e imágenes | | Plan | |
| | **Parte VI. Del modelo a la decisión** | | | |
| 23 | Comunicación y narrativa con datos | | Plan | |
| 24 | Aplicaciones de datos con Streamlit | Proyecto | Plan | |
| 25 | MLOps: ciclo de vida de los modelos | | Plan | |
| 26 | Modelos explicables y ética de datos | | Plan | |
| 27 | Ciencia de datos espaciales | | Plan | |
| 28 | Proyecto integrador | Proyecto | Plan | |

El inventario del material de origen y su mapa hacia los capítulos está en [`docs/material_recuperado.md`](docs/material_recuperado.md).

## Estructura del repositorio

```
libro/      Fuente LaTeX (main.tex, un archivo por capítulo, figuras y listados de código)
notebooks/  Notebooks ejecutados, uno por capítulo
codigo/     Código de cada capítulo y scripts que generan listados, notebooks, figuras y PDF
pdf/        Libro completo y un PDF por capítulo
docs/       Inventario del material de origen y decisiones editoriales
```

## Cómo reproducir

```bash
pip install -r requirements.txt
python codigo/build_nb.py          # ejecuta los capítulos y regenera listados y notebooks
python codigo/figs.py              # regenera las figuras
cd libro && latexmk -pdf main.tex  # compila el libro (pdfLaTeX)
```

En Overleaf basta con subir la carpeta `libro/` y compilar `main.tex` con pdfLaTeX. Cada vez que se sube un cambio a `libro/`, la acción *Compilar libro* genera el PDF, lo divide por capítulos y actualiza la carpeta `pdf/`.

## Libros de la colección

- [Machine Learning con Python](https://github.com/djimenezapp/MachineLearning-Lab-MX)
- [Series de Tiempo con Python](https://github.com/djimenezapp/SeriesTiempo-Lab-MX)

## Licencia

- **Texto, figuras y ejercicios:** [CC BY-NC-SA 4.0](LICENSE-CC-BY-NC-SA.md).
- **Código** (`codigo/`, `notebooks/` y los listados de `libro/codigo/`): [MIT](LICENSE).

## Cómo citar

> Jiménez Alcantar, D. (2026). *Ciencia de Datos con Python: del dato a la decisión* (versión 0.1). https://github.com/djimenezapp/CienciaDatos-Lab-MX

Comentarios y correcciones: abra un *issue* en este repositorio.
