# %% [md] Aplicaciones de datos con Streamlit: el proyecto Iris
# %% [md] ## 1. Conocer los datos
# %% datos
import pandas as pd
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={"sepal length (cm)": "largo_sepalo", "sepal width (cm)": "ancho_sepalo",
                                "petal length (cm)": "largo_petalo", "petal width (cm)": "ancho_petalo"})
df["especie"] = df.target.map(dict(enumerate(iris.target_names))); df = df.drop(columns="target")
print(df.shape); print(df.especie.value_counts().to_string())
print(df.groupby("especie").mean().round(2).to_string())
# %% correlacion
print(df.drop(columns="especie").corr().round(2).to_string())
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
col = {"setosa": "#0F4C5C", "versicolor": "#C8893A", "virginica": "#B03A2E"}
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
for e, g in df.groupby("especie"):
    axs[0].scatter(g.largo_petalo, g.ancho_petalo, s=12, color=col[e], label=e, alpha=0.8)
    axs[1].scatter(g.largo_sepalo, g.ancho_sepalo, s=12, color=col[e], label=e, alpha=0.8)
axs[0].set_xlabel("largo del pétalo (cm)"); axs[0].set_ylabel("ancho del pétalo (cm)")
axs[1].set_xlabel("largo del sépalo (cm)"); axs[1].set_ylabel("ancho del sépalo (cm)")
axs[0].legend(frameon=False, fontsize=8)
for a in axs: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + "f28_iris.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 2. Un modelo sencillo
# %% modelo
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
X, y = df.drop(columns="especie"), df.especie
for nombre, m in [("base", DummyClassifier()), ("árbol (prof. 2)", DecisionTreeClassifier(max_depth=2, random_state=0)),
                  ("logística", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))]:
    print(f"{nombre:16s} exactitud (VC 5) = {cross_val_score(m, X, y, cv=5).mean():.3f}")
print(export_text(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y), feature_names=list(X.columns)))
# %% [md] ## 3. Probar la aplicación sin navegador
# %% prueba_app
from pathlib import Path
from streamlit.testing.v1 import AppTest
app = Path("../apps/iris.py").resolve()
at = AppTest.from_file(str(app), default_timeout=60).run()
print("Título:", at.title[0].value)
print("Métricas:", [(m.label, m.value) for m in at.metric])
at.sidebar.multiselect[0].set_value(["setosa", "virginica"]).run()
print("Flores tras filtrar:", at.metric[0].value)
for s, v in zip(at.slider, [6.5, 3.0, 5.5, 2.0]): s.set_value(v)
at.run()
print(at.success[0].value)
print("Errores:", len(at.exception))
# %% [md] ## Ejercicio
Agregue a la aplicación una pestaña con la matriz de confusión del modelo en validación cruzada.
