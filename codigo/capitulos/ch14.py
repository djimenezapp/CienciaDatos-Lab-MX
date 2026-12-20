# %% [md] Transformación, discretización y pipelines
# %% [md] ## 1. Escalamiento
# %% escalas
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

x = np.array([[2.0], [4.0], [6.0], [8.0], [10.0], [50.0]])
tabla = pd.DataFrame({"original": x.ravel(),
                      "min-max": MinMaxScaler().fit_transform(x).ravel(),
                      "estándar (z)": StandardScaler().fit_transform(x).ravel(),
                      "robusto": RobustScaler().fit_transform(x).ravel()})
print(tabla.round(3).to_string(index=False))
# %% impacto
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
Xw, yw = load_wine(return_X_y=True)
print("Rango de los 13 atributos: de", Xw.std(0).min().round(2), "a", Xw.std(0).max().round(1), "(desv. estándar)")
for nombre, m in [("KNN sin escalar", KNeighborsClassifier()),
                  ("KNN escalado", make_pipeline(StandardScaler(), KNeighborsClassifier())),
                  ("Árbol sin escalar", DecisionTreeClassifier(random_state=0)),
                  ("Árbol escalado", make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)))]:
    print(f"{nombre:18s} exactitud = {cross_val_score(m, Xw, yw, cv=5).mean():.3f}")
# %% [md] ## 2. Transformaciones para reducir la asimetría
# %% log
from scipy import stats
rng = np.random.default_rng(14)
ingreso = rng.lognormal(9.7, 0.6, 2000)
bc, lam = stats.boxcox(ingreso)
print(f"Asimetría original: {stats.skew(ingreso):.2f}   log: {stats.skew(np.log(ingreso)):.2f}   "
      f"Box-Cox (λ = {lam:.3f}): {stats.skew(bc):.2f}")
# %% [md] ## 3. Codificación de atributos categóricos
# %% codificacion
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
d = pd.DataFrame({"carrera": ["ISC", "IIA", "LCD", "ISC"],
                  "nivel": ["bajo", "alto", "medio", "medio"]})
oh = OneHotEncoder(sparse_output=False).fit(d[["carrera"]])
print(pd.DataFrame(oh.transform(d[["carrera"]]), columns=oh.get_feature_names_out()))
oe = OrdinalEncoder(categories=[["bajo", "medio", "alto"]])
print("nivel ->", oe.fit_transform(d[["nivel"]]).ravel())
print("Orden alfabético (incorrecto):", sorted(d["nivel"].unique()))
# %% [md] ## 4. Discretización
# %% discretizacion
from sklearn.preprocessing import KBinsDiscretizer
grupos = np.concatenate([rng.normal(c, 0.6, 60) for c in (2, 6, 10, 14)] + [np.array([25.0, 27.0])])
filas = {}
for estrategia, nombre in [("uniform", "ancho igual"), ("quantile", "frecuencia igual"), ("kmeans", "k-means")]:
    kb = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy=estrategia, quantile_method="averaged_inverted_cdf"
                          if estrategia == "quantile" else "linear").fit(grupos.reshape(-1, 1))
    etiquetas = kb.transform(grupos.reshape(-1, 1)).ravel()
    filas[nombre] = {"cortes": np.round(kb.bin_edges_[0][1:-1], 1).tolist(),
                     "objetos por intervalo": np.bincount(etiquetas.astype(int), minlength=4).tolist()}
print(pd.DataFrame(filas).T.to_string())
# %% dominio
edades = pd.Series([15, 22, 37, 45, 61, 70, 84])
print(pd.cut(edades, bins=[0, 17, 29, 59, 120], labels=["menor", "joven", "adulto", "adulto mayor"]).tolist())
# %% [md] ## 5. Pipelines y fuga de información
# %% fuga
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
X_ruido = rng.normal(size=(100, 5000))
y_azar = rng.integers(0, 2, 100)
mal = SelectKBest(f_classif, k=20).fit_transform(X_ruido, y_azar)           # selecciona con TODOS los datos
print("Selección antes de validar: exactitud =",
      cross_val_score(LogisticRegression(max_iter=1000), mal, y_azar, cv=5).mean().round(3))
bien = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
print("Selección dentro del pipeline: exactitud =", cross_val_score(bien, X_ruido, y_azar, cv=5).mean().round(3))
# %% pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
n = 300
alumnos = pd.DataFrame({
    "horas_estudio": rng.gamma(4, 2.5, n).round(1),
    "ingreso": rng.lognormal(9.7, 0.6, n).round(-2),
    "carrera": rng.choice(["ISC", "IIA", "LCD"], n),
    "turno": rng.choice(["matutino", "vespertino"], n),
})
aprobo = (6.2 + 0.18 * alumnos.horas_estudio + rng.normal(0, 0.6, n) >= 7.5).astype(int)
alumnos.loc[rng.choice(n, 20, replace=False), "horas_estudio"] = np.nan
alumnos.loc[rng.choice(n, 10, replace=False), "carrera"] = np.nan
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["horas_estudio", "ingreso"]),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
     ["carrera", "turno"]),
])
modelo = make_pipeline(prep, LogisticRegression(max_iter=1000))
print("Exactitud (validación cruzada):", cross_val_score(modelo, alumnos, aprobo, cv=5).mean().round(3))
modelo.fit(alumnos, aprobo)
print("Atributos después del preprocesamiento:", list(modelo[0].get_feature_names_out()))
# %% [md] ## Ejercicio
Agregue al `ColumnTransformer` una transformación logarítmica del ingreso con `FunctionTransformer(np.log)`. ¿Cambia la exactitud?
