# %% [md] Datos faltantes e imputación
# %% [md] ## 1. Imputación KNN a mano (ejemplo del curso)
# %% knn_mano
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

ej = pd.DataFrame({"edad": [25, 30, 35, 40], "ingreso": [50, 60, 65, np.nan]}, index=list("ABCD"))
print(pd.DataFrame(KNNImputer(n_neighbors=2).fit_transform(ej), index=ej.index, columns=ej.columns))
# %% [md] ## 2. Mecanismos de pérdida (datos simulados)
Dos mil pacientes con edad, índice de masa corporal (IMC) y glucosa en ayuno. La glucosa aumenta con la edad y el IMC.
# %% datos
rng = np.random.default_rng(10)
n = 2000
edad = rng.uniform(20, 80, n)
imc = rng.normal(27, 4, n)
glucosa = 60 + 0.5 * edad + 1.2 * imc + rng.normal(0, 10, n)
completo = pd.DataFrame({"edad": edad, "imc": imc, "glucosa": glucosa}).round(1)
print(completo.describe().loc[["mean", "std"]].round(2))
# %% mecanismos
def con_faltantes(prob):
    d = completo.copy()
    d.loc[rng.random(n) < prob, "glucosa"] = np.nan
    return d
p_mcar = np.full(n, 0.3)
p_mar = 1 / (1 + np.exp(-(completo.edad - 50) / 8))                 # depende de la edad (observada)
p_mnar = 1 / (1 + np.exp(-(completo.glucosa - 125) / 6))            # depende de la propia glucosa
escenarios = {"MCAR": con_faltantes(p_mcar), "MAR": con_faltantes(p_mar), "MNAR": con_faltantes(p_mnar)}
filas = [{"mecanismo": "sin faltantes", "% faltante": 0.0, "media observada": completo.glucosa.mean()}]
for k, d in escenarios.items():
    filas.append({"mecanismo": k, "% faltante": 100 * d.glucosa.isna().mean(),
                  "media observada": d.glucosa.mean()})
print(pd.DataFrame(filas).round(1).to_string(index=False))
# %% [md] ## 3. Comparación de métodos de imputación
# %% metodos
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

d = escenarios["MAR"]
faltan = d.glucosa.isna()
metodos = {
    "media": SimpleImputer(strategy="mean"),
    "mediana": SimpleImputer(strategy="median"),
    "KNN (k = 5)": KNNImputer(n_neighbors=5),
    "iterativa (regresión)": IterativeImputer(random_state=0),
}
esc = StandardScaler().fit(d)
filas = []
for nombre, imp in metodos.items():
    Z = imp.fit_transform(esc.transform(d))
    g = esc.inverse_transform(Z)[:, 2]
    filas.append({"método": nombre,
                  "RMSE en los imputados": np.sqrt(np.mean((g[faltan] - completo.glucosa[faltan]) ** 2)),
                  "media": g.mean(), "desv. estándar": g.std(ddof=1),
                  "corr. con edad": np.corrcoef(g, d.edad)[0, 1]})
filas.append({"método": "valores reales", "RMSE en los imputados": 0, "media": completo.glucosa.mean(),
              "desv. estándar": completo.glucosa.std(), "corr. con edad": np.corrcoef(completo.glucosa, d.edad)[0, 1]})
print(pd.DataFrame(filas).round(2).to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, AMB, GRI, ROJ = "#0F4C5C", "#C8893A", "#BBBBBB", "#B03A2E"
fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
for ax, (nombre, imp) in zip(ejes, [("Imputación con la media", metodos["media"]), ("Imputación iterativa", metodos["iterativa (regresión)"])]):
    g = esc.inverse_transform(imp.fit_transform(esc.transform(d)))[:, 2]
    ax.scatter(d.edad[~faltan], g[~faltan], s=4, color=GRI, label="observados")
    ax.scatter(d.edad[faltan], g[faltan], s=5, color=ROJ, label="imputados")
    ax.set_title(nombre); ax.set_xlabel("Edad"); ax.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Glucosa (mg/dL)"); ejes[0].legend(frameon=False, markerscale=3, fontsize=8)
fig.tight_layout(); fig.savefig(FIG + "f10_imputacion.pdf", bbox_inches="tight"); plt.close(fig)
# %% indicador
d2 = d.copy()
d2["glucosa_faltante"] = d2.glucosa.isna().astype(int)
d2["glucosa"] = d2.glucosa.fillna(d2.glucosa.median())
print(d2.groupby("glucosa_faltante")["edad"].mean().round(1).rename("edad media").to_string())
# %% [md] ## 4. Los ocho estudiantes (ejercicio 2.2.3)
# %% estudiantes
df = pd.DataFrame({"edad": [19, 22, 20, 21, 23, 20, 19, 24],
                   "promedio": [8.2, 7.5, 9.1, 6.8, 8.9, 7.0, 9.5, 8.0]})
df_nan = df.copy()
df_nan.loc[2, "promedio"] = np.nan
df_nan.loc[6, "edad"] = np.nan
print(df_nan.isna().sum().to_dict())
df_nan["edad"] = df_nan["edad"].fillna(df_nan["edad"].median())
df_nan["promedio"] = df_nan["promedio"].fillna(df_nan["promedio"].mean())
print(df_nan.loc[[2, 6]].round(2))
# %% [md] ## Ejercicio
Repita la comparación de métodos con el escenario MNAR. ¿Algún método recupera la media real de la glucosa?
