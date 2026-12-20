# %% [md] Reducción de datos
# %% [md] ## 1. Datos con atributos redundantes e irrelevantes (simulados)
Precio de 600 departamentos con 12 atributos; algunos repiten información y otros son ruido.
# %% datos
import numpy as np
import pandas as pd

rng = np.random.default_rng(13)
n = 600
m2 = rng.uniform(40, 160, n)
recamaras = np.clip(np.round(m2 / 40 + rng.normal(0, 0.5, n)), 1, 4)
banos = np.clip(np.round(recamaras / 2 + rng.normal(0.3, 0.4, n)), 1, 3)
antig = rng.uniform(0, 50, n)
dist_metro = rng.gamma(2, 0.6, n)
X = pd.DataFrame({
    "m2": m2, "pies2": m2 * 10.764 + rng.normal(0, 5, n),             # redundante con m2
    "recamaras": recamaras, "banos": banos, "antiguedad": antig,
    "anio_construccion": 2026 - antig,                                  # redundante con antigüedad
    "dist_metro_km": dist_metro,
    "piso": rng.integers(0, 15, n), "folio": np.arange(n),             # piso: poco relevante; folio: irrelevante
    "ruido_1": rng.normal(size=n), "ruido_2": rng.normal(size=n), "ruido_3": rng.normal(size=n),
})
precio = (25 * m2 + 150 * banos - 18 * antig - 300 * dist_metro + 8 * X.piso
          + rng.normal(0, 400, n)) / 1000                                 # millones de pesos
print(X.shape)
# %% correlacion
C = X.corr().abs()
pares = (C.where(np.triu(np.ones(C.shape, bool), 1)).stack()
           .sort_values(ascending=False))
print(pares[pares > 0.8].round(3))
# %% vif
from sklearn.linear_model import LinearRegression
def vif(df):
    res = {}
    for c in df.columns:
        otras = df.drop(columns=c)
        r2 = LinearRegression().fit(otras, df[c]).score(otras, df[c])
        res[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(res)
cols = ["m2", "pies2", "recamaras", "banos", "antiguedad", "dist_metro_km", "piso"]
print("VIF con m2 y pies2:\n", vif(X[cols]).round(1).to_string())
print("VIF sin pies2:\n", vif(X[[c for c in cols if c != "pies2"]]).round(1).to_string())
# %% [md] ## 2. Selección por relevancia
# %% relevancia
from sklearn.feature_selection import mutual_info_regression
candidatas = X.drop(columns=["pies2", "anio_construccion"])
mi = pd.Series(mutual_info_regression(candidatas, precio, random_state=0), index=candidatas.columns)
print(mi.sort_values(ascending=False).round(3).to_string())
# %% comparacion
from sklearn.model_selection import cross_val_score
seleccion = mi[mi > 0.02].index.tolist()
for nombre, cols_ in [("12 atributos", X.columns.tolist()), (f"{len(seleccion)} seleccionados", seleccion)]:
    r2 = cross_val_score(LinearRegression(), X[cols_], precio, cv=5, scoring="r2")
    print(f"{nombre:16s} R² validación cruzada = {r2.mean():.3f}")
print("Seleccionados:", seleccion)
# %% lasso
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(candidatas, precio)
coef = pd.Series(lasso[-1].coef_, index=candidatas.columns)
print(coef.round(3).to_string())
elegidas = coef[coef.abs() > 1e-3].index.tolist()
r2 = cross_val_score(LinearRegression(), X[elegidas], precio, cv=5, scoring="r2")
print(f"{len(elegidas)} atributos elegidos por Lasso: R² validación cruzada = {r2.mean():.3f}")
# %% [md] ## 3. Análisis de componentes principales
# %% pca_mano
S = np.array([[2.0, 1.0], [1.0, 2.0]])
valores, vectores = np.linalg.eigh(S)
print("Valores propios:", valores, "  proporción:", (valores / valores.sum()).round(2))
print("Vectores propios (columnas):\n", vectores.round(3))
# %% pca
from sklearn.decomposition import PCA
Z = StandardScaler().fit_transform(candidatas.drop(columns="folio"))
pca = PCA().fit(Z)
acum = np.cumsum(pca.explained_variance_ratio_)
print("Varianza explicada acumulada:", acum.round(3))
print("Componentes para 80 %:", int(np.argmax(acum >= 0.8)) + 1, "de", Z.shape[1])
# %% [md] ## 4. Muestreo
# %% muestreo
from sklearn.model_selection import train_test_split
clase = pd.Series(np.where(rng.random(10000) < 0.02, "fraude", "normal"))
filas = []
for semilla in range(200):
    a, _ = train_test_split(clase, train_size=500, random_state=semilla)
    e, _ = train_test_split(clase, train_size=500, random_state=semilla, stratify=clase)
    filas.append({"simple": (a == "fraude").sum(), "estratificado": (e == "fraude").sum()})
f = pd.DataFrame(filas)
print("Fraudes en muestras de 500 (200 repeticiones):")
print(f.describe().loc[["mean", "std", "min", "max"]].round(1))
# %% grupos
from math import comb
def p_todos(k, m):            # probabilidad de ver los k grupos (iguales) en m extracciones
    return sum((-1) ** j * comb(k, j) * ((k - j) / k) ** m for j in range(k + 1))
for m in [10, 20, 30, 40, 60]:
    print(f"muestra de {m:2d}: P(los 10 grupos representados) = {p_todos(10, m):.3f}")
# %% [md] ## 5. Agregación
# %% agregacion
dias = pd.date_range("2016-01-01", "2025-12-31", freq="D")
t = np.arange(len(dias))
temp = 17 + 4 * np.sin(2 * np.pi * (t - 100) / 365.25) + rng.normal(0, 2.5, len(dias))
serie = pd.Series(temp, index=dias)
for nombre, s in [("diaria", serie), ("mensual", serie.resample("MS").mean()), ("anual", serie.resample("YS").mean())]:
    print(f"{nombre:8s} n = {len(s):5d}   desviación estándar = {s.std():.2f} °C")
# %% [md] ## Ejercicio
Quite `m2` en lugar de `pies2` y vuelva a calcular el VIF. ¿Cambia la conclusión?
