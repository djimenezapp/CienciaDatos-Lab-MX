# %% [md] Estadística descriptiva
# %% [md] ## 1. Los ocho estudiantes del curso
# %% estudiantes
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6, 7, 8],
    "edad": [19, 22, 20, 21, 23, 20, 19, 24],
    "promedio": [8.2, 7.5, 9.1, 6.8, 8.9, 7.0, 9.5, 8.0],
    "carrera": ["ISC", "ISC", "IIA", "ISC", "IIA", "IIA", "ISC", "ISC"],
    "becado": [True, False, True, False, True, False, True, False],
})
print(df[["edad", "promedio"]].describe().round(2))
# %% [md] ## 2. Media, mediana y valores atípicos (ejercicio 2.2.1)
# %% atipico
x = np.array([10, 12, 14, 15, 13, 11, 12, 14])
x2 = np.append(x, 120)
from scipy import stats
for nombre, v in [("sin atípico", x), ("con atípico", x2)]:
    print(f"{nombre:12s} media = {v.mean():6.2f}   mediana = {np.median(v):5.1f}   "
          f"media recortada 20 % = {stats.trim_mean(v, 0.2):5.2f}")
# %% [md] ## 3. Un conjunto más grande (simulado)
Trescientos estudiantes con edad, promedio, horas de estudio a la semana, ingreso familiar mensual, carrera y beca.
# %% simulados
rng = np.random.default_rng(6)
n = 300
carrera = rng.choice(["ISC", "IIA", "LCD"], n, p=[0.5, 0.3, 0.2])
horas = rng.gamma(4, 2.5, n).round(1)
alumnos = pd.DataFrame({
    "edad": rng.integers(18, 27, n),
    "horas_estudio": horas,
    "promedio": np.clip(6.2 + 0.18 * horas + rng.normal(0, 0.6, n), 5, 10).round(1),
    "ingreso": (rng.lognormal(9.7, 0.6, n) / 100).round() * 100,
    "carrera": carrera,
    "becado": rng.random(n) < 0.35,
})
alumnos.loc[rng.choice(n, 9, replace=False), "promedio"] = np.nan
print(alumnos.head())
print("Faltantes por columna:", alumnos.isna().sum().to_dict())
# %% resumen
num = alumnos[["edad", "horas_estudio", "promedio", "ingreso"]]
tabla = num.describe().T
tabla["IQR"] = tabla["75%"] - tabla["25%"]
tabla["CV %"] = 100 * tabla["std"] / tabla["mean"]
print(tabla[["count", "mean", "50%", "std", "IQR", "CV %"]].round(2))
# %% forma
print(pd.DataFrame({"asimetría": num.skew(), "curtosis": num.kurt()}).round(2))
print(f"Ingreso: media = {alumnos.ingreso.mean():,.0f}   mediana = {alumnos.ingreso.median():,.0f}")
mad = stats.median_abs_deviation(alumnos.ingreso, scale="normal")
print(f"Ingreso: desviación estándar = {alumnos.ingreso.std():,.0f}   MAD escalada = {mad:,.0f}")
# %% [md] ## 4. Variables categóricas
# %% categoricas
frec = alumnos.carrera.value_counts()
print(pd.DataFrame({"frecuencia": frec, "porcentaje": (100 * frec / n).round(1)}))
print(pd.crosstab(alumnos.carrera, alumnos.becado, normalize="index").round(3) * 100)
# %% [md] ## 5. Descripción por grupos (ejercicio 2.2.2)
# %% grupos
print(alumnos.groupby("carrera")["promedio"]
      .agg(["count", "mean", "median", "std", "min", "max"]).round(2))
# %% [md] ## 6. Dos variables: covarianza y correlación
# %% correlacion
par = alumnos[["horas_estudio", "promedio"]].dropna()
print("Covarianza:", round(par.cov().iloc[0, 1], 3))
print("Pearson:   ", round(par.corr().iloc[0, 1], 3))
print("Spearman:  ", round(par.corr(method="spearman").iloc[0, 1], 3))
# %% [md] ## Ejercicio
Rellene los promedios faltantes con la mediana de la carrera correspondiente (ejercicio 2.2.3) y compare el `describe()` antes y después.
