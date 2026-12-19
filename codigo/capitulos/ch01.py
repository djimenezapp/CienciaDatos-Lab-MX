# %% [md] Introducción a la ciencia de datos
# %% [md] ## 1. Del dato al conocimiento
Simulamos un mes de promedios diarios de PM2.5 en cinco zonas de una ciudad. Los datos son ficticios: sirven para practicar el recorrido datos → información → conocimiento.
# %% datos
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
zonas = ["Norte", "Centro", "Oriente", "Sur", "Poniente"]
nivel = {"Norte": 27, "Centro": 24, "Oriente": 30, "Sur": 19, "Poniente": 21}
fechas = pd.date_range("2026-01-01", periods=31, freq="D")
filas = []
for z in zonas:
    valores = rng.gamma(shape=9, scale=nivel[z] / 9, size=len(fechas))
    for f, v in zip(fechas, valores):
        filas.append({"fecha": f, "zona": z, "pm25": round(v, 1)})
df = pd.DataFrame(filas)
df.loc[rng.choice(len(df), 6, replace=False), "pm25"] = np.nan   # días sin medición
print(df.shape)
print(df.head(4))
print("Valores faltantes:", df["pm25"].isna().sum())
# %% info
UMBRAL = 25   # µg/m³, promedio de 24 h (etapa más estricta de la NOM-025-SSA1-2021)
resumen = (df.groupby("zona")["pm25"]
             .agg(dias_medidos="count", promedio="mean", maximo="max")
             .round(1))
resumen["dias_sobre_umbral"] = df[df["pm25"] > UMBRAL].groupby("zona").size()
resumen["pct_sobre_umbral"] = (100 * resumen["dias_sobre_umbral"]
                               / resumen["dias_medidos"]).round(1)
print(resumen.sort_values("pct_sobre_umbral", ascending=False))
# %% conocimiento
peor = resumen["pct_sobre_umbral"].idxmax()
mejor = resumen["pct_sobre_umbral"].idxmin()
print(f"Zona con más días sobre el umbral: {peor} "
      f"({resumen.loc[peor, 'pct_sobre_umbral']} %)")
print(f"Zona con menos días sobre el umbral: {mejor} "
      f"({resumen.loc[mejor, 'pct_sobre_umbral']} %)")
semana = df.assign(dia=df["fecha"].dt.day_name()).groupby("dia")["pm25"].mean()
print("Diferencia entre el día de la semana más alto y el más bajo:",
      round(semana.max() - semana.min(), 1), "µg/m³")
# %% [md] ## 2. Los resúmenes no cuentan toda la historia
El cuarteto de Anscombe (1973) reúne cuatro conjuntos con estadísticos casi idénticos y formas muy distintas.
# %% anscombe
x123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
anscombe = {
    "I":   (x123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II":  (x123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (x123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV":  ([8] * 7 + [19] + [8] * 3,
            [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}
tabla = []
for nombre, (x, y) in anscombe.items():
    x, y = np.array(x, float), np.array(y)
    b1, b0 = np.polyfit(x, y, 1)
    tabla.append({"conjunto": nombre, "media_x": x.mean(), "media_y": y.mean(),
                  "var_y": y.var(ddof=1), "r": np.corrcoef(x, y)[0, 1],
                  "recta": f"y = {b0:.2f} + {b1:.3f}x"})
print(pd.DataFrame(tabla).round(2).to_string(index=False))
# %% [nb]
import matplotlib.pyplot as plt
fig, ejes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
for ax, (nombre, (x, y)) in zip(ejes, anscombe.items()):
    ax.scatter(x, y)
    xs = np.linspace(3, 20, 2)
    b1, b0 = np.polyfit(x, y, 1)
    ax.plot(xs, b0 + b1 * xs, color="gray")
    ax.set_title(f"Conjunto {nombre}")
plt.tight_layout(); plt.show()
# %% [md] ## 3. Trabajar con datos a escala
Medimos cuánta memoria ocupa una tabla de un millón de registros y cómo se reduce al elegir tipos de dato adecuados.
# %% escala
n = 1_000_000
grande = pd.DataFrame({
    "id": np.arange(n, dtype="int64"),
    "zona": rng.choice(zonas, n),
    "pm25": rng.gamma(9, 3, n),
    "hora": rng.integers(0, 24, n),
})
mb = lambda d: d.memory_usage(deep=True).sum() / 1e6
print(f"Original:   {mb(grande):6.1f} MB")
compacta = grande.astype({"id": "int32", "zona": "category",
                          "pm25": "float32", "hora": "int8"})
print(f"Optimizada: {mb(compacta):6.1f} MB")
print(f"Reducción:  {100 * (1 - mb(compacta) / mb(grande)):.1f} %")
# %% [md] ## 4. Datos semiestructurados
Un registro en JSON puede tener campos anidados. `json_normalize` lo convierte en una tabla.
# %% json
registros = [
    {"estacion": "E01", "fecha": "2026-01-05",
     "medicion": {"pm25": 31.2, "pm10": 58.0}, "alertas": ["PM2.5"]},
    {"estacion": "E02", "fecha": "2026-01-05",
     "medicion": {"pm25": 18.7, "pm10": 40.5}, "alertas": []},
]
plano = pd.json_normalize(registros)
plano["num_alertas"] = plano["alertas"].str.len()
print(plano.drop(columns="alertas"))
# %% [md] ## Ejercicio
Cambie `UMBRAL` a 33 (etapa intermedia de la norma) y a 15 (directriz de la OMS). ¿Cómo cambia el orden de las zonas?
