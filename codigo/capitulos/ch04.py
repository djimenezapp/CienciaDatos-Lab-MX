# %% [md] Python para ciencia de datos: entorno, NumPy y pandas
# %% versiones
import sys, numpy as np, pandas as pd, matplotlib, sklearn
print("Python", sys.version.split()[0], "| NumPy", np.__version__, "| pandas", pd.__version__,
      "| matplotlib", matplotlib.__version__, "| scikit-learn", sklearn.__version__)
# %% [md] ## 1. NumPy: arreglos y operaciones vectorizadas
# %% numpy
temp_c = np.array([18.5, 21.0, 24.3, 19.8, 16.2])
print("En Fahrenheit:", temp_c * 9 / 5 + 32)
print("Media:", temp_c.mean(), " máx:", temp_c.max(), " días > 20 °C:", (temp_c > 20).sum())
M = np.arange(6).reshape(2, 3)
print(M, M.shape)
print("M + [10, 20, 30] =\n", M + np.array([10, 20, 30]))
print("Suma por columna:", M.sum(axis=0), "  por fila:", M.sum(axis=1))
# %% [md] ## 2. Práctica 1. Datos frente a información
# %% practica1
ventas = pd.DataFrame({
    "sucursal": ["Centro", "Norte", "Centro", "Sur", "Norte", "Sur", "Centro"],
    "producto": ["café", "té", "café", "café", "pan", "té", "pan"],
    "unidades": ["12", "7", None, "9", "15", "4", "10"],
    "precio": [45.0, 38.0, 45.0, 45.0, 22.0, None, 22.0],
})
print(ventas.dtypes.astype(str).to_dict())
ventas["unidades"] = pd.to_numeric(ventas["unidades"])
ventas["precio"] = ventas["precio"].fillna(ventas.groupby("producto")["precio"].transform("median"))
ventas = ventas.dropna(subset=["unidades"])
ventas["importe"] = ventas["unidades"] * ventas["precio"]
print(ventas)
print(ventas.groupby("sucursal")["importe"].agg(["count", "sum", "mean"]).round(1))
# %% [md] ## 3. Práctica 2. Carga de datos desde CSV y fechas
# %% practica2
import io
rng = np.random.default_rng(4)
fechas = pd.date_range("2026-01-01", "2026-03-31", freq="D")
filas = [f"{f:%d/%m/%Y},{e},{int(b * (0.55 if f.dayofweek >= 5 else 1) * rng.normal(1, 0.08))}"
         for f in fechas for e, b in [("Pantitlán", 120000), ("Zócalo", 60000), ("Indios Verdes", 90000)]]
texto_csv = "fecha,estacion,afluencia\n" + "\n".join(filas)
print(texto_csv[:120], "...")
af = pd.read_csv(io.StringIO(texto_csv))
af["fecha"] = pd.to_datetime(af["fecha"], format="%d/%m/%Y")
af["dia"] = af["fecha"].dt.dayofweek.map(dict(enumerate(["lun", "mar", "mié", "jue", "vie", "sáb", "dom"])))
print(af.dtypes.astype(str).to_dict())
print(af.groupby("estacion")["afluencia"].agg(["mean", "min", "max"]).round(0))
print(af.pivot_table(index="estacion", columns="dia", values="afluencia", aggfunc="mean")
        [["lun", "mié", "vie", "sáb", "dom"]].round(-2))
# %% [md] ## 4. Práctica 3. Datos no estructurados: texto
# %% practica3
comentarios = pd.Series([
    "El tren tardó mucho en llegar, más de 15 minutos",
    "Muy limpia la estación, buen servicio",
    "Otra vez retraso en la línea, llegué tarde al trabajo",
    "Las escaleras eléctricas no funcionan",
    "Buen servicio pero mucho retraso en hora pico",
])
limpio = comentarios.str.lower().str.replace(r"[^a-záéíóúüñ0-9\s]", "", regex=True)   # \w no incluye acentos aquí
atributos = pd.DataFrame({
    "palabras": limpio.str.split().str.len(),
    "menciona_retraso": limpio.str.contains("retraso|tardó|tarde"),
    "menciona_servicio": limpio.str.contains("servicio"),
    "tiene_numero": comentarios.str.contains(r"\d"),
})
print(atributos)
from collections import Counter
vacias = {"el", "la", "en", "de", "al", "muy", "más", "pero", "las", "no", "otra", "vez", "y"}
print(Counter(p for t in limpio for p in t.split() if p not in vacias).most_common(5))
# %% [md] ## 5. Práctica 4. Visualización
# %% practica4
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 2.8))
for e, d in af.groupby("estacion"):
    ax.plot(d["fecha"], d["afluencia"] / 1000, label=e, lw=1)
ax.set_ylabel("Afluencia (miles)"); ax.legend(frameon=False, ncol=3, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
# %% [fig]
fig.savefig("../../libro/figuras/f04_afluencia.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 6. Práctica 5. Datos a escala
# %% practica5
import time
x = rng.random(1_000_000)
t0 = time.perf_counter(); s = 0.0
for v in x: s += v * v
t_ciclo = time.perf_counter() - t0
t0 = time.perf_counter(); s2 = np.sum(x * x); t_vec = time.perf_counter() - t0
print(f"Ciclo de Python: {t_ciclo:.3f} s   NumPy vectorizado: {t_vec:.4f} s   "
      f"(unas {t_ciclo / t_vec:,.0f} veces más rápido)")
grande = pd.DataFrame({"estacion": rng.integers(0, 195, 5_000_000), "afluencia": rng.integers(0, 500, 5_000_000)})
t0 = time.perf_counter(); r = grande.groupby("estacion")["afluencia"].sum(); t_g = time.perf_counter() - t0
print(f"groupby sobre 5 millones de filas: {t_g:.2f} s, {len(r)} estaciones")
# %% [md] ## 7. Práctica 6. Toma de decisiones con datos
# %% practica6
escenarios = pd.DataFrame({
    "escenario": ["actual", "+2 trenes", "+4 trenes"],
    "costo_diario": [0, 180_000, 360_000],
    "espera_min": [9.5, 7.0, 5.8],
})
pasajeros_pico = 250_000
escenarios["horas_ahorro"] = (escenarios.espera_min.iloc[0] - escenarios.espera_min) * pasajeros_pico / 60
escenarios["costo_hora"] = (escenarios.costo_diario / escenarios.horas_ahorro).replace(np.inf, np.nan)
escenarios["costo_hora_adicional"] = escenarios.costo_diario.diff() / escenarios.horas_ahorro.diff()
print(escenarios.round(1).to_string(index=False))
# %% [md] ## Ejercicio
Agregue a la práctica 2 una estación más y calcule qué día de la semana tiene la mayor afluencia promedio en cada estación.
