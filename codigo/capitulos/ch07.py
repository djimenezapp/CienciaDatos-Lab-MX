# %% [md] Visualización de datos
# %% [md] ## 1. Datos (los mismos 300 estudiantes simulados del capítulo 6)
# %% datos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
print(alumnos.shape)
PET, ACE, AMB, GRI = "#0F4C5C", "#5E8196", "#C8893A", "#BBBBBB"   # paleta del libro
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.prop_cycle": plt.cycler(color=[PET, AMB, ACE])})
# %% [fig]
FIG = "../../libro/figuras/"
# %% [md] ## 2. Distribución: histograma
# %% histograma
fig, ejes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=False)
for ax, b in zip(ejes, [5, 15, 60]):
    ax.hist(alumnos["horas_estudio"], bins=b, edgecolor="white")
    ax.set_title(f"{b} intervalos")
    ax.set_xlabel("Horas de estudio a la semana")
ejes[0].set_ylabel("Número de estudiantes")
fig.tight_layout()
# %% [fig]
fig.savefig(FIG + "f07_histogramas.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 3. Diagrama de caja
# %% caja
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3))
a.boxplot(alumnos["ingreso"] / 1000, vert=False, widths=0.5)
a.set_xlabel("Ingreso familiar mensual (miles de pesos)"); a.set_yticks([])
grupos = [alumnos.loc[alumnos.carrera == c, "promedio"].dropna() for c in ["ISC", "IIA", "LCD"]]
b.boxplot(grupos, tick_labels=["ISC", "IIA", "LCD"], widths=0.5)
b.set_ylabel("Promedio")
fig.tight_layout()
q1, q3 = alumnos["ingreso"].quantile([0.25, 0.75])
lim = q3 + 1.5 * (q3 - q1)
print(f"Límite superior de Tukey: {lim:,.0f} pesos;",
      "familias por encima:", (alumnos["ingreso"] > lim).sum())
# %% [fig]
fig.savefig(FIG + "f07_cajas.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 4. Comparación: barras
# %% barras
pct = (alumnos.groupby("carrera")["becado"].mean() * 100).sort_values()
fig, ax = plt.subplots(figsize=(5.5, 2.2))
ax.barh(pct.index, pct.values, color=PET)
for i, v in enumerate(pct.values):
    ax.text(v + 0.8, i, f"{v:.0f} %", va="center")
ax.set_xlim(0, 100); ax.set_xlabel("Estudiantes con beca (%)")
fig.tight_layout()
# %% [fig]
fig.savefig(FIG + "f07_barras.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 5. Relación: diagrama de dispersión
# %% dispersion
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for c, color in zip(["ISC", "IIA", "LCD"], [PET, AMB, ACE]):
    d = alumnos[alumnos.carrera == c]
    ax.scatter(d["horas_estudio"], d["promedio"], s=14, alpha=0.6, color=color, label=c)
m, b0 = np.polyfit(alumnos.dropna()["horas_estudio"], alumnos.dropna()["promedio"], 1)
xs = np.array([0, (10 - b0) / m])            # hasta donde la recta llega a 10, la calificación máxima
ax.plot(xs, b0 + m * xs, color="#333", lw=1)
ax.set_xlabel("Horas de estudio a la semana"); ax.set_ylabel("Promedio")
ax.legend(frameon=False, title="Carrera")
fig.tight_layout()
print(f"Recta ajustada: promedio = {b0:.2f} + {m:.3f} × horas")
# %% [fig]
fig.savefig(FIG + "f07_dispersion.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 6. Matriz de correlaciones
# %% calor
corr = alumnos[["edad", "horas_estudio", "promedio", "ingreso"]].corr()
fig, ax = plt.subplots(figsize=(4.6, 3.6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(4), corr.columns, rotation=30, ha="right"); ax.set_yticks(range(4), corr.columns)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
fig.colorbar(im, shrink=0.8)
fig.tight_layout()
print(corr.round(2))
# %% [fig]
fig.savefig(FIG + "f07_calor.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 7. Un mismo dato, dos gráficas
# %% engano
prom = alumnos.groupby("carrera")["promedio"].mean().sort_values()
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.6))
a.bar(prom.index, prom.values, color=GRI); a.set_ylim(7.8, 8.05)
a.set_title("Eje truncado: parece una gran diferencia")
b.bar(prom.index, prom.values, color=GRI); b.set_ylim(0, 10)
b.set_title("Eje desde cero: la diferencia es pequeña")
for ax in (a, b): ax.set_ylabel("Promedio")
fig.tight_layout()
print(prom.round(2).to_dict())
# %% [fig]
fig.savefig(FIG + "f07_eje.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 8. Mini-reto (parte de visualización)
Grafique el histograma de la edad y el diagrama de caja del promedio de los ocho estudiantes del curso. ¿Qué observa?
