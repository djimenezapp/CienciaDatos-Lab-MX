"""Genera las figuras del libro en libro/figuras/.  Uso: python codigo/figs.py"""
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parent.parent / "libro" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)
PET, ACE, AMB, CLA = "#0F4C5C", "#5E8196", "#C8893A", "#E8F1F2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------- f01_venn: disciplinas que confluyen
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for (x, y), c, t, (tx, ty) in [((0, 0.55), PET, "Computación\ny programación", (-0.75, 1.15)),
                              ((-0.6, -0.45), ACE, "Matemáticas\ny estadística", (-1.35, -1.0)),
                              ((0.6, -0.45), AMB, "Conocimiento\ndel dominio", (1.35, -1.0))]:
    ax.add_patch(Circle((x, y), 1.0, color=c, alpha=0.28, lw=0))
    ax.add_patch(Circle((x, y), 1.0, fill=False, color=c, lw=1.4))
    ax.text(tx, ty, t, ha="center", va="center", fontsize=10, color=c, weight="bold")
ax.text(0, -0.08, "Ciencia\nde datos", ha="center", va="center", weight="bold", fontsize=10.5)
ax.text(-0.72, 0.38, "Aprendizaje\nautomático", ha="center", fontsize=8, color="#333")
ax.text(0.72, 0.38, "Zona de\nriesgo", ha="center", fontsize=8, color="#333")
ax.text(0, -1.05, "Investigación\ntradicional", ha="center", fontsize=8, color="#333")
ax.set_xlim(-2, 2); ax.set_ylim(-1.8, 1.8); ax.set_aspect("equal"); ax.axis("off")
guardar(fig, "f01_venn")

# ---------- f01_dikw: pirámide datos-información-conocimiento-sabiduría
fig, ax = plt.subplots(figsize=(6.4, 4.0))
niveles = [("Datos", "31.2, 18.7, 27.0 … µg/m³", PET),
           ("Información", "Oriente: 56.7 % de días sobre el umbral", ACE),
           ("Conocimiento", "El oriente concentra la exposición", AMB),
           ("Sabiduría", "Priorizar monitoreo y avisos en el oriente", "#7A5C3E")]
for i, (t, ej, c) in enumerate(niveles):
    y0, y1 = i, i + 0.92
    w0, w1 = 4 - 0.8 * i, 4 - 0.8 * (i + 0.92)
    ax.add_patch(Polygon([(-w0, y0), (w0, y0), (w1, y1), (-w1, y1)], color=c, alpha=0.9))
    ax.text(0, y0 + 0.46, t, ha="center", va="center", color="white", weight="bold")
    ax.annotate(ej, xy=(w0 - 0.25, y0 + 0.46), xytext=(4.4, y0 + 0.46), va="center", fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
ax.set_xlim(-4.2, 10.2); ax.set_ylim(-0.1, 4); ax.axis("off")
guardar(fig, "f01_dikw")

# ---------- f01_anscombe
x123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
A = {"I": (x123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
     "II": (x123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
     "III": (x123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
     "IV": ([8] * 7 + [19] + [8] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])}
fig, ejes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True, sharex=True)
for ax, (n, (x, y)) in zip(ejes, A.items()):
    ax.scatter(x, y, s=18, color=PET, zorder=3)
    xs = np.array([3, 20]); ax.plot(xs, 3 + 0.5 * xs, color=AMB, lw=1.2)
    ax.set_title(f"Conjunto {n}", fontsize=10); ax.set_xlabel("x")
ejes[0].set_ylabel("y")
fig.tight_layout(); guardar(fig, "f01_anscombe")

# ---------- f01_pm25: resultado del recorrido (se reconstruye con la misma semilla del capítulo)
rng = np.random.default_rng(2026)
zonas = ["Norte", "Centro", "Oriente", "Sur", "Poniente"]
nivel = {"Norte": 27, "Centro": 24, "Oriente": 30, "Sur": 19, "Poniente": 21}
fechas = pd.date_range("2026-01-01", periods=31, freq="D")
filas = [{"fecha": f, "zona": z, "pm25": round(v, 1)} for z in zonas
         for f, v in zip(fechas, rng.gamma(9, nivel[z] / 9, len(fechas)))]
df = pd.DataFrame(filas)
df.loc[rng.choice(len(df), 6, replace=False), "pm25"] = np.nan
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
for z, c in zip(zonas, [ACE, "#9DB4C0", PET, "#B9C9A6", AMB]):
    d = df[df.zona == z]
    a1.plot(d.fecha, d.pm25, lw=1.4 if z in ("Oriente", "Sur") else 0.8,
            color=c, label=z, alpha=1 if z in ("Oriente", "Sur") else 0.6)
a1.axhline(25, color="#B03A2E", ls="--", lw=1); a1.text(fechas[0], 26, "umbral 25 µg/m³", color="#B03A2E", fontsize=8)
a1.set_ylabel("PM2.5 (µg/m³)"); a1.legend(fontsize=7.5, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.13))
a1.tick_params(axis="x", labelsize=8); a1.set_xticks(fechas[::7]); a1.set_xticklabels([f"{f.day:02d}-ene" for f in fechas[::7]])
pct = (df[df.pm25 > 25].groupby("zona").size() / df.groupby("zona").pm25.count() * 100).sort_values()
a2.barh(pct.index, pct.values, color=[PET if v == pct.max() else ACE for v in pct.values])
for i, v in enumerate(pct.values): a2.text(v + 1, i, f"{v:.1f} %", va="center", fontsize=8.5)
a2.set_xlabel("% de días sobre el umbral"); a2.set_xlim(0, 70)
fig.tight_layout(); guardar(fig, "f01_pm25")

# ---------- f01_roles: perfiles en un equipo de datos
fig, ax = plt.subplots(figsize=(8.6, 2.6))
roles = [("Ingeniería\nde datos", "Ingesta, bodegas,\nETL, calidad", ACE),
         ("Análisis\nde datos", "Consultas, tableros,\nindicadores", "#7FA3B5"),
         ("Ciencia\nde datos", "Preguntas, modelos,\nexperimentos", PET),
         ("Ingeniería\nde ML", "Despliegue, MLOps,\nmonitoreo", AMB)]
for i, (r, d, c) in enumerate(roles):
    ax.add_patch(FancyBboxPatch((i * 2.2, 0.9), 1.9, 1.0, boxstyle="round,pad=0.05", color=c))
    ax.text(i * 2.2 + 0.95, 1.4, r, ha="center", va="center", color="white", weight="bold", fontsize=9.5)
    ax.text(i * 2.2 + 0.95, 0.45, d, ha="center", va="center", fontsize=8.3, color="#333")
    if i < 3: ax.annotate("", xy=(i * 2.2 + 2.18, 1.4), xytext=(i * 2.2 + 1.97, 1.4),
                          arrowprops=dict(arrowstyle="->", color="#666"))
ax.set_xlim(-0.1, 8.7); ax.set_ylim(0, 2.05); ax.axis("off")
guardar(fig, "f01_roles")

# ---------- portada
rng2 = np.random.default_rng(7)
fig, ax = plt.subplots(figsize=(7, 3.4))
centros = np.array([[2, 2], [5.5, 3.6], [8.5, 1.8], [4.2, 0.6]])
for k, c in enumerate(centros):
    p = c + rng2.normal(0, [0.55, 0.38], (70, 2))
    ax.scatter(p[:, 0], p[:, 1], s=rng2.uniform(4, 28, 70), color=[PET, ACE, AMB, "#7FA3B5"][k], alpha=0.75, lw=0)
for i in range(len(centros)):
    for j in range(i + 1, len(centros)):
        ax.plot(*zip(centros[i], centros[j]), color="#BBB", lw=0.6, zorder=0)
ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(-0.8, 4.8)
guardar(fig, "portada")
print("Figuras:", sorted(p.name for p in OUT.glob("*.pdf")))
