# %% [md] Del problema a la pregunta analítica: indicadores, experimentos y ética
# %% [md] ## 1. Salida de un modelo de abandono (simulada)
# %% scores
import numpy as np
import pandas as pd
rng = np.random.default_rng(3)
n = 5000
abandona = rng.random(n) < 0.30
prob = np.where(abandona, rng.beta(4, 3, n), rng.beta(2, 5, n))
from sklearn.metrics import roc_auc_score
print(f"Clientes: {n}   abandonan: {abandona.mean():.0%}   ROC-AUC del modelo: {roc_auc_score(abandona, prob):.3f}")
# %% [md] ## 2. Del umbral técnico al umbral de negocio
# %% umbral
valor_cliente = 3000      # margen anual de un cliente retenido (pesos)
costo_contacto = 150      # costo de la campaña por cliente contactado
efectividad = 0.30        # proporción de clientes en riesgo que la campaña retiene
filas = []
for u in np.round(np.arange(0.05, 0.96, 0.05), 2):
    c = prob >= u
    vp = np.sum(c & abandona); fp = np.sum(c & ~abandona)
    beneficio = vp * efectividad * valor_cliente
    costo = c.sum() * costo_contacto
    prec = vp / c.sum() if c.sum() else 0; rec = vp / abandona.sum()
    filas.append({"umbral": u, "contactados": c.sum(), "precisión": prec, "sensibilidad": rec,
                  "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0,
                  "beneficio neto": beneficio - costo, "ROI": (beneficio - costo) / costo if costo else 0})
tabla = pd.DataFrame(filas)
mejor_f1 = tabla.loc[tabla.F1.idxmax()]; mejor_neto = tabla.loc[tabla["beneficio neto"].idxmax()]
print(tabla.iloc[::2].round(3).to_string(index=False))
print(f"\nUmbral con mayor F1:             {mejor_f1.umbral:.2f}  beneficio neto = {mejor_f1['beneficio neto']:,.0f}")
print(f"Umbral con mayor beneficio neto: {mejor_neto.umbral:.2f}  beneficio neto = {mejor_neto['beneficio neto']:,.0f}"
      f"  ROI = {mejor_neto.ROI:.2f}")
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, AMB, ACE = "#0F4C5C", "#C8893A", "#5E8196"
fig, a = plt.subplots(figsize=(6.6, 3))
a.plot(tabla.umbral, tabla["beneficio neto"] / 1e3, "o-", color=PET, ms=4, label="beneficio neto (miles de pesos)")
a.set_xlabel("Umbral de probabilidad"); a.set_ylabel("Beneficio neto (miles)"); a.axhline(0, color="#999", lw=0.7)
b = a.twinx(); b.plot(tabla.umbral, tabla.F1, "s--", color=AMB, ms=3, label="F1"); b.set_ylabel("F1")
for x, c in [(mejor_neto.umbral, PET), (mejor_f1.umbral, AMB)]: a.axvline(x, color=c, ls=":", lw=1)
a.spines[["top"]].set_visible(False); b.spines[["top"]].set_visible(False)
fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(); fig.savefig(FIG + "f03_umbral.pdf", bbox_inches="tight"); plt.close(fig)
# %% sensibilidad
res = []
for costo in [50, 150, 400]:
    for ef in [0.15, 0.30]:
        netos = [((prob >= u) & abandona).sum() * ef * valor_cliente - (prob >= u).sum() * costo for u in tabla.umbral]
        k = int(np.argmax(netos))
        res.append({"costo por contacto": costo, "efectividad": ef, "umbral óptimo": tabla.umbral[k],
                    "beneficio neto": netos[k]})
print(pd.DataFrame(res).round(2).to_string(index=False))
# %% [md] ## 3. Prueba A/B
# %% ab
from scipy.stats import norm
n_c, n_t = 2000, 2000
control = rng.random(n_c) < 0.100
tratamiento = rng.random(n_t) < 0.125
p_c, p_t = control.mean(), tratamiento.mean()
p = (control.sum() + tratamiento.sum()) / (n_c + n_t)
z = (p_t - p_c) / np.sqrt(p * (1 - p) * (1 / n_c + 1 / n_t))
valor_p = 2 * (1 - norm.cdf(abs(z)))
ee = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
print(f"Conversión control: {p_c:.3f}   tratamiento: {p_t:.3f}   diferencia: {p_t - p_c:+.3f}")
print(f"z = {z:.2f}   p = {valor_p:.4f}   IC 95 % de la diferencia: [{p_t - p_c - 1.96 * ee:.3f}, {p_t - p_c + 1.96 * ee:.3f}]")
# %% ab_roi
margen_venta, costo_por_cliente = 400, 25
extra = (p_t - p_c) * n_t
neto = extra * margen_venta - costo_por_cliente * n_t
print(f"Ventas adicionales: {extra:.0f}   beneficio neto: {neto:,.0f}   ROI: {neto / (costo_por_cliente * n_t):.2f}")
# %% tamano
def n_por_grupo(p1, p2, alfa=0.05, potencia=0.80):
    za, zb = norm.ppf(1 - alfa / 2), norm.ppf(potencia)
    pbar = (p1 + p2) / 2
    return ((za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2
for p2 in [0.125, 0.12, 0.11]:
    print(f"de 10 % a {p2:.1%}: {np.ceil(n_por_grupo(0.10, p2)):,.0f} clientes por grupo")
# %% [md] ## Ejercicio
Repita el cálculo del umbral óptimo con un valor de cliente de 1 500 pesos. ¿Conviene seguir con la campaña?
