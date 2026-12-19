# %% [md] Aplicaciones por sector y comunicación ejecutiva
# %% [md] ## 1. Finanzas: transacciones atípicas (datos simulados)
# %% fraude
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(26)
n, m = 2000, 40
normales = pd.DataFrame({"monto": rng.gamma(3, 100, n),
                         "hora": rng.normal(14, 3.5, n).clip(0, 23.9),
                         "distancia_km": rng.gamma(2, 10, n), "fraude": False})
raras = pd.DataFrame({"monto": rng.gamma(4, 130, m),
                      "hora": np.where(rng.random(m) < 0.5, rng.uniform(0, 5, m), rng.normal(14, 3.5, m).clip(0, 23.9)),
                      "distancia_km": rng.gamma(2.5, 25, m), "fraude": True})
tx = pd.concat([normales, raras], ignore_index=True)
iso = IsolationForest(contamination=0.02, random_state=0)
tx["alerta"] = iso.fit_predict(tx[["monto", "hora", "distancia_km"]]) == -1
print(tx.groupby("alerta")[["monto", "hora", "distancia_km"]].mean().round(1))
print(pd.crosstab(tx.fraude, tx.alerta, rownames=["fraude real"], colnames=["alerta"]))
prec = tx.loc[tx.alerta, "fraude"].mean(); rec = tx.loc[tx.fraude, "alerta"].mean()
print(f"De las alertas, {prec:.0%} son fraude; se detecta el {rec:.0%} de los fraudes.")
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, ACE, AMB, ROJ, GRI = "#0F4C5C", "#5E8196", "#C8893A", "#B03A2E", "#BBBBBB"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.scatter(tx.hora[~tx.alerta], tx.monto[~tx.alerta], s=6, color=GRI, label="sin alerta")
ax.scatter(tx.hora[tx.alerta], tx.monto[tx.alerta], s=18, color=ROJ, label="alerta")
ax.set_xlabel("Hora del día"); ax.set_ylabel("Monto (pesos)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG + "f26_fraude.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 2. Del modelo a la decisión: riesgo de abandono
Partimos de la salida de un modelo de abandono (simulada): una probabilidad y el valor mensual de cada cliente.
# %% churn
clientes = pd.DataFrame({"prob_abandono": rng.beta(2.2, 3.4, 3000),
                         "valor_mensual": rng.gamma(4, 150, 3000).round(0)})
print(clientes.describe().round(2).loc[["mean", "50%", "max"]])
# %% prioridad
cortes = [0, 0.4, 0.7, 1]
clientes["prioridad"] = pd.cut(clientes.prob_abandono, cortes, right=False,
                               labels=["Baja", "Media", "Alta"])
clientes["valor_riesgo_anual"] = clientes.prob_abandono * clientes.valor_mensual * 12
resumen = (clientes.groupby("prioridad", observed=True)
           .agg(clientes=("prob_abandono", "size"),
                prob_media=("prob_abandono", "mean"),
                valor_en_riesgo=("valor_riesgo_anual", "sum")))
resumen["pct_clientes"] = 100 * resumen.clientes / resumen.clientes.sum()
resumen["pct_valor"] = 100 * resumen.valor_en_riesgo / resumen.valor_en_riesgo.sum()
print(resumen.round(1).iloc[::-1])
# %% campana
alta = clientes[clientes.prioridad == "Alta"]
costo_contacto, efectividad = 300, 0.30
beneficio = efectividad * alta.valor_riesgo_anual.sum()
costo = costo_contacto * len(alta)
print(f"Clientes a contactar: {len(alta)}")
print(f"Beneficio esperado: ${beneficio:,.0f}   costo: ${costo:,.0f}")
print(f"Retorno sobre la inversión: {(beneficio - costo) / costo:.1f}")
# %% [fig]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1.15]})
a.hist(clientes.prob_abandono, bins=40, color=ACE)
a.set_xlabel("prob_abandono"); a.set_ylabel("Frecuencia"); a.set_title("Antes: distribución técnica", loc="left", fontsize=9)
r = resumen.iloc[::-1]
cols = [ROJ, AMB, GRI]
b.barh(r.index.astype(str), r.pct_valor, color=cols)
for k, (pc, pv) in enumerate(zip(r.pct_clientes, r.pct_valor)):
    b.text(pv + 1, k, f"{pv:.0f} % del valor en riesgo ({pc:.0f} % de los clientes)", va="center", fontsize=8.5)
b.set_xlim(0, 110); b.invert_yaxis(); b.set_xticks([]); b.spines["bottom"].set_visible(False)
b.set_title(f"Después: {r.clientes.iloc[0]} clientes concentran el {r.pct_valor.iloc[0]:.0f} % del valor en riesgo", loc="left", fontsize=9, weight="bold")
fig.tight_layout(); fig.savefig(FIG + "f26_ejecutivo.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Ejercicio
Cambie los cortes de prioridad a 0.3 y 0.6. ¿Cuántos clientes habría que contactar y cómo cambia el ROI de la campaña?
