# %% [md] Metodologías para proyectos de ciencia de datos
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
FIG = "../../libro/figuras/"
PET, ACE, AMB = "#0F4C5C", "#5E8196", "#C8893A"
fig, ax = plt.subplots(figsize=(6.4, 5.2))
fases = ["Comprensión\ndel negocio", "Comprensión\nde los datos", "Preparación\nde los datos", "Modelado", "Evaluación", "Despliegue"]
ang = np.deg2rad(np.array([90, 30, -30, -90, -150, 150]))
R = 2.15
ax.add_patch(Circle((0, 0), 0.85, color=PET)); ax.text(0, 0, "Datos", color="white", ha="center", va="center", fontsize=12, weight="bold")
for i, (a, t) in enumerate(zip(ang, fases)):
    x, y = R * np.cos(a), R * np.sin(a)
    ax.add_patch(FancyBboxPatch((x - 0.78, y - 0.36), 1.56, 0.72, boxstyle="round,pad=0.04", color=[AMB, ACE, ACE, PET, AMB, ACE][i]))
    ax.text(x, y, t, ha="center", va="center", color="white", fontsize=8.5, weight="bold")
    a2 = ang[(i + 1) % 6]
    xm, ym = 1.55 * np.cos((a + a2) / 2 if i != 5 else np.deg2rad(120)), 1.55 * np.sin((a + a2) / 2 if i != 5 else np.deg2rad(120))
for i in range(6):
    a0, a1 = ang[i], ang[(i + 1) % 6]
    if a1 > a0: a1 -= 2 * np.pi
    t = np.linspace(a0 - 0.32, a1 + 0.32, 20)
    ax.plot(2.6 * np.cos(t), 2.6 * np.sin(t), color="#777", lw=1.2)
    ax.annotate("", xy=(2.6 * np.cos(t[-1]), 2.6 * np.sin(t[-1])), xytext=(2.6 * np.cos(t[-2]), 2.6 * np.sin(t[-2])),
                arrowprops=dict(arrowstyle="->", color="#777", lw=1.2))
for (i, j) in [(0, 1), (2, 3), (4, 0)]:
    xi, yi = 1.55 * np.cos(ang[i]), 1.55 * np.sin(ang[i]); xj, yj = 1.55 * np.cos(ang[j]), 1.55 * np.sin(ang[j])
    ax.annotate("", xy=(xi, yi), xytext=(xj, yj), arrowprops=dict(arrowstyle="<->", color=AMB, lw=1, ls="--"))
ax.set_xlim(-3.1, 3.1); ax.set_ylim(-3.0, 3.0); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(FIG + "f02_crisp.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Un mini proyecto en seis fases (datos simulados)
Una tienda en línea quiere anticipar qué clientes dejarán de comprar en el próximo trimestre.
# %% negocio
objetivo_negocio = "Reducir 15 % el abandono de clientes en el próximo trimestre"
pregunta = "¿Qué clientes tienen alta probabilidad de no volver a comprar en 90 días?"
criterio_exito = {"ROC-AUC mínimo": 0.75, "clientes contactables por semana": 400}
print(objetivo_negocio); print(pregunta); print(criterio_exito)
# %% datos
import pandas as pd
rng = np.random.default_rng(2)
n = 4000
clientes = pd.DataFrame({
    "dias_ultima_compra": rng.gamma(2, 25, n).round(),
    "compras_12m": rng.poisson(5, n),
    "ticket_promedio": rng.gamma(4, 150, n).round(),
    "quejas_12m": rng.poisson(0.4, n),
    "usa_app": rng.random(n) < 0.55,
})
logit = -1.2 + 0.03 * clientes.dias_ultima_compra - 0.25 * clientes.compras_12m + 0.6 * clientes.quejas_12m - 0.5 * clientes.usa_app
clientes["abandono"] = rng.random(n) < 1 / (1 + np.exp(-logit))
clientes.loc[rng.choice(n, 120, replace=False), "ticket_promedio"] = np.nan
print(clientes.describe().round(2).loc[["count", "mean", "50%", "max"]])
print("Tasa de abandono:", round(clientes.abandono.mean(), 3))
# %% preparacion
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
X = clientes.drop(columns="abandono").astype(float); y = clientes.abandono
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print("Entrenamiento:", X_tr.shape, " prueba:", X_te.shape)
# %% modelado
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
modelos = {"base (siempre la mayoría)": None,
           "regresión logística": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()),
           "bosque aleatorio": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=20, random_state=0))}
for nombre, m in modelos.items():
    if m is None:
        print(f"{nombre:28s} ROC-AUC = 0.500"); continue
    print(f"{nombre:28s} ROC-AUC (VC) = {cross_val_score(m, X_tr, y_tr, cv=5, scoring='roc_auc').mean():.3f}")
# %% evaluacion
from sklearn.metrics import roc_auc_score
elegido = modelos["regresión logística"].fit(X_tr, y_tr)
prob = elegido.predict_proba(X_te)[:, 1]
auc = roc_auc_score(y_te, prob)
top = np.argsort(-prob)[:int(0.10 * len(prob))]
print(f"ROC-AUC en prueba: {auc:.3f}  ¿cumple el criterio? {auc >= criterio_exito['ROC-AUC mínimo']}")
print(f"Abandono en el 10 % de mayor riesgo: {y_te.iloc[top].mean():.2f}  vs. {y_te.mean():.2f} en general")
# %% despliegue
import joblib, tempfile, os
ruta = os.path.join(tempfile.mkdtemp(), "modelo_abandono_v1.joblib")
joblib.dump(elegido, ruta)
activos = X_te.assign(riesgo=joblib.load(ruta).predict_proba(X_te)[:, 1])  # clientes activos
lista = activos.nlargest(400, "riesgo")  # capacidad del equipo
print(f"Clientes calificados: {len(activos)}   a contactar: {len(lista)}")
print(f"Riesgo mínimo dentro de la lista: {lista.riesgo.min():.2f}")
print(f"Abandonos esperados: {lista.riesgo.sum():.0f} en la lista, de {activos.riesgo.sum():.0f} en total")
print(lista.head(3).round(2).to_string())
# %% [md] ## Ejercicio
Cambie el criterio de éxito a ROC-AUC de 0.80. ¿Qué haría el equipo si el modelo no lo cumple? ¿A qué fase regresaría?
