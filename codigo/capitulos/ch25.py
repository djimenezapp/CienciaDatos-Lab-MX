# %% [md] Modelos explicables e IA responsable
# %% [md] **En Google Colab**, instale primero las bibliotecas necesarias ejecutando en una celda: `!pip install shap lime`
# %% [md] ## 1. Modelo de caja negra
Una clínica entrena un bosque aleatorio para clasificar tumores como malignos o benignos con 30 medidas de los núcleos celulares.
# %% modelo
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

datos = load_breast_cancer(as_frame=True)
X = datos.data
y = 1 - datos.target                       # 1 = maligno
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(X_tr, y_tr)
print("ROC-AUC en prueba:", round(roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]), 3))
# %% [md] ## 2. Interpretabilidad global
# %% permutacion
from sklearn.inspection import permutation_importance

perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=0)
imp = pd.DataFrame({"impureza": rf.feature_importances_,
                    "permutación": perm.importances_mean}, index=X.columns)
print(imp.sort_values("permutación", ascending=False).head(6).round(4))
# %% pdp
from sklearn.inspection import partial_dependence

pd_res = partial_dependence(rf, X_te, ["worst area"], grid_resolution=8)
rejilla = pd_res["grid_values"][0]
print(pd.DataFrame({"worst area": rejilla.round(0),
                    "P(maligno) promedio": pd_res["average"][0].round(3)}).to_string(index=False))
# %% [md] ## 3. Interpretabilidad local: SHAP y LIME
# %% caso
prob = rf.predict_proba(X_te)[:, 1]
i = int(np.argmin(np.abs(prob - 0.75)))       # un caso no trivial
caso = X_te.iloc[[i]]
print(f"Paciente {X_te.index[i]}: P(maligno) = {prob[i]:.3f}   diagnóstico real:",
      "maligno" if y_te.iloc[i] == 1 else "benigno")
# %% shap
import shap

explicador = shap.TreeExplainer(rf)
sv = explicador(X_te).values[:, :, 1]          # contribuciones hacia "maligno"
base = explicador.expected_value[1]
contrib = pd.Series(sv[i], index=X.columns).sort_values(key=np.abs, ascending=False)
print(f"Valor base (promedio del modelo): {base:.3f}")
print(contrib.head(6).round(3).to_string())
print(f"Base + suma de contribuciones = {base + sv[i].sum():.3f}  (predicción {prob[i]:.3f})")
# %% shap_global
glob = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
print(glob.head(6).round(4).to_string())
# %% lime
from lime.lime_tabular import LimeTabularExplainer

lime_exp = LimeTabularExplainer(X_tr.values, feature_names=list(X.columns),
                                class_names=["benigno", "maligno"], mode="classification",
                                random_state=0)
e = lime_exp.explain_instance(caso.values[0], rf.predict_proba, num_features=5)
for regla, peso in e.as_list():
    print(f"{peso:+.3f}  {regla}")
# %% sensibilidad
filas = []
for var in contrib.index[:3]:
    for factor in (0.9, 1.1):
        mod = caso.copy(); mod[var] *= factor
        filas.append({"variable": var, "cambio": f"{(factor - 1) * 100:+.0f} %",
                      "P(maligno)": rf.predict_proba(mod)[0, 1]})
print(pd.DataFrame(filas).round(3).to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, ACE, AMB, ROJ = "#0F4C5C", "#5E8196", "#C8893A", "#B03A2E"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
top = imp.sort_values("permutación").tail(8)
a.barh(top.index, top["permutación"], color=PET); a.set_xlabel("Caída del ROC-AUC al permutar"); a.set_title("Importancia por permutación")
a.errorbar(top["permutación"], range(len(top)), xerr=perm.importances_std[[list(X.columns).index(v) for v in top.index]], fmt="none", ecolor="#555", lw=0.8)
b.plot(rejilla, pd_res["average"][0], "o-", color=AMB); b.set_xlabel("worst area"); b.set_ylabel("P(maligno) promedio"); b.set_title("Dependencia parcial")
fig.tight_layout(); fig.savefig(FIG + "f25_global.pdf", bbox_inches="tight"); plt.close(fig)
c6 = contrib.head(8)[::-1]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(c6.index, c6.values, color=[ROJ if v > 0 else ACE for v in c6.values])
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("Contribución SHAP a P(maligno)")
ax.set_title(f"Base {base:.2f} + contribuciones = {prob[i]:.2f}")
fig.tight_layout(); fig.savefig(FIG + "f25_shap.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Ejercicio
Elija un tumor clasificado como benigno con probabilidad cercana a 0.4. ¿Qué variables lo acercan al umbral? ¿Coinciden SHAP y LIME?
