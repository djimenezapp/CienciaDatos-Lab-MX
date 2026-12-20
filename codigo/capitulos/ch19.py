# %% [md] Modelado predictivo en un proyecto de ciencia de datos
# %% [md] ## 1. Datos y particiones
Usamos el conjunto `diabetes` de scikit-learn: 442 pacientes, 10 variables clínicas estandarizadas y la progresión de la enfermedad un año después.
# %% particion
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, random_state=19)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=19)
print(f"Entrenamiento: {len(X_tr)}   validación: {len(X_va)}   prueba: {len(X_te)}")
# %% [md] ## 2. Modelo base y métricas de regresión
# %% base
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def metricas(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R²": r2_score(y, p)}
filas = {}
for nombre, m in [("base: la media", DummyRegressor()), ("regresión lineal", LinearRegression())]:
    filas[nombre] = metricas(y_va, m.fit(X_tr, y_tr).predict(X_va))
print(pd.DataFrame(filas).T.round(2))
# %% [md] ## 3. Validación cruzada
# %% vc
from sklearn.model_selection import KFold, cross_val_score
for k in [3, 5, 10]:
    r = cross_val_score(LinearRegression(), X_tmp, y_tmp, cv=KFold(k, shuffle=True, random_state=0), scoring="r2")
    print(f"k = {k:2d}: R² medio = {r.mean():.3f}   desviación entre pliegues = {r.std():.3f}")
# %% [md] ## 4. Sesgo y varianza
# %% complejidad
from sklearn.tree import DecisionTreeRegressor
filas = []
for d in [1, 2, 3, 4, 6, 8, 12, None]:
    m = DecisionTreeRegressor(max_depth=d, random_state=0).fit(X_tr, y_tr)
    filas.append({"profundidad": "sin límite" if d is None else d,
                  "RMSE entrenamiento": mean_squared_error(y_tr, m.predict(X_tr)) ** 0.5,
                  "RMSE validación": mean_squared_error(y_va, m.predict(X_va)) ** 0.5})
comp = pd.DataFrame(filas)
print(comp.round(1).to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, AMB = "#0F4C5C", "#C8893A"
fig, ax = plt.subplots(figsize=(6, 3))
xs = range(len(comp))
ax.plot(xs, comp["RMSE entrenamiento"], "o-", color=PET, label="entrenamiento")
ax.plot(xs, comp["RMSE validación"], "s-", color=AMB, label="validación")
ax.set_xticks(xs, comp.profundidad.astype(str)); ax.set_xlabel("Profundidad máxima del árbol"); ax.set_ylabel("RMSE")
ax.annotate("subajuste", (0, comp["RMSE validación"][0]), xytext=(0.2, 75), fontsize=8)
ax.annotate("sobreajuste", (7, comp["RMSE validación"].iloc[-1]), xytext=(5.4, 78), fontsize=8)
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + "f19_complejidad.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 5. Ajuste de hiperparámetros
# %% busqueda
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
candidatos = {
    "Ridge": GridSearchCV(Ridge(), {"alpha": [0.01, 0.1, 1, 10]}, cv=5, scoring="r2"),
    "KNN": GridSearchCV(make_pipeline(StandardScaler(), KNeighborsRegressor()),
                        {"kneighborsregressor__n_neighbors": [5, 10, 20, 40]}, cv=5, scoring="r2"),
    "Árbol": GridSearchCV(DecisionTreeRegressor(random_state=0), {"max_depth": [2, 3, 4, 6]}, cv=5, scoring="r2"),
}
for nombre, g in candidatos.items():
    g.fit(X_tmp, y_tmp)
    print(f"{nombre:6s} mejor = {g.best_params_}   R² (VC) = {g.best_score_:.3f}")
# %% prueba
final = candidatos["Ridge"].best_estimator_
print("Modelo final en el conjunto de prueba:", {k: round(v, 2) for k, v in metricas(y_te, final.predict(X_te)).items()})
# %% [md] ## 6. Métricas de clasificación
# %% clasificacion
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, average_precision_score
Xc, yc = load_breast_cancer(return_X_y=True); yc = 1 - yc
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.3, stratify=yc, random_state=19)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xa, ya)
p = clf.predict_proba(Xb)[:, 1]
print(confusion_matrix(yb, p >= 0.5))
print(classification_report(yb, p >= 0.5, target_names=["benigno", "maligno"], digits=3))
print(f"ROC-AUC = {roc_auc_score(yb, p):.3f}   PR-AUC = {average_precision_score(yb, p):.3f}")
# %% [md] ## Ejercicio
Agregue al ajuste de hiperparámetros un bosque aleatorio con `max_depth` en [3, 5, None]. ¿Supera a Ridge?
