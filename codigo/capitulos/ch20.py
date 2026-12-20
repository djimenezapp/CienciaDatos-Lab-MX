# %% [md] Ensambles y optimización supervisada
# %% [md] ## 1. Abandono de clientes de una empresa de telecomunicaciones (datos simulados)
# %% datos
import numpy as np
import pandas as pd
rng = np.random.default_rng(20)
n = 6000
contrato = rng.choice(["mensual", "anual", "dos años"], n, p=[0.55, 0.25, 0.20])
antig = np.where(contrato == "mensual", rng.gamma(2, 8, n), rng.gamma(4, 9, n)).round()
cargo = rng.uniform(200, 1200, n).round()
llamadas = rng.poisson(1.2, n)
internet = rng.choice(["fibra", "cobre", "sin internet"], n, p=[0.45, 0.35, 0.20])
pago_auto = rng.random(n) < 0.45
z = (-1.0 + 1.6 * (contrato == "mensual") - 0.9 * (contrato == "dos años") - 0.04 * antig
     + 0.0012 * cargo + 0.45 * np.minimum(llamadas, 4) + 0.5 * (internet == "fibra") * (cargo > 800)
     - 0.6 * pago_auto + rng.normal(0, 0.5, n))
telco = pd.DataFrame({"contrato": contrato, "antiguedad_meses": antig, "cargo_mensual": cargo,
                      "llamadas_soporte": llamadas, "internet": internet, "pago_automatico": pago_auto.astype(int),
                      "abandono": (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)})
print(telco.head(3).to_string()); print("Tasa de abandono:", round(telco.abandono.mean(), 3))
# %% [md] ## 2. De un árbol a un bosque
# %% bootstrap
muestra = rng.integers(0, n, n)
print(f"Objetos distintos en una muestra bootstrap: {len(np.unique(muestra)) / n:.3f}   teoría: {1 - (1 - 1/n) ** n:.3f}")
from scipy.stats import binom
for m in [1, 5, 25, 101]:
    print(f"{m:3d} clasificadores independientes con 70 % de acierto: la mayoría acierta con P = {1 - binom.cdf(m // 2, m, 0.7):.3f}")
# %% comparacion
import time
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
X = telco.drop(columns="abandono"); y = telco.abandono
X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=20)
cat = ["contrato", "internet"]
prep = lambda: make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cat), remainder="passthrough")
modelos = {
    "árbol (prof. 5)": DecisionTreeClassifier(max_depth=5, random_state=0),
    "bagging de árboles": BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0),
    "bosque aleatorio": RandomForestClassifier(300, min_samples_leaf=5, random_state=0),
    "gradient boosting": GradientBoostingClassifier(random_state=0),
    "hist. gradient boosting": HistGradientBoostingClassifier(random_state=0),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=0),
    "regresión logística": LogisticRegression(max_iter=2000),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
filas = []
for nombre, m in modelos.items():
    t0 = time.perf_counter()
    r = cross_validate(make_pipeline(prep(), m), X_dev, y_dev, cv=cv, scoring=["roc_auc", "f1", "average_precision"])
    filas.append({"modelo": nombre, "ROC-AUC": r["test_roc_auc"].mean(), "PR-AUC": r["test_average_precision"].mean(),
                  "F1 (umbral 0.5)": r["test_f1"].mean(), "segundos": time.perf_counter() - t0})
res = pd.DataFrame(filas).sort_values("ROC-AUC", ascending=False)
print(res.round(3).to_string(index=False))
# %% apilamiento
base = [("lr", LogisticRegression(max_iter=2000)), ("rf", RandomForestClassifier(300, min_samples_leaf=5, random_state=0)),
        ("xgb", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=0))]
for nombre, m in [("votación suave", VotingClassifier(base, voting="soft")),
                  ("apilamiento", StackingClassifier(base, final_estimator=LogisticRegression(), cv=5))]:
    r = cross_validate(make_pipeline(prep(), m), X_dev, y_dev, cv=cv, scoring="roc_auc")
    print(f"{nombre:15s} ROC-AUC = {r['test_score'].mean():.3f}")
# %% [md] ## 3. Búsqueda aleatoria de hiperparámetros
# %% busqueda
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform, loguniform
busq = RandomizedSearchCV(
    make_pipeline(prep(), XGBClassifier(random_state=0)),
    {"xgbclassifier__n_estimators": randint(100, 600), "xgbclassifier__max_depth": randint(2, 7),
     "xgbclassifier__learning_rate": loguniform(0.01, 0.3), "xgbclassifier__subsample": uniform(0.6, 0.4)},
    n_iter=25, cv=cv, scoring="roc_auc", random_state=0).fit(X_dev, y_dev)
print("Mejores hiperparámetros:", {k.split("__")[1]: round(v, 3) if isinstance(v, float) else v for k, v in busq.best_params_.items()})
print(f"ROC-AUC (VC) = {busq.best_score_:.3f}")
from sklearn.metrics import roc_auc_score
print(f"ROC-AUC en prueba = {roc_auc_score(y_te, busq.predict_proba(X_te)[:, 1]):.3f}")
# %% importancia
from sklearn.inspection import permutation_importance
pi = permutation_importance(busq.best_estimator_, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=0)
print(pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).round(3).to_string())
# %% [md] ## Ejercicio
Agregue a la comparación un `AdaBoostClassifier` y un bosque con `max_features=None`. ¿En qué se parece este último al bagging?
