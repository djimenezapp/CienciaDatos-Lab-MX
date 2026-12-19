# %% [md] MLOps: ciclo de vida de los modelos
# %% [md] **En Google Colab**, instale primero las bibliotecas necesarias ejecutando en una celda: `!pip install mlflow fastapi httpx`
# %% [md] ## 1. Datos y partición
Usamos el conjunto `diabetes` de scikit-learn: 442 pacientes, 10 variables clínicas estandarizadas y una medida de progresión de la enfermedad a un año.
# %% datos
import os, warnings
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"; os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"; os.environ["DO_NOT_TRACK"] = "true"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

datos = load_diabetes(as_frame=True)
X, y = datos.data, datos.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
print(X_tr.shape, X_te.shape)
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FIG = "../../libro/figuras/"
PET, ACE, AMB = "#0F4C5C", "#5E8196", "#C8893A"
etapas = ["Datos y\nversionado", "Entrenamiento\ny experimentos", "Validación", "Registro\ndel modelo",
          "Despliegue\n(API)", "Monitoreo"]
fig, ax = plt.subplots(figsize=(8, 3.4))
ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(etapas), endpoint=False)
pos = [(3.2 * np.cos(a), 1.25 * np.sin(a)) for a in ang]
for i, ((x0, y0), t) in enumerate(zip(pos, etapas)):
    c = [ACE, PET, PET, AMB, AMB, "#B03A2E"][i]
    ax.add_patch(FancyBboxPatch((x0 - 0.8, y0 - 0.32), 1.6, 0.64, boxstyle="round,pad=0.04", color=c))
    ax.text(x0, y0, t, ha="center", va="center", color="white", fontsize=8.5, weight="bold")
    x1, y1 = pos[(i + 1) % len(pos)]
    ax.annotate("", xy=(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)), xytext=(x0 + 0.38 * (x1 - x0), y0 + 0.38 * (y1 - y0)),
                arrowprops=dict(arrowstyle="->", color="#666", lw=1.2))
ax.text(0, 0, "Ciclo de vida\ndel modelo", ha="center", va="center", fontsize=10, color=PET, weight="bold")
ax.set_xlim(-4.2, 4.2); ax.set_ylim(-1.8, 1.8); ax.axis("off")
fig.savefig(FIG + "f24_ciclo.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 2. Registro de experimentos con MLflow
# %% tracking
import mlflow, tempfile
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

carpeta = tempfile.mkdtemp()
mlflow.set_tracking_uri(f"sqlite:///{carpeta}/mlflow.db")
mlflow.set_experiment("progresion-diabetes")

candidatos = [("ridge", Ridge(alpha=a), {"alpha": a}) for a in (0.1, 1.0)] + [
    ("bosque", RandomForestRegressor(n_estimators=n, max_depth=d, random_state=0),
     {"n_estimators": n, "max_depth": d}) for n in (100, 300) for d in (3, None)]
for nombre, modelo, params in candidatos:
    with mlflow.start_run(run_name=nombre):
        modelo.fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        mlflow.log_param("modelo", nombre)
        mlflow.log_params(params)
        mlflow.log_metric("rmse", mean_squared_error(y_te, pred) ** 0.5)
        mlflow.log_metric("r2", r2_score(y_te, pred))
        mlflow.sklearn.log_model(modelo, name="modelo", serialization_format="cloudpickle")

runs = mlflow.search_runs(order_by=["metrics.rmse ASC"])
cols = {"params.modelo": "modelo", "params.alpha": "alpha", "params.n_estimators": "árboles",
        "params.max_depth": "prof", "metrics.rmse": "rmse", "metrics.r2": "r2"}
print(runs[list(cols)].rename(columns=cols).fillna("-").round(3).to_string(index=False))
# %% registro
mejor = runs.iloc[0]
version = mlflow.register_model(f"runs:/{mejor.run_id}/modelo", "progresion-diabetes")
cargado = mlflow.sklearn.load_model(f"models:/progresion-diabetes/{version.version}")
print("Versión registrada:", version.version, " modelo:", type(cargado).__name__)
print("Predicción para los 3 primeros pacientes de prueba:",
      cargado.predict(X_te.iloc[:3]).round(1))
# %% [md] ## 3. Empaquetar y servir el modelo
# %% api
import joblib
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

ruta = os.path.join(carpeta, "modelo.joblib")
joblib.dump({"modelo": cargado, "variables": list(X.columns), "version": version.version}, ruta)

paquete = joblib.load(ruta)
app = FastAPI(title="Progresión de diabetes")

class Paciente(BaseModel):
    age: float; sex: float; bmi: float; bp: float; s1: float
    s2: float; s3: float; s4: float; s5: float; s6: float

@app.post("/predecir")
def predecir(p: Paciente):
    fila = pd.DataFrame([p.model_dump()])[paquete["variables"]]
    return {"progresion": round(float(paquete["modelo"].predict(fila)[0]), 1),
            "version_modelo": paquete["version"]}

cliente = TestClient(app)
respuesta = cliente.post("/predecir", json=X_te.iloc[0].to_dict())
print(respuesta.status_code, respuesta.json())
print("Campo faltante ->", cliente.post("/predecir", json={"age": 0.01}).status_code)
# %% [md] ## 4. Monitoreo: deriva de datos
# %% psi
def psi(referencia, actual, cortes=5):
    bordes = np.unique(np.quantile(referencia, np.linspace(0, 1, cortes + 1)))
    bordes[0], bordes[-1] = -np.inf, np.inf
    p = np.histogram(referencia, bordes)[0] / len(referencia)
    q = np.histogram(actual, bordes)[0] / len(actual)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))

# Ejemplo a mano: cuatro intervalos
print("PSI del ejemplo:", round(float(np.sum((np.array([.1, .2, .3, .4]) - .25)
                                              * np.log(np.array([.1, .2, .3, .4]) / .25))), 4))

rng = np.random.default_rng(24)
produccion = X_te.copy()
produccion["bmi"] = produccion["bmi"] + 0.04 + rng.normal(0, 0.005, len(produccion))
from scipy.stats import ks_2samp
tabla = pd.DataFrame({v: {"PSI": psi(X_tr[v], produccion[v]),
                          "p KS": ks_2samp(X_tr[v], produccion[v]).pvalue} for v in X.columns}).T
print(tabla.sort_values("PSI", ascending=False).round(3).head(4))
# %% [fig]
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.hist(X_tr["bmi"], bins=20, density=True, alpha=0.6, color=ACE, label="entrenamiento")
ax.hist(produccion["bmi"], bins=20, density=True, alpha=0.6, color=AMB, label="producción (simulada)")
ax.set_xlabel("bmi (estandarizado)"); ax.set_ylabel("densidad"); ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + "f24_deriva.pdf", bbox_inches="tight"); plt.close(fig)
# %% desempeno
pred_ok = cargado.predict(X_te)
pred_deriva = cargado.predict(produccion)
print(f"Predicción media sin deriva: {pred_ok.mean():.1f}   con deriva: {pred_deriva.mean():.1f}")
print(f"RMSE sin deriva: {mean_squared_error(y_te, pred_ok) ** 0.5:.1f}   "
      f"con deriva: {mean_squared_error(y_te, pred_deriva) ** 0.5:.1f}")
# %% [md] ## Ejercicio
Agregue al experimento un `GradientBoostingRegressor` con dos valores de `learning_rate`. ¿Cambia el modelo que queda en primer lugar?
