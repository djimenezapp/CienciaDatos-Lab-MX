# %% [md] Redes neuronales y aprendizaje profundo aplicado
# %% [md] ## 1. Una neurona a mano
# %% neurona
import numpy as np

def sigmoide(z): return 1 / (1 + np.exp(-z))
def relu(z): return np.maximum(0, z)

x = np.array([2.0, 1.0])
w = np.array([0.5, -1.0])
b = 0.2
z = w @ x + b
print(f"z = {z:.2f}   sigmoide(z) = {sigmoide(z):.4f}   ReLU(z) = {relu(z):.2f}")
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, ACE, AMB = "#0F4C5C", "#5E8196", "#C8893A"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
zz = np.linspace(-5, 5, 200)
fig, ejes = plt.subplots(1, 3, figsize=(9, 2.5))
for ax, (f, t, c) in zip(ejes, [(sigmoide(zz), "Sigmoide", PET), (np.tanh(zz), "Tangente hiperbólica", ACE), (relu(zz), "ReLU", AMB)]):
    ax.plot(zz, f, color=c, lw=2); ax.set_title(t); ax.axhline(0, color="#ccc", lw=0.6); ax.axvline(0, color="#ccc", lw=0.6)
fig.tight_layout(); fig.savefig(FIG + "f22_activaciones.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 2. Un paso de descenso de gradiente
# %% paso
x = np.array([1.0, 2.0]); y = 1
w = np.array([0.1, -0.2]); b = 0.0; eta = 0.5
p = sigmoide(w @ x + b)
print(f"Antes:   p = {p:.4f}   pérdida = {-np.log(p):.4f}")
grad = p - y                      # derivada de la entropía cruzada respecto a z
w = w - eta * grad * x
b = b - eta * grad
p = sigmoide(w @ x + b)
print("Pesos nuevos:", w.round(4), " sesgo:", round(b, 4))
print(f"Después: p = {p:.4f}   pérdida = {-np.log(p):.4f}")
# %% [md] ## 3. Caso: clasificación de tumores
# %% datos
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                          # 1 = maligno
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=42)
print("Entrenamiento:", X_tr.shape, " prueba:", X_te.shape,
      " proporción de malignos:", y.mean().round(3))
# %% modelos
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
import pandas as pd

modelos = {
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Bosque aleatorio": RandomForestClassifier(n_estimators=300, random_state=0),
    "Red neuronal (16, 8)": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16, 8), early_stopping=True, validation_fraction=0.15,
        max_iter=2000, random_state=0)),
    "Red sin escalar": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0),
}
filas = []
for nombre, m in modelos.items():
    m.fit(X_tr, y_tr)
    prob = m.predict_proba(X_te)[:, 1]
    filas.append({"modelo": nombre, "exactitud": accuracy_score(y_te, prob > 0.5),
                  "sensibilidad": recall_score(y_te, prob > 0.5),
                  "ROC-AUC": roc_auc_score(y_te, prob)})
print(pd.DataFrame(filas).round(3).to_string(index=False))
# %% parametros
red = modelos["Red neuronal (16, 8)"][-1]
n_par = sum(W.size for W in red.coefs_) + sum(v.size for v in red.intercepts_)
print("Capas:", [W.shape for W in red.coefs_])
print("Parámetros entrenables:", n_par, "  épocas:", red.n_iter_)
# %% sobreajuste
from sklearn.model_selection import cross_val_score
filas = []
for capas, alfa, es in [((256, 256), 1e-6, False), ((256, 256), 1.0, False), ((256, 256), 1e-6, True)]:
    m = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=capas, alpha=alfa,
                      early_stopping=es, max_iter=3000, random_state=0)).fit(X_tr, y_tr)
    filas.append({"configuración": f"{capas}, alpha={alfa}, early_stopping={es}",
                  "pérdida final": m[-1].loss_,
                  "exactitud entrenamiento": m.score(X_tr, y_tr),
                  "exactitud prueba": m.score(X_te, y_te)})
print(pd.DataFrame(filas).round(4).to_string(index=False))
# %% [fig]
fig, (a, bb) = plt.subplots(1, 2, figsize=(9, 3))
a.plot(red.loss_curve_, color=PET); a.set_xlabel("Época"); a.set_ylabel("Pérdida (entrenamiento)"); a.set_title("Curva de pérdida")
bb.plot(red.validation_scores_, color=AMB); bb.set_xlabel("Época"); bb.set_ylabel("Exactitud (validación)"); bb.set_title("Validación y parada temprana")
bb.axvline(np.argmax(red.validation_scores_), color="#999", ls="--", lw=1)
fig.tight_layout(); fig.savefig(FIG + "f22_curvas.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 4. La misma red en Keras (para Google Colab)
```python
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
esc = StandardScaler().fit(X_tr)
modelo = keras.Sequential([
    keras.Input(shape=(30,)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(8, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")])
modelo.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
parada = keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)
hist = modelo.fit(esc.transform(X_tr), y_tr, validation_split=0.15,
                  epochs=500, batch_size=32, callbacks=[parada], verbose=0)
print(modelo.evaluate(esc.transform(X_te), y_te, verbose=0))
```
# %% [md] ## Ejercicio
Cambie la arquitectura a una sola capa de 4 neuronas y a tres capas de 64. ¿Cambia la exactitud en prueba? ¿Y el número de parámetros?
