# %% [md] Datos no estructurados: texto e imágenes
# %% [md] ## 1. Del texto a una tabla
# %% tokens
import re
import numpy as np
import pandas as pd
docs = ["El envío llegó rápido y el producto es excelente",
        "El producto llegó roto y el envío tardó mucho",
        "Excelente atención, el producto es tal como se describe"]
def tokenizar(t):
    return re.findall(r"[a-záéíóúüñ]+", t.lower())
print([tokenizar(d) for d in docs])
# %% bolsa
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
vacias = ["el", "y", "es", "se", "como", "tal", "mucho"]
cv = CountVectorizer(stop_words=vacias)
bolsa = pd.DataFrame(cv.fit_transform(docs).toarray(), columns=cv.get_feature_names_out(), index=["d1", "d2", "d3"])
print(bolsa.to_string())
# %% tfidf
tf = TfidfVectorizer(stop_words=vacias)
M = pd.DataFrame(tf.fit_transform(docs).toarray(), columns=tf.get_feature_names_out(), index=["d1", "d2", "d3"])
print(M.round(3).to_string())
print("idf:", dict(zip(tf.get_feature_names_out(), tf.idf_.round(3))))
# %% [md] ## 2. Clasificar reseñas (datos simulados)
# %% resenas
rng = np.random.default_rng(23)
pos = ["excelente", "rápido", "recomiendo", "bueno", "perfecto", "calidad", "contento", "llegó a tiempo", "funciona bien", "buen precio"]
neg = ["roto", "tardó", "malo", "devolución", "defectuoso", "nunca llegó", "pésimo", "no funciona", "caro", "decepcionado"]
neu = ["producto", "envío", "caja", "paquete", "tienda", "pedido", "color", "talla", "entrega", "vendedor"]
def resena(y):
    fuente = pos if y == 1 else neg
    otra = neg if y == 1 else pos
    palabras = list(rng.choice(fuente, rng.integers(1, 4))) + list(rng.choice(neu, rng.integers(2, 5)))
    if rng.random() < 0.25: palabras += list(rng.choice(otra, 1))
    if rng.random() < 0.15: palabras = ["no"] + palabras
    rng.shuffle(palabras); return " ".join(palabras)
y = rng.integers(0, 2, 2000)
textos = [resena(v) for v in y]
for t, v in list(zip(textos, y))[:4]: print(v, "|", t)
# %% modelo_texto
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
Xa, Xb, ya, yb = train_test_split(textos, y, test_size=0.25, stratify=y, random_state=0)
for nombre, m in [("Naive Bayes + conteos", make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB())),
                  ("logística + TF-IDF", make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)))]:
    print(f"{nombre:22s} exactitud (VC 5) = {cross_val_score(m, Xa, ya, cv=5).mean():.3f}")
mod = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000)).fit(Xa, ya)
print(f"Exactitud en prueba = {mod.score(Xb, yb):.3f}")
coef = pd.Series(mod[-1].coef_[0], index=mod[0].get_feature_names_out()).sort_values()
print("Más negativas:", list(coef.index[:5])); print("Más positivas:", list(coef.index[-5:]))
# %% busqueda_sem
from sklearn.metrics.pairwise import cosine_similarity
vec = mod[0]
consulta = vec.transform(["el paquete llegó roto"])
sim = cosine_similarity(consulta, vec.transform(Xa)).ravel()
for i in sim.argsort()[::-1][:3]: print(f"{sim[i]:.3f} | {Xa[i]}")
# %% [md] ## 3. Imágenes como arreglos
# %% imagen
from sklearn.datasets import load_digits
dig = load_digits()
print("Forma del conjunto:", dig.images.shape, "  valores de", dig.images.min(), "a", dig.images.max())
print(dig.images[0].astype(int))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
fig, axs = plt.subplots(1, 8, figsize=(8, 1.3))
for ax, img, t in zip(axs, dig.images, dig.target):
    ax.imshow(img, cmap="Blues"); ax.set_title(str(t), fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig(FIG + "f23_digitos.pdf", bbox_inches="tight"); plt.close(fig)
# %% modelo_img
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
Xi, Xj, yi, yj = train_test_split(dig.data, dig.target, test_size=0.3, stratify=dig.target, random_state=0)
for k in [5, 10, 20, 40, 64]:
    m = make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(max_iter=3000)).fit(Xi, yi)
    print(f"{k:2d} componentes: exactitud = {m.score(Xj, yj):.3f}")
m = make_pipeline(StandardScaler(), PCA(20, random_state=0), LogisticRegression(max_iter=3000)).fit(Xi, yi)
cm = confusion_matrix(yj, m.predict(Xj)); np.fill_diagonal(cm, 0)
i, j = np.unravel_index(cm.argmax(), cm.shape); print(f"Confusión más frecuente: {i} clasificado como {j} ({cm[i, j]} veces)")
# %% [md] ## Ejercicio
Agregue a las reseñas la negación "no" como bigrama (`no funciona`, `no recomiendo`). ¿Qué pasa si quita los bigramas del modelo?
