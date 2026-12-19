# %% [md] Segmentación y detección de patrones
# %% [md] ## 1. Datos de clientes (simulados)
Cada cliente se describe con tres variables RFM: recencia (días desde la última compra), frecuencia (compras al año) y monto (gasto anual en miles de pesos).
# %% datos
import numpy as np
import pandas as pd

rng = np.random.default_rng(21)
grupos = {  # (n, recencia, frecuencia, monto)
    "frecuentes": (150, 12, 40, 28),
    "ocasionales": (200, 60, 12, 9),
    "grandes compras": (80, 35, 8, 45),
    "en riesgo": (120, 200, 4, 5),
}
partes = []
for g, (n, r, f, m) in grupos.items():
    partes.append(pd.DataFrame({
        "recencia": rng.gamma(6, r / 6, n).round(),
        "frecuencia": rng.poisson(f, n),
        "monto": rng.gamma(8, m / 8, n).round(1),
        "grupo_real": g}))
clientes = pd.concat(partes, ignore_index=True)
extremos = pd.DataFrame({"recencia": [3, 5, 2], "frecuencia": [160, 140, 180],
                         "monto": [210.0, 190.0, 260.0], "grupo_real": "atípico"})
clientes = pd.concat([clientes, extremos], ignore_index=True)
X = clientes[["recencia", "frecuencia", "monto"]]
print(clientes.shape)
print(X.describe().round(1))
# %% kmeans_k
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

Z = StandardScaler().fit_transform(X)
filas = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    filas.append({"k": k, "inercia": km.inertia_,
                  "silueta": silhouette_score(Z, km.labels_)})
eleccion = pd.DataFrame(filas).round(3)
print(eleccion.to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, ACE, AMB = "#0F4C5C", "#5E8196", "#C8893A"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3))
a.plot(eleccion.k, eleccion.inercia, "o-", color=PET); a.set_xlabel("k"); a.set_ylabel("Inercia (SSE)")
a.set_title("Método del codo")
b.plot(eleccion.k, eleccion.silueta, "o-", color=AMB); b.set_xlabel("k"); b.set_ylabel("Silueta media")
b.set_title("Coeficiente de silueta")
fig.tight_layout(); fig.savefig(FIG + "f21_codo.pdf", bbox_inches="tight"); plt.close(fig)
# %% perfiles
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Z)
clientes["segmento"] = km.labels_
perfil = (clientes.groupby("segmento")[["recencia", "frecuencia", "monto"]]
          .median().assign(clientes=clientes.segmento.value_counts()))
print(perfil.round(1))
print(pd.crosstab(clientes.grupo_real, clientes.segmento))
# %% jerarquico
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

ward = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(Z)
print("Acuerdo K-Means vs. Ward (ARI):",
      round(adjusted_rand_score(km.labels_, ward.labels_), 3))
print("K-Means vs. grupos simulados (ARI):",
      round(adjusted_rand_score(clientes.grupo_real, km.labels_), 3))
# %% dbscan
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

dist, _ = NearestNeighbors(n_neighbors=6).fit(Z).kneighbors(Z)
k_dist = np.sort(dist[:, -1])
print("Distancia al 6.º vecino, percentiles 50/90/97:",
      np.percentile(k_dist, [50, 90, 97]).round(2))
db = DBSCAN(eps=0.6, min_samples=6).fit(Z)
etiquetas = pd.Series(db.labels_)
print("Clústeres encontrados:", etiquetas[etiquetas >= 0].nunique())
print("Puntos de ruido:", (etiquetas == -1).sum())
print("¿Los 3 clientes extremos son ruido?",
      bool((etiquetas.iloc[-3:] == -1).all()))
# %% pca
from sklearn.decomposition import PCA

pca = PCA(n_components=2).fit(Z)
P = pca.transform(Z)
print("Varianza explicada:", pca.explained_variance_ratio_.round(3),
      "acumulada:", pca.explained_variance_ratio_.sum().round(3))
# %% [fig]
colores = [PET, ACE, AMB, "#9BB37E"]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6))
for s in range(4):
    m = km.labels_ == s
    a.scatter(P[m, 0], P[m, 1], s=10, color=colores[s], label=f"Segmento {s}", alpha=0.8)
a.set_xlabel("CP1"); a.set_ylabel("CP2"); a.set_title("K-Means (k = 4) en el plano PCA"); a.legend(fontsize=7, frameon=False)
r = db.labels_ == -1
b.scatter(P[~r, 0], P[~r, 1], s=10, color=ACE, alpha=0.6, label="en un clúster")
b.scatter(P[r, 0], P[r, 1], s=22, color="#B03A2E", marker="x", label="ruido")
b.set_xlabel("CP1"); b.set_title("DBSCAN: puntos de ruido"); b.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIG + "f21_pca.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 2. Reglas de asociación
# %% asociacion
from itertools import combinations

tickets = [{"pan", "leche"}, {"pan", "pañales", "cerveza", "huevo"},
           {"leche", "pañales", "cerveza", "refresco"},
           {"pan", "leche", "pañales", "cerveza"},
           {"pan", "leche", "pañales", "refresco"}]
n = len(tickets)
soporte = lambda c: sum(c <= t for t in tickets) / n
productos = sorted(set().union(*tickets))
reglas = []
for a, b in combinations(productos, 2):
    for x, y in [(a, b), (b, a)]:
        s_xy = soporte({x, y})
        if s_xy >= 0.4:
            conf = s_xy / soporte({x})
            reglas.append({"regla": f"{x} -> {y}", "soporte": s_xy,
                           "confianza": conf, "lift": conf / soporte({y})})
tabla_reglas = pd.DataFrame(reglas).sort_values(["lift", "confianza"], ascending=False)
print(tabla_reglas.head(6).round(2).to_string(index=False))
# %% [md] ## 3. Detección de anomalías
# %% anomalias
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

iso = IsolationForest(contamination=0.02, random_state=0).fit(Z)
clientes["iso"] = iso.predict(Z) == -1
clientes["lof"] = LocalOutlierFactor(n_neighbors=20, contamination=0.02).fit_predict(Z) == -1
print(pd.crosstab(clientes.iso, clientes.lof, rownames=["Isolation Forest"], colnames=["LOF"]))
print("Extremos detectados por Isolation Forest:", int(clientes.iso.iloc[-3:].sum()), "de 3")
print(clientes.loc[clientes.iso, ["recencia", "frecuencia", "monto", "grupo_real"]]
      .sort_values("monto", ascending=False).head(6))
# %% limpio
limpios = clientes[~clientes.iso].copy()
Zl = StandardScaler().fit_transform(limpios[["recencia", "frecuencia", "monto"]])
km_l = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Zl)
limpios["segmento"] = km_l.labels_
print(limpios.groupby("segmento")[["recencia", "frecuencia", "monto"]].median()
      .assign(clientes=limpios.segmento.value_counts()).round(1))
print("ARI contra los grupos simulados:",
      round(adjusted_rand_score(limpios.grupo_real, km_l.labels_), 3))
# %% [md] ## Ejercicio
Repita el análisis con `k = 3` y `k = 5`. ¿Qué segmento se divide o se fusiona? ¿Cuál solución es más útil para una campaña de mercadotecnia?
