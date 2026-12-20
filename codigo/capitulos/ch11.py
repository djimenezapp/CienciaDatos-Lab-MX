# %% [md] Valores atípicos y registros duplicados
# %% [md] ## 1. Z-score (ejemplo del curso)
# %% zscore
import numpy as np
import pandas as pd

datos = np.array([10, 12, 14, 16, 18])
x = 25
for nombre, s in [("poblacional (ddof=0)", datos.std()), ("muestral (ddof=1)", datos.std(ddof=1))]:
    print(f"σ {nombre}: {s:.2f}   z = {(x - datos.mean()) / s:.2f}")
# %% enmascaramiento
v = np.array([10, 12, 14, 15, 13, 11, 12, 14, 120])
z = (v - v.mean()) / v.std(ddof=1)
mad = np.median(np.abs(v - np.median(v)))
z_rob = (v - np.median(v)) / (1.4826 * mad)
print(f"z clásico del 120: {z[-1]:.2f}    z robusto del 120: {z_rob[-1]:.1f}")
# %% [md] ## 2. IQR frente a z-score en una variable asimétrica
# %% univariado
rng = np.random.default_rng(11)
ingreso = pd.Series(rng.lognormal(9.7, 0.6, 2000))
q1, q3 = ingreso.quantile([0.25, 0.75])
iqr = q3 - q1
fuera_iqr = (ingreso < q1 - 1.5 * iqr) | (ingreso > q3 + 1.5 * iqr)
fuera_z = ((ingreso - ingreso.mean()) / ingreso.std()).abs() > 3
log_i = np.log(ingreso)
fuera_zlog = ((log_i - log_i.mean()) / log_i.std()).abs() > 3
print(f"Atípicos por IQR: {fuera_iqr.sum()}   por |z| > 3: {fuera_z.sum()}   "
      f"por |z| > 3 en log(ingreso): {fuera_zlog.sum()}")
# %% [md] ## 3. Atípicos multivariados: Mahalanobis
# %% mahalanobis
from scipy.stats import chi2
n = 500
estatura = rng.normal(165, 9, n)
peso = -95 + 0.95 * estatura + rng.normal(0, 7, n)
cuerpo = pd.DataFrame({"estatura": estatura, "peso": peso})
cuerpo.loc[n] = [185, 52]          # alto y muy delgado: no es extremo en ninguna variable sola
zc = (cuerpo - cuerpo.mean()) / cuerpo.std()
print("z del caso nuevo:", zc.iloc[-1].round(2).to_dict())
mu = cuerpo.mean().to_numpy()
VI = np.linalg.inv(np.cov(cuerpo.T))
dif = cuerpo.to_numpy() - mu
D2 = np.einsum("ij,jk,ik->i", dif, VI, dif)
umbral = chi2.ppf(0.999, df=2)
print(f"Umbral χ²(2; 0.999) = {umbral:.2f}")
print(f"D² del caso nuevo = {D2[-1]:.1f}   puntos sobre el umbral: {(D2 > umbral).sum()}")
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, GRI, ROJ = "#0F4C5C", "#BBBBBB", "#B03A2E"
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.scatter(cuerpo.estatura[:-1], cuerpo.peso[:-1], s=8, color=GRI)
ax.scatter([185], [52], s=60, color=ROJ, marker="x", label="caso nuevo")
gx, gy = np.meshgrid(np.linspace(135, 195, 200), np.linspace(20, 110, 200))
G = np.stack([gx.ravel() - mu[0], gy.ravel() - mu[1]], 1)
dd = np.einsum("ij,jk,ik->i", G, VI, G).reshape(gx.shape)
cs = ax.contour(gx, gy, dd, levels=[chi2.ppf(q, 2) for q in (0.9, 0.99, 0.999)], colors=PET, linewidths=0.8)
ax.clabel(cs, fmt={chi2.ppf(0.9, 2): "90 %", chi2.ppf(0.99, 2): "99 %", chi2.ppf(0.999, 2): "99.9 %"}, fontsize=7)
for b in (np.percentile(cuerpo.estatura, [0.15, 99.85])): ax.axvline(b, color="#999", ls=":", lw=0.8)
for b in (np.percentile(cuerpo.peso, [0.15, 99.85])): ax.axhline(b, color="#999", ls=":", lw=0.8)
ax.set_xlabel("Estatura (cm)"); ax.set_ylabel("Peso (kg)"); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + "f11_mahalanobis.pdf", bbox_inches="tight"); plt.close(fig)
# %% isolation
from sklearn.ensemble import IsolationForest
iso = IsolationForest(contamination=0.01, random_state=0).fit(cuerpo)
puntaje = -iso.score_samples(cuerpo)
print("Caso nuevo marcado por Isolation Forest:", bool(iso.predict(cuerpo)[-1] == -1))
print("Lugar del caso nuevo en el puntaje de anomalía:", int((puntaje >= puntaje[-1]).sum()), "de", len(cuerpo))
# %% [md] ## 4. ¿Qué hacer con los atípicos?
# %% tratamiento
p1, p99 = ingreso.quantile([0.01, 0.99])
opciones = {"sin tratar": ingreso, "eliminar (IQR)": ingreso[~fuera_iqr],
            "winsorizar 1-99 %": ingreso.clip(p1, p99)}
print(pd.DataFrame({k: {"n": len(s), "media": s.mean(), "mediana": s.median(), "desv.": s.std()}
                    for k, s in opciones.items()}).T.round(0))
# %% [md] ## 5. Registros duplicados
# %% duplicados
clientes = pd.DataFrame({
    "nombre": ["Ana López", "ana lopez ", "José Pérez", "Luis Gómez", "José Pérez"],
    "nacimiento": ["1990-05-02", "1990-05-02", "1975-11-20", "1988-03-14", "1975-11-20"],
    "correo": ["ana@correo.mx", "ana.lopez@correo.mx", "jperez@correo.mx", "lg@correo.mx", "jperez@correo.mx"],
})
print("Duplicados exactos:", clientes.duplicated().sum())
import hashlib, unicodedata
def clave(fila):
    nombre = unicodedata.normalize("NFKD", fila["nombre"]).encode("ascii", "ignore").decode()
    texto = " ".join(nombre.lower().split()) + "|" + fila["nacimiento"]
    return hashlib.sha256(texto.encode()).hexdigest()[:12]
clientes["hash"] = clientes.apply(clave, axis=1)
print(clientes[["nombre", "nacimiento", "hash"]])
print("Duplicados por clave normalizada:", clientes["hash"].duplicated().sum())
# %% llave
import sqlite3
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE cliente (curp TEXT PRIMARY KEY, nombre TEXT)")
con.execute("INSERT INTO cliente VALUES ('LOPA900502MDFXXX01', 'Ana López')")
try:
    con.execute("INSERT INTO cliente VALUES ('LOPA900502MDFXXX01', 'ana lopez')")
except sqlite3.IntegrityError as e:
    print("Rechazado por la base de datos:", e)
# %% [md] ## Ejercicio
Agregue al conjunto de estatura y peso un caso de 150 cm y 95 kg. ¿Lo detectan el z-score univariado, Mahalanobis e Isolation Forest?
