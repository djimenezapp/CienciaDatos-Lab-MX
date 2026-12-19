# %% [md] Objetos, atributos y tipos de datos
# %% [md] ## 1. Objetos y atributos
Un pequeño registro de pacientes (datos ficticios). Cada fila es un objeto y cada columna, un atributo.
# %% tabla
import numpy as np
import pandas as pd

pacientes = pd.DataFrame({
    "id": [101, 102, 103, 104, 105],
    "sexo": ["M", "H", "M", "M", "H"],
    "codigo_postal": [7738, 9800, 6700, 7738, 4510],
    "dolor": ["leve", "leve", "moderado", "intenso", "intenso"],
    "fecha_ingreso": ["2026-01-12", "2026-01-15", "2026-02-02", "2026-02-20", "2026-03-01"],
    "temperatura_c": [36.8, 38.5, 37.2, 39.1, 36.5],
    "peso_kg": [62.0, 81.5, 70.2, 58.4, 90.3],
    "visitas": [1, 3, 0, 2, 5],
})
print(pacientes)
print(pacientes.dtypes)
# %% engano
print("Media del código postal:", pacientes["codigo_postal"].mean())
print("Media del id:", pacientes["id"].mean())
# %% tipos
from pandas.api.types import CategoricalDtype

orden_dolor = CategoricalDtype(["leve", "moderado", "intenso"], ordered=True)
pacientes = pacientes.astype({"id": "string", "codigo_postal": "string",
                              "sexo": "category", "dolor": orden_dolor})
pacientes["codigo_postal"] = pacientes["codigo_postal"].str.zfill(5)   # recupera el cero inicial
pacientes["fecha_ingreso"] = pd.to_datetime(pacientes["fecha_ingreso"])
print(pacientes.dtypes)
print("Códigos postales:", pacientes["codigo_postal"].tolist())
print("Pacientes con dolor mayor que leve:", (pacientes["dolor"] > "leve").sum())
# %% [md] ## 2. Operaciones permitidas según la escala
# %% operaciones
print("Nominal  (sexo)   -> moda:", pacientes["sexo"].mode()[0],
      "| conteos:", pacientes["sexo"].value_counts().to_dict())
codigos = pacientes["dolor"].cat.codes
print("Ordinal  (dolor)  -> mediana:", pacientes["dolor"].cat.categories[int(codigos.median())],
      "| máximo:", pacientes["dolor"].max())
dias = (pacientes["fecha_ingreso"] - pacientes["fecha_ingreso"].min()).dt.days
print("Intervalo (fecha) -> días desde el primer ingreso:", dias.tolist())
print("Razón    (peso)   -> media:", pacientes["peso_kg"].mean().round(1),
      "| cociente máx/mín:", round(pacientes["peso_kg"].max() / pacientes["peso_kg"].min(), 2))
# %% temperatura
c = np.array([10.0, 20.0])
f = c * 9 / 5 + 32
k = c + 273.15
print(f"Celsius:    {c}  cociente = {c[1] / c[0]:.3f}")
print(f"Fahrenheit: {f}  cociente = {f[1] / f[0]:.3f}")
print(f"Kelvin:     {k}  cociente = {k[1] / k[0]:.3f}")
print("Diferencias:", c[1] - c[0], "°C =", f[1] - f[0], "°F =", k[1] - k[0], "K")
# %% ordinal
dolor = pd.Series(["leve", "leve", "moderado", "intenso", "intenso"])
for nombre, codigo in {"1-2-3": {"leve": 1, "moderado": 2, "intenso": 3},
                       "1-2-10": {"leve": 1, "moderado": 2, "intenso": 10}}.items():
    v = dolor.map(codigo)
    print(f"Codificación {nombre}: media = {v.mean():.1f}   mediana = {v.median():.0f}")
# %% [md] ## 3. Atributos asimétricos y datos dispersos
# %% documentos
from sklearn.feature_extraction.text import CountVectorizer

textos = ["el metro de la ciudad presenta retrasos en la línea tres",
          "la calidad del aire en la ciudad empeora por la mañana",
          "nuevo tramo de la línea doce del metro",
          "aumenta el ozono y la calidad del aire es mala"]
cv = CountVectorizer(stop_words=["el", "la", "de", "en", "del", "por", "y", "es"])
M = cv.fit_transform(textos)
dt = pd.DataFrame(M.toarray(), columns=cv.get_feature_names_out())
print(dt.iloc[:, :9])
print("Términos:", M.shape[1], "  celdas en cero:", f"{100 * (1 - M.nnz / np.prod(M.shape)):.1f} %")
# %% transacciones
from sklearn.preprocessing import MultiLabelBinarizer

tickets = [["pan", "leche"], ["pan", "pañales", "cerveza", "huevo"],
           ["leche", "pañales", "cerveza", "refresco"]]
mlb = MultiLabelBinarizer()
binaria = pd.DataFrame(mlb.fit_transform(tickets), columns=mlb.classes_,
                       index=["t1", "t2", "t3"])
print(binaria)
# %% [md] ## 4. La maldición de la dimensionalidad
# %% dimension
from scipy.spatial.distance import pdist

rng = np.random.default_rng(5)
filas = []
for d in [2, 5, 10, 50, 100, 500]:
    dist = pdist(rng.random((500, d)))
    filas.append({"dimensiones": d, "dist_min": dist.min(), "dist_max": dist.max(),
                  "contraste": np.log10((dist.max() - dist.min()) / dist.min())})
dimension = pd.DataFrame(filas)
print(dimension.round(3).to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
PET, AMB = "#0F4C5C", "#C8893A"
fig, ax = plt.subplots(figsize=(5.5, 2.8))
ax.plot(dimension.dimensiones, dimension.contraste, "o-", color=PET)
ax.set_xscale("log"); ax.set_xlabel("Número de dimensiones (escala log)")
ax.set_ylabel(r"$\log_{10}\,[(d_{máx}-d_{mín})/d_{mín}]$")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG + "f05_dimension.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Ejercicio
Agregue al registro de pacientes una columna `tipo_sangre` y otra `satisfaccion` (escala de 1 a 5). Asígneles el tipo de pandas adecuado y calcule el estadístico que tenga sentido para cada una.
