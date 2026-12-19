# %% [md] Medidas de similitud y distancia
# %% [md] ## 1. Distancias entre dos estudiantes (ejercicio 2.4.1)
# %% dos
import numpy as np
import pandas as pd
from scipy.spatial import distance

a = np.array([20, 8.5])      # (edad, promedio)
b = np.array([23, 7.2])
print("Euclidiana:", round(distance.euclidean(a, b), 3))
print("Manhattan: ", round(distance.cityblock(a, b), 3))
print("Chebyshev: ", round(distance.chebyshev(a, b), 3))
# %% [md] ## 2. Matriz de distancias (ejercicio 2.4.2 y mini-reto)
# %% matriz
df = pd.DataFrame({
    "edad": [19, 22, 20, 21, 23, 20, 19, 24],
    "promedio": [8.2, 7.5, 9.1, 6.8, 8.9, 7.0, 9.5, 8.0],
    "carrera": ["ISC", "ISC", "IIA", "ISC", "IIA", "IIA", "ISC", "ISC"],
    "becado": [True, False, True, False, True, False, True, False],
}, index=range(1, 9))
X = df[["edad", "promedio"]].to_numpy(float)
D = pd.DataFrame(distance.squareform(distance.pdist(X)), index=df.index, columns=df.index)
print(D.round(2).iloc[:5, :5])
def mas_cercano(D):
    M = D.to_numpy().copy(); np.fill_diagonal(M, np.inf)
    i, j = np.unravel_index(M.argmin(), M.shape)
    return D.index[i], D.columns[j], M[i, j]
print("Par más parecido (sin estandarizar): estudiantes %d y %d, d = %.2f" % mas_cercano(D))
print("Más parecido al estudiante 1:", D[1].drop(1).idxmin())
# %% estandarizada
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
Dz = pd.DataFrame(distance.squareform(distance.pdist(Z)), index=df.index, columns=df.index)
print("Par más parecido (estandarizado): estudiantes %d y %d, d = %.2f" % mas_cercano(Dz))
print("Más parecido al estudiante 1:", Dz[1].drop(1).idxmin())
print("Distancias desde el estudiante 1 (original | estandarizada):")
print(pd.DataFrame({"original": D[1], "estandarizada": Dz[1]}).drop(1).round(2).T)
# %% [md] ## 3. Distancia de Mahalanobis
# %% mahalanobis
S = np.array([[0.3, 0.2], [0.2, 0.3]])
VI = np.linalg.inv(S)
A, B, C = np.array([0.5, 0.5]), np.array([0, 1]), np.array([1.5, 1.5])
for nombre, P in [("A-B", B), ("A-C", C)]:
    print(f"{nombre}: euclidiana = {distance.euclidean(A, P):.3f}   "
          f"Mahalanobis² = {distance.mahalanobis(A, P, VI) ** 2:.1f}")
# %% [md] ## 4. Atributos binarios: SMC y Jaccard
# %% binarios
x = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 1])
f11 = np.sum((x == 1) & (y == 1)); f00 = np.sum((x == 0) & (y == 0))
f10 = np.sum((x == 1) & (y == 0)); f01 = np.sum((x == 0) & (y == 1))
print(f"f11={f11} f00={f00} f10={f10} f01={f01}")
print("SMC     =", (f11 + f00) / len(x))
print("Jaccard =", 1 - distance.jaccard(x, y))
# %% [md] ## 5. Similitud del coseno (ejercicio 2.4.3)
# %% coseno
d1 = np.array([3, 2, 0, 5, 0, 0, 0, 2, 0, 0])
d2 = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 2])
cos = lambda p, q: p @ q / (np.linalg.norm(p) * np.linalg.norm(q))
print("cos(d1, d2) =", round(cos(d1, d2), 4))
u, v, w = np.array([1, 2, 3]), np.array([2, 4, 6]), np.array([1, 0, 0])
print("cos(u, v) =", round(cos(u, v), 4), "  cos(u, w) =", round(cos(u, w), 4))
print("euclidiana(u, v) =", round(distance.euclidean(u, v), 3))
# %% [md] ## 6. Correlación y sus límites
# %% correlacion
xs = np.arange(-3, 4); ys = xs ** 2
print("x =", xs.tolist(), " y = x² =", ys.tolist())
print("Correlación de Pearson:", round(np.corrcoef(xs, ys)[0, 1], 3))
# %% comparacion
x = np.array([1, 2, 4, 3, 0, 0, 0]); y = np.array([1, 2, 3, 4, 0, 0, 0])
filas = []
for nombre, yy in [("y", y), ("y × 2", 2 * y), ("y + 5", y + 5)]:
    filas.append({"comparación": f"x con {nombre}", "coseno": cos(x, yy),
                  "correlación": np.corrcoef(x, yy)[0, 1],
                  "euclidiana": distance.euclidean(x, yy)})
print(pd.DataFrame(filas).round(4).to_string(index=False))
# %% [md] ## 7. Entropía e información mutua
# %% entropia
def entropia(conteos):
    p = np.asarray(conteos, float); p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())
print("H(color de cabello) =", round(entropia([75, 15, 5, 0, 5]), 4),
      "  máximo posible =", round(np.log2(5), 4))
tabla = pd.DataFrame({"A": [5, 30], "B": [30, 20], "C": [10, 5]}, index=["Licenciatura", "Posgrado"])
H_e, H_c, H_ec = entropia(tabla.sum(axis=1)), entropia(tabla.sum(axis=0)), entropia(tabla.to_numpy().ravel())
print(f"H(estatus) = {H_e:.4f}   H(calificación) = {H_c:.4f}   H(conjunta) = {H_ec:.4f}")
print(f"Información mutua = {H_e + H_c - H_ec:.4f}")
# %% [md] ## 8. Atributos mixtos: similitud de Gower
# %% gower
rangos = df[["edad", "promedio"]].max() - df[["edad", "promedio"]].min()
def gower(i, j):
    s_num = 1 - (df.loc[i, ["edad", "promedio"]] - df.loc[j, ["edad", "promedio"]]).abs() / rangos
    s_cat = [float(df.loc[i, c] == df.loc[j, c]) for c in ["carrera", "becado"]]
    return (s_num.sum() + sum(s_cat)) / 4
sim1 = pd.Series({j: gower(1, j) for j in df.index if j != 1}).sort_values(ascending=False)
print(sim1.round(3).to_string())
# %% [md] ## Ejercicio
Cambie los puntos `a` y `b` del ejercicio 2.4.1 y compare cuál distancia crece más. Después, repita el mini-reto con las variables estandarizadas.
