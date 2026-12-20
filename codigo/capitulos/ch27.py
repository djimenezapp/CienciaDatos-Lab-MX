# %% [md] Ciencia de datos espaciales
# %% [md] ## 1. Coordenadas y distancias
# %% haversine
import numpy as np
import pandas as pd
def haversine(lat1, lon1, lat2, lon2, R=6371.0):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))
zocalo, cu = (19.4326, -99.1332), (19.3320, -99.1870)
print(f"Zócalo – Ciudad Universitaria: {haversine(*zocalo, *cu):.2f} km")
print(f"Ciudad de México – Monterrey: {haversine(19.4326, -99.1332, 25.6866, -100.3161):.0f} km")
# %% proyeccion
import geopandas as gpd
from shapely.geometry import Point
pts = gpd.GeoSeries([Point(zocalo[::-1]), Point(cu[::-1])], crs="EPSG:4326")
utm = pts.to_crs("EPSG:32614")
print(utm.round(0).to_string())
print(f"Distancia euclidiana en UTM 14N: {utm.iloc[0].distance(utm.iloc[1]) / 1000:.2f} km")
print(f"'Distancia' en grados sin proyectar: {pts.iloc[0].distance(pts.iloc[1]):.4f}  (no son kilómetros)")
# %% [md] ## 2. Una ciudad simulada: rejilla de 15 × 15 zonas
# %% rejilla
from shapely.geometry import box
rng = np.random.default_rng(27)
L, lado = 15, 1000.0
x0, y0 = 480000, 2135000
celdas = [box(x0 + j * lado, y0 + i * lado, x0 + (j + 1) * lado, y0 + (i + 1) * lado) for i in range(L) for j in range(L)]
zonas = gpd.GeoDataFrame({"zona": range(L * L)}, geometry=celdas, crs="EPSG:32614")
cx, cy = zonas.centroid.x.values, zonas.centroid.y.values
d1 = np.hypot(cx - (x0 + 4000), cy - (y0 + 10000)); d2 = np.hypot(cx - (x0 + 11500), cy - (y0 + 4000))
zonas["poblacion"] = rng.integers(2000, 8000, L * L)
riesgo = 0.002 + 0.010 * np.exp(-(d1 / 2500) ** 2) + 0.007 * np.exp(-(d2 / 2000) ** 2)
# casos individuales con ubicación puntual
n_casos = rng.poisson(zonas.poblacion * riesgo)
xs = np.concatenate([rng.uniform(g.bounds[0], g.bounds[2], k) for g, k in zip(zonas.geometry, n_casos)])
ys = np.concatenate([rng.uniform(g.bounds[1], g.bounds[3], k) for g, k in zip(zonas.geometry, n_casos)])
casos = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xs, ys), crs="EPSG:32614")
print(f"{len(zonas)} zonas, {len(casos)} casos")
# %% union
union = gpd.sjoin(casos, zonas[["zona", "geometry"]], predicate="within")
conteo = union.groupby("zona").size()
zonas["casos"] = conteo.reindex(zonas.zona, fill_value=0).values
zonas["tasa"] = 1000 * zonas.casos / zonas.poblacion
print(zonas[["zona", "poblacion", "casos", "tasa"]].head().round(2).to_string(index=False))
print("Tasa media por 1000 habitantes:", round(zonas.tasa.mean(), 2))
# %% [md] ## 3. Autocorrelación espacial: índice de Moran
# %% moran_mano
x = np.array([10, 8, 2, 1.0])
W = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)
z = x - x.mean()
I = len(x) / W.sum() * (z @ W @ z) / (z @ z)
print(f"Media = {x.mean()}, desviaciones = {z},  I = {I:.3f}")
# %% moran
def pesos_reina(gdf):
    vec = gdf.geometry.apply(lambda g: gdf.index[gdf.geometry.touches(g)].tolist())
    W = np.zeros((len(gdf), len(gdf)))
    for i, js in enumerate(vec): W[i, js] = 1
    return W / W.sum(1, keepdims=True)
Wz = pesos_reina(zonas)
def moran(y, W):
    z = y - y.mean(); return len(y) / W.sum() * (z @ W @ z) / (z @ z)
I_obs = moran(zonas.tasa.values, Wz)
perm = np.array([moran(rng.permutation(zonas.tasa.values), Wz) for _ in range(999)])
p = (1 + (perm >= I_obs).sum()) / 1000
print(f"I de Moran = {I_obs:.3f}   E[I] = {-1 / (len(zonas) - 1):.3f}   p (999 permutaciones) = {p:.3f}")
print(f"Con valores al azar: I medio = {perm.mean():.3f}, percentil 95 = {np.percentile(perm, 95):.3f}")
# %% lisa
zv = (zonas.tasa - zonas.tasa.mean()) / zonas.tasa.std()
rez = Wz @ zv.values
Ii = zv.values * rez
perm_i = np.empty((999, len(zonas)))
vals = zv.values
for k in range(999):
    rez_p = Wz @ rng.permutation(vals); perm_i[k] = vals * rez_p
p_i = (1 + (np.abs(perm_i) >= np.abs(Ii)).sum(0)) / 1000
tipo = np.select([(zv > 0) & (rez > 0), (zv < 0) & (rez < 0), (zv > 0) & (rez < 0), (zv < 0) & (rez > 0)],
                 ["alto-alto", "bajo-bajo", "alto-bajo", "bajo-alto"], "")
zonas["lisa"] = np.where(p_i < 0.05, tipo, "no significativo")
print(zonas.lisa.value_counts().to_string())
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
FIG = "../../libro/figuras/"
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
casos.sample(1500, random_state=0).plot(ax=axs[0], markersize=1, color="#0F4C5C")
zonas.boundary.plot(ax=axs[0], linewidth=0.2, color="#999999"); axs[0].set_title("Casos (muestra de 1500)", fontsize=9)
zonas.plot(column="tasa", cmap="YlOrBr", legend=True, ax=axs[1], legend_kwds={"shrink": 0.7})
axs[1].set_title("Tasa por 1000 habitantes", fontsize=9)
col = {"alto-alto": "#B03A2E", "bajo-bajo": "#5E8196", "alto-bajo": "#E8A59C", "bajo-alto": "#A9C4D3", "no significativo": "#EEEEEE"}
zonas.plot(color=zonas.lisa.map(col), edgecolor="white", linewidth=0.3, ax=axs[2])
axs[2].legend(handles=[Patch(color=c, label=k) for k, c in col.items() if k in set(zonas.lisa)], fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
axs[2].set_title("Agrupamientos LISA (p < 0.05)", fontsize=9)
for a in axs: a.set_axis_off()
fig.tight_layout(); fig.savefig(FIG + "f27_mapas.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 4. Validación cruzada espacial
# %% vc_espacial
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
Xs = np.column_stack([cx, cy]); ys = zonas.tasa.values
bloque = (np.floor((cx - x0) / 5000) * 3 + np.floor((cy - y0) / 5000)).astype(int)
rf = RandomForestRegressor(300, random_state=0)
r_azar = cross_val_score(rf, Xs, ys, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
r_bloq = cross_val_score(rf, Xs, ys, cv=GroupKFold(5), groups=bloque, scoring="r2")
print(f"R² con pliegues al azar:     {r_azar.mean():.3f}")
print(f"R² con bloques espaciales:   {r_bloq.mean():.3f}")
# %% [md] ## Ejercicio
Repita el índice de Moran con pesos de tipo torre (solo vecinos que comparten un lado). ¿Cambia la conclusión?
