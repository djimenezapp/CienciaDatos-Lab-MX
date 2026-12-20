# %% [md] Modelado multidimensional y cubos de datos
# %% [md] **En Google Colab**, si DuckDB no está instalado, ejecute primero: `!pip install duckdb`
# %% [md] ## 0. Sistema transaccional del capítulo 15 (datos simulados)
# %% [nb]
import numpy as np
import pandas as pd
import duckdb

rng = np.random.default_rng(15)
estados = pd.DataFrame({
    "id_estado": range(1, 9),
    "estado": ["Ciudad de México", "México", "Puebla", "Jalisco", "Nuevo León", "Chihuahua", "Yucatán", "Chiapas"],
    "region": ["Centro", "Centro", "Centro", "Occidente", "Norte", "Norte", "Sur", "Sur"]})
clientes = pd.DataFrame({"id_cliente": range(1, 5001),
                         "id_estado": rng.choice(estados.id_estado, 5000, p=[.25, .2, .1, .12, .12, .06, .07, .08]),
                         "segmento": rng.choice(["residencial", "negocio"], 5000, p=[.8, .2])})
agentes = pd.DataFrame({"id_agente": range(1, 31),
                        "agente": [f"Agente {i:02d}" for i in range(1, 31)],
                        "supervisor": np.repeat(["Martínez", "Ramírez", "Hernández"], 10),
                        "turno": np.tile(["matutino", "vespertino"], 15)})
motivos = pd.DataFrame({"id_motivo": range(1, 7),
                        "motivo": ["Aclaración de cobro", "Falla en servicio", "Contratación",
                                   "Cambio de domicilio", "Cancelación", "Información general"],
                        "categoria": ["Facturación", "Técnico", "Ventas", "Trámites", "Ventas", "Información"]})
canales = pd.DataFrame({"id_canal": [1, 2, 3], "canal": ["Teléfono", "Chat", "Correo"]})

n = 40000
inicio = pd.Timestamp("2025-01-01")
contactos = pd.DataFrame({
    "id_contacto": range(1, n + 1),
    "fecha_hora": inicio + pd.to_timedelta(rng.uniform(0, 730, n), unit="D"),
    "id_cliente": rng.integers(1, 5001, n),
    "id_agente": rng.integers(1, 31, n),
    "id_motivo": rng.choice(motivos.id_motivo, n, p=[.3, .25, .1, .1, .1, .15]),
    "id_canal": rng.choice(canales.id_canal, n, p=[.6, .3, .1]),
})
contactos["fecha_hora"] = contactos["fecha_hora"].dt.floor("min")
base = np.array([0, 420, 300, 240, 360, 480, 180])[contactos.id_motivo]
contactos["duracion_seg"] = (base * rng.gamma(4, 0.25, n)).round()
contactos["espera_seg"] = (rng.gamma(2, 45, n) * np.where(contactos.id_canal == 1, 1.0, 0.4)).round()
contactos["resuelto"] = rng.random(n) < np.where(contactos.id_motivo == 2, 0.70, 0.88)
contactos = contactos.sort_values("fecha_hora", ignore_index=True)
contactos["id_contacto"] = range(1, n + 1)
con_encuesta = rng.random(n) < 0.35
encuestas = pd.DataFrame({"id_encuesta": range(1, con_encuesta.sum() + 1),
                          "id_contacto": contactos.id_contacto[con_encuesta].to_numpy()})
r = contactos.set_index("id_contacto").loc[encuestas.id_contacto, "resuelto"].to_numpy()
e = contactos.set_index("id_contacto").loc[encuestas.id_contacto, "espera_seg"].to_numpy()
encuestas["satisfaccion"] = np.clip(np.round(2.6 + 1.6 * r - e / 200 + rng.normal(0, 0.8, len(r))), 1, 5).astype(int)

oltp = duckdb.connect()
for nombre in ["estados", "clientes", "agentes", "motivos", "canales", "contactos", "encuestas"]:
    oltp.register(nombre, globals()[nombre])
# %% [md] ## 1. Modelo estrella
# %% estrella
db = oltp
db.sql("""
CREATE TABLE dim_tiempo AS
SELECT DISTINCT
    CAST(strftime(fecha_hora, '%Y%m%d') AS INTEGER) AS id_fecha,
    CAST(fecha_hora AS DATE)                        AS fecha,
    day(fecha_hora)                                 AS dia,
    month(fecha_hora)                               AS mes,
    quarter(fecha_hora)                             AS trimestre,
    year(fecha_hora)                                AS anio,
    isodow(fecha_hora)                              AS dia_semana
FROM contactos""")
db.sql("""CREATE TABLE dim_cliente AS
          SELECT c.id_cliente, c.segmento, e.estado, e.region
          FROM clientes c JOIN estados e USING (id_estado)""")
db.sql("CREATE TABLE dim_agente AS SELECT * FROM agentes")
db.sql("CREATE TABLE dim_motivo AS SELECT * FROM motivos")
db.sql("CREATE TABLE dim_canal  AS SELECT * FROM canales")
db.sql("""
CREATE TABLE hechos_contacto AS
SELECT CAST(strftime(c.fecha_hora, '%Y%m%d') AS INTEGER) AS id_fecha,
       c.id_cliente, c.id_agente, c.id_motivo, c.id_canal,
       c.duracion_seg, c.espera_seg,
       CAST(c.resuelto AS INTEGER)              AS resuelto,
       CAST(en.id_encuesta IS NOT NULL AS INTEGER) AS con_encuesta,
       en.satisfaccion
FROM contactos c LEFT JOIN encuestas en USING (id_contacto)""")
for t in ["dim_tiempo", "dim_cliente", "dim_agente", "dim_motivo", "dim_canal", "hechos_contacto"]:
    print(f"{t:16s} {db.sql(f'SELECT count(*) FROM {t}').fetchall()[0][0]:>7,} filas")
print(db.sql("SELECT * FROM hechos_contacto LIMIT 3").df().to_string(index=False))
# %% pregunta
print(db.sql("""
SELECT cl.region, ca.canal,
       count(*)                               AS contactos,
       round(avg(h.duracion_seg) / 60, 1)     AS duracion_min,
       round(avg(h.satisfaccion), 2)          AS satisfaccion
FROM hechos_contacto h
JOIN dim_cliente cl USING (id_cliente)
JOIN dim_canal   ca USING (id_canal)
JOIN dim_tiempo  t  USING (id_fecha)
WHERE t.anio = 2026
GROUP BY ALL ORDER BY ALL""").df().head(4).to_string(index=False))
# %% [md] ## 2. Medidas aditivas y no aditivas
# %% aditividad
por_canal = db.sql("""
SELECT ca.canal, count(h.satisfaccion) AS encuestas,
       sum(h.satisfaccion) AS suma, avg(h.satisfaccion) AS promedio
FROM hechos_contacto h JOIN dim_canal ca USING (id_canal)
GROUP BY ALL ORDER BY encuestas DESC""").df()
print(por_canal.round(3).to_string(index=False))
print(f"Promedio de los promedios:        {por_canal.promedio.mean():.3f}")
print(f"Promedio correcto (suma / conteo): {por_canal.suma.sum() / por_canal.encuestas.sum():.3f}")
# %% [md] ## 3. El cubo completo
# %% cubo
cubo = db.sql("""
SELECT cl.region, ca.canal, t.trimestre,
       GROUPING(cl.region, ca.canal, t.trimestre) AS nivel,
       count(*) AS contactos
FROM hechos_contacto h
JOIN dim_cliente cl USING (id_cliente)
JOIN dim_canal   ca USING (id_canal)
JOIN dim_tiempo  t  USING (id_fecha)
WHERE t.anio = 2026
GROUP BY CUBE (cl.region, ca.canal, t.trimestre)""").df()
nombres = {0: "(región, canal, trimestre)", 1: "(región, canal)", 2: "(región, trimestre)", 3: "(región)",
           4: "(canal, trimestre)", 5: "(canal)", 6: "(trimestre)", 7: "() vértice"}
resumen = cubo.groupby("nivel").agg(celdas=("contactos", "size"), total=("contactos", "sum"))
resumen.index = [nombres[i] for i in resumen.index]
print(resumen.to_string())
print("Cuboides:", cubo.nivel.nunique(), "  celdas en total:", len(cubo))
# %% copo
db.sql("CREATE TABLE dim_cliente_cn AS SELECT id_cliente, segmento, id_estado FROM clientes")
db.sql("CREATE TABLE dim_estado AS SELECT * FROM estados")
print(db.sql("""
SELECT e.region, count(*) AS contactos
FROM hechos_contacto h
JOIN dim_cliente_cn c USING (id_cliente)
JOIN dim_estado     e USING (id_estado)
GROUP BY ALL ORDER BY ALL""").df().to_string(index=False))
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FIG = "../../libro/figuras/"
PET, ACE, AMB = "#0F4C5C", "#5E8196", "#C8893A"
fig, ax = plt.subplots(figsize=(9, 5.2))
def tabla(x, y, titulo, campos, color, w=2.3):
    h = 0.32 * (len(campos) + 1)
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.02", fc="white", ec=color, lw=1.5))
    ax.add_patch(FancyBboxPatch((x, y - 0.32), w, 0.32, boxstyle="round,pad=0.02", fc=color, ec=color))
    ax.text(x + w / 2, y - 0.16, titulo, ha="center", va="center", color="white", fontsize=8.5, weight="bold")
    for i, c in enumerate(campos):
        ax.text(x + 0.1, y - 0.32 * (i + 1.5), c, va="center", fontsize=7.5, family="monospace")
    return (x + w / 2, y - h / 2)
hc = tabla(3.4, 3.6, "hechos_contacto", ["id_fecha (FK)", "id_cliente (FK)", "id_agente (FK)", "id_motivo (FK)",
           "id_canal (FK)", "duracion_seg", "espera_seg", "resuelto", "con_encuesta", "satisfaccion"], PET, w=2.4)
dims = [(0.1, 4.9, "dim_tiempo", ["id_fecha (PK)", "fecha", "dia, mes", "trimestre", "anio", "dia_semana"]),
        (6.8, 4.9, "dim_cliente", ["id_cliente (PK)", "segmento", "estado", "region"]),
        (0.1, 1.6, "dim_agente", ["id_agente (PK)", "agente", "supervisor", "turno"]),
        (6.8, 2.6, "dim_motivo", ["id_motivo (PK)", "motivo", "categoria"]),
        (6.8, 1.0, "dim_canal", ["id_canal (PK)", "canal"])]
for x, y, t, c in dims:
    cx, cy = tabla(x, y, t, c, AMB)
    ax.plot([cx, hc[0]], [cy, hc[1]], color="#999", lw=1, zorder=0)
ax.set_xlim(0, 9.3); ax.set_ylim(-0.1, 5.1); ax.axis("off")
fig.savefig(FIG + "f16_estrella.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Ejercicio
Agregue a la tabla de hechos la medida `minutos_totales` y calcule por canal el total de minutos atendidos en 2026. ¿Es una medida aditiva?
