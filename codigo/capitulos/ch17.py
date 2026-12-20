# %% [md] Operaciones OLAP
# %% [md] **En Google Colab**, si DuckDB no está instalado, ejecute primero: `!pip install duckdb`
# %% [md] ## 0. Sistema transaccional (capítulo 15) y modelo estrella (capítulo 16)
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
# %% [nb]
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
q = lambda sql: db.sql(sql).df()
BASE = """FROM hechos_contacto h JOIN dim_tiempo t USING (id_fecha) JOIN dim_cliente cl USING (id_cliente)
          JOIN dim_canal ca USING (id_canal) JOIN dim_motivo m USING (id_motivo) JOIN dim_agente a USING (id_agente)"""
print("Modelo estrella listo")
# %% [md] ## 1. Roll-up y drill-down
# %% rollup
anual = q(f"SELECT t.anio, count(*) AS contactos {BASE} GROUP BY ALL ORDER BY ALL")
trim = q(f"SELECT t.anio, t.trimestre, count(*) AS contactos {BASE} WHERE t.anio = 2026 GROUP BY ALL ORDER BY ALL")
print(anual.to_string(index=False)); print(trim.to_string(index=False))
# %% drilldown
print(q(f"""SELECT t.mes, count(*) AS contactos, round(avg(h.espera_seg)) AS espera_seg
            {BASE} WHERE t.anio = 2026 AND t.trimestre = 1 GROUP BY ALL ORDER BY ALL""").to_string(index=False))
print(q(f"""SELECT cl.estado, round(avg(h.satisfaccion), 2) AS satisfaccion, count(h.satisfaccion) AS encuestas
            {BASE} WHERE t.anio = 2026 AND cl.region = 'Sur' GROUP BY ALL ORDER BY ALL""").to_string(index=False))
# %% [md] ## 2. Slice y dice
# %% slice
rebanada = q(f"""SELECT cl.region, t.trimestre, count(*) AS contactos
                 {BASE} WHERE t.anio = 2026 AND ca.canal = 'Chat' GROUP BY ALL""")
print(rebanada.pivot(index="region", columns="trimestre", values="contactos"))
# %% dice
dado = q(f"""SELECT cl.region, ca.canal, t.trimestre, count(*) AS contactos
             {BASE} WHERE t.anio = 2026 AND cl.region IN ('Centro', 'Norte')
                    AND ca.canal IN ('Teléfono', 'Chat') AND t.trimestre IN (2, 3)
             GROUP BY ALL ORDER BY ALL""")
print(dado.to_string(index=False)); print("Celdas del subcubo:", len(dado))
# %% [md] ## 3. Pivot (rotación)
# %% pivot
d = q(f"""SELECT m.categoria, t.trimestre, avg(h.resuelto) * 100 AS pct_resuelto
          {BASE} WHERE t.anio = 2026 GROUP BY ALL""")
tabla = d.pivot_table(index="categoria", columns="trimestre", values="pct_resuelto").round(1)
print(tabla)
print(tabla.T)
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = "../../libro/figuras/"
fig, ax = plt.subplots(figsize=(5.6, 2.8))
im = ax.imshow(tabla.to_numpy(), cmap="BuGn", vmin=60, vmax=95, aspect="auto")
ax.set_xticks(range(4), [f"T{c}" for c in tabla.columns]); ax.set_yticks(range(len(tabla)), tabla.index)
for i in range(tabla.shape[0]):
    for j in range(tabla.shape[1]):
        ax.text(j, i, f"{tabla.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8,
                color="white" if tabla.iloc[i, j] > 85 else "black")
fig.colorbar(im, shrink=0.8, label="% resuelto"); ax.set_xlabel("Trimestre de 2026")
fig.tight_layout(); fig.savefig(FIG + "f17_pivot.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## 4. Drill-across: dos tablas de hechos
# %% drillacross
rng2 = np.random.default_rng(170)
fechas = db.sql("SELECT id_fecha FROM dim_tiempo").df().id_fecha
turnos = pd.DataFrame([(f, a, round(rng2.uniform(5.5, 8.0), 1)) for f in fechas for a in range(1, 31)
                       if rng2.random() < 0.8], columns=["id_fecha", "id_agente", "horas_conectado"])
db.register("hechos_turno", turnos)
print(q("""
WITH c AS (SELECT a.supervisor, count(*) AS contactos
           FROM hechos_contacto h JOIN dim_agente a USING (id_agente) JOIN dim_tiempo t USING (id_fecha)
           WHERE t.anio = 2026 GROUP BY ALL),
     h AS (SELECT a.supervisor, sum(horas_conectado) AS horas
           FROM hechos_turno x JOIN dim_agente a USING (id_agente) JOIN dim_tiempo t USING (id_fecha)
           WHERE t.anio = 2026 GROUP BY ALL)
SELECT supervisor, contactos, round(horas) AS horas, round(contactos / horas, 3) AS contactos_por_hora
FROM c JOIN h USING (supervisor) ORDER BY supervisor""").to_string(index=False))
# %% [md] ## 5. Generalización
# %% generalizacion
g = q(f"""SELECT t.anio,
              cl.region,
              CASE WHEN h.duracion_seg < 180 THEN 'corta (< 3 min)'
                   WHEN h.duracion_seg < 600 THEN 'media (3-10 min)'
                   ELSE 'larga (> 10 min)' END AS duracion,
              count(*) AS contactos, round(avg(h.resuelto) * 100, 1) AS pct_resuelto
          {BASE} GROUP BY ALL ORDER BY ALL""")
print(g[g.anio == 2026].to_string(index=False))
# %% [md] ## Ejercicio
Haga un slice para el motivo "Falla en servicio" y un drill-down de región a estado. ¿Qué estado tiene el menor porcentaje de resolución?
