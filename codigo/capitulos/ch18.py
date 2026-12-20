# %% [md] Diseño e implementación: ETL y tipos de carga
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
print("Modelo estrella listo:", db.sql("SELECT count(*) FROM hechos_contacto").fetchall()[0][0], "hechos")
# %% [md] ## 1. Llega un día nuevo de operación
# %% nuevos
nuevos = contactos.tail(300).copy()
nuevos["id_contacto"] = nuevos["id_contacto"] + 40000
nuevos["fecha_hora"] = pd.Timestamp("2027-01-02 08:00") + pd.to_timedelta(rng.uniform(0, 12, 300), unit="h")
nuevos["fecha_hora"] = nuevos["fecha_hora"].dt.floor("min")
contactos_hoy = pd.concat([contactos, nuevos], ignore_index=True)
db.register("contactos_oltp", contactos_hoy)
print("Contactos en el sistema transaccional:", len(contactos_hoy))
# %% [md] ## 2. Carga incremental con marca de agua
# %% control
db.sql("CREATE TABLE control_etl (proceso VARCHAR, ultimo_id BIGINT, fecha_carga TIMESTAMP)")
db.sql("INSERT INTO control_etl VALUES ('hechos_contacto', 40000, TIMESTAMP '2027-01-01 23:59')")
print(db.sql("SELECT * FROM control_etl").df().to_string(index=False))
# %% incremental
def carga_incremental():
    marca = db.sql("SELECT max(ultimo_id) FROM control_etl").fetchall()[0][0]
    # Extraer: solo lo posterior a la marca de agua
    db.sql(f"CREATE OR REPLACE TEMP TABLE etapa AS SELECT * FROM contactos_oltp WHERE id_contacto > {marca}")
    # Transformar: fechas nuevas en la dimensión de tiempo
    db.sql("""INSERT INTO dim_tiempo
              SELECT DISTINCT CAST(strftime(fecha_hora, '%Y%m%d') AS INTEGER), CAST(fecha_hora AS DATE),
                     day(fecha_hora), month(fecha_hora), quarter(fecha_hora), year(fecha_hora), isodow(fecha_hora)
              FROM etapa
              WHERE CAST(strftime(fecha_hora, '%Y%m%d') AS INTEGER) NOT IN (SELECT id_fecha FROM dim_tiempo)""")
    # Cargar los hechos
    db.sql("""INSERT INTO hechos_contacto
              SELECT CAST(strftime(fecha_hora, '%Y%m%d') AS INTEGER), id_cliente, id_agente, id_motivo, id_canal,
                     duracion_seg, espera_seg, CAST(resuelto AS INTEGER), 0, NULL
              FROM etapa""")
    n, nuevo_max = db.sql("SELECT count(*), max(id_contacto) FROM etapa").fetchall()[0]
    if n:
        db.sql(f"INSERT INTO control_etl VALUES ('hechos_contacto', {nuevo_max}, now())")
    return n
print("Primera ejecución, filas cargadas:", carga_incremental())
print("Segunda ejecución, filas cargadas:", carga_incremental())
print("Hechos en la bodega:", db.sql("SELECT count(*) FROM hechos_contacto").fetchall()[0][0])
# %% conciliacion
print(db.sql("""
SELECT 'sistema transaccional' AS origen, count(*) AS contactos, sum(duracion_seg) AS segundos FROM contactos_oltp
UNION ALL
SELECT 'bodega', count(*), sum(duracion_seg) FROM hechos_contacto""").df().to_string(index=False))
# %% [md] ## 3. Dimensiones lentamente cambiantes
# %% scd1
db.sql("UPDATE dim_agente SET agente = 'Agente 05 (Ana)' WHERE id_agente = 5")
print(db.sql("SELECT * FROM dim_agente WHERE id_agente = 5").df().to_string(index=False))
# %% scd2
db.sql("""
CREATE TABLE dim_agente_h AS
SELECT row_number() OVER (ORDER BY id_agente) AS sk_agente, id_agente, agente, supervisor, turno,
       DATE '2025-01-01' AS vigente_desde, DATE '9999-12-31' AS vigente_hasta, TRUE AS actual
FROM dim_agente""")
def cambio_tipo2(id_agente, campo, valor, fecha):
    db.sql(f"""UPDATE dim_agente_h SET vigente_hasta = DATE '{fecha}' - 1, actual = FALSE
               WHERE id_agente = {id_agente} AND actual""")
    db.sql(f"""INSERT INTO dim_agente_h
               SELECT (SELECT max(sk_agente) + 1 FROM dim_agente_h), id_agente, agente,
                      {"'" + valor + "'" if campo == "supervisor" else "supervisor"},
                      {"'" + valor + "'" if campo == "turno" else "turno"},
                      DATE '{fecha}', DATE '9999-12-31', TRUE
               FROM dim_agente_h WHERE id_agente = {id_agente} AND vigente_hasta = DATE '{fecha}' - 1""")
cambio_tipo2(5, "supervisor", "Ramírez", "2026-07-01")
print(db.sql("SELECT * FROM dim_agente_h WHERE id_agente = 5 ORDER BY sk_agente").df().to_string(index=False))
# %% historia
historica = db.sql("""
SELECT a.supervisor, count(*) AS contactos
FROM hechos_contacto h JOIN dim_tiempo t USING (id_fecha)
JOIN dim_agente_h a ON a.id_agente = h.id_agente AND t.fecha BETWEEN a.vigente_desde AND a.vigente_hasta
WHERE t.anio = 2026 GROUP BY ALL ORDER BY ALL""").df()
actual = db.sql("""
SELECT a.supervisor, count(*) AS contactos
FROM hechos_contacto h JOIN dim_tiempo t USING (id_fecha)
JOIN dim_agente_h a ON a.id_agente = h.id_agente AND a.actual
WHERE t.anio = 2026 GROUP BY ALL ORDER BY ALL""").df()
print(historica.merge(actual, on="supervisor", suffixes=(" (tipo 2)", " (estructura actual)")).to_string(index=False))
# %% [md] ## Ejercicio
Registre que el agente 12 cambió del turno matutino al vespertino el 1 de octubre de 2026 y cuente sus contactos de 2026 por turno.
