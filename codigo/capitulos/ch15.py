# %% [md] Bodegas de datos: conceptos y arquitectura
# %% [md] **En Google Colab**, si DuckDB no está instalado, ejecute primero: `!pip install duckdb`
# %% [md] ## 1. El sistema transaccional de un centro de atención (datos simulados)
# %% datos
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
print(oltp.sql("""SELECT 'contactos' AS tabla, count(*) AS filas FROM contactos
                  UNION ALL SELECT 'encuestas', count(*) FROM encuestas
                  UNION ALL SELECT 'clientes', count(*) FROM clientes
                  UNION ALL SELECT 'agentes', count(*) FROM agentes""").df())
print(contactos.head(3).to_string())
# %% [md] ## 2. Una pregunta de la dirección contra el sistema transaccional
# %% pregunta
consulta = """
SELECT e.region, ca.canal,
       count(*)                          AS contactos,
       round(avg(c.duracion_seg) / 60, 1) AS duracion_min,
       round(avg(en.satisfaccion), 2)     AS satisfaccion
FROM contactos c
JOIN clientes cl  ON c.id_cliente = cl.id_cliente
JOIN estados e    ON cl.id_estado = e.id_estado
JOIN canales ca   ON c.id_canal = ca.id_canal
LEFT JOIN encuestas en ON en.id_contacto = c.id_contacto
WHERE year(c.fecha_hora) = 2026
GROUP BY e.region, ca.canal
ORDER BY e.region, ca.canal
"""
print(oltp.sql(consulta).df().to_string(index=False))
# %% [md] ## 3. Volumen histórico
# %% volumen
bytes_fila = contactos.memory_usage(deep=True).sum() / len(contactos)
print(f"Bytes por contacto en memoria: {bytes_fila:.0f}")
por_dia = 15_000                     # un centro de atención mediano
for anios in [1, 5, 10]:
    filas = por_dia * 365 * anios
    print(f"{anios:2d} años: {filas:>12,.0f} contactos  ≈ {filas * bytes_fila / 1e9:5.2f} GB")
# %% [fig]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
FIG = "../../libro/figuras/"
PET, ACE, AMB, CLA = "#0F4C5C", "#5E8196", "#C8893A", "#E8F1F2"
fig, ax = plt.subplots(figsize=(10, 3.6))
def caja(x, y, w, h, t, c, tc="white", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", color=c))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=tc, fontsize=fs, weight="bold")
def flecha(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))
for i, t in enumerate(["Sistema de\ncontactos (OLTP)", "Encuestas", "CRM / clientes", "Archivos y\nfuentes externas"]):
    caja(0, 2.9 - i * 0.95, 1.7, 0.75, t, ACE, fs=7.5)
caja(2.3, 0.6, 1.5, 2.6, "ETL\n\nExtraer\nTransformar\nCargar\nActualizar", AMB)
caja(4.4, 1.45, 1.9, 1.5, "Bodega\nde datos", PET, fs=10)
caja(4.4, 0.25, 1.9, 0.8, "Metadatos", "#7A8C95", fs=8)
caja(6.9, 2.35, 1.4, 0.8, "Data mart\nAtención", ACE, fs=7.5)
caja(6.9, 1.25, 1.4, 0.8, "Data mart\nCalidad", ACE, fs=7.5)
caja(6.9, 0.15, 1.4, 0.8, "Servidor\nOLAP", AMB, fs=7.5)
for i, t in enumerate(["Reportes y\ntableros", "Análisis\nOLAP", "Minería y\nmodelos"]):
    caja(8.9, 2.35 - i * 1.1, 1.4, 0.8, t, "#B9C9D2", tc="#1D2B33", fs=7.5)
for y in [3.27, 2.32, 1.37, 0.42]: flecha(1.75, 2.25, y if y < 3.2 else 3.0)
flecha(3.85, 4.35, 2.2);
for y in [2.75, 1.65, 0.55]: flecha(6.35, 6.85, y)
for y in [2.75, 1.65, 0.55]: flecha(8.35, 8.85, y)
for x, t in [(0.85, "Fuentes"), (3.05, "Integración"), (5.35, "Almacenamiento"), (7.6, "Servidores"), (9.6, "Herramientas")]:
    ax.text(x, 3.9, t, ha="center", fontsize=9, color=PET, weight="bold")
ax.set_xlim(-0.1, 10.4); ax.set_ylim(0, 4.1); ax.axis("off")
fig.savefig(FIG + "f15_arquitectura.pdf", bbox_inches="tight"); plt.close(fig)
# %% [md] ## Ejercicio
Modifique la consulta para obtener, por motivo de contacto, el porcentaje de casos resueltos en 2025 y en 2026. ¿Cuántas tablas tuvo que unir?
