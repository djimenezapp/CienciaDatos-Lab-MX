# %% [md] Integración de datos de múltiples fuentes
# %% [md] ## 1. Tres fuentes (datos ficticios)
# %% fuentes
import numpy as np
import pandas as pd

consultas = pd.DataFrame({
    "folio": [1, 2, 3, 4, 5, 6, 7],
    "id_paciente": [101, 102, 101, 104, 105, 199, 102],
    "fecha": pd.to_datetime(["2026-02-01", "2026-02-01", "2026-02-03", "2026-02-04",
                             "2026-02-05", "2026-02-05", "2026-02-07"]),
    "temperatura": [36.9, 101.3, 37.4, 38.2, 99.5, 36.6, 37.0],
    "escala": ["C", "F", "C", "C", "F", "C", "C"],
})
pacientes = pd.DataFrame({
    "id_paciente": [101, 102, 103, 104, 105],
    "nombre": ["Ana López", "José Pérez", "Rosa Mena", "Luis Gómez", "Sofía Díaz"],
    "cve_mun": [9007, 9005, 15033, 9007, 15104],       # claves leídas como números
})
municipios = pd.DataFrame({
    "cve_mun": ["09005", "09007", "15033", "15104"],
    "municipio": ["Gustavo A. Madero", "Iztapalapa", "Ecatepec de Morelos", "Tlalnepantla de Baz"],
})
print(consultas, pacientes, municipios, sep="\n\n")
# %% [md] ## 2. Tipos de unión
# %% joins
for como in ["inner", "left", "right", "outer"]:
    r = consultas.merge(pacientes, on="id_paciente", how=como)
    print(f"{como:6s}: {len(r)} filas")
r = consultas.merge(pacientes, on="id_paciente", how="outer", indicator=True)
print(r[["folio", "id_paciente", "nombre", "_merge"]])
# %% llaves
try:
    pacientes.merge(municipios, on="cve_mun")
except ValueError as e:
    print("Error:", str(e)[:90])
pacientes["cve_mun"] = pacientes["cve_mun"].astype(str).str.zfill(5)
completo = (consultas.merge(pacientes, on="id_paciente", how="left", validate="many_to_one")
                     .merge(municipios, on="cve_mun", how="left", validate="many_to_one"))
print(completo[["folio", "nombre", "cve_mun", "municipio"]])
# %% [md] ## 3. Unidades
# %% unidades
f = completo["escala"].eq("F")
completo.loc[f, "temperatura"] = ((completo.loc[f, "temperatura"] - 32) * 5 / 9).round(1)
completo["escala"] = "C"
print(completo[["folio", "nombre", "temperatura"]].to_string(index=False))
# %% [md] ## 4. Resolución de entidades
# %% entidades
from difflib import SequenceMatcher
import unicodedata

def norm(t):
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return " ".join(t.replace(".", " ").split())

padron = ["Ana López Ruiz", "José Pérez", "Rosa María Mena", "Luis Gómez Soto", "Sofía Díaz"]
otro_sistema = ["LOPEZ RUIZ ANA", "Jose Perez", "Rosa Ma. Mena", "Luis Gomez", "Sofia Dias", "Pedro Ríos"]
def similitud(a, b):
    sa, sb = sorted(norm(a).split()), sorted(norm(b).split())
    return SequenceMatcher(None, " ".join(sa), " ".join(sb)).ratio()
filas = []
for b in otro_sistema:
    mejor = max(padron, key=lambda a: similitud(a, b))
    filas.append({"otro sistema": b, "mejor candidato": mejor, "similitud": similitud(mejor, b)})
res = pd.DataFrame(filas)
res["¿misma persona?"] = np.where(res.similitud >= 0.8, "sí", np.where(res.similitud >= 0.6, "revisar", "no"))
print(res.round(2).to_string(index=False))
# %% [md] ## 5. Redundancia
# %% redundancia
from scipy.stats import chi2_contingency
tabla = pd.DataFrame({"prefiere deporte": [30, 10], "prefiere lectura": [20, 40]}, index=["H", "M"])
chi2, p, gl, esperadas = chi2_contingency(tabla, correction=False)
print("Esperadas:\n", pd.DataFrame(esperadas, index=tabla.index, columns=tabla.columns))
print(f"χ² = {chi2:.2f}   gl = {gl}   p = {p:.5f}")
# %% [md] ## 6. Datos semiestructurados
# %% json
respuesta_api = [
    {"estacion": "MER", "alcaldia": "Venustiano Carranza",
     "mediciones": [{"hora": 8, "pm25": 31.0}, {"hora": 9, "pm25": 28.4}]},
    {"estacion": "UIZ", "alcaldia": "Iztapalapa",
     "mediciones": [{"hora": 8, "pm25": 40.2}]},
]
tabla_api = pd.json_normalize(respuesta_api, record_path="mediciones", meta=["estacion", "alcaldia"])
print(tabla_api)
# %% [md] ## Ejercicio
Agregue una consulta con un `id_paciente` que no existe y verifique cómo la reporta `indicator=True` en cada tipo de unión.
