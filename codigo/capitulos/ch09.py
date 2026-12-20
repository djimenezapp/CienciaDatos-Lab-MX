# %% [md] Calidad de datos y panorama del preprocesamiento
# %% [md] ## 1. Un registro de pacientes con problemas (datos ficticios)
Dos clínicas capturan pacientes con formatos distintos; el archivo consolidado tiene los problemas típicos de los datos reales.
# %% datos
import numpy as np
import pandas as pd

registros = pd.DataFrame({
    "folio":    ["A-001", "A-002", "A-003", "A-004", "A-005", "B-101", "B-102", "B-103", "B-104", "A-003"],
    "nombre":   ["Ana López", "José Pérez", "María Ruiz", "Luis Gómez", "Sofía Díaz",
                 "JOSE PEREZ", "Carmen Vega", "Pedro Sánchez", "Laura Ortiz", "María Ruiz"],
    "entidad":  ["CDMX", "Ciudad de México", "cdmx", "Edomex", "Estado de México",
                 "CDMX ", "Puebla", "edo. mex.", "CDMX", "cdmx"],
    "edad":     [34, 51, 28, 230, 45, 51, None, 62, -3, 28],
    "peso":     [61.5, 82.0, 55.3, 77.1, None, 180.8, 70.4, 88.0, 59.9, 55.3],
    "unidad_peso": ["kg", "kg", "kg", "kg", "kg", "lb", "kg", "kg", "kg", "kg"],
    "fecha":    ["2026-01-10", "2026-01-11", "2026-01-11", "2026-01-12", "2026-01-13",
                 "12/01/2026", "13/01/2026", "14/01/2026", "15/01/2026", "2026-01-11"],
    "sexo":     ["M", "H", "M", "H", "M", "H", "M", "H", "F", "M"],
})
print(registros)
# %% [md] ## 2. Perfil de calidad
# %% perfil
perfil = pd.DataFrame({
    "tipo": registros.dtypes.astype(str),
    "faltantes": registros.isna().sum(),
    "% completo": (100 * registros.notna().mean()).round(1),
    "valores distintos": registros.nunique(),
})
print(perfil)
print("Filas duplicadas exactas:", registros.duplicated().sum())
print("Folios repetidos:", registros["folio"].duplicated().sum())
print("Entidades capturadas:", sorted(registros["entidad"].unique()))
# %% [md] ## 3. Reglas de validación
# %% reglas
reglas = {
    "edad entre 0 y 120": registros["edad"].between(0, 120) | registros["edad"].isna(),
    "sexo en {H, M}": registros["sexo"].isin(["H", "M"]),
    "folio único": ~registros["folio"].duplicated(keep=False),
    "unidad de peso en kg": registros["unidad_peso"].eq("kg"),
}
validez = pd.DataFrame(reglas)
print((100 * validez.mean()).round(1).rename("% de filas que cumplen").to_string())
print("Filas que violan alguna regla:", (~validez.all(axis=1)).sum(), "de", len(registros))
# %% [md] ## 4. Corregir inconsistencias
# %% limpieza
import unicodedata

def normaliza(texto):
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return " ".join(t.lower().replace(".", " ").split())

catalogo = {"cdmx": "CDMX", "ciudad de mexico": "CDMX", "edomex": "México",
            "estado de mexico": "México", "edo mex": "México", "puebla": "Puebla"}
limpio = registros.copy()
limpio["entidad"] = limpio["entidad"].map(normaliza).map(catalogo)
limpio["clave_nombre"] = limpio["nombre"].map(normaliza)          # solo para comparar
lb = limpio["unidad_peso"].eq("lb")
limpio.loc[lb, "peso"] = (limpio.loc[lb, "peso"] * 0.4536).round(1)
limpio["unidad_peso"] = "kg"
iso = pd.to_datetime(limpio["fecha"], format="%Y-%m-%d", errors="coerce")
dmy = pd.to_datetime(limpio["fecha"], format="%d/%m/%Y", errors="coerce")
limpio["fecha"] = iso.fillna(dmy)                                  # cada formato, por separado
limpio.loc[~limpio["edad"].between(0, 120), "edad"] = np.nan    # valores imposibles -> faltantes
limpio["sexo"] = limpio["sexo"].replace({"F": "M"})              # F (femenino) -> M (mujer)
limpio = limpio.drop_duplicates()
print(limpio.drop(columns="clave_nombre"))
print("Entidades:", limpio["entidad"].value_counts().to_dict())
# %% pendientes
print("Faltantes después de limpiar:", limpio.isna().sum()[lambda s: s > 0].to_dict())
dup_nombre = limpio[limpio.duplicated(["clave_nombre", "edad"], keep=False)]
print("Posibles duplicados con folio distinto:")
print(dup_nombre[["folio", "nombre", "entidad", "edad", "peso", "fecha"]])
# %% trampa
fechas = pd.Series(["2026-01-10", "12/01/2026"])
print(pd.to_datetime(fechas, format="mixed", dayfirst=True).dt.strftime("%Y-%m-%d").tolist())
# %% [md] ## Ejercicio
Agregue una regla que verifique que la fecha no sea posterior a hoy y otra que marque pesos fuera de 2 a 300 kg.
