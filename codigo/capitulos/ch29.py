# %% [md] Proyecto integrador: un ejemplo de principio a fin
Pregunta de negocio: una red de clínicas quiere anticipar qué citas terminarán en inasistencia para llamar a esos pacientes el día anterior. Los datos son simulados.
# %% [md] ## 1. Datos crudos de dos fuentes
# %% datos
import numpy as np
import pandas as pd
rng = np.random.default_rng(29)
n_pac, n_cit = 3000, 12000
pacientes = pd.DataFrame({"id_paciente": range(1, n_pac + 1),
                          "edad": rng.integers(18, 90, n_pac),
                          "sexo": rng.choice(["F", "M"], n_pac),
                          "alcaldia": rng.choice(["Iztapalapa", "Gustavo A. Madero", "Coyoacán", "Tlalpan", "Benito Juárez"], n_pac),
                          "distancia_km": rng.gamma(2, 3, n_pac).round(1)})
pacientes.loc[rng.choice(n_pac, 150, replace=False), "distancia_km"] = np.nan
pacientes.loc[rng.choice(n_pac, 40, replace=False), "edad"] = 999
fecha_cita = pd.Timestamp("2026-01-05") + pd.to_timedelta(rng.integers(0, 300, n_cit), "D")
anticipacion = rng.integers(0, 60, n_cit)
citas = pd.DataFrame({"id_cita": range(1, n_cit + 1), "id_paciente": rng.integers(1, n_pac + 1, n_cit),
                      "fecha_cita": fecha_cita, "fecha_agenda": fecha_cita - pd.to_timedelta(anticipacion, "D"),
                      "especialidad": rng.choice(["medicina general", "pediatría", "ginecología", "nutrición", "odontología"], n_cit),
                      "recordatorio_sms": rng.random(n_cit) < 0.5})
m = citas.merge(pacientes, on="id_paciente")
edad_ok = m.edad.where(m.edad < 120, 45)
z = (-2.2 + 0.035 * (m.fecha_cita - m.fecha_agenda).dt.days - 0.7 * m.recordatorio_sms
     + 0.06 * m.distancia_km.fillna(6) - 0.012 * (edad_ok - 45) + 0.4 * (m.fecha_cita.dt.dayofweek == 0))
citas["asistio"] = np.where(rng.random(n_cit) < 1 / (1 + np.exp(-z.values)), "no", "sí")
citas = pd.concat([citas, citas.sample(60, random_state=1)])
print(pacientes.shape, citas.shape)
# %% [md] ## 2. Calidad e integración
# %% calidad
print("Duplicados en citas:", citas.duplicated().sum())
print("Edades imposibles:", (pacientes.edad > 110).sum())
print("Distancias faltantes:", pacientes.distancia_km.isna().sum())
citas = citas.drop_duplicates()
pacientes["edad"] = pacientes.edad.where(pacientes.edad <= 110)
df = citas.merge(pacientes, on="id_paciente", how="left", validate="many_to_one")
df["anticipacion_dias"] = (df.fecha_cita - df.fecha_agenda).dt.days
df["dia_semana"] = df.fecha_cita.dt.day_name()
df["inasistencia"] = (df.asistio == "no").astype(int)
print(df.shape, " tasa de inasistencia:", round(df.inasistencia.mean(), 3))
# %% exploracion
df["anticipacion_cat"] = pd.cut(df.anticipacion_dias, [-1, 7, 21, 60], labels=["0-7", "8-21", "22-59"])
print(df.groupby("anticipacion_cat", observed=True).inasistencia.mean().round(3).to_string())
print(df.groupby("recordatorio_sms").inasistencia.mean().round(3).to_string())
# %% [md] ## 3. Modelo con un pipeline completo y partición temporal
# %% modelo
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
num = ["edad", "distancia_km", "anticipacion_dias"]
cat = ["sexo", "alcaldia", "especialidad", "dia_semana", "recordatorio_sms"]
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    (OneHotEncoder(handle_unknown="ignore"), cat))
corte = pd.Timestamp("2026-09-01")
tr, te = df[df.fecha_cita < corte], df[df.fecha_cita >= corte]
print(f"Entrenamiento: {len(tr)} citas (ene–ago)   prueba: {len(te)} citas (sep–oct)")
for nombre, mod in [("base", DummyClassifier(strategy="prior")),
                    ("logística", LogisticRegression(max_iter=2000)),
                    ("boosting", HistGradientBoostingClassifier(random_state=0))]:
    p = make_pipeline(prep, mod).fit(tr[num + cat], tr.inasistencia).predict_proba(te[num + cat])[:, 1]
    print(f"{nombre:10s} ROC-AUC = {roc_auc_score(te.inasistencia, p):.3f}   PR-AUC = {average_precision_score(te.inasistencia, p):.3f}")
# %% [md] ## 4. De la predicción a la decisión
# %% decision
final = make_pipeline(prep, LogisticRegression(max_iter=2000)).fit(tr[num + cat], tr.inasistencia)
te = te.assign(riesgo=final.predict_proba(te[num + cat])[:, 1])
filas = []
for k in [0.1, 0.2, 0.3, 0.5]:
    top = te.nlargest(int(k * len(te)), "riesgo")
    filas.append({"llamar al": f"{k:.0%}", "llamadas": len(top), "inasistencias captadas": top.inasistencia.sum(),
                  "% del total": top.inasistencia.sum() / te.inasistencia.sum(), "tasa en el grupo": top.inasistencia.mean()})
print(pd.DataFrame(filas).round(3).to_string(index=False))
# %% [md] ## Ejercicio
Suponga que cada llamada cuesta 15 pesos y que evita la mitad de las inasistencias, cada una con un costo de 400 pesos. ¿A qué porcentaje de pacientes conviene llamar?
