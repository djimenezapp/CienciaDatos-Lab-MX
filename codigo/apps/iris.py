"""Aplicación de datos con Streamlit: exploración y clasificación del conjunto Iris.

Ejecutar desde la carpeta del proyecto:
    python -m streamlit run codigo/apps/iris.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Iris · Ciencia de Datos", layout="wide")


@st.cache_data
def cargar_datos():
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={
        "sepal length (cm)": "largo_sepalo", "sepal width (cm)": "ancho_sepalo",
        "petal length (cm)": "largo_petalo", "petal width (cm)": "ancho_petalo"})
    df["especie"] = df.target.map(dict(enumerate(["setosa", "versicolor", "virginica"])))
    return df.drop(columns="target")


@st.cache_resource
def entrenar(df):
    X, y = df.drop(columns="especie"), df.especie
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    exactitud = cross_val_score(modelo, X, y, cv=5).mean()
    return modelo.fit(X, y), exactitud


df = cargar_datos()
variables = [c for c in df.columns if c != "especie"]

st.title("Iris: de los datos a una predicción")
st.caption("150 flores, 4 medidas en centímetros y 3 especies (Fisher, 1936).")

# --- Barra lateral: filtros ---
st.sidebar.header("Filtros")
especies = st.sidebar.multiselect("Especies", df.especie.unique().tolist(), default=df.especie.unique().tolist())
datos = df[df.especie.isin(especies)]

pestana_eda, pestana_modelo = st.tabs(["Exploración", "Predicción"])

with pestana_eda:
    c1, c2, c3 = st.columns(3)
    c1.metric("Flores", len(datos))
    c2.metric("Especies", datos.especie.nunique())
    c3.metric("Variables", len(variables))

    st.subheader("Estadística descriptiva")
    st.dataframe(datos.groupby("especie")[variables].mean().round(2))

    st.subheader("Relación entre dos variables")
    col_x, col_y = st.columns(2)
    x = col_x.selectbox("Eje x", variables, index=2)
    y = col_y.selectbox("Eje y", variables, index=3)
    st.plotly_chart(px.scatter(datos, x=x, y=y, color="especie"))

    st.subheader("Distribución")
    var = st.selectbox("Variable", variables, key="hist")
    st.plotly_chart(px.histogram(datos, x=var, color="especie", barmode="overlay"))

with pestana_modelo:
    modelo, exactitud = entrenar(df)
    st.write(f"Regresión logística con exactitud de **{exactitud:.1%}** en validación cruzada de 5 pliegues.")
    entrada = {}
    for v in variables:
        entrada[v] = st.slider(v, float(df[v].min()), float(df[v].max()), float(df[v].median()), 0.1)
    flor = pd.DataFrame([entrada])
    proba = pd.Series(modelo.predict_proba(flor)[0], index=modelo.classes_)
    st.success(f"Especie predicha: **{proba.idxmax()}** (probabilidad {proba.max():.1%})")
    st.bar_chart(proba)
