"""
App Streamlit: Predicción de Deserción Escolar
================================================
Interfaz + lógica de predicción (actúa como "API" del modelo) + integración
con Supabase para persistir predicciones y consultar el histórico.

Ejecutar:
    streamlit run app/streamlit_app.py
"""

import json
import os
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.db import get_client, guardar_prediccion, obtener_predicciones  # noqa: E402

MODEL_PATH = "model/modelo_desercion.joblib"
SCHEMA_PATH = "model/feature_schema.json"

st.set_page_config(
    page_title="Predicción de Deserción Escolar - Perú",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado. Si el archivo .joblib no existe o no es
    compatible con la versión de scikit-learn instalada en este servidor
    (error típico al desplegar en un entorno con otra versión de sklearn),
    reentrena el modelo al vuelo con los datos disponibles, para que la app
    nunca se caiga por un desajuste de versiones."""
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.warning(
                f"No se pudo cargar el modelo guardado (posible incompatibilidad "
                f"de versión de scikit-learn: {e}). Reentrenando automáticamente..."
            )

    # Fallback: reentrenar en este mismo entorno para garantizar compatibilidad
    try:
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from model.train_model import entrenar  # noqa: E402
        if not os.path.exists("data/processed/dataset_desercion.csv"):
            os.makedirs("data/processed", exist_ok=True)
            from data.generate_synthetic_data import generar_dataset as gen  # noqa: E402
            gen().to_csv("data/processed/dataset_desercion.csv", index=False)
        pipeline, _ = entrenar()
        return pipeline
    except Exception as e:
        st.error(f"No se pudo entrenar el modelo automáticamente: {e}")
        return None


@st.cache_data
def cargar_schema():
    with open(SCHEMA_PATH, "r") as f:
        return json.load(f)


def clasificar_riesgo(prob: float) -> str:
    if prob < 0.33:
        return "Bajo"
    elif prob < 0.66:
        return "Medio"
    return "Alto"


def supabase_configurado() -> bool:
    try:
        get_client()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
st.sidebar.title("🎓 Deserción Escolar Perú")
pagina = st.sidebar.radio(
    "Navegación",
    ["Predicción individual", "Predicción por lote (CSV)", "Dashboard / Histórico", "Acerca del modelo"],
)

sb_ok = supabase_configurado()
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Supabase:** {'🟢 Conectado' if sb_ok else '🔴 No configurado (revisa .env)'}"
)

modelo = cargar_modelo()
if modelo is None:
    st.error(
        "No se encontró el modelo entrenado en `model/modelo_desercion.joblib`. "
        "Corre primero:\n\n```\npython data/generate_synthetic_data.py\npython model/train_model.py\n```"
    )
    st.stop()

schema = cargar_schema()
CATEGORICAL = schema["categorical"]
NUMERIC = schema["numeric"]

OPCIONES = {
    "region": ["Lima", "Arequipa", "Cusco", "Piura", "La Libertad", "Junín",
               "Loreto", "Puno", "Cajamarca", "Ayacucho", "Huancavelica", "Amazonas"],
    "area": ["Urbana", "Rural"],
    "nivel": ["Primaria", "Secundaria"],
    "gestion": ["Pública", "Privada"],
    "sexo": ["M", "F"],
    "lengua_materna": ["Castellano", "Quechua", "Aimara", "Otra lengua originaria"],
}


# ---------------------------------------------------------------------
# Página 1: Predicción individual
# ---------------------------------------------------------------------
if pagina == "Predicción individual":
    st.title("Predicción individual de riesgo de deserción")
    st.caption(
        "Ingresa los datos del/la estudiante para estimar su probabilidad de deserción escolar."
    )

    with st.form("form_prediccion"):
        col1, col2, col3 = st.columns(3)

        with col1:
            region = st.selectbox("Región", OPCIONES["region"])
            area = st.selectbox("Área", OPCIONES["area"])
            nivel = st.selectbox("Nivel educativo", OPCIONES["nivel"])
            gestion = st.selectbox("Tipo de gestión", OPCIONES["gestion"])
            sexo = st.selectbox("Sexo", OPCIONES["sexo"])
            lengua_materna = st.selectbox("Lengua materna", OPCIONES["lengua_materna"])

        with col2:
            grado = st.number_input("Grado", 1, 6, 3)
            edad = st.number_input("Edad", 5, 20, 12)
            distancia_colegio_km = st.number_input("Distancia al colegio (km)", 0.0, 50.0, 2.0, step=0.5)
            nivel_socioeconomico = st.slider("Nivel socioeconómico (1=bajo, 5=alto)", 1, 5, 3)
            veces_repitio = st.number_input("Veces que repitió de año", 0, 5, 0)
            inasistencias_anuales = st.number_input("Inasistencias en el año", 0, 100, 5)

        with col3:
            promedio_notas = st.slider("Promedio de notas (0-20)", 0.0, 20.0, 14.0, step=0.5)
            trabaja = st.checkbox("El/la estudiante trabaja")
            convive_con_ambos_padres = st.checkbox("Convive con ambos padres", value=True)
            acceso_internet = st.checkbox("Tiene acceso a internet en casa")
            id_estudiante = st.text_input("ID de estudiante (opcional)", "")

        enviado = st.form_submit_button("Predecir riesgo de deserción", type="primary")

    if enviado:
        entrada = pd.DataFrame([{
            "region": region, "area": area, "nivel": nivel, "gestion": gestion,
            "sexo": sexo, "lengua_materna": lengua_materna, "grado": grado,
            "edad": edad, "distancia_colegio_km": distancia_colegio_km,
            "nivel_socioeconomico": nivel_socioeconomico, "trabaja": int(trabaja),
            "convive_con_ambos_padres": int(convive_con_ambos_padres),
            "veces_repitio": veces_repitio, "inasistencias_anuales": inasistencias_anuales,
            "promedio_notas": promedio_notas, "acceso_internet": int(acceso_internet),
        }])

        prob = modelo.predict_proba(entrada)[0, 1]
        pred = bool(prob >= 0.5)
        riesgo = clasificar_riesgo(prob)

        colr1, colr2 = st.columns([1, 2])
        with colr1:
            color = {"Bajo": "green", "Medio": "orange", "Alto": "red"}[riesgo]
            st.metric("Probabilidad de deserción", f"{prob*100:.1f}%")
            st.markdown(f"### Nivel de riesgo: :{color}[{riesgo}]")
        with colr2:
            fig = px.bar(
                x=["No deserta", "Deserta"], y=[1 - prob, prob],
                labels={"x": "", "y": "Probabilidad"}, range_y=[0, 1],
                color=["No deserta", "Deserta"],
                color_discrete_map={"No deserta": "#2ecc71", "Deserta": "#e74c3c"},
            )
            fig.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig, use_container_width=True)

        if riesgo == "Alto":
            st.warning(
                "⚠️ Se recomienda intervención prioritaria: seguimiento tutorial, "
                "comunicación con la familia y evaluación de apoyo socioeconómico."
            )

        if sb_ok:
            try:
                guardar_prediccion(
                    input_data=entrada.iloc[0].to_dict(),
                    probabilidad=prob,
                    prediccion=pred,
                    nivel_riesgo=riesgo,
                    id_estudiante=id_estudiante or None,
                )
                st.success("Predicción guardada en Supabase ✅")
            except Exception as e:
                st.error(f"No se pudo guardar en Supabase: {e}")
        else:
            st.info("Supabase no está configurado: la predicción no se guardó en la base de datos.")


# ---------------------------------------------------------------------
# Página 2: Predicción por lote
# ---------------------------------------------------------------------
elif pagina == "Predicción por lote (CSV)":
    st.title("Predicción por lote (CSV)")
    st.caption(
        "Sube un CSV con las columnas: " + ", ".join(CATEGORICAL + NUMERIC)
    )

    archivo = st.file_uploader("Archivo CSV", type=["csv"])
    if archivo is not None:
        df_lote = pd.read_csv(archivo)
        faltantes = [c for c in CATEGORICAL + NUMERIC if c not in df_lote.columns]
        if faltantes:
            st.error(f"Faltan columnas en el CSV: {faltantes}")
        else:
            probs = modelo.predict_proba(df_lote[CATEGORICAL + NUMERIC])[:, 1]
            df_lote["probabilidad_desercion"] = probs.round(4)
            df_lote["nivel_riesgo"] = [clasificar_riesgo(p) for p in probs]

            st.dataframe(df_lote, use_container_width=True)

            resumen = df_lote["nivel_riesgo"].value_counts().reset_index()
            resumen.columns = ["nivel_riesgo", "cantidad"]
            fig = px.pie(resumen, names="nivel_riesgo", values="cantidad",
                         color="nivel_riesgo",
                         color_discrete_map={"Bajo": "#2ecc71", "Medio": "#f39c12", "Alto": "#e74c3c"},
                         title="Distribución de riesgo en el lote")
            st.plotly_chart(fig, use_container_width=True)

            csv_out = df_lote.to_csv(index=False).encode("utf-8")
            st.download_button("Descargar resultados (CSV)", csv_out, "predicciones_lote.csv", "text/csv")

            if sb_ok and st.button("Guardar todo el lote en Supabase"):
                progreso = st.progress(0)
                for i, row in df_lote.iterrows():
                    guardar_prediccion(
                        input_data=row[CATEGORICAL + NUMERIC].to_dict(),
                        probabilidad=row["probabilidad_desercion"],
                        prediccion=bool(row["probabilidad_desercion"] >= 0.5),
                        nivel_riesgo=row["nivel_riesgo"],
                        id_estudiante=row.get("id_estudiante"),
                    )
                    progreso.progress((i + 1) / len(df_lote))
                st.success(f"{len(df_lote)} predicciones guardadas en Supabase ✅")


# ---------------------------------------------------------------------
# Página 3: Dashboard / Histórico
# ---------------------------------------------------------------------
elif pagina == "Dashboard / Histórico":
    st.title("Dashboard de predicciones")

    if not sb_ok:
        st.warning("Configura Supabase (.env) para ver el histórico de predicciones.")
    else:
        try:
            df_hist = obtener_predicciones(limit=1000)
        except Exception as e:
            st.error(f"Error consultando Supabase: {e}")
            df_hist = pd.DataFrame()

        if df_hist.empty:
            st.info("Aún no hay predicciones guardadas.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total predicciones", len(df_hist))
            c2.metric("Riesgo alto", int((df_hist["nivel_riesgo"] == "Alto").sum()))
            c3.metric("Riesgo medio", int((df_hist["nivel_riesgo"] == "Medio").sum()))
            c4.metric("Riesgo bajo", int((df_hist["nivel_riesgo"] == "Bajo").sum()))

            fig = px.histogram(
                df_hist, x="probabilidad_desercion", nbins=20,
                title="Distribución de probabilidades de deserción",
                color_discrete_sequence=["#3498db"],
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Historial reciente")
            st.dataframe(
                df_hist[["created_at", "id_estudiante", "probabilidad_desercion", "nivel_riesgo"]],
                use_container_width=True,
            )


# ---------------------------------------------------------------------
# Página 4: Acerca del modelo
# ---------------------------------------------------------------------
else:
    st.title("Acerca del modelo")
    st.markdown("""
Este modelo predice el **riesgo de deserción escolar** de un/a estudiante peruano/a
usando un **Random Forest** entrenado sobre factores de riesgo documentados por
MINEDU, INEI y GRADE (trabajo infantil, ruralidad, repitencia, distancia al colegio,
nivel socioeconómico, inasistencias, etc.).
""")

    if os.path.exists("model/metricas.json"):
        with open("model/metricas.json") as f:
            metricas = json.load(f)
        st.subheader("Métricas de evaluación")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", metricas["accuracy"])
        c2.metric("Precision", metricas["precision"])
        c3.metric("Recall", metricas["recall"])
        c4.metric("F1-score", metricas["f1_score"])
        c5.metric("ROC-AUC", metricas["roc_auc"])

    if os.path.exists("model/feature_importance.csv"):
        fi = pd.read_csv("model/feature_importance.csv").head(15)
        fig = px.bar(
            fi.sort_values("importancia"), x="importancia", y="feature",
            orientation="h", title="Variables más importantes para el modelo",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
**Fuente de datos:** Plataforma Nacional de Datos Abiertos del Perú
([datosabiertos.gob.pe](https://www.datosabiertos.gob.pe)), específicamente el
dataset *"Tasa y número de desertores en Educación Primaria y Secundaria
2023/2024"* de MINEDU, complementado con el Censo Escolar. El dataset con el que
corre esta demo es **sintético** (ver `data/generate_synthetic_data.py`) y está
diseñado para reemplazarse por datos reales sin cambiar el resto del pipeline.
""")
