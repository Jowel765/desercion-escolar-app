"""
Cliente de Supabase para el proyecto de predicción de deserción escolar.

Requiere las credenciales SUPABASE_URL y SUPABASE_KEY, que se leen de dos
formas posibles (detectadas automáticamente, en este orden):

  1. Variables de entorno / archivo .env (desarrollo local)
  2. st.secrets de Streamlit (al desplegar en Streamlit Community Cloud)

Instalación:
    pip install supabase python-dotenv streamlit
"""

import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()


def _get_credentials():
    """Busca las credenciales primero en variables de entorno (.env local)
    y, si no las encuentra, en st.secrets (Streamlit Community Cloud)."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        try:
            import streamlit as st  # import perezoso: solo si hace falta
            url = url or st.secrets.get("SUPABASE_URL")
            key = key or st.secrets.get("SUPABASE_KEY")
        except Exception:
            pass  # no estamos en Streamlit o no hay secrets.toml configurado

    return url, key


SUPABASE_URL, SUPABASE_KEY = _get_credentials()


def get_client() -> Client:
    url, key = _get_credentials()
    if not url or not key:
        raise RuntimeError(
            "Faltan SUPABASE_URL y/o SUPABASE_KEY. Configúralas en un archivo .env "
            "local (copia .env.example) o, si estás en Streamlit Cloud, en "
            "Settings > Secrets de tu app."
        )
    return create_client(url, key)


def subir_dataset(df: pd.DataFrame, batch_size: int = 500) -> int:
    """Sube el dataset de estudiantes a la tabla 'estudiantes' en lotes."""
    client = get_client()
    registros = df.rename(columns={"desercion": "desercion_real"}).to_dict(orient="records")

    total = 0
    for i in range(0, len(registros), batch_size):
        lote = registros[i:i + batch_size]
        client.table("estudiantes").upsert(lote, on_conflict="id_estudiante").execute()
        total += len(lote)
    return total


def guardar_prediccion(
    input_data: dict,
    probabilidad: float,
    prediccion: bool,
    nivel_riesgo: str,
    id_estudiante: Optional[str] = None,
    creado_por: Optional[str] = None,
    version_modelo: str = "v1",
) -> dict:
    """Guarda el resultado de una predicción individual en la tabla 'predicciones'."""
    client = get_client()
    payload = {
        "id_estudiante": id_estudiante,
        "input_data": input_data,
        "probabilidad_desercion": round(float(probabilidad), 4),
        "prediccion": bool(prediccion),
        "nivel_riesgo": nivel_riesgo,
        "version_modelo": version_modelo,
        "creado_por": creado_por,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    resp = client.table("predicciones").insert(payload).execute()
    return resp.data[0] if resp.data else payload


def obtener_predicciones(limit: int = 200) -> pd.DataFrame:
    """Trae el historial de predicciones más reciente para el dashboard."""
    client = get_client()
    resp = (
        client.table("predicciones")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return pd.DataFrame(resp.data)


def obtener_estadisticas_riesgo() -> pd.DataFrame:
    """Cuenta predicciones por nivel de riesgo (para gráficos del dashboard)."""
    df = obtener_predicciones(limit=5000)
    if df.empty:
        return pd.DataFrame(columns=["nivel_riesgo", "cantidad"])
    return df.groupby("nivel_riesgo").size().reset_index(name="cantidad")
