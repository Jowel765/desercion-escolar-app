"""
Cliente de Supabase para el proyecto de predicción de deserción escolar.

Requiere las variables de entorno (ver .env.example):
    SUPABASE_URL
    SUPABASE_KEY   (usa la "anon" key para el frontend; la "service_role"
                    key solo en procesos de backend/carga masiva, nunca
                    en código que se despliegue públicamente)

Instalación:
    pip install supabase python-dotenv
"""

import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")


def get_client() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError(
            "Faltan SUPABASE_URL y/o SUPABASE_KEY. Configúralas en un archivo .env "
            "(copia .env.example) o en las variables de entorno / secrets de Streamlit."
        )
    return create_client(SUPABASE_URL, SUPABASE_KEY)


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
