"""
Sube el dataset (sintético o real, procesado) a la tabla 'estudiantes' de Supabase.

Uso:
    python database/upload_dataset.py
"""
import sys
import os

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.db import subir_dataset  # noqa: E402

DATA_PATH = "data/processed/dataset_desercion.csv"

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    n = subir_dataset(df)
    print(f"Se subieron/actualizaron {n} registros en la tabla 'estudiantes'.")
