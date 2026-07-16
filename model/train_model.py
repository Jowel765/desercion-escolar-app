"""
Entrenamiento del modelo de predicción de deserción escolar.

Uso:
    python model/train_model.py

Genera:
    model/modelo_desercion.joblib   -> pipeline completo (preprocesamiento + modelo)
    model/metricas.json             -> métricas de evaluación
    model/feature_importance.csv    -> importancia de variables
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/processed/dataset_desercion.csv"
MODEL_DIR = "model"
TARGET = "desercion"

CATEGORICAL = ["region", "area", "nivel", "gestion", "sexo", "lengua_materna"]
NUMERIC = [
    "grado", "edad", "distancia_colegio_km", "nivel_socioeconomico",
    "trabaja", "convive_con_ambos_padres", "veces_repitio",
    "inasistencias_anuales", "promedio_notas", "acceso_internet",
]
FEATURES = CATEGORICAL + NUMERIC


def cargar_datos(path=DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No se encontró {path}. Corre primero: python data/generate_synthetic_data.py "
            "(o coloca tu dataset real procesado con esas mismas columnas)."
        )
    return pd.read_csv(path)


def construir_pipeline() -> Pipeline:
    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )

    modelo = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocesador", preprocesador), ("modelo", modelo)])


def entrenar():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = cargar_datos()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = construir_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metricas = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "matriz_confusion": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    print("=== Métricas del modelo ===")
    for k, v in metricas.items():
        if k != "matriz_confusion":
            print(f"{k}: {v}")
    print("\n", classification_report(y_test, y_pred, target_names=["No deserta", "Deserta"]))

    # Importancia de variables (nombres tras one-hot)
    nombres_cat = pipeline.named_steps["preprocesador"].transformers_[0][1].get_feature_names_out(CATEGORICAL)
    nombres_features = list(nombres_cat) + NUMERIC
    importancias = pipeline.named_steps["modelo"].feature_importances_
    fi = pd.DataFrame({"feature": nombres_features, "importancia": importancias})
    fi = fi.sort_values("importancia", ascending=False)
    fi.to_csv(f"{MODEL_DIR}/feature_importance.csv", index=False)

    joblib.dump(pipeline, f"{MODEL_DIR}/modelo_desercion.joblib")
    with open(f"{MODEL_DIR}/metricas.json", "w") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    # Guardar también las columnas esperadas, para validar entradas en la app
    with open(f"{MODEL_DIR}/feature_schema.json", "w") as f:
        json.dump({"categorical": CATEGORICAL, "numeric": NUMERIC}, f, indent=2, ensure_ascii=False)

    print(f"\nModelo guardado en {MODEL_DIR}/modelo_desercion.joblib")
    return pipeline, metricas


if __name__ == "__main__":
    entrenar()
