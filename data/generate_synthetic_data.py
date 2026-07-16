"""
Generador de dataset sintético de deserción escolar para Perú.

IMPORTANTE - SOBRE LOS DATOS REALES:
Este script genera datos SINTÉTICOS pero realistas, basados en los factores
de riesgo de deserción escolar documentados por fuentes oficiales peruanas:

  - MINEDU/ESCALE - Censo Escolar (características de instituciones educativas)
  - Plataforma Nacional de Datos Abiertos: "Tasa y número de desertores en
    Educación Primaria y Secundaria 2023/2024" (datosabiertos.gob.pe)
  - INEI: "Pandemia y deserción educativa en la Educación Básica Regular:
    factores asociados y posibles efectos, 2017-2021"
  - GRADE (Cueto, 2004): "Factores Predictivos del Rendimiento Escolar,
    Deserción e Ingreso a Educación Secundaria en Zonas Rurales del Perú"

Los factores de riesgo usados aquí (trabajo infantil, ruralidad, repitencia,
distancia al colegio, gestión educativa, inasistencia, nivel socioeconómico)
están tomados de esa literatura.

PARA USAR DATOS REALES EN LUGAR DE SINTÉTICOS:
1. Descarga el dataset distrital desde:
   https://www.datosabiertos.gob.pe/dataset/tasa-y-n%C3%BAmero-de-desertores-en-educaci%C3%B3n-primaria-y-secundaria-20232024
2. Descarga el Padrón de Instituciones Educativas / Censo Escolar desde:
   https://www.datosabiertos.gob.pe/dataset/censo-escolar
3. Coloca los archivos en data/raw/
4. Usa data/build_real_dataset.py (ver README) para cruzar ambas fuentes
   por UBIGEO/distrito y construir features por institución educativa.

Este dataset sintético te permite desarrollar y probar TODO el pipeline
(entrenamiento, API Streamlit, Supabase) mientras gestionas el acceso a
los datos reales, y las columnas están diseñadas para calzar 1 a 1 con
lo que encontrarás en el Censo Escolar real.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

N_STUDENTS = 6000

REGIONES = [
    "Lima", "Arequipa", "Cusco", "Piura", "La Libertad", "Junín",
    "Loreto", "Puno", "Cajamarca", "Ayacucho", "Huancavelica", "Amazonas",
]

# Peso relativo de deserción histórica por región (aprox. a lo reportado
# por MINEDU: sierra/selva rural con tasas más altas que Lima/costa urbana)
REGION_RISK = {
    "Lima": 0.4, "Arequipa": 0.5, "Cusco": 0.9, "Piura": 0.8,
    "La Libertad": 0.6, "Junín": 0.8, "Loreto": 1.3, "Puno": 1.1,
    "Cajamarca": 1.0, "Ayacucho": 1.1, "Huancavelica": 1.3, "Amazonas": 1.2,
}


def generar_dataset(n=N_STUDENTS, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    region = rng.choice(REGIONES, size=n)
    area = rng.choice(["Urbana", "Rural"], size=n, p=[0.68, 0.32])
    nivel = rng.choice(["Primaria", "Secundaria"], size=n, p=[0.45, 0.55])
    gestion = rng.choice(["Pública", "Privada"], size=n, p=[0.82, 0.18])
    sexo = rng.choice(["M", "F"], size=n)

    edad_base = np.where(nivel == "Primaria",
                          rng.integers(6, 12, size=n),
                          rng.integers(12, 18, size=n))

    grado = np.where(nivel == "Primaria",
                      rng.integers(1, 7, size=n),
                      rng.integers(1, 6, size=n))

    lengua_materna = rng.choice(
        ["Castellano", "Quechua", "Aimara", "Otra lengua originaria"],
        size=n, p=[0.78, 0.15, 0.04, 0.03]
    )

    # Distancia al colegio: mayor en zona rural
    distancia_km = np.where(
        area == "Rural",
        rng.gamma(shape=2.0, scale=2.2, size=n),
        rng.gamma(shape=1.2, scale=0.8, size=n),
    ).round(2)

    # Nivel socioeconómico 1 (bajo) a 5 (alto)
    nse = np.clip(
        rng.normal(loc=np.where(area == "Rural", 2.0, 3.0), scale=0.9, size=n),
        1, 5
    ).round().astype(int)

    trabaja = rng.random(n) < np.clip(
        0.08 + (5 - nse) * 0.05 + (area == "Rural") * 0.07, 0, 0.6
    )

    convive_con_ambos_padres = rng.random(n) < np.clip(
        0.55 + (nse - 3) * 0.05, 0.2, 0.9
    )

    veces_repitio = rng.poisson(
        lam=np.clip(0.15 + (5 - nse) * 0.08 + (area == "Rural") * 0.1, 0.05, 1.2)
    )

    inasistencias_anuales = np.clip(
        rng.normal(
            loc=6 + (5 - nse) * 2.5 + (area == "Rural") * 3 + trabaja * 6,
            scale=4, size=n
        ), 0, 60
    ).round().astype(int)

    promedio_notas = np.clip(
        rng.normal(
            loc=14 - (5 - nse) * 0.4 - trabaja * 0.8 - veces_repitio * 0.9,
            scale=1.8, size=n
        ), 5, 20
    ).round(1)

    acceso_internet = rng.random(n) < np.clip(
        0.35 + (nse - 3) * 0.15 + (area == "Urbana") * 0.25, 0.05, 0.95
    )

    riesgo_region = np.array([REGION_RISK[r] for r in region])

    # ---- Construcción del riesgo de deserción (variable latente) ----
    logit = (
        -3.2
        + 0.55 * (area == "Rural")
        + 0.9 * trabaja
        + 0.35 * veces_repitio
        + 0.05 * inasistencias_anuales
        - 0.10 * (promedio_notas - 11)
        - 0.35 * convive_con_ambos_padres
        + 0.5 * (5 - nse)
        + 0.4 * (nivel == "Secundaria")
        + 0.35 * (riesgo_region - 0.8)
        + 0.10 * (distancia_km / 3)
        - 0.25 * acceso_internet
        + rng.normal(0, 0.6, size=n)
    )
    prob_desercion = 1 / (1 + np.exp(-logit))
    desercion = (rng.random(n) < prob_desercion).astype(int)

    df = pd.DataFrame({
        "id_estudiante": [f"EST{100000+i}" for i in range(n)],
        "region": region,
        "area": area,
        "nivel": nivel,
        "grado": grado,
        "gestion": gestion,
        "sexo": sexo,
        "edad": edad_base,
        "lengua_materna": lengua_materna,
        "distancia_colegio_km": distancia_km,
        "nivel_socioeconomico": nse,
        "trabaja": trabaja.astype(int),
        "convive_con_ambos_padres": convive_con_ambos_padres.astype(int),
        "veces_repitio": veces_repitio,
        "inasistencias_anuales": inasistencias_anuales,
        "promedio_notas": promedio_notas,
        "acceso_internet": acceso_internet.astype(int),
        "desercion": desercion,
    })
    return df


if __name__ == "__main__":
    df = generar_dataset()
    out_path = "data/processed/dataset_desercion.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset generado: {out_path}")
    print(df.shape)
    print(df["desercion"].value_counts(normalize=True))
