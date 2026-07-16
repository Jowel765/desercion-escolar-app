# 🎓 Predicción de Deserción Escolar - Perú

Aplicación de Machine Learning end-to-end para predecir el riesgo de deserción
escolar de estudiantes peruanos, con:

- **Modelo** (`model/`): Random Forest entrenado con scikit-learn.
- **Frontend + "API"** (`app/`): app en **Streamlit** que sirve como interfaz
  de usuario y como capa de servicio del modelo (predicción individual, por
  lote, y dashboard).
- **Base de datos** (`database/`): esquema y cliente para **Supabase**
  (Postgres gestionado), donde se guardan las predicciones y, opcionalmente,
  el dataset de estudiantes.
- **Datos** (`data/`): generador de dataset sintético + instrucciones para
  reemplazarlo por datos reales del portal de datos abiertos del Perú.

```
desercion_escolar/
├── app/
│   └── streamlit_app.py        # Frontend + lógica de predicción
├── data/
│   ├── generate_synthetic_data.py
│   ├── raw/                    # <- coloca aquí los archivos reales descargados
│   └── processed/
│       └── dataset_desercion.csv
├── model/
│   ├── train_model.py
│   ├── modelo_desercion.joblib # generado al entrenar
│   ├── metricas.json
│   └── feature_importance.csv
├── database/
│   ├── schema.sql              # DDL para crear las tablas en Supabase
│   ├── db.py                   # cliente Python (conexión, insert, consultas)
│   └── upload_dataset.py       # sube el dataset a Supabase
├── .env.example
├── .streamlit/secrets.toml.example
└── requirements.txt
```

## 1. Instalación

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Datos

### Opción A: dataset sintético (para probar todo el pipeline ya mismo)

```bash
python data/generate_synthetic_data.py
```

Esto crea `data/processed/dataset_desercion.csv` con ~6000 estudiantes
sintéticos, generados a partir de los **factores de riesgo reales** reportados
por MINEDU/INEI/GRADE (trabajo infantil, ruralidad, repitencia, distancia al
colegio, nivel socioeconómico, inasistencias, acceso a internet, etc.).

### Opción B: datos reales de datos abiertos del Perú

1. Descarga el dataset distrital de deserción:
   **"Tasa y número de desertores en Educación Primaria y Secundaria
   2023/2024"** (MINEDU), disponible en la Plataforma Nacional de Datos
   Abiertos:
   `https://www.datosabiertos.gob.pe/dataset/tasa-y-número-de-desertores-en-educación-primaria-y-secundaria-20232024`
   (tasa interanual y número absoluto de desertores por distrito, calculado
   como alumnos matriculados en 2023 que no volvieron a matricularse en 2024).

2. Descarga el **Censo Escolar / Padrón de Instituciones Educativas** (para
   obtener características por colegio: gestión, área, nivel, servicios):
   `https://www.datosabiertos.gob.pe/dataset/censo-escolar`

3. Guarda ambos archivos en `data/raw/`.

4. Cruza ambas fuentes por **UBIGEO/distrito** para construir un dataset por
   institución educativa con las mismas columnas que usa el modelo (ver la
   lista de columnas en `model/train_model.py` -> `CATEGORICAL` / `NUMERIC`).
   Nota: el dataset oficial de deserción está agregado por distrito (tasa,
   no por alumno individual); para un modelo a nivel de alumno necesitarás
   además un registro de matrícula/seguimiento nominal (p. ej. si tu colegio
   ya lleva ese registro internamente, es el mejor insumo). El pipeline de
   entrenamiento no cambia, solo el CSV de entrada.

5. Guarda el resultado como `data/processed/dataset_desercion.csv` con las
   mismas columnas y vuelve a entrenar (paso 3 abajo).

## 3. Entrenar el modelo

```bash
python model/train_model.py
```

Guarda `model/modelo_desercion.joblib`, `model/metricas.json` y
`model/feature_importance.csv`.

## 4. Configurar Supabase

1. En tu proyecto de Supabase, ve a **SQL Editor** y ejecuta el contenido de
   `database/schema.sql` (crea las tablas `estudiantes` y `predicciones`).
2. Copia `.env.example` a `.env` y completa con tus credenciales
   (**Project Settings > API** en el dashboard de Supabase):

   ```
   SUPABASE_URL=https://TU-PROYECTO.supabase.co
   SUPABASE_KEY=tu_anon_key
   ```

3. (Opcional) Sube el dataset de estudiantes a Supabase:

   ```bash
   python database/upload_dataset.py
   ```

### Despliegue en Streamlit Community Cloud

En vez de `.env`, usa **Settings > Secrets** de tu app y pega:

```toml
SUPABASE_URL = "https://TU-PROYECTO.supabase.co"
SUPABASE_KEY = "tu_anon_key"
```

(ver `.streamlit/secrets.toml.example` para más detalle e integrarlo en
`database/db.py`).

## 5. Ejecutar la aplicación

```bash
streamlit run app/streamlit_app.py
```

La app tiene 4 secciones:

- **Predicción individual**: formulario con los datos de un/a estudiante →
  probabilidad y nivel de riesgo (Bajo/Medio/Alto), guardado en Supabase.
- **Predicción por lote (CSV)**: sube un CSV con varios estudiantes y obtén
  las predicciones de todos, con descarga de resultados.
- **Dashboard / Histórico**: consulta las predicciones guardadas en
  Supabase, con métricas y gráficos.
- **Acerca del modelo**: métricas de evaluación e importancia de variables.

## 6. Notas sobre seguridad de Supabase

- Usa la **anon key** en el frontend (Streamlit), nunca la `service_role`
  key, ya que esta última se ejecuta en el navegador/servidor de terceros.
- Las políticas de Row Level Security (`schema.sql`) incluidas son
  permisivas ("allow all") para desarrollo. Antes de producción, restringe
  el acceso según tus necesidades (p. ej. solo lectura pública, escritura
  solo autenticada, etc.).

## 7. Próximos pasos sugeridos

- Reemplazar el dataset sintético por datos reales de matrícula/asistencia.
- Probar otros modelos (XGBoost, regresión logística) y comparar con
  `roc_auc`/`f1_score` ya calculados.
- Agregar autenticación de usuarios (Supabase Auth) si varios colegios usarán
  la misma app.
- Reentrenar periódicamente con nuevas predicciones + resultados reales
  (columna `desercion_real` en la tabla `estudiantes`) para medir *drift*.
