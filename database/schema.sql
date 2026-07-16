-- ============================================================
-- Schema para el proyecto "Predicción de Deserción Escolar"
-- Ejecutar en: Supabase Dashboard > SQL Editor
-- ============================================================

-- Tabla con el dataset de entrenamiento/histórico (opcional, para
-- tener trazabilidad de qué datos alimentaron el modelo)
create table if not exists estudiantes (
    id              bigint generated always as identity primary key,
    id_estudiante   text unique not null,
    region          text not null,
    area            text not null check (area in ('Urbana', 'Rural')),
    nivel           text not null check (nivel in ('Primaria', 'Secundaria')),
    grado           int not null,
    gestion         text not null check (gestion in ('Pública', 'Privada')),
    sexo            text not null check (sexo in ('M', 'F')),
    edad            int not null,
    lengua_materna  text not null,
    distancia_colegio_km       numeric not null,
    nivel_socioeconomico       int not null check (nivel_socioeconomico between 1 and 5),
    trabaja                    boolean not null default false,
    convive_con_ambos_padres   boolean not null default true,
    veces_repitio               int not null default 0,
    inasistencias_anuales      int not null default 0,
    promedio_notas             numeric not null,
    acceso_internet            boolean not null default false,
    desercion_real              boolean,               -- null si aún no se sabe
    created_at                 timestamptz not null default now()
);

-- Tabla donde se guardan las predicciones hechas por la app Streamlit
create table if not exists predicciones (
    id                  bigint generated always as identity primary key,
    id_estudiante       text,                       -- referencia opcional a 'estudiantes'
    input_data          jsonb not null,             -- features usadas en la predicción
    probabilidad_desercion numeric not null check (probabilidad_desercion between 0 and 1),
    prediccion          boolean not null,           -- true = riesgo de deserción
    nivel_riesgo        text not null check (nivel_riesgo in ('Bajo', 'Medio', 'Alto')),
    version_modelo       text not null default 'v1',
    creado_por           text,                       -- usuario/colegio que hizo la consulta
    created_at           timestamptz not null default now()
);

-- Índices útiles
create index if not exists idx_estudiantes_region on estudiantes (region);
create index if not exists idx_predicciones_created_at on predicciones (created_at desc);
create index if not exists idx_predicciones_riesgo on predicciones (nivel_riesgo);

-- Row Level Security (recomendado). Ajusta las políticas según tu caso de uso.
alter table estudiantes enable row level security;
alter table predicciones enable row level security;

-- Ejemplo de política abierta para desarrollo (¡restringir en producción!)
create policy "allow all - dev" on estudiantes for all using (true) with check (true);
create policy "allow all - dev" on predicciones for all using (true) with check (true);
