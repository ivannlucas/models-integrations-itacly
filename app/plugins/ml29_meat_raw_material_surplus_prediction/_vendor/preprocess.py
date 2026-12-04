"""Validación y preparación del dataset antes del modelado.

Verbatim copy of inbox/a29/codigo/src/data_processing/preprocess.py (tag v3.1, sha256
026d96679436983b24dc689e3778f7066cf805e7dcc851f75542d6da9ca0c4c6). Only the import of the column
lists changes (they live in the plugin constants instead of synthetic.py). Do not edit: the served
artifact calls ``add_model_features`` through this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    NUMERIC_COLUMNS,
    PREDICTOR_COLUMNS,
)


LINE_CAPACITY = {
    "L1_picado": 1_050.0,
    "L2_embutido": 1_350.0,
    "L3_coccion": 1_500.0,
    "L4_loncheado": 850.0,
}

ENGINEERED_NUMERIC_COLUMNS = [
    "fecha_ordinal",
    "mes_sin",
    "mes_cos",
    "dia_semana_sin",
    "dia_semana_cos",
    "diferencia_asignada_teorica_kg",
    "ratio_asignacion_teorica",
    "ratio_demanda_compatible",
    "carga_estimada_linea",
]


def preprocess_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Limpia y valida los datos crudos sin crear features del modelo."""
    required = set(PREDICTOR_COLUMNS) | {
        "id_orden",
        "excedente_post_transformacion_kg",
        "excedente_relevante",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {missing}")

    processed = data.copy()
    processed["fecha_produccion"] = pd.to_datetime(
        processed["fecha_produccion"], errors="raise"
    ).dt.strftime("%Y-%m-%d")
    for column in NUMERIC_COLUMNS:
        processed[column] = pd.to_numeric(processed[column], errors="raise")
    processed = processed.drop_duplicates(subset="id_orden", keep="last")
    return processed.sort_values(["fecha_produccion", "id_orden"]).reset_index(drop=True)


def add_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Añade ratios y calendario usando solo información preoperativa."""
    transformed = frame.copy()
    dates = pd.to_datetime(transformed["fecha_produccion"], errors="coerce")
    transformed["fecha_ordinal"] = (dates - pd.Timestamp("2024-01-01")).dt.days
    transformed["mes_sin"] = np.sin(2.0 * np.pi * dates.dt.month / 12.0)
    transformed["mes_cos"] = np.cos(2.0 * np.pi * dates.dt.month / 12.0)
    transformed["dia_semana_sin"] = np.sin(2.0 * np.pi * dates.dt.dayofweek / 7.0)
    transformed["dia_semana_cos"] = np.cos(2.0 * np.pi * dates.dt.dayofweek / 7.0)
    theoretical = transformed["consumo_teorico_receta_kg"].clip(lower=1.0)
    planned = transformed["tamano_lote_planificado_kg"].clip(lower=1.0)
    transformed["diferencia_asignada_teorica_kg"] = (
        transformed["cantidad_mp_asignada_kg"] - theoretical
    )
    transformed["ratio_asignacion_teorica"] = (
        transformed["cantidad_mp_asignada_kg"] / theoretical
    )
    transformed["ratio_demanda_compatible"] = (
        transformed["demanda_compatible_72h_kg"] / planned
    )
    capacity = transformed["linea_produccion"].map(LINE_CAPACITY).fillna(1_200.0)
    transformed["carga_estimada_linea"] = planned / capacity
    return transformed.drop(columns="fecha_produccion")
