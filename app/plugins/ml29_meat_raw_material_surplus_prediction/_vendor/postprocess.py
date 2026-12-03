"""Formato y priorización de las predicciones operativas.

Verbatim copy of inbox/a29/codigo/src/predict/postprocess.py (tag v3.1, sha256
0efb54dc9616b3fa310fe8164cb880784b5b7181a86373280abd2bcdbc49c4bb). Do not edit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_ALERT = {
    "absolute_threshold_kg": 20.0,
    "assigned_fraction_threshold": 0.025,
}

DEFAULT_REVIEW = {"daily_capacity": 2}


def relevance_threshold_kg(
    frame: pd.DataFrame,
    alert_config: dict[str, float] | None = None,
) -> np.ndarray:
    """Calcula el umbral de relevancia específico de cada orden."""
    thresholds = {**DEFAULT_ALERT, **(alert_config or {})}
    assigned = frame["cantidad_mp_asignada_kg"].to_numpy(dtype=float)
    return np.maximum(
        thresholds["absolute_threshold_kg"],
        thresholds["assigned_fraction_threshold"] * assigned,
    )


def expected_overallocation_kg(frame: pd.DataFrame) -> np.ndarray:
    """MP asignada por encima de la necesaria con el rendimiento histórico."""
    historical_yield = frame["rendimiento_historico_pct"].to_numpy(dtype=float) / 100.0
    need = frame["tamano_lote_planificado_kg"].to_numpy(dtype=float) / np.clip(
        historical_yield, 0.5, 1.0
    )
    return frame["cantidad_mp_asignada_kg"].to_numpy(dtype=float) - need


def balance_rule_kg(frame: pd.DataFrame) -> np.ndarray:
    """Regla transparente sin modelo: sobreasignación menos demanda planificada.

    Es el baseline operativo contra el que se compara el modelo: lo que un
    planificador podría calcular a mano con los mismos datos preoperativos.
    """
    demand = frame["demanda_compatible_72h_kg"].to_numpy(dtype=float)
    return np.maximum(0.0, expected_overallocation_kg(frame) - demand)


def daily_rank(dates: pd.Series, score: np.ndarray) -> np.ndarray:
    """Posición de cada orden dentro de su día (1 = mayor puntuación)."""
    order = pd.DataFrame(
        {"fecha": dates.astype(str).to_numpy(), "score": np.asarray(score, dtype=float)}
    )
    return (
        order.groupby("fecha")["score"]
        .rank(method="first", ascending=False)
        .astype(int)
        .to_numpy()
    )


def suggested_action(
    frame: pd.DataFrame,
    estimated_kg: np.ndarray,
    threshold_kg: np.ndarray,
    review: np.ndarray,
) -> np.ndarray:
    """Sugiere qué revisar a partir del balance previsto.

    Son reglas deterministas sobre datos preoperativos, no un optimizador ni
    una explicación causal de la predicción del modelo.
    """
    overallocation = expected_overallocation_kg(frame)
    demand = frame["demanda_compatible_72h_kg"].to_numpy(dtype=float)
    shelf_life = frame["vida_util_restante_dias"].to_numpy(dtype=float)
    action = np.select(
        [
            ~review,
            shelf_life <= 3,
            overallocation >= threshold_kg,
            demand < estimated_kg,
        ],
        [
            "ninguna",
            "adelantar_consumo_mp_vida_corta",
            "ajustar_cantidad_liberada",
            "buscar_orden_compatible_72h",
        ],
        default="revisar_estado_mp",
    )
    return action


def format_output(
    frame: pd.DataFrame,
    estimated_kg: np.ndarray,
    alert_config: dict[str, float] | None = None,
    review_config: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Construye la lista diaria de revisión desde una estimación en kg."""
    capacity = int({**DEFAULT_REVIEW, **(review_config or {})}["daily_capacity"])
    estimated_kg = np.maximum(0.0, np.asarray(estimated_kg, dtype=float))
    threshold = relevance_threshold_kg(frame, alert_config)
    rank = daily_rank(frame["fecha_produccion"], estimated_kg)
    above_threshold = estimated_kg >= threshold
    review = (rank <= capacity) & above_threshold
    identifiers = (
        frame["id_orden"].astype(str).to_numpy()
        if "id_orden" in frame
        else frame.index.astype(str).to_numpy()
    )
    result = pd.DataFrame(
        {
            "id_orden": identifiers,
            "fecha_produccion": frame["fecha_produccion"].astype(str).to_numpy(),
            "familia_producto": frame["familia_producto"].astype(str).to_numpy(),
            "excedente_estimado_kg": np.round(estimated_kg, 2),
            "excedente_estimado_pct_mp_asignada": np.round(
                100.0
                * estimated_kg
                / frame["cantidad_mp_asignada_kg"].to_numpy(dtype=float),
                3,
            ),
            "umbral_relevancia_kg": np.round(threshold, 2),
            "supera_umbral_relevancia": above_threshold.astype(int),
            "rango_dia": rank,
            "revisar": review.astype(int),
            "kg_sobre_necesidad_estimada": np.round(
                np.maximum(0.0, expected_overallocation_kg(frame)), 1
            ),
            "accion_sugerida": suggested_action(frame, estimated_kg, threshold, review),
        }
    )
    if "excedente_post_transformacion_kg" in frame:
        result["excedente_observado_kg_solo_auditoria"] = frame[
            "excedente_post_transformacion_kg"
        ].to_numpy()
    return result.sort_values(["fecha_produccion", "rango_dia"]).reset_index(drop=True)
