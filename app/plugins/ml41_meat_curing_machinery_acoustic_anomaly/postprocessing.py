"""Builds response dicts for predict_inline/predict_batch from raw inference scores."""
from __future__ import annotations

from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import SCORE_TYPE_BY_MODEL


# pylint: disable-next=too-many-arguments
def build_inline_result(
    *, model_id: str, machine: str, machine_id: str, snr: str,
    model_type: str, anomaly_score: float, threshold: float,
) -> dict:
    """Build the predict_inline response dict; label is 1 when anomaly_score >= threshold."""
    return {
        "model_id": model_id,
        "machine": machine,
        "machine_id": machine_id,
        "snr": snr,
        "model_type": model_type,
        "score_type": SCORE_TYPE_BY_MODEL[model_type],
        "anomaly_score": round(anomaly_score, 6),
        "predicted_label": int(anomaly_score >= threshold),
        "threshold_used": threshold,
    }
