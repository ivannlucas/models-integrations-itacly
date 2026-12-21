"""Model loading for ml37 — LSTM multitask classifier (4 heads), served variant
no_virtual_v1__rand_scool.

Keras backend: TensorFlow, as the delivered code (inbox/a37/codigo/src/training/trainer.py and
src/predict/predictor.py import tensorflow; KERAS_BACKEND is never set). The model ran on torch
while every model shared one image whose Python had no tensorflow 2.19.0 wheel; the ml37 image
(Python 3.10) installs the team's tensorflow 2.19.0. Set before keras is first imported.
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402  pylint: disable=wrong-import-position

from app.infrastructure.artifact_store import ArtifactStore  # noqa: E402  pylint: disable=wrong-import-position
from app.plugins.ml37_wine_press_predictive_maintenance.constants import (  # noqa: E402  pylint: disable=wrong-import-position
    ARTIFACT_FOLDER_NAME,
    CLASS_MAPPINGS_FILENAME,
    CLASS_ORDERS,
    F_SCHEMA,
    MODEL_FILENAME,
    PHYSICAL_SENSORS,
    SCALER_FILENAME,
    SHAP_BACKGROUND_FILENAME,
    TARGET_NAMES,
    TIMESTEPS,
)
from app.plugins.ml37_wine_press_predictive_maintenance.preprocessing import (  # noqa: E402  pylint: disable=wrong-import-position
    apply_scaler,
)

logger = logging.getLogger(__name__)

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)


def _load_class_mappings(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        mappings = json.load(fh)

    feature_order = mappings.get("feature_order_final")
    if not isinstance(feature_order, list) or len(feature_order) != F_SCHEMA:
        raise ValueError(
            f"class_mappings.json::feature_order_final debe tener {F_SCHEMA} slots, "
            f"encontrado: {feature_order}"
        )
    if tuple(feature_order[: len(PHYSICAL_SENSORS)]) != PHYSICAL_SENSORS:
        raise ValueError(
            "class_mappings.json::feature_order_final no coincide con el orden vinculante de "
            f"PHYSICAL_SENSORS en constants.py. Esperado={PHYSICAL_SENSORS} | "
            f"encontrado={feature_order[:len(PHYSICAL_SENSORS)]}"
        )

    class_order = mappings.get("class_order_by_target", {})
    for target in TARGET_NAMES:
        expected = CLASS_ORDERS[target]
        found = tuple(class_order.get(target, ()))
        if found != expected:
            raise ValueError(
                f"class_mappings.json::class_order_by_target[{target}] no coincide con "
                f"CLASS_ORDERS en constants.py. Esperado={expected} | encontrado={found}"
            )
    return mappings


def _load_scaler(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        scaler = json.load(fh)
    mean, scale = scaler.get("mean"), scaler.get("scale")
    valid = (
        isinstance(mean, list) and isinstance(scale, list)
        and len(mean) == F_SCHEMA and len(scale) == F_SCHEMA
    )
    if not valid:
        raise ValueError(
            f"scaler.json inválido: 'mean'/'scale' deben ser listas de longitud {F_SCHEMA}"
        )
    return scaler


def _load_shap_background(path: str | None, scaler: dict) -> np.ndarray | None:
    """Unscaled (n, 600, 14) background -> scaled (n, 600, 40) schema_v1 tensors for SHAP,
    with THIS bundle's scaler. None when the file is absent (include_shap then gives xai_error)."""
    if path is None or not os.path.exists(path):
        return None
    raw = np.load(path)
    if raw.ndim != 3 or raw.shape[1:] != (TIMESTEPS, len(PHYSICAL_SENSORS)) or len(raw) == 0:
        raise ValueError(
            f"{SHAP_BACKGROUND_FILENAME} inválido: se esperaba (n, {TIMESTEPS}, "
            f"{len(PHYSICAL_SENSORS)}) sin escalar, encontrado {raw.shape}"
        )
    schema = np.zeros((len(raw), TIMESTEPS, F_SCHEMA), dtype=np.float32)
    schema[:, :, : len(PHYSICAL_SENSORS)] = raw
    return apply_scaler(schema, scaler)


def _load_bundle(
    model_path: str, scaler_path: str, mappings_path: str, background_path: str | None,
) -> dict:
    class_mappings = _load_class_mappings(mappings_path)
    scaler = _load_scaler(scaler_path)
    model = keras.models.load_model(model_path, compile=False)

    output_names = list(getattr(model, "output_names", TARGET_NAMES))
    missing = [t for t in TARGET_NAMES if t not in output_names]
    if missing:
        raise ValueError(f"El modelo cargado no contiene los heads esperados: {missing}")

    return {
        "model": model,
        "scaler": scaler,
        "class_mappings": class_mappings,
        "shap_background": _load_shap_background(background_path, scaler),
    }


def load_model_bundle() -> dict:
    """Load the real LSTM multitask model + scaler + class mappings for no_virtual_v1__rand_scool
    (the served base artifact, via ArtifactStore), plus the SHAP background if published."""
    bundle = _load_bundle(
        str(_store.path(MODEL_FILENAME)),
        str(_store.path(SCALER_FILENAME)),
        str(_store.path(CLASS_MAPPINGS_FILENAME)),
        _optional(_store.optional_path(SHAP_BACKGROUND_FILENAME)),
    )
    logger.info(
        "ml37 base bundle loaded — targets=%s shap_background=%s", TARGET_NAMES,
        "yes" if bundle["shap_background"] is not None else "no",
    )
    return bundle


def load_model_bundle_from_dir(local_path: str) -> dict:
    """Load a user-retrained bundle from a downloaded MLflow run folder (mlflow_utils.py)."""
    return _load_bundle(
        os.path.join(local_path, MODEL_FILENAME),
        os.path.join(local_path, SCALER_FILENAME),
        os.path.join(local_path, CLASS_MAPPINGS_FILENAME),
        os.path.join(local_path, SHAP_BACKGROUND_FILENAME),
    )


def _optional(path) -> str | None:
    return None if path is None else str(path)
