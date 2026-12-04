"""Artifact loading for ml29 — the delivered ``modelo_excedentes.joblib``, served bit for bit.

The joblib is a dict (the "bundle") holding the fitted sklearn Pipeline under ``regressor`` and
the inference metadata (``predictor_columns``, ``prediction_mode``, ``alert``, ``review``…). Its
Pipeline pickles ``FunctionTransformer(add_model_features)`` by reference as
``src.data_processing.preprocess.add_model_features``, the module path of the AI team's repo.
That path is aliased to the plugin's verbatim copy (``_vendor/preprocess.py``) so the delivered
artifact unpickles unchanged (same pattern as ml30 and ml47; manifest KI-04).

The same loader serves the base artifact (ArtifactStore, local copy or S3) and a user model
retrained into MLflow (mlflow_utils), so both are validated the same way.
"""
from __future__ import annotations

import logging
import os
import sys
import types
import warnings
from typing import Any

import joblib

from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor import preprocess
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    ARTIFACT_FOLDER_NAME,
    MODEL_FILENAME,
    PREDICTION_MODE,
    PREDICTOR_COLUMNS,
)

logger = logging.getLogger(__name__)

# modelo_excedentes.joblib was pickled with add_model_features living in
# src.data_processing.preprocess (training repo). Alias that module path to the vendored copy.
sys.modules.setdefault("src", types.ModuleType("src"))
sys.modules.setdefault("src.data_processing", types.ModuleType("src.data_processing"))
sys.modules["src.data_processing.preprocess"] = preprocess

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)

REQUIRED_BUNDLE_KEYS = ("regressor", "predictor_columns")


def _joblib_load(path: str) -> Any:
    """joblib.load that logs (once) the sklearn version mismatch instead of spamming warnings.

    The delivered bundle comes from scikit-learn 1.9.1 and the repo pins 1.5.2 (manifest KI-03);
    the 1.561 test predictions were checked to be identical, so the warning is logged, not raised.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(path)
    versions = {
        str(w.message).rsplit("from version ", maxsplit=1)[-1].split(" when")[0]
        for w in caught
        if w.category.__name__ == "InconsistentVersionWarning"
    }
    if versions:
        logger.warning(
            "ml29: %s se serializó con scikit-learn %s (versión distinta de la instalada); "
            "predicción verificada en outputs/a29/verification_report.md.",
            os.path.basename(str(path)),
            ", ".join(sorted(versions)),
        )
    return obj


def validate_bundle(bundle: Any) -> dict:
    """Check that ``bundle`` is the excess-prediction bundle this plugin knows how to serve.

    Raises ``ValueError`` (an artifact error: 422 for a user run, see require_user_model) when
    the file is not a bundle dict, lacks the regressor, or was trained for other columns or
    another prediction mode.
    """
    if not isinstance(bundle, dict):
        raise ValueError(f"{MODEL_FILENAME} no contiene el bundle esperado (dict).")
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ValueError(f"{MODEL_FILENAME} no contiene las claves {missing}.")
    if list(bundle["predictor_columns"]) != PREDICTOR_COLUMNS:
        raise ValueError(
            f"{MODEL_FILENAME} se entrenó con otras columnas predictoras: "
            f"{list(bundle['predictor_columns'])}."
        )
    mode = bundle.get("prediction_mode")
    if mode not in (None, PREDICTION_MODE):
        raise ValueError(f"Modo de predicción no soportado en {MODEL_FILENAME}: {mode}.")
    return bundle


def load_bundle(path: str) -> dict:
    """Load and validate a bundle file (base artifact or a downloaded MLflow model)."""
    return validate_bundle(_joblib_load(path))


def load_artifacts() -> dict:
    """Load the served base bundle from artifacts/<ARTIFACT_FOLDER_NAME>/ (or S3)."""
    bundle = load_bundle(str(_store.path(MODEL_FILENAME)))
    logger.info(
        "ml29 artifacts loaded — %s (%s, mode=%s)",
        MODEL_FILENAME,
        bundle.get("regressor_name"),
        bundle.get("prediction_mode"),
    )
    return bundle
