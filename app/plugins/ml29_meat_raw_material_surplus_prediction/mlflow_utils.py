"""MLflow helper for ml29 — load a user-retrained bundle from its MLflow run.

/train uploads the retrained bundle (same dict layout as the delivered modelo_excedentes.joblib)
to the run's ``model`` folder; predict/stats with that ``mlflow_run_id`` load it from there.
"""
from __future__ import annotations

import os

from app.domain.services.mlflow_artifacts import download_run_artifacts
from app.domain.services.mlflow_tracker import require_user_model
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import MODEL_FILENAME
from app.plugins.ml29_meat_raw_material_surplus_prediction.model_loader import load_bundle


@require_user_model  # None or an artifact error with a run_id → UserModelUnavailableError (422)
def download_user_model_from_mlflow(run_id: str):
    """Return (bundle, temp_dir). Caller MUST remove temp_dir (``removing_dir``)."""
    return download_run_artifacts(run_id, _load, prefix="mlflow_ml29_")


def _load(local_path: str):
    """Rebuild the retrained bundle from the downloaded ``model`` folder (None if incomplete)."""
    path = os.path.join(local_path, MODEL_FILENAME)
    if not os.path.exists(path):
        return None
    return load_bundle(path)
