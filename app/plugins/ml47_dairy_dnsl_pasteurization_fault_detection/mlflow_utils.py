"""MLflow helper de ml47: descarga del modelo reentrenado y subida de artefactos."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.domain.services.mlflow_artifacts import download_run_artifacts
from app.domain.services.mlflow_tracker import BaseMLflowTracker, require_user_model
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.constants import (
    ARTIFACT_FOLDER_NAME,
    MODEL_ID,
    SHAP_BACKGROUND_FILENAME,
)

logger = logging.getLogger(__name__)


@require_user_model
def download_user_model_from_mlflow(run_id: str):
    """Descarga el modelo reentrenado del run.

    Devuelve (model, scaler, feature_cols, ts1_mean_train, shap_background, temp_dir); el llamador
    borra temp_dir. shap_background es None si el run no lo trae (runs anteriores a la XAI).
    """
    loaded = download_run_artifacts(run_id, _load, prefix="mlflow_ml47_")
    if loaded is None:
        return None
    bundle, tmp = loaded
    return (*bundle, tmp)


def _load(local_path: str):
    """Rebuild (model, scaler, feature_cols, ts1_mean_train, shap_background) from ``model``/."""
    # pylint: disable-next=import-outside-toplevel
    from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.model_loader import (
        load_artifacts_from_dir,
    )

    # Same loader as the base model: same dropout, weights_only=True on the user's state_dict.
    model, scaler, feature_cols, ts1_mean_train = load_artifacts_from_dir(Path(local_path))
    # The retrained model travels with its own SHAP background (trainer.save_training_artifacts).
    bg_path = Path(local_path) / SHAP_BACKGROUND_FILENAME
    shap_background = np.load(bg_path) if bg_path.exists() else None
    return model, scaler, feature_cols, ts1_mean_train, shap_background


def upload_artifacts_to_mlflow(
    artifact_dir: str,
    mlflow_run_id: str = "",
    metrics: dict | None = None,
) -> str:
    """Upload training artifacts to MLflow and return the run_id.

    If mlflow_run_id is provided, logs to that existing run.
    Otherwise starts a new run under the ml47 experiment.
    """
    return _upload_with_uri(BaseMLflowTracker.TRACKING_URI, artifact_dir, mlflow_run_id, metrics)


def _upload_with_uri(
    uri: str,
    artifact_dir: str,
    mlflow_run_id: str = "",
    metrics: dict | None = None,
) -> str:
    import mlflow  # pylint: disable=import-outside-toplevel

    def make_tracker(run_id: str) -> BaseMLflowTracker:
        t = BaseMLflowTracker(run_id)
        t.TRACKING_URI = uri
        t.connect(run_id)
        return t

    mlflow.set_tracking_uri(uri)

    if mlflow_run_id:
        tracker = make_tracker(mlflow_run_id)
    else:
        mlflow.set_experiment(ARTIFACT_FOLDER_NAME)
        with mlflow.start_run() as run:
            mlflow_run_id = run.info.run_id
            tracker = make_tracker(mlflow_run_id)

    if metrics:
        tracker.log_metrics(metrics)
        tracker.set_tags({"model_id": MODEL_ID})

    tracker.upload_artifacts(artifact_dir, artifact_path="model")

    logger.info("Artifacts uploaded to MLflow (uri=%s) run_id=%s", uri, mlflow_run_id)
    return mlflow_run_id
