"""Pydantic DTOs for the ml41 acoustic anomaly ``/train`` endpoint."""
from typing import Literal

from pydantic import Field

from app.application.dto.plugin_dto import PluginDTO, TrainRequestBase


class TrainRequest(TrainRequestBase):
    """Train request: ZIP of WAVs per combination plus the target MLflow run."""
    data_path: str = Field(
        ...,
        description=(
            "Path to a ZIP file with structure {snr}_{machine}/{machine_id}/{normal,abnormal}/"
            "*.wav (same layout the original raw dataset uses). Each combination is trained with "
            "its machine's final model (baseline for fan/slider/valve, ViT-Tiny for pump). "
            "'normal' is required per combination; 'abnormal' is optional — if present, "
            "auc/fnr/fpr/recall/"
            "threshold are also computed for that combination, otherwise only training-loss "
            "metrics are returned. The checkpoint is then saved with threshold=null; "
            "prediction requires an explicit threshold override or training with both classes."
        ),
    )


class CombinationTrainMetrics(PluginDTO):
    """Training metrics for one retrained (machine, machine_id, snr) combination."""
    machine: str
    machine_id: str
    snr: str
    model_type: Literal["baseline_autoencoder", "audio_mae_vit_tiny"] = Field(
        ...,
        description="Final model of the machine: baseline for fan/slider/valve, ViT-Tiny for pump",
    )
    best_val_loss: float
    n_train: int = Field(
        ..., description="Training samples: clips (ViT-Tiny) or 5-frame windows (baseline)"
    )
    n_val: int = Field(
        ..., description="Validation samples: clips (ViT-Tiny) or 5-frame windows (baseline)"
    )
    n_abnormal_samples: int | None = None
    auc_mse: float | None = Field(
        default=None, description="AUC of the reconstruction error (the baseline's decision score)"
    )
    auc_maha: float | None = Field(
        default=None, description="AUC of the Mahalanobis distance (ViT-Tiny's decision score)"
    )
    fnr: float | None = None
    fpr: float | None = None
    recall: float | None = None
    threshold: float | None = None


class TrainResponse(PluginDTO):
    """Train response: per-combination metrics and optional upload warning."""
    detail: str
    per_combination: list[CombinationTrainMetrics]
    upload_warning: str | None = Field(
        default=None,
        description=(
            "Aviso si el entrenamiento terminó pero el modelo no se ha podido guardar en MLflow"
        ),
    )
