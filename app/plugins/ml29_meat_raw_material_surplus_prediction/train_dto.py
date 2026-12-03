"""Pydantic DTOs for the ml29 /train endpoint (refit as in ``scripts/train.py``)."""
from pydantic import Field

from app.application.dto.plugin_dto import (
    ConfirmedRunId,
    PluginDTO,
    TrainRequestBase,
    UploadWarning,
)
from app.application.dto.train_dto import MlflowRunId


class TrainRequest(TrainRequestBase):
    """Retraining request: a table like data/processed/dataset_sintetico_excedentes.csv."""

    data_path: str = Field(
        ...,
        description=(
            "Ruta (local o s3://) a un CSV con las 15 columnas predictoras y el objetivo "
            "excedente_post_transformacion_kg (kg observados tras la transformación). Opcionales: "
            "id_orden (se eliminan duplicados) y excedente_relevante (si falta se calcula como "
            "excedente >= max(20 kg, 2,5 % de la MP asignada)). Se necesitan órdenes de al menos "
            "3 fechas: la partición es temporal 60/20/20 por días completos."
        ),
    )
    mlflow_run_id: MlflowRunId = Field(
        ...,
        description=(
            "Run de MLflow donde se persiste el modelo reentrenado. Obligatorio: el artefacto "
            "base nunca se sobrescribe."
        ),
    )


class TrainResponse(PluginDTO):
    """Retraining result: the test metrics of the memoria (Tablas 13, 17, 18) for the refit."""

    detail: str
    test_mae_kg: float = Field(..., description="MAE en test (kg)")
    test_rmse_kg: float = Field(..., description="RMSE en test (kg)")
    test_r2_kg: float = Field(..., description="R² en kg en test")
    test_wape: float = Field(..., description="WAPE en test (fracción)")
    test_bias_kg: float = Field(..., description="Sesgo medio en test (kg)")
    test_mae_pp: float = Field(
        ..., description="MAE relativo en test (puntos porcentuales de MP asignada)"
    )
    test_capture_model: float = Field(
        ..., description="Fracción del excedente real capturada revisando K órdenes/día (test)"
    )
    test_capture_balance_rule: float = Field(
        ..., description="Ídem con la regla de balance sin modelo (test)"
    )
    test_capture_oracle: float = Field(..., description="Ídem con el oráculo (test)")
    val_mae_pp: float = Field(
        ..., description="MAE relativo en validación del modelo ajustado solo con train"
    )
    n_train: int
    n_validation: int
    n_test: int
    split_cutoffs: dict[str, str] = Field(
        default_factory=dict, description="Inicio de validation y de test (fechas)"
    )
    notes: list[str] = Field(default_factory=list, description="Avisos del entrenamiento")
    training_time_s: float
    mlflow_run_id: ConfirmedRunId = ""
    upload_warning: UploadWarning = None
