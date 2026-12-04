"""Pydantic DTOs for the ml22 /train endpoint."""
from datetime import date

from pydantic import BaseModel, Field

from app.application.dto.plugin_dto import (
    PluginDTO,
    PromotingTrainRunId,
    PromotingUploadWarning,
    PublishedBaseVersion,
)


class TrainRequest(PluginDTO):
    """Retrain the three horizons with the production scheme of the AI team (final)."""

    data_path: str = Field(
        ...,
        description=(
            "Ruta local o s3:// a un ZIP (o directorio local) con los ficheros canónicos que "
            "escribe scripts/ingest_v15_sources.py: milk_prices.csv, dairy_product_prices.csv, "
            "US_Corn-Futures.csv y Brent_Oil-Futures.csv (y opcionalmente "
            "milk_prices_status.json). Se reconstruye el dataset semanal desde 2006-01-21 y se "
            "entrena un modelo por horizonte con todas las semanas de objetivo observado. Los "
            "ficheros pasan a ser los del modelo base nuevo (con ellos se predice en inline)."
        ),
    )
    mlflow_run_id: PromotingTrainRunId = ""
    as_of: date | None = Field(
        default=None,
        description=(
            "Fecha de corte del dataset (YYYY-MM-DD); por defecto, hoy. Solo entran las semanas "
            "anteriores con las 4 fuentes disponibles. El artefacto entregado usa 2026-10-05."
        ),
    )


class HorizonTrainMetrics(BaseModel):
    """One horizon of the retraining (--eval-scheme final: no holdout).

    The MAEs are on the inner validation, which also calibrates the ensemble weights: they are
    optimistic and only useful to compare with persistence and between retrainings (manifest
    KI-07); the reference errors are the walk-forward ones of /stats.
    """

    val_internal_mae: float = Field(..., description="MAE del ensemble (€/100 L) en val_internal")
    val_internal_mae_persistence: float = Field(
        ..., description="MAE de la persistencia (precio publicado actual) en val_internal")
    component_mae: dict[str, float] = Field(
        ..., description="MAE en val_internal de drnn, xgb, lgbm y catboost")
    ensemble_weights: dict[str, float]
    drnn_epochs: int | None = Field(
        default=None, description="Épocas de la GRU hasta el early stopping (None: sin GRU)")
    n_train_sub: int
    n_val_internal: int
    trained_until: str = Field(
        ..., description="Última semana de entrenamiento (su objetivo es h semanas después)")


class TrainResponse(PluginDTO):
    """Per-horizon summary of the retraining and the published base version."""

    detail: str
    h4w: HorizonTrainMetrics
    h12w: HorizonTrainMetrics
    h26w: HorizonTrainMetrics
    n_weeks: int
    first_week: str
    last_week: str
    as_of: str
    training_time_s: float
    mlflow_run_id: str = ""
    upload_warning: PromotingUploadWarning = None
    base_version: PublishedBaseVersion = None
