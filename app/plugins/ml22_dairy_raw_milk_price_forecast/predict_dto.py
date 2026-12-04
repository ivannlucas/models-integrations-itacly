"""Pydantic request/response DTOs for the ml22 /predict endpoint."""
from datetime import date
from typing import Annotated, Any, Literal, Union

from pydantic import Field

from app.application.dto.plugin_dto import (
    BatchResponseBase,
    InlineRequestBase,
    PluginDTO,
    UnusedThreshold,
)

_RUN_DESC = (
    "MLflow run ID de un reentreno guardado en un run (vacío = modelo base vigente, que ya es el "
    "último reentreno publicado)."
)
_AS_OF_DESC = (
    "Fecha de corte (YYYY-MM-DD). La predicción parte de la última semana (sábado) anterior con "
    "las 4 fuentes disponibles. Por defecto, hoy. Una fecha pasada reproduce la predicción que "
    "se habría hecho entonces con las fuentes del modelo (--as-of del script original)."
)
_HORIZONS_DESC = "Horizontes a devolver (subconjunto de 4w, 12w, 26w). Vacío = los tres."

_PREDICTIONS_DESC = (
    "Una fila por horizonte con las columnas de scripts/infer_v15_milk_price.py: "
    "fecha_referencia (sábado de partida), horizonte, fecha_objetivo (+h semanas), mes_objetivo "
    "(mes cuyo precio estará publicado en la fecha objetivo: mes de la fecha objetivo - 2), "
    "precio_publicado_actual y mes_precio_actual (€/100 L, leche cruda de vaca en España, MMO), "
    "prediccion (€/100 L), delta (cambio previsto), validacion (error vs persistencia en el "
    "walk-forward y en la confirmación 2024-2026), dato_provisional_en_entrada, modelo, "
    "entrenado_hasta, fecha_corte, desfase_referencia_dias y fuentes_desactualizadas."
)
_STATUS_DESC = (
    "Estado de las fuentes en la fecha de corte: último dato de leche (mensual), mantequilla/SMP "
    "(semanal) y futuros de maíz y Brent (diarios), su desfase y si está desactualizada."
)
_WARNINGS_DESC = (
    "Avisos del script original: fuentes desactualizadas, semana de referencia > 7 días antes de "
    "la fecha de corte, precio actual provisional, horizontes cuyo mes objetivo es el ya publicado."
)


class PredictBatchRequest(PluginDTO):
    """Batch request: the 4 source files; predicts every horizon from their last week.

    The generic use case only forwards data_path/mlflow_run_id to predict_batch, so the cut-off
    date is today (the original's default) and as_of/horizons exist in inline mode only.
    """

    mode: Literal["batch"] = "batch"
    mlflow_run_id: str = Field(default="", description=_RUN_DESC)
    data_path: str = Field(
        ...,
        description=(
            "Ruta local o s3:// a un ZIP (o directorio local) con los ficheros canónicos que "
            "escribe scripts/ingest_v15_sources.py: milk_prices.csv, dairy_product_prices.csv, "
            "US_Corn-Futures.csv y Brent_Oil-Futures.csv (y opcionalmente "
            "milk_prices_status.json), en cualquier subcarpeta. Se predice con la fecha de corte "
            "de hoy; para otra fecha, modo inline con as_of."
        ),
    )


class PredictInlineRequest(InlineRequestBase):
    """Inline request: predict from the sources bundled with the base model."""

    threshold: UnusedThreshold = None
    mlflow_run_id: str = Field(default="", description=_RUN_DESC)
    as_of: date | None = Field(default=None, description=_AS_OF_DESC)
    horizons: list[Literal["4w", "12w", "26w"]] | None = Field(default=None,
                                                               description=_HORIZONS_DESC)


class _PredictResponseFields(PluginDTO):
    n_predictions: int
    source_status: list[dict[str, Any]] = Field(..., description=_STATUS_DESC)
    warnings: list[str] = Field(default_factory=list, description=_WARNINGS_DESC)


class PredictBatchResponse(BatchResponseBase, _PredictResponseFields):
    """Batch response (one row per horizon)."""

    predictions: list[dict[str, Any]] = Field(..., description=_PREDICTIONS_DESC)


class PredictInlineResponse(_PredictResponseFields):
    """Inline response (one row per requested horizon)."""

    model_id: str
    predictions: list[dict[str, Any]] = Field(..., description=_PREDICTIONS_DESC)


PredictRequest = Annotated[
    Union[PredictBatchRequest, PredictInlineRequest],
    Field(discriminator="mode"),
]

PredictResponse = Union[PredictBatchResponse, PredictInlineResponse]
