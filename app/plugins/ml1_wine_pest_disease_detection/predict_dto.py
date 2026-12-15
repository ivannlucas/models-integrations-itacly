"""Pydantic request/response DTOs for the ml1 vineyard pest/disease ``/predict`` endpoint."""
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

from app.application.dto.plugin_dto import BatchRequestBase, PluginDTO
from app.plugins.ml1_wine_pest_disease_detection.constants import SENSOR_COLS

_SENSORS_DESC = (
    f"Telemetria IIoT de los ultimos 5 dias, 9 campos obligatorios (configuracion de produccion, "
    f"exclude_gases=true): {list(SENSOR_COLS)}. CO2_ppm/VOC_ppb se aceptan pero se ignoran."
)


class PredictInlineRequest(PluginDTO):
    """Inline request: one sample — optional image + required sensor telemetry."""

    mode: Literal["inline"] = "inline"
    image_base64: str | None = Field(
        default=None,
        description=(
            "Imagen de hoja/racimo en base64 (JPG/PNG), opcional. Sin ella, el sistema responde "
            "en modo de contingencia tabular (solo riesgo, via Random Forest)."
        ),
    )
    image_name: str | None = Field(
        default=None,
        description=(
            "Nombre del fichero de la imagen, solo para la columna Nombre_Imagen de la salida. "
            "Sin imagen la salida lleva SIN_IMAGEN."
        ),
    )
    sensors: dict[str, float] = Field(..., description=_SENSORS_DESC)
    mlflow_run_id: str = Field(
        default="", description="MLflow run ID de los RandomForest reentrenados por el usuario"
    )


class PredictBatchRequest(BatchRequestBase):
    """Batch request: a ZIP containing one CSV (Path_Imagen + sensor columns) and the images
    it references (at the ZIP root or under an images/ subfolder — both are searched by
    filename), the same contract as the original --input CSV + images_dir."""

    data_path: str = Field(
        ...,
        description=(
            "Ruta local o s3:// a un ZIP con el CSV de entrada y las imagenes referenciadas"
        ),
    )
    mlflow_run_id: str = Field(
        default="", description="MLflow run ID de los RandomForest reentrenados por el usuario"
    )


PredictRequest = Annotated[
    Union[PredictInlineRequest, PredictBatchRequest],
    Field(discriminator="mode"),
]


class PredictionRow(BaseModel):
    """The columns of the original predictor.py::predict_dataframe output, in its order:
    ID, Nombre_Imagen, Metodo, Prediccion, Confianza, Riesgo. Confianza is a percentage
    (0-100, two decimals) instead of the original "64.87%" text, so it stays numeric."""

    ID: int = Field(..., description="Fila del CSV de entrada (0 en inline)")
    Nombre_Imagen: str = Field(
        ..., description="Nombre del fichero de la imagen, o SIN_IMAGEN si la fila no trae foto"
    )
    Metodo: str = Field(..., description="HIBRIDO_ENSAMBLE | RIESGO_TABULAR_EXPERT")
    Prediccion: str = Field(
        ..., description="Una de las 15 clases, o IMAGEN_NO_DISPONIBLE si no se aporto imagen"
    )
    Confianza: float = Field(
        ...,
        description=(
            "Confianza de la clase ganadora en porcentaje [0, 100], dos decimales; 0 sin imagen"
        ),
    )
    Riesgo: float = Field(
        ..., description="Indice de riesgo epidemiologico [0, 1], cuatro decimales"
    )


class PredictInlineResponse(PluginDTO, PredictionRow):
    """Inline response: model_id + the same columns as one batch row."""

    model_id: str


class BatchPrediction(PredictionRow):
    """One row of a predict_batch result (error: why the row could not be diagnosed)."""

    error: str | None = None
    annotated_image: str | None = Field(
        default=None,
        description=(
            "Miniatura JPEG en base64 (lado mayor <= 256 px) de la foto analizada, para la vista "
            "de resultados de la plataforma; null si la fila no tenia foto o no se pudo leer"
        ),
    )


class PredictBatchResponse(PluginDTO):
    """Batch response: one prediction per input CSV row."""

    model_id: str
    predictions: list[BatchPrediction]
    n_rows: int
    n_predictions: int = Field(..., description="Filas sin error")
    output_path: str | None = None


PredictResponse = Union[PredictInlineResponse, PredictBatchResponse]
