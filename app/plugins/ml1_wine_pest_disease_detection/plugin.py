"""Ml1WinePestDiseaseDetectionPlugin — VID-Deep_Ensemble vineyard pest/disease image detection.

Hybrid pipeline (faithful port of the delivered src/predict/predictor.py, production config:
Desacoplado + Sin Gases): YOLOv8 crops the leaf/cluster, a soft-voted Deep Ensemble of 3 CNN
backbones (MobileNetV3Small, EfficientNetB0, DenseNet121) classifies one of 15
pests/pathologies, and a decoupled tabular MLP head (trained jointly with each backbone)
estimates a 0-1 epidemiological risk index from 9 IIoT sensor readings. Without an image, the
service falls back to a RandomForest regressor for risk only (the RandomForest classifier is
NOT used in this fallback — see inbox/a01/manifest.yaml known_issues for why: its own audited
accuracy is 11.6% over 15 classes, and the memoria's claim that it IS used here does not match
the delivered code — so it is not even loaded).

Only the 2 RandomForest tabular experts are retrainable via train() — see training.py and
manifest.yaml training.scope_note for why the CNN Deep Ensemble is out of scope.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import NamedTuple

import joblib
import pandas as pd

from app.application.dto.stats_dto import InputField, OutputField, StatsResponse
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.exceptions import (
    DataContractError,
    InvalidImageError,
    ModelNotLoadedError,
)
from app.domain.services.image_thumbnail import encode_thumbnail_bgr
from app.domain.services.mlflow_artifacts import (
    mlflow_run_summary,
    removing_dir,
    require_train_tracker,
    upload_model_to_mlflow,
)
from app.domain.services.plugin_runtime import PluginRuntimeMixin
from app.infrastructure.archive import safe_extract_zip
from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml1_wine_pest_disease_detection import (
    inference,
    model_loader,
    preprocessing,
    training,
)
from app.plugins.ml1_wine_pest_disease_detection.constants import (
    FRAMEWORK,
    IGNORED_GAS_COLS,
    METRICS_REPORTED,
    MODEL_ID,
    NO_IMAGE_NAME,
    SENSOR_COLS,
    VERSION,
)
from app.plugins.ml1_wine_pest_disease_detection.mlflow_utils import (
    RF_RIESGO_MLFLOW_FILENAME,
    download_user_model_from_mlflow,
    log_run_metadata,
)
from app.plugins.ml1_wine_pest_disease_detection.predict_dto import (
    BatchPrediction,
    PredictBatchResponse,
    PredictInlineResponse,
)
from app.plugins.ml1_wine_pest_disease_detection.train_dto import TrainResponse

logger = logging.getLogger(__name__)


class Ml1WinePestDiseaseDetectionPlugin(PluginRuntimeMixin, ModelPluginPort):
    """YOLOv8 + 3-backbone Deep Ensemble + RandomForest fallback.

    Vineyard pest/disease diagnosis.
    """

    def __init__(self) -> None:
        """Initialize an unloaded plugin (runtime counters start at the mixin defaults)."""
        self._bundle: dict | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load YOLO, the 3-backbone Deep Ensemble and the RandomForest risk regressor."""
        self._bundle = model_loader.load_model_bundle()
        logger.info("ml1 plugin loaded: %s", MODEL_ID)

    def load_for_training(self, **train_kwargs) -> None:
        """Load nothing: train() fits fresh RandomForests and never touches the bundle.

        The bundle (YOLO + 3 CNN + the ~1 GiB RandomForest risk regressor) is what the serving
        process already holds; loading it again in the training child doubled the pod's memory
        (OOMKilled at 2Gi).
        """
        del train_kwargs

    def is_loaded(self) -> bool:
        """Return True once the full bundle is loaded."""
        return self._bundle is not None

    def _require_loaded(self) -> dict:
        """Return the loaded bundle, or raise ModelNotLoadedError."""
        if self._bundle is None:
            raise ModelNotLoadedError("El modelo no está cargado.")
        return self._bundle

    def _resolve_rf_riesgo(self, mlflow_run_id: str) -> tuple[dict, str | None]:
        """Return ({"rf_riesgo"}, temp_dir) — the base regressor from self._bundle, or the
        user-retrained one from MLflow. Only the RF varies; YOLO and the CNN ensemble always
        come from the fixed base bundle (see training.scope_note). Never assigns to
        self._bundle — a concurrent request must never see another user's retrained RF."""
        bundle = self._require_loaded()
        if not mlflow_run_id:
            return {"rf_riesgo": bundle["rf_riesgo"]}, None
        return download_user_model_from_mlflow(mlflow_run_id)

    # ── predict_inline ────────────────────────────────────────────────────────

    def predict_inline(
        self,
        *,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> PredictInlineResponse:
        """Diagnose one sample: image (optional) + 9 sensor readings."""
        _ = model_key, threshold
        bundle = self._require_loaded()
        rf_override, user_tmp = self._resolve_rf_riesgo(mlflow_run_id)
        with removing_dir(user_tmp):
            sensors_aligned = preprocessing.validate_and_align_sensors(
                features.get("sensors") or {}
            )
            image_base64 = features.get("image_base64")
            nombre_imagen = (
                _image_file_name(features.get("image_name")) or "IMAGEN_INLINE"
                if image_base64 else NO_IMAGE_NAME
            )

            if image_base64:
                img_bgr = preprocessing.decode_image_base64(image_base64)
                img_rgb = preprocessing.yolo_crop_alignment(
                    img_bgr, bundle["yolo_model"], bundle["yolo_device"],
                )
                result = inference.run_inference(bundle, img_rgb, sensors_aligned)
            else:
                result = inference.run_inference_tabular_only(
                    {**bundle, **rf_override}, sensors_aligned,
                )

            self._record()
            logger.info(
                "predict_inline done — metodo=%s count=%d mlflow=%s",
                result["metodo"], self._predict_count, bool(mlflow_run_id),
            )
            return PredictInlineResponse(
                model_id=MODEL_ID, **_output_row(0, nombre_imagen, result)
            )

    # ── predict_batch ─────────────────────────────────────────────────────────

    def predict_batch(
        self, *, data_path: str, mlflow_run_id: str = ""
    ) -> PredictBatchResponse:
        """Diagnose every row of a ZIP's CSV (Path_Imagen + 9 sensor columns).

        A row's image missing/unreadable/undetectable falls back to the tabular-only path for
        that row alone (matching src/main.py::predict's link_image_path contingency logic) —
        one bad photo must never abort the batch nor the other rows.
        """
        bundle = self._require_loaded()
        rf_override, user_tmp = self._resolve_rf_riesgo(mlflow_run_id)
        extract_dir = tempfile.mkdtemp(prefix="ml1_batch_")
        with removing_dir(user_tmp), removing_dir(extract_dir):
            df, images = _read_batch_zip(data_path, extract_dir)

            predictions = [
                _predict_batch_row(bundle, rf_override, int(idx), row, images)
                for idx, row in df.iterrows()
            ]

            n_predictions = sum(1 for p in predictions if p.error is None)
            self._record()
            logger.info(
                "predict_batch done — %d filas, %d predicciones, mlflow=%s",
                len(predictions), n_predictions, bool(mlflow_run_id),
            )
            return PredictBatchResponse(
                model_id=MODEL_ID, predictions=predictions,
                n_rows=len(predictions), n_predictions=n_predictions, output_path=None,
            )

    # ── train (solo los 2 RandomForest tabulares — ver manifest training.scope_note) ──────────

    def train(self, *, data_path: str, mlflow_run_id: str) -> TrainResponse:
        """Retrain the RandomForest classifier/regressor pair on a client-supplied sensor CSV.

        Both are fit (the classifier only to report the accuracy/F1 metrics of the manifest
        contract), but only the regressor is uploaded: it is the only RF predict ever uses.

        Fresh sklearn estimators are fit from scratch (never mutating the served ones); the
        result is uploaded ONLY to the given MLflow run. If the upload fails, the whole
        retraining result is lost by design (nothing else persists it) — so this raises
        ModelPersistenceError (-> 502) rather than returning 200 with a misleading warning.
        """
        tracker = require_train_tracker(mlflow_run_id)
        # No _require_loaded(): training uses none of the loaded models (see load_for_training).
        with local_file_path(data_path) as local_path:
            df = pd.read_csv(local_path)
        result = training.train_tabular_experts(df)

        def _write(model_dir: str) -> None:
            joblib.dump(result.rf_riesgo, os.path.join(model_dir, RF_RIESGO_MLFLOW_FILENAME))
            log_run_metadata(tracker, {
                "accuracy": result.accuracy, "f1_macro": result.f1_macro,
                "f1_weighted": result.f1_weighted, "mae_riesgo": result.mae_riesgo,
                "n_train": result.n_train, "n_test": result.n_test,
            })

        upload_model_to_mlflow(tracker, _write, prefix="ml1_mlflow_")

        logger.info(
            "ml1 train() done — accuracy=%.4f f1_macro=%.4f f1_weighted=%.4f mae_riesgo=%.4f "
            "n_train=%d n_test=%d",
            result.accuracy, result.f1_macro, result.f1_weighted, result.mae_riesgo,
            result.n_train, result.n_test,
        )
        return TrainResponse(
            detail=(
                "Expertos RandomForest (clasificación + riesgo) reentrenados desde cero con el "
                "procedimiento del equipo de IA"
            ),
            accuracy=round(result.accuracy, 4),
            f1_macro=round(result.f1_macro, 4),
            f1_weighted=round(result.f1_weighted, 4),
            mae_riesgo=round(result.mae_riesgo, 4),
            n_train=result.n_train,
            n_test=result.n_test,
            upload_warning=None,
        )

    # ── stats ─────────────────────────────────────────────────────────────────

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        """Return model metadata, the input/output contract and the real audited metrics."""
        metrics = dict(METRICS_REPORTED)
        if mlflow_run_id:
            metrics["mlflow"] = mlflow_run_summary(mlflow_run_id)

        inputs = [
            InputField(name="image_base64", type="str | null",
                       description=("Imagen de hoja/racimo en base64, opcional (sin ella: "
                                    "modo de contingencia tabular).")),
            InputField(name="sensors", type="dict[str, float]",
                       description=("9 sensores IIoT de los últimos 5 días "
                                    "(producción, exclude_gases=true).")),
        ]
        outputs = [
            OutputField(name="ID", type="int",
                        description="Fila del CSV de entrada (0 en inline)."),
            OutputField(name="Nombre_Imagen", type="str",
                        description="Nombre de la imagen, o SIN_IMAGEN si no hay foto."),
            OutputField(name="Metodo", type="str",
                        description="HIBRIDO_ENSAMBLE | RIESGO_TABULAR_EXPERT."),
            OutputField(name="Prediccion", type="str",
                        description="Una de 15 clases, o IMAGEN_NO_DISPONIBLE sin foto."),
            OutputField(name="Confianza", type="float",
                        description="Confianza de la clase ganadora en % [0,100]; 0 sin imagen."),
            OutputField(name="Riesgo", type="float",
                        description="Índice de riesgo epidemiológico [0,1]."),
            OutputField(name="annotated_image", type="str | null",
                        description=("Solo en batch: miniatura JPEG en base64 de la foto "
                                     "analizada (null si la fila no tenía foto), para la vista "
                                     "de resultados.")),
        ]
        return StatsResponse(
            model_name=MODEL_ID,
            version=VERSION,
            description=(
                "Diagnóstico fitopatológico multimodal de la vid (VID-Deep_Ensemble): detección "
                "YOLOv8 de hoja/racimo + Deep Ensemble (MobileNetV3/EfficientNetB0/DenseNet121) "
                "para 15 plagas/patologías, con estimación de riesgo epidemiológico 0-1 a partir "
                "de 9 sensores IIoT. Ver inbox/a01/manifest.yaml para el contrato completo y las "
                "discrepancias memoria-vs-código documentadas."
            ),
            task_type="classification_regression_multimodal",
            framework=FRAMEWORK,
            inputs=inputs,
            outputs=outputs,
            metrics=metrics,
            runtime_stats=self._runtime_stats(),
        )


class _BatchImages(NamedTuple):
    """Where predict_batch looks the photos of the CSV up (see resolve_image_path_for_batch)."""

    search_dirs: list[Path]
    name_index: dict[str, Path]


def _read_batch_zip(data_path: str, extract_dir: str) -> tuple[pd.DataFrame, _BatchImages]:
    """Extract the batch ZIP and return its first CSV plus where to look its images up.

    Path_Imagen is relative to the CSV (``images/foo.jpg`` next to it), which is NOT the ZIP root
    when the user zips the folder holding both — then every entry sits under a wrapper folder.
    So the CSV's own folder (and its images/) is searched first, then the ZIP root (and its
    images/), then any image of the ZIP with the same file name.
    """
    with local_file_path(data_path) as local_path:
        try:
            safe_extract_zip(local_path, extract_dir)
        except ValueError as exc:
            raise DataContractError(str(exc)) from exc

    root = Path(extract_dir)
    csv_candidates = sorted(root.rglob("*.csv"))
    if not csv_candidates:
        raise DataContractError("El ZIP no contiene ningún CSV de entrada.")
    df = pd.read_csv(csv_candidates[0])
    if "Path_Imagen" not in df.columns:
        raise DataContractError(
            "El CSV debe traer una columna 'Path_Imagen' (N/A si no hay foto)."
        )

    csv_dir = csv_candidates[0].parent
    search_dirs: list[Path] = []
    for directory in (csv_dir, csv_dir / "images", root, root / "images"):
        if directory.is_dir() and directory not in search_dirs:
            search_dirs.append(directory)
    name_index: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() != ".csv":
            name_index.setdefault(path.name, path)
    return df, _BatchImages(search_dirs, name_index)


def _predict_batch_row(
    bundle: dict, rf_override: dict, idx: int, row: pd.Series, images: _BatchImages
) -> BatchPrediction:
    """Diagnose one batch row; a contract/image error becomes that row's ``error``.

    A row whose photo was read also carries it as ``annotated_image`` (a small JPEG, see
    image_thumbnail.py) for the platform's results grid — the extracted ZIP is gone afterwards.
    """
    raw_name = row.get("Path_Imagen", "N/A")
    # predictor.py::predict_dataframe: the file name of Path_Imagen, or SIN_IMAGEN for N/A.
    nombre_imagen = (
        _image_file_name(raw_name) if pd.notna(raw_name) and str(raw_name) != "N/A" else ""
    ) or NO_IMAGE_NAME
    try:
        # Like predictor.py:317, only the sensor columns are read — any other column
        # (an ID, the label, a cached path...) is ignored, not a contract error.
        sensors = {
            col: row[col]
            for col in (*SENSOR_COLS, *IGNORED_GAS_COLS)
            if col in row.index
        }
        sensors_aligned = preprocessing.validate_and_align_sensors(sensors)
        image_path = preprocessing.resolve_image_path_for_batch(
            raw_name, images.search_dirs, images.name_index,
        )

        thumbnail = None
        if image_path is not None:
            img_bgr = _read_image_bgr(image_path)
            thumbnail = encode_thumbnail_bgr(img_bgr)
            img_rgb = preprocessing.yolo_crop_alignment(
                img_bgr, bundle["yolo_model"], bundle["yolo_device"],
            )
            result = inference.run_inference(bundle, img_rgb, sensors_aligned)
        else:
            if nombre_imagen != NO_IMAGE_NAME:
                logger.warning(
                    "ml1 predict_batch: fila %d — la imagen %r no está en el ZIP; se estima solo "
                    "el riesgo con los sensores", idx, str(raw_name),
                )
            result = inference.run_inference_tabular_only(
                {**bundle, **rf_override}, sensors_aligned,
            )
        return BatchPrediction(
            **_output_row(idx, nombre_imagen, result), annotated_image=thumbnail,
        )
    except (DataContractError, InvalidImageError) as exc:
        return BatchPrediction(
            ID=idx, Nombre_Imagen=nombre_imagen,
            Metodo="", Prediccion="", Confianza=0.0, Riesgo=0.0,
            error=str(exc),
        )


def _image_file_name(raw) -> str:
    """The file name part of an image path ("" for nothing): Path(...).name, like the original."""
    text = str(raw or "").strip().replace("\\", "/")
    return text.rsplit("/", 1)[-1]


def _output_row(idx: int, nombre_imagen: str, result: dict) -> dict:
    """inference.py's result as the original predict_dataframe columns. Confianza is the
    percentage the original prints ("64.87%") as a number; Riesgo is rounded to 4 like it."""
    return {
        "ID": idx,
        "Nombre_Imagen": nombre_imagen,
        "Metodo": result["metodo"],
        "Prediccion": result["enfermedad"],
        "Confianza": round(float(result["confianza"]) * 100, 2),
        "Riesgo": round(float(result["riesgo"]), 4),
    }


def _read_image_bgr(path: Path):
    """cv2.imread wrapper raising InvalidImageError instead of silently returning None."""
    import cv2  # pylint: disable=import-outside-toplevel

    img_bgr = cv2.imread(str(path))  # pylint: disable=no-member  # cv2 C-extension members
    if img_bgr is None:
        raise InvalidImageError(f"No se pudo leer la imagen en: {path}")
    return img_bgr
