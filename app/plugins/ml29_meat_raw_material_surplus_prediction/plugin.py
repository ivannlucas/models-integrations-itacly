"""Ml29MeatRawMaterialSurplusPredictionPlugin — a29 (ENNAP v3.1, sector cárnico).

Estimates, before the transformation starts, the kg of raw material that each production order
will leave as non-reusable surplus (HistGradientBoostingRegressor on the fraction of assigned raw
material) and builds the daily review list of the original: the K orders of each day with most
estimated kg above the relevance threshold, each with a rule-based suggested action. It is not
an ENN/ANN cost optimizer (manifest known_issues KI-01) and its data are 100 % synthetic (KI-02).
"""
from __future__ import annotations

import logging
import os
from typing import Any

import joblib
import pandas as pd

from app.application.dto.stats_dto import InputField, OutputField, StatsResponse
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.mlflow_artifacts import (
    add_mlflow_run_to_stats,
    removing_dir,
    require_train_tracker,
    upload_model_to_mlflow,
)
from app.domain.services.plugin_runtime import PluginRuntimeMixin
from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml29_meat_raw_material_surplus_prediction import inference, training
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    DEFAULT_REVIEW,
    FRAMEWORK,
    MODEL_FILENAME,
    MODEL_ID,
    REPORTED_METRICS,
    TASK_TYPE,
    TRAIN_HGB_PARAMS,
    TRAIN_TRAIN_FRACTION,
    TRAIN_VALIDATION_FRACTION,
    VERSION,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.mlflow_utils import (
    download_user_model_from_mlflow,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.model_loader import load_artifacts
from app.plugins.ml29_meat_raw_material_surplus_prediction.predict_dto import (
    PredictBatchResponse,
    PredictInlineResponse,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.train_dto import TrainResponse

logger = logging.getLogger(__name__)

_INPUTS = [
    ("id_orden", "str", "(Opcional) Identificador de la orden; enlaza entrada y salida"),
    ("fecha_produccion", "date", "Fecha programada de la orden (YYYY-MM-DD)"),
    ("familia_producto", "str", "Familia de producto"),
    ("tipo_materia_prima", "str", "Materia prima principal"),
    ("linea_produccion", "str", "Línea de producción programada"),
    ("turno", "str", "Turno operativo (manana, tarde, noche)"),
    ("proveedor_mp", "str", "Proveedor de la materia prima"),
    ("cantidad_mp_asignada_kg", "float", "Materia prima liberada para la orden (kg, > 0)"),
    ("consumo_teorico_receta_kg", "float", "Consumo previsto según la receta (kg)"),
    ("tamano_lote_planificado_kg", "float", "Cantidad de producto planificada (kg)"),
    ("vida_util_restante_dias", "int", "Días restantes hasta la caducidad de la materia prima"),
    ("rendimiento_historico_pct", "float", "Rendimiento esperado (%)"),
    ("indice_calidad_mp", "float", "Índice de calidad de la materia prima"),
    ("porcentaje_grasa_mp", "float", "Contenido graso de la materia prima (%)"),
    ("indice_cadena_frio", "float", "Índice de estado de la cadena de frío"),
    ("demanda_compatible_72h_kg", "float",
     "Demanda compatible planificada para las 72 h siguientes (kg)"),
]
_OUTPUTS = [
    ("excedente_estimado_kg", "float", "Excedente de materia prima estimado tras la "
                                       "transformación (kg)"),
    ("excedente_estimado_pct_mp_asignada", "float", "Excedente estimado en % de la MP asignada"),
    ("umbral_relevancia_kg", "float", "Umbral de relevancia: max(20 kg; 2,5 % de la MP asignada)"),
    ("supera_umbral_relevancia", "int", "1 si el excedente estimado alcanza el umbral "
                                        "(informativo, no implica revisar)"),
    ("rango_dia", "int", "Posición de la orden dentro de su día por kg estimados (1 = mayor)"),
    ("revisar", "int", "1 si la orden está entre las K primeras de su día y supera el umbral"),
    ("kg_sobre_necesidad_estimada", "float", "MP asignada por encima de lote / rendimiento "
                                             "histórico (kg)"),
    ("accion_sugerida", "str", "Regla determinista sobre el balance previsto; no es una "
                               "recomendación óptima"),
]


def _show_run_metrics(metrics: dict) -> None:
    """With a retraining run in ``metrics["mlflow"]``, show its test/val metrics.

    The test/val numbers of the served model do not describe the run's model; /train logs the
    same keys (test_*, val_*) on the user's split, so they replace the served ones (the nested
    "mlflow" dict is not rendered by the platform).
    """
    run_metrics = metrics.get("mlflow", {}).get("metrics", {})
    if not isinstance(run_metrics.get("test_mae_kg"), (int, float)):
        return
    for key in [k for k in metrics if k.startswith(("test_", "val_"))]:
        del metrics[key]
    for key, value in run_metrics.items():
        if key.startswith(("test_", "val_", "n_")) and isinstance(value, (int, float)):
            metrics[key] = value
    metrics.pop("split", None)


class Ml29MeatRawMaterialSurplusPredictionPlugin(PluginRuntimeMixin, ModelPluginPort):
    """HistGradientBoosting surplus regressor + daily review list (a29)."""

    def __init__(self) -> None:
        self._bundle: dict | None = None

    def load(self) -> None:
        self._bundle = load_artifacts()
        logger.info("Ml29MeatRawMaterialSurplusPredictionPlugin loaded: %s", MODEL_ID)

    def load_for_training(self, **train_kwargs) -> None:
        """/train refits from scratch (as the original) and never reads the served bundle."""
        del train_kwargs

    def is_loaded(self) -> bool:
        return self._bundle is not None

    def _resolve_bundle(self, mlflow_run_id: str) -> tuple[dict, str | None]:
        """Return (bundle, temp_dir) for this request; the user's bundle is never kept in self."""
        if not mlflow_run_id:
            self._require_loaded()
            return self._bundle, None
        return download_user_model_from_mlflow(mlflow_run_id)

    # ── predict ───────────────────────────────────────────────────────────────

    def predict_inline(
        self,
        *,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> PredictInlineResponse:
        """Estimate the surplus of one order (a one-order day for the review list, KI-05)."""
        del model_key, threshold  # no alternative models or decision threshold in this plugin
        if mlflow_run_id:
            logger.info("predict_inline — using user model from MLflow run_id=%s", mlflow_run_id)
        bundle, user_temp_dir = self._resolve_bundle(mlflow_run_id)
        with removing_dir(user_temp_dir):
            record = inference.predict_one(bundle, features)
            self._record()
            return PredictInlineResponse(model_id=MODEL_ID, **record)

    def predict_batch(self, *, data_path: str, mlflow_run_id: str = "") -> PredictBatchResponse:
        """Estimate every order of a CSV and build the daily review list over each day."""
        if mlflow_run_id:
            logger.info("predict_batch — using user model from MLflow run_id=%s", mlflow_run_id)
        bundle, user_temp_dir = self._resolve_bundle(mlflow_run_id)
        with removing_dir(user_temp_dir):
            with local_file_path(data_path) as local_path:
                data = pd.read_csv(local_path)
            predictions, errors = inference.predict_batch_frame(bundle, data)
            self._record()
            capacity = int({**DEFAULT_REVIEW, **(bundle.get("review") or {})}["daily_capacity"])
            logger.info(
                "predict_batch done — %d orders, %d errors, mlflow=%s",
                len(predictions), len(errors), bool(mlflow_run_id),
            )
            return PredictBatchResponse(
                model_id=MODEL_ID,
                predictions=predictions,
                output_path=None,
                errors=errors,
                n_ordenes=len(predictions),
                n_revisar=sum(int(p.get("revisar") or 0) for p in predictions),
                daily_capacity=capacity,
            )

    # ── train ─────────────────────────────────────────────────────────────────

    def train(self, *, data_path: str, mlflow_run_id: str) -> TrainResponse:
        """Refit the selected Gradient Boosting as trainer.train_and_evaluate (KI-11).

        The retrained bundle lives only in its own MLflow run (predict with that
        mlflow_run_id); the served base model and its local artifacts are never replaced.
        """
        tracker = require_train_tracker(mlflow_run_id)
        processed = training.prepare_training_frame(training.read_training_csv(data_path))
        result = training.fit_and_evaluate(processed)

        tracker.log_params({
            **{f"hgb_{key}": value for key, value in TRAIN_HGB_PARAMS.items()},
            "model": "HistGradientBoostingRegressor",
            "split": f"temporal {TRAIN_TRAIN_FRACTION:g}/{TRAIN_VALIDATION_FRACTION:g}/rest",
            **result.cutoffs,
        })
        tracker.log_metrics({
            **result.metrics,
            **result.counts,
            "training_time_s": result.training_time_s,
        })

        def _write(model_dir: str) -> None:
            joblib.dump(result.bundle, os.path.join(model_dir, MODEL_FILENAME))

        upload_model_to_mlflow(tracker, _write, prefix="ml29_mlflow_")
        metrics = result.metrics
        return TrainResponse(
            detail="Reentrenamiento completado (Gradient Boosting, refit train+validation)",
            test_mae_kg=round(metrics["test_mae_kg"], 4),
            test_rmse_kg=round(metrics["test_rmse_kg"], 4),
            test_r2_kg=round(metrics["test_r2_kg"], 4),
            test_wape=round(metrics["test_wape"], 4),
            test_bias_kg=round(metrics["test_bias_kg"], 4),
            test_mae_pp=round(metrics["test_mae_pp"], 4),
            test_capture_model=round(metrics["test_capture_model"], 4),
            test_capture_balance_rule=round(metrics["test_capture_balance_rule"], 4),
            test_capture_oracle=round(metrics["test_capture_oracle"], 4),
            val_mae_pp=round(metrics["val_mae_pp"], 4),
            **result.counts,
            split_cutoffs=result.cutoffs,
            notes=result.notes,
            training_time_s=round(result.training_time_s, 2),
            mlflow_run_id=mlflow_run_id,
            upload_warning=None,
        )

    # ── stats ─────────────────────────────────────────────────────────────────

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        metrics: dict[str, Any] = dict(REPORTED_METRICS)
        base = StatsResponse(
            model_name=MODEL_ID,
            version=VERSION,
            description=(
                "Estimación, antes de iniciar la transformación, de los kg de materia prima que "
                "quedarán como excedente no reutilizable en cada orden de producción cárnica "
                "(HistGradientBoostingRegressor sobre la fracción de MP asignada) y lista diaria "
                "de revisión: cada día se marcan las K órdenes (K=2) con más excedente estimado "
                "que superan el umbral de relevancia, con una acción sugerida por reglas. Apoyo a "
                "la revisión humana; no optimiza costes ni ejecuta decisiones. Entrenado y "
                "evaluado solo con datos sintéticos: requiere validación con datos reales."
            ),
            task_type=TASK_TYPE,
            framework=FRAMEWORK,
            inputs=[InputField(name=n, type=t, description=d) for n, t, d in _INPUTS],
            outputs=[OutputField(name=n, type=t, description=d) for n, t, d in _OUTPUTS],
            metrics=metrics,
            runtime_stats=self._runtime_stats(),
        )
        stats = add_mlflow_run_to_stats(base, mlflow_run_id)
        _show_run_metrics(stats.metrics)
        return stats
