"""Ml22DairyRawMilkPriceForecastPlugin — raw cow milk price in Spain at 4, 12 and 26 weeks.

Forecasts the published monthly price of raw cow milk in Spain (€/100 L, EU Milk Market
Observatory) with the AI team's milk_v15 model: 5 weekly base variables (milk, SMP and butter EU
quotes, corn and Brent futures) → 47 features → per horizon a GRU + temporal attention network
whose embedding feeds XGBoost, LightGBM and CatBoost, combined with inverse-MAE weights. Faithful
port of scripts/infer_v15_milk_price.py and scripts/train_v15_milk_price_regression_reduced.py;
see inbox/a22/manifest.yaml for the contract, the golden-dataset verification and the known
issues. The base model is versioned: every /train publishes the retrained horizons with the
source files they were trained on as the new base (inline predictions use those files).
"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import pandas as pd

from app.application.dto.stats_dto import InputField, OutputField, RuntimeStats, StatsResponse
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.mlflow_artifacts import mlflow_run_summary, removing_dir
from app.domain.services.plugin_runtime import PluginRuntimeMixin
from app.infrastructure.base_model_publisher import persist_retrained_bundle
from app.plugins.ml22_dairy_raw_milk_price_forecast import inference, model_loader, training
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    ARTIFACT_FOLDER_NAME,
    FRAMEWORK,
    HORIZONS,
    METRICS_REPORTED,
    MODEL_ID,
    SOURCE_FILENAMES,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LR,
    TRAIN_PATIENCE,
    TRAIN_SEED,
    TRAIN_SEQ_LEN,
    VERSION,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.mlflow_utils import (
    download_user_model_from_mlflow,
    upload_artifacts_to_mlflow,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.predict_dto import (
    PredictBatchResponse,
    PredictInlineResponse,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.sources import default_as_of, opened_sources
from app.plugins.ml22_dairy_raw_milk_price_forecast.train_dto import (
    HorizonTrainMetrics,
    TrainResponse,
)

logger = logging.getLogger(__name__)

_COMPONENTS = ("drnn", "xgb", "lgbm", "catboost")


def _as_timestamp(value) -> pd.Timestamp | None:
    return None if value in (None, "") else pd.Timestamp(value)


def _mlflow_params(result: training.TrainResult) -> dict:
    """Params logged to the MLflow run of a retraining."""
    return {
        "model": "milk_v15: DRNN(GRU+Attention) + XGB + LGBM + CatBoost (inv-MAE)",
        "eval_scheme": result.scheme,
        "outliers": "per_fold",
        "horizons": ",".join(HORIZONS),
        "seq_len": TRAIN_SEQ_LEN,
        "epochs": TRAIN_EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "patience": TRAIN_PATIENCE,
        "learning_rate": TRAIN_LR,
        "seed": TRAIN_SEED,
        "as_of": f"{result.as_of.date()}",
        "n_weeks": len(result.reduced),
        "n_features": len(result.feat_cols),
        "keras_backend": "tensorflow",
    }


def _horizon_metrics(result: training.TrainResult) -> dict[str, HorizonTrainMetrics]:
    """TrainResponse h4w/h12w/h26w fields."""
    return {
        f"h{fold.horizon}": HorizonTrainMetrics(
            val_internal_mae=fold.val_internal["ensemble"],
            val_internal_mae_persistence=fold.val_internal["naive"],
            component_mae={k: fold.val_internal[k] for k in _COMPONENTS
                           if k in fold.val_internal},
            ensemble_weights=fold.weights,
            drnn_epochs=fold.drnn_epochs,
            n_train_sub=fold.n_train_sub,
            n_val_internal=fold.n_val_internal,
            trained_until=fold.trained_until,
        )
        for fold in result.folds
    }


class Ml22DairyRawMilkPriceForecastPlugin(PluginRuntimeMixin, ModelPluginPort):
    """milk_v15 plugin: raw milk price forecast (Spain) at 4/12/26 weeks."""

    BASE_ARTIFACT_FOLDER = ARTIFACT_FOLDER_NAME   # every /train publishes the new base model

    def __init__(self) -> None:
        """Initialize an unloaded plugin (runtime counters and latency: mixin defaults)."""
        self._bundle: dict | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load the reducer, the three horizons and the bundled sources via ArtifactStore."""
        self._bundle = model_loader.load_model_bundle()
        logger.info("ml22 plugin loaded: %s (%s)", MODEL_ID, self._bundle["label"])

    def load_for_training(self, **train_kwargs) -> None:
        """Load nothing: train() builds every model from the given sources, never the served
        bundle (and /train of a base-promoting model runs in the serving process anyway)."""
        del train_kwargs

    def is_loaded(self) -> bool:
        """Return True once the bundle is loaded."""
        return self._bundle is not None

    def _resolve_bundle(self, mlflow_run_id: str) -> tuple[dict, str | None]:
        """Return (bundle, temp_dir) as locals — never stored on self (shared across requests).

        A run without a loadable model raises UserModelUnavailableError (→ 422): never fall
        back silently to the base model. The caller must remove temp_dir (``removing_dir``).
        """
        self._require_loaded()
        if mlflow_run_id:
            return download_user_model_from_mlflow(mlflow_run_id)
        return self._bundle, None

    def _record_prediction(self, started: float) -> None:
        self._record_latency((time.perf_counter() - started) * 1000.0)

    # ── predict ───────────────────────────────────────────────────────────────

    def predict_inline(
        self,
        *,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> PredictInlineResponse:
        """Forecast from the model's own sources; optional as_of cut-off and horizons filter."""
        _ = model_key, threshold
        started = time.perf_counter()
        bundle, user_tmp = self._resolve_bundle(mlflow_run_id)
        with removing_dir(user_tmp):
            rows, status, warnings = inference.run_inference(
                bundle, bundle["sources"], as_of=_as_timestamp(features.get("as_of")),
                horizons=features.get("horizons") or None,
            )
        self._record_prediction(started)
        logger.info("predict_inline done — %d predicciones, count=%d", len(rows),
                    self._predict_count)
        return PredictInlineResponse(model_id=MODEL_ID, predictions=rows,
                                     n_predictions=len(rows), source_status=status,
                                     warnings=warnings)

    def predict_batch(self, *, data_path: str, mlflow_run_id: str = "") -> PredictBatchResponse:
        """Forecast every horizon from the given source files, cut-off today (the original)."""
        started = time.perf_counter()
        bundle, user_tmp = self._resolve_bundle(mlflow_run_id)
        with removing_dir(user_tmp):
            with opened_sources(data_path) as srcs:
                rows, status, warnings = inference.run_inference(bundle, srcs)
        self._record_prediction(started)
        logger.info("predict_batch done — %d predicciones, count=%d", len(rows),
                    self._predict_count)
        return PredictBatchResponse(model_id=MODEL_ID, predictions=rows, n_predictions=len(rows),
                                    source_status=status, warnings=warnings, output_path=None)

    # ── train ─────────────────────────────────────────────────────────────────

    def train(self, *, data_path: str, mlflow_run_id: str = "", as_of=None) -> TrainResponse:
        """Retrain 4w/12w/26w from scratch with the production scheme (training.py).

        A new model is trained (self._bundle is never used nor mutated) and published as the new
        base model version together with the source files it was trained on. With mlflow_run_id
        the bundle is also saved to that run. Invalid sources or too little history raise
        ValueError (→ 400).
        """
        cutoff = _as_timestamp(as_of) or default_as_of()
        artifact_tmp = Path(tempfile.mkdtemp(prefix="ml22_train_"))
        with removing_dir(str(artifact_tmp)):
            with opened_sources(data_path) as srcs:
                result = training.train_milk_model(srcs, artifact_tmp, cutoff)
                training.write_bundle(artifact_tmp, result, srcs, data_path=data_path)
            metrics = result.metrics
            persisted = persist_retrained_bundle(
                artifact_tmp, artifact_folder=ARTIFACT_FOLDER_NAME, data_path=data_path,
                metrics=metrics, mlflow_run_id=mlflow_run_id,
                upload_to_mlflow=lambda: upload_artifacts_to_mlflow(
                    str(artifact_tmp), mlflow_run_id, metrics=metrics,
                    params=_mlflow_params(result)),
            )
        reduced = result.reduced
        return TrainResponse(
            detail=(
                "milk_v15 reentrenado desde cero (4w/12w/26w, esquema final del equipo de IA) con "
                f"{len(reduced)} semanas hasta {reduced['fecha'].iloc[-1].date()}. "
                f"Modelo base {persisted.base_version['version']}."
            ),
            **_horizon_metrics(result),
            n_weeks=len(reduced),
            first_week=f"{reduced['fecha'].iloc[0].date()}",
            last_week=f"{reduced['fecha'].iloc[-1].date()}",
            as_of=f"{cutoff.date()}",
            training_time_s=round(result.training_time_s, 1),
            mlflow_run_id=mlflow_run_id,
            upload_warning=persisted.upload_warning,
            base_version=persisted.base_version,
        )

    # ── stats ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _metrics_with_run(mlflow_run_id: str) -> dict:
        metrics = dict(METRICS_REPORTED)
        if mlflow_run_id:
            metrics["mlflow"] = mlflow_run_summary(mlflow_run_id)
        return metrics

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        """Model metadata, the input/output contract and the AI team's reported metrics.

        With mlflow_run_id, the params and metrics of that retraining run are added under
        metrics["mlflow"] (the reported metrics stay as delivered).
        """
        inputs = [
            InputField(name="as_of", type="date", format=["YYYY-MM-DD"], default=None,
                       description="(inline) Fecha de corte; por defecto, hoy."),
            InputField(name="horizons", type="list[str]", format=list(HORIZONS), default=None,
                       description="(inline) Horizontes a devolver; vacío = los tres."),
            InputField(name="data_path", type="str",
                       description="(batch y /train) ZIP o directorio con "
                                   f"{list(SOURCE_FILENAMES)} (+ milk_prices_status.json "
                                   "opcional)."),
        ]
        outputs = [
            OutputField(name="predictions", type="list[dict]",
                        description="Una fila por horizonte: fecha_referencia, horizonte, "
                                    "fecha_objetivo, mes_objetivo, precio_publicado_actual, "
                                    "prediccion (€/100 L), delta, validacion, "
                                    "entrenado_hasta…"),
            OutputField(name="source_status", type="list[dict]",
                        description="Último dato y desfase de cada fuente en la fecha de corte."),
            OutputField(name="warnings", type="list[str]",
                        description="Fuentes desactualizadas, dato provisional, desfase de la "
                                    "semana de referencia."),
        ]
        return StatsResponse(
            model_name=MODEL_ID,
            version=VERSION,
            description=(
                "Predicción del precio publicado de la leche cruda de vaca en España (€/100 L, "
                "EU Milk Market Observatory) a 4, 12 y 26 semanas. milk_v15: 5 variables "
                "semanales (leche, SMP y mantequilla UE, futuros de maíz y Brent) → 47 features "
                "→ GRU con atención temporal + XGBoost/LightGBM/CatBoost (ensemble inverso del "
                "MAE). Ver inbox/a22/manifest.yaml."
            ),
            task_type="regression_timeseries",
            framework=FRAMEWORK,
            inputs=inputs,
            outputs=outputs,
            metrics=self._metrics_with_run(mlflow_run_id),
            runtime_stats=RuntimeStats(total_predictions=self._predict_count,
                                       avg_latency_ms=self._avg_latency_ms()),
        )
