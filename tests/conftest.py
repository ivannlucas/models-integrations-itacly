# pylint: disable=too-many-lines  # one fake response per model (48 models) lives here
"""Shared fixtures for endpoint unit tests.

Strategy
--------
We don't want to load real ML artifacts during unit tests, so every test uses
a fake ``ModelPluginPort`` implementation that returns canonical dicts
matching each model's Pydantic response schema.

Fake plugins are injected into ``app.state.containers`` directly, and routers
are mounted using the real ``make_model_router`` factory and a local
``TEST_REGISTRY`` (avoids importing heavy plugin modules like cv2/torch).
This exercises the full HTTP surface (routing, schema validation, exception
mapping) without touching disk or any ML framework.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import State
from pydantic import BaseModel

from app.application.dto.stats_dto import InputField, OutputField, RuntimeStats, StatsResponse
from app.application.dto.train_dto import TrainResponse as BaseTrainResponse
from app.application.use_cases.get_stats_use_case import GetStatsUseCase
from app.application.use_cases.predict_model_use_case import PredictModelUseCase
from app.application.use_cases.train_job_use_cases import SubmitTrainJobUseCase
from app.application.use_cases.train_model_use_case import TrainModelUseCase
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.exceptions import (
    InfeasibleOptimizationError,
    InsufficientCycleHistoryError,
    InsufficientDataError,
    InsufficientFramesError,
    InsufficientRowsError,
    InsufficientSequenceHistoryError,
    InsufficientSensorWindowError,
    InsufficientTelemetryHistoryError,
    InsufficientWindowHistoryError,
    InvalidAudioError,
    InvalidImageError,
    InvalidVideoError,
    MissingRequiredFeatureError,
    NoValidSimulationPointError,
    PuConstraintViolationError,
    ThermalSafetyViolationError,
    TrainingNotSupportedError,
    DataContractError,
    UnknownDiagnosisSystemError,
    UnsupportedMachineConfigurationError,
)
from app.domain.services.model_runtime_service import ModelRuntimeService
from app.infrastructure import artifact_store, base_model_publisher
from app.infrastructure.http.router_factory import make_model_router
from app.plugins.ml25_wine_sulphites.predict_dto import (
    PredictBatchResponse as Ml25WineBatchResp,
    PredictInlineResponse as Ml25WineInlineResp,
    PredictRequest as Ml25Wine_Request,
    PredictResponse as Ml25Wine_Response,
)
from app.plugins.ml25_wine_sulphites.train_dto import (
    TrainRequest as Ml25Wine_TrainReq,
    TrainResponse as Ml25Wine_TrainResp,
)
from app.plugins.ml10_dairy_disease_vector_detection.predict_dto import (
    PredictBatchResponse as Ml10DairyBatchResp,
    PredictInlineResponse as Ml10DairyInlineResp,
    PredictRequest as Ml10Dairy_Request,
    PredictResponse as Ml10Dairy_Response,
)
from app.plugins.ml8_cereals_img_anomaly_detector.predict_dto import (
    PredictBatchResponse as Ml8CerealsBatchResp,
    PredictInlineResponse as Ml8CerealsInlineResp,
    PredictRequest as Ml8Cereals_Request,
    PredictResponse as Ml8Cereals_Response,
)
from app.plugins.ml8_cereals_img_anomaly_detector.train_dto import (
    TrainRequest as Ml8Cereals_TrainReq,
    TrainResponse as Ml8CerealsTrainResp,
)
from app.plugins.ml1_wine_pest_disease_detection.predict_dto import (
    BatchPrediction as Ml1BatchPred,
    PredictBatchResponse as Ml1BatchResp,
    PredictInlineResponse as Ml1InlineResp,
    PredictRequest as Ml1_Request,
    PredictResponse as Ml1_Response,
)
from app.plugins.ml1_wine_pest_disease_detection.train_dto import (
    TrainRequest as Ml1_TrainReq,
    TrainResponse as Ml1TrainResp,
)
from app.plugins.ml2_fungal_cnn_disease_detection.predict_dto import (
    PredictBatchResponse as Ml2FungalBatchResp,
    PredictInlineResponse as Ml2FungalInlineResp,
    PredictRequest as Ml2Fungal_Request,
    PredictResponse as Ml2Fungal_Response,
)
from app.plugins.ml2_fungal_cnn_disease_detection.train_dto import (
    TrainRequest as Ml2Fungal_TrainReq,
    TrainResponse as Ml2FungalTrainResp,
)
from app.plugins.ml5_meat_cow_behaviour.predict_dto import (
    PredictBatchResponse as Ml5CowBatchResp,
    PredictInlineResponse as Ml5CowInlineResp,
    PredictRequest as Ml5Cow_Request,
    PredictResponse as Ml5Cow_Response,
)
from app.plugins.ml5_meat_cow_behaviour.train_dto import TrainRequest as Ml5Cow_TrainReq
from app.plugins.ml7_cereals_grain_pest_detection.predict_dto import (
    PredictBatchResponse as Ml7GrainBatchResp,
    PredictInlineResponse as Ml7GrainInlineResp,
    PredictRequest as Ml7Grain_Request,
    PredictResponse as Ml7Grain_Response,
)
from app.plugins.ml7_cereals_grain_pest_detection.train_dto import (
    TrainRequest as Ml7Grain_TrainReq,
    TrainResponse as Ml7GrainTrainResp,
)
from app.plugins.ml30_meat_traceability_detection.predict_dto import (
    PredictBatchResponse as Ml30TraceBatchResp,
    PredictInlineResponse as Ml30TraceInlineResp,
    PredictRequest as Ml30Trace_Request,
    PredictResponse as Ml30Trace_Response,
)
from app.plugins.ml30_meat_traceability_detection.train_dto import (
    TrainRequest as Ml30Trace_TrainReq,
    TrainResponse as Ml30TraceTrainResp,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.predict_dto import (
    PredictBatchResponse as Ml41BatchResp,
    PredictInlineResponse as Ml41InlineResp,
    PredictRequest as Ml41_Request,
    PredictResponse as Ml41_Response,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.train_dto import (
    TrainRequest as Ml41_TrainReq,
    TrainResponse as Ml41TrainResp,
)
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.exceptions import InvalidWineryInputError
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.predict_dto import (
    XaiLotPrediction as Ml26LotPrediction,
    PredictBatchResponse as Ml26BatchResp,
    PredictInlineResponse as Ml26InlineResp,
    PredictRequest as Ml26_Request,
    PredictResponse as Ml26_Response,
)
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.train_dto import (
    TrainRequest as Ml26_TrainReq,
    TrainResponse as Ml26TrainResp,
)
from app.plugins.ml38_wine_machinery_fault_detection.exceptions import (
    FeatureContractError as Ml38FeatureContractError,
    UnsupportedOperatingConfigurationError as Ml38UnsupportedConfigError,
)
from app.plugins.ml38_wine_machinery_fault_detection.predict_dto import (
    PredictBatchResponse as Ml38BatchResp,
    PredictInlineResponse as Ml38InlineResp,
    PredictRequest as Ml38_Request,
    PredictResponse as Ml38_Response,
)
from app.plugins.ml38_wine_machinery_fault_detection.train_dto import (
    SeverityCvMetrics as Ml38SeverityCv,
    TrainRequest as Ml38_TrainReq,
    TrainResponse as Ml38TrainResp,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.exceptions import (
    NonPositiveAssignedRawMaterialError as Ml29NonPositiveMpError,
    SurplusInputContractError as Ml29InputContractError,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.predict_dto import (
    PredictBatchResponse as Ml29BatchResp,
    PredictInlineResponse as Ml29InlineResp,
    PredictRequest as Ml29_Request,
    PredictResponse as Ml29_Response,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.train_dto import (
    TrainRequest as Ml29_TrainReq,
    TrainResponse as Ml29TrainResp,
)
from app.plugins.ml31_cereals_residue_optimizer.predict_dto import (
    PredictBatchResponse as Ml31ResidueBatchResp,
    PredictOptimizeResponse as Ml31ResidueOptimizeResp,
    PredictRequest as Ml31Residue_Request,
    PredictResponse as Ml31Residue_Response,
)
from app.plugins.ml33_cereals_reuse_strategy_optimizer.predict_dto import (
    PredictBatchResponse as Ml33ReuseBatchResp,
    PredictInlineResponse as Ml33ReuseInlineResp,
    PredictRequest as Ml33Reuse_Request,
    PredictResponse as Ml33Reuse_Response,
)
from app.plugins.ml4_lactic_cnn_thermal_early_disease_detection.predict_dto import (
    PredictBatchResponse as Ml4ThermalBatchResp,
    PredictInlineResponse as Ml4ThermalInlineResp,
    PredictRequest as Ml4Thermal_Request,
    PredictResponse as Ml4Thermal_Response,
)
from app.plugins.ml4_lactic_cnn_thermal_early_disease_detection.train_dto import (
    TrainRequest as Ml4Thermal_TrainReq,
    TrainResponse as Ml4ThermalTrainResp,
)
from app.plugins.ml6_meat_poultry_disease_classification.exceptions import UnknownImageModalityError
from app.plugins.ml6_meat_poultry_disease_classification.predict_dto import (
    PredictBatchResponse as Ml6PoultryBatchResp,
    PredictInlineResponse as Ml6PoultryInlineResp,
    PredictRequest as Ml6Poultry_Request,
    PredictResponse as Ml6Poultry_Response,
)
from app.plugins.ml6_meat_poultry_disease_classification.train_dto import (
    TrainRequest as Ml6Poultry_TrainReq,
    TrainResponse as Ml6PoultryTrainResp,
)
from app.plugins.ml23_lactic_market_price_forecast.predict_dto import (
    PredictBatchResponse as Ml23BatchResp,
    PredictInlineResponse as Ml23InlineResp,
    PredictRequest as Ml23_Request,
    PredictResponse as Ml23_Response,
)
from app.plugins.ml23_lactic_market_price_forecast.train_dto import (
    TrainRequest as Ml23_TrainReq,
    TrainResponse as Ml23TrainResp,
)
from app.plugins.ml17_meat_market_price_analysis.predict_dto import (
    PredictBatchResponse as Ml17BatchResp,
    PredictInlineResponse as Ml17InlineResp,
    PredictRequest as Ml17_Request,
    PredictResponse as Ml17_Response,
)
from app.plugins.ml17_meat_market_price_analysis.train_dto import (
    TrainRequest as Ml17_TrainReq,
    TrainResponse as Ml17TrainResp,
)
from app.plugins.ml35_dairy_ann_cleaning_cost.predict_dto import (
    PredictBatchResponse as Ml35DairyBatchResp,
    PredictInlineResponse as Ml35DairyInlineResp,
    PredictRequest as Ml35Dairy_Request,
    PredictResponse as Ml35Dairy_Response,
)
from app.plugins.ml35_dairy_ann_cleaning_cost.train_dto import (
    TrainRequest as Ml35Dairy_TrainReq,
    TrainResponse as Ml35DairyTrainResp,
)
from app.plugins.ml34_dairy_pasteurization_energy_ga.predict_dto import (
    PredictBatchResponse as Ml34DairyBatchResp,
    PredictInlineResponse as Ml34DairyInlineResp,
    PredictOptimizeResponse as Ml34DairyOptimizeResp,
    PredictRequest as Ml34Dairy_Request,
    PredictResponse as Ml34Dairy_Response,
)
from app.plugins.ml34_dairy_pasteurization_energy_ga.train_dto import (
    TrainRequest as Ml34Dairy_TrainReq,
    TrainResponse as Ml34DairyTrainResp,
)
from app.plugins.ml37_wine_press_predictive_maintenance.predict_dto import (
    PredictBatchResponse as Ml37WineBatchResp,
    PredictInlineResponse as Ml37WineInlineResp,
    PredictRequest as Ml37Wine_Request,
    PredictResponse as Ml37Wine_Response,
)
from app.plugins.ml37_wine_press_predictive_maintenance.train_dto import (
    TrainRequest as Ml37Wine_TrainReq,
    TrainResponse as Ml37WineTrainResp,
)
from app.plugins.ml36_dairy_dnl_co2_emissions_optimizer.predict_dto import (
    PredictBatchResponse as Ml36DairyBatchResp,
    PredictInlineResponse as Ml36DairyInlineResp,
    PredictOptimizeResponse as Ml36DairyOptimizeResp,
    PredictRequest as Ml36Dairy_Request,
    PredictResponse as Ml36Dairy_Response,
)
from app.plugins.ml36_dairy_dnl_co2_emissions_optimizer.train_dto import (
    TrainRequest as Ml36Dairy_TrainReq,
    TrainResponse as Ml36DairyTrainResp,
)
from app.plugins.ml46_dairy_fouling_clog_detection.predict_dto import (
    PredictBatchResponse as Ml46DairyBatchResp,
    PredictInlineResponse as Ml46DairyInlineResp,
    PredictRequest as Ml46Dairy_Request,
    PredictResponse as Ml46Dairy_Response,
)
from app.plugins.ml46_dairy_fouling_clog_detection.train_dto import (
    TrainRequest as Ml46Dairy_TrainReq,
    TrainResponse as Ml46DairyTrainResp,
)
from app.plugins.ml18_meat_spatial_price_forecast.predict_dto import (
    PredictBatchResponse as Ml18BatchResp,
    PredictInlineResponse as Ml18InlineResp,
    PredictRequest as Ml18_Request,
    PredictResponse as Ml18_Response,
)
from app.plugins.ml18_meat_spatial_price_forecast.train_dto import (
    TrainRequest as Ml18_TrainReq,
    TrainResponse as Ml18TrainResp,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import (
    InsufficientHistoryError as Ml22InsufficientHistoryError,
    SourceDataError as Ml22SourceDataError,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.predict_dto import (
    PredictBatchResponse as Ml22BatchResp,
    PredictInlineResponse as Ml22InlineResp,
    PredictRequest as Ml22_Request,
    PredictResponse as Ml22_Response,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.train_dto import (
    TrainRequest as Ml22_TrainReq,
    TrainResponse as Ml22TrainResp,
)
from app.plugins.ml24_dairy_spatial_price_forecast.exceptions import (
    InsufficientPriceHistoryError,
    SeriesContractError,
    UnknownCcaaError,
)
from app.plugins.ml24_dairy_spatial_price_forecast.predict_dto import (
    PredictBatchResponse as Ml24BatchResp,
    PredictInlineResponse as Ml24InlineResp,
    PredictRequest as Ml24_Request,
    PredictResponse as Ml24_Response,
)
from app.plugins.ml24_dairy_spatial_price_forecast.train_dto import (
    TrainRequest as Ml24_TrainReq,
    TrainResponse as Ml24TrainResp,
)
from app.plugins.ml19_cereals_cost_forecast.predict_dto import (
    BatchPrediction as Ml19BatchPred,
    HorizonResult as Ml19Horizon,
    PredictBatchResponse as Ml19BatchResp,
    PredictInlineResponse as Ml19InlineResp,
    PredictRequest as Ml19_Request,
    PredictResponse as Ml19_Response,
    RegResult as Ml19Reg,
    ClfResult as Ml19Clf,
)
from app.plugins.ml19_cereals_cost_forecast.train_dto import (
    TrainRequest as Ml19_TrainReq,
    TrainResponse as Ml19TrainResp,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.train_dto import (
    TrainRequest as Ml47Dairy_TrainReq,
    TrainResponse as Ml47DairyTrainResp,
)
from app.plugins.ml10_dairy_disease_vector_detection.train_dto import (
    TrainRequest as Ml10Dairy_TrainReq,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.predict_dto import (
    PredictBatchResponse as Ml47DairyBatchResp,
    PredictInlineResponse as Ml47DairyInlineResp,
    PredictRequest as Ml47Dairy_Request,
    PredictResponse as Ml47Dairy_Response,
)
from app.plugins.ml48_dairy_dnsl_critical_point_detection.predict_dto import (
    PredictBatchResponse as Ml48DairyBatchResp,
    PredictInlineResponse as Ml48DairyInlineResp,
    PredictRequest as Ml48Dairy_Request,
    PredictResponse as Ml48Dairy_Response,
)
from app.plugins.ml48_dairy_dnsl_critical_point_detection.train_dto import (
    TrainRequest as Ml48Dairy_TrainReq,
    TrainResponse as Ml48DairyTrainResp,
)
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.predict_dto import (
    PredictBatchResponse as Ml40MeatBatchResp,
    PredictInlineResponse as Ml40MeatInlineResp,
    PredictRequest as Ml40Meat_Request,
    PredictResponse as Ml40Meat_Response,
)
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.train_dto import (
    TrainRequest as Ml40Meat_TrainReq,
    TrainResponse as Ml40MeatTrainResp,
)
from app.plugins.ml45_cereals_dnsl_critical_point_detection.predict_dto import (
    PredictBatchResponse as Ml45BatchResp,
    PredictInlineResponse as Ml45InlineResp,
    PredictRequest as Ml45_Request,
    PredictResponse as Ml45_Response,
)
from app.plugins.ml45_cereals_dnsl_critical_point_detection.train_dto import (
    TrainRequest as Ml45_TrainReq,
    TrainResponse as Ml45TrainResp,
)
from app.plugins.ml28_meat_neuroevolutionary_raw_materials_prediction.predict_dto import (
    PredictBatchResponse as Ml28MeatBatchResp,
    PredictInlineResponse as Ml28MeatInlineResp,
    PredictRequest as Ml28Meat_Request,
    PredictResponse as Ml28Meat_Response,
)
from app.plugins.ml3_wine_disease_pest_forecast.predict_dto import (
    PredictBatchResponse as Ml3WineBatchResp,
    PredictInlineResponse as Ml3WineInlineResp,
    PredictRequest as Ml3Wine_Request,
    PredictResponse as Ml3Wine_Response,
)
from app.plugins.ml3_wine_disease_pest_forecast.train_dto import (
    TrainRequest as Ml3Wine_TrainReq,
    TrainResponse as Ml3WineTrainResp,
)
from app.plugins.ml43_cereals_dnsl_anomaly_fault_detection.predict_dto import (
    PredictBatchResponse as Ml43CerealsBatchResp,
    PredictRequest as Ml43Cereals_Request,
    PredictResponse as Ml43Cereals_Response,
)
from app.plugins.ml43_cereals_dnsl_anomaly_fault_detection.train_dto import (
    TrainRequest as Ml43Cereals_TrainReq,
    TrainResponse as Ml43CerealsTrainResp,
)
from app.plugins.ml9_cereals_infestation_sequence_classifier.predict_dto import (
    PredictBatchResponse as Ml9CerealsBatchResp,
    PredictInlineResponse as Ml9CerealsInlineResp,
    PredictRequest as Ml9Cereals_Request,
    PredictResponse as Ml9Cereals_Response,
)
from app.plugins.ml9_cereals_infestation_sequence_classifier.train_dto import (
    TrainRequest as Ml9Cereals_TrainReq,
    TrainResponse as Ml9CerealsTrainResp,
)
from app.plugins.ml21_cereals_price_spatial.predict_dto import (
    PredictBatchResponse as Ml21CerealsBatchResp,
    PredictInlineResponse as Ml21CerealsInlineResp,
    PredictRequest as Ml21Cereals_Request,
    PredictResponse as Ml21Cereals_Response,
)
from app.plugins.ml21_cereals_price_spatial.train_dto import (
    TrainRequest as Ml21Cereals_TrainReq,
    TrainResponse as Ml21CerealsTrainResp,
)
from app.plugins.ml16_meat_raw_material_price_alert.predict_dto import (
    PredictBatchResponse as Ml16BatchResp,
    PredictInlineResponse as Ml16InlineResp,
    PredictRequest as Ml16_Request,
    PredictResponse as Ml16_Response,
)
from app.plugins.ml16_meat_raw_material_price_alert.train_dto import (
    TrainRequest as Ml16_TrainReq,
    TrainResponse as Ml16TrainResp,
)
from app.plugins.ml14_wine_phyto_price_forecast.predict_dto import (
    PredictBatchResponse as Ml14BatchResp,
    PredictInlineResponse as Ml14InlineResp,
    PredictRequest as Ml14_Request,
    PredictResponse as Ml14_Response,
)
from app.plugins.ml14_wine_phyto_price_forecast.train_dto import (
    TrainRequest as Ml14_TrainReq,
    TrainResponse as Ml14TrainResp,
)
from app.plugins.ml15_wine_ipi_price_forecast.predict_dto import (
    PredictBatchResponse as Ml15BatchResp,
    PredictInlineResponse as Ml15InlineResp,
    PredictRequest as Ml15_Request,
    PredictResponse as Ml15_Response,
)
from app.plugins.ml15_wine_ipi_price_forecast.train_dto import (
    TrainRequest as Ml15_TrainReq,
    TrainResponse as Ml15TrainResp,
)
from app.plugins.ml13_wine_price_fluctuation_prediction.predict_dto import (
    PredictBatchResponse as Ml13BatchResp,
    PredictInlineResponse as Ml13InlineResp,
    PredictRequest as Ml13_Request,
    PredictResponse as Ml13_Response,
)
from app.plugins.ml13_wine_price_fluctuation_prediction.train_dto import (
    TrainRequest as Ml13_TrainReq,
    TrainResponse as Ml13TrainResp,
)
from tests.unit.train_job_fakes import InMemoryJobStore, RecordingExecutor

# ── ModelEntry dataclass (local copy — avoids importing app.registry which loads real plugins) ───


@dataclass
class ModelEntry:  # pylint: disable=too-many-instance-attributes  # mirrors app.registry
    """Defines the metadata and types for a model plugin."""
    model_id: str
    prefix: str
    version: str
    plugin_class: type
    predict_request_type: Any
    predict_response_type: Any
    train_request_type: Any | None = None
    train_response_type: Any | None = None
    extra_predict_exceptions: tuple[type[Exception], ...] = field(default_factory=tuple)


# ── Fake plugin ────────────────────────────────────────────────────────────

class FakePlugin(ModelPluginPort):  # pylint: disable=too-many-instance-attributes
    """Deterministic fake plugin.

    ``inline_factory`` and ``batch_factory`` receive the plugin instance plus
    the call kwargs and must return the model's typed ``PredictInlineResponse``
    / ``PredictBatchResponse`` (mirroring how real plugins build their DTOs).

    ``raise_on_inline`` / ``raise_on_batch`` can be set to force an error
    path for a single call (used by exception-mapping tests).
    """

    def __init__(
        self,
        *,
        model_id: str,
        inline_factory: Callable[..., BaseModel],
        batch_factory: Callable[..., BaseModel],
        train_factory: Callable[..., BaseModel] | None = None,
    ) -> None:
        """Initialize the fake plugin with the given model ID and factories."""
        self._model_id = model_id
        self._inline_factory = inline_factory
        self._batch_factory = batch_factory
        self._train_factory = train_factory
        self._loaded = False
        self._predict_count = 0
        self._last_predict_at: str | None = None
        self.raise_on_inline: Exception | None = None
        self.raise_on_batch: Exception | None = None

    def load(self) -> None:
        """Simulate loading model artifacts from disk."""
        self._loaded = True

    def is_loaded(self) -> bool:
        """Return True if the model is ready for inference."""
        return self._loaded

    def predict_inline(
        self,
        *,
        data_path: str | None = None,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> BaseModel:
        """Run inline inference on a single feature dict and return the typed inline response."""
        _ = mlflow_run_id, data_path
        if self.raise_on_inline is not None:
            exc, self.raise_on_inline = self.raise_on_inline, None
            raise exc  # pylint: disable=raising-bad-type  # checked not None above
        self._predict_count += 1
        self._last_predict_at = datetime.now(tz=timezone.utc).isoformat()
        return self._inline_factory(
            self, features=features, model_key=model_key, threshold=threshold
        )

    def predict_batch(
        self, *, data_path: str, model_key: str | None = None, mlflow_run_id: str = "",
    ) -> BaseModel:
        """Run batch inference on a CSV file and return the typed batch response."""
        _ = mlflow_run_id
        if self.raise_on_batch is not None:
            exc, self.raise_on_batch = self.raise_on_batch, None
            raise exc  # pylint: disable=raising-bad-type  # checked not None above
        self._predict_count += 1
        self._last_predict_at = datetime.now(tz=timezone.utc).isoformat()
        kwargs: dict[str, Any] = {"data_path": data_path}
        # Only ml34's batch_factory declares model_key (GA-vs-MLP dispatch) — every
        # other factory is (plugin, *, data_path), so pass it conditionally.
        if "model_key" in inspect.signature(self._batch_factory).parameters:
            kwargs["model_key"] = model_key
        return self._batch_factory(self, **kwargs)

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        """Return model metadata and runtime statistics."""
        return StatsResponse(
            model_name=self._model_id,
            version="0.0.0",
            description="Fake plugin for testing",
            task_type="fake",
            framework="fake",
            inputs=[InputField(name="fake_input", type="float", description="Fake input field")],
            outputs=[
                OutputField(name="fake_output", type="float", description="Fake output field")
            ],
            metrics={},
            runtime_stats=RuntimeStats(
                total_predictions=self._predict_count,
                avg_latency_ms=None,
            ),
        )

    def train(self, *, data_path: str, mlflow_run_id: str = "") -> BaseModel:
        """Train the model with the provided data."""
        _ = mlflow_run_id
        if self._train_factory is None:
            raise TrainingNotSupportedError(
                "Training is not supported by this runtime. Use the data science pipeline instead."
            )
        return self._train_factory(self, data_path=data_path)


# ── Fake response factories per model ──────────────────────────────────────


def _ml25_wine_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml25WineInlineResp:
    """Return a fake inline prediction response for the wine sulphite intervention model."""
    _ = plugin, features, model_key
    return Ml25WineInlineResp(
        model_id="ml25-wine-sulphites",
        threshold=threshold,
        prediction=True,
        confidence=6.2,
        features_used=[
            "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "density", "pH", "sulphates", "alcohol",
            "free sulfur dioxide", "total sulfur dioxide",
        ],
        recommended_free_so2=32.0,
        recommended_bound_so2=68.0,
        recommended_total_so2=100.0,
        recommended_molecular_so2=0.7,
        predicted_quality=6.2,
        baseline_predicted_quality=5.8,
        recommendation_reason="Intervention improves predicted quality by more than MAE threshold.",
        intervention_recommended=True,
        mae_quality=0.427,
        mae_bound=14.5,
    )


def _ml25_wine_batch(plugin: FakePlugin, *, data_path: str) -> Ml25WineBatchResp:
    """Return a fake batch prediction response for the wine sulphite intervention model."""
    _ = plugin, data_path
    return Ml25WineBatchResp(
        model_id="ml25-wine-sulphites",
        predictions=[
            {
                "row": 0,
                "intervention_recommended": True,
                "recommended_free_so2": 32.0,
                "predicted_quality": 6.2,
                "recommendation_reason": "ok",
            }
        ],
        output_path=None,
    )


def _ml10_dairy_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml10DairyInlineResp:
    """Return a fake inline prediction response for the Ml10DairyDiseaseVectorDetection plugin."""
    _ = plugin, features, model_key, threshold
    return Ml10DairyInlineResp(
        model_id="ml10-dairy-disease-vector-detection",
        prediction="fly",
        confidence=0.91,
        vectors_count=1,
        detections=[
            {
                "species": "fly",
                "det_conf": 0.85,
                "cls_conf": 0.91,
                "bbox": {"x1": 30, "y1": 40, "x2": 80, "y2": 90},
            },
        ],
        species_summary={"fly": 1},
        annotated_image="ZmFrZQ==",
        heatmap_crops=[
            {
                "species": "fly",
                "cls_conf": 0.91,
                "crop_base64": "ZmFrZQ==",
                "bbox": {"x1": 30, "y1": 40, "x2": 80, "y2": 90},
            },
        ],
    )


def _ml10_dairy_batch(plugin: FakePlugin, *, data_path: str) -> Ml10DairyBatchResp:
    """Return a fake batch prediction response for the Ml10DairyDiseaseVectorDetection plugin."""
    _ = plugin, data_path
    return Ml10DairyBatchResp(
        model_id="ml10-dairy-disease-vector-detection",
        predictions=[
            {
                "filename": "test_cow.jpg",
                "prediction": "tick",
                "confidence": 0.88,
                "vectors_count": 2,
                "detections": [
                    {
                        "species": "tick",
                        "det_conf": 0.82,
                        "cls_conf": 0.88,
                        "bbox": {"x1": 10, "y1": 20, "x2": 50, "y2": 60},
                    },
                    {
                        "species": "tick",
                        "det_conf": 0.75,
                        "cls_conf": 0.81,
                        "bbox": {"x1": 100, "y1": 120, "x2": 150, "y2": 160},
                    },
                ],
                "species_summary": {"tick": 2},
            }
        ],
        output_path=None,
    )


def _ml10_dairy_train(plugin: FakePlugin, *, data_path: str) -> BaseTrainResponse:
    """Return a fake training response for the Ml10DairyDiseaseVectorDetection plugin."""
    _ = plugin, data_path
    return BaseTrainResponse(
        detail="Training completed successfully",
        metrics={
            "train_samples": 100,
            "val_samples": 20,
            "classes": ["fly", "mos", "tick"],
            "epochs_run": 5,
            "best_val_acc": 95.0,
            "time_min": 2.5,
        },
    )


def _ml8_cereals_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml8CerealsInlineResp:
    """Return a fake inline prediction response for the ml8 cereals model."""
    _ = plugin, features, model_key, threshold
    return Ml8CerealsInlineResp(
        model_id="ml8-cereals-img-anomaly-detector",
        categoria="sano",
        cereal="trigo",
        confianza_categoria=0.95,
        confianza_cereal=0.91,
        probabilidades_categoria={"sano": 0.95, "hongos": 0.02, "insectos": 0.02, "otros": 0.01},
        probabilidades_cereal={"trigo": 0.91, "maiz": 0.04, "arroz": 0.03, "sorgo": 0.02},
    )


def _ml8_cereals_batch(plugin: FakePlugin, *, data_path: str) -> Ml8CerealsBatchResp:
    """Return a fake batch prediction response for the ml8 cereals model."""
    _ = plugin, data_path
    return Ml8CerealsBatchResp(
        model_id="ml8-cereals-img-anomaly-detector",
        predictions=[
            {
                "filename": "img_001.jpg",
                "model_id": "ml8-cereals-img-anomaly-detector",
                "categoria": "sano",
                "cereal": "trigo",
                "confianza_categoria": 0.95,
                "confianza_cereal": 0.91,
                "probabilidades_categoria": {
                    "sano": 0.95,
                    "hongos": 0.02,
                    "insectos": 0.02,
                    "otros": 0.01,
                },
                "probabilidades_cereal": {
                    "trigo": 0.91,
                    "maiz": 0.04,
                    "arroz": 0.03,
                    "sorgo": 0.02,
                },
            }
        ],
        output_path=None,
    )


def _ml8_cereals_train(plugin: FakePlugin, *, data_path: str) -> Ml8CerealsTrainResp:
    """Return a fake training response for the ml8 cereals model."""
    _ = plugin, data_path
    return Ml8CerealsTrainResp(
        detail="Entrenamiento completado",
        train_samples=80,
        val_samples=20,
        fase1_epochs=3,
        fase2_epochs=2,
        fase1_time_min=0.5,
        fase2_time_min=0.2,
        best_val_acc_cat=91.2,
        best_val_acc_cer=88.5,
        upload_warning=None,
    )


def _ml5_cow_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml5CowInlineResp:
    """Return a fake inline prediction response for the ml5 cow-behaviour model."""
    _ = plugin, features, model_key
    return Ml5CowInlineResp(
        model_id="ml5-meat-cow-behaviour",
        threshold=threshold if threshold is not None else 0.5,
        prediction="grazing",
        confidence=0.87,
        features_used=["frames_base64"],
        is_anomaly=False,
        behavior_idx=0,
        xai_feature_values={"grazing": 0.87, "walking": 0.08, "drinking": 0.05},
    )


def _ml5_cow_batch(plugin: FakePlugin, *, data_path: str) -> Ml5CowBatchResp:
    """Return a fake batch prediction response for the ml5 cow-behaviour model."""
    _ = plugin, data_path
    return Ml5CowBatchResp(
        model_id="ml5-meat-cow-behaviour",
        predictions=[
            {
                "frame": 0,
                "detections": [
                    {
                        "track_id": 0,
                        "bbox": [10.0, 20.0, 110.0, 220.0],
                        "score": 0.95,
                        "behavior": "grazing",
                        "behavior_confidence": 0.87,
                        "is_anomaly": False,
                    }
                ],
            }
        ],
        output_path=None,
    )


def _ml5_cow_train(plugin: FakePlugin, *, data_path: str) -> BaseTrainResponse:
    """Return a fake training response for the ml5 cow-behaviour classifier."""
    _ = plugin, data_path
    return BaseTrainResponse(
        detail="Entrenamiento del clasificador SlowFast completado.",
        metrics={
            "train_clips": 12,
            "val_clips": 3,
            "epochs_run": 2,
            "best_val_acc": 41.7,
        },
    )


def _ml1_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml1InlineResp:
    """Fake inline response for the ml1 vineyard pest/disease model."""
    _ = plugin, model_key, threshold
    if features.get("image_base64"):
        return Ml1InlineResp(
            model_id="ml1-wine-pest-disease-detection", ID=0,
            Nombre_Imagen=features.get("image_name") or "IMAGEN_INLINE",
            Metodo="HIBRIDO_ENSAMBLE", Prediccion="MILDIU", Confianza=87.0, Riesgo=0.42,
        )
    return Ml1InlineResp(
        model_id="ml1-wine-pest-disease-detection",
        ID=0,
        Nombre_Imagen="SIN_IMAGEN",
        Metodo="RIESGO_TABULAR_EXPERT",
        Prediccion="IMAGEN_NO_DISPONIBLE",
        Confianza=0.0,
        Riesgo=0.31,
    )


def _ml1_batch(plugin: FakePlugin, *, data_path: str) -> Ml1BatchResp:
    """Fake batch response for the ml1 vineyard pest/disease model."""
    _ = plugin, data_path
    preds = [
        Ml1BatchPred(ID=0, Nombre_Imagen="leaf_001.jpg", Metodo="HIBRIDO_ENSAMBLE",
                     Prediccion="MILDIU", Confianza=87.0, Riesgo=0.42),
    ]
    return Ml1BatchResp(
        model_id="ml1-wine-pest-disease-detection", predictions=preds,
        n_rows=len(preds), n_predictions=len(preds), output_path=None,
    )


def _ml1_train(plugin: FakePlugin, *, data_path: str) -> Ml1TrainResp:
    """Fake training response for the ml1 RandomForest tabular experts."""
    _ = plugin, data_path
    return Ml1TrainResp(
        detail="Expertos RandomForest reentrenados",
        accuracy=0.95, f1_macro=0.88, f1_weighted=0.94, mae_riesgo=0.19, n_train=16, n_test=4,
        upload_warning=None,
    )


def _ml2_fungal_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml2FungalInlineResp:
    """Fake inline response for the ml2 fungal CNN model."""
    _ = plugin, features, model_key, threshold
    return Ml2FungalInlineResp(
        model_id="ml2-fungal-cnn-disease-detection",
        prediction="healthy",
        confidence=0.93,
        probabilities={"black_rot": 0.02, "downy_mildew": 0.02, "healthy": 0.93,
                       "powdery_mildew": 0.02, "trunk_disease": 0.01},
    )


def _ml2_fungal_batch(plugin: FakePlugin, *, data_path: str) -> Ml2FungalBatchResp:
    """Fake batch response for the ml2 fungal CNN model."""
    _ = plugin, data_path
    return Ml2FungalBatchResp(
        model_id="ml2-fungal-cnn-disease-detection",
        predictions=[{"filename": "leaf_001.jpg", "model_id": "ml2-fungal-cnn-disease-detection",
                      "prediction": "powdery_mildew", "confidence": 0.88,
                      "probabilities": {"black_rot": 0.03, "downy_mildew": 0.04, "healthy": 0.03,
                                        "powdery_mildew": 0.88, "trunk_disease": 0.02}}],
        output_path=None,
    )


def _ml2_fungal_train(plugin: FakePlugin, *, data_path: str) -> Ml2FungalTrainResp:
    """Fake training response for the ml2 fungal CNN model."""
    _ = plugin, data_path
    return Ml2FungalTrainResp(
        detail="Entrenamiento completado",
        accuracy=0.97,
        precision=0.97,
        recall=0.96,
        f1=0.965,
        n_train=320,
        n_val=80,
        classes=["black_rot", "downy_mildew", "healthy", "powdery_mildew", "trunk_disease"],
        epochs_run=23,
        upload_warning=None,
        mlflow_run_id="test-run-id",
    )


def _ml7_grain_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml7GrainInlineResp:
    """Fake inline response for the ml7 grain pest detector."""
    _ = plugin, features, model_key
    return Ml7GrainInlineResp(
        model_id="ml7-cereals-grain-pest-detection",
        prediction="sz",
        confidence=0.81,
        total_detections=2,
        species_counts={"sz": 2},
        detections=[{"class": "sz", "class_name": "Sitophilus spp.", "confidence": 0.81,
                     "bbox": [10.0, 20.0, 50.0, 60.0]}],
        annotated_image="ZmFrZQ==",
        threshold=threshold,
        features_used=["image_base64"],
    )


def _ml7_grain_batch(plugin: FakePlugin, *, data_path: str) -> Ml7GrainBatchResp:
    """Fake batch response for the ml7 grain pest detector."""
    _ = plugin, data_path
    return Ml7GrainBatchResp(
        model_id="ml7-cereals-grain-pest-detection",
        predictions=[{"filename": "img_001.jpg", "prediction": "sz", "confidence": 0.81,
                      "total_detections": 2, "species_counts": {"sz": 2}}],
        output_path=None,
    )


def _ml7_grain_train(plugin: FakePlugin, *, data_path: str) -> Ml7GrainTrainResp:
    """Fake training response for the ml7 grain pest detector."""
    _ = plugin, data_path
    return Ml7GrainTrainResp(
        detail="Fine-tuning completado", map50=0.87, map50_95=0.62,
        precision=0.84, recall=0.81, n_images=120, upload_warning=None,
    )


def _ml30_trace_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml30TraceInlineResp:
    """Fake inline response for the ml30 traceability model."""
    _ = plugin, features, model_key, threshold
    return Ml30TraceInlineResp(
        model_id="ml30-meat-traceability-detection",
        pred_traceability_incident=1,
        pred_score=0.82,
        confidence=0.82,
        model_name="ml30-meat-traceability-detection",
        xai_feature_values={"sensor_temp_c": 7.5},
    )


def _ml30_trace_batch(plugin: FakePlugin, *, data_path: str) -> Ml30TraceBatchResp:
    """Fake batch response for the ml30 traceability model."""
    _ = plugin, data_path
    return Ml30TraceBatchResp(
        model_id="ml30-meat-traceability-detection",
        predictions=[{"row_id": 0, "pred_traceability_incident": 1, "pred_score": 0.82,
                      "model_name": "ml30-meat-traceability-detection"}],
        output_path=None,
    )


def _ml30_trace_train(plugin: FakePlugin, *, data_path: str) -> Ml30TraceTrainResp:
    """Fake training response for the ml30 traceability model."""
    _ = plugin, data_path
    return Ml30TraceTrainResp(
        detail="Training completed", accuracy=0.87, f1=0.6, roc_auc=0.72,
        n_train=800, n_test=200, training_time_s=12.3, upload_warning=None,
    )


def _ml41_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml41InlineResp:
    """Fake inline prediction response for the ml41 acoustic anomaly model."""
    _ = plugin, model_key
    return Ml41InlineResp(
        model_id="ml41-meat-curing-machinery-acoustic-anomaly",
        machine=features.get("machine", "fan"),
        machine_id=features.get("machine_id", "id_00"),
        snr=features.get("snr", "0_dB"),
        mse_score=0.7368,
        maha_score=6.1289,
        predicted_label=0,
        threshold_used=threshold if threshold is not None else 6.6067,
    )


def _ml41_batch(plugin: FakePlugin, *, data_path: str) -> Ml41BatchResp:
    """Fake batch prediction response for the ml41 acoustic anomaly model."""
    _ = plugin, data_path
    return Ml41BatchResp(
        model_id="ml41-meat-curing-machinery-acoustic-anomaly",
        predictions=[
            {
                "filename": "00000000.wav",
                "machine": "fan", "machine_id": "id_00", "snr": "0_dB",
                "mse_score": 0.6699, "maha_score": 15.2161,
                "predicted_label": 1, "threshold_used": 6.6067,
            }
        ],
        output_path=None,
    )


def _ml41_train(plugin: FakePlugin, *, data_path: str) -> Ml41TrainResp:
    """Fake training response for the ml41 acoustic anomaly model."""
    _ = plugin, data_path
    return Ml41TrainResp(
        detail="Entrenamiento completado para 1 combinación(es)",
        per_combination=[
            {
                "machine": "fan", "machine_id": "id_00", "snr": "0_dB",
                "best_val_loss": 0.74, "n_train": 40, "n_val": 10,
            }
        ],
        upload_warning=None,
    )


def _ml26_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml26InlineResp:
    """Fake inline response for the ml26 wine sulfite GRU-PSO 72 h forecast.

    Values of golden caso_001.
    """
    _ = plugin, model_key, threshold
    readings = features.get("readings") or []
    lot = features.get("lot") or {}
    return Ml26InlineResp(
        model_id="ml26-wine-sulfite-gru-pso-forecast",
        model_name="ml26-wine-sulfite-gru-pso-forecast",
        model_source="fixed",
        lot_id=lot.get("lot_id"),
        timestamp=readings[-1].get("timestamp") if readings else None,
        timestamp_index=len(readings) - 1 if readings else None,
        future_free_sulfite_72h=34.195343,
        underprotection_risk_72h=0.327868,
        risk_band="bajo",
        xai_feature_values={"stage_progress": 0.28},
    )


def _ml26_batch(plugin: FakePlugin, *, data_path: str) -> Ml26BatchResp:
    """Fake batch response for the ml26 wine sulfite GRU-PSO 72 h forecast."""
    _ = plugin, data_path
    return Ml26BatchResp(
        model_id="ml26-wine-sulfite-gru-pso-forecast",
        model_source="fixed",
        n_lots=1,
        predictions=[Ml26LotPrediction(
            lot_id="LOT-00013", timestamp="2025-01-21 10:00:00+00:00", timestamp_index=89,
            future_free_sulfite_72h=34.195343, underprotection_risk_72h=0.327868, risk_band="bajo",
        )],
    )


def _ml26_train(plugin: FakePlugin, *, data_path: str) -> Ml26TrainResp:
    """Fake fine-tuning response for the ml26 wine sulfite GRU-PSO 72 h forecast."""
    _ = plugin, data_path
    return Ml26TrainResp(
        detail=(
            "Fine-tuning completado a partir de gru_pso "
            "(sin nueva búsqueda PSO — ver manifest KI-04)."
        ),
        n_lots_train=420,
        n_lots_val=90,
        n_lots_test=90,
        n_windows_train=14108,
        n_windows_val=2971,
        epochs_run=10,
        best_epoch=2,
        val_rmse_future_free_sulfite_72h=2.21,
        val_mae_future_free_sulfite_72h=1.61,
        val_rmse_underprotection_risk_72h=0.069,
        val_mae_underprotection_risk_72h=0.046,
        val_overall_rmse=1.56,
        val_overall_mae=0.83,
        mlflow_run_id="run-test-ml26",
        upload_warning=None,
    )


def _ml38_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml38InlineResp:
    """Fake inline response for ml38 wine machinery fault detection (golden caso_001 values).

    A raw request (model_key="raw") answers with the signal-length warning the real plugin gives
    for the trimmed example CSVs of the delivery.
    """
    _ = plugin, threshold
    is_raw = model_key == "raw" or "vibration_csv" in features
    return Ml38InlineResp(
        model_id="ml38-wine-machinery-fault-detection",
        family="alignment",
        severity=1,
        severity_label="significativo",
        severity_confidence=0.719050943851471,
        family_probabilities={"alignment": 0.91, "healthy": 0.09},
        input_warnings=["La señal de vibración tiene 4096 muestras"] if is_raw else [],
        xai_feature_values={"vib_rms": 0.2721},
    )


def _ml38_batch(plugin: FakePlugin, *, data_path: str) -> Ml38BatchResp:
    """Fake batch response for ml38: one healthy row and one faulty row."""
    _ = plugin, data_path
    return Ml38BatchResp(
        model_id="ml38-wine-machinery-fault-detection",
        predictions=[
            {"row": 0, "family": "healthy", "severity": None, "severity_label": "sin fallo",
             "severity_confidence": None},
            {"row": 1, "family": "bearing", "severity": 0, "severity_label": "leve",
             "severity_confidence": 0.0362},
        ],
        output_path=None,
    )


def _ml38_train(plugin: FakePlugin, *, data_path: str) -> Ml38TrainResp:
    """Fake retraining response for ml38 (delivered CV metrics, training_*_metrics.json)."""
    _ = plugin, data_path
    return Ml38TrainResp(
        detail="Reentrenamiento completado (familia + severidad)",
        family_cv_accuracy_mean=0.618,
        family_cv_accuracy_std=0.1133,
        family_cv_macro_f1_mean=0.607,
        family_cv_macro_f1_std=0.1111,
        severity_cv={"bearing": Ml38SeverityCv(accuracy_mean=0.5905, accuracy_std=0.0758,
                                               macro_f1_mean=0.4493, macro_f1_std=0.1027)},
        families=["alignment", "bearing", "cavitation", "electrical", "healthy",
                  "mechanical_other", "unbalance"],
        n_samples=877,
        n_groups=114,
        training_time_s=72.0,
        mlflow_run_id="run-test-ml38",
        upload_warning=None,
    )


def _ml29_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml29InlineResp:
    """Fake inline response for ml29 (golden caso_001, OP-006440, of the delivered test split)."""
    _ = plugin, model_key, threshold
    return Ml29InlineResp(
        model_id="ml29-meat-raw-material-surplus-prediction",
        id_orden=features.get("id_orden"),
        fecha_produccion="2025-08-07",
        familia_producto="jamon_cocido",
        excedente_estimado_kg=130.09,
        excedente_estimado_pct_mp_asignada=13.009,
        umbral_relevancia_kg=25.0,
        supera_umbral_relevancia=1,
        rango_dia=1,
        revisar=1,
        kg_sobre_necesidad_estimada=63.1,
        accion_sugerida="ajustar_cantidad_liberada",
        xai_feature_values={"cantidad_mp_asignada_kg": 1000.0},
    )


def _ml29_batch(plugin: FakePlugin, *, data_path: str) -> Ml29BatchResp:
    """Fake batch response for ml29: one order flagged for review and one that is not."""
    _ = plugin, data_path
    return Ml29BatchResp(
        model_id="ml29-meat-raw-material-surplus-prediction",
        predictions=[
            {"row": 0, "id_orden": "OP-006440", "fecha_produccion": "2025-08-07",
             "excedente_estimado_kg": 130.09, "rango_dia": 1, "revisar": 1,
             "accion_sugerida": "ajustar_cantidad_liberada"},
            {"row": 1, "id_orden": "OP-006441", "fecha_produccion": "2025-08-07",
             "excedente_estimado_kg": 21.64, "rango_dia": 9, "revisar": 0,
             "accion_sugerida": "ninguna"},
        ],
        output_path=None,
        errors=[],
        n_ordenes=2,
        n_revisar=1,
        daily_capacity=2,
    )


def _ml29_train(plugin: FakePlugin, *, data_path: str) -> Ml29TrainResp:
    """Fake retraining response for ml29 (refit metrics with scikit-learn 1.5.2, manifest KI-03)."""
    _ = plugin, data_path
    return Ml29TrainResp(
        detail="Reentrenamiento completado (Gradient Boosting, refit train+validation)",
        test_mae_kg=25.2518,
        test_rmse_kg=37.8578,
        test_r2_kg=0.7378,
        test_wape=0.386,
        test_bias_kg=-0.0036,
        test_mae_pp=2.1253,
        test_capture_model=0.4289,
        test_capture_balance_rule=0.2491,
        test_capture_oracle=0.4652,
        val_mae_pp=2.1645,
        n_train=4884,
        n_validation=1555,
        n_test=1561,
        split_cutoffs={"validation_start": "2025-03-14", "test_start": "2025-08-07"},
        training_time_s=2.0,
        mlflow_run_id="run-test-ml29",
        upload_warning=None,
    )


def _ml31_residue_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml31ResidueOptimizeResp:
    """Fake inline response for the ml31 LP residue optimizer."""
    _ = plugin, features, model_key, threshold
    return Ml31ResidueOptimizeResp(
        model_id="ml31-cereals-residue-optimizer",
        reference_year=2023,
        optimization_mode="minimize_residue",
        crop_allocation={
            "Trigo duro": {"secano_ha": 10.0, "regadio_ha": 2.0,
                           "production_t": 5.0, "residue_t": 3.0, "benefit_eur": 120.0}
        },
        total_production_t=98.0,
        total_residue_t=45.0,
        total_benefit_eur=1000.0,
        baseline_total_production_t=100.0,
        baseline_total_residue_t=50.0,
        baseline_total_benefit_eur=1000.0,
        residue_reduction_pct=10.0,
        benefit_change_eur=0.0,
        benefit_change_pct=0.0,
        production_change_pct=-2.0,
        solver_status="OPTIMAL",
        solve_time_seconds=0.01,
        verdict="PASADO",
    )


def _ml31_residue_batch(plugin: FakePlugin, *, data_path: str) -> Ml31ResidueBatchResp:
    """Fake batch response for the ml31 LP residue optimizer."""
    _ = plugin, data_path
    return Ml31ResidueBatchResp(
        model_id="ml31-cereals-residue-optimizer",
        predictions=[{"row": 0, "reference_year": 2023, "optimization_mode": "minimize_residue",
                      "status": "OPTIMAL", "optimized_residue_t": 45.0,
                      "optimized_benefit_eur": 1000.0, "residue_reduction_pct": 10.0,
                      "verdict": "PASADO"}],
        output_path=None,
    )


def _ml33_reuse_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml33ReuseInlineResp:
    """Fake inline response for the ml33 cereal reuse-strategy MILP optimizer."""
    _ = plugin, model_key, threshold
    n_lots = len(features.get("lots", [])) or 1
    fake_candidates = [
        {"strategy": "Animal feed", "estimated_emissions_kg": 120.5, "feasible": True},
        {"strategy": "Composting", "estimated_emissions_kg": 145.0, "feasible": True},
        {"strategy": "Biochar", "estimated_emissions_kg": 200.0, "feasible": True},
        {"strategy": "Biomass combustion", "estimated_emissions_kg": 300.0, "feasible": True},
    ]
    return Ml33ReuseInlineResp(
        model_id="ml33-cereals-reuse-strategy-optimizer",
        results=[
            {
                "row": i,
                "ai_assigned_strategy": "Animal feed",
                "ai_assignment_source": "exact_min_emissions",
                "ai_is_fallback": False,
                "estimated_emissions_kg": 120.5,
                "candidates": fake_candidates,
            }
            for i in range(n_lots)
        ],
        distribution={"counts": {"Animal feed": n_lots}, "percentages": {"Animal feed": 100.0}},
        capacity_fallback_count=0,
        total_estimated_emissions_kg=120.5 * n_lots,
    )


def _ml33_reuse_batch(plugin: FakePlugin, *, data_path: str) -> Ml33ReuseBatchResp:
    """Fake batch response for the ml33 cereal reuse-strategy MILP optimizer."""
    _ = plugin, data_path
    return Ml33ReuseBatchResp(
        model_id="ml33-cereals-reuse-strategy-optimizer",
        n_rows=1,
        predictions=[
            {
                "row": 0,
                "ai_assigned_strategy": "Composting",
                "ai_assignment_source": "exact_min_emissions",
                "ai_is_fallback": False,
                "estimated_emissions_kg": 85.3,
            }
        ],
        distribution={"counts": {"Composting": 1}, "percentages": {"Composting": 100.0}},
        capacity_fallback_count=0,
        total_estimated_emissions_kg=85.3,
        output_path=None,
    )


def _ml4_thermal_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml4ThermalInlineResp:
    """Fake inline response for the ml4 thermal mastitis model."""
    _ = plugin, features, model_key
    return Ml4ThermalInlineResp(
        model_id="ml4-lactic-cnn-thermal-early-disease-detection",
        threshold=threshold,
        prediction="SCM",
        confidence=0.91,
        features_used=["image_base64"],
        predicted_class_index=1,
        probability_healthy=0.09,
        probability_scm=0.91,
    )


def _ml4_thermal_batch(plugin: FakePlugin, *, data_path: str) -> Ml4ThermalBatchResp:
    """Fake batch response for the ml4 thermal mastitis model."""
    _ = plugin, data_path
    return Ml4ThermalBatchResp(
        model_id="ml4-lactic-cnn-thermal-early-disease-detection",
        predictions=[
            {
                "filename": "udder_001.jpg",
                "prediction": "Healthy",
                "confidence": 0.88,
                "predicted_class_index": 0,
                "probability_healthy": 0.88,
                "probability_scm": 0.12,
            }
        ],
        output_path=None,
    )


def _ml4_thermal_train(plugin: FakePlugin, *, data_path: str) -> Ml4ThermalTrainResp:
    """Fake training response for the ml4 thermal mastitis model."""
    _ = plugin, data_path
    return Ml4ThermalTrainResp(
        detail="Reentrenamiento completado", accuracy=0.62, precision=0.60, recall=0.64,
        f1=0.62, auc=0.61, n_train=33, n_val=9, training_time_s=4.2,
        mlflow_run_id="test-run-id", upload_warning=None,
    )


def _ml6_poultry_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml6PoultryInlineResp:
    """Fake inline response for the ml6 poultry disease ensemble (golden case thermal_test_002)."""
    _ = plugin, features
    return Ml6PoultryInlineResp(
        model_id="ml6-meat-poultry-disease-classification",
        task=model_key or "thermal",
        threshold=threshold,
        prediction="healthy",
        predicted_class_index=0,
        confidence=2 / 3,
        model_predictions={
            "densenet121": "sick",
            "efficientnet_v2s": "healthy",
            "resnet50": "healthy",
        },
        model_probabilities={
            "densenet121": {"healthy": 0.41, "sick": 0.59},
            "efficientnet_v2s": {"healthy": 0.62, "sick": 0.38},
            "resnet50": {"healthy": 0.71, "sick": 0.29},
        },
        features_used=["image_base64"],
        warnings=[],
    )


def _ml6_poultry_batch(plugin: FakePlugin, *, data_path: str) -> Ml6PoultryBatchResp:
    """Fake batch response for the ml6 poultry disease ensemble."""
    _ = plugin, data_path
    return Ml6PoultryBatchResp(
        model_id="ml6-meat-poultry-disease-classification",
        task="rgb",
        n_images=1,
        predictions=[
            {
                "filename": "pcrncd.14.jpg",
                "path": "pcrncd/pcrncd.14.jpg",
                "true_class": "ncd",
                "prediction": "ncd",
                "predicted_class_index": 2,
                "confidence": 1.0,
                "model_predictions": {
                    "vgg19_bn": "ncd",
                    "efficientnet_b7": "ncd",
                    "mobilenet_v3l": "ncd",
                },
            }
        ],
        evaluated_metrics=None,
        output_path=None,
    )


def _ml6_poultry_train(plugin: FakePlugin, *, data_path: str) -> Ml6PoultryTrainResp:
    """Fake retraining response for the ml6 poultry disease ensemble."""
    _ = plugin, data_path
    return Ml6PoultryTrainResp(
        detail="Reentrenamiento del ensemble 'thermal' completado",
        task="thermal",
        accuracy=0.8,
        precision_weighted=0.7964,
        recall_weighted=0.8,
        f1_weighted=0.796,
        per_class={
            "healthy": {"precision": 0.75, "recall": 0.6429, "f1": 0.6923, "support": 14},
            "sick": {"precision": 0.8214, "recall": 0.8846, "f1": 0.8519, "support": 26},
        },
        models={
            "resnet50": {"test": {"accuracy": 0.775}, "best_val_accuracy": 0.81, "epochs_run": 14}
        },
        n_train=177,
        n_val=37,
        n_test=40,
        training_time_s=124.2,
        mlflow_run_id="test-run-id",
        upload_warning=None,
    )


def _ml23_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml23InlineResp:
    """Fake inline response for the ml23 GRU dairy price forecast model."""
    _ = plugin, features, model_key, threshold
    return Ml23InlineResp(
        model_id="ml23-lactic-market-price-forecast",
        prediction=0.9187,
        confidence=None,
        horizon=6,
        features_used=["year", "mes", "precio_lag_1", "current_price"],
        model_version="1.0.0",
        xai_feature_values={"precio_lag_1": 0.9234, "current_price": 0.9187},
    )


def _ml23_batch(plugin: FakePlugin, *, data_path: str) -> Ml23BatchResp:
    """Fake batch response for the ml23 GRU dairy price forecast model."""
    _ = plugin, data_path
    return Ml23BatchResp(
        model_id="ml23-lactic-market-price-forecast",
        predictions=[
            {
                "fecha": "2023-01-01",
                "producto": "leche_entera",
                "canal": "T.ESPAÑA",
                "current_price": 0.9234,
                "y_pred": 0.9187,
                "model_id": "ml23-lactic-market-price-forecast",
                "horizon": 6,
            },
        ],
        output_path=None,
    )


def _ml23_train(plugin: FakePlugin, *, data_path: str) -> Ml23TrainResp:
    """Fake training response for the ml23 GRU dairy price forecast model."""
    _ = plugin, data_path
    return Ml23TrainResp(
        detail="Reentrenamiento completado",
        mae=0.0135, rmse=0.017, mape_pct=1.33, r2=0.899, direction_acc_pct=90.6,
        n_train=1200, n_test=16, training_time_s=42.3, upload_warning=None,
    )


def _ml17_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml17InlineResp:
    """Fake inline response for the ml17 Ridge pork price forecast model."""
    _ = plugin, features, model_key, threshold
    return Ml17InlineResp(
        model_id="ml17-meat-market-price-analysis",
        line="official_v1_4",
        prediction=185.32,
        y_pred=185.32,
        confidence=None,
        base_date="2023-01-01",
        xai_feature_values={
            "target_price_pigmeat_class_e_es": 173.82,
            "eurostat_pigmeat_slaughter_tonnes_es": 381.88,
            "eurostat_pigmeat_slaughter_tonnes_eu": 1795.36,
            "cereal_feed_barley_price_monthly": 149.72,
            "cereal_feed_maize_price_monthly": 175.73,
            "mapa_porcino_otras_razas_price_monthly": 117.16,
            "month_sin": 0.5,
            "month_cos": 0.866,
        },
    )


def _ml17_batch(plugin: FakePlugin, *, data_path: str) -> Ml17BatchResp:
    """Fake batch response for the ml17 Ridge pork price forecast model."""
    _ = plugin, data_path
    return Ml17BatchResp(
        model_id="ml17-meat-market-price-analysis",
        line="official_v1_4",
        predictions=[
            {"row": 0, "date": "2023-01-01", "y_pred": 185.32,
             "model_id": "ml17-meat-market-price-analysis", "line": "official_v1_4"},
        ],
        output_path=None,
    )


def _ml17_train(plugin: FakePlugin, *, data_path: str) -> Ml17TrainResp:
    """Fake training response for the ml17 Ridge pork price forecast model."""
    _ = plugin, data_path
    return Ml17TrainResp(
        detail="Reentrenamiento completado — modelo persistido en MLflow run fake-run-id "
               "(el artefacto fijo S3 no se ha modificado).",
        mae=5.3,
        rmse=7.2,
        mase=0.76,
        r2_train=0.94,
        directional_accuracy=0.78,
        n_samples=120,
        upload_warning=None,
    )


def _ml35_dairy_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml35DairyInlineResp:
    """Fake inline prediction response for the ml35 dairy ANN plugin."""
    _ = plugin, features, model_key, threshold
    return Ml35DairyInlineResp(
        model_id="ml35-dairy-ann-cleaning-cost",
        consumo_agua_l=24500.0,
        pu_logrado=45.3,
    )


def _ml35_dairy_batch(plugin: FakePlugin, *, data_path: str) -> Ml35DairyBatchResp:
    """Fake batch prediction response for the ml35 dairy ANN plugin."""
    _ = plugin, data_path
    return Ml35DairyBatchResp(
        model_id="ml35-dairy-ann-cleaning-cost",
        predictions=[{"row": 0, "consumo_agua_l": 24500.0, "pu_logrado": 45.3}],
        output_path=None,
    )


def _ml35_dairy_train(plugin: FakePlugin, *, data_path: str) -> Ml35DairyTrainResp:
    """Fake training response for the ml35 dairy ANN plugin."""
    _ = plugin, data_path
    return Ml35DairyTrainResp(detail="Fine-tuning completado", mae=320.0, r2=0.993, n_samples=500)


def _ml34_dairy_inline(plugin: FakePlugin, *, features: dict, model_key, threshold):
    """Fake inline/optimize prediction response for the ml34 pasteurization plugin."""
    _ = plugin, features, threshold
    if model_key == "optimize":
        return Ml34DairyOptimizeResp(
            model_id="ml34-dairy-pasteurization-energy-ga",
            IA_F_flow=5422.10,
            IA_T_servicio=80.40,
            IA_E_consumo=412.9016,
            IA_T_out=72.30,
            IA_consumo_especifico=0.076152,
            IA_factible=True,
            fitness_final=0.076152,
            seed=1,
        )
    return Ml34DairyInlineResp(
        model_id="ml34-dairy-pasteurization-energy-ga",
        E_consumo_pred=392.9284,
        T_out_pred=72.6027,
    )


def _ml34_dairy_batch(
    plugin: FakePlugin, *, data_path: str, model_key: str | None = None
) -> Ml34DairyBatchResp:
    """Fake batch prediction response for the ml34 pasteurization plugin.

    Mirrors the real predict_batch's GA-vs-MLP dispatch on model_key.
    """
    _ = plugin, data_path
    if model_key == "optimize":
        return Ml34DairyBatchResp(
            model_id="ml34-dairy-pasteurization-energy-ga",
            predictions=[{
                "row": 0,
                "T_in_leche": 6.78,
                "Delta_P": 0.481,
                "t_ciclo": 80.0,
                "IA_F_flow": 5422.10,
                "IA_T_servicio": 80.40,
                "IA_E_consumo": 412.9016,
                "IA_T_out": 72.30,
                "IA_consumo_especifico": 0.076152,
                "IA_factible": True,
                "fitness_final": 0.076152,
                "seed": 1,
            }],
            output_path=None,
        )
    return Ml34DairyBatchResp(
        model_id="ml34-dairy-pasteurization-energy-ga",
        predictions=[{"row": 0, "E_consumo_pred": 392.9284, "T_out_pred": 72.6027}],
        output_path=None,
    )


def _ml34_dairy_train(plugin: FakePlugin, *, data_path: str) -> Ml34DairyTrainResp:
    """Fake fine-tuning response for the ml34 pasteurization plugin."""
    _ = plugin, data_path
    return Ml34DairyTrainResp(
        detail="Fine-tuning completado",
        rmse_E_consumo=5.38, mae_E_consumo=4.26, r2_E_consumo=0.9779,
        rmse_T_out_leche=0.0643, mae_T_out_leche=0.0473, r2_T_out_leche=0.3759,
        n_samples=500, epochs_executed=42,
    )


_ML36_OPTIMIZE = {
    "decision_mode": "hybrid", "used_adaptive_ga": True, "seed": 43,
    "recommended_T_serv": 73.41, "recommended_Delta_P": 0.605,
    "recommended_Regeneration_perc": 93.398,
    "recommended_CO2_pred": 15.5859, "recommended_T_out_pred": 72.6594,
    "recommended_factible": True,
    "policy_T_serv": 73.55, "policy_Delta_P": 0.6, "policy_Regeneration_perc": 93.4,
    "policy_CO2_pred": 15.604, "policy_T_out_pred": 72.7915, "co2_saving_vs_policy": 0.0181,
}


_ML37_PREDICTIONS = {"cooler": 3, "valve": 100, "pump": 0, "accumulator": 130}
_ML37_RISK = {"cooler": 0.0451, "valve": 0.2614, "pump": 0.1367, "accumulator": 0.1592}
_ML37_SEM = {"cooler": "green", "valve": "red", "pump": "yellow", "accumulator": "yellow"}
_ML37_PROBS = {
    "cooler": {3: 0.95, 20: 0.04, 100: 0.01}, "valve": {73: 0.1, 80: 0.1, 90: 0.2, 100: 0.6},
    "pump": {0: 0.8, 1: 0.15, 2: 0.05}, "accumulator": {90: 0.1, 100: 0.1, 115: 0.1, 130: 0.7},
}
_ML37_ALERTS = [{"component": "pump", "source": "rule", "severity": "CRITICAL",
                 "message": "Eficiencia bomba=0.00280 (fuga severa)"}]
# Golden case cycle_id 33 of inbox/a39/manifest.yaml — real Integrated Gradients top-3 values.
_ML37_IG_IMPORTANCE = {
    "cooler": {"PS6": 0.000318, "TS4": 0.000241, "TS1": 0.000224},
    "valve": {"PS6": 0.000153, "PS5": 0.00014, "TS4": 0.000138},
    "pump": {"FS1": 0.000153, "EPS1": 0.000095, "VS1": 0.00009},
    "accumulator": {"PS6": 0.000229, "TS4": 0.000171, "FS1": 0.000168},
}


def _ml37_wine_inline(plugin: FakePlugin, *, features: dict, model_key, threshold):
    """Fake inline response for the ml37 predictive-maintenance plugin (golden case cycle_id 33),
    with the a39 explanation when include_xai (default) is on."""
    _ = plugin, model_key, threshold
    include_xai = features.get("include_xai", True)
    include_shap = features.get("include_shap", False)
    return Ml37WineInlineResp(
        model_id="ml37-wine-press-predictive-maintenance",
        predictions=_ML37_PREDICTIONS, risk=_ML37_RISK, confidence_level=_ML37_SEM,
        probabilities=_ML37_PROBS, alerts=_ML37_ALERTS, rule_evidence=_ML37_ALERTS,
        ig_importance=_ML37_IG_IMPORTANCE if include_xai else None,
        shap_importance=_ML37_IG_IMPORTANCE if include_shap else None,
    )


def _ml37_wine_batch(plugin: FakePlugin, *, data_path: str) -> Ml37WineBatchResp:
    """Fake batch response for the ml37 predictive-maintenance plugin."""
    return Ml37WineBatchResp(
        model_id="ml37-wine-press-predictive-maintenance",
        predictions=[{
            "cycle_id": "33", "predictions": _ML37_PREDICTIONS, "risk": _ML37_RISK,
            "confidence_level": _ML37_SEM, "alerts": _ML37_ALERTS, "error": None,
        }],
        n_rows=1, n_predictions=1, output_path=None,
    )


def _ml37_wine_train(plugin: FakePlugin, *, data_path: str) -> Ml37WineTrainResp:
    """Fake training response for the ml37 predictive-maintenance plugin."""
    return Ml37WineTrainResp(
        detail="Modelo LSTM multitarea reentrenado",
        accuracy={"cooler": 0.97, "valve": 0.47, "pump": 0.65, "accumulator": 0.55},
        balanced_accuracy={"cooler": 0.97, "valve": 0.28, "pump": 0.57, "accumulator": 0.55},
        f1_macro={"cooler": 0.97, "valve": 0.25, "pump": 0.56, "accumulator": 0.53},
        n_train=42, n_val=9, n_test=9, epochs_run=23, upload_warning=None,
    )


def _ml36_dairy_inline(plugin: FakePlugin, *, features: dict, model_key, threshold):
    """Fake inline/optimize prediction response for the ml36 DNL CO2 optimizer plugin."""
    _ = plugin, features, threshold
    if model_key == "optimize":
        return Ml36DairyOptimizeResp(
            model_id="ml36-dairy-dnl-co2-emissions-optimizer", **_ML36_OPTIMIZE,
        )
    return Ml36DairyInlineResp(
        model_id="ml36-dairy-dnl-co2-emissions-optimizer",
        T_out_pred=77.1933, CO2_emissions_pred=18.4081,
    )


def _ml36_dairy_batch(
    plugin: FakePlugin, *, data_path: str, model_key: str | None = None
) -> Ml36DairyBatchResp:
    """Fake batch prediction response for the ml36 plugin (GA-vs-MLP dispatch on model_key)."""
    _ = plugin, data_path
    if model_key == "optimize":
        return Ml36DairyBatchResp(
            model_id="ml36-dairy-dnl-co2-emissions-optimizer",
            predictions=[{
                "row": 0, "F_milk": 4995.54, "T_in": 4.12, "Fat_perc": 3.3,
                "Viscosity": 1.99, "t_ciclo": 5.0,
                "model_id": "ml36-dairy-dnl-co2-emissions-optimizer", **_ML36_OPTIMIZE,
            }],
            output_path=None,
        )
    return Ml36DairyBatchResp(
        model_id="ml36-dairy-dnl-co2-emissions-optimizer",
        predictions=[{"row": 0, "T_out_pred": 77.1933, "CO2_emissions_pred": 18.4081}],
        output_path=None,
    )


def _ml36_dairy_train(plugin: FakePlugin, *, data_path: str) -> Ml36DairyTrainResp:
    """Fake retraining response for ml36.

    Figures of the real retrain on the delivered master dataset.
    """
    _ = plugin, data_path
    return Ml36DairyTrainResp(
        detail=(
            "Reentrenamiento completado (procedimiento train del equipo de IA); "
            "métricas sobre el split de test"
        ),
        mae_t_out=0.0191,
        mse_t_out=0.000591,
        r2_t_out=0.9995,
        mae_co2=0.3076,
        mse_co2=0.147652,
        r2_co2=0.8951,
        n_samples=51389,
        n_train=35930,
        n_val=7755,
        n_test=7704,
        epochs_executed=131,
        best_val_loss=0.00081977,
        training_time_s=59.8,
    )


def _ml46_dairy_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml46DairyInlineResp:
    """Fake inline prediction response for the ml46 dairy fouling/clog detection plugin."""
    _ = plugin, features, model_key, threshold
    return Ml46DairyInlineResp(
        model_id="ml46-dairy-fouling-clog-detection",
        asset_id="asset_00",
        timestamp="2026-01-11T08:00:00+00:00",
        pred_severity=0.000176,
        pred_stage=0,
        pred_stage_name="stable",
        p_stage0=0.999998,
        p_stage1=0.0000001,
        p_stage2=0.0000015,
        p_foul_h=0.0000014,
        p_actionable_foul_h=0.0000083,
        p_clog_h=0.00000036,
        pred_tte_foul_min=166.77,
        pred_tte_clog_min=86.79,
        pred_ttu_min=244.25,
        operator_status="Normal",
        priority="low",
        recommended_action="operación normal",
        activated_predicates="none",
        is_alert=False,
        model_name="ml46-dairy-fouling-clog-detection",
        xai_feature_values={"p_foul_h": 0.0000014, "p_clog_h": 0.00000036},
    )


def _ml46_dairy_batch(plugin: FakePlugin, *, data_path: str) -> Ml46DairyBatchResp:
    """Fake batch prediction response for the ml46 dairy fouling/clog detection plugin."""
    _ = plugin, data_path
    return Ml46DairyBatchResp(
        model_id="ml46-dairy-fouling-clog-detection",
        predictions=[{
            "asset_id": "asset_00", "timestamp": "2026-01-11T08:00:00+00:00",
            "pred_severity": 0.000176, "pred_stage": 0, "pred_stage_name": "stable",
            "operator_status": "Normal",
        }],
        alerts=[],
        output_path=None,
    )


def _ml46_dairy_train(plugin: FakePlugin, *, data_path: str) -> Ml46DairyTrainResp:
    """Fake fine-tuning response for the ml46 dairy fouling/clog detection plugin."""
    _ = plugin, data_path
    return Ml46DairyTrainResp(
        detail="Fine-tuning completado sobre el checkpoint no_clock servido.",
        n_windows=500, epochs=8,
        severity_rmse=0.00012, severity_mae=0.00008,
        stage_accuracy=0.96, stage_macro_f1=0.94,
        watch_foul_auc=0.95, watch_foul_ap=0.46,
        clog_h_auc=0.95, clog_h_ap=0.21,
        tte_foul_mae_min=69.3, tte_clog_mae_min=32.5, ttu_mae_min=109.6,
        upload_warning=None,
    )


def _ml47_dairy_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml47DairyInlineResp:
    """Fake inline response for the m47 DNSL model."""
    _ = plugin, features, model_key, threshold
    return Ml47DairyInlineResp(
        model_id="ml47-dairy-dnsl-pasteurization-fault-detection",
        Enfriador_Fouling=0,
        Valvula_Switch=0,
        Bomba_Leakage=0,
        Acumulador_Gas=0,
        Confianza_Fouling=0.99,
        Confianza_Valvula=0.98,
        Confianza_Bomba=0.97,
        Confianza_Acumulador=0.96,
        model_name="ml47-dairy-dnsl-pasteurization-fault-detection",
    )


def _ml47_dairy_train(plugin: FakePlugin, *, data_path: str) -> Ml47DairyTrainResp:
    """Fake calibration response for ml47 (metrics of the real fine-tune on delivered data)."""
    _ = plugin, data_path
    return Ml47DairyTrainResp(
        detail=(
            "Calibración a planta de las 4 cabezas del modelo servido "
            "(procedimiento fine_tune del equipo de IA)."
        ),
        mode="fine_tune",
        exact_match=0.96,
        accuracy=0.99,
        precision_macro=0.9792,
        recall_macro=0.9929,
        f1_macro=0.9852,
        n_train=231,
        n_val=50,
        n_test=50,
        epochs_run=14,
        training_time_s=5.1,
        mlflow_run_id="run-test-123",
        upload_warning=None,
    )


def _ml47_dairy_batch(plugin: FakePlugin, *, data_path: str) -> Ml47DairyBatchResp:
    """Fake batch response for the m47 DNSL model."""
    _ = plugin, data_path
    return Ml47DairyBatchResp(
        model_id="ml47-dairy-dnsl-pasteurization-fault-detection",
        predictions=[{
            "Cycle_ID": 1,
            "Enfriador_Fouling": 0,
            "Válvula_Switch": 0,
            "Bomba_Leakage": 0,
            "Acumulador_Gas": 0,
            "Enfriador_Fouling_Texto": "SANO",
            "Válvula_Switch_Texto": "SANO",
            "Bomba_Leakage_Texto": "SANO",
            "Acumulador_Gas_Texto": "SANO",
            "Confianza_Fouling": 0.99,
            "Confianza_Valvula": 0.98,
            "Confianza_Bomba": 0.97,
            "Confianza_Acumulador": 0.96,
            "model_name": "ml47-dairy-dnsl-pasteurization-fault-detection",
        }],
        output_path=None,
    )


def _ml48_xai_result(state: str = "Normal") -> dict:
    """xai_result fake con el contrato de modelo-43 (claves del final_report)."""
    result: dict = {"Estado_del_sistema": {"Estado_interpretativo": state}}
    if state == "Normal":
        result["Mensaje_operativo"] = [
            "Todos los componentes en estado Sano: no se requiere intervención."
        ]
    else:
        result["Bloques_principales"] = ["Fouling"]
        result["Variables_clave"] = ["TS1", "TS2", "FS1"]
        result["Acciones_sugeridas"] = [
            "Fouling: Detener producción y ejecutar limpieza CIP inmediata"
        ]
    result["Detalle_componentes"] = [
        {"componente": "Fouling", "prediccion": "Crítico" if state != "Normal" else "Sano"}
    ]
    return result


def _ml48_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml48DairyInlineResp:
    """Fake inline response for the ml48 DNSL + XAI model.

    Returns xai_result / xai_error (contrato de modelo-43).
    """
    _ = plugin, model_key, threshold
    with_xai = features.get("include_xai", True)
    return Ml48DairyInlineResp(
        model_id="ml48-dairy-dnsl-critical-point-detection",
        Enfriador_Fouling=0,
        Valvula_Switch=0,
        Bomba_Leakage=0,
        Acumulador_Gas=0,
        Confianza_Fouling=0.99,
        Confianza_Valvula=0.98,
        Confianza_Bomba=0.97,
        Confianza_Acumulador=0.96,
        model_name="ml48-dairy-dnsl-critical-point-detection",
        xai_result=_ml48_xai_result("Normal") if with_xai else None,
        xai_error=None,
    )


def _ml48_batch(plugin: FakePlugin, *, data_path: str) -> Ml48DairyBatchResp:
    """Fake batch response for ml48: XAI por ciclo, con el ciclo 2 con xai_error (error parcial)."""
    _ = plugin, data_path
    rows = []
    for cid in (1, 2, 3):
        failed = cid == 2
        rows.append(
            {
                "Cycle_ID": cid,
                "Enfriador_Fouling": 0,
                "Valvula_Switch": 0,
                "Bomba_Leakage": 0,
                "Acumulador_Gas": 0,
                "Confianza_Fouling": 0.99,
                "Confianza_Valvula": 0.98,
                "Confianza_Bomba": 0.97,
                "Confianza_Acumulador": 0.96,
                "model_name": "ml48-dairy-dnsl-critical-point-detection",
                "xai_result": None if failed else _ml48_xai_result("Normal"),
                "xai_error": "boom" if failed else None,
            }
        )
    return Ml48DairyBatchResp(
        model_id="ml48-dairy-dnsl-critical-point-detection", predictions=rows, output_path=None
    )


def _ml48_train(plugin: FakePlugin, *, data_path: str) -> Ml48DairyTrainResp:
    """Fake calibration response for ml48 (same procedure and figures as ml47's fine_tune)."""
    _ = plugin, data_path
    return Ml48DairyTrainResp(
        detail=(
            "Calibración a planta de las 4 cabezas del modelo servido "
            "(procedimiento fine_tune del equipo de IA)."
        ),
        mode="fine_tune",
        exact_match=0.96,
        accuracy=0.99,
        precision_macro=0.9792,
        recall_macro=0.9929,
        f1_macro=0.9852,
        n_train=231,
        n_val=50,
        n_test=50,
        epochs_run=14,
        training_time_s=5.1,
        mlflow_run_id="run-test-123",
        upload_warning=None,
    )


def _ml40_meat_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml40MeatInlineResp:
    """Fake inline prediction response for the ml40 refrigeration/aeration fault diagnosis."""
    _ = plugin, features, model_key, threshold
    return Ml40MeatInlineResp(
        model_id="ml40-meat-refrigeration-aeration-fault-diagnosis",
        system="aireado",
        run_id=0,
        prediction="NORMAL",
        confidence=0.9987,
        n_rows_used=100,
        model_health="ESTABLE",
        model_name="ml40-meat-refrigeration-aeration-fault-diagnosis",
        xai_feature_values={"prediction": "NORMAL", "confidence": 0.9987, "n_rows": 100},
    )


def _ml40_meat_batch(plugin: FakePlugin, *, data_path: str) -> Ml40MeatBatchResp:
    """Fake batch prediction response for the ml40 refrigeration/aeration fault diagnosis plugin."""
    _ = plugin, data_path
    return Ml40MeatBatchResp(
        model_id="ml40-meat-refrigeration-aeration-fault-diagnosis",
        system="refrigeracion",
        predictions=[
            {"run_id": 1, "prediction": "NORMAL", "confidence": 0.9539, "fault_id": 0},
        ],
        n_runs=1,
        avg_confidence=0.9539,
        model_health="ESTABLE",
        output_path=None,
    )


def _ml40_meat_train(plugin: FakePlugin, *, data_path: str) -> Ml40MeatTrainResp:
    """Fake retraining response for the ml40 refrigeration/aeration fault diagnosis plugin."""
    _ = plugin, data_path
    return Ml40MeatTrainResp(
        detail="Reentrenamiento completado para el sistema aireado con el procedimiento original.",
        system="aireado",
        n_samples=24000,
        n_runs_train=240,
        n_runs_test=60,
        accuracy=1.0,
        f1_macro=1.0,
        precision_macro=1.0,
        recall_macro=1.0,
        upload_warning=None,
    )


def _ml45_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml45InlineResp:
    """Fake inline response for the m45 grain-dryer PCC detection model.

    predicted_anomaly_class/Probabilidad de anomalia/Umbral de detección de anomalias/
    Margen respecto al umbral are intentionally absent — modelo 43-44-45 audit, point 2:
    they duplicated (or were trivially derivable from) predicted_anomaly_label/
    anomaly_probability/decision_threshold and were dropped from the real contract in
    postprocessing.py::explain_window / predict_dto.py.
    """
    _ = plugin, features, model_key, threshold
    return Ml45InlineResp(
        model_id="ml45-cereals-dnsl-critical-point-detection",
        window_index=1,
        timestamp_init="2029-04-15 00:00:00",
        timestamp_end="2029-04-15 03:59:00",
        predicted_anomaly_label="No Fallo",
        anomaly_probability=0.43,
        decision_threshold=0.73,
        **{
            "Estado interpretativo": "Vigilancia",
            "Evidencia": (
                "No se identifica un perfil catalogado de criticidad, "
                "pero hay indicios de anomalia."
            ),
            "Recomendacion": "Se recomienda vigilancia reforzada y seguimiento.",
        },
    )


def _ml45_batch(plugin: FakePlugin, *, data_path: str) -> Ml45BatchResp:
    """Fake batch response for the m45 grain-dryer PCC detection model (see _ml45_inline)."""
    _ = plugin, data_path
    return Ml45BatchResp(
        model_id="ml45-cereals-dnsl-critical-point-detection",
        predictions=[
            {
                "window_index": 1,
                "cycle_id": 2400,
                "timestamp_init": "2029-04-15 00:00:00",
                "timestamp_end": "2029-04-15 03:59:00",
                "predicted_anomaly_label": "No Fallo",
                "anomaly_probability": 0.43,
                "decision_threshold": 0.73,
                "Estado interpretativo": "Vigilancia",
                "Evidencia": (
                    "No se identifica un perfil catalogado de criticidad, "
                    "pero hay indicios de anomalia."
                ),
                "Recomendacion": "Se recomienda vigilancia reforzada y seguimiento.",
            }
        ],
        output_path=None,
    )


def _ml45_train(plugin: FakePlugin, *, data_path: str) -> Ml45TrainResp:
    """Fake fine-tuning response for the m45 grain-dryer PCC detection model.

    n_windows is now the train-split size and n_eval_windows the held-out split evaluated
    on (modelo 43-44-45 audit, point 6) — previously a single n_windows covered both,
    because metrics used to be computed on the same data the model fine-tuned on.
    """
    _ = plugin, data_path
    return Ml45TrainResp(
        detail="Entrenamiento completado",
        accuracy=0.92, fallo_auc=0.91, fallo_precision=0.88, fallo_recall=0.84,
        macro_f1=0.85, macro_recall=0.86, decision_threshold=0.42,
        n_windows_train=32, n_windows_val=6, n_windows_test=8, n_windows_total=46,
        split_train_pct=66.7, split_val_pct=13.3, split_test_pct=20.0,
        n_epochs=30,
        mlflow_run_id="fake-m45-run-id", upload_warning=None,
    )


def _ml28_meat_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml28MeatInlineResp:
    """Fake inline response for the ml28 meat raw-material procurement rules engine."""
    _ = plugin, features, model_key, threshold
    return Ml28MeatInlineResp(
        model_id="ml28-meat-neuroevolutionary-raw-materials-prediction",
        date="2025-01-26",
        raw_material_id="RM_BEEF_TRIM_A",
        destination_profile="cooked_standard_line",
        current_inventory_tons=36.0,
        expected_requirement_tons=24.0,
        lead_time_days=6.0,
        safety_coverage_days=11.0,
        expected_yield_rate=0.88,
        expected_waste_rate=0.02,
        unit_purchase_cost=3.88,
        shelf_life_days=28,
        purchase_trigger_proba=0.8588,
        purchase_trigger_flag=1,
        recommended_action="BUY",
        quantity_optimizer_recommendation_tons=29.817,
        order_quantity_tons=29.817,
        decision_reason=(
            "Projected stock after lead time is below safety stock. "
            "Purchase triggered and quantity optimized under current policy."
        ),
        projected_stock_after_lead_time_tons=15.429,
        safety_stock_tons=37.714,
        coverage_gap_tons=22.286,
        risk_level="HIGH",
        baseline_order_quantity_tons=40.75,
        delta_order_vs_baseline_tons=-10.933,
        excess_tons=41.337,
        stockout_tons=0.0,
    )


def _ml28_meat_batch(plugin: FakePlugin, *, data_path: str) -> Ml28MeatBatchResp:
    """Fake batch response for the ml28 meat raw-material procurement rules engine."""
    _ = plugin, data_path
    return Ml28MeatBatchResp(
        model_id="ml28-meat-neuroevolutionary-raw-materials-prediction",
        predictions=[
            {
                "date": "2025-01-05",
                "raw_material_id": "RM_BEEF_TRIM_A",
                "destination_profile": "cooked_standard_line",
                "current_inventory_tons": 58.0,
                "expected_requirement_tons": 22.0,
                "lead_time_days": 5.0,
                "safety_coverage_days": 10.0,
                "expected_yield_rate": 0.89,
                "expected_waste_rate": 0.02,
                "unit_purchase_cost": 3.80,
                "shelf_life_days": 28,
                "purchase_trigger_proba": 0.2658,
                "purchase_trigger_flag": 0,
                "recommended_action": "DO_NOT_BUY",
                "quantity_optimizer_recommendation_tons": 0.0,
                "order_quantity_tons": 0.0,
                "decision_reason": "Coverage remains above safety threshold; purchase blocked.",
                "projected_stock_after_lead_time_tons": 42.286,
                "safety_stock_tons": 31.429,
                "coverage_gap_tons": 0.0,
                "risk_level": "LOW",
                "baseline_order_quantity_tons": 3.767,
                "delta_order_vs_baseline_tons": -3.767,
                "excess_tons": 35.56,
                "stockout_tons": 0.0,
            }
        ],
        summary={
            "row_count": 1,
            "triggered_orders": 0,
            "aggregate_excess_reduction_pct": 20.959,
            "stockout_guardrail_pass": True,
        },
        output_path=None,
    )


def _ml3_wine_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml3WineInlineResp:
    """Fake inline response for the ml3 wine disease/pest Deep Ensemble plugin."""
    _ = plugin, features, model_key, threshold
    return Ml3WineInlineResp(
        model_id="ml3-wine-disease-pest-forecast",
        id_serie=552,
        fecha_evaluacion="2021-06-18 00:00:00",
        diagnostico_ia="ALTICA",
        confianza_clasificacion=0.960752,
        grado_severidad=0.758976,
        tratamiento_recomendado=(
            "Químico: Generalmente controlado por tratamientos para Lobesia. "
            "Específicos: Lambda cihalotrin y clorpirifos."
        ),
        probabilidades_clases={
            "ALTICA": 0.960752, "BLACK_ROT": 0.0, "BOTRYTIS": 0.0, "EMPOASCA": 0.0,
            "ERINOSIS": 0.0, "ESCA": 0.0, "HEALTHY": 0.0, "LOBESIA": 0.0,
            "MILDIU": 0.0, "OIDIO": 0.039248, "RED_MITE": 0.0,
        },
        model_name="ml3-wine-disease-pest-forecast",
        xai_feature_values={"Temp_Amb_C": 16.6, "Hum_Rel_Pct": 91.0},
    )


def _ml3_wine_batch(plugin: FakePlugin, *, data_path: str) -> Ml3WineBatchResp:
    """Fake batch response for the ml3 wine disease/pest Deep Ensemble plugin."""
    _ = plugin, data_path
    return Ml3WineBatchResp(
        model_id="ml3-wine-disease-pest-forecast",
        predictions=[
            {
                "id_serie": 552,
                "fecha_evaluacion": "2021-06-18 00:00:00",
                "diagnostico_ia": "ALTICA",
                "confianza_clasificacion": 0.960752,
                "grado_severidad": 0.758976,
                "tratamiento_recomendado": "Diagnóstico: Planta sana.",
            }
        ],
        output_path=None,
    )


def _ml3_wine_train(plugin: FakePlugin, *, data_path: str) -> Ml3WineTrainResp:
    """Fake retraining response for the ml3 wine disease/pest Deep Ensemble plugin."""
    _ = plugin, data_path
    return Ml3WineTrainResp(
        detail="Reentrenamiento completo del Deep Ensemble (LSTM + CNN + BiGRU) desde cero.",
        n_windows_train=100000,
        n_windows_val=21400,
        n_windows_test=21400,
        epochs_executed=50,
        accuracy=0.7052,
        precision_macro=0.7494,
        recall_macro=0.7198,
        f1_macro=0.7259,
        f1_weighted=0.7055,
        mae=0.0610,
        mse=0.00876,
        r2=0.8903,
        upload_warning=None,
    )


def _ml43_cereals_inline(plugin: FakePlugin, *, features: dict, model_key, threshold):
    """ml43-cereals-dnsl-anomaly-fault-detection has no inline mode.

    Mirrors the real plugin's rejection.

    Unreachable in practice: PredictRequest only accepts mode="batch", so a real
    request with mode="inline" is rejected by Pydantic before FakePlugin.predict_inline
    (and this factory) would ever run. Kept so FAKE_FACTORIES stays a uniform
    (inline_factory, batch_factory) tuple like every other model.
    """
    raise InsufficientSensorWindowError(
        "ml43-cereals-dnsl-anomaly-fault-detection no soporta predicción inline "
        "(una sola lectura). "
        "Usa el modo batch con un CSV de al menos 180 registros consecutivos."
    )


def _ml43_cereals_batch(plugin: FakePlugin, *, data_path: str) -> Ml43CerealsBatchResp:
    """Fake batch prediction response for the ml43-cereals-dnsl-anomaly-fault-detection plugin.

    predicted_anomaly_label/xai_result reflect the real post-Feedback-3 backend shape:
    Spanish label ("No Fallo", not "No Failure") and a populated XAI report even for a
    non-anomalous window (XAI now runs for every window, not only Failure ones)."""
    _ = plugin, data_path
    return Ml43CerealsBatchResp(
        model_id="ml43-cereals-dnsl-anomaly-fault-detection",
        predictions=[
            {
                "window_index": 1,
                "cycle_id": "cycle_001",
                "timestamp_init": "2026-01-11 08:00:00",
                "timestamp_end": "2026-01-11 08:02:59",
                "predicted_anomaly_label": "No Fallo",
                "anomaly_probability": 0.0512,
                "decision_threshold": 0.41,
                "xai_feature_values": {"temp_zona1": 80.0, "temp_zona2": 82.0},
                "xai_result": {
                    "Estado_del_sistema": {
                        "Estado_interpretativo": "Normal",
                        "Probabilidad_anomalia": 0.0512,
                    },
                    "Mensaje_operativo": [
                        "No se requieren acciones correctivas.",
                        "Mantener monitorización ordinaria.",
                    ],
                },
                "xai_error": None,
            }
        ],
        output_path=None,
        warning=None,
    )


def _ml43_cereals_train(plugin: FakePlugin, *, data_path: str) -> Ml43CerealsTrainResp:
    """Fake training response for the ml43-cereals-dnsl-anomaly-fault-detection plugin."""
    _ = plugin, data_path
    return Ml43CerealsTrainResp(
        detail="Entrenamiento completado",
        accuracy=0.92,
        fallo_auc=0.95,
        fallo_precision=0.88,
        fallo_recall=0.75,
        macro_f1=0.74,
        macro_recall=0.76,
        decision_threshold=0.41,
        n_windows_train=700,
        n_windows_val=150,
        n_windows_test=150,
        n_windows_total=1000,
        split_train_pct=66.7,
        split_val_pct=13.3,
        split_test_pct=20.0,
        upload_warning=None,
    )


def _ml9_cereals_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml9CerealsInlineResp:
    """Fake inline prediction response for the ml9 cereal infestation sequence classifier."""
    _ = plugin, model_key
    confidence = 0.9982911
    return Ml9CerealsInlineResp(
        model_id="ml9-cereals-infestation-sequence-classifier",
        sample_id="S_0_0061",
        window_index=4,
        timestamp_start="2026-01-03T00:00:00",
        timestamp_end="2026-01-04T23:00:00",
        pred_class=0,
        pred_label="sano",
        proba_sano=confidence,
        proba_insectos=0.0016914126,
        proba_moho_critico=0.0000174922,
        confidence=confidence,
        low_confidence=bool(threshold is not None and confidence < threshold),
        n_rows_used=len(features.get("rows", [])),
        n_windows_available=37,
        y_true=None,
        model_name="ml9-cereals-infestation-sequence-classifier",
        xai_feature_values={"proba_sano": confidence, "confidence": confidence, "window_size": 48},
    )


def _ml9_cereals_batch(plugin: FakePlugin, *, data_path: str) -> Ml9CerealsBatchResp:
    """Fake batch prediction response for the ml9 cereal infestation sequence classifier."""
    _ = plugin, data_path
    return Ml9CerealsBatchResp(
        model_id="ml9-cereals-infestation-sequence-classifier",
        n_windows=37,
        n_series=1,
        predictions=[
            {
                "sample_id": "S_0_0061",
                "window_index": 4,
                "timestamp_start": "2026-01-03T00:00:00",
                "timestamp_end": "2026-01-04T23:00:00",
                "pred_class": 0,
                "pred_label": "sano",
                "proba_sano": 0.9982911,
                "proba_insectos": 0.0016914126,
                "proba_moho_critico": 0.0000174922,
                "confidence": 0.9982911,
            }
        ],
        class_distribution={"sano": 37, "insectos": 0, "moho_critico": 0},
        evaluated_metrics=None,
        output_path=None,
    )


def _ml9_cereals_train(plugin: FakePlugin, *, data_path: str) -> Ml9CerealsTrainResp:
    """Fake fine-tuning response for the ml9 cereal infestation sequence classifier."""
    _ = plugin, data_path
    return Ml9CerealsTrainResp(
        detail="Fine-tuning completado sobre el checkpoint servido (GRU).",
        n_series_train=195, n_series_validation=45, n_series_test=60,
        n_windows_train=7215, n_windows_validation=1665, n_windows_test=2220,
        epochs_run=7,
        accuracy=0.9414, balanced_accuracy=0.9452, f1_macro=0.9436,
        precision_macro=0.9422, recall_macro=0.9452, log_loss=0.1830,
        validation_f1_macro=0.9543,
        baseline_f1_macro=0.9436,
        artifact_path="runs:/run-test-123/model/user_final_winner.pt",
        upload_warning=None,
    )


def _ml21_inline(
    plugin: FakePlugin, *, features: dict, model_key, threshold
) -> Ml21CerealsInlineResp:
    """Fake inline response for the ml21 ESP-CEREAL spatial cereal price model."""
    _ = plugin, features, model_key, threshold
    return Ml21CerealsInlineResp(
        model_id="ml21-cereals-price-spatial",
        province="Burgos",
        cereal="trigo",
        month="2024-01",
        geo_risk=False,
        timing_label="SEGUIMIENTO ACTIVO",
        causal_drivers=[
            "Trigo Internacional (al alza, z=1.23)",
            "EUR/USD (a la baja, z=0.87)",
            "Precipitacion (al alza, z=0.65)",
        ],
        card_text="FICHA DE DECISION DATAGIA v1.1\n...",
        predictions={
            "H1": {
                "horizon": 1,
                "signal": "NEUTRAL/ESPERA",
                "confidence": 55.0,
                "expected_return": 0.012,
                "prob_up": 0.55,
            },
            "H2": {
                "horizon": 2,
                "signal": "ALCISTA",
                "confidence": 68.0,
                "expected_return": 0.025,
                "prob_up": 0.68,
            },
            "H3": {
                "horizon": 3,
                "signal": "NEUTRAL/ESPERA",
                "confidence": 52.0,
                "expected_return": 0.008,
                "prob_up": 0.52,
            },
        },
        model_version="1.0.0",
        xai_feature_values={"corn_intl_eur_lag_1": 185.0, "wheat_intl_eur_lag_1": 210.0},
    )


def _ml21_batch(plugin: FakePlugin, *, data_path: str) -> Ml21CerealsBatchResp:
    """Fake batch response for the ml21 ESP-CEREAL spatial cereal price model."""
    _ = plugin, data_path
    return Ml21CerealsBatchResp(
        model_id="ml21-cereals-price-spatial",
        predictions=[
            {
                "row": 0,
                "provincia": "Burgos",
                "cereal_predominante": "trigo",
                "ret_h1": 0.012,
                "ret_h2": 0.025,
                "ret_h3": 0.008,
                "prob_up_h1": 0.55,
                "prob_up_h2": 0.68,
                "prob_up_h3": 0.52,
                "signal_h1": "NEUTRAL/ESPERA",
                "signal_h2": "ALCISTA",
                "signal_h3": "NEUTRAL/ESPERA",
                "confidence_h1": 55.0,
                "confidence_h2": 68.0,
                "confidence_h3": 52.0,
            }
        ],
        output_path=None,
    )


def _ml21_train(plugin: FakePlugin, *, data_path: str) -> Ml21CerealsTrainResp:
    """Fake training response for the ml21 ESP-CEREAL spatial cereal price model."""
    _ = plugin, data_path
    return Ml21CerealsTrainResp(
        detail="Training completado — 6 modelos entrenados (3H × reg+clf)",
        mae_h1=0.0508, mae_h2=0.0674, mae_h3=0.1012,
        pearson_h1=0.3785, pearson_h2=0.2653, pearson_h3=0.2093,
        da_h1=0.5591, da_h2=0.5656, da_h3=0.6250,
        auc_h1=0.7116, auc_h2=0.7441, auc_h3=0.7523,
        n_train=1500, n_test=500,
        upload_warning=None,
    )


def _ml16_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml16InlineResp:
    """Fake inline response for the ml16 meat raw-material price alert model."""
    _ = plugin, model_key, threshold
    return Ml16InlineResp(
        model_id="ml16-meat-raw-material-price-alert",
        fecha="2024-12-01",
        target_animales_pred=1,
        target_animales_proba=0.9339,
        target_animales_proba_low=0.7613,
        target_animales_proba_high=0.9453,
        target_insumos_pred=1,
        target_insumos_proba=0.3345,
        target_insumos_proba_low=0.2865,
        target_insumos_proba_high=0.3879,
        n_rows_used=len(features.get("rows", [])),
        n_predictions_available=47,
        model_name="ml16-meat-raw-material-price-alert",
        xai_feature_values={"target_animales_proba": 0.9339, "target_insumos_proba": 0.3345},
    )


def _ml16_batch(plugin: FakePlugin, *, data_path: str) -> Ml16BatchResp:
    """Fake batch response for the ml16 meat raw-material price alert model."""
    _ = plugin, data_path
    return Ml16BatchResp(
        model_id="ml16-meat-raw-material-price-alert",
        predictions=[{
            "fecha": "2024-01-01",
            "target_animales_pred": 0, "target_animales_proba": 0.2503,
            "target_animales_proba_low": 0.16, "target_animales_proba_high": 0.6625,
            "target_insumos_pred": 1, "target_insumos_proba": 0.3581,
            "target_insumos_proba_low": 0.3351, "target_insumos_proba_high": 0.3982,
        }],
        n_predictions=1,
        output_path=None,
    )


def _ml16_train(plugin: FakePlugin, *, data_path: str) -> Ml16TrainResp:
    """Fake retraining response for the ml16 meat raw-material price alert model."""
    _ = plugin, data_path
    return Ml16TrainResp(
        detail="Reentrenamiento completado (XGBoost + LogisticRegression, procedimiento original).",
        n_train_rows=35,
        n_test_rows=12,
        target_animales_threshold=0.48,
        target_animales_accuracy=0.833,
        target_animales_precision=0.833,
        target_animales_recall=0.833,
        target_animales_f1=0.833,
        target_animales_auc=0.917,
        target_insumos_threshold=0.30,
        target_insumos_accuracy=0.667,
        target_insumos_precision=0.429,
        target_insumos_recall=1.0,
        target_insumos_f1=0.6,
        target_insumos_auc=0.741,
        upload_warning=None,
    )


def _ml14_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml14InlineResp:
    """Fake inline response for the ml14 GRU wine phytosanitary price forecast model."""
    _ = plugin, model_key, threshold
    return Ml14InlineResp(
        model_id="ml14-wine-phyto-price-forecast",
        predicted_price=121.394124,
        current_price=125.035925,
        drift_baseline=117.656436,
        horizon_weeks=16,
        last_observed_date="2025-10-26",
        prediction_date="2026-02-15",
        model_used="GRU",
        gap_warning=None,
        n_rows_used=len(features.get("rows", [])),
        xai_feature_values={"PROTECCION_FITO": 125.035925},
    )


def _ml14_batch(plugin: FakePlugin, *, data_path: str) -> Ml14BatchResp:
    """Fake batch response for the ml14 GRU wine phytosanitary price forecast model."""
    _ = plugin, data_path
    return Ml14BatchResp(
        model_id="ml14-wine-phyto-price-forecast",
        predictions=[
            {
                "predicted_price": 121.394124,
                "current_price": 125.035925,
                "drift_baseline": 117.656436,
                "horizon_weeks": 16,
                "last_observed_date": "2025-10-26",
                "prediction_date": "2026-02-15",
                "model_id": "ml14-wine-phyto-price-forecast",
                "model_used": "GRU",
            }
        ],
        n_predictions=1,
        output_path=None,
    )


def _ml15_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml15InlineResp:
    """Fake inline response for the ml15 national phytosanitary IPI (Ridge) forecast model."""
    _ = plugin, model_key, threshold
    return Ml15InlineResp(
        model_id="ml15-wine-ipi-price-forecast",
        origin_date=features.get("date", "2025-01-01"),
        target_date="2025-07-01",
        horizon=6,
        y_pred=125.4807,
        y_anchor=float(features.get("ipi_national_current", 123.85)),
        model_name="Ridge",
        xai_feature_values={
            "ipi_national_current": float(
                features.get("ipi_national_current", 123.85)
            )
        },
    )


def _ml15_batch(plugin: FakePlugin, *, data_path: str) -> Ml15BatchResp:
    """Fake batch response for the ml15 national phytosanitary IPI (Ridge) forecast model."""
    _ = plugin, data_path
    return Ml15BatchResp(
        model_id="ml15-wine-ipi-price-forecast",
        predictions=[
            {
                "row": 0,
                "origin_date": "2025-01-01",
                "target_date": "2025-07-01",
                "horizon": 6,
                "y_pred": 125.4807,
                "y_anchor": 123.85,
                "model_id": "ml15-wine-ipi-price-forecast",
            }
        ],
        n_predictions=1,
        output_path=None,
    )


def _ml15_train(plugin: FakePlugin, *, data_path: str) -> Ml15TrainResp:
    """Fake retraining response for the ml15 national phytosanitary IPI (Ridge) forecast model."""
    _ = plugin, data_path
    return Ml15TrainResp(
        detail="Reentrenamiento completado (Ridge, procedimiento original).",
        n_train_rows=85,
        n_test_rows=8,
        train_end_date="2023-12-01",
        test_start_date="2025-01-01",
        test_end_date="2026-01-01",
        training_time_s=0.05,
        rmse=1.0396,
        mae=0.9440,
        mape_pct=0.7377,
        r2=0.1751,
        mda_pct=100.0,
        upload_warning=None,
    )


def _ml13_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml13InlineResp:
    """Fake inline response for the ml13 wine price fluctuation (LogReg price-rise alert) model."""
    _ = plugin, model_key
    decision_threshold = 0.5 if threshold is None else threshold
    proba = 0.6123
    return Ml13InlineResp(
        model_id="ml13-wine-price-fluctuation-prediction",
        fecha="2025-10-27",
        campaign="2025/2026",
        week=44,
        price=47.88,
        pred_proba_up=proba,
        alerta_subida=int(proba >= decision_threshold),
        decision_threshold=decision_threshold,
        horizon_weeks=4,
        return_threshold=0.025,
        n_rows_used=len(features.get("rows", [])),
        n_predictions_available=1,
        model_name="ml13-wine-price-fluctuation-prediction",
        model_type="logreg",
        xai_feature_values={
            "logret": 0.0273, "distsma12": 0.0457, "rsi14": 57.31,
            "bollingerpos": 0.8455, "weeksin": -0.8230, "weekcos": 0.5681,
        },
    )


def _ml13_batch(plugin: FakePlugin, *, data_path: str) -> Ml13BatchResp:
    """Fake batch response for the ml13 wine price fluctuation model."""
    _ = plugin, data_path
    return Ml13BatchResp(
        model_id="ml13-wine-price-fluctuation-prediction",
        model_type="logreg",
        predictions=[
            {"fecha": "2022-08-08", "campaign": "2022/2023", "week": 32, "price": 37.1,
             "logret": None, "distsma12": None, "rsi14": None, "bollingerpos": None,
             "weeksin": None, "weekcos": None, "pred_proba_up": None},
            {"fecha": "2025-10-27", "campaign": "2025/2026", "week": 44, "price": 47.88,
             "logret": 0.0273, "distsma12": 0.0457, "rsi14": 57.31, "bollingerpos": 0.8455,
             "weeksin": -0.8230, "weekcos": 0.5681, "pred_proba_up": 0.6123},
        ],
        n_rows=2,
        n_predictions=1,
        decision_threshold=0.5,
        output_path=None,
    )


def _ml13_train(plugin: FakePlugin, *, data_path: str) -> Ml13TrainResp:
    """Fake retraining response for the ml13 wine price fluctuation model."""
    _ = plugin, data_path
    return Ml13TrainResp(
        detail="Reentrenamiento completado (procedimiento original; modelo seleccionado: logreg).",
        best_model_type="logreg",
        n_trainval_rows=126,
        n_test_rows=24,
        test_period="2025-05-19..2025-10-27",
        auc=0.8438,
        accuracy=0.542,
        f1=0.593,
        precision=0.421,
        recall=1.0,
        cv_logreg_auc_mean=0.6564,
        cv_logreg_auc_std=0.2704,
        cv_logreg_f1_mean=0.171,
        cv_xgboost_auc_mean=0.4328,
        cv_xgboost_auc_std=0.0685,
        cv_xgboost_f1_mean=0.2,
        smart_score_logreg=0.3796,
        smart_score_xgboost=0.3251,
        upload_warning=None,
    )


def _ml18_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml18InlineResp:
    """Fake inline response for the ml18 GRU meat spatial price forecast model."""
    _ = plugin, model_key, threshold
    rows = features.get("rows", [])
    ccaa = rows[0].get("CCAA", "MADRID") if rows else "MADRID"
    producto = rows[0].get("Producto", "CARNE POLLO") if rows else "CARNE POLLO"
    preds = [
        {"CCAA": ccaa, "Producto": producto, "Fecha": "2022-01-01", "predicted_price": 4.542946}
    ]
    return Ml18InlineResp(
        model_id="ml18-meat-spatial-price-forecast",
        predictions=preds,
        n_predictions=len(preds),
    )


def _ml18_batch(plugin: FakePlugin, *, data_path: str) -> Ml18BatchResp:
    """Fake batch response for the ml18 GRU meat spatial price forecast model."""
    _ = plugin, data_path
    preds = [
        {
            "CCAA": "ANDALUCIA",
            "Producto": "CARNE POLLO",
            "Fecha": "2022-01-01",
            "predicted_price": 4.542946,
        }
    ]
    return Ml18BatchResp(
        model_id="ml18-meat-spatial-price-forecast",
        predictions=preds,
        n_predictions=len(preds),
        output_path=None,
    )


_ML24_ROW = {
    "anchor_product": "TOTAL LECHE LIQUIDA",
    "context_products": "",
    "feature_period": "2026-06",
    "feature_period_dt": "2026-06-01",
    "period": "2026-07",
    "period_dt": "2026-07-01",
    "ccaa": "CASTILLA Y LEON",
    "ccaa_code": "CYL",
    "model_id": "spatial_price_model",
    "model_name": "spatial_price_model",
    "horizon_months": 1,
    "y_pred": 0.88,
    "y_baseline_calibrated": 0.95,
    "y_persist_1": 0.95,
    "y_persist_12": 0.95,
    "selected_anchor_features": "",
    "selected_context_features": "",
    "selected_exog": "exog__milk_mom_1w_lag_1",
}
_ML24_FRESHNESS = {"main_source_last_period": "2026-06", "main_source_lag_months": 4,
                   "exog_last_period": "2026-09", "exog_lag_months": 1}


def _ml24_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml24InlineResp:
    """Fake inline response for the ml24 dairy spatial price forecast (one row per horizon)."""
    _ = plugin, model_key, threshold
    rows = [{**_ML24_ROW, "horizon_months": h} for h in (features.get("horizons") or [1, 3, 6])]
    return Ml24InlineResp(model_id="ml24-dairy-spatial-price-forecast", predictions=rows,
                          n_predictions=len(rows), data_freshness=_ML24_FRESHNESS, warnings=[])


def _ml24_batch(plugin: FakePlugin, *, data_path: str) -> Ml24BatchResp:
    """Fake batch response for the ml24 dairy spatial price forecast."""
    _ = plugin, data_path
    rows = [{**_ML24_ROW, "horizon_months": h} for h in (1, 3, 6)]
    return Ml24BatchResp(model_id="ml24-dairy-spatial-price-forecast", predictions=rows,
                         n_predictions=len(rows), data_freshness=_ML24_FRESHNESS, warnings=[],
                         output_path=None)


_ML22_PRED = {"4w": 45.15, "12w": 45.03, "26w": 43.23}   # memoria Tabla 18 (as_of 2026-10-05)
_ML22_STATUS = [{"fuente": "Leche cruda ES (MMO, mensual)", "ultimo_dato": "2026-08",
                 "desfase": "0 mes(es)", "desactualizada": False}]


def _ml22_rows(horizons) -> list[dict]:
    """Fake ml22 rows (one per horizon) with the values of the memoria's Tabla 18."""
    return [{"fecha_referencia": "2026-10-03", "horizonte": h, "precio_publicado_actual": 45.05,
             "mes_precio_actual": "2026-08", "prediccion": _ML22_PRED[h]} for h in horizons]


def _ml22_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml22InlineResp:
    """Fake inline response for the ml22 raw milk price forecast."""
    _ = plugin, model_key, threshold
    rows = _ml22_rows(features.get("horizons") or list(_ML22_PRED))
    return Ml22InlineResp(model_id="ml22-dairy-raw-milk-price-forecast", predictions=rows,
                          n_predictions=len(rows), source_status=_ML22_STATUS, warnings=[])


def _ml22_batch(plugin: FakePlugin, *, data_path: str) -> Ml22BatchResp:
    """Fake batch response for the ml22 raw milk price forecast."""
    _ = plugin, data_path
    rows = _ml22_rows(list(_ML22_PRED))
    return Ml22BatchResp(model_id="ml22-dairy-raw-milk-price-forecast", predictions=rows,
                         n_predictions=len(rows), source_status=_ML22_STATUS, warnings=[],
                         output_path=None)


def _ml19_horizons() -> list[Ml19Horizon]:
    """Shared fake multi-horizon payload for ml19 inline/batch fakes."""
    return [
        Ml19Horizon(
            horizon=1,
            predicted_for="2020-02",
            reg=Ml19Reg(model_name="Ridge", pred=1.024653, signal=1, signal_str="LONG"),
            clf=Ml19Clf(
                model_name="LogReg", prob_up=0.545627, pred_class=1, signal=1, signal_str="LONG"
            ),
            ensemble_signal=1,
            ensemble_str="LONG",
            confidence="ALTA",
        ),
    ]


def _ml19_inline(plugin: FakePlugin, *, features: dict, model_key, threshold) -> Ml19InlineResp:
    """Fake inline response for the ml19 cereals cost forecast model."""
    _ = plugin, model_key, threshold
    date_label = (features or {}).get("date") or "2020-01"
    return Ml19InlineResp(
        model_id="ml19-cereals-cost-forecast",
        date_label=date_label,
        mapa_month_used="2019-10",
        train_cutoff="2019-12-31",
        horizons=_ml19_horizons(),
    )


def _ml19_batch(plugin: FakePlugin, *, data_path: str) -> Ml19BatchResp:
    """Fake batch response for the ml19 cereals cost forecast model."""
    _ = plugin, data_path
    preds = [
        Ml19BatchPred(
            date_requested="2020-01", date_label="2020-01",
            mapa_month_used="2019-10", horizons=_ml19_horizons(),
        )
    ]
    return Ml19BatchResp(
        model_id="ml19-cereals-cost-forecast",
        train_cutoff="2019-12-31",
        predictions=preds,
        n_rows=len(preds),
        n_predictions=len(preds),
        output_path=None,
    )


FAKE_FACTORIES: dict[str, tuple[Callable, Callable]] = {
    "ml22-dairy-raw-milk-price-forecast": (_ml22_inline, _ml22_batch),
    "ml24-dairy-spatial-price-forecast": (_ml24_inline, _ml24_batch),
    "ml18-meat-spatial-price-forecast": (_ml18_inline, _ml18_batch),
    "ml19-cereals-cost-forecast": (_ml19_inline, _ml19_batch),
    "ml46-dairy-fouling-clog-detection": (_ml46_dairy_inline, _ml46_dairy_batch),
    "ml40-meat-refrigeration-aeration-fault-diagnosis": (_ml40_meat_inline, _ml40_meat_batch),
    "ml35-dairy-ann-cleaning-cost": (_ml35_dairy_inline, _ml35_dairy_batch),
    "ml34-dairy-pasteurization-energy-ga": (_ml34_dairy_inline, _ml34_dairy_batch),
    "ml37-wine-press-predictive-maintenance": (_ml37_wine_inline, _ml37_wine_batch),
    "ml36-dairy-dnl-co2-emissions-optimizer": (_ml36_dairy_inline, _ml36_dairy_batch),
    "ml17-meat-market-price-analysis": (_ml17_inline, _ml17_batch),
    "ml23-lactic-market-price-forecast": (_ml23_inline, _ml23_batch),
    "ml4-lactic-cnn-thermal-early-disease-detection": (_ml4_thermal_inline, _ml4_thermal_batch),
    "ml6-meat-poultry-disease-classification": (_ml6_poultry_inline, _ml6_poultry_batch),
    "ml31-cereals-residue-optimizer": (_ml31_residue_inline, _ml31_residue_batch),
    "ml33-cereals-reuse-strategy-optimizer": (_ml33_reuse_inline, _ml33_reuse_batch),
    "ml30-meat-traceability-detection": (_ml30_trace_inline, _ml30_trace_batch),
    "ml7-cereals-grain-pest-detection": (_ml7_grain_inline, _ml7_grain_batch),
    "ml1-wine-pest-disease-detection": (_ml1_inline, _ml1_batch),
    "ml2-fungal-cnn-disease-detection": (_ml2_fungal_inline, _ml2_fungal_batch),
    "ml25-wine-sulphites": (_ml25_wine_inline, _ml25_wine_batch),
    "ml10-dairy-disease-vector-detection": (_ml10_dairy_inline, _ml10_dairy_batch),
    "ml8-cereals-img-anomaly-detector": (_ml8_cereals_inline, _ml8_cereals_batch),
    "ml5-meat-cow-behaviour": (_ml5_cow_inline, _ml5_cow_batch),
    "ml47-dairy-dnsl-pasteurization-fault-detection": (_ml47_dairy_inline, _ml47_dairy_batch),
    "ml48-dairy-dnsl-critical-point-detection": (_ml48_inline, _ml48_batch),
    "ml45-cereals-dnsl-critical-point-detection": (_ml45_inline, _ml45_batch),
    "ml28-meat-neuroevolutionary-raw-materials-prediction": (_ml28_meat_inline, _ml28_meat_batch),
    "ml3-wine-disease-pest-forecast": (_ml3_wine_inline, _ml3_wine_batch),
    "ml43-cereals-dnsl-anomaly-fault-detection": (_ml43_cereals_inline, _ml43_cereals_batch),
    "ml41-meat-curing-machinery-acoustic-anomaly": (_ml41_inline, _ml41_batch),
    "ml14-wine-phyto-price-forecast": (_ml14_inline, _ml14_batch),
    "ml26-wine-sulfite-gru-pso-forecast": (_ml26_inline, _ml26_batch),
    "ml9-cereals-infestation-sequence-classifier": (_ml9_cereals_inline, _ml9_cereals_batch),
    "ml21-cereals-price-spatial": (_ml21_inline, _ml21_batch),
    "ml16-meat-raw-material-price-alert": (_ml16_inline, _ml16_batch),
    "ml15-wine-ipi-price-forecast": (_ml15_inline, _ml15_batch),
    "ml13-wine-price-fluctuation-prediction": (_ml13_inline, _ml13_batch),
    "ml38-wine-machinery-fault-detection": (_ml38_inline, _ml38_batch),
    "ml29-meat-raw-material-surplus-prediction": (_ml29_inline, _ml29_batch),
}


def _ml14_train(plugin: FakePlugin, *, data_path: str) -> Ml14TrainResp:
    """Fake train response for ml14 (GRU values of the delivered model_comparison.json)."""
    _ = plugin, data_path
    return Ml14TrainResp(
        detail="GRU reentrenada con el procedimiento del equipo de IA",
        mae=1.699,
        mae_std=0.0269,
        rmse=2.2873,
        rmse_std=0.0268,
        mape_pct=1.3933,
        mape_pct_std=0.017,
        r2=0.7108,
        r2_std=0.0068,
        direction_acc_pct=77.7,
        skill_score=0.6435,
        drift_rmse=2.5406,
        naive_rmse=3.8856,
        beats_drift=True,
        n_train=830,
        n_test=211,
        epochs_run_seed_42=60,
        n_seeds=3,
        training_time_s=20.0,
        mlflow_run_id="run-test-ml14",
        upload_warning=None,
    )


def _ml18_train(plugin: FakePlugin, *, data_path: str) -> Ml18TrainResp:
    """Fake train response for ml18 (values of the delivered metrics.json)."""
    _ = plugin, data_path
    return Ml18TrainResp(
        detail="GRU reentrenada desde cero con el procedimiento del equipo de IA",
        train_mae=0.749, train_rmse=1.5227, train_mape_pct=9.7449, train_r2=0.8492,
        val_mae=0.8487, val_rmse=1.7815, val_mape_pct=9.9685, val_r2=0.843,
        test_mae=1.0041, test_rmse=2.2113, test_mape_pct=9.9323, test_r2=0.8114,
        n_train=48768, n_val=11568, n_test=11600, epochs_run=17, best_epoch=9,
        training_time_s=150.0, mlflow_run_id="run-test-ml18", upload_warning=None,
    )


def _ml24_train(plugin: FakePlugin, *, data_path: str) -> Ml24TrainResp:
    """Fake train response for ml24 (test values of the delivered metrics.csv)."""
    _ = plugin, data_path

    def split(mae, smape, mae_b, smape_b, n):
        return {"mae": mae, "smape": smape, "mae_baseline": mae_b, "smape_baseline": smape_b,
                "accuracy_pct": 100 - smape, "n": n}

    def horizon(n_train, test, w1, alpha, n_features):
        return {
            "train": split(0.016, 2.3, 0.042, 6.1, n_train),
            "validation": split(0.0149, 2.13, 0.0159, 2.28, 204),
            "test": test,
            "baseline_w_persist_1": w1,
            "baseline_w_persist_12": 1 - w1,
            "ml_alpha": alpha,
            "n_features": n_features,
        }

    return Ml24TrainResp(
        detail=(
            "spatial_price_model reentrenado desde cero (h=1/3/6) "
            "con el procedimiento del equipo de IA"
        ),
        h1=horizon(3655, split(0.013005, 1.870961, 0.014319, 2.059862, 204), 0.5, 0.4, 34),
        h3=horizon(3621, split(0.013768, 1.979459, 0.014839, 2.132642, 204), 0.45, 0.65, 30),
        h6=horizon(3366, split(0.014242, 2.045819, 0.015036, 2.158799, 204), 0.5, 0.55, 34),
        validation_year=2019,
        test_year=2020,
        task_type="GPU",
        training_time_s=60.0,
        mlflow_run_id="run-test-ml24",
        upload_warning=None,
    )


def _ml22_train(plugin: FakePlugin, *, data_path: str) -> Ml22TrainResp:
    """Fake train response for ml22 (shape of a final-scheme retraining)."""
    _ = plugin, data_path

    def horizon(mae, naive, until):
        return {"val_internal_mae": mae, "val_internal_mae_persistence": naive,
                "component_mae": {"drnn": mae, "xgb": mae, "lgbm": mae, "catboost": mae},
                "ensemble_weights": {"drnn": 0.25, "xgb": 0.25, "lgbm": 0.25, "catboost": 0.25},
                "drnn_epochs": 40, "n_train_sub": 862, "n_val_internal": 215,
                "trained_until": until}

    return Ml22TrainResp(
        detail="milk_v15 reentrenado desde cero (4w/12w/26w, esquema final del equipo de IA)",
        h4w=horizon(0.7, 0.85, "2026-09-05"),
        h12w=horizon(1.7, 2.4, "2026-07-11"),
        h26w=horizon(4.0, 4.7, "2026-04-04"),
        n_weeks=1081, first_week="2006-01-21", last_week="2026-10-03", as_of="2026-10-05",
        training_time_s=300.0, mlflow_run_id="", upload_warning=None,
    )


def _ml19_train(plugin: FakePlugin, *, data_path: str) -> Ml19TrainResp:
    """Fake train response for ml19 (walk-forward metrics of the delivered selection)."""
    _ = plugin, data_path

    def horizon(h, reg, sharpe, clf, auc):
        return {
            "horizon": h,
            "reg": {
                "model_name": reg,
                "corr": 0.6,
                "dir_acc": 0.8,
                "sharpe": sharpe,
                "mae": 2.0,
                "rmse": 2.5,
                "r2": 0.3,
            },
            "clf": {
                "model_name": clf,
                "acc": 0.7,
                "f1": 0.7,
                "auc": auc,
                "brier": 0.2,
                "sharpe": 1.5,
            },
        }

    return Ml19TrainResp(
        detail="Reentrenamiento completado (pipeline oficial).",
        horizons=[
            horizon(1, "Ridge", 2.61, "LogReg", 0.802),
            horizon(2, "XGBoost", 1.66, "XGBoost", 0.778),
            horizon(3, "XGBoost", 2.71, "XGBoost", 0.842),
        ],
        n_features=48,
        lasso_alpha=0.5,
        train_end="2019-12-31",
        n_rows=234,
        data_start="2006-04-01",
        data_end="2025-09-01",
        training_time_s=70.0,
        mlflow_run_id="",
        upload_warning=None,
    )


TRAIN_FACTORIES: dict[str, Callable] = {
    "ml22-dairy-raw-milk-price-forecast": _ml22_train,
    "ml19-cereals-cost-forecast": _ml19_train,
    "ml24-dairy-spatial-price-forecast": _ml24_train,
    "ml14-wine-phyto-price-forecast": _ml14_train,
    "ml18-meat-spatial-price-forecast": _ml18_train,
    "ml5-meat-cow-behaviour": _ml5_cow_train,
    "ml48-dairy-dnsl-critical-point-detection": _ml48_train,
    "ml46-dairy-fouling-clog-detection": _ml46_dairy_train,
    "ml40-meat-refrigeration-aeration-fault-diagnosis": _ml40_meat_train,
    "ml35-dairy-ann-cleaning-cost": _ml35_dairy_train,
    "ml34-dairy-pasteurization-energy-ga": _ml34_dairy_train,
    "ml10-dairy-disease-vector-detection": _ml10_dairy_train,
    "ml47-dairy-dnsl-pasteurization-fault-detection": _ml47_dairy_train,
    "ml37-wine-press-predictive-maintenance": _ml37_wine_train,
    "ml36-dairy-dnl-co2-emissions-optimizer": _ml36_dairy_train,
    "ml8-cereals-img-anomaly-detector": _ml8_cereals_train,
    "ml30-meat-traceability-detection": _ml30_trace_train,
    "ml7-cereals-grain-pest-detection": _ml7_grain_train,
    "ml45-cereals-dnsl-critical-point-detection": _ml45_train,
    "ml3-wine-disease-pest-forecast": _ml3_wine_train,
    "ml43-cereals-dnsl-anomaly-fault-detection": _ml43_cereals_train,
    "ml41-meat-curing-machinery-acoustic-anomaly": _ml41_train,
    "ml26-wine-sulfite-gru-pso-forecast": _ml26_train,
    "ml9-cereals-infestation-sequence-classifier": _ml9_cereals_train,
    "ml21-cereals-price-spatial": _ml21_train,
    "ml16-meat-raw-material-price-alert": _ml16_train,
    "ml15-wine-ipi-price-forecast": _ml15_train,
    "ml17-meat-market-price-analysis": _ml17_train,
    "ml23-lactic-market-price-forecast": _ml23_train,
    "ml1-wine-pest-disease-detection": _ml1_train,
    "ml2-fungal-cnn-disease-detection": _ml2_fungal_train,
    "ml4-lactic-cnn-thermal-early-disease-detection": _ml4_thermal_train,
    "ml6-meat-poultry-disease-classification": _ml6_poultry_train,
    "ml13-wine-price-fluctuation-prediction": _ml13_train,
    "ml38-wine-machinery-fault-detection": _ml38_train,
    "ml29-meat-raw-material-surplus-prediction": _ml29_train,
}


# ── Test registry (avoids importing heavy plugin modules like cv2/torch) ───

TEST_REGISTRY: list[ModelEntry] = [
    ModelEntry(
        model_id="ml22-dairy-raw-milk-price-forecast",
        prefix="/models/ml22-dairy-raw-milk-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml22_Request,
        predict_response_type=Ml22_Response,
        extra_predict_exceptions=(Ml22SourceDataError, Ml22InsufficientHistoryError),
        train_request_type=Ml22_TrainReq,
        train_response_type=Ml22TrainResp,
    ),
    ModelEntry(
        model_id="ml24-dairy-spatial-price-forecast",
        prefix="/models/ml24-dairy-spatial-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml24_Request,
        predict_response_type=Ml24_Response,
        extra_predict_exceptions=(
            SeriesContractError,
            UnknownCcaaError,
            InsufficientPriceHistoryError,
        ),
        train_request_type=Ml24_TrainReq,
        train_response_type=Ml24TrainResp,
    ),
    ModelEntry(
        model_id="ml25-wine-sulphites",
        prefix="/models/ml25-wine-sulphites",
        version="1.3.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml25Wine_Request,
        predict_response_type=Ml25Wine_Response,
        extra_predict_exceptions=(NoValidSimulationPointError,),
        train_request_type=Ml25Wine_TrainReq,
        train_response_type=Ml25Wine_TrainResp,
    ),
    ModelEntry(
        model_id="ml3-wine-disease-pest-forecast",
        prefix="/models/ml3-wine-disease-pest-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml3Wine_Request,
        predict_response_type=Ml3Wine_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml3Wine_TrainReq,
        train_response_type=Ml3WineTrainResp,
    ),
    ModelEntry(
        model_id="ml10-dairy-disease-vector-detection",
        prefix="/models/ml10-dairy-disease-vector-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml10Dairy_Request,
        predict_response_type=Ml10Dairy_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml10Dairy_TrainReq,
        train_response_type=BaseTrainResponse,
    ),
    ModelEntry(
        model_id="ml8-cereals-img-anomaly-detector",
        prefix="/models/ml8-cereals-img-anomaly-detector",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml8Cereals_Request,
        predict_response_type=Ml8Cereals_Response,
        extra_predict_exceptions=(InvalidImageError,),
        train_request_type=Ml8Cereals_TrainReq,
        train_response_type=Ml8CerealsTrainResp,
    ),
    ModelEntry(
        model_id="ml5-meat-cow-behaviour",
        prefix="/models/ml5-meat-cow-behaviour",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml5Cow_Request,
        predict_response_type=Ml5Cow_Response,
        extra_predict_exceptions=(InvalidVideoError, InvalidImageError, InsufficientFramesError),
        train_request_type=Ml5Cow_TrainReq,
        train_response_type=BaseTrainResponse,
    ),
    ModelEntry(
        model_id="ml1-wine-pest-disease-detection",
        prefix="/models/ml1-wine-pest-disease-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml1_Request,
        predict_response_type=Ml1_Response,
        extra_predict_exceptions=(DataContractError, InvalidImageError),
        train_request_type=Ml1_TrainReq,
        train_response_type=Ml1TrainResp,
    ),
    ModelEntry(
        model_id="ml2-fungal-cnn-disease-detection",
        prefix="/models/ml2-fungal-cnn-disease-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml2Fungal_Request,
        predict_response_type=Ml2Fungal_Response,
        train_request_type=Ml2Fungal_TrainReq,
        train_response_type=Ml2FungalTrainResp,
        extra_predict_exceptions=(InvalidImageError,),
    ),
    ModelEntry(
        model_id="ml7-cereals-grain-pest-detection",
        prefix="/models/ml7-cereals-grain-pest-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml7Grain_Request,
        predict_response_type=Ml7Grain_Response,
        extra_predict_exceptions=(InvalidImageError,),
        train_request_type=Ml7Grain_TrainReq,
        train_response_type=Ml7GrainTrainResp,
    ),
    ModelEntry(
        model_id="ml30-meat-traceability-detection",
        prefix="/models/ml30-meat-traceability-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml30Trace_Request,
        predict_response_type=Ml30Trace_Response,
        extra_predict_exceptions=(DataContractError,),
        train_request_type=Ml30Trace_TrainReq,
        train_response_type=Ml30TraceTrainResp,
    ),
    ModelEntry(
        model_id="ml31-cereals-residue-optimizer",
        prefix="/models/ml31-cereals-residue-optimizer",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml31Residue_Request,
        predict_response_type=Ml31Residue_Response,
        extra_predict_exceptions=(InfeasibleOptimizationError,),
    ),
    ModelEntry(
        model_id="ml33-cereals-reuse-strategy-optimizer",
        prefix="/models/ml33-cereals-reuse-strategy-optimizer",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml33Reuse_Request,
        predict_response_type=Ml33Reuse_Response,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml4-lactic-cnn-thermal-early-disease-detection",
        prefix="/models/ml4-lactic-cnn-thermal-early-disease-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml4Thermal_Request,
        predict_response_type=Ml4Thermal_Response,
        extra_predict_exceptions=(InvalidImageError,),
        train_request_type=Ml4Thermal_TrainReq,
        train_response_type=Ml4ThermalTrainResp,
    ),
    ModelEntry(
        model_id="ml6-meat-poultry-disease-classification",
        prefix="/models/ml6-meat-poultry-disease-classification",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml6Poultry_Request,
        predict_response_type=Ml6Poultry_Response,
        extra_predict_exceptions=(InvalidImageError, UnknownImageModalityError),
        train_request_type=Ml6Poultry_TrainReq,
        train_response_type=Ml6PoultryTrainResp,
    ),
    ModelEntry(
        model_id="ml23-lactic-market-price-forecast",
        prefix="/models/ml23-lactic-market-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml23_Request,
        predict_response_type=Ml23_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml23_TrainReq,
        train_response_type=Ml23TrainResp,
    ),
    ModelEntry(
        model_id="ml17-meat-market-price-analysis",
        prefix="/models/ml17-meat-market-price-analysis",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml17_Request,
        predict_response_type=Ml17_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml17_TrainReq,
        train_response_type=Ml17TrainResp,
    ),
    ModelEntry(
        model_id="ml35-dairy-ann-cleaning-cost",
        prefix="/models/ml35-dairy-ann-cleaning-cost",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml35Dairy_Request,
        predict_response_type=Ml35Dairy_Response,
        extra_predict_exceptions=(PuConstraintViolationError,),
        train_request_type=Ml35Dairy_TrainReq,
        train_response_type=Ml35DairyTrainResp,
    ),
    ModelEntry(
        model_id="ml34-dairy-pasteurization-energy-ga",
        prefix="/models/ml34-dairy-pasteurization-energy-ga",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml34Dairy_Request,
        predict_response_type=Ml34Dairy_Response,
        extra_predict_exceptions=(ThermalSafetyViolationError,),
        train_request_type=Ml34Dairy_TrainReq,
        train_response_type=Ml34DairyTrainResp,
    ),
    ModelEntry(
        model_id="ml36-dairy-dnl-co2-emissions-optimizer",
        prefix="/models/ml36-dairy-dnl-co2-emissions-optimizer",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml36Dairy_Request,
        predict_response_type=Ml36Dairy_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml36Dairy_TrainReq,
        train_response_type=Ml36DairyTrainResp,
    ),
    ModelEntry(
        model_id="ml37-wine-press-predictive-maintenance",
        prefix="/models/ml37-wine-press-predictive-maintenance",
        version="1.1.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml37Wine_Request,
        predict_response_type=Ml37Wine_Response,
        extra_predict_exceptions=(DataContractError,),
        train_request_type=Ml37Wine_TrainReq,
        train_response_type=Ml37WineTrainResp,
    ),
    ModelEntry(
        model_id="ml46-dairy-fouling-clog-detection",
        prefix="/models/ml46-dairy-fouling-clog-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml46Dairy_Request,
        predict_response_type=Ml46Dairy_Response,
        extra_predict_exceptions=(InsufficientTelemetryHistoryError,),
        train_request_type=Ml46Dairy_TrainReq,
        train_response_type=Ml46DairyTrainResp,
    ),
    ModelEntry(
        model_id="ml47-dairy-dnsl-pasteurization-fault-detection",
        prefix="/models/ml47-dairy-dnsl-pasteurization-fault-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml47Dairy_Request,
        predict_response_type=Ml47Dairy_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml47Dairy_TrainReq,
        train_response_type=Ml47DairyTrainResp,
    ),
    ModelEntry(
        model_id="ml48-dairy-dnsl-critical-point-detection",
        prefix="/models/ml48-dairy-dnsl-critical-point-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml48Dairy_Request,
        predict_response_type=Ml48Dairy_Response,
        train_request_type=Ml48Dairy_TrainReq,
        train_response_type=Ml48DairyTrainResp,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml40-meat-refrigeration-aeration-fault-diagnosis",
        prefix="/models/ml40-meat-refrigeration-aeration-fault-diagnosis",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml40Meat_Request,
        predict_response_type=Ml40Meat_Response,
        extra_predict_exceptions=(InsufficientCycleHistoryError, UnknownDiagnosisSystemError),
        train_request_type=Ml40Meat_TrainReq,
        train_response_type=Ml40MeatTrainResp,
    ),
    ModelEntry(
        model_id="ml45-cereals-dnsl-critical-point-detection",
        prefix="/models/ml45-cereals-dnsl-critical-point-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml45_Request,
        predict_response_type=Ml45_Response,
        extra_predict_exceptions=(InsufficientWindowHistoryError,),
        train_request_type=Ml45_TrainReq,
        train_response_type=Ml45TrainResp,
    ),
    ModelEntry(
        model_id="ml28-meat-neuroevolutionary-raw-materials-prediction",
        prefix="/models/ml28-meat-neuroevolutionary-raw-materials-prediction",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml28Meat_Request,
        predict_response_type=Ml28Meat_Response,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml43-cereals-dnsl-anomaly-fault-detection",
        prefix="/models/ml43-cereals-dnsl-anomaly-fault-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml43Cereals_Request,
        predict_response_type=Ml43Cereals_Response,
        extra_predict_exceptions=(InsufficientSensorWindowError,),
        train_request_type=Ml43Cereals_TrainReq,
        train_response_type=Ml43CerealsTrainResp,
    ),
    ModelEntry(
        model_id="ml41-meat-curing-machinery-acoustic-anomaly",
        prefix="/models/ml41-meat-curing-machinery-acoustic-anomaly",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml41_Request,
        predict_response_type=Ml41_Response,
        extra_predict_exceptions=(UnsupportedMachineConfigurationError, InvalidAudioError),
        train_request_type=Ml41_TrainReq,
        train_response_type=Ml41TrainResp,
    ),
    ModelEntry(
        model_id="ml18-meat-spatial-price-forecast",
        prefix="/models/ml18-meat-spatial-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml18_Request,
        predict_response_type=Ml18_Response,
        extra_predict_exceptions=(InsufficientRowsError,),
        train_request_type=Ml18_TrainReq,
        train_response_type=Ml18TrainResp,
    ),
    ModelEntry(
        model_id="ml19-cereals-cost-forecast",
        prefix="/models/ml19-cereals-cost-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml19_Request,
        predict_response_type=Ml19_Response,
        extra_predict_exceptions=(DataContractError,),
        train_request_type=Ml19_TrainReq,
        train_response_type=Ml19TrainResp,
    ),
    ModelEntry(
        model_id="ml9-cereals-infestation-sequence-classifier",
        prefix="/models/ml9-cereals-infestation-sequence-classifier",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml9Cereals_Request,
        predict_response_type=Ml9Cereals_Response,
        extra_predict_exceptions=(InsufficientSequenceHistoryError,),
        train_request_type=Ml9Cereals_TrainReq,
        train_response_type=Ml9CerealsTrainResp,
    ),
    ModelEntry(
        model_id="ml21-cereals-price-spatial",
        prefix="/models/ml21-cereals-price-spatial",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml21Cereals_Request,
        predict_response_type=Ml21Cereals_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml21Cereals_TrainReq,
        train_response_type=Ml21CerealsTrainResp,
    ),
    ModelEntry(
        model_id="ml16-meat-raw-material-price-alert",
        prefix="/models/ml16-meat-raw-material-price-alert",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml16_Request,
        predict_response_type=Ml16_Response,
        extra_predict_exceptions=(InsufficientRowsError,),
        train_request_type=Ml16_TrainReq,
        train_response_type=Ml16TrainResp,
    ),
    ModelEntry(
        model_id="ml15-wine-ipi-price-forecast",
        prefix="/models/ml15-wine-ipi-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml15_Request,
        predict_response_type=Ml15_Response,
        extra_predict_exceptions=(MissingRequiredFeatureError,),
        train_request_type=Ml15_TrainReq,
        train_response_type=Ml15TrainResp,
    ),
    ModelEntry(
        model_id="ml13-wine-price-fluctuation-prediction",
        prefix="/models/ml13-wine-price-fluctuation-prediction",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml13_Request,
        predict_response_type=Ml13_Response,
        extra_predict_exceptions=(InsufficientDataError, DataContractError),
        train_request_type=Ml13_TrainReq,
        train_response_type=Ml13TrainResp,
    ),
    ModelEntry(
        model_id="ml26-wine-sulfite-gru-pso-forecast",
        prefix="/models/ml26-wine-sulfite-gru-pso-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml26_Request,
        predict_response_type=Ml26_Response,
        extra_predict_exceptions=(InsufficientSequenceHistoryError, InvalidWineryInputError),
        train_request_type=Ml26_TrainReq,
        train_response_type=Ml26TrainResp,
    ),
    ModelEntry(
        model_id="ml14-wine-phyto-price-forecast",
        prefix="/models/ml14-wine-phyto-price-forecast",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml14_Request,
        predict_response_type=Ml14_Response,
        extra_predict_exceptions=(InsufficientDataError,),
        train_request_type=Ml14_TrainReq,
        train_response_type=Ml14TrainResp,
    ),
    ModelEntry(
        model_id="ml38-wine-machinery-fault-detection",
        prefix="/models/ml38-wine-machinery-fault-detection",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml38_Request,
        predict_response_type=Ml38_Response,
        extra_predict_exceptions=(Ml38UnsupportedConfigError, Ml38FeatureContractError),
        train_request_type=Ml38_TrainReq,
        train_response_type=Ml38TrainResp,
    ),
    ModelEntry(
        model_id="ml29-meat-raw-material-surplus-prediction",
        prefix="/models/ml29-meat-raw-material-surplus-prediction",
        version="1.0.0",
        plugin_class=FakePlugin,
        predict_request_type=Ml29_Request,
        predict_response_type=Ml29_Response,
        extra_predict_exceptions=(Ml29InputContractError, Ml29NonPositiveMpError),
        train_request_type=Ml29_TrainReq,
        train_response_type=Ml29TrainResp,
    ),
]


# ── App / client fixtures ──────────────────────────────────────────────────

class _FakeContainer:  # pylint: disable=too-few-public-methods  # attribute holder
    """Lightweight stand-in for ModelContainer used only in tests."""

    def __init__(self, plugin: FakePlugin) -> None:
        """Initialize the fake container with a plugin and its use cases."""
        self._plugin = plugin
        self.service = ModelRuntimeService(plugin)
        self.predict_use_case = PredictModelUseCase(plugin)
        self.stats_use_case = GetStatsUseCase(plugin)
        self.train_use_case = TrainModelUseCase(plugin)
        # Sync /train asks it whether an async job of the model is running (never, here).
        self.submit_train_job_use_case = SubmitTrainJobUseCase(
            plugin,
            plugin._model_id,
            InMemoryJobStore(),
            RecordingExecutor(),
        )


def _build_container(plugin: FakePlugin) -> Any:
    """Build a fake container with the appropriate use cases for the given plugin."""
    return _FakeContainer(plugin)


@pytest.fixture(name="fake_plugins")
def fixture_fake_plugins() -> dict[str, FakePlugin]:
    """One fake plugin per TEST_REGISTRY entry, already ``load()``-ed."""
    plugins: dict[str, FakePlugin] = {}
    for entry in TEST_REGISTRY:
        inline_factory, batch_factory = FAKE_FACTORIES[entry.model_id]
        train_factory = TRAIN_FACTORIES.get(entry.model_id)
        plugin = FakePlugin(
            model_id=entry.model_id,
            inline_factory=inline_factory,
            batch_factory=batch_factory,
            train_factory=train_factory,
        )
        plugin.load()
        plugins[entry.model_id] = plugin
    return plugins


@pytest.fixture(name="routed_app", scope="session")
def fixture_routed_app() -> FastAPI:
    """The test app with every TEST_REGISTRY router, built once per session.

    Building the 36 routers costs ~0.8 s and used to be paid by every test that asks for
    ``client``/``app`` (about half of the suite's time). The routes hold no state of their own:
    each request reads its container from ``request.app.state``, which ``app`` rebuilds for every
    test, so tests stay as isolated as before.
    """
    application = FastAPI(title="Luce ML Models API (test)")
    for entry in TEST_REGISTRY:
        application.include_router(
            make_model_router(
                model_id=entry.model_id,
                version=entry.version,
                predict_request_type=entry.predict_request_type,
                predict_response_type=entry.predict_response_type,
                extra_predict_exceptions=entry.extra_predict_exceptions,
                train_request_type=entry.train_request_type,
                train_response_type=entry.train_response_type,
            ),
            prefix=entry.prefix,
            tags=[entry.model_id],
        )
    return application


@pytest.fixture(name="app")
def fixture_app(routed_app: FastAPI, fake_plugins: dict[str, FakePlugin]) -> FastAPI:
    """The test app with fresh fake containers (new state for every test, no ML artifacts)."""
    routed_app.state = State()
    routed_app.state.containers = {
        entry.model_id: _build_container(fake_plugins[entry.model_id]) for entry in TEST_REGISTRY
    }
    return routed_app


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """A TestClient for the app fixture."""
    return TestClient(app)


# ── Sample payloads ────────────────────────────────────────────────────────

@pytest.fixture
def wine_so2_inline_payload() -> dict:
    """Return a sample inline payload for the wine sulphite intervention model."""
    return {
        "mode": "inline",
        "fixed_acidity": 7.4,
        "volatile_acidity": 0.66,
        "citric_acid": 0.0,
        "residual_sugar": 1.8,
        "chlorides": 0.075,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
        "free_sulfur_dioxide": 11.0,
        "total_sulfur_dioxide": 34.0,
        "min_molecular": 0.6,
        "max_total": 200.0,
        "delta_max": 40.0,
    }


@pytest.fixture
def lacteo_inline_payload() -> dict:
    """Return a sample inline payload for the Ml10DairyDiseaseVectorDetection plugin."""
    return {"mode": "inline", "image_base64": "dGVzdC1pbWFnZQ=="}


# ── Versioned base model: never publish into the repo's artifacts/ ─────────

@pytest.fixture(autouse=True)
def isolated_base_store(monkeypatch, tmp_path_factory):
    """train() of the models that promote their base publishes a new version. In tests it goes
    to a temp folder without S3, never to the repo's artifacts/ or the real bucket. The
    container uses the same _store_for, so promotion/rollback tests see the same store."""
    root = tmp_path_factory.mktemp("base_store")
    monkeypatch.setattr(artifact_store, "_ACTIVE_VERSIONS", {})
    monkeypatch.setattr(
        base_model_publisher, "_store_for",
        lambda folder: artifact_store.ArtifactStore(folder, root=root, use_s3=False),
    )
    return root
