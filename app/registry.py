"""Model registry.

To add a new model:
1. Create app/plugins/<name>/ implementing ModelPluginPort.
2. Add a ModelEntry below — the router and DI are wired automatically.
"""
from dataclasses import dataclass, field
from typing import Any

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
    InvalidTelemetryInputError,
    InvalidVideoError,
    MissingRequiredFeatureError,
    NoValidSimulationPointError,
    PuConstraintViolationError,
    DataContractError,
    UnknownDiagnosisSystemError,
    ThermalSafetyViolationError,
    UnsupportedMachineConfigurationError,

)

# ── Plugin imports ────────────────────────────────────────────────────────────


from app.plugins.ml25_wine_sulphites.plugin import Ml25WineSulphitesPlugin
from app.plugins.ml25_wine_sulphites.predict_dto import (
    PredictRequest as Ml25Wine_Request,
    PredictResponse as Ml25Wine_Response,
)
from app.plugins.ml25_wine_sulphites.train_dto import (
    TrainRequest as Ml25Wine_TrainReq,
    TrainResponse as Ml25Wine_TrainResp,
)

from app.plugins.ml10_dairy_disease_vector_detection.plugin import (
    Ml10DairyDiseaseVectorDetectionPlugin,
)
from app.plugins.ml10_dairy_disease_vector_detection.predict_dto import (
    PredictRequest as Ml10Dairy_Request,
    PredictResponse as Ml10Dairy_Response,
)
from app.plugins.ml10_dairy_disease_vector_detection.train_dto import (
    TrainRequest as Ml10Dairy_TrainReq,
)
from app.application.dto.train_dto import TrainResponse as Ml10Dairy_TrainResp

from app.plugins.ml8_cereals_img_anomaly_detector.plugin import Ml8CerealsImgAnomalyDetectorPlugin
from app.plugins.ml8_cereals_img_anomaly_detector.predict_dto import (
    PredictRequest as Ml8Cereals_Request,
    PredictResponse as Ml8Cereals_Response,
)
from app.plugins.ml8_cereals_img_anomaly_detector.train_dto import (
    TrainRequest as Ml8Cereals_TrainReq,
    TrainResponse as Ml8Cereals_TrainResp,
)

from app.plugins.ml1_wine_pest_disease_detection.plugin import Ml1WinePestDiseaseDetectionPlugin
from app.plugins.ml1_wine_pest_disease_detection.predict_dto import (
    PredictRequest as Ml1_Request,
    PredictResponse as Ml1_Response,
)
from app.plugins.ml1_wine_pest_disease_detection.train_dto import (
    TrainRequest as Ml1_TrainReq,
    TrainResponse as Ml1_TrainResp,
)

from app.plugins.ml2_fungal_cnn_disease_detection.plugin import Ml2FungalCnnDiseaseDetectionPlugin
from app.plugins.ml2_fungal_cnn_disease_detection.predict_dto import (
    PredictRequest as Ml2Fungal_Request,
    PredictResponse as Ml2Fungal_Response,
)
from app.plugins.ml2_fungal_cnn_disease_detection.train_dto import (
    TrainRequest as Ml2Fungal_TrainRequest,
    TrainResponse as Ml2Fungal_TrainResponse,
)

from app.plugins.ml5_meat_cow_behaviour.plugin import Ml5MeatCowBehaviourPlugin
from app.plugins.ml5_meat_cow_behaviour.predict_dto import (
    PredictRequest as Ml5Cow_Request,
    PredictResponse as Ml5Cow_Response,
)
from app.plugins.ml5_meat_cow_behaviour.train_dto import TrainRequest as Ml5Cow_TrainReq

from app.plugins.ml7_cereals_grain_pest_detection.plugin import Ml7CerealsGrainPestDetectionPlugin
from app.plugins.ml7_cereals_grain_pest_detection.predict_dto import (
    PredictRequest as Ml7Grain_Request,
    PredictResponse as Ml7Grain_Response,
)
from app.plugins.ml7_cereals_grain_pest_detection.train_dto import (
    TrainRequest as Ml7Grain_TrainReq,
    TrainResponse as Ml7Grain_TrainResp,
)

from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.plugin import (
    Ml41MeatCuringMachineryAcousticAnomalyPlugin,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.predict_dto import (
    PredictRequest as Ml41_Request,
    PredictResponse as Ml41_Response,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.train_dto import (
    TrainRequest as Ml41_TrainReq,
    TrainResponse as Ml41_TrainResp,
)

from app.plugins.ml18_meat_spatial_price_forecast.plugin import Ml18MeatSpatialPriceForecastPlugin
from app.plugins.ml18_meat_spatial_price_forecast.predict_dto import (
    PredictRequest as Ml18_Request,
    PredictResponse as Ml18_Response,
)
from app.plugins.ml18_meat_spatial_price_forecast.train_dto import (
    TrainRequest as Ml18_TrainReq,
    TrainResponse as Ml18_TrainResp,
)

from app.plugins.ml19_cereals_cost_forecast.plugin import Ml19CerealsCostForecastPlugin
from app.plugins.ml19_cereals_cost_forecast.predict_dto import (
    PredictRequest as Ml19_Request,
    PredictResponse as Ml19_Response,
)
from app.plugins.ml19_cereals_cost_forecast.train_dto import (
    TrainRequest as Ml19_TrainReq,
    TrainResponse as Ml19_TrainResp,
)

from app.plugins.ml30_meat_traceability_detection.plugin import Ml30MeatTraceabilityDetectionPlugin
from app.plugins.ml30_meat_traceability_detection.predict_dto import (
    PredictRequest as Ml30Trace_Request,
    PredictResponse as Ml30Trace_Response,
)
from app.plugins.ml30_meat_traceability_detection.train_dto import (
    TrainRequest as Ml30Trace_TrainReq,
    TrainResponse as Ml30Trace_TrainResp,
)

from app.plugins.ml31_cereals_residue_optimizer.plugin import Ml31CerealsResidueOptimizerPlugin
from app.plugins.ml31_cereals_residue_optimizer.predict_dto import (
    PredictRequest as Ml31Residue_Request,
    PredictResponse as Ml31Residue_Response,
)

from app.plugins.ml33_cereals_reuse_strategy_optimizer.plugin import (
    Ml33CerealsReuseStrategyOptimizerPlugin,
)
from app.plugins.ml33_cereals_reuse_strategy_optimizer.predict_dto import (
    PredictRequest as Ml33Reuse_Request,
    PredictResponse as Ml33Reuse_Response,
)

from app.plugins.ml4_lactic_cnn_thermal_early_disease_detection.plugin import (
    Ml4LacticCnnThermalEarlyDiseaseDetectionPlugin,
)
from app.plugins.ml4_lactic_cnn_thermal_early_disease_detection.predict_dto import (
    PredictRequest as Ml4Thermal_Request,
    PredictResponse as Ml4Thermal_Response,
)
from app.plugins.ml4_lactic_cnn_thermal_early_disease_detection.train_dto import (
    TrainRequest as Ml4Thermal_TrainReq,
    TrainResponse as Ml4Thermal_TrainResp,
)

from app.plugins.ml6_meat_poultry_disease_classification.exceptions import UnknownImageModalityError
from app.plugins.ml6_meat_poultry_disease_classification.plugin import (
    Ml6MeatPoultryDiseaseClassificationPlugin,
)
from app.plugins.ml6_meat_poultry_disease_classification.predict_dto import (
    PredictRequest as Ml6Poultry_Request,
    PredictResponse as Ml6Poultry_Response,
)
from app.plugins.ml6_meat_poultry_disease_classification.train_dto import (
    TrainRequest as Ml6Poultry_TrainReq,
    TrainResponse as Ml6Poultry_TrainResp,
)

from app.plugins.ml23_lactic_market_price_forecast.plugin import (
    Ml23LacticMarketPriceForecastPlugin,
)
from app.plugins.ml23_lactic_market_price_forecast.predict_dto import (
    PredictRequest as Ml23_Request,
    PredictResponse as Ml23_Response,
)
from app.plugins.ml23_lactic_market_price_forecast.train_dto import (
    TrainRequest as Ml23_TrainReq,
    TrainResponse as Ml23_TrainResp,
)

from app.plugins.ml17_meat_market_price_analysis.plugin import (
    Ml17MeatMarketPriceAnalysisPlugin,
)
from app.plugins.ml17_meat_market_price_analysis.predict_dto import (
    PredictRequest as Ml17_Request,
    PredictResponse as Ml17_Response,
)
from app.plugins.ml17_meat_market_price_analysis.train_dto import (
    TrainRequest as Ml17_TrainReq,
    TrainResponse as Ml17_TrainResp,
)

from app.plugins.ml35_dairy_ann_cleaning_cost.plugin import Ml35DairyAnnCleaningCostPlugin
from app.plugins.ml35_dairy_ann_cleaning_cost.predict_dto import (
    PredictRequest as Ml35Dairy_Request,
    PredictResponse as Ml35Dairy_Response,
)
from app.plugins.ml35_dairy_ann_cleaning_cost.train_dto import (
    TrainRequest as Ml35Dairy_TrainReq,
    TrainResponse as Ml35Dairy_TrainResp,
)

from app.plugins.ml34_dairy_pasteurization_energy_ga.plugin import (
    Ml34DairyPasteurizationEnergyGaPlugin,
)
from app.plugins.ml34_dairy_pasteurization_energy_ga.predict_dto import (
    PredictRequest as Ml34Dairy_Request,
    PredictResponse as Ml34Dairy_Response,
)
from app.plugins.ml34_dairy_pasteurization_energy_ga.train_dto import (
    TrainRequest as Ml34Dairy_TrainReq,
    TrainResponse as Ml34Dairy_TrainResp,
)

from app.plugins.ml36_dairy_dnl_co2_emissions_optimizer.plugin import (
    Ml36DairyDnlCo2EmissionsOptimizerPlugin,
)
from app.plugins.ml36_dairy_dnl_co2_emissions_optimizer.predict_dto import (
    PredictRequest as Ml36Dairy_Request,
    PredictResponse as Ml36Dairy_Response,
)
from app.plugins.ml36_dairy_dnl_co2_emissions_optimizer.train_dto import (
    TrainRequest as Ml36Dairy_TrainReq,
    TrainResponse as Ml36Dairy_TrainResp,
)

from app.plugins.ml46_dairy_fouling_clog_detection.plugin import Ml46DairyFoulingClogDetectionPlugin
from app.plugins.ml46_dairy_fouling_clog_detection.predict_dto import (
    PredictRequest as Ml46Dairy_Request,
    PredictResponse as Ml46Dairy_Response,
)
from app.plugins.ml46_dairy_fouling_clog_detection.train_dto import (
    TrainRequest as Ml46Dairy_TrainReq,
    TrainResponse as Ml46Dairy_TrainResp,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.plugin import (
    Ml47DairyDnslPasteurizationFaultDetectionPlugin,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.predict_dto import (
    PredictRequest as Ml47Dairy_Request,
    PredictResponse as Ml47Dairy_Response,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.train_dto import (
    TrainRequest as Ml47Dairy_TrainReq,
    TrainResponse as Ml47Dairy_TrainResp,
)
from app.plugins.ml48_dairy_dnsl_critical_point_detection.plugin import (
    Ml48DairyDnslCriticalPointDetectionPlugin,
)
from app.plugins.ml48_dairy_dnsl_critical_point_detection.predict_dto import (
    PredictRequest as Ml48Dairy_Request,
    PredictResponse as Ml48Dairy_Response,
)
from app.plugins.ml48_dairy_dnsl_critical_point_detection.train_dto import (
    TrainRequest as Ml48Dairy_TrainReq,
    TrainResponse as Ml48Dairy_TrainResp,
)
from app.plugins.ml45_cereals_dnsl_critical_point_detection.plugin import (
    Ml45CerealsDnslCriticalPointDetectionPlugin,
)
from app.plugins.ml45_cereals_dnsl_critical_point_detection.predict_dto import (
    PredictRequest as Ml45_Request,
    PredictResponse as Ml45_Response,
)
from app.plugins.ml45_cereals_dnsl_critical_point_detection.train_dto import (
    TrainRequest as Ml45_TrainReq,
    TrainResponse as Ml45_TrainResp,
)

from app.plugins.ml9_cereals_infestation_sequence_classifier.plugin import (
    Ml9CerealsInfestationSequenceClassifierPlugin,
)
from app.plugins.ml9_cereals_infestation_sequence_classifier.predict_dto import (
    PredictRequest as Ml9Cereals_Request,
    PredictResponse as Ml9Cereals_Response,
)
from app.plugins.ml9_cereals_infestation_sequence_classifier.train_dto import (
    TrainRequest as Ml9Cereals_TrainReq,
    TrainResponse as Ml9Cereals_TrainResp,
)

from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.plugin import (
    Ml40MeatRefrigerationAerationFaultDiagnosisPlugin,
)
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.predict_dto import (
    PredictRequest as Ml40Meat_Request,
    PredictResponse as Ml40Meat_Response,
)
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.train_dto import (
    TrainRequest as Ml40Meat_TrainReq,
    TrainResponse as Ml40Meat_TrainResp,
)
from app.plugins.ml37_wine_press_predictive_maintenance.plugin import (
    Ml37WinePressPredictiveMaintenancePlugin,
)
from app.plugins.ml37_wine_press_predictive_maintenance.predict_dto import (
    PredictRequest as Ml37Wine_Request,
    PredictResponse as Ml37Wine_Response,
)
from app.plugins.ml37_wine_press_predictive_maintenance.train_dto import (
    TrainRequest as Ml37Wine_TrainReq,
    TrainResponse as Ml37Wine_TrainResp,
)

from app.plugins.ml28_meat_neuroevolutionary_raw_materials_prediction.plugin import (
    Ml28MeatNeuroevolutionaryRawMaterialsPredictionPlugin,
)
from app.plugins.ml28_meat_neuroevolutionary_raw_materials_prediction.predict_dto import (
    PredictRequest as Ml28Meat_Request,
    PredictResponse as Ml28Meat_Response,
)
from app.plugins.ml43_cereals_dnsl_anomaly_fault_detection.plugin import (
    Ml43CerealsDnslAnomalyFaultDetectionPlugin,
)
from app.plugins.ml43_cereals_dnsl_anomaly_fault_detection.predict_dto import (
    PredictRequest as Ml43Cereals_Request,
    PredictResponse as Ml43Cereals_Response,
)
from app.plugins.ml43_cereals_dnsl_anomaly_fault_detection.train_dto import (
    TrainRequest as Ml43Cereals_TrainReq,
    TrainResponse as Ml43Cereals_TrainResp,
)

from app.plugins.ml3_wine_disease_pest_forecast.plugin import Ml3WineDiseasePestForecastPlugin
from app.plugins.ml3_wine_disease_pest_forecast.predict_dto import (
    PredictRequest as Ml3Wine_Request,
    PredictResponse as Ml3Wine_Response,
)
from app.plugins.ml3_wine_disease_pest_forecast.train_dto import (
    TrainRequest as Ml3Wine_TrainReq,
    TrainResponse as Ml3Wine_TrainResp,
)

from app.plugins.ml21_cereals_price_spatial.plugin import Ml21CerealsPriceSpatialPlugin
from app.plugins.ml21_cereals_price_spatial.predict_dto import (
    PredictRequest as Ml21Cereals_Request,
    PredictResponse as Ml21Cereals_Response,
)
from app.plugins.ml21_cereals_price_spatial.train_dto import (
    TrainRequest as Ml21Cereals_TrainReq,
    TrainResponse as Ml21CerealsTrainResp,
)

from app.plugins.ml16_meat_raw_material_price_alert.plugin import (
    Ml16MeatRawMaterialPriceAlertPlugin,
)
from app.plugins.ml16_meat_raw_material_price_alert.predict_dto import (
    PredictRequest as Ml16_Request,
    PredictResponse as Ml16_Response,
)
from app.plugins.ml16_meat_raw_material_price_alert.train_dto import (
    TrainRequest as Ml16_TrainReq,
    TrainResponse as Ml16_TrainResp,
)

from app.plugins.ml14_wine_phyto_price_forecast.plugin import Ml14WinePhytoPriceForecastPlugin
from app.plugins.ml14_wine_phyto_price_forecast.predict_dto import (
    PredictRequest as Ml14_Request,
    PredictResponse as Ml14_Response,
)
from app.plugins.ml14_wine_phyto_price_forecast.train_dto import (
    TrainRequest as Ml14_TrainReq,
    TrainResponse as Ml14_TrainResp,
)

from app.plugins.ml26_wine_sulfite_gru_pso_forecast.exceptions import InvalidWineryInputError
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.plugin import (
    Ml26WineSulfiteGruPsoForecastPlugin,
)
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.predict_dto import (
    PredictRequest as Ml26_Request,
    PredictResponse as Ml26_Response,
)
from app.plugins.ml26_wine_sulfite_gru_pso_forecast.train_dto import (
    TrainRequest as Ml26_TrainReq,
    TrainResponse as Ml26_TrainResp,
)

from app.plugins.ml15_wine_ipi_price_forecast.plugin import Ml15WineIpiPriceForecastPlugin
from app.plugins.ml15_wine_ipi_price_forecast.predict_dto import (
    PredictRequest as Ml15_Request,
    PredictResponse as Ml15_Response,
)
from app.plugins.ml15_wine_ipi_price_forecast.train_dto import (
    TrainRequest as Ml15_TrainReq,
    TrainResponse as Ml15_TrainResp,
)

from app.plugins.ml13_wine_price_fluctuation_prediction.plugin import (
    Ml13WinePriceFluctuationPredictionPlugin,
)
from app.plugins.ml13_wine_price_fluctuation_prediction.predict_dto import (
    PredictRequest as Ml13_Request,
    PredictResponse as Ml13_Response,
)
from app.plugins.ml13_wine_price_fluctuation_prediction.train_dto import (
    TrainRequest as Ml13_TrainReq,
    TrainResponse as Ml13_TrainResp,
)

from app.plugins.ml24_dairy_spatial_price_forecast.exceptions import (
    InsufficientPriceHistoryError,
    SeriesContractError,
    UnknownCcaaError,
)
from app.plugins.ml24_dairy_spatial_price_forecast.plugin import Ml24DairySpatialPriceForecastPlugin
from app.plugins.ml24_dairy_spatial_price_forecast.predict_dto import (
    PredictRequest as Ml24_Request,
    PredictResponse as Ml24_Response,
)
from app.plugins.ml24_dairy_spatial_price_forecast.train_dto import (
    TrainRequest as Ml24_TrainReq,
    TrainResponse as Ml24_TrainResp,
)

from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import (
    InsufficientHistoryError as Ml22_InsufficientHistoryError,
    SourceDataError as Ml22_SourceDataError,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.plugin import (
    Ml22DairyRawMilkPriceForecastPlugin,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.predict_dto import (
    PredictRequest as Ml22_Request,
    PredictResponse as Ml22_Response,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.train_dto import (
    TrainRequest as Ml22_TrainReq,
    TrainResponse as Ml22_TrainResp,
)

from app.plugins.ml38_wine_machinery_fault_detection.exceptions import (
    FeatureContractError,
    UnsupportedOperatingConfigurationError,
)
from app.plugins.ml38_wine_machinery_fault_detection.plugin import (
    Ml38WineMachineryFaultDetectionPlugin,
)
from app.plugins.ml38_wine_machinery_fault_detection.predict_dto import (
    PredictRequest as Ml38_Request,
    PredictResponse as Ml38_Response,
)
from app.plugins.ml38_wine_machinery_fault_detection.train_dto import (
    TrainRequest as Ml38_TrainReq,
    TrainResponse as Ml38_TrainResp,
)

from app.plugins.ml29_meat_raw_material_surplus_prediction.exceptions import (
    NonPositiveAssignedRawMaterialError,
    SurplusInputContractError,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.plugin import (
    Ml29MeatRawMaterialSurplusPredictionPlugin,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.predict_dto import (
    PredictRequest as Ml29_Request,
    PredictResponse as Ml29_Response,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.train_dto import (
    TrainRequest as Ml29_TrainReq,
    TrainResponse as Ml29_TrainResp,
)


# ── Registry entry dataclass ──────────────────────────────────────────────────

@dataclass
# pylint: disable-next=too-many-instance-attributes
class ModelEntry:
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
    # POST /predict?wait=false (batch) runs in the background; see
    # docs/superpowers/specs/2026-11-13-prediccion-asincrona.md. Opt-in: long video models only.
    async_predict: bool = False


# ── Registry ──────────────────────────────────────────────────────────────────

REGISTRY: list[ModelEntry] = [
    ModelEntry(
        model_id="ml25-wine-sulphites",
        prefix="/models/ml25-wine-sulphites",
        version="1.3.0",
        plugin_class=Ml25WineSulphitesPlugin,
        predict_request_type=Ml25Wine_Request,
        predict_response_type=Ml25Wine_Response,
        extra_predict_exceptions=(NoValidSimulationPointError,),
        train_request_type=Ml25Wine_TrainReq,
        train_response_type=Ml25Wine_TrainResp,
    ),
    ModelEntry(
        model_id="ml10-dairy-disease-vector-detection",
        prefix="/models/ml10-dairy-disease-vector-detection",
        version="1.0.0",
        plugin_class=Ml10DairyDiseaseVectorDetectionPlugin,
        predict_request_type=Ml10Dairy_Request,
        predict_response_type=Ml10Dairy_Response,
        extra_predict_exceptions=(InvalidImageError,),
        train_request_type=Ml10Dairy_TrainReq,
        train_response_type=Ml10Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml8-cereals-img-anomaly-detector",
        prefix="/models/ml8-cereals-img-anomaly-detector",
        version="1.0.0",
        plugin_class=Ml8CerealsImgAnomalyDetectorPlugin,
        predict_request_type=Ml8Cereals_Request,
        predict_response_type=Ml8Cereals_Response,
        extra_predict_exceptions=(InvalidImageError,),
        train_request_type=Ml8Cereals_TrainReq,
        train_response_type=Ml8Cereals_TrainResp,
    ),
    ModelEntry(
        model_id="ml5-meat-cow-behaviour",
        prefix="/models/ml5-meat-cow-behaviour",
        version="1.0.0",
        plugin_class=Ml5MeatCowBehaviourPlugin,
        predict_request_type=Ml5Cow_Request,
        predict_response_type=Ml5Cow_Response,
        extra_predict_exceptions=(InvalidVideoError, InvalidImageError, InsufficientFramesError),
        async_predict=True,  # a farm video takes hours on CPU, tens of minutes on GPU
        train_request_type=Ml5Cow_TrainReq,
        train_response_type=Ml10Dairy_TrainResp,  # same shared TrainResponse DTO as ml10
    ),
    ModelEntry(
        model_id="ml1-wine-pest-disease-detection",
        prefix="/models/ml1-wine-pest-disease-detection",
        version="1.0.0",
        plugin_class=Ml1WinePestDiseaseDetectionPlugin,
        predict_request_type=Ml1_Request,
        predict_response_type=Ml1_Response,
        train_request_type=Ml1_TrainReq,
        train_response_type=Ml1_TrainResp,
        extra_predict_exceptions=(DataContractError, InvalidImageError),
    ),
    ModelEntry(
        model_id="ml2-fungal-cnn-disease-detection",
        prefix="/models/ml2-fungal-cnn-disease-detection",
        version="1.0.0",
        plugin_class=Ml2FungalCnnDiseaseDetectionPlugin,
        predict_request_type=Ml2Fungal_Request,
        predict_response_type=Ml2Fungal_Response,
        train_request_type=Ml2Fungal_TrainRequest,
        train_response_type=Ml2Fungal_TrainResponse,
        extra_predict_exceptions=(InvalidImageError,),
    ),
    ModelEntry(
        model_id="ml7-cereals-grain-pest-detection",
        prefix="/models/ml7-cereals-grain-pest-detection",
        version="1.0.0",
        plugin_class=Ml7CerealsGrainPestDetectionPlugin,
        predict_request_type=Ml7Grain_Request,
        predict_response_type=Ml7Grain_Response,
        train_request_type=Ml7Grain_TrainReq,
        train_response_type=Ml7Grain_TrainResp,
        extra_predict_exceptions=(InvalidImageError,),
    ),
    ModelEntry(
        model_id="ml30-meat-traceability-detection",
        prefix="/models/ml30-meat-traceability-detection",
        version="1.0.0",
        plugin_class=Ml30MeatTraceabilityDetectionPlugin,
        predict_request_type=Ml30Trace_Request,
        predict_response_type=Ml30Trace_Response,
        train_request_type=Ml30Trace_TrainReq,
        train_response_type=Ml30Trace_TrainResp,
        extra_predict_exceptions=(DataContractError,),
    ),
    ModelEntry(
        model_id="ml31-cereals-residue-optimizer",
        prefix="/models/ml31-cereals-residue-optimizer",
        version="1.0.0",
        plugin_class=Ml31CerealsResidueOptimizerPlugin,
        predict_request_type=Ml31Residue_Request,
        predict_response_type=Ml31Residue_Response,
        extra_predict_exceptions=(InfeasibleOptimizationError,),
    ),
    ModelEntry(
        model_id="ml33-cereals-reuse-strategy-optimizer",
        prefix="/models/ml33-cereals-reuse-strategy-optimizer",
        version="1.0.0",
        plugin_class=Ml33CerealsReuseStrategyOptimizerPlugin,
        predict_request_type=Ml33Reuse_Request,
        predict_response_type=Ml33Reuse_Response,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml4-lactic-cnn-thermal-early-disease-detection",
        prefix="/models/ml4-lactic-cnn-thermal-early-disease-detection",
        version="1.0.0",
        plugin_class=Ml4LacticCnnThermalEarlyDiseaseDetectionPlugin,
        predict_request_type=Ml4Thermal_Request,
        predict_response_type=Ml4Thermal_Response,
        train_request_type=Ml4Thermal_TrainReq,
        train_response_type=Ml4Thermal_TrainResp,
        extra_predict_exceptions=(InvalidImageError,),
    ),
    ModelEntry(
        model_id="ml6-meat-poultry-disease-classification",
        prefix="/models/ml6-meat-poultry-disease-classification",
        version="1.0.0",
        plugin_class=Ml6MeatPoultryDiseaseClassificationPlugin,
        predict_request_type=Ml6Poultry_Request,
        predict_response_type=Ml6Poultry_Response,
        train_request_type=Ml6Poultry_TrainReq,
        train_response_type=Ml6Poultry_TrainResp,
        extra_predict_exceptions=(InvalidImageError, UnknownImageModalityError),
    ),
    ModelEntry(
        model_id="ml23-lactic-market-price-forecast",
        prefix="/models/ml23-lactic-market-price-forecast",
        version="1.0.0",
        plugin_class=Ml23LacticMarketPriceForecastPlugin,
        predict_request_type=Ml23_Request,
        predict_response_type=Ml23_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml23_TrainReq,
        train_response_type=Ml23_TrainResp,
    ),
    ModelEntry(
        model_id="ml17-meat-market-price-analysis",
        prefix="/models/ml17-meat-market-price-analysis",
        version="1.0.0",
        plugin_class=Ml17MeatMarketPriceAnalysisPlugin,
        predict_request_type=Ml17_Request,
        predict_response_type=Ml17_Response,
        train_request_type=Ml17_TrainReq,
        train_response_type=Ml17_TrainResp,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml35-dairy-ann-cleaning-cost",
        prefix="/models/ml35-dairy-ann-cleaning-cost",
        version="1.0.0",
        plugin_class=Ml35DairyAnnCleaningCostPlugin,
        predict_request_type=Ml35Dairy_Request,
        predict_response_type=Ml35Dairy_Response,
        extra_predict_exceptions=(PuConstraintViolationError,),
        train_request_type=Ml35Dairy_TrainReq,
        train_response_type=Ml35Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml34-dairy-pasteurization-energy-ga",
        prefix="/models/ml34-dairy-pasteurization-energy-ga",
        version="1.0.0",
        plugin_class=Ml34DairyPasteurizationEnergyGaPlugin,
        predict_request_type=Ml34Dairy_Request,
        predict_response_type=Ml34Dairy_Response,
        extra_predict_exceptions=(ThermalSafetyViolationError,),
        train_request_type=Ml34Dairy_TrainReq,
        train_response_type=Ml34Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml36-dairy-dnl-co2-emissions-optimizer",
        prefix="/models/ml36-dairy-dnl-co2-emissions-optimizer",
        version="1.0.0",
        plugin_class=Ml36DairyDnlCo2EmissionsOptimizerPlugin,
        predict_request_type=Ml36Dairy_Request,
        predict_response_type=Ml36Dairy_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml36Dairy_TrainReq,
        train_response_type=Ml36Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml46-dairy-fouling-clog-detection",
        prefix="/models/ml46-dairy-fouling-clog-detection",
        version="1.0.0",
        plugin_class=Ml46DairyFoulingClogDetectionPlugin,
        predict_request_type=Ml46Dairy_Request,
        predict_response_type=Ml46Dairy_Response,
        extra_predict_exceptions=(InsufficientTelemetryHistoryError, InvalidTelemetryInputError),
        train_request_type=Ml46Dairy_TrainReq,
        train_response_type=Ml46Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml47-dairy-dnsl-pasteurization-fault-detection",
        prefix="/models/ml47-dairy-dnsl-pasteurization-fault-detection",
        version="1.0.0",
        plugin_class=Ml47DairyDnslPasteurizationFaultDetectionPlugin,
        predict_request_type=Ml47Dairy_Request,
        predict_response_type=Ml47Dairy_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml47Dairy_TrainReq,
        train_response_type=Ml47Dairy_TrainResp,
    ),
    ModelEntry(
        model_id="ml48-dairy-dnsl-critical-point-detection",
        prefix="/models/ml48-dairy-dnsl-critical-point-detection",
        version="1.0.0",
        plugin_class=Ml48DairyDnslCriticalPointDetectionPlugin,
        predict_request_type=Ml48Dairy_Request,
        predict_response_type=Ml48Dairy_Response,
        train_request_type=Ml48Dairy_TrainReq,
        train_response_type=Ml48Dairy_TrainResp,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml9-cereals-infestation-sequence-classifier",
        prefix="/models/ml9-cereals-infestation-sequence-classifier",
        version="1.0.0",
        plugin_class=Ml9CerealsInfestationSequenceClassifierPlugin,
        predict_request_type=Ml9Cereals_Request,
        predict_response_type=Ml9Cereals_Response,
        extra_predict_exceptions=(InsufficientSequenceHistoryError,),
        train_request_type=Ml9Cereals_TrainReq,
        train_response_type=Ml9Cereals_TrainResp,
    ),
    ModelEntry(
        model_id="ml45-cereals-dnsl-critical-point-detection",
        prefix="/models/ml45-cereals-dnsl-critical-point-detection",
        version="1.0.0",
        plugin_class=Ml45CerealsDnslCriticalPointDetectionPlugin,
        predict_request_type=Ml45_Request,
        predict_response_type=Ml45_Response,
        extra_predict_exceptions=(InsufficientWindowHistoryError,),
        train_request_type=Ml45_TrainReq,
        train_response_type=Ml45_TrainResp,
    ),
    ModelEntry(
        model_id="ml37-wine-press-predictive-maintenance",
        prefix="/models/ml37-wine-press-predictive-maintenance",
        version="1.1.0",
        plugin_class=Ml37WinePressPredictiveMaintenancePlugin,
        predict_request_type=Ml37Wine_Request,
        predict_response_type=Ml37Wine_Response,
        extra_predict_exceptions=(DataContractError,),
        train_request_type=Ml37Wine_TrainReq,
        train_response_type=Ml37Wine_TrainResp,
    ),
    ModelEntry(
        model_id="ml40-meat-refrigeration-aeration-fault-diagnosis",
        prefix="/models/ml40-meat-refrigeration-aeration-fault-diagnosis",
        version="1.0.0",
        plugin_class=Ml40MeatRefrigerationAerationFaultDiagnosisPlugin,
        predict_request_type=Ml40Meat_Request,
        predict_response_type=Ml40Meat_Response,
        extra_predict_exceptions=(InsufficientCycleHistoryError, UnknownDiagnosisSystemError),
        train_request_type=Ml40Meat_TrainReq,
        train_response_type=Ml40Meat_TrainResp,
    ),
    ModelEntry(
        model_id="ml28-meat-neuroevolutionary-raw-materials-prediction",
        prefix="/models/ml28-meat-neuroevolutionary-raw-materials-prediction",
        version="1.0.0",
        plugin_class=Ml28MeatNeuroevolutionaryRawMaterialsPredictionPlugin,
        predict_request_type=Ml28Meat_Request,
        predict_response_type=Ml28Meat_Response,
        extra_predict_exceptions=(),
    ),
    ModelEntry(
        model_id="ml43-cereals-dnsl-anomaly-fault-detection",
        prefix="/models/ml43-cereals-dnsl-anomaly-fault-detection",
        version="1.0.0",
        plugin_class=Ml43CerealsDnslAnomalyFaultDetectionPlugin,
        predict_request_type=Ml43Cereals_Request,
        predict_response_type=Ml43Cereals_Response,
        extra_predict_exceptions=(InsufficientSensorWindowError,),
        train_request_type=Ml43Cereals_TrainReq,
        train_response_type=Ml43Cereals_TrainResp,
    ),
    ModelEntry(
        model_id="ml3-wine-disease-pest-forecast",
        prefix="/models/ml3-wine-disease-pest-forecast",
        version="1.0.0",
        plugin_class=Ml3WineDiseasePestForecastPlugin,
        predict_request_type=Ml3Wine_Request,
        predict_response_type=Ml3Wine_Response,
        extra_predict_exceptions=(),
        train_request_type=Ml3Wine_TrainReq,
        train_response_type=Ml3Wine_TrainResp,
    ),
    ModelEntry(
        model_id="ml21-cereals-price-spatial",
        prefix="/models/ml21-cereals-price-spatial",
        version="1.0.0",
        plugin_class=Ml21CerealsPriceSpatialPlugin,
        predict_request_type=Ml21Cereals_Request,
        predict_response_type=Ml21Cereals_Response,
        train_request_type=Ml21Cereals_TrainReq,
        train_response_type=Ml21CerealsTrainResp,
        extra_predict_exceptions=(DataContractError,),
    ),
    ModelEntry(
        model_id="ml16-meat-raw-material-price-alert",
        prefix="/models/ml16-meat-raw-material-price-alert",
        version="1.0.0",
        plugin_class=Ml16MeatRawMaterialPriceAlertPlugin,
        predict_request_type=Ml16_Request,
        predict_response_type=Ml16_Response,
        extra_predict_exceptions=(InsufficientRowsError,),
        train_request_type=Ml16_TrainReq,
        train_response_type=Ml16_TrainResp,
    ),
    ModelEntry(
        model_id="ml15-wine-ipi-price-forecast",
        prefix="/models/ml15-wine-ipi-price-forecast",
        version="1.0.0",
        plugin_class=Ml15WineIpiPriceForecastPlugin,
        predict_request_type=Ml15_Request,
        predict_response_type=Ml15_Response,
        extra_predict_exceptions=(MissingRequiredFeatureError,),
        train_request_type=Ml15_TrainReq,
        train_response_type=Ml15_TrainResp,
    ),
    ModelEntry(
        model_id="ml41-meat-curing-machinery-acoustic-anomaly",
        prefix="/models/ml41-meat-curing-machinery-acoustic-anomaly",
        version="1.0.0",
        plugin_class=Ml41MeatCuringMachineryAcousticAnomalyPlugin,
        predict_request_type=Ml41_Request,
        predict_response_type=Ml41_Response,
        extra_predict_exceptions=(
            UnsupportedMachineConfigurationError,
            InvalidAudioError,
        ),
        train_request_type=Ml41_TrainReq,
        train_response_type=Ml41_TrainResp,
    ),
    ModelEntry(
        model_id="ml18-meat-spatial-price-forecast",
        prefix="/models/ml18-meat-spatial-price-forecast",
        version="1.0.0",
        plugin_class=Ml18MeatSpatialPriceForecastPlugin,
        predict_request_type=Ml18_Request,
        predict_response_type=Ml18_Response,
        extra_predict_exceptions=(InsufficientRowsError,),
        train_request_type=Ml18_TrainReq,
        train_response_type=Ml18_TrainResp,
    ),
    ModelEntry(
        model_id="ml19-cereals-cost-forecast",
        prefix="/models/ml19-cereals-cost-forecast",
        version="1.0.0",
        plugin_class=Ml19CerealsCostForecastPlugin,
        predict_request_type=Ml19_Request,
        predict_response_type=Ml19_Response,
        extra_predict_exceptions=(DataContractError,),
        train_request_type=Ml19_TrainReq,
        train_response_type=Ml19_TrainResp,
    ),
    ModelEntry(
        model_id="ml13-wine-price-fluctuation-prediction",
        prefix="/models/ml13-wine-price-fluctuation-prediction",
        version="1.0.0",
        plugin_class=Ml13WinePriceFluctuationPredictionPlugin,
        predict_request_type=Ml13_Request,
        predict_response_type=Ml13_Response,
        extra_predict_exceptions=(InsufficientDataError, DataContractError),
        train_request_type=Ml13_TrainReq,
        train_response_type=Ml13_TrainResp,
    ),
    ModelEntry(
        model_id="ml14-wine-phyto-price-forecast",
        prefix="/models/ml14-wine-phyto-price-forecast",
        version="1.0.0",
        plugin_class=Ml14WinePhytoPriceForecastPlugin,
        predict_request_type=Ml14_Request,
        predict_response_type=Ml14_Response,
        extra_predict_exceptions=(InsufficientDataError,),
        train_request_type=Ml14_TrainReq,
        train_response_type=Ml14_TrainResp,
    ),
    ModelEntry(
        model_id="ml26-wine-sulfite-gru-pso-forecast",
        prefix="/models/ml26-wine-sulfite-gru-pso-forecast",
        version="1.0.0",
        plugin_class=Ml26WineSulfiteGruPsoForecastPlugin,
        predict_request_type=Ml26_Request,
        predict_response_type=Ml26_Response,
        extra_predict_exceptions=(InsufficientSequenceHistoryError, InvalidWineryInputError),
        train_request_type=Ml26_TrainReq,
        train_response_type=Ml26_TrainResp,
    ),
    ModelEntry(
        model_id="ml24-dairy-spatial-price-forecast",
        prefix="/models/ml24-dairy-spatial-price-forecast",
        version="1.0.0",
        plugin_class=Ml24DairySpatialPriceForecastPlugin,
        predict_request_type=Ml24_Request,
        predict_response_type=Ml24_Response,
        extra_predict_exceptions=(
            SeriesContractError,
            UnknownCcaaError,
            InsufficientPriceHistoryError,
        ),
        train_request_type=Ml24_TrainReq,
        train_response_type=Ml24_TrainResp,
    ),
    ModelEntry(
        model_id="ml22-dairy-raw-milk-price-forecast",
        prefix="/models/ml22-dairy-raw-milk-price-forecast",
        version="1.0.0",
        plugin_class=Ml22DairyRawMilkPriceForecastPlugin,
        predict_request_type=Ml22_Request,
        predict_response_type=Ml22_Response,
        extra_predict_exceptions=(Ml22_SourceDataError, Ml22_InsufficientHistoryError),
        train_request_type=Ml22_TrainReq,
        train_response_type=Ml22_TrainResp,
    ),
    ModelEntry(
        model_id="ml38-wine-machinery-fault-detection",
        prefix="/models/ml38-wine-machinery-fault-detection",
        version="1.0.0",
        plugin_class=Ml38WineMachineryFaultDetectionPlugin,
        predict_request_type=Ml38_Request,
        predict_response_type=Ml38_Response,
        extra_predict_exceptions=(UnsupportedOperatingConfigurationError, FeatureContractError),
        train_request_type=Ml38_TrainReq,
        train_response_type=Ml38_TrainResp,
    ),
    ModelEntry(
        model_id="ml29-meat-raw-material-surplus-prediction",
        prefix="/models/ml29-meat-raw-material-surplus-prediction",
        version="1.0.0",
        plugin_class=Ml29MeatRawMaterialSurplusPredictionPlugin,
        predict_request_type=Ml29_Request,
        predict_response_type=Ml29_Response,
        extra_predict_exceptions=(SurplusInputContractError, NonPositiveAssignedRawMaterialError),
        train_request_type=Ml29_TrainReq,
        train_response_type=Ml29_TrainResp,
    ),
]
