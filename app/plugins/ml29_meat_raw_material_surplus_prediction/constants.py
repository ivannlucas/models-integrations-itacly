"""Constants for the ml29 meat raw-material surplus plugin (a29, ENNAP v3.1).

Every value comes from the AI team's delivery (inbox/a29/codigo, tag v3.1): config/config.yaml,
src/data_processing/synthetic.py and src/training/trainer.py. See inbox/a29/manifest.yaml.
"""

MODEL_ID = "ml29-meat-raw-material-surplus-prediction"
ARTIFACT_FOLDER_NAME = "ml29_meat_raw_material_surplus_prediction"
VERSION = "1.0.0"

MODEL_FILENAME = "modelo_excedentes.joblib"  # config.yaml paths.model_artifact
FRAMEWORK = "scikit-learn"
TASK_TYPE = "regression"
REGRESSOR_NAME = "Gradient Boosting"  # bundle["regressor_name"], selected on validation

# ── Data contract (synthetic.py PREDICTOR_COLUMNS / CATEGORICAL_COLUMNS / NUMERIC_COLUMNS) ───
ID_COLUMN = "id_orden"
DATE_COLUMN = "fecha_produccion"
CATEGORICAL_COLUMNS = [
    "familia_producto",
    "tipo_materia_prima",
    "linea_produccion",
    "turno",
    "proveedor_mp",
]
NUMERIC_COLUMNS = [
    "cantidad_mp_asignada_kg",
    "consumo_teorico_receta_kg",
    "tamano_lote_planificado_kg",
    "vida_util_restante_dias",
    "rendimiento_historico_pct",
    "indice_calidad_mp",
    "porcentaje_grasa_mp",
    "indice_cadena_frio",
    "demanda_compatible_72h_kg",
]
PREDICTOR_COLUMNS = [DATE_COLUMN] + CATEGORICAL_COLUMNS + NUMERIC_COLUMNS

TARGET_KG = "excedente_post_transformacion_kg"   # config.yaml data.target_regression
TARGET_CLASS = "excedente_relevante"             # config.yaml data.target_class
TARGET_DENOMINATOR = "cantidad_mp_asignada_kg"   # trainer.TARGET_DENOMINATOR
AUDIT_COLUMN = "excedente_observado_kg_solo_auditoria"
PREDICTION_MODE = "relative_to_assigned_raw_material"

# ── Review policy (config.yaml alert / review; the bundle carries the same values) ──────────
DEFAULT_ALERT = {"absolute_threshold_kg": 20.0, "assigned_fraction_threshold": 0.025}
DEFAULT_REVIEW = {"daily_capacity": 2}

# ── Retraining (trainer.py _candidate_regressors()["Gradient Boosting"], config.yaml) ───────
TRAIN_SEED = 42                      # config.yaml project.seed
TRAIN_TRAIN_FRACTION = 0.60          # config.yaml split.train_fraction
TRAIN_VALIDATION_FRACTION = 0.20     # config.yaml split.validation_fraction
TRAIN_HGB_PARAMS = {
    "learning_rate": 0.045,
    "max_iter": 420,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 16,
    "l2_regularization": 0.40,
    "early_stopping": False,
    "random_state": TRAIN_SEED + 1,  # trainer.py: random_state=seed + 1
}
TRAIN_MIN_DATES = 3  # chronological_split needs a non-empty train, validation and test day
# Orders each split must have: R² (r2_score) is undefined with a single sample, and the
# validation/test metrics of a one-order split are meaningless.
TRAIN_MIN_ORDERS_PER_SPLIT = 2

# ── Metrics of the served model (models/metrics/final_model_metrics.json, memoria Tablas 13/17/18)
REPORTED_METRICS = {
    "test_mae_kg": 25.3619,
    "test_rmse_kg": 37.947,
    "test_r2_kg": 0.7366,
    "test_wape": 0.3877,
    "test_bias_kg": 0.7288,
    "test_mae_pp": 2.1317,
    "test_r2_ratio": 0.6654,
    "test_capture_model": 0.4279,
    "test_capture_balance_rule": 0.2491,
    "test_capture_oracle": 0.4652,
    "test_fraction_orders_reviewed": 0.1864,
    "val_mae_pp": 2.16,
    "val_mae_kg": 24.8132,
    "val_r2_kg": 0.7578,
    "test_samples": 1561,
    "daily_capacity": 2,
    "split": "60/20/20 temporal por días completos",
    "data": "100 % sintéticos: requiere validación con datos reales antes de despliegue",
}
