"""Constants for ml22 — raw milk price forecast for Spain (milk_v15: GRU + attention + XGBoost /
LightGBM / CatBoost ensemble, horizons 4, 12 and 26 weeks).

Sources (inbox/a22/codigo/): src/features/base_dataset_reduced.py (sources and weekly calendar),
src/features/milk_features.py (features), scripts/train_v15_milk_price_regression_reduced.py
(hyperparameters, literal constants of the script), config/config.yaml (data.* and
training.random_seed) and scripts/infer_v15_milk_price.py (output contract). See
inbox/a22/manifest.yaml.
"""

MODEL_ID = "ml22-dairy-raw-milk-price-forecast"
ARTIFACT_FOLDER_NAME = "ml22_dairy_raw_milk_price_forecast"
VERSION = "1.0.0"
FRAMEWORK = ("keras==3.15.1 (backend tensorflow), xgboost, lightgbm==4.7.0, catboost==1.2.10, "
             "scikit-learn")
MLFLOW_ARTIFACT_PATH = "model"

# ── Artifact layout (models/artifacts/milk_v15_prod_20261005_180837/, copied bit for bit) ─────
REDUCER_FILENAME = "feature_reducer_reduced.joblib"
REDUCED_DATASET_FILENAME = "reduced_dataset.csv"
RESULTS_FILENAME = "results_v15_milk_reduced.json"
RUN_MANIFEST_FILENAME = "run_manifest.json"
FOLD_NAME = "fold_1"   # the production artifact (--eval-scheme final) has one fold per horizon
FOLD_METADATA = "metadata.json"
FOLD_SCALER = "feature_scaler.joblib"
FOLD_EMBEDDING_PCA = "embedding_pca.joblib"
FOLD_DRNN = "drnn_model.keras"
FOLD_ENCODER = "drnn_encoder.keras"
FOLD_XGB = "xgb_regressor.json"
FOLD_LGBM = "lgbm_regressor.txt"
FOLD_CATBOOST = "catboost_regressor.cbm"
FOLD_BOUNDS = "outlier_bounds.json"
FOLD_HOLDOUT = "holdout_predictions.csv"


def fold_file(horizon: str, name: str, fold: str = FOLD_NAME) -> str:
    """Relative path of one fold file inside the artifact, e.g. fold_models/4w/fold_1/x.json."""
    return f"fold_models/{horizon}/{fold}/{name}"


# ── Source files (the canonical files written by scripts/ingest_v15_sources.py --apply) ─────
DATA_DIRNAME = "data"
MILK_FILENAME = "milk_prices.csv"                  # date;price  (dd.mm.yyyy, monthly, day 1)
MILK_STATUS_FILENAME = "milk_prices_status.json"   # {"provisional_months": [...]}
DAIRY_FILENAME = "dairy_product_prices.csv"        # ;BUTTER;SMP;... (dd/mm/yyyy, weekly, Sunday)
CORN_FILENAME = "US_Corn-Futures.csv"              # fecha;ultimo;...  (daily)
BRENT_FILENAME = "Brent_Oil-Futures.csv"
SOURCE_FILENAMES = (MILK_FILENAME, DAIRY_FILENAME, CORN_FILENAME, BRENT_FILENAME)


def data_file(name: str) -> str:
    """Relative path of a source file inside the artifact (data/<name>)."""
    return f"{DATA_DIRNAME}/{name}"


# ── Weekly calendar and causal alignment (base_dataset_reduced.py) ───────────────────────────
TARGET_COL = "milk_price"
DAIRY_PRODUCTS = {"SMP": "dairy_smp", "BUTTER": "dairy_butter"}
DAIRY_PRODUCT_COLS = ["dairy_smp", "dairy_butter"]
FUTURES = {"corn": CORN_FILENAME, "brent": BRENT_FILENAME}
BASE_COLS = ["fecha", "milk_price", "dairy_smp", "dairy_butter", "fut_corn_close",
             "fut_brent_close"]
TRAIN_START_DATE = "2006-01-21"     # same first week as v14 (ablation on the same folds)
MERGE_TOLERANCE_DAYS = 10
PUBLICATION_LAG_MONTHS = 1          # month M is available from day 1 of M+2
CALENDAR_ANCHOR = "1977-01-01"      # Saturday; historical weekly grid

# ── Inference output (infer_v15_milk_price.py) ───────────────────────────────────────────────
HORIZONS = {"4w": 4, "12w": 12, "26w": 26}
VALIDATION = {   # MAE vs persistence: walk-forward milk_v15_wf_per_fold_20261005_180837,
                 # confirmation 2024–2026 milk_v15_confirm2_per_fold_20261005_161545
    "4w": "walk-forward: -16,7 % MAE vs persistencia (7/8 folds); confirmación 2024-2026: -9,8 %",
    "12w": "walk-forward: -41,2 % MAE vs persistencia (8/8 folds); confirmación 2024-2026: -9,9 %",
    "26w": "walk-forward: -31,2 % MAE vs persistencia (8/8 folds); confirmación 2024-2026: +10,6 % "
           "(tendencia alcista sostenida 2024-2025)",
}
# Max age of each source's last value on the cut-off date (dairy: weekly quote dated Sunday and
# published a few days later; futures: daily closes on business days). Milk: month cut-off − 2.
MAX_AGE_DAYS = {"lacteos": 14, "futuros": 7}

# ── Training (train_v15_milk_price_regression_reduced.py, --eval-scheme final --outliers
#    per_fold --ensemble ml: the configuration of milk_v15_prod_20261005_180837) ──────────────
TRAIN_SEED = 42                     # config.yaml training.random_seed
TRAIN_NAN_METHOD = "forward_fill"   # config.yaml data.missing_values.method
TRAIN_NAN_THRESHOLD = 0.2           # config.yaml data.missing_values.threshold
TRAIN_OUTLIER_METHOD = "iqr"        # config.yaml data.outliers.method
TRAIN_OUTLIER_THRESHOLD = 1.5       # config.yaml data.outliers.threshold
TRAIN_SEQ_LEN = 12
TRAIN_GRU_UNITS = 64                # second GRU: TRAIN_GRU_UNITS // 2
TRAIN_DROPOUT = 0.25
TRAIN_RECURRENT_DROPOUT = 0.1
TRAIN_ATTENTION_UNITS = 32
TRAIN_DENSE_UNITS = (64, 32)
TRAIN_EPOCHS = 120
TRAIN_BATCH_SIZE = 32
TRAIN_PATIENCE = 20
TRAIN_LR = 1e-3
TRAIN_LR_FACTOR = 0.5
TRAIN_LR_PATIENCE = 10
TRAIN_MIN_LR = 1e-6
TRAIN_HUBER_DELTA = 2.0
TRAIN_LOSS_WEIGHTS = {"delta": 1.0, "vol": 0.1}
TRAIN_INNER_VAL_RATIO = 0.20
TRAIN_MIN_INNER_VAL = 26
TRAIN_MIN_DRNN_TRAIN_SEQS = 50      # DRNN is trained only with >= 50 train and >= 10 val sequences
TRAIN_MIN_DRNN_VAL_SEQS = 10
TRAIN_EMBEDDING_DIM = 32            # Dense(32) output = encoder embedding
TRAIN_EMBEDDING_PCA = 4
TRAIN_EMBEDDING_PCA_SEED = 42
TRAIN_ZSCORE_EXTREME = 2.0          # n_extreme = #|z| > 2
TRAIN_XGB_PARAMS = {
    "n_estimators": 1000, "max_depth": 5, "learning_rate": 0.02, "subsample": 0.8,
    "colsample_bytree": 0.7, "min_child_weight": 5, "reg_alpha": 0.3, "reg_lambda": 2.0,
    "gamma": 0.1, "objective": "reg:squarederror", "eval_metric": "mae",
    "early_stopping_rounds": 50, "random_state": 42, "n_jobs": -1, "verbosity": 0,
}
TRAIN_LGBM_PARAMS = {
    "n_estimators": 1000, "max_depth": 5, "learning_rate": 0.02, "subsample": 0.8,
    "colsample_bytree": 0.7, "min_child_weight": 5, "reg_alpha": 0.3, "reg_lambda": 2.0,
    "random_state": 42, "n_jobs": -1, "verbosity": -1,
}
TRAIN_LGBM_EARLY_STOPPING = 50
TRAIN_CATBOOST_PARAMS = {
    "iterations": 1000, "depth": 5, "learning_rate": 0.02, "l2_leaf_reg": 3.0,
    "random_seed": 42, "verbose": 0, "early_stopping_rounds": 50,
    "allow_writing_files": False,   # plugin: no catboost_info/ in the server's working dir
}
# Walk-forward evidence scheme (not exposed by /train: it does not produce the served model).
TRAIN_WF_FOLDS = 8
TRAIN_WF_MIN_TRAIN = 300
TRAIN_WF_VAL_SIZE = 52


def fold_seed(horizon_weeks: int, fold_index: int) -> int:
    """GLOBAL_SEED + hw * 100 + fold_i (train_v15...: the final model uses 442, 1242, 2642)."""
    return TRAIN_SEED + horizon_weeks * 100 + fold_index


# ── Metrics reported by the AI team (viz_v15_20261006_102055/report.json = memoria Tablas 9, 13,
#    14 and 16). Reference, not a verifiable case. ───────────────────────────────────────────
METRICS_REPORTED = {
    "walk_forward_8x52": {
        "4w": {"mae": 0.4601, "mape_pct": 1.168, "rmse": 0.6405, "r2": 0.7532, "dir_acc": 0.7043,
               "mae_persistencia": 0.5523, "reduccion_mae_pct": 16.70, "folds_ganados": "7/8"},
        "12w": {"mae": 0.8959, "mape_pct": 2.094, "rmse": 1.1145, "r2": 0.5248, "dir_acc": 0.8606,
                "mae_persistencia": 1.5242, "reduccion_mae_pct": 41.22, "folds_ganados": "8/8"},
        "26w": {"mae": 1.8185, "mape_pct": 4.083, "rmse": 2.0864, "r2": -0.5104,
                "dir_acc": 0.7957, "mae_persistencia": 2.6419, "reduccion_mae_pct": 31.17,
                "folds_ganados": "8/8"},
    },
    "confirmacion_2024_2026": {
        "4w": {"mae": 0.558, "mae_persistencia": 0.619, "variacion_mae_pct": -9.8,
               "mape_pct": 1.15},
        "12w": {"mae": 1.537, "mae_persistencia": 1.706, "variacion_mae_pct": -9.9,
                "mape_pct": 3.12},
        "26w": {"mae": 3.187, "mae_persistencia": 2.881, "variacion_mae_pct": 10.6,
                "mape_pct": 6.41},
    },
    "criterio_exito": "MAPE a 4 semanas <= 1,5 % y mejorar a la persistencia en MAE",
}
