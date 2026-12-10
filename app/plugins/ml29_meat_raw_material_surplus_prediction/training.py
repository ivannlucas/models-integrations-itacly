"""Retraining for ml29: refit of the selected Gradient Boosting, as ``trainer.train_and_evaluate``.

Ported from inbox/a29/codigo/src/training/trainer.py (v3.1):

1. the same data preparation as ``preprocess_dataset`` (dates, numeric columns, duplicates by
   ``id_orden``, chronological order) — the original trains from that processed CSV;
2. ``chronological_split`` 60/20/20 by whole days (config.yaml ``split``);
3. the selected pipeline (FunctionTransformer(add_model_features) → ColumnTransformer →
   HistGradientBoostingRegressor with the hyperparameters of trainer.py) fitted on train and
   scored on validation (Tabla 13 of the memoria), then refitted on train + validation and
   scored once on test (Tabla 17/18), with the original metric formulas;
4. the same bundle layout as the delivered ``modelo_excedentes.joblib``.

The 5-candidate comparison, the ablation, the 5-seed robustness run and the evidence CSVs/plots
are not repeated: /train refits the architecture that is served (manifest KI-11).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor import trainer_core
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor.postprocess import (
    relevance_threshold_kg,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor.preprocess import (
    preprocess_dataset,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    DATE_COLUMN,
    DEFAULT_ALERT,
    DEFAULT_REVIEW,
    ID_COLUMN,
    PREDICTION_MODE,
    PREDICTOR_COLUMNS,
    REGRESSOR_NAME,
    TARGET_CLASS,
    TARGET_DENOMINATOR,
    TARGET_KG,
    TRAIN_HGB_PARAMS,
    TRAIN_MIN_DATES,
    TRAIN_MIN_ORDERS_PER_SPLIT,
    TRAIN_TRAIN_FRACTION,
    TRAIN_VALIDATION_FRACTION,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.inference import normalize_dates

logger = logging.getLogger(__name__)

REQUIRED_TRAIN_COLUMNS = PREDICTOR_COLUMNS + [TARGET_KG]


@dataclass
class TrainResult:
    """Retrained bundle plus the metrics and counts the response and MLflow report."""

    bundle: dict[str, Any]
    metrics: dict[str, float]
    counts: dict[str, int]
    cutoffs: dict[str, str]
    training_time_s: float
    notes: list[str] = field(default_factory=list)


def read_training_csv(data_path: str) -> pd.DataFrame:
    """Read the training CSV (local path or s3://)."""
    with local_file_path(data_path) as local_path:
        return pd.read_csv(local_path)


def prepare_training_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the training table and process it like ``preprocess_dataset``.

    Raises ``ValueError`` (→ 400) with the reason when columns are missing, values cannot be
    parsed, the target or the assigned raw material are invalid, there are fewer than
    ``TRAIN_MIN_DATES`` production days (the chronological split would leave a split empty) or
    a split would have fewer than ``TRAIN_MIN_ORDERS_PER_SPLIT`` orders.
    """
    missing = [col for col in REQUIRED_TRAIN_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"El CSV de entrenamiento no tiene las columnas requeridas: {missing}")
    frame = normalize_dates(data)
    if ID_COLUMN not in frame.columns:
        # preprocess_dataset drops duplicated ids; without ids every row is its own order.
        frame[ID_COLUMN] = [f"fila-{i:06d}" for i in range(len(frame))]
    target = pd.to_numeric(frame[TARGET_KG], errors="coerce")
    if target.isna().any():
        raise ValueError(
            f"{TARGET_KG} tiene {int(target.isna().sum())} valores vacíos o no numéricos."
        )
    if TARGET_CLASS not in frame.columns:
        # Documented definition (memoria 3.3, synthetic.py): excedente >= max(20 kg, 2,5 % MP).
        assigned = pd.to_numeric(frame[TARGET_DENOMINATOR], errors="coerce")
        threshold = relevance_threshold_kg(frame.assign(**{TARGET_DENOMINATOR: assigned}),
                                           DEFAULT_ALERT)
        frame[TARGET_CLASS] = (target.to_numpy(dtype=float) >= threshold).astype(int)
    try:
        processed = preprocess_dataset(frame)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Datos de entrenamiento no válidos: {exc}") from exc
    assigned = processed[TARGET_DENOMINATOR].to_numpy(dtype=float)
    if np.any(~(assigned > 0.0)):
        raise ValueError("La materia prima asignada debe ser positiva en todas las órdenes.")
    n_dates = processed[DATE_COLUMN].nunique()
    if n_dates < TRAIN_MIN_DATES:
        raise ValueError(
            f"Se necesitan órdenes de al menos {TRAIN_MIN_DATES} fechas distintas para la "
            f"partición temporal train/validation/test (hay {n_dates})."
        )
    check_split_sizes(processed)
    return processed


def _split(processed: pd.DataFrame):
    """``chronological_split`` with the configured fractions (config.yaml ``split``)."""
    return trainer_core.chronological_split(
        processed,
        train_fraction=TRAIN_TRAIN_FRACTION,
        validation_fraction=TRAIN_VALIDATION_FRACTION,
    )


def check_split_sizes(processed: pd.DataFrame) -> None:
    """Raise ``ValueError`` if a split would have fewer than ``TRAIN_MIN_ORDERS_PER_SPLIT`` orders.

    With a one-order validation or test split the metrics are degenerate (R² undefined, WAPE
    dividing by ~0) and the retrained model would be stored in MLflow without warning.
    """
    train, validation, test, _ = _split(processed)
    sizes = {"train": len(train), "validation": len(validation), "test": len(test)}
    small = {name: size for name, size in sizes.items() if size < TRAIN_MIN_ORDERS_PER_SPLIT}
    if small:
        raise ValueError(
            f"La partición temporal por días deja splits con menos de "
            f"{TRAIN_MIN_ORDERS_PER_SPLIT} órdenes: {small}. Se necesitan más órdenes por fecha "
            f"o más fechas."
        )


def build_pipeline():
    """The selected pipeline of trainer._candidate_regressors(seed)["Gradient Boosting"]."""
    # pylint: disable-next=protected-access  # verbatim private helper of the original trainer
    return trainer_core._model_pipeline(HistGradientBoostingRegressor(**TRAIN_HGB_PARAMS))


def _score(model, data: pd.DataFrame, prefix: str, notes: list[str]) -> dict[str, float]:
    """Metrics of ``model`` on ``data`` with the original formulas (``_evaluate_model``)."""
    # pylint: disable=protected-access  # verbatim private helpers of the original trainer
    actual_ratio = trainer_core._relative_target(data)
    prediction_ratio = np.maximum(0.0, model.predict(data[PREDICTOR_COLUMNS]))
    prediction_kg = prediction_ratio * data[TARGET_DENOMINATOR].to_numpy(dtype=float)
    relative = trainer_core._relative_metrics(actual_ratio, prediction_ratio)
    total = trainer_core._regression_metrics(data[TARGET_KG], prediction_kg)
    review = trainer_core._review_metrics(
        data, prediction_kg, DEFAULT_ALERT, DEFAULT_REVIEW["daily_capacity"]
    )
    metrics = {
        f"{prefix}_mae_pp": relative["mae_percentage_points"],
        f"{prefix}_rmse_pp": relative["rmse_percentage_points"],
        f"{prefix}_r2_ratio": relative["r2_ratio"],
        f"{prefix}_bias_pp": relative["bias_percentage_points"],
        f"{prefix}_mae_kg": total["mae_kg"],
        f"{prefix}_rmse_kg": total["rmse_kg"],
        f"{prefix}_r2_kg": total["r2"],
        f"{prefix}_wape": total["wape"],
        f"{prefix}_bias_kg": total["bias_kg"],
        f"{prefix}_capture_model": review["capture_model"],
        f"{prefix}_capture_balance_rule": review["capture_balance_rule"],
        f"{prefix}_capture_oracle": review["capture_oracle"],
        f"{prefix}_fraction_orders_reviewed": review["fraction_orders_reviewed"],
        f"{prefix}_precision_relevant_in_reviewed": review["precision_relevant_in_reviewed"],
    }
    if data[TARGET_CLASS].nunique() > 1:
        alert = trainer_core._derived_alert_metrics(data, prediction_kg, DEFAULT_ALERT)
        metrics.update({f"{prefix}_threshold_{key}": value for key, value in alert.items()})
    else:
        notes.append(
            f"{prefix}: una sola clase de {TARGET_CLASS}; no se calculan las métricas de umbral."
        )
    if float(np.abs(data[TARGET_KG].to_numpy(dtype=float)).sum()) <= 0.0:
        notes.append(f"{prefix}: el excedente real suma 0 kg; {prefix}_wape no es interpretable.")
    metrics = {key: float(value) for key, value in metrics.items()}
    undefined = sorted(key for key, value in metrics.items() if not np.isfinite(value))
    if undefined:
        notes.append(f"{prefix}: métricas no definidas con estos datos: {undefined}.")
    return metrics


def _bundle(model, cutoffs: dict[str, str]) -> dict[str, Any]:
    """Same layout as the bundle that trainer.train_and_evaluate dumps."""
    return {
        "regressor": model,
        "regressor_name": REGRESSOR_NAME,
        "predictor_columns": list(PREDICTOR_COLUMNS),
        "alert": dict(DEFAULT_ALERT),
        "review": dict(DEFAULT_REVIEW),
        "cutoffs": cutoffs,
        "target": "excedente_relativo_mp_asignada",
        "prediction_mode": PREDICTION_MODE,
        "target_denominator": TARGET_DENOMINATOR,
        "target_definition": (
            "Fraccion de materia prima asignada que queda como excedente "
            "post-transformacion. Los kg se recuperan multiplicando la fraccion "
            "estimada por la cantidad asignada. Cada dia se marcan para revision "
            f"las {DEFAULT_REVIEW['daily_capacity']} ordenes con mas kg estimados que superan "
            f"max({DEFAULT_ALERT['absolute_threshold_kg']:g} kg, "
            f"{100 * DEFAULT_ALERT['assigned_fraction_threshold']:g}% de la MP asignada)."
        ),
    }


def fit_and_evaluate(processed: pd.DataFrame) -> TrainResult:
    """Split, fit on train (→ validation), refit on train+validation (→ test), build bundle."""
    # pylint: disable=protected-access  # verbatim private helpers of the original trainer
    started = time.perf_counter()
    train, validation, test, cutoffs = _split(processed)
    notes: list[str] = []
    development_model = build_pipeline()
    development_model.fit(train[PREDICTOR_COLUMNS], trainer_core._relative_target(train))
    metrics = _score(development_model, validation, "val", notes)

    development = pd.concat([train, validation], ignore_index=True)
    final_model = build_pipeline()
    final_model.fit(development[PREDICTOR_COLUMNS], trainer_core._relative_target(development))
    metrics.update(_score(final_model, test, "test", notes))
    elapsed = time.perf_counter() - started
    counts = {"n_train": len(train), "n_validation": len(validation), "n_test": len(test)}
    logger.info("ml29 refit done in %.1f s — %s, test MAE %.2f kg", elapsed, counts,
                metrics["test_mae_kg"])
    return TrainResult(
        bundle=_bundle(final_model, cutoffs),
        metrics=metrics,
        counts=counts,
        cutoffs=cutoffs,
        training_time_s=elapsed,
        notes=notes,
    )
