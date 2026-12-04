"""Selección temporal, entrenamiento final y evaluación auditable (núcleo para el refit).

Verbatim extract of inbox/a29/codigo/src/training/trainer.py (tag v3.1, sha256
b3f2f144cd1db2893c7157a1933af064fe17058f15fab9280122a62aacab3ea7): the split, the model pipeline
and the metric formulas the /train refit uses, copied unchanged. Only the imports change. The
candidate comparison, robustness seeds, plots and evidence CSVs of the original are not ported
(/train refits the selected Gradient Boosting only; manifest known_issues KI-11).
"""
# The body below is kept byte-identical to the delivery: _review_metrics takes alert_config and
# never uses it upstream, so the signature is preserved instead of "fixed".
# pylint: disable=unused-argument

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor.postprocess import (
    balance_rule_kg,
    daily_rank,
    relevance_threshold_kg,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor.preprocess import (
    ENGINEERED_NUMERIC_COLUMNS,
    add_model_features,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    PREDICTOR_COLUMNS,
)


TARGET_KG = "excedente_post_transformacion_kg"
TARGET_CLASS = "excedente_relevante"
TARGET_DENOMINATOR = "cantidad_mp_asignada_kg"
DEMAND_COLUMNS = ("demanda_compatible_72h_kg", "ratio_demanda_compatible")


def _relative_target(data: pd.DataFrame) -> np.ndarray:
    """Expresa el excedente como fracción de la materia prima asignada."""
    denominator = data[TARGET_DENOMINATOR].to_numpy(dtype=float)
    if np.any(denominator <= 0.0):
        raise ValueError("La materia prima asignada debe ser positiva.")
    return data[TARGET_KG].to_numpy(dtype=float) / denominator


def _preprocessor(exclude: tuple[str, ...] = ()) -> Pipeline:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            (
                "numeric",
                numeric_pipeline,
                [
                    column
                    for column in NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
                    if column not in exclude
                ],
            ),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        [
            (
                "feature_engineering",
                FunctionTransformer(add_model_features, validate=False),
            ),
            ("columns", columns),
        ]
    )


def _model_pipeline(model: Any, exclude: tuple[str, ...] = ()) -> Pipeline:
    return Pipeline([("preprocessor", _preprocessor(exclude)), ("model", model)])


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Crea train/validation/test por días completos y sin solapamientos."""
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("Las fracciones de train y validation deben ser positivas.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Debe quedar una fracción positiva para test.")
    dates = pd.to_datetime(data["fecha_produccion"])
    unique_dates = np.sort(dates.unique())
    train_position = max(1, int(len(unique_dates) * train_fraction))
    validation_position = max(
        train_position + 1,
        int(len(unique_dates) * (train_fraction + validation_fraction)),
    )
    validation_position = min(validation_position, len(unique_dates) - 1)
    validation_start = pd.Timestamp(unique_dates[train_position])
    test_start = pd.Timestamp(unique_dates[validation_position])
    train = data.loc[dates < validation_start].copy()
    validation = data.loc[(dates >= validation_start) & (dates < test_start)].copy()
    test = data.loc[dates >= test_start].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Alguno de los splits temporales está vacío.")
    cutoffs = {
        "validation_start": validation_start.strftime("%Y-%m-%d"),
        "test_start": test_start.strftime("%Y-%m-%d"),
    }
    return train, validation, test, cutoffs


def _regression_metrics(
    y_true: pd.Series | np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.maximum(0.0, np.asarray(prediction, dtype=float))
    denominator = max(float(np.abs(actual).sum()), 1e-9)
    return {
        "mae_kg": mean_absolute_error(actual, predicted),
        "rmse_kg": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": r2_score(actual, predicted),
        "wape": float(np.abs(actual - predicted).sum() / denominator),
        "bias_kg": float(np.mean(predicted - actual)),
    }


def _relative_metrics(
    y_true: pd.Series | np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.maximum(0.0, np.asarray(prediction, dtype=float))
    return {
        "mae_percentage_points": 100.0 * mean_absolute_error(actual, predicted),
        "rmse_percentage_points": 100.0 * float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "r2_ratio": r2_score(actual, predicted),
        "bias_percentage_points": 100.0 * float(np.mean(predicted - actual)),
    }


def _derived_alert_metrics(
    data: pd.DataFrame,
    prediction_kg: np.ndarray,
    alert_config: dict[str, float],
) -> dict[str, float]:
    """Evalúa la alerta reglada; el índice de riesgo no es una probabilidad."""
    threshold_kg = relevance_threshold_kg(data, alert_config)
    risk_index = np.maximum(0.0, prediction_kg) / threshold_kg
    prediction = (risk_index >= 1.0).astype(int)
    target = data[TARGET_CLASS]
    return {
        "accuracy": accuracy_score(target, prediction),
        "precision": precision_score(target, prediction, zero_division=0),
        "recall": recall_score(target, prediction, zero_division=0),
        "f1": f1_score(target, prediction, zero_division=0),
        "roc_auc": roc_auc_score(target, risk_index),
        "average_precision": average_precision_score(target, risk_index),
    }


def review_capture(
    data: pd.DataFrame,
    score: np.ndarray,
    daily_capacity: int,
) -> float:
    """Fracción de los kg de excedente real que caen en el top-K diario."""
    actual = data[TARGET_KG].to_numpy(dtype=float)
    selected = daily_rank(data["fecha_produccion"], score) <= daily_capacity
    return float(actual[selected].sum() / max(actual.sum(), 1e-9))


def _review_metrics(
    data: pd.DataFrame,
    prediction_kg: np.ndarray,
    alert_config: dict[str, float],
    daily_capacity: int,
) -> dict[str, float]:
    """Compara la lista diaria del modelo con la regla de balance y el oráculo."""
    actual = data[TARGET_KG].to_numpy(dtype=float)
    selected = daily_rank(data["fecha_produccion"], prediction_kg) <= daily_capacity
    model = review_capture(data, prediction_kg, daily_capacity)
    rule = review_capture(data, balance_rule_kg(data), daily_capacity)
    oracle = review_capture(data, actual, daily_capacity)
    return {
        "daily_capacity": daily_capacity,
        "fraction_orders_reviewed": float(selected.mean()),
        "capture_model": model,
        "capture_balance_rule": rule,
        "capture_oracle": oracle,
        "capture_ratio_vs_balance_rule": model / max(rule, 1e-9),
        "capture_fraction_of_oracle": model / max(oracle, 1e-9),
        "precision_relevant_in_reviewed": float(
            data[TARGET_CLASS].to_numpy()[selected].mean()
        ),
    }


def _evaluate_model(
    model: Pipeline,
    data: pd.DataFrame,
    alert_config: dict[str, float],
    daily_capacity: int,
) -> dict[str, dict[str, float]]:
    actual_ratio = _relative_target(data)
    prediction_ratio = np.maximum(0.0, model.predict(data[PREDICTOR_COLUMNS]))
    prediction_kg = prediction_ratio * data[TARGET_DENOMINATOR].to_numpy(dtype=float)
    return {
        "regression_relative": _relative_metrics(actual_ratio, prediction_ratio),
        "regression_total_kg": _regression_metrics(data[TARGET_KG], prediction_kg),
        "review_list": _review_metrics(
            data, prediction_kg, alert_config, daily_capacity
        ),
        "relevance_threshold_classification": _derived_alert_metrics(
            data, prediction_kg, alert_config
        ),
    }


def _predict_kg(model: Pipeline, data: pd.DataFrame) -> np.ndarray:
    ratio = np.maximum(0.0, model.predict(data[PREDICTOR_COLUMNS]))
    return ratio * data[TARGET_DENOMINATOR].to_numpy(dtype=float)
