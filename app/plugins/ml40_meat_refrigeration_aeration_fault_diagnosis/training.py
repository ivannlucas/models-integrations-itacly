"""Retraining logic for ml40 — faithful port of src/training/{refrig,aireado}_trainer.py.

Reproduces the AI team's original training procedure (stratified 80/20 split by run_id,
per-system hyperparameters from config.yaml, expert sample weights and StandardScaler for
refrigeration, no scaler for aeration) on a user-provided labeled CSV. Hold-out metrics are
computed with the FULL production pipeline (RF + neurosymbolic rules + per-run vote) so they
are comparable with the memoria's Tabla 4.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis import postprocessing
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.constants import (
    MODEL_PARAMS,
    REFRIGERACION_BINARY_COLS,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)

# Columns refrig_trainer.py drops before training (the rest of the engineered frame are features).
_REFRIGERACION_DROP_COLS = ["fault_numeric", "fault", "run_id", "fault_id", "time_min",
                            "T_cond_sat", "T_cab_meas", "P_suc_bar"]


def _split_by_run(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 stratified split over whole cycles, as both original trainers do."""
    train_mask = _train_run_mask(df["run_id"], df[target])
    return df[train_mask].copy(), df[~train_mask].copy()


def _train_run_mask(run_ids: pd.Series, labels: pd.Series) -> pd.Series:
    """Rows of the training cycles of the 80/20 stratified split by run_id (_split_by_run)."""
    run_labels = labels.groupby(run_ids).first()
    train_runs, _ = train_test_split(
        run_labels.index, test_size=0.2, random_state=42, stratify=run_labels,
    )
    return run_ids.isin(train_runs)


def _compute_sample_weights(df: pd.DataFrame, target_col: str = "fault_numeric") -> np.ndarray:
    """Balanced class weights x expert pressure multipliers (refrig_trainer.py)."""
    return _sample_weights(df[target_col], df["early_P_dis_error"], df["mean_P_dis_bar"])


def _sample_weights(
    labels: pd.Series, early_p_dis_error: pd.Series, mean_p_dis_bar: pd.Series
) -> np.ndarray:
    """_compute_sample_weights over the three columns it reads, without a frame."""
    classes = np.unique(labels)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    weights = labels.map(dict(zip(classes, class_weights))).values.copy()

    p_dis_threshold = mean_p_dis_bar.quantile(0.90)
    early_error_threshold = early_p_dis_error.quantile(0.90)
    weights *= np.where(early_p_dis_error > early_error_threshold, 1.5, 1.0)
    weights *= np.where(mean_p_dis_bar > p_dis_threshold, 1.2, 1.0)
    return weights


def _fit_scale_in_place(x_train: pd.DataFrame, numerical_cols: list[str]) -> StandardScaler:
    """Fit the StandardScaler on ``numerical_cols`` and scale those columns of ``x_train``.

    scaler.transform(X) is X -= mean_; X /= scale_ on a float64 copy of all columns at once;
    column by column gives the same values without that extra copy of the features.
    """
    scaler = StandardScaler().fit(x_train[numerical_cols])
    for i, col in enumerate(numerical_cols):
        values = x_train[col].to_numpy(dtype=np.float64)
        x_train[col] = (values - scaler.mean_[i]) / scaler.scale_[i]
    return scaler


def _train_refrigeration(
    df: pd.DataFrame,
) -> tuple[RandomForestClassifier, StandardScaler, pd.DataFrame, dict]:
    """Port of train_refrigeration: returns (model, scaler, test_df, train_stats).

    Same procedure and results as the original (copy, dropna, split, drop, copy, scale), but
    without its whole-frame copies: with the full delivered dataset (~1.2 M training rows)
    they took the training child to ~7.5 GiB, ~3.6 without them. Only the training features
    are copied, once, and scaled in place; ``df`` itself is never modified.
    """
    labels = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    labelled = labels.notna()
    if not labelled.any():
        raise ValueError(f"No hay datos para entrenar en la columna {TARGET_COLUMN}")
    if not labelled.all():
        df = df[labelled]
        labels = labels[labelled]
    labels = labels.astype(int)

    train_mask = _train_run_mask(df["run_id"], labels)
    test_df = df[~train_mask].assign(fault_numeric=labels[~train_mask])

    feature_cols = [c for c in df.columns if c not in _REFRIGERACION_DROP_COLS]
    x_train = df.loc[train_mask, feature_cols]
    y_train = labels[train_mask]

    sample_weights = _sample_weights(
        y_train, df.loc[train_mask, "early_P_dis_error"], df.loc[train_mask, "mean_P_dis_bar"]
    )
    # Statistics of the unscaled features, as the original (it scaled a copy).
    stats = {"mean": x_train.mean().to_dict(), "std": x_train.std().to_dict()}

    scaler = _fit_scale_in_place(
        x_train, [c for c in feature_cols if c not in REFRIGERACION_BINARY_COLS]
    )

    model = RandomForestClassifier(**MODEL_PARAMS["refrigeracion"])
    model.fit(x_train, y_train, sample_weight=sample_weights)
    return model, scaler, test_df, stats


def _train_aireado(df: pd.DataFrame) -> tuple[RandomForestClassifier, None, pd.DataFrame, dict]:
    """Port of train_aireado: returns (model, None, test_df, train_stats)."""
    features = [col for col in df.columns if col not in ["run_id", "time_min", "fault_id", "fault"]]
    train_df, test_df = _split_by_run(df, TARGET_COLUMN)

    x_train = train_df[features]
    y_train = train_df[TARGET_COLUMN]

    model = RandomForestClassifier(**MODEL_PARAMS["aireado"])
    model.fit(x_train, y_train)

    stats = {"mean": x_train.mean().to_dict(), "std": x_train.std().to_dict()}
    return model, None, test_df, stats


def train_system(engineered_df: pd.DataFrame, system: str, thresholds: dict) -> dict:
    """Train one subsystem from an engineered, labeled frame and evaluate the full pipeline.

    Returns {model, scaler, stats, metrics, n_samples, n_runs_train, n_runs_test}.
    """
    if system == "refrigeracion":
        model, scaler, test_df, stats = _train_refrigeration(engineered_df)
    else:
        model, scaler, test_df, stats = _train_aireado(engineered_df)

    test_df = test_df.reset_index(drop=True)
    y_true = pd.to_numeric(test_df[TARGET_COLUMN], errors="coerce").astype(int)
    y_ml, _ = postprocessing.run_inference(model, scaler, test_df, system)
    y_ns = postprocessing.apply_neurosymbolic_rules(test_df, y_ml, system, thresholds)
    y_final = postprocessing.apply_run_voting(test_df, y_ns)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_final)),
        "f1_macro": float(f1_score(y_true, y_final, average="macro", zero_division=0)),
        "precision_macro": float(
            precision_score(y_true, y_final, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_true, y_final, average="macro", zero_division=0)),
    }
    n_runs_test = int(test_df["run_id"].nunique())
    n_runs_train = int(engineered_df["run_id"].nunique()) - n_runs_test
    logger.info(
        "ml40 train_system(%s) — n_train_rows=%d n_runs_train=%d n_runs_test=%d f1_macro=%.4f",
        system, len(engineered_df) - len(test_df), n_runs_train, n_runs_test, metrics["f1_macro"],
    )
    return {
        "model": model,
        "scaler": scaler,
        "stats": stats,
        "metrics": metrics,
        "n_samples": int(len(engineered_df) - len(test_df)),
        "n_runs_train": n_runs_train,
        "n_runs_test": n_runs_test,
    }
