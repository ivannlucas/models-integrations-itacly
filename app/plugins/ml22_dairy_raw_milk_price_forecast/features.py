"""Weekly features of ml22 — verbatim port of src/features/milk_features.py plus the reduced
dataset of scripts/infer_v15_milk_price.py (build_reduced) and of the training script (section 1).

IMPORTANT (as in the original): any change here changes the features the models were trained on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    DAIRY_PRODUCT_COLS,
    TARGET_COL,
    TRAIN_NAN_METHOD,
    TRAIN_NAN_THRESHOLD,
    TRAIN_ZSCORE_EXTREME,
)

Z_AGGREGATE_COLS = ("n_extreme", "max_abs_z")


# Verbatim port: the original's intermediate series are kept as they are.
# pylint: disable-next=too-many-locals
def engineer_milk_features(df: pd.DataFrame, dairy_product_cols: list[str]) -> pd.DataFrame:
    """Add the derived weekly features to the aligned base series (milk_features.py, verbatim).

    Works on a copy; ``df`` must be sorted by date and hold fecha, milk_price, the dairy columns
    and fut_corn_close.
    """
    df = df.copy()
    price = df["milk_price"]

    for lag in [1, 2, 4, 8, 12, 26]:
        df[f"milk_mom_{lag}w"] = price.diff(lag)
        df[f"milk_ret_{lag}w"] = price.pct_change(lag)

    for w in [4, 8, 12, 26, 52]:
        df[f"milk_roll_mean_{w}w"] = price.rolling(w).mean()
        df[f"milk_roll_std_{w}w"] = price.rolling(w).std()

    df["milk_accel_4w"] = price.diff(4).diff(4)

    roll_min = price.rolling(52).min()
    roll_max = price.rolling(52).max()
    df["milk_range_pct"] = (price - roll_min) / (roll_max - roll_min + 1e-10)

    delta_p = price.diff()
    gain = delta_p.where(delta_p > 0, 0.0).rolling(14).mean()
    loss_s = (-delta_p.where(delta_p < 0, 0.0)).rolling(14).mean()
    df["milk_rsi_14"] = 100 - (100 / (1 + gain / (loss_s + 1e-10)))

    ema12 = price.ewm(span=12).mean()
    ema26 = price.ewm(span=26).mean()
    macd = ema12 - ema26
    df["milk_macd_hist"] = macd - macd.ewm(span=9).mean()

    sma20 = price.rolling(20).mean()
    std20 = price.rolling(20).std()
    df["milk_bb_pct"] = ((price - (sma20 - 2 * std20))
                         / ((sma20 + 2 * std20) - (sma20 - 2 * std20) + 1e-10))

    sma52 = price.rolling(52).mean()
    df["milk_mean_reversion"] = (price - sma52) / (sma52 + 1e-10)

    vol = price.rolling(8).std()
    vol_median = vol.rolling(52).median()
    df["milk_vol_regime"] = vol / (vol_median + 1e-10)

    for col in dairy_product_cols:
        dp = df[col]
        df[f"{col}_ret4w"] = dp.pct_change(4)
        df[f"{col}_ret12w"] = dp.pct_change(12)
        rm = dp.rolling(52, min_periods=26).mean()
        rs = dp.rolling(52, min_periods=26).std()
        df[f"{col}_z"] = (dp - rm) / (rs + 1e-10)

    for col in dairy_product_cols:
        df[f"ratio_milk_{col.replace('dairy_', '')}"] = price / (df[col] / 100 + 1e-10)

    # Cross-market spreads: of the original's optional columns only fut_corn_close exists in v15.
    if "cebada_price" in df.columns:
        df["ratio_milk_cebada"] = price / (df["cebada_price"] + 1e-10)
    if "fut_corn_close" in df.columns:
        df["ratio_milk_corn"] = price / (df["fut_corn_close"] + 1e-10)
    if "fut_soymeal_close" in df.columns:
        df["ratio_milk_soymeal"] = price / (df["fut_soymeal_close"] + 1e-10)

    week_of_year = df["fecha"].dt.isocalendar().week.astype(float).values
    df["week_sin"] = np.sin(2 * np.pi * week_of_year / 52)
    df["week_cos"] = np.cos(2 * np.pi * week_of_year / 52)
    df["month"] = df["fecha"].dt.month

    return df


def add_z_aggregates(reduced: pd.DataFrame, z_cols: list[str]) -> pd.DataFrame:
    """n_extreme (#|z| > 2) and max_abs_z over the *_z columns, NaN as 0 (in place)."""
    if z_cols:
        z = reduced[z_cols].fillna(0).values
        reduced["n_extreme"] = (np.abs(z) > TRAIN_ZSCORE_EXTREME).sum(axis=1)
        reduced["max_abs_z"] = np.max(np.abs(z), axis=1)
    return reduced


def clip_bounds(reduced: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """Copy of *reduced* with each column clipped to its [lo, hi] (IQR bounds)."""
    out = reduced.copy()
    for col, (lo, hi) in bounds.items():
        out[col] = out[col].clip(lo, hi)
    return out


# ── inference (infer_v15_milk_price.build_reduced) ─────────────────────────────────────────────

def build_reduced(base: pd.DataFrame, reducer: dict) -> pd.DataFrame:
    """Reproduce the training's reduced dataset from the base weekly dataframe.

    Same imputation as training (ffill → bfill, then linear interpolation of leftovers), never
    dropping columns: the artifact needs all of reducer["feat_cols_base"].
    """
    base_cols = [c for c in base.columns if c != "fecha"]
    dairy = [c for c in DAIRY_PRODUCT_COLS if c in reducer["feat_cols_base"]]
    df = engineer_milk_features(base[["fecha"] + base_cols], dairy)

    num = df.select_dtypes(include=[np.number]).columns
    if reducer.get("nan_method", TRAIN_NAN_METHOD) == "interpolate":
        df[num] = df[num].interpolate(method="linear", limit_direction="both")
    else:
        df[num] = df[num].ffill().bfill()
    df[num] = df[num].interpolate(method="linear", limit_direction="both").ffill().bfill()

    target = reducer.get("target_col", TARGET_COL)
    raw_cols = [c for c in reducer["feat_cols_base"] if c not in Z_AGGREGATE_COLS]
    missing = set(raw_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan features esperadas por el artefacto: {sorted(missing)}")
    reduced = df[["fecha", target] + raw_cols].copy()
    add_z_aggregates(reduced, reducer.get("z_cols", []))
    for col, (lo, hi) in reducer.get("outlier_bounds", {}).items():
        reduced[col] = reduced[col].clip(lo, hi)

    reduced = reduced.dropna().reset_index(drop=True)
    return reduced[["fecha", target] + list(reducer["feat_cols_base"])]


def published_month(t: pd.Timestamp) -> pd.Timestamp:
    """Month whose price is published in week t (month M is available from day 1 of M+2)."""
    return (t.to_period("M") - 2).to_timestamp()


# ── training (train_v15_milk_price_regression_reduced.py, section 1) ───────────────────────────

def impute_missing(df_in: pd.DataFrame, method: str = TRAIN_NAN_METHOD,
                   threshold: float = TRAIN_NAN_THRESHOLD) -> tuple[pd.DataFrame, list[str]]:
    """impute_missing of the training script; also returns the columns dropped for > threshold
    NaN (the original prints them)."""
    df = df_in.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    nan_ratio = df[numeric_cols].isna().mean()
    high_nan = nan_ratio[nan_ratio > threshold].index.tolist()
    if high_nan:
        df = df.drop(columns=high_nan)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
    if method == "interpolate":
        df[numeric_cols] = df[numeric_cols].interpolate(method="linear", limit_direction="both")
    else:
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    if df[numeric_cols].isna().sum().sum() > 0:
        df[numeric_cols] = df[numeric_cols].interpolate(
            method="linear", limit_direction="both"
        ).ffill().bfill()
    return df, high_nan


_NUMERIC_DTYPES = ("float64", "int64", "float32", "int32")


TrainingDataset = tuple[pd.DataFrame, list[str], list[str], list[str]]


def build_training_dataset(base: pd.DataFrame) -> TrainingDataset:
    """Training ``reduced`` dataset: (reduced, feat_cols_base, z_cols, dropped_cols).

    build_weekly_milk_dataset_reduced.py writes the features without milk_price and the target
    apart; the training merges them back (target last), imputes, keeps the numeric columns in
    that order and appends n_extreme / max_abs_z. With --outliers per_fold no global clipping is
    applied here (each fold clips its own predictors).
    """
    df = engineer_milk_features(base.sort_values("fecha").reset_index(drop=True),
                                DAIRY_PRODUCT_COLS)
    features = df[[c for c in df.columns if c != TARGET_COL]]
    df = features.merge(df[["fecha", TARGET_COL]], on="fecha", how="left")
    df, dropped = impute_missing(df)

    raw_feat_cols = [c for c in df.columns
                     if c not in {"fecha", TARGET_COL} and str(df[c].dtype) in _NUMERIC_DTYPES]
    reduced = pd.DataFrame({"fecha": df["fecha"], TARGET_COL: df[TARGET_COL]})
    for c in raw_feat_cols:
        reduced[c] = df[c].values
    z_cols = [c for c in reduced.columns if c.endswith("_z")]
    add_z_aggregates(reduced, z_cols)
    reduced = reduced.dropna().reset_index(drop=True)
    feat_cols_base = [c for c in reduced.columns if c not in {"fecha", TARGET_COL}]
    return reduced, feat_cols_base, z_cols, dropped
