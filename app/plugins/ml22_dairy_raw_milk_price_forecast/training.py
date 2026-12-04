"""Training for ml22 — port of scripts/train_v15_milk_price_regression_reduced.py.

/train runs the production configuration of the delivered artifact (milk_v15_prod_20261005_180837):
--eval-scheme final --outliers per_fold --ensemble ml, i.e. one model per horizon trained on every
week with an observed target, without holdout. The data path is the original one end to end:
sources → weekly base (build_base_dataframe) → features (build_training_dataset) → per horizon:
inner validation split (last 20 %, >= 26 weeks), IQR clipping fitted on train_sub, StandardScaler
for the GRU sequences, DRNN (GRU + attention, Huber delta loss) → embedding PCA(4) → XGBoost,
LightGBM and CatBoost on the unscaled features + embedding PCs → inverse-MAE ensemble weights on
the inner validation. The walk-forward scheme (8 folds x 52 weeks) is kept for the verification
evidence only (``scheme="walkforward"``); it does not produce the served model.

Plugin adaptations (manifest plugin_adaptations): the DRNN trains on Keras 3 with the torch
backend instead of TensorFlow, and the seeds are local (explicit seeds in the DRNN layers, torch
RNG forked and seeded per fold) instead of the original's global set_global_seed. The result is
reproducible run to run but not bit-identical to the TF artifact (manifest KI-08).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.plugins.ml22_dairy_raw_milk_price_forecast import drnn
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    BASE_COLS,
    DATA_DIRNAME,
    FOLD_BOUNDS,
    FOLD_HOLDOUT,
    FOLD_METADATA,
    FOLD_NAME,
    HORIZONS,
    MILK_STATUS_FILENAME,
    REDUCED_DATASET_FILENAME,
    REDUCER_FILENAME,
    RESULTS_FILENAME,
    RUN_MANIFEST_FILENAME,
    SOURCE_FILENAMES,
    TARGET_COL,
    TRAIN_BATCH_SIZE,
    TRAIN_CATBOOST_PARAMS,
    TRAIN_EMBEDDING_DIM,
    TRAIN_EMBEDDING_PCA,
    TRAIN_EMBEDDING_PCA_SEED,
    TRAIN_EPOCHS,
    TRAIN_HUBER_DELTA,
    TRAIN_INNER_VAL_RATIO,
    TRAIN_LGBM_EARLY_STOPPING,
    TRAIN_LGBM_PARAMS,
    TRAIN_LOSS_WEIGHTS,
    TRAIN_LR,
    TRAIN_LR_FACTOR,
    TRAIN_LR_PATIENCE,
    TRAIN_MIN_DRNN_TRAIN_SEQS,
    TRAIN_MIN_DRNN_VAL_SEQS,
    TRAIN_MIN_INNER_VAL,
    TRAIN_MIN_LR,
    TRAIN_NAN_METHOD,
    TRAIN_NAN_THRESHOLD,
    TRAIN_OUTLIER_METHOD,
    TRAIN_OUTLIER_THRESHOLD,
    TRAIN_PATIENCE,
    TRAIN_SEED,
    TRAIN_SEQ_LEN,
    TRAIN_WF_FOLDS,
    TRAIN_WF_MIN_TRAIN,
    TRAIN_WF_VAL_SIZE,
    TRAIN_XGB_PARAMS,
    fold_file,
    fold_seed,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import InsufficientHistoryError
from app.plugins.ml22_dairy_raw_milk_price_forecast.features import (
    TrainingDataset,
    build_training_dataset,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.sources import Sources, build_base_dataframe

logger = logging.getLogger(__name__)

SCHEMES = ("final", "walkforward")


@dataclass
class FoldResult:  # pylint: disable=too-many-instance-attributes  # one record per trained fold
    """What one fold produced (its files are already written under fold_models/)."""

    horizon: str
    fold: int
    seed: int
    weights: dict[str, float]
    drnn_enabled: bool
    drnn_epochs: int | None
    n_train_sub: int
    n_val_internal: int
    n_holdout: int
    trained_until: str               # last training week (its target is hw weeks later)
    val_internal: dict[str, float]   # MAE of each component, the ensemble and persistence
    holdout: dict | None = None      # walk-forward only: date/current/y_true/y_pred_* lists


@dataclass
class TrainResult:  # pylint: disable=too-many-instance-attributes  # one record per training
    """Outcome of train_milk_model: dataset, folds and timing."""

    reduced: pd.DataFrame
    feat_cols: list[str]
    z_cols: list[str]
    dropped_cols: list[str]
    as_of: pd.Timestamp
    scheme: str
    folds: list[FoldResult] = field(default_factory=list)
    training_time_s: float = 0.0

    @property
    def metrics(self) -> dict[str, float]:
        """Flat numeric metrics (MLflow / version.json): inner-validation MAE per horizon."""
        out: dict[str, float] = {"n_weeks": float(len(self.reduced)),
                                 "training_time_s": round(self.training_time_s, 1)}
        for res in self.folds:
            prefix = res.horizon if self.scheme == "final" else f"{res.horizon}_f{res.fold}"
            out[f"{prefix}_val_internal_mae"] = res.val_internal["ensemble"]
            out[f"{prefix}_val_internal_mae_persistence"] = res.val_internal["naive"]
        return out


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def _save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                    encoding="utf-8")


@contextmanager
def _seeded_torch(seed: int):
    """Fork the torch RNG (fit shuffling uses it) and seed it, leaving the server's RNG intact."""
    import torch  # pylint: disable=import-outside-toplevel  # keras' backend, loaded lazily
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def fold_specs(n_valid: int, hw: int, scheme: str) -> list[tuple[int, int, int]]:
    """(train_end_pos, val_start, val_end) over the valid indices, with an hw-week purge gap."""
    if scheme == "final":
        return [(n_valid, n_valid, n_valid)]
    specs = []
    max_train_end = n_valid - TRAIN_WF_VAL_SIZE - hw
    step = max(1, (max_train_end - TRAIN_WF_MIN_TRAIN) // TRAIN_WF_FOLDS)
    for fold_i in range(TRAIN_WF_FOLDS):
        train_end = TRAIN_WF_MIN_TRAIN + fold_i * step
        if train_end + hw + TRAIN_WF_VAL_SIZE > n_valid:
            break
        specs.append((train_end, train_end + hw, train_end + hw + TRAIN_WF_VAL_SIZE))
    return specs


def _iqr_bounds(frame: pd.DataFrame, rows, cols: list[str]) -> dict[str, list[float]]:
    """IQR (x1.5) bounds of each column fitted on *rows* (constant columns are skipped)."""
    bounds = {}
    if TRAIN_OUTLIER_METHOD != "iqr":
        return bounds
    for col in cols:
        values = frame.loc[rows, col]
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr < 1e-10:
            continue
        bounds[col] = [float(q1 - TRAIN_OUTLIER_THRESHOLD * iqr),
                       float(q3 + TRAIN_OUTLIER_THRESHOLD * iqr)]
    return bounds


# ── DRNN ────────────────────────────────────────────────────────────────────────────────────────

def _fit_drnn(x_tr, yd_tr, x_vi, yd_vi, seed: int):
    """Compile and fit the DRNN as the original (Adam, Huber(2) + 0.1 MSE on |delta|)."""
    keras = drnn.keras_module()
    with _seeded_torch(seed):
        model, encoder = drnn.build_drnn(x_tr.shape[2], seed)
        model.compile(
            optimizer=keras.optimizers.Adam(TRAIN_LR),
            loss={"delta": keras.losses.Huber(delta=TRAIN_HUBER_DELTA), "vol": "mse"},
            loss_weights=dict(TRAIN_LOSS_WEIGHTS),
        )
        history = model.fit(
            x_tr, [yd_tr, np.abs(yd_tr)],
            validation_data=(x_vi, [yd_vi, np.abs(yd_vi)]),
            epochs=TRAIN_EPOCHS, batch_size=TRAIN_BATCH_SIZE,
            callbacks=[
                keras.callbacks.EarlyStopping("val_loss", patience=TRAIN_PATIENCE,
                                              restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau("val_loss", factor=TRAIN_LR_FACTOR,
                                                  patience=TRAIN_LR_PATIENCE,
                                                  min_lr=TRAIN_MIN_LR),
            ],
            verbose=0,
        )
    return model, encoder, len(history.history.get("loss", []))


# ── one fold ────────────────────────────────────────────────────────────────────────────────────

# 1:1 with the original fold loop, kept in one function to compare it line by line
# pylint: disable-next=too-many-locals,too-many-statements,too-many-arguments,too-many-positional-arguments
def _train_fold(
    reduced: pd.DataFrame, feat_cols: list[str], horizon: str, fold_i: int,
    spec: tuple[int, int, int], fold_dir: Path,
) -> FoldResult:
    """Train one fold of one horizon and write its files under *fold_dir*."""
    import lightgbm  # pylint: disable=import-outside-toplevel  # heavy, only when training
    import xgboost  # pylint: disable=import-outside-toplevel
    from catboost import CatBoostRegressor  # pylint: disable=import-outside-toplevel
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    from sklearn.preprocessing import StandardScaler  # pylint: disable=import-outside-toplevel

    hw = HORIZONS[horizon]
    seed = fold_seed(hw, fold_i)
    price = reduced[TARGET_COL]
    future = price.shift(-hw)
    delta = future - price
    valid = ~future.isna()
    valid_indices = np.where(valid)[0]
    train_end, val_start, val_end = spec

    fold_train_idx = valid_indices[:train_end]
    fold_val_idx = valid_indices[val_start:val_end]
    n_train = len(fold_train_idx)
    n_inner_val = max(TRAIN_MIN_INNER_VAL, int(n_train * TRAIN_INNER_VAL_RATIO))
    train_sub_idx = fold_train_idx[:n_train - n_inner_val]
    val_internal_idx = fold_train_idx[n_train - n_inner_val:]

    y_delta_tr = delta.iloc[train_sub_idx].values.astype(np.float32)
    y_delta_vi = delta.iloc[val_internal_idx].values.astype(np.float32)
    y_price_vi = future.iloc[val_internal_idx].values.astype(np.float32)
    y_price_vl = future.iloc[fold_val_idx].values.astype(np.float32)
    current_vi = price.iloc[val_internal_idx].values.astype(np.float32)
    current_vl = price.iloc[fold_val_idx].values.astype(np.float32)

    # Per-fold IQR clipping of the predictors (bounds from train_sub only).
    fold_bounds = _iqr_bounds(reduced, train_sub_idx, feat_cols)
    fold_df = reduced.copy()
    for col, (lo, hi) in fold_bounds.items():
        fold_df[col] = fold_df[col].clip(lo, hi)

    scaler = StandardScaler()
    scaler.fit(fold_df.loc[train_sub_idx, feat_cols])
    x_scaled = scaler.transform(fold_df[feat_cols])

    level0_int, level0_vl = {}, {}

    # ── DRNN ──
    seq_rows = [i for i in range(TRAIN_SEQ_LEN, len(x_scaled)) if valid.iloc[i]]
    x_seq = np.array([x_scaled[i - TRAIN_SEQ_LEN:i] for i in seq_rows], np.float32)
    y_d = np.array([float(delta.iloc[i]) for i in seq_rows], np.float32)
    sidx = np.array(seq_rows)
    tr_mask = np.isin(sidx, train_sub_idx)
    vi_mask = np.isin(sidx, val_internal_idx)

    drnn_ok, model, encoder, pca_e, epochs = False, None, None, None, None
    drnn_emb = np.zeros((len(reduced), TRAIN_EMBEDDING_DIM), np.float32)
    if tr_mask.sum() >= TRAIN_MIN_DRNN_TRAIN_SEQS and vi_mask.sum() >= TRAIN_MIN_DRNN_VAL_SEQS:
        model, encoder, epochs = _fit_drnn(x_seq[tr_mask], y_d[tr_mask], x_seq[vi_mask],
                                           y_d[vi_mask], seed)
        idxs_all = list(range(TRAIN_SEQ_LEN, len(x_scaled)))
        x_all = np.array([x_scaled[i - TRAIN_SEQ_LEN:i] for i in idxs_all], np.float32)
        preds_all = np.asarray(model.predict(x_all, verbose=0)[0])
        emb_all = np.asarray(encoder.predict(x_all, verbose=0))
        drnn_delta_all = np.zeros(len(reduced), np.float32)
        drnn_delta_all[idxs_all] = preds_all[:, 0]
        drnn_emb[idxs_all] = emb_all
        level0_int["drnn"] = drnn_delta_all[val_internal_idx]
        level0_vl["drnn"] = drnn_delta_all[fold_val_idx]
        drnn_ok = True

    # ── embedding PCA (fitted on the non-zero train_sub embeddings) ──
    if drnn_ok:
        t_emb = drnn_emb[train_sub_idx]
        v_emb = t_emb[np.any(t_emb != 0, axis=1)]
        fit_on = v_emb if len(v_emb) > TRAIN_EMBEDDING_PCA + 1 else t_emb
        pca_e = PCA(n_components=TRAIN_EMBEDDING_PCA,
                    random_state=TRAIN_EMBEDDING_PCA_SEED).fit(fit_on)
        emb_pca = pca_e.transform(drnn_emb)
    else:
        emb_pca = np.zeros((len(reduced), TRAIN_EMBEDDING_PCA))

    x_hybrid = np.column_stack([fold_df[feat_cols].values.astype(np.float32), emb_pca])
    x_tr_h, x_vi_h, x_vl_h = (x_hybrid[train_sub_idx], x_hybrid[val_internal_idx],
                              x_hybrid[fold_val_idx])
    has_holdout = len(fold_val_idx) > 0

    xgb_reg = xgboost.XGBRegressor(**TRAIN_XGB_PARAMS)
    xgb_reg.fit(x_tr_h, y_delta_tr, eval_set=[(x_vi_h, y_delta_vi)], verbose=False)
    lgbm_reg = lightgbm.LGBMRegressor(**TRAIN_LGBM_PARAMS)
    lgbm_reg.fit(x_tr_h, y_delta_tr, eval_set=[(x_vi_h, y_delta_vi)],
                 callbacks=[lightgbm.early_stopping(TRAIN_LGBM_EARLY_STOPPING, verbose=False),
                            lightgbm.log_evaluation(0)])
    cb_reg = CatBoostRegressor(**TRAIN_CATBOOST_PARAMS)
    cb_reg.fit(x_tr_h, y_delta_tr, eval_set=(x_vi_h, y_delta_vi), verbose=0)
    for name, reg in (("xgb", xgb_reg), ("lgbm", lgbm_reg), ("catboost", cb_reg)):
        level0_int[name] = reg.predict(x_vi_h)
        level0_vl[name] = reg.predict(x_vl_h) if has_holdout else np.zeros(0)

    # Inverse-MAE ensemble weights on val_internal (--ensemble ml).
    ml_keys = list(level0_int)
    maes = {k: _mae(y_price_vi, current_vi + level0_int[k]) for k in ml_keys}
    inv = {k: 1.0 / (v + 1e-10) for k, v in maes.items()}
    total = sum(inv.values())
    weights = {k: float(v / total) for k, v in inv.items()}
    ens_delta_vi = sum(weights[k] * level0_int[k] for k in ml_keys)
    ens_delta_vl = (sum(weights[k] * level0_vl[k] for k in ml_keys) if has_holdout
                    else np.zeros(0))

    holdout = {
        "date": reduced["fecha"].iloc[fold_val_idx].dt.strftime("%Y-%m-%d").tolist(),
        "current": current_vl.tolist(),
        "y_true": y_price_vl.tolist(),
        "y_pred_ensemble": (current_vl + ens_delta_vl).tolist(),
        "y_pred_naive": current_vl.tolist(),
    }
    for k in ml_keys:
        holdout[f"y_pred_{k}"] = (current_vl + level0_vl[k]).tolist()

    _write_fold(fold_dir, seed, feat_cols, scaler, weights, (train_sub_idx, val_internal_idx,
                fold_val_idx), (model, encoder, pca_e) if drnn_ok else None,
                (xgb_reg, lgbm_reg, cb_reg), fold_bounds, holdout)
    return FoldResult(
        horizon=horizon, fold=fold_i + 1, seed=seed, weights=weights, drnn_enabled=drnn_ok,
        drnn_epochs=epochs, n_train_sub=len(train_sub_idx), n_val_internal=len(val_internal_idx),
        n_holdout=len(fold_val_idx),
        trained_until=f"{reduced['fecha'].iloc[fold_train_idx[-1]].date()}",
        val_internal={**{k: round(v, 6) for k, v in maes.items()},
                      "ensemble": round(_mae(y_price_vi, current_vi + ens_delta_vi), 6),
                      "naive": round(_mae(y_price_vi, current_vi), 6)},
        holdout=holdout if has_holdout else None,
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _write_fold(fold_dir: Path, seed: int, feat_cols, scaler, weights, idx, drnn_parts,
                gbms, bounds, holdout) -> None:  # save_fold_artifacts' own parameter list
    """save_fold_artifacts of the original (+ outlier_bounds.json, always written so a new base
    version never inherits the parent's bounds)."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_sub_idx, val_internal_idx, fold_val_idx = idx
    xgb_reg, lgbm_reg, cb_reg = gbms
    joblib.dump(scaler, fold_dir / "feature_scaler.joblib")
    xgb_reg.save_model(str(fold_dir / "xgb_regressor.json"))
    lgbm_reg.booster_.save_model(str(fold_dir / "lgbm_regressor.txt"))
    cb_reg.save_model(str(fold_dir / "catboost_regressor.cbm"))
    if drnn_parts is not None:
        model, encoder, pca_e = drnn_parts
        joblib.dump(pca_e, fold_dir / "embedding_pca.joblib")
        drnn.save_keras_model(model, fold_dir / "drnn_model.keras")
        drnn.save_keras_model(encoder, fold_dir / "drnn_encoder.keras")
    _save_json(fold_dir / FOLD_METADATA, {
        "seed": seed,
        "feature_columns": list(feat_cols),
        "hybrid_feature_columns": list(feat_cols) + [f"drnn_emb_pc{i + 1}"
                                                     for i in range(TRAIN_EMBEDDING_PCA)],
        "ensemble_weights": weights,
        "train_sub_idx": [int(i) for i in train_sub_idx],
        "val_internal_idx": [int(i) for i in val_internal_idx],
        "holdout_idx": [int(i) for i in fold_val_idx],
        "drnn_enabled": drnn_parts is not None,
    })
    _save_json(fold_dir / FOLD_BOUNDS, bounds)
    pd.DataFrame(holdout).to_csv(fold_dir / FOLD_HOLDOUT, index=False)


# ── entry points ────────────────────────────────────────────────────────────────────────────────

def prepare_dataset(srcs: Sources, as_of: pd.Timestamp) -> TrainingDataset:
    """Weekly base → training dataset, checking there is enough history for every horizon."""
    reduced, feat_cols, z_cols, dropped = build_training_dataset(
        build_base_dataframe(srcs, as_of=as_of))
    for horizon, hw in HORIZONS.items():
        n_valid = max(len(reduced) - hw, 0)
        if n_valid < TRAIN_WF_MIN_TRAIN:
            raise InsufficientHistoryError(
                f"{horizon}: solo {n_valid} semanas con objetivo observado hasta {as_of.date()}; "
                f"el entrenamiento necesita al menos {TRAIN_WF_MIN_TRAIN} (WF_MIN_TRAIN del "
                "script original)."
            )
    return reduced, feat_cols, z_cols, dropped


# pylint: disable-next=too-many-locals  # loop over horizons and folds
def train_milk_model(srcs: Sources, out_dir: Path, as_of: pd.Timestamp,
                     scheme: str = "final", horizons: list[str] | None = None) -> TrainResult:
    """Train every horizon with *scheme* and write fold_models/ under *out_dir*."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme debe ser uno de {SCHEMES}")
    started = time.perf_counter()
    reduced, feat_cols, z_cols, dropped = prepare_dataset(srcs, as_of)
    result = TrainResult(reduced=reduced, feat_cols=feat_cols, z_cols=z_cols,
                         dropped_cols=dropped, as_of=as_of, scheme=scheme)
    for horizon in horizons or list(HORIZONS):
        hw = HORIZONS[horizon]
        n_valid = int((~reduced[TARGET_COL].shift(-hw).isna()).sum())
        for fold_i, spec in enumerate(fold_specs(n_valid, hw, scheme)):
            fold_started = time.perf_counter()
            fold_name = FOLD_NAME if scheme == "final" else f"fold_{fold_i + 1}"
            fold_dir = (out_dir / fold_file(horizon, FOLD_METADATA, fold_name)).parent
            res = _train_fold(reduced, feat_cols, horizon, fold_i, spec, fold_dir)
            result.folds.append(res)
            logger.info("ml22 %s fold %d: %.1fs, pesos %s, MAE val_internal %.4f (persistencia "
                        "%.4f)", horizon, res.fold, time.perf_counter() - fold_started,
                        {k: round(v, 3) for k, v in res.weights.items()},
                        res.val_internal["ensemble"], res.val_internal["naive"])
    result.training_time_s = time.perf_counter() - started
    return result


def write_bundle(out_dir: Path, result: TrainResult, srcs: Sources, *, data_path: str) -> None:
    """Write the rest of the artifact next to fold_models/: reducer, reduced dataset, results,
    run manifest and data/ with the sources the model was trained on.

    milk_prices_status.json is always written (empty provisional list when the input had none):
    otherwise the new base version would inherit the parent's provisional months.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_variables = [TARGET_COL] + [c for c in BASE_COLS[2:] if c in result.feat_cols]
    joblib.dump({
        "version": "v15_ml22_retrain",
        "pca_applied": False,
        "rationale": "Reentreno del plugin ml22 (esquema final, --outliers per_fold).",
        "base_variables": base_variables,
        "raw_feat_cols": list(result.feat_cols),
        "domains": [],
        "z_cols": list(result.z_cols),
        "outlier_bounds": {},
        "feat_cols_base": list(result.feat_cols),
        "target_col": TARGET_COL,
        "seq_len": TRAIN_SEQ_LEN,
        "nan_method": TRAIN_NAN_METHOD,
        "nan_threshold": TRAIN_NAN_THRESHOLD,
        "outlier_method": TRAIN_OUTLIER_METHOD,
        "outlier_threshold": TRAIN_OUTLIER_THRESHOLD,
    }, out_dir / REDUCER_FILENAME)
    result.reduced.to_csv(out_dir / REDUCED_DATASET_FILENAME, index=False)

    data_dir = out_dir / DATA_DIRNAME
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILENAMES:
        shutil.copyfile(srcs.files[name], data_dir / name)
    if MILK_STATUS_FILENAME in srcs.files:
        shutil.copyfile(srcs.files[MILK_STATUS_FILENAME], data_dir / MILK_STATUS_FILENAME)
    else:
        _save_json(data_dir / MILK_STATUS_FILENAME, {
            "provisional_months": [],
            "rule": "sin milk_prices_status.json en la entrada del reentreno",
        })

    reduced = result.reduced
    _save_json(out_dir / RESULTS_FILENAME, {
        "seed": TRAIN_SEED,
        "model": "v15_milk_price_regression_ml22_retrain",
        "description": (f"Predicción de precio de leche cruda (€/100L) — dataset reducido "
                        f"({len(base_variables)} variables base, {len(result.feat_cols)} "
                        "features) [reentreno del plugin ml22]"),
        "target": TARGET_COL,
        "target_range": f"{reduced[TARGET_COL].min():.2f} — {reduced[TARGET_COL].max():.2f} €/100L",
        "architecture": "DRNN(GRU+Attention) + XGB + LGBM + CatBoost ensemble",
        "eval_scheme": result.scheme,
        "data": {"n_rows": len(reduced), "n_features": len(result.feat_cols),
                 "first_week": f"{reduced['fecha'].iloc[0].date()}",
                 "last_week": f"{reduced['fecha'].iloc[-1].date()}",
                 "as_of": f"{result.as_of.date()}", "dropped_cols": result.dropped_cols,
                 "ensemble": "ml", "outliers": "per_fold"},
        "folds": [{k: v for k, v in vars(f).items() if k != "holdout"} for f in result.folds],
        "training_time_s": round(result.training_time_s, 1),
        "results": {},
    })
    _save_json(out_dir / RUN_MANIFEST_FILENAME, {
        "seed": TRAIN_SEED,
        "script": "app/plugins/ml22_dairy_raw_milk_price_forecast/training.py",
        "data_path": data_path,
        "inputs": {name: {"sha256": _sha256(data_dir / name)}
                   for name in (*SOURCE_FILENAMES, MILK_STATUS_FILENAME)},
        "dataset": {"rows": len(reduced), "base_features": len(result.feat_cols),
                    "reduced": True, "base_variables": base_variables,
                    "as_of": f"{result.as_of.date()}"},
    })
