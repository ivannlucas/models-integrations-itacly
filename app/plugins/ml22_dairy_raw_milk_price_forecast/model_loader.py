"""Artifact loading for ml22 — the reducer bundle, one fold per horizon and the bundled sources.

Port of src/inference/predict.py::load_fold_models with the torch-backend DRNN loader
(drnn.load_keras_model). The artifact is the AI team's milk_v15_prod_20261005_180837 (trained
with --eval-scheme final: one fold per horizon, fold_1) plus data/ with the source files it was
built from; /train writes the same layout. Files resolve through ArtifactStore.path() (base
version, lazy S3 download) or a local directory (a user model downloaded from MLflow).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import joblib

from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml22_dairy_raw_milk_price_forecast import drnn, sources
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    ARTIFACT_FOLDER_NAME,
    FOLD_BOUNDS,
    FOLD_CATBOOST,
    FOLD_DRNN,
    FOLD_EMBEDDING_PCA,
    FOLD_ENCODER,
    FOLD_LGBM,
    FOLD_METADATA,
    FOLD_NAME,
    FOLD_SCALER,
    FOLD_XGB,
    HORIZONS,
    MILK_STATUS_FILENAME,
    REDUCER_FILENAME,
    SOURCE_FILENAMES,
    data_file,
    fold_file,
)

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)

Resolve = Callable[[str], Path]           # relative artifact path -> local path (raises if absent)
ResolveOptional = Callable[[str], Path | None]


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# pylint: disable-next=too-many-locals  # one local per model of the fold
def _load_fold(horizon: str, resolve: Resolve, optional: ResolveOptional) -> dict:
    """load_fold_models of one horizon: scaler, DRNN + encoder + embedding PCA, XGB/LGBM/CatBoost.

    outlier_bounds.json is the fold's own IQR clipping (--outliers per_fold); {} when absent.
    """
    import lightgbm  # pylint: disable=import-outside-toplevel  # heavy, only when loading
    import xgboost  # pylint: disable=import-outside-toplevel
    from catboost import CatBoostRegressor  # pylint: disable=import-outside-toplevel

    def path(name):
        return resolve(fold_file(horizon, name))

    meta = _read_json(path(FOLD_METADATA))
    drnn_enabled = bool(meta.get("drnn_enabled", False))
    model = encoder = pca_e = None
    if drnn_enabled:
        model = drnn.load_keras_model(path(FOLD_DRNN))
        encoder = drnn.load_keras_model(path(FOLD_ENCODER))
        pca_path = optional(fold_file(horizon, FOLD_EMBEDDING_PCA))
        pca_e = joblib.load(pca_path) if pca_path is not None else None

    xgb_reg = xgboost.XGBRegressor()
    xgb_reg.load_model(str(path(FOLD_XGB)))
    lgbm_booster = lightgbm.Booster(model_file=str(path(FOLD_LGBM)))
    cb_reg = None
    cb_path = optional(fold_file(horizon, FOLD_CATBOOST))
    if cb_path is not None and "catboost" in meta["ensemble_weights"]:
        cb_reg = CatBoostRegressor()
        cb_reg.load_model(str(cb_path))
    bounds_path = optional(fold_file(horizon, FOLD_BOUNDS))
    return {
        "meta": meta, "scaler": joblib.load(path(FOLD_SCALER)), "drnn_enabled": drnn_enabled,
        "model": model, "encoder": encoder, "pca_e": pca_e,
        "xgb": xgb_reg, "lgbm": lgbm_booster, "catboost": cb_reg,
        "weights": meta["ensemble_weights"],
        "bounds": _read_json(bounds_path) if bounds_path is not None else {},
        "name": f"{horizon}/{FOLD_NAME}",
    }


def _load_bundle(resolve: Resolve, optional: ResolveOptional, label: str) -> dict:
    """{"reducer", "folds": {horizon: fold}, "sources": Sources, "label"}."""
    reducer = joblib.load(resolve(REDUCER_FILENAME))
    folds = {}
    for horizon in HORIZONS:
        fold = _load_fold(horizon, resolve, optional)
        if fold["meta"]["feature_columns"] != list(reducer["feat_cols_base"]):
            raise ValueError(f"{horizon}: columnas del fold distintas de las del reducer")
        folds[horizon] = fold
    files = {name: resolve(data_file(name)) for name in SOURCE_FILENAMES}
    status = optional(data_file(MILK_STATUS_FILENAME))
    if status is not None:
        files[MILK_STATUS_FILENAME] = status
    return {"reducer": reducer, "folds": folds, "sources": sources.read_sources(files),
            "label": label}


def load_model_bundle() -> dict:
    """Load the active base version (v0 = the delivered artifact, vN = a /train)."""
    return _load_bundle(_store.path, _store.optional_path,
                        label=f"{ARTIFACT_FOLDER_NAME}@{_store.active_version()}")


def load_bundle_from_dir(directory: str | Path, label: str) -> dict:
    """Load a bundle written by training.write_bundle (a user model downloaded from MLflow)."""
    base = Path(directory)

    def resolve(name: str) -> Path:
        path = base / name
        if not path.exists():
            raise FileNotFoundError(f"Artefacto ausente: {name}")
        return path

    def optional(name: str) -> Path | None:
        path = base / name
        return path if path.exists() else None

    return _load_bundle(resolve, optional, label=label)
