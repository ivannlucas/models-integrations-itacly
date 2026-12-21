"""Loads ml40 artifacts (per-system RandomForest + scaler + thresholds) via ArtifactStore."""
from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import joblib
import yaml
from sklearn.exceptions import InconsistentVersionWarning

from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.constants import (
    ARTIFACT_FOLDER_NAME,
    EQUIVALENT_PICKLE_VERSIONS,
    MODEL_FILENAMES,
    SCALER_FILENAMES,
    STATS_FILENAMES,
    SYSTEMS,
    THRESHOLDS_FILENAMES,
)

logger = logging.getLogger(__name__)

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)


def _load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_pickle(path) -> object:
    """joblib.load, without the version warning of a file in EQUIVALENT_PICKLE_VERSIONS.

    Only the (saved, installed) pair verified for that file is ignored; any other version
    mismatch, of that file or of another, still warns.
    """
    versions = EQUIVALENT_PICKLE_VERSIONS.get(Path(path).name)
    with warnings.catch_warnings():
        if versions is not None:
            saved, installed = (re.escape(v) for v in versions)
            warnings.filterwarnings(
                "ignore", category=InconsistentVersionWarning,
                message=rf"Trying to unpickle estimator \w+ from version {saved} "
                        rf"when using version {installed}\.")
        return joblib.load(path)


def load_system_artifacts(system: str) -> dict:
    """Load model, optional scaler, neurosymbolic thresholds and drift stats for one system."""
    bundle = {
        "model": load_pickle(_store.path(MODEL_FILENAMES[system])),
        "scaler": None,
        "thresholds": _load_yaml(_store.path(THRESHOLDS_FILENAMES[system])),
        "stats": _load_yaml(_store.path(STATS_FILENAMES[system])),
    }
    if system in SCALER_FILENAMES:
        bundle["scaler"] = load_pickle(_store.path(SCALER_FILENAMES[system]))
    logger.info(
        "ml40 artifacts loaded for %s — model=%s thresholds=%s",
        system, type(bundle["model"]).__name__, sorted(bundle["thresholds"]),
    )
    return bundle


def load_artifacts() -> dict[str, dict]:
    """Load both subsystems. The refrigeration RandomForest is ~171 MB on disk."""
    return {system: load_system_artifacts(system) for system in SYSTEMS}


def load_training_artifacts() -> dict[str, dict]:
    """What train() needs from the base bundle: each subsystem's rule thresholds only.

    A retrain builds a fresh model and scaler; loading the served RandomForests too would
    only add their ~0.3 GiB to the training child, on top of the serving process's copy.
    """
    return {
        system: {"thresholds": _load_yaml(_store.path(THRESHOLDS_FILENAMES[system]))}
        for system in SYSTEMS
    }
