"""MLflow helper for ml41 — download user retrained checkpoint(s) from MLflow.

A single MLflow run may hold one or more retrained (machine, machine_id, snr)
combinations (train() can retrain several combinations from one ZIP). Artifacts are
uploaded under model/<machine>/<machine_id>/<snr>/ with the files of the machine's final
model: {baseline.pth, baseline_stats.npz} for fan/slider/valve, {best.pth, maha_stats.npz}
for the pump's ViT-Tiny.
"""
from __future__ import annotations

import logging
import os

from app.domain.services.mlflow_artifacts import download_run_artifacts
from app.domain.services.mlflow_tracker import require_user_model
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    BASELINE_CHECKPOINT_FILENAME,
    BASELINE_STATS_FILENAME,
    CHECKPOINT_FILENAME,
    MAHA_STATS_FILENAME,
    MACHINES,
    MODEL_BASELINE,
    MODEL_BY_MACHINE,
    MODEL_VIT_TINY,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.inference import load_mahalanobis_stats
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.model_loader import (
    build_baseline,
    build_model,
    _safe_device,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.thresholds import checkpoint_threshold

logger = logging.getLogger(__name__)


@require_user_model
def download_user_model_from_mlflow(run_id: str):
    """Download every fine-tuned combination logged under this MLflow run.

    Returns (combinations, temp_dir) where combinations is a dict keyed by
    (machine, machine_id, snr) -> a dict like the plugin's loaded combinations: {model_type,
    model, device, threshold} plus {mean, std} (baseline) or {norm_mean, norm_std, maha_mean,
    maha_inv_cov, maha_pca} (ViT-Tiny), or None if nothing could be downloaded. Caller MUST
    remove temp_dir after inference (``removing_dir``).
    """
    downloaded = download_run_artifacts(run_id, _load, prefix="mlflow_ml41_")
    if downloaded is None:
        return None
    combinations, tmp = downloaded
    logger.info("Downloaded %d user-trained combination(s) from MLflow run_id=%s",
                len(combinations), run_id)
    return combinations, tmp


def _load(local_path: str) -> dict[tuple[str, str, str], dict] | None:
    """Every complete ``<machine>/<machine_id>/<snr>`` combination under ``local_path``."""
    device = _safe_device()
    combinations: dict[tuple[str, str, str], dict] = {}

    for machine in os.listdir(local_path):
        machine_dir = os.path.join(local_path, machine)
        if not os.path.isdir(machine_dir):
            continue
        for machine_id in os.listdir(machine_dir):
            machine_id_dir = os.path.join(machine_dir, machine_id)
            if not os.path.isdir(machine_id_dir):
                continue
            for snr in os.listdir(machine_id_dir):
                loaded = _load_combination(
                    os.path.join(machine_id_dir, snr), (machine, machine_id, snr), device
                )
                if loaded is not None:
                    combinations[(machine, machine_id, snr)] = loaded

    return combinations or None


def _load_combination(combo_dir: str, key: tuple[str, str, str], device) -> dict | None:
    """Rebuild one combination with its machine's final model (None if a file is missing).

    A run trained before fan/slider/valve moved to the baseline holds ViT-Tiny files for those
    machines: it is not served (the machine's model is the baseline now), so it is skipped.
    """
    if key[0] not in MACHINES:
        return None
    if MODEL_BY_MACHINE[key[0]] == MODEL_BASELINE:
        return _load_baseline(combo_dir, key, device)
    return _load_vit_tiny(combo_dir, key, device)


def _load_baseline(combo_dir: str, key: tuple[str, str, str], device) -> dict | None:
    """A retrained baseline: baseline.pth ({model_state_dict, threshold}) + baseline_stats.npz."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel  # heavy lib, loaded lazily

    ckpt_path = os.path.join(combo_dir, BASELINE_CHECKPOINT_FILENAME)
    stats_path = os.path.join(combo_dir, BASELINE_STATS_FILENAME)
    if not (os.path.isfile(ckpt_path) and os.path.isfile(stats_path)):
        return None
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    stats = np.load(stats_path)
    return {
        "model_type": MODEL_BASELINE,
        "model": build_baseline(checkpoint["model_state_dict"], device),
        "mean": stats["mean"],
        "std": stats["std"],
        "device": device,
        "threshold": checkpoint_threshold(checkpoint, *key),
    }


def _load_vit_tiny(combo_dir: str, key: tuple[str, str, str], device) -> dict | None:
    """A retrained ViT-Tiny: best.pth + maha_stats.npz."""
    import torch  # pylint: disable=import-outside-toplevel  # heavy lib, loaded lazily

    machine, machine_id, snr = key
    ckpt_path = os.path.join(combo_dir, CHECKPOINT_FILENAME)
    maha_path = os.path.join(combo_dir, MAHA_STATS_FILENAME)
    if not (os.path.isfile(ckpt_path) and os.path.isfile(maha_path)):
        return None

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(machine, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    maha_mean, maha_inv_cov, maha_pca = load_mahalanobis_stats(maha_path)

    return {
        "model_type": MODEL_VIT_TINY,
        "model": model,
        "norm_mean": float(checkpoint.get("norm_mean", 0.0)),
        "norm_std": float(checkpoint.get("norm_std", 1.0)),
        "maha_mean": maha_mean,
        "maha_inv_cov": maha_inv_cov,
        "maha_pca": maha_pca,
        "device": device,
        "threshold": checkpoint_threshold(checkpoint, machine, machine_id, snr),
    }
