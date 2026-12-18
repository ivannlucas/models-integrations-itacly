"""Lazy, per-combination checkpoint loading with a small in-memory cache.

Each (machine, machine_id, snr) combination is served by its machine's final model
(constants.MODEL_BY_MACHINE): the baseline autoencoder for fan/slider/valve (36 small
checkpoints under baseline/) and the Audio-MAE ViT-Tiny for pump (12 checkpoints under
vit_tiny_pump/). load() only verifies/downloads the artifact directory, and each combination's
checkpoint is loaded on first use and cached (LRU, bounded by CHECKPOINT_CACHE_SIZE).
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from app.domain.services.exceptions import UnsupportedMachineConfigurationError
from app.domain.services.torch_device import safe_torch_device
from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.audio_mae import AudioMAE
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.baseline import BaselineAutoencoder
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    ARCHITECTURE_BY_MACHINE,
    ARTIFACT_FOLDER_NAME,
    BASELINE_DIR,
    CHECKPOINT_CACHE_SIZE,
    CHECKPOINT_FILENAME,
    MACHINE_IDS,
    MACHINES,
    MAHA_STATS_FILENAME,
    MODEL_BASELINE,
    MODEL_BY_MACHINE,
    MODEL_VIT_TINY,
    SNRS,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.inference import load_mahalanobis_stats
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.thresholds import checkpoint_threshold

logger = logging.getLogger(__name__)

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)


_safe_device = safe_torch_device


def is_supported_combination(machine: str, machine_id: str, snr: str) -> bool:
    """True if (machine, machine_id, snr) is one of the trained combinations."""
    return machine in MACHINES and machine_id in MACHINE_IDS and snr in SNRS


def _require_supported(machine: str, machine_id: str, snr: str) -> None:
    if not is_supported_combination(machine, machine_id, snr):
        raise UnsupportedMachineConfigurationError(
            f"(machine={machine!r}, machine_id={machine_id!r}, snr={snr!r}) is not one "
            f"of the 48 trained combinations. Valid values: machine in {MACHINES}, "
            f"machine_id in {MACHINE_IDS}, snr in {SNRS}."
        )


def combination_dir(machine: str, machine_id: str, snr: str) -> str:
    """Relative path (inside ARTIFACT_FOLDER_NAME) to a ViT-Tiny combination's checkpoint dir."""
    return f"vit_tiny_{machine}/{machine}/{machine_id}/{snr}"


def baseline_paths(machine: str, machine_id: str, snr: str) -> tuple[str, str]:
    """Relative paths (inside ARTIFACT_FOLDER_NAME) of a delivered baseline: (weights, stats)."""
    stem = f"{BASELINE_DIR}/baseline_{machine}_{snr}_{machine_id}"
    return f"{stem}.pth", f"{stem}_stats.npz"


def build_baseline(state_dict: dict, device: torch.device) -> BaselineAutoencoder:
    """A BaselineAutoencoder with the given weights, in eval mode on ``device``."""
    model = BaselineAutoencoder().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_model(machine: str, device: torch.device) -> AudioMAE:
    """Instantiate AudioMAE with the per-machine architecture — do this BEFORE
    load_state_dict, the checkpoint itself does not self-describe depth/num_heads."""
    arch = ARCHITECTURE_BY_MACHINE[machine]
    model = AudioMAE(
        img_size=arch["img_size"],
        patch_size=arch["patch_size"],
        in_chans=arch["in_chans"],
        embed_dim=arch["embed_dim"],
        depth=arch["depth"],
        num_heads=arch["num_heads"],
        decoder_embed_dim=arch["decoder_embed_dim"],
        decoder_depth=arch["decoder_depth"],
        decoder_num_heads=arch["decoder_num_heads"],
        norm_pix_loss=arch["norm_pix_loss"],
    ).to(device)
    return model


@dataclass
# pylint: disable-next=too-many-instance-attributes
class LoadedCombination:
    """A loaded ViT-Tiny checkpoint plus its normalisation, Mahalanobis stats and threshold."""

    model: AudioMAE
    norm_mean: float
    norm_std: float
    maha_mean: np.ndarray
    maha_inv_cov: np.ndarray
    maha_pca: Optional[Tuple[np.ndarray, np.ndarray]]
    device: torch.device
    threshold: float | None = None
    model_type: str = MODEL_VIT_TINY


@dataclass
class LoadedBaseline:
    """A loaded baseline autoencoder plus its per-band normalisation and threshold."""

    model: BaselineAutoencoder
    mean: np.ndarray
    std: np.ndarray
    device: torch.device
    threshold: float | None = None
    model_type: str = MODEL_BASELINE


def load_checkpoint(
    machine: str, machine_id: str, snr: str, device: torch.device
) -> LoadedCombination | LoadedBaseline:
    """Load one (machine, machine_id, snr) combination with its machine's final model."""
    _require_supported(machine, machine_id, snr)
    if MODEL_BY_MACHINE[machine] == MODEL_BASELINE:
        return _load_baseline(machine, machine_id, snr, device)
    return _load_vit_tiny(machine, machine_id, snr, device)


def _load_baseline(machine: str, machine_id: str, snr: str, device: torch.device) -> LoadedBaseline:
    """The delivered baseline: a plain state_dict (saved from a GPU, hence map_location) + stats."""
    weights_path, stats_path = baseline_paths(machine, machine_id, snr)
    state_dict = torch.load(_store.path(weights_path), map_location=device, weights_only=True)
    stats = np.load(_store.path(stats_path))
    return LoadedBaseline(
        model=build_baseline(state_dict, device), mean=stats["mean"], std=stats["std"],
        device=device,
        # The delivered state_dict carries no calibration: the CSV threshold applies.
        threshold=checkpoint_threshold({}, machine, machine_id, snr),
    )


def _load_vit_tiny(
    machine: str, machine_id: str, snr: str, device: torch.device
) -> LoadedCombination:
    """One ViT-Tiny checkpoint + Mahalanobis stats from disk."""
    combo_dir = combination_dir(machine, machine_id, snr)

    ckpt_path = _store.path(f"{combo_dir}/{CHECKPOINT_FILENAME}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = build_model(machine, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    norm_mean = float(checkpoint.get("norm_mean", 0.0))
    norm_std = float(checkpoint.get("norm_std", 1.0))

    maha_path = _store.path(f"{combo_dir}/{MAHA_STATS_FILENAME}")
    maha_mean, maha_inv_cov, maha_pca = load_mahalanobis_stats(str(maha_path))

    return LoadedCombination(
        model=model, norm_mean=norm_mean, norm_std=norm_std,
        maha_mean=maha_mean, maha_inv_cov=maha_inv_cov, maha_pca=maha_pca,
        device=device,
        threshold=checkpoint_threshold(checkpoint, machine, machine_id, snr),
    )


class CheckpointCache:
    """Bounded LRU cache of loaded combinations, keyed by (machine, machine_id, snr)."""

    def __init__(self, maxsize: int = CHECKPOINT_CACHE_SIZE) -> None:
        self._maxsize = maxsize
        self._cache: "OrderedDict[tuple, LoadedCombination | LoadedBaseline]" = OrderedDict()

    def get(
        self, machine: str, machine_id: str, snr: str, device: torch.device
    ) -> LoadedCombination | LoadedBaseline:
        """Return the cached combination (loading it on a miss), evicting the LRU entry."""
        key = (machine, machine_id, snr)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        loaded = load_checkpoint(machine, machine_id, snr, device)
        self._cache[key] = loaded
        if len(self._cache) > self._maxsize:
            evicted_key, _ = self._cache.popitem(last=False)
            logger.info("Evicting cached checkpoint: %s", evicted_key)
        return loaded

    def clear(self) -> None:
        """Drop every cached combination."""
        self._cache.clear()


def artifacts_available() -> bool:
    """True if the artifact directory exists locally with at least one valid combination."""
    if not _store.local_dir.exists():
        return False
    for machine in MACHINES:
        for machine_id in MACHINE_IDS:
            for snr in SNRS:
                if MODEL_BY_MACHINE[machine] == MODEL_BASELINE:
                    ckpt = _store.local_dir / baseline_paths(machine, machine_id, snr)[0]
                else:
                    ckpt = (_store.local_dir / combination_dir(machine, machine_id, snr)
                            / CHECKPOINT_FILENAME)
                if ckpt.exists():
                    return True
    return False


def ensure_artifacts_downloaded() -> None:
    """download_all_if_needed() if STORAGE_BUCKET is set — mirrors m47/ml35 pattern."""
    if os.environ.get("STORAGE_BUCKET"):
        _store.download_all_if_needed()
