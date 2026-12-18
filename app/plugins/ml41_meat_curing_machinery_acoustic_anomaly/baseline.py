"""Baseline autoencoder of the 41: the served model for fan, slider and valve.

Ported from the AI team's code (inbox/a41/codigo/):

- BaselineAutoencoder, the 5-frame window score and train_baseline: src/training/baseline_ae.py;
- the log-Mel features: src/data_processing/preprocess_baseline.py::extract_features.

The original computes the features with torchaudio (MelSpectrogram + its htk mel filterbank),
which the serving image does not ship. ``baseline_logmel`` reproduces the same operations with
torch.stft and the same filterbank (``_mel_filterbank`` is torchaudio's melscale_fbanks with
mel_scale="htk", norm=None); test_ml41_baseline checks it against the original on real MIMII clips.
Change nothing here without re-running that check: the delivered checkpoints were trained on
exactly these features.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.util
import logging
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from app.domain.services.exceptions import InvalidAudioError
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    BASELINE_FRAMES,
    BASELINE_HOP_LENGTH,
    BASELINE_N_FFT,
    BASELINE_N_MELS,
    BASELINE_SR,
    BASELINE_TRAIN_FRAME_RATIO,
    BASELINE_TRAINING,
)

logger = logging.getLogger(__name__)

INPUT_DIM = BASELINE_N_MELS * BASELINE_FRAMES  # 320


class BaselineAutoencoder(nn.Module):
    """Fully-connected autoencoder of the MIMII baseline paper (verbatim from baseline_ae.py)."""

    def __init__(self, input_dim: int = INPUT_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 8), nn.BatchNorm1d(8), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pylint: disable=missing-function-docstring
        return self.decoder(self.encoder(x))


# ── Features ─────────────────────────────────────────────────────────────────

def _mel_filterbank() -> torch.Tensor:
    """torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, 0, sr / 2, n_mels, sr, None, "htk")."""
    n_freqs = BASELINE_N_FFT // 2 + 1
    all_freqs = torch.linspace(0, BASELINE_SR // 2, n_freqs)
    m_min = 2595.0 * np.log10(1.0 + 0.0 / 700.0)
    m_max = 2595.0 * np.log10(1.0 + (BASELINE_SR / 2) / 700.0)
    m_pts = torch.linspace(m_min, m_max, BASELINE_N_MELS + 2)
    f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.max(torch.zeros(1), torch.min(down_slopes, up_slopes))  # (n_freqs, n_mels)


_MEL_FB = _mel_filterbank()
_WINDOW = torch.hann_window(BASELINE_N_FFT)


def _load_mono(wav_path: str) -> torch.Tensor:
    """(1, n) float waveform at BASELINE_SR, channels averaged, as extract_features loads it.

    torchaudio.load and soundfile give the same float32 samples. MIMII is recorded at 16 kHz;
    another rate is resampled with librosa (soxr), where the original uses torchaudio's sinc
    Resample — only such inputs can differ from the original.
    """
    data, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)  # (n, channels)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    if sample_rate != BASELINE_SR:
        import librosa  # pylint: disable=import-outside-toplevel  # only for non-16 kHz input

        waveform = torch.from_numpy(
            librosa.resample(waveform.numpy(), orig_sr=sample_rate, target_sr=BASELINE_SR)
        )
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    return waveform


def baseline_logmel(wav_path: str) -> np.ndarray:
    """Log-Mel features of a WAV, shape (T, 64) float32 (extract_features of the original)."""
    waveform = _load_mono(wav_path)
    spec = torch.stft(
        waveform, n_fft=BASELINE_N_FFT, hop_length=BASELINE_HOP_LENGTH, win_length=BASELINE_N_FFT,
        window=_WINDOW, center=True, pad_mode="reflect", normalized=False, onesided=True,
        return_complex=True,
    ).abs().pow(2.0)                                                      # (1, n_freqs, T)
    mel_spec = torch.matmul(spec.transpose(-1, -2), _MEL_FB).transpose(-1, -2)  # (1, n_mels, T)
    ref_value = mel_spec.max()
    mel_spec = torch.clamp(mel_spec, min=1e-10)
    log_mel = 10.0 * torch.log10(mel_spec) - 10.0 * torch.log10(torch.clamp(ref_value, min=1e-10))
    log_mel = torch.max(log_mel, torch.tensor(-80.0))
    return log_mel.squeeze(0).T.numpy().astype(np.float32)


_LIBC_NAME = ctypes.util.find_library("c")
_MALLOC_TRIM = getattr(ctypes.CDLL(_LIBC_NAME), "malloc_trim", None) if _LIBC_NAME else None
_TRIM_EVERY = 25


def baseline_features(wav_paths: list[str]) -> list[np.ndarray]:
    """baseline_logmel of many clips, returning freed memory to the OS as it goes.

    Each MIMII clip passes through ~2.5 MB temporaries (8 channels) that glibc keeps in the heap
    once freed: loading the ~1,000 normal clips of a combination grew the process by ~1 GiB for
    80 MiB of features, enough to OOM-kill the 2 GiB pod during /train. malloc_trim every 25 clips
    keeps it at ~80 MiB (no-op without glibc).
    """
    feats = []
    for i, path in enumerate(wav_paths, start=1):
        feats.append(baseline_logmel(str(path)))
        if _MALLOC_TRIM is not None and i % _TRIM_EVERY == 0:
            _MALLOC_TRIM(0)
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)
    return feats


@contextmanager
def decoded_wav(audio_base64: str) -> Iterator[str]:
    """Path of a temporary WAV file with the decoded base64 audio (removed on exit)."""
    try:
        audio_bytes = base64.b64decode(audio_base64)
    except Exception as exc:
        raise InvalidAudioError(f"Cannot decode audio from base64: {exc}") from exc
    with tempfile.TemporaryDirectory(prefix="ml41_audio_") as tmp:
        path = Path(tmp) / "audio.wav"
        path.write_bytes(audio_bytes)
        yield str(path)


def audio_base64_to_baseline_logmel(audio_base64: str) -> np.ndarray:
    """Baseline features of a base64 WAV; an undecodable WAV is an InvalidAudioError."""
    with decoded_wav(audio_base64) as path:
        try:
            return baseline_logmel(path)
        except Exception as exc:
            raise InvalidAudioError(f"Cannot decode audio as WAV: {exc}") from exc


# ── Score ────────────────────────────────────────────────────────────────────

def _windows(frames: torch.Tensor) -> torch.Tensor:
    """(T, 64) -> (T - 4, 320): feat[i:i + 5].flatten() for every i, as the original."""
    return frames.unfold(0, BASELINE_FRAMES, 1).permute(0, 2, 1).reshape(-1, INPUT_DIM)


@torch.no_grad()
def baseline_score(model: BaselineAutoencoder, features: np.ndarray, mean: np.ndarray,
                   std: np.ndarray, device: torch.device) -> float:
    """Anomaly score of one clip: mean over its 5-frame windows of the reconstruction MSE.

    baseline_ae.py::score_files for a single file (a clip shorter than 5 frames scores 0.0).
    """
    feat = (features.astype(np.float32) - mean) / std
    if feat.shape[0] < BASELINE_FRAMES:
        return 0.0
    batch = _windows(torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32))).to(device)
    model.eval()
    error = ((batch - model(batch)) ** 2).mean(dim=1).cpu().numpy()
    return float(error.mean())


# ── Training ─────────────────────────────────────────────────────────────────

def train_baseline(train_feats: list[np.ndarray], device: torch.device, seed: int) -> dict:
    """train_baseline of the original on the log-Mel features of the training clips.

    The clips' frames are stacked (windows cross clip boundaries, as in the original), the first
    90 % of them fit and normalize the model and the rest validate it; Adam, MSE, early stopping.
    Returns {"model", "mean", "std", "best_val_loss", "n_train", "n_val"} (n_* count windows,
    as the original stats file does).

    Two differences, neither changing what is learned: the windows are gathered per batch from one
    tensor instead of a Python list of 320-float arrays (the same vectors, the same DataLoader
    shuffle), and torch is seeded, where the original is not, so that a retrain is reproducible.
    """
    train_flat = np.vstack(train_feats).astype(np.float32)
    split = int(len(train_flat) * BASELINE_TRAIN_FRAME_RATIO)
    mean = train_flat[:split].mean(axis=0)
    std = train_flat[:split].std(axis=0) + 1e-8
    train_win = _windows(torch.from_numpy((train_flat[:split] - mean) / std))
    val_win = _windows(torch.from_numpy((train_flat[split:] - mean) / std))
    if len(train_win) == 0 or len(val_win) == 0:
        raise ValueError(
            "Los clips normales no bastan para entrenar el baseline: hacen falta al menos "
            f"{BASELINE_FRAMES} frames de validación (10 % final de los frames de entrenamiento)."
        )
    del train_flat

    torch.manual_seed(seed)
    model = BaselineAutoencoder(INPUT_DIM).to(device)
    best_val = _fit(model, train_win, val_win, device)
    model.eval()
    return {"model": model, "mean": mean, "std": std, "best_val_loss": best_val,
            "n_train": len(train_win), "n_val": len(val_win)}


def _train_epoch(model: BaselineAutoencoder, loader: DataLoader, windows: torch.Tensor,
                 device: torch.device, optimizer: optim.Optimizer) -> float:
    """One training epoch (MSE loss); returns the mean batch loss."""
    criterion = nn.MSELoss()
    model.train()
    total = 0.0
    for idx in loader:
        batch = windows[idx].to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch), batch)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def _val_loss(model: BaselineAutoencoder, loader: DataLoader, windows: torch.Tensor,
              device: torch.device) -> float:
    """Mean validation batch loss (MSE)."""
    criterion = nn.MSELoss()
    model.eval()
    total = 0.0
    for idx in loader:
        batch = windows[idx].to(device)
        total += criterion(model(batch), batch).item()
    return total / len(loader)


def _fit(model: BaselineAutoencoder, train_win: torch.Tensor, val_win: torch.Tensor,
         device: torch.device) -> float:
    """The epoch loop of train_baseline (Adam, MSE, early stopping); returns the best val loss."""
    batch_size = BASELINE_TRAINING["batch_size"]
    # Index loaders: the same batches DataLoader(dataset, batch_size, shuffle) draws from a dataset
    # of that length, gathered from the window tensor.
    train_loader = DataLoader(range(len(train_win)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(range(len(val_win)), batch_size=batch_size, shuffle=False)
    optimizer = optim.Adam(model.parameters(), lr=BASELINE_TRAINING["lr"])
    best_val, patience_counter, best_weights = float("inf"), 0, None

    for epoch in range(BASELINE_TRAINING["epochs"]):
        avg_train = _train_epoch(model, train_loader, train_win, device, optimizer)
        avg_val = _val_loss(model, val_loader, val_win, device)
        logger.info("  baseline epoch %d/%d | train=%.6f | val=%.6f", epoch + 1,
                    BASELINE_TRAINING["epochs"], avg_train, avg_val)
        if avg_val < best_val - 1e-4:
            # As the original: state_dict() holds references to the live parameters, so the
            # weights kept are those of the last epoch run (the delivered checkpoints too).
            best_val, patience_counter, best_weights = avg_val, 0, model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= BASELINE_TRAINING["patience"]:
                logger.info("  baseline early stopping at epoch %d", epoch + 1)
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return best_val
