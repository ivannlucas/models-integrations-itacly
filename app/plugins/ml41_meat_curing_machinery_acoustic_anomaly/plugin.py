"""Ml41MeatCuringMachineryAcousticAnomalyPlugin — acoustic anomaly detection for
curing-chamber machinery (fan/pump/slider/valve), MIMII-based.

Each machine is served by its final model (Entregable 42 v1.5, see constants.MODEL_BY_MACHINE):
the baseline autoencoder (mean reconstruction MSE) for fan, slider and valve, and the Audio-MAE
ViT-Tiny (Mahalanobis distance of its CLS embedding) for pump. See inbox/a41/manifest.yaml for
the full provenance of every design decision referenced in comments below (architecture per
machine, thresholds, golden cases, known_issues).
"""
from __future__ import annotations

import csv
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from app.application.dto.stats_dto import InputField, OutputField, StatsResponse
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.batch_rows import row_error_capture
from app.domain.services.exceptions import (
    InvalidAudioError,
    ModelNotLoadedError,
    UnsupportedMachineConfigurationError,
    UserModelUnavailableError,
)
from app.domain.services.mlflow_artifacts import (
    add_mlflow_run_to_stats,
    removing_dir,
    require_train_tracker,
    upload_dir_to_mlflow,
)
from app.domain.services.plugin_runtime import PluginRuntimeMixin
from app.infrastructure.archive import safe_extract_zip
from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.baseline import (
    audio_base64_to_baseline_logmel,
    baseline_features,
    baseline_logmel,
    baseline_score,
    train_baseline,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    ARTIFACT_FOLDER_NAME,
    ARCHITECTURE_BY_MACHINE,
    BASELINE_CHECKPOINT_FILENAME,
    BASELINE_STATS_FILENAME,
    BASELINE_TRAIN_FILE_RATIO,
    BASELINE_TRAINING,
    CHECKPOINT_FILENAME,
    MACHINE_IDS,
    MACHINES,
    MAHA_STATS_FILENAME,
    METRICS_REPORTED,
    MODEL_BASELINE,
    MODEL_BY_MACHINE,
    MODEL_ID,
    MODEL_VIT_TINY,
    SNRS,
    TRAINING_COMMON,
    TRAINING_HYPERPARAMS_BY_MACHINE,
    TRAINING_SPLIT_RATIO,
    TRAINING_SPLIT_SEED,
    VERSION,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.inference import (
    fit_mahalanobis,
    get_cls_embedding_single,
    mahalanobis_score,
    run_inference_single,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.mlflow_utils import (
    download_user_model_from_mlflow,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.model_loader import (
    CheckpointCache,
    artifacts_available,
    build_model,
    ensure_artifacts_downloaded,
    _safe_device,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.postprocessing import (
    build_inline_result,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.predict_dto import (
    PredictBatchResponse,
    PredictInlineResponse,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.preprocessing import (
    audio_base64_to_logmel,
    normalize_logmel,
    wav_to_logmel,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.train_dto import (
    CombinationTrainMetrics,
    TrainResponse,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.trainer import (
    compute_threshold_audit_fnr,
    error_rates,
    evaluate_against_abnormal,
    fine_tune,
)

if TYPE_CHECKING:
    from app.domain.services.mlflow_tracker import BaseMLflowTracker

logger = logging.getLogger(__name__)


@dataclass
class _FittedCombination:
    """A combination freshly trained with the original procedure, before evaluation/staging."""

    model: Any
    device: torch.device
    norm: tuple[float, float]  # (norm_mean, norm_std) of the train split
    train_data: np.ndarray
    val_data: np.ndarray
    best_val_loss: float
    maha: tuple  # (maha_mean, maha_inv_cov, maha_pca)


def _split_normal_clips(combo: tuple, hyperparams: dict) -> tuple:
    """Load the normal clips of ``combo`` and split/normalize them as the original.

    preprocess.py::process_machine_id: RandomState(split_seed=42) permutation, first
    int(0.8 * n) clips to train, the rest to val. Normalization stats come from the train
    split (MIMIIDataset). Returns ``(train_data, val_data, (norm_mean, norm_std))``.
    """
    machine, machine_id, snr, combo_root = combo
    normal_wavs = sorted((combo_root / "normal").glob("*.wav"))
    if not normal_wavs:
        raise ValueError(f"No .wav files under {combo_root / 'normal'}")

    # Same permutation of the sorted clips as the original, but each clip is read straight into
    # its split (no stacked copy of the whole set) and normalized in place: 512 KiB per clip, so
    # the old list + stack + split + normalized copies held ~4x a ~1,000-clip combination.
    # pylint: disable-next=no-member  # legacy RandomState, as the original
    idx = np.random.RandomState(TRAINING_SPLIT_SEED).permutation(len(normal_wavs))
    cut = int(TRAINING_SPLIT_RATIO * len(normal_wavs))
    n_train, n_val = cut, len(normal_wavs) - cut
    if n_val == 0 or n_train < hyperparams["batch_size"]:
        raise ValueError(
            f"{machine}/{machine_id}/{snr}: {len(normal_wavs)} clips normales no bastan. "
            f"El split 80/20 deja {n_train} de entrenamiento y {n_val} de "
            "validación, y el original "
            f"descarta el último lote incompleto (drop_last): hacen falta al menos "
            f"{hyperparams['batch_size']} clips de entrenamiento y 1 de validación."
        )

    train_raw = _load_logmels([normal_wavs[i] for i in idx[:cut]])
    val_raw = _load_logmels([normal_wavs[i] for i in idx[cut:]])
    norm_mean, norm_std = float(train_raw.mean()), float(train_raw.std())
    return (
        _normalize_in_place(train_raw, norm_mean, norm_std),
        _normalize_in_place(val_raw, norm_mean, norm_std),
        (norm_mean, norm_std),
    )


def _load_logmels(wavs: list[Path]) -> np.ndarray:
    """``np.stack`` of each clip's log-mel, preallocated (no list of per-clip arrays)."""
    first = wav_to_logmel(str(wavs[0]))
    out = np.empty((len(wavs), *first.shape), dtype=first.dtype)
    out[0] = first
    for i, wav in enumerate(wavs[1:], start=1):
        out[i] = wav_to_logmel(str(wav))
    return out


def _normalize_in_place(spec: np.ndarray, norm_mean: float, norm_std: float) -> np.ndarray:
    """``normalize_logmel`` without the copy: same float32 operations, same values."""
    spec -= norm_mean
    spec /= norm_std + 1e-6
    return spec


def _fit_maha(model, train_data: np.ndarray, device, machine: str) -> tuple:
    """Recalibrate Mahalanobis stats on the (fine-tuned) normal training embeddings."""
    model.eval()
    embeddings = []
    for i in range(len(train_data)):
        spec = torch.from_numpy(train_data[i:i + 1]).float()
        embeddings.append(get_cls_embedding_single(model, spec, device))
    embeddings = np.stack(embeddings, axis=0)
    pca_components_n = ARCHITECTURE_BY_MACHINE[machine]["pca_components"]
    return fit_mahalanobis(embeddings, n_pca=pca_components_n)


def _scores(fitted: _FittedCombination, data: np.ndarray) -> tuple[list, list]:
    """(mse scores, Mahalanobis scores) of every normalized clip in ``data``."""
    mse_scores, maha_scores = [], []
    for i in range(len(data)):
        spec = torch.from_numpy(data[i:i + 1]).float()
        mse, maha = run_inference_single(fitted.model, spec, fitted.device), mahalanobis_score(
            get_cls_embedding_single(fitted.model, spec, fitted.device), *fitted.maha
        )
        mse_scores.append(mse)
        maha_scores.append(maha)
    return mse_scores, maha_scores


def _score_abnormal(fitted: _FittedCombination, combo_root: Path) -> tuple[dict, int] | None:
    """Evaluate against the combination's abnormal clips, if any: (metrics, n_abnormal)."""
    abnormal_dir = combo_root / "abnormal"
    if not (abnormal_dir.is_dir() and any(abnormal_dir.glob("*.wav"))):
        return None
    abnormal_wavs = sorted(abnormal_dir.glob("*.wav"))
    abn_specs_norm = _normalize_in_place(_load_logmels(abnormal_wavs), *fitted.norm)

    normal_mse, normal_maha = _scores(fitted, fitted.val_data)
    abnormal_mse, abnormal_maha = _scores(fitted, abn_specs_norm)

    eval_metrics = evaluate_against_abnormal(
        np.array(normal_maha), np.array(abnormal_maha),
        np.array(normal_mse), np.array(abnormal_mse),
    )
    return eval_metrics, len(abnormal_wavs)


def _stage_combination(
    combo_upload_dir: Path, combo: tuple, fitted: _FittedCombination, threshold: float | None
) -> None:
    """Write best.pth + maha_stats.npz of a retrained ViT-Tiny combination for the MLflow upload."""
    machine, machine_id, snr, _combo_root = combo
    combo_upload_dir.mkdir(parents=True, exist_ok=True)
    norm_mean, norm_std = fitted.norm
    maha_mean, maha_inv_cov, maha_pca = fitted.maha
    checkpoint_out = {
        "model_state_dict": fitted.model.state_dict(),
        "norm_mean": norm_mean, "norm_std": norm_std,
        "machine": machine, "machine_id": machine_id, "snr": snr,
        # Explicit None means retrained but uncalibrated. Only legacy checkpoints
        # without this key may use the original benchmark thresholds.
        "threshold": threshold,
    }
    torch.save(checkpoint_out, combo_upload_dir / CHECKPOINT_FILENAME)
    np.savez(
        combo_upload_dir / MAHA_STATS_FILENAME,
        mean=maha_mean, inv_cov=maha_inv_cov,
        pca_mean=maha_pca[0] if maha_pca else np.zeros(0, dtype=np.float32),
        pca_v=maha_pca[1] if maha_pca else np.zeros((0, 0), dtype=np.float32),
        has_pca=np.array(maha_pca is not None),
    )


def _evaluate_baseline(fitted: dict, test_normal: list[Path], combo_root: Path,
                       device) -> dict | None:
    """evaluate_baseline + the audit_fnr metrics of the original, if abnormal clips were given.

    As in the original evaluation (and in reports/table_auc_por_caso.csv), the normal side is the
    last 10 % of the sorted normal clips, never seen in training. None without abnormal clips.
    """
    abnormal_wavs = sorted((combo_root / "abnormal").glob("*.wav")) if (
        combo_root / "abnormal").is_dir() else []
    if not abnormal_wavs:
        return None

    def scores(wavs: list[Path]) -> np.ndarray:
        return np.array([baseline_score(fitted["model"], feats, fitted["mean"], fitted["std"],
                                        device) for feats in baseline_features(wavs)])

    from sklearn.metrics import roc_auc_score  # pylint: disable=import-outside-toplevel

    normal_scores, abnormal_scores = scores(test_normal), scores(abnormal_wavs)
    y_true = np.r_[np.zeros(len(normal_scores)), np.ones(len(abnormal_scores))]
    all_scores = np.r_[normal_scores, abnormal_scores]
    threshold = compute_threshold_audit_fnr(normal_scores, abnormal_scores)
    fnr, fpr, recall = error_rates(y_true, all_scores >= threshold)
    return {
        "auc_mse": float(roc_auc_score(y_true, all_scores)), "threshold": threshold,
        "fnr": fnr, "fpr": fpr, "recall": recall, "n_abnormal_samples": len(abnormal_wavs),
    }


def _stage_baseline(combo_upload_dir: Path, fitted: dict, threshold: float | None) -> None:
    """Write baseline.pth + baseline_stats.npz of a retrained baseline for the MLflow upload."""
    combo_upload_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        # Explicit None means retrained but uncalibrated (see _stage_combination).
        {"model_state_dict": fitted["model"].state_dict(), "threshold": threshold},
        combo_upload_dir / BASELINE_CHECKPOINT_FILENAME,
    )
    np.savez(combo_upload_dir / BASELINE_STATS_FILENAME, mean=fitted["mean"], std=fitted["std"],
             n_train=fitted["n_train"], n_val=fitted["n_val"])


class Ml41MeatCuringMachineryAcousticAnomalyPlugin(PluginRuntimeMixin, ModelPluginPort):
    """Acoustic anomaly detection on curing machinery (baseline autoencoder / Audio-MAE)."""

    def __init__(self) -> None:
        self._device: torch.device | None = None
        self._cache: CheckpointCache | None = None
        self._ready: bool = False

    # ── lifecycle ────────────────────────────────────────────────────────────

    def load(self) -> None:
        ensure_artifacts_downloaded()
        self._device = _safe_device()
        self._cache = CheckpointCache()
        self._ready = artifacts_available()
        if not self._ready:
            logger.warning(
                "Ml41 plugin loaded but no combination checkpoints were found under %s",
                ARTIFACT_FOLDER_NAME,
            )
        logger.info("Ml41MeatCuringMachineryAcousticAnomalyPlugin loaded: ready=%s device=%s",
                    self._ready, self._device)

    def is_loaded(self) -> bool:
        return self._ready

    def _require_loaded(self) -> None:
        if not self._ready:
            raise ModelNotLoadedError("El modelo no está cargado (no hay checkpoints disponibles).")

    # ── scoring ──────────────────────────────────────────────────────────────

    @staticmethod
    def _as_dict(loaded) -> dict:
        """Normalize a LoadedCombination/LoadedBaseline (local/cached) or a plain dict (from
        MLflow) to a dict; "model_type" says which of the two models it holds."""
        return loaded if isinstance(loaded, dict) else dict(vars(loaded))

    def _prediction_threshold(self, loaded, override: float | None = None) -> float:
        """Use the selected model's calibration, or an explicit inline override."""
        value = override if override is not None else self._as_dict(loaded)["threshold"]
        if value is None:
            raise UnsupportedMachineConfigurationError(
                "This checkpoint has no calibrated decision threshold. Train with normal "
                "and abnormal reference audio, or supply an explicit inline threshold."
            )
        if not np.isfinite(value) or value < 0:
            raise UnsupportedMachineConfigurationError(
                "The decision threshold must be finite and non-negative."
            )
        return float(value)

    @staticmethod
    def _score_features(ctx: dict, features: np.ndarray) -> float:
        """anomaly_score of one clip from its model's raw features (see _features)."""
        if ctx["model_type"] == MODEL_BASELINE:
            return baseline_score(ctx["model"], features, ctx["mean"], ctx["std"], ctx["device"])
        spec_norm = normalize_logmel(features, ctx["norm_mean"], ctx["norm_std"])
        tensor = torch.from_numpy(spec_norm).float().unsqueeze(0)  # (1, 1, n_mels, target_frames)
        embedding = get_cls_embedding_single(ctx["model"], tensor, ctx["device"])
        return mahalanobis_score(
            embedding, ctx["maha_mean"], ctx["maha_inv_cov"], ctx["maha_pca"]
        )

    @staticmethod
    def _features(model_type: str, *, wav_path: str | None = None,
                  audio_base64: str | None = None) -> np.ndarray:
        """Each model's own preprocessing: the baseline's (T, 64) log-Mel frames or the
        Audio-MAE's (1, 128, 1024) log-Mel spectrogram (both unnormalized)."""
        if model_type == MODEL_BASELINE:
            if audio_base64 is not None:
                return audio_base64_to_baseline_logmel(audio_base64)
            return baseline_logmel(wav_path)
        if audio_base64 is not None:
            return audio_base64_to_logmel(audio_base64)
        return wav_to_logmel(wav_path)

    def _result(self, combo: tuple[str, str, str], ctx: dict, anomaly_score: float,
                threshold: float) -> dict:
        """The response dict of one scored clip."""
        machine, machine_id, snr = combo
        return build_inline_result(
            model_id=MODEL_ID, machine=machine, machine_id=machine_id, snr=snr,
            model_type=ctx["model_type"], anomaly_score=anomaly_score, threshold=threshold,
        )

    def _resolve_combination(self, machine: str, machine_id: str, snr: str, mlflow_run_id: str):
        """Return (loaded_combination, temp_dir_or_None). loaded_combination is either a
        LoadedCombination/LoadedBaseline (local/cached) or a plain dict (from MLflow)."""
        if mlflow_run_id:
            downloaded = download_user_model_from_mlflow(mlflow_run_id)
            if downloaded:
                combinations, tmp = downloaded
                key = (machine, machine_id, snr)
                if key in combinations:
                    return combinations[key], tmp
                shutil.rmtree(tmp, ignore_errors=True)
                # Say which combinations the run does hold: a batch manifest (machine,
                # machine_id, snr per row) easily asks for another one, and the message is
                # what the platform user reads.
                held = ", ".join("/".join(c) for c in sorted(combinations)) or "ninguna"
                raise UserModelUnavailableError(
                    f"El modelo reentrenado (run de MLflow '{mlflow_run_id}') no incluye la "
                    f"combinación {machine}/{machine_id}/{snr}; solo incluye: {held}. No se usa "
                    "el modelo base en su lugar: indica una de esas combinaciones (en el "
                    "manifest.csv, en lote), reentrena esta o predice con el modelo base."
                )
        self._require_loaded()
        loaded = self._cache.get(machine, machine_id, snr, self._device)
        return loaded, None

    # ── predict_inline ───────────────────────────────────────────────────────

    def predict_inline(
        self,
        *,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> PredictInlineResponse:
        _ = model_key  # not used: (machine, machine_id, snr) already select the combination
        machine, machine_id, snr = features["machine"], features["machine_id"], features["snr"]
        loaded, temp_dir = self._resolve_combination(machine, machine_id, snr, mlflow_run_id)
        with removing_dir(temp_dir):
            ctx = self._as_dict(loaded)
            threshold_used = self._prediction_threshold(ctx, threshold)
            clip = self._features(ctx["model_type"], audio_base64=features["audio_base64"])
            score = self._score_features(ctx, clip)

            self._record()
            return PredictInlineResponse(
                **self._result((machine, machine_id, snr), ctx, score, threshold_used)
            )

    # ── predict_batch ────────────────────────────────────────────────────────

    def predict_batch(
        self, *, data_path: str, mlflow_run_id: str = "", threshold: float | None = None,
    ) -> PredictBatchResponse:
        predictions: list[dict] = []
        with local_file_path(data_path) as local_zip:
            with tempfile.TemporaryDirectory() as tmp_dir:
                safe_extract_zip(local_zip, tmp_dir)

                manifest_path = next(Path(tmp_dir).rglob("manifest.csv"), None)
                if manifest_path is None:
                    raise ValueError(
                        "El ZIP debe contener un manifest.csv (filename,machine,machine_id,snr)"
                    )

                with open(manifest_path, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))

                for row in rows:
                    filename = row["filename"]
                    with row_error_capture(predictions, {"filename": filename}, what=filename):
                        predictions.append(self._predict_manifest_row(
                            row, manifest_path.parent, mlflow_run_id, threshold
                        ))

        self._record()
        return PredictBatchResponse(model_id=MODEL_ID, predictions=predictions, output_path=None)

    def _predict_manifest_row(
        self, row: dict, base_dir: Path, mlflow_run_id: str, threshold: float | None
    ) -> dict:
        """Score one manifest.csv row of predict_batch (its WAV lives under ``base_dir``)."""
        filename = row["filename"]
        machine, machine_id, snr = row["machine"], row["machine_id"], row["snr"]
        wav_path = base_dir / filename
        if not wav_path.exists():
            raise InvalidAudioError(f"Referenced WAV not found in ZIP: {filename}")
        loaded, temp_dir = self._resolve_combination(machine, machine_id, snr, mlflow_run_id)
        with removing_dir(temp_dir):
            ctx = self._as_dict(loaded)
            threshold_used = self._prediction_threshold(ctx, threshold)
            score = self._score_features(ctx, self._features(ctx["model_type"],
                                                             wav_path=str(wav_path)))
            return {
                **self._result((machine, machine_id, snr), ctx, score, threshold_used),
                "filename": filename,
            }

    # ── train ────────────────────────────────────────────────────────────────

    def train(self, *, data_path: str, mlflow_run_id: str) -> TrainResponse:
        """Retrain every (machine, machine_id, snr) combination
        found under data_path's {snr}_{machine}/{machine_id}/{normal,abnormal}/*.wav layout.

        'normal' is required per combination trained; 'abnormal' is optional (if present,
        full auc/fnr/fpr/recall/threshold metrics are computed for that combination — see
        train_dto.py).

        Each combination is trained from scratch with the AI team's procedure for its machine's
        final model: train_baseline (baseline_ae.py) for fan/slider/valve, trainer.py::run_training
        for the pump's ViT-Tiny (see _train_one_combination). The retrained
        combinations live only in their own MLflow run (artifact_path="model", laid out as
        {machine}/{machine_id}/{snr}/ so mlflow_utils can rebuild them with that
        mlflow_run_id). The served base checkpoints, their local copy and the in-memory
        cache are never mutated nor overwritten.
        """
        tracker = require_train_tracker(mlflow_run_id)
        per_combination: list[CombinationTrainMetrics] = []

        with local_file_path(data_path) as local_zip:
            extract_dir = Path(tempfile.mkdtemp(prefix="ml41_train_"))
            staging_dir = Path(tempfile.mkdtemp(prefix="ml41_mlflow_"))
            try:
                safe_extract_zip(local_zip, extract_dir)

                combos_found = self._discover_combinations(extract_dir)
                if not combos_found:
                    raise ValueError(
                        "No se encontraron combinaciones válidas. Estructura esperada: "
                        "{snr}_{machine}/{machine_id}/normal/*.wav"
                    )

                for combo in combos_found:
                    per_combination.append(
                        self._train_one_combination(combo, tracker, staging_dir)
                    )

                upload_dir_to_mlflow(tracker, str(staging_dir))
            finally:
                shutil.rmtree(extract_dir, ignore_errors=True)
                shutil.rmtree(staging_dir, ignore_errors=True)

        return TrainResponse(
            detail=f"Entrenamiento completado para {len(per_combination)} combinación(es)",
            per_combination=per_combination,
            upload_warning=None,
        )

    @staticmethod
    def _discover_combinations(root: Path) -> list[tuple[str, str, str, Path]]:
        """Find {snr}_{machine}/{machine_id}/normal/*.wav under root."""
        found = []
        for snr_machine_dir in root.rglob("*"):
            if not snr_machine_dir.is_dir():
                continue
            name = snr_machine_dir.name
            matched_machine = next((m for m in MACHINES if name.endswith(f"_{m}")), None)
            if matched_machine is None:
                continue
            snr_part = name[: -(len(matched_machine) + 1)]
            if snr_part not in SNRS:
                continue
            for machine_id_dir in snr_machine_dir.iterdir():
                if machine_id_dir.name in MACHINE_IDS and (machine_id_dir / "normal").is_dir():
                    found.append((matched_machine, machine_id_dir.name, snr_part, machine_id_dir))
        return found

    def _train_one_combination(
        self, combo: tuple, tracker: BaseMLflowTracker, staging_dir: Path
    ) -> CombinationTrainMetrics:
        """Train, evaluate and stage one ``(machine, machine_id, snr, combo_root)`` combination
        (mirrors trainer.py::run_training, or train_baseline for a baseline machine)."""
        machine, machine_id, snr, combo_root = combo
        if MODEL_BY_MACHINE[machine] == MODEL_BASELINE:
            return self._train_baseline_combination(combo, tracker, staging_dir)
        fitted = self._fit_new_model(combo, tracker)

        metrics_kwargs = {
            "machine": machine, "machine_id": machine_id, "snr": snr,
            "best_val_loss": round(fitted.best_val_loss, 6), "n_train": len(fitted.train_data),
            "n_val": len(fitted.val_data),
        }

        abnormal = _score_abnormal(fitted, combo_root)
        if abnormal is not None:
            eval_metrics, n_abnormal = abnormal
            metrics_kwargs.update(eval_metrics)
            metrics_kwargs["n_abnormal_samples"] = n_abnormal
            tracker.log_metrics(
                {f"{machine}_{machine_id}_{snr}_{k}": v for k, v in eval_metrics.items()}
            )

        tracker.log_metrics({f"{machine}_{machine_id}_{snr}_best_val_loss": fitted.best_val_loss})

        # Stage for MLflow only — the fixed base checkpoint is never written.
        _stage_combination(
            staging_dir / machine / machine_id / snr, combo, fitted,
            metrics_kwargs.get("threshold"),
        )
        return CombinationTrainMetrics(model_type=MODEL_VIT_TINY, **metrics_kwargs)

    def _train_baseline_combination(
        self, combo: tuple, tracker: BaseMLflowTracker, staging_dir: Path
    ) -> CombinationTrainMetrics:
        """train_baseline + evaluate_baseline of the original on one combination's clips.

        Protocol of preprocess_baseline.py: the sorted normal clips are split by file, the first
        90 % to train (train_baseline splits their frames again 90/10 to fit/validate) and the
        last 10 % to the evaluation's normal side.
        """
        machine, machine_id, snr, combo_root = combo
        normal_wavs = sorted((combo_root / "normal").glob("*.wav"))
        n_train_files = int(len(normal_wavs) * BASELINE_TRAIN_FILE_RATIO)
        if n_train_files < 1:
            raise ValueError(
                f"{machine}/{machine_id}/{snr}: {len(normal_wavs)} clip(s) normal(es) no bastan. "
                "El baseline entrena con el 90 % inicial de los clips normales y evalúa con el "
                "10 % restante: hacen falta al menos 2."
            )
        device = self._device or _safe_device()
        logger.info("Training baseline %s/%s/%s from scratch (original procedure)",
                    machine, machine_id, snr)
        tracker.log_params({f"{machine}_{machine_id}_{snr}_{k}": v
                            for k, v in BASELINE_TRAINING.items()})
        fitted = train_baseline(baseline_features(normal_wavs[:n_train_files]), device,
                                TRAINING_COMMON["seed"])

        metrics_kwargs = {
            "machine": machine, "machine_id": machine_id, "snr": snr,
            "best_val_loss": round(fitted["best_val_loss"], 6),
            "n_train": fitted["n_train"], "n_val": fitted["n_val"],
        }
        evaluation = _evaluate_baseline(fitted, normal_wavs[n_train_files:], combo_root, device)
        if evaluation is not None:
            metrics_kwargs.update(evaluation)
            tracker.log_metrics({f"{machine}_{machine_id}_{snr}_{k}": v
                                 for k, v in evaluation.items() if k != "n_abnormal_samples"})
        tracker.log_metrics(
            {f"{machine}_{machine_id}_{snr}_best_val_loss": fitted["best_val_loss"]}
        )
        _stage_baseline(staging_dir / machine / machine_id / snr, fitted,
                        metrics_kwargs.get("threshold"))
        return CombinationTrainMetrics(model_type=MODEL_BASELINE, **metrics_kwargs)

    def _fit_new_model(self, combo: tuple, tracker: BaseMLflowTracker) -> _FittedCombination:
        """Train a NEW model for ``combo`` with the original procedure.

        trainer.py::run_training (the original never fine-tunes: with an existing best.pth it
        skips training, and with force=True it trains a NEW model). Normalization stats come
        from the train split (MIMIIDataset), seed 42 is set BEFORE the model is created.
        """
        machine, machine_id, snr = combo[:3]
        hyperparams = TRAINING_HYPERPARAMS_BY_MACHINE[machine]
        train_data, val_data, norm = _split_normal_clips(combo, hyperparams)
        device = self._device or _safe_device()

        torch.manual_seed(TRAINING_COMMON["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(TRAINING_COMMON["seed"])
        np.random.seed(TRAINING_COMMON["seed"])
        model = build_model(machine, device)
        logger.info("Training %s/%s/%s from scratch (original procedure)", machine, machine_id, snr)

        tracker.log_params(
            {f"{machine}_{machine_id}_{snr}_{k}": v for k, v in hyperparams.items()}
        )

        best_val_loss = fine_tune(model, train_data, val_data, device, hyperparams)[0]
        maha = _fit_maha(model, train_data, device, machine)
        return _FittedCombination(
            model=model, device=device, norm=norm, train_data=train_data, val_data=val_data,
            best_val_loss=best_val_loss, maha=maha,
        )

    # ── stats ────────────────────────────────────────────────────────────────

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        base = StatsResponse(
            model_name=MODEL_ID,
            version=VERSION,
            description=(
                "Detección de anomalías acústicas en maquinaria de curado de embutidos: 48 "
                "combinaciones fan/pump/slider/valve × 4 unidades × 3 niveles de ruido (dataset "
                "MIMII), cada una con el modelo final de su máquina (Entregable 42 v1.5). "
                "Ventilador, deslizador y válvula: autoencoder baseline, score = error medio de "
                "reconstrucción. Bomba: Audio-MAE ViT-Tiny, score = distancia de Mahalanobis "
                "en su espacio latente CLS proyectado por PCA."
            ),
            task_type="anomaly_detection_audio",
            framework="pytorch",
            inputs=[
                InputField(
                    name="audio_base64",
                    type="file",
                    format=["wav"],
                    description=(
                        "Grabación WAV de la máquina (base64 inline, ZIP+manifest.csv en batch)"
                    ),
                ),
                InputField(name="machine", type="str", description="fan | pump | slider | valve"),
                InputField(
                    name="machine_id", type="str", description="id_00 | id_02 | id_04 | id_06"
                ),
                InputField(name="snr", type="str", description="-6_dB | 0_dB | 6_dB"),
            ],
            outputs=[
                OutputField(
                    name="model_type",
                    type="str",
                    description=(
                        "baseline_autoencoder (fan/slider/valve) | audio_mae_vit_tiny (pump)"
                    ),
                ),
                OutputField(
                    name="score_type",
                    type="str",
                    description="reconstruction_mse (baseline) | mahalanobis (ViT-Tiny)",
                ),
                OutputField(
                    name="anomaly_score",
                    type="float",
                    description="Score de anomalía (señal de decisión, determinista)",
                ),
                OutputField(name="predicted_label", type="int", description="0=normal, 1=anómalo"),
                OutputField(
                    name="threshold_used",
                    type="float",
                    description="Umbral aplicado para esta combinación",
                ),
            ],
            metrics=dict(METRICS_REPORTED),
            runtime_stats=self._runtime_stats(),
        )
        return add_mlflow_run_to_stats(base, mlflow_run_id)
