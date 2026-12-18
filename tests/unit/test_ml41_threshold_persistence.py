"""Regression tests for model-specific calibration, using temporary real checkpoints.

Only the expensive neural-network training/audio decoding is replaced. The real
train orchestration, threshold calculation, torch serialization, local/MLflow
loaders and both prediction methods are exercised without touching user artifacts.
The retrained model must live only in MLflow: the fixed base checkpoint is never
written by train().
"""
import hashlib
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.domain.services.exceptions import (
    ModelPersistenceError,
    UnsupportedMachineConfigurationError,
    UserModelUnavailableError,
)
from app.application.use_cases.predict_model_use_case import PredictModelUseCase
from app.domain.services import mlflow_artifacts
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly import (
    mlflow_utils, model_loader, plugin,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.thresholds import (
    VIT_TINY_THRESHOLDS as THRESHOLDS,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.predict_dto import PredictBatchRequest

# pump: the machine still served by the ViT-Tiny (the baseline machines: test_ml41_baseline.py).
COMBINATION = ("pump", "id_00", "0_dB")
FEATURES = {"machine": "pump", "machine_id": "id_00", "snr": "0_dB", "audio_base64": "test-audio"}


@pytest.fixture(name="runtime")
def fixture_runtime(tmp_path, monkeypatch):
    """Real ml41 plugin over a temporary base checkpoint, with training and MLflow faked."""
    artifact_root = tmp_path / "artifacts"
    store = SimpleNamespace(local_dir=artifact_root, path=lambda name: artifact_root / name)
    monkeypatch.setattr(model_loader, "_store", store)
    # 5 synthetic clips per combination: a batch of 2 keeps the original drop_last split usable.
    monkeypatch.setitem(plugin.TRAINING_HYPERPARAMS_BY_MACHINE, "pump",
                        {**plugin.TRAINING_HYPERPARAMS_BY_MACHINE["pump"], "batch_size": 2})
    for module in (plugin, model_loader, mlflow_utils):
        monkeypatch.setattr(
            module, "build_model", lambda machine, device: torch.nn.Linear(2, 2).to(device)
        )
        monkeypatch.setattr(module, "_safe_device", lambda: torch.device("cpu"))

    combo_dir = artifact_root / model_loader.combination_dir(*COMBINATION)
    combo_dir.mkdir(parents=True)
    checkpoint = {
        "model_state_dict": torch.nn.Linear(2, 2).state_dict(),
        "norm_mean": 0.0, "norm_std": 1.0,
    }
    torch.save(checkpoint, combo_dir / "best.pth")
    np.savez(combo_dir / "maha_stats.npz", mean=np.zeros(2), inv_cov=np.eye(2), has_pca=False)

    downloads = []
    monkeypatch.setattr(plugin, "ensure_artifacts_downloaded", lambda: downloads.append(True))
    monkeypatch.setattr(plugin, "wav_to_logmel", lambda path: np.full(
        (1, 2, 2), 10.0 if "abnormal" in Path(path).parts else 1.0, dtype=np.float32,
    ))
    monkeypatch.setattr(plugin, "audio_base64_to_logmel", lambda value: np.ones((1, 2, 2)))
    monkeypatch.setattr(plugin, "fine_tune", lambda *args: (0.1, {}))
    monkeypatch.setattr(plugin, "get_cls_embedding_single", lambda model, tensor, device:
                        np.repeat(float(tensor.flatten()[0]), 2))
    monkeypatch.setattr(
        plugin, "fit_mahalanobis", lambda *args, **kwargs: (np.zeros(2), np.eye(2), None)
    )
    monkeypatch.setattr(plugin, "run_inference_single", lambda *args: 0.2)
    monkeypatch.setattr(plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin, "_score_features",
                        staticmethod(lambda ctx, features: 12.0))

    remote = tmp_path / "mlflow-model"

    class Tracker:
        """MLflow tracker stand-in that keeps the run's 'model' artifacts in one folder."""

        def __init__(self, run_id):
            self.run_id = run_id

        def log_params(self, values):
            """Ignore params."""

        def log_metrics(self, values):
            """Ignore metrics."""

        def upload_artifacts(self, path, artifact_path):
            """Copy the uploaded 'model' folder to the fake remote."""
            assert artifact_path == "model"
            shutil.copytree(path, remote, dirs_exist_ok=True)

        def download_artifacts(self, destination, artifact_path):
            """Copy the fake remote 'model' folder out, or return '' if nothing was uploaded."""
            assert artifact_path == "model"
            if not remote.exists():
                return ""  # BaseMLflowTracker's answer for a run without artifacts
            return shutil.copytree(remote, Path(destination) / "model")

    # train() and download_user_model_from_mlflow() reach MLflow through the shared helpers.
    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", Tracker)
    instance = plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin()
    instance.load()
    downloads.clear()
    batch = tmp_path / "batch.zip"
    with zipfile.ZipFile(batch, "w") as archive:
        archive.writestr("manifest.csv", "filename,machine,machine_id,snr\na.wav,pump,id_00,0_dB\n")
        archive.writestr("a.wav", b"test audio")
    return SimpleNamespace(instance=instance, combo_dir=combo_dir, remote=remote,
                           downloads=downloads, batch=batch, checkpoint=checkpoint)


def training_zip(tmp_path, with_anomalies):
    """Build a training ZIP with 5 normal clips and, optionally, one abnormal clip."""
    path = tmp_path / "train.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(5):
            archive.writestr(f"0_dB_pump/id_00/normal/{i}.wav", b"normal")
        if with_anomalies:
            archive.writestr("0_dB_pump/id_00/abnormal/0.wav", b"abnormal")
    return path


def _md5(path):
    """MD5 hex digest of a file's bytes."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def test_train_persists_calibration_only_in_mlflow(runtime, tmp_path):
    """The learned threshold is saved only in the MLflow run and used when that run is requested."""
    instance = runtime.instance
    base_files = (runtime.combo_dir / "best.pth", runtime.combo_dir / "maha_stats.npz")
    base_md5 = [_md5(path) for path in base_files]
    # Prime the cache with the original checkpoint and its static threshold.
    assert instance.predict_inline(features=FEATURES).threshold_used == THRESHOLDS[COMBINATION]

    result = instance.train(data_path=str(training_zip(tmp_path, True)), mlflow_run_id="run-1")
    learned = result.per_combination[0].threshold
    assert learned > 12.0 > THRESHOLDS[COMBINATION]
    assert result.upload_warning is None
    assert runtime.downloads == []

    # The fixed base checkpoint is untouched, on disk and in the served cache.
    assert [_md5(path) for path in base_files] == base_md5
    assert instance.predict_inline(features=FEATURES).threshold_used == THRESHOLDS[COMBINATION]
    remote_checkpoint = torch.load(runtime.remote / "pump/id_00/0_dB/best.pth", weights_only=False)
    assert remote_checkpoint["threshold"] == learned

    # A separate plugin instance recovers the calibration from the MLflow run only.
    fresh = plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin()
    fresh.load()
    assert fresh.predict_inline(features=FEATURES).threshold_used == THRESHOLDS[COMBINATION]
    inline = fresh.predict_inline(features=FEATURES, mlflow_run_id="run-1")
    batch = fresh.predict_batch(data_path=str(runtime.batch), mlflow_run_id="run-1").predictions[0]
    assert inline.threshold_used == batch["threshold_used"] == learned
    assert inline.predicted_label == batch["predicted_label"] == 0
    override = fresh.predict_inline(features=FEATURES, threshold=0.0, mlflow_run_id="run-1")
    assert override.threshold_used == 0.0
    assert override.predicted_label == 1
    assert fresh.predict_inline(features=FEATURES, mlflow_run_id="run-1").threshold_used == learned
    routed = PredictModelUseCase(fresh).execute(PredictBatchRequest(
        data_path=str(runtime.batch), mlflow_run_id="run-1", threshold=0.0,
    ))
    assert routed.predictions[0]["threshold_used"] == 0.0
    assert routed.predictions[0]["predicted_label"] == 1


def test_training_never_reads_the_base_checkpoint_and_normalizes_with_user_data(
    runtime, tmp_path, monkeypatch
):
    """Port of trainer.py::run_training: the original never fine-tunes (an existing best.pth is
    skipped, force=True trains a NEW model), and its normalization comes from the train split."""
    loaded = []
    real_load = torch.load
    monkeypatch.setattr(
        plugin.torch,
        "load",
        lambda path, *a, **k: loaded.append(str(path)) or real_load(path, *a, **k),
    )
    runtime.instance.train(data_path=str(training_zip(tmp_path, True)), mlflow_run_id="run-1")
    assert not any(p.endswith("best.pth") and str(runtime.combo_dir) in p for p in loaded)
    retrained = real_load(runtime.remote / "pump/id_00/0_dB/best.pth", weights_only=False)
    # the synthetic normal clips are all 1.0
    assert retrained["norm_mean"] == pytest.approx(1.0)
    assert retrained["norm_mean"] != runtime.checkpoint["norm_mean"]


def test_too_few_clips_for_the_original_split_is_a_clear_error(runtime, tmp_path, monkeypatch):
    """Too few clips for the original batch split raise a clear ValueError."""
    monkeypatch.setitem(plugin.TRAINING_HYPERPARAMS_BY_MACHINE, "pump",
                        {**plugin.TRAINING_HYPERPARAMS_BY_MACHINE["pump"], "batch_size": 32})
    with pytest.raises(ValueError, match="no bastan"):
        runtime.instance.train(data_path=str(training_zip(tmp_path, True)), mlflow_run_id="run-1")


def test_train_without_mlflow_run_fails_and_does_not_persist(runtime, tmp_path):
    """train() without a run fails and writes nothing."""
    base_md5 = _md5(runtime.combo_dir / "best.pth")
    with pytest.raises(ModelPersistenceError, match="Sin run de MLflow"):
        runtime.instance.train(data_path=str(training_zip(tmp_path, True)), mlflow_run_id="")
    assert _md5(runtime.combo_dir / "best.pth") == base_md5
    assert not runtime.remote.exists()


def test_train_fails_when_mlflow_upload_fails(runtime, tmp_path, monkeypatch):
    """A failed MLflow upload makes train() fail and leaves the base intact."""
    base_md5 = _md5(runtime.combo_dir / "best.pth")

    def unreachable(self, path, artifact_path):
        """Simulate an unreachable MLflow server."""
        raise ConnectionError("MLflow unreachable")

    monkeypatch.setattr(mlflow_artifacts.BaseMLflowTracker, "upload_artifacts", unreachable)
    with pytest.raises(ModelPersistenceError, match="MLflow unreachable"):
        runtime.instance.train(data_path=str(training_zip(tmp_path, True)), mlflow_run_id="run-1")
    assert _md5(runtime.combo_dir / "best.pth") == base_md5


def test_predict_with_run_missing_the_combination_fails_instead_of_serving_base(runtime):
    """A run without the requested combination fails rather than serving the base model."""
    other = runtime.remote / "pump/id_02/0_dB"
    other.mkdir(parents=True)
    shutil.copy(runtime.combo_dir / "best.pth", other / "best.pth")
    shutil.copy(runtime.combo_dir / "maha_stats.npz", other / "maha_stats.npz")
    with pytest.raises(UserModelUnavailableError, match="pump/id_00/0_dB"):
        runtime.instance.predict_inline(features=FEATURES, mlflow_run_id="run-1")
    batch = runtime.instance.predict_batch(data_path=str(runtime.batch), mlflow_run_id="run-1")
    assert "pump/id_00/0_dB" in batch.predictions[0]["error"]
    # The message names what the run does hold, so the user can fix the manifest.
    assert "solo incluye: pump/id_02/0_dB" in batch.predictions[0]["error"]
    assert "predicted_label" not in batch.predictions[0]


def test_predict_with_run_without_model_fails_instead_of_serving_base(runtime):
    """A run without any model fails rather than serving the base model."""
    with pytest.raises(UserModelUnavailableError, match="run-404"):
        runtime.instance.predict_inline(features=FEATURES, mlflow_run_id="run-404")


def test_normal_only_training_does_not_reuse_old_calibration(runtime, tmp_path):
    """Normal-only training leaves the run uncalibrated unless a threshold is given."""
    result = runtime.instance.train(
        data_path=str(training_zip(tmp_path, False)), mlflow_run_id="run-1"
    )
    assert result.per_combination[0].threshold is None
    fresh = plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin()
    fresh.load()
    # The served base model keeps its original calibration.
    assert fresh.predict_inline(features=FEATURES).threshold_used == THRESHOLDS[COMBINATION]
    run_id = "run-1"
    with pytest.raises(UnsupportedMachineConfigurationError, match="no calibrated"):
        fresh.predict_inline(features=FEATURES, mlflow_run_id=run_id)
    batch = fresh.predict_batch(data_path=str(runtime.batch), mlflow_run_id=run_id)
    assert "no calibrated" in batch.predictions[0]["error"]
    assert "predicted_label" not in batch.predictions[0]
    override_inline = fresh.predict_inline(features=FEATURES, threshold=20.0, mlflow_run_id=run_id)
    assert override_inline.predicted_label == 0
    override_batch = fresh.predict_batch(
        data_path=str(runtime.batch), mlflow_run_id=run_id, threshold=20.0
    )
    assert override_batch.predictions[0]["threshold_used"] == 20.0
    assert override_batch.predictions[0]["predicted_label"] == 0


@pytest.mark.parametrize("source", ["local", "mlflow"])
@pytest.mark.parametrize("calibration", ["legacy", 0.0, 20.0, None])
def test_checkpoint_loader_compatibility(runtime, source, calibration):
    """Local and MLflow loaders read legacy and new checkpoint thresholds alike."""
    checkpoint = runtime.checkpoint.copy()
    if calibration != "legacy":
        checkpoint["threshold"] = calibration
    torch.save(checkpoint, runtime.combo_dir / "best.pth")
    expected = THRESHOLDS[COMBINATION] if calibration == "legacy" else calibration
    if source == "local":
        loaded = model_loader.load_checkpoint(*COMBINATION, torch.device("cpu"))
        assert loaded.threshold == expected
    else:
        shutil.copytree(runtime.combo_dir, runtime.remote / "pump/id_00/0_dB")
        combinations, temporary_dir = mlflow_utils.download_user_model_from_mlflow("run-1")
        try:
            assert combinations[COMBINATION]["threshold"] == expected
        finally:
            shutil.rmtree(temporary_dir)
