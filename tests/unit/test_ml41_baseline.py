"""ml41 serves the baseline autoencoder for fan, slider and valve (Entregable 42 v1.5).

- routing: the machine picks the model, and every served threshold is the CSV's;
- fidelity: features and score are those of the AI team's original code (bit-identical), and the
  golden batch gives the expected scores (both skipped without the delivered code/audio/artifacts);
- training: the baseline is trained with the original procedure, lives only in the MLflow run and
  is the model a prediction with that run uses.
"""
# pylint: disable=protected-access  # unit tests of the plugin's private helpers
from __future__ import annotations

import base64
import csv
import io
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from app.domain.services import mlflow_artifacts
from app.domain.services.exceptions import UserModelUnavailableError
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly import (
    baseline, mlflow_utils, model_loader, plugin,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    BASELINE_TRAINING,
    MACHINE_IDS,
    MACHINES,
    MODEL_BASELINE,
    MODEL_BY_MACHINE,
    MODEL_VIT_TINY,
    SNRS,
)
from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.thresholds import (
    BASELINE_THRESHOLDS,
    VIT_TINY_THRESHOLDS,
    base_threshold,
)

REPO = Path(__file__).resolve().parents[2]
A41 = REPO / "inbox/a41/codigo"
RAW_0DB_FAN = REPO / "inbox/a42/codigo/data/raw/MIMII Dataset/0_dB_fan/id_00"
ARTIFACTS = REPO / "artifacts/ml41_meat_curing_machinery_acoustic_anomaly"
GOLDEN = REPO / "outputs/a41/datos_prueba"


# ── routing and thresholds ───────────────────────────────────────────────────

def test_final_model_per_machine():
    """fan/slider/valve: baseline; pump: ViT-Tiny (memoria del 42 v1.5)."""
    assert MODEL_BY_MACHINE == {"fan": MODEL_BASELINE, "slider": MODEL_BASELINE,
                                "valve": MODEL_BASELINE, "pump": MODEL_VIT_TINY}


def test_every_served_combination_has_its_models_threshold():
    """36 baseline + 12 ViT-Tiny thresholds, one per served combination and nothing else."""
    assert set(BASELINE_THRESHOLDS) == {(m, i, s) for m in ("fan", "slider", "valve")
                                        for i in MACHINE_IDS for s in SNRS}
    assert set(VIT_TINY_THRESHOLDS) == {("pump", i, s) for i in MACHINE_IDS for s in SNRS}
    for machine in MACHINES:
        table = BASELINE_THRESHOLDS if MODEL_BY_MACHINE[machine] == MODEL_BASELINE \
            else VIT_TINY_THRESHOLDS
        assert base_threshold(machine, "id_02", "6_dB") == table[(machine, "id_02", "6_dB")]


@pytest.mark.skipif(not (A41 / "reports/table_auc_por_caso.csv").exists(),
                    reason="needs the delivered a41 code (inbox/a41/codigo)")
def test_thresholds_are_the_delivered_csv_values():
    """Each threshold is the audit_fnr value of reports/table_auc_por_caso.csv for its model."""
    with open(A41 / "reports/table_auc_por_caso.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        key = (row["machine"], row["machine_id"], row["snr"])
        if row["experiment"] == "baseline" and row["machine"] != "pump":
            assert BASELINE_THRESHOLDS[key] == float(row["threshold"]), key
        elif row["experiment"] == "vit_tiny_pump":
            assert VIT_TINY_THRESHOLDS[key] == float(row["threshold"]), key


# ── fidelity to the original code ────────────────────────────────────────────

def _original_baseline_code():
    """The AI team's preprocess_baseline / baseline_ae modules (needs torchaudio)."""
    pytest.importorskip("torchaudio")
    if not A41.exists() or not RAW_0DB_FAN.exists():
        pytest.skip("needs inbox/a41/codigo and the MIMII 0_dB_fan/id_00 audio of inbox/a42/codigo")
    # Other delivered projects also call their package "src": import the 41's with a clean slate
    # and put back whatever was loaded before.
    saved = {name: module for name, module in sys.modules.items()
             if name == "src" or name.startswith("src.")}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(A41))
    try:
        # pylint: disable-next=import-outside-toplevel,import-error
        from src.data_processing.preprocess_baseline import _build_mel_transform, extract_features
        # pylint: disable-next=import-outside-toplevel,import-error
        from src.training.baseline_ae import score_files
    finally:
        sys.path.remove(str(A41))
        for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
            del sys.modules[name]
        sys.modules.update(saved)
    return _build_mel_transform, extract_features, score_files


def test_baseline_matches_the_original_code():
    """Same log-Mel features and score as the original, bit for bit, on real 8-channel clips."""
    build_mel, extract_features, score_files = _original_baseline_code()
    weights = ARTIFACTS / "baseline/baseline_fan_0_dB_id_00.pth"
    if not weights.exists():
        pytest.skip("needs the local copy of the ml41 artifacts")
    cpu = torch.device("cpu")
    model = model_loader.build_baseline(
        torch.load(weights, map_location=cpu, weights_only=True), cpu
    )
    stats = np.load(ARTIFACTS / "baseline/baseline_fan_0_dB_id_00_stats.npz")
    mel = build_mel(cpu)
    clips = [RAW_0DB_FAN / "abnormal/00000002.wav", RAW_0DB_FAN / "normal/00000927.wav"]
    for clip in clips:
        original = extract_features(str(clip), mel, cpu)
        ported = baseline.baseline_logmel(str(clip))
        np.testing.assert_array_equal(ported, original)
        expected = score_files(model, [original], stats["mean"], stats["std"], cpu)[0]
        assert baseline.baseline_score(model, ported, stats["mean"], stats["std"], cpu) == expected


@pytest.mark.skipif(not (ARTIFACTS / "baseline/baseline_fan_0_dB_id_00.pth").exists(),
                    reason="needs the local copy of the ml41 artifacts")
def test_golden_batch(monkeypatch):
    """predict_batch_golden.zip gives the expected_golden.csv scores and labels (22/22)."""
    monkeypatch.delenv("STORAGE_BUCKET", raising=False)
    instance = plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin()
    instance.load()
    predictions = instance.predict_batch(
        data_path=str(GOLDEN / "predict_batch_golden.zip")
    ).predictions
    with open(GOLDEN / "expected_golden.csv", encoding="utf-8") as f:
        expected = {row["filename"]: row for row in csv.DictReader(f)}
    assert len(predictions) == len(expected) == 22
    for row in predictions:
        exp = expected[row["filename"]]
        assert row["model_type"] == exp["esperado_model_type"] == MODEL_BASELINE
        assert row["score_type"] == "reconstruction_mse"
        assert row["anomaly_score"] == pytest.approx(float(exp["esperado_anomaly_score"]), rel=5e-3)
        assert row["predicted_label"] == int(exp["esperado_predicted_label"])
        assert row["threshold_used"] == float(exp["esperado_threshold_used"])


# ── training and serving a retrained baseline ────────────────────────────────

def _wav(seed: int, loud: bool) -> bytes:
    """1 s of 16 kHz noise; the 'abnormal' clips are louder and higher pitched."""
    rng = np.random.default_rng(seed)
    t = np.arange(16000) / 16000
    tone = np.sin(2 * np.pi * (3000 if loud else 440) * t)
    signal = 0.05 * rng.standard_normal(16000) + 0.1 * tone
    out = io.BytesIO()
    sf.write(out, (signal * (4 if loud else 1)).astype(np.float32), 16000, format="WAV")
    return out.getvalue()


@pytest.fixture(name="runtime")
def fixture_runtime(tmp_path, monkeypatch):
    """Real plugin over a temporary base baseline, with MLflow faked and a short training."""
    artifact_root = tmp_path / "artifacts"
    store = SimpleNamespace(local_dir=artifact_root, path=lambda name: artifact_root / name)
    monkeypatch.setattr(model_loader, "_store", store)
    monkeypatch.setattr(plugin, "ensure_artifacts_downloaded", lambda: None)
    monkeypatch.setitem(BASELINE_TRAINING, "epochs", 2)
    weights, stats = model_loader.baseline_paths("fan", "id_00", "0_dB")
    (artifact_root / weights).parent.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(baseline.BaselineAutoencoder().state_dict(), artifact_root / weights)
    np.savez(artifact_root / stats, mean=np.full(64, -40.0), std=np.full(64, 10.0))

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
            """Copy the fake remote 'model' folder out, or '' without artifacts."""
            assert artifact_path == "model"
            if not remote.exists():
                return ""
            return shutil.copytree(remote, Path(destination) / "model")

    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", Tracker)
    instance = plugin.Ml41MeatCuringMachineryAcousticAnomalyPlugin()
    instance.load()
    train_zip = tmp_path / "train.zip"
    with zipfile.ZipFile(train_zip, "w") as archive:
        for i in range(10):
            archive.writestr(f"0_dB_fan/id_00/normal/{i:08d}.wav", _wav(i, False))
        for i in range(4):
            archive.writestr(f"0_dB_fan/id_00/abnormal/{i:08d}.wav", _wav(100 + i, True))
    return SimpleNamespace(instance=instance, remote=remote, train_zip=train_zip,
                           base=(artifact_root / weights, artifact_root / stats))


def test_train_baseline_lives_only_in_mlflow_and_serves_with_its_run(runtime):
    """A fan retrain is a baseline: evaluated on the last 10 % of normals, staged in MLflow."""
    base_bytes = [p.read_bytes() for p in runtime.base]
    result = runtime.instance.train(data_path=str(runtime.train_zip), mlflow_run_id="run-1")
    metrics = result.per_combination[0]
    assert metrics.model_type == MODEL_BASELINE
    assert metrics.n_abnormal_samples == 4
    assert metrics.auc_maha is None and metrics.auc_mse is not None
    assert metrics.threshold is not None
    assert [p.read_bytes() for p in runtime.base] == base_bytes  # base untouched

    combo_dir = runtime.remote / "fan/id_00/0_dB"
    assert sorted(p.name for p in combo_dir.iterdir()) == ["baseline.pth", "baseline_stats.npz"]
    saved = torch.load(combo_dir / "baseline.pth", weights_only=True)
    assert saved["threshold"] == metrics.threshold
    stats = np.load(combo_dir / "baseline_stats.npz")
    assert stats["mean"].shape == (64,) and int(stats["n_train"]) == metrics.n_train

    audio = base64.b64encode(_wav(100, True)).decode()
    features = {"machine": "fan", "machine_id": "id_00", "snr": "0_dB", "audio_base64": audio}
    retrained = runtime.instance.predict_inline(features=features, mlflow_run_id="run-1")
    served = runtime.instance.predict_inline(features=features)
    assert retrained.threshold_used == metrics.threshold
    assert served.threshold_used == BASELINE_THRESHOLDS[("fan", "id_00", "0_dB")]
    assert retrained.model_type == served.model_type == MODEL_BASELINE
    assert retrained.anomaly_score != served.anomaly_score


def test_train_baseline_without_abnormal_clips_is_uncalibrated(runtime, tmp_path):
    """Without abnormal clips the threshold is None (no reuse of the base calibration)."""
    normal_only = tmp_path / "normal.zip"
    with zipfile.ZipFile(runtime.train_zip) as src, zipfile.ZipFile(normal_only, "w") as dst:
        for name in src.namelist():
            if "/normal/" in name:
                dst.writestr(name, src.read(name))
    result = runtime.instance.train(data_path=str(normal_only), mlflow_run_id="run-1")
    assert result.per_combination[0].threshold is None
    assert torch.load(runtime.remote / "fan/id_00/0_dB/baseline.pth",
                      weights_only=True)["threshold"] is None


def test_train_baseline_needs_two_normal_clips(runtime, tmp_path):
    """One normal clip leaves nothing to train on after the 90/10 file split: a clear error."""
    one = tmp_path / "one.zip"
    with zipfile.ZipFile(one, "w") as archive:
        archive.writestr("0_dB_fan/id_00/normal/00000000.wav", _wav(0, False))
    with pytest.raises(ValueError, match="al menos 2"):
        runtime.instance.train(data_path=str(one), mlflow_run_id="run-1")


def test_old_vit_run_for_a_baseline_machine_is_not_served(runtime):
    """A run trained when fan was a ViT-Tiny (best.pth + maha_stats.npz) has no fan baseline."""
    old = runtime.remote / "fan/id_00/0_dB"
    old.mkdir(parents=True)
    (old / "best.pth").write_bytes(b"old vit")
    (old / "maha_stats.npz").write_bytes(b"old vit")
    with pytest.raises(UserModelUnavailableError, match="run-1"):
        mlflow_utils.download_user_model_from_mlflow("run-1")
