"""Endpoint tests for the ``ml5-meat-cow-behaviour`` model."""
import sys
import types

import pytest

from app.domain.services.exceptions import InsufficientFramesError, InvalidVideoError
from app.plugins.ml5_meat_cow_behaviour.model_loader import model_zoo_config_file

PREFIX = "/models/ml5-meat-cow-behaviour"

# 32 base64 frames (content irrelevant — the FakePlugin never decodes them).
_FRAMES = ["dGVzdC1mcmFtZQ=="] * 32

INLINE_PAYLOAD = {
    "mode": "inline",
    "frames_base64": _FRAMES,
}

_BEHAVIORS = {"grazing", "walking", "drinking", "running", "grooming", "other", "none",
              "hidden", "resting-lying", "resting-standing", "ruminating-lying",
              "ruminating-standing"}


def test_health(client):
    """The health endpoint reports the model as loaded."""
    body = client.get(f"{PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "ml5-meat-cow-behaviour"
    assert body["loaded"] is True


def test_stats(client):
    """The stats endpoint returns the model name."""
    assert client.get(f"{PREFIX}/stats").json()["model_name"] == "ml5-meat-cow-behaviour"


def test_predict_inline(client):
    """An inline prediction returns a known behaviour with confidence and anomaly flag."""
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == "ml5-meat-cow-behaviour"
    assert body["prediction"] in _BEHAVIORS
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["is_anomaly"], bool)
    assert isinstance(body["behavior_idx"], int)


def test_predict_inline_too_few_frames(client):
    """Fewer frames than required are rejected with 422."""
    payload = {"mode": "inline", "frames_base64": ["dGVzdA=="] * 5}
    assert client.post(f"{PREFIX}/predict", json=payload).status_code == 422


def test_predict_batch(client):
    """Batch prediction returns a predictions list."""
    resp = client.post(f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/cows.mp4"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == "ml5-meat-cow-behaviour"
    assert isinstance(body["predictions"], list)


def test_predict_batch_invalid_video_maps_to_422(client, fake_plugins):
    """InvalidVideoError in batch mode maps to 422 with its message."""
    fake_plugins["ml5-meat-cow-behaviour"].raise_on_batch = InvalidVideoError(
        "Cannot open video file"
    )
    resp = client.post(f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/bad.mp4"})
    assert resp.status_code == 422
    assert "Cannot open video file" in resp.json()["detail"]


def test_predict_inline_insufficient_frames_maps_to_422(client, fake_plugins):
    """InsufficientFramesError in inline mode maps to 422."""
    fake_plugins["ml5-meat-cow-behaviour"].raise_on_inline = InsufficientFramesError(
        "not enough frames"
    )
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD)
    assert resp.status_code == 422


def test_train_classifier_succeeds(client):
    """Only the classifier supports /train now (detector stays out of scope)."""
    resp = client.post(
        f"{PREFIX}/train", json={"data_path": "/tmp/x.zip", "mlflow_run_id": "test-run-id"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "train_clips" in body["metrics"]


def test_train_without_mlflow_run_id_is_422(client):
    """mlflow_run_id is required — no default, never a silent/unpersisted retrain."""
    resp = client.post(f"{PREFIX}/train", json={"data_path": "/tmp/x.zip"})
    assert resp.status_code == 422


def test_model_zoo_config_file_does_not_import_model_zoo(tmp_path, monkeypatch):
    """The detector config is resolved inside the detectron2 package without importing
    detectron2.model_zoo, which needs pkg_resources (gone since setuptools 82)."""
    cfg = tmp_path / "detectron2" / "model_zoo" / "configs" / "COCO-Detection" / "x.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("MODEL: {}\n", encoding="utf-8")
    fake = types.ModuleType("detectron2")
    fake.__file__ = str(tmp_path / "detectron2" / "__init__.py")
    monkeypatch.setitem(sys.modules, "detectron2", fake)
    monkeypatch.delitem(sys.modules, "detectron2.model_zoo", raising=False)

    assert model_zoo_config_file("COCO-Detection/x.yaml") == str(cfg)
    assert "detectron2.model_zoo" not in sys.modules
    with pytest.raises(RuntimeError, match="not available"):
        model_zoo_config_file("COCO-Detection/missing.yaml")
