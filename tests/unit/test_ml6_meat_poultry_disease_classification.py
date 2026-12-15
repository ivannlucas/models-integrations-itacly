"""Endpoint tests for the ``ml6-meat-poultry-disease-classification`` model.

The endpoint tests use FakePlugin (wiring only). The last tests run the plugin's real pure
functions (majority vote, split, folder mapping) against the AI team's behaviour; numerical
correctness is in outputs/a06/verification_report.md.
"""
# The train() tests inspect the plugin's served ensembles (no public accessor) directly.
# pylint: disable=protected-access
import os

import pytest
from pydantic import TypeAdapter

from app.application.use_cases.predict_model_use_case import PredictModelUseCase
from app.domain.services.exceptions import InvalidImageError, ModelPersistenceError
from app.plugins.ml6_meat_poultry_disease_classification.exceptions import UnknownImageModalityError
from app.plugins.ml6_meat_poultry_disease_classification.predict_dto import (
    PredictBatchResponse,
    PredictInlineResponse,
    PredictRequest,
)

MODEL_ID = "ml6-meat-poultry-disease-classification"
PREFIX = f"/models/{MODEL_ID}"

_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwADhQGAWjR9awAAAABJRU5ErkJggg=="
)
INLINE_PAYLOAD = {"mode": "inline", "model_key": "thermal", "image_base64": _TINY_PNG_B64}


def test_health(client):
    """GET /health reports the model as ok and loaded."""
    body = client.get(f"{PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["model"] == MODEL_ID
    assert body["loaded"] is True


def test_stats(client):
    """GET /stats returns the model name."""
    body = client.get(f"{PREFIX}/stats").json()
    assert body["model_name"] == MODEL_ID


def test_predict_inline(client):
    """Inline thermal /predict returns the 3-model ensemble prediction."""
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert body["task"] == "thermal"
    assert body["prediction"] in ("healthy", "sick")
    assert set(body["model_predictions"]) == {"densenet121", "efficientnet_v2s", "resnet50"}
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_batch(client):
    """Batch rgb /predict returns 200 with per-image predictions."""
    resp = client.post(
        f"{PREFIX}/predict",
        json={"mode": "batch", "model_key": "rgb", "data_path": "/tmp/feces.zip"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert body["predictions"][0]["prediction"] == "ncd"


def test_predict_unknown_model_key_returns_422(client):
    """An unknown model_key is rejected with 422."""
    resp = client.post(f"{PREFIX}/predict", json={**INLINE_PAYLOAD, "model_key": "xray"})
    assert resp.status_code == 422


def test_predict_missing_model_key_maps_to_422(client, fake_plugins):
    """UnknownImageModalityError from the plugin maps to HTTP 422."""
    fake_plugins[MODEL_ID].raise_on_inline = UnknownImageModalityError("model_key requerido")
    resp = client.post(f"{PREFIX}/predict", json={"mode": "inline", "image_base64": _TINY_PNG_B64})
    assert resp.status_code == 422


def test_predict_inline_invalid_image_maps_to_422(client, fake_plugins):
    """InvalidImageError from the plugin maps to HTTP 422."""
    fake_plugins[MODEL_ID].raise_on_inline = InvalidImageError("bad")
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD)
    assert resp.status_code == 422


def test_train_returns_200_with_metrics(client):
    """training.supported=true (inbox/a06/manifest.yaml)."""
    resp = client.post(
        f"{PREFIX}/train",
        json={"data_path": "/tmp/x", "mlflow_run_id": "test-run-id", "task": "thermal"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mlflow_run_id"] == "test-run-id"
    assert 0.0 <= body["accuracy"] <= 1.0
    assert body["n_test"] > 0


def test_train_without_mlflow_run_id_returns_422(client):
    """/train without mlflow_run_id is rejected with 422."""
    resp = client.post(f"{PREFIX}/train", json={"data_path": "/tmp/x", "task": "thermal"})
    assert resp.status_code == 422


def test_train_with_empty_mlflow_run_id_returns_422(client):
    """/train with a blank mlflow_run_id is rejected with 422."""
    resp = client.post(
        f"{PREFIX}/train", json={"data_path": "/tmp/x", "mlflow_run_id": "  ", "task": "rgb"}
    )
    assert resp.status_code == 422


def test_train_without_task_returns_422(client):
    """/train without task is rejected with 422."""
    resp = client.post(
        f"{PREFIX}/train", json={"data_path": "/tmp/x", "mlflow_run_id": "test-run-id"}
    )
    assert resp.status_code == 422


# ── Real plugin code (pure functions) ─────────────────────────────────────

def test_majority_vote_three_way_tie_keeps_first_model_vote():
    """src/main.py uses Counter.most_common: on a 3-way tie the first model (vgg19_bn) wins
    (golden cases rgb_tie_001..003)."""
    # Lazy: postprocessing imports torch.
    from app.plugins.ml6_meat_poultry_disease_classification.postprocessing import (  # pylint: disable=import-outside-toplevel
        majority_vote,
    )

    assert majority_vote([0, 1, 3]) == 0
    assert majority_vote([3, 0, 1]) == 3
    assert majority_vote([1, 2, 2]) == 2


def test_class_folder_mapping_accepts_raw_and_logical_names():
    """Class folders map to indices by raw (Healthy) or logical (sick) name, per task."""
    # Lazy: training imports torch.
    from app.plugins.ml6_meat_poultry_disease_classification.training import (  # pylint: disable=import-outside-toplevel
        class_index_of_folder,
    )

    assert class_index_of_folder("Healthy", "thermal") == 0      # Mendeley ships Healthy/ and Sick/
    assert class_index_of_folder("sick", "thermal") == 1
    assert class_index_of_folder("pcrncd", "rgb") == 2
    assert class_index_of_folder("salmo", "rgb") == 3
    assert class_index_of_folder("pcrncd", "thermal") is None


def _make_raw(tmp_path, counts):
    for folder, n in counts.items():
        os.makedirs(tmp_path / folder)
        for i in range(n):
            (tmp_path / folder / f"{folder}.{i}.jpg").write_bytes(b"")
    return str(tmp_path)


def test_split_matches_ensure_data_splits_sizes(tmp_path):
    """70/15/15 with int() truncation per class, like src/utils/io.py::ensure_data_splits."""
    # Lazy: training imports torch.
    from app.plugins.ml6_meat_poultry_disease_classification.training import (  # pylint: disable=import-outside-toplevel
        split_dataset,
    )

    root = _make_raw(tmp_path, {"healthy": 86, "sick": 168})
    splits = split_dataset(root, "thermal")
    assert [len(splits[p]) for p in ("train", "val", "test")] == [177, 37, 40]
    assert splits["test"][0][1] == 0 and splits["test"][-1][1] == 1   # ImageFolder order
    again = split_dataset(root, "thermal")
    assert again == splits                                             # reproducible (seed 42)


def test_split_rejects_missing_class_and_too_few_images(tmp_path):
    """split_dataset rejects a missing class and a class with too few images."""
    # Lazy: training imports torch.
    from app.plugins.ml6_meat_poultry_disease_classification.training import (  # pylint: disable=import-outside-toplevel
        split_dataset,
    )

    with pytest.raises(ValueError, match="faltan"):
        split_dataset(_make_raw(tmp_path / "a", {"healthy": 20}), "thermal")
    with pytest.raises(ValueError, match="muy pocas"):
        split_dataset(_make_raw(tmp_path / "b", {"healthy": 6, "sick": 20}), "thermal")


@pytest.mark.parametrize(
    "payload",
    [
        {
            "mode": "inline",
            "model_key": "thermal",
            "image_base64": _TINY_PNG_B64,
            "mlflow_run_id": "run-1",
        },
        {"mode": "batch", "model_key": "rgb", "data_path": "/tmp/x.zip", "mlflow_run_id": "run-1"},
    ],
)
def test_predict_request_forwards_mlflow_run_id_to_plugin(payload):
    """The predict DTOs must declare mlflow_run_id: without it pydantic drops the field, the
    use case passes "" and the base model answers a request for the user's model (found during
    the a06 verification against the real server)."""
    seen = {}

    class _Spy:
        def predict_inline(self, *, features, model_key=None, threshold=None, mlflow_run_id=""):
            """Record the run id and model key and return a fixed inline response."""
            _ = features, threshold
            seen.update(run=mlflow_run_id, key=model_key)
            return PredictInlineResponse(
                model_id=MODEL_ID, task="thermal", prediction="sick", predicted_class_index=1,
                confidence=1.0, model_predictions={}, model_probabilities={}, features_used=[])

        def predict_batch(self, *, data_path, mlflow_run_id="", model_key=None):
            """Record the run id and model key and return an empty batch response."""
            _ = data_path
            seen.update(run=mlflow_run_id, key=model_key)
            return PredictBatchResponse(model_id=MODEL_ID, task="rgb", n_images=0, predictions=[])

    request = TypeAdapter(PredictRequest).validate_python(payload)
    PredictModelUseCase(_Spy()).execute(request)
    assert seen == {"run": "run-1", "key": payload["model_key"]}


@pytest.fixture(name="ml6_train_stubbed")
def fixture_ml6_train_stubbed(monkeypatch, tmp_path):
    """Real Ml6 plugin.train() with the long steps (data loading, epochs) and MLflow stubbed."""
    # Lazy: torch and the ml6 plugin are heavy.
    import torch  # pylint: disable=import-outside-toplevel

    from app.plugins.ml6_meat_poultry_disease_classification import (  # pylint: disable=import-outside-toplevel
        plugin as ml6,
    )

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 2)

        def forward(self, x):
            """Never called (training is stubbed); defined so the module is complete."""
            return self.head(x)

    instance = ml6.Ml6MeatPoultryDiseaseClassificationPlugin()
    base = {name: _Tiny() for name in ("densenet121", "efficientnet_v2s", "resnet50")}
    monkeypatch.setattr(
        ml6, "load_ensembles", lambda: ({"thermal": base, "rgb": {}}, torch.device("cpu"))
    )
    instance.load()
    splits = {"train": [("a", 0)] * 3, "val": [("b", 1)], "test": [("c", 0), ("d", 1)]}
    monkeypatch.setattr(ml6, "split_dataset", lambda root, task: splits)
    monkeypatch.setattr(ml6, "make_loaders", lambda splits, task, bs: {"test": None})
    monkeypatch.setattr(ml6, "train_model", lambda model, loaders, hp, dev, log: (model, 0.5, 3))
    monkeypatch.setattr(ml6, "predict_loader", lambda model, loader, dev: [0, 1])

    class _Tracker:
        def __init__(self, run_id=""):
            self.run_id = run_id

        def log_params(self, params):
            """Ignore the params."""

        def log_metrics(self, metrics, step=0):
            """Ignore the metrics."""

    monkeypatch.setattr("app.domain.services.mlflow_artifacts.BaseMLflowTracker", _Tracker)
    (tmp_path / "data").mkdir()
    return ml6, instance, base, str(tmp_path / "data")


def test_real_train_uploads_ensemble_and_never_touches_served_models(
    ml6_train_stubbed, monkeypatch
):
    """train() uploads the 3 models + metadata to the run and leaves the served ensemble intact."""
    ml6, instance, base, data_path = ml6_train_stubbed
    uploaded = {}

    def fake_upload(artifact_dir, run_id, metrics):
        uploaded["files"] = sorted(os.listdir(artifact_dir))
        uploaded["run"], uploaded["metrics"] = run_id, metrics

    monkeypatch.setattr(ml6, "upload_artifacts_to_mlflow", fake_upload)
    resp = instance.train(data_path=data_path, mlflow_run_id="run-9", task="thermal")
    assert uploaded["files"] == [
        "densenet121.pt",
        "efficientnet_v2s.pt",
        "metadata.json",
        "resnet50.pt",
    ]
    assert uploaded["run"] == "run-9" and resp.mlflow_run_id == "run-9"
    assert resp.accuracy == 1.0 and (resp.n_train, resp.n_val, resp.n_test) == (3, 1, 2)
    assert instance._ensembles["thermal"] is not None
    served = instance._ensembles["thermal"]
    assert all(served[n] is m for n, m in base.items())  # served models untouched


def test_training_child_loads_only_the_task_and_trains_in_place(ml6_train_stubbed, monkeypatch):
    """The async training child (load_for_training) loads only the retrained ensemble and
    fine-tunes it without a deep copy: the serving process in the same pod already holds both
    ensembles, and loading them again plus a copy of each model got the pod OOMKilled at 2Gi."""
    import torch  # pylint: disable=import-outside-toplevel  # heavy, as in the fixture

    ml6, _, base, data_path = ml6_train_stubbed
    loaded = []

    def fake_load_ensembles(tasks=("thermal", "rgb")):
        loaded.append(tasks)
        return {task: base for task in tasks}, torch.device("cpu")

    trained_objects = []

    def fake_train_model(model, _loaders, _hp, _dev, _log):
        trained_objects.append(model)
        return model, 0.5, 3

    monkeypatch.setattr(ml6, "load_ensembles", fake_load_ensembles)
    monkeypatch.setattr(ml6, "train_model", fake_train_model)
    monkeypatch.setattr(ml6, "upload_artifacts_to_mlflow", lambda *args: None)

    child = ml6.Ml6MeatPoultryDiseaseClassificationPlugin()
    child.load_for_training(data_path=data_path, mlflow_run_id="run-1", task="thermal")
    assert loaded == [("thermal",)] and set(child._ensembles) == {"thermal"}

    child.train(data_path=data_path, mlflow_run_id="run-1", task="thermal")
    assert [id(m) for m in trained_objects] == [id(m) for m in base.values()]  # no copies


def test_training_child_with_unknown_task_loads_nothing_and_train_rejects_it(
    ml6_train_stubbed, monkeypatch
):
    """An unknown task loads no ensemble; train() still answers with its usual ValueError (400)."""
    ml6, _, _, data_path = ml6_train_stubbed

    def _no_load(tasks=("thermal", "rgb")):
        raise AssertionError(f"nothing to load for an unknown task, got {tasks}")

    monkeypatch.setattr(ml6, "load_ensembles", _no_load)
    child = ml6.Ml6MeatPoultryDiseaseClassificationPlugin()
    child.load_for_training(data_path=data_path, mlflow_run_id="run-1", task="infrared")
    with pytest.raises(ValueError, match="task"):
        child.train(data_path=data_path, mlflow_run_id="run-1", task="infrared")


def test_real_train_fails_with_502_error_when_mlflow_upload_fails(ml6_train_stubbed, monkeypatch):
    """An MLflow upload failure in train() raises ModelPersistenceError."""
    ml6, instance, _, data_path = ml6_train_stubbed

    def broken_upload(*_args, **_kwargs):
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(ml6, "upload_artifacts_to_mlflow", broken_upload)
    with pytest.raises(ModelPersistenceError, match="mlflow down"):
        instance.train(data_path=data_path, mlflow_run_id="run-9", task="thermal")


def test_train_response_keeps_per_class_support_as_int():
    """classification_metrics returns support as int (like the batch metrics); TrainResponse must
    not coerce it to float (it used to answer "support": 2.0)."""
    from app.plugins.ml6_meat_poultry_disease_classification.postprocessing import (
        classification_metrics,
    )
    from app.plugins.ml6_meat_poultry_disease_classification.train_dto import TrainResponse

    report = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0], "thermal")
    resp = TrainResponse(
        detail="ok", task="thermal", accuracy=report["accuracy"],
        precision_weighted=report["precision_weighted"], recall_weighted=report["recall_weighted"],
        f1_weighted=report["f1_weighted"], per_class=report["per_class"], models={},
        n_train=1, n_val=1, n_test=4, training_time_s=0.1,
    )

    dumped = resp.model_dump(mode="json")["per_class"]
    assert all(isinstance(v["support"], int) for v in dumped.values())
    assert all(isinstance(v["f1"], float) for v in dumped.values())


def test_batch_rows_carry_a_thumbnail_only_when_the_image_was_classified(monkeypatch, tmp_path):
    """Every classified image of a batch carries annotated_image (a <=256 px JPEG) for the
    platform's results grid; an unreadable image keeps its error row without one."""
    import base64
    import io

    from PIL import Image

    from app.plugins.ml6_meat_poultry_disease_classification import plugin as ml6

    (tmp_path / "sick").mkdir()
    Image.new("RGB", (640, 480), (200, 40, 40)).save(tmp_path / "sick" / "bird.png")
    (tmp_path / "sick" / "broken.jpg").write_bytes(b"not an image")
    monkeypatch.setattr(ml6, "to_tensor", lambda image, task: __import__("torch").zeros(1))
    monkeypatch.setattr(ml6, "run_ensemble", lambda models, tensor, task: {
        "prediction": "sick", "predicted_class_index": 1, "confidence": 1.0,
        "model_predictions": {}, "model_probabilities": {}, "features_used": []})

    rows, y_true, _, _ = ml6._classify_images({}, None, "thermal", str(tmp_path))

    by_name = {row["filename"]: row for row in rows}
    assert "annotated_image" not in by_name["broken.jpg"] and by_name["broken.jpg"]["error"]
    thumb = Image.open(io.BytesIO(base64.b64decode(by_name["bird.png"]["annotated_image"])))
    assert thumb.format == "JPEG" and thumb.size == (256, 192)
    assert by_name["bird.png"]["true_class"] == "sick" and y_true == [1]
