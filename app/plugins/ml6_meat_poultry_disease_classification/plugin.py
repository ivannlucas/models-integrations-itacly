"""Ml6MeatPoultryDiseaseClassification — deep-ensemble poultry disease classifier (use case a06).

Serves the AI team's two majority-voting ensembles (src/main.py::predict):

- ``model_key="thermal"``: DenseNet-121 + EfficientNetV2-S + ResNet-50 → healthy / sick.
- ``model_key="rgb"``: VGG19-BN + EfficientNet-B7 + MobileNetV3-L → healthy / cocci / ncd / salmo.

train() retrains the three base models of one ensemble with the original procedure
(training.py) and keeps the result ONLY in the MLflow run (manifest.training,
inbox/a06/manifest.yaml); the base artifacts are never written.
"""
from __future__ import annotations

import base64
import binascii
import copy
import json
import logging
import os
import shutil
import tempfile
import time
from typing import Any

import torch

from app.application.dto.stats_dto import InputField, OutputField, StatsResponse
from app.domain.ports.model_plugin_port import ModelPluginPort
from app.domain.services.exceptions import (
    InvalidImageError,
    ModelPersistenceError,
    UserModelUnavailableError,
)
from app.domain.services.image_thumbnail import encode_thumbnail
from app.domain.services.mlflow_artifacts import (
    add_mlflow_run_to_stats,
    removing_dir,
    require_train_tracker,
)
from app.domain.services.plugin_runtime import PluginRuntimeMixin
from app.infrastructure.archive import safe_extract_zip
from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml6_meat_poultry_disease_classification.constants import (
    CLASS_NAMES,
    FRAMEWORK,
    IMAGE_EXTENSIONS,
    MLFLOW_METADATA_FILENAME,
    MODEL_FILENAMES,
    MODEL_ID,
    REPORTED_TEST_METRICS,
    TASK_MODELS,
    TASKS,
    TRAIN_EPOCHS,
    TRAIN_GAMMA,
    TRAIN_HYPERPARAMS,
    TRAIN_MIN_DELTA,
    TRAIN_PATIENCE,
    TRAIN_SEED,
    TRAIN_STEP_SIZE,
    VERSION,
)
from app.plugins.ml6_meat_poultry_disease_classification.exceptions import UnknownImageModalityError
from app.plugins.ml6_meat_poultry_disease_classification.mlflow_utils import (
    download_user_model_from_mlflow,
    upload_artifacts_to_mlflow,
)
from app.plugins.ml6_meat_poultry_disease_classification.model_loader import load_ensembles
from app.plugins.ml6_meat_poultry_disease_classification.postprocessing import (
    classification_metrics,
    run_ensemble,
)
from app.plugins.ml6_meat_poultry_disease_classification.predict_dto import (
    PredictBatchResponse,
    PredictInlineResponse,
)
from app.plugins.ml6_meat_poultry_disease_classification.preprocessing import (
    decode_image,
    input_warnings,
    load_image,
    to_tensor,
)
from app.plugins.ml6_meat_poultry_disease_classification.train_dto import TrainResponse
from app.plugins.ml6_meat_poultry_disease_classification.training import (
    class_index_of_folder,
    ensemble_predictions,
    make_loaders,
    predict_loader,
    split_dataset,
    train_model,
)

logger = logging.getLogger(__name__)


def _require_task(model_key: str | None) -> str:
    """Validate the ensemble selector (model_key / task)."""
    if model_key not in TASKS:
        raise UnknownImageModalityError(
            f"model_key debe ser 'thermal' (imagen térmica del ave) o 'rgb' (imagen RGB de heces); "
            f"recibido: {model_key!r}."
        )
    return model_key


def _unwrap_single_dir(path: str) -> str:
    """A ZIP whose only entry is a folder → that folder."""
    entries = os.listdir(path)
    if len(entries) == 1 and os.path.isdir(os.path.join(path, entries[0])):
        return os.path.join(path, entries[0])
    return path


def _read_image_bytes(features: dict) -> tuple[bytes, list[str]]:
    """Return the raw bytes of the inline image and the feature it came from."""
    if features.get("image_path"):
        path = features["image_path"]
        if os.path.splitext(path)[1].lower() not in IMAGE_EXTENSIONS:
            raise InvalidImageError(f"Extensión no soportada. Usa {sorted(IMAGE_EXTENSIONS)}")
        if not os.path.isfile(path):
            raise InvalidImageError(f"image_path no existe: {path}")
        with open(path, "rb") as fh:
            return fh.read(), ["image_path"]
    if features.get("image_base64"):
        try:
            image_bytes = base64.b64decode(features["image_base64"], validate=False)
        except (binascii.Error, ValueError) as exc:
            raise InvalidImageError(f"image_base64 no es base64 válido: {exc}") from exc
        return image_bytes, ["image_base64"]
    raise InvalidImageError("features debe contener 'image_path' o 'image_base64'")


def _list_images(image_dir: str) -> list[str]:
    """Relative paths of every image under ``image_dir``, sorted."""
    return sorted(
        os.path.relpath(os.path.join(root, f), image_dir)
        for root, _, names in os.walk(image_dir) for f in names
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    )


def _classify_one(
    models: dict, device: torch.device, task: str, image_dir: str, rel: str,
) -> tuple[dict, dict | None]:
    """Batch row of one image and the ensemble result (``None`` when the image failed).

    The row also carries the photo as ``annotated_image`` (a small JPEG, see image_thumbnail.py)
    for the platform's results grid: the extracted ZIP is deleted once predict_batch returns.
    """
    try:
        image = load_image(os.path.join(image_dir, rel))
        result = run_ensemble(models, to_tensor(image, task).to(device), task)
    except Exception as exc:  # pylint: disable=broad-exception-caught  # per-image error row
        return {"filename": os.path.basename(rel), "path": rel, "error": str(exc)}, None
    row = {"filename": os.path.basename(rel), "path": rel, **result}
    warnings = input_warnings(image, task)
    if warnings:
        row["warnings"] = warnings
    row["annotated_image"] = encode_thumbnail(image)
    return row, result


def _evaluated_metrics(y_true: list, y_pred: list, votes: dict, task: str, n_rows: int):
    """Ensemble + per-model metrics when every batch image carried its true class, else None."""
    evaluated = None
    if y_true and len(y_true) == n_rows:
        evaluated = {"ensemble": classification_metrics(y_true, y_pred, task)}
        for name, model_votes in votes.items():
            evaluated[name] = classification_metrics(y_true, model_votes, task)
    return evaluated


def _classify_images(models: dict, device: torch.device, task: str, image_dir: str) -> tuple:
    """Classify every image of ``image_dir``: ``(rows, y_true, y_pred, votes)``.

    ``y_true``/``y_pred``/``votes`` only cover images inside a class-named folder.
    """
    rows, y_true, votes = [], [], {name: [] for name in models}
    y_pred: list[int] = []
    for rel in _list_images(image_dir):
        parent = os.path.basename(os.path.dirname(rel))
        true_idx = class_index_of_folder(parent, task) if parent else None
        row, result = _classify_one(models, device, task, image_dir, rel)
        if result is None:
            rows.append(row)
            continue
        if true_idx is not None:
            row["true_class"] = CLASS_NAMES[task][true_idx]
            y_true.append(true_idx)
            y_pred.append(result["predicted_class_index"])
            for name, cls in result["model_predictions"].items():
                votes[name].append(CLASS_NAMES[task].index(cls))
        rows.append(row)
    return rows, y_true, y_pred, votes


def _rng_devices(device: torch.device) -> list[int]:
    """CUDA devices whose RNG ``torch.random.fork_rng`` must save/restore during train()."""
    return [device.index or 0] if device.type == "cuda" else []


def _epoch_logger(tracker, name: str):
    """Per-epoch MLflow logger of base model ``name`` (metrics prefixed with its name)."""
    def _log(epoch, values, _name=name):
        tracker.log_metrics({f"{_name}_{k}": v for k, v in values.items()}, step=epoch)
    return _log


def _model_report(report: dict, best_val_acc: float, epochs: int) -> dict:
    """train() report of one base model: its test metrics (no per-class), best val acc, epochs."""
    return {
        "test": {k: v for k, v in report.items() if k != "per_class"},
        "best_val_accuracy": round(best_val_acc, 4), "epochs_run": epochs,
    }


def _upload_ensemble(trained: dict, task: str, mlflow_run_id: str, final_metrics: dict) -> None:
    """Save ``model/<name>.pt`` + metadata.json of the retrained ensemble to the MLflow run."""
    upload_dir = tempfile.mkdtemp(prefix="ml6_mlflow_upload_")
    try:
        for name, model in trained.items():
            torch.save(model.state_dict(), os.path.join(upload_dir, MODEL_FILENAMES[name]))
        metadata_path = os.path.join(upload_dir, MLFLOW_METADATA_FILENAME)
        with open(metadata_path, "w", encoding="utf-8") as fh:
            json.dump({"task": task, "class_names": list(CLASS_NAMES[task]),
                       "model_names": list(TASK_MODELS[task])}, fh)
        upload_artifacts_to_mlflow(upload_dir, mlflow_run_id, final_metrics)
    except Exception as exc:
        logger.error("ml6 train(): MLflow upload failed: %s", exc)
        raise ModelPersistenceError(
            f"El ensemble reentrenado no se ha podido guardar en MLflow: {exc}"
        ) from exc
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


class Ml6MeatPoultryDiseaseClassificationPlugin(PluginRuntimeMixin, ModelPluginPort):
    """Two independent 3-model majority-voting image ensembles (thermal / rgb)."""

    def __init__(self) -> None:
        """Initialize an unloaded plugin (runtime counters start at the mixin defaults)."""
        self._ensembles: dict[str, dict[str, Any]] | None = None
        self._device: torch.device | None = None
        # True only in the async training child, whose plugin is discarded after train().
        self._train_in_place = False

    # ── lifecycle ──────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load the six base checkpoints (both ensembles)."""
        self._ensembles, self._device = load_ensembles()
        logger.info("Ml6MeatPoultryDiseaseClassificationPlugin loaded: %s", MODEL_ID)

    def load_for_training(self, **train_kwargs) -> None:
        """Load only the ensemble being retrained, and let train() fine-tune it in place.

        The serving process in the same pod already holds both ensembles; loading them again
        here plus a deep copy of each model doubled (thermal) or more (rgb) the pod's memory.
        This plugin instance only lives for one train() call, so nothing else reads the models
        it mutates. An unknown task loads nothing and train() rejects it with its usual 400.
        """
        task = train_kwargs.get("task", "")
        self._train_in_place = True
        if task in TASKS:
            self._ensembles, self._device = load_ensembles((task,))
        logger.info("ml6 training child loaded the '%s' ensemble only", task)

    def is_loaded(self) -> bool:
        """Return True if both ensembles are loaded."""
        return self._ensembles is not None

    def _resolve_models(
        self, task: str, mlflow_run_id: str,
    ) -> tuple[dict, torch.device, str | None]:
        """Return ``(models, device, temp_dir)`` for this request — never assigned to self."""
        if not mlflow_run_id:
            self._require_loaded()
            return self._ensembles[task], self._device, None
        run_task, models, device, tmp = download_user_model_from_mlflow(mlflow_run_id)
        if run_task != task:
            shutil.rmtree(tmp, ignore_errors=True)
            raise UserModelUnavailableError(
                f"El run de MLflow '{mlflow_run_id}' contiene un ensemble '{run_task}' "
                f"reentrenado, no '{task}'. No se usa el modelo base en su lugar."
            )
        return models, device, tmp

    # ── predict ────────────────────────────────────────────────────────────

    def predict_inline(
        self,
        *,
        features: dict,
        model_key: str | None = None,
        threshold: float | None = None,
        mlflow_run_id: str = "",
    ) -> PredictInlineResponse:
        """Classify one image with the ensemble chosen by ``model_key``."""
        task = _require_task(model_key)
        image_bytes, used = _read_image_bytes(features)
        image = decode_image(image_bytes)

        models, device, user_tmp = self._resolve_models(task, mlflow_run_id)
        with removing_dir(user_tmp):
            result = run_ensemble(models, to_tensor(image, task).to(device), task)
        self._record()
        return PredictInlineResponse(
            model_id=MODEL_ID, task=task, threshold=threshold, features_used=used,
            warnings=input_warnings(image, task), **result,
        )

    def predict_batch(
        self, *, data_path: str, mlflow_run_id: str = "", model_key: str | None = None,
    ) -> PredictBatchResponse:
        """Classify every image of a directory or ZIP (local or s3://).

        Images inside a folder named like a class (healthy/sick; healthy|pcrhealthy, …) carry
        their true class; if all do, the response also has the test-set style metrics of
        predictor.py::save_metrics for each base model and the ensemble.
        """
        task = _require_task(model_key)
        models, device, user_tmp = self._resolve_models(task, mlflow_run_id)
        extract_dir: str | None = None
        with removing_dir(user_tmp):
            try:
                with local_file_path(data_path) as local_path:
                    image_dir = local_path
                    if local_path.lower().endswith(".zip"):
                        extract_dir = tempfile.mkdtemp(prefix="ml6_batch_")
                        safe_extract_zip(local_path, extract_dir)
                        image_dir = _unwrap_single_dir(extract_dir)
                    if not os.path.isdir(image_dir):
                        raise FileNotFoundError(
                            f"data_path no es un directorio ni un .zip: {data_path}")
                    rows, *labels = _classify_images(models, device, task, image_dir)
            finally:
                if extract_dir:
                    shutil.rmtree(extract_dir, ignore_errors=True)

        evaluated = _evaluated_metrics(*labels, task, len(rows))
        self._record()
        return PredictBatchResponse(
            model_id=MODEL_ID, task=task, n_images=len(rows), predictions=rows,
            evaluated_metrics=evaluated, output_path=None,
        )

    # ── train ──────────────────────────────────────────────────────────────

    def train(
        self, *, data_path: str, mlflow_run_id: str, task: str = "",
    ) -> TrainResponse:
        """Retrain the three base models of ``task`` on a raw dataset and save them to MLflow.

        Starts from the served checkpoints: a deep copy in the serving process (its
        self._ensembles is never mutated), the loaded model itself in the training child (see
        load_for_training; same weights, so the same result),
        follows src/training/trainer.py (see training.py), evaluates the test split of the user's
        data per model and for the ensemble, and uploads ``model/<name>.pt`` + metadata.json to
        ``mlflow_run_id``. A failed upload raises ModelPersistenceError (502).
        """
        if task not in TASKS:  # TrainRequest already restricts it; direct callers get a 400
            raise ValueError(f"task debe ser 'thermal' o 'rgb'; recibido: {task!r}")
        self._require_loaded()
        hyper = TRAIN_HYPERPARAMS[task]
        tracker = require_train_tracker(mlflow_run_id)
        tracker.log_params({
            "task": task, "base_models": ",".join(TASK_MODELS[task]), "optimizer": "adam",
            "loss": "cross_entropy", "scheduler": "step_lr", "step_size": TRAIN_STEP_SIZE,
            "gamma": TRAIN_GAMMA, "epochs": TRAIN_EPOCHS, "patience": TRAIN_PATIENCE,
            "min_delta": TRAIN_MIN_DELTA, "seed": TRAIN_SEED, "init": "served_checkpoint", **hyper,
        })

        t0 = time.perf_counter()
        extract_dir = tempfile.mkdtemp(prefix="ml6_train_")
        try:
            with local_file_path(data_path) as local_path:
                if os.path.isfile(local_path) and local_path.lower().endswith(".zip"):
                    safe_extract_zip(local_path, extract_dir)
                    data_root = _unwrap_single_dir(extract_dir)
                elif os.path.isdir(local_path):
                    data_root = local_path
                else:
                    raise FileNotFoundError(
                        f"data_path no existe o no es un directorio/.zip: {data_path}")
                splits = split_dataset(data_root, task)
                trained, model_report, ens = self._train_ensemble(task, splits, hyper, tracker)
        finally:
            shutil.rmtree(extract_dir, ignore_errors=True)

        final_metrics = {
            "accuracy": ens["accuracy"], "precision_weighted": ens["precision_weighted"],
            "recall_weighted": ens["recall_weighted"], "f1_weighted": ens["f1_weighted"],
            "n_train": len(splits["train"]), "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
        }
        _upload_ensemble(trained, task, mlflow_run_id, final_metrics)

        return TrainResponse(
            detail=(f"Reentrenamiento del ensemble '{task}' completado (3 modelos base, test "
                    "del split 70/15/15)"),
            task=task, accuracy=ens["accuracy"], precision_weighted=ens["precision_weighted"],
            recall_weighted=ens["recall_weighted"], f1_weighted=ens["f1_weighted"],
            per_class=ens["per_class"], models=model_report,
            n_train=len(splits["train"]), n_val=len(splits["val"]), n_test=len(splits["test"]),
            training_time_s=round(time.perf_counter() - t0, 2), mlflow_run_id=mlflow_run_id,
            upload_warning=None,
        )

    def _model_to_train(self, task: str, name: str) -> torch.nn.Module:
        """The served model to fine-tune: a deep copy, except in the training child.

        In the child (load_for_training) the loaded model is this throwaway instance's alone,
        so it is trained in place instead of holding a second copy of its weights.
        """
        served = self._ensembles[task][name]
        model = served if self._train_in_place else copy.deepcopy(served)
        return model.to(self._device)

    def _train_ensemble(self, task: str, splits: dict, hyper: dict, tracker) -> tuple:
        """Retrain each base model of ``task`` from a copy of the served one.

        Returns ``(trained models, per-model report, ensemble test metrics)``.
        """
        loaders = make_loaders(splits, task, hyper["batch_size"])
        y_test = [label for _, label in splits["test"]]

        trained, per_model_preds, model_report = {}, {}, {}
        with torch.random.fork_rng(devices=_rng_devices(self._device)):
            torch.manual_seed(TRAIN_SEED)
            for name in TASK_MODELS[task]:
                model = self._model_to_train(task, name)
                model, best_val_acc, epochs = train_model(
                    model, loaders, hyper, self._device, _epoch_logger(tracker, name))
                trained[name] = model
                per_model_preds[name] = predict_loader(model, loaders["test"], self._device)
                model_report[name] = _model_report(
                    classification_metrics(y_test, per_model_preds[name], task),
                    best_val_acc, epochs,
                )
                logger.info("ml6 train(%s): %s done (%d epochs, val_acc=%.4f)",
                            task, name, epochs, best_val_acc)
        ens = classification_metrics(y_test, ensemble_predictions(per_model_preds), task)
        return trained, model_report, ens

    # ── stats ──────────────────────────────────────────────────────────────

    def stats(self, mlflow_run_id: str = "") -> StatsResponse:
        """Return model metadata, the AI team's declared test metrics and runtime counters."""
        base = StatsResponse(
            model_name=MODEL_ID,
            version=VERSION,
            description=(
                "Detección de enfermedades en aves de galpón con dos ensembles de CNN por votación "
                "por mayoría: 'thermal' (imagen térmica del ave → healthy/sick; DenseNet-121, "
                "EfficientNetV2-S, ResNet-50) y 'rgb' (imagen RGB de heces → "
                "healthy/cocci/ncd/salmo; "
                "VGG19-BN, EfficientNet-B7, MobileNetV3-L). Herramienta de apoyo a la decisión "
                "veterinaria, no sustituye al diagnóstico."
            ),
            task_type="image_classification_ensemble",
            framework=FRAMEWORK,
            inputs=[
                InputField(name="model_key", type="str", format=list(TASKS),
                           description="Ensemble: 'thermal' o 'rgb' (obligatorio)"),
                InputField(
                    name="image", type="file",
                    format=sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS),
                    description=("thermal: imagen de la cámara térmica a su resolución nativa "
                                 "240x320; rgb: imagen de heces (se redimensiona a 256x256). "
                                 "base64/path en inline; directorio o .zip en batch"),
                ),
            ],
            outputs=[
                OutputField(name="prediction", type="str",
                            description="Clase del ensemble (voto por mayoría)"),
                OutputField(name="predicted_class_index", type="int",
                            description="Índice de la clase"),
                OutputField(name="confidence", type="float",
                            description="Fracción de modelos que votan la clase (1/3, 2/3, 1)"),
                OutputField(name="model_predictions", type="dict",
                            description="Voto de cada modelo base"),
                OutputField(name="model_probabilities", type="dict",
                            description="Softmax de cada modelo base (informativo)"),
                OutputField(name="warnings", type="list",
                            description="Avisos de entrada fuera de distribución"),
                OutputField(name="annotated_image", type="str",
                            description=("Solo en batch: miniatura JPEG en base64 de la imagen, "
                                         "para la vista de resultados")),
            ],
            metrics={"reported_test": REPORTED_TEST_METRICS},
            runtime_stats=self._runtime_stats(),
        )
        return add_mlflow_run_to_stats(base, mlflow_run_id)
