"""Carga de modelos para el plugin Ml10DairyDiseaseVectorDetection."""
from __future__ import annotations

import json
import logging
import os

import torch
from torch import nn
from torchvision import models

from app.domain.services.feature_ood import OOD_REFERENCE_FILENAME, OodReference, load_reference
from app.domain.services.torch_device import safe_torch_device
from app.domain.services.ultralytics_settings import configure_ultralytics
from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml10_dairy_disease_vector_detection.constants import (
    ARTIFACT_FOLDER_NAME,
    CLASSIFIER_FILENAME,
    CLASS_NAMES_FILENAME,
    DETECTOR_FILENAME
)

logger = logging.getLogger(__name__)

SPECIES = ["fly", "mos", "tick"]

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)


def safe_device() -> torch.device:
    """Return CUDA only if it can actually execute network operations; otherwise CPU.

    ``torch.cuda.is_available()`` returns True for GPUs whose compute capability is
    unsupported by the installed PyTorch build (e.g. sm_61), but real ops then fail.
    This probes a tiny conv and falls back to CPU when CUDA is not functional.
    """
    return safe_torch_device()


def _build_mobilenetv3_classifier(num_classes: int) -> nn.Module:
    """MobileNetV3-Large con cabeza de clasificación reemplazada."""
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def load_detector_and_classifier(device: torch.device):
    """
    Carga el detector YOLO y el clasificador MobileNetV3 desde artifacts/.
    Devuelve (detector, classifier, class_names).

    Cada fichero se descarga de forma perezosa vía _store.path(filename) más abajo, que
    solo recurre a S3 si el fichero no existe ya localmente (y solo si STORAGE_BUCKET
    está seteado) -- a diferencia de la llamada incondicional a
    _store.download_all_if_needed() que había aquí antes, que lanzaba EnvironmentError
    inmediatamente si STORAGE_BUCKET no estaba seteado, incluso con los artefactos ya
    vendorizados localmente (mismo bug encontrado y corregido para ml23; ver
    inbox/a23/manifest.yaml known_issues).
    """
    detector_path = _store.path(DETECTOR_FILENAME)
    classifier_path = _store.path(CLASSIFIER_FILENAME)
    class_names_path = _store.path(CLASS_NAMES_FILENAME)

    for p in (detector_path, classifier_path, class_names_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Artefacto no encontrado: {p}. "
                "Copia los ficheros en artifacts/ antes de arrancar el servicio."
            )

    # Load class names
    with open(class_names_path, "r", encoding="utf-8") as fh:
        class_names: list[str] = json.load(fh)

    # Load YOLO detector (lazy import to avoid heavy ultralytics import at module level)
    from ultralytics import YOLO  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
    configure_ultralytics()
    detector = YOLO(str(detector_path))

    # Load MobileNetV3 classifier
    classifier = _build_mobilenetv3_classifier(len(class_names))
    # A plain state_dict of tensors: weights_only loads it without running arbitrary pickle code.
    state_dict = torch.load(str(classifier_path), map_location=device, weights_only=True)
    classifier.load_state_dict(state_dict)
    classifier.eval()
    classifier.to(device)

    logger.info(
        "Ml10DairyDiseaseVectorDetection cargado — detector: %s, clasificador: %s, clases: %s",
        detector_path.name, classifier_path.name, class_names,
    )
    return detector, classifier, class_names


def base_artifact_file(filename: str) -> str | None:
    """Local path of an optional file of the base artifact folder, or None if absent."""
    path = _store.optional_path(filename)
    return None if path is None else str(path)


def load_base_reference() -> OodReference | None:
    """«desconocido» reference of the served classifier (ood.py); None disables the gate."""
    path = base_artifact_file(OOD_REFERENCE_FILENAME)
    if path is None:
        logger.warning("ml10: sin %s — sin detección de «desconocido»", OOD_REFERENCE_FILENAME)
        return None
    return load_reference(os.path.dirname(path), "ml10")
