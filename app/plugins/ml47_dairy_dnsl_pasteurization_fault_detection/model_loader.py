"""Arquitectura 1D-CNN del DNSL (ml47), pérdida física y carga de artefactos y fondo SHAP."""
import logging
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from app.domain.services.torch_device import safe_torch_device
from app.infrastructure.artifact_store import ArtifactStore
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.constants import (
    ARTIFACT_FOLDER_NAME,
    FEATURE_COLUMNS_FILENAME,
    MODEL_FILENAME,
    N_CLASSES,
    SCALER_FILENAME,
    SHAP_BACKGROUND_FILENAME,
    TRAIN_HYPERPARAMS,
    TS1_MEAN_FILENAME,
)

logger = logging.getLogger(__name__)


def safe_device() -> torch.device:
    """GPU only if a real convolution runs on it, else CPU (shared ``safe_torch_device``).

    torch.cuda.is_available() alone is not enough: a visible but incompatible GPU passes it
    and then fails on the first real operation.
    """
    return safe_torch_device()


sys.modules.setdefault("src", types.ModuleType("src"))
sys.modules.setdefault("src.training", types.ModuleType("src.training"))
sys.modules["src.training.model"] = types.ModuleType("src.training.model")

_store = ArtifactStore(ARTIFACT_FOLDER_NAME)


class CNN_Pasteurizer(nn.Module):  # pylint: disable=invalid-name  # delivered name, unpickled
    """1D-CNN del equipo de IA: backbone convolucional y 4 cabezas (una por componente)."""

    def __init__(self, n_sensors: int, n_classes: int = 3, dropout_prob: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_sensors, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.1),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.1),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout_final = nn.Dropout(dropout_prob)
        self.head_fouling = nn.Linear(256, n_classes)
        self.head_valvula = nn.Linear(256, n_classes)
        self.head_bomba = nn.Linear(256, n_classes)
        self.head_acumulador = nn.Linear(256, n_classes)

    def forward(self, x):
        """Devuelve los logits de las 4 cabezas (fouling, válvula, bomba, acumulador)."""
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.dropout_final(x)
        return (
            self.head_fouling(x), self.head_valvula(x), self.head_bomba(x), self.head_acumulador(x)
        )


sys.modules["src.training.model"].CNN_Pasteurizer = CNN_Pasteurizer


class PhysicsGuidedLoss(nn.Module):  # pylint: disable=too-many-instance-attributes
    """CrossEntropy de las 4 cabezas + penalización física (bomba y enfriador) ponderada."""

    def __init__(self, feature_cols: list[str], scaler, lambda_phys: float = 1.0):
        super().__init__()
        self.feature_cols = feature_cols
        self.lambda_phys = lambda_phys
        self.register_buffer("means", torch.tensor(scaler.mean_, dtype=torch.float32))
        self.register_buffer("scales", torch.tensor(scaler.scale_, dtype=torch.float32))
        try:
            self.idx_ps1 = feature_cols.index("PS1_rmean")
            self.idx_eps1 = feature_cols.index("EPS1_rmean")
            self.idx_fs1 = feature_cols.index("FS1_rmean")
            self.idx_ts1 = feature_cols.index("TS1_rmean")
            self.idx_ts2 = feature_cols.index("TS2_rmean")
        except ValueError:
            self.idx_ps1 = feature_cols.index("PS1")
            self.idx_eps1 = feature_cols.index("EPS1")
            self.idx_fs1 = feature_cols.index("FS1")
            self.idx_ts1 = feature_cols.index("TS1")
            self.idx_ts2 = feature_cols.index("TS2")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, preds, targets, inputs_tensor):  # pylint: disable=too-many-locals
        """Devuelve (pérdida total, supervisada, física bomba, física enfriador)."""
        inputs_mean = inputs_tensor.mean(dim=2)
        x_real = inputs_mean * self.scales + self.means
        p_in_bar = x_real[:, self.idx_ps1]
        q_lmin = x_real[:, self.idx_fs1]
        power_w = x_real[:, self.idx_eps1]
        t_in = x_real[:, self.idx_ts1]
        t_out = x_real[:, self.idx_ts2]
        p_hyd_est = p_in_bar * q_lmin * 1.6666
        efficiency = p_hyd_est / (torch.abs(power_w) + 1.0)
        prob_sano_bomba = torch.softmax(preds[2], dim=1)[:, 0]
        violation_pump = torch.relu(0.75 - efficiency) ** 2
        loss_physics_pump = torch.mean(violation_pump * prob_sano_bomba) * 100.0
        m_dot = q_lmin * 0.017
        delta_t = t_out - t_in
        heat_transfer_kw = m_dot * 3.9 * delta_t
        q_expected = m_dot * 3.9 * 2.0
        thermal_efficiency = heat_transfer_kw / (q_expected + 0.1)
        prob_sano_cooler = torch.softmax(preds[0], dim=1)[:, 0]
        violation_cooler = torch.relu(0.80 - thermal_efficiency) ** 2
        loss_physics_cooler = torch.mean(violation_cooler * prob_sano_cooler) * 100.0
        supervised_loss = (
            self.ce_loss(preds[0], targets[:, 0])
            + self.ce_loss(preds[1], targets[:, 1])
            + self.ce_loss(preds[2], targets[:, 2])
            + self.ce_loss(preds[3], targets[:, 3])
        )
        total_loss = supervised_loss + self.lambda_phys * (loss_physics_pump + loss_physics_cooler)
        return (
            total_loss, supervised_loss.item(), loss_physics_pump.item(),
            loss_physics_cooler.item(),
        )


def load_artifacts_from_dir(artifact_dir: Path):
    """Carga (modelo, scaler, columnas de features, media TS1 de train) desde *artifact_dir*."""
    scaler = joblib.load(artifact_dir / SCALER_FILENAME)
    feature_cols = joblib.load(artifact_dir / FEATURE_COLUMNS_FILENAME)
    ts1_mean_train = joblib.load(artifact_dir / TS1_MEAN_FILENAME)
    n_sensors = len(feature_cols)
    state_dict = torch.load(artifact_dir / MODEL_FILENAME, map_location="cpu", weights_only=True)
    # config.yaml training.dropout_rate, as predictor.load_artifacts and fine_tuner.run_fine_tuning
    # build it. Inert in eval mode, but fine_tune trains dropout_final from this copy.
    model = CNN_Pasteurizer(n_sensors=n_sensors, n_classes=N_CLASSES,
                            dropout_prob=TRAIN_HYPERPARAMS["dropout_rate"])
    model.load_state_dict(state_dict)
    model.eval()
    logger.info("Ml47 artifacts loaded from %s — n_sensors=%d", artifact_dir, n_sensors)
    return model, scaler, feature_cols, ts1_mean_train


def load_shap_background(artifact_dir: Path) -> np.ndarray | None:
    """Fondo de referencia SHAP empaquetado (50, n_features, 600), ya escalado.

    None si no existe.
    """
    path = artifact_dir / SHAP_BACKGROUND_FILENAME
    if not path.exists():
        logger.warning(
            "SHAP background not found at %s; SHAP will fall back to the request cycles", path
        )
        return None
    return np.load(path)


def load_artifacts():
    """Carga los artefactos base desde la carpeta local del store."""
    return load_artifacts_from_dir(_store.local_dir)
