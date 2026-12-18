"""Decision thresholds of the 48 served (machine, machine_id, snr) combinations.

Extracted verbatim from inbox/a41/codigo/reports/table_auc_por_caso.csv, which persists the
audit_fnr threshold (highest threshold with FNR <= 10 %, the 41's success criterion) computed in
the original evaluation of each combination; they are NOT recomputed at inference time:

- BASELINE_THRESHOLDS: rows with experiment "baseline" for fan/slider/valve (score = the
  autoencoder's mean reconstruction MSE). The CSV rounds them to 4 decimals: for fan/id_00/0_dB the
  original code gives 0.28439 (FNR 8.11 %, the CSV's figure) and the rounded 0.2844 one more false
  negative (FNR 8.35 %); see manifest.yaml known_issues.
- VIT_TINY_THRESHOLDS: rows with experiment "vit_tiny_pump" (score = Mahalanobis distance).
"""
from __future__ import annotations

from app.plugins.ml41_meat_curing_machinery_acoustic_anomaly.constants import (
    MODEL_BASELINE,
    MODEL_BY_MACHINE,
)


def base_threshold(machine: str, machine_id: str, snr: str) -> float:
    """The delivered threshold of a served combination (its model follows the machine)."""
    if MODEL_BY_MACHINE[machine] == MODEL_BASELINE:
        return BASELINE_THRESHOLDS[(machine, machine_id, snr)]
    return VIT_TINY_THRESHOLDS[(machine, machine_id, snr)]


def checkpoint_threshold(checkpoint: dict, machine: str, machine_id: str, snr: str) -> float | None:
    """Read model calibration; original delivered checkpoints lack the threshold key.

    An explicit None records training without labeled anomalies. Do not silently
    replace it with a threshold calibrated for different weights/statistics.
    """
    if "threshold" in checkpoint:
        value = checkpoint["threshold"]
        return float(value) if value is not None else None
    return base_threshold(machine, machine_id, snr)


BASELINE_THRESHOLDS: dict[tuple[str, str, str], float] = {
    ("fan", "id_00", "-6_dB"): 0.1952,
    ("fan", "id_00", "0_dB"): 0.2844,
    ("fan", "id_00", "6_dB"): 0.4417,
    ("fan", "id_02", "-6_dB"): 0.2672,
    ("fan", "id_02", "0_dB"): 0.4279,
    ("fan", "id_02", "6_dB"): 0.6746,
    ("fan", "id_04", "-6_dB"): 0.2043,
    ("fan", "id_04", "0_dB"): 0.3946,
    ("fan", "id_04", "6_dB"): 0.6633,
    ("fan", "id_06", "-6_dB"): 0.2508,
    ("fan", "id_06", "0_dB"): 0.4017,
    ("fan", "id_06", "6_dB"): 0.6214,
    ("slider", "id_00", "-6_dB"): 0.2549,
    ("slider", "id_00", "0_dB"): 0.3864,
    ("slider", "id_00", "6_dB"): 0.5812,
    ("slider", "id_02", "-6_dB"): 0.1948,
    ("slider", "id_02", "0_dB"): 0.2833,
    ("slider", "id_02", "6_dB"): 0.3905,
    ("slider", "id_04", "-6_dB"): 0.2135,
    ("slider", "id_04", "0_dB"): 0.2582,
    ("slider", "id_04", "6_dB"): 0.2944,
    ("slider", "id_06", "-6_dB"): 0.1966,
    ("slider", "id_06", "0_dB"): 0.2058,
    ("slider", "id_06", "6_dB"): 0.1979,
    ("valve", "id_00", "-6_dB"): 0.1703,
    ("valve", "id_00", "0_dB"): 0.1845,
    ("valve", "id_00", "6_dB"): 0.2111,
    ("valve", "id_02", "-6_dB"): 0.1688,
    ("valve", "id_02", "0_dB"): 0.1999,
    ("valve", "id_02", "6_dB"): 0.2288,
    ("valve", "id_04", "-6_dB"): 0.1733,
    ("valve", "id_04", "0_dB"): 0.2044,
    ("valve", "id_04", "6_dB"): 0.2006,
    ("valve", "id_06", "-6_dB"): 0.1713,
    ("valve", "id_06", "0_dB"): 0.2024,
    ("valve", "id_06", "6_dB"): 0.1928,
}

VIT_TINY_THRESHOLDS: dict[tuple[str, str, str], float] = {
    ("pump", "id_00", "-6_dB"): 9.6755,
    ("pump", "id_00", "0_dB"): 9.9809,
    ("pump", "id_00", "6_dB"): 13.001,
    ("pump", "id_02", "-6_dB"): 8.2043,
    ("pump", "id_02", "0_dB"): 9.0275,
    ("pump", "id_02", "6_dB"): 10.9228,
    ("pump", "id_04", "-6_dB"): 12.6533,
    ("pump", "id_04", "0_dB"): 14.6664,
    ("pump", "id_04", "6_dB"): 14.8859,
    ("pump", "id_06", "-6_dB"): 7.5552,
    ("pump", "id_06", "0_dB"): 11.7429,
    ("pump", "id_06", "6_dB"): 12.9401,
}
