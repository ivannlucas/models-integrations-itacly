"""Unit tests for ml40 postprocessing.run_inference."""
import numpy as np
import pandas as pd
import pytest

from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.postprocessing import (
    client_rows,
    collapse_by_run,
    run_inference,
)


class _FakeScaler:
    """Stand-in for a fitted sklearn scaler."""

    feature_names_in_ = ["sensor_a", "sensor_b"]

    def transform(self, x):
        """Return x * 0.1 - 5.0 as float64."""
        return np.asarray(x, dtype="float64") * 0.1 - 5.0


class _FakeModel:
    """Records the frame it was scored on so the test can inspect it."""

    feature_names_in_ = ["sensor_a", "sensor_b"]

    def __init__(self):
        self.seen = None

    def predict(self, x):
        """Record the scored frame and predict class 0 for every row."""
        self.seen = x.copy()
        return np.zeros(len(x), dtype=int)

    def predict_proba(self, x):
        """Return a 0.5/0.5 probability for every row."""
        return np.tile([0.5, 0.5], (len(x), 1))


def test_run_inference_scales_int_columns_without_truncation():
    """Scaled (float) values must land in full precision even when the source columns
    are int64 — assigning back in place without an explicit cast risks the scaled floats
    being silently corrupted against the original integer dtype."""
    df = pd.DataFrame({"sensor_a": [13, 23, 33], "sensor_b": [11, 21, 31]}).astype("int64")
    model = _FakeModel()
    scaler = _FakeScaler()

    run_inference(model, scaler, df, system="refrigeracion")

    expected = df.astype("float64") * 0.1 - 5.0
    pd.testing.assert_frame_equal(
        model.seen[["sensor_a", "sensor_b"]], expected, check_dtype=True
    )


def test_client_rows_are_the_memoria_columns():
    """Memoria sec. 7.4: run_id, prediction (fault label), confidence; fault_id only if the
    input was labeled. The integer class and its separate name column are not exported."""
    df = pd.DataFrame({
        "run_id": [7, 7, 8], "prediction": [1, 1, 0], "confidence": [0.8, 0.9, 0.95],
    })
    out = client_rows(collapse_by_run(df, "aireado"))
    assert list(out.columns) == ["run_id", "prediction", "confidence"]
    assert out["prediction"].tolist() == ["ENCOSTRAMIENTO", "NORMAL"]
    assert out["confidence"].tolist() == pytest.approx([0.85, 0.95])

    labeled = df.assign(fault_id=[1, 1, 0], fault=["ENCOSTRAMIENTO"] * 2 + ["NORMAL"])
    out = client_rows(collapse_by_run(labeled, "aireado"))
    assert list(out.columns) == ["run_id", "prediction", "confidence", "fault_id"]
    assert out["fault_id"].tolist() == [1, 0]
