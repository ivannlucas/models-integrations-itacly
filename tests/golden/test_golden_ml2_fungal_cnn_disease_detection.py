"""Golden cases of ml2-fungal-cnn-disease-detection (18 cases of inbox/a02/manifest.yaml).

Inputs: outputs/a02/datos_prueba/predict_inline_<id>.json (the manifest images as base64);
expected: outputs/a02/datos_prueba/expected_golden.csv. Tolerance of
outputs/a02/verification_report.md: exact ``prediction`` and |confidence diff| < 1e-4.
"""
import csv
import json

import pytest

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a02/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_golden.csv").open(encoding="utf-8")))

golden = golden_fixture("ml2-fungal-cnn-disease-detection", use_case="a02",
                        sources=["inbox/a02/manifest.yaml", f"{DATA}/expected_golden.csv",
                                 "outputs/a02/verification_report.md"])


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_golden(golden, row):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{row['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    expected = {"prediction": row["esperado_prediction"],
                "confidence": float(row["esperado_confidence"])}
    obtained = {"prediction": body["prediction"], "confidence": body["confidence"]}
    conf_ok, diff = close(expected["confidence"], obtained["confidence"], atol=1e-4)
    ok = conf_ok and obtained["prediction"] == expected["prediction"]
    golden.record(row["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"prediction": "exact", "confidence": 1e-4})
    assert ok, (obtained, expected)
