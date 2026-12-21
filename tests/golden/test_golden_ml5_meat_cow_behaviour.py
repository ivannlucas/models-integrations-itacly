"""Golden cases of ml5-meat-cow-behaviour (25 real clips of inbox/a05/manifest.yaml).

Inputs: outputs/a05/datos_prueba/predict_inline_<id>.json (32 ROI frames 224x224 of one cow, cut
from the real CSIRO test split, detail in inbox/a05/golden_cases_real.json); expected:
outputs/a05/datos_prueba/expected_golden.csv. Protocol of outputs/a05/verification_report.md
("Resultado contra el servidor real"): inline predict with ``threshold`` 0.5 (README of
datos_prueba), exact ``prediction`` (categorical, no numeric tolerance). caso_017
(resting-standing predicted as hidden, 0.88) is a documented model error, kept visible as xfail.
Batch (detector + tracker on a video) has no golden: it is checked against annotations by
outputs/a05/datos_prueba/comprobar_batch_video.py, not here.
"""
import csv
import json

import pytest

from tests.golden.harness import golden_fixture, repo_path

DATA = "outputs/a05/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_golden.csv").open(encoding="utf-8")))
KNOWN_MODEL_ERROR = {"caso_017_resting-standing_track1"}

golden = golden_fixture("ml5-meat-cow-behaviour", use_case="a05",
                        sources=["inbox/a05/manifest.yaml", f"{DATA}/expected_golden.csv",
                                 "outputs/a05/verification_report.md"])


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_golden(golden, row):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{row['id']}.json").read_text())
    status, body = golden.predict({**payload, "threshold": 0.5})
    assert status == 200, body
    expected = row["esperado_prediction"]
    obtained = {"prediction": body["prediction"], "confidence": body["confidence"]}
    ok = obtained["prediction"] == expected
    known = row["id"] in KNOWN_MODEL_ERROR
    golden.record(row["id"], expected={"prediction": expected}, obtained=obtained, ok=ok,
                  tolerance={"prediction": "exact"},
                  note="documented model error (verification_report a05)" if known else "")
    if known and not ok:
        pytest.xfail("documented model error: resting-standing -> hidden (verification_report a05)")
    assert ok, (obtained, expected)
