"""Golden cases of ml7-cereals-grain-pest-detection (23 cases of inbox/a07/manifest.yaml).

Inputs: outputs/a07/datos_prueba/predict_inline_<id>.json (the test-split image as base64);
expected: the manifest ``expected`` (= expected_golden.csv, output of the served checkpoint).
Protocol of outputs/a07/verification_report.md (ciclo 2, POST /predict inline) with the manifest
``golden_cases.tolerance``: exact ``prediction``, |confidence diff| <= 0.001, exact
``total_detections``. caso_004/020/023 are real detector errors against the ground truth, already
inside the expected values (not failures).
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a07/manifest.yaml"
DATA = "outputs/a07/datos_prueba"
GOLDEN = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
CASES, TOL = GOLDEN["cases"], GOLDEN["tolerance"]

golden = golden_fixture("ml7-cereals-grain-pest-detection", use_case="a07",
                        sources=[MANIFEST, f"{DATA}/expected_golden.csv",
                                 "outputs/a07/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    keys = ("prediction", "confidence", "total_detections", "species_counts")
    expected = {k: case["expected"][k] for k in keys}
    obtained = {k: body[k] for k in keys}
    conf_ok, diff = close(expected["confidence"], obtained["confidence"], atol=TOL["confidence"])
    ok = (conf_ok and obtained["prediction"] == expected["prediction"]
          and obtained["total_detections"] == expected["total_detections"])
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance=TOL, note=f"ground truth {case['ground_truth_species']}")
    assert ok, (obtained, expected)
