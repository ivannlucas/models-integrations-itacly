"""Golden cases of ml4-lactic-cnn-thermal-early-disease-detection (21 cases of inbox/a04/manifest.yaml).

18 TIDS test-split cases. Inputs: outputs/a04/datos_prueba/predict_inline_<id>.json (the TIDS crop
as base64); expected: ``real_served_output`` of the manifest (= expected_golden.csv). Protocol of
outputs/a04/verification_report.md (Parte B, ciclo 2) and outputs/a04/datos_prueba/README.md:
inline predict, exact ``prediction`` and |confidence diff| <= 5e-5 (expected rounded to 4 decimals).
The real clinical label is recorded in the note: the model misses 5/18 (moderate F1 0.60 of the
memoria, documented in the report), which is not a regression. Expected values regenerated on
2026-12-21, when the served checkpoint became rigorous_final/ (the memoria's; inbox/a04/manifest.yaml,
first known_issue).

The 3 external-validation cases (memoria): caso_prueba_1 has no expected value and its image is
not downloadable, so it never runs. caso_prueba_2/3 images only exist at their public THERMOMAST
GitHub URL (not in the delivery): with ``GOLDEN_A04_EXTERNAL=<dir>`` holding sample_14.jpg and
sample_171.jpg they run with the protocol of verification_report a04 (exact class); otherwise they
skip. The memoria's confidence (the team's environment, whose versions are unknown) is recorded,
not asserted: the served rigorous_final/ checkpoint gives it within 3e-4.
"""
import base64
import json
import os
from pathlib import Path

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a04/manifest.yaml"
DATA = "outputs/a04/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
CONF_TOL = 5e-5
EXTERNAL = os.environ.get("GOLDEN_A04_EXTERNAL", "")

golden = golden_fixture("ml4-lactic-cnn-thermal-early-disease-detection", use_case="a04",
                        sources=[MANIFEST, f"{DATA}/expected_golden.csv",
                                 "outputs/a04/verification_report.md"])


def _external(golden, case):
    """caso_prueba_2/3: public THERMOMAST image, exact class (confidence recorded only)."""
    image = Path(EXTERNAL) / case["input"]["image_source"].rsplit("/", 1)[1]
    if not EXTERNAL or not image.exists():
        pytest.skip(f"external validation case: download {case['input']['image_source']} "
                    "and pass its folder in GOLDEN_A04_EXTERNAL")
    payload = {"mode": "inline", "image_base64": base64.b64encode(image.read_bytes()).decode()}
    status, body = golden.predict(payload)
    assert status == 200, body
    obtained = {"prediction": body["prediction"], "confidence": body["confidence"]}
    ok = obtained["prediction"] == case["expected"]["prediction"]
    memoria = case["original_model_output"]["confidence"]
    golden.record(case["id"], expected=case["expected"], obtained=obtained, ok=ok,
                  diff=abs(obtained["confidence"] - memoria), tolerance={"prediction": "exact"},
                  note=f"memoria confidence {memoria}")
    assert ok, (obtained, case["expected"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    if "real_served_output" not in case and case["expected"] is not None:
        _external(golden, case)
        return
    if "real_served_output" not in case:
        pytest.skip(f"external validation case: image only at {case['input']['image_source']} "
                    "(embedded via JS, not downloadable) and no expected value, not executable in "
                    "verification_report a04 either")
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    expected = case["real_served_output"]
    obtained = {"prediction": body["prediction"], "confidence": body["confidence"]}
    conf_ok, diff = close(expected["confidence"], obtained["confidence"], atol=CONF_TOL)
    ok = conf_ok and obtained["prediction"] == expected["prediction"]
    hit = obtained["prediction"] == case["expected"]["label"]
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"prediction": "exact", "confidence": CONF_TOL},
                  note=f"real label {case['expected']['label']} ({'hit' if hit else 'model miss'})")
    assert ok, (obtained, expected)
