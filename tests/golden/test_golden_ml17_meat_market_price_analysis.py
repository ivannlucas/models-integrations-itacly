"""Golden cases of ml17-meat-market-price-analysis (18 cases of inbox/a17/manifest.yaml).

Inputs: outputs/a17/datos_prueba/predict_inline_<id>.json (the manifest inputs); expected: the
manifest ``y_pred``, which is the REAL price observed in t+1, not a model output. Protocol of
outputs/a17/verification_report.md (Parte B): inline ``y_pred`` within 2x reported MAE = 8.921.
caso_006 (diff 9.55) and caso_018 (26.60, the -17.7 % Nov-Dec 2025 shock) are genuine model
errors documented in the report (the API matches the delivered .pkl bit for bit): kept as xfail.
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a17/manifest.yaml"
DATA = "outputs/a17/datos_prueba"
TOLERANCE = 8.921  # 2 x MAE 4.4605 (metrics_reported, memoria Tabla 8)
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
DOCUMENTED_MODEL_ERRORS = {"caso_006", "caso_018"}

golden = golden_fixture("ml17-meat-market-price-analysis", use_case="a17",
                        sources=[MANIFEST, DATA, "outputs/a17/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    expected = case["expected"]["y_pred"]
    ok, diff = close(expected, body["y_pred"], atol=TOLERANCE)
    known = case["id"] in DOCUMENTED_MODEL_ERRORS
    golden.record(case["id"], expected={"y_pred": expected}, obtained={"y_pred": body["y_pred"]},
                  ok=ok, diff=diff, tolerance=TOLERANCE,
                  note="documented model error (verification_report)" if known else "")
    if known and not ok:
        pytest.xfail("documented model error out of 2xMAE (verification_report a17, Parte B)")
    assert ok, (body["y_pred"], expected)
