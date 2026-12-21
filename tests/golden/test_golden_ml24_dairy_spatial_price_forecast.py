"""Golden cases of ml24-dairy-spatial-price-forecast (inbox/a24/manifest.yaml, 20 cases).

Protocol of outputs/a24/verification_report.md ("Correctitud"): the manifest ``input`` is posted
as is (inline, ``ccaa`` + ``horizons`` + ``as_of_period`` over the bundled series; same as
outputs/a24/datos_prueba/predict_inline_<id>.json). Numeric cases: the single ``y_pred`` against
the real price ``y_true`` with relative tolerance ``tolerance_rel`` (2 x test MAE / mean y:
3.742 / 3.962 / 4.098 %). The original predictor's output (``reference_original_predictor``) is
recorded alongside as parity information, not as criterion. Rejections: HTTP 422 whose body
contains ``error_contains``. Five cases (h1 CAT, h1 RIO, h6 MUR, h6 NAV, h6 CTB) are outside the
tolerance in the report with the plugin matching the original predictor to 5e-7 and the team's
own stage model failing the same way: documented model limitation, kept visible as xfail.
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a24/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
KNOWN_MODEL_LIMITATION = {"h1_2020-07_CAT", "h1_2020-09_RIO", "h6_2020-03_MUR",
                          "h6_2020-07_NAV", "h6_2020-09_CTB"}

golden = golden_fixture("ml24-dairy-spatial-price-forecast", use_case="a24",
                        sources=[MANIFEST, "outputs/a24/datos_prueba/expected_golden.csv",
                                 "outputs/a24/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    status, body = golden.predict(case["input"])
    expected = case["expected"]
    if "http_status" in expected:
        text = json.dumps(body, ensure_ascii=False)
        ok = status == expected["http_status"] and expected["error_contains"] in text
        golden.record(case["id"], expected=expected, ok=ok,
                      obtained={"http_status": status, "body": text[:500]})
        assert ok, (status, body)
        return
    assert status == 200, body
    (row,) = body["predictions"]
    tol = case["tolerance_rel"]
    ok, diff = close(expected["y_true"], row["y_pred"], rtol=tol)
    reference = case["reference_original_predictor"]["y_pred"]
    known = case["id"] in KNOWN_MODEL_LIMITATION
    golden.record(case["id"], expected=expected, ok=ok, tolerance={"rel": tol}, diff=diff,
                  obtained={"y_pred": row["y_pred"], "rel_error": diff / expected["y_true"],
                            "y_pred_original_predictor": reference,
                            "diff_vs_original_predictor": abs(row["y_pred"] - reference)},
                  note="known model limitation (verification_report)" if known else "")
    if known and not ok:
        pytest.xfail("documented model limitation: tail error, the team's stage model fails "
                     "the same case (verification_report a24)")
    assert ok, (row["y_pred"], expected, tol)
