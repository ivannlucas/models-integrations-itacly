"""Golden cases of ml30-meat-traceability-detection (19 cases of inbox/a30/manifest.yaml).

Protocol of outputs/a30/verification_report.md ("Correctitud" + "Re-verificación — sensores
vacíos"): inline is disabled in the router (``PredictRequest = PredictBatchRequest``), so the 19
manifest inputs go in one CSV through ``/predict`` ``mode: batch`` (an empty sensor stays an empty
cell, as in tests/unit/test_ml30_golden.py; obs_OBS0000776 has an empty ``sensor_ph``). Each
output row is matched by ``row_id``: exact ``pred_traceability_incident`` and ``pred_score``
within ``probability_atol`` 0.005. Expected = the AI team's own predictor on data/splits/test.csv.
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a30/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
SCORE_ATOL = 0.005

golden = golden_fixture("ml30-meat-traceability-detection", use_case="a30",
                        sources=[MANIFEST, "outputs/a30/verification_report.md"])


@pytest.fixture(name="batch", scope="module")
def fixture_batch(golden, tmp_path_factory):
    """One batch /predict over the 19 golden rows: ``(status, {row_id: row})``."""
    path = tmp_path_factory.mktemp("ml30") / "golden.csv"
    pd.DataFrame([case["input"] for case in CASES]).to_csv(path, index=False)
    status, body = golden.predict({"mode": "batch", "data_path": str(path)})
    rows = {r["row_id"]: r for r in body["predictions"]} if status == 200 else {}
    return status, body, rows


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, batch, case):
    status, body, rows = batch
    assert status == 200, body
    row = rows[case["input"]["row_id"]]
    expected = case["expected"]
    obtained = {k: row[k] for k in expected}
    score_ok, diff = close(expected["pred_score"], obtained["pred_score"], atol=SCORE_ATOL)
    ok = score_ok and obtained["pred_traceability_incident"] == expected["pred_traceability_incident"]
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"pred_traceability_incident": "exact", "pred_score": SCORE_ATOL})
    assert ok, (obtained, expected)
