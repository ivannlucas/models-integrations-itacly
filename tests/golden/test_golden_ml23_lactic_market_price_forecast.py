"""Golden cases of ml23-lactic-market-price-forecast (inbox/a23/manifest.yaml, 8 cases).

Protocol of outputs/a23/verification_report.md (checklist, "Correctitud contra golden dataset"):
the cases are reproduced with ``predict_batch`` over the delivered dataset
(outputs/a23/datos_prueba/dataset_forecast_ready.csv, copy of
inbox/a23/codigo/data/processed/), so the GRU sees the real 6-month windows; each case is the
window of ``fecha`` 2025-09-01 for its ``producto`` x ``canal``, ``y_pred`` within the manifest
``atol`` (0.001 €/litre) and ``current_price`` as in the manifest input. Inline is not used: it
tiles one row 6 times and is approximate by design (report finding 5). One batch call serves
all cases.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a23/manifest.yaml"
DATASET = "outputs/a23/datos_prueba/dataset_forecast_ready.csv"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
_BATCH: dict = {}

golden = golden_fixture("ml23-lactic-market-price-forecast", use_case="a23",
                        sources=[MANIFEST, DATASET, "outputs/a23/verification_report.md"])


def _batch(golden) -> list[dict]:
    if "rows" not in _BATCH:
        status, body = golden.predict({"mode": "batch", "data_path": str(repo_path(DATASET))})
        assert status == 200, body
        _BATCH["rows"] = body["predictions"]
    return _BATCH["rows"]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    inp = case["input"]
    rows = [r for r in _batch(golden) if r["producto"] == inp["producto"]
            and r["canal"] == inp["canal"] and r["fecha"].startswith(inp["fecha"])]
    assert len(rows) == 1, f"window {inp} not in the batch output ({len(rows)} matches)"
    row, atol = rows[0], case["tolerance"]["atol"]
    expected = {"y_pred": case["expected"]["y_pred"], "current_price": inp["current_price"]}
    obtained = {"y_pred": row["y_pred"], "current_price": row["current_price"]}
    ok_pred, diff = close(expected["y_pred"], obtained["y_pred"], atol=atol)
    ok_price, _ = close(expected["current_price"], obtained["current_price"], atol=1e-9)
    ok = ok_pred and ok_price
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"y_pred": atol, "current_price": "exact"})
    assert ok, (obtained, expected)
