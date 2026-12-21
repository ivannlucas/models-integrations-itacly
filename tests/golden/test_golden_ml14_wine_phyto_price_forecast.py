"""Golden cases of ml14-wine-phyto-price-forecast (5 cases of inbox/a14/manifest.yaml).

Protocol of outputs/a14/verification_report.md ("Correctitud"): inline predict. caso_001/003/004
send the 24-row ``history`` of the manifest; caso_002 the last 30 rows and caso_005 the last 23
rows of ``inbox/a14/codigo/data/processed/final_dataset_for_modeling.csv`` (date + the 6 base
columns, as the manifest describes them). Every expected field is compared: numbers within the
manifest ``tolerance_pct`` (1 %), dates exact. caso_005 must be rejected with HTTP 422 (the
report: Pydantic ``min_length``, so the manifest message of the original CLI is not checked).
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a14/manifest.yaml"
DATASET = "inbox/a14/codigo/data/processed/final_dataset_for_modeling.csv"
BASE_COLUMNS = ["PROTECCION_FITO", "CARBURANTES", "COPPER_EUR_TON", "GAS_EUR_MMBTU",
                "COIL_EUR_BARRIL", "DEXUSEU"]
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml14-wine-phyto-price-forecast", use_case="a14",
                        sources=[MANIFEST, DATASET, "outputs/a14/verification_report.md"])


def _history(case: dict) -> list[dict]:
    inp = case["input"]
    if "history" in inp:
        return inp["history"]
    require_paths(DATASET)
    data = pd.read_csv(repo_path(DATASET))
    data = data[data["FECHA"] <= inp["history_end_date"]].tail(inp["history_rows"])
    return data.rename(columns={"FECHA": "date"})[["date", *BASE_COLUMNS]].to_dict("records")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    status, body = golden.predict({"mode": "inline", "rows": _history(case)})
    expected = case["expected"]
    if expected.get("error"):
        ok = status == 422
        golden.record(case["id"], expected={"status": 422}, obtained={"status": status,
                      "body": body}, ok=ok, tolerance="HTTP 422")
        assert ok, (status, body)
        return
    assert status == 200, body
    obtained = {k: body[k] for k in expected}
    checks = {k: close(expected[k], obtained[k], rtol=case["tolerance_pct"] / 100)
              for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"tolerance_pct": case["tolerance_pct"]})
    assert ok, (obtained, expected)
