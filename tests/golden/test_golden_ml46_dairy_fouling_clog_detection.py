"""Golden cases of ml46-dairy-fouling-clog-detection (14 cases of inbox/a46/manifest.yaml).

Protocol of outputs/a46/verification_report.md ("ACTUALIZACIÓN 2026-09-04" + "Correctitud"):
``mode: batch`` /predict over data/splits/test_rows.csv of the delivered code, each case matched by
``(asset_id, window_end_timestamp)`` with the output ``timestamp``; exact ``pred_stage`` /
``pred_stage_name``, every other field within the manifest ``float_rtol`` 1e-4, plus 1e-6 absolute
(the expected values are rounded to 6 decimals; the report measured |diff| <= 1e-6). Inline is
not used: a single 120-row window misses the asset history that ``estimate_prefix_baseline`` needs
(report, caso_011). The CSV is reduced to the full history of the golden assets, the part the
windows depend on; GOLDEN_FULL=1 sends the whole test split as the report did.
test_rows.csv lives in inbox/a46/codigo (never committed): the cases skip when it is missing.
"""
import os

import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a46/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
TEST_ROWS = sorted(repo_path("inbox/a46/codigo").glob("**/data/splits/test_rows.csv"))
EXACT = {"pred_stage", "pred_stage_name"}
RTOL, ATOL = 1e-4, 1e-6

golden = golden_fixture("ml46-dairy-fouling-clog-detection", use_case="a46",
                        sources=[MANIFEST, "outputs/a46/verification_report.md"])


@pytest.fixture(name="batch", scope="module")
def fixture_batch(golden, tmp_path_factory):
    """One batch /predict: ``(status, body, {(asset_id, timestamp): row})``."""
    if not TEST_ROWS:
        reason = ("golden inputs not on disk: inbox/a46/codigo/**/data/splits/test_rows.csv "
                  "(delivered code not copied to this machine)")
        golden.notes.append(reason)
        pytest.skip(reason)
    path = TEST_ROWS[0]
    if not os.environ.get("GOLDEN_FULL"):
        raw = pd.read_csv(path)
        assets = {c["input"]["asset_id"] for c in CASES}
        path = tmp_path_factory.mktemp("ml46") / "golden_assets.csv"
        raw[raw["asset_id"].isin(assets)].to_csv(path, index=False)
    status, body = golden.predict({"mode": "batch", "data_path": str(path)})
    rows = {}
    if status == 200:
        rows = {(r["asset_id"], pd.Timestamp(r["timestamp"]).tz_convert("UTC")): r
                for r in body["predictions"]}
    return status, body, rows


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, batch, case):
    status, body, rows = batch
    assert status == 200, body
    key = (case["input"]["asset_id"], pd.Timestamp(case["input"]["window_end_timestamp"]))
    out = rows[(key[0], key[1].tz_convert("UTC"))]
    expected = case["expected"]
    obtained = {k: out.get(k) for k in expected}
    checks = {k: (obtained[k] == v, None) if k in EXACT
              else close(v, obtained[k], atol=ATOL, rtol=RTOL)
              for k, v in expected.items()}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"exact": sorted(EXACT), "float_rtol": RTOL, "atol": ATOL})
    assert ok, (obtained, expected)
