"""Golden cases of ml16-meat-raw-material-price-alert (12 cases of inbox/a16/manifest.yaml).

Protocol of outputs/a16/verification_report.md ("Correctitud"): one batch predict over
``inbox/a16/codigo/data/processed/dataset_clasificacion_base.csv``; each case (input month) is the
output row whose ``fecha`` is the target month = input month + horizon 4 (manifest known_issues).
Compared for ``target_animales`` and ``target_insumos``: ``pred`` exact and ``proba`` within the
manifest ``probability_atol`` (0.0005). The ``real`` label is not compared (model output only).
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a16/manifest.yaml"
DATASET = "inbox/a16/codigo/data/processed/dataset_clasificacion_base.csv"
HORIZON_MONTHS = 4
TARGETS = ("target_animales", "target_insumos")
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
_BATCH: dict = {}

golden = golden_fixture("ml16-meat-raw-material-price-alert", use_case="a16",
                        sources=[MANIFEST, DATASET, "outputs/a16/verification_report.md"])


def _batch_by_target_month(golden) -> dict:
    if not _BATCH:
        status, body = golden.predict({"mode": "batch", "data_path": str(repo_path(DATASET))})
        assert status == 200, body
        _BATCH.update({str(r["fecha"])[:10]: r for r in body["predictions"]})
    return _BATCH


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    require_paths(DATASET)
    target_month = (pd.Timestamp(case["input"]["fecha"]) + pd.DateOffset(months=HORIZON_MONTHS))
    row = _batch_by_target_month(golden).get(target_month.strftime("%Y-%m-%d"))
    assert row is not None, f"no batch row for target month {target_month:%Y-%m-%d}"
    atol = case["tolerance"]["probability_atol"]
    expected, obtained, checks = {}, {}, {}
    for t in TARGETS:
        expected[t] = {"pred": case["expected"][t]["pred"], "proba": case["expected"][t]["proba"]}
        obtained[t] = {"pred": row[f"{t}_pred"], "proba": row[f"{t}_proba"]}
        checks[f"{t}_pred"] = close(expected[t]["pred"], obtained[t]["pred"])
        checks[f"{t}_proba"] = close(expected[t]["proba"], obtained[t]["proba"], atol=atol)
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"pred": "exact", "proba_atol": atol})
    assert ok, (obtained, expected)
