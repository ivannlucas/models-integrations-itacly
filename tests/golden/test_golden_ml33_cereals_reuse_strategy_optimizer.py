"""Golden cases of ml33-cereals-reuse-strategy-optimizer (3 cases of inbox/a33/manifest.yaml).

Deterministic MILP (HiGHS, no seeds). Protocol of outputs/a33/verification_report.md (Parte B):
- 2 blocks of 15 lots, inline (outputs/a33/datos_prueba/predict_inline_<id>.json, default
  capacities): exact ``ai_assigned_strategy`` per lot, ``ai_assignment_source`` and
  ``ai_is_fallback`` of every lot (exact_match).
- batch over the whole delivered test split (outputs/a33/datos_prueba/
  predict_batch_test_completo.csv, 10 000 lots, ~2 min on CPU): ``n_rows``,
  ``distribution.percentages``, ``total_estimated_emissions_kg`` and ``capacity_fallback_count``
  against the manifest within its ``tolerance_pct`` (0.5 %, relative).
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a33/manifest.yaml"
DATA = "outputs/a33/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml33-cereals-reuse-strategy-optimizer", use_case="a33",
                        sources=[MANIFEST, f"{DATA}/predict_inline_*.json",
                                 f"{DATA}/predict_batch_test_completo.csv",
                                 "outputs/a33/verification_report.md"])


def _block(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    assert payload["lots"] == case["input"]["lots"]  # same block as the manifest
    status, body = golden.predict(payload)
    assert status == 200, body
    exp = case["expected"]
    obtained = {
        "ai_assigned_strategy": [r["ai_assigned_strategy"] for r in body["results"]],
        "ai_assignment_source": sorted({r["ai_assignment_source"] for r in body["results"]}),
        "ai_is_fallback": any(r["ai_is_fallback"] for r in body["results"]),
    }
    checks = {k: (obtained[k] == exp[k], None) for k in exp}
    return obtained, checks, "exact_match"


def _batch(golden, case):
    status, body = golden.predict({"mode": "batch",
                                   "data_path": str(repo_path(f"{DATA}/predict_batch_test_completo.csv"))})
    assert status == 200, body
    exp, rtol = case["expected"], case["tolerance_pct"] / 100
    pct = body["distribution"]["percentages"]
    obtained = {
        "n_rows": body["n_rows"],
        "distribution_pct": {k: pct.get(k.replace("_", " ").capitalize())
                             for k in exp["distribution_pct"]},
        "total_estimated_emissions_kg": body["total_estimated_emissions_kg"],
        "capacity_fallback_count": body["capacity_fallback_count"],
    }
    checks = {k: close(exp[k], obtained[k], rtol=rtol) for k in exp if k != "distribution_pct"}
    for k, v in exp["distribution_pct"].items():
        checks[f"distribution_pct.{k}"] = close(v, obtained["distribution_pct"][k], rtol=rtol)
    return obtained, checks, f"rtol {case['tolerance_pct']}%"


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    obtained, checks, tol = (_block if "lots" in case["input"] else _batch)(golden, case)
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=case["expected"], obtained=obtained, ok=ok, tolerance=tol,
                  diff={k: c[1] for k, c in checks.items() if c[1] is not None})
    assert ok, {k: c for k, c in checks.items() if not c[0]}
