"""Golden cases of ml35-dairy-ann-cleaning-cost (inbox/a35/manifest.yaml + GA re-verification).

Protocol of outputs/a35/verification_report.md:
- "Correctitud": the 15 manifest cases, inline predict, ``consumo_agua_l`` within
  ``tolerance_pct`` (2 %, relative) of the delivered model's prediction.
- "Re-verificación del modo optimize — 2026-11-05": the pygad GA (random_seed=42) through
  ``mode="optimize"`` on the AI team's own scenarios, inbox/a35/codigo/data/predictions/
  optimization_results_single_mode.csv (1) and optimization_results_massive_mode.csv (20),
  all 8 output fields. The report found only response rounding (max rel. error 1.8e-6); the
  tolerance is rel 1e-4, as tests/unit/test_ml35_optimize.py. Skipped without inbox/a35/codigo.
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a35/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
PRED = "inbox/a35/codigo/data/predictions"
GA_FILES = {"single": f"{PRED}/optimization_results_single_mode.csv",
            "massive": f"{PRED}/optimization_results_massive_mode.csv"}
GA_INPUTS = ["temp_entrada_leche", "temp_ambiente", "horas_desde_limpieza",
             "presion_diferencial_bar"]
GA_RTOL = 1e-4


def _ga_scenarios():
    if not all(repo_path(p).exists() for p in GA_FILES.values()):
        return [pytest.param(None, id="optimize_scenarios")]  # skips with the missing paths
    return [pytest.param(row, id=f"optimize_{kind}_{i:03d}")
            for kind, path in GA_FILES.items()
            for i, row in enumerate(pd.read_csv(repo_path(path)).to_dict("records"), 1)]


golden = golden_fixture("ml35-dairy-ann-cleaning-cost", use_case="a35",
                        sources=[MANIFEST, *GA_FILES.values(),
                                 "outputs/a35/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    status, body = golden.predict({"mode": "inline", **case["input"]})
    assert status == 200, body
    expected = case["expected"]["consumo_agua_l"]
    ok, diff = close(expected, body["consumo_agua_l"], rtol=case["tolerance_pct"] / 100)
    golden.record(case["id"], expected=expected, obtained=body["consumo_agua_l"], ok=ok,
                  diff=diff, tolerance=f"rtol {case['tolerance_pct']}%")
    assert ok, (body["consumo_agua_l"], expected)


@pytest.mark.parametrize("row", _ga_scenarios())
def test_golden_optimize(golden, row, request):
    require_paths(*GA_FILES.values())
    status, body = golden.predict({"mode": "optimize", **{k: row[k] for k in GA_INPUTS}})
    assert status == 200, body
    expected = {k: v for k, v in row.items() if k not in GA_INPUTS}
    obtained = {k: body[k] for k in expected}
    checks = {k: close(expected[k], obtained[k], rtol=GA_RTOL) for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(request.node.callspec.id, expected=expected, obtained=obtained, ok=ok,
                  tolerance=f"rtol {GA_RTOL}", diff={k: c[1] for k, c in checks.items()})
    assert ok, {k: (expected[k], obtained[k]) for k, c in checks.items() if not c[0]}
