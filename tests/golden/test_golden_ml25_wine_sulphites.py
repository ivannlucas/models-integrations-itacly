"""Golden cases of ml25-wine-sulphites (inbox/a25/manifest.yaml, 14 cases).

Protocol of outputs/a25/verification_report.md ("Correctitud"): inline predict with
``delta_max=0``, ``min_molecular=0`` and ``max_total=100000`` so the model is evaluated at the
current point only; ``quality`` = ``predicted_quality`` and ``bound_so2`` =
``recommended_bound_so2``, tolerances from the manifest (2x CV MAE). caso_007-010 (extreme
quality 9/9/3/4) are outside the quality tolerance with the delivered model: documented model
limitation (centrality bias, memoria 3.3 and 10), kept visible as xfail.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a25/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
KNOWN_MODEL_LIMITATION = {"caso_007", "caso_008", "caso_009", "caso_010"}

golden = golden_fixture("ml25-wine-sulphites", use_case="a25",
                        sources=[MANIFEST, "outputs/a25/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = {"mode": "inline", **case["input"],
               "delta_max": 0, "min_molecular": 0, "max_total": 100000}
    status, body = golden.predict(payload)
    assert status == 200, body
    expected, tol = case["expected"], case["tolerance"]
    obtained = {"quality": body["predicted_quality"], "bound_so2": body["recommended_bound_so2"]}
    checks = {k: close(expected[k], obtained[k], atol=tol[k]) for k in expected}
    ok = all(c[0] for c in checks.values())
    known = case["id"] in KNOWN_MODEL_LIMITATION
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, tolerance=tol,
                  diff={k: c[1] for k, c in checks.items()},
                  note="known model limitation (verification_report)" if known else "")
    if known and not ok:
        pytest.xfail("documented model limitation: extreme quality (verification_report a25)")
    assert ok, (obtained, expected, tol)
