"""Golden cases of ml15-wine-ipi-price-forecast (13 cases of inbox/a15/manifest.yaml).

Protocol of outputs/a15/verification_report.md ("Correctitud"): inline predict with the 16
features of the case as top-level fields plus ``date`` = the case ``origin_date``. Compared:
``y_pred`` (the report's column) and ``y_anchor`` (= ``ipi_national_current``) within the manifest
``tolerance_pct`` (1 %); the report measured a difference of 0.0. The manifest ``y_true`` is the
observed IPI at t+6, not a model output: with the 16 features given explicitly the plugin, like
the original ``predictor.py``, only fills ``y_true`` when it derives features from the bundled
history, so it is recorded but not compared.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a15/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml15-wine-ipi-price-forecast", use_case="a15",
                        sources=[MANIFEST, "outputs/a15/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = {"mode": "inline", "date": case["origin_date"], **case["input"]}
    status, body = golden.predict(payload)
    assert status == 200, body
    expected = {k: case["expected"][k] for k in ("y_pred", "y_anchor")}
    obtained = {k: body.get(k) for k in expected}
    checks = {k: close(expected[k], obtained[k], rtol=case["tolerance_pct"] / 100)
              for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=case["expected"], obtained={**obtained,
                  "y_true": body.get("y_true")}, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"tolerance_pct": case["tolerance_pct"]})
    assert ok, (obtained, expected)
