"""Golden cases of ml34-dairy-pasteurization-energy-ga (20 cases of inbox/a34/manifest.yaml).

Protocol of outputs/a34/verification_report.md ("Correctitud"), inline predict:
- 15 ``predict`` cases (MLP surrogate, default ``model_key``): ``E_consumo_pred`` and
  ``T_out_pred``; ``real`` is the simulator value, context only.
- 5 ``optimize`` cases (``model_key="optimize"``, GA with the case's registered ``seed`` =
  1 + test-row index): ``IA_*`` setpoints, consumption, T_out, specific consumption and
  ``IA_factible`` (exact).
Tolerances per case from the manifest: ``{pct: x}`` relative %, ``{abs: x}`` absolute.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a34/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml34-dairy-pasteurization-energy-ga", use_case="a34",
                        sources=[MANIFEST, "outputs/a34/verification_report.md"])


def _close(expected, obtained, tol):
    tol = tol or {}
    return close(expected, obtained, atol=tol.get("abs", 0.0), rtol=tol.get("pct", 0.0) / 100)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = {"mode": "inline", **case["input"]}
    if case["mode"] == "optimize":
        payload |= {"model_key": "optimize", "seed": case["seed"]}
    status, body = golden.predict(payload)
    assert status == 200, body
    expected, tol = case["expected"], case["tolerance"]
    obtained = {k: body[k] for k in expected}
    checks = {k: _close(expected[k], obtained[k], tol.get(k)) for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, tolerance=tol,
                  diff={k: c[1] for k, c in checks.items()})
    assert ok, (obtained, expected, tol)
