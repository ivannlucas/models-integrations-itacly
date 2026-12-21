"""Golden cases of ml36-dairy-dnl-co2-emissions-optimizer (22 cases of inbox/a36/manifest.yaml).

Inputs: outputs/a36/datos_prueba/predict_inline_<id>.json (built from the manifest). Protocol of
outputs/a36/verification_report.md:
- 18 ``predict`` cases (MLP digital twin): ``T_out_pred`` / ``CO2_emissions_pred`` against
  ``expected_model_pred`` (the delivered model's own prediction) within 1e-3, and against the
  real values ``expected`` within 2 x MAE of the memoria (2 x 0.019092 C / 2 x 0.307587 kg).
  predict_004/007/011/015/016/017 exceed 2 x MAE against the real value with exactly the
  original model's error: documented model error (R2 CO2 0.895), kept visible as xfail.
- 4 ``optimize`` cases (``model_key="optimize"``, ``decision_mode="hybrid"``, original seed
  43 + val_row_index, with the current setpoints): static policy (``policy_*``), current
  operation (``current_*``) and the DEAP adaptive GA (``recommended_*``) within 1e-3.
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a36/manifest.yaml"
DATA = "outputs/a36/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
MODEL_TOL = 1e-3
REAL_TOL = {"T_out": 2 * 0.019092, "CO2_emissions": 2 * 0.307587}  # 2 x MAE (manifest)
KNOWN_MODEL_ERROR = {"predict_004", "predict_007", "predict_011", "predict_015", "predict_016",
                     "predict_017"}
OPT_PREFIX = {"expected_static_policy": "policy_", "expected_current": "current_",
              "expected_adaptive_reference": "recommended_"}

golden = golden_fixture("ml36-dairy-dnl-co2-emissions-optimizer", use_case="a36",
                        sources=[MANIFEST, f"{DATA}/predict_inline_*.json",
                                 "outputs/a36/verification_report.md"])


def _predict_checks(case, body):
    got = {"T_out": body["T_out_pred"], "CO2_emissions": body["CO2_emissions_pred"]}
    checks = {f"model.{k}": close(v, got[k], atol=MODEL_TOL)
              for k, v in case["expected_model_pred"].items()}
    checks |= {f"real.{k}": close(v, got[k], atol=REAL_TOL[k]) for k, v in case["expected"].items()}
    expected = {"model": case["expected_model_pred"], "real": case["expected"]}
    return expected, got, checks, {"model": MODEL_TOL, "real": REAL_TOL}


def _optimize_checks(case, body):
    expected, got, checks = {}, {}, {}
    for block, prefix in OPT_PREFIX.items():
        for key, value in case[block].items():
            if key == "note":
                continue
            field = prefix + key
            expected[field], got[field] = value, body[field]
            checks[field] = close(value, body[field], atol=MODEL_TOL)
    return expected, got, checks, MODEL_TOL


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    adapter = _predict_checks if case["mode"] == "predict" else _optimize_checks
    expected, obtained, checks, tol = adapter(case, body)
    ok = all(c[0] for c in checks.values())
    model_ok = all(c[0] for k, c in checks.items() if not k.startswith("real."))
    known = case["id"] in KNOWN_MODEL_ERROR
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, tolerance=tol,
                  diff={k: c[1] for k, c in checks.items()},
                  note="known model error vs real value (verification_report)" if known else "")
    if known and model_ok and not ok:
        pytest.xfail("documented model error vs the real value, same as the original model "
                     "(verification_report a36)")
    assert ok, {k: c for k, c in checks.items() if not c[0]}
