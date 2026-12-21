"""Golden cases of ml26-wine-sulfite-gru-pso-forecast (inbox/a26/manifest.yaml, 18 cases).

Protocol of outputs/a26/verification_report.md ("Golden dataset (Parte B)"), two levels per case
with the tolerances of ``manifest.tolerance_policy``, both against ``expected``
``future_free_sulfite_72h`` / ``underprotection_risk_72h`` (original pipeline output):

- operational (``raw_pipeline``): inline lot + readings in "modo bodega" with ``stage_progress``,
  payload outputs/a26/datos_prueba/predict_inline_<id>.json; atol 3.0165 mg/L / 0.0857.
- processed window (``model_window``): inline ``feature_window`` = row ``sample_index`` of
  inbox/a26/codigo/data/splits/test_seq_X.npy; atol 0.01 mg/L / 0.001. That file is not
  committed: without it only the operational level runs (noted in the report).

``y_true_*`` / ``risk_band_real`` / ``orig_raw_no_stage_progress_*`` are informative, not compared.
"""
import json

import numpy as np
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a26/manifest.yaml"
DATA = "outputs/a26/datos_prueba"
WINDOWS = "inbox/a26/codigo/data/splits/test_seq_X.npy"
_MANIFEST = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))
CASES = _MANIFEST["golden_cases"]
POLICY = _MANIFEST["tolerance_policy"]
TARGETS = ("future_free_sulfite_72h", "underprotection_risk_72h")
_WINDOWS: dict = {}

golden = golden_fixture("ml26-wine-sulfite-gru-pso-forecast", use_case="a26",
                        sources=[MANIFEST, f"{DATA}/expected_predictions.csv", WINDOWS,
                                 "outputs/a26/verification_report.md"])


def _window(golden, index: int) -> list | None:
    if "x" not in _WINDOWS:
        path = repo_path(WINDOWS)
        _WINDOWS["x"] = np.load(path) if path.exists() else None
        if _WINDOWS["x"] is None:
            golden.notes.append(f"{WINDOWS} not on disk: model_window level not run")
    return None if _WINDOWS["x"] is None else _WINDOWS["x"][index].tolist()


def _check(golden, payload: dict, expected: dict, policy: dict) -> tuple[bool, dict, dict]:
    status, body = golden.predict(payload)
    assert status == 200, body
    obtained = {t: body[t] for t in TARGETS}
    checks = {t: close(expected[t], obtained[t], atol=policy[f"{t}_atol"]) for t in TARGETS}
    return all(c[0] for c in checks.values()), obtained, {t: c[1] for t, c in checks.items()}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    expected = {t: case["expected"][t] for t in TARGETS}
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    assert payload["lot"]["lot_id"] == case["input"]["lot_id"]
    assert len(payload["readings"]) == case["input"]["n_readings"]
    ok, obtained, diff = _check(golden, payload, expected, POLICY["raw_pipeline"])
    obtained, diff = {"raw_pipeline": obtained}, {"raw_pipeline": diff}
    window = _window(golden, case["input"]["sample_index"])
    if window is not None:
        w_ok, obtained["model_window"], diff["model_window"] = _check(
            golden, {"mode": "inline", "feature_window": window}, expected,
            POLICY["model_window"])
        ok = ok and w_ok
    tolerance = {k: {t: POLICY[k][f"{t}_atol"] for t in TARGETS} for k in obtained}
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance=tolerance)
    assert ok, (obtained, expected)
