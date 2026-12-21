"""Golden cases of ml28-meat-neuroevolutionary-raw-materials-prediction (5 cases, inbox/a28).

Inputs: outputs/a28/datos_prueba/predict_inline_<id>.json (rows of the AI team's demo CSV
``data/demo/customer_upload_example.csv``); expected: the ``golden_cases`` of
inbox/a28/manifest.yaml. Protocol of outputs/a28/verification_report.md ("Correctitud"): inline
predict, one row per case, ``exact_match`` on every expected field (deterministic rules engine,
no numeric margin). case_005 checks the gating: raw recommendation 1.638 t but order 0.
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a28/manifest.yaml"
DATA = "outputs/a28/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml28-meat-neuroevolutionary-raw-materials-prediction", use_case="a28",
                        sources=[MANIFEST, f"{DATA}/predict_inline_*.json",
                                 "outputs/a28/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    assert {k: payload[k] for k in case["input"]} == case["input"]  # same row as the manifest
    status, body = golden.predict(payload)
    assert status == 200, body
    expected = case["expected"]
    obtained = {k: body[k] for k in expected}
    checks = {k: close(expected[k], obtained[k]) for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance=case["tolerance"], diff={k: c[1] for k, c in checks.items()})
    assert ok, (obtained, expected)
