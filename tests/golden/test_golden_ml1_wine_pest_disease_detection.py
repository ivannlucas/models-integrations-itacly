"""Golden cases of ml1-wine-pest-disease-detection (20 cases of inbox/a01/manifest.yaml).

Inputs: outputs/a01/datos_prueba/predict_inline_<id>_<clase>.json (the manifest 224 image as base64
+ its 9 sensors). Protocol of outputs/a01/verification_report.md ("Correctitud — golden dataset"):
inline predict, ``Prediccion`` must equal the real class (``esperado_clase``, exact) and ``Riesgo``
must be within 2xMAE = 0.378 of the real risk (``esperado_riesgo``). Documented model errors,
kept visible as xfail: caso_13 and caso_17 (OIDIO misclassified by the ensemble with the team's
weights) and caso_11 (risk 0.793 vs 0.227: the decoupled risk head has no real predictive power,
manifest ``known_issues``).
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a01/manifest.yaml"
DATA = "outputs/a01/datos_prueba"
GOLDEN = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
CASES = GOLDEN["cases"]
RISK_TOL = 0.378  # manifest tolerance_riesgo: 2 x MAE (0.189)
KNOWN_MODEL_ERROR = {"caso_11": "risk", "caso_13": "class", "caso_17": "class"}

golden = golden_fixture("ml1-wine-pest-disease-detection", use_case="a01",
                        sources=[MANIFEST, f"{DATA}/expected_golden.csv",
                                 "outputs/a01/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    (path,) = repo_path(DATA).glob(f"predict_inline_{case['id']}_*.json")
    status, body = golden.predict(json.loads(path.read_text(encoding="utf-8")))
    assert status == 200, body
    expected = {"clase": case["esperado_clase"], "riesgo": case["esperado_riesgo"]}
    obtained = {"clase": body["Prediccion"], "riesgo": body["Riesgo"],
                "confianza_pct": body["Confianza"], "metodo": body["Metodo"]}
    risk_ok, diff = close(expected["riesgo"], obtained["riesgo"], atol=RISK_TOL)
    ok = risk_ok and obtained["clase"] == expected["clase"]
    known = KNOWN_MODEL_ERROR.get(case["id"])
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"clase": "exact", "riesgo": RISK_TOL},
                  note=f"documented model error ({known}, verification_report)" if known else "")
    if known and not ok:
        pytest.xfail(f"documented model error ({known}): verification_report a01")
    assert ok, (obtained, expected)
