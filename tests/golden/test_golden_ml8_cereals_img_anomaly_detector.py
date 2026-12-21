"""Golden cases of ml8-cereals-img-anomaly-detector (19 cases of inbox/a08/manifest.yaml).

Inputs: the manifest ``image_path`` (inbox/a08/codigo/data/processed/<cereal>/test/..., never
committed), sent inline as base64. outputs/a08/datos_prueba/ has no golden inputs: its images are
from the train split without audited expected values (see its README), so they are not used here.
Today inbox/a08/codigo/ is empty and every case skips.

Protocol of outputs/a08/verification_report.md ("Correctitud", Parte B): exact ``categoria`` and
``cereal`` and |confidence diff| < 1e-3 on ``confianza_categoria`` / ``confianza_cereal``.
caso_002/007/008 miss the real category: model errors already inside the expected values.
"""
import base64

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a08/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
CONF_TOL = 1e-3

golden = golden_fixture("ml8-cereals-img-anomaly-detector", use_case="a08",
                        sources=[MANIFEST, "outputs/a08/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    image = case["input"]["image_path"]
    require_paths(image)
    payload = {"mode": "inline",
               "image_base64": base64.b64encode(repo_path(image).read_bytes()).decode()}
    status, body = golden.predict(payload)
    assert status == 200, body
    keys = ("categoria", "cereal", "confianza_categoria", "confianza_cereal")
    expected = {k: case["expected"][k] for k in keys}
    obtained = {k: body[k] for k in keys}
    checks = {k: close(expected[k], obtained[k], atol=CONF_TOL) for k in keys[2:]}
    ok = (all(c[0] for c in checks.values())
          and obtained["categoria"] == expected["categoria"]
          and obtained["cereal"] == expected["cereal"])
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"categoria": "exact", "cereal": "exact", "confianza": CONF_TOL},
                  note=f"ground truth {case['ground_truth_categoria']}/{case['ground_truth_cereal']}")
    assert ok, (obtained, expected)
