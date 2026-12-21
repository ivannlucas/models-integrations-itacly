"""Golden cases of ml10-dairy-disease-vector-detection (25 cases of inbox/a10/manifest.yaml).

18 test-split crops, 6 full raw images and data/test.jpg. Inputs:
outputs/a10/datos_prueba/predict_inline_<id>.json (image as base64 with the manifest
``det_conf_thresh`` 0.2 / ``cls_conf_thresh`` 0.5); expected: the manifest ``expected`` (output of
the served checkpoints). Protocol of outputs/a10/verification_report.md (Parte B) and
outputs/a10/datos_prueba/README.md: exact ``prediction``, ``vectors_count``, ``species_summary``
and species of each detection; ``tolerance_abs`` 0.01 on ``confidence``, ``det_conf`` and
``cls_conf``; boxes within ±2 px.
"""
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a10/manifest.yaml"
DATA = "outputs/a10/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
BBOX_TOL_PX = 2

golden = golden_fixture("ml10-dairy-disease-vector-detection", use_case="a10",
                        sources=[MANIFEST, f"{DATA}/expected_golden.csv",
                                 "outputs/a10/verification_report.md"])


def _detection_ok(exp: dict, got: dict, tol: float) -> bool:
    return (got["species"] == exp["species"]
            and all(close(exp[k], got[k], atol=tol)[0] for k in ("det_conf", "cls_conf"))
            and all(close(exp["bbox"][k], got["bbox"][k], atol=BBOX_TOL_PX)[0] for k in exp["bbox"]))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    status, body = golden.predict(payload)
    assert status == 200, body
    expected, tol = case["expected"], case["tolerance_abs"]
    obtained = {"prediction": body["prediction"], "confidence": body["confidence"],
                "vectors_count": body["vectors_count"], "species_summary": body["species_summary"],
                "detections": [{k: d.get(k) for k in ("species", "det_conf", "cls_conf", "bbox")}
                               for d in body["detections"]]}
    conf_ok, diff = close(expected["confidence"], obtained["confidence"], atol=tol)
    ok = (conf_ok and all(obtained[k] == expected[k]
                          for k in ("prediction", "vectors_count", "species_summary"))
          and len(obtained["detections"]) == len(expected["detections"])
          and all(_detection_ok(e, g, tol)
                  for e, g in zip(expected["detections"], obtained["detections"])))
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"conf": tol, "bbox_px": BBOX_TOL_PX, "rest": "exact"})
    assert ok, (obtained, expected)
