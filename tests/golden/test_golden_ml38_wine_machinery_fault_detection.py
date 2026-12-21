"""Golden cases of ml38-wine-machinery-fault-detection (21 cases of inbox/a38/manifest.yaml).

Inputs: outputs/a38/datos_prueba/predict_inline_<id>_<family>.json (the 24 features of each
manifest case, inline mode, as outputs/a38/evidence/verify_ml38.py did over HTTP); expected:
outputs/a38/datos_prueba/expected_golden.csv. Tolerance of outputs/a38/verification_report.md
("Correctitud"): exact ``family``, ``severity`` and ``severity_label``; ``severity_confidence``
|diff| <= 0.05 (null for healthy, where it must stay null).
"""
import csv
import json

import pytest

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a38/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_golden.csv").open(encoding="utf-8")))

golden = golden_fixture("ml38-wine-machinery-fault-detection", use_case="a38",
                        sources=["inbox/a38/manifest.yaml", f"{DATA}/expected_golden.csv",
                                 "outputs/a38/verification_report.md"])


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_golden(golden, row):
    path = repo_path(f"{DATA}/predict_inline_{row['id']}_{row['esperado_family']}.json")
    status, body = golden.predict(json.loads(path.read_text(encoding="utf-8")))
    assert status == 200, body
    if not golden.notes:
        import keras  # pylint: disable=import-outside-toplevel  # loaded lazily by the plugin
        golden.notes.append(f"keras backend used: {keras.backend.backend()}")
    conf, tol = row["esperado_severity_confidence"], float(row["tolerancia_severity_confidence"])
    expected = {"family": row["esperado_family"],
                "severity": int(row["esperado_severity"]) if row["esperado_severity"] else None,
                "severity_label": row["esperado_severity_label"],
                "severity_confidence": float(conf) if conf else None}
    obtained = {k: body[k] for k in expected}
    if expected["severity_confidence"] is None:
        conf_ok, diff = obtained["severity_confidence"] is None, None
    else:
        conf_ok, diff = close(expected["severity_confidence"], obtained["severity_confidence"],
                              atol=tol)
    ok = conf_ok and all(obtained[k] == expected[k]
                         for k in ("family", "severity", "severity_label"))
    golden.record(row["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"family/severity/label": "exact", "severity_confidence": tol})
    assert ok, (obtained, expected)
