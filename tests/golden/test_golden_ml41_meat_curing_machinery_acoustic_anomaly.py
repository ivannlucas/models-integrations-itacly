"""Golden cases of ml41-meat-curing-machinery-acoustic-anomaly (22 cases of inbox/a41/manifest.yaml).

Inputs: outputs/a41/datos_prueba/predict_batch_golden.zip (manifest.csv + the 22 real MIMII WAV of
0_dB_fan/id_00, mono float32); expected: outputs/a41/datos_prueba/expected_golden.csv. Protocol of
outputs/a41/verification_report.md ("Revisión 2026-12-17", golden nuevo): one ``mode: batch``
/predict, each row matched by ``filename``; exact ``model_type`` (baseline_autoencoder) and
``predicted_label``, ``anomaly_score`` within 0.5 % relative (manifest ``anomaly_score_pct``).
The FP of caso_012/014-017/020-022 are expected labels (FPR 0.73 of this combination), not
failures. Not run here: ``golden_cases_vit_tiny_historico`` (ViT-Tiny on fan, no longer served
by /predict) and the a42 golden (XAI maps, checked in the explicabilidad service).
"""
import csv

import pytest

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a41/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_golden.csv").open(encoding="utf-8")))
SCORE_RTOL = 0.005

golden = golden_fixture("ml41-meat-curing-machinery-acoustic-anomaly", use_case="a41",
                        sources=["inbox/a41/manifest.yaml", f"{DATA}/expected_golden.csv",
                                 "outputs/a41/verification_report.md"])


@pytest.fixture(name="batch", scope="module")
def fixture_batch(golden):
    """One batch /predict over the golden ZIP: ``(status, body, {filename: row})``."""
    zip_path = repo_path(f"{DATA}/predict_batch_golden.zip")
    status, body = golden.predict({"mode": "batch", "data_path": str(zip_path)})
    rows = {r["filename"]: r for r in body["predictions"]} if status == 200 else {}
    return status, body, rows


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_golden(golden, batch, row):
    status, body, rows = batch
    assert status == 200, body
    out = rows[row["filename"]]
    expected = {"model_type": row["esperado_model_type"],
                "anomaly_score": float(row["esperado_anomaly_score"]),
                "predicted_label": int(row["esperado_predicted_label"])}
    obtained = {k: out.get(k) for k in expected}
    score_ok, diff = close(expected["anomaly_score"], obtained["anomaly_score"], rtol=SCORE_RTOL)
    ok = (score_ok and obtained["predicted_label"] == expected["predicted_label"]
          and obtained["model_type"] == expected["model_type"])
    golden.record(row["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"model_type": "exact", "predicted_label": "exact",
                             "anomaly_score_rtol": SCORE_RTOL},
                  note=row.get("nota") or "")
    assert ok, (obtained, expected)
