"""Golden cases of ml3-wine-disease-pest-forecast (20 cases of inbox/a03/manifest.yaml).

Inputs: outputs/a03/datos_prueba/predict_batch_golden.parquet (last 168 h of the 20 golden
series, float32 as in the original dataset; inline mode answers 422 by product decision), posted
once in batch mode. Expected: outputs/a03/datos_prueba/expected_golden.csv (the manifest
``expected``). Protocol and tolerance of outputs/a03/verification_report.md ("Correctitud"):
exact ``diagnostico_ia`` and ``float_rtol 0.01`` on ``confianza_clasificacion`` and
``grado_severidad``, matched by ``id_serie``. outputs/a03/datos_prueba/README.md documents that
with NumPy 2 (NEP 50) 8 of 20 cases leave the tolerance (``lluvia[t] > 0.1`` on float32): that
is a version issue the report does not cover, so it is left failing, not xfailed.
"""
import csv

import pytest

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a03/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_golden.csv").open(encoding="utf-8")))
RTOL = 0.01

golden = golden_fixture("ml3-wine-disease-pest-forecast", use_case="a03",
                        sources=["inbox/a03/manifest.yaml", f"{DATA}/expected_golden.csv",
                                 f"{DATA}/predict_batch_golden.parquet",
                                 "outputs/a03/verification_report.md"])


@pytest.fixture(scope="module")
def batch(golden):
    """One batch call with the 20 golden series: ``{id_serie: prediction}``."""
    status, body = golden.predict({
        "mode": "batch", "data_path": str(repo_path(f"{DATA}/predict_batch_golden.parquet"))})
    assert status == 200, body
    import keras  # pylint: disable=import-outside-toplevel  # already loaded by the plugin
    golden.notes.append(f"keras backend used: {keras.backend.backend()}")
    return {str(p["id_serie"]): p for p in body["predictions"]}


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_golden(golden, batch, row):
    pred = batch[str(row["id_serie"])]
    expected = {"diagnostico_ia": row["esperado_diagnostico_ia"],
                "confianza_clasificacion": float(row["esperado_confianza_clasificacion"]),
                "grado_severidad": float(row["esperado_grado_severidad"])}
    obtained = {k: pred[k] for k in expected}
    checks = {k: close(expected[k], obtained[k], rtol=RTOL)
              for k in ("confianza_clasificacion", "grado_severidad")}
    ok = obtained["diagnostico_ia"] == expected["diagnostico_ia"] and all(
        c[0] for c in checks.values())
    golden.record(row["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance={"diagnostico_ia": "exact", "float_rtol": RTOL},
                  diff={k: c[1] for k, c in checks.items()})
    assert ok, (obtained, expected)
