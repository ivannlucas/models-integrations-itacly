"""Golden cases of ml47-dairy-dnsl-pasteurization-fault-detection: a47 (15) + a48 XAI (20 + 1).

Protocol of outputs/a47/verification_report.md (Parte B and "Actualización 2026-12-15") and
outputs/a47/verification_report_xai_cu48.md ("Correctitud" and the 2026-12-15 update):

- a47 (inbox/a47/manifest.yaml): outputs/a47/datos_prueba/predict_inline_cycle_NNN.json (plant
  domain, no digital twin) inline; the 4 component classes exact (expected_predictions.csv) and
  the 4 confidences equal at 4 decimals to outputs/a47/golden_results.json.
- a48 (inbox/a48/manifest.yaml ``golden_cases``): outputs/a47/datos_prueba/xai_cu48/
  predict_inline_cycle_NNNN.json (raw UCI data, ``apply_digital_twin: true``) inline; the 4
  classes exact (xai_cu48/expected_predictions.csv) and an ``xai_result`` in every row.
- a48 ``golden_cases_xai`` ``xai_local_cycle_123`` (with SHAP): the per-component fields of the
  manifest against ``xai_result.Detalle_componentes`` (strings exact, numbers atol 1e-4).
  ``xai_global_50_test_cycles`` is skipped: the merged /predict returns per-cycle rows only and
  no longer the global CCP / SHAP tables it was verified with (ml48, 2026-10-07).
"""
import csv
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a47/datos_prueba"
XAI = f"{DATA}/xai_cu48"
A47_ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_predictions.csv").open(encoding="utf-8")))
A48_ROWS = list(csv.DictReader(repo_path(f"{XAI}/expected_predictions.csv").open(encoding="utf-8")))
CONF = {r["id"]: r["conf"] for r in json.loads(
    repo_path("outputs/a47/golden_results.json").read_text(encoding="utf-8"))}
A48_MANIFEST = yaml.safe_load(repo_path("inbox/a48/manifest.yaml").read_text(encoding="utf-8"))
XAI_LOCAL = A48_MANIFEST["golden_cases_xai"][0]
HEADS = ("Enfriador_Fouling", "Valvula_Switch", "Bomba_Leakage", "Acumulador_Gas")
CONF_FIELDS = ("Confianza_Fouling", "Confianza_Valvula", "Confianza_Bomba", "Confianza_Acumulador")
A48_COLUMNS = ("Fouling", "Valvula", "Bomba", "Acumulador")

golden = golden_fixture("ml47-dairy-dnsl-pasteurization-fault-detection", use_case="a47",
                        sources=["inbox/a47/manifest.yaml", "inbox/a48/manifest.yaml",
                                 f"{DATA}/expected_predictions.csv", f"{XAI}/expected_predictions.csv",
                                 "outputs/a47/golden_results.json",
                                 "outputs/a47/verification_report.md",
                                 "outputs/a47/verification_report_xai_cu48.md"])


def _post(golden, path: str) -> dict:
    status, body = golden.predict(json.loads(repo_path(path).read_text(encoding="utf-8")))
    assert status == 200, body
    return body


@pytest.mark.parametrize("row", A47_ROWS, ids=[r["case_id"] for r in A47_ROWS])
def test_golden_a47(golden, row):
    body = _post(golden, f"{DATA}/predict_inline_{row['case_id']}.json")
    expected = {"classes": [int(row[f"esperado_{h}"]) for h in HEADS],
                "confidences": CONF[row["case_id"]]}
    raw = [body[c] for c in CONF_FIELDS]
    obtained = {"classes": [body[h] for h in HEADS], "confidences": [round(v, 4) for v in raw]}
    ok = obtained == expected
    golden.record(f"a47/{row['case_id']}", expected=expected, obtained=obtained, ok=ok,
                  tolerance={"classes": "exact", "confidences": "equal at 4 decimals"},
                  diff={"raw_confidences": raw,
                        "abs_diff": [abs(v - e) for v, e in zip(raw, expected["confidences"])]})
    assert ok, (obtained, expected)


@pytest.mark.parametrize("row", A48_ROWS, ids=[r["case_id"] for r in A48_ROWS])
def test_golden_a48(golden, row):
    body = _post(golden, f"{XAI}/predict_inline_{row['case_id']}.json")
    expected = {"classes": [int(row[f"esperado_{c}"]) for c in A48_COLUMNS], "xai_result": True}
    obtained = {"classes": [body[h] for h in HEADS],
                "xai_result": body.get("xai_result") is not None}
    ok = obtained == expected
    golden.record(f"a48/{row['case_id']}", expected=expected, obtained=obtained, ok=ok,
                  tolerance={"classes": "exact"}, note=body.get("xai_error") or "")
    assert ok, (obtained, expected, body.get("xai_error"))


def test_golden_a48_xai_local_cycle_123(golden):
    body = _post(golden, f"{XAI}/predict_inline_xai_local_cycle_123.json")
    assert body.get("xai_result"), body.get("xai_error")
    detail = {d["componente"]: d for d in body["xai_result"]["Detalle_componentes"]}
    expected, obtained, off = XAI_LOCAL["expected"], {}, {}
    for head, fields in expected.items():
        row = detail.get(head, {})
        got = {k: row.get(k) for k in fields if k not in ("ventana_s", "intensidad")}
        got["ventana_s"] = [row.get("ventana_critica_inicio_s"), row.get("ventana_critica_fin_s")]
        got["intensidad"] = row.get("intensidad_ventana")
        obtained[head] = got
        for key, value in fields.items():
            pairs = zip(value, got[key]) if isinstance(value, list) else [(value, got[key])]
            if not all(close(e, o, atol=1e-4)[0] for e, o in pairs):
                off[f"{head}.{key}"] = (value, got[key])
    ok = not off
    golden.record(XAI_LOCAL["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance=XAI_LOCAL["tolerancia"], diff=off)
    assert ok, off


def test_golden_a48_xai_global_50_test_cycles():
    pytest.skip("xai_global_50_test_cycles (inbox/a48/manifest.yaml) compares the global CCP / "
                "SHAP tables (xai_report.csv, xai_report_shap.csv); since ml47 absorbed ml48 "
                "(2026-12-15) /predict batch returns only per-cycle xai_result rows, so the case "
                "cannot be run through /predict")
