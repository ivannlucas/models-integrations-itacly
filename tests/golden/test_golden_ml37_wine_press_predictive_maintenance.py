"""Golden cases of ml37-wine-press-predictive-maintenance: a37 (20 cycles) + a39 XAI (same 20).

Inputs: outputs/a37/datos_prueba/predict_inline_cycle_NNNN.json (600 readings of the manifest
cycles, ``include_xai: true``), one inline call per cycle shared by both tests.

- a37 (inbox/a37/manifest.yaml, expected in outputs/a37/datos_prueba/expected_predictions.csv),
  protocol of outputs/a37/verification_report.md ("Correctitud"): the 4 predicted classes
  exact, ``risk`` per head within 1e-3 and the set of fused alerts (component, source,
  severity) exact.
- a39 (inbox/a39/manifest.yaml ``golden_cases.cases``, which keeps the top-3 order; same
  values in outputs/a37/datos_prueba/expected_ig_top3.json), protocol of
  outputs/a37/verification_report_xai_cu39.md: top-3 sensors by ``ig_importance`` per head in
  the same order, and |IG| within rtol 1%. The report documents that the near-zero cycles
  (1126, 1175; also 1275 in outputs/a37/datos_prueba/README.md) miss the 1% only because the
  reference is rounded to 6 decimals: xfail only when the ranking is exact and every value
  off by more than 1% matches once rounded to 6 decimals.
"""
import csv
import json

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

DATA = "outputs/a37/datos_prueba"
ROWS = list(csv.DictReader(repo_path(f"{DATA}/expected_predictions.csv").open(encoding="utf-8")))
A39 = "inbox/a39/manifest.yaml"
IG_TOP3 = {f"cycle_{c['cycle_id']:04d}": c["ig_top3_por_head"] for c in yaml.safe_load(
    repo_path(A39).read_text(encoding="utf-8"))["golden_cases"]["cases"]}
HEADS = ("cooler", "valve", "pump", "accumulator")
RISK_ATOL = 1e-3
IG_RTOL = 0.01
IG_ROUNDING_DOCUMENTED = {"cycle_1126", "cycle_1175", "cycle_1275"}

golden = golden_fixture("ml37-wine-press-predictive-maintenance", use_case="a37",
                        sources=["inbox/a37/manifest.yaml", A39,
                                 f"{DATA}/expected_predictions.csv",
                                 "outputs/a37/verification_report.md",
                                 "outputs/a37/verification_report_xai_cu39.md"])
_RESPONSES: dict[str, dict] = {}


def _response(golden, case_id: str) -> dict:
    """Inline response of one cycle, posted once and shared by the a37 and a39 tests."""
    if not _RESPONSES:
        import keras  # pylint: disable=import-outside-toplevel  # already loaded by the plugin
        golden.notes.append(f"keras backend used: {keras.backend.backend()}")
    if case_id not in _RESPONSES:
        payload = json.loads(repo_path(f"{DATA}/predict_inline_{case_id}.json").read_text())
        status, body = golden.predict(payload)
        assert status == 200, body
        _RESPONSES[case_id] = body
    return _RESPONSES[case_id]


@pytest.mark.parametrize("row", ROWS, ids=[r["case_id"] for r in ROWS])
def test_golden_a37(golden, row):
    body = _response(golden, row["case_id"])
    expected = {
        "predictions": {h: int(row[f"pred_{h}"]) for h in HEADS},
        "risk": {h: float(row[f"risk_{h}"]) for h in HEADS},
        "alerts": sorted(a.strip() for a in row["alertas"].split(";") if a.strip()),
    }
    obtained = {
        "predictions": {h: body["predictions"][h] for h in HEADS},
        "risk": {h: body["risk"][h] for h in HEADS},
        "alerts": sorted(f"{a['component']}:{a['source']}:{a['severity']}"
                         for a in body["alerts"]),
    }
    risk = {h: close(expected["risk"][h], obtained["risk"][h], atol=RISK_ATOL) for h in HEADS}
    ok = (obtained["predictions"] == expected["predictions"] and all(r[0] for r in risk.values())
          and obtained["alerts"] == expected["alerts"])
    golden.record(f"a37/{row['case_id']}", expected=expected, obtained=obtained, ok=ok,
                  tolerance={"predictions": "exact", "risk_atol": RISK_ATOL, "alerts": "set"},
                  diff={h: r[1] for h, r in risk.items()})
    assert ok, (obtained, expected)


@pytest.mark.parametrize("case_id", list(IG_TOP3), ids=list(IG_TOP3))
def test_golden_a39_ig_top3(golden, case_id):
    body = _response(golden, case_id)
    assert body.get("xai_error") is None and body.get("ig_importance"), body.get("xai_error")
    expected = {h: IG_TOP3[case_id][h] for h in HEADS}
    obtained = {h: dict(sorted(body["ig_importance"][h].items(), key=lambda kv: -kv[1])[:3])
                for h in HEADS}
    ranking_ok = all(list(obtained[h]) == list(expected[h]) for h in HEADS)
    off = {f"{h}.{s}": (v, obtained[h].get(s)) for h in HEADS for s, v in expected[h].items()
           if not close(v, obtained[h].get(s), rtol=IG_RTOL)[0]}
    ok = ranking_ok and not off
    rounding_only = ranking_ok and all(
        o is not None and round(o, 6) == e for e, o in off.values())
    known = case_id in IG_ROUNDING_DOCUMENTED
    golden.record(f"a39/{case_id}", expected=expected, obtained=obtained, ok=ok,
                  tolerance={"ranking": "exact top-3", "ig_rtol": IG_RTOL},
                  diff={"ranking_ok": ranking_ok, "values_off": off},
                  note="reference rounded to 6 decimals (verification_report_xai_cu39)"
                  if known else "")
    if known and not ok and rounding_only:
        pytest.xfail("documented: |IG| reference rounded to 6 decimals on near-zero cycles "
                     "(outputs/a37/verification_report_xai_cu39.md)")
    assert ok, (obtained, expected, off)
