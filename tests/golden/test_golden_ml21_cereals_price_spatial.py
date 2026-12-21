"""Golden cases of ml21-cereals-price-spatial (inbox/a21/manifest.yaml, 18 cases).

Protocol of outputs/a21/verification_report.md ("Correctitud" + update 15/12/2026, v6.2):
``POST /predict {"mode": "inline", "provincia", "cereal_predominante", "date"}``; per horizon,
``predictions.H{h}.expected_return`` against the realized return ``ret_h{h}`` with tolerance
2 x MAE of the memoria v6.2 (``metrics_reported.H{h}_regression.MAE``: 0.1022 / 0.1352 /
0.2028). Direction is recorded but, as in the report, not a pass/fail criterion. caso_009
(León/maíz/2022-02, extreme 2022 price shock) is outside the tolerance with the delivered model:
documented model limitation, kept visible as xfail.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a21/manifest.yaml"
_MANIFEST = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))
CASES = _MANIFEST["golden_cases"]
TOL = {h: 2 * _MANIFEST["metrics_reported"][f"H{h}_regression"]["MAE"] for h in (1, 2, 3)}
KNOWN_MODEL_LIMITATION = {"caso_009"}

golden = golden_fixture("ml21-cereals-price-spatial", use_case="a21",
                        sources=[MANIFEST, "outputs/a21/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    payload = {"mode": "inline", **{k: str(v) for k, v in case["input"].items()}}
    status, body = golden.predict(payload)
    assert status == 200, body
    expected, checks, obtained = case["expected"], {}, {}
    for h in (1, 2, 3):
        ret = body["predictions"][f"H{h}"]["expected_return"]
        obtained[f"ret_h{h}"] = ret
        obtained[f"dir_h{h}"] = "up" if ret > 0 else "down"
        checks[f"ret_h{h}"] = close(expected[f"ret_h{h}"], ret, atol=TOL[h])
    ok = all(c[0] for c in checks.values())
    known = case["id"] in KNOWN_MODEL_LIMITATION
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance={f"ret_h{h}": TOL[h] for h in TOL},
                  diff={k: c[1] for k, c in checks.items()},
                  note="known model limitation (verification_report)" if known else "")
    if known and not ok:
        pytest.xfail("documented model limitation: 2022 price shock (verification_report a21)")
    assert ok, (obtained, expected, TOL)
