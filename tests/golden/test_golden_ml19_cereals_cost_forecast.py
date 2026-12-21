"""Golden cases of ml19-cereals-cost-forecast (inbox/a19/manifest.yaml, 18 cases).

Protocol of outputs/a19/verification_report.md ("Correctitud"): ``POST /predict {"mode":
"inline", "date": "<month>"}`` against the bundled reference dataset; per horizon h1/h2/h3,
``reg.pred`` and ``clf.prob_up`` within 1e-4 absolute and exact ``reg.signal_str``,
``clf.signal_str``, ``ensemble_str`` and ``confidence`` (fidelity to the delivered code, not
market accuracy).
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a19/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
ATOL = 1e-4

golden = golden_fixture("ml19-cereals-cost-forecast", use_case="a19",
                        sources=[MANIFEST, "outputs/a19/verification_report.md"])


def _fields(horizon: dict) -> dict:
    return {"reg.pred": horizon["reg"]["pred"], "reg.signal_str": horizon["reg"]["signal_str"],
            "clf.prob_up": horizon["clf"]["prob_up"],
            "clf.signal_str": horizon["clf"]["signal_str"],
            "ensemble_str": horizon["ensemble_str"], "confidence": horizon["confidence"]}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    status, body = golden.predict({"mode": "inline", **case["input"]})
    assert status == 200, body
    by_h = {f"h{h['horizon']}": h for h in body["horizons"]}
    expected = {h: _fields(case["expected"][h]) for h in case["expected"]}
    obtained = {h: _fields(by_h[h]) for h in expected}
    diff, ok = {}, True
    for h, fields in expected.items():
        for name, value in fields.items():
            good, d = close(value, obtained[h][name], atol=ATOL)
            ok &= good
            if d is not None:
                diff[f"{h}.{name}"] = d
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance={"reg.pred": ATOL, "clf.prob_up": ATOL, "rest": "exact"})
    assert ok, (obtained, expected)
