"""Golden cases of ml31-cereals-residue-optimizer (12 cases of inbox/a31/manifest.yaml).

Deterministic LP (PuLP/CBC, no seeds). Protocol of outputs/a31/verification_report.md: inline
predict, ``model_key="optimize"`` (manifest ``mode`` -> ``optimization_mode``) or
``model_key="pareto"`` (``pareto_points[point_index]``, values in millions, plus ``is_knee``).
Numbers within ``tolerance_pct`` of the manifest as a relative tolerance, strings/booleans exact,
and ``expected_allocation_sample`` checked against ``crop_allocation``. ``residue_reduction_pct``
is compared in magnitude when the manifest quotes the memoria sign (negative = reduction; the
plugin returns it positive, documented sign convention). ``benefit_preservation_pct`` is derived
as total_benefit / baseline_benefit x 100 (as the plugin's verdict does). ``total_secano_ha`` /
``total_regadio_ha`` (land available, an input constraint) and ``sequia_primavera`` are not
response fields: recorded as not compared.
"""
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a31/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
NOT_IN_RESPONSE = {"total_secano_ha", "total_regadio_ha", "sequia_primavera"}

golden = golden_fixture("ml31-cereals-residue-optimizer", use_case="a31",
                        sources=[MANIFEST, "outputs/a31/verification_report.md"])


def _payload(case):
    data = dict(case["input"])
    if case["mode"] == "pareto":
        return {"mode": "inline", "model_key": "pareto", **data}
    return {"mode": "inline", "model_key": "optimize",
            "optimization_mode": data.pop("mode"), **data}


def _obtained(case, body):
    if case["mode"] == "pareto":
        point = body["pareto_points"][case["expected"]["point_index"]]
        return {"point_index": case["expected"]["point_index"], **point}
    out = dict(body)
    out["benefit_preservation_pct"] = body["total_benefit_eur"] / body[
        "baseline_total_benefit_eur"] * 100
    if case["expected"].get("residue_reduction_pct", 0) < 0:  # memoria sign convention
        out["residue_reduction_pct"] = -body["residue_reduction_pct"]
    return out


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    status, body = golden.predict(_payload(case))
    assert status == 200, body
    rtol = case["tolerance_pct"] / 100
    got = _obtained(case, body)
    expected = {k: v for k, v in case["expected"].items() if k not in NOT_IN_RESPONSE}
    obtained = {k: got.get(k) for k in expected}
    checks = {k: close(v, obtained[k], rtol=rtol) for k, v in expected.items()}
    for crop, values in case.get("expected_allocation_sample", {}).items():
        for key, value in values.items():
            obtained[f"{crop}.{key}"] = body["crop_allocation"][crop][key]
            checks[f"{crop}.{key}"] = close(value, obtained[f"{crop}.{key}"], rtol=rtol)
    ok = all(c[0] for c in checks.values())
    skipped = sorted(NOT_IN_RESPONSE & set(case["expected"]))
    golden.record(case["id"], expected=case["expected"], obtained=obtained, ok=ok,
                  tolerance=f"rtol {case['tolerance_pct']}%",
                  diff={k: c[1] for k, c in checks.items() if c[1] is not None},
                  note=f"not response fields, not compared: {skipped}" if skipped else "")
    assert ok, {k: (expected.get(k), obtained[k]) for k, c in checks.items() if not c[0]}
