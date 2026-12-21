"""Golden cases of ml6-meat-poultry-disease-classification (63 cases of inbox/a06/manifest.yaml).

40 thermal + 20 rgb + 3 rgb three-way ties of the test split. Inputs: the manifest ``image_path``
under inbox/a06/codigo/ (never committed: the test skips when missing; ``GOLDEN_A06_CODE=<dir>``
points to another copy with the same relative paths), sent inline as
``image_path`` with its ``model_key``, as in outputs/a06/verification_report.md ("Correctitud").
Tolerance 0 (``manifest.verification_tolerance.por_caso``): the ensemble class and the vote of each
of the 3 base models must equal the original pipeline's. ``true_class`` is informative only.
"""
import os

import pytest
import yaml

from tests.golden.harness import golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a06/manifest.yaml"
CODE = os.environ.get("GOLDEN_A06_CODE", "inbox/a06/codigo")
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml6-meat-poultry-disease-classification", use_case="a06",
                        sources=[MANIFEST, "outputs/a06/verification_report.md"])


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    image = f"{CODE}/{case['input']['image_path']}"
    require_paths(image)
    status, body = golden.predict({"mode": "inline", "model_key": case["input"]["model_key"],
                                   "image_path": str(repo_path(image))})
    assert status == 200, body
    expected = case["expected"]
    obtained = {"prediction": body["prediction"], "model_predictions": body["model_predictions"]}
    ok = obtained == expected
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, tolerance="exact",
                  note=f"true_class {case['true_class']}")
    assert ok, (obtained, expected)
