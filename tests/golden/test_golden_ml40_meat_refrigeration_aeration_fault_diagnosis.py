"""Golden cases of ml40-meat-refrigeration-aeration-fault-diagnosis (inbox/a40/manifest.yaml, 23).

Protocol of outputs/a40/verification_report.md ("Correctitud", Parte B): one batch ``/predict``
per system with the whole test split (``data/splits/{aireado,refrigeracion}_test.csv``, the
mode the metrics and the golden cases come from: the NC/CF rule uses the batch mean, so a run
sent alone can change class, manifest known_issues), comparing the diagnosis of each ``run_id``.
Tolerance: exact ``prediction`` / ``prediction_name`` (the batch row carries the name; the
number is checked through the manifest ``class_mapping``) and ``confidence`` atol 0.005.

The splits come from the AI team's code (``inbox/a40/codigo/data/splits``, not on disk and
never committed). ``GOLDEN_A40_SPLITS=<dir>`` points to another copy of the same files; the
test skips when they are missing. refrigeracion_test.csv is 460 MB (370 500 rows).
"""
import os

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a40/manifest.yaml"
_MANIFEST = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))
CASES = _MANIFEST["golden_cases"]
CLASS_MAPPING = _MANIFEST["outputs"]["class_mapping"]
SPLITS = os.environ.get("GOLDEN_A40_SPLITS", "inbox/a40/codigo/data/splits")

golden = golden_fixture("ml40-meat-refrigeration-aeration-fault-diagnosis", use_case="a40",
                        sources=[MANIFEST, "outputs/a40/verification_report.md",
                                 f"{SPLITS}/aireado_test.csv",
                                 f"{SPLITS}/refrigeracion_test.csv"])
_BATCHES: dict[str, dict] = {}


def _batch(golden, system: str) -> dict:
    """``{run_id: row}`` of one batch call with the whole test split of ``system``."""
    if system not in _BATCHES:
        split = f"{SPLITS}/{system}_test.csv"
        require_paths(split)
        status, body = golden.predict({"mode": "batch", "system": system,
                                       "data_path": str(repo_path(split))})
        assert status == 200, body
        _BATCHES[system] = {int(r["run_id"]): r for r in body["predictions"]}
    return _BATCHES[system]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    system, run_id = case["input"]["system"], case["input"]["run_id"]
    row = _batch(golden, system)[run_id]
    expected, atol = case["expected"], case["tolerance"]["confidence_atol"]
    names = {name: number for number, name in CLASS_MAPPING[system].items()}
    obtained = {"prediction": names.get(row["prediction"]), "prediction_name": row["prediction"],
                "confidence": row["confidence"]}
    conf_ok, diff = close(expected["confidence"], obtained["confidence"], atol=atol)
    ok = conf_ok and all(obtained[k] == expected[k] for k in ("prediction", "prediction_name"))
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, diff=diff,
                  tolerance=case["tolerance"])
    assert ok, (obtained, expected)
