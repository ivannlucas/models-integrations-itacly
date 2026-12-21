"""Golden cases of ml43-cereals-dnsl-anomaly-fault-detection (7 cases x 5 windows, inbox/a43).

Protocol of outputs/a43/verification_report.md ("Correctitud"): the 7 golden cycles (600 rows
each, taken from the AI team's ``data/splits/test.csv``; ``golden_cycles.csv`` in their code)
posted in one batch ``/predict``; each case compares its 5 windows (seq 180, step 90) by
position within the cycle (the response ``window_index`` counts over the whole batch): exact
class (``predicted_anomaly_label`` "Fallo" = 1, "No Fallo" = 0) and
``anomaly_probability`` within the manifest ``probability_atol`` (0.005).
``cycle_2519_valvula_obstruida`` is a real false negative of the delivered model, expected as
such (not an xfail).

The test split lives in ``inbox/a43/codigo`` (never committed, not on disk). The golden rows are
copied verbatim (line by line) from ``GOLDEN_A43_CYCLES`` (default
``inbox/a43/codigo/data/splits/test.csv``) to a temporary CSV; a case whose cycle is not in that
file is skipped. Another file is valid only if it holds the same rows as the team's split.
"""
import csv
import os

import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a43/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
SOURCE = os.environ.get("GOLDEN_A43_CYCLES", "inbox/a43/codigo/data/splits/test.csv")
LABEL_TO_CLASS = {"Fallo": 1, "No Fallo": 0}

golden = golden_fixture("ml43-cereals-dnsl-anomaly-fault-detection", use_case="a43",
                        sources=[MANIFEST, "outputs/a43/verification_report.md", SOURCE])


@pytest.fixture(scope="module")
def batch(golden, tmp_path_factory):
    """One batch call with the golden cycles found in SOURCE: ``{(cycle, window): row}``."""
    require_paths(SOURCE)
    wanted = {str(c["input"]["cycle_id"]) for c in CASES}
    path = tmp_path_factory.mktemp("a43") / "golden_cycles.csv"
    with repo_path(SOURCE).open(encoding="utf-8") as src, path.open("w", encoding="utf-8") as dst:
        header = src.readline()
        cycle_col = next(csv.reader([header])).index("cycle_id")
        dst.write(header)
        found = set()
        for line in src:
            cycle = next(csv.reader([line]))[cycle_col]
            if cycle in wanted:
                dst.write(line)
                found.add(cycle)
    if not found:
        pytest.skip(f"none of the golden cycles is in {SOURCE}")
    status, body = golden.predict({"mode": "batch", "data_path": str(path)})
    assert status == 200, body
    rows, per_cycle = {}, {}
    for row in body["predictions"]:  # window_index counts over the whole batch: renumber per cycle
        cycle = str(row["cycle_id"])
        per_cycle[cycle] = per_cycle.get(cycle, 0) + 1
        rows[(cycle, per_cycle[cycle])] = row
    return found, rows


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, batch, case):
    found, rows = batch
    cycle = str(case["input"]["cycle_id"])
    if cycle not in found:
        pytest.skip(f"cycle {cycle} not in {SOURCE}")
    atol = case["tolerance"]["probability_atol"]
    expected = {w["window_index"]: [w["predicted_anomaly_class"], w["anomaly_probability"]]
                for w in case["expected"]["windows"]}
    obtained = {}
    for index in expected:
        row = rows.get((cycle, index))
        obtained[index] = None if row is None else [
            LABEL_TO_CLASS.get(row["predicted_anomaly_label"]), row["anomaly_probability"]]
    diffs = {i: close(expected[i][1], obtained[i][1], atol=atol) if obtained[i] else (False, None)
             for i in expected}
    ok = all(obtained[i] and obtained[i][0] == expected[i][0] and diffs[i][0] for i in expected)
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance=case["tolerance"], diff={i: d[1] for i, d in diffs.items()})
    assert ok, (obtained, expected)
