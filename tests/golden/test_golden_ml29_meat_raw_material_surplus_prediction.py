"""Golden cases of ml29-meat-raw-material-surplus-prediction (20 cases, inbox/a29/manifest.yaml).

17 inline orders and 3 full days (batch) of the delivered test split. Protocol of
outputs/a29/verification_report.md ("Correctitud"): ``excedente_estimado_kg`` within
``tolerance_kg`` = 2 x 0.021317 x ``cantidad_mp_asignada_kg`` (2x the relative MAE of memoria
Tabla 17); deterministic fields exact (umbral, supera_umbral, kg sobre necesidad, % MP inline;
``rango_dia``, ``revisar``, ``accion_sugerida`` and the set of orders in batch).
``observed_kg_solo_referencia`` is context only and never scored. The batch days are filtered
from inbox/a29/codigo/data/splits/test.csv (not committed: those cases skip without it).
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a29/manifest.yaml"
TEST_SPLIT = "inbox/a29/codigo/data/splits/test.csv"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
REL_MAE = 0.021317  # memoria Tabla 17 (2,1317 pp of the assigned raw material)
EXACT_BATCH = ("rango_dia", "revisar", "accion_sugerida")

golden = golden_fixture("ml29-meat-raw-material-surplus-prediction", use_case="a29",
                        sources=[MANIFEST, TEST_SPLIT, "outputs/a29/verification_report.md"])


def _inline(golden, case):
    status, body = golden.predict({"mode": "inline", **case["input"]})
    assert status == 200, body
    expected, tol = case["expected"], case["tolerance_kg"]
    obtained = {k: body[k] for k in expected}
    checks = {k: close(expected[k], obtained[k], atol=tol if k == "excedente_estimado_kg" else 0)
              for k in expected}
    return expected, obtained, checks, {"excedente_estimado_kg": tol, "rest": "exact"}


def _batch(golden, case, tmp_path):
    require_paths(TEST_SPLIT)
    day = case["id"].removeprefix("dia_")
    split = pd.read_csv(repo_path(TEST_SPLIT))
    orders = split[split["fecha_produccion"] == day]
    path = tmp_path / f"{case['id']}.csv"
    orders.to_csv(path, index=False)
    status, body = golden.predict({"mode": "batch", "data_path": str(path)})
    assert status == 200, body
    got = {p["id_orden"]: p for p in body["predictions"]}
    assigned = dict(zip(orders["id_orden"], orders["cantidad_mp_asignada_kg"]))
    expected = {e["id_orden"]: e for e in case["expected"]}
    obtained = {o: {k: got[o][k] for k in expected[o] if k != "id_orden"}
                for o in expected if o in got}
    checks = {"orders": (sorted(got) == sorted(expected), None)}
    for o, exp in expected.items():
        if o not in got:
            continue
        tol = 2 * REL_MAE * assigned[o]
        checks[f"{o}.kg"] = close(exp["excedente_estimado_kg"], got[o]["excedente_estimado_kg"],
                                  atol=tol)
        for k in EXACT_BATCH:
            checks[f"{o}.{k}"] = close(exp[k], got[o][k])
    return expected, obtained, checks, "kg: 2 x 0.021317 x cantidad_mp_asignada_kg; rest exact"


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case, tmp_path):
    run = _inline if case["mode"] == "inline" else _batch
    args = (golden, case) if case["mode"] == "inline" else (golden, case, tmp_path)
    expected, obtained, checks, tol = run(*args)
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok, tolerance=tol,
                  diff={k: c[1] for k, c in checks.items() if c[1] is not None})
    assert ok, {k: c for k, c in checks.items() if not c[0]}
