"""Golden cases of ml9-cereals-infestation-sequence-classifier (20 cases of inbox/a09/manifest.yaml).

Protocol of the manifest ("CÓMO VERIFICAR") and outputs/a09/verification_report.md (Parte B):
- ``serie_completa`` (caso_001-016): the 480 hourly rows of the ``sample_id`` go through one
  ``mode: batch`` /predict and the output window ``window_index`` is compared;
- ``ventana_aislada_48_filas`` (caso_iso_001-004): only rows [start_pos..end_pos] go inline and the
  single resulting window is compared.
Exact ``pred_class`` / ``pred_label``; each probability within ``float_rtol`` 1e-4 with the 1e-6
absolute floor of the report. caso_013-016 are model errors kept on purpose (the plugin must
reproduce them), not failures. The raw series live in the delivered code
(inbox/a09/codigo/..., never committed): the cases skip when it is missing.
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path

MANIFEST = "inbox/a09/manifest.yaml"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
# The delivered repo was copied either as is or inside its a09-del-cereals-... folder.
RAW_FOUND = sorted(repo_path("inbox/a09/codigo").glob("**/data/raw/dataset_infestacion_cereales_sintetico.csv"))
RAW = (RAW_FOUND[0].relative_to(repo_path("."))).as_posix() if RAW_FOUND else (
    "inbox/a09/codigo/**/data/raw/dataset_infestacion_cereales_sintetico.csv")
COLUMNS = ["sample_id", "timestamp", "co2_ppm", "temp_c", "ambient_rh_pct", "humidity_grain_pct"]
COMPARED = ["pred_class", "pred_label", "proba_sano", "proba_insectos", "proba_moho_critico"]
RTOL, ATOL = 1e-4, 1e-6

golden = golden_fixture("ml9-cereals-infestation-sequence-classifier", use_case="a09",
                        sources=[MANIFEST, "outputs/a09/verification_report.md"])


@pytest.fixture(name="raw", scope="module")
def fixture_raw(golden):
    """The delivered raw series (only the golden sample_id), or skip (the model still loads)."""
    if not RAW_FOUND:
        reason = f"golden inputs not on disk: {RAW} (delivered code not copied here)"
        golden.notes.append(reason)
        pytest.skip(reason)
    frame = pd.read_csv(repo_path(RAW), usecols=COLUMNS)
    return frame[frame["sample_id"].isin({c["input"]["sample_id"] for c in CASES})]


@pytest.fixture(name="batch", scope="module")
def fixture_batch(golden, raw, tmp_path_factory):
    """One batch /predict over the full series: ``(status, body, {(sample_id, window): row})``."""
    path = tmp_path_factory.mktemp("ml9") / "golden_series.csv"
    full = {c["input"]["sample_id"] for c in CASES if c["input"]["input_mode"] == "serie_completa"}
    raw[raw["sample_id"].isin(full)].to_csv(path, index=False)
    status, body = golden.predict({"mode": "batch", "data_path": str(path)})
    rows = {}
    if status == 200:
        rows = {(r["sample_id"], int(r["window_index"])): r for r in body["predictions"]}
    return status, body, rows


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, raw, request, case):
    inp = case["input"]
    if inp["input_mode"] == "serie_completa":
        status, body, rows = request.getfixturevalue("batch")
        assert status == 200, body
        out = rows[(inp["sample_id"], inp["window_index"])]
    else:
        series = raw[raw["sample_id"] == inp["sample_id"]]
        window = series.iloc[inp["start_pos"]:inp["end_pos"] + 1].astype(object)
        status, out = golden.predict({"mode": "inline", "rows": window.to_dict(orient="records")})
        assert status == 200, out
    expected = {k: case["expected"][k] for k in COMPARED}
    obtained = {k: out[k] for k in COMPARED}
    checks = {k: close(v, obtained[k], atol=ATOL, rtol=RTOL) for k, v in expected.items()}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"class": "exact", "float_rtol": RTOL, "atol": ATOL})
    assert ok, (obtained, expected)
