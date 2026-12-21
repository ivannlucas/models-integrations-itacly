"""Golden cases of ml18-meat-spatial-price-forecast (5 cases of inbox/a18/manifest.yaml).

Protocol of outputs/a18/verification_report.md ("Correctitud"): inline predict. The manifest
omits the history payload, so it is rebuilt as the manifest ``source`` describes: the 12 own
months ending at ``history_end_date`` plus the same months of the neighbouring CCAA
(``VECINOS_CCAA``, literal from the delivered ``src/main.py``; none for BALEARES), same
Producto, from ``inbox/a18/codigo/data/processed/model_ready/dataset_modelado_desde_2008.csv``,
with the 8 input columns of the DTO. Compared: the prediction of the case's (CCAA, Producto),
``predicted_price`` within the manifest ``tolerance_pct`` (1 %) and ``Fecha`` exact. caso_005
sends caso_004's own history cut to 11 rows and must be rejected with HTTP 422.
"""
import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a18/manifest.yaml"
DATASET = "inbox/a18/codigo/data/processed/model_ready/dataset_modelado_desde_2008.csv"
INPUT_COLUMNS = ["Fecha", "CCAA", "Producto", "Poblacion", "RentaHogar", "CONSUMO X CAPITA",
                 "PENETRACION (%)", "PRECIO MEDIO KG"]
LOOKBACK = 12
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]

golden = golden_fixture("ml18-meat-spatial-price-forecast", use_case="a18",
                        sources=[MANIFEST, DATASET, "outputs/a18/verification_report.md"])


def _rows(ccaa: str, producto: str, end_date: str, own_rows: int, neighbours: bool) -> list[dict]:
    # pylint: disable=import-outside-toplevel  # imported after the model loads (load phase)
    from app.plugins.ml18_meat_spatial_price_forecast.constants import VECINOS_CCAA
    data = pd.read_csv(repo_path(DATASET), sep=";", encoding="utf-8-sig")
    data = data[data["Producto"] == producto]
    own = data[(data["CCAA"] == ccaa) & (data["Fecha"] <= end_date)].sort_values("Fecha")
    own = own.tail(own_rows)
    frames = [own]
    if neighbours:
        frames.append(data[data["CCAA"].isin(VECINOS_CCAA.get(ccaa, []))
                           & data["Fecha"].isin(own["Fecha"])])
    return pd.concat(frames)[INPUT_COLUMNS].to_dict("records")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    require_paths(DATASET)
    inp, expected = case["input"], case["expected"]
    if expected.get("error"):  # caso_005: caso_004's own history, one row under the minimum
        base = next(c for c in CASES if c["input"].get("ccaa") == inp["ccaa"]
                    and c["input"].get("producto") == inp["producto"] and "history_end_date"
                    in c["input"])
        rows = _rows(inp["ccaa"], inp["producto"], base["input"]["history_end_date"],
                     inp["history_rows"], neighbours=False)
        status, body = golden.predict({"mode": "inline", "rows": rows})
        ok = status == 422
        golden.record(case["id"], expected={"status": 422}, obtained={"status": status,
                      "body": body}, ok=ok, tolerance="HTTP 422")
        assert ok, (status, body)
        return
    rows = _rows(inp["ccaa"], inp["producto"], inp["history_end_date"], LOOKBACK, neighbours=True)
    status, body = golden.predict({"mode": "inline", "rows": rows})
    assert status == 200, body
    pred = next((p for p in body["predictions"] if p["CCAA"] == inp["ccaa"]
                 and p["Producto"] == inp["producto"]), None)
    assert pred is not None, body["predictions"]
    obtained = {"fecha": str(pred["Fecha"])[:10], "predicted_price": pred["predicted_price"]}
    checks = {"fecha": close(expected["fecha"], obtained["fecha"]),
              "predicted_price": close(expected["predicted_price"], obtained["predicted_price"],
                                       rtol=case["tolerance_pct"] / 100)}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"tolerance_pct": case["tolerance_pct"], "fecha": "exact"})
    assert ok, (obtained, expected)
