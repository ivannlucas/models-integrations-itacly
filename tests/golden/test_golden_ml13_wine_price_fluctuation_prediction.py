"""Golden cases of ml13-wine-price-fluctuation-prediction (24 cases of inbox/a13/manifest.yaml).

Protocol of outputs/a13/verification_report.md ("Correctitud", "Por caso"): inline predict with
the raw MAPA history ``inbox/a13/codigo/data/raw/mapa_wine_prices_raw.csv`` up to the case week
(``fecha`` <= case date, as the manifest ``historial`` says). Compared per case: ``alerta_subida``
== target (exact), ``fecha`` and ``price`` == the split, and ``xai_feature_values`` ==
``features_split`` within the rounding of the manifest (10 significant digits, rtol 5e-10; the
report measured a max error of 5e-9). The 11 false positives (target 0, alerta 1) are the FP
declared in Tabla 6 of the memoria (Precision 0.421) and accepted by human decision on
2026-10-07: kept visible as xfail.
"""
import math

import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a13/manifest.yaml"
HISTORY = "inbox/a13/codigo/data/raw/mapa_wine_prices_raw.csv"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
DECLARED_FALSE_POSITIVES = {
    "caso_2025-06-23", "caso_2025-07-07", "caso_2025-07-14", "caso_2025-07-21",
    "caso_2025-07-28", "caso_2025-08-18", "caso_2025-08-25", "caso_2025-09-01",
    "caso_2025-09-15", "caso_2025-09-22", "caso_2025-10-06",
}

golden = golden_fixture("ml13-wine-price-fluctuation-prediction", use_case="a13",
                        sources=[MANIFEST, HISTORY, "outputs/a13/verification_report.md"])


def _rows_until(date: str) -> list[dict]:
    """Raw CSV rows whose week (campaign + ISO week -> Monday, the plugin's rule) <= date."""
    # pylint: disable=import-outside-toplevel  # imported after the model loads (load phase)
    from app.plugins.ml13_wine_price_fluctuation_prediction.preprocessing import (
        parse_campaign_date,
    )
    raw = pd.read_csv(repo_path(HISTORY))
    keep = raw.apply(parse_campaign_date, axis=1) <= pd.Timestamp(date)
    rows = raw[keep].to_dict(orient="records")
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
            for r in rows]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    require_paths(HISTORY)
    inp = case["input"]
    status, body = golden.predict({"mode": "inline", "rows": _rows_until(inp["fecha"])})
    assert status == 200, body
    expected = {"alerta_subida": case["expected"]["target"], "fecha": inp["fecha"],
                "price": inp["price_red"], **inp["features_split"]}
    obtained = {"alerta_subida": body["alerta_subida"], "fecha": body["fecha"],
                "price": body["price"], **{k: body["xai_feature_values"].get(k)
                                           for k in inp["features_split"]}}
    checks = {k: close(expected[k], obtained[k], rtol=5e-10, atol=1e-12)
              if k in inp["features_split"] else close(expected[k], obtained[k])
              for k in expected}
    ok = all(c[0] for c in checks.values())
    known = case["id"] in DECLARED_FALSE_POSITIVES
    golden.record(case["id"], expected=expected, obtained={**obtained,
                  "pred_proba_up": body["pred_proba_up"]}, ok=ok,
                  diff={k: c[1] for k, c in checks.items()},
                  tolerance={"alerta_subida/fecha/price": "exact", "features": "rtol 5e-10"},
                  note="false positive declared in Tabla 6 (verification_report)" if known else "")
    if known and not ok and all(c[0] for k, c in checks.items() if k != "alerta_subida"):
        pytest.xfail("false positive declared in memoria Tabla 6, accepted 2026-10-07 "
                     "(verification_report a13)")
    assert ok, (obtained, expected)
