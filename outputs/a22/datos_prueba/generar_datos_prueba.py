"""Generate ml22 test payloads from the AI team's canonical sources + manifest golden cases (no invented values)."""
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(sys.argv[1])
OUT = ROOT / "outputs/a22/datos_prueba"
OUT.mkdir(parents=True, exist_ok=True)
CODE = ROOT / "inbox/a22/codigo/data"
# the 4 canonical files written by scripts/ingest_v15_sources.py on 2026-10-01 (+ provisional months),
# the same ones the delivered artifact milk_v15_prod_20261005_180837 was trained with
SOURCES = {
    "milk_prices.csv": CODE / "raw/historical_eu_milk_price/data/milk_prices.csv",
    "dairy_product_prices.csv": CODE / "raw/historical_eu_milk_price/data/dairy_product_prices.csv",
    "milk_prices_status.json": CODE / "raw/historical_eu_milk_price/data/milk_prices_status.json",
    "US_Corn-Futures.csv": CODE / "processed/future-prices/data/US_Corn-Futures.csv",
    "Brent_Oil-Futures.csv": CODE / "processed/future-prices/data/Brent_Oil-Futures.csv",
}
ZIP = OUT / "fuentes_ingesta_2026-10-01.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for name, path in SOURCES.items():
        zf.write(path, name)


def dump(name: str, payload: dict) -> None:
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ── batch + train: the ZIP (data_path is filled in by whoever runs it) ─────────────────────────
dump("predict_batch.json", {"mode": "batch", "data_path": "<ruta>/fuentes_ingesta_2026-10-01.zip"})
dump("train.json", {"data_path": "<ruta>/fuentes_ingesta_2026-10-01.zip", "mlflow_run_id": "",
                    "as_of": "2026-10-05"})

# ── inline: Tabla 18 of the memoria (as_of 2026-10-05 over the base model's own sources) ───────
golden = yaml.safe_load((ROOT / "inbox/a22/manifest.yaml").read_text(encoding="utf-8"))["golden_cases"]
tabla18 = [c for c in golden if c["source"] == "memoria_tabla_18"]
rows = []
for c in tabla18:
    dump(f"predict_inline_{c['id']}.json", {"mode": "inline", **c["input"]})
    rows.append({"case_id": c["id"], "horizonte": c["input"]["horizons"][0], "as_of": c["input"]["as_of"],
                 "fecha_referencia": "2026-10-03", "fecha_objetivo": c["expected"]["fecha_objetivo"],
                 "mes_objetivo": c["expected"]["mes_objetivo"], "precio_publicado_actual": 45.05,
                 "esperado_prediccion": c["expected"]["prediccion"], "tolerancia": 0.005})
dump("predict_inline_tabla18_todos.json", {"mode": "inline", "as_of": "2026-10-05"})
pd.DataFrame(rows).to_csv(OUT / "expected_golden.csv", index=False)

# ── rejections (constraints of the manifest): must answer 422 ──────────────────────────────────
rejections = {
    "rechazo_historial_insuficiente": ({"mode": "inline", "as_of": "2006-02-01"},
                                       "InsufficientHistoryError: menos de seq_len+1 semanas"),
    "rechazo_horizonte_no_oficial": ({"mode": "inline", "horizons": ["8w"]},
                                     "validación del DTO: solo 4w, 12w y 26w"),
    "rechazo_fuentes_inexistentes": ({"mode": "batch", "data_path": "/no/existe/fuentes.zip"},
                                     "SourceDataError: no se encuentran los ficheros"),
}
for name, (payload, _) in rejections.items():
    dump(f"predict_{name}.json", payload)
pd.DataFrame([{"case_id": k, "http_status": 422, "motivo": v[1]} for k, v in rejections.items()]).to_csv(
    OUT / "expected_rechazos.csv", index=False)
print(f"zip={ZIP.stat().st_size} B | tabla18={len(tabla18)} | rechazos={len(rejections)}")
