"""Synthetic ml22 source files in the canonical format of scripts/ingest_v15_sources.py.

Shared by the ml22 tests: milk_prices.csv (monthly, dd.mm.yyyy), dairy_product_prices.csv
(weekly Sundays, date column without a header, dd/mm/yyyy), the two Investing.com futures CSVs
(business days, dd.mm.yyyy) and optionally milk_prices_status.json.
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DAIRY_COLS = ["BUTTER", "SMP", "WMP", "CHEDDAR", "EDAM", "GOUDA", "EMMENTAL", "WHEYPOWDER"]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def write_sources(directory: Path, start="2004-01-01", end="2013-06-30", seed=0,
                  provisional=None, skip=()) -> Path:
    """Write the four canonical files (minus *skip*) under *directory* and return it."""
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)

    months = pd.date_range(start, end, freq="MS")
    milk = 30 + 4 * np.sin(np.arange(len(months)) / 7) + rng.normal(0, 0.3, len(months))
    if "milk_prices.csv" not in skip:
        pd.DataFrame({"date": months.strftime("%d.%m.%Y"), "price": milk.round(2)}).to_csv(
            directory / "milk_prices.csv", sep=";", index=False, encoding="utf-8-sig")

    sundays = pd.date_range(start, end, freq="W-SUN")
    if "dairy_product_prices.csv" not in skip:
        dairy = pd.DataFrame(
            {c: (300 + 40 * np.sin(np.arange(len(sundays)) / (20 + i))
                 + rng.normal(0, 3, len(sundays))).round(2)
             for i, c in enumerate(DAIRY_COLS)},
            index=sundays.strftime("%d/%m/%Y"),
        )
        text = dairy.to_csv(sep=";", header=True, index=True, index_label=False)
        # write_dairy of the ingest: header without a name for the date column
        (directory / "dairy_product_prices.csv").write_text(
            text[1:] if text.startswith(";") else text, encoding="utf-8")

    days = pd.bdate_range(start, end)
    for name, level in (("US_Corn-Futures.csv", 400.0), ("Brent_Oil-Futures.csv", 70.0)):
        if name in skip:
            continue
        close = level + np.cumsum(rng.normal(0, level / 200, len(days)))
        pd.DataFrame({"fecha": days.strftime("%d.%m.%Y"), "ultimo": close.round(2),
                      "apertura": close.round(2), "maximo": close.round(2),
                      "minimo": close.round(2), "volumen": 1.0, "%_cambio": 0.0}).to_csv(
            directory / name, sep=";", index=False, float_format="%.2f")

    if provisional is not None:
        (directory / "milk_prices_status.json").write_text(
            json.dumps({"provisional_months": provisional}), encoding="utf-8")
    return directory


def zip_dir(directory: Path, zip_path: Path, prefix: str = "fuentes/") -> Path:
    """ZIP every file of *directory* under *prefix* (sources may sit in any sub-folder)."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for path in sorted(directory.iterdir()):
            zf.write(path, prefix + path.name)
    return zip_path
