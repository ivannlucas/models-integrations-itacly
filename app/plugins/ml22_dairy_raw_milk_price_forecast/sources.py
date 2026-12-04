"""Source files of ml22 and the weekly base dataframe.

Port of src/features/base_dataset_reduced.py.

The four canonical files are the ones scripts/ingest_v15_sources.py writes (and the delivered
artifact bundles under data/): milk_prices.csv (monthly, EU Milk Market Observatory),
dairy_product_prices.csv (weekly BUTTER/SMP, same source, date column without a header) and the
Investing.com daily futures US_Corn-Futures.csv / Brent_Oil-Futures.csv, plus the optional
milk_prices_status.json with the provisional months. The ingest itself (parsing the MMO xlsx and
the raw Investing.com exports) stays outside the plugin (manifest KI-05).

The original reads the dairy prices from the processed dairy_product_prices_weekly_interpolated.csv,
which src/utils/milk_base_series.py derives from the raw file only by renaming the date column and
changing its format (no interpolation): the plugin reads the raw file and applies those same steps.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from app.infrastructure.archive import is_os_metadata, safe_extract_zip
from app.infrastructure.artifact_store import local_file_path
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    BASE_COLS,
    CALENDAR_ANCHOR,
    DAIRY_FILENAME,
    DAIRY_PRODUCTS,
    FUTURES,
    MERGE_TOLERANCE_DAYS,
    MILK_FILENAME,
    MILK_STATUS_FILENAME,
    PUBLICATION_LAG_MONTHS,
    SOURCE_FILENAMES,
    TRAIN_START_DATE,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import SourceDataError

MERGE_TOLERANCE = pd.Timedelta(days=MERGE_TOLERANCE_DAYS)


@dataclass
class Sources:
    """The parsed source series; ``files`` maps each canonical name to the path it was read from."""

    milk: pd.DataFrame                    # month, price (monthly, day 1)
    dairy: pd.DataFrame                   # fecha, dairy_smp, dairy_butter (weekly, Sunday)
    futures: dict[str, pd.DataFrame]      # prefix -> fecha, fut_<prefix>_close (daily)
    provisional_months: set[pd.Timestamp] = field(default_factory=set)
    files: dict[str, Path] = field(default_factory=dict)


# ── readers (same parsing as the original loaders) ─────────────────────────────────────────────

def parse_dates(values: pd.Series) -> pd.Series:
    """dd.mm.yyyy or yyyy-mm-dd (base_dataset_reduced._parse_dates)."""
    out = pd.to_datetime(values, format="%d.%m.%Y", errors="coerce")
    missing = out.isna()
    if missing.any():
        out[missing] = pd.to_datetime(values[missing], format="%Y-%m-%d", errors="coerce")
    if out.isna().any():
        bad = values[out.isna()].head(3).tolist()
        raise ValueError(f"Fechas no reconocidas: {bad}")
    return out


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=";", encoding="utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise SourceDataError(f"{path.name}: no se puede leer como CSV ';' ({exc})") from exc


def read_milk_monthly(path: Path) -> pd.DataFrame:
    """load_milk_monthly: date;price with dd.mm.yyyy dates on day 1 of each month."""
    milk = _read_csv(path)
    if milk.shape[1] != 2:
        raise SourceDataError(f"{path.name}: se esperaban 2 columnas (date;price), hay "
                              f"{milk.shape[1]}")
    milk.columns = ["month", "price"]
    try:
        milk["month"] = pd.to_datetime(milk["month"], format="%d.%m.%Y")
    except ValueError as exc:
        raise SourceDataError(f"{path.name}: fechas no reconocidas (dd.mm.yyyy): {exc}") from exc
    milk["price"] = pd.to_numeric(milk["price"], errors="coerce")
    milk = milk.dropna().sort_values("month").drop_duplicates("month").reset_index(drop=True)
    if milk.empty:
        raise SourceDataError(f"{path.name}: sin precios mensuales")
    if not (milk["month"].dt.day == 1).all():
        raise SourceDataError(f"{path.name}: se esperaban fechas mensuales a día 1")
    return milk


def read_dairy(path: Path) -> pd.DataFrame:
    """dairy_product_prices.csv (header without the date column) -> fecha, dairy_smp, dairy_butter.

    milk_base_series.generate_weekly_base_series (reset_index, %d/%m/%Y, sort, drop_duplicates)
    followed by base_dataset_reduced.load_dairy_products (column selection and renaming).
    """
    dairy = _read_csv(path)
    if not isinstance(dairy.index, pd.RangeIndex):
        dairy = dairy.reset_index()
    dairy = dairy.rename(columns={dairy.columns[0]: "fecha"})
    missing = set(DAIRY_PRODUCTS) - set(dairy.columns)
    if missing:
        raise SourceDataError(f"{path.name}: faltan productos {sorted(missing)}")
    try:
        dairy["fecha"] = pd.to_datetime(dairy["fecha"], format="%d/%m/%Y")
    except ValueError as exc:
        raise SourceDataError(f"{path.name}: fechas no reconocidas (dd/mm/yyyy): {exc}") from exc
    dairy = dairy.sort_values("fecha").drop_duplicates("fecha").reset_index(drop=True)
    dairy = dairy[["fecha"] + list(DAIRY_PRODUCTS)].rename(columns=DAIRY_PRODUCTS)
    for col in DAIRY_PRODUCTS.values():
        dairy[col] = pd.to_numeric(dairy[col], errors="coerce")
    return dairy


def read_future_daily(path: Path, prefix: str) -> pd.DataFrame:
    """Investing.com export (fecha;ultimo;...) -> fecha, fut_<prefix>_close, sorted by date."""
    raw = _read_csv(path)
    missing = {"fecha", "ultimo"} - set(raw.columns)
    if missing:
        raise SourceDataError(f"{path.name}: faltan columnas {sorted(missing)}")
    try:
        dates = parse_dates(raw["fecha"])
    except ValueError as exc:
        raise SourceDataError(f"{path.name}: {exc}") from exc
    daily = pd.DataFrame({"fecha": dates.values,
                          f"fut_{prefix}_close": pd.to_numeric(raw["ultimo"], errors="coerce")})
    if daily.empty:
        raise SourceDataError(f"{path.name}: sin cierres diarios")
    return daily.sort_values("fecha").reset_index(drop=True)


def future_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily close -> weekly (W-MON) mean + ffill (load_future_weekly)."""
    return (daily.set_index("fecha").resample("W-MON").agg("mean").ffill().reset_index())


def read_provisional_months(path: Path | None) -> set[pd.Timestamp]:
    """Months marked as provisional by the ingest (infer_v15.provisional_months); empty if
    absent."""
    if path is None or not path.exists():
        return set()
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
        return {pd.Timestamp(m) for m in status.get("provisional_months", [])}
    except (ValueError, AttributeError, TypeError) as exc:
        raise SourceDataError(f"{path.name}: JSON no válido ({exc})") from exc


def read_sources(files: dict[str, Path]) -> Sources:
    """Parse the canonical files; ``files`` maps canonical names (SOURCE_FILENAMES + optional
    status) to local paths."""
    return Sources(
        milk=read_milk_monthly(files[MILK_FILENAME]),
        dairy=read_dairy(files[DAIRY_FILENAME]),
        futures={prefix: read_future_daily(files[name], prefix)
                 for prefix, name in FUTURES.items()},
        provisional_months=read_provisional_months(files.get(MILK_STATUS_FILENAME)),
        files=dict(files),
    )


# ── locating the files in a directory or a ZIP ─────────────────────────────────────────────────

def locate_files(root: Path) -> dict[str, Path]:
    """Find the canonical files anywhere under *root* (by exact file name).

    Missing required files or a name found twice raise SourceDataError: the plugin never guesses
    which copy is the right one.
    """
    wanted = set(SOURCE_FILENAMES) | {MILK_STATUS_FILENAME}
    found: dict[str, list[Path]] = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for name in filenames:
            if name in wanted and not is_os_metadata(os.path.join(dirpath, name)):
                found.setdefault(name, []).append(Path(dirpath) / name)
    duplicated = sorted(name for name, paths in found.items() if len(paths) > 1)
    if duplicated:
        raise SourceDataError(f"Ficheros repetidos en la entrada: {duplicated}")
    missing = [name for name in SOURCE_FILENAMES if name not in found]
    if missing:
        raise SourceDataError(
            f"Faltan ficheros de fuentes: {missing}. Se esperan {list(SOURCE_FILENAMES)} (y "
            f"opcionalmente {MILK_STATUS_FILENAME}) con el formato de "
            "scripts/ingest_v15_sources.py."
        )
    return {name: paths[0] for name, paths in found.items()}


@contextlib.contextmanager
def opened_sources(data_path: str) -> Iterator[Sources]:
    """Yield the Sources of *data_path*: a local directory, or a ZIP (local or s3://).

    The ZIP is extracted with safe_extract_zip into a temp dir removed on exit; ``Sources.files``
    points into it, so copy what must outlive the block (training bundles the files).
    """
    if not data_path.startswith("s3://") and os.path.isdir(data_path):
        yield read_sources(locate_files(Path(data_path)))
        return
    tmp = tempfile.mkdtemp(prefix="ml22_sources_")
    try:
        with local_file_path(data_path) as local:
            if not os.path.isfile(local):
                raise SourceDataError(f"No existe el fichero o directorio de entrada: {data_path}")
            safe_extract_zip(local, tmp)
        yield read_sources(locate_files(Path(tmp)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── weekly base dataframe (build_base_dataframe_reduced, milk_mode="published") ─────────────────

def milk_published_weekly(weeks: pd.Series, monthly: pd.DataFrame,
                          lag_months: int = PUBLICATION_LAG_MONTHS) -> pd.Series:
    """Last monthly price already published in each week (month M available from day 1 of M+2)."""
    milk = monthly.assign(available_from=monthly["month"] + pd.DateOffset(months=1 + lag_months))
    out = pd.merge_asof(pd.DataFrame({"fecha": pd.to_datetime(weeks).values}),
                        milk[["available_from", "price"]],
                        left_on="fecha", right_on="available_from", direction="backward")
    return out["price"].astype(float)


def default_as_of() -> pd.Timestamp:
    """Cut-off date when none is given: today (the original's default)."""
    return pd.Timestamp.today().normalize()


def build_base_dataframe(sources: Sources, as_of: pd.Timestamp | None = None,
                         start_date: pd.Timestamp | None = pd.Timestamp(TRAIN_START_DATE),
                         ) -> pd.DataFrame:
    """'fecha' + the 5 base variables on the Saturday calendar, causally aligned.

    The calendar ends at the last Saturday <= as_of (default: today) and never after the last
    dairy/futures observation + 10 days; the tail of weeks where any source has no value yet is
    trimmed (build_base_dataframe_reduced with milk_mode="published").
    """
    futures = {prefix: future_weekly(daily) for prefix, daily in sources.futures.items()}
    last_obs = min([sources.dairy["fecha"].max()] + [f["fecha"].max() for f in futures.values()])
    as_of = default_as_of() if as_of is None else pd.Timestamp(as_of)
    end = min(as_of, last_obs + MERGE_TOLERANCE)
    weeks = pd.date_range(pd.Timestamp(CALENDAR_ANCHOR), end, freq="7D")
    df = pd.DataFrame({"fecha": weeks,
                       "milk_price": milk_published_weekly(pd.Series(weeks), sources.milk).values})
    df = pd.merge_asof(df, sources.dairy, on="fecha", direction="backward",
                       tolerance=MERGE_TOLERANCE)
    for weekly in futures.values():
        df = pd.merge_asof(df, weekly, on="fecha", direction="backward", tolerance=MERGE_TOLERANCE)

    if start_date is not None:
        df = df[df["fecha"] >= start_date]
    df = df[BASE_COLS].reset_index(drop=True)

    complete = np.flatnonzero(df.drop(columns="fecha").notna().all(axis=1).values)
    if len(complete) == 0:
        raise SourceDataError(
            f"Ninguna semana entre {TRAIN_START_DATE} y {as_of.date()} tiene dato de las 5 "
            "fuentes: revise las fechas de los ficheros."
        )
    return df.iloc[: int(complete[-1]) + 1].reset_index(drop=True)
