"""Inference for ml29: port of ``src/predict/predictor.py::run_inference`` (a29 v3.1).

``estimate_kg`` is the first half of the original ``run_inference`` (regressor → clip at 0 →
fraction × assigned raw material) and the daily review list is built by the verbatim
``format_output``. The only additions are input checks: the 15 predictor columns must exist
(the original stops too), numeric predictors must be numbers (the original's
``preprocess_dataset`` raises) and ``cantidad_mp_asignada_kg`` must be positive (manifest
constraints); rows that break the last two are reported instead of predicted.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from app.domain.services.xai_values import xai_feature_values
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor.postprocess import (
    format_output,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    AUDIT_COLUMN,
    DATE_COLUMN,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    PREDICTION_MODE,
    PREDICTOR_COLUMNS,
    TARGET_DENOMINATOR,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.exceptions import (
    NonPositiveAssignedRawMaterialError,
    SurplusInputContractError,
)

ROW_COLUMN = "row"
NON_POSITIVE_MESSAGE = (
    "cantidad_mp_asignada_kg debe ser un número mayor que 0: el excedente se estima como "
    "fracción de la materia prima asignada."
)


PLANT_TIMEZONE = "Europe/Madrid"


def _calendar_date(value: Any) -> Any:
    """``YYYY-MM-DD`` of a parseable date or date-time; any other value is returned unchanged."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
        return value
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return value
    if pd.isna(stamp):
        return value
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(PLANT_TIMEZONE)
    return stamp.strftime("%Y-%m-%d")


def normalize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``frame`` with ``fecha_produccion`` as plain ``YYYY-MM-DD`` calendar dates.

    The platform stores the date columns of a data source as ISO 8601 date-times in UTC and
    exports them that way to the batch and training CSVs (``2025-08-07T00:00:00.000Z``). The
    original code subtracts a naive ``Timestamp("2024-01-01")`` from the parsed column, which
    fails on time-zone-aware values ("Cannot subtract tz-naive and tz-aware datetime-like
    objects"), and the daily review list groups orders by the date text. Each order's date is
    therefore reduced to its calendar day. Values with a time zone are converted to the plant's
    time zone first, so a midnight stored in UTC (00:00Z) and a local midnight stored in UTC
    (22:00Z or 23:00Z of the previous day) both give the scheduled day. Values that are not
    dates are left as they are, and the original handles them as before.
    """
    if DATE_COLUMN not in frame.columns:
        return frame
    work = frame.copy()
    work[DATE_COLUMN] = work[DATE_COLUMN].map(_calendar_date)
    return work


def check_columns(frame: pd.DataFrame) -> None:
    """Raise ``SurplusInputContractError`` if any of the 15 predictors is missing."""
    missing = sorted(set(PREDICTOR_COLUMNS) - set(frame.columns))
    if missing:
        raise SurplusInputContractError(f"Faltan columnas predictoras: {missing}")
    if frame.empty:
        raise SurplusInputContractError("El fichero no contiene ninguna orden.")


def coerce_numeric(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[Any, list[str]]]:
    """Copy of ``frame`` with the numeric predictors as numbers, plus the rows that are not.

    A non-empty value that is not a number (``"abc"``, ``"5 dias"``) is reported as
    ``{row label: [columns]}``; empty cells stay NaN and the pipeline imputes them, as in the
    original. Numeric columns of a clean file are returned unchanged.
    """
    work = frame.copy()
    bad: dict[Any, list[str]] = {}
    for column in NUMERIC_COLUMNS:
        raw = work[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        blank = raw.isna() | (raw.astype(str).str.strip() == "")
        for idx in work.index[numeric.isna() & ~blank]:
            bad.setdefault(idx, []).append(column)
        work[column] = numeric
    return work, bad


def invalid_assigned_mask(frame: pd.DataFrame) -> np.ndarray:
    """True for the rows whose assigned raw material is missing, not numeric or <= 0."""
    assigned = pd.to_numeric(frame[TARGET_DENOMINATOR], errors="coerce").to_numpy(dtype=float)
    return ~(assigned > 0.0)


def estimate_kg(bundle: dict, data: pd.DataFrame) -> np.ndarray:
    """Estimated surplus in kg per row, exactly as ``predictor.run_inference`` computes it."""
    features = data[bundle["predictor_columns"]]
    raw_prediction = np.maximum(0.0, bundle["regressor"].predict(features))
    if bundle.get("prediction_mode") == PREDICTION_MODE:
        denominator_column = bundle.get("target_denominator", TARGET_DENOMINATOR)
        return raw_prediction * data[denominator_column].to_numpy(dtype=float)
    return raw_prediction


def predict_frame(bundle: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Original ``run_inference`` output for ``data`` plus a ``row`` column (its index label).

    ``format_output`` identifies each order by ``id_orden`` (or by the frame index when there is
    none) and sorts by date and daily rank, so the row a prediction belongs to is carried through
    ``id_orden`` and the real identifier is restored afterwards. The values are unchanged.
    """
    work = data.copy()
    has_id = ID_COLUMN in data.columns
    work[ID_COLUMN] = data.index.astype(str)
    result = format_output(
        work,
        estimated_kg=estimate_kg(bundle, data),
        alert_config=bundle.get("alert"),
        review_config=bundle.get("review"),
    )
    rows = result[ID_COLUMN].astype(int)
    result.insert(0, ROW_COLUMN, rows.to_numpy())
    if has_id:
        result[ID_COLUMN] = data.loc[rows, ID_COLUMN].astype(str).to_numpy()
    return result


def _json_value(value: Any) -> Any:
    """Plain Python value for the JSON response (numpy scalars unwrapped, NaN → None)."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def records(result: pd.DataFrame, data: pd.DataFrame) -> list[dict[str, Any]]:
    """One dict per prediction (row order of ``result``), with the XAI feature values."""
    out = []
    for _, item in result.iterrows():
        record = {key: _json_value(val) for key, val in item.items()}
        source = data.loc[int(item[ROW_COLUMN])]
        record["xai_feature_values"] = xai_feature_values(source, NUMERIC_COLUMNS) or None
        out.append(record)
    return out


def predict_batch_frame(
    bundle: dict, data: pd.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Predict every valid order of ``data``; return (predictions, error rows).

    Orders that cannot be estimated are reported as error rows and left out of the daily
    ranking: a non-numeric value in a numeric predictor, or no positive
    ``cantidad_mp_asignada_kg`` (the surplus is a fraction of it). If no order is valid the whole
    request fails: ``SurplusInputContractError`` when some row has non-numeric values,
    ``NonPositiveAssignedRawMaterialError`` otherwise.
    """
    check_columns(data)
    data, non_numeric = coerce_numeric(normalize_dates(data))
    non_positive = invalid_assigned_mask(data)
    errors = []
    for position, idx in enumerate(data.index):
        if idx in non_numeric:
            message = f"Valor no numérico en {', '.join(non_numeric[idx])}."
        elif non_positive[position]:
            message = NON_POSITIVE_MESSAGE
        else:
            continue
        errors.append({
            ROW_COLUMN: int(idx),
            ID_COLUMN: _json_value(data.at[idx, ID_COLUMN]) if ID_COLUMN in data.columns else None,
            "error": message,
        })
    invalid = data.index.isin(list(non_numeric)) | non_positive
    valid = data.loc[~invalid]
    if valid.empty:
        if non_numeric:
            raise SurplusInputContractError(
                "Ninguna orden se puede predecir: "
                + " ".join(f"fila {e[ROW_COLUMN]}: {e['error']}" for e in errors[:5])
            )
        raise NonPositiveAssignedRawMaterialError(
            f"Ninguna orden tiene una cantidad_mp_asignada_kg válida. {NON_POSITIVE_MESSAGE}"
        )
    return records(predict_frame(bundle, valid), valid), errors


def predict_one(bundle: dict, features: dict[str, Any]) -> dict[str, Any]:
    """Predict one order (a one-order day: rango_dia=1, revisar=supera_umbral, manifest KI-05)."""
    row = {col: features.get(col) for col in PREDICTOR_COLUMNS}
    if isinstance(row[DATE_COLUMN], date):
        # The request DTO parses the date; the original reads it from CSV as "YYYY-MM-DD".
        row[DATE_COLUMN] = row[DATE_COLUMN].strftime("%Y-%m-%d")
    else:
        row[DATE_COLUMN] = _calendar_date(row[DATE_COLUMN])
    if features.get(ID_COLUMN) is not None:
        row[ID_COLUMN] = str(features[ID_COLUMN])
    data = pd.DataFrame([row])
    if invalid_assigned_mask(data).any():
        raise NonPositiveAssignedRawMaterialError(NON_POSITIVE_MESSAGE)
    record = records(predict_frame(bundle, data), data)[0]
    record.pop(ROW_COLUMN, None)
    record.pop(AUDIT_COLUMN, None)
    if ID_COLUMN not in row:
        record[ID_COLUMN] = None
    return record
