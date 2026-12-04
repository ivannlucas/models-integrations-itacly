"""Inference for ml22 — port of scripts/infer_v15_milk_price.py and
src/inference/predict.py::predict_delta_at_indices.

For each horizon the fold trained with the most recent data predicts the change of the published
milk price from the last week with every source available on the cut-off date; the forecast is
``current published price + ensemble delta``. The output rows keep the original's columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    HORIZONS,
    MAX_AGE_DAYS,
    TARGET_COL,
    TRAIN_EMBEDDING_PCA,
    VALIDATION,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import InsufficientHistoryError
from app.plugins.ml22_dairy_raw_milk_price_forecast.features import (
    build_reduced,
    clip_bounds,
    published_month,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.sources import (
    Sources,
    build_base_dataframe,
    default_as_of,
)


def predict_delta_at_indices(fold: dict, reduced: pd.DataFrame, feat_cols: list[str],
                             indices, seq_len: int) -> np.ndarray:
    """Ensemble delta (price change) at each index, exactly as in training.

    The scaler applies only to the GRU sequences (rows i-seq_len .. i-1); the GBMs use the
    unscaled features plus the 4 PCs of the GRU embedding; the components are combined with the
    saved inverse-MAE weights.
    """
    x_scaled = fold["scaler"].transform(reduced[feat_cols])
    base_vals = reduced[feat_cols].values.astype(np.float32)
    indices = np.asarray(indices)
    x_seq = np.array([x_scaled[i - seq_len:i] for i in indices], np.float32)

    level0 = {}
    emb_pca = np.zeros((len(indices), TRAIN_EMBEDDING_PCA), np.float32)
    if fold["drnn_enabled"] and fold["model"] is not None:
        preds = fold["model"].predict(x_seq, verbose=0)
        emb = fold["encoder"].predict(x_seq, verbose=0)
        level0["drnn"] = np.asarray(preds[0])[:, 0]
        if fold["pca_e"] is not None:
            emb_pca = fold["pca_e"].transform(np.asarray(emb))

    x_hybrid = np.column_stack([base_vals[indices], emb_pca])
    level0["xgb"] = fold["xgb"].predict(x_hybrid)
    level0["lgbm"] = fold["lgbm"].predict(x_hybrid)
    if fold["catboost"] is not None:
        level0["catboost"] = fold["catboost"].predict(x_hybrid)

    weights = fold["weights"]
    ens_delta = sum(weights[k] * level0[k] for k in weights if k in level0)
    return np.asarray(ens_delta, np.float32)


def train_end_date(reduced: pd.DataFrame, fold: dict) -> pd.Timestamp:
    """entrenado_hasta: first week + max(val_internal_idx) weeks (as in the original)."""
    return reduced["fecha"].iloc[0] + pd.Timedelta(weeks=max(fold["meta"]["val_internal_idx"]))


# ── source status (infer_v15_milk_price.source_status) ─────────────────────────────────────────

def source_status(srcs: Sources, as_of: pd.Timestamp) -> list[dict]:
    """Last value of each source available on the cut-off date and how far behind it is."""
    rows = []
    expected = published_month(as_of)
    months = srcs.milk["month"]
    last_month = months[months <= expected].max()
    lag_months = (expected.year - last_month.year) * 12 + expected.month - last_month.month
    rows.append({
        "fuente": "Leche cruda ES (MMO, mensual)", "ultimo_dato": f"{last_month:%Y-%m}",
        "desfase": (f"{max(lag_months, 0)} mes(es) respecto al mes que debería estar publicado "
                    f"({expected:%Y-%m})"
                    + (" · PROVISIONAL" if last_month in srcs.provisional_months else "")),
        "desactualizada": bool(lag_months > 0),
    })
    dairy_dates = srcs.dairy["fecha"]
    last_dairy = dairy_dates[dairy_dates <= as_of].max()
    age = (as_of - last_dairy).days
    rows.append({"fuente": "Mantequilla y SMP (MMO, semanal)",
                 "ultimo_dato": f"{last_dairy.date()}", "desfase": f"{age} días",
                 "desactualizada": bool(age > MAX_AGE_DAYS["lacteos"])})
    for prefix, daily in srcs.futures.items():
        dates = daily["fecha"]
        last = dates[dates <= as_of].max()
        age = (as_of - last).days
        rows.append({"fuente": f"Futuros {prefix} (Investing.com, diario)",
                     "ultimo_dato": f"{last.date()}", "desfase": f"{age} días",
                     "desactualizada": bool(age > MAX_AGE_DAYS["futuros"])})
    return rows


def _warnings(stale: list[str], gap_days: int, rows: list[dict]) -> list[str]:
    """The original's ⚠️/ℹ️ console notices, as response warnings."""
    out = []
    if stale:
        out.append(f"Fuentes desactualizadas: {'; '.join(stale)}. Incorporar los datos nuevos "
                   "(scripts/ingest_v15_sources.py) antes de usar la predicción.")
    if gap_days > 7:
        out.append(f"La semana de referencia está {gap_days} días por detrás de la fecha de "
                   "corte: la predicción parte de datos de esa semana, no de la fecha de corte.")
    if any(r["dato_provisional_en_entrada"] for r in rows):
        out.append("El precio actual procede de un mes marcado como provisional: revisar tras la "
                   "próxima ingesta.")
    same = [r["horizonte"] for r in rows if r["mes_objetivo"] == r["mes_precio_actual"]]
    if same:
        out.append(f"{', '.join(same)}: en la fecha objetivo seguirá publicado el mismo mes que "
                   f"hoy ({rows[0]['mes_precio_actual']}); la predicción equivale al valor "
                   "definitivo de ese mes.")
    return out


# One row with the original's 15 output columns per horizon.
# pylint: disable-next=too-many-locals
def run_inference(bundle: dict, srcs: Sources, as_of: pd.Timestamp | None = None,
                  horizons: list[str] | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """(predictions, source_status, warnings) for the last complete week <= as_of (default today).

    One row per horizon with the original's output columns (infer_v15 run_inference).
    """
    reducer = bundle["reducer"]
    seq_len = int(reducer.get("seq_len", 12))
    feat_cols = list(reducer["feat_cols_base"])
    target = reducer.get("target_col", TARGET_COL)
    cutoff = default_as_of() if as_of is None else pd.Timestamp(as_of)

    reduced = build_reduced(build_base_dataframe(srcs, as_of=cutoff), reducer)
    if len(reduced) <= seq_len:
        raise InsufficientHistoryError(
            f"Solo hay {len(reduced)} semanas con todas las features hasta {cutoff.date()}; "
            f"la GRU necesita al menos {seq_len + 1}."
        )
    i = len(reduced) - 1
    t = reduced["fecha"].iloc[i]
    current = float(reduced[target].iloc[i])
    current_month = published_month(t)
    status = source_status(srcs, cutoff)
    stale = [s["fuente"] for s in status if s["desactualizada"]]
    gap_days = int((cutoff - t).days)

    rows = []
    for hzn in horizons or list(HORIZONS):
        fold = bundle["folds"][hzn]
        delta = float(predict_delta_at_indices(fold, clip_bounds(reduced, fold["bounds"]),
                                               feat_cols, [i], seq_len)[0])
        t_target = t + pd.Timedelta(weeks=HORIZONS[hzn])
        rows.append({
            "fecha_referencia": f"{t.date()}",
            "horizonte": hzn,
            "fecha_objetivo": f"{t_target.date()}",
            "mes_objetivo": f"{published_month(t_target):%Y-%m}",
            "precio_publicado_actual": round(current, 2),
            "mes_precio_actual": f"{current_month:%Y-%m}",
            "prediccion": round(current + delta, 2),
            "delta": round(delta, 3),
            "validacion": VALIDATION[hzn],
            "dato_provisional_en_entrada": bool(current_month in srcs.provisional_months),
            "modelo": f"{bundle['label']}/{fold['name']}",
            "entrenado_hasta": f"{train_end_date(reduced, fold).date()}",
            "fecha_corte": f"{cutoff.date()}",
            "desfase_referencia_dias": gap_days,
            "fuentes_desactualizadas": "; ".join(stale),
        })
    return rows, status, _warnings(stale, gap_days, rows)
