"""ml22 — raw milk price forecast (milk_v15): sources, features, inference and training.

The golden tests run against the delivered artifact (artifacts/ml22_dairy_raw_milk_price_forecast,
skipped when it is not available locally): the memoria's Tabla 18 (as_of 2026-10-05) and the
reconstruction of the artifact's reduced_dataset.csv from the bundled sources. The rest uses the
synthetic sources of tests/unit/ml22_sources.py.
"""
# pylint: disable=protected-access,redefined-outer-name
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.plugins.ml22_dairy_raw_milk_price_forecast import (
    features,
    inference,
    model_loader,
    sources,
    training,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    ARTIFACT_FOLDER_NAME,
    HORIZONS,
    REDUCED_DATASET_FILENAME,
    TARGET_COL,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import (
    InsufficientHistoryError,
    SourceDataError,
)
from tests.unit.ml22_sources import write_sources, zip_dir

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / ARTIFACT_FOLDER_NAME
needs_artifact = pytest.mark.skipif(
    not (ARTIFACT_DIR / "fold_models").exists(),
    reason="artifacts/ml22_dairy_raw_milk_price_forecast not available locally (it lives in S3)",
)
# memoria Tabla 18: inference with --as-of 2026-10-05 on the delivered artifact.
TABLA_18 = {
    "4w": ("2026-10-31", "2026-08", 45.15),
    "12w": ("2026-12-26", "2026-10", 45.03),
    "26w": ("2027-04-03", "2027-02", 43.23),
}


@pytest.fixture(scope="module")
def delivered_plugin():
    """The real plugin loaded on the delivered artifact (v0)."""
    if not (ARTIFACT_DIR / "fold_models").exists():
        pytest.skip("artifacts/ml22_dairy_raw_milk_price_forecast not available locally")
    # pylint: disable-next=import-outside-toplevel
    from app.plugins.ml22_dairy_raw_milk_price_forecast.plugin import (
        Ml22DairyRawMilkPriceForecastPlugin,
    )
    plugin = Ml22DairyRawMilkPriceForecastPlugin()
    plugin.load()
    return plugin


@pytest.fixture
def synthetic_dir(tmp_path):
    """Synthetic canonical sources 2004-01 .. 2013-06 (+ status with one provisional month)."""
    return write_sources(tmp_path / "src", provisional=["2013-04-01"])


# ── sources ────────────────────────────────────────────────────────────────────

def test_sources_are_found_in_any_zip_subfolder(tmp_path, synthetic_dir):
    """A ZIP with the files in a sub-folder is read like the directory itself."""
    zipped = zip_dir(synthetic_dir, tmp_path / "fuentes.zip")
    with sources.opened_sources(str(zipped)) as from_zip:
        with sources.opened_sources(str(synthetic_dir)) as from_dir:
            pd.testing.assert_frame_equal(from_zip.milk, from_dir.milk)
            pd.testing.assert_frame_equal(from_zip.dairy, from_dir.dairy)
            assert from_zip.provisional_months == {pd.Timestamp("2013-04-01")}
            assert list(from_zip.dairy.columns) == ["fecha", "dairy_smp", "dairy_butter"]


def test_missing_or_duplicated_source_files_are_rejected(tmp_path):
    """A missing canonical file, or one present twice, raises SourceDataError (a 422/400)."""
    missing = write_sources(tmp_path / "missing", skip=("US_Corn-Futures.csv",))
    with pytest.raises(SourceDataError, match="US_Corn-Futures.csv"):
        with sources.opened_sources(str(missing)):
            pass
    dup = write_sources(tmp_path / "dup")
    write_sources(dup / "copia")
    with pytest.raises(SourceDataError, match="repetidos"):
        with sources.opened_sources(str(dup)):
            pass


def test_non_canonical_milk_file_is_rejected(tmp_path, synthetic_dir):
    """Milk prices with ISO dates are not the ingest format: SourceDataError, not a crash."""
    path = synthetic_dir / "milk_prices.csv"
    path.write_text("date;price\n2013-01-01;30.1\n", encoding="utf-8")
    with pytest.raises(SourceDataError, match="dd.mm.yyyy"):
        sources.read_milk_monthly(path)
    _ = tmp_path


def test_weekly_base_uses_the_published_milk_price(synthetic_dir):
    """Saturday calendar; month M is used from day 1 of M+2; the calendar stops at as_of."""
    with sources.opened_sources(str(synthetic_dir)) as srcs:
        base = sources.build_base_dataframe(srcs, as_of=pd.Timestamp("2010-03-10"))
        milk = srcs.milk.set_index("month")["price"]
    assert (base["fecha"].dt.dayofweek == 5).all()
    assert base["fecha"].iloc[0] == pd.Timestamp("2006-01-21")
    assert base["fecha"].iloc[-1] == pd.Timestamp("2010-03-06")
    row = base.set_index("fecha").loc[pd.Timestamp("2010-03-06")]
    assert row["milk_price"] == milk[pd.Timestamp("2010-01-01")]   # January, published in March
    row = base.set_index("fecha").loc[pd.Timestamp("2010-02-27")]
    assert row["milk_price"] == milk[pd.Timestamp("2009-12-01")]


def test_calendar_never_runs_past_the_last_observation(synthetic_dir):
    """A late cut-off stops at the last Saturday within 10 days of the last dairy/futures value
    (dairy ends on Sunday 2013-06-30 → 2013-07-06), never at a future week."""
    with sources.opened_sources(str(synthetic_dir)) as srcs:
        base = sources.build_base_dataframe(srcs, as_of=pd.Timestamp("2030-01-01"))
    assert base["fecha"].iloc[-1] == pd.Timestamp("2013-07-06")
    assert not base.isna().any().any()


# ── features ───────────────────────────────────────────────────────────────────

def test_published_month_is_two_months_back():
    """The price published in week t is that of month(t) - 2."""
    assert features.published_month(pd.Timestamp("2026-10-31")) == pd.Timestamp("2026-08-01")
    assert features.published_month(pd.Timestamp("2027-01-02")) == pd.Timestamp("2026-11-01")


def test_training_dataset_has_the_47_features_of_the_model(synthetic_dir):
    """5 base variables -> 45 features + n_extreme/max_abs_z over the two dairy z-scores."""
    with sources.opened_sources(str(synthetic_dir)) as srcs:
        base = sources.build_base_dataframe(srcs, as_of=pd.Timestamp("2013-06-30"))
    reduced, feat_cols, z_cols, dropped = features.build_training_dataset(base)
    assert len(feat_cols) == 47 and dropped == []
    assert z_cols == ["dairy_smp_z", "dairy_butter_z"]
    assert feat_cols[:4] == ["dairy_smp", "dairy_butter", "fut_corn_close", "fut_brent_close"]
    assert feat_cols[-2:] == ["n_extreme", "max_abs_z"]
    assert not reduced[feat_cols + [TARGET_COL]].isna().any().any()


# ── golden: delivered artifact ─────────────────────────────────────────────────

@needs_artifact
def test_inline_reproduces_tabla_18(delivered_plugin):
    """as_of 2026-10-05 reproduces the memoria's Tabla 18 (week 2026-10-03, 45.05 €/100 L)."""
    out = delivered_plugin.predict_inline(features={"as_of": "2026-10-05"})
    assert out.n_predictions == 3
    for row in out.predictions:
        fecha_objetivo, mes_objetivo, prediccion = TABLA_18[row["horizonte"]]
        assert row["fecha_referencia"] == "2026-10-03"
        assert row["precio_publicado_actual"] == 45.05 and row["mes_precio_actual"] == "2026-08"
        assert row["fecha_objetivo"] == fecha_objetivo and row["mes_objetivo"] == mes_objetivo
        assert row["prediccion"] == pytest.approx(prediccion, abs=0.005)
        assert row["dato_provisional_en_entrada"] is True        # 2026-08 is provisional
    assert any("provisional" in w for w in out.warnings)


@needs_artifact
def test_inline_horizon_filter(delivered_plugin):
    """horizons restricts the rows; the values do not depend on the filter."""
    out = delivered_plugin.predict_inline(features={"as_of": "2026-10-05", "horizons": ["26w"]})
    assert [r["horizonte"] for r in out.predictions] == ["26w"]
    assert out.predictions[0]["prediccion"] == pytest.approx(43.23, abs=0.005)


@needs_artifact
def test_batch_on_the_bundled_sources_predicts_tabla_18_with_stale_warnings(
    tmp_path, delivered_plugin,
):
    """Batch (cut-off today) on the delivered sources starts from the same last complete week,
    so it predicts Tabla 18 again, and flags every source as out of date."""
    zipped = zip_dir(ARTIFACT_DIR / "data", tmp_path / "data.zip")
    out = delivered_plugin.predict_batch(data_path=str(zipped))
    preds = {r["horizonte"]: r["prediccion"] for r in out.predictions}
    assert preds == pytest.approx({h: v[2] for h, v in TABLA_18.items()}, abs=0.005)
    if pd.Timestamp.today() > pd.Timestamp("2026-11-01"):
        assert all(s["desactualizada"] for s in out.source_status)
        assert any("desactualizadas" in w for w in out.warnings)


@needs_artifact
def test_rebuilt_dataset_matches_the_artifact(delivered_plugin):
    """The bundled sources rebuild reduced_dataset.csv (1081 x 49) exactly, as --self-check [1]."""
    bundle = delivered_plugin._bundle
    saved = pd.read_csv(ARTIFACT_DIR / REDUCED_DATASET_FILENAME, parse_dates=["fecha"])
    base = sources.build_base_dataframe(bundle["sources"], as_of=saved["fecha"].max())
    cols = list(bundle["reducer"]["feat_cols_base"]) + [TARGET_COL]
    for rebuilt in (features.build_reduced(base, bundle["reducer"]),
                    features.build_training_dataset(base)[0]):
        assert rebuilt.shape == saved.shape == (1081, 49)
        assert list(rebuilt.columns) == list(saved.columns)
        assert np.abs(rebuilt[cols].values - saved[cols].values).max() < 1e-6


@needs_artifact
def test_cut_off_before_the_history_is_rejected(delivered_plugin):
    """An as_of with too few complete weeks is an input error, not a crash."""
    with pytest.raises((InsufficientHistoryError, SourceDataError)):
        delivered_plugin.predict_inline(features={"as_of": "2006-02-01"})


@needs_artifact
def test_stats_reports_the_walk_forward_metrics(delivered_plugin):
    """/stats carries the AI team's walk-forward and confirmation metrics."""
    stats = delivered_plugin.stats()
    assert stats.metrics["walk_forward_8x52"]["4w"]["mae"] == 0.4601
    assert {f.name for f in stats.inputs} >= {"as_of", "horizons", "data_path"}


# ── training (synthetic sources, reduced budget) ───────────────────────────────

@pytest.fixture
def small_budget(monkeypatch):
    """2 GRU epochs and 20 trees: the tests check the pipeline, not the fit."""
    monkeypatch.setattr(training, "TRAIN_EPOCHS", 2)
    monkeypatch.setitem(training.TRAIN_XGB_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(training.TRAIN_LGBM_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(training.TRAIN_CATBOOST_PARAMS, "iterations", 20)


def test_walk_forward_fold_specs_follow_the_original_formula():
    """8 folds x 52 weeks from WF_MIN_TRAIN=300, hw purge gap; final = one fold, no holdout."""
    specs = training.fold_specs(1077, 4, "walkforward")
    step = (1077 - 52 - 4 - 300) // 8
    assert len(specs) == 8 and step == 90
    assert specs[0] == (300, 304, 356) and specs[-1] == (300 + 7 * step, 934, 986)
    assert training.fold_specs(1077, 4, "final") == [(1077, 1077, 1077)]


def test_training_needs_300_weeks_per_horizon(synthetic_dir, tmp_path):
    """Fewer than WF_MIN_TRAIN weeks with an observed 26-week target is an input error."""
    with sources.opened_sources(str(synthetic_dir)) as srcs:
        with pytest.raises(InsufficientHistoryError, match="semanas con objetivo observado"):
            training.train_milk_model(srcs, tmp_path / "out", pd.Timestamp("2012-01-01"))


# pylint: disable-next=too-many-locals  # two runs compared end to end
def test_training_writes_a_loadable_reproducible_bundle(synthetic_dir, tmp_path, small_budget):
    """The final scheme writes the delivered layout; it loads and predicts, and a second run with
    the same data gives the same forecast (local seeds)."""
    _ = small_budget
    tf_loaded_before = "tensorflow" in sys.modules   # other plugins' tests may import it
    as_of = pd.Timestamp("2013-06-30")
    outputs = []
    for run in ("a", "b"):
        out = tmp_path / run
        with sources.opened_sources(str(synthetic_dir)) as srcs:
            result = training.train_milk_model(srcs, out, as_of)
            training.write_bundle(out, result, srcs, data_path=str(synthetic_dir))
        bundle = model_loader.load_bundle_from_dir(out, label=run)
        rows, _status, _warnings = inference.run_inference(bundle, bundle["sources"], as_of=as_of)
        outputs.append([r["prediccion"] for r in rows])

    assert [f.horizon for f in result.folds] == list(HORIZONS)
    assert all(f.n_holdout == 0 and f.drnn_enabled for f in result.folds)
    assert set(result.folds[0].weights) == {"drnn", "xgb", "lgbm", "catboost"}
    assert sum(result.folds[0].weights.values()) == pytest.approx(1.0)
    meta = json.loads((tmp_path / "a/fold_models/4w/fold_1/metadata.json").read_text())
    assert meta["holdout_idx"] == [] and len(meta["feature_columns"]) == 47
    status = json.loads((tmp_path / "a/data/milk_prices_status.json").read_text())
    assert status["provisional_months"] == ["2013-04-01"]
    assert outputs[0] == outputs[1]
    # Saving the .keras files must not pull TensorFlow into the server process (drnn.py).
    assert tf_loaded_before or "tensorflow" not in sys.modules
