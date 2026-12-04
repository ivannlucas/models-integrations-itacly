"""ml22: /train publishes the retrained horizons with their source files as the new base.

The DRNN + GBM training itself is replaced by a stub that writes the fold layout (the real
pipeline runs in test_ml22_dairy_raw_milk_price_forecast.py and test_base_reload_per_model.py):
these tests cover what /train decides and publishes — sources, status file, as_of, MLflow run,
errors.
"""
# pylint: disable=protected-access
import json
from unittest.mock import MagicMock

import pandas as pd
import pytest

from app.plugins.ml22_dairy_raw_milk_price_forecast import mlflow_utils, training
from app.plugins.ml22_dairy_raw_milk_price_forecast import plugin as plugin_mod
from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    ARTIFACT_FOLDER_NAME,
    HORIZONS,
    MILK_STATUS_FILENAME,
    REDUCER_FILENAME,
    SOURCE_FILENAMES,
    data_file,
    fold_file,
)
from app.plugins.ml22_dairy_raw_milk_price_forecast.exceptions import SourceDataError
from tests.unit.ml22_sources import write_sources, zip_dir


@pytest.fixture(name="fake_training")
def fixture_fake_training(monkeypatch):
    """Record the call; build the real training dataset but write marker fold files only."""
    calls = {}

    def fake(srcs, out_dir, as_of, scheme="final", horizons=None):
        _ = horizons
        calls.update(as_of=as_of, scheme=scheme, files=sorted(srcs.files))
        reduced, feat_cols, z_cols, dropped = training.prepare_dataset(srcs, as_of)
        result = training.TrainResult(reduced=reduced, feat_cols=feat_cols, z_cols=z_cols,
                                      dropped_cols=dropped, as_of=as_of, scheme=scheme,
                                      training_time_s=1.0)
        for hzn in HORIZONS:
            path = out_dir / fold_file(hzn, "metadata.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
            result.folds.append(training.FoldResult(
                horizon=hzn, fold=1, seed=42, weights={"xgb": 1.0}, drnn_enabled=False,
                drnn_epochs=None, n_train_sub=300, n_val_internal=75, n_holdout=0,
                trained_until="2013-01-05",
                val_internal={"xgb": 0.5, "ensemble": 0.5, "naive": 0.6},
            ))
        return result

    monkeypatch.setattr(training, "train_milk_model", fake)
    return calls


@pytest.fixture(name="instance")
def fixture_instance():
    """ml22 plugin with a stub served bundle (train() must not use it)."""
    plugin = plugin_mod.Ml22DairyRawMilkPriceForecastPlugin()
    plugin._bundle = {"marker": "base"}
    return plugin


def _v(root, n):
    return root / ARTIFACT_FOLDER_NAME / "versions" / f"v{n}"


def test_declares_its_base_folder():
    """The plugin declares its artifact folder as BASE_ARTIFACT_FOLDER."""
    assert (plugin_mod.Ml22DairyRawMilkPriceForecastPlugin.BASE_ARTIFACT_FOLDER
            == ARTIFACT_FOLDER_NAME)


def test_load_for_training_loads_nothing(monkeypatch):
    """train() never uses the served bundle, so the training process does not load it."""
    loader = MagicMock()
    monkeypatch.setattr(plugin_mod.model_loader, "load_model_bundle", loader)
    plugin = plugin_mod.Ml22DairyRawMilkPriceForecastPlugin()
    plugin.load_for_training(data_path="x.zip", as_of=None)
    loader.assert_not_called()


def test_train_publishes_the_folds_and_the_sources(
    instance, fake_training, tmp_path, isolated_base_store,
):
    """A ZIP of sources is trained with and published as v1 together with the folds; the
    response reports the dataset and the published version."""
    src = write_sources(tmp_path / "src", provisional=["2013-04-01"])
    resp = instance.train(data_path=str(zip_dir(src, tmp_path / "fuentes.zip")),
                          as_of="2013-06-30")
    assert fake_training["as_of"] == pd.Timestamp("2013-06-30")
    assert fake_training["scheme"] == "final"
    assert resp.base_version.version == "v1" and resp.upload_warning is None
    assert resp.as_of == "2013-06-30" and resp.first_week == "2006-01-21"
    assert resp.h26w.val_internal_mae_persistence == 0.6

    v1 = _v(isolated_base_store, 1)
    assert (v1 / REDUCER_FILENAME).exists()
    assert all((v1 / fold_file(h, "metadata.json")).exists() for h in HORIZONS)
    for name in SOURCE_FILENAMES:
        assert (v1 / data_file(name)).read_bytes() == (src / name).read_bytes()
    status = json.loads((v1 / data_file(MILK_STATUS_FILENAME)).read_text(encoding="utf-8"))
    assert status["provisional_months"] == ["2013-04-01"]
    assert instance._bundle == {"marker": "base"}      # the served instance is not touched


def test_without_status_file_the_parent_status_is_not_inherited(
    instance, fake_training, tmp_path, isolated_base_store,
):
    """Sources without milk_prices_status.json publish an empty provisional list instead of
    inheriting the previous version's provisional months."""
    _ = fake_training
    instance.train(data_path=str(write_sources(tmp_path / "a", provisional=["2013-04-01"])),
                   as_of="2013-06-30")
    instance.train(data_path=str(write_sources(tmp_path / "b")), as_of="2013-06-30")
    status = json.loads((_v(isolated_base_store, 2) / data_file(MILK_STATUS_FILENAME))
                        .read_text(encoding="utf-8"))
    assert status["provisional_months"] == []


def test_invalid_sources_are_rejected_before_training_or_publishing(
    instance, fake_training, tmp_path, isolated_base_store,
):
    """Missing source files are a ValueError (→ 400) and nothing is published."""
    src = write_sources(tmp_path / "src", skip=("Brent_Oil-Futures.csv",))
    with pytest.raises(SourceDataError, match="Brent_Oil-Futures.csv"):
        instance.train(data_path=str(src))
    assert not fake_training
    assert not (isolated_base_store / ARTIFACT_FOLDER_NAME / "versions").exists()


@pytest.mark.usefixtures("fake_training")
def test_with_run_uploads_and_failure_is_a_warning(instance, tmp_path, monkeypatch):
    """With a run the bundle is uploaded to MLflow; an upload failure is only a warning."""
    src = str(write_sources(tmp_path / "src"))
    tracker = MagicMock()
    monkeypatch.setattr(mlflow_utils, "BaseMLflowTracker", MagicMock(return_value=tracker))
    resp = instance.train(data_path=src, mlflow_run_id="run-1", as_of="2013-06-30")
    assert tracker.upload_artifacts.call_args.kwargs["artifact_path"] == "model"
    assert tracker.log_params.call_args.args[0]["eval_scheme"] == "final"
    assert resp.base_version.mlflow_run_id == "run-1"

    tracker.upload_artifacts.side_effect = ConnectionError("mlflow caído")
    resp = instance.train(data_path=src, mlflow_run_id="run-2", as_of="2013-06-30")
    assert "mlflow caído" in resp.upload_warning and resp.base_version.version == "v2"
