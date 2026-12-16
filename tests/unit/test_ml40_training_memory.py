"""ml40 retraining memory: same results as the original procedure, without its frame copies.

The full delivered refrigeration dataset (~1.5 M rows) took the training child to ~7.5 GiB and
the 2Gi pod was OOMKilled. These tests pin that the leaner code still trains exactly what the
original did, that feature engineering never modifies its input, and that /train reads only
what it needs (a CSV with both subsystems is rejected from its header).
"""
# pylint: disable=redefined-outer-name,protected-access  # pytest fixtures, private trainer
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from app.domain.services.exceptions import UnknownDiagnosisSystemError
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis import (
    plugin as plugin_module,
    preprocessing,
    training,
)
from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis.constants import (
    CYCLE_COLUMNS,
    MODEL_PARAMS,
    RAW_INPUT_COLUMNS,
    REFRIGERACION_BINARY_COLS,
    TARGET_COLUMN,
)


# ── Reference: the original train_refrigeration, as it was before the memory fix ────────────

def _original_split_by_run(df, target):
    run_labels = df.groupby("run_id")[target].first()
    train_runs, test_runs = train_test_split(
        run_labels.index, test_size=0.2, random_state=42, stratify=run_labels,
    )
    return df[df["run_id"].isin(train_runs)].copy(), df[df["run_id"].isin(test_runs)].copy()


def _original_sample_weights(df, target_col="fault_numeric"):
    classes = np.unique(df[target_col])
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=df[target_col])
    weights = df[target_col].map(dict(zip(classes, class_weights))).values.copy()
    p_dis_threshold = df["mean_P_dis_bar"].quantile(0.90)
    early_error_threshold = df["early_P_dis_error"].quantile(0.90)
    weights *= np.where(df["early_P_dis_error"] > early_error_threshold, 1.5, 1.0)
    weights *= np.where(df["mean_P_dis_bar"] > p_dis_threshold, 1.2, 1.0)
    return weights


def _original_train_refrigeration(df):
    df = df.copy()
    df["fault_numeric"] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df.dropna(subset=["fault_numeric"]).copy()
    df["fault_numeric"] = df["fault_numeric"].astype(int)
    train_df, test_df = _original_split_by_run(df, "fault_numeric")
    drop_cols = ["fault_numeric", "fault", "run_id", "fault_id", "time_min",
                 "T_cond_sat", "T_cab_meas", "P_suc_bar"]
    x_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    y_train = train_df["fault_numeric"]
    sample_weights = _original_sample_weights(train_df)
    numerical_cols = [c for c in x_train.columns if c not in REFRIGERACION_BINARY_COLS]
    scaler = StandardScaler()
    x_train_scaled = x_train.copy()
    x_train_scaled[numerical_cols] = scaler.fit_transform(x_train[numerical_cols])
    model = RandomForestClassifier(**MODEL_PARAMS["refrigeracion"])
    model.fit(x_train_scaled, y_train, sample_weight=sample_weights)
    stats = {"mean": x_train.mean().to_dict(), "std": x_train.std().to_dict()}
    return model, scaler, test_df, stats


def _engineered_refrigeration_frame(n_runs=40, rows=30, seed=0):
    """Synthetic engineered frame: 4 classes, the columns train_refrigeration reads or drops,
    binary columns, an int64 sensor column and one unlabelled row."""
    rng = np.random.default_rng(seed)
    n = n_runs * rows
    run_id = np.repeat(np.arange(n_runs), rows)
    label = run_id % 4
    df = pd.DataFrame({
        "T_amb": rng.normal(22, 2, n),
        "T_cond_sat": rng.normal(35, 3, n),
        "P_suc_bar": rng.normal(3, 0.3, n),
        "valve_open": rng.uniform(0, 1, n),
        "time_min": np.tile(np.arange(rows), n_runs),
        "run_id": run_id,
        "fault": np.array(["A", "B", "C", "D"])[label],
        "fault_id": label.astype(object),
        "door_open": rng.integers(0, 2, n).astype(float),
        "defrost_on": rng.integers(0, 2, n).astype(float),
        "N_comp_Hz": rng.integers(40, 90, n),  # int64 sensor: scaled values must become float
        "T_cab_meas": rng.normal(2, 1, n),
        "P_dis_error": rng.normal(0, 1, n) + label,
        "EEI": rng.normal(5, 1, n) - label,
        "early_P_dis_error": np.repeat(rng.normal(0, 1, n_runs), rows),
        "mean_P_dis_bar": np.repeat(rng.normal(9, 1, n_runs), rows),
    })
    df.loc[5, "fault_id"] = "desconocido"  # dropped by to_numeric + dropna, as the original
    return df


def _assert_same_forest(a, b):
    assert list(a.feature_names_in_) == list(b.feature_names_in_)
    assert len(a.estimators_) == len(b.estimators_)
    for ta, tb in zip(a.estimators_, b.estimators_):
        for attr in ("feature", "threshold", "value", "children_left", "children_right"):
            np.testing.assert_array_equal(getattr(ta.tree_, attr), getattr(tb.tree_, attr))


@pytest.fixture
def few_trees(monkeypatch):
    """5 trees per forest: the tests compare procedures, not the delivered model size."""
    for system in ("refrigeracion", "aireado"):
        monkeypatch.setitem(MODEL_PARAMS, system, {**MODEL_PARAMS[system], "n_estimators": 5})


@pytest.mark.usefixtures("few_trees")
def test_train_refrigeration_matches_the_original_procedure():
    """Same forest, scaler, drift stats and test rows as the original copy-heavy code."""
    df = _engineered_refrigeration_frame()
    before = df.copy()

    model, scaler, test_df, stats = training._train_refrigeration(df)
    ref_model, ref_scaler, ref_test_df, ref_stats = _original_train_refrigeration(df)

    _assert_same_forest(model, ref_model)
    for attr in ("mean_", "var_", "scale_"):
        np.testing.assert_array_equal(getattr(scaler, attr), getattr(ref_scaler, attr))
    assert list(scaler.feature_names_in_) == list(ref_scaler.feature_names_in_)
    assert stats == ref_stats
    pd.testing.assert_frame_equal(test_df, ref_test_df)
    pd.testing.assert_frame_equal(df, before)  # the caller's frame is never modified


def test_refrigeration_feature_engineering_leaves_its_input_untouched():
    """Without the original's defensive deep copies the input must still be left as it was."""
    rng = np.random.default_rng(1)
    rows = 130
    raw = pd.DataFrame({c: rng.normal(5, 1, 2 * rows) for c in RAW_INPUT_COLUMNS["refrigeracion"]})
    raw["run_id"] = np.repeat([1, 0], rows)
    raw["time_min"] = np.tile(np.arange(rows)[::-1], 2)  # unsorted on purpose
    raw[TARGET_COLUMN] = 0
    before = raw.copy()

    engineered = preprocessing.apply_feature_engineering(raw, "refrigeracion")

    pd.testing.assert_frame_equal(raw, before)
    assert {"Pdis_instability_20", "early_P_dis_error", "mean_P_dis_bar"} <= set(engineered.columns)
    assert len(engineered) > 0


# ── plugin.train(): what the training child loads and reads ───────────────────────────────

@pytest.fixture
def training_plugin(monkeypatch, tmp_path):
    """The plugin as process_executor's child builds it, with MLflow replaced by a folder."""
    plugin = plugin_module.Ml40MeatRefrigerationAerationFaultDiagnosisPlugin()
    try:
        plugin.load_for_training(data_path="unused", mlflow_run_id="run")
    except Exception as exc:  # pylint: disable=broad-exception-caught  # no artifacts here
        pytest.skip(f"ml40 thresholds not available: {exc}")

    class _Tracker:
        def log_params(self, params):
            """MLflow params are not under test."""

        def log_metrics(self, metrics):
            """MLflow metrics are not under test."""

    monkeypatch.setattr(plugin_module, "require_train_tracker", lambda run_id: _Tracker())
    monkeypatch.setattr(
        plugin_module, "upload_model_to_mlflow",
        lambda tracker, write, prefix="": write(str(tmp_path)),
    )
    return plugin


def test_load_for_training_loads_the_thresholds_only(training_plugin):
    """The child does not load the served forests: train() builds new ones."""
    assert training_plugin.is_loaded()
    bundles = training_plugin._bundles
    for system in ("refrigeracion", "aireado"):
        assert set(bundles[system]) == {"thresholds"}
        assert bundles[system]["thresholds"]


def _aireado_csv(path, extra=False, n_runs=20, rows=70):
    rng = np.random.default_rng(2)
    n = n_runs * rows
    df = pd.DataFrame({c: rng.normal(20, 3, n) for c in RAW_INPUT_COLUMNS["aireado"]})
    df["run_id"] = np.repeat(np.arange(n_runs), rows)
    df["time_min"] = np.tile(np.arange(rows), n_runs)
    df[TARGET_COLUMN] = df["run_id"] % 4
    if extra:
        df["nota_operario"] = "sin incidencias"  # any other column of the file
        df["lectura_extra"] = rng.normal(0, 1, n)
    df.to_csv(path, index=False)
    return path


@pytest.mark.usefixtures("few_trees")
def test_train_ignores_columns_outside_the_contract(training_plugin, tmp_path):
    """Extra columns of the CSV neither reach the features nor change the trained model."""
    plain = training_plugin.train(
        data_path=str(_aireado_csv(tmp_path / "plain.csv")), mlflow_run_id="run"
    )
    plain_model = joblib.load(tmp_path / "aireado_model.pkl")
    extra = training_plugin.train(
        data_path=str(_aireado_csv(tmp_path / "extra.csv", extra=True)), mlflow_run_id="run"
    )
    extra_model = joblib.load(tmp_path / "aireado_model.pkl")

    assert plain.system == extra.system == "aireado"
    assert "lectura_extra" not in extra_model.feature_names_in_
    _assert_same_forest(plain_model, extra_model)


def test_train_rejects_a_csv_with_both_subsystems_from_its_header(
    training_plugin, tmp_path, monkeypatch
):
    """A mixed CSV (like the delivered train_combined) fails before its rows are loaded."""
    columns = CYCLE_COLUMNS + [TARGET_COLUMN] + sorted(
        set(RAW_INPUT_COLUMNS["refrigeracion"]) | set(RAW_INPUT_COLUMNS["aireado"])
    )
    path = tmp_path / "combined.csv"
    pd.DataFrame([[0.0] * len(columns)], columns=columns).to_csv(path, index=False)

    reads = []
    real_read_csv = pd.read_csv

    def spy(*args, **kwargs):
        reads.append(kwargs)
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(plugin_module.pd, "read_csv", spy)
    with pytest.raises(UnknownDiagnosisSystemError, match="ambos subsistemas"):
        training_plugin.train(data_path=str(path), mlflow_run_id="run")
    assert reads == [{"nrows": 0}]
