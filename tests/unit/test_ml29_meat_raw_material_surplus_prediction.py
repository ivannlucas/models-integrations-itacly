"""Tests for ``ml29-meat-raw-material-surplus-prediction`` (a29, ENNAP v3.1).

* Endpoint tests run against ``FakePlugin`` (conftest): they check the HTTP wiring — schemas,
  modes, status codes and domain-exception mapping — not the model.
* The plugin's own code (inference port, daily review list, refit, MLflow round trip) runs on a
  small synthetic order table with MLflow stubbed; it is not a golden case.
* The golden test runs the real plugin on the delivered artifact and is skipped when
  ``artifacts/ml29_meat_raw_material_surplus_prediction/`` is not available locally. The full
  verification against the server lives in outputs/a29/verification_report.md.
"""
from __future__ import annotations

import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from app.domain.services import mlflow_artifacts
from app.domain.services.exceptions import UserModelUnavailableError
from app.plugins.ml29_meat_raw_material_surplus_prediction import (
    inference,
    mlflow_utils,
    model_loader,
    training,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction._vendor import preprocess
from app.plugins.ml29_meat_raw_material_surplus_prediction.constants import (
    ARTIFACT_FOLDER_NAME,
    MODEL_FILENAME,
    PREDICTOR_COLUMNS,
    TARGET_KG,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.exceptions import (
    NonPositiveAssignedRawMaterialError,
    SurplusInputContractError,
)
from app.plugins.ml29_meat_raw_material_surplus_prediction.plugin import (
    Ml29MeatRawMaterialSurplusPredictionPlugin,
)

MODEL_ID = "ml29-meat-raw-material-surplus-prediction"
PREFIX = f"/models/{MODEL_ID}"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "inbox" / "a29" / "manifest.yaml"
ARTIFACT = REPO_ROOT / "artifacts" / ARTIFACT_FOLDER_NAME / MODEL_FILENAME
TEST_SPLIT = REPO_ROOT / "inbox" / "a29" / "codigo" / "data" / "splits" / "test.csv"
# Delivered predictions are reproduced exactly (Δ 0,00 kg); the API rounds to 0.01 kg. The
# wider manifest tolerance is for the verification report, not for this regression test.
GOLDEN_ABS_KG = 0.01

# Golden caso_001 (OP-006440 of the delivered test split): only used for the HTTP wiring tests.
INLINE_ORDER = {
    "id_orden": "OP-006440",
    "fecha_produccion": "2025-08-07",
    "familia_producto": "jamon_cocido",
    "tipo_materia_prima": "cerdo_magro",
    "linea_produccion": "L3_coccion",
    "turno": "manana",
    "proveedor_mp": "proveedor_E",
    "cantidad_mp_asignada_kg": 1000.0,
    "consumo_teorico_receta_kg": 957.96,
    "tamano_lote_planificado_kg": 860.0,
    "vida_util_restante_dias": 5,
    "rendimiento_historico_pct": 91.79,
    "indice_calidad_mp": 69.91,
    "porcentaje_grasa_mp": 13.99,
    "indice_cadena_frio": 77.17,
    "demanda_compatible_72h_kg": 0.0,
}


# ── HTTP wiring (FakePlugin) ──────────────────────────────────────────────────────────────


def test_health(client):
    """GET /health reports the model as loaded."""
    body = client.get(f"{PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["model"] == MODEL_ID
    assert body["loaded"] is True


def test_stats(client):
    """GET /stats returns the model name."""
    assert client.get(f"{PREFIX}/stats").json()["model_name"] == MODEL_ID


def test_predict_inline(client):
    """Inline predict with the 15 predictors returns the surplus row of the original output."""
    resp = client.post(f"{PREFIX}/predict", json={"mode": "inline", **INLINE_ORDER})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert body["id_orden"] == "OP-006440"
    assert body["excedente_estimado_kg"] == pytest.approx(130.09)
    assert body["accion_sugerida"] == "ajustar_cantidad_liberada"


def test_predict_inline_missing_predictor_is_422(client):
    """An inline order without one of the 15 predictors is rejected by the schema."""
    payload = {"mode": "inline", **INLINE_ORDER}
    del payload["demanda_compatible_72h_kg"]
    assert client.post(f"{PREFIX}/predict", json=payload).status_code == 422


@pytest.mark.parametrize("value", [0, -5.0])
def test_predict_inline_non_positive_assigned_mp_is_422(client, value):
    """cantidad_mp_asignada_kg must be > 0 (the surplus is a fraction of it)."""
    payload = {"mode": "inline", **INLINE_ORDER, "cantidad_mp_asignada_kg": value}
    assert client.post(f"{PREFIX}/predict", json=payload).status_code == 422


def test_predict_inline_bad_date_is_422(client):
    """fecha_produccion must be a date."""
    payload = {"mode": "inline", **INLINE_ORDER, "fecha_produccion": "ayer"}
    assert client.post(f"{PREFIX}/predict", json=payload).status_code == 422


def test_predict_batch(client):
    """Batch predict returns the predictions plus the review-list summary."""
    resp = client.post(f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/x.csv"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert [p["row"] for p in body["predictions"]] == [0, 1]
    assert body["n_revisar"] == 1
    assert body["daily_capacity"] == 2


@pytest.mark.parametrize(
    "exc", [SurplusInputContractError("Faltan columnas"), NonPositiveAssignedRawMaterialError("MP")]
)
def test_domain_errors_map_to_422(client, fake_plugins, exc):
    """The plugin's domain errors are a 422, not a 500."""
    fake_plugins[MODEL_ID].raise_on_batch = exc
    resp = client.post(f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/x.csv"})
    assert resp.status_code == 422


def test_train_returns_200_with_metrics(client):
    """POST /train returns the test metrics of the refit."""
    resp = client.post(f"{PREFIX}/train",
                       json={"data_path": "/tmp/train.csv", "mlflow_run_id": "run-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["test_mae_kg"], float)
    assert isinstance(body["test_capture_model"], float)
    assert body["n_test"] == 1561
    assert body["mlflow_run_id"] == "run-test-ml29"


def test_train_without_mlflow_run_id_returns_422(client):
    """POST /train without mlflow_run_id (or with an empty one) is rejected with 422."""
    assert client.post(f"{PREFIX}/train", json={"data_path": "/tmp/t.csv"}).status_code == 422
    resp = client.post(f"{PREFIX}/train", json={"data_path": "/tmp/t.csv", "mlflow_run_id": " "})
    assert resp.status_code == 422


# ── plugin code on a small synthetic table (MLflow stubbed) ───────────────────────────────


def _synthetic_orders(n_days: int = 12, per_day: int = 8, seed: int = 0) -> pd.DataFrame:
    """Small order table with the delivered schema (not a golden case: exercises the code)."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    dates = np.repeat(pd.date_range("2025-01-06", periods=n_days, freq="D"), per_day)
    lot = rng.uniform(400.0, 1500.0, n)
    yield_pct = rng.uniform(80.0, 94.0, n)
    theoretical = lot / (yield_pct / 100.0)
    assigned = np.round(theoretical * rng.uniform(1.0, 1.06, n), 0)
    demand = np.round(rng.uniform(0.0, 0.3, n) * lot, 1)
    surplus = np.maximum(0.0, assigned - theoretical - 0.4 * demand + rng.normal(0, 8, n))
    return pd.DataFrame({
        "id_orden": [f"OP-T{i:04d}" for i in range(n)],
        "fecha_produccion": dates.strftime("%Y-%m-%d"),
        "familia_producto": rng.choice(["chorizo", "salchicha", "bacon"], n),
        "tipo_materia_prima": rng.choice(["cerdo_magro", "ave", "panceta"], n),
        "linea_produccion": rng.choice(["L1_picado", "L2_embutido", "L4_loncheado"], n),
        "turno": rng.choice(["manana", "tarde", "noche"], n),
        "proveedor_mp": rng.choice(["proveedor_A", "proveedor_B"], n),
        "cantidad_mp_asignada_kg": assigned,
        "consumo_teorico_receta_kg": np.round(theoretical, 2),
        "tamano_lote_planificado_kg": np.round(lot, 0),
        "vida_util_restante_dias": rng.integers(1, 15, n),
        "rendimiento_historico_pct": np.round(yield_pct, 2),
        "indice_calidad_mp": np.round(rng.uniform(60, 100, n), 2),
        "porcentaje_grasa_mp": np.round(rng.uniform(5, 45, n), 2),
        "indice_cadena_frio": np.round(rng.uniform(62, 100, n), 2),
        "demanda_compatible_72h_kg": demand,
        TARGET_KG: np.round(surplus, 2),
    })


class _RecordingTracker:
    """BaseMLflowTracker stand-in that keeps the uploaded bundle folder."""

    uploads: list[str] = []
    keep_dir = ""

    def __init__(self, run_id=""):
        self.run_id = run_id
        self.params, self.metrics = {}, {}

    def log_params(self, params):
        """Record params."""
        self.params.update(params)

    def log_metrics(self, metrics):
        """Record metrics."""
        self.metrics.update(metrics)

    def upload_artifacts(self, local_dir, artifact_path=""):
        """Copy the folder before the plugin deletes it."""
        upload_dir = pathlib.Path(self.keep_dir) / f"upload{len(_RecordingTracker.uploads)}"
        dest = upload_dir / artifact_path
        shutil.copytree(local_dir, dest)
        _RecordingTracker.uploads.append(str(dest))

    def download_artifacts(self, dest_dir, artifact_path=""):
        """Serve the last uploaded folder as the run's model."""
        if not _RecordingTracker.uploads:
            return ""
        target = pathlib.Path(dest_dir) / artifact_path
        shutil.copytree(_RecordingTracker.uploads[-1], target)
        return str(target)


@pytest.fixture(name="trained")
def fixture_trained(monkeypatch, tmp_path):
    """Run the real train() on the synthetic table; returns (response, uploaded folder, table)."""
    _RecordingTracker.uploads = []
    _RecordingTracker.keep_dir = str(tmp_path / "mlflow")
    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", _RecordingTracker)
    table = _synthetic_orders()
    data = tmp_path / "train.csv"
    table.to_csv(data, index=False)
    resp = Ml29MeatRawMaterialSurplusPredictionPlugin().train(
        data_path=str(data), mlflow_run_id="run-x"
    )
    return resp, pathlib.Path(_RecordingTracker.uploads[-1]), table


def test_pickle_module_path_is_aliased_to_vendored_copy():
    """The delivered joblib references src.data_processing.preprocess (manifest KI-04)."""
    assert sys.modules["src.data_processing.preprocess"] is preprocess
    assert model_loader.preprocess.add_model_features is preprocess.add_model_features


def test_train_real_code_saves_reloadable_bundle(trained):
    """train() runs the ported refit, uploads the bundle and it reloads with the same contract."""
    resp, uploaded, table = trained
    assert resp.mlflow_run_id == "run-x"
    assert resp.n_train + resp.n_validation + resp.n_test == len(table)
    assert resp.n_test > 0 and resp.n_validation > 0
    assert set(resp.split_cutoffs) == {"validation_start", "test_start"}
    assert resp.test_mae_kg >= 0.0
    assert 0.0 <= resp.test_capture_oracle <= 1.0
    assert sorted(p.name for p in uploaded.iterdir()) == [MODEL_FILENAME]
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    assert bundle["predictor_columns"] == PREDICTOR_COLUMNS
    assert bundle["review"] == {"daily_capacity": 2}
    predictions, errors = inference.predict_batch_frame(bundle, table.drop(columns=[TARGET_KG]))
    assert len(predictions) == len(table) and not errors


def test_train_is_deterministic(monkeypatch, tmp_path, trained):
    """Two refits on the same data give the same metrics (fixed random_state, no global RNG)."""
    first, _, table = trained
    data = tmp_path / "again.csv"
    table.to_csv(data, index=False)
    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", _RecordingTracker)
    second = Ml29MeatRawMaterialSurplusPredictionPlugin().train(
        data_path=str(data), mlflow_run_id="run-y"
    )
    assert second.test_mae_kg == first.test_mae_kg
    assert second.val_mae_pp == first.val_mae_pp


def test_user_model_round_trip_through_mlflow(trained):
    """predict with the run's mlflow_run_id loads the uploaded bundle, not the base one."""
    _, _, table = trained
    instance = Ml29MeatRawMaterialSurplusPredictionPlugin()  # base never loaded
    row = table.drop(columns=[TARGET_KG]).iloc[0].to_dict()
    resp = instance.predict_inline(features=row, mlflow_run_id="run-x")
    assert resp.id_orden == row["id_orden"]
    assert resp.rango_dia == 1
    assert resp.revisar == resp.supera_umbral_relevancia
    assert not instance.is_loaded()


def test_user_run_without_model_is_unavailable(monkeypatch, tmp_path):
    """A run with no uploaded model is a 422 (UserModelUnavailableError), never the base."""
    _RecordingTracker.uploads = []
    _RecordingTracker.keep_dir = str(tmp_path)
    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", _RecordingTracker)
    with pytest.raises(UserModelUnavailableError):
        mlflow_utils.download_user_model_from_mlflow("run-empty")


def test_train_missing_target_is_value_error(monkeypatch, tmp_path):
    """A training table without the target answers 400 (ValueError) before training."""
    monkeypatch.setattr(mlflow_artifacts, "BaseMLflowTracker", _RecordingTracker)
    data = tmp_path / "train.csv"
    _synthetic_orders().drop(columns=[TARGET_KG]).to_csv(data, index=False)
    with pytest.raises(ValueError, match=TARGET_KG):
        Ml29MeatRawMaterialSurplusPredictionPlugin().train(
            data_path=str(data), mlflow_run_id="run-x"
        )


def test_train_needs_three_dates():
    """With fewer than 3 production days the temporal split cannot be made (ValueError)."""
    with pytest.raises(ValueError, match="3 fechas"):
        training.prepare_training_frame(_synthetic_orders(n_days=2))


def test_train_rejects_split_with_a_single_order():
    """Three dates whose test day has one order: 400 before training (R² would be undefined)."""
    table = _synthetic_orders(n_days=3)
    last_day = table["fecha_produccion"].max()
    table = pd.concat([
        table[table["fecha_produccion"] != last_day],
        table[table["fecha_produccion"] == last_day].head(1),
    ])
    with pytest.raises(ValueError, match="menos de 2"):
        training.prepare_training_frame(table)


def test_train_rejects_non_positive_assigned_mp():
    """The trainer needs a positive assigned raw material (it divides by it)."""
    table = _synthetic_orders()
    table.loc[3, "cantidad_mp_asignada_kg"] = 0.0
    with pytest.raises(ValueError, match="positiva"):
        training.prepare_training_frame(table)


def test_train_derives_relevance_label_when_missing():
    """excedente_relevante is computed with its documented definition when absent."""
    table = _synthetic_orders()
    processed = training.prepare_training_frame(table)
    threshold = np.maximum(20.0, 0.025 * processed["cantidad_mp_asignada_kg"])
    expected = (processed[TARGET_KG] >= threshold).astype(int)
    assert processed["excedente_relevante"].tolist() == expected.tolist()


def test_batch_reports_invalid_rows_and_ranks_the_rest(trained):
    """Orders without a positive assigned MP become error rows; the rest keep the daily list."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(8).copy()  # one full day
    orders.loc[2, "cantidad_mp_asignada_kg"] = 0.0
    predictions, errors = inference.predict_batch_frame(bundle, orders)
    assert [e["row"] for e in errors] == [2]
    assert errors[0]["id_orden"] == orders.loc[2, "id_orden"]
    assert sorted(p["rango_dia"] for p in predictions) == list(range(1, 8))
    assert sum(p["revisar"] for p in predictions) <= 2
    assert all(p["accion_sugerida"] == "ninguna" for p in predictions if p["revisar"] == 0)
    by_row = {p["row"]: p for p in predictions}
    assert by_row[0]["id_orden"] == orders.loc[0, "id_orden"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2025-08-07T00:00:00.000Z", "2025-08-07"),  # platform export of a UTC midnight
        ("2025-08-06T22:00:00.000Z", "2025-08-07"),  # local midnight (CEST) stored in UTC
        ("2025-01-06T23:00:00.000Z", "2025-01-07"),  # local midnight (CET) stored in UTC
        ("2025-08-07 00:00:00", "2025-08-07"),
        ("2025-08-07", "2025-08-07"),
        ("no es una fecha", "no es una fecha"),
    ],
)
def test_normalize_dates_reduces_platform_date_times_to_the_plant_day(raw, expected):
    """fecha_produccion becomes the calendar day; values that are not dates stay as they are."""
    frame = pd.DataFrame({"fecha_produccion": [raw], "x": [1]})
    out = inference.normalize_dates(frame)
    assert out["fecha_produccion"].tolist() == [expected]
    assert frame["fecha_produccion"].tolist() == [raw]  # the input is not modified


def _platform_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """The date column as the platform exports it to the batch/training CSV (ISO 8601 UTC)."""
    return frame.assign(fecha_produccion=frame["fecha_produccion"].astype(str) + "T00:00:00.000Z")


def test_batch_with_platform_date_times_predicts_like_plain_dates(trained):
    """ISO UTC date-times (platform CSV export) give the same predictions and daily list."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(16).copy()
    plain, _ = inference.predict_batch_frame(bundle, orders)
    exported, errors = inference.predict_batch_frame(bundle, _platform_dates(orders))
    assert not errors
    assert exported == plain


def test_train_with_platform_date_times_matches_plain_dates():
    """The training table exported by the platform is processed like the plain-date one."""
    table = _synthetic_orders()
    plain = training.prepare_training_frame(table)
    exported = training.prepare_training_frame(_platform_dates(table))
    pd.testing.assert_frame_equal(exported, plain)


@pytest.mark.parametrize(
    ("column", "value"),
    [("cantidad_mp_asignada_kg", "abc"), ("vida_util_restante_dias", "5 dias")],
)
def test_batch_non_numeric_value_is_error_row(trained, column, value):
    """A non-numeric value in a numeric predictor makes that order an error row (no 500)."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(8).copy()  # one full day
    orders[column] = orders[column].astype(object)
    orders.loc[4, column] = value
    predictions, errors = inference.predict_batch_frame(bundle, orders)
    assert [e["row"] for e in errors] == [4]
    assert column in errors[0]["error"]
    assert sorted(p["rango_dia"] for p in predictions) == list(range(1, 8))
    assert all(np.isfinite(p["excedente_estimado_kg"]) for p in predictions)


def test_batch_numeric_coercion_keeps_clean_predictions(trained):
    """Coercing the numeric columns does not change the predictions of a clean file."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(16).copy()
    as_text = orders.astype({"vida_util_restante_dias": str})  # e.g. read as text, still numbers
    clean, _ = inference.predict_batch_frame(bundle, orders)
    texted, errors = inference.predict_batch_frame(bundle, as_text)
    assert not errors
    assert [p["excedente_estimado_kg"] for p in clean] == [
        p["excedente_estimado_kg"] for p in texted]


def test_batch_all_rows_non_numeric_is_contract_error(trained):
    """If every order has a non-numeric value the request fails with a 422 naming the column."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(3).assign(consumo_teorico_receta_kg="n/d")
    with pytest.raises(SurplusInputContractError, match="consumo_teorico_receta_kg"):
        inference.predict_batch_frame(bundle, orders)


def test_batch_without_predictor_column_is_contract_error(trained):
    """A file without one of the 15 predictors is a SurplusInputContractError (422)."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    with pytest.raises(SurplusInputContractError, match="indice_cadena_frio"):
        inference.predict_batch_frame(bundle, table.drop(columns=["indice_cadena_frio"]))


def test_batch_all_rows_invalid_is_domain_error(trained):
    """If no order has a positive assigned MP the request fails with the domain error."""
    _, uploaded, table = trained
    bundle = mlflow_utils._load(str(uploaded))  # pylint: disable=protected-access
    orders = table.drop(columns=[TARGET_KG]).head(3).assign(cantidad_mp_asignada_kg=-1.0)
    with pytest.raises(NonPositiveAssignedRawMaterialError):
        inference.predict_batch_frame(bundle, orders)


def test_validate_bundle_rejects_other_columns():
    """A bundle trained for other predictors is an artifact error (ValueError → 422 for a run)."""
    with pytest.raises(ValueError, match="columnas"):
        model_loader.validate_bundle({"regressor": object(), "predictor_columns": ["x"]})
    with pytest.raises(ValueError):
        model_loader.validate_bundle(["not", "a", "bundle"])


def test_stats_without_artifacts_reports_contract():
    """stats() describes the 16 inputs and the delivered test metrics."""
    stats = Ml29MeatRawMaterialSurplusPredictionPlugin().stats()
    assert stats.model_name == MODEL_ID
    assert len(stats.inputs) == 16
    assert stats.metrics["test_mae_kg"] == pytest.approx(25.3619)


# ── golden cases against the delivered artifact (skipped without it) ──────────────────────


@pytest.mark.skipif(
    not (ARTIFACT.exists() and MANIFEST.exists()),
    reason="artefacto de ml29 no disponible en local",
)
def test_golden_inline_cases_with_delivered_artifact():
    """Every inline golden case reproduces the delivered prediction (±0.01 kg, rest exact)."""
    yaml = pytest.importorskip("yaml")
    cases = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["golden_cases"]
    instance = Ml29MeatRawMaterialSurplusPredictionPlugin()
    instance.load()
    inline = [case for case in cases if case["mode"] == "inline"]
    assert len(inline) >= 15
    for case in inline:
        got = instance.predict_inline(features=case["input"])
        exp = case["expected"]
        assert abs(got.excedente_estimado_kg - exp["excedente_estimado_kg"]) <= GOLDEN_ABS_KG, (
            case["id"])
        assert got.umbral_relevancia_kg == exp["umbral_relevancia_kg"], case["id"]
        assert got.supera_umbral_relevancia == exp["supera_umbral_relevancia"], case["id"]
        assert got.kg_sobre_necesidad_estimada == exp["kg_sobre_necesidad_estimada"], case["id"]
        assert got.excedente_estimado_pct_mp_asignada == exp[
            "excedente_estimado_pct_mp_asignada"], case["id"]


@pytest.mark.skipif(
    not (ARTIFACT.exists() and MANIFEST.exists() and TEST_SPLIT.exists()),
    reason="artefacto de ml29 o split de test entregado no disponibles en local",
)
@pytest.mark.parametrize("platform_export", [False, True], ids=["plain-dates", "platform-dates"])
def test_golden_batch_days_with_delivered_artifact(tmp_path, platform_export):
    """Every batch golden day: same orders, kg ±0.01 and the exact daily review list.

    Run on the split's own dates and on the dates as the platform exports a data source
    (ISO 8601 date-times in UTC).
    """
    yaml = pytest.importorskip("yaml")
    cases = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["golden_cases"]
    instance = Ml29MeatRawMaterialSurplusPredictionPlugin()
    instance.load()
    test_split = pd.read_csv(TEST_SPLIT)
    batch = [case for case in cases if case["mode"] == "batch"]
    assert len(batch) >= 3
    for case in batch:
        day = case["id"].removeprefix("dia_")
        path = tmp_path / f"{case['id']}.csv"
        orders = test_split[test_split["fecha_produccion"] == day]
        (_platform_dates(orders) if platform_export else orders).to_csv(path, index=False)
        response = instance.predict_batch(data_path=str(path))
        assert not response.errors, case["id"]
        assert {p["fecha_produccion"] for p in response.predictions} == {day}, case["id"]
        got = {p["id_orden"]: p for p in response.predictions}
        assert sorted(got) == sorted(e["id_orden"] for e in case["expected"]), case["id"]
        for exp in case["expected"]:
            pred = got[exp["id_orden"]]
            assert abs(pred["excedente_estimado_kg"] - exp["excedente_estimado_kg"]) <= (
                GOLDEN_ABS_KG), (case["id"], exp["id_orden"])
            for key in ("rango_dia", "revisar", "accion_sugerida"):
                assert pred[key] == exp[key], (case["id"], exp["id_orden"], key)
