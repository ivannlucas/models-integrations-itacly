"""Endpoint tests for ``ml1-wine-pest-disease-detection`` (wiring only).

Correctness against the real artifact (golden_cases: YOLO + 3-backbone Keras ensemble + RF
tabular fallback) is validated by the `verification` skill, not here — these tests use
FakePlugin and only check wiring: request/response schemas, the image/no-image branch and the
DataContractError/InvalidImageError -> 422 mapping.
"""
from app.domain.services.exceptions import DataContractError, InvalidImageError

PREFIX = "/models/ml1-wine-pest-disease-detection"
MODEL_ID = "ml1-wine-pest-disease-detection"

# Minimal valid base64 PNG (1x1 pixel, red) — does not go through real inference
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwADhQGAWjR9awAAAABJRU5ErkJggg=="
)

_SENSORS = {
    "Mes": 6, "Temp_Max_Media_5d_C": 28.5, "Temp_Min_Media_5d_C": 14.2,
    "Hum_Rel_Max_5d_Pct": 85.0, "Hum_Rel_Min_5d_Pct": 40.0, "Hum_Suelo_Pct": 22.0,
    "Lluvia_Acum_5d_mm": 3.5, "Horas_Humedad_Foliar": 6.0, "GDD_Acumulado": 850.0,
}

INLINE_PAYLOAD_WITH_IMAGE = {
    "mode": "inline",
    "image_base64": _TINY_PNG_B64,
    "sensors": _SENSORS,
}

INLINE_PAYLOAD_NO_IMAGE = {
    "mode": "inline",
    "sensors": _SENSORS,
}


def test_health(client):
    """GET /health reports the model as ok and loaded."""
    body = client.get(f"{PREFIX}/health").json()
    assert body["status"] == "ok"
    assert body["model"] == MODEL_ID
    assert body["loaded"] is True


def test_stats(client):
    """GET /stats returns the model name."""
    assert client.get(f"{PREFIX}/stats").json()["model_name"] == MODEL_ID


def test_predict_inline_with_image_uses_hybrid_ensemble(client):
    """Inline /predict with an image uses the hybrid ensemble path."""
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD_WITH_IMAGE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert body["Metodo"] == "HIBRIDO_ENSAMBLE"
    assert 0.0 <= body["Confianza"] <= 100.0
    assert 0.0 <= body["Riesgo"] <= 1.0


def test_predict_inline_without_image_uses_tabular_fallback(client):
    """No imagen -> modo de contingencia: solo riesgo via RandomForest, sin clase."""
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD_NO_IMAGE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["Metodo"] == "RIESGO_TABULAR_EXPERT"
    assert body["Prediccion"] == "IMAGEN_NO_DISPONIBLE"
    assert body["Confianza"] == 0.0
    assert body["Nombre_Imagen"] == "SIN_IMAGEN"


def test_predict_inline_missing_sensors_returns_422(client):
    """Inline /predict without sensors fails validation with 422."""
    resp = client.post(f"{PREFIX}/predict", json={"mode": "inline", "image_base64": _TINY_PNG_B64})
    assert resp.status_code == 422


def test_predict_inline_invalid_image_maps_to_422(client, fake_plugins):
    """InvalidImageError from the plugin maps to HTTP 422."""
    fake_plugins[MODEL_ID].raise_on_inline = InvalidImageError("imagen no decodificable")
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD_WITH_IMAGE)
    assert resp.status_code == 422
    assert "imagen no decodificable" in resp.json()["detail"]


def test_predict_inline_sensor_mismatch_maps_to_422(client, fake_plugins):
    """validate_and_align_sensors raises DataContractError on missing/unknown sensor columns."""
    fake_plugins[MODEL_ID].raise_on_inline = DataContractError(
        "Faltan columnas de sensores obligatorias: ['GDD_Acumulado']"
    )
    resp = client.post(f"{PREFIX}/predict", json=INLINE_PAYLOAD_NO_IMAGE)
    assert resp.status_code == 422
    assert "Faltan columnas" in resp.json()["detail"]


def test_predict_batch(client):
    """Batch /predict returns one prediction per row."""
    resp = client.post(
        f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/a1_batch.zip"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_id"] == MODEL_ID
    assert body["n_rows"] == len(body["predictions"])


def test_predict_batch_bad_archive_maps_to_422(client, fake_plugins):
    """safe_extract_zip's ValueError is wrapped by the plugin as DataContractError (422)."""
    fake_plugins[MODEL_ID].raise_on_batch = DataContractError(
        "El ZIP de entrada no contiene un CSV valido"
    )
    resp = client.post(f"{PREFIX}/predict", json={"mode": "batch", "data_path": "/tmp/bad.zip"})
    assert resp.status_code == 422


def test_train_returns_200_with_metrics(client):
    """training.supported=true, pero solo para los expertos RandomForest tabulares (ver
    constants.py/manifest.yaml training.scope_note) — el YOLO + ensemble Keras no se reentrena."""
    resp = client.post(
        f"{PREFIX}/train",
        json={"data_path": "/tmp/a1_sensores_train.csv", "mlflow_run_id": "test-run-id"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["accuracy"] <= 1.0
    assert body["n_train"] > 0 and body["n_test"] > 0


def test_train_without_mlflow_run_id_returns_422(client):
    """mlflow_run_id is required — every retrain must be persisted to a specific MLflow run."""
    resp = client.post(f"{PREFIX}/train", json={"data_path": "/tmp/a1_sensores_train.csv"})
    assert resp.status_code == 422


# ── Output columns of the original predictor.py::predict_dataframe ───────────────────────────


def test_output_row_uses_the_original_columns_with_confidence_in_percent():
    """ID, Nombre_Imagen, Metodo, Prediccion, Confianza, Riesgo — Confianza is the percentage
    the original prints ("64.87%") as a number, Riesgo rounded to 4 decimals like it."""
    from app.plugins.ml1_wine_pest_disease_detection import plugin as ml1_plugin

    row = ml1_plugin._output_row(  # pylint: disable=protected-access
        0, "Downy Mildew_116.jpg",
        {"enfermedad": "MILDIU", "confianza": 0.648712, "riesgo": 0.358531,
         "metodo": "HIBRIDO_ENSAMBLE"},
    )
    assert list(row) == ["ID", "Nombre_Imagen", "Metodo", "Prediccion", "Confianza", "Riesgo"]
    assert row == {"ID": 0, "Nombre_Imagen": "Downy Mildew_116.jpg", "Metodo": "HIBRIDO_ENSAMBLE",
                   "Prediccion": "MILDIU", "Confianza": 64.87, "Riesgo": 0.3585}


def test_batch_row_without_photo_is_named_sin_imagen(monkeypatch):
    """Path_Imagen N/A (or empty) -> Nombre_Imagen SIN_IMAGEN; a path keeps only its file name."""
    import pandas as pd

    from app.plugins.ml1_wine_pest_disease_detection import plugin as ml1_plugin
    from app.plugins.ml1_wine_pest_disease_detection.constants import SENSOR_COLS

    monkeypatch.setattr(
        ml1_plugin.inference, "run_inference_tabular_only",
        lambda bundle, sensors: {"enfermedad": "IMAGEN_NO_DISPONIBLE", "confianza": 0.0,
                                 "riesgo": 0.2985, "metodo": "RIESGO_TABULAR_EXPERT"},
    )
    monkeypatch.setattr(ml1_plugin.preprocessing, "resolve_image_path_for_batch",
                        lambda *args: None)
    no_images = ml1_plugin._BatchImages([], {})  # pylint: disable=protected-access
    sensors = {col: 1.0 for col in SENSOR_COLS}
    for raw in ("N/A", float("nan")):
        out = ml1_plugin._predict_batch_row(  # pylint: disable=protected-access
            {}, {"rf_riesgo": object()}, 1, pd.Series({"Path_Imagen": raw, **sensors}), no_images,
        )
        assert out.Nombre_Imagen == "SIN_IMAGEN"
        assert (out.Prediccion, out.Confianza, out.Riesgo) == ("IMAGEN_NO_DISPONIBLE", 0.0, 0.2985)

    out = ml1_plugin._predict_batch_row(  # pylint: disable=protected-access
        {}, {"rf_riesgo": object()}, 2,
        pd.Series({"Path_Imagen": "data/raw/images/Mites_0069.png", **sensors}), no_images,
    )
    assert out.Nombre_Imagen == "Mites_0069.png"


def test_batch_zip_with_a_wrapper_folder_uses_the_photos(monkeypatch, tmp_path):
    """QA 2026-12-15 (prueba_batch_modelo_1.zip): CSV and images/ inside one wrapper folder.
    Every row must be diagnosed from its photo (HIBRIDO_ENSAMBLE) and carry its thumbnail —
    before the fix every row fell back to RIESGO_TABULAR_EXPERT / IMAGEN_NO_DISPONIBLE."""
    import base64
    import zipfile

    import cv2
    import numpy as np

    from app.plugins.ml1_wine_pest_disease_detection import plugin as ml1_plugin
    from app.plugins.ml1_wine_pest_disease_detection.constants import SENSOR_COLS

    photo = cv2.imencode(".jpg", np.full((480, 640, 3), 90, dtype=np.uint8))[1].tobytes()
    zip_path = tmp_path / "prueba_batch_modelo_1.zip"
    header = ",".join(["Path_Imagen", *SENSOR_COLS, "CO2_ppm", "VOC_ppb"])
    values = ",".join(["1"] * (len(SENSOR_COLS) + 2))
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("prueba_batch_modelo_1/batch_modelo_1.csv",
                    f"{header}\nimages/lobesia_botrana_169.jpg,{values}\n"
                    f"images/image (554).JPG,{values}\nN/A,{values}\n")
        zf.writestr("prueba_batch_modelo_1/images/lobesia_botrana_169.jpg", photo)
        zf.writestr("prueba_batch_modelo_1/images/image (554).JPG", photo)

    seen = []
    monkeypatch.setattr(ml1_plugin.preprocessing, "yolo_crop_alignment",
                        lambda img, model, device: img)
    monkeypatch.setattr(
        ml1_plugin.inference, "run_inference",
        lambda bundle, img, sensors: seen.append(img.shape) or {
            "enfermedad": "LOBESIA", "confianza": 0.9, "riesgo": 0.3, "metodo": "HIBRIDO_ENSAMBLE"},
    )
    monkeypatch.setattr(
        ml1_plugin.inference, "run_inference_tabular_only",
        lambda bundle, sensors: {"enfermedad": "IMAGEN_NO_DISPONIBLE", "confianza": 0.0,
                                 "riesgo": 0.2, "metodo": "RIESGO_TABULAR_EXPERT"},
    )
    plugin = ml1_plugin.Ml1WinePestDiseaseDetectionPlugin()
    plugin._bundle = {"rf_riesgo": object(), "yolo_model": None, "yolo_device": "cpu"}  # pylint: disable=protected-access

    out = plugin.predict_batch(data_path=str(zip_path))

    assert [p.Metodo for p in out.predictions] == [
        "HIBRIDO_ENSAMBLE", "HIBRIDO_ENSAMBLE", "RIESGO_TABULAR_EXPERT"]
    assert [p.Nombre_Imagen for p in out.predictions] == [
        "lobesia_botrana_169.jpg", "image (554).JPG", "SIN_IMAGEN"]
    assert len(seen) == 2
    thumb = out.predictions[0].annotated_image
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(thumb), np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) == 256
    assert out.predictions[2].annotated_image is None
