"""Postprocesado de ml47: inferencia de la CNN y formato de las respuestas (la XAI va aparte)."""
import numpy as np
import torch

from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.constants import (
    COMPONENT_NAMES,
    MODEL_ID,
    STATE_LABELS,
)
from app.plugins.ml47_dairy_dnsl_pasteurization_fault_detection.preprocessing import pad_or_truncate


def _build_input_tensor(scaler, feature_cols, x_df, label: str = ""):
    """Escala las features y devuelve (tensor (1, C, ventana), n_samples); None si faltan."""
    try:
        df_to_scale = x_df[feature_cols]
    except KeyError:
        return None

    x_scaled = scaler.transform(df_to_scale)
    n_samples = x_scaled.shape[0]
    x_ready = pad_or_truncate(x_scaled, label=label)
    tensor = torch.tensor(x_ready, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)
    return tensor, n_samples


def run_inference(ctx: dict, x_df, device, label: str = "") -> dict | None:
    """Escala, ajusta a la ventana y predice; None si faltan columnas de features.

    ``ctx`` aporta ``model``, ``scaler`` y ``feature_cols``.
    """
    built = _build_input_tensor(ctx["scaler"], ctx["feature_cols"], x_df, label=label)
    if built is None:
        return None
    cpu_tensor, n_samples = built
    input_tensor = cpu_tensor.to(device)

    with torch.no_grad():
        p_foul, p_valv, p_bomb, p_acum = ctx["model"](input_tensor)
        probs = [torch.softmax(p, dim=1) for p in [p_foul, p_valv, p_bomb, p_acum]]
        preds = [p.argmax(1).item() for p in probs]
        confidences = [p.max(1).values.item() for p in probs]

    # input_tensor (CPU) es la entrada que explica la XAI (Grad-CAM/SHAP) del mismo ciclo.
    return {
        "predicciones": preds,
        "confianzas": confidences,
        "n_samples": n_samples,
        "input_tensor": cpu_tensor,
    }


def format_inline_response(model_id: str, resultados: dict) -> dict:
    """Convierte el resultado de run_inference en el dict de PredictInlineResponse."""
    preds = resultados["predicciones"]
    confs = resultados["confianzas"]
    return {
        "model_id": model_id,
        COMPONENT_NAMES[0]: preds[0],
        COMPONENT_NAMES[1]: preds[1],
        COMPONENT_NAMES[2]: preds[2],
        COMPONENT_NAMES[3]: preds[3],
        "Confianza_Fouling": confs[0],
        "Confianza_Valvula": confs[1],
        "Confianza_Bomba": confs[2],
        "Confianza_Acumulador": confs[3],
        "model_name": model_id,
    }


def format_batch_row(resultados: dict, cycle_id) -> dict:
    """Convierte el resultado de run_inference en una fila de la respuesta batch."""
    preds = resultados["predicciones"]
    confs = resultados["confianzas"]
    row: dict = {}
    if cycle_id is not None:
        row["Cycle_ID"] = int(cycle_id) if isinstance(cycle_id, np.integer) else cycle_id
    for name, pred in zip(COMPONENT_NAMES, preds):
        row[name] = int(pred)
        row[f"{name}_Texto"] = STATE_LABELS[int(pred)]
    row["Confianza_Fouling"] = confs[0]
    row["Confianza_Valvula"] = confs[1]
    row["Confianza_Bomba"] = confs[2]
    row["Confianza_Acumulador"] = confs[3]
    row["n_samples"] = resultados.get("n_samples")
    row["model_name"] = MODEL_ID
    return row
