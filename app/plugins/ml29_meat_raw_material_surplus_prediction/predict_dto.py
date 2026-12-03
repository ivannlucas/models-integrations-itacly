"""Pydantic DTOs for the ml29 /predict endpoint (a29 surplus estimate + daily review list).

Two modes via discriminated union:
  - "inline": one production order (the 15 predictors of the memoria, 4.3)
  - "batch":  a CSV with one order per row; the daily review list ranks the orders of each day
"""
from datetime import date
from typing import Annotated, Any, Union

from pydantic import Field

from app.application.dto.plugin_dto import (
    BatchRequestBase,
    BatchResponseBase,
    InlineRequestBase,
    PluginDTO,
    XaiFeatureValues,
)

RANK_NOTE = (
    "Calculado con las órdenes del mismo día de la petición: en inline (una sola orden) "
    "rango_dia es 1 y revisar = supera_umbral_relevancia. Para la lista diaria real use el modo "
    "batch con todas las órdenes del día."
)


class PredictBatchRequest(BatchRequestBase):
    """Batch request: CSV with one production order per row."""

    data_path: str = Field(
        ...,
        description=(
            "Ruta (local o s3://) a un CSV con cabecera y una fila por orden: las 15 columnas "
            "predictoras (fecha_produccion, familia_producto, tipo_materia_prima, "
            "linea_produccion, turno, proveedor_mp, cantidad_mp_asignada_kg, "
            "consumo_teorico_receta_kg, tamano_lote_planificado_kg, vida_util_restante_dias, "
            "rendimiento_historico_pct, indice_calidad_mp, porcentaje_grasa_mp, "
            "indice_cadena_frio, demanda_compatible_72h_kg) y, recomendado, id_orden."
        ),
    )


class PredictBatchResponse(BatchResponseBase):
    """Batch response: predictions sorted by date and daily rank (as the original), plus errors."""

    errors: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Órdenes no procesadas (row, id_orden, error), p. ej. MP asignada <= 0",
    )
    n_ordenes: int = Field(..., description="Órdenes con predicción")
    n_revisar: int = Field(..., description="Órdenes marcadas para revisión (revisar = 1)")
    daily_capacity: int = Field(..., description="Capacidad diaria de revisión K del modelo")


class PredictInlineRequest(InlineRequestBase):
    """Inline request: one production order, known before the transformation starts."""

    id_orden: str | None = Field(default=None, description="Identificador de la orden (opcional)")
    fecha_produccion: date = Field(..., description="Fecha programada de la orden (YYYY-MM-DD)")
    familia_producto: str = Field(
        ...,
        description="Familia de producto (bacon, chorizo, jamon_cocido, mortadela, salchicha, "
                    "salchichon)",
    )
    tipo_materia_prima: str = Field(
        ...,
        description="Materia prima principal (ave, cerdo_magro, grasa_cerdo, mezcla_carnica, "
                    "panceta, vacuno)",
    )
    linea_produccion: str = Field(
        ..., description="Línea programada (L1_picado, L2_embutido, L3_coccion, L4_loncheado)"
    )
    turno: str = Field(..., description="Turno operativo (manana, tarde, noche)")
    proveedor_mp: str = Field(..., description="Proveedor de la materia prima")
    cantidad_mp_asignada_kg: float = Field(
        ..., gt=0, description="Materia prima liberada para la orden (kg, > 0)"
    )
    consumo_teorico_receta_kg: float = Field(..., description="Consumo previsto por receta (kg)")
    tamano_lote_planificado_kg: float = Field(..., description="Producto planificado (kg)")
    vida_util_restante_dias: int = Field(..., description="Días restantes hasta la caducidad")
    rendimiento_historico_pct: float = Field(..., description="Rendimiento esperado (%)")
    indice_calidad_mp: float = Field(..., description="Índice de calidad de la MP")
    porcentaje_grasa_mp: float = Field(..., description="Contenido graso de la MP (%)")
    indice_cadena_frio: float = Field(..., description="Índice de cadena de frío")
    demanda_compatible_72h_kg: float = Field(
        ...,
        description="Demanda compatible PLANIFICADA para las 72 h siguientes (kg); nunca la "
                    "realizada (fuga temporal)",
    )


class PredictInlineResponse(PluginDTO):
    """Inline response: the output row of the original predictor for this order."""

    model_id: str
    id_orden: str | None = None
    fecha_produccion: str
    familia_producto: str
    excedente_estimado_kg: float = Field(..., description="Excedente estimado (kg)")
    excedente_estimado_pct_mp_asignada: float = Field(
        ..., description="Excedente estimado en % de la MP asignada"
    )
    umbral_relevancia_kg: float = Field(
        ..., description="max(20 kg; 2,5 % de la MP asignada)"
    )
    supera_umbral_relevancia: int = Field(
        ..., description="1 si el excedente estimado alcanza el umbral (informativo)"
    )
    rango_dia: int = Field(..., description=f"Posición de la orden en su día. {RANK_NOTE}")
    revisar: int = Field(
        ..., description=f"1 si rango_dia <= K y supera el umbral. {RANK_NOTE}"
    )
    kg_sobre_necesidad_estimada: float = Field(
        ..., description="MP asignada por encima de lote / rendimiento histórico (kg)"
    )
    accion_sugerida: str = Field(
        ...,
        description="Regla determinista sobre el balance previsto (no es una recomendación "
                    "óptima ni una explicación causal); 'ninguna' si revisar = 0",
    )
    xai_feature_values: XaiFeatureValues = None


PredictRequest = Annotated[
    Union[PredictBatchRequest, PredictInlineRequest],
    Field(discriminator="mode"),
]

PredictResponse = Union[PredictBatchResponse, PredictInlineResponse]
