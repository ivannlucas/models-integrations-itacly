# Verificación — a29 · `ml29-meat-raw-material-surplus-prediction`

- **Fecha**: 2026-12-03 · rama `feature/model-29-integration`
- **Plugin**: `app/plugins/ml29_meat_raw_material_surplus_prediction/`
- **Manifest**: `inbox/a29/manifest.yaml` (20 golden cases, 13 known issues)
- **Entorno**: WSL Ubuntu, Python 3.12.3, **scikit-learn 1.5.2 (pin del repo)**, numpy 2.5.3,
  pandas 3.0.6, pydantic 2.9.2, fastapi 0.136.1, mlflow 3.16.1, CPU. El artefacto se entregó
  serializado con scikit-learn 1.9.1 / Python 3.14.3 (KI-03).
- **Artefacto base**: `artifacts/ml29_meat_raw_material_surplus_prediction/modelo_excedentes.joblib`,
  md5 `16cbcf04afda35bcff2bafe275d0540f` y SHA-256 `6545215495…4926`, idéntico **bit a bit** al
  entregado (y al SHA-256 de la Tabla 25 de la memoria). Pendiente copiarlo a
  `s3://<STORAGE_BUCKET>/artifacts/fixed/ml29_meat_raw_material_surplus_prediction/`: es una
  acción operativa del responsable y el agente no escribe en S3.

## Checklist técnico

- [x] **flake8** (`flake8 . --extend-exclude=dist,build`): 0 errores en el código de la rama
  (plugin, tests, registry). Quedan 4 avisos que no son de este cambio: 2 en el código entregado
  `inbox/a29/codigo/` (E302 en `synthetic.py`, W391 en `utils/config.py`; no se commitea y no se
  modifica) y 2 que ya había en `main` (`outputs/a08/…/generar_datos_prueba.py` E128,
  `outputs/a26/…/generar_datos_prueba.py` E741).
- [x] **pytest** `tests/unit/ --cov=app`: **1.691 passed, 47 skipped, 0 failed** (237 s);
  cobertura global de `app` 68 %. Cobertura del plugin ml29: **93 %** (547 sentencias).
  - `test_ml29_meat_raw_material_surplus_prediction.py`: 27 tests. Cubren el wiring HTTP con
    FakePlugin (health, stats, inline, batch, 422 de esquema y de dominio, train 200 y train sin
    run 422). También ejecutan el código real del plugin sobre una tabla sintética pequeña con
    MLflow simulado: refit, determinismo, ida y vuelta por MLflow, run vacío → 422, filas con MP
    ≤ 0, columnas ausentes, alias del módulo pickle y validación del bundle. El golden test usa el
    artefacto real y se salta si no está en local; aquí se ejecutó.
  - Los tests transversales también pasan con ml29: aislamiento entre peticiones concurrentes
    (`test_user_model_isolation.py`, 4 casos nuevos) e higiene de descargas de MLflow
    (`test_user_model_download_hygiene.py`, se aplica sola).
- [x] **pylint** `app/plugins/ml29_meat_raw_material_surplus_prediction/ --disable=import-error`:
  **10.00/10**. El único aviso (`unused-argument` en `_review_metrics`, código literal del equipo
  de IA) se desactiva en la cabecera del módulo vendorizado para no alterar su cuerpo.
- [x] **pip-audit** `-r requirements.txt`: **No known vulnerabilities found**. La primera pasada
  dio 3 avisos que ya estaban en `main`, todos en `setuptools 80.9.0` (PYSEC-2026-3447 ×2,
  GHSA-xmj3-9gf7-h52w). Se corrigieron en esta rama a petición del revisor; el cambio es de todo
  el repo y no de a29:
  - El pin sube a `setuptools==84.2.1`.
  - Desde setuptools 82 ya no existe `pkg_resources`, y `detectron2.model_zoo` lo importa al
    cargar. Por eso ml5 resuelve ahora la ruta del YAML de configuración del detector dentro del
    paquete detectron2, con `model_loader.model_zoo_config_file`, sin importar ese módulo. Hay un
    test nuevo para esa función en `test_ml5_meat_cow_behaviour.py`.
  - Se construyó la imagen Docker real con el nuevo pin: detectron2 compila. Dentro del
    contenedor, `_load_detector` monta el `DefaultPredictor` (Faster R-CNN R101 con 1 clase) y
    procesa una imagen, y `main.app` importa con sus 278 rutas.
  - Con el cambio, la suite completa da 1.692 passed, 47 skipped.
- [x] `python -c "from app.registry import REGISTRY"`: OK (39 modelos).
- [x] **Arranque local** `MODEL=ml29-meat-raw-material-surplus-prediction python main.py`
  (MLflow local con backend sqlite para probar `/train`): `1/1 models ready`. El log avisa una
  vez de que el joblib viene de scikit-learn 1.9.1 (KI-03).
- [x] **/health** → 200 `{"status":"ok","loaded":true,"version":"1.0.0"}`.
- [x] **/stats** → 200, con las métricas declaradas (test/val) y la advertencia de datos
  sintéticos. Con `mlflow_run_id` muestra las métricas test/val del run reentrenado en lugar de
  las del base.
- [x] **/predict** inline 200 · batch CSV 200 (1.561 órdenes en 0,38 s).
- [x] **/train → 200 con `TrainResponse`** (`training.supported: true`):
  - Sobre el dataset procesado entregado (8.000 órdenes): 2,56 s de ajuste y 4,8 s la petición
    completa. Split 4.884 / 1.555 / 1.561 con cortes 2025-03-14 / 2025-08-07, iguales a los
    del original.
  - El modelo se guarda **solo** en el run de MLflow (`model/modelo_excedentes.joblib`).
  - `/predict` con ese `mlflow_run_id` usa el modelo del usuario. Por ejemplo, en caso_001 da
    122,27 kg frente a 130,09 kg del base; el MAE sobre test calculado vía API es 25,2517 kg y
    coincide con el que devuelve `/train`.
  - El modelo base sirve exactamente lo mismo después del reentreno.

### Comportamiento de errores (servidor real)

| Petición | Esperado | Obtenido |
|---|---|---|
| inline con `cantidad_mp_asignada_kg = 0` | 422 (esquema, `gt=0`) | 422 ✅ |
| inline sin `turno` | 422 (esquema) | 422 ✅ |
| batch sin la columna `indice_cadena_frio` | 422 `SurplusInputContractError` | 422 ✅ |
| batch del 2025-11-14 con 1 orden con MP = −10 | 200; esa orden en `errors[]` y las otras 21 con lista diaria | 200 ✅ (21 predicciones, 1 error) |
| batch con todas las órdenes MP ≤ 0 | 422 `NonPositiveAssignedRawMaterialError` | 422 ✅ |
| `/train` sin `mlflow_run_id` / con `"  "` | 422 | 422 / 422 ✅ |
| `/train` con CSV sin `excedente_post_transformacion_kg` | 400 (`ValueError`) | 400 ✅ |
| `/predict` con un run de MLflow vacío | 422 `UserModelUnavailableError`, sin caer al modelo base | 422 ✅ |

## Reproducción completa del test entregado (adicional a los golden cases)

`/predict` batch sobre `data/splits/test.csv` (1.561 órdenes) frente a
`data/predictions/test_predictions.csv` del equipo de IA:

| Campo | Resultado |
|---|---|
| `excedente_estimado_kg`, `excedente_estimado_pct_mp_asignada`, `umbral_relevancia_kg`, `kg_sobre_necesidad_estimada`, `excedente_observado_kg_solo_auditoria` | Δ máx **0,0** |
| `id_orden`, `fecha_produccion`, `familia_producto`, `supera_umbral_relevancia`, `rango_dia`, `revisar`, `accion_sugerida` | **0** discrepancias |
| Órdenes marcadas para revisión | 290, igual que la entrega |

Con scikit-learn 1.5.2, el plugin reproduce la salida del modelo entregado **bit a bit**.

## Correctitud (golden dataset)

Tolerancia usada: `tolerance_kg = 2 × MAE relativo × cantidad_mp_asignada_kg`, con MAE relativo
= **2,1317 pp** de la MP asignada (memoria Tabla 17, `final_model_metrics.json`). Se aplica sobre
`excedente_estimado_kg`. Los campos deterministas (umbral, supera_umbral, kg sobre necesidad,
% MP, y en batch `rango_dia`, `revisar` y `accion_sugerida`) se exigen **exactos**. La columna
"Real" es el excedente observado del dataset: solo es contexto y no puntúa.

| Caso | Orden | Por qué | Esperado (kg) | Obtenido (kg) | Diferencia | Tolerancia | Real (kg) | ¿OK? |
|---|---|---|---|---|---|---|---|---|
| caso_001 | OP-006440 | revisar, `ajustar_cantidad_liberada` | 130,09 | 130,09 | 0,00 | 42,63 | 116,80 | ✅ |
| caso_002 | OP-006457 | revisar, `adelantar_consumo_mp_vida_corta` | 88,78 | 88,78 | 0,00 | 44,34 | 87,62 | ✅ |
| caso_003 | OP-006495 | revisar, `buscar_orden_compatible_72h` | 124,75 | 124,75 | 0,00 | 42,63 | 139,04 | ✅ |
| caso_004 | OP-006462 | revisar, `revisar_estado_mp` | 223,25 | 223,25 | 0,00 | 98,06 | 362,75 | ✅ |
| caso_005 | OP-006739 | peor error del test (memoria 7.3) | 62,87 | 62,87 | 0,00 | 88,47 | 466,06 | ✅ |
| caso_006 | OP-006641 | excedente estimado alto | 478,66 | 478,66 | 0,00 | 110,85 | 581,45 | ✅ |
| caso_007 | OP-006707 | MP asignada mínima | 13,62 | 13,62 | 0,00 | 17,05 | 6,29 | ✅ |
| caso_008 | OP-006729 | MP asignada máxima | 384,17 | 384,17 | 0,00 | 115,11 | 491,89 | ✅ |
| caso_009 | OP-006442 | estimado mínimo (0 kg) | 0,00 | 0,00 | 0,00 | 40,08 | 0,00 | ✅ |
| caso_010 | OP-006448 | vida útil mínima | 72,97 | 72,97 | 0,00 | 22,38 | 58,75 | ✅ |
| caso_011 | OP-007073 | familia bacon | 39,13 | 39,13 | 0,00 | 46,90 | 35,78 | ✅ |
| caso_012 | OP-007269 | familia chorizo | 1,64 | 1,64 | 0,00 | 46,90 | 1,83 | ✅ |
| caso_013 | OP-007243 | familia jamon_cocido | 72,56 | 72,56 | 0,00 | 40,50 | 51,73 | ✅ |
| caso_014 | OP-007219 | familia mortadela | 128,34 | 128,34 | 0,00 | 60,75 | 114,20 | ✅ |
| caso_015 | OP-007228 | familia salchicha | 57,20 | 57,20 | 0,00 | 46,90 | 0,00 | ✅ |
| caso_016 | OP-007260 | familia salchichon | 0,00 | 0,00 | 0,00 | 33,26 | 0,00 | ✅ |
| caso_017 | OP-006467 | no supera el umbral | 41,88 | 41,88 | 0,00 | 80,15 | 0,00 | ✅ |
| dia_2025-11-14 | 22 órdenes (batch) | lista diaria completa | revisar: OP-007503, OP-007502 | ídem | Δ máx 0,00 | — | — | ✅ |
| dia_2025-09-12 | 19 órdenes (batch) | lista diaria completa | revisar: OP-006834, OP-006841 | ídem | Δ máx 0,00 | — | — | ✅ |
| dia_2025-10-22 | 1 orden (batch) | día de una orden bajo el umbral | revisar: ninguna | ídem | Δ máx 0,00 | — | — | ✅ |

**Resultado: 20/20 casos dentro de tolerancia**, todos con diferencia 0,00 kg y los campos
deterministas exactos. Ningún caso falló, así que no hubo que investigar fallos ni se ajustó la
tolerancia.

Nota de interpretación: la tolerancia mide la **fidelidad del plugin al modelo entregado**, no
la precisión del modelo frente a la realidad. caso_005 lo muestra: el plugin reproduce exacto
el estimado del equipo de IA (62,87 kg), pero el excedente real fue de 466,06 kg, una
infraestimación de 403 kg del propio modelo (KI-13). Esa limitación es del modelo, no de la
integración.

## Reentrenamiento: reproducción de las métricas declaradas

| Métrica (test) | Memoria / `final_model_metrics.json` (sklearn 1.9.1) | `/train` del plugin (sklearn 1.5.2) | Código original con sklearn 1.9.1 |
|---|---|---|---|
| MAE (kg) | 25,3619 | 25,2518 | 25,3619 (exacto) |
| RMSE (kg) | 37,9470 | 37,8578 | — |
| R² (kg) | 0,7366 | 0,7378 | — |
| Sesgo (kg) | +0,7288 | −0,0036 | +0,7288 (exacto) |
| MAE relativo (pp) | 2,1317 | 2,1253 | 2,1317 (exacto) |
| Captura K=2 (modelo / regla / oráculo) | 42,79 % / 24,91 % / 46,52 % | 42,89 % / 24,91 % / 46,52 % | 42,79 % (exacto) |
| MAE relativo validación (pp) | 2,1600 | 2,1645 | 2,1600 (exacto) |

El refit porta literalmente el split, el pipeline, los hiperparámetros y las fórmulas de
métricas del original (`_vendor/trainer_core.py` es una copia literal de `trainer.py`). Con
scikit-learn 1.9.1 ese mismo código reproduce las métricas declaradas a precisión completa. Con
el pin del repo (1.5.2) los árboles de HistGradientBoosting salen ligeramente distintos y las
métricas difieren en la 2.ª-3.ª cifra decimal. Los 4 criterios de aceptación pre-registrados
siguen cumpliéndose: captura/regla 1,72 ≥ 1,20; captura/oráculo 0,92 ≥ 0,85; |sesgo|/media
≈ 0 ≤ 5 %. La diferencia la causa **solo la versión de la librería** (KI-03) y afecta solo a
`/train`. La inferencia del modelo base es exacta.

## Revisión de la PR #53 (2026-12-04)

La revisión de la PR detectó tres fallos de la integración. Ninguno afecta a la fidelidad del
modelo servido. Los tres se han corregido y se han comprobado contra el servidor real (uvicorn
con MLflow sqlite):

| Comentario | Antes | Ahora |
|---|---|---|
| Batch: un valor no numérico en una columna numérica (día 2025-11-14, una celda cambiada) | 500 para todo el lote (`TypeError` en `add_model_features` o `ValueError` del imputador) | 200: esa orden va a `errors` con la columna afectada (`"Valor no numérico en cantidad_mp_asignada_kg."`) y las otras 21 tienen lista diaria. Probado con `cantidad_mp_asignada_kg = "abc"` y con `vida_util_restante_dias = "5 dias"` |
| Batch con todas las órdenes no numéricas | 500 | 422 `SurplusInputContractError`, que indica la fila y la columna |
| `/train` con 3 fechas y una sola orden en el día de test | 200, con el modelo guardado en MLflow y métricas degeneradas (R² null, WAPE ≈ 4,7e10) | 400 antes de entrenar: "deja splits con menos de 2 órdenes: {'test': 1}"; el run de MLflow queda sin artefactos |
| Golden test unitario | Solo los casos inline, con la tolerancia del manifest (17-115 kg) | Inline con ±0,01 kg (la API redondea a 0,01) y comparación exacta de los demás campos. Ahora también cubre los 3 días batch: mismas órdenes, kg ±0,01 y `rango_dia`/`revisar`/`accion_sugerida` exactos. Se salta si no están en local el artefacto o el `test.csv` entregado |

- En batch, las columnas numéricas se convierten con `pd.to_numeric(errors="coerce")`. Las
  celdas vacías siguen como NaN y el pipeline las imputa, como en el original.
- `/train` exige al menos 2 órdenes en cada split (`TRAIN_MIN_ORDERS_PER_SPLIT`), porque con 1
  muestra R² no está definido. Además añade un aviso en `notes` si alguna métrica sale no finita
  o si el excedente real de un split suma 0 kg; en ese caso el WAPE no es interpretable.
- Con estos cambios la inferencia sigue siendo exacta: las 1.561 órdenes del test coinciden con
  `test_predictions.csv` (Δ máx. 0,0 kg; `rango_dia`, `revisar`, `accion_sugerida` y orden de
  filas iguales).
- Tests de ml29: 33 (antes 27), incluidos los del golden batch, que aquí se ejecutaron. Suite
  completa: 1.698 passed, 47 skipped. flake8 limpio y pylint 10.00 en el plugin y su test.

## Hallazgos y decisiones pendientes (detalle en `inbox/a29/manifest.yaml` → `known_issues`)

1. **KI-01 — Título frente a lo entregado (requiere decisión).** El caso de uso habla de "ANN y
   ENN para la optimización de costes", pero lo entregado es un HistGradientBoosting que estima
   el excedente, más reglas de priorización. No hay ENN ni optimizador, y la propia memoria lo
   reconoce. Hay que decidir el título de las fichas y si el entregable cubre el caso contratado.
2. **KI-02 — Datos 100 % sintéticos.** Ninguna cifra (captura del 42,8 %, 1,72× la regla de
   balance) acredita reducción real de excedente ni ahorro.
3. **KI-03 — scikit-learn 1.9.1 frente al pin 1.5.2.** Inferencia exacta y `/train` con
   desviaciones menores (tabla anterior). Si cambia el pin, hay que repetir esta verificación.
4. **KI-04 — Alias del módulo pickle** `src.data_processing.preprocess`. El servicio de
   explicabilidad necesitará el mismo alias para cargar el artefacto base.
5. **KI-05 / KI-06 — Inline frente a batch.** La lista diaria real solo existe en batch. K=2 y el
   umbral vienen fijos en el artefacto; la memoria dice que K "la fija el cliente", y exponerlo
   sería una ampliación de producto.
6. **KI-07 — Trazabilidad.** Los commits que cita la memoria (`d1889f1`, `72f5802`) no existen en
   el `.git` entregado (v3.1 = `1247709`, pre-registro `1036e1d`).
7. **KI-10 — Estructura de la entrega.** Llegó como `Codigo/` y `Entregable/` (con mayúscula); se
   renombró a minúsculas para que `.gitignore` también lo excluya en Linux.

## Estado final

**LISTO PARA PR** en lo técnico: checklist en verde y 20/20 golden cases exactos. Antes de abrir
el PR hace falta **revisión humana** de KI-01 (alcance y título), copiar el artefacto a S3 y
validar el contenido de las fichas.

## QA en INT (2026-12-10): fechas exportadas por la plataforma

**Síntoma:** la predicción por lotes desde la plataforma fallaba con `ORCH_PREDICT_FAILED` y el
mensaje "Cannot subtract tz-naive and tz-aware datetime-like objects".

**Causa:** la plataforma guarda las columnas de fecha de una fuente de datos como fecha-hora ISO
8601 en UTC y así las exporta al CSV del lote y del entrenamiento (`"2025-08-07T00:00:00.000Z"`).
`add_model_features` (código entregado) resta `Timestamp("2024-01-01")`, sin zona, a la columna
ya convertida, que lleva zona. Con fechas `YYYY-MM-DD` (los CSV del equipo de IA y los tests) no
ocurría.

**Arreglo:** `inference.normalize_dates` reduce `fecha_produccion` a su día natural antes del
código entregado, que no se modifica. Se aplica en lote, inline y entrenamiento. Los valores con
zona se pasan antes a `Europe/Madrid`, así que una medianoche UTC (`00:00Z`) y una medianoche
local guardada en UTC (`22:00Z` o `23:00Z` del día anterior) dan el mismo día programado. Los
valores que no son fechas siguen igual que antes.

**Comprobación:**
- Los tres días dorados, exportados como lo hace la plataforma, dan las mismas 42 predicciones,
  posiciones, marcas de revisión y acciones que con fechas simples. El test dorado de lotes cubre
  ahora los dos formatos.
- Hay tests nuevos para la normalización y para lote y entrenamiento con fechas de la plataforma.
- Suite completa: 1.790 passed.
