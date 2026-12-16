# Verificación — a47 (m47-dnsl-fallas-maquinaria-pasteurizado)

> **[RENOMBRADO 2026-10-06]** Nomenclatura alineada con el estándar `mlNN_<sector>_<desc>` del resto de plugins: `m47_dnsl_fallas_maquinaria_pasteurizado / m47-dnsl-fallas-maquinaria-pasteurizado` → `ml47_dairy_dnsl_pasteurization_fault_detection / ml47-dairy-dnsl-pasteurization-fault-detection`. La carpeta de artefactos (local y en S3) pasa de `artifacts/a47_dnsl_fallas_maquinaria_pasteurizado/` a `artifacts/ml47_dairy_dnsl_pasteurization_fault_detection/`. Las referencias a los nombres antiguos en el texto de abajo son históricas y corresponden a la fecha de cada ciclo.

> **[CORREGIDO 2026-10-07] /train.** El entrenamiento del plugin no era utilizable: asignaba a todos
> los ciclos la etiqueta del primero, calculaba las medias móviles mezclando ciclos, usaba
> hiperparámetros inventados, un split sin semilla ni test y métricas falsas (`f1_macro = accuracy`).
> Se ha reescrito `trainer.py` como port de los dos procedimientos entregados (`mode`: `fine_tune` por
> defecto, `full`). Verificación con datos reales del entregable:
>
> | Comprobación | Resultado |
> |---|---|
> | Split 70/15/15 por Cycle_ID vs `cycle_splits.json` | Idéntico (incluido el orden) |
> | 21 features derivadas vs `test_split.csv` (198.931 filas) | Diff. máx. 2,8e-7 |
> | Modelo base evaluado con el código nuevo (331 ciclos test) | Exact 0.9879 · Acc 0.9970 · P 0.9969 · R 0.9972 · F1 0.9970 (= memoria) |
> | `full` real (GPU, `hydraulic_10hz_raw.csv`, gemelo activo) | 1543/3086/331/331 ciclos · Exact 0.9940 · Acc 0.9985 · F1 0.9986 · 78 épocas, 80 s |
> | `fine_tune` real (`val_split.csv`, 231/50/50) | Exact 0.94 → 0.96 en sus 50 ciclos de test · backbone y modelo base intactos · 5 s |
>
> Tests: `tests/unit/test_ml47_training.py` (código real del trainer) y endpoints `/train` en
> `test_ml47_dairy_dnsl_pasteurization_fault_detection.py`.

> **[CORREGIDO 2026-10-07] Reanálisis contra el código original completo (`inbox/a47/codigo/`).**
> Se han corregido tres desviaciones respecto al original:
> (1) `/predict` por lotes fallaba con `KeyError` si el CSV venía en el formato bruto del banco
> (columna `Time` a 100 Hz); ahora se usa como `Time_Segundos`, como hace `predictor.py`;
> (2) el modelo se cargaba con `dropout_prob=0.5` en lugar del 0,2022 de `config.yaml`, y
> `fine_tune` entrenaba `dropout_final` con ese valor;
> (3) los tensores de entrenamiento no seguían el orden por `Cycle_ID` del original.
> Las cifras de `full` de la tabla anterior (Exact 0.9940, 78 épocas) corresponden al código previo.
>
> | Comprobación (datos reales) | Resultado |
> |---|---|
> | md5 de los 4 artefactos vs `models/artifacts` entregado | Idénticos |
> | Tensores train/val/test del plugin vs pipeline original (80 ciclos, ruido incluido) | Mismo orden, X diff máx. 2,3e-6, y idénticos |
> | Inferencia sobre `hydraulic_raw.csv` (50 ciclos, gemelo activo) vs `prediction_output.csv` | Clases idénticas, confianza diff máx. 1,2e-4 |
> | Inferencia sin gemelo vs `predictor.py` original (mismos ciclos) | Idéntica |
> | `full` real (GPU, `hydraulic_10hz_raw.csv`, gemelo activo) | Exact 0.9879 · Acc 0.9970 · P 0.9969 · R 0.9972 · F1 0.9970 (= modelo entregado), 89 épocas, 122 s |
> | `fine_tune` real (`val_split.csv`, 231/50/50) | Exact 0.96 · F1 0.985 · 8 épocas · modelo base intacto |
> | HTTP `/predict` batch con CSV bruto (`Time`) | 200, mismas predicciones que `predictor.py` |
>
> Tests nuevos en `tests/unit/test_ml47_training.py` (orden de tensores, ids de copias aumentadas,
> CSV con `Time`, dropout del modelo cargado). Suite completa: 736 passed.

**Fecha:** 2026-07-16
**Plugin:** `app/plugins/m47_dnsl_fallas_maquinaria_pasteurizado/`
**Manifest:** `inbox/a47/manifest.yaml` (15 golden_cases)
**Entorno:** WSL2, Python 3.10.12, torch 2.1.2+cu121 (device=cuda), scikit-learn 1.7.0

---

## Checklist técnico (Parte A)

- [x] **flake8**: 1 hallazgo menor — `mlflow_utils.py:78 F841 local variable 'last_error' is assigned to but never used`. Preexistente, no afecta a la correctitud. **No se corrigió** para respetar el alcance "no tocar app/plugins/" de esta tanda; queda anotado para revisión humana. **[RESUELTO 2026-10-02]** — `mlflow_utils.py` actual no tiene esa variable (flake8 limpio, 0 hallazgos); corregido en un cambio posterior a este informe.
- [x] **pytest** (`tests/unit/test_a47_...py -p no:flask`): **4/4 passed** (health, stats, predict_inline, predict_batch). ⚠️ Estos tests usan el `FakePlugin` del conftest: validan el **wiring HTTP + esquema Pydantic + mapeo de excepciones**, NO el modelo real.
- [x] **pylint** (`app/plugins/m47_.../`): **8.51/10**. Solo estilo (nombres `X_*` que replican el código original de forma intencionada, docstrings ausentes, `l_sup/l_pump/l_cool` sin usar). Sin issues de correctitud.
- [~] **pip-audit** (`requirements.txt`): 5 CVEs en 3 paquetes — `torch 2.11.0` (CVE-2025-3000), `setuptools 81.0.0` (PYSEC-2026-3447), `keras 3.12.3` (×3). **Preexistentes y a nivel de repo** (no introducidas por a47; `keras` ni siquiera lo usa este plugin). Flag para revisión transversal de dependencias.
- [x] **Carga + inferencia del plugin REAL**: artefactos copiados a `artifacts/a47_dnsl_fallas_maquinaria_pasteurizado/`; el plugin carga (`load()`) y ejecuta `predict_inline` y `predict_batch` correctamente sobre datos reales del test split.
  - Modo **inline**: verificado (ver Parte B).
  - Modo **batch**: smoke test con 2 ciclos (20, 210) → 2 predicciones correctas y coherentes con el golden.
- [~] **Arranque HTTP local (`main.py`) + curl**: **NO ejecutado**. El `main.py` completo no arranca en este WSL (dependencias pesadas de otros plugins ausentes). En su lugar se ejercitó el plugin por su ruta de código real (use-case → plugin), que es la lógica de producción sin la capa HTTP. Recomendado repetir health/predict/stats vía HTTP en un entorno con todas las dependencias.
- [~] **/train**: `manifest.training.supported = true` y el endpoint está registrado en `app/registry.py` (train_request/response cableados). **No se ejecutó un entrenamiento end-to-end** en local (proceso pesado y `train()` requiere `mlflow_run_id` + servidor MLflow para subir artefactos). Verificación del entrenamiento real pendiente de entorno con MLflow.

> Parte A en verde salvo los puntos marcados `[~]`, que son limitaciones del entorno local (no fallos del plugin) o hallazgos menores/preexistentes.

---

## Correctitud contra golden dataset (Parte B)

Fuente: `data/splits/test_split.csv` (331 ciclos, 601 filas/ciclo). Cada golden case = 1 ciclo completo (7 sensores × ~600 pasos @10Hz). `expected` = predicción real del modelo capturada en la extracción del manifest.
Verificación ejecutada contra el **plugin real** (`M47DnsFallMaquinariaPasteurizadoPlugin.predict_inline`), reconstruyendo la ventana de cada ciclo y comparando las 4 clases de componente.

**Tolerancia:** coincidencia **exacta** de clase (modelo de clasificación; `metrics_reported` no aporta MAE, por lo que la tolerancia numérica del 5 % por defecto no aplica — se exige match exacto de las 4 etiquetas). Orden de estados: `[Enfriador_Fouling, Valvula_Switch, Bomba_Leakage, Acumulador_Gas]`.

| Caso | Ciclo | Esperado | Obtenido | ¿OK? |
|---|---|---|---|---|
| cycle_020 | 20  | [2,0,0,0] | [2,0,0,0] | ✅ |
| cycle_023 | 23  | [2,0,0,0] | [2,0,0,0] | ✅ |
| cycle_210 | 210 | [2,0,2,0] | [2,0,2,0] | ✅ |
| cycle_211 | 211 | [2,2,2,1] | [2,2,2,1] | ✅ |
| cycle_219 | 219 | [2,2,2,0] | [2,2,2,0] | ✅ |
| cycle_231 | 231 | [2,1,2,0] | [2,1,2,0] | ✅ |
| cycle_233 | 233 | [2,1,2,0] | [2,1,2,0] | ✅ |
| cycle_251 | 251 | [2,0,1,0] | [2,0,1,0] | ✅ |
| cycle_254 | 254 | [2,2,1,0] | [2,2,1,0] | ✅ |
| cycle_256 | 256 | [2,2,1,0] | [2,2,1,0] | ✅ |
| cycle_270 | 270 | [2,1,1,0] | [2,1,1,0] | ✅ |
| cycle_275 | 275 | [2,1,1,0] | [2,1,1,0] | ✅ |
| cycle_282 | 282 | [2,0,1,0] | [2,0,1,0] | ✅ |
| cycle_294 | 294 | [2,2,0,0] | [2,2,0,0] | ✅ |
| cycle_303 | 303 | [2,1,0,0] | [2,1,0,0] | ✅ |

**Resultado: 15/15 casos reproducidos exactamente.** (Detalle numérico con confianzas en `outputs/a47/golden_results.json`.)

Nota sobre el caso 211: el `expected` es `[2,2,2,1]` mientras la etiqueta verdadera del ciclo es `[2,2,2,0]` — es un **error real del modelo** (falsa alarma de clase contigua en el acumulador, Sano→Warning), conservado a propósito. El plugin lo reproduce exactamente, que es justo lo que la verificación de reproducción debe comprobar. Coherente con el 98,79 % de Exact Match declarado.

---

## Estado final

**REQUIERE REVISIÓN HUMANA** — correctitud verificada en verde (15/15 golden), con los siguientes puntos para el revisor:

1. **Correctitud**: ✅ el plugin reproduce fielmente el pipeline original (inline y batch), 15/15 golden exactos.
2. **flake8 F841** en `mlflow_utils.py:78`: limpieza trivial pendiente (no se tocó por alcance). **[RESUELTO 2026-10-02]**
3. **HTTP end-to-end y `/train`** no ejercitados en local (limitación del entorno WSL / falta MLflow). Repetir en entorno completo antes del PR.
4. **pip-audit**: CVEs preexistentes de dependencias compartidas (torch/setuptools/keras) — decisión transversal, no específica de a47.
5. **BLOQUEANTE para producción (no para PR)**: métricas obtenidas sobre banco de laboratorio UCI (aceite, no leche). El modelo **requiere reentrenamiento/calibración con datos reales de planta** antes de cualquier despliegue. Advertido en manifest y en ambas fichas.

_Este skill no abre PR ni hace merge — el gate humano es el último paso._

---

## Actualización 2026-12-15 — ml47 absorbe a ml48 (XAI del caso de uso 48)

Igual que ml43 (43 + 44) y ml37 (37 + 39), modelo-47 pasa a ser **un solo plugin**:
`app/plugins/ml47_dairy_dnsl_pasteurization_fault_detection/` con la detección del 47 y, por ciclo, la XAI
del 48 (`xai.py`, `maintenance_actions.yaml`). El plugin `ml48_dairy_dnsl_critical_point_detection` se elimina.

| Cambio | Detalle |
|---|---|
| Contrato de predict | El de ml48, sin cambios para la plataforma: detección + `xai_result` / `xai_error` por ciclo; `include_xai` (true), `include_shap` (false), `include_cam` (inline), `n_samples` (batch), `apply_digital_twin` por petición |
| Base del código | ml47 (preprocesado con la columna `Time` del banco, alias de pickle `src.training.model`, trainer auditado) + XAI, fondo SHAP y validación de etiquetas 0/1/2 de ml48 |
| `/train` | El run de MLflow guarda además `shap_background.npy` y su meta (6 ficheros); predict con ese run usa su propio fondo SHAP |
| Artefactos | Los que servía ml48: mismos pesos (`5b087a2c…`), scaler regenerado con sklearn 1.5.2 (`1149dc17…`, mismos valores que el entregado `ddae8685…`), `shap_background.npy` (`21f4effe…`) y su meta |
| `/stats` | Métricas de referencia por componente (las que daba ml48), `task_type` `multi_label_classification_xai` |

Verificación con el plugin real y los artefactos reales (CPU):

| Comprobación | Resultado |
|---|---|
| Golden a47 (15 ciclos, batch e inline) | **PASS** — 15/15 clases y 15/15 confianzas (4 decimales) idénticas a `golden_results.json`; todas las filas con `xai_result` |
| Golden a48 (20 ciclos, `apply_digital_twin`) | **PASS** — 20/20 en batch e inline, `xai_result` en todas las filas |
| XAI local ciclo 123 con SHAP | **PASS** — 37/37 campos idénticos a `outputs/a47/datos_prueba/xai_cu48/expected_xai_local_cycle_123.json` |
| Tests ml47 (`test_ml47_dairy_dnsl_pasteurization_fault_detection.py`, `test_ml47_training.py`, `test_ml47_xai.py`) | **PASS** — 57/57 (incluye los tests de XAI y entrenamiento que eran de ml48) |
| Suite completa | **PASS** — 1777 passed |
| pylint (plugin, tests, registry, conftest) | **PASS** — sin mensajes nuevos (quedan 4 `unused-argument` previos de los fakes de ml37 en conftest) |

Fuera de este repo (ramas locales sin subir): orquestador 1.0.49 (`base_url` de modelo-47 →
`dairy-dnsl-pasteurization-fault-detection-model-svc`), front 1.4.53 (alias `modelo-48` → `modelo-47`),
overlays INT/PRO `dairy-dnsl-pasteurization-fault-detection-model` (sustituyen a `dnsl-fallas-maquinaria-model`)
y S3 de INT (carpeta `ml48_…` eliminada, artefactos completos en `ml47_…`). Fichas de modelo-47: las `a48_*`
(cubren 47 + 48), con la técnica regenerada para el nuevo `model_key`.
