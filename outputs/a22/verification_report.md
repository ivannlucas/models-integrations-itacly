# Verificación — ml22-dairy-raw-milk-price-forecast (a22)

Fecha: 2026-12-03 (comparación con el original en su entorno: 2026-12-04)
Plugin: `app/plugins/ml22_dairy_raw_milk_price_forecast/`
Manifest: `inbox/a22/manifest.yaml`
Entorno: WSL2 (Linux x86-64), Python 3.12, CPU de 12 hilos sin GPU (`CUDA_VISIBLE_DEVICES=`, como
los pods). Keras 3.15.1 con backend torch 2.13, xgboost 3.2.0, lightgbm 4.7.0, catboost 1.2.10,
scikit-learn 1.5.2, pandas 3.0.6, numpy 2.5.3. El entregable se entrenó con TensorFlow 2.21 /
Keras 3.15.1, xgboost 3.4.1 y scikit-learn 1.9.1 (Python 3.13, Xeon de 48 núcleos).
Para comparar con el original se creó aparte su entorno (`uv`, Python 3.13.15 +
`requirements-v15.txt`: TensorFlow 2.21.0, Keras 3.15.1, xgboost 3.4.1, scikit-learn 1.9.1) y se
ejecutó el script entregado sobre una copia del código. `requirements.txt` (TensorFlow 2.20,
Python 3.11) es el de las líneas v13 y ARIMAX, que no se integran.

> **Resumen.** La integración sirve `milk_v15`, el modelo principal de leche del entregable
> (artefacto `milk_v15_prod_20261005_180837`, copiado bit a bit). La predicción vigente de la
> memoria (Tabla 18) sale **exacta** por el servidor real (45,15 / 45,03 / 43,23 €/100L). El camino
> de inferencia del plugin reproduce las **1.248 predicciones de holdout** del walk-forward
> entregado con diferencia máxima de 2e-6 €/100L, y el dataset reconstruido desde las fuentes es
> idéntico al del entrenamiento. `/train` reentrena con el esquema de producción y publica una
> versión nueva del modelo base (`BASE_ARTIFACT_FOLDER`), en ~3,5 min y 0,6 GiB.
> El walk-forward completo con el reentreno del plugin cae dentro de la variabilidad por semilla del
> propio original, ejecutado aquí en su entorno (Python 3.13, `requirements-v15.txt`): a 12 semanas,
> MAE 0,94-1,02 frente a 0,90-1,00 del original con las mismas tres semillas. El original reproduce
> el artefacto entregado **exactamente** (diferencia 0,0) con la semilla 42, que es la más favorable
> de las tres. **Listo para PR.**

## Checklist técnico

- [x] **flake8** (`flake8 . --extend-exclude=dist,build,.venv,inbox/*/codigo,artifacts --show-source --statistics`):
      **0 errores**. Los 2 avisos que había en scripts de datos de prueba de otros modelos
      (`outputs/a08/…/generar_datos_prueba.py` E128 y `outputs/a26/…` E741) se corrigieron en esta
      rama (sangría y nombre de variable, sin cambio de comportamiento).
- [x] **pytest** `tests/unit/ --cov=app`: **1732 passed, 0 failed** (10 min 15 s), cobertura total
      75 %; el plugin ml22, **96 %** (970 sentencias, 41 sin cubrir: sobre todo ramas de error de
      formato en `sources.py`).
      Tests de ml22:
  - `test_ml22_dairy_raw_milk_price_forecast.py` (16): lectura de fuentes y formatos de la
    ingesta, calendario semanal con leche publicada (mes M disponible el día 1 de M+2), features,
    Tabla 18, filtro de horizontes, batch con fuentes desactualizadas, reconstrucción del dataset,
    corte sin historial, `fold_specs`, historial insuficiente para entrenar y un reentreno
    reproducible con presupuesto reducido (sin importar TensorFlow).
  - `test_ml22_base_promotion.py` (6): `BASE_ARTIFACT_FOLDER` declarado, `load_for_training` no
    carga nada, la versión nueva lleva los folds y las fuentes, los meses provisionales de la
    versión anterior no se heredan, fuentes inválidas rechazadas antes de entrenar o publicar, y
    subida al run de MLflow (su fallo es un aviso, no un error).
  - `test_base_reload_per_model.py::test_ml22_reloads_the_promoted_base_with_its_sources`:
    reentreno real (2 epochs, 20 árboles) + recarga del contenedor sirviendo la versión nueva.
  - Aislamiento de modelos de usuario (`test_user_model_isolation.py`) y contrato de persistencia
    (`test_mlflow_persistence_contract.py`, ml22 en el conjunto que promueve la base).
- [x] **pylint** `app/plugins/ml22_dairy_raw_milk_price_forecast/ --disable=import-error`:
      **10.00/10**. Los `disable` son puntuales y comentados (`too-many-locals/arguments` en las
      funciones portadas del entrenamiento e inferencia originales, `import-outside-toplevel` de
      las librerías pesadas).
- [x] **pip-audit** `-r requirements.txt`: 1 vulnerabilidad, `setuptools==80.9.0`
      (PYSEC-2026-3447 / GHSA-xmj3-9gf7-h52w), ya presente en `main`. ml22 no añade dependencias.
- [x] **Arranque local** (`MODEL=ml22-dairy-raw-milk-price-forecast STORAGE_BUCKET= uvicorn main:app`,
      sin S3): registro con 39 modelos; `/health` `loaded: true` (carga en 0,6 s).

| Endpoint / caso | HTTP | Resultado |
|---|---|---|
| `GET /health`, `GET /stats` | 200 | `task_type regression_timeseries`, `base_version v0`, contadores de latencia |
| `POST /predict` inline `as_of 2026-10-05` | 200 | Tabla 18 exacta (3 horizontes), avisos de dato provisional y de mes objetivo = mes actual a 4w |
| `POST /predict` batch con ZIP de las fuentes | 200 | Tabla 18, `fecha_corte` = hoy, las 4 fuentes marcadas desactualizadas y aviso correspondiente |
| batch con `data_path` inexistente | 422 | `SourceDataError` |
| inline `as_of 2006-02-01` | 422 | `InsufficientHistoryError` (menos de 13 semanas) |
| inline `horizons ["8w"]` | 422 | validación del DTO |
| `POST /train?wait=false` | 501 | modelo que promueve su base: solo entrenamiento síncrono |
| `POST /train` con el ZIP y `as_of 2026-10-05` | 200 | 161 s; publica **v1** y el servidor pasa a servirla (45,06 / 46,19 / 42,68) |
| `POST /rollback` | 200 | vuelve a **v0**: Tabla 18 de nuevo |

Tras la prueba se borraron `versions/` y `current.json` de la copia local y se volvieron a
comprobar los md5 de los 27 ficheros del artefacto frente al manifest.

- [x] **/train → 200 con métricas** (`manifest.training.supported: true`): `TrainResponse` con
      `h4w/h12w/h26w` (`val_internal_mae`, `val_internal_mae_persistence`, `component_mae`,
      `ensemble_weights`, `drnn_epochs`, `n_train_sub`, `n_val_internal`, `trained_until`),
      `n_weeks`, `first_week`, `last_week`, `as_of`, `training_time_s`, `base_version` y
      `upload_warning`, como declara `training.metrics_returned`.

## Correctitud (golden dataset)

Los casos salen de la memoria (Tabla 18) y de los ficheros de holdout del artefacto walk-forward
entregado (`milk_v15_wf_per_fold_20261005_180837/fold_models/<h>/fold_<i>/holdout_predictions.csv`),
sin valores inventados.

**1. Predicción vigente (Tabla 18), servidor real, inline `as_of 2026-10-05`.** Tolerancia
0,005 €/100L (la memoria redondea a 2 decimales).

| Caso | Esperado | Obtenido | Diferencia | ¿OK? |
|---|---|---|---|---|
| tabla18_4w (ref. 2026-10-03 → 2026-10-31, mes 2026-08) | 45,15 | 45,15 (Δ +0,099) | 0 | ✅ |
| tabla18_12w (→ 2026-12-26, mes 2026-10) | 45,03 | 45,03 (Δ −0,017) | 0 | ✅ |
| tabla18_26w (→ 2027-04-03, mes 2027-02) | 43,23 | 43,23 | 0 | ✅ |

Coinciden también `fecha_referencia` 2026-10-03, precio de partida 45,05 (agosto de 2026) y
`dato_provisional_en_entrada: true`.

**2. Fidelidad de la inferencia sobre el walk-forward entregado.** El camino de inferencia del
plugin (`predict_delta_at_indices` con los recortes de cada fold, Keras sobre torch y la capa de
atención reescrita) carga los 24 folds del artefacto walk-forward y predice sus holdouts.
Tolerancia 1e-3 €/100L, la del `--self-check` original.

| Caso | Esperado | Obtenido | Diferencia | ¿OK? |
|---|---|---|---|---|
| wf_4w_f1 (2012-01-28) | 32,624347 | 32,624346 | 8,1e-7 | ✅ |
| wf_4w_f3 (2015-07-11) | 29,351833 | 29,351834 | 8,4e-7 | ✅ |
| wf_4w_f5 (2018-12-22) | 31,737764 | 31,737764 | 3,0e-7 | ✅ |
| wf_4w_f7a (2022-06-04) | 41,042668 | 41,042667 | 7,1e-7 | ✅ |
| wf_4w_f7b (2022-12-31) | 54,147054 | 54,147055 | 5,6e-7 | ✅ |
| wf_4w_f8 (2024-02-24) | 50,473081 | 50,473079 | 2,0e-6 | ✅ |
| wf_12w_f1 (2012-03-24) | 30,949748 | 30,949746 | 2,3e-6 | ✅ |
| wf_12w_f3 (2015-08-08) | 28,914590 | 28,914590 | 3,1e-7 | ✅ |
| wf_12w_f5 (2018-12-22) | 31,543084 | 31,543085 | 1,0e-6 | ✅ |
| wf_12w_f7a (2022-05-07) | 39,408230 | 39,408230 | 2,4e-7 | ✅ |
| wf_12w_f7b (2022-12-03) | 53,884832 | 53,884832 | 2,4e-8 | ✅ |
| wf_12w_f8 (2024-01-13) | 50,829705 | 50,829704 | 7,2e-7 | ✅ |
| wf_26w_f1 (2012-06-30) | 31,097385 | 31,097385 | 3,1e-7 | ✅ |
| wf_26w_f3 (2015-09-19) | 28,734720 | 28,734720 | 4,5e-7 | ✅ |
| wf_26w_f5 (2018-12-08) | 30,771948 | 30,771949 | 1,2e-6 | ✅ |
| wf_26w_f7a (2022-02-26) | 39,078172 | 39,078172 | 2,9e-7 | ✅ |
| wf_26w_f7b (2022-09-24) | 43,520578 | 43,520577 | 8,6e-7 | ✅ |
| wf_26w_f8 (2023-10-07) | 46,883092 | 46,883091 | 5,1e-7 | ✅ |

Sobre las **1.248 filas completas** (8 folds × 52 semanas × 3 horizontes): diferencia máxima
1,87e-6 / 1,93e-6 / 1,96e-6 €/100L (4w/12w/26w).

**3. Reconstrucción del dataset.** El plugin, con las fuentes empaquetadas y corte 2026-10-03,
reconstruye `reduced_dataset.csv` del artefacto: 1.081 × 49, 2006-01-21 a 2026-10-03, mismas
columnas y en el mismo orden, diferencia máxima **5,7e-14** (tolerancia 1e-6). ✅

Tolerancia usada: 0,005 €/100L (Tabla 18, redondeo de la memoria) y 1e-3 €/100L (holdouts, la del
`--self-check` original); no se usa la tolerancia por defecto del 5 %.
**Resultado: 22/22 casos dentro de tolerancia (3 Tabla 18 + 18 holdouts + 1 dataset).**

## Reentreno (`training.py` frente a `train_v15_milk_price_regression_reduced.py`)

Mismo dataset, mismos índices de `train_sub` / `val_internal` (80/20), mismas semillas
(42 + 100·h + i: 442 / 1242 / 2642), mismos hiperparámetros, recorte IQR por fold y pesos inversos
al MAE. Cambia el backend de la GRU (torch en lugar de TensorFlow): con la misma semilla los
generadores aleatorios de los dos backends producen números distintos, así que no hay paridad bit a
bit. La comparación válida es estadística, contra el original con varias semillas (abajo).

| Comprobación | Resultado |
|---|---|
| Duración y memoria (CPU 12 hilos, cgroup `MemoryMax=8G`, servidor cargado + reentreno) | **205 s**; pico **0,60 GiB** (cabe en el pod de 2 GiB). Memoria Tabla 7: 502 s en el Xeon de 48 núcleos |
| Reproducibilidad (dos ejecuciones) | Ficheros, métricas y predicciones **idénticos** |
| No importa TensorFlow | Comprobado: el serializador de Keras lo importaba solo para un `isinstance` (+460 MB de RSS); se evita sin cambiar el `.keras` guardado |
| `val_internal` del modelo entregado (calculado con la inferencia del plugin) | MAE 0,665 / 1,629 / 3,740 €/100L; persistencia 0,848 / 2,406 / 4,675 |
| `val_internal` del reentreno del plugin (as_of 2026-10-05, mismas fuentes) | MAE 0,701 / 1,667 / 3,668 €/100L; persistencia **idéntica** (mismos índices) |
| Pesos del ensemble | Entregado 0,24-0,27 por componente; plugin 0,24-0,26. Epochs de la GRU 28 / 23 / 51 |
| Predicción vigente con el modelo reentrenado | 45,06 / 46,19 / 42,68 frente a 45,15 / 45,03 / 43,23 del entregado |

### Walk-forward completo con el reentreno del plugin

Se ejecutó el esquema walk-forward del original (8 folds × 52 semanas por horizonte, mismas
fuentes, corte 2026-10-05) con `training.train_milk_model(scheme="walkforward")` y se comparó con
el artefacto `milk_v15_wf_per_fold_20261005_180837` entregado. Los índices de `train_sub`,
`val_internal` y holdout y los valores reales coinciden en los 24 folds. Duración: 20 min en CPU.

| Horizonte | MAE plugin | MAE memoria (Tabla 13) | Persistencia | Reducción plugin | Folds que ganan a la persistencia (plugin / original) | MAPE plugin |
|---|---|---|---|---|---|---|
| 4w | **0,441** | 0,460 | 0,552 | −20,2 % | 6/8 / 7/8 | 1,12 % |
| 12w | **1,022** | 0,896 | 1,524 | −32,9 % | 8/8 / 8/8 | 2,39 % |
| 26w | **1,900** | 1,818 | 2,642 | −28,1 % | 8/8 / 8/8 | 4,26 % |

MAE medio por componente (plugin / original; el original coincide con la Tabla 9 de la memoria):

| Horizonte | DRNN | XGBoost | LightGBM | CatBoost | Ensemble |
|---|---|---|---|---|---|
| 4w | 0,436 / 0,485 | 0,473 / 0,487 | 0,466 / 0,466 | 0,443 / 0,460 | 0,441 / 0,460 |
| 12w | 1,080 / 0,982 | 1,122 / 0,913 | 1,043 / 0,962 | 1,028 / 0,932 | 1,022 / 0,896 |
| 26w | 2,267 / 2,153 | 1,902 / 1,953 | 1,888 / 1,868 | 1,933 / 1,852 | 1,899 / 1,818 |

**Investigación de la diferencia a 12 semanas.** Con la semilla 42 el MAE a 12 semanas queda un
14 % por encima del publicado. No es un golden case ni tiene tolerancia que ajustar, pero no se da
por bueno sin investigar.

1. **No es la inferencia ni los datos.** La inferencia del plugin reproduce los 1.248 holdouts del
   original a 2e-6, y el dataset, los índices y los valores reales de los folds son idénticos.
2. **El original es reproducible en esta máquina.** Se creó aparte el entorno del README
   (Python 3.13.15, `requirements-v15.txt`: TensorFlow 2.21.0, Keras 3.15.1, xgboost 3.4.1,
   scikit-learn 1.9.1) y se ejecutó el script entregado sin modificar sobre una copia del código
   (`--eval-scheme walkforward --outliers per_fold --ensemble ml`, CPU, 7 min). Reproduce el
   artefacto `milk_v15_wf_per_fold_20261005_180837` **exactamente**: los 24 folds, los cuatro
   componentes y el ensemble con diferencia 0,0, y el mismo `results_v15_milk_reduced.json`.
   Es el criterio de reproducción del README (mismas métricas y mismo sha256 de las entradas).
3. **Variabilidad por semilla del propio original.** Se repitió el original cambiando solo
   `training.random_seed` de `config.yaml` (43 y 44); las semillas por fold (42 + 100·h + i
   desplazadas) son las mismas que en el plugin:

   | Horizonte | Original TF 42 / 43 / 44 | Plugin torch 42 / 43 / 44 | Persistencia |
   |---|---|---|---|
   | 4w | **0,460** / 0,417 / 0,469 | 0,441 / — / — | 0,552 |
   | 12w | **0,896** / 1,003 / 0,957 | 1,022 / 0,960 / 0,942 | 1,524 |
   | 26w | **1,818** / 1,768 / 1,884 | 1,900 / — / — | 2,642 |

   A 12 semanas el original va de 0,896 a 1,003 y el plugin de 0,942 a 1,022: los rangos se
   solapan, con medias de 0,952 y 0,975. El fold 7 (escalada de 2022) es el que más se mueve:
   3,99 / 4,36 / 4,30 en el original y 4,68 / 4,18 / 4,01 en el plugin. A 4 semanas el plugin cae
   dentro del rango del original; a 26 semanas queda en el borde (1,900 frente a un máximo de
   1,884 con tres semillas). La semilla 42, la publicada en la memoria, es la mejor de las tres a
   12 semanas.
4. **Conclusión.** El reentreno del plugin es estadísticamente equivalente al original. La
   impresión inicial de una desventaja sistemática a 12 semanas venía de comparar varias semillas
   del plugin con una única semilla del original, la más favorable. Con cualquiera de las seis
   ejecuciones se cumplen los criterios de la memoria: MAPE a 4 semanas ≤ 1,5 % y menos error que
   la persistencia en los tres horizontes (8/8 folds a 12 y 26 semanas).

Consecuencia: el modelo **servido** es el entregado y reproduce exactamente la memoria. Las métricas
publicadas corresponden a una sola semilla; con otras, el propio original da a 12 semanas hasta un
12 % más de error. Conviene que el equipo de IA lo tenga en cuenta al leer la Tabla 13 y al fijar el
MAE de validación de referencia del criterio de reentreno (0,46 / 0,90 / 1,82).

## Hallazgos sobre el código original (detalle en `known_issues` del manifest)

- **El script de entrenamiento entregado no es el que registran los manifiestos.** Los cinco
  `run_manifest.json` de milk_v15 (producción, walk-forward, confirmación y las dos evidencias de
  selección) guardan el sha256 `183e2072…` de `train_v15_milk_price_regression_reduced.py`; el
  fichero entregado da `4c3b5842…`, y no es por finales de línea ni por BOM. Al ejecutarlo se
  reproduce el walk-forward entregado con diferencia 0,0, así que el cambio no afecta a los
  números, pero el criterio de reproducción del README (sha256 del script) no se cumple. Las
  entradas (`weekly_features_reduced.csv`, `weekly_target_price.csv`) y `config.yaml` sí coinciden.
  Pedir al equipo de IA que confirme qué cambió después del 05/10/2026.
- `config/config.yaml` describe todavía v14/v13/ARIMAX; los hiperparámetros de milk_v15 son
  constantes del script de entrenamiento (KI-09). El plugin los copia a `constants.py`.
- En el `.docx` algunas celdas de las Tablas 13 y 16 salen vacías al extraer el texto. Las cifras
  se toman de `report.json`, que coincide con el texto de la memoria (KI-11).
- Los límites IQR del modelo de producción salen de `train_sub` (hasta ~2022): las medias móviles
  de la leche quedan acotadas en torno a 37 €/100L. Es comportamiento del modelo, ya reflejado en
  sus métricas (KI-10, memoria §10.1).

## Cambios del plugin frente al original (deliberados)

- Keras 3 con backend torch en vez de TensorFlow. `TemporalAttention` se reescribe con
  `keras.ops`, con la misma fórmula y los mismos nombres de pesos, para cargar los `.keras`
  entregados (KI-02).
- Semillas locales (inicializadores, dropout y barajado de `fit` dentro de
  `torch.random.fork_rng`) en vez de `set_global_seed`, y sin `clear_session()`: `/train` corre
  dentro del proceso que sirve y no debe tocar su estado global.
- Solo el esquema `final` en `/train`. El walk-forward y la confirmación son evidencia de
  validación, no producen el modelo servido; el plugin conserva el esquema walk-forward solo para
  esta verificación.
- `as_of` opcional en `TrainRequest` y en inline (el original usa «hoy» o `--as-of`). El batch usa
  hoy porque el caso de uso genérico no reenvía filtros a `predict_batch`.
- La ingesta (Excel del MMO, CSV de Investing.com, control de revisiones y meses provisionales) no
  se ejecuta en el servicio: el entorno controlado envía los ficheros canónicos (KI-05).
- `outlier_bounds.json` y `data/milk_prices_status.json` se escriben siempre, aunque estén vacíos:
  una versión nueva del modelo base hereda los ficheros que no trae.
- Los `.keras` se guardan sin que Keras importe TensorFlow.

## Pendiente de acción humana

- Subir `artifacts/ml22_dairy_raw_milk_price_forecast/` completo (27 ficheros, md5 en el manifest,
  **incluida `data/`**: sin ella el modelo no predice en inline) a
  `s3://<STORAGE_BUCKET>/artifacts/fixed/ml22_dairy_raw_milk_price_forecast/`.
- Programar el reentreno desde el entorno controlado (ingesta + `/train` con el ZIP de fuentes),
  como en los demás modelos de serie temporal. La memoria lo recomienda cada trimestre, al menos
  una vez al año y tras revisiones del Observatorio sobre datos ya usados.
- Sin front, SHAP ni ODD: modelo de serie temporal con base versionada (decisión del 2026-10-15).

## Estado final

**LISTO PARA PR.** El checklist técnico está en verde para ml22 y los 22 casos de referencia están
dentro de tolerancia. La inferencia reproduce numéricamente el modelo entregado y el reentreno sigue
su procedimiento de producción. No hay casos silenciados ni tolerancias ajustadas.

Para revisión humana (no bloquea la integración):

1. Reentreno con backend torch: no es idéntico bit a bit al original, pero su walk-forward cae
   dentro de la variabilidad por semilla del original ejecutado en su entorno (a 12 semanas,
   0,94-1,02 frente a 0,90-1,00). La cifra publicada (0,896) es la de la semilla más favorable.
2. El script de entrenamiento entregado tiene un sha256 distinto del que registran los manifiestos,
   aunque produce los mismos números: pedir confirmación al equipo de IA.
3. Antes del primer reentreno programado, subir el artefacto a S3 (ver «Pendiente de acción
   humana»): sin `data/` el modelo no predice en inline.
