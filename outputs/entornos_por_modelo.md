# Entorno de librerías por modelo (una imagen por modelo)

Fecha: 2026-12-21 · Rama `feat/imagen-por-modelo` · Mecanismo y comandos: `deployment/images/README.md`.

## Qué cambia

Hasta ahora los 39 pods salían de **una sola imagen** con un único `requirements.txt`: cada modelo
se ejecutaba con las versiones de librerías de la plataforma, no con las de su equipo de IA. Ahora
cada plugin tiene su propio entorno:

- `app/plugins/<plugin>/requirements.in`: las librerías del equipo, cada una con su origen
  (`[equipo]`, `[artefacto]`, `[rango]`, `[rango→lock]`, `[plataforma]`).
- `requirements.txt` del plugin: lock exacto, generado con `deployment/images/compile_locks.sh`.
- `python-version`, la que declara el equipo o, si no la declara, la de sus notebooks. Cada pod
  lleva su propio Python; el del nodo no interviene.

  | Python | Modelos |
  |---|---|
  | 3.10.22 | ml2, ml3, ml4, ml7, ml10, ml13, ml16, ml18, ml34, ml37, ml38, ml41, ml46 |
  | 3.11.17 | ml14, ml19, ml24, ml31, ml33, ml36, ml43, ml45 |
  | 3.12.16 | ml1, ml5, ml6, ml8, ml9, ml17, ml23, ml26, ml28, ml30, ml40 |
  | 3.13.16 | ml15, ml21, ml22, ml25, ml29, ml35, ml47 |

- La imagen solo sirve su modelo: `main.py` no arranca si `MODEL` no coincide con el de la imagen.
- Ya no hay `requirements.txt` raíz ni ningún entorno con todos los modelos, tampoco en local.
  `requirements/base.in` es lo único que necesita el código compartido (FastAPI, pydantic, boto3,
  mlflow-skinny y numpy). Los tests también se pasan por entorno: los de cada modelo en el suyo, y
  los del código compartido en un entorno mínimo (`.venvs/_shared`) y en el de cada modelo
  (`deployment/images/model_env.sh <plugin|shared> --test`, o `test_all.sh` para todos).
- El registro ya no importa todos los plugins: cada proceso carga solo el suyo. Antes ml1 imponía
  `KERAS_BACKEND=torch` a todos los modelos Keras. Ahora **ml3, ml22, ml37 y ml38 usan TensorFlow**,
  como su entrega; ml22 y ml37 iban con torch solo porque el entorno compartido no podía instalar
  su versión de TensorFlow. La imagen de ml37 ya no lleva torch.
- Se sirven los artefactos tal como se entregaron. Los dos que habíamos vuelto a guardar con otra
  versión de sklearn (el RandomForest de ml1 y el scaler de ml47) vuelven al original, en local y
  en el S3 de INT (2026-12-21); falta PRO (ver "Pendiente").

## Golden cases: entorno compartido frente a entorno aislado

Los 39 modelos tienen golden test en `tests/golden/` (informes JSON en
`outputs/golden_runs/compartido/` y `outputs/golden_runs/aislado/`). Las cifras de OK excluyen los
casos `xfail` (errores reales del modelo ya documentados en su verificación).

| Resultado | Modelos |
|---|---|
| Mismo veredicto en ambos entornos | 31 |
| **Mejora** en aislado | ml3: 12/20 → **20/20** |
| Ahora se ejecuta (datos o casos recuperados) | ml9: **20/20** · ml46: **14/14** · ml22: **22/22** (antes 3/22) · ml6: **63/63** · ml4: **20/20** (antes 18/18) |
| Golden regenerados con el entorno del equipo | ml7: 23/23 (ver abajo) |
| Fallo conocido, no relacionado con versiones | ml47: 33/36 (ver abajo) |
| Sin casos ejecutables (faltan datos en disco) | ml8 (y el caso 1 de ml4, imagen no descargable y sin valor esperado) |

Avisos de versión al cargar y predecir: **56 en 23 modelos → 3 en 2 modelos** (ml18 y ml31, ver
"Avisos que quedan"). Los avisos de sklearn por pickles guardados con otra versión bajan de 33 a 0.

Diferencias de valor sin cambio de veredicto: ml10 desplaza 1 píxel una caja de detección
(torch/ultralytics del equipo) y ml33 mueve como máximo 0,07 puntos porcentuales el reparto
agregado del split de test (numpy 2.2.6 y pandas 2.3.3 del equipo). Ambas dentro de la tolerancia
del manifest.

## Artefactos: ninguno hay que regenerarlo

Se han auditado los 211 ficheros de modelo de `artifacts/` (los 37 modelos con artefactos; ml28 y ml33
no tienen) dentro del entorno de su propia imagen: versión con la que se guardó cada uno frente a la
instalada, y carga con captura de avisos, salida nativa y errores.

- **Coinciden con la versión de su imagen:** los pickles de scikit-learn (1.3.2 en ml13 … 1.9.1 en
  ml22 y ml29), XGBoost 3.4.1, LightGBM y Keras 3.15.1 de ml22, Keras 3.12.3 de ml3 y 3.12.1 de ml37,
  CatBoost 1.2.10 de ml24 y los checkpoints de ultralytics de ml1 (8.4.7), ml7 (8.4.6) y ml10 (8.4.17).
- **ml40:** `refrigeracion_model.pkl` (sklearn 1.8.0 en una imagen con 1.9.0), ya demostrado idéntico
  (ver hallazgo de ml40).
- **Pickles guardados con numpy 2 que se cargan en imágenes con numpy 1.26.4** (versión del equipo
  en ml1, de la verificación en ml3): el RandomForest de ml1 y el scaler y el label encoder de ml3.
  Cargados con la misma versión de scikit-learn en numpy 1.26.4 y en numpy 2, todos sus arrays son
  idénticos byte a byte (401 en el RandomForest). El scaler y el encoder dan la misma salida exacta;
  el RandomForest difiere como máximo 1,7e-16 en 2000 predicciones, lo mismo que entre dos versiones
  de numpy 2 (1,4e-16): redondeo de la media de los árboles.
- **Sin versión dentro del fichero:** los `.pt`/`.pth` de torch (solo pesos), los `.weights.h5` de
  ml1 y el `model.joblib` de ml18 (arquitectura Keras 3 en JSON más pesos). Todos cargan sin avisos
  con las versiones del equipo, y sus golden pasan.
- **Ficheros que no cargaba ningún plugin, retirados de `artifacts/` (2026-12-21):** los modelos
  XGBoost de ml25 (`bound_xgb*`, `quality_xgb*`: el plugin y explicabilidad sirven los RandomForest;
  se quitan también sus constantes de `constants.py`), el `surrogate_residue.pkl` de ml31 (surrogate
  de la v1.x que la memoria v2.0 retira) y la carpeta `artifacts/ml48_…`, que quedó de la fusión con
  ml47. Ni explicabilidad ni ODD los usan; el front solo conserva el identificador `ml48_…` para
  mostrar resultados antiguos. Borrados también del S3 de INT el 2026-12-21 (la carpeta `ml48_…`
  ya no estaba); falta PRO.

Los 39 informes de `outputs/golden_runs/aislado/` se generaron con exactamente las versiones de los
locks actuales (solo cambia el parche de Python local), y los tests unitarios pasan en los 40
entornos. Como no se ha regenerado ningún artefacto, los resultados son los ya medidos.

## Hallazgos que afectan a los resultados

### ml3: numpy 2 cambia predicciones sin ningún aviso

Con numpy 2 (entorno compartido) la comparación de la lluvia en float32 (`lluvia[t] > 0.1`) da otro
resultado por las nuevas reglas de promoción de tipos (NEP 50): **8 de los 20 golden fallan** sin
que se emita ningún warning. Con numpy 1.26.4, la versión con la que se verificó el modelo, vuelven
a pasar 20/20. Es el ejemplo más claro del riesgo del entorno compartido: resultados distintos y
silenciosos.

### ml7: golden regenerados con el entorno del equipo

El equipo de a07 entrenó y validó con **ultralytics 8.4.6, Python 3.10.11 y torch 2.5.1**
(salida de `model.val` en `notebooks/evaluation.ipynb`). El entorno compartido llevaba ultralytics
8.4.171, que da confianzas unos 0,1 más bajas y pierde cajas cerca del umbral (`conf=0.28`). Los
golden de octubre se habían generado con esa versión de la plataforma.

Con el código original de vuelta en `inbox/a07/codigo`, los `expected` se han regenerado con el
predictor del propio equipo (`src/predict/predictor.py`) en su entorno:
`outputs/a07/datos_prueba/regenerar_expected_equipo.py`, salida en `expected_equipo.json`. El plugin
en su imagen reproduce exactamente al predictor del equipo (23/23). Las confianzas suben entre 0,08
y 0,15; caso_014 pasa de 4 a 8 detecciones y caso_021 cambia de `tc` a `sz` (2 `sz` frente a 1 `tc`).
Detalle en `outputs/a07/verification_report.md`.

El `best.pt` entregado se guardó en Windows y contiene rutas `WindowsPath`, que ultralytics 8.4.6 no
carga en Linux. El plugin hace el mapeo al cargar (`model_loader._windows_paths_as_posix`); solo
afecta a metadatos de entrenamiento, no a los pesos.

### ml1: ultralytics de la fecha del checkpoint

El `best.pt` servido se guardó con ultralytics 8.4.7 (2026-02-02); el equipo solo pedía `>=8.0.0`.
La imagen usa 8.4.7. Mismo resultado que el compartido (17/20, los 3 fallos son los documentados).

### ml37: la tabla de entrenamiento no se liberaba con Python 3.10

El entrenamiento de ml37 libera la tabla de entrada en cuanto tiene los tensores, para caber en el
pod. Con Python 3.10 (el de su equipo), una llamada `entrenar(leer_tabla())` mantiene viva la tabla
en el marco de quien llama hasta que termina el entrenamiento, así que esa liberación no ocurría.
Ahora el entrenamiento recibe la función que lee la tabla y es el único que la referencia. Lo
detectó el test unitario de memoria al pasarlo en el entorno de la imagen.

### ml22: los 19 casos que faltaban, ahora con TensorFlow

Con el código de a22 de vuelta, los 18 casos walk-forward y la reconstrucción del dataset son ya
tests (`tests/golden/test_golden_ml22_…`), como el `--self-check` del equipo: el código de
inferencia del plugin carga cada fold del artefacto walk-forward entregado y predice su semana de
holdout. Con TensorFlow 2.21 y Keras 3.15.1 (las de `requirements-v15.txt`) la diferencia máxima
es 2,4e-6 €/100L (tolerancia del equipo 1e-3) y el dataset se reconstruye con 5,7e-14: **22/22**.
Los `.keras`, los pickles (sklearn 1.9.1) y el `run_manifest.json` servidos son idénticos a los de
la entrega.

### ml4: el modelo que servíamos no era el de la memoria (corregido)

La entrega regenerada de a04 trae tres checkpoints `baseline_efficientnet_final_model*.pth`. El
plugin sirve `experiments/results/rigorous/baseline_efficientnet_final_model.pth`, el que indica su
`INSTRUCTIONS.md`. Las cifras de la memoria salen de otro: el `_20260526_074452.pth` de esa misma
carpeta, idéntico al de `rigorous_final/` que cita su README, que es el que tiene informe y
resultados propios (accuracy de test 59,52 %).

Pasando los tres por el código del propio equipo (`src/models`, `get_inference_transforms`):

| Comprobación | Servido (`rigorous/…final_model.pth`) | `rigorous_final/` (= `_20260526_074452`) |
|---|---|---|
| Caso 2 de la memoria (Healthy 61,15 %) | Healthy 56,14 % | Healthy **61,14 %** |
| Caso 3 de la memoria (SCM 62,55 %) | SCM 65,67 % | SCM **62,58 %** |
| 18 imágenes TIDS frente al CSV de predicciones del equipo (`Prob_SCM`), mediana del error | 5,5e-3 (máx. 1,7e-2) | **2,5e-4** (máx. 9,3e-4) |

La verificación de octubre atribuyó la diferencia con la memoria a las versiones de timm y torch,
pero era el checkpoint. **Decisión (2026-12-21): se sirve `rigorous_final/`**, el modelo cuyas
métricas publican la memoria y las fichas (y la carpeta que ya declaraba el manifest). Hecho en local:

- `artifacts/ml4_…/baseline_efficientnet_final_model.pth` es ahora el de `rigorous_final/` (md5
  `b2f34636…`; antes `486e7eea…`).
- Valores esperados regenerados con el plugin real en el entorno de su imagen (manifest y
  `outputs/a04/datos_prueba/expected_golden.csv`). Reproduce el CSV de predicciones por imagen del
  equipo con |Δ| ≤ 9,3e-4 en las 18 imágenes. Cambia la clase de 4 imágenes (147, 365, 011 y 371) y
  acierta 13 de 18 etiquetas reales (antes 11).
- Golden 20/20, tests unitarios en verde. El informe golden de `outputs/golden_runs/compartido/`
  sigue siendo el del checkpoint anterior.

Checkpoint subido al S3 de INT el 2026-12-21; falta PRO (ver "Pendiente").

Versiones: la entrega solo da mínimos, pero los pickles del ensemble que guardó en la misma
ejecución (`ensemble_20260526_074452/*.joblib`) se guardaron con scikit-learn 1.7.2, que es la que
ahora fija la imagen (antes el lock elegía 1.5.2). Los casos 2 y 3 se pueden ejecutar descargando
sus imágenes públicas de THERMOMAST y pasando la carpeta en `GOLDEN_A04_EXTERNAL`.

### ml6 y ml10: listas completas de versiones del equipo

Los equipos de a06 y a10 han enviado su lista de versiones (guardadas en
`inbox/a06/requirements_equipo.txt` e `inbox/a10/requirements_equipo.txt`). Cambia:

- ml6: opencv-python 4.13.0.92 (antes opencv 5.0 de la plataforma) y Pillow 12.2.0. 63/63 exactos,
  ya con todas las imágenes de test de la entrega regenerada, cuyo `requirements.txt` coincide línea
  a línea con la lista enviada.
- ml10: numpy 2.2.6, scikit-learn 1.7.2 y las librerías de ultralytics que el lock elegía por su
  cuenta: polars 1.38.1 (el lock tenía la 2.0.0), ultralytics-thop 2.0.18 (2.2.6), scipy 1.15.3,
  matplotlib 3.10.8 y el resto de su lista. 25/25. Se dejan fuera Jinja2 3.1.3 (CVE publicadas,
  corregidas en 3.1.6), certifi, y requests y tqdm, que fija la capa de la plataforma.

### ml40: los dos sklearn de la entrega dan el mismo modelo

La entrega de a40 mezcla versiones: `refrigeracion_model.pkl` se guardó con sklearn 1.8.0 y
`aireado_model.pkl` y `refrigeracion_scaler.pkl` con 1.9.0 (el log del equipo muestra que el
escalador se reescribe en la calibración). Ninguna versión única evita el aviso para los tres. Se
ha comprobado que cargado con 1.9.0 el RandomForest de refrigeración es idéntico al de 1.8.0: los
200 árboles nodo a nodo, y `predict_proba` sobre 20 000 filas difiere 1,1e-16. La imagen usa 1.9.0
y el plugin ignora el aviso solo para ese fichero y ese par exacto de versiones
(`constants.EQUIVALENT_PICKLE_VERSIONS`); cualquier otra diferencia sigue avisando. 23/23.

### ml47: confianzas de julio que no se reproducen (no es un problema de versiones)

3 de 15 ciclos a47 difieren hasta 1,5e-4 de las confianzas guardadas en `outputs/a47/golden_results.json`
(julio). Las 4 clases coinciden en los 15 ciclos, que es la tolerancia del manifest. Se ha
descartado que lo cause el entorno: dan los mismos valores el compartido y el aislado, torch 2.1.2,
2.5.1 y 2.12.0, CPU y GPU, y el plugin de antes y después de absorber a ml48. El test sigue fallando
a propósito; queda pendiente aclarar con qué ventana de entrada se calcularon esas confianzas.

## Avisos que quedan

Con el entorno de cada equipo desaparecen todos los avisos causados por usar otra versión. Los que
quedan los produce la combinación de versiones del propio equipo, o su propio código, y aparecerían
igual en su entorno:

| Modelo | Aviso | Causa | Qué se hace |
|---|---|---|---|
| ml31 | PuLP: `LpVariable(...)` y `PULP_CBC_CMD` obsoletos en PuLP 4.0 | Código del equipo (`linear_programming.py`) con su PuLP 3.3.2 | Comunicar al equipo. Sustituir `PULP_CBC_CMD` exige instalar CBC aparte, así que no se toca |
| ml18 | numpy: conversión a escalar de un array con ndim > 0 | Interno de Keras 3.10 (`model.predict`) con numpy 2.0.2, las versiones del equipo; Keras recoge el error y el resultado no cambia | Nada; desaparece con una versión de Keras posterior |
| ml22, ml37 (solo al entrenar) | numpy: `__array__` sin argumento `copy` | Interno de Keras con TensorFlow y numpy 2 | Nada; no afecta al resultado |

Corregidos en esta revisión, porque venían de nuestro código: ml10 (`torch.load` sin
`weights_only`), ml21 (`select_dtypes` con pandas 3), ml22 (`eval_set` de LightGBM 4.7) y los avisos
de pydantic por campos `model_*` (`TrainJobResponse`, `PredictJobResponse` y los resultados de
ml19), que salían en todas las imágenes. El de ml40 se resuelve con la comprobación de arriba.

## Puntos para cada equipo de IA

Revisado de nuevo, fichero por fichero, el código de `inbox/` de a01, a02, a03, a04, a05, a06, a07,
a08, a09, a22, a40, a46 y a47 (requirements, environment, README, INSTRUCTIONS, logs, historial git,
salidas y kernels de los notebooks y versiones guardadas en los artefactos), más las listas de
versiones enviadas por a06 y a10. a04, a06 y a08 se han vuelto a revisar con su código regenerado.
Todas las versiones exactas que fijan esos equipos están en su `requirements.in`. Lo que sigue son
huecos o contradicciones de la propia entrega.

Leyenda: `[plataforma]` = el equipo no dio versión y se usa la de la plataforma (conviene que la
confirme); `[rango→lock]` = el equipo dio solo un mínimo o un rango y la versión exacta la elige el
resolvedor dentro de él.

| Caso | Qué pedir o comunicar |
|---|---|
| a01 | Solo mínimos (`pandas>=2.0.0`, `scikit-learn>=1.2.0`, `keras>=3.0.0`, `ultralytics>=8.0.0`…). Fija `numpy<2` pero no opencv: se usa opencv 4.x (opencv 5 exige numpy 2). Pillow sin versión. Python: el README dice 3.10 y los notebooks se ejecutaron con 3.12.7; se usa 3.12. |
| a02 | Solo mínimos (`torch>=2.5.0`, `numpy>=2.1.0`, `scikit-learn>=1.7.0`, Pillow, opencv). La cabecera de `requirements.txt` recomienda Python 3.11, pero todos los notebooks usan 3.10.11; se usa 3.10. |
| a03 | Solo mínimos (`tensorflow>=2.15.0`, `numpy>=1.24.0`…). Se usa TensorFlow 2.21.0, el que muestran sus notebooks, y numpy 1.26.4, el de la verificación (ver hallazgo de ml3). |
| a04 | **Comunicar que se sirve `rigorous_final/`** (ver hallazgo de ml4): su `INSTRUCTIONS.md` apunta a `rigorous/baseline_efficientnet_final_model.pth`, que no es el modelo de la memoria; conviene que lo corrijan. Su `requirements.txt` solo da mínimos (`torch>=2.0.0`, `timm>=0.9.0`, `numpy>=1.24.0`, `albumentations>=1.3.0`…): pedir versiones exactas; scikit-learn se toma de sus pickles (1.7.2). Python: INSTRUCTIONS dice 3.10 (`predict_image.ipynb` 3.10.19), pero el EDA se ejecutó con 3.12.3; se usa 3.10. La entrega no incluye el dataset TIDS ni las imágenes de los casos externos de la memoria. |
| a05 | Solo mínimos (`torch>=2.0.0`, `numpy>=1.21.0`, `scikit-learn>=1.0.0`, `fvcore>=0.1.5`, `pytorchvideo>=0.1.5`, opencv). torch 2.9.1 sale de la salida de su notebook de benchmark. detectron2 se instala de git sin commit fijado (se usa uno fijo). El modelo descarga `facebookresearch/pytorchvideo` con `torch.hub` al arrancar, sin versión. |
| a06 | Sin pendientes. Versiones de su lista, que coincide con el `requirements.txt` de la entrega; Python 3.12, el de sus notebooks (3.12.3). Instala torch del índice CUDA 12.6; la imagen usa las mismas versiones de PyPI (CUDA 13), porque su pod corre en GPU. Golden 63/63. |
| a07 | Resuelto: golden regenerados con su entorno (Python 3.10.11, torch 2.5.1, ultralytics 8.4.6). Confirmar que ese es su entorno de referencia. El `best.pt` contiene rutas de Windows. |
| a08 | Versiones: las de su `requirements.txt`, que coinciden con lo fijado; los tres modelos son idénticos a los servidos. README y memoria dicen Python 3.10, pero sus notebooks usan 3.12.3 y su `numpy==2.4.4` exige ≥ 3.11; se usa 3.12. **Faltan las 19 imágenes de los golden**: la entrega regenerada tampoco incluye `data/` (su `.gitignore` la excluye; se descarga de 7 datasets de Kaggle y se procesa con sus scripts); pedir las imágenes de test o la carpeta `data/processed`. |
| a09 | Datos recuperados (20/20). Solo mínimos (`numpy>=1.26`, `pandas>=2.2`, `scikit-learn>=1.5`, `torch>=2.2`): pedir versiones exactas. |
| a10 | Resuelto con su lista de versiones (Python 3.10). Su Jinja2 3.1.3 tiene vulnerabilidades publicadas: la imagen usa 3.1.6. |
| a14 | Python incoherente: la memoria dice 3.10, los notebooks 3.11.0 y 3.14.3, y sus versiones exigen ≥ 3.11; se usa 3.11. |
| a16, a18 | Declaran Python 3.9 (3.9.13); la capa de la plataforma (fastapi) exige ≥ 3.10: su imagen usa 3.10. |
| a17 | Contradicción: `pyproject` dice sklearn 1.8.0, pero el artefacto se regeneró con 1.5.2 / numpy 1.26.4. Se usa la del artefacto. joblib sin versión. |
| a22 | Sin pendientes. Dos entornos documentados en su README: `requirements-v15.txt` (Python 3.13, el del modelo servido `milk_v15`, que es el que usa la imagen) y `requirements.txt` (Python 3.11, líneas v13/ARIMAX/v14, no integradas). Golden 22/22. |
| a25, a30, a45 | joblib sin versión. |
| a26, a31, a33 | Fijan una versión de pydantic distinta de la de la plataforma (2.9.2), que es la que manda en la imagen. |
| a29 | Declara Python 3.14.3; la capa de la plataforma no tiene wheels para 3.14: su imagen usa 3.13. |
| a31 | Su código usa APIs de PuLP que se retiran en PuLP 4.0 (`LpVariable(...)` directo y `PULP_CBC_CMD`). |
| a37 | Solo rangos para numpy, pandas, sklearn y shap; pyarrow sin versión. Su código usa TensorFlow (`trainer.py`, `predictor.py`), que es lo que ahora sirve la imagen. |
| a40 | Pickles con versiones de sklearn mezcladas: `refrigeracion_model.pkl` con 1.8.0, `aireado_model.pkl` y `refrigeracion_scaler.pkl` con 1.9.0. Se ha comprobado que el resultado es idéntico (ver hallazgo de ml40), pero conviene que lo vuelvan a guardar todo con una sola versión. Solo da mínimos (`pandas>=2.0.0`, `numpy>=1.24.0`, `scikit-learn>=1.2.0`…): pedir versiones exactas. Python: el README dice 3.9+ y sus notebooks usan 3.12.7; se usa 3.12. |
| a41 / a42 | Declaran Python 3.8.20 (`environment.yml`, memoria v1.4); la plataforma exige ≥ 3.10: su imagen usa 3.10 con su numpy 1.24.4. |
| a46 | Golden 14/14 con el código recuperado. Solo da mínimos (`numpy>=1.23`, `pandas>=1.5`, `scikit-learn>=1.1`, `torch>=2.0`, también en todo su historial git): pedir versiones exactas. Python: el README recomienda 3.9.9, pero sus notebooks usan 3.10.11, que es la que usa la imagen. |
| a47 / a48 | Contradicciones: a47 no fija torch y sus notebooks usan torch 2.12.0 sobre Python 3.13, mientras el requirements de a48 v1.3 dice torch 2.5.1; a47 fija numpy 2.1.0, pero su notebook de evaluación se ejecutó con numpy 2.4.4. Se usa el entorno de a47. |
| Todos | Varios equipos fijan requests o tqdm en versiones distintas de la capa de la plataforma; en la imagen manda la de la plataforma. Los `[plataforma]` y `[rango→lock]` de cada `requirements.in` son los que conviene que cada equipo confirme. |

## Pendiente

- **Datos que faltan para los golden:** las 19 imágenes de test de a08 (no vienen en la entrega
  regenerada) y la imagen del caso 1 de ml4 (no descargable, y sin valor esperado).
- **S3 de INT, hecho el 2026-12-21** (verificado por md5 tras subir; copia de lo sustituido y lo
  borrado solo en el scratchpad de la sesión):
  - ml4: `baseline_efficientnet_final_model.pth` es ya el de `rigorous_final/` (md5 `b2f34636…`).
    Explicabilidad lo carga igual para su Grad-CAM (mismo formato: 360 capas con las mismas formas).
  - ml1 `rf_riesgo_expert_no_gases.joblib` (sklearn 1.8.0) y ml47 `scaler_cnn_dns.pkl` (sklearn
    1.6.1) vuelven al original del equipo. Explicabilidad y ODD no los cargan. Probado en la imagen
    única que corre hoy en INT (sklearn 1.5.2): cargan y dan lo mismo que las copias de 1.5.2
    (diferencia máxima 0 en el scaler y 1,1e-16 en el RandomForest), solo con un aviso de versión
    hasta que INT pase a las imágenes por modelo.
  - Borrados los XGBoost de ml25 y el `surrogate_residue.pkl` de ml31.
  - Para que lo lean, hay que reiniciar los pods de ml1, ml4 y ml47 y el de explicabilidad: los de
    inferencia solo vuelven a descargar un fichero si cambia de tamaño (el scaler de ml47 mide lo
    mismo) y explicabilidad no descarga si ya tiene la carpeta.
- **S3 de PRO:** los mismos cambios, cuando se confirme que es un almacenamiento distinto del de INT.
- **Overlays INT/PRO:** cada despliegue debe apuntar a su imagen
  (`…/xai/models-inference-svc/<model-id>:<versión>`) en lugar de la imagen única.
- **Bitbucket (`itacyl-pan-modelsinference-svc`):** sincronizar esta rama y el pipeline nuevo, que
  construye una imagen por modelo.
- **Explicabilidad y ODD** siguen con un único entorno cada uno. Revisado el 2026-12-21:
  - **ODD** no carga artefactos ni código de los plugins, ni llama a inferencia: trabaja con los
    datasets de S3 y CLIP, con ids `modelo-NN`. El cambio no le afecta.
  - **Explicabilidad** vuelve a ejecutar 21 modelos con sus propias librerías (sklearn 1.5.2,
    numpy 1.26.4, TensorFlow 2.17, torch 2.4.1, ultralytics 8.3.252). Cargando del S3 de INT los
    mismos ficheros en su entorno y en el de cada modelo, las salidas coinciden: pickles de
    sklearn de ml3, ml9, ml25, ml34, ml35, ml36, ml38 y ml40 con diferencia 0 o ≤ 1,8e-15 (con
    aviso de versión en sus logs), modelos Keras de ml3 ≤ 5,4e-7 y YOLO de ml1 idéntico. Su
    suite pasa (168 tests) contra el código y los artefactos actuales.
  - **Versiones fijadas con un lock** (ramas `chore/lock-dependencias`, sin subir): cada repo
    tiene `requirements.in` con sus dependencias directas y `requirements.txt` con el lock (todas
    las librerías en versión exacta), que es lo único que instala su `Dockerfile`; Python
    fijado a 3.12.16 en explicabilidad (1.1.37) y 3.11.17 en ODD (1.0.44). Explicabilidad: el
    lock es exactamente el entorno con el que pasa su suite (Keras 3.16.0 y dice-ml 0.12, antes
    libres). ODD: la resolución de hoy, la misma que instaló su imagen 1.0.43, con torch en build
    CPU; 101 tests y extracción CLIP real en verde.
  - **Corregido en explicabilidad 1.1.36** (rama `fix/ml8-ml31-ml33-explicabilidad`, sin subir):
    ml8 explica el checkpoint que sirve el plugin (MobileNetV3-Large multitarea) con su mismo
    preprocesado, y ml31/ml33 devuelven la explicación que ya calcula su runtime (sensibilidad
    de la LP; emisiones de cada estrategia candidata), o 422 si la predicción no la trae.
    Ninguno devuelve ya explicaciones de relleno.
