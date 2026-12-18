# Verificación — ml41-meat-curing-machinery-acoustic-anomaly (a41)

**Fecha:** 2026-10-02
**Plugin:** `app/plugins/ml41_meat_curing_machinery_acoustic_anomaly/`
**Manifest:** `inbox/a41/manifest.yaml` (22 golden_cases, combo fan/id_00/0_dB)
**Motivo de esta verificación:** el plugin ya estaba integrado (manifest + golden_cases
completos) pero nunca se había generado este informe — gap detectado en una auditoría
repo-wide del estado de `inbox/`/`outputs/` de los 25 plugins registrados.

## Revisión 2026-12-17 — modelos finales del CU42 v1.5 (baseline en fan/slider/valve, ViT-Tiny en pump)

> **Estado: LISTO PARA PR** (rama `feat/ml41-modelos-finales-cu42`). `baseline/` (96 ficheros,
> `artifacts_md5.txt`) ya está en el S3 de INT (subido el 2026-11-12; contenido idéntico al local,
> comprobado descargándolo el 2026-12-18). Pendiente: copiarlo al S3 de PRO antes de desplegar allí.

**Motivo.** La memoria del Entregable 42 v1.5 (26/10/2026, sección 8.5) indica que, entre los modelos
finales entregados con el 41, fan, slider y valve usan el autoencoder baseline y pump un Audio-MAE.
No hay una v1.5 de la memoria del 41, así que la v1.5 del 42 es la fuente de verdad (decisión del
usuario, 2026-12-17). Hasta ahora ml41 servía ViT-Tiny en las 4 máquinas.

**Cambios en el plugin.**
- `MODEL_BY_MACHINE`: `baseline_autoencoder` para fan, slider y valve (36 combinaciones);
  `audio_mae_vit_tiny` para pump (12). Los pesos son los entregados con el 41
  (`models/artifacts/baseline/baseline_{machine}_{snr}_{id}.pth`). Para fan/id_00/0_dB se mantiene el
  checkpoint del 41 y no el del 42, que es otro entrenamiento y rinde menos (AUC 0,640 frente a 0,684;
  decisión del usuario). Los estadísticos de normalización no venían entregados y se reconstruyen con el
  código del 41 (primer 90 % de las tramas de train). El 42 los reconstruye igual: son idénticos.
- Extracción de características del baseline portada a `torch.stft` + banco Mel htk, porque torchaudio
  no está en la imagen. Es **bit-idéntica** al código original (diferencia 0 en 30 audios; test
  `test_baseline_matches_the_original_code`).
- Umbrales `audit_fnr` (FNR ≤ 10 %) de `reports/table_auc_por_caso.csv`: fila `baseline` en fan,
  slider y valve, y `vit_tiny_pump` en pump (las 12 de pump no cambian).
- Contrato nuevo: `model_type`, `score_type` (`reconstruction_mse` | `mahalanobis`), `anomaly_score`,
  `predicted_label`, `threshold_used`. Desaparecen `maha_score` y `mse_score`. En pump ya no se
  calcula el MSE estocástico, que era solo informativo.
- `/train` reentrena el baseline en fan, slider y valve con el protocolo del 41: primer 90 % de
  ficheros normales para train, último 10 % más las anómalas para el umbral, Adam 1e-3, lote 512,
  50 épocas y paciencia 5. Se conserva el comportamiento original de guardar los pesos de la última
  época. Pump sigue con el ViT-Tiny. El resultado vive solo en MLflow. Un run antiguo de ViT-Tiny
  para fan, slider o valve se rechaza con `UserModelUnavailableError`.

**Golden nuevo — 22/22 ✅.** Audio real de MIMII `0_dB_fan/id_00`: abnormal/00000000-10 y
normal/00000909-919 (estas, del 10 % final de ficheros: test del baseline, no train). Los valores
esperados salen del código original del 41 con el checkpoint entregado. Diferencia relativa máxima del
plugin: 1,7e-6 (tolerancia 0,5 %). Umbral 0,2844.

| Caso | Fichero | Etiqueta real | anomaly_score esperado | obtenido | Δ rel. | Etiqueta | ¿OK? |
|---|---|---|---|---|---|---|---|
| caso_001 | abnormal/00000000.wav | 1 | 0.553404 | 0.553404 | 4.8e-07 | 1 | ✅ |
| caso_002 | abnormal/00000001.wav | 1 | 0.523335 | 0.523335 | 8.7e-07 | 1 | ✅ |
| caso_003 | abnormal/00000002.wav | 1 | 0.513593 | 0.513593 | 2.7e-07 | 1 | ✅ |
| caso_004 | abnormal/00000003.wav | 1 | 0.472068 | 0.472068 | 3.5e-07 | 1 | ✅ |
| caso_005 | abnormal/00000004.wav | 1 | 0.291074 | 0.291074 | 1.0e-06 | 1 | ✅ |
| caso_006 | abnormal/00000005.wav | 1 | 0.376075 | 0.376075 | 3.2e-07 | 1 | ✅ |
| caso_007 | abnormal/00000006.wav | 1 | 0.343652 | 0.343652 | 2.3e-07 | 1 | ✅ |
| caso_008 | abnormal/00000007.wav | 1 | 0.350062 | 0.350062 | 9.7e-07 | 1 | ✅ |
| caso_009 | abnormal/00000008.wav | 1 | 0.382562 | 0.382562 | 9.0e-07 | 1 | ✅ |
| caso_010 | abnormal/00000009.wav | 1 | 0.313889 | 0.313889 | 2.0e-07 | 1 | ✅ |
| caso_011 | abnormal/00000010.wav | 1 | 0.397136 | 0.397136 | 1.1e-06 | 1 | ✅ |
| caso_012 | normal/00000909.wav | 0 | 0.288952 | 0.288952 | 2.3e-07 | 1 (FP esperado) | ✅ |
| caso_013 | normal/00000910.wav | 0 | 0.283364 | 0.283364 | 1.5e-06 | 0 | ✅ |
| caso_014 | normal/00000911.wav | 0 | 0.297246 | 0.297246 | 1.7e-06 | 1 (FP esperado) | ✅ |
| caso_015 | normal/00000912.wav | 0 | 0.322006 | 0.322006 | 1.2e-06 | 1 (FP esperado) | ✅ |
| caso_016 | normal/00000913.wav | 0 | 0.342736 | 0.342736 | 2.8e-07 | 1 (FP esperado) | ✅ |
| caso_017 | normal/00000914.wav | 0 | 0.357887 | 0.357887 | 6.7e-07 | 1 (FP esperado) | ✅ |
| caso_018 | normal/00000915.wav | 0 | 0.276809 | 0.276809 | 1.4e-06 | 0 | ✅ |
| caso_019 | normal/00000916.wav | 0 | 0.261752 | 0.261752 | 1.3e-06 | 0 | ✅ |
| caso_020 | normal/00000917.wav | 0 | 0.293234 | 0.293234 | 5.8e-07 | 1 (FP esperado) | ✅ |
| caso_021 | normal/00000918.wav | 0 | 0.381070 | 0.381070 | 1.0e-06 | 1 (FP esperado) | ✅ |
| caso_022 | normal/00000919.wav | 0 | 0.310152 | 0.310152 | 8.5e-07 | 1 (FP esperado) | ✅ |

11/11 anomalías detectadas y 8 de 11 normales marcadas como anómalas (FPR 0,727). Es el punto de
operación esperado de esta combinación: FPR 0,7255 al umbral FNR ≤ 10 %, el caso más difícil de fan.
caso_013 queda un 0,37 % por debajo del umbral.

**Métricas del sistema servido** (48 combinaciones, del CSV del 41): AUC medio 0,8165; FNR medio
0,0827; FPR medio 0,4093; 48/48 con FNR ≤ 10 %. AUC por máquina: fan 0,839, pump 0,875,
slider 0,869, valve 0,683. FPR por máquina: fan 0,398, pump 0,298, slider 0,317, valve 0,624.

**Reentrenamiento real del baseline** (fan/id_00/0_dB completo, CPU con 2 hilos): 127 s, pico de RSS
1,0 GB (con `malloc_trim` cada 25 audios; sin él, 1,98 GB por fragmentación del heap de glibc).
AUC 0,6864, umbral 0,2843, FNR 0,0958, FPR 0,7157. Coincide con el CSV del 41 (0,6841 / 0,2844).

**Checklist.** `pytest -k ml41`: 45 passed. flake8 limpio; pylint 10,00 en el plugin. Suite completa
(antes de `malloc_trim`): 1794 passed y 2 failed, en `test_user_model_isolation[ml25-predict_batch]`.
Esos 2 también fallan en `origin/main` y no tienen relación con ml41.

**Artefactos.** `outputs/a41/artifacts_md5.txt` regenerado con 120 entradas: `baseline/*` (96) y
`vit_tiny_pump/*` (24); verificado con `md5sum -c`. `vit_tiny_{fan,slider,valve}` ya no se usan.

**XAI (servicio de explicabilidad, 1.1.35).** El baseline se explica con el mismo método del 42:
oclusión a 0 tras normalizar y Δ = ocluido − original, en una rejilla de 8 bandas Mel × 10 tramas
(0,32 s), 256 parches para 10 s. Coincide con los mapas `fig_v14_baseline_*` entregados con el 42:
máx. |Δ| 2,4e-7, correlación 1,000000, score de abnormal/00000002 1,63. Ver
`verification_report_xai_cu42.md`.

> Las secciones siguientes (2026-10) describen el sistema anterior, con ViT-Tiny en las 4 máquinas.
> Se conservan como histórico; su golden es ahora `golden_cases_vit_tiny_historico` del manifest.

---

> **[CERRADO 2026-10-10] Verificación con el dataset MIMII completo.** Ya están en `inbox/a41/codigo/data/`
> los 54.057 WAV crudos y los `.npy` procesados de train/val/test.
>
> **Golden cases (Parte B): 22/22 ✅.** Ejecutados contra el endpoint HTTP real. Origen corregido: el audio de
> `sample_data/` son los ficheros homónimos de `-6_dB_fan/id_00`, no de `0_dB_fan/id_00`. Con los de 0 dB
> fallaban los 22, con diferencias del 10-120 %; un barrido de las 48 carpetas localizó la de −6 dB. Los
> valores esperados corresponden a ese audio puntuado con el modelo de `fan/id_00/0_dB`.
>
> | Caso | Fichero | Etiqueta real | maha esperado | maha obtenido | Δ rel. | Etiqueta | ¿OK? |
> |---|---|---|---|---|---|---|---|
> | caso_001 | abnormal/00000000.wav | 1 | 15.2161 | 15.2191 | 2.0e-04 | 1 | ✅ |
> | caso_002 | abnormal/00000001.wav | 1 | 12.2056 | 12.2023 | 2.7e-04 | 1 | ✅ |
> | caso_003 | abnormal/00000002.wav | 1 | 9.3580 | 9.3582 | 1.7e-05 | 1 | ✅ |
> | caso_004 | abnormal/00000003.wav | 1 | 8.2902 | 8.2919 | 2.0e-04 | 1 | ✅ |
> | caso_005 | abnormal/00000004.wav | 1 | 16.2408 | 16.2388 | 1.2e-04 | 1 | ✅ |
> | caso_006 | abnormal/00000005.wav | 1 | 10.3027 | 10.3040 | 1.2e-04 | 1 | ✅ |
> | caso_007 | abnormal/00000006.wav | 1 | 6.7848 | 6.7856 | 1.3e-04 | 1 | ✅ |
> | caso_008 | abnormal/00000007.wav | 1 | 9.7266 | 9.7263 | 3.1e-05 | 1 | ✅ |
> | caso_009 | abnormal/00000008.wav | 1 | 6.8919 | 6.8922 | 3.8e-05 | 1 | ✅ |
> | caso_010 | abnormal/00000009.wav | 1 | 13.6871 | 13.6875 | 3.0e-05 | 1 | ✅ |
> | caso_011 | abnormal/00000010.wav | 1 | 13.2500 | 13.2477 | 1.8e-04 | 1 | ✅ |
> | caso_012 | normal/00000000.wav | 0 | 6.1289 | 6.1290 | 3.0e-05 | 0 | ✅ |
> | caso_013 | normal/00000001.wav | 0 | 12.8497 | 12.8506 | 7.6e-05 | 1 | ✅ |
> | caso_014 | normal/00000002.wav | 0 | 5.9723 | 5.9706 | 2.8e-04 | 0 | ✅ |
> | caso_015 | normal/00000003.wav | 0 | 12.3090 | 12.3100 | 7.9e-05 | 1 | ✅ |
> | caso_016 | normal/00000004.wav | 0 | 10.7194 | 10.7193 | 1.4e-05 | 1 | ✅ |
> | caso_017 | normal/00000005.wav | 0 | 11.6504 | 11.6496 | 7.3e-05 | 1 | ✅ |
> | caso_018 | normal/00000006.wav | 0 | 8.3878 | 8.3890 | 1.4e-04 | 1 | ✅ |
> | caso_019 | normal/00000007.wav | 0 | 8.5015 | 8.5019 | 4.0e-05 | 1 | ✅ |
> | caso_020 | normal/00000008.wav | 0 | 17.2392 | 17.2396 | 2.6e-05 | 1 | ✅ |
> | caso_021 | normal/00000009.wav | 0 | 11.0048 | 11.0024 | 2.1e-04 | 1 | ✅ |
> | caso_022 | normal/00000010.wav | 0 | 10.0492 | 10.0473 | 1.9e-04 | 1 | ✅ |
>
> Recall 1,0 y FPR 0,818 (9 falsas alarmas en 11 normales), como declaraba el manifest. Tolerancia: etiqueta
> exacta y `maha_score` ≤ 0,5 %; la diferencia máxima es 2,8e-4, en GPU.
>
> | Comprobación con datos reales | Resultado |
> |---|---|
> | Métricas de las 48 combinaciones con el plugin (normales de val frente a anómalos de test, `.npy` originales, unos 29.000 espectrogramas, GPU) frente a `table_auc_por_caso.csv` | AUC máx. Δ 2,9e-4, media idéntica (0,7720); FNR 0,0912 frente a 0,0909; FPR 0,4684 idéntico; 48/48 con FNR ≤ 10 %; FNR igual en 44/48 (4 difieren en una muestra); umbrales a ≤ 1,5 % |
> | Reentrenamiento real de `fan/id_00/0_dB` en GPU: plugin (desde los WAV crudos) frente a `run_training` original (desde los `.npy`) | **Iguales a 4 decimales**: best_val_loss 0,7400; AUC Maha 0,7896; umbral 7,2069; recall 0,9017; auc_mse 0,4221; 808/203 |
> | Ese reentrenamiento frente al modelo entregado | val_loss 0,7400 frente a 0,7401; AUC 0,7896 frente a 0,7585. La diferencia es variación del propio original entre ejecuciones en GPU |
>
> **Corregido además.** En CUDA el original entrena con autocast bf16 y GradScaler, y el plugin entrenaba en
> fp32. Ahora lo hace igual (solo en CUDA). Sin este cambio, el reentrenamiento en GPU del plugin no habría
> coincidido con el del original.
>
> **Estado: LISTO PARA PR.** Solo queda la acción operativa de subir los 48 directorios `vit_tiny_*` a S3.
> Tests: 909 passed; flake8 limpio; pylint 9,33/10.

> **[ACTUALIZADO 2026-10-10] Reanálisis con el código original (`inbox/a41/codigo/`, memoria v1.4).**
> Llegaron los 48 checkpoints Audio-MAE y los 48 del baseline, pero ningún audio: `data/` está vacío y
> `sample_data/` no está en el repo ni en este equipo.
>
> | Comprobación | Resultado |
> |---|---|
> | Umbrales del plugin (`thresholds.py`) frente a `reports/table_auc_por_caso.csv` | 48/48 idénticos; las 48 combinaciones cumplen FNR ≤ 10 % |
> | Inferencia plugin frente al original (`wav_to_logmel` + `load_model` + `mahalanobis_scores`), 48 combinaciones × 3 WAV sintéticos (10 s a 16 kHz, 5 s con relleno, 44,1 kHz estéreo), CPU | Espectrograma idéntico; `maha_score` con diferencia relativa ≤ 4,8e-7; `predicted_label` idéntico en 144/144 |
> | Arquitectura y pesos | `state_dict` y módulos idénticos; mismo CLS con la misma entrada y la misma semilla |
> | `/train` frente a `run_training` original (`force=True`, 2 épocas, 40 WAV sintéticos de fan, CPU) | **Pesos idénticos (diferencia 0)**, misma normalización (−18,055 / 4,788), mismo split (32/8) y mismo `best_val_loss` |
> | Servidor real con los checkpoints en `artifacts/` local | `/health` loaded; `/predict` inline 200 (umbral de la tabla); `/train` sin run 422 |
>
> **Corregido en `/train`.** Hacía un ajuste fino de los pesos del checkpoint base, con su normalización.
> El original nunca lo hace: `run_training` se salta el entrenamiento si ya existe `best.pth` y, con
> `force=True`, entrena un modelo nuevo. Además se corrigieron tres detalles:
> - el split usaba `default_rng` en vez de `RandomState(42)`;
> - la semilla se fijaba después de crear el modelo;
> - `drop_last` era condicional.
>
> El nuevo `/train` reproduce el original al bit. En CPU tarda unas 1-1,5 h por combinación con datos
> reales; el original tardaba 155 s en GPU.
>
> **Precisión sobre `maha_score`.** No es determinista al bit: con `mask_ratio=0` el encoder sigue
> barajando parches. La variación entre ejecuciones es ≤ 6e-7 relativo. Entre CPU y GPU llega a 1,7e-4,
> lo que solo importa con un score justo en el umbral.
>
> **Sigue pendiente:**
> - los 22 golden cases: hace falta `sample_data/` (fan/id_00/0_dB);
> - subir los 48 directorios `vit_tiny_*` a S3.
>
> Tests: 909 passed; flake8 limpio; pylint 9,32/10 (igual que antes del cambio). El texto de abajo es
> la revisión del 2026-10-02.

## Hallazgo crítico — los checkpoints NO existen en el S3 de producción

Arrancando el servicio real contra el bucket S3 configurado en `.env`
(`MODEL=ml41-meat-curing-machinery-acoustic-anomaly python main.py`):

```
WARNING - No files found in S3 for model: ml41_meat_curing_machinery_acoustic_anomaly
WARNING - Ml41 plugin loaded but no combination checkpoints were found under ml41_meat_curing_machinery_acoustic_anomaly
INFO    - Ml41MeatCuringMachineryAcousticAnomalyPlugin loaded: ready=False device=cpu
```

`/health` responde `200 {"loaded": false}` y **`/predict` responde 500 en toda petición**:
```json
{"detail":"El modelo no está cargado (no hay checkpoints disponibles)."}
```

`s3://<STORAGE_BUCKET>/artifacts/fixed/ml41_meat_curing_machinery_acoustic_anomaly/` está
**vacío** — los ~2 GB de las 48 combinaciones (`best.pth` + `maha_stats.npz` por
machine×machine_id×snr, ver `inbox/a41/manifest.yaml` → `artifacts`) nunca se subieron a S3.
Esto **no es un bug de código**: el plugin detecta la ausencia correctamente (`ready=False`,
error explícito en vez de un 500 críptico o un crash), pero el modelo **no sirve ni una sola
predicción real tal y como está desplegado hoy**.

**Acción requerida (no es algo que yo pueda resolver desde aquí):** subir los 48 directorios
de checkpoint a `s3://<STORAGE_BUCKET>/artifacts/fixed/ml41_meat_curing_machinery_acoustic_anomaly/`
siguiendo `path_pattern` del manifest. Hasta entonces el modelo está caído en producción.

## Checklist técnico (Parte A)

- [x] **flake8**: 0 hallazgos.
- [x] **pytest** (`tests/unit/test_ml41_meat_curing_machinery_acoustic_anomaly.py` +
      `test_ml41_threshold_persistence.py`): 9/9 passed. Usan `FakePlugin` — validan wiring
      HTTP/esquema, no el modelo real (mismo alcance que el resto de la suite).
- [x] **pylint** (`app/plugins/ml41_.../`): 8.92/10. Solo avisos de estilo en `trainer.py`
      (complejidad, imports locales de sklearn) — código de entrenamiento, no de inferencia.
- [x] **pip-audit**: 2 CVEs en `setuptools==80.9.0` (PYSEC-2026-3447). Preexistente y
      transversal a todo el repo, no específico de a41.
- [x] **Arranque local contra S3 real** (`MODEL=ml41-... python main.py`): arranca limpio,
      `/health` responde 200. **Pero `ready=False`** — ver hallazgo crítico arriba.
- [~] **`/predict`**: responde 500 explícito por falta de artefactos (ver arriba) — no se
      puede verificar el pipeline de inferencia real end-to-end en este entorno hasta que los
      checkpoints estén en S3.
- [x] **`/stats`**: 200 OK, responde con la descripción/inputs/outputs del modelo
      correctamente aunque `ready=False`.
- [~] **`/train`**: registrado correctamente en `app/registry.py` (train_request/response
      cableados, manifest `training.supported=true`), pero no ejercitado end-to-end — requiere
      los 48 checkpoints base para fine-tune y no están disponibles (mismo bloqueo).

## Correctitud contra golden dataset (Parte B) — BLOQUEADA, dos motivos independientes

1. **Checkpoints no disponibles en S3** (ver hallazgo crítico) — `/predict` no puede ejecutar
   ninguna inferencia real ahora mismo, con o sin los WAV de prueba.
2. **Audio de los golden_cases no disponible localmente**: `inbox/a41/manifest.yaml` referencia
   `sample_data/{abnormal,normal}/*.wav` (22 ficheros, combo fan/id_00/0_dB) que vivían en
   `inbox/a41/codigo/` — carpeta ya eliminada tras el manifest-extraction original (es
   gitignored por convención del repo, `inbox/*/codigo/`). No se ha podido re-ejecutar la
   Parte B en esta revisión.

**Para completar la Parte B hace falta, como mínimo, una de estas dos cosas**: (a) los 48
checkpoints en S3, y (b) los 22 WAV de `sample_data/` (o el `inbox/a41/codigo/` completo de
nuevo). Con ambas, los 22 golden_cases ya definidos en el manifest son directamente ejecutables
sin más trabajo de extracción.

## Puntos ya documentados en el manifest (confirmados, no resueltos en esta revisión — no son
## bugs de integración, son limitaciones reales del modelo entregado)

- **AUC pobre en `valve`** (0.46–0.60 según combinación con ViT-Tiny; el 0.45–0.61 anterior era el rango de MAE-Base de la memoria — corregido el 2026-10-13) — el propio manifest ya lo marca como
  "no recomendado para despliegue autónomo sin supervisión humana" para esa máquina.
- **`mse_score` no determinista** (~5-6% de variación entre ejecuciones) — documentado como
  informativo únicamente; el golden dataset usa tolerancia `informational_only` para ese campo
  y `exact`/`0.5%` solo para `predicted_label`/`maha_score` (deterministas).
- **Solo 1 de 48 combinaciones tiene golden_cases** (fan/id_00/0_dB) — las otras 47 no tienen
  casos de referencia extraídos. Dentro de esa combinación, los golden_cases ya documentan
  honestamente 9 falsos positivos esperados de 11 casos normales (FPR=0.6798 reportado en la
  memoria para esta combinación concreta) — no son fallos del plugin.
- Alcance de datasets exploratorios descartados (`bearing_metro_preliminar/*`) y elección de
  arquitectura de producción (Audio-MAE sobre Baseline) — decisiones ya documentadas y
  confirmadas, nada pendiente aquí.

## Estado final

**REQUIERE ACCIÓN OPERATIVA ANTES DE PR** — el wiring de la API (routing, DTOs, excepciones,
`/train`) está correcto y el fallo actual se reporta de forma limpia y explícita, pero el
modelo **no es funcional en producción** por ausencia total de artefactos en S3. La Parte B no
pudo completarse por falta de datos de prueba locales. Antes de dar este plugin por
verificado de extremo a extremo hacen falta, en este orden:

1. Subir los 48 checkpoints a S3 (bloqueante — sin esto el modelo no sirve nada).
2. Recuperar `sample_data/` (o `inbox/a41/codigo/`) para poder ejecutar los 22 golden_cases
   contra el servicio real y confirmar que coinciden con los valores ya registrados en el
   manifest.
3. Revisión humana de si merece la pena extraer golden_cases para más combinaciones además de
   fan/id_00/0_dB, dado que `valve` tiene el rendimiento más débil del sistema.

_Este skill no abre PR ni hace merge — el gate humano es el último paso._

## Revisión de los artefactos recibidos para S3 (2026-10-13)

Se recibió de nuevo el código del modelo, sin el dataset MIMII, con la carpeta
`models/artifacts/`. Contenido: `vit_tiny_{fan,pump,slider,valve}/` (48 combinaciones con `best.pth`
+ `maha_stats.npz`, 2,17 GB) y `baseline/` (los 48 del baseline, que el plugin no usa).

| Comprobación | Resultado |
|---|---|
| Carga estricta (`load_state_dict(strict=True)`) con la arquitectura de cada máquina del plugin | 48/48 |
| `machine`/`machine_id`/`snr` guardados en cada `best.pth` frente a su carpeta | 48/48 coinciden |
| Dimensiones de `maha_stats.npz` (PCA 70/90/90/30 sobre embedding de 192) | 48/48 |
| `val_loss`, `norm_mean` y `norm_std` del checkpoint frente a su `metrics.json` | 48/48 coinciden |
| Umbral de `reports/table_auc_por_caso.csv` frente a `thresholds.py` del plugin | 48/48 coinciden |
| Checkpoint `fan/id_00/0_dB` frente a lo registrado en esta verificación | `val_loss` 0,7401, AUC 0,7585 y umbral 6,6067, idénticos |
| Métricas globales del manifest (AUC Mahalanobis medio, FNR, FPR, % que cumple FNR) | 0,772 / 0,0909 / 0,4684 / 100 %, idénticas |
| Fechas: `trained_at` de los `metrics.json` y fecha de los `best.pth` | 2026-06-08 en ambos; `maha_stats.npz` del 2026-07-10 (recalibración posterior, la usada en la tabla de AUC) |
| Inferencia del plugin frente al código original (`wav_to_logmel` + `load_model` + Mahalanobis), 48 combinaciones, WAV sintético, CPU | diferencia relativa de `maha_score` ≤ 2,0e-4 (barajado de parches, ya documentado); etiqueta idéntica en 48/48 |

**Conclusión: son los mismos artefactos con los que se verificó el modelo y son válidos para S3.**
Los 22 casos dorados no se pueden repetir sin el audio de MIMII, pero el checkpoint usado en ellos
y en el reentrenamiento (`fan/id_00/0_dB`) coincide en todas las cifras registradas.

Diferencias que no afectan a la validez:
- En 4 combinaciones (`pump/id_00/-6_dB`, `slider/id_04/-6_dB`, `slider/id_06/-6_dB`,
  `slider/id_06/6_dB`) el AUC de `metrics.json` y el de la tabla difieren ≤ 2,1e-4: la tabla se
  calculó con los `maha_stats.npz` recalibrados.
- **Corregido en el manifest y en `constants.py`**: los rangos de AUC por máquina eran los de
  MAE-Base de la memoria (fan 0,68–0,97, pump y slider 0,58–0,99, valve 0,45–0,61). Los de
  ViT-Tiny son fan 0,59–0,99, pump 0,60–0,99, slider 0,62–0,98 y valve 0,46–0,60 (FPR de valve
  0,74–0,93). `/stats` exponía los valores erróneos.

Para verificar la subida: `outputs/a41/artifacts_md5.txt` (md5 de los 96 ficheros).
