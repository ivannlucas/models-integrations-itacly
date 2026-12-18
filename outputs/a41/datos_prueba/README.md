# Datos de prueba — ml41-meat-curing-machinery-acoustic-anomaly

Detecta anomalías en grabaciones de 10 s de una máquina. `machine`, `machine_id` y `snr` no son medidas: eligen
cuál de las 48 combinaciones puntúa el audio. Desde el 2026-12-17 cada máquina usa su **modelo final** (memoria
del Entregable 42 v1.5): **autoencoder baseline** en fan, slider y valve (`anomaly_score` = error medio de
reconstrucción) y **Audio-MAE ViT-Tiny** en pump (`anomaly_score` = distancia de Mahalanobis). La respuesta
dice cuál en `model_type` / `score_type`.

**Origen del audio.** Dataset público MIMII (Zenodo 3384388). El golden es audio real de la combinación que
puntúa, `0_dB_fan/id_00`: 11 anómalos (`abnormal/00000000`–`00000010`) y 11 normales del 10 % final de los
normales (`normal/00000909`–`00000919`), los que el baseline no vio al entrenar. No hay valores inventados: los
esperados salen del código original del 41 (`extract_features` + `score_files`) sobre estos mismos WAV. Los WAV
van en **mono float32**: con ellos el baseline da el mismo score que con los 8 canales originales (bit a bit) y
ocupan la cuarta parte.

Regenerar (descarga de Zenodo por rangos lo que no esté en la copia local de MIMII):
`.venv/bin/python outputs/a41/datos_prueba/generar_datos_prueba.py "$PWD" /tmp/ml41_mimii_cache "inbox/a42/codigo/data/raw/MIMII Dataset"`

| Fichero | Endpoint | Contenido |
|---|---|---|
| `predict_inline_caso_001_anomalo.json` | `POST .../predict` (inline) | WAV anómalo en base64 → `predicted_label` 1 (score 0,5534) |
| `predict_inline_caso_018_normal.json` | ídem | WAV normal → `predicted_label` 0 (score 0,2768) |
| `predict_inline_caso_012_falso_positivo.json` | ídem | WAV normal que el modelo marca como anómalo (score 0,2890; falso positivo documentado) |
| `predict_batch_golden.zip` | `POST .../predict` con `{"mode": "batch", "data_path": "<ruta>"}` | `manifest.csv` (`filename,machine,machine_id,snr`) + los 22 WAV de los golden cases (fan/id_00/0_dB) |
| `expected_golden.csv` | — | `model_type`, `anomaly_score` y `predicted_label` esperados de los 22 casos (umbral 0.2844) |
| `predict_batch_reentrenado_fan_id00_-6dB.zip` | `POST .../predict` batch con `mlflow_run_id` del train de abajo | 22 WAV de `-6_dB_fan/id_00` con `snr=-6_dB` en el `manifest.csv`, la combinación que reentrena `train_fan_id00_-6dB.zip` |
| `train_fan_id00_-6dB.zip` | `POST .../train` con `{"data_path": "<ruta>", "mlflow_run_id": "<run>"}` | `-6_dB_fan/id_00/normal/` (40 WAV) + `abnormal/` (11 WAV) |

Tolerancias (manifest): `predicted_label` exacto; `anomaly_score` ±0,5 % relativo (el plugin reproduce el
original bit a bit en CPU). Resultado esperado del golden: 11/11 anómalos detectados y 8/11 normales marcados
como anómalos (FPR 0,73, coherente con el 0,7255 que el 41 da para esta combinación: el umbral garantiza
FNR ≤ 10 % a costa de muchas falsas alarmas). `caso_013` (normal/00000910, 0,283364) queda un 0,37 % por debajo
del umbral.

**Train.** Entrena desde cero, con el procedimiento original del baseline (`train_baseline`), la combinación
`fan/id_00/-6_dB`: 90 % inicial de los normales a entrenamiento, el 10 % final (4 clips) y los 11 anómalos a la
evaluación del umbral. El resultado se guarda **solo en el run de MLflow** (`baseline.pth` +
`baseline_stats.npz`) y no toca el modelo base. Para predecir con él, hay que pasar `mlflow_run_id` y
`"snr": "-6_dB"`; con otra combinación responde `UserModelUnavailableError` y no recurre al modelo base. Es una
prueba de humo: con 36 clips el modelo aprende poco. El reentrenamiento real usa los ~1000 normales de la
combinación: medido en CPU (2 hilos) con fan/id_00/0_dB completo, 127 s y 1,0 GB de pico; AUC 0,686 y umbral
0,2843, frente a 0,684 y 0,2844 del modelo entregado.

## Resultados comprobados en local (2026-12-17)

- Batch golden: 22/22 dentro de tolerancia (diferencia relativa máxima 1,7e-6, del redondeo a 6 decimales),
  etiquetas idénticas, 0,18 s el lote completo en CPU.
- Inline: los 3 JSON dan el score y la etiqueta esperados.
- ViT-Tiny (pump): el scorer reproduce el golden anterior (audio de -6 dB con el ViT-Tiny de fan/id_00/0_dB,
  `golden_cases_vit_tiny_historico` del manifest) con diferencia relativa máxima 5,8e-7.

## Histórico: golden del ViT-Tiny (hasta el 2026-12-17)

### Resultados comprobados en local (2026-11-09), con el ViT-Tiny en fan

- Inline: los 3 JSON dan el `maha_score` y la etiqueta esperados.
- Batch: 22/22 dentro de tolerancia (diferencia relativa máx. de `maha_score` 2,8e-4, en GPU), etiquetas
  idénticas, recall 1,0 y FPR 0,818 como en el manifest (~2 s).
- Train (MLflow simulado, artefactos base sin tocar): `best_val_loss` 0,888994; n_train/n_val 32/8;
  11 anómalos; auc_maha 0,5227; auc_mse 0,3636; fnr 0,0909; fpr 0,875; recall 0,9091; umbral 41,8206.
  Idéntico en dos ejecuciones en GPU. Tiempo: ~66 s en GPU.
- Train en CPU: ~465 s (~8 min). Las métricas difieren algo porque el original solo usa autocast bf16 en
  CUDA (`best_val_loss` 0,890167; auc_maha 0,5341; fnr 0; fpr 0,75; recall 1,0; umbral 44,2053). No son un
  valor esperado fijo: dependen del dispositivo.
- Predict con el modelo reentrenado (`mlflow_run_id` + `snr` -6_dB) sobre el caso 001: maha_score 61,40,
  `predicted_label` 1 con el umbral nuevo 41,82.
