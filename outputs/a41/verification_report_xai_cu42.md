# Verificación — XAI del CU42 servido con ml41 (ml41-meat-curing-machinery-acoustic-anomaly)

Leyenda: **PASS** = ejecutado y correcto · **FAIL** = ejecutado y fallido · **KNOWN ISSUE** = limitación o discrepancia documentada · **PENDIENTE** = requiere acción o decisión humana.

Fecha: 2026-12-17. Revisión motivada por el precedente ml47/ml48 y por la entrega de la **v1.5 de la memoria del Entregable 42** (antes teníamos la v1.1) junto con el código del 42 en `inbox/a42/codigo/`.

## Identificación

| Campo | Valor |
|---|---|
| Caso de uso | CU42, «Implementación del modelo basado en XAI para la detección de puntos críticos de control en los procesos y la maquinaria» |
| Modelo explicado | ml41: desde el 2026-12-17, los modelos finales según la v1.5 del 42. Autoencoder baseline en fan, slider y valve (36 combinaciones) y Audio-MAE ViT-Tiny en pump (12) |
| Dónde se sirve | Servicio de explicabilidad (`retech-lote2-xai-explicabilidad`), `vision/ml41_acoustic/acoustic.py`, `model_id` XAI `ml41_meat_curing_machinery_acoustic_anomaly` |
| Plugin propio | **No hay** plugin ml42 en este repo ni en ningún otro, y no debe haberlo. En el front, `modelo-42` es alias de `modelo-41` (decisión del 2026-12-14). |
| Memoria | `inbox/a42/entregable/… v1.5.docx` (26/10/2026) |
| Código | `inbox/a42/codigo/` (mismo proyecto que `inbox/a41/codigo/` más el subcomando `xai` y `scripts/extract_embeddings_xai.py`, `xai_baseline.py`, `evaluate_xai_faithfulness.py`, `audit_threshold_coherence.py`) |

## ¿Es el caso ml47/ml48?

En estructura, no. El 42 no tiene plugin ni pesos propios: explica los modelos del 41, y en la plataforma ya estaba plegado en ml41 (un único modelo y un alias en el front).

En el método, **sí había una desviación de la misma familia: la explicación que servía la plataforma no era la del 42.** Era una oclusión diseñada por nosotros en la integración de 2026-10:

| | Servido hasta ahora | Método del 42 (`_extract_individual`, score `mahalanobis`) |
|---|---|---|
| Rejilla | 8 bandas × 8 segmentos = 64 regiones de 16 mel × 128 frames (1,28 s) | 8 × 64 = **512 parches** de 16 × 16 (los del ViT; 0,16 s) |
| Oclusión | 0 tras normalizar | 0 tras normalizar (igual) |
| Valor | `original − ocluido` (positivo = «empuja a anómalo») | **Δ = ocluido − original** (sección 5.4) |
| Lectura | rojo = más anómalo | En un audio anómalo, **Δ < 0 (azul)** = parche en el que se apoya la anomalía; Δ > 0 (rojo) = protege la normalidad (sección 5.6) |

Correlación entre ambos mapas sobre los 5 audios de referencia del 42, con el mapa del 42 agregado a la rejilla 8 × 8: entre **−0,63 y −0,96**. Es decir, el signo está invertido y la resolución es más gruesa. El mapa servido contradecía la lectura de colores de la memoria.

## Corrección (servicio XAI, rama `feature/xai-ml41-metodo-a42`, versión 1.1.35)

- `acoustic.py` porta el modo individual del 42 con el score Mahalanobis, que es el «Sistema B» y sistema de referencia de la memoria (sección 8.6). Rejilla de 512 parches; `contribution` = Δ del 42; heatmap con su mapa de color `RdBu_r` y escala simétrica ±max|Δ|.
- **Baseline (2026-12-17).** Al pasar ml41 a los modelos finales (ver la sección
  «Discrepancias», resueltas), el servicio explica también el baseline, el «Sistema C» de la
  sección 8.6, con el método de `scripts/xai_baseline.py`. Log-Mel de 64 bandas, normalizado con los
  estadísticos del entrenamiento. Parches de 8 bandas × 10 tramas (0,32 s): rejilla 8 × ceil(T/10),
  256 parches para 10 s. Oclusión a 0 tras normalizar. Score = MSE medio de reconstrucción de las
  ventanas de 5 tramas. Δ = ocluido − original, con la misma lectura de color.
- Lo que **no** se sirve:
  - El modo global (cohortes y cuadrantes TP/TN/FP/FN). Necesita un conjunto etiquetado y la memoria lo concibe como análisis offline.
  - La auditoría de fidelidad (AOPC frente a 20 órdenes aleatorios). Es un control offline que multiplica el coste por ~20.
  - El score MSE (Sistema A). La propia memoria dice que no representa al detector del 41 (AUC 0,42).

### Golden — PASS

Test `test_ml41_matches_the_cu42_delivered_maps` del servicio XAI. Se salta si no existe `inbox/a42/codigo/`. Usa el checkpoint del 42 (`models/artifacts/vit_tiny_hpo_fan/fan/id_00/0_dB/best.pth`), ajusta Mahalanobis sobre `data/processed/train` con PCA(70), como `_fit_maha_on_train`, y compara con los `.npy` entregados en `data/xai_results/individual_xai/`:

| Audio | maha_score | Memoria | máx \|Δ port − Δ 42\| | correlación |
|---|---|---|---|---|
| abnormal/00000002 | 18,3749 | 18,37 | 1,1e-05 | 1,000000 |
| abnormal/00000182 | 9,5349 | 9,535 | 1,3e-05 | 1,000000 |
| normal/00000002 | 9,2588 | — | 1,6e-05 | 1,000000 |
| abnormal/00000266 | 6,1370 | 6,14 | 1,0e-05 | 1,000000 |
| normal/00000724 | 5,6168 | 5,62 | 1,2e-05 | 1,000000 |

El test automatizado comprueba los dos primeros de la tabla. Los cinco se comprobaron con un script ad hoc equivalente.

**Baseline — PASS.** Test `test_ml41_baseline_matches_the_cu42_delivered_maps`, con el checkpoint del
42 (`baseline_fan_0_dB_id_00.pth`) y los estadísticos reconstruidos. Compara con los 4 mapas
`fig_v14_baseline_*` (8 × 32) entregados. Máx. |Δ port − Δ 42| = 2,4e-7, correlación 1,000000; score
de abnormal/00000002 = 1,6282 (memoria: 1,63). Con los pesos que servimos, que son los del 41, el
mapa de abnormal/00000002 sale mayoritariamente rojo (Δ > 0), mientras que el del 42, con sus pesos,
es mayoritariamente azul. El método es el mismo; cambia la sensibilidad del modelo concreto. Una
explicación del baseline tarda 0,73 s en CPU, frente a 20-57 s del ViT-Tiny.

### Coste — KNOWN ISSUE

Son 513 pasadas del encoder (512 parches más el original), frente a 65 antes. En CPU tarda ~57 s con 1 hilo, ~34 s con 2, ~23 s con 4 y ~20 s con 8; antes eran ~3 s. La llamada se ejecuta en `asyncio.to_thread`, así que `/health` sigue respondiendo. El timeout del front para ml41 pasa de 180 s a 300 s.

### Front (rama `feature/modelo-41-vista-resultados`, versión 1.4.58)

- El panel de explicabilidad de ml41 explica el signo del 42. Las contribuciones se colorean como el mapa: azul negativo, rojo positivo.
- Nueva vista de resultados de ml41, inline y batch, en la línea de las de modelo-1/6/29.
- Desde el 2026-12-17 lee `anomaly_score` y `model_type`, y sigue leyendo `maha_score` en los
  resultados guardados antes. Nombra el modelo de cada combinación y escala cada combinación por
  separado, porque el error del autoencoder (~0,1-1) y la distancia del ViT-Tiny (~5-50) no son
  comparables. Los textos del panel XAI valen para las dos rejillas.

## Cambios v1.1 → v1.5 de la memoria del 42

Hay cuatro revisiones intermedias, 1.2 a 1.5, todas del 26/10/2026 o anteriores. Lo relevante para la integración:

1. **v1.2:**
   - En el modo local, el espectrograma se normaliza con los estadísticos del checkpoint antes de ocluir (0 = media del train). Nuestra integración ya lo hacía.
   - El flujo global se reescribe por eficiencia.
2. **v1.3:** auditoría de fidelidad (Deletion/Insertion, AOPC, test de permutación con 20 órdenes) para mapas globales e individuales. No se sirve (ver arriba).
3. **v1.4:**
   - El caso de referencia se explica con la métrica del 41 (Mahalanobis) y su criterio de éxito (umbral FNR ≤ 10 %). Ese es el score que explicamos.
   - El «recall del 4 %» de la v1.3 era del score MSE con umbral de Youden.
4. **v1.5:** nueva sección 8.6, que define qué sistema explica cada figura (A: MSE/Youden; B: Mahalanobis/FNR, el de referencia; C: baseline). Sin cambios de código ni de resultados.

## Discrepancias — RESUELTAS (decisiones del usuario, 2026-12-17)

1. **Modelo final del 41 según el 42.** No existe una v1.5 de la memoria del 41, así que la v1.5 del 42
   es la fuente de verdad. ml41 sirve ahora baseline en fan, slider y valve y ViT-Tiny en pump, y el
   servicio XAI explica los dos (ver `verification_report.md`, revisión 2026-12-17).
2. **Checkpoint distinto.** Se toma el checkpoint que indica la memoria del 42 en cuanto a modelo. En
   fan/id_00/0_dB los pesos del baseline del 42 (md5 51e6a6ca) no son los entregados con el 41
   (88a16a02): AUC 0,640 frente a 0,684, con los mismos estadísticos. Se sirven los del 41 en las 48
   combinaciones. El método XAI se verifica con los pesos del 42 (golden PASS) y se aplica a los del 41.
3. **Umbral de la etiqueta.** Se mantiene `audit_fnr` (FNR ≤ 10 %), el punto de operación del criterio
   de éxito, que es el que adopta el 42. Con los modelos finales el FPR medio baja de 0,468 a 0,409. La
   nota de la vista de resultados se actualiza: 41 % de media, 62 % en valve.

## Fichas

Regeneradas el 2026-12-17 con la plantilla. Igual que a47 + a48, describen el modelo del caso de uso 41
con la explicabilidad del caso de uso 42 en un único servicio. Se citan los modelos por máquina, el
método de oclusión del 42 y la lectura del signo.
