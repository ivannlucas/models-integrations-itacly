# Datos de prueba — ml22-dairy-raw-milk-price-forecast

Extraídos de la entrega del equipo de IA (ficheros canónicos de la ingesta del 01/10/2026 en
`inbox/a22/codigo/data/`, los mismos con los que se entrenó el artefacto servido) y de los
`golden_cases` del manifest (Tabla 18 de la memoria), sin valores inventados. Regenerar:
`.venv/bin/python outputs/a22/datos_prueba/generar_datos_prueba.py "$PWD"`.

Ensemble GRU + atención con XGBoost/LightGBM/CatBoost que predice el precio publicado de la leche
cruda en España (€/100L) a 4, 12 y 26 semanas. **Inline no recibe datos:** reconstruye las 47
variables desde las fuentes de la versión vigente del modelo base, con fecha de corte `as_of`
(por defecto hoy) y filtro `horizons`. Batch y train reciben las fuentes (ZIP o carpeta).

> **Ojo con `/train`:** cada llamada publica una **nueva versión del modelo base**, y las fuentes
> enviadas pasan a ser las de la predicción inline. No lanzarlo contra un entorno compartido salvo
> que se quiera eso; para volver atrás, `POST /models/ml22-dairy-raw-milk-price-forecast/rollback`.

| Fichero | Endpoint | Contenido |
|---|---|---|
| `fuentes_ingesta_2026-10-01.zip` | batch y train (`data_path`) | `milk_prices.csv`, `dairy_product_prices.csv`, `US_Corn-Futures.csv`, `Brent_Oil-Futures.csv` y `milk_prices_status.json` (agosto de 2026 provisional) |
| `predict_batch.json` | `POST .../predict` | Batch con el ZIP (sustituir `<ruta>`); la fecha de corte es hoy |
| `train.json` | `POST .../train` | Reentreno con el ZIP y `as_of` 2026-10-05, el corte del artefacto entregado (sustituir `<ruta>`) |
| `predict_inline_tabla18_<h>.json`, `predict_inline_tabla18_todos.json` | `POST .../predict` (inline) | Predicción vigente de la memoria con `as_of` 2026-10-05, por horizonte y los tres juntos |
| `expected_golden.csv` | — | Valores de la Tabla 18 (tolerancia 0,005 €/100L) |
| `predict_rechazo_*.json` | `POST .../predict` | 3 casos que deben responder 422 (`expected_rechazos.csv`) |

## Resultados comprobados en local (2026-12-03, servidor real sin S3)

- Inline Tabla 18: 45,15 / 45,03 / 43,23 €/100L, exactos (0,2 s por horizonte, 0,4 s los tres).
  Avisos: dato provisional (agosto de 2026) y, a 4w, que el mes objetivo es el mismo que el actual.
- Batch con el ZIP: los mismos valores (las fuentes acaban en la semana del 03/10/2026), con
  `fecha_corte` = hoy, las 4 fuentes marcadas desactualizadas y su aviso (0,7 s).
- Rechazos: `as_of` 2006-02-01 → `InsufficientHistoryError`; `horizons ["8w"]` → validación del
  DTO; ZIP inexistente → `SourceDataError`.
- Train con estas mismas fuentes (`as_of` 2026-10-05): 161-205 s en CPU, publica v1 y predice
  45,06 / 46,19 / 42,68; MAE de validación interna 0,701 / 1,667 / 3,668 frente a 0,848 / 2,406 /
  4,675 de la persistencia. El rollback devuelve la Tabla 18.
