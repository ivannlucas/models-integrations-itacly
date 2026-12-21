# Basic Python WebApp Service Template


![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg?logo=docker&logoColor=white)

![Version](https://img.shields.io/badge/version-0.1.62-blue.svg)

![Status](https://img.shields.io/badge/Status-Work_in_Progress-orange.svg) / ![Status](https://img.shields.io/badge/Status-Production_Ready-brightgreen.svg) / ![Status](https://img.shields.io/badge/Status-Maintenance-lightgrey.svg) / ![Status](https://img.shields.io/badge/Status-Archived-red.svg)

A minimal Flask web service template with Swagger documentation, ready for
Docker, and CI with Bitbucket Pipelines and Sonar. Includes basic logging, monitoring, and unit tests.

## Overview

- Framework: Flask with Flasgger (Swagger UI)
- Purpose: Provide a lightweight starting point for REST services, with example endpoint, logging, metrics, and CI
  hooks.
- API Docs: Swagger UI served by the app (see API section)

## Tech Stack

- Language: Python 3.12+
- Web: Flask (`src.main.app`)
- API Docs: Flasgger (`swagger.yaml`)
- WSGI: Gunicorn (production example)
- Package manager: uv/pip. One environment per model (`app/plugins/<plugin>/requirements.txt`) plus the shared code's (`requirements/base.in`)
- Tests: pytest + unittest-style test cases
- CI/CD: Bitbucket Pipelines (`bitbucket-pipelines.yml`), Sonar (`sonar-project.properties`)

## Requirements

- Python 3.12 or newer
- pip
- Optional: Docker, `gcloud` SDK for GCP deployment

There is no repo-wide `requirements.txt`. Each model runs in its own image with its AI team's
library versions, pinned in `app/plugins/<plugin>/requirements.txt` (an exact lock compiled from its
`requirements.in`) with its Python in `app/plugins/<plugin>/python-version`. `requirements/base.in`
holds the only requirements of the shared code (FastAPI, pydantic, boto3, mlflow-skinny, numpy); its
lock `requirements/base.txt` is the shared environment's. Details in `deployment/images/README.md`.

## Install project:

1. Create your new project in repo using Bitbucket (https://bitbucket.org/dashboard/overview) user interface.

2. Clone the newly created repo to your local machine.

   ```bash
    git clone <url_new_project> PROJECT_NAME
   ```

3. Navigate to project folder

    ```bash
     cd <PROJECT_NAME>
    ```

4. Add this template project as a remote

   ```bash
    git remote add template_repository git@bitbucket.org:luce_data/luce-python-cloud-template.git
   ```

5. Fetch the template project

   ```bash
    git fetch template_repository
   ```

6. Create a new main branch from the template main

   ```bash
    git checkout --orphan master template_repository/master
   ```

7. Modify settings following Luce guidelines

    - Sonar properties: projectKey, projectName, sources
    - Setup: name, description, author email, keywords
    - Requirements: add necessary libraries (with version)
    - Bitbucket Pipeline: replace TODOs as needed
    - README: update for your case
    - Changelog: restart changelog table to version 0.0.0


8. Commit and push the template files to your new master branch

   ```bash
    git commit -m "feat: Initial project setup from Luce Python template"
   ```

   ```bash
    git push --set-upstream origin master
   ```

9. Remove the template remote

   ```bash
    git remote remove template_repository
   ```

## Setup

Install [uv](https://docs.astral.sh/uv/). There is no single environment with every model: each
one is built locally exactly like its image, in `.venvs/<plugin>/`, and the shared code's in
`.venvs/_shared/`:

```bash
deployment/images/model_env.sh <plugin>    # e.g. ml25_wine_sulphites
deployment/images/model_env.sh shared
```

To run a model, use its env: `MODEL=<model-id> .venvs/<plugin>/bin/python main.py`.

## Running the application

- Local development (runs the Flask dev server with metrics setup):
  ```bash
  python main.py
  ```
  Entrypoint flow: `main.py` → `src.main.main()` → runs `src.main.app`.

- Production (Gunicorn):
  ```bash
  gunicorn -c gunicorn.conf.py src.main:app
  ```
  Note: The Flask application object is `app` inside the module `src.main`.

- Docker:
  ```bash
  docker build -t basic_webapp .
  docker run -p 8080:8080 -e APP_ENV=dev -e HOST=0.0.0.0 -e PORT=8080 basic_webapp
  ```

- Google App Engine (App Engine config present at `app.yaml`):
    - TODO: Document exact `gcloud app deploy` steps and required service account/permissions.

- Custom:
    - TODO: Explain how to configure and run the application

## Environment variables

- `APP_ENV`: Environment where the application runs (e.g., `dev`, `test`, `prod`). Used to select configuration.
- `HOST`: Host interface to bind (e.g., `0.0.0.0`).
- `PORT`: Port to bind (e.g., `8080`).
- `LOG_LEVEL`: Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`).
- `LOG_TIMEZONE`: Timezone for logs (e.g., `UTC`, `Europe/Madrid`).
- `DEEP_LOG`: Enables deep logs (`0` or `1`).

Notes:

- Config and environment resolution is handled by helper functions in `src.utils.io` (see codebase).
- Logs are written under the `logs/` directory; metrics are written via `Monitoring`/`Metric` to a CSV (e.g.,
  `metrics_example.csv`).

## API and Swagger

- Base URL example during local run: `http://<HOST>:<PORT>/`
- Swagger UI: typically at `/apidocs/` (served by Flasgger). Example: `http://localhost:8080/apidocs/`
- Swagger spec file: `swagger.yaml` at repo root (loaded by the app at startup).

Available endpoints (from current implementation):

- `GET /` → returns a JSON welcome message.

### Modelo base versionado (ml13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24)

- `POST /models/<id>/train` — `mlflow_run_id` opcional. Cada reentreno correcto se publica como
  nueva versión del modelo base (`artifacts/fixed/<carpeta>/versions/<vN>/`, puntero
  `current.json`) y se sirve al momento. La respuesta incluye `base_version`. Si la subida al run
  de MLflow falla, la base se publica igual y `upload_warning` lo indica.
- `POST /models/<id>/rollback` — cuerpo opcional `{"version": "v2"}`; sin cuerpo vuelve a la
  versión anterior. 404 si la versión no existe, 409 si la vigente es v0, 501 en los demás modelos.
- `GET /models/<id>/stats` — incluye `base_version` (versión, padre, run, fecha, métricas).
- Si la versión vigente no carga al arrancar, el modelo responde 503 (no hay `/rollback` posible):
  se recupera apuntando `artifacts/fixed/<carpeta>/current.json` a la versión anterior (p. ej.
  `{"version": "v2"}`) y reiniciando.
- ml15 acepta además `reference_prices_path` y `reference_financial_path` (juntos) para renovar
  sus históricos exógenos de referencia; ml21 publica el CSV de entrenamiento como su panel.
- ml19 entrena sobre el `dataset_v7_fe.csv` que genera el ETL del equipo de IA y lo publica como su
  dataset de inferencia (las predicciones avanzan con cada reentreno).
- ml24 publica la serie de entrenamiento (sus 5 productos) como la serie de inferencia y acepta
  `exog_path` para renovar las exógenas mensuales; sin `validation_year`/`test_year`, el test es el
  último año completo de la serie y la validación el anterior.
- ml22 recibe en `data_path` un ZIP (o directorio) con los 4 ficheros canónicos de
  `scripts/ingest_v15_sources.py` (`milk_prices.csv`, `dairy_product_prices.csv`,
  `US_Corn-Futures.csv`, `Brent_Oil-Futures.csv`, y `milk_prices_status.json` opcional) y los
  publica como fuentes de la versión nueva: el inline predice con ellas. `as_of` opcional fija la
  fecha de corte del dataset (por defecto, hoy).
- `/train` es solo síncrono: `?wait=false` responde 501 (ver "Entrenamiento asíncrono").
- `/train` solo lo llama un entorno controlado (un script con una secuencia fija según la
  degradación esperada de cada modelo). Desde la plataforma estos modelos solo predicen, y no
  tienen explicabilidad (SHAP) ni detección de drift (ODD). Operación y baja en los demás repos:
  §9 de `docs/superpowers/specs/2026-10-14-reentreno-actualiza-base-design.md`.

## Entrenamiento asíncrono

`POST /models/<model-id>/train?wait=false` lanza el entrenamiento en un proceso aparte y responde `202`
con el estado del trabajo. El `job_id` es el `mlflow_run_id` del cuerpo (obligatorio). Sin `wait`, o con
`wait=true`, `/train` sigue siendo síncrono como hasta ahora.

```bash
curl -s -X POST "$BASE/models/<model-id>/train?wait=false" \
  -H 'Content-Type: application/json' \
  -d '{"data_path": "s3://<bucket>/<dataset>.csv", "mlflow_run_id": "<run_id>"}'
# 202 {"job_id": "<run_id>", "status": "queued", ...}

curl -s "$BASE/models/<model-id>/train/<run_id>"
# 200 {"status": "running" | "succeeded" | "failed", "result": {...}, "error": ..., "error_type": ...,
#      "http_status": ...}
```

| Código | Significado |
|---|---|
| 202 | Trabajo creado o ya existente para ese `job_id` (reintentar el POST es seguro) |
| 400 | `mlflow_run_id` vacío, o el run no existe en MLflow |
| 501 | El modelo publica su base en cada `/train` (ml13–19, 21–24): solo síncrono |
| 409 | Ya hay otro entrenamiento de ese modelo en curso en el pod (también `POST /train` síncrono si hay uno asíncrono en curso, y al revés) |
| 404 | (GET) No hay trabajo con ese `job_id` para este modelo |
| 503 | MLflow no accesible (reintentable) |
| 500 | Error inesperado del servicio; en el GET, también un trabajo `succeeded` cuyo `async_train/result.json` no se puede leer de MLflow (el detalle lo explica; no es reintentable como el 503) |

El estado de un trabajo nunca cambia una vez terminal. Reenviar el mismo `job_id` devuelve el trabajo
existente, también si falló: para reintentar hay que crear un run nuevo en MLflow y usar su id.

El estado vive en el run de MLflow (etiquetas `async_train.*` y artefacto `async_train/result.json`).
Si el proceso deja de dar señales más de `TRAIN_JOB_STALE_AFTER_S` segundos (600 por defecto; latido cada
`TRAIN_JOB_HEARTBEAT_S`, 60), el GET lo devuelve como `failed` con `error_type: "TrainJobLost"`.
Si sigue en `queued`/`running` más de `TRAIN_JOB_MAX_DURATION_S` segundos desde que se envió (43200 por
defecto, 12 h), el pod que lo lanzó detiene el proceso (SIGTERM y, si no para, SIGKILL) y cualquier GET lo
devuelve como `failed` con `error_type: "TrainJobTimeout"`; así un `train()` colgado no deja el modelo en 409.

Un trabajo `failed` lleva `http_status`: el código que habría devuelto `POST /train` síncrono con ese
error (400 datos inválidos o fichero inexistente, incluidas subclases de `ValueError` como los errores de
lectura de pandas; 413 ZIP fuera de límites; 501 modelo no reentrenable; 502 no se pudo guardar el modelo
reentrenado; 500 resto, `TrainJobLost` y `TrainJobTimeout`). Es lo que debe mapear el consumidor;
`error_type` (nombre exacto de la clase) se mantiene por compatibilidad. En `queued`, `running` y
`succeeded` es `null`.

El proceso de entrenamiento corre con prioridad de CPU rebajada (`os.nice(TRAIN_JOB_NICE)`, 10 por
defecto) para que, con la CPU saturada, las predicciones y las sondas de liveness sigan respondiendo.

El 409 y la idempotencia por `job_id` se controlan dentro del proceso: el servicio debe desplegarse con
**1 réplica y 1 worker** (`uvicorn` sin `--workers`, `WEB_CONCURRENCY` sin definir o a 1) por modelo. Con
más workers el arranque lo avisa en el log y dos entrenamientos del mismo modelo podrían solaparse.

Solo para los modelos que guardan el reentreno en su run de MLflow (aplicativos sectoriales): su
`train()` no debe sobrescribir el artefacto fijo en disco (se comparte con el proceso que sirve
predicciones). Los de modelo base versionado siguen siendo síncronos.

## Predicción asíncrona (por lotes)

Solo los modelos con `async_predict=True` en `app/registry.py` (hoy ml5, vídeo de comportamiento
bovino). `POST /models/<model-id>/predict?wait=false&job_id=<id>` con un cuerpo `mode=batch` lanza la
predicción en un proceso aparte y responde `202`; `GET /models/<model-id>/predict/jobs/<id>` devuelve el
estado y, al terminar bien, en `result` el mismo cuerpo que habría devuelto `POST /predict` síncrono.
Sin `wait` (o con `wait=true`) `/predict` es síncrono como siempre; `mode=inline` siempre es síncrono.

```bash
curl -s -X POST "$BASE/models/ml5-meat-cow-behaviour/predict?wait=false&job_id=<task_id>" \
  -H 'Content-Type: application/json' -d '{"mode": "batch", "data_path": "s3://<bucket>/video.mp4"}'
# 202 {"job_id": "<task_id>", "status": "queued", ...}
curl -s "$BASE/models/ml5-meat-cow-behaviour/predict/jobs/<task_id>"
```

El `job_id` lo elige el cliente (el orquestador manda el id de su tarea) y hace el POST idempotente;
sin él se genera uno. Cada trabajo es un run del experimento de MLflow `PREDICT_JOB_EXPERIMENT`
(`datagia-async-predict`) con etiquetas `async_predict.*` y el resultado en
`async_predict/result.json.gz`. Códigos: `409` si ya hay `PREDICT_JOB_MAX_CONCURRENT` (1) en curso en el
pod, `501` si el modelo no tiene predicción asíncrona, `400` `job_id` no válido, `503` MLflow no
accesible; un `failed` lleva `http_status` (413, 422 o 500, lo que habría dado el síncrono).
Variables: `PREDICT_JOB_HEARTBEAT_S` (60), `PREDICT_JOB_STALE_AFTER_S` (600 → `PredictJobLost`),
`PREDICT_JOB_MAX_DURATION_S` (43200 → `PredictJobTimeout`), `PREDICT_JOB_NICE` (10). El proceso hijo
carga su propia copia del modelo: en GPU hace falta memoria para dos. Diseño:
`docs/superpowers/specs/2026-11-13-prediccion-asincrona.md`.

## Tests

**Use one test file for each module. It should be named test_your_module_name.**

You can run them with either pytest command (in project root) or with a configuration on Pycharm:

Run on Pycharm:

1. Run > Edit Configurations...
2. Set Target: Script path
3. Path: path/to/project/<PROJECT_NAME>/tests
4. Working directory: path/to/project/<PROJECT_NAME>
5. Then, run the configuration

Each test runs in the environment it belongs to (`tests/plugin_env.py`): a model's tests
(`test_mlNN_*`, `@pytest.mark.plugin("mlNN")`) only in that model's env, the shared code's in every env.

```bash
deployment/images/model_env.sh <plugin> --test   # its unit tests + its golden cases, in its env
deployment/images/model_env.sh shared --test     # the shared code's unit tests
deployment/images/test_all.sh                    # every env, one after another, memory-capped
```

A single test, inside an env that already exists:

```bash
TEST_PLUGIN=ml25_wine_sulphites .venvs/ml25_wine_sulphites/bin/python -m pytest tests/unit/test_ml25_postprocessing.py
```

Pytest configuration/fixtures live in `tests/conftest.py`.

## Useful scripts/commands

- Run app (dev): `python main.py`
- Run with Gunicorn: `gunicorn -c gunicorn.conf.py src.main:app`
- Run tests: `deployment/images/model_env.sh <plugin|shared> --test`, or `deployment/images/test_all.sh`
- Docker build/run: see commands above
- CI: configured in `bitbucket-pipelines.yml` (executed by Bitbucket Pipelines)
- Sonar: configuration in `sonar-project.properties` (execution handled in CI)

## Project structure

Current top-level layout:

```
basic_webapp/                 # The main project root directory
├── src/                 # The main Python package containing the application's source code
│   ├── main.py               # The core application file (e.g., Flask app initialization, routes)
│   ├── templates/            # Directory for HTML templates (e.g., html)
│   └── utils/                # Utility functions and helper modules (reusable code)
├── data/                     # For static data or configuration files needed by the app
│   └── config.yaml           # Application configuration (e.g., API keys, database settings)
├── deployment/               # All scripts and configs related to deployment (CI/CD, IaC)
│   ├── data/                 # Data files specific to deployment (e.g., database seeds)
│   ├── schemas/              # Validation schemas (e.g., JSON Schema) for configs, tables or APIs
│   ├── scripts/              # Automation scripts for the deployment process
│   │   ├── artifacts/        # Storage for build artifacts (compiled files, packages)
│   │   ├── infra/            # Infrastructure as Code (IaC) scripts (e.g., Terraform, shell)
│   │   └── utils/            # Helper scripts used to doc generation and quality review
├── logs/                     # Directory for application log files
├── tests/                    # Package containing all automated tests
│   ├── unit/                 # Unit tests (testing individual functions in isolation)
│   ├── integration/          # Integration tests (testing how components work together)
│   └── acceptance/           # Acceptance/E2E tests (testing full user flows)
├── .VERSION                  # Simple text file tracking the project's current version
├── app.yaml                  # Configuration file for Google App Engine deployment
├── bitbucket-pipelines.yml   # CI/CD configuration for Bitbucket Pipelines
├── conftest.py               # Pytest configuration file for shared test fixtures
├── Dockerfile                # Instructions to build a Docker container image for the app
├── gunicorn.conf.py          # Configuration file for the Gunicorn production WSGI server
├── LICENSE                   # Copyright/License project information
├── main.py                   # Project root entrypoint (delegates to src.main for Gunicorn)
├── requirements/             # base.in: the shared code's requirements (each model: app/plugins/<plugin>/requirements.in)
├── setup.py                  # Script to package the application as an installable Python library
├── sonar-project.properties  # Configuration for SonarQube/SonarCloud static code analysis
├── swagger.yaml              # OpenAPI (Swagger) specification for API documentation
└── README.md                 # This file! Project documentation.
```

Note: Some folders (e.g., `src/core`, `src/utils`, etc.) contain additional modules such as logging, metrics
and IO utilities.

## Deployment

- Bitbucket Pipelines automates CI/CD (see `bitbucket-pipelines.yml`).
- Docker-based deployment is possible using the provided `Dockerfile`.
- TODO: Provide concrete deployment steps and which environment variables are set by the platform.

## Architecture diagram

- TODO: Link to the architecture diagram of the application
- If you have a screenshot of the app or an architecture diagram, place it using `![Alt Text](path/to/image.png)`.

## Versioning

We use the internal policy referenced at:
https://sites.google.com/luceit.es/luceit/otros/devops/devops-politica_de_versionado

## Changelog

| Version | Date (last change) |  Developer   | Changes                      |
|:-------:|:-------------------|:------------:|
:-----------------------------|
| v0.1.62 | 24/06/2026         | Pablo    | chore: merge staging into develop, resolve conflict in get_stats_use_case |
| v0.1.61 | 19/06/2026         | Trinidad | feat: added mlflow logic 
| v0.1.60 | 19/06/2026         | Alejandro Flores | feat: integrate ml31-cereals-residue-optimizer plugin (sklearn regression surrogate, trains) |  
| v0.1.59 | 19/06/2026         | Alejandro Flores | feat: integrate ml30-meat-traceability-detection plugin; fix ml7-cereals-grain-pest-detection plugin |  
| v0.1.58 | 19/06/2026         | Pablo | fix: fixed plugin to allow videos |  
| v0.1.57 | 19/06/2026         | Pablo | feat: add TORCH_HOME env var |  
| v0.1.56 | 17/06/2026         | Alejandro Flores | feat: integrate ml7-cereals-grain-pest-detection plugin |  
| v0.1.55 | 17/06/2026         | Alejandro Flores | fix: add missing ml2-fungal fake factory in conftest |  
| v0.1.54 | 16/06/2026         | Alejandro Flores | feat: integrate ml5-meat-cow-behaviour |  
| v0.1.53 | 16/06/2026         | Alejandro Flores | feat: integrate ml2-fungal-cnn-disease-detection plugin |  
| v0.1.52 | 15/06/2026         | Pablo | feat: refactor artifact store for plugins to use repo root |  
| v0.1.51 | 15/06/2026         | Pablo | fix: refactor artifact store for plugins |  
| v0.1.50 | 15/06/2026         | Pablo | fix: missing artifacts folder |  
| v0.1.49 | 11/06/2026         | Pablo | fix: async block /health probe so container stop
 |  
| v0.1.48 | 11/06/2026         | Pablo | fix: batch pred and train |  
| v0.1.47 | 11/06/2026         | Pablo | fix: batch pred and train |  
| v0.1.46 | 11/06/2026         | Pablo | fix: Added model s3 downloads  |
| v0.1.45 | 10/06/2026         | Pablo | fix: Added s3 download datasets  |
| v0.1.44 | 09/06/2026         |     Pablo        | fix: added headless opencv |   
| v0.1.43 | 09/06/2026         |     Pablo        | fix: replace opencv-python with opencv-python-headless to fix libxcb missing in container |
| v0.1.42 | 09/06/2026         |     Pablo        | fix: add root /health endpoint for K8s liveness and readiness probes |
| v0.1.41 | 09/06/2026         | Alejandro Flores | Register ml8-plugin |
| v0.1.39 | 08/06/2026         | Alejandro Flores | fix bitbucket-pipelines.yml |
| v0.1.38 | 08/06/2026         | Alejandro Flores | update .gitignore |
| v0.1.37 | 08/06/2026         | Alejandro Flores | Typed plugin responses; fix duplicate ModelEntry train fields |
| v0.1.36 | 08/06/2026         | Pablo    | Add docstrings to ml25 module |  
| v0.1.35 | 05/06/2026         | Alejandro Flores | Enable sonar.verbose=true (temporary) to debug SonarQube quality gate failure in CI |
| v0.1.34 | 05/06/2026         | Alejandro Flores | Fix duplicate train kwargs SyntaxError in main.py, refresh CLAUDE.md, wrap long lines in train_dto |
| v0.1.33 | 05/06/2026         | Alejandro Flores | Fix missing module docstrings, misplaced docstring in stats_dto, rename pH param, remove no-else-return |
| v0.1.32 | 05/06/2026         | Alejandro Flores | Delete dead wine_sulphite plugin files to fix SonarQube broken import bugs and 0% coverage |
| v0.1.31 | 05/06/2026         | Alejandro Flores | Remove uncovered except block from train endpoint to fix SonarQube |
| v0.1.30 | 05/06/2026         | Alejandro Flores | Add _reload_classifier test to reach SonarQube coverage threshold |
| v0.1.29 | 05/06/2026         | Alejandro Flores | ModelEntry train defaults to None, fallback resolved in router_factory |
| v0.1.28 | 05/06/2026         | Alejandro Flores | Fix ModelEntry train field defaults (SonarQube lambda smell) |
| v0.1.27 | 05/06/2026         | Alejandro Flores | Fix missing train fields in ModelEntry dataclass |
| v0.1.26 | 05/06/2026         | Alejandro Flores | Fix SyntaxError in ml25 model_loader |
| v0.1.25 | 05/06/2026         | Alejandro Flores | Fix post-merge: SyntaxError, lint, StatsResponse schema, tests |
| v0.1.24 | 05/06/2026         |   Pablo      | Artifact store fix tests		 |
| v0.1.23 | 05/06/2026         |   Pablo      | Artifact store fix				 |
| v0.1.22 | 05/06/2026         |   Pablo      | Artifact store mock				 |
| v0.1.21 | 05/06/2026         |   Pablo      | Artifact store mock				 |
| v0.1.20 | 28/05/2026         |   Trinidad   | Added modelo10-lacteo logic  |
| v0.1.0  | 28/05/2026         |  Ivan Lucas  | Plugin architecture, ML-25 wine-sulphite model, S3 artifact store, MODEL env var filtering |
| v0.0.1  | 17/02/2026         | javier.perez | Luce IT repository structure |
| v0.0.0  | 15/02/2026         |  Ivan Lucas  | Base project                 |


## Authors

![Maintained by](https://img.shields.io/badge/Maintained_by-Data_Team-blueviolet.svg)

- xxxx

## License

![License](https://img.shields.io/badge/License-Proprietary-red.svg) ![Confidential](https://img.shields.io/badge/Confidential-Luce_IT_Internal-critical.svg)

Copyright © 2025 Luce Innovative Technologies

All rights reserved.

This source code and its documentation are the confidential and proprietary
information of Luce Innovative Technologies ("Confidential Information").
You shall not disclose such Confidential Information and shall use it only
in accordance with the terms of the license agreement you entered into
with Luce Innovative Technologies.

Dissemination of this information or reproduction of this material is strictly
forbidden unless prior written permission is obtained from Luce Innovative Technologies.