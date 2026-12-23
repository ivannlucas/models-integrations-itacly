# CLAUDE.md — inference-pan-model

Repo de plugins de inferencia de DatagIA (arquitectura hexagonal). Este fichero es solo
navegación — el detalle de cada tarea vive en su skill correspondiente, no lo dupliques aquí.

## Stack

- Python, FastAPI, arquitectura hexagonal: `app/domain` (puertos), `app/application` (casos
  de uso genéricos), `app/infrastructure` (DI, router_factory, artifact store), `app/plugins/<nombre>`
  (implementación concreta de cada modelo).
- Cada modelo = 1 plugin autocontenido, expuesto en `/models/<model-id>/...`. La lógica común a
  todos los plugins vive fuera de ellos y no se copia en cada uno: `app/domain/services/`
  (`mlflow_artifacts`, `plugin_runtime`, `torch_device`, `batch_rows`, `xai_values`, `image_cam`,
  `ultralytics_settings`, `numba_cache`, `image_thumbnail`) y
  las bases de DTOs en `app/application/dto/plugin_dto.py`. Detalle en `plugin-integration`.
- Una imagen Docker por modelo, con solo sus librerías y en las versiones de su equipo de IA:
  `app/plugins/<nombre>/requirements.in` → lock `requirements.txt` + `python-version`. No hay
  entorno con todos los modelos: `requirements/base.in` es lo único que necesita el código
  compartido. El `requirements.txt` raíz solo incluye eso y las herramientas de test, para los
  pasos compartidos de infraestructura que ejecutan `pytest tests/unit/`; nunca lleva librerías de
  modelo. Detalle en `deployment/images/README.md`.
- Tests: `pytest`, en `tests/unit/`; golden cases de cada modelo contra el plugin real en
  `tests/golden/` (informes en `outputs/golden_runs/<entorno>/`). Cada test corre en su entorno
  (`tests/plugin_env.py`): `deployment/images/model_env.sh <plugin|shared> --test`, o
  `deployment/images/test_all.sh` para todos. Un test de un modelo se llama `test_mlNN_*` o lleva
  `@pytest.mark.plugin("mlNN")`; un fichero compartido no importa a nivel de módulo librerías de modelo.
- Artefactos: local en `artifacts/<ARTIFACT_FOLDER_NAME>/` o en
  `s3://<STORAGE_BUCKET>/artifacts/fixed/<ARTIFACT_FOLDER_NAME>/`.

## Convención de carpetas de trabajo

Por modelo se usa el código `aNN` del caso de uso (`a07`, `a33`…):

| Ruta | Contenido | ¿Se commitea? |
|---|---|---|
| `inbox/aNN/manifest.yaml` | Manifest extraído (`manifest-extraction`) | **Sí** |
| `inbox/aNN/entregable/` | Memoria `.docx` entregada por el equipo de IA | **Sí** |
| `inbox/aNN/codigo/` | Código original del equipo de IA (datasets, checkpoints, a veces su propio `.git`) | **No** — excluido por `inbox/*/codigo/` en `.gitignore` |
| `outputs/aNN/` | Fichas institucionales, `datos_*.json` e informe de verificación | **Sí** |
| `outputs/*.md` | Informes transversales a varios modelos | **Sí** |
| `app/plugins/<nombre>/` | Plugin integrado | **Sí** |
| `artifacts/<ARTIFACT_FOLDER_NAME>/` | Copia local de los artefactos (la fuente es S3) | **No** |

**`codigo/` es lo único de `inbox/` que nunca se commitea.** Si al mover código entregado a
`codigo/` Git marca como borrados ficheros que antes estaban rastreados en `inbox/aNN/`, ese
borrado es correcto y se commitea.

## Skills disponibles

| Cuándo | Skill |
|---|---|
| Vas a integrar un modelo nuevo desde cero | `.claude/skills/manifest-extraction/SKILL.md` primero, luego `.claude/skills/plugin-integration/SKILL.md` |
| Vas a generar las fichas institucionales | `.claude/skills/docs-generation/SKILL.md` |
| Vas a validar que un plugin está listo para PR | `.claude/skills/verification/SKILL.md` |
| Vas a conectar un plugin ya verificado con el front de la plataforma | `.claude/skills/front-integration/SKILL.md` |
| Vas a conectar un plugin ya verificado con el servicio de explicabilidad (SHAP) | `.claude/skills/explainability-integration/SKILL.md` |
| Vas a conectar un plugin ya verificado con el servicio de detección de drift (ODD) | `.claude/skills/odd-integration/SKILL.md` |

## Orden de trabajo estándar para un modelo nuevo

1. `manifest-extraction` — genera `inbox/aNN/manifest.yaml`
2. `plugin-integration` — escribe `app/plugins/<nombre>/` y registra en `app/registry.py`
3. `verification` — checklist técnico + correctitud contra golden dataset, en bucle hasta verde
4. `docs-generation` — genera los 3 documentos institucionales en `outputs/aNN/`
5. Revisión humana del `verification_report.md` y los documentos antes de abrir PR

## Reglas que nunca se saltan

- Todo plugin lleva `mlflow_utils.py`, sin excepción, aunque el modelo no soporte hoy
  reentrenamiento por usuario.
- Nunca merge directo a `develop` — siempre PR + revisión humana.
- Nomenclatura obligatoria de plugin: carpeta `mlNN_<sector>_<desc>` (sector en inglés:
  `cereals`, `dairy`, `meat`, `wine`…), `MODEL_ID` = la misma cadena con guiones y
  `ARTIFACT_FOLDER_NAME` = el nombre de la carpeta. Detalle en `plugin-integration`.
- Nunca se inventa un golden case: sale del dataset real (`inbox/aNN/codigo/.../data/splits/`)
  o de una tabla de resultados auditada en la memoria — nunca de la imaginación del agente.
- Si un caso del golden dataset falla la tolerancia, no se silencia ni se ajusta la tolerancia
  para que pase — se investiga y se documenta.
- El artefacto base nunca se sobrescribe **en el sitio**. En los modelos con
  `BASE_ARTIFACT_FOLDER` (ml13, 14, 15, 16, 17, 18, 19, 21, 22, 23 y 24) cada `/train` publica una versión
  nueva en `artifacts/fixed/<carpeta>/versions/<vN>/` y mueve `current.json`; `POST /rollback`
  vuelve atrás. En el resto, el modelo reentrenado vive solo en su run de MLflow. Diseño:
  `docs/superpowers/specs/2026-10-14-reentreno-actualiza-base-design.md`.
- La ficha técnica y la ficha funcional se generan siempre con la plantilla paramétrica fija
  (`docs-generation/ficha-modelo/`, ver su `SKILL.md`), nunca redactando o editando el .docx
  del modelo anterior a mano — así se garantiza el mismo formato para los 48 modelos.