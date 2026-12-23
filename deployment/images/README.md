# Una imagen por modelo

Cada modelo se despliega en su propia imagen. La imagen solo lleva su plugin y solo sus librerías,
en las versiones que entregó su equipo de IA. Antes todos los modelos compartían una sola imagen
con un único `requirements.txt`, así que una versión servía para los 39. Por ejemplo, 17 modelos
cargaban pickles de scikit-learn 1.7–1.9 con la 1.5.2, y cada rebuild podía traer versiones nuevas
de cualquier librería sin fijar.

## Ficheros

| Fichero | Qué es | Quién lo edita |
|---|---|---|
| `requirements/base.in` | Lo único que necesita el código compartido (`app/` fuera de `app/plugins/`): FastAPI, pydantic, boto3, mlflow-skinny y numpy sin fijar, porque su versión la pone cada modelo. Todas las imágenes lo instalan debajo de sus librerías. | Plataforma |
| `requirements.txt` (raíz) | Solo `requirements/base.txt` + `requirements/dev.in`: lo instalan los pasos compartidos de infraestructura («Common Steps») para ejecutar `pytest tests/unit/`, que prueba el código compartido; los tests de cada modelo se saltan ahí. No lo usa ninguna imagen y no lleva librerías de modelo (`tests/unit/test_root_requirements.py`). | Plataforma |
| `requirements/base.txt` + `requirements/python-version` | Lock y Python (3.12.16, el de PRO) del entorno compartido, donde se pasan los tests del código compartido. | `base.txt` solo `compile_locks.sh shared` |
| `requirements/dev.in` | pytest, httpx, PyYAML, flake8 y pylint, para pasar tests y lint sobre el entorno de un modelo o el compartido. | Plataforma |
| `app/plugins/<plugin>/requirements.in` | Librerías del modelo con la fuente de cada versión: `[equipo]`, `[artefacto]`, `[rango]`, `[rango→lock]` o `[plataforma]`. | A mano, al integrar o actualizar un modelo |
| `app/plugins/<plugin>/requirements.txt` | Lock exacto con todas las transitivas, generado desde el `.in`. | Solo `compile_locks.sh` |
| `app/plugins/<plugin>/python-version` | Versión exacta de la imagen base `python:<v>-slim`. | A mano |
| `app/plugins/<plugin>/requirements-test.txt` | Opcional. Librerías que solo necesitan los tests del modelo, con versión exacta: `model_env.sh` las instala en el entorno local y la imagen nunca. Hoy solo ml41 (torchaudio, para comparar su log-Mel con el código original). | A mano |
| `app/plugins/<plugin>/post_install.sh` | Opcional. Hoy solo ml5, que compila detectron2 en un commit fijado. | A mano |

## Criterio de versiones (en este orden)

1. **`[equipo]`**: versión que fija la entrega: `inbox/aNN/codigo/requirements*.txt`, `environment.yml`,
   `pyproject.toml`, la memoria o el bloque `framework` del manifest, o la que muestran las salidas de
   sus notebooks (`Ultralytics 8.4.6 Python-3.10.11 torch-2.5.1`, `TensorFlow: 2.21.0`…).
   Si el equipo entregó un freeze completo, sus dependencias transitivas también se fijan
   (`dependencia fijada por el equipo`), salvo las que chocan con la capa de plataforma.
2. **`[artefacto]`**: si el equipo dio un rango o nada, la versión con que se guardó el artefacto
   servido: `_sklearn_version` de los pickles, `metadata.json` de los `.keras`, la versión de
   ultralytics del checkpoint o los metadatos de reproducibilidad.
3. **`[rango]`**: rango del equipo que contiene la versión ya verificada en la plataforma; se fija esa versión.
4. **`[rango→lock]`**: rango del equipo que excluye la versión de la plataforma (o que el Python del
   equipo no admite); el lock resuelve dentro del rango.
5. **`[plataforma]`**: el equipo no dio versión. Se usa la verificada en la plataforma (o la última para
   ese Python) y **hay que pedírsela al equipo**.

**Python** (`python-version`): la versión exacta que declara el equipo (memoria, README,
`environment.yml`); si no, la de sus notebooks de entrenamiento o evaluación; un "3.x+" es solo un
mínimo. Tiene que casar con las librerías del equipo (numpy 2.3+ y pandas 3 exigen 3.11+). La capa de
plataforma impone dos límites: fastapi 0.136 exige **3.10 o superior** (los equipos de 3.8 y 3.9 van
en 3.10) y pydantic-core 2.23 no tiene wheels para **3.14** (los de 3.14 van en 3.13).

Los artefactos se sirven tal como los entregó el equipo. Los que se re-serializaron con scikit-learn
1.5.2 para el entorno compartido (RF de ml1, scaler de ml47) vuelven al original.

torch va en la build que necesita el pod, con la misma versión que fijó el equipo:

- **GPU:** `app/plugins/<plugin>/torch-build` dice `cuda` en los modelos cuyo pod tiene GPU, es
  decir, los que tienen `gpu-patch.yaml` en su overlay de los repos de INT y PRO. Desde el
  2026-12-03 son ml2, ml5, ml6 y ml7. Su lock conserva la wheel de PyPI, con sus librerías CUDA.
- **CPU:** el resto lleva la build de CPU (`torch==2.5.1+cpu` para `torch==2.5.1`). La wheel de
  PyPI arrastra unos 3 GB de librerías CUDA (`nvidia-*`, `triton`) que no se usan sin GPU y
  alargan el build, la subida y la descarga de cada imagen. `compile_locks.sh` recompila esos
  locks con el índice CPU de PyTorch, y el lock nombra ese índice para que lo usen el `pip` de la
  imagen y `model_env.sh`.

Si un modelo pasa a GPU o deja de tenerla, cambia su `torch-build` y recompila su lock.
`tests/unit/test_torch_build.py` falla si un lock no tiene la build que dice su `torch-build`. Las librerías
de la entrega que el plugin no importa no se instalan; cada `.in` lo indica al final.

## Comandos

```bash
deployment/images/compile_locks.sh [shared|plugin ...] # regenerar locks tras editar un .in
deployment/images/model_env.sh <plugin> --test         # entorno local idéntico + sus tests y golden
deployment/images/model_env.sh shared --test           # entorno compartido + tests del código común
deployment/images/test_all.sh [shared|plugin ...]      # lo anterior para todos, uno a uno
deployment/images/build.sh docker <versión> [plugin]   # imágenes locales
deployment/images/build.sh acr <versión> [plugin]      # ACR (lo llama bitbucket-pipelines.yml)
```

Cada imagen se publica como `<DOCKER_IMAGE_NAME>/<model-id>:<versión>`. Lleva `IMAGE_MODEL` y
`MODEL` fijados, y `main.py` se niega a arrancar si alguien le pasa otro `MODEL`.

En el pipeline, las imágenes se construyen en el paso de despliegue de cada rama: «Deploy to
Develop» (`develop`), «Deploy to Staging» (`staging`) y «Deploy to Production» (`master`). Es el
mismo paso que tenía infraestructura (`parent-<rama>-deploy-azure`), en el mismo sitio y también
con lanzamiento manual (`trigger: manual`) y las variables del entorno de despliegue de Bitbucket
(`test` en `develop`, `staging` en `staging` y `production` en `master`, los tres entornos por defecto de Bitbucket que tiene el repositorio): credenciales `AZURE_*` y registro `DOCKER_REGISTRY_SERVER` de
INT en `develop` y de PRO en `master`. Solo cambia qué construye: el paso compartido hacía un
`az acr build` del `Dockerfile` sin `PLUGIN`, una sola imagen, que ya no sirve; este llama a
`build.sh acr`. Los pasos comunes y los posteriores al despliegue siguen siendo los compartidos. Antes del paso manual va uno automático que solo avisa («Deploy pendiente de lanzar a mano»), como en el pipe de infraestructura: Bitbucket no deja que el primer paso sea manual y no cuenta como primero los pasos `type: pipeline`.

Cada imagen lleva además la etiqueta `<versión con guiones>-<número de build>` (`BUILD_TAG`, p. ej.
`xai/models-inference-svc/ml1-wine-pest-disease-detection:0-2-93-1380`). Es la que ponen los
overlays de INT y PRO en `newName: <registro>/xai/models-inference-svc/<model-id>` y `newTag`. El
número es el de la ejecución principal, que muestra la lista de Pipelines y la primera línea del
log del paso de despliegue («Desplegamos en …»). Las ejecuciones hijas de los pasos compartidos
(«Common Steps», «Post Deploy») tienen su propio número: ese no vale para los overlays.

`build.sh acr` lanza 6 builds a la vez (`BUILD_JOBS`). En serie, las 39 imágenes tardan más de
3 h, y el paso de Bitbucket se corta a los 120 min. Las imágenes cuyas etiquetas ya están todas en
el registro se saltan, así que relanzar un paso cortado construye solo las que faltan.
`FORCE_REBUILD=1` las vuelve a construir todas. El log de cada build sale entero al terminar
ese build, sin mezclarse con los demás.

## Tests en local

No hay un entorno con todos los modelos: cada test corre en el entorno al que pertenece, y
`tests/plugin_env.py` lo decide a partir de `TEST_PLUGIN`, que pone `model_env.sh`:

- **Tests de un modelo:** ficheros `test_mlNN_*.py` y `test_golden_mlNN_*.py`, funciones `test_mlNN_*`
  o `@pytest.mark.plugin("mlNN")` (también en un `pytest.param`). Solo se ejecutan en el entorno de
  ese modelo; en los demás, ni se importan (ficheros) o se saltan indicando dónde corren.
- **Tests del código compartido:** todo lo demás. Corren en el entorno compartido y en el de cada
  modelo, así que el código común se prueba también con las versiones de cada equipo. Si necesitan
  una librería que solo tienen algunos modelos (torch, PIL, numba, ultralytics, scikit-learn), la
  piden con `pytest.importorskip` y corren en los entornos que la tienen.

Un fichero compartido no importa a nivel de módulo librerías de modelo ni plugins: si lo hace, el
entorno compartido no llega ni a recoger los tests. `test_all.sh` deja en `.venvs/_test_logs/` un
JUnit por entorno: la unión de lo ejecutado en todos tiene que cubrir todos los tests.

`flake8` y `pylint` están en cada entorno, así que un plugin se analiza con sus imports reales:
`.venvs/<plugin>/bin/python -m pylint app/plugins/<plugin>/`. `pip-audit` se pasa sobre el lock del
modelo: `uvx pip-audit -r app/plugins/<plugin>/requirements.txt`.

## Golden en cada entorno

`tests/golden/` contiene un test por modelo que pasa sus golden cases por `/predict`. Cada run
guarda los avisos de librería: warnings de Python, logs y stderr nativo.

```bash
python -m tests.golden.report summary outputs/golden_runs/aislado
python -m tests.golden.report compare outputs/golden_runs/compartido outputs/golden_runs/aislado
```

Un cambio en un `requirements.in` no se da por bueno sin pasar los golden de ese modelo en su
entorno (`model_env.sh <plugin> --test`).

`test_all.sh` pasa los tests de cada entorno (el compartido y el de cada modelo), uno detrás de otro
y cada uno con un tope de memoria (`TEST_MEM_MAX`, 8G por defecto, vía `systemd-run --user`): en WSL
un modelo que se desborda tumba la máquina entera si no tiene tope. `FRESH=1` rehace los entornos
desde cero. Logs, JUnit y resumen en `.venvs/_test_logs/`. Los datos que no están en el repo se pasan
con `GOLDEN_A06_CODE`, `GOLDEN_A40_SPLITS`, `GOLDEN_A43_CYCLES` y `GOLDEN_A45_CYCLES`.

## Pendiente fuera de este repo

- **Overlays INT/PRO:** cada `overlays/<modelo>/v1/kustomization.yaml` pasa de
  `newName: …/xai/models-inference-svc` a `…/xai/models-inference-svc/<model-id>`.
- **S3 de INT/PRO:** sustituir los artefactos re-serializados por los originales del equipo
  (`ml1_…/rf_riesgo_expert_no_gases.joblib`, sklearn 1.8.0, md5 `12f4ee55…`;
  `ml47_…/scaler_cnn_dns.pkl`, sklearn 1.6.1, md5 `ddae8685…`), comprobando antes que explicabilidad
  y ODD no los cargan.
- **Explicabilidad (SHAP) y ODD** cargan los mismos artefactos con su propio entorno único
  (scikit-learn 1.5.2). Aislar la inferencia no cambia lo que cargan esos servicios.
