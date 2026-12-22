#!/usr/bin/env bash
# Build locally the environment of a model's image, or the shared one, and test there. There is no
# environment with every model: each model is tested in its own and the shared code in "shared".
#   .venvs/<plugin>/  = python <python-version> + app/plugins/<plugin>/requirements.txt (+ post_install.sh)
#                       (+ requirements-test.txt: libraries only its tests need, never in the image)
#   .venvs/_shared/   = python requirements/python-version + requirements/base.txt (shared code only)
#   both              + requirements/dev.in (pytest, httpx, PyYAML, flake8, pylint).
# Usage: deployment/images/model_env.sh <plugin|shared> [--test]
#   --test  run the unit tests that belong to that env (tests/plugin_env.py decides which) and, for
#           a model, its golden test if present (tests/golden/test_golden_<plugin>.py), reports in
#           outputs/golden_runs/aislado/ (GOLDEN_REPORT_DIR overrides). Exit status != 0 if any fails.
#           TEST_JUNIT_DIR=<dir> also writes <dir>/<plugin|shared>.{unit,golden}.xml.
# The local Python is the same minor version as the image's (uv picks the patch it has).
set -euo pipefail
cd "$(dirname "$0")/../.."
target="${1:?plugin folder or shared}"
if [ "${target}" = "shared" ]; then
  venv=".venvs/_shared"; lock="requirements/base.txt"; python_version="$(cat requirements/python-version)"
  dir=""; test_plugin=""
else
  dir="app/plugins/${target}"; venv=".venvs/${target}"; lock="${dir}/requirements.txt"
  python_version="$(cat "${dir}/python-version")"; test_plugin="${target}"
fi
uv venv -q --allow-existing --python "${python_version%.*}" "${venv}"
# unsafe-best-match: a lock with torch also names its CPU index, which mirrors other packages too
VIRTUAL_ENV="${venv}" uv pip install -q --index-strategy unsafe-best-match -r "${lock}"
if [ -n "${dir}" ] && [ -f "${dir}/post_install.sh" ]; then
  VIRTUAL_ENV="${venv}" uv pip install -q pip setuptools wheel
  PATH="${PWD}/${venv}/bin:${PATH}" sh "${dir}/post_install.sh"
fi
if [ -n "${dir}" ] && [ -f "${dir}/requirements-test.txt" ]; then
  VIRTUAL_ENV="${venv}" uv pip install -q --index-strategy unsafe-best-match -r "${dir}/requirements-test.txt"
fi
VIRTUAL_ENV="${venv}" uv pip install -q -r requirements/dev.in
echo "env ready: ${venv} ($("${venv}/bin/python" -V))"
if [ "${2:-}" = "--test" ]; then
  status=0
  junit() { [ -n "${TEST_JUNIT_DIR:-}" ] && echo "--junitxml=${TEST_JUNIT_DIR}/${target}.$1.xml"; true; }
  CUDA_VISIBLE_DEVICES= TEST_PLUGIN="${test_plugin}" \
    "${venv}/bin/python" -m pytest -p no:cacheprovider -q $(junit unit) tests/unit || status=1
  # The golden tests read inbox/ and outputs/: only in the integration repo (not in Bitbucket).
  if [ -n "${dir}" ] && [ -f "tests/golden/test_golden_${target}.py" ]; then
    model_id="$(sed -nE 's/^MODEL_ID *= *"([^"]+)".*/\1/p' "${dir}/constants.py")"
    CUDA_VISIBLE_DEVICES= TEST_PLUGIN="${test_plugin}" GOLDEN_ENV_LABEL=aislado \
    GOLDEN_REPORT_DIR="${GOLDEN_REPORT_DIR:-outputs/golden_runs/aislado}" \
      "${venv}/bin/python" -m pytest -p no:cacheprovider -q --confcutdir=tests/golden $(junit golden) \
        "tests/golden/test_golden_${target}.py" || status=1
    echo "report: ${GOLDEN_REPORT_DIR:-outputs/golden_runs/aislado}/${model_id}.json"
  fi
  exit ${status}
fi
