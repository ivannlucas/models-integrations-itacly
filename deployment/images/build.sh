#!/usr/bin/env bash
# Build one image per model: <DOCKER_IMAGE_NAME>/<model-id>:<version>.
# Usage: deployment/images/build.sh <docker|acr> <version> [plugin ...]   (default: every plugin)
#   docker: local `docker build` (DOCKER_IMAGE_NAME defaults to models-inference-svc)
#   acr:    `az acr build -r ${DOCKER_REGISTRY_SERVER}` (the pipeline; az login done before)
# Each image installs only app/plugins/<plugin>/requirements.txt on python:<python-version>-slim.
set -euo pipefail
cd "$(dirname "$0")/../.."
builder="${1:?docker|acr}"; version="${2:?version}"; shift 2
image_name="${DOCKER_IMAGE_NAME:-models-inference-svc}"
plugins=("$@")
[ ${#plugins[@]} -eq 0 ] && mapfile -t plugins < <(ls -d app/plugins/ml*/ | xargs -n1 basename)
for plugin in "${plugins[@]}"; do
  dir="app/plugins/${plugin}"
  model_id="$(sed -nE 's/^MODEL_ID *= *"([^"]+)".*/\1/p' "${dir}/constants.py")"
  python_version="$(cat "${dir}/python-version")"
  [ -n "${model_id}" ] || { echo "no MODEL_ID in ${dir}/constants.py" >&2; exit 1; }
  tag="${image_name}/${model_id}:${version}"
  echo "== ${tag} (plugin ${plugin}, Python ${python_version})"
  args=(--build-arg "PLUGIN=${plugin}" --build-arg "MODEL_ID=${model_id}"
        --build-arg "PYTHON_VERSION=${python_version}")
  case "${builder}" in
    docker) docker build "${args[@]}" -t "${tag}" . ;;
    acr) az acr build -r "${DOCKER_REGISTRY_SERVER:?}" "${args[@]}" -t "${tag}" . ;;
    *) echo "unknown builder ${builder}" >&2; exit 2 ;;
  esac
done
