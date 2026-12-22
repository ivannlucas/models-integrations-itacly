#!/usr/bin/env bash
# Build one image per model: <DOCKER_IMAGE_NAME>/<model-id>:<version>.
# Usage: deployment/images/build.sh <docker|acr> <version> [plugin ...]   (default: every plugin)
#   docker: local `docker build` (DOCKER_IMAGE_NAME defaults to models-inference-svc)
#   acr:    `az acr build -r ${DOCKER_REGISTRY_SERVER}` (the pipeline; az login done before)
# Each image installs only app/plugins/<plugin>/requirements.txt on python:<python-version>-slim.
#
# BUILD_JOBS images build at once (acr: 6, docker: 1). One after another, the 39 images take
# over 3 h and the Bitbucket step stops at 120 min. Each build writes its own log, printed whole
# when that build ends, so the logs never mix.
# BUILD_TAG (optional) adds a second tag to every image: the pipeline passes
# <version with dashes>-<build number> (e.g. 0-2-91-1370), the tag the INT/PRO overlays use.
# acr: an image whose tags are all in the registry already is skipped, so re-running a step that
# was cut short builds only the missing ones. FORCE_REBUILD=1 builds them all again.
set -euo pipefail
cd "$(dirname "$0")/../.."
builder="${1:?docker|acr}"; version="${2:?version}"; shift 2
case "${builder}" in
  docker) jobs_max="${BUILD_JOBS:-1}" ;;
  acr) jobs_max="${BUILD_JOBS:-6}"; registry="${DOCKER_REGISTRY_SERVER:?}" ;;
  *) echo "unknown builder ${builder}" >&2; exit 2 ;;
esac
image_name="${DOCKER_IMAGE_NAME:-models-inference-svc}"
plugins=("$@")
[ ${#plugins[@]} -eq 0 ] && mapfile -t plugins < <(ls -d app/plugins/ml*/ | xargs -n1 basename)

logdir="$(mktemp -d)"
trap 'rm -rf "${logdir}"' EXIT
built=(); failed=(); skipped=()

build_one() {  # <plugin> <model_id> <python_version> <tag> [<tag> ...]
  local args=(--build-arg "PLUGIN=$1" --build-arg "MODEL_ID=$2" --build-arg "PYTHON_VERSION=$3")
  local tag
  shift 3
  for tag in "$@"; do args+=(-t "${tag}"); done
  case "${builder}" in
    docker) docker build "${args[@]}" . ;;
    acr) az acr build -r "${registry}" "${args[@]}" . ;;
  esac
}

in_registry() {  # every given tag is already in the registry
  local tag
  for tag in "$@"; do
    az acr repository show -n "${registry}" --image "${tag}" >/dev/null 2>&1 || return 1
  done
}

report() {  # print the log of every build that has ended since the last call
  local rc_file plugin rc
  for rc_file in "${logdir}"/*.rc; do
    [ -e "${rc_file}" ] || continue
    plugin="$(basename "${rc_file}" .rc)"; rc="$(cat "${rc_file}")"; rm -f "${rc_file}"
    echo "::::: log ${plugin}"
    cat "${logdir}/${plugin}.log"
    if [ "${rc}" = 0 ]; then
      built+=("${plugin}"); echo "== OK ${plugin}"
    else
      failed+=("${plugin}"); echo "== FAILED ${plugin} (exit ${rc})"
    fi
  done
}

wait_below() {  # wait until fewer than $1 builds are running
  while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do
    wait -n || true
    report
  done
}

for plugin in "${plugins[@]}"; do
  dir="app/plugins/${plugin}"
  model_id="$(sed -nE 's/^MODEL_ID *= *"([^"]+)".*/\1/p' "${dir}/constants.py")"
  python_version="$(cat "${dir}/python-version")"
  [ -n "${model_id}" ] || { echo "no MODEL_ID in ${dir}/constants.py" >&2; exit 1; }
  tags=("${image_name}/${model_id}:${version}")
  [ -n "${BUILD_TAG:-}" ] && tags+=("${image_name}/${model_id}:${BUILD_TAG}")
  if [ "${builder}" = acr ] && [ "${FORCE_REBUILD:-0}" != 1 ] && in_registry "${tags[@]}"; then
    skipped+=("${plugin}"); echo "== ${tags[*]} already in ${registry}: skipped"
    continue
  fi
  wait_below "${jobs_max}"
  echo "== ${tags[*]} (plugin ${plugin}, Python ${python_version}): started $(date +%T)"
  (
    if build_one "${plugin}" "${model_id}" "${python_version}" "${tags[@]}" >"${logdir}/${plugin}.log" 2>&1
    then rc=0; else rc=$?; fi
    echo "${rc}" >"${logdir}/${plugin}.rc.tmp" && mv "${logdir}/${plugin}.rc.tmp" "${logdir}/${plugin}.rc"
  ) &
done
wait_below 1
wait || true
report

echo "== ${#built[@]} built, ${#skipped[@]} skipped (already in the registry), ${#failed[@]} failed"
if [ ${#failed[@]} -gt 0 ]; then
  printf '== FAILED: %s\n' "${failed[@]}"
  exit 1
fi
