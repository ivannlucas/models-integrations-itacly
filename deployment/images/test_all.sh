#!/usr/bin/env bash
# Run every environment's tests one after another: the shared one, then each model's own
# (deployment/images/model_env.sh <shared|plugin> --test: its unit tests and, for a model, its golden).
# Each env is capped at TEST_MEM_MAX (default 8G, via systemd-run --user): in WSL a model that
# overflows takes the whole machine down if it has no cap. FRESH=1 rebuilds every env from scratch.
# Logs, JUnit reports and a one-line-per-env summary go to .venvs/_test_logs/.
# Usage: deployment/images/test_all.sh [shared|plugin ...]   (default: shared and every plugin)
# Data that lives outside the repo is passed through GOLDEN_A40_SPLITS, GOLDEN_A43_CYCLES, GOLDEN_A45_CYCLES.
set -uo pipefail
cd "$(dirname "$0")/../.."
logs=".venvs/_test_logs"; mkdir -p "${logs}"
mem="${TEST_MEM_MAX:-8G}"
if [ "$#" -eq 0 ]; then
  set -- shared $(ls -d app/plugins/ml*/ | xargs -n1 basename | sort)
fi
capped() { systemd-run --user --scope -q -p MemoryMax="${mem}" "$@"; }
echo "--- $(date '+%F %T') start: $# envs, MemoryMax=${mem}" >> "${logs}/summary.log"
for target in "$@"; do
  t0=$(date +%s)
  [ "${FRESH:-0}" = "1" ] && rm -rf ".venvs/$([ "${target}" = shared ] && echo _shared || echo "${target}")"
  TEST_JUNIT_DIR="${PWD}/${logs}" capped deployment/images/model_env.sh "${target}" --test \
    > "${logs}/${target}.log" 2>&1; rc=$?
  echo "$(date +%T) rc=${rc} ${target} $(( $(date +%s) - t0 ))s :: $(grep -E '(passed|failed|error|Killed)' "${logs}/${target}.log" | tr '\n' ' ')" >> "${logs}/summary.log"
done
echo "--- $(date '+%F %T') DONE" >> "${logs}/summary.log"
