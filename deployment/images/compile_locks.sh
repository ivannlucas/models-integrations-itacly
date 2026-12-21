#!/usr/bin/env bash
# Compile app/plugins/<plugin>/requirements.in (+ requirements/base.in) into the exact lock
# app/plugins/<plugin>/requirements.txt that the model's image installs, and "shared":
# requirements/base.in alone into requirements/base.txt, the lock of the shared env (.venvs/_shared).
# Usage: deployment/images/compile_locks.sh [shared|plugin ...]   (default: shared and every plugin)
# Upgrades are explicit: edit the .in and re-run; the lock never floats on rebuilds.
set -euo pipefail
cd "$(dirname "$0")/../.."
targets=("$@")
[ ${#targets[@]} -eq 0 ] && mapfile -t targets < <(echo shared; ls -d app/plugins/ml*/ | xargs -n1 basename)
status=0
for target in "${targets[@]}"; do
  if [ "${target}" = "shared" ]; then
    in="requirements/base.in"; out="requirements/base.txt"; python_version="$(cat requirements/python-version)"
  else
    in="app/plugins/${target}/requirements.in"; out="app/plugins/${target}/requirements.txt"
    python_version="$(cat "app/plugins/${target}/python-version")"
  fi
  if uv pip compile "${in}" -o "${out}" -q \
      --python-version "${python_version}" --python-platform x86_64-manylinux_2_28 \
      --custom-compile-command "deployment/images/compile_locks.sh ${target}"; then
    echo "OK    ${target} (Python ${python_version})"
  else
    echo "FAIL  ${target} (Python ${python_version})"; status=1
  fi
done
exit ${status}
