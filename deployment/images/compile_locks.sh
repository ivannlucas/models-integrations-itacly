#!/usr/bin/env bash
# Compile app/plugins/<plugin>/requirements.in (+ requirements/base.in) into the exact lock
# app/plugins/<plugin>/requirements.txt that the model's image installs, and "shared":
# requirements/base.in alone into requirements/base.txt, the lock of the shared env (.venvs/_shared).
# Usage: deployment/images/compile_locks.sh [shared|plugin ...]   (default: shared and every plugin)
# Upgrades are explicit: edit the .in and re-run; the lock never floats on rebuilds.
# torch build: app/plugins/<plugin>/torch-build says "cuda" for the models whose pod has a GPU
# (gpu-patch.yaml of their overlay in the INT and PRO ops repos): they keep the PyPI wheel, with
# its CUDA libraries. Every other lock that resolves torch is compiled again with the CPU index
# (same version, +cpu build): its pod has no GPU, and the CUDA libraries (~3 GB of nvidia-*,
# triton) only make the image slow to build, push and pull. The lock names that index
# (--extra-index-url) so the image's pip and model_env.sh install from it too.
set -euo pipefail
cd "$(dirname "$0")/../.."
targets=("$@")
[ ${#targets[@]} -eq 0 ] && mapfile -t targets < <(echo shared; ls -d app/plugins/ml*/ | xargs -n1 basename)
status=0
torch_cpu_index="https://download.pytorch.org/whl/cpu"
for target in "${targets[@]}"; do
  if [ "${target}" = "shared" ]; then
    in="requirements/base.in"; out="requirements/base.txt"; python_version="$(cat requirements/python-version)"
  else
    in="app/plugins/${target}/requirements.in"; out="app/plugins/${target}/requirements.txt"
    python_version="$(cat "app/plugins/${target}/python-version")"
  fi
  torch_build="cpu"
  [ -f "app/plugins/${target}/torch-build" ] && torch_build="$(tr -d '[:space:]' < "app/plugins/${target}/torch-build")"
  case "${torch_build}" in cpu|cuda) ;; *) echo "FAIL  ${target}: torch-build must be cpu or cuda"; status=1; continue ;; esac
  compile() {
    uv pip compile "${in}" -o "${out}" -q \
      --python-version "${python_version}" --python-platform x86_64-manylinux_2_28 \
      --custom-compile-command "deployment/images/compile_locks.sh ${target}" "$@"
  }
  if compile && { [ "${torch_build}" = cuda ] || ! grep -q '^torch==' "${out}" \
      || compile --extra-index-url "${torch_cpu_index}" --index-strategy unsafe-best-match --emit-index-url; }; then
    echo "OK    ${target} (Python ${python_version}$(grep -q '^torch==' "${out}" && echo ", torch ${torch_build}"))"
  else
    echo "FAIL  ${target} (Python ${python_version})"; status=1
  fi
done
exit ${status}
