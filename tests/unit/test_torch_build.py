"""Each model's lock has the torch build its pod needs (deployment/images/compile_locks.sh).

``app/plugins/<plugin>/torch-build`` = ``cuda`` marks the models whose pod runs on a GPU (the
``gpu-patch.yaml`` of their overlay in the INT and PRO ops repos: ml2, ml5, ml6 and ml7 since
2026-12-03). Their lock keeps the PyPI torch wheel with its CUDA libraries. Every other lock with
torch has the ``+cpu`` build of the same version, without CUDA libraries, and names the CPU index
so that the image's pip finds it. The test-only requirements follow the same build.
"""
import re
from pathlib import Path

import pytest

PLUGINS = Path(__file__).resolve().parents[2] / "app" / "plugins"
CPU_INDEX = "--extra-index-url https://download.pytorch.org/whl/cpu"
TORCH_PIN = re.compile(r"^(torch|torchvision|torchaudio)==(\S+)", re.M)
CUDA_LIBS = re.compile(r"^(nvidia-cuda-runtime|nvidia-cudnn|nvidia-cublas|triton)\S*==", re.M)


def _build(plugin_dir: Path) -> str:
    marker = plugin_dir / "torch-build"
    return marker.read_text(encoding="utf-8").strip() if marker.exists() else "cpu"


def _requirement_files():
    return sorted(PLUGINS.glob("ml*/requirements.txt")) + sorted(PLUGINS.glob("ml*/requirements-test.txt"))


@pytest.mark.parametrize("path", _requirement_files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_torch_build_matches_the_pod(path):
    build = _build(path.parent)
    assert build in ("cpu", "cuda"), f"{path.parent.name}/torch-build must be cpu or cuda, not {build!r}"
    text = path.read_text(encoding="utf-8")
    pins = dict(TORCH_PIN.findall(text))
    if not pins:
        assert build == "cpu" or path.name != "requirements.txt", (
            f"{path.parent.name} says torch-build=cuda but its lock has no torch")
        return
    if build == "cuda":
        assert not any(v.endswith("+cpu") for v in pins.values()), pins
        if path.name == "requirements.txt":
            assert CUDA_LIBS.search(text), "a GPU pod's torch without its CUDA libraries"
    else:
        assert all(v.endswith("+cpu") for v in pins.values()), (
            f"CUDA build in a pod without GPU: {pins} (recompile with deployment/images/compile_locks.sh)")
        assert not CUDA_LIBS.search(text), CUDA_LIBS.search(text).group(0)
        assert CPU_INDEX in text, "the +cpu wheels are only on the CPU index: the file must name it"
