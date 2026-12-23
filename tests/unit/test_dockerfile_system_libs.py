"""The model image keeps the system libraries that the wheels of its lock load from the system.

The Dockerfile installs build-essential only to build some wheels and removes it afterwards with
``apt autoremove``, which also takes away whatever came in with it: libgomp1 (OpenMP) arrives
through gcc. lightgbm does not bundle libgomp, so without ``libgomp1`` in the apt line its import
fails with ``libgomp.so.1: cannot open shared object file`` (ml22 in INT, 0.2.91). torch, xgboost
and scikit-learn bundle their own copy and do not need it.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGINS = ROOT / "app" / "plugins"

# Package of a lock -> Debian package that must be installed on its own in the Dockerfile.
SYSTEM_LIBS = {"lightgbm": "libgomp1"}


def _apt_packages() -> set[str]:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    line = re.search(r"apt install -y --no-install-recommends ([^\\&]+)", dockerfile)
    assert line, "the Dockerfile has no 'apt install -y --no-install-recommends' line"
    return set(line.group(1).split())


@pytest.mark.parametrize("lock", sorted(PLUGINS.glob("ml*/requirements.txt")),
                         ids=lambda p: p.parent.name)
def test_system_libraries_survive_autoremove(lock):
    text = lock.read_text(encoding="utf-8")
    apt = _apt_packages()
    for package, debian in SYSTEM_LIBS.items():
        if re.search(rf"^{package}==", text, re.M):
            assert debian in apt, (
                f"{lock.parent.name} installs {package}, which loads {debian} from the system: "
                f"add {debian} to the Dockerfile's apt install line")
