"""The root requirements.txt is only the shared code and the test tooling.

Infra's shared pipeline steps ("Common Steps") install ``requirements.txt`` and run
``pytest tests/unit/``: without it they fail with ``No module named 'fastapi'``. It must stay the
shared environment (requirements/base.txt + requirements/dev.in) and nothing else: each model's
libraries live in its own lock, and a repo-wide list of them is what per-model images removed.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_root_requirements_is_only_the_shared_environment():
    lines = [line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    entries = [line for line in lines if line and not line.startswith("#")]
    assert entries == ["-r requirements/base.txt", "-r requirements/dev.in"], entries
