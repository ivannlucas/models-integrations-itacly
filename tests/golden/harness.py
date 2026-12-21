"""Golden-case harness: runs a model's golden cases against the real plugin and records warnings.

Each ``tests/golden/test_golden_<plugin folder>.py`` builds a :class:`GoldenRun`, starts the real
service for its model (same wiring as ``main.py``: ``ModelContainer`` + ``make_model_router``,
local artifacts from ``artifacts/<ARTIFACT_FOLDER_NAME>/``, CPU only) and posts each golden case to
``/models/<model-id>/predict`` exactly as the platform does. The expected values and tolerances
come from ``inbox/aNN/manifest.yaml`` (``golden_cases``) or from the files built from them in
``outputs/aNN/datos_prueba/``: never invented here, never relaxed to make a case pass.

Every Python warning and every log record at WARNING or above emitted while the model loads and
predicts is kept, together with the versions of the libraries installed. The point is to see
which models load artifacts saved with other library versions (scikit-learn
``InconsistentVersionWarning``, Keras/TF deserialization notes, ``torch.load`` notes...), so that
each model's image can pin the versions its AI team used.

The result of each model is written to ``$GOLDEN_REPORT_DIR/<model-id>.json`` (or
``<model-id>.partial.json`` when an existing report there ran more cases) (default
``outputs/golden_runs/local``); ``python -m tests.golden.report <dir>`` summarizes a directory.
Run one model per process, as a pod does:

    CUDA_VISIBLE_DEVICES= python -m pytest -p no:cacheprovider tests/golden/test_golden_<x>.py
"""
from __future__ import annotations

import contextlib
import importlib.metadata as importlib_metadata
import json
import logging
import math
import os
import platform
import re
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = REPO_ROOT / "outputs" / "golden_runs" / "local"

# Libraries whose installed version is recorded in every report (missing ones are skipped).
TRACKED_LIBRARIES = (
    "numpy", "pandas", "scipy", "scikit-learn", "joblib", "xgboost", "lightgbm", "catboost",
    "statsmodels", "tensorflow", "tensorflow-cpu", "keras", "torch", "torchvision", "timm",
    "ultralytics", "detectron2", "pytorchvideo", "fvcore", "opencv-python-headless",
    "opencv-python", "Pillow", "albumentations", "librosa", "soundfile", "numba", "shap",
    "pulp", "deap", "pygad", "mlflow", "mlflow-skinny", "pydantic", "fastapi",
)

# A warning or log message matching this is flagged as version-related in the summary.
VERSION_HINT = re.compile(
    r"version|InconsistentVersion|deprecat|incompatib|unpickl|pickle|serializ|"
    r"saved (with|using|by)|trained (with|using)|weights_only|legacy|compile_metrics|"
    r"will be removed|no longer supported|future ?warning",
    re.IGNORECASE,
)
# Warning categories that are about library versions whatever their text says.
VERSION_CATEGORIES = ("InconsistentVersionWarning", "DeprecationWarning",
                      "PendingDeprecationWarning", "FutureWarning", "Pandas4Warning")


def is_version_related(event: dict) -> bool:
    """True for a warning/log/stderr line that is about library versions."""
    return event["level"] in VERSION_CATEGORIES or bool(VERSION_HINT.search(event["message"]))


def installed_versions() -> dict[str, str]:
    """Return ``{distribution: version}`` for the tracked libraries that are installed."""
    found = {}
    for name in TRACKED_LIBRARIES:
        try:
            found[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return found


def repo_path(relative: str | os.PathLike) -> Path:
    """Absolute path of a repo-relative path (inbox/..., outputs/..., artifacts/...)."""
    return REPO_ROOT / relative


def require_paths(*relative: str | os.PathLike, run: "GoldenRun | None" = None) -> None:
    """Skip the test when a golden input is not on disk (``inbox/*/codigo`` is never committed).

    With ``run``, the reason is also kept in the run's report (``notes``), so a model whose cases
    all skip after loading still says why."""
    missing = [str(p) for p in relative if not repo_path(p).exists()]
    if missing:
        reason = f"golden inputs not on disk: {', '.join(missing)}"
        if run is not None and reason not in run.notes:
            run.notes.append(reason)
        pytest.skip(reason)


class _NativeStderr:
    """Lines written to file descriptor 2 while active (filled when the block exits)."""

    def __init__(self) -> None:
        self.lines: list[str] = []


@contextlib.contextmanager
def _native_stderr() -> Iterator[_NativeStderr]:
    """Redirect fd 2 to a temporary file for the block and keep its non-empty lines."""
    import tempfile  # pylint: disable=import-outside-toplevel

    result = _NativeStderr()
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield result
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            sink.seek(0)
            text = sink.read().decode("utf-8", errors="replace")
            result.lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if text:  # still show it, after the block
                sys.stderr.write(text)


class _LogCollector(logging.Handler):
    """Root logging handler that keeps WARNING+ records for the active phase."""

    def __init__(self, sink: list[dict]) -> None:
        super().__init__(level=logging.WARNING)
        self._sink = sink
        self.phase = "load"

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # pylint: disable=broad-exception-caught  # never break the run
            message = str(record.msg)
        self._sink.append({
            "phase": self.phase,
            "kind": "log",
            "level": record.levelname,
            "source": record.name,
            "message": message[:2000],
        })


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def close(expected: Any, obtained: Any, *, atol: float = 0.0, rtol: float = 0.0) -> tuple[bool, float | None]:
    """Return ``(ok, abs_diff)`` comparing two scalars: numbers within atol + rtol*|expected|,
    anything else by equality. ``abs_diff`` is None for non-numeric values."""
    e_num, o_num = _number(expected), _number(obtained)
    if e_num is not None and o_num is not None and not isinstance(expected, bool):
        diff = abs(o_num - e_num)
        return diff <= atol + rtol * abs(e_num) + 1e-12, diff
    return expected == obtained, None


class GoldenRun:  # pylint: disable=too-many-instance-attributes  # one record per model run
    """Collects the cases, warnings and environment of one model's golden run."""

    def __init__(self, model_id: str, *, use_case: str, sources: list[str]) -> None:
        self.model_id = model_id
        self.use_case = use_case
        self.sources = sources
        self.cases: list[dict] = []
        self.events: list[dict] = []
        self.load_error: str | None = None
        self.load_seconds: float | None = None
        self.notes: list[str] = []
        self._collector = _LogCollector(self.events)
        self._client = None
        self._prefix = ""
        self._started = time.time()

    # ── capture ───────────────────────────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Record every warning / WARNING+ log emitted inside the block under ``name``."""
        self._collector.phase = name
        root = logging.getLogger()
        root.addHandler(self._collector)
        with warnings.catch_warnings(record=True) as caught, _native_stderr() as native:
            warnings.simplefilter("always")
            try:
                yield
            finally:
                root.removeHandler(self._collector)
                for item in caught:
                    self.events.append({
                        "phase": name,
                        "kind": "warning",
                        "level": item.category.__name__,
                        "source": f"{Path(item.filename).name}:{item.lineno}",
                        "message": str(item.message)[:2000],
                    })
        # C/C++ cores (xgboost, TensorFlow, torch) write to file descriptor 2, not to Python.
        for line in native.lines:
            self.events.append({"phase": name, "kind": "stderr", "level": "stderr",
                                "source": "fd2", "message": line[:2000]})

    # ── service ───────────────────────────────────────────────────────────────────────────────

    def start(self):
        """Build the model's service like ``main.py`` (only this model) and load it.

        Returns a ``fastapi.testclient.TestClient``; a load failure is recorded and the test
        module fails on its first case.
        """
        # pylint: disable=import-outside-toplevel  # the plugin and its libraries load only here
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.infrastructure.http.dependencies.container import ModelContainer
        from app.infrastructure.http.router_factory import make_model_router
        from app.registry import get_entry

        os.environ.pop("STORAGE_BUCKET", None)  # always the local copy of the fixed artifacts
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"file://{REPO_ROOT}/.golden_mlruns")
        os.environ["MODEL"] = self.model_id
        entry = get_entry(self.model_id)
        app = FastAPI()
        start = time.perf_counter()
        with self.phase("load"):
            try:
                container = ModelContainer(
                    plugin=entry.plugin_class(),
                    model_id=entry.model_id,
                    extra_predict_exceptions=entry.extra_predict_exceptions,
                )
                container.init()
            except Exception:  # pylint: disable=broad-exception-caught  # reported, not raised
                self.load_error = traceback.format_exc(limit=8)
                return None
            finally:
                self.load_seconds = round(time.perf_counter() - start, 2)
        app.state.containers = {entry.model_id: container}
        app.state.load_errors = {}
        app.include_router(
            make_model_router(
                model_id=entry.model_id,
                version=entry.version,
                predict_request_type=entry.predict_request_type,
                predict_response_type=entry.predict_response_type,
                train_request_type=entry.train_request_type,
                train_response_type=entry.train_response_type,
                extra_predict_exceptions=entry.extra_predict_exceptions,
                async_predict=entry.async_predict,
            ),
            prefix=entry.prefix,
        )
        self._prefix = entry.prefix
        self._client = TestClient(app, raise_server_exceptions=False)
        return self._client

    def predict(self, payload: dict) -> tuple[int, Any]:
        """POST ``payload`` to ``/predict`` (inside the ``predict`` phase): ``(status, body)``."""
        if self._client is None:
            pytest.fail(f"{self.model_id} did not load:\n{self.load_error}")
        with self.phase("predict"):
            response = self._client.post(f"{self._prefix}/predict", json=payload)
        try:
            body = response.json()
        except ValueError:
            body = response.text
        return response.status_code, body

    # ── results ───────────────────────────────────────────────────────────────────────────────

    def record(self, case_id: str, *, expected: Any, obtained: Any, ok: bool,
               tolerance: Any = None, diff: Any = None, note: str = "") -> None:
        """Record one golden case (the test asserts ``ok`` right after)."""
        self.cases.append({
            "id": case_id, "ok": bool(ok), "expected": expected, "obtained": obtained,
            "diff": diff, "tolerance": tolerance, "note": note,
        })

    def write(self) -> Path:
        """Write ``<model-id>.json`` to ``$GOLDEN_REPORT_DIR`` and return its path."""
        out_dir = Path(os.environ.get("GOLDEN_REPORT_DIR") or DEFAULT_REPORT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        flagged = [e for e in self.events if is_version_related(e)]
        report = {
            "model_id": self.model_id,
            "use_case": self.use_case,
            "sources": self.sources,
            "environment": {
                "label": os.environ.get("GOLDEN_ENV_LABEL", "local"),
                "python": platform.python_version(),
                "executable": sys.executable,
                "libraries": installed_versions(),
                "keras_backend": _keras_backend(),
            },
            "load_error": self.load_error,
            "load_seconds": self.load_seconds,
            "seconds_total": round(time.time() - self._started, 1),
            "cases_total": len(self.cases),
            "cases_ok": sum(c["ok"] for c in self.cases),
            "cases": self.cases,
            "notes": self.notes,
            "version_warnings": _dedupe(flagged),
            "warnings": _dedupe(self.events),
        }
        path = out_dir / f"{self.model_id}.json"
        if _ran_fewer_cases(path, len(self.cases)):
            # Inputs missing on this machine (inbox/*/codigo is never committed): the report of a
            # complete run is kept, and this one goes next to it.
            path = out_dir / f"{self.model_id}.partial.json"
        text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
        # Paths relative to the repo: the reports are committed, the checkout location is not.
        path.write_text(text.replace(f"{REPO_ROOT}{os.sep}", ""), encoding="utf-8")
        return path


def _ran_fewer_cases(path: Path, cases_total: int) -> bool:
    """True when ``path`` holds a report that executed more cases than this run."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))["cases_total"] > cases_total
    except (OSError, ValueError, KeyError):
        return False


def _keras_backend() -> str | None:
    """Backend Keras actually runs on when the model imported it (else the env var, if any)."""
    keras = sys.modules.get("keras")
    if keras is not None:
        try:
            return keras.backend.backend()
        except Exception:  # pylint: disable=broad-exception-caught  # informative only
            pass
    return os.environ.get("KERAS_BACKEND")


def _dedupe(events: list[dict]) -> list[dict]:
    """Collapse identical events, keeping a count."""
    seen: dict[tuple, dict] = {}
    for event in events:
        key = (event["phase"], event["kind"], event["level"], event["source"], event["message"])
        if key in seen:
            seen[key]["count"] += 1
        else:
            seen[key] = {**event, "count": 1}
    return list(seen.values())


def golden_fixture(model_id: str, *, use_case: str, sources: list[str]):
    """Module-scoped fixture factory: ``golden = golden_fixture(...)`` in each test module.

    Yields a started :class:`GoldenRun`; its report is written when the module finishes, also
    when cases fail or the model does not load.
    """

    @pytest.fixture(scope="module")
    def _golden():
        run = GoldenRun(model_id, use_case=use_case, sources=sources)
        run.start()
        try:
            yield run
        finally:
            path = run.write()
            print(f"\n[golden] {model_id}: {sum(c['ok'] for c in run.cases)}/{len(run.cases)} "
                  f"OK, {len(run.events)} warnings -> {path}")

    return _golden
