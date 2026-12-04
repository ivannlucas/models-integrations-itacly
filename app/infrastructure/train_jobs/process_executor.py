"""Run plugin training in a separate process (multiprocessing ``spawn``).

The child builds its own plugin (``plugin_class()`` + ``load_for_training()``, i.e. ``load()``
unless the plugin loads less for training) so training never shares the GIL, memory or in-memory
model with the process serving predictions, and is discarded when it ends.
It runs at a lower CPU priority (``TRAIN_JOB_NICE``) so a saturated CPU starves training, not the
liveness probes, and a watchdog thread in the parent stops it after ``TRAIN_JOB_MAX_DURATION_S``.
"""
from __future__ import annotations

import functools
import json
import logging
import multiprocessing as mp
import os
import threading
import time
from dataclasses import replace
from typing import Any

from app.domain.ports.train_executor_port import TrainExecutorPort
from app.domain.ports.train_job_store_port import TrainJobStorePort
from app.domain.services.train_job import (
    LOST_ERROR_TYPE,
    TIMEOUT_ERROR_TYPE,
    TrainJobStatus,
    max_duration_error,
    train_error_http_status,
)
from app.infrastructure.process_exit import describe_child_exit

logger = logging.getLogger(__name__)

HEARTBEAT_S = float(os.getenv("TRAIN_JOB_HEARTBEAT_S", "60"))
MAX_DURATION_S = float(os.getenv("TRAIN_JOB_MAX_DURATION_S", "43200"))
NICE = int(os.getenv("TRAIN_JOB_NICE", "10"))
_KILL_GRACE_S = 10.0  # between SIGTERM and SIGKILL


@functools.cache  # once per process, not once per model
def _warn_if_multiple_workers() -> None:
    """The 409 lock and the idempotency check live in this process: they only hold with 1 worker."""
    workers = os.getenv("WEB_CONCURRENCY", "").strip()  # uvicorn/gunicorn --workers default
    if workers.isdigit() and int(workers) > 1:
        logger.warning(
            "WEB_CONCURRENCY=%s: async training only guarantees one training per model (409) and "
            "idempotent job_ids within a single process; "
            "run the service with 1 worker and 1 replica",
            workers,
        )


def _json_default(value: Any) -> Any:
    # numpy scalars/arrays (tolist/item) and datetimes inside free-form metric dicts.
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _to_jsonable(response: Any) -> dict:
    if hasattr(response, "model_dump"):
        data = response.model_dump()
    elif isinstance(response, dict):
        data = response
    else:
        raise TypeError(
            f"train() returned {type(response).__name__}; expected a pydantic model or a dict"
        )
    return json.loads(json.dumps(data, default=_json_default))


def _import_keras_like_the_server() -> None:
    """Import Keras before the plugin can import TensorFlow, as the serving process does.

    With ``KERAS_BACKEND=torch`` (set by registry.py and inherited by this spawned child),
    importing Keras loads torch._dynamo and Triton. Loading Triton's native library after
    TensorFlow's segfaults the process (SIGSEGV), and ml3 imports ``tensorflow.keras`` first when
    it loads its models. The serving process never hits this because the registry imports Keras
    before any TensorFlow, but this child does not import the registry. Importing Keras first
    keeps the same import order here.
    """
    if os.environ.get("KERAS_BACKEND") == "torch":
        import keras  # noqa: F401  # pylint: disable=import-outside-toplevel,unused-import


def _heartbeat_loop(
    store: TrainJobStorePort, job_id: str, stop: threading.Event, every_s: float
) -> None:
    while not stop.wait(every_s):
        try:
            store.heartbeat(job_id, time.time())
        except Exception:  # pylint: disable=broad-exception-caught  # best-effort heartbeat
            logger.warning("Heartbeat failed for training job %s", job_id, exc_info=True)


def run_train_job(
    *,
    job_id: str,
    plugin_class: type,
    train_kwargs: dict,
    store: TrainJobStorePort,
    heartbeat_s: float = HEARTBEAT_S,
) -> None:
    """Child-process entry point (also callable in-process).

    Training errors go to ``store``; store errors raise.

    A job already terminal (e.g. marked lost by GET while this child was queued or stuck) is never
    overwritten: job status is monotonic, so consumers can trust the first terminal state they see.
    """
    logging.basicConfig(level=logging.INFO)
    record = store.get(job_id)
    if record is None:
        logger.error("Training job %s not found in the store; aborting", job_id)
        return
    if record.status.is_terminal:
        logger.warning("Training job %s is already %s; not training", job_id, record.status.value)
        return
    record = replace(record, status=TrainJobStatus.RUNNING, updated_at=time.time())
    store.save(record)

    stop = threading.Event()
    beater = threading.Thread(
        target=_heartbeat_loop, args=(store, job_id, stop, heartbeat_s), daemon=True
    )
    beater.start()
    try:
        _import_keras_like_the_server()
        plugin = plugin_class()
        # Only what train() needs: this child shares the pod's memory limit with the serving
        # process, which already holds the full model (ModelPluginPort.load_for_training).
        load_for_training = getattr(plugin, "load_for_training", None)
        if load_for_training is not None:
            load_for_training(**train_kwargs)
        else:
            plugin.load()
        result = _to_jsonable(plugin.train(**train_kwargs))
        final = replace(
            record, status=TrainJobStatus.SUCCEEDED, result=result, updated_at=time.time()
        )
        logger.info("Training job %s succeeded", job_id)
    except Exception as exc:  # pylint: disable=broad-exception-caught  # reported as a failed job
        logger.exception("Training job %s failed", job_id)
        final = replace(
            record, status=TrainJobStatus.FAILED, updated_at=time.time(),
            error=str(exc) or type(exc).__name__, error_type=type(exc).__name__,
            http_status=train_error_http_status(exc),
        )
    finally:
        # Join before the final save so a late heartbeat can never overwrite the terminal state.
        stop.set()
        beater.join()
    current = store.get(job_id)
    if current is not None and current.status.is_terminal:
        logger.warning(
            "Training job %s finished as %s but was already reported %s (%s); "
            "keeping the reported state",
            job_id, final.status.value, current.status.value, current.error_type,
        )
        return
    store.save(final)


def _lower_priority(nice: int) -> None:
    try:
        os.nice(nice)
    except OSError:
        logger.warning(
            "Could not lower the training process priority (nice %s)", nice, exc_info=True
        )


def _child_main(*, nice: int, **job: Any) -> None:
    """Process target: only the child is reniced (run_train_job is also called in-process)."""
    _lower_priority(nice)
    run_train_job(**job)


def _stop(proc: Any) -> None:
    proc.terminate()
    proc.join(_KILL_GRACE_S)
    if proc.is_alive():
        proc.kill()
        proc.join()


def report_dead_child(proc: Any, job_id: str, store: Any, *, error_type: str, label: str) -> None:
    """Mark the job failed if its finished child left it non-terminal (it died outside Python).

    Without this the job only turns lost once its heartbeat goes stale (minutes later) and with no
    cause; the exit code tells SIGKILL (the container's OOM killer) from a crash. ``error_type``
    stays the lost one, so consumers keep their mapping; ``error`` says what happened. Shared by
    training and prediction jobs: both status enums have FAILED.
    """
    try:
        current = store.get(job_id)
        if current is None or current.status.is_terminal:
            return
        reason = describe_child_exit(proc.exitcode)
        logger.error(
            "Job %s: child pid=%s ended (exitcode=%s) without saving its result: %s",
            job_id, proc.pid, proc.exitcode, reason,
        )
        store.save(replace(
            current, status=type(current.status).FAILED, updated_at=time.time(),
            error_type=error_type, http_status=500,
            error=f"El proceso de {label} terminó inesperadamente: {reason}.",
        ))
    except Exception:  # pylint: disable=broad-exception-caught  # watchdog must never crash
        logger.exception("Could not report the dead child of job %s", job_id)


def _watch(proc: Any, job_id: str, store: TrainJobStorePort, max_duration_s: float) -> None:
    """Stop the child once it exceeds ``max_duration_s`` and report the job failed.

    The failure is reported with error type TrainJobTimeout.

    A hung train() keeps heart-beating, so the stale check alone would leave it running forever.
    A child that dies before reporting (OOM kill, native crash) is reported at once, with why.
    """
    proc.join(max_duration_s)
    if not proc.is_alive():
        report_dead_child(
            proc, job_id, store, error_type=LOST_ERROR_TYPE, label="entrenamiento",
        )
        return
    logger.error(
        "Training job %s exceeded %.0f s; stopping pid=%s", job_id, max_duration_s, proc.pid
    )
    _stop(proc)  # frees the 409 slot even if the store is down
    try:
        current = store.get(job_id)
        if current is None or current.status.is_terminal:
            return
        store.save(replace(
            current, status=TrainJobStatus.FAILED, updated_at=time.time(),
            error_type=TIMEOUT_ERROR_TYPE, error=max_duration_error(max_duration_s),
            http_status=500,
        ))
    except Exception:  # pylint: disable=broad-exception-caught  # watchdog must never crash
        logger.exception("Could not mark training job %s as timed out", job_id)


class ProcessTrainExecutor(TrainExecutorPort):
    """One child process per job; ``is_busy`` while any submitted child is alive."""

    def __init__(
        self,
        heartbeat_s: float = HEARTBEAT_S,
        max_duration_s: float = MAX_DURATION_S,
        nice: int = NICE,
    ) -> None:
        self._ctx = mp.get_context("spawn")  # fork + torch/OpenMP threads can deadlock
        self._heartbeat_s = heartbeat_s
        self._max_duration_s = max_duration_s
        self._nice = nice
        self._procs: dict[str, Any] = {}
        self._lock = threading.Lock()
        _warn_if_multiple_workers()

    def is_busy(self) -> bool:
        with self._lock:
            # is_alive() also reaps finished children.
            self._procs = {job_id: p for job_id, p in self._procs.items() if p.is_alive()}
            return bool(self._procs)

    def submit(
        self, *, job_id: str, plugin_class: type, train_kwargs: dict, store: TrainJobStorePort
    ) -> None:
        proc = self._ctx.Process(
            target=_child_main,
            kwargs={
                "job_id": job_id, "plugin_class": plugin_class, "train_kwargs": train_kwargs,
                "store": store, "heartbeat_s": self._heartbeat_s, "nice": self._nice,
            },
            name=f"train-{job_id}",
            daemon=False,  # daemonic processes cannot have children (e.g. torch DataLoader workers)
        )
        proc.start()
        with self._lock:
            self._procs[job_id] = proc
        threading.Thread(
            target=_watch, args=(proc, job_id, store, self._max_duration_s),
            name=f"train-watch-{job_id}", daemon=True,
        ).start()
        logger.info("Training job %s started in child process pid=%s", job_id, proc.pid)
