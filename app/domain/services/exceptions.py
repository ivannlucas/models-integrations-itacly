"""Custom exceptions for model runtime service."""


class ModelNotLoadedError(RuntimeError):
    """Raised when prediction is attempted before the model is loaded."""


class TrainingNotSupportedError(NotImplementedError):
    """Raised when the /train endpoint is called (always 501)."""


class InsufficientDataError(ValueError):
    """Raised when the input time series is too short to compute features (wine price)."""


class InsufficientRowsError(ValueError):
    """Raised when not enough rows survive dropna() after lag feature construction.

    Used by the meat price forecast.
    """


class InvalidImageError(ValueError):
    """Raised when the uploaded file cannot be decoded as a valid image."""


class InvalidVideoError(ValueError):
    """Raised when the video file cannot be opened or is unreadable."""


class InsufficientFramesError(ValueError):
    """Raised when fewer than clip_length frames are provided for inline inference."""


class NoValidSimulationPointError(ValueError):
    """Raised when no simulation point satisfies the operational constraints (wine sulphite)."""


class PuConstraintViolationError(ValueError):
    """Raised when the requested setpoints violate the PU ≥ 13 food-safety constraint (ml35)."""


class InsufficientTelemetryHistoryError(ValueError):
    """Raised when fewer than seq_len valid rows of telemetry history are provided (ml46)."""


class InvalidTelemetryInputError(ValueError):
    """Raised when a telemetry CSV/row-set breaks the input contract (ml46): missing columns,
    unparseable timestamps. A ValueError, so /train answers 400; /predict maps it to 422."""


class InsufficientCycleHistoryError(ValueError):
    """Raised when a cycle (run_id) has fewer minutes of history than the lag features need.

    Used by ml40.
    """


class UnknownDiagnosisSystemError(ValueError):
    """Raised when the input columns match neither refrigeracion nor aireado contracts (ml40)."""


class DataContractError(ValueError):
    """Raised when a CSV is clearly outside the fitted preprocessor's data contract (ml30):
    a categorical column with no known value at all, or a numeric column on another scale."""


class ThermalSafetyViolationError(ValueError):
    """Raised when the GA cannot find a feasible solution meeting the T_out food-safety threshold.

    ml34: T_out >= 72.3 °C; ml36: T_out >= 72.5 °C.
    """


class InsufficientSequenceHistoryError(ValueError):
    """Raised when no sample_id supplies the 48 consecutive hourly observations a window needs.

    Used by ml9.

    The delivered pipeline runs with pad_short_sequences=false, so a series shorter than
    window_size produces no window at all and the model would silently return zero predictions.
    This turns that silence into an explicit 422 (see inbox/a09/manifest.yaml
    constraints.historial_minimo).
    """


class InsufficientWindowHistoryError(ValueError):
    """Raised when fewer than sequence_length (240) consecutive rows are available to build a
    temporal window (ml45)."""


class InsufficientSensorWindowError(ValueError):
    """Raised when required sensor columns/values are missing or invalid, nulls exceed the
    allowed ratio, or too few rows survive to build a 180-row temporal window
    (ml43-cereals-dnsl-anomaly-fault-detection)."""


class MissingRequiredFeatureError(ValueError):
    """Raised when a required model feature is missing from the input and cannot be derived
    automatically from 'date'/'origin_date' (ml15)."""


class InfeasibleOptimizationError(ValueError):
    """Raised when the LP crop-allocation problem is infeasible/unbounded (ml31).

    Combinations of constraints that are too strict (e.g. a very high min_benefit
    together with a narrow ±surface band) yield CBC status != OPTIMAL. The plugin
    translates this to a domain error (HTTP 422) instead of returning an empty plan.
    """


class UnsupportedMachineConfigurationError(ValueError):
    """Raised for an unsupported machine combination or missing/invalid calibration (ml41)."""


class InvalidAudioError(ValueError):
    """Raised when the uploaded audio cannot be decoded as a valid WAV file (ml41)."""


class UserModelUnavailableError(RuntimeError):
    """Raised when predict/stats is asked for a user-retrained model (mlflow_run_id) that
    cannot be loaded from MLflow: the run has no complete model or MLflow is unreachable.

    Never fall back silently to the base model — the caller asked for its own model (→ 422).
    """


class ModelPersistenceError(RuntimeError):
    """Raised when a retrained model cannot be persisted, so the training result would be lost
    and the request must fail instead of answering 200 (→ 502).

    Most models keep the retrained model only in its MLflow run: a failed upload raises this.
    Models with BASE_ARTIFACT_FOLDER (ml13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24) publish it as a
    new base version instead: only a failed publish raises this (the base does not change); a failed
    MLflow upload is just an upload_warning (see base_model_publisher.persist_retrained_bundle).
    """


class ArchiveLimitExceededError(ValueError):
    """Raised when a ZIP sent to /train or batch /predict would expand beyond the configured
    size, file-count or compression-ratio limits, or holds a path outside its destination (→ 413).
    See app/infrastructure/archive.py::safe_extract_zip.
    """


class BaseVersionNotFoundError(LookupError):
    """The requested base model version does not exist in the artifact store (→ 404)."""


class NoPreviousBaseVersionError(RuntimeError):
    """Rollback asked with no target and the current base is v0, which has no parent (→ 409)."""


class BaseReloadError(RuntimeError):
    """The newly activated base version could not be loaded; the pointer was restored (→ 500)."""


class TrainJobBusyError(Exception):
    """Raised when an async training is requested while another one of the same model runs.

    Maps to 409.
    """


class TrainJobRunNotFoundError(ValueError):
    """Raised when the MLflow run used as job_id does not exist.

    Client error (400): retrying won't help.
    """


class TrainJobStoreUnavailableError(Exception):
    """Raised when the async training state store (MLflow) cannot be reached or fails.

    Maps to 503 (retryable).
    """


class TrainJobResultUnreadableError(Exception):
    """Raised when a succeeded async job's result.json cannot be read back from MLflow.

    Maps to 500, not 503: MLflow answers, but the artifact is missing or not a JSON file.
    """


class PredictJobBusyError(Exception):
    """Raised when an async batch prediction is requested while the model already runs
    PREDICT_JOB_MAX_CONCURRENT of them in this process.

    Maps to 409 (the orchestrator resubmits later; the POST is idempotent by job_id).
    """


class AsyncPredictNotSupportedError(Exception):
    """Raised when ``wait=false`` is asked of a model without async prediction (→ 501)."""
