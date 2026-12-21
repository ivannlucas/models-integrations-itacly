"""Golden cases of ml22-dairy-raw-milk-price-forecast (inbox/a22/manifest.yaml, 22 cases).

Protocol of outputs/a22/verification_report.md ("Correctitud"):

1. tabla18_4w/12w/26w (memoria Tabla 18): inline ``as_of 2026-10-05`` per horizon, payloads
   outputs/a22/datos_prueba/predict_inline_tabla18_<h>.json; every field of the manifest
   ``expected`` is compared with the row of ``predictions``: numbers within 0.005 €/100L (the
   memoria rounds to 2 decimals; ``delta_aprox`` against ``delta``), the rest exact.
2. wf_* (18 walk-forward holdouts): as the team's ``infer_v15_milk_price.py --self-check``, the
   plugin's inference code (model_loader + inference.predict_delta_at_indices) loads fold ``i``
   of the walk-forward artifact (``milk_v15_wf_per_fold_*`` of inbox/a22/codigo, not the served
   one and never committed: the cases skip without it), clips with the fold's bounds and
   predicts the holdout week; ``current`` + delta within 1e-3 €/100L, the self-check's tolerance.
3. dataset_reconstruccion: the plugin's dataset builder, with the sources packaged in the served
   artifact and cut-off 2026-10-03, rebuilds its reduced_dataset.csv (|Δ| < 1e-6, check [1] of
   the self-check).
Neither 2 nor 3 goes through ``/predict``: they call the plugin's code in the test process.
"""
import functools
import json
import re

import pandas as pd
import pytest
import yaml

from tests.golden.harness import close, golden_fixture, repo_path, require_paths

MANIFEST = "inbox/a22/manifest.yaml"
DATA = "outputs/a22/datos_prueba"
CASES = yaml.safe_load(repo_path(MANIFEST).read_text(encoding="utf-8"))["golden_cases"]
ATOL = 0.005
FIELD = {"delta_aprox": "delta"}  # manifest name -> response column
WF_ARTIFACT = "inbox/a22/codigo/models/artifacts/milk_v15_wf_per_fold_20261005_180837"
SERVED_ARTIFACT = "artifacts/ml22_dairy_raw_milk_price_forecast"
WF_ATOL = 1e-3       # --self-check of infer_v15_milk_price.py
DATASET_ATOL = 1e-6  # --self-check, check [1]

golden = golden_fixture("ml22-dairy-raw-milk-price-forecast", use_case="a22",
                        sources=[MANIFEST, f"{DATA}/expected_golden.csv",
                                 "outputs/a22/verification_report.md"])


@functools.cache
def _wf_fold(horizon: str, fold_index: int) -> dict:
    """Fold ``fold_index`` of the walk-forward artifact, loaded by the plugin's model_loader."""
    # pylint: disable=import-outside-toplevel,protected-access  # the plugin's own fold loader
    from app.plugins.ml22_dairy_raw_milk_price_forecast import constants, model_loader

    base = repo_path(WF_ARTIFACT)
    served_fold = f"/{constants.FOLD_NAME}/"

    def optional(name: str):
        path = base / name.replace(served_fold, f"/fold_{fold_index}/")
        return path if path.exists() else None

    def resolve(name: str):
        path = optional(name)
        if path is None:
            raise FileNotFoundError(name)
        return path

    return model_loader._load_fold(horizon, resolve, optional)


@functools.cache
def _wf_reduced() -> tuple[pd.DataFrame, list[str], int]:
    import joblib  # pylint: disable=import-outside-toplevel

    from app.plugins.ml22_dairy_raw_milk_price_forecast import constants  # pylint: disable=import-outside-toplevel

    base = repo_path(WF_ARTIFACT)
    reducer = joblib.load(base / constants.REDUCER_FILENAME)
    saved = pd.read_csv(base / constants.REDUCED_DATASET_FILENAME, parse_dates=["fecha"])
    return saved, list(reducer["feat_cols_base"]), int(reducer.get("seq_len", 12))


def _walk_forward(golden, case) -> None:
    # pylint: disable=import-outside-toplevel
    from app.plugins.ml22_dairy_raw_milk_price_forecast import constants, features, inference

    require_paths(WF_ARTIFACT, run=golden)
    spec = case["input"]
    fold_index = int(re.match(r"wf_\d+w_f(\d+)", case["id"]).group(1))
    with golden.phase("predict"):
        saved, feat_cols, seq_len = _wf_reduced()
        fold = _wf_fold(spec["horizon"], fold_index)
        (i,) = saved.index[saved["fecha"] == pd.Timestamp(spec["date"])]
        assert i in fold["meta"]["holdout_idx"], (case["id"], "date not in the fold's holdout")
        current = float(saved[constants.TARGET_COL].iloc[i])
        delta = inference.predict_delta_at_indices(
            fold, features.clip_bounds(saved, fold["bounds"]), feat_cols, [i], seq_len)[0]
    expected = {k: case["expected"][k] for k in ("current", "y_pred_ensemble")}
    obtained = {"current": current, "y_pred_ensemble": current + float(delta)}
    checks = {k: close(expected[k], obtained[k], atol=WF_ATOL) for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance={"numbers": WF_ATOL, "fold": f"{spec['horizon']}/fold_{fold_index}"},
                  diff={k: c[1] for k, c in checks.items() if c[1] is not None})
    assert ok, (obtained, expected)


def _dataset_reconstruction(golden, case) -> None:
    # pylint: disable=import-outside-toplevel
    import joblib
    import numpy as np

    from app.plugins.ml22_dairy_raw_milk_price_forecast import constants, features, sources

    base = repo_path(SERVED_ARTIFACT)
    with golden.phase("predict"):
        reducer = joblib.load(base / constants.REDUCER_FILENAME)
        files = {n: base / constants.data_file(n) for n in constants.SOURCE_FILENAMES}
        status = base / constants.data_file(constants.MILK_STATUS_FILENAME)
        if status.exists():
            files[constants.MILK_STATUS_FILENAME] = status
        srcs = sources.read_sources(files)
        as_of = pd.Timestamp(case["input"]["as_of"])
        rebuilt = features.build_reduced(sources.build_base_dataframe(srcs, as_of=as_of), reducer)
    saved = pd.read_csv(base / constants.REDUCED_DATASET_FILENAME, parse_dates=["fecha"])
    cols = list(reducer["feat_cols_base"]) + [constants.TARGET_COL]
    same_columns = list(rebuilt.columns) == list(saved.columns)
    diff = (float(np.abs(saved[cols].to_numpy() - rebuilt[cols].to_numpy()).max())
            if same_columns and rebuilt.shape == saved.shape else float("inf"))
    expected = case["expected"]
    obtained = {"shape": list(rebuilt.shape),
                "fecha_min": str(rebuilt["fecha"].min().date()),
                "fecha_max": str(rebuilt["fecha"].max().date()),
                "max_abs_diff_vs_reduced_dataset_csv": diff}
    ok = (obtained["shape"] == list(expected["shape"]) and same_columns
          and obtained["fecha_min"] == expected["fecha_min"]
          and obtained["fecha_max"] == expected["fecha_max"]
          and diff < expected["max_abs_diff_vs_reduced_dataset_csv"])
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance={"max_abs_diff": DATASET_ATOL, "rest": "exact"},
                  diff={"max_abs_diff": diff})
    assert ok, (obtained, expected)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(golden, case):
    if case["id"].startswith("wf_"):
        _walk_forward(golden, case)
        return
    if case["id"] == "dataset_reconstruccion":
        _dataset_reconstruction(golden, case)
        return
    payload = json.loads(repo_path(f"{DATA}/predict_inline_{case['id']}.json").read_text())
    assert payload["as_of"] == case["input"]["as_of"]
    assert payload["horizons"] == case["input"]["horizons"]
    status, body = golden.predict(payload)
    assert status == 200, body
    (row,) = body["predictions"]
    expected = case["expected"]
    obtained = {k: row[FIELD.get(k, k)] for k in expected}
    checks = {k: close(expected[k], obtained[k], atol=ATOL) for k in expected}
    ok = all(c[0] for c in checks.values())
    golden.record(case["id"], expected=expected, obtained=obtained, ok=ok,
                  tolerance={"numbers": ATOL, "rest": "exact"},
                  diff={k: c[1] for k, c in checks.items() if c[1] is not None})
    assert ok, (obtained, expected)
