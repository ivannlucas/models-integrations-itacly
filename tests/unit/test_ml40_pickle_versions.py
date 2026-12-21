"""ml40 load_pickle: only the verified (saved, installed) scikit-learn pair of one file is quiet."""
import warnings

import joblib
import numpy as np
import pytest
import sklearn
import sklearn.base
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler

from app.plugins.ml40_meat_refrigeration_aeration_fault_diagnosis import model_loader

SAVED = "1.0.0"  # a version no environment of this repo installs


@pytest.fixture(name="old_pickle")
def _old_pickle(tmp_path, monkeypatch):
    """Write a fitted estimator that says it was saved with scikit-learn SAVED, under ``name``."""

    def write(name: str):
        path = tmp_path / name
        with monkeypatch.context() as patch:
            patch.setattr(sklearn.base, "__version__", SAVED)
            joblib.dump(StandardScaler().fit(np.arange(6.0).reshape(3, 2)), path)
        return path

    return write


def _version_warnings(path) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model_loader.load_pickle(path)
    return [str(w.message) for w in caught if issubclass(w.category, InconsistentVersionWarning)]


def test_the_verified_pair_of_that_file_loads_without_warning(old_pickle, monkeypatch):
    monkeypatch.setattr(model_loader, "EQUIVALENT_PICKLE_VERSIONS",
                        {"refrigeracion_model.pkl": (SAVED, sklearn.__version__)})
    assert not _version_warnings(old_pickle("refrigeracion_model.pkl"))


def test_another_file_with_the_same_versions_still_warns(old_pickle, monkeypatch):
    monkeypatch.setattr(model_loader, "EQUIVALENT_PICKLE_VERSIONS",
                        {"refrigeracion_model.pkl": (SAVED, sklearn.__version__)})
    assert _version_warnings(old_pickle("aireado_model.pkl"))


def test_another_saved_version_of_that_file_still_warns(old_pickle, monkeypatch):
    monkeypatch.setattr(model_loader, "EQUIVALENT_PICKLE_VERSIONS",
                        {"refrigeracion_model.pkl": ("0.9.0", sklearn.__version__)})
    assert _version_warnings(old_pickle("refrigeracion_model.pkl"))
