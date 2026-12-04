"""Verbatim copies of the a29 delivery (inbox/a29/codigo, tag v3.1) used by the plugin.

* ``preprocess.py``  ← src/data_processing/preprocess.py (only the import of the column lists
  changes). The served joblib pickles ``add_model_features`` as
  ``src.data_processing.preprocess.add_model_features``; model_loader aliases that module path to
  this copy so the delivered artifact unpickles unchanged.
* ``postprocess.py`` ← src/predict/postprocess.py (unchanged).
* ``trainer_core.py`` ← the pieces of src/training/trainer.py that the refit needs (split,
  pipeline, metric formulas), unchanged except for the imports.
"""
