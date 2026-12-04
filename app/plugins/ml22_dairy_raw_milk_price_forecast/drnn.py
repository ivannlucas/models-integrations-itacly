"""DRNN of ml22 (GRU + TemporalAttention) on Keras 3 with the torch backend.

The AI team trained and saved the models with TensorFlow (tf.keras, Keras 3 .keras format). In
the server Keras always runs on the torch backend (app/registry.py sets it before any plugin is
imported), so the custom TemporalAttention layer is rewritten with keras.ops: same weights
(attn_W, attn_b, attn_v), same maths. Loading the delivered .keras files with it reproduces the
1,248 walk-forward holdout predictions of the artifact within 2e-6 €/100L (manifest KI-02).

The class is not registered globally: the delivered config names it "TemporalAttention" with no
package, so it is passed as custom_objects when loading. keras is imported lazily (the module is
importable without it).

Training (build_drnn) is the original architecture; every initializer, dropout and GRU gets an
explicit seed derived from the fold seed, because the server never seeds Keras globally
(set_global_seed of the original would change the RNG of every other model in the process).
"""
from __future__ import annotations

import contextlib
import functools
import os
import sys

from app.plugins.ml22_dairy_raw_milk_price_forecast.constants import (
    TRAIN_ATTENTION_UNITS,
    TRAIN_DENSE_UNITS,
    TRAIN_DROPOUT,
    TRAIN_GRU_UNITS,
    TRAIN_RECURRENT_DROPOUT,
    TRAIN_SEQ_LEN,
)


def keras_module():
    """Import keras on the torch backend (the server's backend; a no-op if already imported)."""
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras  # pylint: disable=import-outside-toplevel  # lazy: heavy, torch backend first
    return keras


@functools.cache
def temporal_attention_class():
    """TemporalAttention (train_v15 / src/inference/predict.py) written with keras.ops."""
    keras = keras_module()
    ops = keras.ops

    # Keras' Layer: its ancestors and optional hooks (add_metric) are the framework's.
    class TemporalAttention(keras.layers.Layer):  # pylint: disable=too-many-ancestors,abstract-method
        """Additive attention over time: softmax(v·tanh(xW + b)) weighted sum of the steps.

        Returns (context, attention weights), like the original. ``seed`` (training only, not
        serialized) seeds the glorot initializers; loaded weights overwrite them anyway.
        """

        def __init__(self, units=32, seed=None, **kw):
            super().__init__(**kw)
            self.units = units
            self._seed = seed

        def _init(self, offset):
            return keras.initializers.GlorotUniform(
                seed=None if self._seed is None else self._seed + offset)

        def build(self, input_shape):
            self.w = self.add_weight(  # pylint: disable=attribute-defined-outside-init
                shape=(input_shape[-1], self.units), initializer=self._init(0), name="attn_W")
            self.b = self.add_weight(  # pylint: disable=attribute-defined-outside-init
                shape=(self.units,), initializer="zeros", name="attn_b")
            self.v = self.add_weight(  # pylint: disable=attribute-defined-outside-init
                shape=(self.units, 1), initializer=self._init(1), name="attn_v")

        def call(self, inputs):  # pylint: disable=arguments-differ
            score = ops.tanh(ops.matmul(inputs, self.w) + self.b)
            attn = ops.softmax(ops.matmul(score, self.v), axis=1)
            return ops.sum(inputs * attn, axis=1), ops.squeeze(attn, -1)

        def get_config(self):
            return {**super().get_config(), "units": self.units}

    return TemporalAttention


def load_keras_model(path):
    """Load a DRNN/encoder .keras file (delivered with TF or written by /train), uncompiled."""
    keras = keras_module()
    return keras.saving.load_model(
        str(path), custom_objects={"TemporalAttention": temporal_attention_class()}, compile=False,
    )


@contextlib.contextmanager
def _tensorflow_probe_disabled():
    """Keep Keras' serializer from importing TensorFlow while saving.

    serialization_lib checks ``tf.available and isinstance(obj, tf.TensorShape)``: with TF
    installed (requirements.txt keeps it for other models) that imports the whole of TensorFlow
    into the server process only for that check, +~460 MB RSS measured, in a 2Gi pod where /train
    runs next to the served model. A torch-backend model never holds TF objects, so while saving
    the lazy module reports TF as unavailable; if TF is already imported nothing changes.
    """
    from keras.src.utils import module_utils  # pylint: disable=import-outside-toplevel
    lazy = getattr(module_utils, "tensorflow", None)
    if "tensorflow" in sys.modules or not isinstance(lazy, module_utils.LazyModule):
        yield
        return
    previous = lazy._available  # pylint: disable=protected-access
    lazy._available = False  # pylint: disable=protected-access
    try:
        yield
    finally:
        lazy._available = previous  # pylint: disable=protected-access


def save_keras_model(model, path) -> None:
    """model.save(path) without pulling TensorFlow into the process (see above)."""
    with _tensorflow_probe_disabled():
        model.save(str(path))


def build_drnn(n_features: int, seed: int):  # pylint: disable=too-many-locals  # one per layer
    """(model, encoder) of train_v15 build_drnn, with explicit seeds.

    GRU(64, seq) → GRU(32, seq) → TemporalAttention(32) → concat(context, last step) → Dense(64,
    relu) → Dropout(.25) → Dense(32, relu) → Dropout(.125) → [delta (linear), vol (softplus)].
    The encoder outputs the second Dense block (32-d embedding).
    """
    keras = keras_module()
    layers = keras.layers
    init = keras.initializers
    seeds = iter(range(seed * 100, seed * 100 + 100))   # distinct, reproducible per fold

    def gru(units):
        return layers.GRU(
            units, return_sequences=True, dropout=TRAIN_DROPOUT,
            recurrent_dropout=TRAIN_RECURRENT_DROPOUT, seed=next(seeds),
            kernel_initializer=init.GlorotUniform(seed=next(seeds)),
            recurrent_initializer=init.Orthogonal(seed=next(seeds)),
        )

    def dense(units, **kw):
        return layers.Dense(units, kernel_initializer=init.GlorotUniform(seed=next(seeds)), **kw)

    inp = keras.Input(shape=(TRAIN_SEQ_LEN, n_features))
    x = gru(TRAIN_GRU_UNITS)(inp)
    x = gru(TRAIN_GRU_UNITS // 2)(x)
    ctx, _ = temporal_attention_class()(TRAIN_ATTENTION_UNITS, seed=next(seeds))(x)
    merged = layers.Concatenate()([ctx, x[:, -1, :]])
    h = dense(TRAIN_DENSE_UNITS[0], activation="relu")(merged)
    h = layers.Dropout(TRAIN_DROPOUT, seed=next(seeds))(h)
    h = dense(TRAIN_DENSE_UNITS[1], activation="relu")(h)
    h = layers.Dropout(TRAIN_DROPOUT / 2, seed=next(seeds))(h)
    delta_out = dense(1, name="delta")(h)
    vol_out = dense(1, activation="softplus", name="vol")(h)
    model = keras.Model(inp, [delta_out, vol_out])
    encoder = keras.Model(inp, h)
    return model, encoder
