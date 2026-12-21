"""encode_thumbnail: the per-row JPEG of the platform's batch results grids (ml1, ml6)."""
import base64
import io

import numpy as np
import pytest

# Shared service used by the image models: tested in their envs (tests/plugin_env.py).
Image = pytest.importorskip("PIL.Image")

# pylint: disable-next=wrong-import-position  # needs PIL, checked just above
from app.domain.services.image_thumbnail import encode_thumbnail, encode_thumbnail_bgr  # noqa: E402


def _decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_large_image_is_downscaled_keeping_its_aspect_ratio():
    """The longest side becomes 256 px and the other keeps the proportion."""
    out = _decode(encode_thumbnail(Image.new("RGB", (1600, 1200), (10, 200, 30))))
    assert out.format == "JPEG"
    assert out.size == (256, 192)


def test_small_image_is_never_upscaled_and_any_mode_becomes_rgb():
    """A 64x48 grayscale (thermal-like) frame stays 64x48, as an RGB JPEG."""
    out = _decode(encode_thumbnail(Image.new("L", (64, 48), 128)))
    assert out.size == (64, 48)
    assert out.mode == "RGB"


def test_bgr_array_is_converted_to_rgb():
    """encode_thumbnail_bgr swaps OpenCV's BGR order: pure blue stays blue."""
    bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # blue in BGR
    red, green, blue = _decode(encode_thumbnail_bgr(bgr)).convert("RGB").getpixel((20, 20))
    assert blue > 200 and red < 60 and green < 60
