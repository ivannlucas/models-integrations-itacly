"""Per-row image thumbnails for the batch results grids of the platform.

The platform shows a batch of image predictions as a grid of cards, one per image (ml7, ml8,
ml10, ml1, ml6). The model pod deletes the extracted ZIP as soon as predict_batch returns, so
the only way the browser can show each photo is the base64 JPEG every batch row carries in
``annotated_image`` (the field name the platform already reads for those grids).

ml7/ml8/ml10 send up to 640 px because their thumbnails also back the inline/XAI views. Plain
classifiers whose batches run to hundreds of photos (ml6 rgb test set: 877) use the smaller
default below: ~10-20 KB of base64 per photo instead of ~50 KB, still sharp at the card width
(~240 px).
"""
from __future__ import annotations

import base64
import io

from PIL import Image

BATCH_THUMBNAIL_MAX_SIDE = 256
BATCH_THUMBNAIL_JPEG_QUALITY = 72


def encode_thumbnail(
    image: Image.Image,
    max_side: int = BATCH_THUMBNAIL_MAX_SIDE,
    quality: int = BATCH_THUMBNAIL_JPEG_QUALITY,
) -> str:
    """Return ``image`` as a base64 JPEG whose longest side is at most ``max_side`` pixels.

    Never upscales; any mode (L, RGBA, P, I;16 thermal frames...) is converted to RGB first.
    """
    img = image.convert("RGB")
    width, height = img.size
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        img = img.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,  # pylint: disable=no-member
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_thumbnail_bgr(img_bgr) -> str:
    """encode_thumbnail for an OpenCV BGR array (what cv2.imread/imdecode return)."""
    return encode_thumbnail(Image.fromarray(img_bgr[..., ::-1].copy()))
