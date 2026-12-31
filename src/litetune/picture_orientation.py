"""A picture turned upright by its EXIF Orientation tag, as LiteRT-LM turns it.

LiteRT-LM v0.21.0 decodes a picture and then applies the EXIF Orientation tag (values 2 to 8) to
the pixels before it resizes them (`support/preprocessor/stb_image_preprocessor.cc`,
`ParseExifOrientation` and `ApplyExifOrientation`: a JPEG's APP1 segment and a PNG's eXIf chunk),
for a conversation's pictures and for the embedding engine's alike. Pillow's `Image.open` leaves
the pixels as stored, so a script that reads a picture for training, calibration or the float
reference has to make the same turn, or the checkpoint and the reference see a photo taken in
portrait lying on its side while the runtime sees it upright.

`UPRIGHT_SOURCE` is that turn as script source: the scripts that run in a stage environment
(`tune.PICTURE_EXAMPLES_SOURCE`, `evaluate._HF_GENERATE_SCRIPT`,
`embedding_tune.IMAGE_INPUT_SOURCE`) carry it, and `upright` here is the same text executed, so
the tests and any caller in this process run what the scripts run. It imports nothing: the
picture is asked for its tag and transposed with Pillow's own constants by number.

onnxruntime-genai 0.20.0 does not apply the tag when it loads a picture
(`og.Images.open`; onnxruntime-extensions' decoders read no EXIF), so `onnx_verify` hands it
a picture with a tag other than 1 as an upright copy (`onnx_verify.UPRIGHT_SCRIPT`).
"""

from __future__ import annotations

from typing import Any

# The EXIF tag, and Pillow's `Image.Transpose` member for each value the tag takes:
# FLIP_LEFT_RIGHT 0, FLIP_TOP_BOTTOM 1, ROTATE_90 2, ROTATE_180 3, ROTATE_270 4, TRANSPOSE 5,
# TRANSVERSE 6 -- the table of Pillow's `ImageOps.exif_transpose`, and the turns of
# `ApplyExifOrientation` (6 is "Rotate 90 CW", Pillow's counter-clockwise ROTATE_270).
UPRIGHT_SOURCE = r'''

EXIF_ORIENTATION = 0x0112
EXIF_TRANSPOSE = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}


def exif_orientation(image):
    """The picture's EXIF Orientation, 1 where it carries none or one outside 1 to 8."""
    try:
        value = image.getexif().get(EXIF_ORIENTATION)
    # A picture whose EXIF block does not parse has no orientation to apply, which is what
    # LiteRT-LM makes of one (`kDefaultExifOrientation`).
    except Exception:
        return 1
    return value if isinstance(value, int) and 1 <= value <= 8 else 1


def upright(image):
    """`image` turned as its EXIF Orientation says, the tag taken off the result so that a
    second call turns nothing; `image` itself where the tag is absent or 1. LiteRT-LM does
    this to a picture before resizing it, so every script that opens one calls this first."""
    method = EXIF_TRANSPOSE.get(exif_orientation(image))
    if method is None:
        return image
    turned = image.transpose(method)
    exif = turned.getexif()
    if EXIF_ORIENTATION in exif:
        del exif[EXIF_ORIENTATION]
        if "exif" in turned.info:
            turned.info["exif"] = exif.tobytes()
    return turned
'''

_namespace: dict[str, Any] = {}
exec(compile(UPRIGHT_SOURCE, "picture_orientation", "exec"), _namespace)  # noqa: S102
EXIF_ORIENTATION: int = _namespace["EXIF_ORIENTATION"]
exif_orientation = _namespace["exif_orientation"]
upright = _namespace["upright"]
