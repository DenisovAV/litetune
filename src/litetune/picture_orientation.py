"""A picture turned upright by its EXIF Orientation tag, as LiteRT-LM turns it.

LiteRT-LM v0.21.0 decodes a picture and then applies the EXIF Orientation tag (values 2 to 8) to
the pixels before it resizes them (`support/preprocessor/stb_image_preprocessor.cc`,
`ParseExifOrientation` and `ApplyExifOrientation`), for a conversation's pictures and for the
embedding engine's alike. Pillow's `Image.open` leaves the pixels as stored, so a script that
reads a picture for training, calibration or the float reference has to make the same turn, or
the checkpoint and the reference see a photo taken in portrait lying on its side while the
runtime sees it upright.

The tag is read from the file's bytes, where that source reads it and nowhere else: a JPEG's
first APP1 segment that opens with `Exif` and two zero bytes, or a PNG's first `eXIf` chunk; the
first IFD of the TIFF structure there; the entry 0x0112 only when its type is SHORT and its
count 1, and its value 1 to 8. Pillow's `getexif` is not asked: it also takes an Orientation
from XMP, from a PNG's `Raw profile type exif` text chunk and from a tag of another integer
type, none of which LiteRT-LM reads, so a picture carrying only one of those would be turned
here and not there.

`UPRIGHT_SOURCE` is that reading and turn as script source: the scripts that run in a stage
environment (`tune.PICTURE_EXAMPLES_SOURCE`, `evaluate._HF_GENERATE_SCRIPT`,
`embedding_tune.IMAGE_INPUT_SOURCE`) carry it, and the functions here are the same text
executed, so the tests and any caller in this process run what the scripts run. It imports
nothing: the picture is transposed with Pillow's own constants by number.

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
# `tiff_orientation`, `jpeg_orientation` and `png_orientation` follow `ParseTiffExifOrientation`,
# `ParseJpegExifOrientation` and `ParsePngExifOrientation` of that file, bound for bound.
UPRIGHT_SOURCE = r'''

EXIF_ORIENTATION = 0x0112
EXIF_TRANSPOSE = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}


def tiff_orientation(tiff):
    """The Orientation in a TIFF structure's first IFD: a SHORT of count 1 valued 1 to 8,
    else 1."""
    if len(tiff) < 8:
        return 1
    if tiff[:2] == b"II":
        order = "little"
    elif tiff[:2] == b"MM":
        order = "big"
    else:
        return 1
    if int.from_bytes(tiff[2:4], order) != 42:
        return 1
    ifd = int.from_bytes(tiff[4:8], order)
    if ifd < 8 or ifd > len(tiff) or len(tiff) - ifd < 2:
        return 1
    entries = min(int.from_bytes(tiff[ifd:ifd + 2], order), (len(tiff) - ifd - 2) // 12)
    for index in range(entries):
        entry = ifd + 2 + index * 12
        if int.from_bytes(tiff[entry:entry + 2], order) != EXIF_ORIENTATION:
            continue
        kind = int.from_bytes(tiff[entry + 2:entry + 4], order)
        count = int.from_bytes(tiff[entry + 4:entry + 8], order)
        value = int.from_bytes(tiff[entry + 8:entry + 10], order)
        return value if kind == 3 and count == 1 and 1 <= value <= 8 else 1
    return 1


def jpeg_orientation(data):
    """A JPEG's Orientation: its first APP1 segment before the scan that opens with `Exif`
    and two zero bytes."""
    size = len(data)
    pos = 2
    while pos < size:
        if data[pos] != 0xFF:
            return 1
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            return 1
        marker = data[pos]
        pos += 1
        if marker in (0xDA, 0xD9):
            return 1
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue
        if marker == 0x00 or size - pos < 2:
            return 1
        length = int.from_bytes(data[pos:pos + 2], "big")
        if length < 2 or length - 2 > size - (pos + 2):
            return 1
        payload = data[pos + 2:pos + length]
        pos += length
        # Another APP1 segment, as XMP's, is passed over.
        if marker == 0xE1 and len(payload) >= 14 and payload[:6] == b"Exif\x00\x00":
            return tiff_orientation(payload[6:])
    return 1


def png_orientation(data):
    """A PNG's Orientation: its first `eXIf` chunk, before or after the pixels."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return 1
    pos = 8
    for _ in range(65536):
        if len(data) - pos < 12:
            return 1
        length = int.from_bytes(data[pos:pos + 4], "big")
        if length > 0x7FFFFFFF:
            return 1
        kind = data[pos + 4:pos + 8]
        start = pos + 8
        left = len(data) - start
        if length > left or left - length < 4:
            return 1
        if kind == b"eXIf":
            return tiff_orientation(data[start:start + length])
        if kind == b"IEND":
            return 1
        pos = start + length + 4
    return 1


def exif_orientation(data):
    """The EXIF Orientation LiteRT-LM reads from a picture file's bytes, 1 where it reads
    none."""
    data = bytes(data)
    if data[:2] == b"\xff\xd8":
        return jpeg_orientation(data)
    return png_orientation(data)


def upright(image, data):
    """`image`, decoded from the file bytes `data`, turned as their EXIF Orientation says;
    `image` itself where that is 1. LiteRT-LM does this to a picture before resizing it, so
    every script that opens one calls this first."""
    method = EXIF_TRANSPOSE.get(exif_orientation(data))
    return image if method is None else image.transpose(method)
'''

_namespace: dict[str, Any] = {}
exec(compile(UPRIGHT_SOURCE, "picture_orientation", "exec"), _namespace)  # noqa: S102
EXIF_ORIENTATION: int = _namespace["EXIF_ORIENTATION"]
exif_orientation = _namespace["exif_orientation"]
upright = _namespace["upright"]
