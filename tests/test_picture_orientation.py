"""A picture is turned upright by its EXIF Orientation on every path that decodes one.

LiteRT-LM turns a picture before it resizes it (`stb_image_preprocessor.cc`, v0.21.0); the
reference, `tune`, the int4 calibration scripts and the embedding scripts decode with Pillow,
which leaves the pixels as stored, so each of them turns the picture with the one shared
`picture_orientation.UPRIGHT_SOURCE`. Each test here gives a path a small synthetic picture
stored turned, with the tag that turns it back, and reads the pixels the path made of it.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Any

import pytest

from litetune import int4_gptq, int4_tune, onnx_verify, picture_orientation, tune
from litetune.embedding_tune import (
    _EMBED_IMAGE_MULTITASK_SCRIPT,
    _EMBED_IMAGE_SCRIPT,
    IMAGE_INPUT_SOURCE,
    IMAGE_SCRIPT_NAME,
)
from litetune.embedding_verify import IMAGE_REFERENCE_SCRIPT
from litetune.evaluate import _HF_GENERATE_SCRIPT
from litetune.picture_orientation import UPRIGHT_SOURCE

Image = pytest.importorskip("PIL.Image")
ImageOps = pytest.importorskip("PIL.ImageOps")

RED, GREEN, BLUE, YELLOW = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)
# The upright picture, 3 wide and 2 high, row by row: no turn or mirror of it is itself.
UPRIGHT_ROWS = ((RED, GREEN, BLUE), (YELLOW, (0, 0, 0), (255, 255, 255)))
BLACK, WHITE = UPRIGHT_ROWS[1][1], UPRIGHT_ROWS[1][2]
# What a file holds for each Orientation: the rows a viewer must turn to show `UPRIGHT_ROWS`.
# 3 is the picture upside down; 6 is shown by turning the stored rows a quarter clockwise, so
# they are the upright ones turned a quarter anticlockwise; 8 the other way (EXIF 2.32, 4.6.4,
# tag 0x0112).
STORED_ROWS = {
    None: UPRIGHT_ROWS,
    1: UPRIGHT_ROWS,
    3: ((WHITE, BLACK, YELLOW), (BLUE, GREEN, RED)),
    6: ((BLUE, WHITE), (GREEN, BLACK), (RED, YELLOW)),
    8: ((YELLOW, RED), (BLACK, GREEN), (WHITE, BLUE)),
}
ORIENTATIONS = [None, 1, 3, 6, 8]
orientations = pytest.mark.parametrize("orientation", ORIENTATIONS, ids=lambda o: f"exif-{o}")


def stored(orientation: int | None) -> bytes:
    """A PNG of `STORED_ROWS[orientation]`, carrying that Orientation where one is given."""
    rows = STORED_ROWS[orientation]
    picture = Image.new("RGB", (len(rows[0]), len(rows)))
    for y, row in enumerate(rows):
        for x, colour in enumerate(row):
            picture.putpixel((x, y), colour)
    buffer = io.BytesIO()
    if orientation is None:
        picture.save(buffer, format="PNG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        picture.save(buffer, format="PNG", exif=exif.tobytes())
    return buffer.getvalue()


def rows_of(picture) -> tuple[tuple[tuple[int, ...], ...], ...]:
    width, height = picture.size
    return tuple(tuple(picture.getpixel((x, y)) for x in range(width)) for y in range(height))


def test_the_stored_pictures_are_turned_where_the_tag_says_so():
    """The fixture itself: without `upright`, Pillow gives the stored rows, tag or no tag."""
    for orientation in ORIENTATIONS:
        with Image.open(io.BytesIO(stored(orientation))) as picture:
            assert rows_of(picture.convert("RGB")) == STORED_ROWS[orientation]
            assert picture.getexif().get(0x0112) == orientation
    assert len({STORED_ROWS[o] for o in (1, 3, 6, 8)}) == 4


@orientations
def test_upright_turns_a_picture_by_its_tag(orientation):
    with Image.open(io.BytesIO(stored(orientation))) as picture:
        assert picture_orientation.exif_orientation(picture) == (orientation or 1)
        turned = picture_orientation.upright(picture)
        assert rows_of(turned.convert("RGB")) == UPRIGHT_ROWS
        # Turned once: the copy no longer carries a tag that would turn it again.
        assert picture_orientation.exif_orientation(turned) == 1
        assert rows_of(picture_orientation.upright(turned).convert("RGB")) == UPRIGHT_ROWS


@pytest.mark.parametrize("orientation", [2, 4, 5, 7])
def test_upright_is_pillows_own_transpose_for_the_mirrored_orientations(orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(stored(None))) as plain:
        plain.save(buffer, format="PNG", exif=exif.tobytes())
    with Image.open(io.BytesIO(buffer.getvalue())) as picture:
        ours = rows_of(picture_orientation.upright(picture).convert("RGB"))
        assert ours == rows_of(ImageOps.exif_transpose(picture).convert("RGB"))
        assert ours != UPRIGHT_ROWS


@pytest.mark.parametrize("value", [0, 9, "6", None])
def test_a_tag_outside_one_to_eight_turns_nothing(value):
    class Tagged:
        def getexif(self):
            return {0x0112: value}

    picture = Tagged()
    assert picture_orientation.exif_orientation(picture) == 1
    assert picture_orientation.upright(picture) is picture


def test_the_modules_functions_are_the_source_the_scripts_carry():
    scope: dict[str, Any] = {}
    exec(compile(UPRIGHT_SOURCE, "upright", "exec"), scope)  # noqa: S102
    assert scope["upright"].__code__.co_code == picture_orientation.upright.__code__.co_code
    assert scope["EXIF_ORIENTATION"] == picture_orientation.EXIF_ORIENTATION == 0x0112


def test_every_script_that_decodes_a_picture_carries_the_one_source():
    """The reference's and the embedding scripts' text is in their cache keys
    (`llm_reference_cache.key_fields`' `script_sha256`, `embedding_tune.cache_fields`), so a
    reference cached before pictures were turned is not this script's."""
    for script in (
        tune.PICTURE_EXAMPLES_SOURCE,
        tune._TRAIN_SCRIPT,
        int4_gptq.gptq_script(),
        int4_tune.tune_script(),
        _HF_GENERATE_SCRIPT,
        IMAGE_INPUT_SOURCE,
        _EMBED_IMAGE_SCRIPT,
        _EMBED_IMAGE_MULTITASK_SCRIPT,
        IMAGE_REFERENCE_SCRIPT,
        onnx_verify.UPRIGHT_SCRIPT,
    ):
        assert script.count(UPRIGHT_SOURCE) == 1


# ---------------------------------------------------------------------------
# tune, and the int4 calibration scripts that read pictures with its source
# ---------------------------------------------------------------------------


@pytest.fixture
def pictures_source() -> dict[str, Any]:
    scope: dict[str, Any] = {"RunRefused": ValueError, "Path": Path, "IGNORE_INDEX": -100}
    exec(compile(tune.PICTURE_EXAMPLES_SOURCE, "pictures", "exec"), scope)  # noqa: S102
    return scope


@orientations
def test_tune_and_the_int4_calibration_read_a_picture_upright(pictures_source, orientation):
    # `tune`, GPTQ and the int4 tuning read a row's picture with this one function
    # (`test_every_script_that_decodes_a_picture_carries_the_one_source`).
    picture = pictures_source["picture_image"](stored(orientation))
    assert picture.mode == "RGB" and rows_of(picture) == UPRIGHT_ROWS


@orientations
def test_tune_turns_a_picture_before_it_resizes_it(pictures_source, orientation):
    # 3 by 2 to 6 by 4: a picture resized as stored and turned afterwards would be 4 by 6 for
    # the quarter turns before it was squeezed, and its corners would still be these.
    picture = pictures_source["picture_image"](stored(orientation), [6, 4])
    assert picture.size == (6, 4)
    corners = (
        picture.getpixel((0, 0)),
        picture.getpixel((5, 0)),
        picture.getpixel((0, 3)),
        picture.getpixel((5, 3)),
    )
    assert corners == (RED, BLUE, YELLOW, WHITE)


# ---------------------------------------------------------------------------
# verify's reference
# ---------------------------------------------------------------------------


class _Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "<bos>rendered"


class _Processor:
    def __init__(self) -> None:
        self.images: list[Any] = []

    def __call__(self, **kwargs):
        self.images.extend(kwargs["images"])
        return {"input_ids": [[2, 3]]}


@pytest.fixture
def reference() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "hf_script"}
    exec(compile(_HF_GENERATE_SCRIPT, "hf", "exec"), namespace)  # noqa: S102
    return namespace


@orientations
def test_the_reference_reads_a_picture_upright(reference, tmp_path, orientation):
    data = stored(orientation)
    file = tmp_path / "a.png"
    file.write_bytes(data)
    entry = {"path": str(file), "sha256": hashlib.sha256(data).hexdigest()}
    processor = _Processor()
    reference["picture_inputs"](_Tokenizer(), processor, "q", entry, "template")
    assert [rows_of(p) for p in processor.images] == [UPRIGHT_ROWS]
    sized = _Processor()
    reference["picture_inputs"](_Tokenizer(), sized, "q", entry, "template", size=[6, 4])
    assert sized.images[0].size == (6, 4)
    assert sized.images[0].getpixel((0, 0)) == RED and sized.images[0].getpixel((5, 3)) == WHITE


@orientations
def test_the_reference_reads_a_videos_frame_as_it_reads_a_picture(reference, orientation):
    data = stored(orientation)
    frame = {"path": "frame", "sha256": hashlib.sha256(data).hexdigest()}
    reference["video_entry_turn"] = lambda prompt, video: (
        [{"type": "image"}, {"type": "text", "text": prompt}],
        [frame],
    )
    reference["video_frame_bytes"] = lambda given: data
    processor = _Processor()
    reference["video_inputs"](_Tokenizer(), processor, "q", {}, "template")
    # One turn's frames, given together.
    assert [[rows_of(p) for p in turn] for turn in processor.images] == [[UPRIGHT_ROWS]]


# ---------------------------------------------------------------------------
# The embedding scripts: tune's and the reference's, one source
# ---------------------------------------------------------------------------


@pytest.fixture
def embed_script() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "embed_image_train_script"}
    exec(compile(_EMBED_IMAGE_SCRIPT, IMAGE_SCRIPT_NAME, "exec"), namespace)  # noqa: S102
    return namespace


@orientations
def test_the_embedding_scripts_read_a_picture_upright(embed_script, orientation):
    data = stored(orientation)
    picture = embed_script["picture_of"](Image, ImageOps, data, False)
    assert picture.mode == "RGB" and rows_of(picture) == UPRIGHT_ROWS
    # Mirrored after it is turned: the upright picture's mirror image, not the stored one's.
    flipped = embed_script["picture_of"](Image, ImageOps, data, True)
    assert rows_of(flipped) == tuple(tuple(reversed(row)) for row in UPRIGHT_ROWS)


# ---------------------------------------------------------------------------
# The ONNX candidate: onnxruntime-genai does not turn a picture, so verify hands it a copy
# ---------------------------------------------------------------------------


def _run_upright_script(tmp_path: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    import json
    import subprocess

    script = tmp_path / onnx_verify.UPRIGHT_SCRIPT_NAME
    script.write_text(onnx_verify.UPRIGHT_SCRIPT, encoding="utf-8")
    folder, out, spec = tmp_path / "upright", tmp_path / "written.json", tmp_path / "spec.json"
    folder.mkdir()
    spec.write_text(
        json.dumps({"images": entries, "dir": str(folder), "out": str(out)}), encoding="utf-8"
    )
    done = subprocess.run(
        [sys.executable, str(script), str(spec)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    written: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return written


def test_the_onnx_candidates_copy_is_upright_and_only_turned_pictures_get_one(tmp_path):
    entries = []
    for orientation in ORIENTATIONS:
        data = stored(orientation)
        file = tmp_path / f"{orientation}.png"
        file.write_bytes(data)
        entries.append({"path": str(file), "sha256": hashlib.sha256(data).hexdigest()})
    written = _run_upright_script(tmp_path, entries)
    # No tag and Orientation 1: the candidate opens the split's own file.
    assert sorted(written) == ["2", "3", "4"]
    for entry in written.values():
        data = Path(entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        with Image.open(io.BytesIO(data)) as copy:
            assert copy.format == "PNG" and copy.getexif().get(0x0112) is None
            assert rows_of(copy.convert("RGB")) == UPRIGHT_ROWS


def test_the_onnx_copy_step_leaves_a_video_and_a_file_it_cannot_hold_to_the_split(tmp_path):
    data = stored(6)
    turned, changed, unread = tmp_path / "t.png", tmp_path / "c.png", tmp_path / "u.png"
    for file in (turned, changed):
        file.write_bytes(data)
    unread.write_bytes(b"not a picture")
    digest = hashlib.sha256(data).hexdigest()
    written = _run_upright_script(
        tmp_path,
        [
            {"path": str(turned), "sha256": digest, "kind": "video"},
            {"path": str(changed), "sha256": "0" * 64},
            {"path": str(unread), "sha256": hashlib.sha256(b"not a picture").hexdigest()},
            {"path": str(turned), "sha256": digest},
        ],
    )
    assert sorted(written) == ["3"]
