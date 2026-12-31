"""A picture is turned upright by its EXIF Orientation on every path that decodes one.

LiteRT-LM turns a picture before it resizes it (`stb_image_preprocessor.cc`, v0.21.0); the
reference, `tune`, the int4 calibration scripts and the embedding scripts decode with Pillow,
which leaves the pixels as stored, so each of them turns the picture with the one shared
`picture_orientation.UPRIGHT_SOURCE`. Each test here gives a path a small synthetic picture
stored turned, with the tag that turns it back, and reads the pixels the path made of it.
The tag is read where LiteRT-LM reads it and nowhere else, so a picture that names an
Orientation only where Pillow would also look is left as stored.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litetune import int4_gptq, int4_tune, onnx_verify, picture_orientation, tune
from litetune.embedding_tune import (
    _EMBED_IMAGE_MULTITASK_SCRIPT,
    _EMBED_IMAGE_SCRIPT,
    IMAGE_INPUT_SOURCE,
)
from litetune.embedding_verify import IMAGE_REFERENCE_SCRIPT
from litetune.evaluate import _HF_GENERATE_SCRIPT
from litetune.picture_orientation import UPRIGHT_SOURCE, exif_orientation

Image = pytest.importorskip("PIL.Image")
ImageOps = pytest.importorskip("PIL.ImageOps")
PngImagePlugin = pytest.importorskip("PIL.PngImagePlugin")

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

SHORT, LONG = 3, 4
XMP = (
    b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
    b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description '
    b'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/></rdf:RDF></x:xmpmeta>'
    b'<?xpacket end="w"?>'
)
XMP_APP1 = b"http://ns.adobe.com/xap/1.0/\x00" + XMP


def tiff(value: int, *, order: str = "little", kind: int = SHORT, count: int = 1) -> bytes:
    """A TIFF structure whose first IFD holds one entry, 0x0112, written as given."""
    mark = b"II" if order == "little" else b"MM"

    def number(n: int, size: int) -> bytes:
        return n.to_bytes(size, order)  # type: ignore[arg-type]

    held = number(value, 2) + b"\x00\x00" if kind == SHORT else number(value, 4)
    entry = number(0x0112, 2) + number(kind, 2) + number(count, 4) + held
    return mark + number(42, 2) + number(8, 4) + number(1, 2) + entry + number(0, 4)


def picture(rows) -> Any:
    made = Image.new("RGB", (len(rows[0]), len(rows)))
    for y, row in enumerate(rows):
        for x, colour in enumerate(row):
            made.putpixel((x, y), colour)
    return made


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload).to_bytes(4, "big")
    return len(payload).to_bytes(4, "big") + kind + payload + crc


def png(rows, *, exif: bytes | None = None, after_pixels: bool = False, info=None) -> bytes:
    """A PNG of `rows`; `exif` a TIFF structure in an eXIf chunk, before the pixels or after."""
    buffer = io.BytesIO()
    picture(rows).save(buffer, format="PNG", pnginfo=info)
    data = buffer.getvalue()
    if exif is None:
        return data
    at = data.index(b"IEND") - 4 if after_pixels else data.index(b"IDAT") - 4
    return data[:at] + png_chunk(b"eXIf", exif) + data[at:]


def jpeg(rows, *app1: bytes) -> bytes:
    """A JPEG of `rows` with each of `app1` an APP1 segment, in order, after the first marker."""
    buffer = io.BytesIO()
    picture(rows).save(buffer, format="JPEG", quality=100, subsampling=0)
    data = buffer.getvalue()
    segments = b"".join(b"\xff\xe1" + (len(p) + 2).to_bytes(2, "big") + p for p in app1)
    return data[:2] + segments + data[2:]


def stored(orientation: int | None) -> bytes:
    """A PNG of `STORED_ROWS[orientation]`, carrying that Orientation where one is given."""
    rows = STORED_ROWS[orientation]
    return png(rows) if orientation is None else png(rows, exif=tiff(orientation))


def rows_of(made) -> tuple[tuple[tuple[int, ...], ...], ...]:
    width, height = made.size
    return tuple(tuple(made.getpixel((x, y)) for x in range(width)) for y in range(height))


def decoded(data: bytes) -> Any:
    with Image.open(io.BytesIO(data)) as opened:
        return opened.convert("RGB")


def test_the_stored_pictures_are_turned_where_the_tag_says_so():
    """The fixture itself: without `upright`, Pillow gives the stored rows, tag or no tag."""
    for orientation in ORIENTATIONS:
        data = stored(orientation)
        assert rows_of(decoded(data)) == STORED_ROWS[orientation]
        with Image.open(io.BytesIO(data)) as opened:
            assert opened.getexif().get(0x0112) == orientation
    assert len({STORED_ROWS[o] for o in (1, 3, 6, 8)}) == 4


# ---------------------------------------------------------------------------
# The tag, read where LiteRT-LM reads it
# ---------------------------------------------------------------------------


@orientations
def test_upright_turns_a_picture_by_its_tag(orientation):
    data = stored(orientation)
    assert exif_orientation(data) == (orientation or 1)
    assert exif_orientation(bytearray(data)) == (orientation or 1)
    assert rows_of(picture_orientation.upright(decoded(data), data)) == UPRIGHT_ROWS


@pytest.mark.parametrize("orientation", [2, 4, 5, 7])
def test_upright_is_pillows_own_transpose_for_the_mirrored_orientations(orientation):
    data = png(UPRIGHT_ROWS, exif=tiff(orientation))
    ours = rows_of(picture_orientation.upright(decoded(data), data))
    with Image.open(io.BytesIO(data)) as opened:
        assert ours == rows_of(ImageOps.exif_transpose(opened).convert("RGB"))
    assert ours != UPRIGHT_ROWS


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(png(STORED_ROWS[6], exif=tiff(6)), id="png-exif-before-the-pixels"),
        pytest.param(png(STORED_ROWS[6], exif=tiff(6), after_pixels=True), id="png-exif-after"),
        pytest.param(png(STORED_ROWS[6], exif=tiff(6, order="big")), id="png-big-endian"),
        pytest.param(jpeg(STORED_ROWS[6], b"Exif\x00\x00" + tiff(6)), id="jpeg-exif"),
        pytest.param(
            jpeg(STORED_ROWS[6], b"Exif\x00\x00" + tiff(6, order="big")), id="jpeg-big-endian"
        ),
        # An XMP segment before the EXIF one is passed over.
        pytest.param(
            jpeg(STORED_ROWS[6], XMP_APP1, b"Exif\x00\x00" + tiff(6)), id="jpeg-exif-after-xmp"
        ),
    ],
)
def test_the_tag_is_read_from_a_jpegs_exif_segment_and_a_pngs_exif_chunk(data):
    assert exif_orientation(data) == 6
    turned = picture_orientation.upright(decoded(data), data)
    assert turned.size == (3, 2)
    if data[:2] != b"\xff\xd8":
        assert rows_of(turned) == UPRIGHT_ROWS


def _text_profile() -> Any:
    info = PngImagePlugin.PngInfo()
    profile = b"Exif\x00\x00" + tiff(6)
    info.add_text("Raw profile type exif", f"\nexif\n{len(profile):8d}\n{profile.hex()}\n")
    return info


def _xmp_text() -> Any:
    info = PngImagePlugin.PngInfo()
    info.add_itxt("XML:com.adobe.xmp", XMP.decode("ascii"))
    return info


# Each names Orientation 6 where LiteRT-LM v0.21.0 does not read it: `ParseJpegExifOrientation`
# passes over an APP1 segment that does not open with `Exif\0\0`, `ParsePngExifOrientation`
# reads the eXIf chunk alone, and `ParseTiffExifOrientation` gives 1 for a tag that is not a
# SHORT of count 1 or whose value is outside 1 to 8.
NOT_READ = [
    pytest.param(jpeg(STORED_ROWS[6], XMP_APP1), id="jpeg-xmp-only"),
    pytest.param(jpeg(STORED_ROWS[6], b"Exif\x00\x00" + tiff(6, kind=LONG)), id="jpeg-long-tag"),
    pytest.param(png(STORED_ROWS[6], info=_text_profile()), id="png-text-profile"),
    pytest.param(png(STORED_ROWS[6], info=_xmp_text()), id="png-xmp-only"),
    pytest.param(png(STORED_ROWS[6], exif=tiff(6, kind=LONG)), id="png-long-tag"),
    pytest.param(png(STORED_ROWS[6], exif=tiff(6, count=2)), id="png-count-two"),
    pytest.param(png(STORED_ROWS[6], exif=tiff(9)), id="png-value-nine"),
    pytest.param(png(STORED_ROWS[6], exif=tiff(0)), id="png-value-zero"),
    pytest.param(png(STORED_ROWS[6], exif=b"XX" + tiff(6)[2:]), id="png-no-byte-order"),
    pytest.param(png(STORED_ROWS[6], exif=tiff(6)[:17]), id="png-entry-cut-short"),
    pytest.param(b"RIFF\x00\x00\x00\x00WEBP" + tiff(6), id="another-format"),
    pytest.param(b"", id="no-bytes"),
]


@pytest.mark.parametrize("data", NOT_READ)
def test_an_orientation_litert_lm_does_not_read_turns_nothing(data):
    assert exif_orientation(data) == 1

    class Untouched:
        def transpose(self, method):
            raise AssertionError("turned")

    untouched = Untouched()
    assert picture_orientation.upright(untouched, data) is untouched


@pytest.mark.parametrize("data", NOT_READ[:4])
def test_tune_leaves_a_picture_as_stored_where_only_pillow_would_turn_it(pictures_source, data):
    made = pictures_source["picture_image"](data)
    assert made.size == (2, 3)
    if data[:2] != b"\xff\xd8":
        assert rows_of(made) == STORED_ROWS[6]


def test_the_modules_functions_are_the_source_the_scripts_carry():
    scope: dict[str, Any] = {}
    exec(compile(UPRIGHT_SOURCE, "upright", "exec"), scope)  # noqa: S102
    for name in ("upright", "exif_orientation"):
        ours = getattr(picture_orientation, name).__code__.co_code
        assert scope[name].__code__.co_code == ours
    assert scope["EXIF_ORIENTATION"] == picture_orientation.EXIF_ORIENTATION == 0x0112


# One decode in each script, the one its picture function makes and turns: nothing in a script
# opens a picture past it. `_HF_GENERATE_SCRIPT` has two, a picture's and a video frame's.
SCRIPTS = {
    "tune": (tune._TRAIN_SCRIPT, 1),
    "gptq": (int4_gptq.gptq_script(), 1),
    "int4-tune": (int4_tune.tune_script(), 1),
    "reference": (_HF_GENERATE_SCRIPT, 2),
    "embedding": (_EMBED_IMAGE_SCRIPT, 1),
    "embedding-multitask": (_EMBED_IMAGE_MULTITASK_SCRIPT, 1),
    "embedding-reference": (IMAGE_REFERENCE_SCRIPT, 1),
    "onnx-upright": (onnx_verify.UPRIGHT_SCRIPT, 1),
}


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_script_that_decodes_a_picture_carries_the_one_source(name):
    """The reference's and the embedding scripts' text is in their cache keys
    (`llm_reference_cache.key_fields`' `script_sha256`, `embedding_tune.cache_fields`), so a
    reference cached before pictures were turned is not this script's."""
    script, decodes = SCRIPTS[name]
    assert script.count(UPRIGHT_SOURCE) == 1
    assert script.count("Image.open(") == decodes
    # Each decode is turned: the definition and one call for each.
    assert script.count("upright(image, data)") + script.count("upright(picture, data)") == (
        decodes + 1
    )
    assert tune.PICTURE_EXAMPLES_SOURCE.count(UPRIGHT_SOURCE) == 1
    assert IMAGE_INPUT_SOURCE.count(UPRIGHT_SOURCE) == 1


# ---------------------------------------------------------------------------
# tune, and the int4 calibration scripts that read pictures with its source
# ---------------------------------------------------------------------------


def _module(tmp_path: Path, name: str, source: str) -> Any:
    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_litetune_orientation_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pictures_source() -> dict[str, Any]:
    scope: dict[str, Any] = {"RunRefused": ValueError, "Path": Path, "IGNORE_INDEX": -100}
    exec(compile(tune.PICTURE_EXAMPLES_SOURCE, "pictures", "exec"), scope)  # noqa: S102
    return scope


@pytest.fixture(params=["tune", "gptq", "int4-tune"])
def calibration(request, tmp_path, pictures_source) -> Any:
    """`picture_image` and the function that renders a split's rows, from the source `tune`'s
    script is built of and from the GPTQ and the int4 tuning scripts as they are written."""
    if request.param == "tune":
        return pictures_source["picture_image"], pictures_source["build_image_examples"], None
    source = int4_gptq.gptq_script() if request.param == "gptq" else int4_tune.tune_script()
    module = _module(tmp_path, request.param.replace("-", "_"), source)
    return module.picture_image, None, module.picture_examples


@orientations
def test_tune_and_the_int4_calibration_read_a_picture_upright(calibration, orientation):
    made = calibration[0](stored(orientation))
    assert made.mode == "RGB" and rows_of(made) == UPRIGHT_ROWS


@orientations
def test_tune_turns_a_picture_before_it_resizes_it(calibration, orientation):
    # 3 by 2 to 6 by 4: a picture resized as stored and turned afterwards would be 4 by 6 for
    # the quarter turns before it was squeezed, and its corners would still be these.
    made = calibration[0](stored(orientation), [6, 4])
    assert made.size == (6, 4)
    corners = (
        made.getpixel((0, 0)),
        made.getpixel((5, 0)),
        made.getpixel((0, 3)),
        made.getpixel((5, 3)),
    )
    assert corners == (RED, BLUE, YELLOW, WHITE)


TEMPLATE = b"{{ messages }}"
SOFT_TOKEN = 7


class _Tokenizer:
    """Renders a turn as its parts in order, an image part as `<image>`."""

    def apply_chat_template(self, messages, **kwargs):
        said = []
        for message in messages:
            content = message["content"]
            if not isinstance(content, str):
                content = "".join(
                    "<image>" if part["type"] == "image" else part["text"] for part in content
                )
            said.append(content)
        return "|".join(said) + "|"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [len(text)]}

    def convert_tokens_to_ids(self, token):
        return SOFT_TOKEN

    def decode(self, ids):
        return "|"


class _Processor:
    def __init__(self) -> None:
        self.images: list[Any] = []

    def __call__(self, **kwargs):
        self.images.extend(kwargs["images"])
        return {"input_ids": np.array([[2, SOFT_TOKEN, 3]])}


@orientations
def test_the_rows_tune_and_the_int4_calibration_render_hold_the_picture_upright(
    calibration, tmp_path, orientation
):
    """Through the function each script renders its rows with (`build_image_examples`, and
    `picture_examples` in the GPTQ and the int4 tuning scripts): what the processor is given
    for a row is the upright picture, resized after it was turned."""
    _, build, examples = calibration
    model, split = tmp_path / "model", tmp_path / "split"
    (split / "images").mkdir(parents=True)
    model.mkdir()
    (model / "template.jinja").write_bytes(TEMPLATE)
    data = stored(orientation)
    (split / "images" / "a.png").write_bytes(data)
    rows = [
        {
            "prompt": "p",
            "completion": "c",
            "image": "images/a.png",
            "image_sha256": hashlib.sha256(data).hexdigest(),
            "source_line": 1,
        }
    ]
    images = {
        "vision_tokens": 4,
        "template_file": "template.jinja",
        "template_sha256": hashlib.sha256(TEMPLATE).hexdigest(),
        "image_token": "<image>",
    }
    for size in (None, [6, 4]):
        processor = _Processor()
        sized = images | ({"picture_size": size} if size else {})
        if build is not None:
            build(_Tokenizer(), processor, rows, str(split), 1 << 30, "t", 4, sized)
        else:
            spec = {"images": sized, "model": str(model), "data_dir": str(split)}
            examples(spec, _Tokenizer(), processor, rows)
        (given,) = processor.images
        if size is None:
            assert rows_of(given) == UPRIGHT_ROWS
        else:
            assert given.size == (6, 4)
            assert given.getpixel((0, 0)) == RED and given.getpixel((5, 3)) == WHITE


# ---------------------------------------------------------------------------
# verify's reference
# ---------------------------------------------------------------------------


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
# The embedding scripts: tune's two and the reference's, each as it is written
# ---------------------------------------------------------------------------

EMBEDDING_SCRIPTS = {
    "embedding": _EMBED_IMAGE_SCRIPT,
    "embedding-multitask": _EMBED_IMAGE_MULTITASK_SCRIPT,
    "embedding-reference": IMAGE_REFERENCE_SCRIPT,
}


@pytest.fixture(params=list(EMBEDDING_SCRIPTS))
def embed_script(request) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "embed_image_script"}
    exec(compile(EMBEDDING_SCRIPTS[request.param], request.param, "exec"), namespace)  # noqa: S102
    return namespace


@orientations
def test_the_embedding_scripts_read_a_picture_upright(embed_script, orientation):
    data = stored(orientation)
    made = embed_script["picture_of"](Image, ImageOps, data, False)
    assert made.mode == "RGB" and rows_of(made) == UPRIGHT_ROWS
    # Mirrored after it is turned: the upright picture's mirror image, not the stored one's.
    flipped = embed_script["picture_of"](Image, ImageOps, data, True)
    assert rows_of(flipped) == tuple(tuple(reversed(row)) for row in UPRIGHT_ROWS)


@pytest.mark.parametrize("name", EMBEDDING_SCRIPTS)
def test_each_embedding_script_takes_every_picture_through_that_function(name):
    """`picture_of` holds the script's one decode (`SCRIPTS`), and the script's loop over its
    pictures makes each of them with it."""
    script = EMBEDDING_SCRIPTS[name]
    flag = "False" if name == "embedding-reference" else "flipped"
    assert script.count(f"picture = picture_of(Image, ImageOps, data, {flag})") == 1
    assert script.count("picture_of(") == 2


# ---------------------------------------------------------------------------
# The ONNX candidate: onnxruntime-genai does not turn a picture, so verify hands it a copy
# ---------------------------------------------------------------------------


def _run_upright_script(tmp_path: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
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
    assert sorted(written) == ["failed", "turned"]
    return written


def _entry(tmp_path: Path, name: str, data: bytes, **more: Any) -> dict[str, Any]:
    file = tmp_path / name
    file.write_bytes(data)
    return {"path": str(file), "sha256": hashlib.sha256(data).hexdigest(), **more}


def test_the_onnx_candidates_copy_is_upright_and_only_turned_pictures_get_one(tmp_path):
    entries = [_entry(tmp_path, f"{o}.png", stored(o)) for o in ORIENTATIONS]
    written = _run_upright_script(tmp_path, entries)
    # No tag and Orientation 1: the candidate opens the split's own file.
    assert sorted(written["turned"]) == ["2", "3", "4"] and written["failed"] == {}
    for entry in written["turned"].values():
        data = Path(entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        # A PNG that carries no tag of its own: opened as stored, it is the upright picture.
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and exif_orientation(data) == 1
        assert rows_of(decoded(data)) == UPRIGHT_ROWS


def test_the_onnx_copy_step_leaves_what_the_generation_script_reads_itself(tmp_path):
    data = stored(6)
    changed = _entry(tmp_path, "c.png", data) | {"sha256": "0" * 64}
    written = _run_upright_script(
        tmp_path,
        [
            _entry(tmp_path, "v.png", data, kind="video"),
            changed,
            {"path": str(tmp_path / "absent.png"), "sha256": "0" * 64},
            # Nothing LiteRT-LM reads turns these, whatever Pillow makes of them.
            _entry(tmp_path, "x.jpg", jpeg(STORED_ROWS[6], XMP_APP1)),
            _entry(tmp_path, "t.png", png(STORED_ROWS[6], info=_text_profile())),
            _entry(tmp_path, "u.png", b"not a picture"),
            _entry(tmp_path, "t6.png", data),
        ],
    )
    assert sorted(written["turned"]) == ["6"] and written["failed"] == {}


def test_a_turned_picture_the_onnx_copy_step_cannot_write_is_named_not_left(tmp_path):
    whole = stored(6)
    cut = whole[: whole.index(b"IDAT") + 8] + b"\x00" * 8
    assert exif_orientation(cut) == 6
    written = _run_upright_script(
        tmp_path, [_entry(tmp_path, "cut.png", cut), _entry(tmp_path, "whole.png", whole)]
    )
    assert sorted(written["turned"]) == ["1"]
    assert sorted(written["failed"]) == ["0"] and written["failed"]["0"]
    assert not (tmp_path / "upright" / "0.png").exists()
