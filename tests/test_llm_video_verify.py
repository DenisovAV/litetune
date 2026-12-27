"""`verify` on held-out SmolVLM2 rows that carry a video: its frames, as pictures, on both sides.

The split is laid out as `prepare` writes it (`llm_video_fixtures.write_video`); the measurement
runs on `conftest.FakeBackend`s, and the driver scripts are exec'd against stubs, as
`test_llm_images_verify` runs them for pictures. Nothing is fetched and no model runs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from llm_video_fixtures import write_video
from test_llm_video_tune import _checkpoint as _video_checkpoint
from test_template_checks import _render

from litetune import llm_video, verify_rows
from litetune.checks import Outcome
from litetune.evaluate import (
    _HF_GENERATE_SCRIPT,
    _LITERTLM_GENERATE_SCRIPT,
    DataError,
    LiteRtLmBackend,
    load_split,
)
from litetune.llm_images import SMOLVLM2_500M, SMOLVLM2_TEMPLATE
from litetune.prompt_mode import PromptMode
from litetune.rendering import _REFERENCE_SCRIPT, _RUNTIME_SCRIPT, video_spec
from litetune.verify import (
    NPU_VIDEO,
    VIDEOS_CHECK,
    BackendPair,
    PictureInputs,
    Status,
    VerifyRequest,
    run_verify,
)

SPEC = llm_video.SMOLVLM2_500M_VIDEO
SMOL = SPEC.model
QUESTION = "what moves first"
IMAGE_ID = 1_000_000


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _split(tmp_path: Path, n: int = 12, frames: int = 3) -> Path:
    """A split of `n` rows, each asking about one of two videos of `frames` frames."""
    split = tmp_path / "split"
    videos = [write_video(split, count=frames, seed=seed) for seed in (1, 2)]
    rows = []
    for i in range(n):
        path, sha = videos[i % 2]
        rows.append(
            {
                "prompt": QUESTION,
                "target": "the cube" if i % 2 else "the sphere",
                "video": path.relative_to(split).as_posix(),
                "video_sha256": sha,
            }
        )
    out = split / "heldout.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out


def _entry(tmp_path: Path, frames: int = 3, seed: int = 1) -> dict[str, Any]:
    path, sha = write_video(tmp_path / "split", count=frames, seed=seed)
    return llm_video.video_entry(path, sha, SPEC)


def _frames_of(entry: dict[str, Any]) -> list[bytes]:
    manifest = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
    folder = Path(entry["path"]).parent
    return [(folder / f["image"]).read_bytes() for f in manifest["frames"]]


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def test_a_video_split_is_read_into_each_rows_video(tmp_path):
    path = _split(tmp_path)
    split = load_split(path, media=llm_video.VIDEO_MEDIA)
    assert split.videos is not None and len(split.videos) == 12
    assert split.images is None and split.audio_clips is None
    assert all(e.video is not None and e.video.kind == "video" for e in split.examples)
    # The manifest's digest is part of the split's id: the same rows about other videos are
    # another sample.
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    other, other_sha = write_video(tmp_path / "split", count=3, seed=7)
    rows[0] |= {"video": other.relative_to(path.parent).as_posix(), "video_sha256": other_sha}
    changed = path.with_name("changed.jsonl")
    changed.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert load_split(changed, media=llm_video.VIDEO_MEDIA).id != split.id


def test_a_video_split_for_a_model_without_a_video_spec_is_not_read_as_video(tmp_path):
    # Pictures alone are read for it: a row's video is not a medium there, and its rows read
    # as text, which `verify` refuses for such a reference
    # (`test_verify_refuses_video_rows_for_a_reference_without_a_video_spec`).
    split = load_split(_split(tmp_path))
    assert split.videos is None and split.images is None


def test_a_manifest_changed_after_prepare_is_refused_by_the_split(tmp_path):
    path = _split(tmp_path)
    manifest = next((path.parent / "video").glob("*.json"))
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(DataError, match="changed after `prepare` wrote the split"):
        load_split(path, media=llm_video.VIDEO_MEDIA)


def test_the_rows_file_names_each_rows_video(tmp_path):
    split = load_split(_split(tmp_path), media=llm_video.VIDEO_MEDIA)
    row = verify_rows._base(split.examples[0])
    assert split.examples[0].video is not None
    assert row["video"] == split.examples[0].video.relative
    assert row["video_sha256"] == split.examples[0].video.sha256
    assert "image" not in row


# ---------------------------------------------------------------------------
# The message the runtime is sent
# ---------------------------------------------------------------------------


def _litertlm() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "litetune_litertlm_script"}
    exec(compile(_LITERTLM_GENERATE_SCRIPT, "litertlm", "exec"), namespace)  # noqa: S102
    return namespace


def _rendering_runtime() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "rendering_runtime"}
    exec(compile(_RUNTIME_SCRIPT, "rendering", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("frames", [1, 3, 10])
def test_a_video_is_sent_as_its_frames_each_an_image_part_with_its_text_between(tmp_path, frames):
    entry = _entry(tmp_path, frames)
    message = _litertlm()["video_message"](QUESTION, entry)
    assert message["role"] == "user"
    content = message["content"]
    # Never a video part: fast_vlm has no video expander.
    assert {p["type"] for p in content} == {"text", "image"}
    assert all(set(p) in ({"type", "text"}, {"type", "blob"}) for p in content)
    # Each frame its PNG's bytes, in the manifest's order.
    blobs = [base64.b64decode(p["blob"]) for p in content if p["type"] == "image"]
    assert blobs == _frames_of(entry)
    # Text before, between and after the frames: the turn `tune` trained on.
    kinds = [p["type"] for p in content]
    assert kinds == ["text", "image"] * frames + ["text"]
    turn, _ = llm_video.turn(
        QUESTION, llm_video.read_manifest(Path(entry["path"]), entry["sha256"], SPEC), SPEC
    )
    assert [p.get("text") for p in content] == [p.get("text") for p in turn]
    assert content[-1]["text"].endswith(QUESTION)
    # The rendering check's runtime side sends the same message.
    assert _rendering_runtime()["video_message"](QUESTION, entry) == message
    assert llm_video.message(QUESTION, entry) == message


def test_a_frame_changed_after_prepare_is_not_sent(tmp_path):
    entry = _entry(tmp_path)
    manifest = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
    (Path(entry["path"]).parent / manifest["frames"][1]["image"]).write_bytes(b"other")
    with pytest.raises(ValueError, match="the frame changed after prepare wrote the split"):
        _litertlm()["video_message"](QUESTION, entry)


class _Conversation:
    # The tokens in the conversation's KV cache once its turn is done (`token_count`,
    # litert_lm/interfaces.py:908-911 at 0.21.0): a turn well inside the bundle's cache.
    used = 4500

    def __init__(self, sent: list[Any]) -> None:
        self.sent = sent

    @property
    def token_count(self) -> int:
        return self.used

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send_message_stream(self, message):
        self.sent.append(message)
        return iter([{"content": [{"type": "text", "text": "the cube"}]}])


def _fake_litert_lm(monkeypatch, built: list[dict[str, Any]], sent: list[Any]) -> None:
    class Engine:
        def __init__(self, model, **kwargs):
            built.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def create_conversation(self, sampler_config=None):
            return _Conversation(sent)

    lm: Any = types.ModuleType("litert_lm")
    lm.Engine = Engine
    lm.SamplerConfig = lambda **settings: ("sampler", settings)
    interfaces: Any = types.ModuleType("litert_lm.interfaces")
    interfaces.CPU = lambda thread_count=None: ("CPU", thread_count)
    interfaces.GPU = lambda: ("GPU",)
    lm.interfaces = interfaces
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", interfaces)


def _driver(monkeypatch, tmp_path, images, tokens=8192):
    built: list[dict[str, Any]] = []
    sent: list[Any] = []
    _fake_litert_lm(monkeypatch, built, sent)
    namespace = _litertlm()
    namespace["bundle_sampler"] = lambda path: None
    namespace["bundle_vision_constraints"] = lambda path: {}
    namespace["bundle_max_num_tokens"] = lambda path: tokens
    namespace["run_report"] = lambda spec, at, after: {}
    namespace["device_report"] = lambda: {}
    spec = tmp_path / "spec.json"
    report = tmp_path / "report.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m.litertlm",
                "prompts": [QUESTION] * len(images),
                "runtime_rendered": True,
                "cache_dir": "",
                "backend": "cpu",
                "images": images,
                "vision_backend": "cpu",
                "out": str(tmp_path / "out.jsonl"),
                "report": str(report),
            }
        ),
        encoding="utf-8",
    )
    return namespace, spec, report, built, sent


def test_the_driver_sends_each_video_row_its_frames_and_the_bundles_max_num_tokens(
    tmp_path, monkeypatch
):
    entries = [_entry(tmp_path, 3, seed=1), _entry(tmp_path, 2, seed=2)]
    namespace, spec, report, built, sent = _driver(monkeypatch, tmp_path, entries)
    namespace["main"](str(spec))
    # The bundle's own cache length, on the engine that generates.
    assert [b["max_num_tokens"] for b in built] == [8192]
    assert built[0]["vision_backend"] == ("CPU", None)
    assert [[p["type"] for p in m["content"]] for m in sent] == [
        ["text", "image"] * 3 + ["text"],
        ["text", "image"] * 2 + ["text"],
    ]
    assert sent == [llm_video.message(QUESTION, e) for e in entries]
    assert json.loads(report.read_text())["max_num_tokens"] == 8192
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert rows == [{"index": 0, "text": "the cube"}, {"index": 1, "text": "the cube"}]


@pytest.mark.parametrize("used", [8192, 8300])
def test_a_video_row_whose_turn_filled_the_bundles_cache_is_that_rows_error(
    tmp_path, monkeypatch, used
):
    # LiteRT-LM ends a decode at a full cache as at a stop token and says nothing: the cut
    # answer is not scored, the row is refused naming its tokens and the limit.
    entries = [_entry(tmp_path, 3, seed=1), _entry(tmp_path, 2, seed=2)]
    namespace, spec, _, _, _ = _driver(monkeypatch, tmp_path, entries)
    monkeypatch.setattr(_Conversation, "used", used)
    namespace["main"](str(spec))
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["index"] for r in rows] == [0, 1]
    assert all("text" not in r for r in rows)
    assert f"holds {used} tokens of the max_num_tokens 8192" in rows[0]["error"]
    assert "its answer was cut and is not scored" in rows[0]["error"]


def test_a_video_row_one_token_inside_the_cache_is_scored(tmp_path, monkeypatch):
    namespace, spec, _, _, _ = _driver(monkeypatch, tmp_path, [_entry(tmp_path)])
    monkeypatch.setattr(_Conversation, "used", 8191)
    namespace["main"](str(spec))
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert rows == [{"index": 0, "text": "the cube"}]


def test_a_picture_split_gives_the_engine_no_max_num_tokens(tmp_path, monkeypatch):
    picture = tmp_path / "a.png"
    picture.write_bytes(b"png bytes")
    images = [{"path": str(picture), "sha256": _sha(b"png bytes")}]
    namespace, spec, report, built, sent = _driver(monkeypatch, tmp_path, images)
    namespace["bundle_max_num_tokens"] = lambda path: pytest.fail("not for pictures")
    namespace["main"](str(spec))
    assert "max_num_tokens" not in built[0]
    assert "max_num_tokens" not in json.loads(report.read_text())
    assert [p["type"] for p in sent[0]["content"]] == ["image", "text"]


def test_a_bundle_that_declares_no_max_num_tokens_runs_no_video(tmp_path, monkeypatch):
    namespace, spec, _, built, _ = _driver(monkeypatch, tmp_path, [_entry(tmp_path)], tokens=None)
    with pytest.raises(ValueError, match="declares no max_num_tokens"):
        namespace["main"](str(spec))
    assert built == []


def test_a_session_is_never_given_a_video_row(tmp_path):
    out = tmp_path / "rows.jsonl"
    with (
        out.open("w", encoding="utf-8") as sink,
        pytest.raises(ValueError, match="carries a video"),
    ):
        _litertlm()["score_one"](object(), False, 0, QUESTION, sink, _entry(tmp_path))


def test_the_candidate_backend_carries_each_rows_video_to_its_driver(tmp_path):
    entry = _entry(tmp_path)
    backend = LiteRtLmBackend(model=tmp_path / "m.litertlm", images=(entry,))
    from litetune.evaluate import picture_spec

    assert picture_spec(backend.images)["images"] == [llm_video.script_entry(entry)]
    assert llm_video.script_entry(entry) == entry
    assert "max_num_tokens_sent" in backend.describe()
    picture = LiteRtLmBackend(model=tmp_path / "m.litertlm", images=({"path": "p", "sha256": "s"},))
    assert "max_num_tokens_sent" not in picture.describe()


def test_the_rendering_check_renders_a_video_row_as_the_message_the_driver_sends(
    tmp_path, monkeypatch
):
    rendered: list[Any] = []

    class Conversation:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def render_message_to_string(self, message):
            rendered.append(message)
            return "rendered"

    class Engine:
        bos_token_id = 2

        def __init__(self, model, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def create_conversation(self, **kwargs):
            return Conversation()

        def detokenize(self, ids):
            return "<bos>"

        def tokenize(self, text):
            return [len(text)]

    lm: Any = types.ModuleType("litert_lm")
    lm.Engine = Engine
    lm.Backend = types.SimpleNamespace(CPU=lambda **k: ("cpu", k))
    lm.SamplerConfig = lambda **k: None
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    namespace = _rendering_runtime()
    namespace["section_types"] = lambda path: ["vision_encoder"]
    entry = _entry(tmp_path, 3)
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "prompts": [QUESTION],
                "prefill_sample": 0,
                "images": [entry],
                "sections_out": str(tmp_path / "sections.json"),
                "out": str(tmp_path / "rows.json"),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["render", str(spec)])
    assert namespace["main"]() == 0
    assert rendered == [llm_video.message(QUESTION, entry)]


# ---------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------


class _Tok:
    """A character tokenizer whose chat template is rendered as transformers renders it."""

    def __init__(self) -> None:
        self.messages: list[Any] = []

    def apply_chat_template(self, messages, chat_template, tokenize, add_generation_prompt):
        self.messages.append(messages)
        return _render(chat_template, messages, add_generation_prompt)["text"]

    def convert_tokens_to_ids(self, token):
        assert token == SMOLVLM2_500M.image_token
        return IMAGE_ID


class _Processor:
    """Each `<image>` becomes `per_frame` image tokens, as SmolVLM2's processor does unsplit."""

    def __init__(self, per_frame: int = 64) -> None:
        self.per_frame = per_frame
        self.calls: list[dict[str, Any]] = []

    def __call__(self, text, images, return_tensors, add_special_tokens):
        self.calls.append(
            {"text": text, "images": images, "add_special_tokens": add_special_tokens}
        )
        ids: list[int] = []
        pieces = text.split(SMOLVLM2_500M.image_token)
        for index, piece in enumerate(pieces):
            ids += [ord(c) for c in piece]
            if index < len(pieces) - 1:
                ids += [IMAGE_ID] * self.per_frame
        import numpy as np

        return {"input_ids": np.array([ids])}


def _hf() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "hf_script"}
    exec(compile(_HF_GENERATE_SCRIPT, "hf", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("frames", [1, 3])
def test_the_reference_renders_a_video_row_as_tune_trained_it(tmp_path, frames):
    entry = _entry(tmp_path, frames)
    tok, processor = _Tok(), _Processor()
    script = SMOLVLM2_500M.script
    _hf()["video_inputs"](
        tok,
        processor,
        QUESTION,
        entry,
        SMOLVLM2_TEMPLATE,
        script.get("picture_size"),
        script,
        SMOLVLM2_500M.vision_tokens,
    )
    # The turn every stage builds from the manifest.
    manifest = llm_video.read_manifest(Path(entry["path"]), entry["sha256"], SPEC)
    turn, _ = llm_video.turn(QUESTION, manifest, SPEC)
    assert tok.messages == [[{"role": "user", "content": turn}]]
    (call,) = processor.calls
    # The template's image part as the processor's placeholder, once a frame.
    assert call["text"].count(SMOLVLM2_500M.image_token) == frames
    assert script["template_image"] not in call["text"]
    assert call["add_special_tokens"] is False
    # Every frame for the one turn, each decoded and resized as a picture.
    (pictures,) = call["images"]
    assert len(pictures) == frames
    size = tuple(script["picture_size"])
    assert all(p.size == size and p.mode == "RGB" for p in pictures)
    assert [p.tobytes() for p in pictures] == [
        _picture_resized(data, size) for data in _frames_of(entry)
    ]


def _picture_resized(data: bytes, size: tuple[int, int]) -> bytes:
    import io

    from PIL import Image

    picture = Image.open(io.BytesIO(data))
    picture.load()
    return picture.convert("RGB").resize(size, Image.Resampling.BILINEAR).tobytes()


def test_the_reference_refuses_frames_that_are_not_64_soft_tokens_each(tmp_path):
    entry = _entry(tmp_path, 3)
    script = SMOLVLM2_500M.script
    with pytest.raises(ValueError, match="became 189 image tokens, where its 3 frames are 64 each"):
        _hf()["video_inputs"](
            _Tok(),
            _Processor(per_frame=63),
            QUESTION,
            entry,
            SMOLVLM2_TEMPLATE,
            script.get("picture_size"),
            script,
            SMOLVLM2_500M.vision_tokens,
        )


def test_the_reference_main_renders_a_video_row_through_video_inputs(tmp_path, monkeypatch):
    from test_llm_images_verify import _run_reference_main

    entry = _entry(tmp_path)
    # SmolVLM2's picture settings, its tower under the name the stub model has.
    picture = {**SMOLVLM2_500M.script, "vision_module": "vision_tower"}
    namespace, seen, out = _run_reference_main(
        tmp_path, monkeypatch, extra_spec={"images": [entry], "picture": picture}
    )
    given: list[Any] = []
    real = namespace["picture_inputs"]

    def video_inputs(tok, processor, prompt, video, template, size, script, vision_tokens):
        given.append(video)
        return real(tok, processor, prompt, _png(tmp_path), template, size)

    namespace["video_inputs"] = video_inputs
    namespace["picture_inputs"] = lambda *a: pytest.fail("a video row is not one picture")
    assert namespace["main"]() == 0
    assert given == [entry]
    assert seen["generate"] == [{"pixel_values": "float32"}]


def _png(tmp_path: Path) -> dict[str, str]:
    picture = tmp_path / "frame.png"
    picture.write_bytes(b"png")
    return {"path": str(picture), "sha256": _sha(b"png")}


def test_the_rendering_checks_reference_renders_a_video_row_as_its_turn(tmp_path):
    entry = _entry(tmp_path, 3)
    assert video_spec(None) == {} and video_spec(({"path": "p", "sha256": "s"},)) == {}
    assert video_spec((entry,)) == {"videos": [entry]}
    assert "video_entry_turn(prompt, video)" in _REFERENCE_SCRIPT
    assert "if text.count(form[0]) != parts:" in _REFERENCE_SCRIPT


def _parts_transformers() -> Any:
    """A tokenizer whose template writes each image part `<img>` and each text part as is."""

    class Tokenizer:
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [len(word) for word in text.split()]}

        def apply_chat_template(
            self, messages, chat_template=None, tokenize=False, add_generation_prompt=False
        ):
            assert chat_template == "bundle"
            parts = messages[0]["content"]
            said = " ".join("<img>" if p["type"] == "image" else p["text"] for p in parts)
            return f"User: {said} Assistant:"

    module: Any = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model: Tokenizer())
    return module


@pytest.mark.parametrize("frames", [1, 3])
def test_the_rendering_checks_reference_script_writes_a_frames_part_for_each_frame(
    tmp_path, monkeypatch, frames
):
    """The reference side of the rendering check renders a video row as its turn, every
    frame's part in the folder's form: a script that read the row as one picture would
    render one part and agree with nothing the runtime sends."""
    from test_rendering import _run_script

    entry = _entry(tmp_path, frames)
    content, _ = llm_video.entry_turn("q", entry)
    written = _run_script(
        _REFERENCE_SCRIPT,
        tmp_path,
        monkeypatch,
        {"transformers": _parts_transformers()},
        {
            "model": "org/reference",
            "prompts": ["q"],
            "template": "bundle",
            "image_form": ["<img>", "<x>"],
            "videos": [entry],
        },
    )
    said = " ".join("<x>" if p["type"] == "image" else p["text"] for p in content)
    assert written[0]["rendered"] == f"User: {said} Assistant:"
    assert written[0]["rendered"].count("<x>") == frames


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def _reference(tmp_path: Path, video: Any = "spec") -> Path:
    """A SmolVLM2 checkpoint `tune` trained on rows with a video: its picture and video
    records, the bundle template kept beside it, measured with the template the runtime
    renders."""
    from litetune.llm_images import TEMPLATE_FILE

    model = _video_checkpoint(tmp_path / "ref", video=video)
    (model / TEMPLATE_FILE).write_text(SMOLVLM2_TEMPLATE, encoding="utf-8")
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar["prompt_mode"] = "runtime_rendered"
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


def _request(tmp_path: Path, **kwargs: Any) -> VerifyRequest:
    params: dict[str, Any] = {
        "model": tmp_path / "out" / "model.litertlm",
        "reference": kwargs.pop("reference", None) or str(_reference(tmp_path)),
        "data": _split(tmp_path),
        "scorer": "exact-text",
    }
    params.update(kwargs)
    return VerifyRequest(**params)


def _pair() -> BackendPair:
    texts = ["the sphere" if i % 2 == 0 else "the cube" for i in range(12)]
    mode = PromptMode.RUNTIME_RENDERED
    return BackendPair(
        candidate=FakeBackend(texts=texts, prompt_mode=mode, decode_enforced=False),
        reference=FakeBackend(texts=texts, prompt_mode=mode),
    )


def _check(result, name):
    return next(c for c in result.manifest["checks"] if c["name"] == name)


def test_video_rows_are_measured_and_the_report_records_the_recipe_and_frames(tmp_path):
    result = run_verify(_request(tmp_path), backends=_pair())
    assert result.status is not Status.FAILED_HARNESS, result.manifest["checks"]
    accepted = _check(result, VIDEOS_CHECK)
    assert accepted["outcome"] == Outcome.PASSED.value
    assert (
        "12 rows with a video, 2 videos of 3 to 3 frames by recipe smolvlm2-video/1"
        in (accepted["detail"])
    )
    video = result.manifest["harness"]["pictures"]["video"]
    assert video == {
        "recipe": SPEC.recipe,
        "revision": SPEC.revision,
        "sampling": dict(SPEC.sampling),
        "max_frames": 64,
        "order": SPEC.order,
        "rows": 12,
        "videos": 2,
        "frames": {"min": 3, "max": 3, "total": 36},
    }
    said = result.manifest["limitations"]
    assert any("never a video part" in t and "multimodal_order.dart" in t for t in said)


def test_run_verify_builds_its_backends_with_each_rows_video(tmp_path, monkeypatch):
    from litetune import verify as verify_module

    built: list[Any] = []

    def recorder(request, declarations=None, pictures=None):
        built.append(pictures)
        return _pair()

    monkeypatch.setattr(verify_module, "build_backends", recorder)
    request = _request(tmp_path)
    run_verify(request)
    (pictures,) = built
    assert isinstance(pictures, PictureInputs)
    assert all(llm_video.is_video_entry(i) for i in pictures.images)
    assert [i["sha256"] for i in pictures.images] == [
        json.loads(line)["video_sha256"]
        for line in request.data.read_text(encoding="utf-8").splitlines()
    ]
    assert pictures.vision_tokens == 64 and pictures.template == SMOLVLM2_TEMPLATE


def test_a_reference_that_records_no_video_is_refused(tmp_path):
    result = run_verify(
        _request(tmp_path, reference=str(_reference(tmp_path, video=None))), backends=_pair()
    )
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, VIDEOS_CHECK)
    assert refused["outcome"] == Outcome.FAILED.value
    assert "records no training on video" in refused["detail"]


def test_a_frame_changed_after_prepare_is_refused_before_anything_runs(tmp_path):
    request = _request(tmp_path)
    frame = next((request.data.parent / "video" / "frames").iterdir())
    frame.write_bytes(b"other")
    result = run_verify(request, backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "changed after prepare wrote the split" in _check(result, VIDEOS_CHECK)["detail"]


def test_video_rows_are_refused_on_the_npu(tmp_path):
    # The phones' path compiles no vision encoder: the rows are refused, not sent as text.
    from test_llm_npu_verify import _verify

    result = _verify(tmp_path, data=_split(tmp_path, n=1), reference=_reference(tmp_path))
    assert result.status is Status.FAILED_HARNESS
    assert next(c["detail"] for c in result.manifest["checks"] if c["name"] == "candidate") == (
        NPU_VIDEO
    )


def _onnx_folder(observed: dict[str, Any]) -> Any:
    checks = ({"name": "onnx own layout", "outcome": "passed", "observed": observed},)
    return types.SimpleNamespace(report=types.SimpleNamespace(checks=checks), report_problem=None)


def test_an_onnx_folder_is_sent_a_video_only_where_its_record_takes_the_frames():
    from litetune.verify import _onnx_frames_refusal

    request: Any = types.SimpleNamespace(reference=SMOL)
    assert (
        _onnx_frames_refusal(_onnx_folder({"vision_batch": 64, "max_frames": 64}), request) is None
    )
    # A folder built while the bound was 16 pictures.
    said = _onnx_frames_refusal(_onnx_folder({"vision_batch": 16, "max_frames": None}), request)
    assert said is not None and said.startswith("the held-out rows carry videos, and")
    assert "convert the checkpoint again" in said
    other: Any = types.SimpleNamespace(reference="LiquidAI/LFM2.5-VL-450M")
    assert "the models litetune trains on video" in str(
        _onnx_frames_refusal(_onnx_folder({"vision_batch": 64, "max_frames": 64}), other)
    )


@pytest.mark.parametrize(
    ("reference", "reason"),
    [
        ("google/gemma-4-E2B-it", None),
        ("Qwen/Qwen3-0.6B", None),
        ("HuggingFaceTB/SmolLM2-135M-Instruct", None),
        ("Qwen/Qwen3.5-0.8B", "takes a video as pairs of frames"),
    ],
    ids=["gemma-4", "qwen3", "text", "qwen-3.5"],
)
def test_verify_refuses_video_rows_for_a_reference_without_a_video_spec(
    tmp_path, reference, reason
):
    # Its split is read without the rows' videos (`llm_video.split_media_for`), so they would
    # be scored as their text: refused before anything runs, as `tune` refuses them.
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    assert result.status is Status.ERROR
    held = _check(result, "held-out data")
    assert held["outcome"] == Outcome.FAILED.value
    assert held["observed"]["rows"] == 12
    said = held["detail"]
    assert said.startswith(f"12 of the rows carry a video, and {reference} is not {SMOL}")
    assert "the rows would measure answers to videos the model never sees" in said
    if reason is None:
        assert "does not train it on video" not in said
    else:
        assert f"litetune does not train it on video, since Qwen 3.5 {reason}" in said
    assert VIDEOS_CHECK not in {c["name"] for c in result.manifest["checks"]}
