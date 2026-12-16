"""`verify` on held-out rows that carry an audio clip.

The measurement itself runs on `conftest.FakeBackend`s; the backends' specs and
the driver scripts' audio handling are checked one by one, the scripts exec'd
against stubs, as `test_llm_images_verify` does for pictures.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import subprocess
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from llm_audio_fixtures import attention_ok, write_audio_checkpoint, write_wav
from llm_image_fixtures import TEMPLATE, pin_template, write_checkpoint

from litetune import envs, llm_audio, verify_rows
from litetune.checks import Outcome
from litetune.evaluate import (
    _HF_GENERATE_SCRIPT,
    _LITERTLM_GENERATE_SCRIPT,
    DataError,
    Example,
    HuggingFaceBackend,
    LiteRtLmBackend,
    _litertlm_script,
    load_split,
)
from litetune.llm_images import TEMPLATE_FILE, MediaRef
from litetune.metrics import score_exact_text
from litetune.prompt_mode import PromptMode
from litetune.rendering import (
    _REFERENCE_SCRIPT,
    _RUNTIME_SCRIPT,
    RENDERING_CHECK,
    RenderingComparison,
    RenderingProbe,
)
from litetune.verify import (
    AUDIO_ATTENTION_CHECK,
    AUDIO_CHECK,
    AUDIO_ENCODER_CPU,
    AUDIO_PREFILL_UNCHECKED,
    NPU_AUDIO,
    SCORER_CHECK,
    AudioInputs,
    BackendPair,
    Status,
    VerifyRequest,
    build_backends,
    run_verify,
)

LABELS = ("yes", "no")
# Two lengths where the reference's processor and LiteRT-LM give a clip the same number of soft
# tokens, and one where they differ by one (`llm_audio.reference_tokens`/`runtime_tokens`).
SAME_LENGTH = 16_000
DIFFERENT_LENGTH = 16_160


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    pin_template(monkeypatch)


def _split(tmp_path: Path, n: int = 12, clips: bool = True, differ: int = 0) -> Path:
    """A split of `n` rows, each with its own clip when `clips`; the first `differ` of them at a
    length where the two sides' soft-token counts differ."""
    split = tmp_path / "split"
    (split / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        row: dict[str, Any] = {"prompt": "which word is spoken", "target": LABELS[i % 2]}
        if clips:
            staged = write_wav(
                tmp_path / "staged" / f"{i}.wav",
                samples=DIFFERENT_LENGTH if i < differ else SAME_LENGTH,
                seed=i,
            )
            data = staged.read_bytes()
            (split / "audio" / f"{_sha(data)}.wav").write_bytes(data)
            row |= {"audio": f"audio/{_sha(data)}.wav", "audio_sha256": _sha(data)}
        rows.append(row)
    path = split / "heldout.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _checkpoint(tmp_path: Path, mode: str | None = "runtime_rendered", **record: Any) -> Path:
    return write_audio_checkpoint(tmp_path / "tuned" / "model", mode=mode, **record)


def _request(tmp_path: Path, reference: Path | str | None = None, **kwargs: Any) -> VerifyRequest:
    params: dict[str, Any] = {
        "model": tmp_path / "out" / "model.litertlm",
        "reference": str(reference if reference is not None else _checkpoint(tmp_path)),
        "scorer": "exact-text",
    }
    params.update(kwargs)
    if "data" not in params:
        params["data"] = _split(tmp_path)
    return VerifyRequest(**params)


def _pair(reference_describe: dict[str, Any] | None = None) -> BackendPair:
    """A candidate and a reference that agree; the reference reports what the attention fix
    and the padding check returned, as `HuggingFaceBackend` does, unless told otherwise."""
    texts = [LABELS[i % 2] for i in range(12)]
    mode = PromptMode.RUNTIME_RENDERED
    described = {"audio_attention": attention_ok()} | (reference_describe or {})

    class Reference(FakeBackend):
        def describe(self) -> dict[str, Any]:
            return super().describe() | described

    return BackendPair(
        candidate=FakeBackend(texts=texts, prompt_mode=mode, decode_enforced=False),
        reference=Reference(texts=texts, prompt_mode=mode),
    )


@dataclass(frozen=True)
class _Seen:
    outcome: Outcome
    detail: str


def _check(result, name) -> _Seen:
    found = next(c for c in result.manifest["checks"] if c["name"] == name)
    return _Seen(Outcome(found["outcome"]), found["detail"])


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def _load(path: Path, limit: int | None = None) -> Any:
    """`load_split` as `verify` calls it for a reference of Gemma 4 E2B's family."""
    return load_split(path, limit, media=llm_audio.FAMILY_MEDIA)


def test_a_split_with_audio_carries_each_rows_clip_into_its_id(tmp_path):
    with_audio = _load(_split(tmp_path))
    assert with_audio.audio_clips is not None and with_audio.images is None
    assert all(e.image is None for e in with_audio.examples)
    clips = [e.audio for e in with_audio.examples]
    assert all(c is not None and c.kind == "audio" for c in clips)
    names = sorted(p.name for p in (tmp_path / "split" / "audio").iterdir())
    assert sorted(f"{c.sha256}.wav" for c in clips if c is not None) == names
    text = _load(_split(tmp_path / "text", clips=False))
    assert text.audio_clips is None
    # The same prompts and targets are another sample once the clips differ.
    assert with_audio.id != text.id


def test_the_split_id_of_an_audio_split_names_each_clips_digest(tmp_path):
    split = _load(_split(tmp_path))
    payload = json.dumps(
        [
            {"prompt": e.prompt, "target": e.target, "audio_sha256": e.audio.sha256}
            for e in split.examples
            if e.audio is not None
        ],
        sort_keys=True,
    )
    assert split.id == hashlib.sha256(payload.encode()).hexdigest()[:16]


def test_a_picture_split_keeps_the_id_it_always_had(tmp_path):
    split_dir = tmp_path / "split"
    (split_dir / "images").mkdir(parents=True)
    rows = []
    for i in range(3):
        data = f"picture {i}".encode()
        (split_dir / "images" / f"{_sha(data)}.jpg").write_bytes(data)
        rows.append(
            {
                "prompt": "p",
                "target": "t",
                "image": f"images/{_sha(data)}.jpg",
                "image_sha256": _sha(data),
            }
        )
    path = split_dir / "heldout.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split = load_split(path)
    payload = json.dumps(
        [{"prompt": "p", "target": "t", "image_sha256": r["image_sha256"]} for r in rows],
        sort_keys=True,
    )
    assert split.id == hashlib.sha256(payload.encode()).hexdigest()[:16]
    assert split.audio_clips is None and all(e.audio is None for e in split.examples)


def test_a_changed_clip_is_refused_by_the_split(tmp_path):
    path = _split(tmp_path)
    next((path.parent / "audio").iterdir()).write_bytes(b"swapped")
    with pytest.raises(DataError, match="changed after `prepare` wrote the split"):
        _load(path)


def test_unless_asked_for_the_split_reads_no_audio(tmp_path):
    """Its id and examples are a text split's, as before audio rows."""
    path = _split(tmp_path)
    plain = load_split(path)
    assert plain.audio_clips is None and all(e.audio is None for e in plain.examples)
    text = load_split(_split(tmp_path / "text", clips=False))
    assert plain.id == text.id


def test_a_reference_outside_the_family_measures_an_audio_column_as_text(tmp_path):
    reference = tmp_path / "gemma3"
    reference.mkdir()
    (reference / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-3-270m-it", "prompt_mode": "runtime_rendered"}),
        encoding="utf-8",
    )
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    names = [c["name"] for c in result.manifest["checks"]]
    assert AUDIO_CHECK not in names and AUDIO_ATTENTION_CHECK not in names
    assert "audio" not in result.manifest["harness"]
    assert result.status is not Status.FAILED_HARNESS, result.manifest["checks"]


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def test_audio_is_measured_with_what_the_checkpoint_recorded(tmp_path):
    result = run_verify(_request(tmp_path), backends=_pair())
    assert result.status is not Status.FAILED_HARNESS, result.manifest["checks"]
    assert _check(result, AUDIO_CHECK).outcome is Outcome.PASSED
    audio = result.manifest["harness"]["audio"]
    assert audio["clips"] == 12 and audio["distinct"] == 12
    assert audio["template_sha256"] == _sha(TEMPLATE.encode())
    assert audio["audio_backend"] == "cpu"
    assert audio["reference_environment"] == envs.TRAIN_AUDIO.name
    assert "pictures" not in result.manifest["harness"]
    limitations = result.manifest["limitations"]
    assert AUDIO_PREFILL_UNCHECKED in limitations
    assert any("standard library's `wave`" in t and "miniaudio" in t for t in limitations)
    assert any(t.startswith("the audio encoder was given the CPU backend") for t in limitations)


@pytest.mark.parametrize("differ", [0, 1, 5])
def test_the_clips_whose_soft_token_counts_differ_are_counted(tmp_path, differ):
    request = _request(tmp_path, data=_split(tmp_path, differ=differ))
    result = run_verify(request, backends=_pair())
    assert result.manifest["harness"]["audio"]["tokens_differ"] == differ
    said = [
        t
        for t in result.manifest["limitations"]
        if t.startswith("the runtime does not report how many soft tokens")
    ]
    assert len(said) == 1 and f"{differ} of the 12 clips" in said[0]


def test_the_reference_attention_checks_reach_the_manifest(tmp_path):
    attention = {"mask_dtype_after": "torch.bool", "padding": {"padding_drift": 1e-7}}
    result = run_verify(_request(tmp_path), backends=_pair({"audio_attention": attention}))
    assert result.manifest["harness"]["audio"]["reference_attention"] == attention
    assert _check(result, AUDIO_ATTENTION_CHECK).outcome is Outcome.PASSED
    assert result.status is not Status.FAILED_HARNESS


@pytest.mark.parametrize(
    ("attention", "said"),
    [
        (None, "'audio_attention' is None"),
        ({**attention_ok(), "mask_dtype_after": "torch.float32"}, "with a bool attention mask"),
        ({**attention_ok(), "padding": {"padding_drift": 0.04}}, "unmoved by padding"),
        ({**attention_ok(), "padding": None}, "'audio_attention.padding' is None"),
    ],
)
def test_a_reference_that_does_not_show_a_working_mask_fails_the_run(tmp_path, attention, said):
    """What `tune`'s record is held to, the reference's run report is too: a reference whose
    audio tower is not shown to have heard the clips is no reference."""
    result = run_verify(_request(tmp_path), backends=_pair({"audio_attention": attention}))
    assert result.status is Status.FAILED_HARNESS
    failed = _check(result, AUDIO_ATTENTION_CHECK)
    assert failed.outcome is Outcome.FAILED and said in failed.detail
    assert result.manifest["harness"]["audio"]["reference_attention"] == attention


@pytest.mark.parametrize(
    ("kwargs", "check", "said"),
    [
        # Audio rows' targets are strings, so the scorer the rows choose refuses
        # tool-call before the audio checks are reached (`choose_scorer`).
        ({"scorer": "tool-call"}, SCORER_CHECK, "--scorer tool-call"),
        ({"backend": "gpu"}, AUDIO_CHECK, "--backend gpu"),
    ],
)
def test_what_audio_cannot_be_measured_with_is_refused(tmp_path, kwargs, check, said):
    pair = _pair()
    result = run_verify(_request(tmp_path, **kwargs), backends=pair)
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, check)
    assert refused.outcome is Outcome.FAILED and said in refused.detail
    assert pair.candidate.prompts_seen == [] and pair.reference.prompts_seen == []


def test_a_reference_that_records_no_audio_is_refused(tmp_path):
    result = run_verify(_request(tmp_path, reference="google/gemma-4-E2B-it"), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "records no training on audio" in _check(result, AUDIO_CHECK).detail


def test_a_reference_trained_on_pictures_is_refused_for_audio_rows(tmp_path):
    reference = write_checkpoint(tmp_path / "pictures" / "model")
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "records no training on audio" in _check(result, AUDIO_CHECK).detail


def test_an_audio_record_without_the_attention_fix_is_refused(tmp_path):
    reference = _checkpoint(tmp_path, attention={"mask_dtype_after": "torch.float32"})
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "attention" in _check(result, AUDIO_CHECK).detail


def test_a_prerendered_measurement_of_audio_is_refused(tmp_path):
    reference = _checkpoint(tmp_path, mode=None)
    request = _request(tmp_path, reference=reference, prompt_mode=PromptMode.PRERENDERED)
    result = run_verify(request, backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "the prompt mode is prerendered" in _check(result, AUDIO_CHECK).detail


def test_declarations_with_audio_are_refused(tmp_path):
    tools = tmp_path / "tools.json"
    tools.write_text("[]", encoding="utf-8")
    result = run_verify(_request(tmp_path, declarations=tools), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "declarations were given" in _check(result, AUDIO_CHECK).detail


def test_a_processor_file_that_changed_is_refused(tmp_path):
    reference = _checkpoint(tmp_path)
    (reference / "processor_config.json").write_text("{}", encoding="utf-8")
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "processor_config.json hashes to" in _check(result, AUDIO_CHECK).detail


def test_a_template_that_changed_is_refused(tmp_path):
    reference = _checkpoint(tmp_path)
    (reference / TEMPLATE_FILE).write_text("{{ other }}", encoding="utf-8")
    result = run_verify(_request(tmp_path, reference=reference), backends=_pair())
    assert result.status is Status.FAILED_HARNESS
    assert "the template changed after `tune`" in _check(result, AUDIO_CHECK).detail


def test_a_clip_prepare_would_not_have_accepted_is_refused(tmp_path):
    # A split written by hand, its digest right and its clip stereo.
    split = tmp_path / "split"
    clip = write_wav(tmp_path / "staged" / "stereo.wav", channels=2)
    data = clip.read_bytes()
    (split / "audio").mkdir(parents=True)
    (split / "audio" / f"{_sha(data)}.wav").write_bytes(data)
    rows = [
        {
            "prompt": "p",
            "target": "yes",
            "audio": f"audio/{_sha(data)}.wav",
            "audio_sha256": _sha(data),
        }
    ]
    path = split / "heldout.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pair = _pair()
    result = run_verify(_request(tmp_path, data=path), backends=pair)
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, AUDIO_CHECK)
    assert "2 channel(s)" in refused.detail and "`prepare` accepts no such clip" in refused.detail
    assert pair.candidate.prompts_seen == []


def test_a_clip_cut_short_after_its_header_is_refused(tmp_path):
    path = _split(tmp_path, n=12)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    cut = write_wav(tmp_path / "staged" / "cut.wav", seed=40)
    data = cut.read_bytes()[:-1]
    (path.parent / "audio" / f"{_sha(data)}.wav").write_bytes(data)
    rows[4] |= {"audio": f"audio/{_sha(data)}.wav", "audio_sha256": _sha(data)}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pair = _pair()
    result = run_verify(_request(tmp_path, data=path), backends=pair)
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, AUDIO_CHECK)
    assert "declares 16000 samples, 32000 bytes, and holds 31999" in refused.detail
    assert pair.candidate.prompts_seen == []


@pytest.mark.parametrize(
    ("threads", "said"),
    [
        ({"threads": 1}, "it was given the text backend's 1 thread(s)"),
        (None, "it was left at the runtime's default thread count, as the text backend"),
    ],
)
def test_the_audio_encoder_backend_is_said_with_its_threads(tmp_path, threads, said):
    class Threaded(FakeBackend):
        def describe(self) -> dict[str, Any]:
            return super().describe() | {"cpu_threads": threads}

    pair = _pair()
    result = run_verify(
        _request(tmp_path),
        backends=BackendPair(
            candidate=Threaded(
                texts=pair.candidate.texts,
                prompt_mode=PromptMode.RUNTIME_RENDERED,
                decode_enforced=False,
            ),
            reference=pair.reference,
        ),
    )
    (note,) = [
        t
        for t in result.manifest["limitations"]
        if t.startswith("the audio encoder was given the CPU backend")
    ]
    assert note == AUDIO_ENCODER_CPU.format(threads=said)


def test_rows_with_audio_are_refused_on_the_npu(tmp_path):
    from test_llm_npu_verify import _verify

    result = _verify(tmp_path, data=_split(tmp_path, n=1), reference=_checkpoint(tmp_path))
    assert result.status is Status.FAILED_HARNESS
    assert next(c["detail"] for c in result.manifest["checks"] if c["name"] == "candidate") == (
        NPU_AUDIO
    )


def test_a_picture_measurement_has_no_audio_section(tmp_path):
    from test_llm_images_verify import _pair as picture_pair
    from test_llm_images_verify import _request as picture_request

    result = run_verify(picture_request(tmp_path), backends=picture_pair())
    assert "audio" not in result.manifest["harness"]
    assert not any(c["name"] == AUDIO_CHECK for c in result.manifest["checks"])


def _inputs() -> AudioInputs:
    return AudioInputs(
        clips=({"path": "/a/0.wav", "sha256": "a" * 64},),
        template=TEMPLATE,
        template_sha256=_sha(TEMPLATE.encode()),
        tokens_differ=0,
    )


def test_the_real_backends_are_given_the_clips(tmp_path):
    request = _request(tmp_path, prompt_mode=PromptMode.RUNTIME_RENDERED)
    audio = _inputs()
    pair = build_backends(request, None, audio=audio)
    assert isinstance(pair.candidate, LiteRtLmBackend)
    assert pair.candidate.audio == audio.clips and pair.candidate.images is None
    assert isinstance(pair.reference, HuggingFaceBackend)
    assert pair.reference.env is envs.TRAIN_AUDIO
    assert pair.reference.audio == audio.clips and pair.reference.images is None
    assert pair.reference.template == TEMPLATE
    assert isinstance(pair.rendering, RenderingProbe)
    assert pair.rendering.audio == audio.clips and pair.rendering.images is None
    assert pair.rendering.template == TEMPLATE
    assert pair.rendering.reference_env is envs.TRAIN_AUDIO
    # And a text measurement is built as it was.
    text = build_backends(request)
    assert text.reference.env is envs.TRAIN and text.candidate.audio is None
    assert text.rendering.audio is None and text.reference.audio is None


def test_run_verify_builds_its_backends_with_the_clips(tmp_path, monkeypatch):
    from litetune import verify as verify_module

    built: list[Any] = []

    def recorder(request, declarations=None, pictures=None, audio=None):
        built.append((pictures, audio))
        return _pair()

    monkeypatch.setattr(verify_module, "build_backends", recorder)
    run_verify(_request(tmp_path))
    ((pictures, audio),) = built
    assert pictures is None
    assert isinstance(audio, AudioInputs) and len(audio.clips) == 12
    assert audio.template == TEMPLATE
    assert all(Path(c["path"]).is_file() for c in audio.clips)


# ---------------------------------------------------------------------------
# The backends' specs
# ---------------------------------------------------------------------------


class SpecEnv:
    """Records the spec a backend wrote and answers with a failed run."""

    name = "fake"
    requirements: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.specs: list[dict] = []

    def system_requirements_on(self) -> tuple[str, ...]:
        return ()

    def run(self, argv, timeout=None, env=None):
        self.specs.append(json.loads(Path(argv[2]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(argv, 1, "", "boom")


CLIPS = ({"path": "/a/0.wav", "sha256": "a" * 64}, {"path": "/a/1.wav", "sha256": "b" * 64})


def test_the_candidate_is_sent_each_clip_on_a_cpu_audio_backend():
    env = SpecEnv()
    backend = LiteRtLmBackend(
        model=Path("m.litertlm"),
        env=env,
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        audio=CLIPS,
    )
    backend.generate(["one", "two"])
    (spec,) = env.specs
    assert spec["audio"] == list(CLIPS)
    assert spec["audio_backend"] == "cpu"
    assert "images" not in spec and "vision_backend" not in spec
    assert spec["greedy_sampler"] == {"top_k": 1, "top_p": 1.0, "temperature": 1.0, "seed": 0}
    described = backend.describe()
    assert described["audio_clips"] == 2 and described["audio_backend"] is None


def test_a_text_candidate_describes_no_audio():
    env = SpecEnv()
    backend = LiteRtLmBackend(model=Path("m"), env=env, auto_provision=False)
    backend.generate(["one"])
    assert "audio" not in env.specs[0] and "audio_backend" not in env.specs[0]
    assert "audio_clips" not in backend.describe() and "audio_backend" not in backend.describe()


def test_a_candidate_given_the_wrong_number_of_clips_runs_nothing():
    env = SpecEnv()
    backend = LiteRtLmBackend(model=Path("m"), env=env, auto_provision=False, audio=CLIPS[:1])
    generations = backend.generate(["one", "two"])
    assert env.specs == []
    assert all("1 audio clips were given for 2 prompts" in g.harness_error for g in generations)


def test_a_gpu_candidate_with_clips_runs_nothing():
    env = SpecEnv()
    backend = LiteRtLmBackend(
        model=Path("m"),
        env=env,
        auto_provision=False,
        backend_flag="gpu",
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        audio=CLIPS,
    )
    generations = backend.generate(["one", "two"])
    assert env.specs == []
    assert all("CPU" in g.harness_error for g in generations)


def test_a_candidate_not_runtime_rendered_runs_no_clip():
    """A session takes text alone: the clips would be dropped and the text scored."""
    env = SpecEnv()
    backend = LiteRtLmBackend(
        model=Path("m"),
        env=env,
        auto_provision=False,
        declared_prompt_mode=PromptMode.PRERENDERED,
        audio=CLIPS,
    )
    generations = backend.generate(["one", "two"])
    assert env.specs == []
    assert all("the prompt mode is prerendered" in g.harness_error for g in generations)


def test_the_driver_refuses_a_clip_outside_the_runtime_rendered_mode(tmp_path):
    class Engine:
        def create_session(self, **kwargs: Any) -> Any:
            pytest.fail("a session would drop the clip")

    with (tmp_path / "rows.jsonl").open("w", encoding="utf-8") as sink:
        with pytest.raises(ValueError, match="prompt 0 carries an audio clip"):
            _litertlm_script()["score_one"](
                Engine(), False, 0, "q", sink, None, None, {"path": "x", "sha256": "0" * 64}
            )


def test_the_reference_is_given_the_clips_and_the_template(monkeypatch):
    env = SpecEnv()
    monkeypatch.setattr(HuggingFaceBackend, "_ensure_env", lambda self, events: None)
    backend = HuggingFaceBackend(
        model="m",
        env=env,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        audio=CLIPS,
        template=TEMPLATE,
    )
    backend.generate(["one", "two"])
    (spec,) = env.specs
    assert spec["audio"] == list(CLIPS)
    assert spec["template"] == TEMPLATE
    assert spec["audio_token"] == llm_audio.AUDIO_TOKEN
    assert spec["max_audio_tokens"] == llm_audio.MAX_AUDIO_TOKENS
    assert "images" not in spec and "vision_tokens" not in spec
    described = backend.describe()
    assert described["audio_clips"] == 2
    assert described["template_sha256"] == _sha(TEMPLATE.encode())
    assert described["audio_attention"] is None


def test_a_text_reference_describes_no_audio(monkeypatch):
    env = SpecEnv()
    monkeypatch.setattr(HuggingFaceBackend, "_ensure_env", lambda self, events: None)
    backend = HuggingFaceBackend(model="m", env=env)
    backend.generate(["one"])
    assert "audio" not in env.specs[0]
    assert "audio_clips" not in backend.describe()
    assert "audio_attention" not in backend.describe()


@pytest.mark.parametrize("kwargs", [{"audio": CLIPS[:1]}, {"template": None}])
def test_a_reference_missing_what_audio_needs_runs_nothing(monkeypatch, kwargs):
    env = SpecEnv()
    monkeypatch.setattr(HuggingFaceBackend, "_ensure_env", lambda self, events: None)
    params = {"audio": CLIPS, "template": TEMPLATE} | kwargs
    generations = HuggingFaceBackend(model="m", env=env, **params).generate(["one", "two"])
    assert env.specs == []
    assert all(g.harness_error and "needs its own" in g.harness_error for g in generations)


def test_the_reference_reads_the_attention_checks_from_its_run_report():
    backend = HuggingFaceBackend(model="m", audio=CLIPS, template=TEMPLATE)
    attention = {"mask_dtype_after": "torch.bool", "padding": {"padding_drift": 0.0}}
    backend._take_run_report({"device": "cpu", "audio_attention": attention})
    assert backend.describe()["audio_attention"] == attention
    backend._take_run_report({"device": "cpu"})
    assert backend.describe()["audio_attention"] is None


# ---------------------------------------------------------------------------
# The candidate's driver script
# ---------------------------------------------------------------------------


def test_the_runtime_is_sent_the_apps_audio_message(tmp_path):
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"wav bytes")
    message = _litertlm_script()["audio_message"](
        "which word", {"path": str(clip), "sha256": _sha(b"wav bytes")}
    )
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "which word"},
            {"type": "audio", "blob": base64.b64encode(b"wav bytes").decode("ascii")},
        ],
    }
    with pytest.raises(ValueError, match="is not the one the split names"):
        _litertlm_script()["audio_message"]("q", {"path": str(clip), "sha256": "0" * 64})


class _Conversation:
    def __init__(self, sent: list[Any]):
        self.sent = sent

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def send_message_async(self, message):
        self.sent.append(message)
        return iter([{"content": [{"type": "text", "text": "yes"}]}])


def test_a_row_with_a_clip_goes_to_the_conversation_as_that_message(tmp_path, monkeypatch):
    lm = types.ModuleType("litert_lm")
    lm.SamplerConfig = lambda **settings: ("sampler", settings)
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    samplers: list[Any] = []
    sent: list[Any] = []
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"wav bytes")

    class Engine:
        def create_conversation(self, sampler_config=None):
            samplers.append(sampler_config)
            return _Conversation(sent)

    out = tmp_path / "rows.jsonl"
    with out.open("w", encoding="utf-8") as sink:
        _litertlm_script()["score_one"](
            Engine(),
            True,
            0,
            "q",
            sink,
            None,
            {"top_k": 1},
            {"path": str(clip), "sha256": _sha(b"wav bytes")},
        )
    assert samplers == [("sampler", {"top_k": 1})]
    assert [part["type"] for part in sent[0]["content"]] == ["text", "audio"]
    assert json.loads(out.read_text()) == {"index": 0, "text": "yes"}


def test_the_engine_gets_an_audio_backend_only_for_clips(monkeypatch):
    interfaces = types.ModuleType("litert_lm.interfaces")
    interfaces.CPU = lambda thread_count=None: ("CPU", thread_count)
    interfaces.GPU = lambda: ("GPU",)
    package = types.ModuleType("litert_lm")
    package.interfaces = interfaces
    monkeypatch.setitem(sys.modules, "litert_lm", package)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", interfaces)
    kwargs = _litertlm_script()["engine_kwargs"]
    given = kwargs({"backend": "cpu", "thread_count": 1, "audio_backend": "cpu"})
    # The thread count the text backend gets, as the spike's driver gave both.
    assert given["audio_backend"] == ("CPU", 1)
    assert "vision_backend" not in given
    assert "audio_backend" not in kwargs({"backend": "cpu"})
    assert "audio_backend" not in kwargs({"backend": "cpu", "vision_backend": "cpu"})


def test_the_driver_main_sends_each_clip_and_reports_the_audio_backend(tmp_path, monkeypatch):
    sent: list[Any] = []
    built: list[dict] = []

    class Engine:
        def __init__(self, model, **kwargs):
            built.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def create_conversation(self, sampler_config=None):
            return _Conversation(sent)

    lm = types.ModuleType("litert_lm")
    lm.Engine = Engine
    lm.SamplerConfig = lambda **settings: ("sampler", settings)
    interfaces = types.ModuleType("litert_lm.interfaces")
    interfaces.CPU = lambda thread_count=None: ("CPU", thread_count)
    interfaces.GPU = lambda: ("GPU",)
    lm.interfaces = interfaces
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", interfaces)
    namespace: dict[str, Any] = {"__name__": "driver"}
    exec(compile(_LITERTLM_GENERATE_SCRIPT, "driver", "exec"), namespace)  # noqa: S102
    namespace["bundle_sampler"] = lambda path: {"type": "TOP_P", "k": 64}
    namespace["bundle_vision_constraints"] = lambda path: pytest.fail("not for audio")
    namespace["run_report"] = lambda spec, at, after: {}
    namespace["device_report"] = lambda: {}
    clips = []
    for i in range(2):
        clip = tmp_path / f"{i}.wav"
        clip.write_bytes(f"clip {i}".encode())
        clips.append({"path": str(clip), "sha256": _sha(f"clip {i}".encode())})
    spec = tmp_path / "spec.json"
    report = tmp_path / "report.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "prompts": ["a", "b"],
                "runtime_rendered": True,
                "cache_dir": "",
                "backend": "cpu",
                "audio": clips,
                "audio_backend": "cpu",
                "greedy_sampler": {"top_k": 1},
                "out": str(tmp_path / "out.jsonl"),
                "report": str(report),
            }
        ),
        encoding="utf-8",
    )
    namespace["main"](str(spec))
    assert built[0]["audio_backend"] == ("CPU", None) and "vision_backend" not in built[0]
    assert [m["content"][1]["blob"] for m in sent] == [
        base64.b64encode(f"clip {i}".encode()).decode("ascii") for i in range(2)
    ]
    written = json.loads(report.read_text())
    assert written["audio_backend"] == "cpu"
    assert written["sampler_sent"] == {"top_k": 1}
    assert "vision_backend" not in written


# ---------------------------------------------------------------------------
# The reference's script
# ---------------------------------------------------------------------------


def _hf_namespace() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "hf_script"}
    exec(compile(_HF_GENERATE_SCRIPT, "hf", "exec"), namespace)  # noqa: S102
    return namespace


def test_the_reference_script_carries_the_audio_attention_source():
    namespace = _hf_namespace()
    assert callable(namespace["fix_audio_attention"])
    assert callable(namespace["check_audio_padding"])
    assert namespace["AUDIO_PADDING_TOLERANCE"] == llm_audio.AUDIO_PADDING_TOLERANCE


def test_the_reference_renders_a_clip_row_text_then_audio_with_the_bundle_template(tmp_path):
    calls: list[dict] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append({"messages": messages, **kwargs})
            return "<bos>rendered"

    class Processor:
        def __call__(self, **kwargs):
            calls.append({"processor": kwargs})
            return {"input_ids": [[2, 3]]}

    clip = tmp_path / "a.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        values = (0, 16384, -32768) + (0,) * 197
        w.writeframes(b"".join(v.to_bytes(2, "little", signed=True) for v in values))
    data = clip.read_bytes()
    _hf_namespace()["audio_inputs"](
        Tokenizer(), Processor(), "q", {"path": str(clip), "sha256": _sha(data)}, TEMPLATE
    )
    assert calls[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "audio"}]}
    ]
    assert calls[0]["chat_template"] == TEMPLATE
    assert calls[0]["add_generation_prompt"] is True and calls[0]["tokenize"] is False
    given = calls[1]["processor"]
    assert given["text"] == "<bos>rendered" and given["add_special_tokens"] is False
    (samples,) = given["audio"]
    assert str(samples.dtype) == "float32"
    assert samples.tolist() == [0.0, 0.5, -1.0] + [0.0] * 197
    with pytest.raises(ValueError, match="not the 0{64} the split names"):
        _hf_namespace()["audio_inputs"](
            Tokenizer(), Processor(), "q", {"path": str(clip), "sha256": "0" * 64}, TEMPLATE
        )


def test_the_reference_refuses_a_clip_of_another_format(tmp_path):
    clip = write_wav(tmp_path / "a.wav", samples=400, rate=8_000)
    data = clip.read_bytes()
    with pytest.raises(ValueError, match="8000 Hz"):
        _hf_namespace()["audio_inputs"](
            None, None, "q", {"path": str(clip), "sha256": _sha(data)}, TEMPLATE
        )


def _run_reference_main(tmp_path, monkeypatch, *, tower=True, soft_tokens=25):
    from test_evaluate import FakeGenerationConfig

    seen: dict[str, Any] = {"order": [], "generate": [], "processor": []}
    audio_id = 258881

    class Features:
        def __init__(self, dtype="bfloat16"):
            self.dtype = dtype

        def to(self, dtype):
            return Features(dtype)

    class Ids(list):
        @property
        def shape(self):
            return (1, len(self[0]))

    class Row(list):
        def tolist(self):
            return list(self)

    class Encoding(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, **kwargs):
            seen["template"] = kwargs.get("chat_template")
            seen["messages"] = messages
            return "<bos>rendered"

        def convert_tokens_to_ids(self, token):
            seen["audio_token"] = token
            return audio_id

        def decode(self, ids, skip_special_tokens=False):
            return "yes<turn|>"

    class Processor:
        def __init__(self):
            self.tokenizer = Tokenizer()

        def __call__(self, **kwargs):
            seen["processor"].append(kwargs)
            ids = Ids([Row([2] + [audio_id] * soft_tokens + [3])])
            return Encoding(input_ids=ids, input_features=Features(), input_features_mask="mask")

    class Model:
        def __init__(self):
            self.generation_config = FakeGenerationConfig()
            self.model = types.SimpleNamespace(audio_tower=object() if tower else None)

        def eval(self):
            return self

        def to(self, device):
            seen["order"].append("to")
            return self

        def generate(self, generation_config=None, **kwargs):
            seen["generate"].append(getattr(kwargs.get("input_features"), "dtype", None))
            return [[2, 3, 9]]

    torch = types.ModuleType("torch")
    torch.float32 = "float32"
    torch.no_grad = contextlib.nullcontext
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda model, **kw: (seen["order"].append("load"), Model())[1]
    )
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda model: (_ for _ in ()).throw(AssertionError("not for audio"))
    )
    transformers.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda model: Processor())
    for name, module in (("torch", torch), ("transformers", transformers)):
        monkeypatch.setitem(sys.modules, name, module)
    clip = write_wav(tmp_path / "a.wav", samples=1_600)
    spec = tmp_path / "spec.json"
    out = tmp_path / "out.jsonl"
    run = tmp_path / "run.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "prompts": ["q"],
                "max_tokens": 8,
                "runtime_rendered": True,
                "attn_implementation": "eager",
                "device": "cpu",
                "audio": [{"path": str(clip), "sha256": _sha(clip.read_bytes())}],
                "template": TEMPLATE,
                "audio_token": llm_audio.AUDIO_TOKEN,
                "max_audio_tokens": llm_audio.MAX_AUDIO_TOKENS,
                "out": str(out),
                "run_report": str(run),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["generate.py", str(spec)])
    namespace = _hf_namespace()

    def fix(model, torch_module):
        seen["order"].append("fix")
        if model.model.audio_tower is None:
            raise ValueError("Model has no audio tower")
        return {"mask_dtype_after": "torch.bool"}

    def padding(model, features, mask, torch_module):
        seen["order"].append(("padding", features.dtype, mask))
        return {"padding_drift": 0.0}

    namespace["fix_audio_attention"] = fix
    namespace["check_audio_padding"] = padding
    return namespace, seen, out, run


def test_the_reference_main_fixes_and_checks_the_audio_attention_then_generates(
    tmp_path, monkeypatch
):
    namespace, seen, out, run = _run_reference_main(tmp_path, monkeypatch)
    assert namespace["main"]() == 0
    assert seen["order"][:2] == ["load", "fix"]
    assert seen["order"][-1] == ("padding", "bfloat16", "mask")
    assert seen["template"] == TEMPLATE
    assert seen["messages"][0]["content"][0] == {"type": "text", "text": "q"}
    assert seen["audio_token"] == llm_audio.AUDIO_TOKEN
    assert seen["generate"] == ["float32"]
    report = json.loads(run.read_text())
    assert report["audio_attention"] == {
        "mask_dtype_after": "torch.bool",
        "padding": {"padding_drift": 0.0},
    }
    assert report["audio_soft_tokens"] == [25]
    assert json.loads(out.read_text()) == {"index": 0, "text": "yes<turn|>"}


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"tower": False}, "no audio tower"),
        ({"soft_tokens": 0}, "0 audio soft tokens"),
        ({"soft_tokens": llm_audio.MAX_AUDIO_TOKENS + 1}, "205 audio soft tokens"),
    ],
)
def test_the_reference_main_refuses_what_would_not_hear_the_clip(
    tmp_path, monkeypatch, kwargs, said
):
    namespace, _, out, _ = _run_reference_main(tmp_path, monkeypatch, **kwargs)
    with pytest.raises(ValueError, match=said):
        namespace["main"]()


def test_the_reference_main_takes_the_largest_clip_the_encoder_takes(tmp_path, monkeypatch):
    namespace, _, _, run = _run_reference_main(
        tmp_path, monkeypatch, soft_tokens=llm_audio.MAX_AUDIO_TOKENS
    )
    assert namespace["main"]() == 0
    assert json.loads(run.read_text())["audio_soft_tokens"] == [llm_audio.MAX_AUDIO_TOKENS]


# ---------------------------------------------------------------------------
# The rendering check
# ---------------------------------------------------------------------------


def test_a_bundle_without_an_audio_encoder_fails_the_rendering_check():
    sections = ("vision_encoder", "embedder", "prefill_decode")
    check = RenderingComparison(compared=0, audio_sections=sections).check()
    assert check.name == RENDERING_CHECK and check.outcome is Outcome.FAILED
    assert "the bundle has no audio encoder" in check.detail
    assert "vision_encoder, embedder, prefill_decode" in check.detail


@pytest.mark.parametrize("dropped", llm_audio.AUDIO_SECTIONS)
def test_a_bundle_missing_any_audio_section_fails_the_rendering_check(dropped):
    sections = tuple(s for s in llm_audio.AUDIO_SECTIONS if s != dropped) + ("prefill_decode",)
    check = RenderingComparison(compared=3, audio_sections=sections).check()
    assert check.outcome is Outcome.FAILED
    assert f"carries no {dropped} " in check.detail


@pytest.mark.parametrize("dropped", llm_audio.AUDIO_SECTIONS)
def test_the_probe_stops_at_a_bundle_missing_any_audio_section(dropped):
    sections = [s for s in llm_audio.AUDIO_SECTIONS if s != dropped]
    runtime = ScriptEnv("runtime", [], sections)
    reference = ScriptEnv("reference", [])
    comparison = _probe(runtime, reference, audio=CLIPS[:1], template=TEMPLATE).observe(["q"])
    assert comparison.check().outcome is Outcome.FAILED
    assert reference.specs == []
    assert runtime.specs[0]["audio_sections"] == list(llm_audio.AUDIO_SECTIONS)


def test_a_bundle_with_one_is_judged_on_its_ids():
    sections = tuple(llm_audio.AUDIO_SECTIONS)
    check = RenderingComparison(compared=3, audio_sections=sections).check()
    assert check.outcome is Outcome.PASSED
    assert RenderingComparison(compared=3, audio_sections=sections).as_dict()[
        "audio_sections"
    ] == list(sections)
    # A text or picture comparison says what it always said.
    assert "audio_sections" not in RenderingComparison(compared=3).as_dict()


class ScriptEnv:
    """Runs a rendering script's spec through a canned answer, per environment."""

    def __init__(self, name: str, rows: list[dict], sections: list[str] | None = None):
        self.name = name
        self.rows = rows
        self.sections = sections
        self.specs: list[dict] = []

    def provision(self, events=None):
        return None

    def run(self, argv, timeout=None):
        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        Path(spec["out"]).write_text(json.dumps(self.rows), encoding="utf-8")
        if "sections_out" in spec and self.sections is not None:
            Path(spec["sections_out"]).write_text(json.dumps(self.sections), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")


def _probe(runtime: ScriptEnv, reference: ScriptEnv, **kwargs) -> RenderingProbe:
    return RenderingProbe(
        model=Path("m.litertlm"),
        reference="ref",
        runtime_env=runtime,  # type: ignore[arg-type]
        reference_env=reference,  # type: ignore[arg-type]
        **kwargs,
    )


def test_the_probe_renders_clips_without_a_prefill_count_and_with_the_template():
    rows = [{"index": 0, "rendered": "r", "ids": [2, 9]}]
    runtime = ScriptEnv("runtime", rows, list(llm_audio.AUDIO_SECTIONS))
    reference = ScriptEnv("reference", rows)
    comparison = _probe(runtime, reference, audio=CLIPS[:1], template=TEMPLATE).observe(["q"])
    assert comparison.check().outcome is Outcome.PASSED
    assert runtime.specs[0]["audio"] == list(CLIPS[:1]) and "images" not in runtime.specs[0]
    assert runtime.specs[0]["prefill_sample"] == 0
    assert "sections_out" in runtime.specs[0]
    assert reference.specs[0]["template"] == TEMPLATE
    assert reference.specs[0]["media"] == "audio"
    assert comparison.audio_sections == tuple(llm_audio.AUDIO_SECTIONS)
    assert comparison.vision_sections is None


def test_the_probe_stops_at_a_bundle_without_an_audio_encoder():
    runtime = ScriptEnv("runtime", [], ["vision_encoder", "prefill_decode"])
    reference = ScriptEnv("reference", [])
    comparison = _probe(runtime, reference, audio=CLIPS[:1], template=TEMPLATE).observe(["q"])
    assert comparison.check().outcome is Outcome.FAILED
    assert reference.specs == []


def test_a_picture_probe_names_no_media():
    rows = [{"index": 0, "rendered": "r", "ids": [2, 9]}]
    runtime = ScriptEnv("runtime", rows, ["vision_encoder"])
    reference = ScriptEnv("reference", rows)
    pictures = ({"path": "/p/a.jpg", "sha256": "a" * 64},)
    comparison = _probe(runtime, reference, images=pictures, template=TEMPLATE).observe(["q"])
    assert "media" not in reference.specs[0] and "audio" not in runtime.specs[0]
    assert comparison.audio_sections is None


def _render_namespace(monkeypatch, built: list[dict], rendered: list[Any], answer: str):
    class Conversation:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def render_message_to_string(self, message):
            rendered.append(message)
            return answer

    class Engine:
        bos_token_id = 2

        def __init__(self, model, **kwargs):
            built.append(kwargs)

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
    namespace: dict[str, Any] = {"__name__": "render_script"}
    exec(compile(_RUNTIME_SCRIPT, "render", "exec"), namespace)  # noqa: S102
    return namespace


def _render_spec(tmp_path: Path, clip: Path, **extra: Any) -> Path:
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "prompts": ["q"],
                "prefill_sample": 0,
                "audio": [{"path": str(clip), "sha256": _sha(clip.read_bytes())}],
                "audio_sections": list(llm_audio.AUDIO_SECTIONS),
                "sections_out": str(tmp_path / "sections.json"),
                "out": str(tmp_path / "rows.json"),
                **extra,
            }
        ),
        encoding="utf-8",
    )
    return spec


def test_the_rendering_main_renders_the_audio_message_on_an_audio_engine(tmp_path, monkeypatch):
    built: list[dict] = []
    rendered: list[Any] = []
    namespace = _render_namespace(
        monkeypatch, built, rendered, "<|turn>user\nq<|audio|><turn|>\n<|turn>model\n"
    )
    namespace["section_types"] = lambda path: list(llm_audio.AUDIO_SECTIONS)
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"wav")
    spec = _render_spec(tmp_path, clip, thread_count=1)
    monkeypatch.setattr(sys, "argv", ["render", str(spec)])
    assert namespace["main"]() == 0
    assert built[0]["audio_backend"] == ("cpu", {"thread_count": 1})
    assert "vision_backend" not in built[0]
    assert rendered[0]["content"][0] == {"type": "text", "text": "q"}
    assert rendered[0]["content"][1]["type"] == "audio"
    assert json.loads((tmp_path / "sections.json").read_text()) == list(llm_audio.AUDIO_SECTIONS)
    with pytest.raises(ValueError, match="is not the one the split names"):
        namespace["audio_message"]("q", {"path": str(clip), "sha256": "0" * 64})


def test_the_rendering_main_reads_the_sections_before_any_audio_engine(tmp_path, monkeypatch):
    built: list[dict] = []
    namespace = _render_namespace(monkeypatch, built, [], "")
    # A bundle with a vision encoder and no audio one is not sent a clip.
    namespace["section_types"] = lambda path: ["vision_encoder", "prefill_decode"]
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"wav")
    monkeypatch.setattr(sys, "argv", ["render", str(_render_spec(tmp_path, clip))])
    assert namespace["main"]() == 0
    assert built == []
    assert json.loads((tmp_path / "rows.json").read_text()) == []


@pytest.mark.parametrize("dropped", llm_audio.AUDIO_SECTIONS)
def test_the_rendering_main_opens_no_audio_engine_on_a_bundle_missing_any_audio_section(
    tmp_path, monkeypatch, dropped
):
    built: list[dict] = []
    namespace = _render_namespace(monkeypatch, built, [], "")
    sections = [s for s in llm_audio.AUDIO_SECTIONS if s != dropped] + ["prefill_decode"]
    namespace["section_types"] = lambda path: sections
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"wav")
    monkeypatch.setattr(sys, "argv", ["render", str(_render_spec(tmp_path, clip))])
    assert namespace["main"]() == 0
    assert built == []
    assert json.loads((tmp_path / "rows.json").read_text()) == []


def test_the_reference_rendering_script_puts_the_audio_after_the_text(tmp_path, monkeypatch):
    seen: list[dict] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            seen.append({"messages": messages, **kwargs})
            return "<bos>x"

        def __call__(self, text, add_special_tokens=True):
            seen.append({"add_special_tokens": add_special_tokens})
            return {"input_ids": [2, 7]}

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda m: Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    namespace: dict[str, Any] = {"__name__": "reference_script"}
    exec(compile(_REFERENCE_SCRIPT, "reference", "exec"), namespace)  # noqa: S102
    spec = tmp_path / "spec.json"
    out = tmp_path / "rows.json"
    spec.write_text(
        json.dumps(
            {"model": "m", "prompts": ["q"], "template": TEMPLATE, "media": "audio",
             "out": str(out)}
        ),
        encoding="utf-8",
    )  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["reference", str(spec)])
    assert namespace["main"]() == 0
    assert seen[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "audio"}]}
    ]
    assert seen[0]["chat_template"] == TEMPLATE
    assert seen[1] == {"add_special_tokens": False}


# ---------------------------------------------------------------------------
# --dump-rows
# ---------------------------------------------------------------------------


def test_a_row_with_a_clip_names_it_as_the_split_does(tmp_path):
    clip = MediaRef(relative="audio/0.wav", sha256="ab" * 32, file=tmp_path / "0.wav", kind="audio")
    examples = [Example(index=0, prompt="which word", target="yes", audio=clip)]
    metrics = score_exact_text(["yes"], ["yes"])
    (row,) = verify_rows.text_rows(examples, ["yes"], ["yes"], ["no"], ["no"], metrics, metrics)
    assert (row["audio"], row["audio_sha256"]) == ("audio/0.wav", "ab" * 32)
    assert "image" not in row
    assert str(tmp_path) not in json.dumps(row)


# ---------------------------------------------------------------------------
# The device runner
# ---------------------------------------------------------------------------


def test_the_device_runner_refuses_a_kind_it_does_not_embed(tmp_path):
    from npu_fakes import runner_namespace

    namespace = runner_namespace()
    with pytest.raises(namespace["Refused"], match="'audio'"):
        namespace["run"]({"kind": "audio", "backend": "cpu"}, None, str(tmp_path), {})


def test_the_npu_backend_help_says_audio_clips_are_not_measured_there():
    from litetune.cli import build_parser

    parser = build_parser()
    verify_parser = next(
        action.choices["verify"]
        for action in parser._actions
        if isinstance(getattr(action, "choices", None), dict) and "verify" in action.choices
    )
    (backend,) = [a for a in verify_parser._actions if "--backend" in a.option_strings]
    assert backend.help is not None
    help_text = " ".join(backend.help.split())
    assert "no decision checkpoint, pictures, audio clips or LoRA file" in help_text


def test_audio_rows_without_a_target_are_unmeasured_never_verified(tmp_path):
    """As for text rows (`test_verify.test_without_labels_quality_is_unmeasured_never_verified`):
    a split whose rows give a 'completion' and no 'target' scores nothing, and says so."""
    data = _split(tmp_path)
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    data.write_text(
        "".join(
            json.dumps({k: v for k, v in r.items() if k != "target"} | {"completion": r["target"]})
            + "\n"
            for r in rows
        ),
        encoding="utf-8",
    )
    result = run_verify(_request(tmp_path, data=data), backends=_pair())
    assert result.status is Status.UNMEASURED
    assert result.exit_code != 0
    assert result.manifest["quality"]["available"] is False
    assert "not the same as verified" in result.manifest["quality"]["reason"]
    assert result.manifest["attribution"]["conversion_cost"]["available"] is False


def test_audio_rows_with_a_target_are_scored(tmp_path):
    result = run_verify(_request(tmp_path), backends=_pair())
    assert result.manifest["quality"]["available"] is True
    assert result.manifest["attribution"]["conversion_cost"]["available"] is True


def _rewrite_targets(path: Path, target: Any) -> Path:
    """Every row's target rewritten: by `target(old)`, or removed when `target` is None."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if target is None:
            row.pop("target", None)
        else:
            row["target"] = target(row["target"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_audio_rows_whose_targets_are_calls_are_refused_without_a_flag(tmp_path):
    path = _rewrite_targets(_split(tmp_path), lambda word: {"name": "hear", "args": {"word": word}})
    pair = _pair()
    result = run_verify(_request(tmp_path, scorer=None, data=path), backends=pair)
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED and "their targets are calls" in refused.detail
    assert pair.candidate.prompts_seen == [] and pair.reference.prompts_seen == []


def test_tool_call_asked_on_audio_rows_with_no_target_names_the_flag(tmp_path):
    path = _rewrite_targets(_split(tmp_path), None)
    pair = _pair()
    result = run_verify(_request(tmp_path, scorer="tool-call", data=path), backends=pair)
    assert result.status is Status.FAILED_HARNESS
    refused = _check(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert "--scorer tool-call was asked" in refused.detail and "drop --scorer" in refused.detail
    assert "their targets are calls" not in refused.detail
    assert pair.candidate.prompts_seen == [] and pair.reference.prompts_seen == []


def test_audio_rows_with_string_targets_choose_exact_text_without_a_flag(tmp_path):
    from litetune.verify import BY_STRINGS

    result = run_verify(_request(tmp_path, scorer=None), backends=_pair())
    assert result.status is not Status.FAILED_HARNESS, result.manifest["checks"]
    assert result.manifest["scorer"]["name"] == "exact-text"
    assert result.manifest["scorer"]["chosen_by"] == BY_STRINGS
