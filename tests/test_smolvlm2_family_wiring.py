"""The callers that hand SmolVLM2's family to what reads its turn opening and its terminator:
`prepare`, `tune` and `verify`. A Qwen or other ChatML model is read as before
(`test_smolvlm2.test_tune_and_prepare_read_smolvlm2s_turn_opening_for_it_only` pins the
functions; these pin the calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend
from test_embedding_prepare_images import FakeImageInspector, _fake_image, _rows_file
from test_smolvlm2 import (  # noqa: F401 -- the fixtures are used by name
    CHECKPOINT_TEMPLATE,
    SMOL,
    _checkpoint,
    _Counter,
    _export_request,
    _refused,
    trainer,
    vision_bundle,
)

from litetune.checks import Outcome
from litetune.prepare import PrepareError, PrepareRequest, prepare
from litetune.prompt_mode import PromptMode
from litetune.tune import TuneRequest, run_tune
from litetune.verify import BackendPair, VerifyRequest, run_verify

QWEN = "Qwen/Qwen3-0.6B"
OPENED = "<|im_start|>User: is it ripe?<end_of_utterance>\nAssistant:"


# ---------------------------------------------------------------------------
# C2-5: prepare compares a row's two answers as verify scores the family named
# ---------------------------------------------------------------------------


def _answers(tmp_path: Path, completion: str) -> Path:
    rows = [
        {"prompt": f"is {i} ripe?", "target": "yes", "completion": completion} for i in range(8)
    ]
    return _rows_file(tmp_path, rows)


def test_prepare_takes_smolvlm2s_end_of_utterance_after_the_target(tmp_path):
    request = PrepareRequest(
        data=_answers(tmp_path, "yes<end_of_utterance>"),
        output_dir=tmp_path / "split",
        context_length=4096,
        base_model=SMOL,
    )
    assert prepare(request).outcome is not Outcome.FAILED


@pytest.mark.parametrize("base", [QWEN, None])
def test_prepare_refuses_the_same_pair_for_another_family(tmp_path, base):
    request = PrepareRequest(
        data=_answers(tmp_path, "yes<end_of_utterance>"),
        output_dir=tmp_path / "split",
        context_length=4096,
        base_model=base,
    )
    with pytest.raises(PrepareError, match="is not the 'target'"):
        prepare(request)


# ---------------------------------------------------------------------------
# M4: prepare reads SmolVLM2's turn opening for --base-model SmolVLM2
# ---------------------------------------------------------------------------


def test_prepare_refuses_a_smolvlm2_split_that_mixes_its_openings_with_bare_prompts(tmp_path):
    rows = [{"prompt": OPENED if i % 2 else "is it ripe?", "completion": "yes"} for i in range(8)]
    data = _rows_file(tmp_path, rows)
    with pytest.raises(PrepareError, match="--prompt-mode"):
        prepare(PrepareRequest(data, tmp_path / "s", 4096, base_model=SMOL))
    # A Qwen split with the same text reads every prompt as bare.
    assert (
        prepare(PrepareRequest(data, tmp_path / "q", 4096, base_model=QWEN)).outcome
        is not Outcome.FAILED
    )


def test_prepare_refuses_picture_rows_whose_prompts_carry_smolvlm2s_openings(tmp_path):
    rows = []
    for label in ("ripe", "raw"):
        for i in range(12):
            _fake_image(tmp_path / "pics" / f"{label}-{i}.jpg", fmt="JPEG", width=500, height=500)
            rows.append({"prompt": OPENED, "completion": label, "image": f"pics/{label}-{i}.jpg"})
    request = PrepareRequest(
        data=_rows_file(tmp_path, rows),
        output_dir=tmp_path / "split",
        context_length=4096,
        base_model=SMOL,
        images=FakeImageInspector(),
        tokens=_Counter(),
    )
    with pytest.raises(PrepareError, match="already carry turn markers"):
        prepare(request)


class _SequenceCounter(_Counter):
    """Counts the sequences `tune` trains, and records whether it was asked to render the
    prompts through the chat template (`prepare.measure_trained_lengths`)."""

    name = "sequences"

    def __init__(self) -> None:
        self.rendered: list[bool] = []

    def count_sequences(self, rows, runtime_rendered, tools, call_probe):
        self.rendered.append(runtime_rendered)
        return {"template": True, "counts": [[1, 1] for _ in rows]}


@pytest.mark.parametrize("base, rendered", [(SMOL, False), (QWEN, True)])
def test_prepare_measures_smolvlm2s_rendered_prompts_as_rendered(tmp_path, base, rendered):
    rows = [{"prompt": OPENED, "completion": "yes"} for _ in range(8)]
    counter = _SequenceCounter()
    request = PrepareRequest(
        _rows_file(tmp_path, rows), tmp_path / "split", 4096, base_model=base, tokens=counter
    )
    prepare(request)
    assert counter.rendered == [rendered]


# ---------------------------------------------------------------------------
# M3: tune decides the prompt mode by the model's family
# ---------------------------------------------------------------------------


def _opened_split(tmp_path: Path) -> Path:
    split = tmp_path / "split" / "train.jsonl"
    split.parent.mkdir(parents=True)
    rows = [{"prompt": OPENED, "completion": " yes", "source_line": i + 1} for i in range(8)]
    split.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return split


@pytest.mark.parametrize(
    "model, mode", [(SMOL, PromptMode.PRERENDERED), (QWEN, PromptMode.RUNTIME_RENDERED)]
)
def test_tune_reads_smolvlm2s_opening_for_smolvlm2_alone(trainer, tmp_path, model, mode):  # noqa: F811
    request = TuneRequest(
        model=model, data=_opened_split(tmp_path), output_dir=tmp_path / "t", method="lora"
    )
    run_tune(request)
    (config,) = trainer.configs
    assert config["prompt_mode"] == mode.value


# ---------------------------------------------------------------------------
# M5, M7: verify resolves the mode and scores by the reference's family
# ---------------------------------------------------------------------------


def _verified(write_split, reference: str, prompt: str, text: str) -> dict[str, Any]:
    rows = [{"prompt": prompt, "target": "yes"} for _ in range(8)]
    data = write_split(rows)
    request = VerifyRequest(model=data.parent / "model.litertlm", reference=reference, data=data)
    pair = BackendPair(
        candidate=FakeBackend(texts=[text] * 8), reference=FakeBackend(texts=[text] * 8)
    )
    return run_verify(request, backends=pair).manifest


def test_verify_reads_smolvlm2s_rendering_of_a_smolvlm2_reference(write_split):
    manifest = _verified(write_split, SMOL, OPENED, "yes")
    assert (
        manifest["harness"]["prompt_mode_decision"]["prompt_mode"] == PromptMode.PRERENDERED.value
    )
    qwen = _verified(write_split, QWEN, OPENED, "yes")
    assert (
        qwen["harness"]["prompt_mode_decision"]["prompt_mode"] == PromptMode.RUNTIME_RENDERED.value
    )


def test_verify_records_the_terminators_it_scored_a_smolvlm2_reference_with(write_split):
    manifest = _verified(write_split, SMOL, "is it ripe?", "yes<end_of_utterance>")
    assert "<end_of_utterance>" in manifest["harness"]["terminators"]
    qwen = _verified(write_split, QWEN, "is it ripe?", "yes<end_of_utterance>")
    assert "<end_of_utterance>" not in qwen["harness"]["terminators"]


# ---------------------------------------------------------------------------
# convert litertlm: every SmolVLM2 bundle is built for the video spec's cache
# ---------------------------------------------------------------------------


def test_every_smolvlm2_export_carries_the_video_specs_cache(tmp_path, vision_bundle):  # noqa: F811
    """A text-only bundle too: the flag is the family's, and beats `EXPORTER_SETTINGS`."""
    from litetune import export, llm_video, models

    assert models.SMOLVLM2_CACHE_LENGTH == str(llm_video.SMOLVLM2_500M_VIDEO.cache_length)
    assert "--cache_length=4096" in export.EXPORTER_SETTINGS
    assert "--llm_metadata_max_num_tokens_override=0" in export.EXPORTER_SETTINGS
    for model in (SMOL, _checkpoint(tmp_path)):
        request = _export_request(tmp_path, model)
        argv = request.argv("dynamic_wi8_afp32", model=str(model))
        cache = [a for a in argv if a.startswith("--cache_length")]
        assert cache == ["--cache_length=8192"], model
        assert "--llm_metadata_max_num_tokens_override=0" in argv
        reason = next(f.reason for f in request.plan.rules.required_flags if f.value == "8192")
        assert "text_config.max_position_embeddings" in reason and "4cde9d20" in reason
    # Another family keeps the exporter setting.
    other = export.ExportRequest(
        model="OpenGVLab/InternVL3-1B-hf", output_dir=tmp_path / "o", recipes=("dynamic_wi8_afp32",)
    )
    assert "--cache_length=4096" in other.argv("dynamic_wi8_afp32")


@pytest.mark.parametrize(
    "flag",
    [
        "--cache_length=4096",
        "--cache-length=4096",
        "--cache_length=16384",
        # Fire reads these as strings: the rule took them, and only the bundle read back after
        # the whole export refused them (`export._cache_carried`).
        "--cache_length='4096'",
        '--cache_length="4096"',
        # Its own value too: `convert litertlm` sets it.
        "--cache_length=8192",
        "--cache_length='8192'",
        # What the graphs are built for where it is set, whatever --cache_length says
        # (litert-torch 0.11.1 `export_lib.py:1091-1093`): a bundle whose metadata says 8192
        # over a KV cache of 4096.
        "--cache_lengths=4096",
        "--cache-lengths=4096",
        "--cache_lengths=4096,8192",
        "--cache_lengths=8192",
        # The metadata's max_num_tokens where it is not 0 (`litert_lm_builder.py:546-550`).
        "--llm_metadata_max_num_tokens_override=4096",
        "--llm_metadata_max_num_tokens_override=8192",
        "--llm_metadata_max_num_tokens_override=0",
    ],
)
def test_a_callers_cache_length_is_refused_before_the_export(tmp_path, flag):
    from litetune import export, models

    for model in (SMOL, _checkpoint(tmp_path)):
        with pytest.raises(models.FlagRefused) as refused:
            export.ExportRequest(
                model=str(model),
                output_dir=tmp_path / "out",
                recipes=("dynamic_wi8_afp32",),
                extra_flags=(flag,),
            )
        said = str(refused.value)
        assert f"litetune refuses {flag}: `convert litertlm` sets the cache for smolvlm2 " in said
        assert "every bundle of it is built for 8192 tokens" in said
        assert said.endswith(
            "Leave --cache_length, --cache_lengths, --llm_metadata_max_num_tokens_override out"
        ), said


def test_a_checkpoint_named_by_base_model_alone_is_held_to_its_familys_cache(tmp_path):
    # It records nothing: the family is the one --base-model names.
    from litetune import export, models

    model = tmp_path / "unrecorded"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "smolvlm", "architectures": ["SmolVLMForConditionalGeneration"]}),
        encoding="utf-8",
    )
    with pytest.raises(models.FlagRefused, match="sets the cache for smolvlm2 itself"):
        export.ExportRequest(
            model=str(model),
            base_model=SMOL,
            output_dir=tmp_path / "out",
            recipes=("dynamic_wi8_afp32",),
            extra_flags=("--cache_length='4096'",),
        )


@pytest.mark.parametrize(
    "flag",
    [
        "--cache_length=2048",
        "--cache_lengths=2048",
        "--llm_metadata_max_num_tokens_override=2048",
    ],
)
def test_another_familys_cache_flags_are_still_the_callers(tmp_path, flag):
    from litetune import export

    request = export.ExportRequest(
        model="OpenGVLab/InternVL3-1B-hf",
        output_dir=tmp_path / "o",
        recipes=("dynamic_wi8_afp32",),
        extra_flags=(flag,),
    )
    assert flag in request.argv("dynamic_wi8_afp32")


def test_a_picture_bundle_of_8192_tokens_is_handed_on(tmp_path, vision_bundle):  # noqa: F811
    from litetune.export import run_export

    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.ok, exported.check.detail
    (artifact,) = vision_bundle.max_num_tokens
    assert vision_bundle.max_num_tokens[artifact] == 8192
    # The cache it read back, in the report, not only a refusal when it is another.
    assert exported.check.observed["max_num_tokens"] == 8192
    assert exported.check.observed["kv_cache_signatures"] == ["decode", "prefill_128"]
    # Rebuilt with the GPU key: its graphs read again were the original's.
    assert exported.gpu_activation == "fp32" and exported.gpu_activation_note is None, (
        exported.gpu_activation_note
    )
    assert (
        "; read back, it holds a session to max_num_tokens 8192 and its graphs a KV cache of "
        "as many tokens in each signature (decode, prefill_128), what a video of "
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct's recipe smolvlm2-video/1 "
        "(up to 64 frames) needs — produced, not verified"
    ) in exported.check.detail


def test_smolvlm2s_repack_reads_the_graphs_kv_cache(tmp_path, vision_bundle):  # noqa: F811
    from litetune.export import run_export

    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.ok, exported.check.detail
    (spec,) = vision_bundle.repack_specs
    assert spec["kv_cache"] is True


def test_a_rebuild_that_would_change_the_graphs_kv_cache_is_refused(
    tmp_path,
    vision_bundle,  # noqa: F811
):
    """The rebuilt bundle is read again, its KV cache too: one whose graphs are not the
    original's is not put in its place, and the reading still describes the file left."""
    from litetune.export import run_export

    vision_bundle.kv_cache_rebuilt = [4096]
    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.ok, exported.check.detail
    assert exported.gpu_activation is None
    assert "the rebuild changed the bundle's chat template" in (exported.gpu_activation_note or "")
    assert exported.check.observed["kv_cache_signatures"] == ["decode", "prefill_128"]


@pytest.mark.parametrize(
    ("built", "short"),
    [
        # What `--cache_lengths=4096` builds under the rule's --cache_length=8192, whose
        # metadata says 8192 (litert-torch 0.11.1 `export_lib.py:1091-1093`).
        ([4096], "decode's kv_cache_k_0 is [1, 5, 4096, 64]"),
        # One signature of two: every signature is read, not only the first.
        ([4096, 8192], "decode_4096's kv_cache_k_0 is [1, 5, 4096, 64]"),
        ([8193], "decode's kv_cache_k_0 is [1, 5, 8193, 64]"),
    ],
)
def test_a_bundle_whose_graphs_are_not_the_specs_cache_is_set_aside(
    tmp_path,
    vision_bundle,  # noqa: F811
    monkeypatch,
    built,
    short,
):
    """Its metadata is the spec's 8192, read back and passed: only its graphs say otherwise."""
    import test_export

    monkeypatch.setattr(test_export, "kv_cache_lengths_built", lambda flags: built)
    detail = _refused(tmp_path)
    (artifact,) = vision_bundle.max_num_tokens
    assert vision_bundle.max_num_tokens[artifact] == 8192
    assert "graphs hold a KV cache of other than 8192 tokens (" in detail, detail
    assert short in detail, detail
    assert "where its metadata says 8192" in detail


def test_a_bundle_whose_value_cache_alone_is_another_length_is_set_aside(
    tmp_path,
    vision_bundle,  # noqa: F811
    monkeypatch,
):
    """A value's sequence axis is its last (`core/cache.py`, `v_ts_idx`): a key of 8192 does not
    stand for it."""
    signatures = {
        key: {
            "inputs": {
                "kv_cache_k_0": [1, 5, 8192, 64],
                "kv_cache_v_0": [1, 5, 64, 4096 if key == "decode" else 8192],
            },
            "outputs": {"logits": [1, 1, 8]},
        }
        for key in ("prefill_128", "decode")
    }
    vision_bundle.repack_graphs = {
        **vision_bundle.repack_graphs,
        "prefill_decode.tflite": {"signatures": signatures},
    }
    detail = _refused(tmp_path)
    assert "decode's kv_cache_v_0 is [1, 5, 64, 4096]" in detail, detail
    assert "prefill_128's" not in detail and "kv_cache_k_0" not in detail


@pytest.mark.parametrize(
    ("graph", "said"),
    [
        # A graph `kv_caches` cannot read: the repack goes on, the reading says why.
        (None, "its prefill_decode graph's KV cache could not be read back (JSONDecodeError"),
        # One whose inputs are not named as litert-torch 0.11.1 names a KV cache.
        (
            {"signatures": {"decode": {"inputs": {"cache_0": [1, 5, 8192, 64]}, "outputs": {}}}},
            "no signature of its prefill_decode graph (decode) takes a kv_cache_<k|v>_<n> input",
        ),
    ],
)
def test_a_bundle_whose_kv_cache_cannot_be_read_back_is_not_handed_on_as_checked(
    tmp_path,
    vision_bundle,  # noqa: F811
    monkeypatch,
    graph,
    said,
):
    import test_export

    from litetune.export import run_export

    if graph is None:
        # The fake writes `b"x"` for a graph it builds no KV cache for.
        monkeypatch.setattr(test_export, "kv_cache_lengths_built", lambda flags: [])
    else:
        vision_bundle.repack_graphs = {
            **vision_bundle.repack_graphs,
            "prefill_decode.tflite": graph,
        }
    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.check.outcome is Outcome.UNCHECKED, exported.check.detail
    assert said in exported.check.detail, exported.check.detail
    assert "so nothing shows its graphs hold the 8192 tokens its metadata says" in (
        exported.check.detail
    )


@pytest.mark.parametrize("written", [4096, 8191, 8193, 16384])
def test_a_bundle_whose_metadata_is_not_the_specs_cache_is_set_aside(
    tmp_path,
    vision_bundle,  # noqa: F811
    monkeypatch,
    written,
):
    """What the exporter wrote, read back: a caller's own --cache_length or override, or an
    exporter that wrote another, is refused for a picture and a text bundle alike."""
    import test_export

    monkeypatch.setattr(test_export, "max_num_tokens_written", lambda flags: written)
    detail = _refused(tmp_path)
    assert f"max_num_tokens {written}, where" in detail and "built for 8192" in detail


def test_a_text_bundle_whose_metadata_is_not_the_specs_cache_is_set_aside(
    tmp_path,
    vision_bundle,  # noqa: F811
    monkeypatch,
):
    import test_export

    from litetune.checks import Outcome
    from litetune.export import REFUSED_SUFFIX, run_export

    monkeypatch.setattr(test_export, "max_num_tokens_written", lambda flags: 4096)
    vision_bundle.repack_toml = test_export.FAKE_TOML
    vision_bundle.repack_graphs = {}
    vision_bundle.metadata_extra = ""
    vision_bundle.chat_template = CHECKPOINT_TEMPLATE
    vision_bundle.special_tokens = {"bos_token": "<|im_start|>", "eos_token": "<end_of_utterance>"}
    (exported,) = run_export(_export_request(tmp_path, SMOL)).exports
    assert exported.check.outcome is Outcome.FAILED
    assert "max_num_tokens 4096, where" in exported.check.detail
    artifact = Path(exported.check.observed["artifact"])
    assert artifact.with_name(artifact.name + REFUSED_SUFFIX).exists()


def test_a_text_bundle_whose_metadata_cannot_be_read_back_is_set_aside(
    tmp_path,
    vision_bundle,  # noqa: F811
):
    import test_export

    from litetune.checks import Outcome
    from litetune.export import run_export

    vision_bundle.repack_toml = test_export.FAKE_TOML
    vision_bundle.repack_graphs = {}
    vision_bundle.metadata_extra = ""
    vision_bundle.chat_template = CHECKPOINT_TEMPLATE
    vision_bundle.special_tokens = {"bos_token": "<|im_start|>", "eos_token": "<end_of_utterance>"}
    vision_bundle.repack_unpack_fails = True
    (exported,) = run_export(_export_request(tmp_path, SMOL)).exports
    assert exported.check.outcome is Outcome.UNCHECKED, exported.check.detail
    assert "max_num_tokens could not be read back" in exported.check.detail
