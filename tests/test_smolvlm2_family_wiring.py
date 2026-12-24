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
from test_smolvlm2 import SMOL, _Counter, trainer  # noqa: F401 -- the fixture is used by name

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
