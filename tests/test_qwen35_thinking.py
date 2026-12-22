"""Qwen3.5-4B and larger, trained and measured with thinking off (`ModelRules.enable_thinking`).

Their chat template (Qwen/Qwen3.5-4B at 851bf6e; the 9B's, 27B's and 35B-A3B's are the same
bytes) opens a think block at the end of the generation prompt when enable_thinking is
undefined; the 0.8B's and 2B's close an empty one.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from litetune import decision_verify, evaluate, int4_gptq, models
from litetune.evaluate import HuggingFaceBackend, LiteRtLmBackend
from litetune.prepare import decision_model_refusal
from litetune.prompt_mode import RENDERING_SOURCE, PromptMode
from litetune.rendering import RenderingProbe
from litetune.tune import rule_thinking
from litetune.verify import VerifyRequest, build_backends

THINKING = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B"]
NOT_THINKING = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3-0.6B"]


@pytest.mark.parametrize("model", THINKING)
def test_the_larger_sizes_are_rendered_with_thinking_off(model):
    rules = models.identify(model)
    assert rules is not None and rules.family == "qwen-3.5"
    assert rules.thinking_for(model) is False
    assert rule_thinking(model) is False
    said = rules.as_dict()
    assert said["enable_thinking"] is False
    assert "think block" in said["enable_thinking_reason"]


@pytest.mark.parametrize("model", NOT_THINKING)
def test_the_small_sizes_and_other_families_are_handed_nothing(model):
    assert rule_thinking(model) is None


def _checkpoint(tmp_path: Path, record: dict) -> str:
    checkpoint = tmp_path / "tuned"
    checkpoint.mkdir()
    (checkpoint / models.PROVENANCE_NAME).write_text(json.dumps(record), encoding="utf-8")
    return str(checkpoint)


@pytest.mark.parametrize("recorded", [False, True])
def test_a_checkpoint_is_rendered_as_its_record_says_it_trained(tmp_path, recorded):
    record = {"base_model": "Qwen/Qwen3.5-4B", "enable_thinking": recorded}
    assert models.trained_thinking(_checkpoint(tmp_path, record)) is recorded


def test_a_checkpoint_recording_no_setting_is_rendered_with_none(tmp_path):
    """Tuned before litetune handed the template the setting: trained on the prompt rendered
    without one, whatever the rule says now."""
    record = {"base_model": "Qwen/Qwen3.5-4B", "prompt_mode": "runtime_rendered"}
    assert models.trained_thinking(_checkpoint(tmp_path, record)) is None


def test_a_record_that_cannot_be_read_falls_to_the_rule(tmp_path):
    checkpoint = tmp_path / "models--Qwen--Qwen3.5-4B"
    checkpoint.mkdir()
    (checkpoint / models.PROVENANCE_NAME).write_text("{not json", encoding="utf-8")
    assert models.trained_thinking(str(checkpoint)) is models.identify(
        "Qwen/Qwen3.5-4B"
    ).thinking_for("Qwen/Qwen3.5-4B")


def test_a_local_snapshot_is_claimed_by_its_path():
    snapshot = "/hf/hub/models--Qwen--Qwen3.5-4B/snapshots/" + "8" * 40
    assert rule_thinking(snapshot) is False


class RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return "rendered"


@pytest.fixture(scope="module")
def render_prompt():
    namespace: dict = {}
    exec(compile(RENDERING_SOURCE, "rendering.py", "exec"), namespace)  # noqa: S102
    return namespace["render_prompt"]


def test_the_template_is_handed_enable_thinking_where_it_is_set(render_prompt):
    tok = RecordingTokenizer()

    render_prompt(tok, "p", True, None, False)
    render_prompt(tok, "p", True, [{"type": "function"}], False)

    assert [c.get("enable_thinking") for c in tok.calls] == [False, False]


def test_the_template_is_handed_nothing_where_it_is_not(render_prompt):
    """Every other family's prompt renders byte for byte as before."""
    tok = RecordingTokenizer()

    render_prompt(tok, "p", True)

    assert "enable_thinking" not in tok.calls[0]


@pytest.mark.parametrize("model", [*THINKING, "Qwen/Qwen3.5-0.8B"])
def test_a_decision_on_any_qwen35_size_is_accepted(model):
    """Every decision path renders with the setting: training's rows, the batched reference
    and the runtime's option scoring (`decision_verify._thinking_spec`), and the bundle's
    template closes the block by default for createDecider."""
    assert decision_model_refusal(model) is None


def test_gptq_renders_its_rows_as_training_did():
    assert int4_gptq.rendering_of("Qwen/Qwen3.5-4B", "runtime_rendered")["enable_thinking"] is False


class _Runner:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Engine:
    def __init__(self) -> None:
        self.opened: list[dict] = []

    def create_conversation(self, **kwargs):
        self.opened.append(kwargs)
        return _Runner()


@pytest.fixture
def driver(monkeypatch):
    """The runtime driver script's namespace, with a litert_lm that records its configs."""
    module = types.ModuleType("litert_lm")

    class ThinkingConfig:
        def __init__(self, enable_thinking=True, thinking_token_budget=-1):
            self.enable_thinking = enable_thinking

    module.ThinkingConfig = ThinkingConfig
    monkeypatch.setitem(sys.modules, "litert_lm", module)
    ns = evaluate._litertlm_script()
    monkeypatch.setitem(ns, "text_from_conversation", lambda runner, message: "answer")
    return ns


def test_the_runtime_conversation_is_asked_for_the_same(driver, tmp_path):
    engine = _Engine()
    with (tmp_path / "rows.jsonl").open("w") as out:
        driver["score_one"](
            engine,
            True,
            0,
            "p",
            out,
            thinking=driver["thinking_kwargs"]({"enable_thinking": False}),
        )
        driver["score_one"](engine, True, 1, "p", out, thinking=driver["thinking_kwargs"]({}))

    assert engine.opened[0]["thinking_config"].enable_thinking is False
    assert "thinking_config" not in engine.opened[1]


def _pair(tmp_path: Path, reference: str, mode=PromptMode.RUNTIME_RENDERED):
    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=reference,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=mode,
    )
    return build_backends(request, None)


def test_verify_hands_every_side_the_rules_setting(tmp_path):
    pair = _pair(tmp_path, "Qwen/Qwen3.5-4B")

    assert isinstance(pair.reference, HuggingFaceBackend)
    assert pair.reference._spec_inputs(["p"])["enable_thinking"] is False
    assert isinstance(pair.candidate, LiteRtLmBackend)
    assert pair.candidate.enable_thinking is False
    assert isinstance(pair.rendering, RenderingProbe)
    assert pair.rendering.enable_thinking is False


def test_verify_hands_nothing_where_the_rule_sets_nothing(tmp_path):
    """The reference's spec is its cache key: a family without the setting keeps its key."""
    pair = _pair(tmp_path, "Qwen/Qwen3.5-0.8B")

    assert "enable_thinking" not in pair.reference._spec_inputs(["p"])
    assert pair.candidate.enable_thinking is None
    assert "enable_thinking" not in pair.candidate.describe()


def test_verify_describes_the_setting_where_the_rule_sets_one(tmp_path):
    pair = _pair(tmp_path, "Qwen/Qwen3.5-4B")
    assert pair.candidate.describe()["enable_thinking"] is False


def test_a_prerendered_prompt_is_handed_nothing(tmp_path):
    pair = _pair(tmp_path, "Qwen/Qwen3.5-4B", PromptMode.PRERENDERED)

    assert "enable_thinking" not in pair.reference._spec_inputs(["p"])
    assert pair.candidate.enable_thinking is None


class WordTokenizer(RecordingTokenizer):
    eos_token_id = 9

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [len(word) for word in text.split()]}

    def decode(self, ids):
        return " ".join(map(str, ids))


def test_training_renders_every_row_with_the_rules_setting():
    from litetune.tune import EXAMPLES_SOURCE

    namespace: dict = {"IGNORE_INDEX": -100, "RunRefused": RuntimeError}
    exec(compile(RENDERING_SOURCE + EXAMPLES_SOURCE, "train.py", "exec"), namespace)  # noqa: S102
    tok = WordTokenizer()
    rows = [{"prompt": "a b", "completion": "x", "source_line": 1}]

    namespace["build_examples"](tok, rows, 64, True, None, None, False)

    prompts = [c for c in tok.calls if c.get("add_generation_prompt")]
    assert prompts and all(c.get("enable_thinking") is False for c in prompts)


@pytest.mark.parametrize(
    ("model", "handed"), [("Qwen/Qwen3.5-4B", False), ("Qwen/Qwen3.5-0.8B", None)]
)
def test_prepare_counts_the_sequences_training_renders(monkeypatch, model, handed):
    from litetune.prepare import HuggingFaceTokenCounter

    seen: list[dict] = []

    def run(self, texts, specials=False, sequences=None):
        seen.append(sequences)
        return {"template": True, "counts": [[1, 1]]}

    monkeypatch.setattr(HuggingFaceTokenCounter, "_run", run)
    counter = HuggingFaceTokenCounter(model=model, auto_provision=False)

    counter.count_sequences([{"prompt": "p", "completion": "c"}], True)
    counter.count_sequences([{"prompt": "p", "completion": "c"}], False)

    assert [job["enable_thinking"] for job in seen] == [handed, None]


def test_the_lora_probe_hands_both_scripts_the_trained_setting(tmp_path):
    """`verify --lora-file`'s probe renders and opens conversations as training rendered."""
    assert decision_verify._thinking_spec("Qwen/Qwen3.5-4B") == {"enable_thinking": False}
    assert decision_verify._thinking_spec("Qwen/Qwen3.5-0.8B") == {}
    record = {"base_model": "Qwen/Qwen3.5-4B", "prompt_mode": "runtime_rendered"}
    assert decision_verify._thinking_spec(_checkpoint(tmp_path, record)) == {}


@pytest.mark.parametrize("model", NOT_THINKING)
def test_a_size_rendered_with_none_reports_none(model):
    said = models.report(model)
    assert "enable_thinking" not in said and "enable_thinking_reason" not in said


def test_a_thinking_size_reports_its_setting():
    said = models.report("Qwen/Qwen3.5-4B")
    assert said["enable_thinking"] is False
    assert said["enable_thinking_reason"]


@pytest.mark.parametrize("model", NOT_THINKING)
def test_gptq_hands_no_setting_where_none_is_set(model):
    assert "enable_thinking" not in int4_gptq.rendering_of(model, "runtime_rendered")


def test_gptq_reads_the_checkpoint_not_a_config_it_outlived(tmp_path):
    """A checkpoint recording thinking off, beside a train_config.json that names it and
    records nothing: the checkpoint's record decides."""
    checkpoint = Path(
        _checkpoint(
            tmp_path,
            {
                "base_model": "Qwen/Qwen3.5-4B",
                "prompt_mode": "runtime_rendered",
                "enable_thinking": False,
            },
        )
    )
    (tmp_path / "train_config.json").write_text(
        json.dumps({"model_dir": str(checkpoint), "prompt_mode": "runtime_rendered"}),
        encoding="utf-8",
    )
    rendering = int4_gptq.rendering_of(str(checkpoint), "runtime_rendered")
    assert rendering["source"] == "train_config.json"
    assert rendering["enable_thinking"] is False


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"])
def test_an_export_plan_for_a_small_size_reports_no_setting(model):
    rules = models.plan_export(model).as_dict()["rules"]
    assert "enable_thinking" not in rules and "enable_thinking_reason" not in rules


def test_an_export_plan_for_a_thinking_size_reports_its_setting():
    assert models.plan_export("Qwen/Qwen3.5-4B").as_dict()["rules"]["enable_thinking"] is False


@pytest.mark.parametrize(("record", "said"), [({}, None), ({"enable_thinking": True}, True)])
def test_a_checkpoints_report_says_what_it_renders_with(tmp_path, record, said):
    """A 4B tuned before the setting existed renders with none, one recording true with
    true: the report says so, not the family's false."""
    checkpoint = _checkpoint(
        tmp_path, {"base_model": "Qwen/Qwen3.5-4B", "prompt_mode": "runtime_rendered", **record}
    )
    (Path(checkpoint) / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"]}),
        encoding="utf-8",
    )
    reported = models.report(checkpoint)
    assert reported["family"] == "qwen-3.5"
    assert reported.get("enable_thinking") is said


def test_a_base_whose_path_names_no_size_renders_as_its_base_model_says(tmp_path):
    """A downloaded Qwen3.5-4B in a folder whose name gives no size, converted with
    `--base-model Qwen/Qwen3.5-4B`: the template and GPTQ's rows are rendered with the
    4B's setting, read from the flag, not from the path."""
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    assert models.trained_thinking(str(base)) is None
    assert models.trained_thinking(str(base), "Qwen/Qwen3.5-4B") is False
    assert models.trained_thinking(str(base), "Qwen/Qwen3.5-0.8B") is None
    rendering = int4_gptq.rendering_of(str(base), "runtime_rendered", "Qwen/Qwen3.5-4B")
    assert rendering["enable_thinking"] is False
    assert "enable_thinking" not in int4_gptq.rendering_of(str(base), "runtime_rendered")


def test_a_record_beats_base_model(tmp_path):
    """What `tune` recorded is what the checkpoint trained with, whatever the flag says."""
    checkpoint = _checkpoint(tmp_path, {"base_model": "Qwen/Qwen3.5-4B"})
    assert models.trained_thinking(checkpoint, "Qwen/Qwen3.5-4B") is None


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("qwen3.5-4b-851bf6e.chat_template.jinja", False),
        ("qwen3.5-0.8b-2fc0636.chat_template.jinja", None),
    ],
)
def test_a_local_copy_named_otherwise_is_claimed_by_its_template(tmp_path, fixture, expected):
    """A Qwen3.5-9B downloaded into `/models/qwen-big`: the path names no size, and the 4B's
    template, which the 9B ships too, says it opens a think block (`enable_thinking_templates`).
    The 0.8B's template is not claimed."""
    base = tmp_path / "qwen-big"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    source = Path(__file__).parent / "fixtures" / fixture
    (base / "chat_template.jinja").write_bytes(source.read_bytes())
    assert models.identify(str(base)) is not None
    assert models.trained_thinking(str(base)) is expected


@pytest.mark.parametrize("thinking", [False, None])
def test_the_text_backend_writes_the_setting_into_its_scripts_spec(tmp_path, thinking):
    """What verify hands the text candidate reaches the script that opens its conversations."""
    from test_lora_generation import _CapturingEnv

    env = _CapturingEnv()
    backend = LiteRtLmBackend(
        model=tmp_path / "model.litertlm",
        env=env,
        auto_provision=False,
        declared_prompt_mode=PromptMode.RUNTIME_RENDERED,
        enable_thinking=thinking,
    )
    backend.generate(["hi"])
    assert env.calls
    for spec, _ in env.calls:
        assert spec.get("enable_thinking") is thinking


def test_verify_reads_the_size_from_the_base_model_convert_was_given(tmp_path):
    """A local Qwen3.5-4B in a folder whose name gives no size and whose template is not one
    the rule names, converted with `--base-model Qwen/Qwen3.5-4B`: verify renders its prompts
    with thinking off, as the bundle's template was composed."""
    import hashlib

    from litetune import litertlm_source

    base = tmp_path / "qwen-big"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    (base / "model.safetensors").write_bytes(b"weights")
    model = tmp_path / "convert" / "model.litertlm"
    model.parent.mkdir()
    model.write_bytes(b"converted")
    sha = hashlib.sha256(b"converted").hexdigest()

    def pair():
        request = VerifyRequest(
            model=model,
            reference=str(base),
            data=tmp_path / "heldout.jsonl",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )
        return build_backends(request, None)

    assert pair().candidate.enable_thinking is None
    litertlm_source.write(
        model, sha, litertlm_source.describe(str(base)) | {"base_model": "Qwen/Qwen3.5-4B"}
    )
    built = pair()
    assert built.candidate.enable_thinking is False
    assert built.reference._spec_inputs(["p"])["enable_thinking"] is False
