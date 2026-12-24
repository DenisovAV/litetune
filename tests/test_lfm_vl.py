"""LiquidAI/LFM2.5-VL-450M: its rule, its template, its picture spec, and the paths that read them.

The bundle's template is `models.LFM2_VL_CANONICAL_TEMPLATE`; the checkpoint's own is the
fixture `lfm2.5-vl-450m-fc6221c.chat_template.jinja` (`fixtures/README.md`), which it is
rendered against. `prepare` runs
on this suite's fake images, `tune`'s parent on `test_tune`'s `FakeTrainer`, and
`convert` on `test_export`'s `FakeToolchain`, whose repack reads the fake bundle's
LlmMetadata and its vision graphs' shapes (`repack_graphs`). Nothing is fetched.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any

import jinja2
import pytest
from conftest import buildable_here, mark_provisioned
from llm_image_fixtures import pin_template
from test_embedding_prepare_images import FakeImageInspector, _fake_image, _rows_file
from test_export import FAKE_TOML, FakeToolchain
from test_template_checks import _breaks, _compose, _fixture, _render
from test_tune import FakeTrainer, check_named

from litetune import envs, export, llm_audio, llm_images, models
from litetune.checks import Outcome
from litetune.export import EXTENSION_FLAG, REFUSED_SUFFIX, ExportRequest, run_export
from litetune.lfm2_vl_export import (
    EXTENSION_FILE,
    EXTENSION_SOURCE,
    TEXT_EXTENSION_FILE,
    TEXT_EXTENSION_SOURCE,
)
from litetune.llm_images import (
    GEMMA4_E2B,
    LFM25_VL_450M,
    LFM25_VL_TEMPLATE,
    PROCESSOR_FILES,
    RECORD_KEY,
    TEMPLATE_FILE,
    checkpoint_spec,
    picture_spec_for,
    processor_digests,
    record_problem,
)
from litetune.models import identify, plan_export, renders_declarations_for
from litetune.prepare import (
    IMAGES_FOR_ANOTHER_ID,
    LLM_IMAGE_LENGTHS,
    LLM_IMAGES_READ,
    PrepareError,
    PrepareRequest,
    llm_image_lengths,
    llm_images_read,
    prepare,
)
from litetune.template_checks import single_turn_differences
from litetune.tune import IMAGES_CHECK, TuneRequest, run_tune

VL = "LiquidAI/LFM2.5-VL-450M"
VL_TEMPLATE = _fixture("lfm2.5-vl-450m-fc6221c.chat_template.jinja")
BUNDLE_TEMPLATE = models.canonical_template_text(models.LFM2_VL_CANONICAL_TEMPLATE)
SPECIAL = {"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}
SNAPSHOT = "/hf/hub/models--LiquidAI--LFM2.5-VL-450M/snapshots/" + "0" * 40


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [VL, SNAPSHOT, "someorg/LFM2.5-VL-450M"])
def test_the_checkpoint_is_claimed_by_its_own_rule(model):
    assert identify(model).family == "lfm2.5-vl"


@pytest.mark.parametrize(
    "model",
    [
        "LiquidAI/LFM2.5-VL-450M-Extract",
        "LiquidAI/LFM2.5-VL-1.6B",
        "LiquidAI/LFM2-VL-450M",
        "LiquidAI/LFM2-VL-1.6B",
        "LiquidAI/LFM2.5-VL-3B",
    ],
)
def test_its_siblings_are_not_claimed(model):
    rules = identify(model)
    assert rules is None or rules.family != "lfm2.5-vl", model


def test_a_tuned_checkpoint_is_claimed_through_its_record(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": VL}), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "lfm2_vl", "architectures": ["Lfm2VlForConditionalGeneration"]}),
        encoding="utf-8",
    )
    assert models.hint_for(str(checkpoint)).text.endswith("-lfm2-vl-lfm2vlforconditionalgeneration")
    assert identify(str(checkpoint)).family == "lfm2.5-vl"


def test_the_rule_loads_scopes_and_types_as_a_vision_language_lfm2():
    rules = identify(VL)
    assert rules.auto_model == "AutoModelForImageTextToText"
    assert rules.lora_container == "language_model"
    assert "48 modules in the vision tower" in rules.lora_container_reason
    assert rules.lora_targets == identify("LiquidAI/LFM2.5-350M").lora_targets
    assert rules.bundle_model_type == "lfm2"
    # No base with LoRA slots has been exported for it.
    assert rules.lora_slots_exporter is None and rules.lora_attention_names == ()
    assert rules.as_dict()["auto_model"] == "AutoModelForImageTextToText"


def test_no_other_rule_names_a_loader():
    assert {r.family for r in models.RULES if r.auto_model} == {
        "lfm2.5-vl",
        "smolvlm2",
        "internvl3",
    }
    assert "auto_model" not in identify("LiquidAI/LFM2.5-350M").as_dict()


def test_every_bundle_carries_the_packaged_template():
    plan = plan_export(VL, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    packaged = models.packaged_template(models.LFM2_VL_CANONICAL_TEMPLATE)
    assert plan.added == (f"{models.TEMPLATE_FLAG}={packaged}",)
    assert plan.rules.canonical_template is None
    assert plan.rules.tool_path_template == models.LFM2_VL_CANONICAL_TEMPLATE
    assert plan.rules.declarations_train_template == models.LFM2_VL_CANONICAL_TEMPLATE
    said = plan.rules.as_dict()
    assert said["declarations_train_template"] == models.LFM2_VL_CANONICAL_TEMPLATE
    assert "declarations_train_template" not in identify("LiquidAI/LFM2.5-350M").as_dict()


def test_its_text_rows_record_lfm2s_tool_path():
    rules = identify(VL)
    assert rules.wire_format == "lfm2" and rules.renders_declarations is True
    renders, why = renders_declarations_for(VL)
    assert renders is True and "LFM2.5-VL-450M" in why
    wire = models.wire_format_for(VL)
    assert wire.name == "lfm2" and wire.family == "lfm2.5-vl"
    for model in (VL, SNAPSHOT, "someorg/LFM2.5-VL-450M"):
        assert identify(model).claims_tool_path(model), model


def test_a_run_with_declarations_renders_through_the_packaged_template():
    assert models.declarations_train_template_text(VL) == BUNDLE_TEMPLATE
    for other in ("LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-700M", "google/gemma-4-E2B-it"):
        assert models.declarations_train_template_text(other) is None, other


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def _hf(template: str) -> jinja2.Template:
    """transformers 5.x's environment for a chat template (`render_jinja_template`), as
    conftest's fake tokenizer builds it: what `tune` and the reference render through."""
    import jinja2.ext
    import jinja2.sandbox

    class Generation(jinja2.ext.Extension):
        # transformers' `AssistantTracker` with no tracker active: a block renders as its body.
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(
                lineno
            )

        def _body(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, Generation]
    )
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: "2026-12-24"
    return env.from_string(template)


def _through_transformers(template: str, messages: list, gen: bool, **context: Any) -> str:
    return _hf(template).render(messages=messages, add_generation_prompt=gen, **SPECIAL, **context)


PICTURE_TURN = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}]
PROBE = "\u0000LITETUNE_ANSWER\u0000"
ANSWERED = [{"role": "user", "content": "x"}, {"role": "assistant", "content": PROBE}]


def test_the_spec_pins_the_packaged_template():
    digest = hashlib.sha256(BUNDLE_TEMPLATE.encode("utf-8")).hexdigest()
    assert digest == LFM25_VL_450M.template_sha256
    assert LFM25_VL_450M.template_text == LFM25_VL_TEMPLATE == BUNDLE_TEMPLATE
    assert LFM25_VL_450M.template_source == "google-ai-edge/LiteRT-LM"
    # LiteRT-LM's tag v0.20.0, the commit the packaged file's comment names.
    assert LFM25_VL_450M.template_revision == "95df4c2a932b4917ace66fcfef6c154e8d2a6699"
    assert LFM25_VL_450M.template_revision in BUNDLE_TEMPLATE.split("-#}")[0]
    own = hashlib.sha256(VL_TEMPLATE.encode("utf-8")).hexdigest()
    assert own == "309e586e2eda3d7f2db1e2a045bfb07f4c83798b23f7ac587954426302d508e9"


def test_a_picture_row_renders_as_through_the_checkpoints_own_template():
    """What `tune` trained the pictures on before the packaged template: the prompt with
    its picture and what follows an answer (`build_image_examples`, `picture_terminator`),
    the same text, so the picture runs measured with the checkpoint's own stand."""
    for messages, gen in ((PICTURE_TURN, True), (ANSWERED, False)):
        ours = _through_transformers(BUNDLE_TEMPLATE, messages, gen)
        assert ours == _through_transformers(VL_TEMPLATE, messages, gen)
    prompt = _through_transformers(BUNDLE_TEMPLATE, PICTURE_TURN, True)
    assert prompt == "<|startoftext|><|im_start|>user\n<image>q<|im_end|>\n<|im_start|>assistant\n"
    answered = _through_transformers(BUNDLE_TEMPLATE, ANSWERED, False)
    assert answered.split(PROBE)[-1] == "<|im_end|>\n"
    # And the runtime's rendering of the picture turn, its content a list of parts.
    out = _render(BUNDLE_TEMPLATE, PICTURE_TURN, True, bos_token="")
    assert out["text"] == prompt.removeprefix(SPECIAL["bos_token"])


def test_the_template_renders_single_turns_as_through_transformers(tmp_path):
    """Every single-turn case, tools included, through transformers and through the
    runtime's renderer, and nothing in it the renderer does not vouch for."""
    renders = _compose(tmp_path, BUNDLE_TEMPLATE, BUNDLE_TEMPLATE, special=SPECIAL)
    assert single_turn_differences(renders["reference"], renders["candidates"]["canonical"]) == []
    assert renders["unvouched"]["canonical"] == []


def test_it_renders_every_single_turn_without_tools_as_the_checkpoints_own(tmp_path):
    """So a text checkpoint trained without declarations, through its own template,
    renders in its bundle as it trained; with tools the two part, by the date line the
    checkpoint's own writes."""
    renders = _compose(tmp_path, VL_TEMPLATE, BUNDLE_TEMPLATE, special=SPECIAL)
    differences = single_turn_differences(renders["reference"], renders["candidates"]["canonical"])
    assert differences and all(d.case.context.tools for d in differences)
    for d in differences:
        assert d.reference.text.replace("Today's date: ", "").count("List of tools: ") == 1
        assert "Today's date: " in d.reference.text and "Today's date" not in d.candidate.text


def test_the_checkpoints_own_template_holds_every_conversation_in_litetunes_renderer():
    breaks, refused = _breaks(VL_TEMPLATE)
    assert breaks == [] and refused == []


def test_the_checkpoints_own_template_writes_a_string_argument_unescaped():
    call = {"function": {"name": "say", "arguments": {"text": 'he said "hi"'}}}
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
    ]
    out = _render(VL_TEMPLATE, messages, False, bos_token="<|startoftext|>")
    assert 'say(text="he said "hi"")' in out["text"]
    out = _render(BUNDLE_TEMPLATE, messages, False, bos_token="<|startoftext|>")
    assert "say(text='he said \"hi\"')" in out["text"]


def test_the_checkpoints_own_template_puts_nothing_after_a_call_alone():
    """What `tune`'s probe of a call's ending renders (`call_terminator`): a reply that is
    a call and no text. The packaged template closes it, through transformers as through
    the runtime."""
    call = {"function": {"name": "turn_on_flashlight", "arguments": {}}}
    alone = [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [call]}]
    out = _render(VL_TEMPLATE, alone, False, bos_token="<|startoftext|>")
    assert out["text"].endswith("<|tool_call_start|>[turn_on_flashlight()]<|tool_call_end|>")
    closed = "<|tool_call_start|>[turn_on_flashlight()]<|tool_call_end|><|im_end|>\n"
    hf_alone = [alone[0], {"role": "assistant", "tool_calls": [{"type": "function", **call}]}]
    assert _through_transformers(BUNDLE_TEMPLATE, hf_alone, False).endswith(closed)
    parts = [{"role": "user", "content": [{"type": "text", "text": "q"}]}, alone[1]]
    assert _render(BUNDLE_TEMPLATE, parts, False, bos_token="")["text"].endswith(closed)


def test_the_template_puts_the_picture_where_the_spec_counts_it():
    for template in (VL_TEMPLATE, BUNDLE_TEMPLATE):
        out = _render(template, PICTURE_TURN, True, bos_token="<|startoftext|>")
        assert "<|im_start|>user\n" + LFM25_VL_450M.image_token + "q<|im_end|>" in out["text"]


# ---------------------------------------------------------------------------
# The picture spec
# ---------------------------------------------------------------------------


def test_the_spec_is_found_by_id_and_through_a_record(tmp_path):
    assert picture_spec_for(VL) is LFM25_VL_450M
    assert picture_spec_for(VL.lower()) is LFM25_VL_450M
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": VL}), encoding="utf-8")
    assert checkpoint_spec(str(checkpoint)) is LFM25_VL_450M
    # A base that names none is read as Gemma 4 E2B's, as every record was before.
    assert checkpoint_spec(None) is GEMMA4_E2B
    assert picture_spec_for("someorg/LFM2.5-VL-450M") is None


def test_gemma_4_e2bs_spec_is_the_modules_constants():
    assert GEMMA4_E2B.vision_tokens == llm_images.VISION_TOKENS
    assert GEMMA4_E2B.max_num_patches == llm_images.MAX_NUM_PATCHES
    assert GEMMA4_E2B.picture_tokens == llm_images.PICTURE_TOKENS
    assert GEMMA4_E2B.frozen_prefixes == llm_images.FROZEN_PREFIXES
    # Gemma 4 E2B takes audio clips too: its bundle carries both encoders.
    assert GEMMA4_E2B.export_flags == llm_images.MULTIMODAL_EXPORT_FLAGS
    assert GEMMA4_E2B.template_revision == llm_images.TEMPLATE_REVISION
    assert GEMMA4_E2B.script == {} and GEMMA4_E2B.encoder_rows is None
    assert GEMMA4_E2B.vision_extension is None and GEMMA4_E2B.bundle_image_fields == {}


def test_the_spec_is_what_the_bundle_and_the_processor_give():
    spec = LFM25_VL_450M
    assert (spec.vision_tokens, spec.max_num_patches, spec.picture_tokens) == (256, 1024, 258)
    assert (spec.start_of_image, spec.end_of_image) == ("<|image_start|>", "<|image_end|>")
    assert spec.export_flags == ("--task=image_text_to_text", "--export_vision_encoder=True")
    assert spec.script["processor_settings"] == {"do_image_splitting": False}
    assert spec.script["picture_size"] == [512, 512]
    # The extension's metadata states the same fields the readback checks.
    for name in ("patch_width", "pooling_kernel_size", "image_tensor_height"):
        assert name in spec.bundle_image_fields
        assert name in EXTENSION_SOURCE
    assert "max_num_patches" in EXTENSION_SOURCE
    assert spec.vision_extension == EXTENSION_SOURCE
    assert spec.vision_extension_file == EXTENSION_FILE


def test_its_audio_is_not_read():
    assert not llm_audio.is_audio_model(VL)


def _frozen(prefixes) -> dict[str, Any]:
    return {
        "checked": len(prefixes),
        "per_prefix": {p: 1 for p in prefixes},
        "changed": [],
        "missing": [],
    }


def _record(**changes: Any) -> dict[str, Any]:
    body = {
        "vision_tokens": 256,
        "template_sha256": LFM25_VL_450M.template_sha256,
        "processor_sha256": {name: None for name in PROCESSOR_FILES},
        "frozen": _frozen(LFM25_VL_450M.frozen_prefixes),
    }
    return body | changes


def test_a_record_is_read_against_its_models_spec():
    assert record_problem(_record(), LFM25_VL_450M) is None
    assert "trains and exports pictures at 256" in record_problem(
        _record(vision_tokens=280), LFM25_VL_450M
    )
    gemma = record_problem(_record(), GEMMA4_E2B)
    assert gemma is not None and "at 280" in gemma
    frozen = _frozen(GEMMA4_E2B.frozen_prefixes)
    assert "no count for each of" in record_problem(_record(frozen=frozen), LFM25_VL_450M)
    other = _record(template_sha256="0" * 64)
    assert LFM25_VL_450M.template_sha256 in record_problem(other, LFM25_VL_450M)


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

LABELS = ("angular_leaf_spot", "bean_rust", "healthy")


def _prepare_request(tmp_path: Path, **kwargs: Any) -> PrepareRequest:
    rows = []
    for label in LABELS:
        for i in range(12):
            _fake_image(tmp_path / "pics" / f"{label}-{i}.jpg", fmt="JPEG", width=500, height=500)
            rows.append({"prompt": "which", "completion": label, "image": f"pics/{label}-{i}.jpg"})
    params: dict[str, Any] = {
        "data": _rows_file(tmp_path, rows),
        "output_dir": tmp_path / "split",
        "context_length": 4096,
        "base_model": VL,
        "images": FakeImageInspector(),
    }
    return PrepareRequest(**(params | kwargs))


class _Counter:
    calls = 0

    def describe(self):
        return {"counter": "fake"}

    def count(self, texts):
        self.calls += 1
        return [1 for _ in texts]


def test_prepare_reads_its_pictures_and_says_what_they_cost(tmp_path):
    result = prepare(_prepare_request(tmp_path, tokens=_Counter()))
    assert result.outcome is not Outcome.FAILED and result.images is not None
    lengths = llm_image_lengths(LFM25_VL_450M)
    assert "its text plus 258 tokens" in lengths and "(256 soft tokens" in lengths
    assert lengths in result.limitations
    assert LLM_IMAGE_LENGTHS not in result.limitations
    assert llm_images_read(LFM25_VL_450M) in result.limitations
    assert LLM_IMAGES_READ not in result.limitations


def test_gemmas_prepare_texts_are_what_they_were():
    assert llm_image_lengths(GEMMA4_E2B) == LLM_IMAGE_LENGTHS
    assert "plus 282 tokens" in LLM_IMAGE_LENGTHS
    assert llm_images_read(GEMMA4_E2B) == LLM_IMAGES_READ
    assert IMAGES_FOR_ANOTHER_ID.format(model="m").startswith(
        "m is of google/gemma-4-E2B-it's family"
    )


def test_another_copy_of_the_checkpoint_is_refused_by_its_own_name(tmp_path):
    with pytest.raises(PrepareError, match=f"pass --base-model {VL}"):
        prepare(_prepare_request(tmp_path, base_model="someorg/LFM2.5-VL-450M"))


def test_a_tool_call_with_a_picture_is_refused_by_its_name(tmp_path):
    request = _prepare_request(tmp_path)
    rows = [json.loads(line) for line in request.data.read_text().splitlines()]
    rows[0]["target"] = {"name": "set_label", "args": {"label": "healthy"}}
    request.data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(PrepareError, match="trains LFM2.5-VL on pictures with text answers"):
        prepare(request)


def test_prepare_measures_a_run_with_declarations_through_the_packaged_template(monkeypatch):
    from litetune.prepare import HuggingFaceTokenCounter

    seen: list[dict] = []

    def run(self, texts, specials=False, sequences=None):
        seen.append(sequences)
        return {"template": True, "counts": [[1, 1]]}

    monkeypatch.setattr(HuggingFaceTokenCounter, "_run", run)
    rows = [{"prompt": "p", "completion": "c"}]
    tools = [{"function": {"name": "f"}}]
    HuggingFaceTokenCounter(model=VL, auto_provision=False).count_sequences(rows, True, tools)
    HuggingFaceTokenCounter(model=VL, auto_provision=False).count_sequences(rows, True)
    HuggingFaceTokenCounter(model=VL, auto_provision=False).count_sequences(rows, False, tools)
    text = HuggingFaceTokenCounter(model="LiquidAI/LFM2.5-350M", auto_provision=False)
    text.count_sequences(rows, True, tools)
    assert [job.get("chat_template") for job in seen] == [BUNDLE_TEMPLATE, None, None, None]


_RENDERING_TRANSFORMERS = """
import jinja2


class _Tokenizer:
    chat_template = "never"
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, conversation, tools=None, chat_template=None,
                            add_generation_prompt=False, tokenize=True, **context):
        template = chat_template if chat_template is not None else self.chat_template
        return jinja2.Template(template).render(
            messages=conversation, tools=tools, add_generation_prompt=add_generation_prompt
        )


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, **kwargs):
        return _Tokenizer()
"""


def test_the_counter_renders_through_the_template_it_is_handed(tmp_path):
    """The script sets the tokenizer's template to the job's before it measures, as `tune`'s
    script does before it trains."""
    import subprocess
    import sys

    from litetune.prepare import _token_count_script

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "transformers.py").write_text(_RENDERING_TRANSFORMERS, encoding="utf-8")
    script = tmp_path / "count.py"
    script.write_text(_token_count_script(), encoding="utf-8")
    template = (
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    counts = []
    for handed in (template, None):
        out = tmp_path / "out.json"
        job = {"rows": [{"prompt": "p", "completion": "c"}], "runtime_rendered": True}
        config = tmp_path / "config.json"
        sequences = job | ({"chat_template": handed} if handed else {})
        config.write_text(
            json.dumps({"model": "m", "texts": [], "sequences": sequences, "out": str(out)}),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(script), str(config)],
            env={"PYTHONPATH": str(fake)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        counts.append(json.loads(out.read_text())["counts"][0][0])
    # "<user>p<assistant>" through the handed template; "never" through the tokenizer's own.
    assert counts == [len("<user>p<assistant>"), len("never")]


# ---------------------------------------------------------------------------
# tune: the parent
# ---------------------------------------------------------------------------


def _split(tmp_path: Path, n: int = 8, pictures: bool = True) -> Path:
    split = tmp_path / "split"
    images = split / "images"
    images.mkdir(parents=True)
    lines = []
    for i in range(n):
        row: dict[str, Any] = {"prompt": "which", "completion": "healthy", "source_line": i + 1}
        if pictures:
            data = f"picture {i}".encode()
            sha = hashlib.sha256(data).hexdigest()
            (images / f"{sha}.jpg").write_bytes(data)
            row |= {"image": f"images/{sha}.jpg", "image_sha256": sha}
        lines.append(json.dumps(row))
    (split / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split / "train.jsonl"


@pytest.fixture
def trainer(monkeypatch, tmp_path) -> FakeTrainer:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeTrainer()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _tune(tmp_path: Path, **kwargs: Any) -> TuneRequest:
    params: dict[str, Any] = {
        "model": VL,
        "data": kwargs.pop("data", None) or _split(tmp_path),
        "output_dir": tmp_path / "tuned",
        "method": "lora",
    }
    return TuneRequest(**(params | kwargs))


def test_a_split_with_pictures_trains_with_the_models_spec(trainer, tmp_path):
    result = run_tune(_tune(tmp_path))
    assert check_named(result, IMAGES_CHECK).outcome is Outcome.PASSED
    assert result.request.env is envs.TRAIN_VISION
    (config,) = trainer.configs
    assert config["images"] == {
        "vision_tokens": 256,
        "template_repo": "google-ai-edge/LiteRT-LM",
        "template_text": BUNDLE_TEMPLATE,
        "template_revision": LFM25_VL_450M.template_revision,
        "template_sha256": LFM25_VL_450M.template_sha256,
        "template_file": TEMPLATE_FILE,
        "processor_files": list(PROCESSOR_FILES),
        "frozen_prefixes": list(LFM25_VL_450M.frozen_prefixes),
        "processor_settings": {"do_image_splitting": False},
        "picture_size": [512, 512],
        "image_token": "<image>",
    }
    assert config["auto_model"] == "AutoModelForImageTextToText"
    assert config["lora_container"] == "language_model"


def test_a_text_split_loads_with_the_rules_class_too(trainer, tmp_path):
    result = run_tune(_tune(tmp_path, data=_split(tmp_path, pictures=False)))
    assert result.request.env is envs.TRAIN
    (config,) = trainer.configs
    assert config["images"] is None
    assert config["auto_model"] == "AutoModelForImageTextToText"


def test_gemmas_config_names_no_loader(trainer, tmp_path, monkeypatch):
    pin_template(monkeypatch)
    run_tune(_tune(tmp_path, model="google/gemma-4-E2B-it"))
    (config,) = trainer.configs
    assert "auto_model" not in config
    assert set(config["images"]) == {
        "vision_tokens",
        "template_repo",
        "template_revision",
        "template_sha256",
        "template_file",
        "processor_files",
        "frozen_prefixes",
    }


def test_declarations_with_its_pictures_are_refused_by_its_name(trainer, tmp_path):
    tools = tmp_path / "tools.json"
    tools.write_text("[]", encoding="utf-8")
    detail = check_named(run_tune(_tune(tmp_path, declarations=tools)), IMAGES_CHECK).detail
    assert "declarations were given" in detail and "LFM2.5-VL" in detail
    assert trainer.calls == []


def test_a_sibling_is_refused_pictures_naming_both_models(trainer, tmp_path):
    detail = check_named(
        run_tune(_tune(tmp_path, model="LiquidAI/LFM2.5-350M")), IMAGES_CHECK
    ).detail
    assert "google/gemma-4-E2B-it" in detail and VL in detail
    assert trainer.calls == []


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------

VISION_TOML = FAKE_TOML + "".join(
    f'\n[[section]]\nmodel_type = "{kind}"\nsection_type = "TFLiteModel"\n'
    f'data_path = "{kind}.tflite"\n'
    for kind in ("vision_encoder", "vision_adapter")
)


def _lfm2(**changes: Any) -> str:
    fields: dict[str, Any] = {
        "start_of_image_token": {"token_str": "<|image_start|>"},
        "end_of_image_token": {"token_str": "<|image_end|>"},
        "patch_width": 16,
        "patch_height": 16,
        "max_num_patches": 1024,
        "pooling_kernel_size": 2,
        "image_tensor_height": 512,
        "image_tensor_width": 512,
        "normalization_mean": [0.5, 0.5, 0.5],
        "normalization_std": [0.5, 0.5, 0.5],
        "normalization_rescale_factor": 1 / 255,
    }
    fields |= changes
    return "llm_model_type: " + json.dumps({"lfm2": fields}) + "\n"


def _graphs(encoder_rows: int = 256, adapter_rows: int = 256) -> dict[str, dict]:
    return {
        "vision_encoder.tflite": {
            "inputs": {"images": [1, 1024, 768]},
            "outputs": {"features": [1, encoder_rows, 3072]},
        },
        "vision_adapter.tflite": {
            "inputs": {"features": [1, adapter_rows, 3072]},
            "outputs": {"mm_embedding": [1, adapter_rows, 1024]},
        },
    }


def _vl_checkpoint(tmp_path: Path) -> Path:
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    for name in PROCESSOR_FILES:
        text = json.dumps({"name": name}) if name == "tokenizer_config.json" else name
        (model / name).write_text(text, encoding="utf-8")
    (model / TEMPLATE_FILE).write_bytes(BUNDLE_TEMPLATE.encode())
    (model / "config.json").write_text("{}", encoding="utf-8")
    record = _record(processor_sha256=processor_digests(model))
    sidecar = {"base_model": VL, "prompt_mode": "runtime_rendered", RECORD_KEY: record}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


@pytest.fixture
def vision_bundle(monkeypatch, tmp_path) -> FakeToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    fake.repack_toml = VISION_TOML
    fake.metadata_extra = _lfm2()
    fake.repack_graphs = _graphs()
    return fake


def _export_request(tmp_path: Path, model: Path, **kwargs: Any) -> ExportRequest:
    return ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",), **kwargs
    )


def test_a_picture_checkpoint_exports_through_the_pooled_extension(tmp_path, vision_bundle):
    model = _vl_checkpoint(tmp_path)
    request = _export_request(tmp_path, model)
    assert request.env is envs.EXPORT_VISION
    result = run_export(request)
    (exported,) = result.exports
    assert exported.ok, exported.check.detail
    (call,) = vision_bundle.exports
    for flag in LFM25_VL_450M.export_flags:
        assert flag in call.argv
    extension = (tmp_path / "out" / EXTENSION_FILE).absolute()
    assert f"{EXTENSION_FLAG}={extension}" in call.argv
    assert extension.read_text(encoding="utf-8") == EXTENSION_SOURCE
    assert f"{models.TEMPLATE_FLAG}={(model / TEMPLATE_FILE).absolute()}" in call.argv
    assert sum(a.startswith(models.TEMPLATE_FLAG) for a in call.argv) == 1
    assert not any(a.startswith("--gemma4_") for a in call.argv)
    vision = exported.vision
    assert vision is not None
    assert vision["max_num_patches"] == 1024
    assert (vision["start_of_image_token"], vision["end_of_image_token"]) == (
        "<|image_start|>",
        "<|image_end|>",
    )
    assert vision["image_tensor_width"] == 512 and vision["pooling_kernel_size"] == 2
    assert (
        vision["encoder_output_rows"],
        vision["adapter_input_rows"],
        vision["adapter_output_rows"],
    ) == (256, 256, 256)
    assert vision["template_sha256"] == LFM25_VL_450M.template_sha256


def _refused(tmp_path: Path) -> str:
    (exported,) = run_export(_export_request(tmp_path, _vl_checkpoint(tmp_path))).exports
    assert exported.check.outcome is Outcome.FAILED
    artifact = Path(exported.check.observed["artifact"])
    assert artifact.with_name(artifact.name + REFUSED_SUFFIX).exists()
    return exported.check.detail


def test_an_encoder_that_gives_more_rows_than_the_adapter_is_refused(tmp_path, vision_bundle):
    """The unpooled export: the encoder's 1024 rows, the adapter's 256 (#3246)."""
    vision_bundle.repack_graphs = _graphs(encoder_rows=1024)
    detail = _refused(tmp_path)
    assert "gives 1024 rows and an adapter that takes 256" in detail
    assert "LiteRT-LM#3246" in detail


def test_rows_other_than_the_trained_soft_tokens_are_refused(tmp_path, vision_bundle):
    vision_bundle.repack_graphs = _graphs(encoder_rows=64, adapter_rows=64)
    assert "gives 64 rows, where the pictures were trained at 256" in _refused(tmp_path)


def test_unreadable_vision_graphs_are_refused(tmp_path, vision_bundle):
    graphs = _graphs()
    graphs["vision_adapter.tflite"]["outputs"]["second"] = [1, 256, 1024]
    vision_bundle.repack_graphs = graphs
    assert "whose rows could not be read" in _refused(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_tensor_width", 768),
        ("pooling_kernel_size", 1),
        ("patch_height", 14),
        ("normalization_mean", [0.485, 0.456, 0.406]),
        ("normalization_rescale_factor", 1.0),
    ],
)
def test_metadata_that_sizes_a_picture_otherwise_is_refused(tmp_path, vision_bundle, field, value):
    vision_bundle.metadata_extra = _lfm2(**{field: value})
    assert f"sets lfm2 {field} {value!r}" in _refused(tmp_path)


def test_a_bundle_at_another_patch_budget_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = _lfm2(max_num_patches=2520)
    assert "sets max_num_patches 2520" in _refused(tmp_path)


def test_a_bundle_typed_gemma4_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = "llm_model_type: " + json.dumps({"gemma4": {}}) + "\n"
    assert "typed gemma4 where lfm2.5-vl needs lfm2" in _refused(tmp_path)


def test_a_bundle_without_the_image_markers_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = _lfm2(end_of_image_token={"token_str": "<image|>"})
    assert "names '<|image_start|>' and '<image|>' as its start and end" in _refused(tmp_path)


@pytest.mark.parametrize(
    "flag",
    [f"{EXTENSION_FLAG}=/elsewhere/ext.py", "--task=text_generation"],
)
def test_a_callers_setting_of_a_flag_litetune_owns_is_refused(tmp_path, flag):
    with pytest.raises(models.FlagRefused, match="trained on pictures"):
        _export_request(tmp_path, _vl_checkpoint(tmp_path), extra_flags=(flag,))


def test_gemmas_export_names_no_extension(tmp_path, monkeypatch):
    from llm_image_fixtures import write_checkpoint

    pin_template(monkeypatch)
    request = _export_request(tmp_path, write_checkpoint(tmp_path / "g" / "model"))
    assert request.picture is GEMMA4_E2B
    assert request.vision_extension_file is None
    assert not any(EXTENSION_FLAG in a for a in request.argv("dynamic_wi8_afp32"))


@pytest.fixture
def text_bundle(vision_bundle) -> FakeToolchain:
    """The export of the checkpoint's text alone: its own template, typed lfm2, no graphs."""
    vision_bundle.repack_toml = FAKE_TOML
    vision_bundle.repack_graphs = {}
    vision_bundle.metadata_extra = 'llm_model_type: {"lfm2": {}}\n'
    vision_bundle.chat_template = VL_TEMPLATE
    vision_bundle.special_tokens = dict(SPECIAL)
    vision_bundle.start_token_embedded = "<|startoftext|>"
    return vision_bundle


def test_its_text_rows_export_through_the_module_that_reads_the_loader(tmp_path, text_bundle):
    """litert-torch 0.11.1 looks the loader up in `transformers.__dict__`, which a lazy
    module fills on first read (`TEXT_EXTENSION_SOURCE`)."""
    request = _export_request(tmp_path, VL)
    assert request.env is envs.EXPORT and request.picture is None
    result = run_export(request)
    (exported,) = result.exports
    assert exported.ok, exported.check.detail
    (call,) = text_bundle.exports
    module = (tmp_path / "out" / TEXT_EXTENSION_FILE).absolute()
    assert [a for a in call.argv if a.startswith(EXTENSION_FLAG)] == [f"{EXTENSION_FLAG}={module}"]
    assert module.read_text(encoding="utf-8") == TEXT_EXTENSION_SOURCE
    assert "transformers.AutoModelForImageTextToText\n" in TEXT_EXTENSION_SOURCE
    assert "--task=text_generation" in call.argv
    assert not (tmp_path / "out" / EXTENSION_FILE).exists()
    assert "AutoModelForImageTextToText" in identify(VL).export_extension_reason


def test_a_module_of_its_own_in_the_way_is_not_replaced(tmp_path, text_bundle):
    module = tmp_path / "out" / TEXT_EXTENSION_FILE
    module.parent.mkdir(parents=True)
    module.write_text("print('mine')\n", encoding="utf-8")
    result = run_export(_export_request(tmp_path, VL))
    assert result.exports == [] and text_bundle.exports == []
    assert module.read_text(encoding="utf-8") == "print('mine')\n"
    (check,) = [c for c in result.checks.checks if c.name == "export extension"]
    assert check.outcome is Outcome.FAILED
    assert "this checkpoint is exported with could not be written" in check.detail


def test_a_callers_module_for_its_text_rows_is_refused(tmp_path):
    with pytest.raises(models.FlagRefused, match="sets --extension_modules for lfm2.5-vl"):
        _export_request(tmp_path, VL, extra_flags=(f"{EXTENSION_FLAG}=/elsewhere/ext.py",))


def _text_checkpoint(tmp_path: Path, record: dict[str, Any]) -> Path:
    """A text checkpoint of LFM2.5-VL-450M as `tune` writes one, with no picture record."""
    model = tmp_path / "text" / "model"
    model.mkdir(parents=True)
    config = {"model_type": "lfm2_vl", "_name_or_path": VL}
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    # A text run keeps its training template as the checkpoint's own `chat_template.jinja`;
    # `TEMPLATE_FILE` is a picture run's, which a checkpoint with no picture record must not keep.
    (model / "chat_template.jinja").write_bytes(BUNDLE_TEMPLATE.encode())
    sidecar = {"base_model": VL, "prompt_mode": "runtime_rendered", **record}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


def test_a_metadata_override_is_refused_for_a_checkpoint_trained_with_declarations(tmp_path):
    """The exporter puts the override in place of the metadata the packaged template is
    written into, so the bundle would carry the override's template."""
    model = _text_checkpoint(tmp_path, {"declarations_sha256": "sha256:ab"})
    override = f"{models.METADATA_OVERRIDE_FLAG}=/mine.pbtext"
    with pytest.raises(models.FlagRefused, match="trained with tool declarations") as refused:
        _export_request(tmp_path, model, extra_flags=(override,))
    assert models.METADATA_OVERRIDE_FLAG in str(refused.value)


@pytest.mark.parametrize("value", ["", "none", "None", "NONE"])
def test_a_metadata_override_the_exporter_reads_as_off_is_not_refused(tmp_path, value):
    model = _text_checkpoint(tmp_path, {"declarations_sha256": "sha256:ab"})
    request = _export_request(
        tmp_path, model, extra_flags=(f"{models.METADATA_OVERRIDE_FLAG}={value}",)
    )
    assert request.images_problem is None
    template = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    assert template == [
        f"{models.TEMPLATE_FLAG}={models.packaged_template(models.LFM2_VL_CANONICAL_TEMPLATE)}"
    ]


def test_a_picture_checkpoint_names_the_pooled_extension_alone(tmp_path):
    request = _export_request(tmp_path, _vl_checkpoint(tmp_path))
    named = [a for a in request.argv("dynamic_wi8_afp32") if a.startswith(EXTENSION_FLAG)]
    assert named == [f"{EXTENSION_FLAG}={(tmp_path / 'out' / EXTENSION_FILE).absolute()}"]
    assert request.extension_to_write == (
        (tmp_path / "out" / EXTENSION_FILE).absolute(),
        EXTENSION_SOURCE,
    )


def test_a_decision_on_its_text_rows_exports_through_the_module_too(tmp_path):
    """A decision smoke on 2026-12-23 trained, converted and verified this way
    (lora_project/measurements/2026-12-23-vlm-tune-spike/part1b/)."""
    from litetune.decisions import decision_from

    asked = decision_from({"type": "noul", "question": "Is it about a card?"}, "q")
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": "lfm2_vl"}), encoding="utf-8")
    sidecar = {"base_model": VL, "decision": asked.as_dict(), "decision_sha256": asked.digest()}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    request = _export_request(tmp_path, model)
    module = (tmp_path / "out" / TEXT_EXTENSION_FILE).absolute()
    assert f"{EXTENSION_FLAG}={module}" in request.extra_flags
    assert f"{export.PREFILL_FLAG}={export.DECISION_PREFILL_LENGTHS}" in request.extra_flags
    assert request.extension_to_write == (module, TEXT_EXTENSION_SOURCE)


def test_no_other_rule_names_an_export_module(tmp_path):
    assert {r.family for r in models.RULES if r.export_extension} == {
        "lfm2.5-vl",
        "smolvlm2",
        "internvl3",
    }
    assert identify(VL).as_dict()["export_extension"] == TEXT_EXTENSION_FILE
    assert "export_extension" not in identify("LiquidAI/LFM2.5-350M").as_dict()
    request = _export_request(tmp_path, "LiquidAI/LFM2.5-350M")
    assert request.extension_to_write is None
    assert not any(EXTENSION_FLAG in a for a in request.extra_flags)


def test_the_repack_reads_graphs_only_for_a_spec_that_counts_rows():
    assert export._graph_rows({}) == {
        "encoder_output_rows": None,
        "adapter_input_rows": None,
        "adapter_output_rows": None,
    }
    assert GEMMA4_E2B.encoder_rows is None
    assert LFM25_VL_450M.encoder_rows == 256


def _tools(tmp_path: Path) -> Path:
    tools = tmp_path / "tools.json"
    declared = {
        "type": "function",
        "function": {
            "name": "turn_on_flashlight",
            "description": "Turns the flashlight on.",
            "parameters": {"type": "OBJECT"},
        },
    }
    tools.write_text(json.dumps([declared]), encoding="utf-8")
    return tools


def _call_split(tmp_path: Path) -> Path:
    split = tmp_path / "calls"
    split.mkdir()
    rows = [
        {
            "prompt": f"light {i}",
            "completion": "<|tool_call_start|>[turn_on_flashlight()]<|tool_call_end|>",
            "target": {"name": "turn_on_flashlight", "args": {}},
            "source_line": i + 1,
        }
        for i in range(8)
    ]
    (split / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return split / "train.jsonl"


def test_declarations_for_its_text_rows_train_through_the_packaged_template(trainer, tmp_path):
    from litetune.prompt_mode import PromptMode

    request = _tune(
        tmp_path,
        data=_call_split(tmp_path),
        declarations=_tools(tmp_path),
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    result = run_tune(request)
    failed = [c.detail for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [] and result.request.env is envs.TRAIN
    (config,) = trainer.configs
    assert config["chat_template"] == BUNDLE_TEMPLATE
    assert config["call_probe"]["text"].startswith("<|tool_call_start|>[")
    assert "chat_template" not in result.as_dict()["request"]


def test_the_script_trains_and_keeps_the_template_it_is_handed(tmp_path):
    """The script renders a run with declarations through the spec's template and writes the
    checkpoint with it as its own, which the reference and `convert` then read."""
    import test_tune
    from test_tune import run_real_script

    from litetune.prompt_mode import PromptMode, PromptModeDecision

    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "torch.py").write_text(test_tune._STUB_TORCH, encoding="utf-8")
    saved = '(Path(path) / "tokenizer.json").write_text("{}", encoding="utf-8")'
    assert test_tune._STUB_TRANSFORMERS.count(saved) == 1
    transformers = test_tune._STUB_TRANSFORMERS.replace(
        saved,
        saved
        + "\n        if getattr(self, 'chat_template', None):\n"
        + "            (Path(path) / 'chat_template.jinja').write_text(self.chat_template)\n",
    )
    (stubs / "transformers.py").write_text(
        transformers + "\n\nAutoModelForImageTextToText = AutoModelForCausalLM\n", "utf-8"
    )
    (stubs / "peft.py").write_text(test_tune._STUB_PEFT, encoding="utf-8")
    tools = _tools(tmp_path)
    request = _tune(tmp_path, data=_split(tmp_path, pictures=False), declarations=tools)
    proc = run_real_script(
        request,
        (stubs, tmp_path / "stub.log"),
        decision=PromptModeDecision(PromptMode.RUNTIME_RENDERED, "given", "runtime_rendered"),
        declarations=json.loads(tools.read_text()),
        declarations_sha256="0" * 64,
    )
    assert proc.returncode == 0, proc.stderr
    assert (request.model_dir / "chat_template.jinja").read_text() == BUNDLE_TEMPLATE


def test_a_prerendered_run_with_declarations_is_handed_no_template(tmp_path):
    """Its prompts never go through a chat template: the spec carries none."""
    from litetune.prompt_mode import PromptMode, PromptModeDecision

    request = _tune(tmp_path, data=_call_split(tmp_path), declarations=_tools(tmp_path))
    decided = {
        mode: request.config(
            tmp_path / "metrics.json",
            decision=PromptModeDecision(mode, "given", mode.value),
            declarations=json.loads(_tools(tmp_path).read_text()),
        )
        for mode in (PromptMode.PRERENDERED, PromptMode.RUNTIME_RENDERED)
    }
    assert "chat_template" not in decided[PromptMode.PRERENDERED]
    assert decided[PromptMode.RUNTIME_RENDERED]["chat_template"] == BUNDLE_TEMPLATE


def test_a_text_run_without_declarations_trains_through_the_checkpoints_own(trainer, tmp_path):
    run_tune(_tune(tmp_path, data=_split(tmp_path, pictures=False)))
    (config,) = trainer.configs
    assert "chat_template" not in config


# ---------------------------------------------------------------------------
# verify: what the float reference is given
# ---------------------------------------------------------------------------


def test_the_reference_loads_with_the_rules_class_and_the_spec_settings():
    from litetune.evaluate import HuggingFaceBackend

    picture = ({"path": "p.jpg", "sha256": "0" * 64},)
    vl = HuggingFaceBackend(model=VL, images=picture, template="t", vision_tokens=256)
    spec = vl._spec_inputs(["q"])
    assert spec["auto_model"] == "AutoModelForImageTextToText"
    assert spec["picture"] == dict(LFM25_VL_450M.script)
    text = HuggingFaceBackend(model=VL)._spec_inputs(["q"])
    assert text["auto_model"] == "AutoModelForImageTextToText" and "picture" not in text
    gemma = HuggingFaceBackend(
        model="google/gemma-4-E2B-it", images=picture, template="t", vision_tokens=280
    )._spec_inputs(["q"])
    assert "auto_model" not in gemma and "picture" not in gemma


def test_a_decision_reference_loads_with_the_rules_class():
    from litetune import decision_verify

    assert decision_verify._auto_model(VL) == {"auto_model": "AutoModelForImageTextToText"}
    assert decision_verify._auto_model("LiquidAI/LFM2.5-350M") == {}
    assert decision_verify._auto_model("google/gemma-4-E2B-it") == {}


def _verify(tmp_path: Path, **kwargs: Any):
    from test_llm_images_verify import _pair
    from test_llm_images_verify import _split as _heldout

    from litetune.verify import VerifyRequest, run_verify

    request = VerifyRequest(
        model=tmp_path / "out" / "model.litertlm",
        reference=str(_vl_checkpoint(tmp_path)),
        data=_heldout(tmp_path),
        scorer="exact-text",
        **kwargs,
    )
    return run_verify(request, backends=_pair())


def test_its_pictures_are_measured_with_what_its_checkpoint_recorded(tmp_path):
    from test_llm_images_verify import _check

    from litetune.verify import PICTURES_CHECK, Status

    result = _verify(tmp_path)
    assert result.status is not Status.FAILED_HARNESS, result.manifest["checks"]
    assert _check(result, PICTURES_CHECK).outcome is Outcome.PASSED
    pictures = result.manifest["harness"]["pictures"]
    assert pictures["vision_tokens"] == 256
    assert pictures["template_sha256"] == LFM25_VL_450M.template_sha256


def test_verify_refuses_declarations_with_its_pictures_by_its_name(tmp_path):
    from test_llm_images_verify import _check

    from litetune.verify import PICTURES_CHECK, Status

    tools = tmp_path / "tools.json"
    tools.write_text("[]", encoding="utf-8")
    result = _verify(tmp_path, declarations=tools)
    assert result.status is Status.FAILED_HARNESS
    assert "litetune trains LFM2.5-VL on pictures" in _check(result, PICTURES_CHECK).detail


# ---------------------------------------------------------------------------
# tune: the script, against test_llm_images_tune's stubs
# ---------------------------------------------------------------------------


@pytest.fixture
def vl_stubs(tmp_path):
    """`test_llm_images_tune`'s stubs, taught LFM2.5-VL's placeholder, names and loader."""
    import test_llm_images_tune as stubs

    root = tmp_path / "stubs"
    (root / "PIL").mkdir(parents=True)
    (root / "torch.py").write_text(stubs._STUB_TORCH_IMAGES, encoding="utf-8")
    (root / "transformers.py").write_text(stubs._STUB_TRANSFORMERS_IMAGES, encoding="utf-8")
    (root / "peft.py").write_text(stubs._STUB_PEFT, encoding="utf-8")
    (root / "PIL" / "__init__.py").write_text(stubs._STUB_PIL, encoding="utf-8")
    (root / "huggingface_hub.py").write_text(stubs._STUB_HUB, encoding="utf-8")
    return root, tmp_path / "stub.log"


def _run_script(tmp_path: Path, vl_stubs, extra_env: dict[str, str] | None = None):
    from test_tune import run_real_script

    from litetune.prompt_mode import PromptMode, PromptModeDecision

    template = tmp_path / "vl.chat_template.jinja"
    template.write_bytes(VL_TEMPLATE.encode("utf-8"))
    request = _tune(tmp_path, trains_pictures=True, env=envs.TRAIN_VISION)
    proc = run_real_script(
        request,
        vl_stubs,
        decision=PromptModeDecision(PromptMode.RUNTIME_RENDERED, "inferred", "bare prompts"),
        lora_container="language_model",
        extra_env={
            "LITETUNE_STUB_TEMPLATE": str(template),
            "LITETUNE_STUB_IMAGE_TOKEN": "<image>",
            "LITETUNE_STUB_LFM": "1",
            **(extra_env or {}),
        },
    )
    return request, proc


def test_the_script_trains_its_pictures_as_its_bundle_takes_them(tmp_path, vl_stubs):
    from test_tune import stub_log

    request, proc = _run_script(tmp_path, vl_stubs)
    assert proc.returncode == 0, proc.stderr
    log = stub_log(vl_stubs)
    # The spec carries the template; nothing is fetched.
    assert [e for e in log if e["event"] == "hub"] == []
    assert {e["class"] for e in log if e["event"] == "load_model"} == {
        "AutoModelForImageTextToText"
    }
    processed = [e for e in log if e["event"] == "processor"]
    assert len(processed) == 8
    # One 512x512 picture, never split into tiles, and the budget left as the processor's.
    assert all(e["do_image_splitting"] is False for e in processed)
    assert all(e["max_soft_tokens"] == 140 for e in processed)
    resized = [e for e in log if e["event"] == "resize"]
    assert len(resized) == 8 and all(
        e == {"event": "resize", "size": [512, 512], "resample": 2} for e in resized
    )
    metrics = json.loads((request.output_dir / "metrics.json").read_text())
    frozen = metrics["images"]["frozen"]
    assert set(frozen["per_prefix"]) == set(LFM25_VL_450M.frozen_prefixes)
    assert all(n == 1 for n in frozen["per_prefix"].values())
    record = llm_images.image_record(request.model_dir)
    assert record is not None and record["vision_tokens"] == 256
    assert record["template_sha256"] == LFM25_VL_450M.template_sha256


def test_a_processor_that_keeps_splitting_stops_training(tmp_path, vl_stubs):
    _, proc = _run_script(tmp_path, vl_stubs, {"LITETUNE_STUB_STICKY_SPLIT": "1"})
    assert proc.returncode != 0
    assert "kept do_image_splitting True where False was set" in proc.stderr


def test_a_picture_over_its_budget_stops_training(tmp_path, vl_stubs):
    _, proc = _run_script(tmp_path, vl_stubs, {"LITETUNE_STUB_SOFT": "257"})
    assert proc.returncode != 0
    assert "257 image tokens, where a picture is between one and 256" in proc.stderr


def test_the_reference_script_sends_its_pictures_as_tune_trained_them(tmp_path, monkeypatch):
    from test_llm_images_verify import _run_reference_main

    extra = {"picture": dict(LFM25_VL_450M.script), "auto_model": "AutoModelForImageTextToText"}
    namespace, seen, _ = _run_reference_main(tmp_path, monkeypatch, extra_spec=extra)
    assert namespace["main"]() == 0
    assert seen["model_class"] == "AutoModelForImageTextToText"
    assert seen["resize"] == ([512, 512], 2)
    assert seen["splitting"] is False
    # The budget is the processor's own: the spec sets only what it names.
    assert seen["processor"][0]["budget"] == 140


def test_gemmas_reference_script_is_what_it_was(tmp_path, monkeypatch):
    from test_llm_images_verify import _run_reference_main

    namespace, seen, _ = _run_reference_main(tmp_path, monkeypatch)
    assert namespace["main"]() == 0
    assert seen["model_class"] == "AutoModelForCausalLM"
    assert "resize" not in seen and seen["splitting"] is True


def test_the_template_as_the_exporter_writes_it_is_the_trained_one(tmp_path, vision_bundle):
    """litert-torch 0.11.1 takes `{% generation %}` out of the template it embeds
    (`export.as_exporter_writes`); the checkpoint's own has two such tags, and the
    packaged one none, so the bundle carries its bytes."""
    assert export.as_exporter_writes(VL_TEMPLATE) != VL_TEMPLATE
    assert export.as_exporter_writes(BUNDLE_TEMPLATE) == BUNDLE_TEMPLATE
    vision_bundle.template_embedded = lambda text: export.as_exporter_writes(text or "")
    (exported,) = run_export(_export_request(tmp_path, _vl_checkpoint(tmp_path))).exports
    assert exported.ok, exported.check.detail
    carried = hashlib.sha256(BUNDLE_TEMPLATE.encode()).hexdigest()
    assert exported.vision is not None and exported.vision["template_sha256"] == carried


def test_a_template_edited_otherwise_is_refused(tmp_path, vision_bundle):
    vision_bundle.template_embedded = lambda text: export.as_exporter_writes(text or "") + " "
    assert "the pictures were trained with" in _refused(tmp_path)


def test_gemmas_pinned_template_is_written_as_it_is():
    gemma = _fixture("litert-community-gemma-4-e2b-it-b3ca0d2.chat_template.jinja")
    assert hashlib.sha256(gemma.encode()).hexdigest() == llm_images.TEMPLATE_SHA256
    assert export.as_exporter_writes(gemma) == gemma


def test_the_stock_exporters_vision_graphs_are_refused(tmp_path, vision_bundle):
    """litert-torch 0.11.1's own `lfm2_vl` export: an encoder of 1024 rows of 768, an
    adapter that takes them and pools them to 256 (`vision_exportable.py`)."""
    vision_bundle.repack_graphs = {
        "vision_encoder.tflite": {
            "inputs": {"images": [1, 1024, 768]},
            "outputs": {"features": [1, 1024, 768]},
        },
        "vision_adapter.tflite": {
            "inputs": {"features": [1, 1024, 768]},
            "outputs": {"mm_embedding": [1, 256, 1024]},
        },
    }
    assert "gives 1024 rows and an adapter that takes 1024 and gives 256" in _refused(tmp_path)


def test_an_adapter_that_takes_more_rows_than_the_encoder_gives_is_refused(tmp_path, vision_bundle):
    graphs = _graphs()
    graphs["vision_adapter.tflite"]["inputs"] = {"features": [1, 1024, 768]}
    vision_bundle.repack_graphs = graphs
    assert "gives 256 rows and an adapter that takes 1024 and gives 256" in _refused(tmp_path)


# ---------------------------------------------------------------------------
# verify on the tool path: the template the reference renders with
# ---------------------------------------------------------------------------

DECLARED = [{"type": "function", "function": {"name": "turn_on_flashlight", "description": "d"}}]


def _tool_backends(tmp_path: Path, reference: str, declarations: list | None = DECLARED):
    from litetune.prompt_mode import PromptMode
    from litetune.verify import VerifyRequest, build_backends

    request = VerifyRequest(
        model=tmp_path / "out" / "model.litertlm",
        reference=reference,
        data=tmp_path / "heldout.jsonl",
        scorer="tool-call",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    return build_backends(request, declarations)


def test_the_base_is_measured_on_the_tool_path_through_the_bundles_template(tmp_path):
    """Its own template writes the day's date with tools, the bundle's none: both sides
    render what the runtime is sent."""
    pair = _tool_backends(tmp_path, VL)
    assert pair.reference.declarations == DECLARED
    assert pair.reference.chat_template == BUNDLE_TEMPLATE
    assert pair.rendering.chat_template == BUNDLE_TEMPLATE


def test_a_run_trained_without_declarations_is_measured_through_the_bundles_template(tmp_path):
    pair = _tool_backends(tmp_path, str(_text_checkpoint(tmp_path, {})))
    assert pair.reference.chat_template == BUNDLE_TEMPLATE
    assert pair.rendering.chat_template == BUNDLE_TEMPLATE


def test_a_run_trained_with_declarations_keeps_its_own_template(tmp_path):
    """Its own is the bundle's, kept by `tune`: the rendering check compares it."""
    model = _text_checkpoint(tmp_path, {"declarations_sha256": "sha256:ab"})
    pair = _tool_backends(tmp_path, str(model))
    assert pair.reference.chat_template is None and pair.rendering.chat_template is None


def test_text_rows_off_the_tool_path_keep_the_checkpoints_own(tmp_path):
    pair = _tool_backends(tmp_path, VL, declarations=None)
    assert pair.reference.chat_template is None and pair.rendering.chat_template is None


def test_another_lfm_keeps_its_own_template_on_the_tool_path(tmp_path):
    pair = _tool_backends(tmp_path, "LiquidAI/LFM2.5-350M")
    assert pair.reference.declarations == DECLARED
    assert pair.reference.chat_template is None and pair.rendering.chat_template is None


def test_the_reference_is_sent_the_template_only_where_it_has_one(monkeypatch):
    from test_llm_images_verify import SpecEnv

    from litetune.evaluate import _HF_GENERATE_SCRIPT, HuggingFaceBackend

    monkeypatch.setattr(HuggingFaceBackend, "_ensure_env", lambda self, events: None)
    for template in (BUNDLE_TEMPLATE, None):
        env = SpecEnv()
        backend = HuggingFaceBackend(model="m", env=env, chat_template=template)
        backend.generate(["one"])
        (spec,) = env.specs
        assert spec.get("chat_template") == template
        assert ("chat_template" in spec) is (template is not None)
        digest = backend.describe().get("chat_template_sha256")
        assert digest == (LFM25_VL_450M.template_sha256 if template else None)
    assert 'tok.chat_template = spec["chat_template"]' in _HF_GENERATE_SCRIPT


def test_the_rendering_check_renders_the_reference_with_the_template_it_is_sent(
    tmp_path, monkeypatch
):
    import types

    from test_rendering import _run_script

    from litetune.rendering import _REFERENCE_SCRIPT

    class Tokenizer:
        chat_template = "own"

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [len(word) for word in text.split()]}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
            return f"{self.chat_template} {messages[-1]['content']}"

    module: Any = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model: Tokenizer())
    for sent, rendered in ((None, "own hi"), ("bundle", "bundle hi")):
        spec = {"model": "m", "prompts": ["hi"], **({"chat_template": sent} if sent else {})}
        written = _run_script(
            _REFERENCE_SCRIPT, tmp_path, monkeypatch, {"transformers": module}, spec
        )
        assert written[0]["rendered"] == rendered


def test_the_rendering_check_sends_the_reference_the_template_only_where_it_has_one(
    monkeypatch, tmp_path
):
    from dataclasses import replace

    from test_rendering import _answering_run, _probe

    for template in (BUNDLE_TEMPLATE, None):
        seen: list[dict] = []
        probe = replace(_probe(monkeypatch, tmp_path, _answering_run(seen)), chat_template=template)
        probe.observe(["hi"])
        runtime, reference = seen
        assert "chat_template" not in runtime, "the runtime renders with the bundle's own"
        assert reference.get("chat_template") == template
        assert ("chat_template" in reference) is (template is not None)
