"""NVIDIA Nemotron 3.5 Bolt E2B and E4B: Gemma 4 checkpoints under another publisher's name.

Their `config.json` declares `model_type: gemma4`, but a Hub id names no Gemma, so
until these rules a Bolt id had no family at all: `tune` handed peft the bare
projection list, which on Gemma 4 stops in `get_peft_model`, and a checkpoint
`tune` wrote fell to the generic `gemma-4` rule, whose template override is
unknown.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from minijinja_runtime import minijinja_render

from litetune import models
from litetune.models import identify, plan_export

BOLT_E2B = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
BOLT_E4B = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def _rule(family: str) -> models.ModelRules:
    return next(r for r in models.RULES if r.family == family)


@pytest.mark.parametrize(
    "model, family",
    [
        (BOLT_E2B, "nemotron-3.5-bolt-e2b"),
        (BOLT_E4B, "nemotron-3.5-bolt-e4b"),
        ("/models/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/", "nemotron-3.5-bolt-e2b"),
    ],
)
def test_the_bf16_checkpoints_are_recognised(model, family):
    rules = identify(model)
    assert rules is not None
    assert rules.family == family


@pytest.mark.parametrize(
    "model",
    [
        # GGUF files only.
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash",
        # A Qwen3-typed draft model whose name begins with the E4B checkpoint's.
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash",
        # Repacks that keep the checkpoint's name (`repack_guard`).
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-GGUF",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-FP8",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16-NVFP4",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-AWQ",
        "someone/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-4bit",
    ],
)
def test_the_other_bolt_repositories_are_not_claimed(model):
    assert identify(model) is None


@pytest.mark.parametrize(
    "base, family",
    [(BOLT_E2B, "nemotron-3.5-bolt-e2b"), (BOLT_E4B, "nemotron-3.5-bolt-e4b")],
)
def test_a_checkpoint_tune_wrote_is_bolt_and_not_the_generic_gemma_4(tmp_path, base, family):
    """The config alone says `gemma4`, which the variant-unknown `gemma-4` rule takes."""
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert identify(str(checkpoint)).family == "gemma-4"

    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": base}), encoding="utf-8")
    rules = identify(str(checkpoint))
    assert rules is not None
    assert rules.family == family


@pytest.mark.parametrize(
    "model, variant",
    [(BOLT_E2B, "E2B"), (BOLT_E4B, "E4B")],
)
def test_the_export_gets_gemma_4s_flags_for_its_own_variant(model, variant):
    template = f"--jinja_chat_template_override=litert-community/gemma-4-{variant}-it-litert-lm"
    plan = plan_export(model, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    assert set(plan.added) == {"--externalize_embedder", template}


@pytest.mark.parametrize(
    "bolt, gemma",
    [("nemotron-3.5-bolt-e2b", "gemma-4-e2b"), ("nemotron-3.5-bolt-e4b", "gemma-4-e4b")],
)
def test_bolt_is_its_gemma_4_variant_but_for_its_name_and_one_limitation(bolt, gemma):
    """Every other field -- flags, stop tokens, the text-tower scope, LoRA slots -- is the base's.

    Compared whole, so a field added to `_gemma4` later reaches Bolt or fails here.
    """
    mine, base = _rule(bolt), _rule(gemma)
    assert mine.limitations == (*base.limitations, models._BOLT_TEMPLATE_LIMITATION)
    assert mine.repack_guard and not base.repack_guard
    # Gemma 4's runtime path and call syntax, with a bundle template of its own:
    # Bolt's chat template writes two turns otherwise than Google's
    # (test_the_bundle_template_renders_what_bolts_own_renders).
    assert mine.wire_format == base.wire_format == "gemma4" and mine.renders_declarations
    assert mine.tool_path_template == models.BOLT_TOOL_TEMPLATE
    assert base.tool_path_template == models.GEMMA4_TOOL_TEMPLATE
    assert mine.tool_path_reason == models._BOLT_TOOL_PATH_REASON
    renamed = dataclasses.replace(
        mine,
        family=base.family,
        patterns=base.patterns,
        limitations=base.limitations,
        repack_guard=base.repack_guard,
        tool_path_reason=base.tool_path_reason,
        tool_path_template=base.tool_path_template,
    )
    assert renamed == base


def test_the_template_limitation_reaches_the_report():
    record = models.report(BOLT_E2B)
    assert record["known"] is True
    assert models._BOLT_TEMPLATE_LIMITATION in record["limitations"]
    assert "conversational_mode" in models._BOLT_TEMPLATE_LIMITATION
    assert models.limitations_for(BOLT_E4B)[-1] == models._BOLT_TEMPLATE_LIMITATION
    assert models._BOLT_TEMPLATE_LIMITATION not in models.limitations_for("google/gemma-4-E2B-it")


def test_a_base_with_lora_slots_is_exported_for_e2b_only():
    """As for the Gemma 4 variants: the export with slots was run for E2B, attention only."""
    e2b, e4b = identify(BOLT_E2B), identify(BOLT_E4B)
    assert e2b.lora_slots_exporter == "export_hf"
    assert e2b.lora_mlp_refused
    assert e4b.lora_slots_exporter is None
    assert not e4b.lora_base_vision and not e4b.lora_base_audio


@pytest.mark.parametrize(
    "folder, family",
    [
        ("NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", "nemotron-3.5-bolt-e2b"),
        (
            "models--nvidia--NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/snapshots/45cdd367",
            "nemotron-3.5-bolt-e4b",
        ),
    ],
)
def test_a_download_with_no_record_is_bolt_by_its_folder(tmp_path, folder, family):
    """A plain download carries Gemma 4's config.json and no litetune.json: its path names it."""
    checkpoint = tmp_path / folder
    checkpoint.mkdir(parents=True)
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rules = identify(str(checkpoint))
    assert rules is not None
    assert rules.family == family
    assert models._BOLT_TEMPLATE_LIMITATION in rules.limitations


def test_pictures_and_clips_are_read_for_both_bolts_as_models_of_their_own():
    """Both Bolts have Gemma 4's towers (E2B's and E4B's), and each is a picture and an audio
    model of its own (`llm_images.BOLT_E2B`, `BOLT_E4B`), not another id of Gemma 4's."""
    from litetune.llm_audio import audio_spec_for, is_audio_model, split_media_for
    from litetune.llm_images import (
        BOLT_E2B as BOLT_E2B_SPEC,
    )
    from litetune.llm_images import (
        BOLT_E4B as BOLT_E4B_SPEC,
    )
    from litetune.llm_images import image_family_spec, is_image_model, picture_spec_for

    for model, spec in ((BOLT_E2B, BOLT_E2B_SPEC), (BOLT_E4B, BOLT_E4B_SPEC)):
        assert is_image_model(model) and is_audio_model(model)
        assert picture_spec_for(model) is spec and audio_spec_for(model) is spec
        assert image_family_spec(model) is spec
        assert split_media_for(model) == ("image", "audio")


@pytest.mark.parametrize("pictures, audio", [(True, False), (False, True)])
def test_the_adapter_refusal_names_the_families_trained_on_that_medium(tmp_path, pictures, audio):
    """Of the families whose base with LoRA slots keeps the encoder
    (`models.lora_vision_base_families`, `lora_audio_base_families`), those trained on the
    medium: Bolt E2B's and Gemma 4 E2B's. Gemma 4 E4B's is not among them."""
    from litetune import tune

    request = tune.TuneRequest(
        model="google/gemma-4-E4B-it",
        data=tmp_path / "train.jsonl",
        output_dir=tmp_path / "tuned",
        method="lora",
        delivery="adapter",
    )
    refused = tune._refuse_adapter_delivery(
        request, identify("google/gemma-4-E4B-it"), pictures=pictures, audio=audio
    )
    assert refused is not None
    assert "only for nemotron-3.5-bolt-e2b, gemma-4-e2b;" in refused.detail


@pytest.mark.parametrize("model", [BOLT_E2B, BOLT_E4B])
def test_onnx_takes_bolt_through_mobius_as_gemma_4(model):
    from litetune import onnx_convert
    from litetune.onnx_mobius import MobiusPath

    family = identify(model).family
    assert onnx_convert.family_refusal(family, model) is None
    size = onnx_convert.size_of(model)
    assert size is not None and size.family == family and size.model_type == "gemma4"
    assert isinstance(size.exporter, MobiusPath) and size.exporter.spec.model == model


# -- the tool path ---------------------------------------------------------------
#
# Bolt's own chat template (`models.BOLT_TEMPLATE_SHA256`) is not committed here;
# `fixtures/nemotron-3.5-bolt-a72c56a.renderings.json` holds what it renders,
# through Jinja2 as transformers does, for the turns training and the runtime
# produce, each with the same conversation as LiteRT-LM hands it to the bundle's
# template (tests/fixtures/README.md).

RENDERINGS = Path(__file__).parent / "fixtures" / "nemotron-3.5-bolt-a72c56a.renderings.json"
GOOGLE = Path(__file__).parent / "fixtures" / "gemma-4-e2b-it-3e22461.chat_template.jinja"
_RECORDED = json.loads(RENDERINGS.read_text(encoding="utf-8"))
# The turns LiteRT-LM's Gemma 4 file writes otherwise than Bolt's own template:
# a model message's text with its calls, and a system message ahead of the
# declarations. Every other case renders alike through it. Gemma 4's tool
# template edits the second away, as Google's template writes it too.
TEXT_BEFORE_CALLS = {c["name"] for c in _RECORDED["cases"] if "text before a call" in c["name"]}
SYSTEM_AND_DECLARATIONS = {
    "runtime system message and declarations",
    "runtime thinking, system message and declarations",
}


def _cases(names=None):
    return [
        pytest.param(c, id=c["name"])
        for c in _RECORDED["cases"]
        if c["bos_token"] == "" and (names is None or c["name"] in names)
    ]


def _bundle(name: str = models.BOLT_TOOL_TEMPLATE) -> str:
    return models.canonical_template_text(name)


def _context(case: dict) -> dict:
    context = {} if case["tools"] is None else {"tools": case["tools"]}
    if case.get("enable_thinking"):
        context["enable_thinking"] = True
    return context


def _served(template: str, case: dict) -> str:
    context = _context(case)
    return minijinja_render(
        template,
        case["runtime_messages"],
        add_generation_prompt=case["add_generation_prompt"],
        **context,
    )


def _jinja2(source: str, case: dict) -> str:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    context = _context(case)
    return env.from_string(source).render(
        messages=case["messages"],
        bos_token=case["bos_token"],
        add_generation_prompt=case["add_generation_prompt"],
        **context,
    )


def test_the_renderings_are_of_the_template_the_checkpoints_ship():
    template = _RECORDED["template"]
    assert template["sha256"] == models.BOLT_TEMPLATE_SHA256
    assert template["repository"] == BOLT_E2B
    assert template["revision"].startswith("a72c56a6")
    # The runtime cases go through calls, responses and the turns after them.
    names = {c["name"] for c in _RECORDED["cases"]}
    assert {"runtime call, response as a mapping", "runtime text before a call"} <= names
    assert len(TEXT_BEFORE_CALLS) == 4
    # The sets the tests below are parametrized over name recorded cases.
    assert SYSTEM_AND_DECLARATIONS <= names


@pytest.mark.parametrize("case", _cases())
def test_the_bundle_template_renders_what_bolts_own_renders(case):
    """What the runtime renders from a Bolt tool-path bundle (MiniJinja, content as
    parts, a tool's response as LiteRT-LM hands it) is what Bolt's own template
    renders for the same conversation -- for the prompt and call training renders,
    and for every turn after it."""
    assert _served(_bundle(), case) == case["rendered"]


@pytest.mark.parametrize("case", _cases(TEXT_BEFORE_CALLS))
def test_gemma_4s_tool_template_renders_text_before_calls_otherwise(case):
    """Why Bolt does not carry `GEMMA4_TOOL_TEMPLATE`: on these turns it serves a
    prompt Bolt's own template does not render."""
    assert _served(_bundle(models.GEMMA4_TOOL_TEMPLATE), case) != case["rendered"]


@pytest.mark.parametrize(
    "case", _cases({c["name"] for c in _RECORDED["cases"]} - TEXT_BEFORE_CALLS)
)
def test_gemma_4s_tool_template_renders_every_other_turn_as_bolts(case):
    """On every other turn it renders as Bolt's own, a system message ahead of the
    declarations included: Bolt's own edit reaches only the turn above."""
    assert _served(_bundle(models.GEMMA4_TOOL_TEMPLATE), case) == case["rendered"]


@pytest.mark.parametrize("case", _cases())
def test_bolts_own_template_differs_from_googles_on_text_before_calls_only(case):
    """Google's template, rendered as Bolt's was, gives Bolt's rendering on every case
    but an assistant's text with its calls (`_BOLT_TEMPLATE_LIMITATION`)."""
    google = _jinja2(GOOGLE.read_text(encoding="utf-8"), case)
    assert (google == case["rendered"]) is (case["name"] not in TEXT_BEFORE_CALLS)


def test_bolt_writes_the_text_before_its_calls():
    (case,) = [c for c in _RECORDED["cases"] if c["name"] == "runtime text before a call"]
    assert case["rendered"].endswith(
        '<|turn>model\nSending it.<|tool_call>call:send_email{subject:<|"|>Hi<|"|>,'
        'to:<|"|>a@b.c<|"|>}<tool_call|><|tool_response>'
    )


@pytest.mark.parametrize(
    "case", _cases({c["name"] for c in _RECORDED["cases"] if c["name"].startswith("training call")})
)
def test_a_trained_call_is_the_call_prepare_writes_and_ends_where_the_runtime_stops(case):
    """`tune` trains the call `prepare` writes, followed by what Bolt's template puts
    after it: `<|tool_response>`, a stop token of the family's rule."""
    assert case["rendered"].endswith(case["call_written"] + "<|tool_response>")
    assert "<|tool_response>" in identify(BOLT_E2B).extra_stop_tokens


@pytest.mark.parametrize(
    "case", _cases({c["name"] for c in _RECORDED["cases"] if c["name"].startswith("training call")})
)
def test_prepare_writes_the_recorded_call_for_bolt(case):
    """The call text the renderings end with is what `prepare` writes for Bolt."""
    from litetune.metrics import ToolCall
    from litetune.prepare import render_call

    function = case["messages"][-1]["tool_calls"][0]["function"]
    call = ToolCall(function["name"], function["arguments"])
    assert render_call(call, models.wire_format_for(BOLT_E2B).name) == case["call_written"]


@pytest.mark.parametrize(
    "case",
    _cases({c["name"] for c in _RECORDED["cases"] if c["name"].startswith("training prompt")}),
)
def test_the_recorded_declarations_are_what_the_reader_gives_for_bolt(case, tmp_path):
    """The declarations the renderings were made with are the reader's output for
    Bolt's wire format: read again, they come back unchanged."""
    from litetune.declarations import read_declarations

    path = tmp_path / "tools.json"
    path.write_text(json.dumps(case["tools"]), encoding="utf-8")
    assert read_declarations(path, models.wire_format_for(BOLT_E2B).name)[0] == case["tools"]


def test_the_bundle_template_prints_the_bos_the_exporter_takes_for_a_start_token():
    """The exporter writes a start token only where the template, rendered through
    transformers for one user message, begins with the BOS (`GEMMA4_TOOL_TEMPLATE`);
    Bolt's own begins with it too."""
    (case,) = [c for c in _RECORDED["cases"] if c["bos_token"]]
    body = _bundle().partition(models.CANONICAL_HEADER_END)[2]
    served = {**case, "messages": case["runtime_messages"]}
    assert case["rendered"].startswith("<bos>")
    assert _jinja2(body, served) == case["rendered"]


def test_the_packaged_template_is_litert_lms_file_with_its_three_edits():
    header, _, body = _bundle().partition(models.CANONICAL_HEADER_END)
    upstream_sha, edits = models.CANONICAL_EDITS[models.BOLT_TOOL_TEMPLATE]
    upstream = body
    for before, after in reversed(edits):
        assert upstream.count(after) == 1
        upstream = upstream.replace(after, before, 1)

    assert hashlib.sha256(upstream.encode("utf-8")).hexdigest() == upstream_sha
    assert upstream_sha == models.CANONICAL_EDITS[models.GEMMA4_TOOL_TEMPLATE][0]
    # The first two edits are Gemma 4's own.
    assert edits[:2] == models.CANONICAL_EDITS[models.GEMMA4_TOOL_TEMPLATE][1]
    # Three edits in four replacements: the text before the calls takes two, one
    # writing it ahead of them and one no longer writing it after.
    assert len(edits) == 4
    assert "models/gemma4/chat_template_e2b_e4b.jinja" in header
    assert models.BOLT_TEMPLATE_SHA256 in header


@pytest.mark.parametrize("edit", [1, 2, 3])
def test_each_of_bolts_edits_is_needed(edit):
    """Undo one replacement and a case the bundle must render as Bolt's no longer does."""
    _, edits = models.CANONICAL_EDITS[models.BOLT_TOOL_TEMPLATE]
    before, after = edits[edit]
    undone = _bundle().replace(after, before, 1)
    assert undone != _bundle()
    names = SYSTEM_AND_DECLARATIONS if edit == 1 else TEXT_BEFORE_CALLS
    for case in _RECORDED["cases"]:
        if case["name"] in names:
            assert _served(undone, case) != case["rendered"], case["name"]


@pytest.mark.parametrize("model", [BOLT_E2B, BOLT_E4B])
def test_bolt_records_the_tool_path(model):
    rules = identify(model)
    assert rules.renders_declarations
    assert rules.wire_format == "gemma4"
    assert rules.tool_path_template == models.BOLT_TOOL_TEMPLATE
    assert models.wire_format_for(model).known
    assert models.BOLT_TOOL_TEMPLATE in rules.tool_path_reason


def _trained(tmp_path, base: str, record: dict | None) -> str:
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / models.PROVENANCE_NAME).write_text(
        json.dumps({"base_model": base, **(record or {})}), encoding="utf-8"
    )
    return str(checkpoint)


def _template_flag(request) -> str:
    (flag,) = [f for f in request.extra_flags if f.startswith(models.TEMPLATE_FLAG + "=")]
    return flag.split("=", 1)[1]


@pytest.mark.parametrize("base", [BOLT_E2B, BOLT_E4B])
def test_a_bolt_checkpoint_trained_with_declarations_converts_with_bolts_template(tmp_path, base):
    from litetune.export import ExportRequest

    trained = {"prompt_mode": "runtime_rendered", "declarations_sha256": "sha256:ab"}
    request = ExportRequest(
        model=_trained(tmp_path, base, trained), output_dir=tmp_path / "out", recipes=["none"]
    )

    assert Path(_template_flag(request)) == Path(
        models.packaged_template(models.BOLT_TOOL_TEMPLATE)
    )
    assert any(
        "was set by litetune" in c.detail and models.BOLT_TOOL_TEMPLATE in c.detail
        for c in request.plan.checks
    )


@pytest.mark.parametrize("base, variant", [(BOLT_E2B, "E2B"), (BOLT_E4B, "E4B")])
@pytest.mark.parametrize(
    "record",
    [
        {"prompt_mode": "runtime_rendered"},
        {"prompt_mode": "prerendered", "declarations_sha256": "sha256:ab"},
    ],
)
def test_any_other_bolt_checkpoint_converts_with_the_litert_community_template(
    tmp_path, base, variant, record
):
    from litetune.export import ExportRequest

    request = ExportRequest(
        model=_trained(tmp_path, base, record), output_dir=tmp_path / "out", recipes=["none"]
    )

    assert _template_flag(request) == f"litert-community/gemma-4-{variant}-it-litert-lm"


def test_verify_takes_the_tool_path_for_bolt_with_declarations(tmp_path):
    from litetune.prompt_mode import PromptMode
    from litetune.verify import VerifyRequest, _tool_path_reason

    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=BOLT_E2B,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    tools = [{"type": "function", "function": {"name": "f", "description": "d"}}]

    chosen, why = _tool_path_reason(request, tools)

    assert chosen
    assert "nemotron-3.5-bolt-e2b" in why


def test_declarations_with_an_adapter_delivery_name_bolts_template(tmp_path):
    from litetune import tune

    request = tune.TuneRequest(
        model=BOLT_E2B,
        data=tmp_path / "train.jsonl",
        output_dir=tmp_path / "tuned",
        method="lora",
        delivery="adapter",
        declarations=tmp_path / "tools.json",
    )
    refused = tune._refuse_adapter_delivery(
        request, identify(BOLT_E2B), pictures=False, audio=False
    )
    assert refused is not None
    assert models.BOLT_TOOL_TEMPLATE in refused.detail


def test_an_adapter_without_declarations_is_still_delivered_for_bolt_e2b(tmp_path):
    """Only declarations take the adapter delivery away: a text LoRA file on Bolt E2B stays."""
    from litetune import tune

    request = tune.TuneRequest(
        model=BOLT_E2B,
        data=tmp_path / "train.jsonl",
        output_dir=tmp_path / "tuned",
        method="lora",
        delivery="adapter",
    )
    assert (
        tune._refuse_adapter_delivery(request, identify(BOLT_E2B), pictures=False, audio=False)
        is None
    )


@pytest.mark.parametrize("model", [BOLT_E2B, BOLT_E4B])
def test_tune_asks_bolt_for_declarations_and_takes_them(model, tmp_path):
    """Call rows on the runtime path need declarations; given, they are not refused."""
    from litetune import tune
    from litetune.metrics import ToolCall
    from litetune.prompt_mode import PromptMode

    rows = [tune.Row(prompt="x", completion="c", target=ToolCall("f", {}), lineno=1)]
    bare = tune.TuneRequest(model=model, data=tmp_path / "d.jsonl", output_dir=tmp_path / "o")
    refused = tune._refuse_calls_without_declarations(bare, PromptMode.RUNTIME_RENDERED, rows)
    assert refused is not None and refused.name == tune.DECLARATIONS_CHECK

    given = dataclasses.replace(bare, declarations=tmp_path / "tools.json")
    mode = PromptMode.RUNTIME_RENDERED
    assert tune._refuse_declarations_for_an_unrecorded_tool_channel(given, mode) is None
    assert "<|tool_response>" in identify(model).extra_stop_tokens
