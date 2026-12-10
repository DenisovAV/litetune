"""LiquidAI's LFM2.5: the family rule, its LoRA names and its template.

Every template comes from a fixture or the package, with its provenance in
`fixtures/README.md` or its header. Nothing is fetched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_template_checks import BLOCK, TOTAL, _breaks, _compose, _fixture, _git_blob, _render

from litetune import export, models, tune
from litetune.models import identify, plan_export
from litetune.template_checks import single_turn_differences

LFM25 = _fixture("lfm2.5-350m-9921cd4.chat_template.jinja")
LITERT_LFM2 = _fixture("litert-lm-v0.20.0-lfm2.chat_template.jinja")
LFM = "LiquidAI/LFM2.5-350M"
SNAPSHOT = "/hf/hub/models--LiquidAI--{}/snapshots/" + "0" * 40

LFM2_NAMES = ("q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3")


# ---------------------------------------------------------------------------
# Which checkpoints the rule claims
# ---------------------------------------------------------------------------


def test_the_rule_claims_the_350m_and_the_1_2b_instruct_and_not_their_siblings(tmp_path):
    for claimed in (
        "LiquidAI/LFM2.5-350M",
        "LiquidAI/LFM2.5-1.2B-Instruct",
        SNAPSHOT.format("LFM2.5-350M"),
        "someorg/LFM2.5-350M",
    ):
        assert identify(claimed).family == "lfm2.5", claimed
    for unclaimed in (
        "LiquidAI/LFM2.5-1.2B-Base",
        "LiquidAI/LFM2.5-1.2B-Thinking",
        "LiquidAI/LFM2.5-1.2B-JP",
        "LiquidAI/LFM2.5-350M-ONNX",
        "LiquidAI/LFM2.5-350M-GGUF",
        "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit",
        "LiquidAI/LFM2.5-1.2B-Instruct-DSpark",
        "LiquidAI/LFM2.5-350M-Base",
        "LiquidAI/LFM2.5-VL-450M",
        "LiquidAI/LFM2-350M",
        "LiquidAI/LFM3-1.7B",
        "me/LFM2.5-350M-banking77",
    ):
        assert identify(unclaimed) is None, unclaimed
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(
        json.dumps({"base_model": "LiquidAI/LFM2.5-350M"}), encoding="utf-8"
    )
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "lfm2", "architectures": ["Lfm2ForCausalLM"]}),
        encoding="utf-8",
    )
    assert models.hint_for(str(checkpoint)).text == "liquidai-lfm2-5-350m-lfm2-lfm2forcausallm"
    assert identify(str(checkpoint)).family == "lfm2.5"


def test_the_rule_offers_litert_lms_template_and_no_type_override():
    for model in ("LiquidAI/LFM2.5-350M", "LiquidAI/LFM2.5-1.2B-Instruct"):
        plan = plan_export(model, (), ("dynamic_wi8_afp32",))
        assert plan.usable
        marker = models.CANONICAL_OR_COMPOSED_TEMPLATE
        assert plan.added == (f"--jinja_chat_template_override={marker}",)
        assert plan.rules.canonical_template == models.LFM2_CANONICAL_TEMPLATE
        reason = plan.rules.required_flags[0].reason
        assert models.LFM2_CANONICAL_TEMPLATE in reason
        assert "LiquidAI/LFM2.5-350M's own, byte for byte" in reason
        assert "<|startoftext|>" in reason


# ---------------------------------------------------------------------------
# LoRA under the family's own names
# ---------------------------------------------------------------------------


def test_a_merged_lora_run_adapts_the_familys_own_names():
    request = tune.TuneRequest(model="LiquidAI/LFM2.5-350M", data="d", output_dir="o")
    assert request.lora_targets == LFM2_NAMES
    assert identify("LiquidAI/LFM2.5-350M").lora_targets == LFM2_NAMES


def test_other_families_keep_the_seven_projections():
    for model in ("Qwen/Qwen3-0.6B", "google/gemma-3-270m-it", "someorg/unknown-model"):
        request = tune.TuneRequest(model=model, data="d", output_dir="o")
        assert request.lora_targets == tune.DEFAULT_LORA_TARGETS, model


def test_a_projection_set_asked_for_is_kept():
    request = tune.TuneRequest(
        model="LiquidAI/LFM2.5-350M", data="d", output_dir="o", lora_targets=("q_proj",)
    )
    assert request.lora_targets == ("q_proj",)


def test_every_family_naming_its_own_targets_says_why():
    for rules in models.RULES:
        assert bool(rules.lora_targets) == bool(rules.lora_targets_reason), rules.family
    assert {r.family for r in models.RULES if r.lora_targets} == {"lfm2.5"}


def test_the_targets_reason_names_what_all_linear_reaches_and_leaves():
    reason = identify("LiquidAI/LFM2.5-350M").lora_targets_reason
    for name in LFM2_NAMES:
        assert name in reason, name
    assert "all-linear" in reason
    assert "Conv1d" in reason


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------


def test_the_packaged_lfm2_template_is_litert_lms_byte_for_byte():
    raw = Path(models.packaged_template(models.LFM2_CANONICAL_TEMPLATE)).read_bytes()
    header, found, body = raw.partition(models.CANONICAL_HEADER_END.encode("utf-8"))
    assert found
    assert body == LITERT_LFM2.encode("utf-8")
    sha256 = hashlib.sha256(body).hexdigest()
    assert models.CANONICAL_TEMPLATES[models.LFM2_CANONICAL_TEMPLATE] == sha256
    assert _git_blob(body) == "7025b0189d946d693811095167b15bda54e580ba"
    said = header.decode("utf-8")
    for fact in (
        "https://github.com/google-ai-edge/LiteRT-LM",
        "tag v0.20.0",
        "95df4c2a932b4917ace66fcfef6c154e8d2a6699",
        "models/lfm2/chat_template.jinja",
        "7025b0189d946d693811095167b15bda54e580ba",
        sha256,
    ):
        assert fact in said, fact
    assert _render(said + "-#}", [], True) == {"text": ""}
    assert models.canonical_template_text(models.LFM2_CANONICAL_TEMPLATE) == raw.decode("utf-8")


def test_lfm25s_own_template_is_pinned_as_the_fixture_holds_it():
    digest = hashlib.sha256(LFM25.encode("utf-8")).hexdigest()
    assert digest == "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6"
    upstream = models.CANONICAL_UPSTREAM[models.LFM2_CANONICAL_TEMPLATE]
    assert list(upstream) == [digest]
    assert "9921cd4d82c0e3986887aa4b376f9446729ef8a3" in upstream[digest]
    assert "b9d816ab510f9a28dca37cb182e9da8b0226e13c" in upstream[digest]


def test_litert_lms_lfm2_template_renders_single_turns_as_lfm25s_own(tmp_path):
    """What the rule packs it on: every single-turn case, tools included, as the
    checkpoint's own renders it through transformers -- whose `{% generation %}`
    the conftest fake renders as transformers 5.16.1 does."""
    renders = _compose(
        tmp_path,
        LFM25,
        LITERT_LFM2,
        special={"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"},
    )
    assert single_turn_differences(renders["reference"], renders["candidates"]["canonical"]) == []
    assert renders["unvouched"]["canonical"] == []
    choice = export._choose_template("m", renders, models.LFM2_CANONICAL_TEMPLATE)
    assert choice.source == "canonical"
    assert choice.refusal is None and choice.unchecked is None


def test_lfm25s_own_template_behind_the_block_fails_every_case(tmp_path):
    """What the reason says: the runtime's renderer refuses its `.get()` on a message."""
    renders = _compose(tmp_path, LFM25, LITERT_LFM2)
    composed = single_turn_differences(renders["reference"], renders["candidates"]["composed"])
    assert len(composed) == TOTAL
    assert all(d.candidate.text is None for d in composed)
    assert all("get" in (d.candidate.error or "") for d in composed)


def test_litert_lms_lfm2_template_holds_every_conversation():
    breaks, refused = _breaks(LITERT_LFM2)
    assert breaks == [] and refused == []
    breaks, refused = _breaks(BLOCK + LFM25)
    assert breaks == []


def test_the_fake_transformers_renders_a_generation_block_as_its_body(tmp_path):
    """The conftest fake's `{% generation %}`, which LFM2.5's template wraps every
    assistant turn in: the reference side of the check above depends on it."""
    template = (
        "{%- for m in messages -%}{%- if m.role == 'assistant' -%}"
        "{% generation %}{{ m.content }}{% endgeneration %}"
        "{%- else -%}{{ m.content }}{%- endif -%}{%- endfor -%}"
    )
    renders = _compose(tmp_path, template, None)
    assert all(r["text"] is not None for r in renders["reference"])


def test_the_rule_does_not_claim_an_lfm2_vl_checkpoint(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": LFM}), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "lfm2_vl", "architectures": ["Lfm2VlForConditionalGeneration"]}),
        encoding="utf-8",
    )
    assert models.hint_for(str(checkpoint)).text.startswith("liquidai-lfm2-5-350m-lfm2-vl")
    assert identify(str(checkpoint)) is None


def test_every_control_token_lfm25s_template_prints_is_in_the_decision_hand_list():
    """The fallback `tune` and `verify` check a decision's states and options against."""
    from litetune import decisions

    # The BOS is printed as `bos_token`, which the tokenizer names `<|startoftext|>`.
    assert LFM25.startswith("{{- bos_token -}}")
    printed = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
    calls = ("<|tool_call_start|>", "<|tool_call_end|>")
    for token in printed + calls:
        assert token in LFM25, token
    for token in ("<|startoftext|>", *printed, *calls):
        assert decisions.control_text_in(f"a {token} b") == token, token


# ---------------------------------------------------------------------------
# LoRA files on one base: attention slots only
# ---------------------------------------------------------------------------

LFM2_ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")
LFM_CONFIG = Path(__file__).parent / "fixtures" / "lfm2.5-350m-9921cd4.config.json"


def _lfm_key(layer: int, module: str, proj: str, half: str) -> str:
    return f"base_model.model.model.layers.{layer}.{module}.{proj}.lora_{half}.weight"


def test_the_geometry_reads_lfm2s_attention_layers_between_its_convolutions():
    from litetune import lora

    config = json.loads(LFM_CONFIG.read_text(encoding="utf-8"))
    geometry = lora.AttentionGeometry.from_config(config)
    assert geometry.attention_layers == (2, 5, 8, 10, 12, 14)
    assert (geometry.layers, geometry.num_heads, geometry.num_kv_heads) == (16, 16, 8)
    assert geometry.head_dim == 64 and not geometry.query_gate


def test_out_proj_under_self_attn_is_the_o_slot_on_lfm2s_base_only():
    from litetune import lora

    attention = (2, 5)
    keys = [_lfm_key(i, "self_attn", p, h) for i in attention for p in LFM2_ATTENTION for h in "AB"]
    found = lora.peft_keys(keys, 6, attention_layers=attention, o_name="out_proj")
    assert found[("o", "a", 2)] == _lfm_key(2, "self_attn", "out_proj", "A")
    with pytest.raises(lora.LoraError, match="not projection LoRA"):
        lora.peft_keys(
            [*keys, _lfm_key(0, "conv", "out_proj", "A")],
            6,
            attention_layers=attention,
            o_name="out_proj",
        )
    with pytest.raises(lora.LoraError, match="not projection LoRA"):
        lora.peft_keys(
            [*keys, _lfm_key(2, "self_attn", "o_proj", "A")],
            6,
            attention_layers=attention,
            o_name="out_proj",
        )
    # On any other family's base, self_attn.out_proj is no slot of its.
    with pytest.raises(lora.LoraError, match="not projection LoRA"):
        lora.peft_keys(keys, 6, attention_layers=attention)


def _config(targets: object) -> dict:
    return {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": targets}


def test_an_adapter_on_lfm2s_names_converts_for_lfm2s_base_only():
    from litetune import lora

    scoped = _config(lora.attention_scoped_targets(LFM2_ATTENTION))
    names = identify("LiquidAI/LFM2.5-350M").lora_attention_names
    assert lora.check_adapter_config(scoped, 16, attention_names=names).targets == (
        lora.PROJECTIONS
    )
    unscoped = _config(list(LFM2_ATTENTION))
    assert lora.check_adapter_config(unscoped, 16, attention_names=names).targets == (
        lora.PROJECTIONS
    )
    with pytest.raises(lora.LoraError, match="target_modules"):
        lora.check_adapter_config(_config(list(LFM2_NAMES)), 16, attention_names=names)
    # A Qwen or Gemma base (no names of its own): out_proj is refused, o_proj taken.
    for config in (scoped, unscoped):
        with pytest.raises(lora.LoraError, match="target_modules"):
            lora.check_adapter_config(config, 16)
    usual = _config(["q_proj", "k_proj", "v_proj", "o_proj"])
    assert lora.check_adapter_config(usual, 16).targets == lora.PROJECTIONS
    with pytest.raises(lora.LoraError, match="target_modules"):
        lora.check_adapter_config(usual, 16, attention_names=names)


def test_an_lfm_adapter_request_survives_replace():
    from dataclasses import replace

    request = tune.TuneRequest(
        model="LiquidAI/LFM2.5-350M", data="d", output_dir="o", method="lora", delivery="adapter"
    )
    again = replace(request, epochs=2)
    assert again.lora_targets == LFM2_ATTENTION and again.attention_scoped


def test_an_lfm_adapter_trains_attention_under_self_attn_only():
    request = tune.TuneRequest(
        model="LiquidAI/LFM2.5-350M", data="d", output_dir="o", method="lora", delivery="adapter"
    )
    assert request.resolved_adapter_targets == "attention"
    assert request.lora_targets == LFM2_ATTENTION
    assert request.attention_scoped
    qwen = tune.TuneRequest(
        model="Qwen/Qwen3-0.6B", data="d", output_dir="o", method="lora", delivery="adapter"
    )
    assert not qwen.attention_scoped
    merged = tune.TuneRequest(model="LiquidAI/LFM2.5-350M", data="d", output_dir="o")
    assert not merged.attention_scoped


def test_the_lfm_rule_exports_attention_slots_and_refuses_mlp_slots():
    rules = identify("LiquidAI/LFM2.5-350M")
    assert rules.lora_slots_exporter == "export_hf"
    assert rules.lora_attention_names == LFM2_ATTENTION
    assert "4,608" in rules.lora_mlp_refused and "feed_forward" in rules.lora_mlp_refused
    assert not rules.lora_mlp_default
    assert tune.default_adapter_targets("LiquidAI/LFM2.5-350M") == "attention"


# ---------------------------------------------------------------------------
# Past the first turn: where LiteRT-LM's template and LFM2.5's own part
# ---------------------------------------------------------------------------


def _own(messages: list, **context: object) -> str:
    """LFM2.5's own template as the conftest fake of transformers 5.16.1 renders it,
    the BOS left to the runtime as on the bundle's side."""
    from conftest import _FAKE_TRANSFORMERS

    namespace: dict = {
        "__name__": "fake_transformers",
        "_TEMPLATE": LFM25,
        "_LOADS": "",
        "_RAISE": "",
        "_SPECIAL": {},
        "_ADD_BOS": False,
    }
    exec(compile(_FAKE_TRANSFORMERS, "fake_transformers.py", "exec"), namespace)
    return namespace["_compiled"](LFM25).render(
        messages=messages, bos_token="", add_generation_prompt=True, **context
    )


def _parts(messages: list) -> list:
    return [
        {**m, "content": [{"type": "text", "text": m["content"]}]}
        if isinstance(m.get("content"), str)
        else m
        for m in messages
    ]


def _both(messages: list) -> tuple[str, str | None]:
    return _own(messages), _render(LITERT_LFM2, _parts(messages), True).get("text")


def test_plain_conversations_render_alike_turn_after_turn():
    for messages in (
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ],
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ],
    ):
        own, canonical = _both(messages)
        assert own == canonical


def test_an_earlier_reply_keeps_its_think_block_where_lfm25s_own_drops_it():
    """The checkpoint's template drops the think block of every reply but the last;
    LiteRT-LM's keeps it, which is what keeps each rendering a prefix of the next."""
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>r</think>a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"},
    ]
    own, canonical = _both(messages)
    assert "<think>r</think>a1" not in own and "a1<|im_end|>" in own
    assert canonical is not None and "<think>r</think>a1" in canonical


def test_a_reply_with_tool_calls_renders_otherwise():
    """Content before the calls and Python-style arguments in the checkpoint's own;
    calls first, JSON arguments sorted by name and a tool response in brackets in
    LiteRT-LM's."""
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [{"function": {"name": "f", "arguments": {"b": "it's", "a": 1}}}],
        },
        {"role": "tool", "content": "ok"},
        {"role": "user", "content": "q2"},
    ]
    own, canonical = _both(messages)
    assert "calling<|tool_call_start|>[f(b='it\\'s', a=1)]<|tool_call_end|>" in own
    assert "<|im_start|>tool\nok<|im_end|>" in own
    assert canonical is not None
    assert '<|tool_call_start|>[f(a=1, b="it\'s")]<|tool_call_end|>calling' in canonical
    assert "<|im_start|>tool\n[ok]<|im_end|>" in canonical


# The keys `ModelRules.as_dict` gave at ccf6edd (main before this branch), for every
# rule; this branch adds keys only for a rule that sets them.
MAIN_RULE_KEYS = {
    "canonical_template",
    "extra_stop_tokens",
    "family",
    "forbidden_flags",
    "limitations",
    "lora_base_audio",
    "lora_base_vision",
    "lora_container",
    "lora_container_reason",
    "lora_mlp_refused",
    "lora_slots_exporter",
    "min_transformers",
    "min_transformers_reason",
    "recipe_reason",
    "recommended_recipes",
    "renders_declarations",
    "required_flags",
    "stop_token_reason",
    "tool_path_reason",
    "wire_format",
}


def test_every_other_familys_rule_reads_as_on_main():
    for rules in models.RULES:
        keys = set(rules.as_dict())
        if rules.family == "lfm2.5":
            assert keys > MAIN_RULE_KEYS
            assert {"lora_targets", "rewind_refused_reason"} <= keys
        else:
            assert keys == MAIN_RULE_KEYS, rules.family
