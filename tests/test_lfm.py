"""LiquidAI's LFM2 and LFM2.5: the family rules, their LoRA names and their templates.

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


# Every checkpoint the rules claim, with its rule and the canonical template the
# rule offers it.
CLAIMED = {
    "LiquidAI/LFM2.5-230M": ("lfm2.5", models.LFM2_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-350M": ("lfm2.5", models.LFM2_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-1.2B-Instruct": ("lfm2.5", models.LFM2_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-1.2B-Thinking": ("lfm2.5", models.LFM2_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-1.2B-JP": ("lfm2.5", models.LFM2_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-1.2B-JP-202606": ("lfm2", models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2-700M": ("lfm2", models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2-2.6B": ("lfm2", models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2-2.6B-Exp": ("lfm2", models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE),
    "LiquidAI/LFM2.5-2.6B": ("lfm2.5-2.6b", models.LFM2_THINK_CANONICAL_TEMPLATE),
}
LFM_FAMILIES = {"lfm2.5", "lfm2", "lfm2.5-2.6b"}
# LFM2.5-VL-450M's text rows, a rule of their own (tests/test_lfm_vl.py).
LFM_VL = "lfm2.5-vl"


@pytest.mark.parametrize("model", list(CLAIMED))
def test_each_checkpoint_is_claimed_by_its_templates_rule(model):
    family, _ = CLAIMED[model]
    assert identify(model).family == family
    name = model.split("/")[1]
    assert identify(SNAPSHOT.format(name)).family == family
    assert identify(f"someorg/{name}").family == family


def test_their_siblings_are_not_claimed():
    for unclaimed in (
        "LiquidAI/LFM2.5-1.2B-Base",
        "LiquidAI/LFM2.5-230M-Base",
        "LiquidAI/LFM2.5-2.6B-Base",
        "LiquidAI/LFM2.5-350M-ONNX",
        "LiquidAI/LFM2.5-350M-GGUF",
        "LiquidAI/LFM2-2.6B-GGUF",
        "LiquidAI/LFM2.5-1.2B-JP-202606-GGUF",
        "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit",
        "LiquidAI/LFM2.5-1.2B-Instruct-DSpark",
        "LiquidAI/LFM2.5-350M-Base",
        "LiquidAI/LFM2-VL-1.6B",
        "LiquidAI/LFM2-350M",
        "LiquidAI/LFM2-1.2B",
        "LiquidAI/LFM2-8B-A1B",
        "LiquidAI/LFM3-1.7B",
        "me/LFM2.5-350M-banking77",
        "me/LFM2-700M-banking77",
    ):
        assert identify(unclaimed) is None, unclaimed


@pytest.mark.parametrize(
    "base", ["LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-700M", "LiquidAI/LFM2.5-2.6B"]
)
def test_a_tuned_checkpoint_is_claimed_through_its_record(tmp_path, base):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": base}), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "lfm2", "architectures": ["Lfm2ForCausalLM"]}),
        encoding="utf-8",
    )
    stem = models._normalise(base)
    assert models.hint_for(str(checkpoint)).text == f"{stem}-lfm2-lfm2forcausallm"
    assert identify(str(checkpoint)).family == CLAIMED[base][0]


@pytest.mark.parametrize("model", list(CLAIMED))
def test_each_rule_offers_its_template_and_no_type_override(model):
    _, template = CLAIMED[model]
    plan = plan_export(model, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    marker = models.CANONICAL_OR_COMPOSED_TEMPLATE
    assert plan.added == (f"--jinja_chat_template_override={marker}",)
    assert not any("--litert_lm_model_type_override" in f for f in plan.flags)
    assert plan.rules.canonical_template == template
    reason = plan.rules.required_flags[0].reason
    assert template in reason
    assert "<|startoftext|>" in reason


def test_the_three_rules_differ_in_names_templates_and_tool_path_alone():
    rules = {r.family: r for r in models.RULES if r.family in LFM_FAMILIES}
    assert set(rules) == LFM_FAMILIES
    shared = {
        k: v
        for k, v in rules["lfm2.5"].as_dict().items()
        if k
        not in (
            "family",
            "required_flags",
            "canonical_template",
            "prompt_opens_reasoning",
            *TOOL_PATH_KEYS,
        )
    }
    for family, rule in rules.items():
        mine = rule.as_dict()
        assert {k: mine[k] for k in shared} == shared, family
        assert rule.repack_guard and rule.patterns
        # Every LFM bundle is typed lfm2; the tool path where it was measured, with
        # the rule's own template (tests/test_lfm_tools.py).
        assert rule.bundle_model_type == "lfm2", family
        if rule.wire_format is not None:
            assert rule.tool_path_template == rule.canonical_template, family
    assert len({r.canonical_template for r in rules.values()}) == 3
    assert {f for f, r in rules.items() if r.wire_format} == {"lfm2.5", "lfm2"}


TOOL_PATH_KEYS = (
    "renders_declarations",
    "wire_format",
    "tool_path_reason",
    "tool_path_template",
    "tool_path_patterns",
)


# ---------------------------------------------------------------------------
# LoRA under the family's own names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", list(CLAIMED))
def test_a_merged_lora_run_adapts_the_familys_own_names(model):
    request = tune.TuneRequest(model=model, data="d", output_dir="o")
    assert request.lora_targets == LFM2_NAMES
    assert identify(model).lora_targets == LFM2_NAMES == models.LFM2_LORA_TARGETS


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
    assert {r.family for r in models.RULES if r.lora_targets} == LFM_FAMILIES | {LFM_VL}


def test_the_targets_reason_names_what_all_linear_reaches_and_leaves():
    reason = identify("LiquidAI/LFM2.5-350M").lora_targets_reason
    for name in LFM2_NAMES:
        assert name in reason, name
    assert "all-linear" in reason
    assert "Conv1d" in reason


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------


def test_the_upstream_lfm2_template_is_litert_lms_v0_20_0_file():
    """What every packed LFM template is edited from (`CANONICAL_EDITS`)."""
    assert _git_blob(LITERT_LFM2.encode("utf-8")) == "7025b0189d946d693811095167b15bda54e580ba"
    sha256 = hashlib.sha256(LITERT_LFM2.encode("utf-8")).hexdigest()
    assert sha256 == "9a9e26c49f13fc5fd4db9e0e01f68d728d3a2605cb0335e990eb115eca7c0366"
    for name in (models.LFM2_CANONICAL_TEMPLATE, *EDITED_LFM):
        assert models.CANONICAL_EDITS[name][0] == sha256, name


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


# Each checkpoint template under tests/fixtures (fixtures/README.md), its sha256, the
# canonical template its rule offers, and the checkpoints that ship those bytes.
OWN = {
    "lfm2.5-350m-9921cd4": (
        "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6",
        models.LFM2_CANONICAL_TEMPLATE,
        (
            "9921cd4d82c0e3986887aa4b376f9446729ef8a3",
            "b9d816ab510f9a28dca37cb182e9da8b0226e13c",
            "fa4681e33c27d2861d1eacc9d29ccb68840344a0",
        ),
    ),
    "lfm2.5-230m-40cb2ad": (
        "c5b67247c9f736f6c40eaa91ae1ef27dc67f5b041eedaadb97a1bea5030fb0ff",
        models.LFM2_CANONICAL_TEMPLATE,
        ("40cb2ad3b3044d5a41eee083a6103c8b523afa45",),
    ),
    "lfm2.5-1.2b-jp-58ef35c": (
        "f05bf4b967dc993bdc7a2fe6e43759ee218eb0eb340d68b063e1c4f8ad148176",
        models.LFM2_CANONICAL_TEMPLATE,
        ("58ef35ca21bb2d3ef6e320a938765a9727aefc5d",),
    ),
    "lfm2-700m-86f49fc": (
        "5504d163d879bfb6fd4135b7fa3d56768b2e69dd718338f7b146750289f46ab0",
        models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE,
        (
            "86f49fc9a3800c3a325b7320bde179c318062583",
            "36ed799f7024ef169ba92ffe184821835e15cc66",
            "2251c865342649ffb4a9f57d07ab2428bb552cf5",
        ),
    ),
    "lfm2.5-1.2b-jp-202606-52b8b44": (
        "89e790f027916b5a2bca145a6a8454e06ffc7a5043bf3b6d97829aff86bb543f",
        models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE,
        ("52b8b4475311a63bf839c6494f78f8ad59d13515",),
    ),
    "lfm2.5-2.6b-7141b56": (
        "ea663864491de7ade391839479860ca95541f892f72665c73251fbd4643b1bef",
        models.LFM2_THINK_CANONICAL_TEMPLATE,
        ("7141b56cd4650af95c7c7b86983443aed050c96a",),
    ),
}
SPECIAL = {"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>"}
EDITED_LFM = (
    models.LFM2_CANONICAL_TEMPLATE,
    models.LFM2_TOOL_LIST_CANONICAL_TEMPLATE,
    models.LFM2_THINK_CANONICAL_TEMPLATE,
    models.LFM2_VL_CANONICAL_TEMPLATE,
)


def _body(name: str) -> str:
    return models.canonical_template_text(name).partition(models.CANONICAL_HEADER_END)[2]


@pytest.mark.parametrize("fixture", list(OWN))
def test_each_checkpoints_own_template_is_pinned_as_the_fixture_holds_it(fixture):
    digest, canonical, revisions = OWN[fixture]
    own = _fixture(f"{fixture}.chat_template.jinja")
    assert hashlib.sha256(own.encode("utf-8")).hexdigest() == digest
    said = models.CANONICAL_UPSTREAM[canonical][digest]
    for revision in revisions:
        assert revision in said, revision
    assert f"tests/fixtures/{fixture}.chat_template.jinja" in said


def test_every_pinned_lfm_template_has_its_fixture():
    pinned = {
        digest: canonical
        for canonical in EDITED_LFM
        for digest in models.CANONICAL_UPSTREAM.get(canonical, {})
    }
    assert pinned == {digest: canonical for digest, canonical, _ in OWN.values()}


@pytest.mark.parametrize("fixture", list(OWN))
def test_each_rules_template_renders_single_turns_as_the_checkpoints_own(tmp_path, fixture):
    """Every single-turn case, tools included, as the checkpoint's own renders it
    through transformers, and the export chooses it."""
    _, canonical, _ = OWN[fixture]
    own = _fixture(f"{fixture}.chat_template.jinja")
    renders = _compose(tmp_path, own, _body(canonical), special=SPECIAL)
    assert single_turn_differences(renders["reference"], renders["candidates"]["canonical"]) == []
    assert renders["unvouched"]["canonical"] == []
    choice = export._choose_template("m", renders, canonical)
    assert choice.source == "canonical"
    assert choice.refusal is None and choice.unchecked is None


# The checkpoint templates the text-parts block cannot carry: each reads a message
# with `.get()`. LFM2.5-1.2B-JP's and LFM2.5-1.2B-JP-202606's render behind it.
GET_ON_A_MESSAGE = (
    "lfm2.5-350m-9921cd4",
    "lfm2.5-230m-40cb2ad",
    "lfm2-700m-86f49fc",
    "lfm2.5-2.6b-7141b56",
)


@pytest.mark.parametrize("fixture", GET_ON_A_MESSAGE)
def test_each_checkpoints_own_template_behind_the_block_fails_every_case(tmp_path, fixture):
    """What the reasons say: the runtime's renderer refuses `.get()` on a message."""
    own = _fixture(f"{fixture}.chat_template.jinja")
    renders = _compose(tmp_path, own, LITERT_LFM2)
    composed = single_turn_differences(renders["reference"], renders["candidates"]["composed"])
    assert len(composed) == TOTAL
    assert all(d.candidate.text is None for d in composed)
    assert all("get" in (d.candidate.error or "") for d in composed)


@pytest.mark.parametrize("fixture", sorted(set(OWN) - set(GET_ON_A_MESSAGE)))
def test_the_jp_templates_render_behind_the_block_as_through_transformers(tmp_path, fixture):
    """Their reasons say so; the rule still offers LiteRT-LM's, which renders them alike."""
    own = _fixture(f"{fixture}.chat_template.jinja")
    renders = _compose(tmp_path, own, LITERT_LFM2, special=SPECIAL)
    assert single_turn_differences(renders["reference"], renders["candidates"]["composed"]) == []


@pytest.mark.parametrize("fixture", ["lfm2-700m-86f49fc", "lfm2.5-1.2b-jp-202606-52b8b44"])
def test_unedited_litert_lm_template_differs_from_lfm2s_own_on_the_list_of_tools_alone(
    tmp_path, fixture
):
    """Why the tool-list edit: without it every case with a tool differs, and only those."""
    own = _fixture(f"{fixture}.chat_template.jinja")
    renders = _compose(tmp_path, own, LITERT_LFM2, special=SPECIAL)
    upstream = single_turn_differences(renders["reference"], renders["candidates"]["canonical"])
    assert upstream and all(d.case.context.tools for d in upstream)
    assert len(upstream) == TOTAL // 2
    for d in upstream:
        assert "<|tool_list_start|>[" in d.reference.text
        assert (
            d.reference.text.replace("<|tool_list_start|>", "").replace("<|tool_list_end|>", "")
            == d.candidate.text
        )


def test_unedited_litert_lm_template_differs_from_lfm25_2_6bs_own_on_the_think_prompt_alone(
    tmp_path,
):
    """Why the think edit: every case differs, by the `<think>` the checkpoint's own
    generation prompt ends with."""
    own = _fixture("lfm2.5-2.6b-7141b56.chat_template.jinja")
    renders = _compose(tmp_path, own, LITERT_LFM2, special=SPECIAL)
    upstream = single_turn_differences(renders["reference"], renders["candidates"]["canonical"])
    assert len(upstream) == TOTAL
    for d in upstream:
        assert d.reference.text == d.candidate.text + "<think>"


@pytest.mark.parametrize("name", EDITED_LFM)
def test_an_edited_lfm2_template_is_litert_lms_with_exactly_its_listed_edits(name):
    upstream_sha, edits = models.CANONICAL_EDITS[name]
    assert hashlib.sha256(LITERT_LFM2.encode("utf-8")).hexdigest() == upstream_sha
    edited = LITERT_LFM2
    for text, replacement in edits:
        assert edited.count(text) == 1, text
        edited = edited.replace(text, replacement)
    raw = models.canonical_template_text(name)
    header, found, body = raw.partition(models.CANONICAL_HEADER_END)
    assert found and body == edited and body != LITERT_LFM2
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == models.CANONICAL_TEMPLATES[name]
    for fact in (
        "https://github.com/google-ai-edge/LiteRT-LM",
        "tag v0.20.0",
        "95df4c2a932b4917ace66fcfef6c154e8d2a6699",
        "models/lfm2/chat_template.jinja",
        "7025b0189d946d693811095167b15bda54e580ba",
        upstream_sha,
        "Apache-2.0",
        "models.CANONICAL_EDITS",
    ):
        assert fact in header, fact
    assert _render(header + "-#}", [], True) == {"text": ""}


@pytest.mark.parametrize("name", EDITED_LFM)
def test_an_edited_lfm2_template_holds_every_conversation(name):
    assert _breaks(_body(name)) == ([], [])


@pytest.mark.parametrize("name", EDITED_LFM)
def test_no_lfm_template_holds_the_text_that_makes_the_exporter_declare_a_thought_channel(name):
    """The exporter declares a `thought` channel for a template whose text holds
    `<think>`; with it litert-lm 0.20.0 put LFM2.5-2.6B's reply after its prompt's
    `<think>` in the channel and prefilled a token more than the prompt holds."""
    assert "<think>" not in models.canonical_template_text(name)


def test_the_think_template_opens_a_think_block_the_reply_closes():
    """LFM2.5-2.6B's prompt ends in `<think>`; a reply that reasons first carries
    only the closing marker, and verify scores what follows it."""
    from litetune import metrics

    prompt = _render(
        _body(models.LFM2_THINK_CANONICAL_TEMPLATE),
        _parts([{"role": "user", "content": "q"}]),
        True,
    )
    assert prompt["text"].endswith("<|im_start|>assistant\n<think>")
    assert metrics.strip_reasoning("steps</think>card_arrival") == "card_arrival"
    # A tuned run answers inside the opened block, with no closing marker: scored as
    # written, and counted as reasoning that never closed, because the prompt opened it.
    assert metrics.strip_reasoning("card_arrival") == "card_arrival"
    assert metrics.reasoning_unclosed("card_arrival", prompt_opened=True)
    assert not metrics.reasoning_unclosed("card_arrival")
    assert not metrics.reasoning_unclosed("steps</think>card_arrival", prompt_opened=True)
    assert not metrics.carries_reasoning("card_arrival")


def test_only_the_2_6b_rule_says_its_prompt_opens_reasoning():
    opened = {r.family for r in models.RULES if r.prompt_opens_reasoning}
    assert opened == {"lfm2.5-2.6b"}
    assert identify("LiquidAI/LFM2.5-2.6B").as_dict()["prompt_opens_reasoning"] is True
    assert "prompt_opens_reasoning" not in identify("LiquidAI/LFM2.5-350M").as_dict()


def test_verify_counts_a_2_6b_generation_without_a_closing_marker_as_unclosed():
    from types import SimpleNamespace

    from litetune import verify

    point = SimpleNamespace(
        generations=[
            SimpleNamespace(ok=True, text="card_arrival"),
            SimpleNamespace(ok=True, text="r</think>card_arrival"),
        ]
    )
    opened = verify._reasoning_record(point, prompt_opened=True)
    assert opened["generations_with_unclosed_reasoning"] == 1
    assert opened["generations_with_reasoning"] == 1
    other = verify._reasoning_record(point)
    assert other["generations_with_unclosed_reasoning"] == 0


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

    lfm2 = _fixture("lfm2-700m-86f49fc.chat_template.jinja")
    for token in (
        "<|tool_list_start|>",
        "<|tool_list_end|>",
        "<|tool_response_start|>",
        "<|tool_response_end|>",
    ):
        assert token in lfm2, token
        assert decisions.control_text_in(f"a {token} b") == token, token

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


def test_the_geometry_reads_lfm2_700ms_attention_layers_from_full_attn_idxs():
    """LFM2-700M's config.json names its attention layers in `full_attn_idxs` and has
    no `layer_types`; transformers builds them from it, and so does the geometry."""
    from litetune import lora

    config = json.loads(
        (Path(__file__).parent / "fixtures" / "lfm2-700m-86f49fc.config.json").read_text(
            encoding="utf-8"
        )
    )
    assert "layer_types" not in config
    geometry = lora.AttentionGeometry.from_config(config)
    assert geometry.attention_layers == tuple(config["full_attn_idxs"]) == (2, 5, 8, 10, 12, 14)
    assert (geometry.layers, geometry.num_heads, geometry.num_kv_heads) == (16, 24, 8)
    assert geometry.head_dim == 64


def test_full_attn_idxs_is_read_for_an_lfm2_config_without_layer_types_alone():
    from litetune import lora

    base = {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 4}
    lfm2 = {**base, "model_type": "lfm2", "full_attn_idxs": [1, 3]}
    assert lora.AttentionGeometry.from_config(lfm2).attention_layers == (1, 3)
    # layer_types, where given, is what transformers keeps.
    typed = {**lfm2, "layer_types": ["full_attention", "conv", "conv", "full_attention"]}
    assert lora.AttentionGeometry.from_config(typed).attention_layers == (0, 3)
    # Another model type's full_attn_idxs is not read.
    other = {**base, "model_type": "qwen3", "full_attn_idxs": [1, 3]}
    assert lora.AttentionGeometry.from_config(other).attention_layers is None
    with pytest.raises(lora.LoraError, match="full_attn_idxs"):
        lora.AttentionGeometry.from_config({**lfm2, "full_attn_idxs": "1,3"})


def test_the_geometry_reads_lfm25_2_6bs_eight_attention_layers():
    from litetune import lora

    config = json.loads(
        (Path(__file__).parent / "fixtures" / "lfm2.5-2.6b-7141b56.config.json").read_text(
            encoding="utf-8"
        )
    )
    geometry = lora.AttentionGeometry.from_config(config)
    assert geometry.layers == 30
    assert geometry.attention_layers == (2, 5, 9, 13, 17, 21, 24, 27)
    assert (geometry.num_heads, geometry.num_kv_heads, geometry.head_dim) == (32, 8, 64)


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


def _own(messages: list, template: str = LFM25, **context: object) -> str:
    """A checkpoint's own template as the conftest fake of transformers 5.16.1 renders
    it, the BOS left to the runtime as on the bundle's side."""
    from conftest import _FAKE_TRANSFORMERS

    namespace: dict = {
        "__name__": "fake_transformers",
        "_TEMPLATE": template,
        "_LOADS": "",
        "_RAISE": "",
        "_SPECIAL": {},
        "_ADD_BOS": False,
    }
    exec(compile(_FAKE_TRANSFORMERS, "fake_transformers.py", "exec"), namespace)
    return namespace["_compiled"](template).render(
        messages=messages, bos_token="", add_generation_prompt=True, **context
    )


def _parts(messages: list) -> list:
    return [
        {**m, "content": [{"type": "text", "text": m["content"]}]}
        if isinstance(m.get("content"), str)
        else m
        for m in messages
    ]


def _both(messages: list, fixture: str = "lfm2.5-350m-9921cd4") -> tuple[str, str | None]:
    """The checkpoint's own rendering and its rule's packed template's, as the runtime
    hands the template a conversation (each message's text as parts)."""
    _, canonical, _ = OWN[fixture]
    own = _own(messages, _fixture(f"{fixture}.chat_template.jinja"))
    return own, _render(_body(canonical), _parts(messages), True).get("text")


# A conversation with a call whose arguments take every shape the checkpoints' own
# templates write differently from LiteRT-LM's, the call's response, and the next turn.
TOOL_CONVERSATION = [
    {"role": "user", "content": "q"},
    {
        "role": "assistant",
        "content": "calling",
        "tool_calls": [
            {
                "function": {
                    "name": "f",
                    "arguments": {
                        "b": "it's \\ x\ny",
                        "a": 1,
                        "c": True,
                        "n": None,
                        "x": 1.5,
                        "d": [1, "two"],
                        "e": {"k": "v", "z": 2},
                    },
                }
            },
            {"function": {"name": "g", "arguments": {}}},
        ],
    },
    {"role": "tool", "content": "ok"},
    {"role": "user", "content": "q2"},
]
# Whose own template writes that history as its rule's packed template does.
TOOL_HISTORY_ALIKE = ("lfm2.5-350m-9921cd4", "lfm2-700m-86f49fc", "lfm2.5-2.6b-7141b56")


@pytest.mark.parametrize("fixture", TOOL_HISTORY_ALIKE)
def test_a_tool_call_its_response_and_the_next_turn_render_as_the_checkpoints_own(fixture):
    own, canonical = _both(TOOL_CONVERSATION, fixture)
    assert own == canonical
    assert "calling<|tool_call_start|>[f(b='it\\'s \\\\ x\\ny', a=1, c=True, n=None, x=1.5" in own
    assert "g()]<|tool_call_end|>" in own


def test_lfm2s_packed_template_writes_a_tool_response_in_lfm2s_markers():
    _, canonical = _both(TOOL_CONVERSATION, "lfm2-700m-86f49fc")
    assert "<|im_start|>tool\n<|tool_response_start|>ok<|tool_response_end|><|im_end|>" in canonical
    _, canonical = _both(TOOL_CONVERSATION)
    assert "<|im_start|>tool\nok<|im_end|>" in canonical


@pytest.mark.parametrize(
    "fixture", ["lfm2.5-230m-40cb2ad", "lfm2.5-1.2b-jp-58ef35c", "lfm2.5-1.2b-jp-202606-52b8b44"]
)
def test_the_tool_history_that_still_differs_is_what_the_reasons_say(fixture):
    """LFM2.5-230M's own writes a string argument unescaped and a list Python-style;
    LFM2.5-1.2B-JP's and -JP-202606's write no calls at all."""
    own, canonical = _both(TOOL_CONVERSATION, fixture)
    assert own != canonical
    if fixture == "lfm2.5-230m-40cb2ad":
        assert "b='it's \\ x\ny'" in own and "d=[1, 'two']" in own
        assert (
            own.replace("b='it's \\ x\ny'", "b='it\\'s \\\\ x\\ny'").replace(
                "d=[1, 'two']", 'd=[1, "two"]'
            )
            == canonical
        )
    else:
        assert "<|tool_call_start|>" not in own
    reason = identify(f"LiquidAI/{NAMES[fixture]}").required_flags[0].reason
    assert NAMES[fixture] in reason.split("Past the first turn")[-1]


NAMES = {
    "lfm2.5-230m-40cb2ad": "LFM2.5-230M",
    "lfm2.5-1.2b-jp-58ef35c": "LFM2.5-1.2B-JP",
    "lfm2.5-1.2b-jp-202606-52b8b44": "LFM2.5-1.2B-JP-202606",
}


@pytest.mark.parametrize("fixture", list(OWN))
def test_plain_conversations_render_alike_turn_after_turn(fixture):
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
        own, canonical = _both(messages, fixture)
        assert own == canonical


THINKING_CONVERSATION = [
    {"role": "user", "content": "q1"},
    {"role": "assistant", "content": "<think>r</think>a1"},
    {"role": "user", "content": "q2"},
    {"role": "assistant", "content": "a2"},
    {"role": "user", "content": "q3"},
]


@pytest.mark.parametrize(
    "fixture",
    ["lfm2.5-350m-9921cd4", "lfm2.5-230m-40cb2ad", "lfm2.5-1.2b-jp-58ef35c", "lfm2.5-2.6b-7141b56"],
)
def test_an_earlier_reply_keeps_its_think_block_where_the_checkpoints_own_drops_it(fixture):
    """Their own templates drop the think block of an earlier reply; the packed one
    keeps it, which is what keeps each rendering a prefix of the next."""
    own, canonical = _both(THINKING_CONVERSATION, fixture)
    assert "<think>r</think>a1" not in own and "a1<|im_end|>" in own
    assert canonical is not None and "<think>r</think>a1" in canonical
    reason = identify(f"LiquidAI/{CHECKPOINT[fixture]}").required_flags[0].reason
    assert "think block" in reason.split("Past the first turn")[-1]


def test_a_2_6b_reply_that_reasoned_after_the_prompts_think_keeps_its_reasoning():
    """LFM2.5-2.6B's reply begins after the `<think>` its prompt ends with, so its text
    holds the reasoning and a `</think>`: the packed template keeps both in a later
    turn; the checkpoint's own keeps them only for a reply after the last user turn."""
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "r</think>a1"},
        {"role": "user", "content": "q2"},
    ]
    own, canonical = _both(messages, "lfm2.5-2.6b-7141b56")
    assert "<|im_start|>assistant\na1<|im_end|>" in own
    assert canonical is not None
    assert "<|im_start|>assistant\nr</think>a1<|im_end|>" in canonical
    assert canonical.endswith("<|im_start|>assistant\n<think>")


CHECKPOINT = {
    "lfm2.5-350m-9921cd4": "LFM2.5-350M",
    "lfm2.5-230m-40cb2ad": "LFM2.5-230M",
    "lfm2.5-1.2b-jp-58ef35c": "LFM2.5-1.2B-JP",
    "lfm2.5-2.6b-7141b56": "LFM2.5-2.6B",
}


def test_lfm2s_own_templates_keep_an_earlier_think_block_as_the_packed_one_does():
    for fixture in ("lfm2-700m-86f49fc", "lfm2.5-1.2b-jp-202606-52b8b44"):
        own, canonical = _both(THINKING_CONVERSATION, fixture)
        assert own == canonical, fixture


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
        if rules.family in LFM_FAMILIES | {LFM_VL}:
            assert keys > MAIN_RULE_KEYS
            assert {"lora_targets", "rewind_refused_reason"} <= keys
        elif rules.bundle_call_config is not None:
            # Qwen 3.5, whose tool path carries the rule's template and a call config.
            tool_keys = {"tool_path_template", "bundle_call_config", "tool_path_model_type"}
            if rules.bundle_stop_tokens:
                tool_keys.add("bundle_stop_tokens")
            if rules.unloadable_recipes:
                tool_keys.add("unloadable_recipes")
            if rules.enable_thinking is not None:
                tool_keys |= {"enable_thinking", "enable_thinking_reason"}
            assert keys == MAIN_RULE_KEYS | tool_keys, rules.family
        elif rules.tool_path_model_type is not None:
            # Qwen 3 and Qwen 2.5: a template of their own, and the type verify holds to.
            assert keys == MAIN_RULE_KEYS | {
                "tool_path_template",
                "tool_path_model_type",
            }, rules.family
        elif rules.tool_path_template is not None:
            # Gemma 4 E2B and E4B, whose tool path carries a template of its own.
            assert keys == MAIN_RULE_KEYS | {"tool_path_template"}, rules.family
        elif rules.family in ("smolvlm2", "internvl3"):
            # Not on main: the class it loads with and the export module it is given.
            assert keys == MAIN_RULE_KEYS | {"auto_model", "export_extension"}, rules.family
        else:
            assert keys == MAIN_RULE_KEYS, rules.family


# ---------------------------------------------------------------------------
# convert onnx: every size the rules claim
# ---------------------------------------------------------------------------

ONNX_SIZES = {
    "LiquidAI/LFM2.5-230M": ("lfm2.5", 1024, 14),
    "LiquidAI/LFM2.5-350M": ("lfm2.5", 1024, 16),
    "LiquidAI/LFM2.5-1.2B-Instruct": ("lfm2.5", 2048, 16),
    "LiquidAI/LFM2.5-1.2B-Thinking": ("lfm2.5", 2048, 16),
    "LiquidAI/LFM2.5-1.2B-JP": ("lfm2.5", 2048, 16),
    "LiquidAI/LFM2.5-1.2B-JP-202606": ("lfm2", 2048, 16),
    "LiquidAI/LFM2.5-2.6B": ("lfm2.5-2.6b", 2048, 30),
    "LiquidAI/LFM2-700M": ("lfm2", 1536, 16),
    "LiquidAI/LFM2-2.6B": ("lfm2", 2048, 30),
    "LiquidAI/LFM2-2.6B-Exp": ("lfm2", 2048, 30),
}


@pytest.mark.parametrize("model", list(ONNX_SIZES))
def test_convert_onnx_takes_every_claimed_size_under_its_own_name(model):
    from litetune import onnx_convert

    family, hidden, layers = ONNX_SIZES[model]
    size = onnx_convert.size_of(model)
    assert size is not None and size.name == model.split("/")[1]
    assert (size.family, size.model_type, size.hidden_size, size.num_hidden_layers) == (
        family,
        "lfm2",
        hidden,
        layers,
    )
    assert size.family == identify(model).family
    assert onnx_convert.family_refusal(family, model) is None
    assert size.name in onnx_convert.ACCEPTED


def test_every_lfm_size_is_one_the_rules_claim():
    from litetune import onnx_convert

    lfm = [s for s in onnx_convert.SIZES if s.model_type == "lfm2"]
    assert {f"LiquidAI/{s.name}" for s in lfm} == set(ONNX_SIZES) == set(CLAIMED)


@pytest.mark.parametrize(
    "fixture,model",
    [
        ("lfm2-700m-86f49fc.config.json", "LiquidAI/LFM2-700M"),
        ("lfm2.5-2.6b-7141b56.config.json", "LiquidAI/LFM2.5-2.6B"),
        ("lfm2.5-350m-9921cd4.config.json", "LiquidAI/LFM2.5-350M"),
    ],
)
def test_a_checkpoints_own_config_is_its_sizes(tmp_path, fixture, model):
    from litetune import onnx_convert

    (tmp_path / "config.json").write_bytes(
        (Path(__file__).parent / "fixtures" / fixture).read_bytes()
    )
    assert onnx_convert.config_refusal(tmp_path, onnx_convert.size_of(model)) is None
    # LFM2-2.6B and LFM2.5-2.6B have one shape, which the check cannot tell apart.
    other = "LiquidAI/LFM2-700M" if model != "LiquidAI/LFM2-700M" else "LiquidAI/LFM2.5-350M"
    assert onnx_convert.config_refusal(tmp_path, onnx_convert.size_of(other)) is not None


def test_an_lfm2_size_the_rules_do_not_claim_is_refused_by_name():
    from litetune import onnx_convert

    for model in ("LiquidAI/LFM2-350M", "LiquidAI/LFM2-1.2B", "LiquidAI/LFM2.5-1.2B-Base"):
        refusal = onnx_convert.family_refusal(None, model)
        assert refusal is not None and "has not been built for this size" in refusal, model


# ---------------------------------------------------------------------------
# The GPU: the exporter's short-convolution composite is refused, its other ones taken
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", list(CLAIMED))
@pytest.mark.parametrize(
    "flag,said",
    [
        ("--use_short_conv_composite=True", "kPingPong"),
        ("--use_short_conv_composite", "kPingPong"),
        ("--use_short_conv_composite=True", "--apply_gpu_composites=True, which turns this"),
    ],
)
def test_the_exporters_short_convolution_composite_is_refused(model, flag, said):
    with pytest.raises(models.FlagRefused, match=said):
        plan_export(model, (flag,), ("dynamic_wi8_afp32",))


@pytest.mark.parametrize(
    "flag",
    ["--use_short_conv_composite=False", "--apply_gpu_composites=0", "--apply_gpu_composites=True"],
)
def test_the_other_composite_flags_are_taken(flag):
    assert plan_export("LiquidAI/LFM2.5-230M", (flag,), ("dynamic_wi8_afp32",)).usable


def test_other_families_may_still_pass_the_composite_flags():
    plan = plan_export("Qwen/Qwen3-0.6B", ("--apply_gpu_composites=True",), ("dynamic_wi8_afp32",))
    assert plan.usable


@pytest.mark.parametrize("model", list(CLAIMED))
def test_each_rules_reason_names_every_checkpoint_whose_template_it_takes_unrecorded(model):
    """The reason names every owner `CANONICAL_UPSTREAM` accepts a template from, not
    one of them."""
    import re

    rules = identify(model)
    reason = rules.required_flags[0].reason
    owners = {
        owner
        for said in models.CANONICAL_UPSTREAM[rules.canonical_template].values()
        for owner in re.findall(r"LiquidAI/[A-Za-z0-9.\-]+(?=')", said)
    }
    assert model in owners
    for owner in owners:
        assert owner in reason, owner


@pytest.mark.parametrize("fixture", TOOL_HISTORY_ALIKE)
def test_arguments_given_as_a_json_string_are_refused_as_the_checkpoints_own_refuse_them(
    fixture,
):
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "weather", "arguments": '{"city": "Berlin"}'}}],
        },
        {"role": "user", "content": "q2"},
    ]
    _, canonical, _ = OWN[fixture]
    with pytest.raises(Exception, match="parse arguments with json.loads"):
        _own(messages, _fixture(f"{fixture}.chat_template.jinja"))
    rendered = _render(_body(canonical), _parts(messages), True)
    assert rendered.get("text") is None
    assert "parse arguments with json.loads" in str(rendered)
    # An empty JSON string is no arguments, on both sides.
    empty = [
        *messages[:1],
        {**messages[1], "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
    ]
    own = _own(empty, _fixture(f"{fixture}.chat_template.jinja"))
    assert own == _render(_body(canonical), _parts(empty), True).get("text")


def test_a_float_with_an_exponent_is_written_in_minijinjas_digits_as_the_reasons_say():
    """What LiteRT-LM's MiniJinja 2.14 prints for a float the checkpoint's own Jinja2
    prints with an exponent (the minijinja wheel, LiteRT-LM's renderer's crate)."""
    import minijinja

    rendered = minijinja.Environment().render_str(
        "{{ a | string }} {{ b | string }}", a=1e-7, b=1e20
    )
    assert rendered == "0.0000001 100000000000000000000.0"
    for model in ("LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-700M", "LiquidAI/LFM2.5-2.6B"):
        assert "1e-07 or 1e+20" in identify(model).required_flags[0].reason
