"""Gemma 4 31B: the rule, and the template its bundle carries.

The 31B bundle carries LiteRT-LM's canonical template for 12B, 26B and 31B with
two edits, a leading `bos_token` and nothing between a system message and the first
declaration (`models.GEMMA4_31B_TEMPLATE` says why). What the
runtime renders from it -- MiniJinja, content as a list of parts, no BOS, which
the session prepends from the start token -- must be what training renders from
the checkpoint's own template (`fixtures/gemma-4-31b-it-842da37.chat_template.jinja`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from minijinja_runtime import minijinja_render
from test_gemma4_tools import (
    ACCEPTED_SHAPES,
    CONVERSATIONS,
    MOBILE_ACTIONS,
    _conversation,
    _declared,
)

from litetune import models

FIXTURES = Path(__file__).parent / "fixtures"
OWN = FIXTURES / "gemma-4-31b-it-842da37.chat_template.jinja"
OWN_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"

PROMPTS = [
    "Classify the customer's banking message into one intent label.\n"
    "Message: My mother deposited a cheque into my account last week, why is it still "
    "not showing up?\nIntent:",
    "x",
    "Line one\n\nLine two with 'quotes' and \"double\" and {braces}",
]


def _rule() -> models.ModelRules:
    return next(r for r in models.RULES if r.family == "gemma-4-31b")


def _bundle_template() -> str:
    return models.canonical_template_text(models.GEMMA4_31B_TEMPLATE)


def _own(messages: list[dict], prompt: bool = True, **context) -> str:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
    )
    return env.from_string(OWN.read_text(encoding="utf-8")).render(
        messages=messages, bos_token="", add_generation_prompt=prompt, **context
    )


def test_the_fixture_is_the_file_it_names():
    assert hashlib.sha256(OWN.read_bytes()).hexdigest() == OWN_SHA256


def test_the_31b_rule_names_the_packaged_template():
    flags = {f.name: f for f in _rule().required_flags}
    value = flags[models.TEMPLATE_FLAG].value
    assert value == models.packaged_template(models.GEMMA4_31B_TEMPLATE)
    assert Path(value).read_text(encoding="utf-8") == _bundle_template()


def test_the_packaged_template_is_upstream_with_two_edits():
    header, _, body = _bundle_template().partition(models.CANONICAL_HEADER_END)
    upstream_sha, edits = models.CANONICAL_EDITS[models.GEMMA4_31B_TEMPLATE]
    assert len(edits) == 2
    upstream = body
    for before, after in edits:
        assert upstream.count(after) == 1
        upstream = upstream.replace(after, before, 1)
    assert hashlib.sha256(upstream.encode("utf-8")).hexdigest() == upstream_sha
    assert body.startswith("{{- bos_token -}}\n")
    assert "models/gemma4/chat_template.jinja" in header
    assert upstream_sha in header


def test_the_bundle_template_prints_the_bos_the_exporter_takes_for_a_start_token():
    """The exporter writes a start token only where the template, rendered for one
    user message, begins with the BOS (`_tokenizer_prepends_bos`); without one the
    runtime sent every 31B prompt one token short of the reference (50 against 51)."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def first(template: str) -> str:
        return env.from_string(template).render(
            messages=[{"role": "user", "content": [{"type": "text", "text": "x"}]}],
            bos_token="<bos>",
            add_generation_prompt=False,
        )

    before, after = models.CANONICAL_EDITS[models.GEMMA4_31B_TEMPLATE][1][0]
    assert first(_bundle_template()).startswith("<bos>")
    assert not first(_bundle_template().replace(after, before, 1)).startswith("<bos>")


@pytest.mark.parametrize("prompt", PROMPTS)
def test_a_user_prompt_renders_as_training_rendered_it(prompt):
    runtime = minijinja_render(
        _bundle_template(),
        [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
    )
    assert runtime == _own([{"role": "user", "content": prompt}])
    # The 31B generation prompt closes an empty thought block, which E4B's does not:
    # the difference that failed the rendering check with E4B's template.
    assert runtime.endswith("<|turn>model\n<|channel>thought\n<channel|>")


def test_the_31b_rule_is_on_the_tool_path_with_the_same_template():
    """One template for every bundle of this size, so tools change nothing it carries."""
    assert _rule().tool_path_template == models.GEMMA4_31B_TEMPLATE
    assert _rule().renders_declarations


@pytest.mark.parametrize("system", [False, True], ids=["no system message", "system message"])
@pytest.mark.parametrize("tools", [False, True], ids=["no tools", "tools"])
@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
def test_a_conversation_renders_as_training_rendered_it(name, tools, system, tmp_path):
    trained, served, prompt = _conversation(name, system)
    declared = {"tools": _declared(MOBILE_ACTIONS, tmp_path)} if tools else {}
    assert minijinja_render(
        _bundle_template(), served, add_generation_prompt=prompt, **declared
    ) == _own(trained, prompt, **declared)


@pytest.mark.parametrize("name", sorted(ACCEPTED_SHAPES))
def test_declarations_render_as_training_rendered_them(name, tmp_path):
    tools = _declared(ACCEPTED_SHAPES[name], tmp_path)
    assert minijinja_render(
        _bundle_template(),
        [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
        tools=tools,
    ) == _own([{"role": "user", "content": "x"}], tools=tools)
