"""The runtime-side tool-path script, against a fake `litert_lm`.

The script is a string, so it is `exec`'d and its `main` run against a fake
module -- the same technique `test_rendering.py` uses, and for the same reason:
the contract that matters is what it asks the runtime for and what it writes,
and neither needs a bundle to pin.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from litetune import toolpath
from litetune.evaluate import BACKEND_OBSERVED, runtime_engine_spec
from litetune.metrics import ToolCall
from litetune.toolpath import (
    _TOOL_PATH_SCRIPT,
    GRAMMAR_OFF_BY_DEFAULT_IN,
    ToolPathError,
    ToolPathProbe,
    ToolPathRow,
)

TOOLS = [
    {
        "type": "function",
        "function": {"name": "set_colour", "description": "d"},
    }
]


def _exec(source: str, name: str) -> dict:
    namespace: dict[str, Any] = {"__name__": name}
    exec(compile(source, name, "exec"), namespace)  # noqa: S102
    return namespace


@dataclass
class FakeRuntime:
    """What the script asked for, and what it was told."""

    replies: list[Any] = field(default_factory=list)
    conversations: list[dict] = field(default_factory=list)
    sent: list[str] = field(default_factory=list)
    create_raises: BaseException | None = None
    # What the native runtime writes to file descriptor 2 before a reply fails.
    logs: dict[int, str] = field(default_factory=dict)
    # Execute the declared tools, as the binding does with automatic calling on.
    execute_tools: bool = False


def _fake_litert_lm(runtime: FakeRuntime) -> Any:
    module: Any = types.ModuleType("litert_lm")

    class Conversation:
        def __enter__(self) -> Conversation:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def __init__(self, **kwargs: Any):
            runtime.conversations.append(kwargs)
            self.tools = kwargs.get("tools") or []

        def send_message(self, prompt: str) -> Any:
            runtime.sent.append(prompt)
            index = len(runtime.sent) - 1
            if index in runtime.logs:
                os.write(2, runtime.logs[index].encode("utf-8"))
            if runtime.execute_tools:
                for tool in self.tools:
                    tool.execute({})
            reply = runtime.replies[index]
            if isinstance(reply, BaseException):
                raise reply
            return reply

    class Engine:
        def __init__(self, model: str, backend: object, **kwargs: Any):
            module.opened = model
            # What the script built the engine with, so a test can see the
            # backend and the activation type reach it.
            module.engine_args = {"backend": backend, **kwargs}

        def __enter__(self) -> Engine:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def create_conversation(self, **kwargs: Any) -> Conversation:
            if runtime.create_raises is not None:
                raise runtime.create_raises
            return Conversation(**kwargs)

    class Tool:
        def get_tool_description(self) -> dict:
            raise NotImplementedError

        def execute(self, param: Any) -> Any:
            raise NotImplementedError

    module.Engine = Engine
    module.Tool = Tool
    module.Backend = types.SimpleNamespace(CPU=lambda: "cpu")

    # The shared engine block imports these. `FLOAT32` is 0 in the real enum,
    # and so here, so a test catches code that drops it for being falsy.
    class ActivationDataType:
        FLOAT32 = 0

        @classmethod
        def from_str(cls, value: str) -> Any:
            return {"fp32": cls.FLOAT32}.get(value.lower())

    module.ActivationDataType = ActivationDataType
    interfaces: Any = types.ModuleType("litert_lm.interfaces")
    interfaces.CPU = lambda: "cpu"
    interfaces.GPU = lambda: "gpu"
    module.interfaces = interfaces
    module.SamplerConfig = lambda **kwargs: kwargs
    module.ConstrainedDecodingConfig = lambda **kwargs: kwargs
    module.LogSeverity = types.SimpleNamespace(ERROR="error")
    module.set_min_log_severity = lambda level: None
    return module


def _run(
    runtime: FakeRuntime,
    tmp_path: Path,
    monkeypatch,
    model_type: str | None | Exception = "gemma3",
    tokenizers: frozenset[str] | Exception = frozenset({"SP_Tokenizer"}),
    litert_lm: str | None = None,
    **spec_extra,
) -> tuple[int, Path]:
    """Run the real script against a fake runtime; `model_type` is the model type
    the bundle's LlmMetadata is read to carry, or what reading it raises;
    `tokenizers` the same for the tokenizer sections its header lists. `litert_lm`,
    when given, is the version `runtime_version()` reports; otherwise it reports
    what is installed here, which is none."""
    fake = _fake_litert_lm(runtime)
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", fake.interfaces)
    out = tmp_path / "rows.json"
    spec_path = tmp_path / "spec.json"
    spec: dict[str, Any] = {
        "model": "bundle.litertlm",
        "prompts": ["make it red"],
        "tools": TOOLS,
        "max_tokens": 64,
        "constrained": True,
        "cache_dir": None,
        "out": str(out),
        "log": str(tmp_path / "runtime.log"),
        "mark": "litetune-test",
        # What `runtime_version()` reports here, where litert-lm is not
        # installed: the version whose log sentences were read.
        "log_read_from": None,
    }
    spec.update(spec_extra)
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["toolpath.py", str(spec_path)])
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")

    def read_type(path):
        if isinstance(model_type, Exception):
            raise model_type
        return model_type

    def read_header(path):
        if isinstance(tokenizers, Exception):
            raise tokenizers
        return set(tokenizers)

    script["bundle_model_type"] = read_type
    script["tokenizer_sections"] = read_header
    if litert_lm is not None:
        script["runtime_version"] = lambda: litert_lm
    code = script["main"]()
    return code, out


def _reply(name: str, arguments: dict) -> dict:
    return {
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
        "content": [],
    }


# -- what it asks the runtime for -------------------------------------------


@pytest.mark.parametrize("thinking", [False, None])
def test_every_conversation_asks_for_the_thinking_the_checkpoint_trained_with(
    tmp_path, monkeypatch, thinking
):
    """A Qwen3.5-4B trained with thinking off is asked for it on the tool path as on the
    text path (`thinking_kwargs`); a checkpoint with no setting is asked for nothing."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    extra = {} if thinking is None else {"enable_thinking": thinking}

    class ThinkingConfig:
        def __init__(self, enable_thinking=True):
            self.enable_thinking = enable_thinking

    real = _fake_litert_lm

    def with_thinking(rt):
        module = real(rt)
        module.ThinkingConfig = ThinkingConfig
        return module

    monkeypatch.setattr(sys.modules[__name__], "_fake_litert_lm", with_thinking)

    code, _ = _run(runtime, tmp_path, monkeypatch, **extra)

    assert code == 0
    assert runtime.conversations
    for kwargs in runtime.conversations:
        config = kwargs.get("thinking_config")
        if thinking is None:
            assert config is None
        else:
            assert config is not None and config.enable_thinking is thinking


def test_it_asks_the_runtime_the_question_an_application_asks(tmp_path, monkeypatch):
    """Declarations passed as `Tool` instances, automatic calling off.

    Automatic calling left on would have the runtime execute the declared tools
    and loop until prose -- running somebody's functions in order to measure a
    model, and measuring the loop rather than the call.
    """
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])

    code, _ = _run(runtime, tmp_path, monkeypatch)

    assert code == 0
    (args,) = runtime.conversations
    assert args["automatic_tool_calling"] is False
    assert args["max_output_tokens"] == 64
    assert [tool.get_tool_description() for tool in args["tools"]] == TOOLS


def test_a_declared_tool_asked_to_run_stops_the_run(tmp_path, monkeypatch):
    """With automatic calling off the binding returns before it can run a tool,
    so `execute` is unreachable. If it is ever reached anyway, the run stops
    and says so: the binding catches what `execute` raises and would hand the
    text back to the model as a tool response, changing the reply."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})], execute_tools=True)

    code, out = _run(runtime, tmp_path, monkeypatch)

    assert code == 3
    assert not out.exists()


@pytest.mark.parametrize("constrained", [True, False])
def test_the_decoding_mode_reaches_the_runtime(tmp_path, monkeypatch, constrained):
    """Both modes are the point: with the grammar on, a model that writes the
    wrong shape returns clean calls anyway, so a single number cannot say
    whether the model learned the format."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    _run(runtime, tmp_path, monkeypatch, constrained=constrained)

    (args,) = runtime.conversations
    assert args["constrained_decoding_config"] == {"enable": constrained}


def test_the_grammar_mode_is_refused_on_a_bundle_typed_lfm2(tmp_path, monkeypatch, capsys):
    """LiteRT-LM 0.21.0's LFM2 reader logs a warning with constrained decoding on and
    decodes without a grammar (through 0.20.0 it refused the conversation). Said as
    that, before any conversation."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(runtime, tmp_path, monkeypatch, model_type="lfm2", constrained=True)

    assert code == SCRIPT["CREATE_REFUSED"]
    assert not out.exists()
    assert runtime.conversations == []
    err = capsys.readouterr().err
    assert "the bundle is typed lfm2" in err
    assert "0.21.0 logs a warning" in err


@pytest.mark.parametrize("carried", ["generic_model", None, OSError("truncated")])
def test_a_bundle_not_typed_as_its_family_needs_is_not_measured(
    carried, tmp_path, monkeypatch, capsys
):
    """Typed otherwise, LFM's runtime reader hands every call back as text, and the
    rows would read as a model that never called a tool. Refused before any
    conversation; a spec that names no type checks none (every other test here)."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run_needing(runtime, tmp_path, monkeypatch, carried)

    assert code == SCRIPT["WRONG_TYPE"]
    assert not out.exists()
    assert runtime.conversations == []
    assert "where this family needs lfm2" in capsys.readouterr().err


def _run_needing(runtime, tmp_path, monkeypatch, carried):
    """`_run` with the spec naming lfm2 as the type the family needs."""
    fake = _fake_litert_lm(runtime)
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    monkeypatch.setitem(sys.modules, "litert_lm.interfaces", fake.interfaces)
    out = tmp_path / "rows-needing.json"
    spec_path = tmp_path / "spec-needing.json"
    spec_path.write_text(
        json.dumps(
            {
                "model": "bundle.litertlm",
                "prompts": ["make it red"],
                "tools": TOOLS,
                "max_tokens": 64,
                "constrained": False,
                "cache_dir": None,
                "out": str(out),
                "log": str(tmp_path / "runtime.log"),
                "mark": "litetune-test",
                "log_read_from": None,
                "model_type": "lfm2",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["toolpath.py", str(spec_path)])
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")

    def read_type(path):
        if isinstance(carried, Exception):
            raise carried
        return carried

    script["bundle_model_type"] = read_type
    return script["main"](), out


def test_a_bundle_typed_as_its_family_needs_is_measured(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run_needing(runtime, tmp_path, monkeypatch, "lfm2")

    assert code == 0 and out.exists()


def test_the_builders_api_missing_ends_the_run_rather_than_declining_the_grammar(
    tmp_path, monkeypatch
):
    """Every family's grammar-on mode would otherwise read as the runtime's refusal."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    with pytest.raises(ImportError):
        _run(runtime, tmp_path, monkeypatch, model_type=ImportError("no proto"), constrained=True)


def test_a_reason_keeps_no_antlr_line_that_quotes_the_model():
    reason_of = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")["reason_of"]
    log = (
        "E0918 12:00:00.000000 4242 conversation.cc:552] INTERNAL: y\n"
        "line 1:12 no viable alternative at input 'privateText'\n"
    )

    assert reason_of(log, True, "failed with status INTERNAL (13): y") == ("other", "INTERNAL: y")


def test_the_grammar_off_mode_runs_on_a_bundle_typed_lfm2(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(runtime, tmp_path, monkeypatch, model_type="lfm2", constrained=False)

    assert code == 0 and out.exists()


@pytest.mark.parametrize("model_type", ["gemma3", "gemma3n", "function_gemma", "gemma4"])
@pytest.mark.parametrize("litert_lm", ["0.21.0", "0.20.0"])
def test_a_type_whose_reader_builds_the_grammar_is_measured_grammar_on(
    model_type, litert_lm, tmp_path, monkeypatch
):
    """The readers of LiteRT-LM 0.21.0 that override CreateConstraint, with a
    SentencePiece tokenizer on a runtime that needs one."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(
        runtime,
        tmp_path,
        monkeypatch,
        model_type=model_type,
        litert_lm=litert_lm,
        constrained=True,
    )

    assert code == 0 and out.exists()


@pytest.mark.parametrize(
    ("model_type", "said"),
    [
        ("qwen4", "typed qwen4, and LiteRT-LM 0.21.0's reader for that type builds no"),
        ("minicpm5", "typed minicpm5, and LiteRT-LM 0.21.0's reader for that type builds no"),
        ("fast_vlm", "typed fast_vlm, and LiteRT-LM 0.21.0's reader for that type builds no"),
        ("generic_model", "typed generic_model, and LiteRT-LM's generic reader has no grammar"),
        ("qwen3", "typed qwen3, and LiteRT-LM's Qwen reader"),
        (None, "typed nothing, and LiteRT-LM 0.21.0's reader for that type builds no"),
    ],
)
def test_any_other_type_is_refused_the_grammar_on_mode_by_name(
    model_type, said, tmp_path, monkeypatch, capsys
):
    """An allowlist: a reader that does not override CreateConstraint answers
    UNIMPLEMENTED, which 0.21.0's conversation takes as no constraint, so the rows
    would be the grammar-off run reported as grammar on."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(
        runtime, tmp_path, monkeypatch, model_type=model_type, litert_lm="0.21.0", constrained=True
    )

    assert code == SCRIPT["CREATE_REFUSED"]
    assert not out.exists() and runtime.conversations == []
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("litert_lm", ["0.20.0", "0.17.1", None])
def test_before_0_21_a_bundle_with_no_sentencepiece_tokenizer_is_refused_grammar_on(
    litert_lm, tmp_path, monkeypatch, capsys
):
    """v0.17.1 through v0.20.0 build the grammar only from a SentencePiece tokenizer and,
    where there is none, log a warning and decode without it. On a runtime whose version
    was not read, the same."""
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(
        runtime,
        tmp_path,
        monkeypatch,
        tokenizers=frozenset({"HF_Tokenizer_Zlib"}),
        litert_lm=litert_lm,
        constrained=True,
    )

    assert code == SCRIPT["CREATE_REFUSED"]
    assert not out.exists() and runtime.conversations == []
    err = capsys.readouterr().err
    assert "no SentencePiece tokenizer (HF_Tokenizer_Zlib)" in err
    assert (f"litert-lm {litert_lm}, older than 0.21.0" if litert_lm else "not read") in err


@pytest.mark.parametrize("litert_lm", ["0.21.0", "0.22.0.dev20261221"])
def test_from_0_21_the_tokenizer_does_not_decide_the_grammar_on_mode(
    litert_lm, tmp_path, monkeypatch
):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(
        runtime,
        tmp_path,
        monkeypatch,
        tokenizers=OSError("never read"),
        litert_lm=litert_lm,
        constrained=True,
    )

    assert code == 0 and out.exists()


def test_the_grammar_off_mode_does_not_need_a_sentencepiece_tokenizer(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, out = _run(
        runtime,
        tmp_path,
        monkeypatch,
        tokenizers=frozenset({"HF_Tokenizer_Zlib"}),
        litert_lm="0.20.0",
        constrained=False,
    )

    assert code == 0 and out.exists()


def test_a_header_that_cannot_be_read_does_not_pass_as_grammar_on(tmp_path, monkeypatch, capsys):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, _ = _run(
        runtime,
        tmp_path,
        monkeypatch,
        tokenizers=OSError("truncated"),
        litert_lm="0.20.0",
        constrained=True,
    )

    assert code == SCRIPT["CREATE_REFUSED"]
    assert "OSError: truncated" in capsys.readouterr().err


def test_a_model_type_that_cannot_be_read_does_not_pass_as_grammar_on(
    tmp_path, monkeypatch, capsys
):
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    code, _ = _run(
        runtime, tmp_path, monkeypatch, model_type=OSError("truncated"), constrained=True
    )

    assert code == SCRIPT["CREATE_REFUSED"]
    assert "could not read the bundle's model type (OSError: truncated)" in capsys.readouterr().err


# -- what it writes ----------------------------------------------------------


def _rows_written(out: Path) -> list[dict]:
    written = json.loads(out.read_text(encoding="utf-8"))
    return written["rows"]


def test_a_structured_call_comes_back_with_its_argument_types(tmp_path, monkeypatch):
    """The runtime types the arguments, and that survives to the row.

    Flattening them here would throw away the thing the tool path has that the
    text path does not.
    """
    # What v0.16.1 handed over for `hour:7`, a double; the row keeps the type.
    runtime = FakeRuntime(replies=[_reply("set_alarm", {"hour": 7.0, "loud": True})])

    _, out = _run(runtime, tmp_path, monkeypatch)

    (row,) = _rows_written(out)
    assert row == {
        "index": 0,
        "calls": [{"name": "set_alarm", "arguments": {"hour": 7.0, "loud": True}}],
        "text": "",
        "error": None,
        "kind": None,
    }


def test_an_integer_the_runtime_hands_over_stays_an_integer(tmp_path, monkeypatch):
    """What v0.17.1 and v0.18.0 hand over for `hour:7`: an int, and the row keeps it one."""
    runtime = FakeRuntime(replies=[_reply("set_alarm", {"hour": 7})])

    _, out = _run(runtime, tmp_path, monkeypatch)

    (row,) = _rows_written(out)
    assert row["calls"] == [{"name": "set_alarm", "arguments": {"hour": 7}}]
    assert type(row["calls"][0]["arguments"]["hour"]) is int


def test_every_call_in_a_reply_is_kept(tmp_path, monkeypatch):
    """An application acts on each call it is handed, so a second one is part of
    the answer. Keeping only the first scored a reply with an extra call as a
    clean match."""
    reply = _reply("set_colour", {"colour": "red"})
    reply["tool_calls"].append({"type": "function", "function": {"name": "open_app"}})
    runtime = FakeRuntime(replies=[reply])

    _, out = _run(runtime, tmp_path, monkeypatch)

    (row,) = _rows_written(out)
    assert [call["name"] for call in row["calls"]] == ["set_colour", "open_app"]


def test_the_runtimes_version_is_written_beside_the_rows(tmp_path, monkeypatch):
    """A manifest that cannot say which runtime produced its rows cannot be
    compared with a run on another one."""
    import importlib.metadata

    real = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "0.17.1" if name == "litert-lm" else real(name),
    )
    runtime = FakeRuntime(replies=[_reply("set_colour", {})])

    _, out = _run(runtime, tmp_path, monkeypatch)

    assert json.loads(out.read_text(encoding="utf-8"))["runtime_version"] == "0.17.1"


def test_a_reply_with_no_call_is_a_result_not_a_failure(tmp_path, monkeypatch):
    """A model that answered in prose instead of calling anything is something
    to see, and a row with neither a call nor text could not be told from one
    that failed."""
    runtime = FakeRuntime(replies=[{"content": [{"text": "I cannot do that."}]}])

    _, out = _run(runtime, tmp_path, monkeypatch)

    (row,) = _rows_written(out)
    assert row["calls"] == []
    assert row["error"] is None
    assert row["text"] == "I cannot do that."


def test_every_prompt_gets_a_row_in_order(tmp_path, monkeypatch):
    prompts = ["a", "b", "c"]
    runtime = FakeRuntime(replies=[_reply("t", {"i": i}) for i in range(3)])

    _, out = _run(runtime, tmp_path, monkeypatch, prompts=prompts)

    rows = _rows_written(out)
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert runtime.sent == prompts
    # One conversation per prompt: every row is a first turn, as every other
    # measurement in this project asks it.
    assert len(runtime.conversations) == 3


# -- how it fails ------------------------------------------------------------

# The exception shape in LiteRT-LM 0.19.1 (`litertlm_api.cc`, `ReturnIfError`).
SEND_FAILED = RuntimeError(
    "litert_lm_conversation_send_message failed with status INTERNAL (13): send refused"
)
# What the runtime logs when its parser refuses a reply (`parser_utils.cc`,
# `c/conversation.cc`): the model's code block and full response in it.
PARSE_FAILURE_LOG = (
    "E0918 12:00:00.000000 4242 conversation.cc:552] Failed to send message: "
    "INVALID_ARGUMENT: Failed to parse tool calls from code block: call:secret_tool{}\n"
    "full response: SECRET card 4111\nerror: Failed to parse FC tool calls\n"
)
SCRIPT = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")
PINNED = (f"litert-lm=={GRAMMAR_OFF_BY_DEFAULT_IN}",)


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ({"content": [{"type": "text", "text": "an"}, {"type": "text", "text": "swer"}]}, "answer"),
        # A v0.18.0 `Message` keeps a string `content` as the string; read one
        # item at a time it would only have come out right by accident.
        ({"content": "answer"}, "answer"),
        # Kept as it came, whitespace included.
        ({"content": " answer\n"}, " answer\n"),
        ({"content": ["an", "swer"]}, "answer"),
        ({"tool_calls": []}, ""),
    ],
)
def test_the_prose_beside_a_call_is_read_in_every_shape_the_binding_returns(reply, text):
    assert SCRIPT["text_of"](reply) == text


def started(mark: str, row: int) -> str:
    return f"\n{mark} {SCRIPT['STARTED']} {row}\n"


def finished(mark: str, row: int) -> str:
    return f"\n{mark} {SCRIPT['FINISHED']} {row}\n"


def test_a_reply_the_runtime_refused_carries_the_kind_of_reason_from_its_log(tmp_path, monkeypatch):
    """The binding says only that the reply failed; the runtime says why, on its
    log. A parse failure's message carries the model's code block and response
    (`parser_utils.cc`), which must not travel into a manifest a bundle ships,
    so it is kept as its kind. The log lines are absl's shape."""
    runtime = FakeRuntime(
        replies=[_reply("set_colour", {"colour": "red"}), SEND_FAILED, SEND_FAILED, SEND_FAILED],
        logs={
            1: "E0918 12:00:00.000000 4242 conversation.cc:552] Failed to send message: "
            "INVALID_ARGUMENT: Failed to parse tool calls from code block: call:secret_tool{}\n"
            "full response: the model's private text\nerror: Failed to parse FC tool calls\n",
            2: "E0918 12:00:00.000000 4242 conversation.cc:552] Failed to send message: "
            "Input token ids are too long. Exceeding the maximum number of tokens allowed: "
            "4101 >= 4096\n",
            3: "E0918 12:00:00.000000 4242 conversation.cc:552] Failed to send message: "
            "INTERNAL: something else\n",
        },
    )

    code, out = _run(runtime, tmp_path, monkeypatch, prompts=["a", "b", "c", "d"])

    assert code == 0
    rows = _rows_written(out)
    assert rows[0]["calls"] and rows[0]["error"] is None and rows[0]["kind"] is None
    assert [row["kind"] for row in rows[1:]] == ["parse", "too_long", "other"]
    assert "secret_tool" not in json.dumps(rows) and "private text" not in json.dumps(rows)
    # Anything else in the runtime's own words, without absl's prefix.
    assert rows[3]["error"] == "Failed to send message: INTERNAL: something else"
    assert all(row["calls"] == [] for row in rows[1:])


def test_a_reply_refused_with_its_reason_in_the_exception_alone_is_scored_as_parse(
    tmp_path, monkeypatch
):
    """The script hands `reason_of` the exception, and keeps none of it."""
    raised = RuntimeError(
        "litert_lm_conversation_send_message failed with status INVALID_ARGUMENT (3): Failed "
        "to parse tool calls from code block: [secret_tool(x=Bella Ristorante)]"
    )
    runtime = FakeRuntime(
        replies=[raised], logs={0: "line 1:12 no viable alternative at input 'x'\n"}
    )

    code, out = _run(runtime, tmp_path, monkeypatch)

    assert code == 0
    (row,) = _rows_written(out)
    assert row["kind"] == "parse"
    assert "secret_tool" not in json.dumps(row)


def test_a_parse_failure_said_only_in_the_exception_is_a_parse_failure():
    """LiteRT-LM 0.20.0's LFM2 reader: the log holds only the ANTLR parser's line,
    which quotes the model; the binding's exception carries the status. Read for
    the kind, and neither is kept."""
    reason_of = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")["reason_of"]
    raised = (
        "litert_lm_conversation_send_message failed with status INVALID_ARGUMENT (3): Failed "
        "to parse tool calls from code block: [show_map(query=Ristorante Bella)]"
    )

    kind, reason = reason_of(
        "line 1:12 no viable alternative at input 'RistoranteBella'\n", True, raised
    )

    assert kind == "parse"
    assert "Ristorante" not in reason
    too_long = "failed with status INVALID_ARGUMENT (3): Input token ids are too long. 4101 >= 4096"
    assert reason_of("", True, too_long)[0] == "too_long"
    assert reason_of("", True, "failed with status INTERNAL (13): arena")[0] == "other"


@pytest.mark.parametrize(
    "raised",
    [
        TypeError("send_message() got an unexpected keyword"),
        # The binding's own, beside the no-reply one (`conversation.py`).
        RuntimeError("Conversation is closed."),
    ],
)
def test_an_exception_that_is_not_a_missing_reply_ends_the_run(tmp_path, monkeypatch, raised):
    """Found in review: any exception from `send_message` was scored as the
    model's wrong answer -- an API change, memory, a closed conversation. Only
    the binding's own no-reply error is a result about a row."""
    runtime = FakeRuntime(replies=[raised])

    with pytest.raises(type(raised), match=re.escape(str(raised))):
        _run(runtime, tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "log, reason",
    [
        ("", "nothing in its log"),
        # Found in review: a line with neither word was reported as nothing.
        (
            "E0918 12:00:00.000000 4242 conversation.cc:552] RESOURCE_EXHAUSTED: arena\n",
            "RESOURCE_EXHAUSTED: arena",
        ),
        (
            "Failed to open x\nFailed to send message: INTERNAL: y\n",
            "Failed to send message: INTERNAL: y",
        ),
        # A blank line last is not the runtime's last word.
        ("E0918 12:00:00.000000 4242 x.cc:1] INTERNAL: y\n\n", "INTERNAL: y"),
    ],
)
def test_a_reason_litetune_does_not_read_is_the_runtimes_last_word(log, reason):
    reason_of = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")["reason_of"]

    assert reason_of(log) == ("other", reason)


@pytest.mark.parametrize("where", ["log", "raised"])
@pytest.mark.parametrize("quote", [True, False])
def test_the_grammars_own_refusal_is_named_not_quoted(where, quote):
    """0.21.0's sentence when the LLGuidance provider cannot build one message's
    tool-call constraint (`llg_constraint_provider.cc:252-254`, returned through
    `conversation.cc:733-737`) is named as the grammar's on any runtime version,
    unread as the model's (kind `other`), and its detail is not kept."""
    reason_of = _exec(_TOOL_PATH_SCRIPT, "toolpath_script_under_test")["reason_of"]
    said = (
        "E1222 10:00:00.000000 4242 conversation.cc:737] INTERNAL: Failed to create "
        "LLGuidance constraint: detail_from_the_runtime\n"
    )
    log, raised = (said, "") if where == "log" else ("", said)

    kind, reason = reason_of(log, quote, raised)

    assert kind == "other"
    assert reason == "the runtime could not build this reply's tool-call grammar (LLGuidance)"


def test_a_conversation_that_cannot_be_created_ends_the_run(tmp_path, monkeypatch):
    """Not a row failure. If the runtime will not take these declarations at
    all, nothing was measured, and reporting every prompt as a wrong answer
    would be a statement about the model that no measurement supports."""
    runtime = FakeRuntime(
        replies=[], create_raises=RuntimeError("tools are not supported by this bundle")
    )

    code, out = _run(runtime, tmp_path, monkeypatch, prompts=["a", "b"])

    # Its own exit, so the parent can tell it from a crash: with the grammar on
    # it is the grammar's refusal.
    assert code == SCRIPT["CREATE_REFUSED"] == 4
    assert not out.exists()


# -- the probe around it -----------------------------------------------------


class _WritingEnv:
    """A runtime environment whose script writes `written` as its output."""

    name = "runtime"

    def __init__(self, written: Any):
        self.written = written

    def provision(self, events=None):
        return None

    def run(self, argv, timeout=None):
        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        Path(spec["out"]).write_text(json.dumps(self.written), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stderr="")


def _row(index: int, **fields: Any) -> dict:
    return {"index": index, "calls": [], "text": "", "error": None, "kind": None} | fields


def test_a_script_that_writes_the_wrong_number_of_rows_is_a_harness_failure(tmp_path):
    """Silent truncation would score the missing prompts as unanswered."""
    probe = ToolPathProbe(
        model=tmp_path / "m.litertlm", declarations=TOOLS, env=_WritingEnv({"rows": [_row(0)]})
    )

    with pytest.raises(ToolPathError, match="wrote 1 rows for 2 prompts"):
        probe.observe(["a", "b"], constrained=True)


@pytest.mark.parametrize(
    "rows",
    [
        [_row(1), _row(0)],  # swapped: scoring pairs by position
        [_row(0, calls={"name": "t"}), _row(1)],
        [_row(0), "not a row"],
        [_row(0, calls=[{"name": "t", "arguments": "oops"}]), _row(1)],
        [_row(0, error="boom"), _row(1)],  # an error needs its kind
        [_row(0, kind="parse"), _row(1)],  # and a kind its error
        [_row(0, error="x", kind="parse", calls=[{"name": "t", "arguments": {}}]), _row(1)],
    ],
)
def test_a_row_that_is_not_the_row_at_its_position_is_a_harness_failure(tmp_path, rows):
    """Found in review: a row was built with `ToolPathRow(**row)` and its index
    never checked, so two swapped rows were scored against each other's
    targets, and an unexpected field escaped as a `TypeError` from a backend
    that promises never to raise."""
    probe = ToolPathProbe(
        model=tmp_path / "m.litertlm", declarations=TOOLS, env=_WritingEnv({"rows": rows})
    )

    with pytest.raises(ToolPathError):
        probe.observe(["a", "b"], constrained=True)


class _Crashing(_WritingEnv):
    """A script that died, leaving `log(mark)` in its log and exiting `code`."""

    requirements = PINNED

    def __init__(self, log, code=-6, stderr=""):
        self.log, self.code, self.stderr = log, code, stderr

    def run(self, argv, timeout=None):
        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        Path(spec["log"]).write_text(self.log(spec["mark"]), encoding="utf-8")
        return types.SimpleNamespace(returncode=self.code, stderr=self.stderr)


def test_a_native_crash_leaves_its_reason_in_the_error(tmp_path):
    """Found in review: fd 2 pointed at an unlinked temporary file during a
    reply, so a native abort's reason vanished with the process and the run
    said "no stderr". The log is a file the parent reads."""
    env = _Crashing(
        lambda m: started(m, 0) + "F0918 kv_cache.cc:12] Check failed: kv_cache != nullptr\n"
    )
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError, match="on prompt 0: .*kv_cache != nullptr"):
        probe.observe(["a"], constrained=False)


@pytest.mark.parametrize(
    "last, reason",
    [
        ("F0918 kv_cache.cc:12] Check failed: kv_cache != nullptr\n", "kv_cache != nullptr"),
        # Died after the parser refused this one: its kind, never its text.
        (PARSE_FAILURE_LOG, "its call parser rejected the generation"),
    ],
    ids=["native-crash", "parser-refusal"],
)
def test_a_crash_quotes_only_the_prompt_it_died_on_and_never_the_models_text(
    tmp_path, last, reason
):
    """Found in review: the whole log went into the error, and the log holds
    every earlier reply's parse failure, each with the model's code block and
    full response -- into the manifest a bundle ships, and named as the reason
    for a crash on another prompt."""

    env = _Crashing(
        lambda m: started(m, 0) + PARSE_FAILURE_LOG + finished(m, 0) + started(m, 1) + last
    )
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError) as caught:
        probe.observe(["a", "b"], constrained=True)

    said = str(caught.value)
    assert reason in said.split("on prompt 1: ", 1)[1]
    assert "SECRET" not in said and "secret_tool" not in said


def test_a_death_between_replies_is_not_blamed_on_the_reply_before_it(tmp_path):
    """Found in review: nothing marked where a reply ended, so a conversation
    that could not be created for prompt 1 was reported as prompt 0's parse
    refusal."""
    env = _Crashing(
        lambda m: started(m, 0) + PARSE_FAILURE_LOG + finished(m, 0),
        code=3,
        stderr="could not create a conversation with declarations: ValueError: gone",
    )
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError) as caught:
        probe.observe(["a", "b"], constrained=False)

    assert "on prompt" not in str(caught.value)
    assert "ValueError: gone" in str(caught.value)


def test_a_mark_the_model_wrote_is_not_a_mark(tmp_path):
    """Found in review: the marks were a fixed sentence, and a parse failure's
    log line carries the model's full response -- which could write one, and
    have what followed it quoted. The run's marks carry a token drawn for it."""
    forged = "litetune tool path: prompt SECRET\nlitetune-0000 started prompt 9\nSECRET too\n"
    env = _Crashing(lambda m: started(m, 0) + "F0918 x.cc:1] Check failed: real\n" + forged)
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError) as caught:
        probe.observe(["a"], constrained=False)

    assert "on prompt 0:" in str(caught.value)
    assert "on prompt 9" not in str(caught.value)


def test_a_crash_log_is_quoted_only_where_the_runtime_is_the_one_read(tmp_path):
    """On another runtime a parse failure worded differently would not read as
    one, and its line carries the model's text."""
    env = _Crashing(lambda m: started(m, 0) + "E0918 x.cc:1] Reworded failure: SECRET\n")
    env.requirements = ("litert-lm==0.17.0",)
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError) as caught:
        probe.observe(["a"], constrained=False)

    assert "SECRET" not in str(caught.value)
    assert "not quoted" in str(caught.value)


def test_the_script_marks_each_reply_in_the_log_with_the_mark_the_parent_reads(
    tmp_path, monkeypatch
):
    runtime = FakeRuntime(replies=[SEND_FAILED, SEND_FAILED], logs={0: "first\n", 1: "second\n"})

    _run(runtime, tmp_path, monkeypatch, prompts=["a", "b"])

    log = (tmp_path / "runtime.log").read_text(encoding="utf-8")
    order = [
        started("litetune-test", 0),
        "first",
        finished("litetune-test", 0),
        started("litetune-test", 1),
        "second",
        finished("litetune-test", 1),
    ]
    positions = [log.index(part) for part in order]
    assert positions == sorted(positions)


def test_a_row_reason_is_quoted_only_on_the_runtime_whose_log_was_read(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[SEND_FAILED], logs={0: "E0918 x.cc:1] INTERNAL: SECRET\n"})

    _, out = _run(runtime, tmp_path, monkeypatch, log_read_from="0.17.1")

    (row,) = _rows_written(out)
    assert row["kind"] == "other"
    assert "SECRET" not in row["error"]


def test_output_that_is_not_json_is_a_harness_failure(tmp_path):
    class Garbled(_WritingEnv):
        def run(self, argv, timeout=None):
            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            Path(spec["out"]).write_text("{not json", encoding="utf-8")
            return types.SimpleNamespace(returncode=0, stderr="")

    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=Garbled(None))

    with pytest.raises(ToolPathError, match="unreadable"):
        probe.observe(["a"], constrained=True)


def test_a_row_hands_an_application_no_reply_or_its_calls():
    one = {"name": "t", "arguments": {"hour": 7.0}}
    assert ToolPathRow(0, error="boom", kind="other").refused is True
    assert ToolPathRow(0, error="x", kind="parse").handed is None
    assert ToolPathRow(0, calls=(one,)).refused is False
    assert ToolPathRow(0, calls=(one,)).handed == [ToolCall("t", {"hour": 7})]
    assert ToolPathRow(0, calls=(one, one)).handed == [ToolCall("t", {"hour": 7})] * 2
    # Prose is a reply without a call, which is not no reply.
    assert ToolPathRow(0).handed == []


# -- the backend, and how `verify` picks it ----------------------------------


from conftest import FakeBackend, call_text, correct_texts, labelled_rows  # noqa: E402

from litetune.prompt_mode import PromptMode  # noqa: E402
from litetune.toolpath import ToolPathBackend  # noqa: E402
from litetune.verify import (  # noqa: E402
    BackendPair,
    ReferenceRole,
    Status,
    VerifyRequest,
    build_backends,
    run_verify,
)

FUNCTIONGEMMA = "google/functiongemma-270m-it"
DECLS = [{"type": "function", "function": {"name": "change_background_color", "description": "d"}}]


@dataclass
class CannedEnv:
    """A runtime environment that answers the script with canned rows per mode."""

    by_mode: dict[str, list[dict]]
    name: str = "runtime"
    fail: str | None = None
    # Fail only these modes, when `fail` is set; every mode otherwise.
    fail_modes: tuple[str, ...] = ("constrained", "unconstrained")
    runtime_version: str | None = GRAMMAR_OFF_BY_DEFAULT_IN
    # The runtime pin, built from `GRAMMAR_OFF_BY_DEFAULT_IN` (equal to what
    # `envs.RUNTIME` pins, which a test holds), recorded beside what ran.
    requirements: tuple[str, ...] = PINNED
    # A mode that reports another runtime than `runtime_version`, by mode.
    runtime_by_mode: dict[str, str | None] = field(default_factory=dict)
    # The device report each mode's script writes, by mode; absent means the
    # script wrote none.
    device_by_mode: dict[str, dict] = field(default_factory=dict)
    fail_code: int = 3
    # Every spec the script was handed, so a test can see what reached it.
    specs: list[dict] = field(default_factory=list)
    # What each mode's script writes to stderr, by mode; empty otherwise.
    stderr_by_mode: dict[str, str] = field(default_factory=dict)

    def provision(self, events=None):
        return None

    def run(self, argv, timeout=None):
        spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        mode = "constrained" if spec["constrained"] else "unconstrained"
        if self.fail is not None and mode in self.fail_modes:
            return types.SimpleNamespace(returncode=self.fail_code, stderr=self.fail)
        written = {
            "runtime_version": self.runtime_by_mode.get(mode, self.runtime_version),
            "rows": self.by_mode[mode],
        }
        if mode in self.device_by_mode:
            written["device"] = self.device_by_mode[mode]
        Path(spec["out"]).write_text(json.dumps(written), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stderr=self.stderr_by_mode.get(mode, ""))


PARSE_REFUSED = "its call parser rejected the generation"


def _rows(rows_, hits: int, refusals: int = 0) -> list[dict]:
    """A row per example: `hits` correct calls, then `refusals` refusals, then misses."""
    out = []
    for i, row in enumerate(rows_):
        target = row["target"]
        if i < hits:
            calls = [{"name": target["name"], "arguments": target["args"]}]
            out.append(_row(i, calls=calls))
        elif i < hits + refusals:
            out.append(_row(i, error=PARSE_REFUSED, kind="parse"))
        else:
            out.append(_row(i, calls=[{"name": target["name"], "arguments": {"color": "no"}}]))
    return out


def marked(texts: list[str]) -> list[str]:
    """Calls in their markers, which is how the reference writes them and the
    only place the runtime reads a call."""
    return [f"<start_function_call>{t}<end_function_call>" for t in texts]


def _verify(tmp_path, rows_, by_mode, reference_texts=None, request_extra=None, **kwargs):
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    env = CannedEnv(by_mode=by_mode, **kwargs)
    candidate = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference="org/reference",
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        **(request_extra or {}),
    )
    reference = FakeBackend(
        model="org/reference",
        texts=reference_texts if reference_texts is not None else marked(correct_texts(rows_)),
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    return run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))


def test_the_score_is_the_call_the_runtime_returned(tmp_path):
    """Not text this re-parsed. The runtime's parser is the one being measured,
    because it is the one an application depends on."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 6), "unconstrained": _rows(rows_, 6)}
    )

    assert result.status in (Status.PASSED, Status.FAILED_GATE, Status.INCONCLUSIVE)
    assert result.manifest["quality"]["candidate"]["exact_match"]["value"] == pytest.approx(0.75)
    assert result.manifest["tool_path"]["modes"]["constrained"]["score"]["n"] == 8


def test_an_integer_the_runtime_returns_as_a_double_scores_as_that_integer(tmp_path):
    """LiteRT-LM v0.16.1 handed `hour:7` back as `7.0` (v0.17.1 keeps it `7`). Scored as the string
    `"7.0"`, every correct integer argument was wrong on the tool path while the
    reference, parsing `hour:7` itself, got it right -- a conversion cost made
    of nothing but a type. mobile-actions has string arguments only, so the
    measured run could not see it."""
    rows_ = [
        {"prompt": f"wake me at {h}", "target": {"name": "set_alarm", "args": {"hour": h}}}
        for h in range(8)
    ]
    returned = [
        _row(h, calls=[{"name": "set_alarm", "arguments": {"hour": float(h)}}]) for h in range(8)
    ]

    result = _verify(tmp_path, rows_, {"constrained": returned, "unconstrained": returned})

    modes = result.manifest["tool_path"]["modes"]
    assert modes["constrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)
    assert modes["unconstrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)
    assert result.manifest["attribution"]["conversion_cost"]["value"] == pytest.approx(0.0)


def test_an_integer_the_runtime_returns_as_an_integer_scores_as_that_integer(tmp_path):
    """v0.17.1's shape of the same answer."""
    rows_ = [
        {"prompt": f"wake me at {h}", "target": {"name": "set_alarm", "args": {"hour": h}}}
        for h in range(8)
    ]
    returned = [_row(h, calls=[{"name": "set_alarm", "arguments": {"hour": h}}]) for h in range(8)]

    result = _verify(tmp_path, rows_, {"constrained": returned, "unconstrained": returned})

    modes = result.manifest["tool_path"]["modes"]
    assert modes["constrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)
    assert modes["unconstrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)


def test_a_list_the_runtime_returns_as_its_string_is_another_answer(tmp_path):
    """The tool path reads arrays, so a list argument handed back as the string `str()` or
    `json.dumps` writes for it is a different value than the list (#241)."""
    rows_ = [
        {"prompt": f"wake me at {h}", "target": {"name": "set_alarms", "args": {"hours": [h, 9]}}}
        for h in range(8)
    ]
    as_text = [
        _row(h, calls=[{"name": "set_alarms", "arguments": {"hours": f"[{h}, 9]"}}])
        for h in range(8)
    ]
    as_list = [
        _row(h, calls=[{"name": "set_alarms", "arguments": {"hours": [h, 9]}}]) for h in range(8)
    ]

    result = _verify(tmp_path, rows_, {"constrained": as_list, "unconstrained": as_text})

    modes = result.manifest["tool_path"]["modes"]
    assert modes["constrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)
    assert modes["unconstrained"]["score"]["exact_match"]["value"] == pytest.approx(0.0)


def test_both_decoding_modes_are_reported(tmp_path):
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 4)}
    )

    path = result.manifest["tool_path"]["modes"]
    assert path["constrained"]["score"]["exact_match"]["value"] == pytest.approx(1.0)
    assert path["unconstrained"]["score"]["exact_match"]["value"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "on, off, direction",
    [(8, 4, "The grammar raised the score"), (4, 8, "The grammar lowered the score")],
)
def test_modes_that_disagree_say_which_way(tmp_path, on, off, direction):
    """The first wording said a gap was "the model leaning on the grammar", and
    the one gap ever measured went the other way: the grammar removed arguments."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, on), "unconstrained": _rows(rows_, off)}
    )

    (text,) = [x for x in result.manifest["limitations"] if "did not agree" in x]
    assert direction in text
    assert "grammar-off number is what an application gets by default" in text


def test_modes_that_agree_raise_none(tmp_path):
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 6), "unconstrained": _rows(rows_, 6)}
    )

    assert not any("did not agree" in limitation for limitation in result.manifest["limitations"])


def test_a_prompt_the_runtime_gave_no_reply_to_is_a_wrong_answer(tmp_path):
    """Found in review: such rows were kept out of every score, so the worse the
    candidate the easier the comparison -- 195 of 200 refused read as a cost of
    0.0 over five. An application handed no reply has nothing to act on, and
    the reference's unparseable text is already a wrong answer on its side."""
    rows_ = labelled_rows(8)
    both = _rows(rows_, hits=6, refusals=2)
    result = _verify(tmp_path, rows_, {"constrained": both, "unconstrained": both})

    mode = result.manifest["tool_path"]["modes"]["unconstrained"]
    assert mode["score"]["n"] == 8
    assert mode["score"]["exact_match"]["value"] == pytest.approx(0.75)
    assert (mode["no_reply"], mode["parse_refusals"], mode["too_long"]) == (2, 2, 0)
    assert result.manifest["quality"]["reference"]["n"] == 8
    assert any(
        "gave no reply to 2 prompts: 2 because its call parser rejected the generation" in text
        and "grammar off" in text
        for text in result.manifest["limitations"]
    )


def test_a_worse_candidate_does_not_pass_more_easily(tmp_path):
    rows_ = labelled_rows(40)
    result = _verify(
        tmp_path,
        rows_,
        {
            "constrained": _rows(rows_, hits=3, refusals=37),
            "unconstrained": _rows(rows_, hits=3, refusals=37),
        },
        request_extra={"max_conversion_cost": 0.05},
    )

    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["value"] == pytest.approx(37 / 40)
    assert result.status is Status.FAILED_GATE


def test_a_model_whose_own_output_never_parses_is_a_verdict_about_the_model(tmp_path):
    """The case this change started from: clean calls with the grammar on,
    refused with it off. It ended as a harness failure -- "says nothing about
    the model" -- which is the one thing it does say something about."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"constrained": _rows(rows_, hits=8), "unconstrained": _rows(rows_, 0, refusals=8)},
    )

    assert result.status is Status.FAILED_SMOKE
    (check,) = result.manifest["liveness"]["candidate"]["checks"]
    assert "with the grammar off, 0 of 8 prompts returned a call" in check["detail"]
    # Found in review: the run stopped here with the runtime's reasons lost.
    assert "8 because its call parser rejected the generation" in check["detail"]
    modes = result.manifest["tool_path"]["modes"]
    assert modes["unconstrained"]["parse_refusals"] == 8
    assert modes["constrained"]["no_reply"] == 0
    # A reply refused is not a reply in prose.
    assert check["observed"]["without_a_call"] == 0


def test_a_model_that_answered_in_prose_is_said_to_have(tmp_path):
    """Found in review: only a row with no reply was given a reason, so a
    liveness failure on prose read as if nothing had come back."""
    rows_ = labelled_rows(8)
    prose = [_row(i, text="I cannot do that.") for i in range(8)]

    result = _verify(tmp_path, rows_, {"constrained": prose, "unconstrained": prose})

    assert result.status is Status.FAILED_SMOKE
    (check,) = result.manifest["liveness"]["candidate"]["checks"]
    assert "8 answered without calling anything" in check["detail"]
    assert check["observed"]["without_a_call"] == 8


def test_the_grammar_refusing_every_row_is_measured_not_hidden(tmp_path):
    """The mirror case: the model's own output parses and the grammar breaks it.
    What an application gets by default is compared with the reference, and
    what the grammar does is reported beside it."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"constrained": _rows(rows_, 0, refusals=8), "unconstrained": _rows(rows_, hits=8)},
    )

    assert result.status is Status.PASSED
    assert result.manifest["tool_path"]["grammar_effect"]["value"] == pytest.approx(1.0)


def test_a_reply_with_a_call_the_target_did_not_ask_for_is_a_wrong_answer(tmp_path):
    rows_ = labelled_rows(8)
    doubled = _rows(rows_, hits=8)
    doubled[0]["calls"].append({"name": "open_app", "arguments": {}})
    result = _verify(tmp_path, rows_, {"constrained": doubled, "unconstrained": doubled})

    mode = result.manifest["tool_path"]["modes"]["unconstrained"]
    assert mode["score"]["exact_match"]["value"] == pytest.approx(7 / 8)
    assert mode["several_calls"] == 1
    assert any("more than one call on 1 of 8" in x for x in result.manifest["limitations"])


def test_a_tool_path_that_cannot_run_is_a_harness_failure_naming_the_runtime(tmp_path):
    """Not a verdict about the model. Nothing was measured, and reporting every
    prompt as a wrong answer would be a claim no measurement supports."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {},
        fail="could not create a conversation with declarations: RuntimeError: no tool support",
    )

    assert result.status is Status.FAILED_HARNESS
    assert "no tool support" in json.dumps(result.manifest)


def test_exact_text_asked_on_call_rows_is_refused_before_the_tool_path_runs(tmp_path):
    """Found in review: `--scorer exact-text` scored the candidate's calls by the
    tool-call rule and the reference's text by exact-text, two different rules
    under one conversion cost. Call rows now choose tool-call, so `choose_scorer`
    refuses exact-text before the tool path is reached; the tool-path refusal
    itself is `test_string_targets_are_refused_on_the_tool_path` and the two
    tests after it."""
    rows_ = labelled_rows(8)
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    both = _rows(rows_, 8)
    candidate = ToolPathBackend(
        model=tmp_path / "m.litertlm",
        declarations=DECLS,
        env=CannedEnv(by_mode={"constrained": both, "unconstrained": both}),
    )
    reference = FakeBackend(
        model="org/reference", texts=correct_texts(rows_), prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference="org/reference",
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        scorer="exact-text",
    )

    result = run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))

    # The rows are calls, so the scorer they choose refuses exact-text before
    # anything is built (`choose_scorer`).
    assert result.status is Status.FAILED_HARNESS
    assert "these rows are scored by tool-call" in json.dumps(result.manifest["checks"])


def test_string_targets_are_refused_on_the_tool_path(tmp_path):
    """Rows whose targets are strings choose exact-text, and the tool path returns
    calls: the two sides would not be one comparison, so it is refused before
    anything generates."""
    rows_ = [{"prompt": f"p{i}", "target": f"answer {i}"} for i in range(8)]
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    candidate = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=CannedEnv(by_mode={})
    )
    reference = FakeBackend(
        model="org/reference", texts=["x"], prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference="org/reference",
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    result = run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))

    assert result.status is Status.FAILED_HARNESS
    checks = json.dumps(result.manifest["checks"])
    assert "scored by exact-text" in checks
    assert "every labelled held-out target is a string" in checks
    assert reference.prompts_seen == []


def test_the_runtime_version_is_in_the_manifest(tmp_path):
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)}
    )

    assert (
        result.manifest["measurements"]["candidate"]["engine"]["runtime_version"]
        == GRAMMAR_OFF_BY_DEFAULT_IN
    )


def test_the_declarations_reach_the_runtime_in_both_modes(tmp_path):
    """Found in review: every place the declarations are handed on could be
    emptied and no test failed, because the fake environment ignored them."""
    rows_ = labelled_rows(8)
    env = CannedEnv(by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)})
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)

    backend.generate([r["prompt"] for r in rows_])

    # Grammar off first: it is the run the reference is compared with.
    assert [(spec["constrained"], spec["tools"]) for spec in env.specs] == [
        (False, DECLS),
        (True, DECLS),
    ]


def test_the_path_is_chosen_from_the_model_and_the_declarations(tmp_path):
    """Never from a flag: a flag can disagree with the model, and the run would
    then measure a path the artifact does not serve."""
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=FUNCTIONGEMMA,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )

    chosen = build_backends(request, declarations=DECLS)
    assert isinstance(chosen.candidate, ToolPathBackend)

    # Same request, no declarations: there is nothing to declare.
    assert not isinstance(build_backends(request).candidate, ToolPathBackend)


@pytest.mark.parametrize(
    "reference, mode",
    [
        ("Qwen/Qwen3.5-0.8B-Base", PromptMode.RUNTIME_RENDERED),
        (FUNCTIONGEMMA, PromptMode.PRERENDERED),
    ],
)
def test_a_family_or_a_mode_with_no_tool_path_stays_on_the_text_path(tmp_path, reference, mode):
    """Two different reasons, and neither is a preference: litetune records no
    tool channel for Qwen3.5-0.8B-Base, whose chat template is unread, and a
    pre-rendered prompt routes the runtime past
    the conversation the tool path needs."""
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=reference,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=mode,
    )

    assert not isinstance(build_backends(request, declarations=DECLS).candidate, ToolPathBackend)


def test_the_manifest_says_which_path_ran_and_why(tmp_path):
    """The spec's own words: `verify` records that it measured through the tool
    path and why. An earlier version computed the reason and discarded it, while
    the task record claimed the manifest carried it."""
    rows_ = labelled_rows(8)
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    decls = tmp_path / "tools.json"
    decls.write_text(json.dumps(DECLS), encoding="utf-8")
    candidate = ToolPathBackend(
        model=tmp_path / "m.litertlm",
        declarations=DECLS,
        env=CannedEnv(by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)}),
    )
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=FUNCTIONGEMMA,
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=decls,
    )
    reference = FakeBackend(
        model=FUNCTIONGEMMA, texts=correct_texts(rows_), prompt_mode=PromptMode.RUNTIME_RENDERED
    )

    result = run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))

    selection = result.manifest["harness"]["tool_path_selection"]
    assert selection["tool_path"] is True
    assert "functiongemma" in selection["why"] and "Nothing asked for it" in selection["why"]


def test_supplied_backends_are_not_described_as_selected(tmp_path):
    """A test or a caller that hands `run_verify` its own candidate chose the
    path. Naming the rule's answer instead would describe a run that did not
    happen: here the rule says text path, and a tool path ran."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)}
    )

    selection = result.manifest["harness"]["tool_path_selection"]
    assert selection["tool_path"] is True
    assert "supplied its own backends" in selection["why"]


def test_the_device_is_named_in_the_vocabulary_verify_reads(tmp_path):
    """`verify` reads the candidate's device from `engine` and `backend`. The
    default run asks for the CPU backend, and a real run's manifest has to say
    so rather than naming the path where the device belongs."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)}
    )

    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert (engine["engine"], engine["backend"]) == ("litert-lm", "cpu")
    # A CPU run is never "observed" -- the kernel reading is for the GPU -- and
    # the sentence still reads "measured on", because a CPU request has
    # nowhere else to go. An accelerator is the case that needs a reading.
    assert engine[BACKEND_OBSERVED] is False
    assert any(
        "measured on the cpu backend of litert-lm" in limitation
        for limitation in result.manifest["limitations"]
    )


def test_the_conversion_cost_is_measured_with_the_grammar_off_like_the_reference(tmp_path):
    """The attribution a real run got wrong.

    FunctionGemma x mobile-actions at n=640: reference 0.9234, tool path with
    the grammar off 0.9172, with it on 0.7422. Compared with the grammar-on
    number, the manifest reported a resolved conversion cost of 0.1812 that was
    almost entirely the grammar. The reference generates with no grammar, so
    the conversion cost is measured against the grammar-off run, and what the
    grammar does is its own paired difference.
    """
    rows_ = labelled_rows(40)
    result = _verify(
        tmp_path, rows_, {"constrained": _rows(rows_, 20), "unconstrained": _rows(rows_, 40)}
    )

    cost = result.manifest["attribution"]["conversion_cost"]
    assert cost["value"] == pytest.approx(0.0)
    path = result.manifest["tool_path"]
    assert path["compared_with_reference"] == "unconstrained"
    assert "what an application gets by default" in path["compared_with_reference_because"]
    assert path["grammar_effect"]["value"] == pytest.approx(0.5)
    assert path["grammar_effect"]["resolved"] is True


def test_a_row_refused_in_one_mode_stays_in_both(tmp_path):
    """Every row is scored in both modes, so the grammar's effect stays paired
    over the same rows and the reference is scored over all of them."""
    rows_ = labelled_rows(8)

    result = _verify(
        tmp_path,
        rows_,
        {"constrained": _rows(rows_, hits=6, refusals=2), "unconstrained": _rows(rows_, hits=8)},
    )

    modes = result.manifest["tool_path"]["modes"]
    assert modes["constrained"]["score"]["n"] == modes["unconstrained"]["score"]["n"] == 8
    assert (modes["constrained"]["no_reply"], modes["unconstrained"]["no_reply"]) == (2, 0)
    assert result.manifest["quality"]["reference"]["n"] == 8
    assert result.manifest["tool_path"]["grammar_effect"]["value"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "same, status",
    # Against an untuned base there is no conversion cost to attribute, so a
    # candidate that differs from it ends unmeasured rather than passed.
    [(True, Status.FAILED_SMOKE), (False, Status.UNMEASURED)],
)
def test_divergence_from_the_base_compares_calls_on_the_tool_path(tmp_path, same, status):
    """Found in review: it compared the candidate's text, which is empty when it
    called something, so it passed a candidate that was the untuned base."""
    rows_ = labelled_rows(8)
    both = _rows(rows_, 8)
    base_texts = marked(
        correct_texts(rows_) if same else [call_text("open_app", app="x") for _ in rows_]
    )

    result = _verify(
        tmp_path,
        rows_,
        {"constrained": both, "unconstrained": both},
        reference_texts=base_texts,
        request_extra={"reference_role": ReferenceRole.UNTUNED_BASE},
    )

    assert result.status is status
    checks = result.manifest["liveness"]["candidate"]["checks"]
    (divergence,) = [c for c in checks if c["name"] == "divergence from baseline"]
    assert divergence["observed"]["divergence_share"] == pytest.approx(0.0 if same else 1.0)


def test_declarations_reach_the_reference_and_the_rendering_check_only_on_the_tool_path(
    tmp_path,
):
    """Found in review: with a family that has no tool channel, the reference and
    the rendering check were handed the declarations while the candidate, on
    `litert-lm run`, never was -- a rendering check vouching for a prompt the
    candidate is never sent."""

    def request(reference: str) -> VerifyRequest:
        return VerifyRequest(
            model=tmp_path / "m.litertlm",
            reference=reference,
            data=tmp_path / "heldout.jsonl",
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        )

    tool_path = build_backends(request(FUNCTIONGEMMA), declarations=DECLS)
    assert tool_path.candidate.declarations == DECLS
    assert tool_path.reference.declarations == DECLS
    assert tool_path.rendering.declarations == DECLS

    text_path = build_backends(request("Qwen/Qwen3.5-0.8B-Base"), declarations=DECLS)
    assert text_path.reference.declarations is None
    assert text_path.rendering.declarations is None


def _no_reply(rows_, kind: str, reason: str) -> list[dict]:
    return [_row(i, error=reason, kind=kind) for i in range(len(rows_))]


def _other_on(rows_, count: int, answered: int = 0, parsed: int = 0) -> list[dict]:
    """`answered` right calls, `parsed` parse refusals, `count` unread reasons, misses after."""
    out = _rows(rows_, hits=answered, refusals=parsed)
    for i in range(answered + parsed, answered + parsed + count):
        out[i] = _row(i, error="INTERNAL: tensor arena exhausted", kind="other")
    return out


@pytest.mark.parametrize(
    "constrained",
    [
        # A constraint the runtime could not build refuses every prompt.
        lambda rows_: _no_reply(rows_, "other", "Failed to create constraint with tools."),
        # One row is enough: litetune cannot say whose it was.
        lambda rows_: _other_on(rows_, 1, answered=7),
    ],
)
def test_a_grammar_on_run_with_a_reason_litetune_does_not_read_is_not_measured(
    tmp_path, constrained
):
    """Found in review: a grammar-on run where every reply failed for a reason
    that was not the parser -- a constraint it could not build -- passed with
    "the grammar lowered the score". It is a mode not measured, and the
    grammar-off run, the one compared with the reference, stands."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"constrained": constrained(rows_), "unconstrained": _rows(rows_, hits=8)},
    )

    assert result.status is Status.PASSED
    path = result.manifest["tool_path"]
    assert path["modes"]["constrained"]["available"] is False
    assert "does not read as the model's" in path["modes"]["constrained"]["reason"]
    assert path["grammar_effect"]["available"] is False
    assert "sign" not in path["grammar_effect"]
    assert any("grammar-on run was not measured" in x for x in result.manifest["limitations"])
    assert not any("lowered the score" in x for x in result.manifest["limitations"])


def test_a_grammar_on_run_that_fails_outright_ends_the_run(tmp_path):
    """Found in review: any failure of the grammar-on script was reported as
    that mode not measured, and the run passed -- a declared tool executed, a
    `TypeError` from the binding, a native abort. Anything but the runtime
    replying ends the run in either mode; only a reason it gave for not
    replying is a mode not measured."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"unconstrained": _rows(rows_, hits=8)},
        fail="TypeError: send_message() got an unexpected keyword argument",
        fail_modes=("constrained",),
    )

    assert result.status is Status.FAILED_HARNESS
    reason = result.manifest["tool_path"]["modes"]["constrained"]["reason"]
    assert "unexpected keyword argument" in reason


@pytest.mark.parametrize(
    "unconstrained",
    [
        lambda rows_: _no_reply(rows_, "other", "INTERNAL: tensor arena exhausted"),
        # Found in review: one answered row turned the other seven into the
        # model's wrong answers, and one parse refusal made it a smoke failure.
        lambda rows_: _other_on(rows_, 7, answered=1),
        lambda rows_: _other_on(rows_, 7, parsed=1),
        lambda rows_: _other_on(rows_, 1, answered=7),
    ],
)
def test_a_grammar_off_run_with_a_reason_litetune_does_not_read_is_a_harness_failure(
    tmp_path, unconstrained
):
    """On the run the reference is compared with, nothing is scored: the
    reason could be the machine's as easily as the model's."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"unconstrained": unconstrained(rows_), "constrained": _rows(rows_, hits=8)},
    )

    assert result.status is Status.FAILED_HARNESS
    assert "does not read as the model's" in json.dumps(result.manifest)
    assert "tensor arena exhausted" in json.dumps(result.manifest)


def test_every_prompt_over_the_token_limit_is_the_bundles_failure_not_the_harness(tmp_path):
    """A reason litetune reads: the bundle cannot take the prompt an
    application sends, so the application gets nothing. Scored, on every row as
    on one, and said."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {
            "unconstrained": _no_reply(rows_, "too_long", "reached the bundle's token limit"),
            "constrained": _rows(rows_, hits=8),
        },
    )

    assert result.status is Status.FAILED_SMOKE
    assert "reached the bundle's token limit" in json.dumps(result.manifest["liveness"])


def test_a_reply_with_several_calls_on_every_prompt_is_alive_and_wrong(tmp_path):
    """Found in review: several calls were stored as no call, so liveness said
    nothing came back when every prompt had returned two."""
    rows_ = labelled_rows(8)
    doubled = _rows(rows_, hits=8)
    for row in doubled:
        row["calls"].append({"name": "open_app", "arguments": {}})

    result = _verify(tmp_path, rows_, {"constrained": doubled, "unconstrained": doubled})

    assert result.status is not Status.FAILED_SMOKE
    mode = result.manifest["tool_path"]["modes"]["unconstrained"]
    assert mode["several_calls"] == 8
    assert mode["score"]["exact_match"]["value"] == pytest.approx(0.0)


def test_the_reference_is_held_to_the_one_call_rule_too(tmp_path):
    """Found in review: the reference's parser took the first of two calls
    while the candidate's two were wrong, so the difference between the rules
    was reported as conversion cost."""
    rows_ = labelled_rows(8)
    texts = [f"<start_function_call>{t}<end_function_call>" for t in correct_texts(rows_)]
    texts[0] += "<start_function_call>call:open_app{}<end_function_call>"

    result = _verify(
        tmp_path,
        rows_,
        {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        reference_texts=texts,
    )

    assert result.manifest["quality"]["reference"]["exact_match"]["value"] == pytest.approx(7 / 8)


def test_a_runtime_other_than_the_one_the_default_was_read_from_is_said(tmp_path):
    rows_ = labelled_rows(8)
    both = _rows(rows_, 8)

    same = _verify(tmp_path, rows_, {"constrained": both, "unconstrained": both})
    other = _verify(
        tmp_path, rows_, {"constrained": both, "unconstrained": both}, runtime_version="0.17.1"
    )
    unnamed = _verify(
        tmp_path, rows_, {"constrained": both, "unconstrained": both}, runtime_version=None
    )

    assert not any("this run used" in x for x in same.manifest["limitations"])
    said = next(x for x in other.manifest["limitations"] if "this run used" in x)
    assert f"litert-lm {GRAMMAR_OFF_BY_DEFAULT_IN}'s source; this run used 0.17.1" in said
    # The kinds of a missing reply are read from that version's log sentences too.
    assert "log sentences" in said
    assert "leaves its mode unmeasured rather than scored" in said
    assert any("a version it could not name" in x for x in unnamed.manifest["limitations"])


def test_the_default_was_read_from_the_runtime_this_project_pins():
    """The constant names a version; the pin is what actually runs."""
    from litetune import envs
    from litetune.toolpath import GRAMMAR_OFF_BY_DEFAULT_IN

    assert f"litert-lm=={GRAMMAR_OFF_BY_DEFAULT_IN}" in envs.RUNTIME.requirements


def test_a_prompt_over_the_token_limit_is_counted_as_the_bundles_limit(tmp_path):
    """Scored wrong -- an application gets no reply -- but named as a capacity
    of the converted bundle rather than an answer the model gave."""
    rows_ = labelled_rows(8)
    mixed = _rows(rows_, hits=6)
    for i in (6, 7):
        mixed[i] = _row(
            i, error="the prompt was longer than the bundle's token limit", kind="too_long"
        )

    result = _verify(tmp_path, rows_, {"constrained": mixed, "unconstrained": mixed})

    mode = result.manifest["tool_path"]["modes"]["unconstrained"]
    assert (mode["no_reply"], mode["too_long"], mode["parse_refusals"]) == (2, 2, 0)
    assert any(
        "2 because the prompt, with the declarations the runtime renders into it, reached the "
        "bundle's token limit" in x
        for x in result.manifest["limitations"]
    )


def test_divergence_compares_calls_as_answers_not_as_text(tmp_path):
    """Found in review: calls were turned into text and read back by the text
    parser, so two different calls carrying the same text collapsed. Compared as
    calls, a double `7.0` from the runtime is the base's `7`, and a different
    tool is a different answer whatever its arguments say."""
    rows_ = [
        {"prompt": f"wake me at {h}", "target": {"name": "set_alarm", "args": {"hour": h}}}
        for h in range(8)
    ]
    returned = [
        _row(h, calls=[{"name": "set_alarm", "arguments": {"hour": float(h)}}]) for h in range(8)
    ]
    same_base = marked([f"call:set_alarm{{hour:{h}}}" for h in range(8)])
    other_base = marked(
        [f"call:send_email{{body:<escape>call:set_alarm{{hour:{h}}}<escape>}}" for h in range(8)]
    )

    same = _verify(
        tmp_path,
        rows_,
        {"constrained": returned, "unconstrained": returned},
        reference_texts=same_base,
        request_extra={"reference_role": ReferenceRole.UNTUNED_BASE},
    )
    other = _verify(
        tmp_path,
        rows_,
        {"constrained": returned, "unconstrained": returned},
        reference_texts=other_base,
        request_extra={"reference_role": ReferenceRole.UNTUNED_BASE},
    )

    def share(result):
        checks = result.manifest["liveness"]["candidate"]["checks"]
        (check,) = [c for c in checks if c["name"] == "divergence from baseline"]
        return check["observed"]["divergence_share"]

    assert share(same) == pytest.approx(0.0)
    assert share(other) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fields",
    [
        {"error": "boom"},  # an error needs its kind
        {"kind": "parse"},  # and a kind its error
        {"error": "x", "kind": "bogus"},
        {"error": "x", "kind": "parse", "calls": ({"name": "t", "arguments": {}},)},
    ],
)
def test_a_row_cannot_be_built_in_a_state_no_reply_is_in(fields):
    """Found in review: only `read` refused these; built directly, a row with
    an error and no kind fell in no count, and one with a call and an error
    was scored right and counted as no reply."""
    with pytest.raises(ToolPathError):
        ToolPathRow(0, **fields)


def test_a_second_run_keeps_nothing_from_the_first(tmp_path):
    """Found in review: `rows` and `unavailable` outlived a `generate`, so a
    mode could be both measured and not."""
    rows_ = labelled_rows(2)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, hits=2), "unconstrained": _rows(rows_, hits=2)}
    )
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)
    backend.generate(["a", "b"])
    assert set(backend.rows) == {"constrained", "unconstrained"}

    env.by_mode["constrained"] = _no_reply(rows_, "other", "INTERNAL: x")
    backend.generate(["a", "b"])
    assert set(backend.rows) == {"unconstrained"}
    assert set(backend.unavailable) == {"constrained"}

    env.fail, env.fail_modes = "boom", ("unconstrained",)
    generations = backend.generate(["a", "b"])
    assert backend.rows == {}
    assert set(backend.unavailable) == {"unconstrained"}
    assert all(g.harness_error for g in generations)


def test_each_mode_says_over_how_many_prompts_it_counted(tmp_path):
    """Found in review: liveness counts every row and the scored block the
    labelled ones, under the same keys."""
    rows_ = labelled_rows(8)
    both = _rows(rows_, hits=6, refusals=2)

    result = _verify(tmp_path, rows_, {"constrained": both, "unconstrained": both})

    assert result.manifest["tool_path"]["modes"]["unconstrained"]["of"] == 8
    liveness = result.manifest["liveness"]["candidate"]["checks"]
    assert liveness[0]["observed"]["of"] == 8


@pytest.mark.parametrize(
    "candidate, base",
    [
        # Found in review: a reply with two calls and a base that answered in
        # prose were both "no call", so a candidate that always called twice
        # read as the base.
        ("two calls", "prose"),
        # And a parse refusal read as the base's prose.
        ("no reply", "prose"),
        # A base that wrote its call outside the markers answered in prose, as
        # the runtime reads it.
        ("prose", "a call outside the markers"),
        # And a second call is a difference, not only the first.
        ("two calls", "one call"),
    ],
)
def test_divergence_tells_what_an_application_is_handed_apart(tmp_path, candidate, base):
    rows_ = labelled_rows(8)
    target = rows_[0]["target"]
    call = {"name": target["name"], "arguments": target["args"]}
    row = {
        "two calls": lambda i: _row(i, calls=[call, call]),
        "no reply": lambda i: _row(i, error=PARSE_REFUSED, kind="parse"),
        "prose": lambda i: _row(i, text="done"),
    }[candidate]
    text = {
        "prose": "I have changed it for you.",
        "a call outside the markers": call_text(target["name"], **target["args"]),
        "one call": marked([call_text(target["name"], **target["args"])])[0],
    }[base]
    # One prompt answered alike on both sides, so liveness lets the check run.
    replies = [_row(0, calls=[call])] + [row(i) for i in range(1, 8)]
    texts = marked([call_text(target["name"], **target["args"])]) + [text] * 7

    result = _verify(
        tmp_path,
        rows_,
        {"constrained": replies, "unconstrained": replies},
        reference_texts=texts,
        request_extra={"reference_role": ReferenceRole.UNTUNED_BASE},
    )

    checks = result.manifest["liveness"]["candidate"]["checks"]
    (divergence,) = [c for c in checks if c["name"] == "divergence from baseline"]
    same_shape = (candidate, base) == ("prose", "a call outside the markers")
    assert divergence["observed"]["divergence_share"] == pytest.approx(0.0 if same_shape else 7 / 8)


@pytest.mark.parametrize(
    "text, scored",
    [
        ("{call}", False),  # no markers: text to the runtime
        ("<start_function_call>{call}", False),  # no end marker
        ("{call} <start_function_call><end_function_call>", False),
        ("<start_function_call>{call}{call}<end_function_call>", False),  # two in one block
        ("<start_function_call>{call}<end_function_call>" * 2, False),  # two calls
        ("<start_function_call>{call}<end_function_call>then more", True),
    ],
)
def test_the_reference_is_read_as_the_runtime_reads_a_reply(tmp_path, text, scored):
    """Found in review: the reference counted markers rather than reading
    calls, so a call without markers, two calls in one block or a call beside
    empty markers scored right on the reference side and wrong on the
    candidate's, and the difference was reported as conversion cost."""
    rows_ = labelled_rows(8)
    texts = [text.format(call=call_text(r["target"]["name"], **r["target"]["args"])) for r in rows_]
    both = _rows(rows_, hits=8)

    result = _verify(tmp_path, rows_, {"constrained": both, "unconstrained": both}, texts)

    reference = result.manifest["quality"]["reference"]["exact_match"]["value"]
    assert reference == pytest.approx(1.0 if scored else 0.0)
    counted = result.manifest["tool_path"]["reference"]
    assert counted["of"] == 8
    assert counted["several_calls"] == (8 if text.count("<start") == 2 else 0)
    assert counted["no_reply"] == (8 if "}}call" in text or "{call}{call}" in text else 0)


def test_a_structural_backend_that_keeps_no_rows_is_not_a_model_that_returned_nothing(tmp_path):
    """Found in review: liveness read the rows only from a `ToolPathBackend`,
    so any other backend declaring structured answers failed as a model that
    returned no call on any prompt."""

    rows_ = labelled_rows(8)
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    candidate = FakeBackend(
        texts=correct_texts(rows_),
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        scores_structurally=True,
    )
    reference = FakeBackend(
        model="org/reference", texts=correct_texts(rows_), prompt_mode=PromptMode.RUNTIME_RENDERED
    )

    result = run_verify(
        VerifyRequest(
            model=tmp_path / "m.litertlm",
            reference="org/reference",
            data=split,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        ),
        backends=BackendPair(candidate=candidate, reference=reference),
    )

    assert result.status is Status.FAILED_HARNESS
    assert "keeps no per-mode rows" in json.dumps(result.manifest["liveness"])


@pytest.mark.parametrize("constrained, status", [(True, Status.PASSED), (False, None)])
def test_a_conversation_refused_with_the_grammar_on_is_the_grammars_refusal(
    tmp_path, constrained, status
):
    """Found in review: the grammar is built in two places -- the provider when
    a conversation is created, the per-tools constraint on the first send --
    and a failure in the first ended the run, discarding the grammar-off rows,
    while one in the second left the mode unmeasured. With the grammar off the
    same declarations made a conversation a moment before, so a refusal with it
    on is the grammar's. With it off there is nothing to measure."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"unconstrained": _rows(rows_, hits=8), "constrained": _rows(rows_, hits=8)},
        fail=(
            "could not create a conversation with declarations: RuntimeError: Failed to "
            "create the LLGuidance tool call constraint provider: x"
        ),
        fail_modes=("constrained",) if constrained else ("unconstrained",),
        fail_code=4,
    )

    if status is not None:
        assert result.status is status
        reason = result.manifest["tool_path"]["modes"]["constrained"]["reason"]
        assert "LLGuidance" in reason
        assert any("grammar-on run was not measured" in x for x in result.manifest["limitations"])
    else:
        assert result.status is Status.FAILED_HARNESS
        assert "with the grammar off" in json.dumps(result.manifest["liveness"])


def test_a_grammar_off_run_not_measured_keeps_the_runtime_version_and_names_the_prompts(tmp_path):
    """Found in review: the version was set only after a mode passed, so the
    one exit a differently worded runtime takes carried none, and no limitation
    said so; the reason named no prompt."""
    rows_ = labelled_rows(8)
    result = _verify(
        tmp_path,
        rows_,
        {"unconstrained": _other_on(rows_, 2, answered=6), "constrained": _rows(rows_, hits=8)},
        runtime_version="0.17.0",
    )

    assert result.status is Status.FAILED_HARNESS
    assert result.manifest["measurements"]["candidate"]["engine"]["runtime_version"] == "0.17.0"
    assert any("this run used 0.17.0" in x for x in result.manifest["limitations"])
    assert "(prompt 6, 7)" in json.dumps(result.manifest["tool_path"])


def test_a_scored_mode_counts_over_the_labelled_prompts(tmp_path):
    """Liveness counts every row; the scored block the labelled ones, and says
    so in `of`."""
    rows_ = labelled_rows(6) + [{"prompt": f"unlabelled {i}"} for i in range(2)]
    replies = [
        _row(i, calls=[{"name": r["target"]["name"], "arguments": r["target"]["args"]}])
        for i, r in enumerate(rows_[:6])
    ] + [_row(6, text="x"), _row(7, text="y")]

    result = _verify(
        tmp_path,
        rows_,
        {"constrained": replies, "unconstrained": replies},
        reference_texts=marked(correct_texts(rows_[:6])) + ["x", "y"],
    )

    assert result.manifest["tool_path"]["modes"]["unconstrained"]["of"] == 6
    assert result.manifest["tool_path"]["reference"]["of"] == 6
    (live,) = result.manifest["liveness"]["candidate"]["checks"]
    assert live["observed"]["of"] == 8


def test_a_reply_refused_with_nothing_logged_says_so(tmp_path, monkeypatch):
    """The reply's own mark is not a line of its log."""
    runtime = FakeRuntime(replies=[SEND_FAILED])

    _, out = _run(runtime, tmp_path, monkeypatch)

    (row,) = _rows_written(out)
    assert row["error"] == "nothing in its log"


def test_a_crash_with_nothing_logged_names_no_prompt(tmp_path):
    env = _Crashing(lambda m: "", code=-9)
    probe = ToolPathProbe(model=tmp_path / "m.litertlm", declarations=TOOLS, env=env)

    with pytest.raises(ToolPathError) as caught:
        probe.observe(["a"], constrained=False)

    assert "on prompt" not in str(caught.value)


def test_divergence_reads_the_run_an_application_gets_by_default(tmp_path):
    """The grammar-off rows, not the grammar-on ones, are compared with the
    base: every other divergence test gives both modes the same rows."""
    rows_ = labelled_rows(8)
    right = _rows(rows_, hits=8)
    wrong = [_row(i, calls=[{"name": "open_app", "arguments": {}}]) for i in range(8)]

    result = _verify(
        tmp_path,
        rows_,
        {"unconstrained": right, "constrained": wrong},
        reference_texts=marked(correct_texts(rows_)),
        request_extra={"reference_role": ReferenceRole.UNTUNED_BASE},
    )

    checks = result.manifest["liveness"]["candidate"]["checks"]
    (divergence,) = [c for c in checks if c["name"] == "divergence from baseline"]
    assert divergence["observed"]["divergence_share"] == pytest.approx(0.0)


# -- the GPU backend -----------------------------------------------------------


def test_the_tool_path_script_builds_a_gpu_engine_with_fp32(tmp_path, monkeypatch):
    """It used to be `Backend.CPU()` in the script, with no reason given.

    Measured on Metal 2026-09-25 with it changed: 40 of 40 rows answered and
    every function name agreed with the CPU run. The activation type rides
    along because a bundle without the GPU activation key floods `<pad>` on
    the GPU -- and on this path the flood is parsed as no call and scored as
    wrong answers. A total flood fails the tool path's liveness check, which
    asks only that some row returned a call; a partial one, like the 14 of 20
    measured on a Galaxy S24, gets past it.
    """
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    cache = tmp_path / "cache-toolpath"
    cache.mkdir()
    code, _ = _run(
        runtime,
        tmp_path,
        monkeypatch,
        cache_dir=str(cache),
        **runtime_engine_spec("gpu"),
    )

    assert code == 0
    args = sys.modules["litert_lm"].engine_args
    assert args["backend"] == "gpu"
    assert "activation_data_type" in args and args["activation_data_type"] == 0
    assert args["cache_dir"] == str(cache)


def test_the_tool_path_script_still_builds_a_cpu_engine_by_default(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    code, _ = _run(runtime, tmp_path, monkeypatch)

    assert code == 0
    args = sys.modules["litert_lm"].engine_args
    assert args["backend"] == "cpu"
    assert "activation_data_type" not in args
    # As 0.8.0 asked on the CPU: no cache_dir at all, not even the CLI's "".
    assert "cache_dir" not in args


def test_the_tool_path_backend_describes_what_it_asked_for(tmp_path):
    gpu = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, backend_flag="gpu"
    ).describe()
    assert (gpu["backend"], gpu["activation_data_type"], gpu[BACKEND_OBSERVED]) == (
        "gpu",
        "fp32",
        False,
    )


def test_verify_hands_the_backend_to_whichever_candidate_it_picks(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=FUNCTIONGEMMA,
        data=tmp_path / "heldout.jsonl",
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        backend="gpu",
    )

    tool_path = build_backends(request, declarations=DECLS).candidate
    text_path = build_backends(request).candidate

    assert isinstance(tool_path, ToolPathBackend)
    assert tool_path.backend_flag == "gpu"
    assert not isinstance(text_path, ToolPathBackend)
    assert text_path.describe()["backend"] == "gpu"


def test_the_backend_reaches_the_runtime_in_both_modes(tmp_path, monkeypatch):
    """Found by mutation: the backend could stop at `ToolPathBackend` and no
    test failed.

    The backend describes itself from its own field, and the probe writes the
    spec the script runs from, so dropping the hand-over left a manifest that
    said "gpu" over a run the script built on the CPU -- a silently ignored
    flag, on the path the `<pad>` flood was measured on.
    """
    monkeypatch.setattr(sys, "platform", "darwin")
    rows_ = labelled_rows(8)
    existed: list[bool] = []

    class Recording(CannedEnv):
        def run(self, argv, timeout=None):
            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            # While the script runs: the directory it is handed must already exist.
            existed.append(Path(spec["cache_dir"]).is_dir())
            return super().run(argv, timeout=timeout)

    env = Recording(by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)})
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )

    backend.generate([r["prompt"] for r in rows_])

    assert existed == [True, True]
    assert [(spec["backend"], spec["activation_data_type"]) for spec in env.specs] == [
        ("gpu", "fp32"),
        ("gpu", "fp32"),
    ]
    for spec in env.specs:
        cache = Path(spec["cache_dir"])
        assert cache.name == "cache-toolpath"
        assert cache.parent == Path(spec["out"]).parent
    assert backend.describe()["backend"] == "gpu"


def test_a_cpu_tool_path_run_asks_the_engine_for_no_file_cache(tmp_path, monkeypatch):
    """Not the runtime's default, an XNNPACK cache file beside --model (audit 2)."""
    monkeypatch.setattr(sys, "platform", "darwin")
    rows_ = labelled_rows(8)
    env = CannedEnv(by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)})
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)

    backend.generate([r["prompt"] for r in rows_])

    assert [spec["cache_dir"] for spec in env.specs] == [":nocache", ":nocache"]
    # Inside a verify run, that run's own cache folder (`evaluate.cpu_engine_cache`).
    from litetune.evaluate import cpu_engine_cache

    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "litetune-cache"))
    env.specs.clear()
    with cpu_engine_cache() as folder:
        backend.generate([r["prompt"] for r in rows_])
    assert [spec["cache_dir"] for spec in env.specs] == [str(folder), str(folder)]


def _reading(client="pid 4242, python3.12", gpu_time=None):
    return {
        "platform": "darwin",
        "looked": True,
        "gpu_client": client,
        "gpu_time": gpu_time,
        "gpu_clients": {"0x2": gpu_time} if client is not None else {},
    }


# What the tool-path script returns beside its rows: a reading once the engine
# exists and one after generating, and the bundle's own activation key.
_WORKED = {
    "at_engine": _reading(gpu_time=1_000),
    "after_generation": _reading(gpu_time=5_000_000),
    "bundle_activation": "fp32",
}
_NO_CLIENT = {
    "at_engine": _reading(client=None),
    "after_generation": _reading(client=None),
    "bundle_activation": "fp32",
}


def _gpu_run(tmp_path, device_by_mode, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        device_by_mode=device_by_mode,
    )
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    backend.generate([r["prompt"] for r in rows_])
    return backend


def test_the_tool_path_is_observed_on_the_gpu_when_both_modes_worked_there(tmp_path, monkeypatch):
    backend = _gpu_run(tmp_path, {"constrained": _WORKED, "unconstrained": _WORKED}, monkeypatch)

    described = backend.describe()
    assert described[BACKEND_OBSERVED] is True
    assert described["gpu_unused"] is False
    assert described["bundle_activation"] == "fp32"
    assert described["device_reports"] == [_WORKED, _WORKED]


def test_one_mode_without_gpu_work_is_enough_to_say_the_gpu_was_not_used(tmp_path, monkeypatch):
    """Each mode builds its own engine in its own process, so one mode's
    reading says nothing about the other's -- and the one that did no GPU work
    produced rows too."""
    backend = _gpu_run(tmp_path, {"constrained": _WORKED, "unconstrained": _NO_CLIENT}, monkeypatch)

    assert backend.describe()[BACKEND_OBSERVED] is False
    assert backend.describe()["gpu_unused"] is True


def test_a_tool_path_run_that_wrote_no_report_claims_nothing(tmp_path, monkeypatch):
    backend = _gpu_run(tmp_path, {}, monkeypatch)

    assert backend.describe()[BACKEND_OBSERVED] is False
    assert backend.describe()["gpu_unused"] is False
    assert backend.describe()["device_reports"] == [None, None]
    # Nothing about the bundle was read, so nothing about it is said.
    assert backend.describe()["bundle_activation"] is None
    assert backend.describe()["bundle_activation_error"] == "the run wrote no device report"


def test_one_mode_that_read_the_bundle_speaks_for_it(tmp_path, monkeypatch):
    """A mode with no report says nothing; the other mode's reading stands."""
    backend = _gpu_run(tmp_path, {"unconstrained": _WORKED}, monkeypatch)

    assert backend.describe()["bundle_activation"] == "fp32"
    assert backend.describe()["bundle_activation_error"] is None


def test_a_mode_that_read_no_key_is_not_overruled_by_a_mode_with_no_report(tmp_path, monkeypatch):
    unkeyed = {**_WORKED, "bundle_activation": None}
    backend = _gpu_run(tmp_path, {"unconstrained": unkeyed}, monkeypatch)

    assert backend.describe()["bundle_activation"] is None
    assert backend.describe()["bundle_activation_error"] is None, "declares none: a finding"


def test_the_tool_path_script_returns_both_readings_and_the_bundles_key(tmp_path, monkeypatch):
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    _, out = _run(runtime, tmp_path, monkeypatch, **runtime_engine_spec("gpu"))

    device = json.loads(out.read_text(encoding="utf-8"))["device"]
    assert set(device) >= {"at_engine", "after_generation", "bundle_activation"}
    # Both readings taken, not merely named: found by mutation, a script that
    # skipped the second one wrote `after_generation: null` and passed. Only
    # the second can show work, so without it no tool-path run is observed.
    for reading in ("at_engine", "after_generation"):
        assert set(device[reading]) >= {"platform", "looked", "gpu_client", "gpu_time"}


def test_a_second_tool_path_run_is_judged_on_its_own_readings(tmp_path, monkeypatch):
    """Found by mutation: without the reset the readings accumulated, so a run
    that worked on the GPU in both modes stayed unobserved because an earlier
    run had not."""
    monkeypatch.setattr(sys, "platform", "darwin")
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        device_by_mode={"constrained": _WORKED},
    )
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    backend.generate([r["prompt"] for r in rows_])
    assert backend.backend_observed is False

    env.device_by_mode = {"constrained": _WORKED, "unconstrained": _WORKED}
    backend.generate([r["prompt"] for r in rows_])

    assert backend.backend_observed is True
    assert len(backend.describe()["device_reports"]) == 2


def test_the_tool_path_names_its_pin_beside_the_runtime_that_ran(tmp_path):
    """Found in review: without the pin, verify could not say that a tool-path
    run used another runtime than the one pinned."""
    rows_ = labelled_rows(8)
    both = _rows(rows_, 8)
    other = _verify(
        tmp_path, rows_, {"constrained": both, "unconstrained": both}, runtime_version="0.16.1"
    )

    engine = other.manifest["measurements"]["candidate"]["engine"]
    assert f"litert-lm=={GRAMMAR_OFF_BY_DEFAULT_IN}" in engine["requirements"]
    assert any(
        f"ran on litert-lm 0.16.1, not the pinned {GRAMMAR_OFF_BY_DEFAULT_IN}" in x
        for x in other.manifest["limitations"]
    )


def test_the_tool_path_names_the_cpu_its_modes_ran_on(tmp_path, monkeypatch):
    cpu = {"machine": "x86_64", "model": "Intel(R) Xeon(R) CPU @ 2.20GHz", "flags": ["avx2"]}
    report = {**_WORKED, "cpu": cpu}
    backend = _gpu_run(tmp_path, {"constrained": report, "unconstrained": _WORKED}, monkeypatch)

    assert backend.describe()["cpu"] == cpu


def test_a_mode_that_could_not_read_its_cpu_does_not_hide_the_one_that_could(tmp_path, monkeypatch):
    cpu = {"machine": "x86_64", "model": "AMD EPYC 7B12", "flags": ["avx2"]}
    unread = {"machine": None, "model": None, "flags": None, "error": "PermissionError: no"}
    backend = _gpu_run(
        tmp_path,
        {"constrained": {**_WORKED, "cpu": unread}, "unconstrained": {**_WORKED, "cpu": cpu}},
        monkeypatch,
    )

    assert backend.describe()["cpu"] == cpu


def _fake_builder_with(monkeypatch, sections: list[str]):
    """A litert_lm_builder whose header lists these section type names."""
    names = {i: n for i, n in enumerate(sorted(set(sections) | {"TFLiteModel"}))}
    codes = {n: i for i, n in names.items()}

    class _Section:
        def __init__(self, code):
            self.code = code

        def DataType(self):  # noqa: N802 -- the flatbuffer's spelling
            return self.code

    class _Sections:
        def __init__(self):
            self.items = [_Section(codes[n]) for n in sections] + [_Section(99)]

        def ObjectsLength(self):  # noqa: N802
            return len(self.items)

        def Objects(self, i):  # noqa: N802
            return self.items[i]

    def to_string(code):
        if code not in names:
            raise ValueError(f"Unknown AnySectionDataType value: {code}")
        return names[code]

    core = types.SimpleNamespace(any_section_data_type_to_string=to_string)
    peek = types.SimpleNamespace(
        read_litertlm_header=lambda path, out: types.SimpleNamespace(SectionMetadata=_Sections)
    )
    package = types.ModuleType("litert_lm_builder")
    setattr(package, "litertlm_core", core)  # noqa: B010 -- a stand-in module
    setattr(package, "litertlm_peek", peek)  # noqa: B010
    monkeypatch.setitem(sys.modules, "litert_lm_builder", package)
    monkeypatch.setitem(sys.modules, "litert_lm_builder.litertlm_core", core)
    monkeypatch.setitem(sys.modules, "litert_lm_builder.litertlm_peek", peek)


@pytest.mark.parametrize(
    ("sections", "refused"),
    [
        (["SP_Tokenizer"], False),
        (["SP_Tokenizer", "HF_Tokenizer_Zlib"], False),
        (["HF_Tokenizer_Zlib"], True),
        ([], True),
    ],
)
def test_the_real_header_read_decides_the_grammar_mode_before_0_21(monkeypatch, sections, refused):
    """Found by mutation: every other test replaces `tokenizer_sections`, so a
    wrong section name refused every SentencePiece bundle with all green. An
    unknown section type (99) is skipped, not fatal. From 0.21.0 the tokenizer
    is not read."""
    _fake_builder_with(monkeypatch, sections)
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_header_read")
    script["bundle_model_type"] = lambda path: "gemma3"
    spec = {"constrained": True, "model": "bundle.litertlm"}

    assert (script["grammar_refusal"](spec, "0.20.0") is not None) is refused
    assert script["grammar_refusal"](spec, "0.21.0") is None


def _fake_builder_with_metadata(monkeypatch, tmp_path, sections: list[tuple[str, bytes]]):
    """A litert_lm_builder whose header lists these sections, each over its bytes in
    one file, and whose LlmMetadata reads JSON: `{"llm_model_type": {"<case>": {}}}`."""
    path = tmp_path / "bundle.litertlm"
    blob, spans = b"", []
    for _, data in sections:
        spans.append((len(blob), len(blob) + len(data)))
        blob += data
    path.write_bytes(blob)
    names = {i: n for i, n in enumerate(sorted({n for n, _ in sections}))}
    codes = {n: i for i, n in names.items()}

    class _Section:
        def __init__(self, code, span):
            self.code, self.span = code, span

        def DataType(self):  # noqa: N802 -- the flatbuffer's spelling
            return self.code

        def BeginOffset(self):  # noqa: N802
            return self.span[0]

        def EndOffset(self):  # noqa: N802
            return self.span[1]

    class _Sections:
        def __init__(self):
            self.items = [
                _Section(codes[n], span) for (n, _), span in zip(sections, spans, strict=True)
            ] + [_Section(99, (0, 0))]

        def ObjectsLength(self):  # noqa: N802
            return len(self.items)

        def Objects(self, i):  # noqa: N802
            return self.items[i]

    def to_string(code):
        if code not in names:
            raise ValueError(f"Unknown AnySectionDataType value: {code}")
        return names[code]

    class _Oneof:
        def __init__(self, fields):
            self.fields = fields

        def WhichOneof(self, group):  # noqa: N802
            return next(iter(self.fields), None)

    class LlmMetadata:
        def __init__(self):
            self.fields = {}

        def ParseFromString(self, data):  # noqa: N802
            self.fields = json.loads(data)

        def HasField(self, name):  # noqa: N802
            return name in self.fields

        @property
        def llm_model_type(self):
            return _Oneof(self.fields.get("llm_model_type", {}))

    core = types.SimpleNamespace(any_section_data_type_to_string=to_string)
    peek = types.SimpleNamespace(
        read_litertlm_header=lambda p, out: types.SimpleNamespace(SectionMetadata=_Sections)
    )
    proto = types.SimpleNamespace(llm_metadata_pb2=types.SimpleNamespace(LlmMetadata=LlmMetadata))
    package = types.ModuleType("litert_lm_builder")
    setattr(package, "litertlm_core", core)  # noqa: B010 -- a stand-in module
    setattr(package, "litertlm_peek", peek)  # noqa: B010
    for name, module in (
        ("litert_lm_builder", package),
        ("litert_lm_builder.litertlm_core", core),
        ("litert_lm_builder.litertlm_peek", peek),
        ("litert_lm_builder.runtime", types.SimpleNamespace(proto=proto)),
        ("litert_lm_builder.runtime.proto", proto),
        ("litert_lm_builder.runtime.proto.llm_metadata_pb2", proto.llm_metadata_pb2),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return path


@pytest.mark.parametrize(
    ("metadata", "case"),
    [
        ({"llm_model_type": {"lfm2": {}}}, "lfm2"),
        ({"llm_model_type": {"generic_model": {}}}, "generic_model"),
        ({}, None),
    ],
)
def test_the_real_header_read_finds_the_model_type(monkeypatch, tmp_path, metadata, case):
    """Read past a section before it, at the LlmMetadata section's own offsets."""
    path = _fake_builder_with_metadata(
        monkeypatch,
        tmp_path,
        [("SP_Tokenizer", b"tokenizer bytes"), ("LlmMetadataProto", json.dumps(metadata).encode())],
    )
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_type_read")

    assert script["bundle_model_type"](str(path)) == case
    refused = script["grammar_refusal"]({"constrained": True, "model": str(path)}, "0.21.0")
    assert refused is not None
    assert ("typed lfm2" in refused) is (case == "lfm2")


def test_a_metadata_section_past_the_end_of_the_file_is_not_read(monkeypatch, tmp_path):
    path = _fake_builder_with_metadata(
        monkeypatch, tmp_path, [("LlmMetadataProto", b'{"llm_model_type": {"lfm2": {}}}')]
    )
    path.write_bytes(path.read_bytes()[:5])
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_type_read")

    with pytest.raises(ValueError, match="of a 5-byte file"):
        script["bundle_model_type"](str(path))


def test_a_bundle_with_no_metadata_section_has_no_model_type(monkeypatch, tmp_path):
    path = _fake_builder_with_metadata(monkeypatch, tmp_path, [("SP_Tokenizer", b"t")])
    script = _exec(_TOOL_PATH_SCRIPT, "toolpath_type_read")

    assert script["bundle_model_type"](str(path)) is None


def test_modes_that_ran_different_runtimes_are_not_given_one(tmp_path):
    """Found in review: the backend kept the last mode's runtime and the first
    mode's CPU and published both modes' scores under that pair. Two processes
    need not agree; where they do not, no single runtime is claimed."""
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        runtime_by_mode={"unconstrained": "0.16.1", "constrained": "0.17.1"},
    )
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)
    backend.generate([r["prompt"] for r in rows_])

    described = backend.describe()
    assert backend.runtime_version is None, "verify's runtime limitation reads this"
    assert described["runtime_version"] is None
    assert described["runtime_versions_by_mode"] == ["0.16.1", "0.17.1"]


# -- the CPU engine's threads on a CPU with SME2 ------------------------------


def test_on_a_cpu_with_sme2_both_modes_run_one_thread_and_say_so(tmp_path, sme2_host):
    rows_ = labelled_rows(8)
    by_mode = {"unconstrained": _rows(rows_, 8), "constrained": _rows(rows_, 8)}
    result = _verify(tmp_path, rows_, by_mode)

    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert engine["cpu_threads"]["threads"] == 1
    assert engine["cpu_threads"]["requested"] is None
    said = [t for t in result.manifest["limitations"] if "on one thread" in t]
    assert len(said) == 1
    assert said[0].startswith(
        "the candidate's generation, in each decoding mode of the tool path, ran LiteRT-LM on "
        "the CPU on one thread (no count asked for"
    )
    assert "XNNPACK #11789" in said[0]
    assert said[0].endswith("its effect on generated text was not measured")


def test_both_tool_path_modes_get_the_thread_count(tmp_path, sme2_host):
    env = CannedEnv(by_mode={"unconstrained": [_row(0, calls=[])], "constrained": [_row(0)]})
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)
    backend.generate(["make it red"])
    assert [s.get("thread_count") for s in env.specs] == [1, 1]


def test_off_such_a_cpu_the_tool_path_passes_no_thread_count_and_says_nothing(tmp_path):
    rows_ = labelled_rows(8)
    by_mode = {"unconstrained": _rows(rows_, 8), "constrained": _rows(rows_, 8)}
    env_specs: list[dict] = []
    result = _verify(tmp_path, rows_, by_mode, specs=env_specs)

    assert all("thread_count" not in s for s in env_specs) and len(env_specs) == 2
    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert engine["cpu_threads"] == {"threads": None, "requested": None, "reason": None}
    assert not any("on one thread" in t for t in result.manifest["limitations"])


def test_the_gpu_tool_path_gets_no_thread_count(tmp_path, sme2_host):
    env = CannedEnv(by_mode={"unconstrained": [_row(0, calls=[])], "constrained": [_row(0)]})
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    backend.generate(["make it red"])
    assert all("thread_count" not in s for s in env.specs)
    assert backend.describe()["cpu_threads"] is None


_LLVMPIPE = (
    "I0000 environment.cc:532] Selected adapter: llvmpipe (LLVM 15.0.7, 256 bits), "
    "arch=software, vendor=mesa, backend=Vulkan, adapterType=CPU / Software"
)
_L4 = (
    "I0000 environment.cc:532] Selected adapter: NVIDIA L4, arch=lovelace, vendor=nvidia, "
    "backend=Vulkan, adapterType=Discrete GPU"
)


@pytest.mark.parametrize("mode", ["constrained", "unconstrained"])
def test_a_tool_path_mode_on_a_software_adapter_scores_nothing(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(sys, "platform", "darwin")
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        device_by_mode={"constrained": _WORKED, "unconstrained": _WORKED},
        stderr_by_mode={mode: _LLVMPIPE},
    )
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    out = backend.generate([r["prompt"] for r in rows_])
    assert all("selected a software adapter, llvmpipe" in g.harness_error for g in out)


def test_a_tool_path_on_linux_names_the_adapter_that_established_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    linux = {
        "at_engine": {"platform": "linux", "looked": False},
        "after_generation": {
            "platform": "linux",
            "looked": False,
            "nvidia_smi": {"listed": True, "used_memory_mib": 9, "pids_hidden": False, "gpus": 1},
        },
        "bundle_activation": "fp32",
    }
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        device_by_mode={"constrained": dict(linux), "unconstrained": dict(linux)},
        stderr_by_mode={"constrained": _L4, "unconstrained": _L4},
    )
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    backend.generate([r["prompt"] for r in rows_])
    described = backend.describe()
    assert described[BACKEND_OBSERVED] is True
    assert "NVIDIA L4" in described["gpu_evidence"]


def test_a_cpu_tool_path_is_not_judged_by_an_adapter_line(tmp_path):
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        stderr_by_mode={"constrained": _LLVMPIPE, "unconstrained": _LLVMPIPE},
    )
    backend = ToolPathBackend(model=tmp_path / "m.litertlm", declarations=DECLS, env=env)
    out = backend.generate([r["prompt"] for r in rows_])
    assert not any(g.harness_error for g in out)


@pytest.mark.parametrize(
    ("backend", "order"), [("gpu", ["load", "quiet"]), ("cpu", ["quiet", "load"])]
)
def test_on_the_gpu_the_runtime_is_quieted_only_once_its_engine_exists(
    tmp_path, monkeypatch, backend, order
):
    """Building a GPU engine is when the runtime logs, at INFO, the adapter it
    selected; quieted to ERROR first, that line is never written for the parent
    to read."""
    events: list[str] = []
    real = _fake_litert_lm

    def recording(runtime):
        module = real(runtime)
        base = module.Engine

        class Engine(base):
            def __init__(self, *args, **kwargs):
                events.append("load")
                super().__init__(*args, **kwargs)

        module.Engine = Engine
        module.set_min_log_severity = lambda level: events.append("quiet")
        return module

    monkeypatch.setitem(globals(), "_fake_litert_lm", recording)
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    code, _ = _run(runtime, tmp_path, monkeypatch, backend=backend)

    assert code == 0
    assert events == order


def _probe(env, backend_flag="gpu"):
    return toolpath.ToolPathProbe(
        model=Path("m.litertlm"),
        declarations=DECLS,
        max_tokens=64,
        env=env,
        auto_provision=False,
        timeout_s=5,
        backend_flag=backend_flag,
    )


class _ExitEnv:
    """The tool-path script exits `returncode` with `stderr`, or times out with it."""

    name = "runtime"
    requirements: tuple[str, ...] = ()

    def __init__(self, returncode=1, stderr="", timeout=False):
        self.returncode, self.stderr, self.timeout = returncode, stderr, timeout

    def provision(self, events=None):
        return None

    def run(self, argv, timeout=None):
        if self.timeout:
            raise subprocess.TimeoutExpired(argv, timeout, stderr=self.stderr.encode())
        return types.SimpleNamespace(returncode=self.returncode, stderr=self.stderr)


@pytest.mark.parametrize(
    "env",
    [
        _ExitEnv(returncode=1, stderr=_LLVMPIPE),
        _ExitEnv(returncode=toolpath._script()["CREATE_REFUSED"], stderr=_LLVMPIPE),
        _ExitEnv(stderr=_LLVMPIPE, timeout=True),
    ],
)
def test_a_tool_path_run_that_failed_on_a_software_adapter_says_so_first(env):
    with pytest.raises(toolpath.ToolPathError) as raised:
        _probe(env).observe(["make it red"], constrained=False)
    said = str(raised.value)
    assert said.startswith("the GPU backend was asked for and LiteRT-LM selected a software")
    assert "the run then failed: the tool-path script" in said
    # Not the grammar's refusal, which would leave the other mode standing.
    assert not isinstance(raised.value, toolpath.ConversationRefused)


def test_a_failed_cpu_tool_path_run_is_not_blamed_on_an_adapter_line():
    with pytest.raises(toolpath.ToolPathError) as raised:
        _probe(_ExitEnv(returncode=1, stderr=_LLVMPIPE), "cpu").observe(["x"], constrained=False)
    assert "software adapter" not in str(raised.value)


def test_a_tool_path_on_linux_that_named_no_adapter_scores_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    rows_ = labelled_rows(8)
    env = CannedEnv(by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)})
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    out = backend.generate([r["prompt"] for r in rows_])
    assert all("named no adapter on stderr" in g.harness_error for g in out)


def test_the_tool_path_script_stops_once_its_engine_is_on_a_software_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    runtime = FakeRuntime(replies=[_reply("set_colour", {"colour": "red"})])
    real = _fake_litert_lm

    def loud(runtime):
        module = real(runtime)
        base = module.Engine

        class Engine(base):
            def __init__(self, *args, **kwargs):
                os.write(2, (_LLVMPIPE + "\n").encode())
                super().__init__(*args, **kwargs)

        module.Engine = Engine
        return module

    monkeypatch.setitem(globals(), "_fake_litert_lm", loud)
    code, _ = _run(runtime, tmp_path, monkeypatch, backend="gpu")
    assert code == toolpath._script()["SOFTWARE_ADAPTER"]
    assert runtime.sent == []


def test_the_tool_path_evidence_names_each_modes_reading_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    listed = {"listed": True, "used_memory_mib": 9, "pids_hidden": False, "gpus": 1}
    linux = {
        "at_engine": {"platform": "linux", "looked": False},
        "after_generation": {"platform": "linux", "looked": False, "nvidia_smi": listed},
    }
    other = {
        **linux,
        "after_generation": {
            **linux["after_generation"],
            "nvidia_smi": {**listed, "used_memory_mib": 11},
        },
    }
    rows_ = labelled_rows(8)
    env = CannedEnv(
        by_mode={"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 8)},
        device_by_mode={"constrained": other, "unconstrained": dict(linux)},
        stderr_by_mode={"constrained": _L4, "unconstrained": _L4},
    )
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, backend_flag="gpu"
    )
    backend.generate([r["prompt"] for r in rows_])
    said = backend.describe()["gpu_evidence"]
    assert "holding 9 MiB" in said and "holding 11 MiB" in said


# -- verify --dump-rows on the tool path (litetune#135) ----------------------------------


def test_dumped_rows_hold_the_call_the_runtime_returned_in_each_mode(tmp_path):
    rows_ = labelled_rows(8)
    reference_texts = marked(correct_texts(rows_))
    reference_texts[7] = "I would rather not"
    dump = tmp_path / "rows.jsonl"

    result = _verify(
        tmp_path,
        rows_,
        # Grammar off: five right, one refused, two with the wrong argument.
        {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 5, refusals=1)},
        reference_texts=reference_texts,
        request_extra={"dump_rows": dump},
    )

    lines = [json.loads(line) for line in dump.read_text(encoding="ascii").splitlines()]
    assert [line["index"] for line in lines] == list(range(8))
    assert [line["index"] for line in lines if line["candidate_wrong"]] == [5, 6, 7]
    right, refused, wrong = lines[0], lines[5], lines[6]
    assert right["target"] == {"name": "change_background_color", "args": {"color": "c0"}}
    assert right["candidate"]["calls"] == [right["target"]]
    assert right["candidate"]["call"] == right["target"]
    assert right["candidate"]["no_reply"] is None
    assert right["same_answer"] is True and right["same_verdict"] is True
    assert refused["candidate"]["calls"] is None
    assert refused["candidate"]["no_reply"] == "parse"
    assert refused["candidate"]["correct"] is False
    assert wrong["candidate"]["call"] == {
        "name": "change_background_color",
        "args": {"color": "no"},
    }
    assert wrong["candidate"]["name_correct"] is True
    assert wrong["candidate"]["correct"] is False
    # The grammar-on run answered every row right, and says so beside it.
    assert all(line["candidate_grammar_on"]["correct"] for line in lines)
    # The reference is read as the runtime reads a reply.
    assert right["reference"]["text"] == reference_texts[0]
    assert right["reference"]["calls"] == [right["target"]]
    # Prose: a reply with no call in it, which is not one call.
    assert lines[7]["reference"]["calls"] == []
    assert lines[7]["reference"]["call"] is None
    assert lines[7]["reference"]["correct"] is False
    assert lines[7]["same_answer"] is False and lines[7]["same_verdict"] is True
    block = result.manifest["rows_file"]
    assert (block["rows"], block["candidate_wrong"], block["reference_wrong"]) == (8, 3, 1)
    assert "set the background" not in json.dumps(result.manifest)


def test_dumped_rows_leave_out_a_grammar_on_run_that_was_not_measured(tmp_path):
    rows_ = labelled_rows(8)
    dump = tmp_path / "rows.jsonl"

    result = _verify(
        tmp_path,
        rows_,
        {
            "constrained": _no_reply(rows_, "other", "Failed to create constraint with tools."),
            "unconstrained": _rows(rows_, 8),
        },
        request_extra={"dump_rows": dump},
    )

    assert result.manifest["tool_path"]["modes"]["constrained"]["available"] is False
    lines = [json.loads(line) for line in dump.read_text(encoding="ascii").splitlines()]
    assert len(lines) == 8
    assert not [line for line in lines if "candidate_grammar_on" in line]


def _reply_with(index: int, color: str) -> dict:
    return _row(index, calls=[{"name": "change_background_color", "arguments": {"color": color}}])


def test_dumped_rows_pair_each_reply_with_its_own_row_after_an_unlabelled_one(tmp_path):
    """The runtime's replies are kept by position in the split, the scores by
    position among the labelled rows: an unlabelled first row shifts one
    against the other, and every reply here is distinct so a shift shows."""
    rows_ = [{"prompt": "say hello"}, *labelled_rows(8)]
    off = [_reply_with(0, "unlabelled")] + [
        _reply_with(p, "off-wrong" if p == 4 else f"c{p - 1}") for p in range(1, 9)
    ]
    on = [_reply_with(0, "unlabelled")] + [
        _reply_with(p, "on-wrong" if p == 6 else f"c{p - 1}") for p in range(1, 9)
    ]
    reference = marked([call_text("change_background_color", color="hello")]) + marked(
        correct_texts(rows_[1:])
    )
    dump = tmp_path / "rows.jsonl"

    _verify(
        tmp_path,
        rows_,
        {"constrained": on, "unconstrained": off},
        reference_texts=reference,
        request_extra={"dump_rows": dump},
    )

    lines = {
        line["index"]: line
        for line in map(json.loads, dump.read_text(encoding="ascii").splitlines())
    }
    assert sorted(lines) == list(range(1, 9))
    for p, line in lines.items():
        assert line["target"]["args"] == {"color": f"c{p - 1}"}
        assert line["prompt"] == rows_[p]["prompt"]
        off_color = "off-wrong" if p == 4 else f"c{p - 1}"
        on_color = "on-wrong" if p == 6 else f"c{p - 1}"
        assert line["candidate"]["call"]["args"] == {"color": off_color}
        assert line["candidate"]["correct"] is (p != 4)
        assert line["candidate_grammar_on"]["call"]["args"] == {"color": on_color}
        assert line["candidate_grammar_on"]["correct"] is (p != 6)
        assert line["reference"]["call"] == line["target"]


def test_two_sides_with_no_single_call_are_not_the_same_answer(tmp_path):
    rows_ = labelled_rows(8)
    reference_texts = marked(correct_texts(rows_))
    reference_texts[5] = "I would rather not"
    dump = tmp_path / "rows.jsonl"

    _verify(
        tmp_path,
        rows_,
        {"constrained": _rows(rows_, 8), "unconstrained": _rows(rows_, 5, refusals=1)},
        reference_texts=reference_texts,
        request_extra={"dump_rows": dump},
    )

    line = [json.loads(x) for x in dump.read_text(encoding="ascii").splitlines()][5]
    assert line["candidate"]["call"] is None and line["reference"]["call"] is None
    assert line["same_answer"] is False
    assert line["same_verdict"] is True


def test_a_tool_path_runs_budget_grows_with_its_prompts():
    """A fixed hour ended a measured run that had nothing wrong but its size: Gemma 4
    E2B's float32 bundle, 640 prompts on the CPU, past 3600 s."""
    env = _ExitEnv(timeout=True)
    budgets = []
    run = env.run

    def recording(argv, timeout=None):
        budgets.append(timeout)
        return run(argv, timeout)

    env.run = recording
    with pytest.raises(toolpath.ToolPathError, match="no result after"):
        _probe(env, "cpu").observe(["x"] * 640, constrained=False)

    assert budgets == [5 + toolpath.TOOL_PATH_PROMPT_TIMEOUT_S * 640]
    # Not on a GPU, where an engine with no usable GPU answers nothing.
    budgets.clear()
    with pytest.raises(toolpath.ToolPathError):
        _probe(env, "gpu").observe(["x"] * 640, constrained=False)
    assert budgets == [5]


def test_a_gemma4_reference_is_read_at_gemma4s_markers_through_verify(tmp_path):
    """The reference's text is read at its own family's markers: read at
    FunctionGemma's, every right Gemma 4 call would be a miss, and the gap would
    be reported as conversion cost."""
    from litetune.prepare import render_call

    rows_ = labelled_rows(8)
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    both = _rows(rows_, hits=8)
    candidate = ToolPathBackend(
        model=tmp_path / "m.litertlm",
        declarations=DECLS,
        env=CannedEnv(by_mode={"constrained": both, "unconstrained": both}),
    )
    texts = [
        render_call(ToolCall(r["target"]["name"], r["target"]["args"]), "gemma4")
        + "<|tool_response>"
        for r in rows_
    ]
    gemma4 = "google/gemma-4-E2B-it"
    result = run_verify(
        VerifyRequest(
            model=tmp_path / "m.litertlm",
            reference=gemma4,
            data=split,
            prompt_mode=PromptMode.RUNTIME_RENDERED,
        ),
        backends=BackendPair(
            candidate=candidate,
            reference=FakeBackend(
                model=gemma4, texts=texts, prompt_mode=PromptMode.RUNTIME_RENDERED
            ),
        ),
    )

    assert result.manifest["quality"]["reference"]["exact_match"]["value"] == pytest.approx(1.0)
    assert result.manifest["tool_path"]["reference"]["no_reply"] == 0


@pytest.mark.parametrize("model_type", ["lfm2", None])
def test_the_bundle_type_the_family_needs_reaches_every_run(model_type, tmp_path):
    """The script refuses a bundle typed otherwise only if it is told the type."""
    rows_ = labelled_rows(4)
    env = CannedEnv(by_mode={"constrained": _rows(rows_, 4), "unconstrained": _rows(rows_, 4)})
    backend = ToolPathBackend(
        model=tmp_path / "m.litertlm", declarations=DECLS, env=env, model_type=model_type
    )

    backend.generate([r["prompt"] for r in rows_])

    assert [spec["model_type"] for spec in env.specs] == [model_type, model_type]


def test_string_targets_on_the_tool_path_are_refused_before_the_lora_probe(tmp_path, monkeypatch):
    """The rule chooses the tool path from the reference and the declarations
    alone, so a scorer that reads text is refused before the LoRA probe and the
    backends, each of which can take minutes: neither may be reached."""
    from litetune import verify as verify_module

    rows_ = [{"prompt": f"p{i}", "target": f"answer {i}"} for i in range(8)]
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    decls = tmp_path / "tools.json"
    decls.write_text(json.dumps(DECLS), encoding="utf-8")
    lora = tmp_path / "adapter.litertlm"
    lora.write_bytes(b"lora")

    def never(*args, **kwargs):
        pytest.fail("reached after the scorer was known not to fit the tool path")

    monkeypatch.setattr(verify_module, "_check_lora_generation", never)
    monkeypatch.setattr(verify_module, "build_backends", never)
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=FUNCTIONGEMMA,
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=decls,
        lora_file=lora,
    )

    result = run_verify(request)

    assert result.status is Status.FAILED_HARNESS
    checks = json.dumps(result.manifest["checks"])
    assert "the tool path, which returns calls" in checks
    assert "every labelled held-out target is a string" in checks


def test_an_explicit_text_scorer_on_unlabelled_rows_is_refused_naming_only_the_flag(
    tmp_path, monkeypatch
):
    """With --scorer on rows that carry no target, the rows say nothing, so the
    refusal names the flag and does not describe targets that are not there."""
    from litetune import verify as verify_module

    split = tmp_path / "heldout.jsonl"
    split.write_text(
        "\n".join(json.dumps({"prompt": f"p{i}"}) for i in range(8)) + "\n", encoding="utf-8"
    )
    decls = tmp_path / "tools.json"
    decls.write_text(json.dumps(DECLS), encoding="utf-8")

    def never(*args, **kwargs):
        pytest.fail("reached after the scorer was known not to fit the tool path")

    monkeypatch.setattr(verify_module, "build_backends", never)
    request = VerifyRequest(
        model=tmp_path / "m.litertlm",
        reference=FUNCTIONGEMMA,
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        declarations=decls,
        scorer="exact-text",
    )

    result = run_verify(request)

    assert result.status is Status.FAILED_HARNESS
    checks = json.dumps(result.manifest["checks"])
    assert "--scorer exact-text compares text, and the tool path returns calls" in checks
    assert "held-out rows are scored" not in checks
