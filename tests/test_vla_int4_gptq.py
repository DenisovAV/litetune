"""int4 by GPTQ for a VLA policy (`vla_litert`, "int4 by GPTQ"): where the calibration split comes
from, what the export script is told, how its account of the weights becomes a check and a line in
the folder's report, and the script's comparison of the written file with GPTQ's weights, run
against a stand-in for ai-edge-litert's flatbuffer schema.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import test_vla_litert as base
from test_vla_litert import (
    SPLIT,
    FakeRun,
    _checks,
    _detail,
    _policy_dir,
    _published,
    _request,
    _script,
    _tune_output,
)

from litetune import recipes, vla_litert
from litetune.checks import Outcome
from litetune.vla_dataset import CONVERT_RECORD_NAME
from litetune.vla_litert import (
    CALIBRATION_FRAMES,
    FROM_FLAG,
    FROM_TUNE,
    INT4_CHECK,
    LLM_INT4,
    VlaLitertConvertError,
    calibration_for,
    int4_verdict,
    run_vla_litert_export,
)

# The base module's fixtures, by name: its stand-in for the export script and its home folder.
run = base.run
provisions = base.provisions
_home_elsewhere = base._home_elsewhere


def _split(tmp_path: Path, name: str = "split.json") -> Path:
    path = tmp_path / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(SPLIT), encoding="utf-8")
    return path


def _record_split(model: Path, split: Path, sha256: str | None = None) -> None:
    record = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    digest = sha256 or hashlib.sha256(split.read_bytes()).hexdigest()
    record["split"] = {"path": str(split), "sha256": digest}
    (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")


BUNDLE_OK = {
    "shipped": 3,
    "equal": 3,
    "unmatched": [],
    "duplicates": [],
    "absent": [],
    "not_int4_block32": [],
    "by_other_rules": {"9": 66},
}


def _gptq_answer(**over: Any) -> dict[str, Any]:
    return {
        "method": "gptq",
        "episodes": 4,
        "frames": 40,
        "rows": {"min": 400, "max": 8000},
        "seconds": 12.0,
        "layers_gptq": 3,
        "layers_rounded": [],
        "repaired_blocks": 1,
        "weighted_error": {"gptq": 1.0, "round_to_nearest": 4.0},
        "bundle_check": dict(BUNDLE_OK),
        **over,
    }


def _with_int4(run: FakeRun, int4: dict[str, Any] | None) -> None:
    """The stand-in's int4 answer, with the script's account of the weights added."""

    def on_run(spec: dict[str, Any]) -> None:
        staged = Path(spec["float"]).parent.parent
        run.calls[-1]["core_beside_script"] = (staged / "gptq_core.py").is_file()
        answer = run._answer(spec)
        if int4 is not None:
            answer["recipes"]["int4"]["int4_weights"] = int4
        run.answer = answer

    run.on_run = on_run


# ---------------------------------------------------------------------------
# Where the calibration split comes from
# ---------------------------------------------------------------------------


def test_the_flag_names_the_split_and_is_recorded_by_name_and_digest(tmp_path):
    model = _tune_output(tmp_path)
    split = _split(tmp_path, "given.json")
    got = calibration_for(_request(model, tmp_path, recipes=("int4",), calibration_data=split))
    assert got.origin == FROM_FLAG and got.split is not None
    assert got.split.train_episodes == (0, 1, 3, 5)
    record = got.as_dict()
    assert record["split"]["name"] == "given.json"
    assert record["split"]["sha256"] == hashlib.sha256(split.read_bytes()).hexdigest()
    # No path: the folder's report names none.
    assert str(tmp_path) not in json.dumps(record)


def test_the_flag_wins_over_the_split_tune_recorded(tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path, "recorded.json"))
    given = _split(tmp_path, "given.json")
    got = calibration_for(_request(model, tmp_path, recipes=("int4",), calibration_data=given))
    assert got.origin == FROM_FLAG and got.as_dict()["split"]["name"] == "given.json"


def test_without_the_flag_the_split_tune_recorded_is_used(tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    got = calibration_for(_request(model, tmp_path, recipes=("int4",)))
    assert got.origin == FROM_TUNE and got.split is not None


@pytest.mark.parametrize(
    ("setup", "said"),
    [
        ("bare", "not a tune output"),
        ("no_split", "records no split"),
        ("gone", "is not on this machine"),
        ("changed", "not to the"),
    ],
)
def test_no_split_is_no_calibration_with_the_reason(tmp_path, setup, said):
    if setup == "bare":
        model = _policy_dir(tmp_path / "bare")
    else:
        model = _tune_output(tmp_path)
        if setup == "gone":
            _record_split(model, tmp_path / "data" / "nowhere.json", "0" * 64)
        elif setup == "changed":
            _record_split(model, _split(tmp_path), "0" * 64)
    got = calibration_for(_request(model, tmp_path, recipes=("int4",)))
    assert got.split is None and got.origin is None
    assert said in got.detail


def test_a_given_file_that_is_not_a_split_raises(tmp_path):
    model = _tune_output(tmp_path)
    bad = tmp_path / "rows.jsonl"
    bad.write_text('{"prompt": "x"}\n', encoding="utf-8")
    with pytest.raises(vla_litert.VlaError):
        calibration_for(_request(model, tmp_path, recipes=("int4",), calibration_data=bad))


# ---------------------------------------------------------------------------
# The request and the spec
# ---------------------------------------------------------------------------


def test_the_flag_without_int4_is_refused_before_anything(run, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_litert_export(
        _request(model, tmp_path, recipes=("fp32",), calibration_data=_split(tmp_path))
    )
    assert run.calls == []
    assert "--calibration-data is read by the int4 recipe" in _detail(
        result, vla_litert.REQUEST_CHECK
    )


def test_a_flag_naming_no_split_is_refused_before_anything(run, tmp_path):
    model = _tune_output(tmp_path)
    bad = tmp_path / "rows.jsonl"
    bad.write_text("{}\n", encoding="utf-8")
    result = run_vla_litert_export(
        _request(model, tmp_path, recipes=("int4",), calibration_data=bad)
    )
    assert run.calls == []
    assert "is not a VLA split" in _detail(result, vla_litert.REQUEST_CHECK)


def test_with_a_split_the_int4_entry_names_the_readback_rules_and_the_frames(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer())
    files: dict[str, Any] = {}
    answer_with_int4 = run.on_run
    assert answer_with_int4 is not None

    def read_rules(spec: dict[str, Any]) -> None:
        files.update(
            {
                e["name"]: json.loads(Path(e["gptq"]["readback"]).read_text(encoding="utf-8"))
                for e in spec["recipes"]
                if e.get("gptq")
            }
        )
        answer_with_int4(spec)

    run.on_run = read_rules
    run_vla_litert_export(_request(model, tmp_path, recipes=("fp32", "int4")))
    spec = run.spec
    entries = {e["name"]: e for e in spec["recipes"]}
    gptq = entries["int4"]["gptq"]
    # The LLM's readback rules without its output-projection rule (`recipes.without_head_rule`):
    # the policy's int4 is quantized as before the LLM's head went to int8.
    given = files["int4"]
    reported = vla_litert.definition_of("int4", readback=True) or []
    assert given == reported[: len(given)]
    assert recipes.HEAD_RULE_REGEX not in {r.get("regex") for r in reported}
    assert [r["operation"] for r in given] == ["FULLY_CONNECTED", "EMBEDDING_LOOKUP"]
    assert all(r["regex"] == ".*" for r in given)
    assert recipes.HEAD_RULE_REGEX in {
        r["regex"] for r in recipes.readback_definition(LLM_INT4) or []
    }
    # Weights the converter built off the grid are rounded by the LLM int4's own rule.
    llm_fc = next(
        r for r in recipes.definition_of(LLM_INT4) or [] if r["operation"] == "FULLY_CONNECTED"
    )
    assert gptq["off_grid_rule"] == {**llm_fc, "regex": vla_litert.OFF_GRID_REGEX}
    assert entries["fp32"]["gptq"] is None
    cal = spec["calibration"]
    assert cal["episodes"] == [0, 1, 3, 5] and cal["frames"] == CALIBRATION_FRAMES
    assert cal["dataset"]["repo_id"] == "lerobot/libero" and cal["block"] == 32
    assert Path(spec["gptq_float"]).parent.name == vla_litert.GPTQ_FLOAT_DIR
    # The GPTQ arithmetic is beside the script, which imports it from there.
    assert run.calls[-1]["core_beside_script"] is True


def test_without_a_split_int4_is_not_converted_and_the_other_recipes_are(run, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("fp16", "int4", "int8")))
    assert [e["name"] for e in run.spec["recipes"]] == ["fp16", "int8"]
    assert run.spec["calibration"] is None
    assert _published(tmp_path) == ["fp16", "int8"]
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[vla_litert.CALIBRATION_CHECK] == "could_not_check"
    said = _detail(result, vla_litert.CALIBRATION_CHECK)
    assert said.startswith("int4 was not written") and "records no split" in said
    assert "--calibration-data" in said and "litetune prepare" in said
    assert [e.recipe for e in result.exports] == ["fp16", "int8", "int4"]


# ---------------------------------------------------------------------------
# The script's account, as a check and in the folder's report
# ---------------------------------------------------------------------------


def test_gptqs_weights_held_by_the_file_are_published_with_the_readback_rules(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer())
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    check = INT4_CHECK.format(recipe="int4")
    assert _checks(result)[check] == "passed"
    assert "by GPTQ on 40 frames of 4 training episodes" in _detail(result, check)
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    int4 = report["int4_weights"]
    assert int4["method"] == "gptq" and int4["calibration"]["origin"] == FROM_TUNE
    assert int4["calibration"]["split"]["name"] == "split.json"
    first = report["recipe_rules"][0]
    assert first["algorithm_key"] == "dequantized_weight_recovery"
    assert not any("rounded to nearest" in t for t in report["limitations"])


def test_a_file_that_does_not_hold_gptqs_weights_fails_and_is_not_published(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    bad = {
        **BUNDLE_OK,
        "equal": 2,
        "unmatched": [{"tensor": "fc7", "closest": "m.fc7", "max_abs_diff": 0.01}],
    }
    _with_int4(run, _gptq_answer(bundle_check=bad))
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    check = INT4_CHECK.format(recipe="int4")
    assert _checks(result)[check] == "failed"
    assert "does not hold GPTQ's weights" in _detail(result, check)
    assert _published(tmp_path) == []


def test_without_a_split_int4_alone_converts_nothing_and_says_what_to_do(run, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.UNCHECKED and run.calls == []
    assert result.not_attempted == ("int4",) and _published(tmp_path) == []
    said = _detail(result, vla_litert.CALIBRATION_CHECK)
    assert "records no split" in said and "To have int4, run litetune prepare" in said


@pytest.mark.parametrize(
    "reason",
    [
        "12 usable frames, fewer than 32",
        "no calibration frame reached any of the linear layers",
        "the quantizer did not take GPTQ's weights (quantize): boom",
    ],
)
def test_int4_the_script_rounded_to_nearest_is_gptq_unfinished_and_not_published(
    run, tmp_path, reason
):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, {"method": "round_to_nearest", "reason": reason})
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4", "int8")))
    name = INT4_CHECK.format(recipe="int4")
    assert result.outcome is Outcome.UNCHECKED and _checks(result)[name] == "could_not_check"
    assert _detail(result, name).startswith(f"GPTQ did not finish: {reason}")
    assert _published(tmp_path) == ["int8"]


def test_a_reason_naming_a_local_path_is_left_out_of_the_report(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer(reason=f"tuned at {model / 'policy'}"))
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    text = (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8")
    report = json.loads(text)
    # Only the path goes: the reason still says what it says.
    assert report["int4_weights"]["reason"] == "tuned at <local path>"
    assert str(tmp_path) not in text


_WINDOWS_HOME = "C:\\Users\\runneradmin"
_WINDOWS_RUN = _WINDOWS_HOME + "\\AppData\\Local\\Temp\\pytest-0\\p0"
_WINDOWS_POLICY = _WINDOWS_RUN + "\\policy"


def _windows_needles(*paths: str) -> list[bytes]:
    # As `local_paths` writes a Windows path: as given, and as JSON escapes it.
    return [t.encode() for p in paths for t in (p, json.dumps(p)[1:-1])]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        # A folder litetune was given, joined with `/` to a name below it.
        (f"gone: {_WINDOWS_RUN}/policy/x.json", "gone: <local path>/x.json"),
        (f"gone: {_WINDOWS_POLICY}\\x.json", "gone: <local path>\\x.json"),
        # The same path as JSON writes it, backslashes doubled.
        (f"gone: {json.dumps(_WINDOWS_POLICY)[1:-1]}/x.json", "gone: <local path>/x.json"),
        # The home folder alone still goes.
        (f"at {_WINDOWS_HOME}\\other", "at <local path>\\other"),
    ],
)
def test_a_windows_path_goes_whole_whatever_its_separators(reason, expected):
    needles = _windows_needles(_WINDOWS_HOME, _WINDOWS_POLICY)
    got = vla_litert._no_local({"reason": reason}, needles)["reason"]
    assert got == expected
    assert "runneradmin" not in got and "AppData" not in got


def test_a_posix_path_goes_as_before():
    needles = [b"/home/u", b"/home/u/work/policy"]
    got = vla_litert._no_local(["tuned at /home/u/work/policy/a.json", "/home/u/b"], needles)
    assert got == ["tuned at <local path>/a.json", "<local path>/b"]


def test_gptq_without_a_comparison_is_could_not_check():
    check = int4_verdict("int4", {"method": "gptq"})
    assert check.outcome is Outcome.UNCHECKED


def test_rounded_int4_is_never_a_pass():
    check = int4_verdict("int4", {"method": "round_to_nearest", "reason": "no split"})
    assert check.outcome is Outcome.UNCHECKED and check.caveat is None
    assert check.detail.startswith("GPTQ did not finish: no split")


def test_a_layer_no_frame_reached_makes_int4_could_not_check():
    record = _gptq_answer(layers_rounded=["model.a", "model.b"])
    check = int4_verdict("int4", record)
    assert check.outcome is Outcome.UNCHECKED
    assert "no calibration frame reached 2 linear layer(s) (model.a, model.b)" in check.detail


@pytest.mark.parametrize(
    ("off_grid", "outcome", "said"),
    [
        # π0.5's and GR00T's accounts are one a graph: a weight GPTQ never computed in any of
        # them is no pass.
        (
            {"vision": {"weights": 1, "not_multiple": 1}, "llm": {"weights": 0, "not_multiple": 0}},
            "could_not_check",
            "1 fully connected weight(s) of the graphs are no GPTQ weight",
        ),
        # Constant multiples of GPTQ weights the int4 rule rounds: not GPTQ's integers either.
        (
            {"vision": {"weights": 2, "not_multiple": 0}},
            "could_not_check",
            "2 fully connected weight(s) off GPTQ's grid that the int4 rule rounds",
        ),
        # The graph GPTQ never computed a weight of is not the first one.
        (
            {"llm": {"weights": 0, "not_multiple": 0}, "vision": {"weights": 1, "not_multiple": 1}},
            "could_not_check",
            "1 fully connected weight(s) of the graphs are no GPTQ weight",
        ),
        ({"vision": {"weights": 2}}, "could_not_check", "does not say which weights"),
        ({"weights": 1, "not_multiple": 1}, "could_not_check", "no GPTQ weight"),
        ({"vision": {"weights": 0, "not_multiple": 0}}, "passed", "int4 weights by GPTQ"),
    ],
)
def test_the_off_grid_weights_of_every_graph_count(off_grid, outcome, said):
    check = int4_verdict("int4", _gptq_answer(off_grid=off_grid))
    assert check.outcome.value == outcome and said in check.detail


@pytest.mark.parametrize(("rounded", "off"), [(2, 1), (1, 1), (1, 0), (0, 1)])
def test_any_weight_the_int4_rule_rounded_is_no_pass(rounded, off):
    # As many rounded weights as off-grid multiples was a pass; now any is none.
    held = {**BUNDLE_OK, "rounded_off_grid": rounded}
    record = _gptq_answer(off_grid={"llm": {"weights": off, "not_multiple": 0}}, bundle_check=held)
    check = int4_verdict("int4", record)
    assert check.outcome is Outcome.UNCHECKED
    assert f"{max(rounded, off)} fully connected weight(s) off GPTQ's grid" in check.detail


def test_other_recipes_carry_no_int4_record(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer())
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int8", "int4")))
    by = {e.recipe: e for e in result.exports}
    assert by["int8"].int4 is None and by["int4"].int4 is not None
    assert INT4_CHECK.format(recipe="int8") not in _checks(result)


def test_the_cli_hands_the_flag_to_the_vla_request(tmp_path, monkeypatch):
    from litetune import cli

    model = _tune_output(tmp_path)
    split = _split(tmp_path)
    seen: dict[str, Any] = {}

    def fake(request, events=None):
        seen["request"] = request
        raise VlaLitertConvertError("stop here")

    monkeypatch.setattr(vla_litert, "run_vla_litert_export", fake)
    code = cli.main(
        [
            "convert",
            "litertlm",
            "--model",
            str(model),
            "--recipe",
            "int4",
            "--output-dir",
            str(tmp_path / "out"),
            "--calibration-data",
            str(split),
        ]
    )
    assert code != 0
    assert seen["request"].calibration_data == split


# ---------------------------------------------------------------------------
# The script's comparison of the written file with GPTQ's weights
# ---------------------------------------------------------------------------

FC, DEQ = 9, 6
F32, I8, I4 = 0, 9, 17
BLOCKWISE = 2


class _Buf:
    def __init__(self, data: Any = None, offset: int = 0, size: int = 0) -> None:
        self.data, self.offset, self.size = data, offset, size

    def DataLength(self) -> int:  # noqa: N802 -- flatbuffers' spelling
        return 0 if self.data is None else len(self.data)

    def DataAsNumpy(self) -> Any:  # noqa: N802
        return self.data

    def Offset(self) -> int:  # noqa: N802
        return self.offset

    def Size(self) -> int:  # noqa: N802
        return self.size


class _Table:
    def __init__(self, block: int, scales: int) -> None:
        self.Bytes, self.Pos = {"block": block, "scales": scales}, 0


class _Quant:
    def __init__(self, details: int, table: _Table | None = None) -> None:
        self.details, self.table = details, table

    def DetailsType(self) -> int:  # noqa: N802
        return self.details

    def Details(self) -> _Table | None:  # noqa: N802
        return self.table


class _T:
    def __init__(self, name: str, kind: int, shape: list[int], buffer: int, q: Any = None):
        self.name, self.kind, self.shape, self.buffer, self.q = name, kind, shape, buffer, q

    def Name(self) -> bytes:  # noqa: N802
        return self.name.encode()

    def ShapeLength(self) -> int:  # noqa: N802
        return len(self.shape)

    def Type(self) -> int:  # noqa: N802
        return self.kind

    def ShapeAsNumpy(self) -> list[int]:  # noqa: N802
        return self.shape

    def Buffer(self) -> int:  # noqa: N802
        return self.buffer

    def Quantization(self) -> Any:  # noqa: N802
        return self.q


class _Op:
    def __init__(self, code: int, inputs: list[int], output: int = 0) -> None:
        self.code, self.inputs, self.output = code, inputs, output

    def OpcodeIndex(self) -> int:  # noqa: N802
        return self.code

    def InputsLength(self) -> int:  # noqa: N802
        return len(self.inputs)

    def Inputs(self, i: int) -> int:  # noqa: N802
        return self.inputs[i]

    def OutputsLength(self) -> int:  # noqa: N802
        return 1

    def Outputs(self, i: int) -> int:  # noqa: N802
        return self.output


BMM, GATHER, LOOKUP = 126, 36, 7
TRANSPOSE, RESHAPE = 39, 22
CONV, DEPTHWISE, CONV3D, TRANSPOSE_CONV = 3, 4, 113, 67


def _fake_file(
    monkeypatch,
    tensors: list[_T],
    ops: list[_Op],
    buffers: dict[int, _Buf],
    codes: list[int] | None = None,
    graphs: list[list[_Op]] | None = None,
) -> None:
    """A file of one subgraph over `ops`, or of one a list of `graphs` (the ops of each, all
    over `tensors`: a fake's subgraphs may share one tensor table)."""
    codes_: list[int] = codes or [FC, DEQ]
    graphs_: list[list[_Op]] = graphs if graphs is not None else [ops]

    class Code:
        def __init__(self, builtin: int) -> None:
            self.builtin = builtin

        def BuiltinCode(self) -> int:  # noqa: N802
            return self.builtin

        def DeprecatedBuiltinCode(self) -> int:  # noqa: N802
            return 0

    class Sub:
        def __init__(self, g: int) -> None:
            self.ops = graphs_[g]

        def OperatorsLength(self) -> int:  # noqa: N802
            return len(self.ops)

        def Operators(self, i: int) -> _Op:  # noqa: N802
            return self.ops[i]

        def Tensors(self, i: int) -> _T:  # noqa: N802
            return tensors[i]

    class Model:
        @staticmethod
        def GetRootAs(buf: Any, offset: int) -> Model:  # noqa: N802
            return Model()

        def OperatorCodesLength(self) -> int:  # noqa: N802
            return len(codes_)

        def OperatorCodes(self, i: int) -> Code:  # noqa: N802
            return Code(codes_[i])

        def SubgraphsLength(self) -> int:  # noqa: N802
            return len(graphs_)

        def Subgraphs(self, i: int) -> Sub:  # noqa: N802
            return Sub(i)

        def Buffers(self, i: int) -> _Buf:  # noqa: N802
            return buffers[i]

    class Blockwise:
        def Init(self, buf: dict[str, int], pos: int) -> None:  # noqa: N802
            self.buf = buf

        def BlockSize(self) -> int:  # noqa: N802
            return self.buf["block"]

        def Scales(self) -> int:  # noqa: N802
            return self.buf["scales"]

    schema = type(sys)("ai_edge_litert.schema_py_generated")
    schema.Model = Model  # type: ignore[attr-defined]
    schema.BlockwiseQuantization = Blockwise  # type: ignore[attr-defined]
    schema.BuiltinOperator = type(  # type: ignore[attr-defined]
        "BuiltinOperator",
        (),
        {
            "FULLY_CONNECTED": FC,
            "DEQUANTIZE": DEQ,
            "BATCH_MATMUL": BMM,
            "GATHER": GATHER,
            "EMBEDDING_LOOKUP": LOOKUP,
            "TRANSPOSE": TRANSPOSE,
            "RESHAPE": RESHAPE,
            "EXPAND_DIMS": 70,
            "SQUEEZE": 43,
            "CONV_2D": CONV,
            "DEPTHWISE_CONV_2D": DEPTHWISE,
            "CONV_3D": CONV3D,
            "TRANSPOSE_CONV": TRANSPOSE_CONV,
        },
    )
    schema.TensorType = type(  # type: ignore[attr-defined]
        "TensorType", (), {"INT4": I4, "INT8": I8, "FLOAT32": F32, "FLOAT16": 1}
    )
    schema.QuantizationDetails = type(  # type: ignore[attr-defined]
        "QuantizationDetails", (), {"BlockwiseQuantization": BLOCKWISE}
    )
    package = type(sys)("ai_edge_litert")
    package.schema_py_generated = schema  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.schema_py_generated", schema)


def _pack(np, ints):
    """Two int4 per byte, the low nibble first, as the file packs them."""
    flat = (np.asarray(ints, dtype=np.int8).reshape(-1) & 0x0F).astype(np.uint8)
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def _on_grid(np, core, seed: int, rows: int = 4, cols: int = 64):
    rng = np.random.default_rng(seed)
    q, s = core.rtn(rng.normal(size=(rows, cols)).astype(np.float32))
    q, _ = core.make_recoverable(q, s)
    return q, s, core.dequantize(q, s)


def _core():
    pytest.importorskip("numpy")
    from litetune import gptq_core

    return gptq_core


def _layout(np, core, weights, block: int = 32, offset_for: int | None = None):
    """Tensors, ops and buffers for FULLY_CONNECTED ops over `weights` ((q, s) pairs), each
    int4 blockwise; plus one int8 weight another rule wrote, read through a DEQUANTIZE."""
    tensors = [_T("x", F32, [1, 64], 0)]
    buffers: dict[int, _Buf] = {}
    ops = []
    raw = b""
    for i, (q, s) in enumerate(weights):
        rows, cols = q.shape
        weight_index, scale_index = len(tensors), len(tensors) + 1
        wb, sb = 10 + 2 * i, 11 + 2 * i
        packed = _pack(np, q)
        scales = s.astype(np.float16).view(np.uint8).reshape(-1)
        if offset_for == i:
            buffers[wb] = _Buf(offset=len(raw) + 8, size=packed.size)
            raw += b"\0" * 8 + packed.tobytes()
        else:
            buffers[wb] = _Buf(packed)
        buffers[sb] = _Buf(scales)
        tensors.append(
            _T(f"fc{i}", I4, [rows, cols], wb, _Quant(BLOCKWISE, _Table(block, scale_index)))
        )
        tensors.append(_T(f"fc{i}/scales", 1, [rows, cols // block], sb))
        ops.append(_Op(0, [0, weight_index]))
    int8_index = len(tensors)
    tensors.append(_T("expert/fc", I8, [720, 720], 99, _Quant(0)))
    tensors.append(_T("expert/fc;deq", F32, [720, 720], 0))
    buffers[99] = _Buf(np.zeros(4, np.uint8))
    ops.append(_Op(1, [int8_index], output=int8_index + 1))
    ops.append(_Op(0, [0, int8_index + 1]))
    return tensors, ops, buffers, raw


def test_the_script_finds_gptqs_weights_in_the_file_one_to_one(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    tensors, ops, buffers, raw = _layout(np, core, [a[:2], b[:2]], offset_for=1)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2], "m.b": b[2]}, 32)
    assert (got["shipped"], got["equal"]) == (2, 2)
    assert got["unmatched"] == [] and got["absent"] == [] and got["not_int4_block32"] == []
    assert got["by_other_rules"] == {str(I8): 1}
    from litetune import int4_gptq

    assert int4_gptq.judge(got).passed


def test_the_script_names_a_weight_one_step_off_and_one_gptq_wrote_that_is_missing(
    monkeypatch, tmp_path
):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    off = a[0].copy()
    off[0, 0] = off[0, 0] + 1 if off[0, 0] < 7 else off[0, 0] - 1
    tensors, ops, buffers, raw = _layout(np, core, [(off, a[1])])
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2], "m.b": b[2]}, 32)
    assert [u["tensor"] for u in got["unmatched"]] == ["fc0"]
    assert got["absent"] == ["m.a", "m.b"]


def test_the_script_lists_an_int4_weight_in_other_blocks(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)
    tensors, ops, buffers, raw = _layout(np, core, [a[:2]], block=64)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32)
    assert got["not_int4_block32"] == [{"tensor": "fc0", "block": 64}]
    assert got["shipped"] == 0


# ---------------------------------------------------------------------------
# The script's calibration frames and its fallback, against stand-ins for lerobot and torch
# ---------------------------------------------------------------------------


def _fake_lerobot(monkeypatch, frames_per_episode: int, seen: dict[str, Any]) -> None:
    def module(name: str, **attrs: Any) -> Any:
        mod = type(sys)(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class Meta:
        def __init__(self, repo_id: str, root: Any = None, revision: Any = None) -> None:
            seen["meta"] = (repo_id, root, revision)
            # Episode e performs task e % tasks_in_dataset.
            self.episodes = {
                "episode_index": list(range(100)),
                "tasks": [[f"task {e % seen.get('tasks', 1)}"] for e in range(100)],
            }

    class Dataset:
        def __init__(self, repo_id: str, **kw: Any) -> None:
            seen["dataset"] = kw
            self.n = frames_per_episode * len(kw["episodes"])
            self.hf_dataset = {
                "episode_index": [e for e in kw["episodes"] for _ in range(frames_per_episode)]
            }

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, i: int) -> dict[str, int]:
            return {"row": i}

    def make_pre_post_processors(**kw: Any) -> tuple[Any, Any]:
        seen["processors"] = kw
        return (lambda batch: {"pre": batch}), None

    module("torch")
    module("torch.utils")
    module("torch.utils.data", default_collate=lambda items: items)
    module("lerobot")
    module(
        "lerobot.datasets",
        LeRobotDataset=Dataset,
        LeRobotDatasetMetadata=Meta,
        resolve_delta_timestamps=lambda config, meta: {"action": [0.0]},
    )
    module("lerobot.policies", make_pre_post_processors=make_pre_post_processors)


def _cal(**over: Any) -> dict[str, Any]:
    return {
        "policy": "/p",
        "dataset": {
            "repo_id": "lerobot/libero",
            "root": None,
            "revision": "a" * 40,
            "task_source": "meta/episodes",
        },
        "episodes": list(range(100)),
        "frames": 20,
        "min_episodes": 8,
        "min_frames": 16,
        "seed": 0,
        "block": 32,
        "batch": 1,
        **over,
    }


def test_the_frames_come_from_the_training_episodes_seeded(monkeypatch):
    ns = _script()
    seen: dict[str, Any] = {}
    _fake_lerobot(monkeypatch, 5, seen)

    def check(meta: Any, data: dict[str, Any]) -> tuple[dict[str, Any], None]:
        assert data == _cal()["dataset"]
        return {}, None

    ns["check_metadata"] = check
    policy = type("P", (), {"config": object()})()
    episodes, tasks, rows, batches = ns["calibration_batches"](
        None, policy, _cal(episodes=[7, 3, 9])
    )
    assert tasks == 1
    # Three training episodes, fewer than the eight asked for: all of them, in order.
    assert episodes == [3, 7, 9] and seen["dataset"]["episodes"] == [3, 7, 9]
    assert len(rows) == 15 and rows == sorted(rows)
    assert seen["dataset"]["video_backend"] == "pyav"
    assert seen["dataset"]["revision"] == "a" * 40
    assert [b["pre"] for b in batches] == [[{"row": r}] for r in rows]
    again = ns["calibration_batches"](None, policy, _cal())
    once_more = ns["calibration_batches"](None, policy, _cal())
    assert again[0] == once_more[0] and again[2] == once_more[2]
    assert len(again[0]) == 8 and set(again[0]) <= set(range(100)) and len(again[2]) == 20
    assert ns["calibration_batches"](None, policy, _cal(seed=1))[0] != again[0]


@pytest.mark.parametrize(
    "tasks, frames, episodes_wanted, per_task",
    [
        (10, 40, 20, {4}),  # two episodes of each task, the same number of frames from each
        (2, 20, 8, {10}),  # few tasks: the least number of episodes, split evenly
        (10, 25, 20, {2, 3}),  # frames that do not divide evenly
        (50, 20, 20, {0, 1}),  # more tasks than frames: no episode without a frame
    ],
)
def test_the_frames_are_spread_evenly_over_the_tasks(
    monkeypatch, tasks, frames, episodes_wanted, per_task
):
    """32 episodes drawn from all of lerobot/libero left 19 of its 40 tasks without a frame."""
    ns = _script()
    seen: dict[str, Any] = {"tasks": tasks}
    _fake_lerobot(monkeypatch, 5, seen)
    ns["check_metadata"] = lambda meta, data: ({}, None)
    policy = type("P", (), {"config": object()})()
    episodes, covered, rows, _ = ns["calibration_batches"](None, policy, _cal(frames=frames))
    assert len(episodes) == len(set(episodes)) == episodes_wanted and episodes == sorted(episodes)
    assert len(rows) == len(set(rows)) == frames
    assert covered == min(tasks, frames)
    from_task = [0] * tasks
    for row in rows:
        from_task[episodes[row // 5] % tasks] += 1
    assert set(from_task) == per_task


def test_tasks_the_episode_table_lacks_are_read_from_the_frames(tmp_path):
    """lerobot/libero's episode table has no `tasks` column; its frames carry a task_index."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    for name, episodes, tasks in (("a", [0, 0, 1], [5, 5, 6]), ("b", [2, 2, 2], [6, 5, 6])):
        path = tmp_path / "data" / "chunk-000" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"episode_index": episodes, "task_index": tasks}), path)
    meta = type("M", (), {"root": tmp_path, "episodes": {"episode_index": [0, 1, 2]}})()
    assert _script()["episode_tasks"](meta, "data") == {0: (5,), 1: (6,), 2: (5, 6)}


def test_a_task_with_few_frames_leaves_its_share_to_the_others():
    ns = _script()
    rng = __import__("random").Random(0)
    rows = ns["frames_by_task"](rng, ["rare"] * 2 + ["common"] * 50, 20)
    assert len(rows) == 20 and rows[:2] == [0, 1]


def test_a_dataset_that_is_not_the_splits_stops_the_calibration(monkeypatch):
    ns = _script()
    _fake_lerobot(monkeypatch, 5, {})
    ns["check_metadata"] = lambda meta, data: ({}, "info_sha256 differs")
    policy = type("P", (), {"config": object()})()
    with pytest.raises(ValueError, match="info_sha256 differs"):
        ns["calibration_batches"](None, policy, _cal())


class _Linear:
    def __init__(self, in_features: int) -> None:
        self.in_features = in_features


def _fake_torch() -> Any:
    nn = type("nn", (), {"Linear": _Linear})
    return type("torch", (), {"nn": nn})


def test_the_targets_are_every_linear_layer_and_blocks_take_the_widths_32_divides_past_one():
    ns = _script()
    layers = {"a": _Linear(64), "b": _Linear(32), "c": _Linear(720), "d": _Linear(960), "e": 1}
    model = type("M", (), {"named_modules": lambda self: list(layers.items())})()
    assert sorted(ns["gptq_targets"](_fake_torch(), model, 32)) == ["a", "b", "c", "d"]
    widths = {k: ns["in_blocks"](k, 32) for k in (64, 32, 720, 960, 7)}
    assert widths == {64: True, 32: False, 720: False, 960: True, 7: False}


@pytest.mark.parametrize(
    ("frames", "layers", "said"),
    [
        (5, {"a": _Linear(64)}, "5 frames in the 1 training episodes drawn, fewer than 16"),
        (5, {}, "the policy has no linear layer"),
    ],
)
def test_a_gptq_step_that_cannot_calibrate_rounds_to_nearest_saying_why(
    monkeypatch, frames, layers, said
):
    ns = _script()
    _fake_lerobot(monkeypatch, frames, {})
    ns["check_metadata"] = lambda meta, data: ({}, None)
    ns["gptq_core"] = lambda: None
    model = type("M", (), {"named_modules": lambda self: list(layers.items())})()
    policy = type("P", (), {"config": object(), "model": model})()
    spec = {"calibration": _cal(episodes=[4]), "gptq_float": "unused"}
    got = ns["int4_by_gptq"](spec, _fake_torch(), None, None, policy, None, None)
    assert got == {"method": "round_to_nearest", "reason": said}


def test_a_gptq_step_that_raises_is_gptq_unfinished_with_the_error(monkeypatch):
    ns = _script()

    def broken() -> Any:
        raise ImportError("no datasets")

    ns["gptq_core"] = broken
    model = type("M", (), {"named_modules": lambda self: []})()
    policy = type("P", (), {"config": object(), "model": model})()
    spec = {"calibration": _cal()}
    got = ns["int4_by_gptq"](spec, _fake_torch(), None, None, policy, None, None)
    assert got == {
        "method": "gptq_unfinished",
        "reason": "the GPTQ step failed: ImportError: no datasets",
    }


def _float_layout(np, weights: dict[str, Any]):
    """A float file: one FULLY_CONNECTED op per weight (name -> float32 array), the op's output
    named `<name>;out`."""
    tensors = [_T("x", F32, [1, 64], 0)]
    buffers: dict[int, _Buf] = {}
    ops = []
    for i, (name, values) in enumerate(weights.items()):
        b = 10 + i
        buffers[b] = _Buf(np.ascontiguousarray(values, np.float32).view(np.uint8).reshape(-1))
        tensors.append(_T(name, F32, list(values.shape), b))
        tensors.append(_T(f"{name};out", F32, [1, values.shape[0]], 0))
        ops.append(_Op(0, [0, len(tensors) - 2], output=len(tensors) - 1))
    return tensors, ops, buffers


def test_the_script_names_the_weights_the_converter_built_off_the_grid(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    other = _on_grid(np, core, 3)
    weights = {
        "gptq_a": a[2],  # GPTQ's own weight, as written
        "scaled_b": (b[2] * np.float32(0.37)).astype(np.float32),  # built from b
        "readable": other[2],  # on the grid, though not one GPTQ wrote: the readback reads it
        "narrow": np.ones((4, 720), np.float32) * 0.3,  # 32 does not divide it: not this rule's
    }
    tensors, ops, buffers = _float_layout(np, weights)
    graph = tmp_path / "gptq.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["off_grid_fully_connected"](np, core, str(graph), {"m.a": a[2], "m.b": b[2]}, 32)
    assert got["select"] == "off_grid" and got["weights"] == 1
    # a as written; b only as a multiple, so not "in the graph" as GPTQ wrote it.
    assert got["in_graph"] == ["m.a"]
    assert got["ops"] == ["scaled_b;out"] and got["regex"] == "^(?:scaled_b;out);$"
    (one,) = got["tensors"]
    assert (one["tensor"], one["shape"], one["closest"]) == ("scaled_b", [4, 64], "m.b")
    assert one["scale"] == pytest.approx(0.37, rel=1e-5) and one["residual"] < 1e-5


def test_the_script_counts_the_off_grid_weights_no_gptq_weight_explains(monkeypatch, tmp_path):
    # A weight that is no multiple of a GPTQ weight is one GPTQ never computed (`not_multiple`);
    # a channelwise one that is a constant times a GPTQ weight gives that constant (`multiples`).
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    b = _on_grid(np, core, 2)
    w, h = _rows_case(np, 4, 720, seed=5)
    q, s_, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    narrow = core.dequantize_rows(q, s_)
    weights = {
        "scaled_b": (b[2] * np.float32(0.37)).astype(np.float32),
        "made_up": np.random.default_rng(9).normal(size=(4, 64)).astype(np.float32) * 1e-3,
        "narrow_scaled": (narrow * np.float32(0.5)).astype(np.float32),
    }
    tensors, ops, buffers = _float_layout(np, weights)
    graph = tmp_path / "gptq.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["off_grid_fully_connected"](
        np, core, str(graph), {"m.b": b[2], "m.narrow": narrow}, 32
    )
    assert got["weights"] == 2 and got["not_multiple"] == 1
    (m,) = got["multiples"]
    assert m["weight"] == "m.narrow" and m["factor"] == pytest.approx(0.5, rel=1e-5)
    assert m["subgraph"] == 0 and m["tensor"] == "narrow_scaled"
    assert ns["multiples_of"](got) == {
        (0, "narrow_scaled"): {"m.narrow": [m["factor"]]},
        # The op that read it, by its output's name.
        "consumers": {
            (0, "narrow_scaled;out"): {
                "tensor": "narrow_scaled",
                "factors": {"m.narrow": [m["factor"]]},
            }
        },
    }


def test_nothing_off_the_grid_appends_no_rule(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)
    tensors, ops, buffers = _float_layout(np, {"gptq_a": a[2]})
    _fake_file(monkeypatch, tensors, ops, buffers)
    (tmp_path / "g").write_bytes(b"")
    got = ns["off_grid_fully_connected"](np, core, str(tmp_path / "g"), {"m.a": a[2]}, 32)
    assert got["weights"] == 0 and got["regex"] is None
    rules = [{"regex": ".*"}]
    assert ns["with_generated"](rules, got, {"regex": "placeholder"}) == rules


def test_the_comparison_counts_the_rounded_off_grid_weights_apart(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    off = b[0].copy()
    off[0, 0] = off[0, 0] + 1 if off[0, 0] < 7 else off[0, 0] - 1
    tensors, ops, buffers, raw = _layout(np, core, [a[:2], (off, b[1])])
    # The second weight's op is one the int4 rule rounded.
    tensors.append(_T("rounded;out", F32, [1, 4], 0))
    ops[1] = _Op(0, ops[1].inputs, output=len(tensors) - 1)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32, [(0, "rounded;out")])
    assert (got["shipped"], got["equal"], got["rounded_off_grid"]) == (1, 1, 1)
    assert got["unmatched"] == [] and got["absent"] == []


def test_the_off_grid_rule_is_recorded_after_the_generated_ones():
    off = {"regex": "^(?:x;out);$", "weights": 1}
    rules = vla_litert.recipe_rules("int4", None, readback=True, off_grid=off)
    assert rules is not None
    assert rules[0]["algorithm_key"] == "dequantized_weight_recovery"
    assert rules[-1]["regex"] == "^(?:x;out);$" and rules[-1]["algorithm_key"] == "OCTAV"
    plain = vla_litert.recipe_rules("int4", None, readback=True)
    assert plain is not None and len(rules) == len(plain) + 1


def _builder(monkeypatch, ns: dict[str, Any], quantized: list[Any]) -> None:
    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]
    ns["generated_fully_connected"] = lambda src, select, block: {
        "select": select,
        "regex": f"^{select};$",
        "ops": [select],
    }
    ns["quantize"] = lambda src, out, recipe: quantized.append((src, recipe))


def test_the_off_grid_rule_comes_after_the_generated_ones_in_what_is_quantized(monkeypatch):
    ns = _script()
    quantized: list[Any] = []
    _builder(monkeypatch, ns, quantized)
    entry = {
        "generated": [
            {"select": "unaligned", "block": 32, "rule": {"r": "int8"}},
            {"select": "single_block", "block": 32, "rule": {"r": "int4cw"}},
        ]
    }
    off = {"select": "off_grid", "regex": "^x;out;$"}
    _, generated = ns["build_recipe"](
        {}, entry, "gptq.tflite", "readback.json", "out", (off, {"r": "octav"})
    )
    ((src, recipe),) = quantized
    assert src == "gptq.tflite"
    assert recipe == [
        {"base": "readback.json"},
        {"r": "int8", "regex": "^unaligned;$"},
        {"r": "int4cw", "regex": "^single_block;$"},
        {"r": "octav", "regex": "^x;out;$"},
    ]
    assert [g["select"] for g in generated] == ["unaligned", "single_block"]
    quantized.clear()
    ns["build_recipe"]({}, entry, "float.tflite", "int4.json", "out")
    assert [r.get("r") for r in quantized[0][1]] == [None, "int8", "int4cw"]


def test_a_refused_readback_is_not_built_again_from_the_float_file_rounded(monkeypatch, tmp_path):
    """Decision 1: the quantizer refusing GPTQ's weights is GPTQ's reason, with no file and no
    parity run, never int4 rounded to nearest from the float file."""
    np = pytest.importorskip("numpy")
    ns = _script()
    quantized: list[Any] = []
    _builder(monkeypatch, ns, quantized)

    def quantize(src: str, out: str, recipe: Any) -> None:
        quantized.append((src, recipe))
        if src == "gptq.tflite":
            raise ValueError("Failed to recover weights")
        Path(out).write_bytes(b"tfl")

    ns["quantize"] = quantize
    ns["off_grid_fully_connected"] = lambda *a: {
        "select": "off_grid",
        "regex": None,
        "ops": [],
        "rounded": [],
    }
    ns["gptq_core"] = lambda: None
    ns["parity"] = lambda *a: pytest.fail("a parity run for an int4 that is not written")
    ns["audit"] = lambda out: {}
    ns["weight_audit"] = lambda out, block: []
    entry = {
        "out": str(tmp_path / "int4" / "model.tflite"),
        "quantizer": "int4.json",
        "generated": None,
        "weight_block": 32,
        "gptq": {"readback": "readback.json", "off_grid_rule": {"r": "octav"}},
    }
    spec = {"float": "float.tflite", "gptq_float": "gptq.tflite", "seed": 0, "threads": 1}
    gptq = {"method": "gptq", "grid": {}, "frames": 256}
    got = ns["recipe_answer"](spec, entry, np, [], [], 7, gptq)
    assert [src for src, _ in quantized] == ["gptq.tflite"]
    assert got["ok"] is False and got["phase"] == "gptq"
    int4 = got["int4_weights"]
    assert int4["method"] == "round_to_nearest" and "Failed to recover weights" in int4["reason"]
    assert int4["gptq_attempt"]["frames"] == 256 and "grid" not in int4["gptq_attempt"]


def test_absent_weights_are_split_by_what_the_file_holds_of_them():
    ns = _script()
    proj = {
        "tensor": "c96",
        "shape": [960, 12288],
        "closest": "proj",
        "scale": 30.98,
        "residual": 1e-4,
    }
    # q7 the float file reads as GPTQ wrote it, and the written file does not hold as int4:
    # another rule took it.
    off = {"tensors": [proj], "in_graph": ["q1", "q7"]}
    got = ns["absent_explained"](["proj", "lm_head", "q15", "q7"], off)
    assert got["scaled"] == [{"weight": "proj", "scale": 30.98, "tensor": "c96"}]
    # Read by no op of the float file as written, every off-grid weight a multiple: dropped.
    assert got["not_in_graph"] == ["lm_head", "q15"]
    assert got["unexplained"] == ["q7"]


def test_an_off_grid_weight_no_multiple_explains_leaves_every_absence_unexplained():
    ns = _script()
    proj = {
        "tensor": "c96",
        "shape": [960, 12288],
        "closest": "proj",
        "scale": 30.98,
        "residual": 1e-4,
    }
    # A fused q/k/v, say: no GPTQ weight of its shape, or none it is a multiple of.
    fused = {"tensor": "qkv", "shape": [2304, 768], "closest": None}
    loose = {"tensor": "c91", "shape": [768, 768], "closest": "v0", "scale": 0.6, "residual": 0.45}
    for other in (fused, loose):
        off = {"tensors": [proj, other], "in_graph": []}
        got = ns["absent_explained"](["proj", "q0", "lm_head"], off)
        assert got["scaled"] == [{"weight": "proj", "scale": 30.98, "tensor": "c96"}]
        assert got["not_in_graph"] == [] and got["unexplained"] == ["q0", "lm_head"]


def test_explained_absences_pass_and_are_counted():
    record = _gptq_answer(
        bundle_check={
            **BUNDLE_OK,
            "absent": [],
            "absent_scaled": [{"weight": "proj", "scale": 30.98, "tensor": "c96"}],
            "absent_not_in_graph": ["lm_head", "q15"],
        }
    )
    check = int4_verdict("int4", record)
    assert check.outcome is Outcome.PASSED
    assert "2 not in the graph" in check.detail
    unexplained = _gptq_answer(bundle_check={**BUNDLE_OK, "absent": ["q0"]})
    assert int4_verdict("int4", unexplained).outcome is Outcome.FAILED


def test_folding_a_norm_into_its_linear_layers_keeps_the_function_and_undoes():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _script()

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = torch.nn.LayerNorm(64)
            self.q = torch.nn.Linear(64, 64)
            self.k = torch.nn.Linear(64, 64, bias=False)
            self.post = torch.nn.LayerNorm(64)
            self.proj = torch.nn.Linear(256, 32)
            for ln in (self.ln1, self.post):
                ln.weight.data.uniform_(0.5, 2.0)
                ln.bias.data.uniform_(-1, 1)

        def forward(self, x: Any) -> Any:
            h = self.ln1(x)
            x = x + self.q(h) * torch.sigmoid(self.k(h))
            p = self.post(x)  # read through a reshape: not a pair
            return self.proj(p.reshape(p.shape[0], -1, 256))

    torch.manual_seed(0)
    model = Block().eval()
    x = torch.randn(2, 8, 64)
    pairs = ns["norm_consumers"](torch, model, lambda: model(x))
    assert pairs == {"ln1": ["k", "q"]}
    with torch.no_grad():
        before = model(x).clone()
        weight = model.q.weight.clone()
        undo = ns["fold_norms"](torch, model, pairs)
        assert torch.allclose(model(x), before, atol=1e-5)
        assert bool(torch.all(model.ln1.weight == 1)) and model.k.bias is not None
        undo()
        assert torch.equal(model.q.weight, weight) and model.k.bias is None
        assert torch.equal(model(x), before)

    class Residual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = torch.nn.LayerNorm(16)
            self.lin = torch.nn.Linear(16, 16)
            self.ln.weight.data.uniform_(0.5, 2.0)

        def forward(self, x: Any) -> Any:
            h = self.ln(x)
            return h + self.lin(h)  # the norm's output read past the layer too

    bad = Residual().eval()
    policy = type("P", (), {"model": bad})()
    record = ns["folded_norms"](torch, np, policy, bad, (torch.randn(1, 16),))
    assert record["kept"] is False and record["max_abs"] > ns["FOLD_TOLERANCE"]
    assert not bool(torch.all(bad.ln.weight == 1))


# ---------------------------------------------------------------------------
# Review round 1: the success path, the publication stops, and the record's paths
# ---------------------------------------------------------------------------


def test_the_success_path_quantizes_the_gptq_file_with_the_readback_rules_and_checks_it(
    monkeypatch, tmp_path
):
    np = pytest.importorskip("numpy")
    ns = _script()
    quantized: list[Any] = []

    def quantize(src: str, out: str, recipe: Any) -> None:
        quantized.append((src, recipe))
        Path(out).write_bytes(b"tfl")

    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]
    ns["quantize"] = quantize
    ns["gptq_core"] = lambda: "core"
    off = {
        "select": "off_grid",
        "regex": "^c96;$",
        "ops": ["c96;"],
        "rounded": [[0, "c96;"]],
        "weights": 1,
        "not_multiple": 0,
        "multiples": [{"weight": "m.c", "factor": 0.125, "subgraph": 0, "tensor": "c"}],
        "tensors": [],
        "in_graph": [],
    }
    ns["off_grid_fully_connected"] = lambda np_, core, path, grid, block: off
    seen: dict[str, Any] = {}

    def grid_check(
        np_: Any, core: Any, out: str, grid: Any, block: int, rounded: Any, factors: Any
    ) -> dict:
        seen.update(grid=grid, rounded=list(rounded), out=out, factors=factors)
        return {**BUNDLE_OK, "absent": ["m.drop"]}

    ns["grid_check"] = grid_check
    ns["absent_explained"] = lambda absent, o: {
        "scaled": [],
        "not_in_graph": list(absent),
        "unexplained": [],
    }
    ns["parity"] = lambda *a: {"max_abs": 1.0}
    ns["audit"] = lambda out: {}
    ns["weight_audit"] = lambda out, block: []
    entry = {
        "out": str(tmp_path / "int4" / "model.tflite"),
        "quantizer": "int4.json",
        "generated": None,
        "weight_block": 32,
        "gptq": {"readback": "readback.json", "off_grid_rule": {"r": "octav"}},
    }
    spec = {"float": "float.tflite", "gptq_float": "gptq.tflite", "seed": 0, "threads": 1}
    grid = {"m.a": np.zeros((4, 64), np.float32)}
    got = ns["recipe_answer"](spec, entry, np, [], [], 7, {"method": "gptq", "grid": grid})
    ((src, recipe),) = quantized
    assert src == "gptq.tflite"
    assert recipe == [{"base": "readback.json"}, {"r": "octav", "regex": "^c96;$"}]
    assert seen["grid"] is grid and seen["rounded"] == [[0, "c96;"]]
    # The converter's constants the float file holds are the only factors other than 1 the
    # channelwise reading may take.
    assert seen["factors"] == {(0, "c"): {"m.c": [0.125]}}
    int4 = got["int4_weights"]
    assert int4["method"] == "gptq" and "grid" not in int4 and int4["off_grid"] is off
    held = int4["bundle_check"]
    assert held["absent"] == [] and held["absent_not_in_graph"] == ["m.drop"]
    json.dumps(got)  # the answer is written as JSON: no array left in it


class _W:
    """A torch weight as put_on_grid reads and writes it, on numpy."""

    def __init__(self, np: Any, values: Any) -> None:
        self.np, self.values = np, values
        self.data = self

    def detach(self) -> _W:
        return self

    def to(self, dtype: Any) -> _W:
        return self

    def numpy(self) -> Any:
        return self.values

    def copy_(self, other: Any) -> None:
        self.values = self.np.array(other)


def test_the_layers_are_put_on_a_grid_the_readback_gives_back_and_written_into_the_module():
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    rng = np.random.default_rng(0)
    torch = type("torch", (), {"float32": None, "from_numpy": staticmethod(lambda a: a)})
    reached = type("L", (), {"weight": _W(np, rng.normal(size=(8, 64)).astype(np.float32))})()
    # One large value per block and the rest near zero: rounded, each block holds a single
    # non-zero integer, which the readback would take as its own scale (make_recoverable).
    lone = np.full((8, 64), 0.001, np.float32)
    lone[:, ::32] = 1.0
    unreached = type("L", (), {"weight": _W(np, lone)})()
    x = rng.normal(size=(512, 64))
    h = 2.0 / len(x) * (x.T @ x)
    grid, report = ns["put_on_grid"](
        torch, np, core, {"a": reached, "b": unreached}, {"a": h, "b": None}
    )
    assert report["layers_gptq"] == 1 and report["layers_rounded"] == ["b"]
    assert report["repaired_blocks"] >= 16
    assert report["weighted_error"]["gptq"] <= report["weighted_error"]["round_to_nearest"]
    for name, module in (("a", reached), ("b", unreached)):
        written = module.weight.values
        assert np.array_equal(written, grid[name])
        q, s = core.readback(written)
        assert np.array_equal(core.dequantize(q, s), written)


def test_the_hessian_is_two_over_n_x_transpose_x_over_every_row_with_seeded_noise():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _script()
    linear = torch.nn.Linear(4, 2)
    seen_noise = []
    rows = [torch.randn(3, 5, 4), torch.randn(3, 2, 4)]

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 3})()

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> None:
            seen_noise.append(noise)
            linear(batch)

    hessians, frames, counts = ns["input_hessians"](
        torch, np, Policy(), {"l": linear}, iter(rows), 7
    )
    x = torch.cat([r.reshape(-1, 4) for r in rows]).double()
    assert frames == 2 and counts == {"l": 21}
    assert np.allclose(hessians["l"], (2.0 / 21) * (x.T @ x).numpy(), atol=1e-6)
    first = torch.randn((1, 2, 3), generator=torch.Generator().manual_seed(7))
    assert torch.equal(seen_noise[0], first) and not torch.equal(seen_noise[1], first)


def test_a_gptq_step_that_reached_no_layer_rounds_to_nearest_saying_why(monkeypatch):
    ns = _script()
    _fake_lerobot(monkeypatch, 40, {})
    ns["check_metadata"] = lambda meta, data: ({}, None)
    ns["gptq_core"] = lambda: None
    ns["folded_norms"] = lambda *a: {"norms": 0}
    ns["sequential_gptq"] = lambda *a, **kw: (20, {"a": 0}, "sequential")
    model = type("M", (), {"named_modules": lambda self: [("a", _Linear(64))]})()
    policy = type("P", (), {"config": object(), "model": model})()
    got = ns["int4_by_gptq"](
        {"calibration": _cal(), "gptq_float": "x"},
        _fake_torch(),
        None,
        None,
        policy,
        None,
        None,
    )
    assert got["method"] == "round_to_nearest"
    assert "no calibration frame reached any of the 1 layers" in got["reason"]


def test_a_gptq_file_that_could_not_be_compared_is_not_published(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer(bundle_check=None))
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert _checks(result)[INT4_CHECK.format(recipe="int4")] == "could_not_check"
    assert _published(tmp_path) == []


def test_an_int4_whose_off_grid_weights_the_int4_rule_rounds_is_not_published(run, tmp_path):
    # A constant multiple of a GPTQ weight the int4 rule rounds is the quantizer's
    # integers; such a file was published, now it is not.
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(
        run,
        _gptq_answer(off_grid={"regex": "^c96;$", "weights": 1, "not_multiple": 0, "tensors": []}),
    )
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert not (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).exists()
    said = _detail(result, INT4_CHECK.format(recipe="int4"))
    assert "1 fully connected weight(s) off GPTQ's grid" in said


def test_the_split_and_its_dataset_root_are_left_out_of_the_report(run, tmp_path):
    model = _tune_output(tmp_path)
    elsewhere = tmp_path.parent / f"{tmp_path.name}-data"
    split = _split(elsewhere)
    _record_split(model, split)
    _with_int4(run, _gptq_answer(reason=f"frames from {split}"))
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    text = (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8")
    assert str(split) not in text
    assert json.loads(text)["int4_weights"]["reason"] == "frames from <local path>"


def test_the_tune_record_is_found_beside_the_policy_folder_given_as_model(tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    got = calibration_for(_request(model / "policy", tmp_path, recipes=("int4",)))
    assert got.origin == FROM_TUNE and got.split is not None


def test_a_record_of_another_direction_or_a_recorded_file_not_a_split_is_no_calibration(
    tmp_path,
):
    model = _tune_output(tmp_path)
    bad = tmp_path / "data" / "not-a-split.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{}", encoding="utf-8")
    _record_split(model, bad)
    got = calibration_for(_request(model, tmp_path, recipes=("int4",)))
    assert got.split is None and "the recorded split is not one" in got.detail
    record = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    (model / "litetune.json").write_text(json.dumps({**record, "direction": "llm"}), "utf-8")
    assert (
        "not a tune output" in calibration_for(_request(model, tmp_path, recipes=("int4",))).detail
    )


def test_a_weight_read_by_two_ops_is_one_weight_with_both_ops(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    b = _on_grid(np, core, 2)
    scaled = (b[2] * np.float32(0.37)).astype(np.float32)
    tensors, ops, buffers = _float_layout(np, {"scaled_b": scaled})
    tensors.append(_T("scaled_b;out2", F32, [1, 4], 0))
    ops.append(_Op(0, list(ops[0].inputs), output=len(tensors) - 1))
    _fake_file(monkeypatch, tensors, ops, buffers)
    (tmp_path / "g").write_bytes(b"")
    got = ns["off_grid_fully_connected"](np, core, str(tmp_path / "g"), {"m.b": b[2]}, 32)
    assert got["weights"] == 1 and got["ops"] == ["scaled_b;out", "scaled_b;out2"]
    assert got["tensors"][0]["ops"] == 2


def test_a_weight_the_int4_rule_rounded_must_be_int4_in_blocks_of_32(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    for block, ok in ((32, True), (64, False)):
        tensors, ops, buffers, raw = _layout(np, core, [a[:2]])
        ops = [op for op in ops if op.inputs != [0, 1]]
        # The rounded weight as the int4 rule wrote it, with block `block`.
        extra = _T("rounded", I4, [4, 64], 50, _Quant(BLOCKWISE, _Table(block, 2)))
        tensors.append(extra)
        tensors.append(_T("rounded;out", F32, [1, 4], 0))
        buffers[50] = _Buf(_pack(np, b[0]))
        ops.append(_Op(0, [0, len(tensors) - 2], output=len(tensors) - 1))
        ops.append(_Op(0, [0, 1], output=0))
        graph = tmp_path / f"m{block}.tflite"
        graph.write_bytes(raw)
        _fake_file(monkeypatch, tensors, ops, buffers)
        got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32, [(0, "rounded;out")])
        if ok:
            assert got["rounded_off_grid"] == 1 and got["not_int4_block32"] == []
        else:
            assert got["rounded_off_grid"] == 0
            assert got["not_int4_block32"] == [
                {"tensor": "rounded", "rounded_by_rule": True, "block": 64, "type": I4}
            ]


def test_a_script_silent_about_the_weights_is_taken_as_rounded_and_says_so(tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    calibration = calibration_for(_request(model, tmp_path, recipes=("int4",)))
    record = vla_litert.int4_record({"ok": True}, calibration)
    assert record["method"] == "gptq_unfinished"
    assert record["reason"].startswith("the export script gave no account of the int4 weights")
    assert record["calibration"]["origin"] == FROM_TUNE


def test_a_script_that_rounded_to_nearest_is_recorded_as_gptq_unfinished(tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    calibration = calibration_for(_request(model, tmp_path, recipes=("int4",)))
    said = {"method": "round_to_nearest", "reason": "3 frames, fewer than 64", "frames": 3}
    record = vla_litert.int4_record({"int4_weights": said}, calibration)
    assert record["method"] == "gptq_unfinished" and record["frames"] == 3
    assert record["reason"] == (
        "3 frames, fewer than 64; int4 rounded to nearest in GPTQ's place is not written"
    )


def test_one_multiple_does_not_account_for_another_off_grid_weight_of_the_same_closest():
    ns = _script()
    good = {"tensor": "c1", "shape": [4, 64], "closest": "proj", "scale": 2.0, "residual": 1e-4}
    bad = {"tensor": "c2", "shape": [4, 64], "closest": "proj", "scale": 0.6, "residual": 0.45}
    got = ns["absent_explained"](["proj", "q0"], {"tensors": [good, bad], "in_graph": []})
    assert got["not_in_graph"] == [] and got["unexplained"] == ["q0"]


def test_litetunes_own_analysis_failing_stops_the_recipe_instead_of_rounding(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    ns = _script()

    def broken(src: str, select: str, block: int) -> Any:
        # Only on the GPTQ file: a rounded rebuild from the float file would succeed.
        if src == "gptq.tflite":
            raise ValueError("schema bug")
        return {"select": select, "regex": None, "ops": []}

    def quantize(src: str, out: str, recipe: Any) -> None:
        assert src != "gptq.tflite", "the GPTQ file is never quantized after the analysis failed"
        Path(out).write_bytes(b"tfl")

    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]
    ns["generated_fully_connected"] = broken
    ns["quantize"] = quantize
    ns["parity"] = lambda *a: {"max_abs": 1.0}
    ns["audit"] = lambda out: {}
    ns["weight_audit"] = lambda out, block: []
    ns["gptq_core"] = lambda: None
    ns["off_grid_fully_connected"] = lambda *a: {
        "regex": None,
        "ops": [],
        "rounded": [],
        "tensors": [],
    }
    entry = {
        "out": str(tmp_path / "int4" / "model.tflite"),
        "quantizer": "int4.json",
        "generated": [{"select": "unaligned", "block": 32, "rule": {}}],
        "weight_block": 32,
        "gptq": {"readback": "readback.json", "off_grid_rule": {"r": "octav"}},
    }
    spec = {"float": "float.tflite", "gptq_float": "gptq.tflite", "seed": 0, "threads": 1}
    with pytest.raises(ns["Stopped"]) as stopped:
        ns["recipe_answer"](spec, entry, np, [], [], 7, {"method": "gptq", "grid": {}})
    assert stopped.value.phase == "recipe" and "schema bug" in str(stopped.value)


def test_every_reading_of_a_weight_is_judged_not_only_the_first(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)
    tensors, ops, buffers, raw = _layout(np, core, [a[:2]])
    # A second op reads fc0's integers (tensor 1) through scales of its own (tensor 3, buffer 70).
    weight = tensors[1]
    halved = (a[1] / 2).astype(np.float16).view(np.uint8).reshape(-1)
    buffers[70] = _Buf(halved)
    tensors.append(_T("fc0/scales2", 1, [4, 2], 70))
    other_reading = _T(
        "fc0",
        I4,
        list(weight.shape),
        weight.buffer,
        _Quant(BLOCKWISE, _Table(32, len(tensors) - 1)),
    )
    tensors.append(other_reading)
    ops.append(_Op(0, [0, len(tensors) - 1]))
    graph = tmp_path / "m.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32)
    assert (got["shipped"], got["equal"]) == (1, 1)
    assert got["readings_differ"] == [{"tensor": "fc0"}]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    # The same scales read twice is one reading, counted once.
    buffers[70] = _Buf(a[1].astype(np.float16).view(np.uint8).reshape(-1))
    _fake_file(monkeypatch, tensors, ops, buffers)
    again = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32)
    assert again["readings_differ"] == [] and again["shipped"] == 1
    assert int4_gptq.judge(again).passed


def test_scales_that_are_not_float16_are_not_the_grid(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)
    tensors, ops, buffers, raw = _layout(np, core, [a[:2]])
    tensors[2] = _T("fc0/scales", F32, [4, 2], tensors[2].buffer)
    graph = tmp_path / "m.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32)
    assert got["not_int4_block32"] == [{"tensor": "fc0", "scales_type": F32}]


def test_a_weight_the_int4_rule_rounded_is_read_as_strictly_as_gptqs(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)

    # fc0 rounded by the int4 rule, its op named in rounded_ops; GPTQ wrote nothing for it.
    def layout(scales_type: int) -> Any:
        tensors, ops, buffers, raw = _layout(np, core, [a[:2]])
        tensors[2] = _T("fc0/scales", scales_type, [4, 2], tensors[2].buffer)
        tensors.append(_T("rounded;out", F32, [1, 4], 0))
        ops[0] = _Op(0, list(ops[0].inputs), output=len(tensors) - 1)
        return tensors, ops, buffers, raw

    tensors, ops, buffers, raw = layout(F32)
    graph = tmp_path / "m.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {}, 32, [(0, "rounded;out")])
    assert got["not_int4_block32"] == [{"tensor": "fc0", "scales_type": F32}]
    assert got["rounded_off_grid"] == 0
    # float16 scales, read a second time with other values by another op: readings differ.
    tensors, ops, buffers, raw = layout(1)
    buffers[70] = _Buf((a[1] / 2).astype(np.float16).view(np.uint8).reshape(-1))
    tensors.append(_T("fc0/scales2", 1, [4, 2], 70))
    tensors.append(
        _T("fc0", I4, [4, 64], tensors[1].buffer, _Quant(BLOCKWISE, _Table(32, len(tensors) - 1)))
    )
    ops.append(_Op(0, [0, len(tensors) - 1], output=len(tensors) - 4))
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.x": a[2]}, 32, [(0, "rounded;out")])
    assert got["readings_differ"] == [{"tensor": "fc0"}] and got["rounded_off_grid"] == 1


# ---------------------------------------------------------------------------
# Every linear layer int4, and GPTQ for each (LiteRT)
# ---------------------------------------------------------------------------


SMOLVLA_LINEAR = {
    "action_in_proj": 32,
    "state_proj": 32,
    "action_out_proj": 720,
    "action_time_mlp_in": 1440,
    "action_time_mlp_out": 720,
    "vlm_with_expert.vlm.model.connector.modality_projection.proj": 12288,
    "vlm_with_expert.vlm.model.vision_model.encoder.layers.11.mlp.fc1": 768,
    "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj": 960,
    "vlm_with_expert.vlm.model.text_model.layers.7.mlp.down_proj": 2560,
    "vlm_with_expert.vlm.model.text_model.layers.8.self_attn.q_proj": 960,
    "vlm_with_expert.vlm.model.text_model.layers.10.self_attn.q_proj": 960,
    "vlm_with_expert.lm_expert.layers.0.self_attn.k_proj": 320,
}


def _smolvla_model(names: Any = SMOLVLA_LINEAR) -> Any:
    layers = [(n, _Linear(SMOLVLA_LINEAR[n])) for n in names]
    return type("M", (), {"named_modules": lambda self: layers})()


def test_litert_int4_keeps_no_layer_at_int8_and_gptq_takes_every_linear_layer(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer())
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4", "int8")))
    assert result.outcome is Outcome.PASSED, _checks(result)
    # No layer is named for int8: the spec carries no protected layers and no protected rule.
    assert "protected_layers" not in run.spec
    assert all("protected" not in e for e in run.spec["recipes"])
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert "protected_int8" not in report
    assert not any(
        r.get("op_config", {}).get("weight_tensor_config", {}).get("num_bits") == 8
        and r.get("operation") == "FULLY_CONNECTED"
        for r in report["recipe_rules"]
    )

    # GPTQ computes every linear layer: in blocks where a block of 32 divides the width and it
    # is wider than one block, one scale a row otherwise (the 720-wide expert, the 32-wide
    # action and state projections).
    ns = _script()
    got = ns["gptq_targets"](_fake_torch(), _smolvla_model(), 32)
    assert sorted(got) == sorted(SMOLVLA_LINEAR)
    rows = sorted(n for n, k in SMOLVLA_LINEAR.items() if not ns["in_blocks"](k, 32))
    assert rows == ["action_in_proj", "action_out_proj", "action_time_mlp_out", "state_proj"]


def test_a_gptq_weight_the_converter_scaled_is_put_back_on_gptqs_grid(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b, other = _on_grid(np, core, 1), _on_grid(np, core, 2), _on_grid(np, core, 3)
    factor = np.float32(1 / np.sqrt(8.0))
    stored = {
        "as_written": a[2],
        "scaled": (b[2] * factor).astype(np.float32),
        "unrelated": other[2],
    }
    tensors, ops, _ = _float_layout(np, stored)
    raw, buffers = b"\0" * 8, {}
    for i, values in enumerate(stored.values()):
        buffers[10 + i] = _Buf(offset=len(raw), size=values.nbytes)
        raw += values.tobytes()
    graph = tmp_path / "gptq.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    grid = {"m.a": a[2], "m.b": b[2]}
    done = ns["rescale_off_grid"](np, core, str(graph), grid, 32)
    assert [d["weight"] for d in done] == ["m.b"]
    assert done[0]["factor"] == pytest.approx(float(factor), rel=1e-4)
    assert done[0]["relative_change"] < 3e-3

    after = graph.read_bytes()
    size = a[2].nbytes
    got = [
        np.frombuffer(after, np.float32, size // 4, 8 + i * size).reshape(a[2].shape)
        for i in range(3)
    ]
    assert np.array_equal(got[0], a[2]) and np.array_equal(got[2], other[2])
    # The scaled weight reads back whole, with GPTQ's integers, and is one of the grid's.
    q, scales = core.readback(got[1])
    assert np.array_equal(core.dequantize(q, scales), got[1])
    assert np.array_equal(q, core.readback(b[2])[0])
    assert any(np.array_equal(v, got[1]) for v in grid.values()) and len(grid) == 3
    # Nothing to change: the file is left as it is.
    assert ns["rescale_off_grid"](np, core, str(graph), grid, 32) == []
    assert graph.read_bytes() == after


@pytest.mark.parametrize("eight", [False, True])
def test_a_gptq_weight_the_converter_scaled_by_a_negative_constant(monkeypatch, tmp_path, eight):
    # A negative constant (an Euler step) is written back as GPTQ's integers negated under the
    # constant's size; integers holding -8, which has no negation on four bits, are left off
    # the grid, which the int4 check does not pass.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    q, s, _ = _on_grid(np, core, 2)
    if not eight:
        q, _ = core.make_recoverable(np.clip(q, -7, 7).astype(np.int8), s)
    v = core.dequantize(q, s)
    assert bool((core.readback(v)[0] == -8).any()) is eight
    values = (v * np.float32(-0.1)).astype(np.float32)
    tensors, ops, _ = _float_layout(np, {"scaled": values})
    buffers = {10: _Buf(offset=8, size=values.nbytes)}
    graph = tmp_path / "gptq.tflite"
    graph.write_bytes(b"\0" * 8 + values.tobytes())
    _fake_file(monkeypatch, tensors, ops, buffers)
    grid = {"m.b": v}
    done = ns["rescale_off_grid"](np, core, str(graph), grid, 32)
    after = np.frombuffer(graph.read_bytes(), np.float32, values.size, 8).reshape(v.shape)
    if eight:
        assert done == [] and np.array_equal(after, values) and len(grid) == 1
        return
    (one,) = done
    assert one["weight"] == "m.b" and one["factor"] == pytest.approx(-0.1, rel=1e-4)
    rq, rs = core.readback(after)
    assert np.array_equal(core.dequantize(rq, rs), after)
    assert np.array_equal(rq, -core.readback(v)[0])
    assert any(np.array_equal(g, after) for g in grid.values()) and len(grid) == 2


def test_a_channelwise_weight_with_a_negative_folded_constant_is_matched_by_its_negation(
    monkeypatch, tmp_path
):
    # The L4 tuned SmolVLA file (2026-12-31): model.action_out_proj (32 x 720, channelwise)
    # holds the Euler step dt = -0.1 the converter folded in; the quantizer keeps its scales
    # positive, so the file holds GPTQ's integers negated under 0.1 times its scales. It was
    # unmatched, and its grid weight filed as not in the graph.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    w, h = _rows_case(np, 32, 720, seed=3)
    q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    tuned = core.dequantize_rows(q, s)
    grid = {"model.action_out_proj": tuned}
    folded_values = (tuned * np.float32(-0.1)).astype(np.float32)
    # The GPTQ float file: the constant is found, bound to its graph and tensor.
    tensors, ops, buffers = _float_layout(np, {"arith.constant2": folded_values})
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    (m,) = off["multiples"]
    assert (m["weight"], m["subgraph"]) == ("model.action_out_proj", 0)
    assert m["tensor"] == "arith.constant2"
    assert m["factor"] == pytest.approx(-0.1, rel=1e-5)
    # The int4 file, as the quantizer's min-max writes the folded weight.
    fq, fs = core.minmax_rows(folded_values)
    assert np.array_equal(fq, -q)
    layout = _rows_layout(np, [(fq, fs, 0)])
    layout[0][1] = _T("arith.constant2", I4, [32, 720], 10, _RowQuant(fs, 0))
    # Its op keeps the float file's scope.
    layout[0].append(_T("arith.constant2;out", F32, [1, 32], 0))
    layout[1][0].output = len(layout[0]) - 1
    _fake_file(monkeypatch, *layout)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    assert got["unmatched"] == [] and got["absent"] == [] and got["not_int4_block32"] == []
    (scaled,) = got["channelwise"]["scaled"]
    assert scaled["weight"] == "model.action_out_proj"
    assert scaled["factor"] == pytest.approx(-0.1, rel=1e-5)
    from litetune import int4_gptq

    assert int4_gptq.judge(got).passed
    # A free sign is no match: without the constant on record, or with it bound to another
    # tensor, the negated integers are unmatched.
    for factors in ({}, {(0, "other"): {"model.action_out_proj": [-0.1]}}):
        again = ns["grid_check"](np, core, str(graph), grid, 32, (), factors)
        assert [u["tensor"] for u in again["unmatched"]] == ["arith.constant2"]
        assert again["absent"] == ["model.action_out_proj"]
    # And a grid weight a constant times which the float file holds is not "not in the graph".
    split = ns["absent_explained"](["model.action_out_proj"], off)
    assert split["not_in_graph"] == [] and split["unexplained"] == ["model.action_out_proj"]


def _folded_pair(np, core):
    """Two GPTQ weights of SmolVLA's action projection shape (32 x 720, channelwise)."""
    grid = {}
    for name, seed in (("model.action_out_proj", 3), ("model.other_proj", 4)):
        w, h = _rows_case(np, 32, 720, seed=seed)
        q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
        grid[name] = core.dequantize_rows(q, s)
    return grid


def _float_named(np, weights: list[tuple[str, Any]]):
    """`_float_layout` whose weight names may repeat: (name, float32 array) in order."""
    tensors, ops, buffers = _float_layout(np, {f"w{i}": v for i, (_, v) in enumerate(weights)})
    for i, (name, _) in enumerate(weights):
        tensors[1 + 2 * i].name = name
    return tensors, ops, buffers


def _int4_named(np, core, weights: list[tuple[str, Any]]):
    """An int4 file as the quantizer's min-max writes each float weight, channelwise, under the
    given (possibly repeated) names."""
    tensors, ops, buffers = _rows_layout(np, [(*core.minmax_rows(v), 0) for _, v in weights])
    for i, (name, _) in enumerate(weights):
        tensors[1 + i].name = name
        # Each op's output named as `_float_named`'s, as the quantizer keeps an op's scope.
        tensors.append(_T(f"w{i};out", F32, [1, 32], 0))
        ops[i].output = len(tensors) - 1
    return tensors, ops, buffers


def _account(monkeypatch, tmp_path, np, core, ns, grid, weights):
    tensors, ops, buffers = _float_named(np, weights)
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    return ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)


def _held(monkeypatch, tmp_path, np, core, ns, grid, weights, off):
    _fake_file(monkeypatch, *_int4_named(np, core, weights))
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    return ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))


def test_a_file_that_lost_the_fold_the_float_file_records_is_no_match(monkeypatch, tmp_path):
    # The float file computes -0.1 x action_out_proj, the int4 file holds
    # GPTQ's integers and scales as they are (the Euler step lost). Its factor is 1, which is
    # no match once a constant is on record for that tensor.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    off = _account(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", folded)])
    assert ns["multiples_of"](off) == {
        (0, "arith.constant2"): {"model.action_out_proj": [pytest.approx(-0.1, rel=1e-5)]},
        "consumers": {
            (0, "w0;out"): {
                "tensor": "arith.constant2",
                "factors": {"model.action_out_proj": [pytest.approx(-0.1, rel=1e-5)]},
            }
        },
    }
    got = _held(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", tuned)], off)
    # Its values are GPTQ's own, so by value alone it would pass: the fold on record refuses it.
    assert got["not_int4_block32"] == [
        {"tensor": "arith.constant2", "fold_not_held": [pytest.approx(-0.1, rel=1e-5)]},
        # And its op reads no weight at the fold's factor.
        {"tensor": "arith.constant2", "subgraph": 0, "op": "w0;out", "fold_not_read": True},
    ]
    assert got["channelwise"] == {"by_integers": 0, "scaled": []}
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    # The fold kept: matched at its factor.
    kept = _held(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", folded)], off)
    assert kept["unmatched"] == [] and kept["not_int4_block32"] == []
    assert int4_gptq.judge(kept).passed
    (scaled,) = kept["channelwise"]["scaled"]
    assert scaled["factor"] == pytest.approx(-0.1, rel=1e-5)


def test_a_fold_whose_tensor_the_quantizer_renamed_refuses_the_file(monkeypatch, tmp_path):
    # The float file computes arith.constant2 = -0.1 x action_out_proj; the int4 file holds
    # GPTQ's integers and scales as they are under another name (arith.constant3). No constant
    # is on record for that name, so by value alone it would pass at factor 1 with the Euler
    # step lost: the fold on record is held by no tensor of the file, which refuses it.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    off = _account(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", folded)])
    from litetune import int4_gptq

    lost = _held(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant3", tuned)], off)
    assert lost["not_int4_block32"] == [
        {"tensor": "arith.constant2", "subgraph": 0, "fold_not_found": True},
        {"tensor": "arith.constant2", "subgraph": 0, "op": "w0;out", "fold_not_read": True},
    ]
    # Read by its integers it is GPTQ's weight at 1: only the record refuses it.
    assert lost["channelwise"] == {"by_integers": 1, "scaled": []}
    assert lost["unmatched"] == [] and lost["absent"] == []
    assert not int4_gptq.judge(lost).passed
    # Renamed with the fold kept: still no tensor the record binds the constant to.
    moved = _held(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant3", folded)], off)
    assert {"tensor": "arith.constant2", "subgraph": 0, "fold_not_found": True} in moved[
        "not_int4_block32"
    ]
    assert not int4_gptq.judge(moved).passed


def _shared_fold_files(np, core, second):
    """A float file whose two fully connected ops read one folded weight, arith.constant2 =
    -0.1 x action_out_proj (SmolVLA's Euler steps, unrolled, share it), and an int4 file whose
    first op reads the folded weight under that name and whose second reads `second`, under
    arith.constant3, or the first op's weight too (None): (grid, float layout, int4 layout)."""
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    tensors = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", F32, [32, 720], 10),
        _T("step0;out", F32, [1, 32], 0),
        _T("step1;out", F32, [1, 32], 0),
    ]
    buffers = {10: _Buf(np.ascontiguousarray(folded, np.float32).view(np.uint8).reshape(-1))}
    ops = [_Op(0, [0, 1], output=2), _Op(0, [0, 1], output=3)]
    fq, fs = core.minmax_rows(folded)
    sq, ss = core.minmax_rows(tuned if second is None else second)
    int4 = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", I4, [32, 720], 10, _RowQuant(fs, 0)),
        _T("arith.constant3", I4, [32, 720], 11, _RowQuant(ss, 0)),
        _T("step0;out", F32, [1, 32], 0),
        _T("step1;out", F32, [1, 32], 0),
    ]
    int4_buffers = {10: _Buf(_pack(np, fq)), 11: _Buf(_pack(np, sq))}
    int4_ops = [_Op(0, [0, 1], output=3), _Op(0, [0, 1 if second is None else 2], output=4)]
    return grid, (tensors, ops, buffers), (int4, int4_ops, int4_buffers)


def test_a_shared_folded_weight_one_of_whose_readers_lost_the_fold_refuses_the_file(
    monkeypatch, tmp_path
):
    # Both ops of the float file read -0.1 x action_out_proj. The int4 file keeps the fold for
    # the first and gives the second GPTQ's weight as it is, under another name: read at 1 it is
    # GPTQ's weight, a duplicate of the first, and that op has lost its Euler step. Every op
    # that read the folded weight must read it folded.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    from litetune import int4_gptq

    grid0 = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid0["model.action_out_proj"]
    grid, float_layout, int4_layout = _shared_fold_files(np, core, tuned)
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, *float_layout)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, *int4_layout)
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    assert {
        "tensor": "arith.constant2",
        "subgraph": 0,
        "op": "step1;out",
        "fold_not_read": True,
    } in got["not_int4_block32"]
    assert not int4_gptq.judge(got).passed
    # Each reader of the folded weight is on record, by its op.
    assert sorted(m["op"] for m in off["multiples"]) == ["step0;out", "step1;out"]
    # Both readers on the folded weight, as the float file has them: passes.
    grid, float_layout, int4_layout = _shared_fold_files(np, core, None)
    _fake_file(monkeypatch, *int4_layout)
    ok = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    assert ok["not_int4_block32"] == [] and ok["unmatched"] == []
    assert int4_gptq.judge(ok).passed
    # The second reader on a tensor of its own over the folded weight's integers and scales
    # (one buffer): it reads what the first does, the fold with it.
    grid, float_layout, int4_layout = _shared_fold_files(np, core, None)
    tensors, int4_ops, buffers = int4_layout
    tensors[2] = _T("arith.constant2_1", I4, [32, 720], 10, tensors[1].q)
    int4_ops[1].inputs = [0, 2]
    _fake_file(monkeypatch, tensors, int4_ops, buffers)
    same = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    assert same["not_int4_block32"] == [] and same["readings_differ"] == []
    assert int4_gptq.judge(same).passed


def test_a_fold_on_a_name_two_float_weights_carry_refuses_the_file_whatever_the_int4_names(
    monkeypatch, tmp_path
):
    # The constant was folded into one of two float weights of one name: it binds to neither,
    # so the int4 file is refused even when its tensors are renamed out of the way.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = _folded_pair(np, core)
    folded = (grid["model.action_out_proj"] * np.float32(-0.1)).astype(np.float32)
    plain = grid["model.other_proj"]
    off = _account(
        monkeypatch,
        tmp_path,
        np,
        core,
        ns,
        grid,
        [("arith.constant2", folded), ("arith.constant2", plain)],
    )
    written = [("arith.constant3", grid["model.action_out_proj"]), ("arith.constant4", plain)]
    got = _held(monkeypatch, tmp_path, np, core, ns, grid, written, off)
    assert {"tensor": "arith.constant2", "subgraph": 0, "fold_not_bound": True} in got[
        "not_int4_block32"
    ]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    # Two float weights of one name with no constant folded into either bind nothing either
    # way, and refuse nothing by themselves.
    off = _account(
        monkeypatch,
        tmp_path,
        np,
        core,
        ns,
        grid,
        [("arith.constant2", grid["model.action_out_proj"]), ("arith.constant2", plain)],
    )
    ok = _held(monkeypatch, tmp_path, np, core, ns, grid, written, off)
    assert ok["not_int4_block32"] == [] and ok["unmatched"] == []
    assert int4_gptq.judge(ok).passed


@pytest.mark.parametrize("written", [-0.2, 0.1])
def test_a_file_holding_another_factor_than_the_recorded_fold_is_no_match(
    monkeypatch, tmp_path, written
):
    # Recorded -0.1; the file holds GPTQ's integers under twice the step, or with its sign lost.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    off = _account(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", folded)])
    wrong = (tuned * np.float32(written)).astype(np.float32)
    got = _held(monkeypatch, tmp_path, np, core, ns, grid, [("arith.constant2", wrong)], off)
    assert got["not_int4_block32"] == [
        {"tensor": "arith.constant2", "fold_not_held": [pytest.approx(-0.1, rel=1e-5)]},
        # And its op reads no weight at the fold's factor.
        {"tensor": "arith.constant2", "subgraph": 0, "op": "w0;out", "fold_not_read": True},
    ]
    assert got["channelwise"]["scaled"] == []
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def test_an_op_that_read_the_weight_unfolded_and_reads_the_fold_in_int4_is_refused(
    monkeypatch, tmp_path
):
    # The float file: w0 reads GPTQ's weight as written, w1 reads -0.1 x it. The int4 file: both
    # ops read the folded tensor, so w0 computes what the float file did not. The recorded
    # consumer, w1, is as it should be; w0 is no consumer of the fold and must not read it.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    tensors = [
        _T("x", F32, [1, 720], 0),
        _T("plain", F32, [32, 720], 10),
        _T("arith.constant2", F32, [32, 720], 11),
        _T("w0;out", F32, [1, 32], 0),
        _T("w1;out", F32, [1, 32], 0),
    ]
    buffers = {
        10: _Buf(np.ascontiguousarray(tuned, np.float32).view(np.uint8).reshape(-1)),
        11: _Buf(np.ascontiguousarray(folded, np.float32).view(np.uint8).reshape(-1)),
    }
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, tensors, [_Op(0, [0, 1], output=3), _Op(0, [0, 2], output=4)], buffers)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    assert sorted(ns["multiples_of"](off)["consumers"]) == [(0, "w1;out")]
    q, scales = core.minmax_rows(folded)
    q_plain, scales_plain = core.minmax_rows(tuned)
    int4 = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", I4, [32, 720], 10, _RowQuant(scales, 0)),
        _T("w0;out", F32, [1, 32], 0),
        _T("w1;out", F32, [1, 32], 0),
        _T("plain", I4, [32, 720], 12, _RowQuant(scales_plain, 0)),
    ]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")

    def check(reads):
        ops = [_Op(0, [0, i], output=2 + k) for k, i in enumerate(reads)]
        _fake_file(monkeypatch, int4, ops, {10: _Buf(_pack(np, q)), 12: _Buf(_pack(np, q_plain))})
        return ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))

    from litetune import int4_gptq

    got = check([1, 1])
    assert got["not_int4_block32"] == [
        {"tensor": "arith.constant2", "subgraph": 0, "op": "w0;out", "fold_read_unfolded": True}
    ]
    assert not int4_gptq.judge(got).passed
    # w0 on its own copy as GPTQ wrote it, w1 on the fold: the file the float one describes.
    got = check([4, 1])
    assert got["not_int4_block32"] == []
    assert int4_gptq.judge(got).passed


@pytest.mark.parametrize("repeated", ["both", "int4", "float"])
@pytest.mark.parametrize("reads", [[1, 1], [4, 1]])
def test_an_op_name_two_fully_connected_ops_carry_is_refused_not_picked(
    monkeypatch, tmp_path, repeated, reads
):
    # The float file: one op reads GPTQ's weight as written, the other -0.1 x it. An op is known
    # across the two files by its output's name only, so a name two fully connected ops of one
    # graph carry, in either file, says nothing of which of them read the fold: with both int4
    # ops on the folded tensor ([1, 1]) one computes what the float file did not, and even the
    # right file ([4, 1]) cannot be told from it. Refused either way, not matched to one of them.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    float_names = ["w;out", "w;out"] if repeated in ("both", "float") else ["w0;out", "w1;out"]
    int4_names = {
        "both": ["w;out", "w;out"],
        "int4": ["w1;out", "w1;out"],
        "float": ["w0;out", "w1;out"],
    }[repeated]
    tensors = [
        _T("x", F32, [1, 720], 0),
        _T("plain", F32, [32, 720], 10),
        _T("arith.constant2", F32, [32, 720], 11),
        _T(float_names[0], F32, [1, 32], 0),
        _T(float_names[1], F32, [1, 32], 0),
    ]
    buffers = {
        10: _Buf(np.ascontiguousarray(tuned, np.float32).view(np.uint8).reshape(-1)),
        11: _Buf(np.ascontiguousarray(folded, np.float32).view(np.uint8).reshape(-1)),
    }
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, tensors, [_Op(0, [0, 1], output=3), _Op(0, [0, 2], output=4)], buffers)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    q, scales = core.minmax_rows(folded)
    q_plain, scales_plain = core.minmax_rows(tuned)
    int4 = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", I4, [32, 720], 10, _RowQuant(scales, 0)),
        _T(int4_names[0], F32, [1, 32], 0),
        _T(int4_names[1], F32, [1, 32], 0),
        _T("plain", I4, [32, 720], 12, _RowQuant(scales_plain, 0)),
    ]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    ops = [_Op(0, [0, i], output=2 + k) for k, i in enumerate(reads)]
    _fake_file(monkeypatch, int4, ops, {10: _Buf(_pack(np, q)), 12: _Buf(_pack(np, q_plain))})
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    name = "w1;out" if repeated == "int4" else "w;out"
    assert {"subgraph": 0, "op": name, "op_name_not_unique": True} in got["not_int4_block32"]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def test_a_repeated_op_name_one_of_whose_ops_reads_the_fold_is_refused(monkeypatch, tmp_path):
    # The float file: w0 reads GPTQ's weight as written, w1 -0.1 x it. The int4 file holds w1 as
    # it should, and two ops named w0, the first on GPTQ's weight, the second on the fold: no
    # consumer of the fold by name, and its first op reads it as written, yet one op of that
    # name computes what the float file did not.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    tensors = [
        _T("x", F32, [1, 720], 0),
        _T("plain", F32, [32, 720], 10),
        _T("arith.constant2", F32, [32, 720], 11),
        _T("w0;out", F32, [1, 32], 0),
        _T("w1;out", F32, [1, 32], 0),
    ]
    buffers = {
        10: _Buf(np.ascontiguousarray(tuned, np.float32).view(np.uint8).reshape(-1)),
        11: _Buf(np.ascontiguousarray(folded, np.float32).view(np.uint8).reshape(-1)),
    }
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    _fake_file(monkeypatch, tensors, [_Op(0, [0, 1], output=3), _Op(0, [0, 2], output=4)], buffers)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    q, scales = core.minmax_rows(folded)
    q_plain, scales_plain = core.minmax_rows(tuned)
    int4 = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", I4, [32, 720], 10, _RowQuant(scales, 0)),
        _T("w0;out", F32, [1, 32], 0),
        _T("w0;out", F32, [1, 32], 0),
        _T("plain", I4, [32, 720], 12, _RowQuant(scales_plain, 0)),
        _T("w1;out", F32, [1, 32], 0),
    ]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    ops = [_Op(0, [0, 4], output=2), _Op(0, [0, 1], output=3), _Op(0, [0, 1], output=5)]
    _fake_file(monkeypatch, int4, ops, {10: _Buf(_pack(np, q)), 12: _Buf(_pack(np, q_plain))})
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    assert got["not_int4_block32"] == [{"subgraph": 0, "op": "w0;out", "op_name_not_unique": True}]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def _two_graph_files(np, core, tmp_path, monkeypatch, second):
    """A float file and its int4 file of two graphs over one tensor table: graph 0 an op `out`
    on a weight off the grid (which the int4 rule rounds), graph 1 an op also named `out` and
    an op `copy`, both on GPTQ's weight (two tensors of its values). `second` is what graph 1's
    `out` holds in int4: GPTQ's integers, or corrupted ones. The float file's off-grid account,
    and the int4 file in place for `grid_check`."""
    a = _on_grid(np, core, 1)
    rng = np.random.default_rng(7)
    rough = rng.normal(size=(4, 64)).astype(np.float32)
    floats = [
        _T("x", F32, [1, 64], 0),
        _T("rough", F32, [4, 64], 20),
        _T("gptq", F32, [4, 64], 21),
        _T("gptq_copy", F32, [4, 64], 22),
        _T("out", F32, [1, 4], 0),
        _T("copy", F32, [1, 4], 0),
    ]
    raw_of = {20: rough, 21: a[2], 22: a[2]}
    buffers = {
        b: _Buf(np.ascontiguousarray(v, np.float32).view(np.uint8).reshape(-1))
        for b, v in raw_of.items()
    }
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    float_graphs = [[_Op(0, [0, 1], 4)], [_Op(0, [0, 2], 4), _Op(0, [0, 3], 5)]]
    _fake_file(monkeypatch, floats, [], buffers, graphs=float_graphs)
    grid = {"m.a": a[2]}
    off = _script()["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    q_rough, s_rough = core.rtn(rough)
    held = a[0].copy()
    if second == "corrupted":
        held[0, 0] = held[0, 0] + 1 if held[0, 0] < 7 else held[0, 0] - 1
    tensors, _, int4_buffers, raw = _layout(np, core, [(q_rough, s_rough), (held, a[1]), a[:2]])
    tensors += [_T("out", F32, [1, 4], 0), _T("copy", F32, [1, 4], 0)]
    out, copy = len(tensors) - 2, len(tensors) - 1
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    int4_graphs = [[_Op(0, [0, 1], out)], [_Op(0, [0, 3], out), _Op(0, [0, 5], copy)]]
    _fake_file(monkeypatch, tensors, [], int4_buffers, graphs=int4_graphs)
    return grid, off, graph


@pytest.mark.parametrize("second", ["corrupted", "gptq"])
def test_an_op_name_two_graphs_carry_is_rounded_only_in_the_graph_it_was_off_the_grid(
    monkeypatch, tmp_path, second
):
    # Graph 0's `out` read a weight off the grid, which the int4 rule rounds and the check counts
    # rather than compares. Graph 1's `out` is another op: it is compared as any other, so a
    # corrupted weight there is refused even with a right copy of GPTQ's weight beside it, and
    # GPTQ's own passes, the name repeating between graphs being no ambiguity.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid, off, graph = _two_graph_files(np, core, tmp_path, monkeypatch, second)
    assert off["rounded"] == [[0, "out"]] and off["ops"] == ["out"]
    got = ns["grid_check"](np, core, str(graph), grid, 32, off["rounded"], ns["multiples_of"](off))
    from litetune import int4_gptq

    assert got["rounded_off_grid"] == 1 and got["not_int4_block32"] == []
    assert int4_gptq.judge(got).passed is (second == "gptq")


@pytest.mark.parametrize("second", ["plain", "folded"])
def test_a_fold_consumer_name_two_graphs_carry_is_held_in_its_own_graph_only(
    monkeypatch, tmp_path, second
):
    # Graph 0's op `w` read -0.1 x GPTQ's weight in the float file, graph 1's op `w` GPTQ's
    # weight as written. The fold, its consumer and the ops' readings are each known by graph
    # and name: graph 1's `w` on GPTQ's weight passes, on the folded tensor it is refused.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = {"model.action_out_proj": _folded_pair(np, core)["model.action_out_proj"]}
    tuned = grid["model.action_out_proj"]
    folded = (tuned * np.float32(-0.1)).astype(np.float32)
    tensors = [
        _T("x", F32, [1, 720], 0),
        _T("plain", F32, [32, 720], 10),
        _T("arith.constant2", F32, [32, 720], 11),
        _T("w", F32, [1, 32], 0),
    ]
    buffers = {
        10: _Buf(np.ascontiguousarray(tuned, np.float32).view(np.uint8).reshape(-1)),
        11: _Buf(np.ascontiguousarray(folded, np.float32).view(np.uint8).reshape(-1)),
    }
    float_file = tmp_path / "gptq.tflite"
    float_file.write_bytes(b"")
    float_graphs = [[_Op(0, [0, 2], output=3)], [_Op(0, [0, 1], output=3)]]
    _fake_file(monkeypatch, tensors, [], buffers, graphs=float_graphs)
    off = ns["off_grid_fully_connected"](np, core, str(float_file), grid, 32)
    assert sorted(ns["multiples_of"](off)["consumers"]) == [(0, "w")]
    q, scales = core.minmax_rows(folded)
    q_plain, scales_plain = core.minmax_rows(tuned)
    int4 = [
        _T("x", F32, [1, 720], 0),
        _T("arith.constant2", I4, [32, 720], 10, _RowQuant(scales, 0)),
        _T("w", F32, [1, 32], 0),
        _T("plain", I4, [32, 720], 12, _RowQuant(scales_plain, 0)),
    ]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    reads = 3 if second == "plain" else 1
    int4_graphs = [[_Op(0, [0, 1], output=2)], [_Op(0, [0, reads], output=2)]]
    int4_buffers = {10: _Buf(_pack(np, q)), 12: _Buf(_pack(np, q_plain))}
    _fake_file(monkeypatch, int4, [], int4_buffers, graphs=int4_graphs)
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), ns["multiples_of"](off))
    from litetune import int4_gptq

    if second == "plain":
        assert got["not_int4_block32"] == [] and int4_gptq.judge(got).passed
    else:
        # No fold is on record for graph 1's tensor of that name: read at 1, it is no weight
        # GPTQ wrote.
        assert [u["tensor"] for u in got["unmatched"]] == ["arith.constant2"]
        assert not int4_gptq.judge(got).passed


def test_a_marked_op_name_is_marked_in_every_graph_as_the_rule_selects_it(monkeypatch, tmp_path):
    # The vanishing-weight marks are the names the int4 rule's regex selects, in every graph:
    # an op of a marked name in another graph is held to the same rule (int4 channelwise).
    ns = _script()
    tensors = [
        _T("x", F32, [1, 64], 1),
        _T("small", F32, [64, 64], 2),
        _T("other", F32, [32, 64], 3),
        _T("w;out", F32, [1, 64], 4),
    ]
    buffers = {1: _Buf(), 2: _Buf(b"\0" * 8), 3: _Buf(b"\0" * 8), 4: _Buf()}
    graph = tmp_path / "vision.tflite"
    graph.write_bytes(b"\0" * 128)
    graphs = [[_Op(0, [0, 1], 3)], [_Op(0, [0, 2], 3)]]
    _fake_file(monkeypatch, tensors, [], buffers, codes=[FC], graphs=graphs)
    rows = ns["weight_audit"](str(graph), 32, {"w;out"})
    assert rows == [["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, True, 2]]


def test_a_rounded_op_is_recorded_in_the_graph_the_float_file_has_it_in(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a = _on_grid(np, core, 1)
    rough = np.random.default_rng(7).normal(size=(4, 64)).astype(np.float32)
    tensors = [
        _T("x", F32, [1, 64], 0),
        _T("gptq", F32, [4, 64], 20),
        _T("rough", F32, [4, 64], 21),
        _T("out", F32, [1, 4], 0),
    ]
    buffers = {
        b: _Buf(np.ascontiguousarray(v, np.float32).view(np.uint8).reshape(-1))
        for b, v in {20: a[2], 21: rough}.items()
    }
    (tmp_path / "g").write_bytes(b"")
    graphs = [[_Op(0, [0, 1], 3)], [_Op(0, [0, 2], 3)]]
    _fake_file(monkeypatch, tensors, [], buffers, graphs=graphs)
    off = ns["off_grid_fully_connected"](np, core, str(tmp_path / "g"), {"m.a": a[2]}, 32)
    # The rule's regex selects the name in every graph; the check rounds graph 1's op only.
    assert off["rounded"] == [[1, "out"]] and off["ops"] == ["out"]


def test_a_rounded_op_given_by_its_name_alone_is_refused():
    # A bare name would count an op of that name in every graph as rounded.
    ns = _script()
    assert ns["rounded_at"]([[1, "out"], (0, "in")]) == {(1, "out"), (0, "in")}
    for bad in (["out"], [("out",)], [(0, "out", 1)]):
        with pytest.raises(TypeError, match="a rounded op is"):
            ns["rounded_at"](bad)


def test_a_rounded_op_name_two_ops_carry_is_refused_not_counted(monkeypatch, tmp_path):
    # The int4 rule rounds the ops the float file names off the grid, and the check counts them
    # rather than compare them. A second op of that name reads a weight no rule rounded: counting
    # it too would let a wrong weight through, so the name refuses the file.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b, c = _on_grid(np, core, 1), _on_grid(np, core, 2), _on_grid(np, core, 3)
    off = b[0].copy()
    off[0, 0] = off[0, 0] + 1 if off[0, 0] < 7 else off[0, 0] - 1
    tensors, ops, buffers, raw = _layout(np, core, [a[:2], (off, b[1]), c[:2]])
    tensors.append(_T("rounded;out", F32, [1, 4], 0))
    ops[1] = _Op(0, ops[1].inputs, output=len(tensors) - 1)
    ops[2] = _Op(0, ops[2].inputs, output=len(tensors) - 1)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(raw)
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32, [(0, "rounded;out")])
    assert {"subgraph": 0, "op": "rounded;out", "op_name_not_unique": True} in got[
        "not_int4_block32"
    ]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


@pytest.mark.parametrize("repeated", ["float", "int4"])
def test_a_channelwise_weight_whose_name_is_not_unique_is_not_matched(
    monkeypatch, tmp_path, repeated
):
    # The constant is bound by tensor name; a name two weights of one graph carry, in the float
    # file or the int4 one, binds it to neither. Here the folded projection's evidence would
    # otherwise cover a second weight of that name too (int4), or the int4 file's one tensor of
    # that name could be either float weight (float).
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid = _folded_pair(np, core)
    folded = (grid["model.action_out_proj"] * np.float32(-0.1)).astype(np.float32)
    plain = grid["model.other_proj"]
    second = "arith.constant2" if repeated == "float" else "arith.constant7"
    off = _account(
        monkeypatch,
        tmp_path,
        np,
        core,
        ns,
        grid,
        [("arith.constant2", folded), (second, plain)],
    )
    written = [
        ("arith.constant2", folded),
        ("arith.constant7" if repeated == "float" else "arith.constant2", plain),
    ]
    got = _held(monkeypatch, tmp_path, np, core, ns, grid, written, off)
    unbound = {"tensor": "arith.constant2", "subgraph": 0, "fold_not_bound": True}
    # The float file's reader of the fold reads no weight matched at it either.
    read = {"tensor": "arith.constant2", "subgraph": 0, "op": "w0;out", "fold_not_read": True}
    assert got["not_int4_block32"] == [{"tensor": "arith.constant2", "name_not_unique": True}] + (
        [unbound, read] if repeated == "float" else [read]
    )
    assert got["channelwise"]["scaled"] == []
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    if repeated == "float":
        assert off["ambiguous"] == [{"subgraph": 0, "tensor": "arith.constant2"}]
        assert ns["multiples_of"](off)[(0, "arith.constant2")] is None
    else:
        assert off["ambiguous"] == []
    # Unique names on both sides: both matched, the fold at its factor.
    off = _account(
        monkeypatch,
        tmp_path,
        np,
        core,
        ns,
        grid,
        [("arith.constant2", folded), ("arith.constant7", plain)],
    )
    ok = _held(
        monkeypatch,
        tmp_path,
        np,
        core,
        ns,
        grid,
        [("arith.constant2", folded), ("arith.constant7", plain)],
        off,
    )
    assert ok["unmatched"] == [] and ok["absent"] == [] and ok["not_int4_block32"] == []
    assert int4_gptq.judge(ok).passed


def _joining_policy(torch: Any, drift: float = 0.0) -> Any:
    class Policy:
        def __init__(self) -> None:
            self.sizes: list[int] = []

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            n = batch["x"].shape[0]
            self.sizes.append(n)
            assert len(batch["task"]) == n and noise.shape[0] == n
            return batch["x"] * 2 + noise + (drift if n > 1 else 0.0)

    return Policy()


def test_frames_are_joined_in_batches_each_keeping_its_own_noise():
    torch = pytest.importorskip("torch")
    ns = _script()
    items = [({"x": torch.randn(1, 3), "task": [f"t{i}"]}, torch.randn(1, 3)) for i in range(5)]
    held = list(items)
    got, how = ns["joined_batches"](torch, _joining_policy(torch), held, 2)
    assert held == []  # not held twice
    assert how == "frames joined in batches of at most 2"
    assert [b["x"].shape[0] for b, _ in got] == [2, 2, 1]
    assert [t for b, _ in got for t in b["task"]] == ["t0", "t1", "t2", "t3", "t4"]
    assert torch.equal(torch.cat([n for _, n in got]), torch.cat([n for _, n in items]))
    assert torch.equal(torch.cat([b["x"] for b, _ in got]), torch.cat([b["x"] for b, _ in items]))


@pytest.mark.parametrize("drift", [0.01, float("nan")])
def test_frames_whose_actions_move_when_joined_are_run_one_by_one(drift):
    torch = pytest.importorskip("torch")
    ns = _script()
    items = [({"x": torch.randn(1, 3), "task": ["t"]}, torch.randn(1, 3)) for _ in range(4)]
    got, how = ns["joined_batches"](torch, _joining_policy(torch, drift), items, 4)
    assert got is items and how.startswith("frames run one by one: joined, the actions moved by")


def test_frames_that_cannot_run_joined_are_run_one_by_one():
    torch = pytest.importorskip("torch")
    ns = _script()
    items = [({"x": torch.randn(1, 3), "task": ["t"]}, torch.randn(1, 3)) for _ in range(4)]
    policy = _joining_policy(torch)
    one = policy.predict_action_chunk

    def predict(batch: Any, noise: Any) -> Any:
        if batch["x"].shape[0] > 1:
            raise RuntimeError("not enough memory")
        return one(batch, noise)

    policy.predict_action_chunk = predict
    got, how = ns["joined_batches"](torch, policy, items, 4)
    assert got is items and len(items) == 4 and "raised RuntimeError" in how


def test_frames_without_a_batch_axis_of_one_are_run_one_by_one():
    torch = pytest.importorskip("torch")
    ns = _script()
    items = [({"x": torch.randn(3), "task": ["t"]}, torch.randn(1, 3)) for _ in range(4)]
    got, how = ns["joined_batches"](torch, _joining_policy(torch), items, 4)
    assert got is items and "no batch axis of 1" in how


def test_off_grid_and_build_recipe_apply_the_generated_rules_then_the_off_grid_one(
    monkeypatch, tmp_path
):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    a, b = _on_grid(np, core, 1), _on_grid(np, core, 2)
    connector = np.random.default_rng(3).standard_normal((4, 64)).astype(np.float32) * 30.0
    weights = {
        "gptq_a": a[2],
        "scaled_b": (b[2] * np.float32(0.37)).astype(np.float32),
        "connector": connector,
    }
    tensors, ops, buffers = _float_layout(np, weights)
    graph = tmp_path / "gptq.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    # Every weight off GPTQ's grid is the off-grid rule's: the scaled one and the connector.
    got = ns["off_grid_fully_connected"](np, core, str(graph), {"m.a": a[2], "m.b": b[2]}, 32)
    assert got["ops"] == ["connector;out", "scaled_b;out"] and got["weights"] == 2

    quantized: list[Any] = []
    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]

    def fake_gen(src: str, select: str, block: int) -> dict[str, Any]:
        return {"select": select, "regex": f"^{select};$", "ops": [select]}

    ns["generated_fully_connected"] = fake_gen
    ns["quantize"] = lambda src, out, recipe: quantized.append((src, recipe))
    entry = {
        "generated": [
            {"select": "unaligned", "block": 32, "rule": {"r": "unaligned_int4"}},
            {"select": "single_block", "block": 32, "rule": {"r": "single_int4"}},
        ],
    }
    off = {"select": "off_grid", "regex": "^(?:scaled_b;out);$", "ops": ["scaled_b;out"]}
    ns["build_recipe"]({}, entry, "gptq.tflite", "readback.json", "out", (off, {"r": "octav"}))
    assert quantized[0][1] == [
        {"base": "readback.json"},
        {"r": "unaligned_int4", "regex": "^unaligned;$"},
        {"r": "single_int4", "regex": "^single_block;$"},
        {"r": "octav", "regex": "^(?:scaled_b;out);$"},
    ]


def test_recipe_answer_audits_every_weight_unmarked_and_records_gptqs_account(
    monkeypatch, tmp_path
):
    np = pytest.importorskip("numpy")
    ns = _script()
    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]
    ns["quantize"] = lambda src, out, recipe: Path(out).write_bytes(b"tfl")
    ns["gptq_core"] = lambda: "core"
    ns["parity"] = lambda *a: {"max_abs": 1.0}
    ns["audit"] = lambda out: {}
    seen: dict[str, Any] = {}

    def fake_off(np_: Any, core: Any, path: str, grid: Any, block: int):
        seen["off_path"] = path
        return {
            "select": "off_grid",
            "regex": None,
            "ops": [],
            "rounded": [],
            "weights": 0,
            "tensors": [],
        }

    def fake_weight_audit(out: Any, block: int, marked: Any = None) -> list[Any]:
        seen["marked"] = marked
        return []

    ns["off_grid_fully_connected"] = fake_off
    ns["grid_check"] = lambda *a, **kw: {**BUNDLE_OK, "absent": ["connector", "head"]}
    ns["absent_explained"] = lambda absent, o: {
        "scaled": [],
        "not_in_graph": absent,
        "unexplained": [],
    }
    ns["weight_audit"] = fake_weight_audit
    entry = {
        "out": str(tmp_path / "int4" / "model.tflite"),
        "quantizer": "int4.json",
        "generated": None,
        "weight_block": 32,
        "gptq": {"readback": "readback.json", "off_grid_rule": {"r": "octav"}},
    }
    spec = {"float": "float.tflite", "gptq_float": "gptq.tflite", "seed": 0, "threads": 1}
    got = ns["recipe_answer"](
        spec,
        entry,
        np,
        [],
        [],
        7,
        {
            "method": "gptq",
            "grid": {"m.a": np.zeros((4, 64), np.float32)},
            "rescaled": [{"weight": "connector", "factor": 30.98}],
        },
    )
    assert seen["off_path"] == "gptq.tflite"
    assert seen["marked"] is None
    assert "protected" not in got and "grid" not in got["int4_weights"]
    # A weight in the file under the converter's constant is not called missing from the graph.
    held = got["int4_weights"]["bundle_check"]
    assert held["absent_rescaled"] == ["connector"] and held["absent_not_in_graph"] == ["head"]
    json.dumps(got)


def _int4_audit(weights: list[list[Any]]) -> dict[str, Any]:
    return {
        "tensors_by_dtype": {"FLOAT32": 200, "INT4": 590, "INT8": 2},
        "constants_by_dtype": {"FLOAT32": 100, "INT4": 295, "INT8": 1},
        "constant_bytes_by_dtype": {"FLOAT32": 1000, "INT4": 2000, "INT8": 1000},
        "quantized_constants_by_dtype": {"INT4": 295, "INT8": 1},
        "blockwise_constants_by_dtype": {"INT4": 225},
        "ops": {"FULLY_CONNECTED": 400},
        "operators": 400,
        "subgraphs": 1,
        "file_bytes": 1000,
        "weights": weights,
    }


# A VLA int4 file as the rules write it: the table int8, every linear weight int4, in blocks or
# channelwise. [op, dtype, quantized, blockwise, unaligned, single_block, flattening, count].
INT4_ROWS: list[list[Any]] = [
    ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, 1],
    ["FULLY_CONNECTED", "INT4", True, True, False, False, False, 225],
    ["FULLY_CONNECTED", "INT4", True, False, True, False, False, 64],
    ["FULLY_CONNECTED", "INT4", True, False, True, False, True, 2],
    ["FULLY_CONNECTED", "INT4", True, False, False, True, False, 4],
]


@pytest.mark.parametrize(
    "bad_row, said",
    [
        # The layers 0.13 kept at int8 (aligned, wider than a block), now refused.
        (["FULLY_CONNECTED", "INT8", True, False, False, False, False, 131], "131 FULLY_CONNECTED"),
        # The unaligned and the one-block ones int8 channelwise, as the earlier recipe wrote them.
        (["FULLY_CONNECTED", "INT8", True, False, True, False, False, 64], "(unaligned) are INT8"),
        (["FULLY_CONNECTED", "INT8", True, False, False, True, False, 4], "(single block)"),
        # Left float, in either width.
        (["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, 1], "are FLOAT32"),
        (["FULLY_CONNECTED", "FLOAT16", False, False, True, False, False, 1], "are FLOAT16"),
        # An unaligned weight in blocks it cannot hold.
        (["FULLY_CONNECTED", "INT4", True, True, True, False, False, 64], "blockwise"),
    ],
)
def test_the_int4_audit_fails_any_linear_weight_that_is_not_int4(run, tmp_path, bad_row, said):
    assert vla_litert.audit_verdict("int4", _int4_audit(INT4_ROWS)).outcome is Outcome.PASSED
    check = vla_litert.audit_verdict("int4", _int4_audit([*INT4_ROWS, bad_row]))
    assert check.outcome is Outcome.FAILED, check.detail
    assert said in check.detail

    # And such a file is not published.
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))

    def on_run(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        answer["recipes"]["int4"]["int4_weights"] = _gptq_answer()
        answer["recipes"]["int4"]["dtype_audit"] = _int4_audit([*INT4_ROWS, bad_row])
        run.answer = answer

    run.on_run = on_run
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert _checks(result)["vla litert dtype audit int4"] == "failed"
    assert not (tmp_path / "out" / "int4").exists()


def test_the_int4_table_stays_int8_and_the_rules_are_recorded_in_order(run, tmp_path):
    # The embedding table int4 or float fails: it is int8 channelwise.
    for table in (
        ["EMBEDDING_LOOKUP", "INT4", True, False, False, False, False, 1],
        ["EMBEDDING_LOOKUP", "FLOAT32", False, False, False, False, False, 1],
    ):
        check = vla_litert.audit_verdict("int4", _int4_audit([table, *INT4_ROWS[1:]]))
        assert check.outcome is Outcome.FAILED and "EMBEDDING_LOOKUP" in check.detail
    # Unmarked rows only: a ninth field is not a VLA audit's.
    marked = [[*r[:-1], False, r[-1]] for r in INT4_ROWS]
    assert vla_litert.audit_verdict("int4", _int4_audit(marked)).outcome is Outcome.UNCHECKED
    # recipe_rules: the generated rules, then the off-grid rule last.
    off = {"regex": "^(?:o1);$", "ops": ["o1"], "weights": 1}
    rules = vla_litert.recipe_rules(
        "int4",
        [{"ops": ["u1"], "regex": "^(?:u1);$"}, {"ops": [], "regex": None}],
        readback=True,
        off_grid=off,
    )
    assert rules is not None
    assert rules[-2] == {**vla_litert.UNALIGNED_INT4_RULE, "regex": "^(?:u1);$"}
    assert rules[-1] == {**vla_litert.off_grid_rule(), "regex": "^(?:o1);$"}


# ---------------------------------------------------------------------------
# Sequential group-by-group GPTQ (shared by LiteRT and ONNX)
# ---------------------------------------------------------------------------


def _quantise_in_place(torch: Any, np: Any, core: Any, targets: dict[str, Any]):
    """Test helper: GPTQ a shared-input group in place using core.inverse_factor."""
    seen_groups: list[tuple[list[str], Any]] = []

    def quantise(names: list[str], h: Any) -> None:
        seen_groups.append((list(names), None if h is None else h.copy()))
        hinv = None if h is None or not np.any(np.diag(h)) else core.inverse_factor(h)
        for name in names:
            module = targets[name]
            w = module.weight.detach().to(torch.float32).numpy().copy()
            q, s = core.rtn(w) if hinv is None else core.gptq(w, h, hinv=hinv)
            q, _ = core.make_recoverable(q, s, w)
            module.weight.data.copy_(torch.from_numpy(core.dequantize(q, s)))

    return seen_groups, quantise


def test_sequential_gptq_quantizes_upstream_layer_before_measuring_downstream_hessian():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class Chain(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = torch.nn.Linear(64, 64, bias=False)
            self.k = torch.nn.Linear(64, 64, bias=False)
            self.o = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x: Any) -> Any:
            return self.o(torch.relu(self.q(x) + self.k(x)))

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["x"])

    torch.manual_seed(0)
    m_seq = Chain().eval()
    m_float = Chain().eval()
    m_float.load_state_dict(m_seq.state_dict())
    batches = [{"x": torch.randn(4, 64)} for _ in range(4)]

    # Single-pass float Hessians for comparison.
    float_targets = {"q": m_float.q, "k": m_float.k, "o": m_float.o}
    float_h, _, _ = ns["input_hessians"](
        torch, np, Policy(m_float), float_targets, iter(batches), 0
    )

    # Sequential GPTQ: [q, k] share one input and are quantized before `o` is measured.
    seq_targets = {"q": m_seq.q, "k": m_seq.k, "o": m_seq.o}
    seen_groups, quantise = _quantise_in_place(torch, np, core, seq_targets)
    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, Policy(m_seq), seq_targets, iter(batches), 0, quantise
    )
    assert frames == 4 and counts == {"q": 16, "k": 16, "o": 16}
    assert "sequential" in mode
    assert [g for g, _ in seen_groups] == [["q", "k"], ["o"]]
    # `o`'s Hessian must equal 2/N X_q^T X_q from the QUANTIZED q & k, NOT the float ones.
    with torch.no_grad():
        xq = torch.cat([torch.relu(m_seq.q(b["x"]) + m_seq.k(b["x"])) for b in batches]).double()
    expected_h_o = (2.0 / len(xq)) * (xq.T @ xq).numpy()
    measured_h_o = seen_groups[1][1]
    assert np.allclose(measured_h_o, expected_h_o, atol=1e-5)
    assert not np.allclose(measured_h_o, float_h["o"], atol=1e-3)


def test_sequential_gptq_replays_modulelist_and_falls_back_when_replay_mismatches():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
            self.b = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x: Any, mask: Any = None) -> Any:
            return x + self.b(torch.relu(self.a(x)))

    class Tower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block(), Block()])
            self.head = torch.nn.Linear(64, 64, bias=False)

        def forward(self, imgs: list[Any]) -> Any:
            outs = []
            for img in imgs:
                h = img
                for blk in self.blocks:
                    h = blk(h, mask=None)
                outs.append(h)
            return self.head(outs[0] + outs[1])

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["imgs"])

    torch.manual_seed(1)
    m = Tower().eval()
    batches = [{"imgs": [torch.randn(3, 64), torch.randn(3, 64)]} for _ in range(3)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    seen, quantise = _quantise_in_place(torch, np, core, targets)
    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, Policy(m), targets, iter(batches), 0, quantise
    )
    assert frames == 3 and "blocks" in mode
    # 2 cameras x 3 frames x 3 tokens = 18 rows per vision block; 3 frames x 3 tokens = 9 for head.
    assert counts["blocks.0.a"] == 18 and counts["blocks.2.b"] == 18 and counts["head"] == 9
    assert [g for g, _ in seen] == [
        ["blocks.0.a"],
        ["blocks.0.b"],
        ["blocks.1.a"],
        ["blocks.1.b"],
        ["blocks.2.a"],
        ["blocks.2.b"],
        ["head"],
    ]

    # When an external residual is added between ModuleList children, replay verification fails
    # cleanly and falls back to the general sequential loop.
    class SideChannelTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])

        def forward(self, imgs: list[Any]) -> Any:
            h = self.blocks[0](imgs[0])
            h = h + 10.0 * imgs[1]  # not produced by blocks[0]
            return self.blocks[1](h)

    torch.manual_seed(2)
    m_bad = SideChannelTower().eval()
    bad_targets = {n: mod for n, mod in m_bad.named_modules() if isinstance(mod, torch.nn.Linear)}
    seen_bad, quantise_bad = _quantise_in_place(torch, np, core, bad_targets)
    _, bad_counts, bad_mode = ns["sequential_gptq"](
        torch, np, core, Policy(m_bad), bad_targets, iter(batches), 0, quantise_bad
    )
    assert bad_counts == {
        "blocks.0.a": 9,
        "blocks.0.b": 9,
        "blocks.1.a": 9,
        "blocks.1.b": 9,
    }
    assert "replayed" not in bad_mode or "blocks" not in bad_mode.split("fallback")[0]
    # blocks.1.a must still see blocks.0's quantized output + 10 * imgs[1]!
    with torch.no_grad():
        x1 = torch.cat([m_bad.blocks[0](b["imgs"][0]) + 10.0 * b["imgs"][1] for b in batches])
    expected = (2.0 / len(x1)) * (x1.double().T @ x1.double()).numpy()
    assert np.allclose(seen_bad[2][1], expected, atol=1e-5)


def test_sequential_gptq_replayed_modulelist_hessians_hold_every_camera():
    # A vision list run once a camera with a target after each camera's run (SmolVLA's encoder
    # and connector): every layer's Hessian is over both cameras' rows, the replayed list's as
    # the connector's, each from the layers before it as quantized.
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
            self.b = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x: Any) -> Any:
            return x + self.b(torch.relu(self.a(x)))

    class Tower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.proj = torch.nn.Linear(64, 64, bias=False)
            self.head = torch.nn.Linear(64, 64, bias=False)

        def encode(self, img: Any) -> Any:
            h = img
            for blk in self.blocks:
                h = blk(h)
            return h

        def forward(self, imgs: list[Any]) -> Any:
            return self.head(sum(self.proj(self.encode(img)) for img in imgs))

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["imgs"])

    def hessian(rows: list[Any]) -> Any:
        x = torch.cat(rows).double()
        return (2.0 / len(x)) * (x.T @ x).numpy()

    torch.manual_seed(3)
    m = Tower().eval()
    # The two cameras differ: the second is shifted and scaled, so one camera's Hessian is not
    # the pair's.
    batches = [{"imgs": [torch.randn(3, 64), 3.0 * torch.randn(3, 64) + 1.0]} for _ in range(3)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    seen, quantise = _quantise_in_place(torch, np, core, targets)
    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, Policy(m), targets, iter(batches), 0, quantise
    )
    assert frames == 3 and "replayed ModuleList(s): blocks" in mode
    # 2 cameras x 3 frames x 3 tokens = 18 rows for each layer run once a camera.
    assert counts == {
        "blocks.0.a": 18,
        "blocks.0.b": 18,
        "blocks.1.a": 18,
        "blocks.1.b": 18,
        "proj": 18,
        "head": 9,
    }
    h = {g[0]: hm for g, hm in seen}
    imgs = [img for b in batches for img in b["imgs"]]
    assert np.allclose(h["blocks.0.a"], hessian(imgs), atol=1e-5)
    with torch.no_grad():
        after0 = [m.blocks[0](img) for img in imgs]
        assert np.allclose(h["blocks.1.a"], hessian(after0), atol=1e-4)
        assert np.allclose(h["proj"], hessian([m.encode(img) for img in imgs]), atol=1e-4)
    first = [b["imgs"][0] for b in batches]
    assert not np.allclose(h["blocks.0.a"], hessian(first), atol=1e-2)


def _camera_tower(torch: Any) -> tuple[Any, Any]:
    """A vision list run once a camera, a connector after each camera's run and a head (SmolVLA's
    encoder, connector and the rest), and a policy over it."""

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
            self.b = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x: Any) -> Any:
            return x + self.b(torch.relu(self.a(x)))

    class Tower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.proj = torch.nn.Linear(64, 64, bias=False)
            self.head = torch.nn.Linear(64, 64, bias=False)

        def forward(self, imgs: list[Any]) -> Any:
            out = 0
            for img in imgs:
                h = img
                for blk in self.blocks:
                    h = blk(h)
                out = out + self.proj(h)
            return self.head(out)

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["imgs"])

    return Tower, Policy


@pytest.mark.parametrize("cameras", [(1, 2), (2, 1)])
def test_sequential_gptq_replayed_modulelist_takes_every_camera_whatever_frame_0_holds(cameras):
    # lerobot's SmolVLA embeds the cameras a frame holds (`prepare_images`: the image features
    # present, then padding up to `empty_cameras`), so the count is not fixed by the policy:
    # frames of one and two cameras, in either order, give every layer all three cameras' rows.
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    tower, policy = _camera_tower(torch)
    torch.manual_seed(5)
    m = tower().eval()
    batches = [{"imgs": [torch.randn(3, 64) + i for i in range(n)]} for n in cameras]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    seen, quantise = _quantise_in_place(torch, np, core, targets)
    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, policy(m), targets, iter(batches), 0, quantise
    )
    assert frames == 2 and "replayed ModuleList(s): blocks" in mode
    # 3 cameras x 3 tokens for each layer run once a camera; 2 frames x 3 tokens for the head.
    assert counts == {
        "blocks.0.a": 9,
        "blocks.0.b": 9,
        "blocks.1.a": 9,
        "blocks.1.b": 9,
        "proj": 9,
        "head": 6,
    }
    imgs = torch.cat([img for b in batches for img in b["imgs"]]).double()
    h = {g[0]: hm for g, hm in seen}
    assert np.allclose(h["blocks.0.a"], (2.0 / len(imgs)) * (imgs.T @ imgs).numpy(), atol=1e-5)


def test_sequential_gptq_with_fixed_calls_refuses_a_frame_running_the_list_another_count():
    # A graph whose calls a frame are fixed (`after_last_call`: π0.5's and GR00T's) stops each
    # frame once the list has run as often as on frame 0; a frame that runs it fewer times is
    # refused, as a group reading fewer inputs is, and so is one that runs it more times.
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    tower, policy = _camera_tower(torch)
    torch.manual_seed(6)
    m = tower().eval()
    batches = [{"imgs": [torch.randn(3, 64) + i for i in range(n)]} for n in (2, 1)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    _, quantise = _quantise_in_place(torch, np, core, targets)
    with pytest.raises(ValueError, match="blocks ran 1 time"):
        ns["sequential_gptq"](
            torch,
            np,
            core,
            policy(m),
            targets,
            iter(batches),
            0,
            quantise,
            after_last_call=True,
        )
    # A frame that runs it more times than frame 0 (the cameras one, then two) is refused too: a
    # frame stopped at frame 0's count would lose the second camera's rows.
    m = tower().eval()
    more = [{"imgs": [torch.randn(3, 64) + i for i in range(n)]} for n in (1, 2)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    _, quantise = _quantise_in_place(torch, np, core, targets)
    with pytest.raises(
        ValueError, match="blocks ran 2 time\\(s\\) on frame 1, not the 1 of frame 0"
    ):
        ns["sequential_gptq"](
            torch, np, core, policy(m), targets, iter(more), 0, quantise, after_last_call=True
        )
    # The same count on every frame: taken.
    m = tower().eval()
    same = [{"imgs": [torch.randn(3, 64) + i for i in range(2)]} for _ in range(2)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    _, quantise = _quantise_in_place(torch, np, core, targets)
    _, counts, mode = ns["sequential_gptq"](
        torch, np, core, policy(m), targets, iter(same), 0, quantise, after_last_call=True
    )
    assert "replayed ModuleList(s): blocks" in mode and counts["blocks.1.b"] == 12


def test_sequential_gptq_memoizes_embed_prefix_and_prefix_kv_cache_without_mutation():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class VisionBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x: Any) -> Any:
            return x + torch.relu(self.proj(x))

    class SubLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = torch.nn.Linear(64, 64, bias=False)
            self.o = torch.nn.Linear(64, 64, bias=False)

    class VlmWithExpert(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_layers = torch.nn.ModuleList([SubLayer(), SubLayer()])
            self.expert_layers = torch.nn.ModuleList([SubLayer(), SubLayer()])
            self.call0_count = 0

        def forward(self, prefix: Any = None, suffix: Any = None, past_key_values: Any = None):
            if past_key_values is None:
                self.call0_count += 1
                h = prefix
                cache = {}
                for idx, layer in enumerate(self.text_layers):
                    h = layer.o(torch.relu(layer.q(h)))
                    cache[idx] = {"k": h.clone()}
                return h, cache
            # Mutate the passed cache in place to ensure deep-cloning protects cached copies!
            h = suffix
            for idx, layer in enumerate(self.expert_layers):
                past_key_values[idx]["k"].add_(0.25)
                h = layer.o(torch.relu(layer.q(h + past_key_values[idx]["k"])))
            return h, past_key_values

    class MiniSmolVLA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = torch.nn.ModuleList([VisionBlock(), VisionBlock()])
            self.vlm_with_expert = VlmWithExpert()
            self.ep_count = 0

        def embed_prefix(self, img: Any) -> Any:
            self.ep_count += 1
            h = img
            for blk in self.vision:
                h = blk(h)
            return h

        def sample_actions(self, img: Any, noise: Any) -> Any:
            prefix = self.embed_prefix(img)
            _, kv = self.vlm_with_expert(prefix=prefix, past_key_values=None)
            x = noise
            for _ in range(3):
                v, _ = self.vlm_with_expert(suffix=x, past_key_values=kv)
                x = x + 0.1 * v
            return x

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 64})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model.sample_actions(batch["img"], noise)

    torch.manual_seed(3)
    m = MiniSmolVLA().eval()
    m_plain = MiniSmolVLA().eval()
    m_plain.load_state_dict(m.state_dict())
    batches = [{"img": torch.randn(1, 2, 64)} for _ in range(4)]
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    stage_c_calls = {"before": None}
    _, raw_quantise = _quantise_in_place(torch, np, core, targets)

    def tracking_quantise(names: list[str], h: Any) -> None:
        if stage_c_calls["before"] is None and names[0].startswith("vlm_with_expert.expert_layers"):
            stage_c_calls["before"] = m.vlm_with_expert.call0_count
        raw_quantise(names, h)

    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, Policy(m), targets, iter(batches), 0, tracking_quantise
    )
    assert frames == 4
    assert "embed_prefix" in mode and "vlm_with_expert[0]" in mode
    # Vision & text see 1 call/frame (8 rows); expert sees 3 Euler steps/frame (24 rows).
    assert counts["vision.0.proj"] == 8
    assert counts["vlm_with_expert.text_layers.0.q"] == 8
    assert counts["vlm_with_expert.expert_layers.1.o"] == 24
    # Memoization avoided running embed_prefix on text/expert groups and vlm_with_expert[0] on
    # groups 2..4 of Stage C (0 extra prefix calls after group 1 populated the cache).
    assert m.ep_count < 16
    assert stage_c_calls["before"] is not None
    assert m.vlm_with_expert.call0_count == stage_c_calls["before"]

    # Compare final quantized weights against an identical policy without embed_prefix/vlm names
    # (so no memoization runs): results must match despite in-place KV cache mutation.
    class UnmemoizedPolicy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 64})()

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.inner.sample_actions(batch["img"], noise)

    plain_targets = {
        n: mod for n, mod in m_plain.named_modules() if isinstance(mod, torch.nn.Linear)
    }
    _, plain_quantise = _quantise_in_place(torch, np, core, plain_targets)
    _, _, plain_mode = ns["sequential_gptq"](
        torch, np, core, UnmemoizedPolicy(m_plain), plain_targets, iter(batches), 0, plain_quantise
    )
    assert "memoized" not in plain_mode
    for name in targets:
        assert torch.equal(targets[name].weight, plain_targets[name].weight), name


def test_sequential_gptq_restores_weights_and_wrappers_on_error():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class Two(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
            self.b = torch.nn.Linear(64, 64, bias=False)

        def embed_prefix(self, x: Any) -> Any:
            return torch.relu(self.a(x))

        def forward(self, x: Any) -> Any:
            return self.b(self.embed_prefix(x))

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["x"])

    torch.manual_seed(4)
    m = Two().eval()
    orig_a = m.a.weight.detach().clone()
    orig_b = m.b.weight.detach().clone()
    orig_ep = m.embed_prefix
    targets = {"a": m.a, "b": m.b}
    calls = 0

    def failing_quantise(names: list[str], h: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom on second group")
        m.a.weight.data.zero_()

    with pytest.raises(RuntimeError, match="boom on second group"):
        ns["sequential_gptq"](
            torch,
            np,
            core,
            Policy(m),
            targets,
            iter([{"x": torch.randn(2, 64)}]),
            0,
            failing_quantise,
        )
    assert torch.equal(m.a.weight, orig_a)
    assert torch.equal(m.b.weight, orig_b)
    assert m.embed_prefix == orig_ep


def test_sequential_gptq_handles_tuple_kwarg_modulelist_unreached_and_memo_fallback():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()

    class TupleBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(64, 64, bias=False)

        def forward(self, hidden_states: Any, mask: Any = None) -> tuple[Any]:
            return (hidden_states + torch.relu(self.lin(hidden_states)),)

    class TrickyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = torch.nn.ModuleList([TupleBlock(), TupleBlock()])
            self.tail = torch.nn.Linear(64, 64, bias=False)
            self.dead = torch.nn.Linear(64, 64, bias=False)
            self.nonce = 0

        def embed_prefix(self, x: Any) -> Any:
            # Non-deterministic output forces embed_prefix memoization verification to reject.
            self.nonce += 1
            h = x
            for blk in self.enc:
                (h,) = blk(hidden_states=h, mask=None)
            return h + float(self.nonce) * 0.5

        def forward(self, x: Any) -> Any:
            return self.tail(self.embed_prefix(x))

    class Policy:
        config = type("C", (), {"chunk_size": 2, "max_action_dim": 4})()

        def __init__(self, model: Any) -> None:
            self.model = model

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            return self.model(batch["x"])

    torch.manual_seed(6)
    m = TrickyModel().eval()
    orig_ep = m.embed_prefix
    targets = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)}
    seen, quantise = _quantise_in_place(torch, np, core, targets)
    batches = [{"x": torch.randn(2, 64)} for _ in range(3)]
    frames, counts, mode = ns["sequential_gptq"](
        torch, np, core, Policy(m), targets, iter(batches), 0, quantise
    )
    assert frames == 3
    assert "replayed ModuleList(s): enc" in mode
    assert "embed_prefix memoization verification mismatched" in mode
    assert m.embed_prefix == orig_ep
    assert counts == {"enc.0.lin": 6, "enc.1.lin": 6, "tail": 6, "dead": 0}
    assert seen[-1][0] == ["dead"] and seen[-1][1] is None


# ---------------------------------------------------------------------------
# GPTQ with one scale a row: the channelwise int4 grid
# ---------------------------------------------------------------------------


def _rows_case(np, rows: int, cols: int, seed: int = 0) -> tuple[Any, Any]:
    """A weight with rows of very different magnitudes, a vanishing one first, and the Hessian
    of correlated inputs."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols)).astype(np.float32)
    w *= rng.choice([1e-3, 0.05, 2.0], size=(rows, 1)).astype(np.float32)
    w[0] *= np.float32(1e-12)
    x = rng.standard_normal((4 * cols, cols)).astype(np.float32)
    x[:, 1:] += 0.5 * x[:, :-1]
    return w, 2.0 * (x.T @ x) / len(x)


@pytest.mark.parametrize("cols", [720, 4304, 100, 20, 32, 7])
def test_gptq_rows_writes_integers_the_quantizers_minmax_reads_back_unchanged(cols):
    np = pytest.importorskip("numpy")
    core = _core()
    w, h = _rows_case(np, 6, cols)
    q, s = core.gptq_rows(w, h)
    q, s, _ = core.make_recoverable_rows(q, s, w)
    assert q.dtype == np.int8 and q.min() >= -7 and q.max() <= 7 and s.shape == (6,)
    # The vanishing row: below the quantizer's floor, all 0.
    assert s[0] == 0 and not q[0].any()
    live = s > 0
    assert (np.abs(q[live]).max(axis=1) == 7).all()
    # A bf16 scale: 7 * s and its seventh are exact, so the reading gives back scale and integers.
    assert np.array_equal(core.bf16_round(s), s)
    values = core.dequantize_rows(q, s)
    back_q, back_s = core.minmax_rows(values)
    assert np.array_equal(back_q, q) and np.array_equal(back_s[live], s[live])
    assert np.array_equal(core.dequantize_rows(back_q, back_s), values)
    assert core.readable_rows(q, s).all()
    # The Hessian is used: less weighted error than rounding to nearest on the same grid.
    rq, rs = core.rtn_rows(w, clip=False)
    gptq_err = core.weighted_error(w, values, h)
    rtn_err = core.weighted_error(w, core.dequantize_rows(rq, rs), h)
    assert gptq_err < rtn_err or cols == 7


def test_gptq_rows_matches_the_litert_quantizers_own_minmax_channelwise_int4():
    np = pytest.importorskip("numpy")
    u = pytest.importorskip("litert_quantizer.algorithms.uniform_quantize.uniform_quantize_tensor")
    qtyping = pytest.importorskip("litert_quantizer.qtyping")
    core = _core()
    for cols in (720, 4304, 100):
        w, h = _rows_case(np, 8, cols, seed=cols)
        q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
        values = core.dequantize_rows(q, s)
        zp, scale = u.tensor_zp_scale_from_min_max(
            values.min(axis=1, keepdims=True),
            values.max(axis=1, keepdims=True),
            4,
            True,
            qtyping.QuantGranularity.CHANNELWISE,
        )
        params = qtyping.UniformQuantParams(
            num_bits=4, quantized_dimension=0, scale=scale, zero_point=zp, symmetric=True
        )
        stored = u.uniform_quantize(values, params)
        assert scale.dtype == np.float32
        assert np.array_equal(stored[1:], q[1:])
        assert np.array_equal(stored.astype(np.float32) * scale, values)


def test_a_row_without_a_7_gets_one_and_an_all_zero_row_scale_0():
    np = pytest.importorskip("numpy")
    core = _core()
    q = np.array([[1, -5, 3, 0], [0, 0, 0, 0], [7, -2, 0, 1]], np.int8)
    s = np.array([0.5, 0.25, 0.125], np.float32)
    w = np.array([[0.4, -2.9, 1.6, 0.1], [0, 0, 0, 0], [0.9, -0.2, 0, 0.1]], np.float32)
    assert core.readable_rows(q, s).tolist() == [False, True, True]
    fixed, scales, changed = core.make_recoverable_rows(q, s, w)
    # The element of largest |w| / s, with its sign; the others as they were.
    assert changed == 1 and fixed[0].tolist() == [1, -7, 3, 0]
    assert fixed[1:].tolist() == q[1:].tolist() and scales.tolist() == s.tolist()
    q2 = q.copy()
    q2[1] = 0
    _, scales2, _ = core.make_recoverable_rows(q2, np.array([0.5, 0.0, 0.125], np.float32))
    assert scales2[1] == 0


def test_gptq_one_puts_each_weight_on_the_grid_its_rule_writes():
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    report = {
        "layers_gptq": 0,
        "repaired_blocks": 0,
        "repaired_rows": 0,
        "weighted_error": {"gptq": 0.0, "round_to_nearest": 0.0},
    }
    for cols, blocks in ((64, True), (720, False), (32, False)):
        w, h = _rows_case(np, 4, cols)
        values, rounded = ns["gptq_one"](np, core, w, h, 32, report)
        assert not rounded
        if blocks:
            q, s = core.make_recoverable(*core.gptq(w, h), w)[0], core.gptq(w, h)[1]
            assert np.array_equal(values, core.dequantize(q, s))
        else:
            q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
            assert np.array_equal(values, core.dequantize_rows(q, s))
        none, rounded = ns["gptq_one"](np, core, w, None, 32, report)
        assert rounded
        if not blocks:
            rq, rs, _ = core.make_recoverable_rows(*core.rtn_rows(w), w)
            assert np.array_equal(none, core.dequantize_rows(rq, rs))
    assert report["layers_gptq"] == 3
    assert report["weighted_error"]["gptq"] < report["weighted_error"]["round_to_nearest"]


class _RowQuant:
    """A channelwise tensor's quantization: one scale a row along `dim`."""

    def __init__(self, scales: Any, dim: int = 0) -> None:
        self.scales, self.dim = scales, dim

    def DetailsType(self) -> int:  # noqa: N802
        return 0

    def Details(self) -> None:  # noqa: N802
        return None

    def ScaleLength(self) -> int:  # noqa: N802
        return len(self.scales)

    def ScaleAsNumpy(self) -> Any:  # noqa: N802
        return self.scales

    def QuantizedDimension(self) -> int:  # noqa: N802
        return self.dim


def _rows_layout(np, weights: list[tuple[Any, Any, int]]):
    """FULLY_CONNECTED ops over channelwise int4 weights ((q, row scales, quantized dim))."""
    tensors = [_T("x", F32, [1, 64], 0)]
    buffers: dict[int, _Buf] = {}
    ops = []
    for i, (q, s, dim) in enumerate(weights):
        buffers[10 + i] = _Buf(_pack(np, q))
        tensors.append(_T(f"row{i}", I4, list(q.shape), 10 + i, _RowQuant(s, dim)))
        ops.append(_Op(0, [0, len(tensors) - 1]))
    return tensors, ops, buffers


def test_grid_check_matches_a_channelwise_weight_by_its_integers(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid, written = {}, []
    for i, cols in enumerate((720, 100, 32)):
        w, h = _rows_case(np, 4, cols, seed=i)
        q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
        grid[f"m.r{i}"] = core.dequantize_rows(q, s)
        written.append((q, s))
    (q0, s0), (q1, s1), (q2, s2) = written
    factor = np.float32(1 / np.sqrt(8.0))
    # As written; the converter's constant in r1's row scales (min-max keeps the integers).
    tensors, ops, buffers = _rows_layout(np, [(q0, s0, 0), (q1, (s1 * factor), 0)])
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    folded = {(0, "row1"): {"m.r1": [float(factor)]}}
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), folded)
    assert (got["shipped"], got["equal"]) == (2, 2) and got["unmatched"] == []
    assert got["absent"] == ["m.r2"] and got["by_other_rules"] == {}
    assert got["channelwise"]["by_integers"] == 2
    (scaled,) = got["channelwise"]["scaled"]
    assert scaled["weight"] == "m.r1" and scaled["tensor"] == "row1"
    assert abs(scaled["factor"] - float(factor)) < 1e-6

    # One integer off, or GPTQ's integers under row scales no one factor makes of GPTQ's:
    # unmatched; scales that are not one a row: listed.
    off = q2.copy()
    off[1, 0] = off[1, 0] + 1 if off[1, 0] < 7 else off[1, 0] - 1
    uneven = s0 * np.array([1, 1, 2, 1], np.float32)
    tensors, ops, buffers = _rows_layout(
        np, [(off, s2, 0), (q0, s0[:2], 0), (q1, s1, 1), (q0, uneven, 0)]
    )
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), grid, 32)
    assert [u["tensor"] for u in got["unmatched"]] == ["row0", "row3"]
    assert [b["tensor"] for b in got["not_int4_block32"]] == ["row1", "row2"]
    assert got["channelwise"]["by_integers"] == 0
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def test_a_tuned_channelwise_weight_is_matched_and_not_refused_as_another_layout(
    monkeypatch, tmp_path
):
    # The tuned LiteRT file: a channelwise layer is its GPTQ values times one trained gain a row
    # (`student_layer`, "w"), and the quantizer writes that by min-max. Its integers are GPTQ's,
    # its scales one a row: matched, nothing under `not_int4_block32`.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    grid, written = {}, []
    for i, cols in enumerate((720, 32)):
        w, h = _rows_case(np, 4, cols, seed=10 + i)
        q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
        gain = np.random.default_rng(i).normal(0, 0.05, (4, 1)).astype(np.float32)
        tuned = (core.dequantize_rows(q, s) * (np.float32(1) + gain)).astype(np.float32)
        grid[f"m.t{i}"] = tuned
        written.append((*core.minmax_rows(tuned), 0))
    tensors, ops, buffers = _rows_layout(np, written)
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["grid_check"](np, core, str(graph), grid, 32)
    assert got["not_int4_block32"] == [] and got["unmatched"] == [] and got["absent"] == []
    assert (got["shipped"], got["equal"]) == (2, 2)
    assert got["channelwise"] == {"by_integers": 2, "scaled": []}
    from litetune import int4_gptq

    assert int4_gptq.judge(got).passed


@pytest.mark.parametrize("stored", ["doubled", "zero", "nan", "unfolded"])
def test_a_channelwise_weight_under_scales_no_folded_constant_explains_does_not_match(
    monkeypatch, tmp_path, stored
):
    """GPTQ's integers under row scales twice GPTQ's compute twice its values; zero or
    NaN scales none of them. Only a constant the converter folded into that weight in the float
    file (`factors`) is taken."""
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    w, h = _rows_case(np, 4, 720, seed=0)
    q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    grid = {"m.r0": core.dequantize_rows(q, s)}
    scales = {
        "doubled": s * np.float32(2.0),
        "zero": np.zeros_like(s),
        "nan": np.full_like(s, np.nan),
        "unfolded": s * np.float32(0.5),
    }[stored]
    tensors, ops, buffers = _rows_layout(np, [(q, scales, 0)])
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    # A constant the float file holds for another weight, or another constant, or the right
    # one bound to another tensor or graph, is no evidence.
    folded = {
        (0, "row0"): {"m.other": [2.0], "m.r0": [0.25]},
        (0, "elsewhere"): {"m.r0": [2.0]},
        (1, "row0"): {"m.r0": [2.0]},
    }
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), folded)
    assert got["channelwise"]["by_integers"] == 0
    assert got["absent"] == ["m.r0"]
    if stored in ("zero", "nan"):
        assert [b["tensor"] for b in got["not_int4_block32"] if "fold_not_found" not in b] == [
            "row0"
        ]
    # The constants on record for a tensor the file does not hold refuse it by themselves.
    assert [
        (b["subgraph"], b["tensor"]) for b in got["not_int4_block32"] if "fold_not_found" in b
    ] == [(0, "elsewhere"), (1, "row0")]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    # The same scales with the converter's constant on record are that weight's.
    if stored == "doubled":
        again = ns["grid_check"](np, core, str(graph), grid, 32, (), {(0, "row0"): {"m.r0": [2.0]}})
        assert again["channelwise"]["by_integers"] == 1 and again["absent"] == []


def test_channelwise_tensors_sharing_their_integers_are_each_read(monkeypatch, tmp_path):
    """Two ops whose weights are two tensors over one integer buffer with other row
    scales: the second one's reading is decoded and must equal the first's."""
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    w, h = _rows_case(np, 4, 720, seed=0)
    q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    grid = {"m.r0": core.dequantize_rows(q, s)}
    tensors, ops, buffers = _rows_layout(np, [(q, s, 0), (q, s * np.float32(3.0), 0)])
    # Both descriptors read the first one's buffer.
    tensors[2] = _T("row1", I4, list(q.shape), 10, _RowQuant(s * np.float32(3.0), 0))
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    # Row1's three is a constant folded into it on record, so row1 matches GPTQ's
    # weight times three; its integers still read to other values than row0's, which fails.
    # The old comparison, of the GPTQ weights each matched, found nothing here.
    folded = {(0, "row1"): {"m.r0": [3.0]}}
    got = ns["grid_check"](np, core, str(graph), grid, 32, (), folded)
    assert got["readings_differ"] == [{"tensor": "row1"}]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed
    # The same scales twice: one reading, nothing differs.
    tensors[2] = _T("row1", I4, list(q.shape), 10, _RowQuant(s.copy(), 0))
    _fake_file(monkeypatch, tensors, ops, buffers)
    same = ns["grid_check"](np, core, str(graph), grid, 32)
    assert same["readings_differ"] == [] and same["equal"] == 1


def test_an_untuned_smolvla_with_a_training_dataset_calibrates_on_prepares_split(
    run, tmp_path, monkeypatch
):
    from test_vla_graphs_gptq import _prepare, _train_config

    model = _policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path)
    _with_int4(run, _gptq_answer())
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert [c.data for c in calls] == ["lerobot/libero"]
    assert result.calibration is not None
    assert result.calibration.origin == vla_litert.FROM_TRAINING
    assert run.spec["calibration"]["episodes"] == SPLIT["train_episodes"]


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_smolvla_whose_training_dataset_prepare_cannot_split_converts_nothing(
    run, tmp_path, monkeypatch, made, outcome
):
    from test_vla_graphs_gptq import _prepare, _train_config

    model = _policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome.value == outcome
    assert _checks(result)[vla_litert.CALIBRATION_CHECK] == outcome
    assert "prepare could not split lerobot/libero" in _detail(result, vla_litert.CALIBRATION_CHECK)
    assert run.calls == [] and result.not_attempted == ("int4",)
    assert _published(tmp_path) == []


def test_a_gptq_step_that_did_not_finish_in_the_script_publishes_nothing(run, tmp_path):
    from litetune import int4_gptq

    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, {"method": int4_gptq.GPTQ_UNFINISHED, "reason": "the GPTQ step failed: boom"})
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    name = INT4_CHECK.format(recipe="int4")
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[name] == "could_not_check"
    assert "GPTQ did not finish: the GPTQ step failed: boom" in _detail(result, name)
    assert _published(tmp_path) == []


def test_the_weight_audit_reads_a_batch_matmuls_constant_weight_but_not_attentions(
    monkeypatch, tmp_path
):
    """A linear layer litert_torch wrote as BATCH_MATMUL (GR00T's one-row tables, before
    `one_row_tables_as_linear`) holds a constant; attention's BATCH_MATMULs read two
    activations, whose buffers are empty."""
    ns = _script()
    tensors = [
        _T("x", F32, [1, 1, 132], 1),
        _T("fc", F32, [64, 132], 2),
        _T("table", F32, [1, 132, 64], 3),
        _T("k", F32, [1, 132, 1], 4),
        _T("out", F32, [1, 1, 64], 5),
    ]
    buffers = {1: _Buf(), 2: _Buf(b"\0" * 8), 3: _Buf(offset=64, size=8), 4: _Buf(), 5: _Buf()}
    ops = [_Op(0, [0, 1], 4), _Op(1, [0, 2], 4), _Op(1, [0, 3], 4)]
    graph = tmp_path / "head.tflite"
    graph.write_bytes(b"\0" * 128)
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC, BMM])
    rows = ns["weight_audit"](str(graph), 32)
    assert rows == [
        ["BATCH_MATMUL", "FLOAT32", False, False, False, False, False, 1],
        ["FULLY_CONNECTED", "FLOAT32", False, False, True, False, False, 1],
    ]
    # int4 holds every linear weight at 4 bits: a float one read by a BATCH_MATMUL is a problem.
    problems = vla_litert.weight_problems(vla_litert.VLA_INT4, rows[:1])
    assert problems == ["1 BATCH_MATMUL weight(s) are FLOAT32, not INT4 quantized"]
    assert vla_litert.weight_problems(vla_litert.VLA_FP16, rows[:1]) == []


def test_a_marked_op_name_two_ops_carry_marks_both_and_neither_escapes_the_int4_rule(
    monkeypatch, tmp_path
):
    # GR00T's vanishing weights are marked by their op's output name, as the quantizer's rule
    # selects them. Two fully connected ops of that name: both rows are marked, so for the int4
    # each must be int4 channelwise. No op of the name is left to the rule of the rest.
    ns = _script()
    tensors = [
        _T("x", F32, [1, 64], 1),
        _T("small", F32, [64, 64], 2),
        _T("other", F32, [32, 64], 3),
        _T("w;out", F32, [1, 64], 4),
    ]
    buffers = {1: _Buf(), 2: _Buf(b"\0" * 8), 3: _Buf(b"\0" * 8), 4: _Buf()}
    ops = [_Op(0, [0, 1], 3), _Op(0, [0, 2], 3)]
    graph = tmp_path / "vision.tflite"
    graph.write_bytes(b"\0" * 128)
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC])
    rows = ns["weight_audit"](str(graph), 32, {"w;out"})
    assert rows == [["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, True, 2]]


def test_the_weight_audit_reads_a_constant_on_either_side_and_through_a_transpose(
    monkeypatch, tmp_path
):
    # Only input 1 of a BATCH_MATMUL was read, and only through a DEQUANTIZE.
    ns = _script()
    tensors = [
        _T("x", F32, [1, 1, 132], 1),
        _T("left", F32, [1, 64, 132], 2),  # a constant left operand
        _T("kn", F32, [1, 132, 64], 3),  # a constant behind a TRANSPOSE ...
        _T("kn_t", F32, [1, 64, 132], 4),  # ... whose output the matmul reads
        _T("w", F32, [64, 132], 5),  # a linear weight behind a RESHAPE
        _T("w_r", F32, [64, 132], 6),
        _T("out", F32, [1, 1, 64], 7),
    ]
    buffers = {
        1: _Buf(),
        2: _Buf(b"\0" * 8),
        3: _Buf(b"\0" * 8),
        4: _Buf(),
        5: _Buf(b"\0" * 8),
        6: _Buf(),
        7: _Buf(),
    }
    ops = [
        _Op(1, [1, 0], 6),  # BATCH_MATMUL(constant, x)
        _Op(2, [2], 3),  # TRANSPOSE kn -> kn_t
        _Op(1, [0, 3], 6),  # BATCH_MATMUL(x, transposed constant)
        _Op(3, [4], 5),  # RESHAPE w -> w_r
        _Op(0, [0, 5], 6),  # FULLY_CONNECTED reading w through it
    ]
    graph = tmp_path / "head.tflite"
    graph.write_bytes(b"\0" * 128)
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC, BMM, TRANSPOSE, RESHAPE])
    rows = ns["weight_audit"](str(graph), 32)
    assert rows == [
        ["BATCH_MATMUL", "FLOAT32", False, False, False, False, False, 2],
        ["FULLY_CONNECTED", "FLOAT32", False, False, True, False, False, 1],
    ]


def test_a_constant_int4_batch_matmul_is_no_gptq_weight_the_check_can_compare(
    monkeypatch, tmp_path
):
    # The grid check read FULLY_CONNECTED ops alone; an int4 constant a
    # BATCH_MATMUL reads passed the dtype audit and escaped the comparison.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    q = np.zeros((4, 64), np.int8)
    tensors = [_T("x", F32, [1, 1, 64], 1), _T("table", I4, [1, 64, 4], 2, _RowQuant(np.ones(4)))]
    buffers = {1: _Buf(), 2: _Buf(_pack(np, q))}
    ops = [_Op(1, [0, 1], 0)]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC, BMM])
    got = ns["grid_check"](np, core, str(graph), {}, 32)
    assert got["not_int4_block32"] == [{"tensor": "table", "batch_matmul": True}]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def test_an_int4_the_script_did_not_build_is_its_gptq_reason_and_the_others_publish(run, tmp_path):
    # The script no longer builds a rounded int4 after GPTQ did not finish; the
    # host reads GPTQ's reason before it looks for a file.
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    why = "the tuned file was not kept: its weights are not the tuned ones"

    def on_run(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        answer["recipes"]["int4"] = {
            "ok": False,
            "phase": "gptq",
            "reason": why,
            "int4_weights": {"method": "gptq_unfinished", "reason": why, "tuning": None},
        }
        run.answer = answer

    run.on_run = on_run
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int8", "int4")))
    checks = _checks(result)
    assert checks[INT4_CHECK.format(recipe="int4")] == "could_not_check"
    assert f"GPTQ did not finish: {why}" in _detail(result, INT4_CHECK.format(recipe="int4"))
    assert "vla litert build int4" not in checks
    assert _published(tmp_path) == ["int8"]


def test_a_table_a_gather_and_a_matmul_share_is_audited_as_both(monkeypatch, tmp_path):
    # One row a constant kept the first op's kind, so an int8 table a GATHER reads
    # hid a BATCH_MATMUL reading it (through a TRANSPOSE) as a linear weight.
    ns = _script()
    tensors = [
        _T("ids", F32, [1, 8], 1),
        _T("table", I8, [1000, 64], 2, _RowQuant([0.1] * 1000)),
        _T("table_t", F32, [64, 1000], 3),
        _T("x", F32, [1, 1, 64], 4),
        _T("out", F32, [1, 8, 64], 5),
    ]
    buffers = {1: _Buf(), 2: _Buf(b"\0" * 8), 3: _Buf(), 4: _Buf(), 5: _Buf()}
    ops = [
        _Op(0, [1, 0], 4),  # GATHER(table, ids)
        _Op(2, [1], 2),  # TRANSPOSE table -> table_t
        _Op(1, [3, 2], 4),  # BATCH_MATMUL(x, table_t)
    ]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"\0" * 128)
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[GATHER, BMM, TRANSPOSE])
    rows = ns["weight_audit"](str(graph), 32)
    assert rows == [
        ["BATCH_MATMUL", "INT8", True, False, False, False, False, 1],
        ["GATHER", "INT8", True, False, False, False, False, 1],
    ]
    assert vla_litert.weight_problems(vla_litert.VLA_INT4, rows) == [
        "1 BATCH_MATMUL weight(s) are INT8 quantized, not INT4 quantized"
    ]


@pytest.mark.parametrize(
    ("scales", "dim", "dtype"),
    [
        (1000, 0, "INT8"),
        (1, 0, "INT8 per-tensor"),
        (64, 1, "INT8 64 scales on dimension 1"),
        (1000, 1, "INT8 1000 scales on dimension 1"),
    ],
)
def test_an_embedding_table_and_a_vocabulary_head_carry_a_scale_a_row(
    monkeypatch, tmp_path, scales, dim, dtype
):
    # The audit read "quantized", not how: one int8 scale for the whole table passed.
    ns = _script()
    tensors = [
        _T("ids", F32, [1, 8], 1),
        _T("table", I8, [1000, 64], 2, _RowQuant([0.1] * scales, dim)),
        _T("head", I8, [1000, 64], 3, _RowQuant([0.1] * scales, dim)),  # a table's shape
        _T("other", I8, [32, 64], 4, _RowQuant([0.1], 0)),  # not a table's shape
        _T("x", F32, [1, 64], 5),
        _T("out", F32, [1, 1000], 6),
    ]
    buffers = {1: _Buf(), 2: _Buf(b"\0" * 8), 3: _Buf(b"\0" * 8), 4: _Buf(b"\0" * 8)}
    buffers.update({5: _Buf(), 6: _Buf()})
    ops = [_Op(1, [1, 0], 5), _Op(0, [4, 2], 5), _Op(0, [4, 3], 5)]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"\0" * 128)
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC, GATHER])
    rows = ns["weight_audit"](str(graph), 32)
    fc = [["FULLY_CONNECTED", "INT8", True, False, False, False, False, 2]]
    if dtype != "INT8":
        fc = [[*row[:1], dtype, *row[2:7], 1] for row in fc] + [[*fc[0][:7], 1]]
    expected = [["GATHER", dtype, True, False, False, False, False, 1], *fc]
    assert sorted(rows, key=str) == sorted(expected, key=str)
    problems = vla_litert.weight_problems(vla_litert.VLA_INT8, rows)
    if dtype == "INT8":
        assert problems == []
    else:
        assert sorted(problems) == [
            f"1 FULLY_CONNECTED weight(s) are {dtype} quantized, not INT8 quantized",
            f"1 GATHER weight(s) are {dtype} quantized, not INT8 quantized",
        ]


def test_an_int4_weight_a_fully_connected_reads_through_a_transpose_fails_the_grid_check(
    monkeypatch, tmp_path
):
    # The grid check followed a DEQUANTIZE only, the audit also a TRANSPOSE or a
    # RESHAPE. Both now resolve a constant one way; an int4 weight moved on the way is refused.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    q = np.zeros((64, 4), np.int8)
    tensors = [
        _T("x", F32, [1, 64], 1),
        _T("w", I4, [64, 4], 2, _RowQuant(np.ones(64))),
        _T("w_t", F32, [4, 64], 3),
        _T("out", F32, [1, 4], 4),
    ]
    buffers = {1: _Buf(), 2: _Buf(_pack(np, q)), 3: _Buf(), 4: _Buf()}
    ops = [_Op(1, [1], 2), _Op(0, [0, 2], 3)]
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers, codes=[FC, TRANSPOSE])
    got = ns["grid_check"](np, core, str(graph), {}, 32)
    assert got["not_int4_block32"] == [{"tensor": "w", "moved": True}]
    from litetune import int4_gptq

    assert not int4_gptq.judge(got).passed


def test_a_channelwise_weight_stored_negated_with_no_folded_constant_is_refused(
    monkeypatch, tmp_path
):
    # GPTQ's integers negated under its own row scales compute minus its weight, a
    # factor of -1 no constant on record explains: no match, and the GPTQ weight is absent.
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _script()
    w, h = _rows_case(np, 4, 720, seed=0)
    q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    grid = {"m.r0": core.dequantize_rows(q, s)}
    gq, gs = core.minmax_rows(grid["m.r0"])
    graph = tmp_path / "model.tflite"
    graph.write_bytes(b"")
    from litetune import int4_gptq

    for ints, matched in ((gq, 1), ((-gq.astype(np.int16)).astype(np.int8), 0)):
        _fake_file(monkeypatch, *_rows_layout(np, [(ints, gs, 0)]))
        got = ns["grid_check"](np, core, str(graph), grid, 32)
        assert got["channelwise"]["by_integers"] == matched
        assert got["absent"] == ([] if matched else ["m.r0"])
        assert int4_gptq.judge(got).passed is bool(matched)


class _ChainTensor:
    def __init__(self, buffer: int) -> None:
        self.buffer = buffer

    def Buffer(self) -> int:  # noqa: N802
        return self.buffer


class _ChainOp:
    def __init__(self, inputs: list[int], outputs: list[int]) -> None:
        self.inputs, self.outputs = inputs, outputs

    def InputsLength(self) -> int:  # noqa: N802
        return len(self.inputs)

    def Inputs(self, k: int) -> int:  # noqa: N802
        return self.inputs[k]

    def OutputsLength(self) -> int:  # noqa: N802
        return len(self.outputs)

    def Outputs(self, k: int) -> int:  # noqa: N802
        return self.outputs[k]


class _ChainData:
    def DataLength(self) -> int:  # noqa: N802
        return 4

    def Offset(self) -> int:  # noqa: N802
        return 0


class _ChainModel:
    def Buffers(self, k: int) -> _ChainData:  # noqa: N802
        return _ChainData()


class _ChainSub:
    """Tensors 0..n, tensor 0 holding data where `constant`, each other one an op's output."""

    def __init__(self, ops: list[_ChainOp], constant: set[int]) -> None:
        self.ops, self.constant = ops, constant

    def OperatorsLength(self) -> int:  # noqa: N802
        return len(self.ops)

    def Operators(self, k: int) -> _ChainOp:  # noqa: N802
        return self.ops[k]

    def Tensors(self, k: int) -> _ChainTensor:  # noqa: N802
        return _ChainTensor(1 if k in self.constant else 0)


@pytest.mark.parametrize("source_is_constant", [False, True])
def test_a_kernel_behind_a_chain_deeper_than_the_recursion_limit_is_still_resolved(
    source_is_constant,
):
    # A graph's chain of ops is as deep as it is long: tensor k+1 = op(tensor k), 3000 deep.
    ns = _script()
    n = 3000
    sub = _ChainSub(
        [_ChainOp([k], [k + 1]) for k in range(n)], {0} if source_is_constant else set()
    )
    assert ns["from_constants"](_ChainModel(), sub)(n) is source_is_constant


def test_every_output_of_an_op_on_constants_is_computed_from_constants():
    # An op with two outputs, both from the constant tensor 0; the second is what a kernel reads.
    ns = _script()
    sub = _ChainSub([_ChainOp([0], [1, 2]), _ChainOp([2], [3])], {0})
    computed = ns["from_constants"](_ChainModel(), sub)
    assert computed(2) is True and computed(3) is True
    # From a graph input (no data), neither is.
    sub = _ChainSub([_ChainOp([0], [1, 2]), _ChainOp([2], [3])], set())
    assert ns["from_constants"](_ChainModel(), sub)(3) is False


def test_a_cycle_of_ops_is_not_computed_from_constants():
    ns = _script()
    # 1 = op(2, 0), 2 = op(1): a cycle through 0, which holds data, closes nothing.
    sub = _ChainSub([_ChainOp([2, 0], [1]), _ChainOp([1], [2])], {0})
    assert ns["from_constants"](_ChainModel(), sub)(1) is False
