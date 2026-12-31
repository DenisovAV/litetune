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
    FakeRun,
    _checks,
    _detail,
    _every,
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
    summarise,
)

# The base module's fixtures, by name: its stand-in for the export script and its home folder.
run = base.run
provisions = base.provisions
_home_elsewhere = base._home_elsewhere

SPLIT: dict[str, Any] = {
    "kind": "lerobot-episodes",
    "schema": 1,
    "dataset": {
        "repo_id": "lerobot/libero",
        "path": None,
        "revision": "a" * 40,
        "info_sha256": "1" * 64,
        "episodes_meta_sha256": "2" * 64,
        "task_source": "data",
        "task_source_sha256": "3" * 64,
    },
    "seed": 0,
    "heldout_rule": "per task",
    "train_episodes": [0, 1, 3, 5],
    "heldout_episodes": [2],
    "tasks": {"pick": {"train": [0, 1, 3, 5], "heldout": [2]}},
    "frames": {"train": 40, "heldout": 10},
}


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


def test_without_a_split_int4_is_its_rules_alone(run, tmp_path):
    model = _tune_output(tmp_path)
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert run.spec["calibration"] is None
    assert run.spec["recipes"][0]["gptq"] is None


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


def test_without_a_split_int4_is_published_rounded_and_says_why(run, tmp_path):
    model = _tune_output(tmp_path)
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    check = INT4_CHECK.format(recipe="int4")
    assert "rounded to nearest, GPTQ skipped" in _detail(result, check)
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert report["int4_weights"]["method"] == "round_to_nearest"
    assert "records no split" in report["int4_weights"]["reason"]
    assert report["recipe_rules"][0]["algorithm_key"] == "OCTAV"
    assert any("not computed by GPTQ" in t for t in report["limitations"])
    # The summary shows the rounded int4 with "!", never as a plain pass.
    summary = "\n".join(summarise(result))
    assert (
        f"  ! int4 (dynamic_wi4b32_fb8_emb8_afp32): {check} — int4 weights rounded to nearest, "
        "not computed by GPTQ: no --calibration-data" in summary
    )


def test_a_gptq_step_that_failed_in_the_script_publishes_rounded(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, {"method": "round_to_nearest", "reason": "the GPTQ step failed: boom"})
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED
    assert "the GPTQ step failed: boom" in _detail(result, INT4_CHECK.format(recipe="int4"))


def test_a_reason_naming_a_local_path_is_left_out_of_the_report(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, {"method": "round_to_nearest", "reason": f"failed at {model / 'policy'}"})
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    text = (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8")
    report = json.loads(text)
    # Only the path goes: the reason still says what failed.
    assert report["int4_weights"]["reason"] == "failed at <local path>"
    assert "rounded to nearest, not computed by GPTQ: failed at <local path>" in "\n".join(
        report["limitations"]
    )
    assert str(tmp_path) not in text


def test_gptq_without_a_comparison_is_could_not_check():
    check = int4_verdict("int4", {"method": "gptq"})
    assert check.outcome is Outcome.UNCHECKED


def test_rounded_int4_passes_with_a_caveat_not_a_plain_pass():
    check = int4_verdict("int4", {"method": "round_to_nearest", "reason": "no split"})
    assert check.outcome is Outcome.PASSED
    assert check.caveat == "int4 weights rounded to nearest, not computed by GPTQ: no split"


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

    def Outputs(self, i: int) -> int:  # noqa: N802
        return self.output


def _fake_file(monkeypatch, tensors: list[_T], ops: list[_Op], buffers: dict[int, _Buf]) -> None:
    codes = [FC, DEQ]

    class Code:
        def __init__(self, builtin: int) -> None:
            self.builtin = builtin

        def BuiltinCode(self) -> int:  # noqa: N802
            return self.builtin

        def DeprecatedBuiltinCode(self) -> int:  # noqa: N802
            return 0

    class Sub:
        def OperatorsLength(self) -> int:  # noqa: N802
            return len(ops)

        def Operators(self, i: int) -> _Op:  # noqa: N802
            return ops[i]

        def Tensors(self, i: int) -> _T:  # noqa: N802
            return tensors[i]

    class Model:
        @staticmethod
        def GetRootAs(buf: Any, offset: int) -> Model:  # noqa: N802
            return Model()

        def OperatorCodesLength(self) -> int:  # noqa: N802
            return len(codes)

        def OperatorCodes(self, i: int) -> Code:  # noqa: N802
            return Code(codes[i])

        def SubgraphsLength(self) -> int:  # noqa: N802
            return 1

        def Subgraphs(self, i: int) -> Sub:  # noqa: N802
            return Sub()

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
        "BuiltinOperator", (), {"FULLY_CONNECTED": FC, "DEQUANTIZE": DEQ}
    )
    schema.TensorType = type(  # type: ignore[attr-defined]
        "TensorType", (), {"INT4": I4, "FLOAT32": F32, "FLOAT16": 1}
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


def test_the_targets_are_the_linear_layers_wider_than_one_block_a_block_divides():
    ns = _script()
    layers = {"a": _Linear(64), "b": _Linear(32), "c": _Linear(720), "d": _Linear(960), "e": 1}
    model = type("M", (), {"named_modules": lambda self: list(layers.items())})()
    assert sorted(ns["gptq_targets"](_fake_torch(), model, 32)) == ["a", "d"]


@pytest.mark.parametrize(
    ("frames", "layers", "said"),
    [
        (5, {"a": _Linear(64)}, "5 frames in the 1 training episodes drawn, fewer than 16"),
        (5, {"b": _Linear(720)}, "no linear layer wider than one block of 32"),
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
    spec = {"calibration": _cal(episodes=[4]), "gptq_float": "unused", "protected_layers": []}
    got = ns["int4_by_gptq"](spec, _fake_torch(), None, None, policy, None, None)
    assert got == {"method": "round_to_nearest", "reason": said}


def test_a_gptq_step_that_raises_rounds_to_nearest_with_the_error(monkeypatch):
    ns = _script()

    def broken() -> Any:
        raise ImportError("no datasets")

    ns["gptq_core"] = broken
    model = type("M", (), {"named_modules": lambda self: []})()
    policy = type("P", (), {"config": object(), "model": model})()
    spec = {"calibration": _cal(), "protected_layers": []}
    got = ns["int4_by_gptq"](spec, _fake_torch(), None, None, policy, None, None)
    assert got == {
        "method": "round_to_nearest",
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
    got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32, ["rounded;out"])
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


def test_a_refused_readback_is_built_again_from_the_float_file_rounded(monkeypatch, tmp_path):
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
    ns["off_grid_fully_connected"] = lambda *a: {"select": "off_grid", "regex": None, "ops": []}
    ns["gptq_core"] = lambda: None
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
    gptq = {"method": "gptq", "grid": {}, "frames": 256}
    got = ns["recipe_answer"](spec, entry, np, [], [], 7, gptq)
    assert [src for src, _ in quantized] == ["gptq.tflite", "float.tflite"]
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
    assert "1 a constant multiple of in the graph" in check.detail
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
        "weights": 1,
        "tensors": [],
        "in_graph": [],
    }
    ns["off_grid_fully_connected"] = lambda np_, core, path, grid, block: off
    seen: dict[str, Any] = {}

    def grid_check(np_: Any, core: Any, out: str, grid: Any, block: int, rounded: Any) -> dict:
        seen.update(grid=grid, rounded=list(rounded), out=out)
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
    assert seen["grid"] is grid and seen["rounded"] == ["c96;"]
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
        {"calibration": _cal(), "gptq_float": "x", "protected_layers": []},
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


def test_the_off_grid_rule_reaches_the_folders_recorded_rules(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer(off_grid={"regex": "^c96;$", "weights": 1, "tensors": []}))
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    last = report["recipe_rules"][-1]
    assert (last["regex"], last["algorithm_key"]) == ("^c96;$", "OCTAV")


def test_the_split_and_its_dataset_root_are_left_out_of_the_report(run, tmp_path):
    model = _tune_output(tmp_path)
    elsewhere = tmp_path.parent / f"{tmp_path.name}-data"
    split = _split(elsewhere)
    _record_split(model, split)
    _with_int4(run, {"method": "round_to_nearest", "reason": f"no frames from {split}"})
    run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    text = (tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8")
    assert str(split) not in text
    assert json.loads(text)["int4_weights"]["reason"] == "no frames from <local path>"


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
        got = ns["grid_check"](np, core, str(graph), {"m.a": a[2]}, 32, ["rounded;out"])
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
    assert record["method"] == "round_to_nearest"
    assert record["reason"].startswith("the export script gave no account of the int4 weights")
    assert record["calibration"]["origin"] == FROM_TUNE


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
    ns["off_grid_fully_connected"] = lambda *a: {"regex": None, "ops": [], "tensors": []}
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
    got = ns["grid_check"](np, core, str(graph), {}, 32, ["rounded;out"])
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
    got = ns["grid_check"](np, core, str(graph), {"m.x": a[2]}, 32, ["rounded;out"])
    assert got["readings_differ"] == [{"tensor": "fc0"}] and got["rounded_off_grid"] == 1


# ---------------------------------------------------------------------------
# The layers int4 keeps at int8 (LiteRT)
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


def test_int4_keeps_the_vision_encoder_first_text_layers_and_input_projections_at_int8(
    run, tmp_path
):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    _with_int4(run, _gptq_answer())
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4", "int8")))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert run.spec["protected_layers"] == list(vla_litert.PROTECTED_INT8)
    entries = {e["name"]: e for e in run.spec["recipes"]}
    assert entries["int4"]["protected"] == {
        "layers": list(vla_litert.PROTECTED_INT8),
        "rule": dict(vla_litert.PROTECTED_INT8_RULE),
    }
    assert entries["int8"]["protected"] is None

    ns = _script()
    kept = ns["protected_layers"](_fake_torch(), _smolvla_model(), vla_litert.PROTECTED_INT8)
    assert kept == sorted(
        [
            "action_in_proj",
            "state_proj",
            "action_time_mlp_in",
            "vlm_with_expert.vlm.model.vision_model.encoder.layers.11.mlp.fc1",
            "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj",
            "vlm_with_expert.vlm.model.text_model.layers.7.mlp.down_proj",
        ]
    )
    got = ns["gptq_targets"](_fake_torch(), _smolvla_model(), 32, kept)
    assert sorted(got) == sorted(
        [
            "vlm_with_expert.vlm.model.connector.modality_projection.proj",
            "vlm_with_expert.vlm.model.text_model.layers.8.self_attn.q_proj",
            "vlm_with_expert.vlm.model.text_model.layers.10.self_attn.q_proj",
            "vlm_with_expert.lm_expert.layers.0.self_attn.k_proj",
        ]
    )


def test_a_policy_without_a_layer_int4_keeps_at_int8_is_refused():
    ns = _script()
    names = [n for n in SMOLVLA_LINEAR if "vision_model" not in n]
    with pytest.raises(ValueError, match="vision_model.*name no linear layer"):
        ns["protected_layers"](_fake_torch(), _smolvla_model(names), vla_litert.PROTECTED_INT8)


def test_a_layer_whose_input_columns_the_converter_scaled_is_still_found(monkeypatch, tmp_path):
    # LayerNorm's per-column scale folded into the weight after it, as in SmolVLA's vision encoder.
    np = pytest.importorskip("numpy")
    ns = _script()
    rng = np.random.default_rng(11)
    wide, few, near = (
        rng.standard_normal(s).astype(np.float32) for s in ((32, 64), (8, 64), (32, 64))
    )
    by_column = rng.uniform(0.2, 3.0, 64).astype(np.float32)
    noise = 0.01 * rng.standard_normal((32, 64)).astype(np.float32)
    tensors, ops, buffers = _float_layout(
        np, {"wide": wide * by_column, "few": few * by_column, "near": near * by_column + noise}
    )
    (tmp_path / "g").write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    got = ns["protected_fully_connected"](
        np, str(tmp_path / "g"), {"wide": wide, "few": few, "near": near}
    )
    # 8 rows are too few to tell a scaled column from another weight, and 1% off is another weight.
    assert got["matched_layers"] == ["wide"] and got["missing_layers"] == ["few", "near"]
    assert got["tensors"][0]["scale"] == "by input column"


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


def test_a_layer_kept_at_int8_but_not_found_in_the_graph_is_said_aloud(run, tmp_path):
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))
    prot = {"regex": "^(?:p1);$", "ops": ["p1"], "weights": 1, "missing_layers": ["v.0", "v.1"]}

    def on_run(spec: dict[str, Any]) -> None:
        run.answer = run._answer(spec)
        run.answer["recipes"]["int4"].update(int4_weights=_gptq_answer(), protected=prot)
        audit = run.answer["recipes"]["int4"]["dtype_audit"]
        audit["weights"] = [
            *([*r[:-1], False, r[-1]] for r in audit["weights"]),
            ["FULLY_CONNECTED", "INT8", True, False, False, False, False, True, 1],
        ]

    run.on_run = on_run
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    said = "2 layer(s) int4 keeps at int8 were not found in the exported graph"
    built = next(c for c in _every(result) if c.name == "vla litert build int4")
    assert built.caveat is not None and said in built.caveat and "v.0, v.1" in built.caveat
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert any(said in x for x in report["limitations"])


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


def test_protected_fully_connected_matches_exact_and_positive_scaled_weights(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    ns = _script()
    rng = np.random.default_rng(7)
    action_in = rng.standard_normal((8, 32)).astype(np.float32)
    connector = rng.standard_normal((16, 64)).astype(np.float32)
    other = rng.standard_normal((16, 64)).astype(np.float32)
    # Converter folds sqrt(960) into connector; a negated one is the same
    # layer by column scales of -1; another weight is unrelated.
    scale = np.float32(np.sqrt(960.0))
    weights = {
        "exact_action": action_in,
        "scaled_conn": (connector * scale).astype(np.float32),
        "neg_conn": (-connector * scale).astype(np.float32),
        "noisy_conn": (connector * scale + np.float32(5.0) * other).astype(np.float32),
        "plain": other,
    }
    tensors, ops, buffers = _float_layout(np, weights)
    # exact_action read by a second op (e.g. second Euler step).
    tensors.append(_T("exact_action;out2", F32, [1, 8], 0))
    ops.append(_Op(0, list(ops[0].inputs), output=len(tensors) - 1))
    graph = tmp_path / "float.tflite"
    graph.write_bytes(b"")
    _fake_file(monkeypatch, tensors, ops, buffers)
    wanted = {
        "action_in_proj": action_in,
        "vlm_with_expert.vlm.model.connector.modality_projection.proj": connector,
        "state_proj": rng.standard_normal((12, 32)).astype(np.float32),
    }
    got = ns["protected_fully_connected"](np, str(graph), wanted)
    assert got["select"] == "protected" and got["weights"] == 3
    assert got["ops"] == [
        "exact_action;out",
        "exact_action;out2",
        "neg_conn;out",
        "scaled_conn;out",
    ]
    assert got["matched_layers"] == [
        "action_in_proj",
        "vlm_with_expert.vlm.model.connector.modality_projection.proj",
    ]
    assert got["missing_layers"] == ["state_proj"]
    by_tensor = {t["tensor"]: t for t in got["tensors"]}
    assert by_tensor["exact_action"]["ops"] == 2 and by_tensor["exact_action"]["residual"] == 0.0
    assert by_tensor["scaled_conn"]["scale"] == pytest.approx(float(scale), rel=1e-4)
    assert by_tensor["scaled_conn"]["residual"] <= 1e-3


def test_off_grid_and_build_recipe_exclude_protected_ops_and_apply_protected_int8(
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
    # Without excluding connector, off_grid picks up both scaled_b and connector; with exclude_ops
    # it leaves connector to PROTECTED_INT8_RULE.
    got = ns["off_grid_fully_connected"](
        np, core, str(graph), {"m.a": a[2], "m.b": b[2]}, 32, exclude_ops={"connector;out"}
    )
    assert got["ops"] == ["scaled_b;out"] and got["weights"] == 1

    quantized: list[Any] = []
    seen_exclude: list[Any] = []
    ns["quantizer_recipe"] = lambda rules: [{"base": rules}]

    def fake_gen(src: str, select: str, block: int, exclude: Any = ()) -> dict[str, Any]:
        seen_exclude.append((select, sorted(exclude)))
        return {"select": select, "regex": f"^{select};$", "ops": [select]}

    ns["generated_fully_connected"] = fake_gen
    ns["quantize"] = lambda src, out, recipe: quantized.append((src, recipe))
    entry = {
        "generated": [
            {"select": "unaligned", "block": 32, "rule": {"r": "unaligned_int8"}},
            {"select": "single_block", "block": 32, "rule": {"r": "single_int4"}},
        ],
        "protected": {
            "layers": ["action_in_proj", "connector"],
            "rule": {"r": "protected_int8"},
        },
    }
    protected = {"select": "protected", "regex": "^(?:connector;out);$", "ops": ["connector;out"]}
    off = {"select": "off_grid", "regex": "^(?:scaled_b;out);$", "ops": ["scaled_b;out"]}
    ns["build_recipe"](
        {}, entry, "gptq.tflite", "readback.json", "out", (off, {"r": "octav"}), protected=protected
    )
    assert seen_exclude == [("unaligned", ["connector;out"]), ("single_block", ["connector;out"])]
    assert quantized[0][1] == [
        {"base": "readback.json"},
        {"r": "unaligned_int8", "regex": "^unaligned;$"},
        {"r": "single_int4", "regex": "^single_block;$"},
        {"r": "protected_int8", "regex": "^(?:connector;out);$"},
        {"r": "octav", "regex": "^(?:scaled_b;out);$"},
    ]


def test_recipe_answer_marks_protected_ops_for_weight_audit_and_records_protected(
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

    def fake_protected(np_: Any, path: str, weights: Any) -> dict[str, Any]:
        seen["protected_path"] = path
        seen["protected_keys"] = sorted(weights)
        return {
            "select": "protected",
            "ops": ["p1;out", "p2;out"],
            "weights": 2,
            "matched_layers": sorted(weights),
            "missing_layers": [],
            "regex": "^(?:p1;out|p2;out);$",
            "tensors": [],
        }

    def fake_off(np_: Any, core: Any, path: str, grid: Any, block: int, exclude_ops: Any = ()):
        seen["off_excluded"] = sorted(exclude_ops)
        return {"select": "off_grid", "regex": None, "ops": [], "weights": 0, "tensors": []}

    def fake_weight_audit(out: Any, block: int, marked: Any = None) -> list[Any]:
        seen["marked"] = sorted(marked) if marked is not None else None
        return []

    ns["protected_fully_connected"] = fake_protected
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
        "protected": {"layers": ["action_in_proj", "state_proj"], "rule": {"r": "prot"}},
        "weight_block": 32,
        "gptq": {"readback": "readback.json", "off_grid_rule": {"r": "octav"}},
    }
    spec = {"float": "float.tflite", "gptq_float": "gptq.tflite", "seed": 0, "threads": 1}
    pweights = {
        "action_in_proj": np.zeros((4, 32), np.float32),
        "state_proj": np.zeros((4, 32), np.float32),
    }
    got = ns["recipe_answer"](
        spec,
        entry,
        np,
        [],
        [],
        7,
        {
            "method": "gptq",
            "grid": {},
            "protected_weights": pweights,
            "rescaled": [{"weight": "connector", "factor": 30.98}],
        },
        protected_weights=pweights,
    )
    assert seen["protected_path"] == "gptq.tflite"
    assert seen["off_excluded"] == ["p1;out", "p2;out"]
    assert seen["marked"] == ["p1;out", "p2;out"]
    assert got["protected"]["weights"] == 2
    assert "protected_weights" not in got["int4_weights"]
    # A weight in the file under the converter's constant is not called missing from the graph.
    held = got["int4_weights"]["bundle_check"]
    assert held["absent_rescaled"] == ["connector"] and held["absent_not_in_graph"] == ["head"]
    json.dumps(got)


def test_weight_audit_and_audit_verdict_enforce_int8_on_protected_weights(run, tmp_path):
    # 9-field rows: [op, dtype, quantized, blockwise, unaligned, single_block, flattening,
    #                protected, count].
    base = {
        "tensors_by_dtype": {"FLOAT32": 200, "INT4": 450, "INT8": 140},
        "constants_by_dtype": {"FLOAT32": 100, "INT4": 225, "INT8": 71},
        "constant_bytes_by_dtype": {"FLOAT32": 1000, "INT4": 2000, "INT8": 1000},
        "quantized_constants_by_dtype": {"INT4": 225, "INT8": 71},
        "blockwise_constants_by_dtype": {"INT4": 225},
        "ops": {"FULLY_CONNECTED": 400},
        "operators": 400,
        "subgraphs": 1,
        "file_bytes": 1000,
        "weights": [
            ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, False, 1],
            ["FULLY_CONNECTED", "INT4", True, True, False, False, False, False, 225],
            ["FULLY_CONNECTED", "INT8", True, False, True, False, False, False, 64],
            ["FULLY_CONNECTED", "INT8", True, False, False, True, False, True, 2],
            ["FULLY_CONNECTED", "INT8", True, False, True, False, True, True, 2],
            ["FULLY_CONNECTED", "INT8", True, False, False, False, False, True, 2],
        ],
    }
    assert vla_litert.audit_verdict("int4", base, protected=True).outcome is Outcome.PASSED
    # Protected weight written as INT4 blockwise or channelwise or FLOAT32 must FAIL.
    for bad_row in (
        ["FULLY_CONNECTED", "INT4", True, True, False, False, False, True, 1],
        ["FULLY_CONNECTED", "INT4", True, False, False, True, False, True, 2],
        ["FULLY_CONNECTED", "FLOAT32", False, False, False, False, False, True, 1],
    ):
        bad = {**base, "weights": [*base["weights"][:-1], bad_row]}
        check = vla_litert.audit_verdict("int4", bad, protected=True)
        assert check.outcome is Outcome.FAILED, check.detail
        assert "protected" in check.detail
    # If protected ops were expected but audit emitted 8-field rows (unmarked), fail/unchecked.
    eight_field = {
        **base,
        "weights": [
            ["EMBEDDING_LOOKUP", "INT8", True, False, False, False, False, 1],
            ["FULLY_CONNECTED", "INT4", True, True, False, False, False, 225],
        ],
    }
    assert vla_litert.audit_verdict("int4", eight_field, protected=True).outcome is (
        Outcome.UNCHECKED
    )
    # recipe_rules places PROTECTED_INT8_RULE between generated rules and off_grid rule.
    prot = {"regex": "^(?:p1);$", "ops": ["p1"], "weights": 1}
    off = {"regex": "^(?:o1);$", "ops": ["o1"], "weights": 1}
    rules = vla_litert.recipe_rules(
        "int4",
        [{"ops": ["u1"], "regex": "^(?:u1);$"}, {"ops": [], "regex": None}],
        readback=True,
        off_grid=off,
        protected=prot,
    )
    assert rules is not None
    assert rules[-3] == {**vla_litert.UNALIGNED_INT8_RULE, "regex": "^(?:u1);$"}
    assert rules[-2] == {**vla_litert.PROTECTED_INT8_RULE, "regex": "^(?:p1);$"}
    assert rules[-1] == {**vla_litert.off_grid_rule(), "regex": "^(?:o1);$"}

    # End-to-end publication records protected_int8 and recipe_rules, and rejects INT4 on protected.
    model = _tune_output(tmp_path)
    _record_split(model, _split(tmp_path))

    def on_run_ok(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        answer["recipes"]["int4"]["int4_weights"] = _gptq_answer()
        answer["recipes"]["int4"]["protected"] = prot
        answer["recipes"]["int4"]["dtype_audit"] = base
        run.answer = answer

    run.on_run = on_run_ok
    result = run_vla_litert_export(_request(model, tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert "1 protected fully connected weight(s)" in _detail(result, "vla litert build int4")
    report = json.loads((tmp_path / "out" / "int4" / CONVERT_RECORD_NAME).read_text("utf-8"))
    assert report["protected_int8"] == prot
    assert report["recipe_rules"][-1] == {**vla_litert.PROTECTED_INT8_RULE, "regex": "^(?:p1);$"}

    bad_out = tmp_path / "out_bad"

    def on_run_bad(spec: dict[str, Any]) -> None:
        answer = run._answer(spec)
        answer["recipes"]["int4"]["int4_weights"] = _gptq_answer()
        answer["recipes"]["int4"]["protected"] = prot
        answer["recipes"]["int4"]["dtype_audit"] = {
            **base,
            "weights": [
                *base["weights"][:-1],
                ["FULLY_CONNECTED", "INT4", True, True, False, False, False, True, 1],
            ],
        }
        run.answer = answer

    run.on_run = on_run_bad
    bad_res = run_vla_litert_export(
        vla_litert.VlaLitertExportRequest(model=str(model), output_dir=bad_out, recipes=("int4",))
    )
    assert _checks(bad_res)["vla litert dtype audit int4"] == "failed"
    assert not (bad_out / "int4").exists()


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
