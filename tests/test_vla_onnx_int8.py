"""`convert onnx --recipe int8` for a VLA policy: every Transpose of an initializer folded into a
constant weight, the folded graph checked against the fp32 graph, then every MatMul with a
constant weight in 8-bit `MatMulNBits` (`vla_convert.INT8_NBITS`). The host side is driven
against `test_vla_convert.FakeRun`; the script's functions are run with stand-ins for `onnx` and
`onnxruntime`, as test_vla_convert runs its audit and parity.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import Any

import pytest
import test_vla_convert as base
from test_vla_convert import (
    _audit,
    _checks,
    _detail,
    _fold,
    _parity,
    _published,
    _raw_interface,
    _request,
    _tune_output,
)

from litetune.checks import Outcome
from litetune.vla_convert import (
    _EXPORT_SCRIPT,
    FOLD_TOLERANCE,
    INT8_NBITS,
    SCRIPT_NAME,
    audit_verdict,
    fold_verdict,
    interface_block,
    run_vla_onnx_export,
    unquantized_limitation,
)

# The base module's fixtures, by name.
run = base.run
provisions = base.provisions
_home_elsewhere = base._home_elsewhere

AUDIT = "vla onnx dtype audit int8"
FOLD = "vla onnx fold int8"


def _script() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "vla_onnx_export"}
    exec(compile(_EXPORT_SCRIPT, SCRIPT_NAME, "exec"), namespace)
    return namespace


def _int8(**over: Any) -> dict[str, Any]:
    return {**_audit("int8"), **over}


# ---------------------------------------------------------------------------
# The audit: every MatMul with a constant weight is an 8-bit MatMulNBits
# ---------------------------------------------------------------------------


def test_the_int8_audit_passes_what_the_recipe_writes_and_records_the_counts():
    check = audit_verdict("int8", _int8())
    assert check.outcome is Outcome.PASSED
    assert "1269 8-bit MatMulNBits at accuracy level 4 for the fp32 graph's 1269" in check.detail


@pytest.mark.parametrize(
    "over, said",
    [
        # What quantize_dynamic wrote: integer matmuls over 108 weights, the rest float.
        (
            {
                "quant_ops": 324,
                "quant_ops_by_type": {"DynamicQuantizeLinear": 216, "MatMulInteger": 108},
                "matmul_nbits": 0,
                "matmul_nbits_by_bits": {},
                "float_matmuls": ["m.vlm.layers.0.q_proj.weight"],
            },
            "requested int8, wrote float: 0 MatMulNBits",
        ),
        # MatMulNBits beside another quantization operator.
        (
            {"quant_ops": 1270, "quant_ops_by_type": {"MatMulNBits": 1269, "MatMulInteger": 1}},
            "MatMulInteger 1",
        ),
        # One MatMul still reading a constant weight through a Transpose.
        (
            {"float_matmuls": ["m.action_out_proj.weight"]},
            "still read 1 constant weight(s) in float: m.action_out_proj.weight",
        ),
        # Fewer MatMulNBits than MatMuls with a constant weight.
        (
            {
                "quant_ops": 108,
                "quant_ops_by_type": {"MatMulNBits": 108},
                "matmul_nbits": 108,
                "matmul_nbits_by_bits": {"8": 108},
                "matmul_nbits_by_block": {"32": 108},
                "matmul_nbits_by_accuracy_level": {"4": 108},
            },
            "108 MatMulNBits node(s)",
        ),
        # The right count at the wrong width, or in the wrong blocks.
        ({"matmul_nbits_by_bits": {"4": 1269}}, "each must be one 8-bit MatMulNBits"),
        ({"matmul_nbits_by_block": {"128": 1269}}, "in blocks of 32"),
        # 0.12.3's int8: the level unset, every call turning its weights back into float32.
        ({"matmul_nbits_by_accuracy_level": {"None": 1269}}, "at accuracy level 4"),
        ({"matmul_nbits_by_accuracy_level": {"4": 1268, "None": 1}}, "at accuracy level 4"),
    ],
)
def test_the_int8_audit_fails_unless_every_eligible_matmul_is_8_bit(run, tmp_path, over, said):
    run.audit_over["int8"] = over
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert _checks(result)[AUDIT] == "failed"
    assert said in _detail(result, AUDIT)
    assert _published(tmp_path) == []


@pytest.mark.parametrize(
    "over",
    [
        {"eligible_matmuls": None},
        {"eligible_matmuls": 0},
        {"matmul_nbits": None},
        {"float_matmuls": None},
        {"matmul_nbits_by_bits": None},
        {"matmul_nbits_by_block": None},
        {"matmul_nbits_by_accuracy_level": None},
        {"float_weights_by_op": None},
        # Without it a Gemm left float would go unnamed.
        {"constant_gemms": None},
        {"subgraphs": None},
    ],
)
def test_an_int8_audit_that_does_not_compare_with_the_fp32_graph_is_could_not_check(
    run, tmp_path, over
):
    run.audit_over["int8"] = over
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert _checks(result)[AUDIT] == "could_not_check"
    assert _published(tmp_path) == []


def test_the_gemm_left_in_float_is_named_as_a_limitation():
    said = unquantized_limitation("int8", _int8())
    assert said is not None and "m.state_proj.weight" in said and "MatMul only" in said
    assert "m.text.embed_tokens.weight" in said and "m.vision.patch_embedding.weight" in said
    # The initializers left unquantized, not a claim about what reads them.
    assert "no MatMul" not in said and "left unquantized" in said
    assert unquantized_limitation("int8", _int8(float_weights_by_op={})) is None
    assert unquantized_limitation("int8", _int8(float_weights_by_op={"Gemm": []})) is None


def test_int8_of_a_graph_with_subgraphs_or_functions_is_could_not_check(run, tmp_path):
    # The audit counts the main graph's MatMuls only, so it cannot vouch for a subgraph's.
    run.audit_over["int8"] = {"subgraphs": 2}
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert _checks(result)[AUDIT] == "could_not_check"
    assert "2 subgraph(s) or local function(s)" in _detail(result, AUDIT)
    assert _published(tmp_path) == []
    assert unquantized_limitation("fp32", _int8()) is None


# ---------------------------------------------------------------------------
# The fold, as the host reads it
# ---------------------------------------------------------------------------


def test_the_fold_is_a_check_of_its_own_before_the_audit(run, tmp_path):
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    names = [c.name for c in result.exports[0].checks.checks]
    assert names.index(FOLD) < names.index(AUDIT)
    assert "189 Transpose(s) of initializers folded" in _detail(result, FOLD)
    assert run.spec["int8"] == dict(INT8_NBITS) and run.spec["fold_tolerance"] == FOLD_TOLERANCE
    assert INT8_NBITS == {"bits": 8, "block_size": 32, "symmetric": True, "accuracy_level": 4}


@pytest.mark.parametrize(
    "fold, outcome",
    [
        (_fold(max_abs=FOLD_TOLERANCE * 2, within=True), Outcome.FAILED),
        (_fold(within=False), Outcome.FAILED),
        (_fold(max_abs=float("nan")), Outcome.FAILED),
        (_fold(finite=False, within=False), Outcome.FAILED),
        # The host does not take the script's `within` on trust.
        (_fold(finite=False), Outcome.FAILED),
        (_fold(finite=None), Outcome.UNCHECKED),
        (_fold(probe_inputs=1), Outcome.UNCHECKED),
        (None, Outcome.UNCHECKED),
        ({"transposes_folded": 189}, Outcome.UNCHECKED),
        (_fold(probe_inputs=0), Outcome.UNCHECKED),
    ],
)
def test_a_fold_that_changed_the_graph_or_does_not_say_is_not_passed(fold, outcome):
    assert fold_verdict("int8", fold).outcome is outcome


def test_an_int8_answer_without_its_fold_is_not_published(run, tmp_path):
    run.recipe_answer["int8"] = {
        "ok": True,
        "parity": _parity(interface_block(_raw_interface())),
        "dtype_audit": _audit("int8"),
        "seconds": 1.0,
    }
    result = run_vla_onnx_export(_request(_tune_output(tmp_path), tmp_path, recipes=("int8",)))
    assert _checks(result)[FOLD] == "could_not_check"
    assert _published(tmp_path) == []


# ---------------------------------------------------------------------------
# The script: fold, then MatMulNBits
# ---------------------------------------------------------------------------


@dataclass
class _Attr:
    name: str
    ints: list[int] = field(default_factory=list)
    i: int = 0
    graphs: list[Any] = field(default_factory=list)

    def HasField(self, name: str) -> bool:  # noqa: N802 -- protobuf's spelling
        return False


@dataclass
class _Node:
    op_type: str
    input: list[str]
    output: list[str]
    name: str = ""
    attribute: list[_Attr] = field(default_factory=list)


@dataclass
class _Tensor:
    name: str
    values: Any = None
    data_type: int = 1
    dims: tuple[int, ...] = ()


@dataclass
class _Value:
    name: str


class _Repeated(list):
    """A protobuf repeated field: `del field[:]` and `extend` are what the script uses."""


@dataclass
class _GraphProto:
    node: _Repeated
    initializer: _Repeated
    input: list[_Value] = field(default_factory=list)
    output: list[_Value] = field(default_factory=list)


@dataclass
class _Model:
    graph: _GraphProto
    functions: list[Any] = field(default_factory=list)


def _model(nodes: list[_Node], inits: list[_Tensor], outputs: tuple[str, ...] = ("y",)) -> _Model:
    return _Model(
        _GraphProto(
            node=_Repeated(nodes),
            initializer=_Repeated(inits),
            input=[_Value("x")],
            output=[_Value(o) for o in outputs],
        )
    )


def _fake_onnx(monkeypatch, np, model: Any = None) -> Any:
    helper: Any = type(sys)("onnx.numpy_helper")
    helper.to_array = lambda t: t.values
    helper.from_array = lambda a, name: _Tensor(name, a)
    fake: Any = type(sys)("onnx")
    fake.numpy_helper = helper
    fake.load = lambda path, load_external_data=True: model
    fake.TensorProto = type("TensorProto", (), {"FLOAT": 1})
    monkeypatch.setitem(sys.modules, "onnx", fake)
    monkeypatch.setitem(sys.modules, "onnx.numpy_helper", helper)
    return fake


def test_the_fold_turns_each_transpose_of_an_initializer_into_a_constant_weight(monkeypatch):
    np = pytest.importorskip("numpy")
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    shared = np.ones((3, 2), dtype=np.float32)
    model = _model(
        [
            _Node("Transpose", ["w"], ["w_t"], attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["x", "w_t"], ["h"]),
            # A Transpose with no perm reverses the axes.
            _Node("Transpose", ["shared"], ["shared_t"]),
            _Node("MatMul", ["h", "shared_t"], ["h2"]),
            # `shared` is also read directly, so it stays.
            _Node("Add", ["h2", "shared"], ["h3"]),
            # A Transpose of an activation is not a constant.
            _Node("Transpose", ["h3"], ["y"]),
        ],
        [_Tensor("w", w), _Tensor("shared", shared)],
    )
    _fake_onnx(monkeypatch, np)
    script = _script()

    assert script["fold_constant_transposes"](np, model) == 2

    ops = [n.op_type for n in model.graph.node]
    assert ops == ["MatMul", "MatMul", "Add", "Transpose"]
    inits = {t.name: t.values for t in model.graph.initializer}
    assert set(inits) == {"shared", "w_t", "shared_t"}
    assert np.array_equal(inits["w_t"], w.T) and inits["w_t"].flags["C_CONTIGUOUS"]
    assert np.array_equal(inits["shared_t"], shared.T)
    # The audit's view of the folded graph: both MatMuls read a constant weight directly.
    assert script["constant_weight_reads"](model, "MatMul") == [("", "w_t"), ("", "shared_t")]


def test_a_transpose_whose_output_is_a_graph_output_is_not_folded(monkeypatch):
    np = pytest.importorskip("numpy")
    model = _model(
        [_Node("Transpose", ["w"], ["y"], attribute=[_Attr("perm", [1, 0])])],
        [_Tensor("w", np.ones((2, 3), dtype=np.float32))],
    )
    _fake_onnx(monkeypatch, np)
    assert _script()["fold_constant_transposes"](np, model) == 0
    assert [n.op_type for n in model.graph.node] == ["Transpose"]
    assert [t.name for t in model.graph.initializer] == ["w"]


def test_the_audit_counts_matmuls_that_read_a_weight_through_a_transpose_as_eligible(monkeypatch):
    np = pytest.importorskip("numpy")
    fp32 = _model(
        [
            _Node("Transpose", ["w1"], ["w1_t"], name="t1", attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["x", "w1_t"], ["a"], name="mm1"),
            _Node("MatMul", ["a", "w2"], ["b"], name="mm2"),
            _Node("MatMul", ["b", "a"], ["c"], name="attention"),
            _Node("Gemm", ["c", "w3"], ["y"], name="gemm"),
        ],
        [_Tensor("w1"), _Tensor("w2"), _Tensor("w3")],
    )
    # quantize_dynamic's graph: it took mm2, and skipped mm1 behind its Transpose.
    written = _model(
        [
            _Node("Transpose", ["w1"], ["w1_t"], name="t1", attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["x", "w1_t"], ["a"], name="mm1"),
            _Node(
                "MatMulNBits",
                ["a", "w2_q", "w2_s"],
                ["b"],
                name="mm2",
                attribute=[
                    _Attr("bits", i=8),
                    _Attr("block_size", i=32),
                    _Attr("accuracy_level", i=4),
                ],
            ),
            _Node("MatMul", ["b", "a"], ["c"], name="attention"),
            _Node("Gemm", ["c", "w3"], ["y"], name="gemm"),
        ],
        [_Tensor("w1"), _Tensor("w2_q"), _Tensor("w2_s"), _Tensor("w3", dims=(4, 4))],
    )
    fake = _fake_onnx(monkeypatch, np)
    fake.load = lambda path, load_external_data: fp32 if path == "fp32.onnx" else written

    got = _script()["nbits_coverage"]("fp32.onnx", "int8.onnx")

    assert got == {
        "eligible_matmuls": 2,
        "matmul_nbits": 1,
        "matmul_nbits_by_bits": {"8": 1},
        "matmul_nbits_by_block": {"32": 1},
        "matmul_nbits_by_accuracy_level": {"4": 1},
        "float_weights_by_op": {"Gemm": ["w3"]},
        "subgraphs": 0,
        "float_matmuls": ["w1"],
        "constant_gemms": ["w3"],
    }
    assert (
        audit_verdict(
            "int8",
            {
                "initializers_by_dtype": {"FLOAT": 3, "UINT8": 1},
                "quant_ops": 1,
                "quant_ops_by_type": {"MatMulNBits": 1},
                **got,
            },
        ).outcome
        is Outcome.FAILED
    )


class _Quantizer:
    """Stands in for onnxruntime's MatMulNBitsQuantizer, recording what it was given."""

    calls: list[Any] = []

    def __init__(self, model: Any, algo_config: Any = None, **kw: Any) -> None:
        self.calls.append(("quantizer", model, algo_config, kw))
        self.model = self

    def process(self) -> None:
        self.calls.append(("process",))

    def save_model_to_file(self, path: str, use_external_data_format: bool = False) -> None:
        self.calls.append(("save", path, use_external_data_format))


class _Config:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw


def _fake_quantizer(monkeypatch) -> list[Any]:
    calls: list[Any] = []
    _Quantizer.calls = calls
    module: Any = type(sys)("onnxruntime.quantization.matmul_nbits_quantizer")
    module.MatMulNBitsQuantizer = _Quantizer
    module.DefaultWeightOnlyQuantConfig = _Config
    for name in ("onnxruntime", "onnxruntime.quantization"):
        monkeypatch.setitem(sys.modules, name, type(sys)(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def _run_int8(monkeypatch, tmp_path, fold_parity: dict[str, Any]) -> tuple[Any, list[Any]]:
    np = pytest.importorskip("numpy")
    calls = _fake_quantizer(monkeypatch)
    # The script takes over the quantizer module's logger (here, this module's); put it back.
    log = logging.getLogger(_Quantizer.__module__)
    for name in ("propagate", "handlers", "level"):
        monkeypatch.setattr(log, name, getattr(log, name))
    fake = _fake_onnx(monkeypatch, np)

    def load(path: Any, load_external_data: bool = True) -> Any:
        calls.append(("load", str(path)))
        return path

    def fold(np: Any, model: Any) -> int:
        calls.append(("fold", model))
        return 189

    def save(onnx: Any, model: Any, path: Any) -> None:
        calls.append(("save_folded", str(path)))
        path.write_bytes(b"graph")
        path.with_name(f"{path.name}.data").write_bytes(b"weights")

    fake.load = load
    script = _script()
    script["fold_constant_transposes"] = fold
    script["save_external"] = save

    def parity(np, src, folded, names, probes, tolerance):
        calls.append(("fold_parity", str(src), str(folded), tolerance))
        return {**fold_parity, "tolerance": tolerance}

    script["fold_parity"] = parity
    spec = {"int8": dict(INT8_NBITS), "fold_tolerance": FOLD_TOLERANCE}
    dst = tmp_path / "int8" / "model.onnx"
    dst.parent.mkdir()

    def go() -> Any:
        return script["int8"](np, spec, tmp_path / "fp32" / "model.onnx", dst, ["x"], [()])

    return go, calls


def test_int8_folds_and_checks_the_fold_before_it_quantizes(monkeypatch, tmp_path):
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.0, "finite": True, "within": True}
    )
    got = go()

    steps = [c[0] for c in calls]
    assert steps == [
        "load",
        "fold",
        "save_folded",
        "fold_parity",
        "load",
        "quantizer",
        "process",
        "save",
    ]
    folded = str(tmp_path / "int8-folded" / "model.onnx")
    assert calls[0][1] == str(tmp_path / "fp32" / "model.onnx")
    assert calls[2][1] == folded and calls[3][2] == folded
    # The quantizer reads the folded graph, the one the fold check ran on.
    assert calls[4][1] == folded and calls[5][1] == folded
    assert calls[7][1:] == (str(tmp_path / "int8" / "model.onnx"), True)
    assert got == {
        "transposes_folded": 189,
        "parity": {
            "probe_inputs": 1,
            "max_abs": 0.0,
            "finite": True,
            "within": True,
            "tolerance": FOLD_TOLERANCE,
        },
        "quantizer_warnings": [],
        "quantizer_skips": [],
        "quantizer_skips_dropped": 0,
        "matmuls_without_weight": 0,
    }
    # The folded copy is gone once the int8 graph is written.
    assert not (tmp_path / "int8-folded").exists()


def test_int8_asks_the_quantizer_for_8_bit_symmetric_blocks_of_32(monkeypatch, tmp_path):
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.0, "finite": True, "within": True}
    )
    go()
    (config,) = [c[2] for c in calls if c[0] == "quantizer"]
    assert isinstance(config, _Config)
    assert config.kw == {"block_size": 32, "is_symmetric": True, "accuracy_level": 4, "bits": 8}


def test_int8_stops_before_quantizing_when_the_fold_changed_the_graph(monkeypatch, tmp_path):
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.5, "finite": True, "within": False}
    )
    with pytest.raises(ValueError, match="changed the fp32 graph's actions by up to 0.5"):
        go()
    assert "quantizer" not in [c[0] for c in calls]


def test_int8_says_when_the_folded_graph_gave_values_that_are_not_finite(monkeypatch, tmp_path):
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.0, "finite": False, "within": False}
    )
    with pytest.raises(ValueError, match="not finite"):
        go()
    assert "quantizer" not in [c[0] for c in calls]


def test_int8_keeps_what_the_quantizer_warned_of_or_skipped(monkeypatch, tmp_path):
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.0, "finite": True, "within": True}
    )
    log = logging.getLogger(_Quantizer.__module__)

    def process(self: Any) -> None:
        log.info("start to quantize node_MatMul_1 ...")
        log.info("MatMul doesn't have const weight. Skip to quantize")
        log.info("MatMul weight has fewer than 2 dimensions. Skip to quantize.")
        log.error("Unsupported operator Gemm for weight only quantization. Skip quantization.")
        # Every warning is kept whole, however many; skip lines are capped and counted.
        for i in range(60):
            log.warning("warning %d " + "x" * 400, i)
            log.info("MatMul weight has non-unit batch dims [%d]. Skip to quantize.", i)

    monkeypatch.setattr(_Quantizer, "process", process)
    got = go()
    warnings = got["quantizer_warnings"]
    assert warnings[0] == (
        "ERROR: Unsupported operator Gemm for weight only quantization. Skip quantization."
    )
    assert len(warnings) == 61 and len(warnings[-1]) > 400
    assert got["quantizer_skips"][0] == (
        "INFO: MatMul weight has fewer than 2 dimensions. Skip to quantize."
    )
    assert len(got["quantizer_skips"]) == 50 and got["quantizer_skips_dropped"] == 11
    assert got["matmuls_without_weight"] == 1
    fold = _fold(**{})
    fold.update(
        {k: got[k] for k in ("quantizer_warnings", "quantizer_skips", "quantizer_skips_dropped")}
    )
    detail = fold_verdict("int8", fold).detail
    assert "the quantizer said: ERROR: Unsupported operator Gemm" in detail
    assert "warning 59" in detail and "(11 more skip line(s) not kept)" in detail


def test_the_fold_keeps_a_scalar_initializer_a_scalar(monkeypatch):
    np = pytest.importorskip("numpy")
    model = _model(
        [
            _Node("Transpose", ["s"], ["s_t"]),
            _Node("Mul", ["x", "s_t"], ["y"]),
        ],
        [_Tensor("s", np.array(2.0, dtype=np.float32))],
    )
    _fake_onnx(monkeypatch, np)
    assert _script()["fold_constant_transposes"](np, model) == 1
    (folded,) = [t.values for t in model.graph.initializer if t.name == "s_t"]
    assert folded.shape == () and float(folded) == 2.0


def test_the_audit_counts_subgraphs_and_local_functions(monkeypatch):
    np = pytest.importorskip("numpy")
    body = _GraphProto(node=_Repeated([]), initializer=_Repeated([]))

    @dataclass
    class _Branch(_Attr):
        g: Any = None

        def HasField(self, name: str) -> bool:  # noqa: N802 -- protobuf's spelling
            return name == "g" and self.g is not None

    model = _model(
        [
            _Node(
                "If",
                ["c"],
                ["y"],
                attribute=[_Branch("then_branch", g=body), _Branch("else_branch", g=body)],
            ),
            _Node("Loop", ["n"], ["z"], attribute=[_Attr("body", graphs=[body])]),
        ],
        [],
    )
    model.functions = [body]
    _fake_onnx(monkeypatch, np)
    assert _script()["subgraphs"](model) == 4


def test_the_fold_parity_compares_the_two_graphs_in_onnx_runtime(monkeypatch):
    np = pytest.importorskip("numpy")
    outputs = {"fp32.onnx": np.zeros((1, 2, 3)), "folded.onnx": np.full((1, 2, 3), 2e-5)}

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert providers == ["CPUExecutionProvider"]
            self.path = path

        def run(self, names: list[str], feeds: dict[str, Any]) -> list[Any]:
            assert names == ["actions"] and list(feeds) == ["x"]
            return [outputs[self.path]]

    fake = type(sys)("onnxruntime")
    fake.InferenceSession = Session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    class Probe:
        def numpy(self) -> Any:
            return np.zeros(1)

    fold_parity = _script()["fold_parity"]
    got = fold_parity(np, "fp32.onnx", "folded.onnx", ["x"], [(Probe(),)], 1e-4)
    assert got["within"] is True and got["max_abs"] == pytest.approx(2e-5)
    got = fold_parity(np, "fp32.onnx", "folded.onnx", ["x"], [(Probe(),)], 1e-5)
    assert got["within"] is False
    outputs["folded.onnx"] = np.full((1, 2, 3), np.nan)
    got = fold_parity(np, "fp32.onnx", "folded.onnx", ["x"], [(Probe(),)], 1e-4)
    assert got["finite"] is False and got["within"] is False
    outputs["folded.onnx"] = np.zeros((1, 3, 3))
    with pytest.raises(ValueError, match="the folded graph returned"):
        fold_parity(np, "fp32.onnx", "folded.onnx", ["x"], [(Probe(),)], 1e-4)


# ---------------------------------------------------------------------------
# What the mutation run of 2026-12-17 found the tests above did not hold
# ---------------------------------------------------------------------------


def test_the_fold_transposes_by_the_nodes_perm_not_by_reversing_the_axes(monkeypatch):
    # On a 2-D weight perm (1, 0) and reversing the axes agree; on three axes they do not.
    np = pytest.importorskip("numpy")
    w = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    model = _model(
        [
            _Node("Transpose", ["w"], ["w_t"], attribute=[_Attr("perm", [0, 2, 1])]),
            _Node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_Tensor("w", w)],
    )
    _fake_onnx(monkeypatch, np)
    assert _script()["fold_constant_transposes"](np, model) == 1
    (folded,) = [t.values for t in model.graph.initializer if t.name == "w_t"]
    assert folded.shape == (2, 4, 3) and np.array_equal(folded, np.transpose(w, (0, 2, 1)))


def test_a_transpose_of_an_initializer_that_is_also_a_graph_input_is_not_folded(monkeypatch):
    # A graph input may replace the initializer at run time; a folded copy would not follow it.
    np = pytest.importorskip("numpy")
    model = _model(
        [
            _Node("Transpose", ["w"], ["w_t"], attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_Tensor("w", np.ones((2, 3), dtype=np.float32))],
    )
    model.graph.input.append(_Value("w"))
    _fake_onnx(monkeypatch, np)
    assert _script()["fold_constant_transposes"](np, model) == 0
    assert [n.op_type for n in model.graph.node] == ["Transpose", "MatMul"]
    assert [t.name for t in model.graph.initializer] == ["w"]


def test_the_fold_keeps_an_initializer_that_only_a_graph_output_names(monkeypatch):
    np = pytest.importorskip("numpy")
    model = _model(
        [
            _Node("Transpose", ["w"], ["w_t"], attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_Tensor("w", np.ones((2, 3), dtype=np.float32)), _Tensor("c", np.zeros(2))],
        outputs=("y", "c"),
    )
    _fake_onnx(monkeypatch, np)
    assert _script()["fold_constant_transposes"](np, model) == 1
    assert sorted(t.name for t in model.graph.initializer) == ["c", "w_t"]


def test_int8_gives_the_quantizer_the_whole_folded_graph_without_restricting_it(
    monkeypatch, tmp_path
):
    # No node excluded and no operator list: every MatMul with a constant weight is its to take.
    go, calls = _run_int8(
        monkeypatch, tmp_path, {"probe_inputs": 1, "max_abs": 0.0, "finite": True, "within": True}
    )
    go()
    (kw,) = [c[3] for c in calls if c[0] == "quantizer"]
    assert kw == {}


def test_a_fold_that_moved_the_actions_by_a_thousandth_fails():
    # The script's own `within` is not what decides: the host holds the bound.
    assert fold_verdict("int8", _fold(max_abs=1e-3, within=True)).outcome is Outcome.FAILED
    assert fold_verdict("int8", _fold(max_abs=FOLD_TOLERANCE, within=True)).outcome is (
        Outcome.PASSED
    )


def test_a_matmul_reading_a_transpose_of_an_activation_is_not_eligible(monkeypatch):
    # Attention's q @ k^T has no weight to quantize; counting it would ask for a MatMulNBits
    # the quantizer cannot write.
    np = pytest.importorskip("numpy")
    model = _model(
        [
            _Node("MatMul", ["x", "wq"], ["q"], name="q_proj"),
            _Node("Transpose", ["q"], ["q_t"], name="t", attribute=[_Attr("perm", [1, 0])]),
            _Node("MatMul", ["q", "q_t"], ["y"], name="scores"),
        ],
        [_Tensor("wq")],
    )
    _fake_onnx(monkeypatch, np)
    assert _script()["constant_weight_reads"](model, "MatMul") == [("q_proj", "wq")]


def test_the_int8_audit_names_float_weights_of_every_weight_reader(monkeypatch):
    np = pytest.importorskip("numpy")
    fp32 = _model([_Node("MatMul", ["x", "w"], ["y"], name="mm")], [_Tensor("w", dims=(4, 4))])
    nbits = _Node(
        "MatMulNBits",
        ["h", "w_q", "w_s"],
        ["y"],
        name="mm",
        attribute=[_Attr("bits", i=8), _Attr("block_size", i=32)],
    )
    written = _model(
        [
            _Node("Gather", ["emb", "x"], ["e"], name="embed"),
            _Node("Conv", ["e", "k"], ["h"], name="conv"),
            nbits,
        ],
        [
            _Tensor("emb", dims=(10, 4)),
            _Tensor("k", dims=(4, 4, 1, 1)),
            _Tensor("w_q", data_type=2, dims=(4, 1, 32)),
            _Tensor("w_s", dims=(4, 1)),
        ],
    )
    fake = _fake_onnx(monkeypatch, np)
    fake.load = lambda path, load_external_data: fp32 if path == "fp32.onnx" else written
    got = _script()["nbits_coverage"]("fp32.onnx", "int8.onnx")
    assert got["float_weights_by_op"] == {"Conv": ["k"], "Gather": ["emb"]}


def test_the_dtype_audit_counts_matmulnbits_as_a_quantization_operator(monkeypatch):
    np = pytest.importorskip("numpy")
    model = _model(
        [
            _Node("MatMulNBits", ["x", "w_q", "w_s"], ["h"]),
            _Node("MatMul", ["h", "h"], ["y"]),
        ],
        [_Tensor("w_q", data_type=2), _Tensor("w_s")],
    )
    fake = _fake_onnx(monkeypatch, np, model)
    names = {1: "FLOAT", 2: "UINT8"}
    fake.TensorProto.DataType = type("DataType", (), {"Name": staticmethod(names.__getitem__)})
    got = _script()["audit"]("int8.onnx")
    assert got["quant_ops"] == 1 and got["quant_ops_by_type"] == {"MatMulNBits": 1}
    assert got["initializers_by_dtype"] == {"FLOAT": 1, "UINT8": 1}
    assert got["unquantized_matmul_gemm"] == 1


def test_the_int8_answer_carries_the_coverage_of_the_fp32_graph(tmp_path):
    np = pytest.importorskip("numpy")
    script = _script()
    seen: list[Any] = []
    script["int8"] = lambda np, spec, src, dst, names, probes: {"transposes_folded": 3}
    script["parity"] = lambda *args: {"probe_inputs": 1}
    script["audit"] = lambda path: {"quant_ops": 1}

    def coverage(src: Any, path: Any) -> dict[str, Any]:
        seen.append((src, path))
        return {"eligible_matmuls": 1}

    script["nbits_coverage"] = coverage
    spec = {"dirs": {"fp32": str(tmp_path / "fp32"), "int8": str(tmp_path / "int8")}, "seed": 0}
    got = script["recipe_answer"](spec, "int8", None, np, None, ["x"], [()], [], 7)
    assert got["dtype_audit"] == {"quant_ops": 1, "eligible_matmuls": 1}
    assert got["fold"] == {"transposes_folded": 3}
    assert seen == [(tmp_path / "fp32" / "model.onnx", tmp_path / "int8" / "model.onnx")]
