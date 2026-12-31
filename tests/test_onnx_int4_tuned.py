"""`convert onnx --recipe int4-tuned` (`onnx_convert`, `int4_onnx`), driven against
`test_onnx_convert`'s stand-in for the builder, with GPTQ, the tuning and the writer stood in for
too (`TunedRun`): each is a script in the ONNX environment that needs torch, a GPU or onnx, which
the test environment does not have. The writer's script runs for real on a small graph in
`test_the_writer_*` where `onnx` is installed.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_onnx_convert import (  # noqa: F401
    QWEN35_4B_TUNED_CONFIG,
    FakeRun,
    _checkpoint,
    _checks,
    _detail_of,
    _home_elsewhere,
    _record,
    _report,
    _request,
    provisions,
)

from litetune import envs, int4_gptq, int4_onnx, int4_resume, int4_tune, onnx_convert
from litetune.checks import Outcome
from litetune.onnx_convert import GENAI_CONFIG, run_onnx_export

TUNING = {
    "tuned": True,
    "device": "cuda",
    "steps": 400,
    "fit_rows": 768,
    "choose_rows": 96,
    "layers": 4,
    "norms": 3,
    "biases": 0,
    "kl_before": 0.3,
    "kl_after": 0.1,
}


@dataclass
class TunedRun(FakeRun):
    """`FakeRun`, and the scripts `int4-tuned` adds: the GPU check, GPTQ, the tuning, the writer."""

    probe_answer_gpu: dict[str, Any] = field(
        default_factory=lambda: {"method": "tuned", "device": "cuda"}
    )
    gptq_answer: dict[str, Any] = field(
        default_factory=lambda: {"method": "gptq", "language_model": "model", "grid_keys": {}}
    )
    tune_answer: dict[str, Any] = field(
        default_factory=lambda: {"method": "tuned", "tuning": TUNING}
    )
    write_answer: dict[str, Any] = field(
        default_factory=lambda: {
            "passed": True,
            "nodes_4bit": 72,
            "nodes_written": 72,
            "weights": 126,
            "norms": 109,
            "biases": 0,
        }
    )
    gptq_specs: list[dict[str, Any]] = field(default_factory=list)
    tune_specs: list[dict[str, Any]] = field(default_factory=list)
    gpu_probes: list[dict[str, Any]] = field(default_factory=list)
    writes: list[list[str]] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        name = Path(args[1]).name if len(args) > 1 and args[0] == "python" else ""
        if name == "litetune_int4_tune.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            if spec["mode"] == "probe":
                self.gpu_probes.append(spec)
                Path(args[3]).write_text(json.dumps(self.probe_answer_gpu), encoding="utf-8")
                return subprocess.CompletedProcess(args, 0, "", "")
            self.tune_specs.append(spec | {"timeout": timeout})
            if self.tune_answer.get("method") == "tuned":
                out = Path(spec["out"])
                out.mkdir(parents=True, exist_ok=True)
                (out / int4_tune.TUNED_ONNX_NAME).write_bytes(b"tuned")
            Path(args[3]).write_text(json.dumps(self.tune_answer), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if name == "litetune_gptq.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.gptq_specs.append(spec | {"timeout": timeout})
            if self.gptq_answer.get("method") == "gptq":
                out = Path(spec["out"])
                out.mkdir(parents=True, exist_ok=True)
                (out / int4_gptq.CODES_NAME).write_bytes(b"codes")
            Path(args[3]).write_text(json.dumps(self.gptq_answer), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if name == int4_onnx.SCRIPT_NAME:
            self.writes.append(list(args))
            Path(args[5]).write_text(json.dumps(self.write_answer), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout=timeout, env=env, **kwargs)


@pytest.fixture
def run(monkeypatch, provisions, tmp_path) -> TunedRun:  # noqa: F811
    fake = TunedRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)
    return fake


def _model(tmp_path: Path, record: dict[str, Any] | None = None, config: Any = None) -> Path:
    """A checkpoint `tune` wrote, with its training split recorded beside it."""
    split = tmp_path / "train.jsonl"
    split.write_text(
        "".join(json.dumps({"prompt": f"p{i}", "completion": "c"}) + "\n" for i in range(40)),
        encoding="utf-8",
    )
    model = (
        _checkpoint(tmp_path, record or _record())
        if config is None
        else _checkpoint(tmp_path, record or _record(), config=config)
    )
    (tmp_path / int4_gptq.TRAIN_CONFIG).write_text(
        json.dumps({"model_dir": str(model), "data": str(split)}), encoding="utf-8"
    )
    return model


def _not_passed(result) -> list[tuple[str, str]]:
    every = [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]
    return [(c.name, c.detail) for c in every if c.outcome is not Outcome.PASSED]


def test_int4_tuned_is_a_recipe_built_as_int4_is():
    assert onnx_convert.RECIPES["int4-tuned"] == "int4"
    assert onnx_convert.RECIPE_OPTIONS["int4-tuned"] == onnx_convert.RECIPE_OPTIONS["int4"]
    assert onnx_convert.variants(("int4-tuned",)) == (
        ("cpu", "int4-tuned"),
        ("cuda", "int4-tuned"),
        ("webgpu", "int4-tuned"),
    )


def test_without_a_gpu_nothing_is_built_and_gptq_never_runs(run, tmp_path):
    run.probe_answer_gpu = {"method": "not_tuned", "reason": "no CUDA device, no MPS"}
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4", "int4-tuned")))

    assert result.outcome is not Outcome.PASSED
    assert _checks(result)[int4_tune.CHECK_NAME] == "could_not_check"
    assert _detail_of(result, int4_tune.CHECK_NAME) == "no CUDA device, no MPS"
    assert run.builds == [] and run.gptq_specs == [] and run.tune_specs == []
    assert result.not_attempted == ("int4", "int4-tuned")
    assert not list((tmp_path / "out").glob("*-int4*"))


def test_no_gpu_is_asked_for_without_the_recipe(run, tmp_path):
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert run.gpu_probes == [] and run.gptq_specs == [] and run.tune_specs == []


def test_one_gptq_and_one_tuning_serve_every_provider_and_each_folder_is_written(run, tmp_path):
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned",)))

    assert result.outcome is Outcome.PASSED, _not_passed(result)
    assert len(run.gptq_specs) == 1 and len(run.tune_specs) == 1
    assert run.gptq_specs[0]["grid"] == int4_gptq.ONNX_GRID
    assert run.gptq_specs[0]["block"] == int4_gptq.ONNX_BLOCK == 32
    assert run.gptq_specs[0]["dense"] == []
    assert run.tune_specs[0]["target"] == int4_gptq.ONNX_GRID
    # Built as int4: -p int4 and k_quant_last, once per provider.
    assert [b["argv"][8] for b in run.builds] == ["int4"] * 3
    assert [b["argv"][-1] for b in run.builds] == ["algo_config=k_quant_last"] * 3
    # The writer ran on each staging folder with the one tuned file.
    tuned = Path(run.tune_specs[0]["out"]) / int4_tune.TUNED_ONNX_NAME
    assert [Path(w[3]) for w in run.writes] == [tuned] * 3
    assert all(".int4-tuned.partial-" in w[2] or "-int4-tuned.partial-" in w[2] for w in run.writes)
    for variant in ("cpu-int4-tuned", "cuda-int4-tuned", "webgpu-int4-tuned"):
        report, _ = _report(tmp_path, variant)
        assert report["recipe"] == "int4-tuned"
        name = int4_onnx.WRITE_CHECK.format(variant=variant)
        detail = next(c["detail"] for c in report["checks"] if c["name"] == name)
        assert detail.startswith("72 of the graph's 72 4-bit MatMulNBits nodes")
        assert (
            "KL to the float model on the 96 held-back rows that chose the step, "
            "0.30000 before, 0.10000 after"
        ) in detail
        # The tuning modelled the CPU provider's arithmetic; a GPU folder's check says so.
        assert ("CPU provider's arithmetic" in detail) is (variant != "cpu-int4-tuned")
    config = json.loads((tmp_path / "out" / "webgpu-int4-tuned" / GENAI_CONFIG).read_text())
    # int4-tuned is int4's graph: no float32 sums on WebGPU (`ACCUMULATED_PRECISIONS`).
    assert config["model"]["decoder"]["session_options"]["provider_options"] == [{"webgpu": {}}]
    assert result.as_dict()["tuning"] == TUNING
    # GPTQ's and the tuning's work does not stay in the output directory.
    assert not (tmp_path / "out" / int4_gptq.WORK_DIR_NAME).exists()


def test_a_tuning_that_gains_too_little_builds_no_tuned_folder_and_int4_still(run, tmp_path):
    run.tune_answer = {
        "method": "not_tuned",
        "reason": "tuning moved the KL from 0.30000 to 0.29000, less than 10% nearer",
        "tuning": {"tuned": False, "kl_before": 0.3, "kl_after": 0.29},
    }
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4", "int4-tuned")))

    assert sorted(p.name for p in (tmp_path / "out").iterdir() if not p.name.startswith(".")) == [
        "cpu-int4",
        "cuda-int4",
        "webgpu-int4",
    ]
    assert run.writes == []
    assert [b["argv"][8] for b in run.builds] == ["int4"] * 3
    said = int4_tune.tuned_limitation(run.tune_answer["reason"])
    assert said in result.limitations
    tuned_checks = [c for e in result.exports if e.recipe == "int4-tuned" for c in e.checks.checks]
    assert [c.outcome.value for c in tuned_checks] == ["could_not_check"] * 3
    assert all(c.detail == said for c in tuned_checks)
    # A tuning that ran and gained too little finished: nothing is left for a rerun.
    assert not (tmp_path / "out" / int4_gptq.WORK_DIR_NAME).exists()


def test_a_write_that_fails_publishes_nothing_for_that_recipe(run, tmp_path):
    run.write_answer = {"passed": False, "reason": "7 tuned weights are in no 4-bit node"}
    model = _model(tmp_path)
    result = run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))

    assert result.outcome is Outcome.FAILED, result.as_dict()
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.endswith("int4-tuned")]
    name = int4_onnx.WRITE_CHECK.format(variant="cpu-int4-tuned")
    assert _checks(result)[name] == "failed"
    assert _detail_of(result, name) == "7 tuned weights are in no 4-bit node"
    # GPTQ finished: its result stays for the rerun, which does not run it again.
    store = int4_resume.Store(tmp_path / "out").folder
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1
    run.write_answer = TunedRun().write_answer
    again = run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    assert again.outcome is Outcome.PASSED, _not_passed(again)
    assert len(run.gptq_specs) == 1
    assert not (tmp_path / "out" / int4_gptq.WORK_DIR_NAME).exists()


def test_a_tuning_that_did_not_finish_keeps_gptqs_result_for_the_rerun(run, tmp_path):
    run.tune_answer = {"method": "unfinished", "reason": "CUDA out of memory"}
    model = _model(tmp_path)
    run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    store = int4_resume.Store(tmp_path / "out").folder
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1

    run.tune_answer = TunedRun().tune_answer
    again = run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    assert again.outcome is Outcome.PASSED, _not_passed(again)
    assert len(run.gptq_specs) == 1  # GPTQ did not run again
    assert not (tmp_path / "out" / int4_gptq.WORK_DIR_NAME).exists()


def test_a_convert_without_int4_tuned_leaves_what_a_failed_one_kept(run, tmp_path):
    run.tune_answer = {"method": "unfinished", "reason": "CUDA out of memory"}
    model = _model(tmp_path)
    run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    store = int4_resume.Store(tmp_path / "out").folder
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1

    other = run_onnx_export(_request(model, tmp_path, recipes=("int4",)))
    assert {e.recipe for e in other.exports} == {"int4"}, other.as_dict()
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1


def test_a_convert_interrupted_after_int4_tuned_passed_keeps_the_store(run, tmp_path, monkeypatch):
    from litetune import onnx_convert

    original = onnx_convert._build_one
    built: list[str] = []

    def interrupted_second(request, result, export, *args, **kwargs):
        built.append(export.recipe)
        if export.recipe != "int4-tuned":
            raise KeyboardInterrupt
        return original(request, result, export, *args, **kwargs)

    monkeypatch.setattr(onnx_convert, "_build_one", interrupted_second)
    with pytest.raises(KeyboardInterrupt):
        run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned", "int4")))
    assert built[0] == "int4-tuned" and built[-1] == "int4"
    store = int4_resume.Store(tmp_path / "out").folder
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1


def test_a_tuning_step_that_raised_keeps_gptqs_result(run, tmp_path, monkeypatch):
    def raised(*args, **kwargs):
        raise RuntimeError("a bug in the tuning step's caller")

    monkeypatch.setattr(int4_tune, "run_tune", raised)
    run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned",)))
    store = int4_resume.Store(tmp_path / "out").folder
    assert len(list(store.glob(f"*/{int4_resume.COMPLETE_NAME}"))) == 1


def test_gptq_that_did_not_run_leaves_nothing_to_tune(run, tmp_path):
    run.gptq_answer = {"method": "round_to_nearest", "reason": "no stack of decoder layers"}
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned",)))

    assert run.tune_specs == [] and run.writes == []
    assert any("GPTQ did not run: no stack of decoder layers" in t for t in result.limitations)
    assert result.outcome is not Outcome.PASSED


# ---------------------------------------------------------------------------
# The writer's script, for real, on a small graph
# ---------------------------------------------------------------------------


def _bf16(np, x):
    "`x` rounded to bfloat16 and back, as the builder adds Gemma's 1 to a bf16 checkpoint's norm."
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return bits.view(np.float32)


def _tiny_graph(
    np,
    onnx,
    folder: Path,
    rng,
    *,
    biases: bool = False,
    fp16: bool = False,
    zero_points: bool = True,
    extra_node: bool = False,
    ones_norm: bool = False,
) -> dict[str, Any]:
    """Two decoder layers as the builder writes them: q, k and v packed into one 4-bit node, o
    alone; a norm per layer stored as 1 + w (Gemma's); a final norm outside the layers.
    `biases`: q, k and v with biases, packed into one initializer as the builder packs Qwen's,
    q's all zero. `fp16`: scales and norms in float16, as a CUDA or WebGPU graph holds them.
    `extra_node`: a 4-bit node of a layer no tuned weight has the shape of. `ones_norm`: a norm
    of all ones beside q's zero bias, of its size. Returns the float model's weights, as
    `tuned.safetensors` names them."""
    from onnx import TensorProto, helper, numpy_helper

    hidden, block = 64, 32
    flt = np.float16 if fp16 else np.float32
    inits, nodes, model = [], [], {}
    x = "x"
    for layer in range(2):
        for part, n in (("q", 64), ("k", 32), ("v", 32), ("o", 64)):
            model[f"model.layers.{layer}.self_attn.{part}_proj"] = (
                rng.standard_normal((n, hidden)).astype(np.float32) * 0.1
            )
        # Large, as Gemma 3's are (15.06 in gemma-3-270m-it), so that 1 + w in bfloat16 is not
        # 1 + w.
        norm = (rng.standard_normal(hidden) * 8 + 12).astype(np.float32)
        model[f"norm:model.layers.{layer}.input_layernorm"] = norm
        stored = _bf16(np, norm + 1)
        assert not np.array_equal(stored, norm + 1)
        inits.append(
            numpy_helper.from_array(
                stored.astype(flt), f"model.layers.{layer}.input_layernorm.weight"
            )
        )
        if biases:
            parts = []
            for part, n in (("q", 64), ("k", 32), ("v", 32)):
                b = (
                    np.zeros(n, np.float32)
                    if part == "q"
                    else (rng.standard_normal(n) * 0.1).astype(np.float32)
                )
                model[f"bias:model.layers.{layer}.self_attn.{part}_proj"] = b
                parts.append(b)
            inits.append(
                numpy_helper.from_array(
                    np.concatenate(parts).astype(flt),
                    f"model.layers.{layer}.attn.qkv_proj.Add.bias",
                )
            )
        if ones_norm:
            inits.append(
                numpy_helper.from_array(
                    np.ones(64, flt), f"model.layers.{layer}.post_feedforward_layernorm.weight"
                )
            )
        for name, members in (("qkv_proj", ("q", "k", "v")), ("o_proj", ("o",))):
            w = np.concatenate([model[f"model.layers.{layer}.self_attn.{m}_proj"] for m in members])
            n = w.shape[0]
            # The builder's own int4 of it: min-max per block with a zero point.
            b = w.reshape(n, -1, block)
            lo, hi = np.minimum(b.min(-1), 0), np.maximum(b.max(-1), 0)
            s = ((hi - lo) / 15).astype(np.float32)
            z = np.clip(np.rint(-lo / s), 0, 15).astype(np.uint8)
            q = np.clip(np.rint(b / s[..., None]) + z[..., None], 0, 15).astype(np.uint8)
            q = q.reshape(n, -1)
            packed = (q[:, 0::2] | (q[:, 1::2] << 4)).reshape(n, hidden // block, block // 2)
            zp = z[:, 0::2] | (z[:, 1::2] << 4)
            base = f"model.layers.{layer}.attn.{name}.MatMulNBits"
            inits += [
                numpy_helper.from_array(packed, base + ".qweight"),
                numpy_helper.from_array(s.reshape(-1).astype(flt), base + ".scales"),
            ]
            ins = [x, base + ".qweight", base + ".scales"]
            if zero_points:
                inits.append(numpy_helper.from_array(zp.reshape(-1), base + ".qzeros"))
                ins.append(base + ".qzeros")
            out = f"/model/layers.{layer}/attn/{name}/output"
            nodes.append(
                helper.make_node(
                    "MatMulNBits",
                    ins,
                    [out],
                    name=f"/model/layers.{layer}/attn/{name}/MatMul_Q4",
                    domain="com.microsoft",
                    K=hidden,
                    N=n,
                    bits=4,
                    block_size=block,
                    accuracy_level=4,
                )
            )
    if extra_node:
        base = "model.layers.1.mlp.gate_proj.MatMulNBits"
        inits += [
            numpy_helper.from_array(np.zeros((48, 2, 16), np.uint8), base + ".qweight"),
            numpy_helper.from_array(np.ones(96, flt), base + ".scales"),
            numpy_helper.from_array(np.zeros(48, np.uint8), base + ".qzeros"),
        ]
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [x, base + ".qweight", base + ".scales", base + ".qzeros"],
                ["/model/layers.1/mlp/gate_proj/output"],
                name="/model/layers.1/mlp/gate_proj/MatMul_Q4",
                domain="com.microsoft",
                K=hidden,
                N=48,
                bits=4,
                block_size=block,
                accuracy_level=4,
            )
        )
    final = (rng.standard_normal(hidden) * 0.1).astype(np.float32)
    model["norm:model.norm"] = final
    inits.append(
        numpy_helper.from_array(
            (final + 1).astype(flt), "model.layers.2.final_norm_layernorm.weight"
        )
    )
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden])],
        [helper.make_tensor_value_info(nodes[-1].output[0], TensorProto.FLOAT, [1, hidden])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)])
    folder.mkdir(parents=True)
    onnx.save_model(
        m,
        str(folder / "model.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    return model


def _tuned_file(np, model: dict[str, Any], path: Path, rng, shuffle: bool = False) -> dict:
    """What the tuning writes for `model`: GPTQ-like codes at new scales, norms moved."""
    from safetensors.numpy import save_file

    tensors, want = {}, {}
    names = [k for k in model if not k.startswith(("norm:", "bias:"))]
    if shuffle:
        names = names[::-1]
    for name in names:
        w = model[name]
        n = w.shape[0]
        b = w.reshape(n, -1, 32)
        lo, hi = np.minimum(b.min(-1), 0), np.maximum(b.max(-1), 0)
        s = ((hi - lo) / 15).astype(np.float32)
        z = np.clip(np.rint(-lo / s), 0, 15).astype(np.uint8)
        q = np.clip(np.rint(b / s[..., None]) + z[..., None], 0, 15).astype(np.uint8).reshape(n, -1)
        s = (s * (1 + rng.uniform(-0.05, 0.05, s.shape))).astype(np.float32)
        tensors[f"weight:{name}.codes"], tensors[f"weight:{name}.scales"] = q, s
        tensors[f"weight:{name}.zeros"] = z
        want[name] = (q, s, z)
    for key in [k for k in model if k.startswith("norm:")]:
        name = key[len("norm:") :]
        tensors[f"norm:{name}"] = (model[key] + 0.01).astype(np.float32)
        tensors[f"norm_before:{name}"] = model[key]
        want["norm:" + name] = tensors[f"norm:{name}"]
    for key in [k for k in model if k.startswith("bias:")]:
        name = key[len("bias:") :]
        tensors[f"bias:{name}"] = (model[key] + rng.uniform(0.01, 0.02, model[key].shape)).astype(
            np.float32
        )
        tensors[f"bias_before:{name}"] = model[key]
        want["bias:" + name] = tensors[f"bias:{name}"]
    save_file(tensors, str(path))
    return want


def _run_writer(
    tmp_path: Path,
    folder: Path,
    tuned: Path,
    source: str | None = None,
    head_sha256: str | None = None,
) -> dict:
    import sys

    script = tmp_path / int4_onnx.SCRIPT_NAME
    script.write_text(source or int4_onnx.writer_script(), encoding="utf-8")
    result = tmp_path / "write.json"
    argv = [sys.executable, str(script), str(folder), str(tuned), str(tmp_path / "w"), str(result)]
    proc = subprocess.run(
        argv + ([head_sha256] if head_sha256 else []),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(result.read_text(encoding="utf-8"))


@pytest.mark.parametrize("shuffle", [False, True])
def test_the_writer_puts_each_tuned_weight_and_norm_where_it_belongs(tmp_path, shuffle):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")
    from onnx import numpy_helper

    rng = np.random.default_rng(0)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng)
    want = _tuned_file(np, model, tmp_path / "tuned.safetensors", rng, shuffle)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is True, said
    assert (said["nodes_4bit"], said["nodes_written"], said["weights"], said["norms"]) == (
        4,
        4,
        8,
        3,
    )
    g = onnx.load(str(folder / "model.onnx"), load_external_data=True)
    inits = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer}
    for layer in range(2):
        base = f"model.layers.{layer}.attn.qkv_proj.MatMulNBits"
        parts = [want[f"model.layers.{layer}.self_attn.{p}_proj"] for p in ("q", "k", "v")]
        q = inits[base + ".qweight"].reshape(128, -1)
        codes = np.stack([q & 0xF, q >> 4], -1).reshape(128, -1)
        assert np.array_equal(codes, np.concatenate([p[0] for p in parts]))
        assert np.array_equal(
            inits[base + ".scales"], np.concatenate([p[1] for p in parts]).reshape(-1)
        )
        norm = want[f"norm:model.layers.{layer}.input_layernorm"]
        assert np.allclose(inits[f"model.layers.{layer}.input_layernorm.weight"], norm + 1)
    assert np.allclose(
        inits["model.layers.2.final_norm_layernorm.weight"], want["norm:model.norm"] + 1
    )


def _with_head8(np, onnx, folder: Path, rng) -> str:
    """Add the builder's 8-bit `/lm_head/MatMul` to `folder`'s graph; the sha256 of its codes."""
    import hashlib

    from onnx import helper, numpy_helper

    g = onnx.load(str(folder / "model.onnx"), load_external_data=True)
    codes = rng.integers(0, 256, (96, 2, 32), dtype=np.uint8)
    base = "lm_head.MatMul.weight"
    g.graph.initializer.extend(
        [
            numpy_helper.from_array(codes, base + "_Q8G32"),
            numpy_helper.from_array(np.ones(192, np.float32), base + "_scale"),
        ]
    )
    g.graph.node.append(
        helper.make_node(
            "MatMulNBits",
            ["x", base + "_Q8G32", base + "_scale"],
            ["/lm_head/output"],
            name="/lm_head/MatMul_Q8",
            domain="com.microsoft",
            K=64,
            N=96,
            bits=8,
            block_size=32,
            accuracy_level=4,
        )
    )
    (folder / "model.onnx.data").unlink()
    onnx.save_model(
        g,
        str(folder / "model.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    return hashlib.sha256(codes.tobytes()).hexdigest()


@pytest.mark.parametrize("same", [True, False])
def test_the_writer_holds_the_folders_lm_head_to_the_codes_the_tuning_read(tmp_path, same):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")

    rng = np.random.default_rng(2)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng)
    sha = _with_head8(np, onnx, folder, rng)
    _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)
    before = (folder / "model.onnx.data").read_bytes()

    said = _run_writer(
        tmp_path, folder, tmp_path / "tuned.safetensors", head_sha256=sha if same else "0" * 64
    )

    if same:
        assert said["passed"] is True, said
    else:
        assert said == {
            "passed": False,
            "reason": "/lm_head/MatMul_Q8's 8-bit codes are not the ones the tuning read",
        }
        assert (folder / "model.onnx.data").read_bytes() == before


def test_the_writer_refuses_a_folder_without_the_lm_head_the_tuning_read(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")

    rng = np.random.default_rng(3)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng)
    _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors", head_sha256="0" * 64)

    assert said == {
        "passed": False,
        "reason": "0 8-bit output projections in the graph, where the tuning read one",
    }


def test_the_writer_stops_when_a_tuned_weight_is_in_no_node(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")

    rng = np.random.default_rng(1)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng)
    # A weight of a third layer the graph does not have.
    model["model.layers.5.self_attn.o_proj"] = model["model.layers.0.self_attn.o_proj"]
    _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)
    before = (folder / "model.onnx.data").read_bytes()

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is False
    assert (
        said["reason"]
        == "1 tuned weights are in no 4-bit node (first: model.layers.5.self_attn.o_proj)"
    )
    assert (folder / "model.onnx.data").read_bytes() == before


def test_where_the_rows_are_stays_out_of_a_published_report(run, tmp_path):
    model = _model(tmp_path)
    split = str((tmp_path / "train.jsonl").absolute())
    run.tune_answer = {
        "method": "not_tuned",
        "reason": f"12 rows to tune on in {split}, fewer than 64",
        "tuning": {"tuned": False},
    }
    result = run_onnx_export(_request(model, tmp_path, recipes=("int4", "int4-tuned")))

    assert any(split in t for t in result.limitations)
    _, text = _report(tmp_path, "cpu-int4")
    assert split not in text
    assert onnx_convert.PATH_LEFT_OUT in json.loads(text)["limitations"]


@pytest.mark.usefixtures("_home_elsewhere")
@pytest.mark.parametrize(
    "record, quoted",
    [
        # A split recorded by an absolute path that is not on this machine.
        (
            {"data": "/litetune-no-such-folder/splits/train.jsonl"},
            "/litetune-no-such-folder/splits/train.jsonl",
        ),
        # A relative one, quoted as it resolves beside the record.
        ({"data": "splits/train.jsonl"}, "splits/train.jsonl"),
        # The record of another checkpoint, which names that checkpoint's folder.
        (
            {"model_dir": "/litetune-no-such-folder/other", "data": "train.jsonl"},
            "/litetune-no-such-folder/other",
        ),
        # A record that cannot be read: the reason names only the record's own file.
        (None, int4_gptq.TRAIN_CONFIG),
    ],
)
def test_a_reason_the_records_give_stays_out_of_a_published_report(run, tmp_path, record, quoted):
    model = _checkpoint(tmp_path, _record())
    config = "{" if record is None else json.dumps({"model_dir": str(model), **record})
    (tmp_path / int4_gptq.TRAIN_CONFIG).write_text(config, encoding="utf-8")
    result = run_onnx_export(_request(model, tmp_path, recipes=("int4", "int4-tuned")))

    # As the record spells it, or as `Path` does on this system (Windows: backslashes).
    spellings = {quoted, str(Path(quoted))}
    assert any(q in t for q in spellings for t in result.limitations)
    assert any(str(tmp_path) in t for t in result.limitations)
    _, text = _report(tmp_path, "cpu-int4")
    assert not any(q in text or json.dumps(q)[1:-1] in text for q in spellings)
    assert str(tmp_path) not in text
    assert onnx_convert.PATH_LEFT_OUT in json.loads(text)["limitations"]


def test_what_the_builder_keeps_in_float_is_left_off_gptqs_grid(run, tmp_path):
    # Qwen 3.5's linear-attention gates: the builder never quantizes them, so neither GPTQ nor
    # the tuning's student may treat them as 4-bit.
    model = _model(
        tmp_path,
        _record(base_model="Qwen/Qwen3.5-4B", enable_thinking=False),
        QWEN35_4B_TUNED_CONFIG,
    )
    run_onnx_export(_request(model, tmp_path, recipes=("int4-tuned",)))
    assert run.gptq_specs, "GPTQ never started"
    assert run.gptq_specs[0]["dense"] == ["linear_attn.in_proj_a", "linear_attn.in_proj_b"]


@pytest.mark.parametrize(
    "family",
    ["gemma-4-e2b", "gemma-4-e4b", "gemma-4-31b", "nemotron-3.5-bolt-e2b", "nemotron-3.5-bolt-e4b"],
)
def test_gemma4s_per_layer_projection_and_its_norm_are_kept_as_mobius_builds_them(family):
    # mobius builds both into the embedding graph from the float checkpoint, which the tuned
    # weights' writer does not touch: GPTQ and the tuning must leave them as the float model's.
    assert onnx_convert._dense(family) == (
        "per_layer_model_projection",
        "per_layer_projection_norm",
    )


def test_a_caller_whose_graph_uses_another_block_gets_gptq_on_that_block(run, tmp_path):
    model = _model(tmp_path)
    request = _request(model, tmp_path, recipes=("int4-tuned",))
    request.build_env.provision()
    source = int4_gptq.calibration_source(str(model), None)
    int4_gptq.run_gptq(
        request.build_env,
        str(model),
        source,
        tmp_path / "gptq",
        rendering={},
        untie_head=False,
        timeout=None,
        grid=int4_gptq.ONNX_GRID,
        block=16,
    )
    assert run.gptq_specs[-1]["grid"] == int4_gptq.ONNX_GRID
    assert run.gptq_specs[-1]["block"] == 16


def test_a_smolvla_policy_is_told_its_int4_is_tuned_already():
    from litetune import vla_convert

    said = vla_convert.vla_recipe_problem(("int4", "int4-tuned"))
    assert said is not None and "is tuned already" in said and "--recipe int4" in said


def _writer_case(tmp_path, seed=2, **graph):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")
    rng = np.random.default_rng(seed)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng, **graph)
    want = _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)
    return np, onnx, folder, want


@pytest.mark.posix
def test_the_folder_keeps_the_builders_file_modes(tmp_path):
    _, _, folder, _ = _writer_case(tmp_path)
    for f in folder.iterdir():
        f.chmod(0o644)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is True, said
    assert {f.name: f.stat().st_mode & 0o777 for f in folder.iterdir()} == {
        f.name: 0o644 for f in folder.iterdir()
    }


@pytest.mark.parametrize("fp16", [False, True])
def test_packed_biases_are_written_in_their_run_order_and_read_back(tmp_path, fp16):
    np, onnx, folder, want = _writer_case(tmp_path, biases=True, fp16=fp16, ones_norm=True)
    from onnx import numpy_helper

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is True, said
    assert (said["biases"], said["norms"]) == (6, 3)
    g = onnx.load(str(folder / "model.onnx"), load_external_data=True)
    inits = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer}
    for layer in range(2):
        packed = np.concatenate(
            [want[f"bias:model.layers.{layer}.self_attn.{p}_proj"] for p in ("q", "k", "v")]
        )
        got = inits[f"model.layers.{layer}.attn.qkv_proj.Add.bias"]
        assert got.dtype == (np.float16 if fp16 else np.float32)
        assert np.array_equal(got, packed.astype(got.dtype))
        # q's bias was zero and the ones norm beside it is one away: it stays the builder's.
        assert np.array_equal(
            inits[f"model.layers.{layer}.post_feedforward_layernorm.weight"], np.ones(64, got.dtype)
        )
    scales = inits["model.layers.0.attn.o_proj.MatMulNBits.scales"]
    assert scales.dtype == (np.float16 if fp16 else np.float32)


def test_a_write_that_does_not_read_back_from_the_file_stops_the_step(tmp_path):
    np, onnx, folder, _ = _writer_case(tmp_path)
    original = "    return (padded[:, 0::2] | (padded[:, 1::2] << 4)).astype(np.uint8)"
    source = int4_onnx.writer_script()
    assert source.count(original) == 1
    broken = source.replace(
        original,
        "    out = (padded[:, 0::2] | (padded[:, 1::2] << 4)).astype(np.uint8)\n"
        "    out.flat[0] ^= 1\n"
        "    return out",
    )

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors", broken)

    assert said["passed"] is False and "does not read back as written" in said["reason"]


def test_a_decoder_node_no_tuned_weight_fits_stops_the_step(tmp_path):
    _, _, folder, _ = _writer_case(tmp_path, extra_node=True)
    before = (folder / "model.onnx.data").read_bytes()

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is False
    assert said["reason"].startswith("/model/layers.1/mlp/gate_proj/MatMul_Q4 is a 4-bit node")
    assert (folder / "model.onnx.data").read_bytes() == before


def test_a_graph_without_zero_points_is_refused_with_its_reason(tmp_path):
    _, _, folder, _ = _writer_case(tmp_path, zero_points=False)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is False and "has no zero points" in said["reason"]


def test_a_tuned_norm_with_no_initializer_stops_the_step(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")
    rng = np.random.default_rng(3)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng)
    model["norm:model.layers.1.post_attention_layernorm"] = (rng.standard_normal(64) * 3).astype(
        np.float32
    )
    _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is False
    assert said["reason"] == (
        "1 tuned norms or biases are in no initializer (first: "
        "model.layers.1.post_attention_layernorm)"
    )


def test_litetune_device_reaches_the_gpu_check_and_the_tuning(run, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned",)))
    assert run.gpu_probes[0]["settings"]["device"] == "cpu"
    assert run.tune_specs[0]["settings"]["device"] == "cpu"


@pytest.mark.parametrize("limit", [None, 7200])
def test_gptq_and_the_tuning_take_the_time_limit_given_and_none_without(run, tmp_path, limit):
    request = _request(_model(tmp_path), tmp_path, recipes=("int4-tuned",), tune_timeout_s=limit)
    run_onnx_export(request)
    assert run.gptq_specs[0]["timeout"] == limit and run.tune_specs[0]["timeout"] == limit


def test_a_writer_that_could_not_run_is_unchecked_not_failed(run, tmp_path, monkeypatch):
    def gone(*args, **kwargs):
        return int4_onnx.Written(False, "no result within 60 s", ran=False)

    monkeypatch.setattr(int4_onnx, "write_tuned", gone)
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4-tuned",)))
    name = int4_onnx.WRITE_CHECK.format(variant="cpu-int4-tuned")
    check = next(c for e in result.exports for c in e.checks.checks if c.name == name)
    assert check.outcome is Outcome.UNCHECKED and "no result within 60 s" in check.detail


def test_a_crash_in_gptq_leaves_int4_built(run, tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise MemoryError("no room")

    monkeypatch.setattr(int4_gptq, "run_gptq", crash)
    result = run_onnx_export(_request(_model(tmp_path), tmp_path, recipes=("int4", "int4-tuned")))
    built = sorted(p.name for p in (tmp_path / "out").iterdir() if not p.name.startswith("."))
    assert built == ["cpu-int4", "cuda-int4", "webgpu-int4"]
    assert any("MemoryError: no room" in t for t in result.limitations)


def test_a_bias_the_graph_does_not_hold_is_not_written_into_a_norm_one_away(tmp_path):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("safetensors")
    rng = np.random.default_rng(5)
    folder = tmp_path / "folder"
    model = _tiny_graph(np, onnx, folder, rng, ones_norm=True)
    # o's bias, zero, and in no initializer: the norm of ones beside it is not it.
    model["bias:model.layers.0.self_attn.o_proj"] = np.zeros(64, np.float32)
    _tuned_file(np, model, tmp_path / "tuned.safetensors", rng)

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors")

    assert said["passed"] is False
    assert said["reason"].endswith("(first: model.layers.0.self_attn.o_proj)")


def test_a_norm_that_does_not_read_back_from_the_file_stops_the_step(tmp_path):
    _, _, folder, _ = _writer_case(tmp_path)
    original = "            written_1d[key] = new\n"
    source = int4_onnx.writer_script()
    assert source.count(original) == 1
    # What the step expects to read back differs from what it wrote.
    broken = source.replace(original, "            written_1d[key] = new + 1\n")

    said = _run_writer(tmp_path, folder, tmp_path / "tuned.safetensors", broken)

    assert said["passed"] is False and "does not read back as written" in said["reason"]
