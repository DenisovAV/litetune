"""`verify --scorer action` of a `convert litertlm` VLA folder (`vla_verify` with
`CANDIDATE_SOURCE`'s LiteRT side): the folder is recognised, the scripts are told to serve
`sample_actions` through CompiledModel on exactly the accelerator `--backend` names, and what
ran is checked and recorded. The environments are `test_vla_verify`'s fakes; the scripts' LiteRT
code runs against stand-ins for ai-edge-litert."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_vla_verify import (
    FakeEnv,
    _closed_loop,
    _sha,
    _write_json,
    listing,
    make_tree,
    offline_report,
    ok_offline,
    outcomes,
    request,
    sim_handler,
)

from litetune import devices, verify, vla_verify
from litetune.verify import Status, VerifyRequest
from litetune.vla_dataset import is_vla_litert_folder, is_vla_onnx_folder
from litetune.vla_litert import litert_interface_block
from litetune.vla_verify import (
    ACCELERATOR_CHECK,
    CANDIDATE_SOURCE,
    CLOSED_LOOP_SCRIPT,
    MODEL_CHECK,
    OFFLINE_SCRIPT,
    REQUEST_CHECK,
    SERVED_CHECK,
    reference_cache_dir,
    run_vla_verify,
)

RAW = {
    "camera_keys": ["observation.images.camera1", "observation.images.camera2"],
    "image_hw": [512, 512],
    "lang_width": 48,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "chunk_size": 50,
}
INTERFACE = litert_interface_block(RAW)


def litert_tree(tmp_path: Path, interface: Any = None) -> tuple[Path, Path, Path]:
    """`make_tree`'s split and tune output, with the folder `convert litertlm` writes."""
    folder, tune, split = make_tree(tmp_path)
    convert = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    (folder / "model.onnx").unlink()
    (folder / "model.onnx.data").unlink()
    (folder / "model.tflite").write_bytes(b"TFL3 graph")
    files = {
        name: entry for name, entry in convert["files"].items() if not name.startswith("model.")
    }
    files["model.tflite"] = {"bytes": 10, "sha256": _sha(folder / "model.tflite")}
    convert.update(
        {
            "format": "litert",
            "kind": "litert",
            "recipe": "int4",
            "recipe_name": "dynamic_wi4b32_fb8_emb8_afp32",
            "interface": interface if interface is not None else INTERFACE,
            "files": files,
        }
    )
    _write_json(folder / "convert.json", convert)
    return folder, tune, split


def runtime(accelerator: str = "cpu", fully: bool = False, threads: int = 1) -> dict[str, Any]:
    return {
        "name": "ai-edge-litert",
        "api": "CompiledModel",
        "accelerator": accelerator,
        "threads": threads,
        "fully_accelerated": fully,
    }


def litert_offline(**overrides: Any) -> FakeEnv:
    return ok_offline(offline_report(runtime=runtime(), **overrides))


def litert_sim(accelerator: str = "cpu", fully: bool = False, **given: Any) -> FakeEnv:
    inner = sim_handler(*_closed_loop(0), **given)

    def handler(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        code, report = inner(spec)
        if report is not None and spec.get("side") == "candidate":
            report["runtime"] = runtime(accelerator, fully, 4)
        return code, report

    return FakeEnv("vla-sim", handler)


# ---------------------------------------------------------------------------
# Recognising the folder
# ---------------------------------------------------------------------------


def test_a_convert_litertlm_folder_is_a_vla_litert_folder_and_not_an_onnx_one(tmp_path):
    folder, _, _ = litert_tree(tmp_path)
    assert is_vla_litert_folder(folder) and not is_vla_onnx_folder(folder)
    record = json.loads((folder / "convert.json").read_text("utf-8"))
    _write_json(folder / "convert.json", {**record, "format": "onnx"})
    assert not is_vla_litert_folder(folder)
    _write_json(folder / "convert.json", {**record, "direction": "llm"})
    assert not is_vla_litert_folder(folder)
    (folder / "model.tflite").unlink()
    _write_json(folder / "convert.json", record)
    assert not is_vla_litert_folder(folder)


def test_verify_routes_a_litert_folder_to_the_vla_path_with_its_backend(tmp_path, monkeypatch):
    folder, tune, split = litert_tree(tmp_path)
    seen: list[vla_verify.VlaVerifyRequest] = []

    def fake(job, events):
        seen.append(job)
        return vla_verify.VlaVerifyResult(status=Status.UNMEASURED, manifest={})

    monkeypatch.setattr(vla_verify, "run_vla_verify", fake)
    base = VerifyRequest(model=folder, reference=str(tune), data=split, scorer="action")
    assert verify._is_vla_run(VerifyRequest(model=folder, reference="x", data=split))
    verify._verify_vla(base.__class__(**{**base.__dict__, "backend": "gpu"}), _events())
    (job,) = seen
    assert job.backend == "gpu" and job.not_applicable == ()


def test_an_onnx_folder_hands_backend_gpu_to_the_vla_path(tmp_path, monkeypatch):
    # `run_vla_verify` refuses a SmolVLA or GR00T ONNX folder off the CPU itself
    # (`test_an_onnx_folder_takes_only_the_cpu`); a π0.5 one runs on a GPU provider.
    folder, tune, split = make_tree(tmp_path)
    seen: list[vla_verify.VlaVerifyRequest] = []
    monkeypatch.setattr(
        vla_verify,
        "run_vla_verify",
        lambda job, events: seen.append(job)
        or vla_verify.VlaVerifyResult(status=Status.UNMEASURED, manifest={}),
    )
    base = VerifyRequest(model=folder, reference=str(tune), data=split, scorer="action")
    verify._verify_vla(base.__class__(**{**base.__dict__, "backend": "gpu"}), _events())
    assert seen[0].not_applicable == () and seen[0].backend == "gpu"


def _events():
    from litetune.events import EventStream

    return EventStream(echo_json=False)


# ---------------------------------------------------------------------------
# The offline run
# ---------------------------------------------------------------------------


def test_without_threads_litert_offline_gets_the_offline_count_not_every_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(devices, "host_sme2", lambda: False)
    monkeypatch.setattr(vla_verify._os, "cpu_count", lambda: 13)
    offline = litert_offline()
    sim = litert_sim()
    run_vla_verify(request(litert_tree(tmp_path), offline, sim, threads=None))
    (spec,) = offline.specs
    assert spec["threads"] == spec["litert"]["threads"] == vla_verify.OFFLINE_THREADS
    assert [s["threads"] for s in sim.specs] == [13, 13, 13]


def test_the_offline_run_serves_the_litert_graph_on_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(devices, "host_sme2", lambda: True)
    offline = litert_offline()
    result = run_vla_verify(request(litert_tree(tmp_path), offline, litert_sim(), threads=8))
    (spec,) = offline.specs
    assert "onnx" not in spec
    litert = spec["litert"]
    assert litert["path"].endswith("model.tflite") and litert["accelerator"] == "cpu"
    # One thread on a CPU with SME2, as convert's parity runs; the limitation says so.
    assert litert["threads"] == 1
    assert any("one thread (8 asked for)" in t for t in result.manifest["limitations"])
    # The manifest names each side's count: torch's from the report, LiteRT's from its runtime.
    assert result.manifest["offline"]["threads"] == {"reference": 4, "candidate": 1}
    assert [(e["name"], e["role"]) for e in litert["inputs"]][3:5] == [
        ("args_3", "lang_tokens"),
        ("args_4", "lang_mask"),
    ]
    assert litert["inputs"][3]["shape"] == [1, 48] and litert["output"] == "output_0"
    assert offline.scripts == [OFFLINE_SCRIPT]
    m = result.manifest
    assert m["model"]["kind"] == "vla-litert" and m["model"]["format"] == "litert"
    assert m["model"]["backend"] == "cpu"
    assert m["model"]["recipe_name"] == "dynamic_wi4b32_fb8_emb8_afp32"
    assert m["offline"]["runtime"] == runtime()
    checks = outcomes(m)
    assert checks[ACCELERATOR_CHECK] == "passed" and checks[SERVED_CHECK] == "passed"
    served = next(c["detail"] for c in m["checks"] if c["name"] == SERVED_CHECK)
    assert "ai-edge-litert CompiledModel, cpu accelerator only" in served


def test_the_gpu_is_asked_for_alone_and_every_op_must_have_run_there(tmp_path):
    offline = ok_offline(offline_report(runtime=runtime("gpu", fully=True)))
    sim = litert_sim("gpu", fully=True)
    result = run_vla_verify(request(litert_tree(tmp_path), offline, sim, backend="gpu"))
    (spec,) = offline.specs
    assert spec["litert"]["accelerator"] == "gpu" and spec["litert"]["threads"] is None
    assert outcomes(result.manifest)[ACCELERATOR_CHECK] == "passed"
    # No CPU count governs a graph on the GPU; the reference's is torch's.
    assert result.manifest["offline"]["threads"] == {"reference": 4, "candidate": None}


@pytest.mark.parametrize(
    "backend, ran, said",
    [
        ("gpu", runtime("gpu", fully=False), "not fully accelerated"),
        ("npu", runtime("cpu"), "reports the 'cpu' accelerator"),
        ("cpu", {"name": "onnxruntime"}, "does not say LiteRT served"),
        ("cpu", None, "does not say LiteRT served"),
    ],
)
def test_a_run_that_did_not_run_where_asked_is_not_a_measurement(tmp_path, backend, ran, said):
    offline = ok_offline(offline_report(runtime=ran))
    result = run_vla_verify(request(litert_tree(tmp_path), offline, backend=backend))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[ACCELERATOR_CHECK] == "could_not_check"
    detail = next(c["detail"] for c in result.manifest["checks"] if c["name"] == ACCELERATOR_CHECK)
    assert said in detail
    assert result.manifest["offline"]["status"] == "failed"


def test_an_accelerator_litert_cannot_compile_for_is_refused_with_the_runtimes_error(tmp_path):
    error = (
        "RuntimeError: Some ops are not accelerated. Add kLiteRtHwAcceleratorCpu to the "
        "compilation accelerator set to allow using the CPU to run those."
    )
    refusal = {"kind": "accelerator", "accelerator": "npu", "error": error}
    offline = FakeEnv("vla", lambda spec: (3, {"error": f"no npu: {error}", "refusal": refusal}))
    result = run_vla_verify(request(litert_tree(tmp_path), offline, backend="npu"))
    assert result.status is Status.FAILED_HARNESS
    assert outcomes(result.manifest)[ACCELERATOR_CHECK] == "failed"
    assert result.manifest["offline"] == {"status": "refused", "refusal": refusal}
    assert "kLiteRtHwAcceleratorCpu" in result.manifest["checks"][-1]["detail"]


@pytest.mark.parametrize("backend", ["tpu", "GPU", ""])
def test_a_backend_litert_has_no_accelerator_for_is_refused(tmp_path, backend):
    offline = litert_offline()
    result = run_vla_verify(request(litert_tree(tmp_path), offline, backend=backend))
    assert outcomes(result.manifest)[REQUEST_CHECK] == "failed" and offline.specs == []


def test_an_onnx_folder_takes_only_the_cpu(tmp_path):
    offline = ok_offline()
    result = run_vla_verify(request(make_tree(tmp_path), offline, backend="gpu"))
    assert outcomes(result.manifest)[REQUEST_CHECK] == "failed" and offline.specs == []
    assert "ONNX Runtime's CPU" in result.manifest["checks"][-1]["detail"]


@pytest.mark.parametrize(
    "interface, said",
    [
        ({"inputs": [], "outputs": []}, "not one output"),
        ({**INTERFACE, "inputs": INTERFACE["inputs"][:-1]}, "noise"),
        ({**INTERFACE, "inputs": [{"name": "args_0"}]}, "without name, role or shape"),
        ({**INTERFACE, "outputs": [{"role": "actions"}]}, "names no output"),
        (
            {**INTERFACE, "inputs": [*INTERFACE["inputs"], INTERFACE["inputs"][-1]]},
            "each once",
        ),
    ],
)
def test_a_litert_folder_whose_interface_cannot_be_served_is_refused(tmp_path, interface, said):
    offline = litert_offline()
    result = run_vla_verify(request(litert_tree(tmp_path, interface), offline))
    assert outcomes(result.manifest)[MODEL_CHECK] == "failed" and offline.specs == []
    assert said in result.manifest["checks"][-1]["detail"]


def test_the_graph_must_be_listed_and_unchanged(tmp_path):
    tree = litert_tree(tmp_path)
    (tree[0] / "model.tflite").write_bytes(b"another graph")
    result = run_vla_verify(request(tree, litert_offline()))
    assert outcomes(result.manifest)[vla_verify.FILES_CHECK] == "failed"
    record = json.loads((tree[0] / "convert.json").read_text("utf-8"))
    del record["files"]["model.tflite"]
    _write_json(tree[0] / "convert.json", record)
    result = run_vla_verify(request(tree, litert_offline()))
    assert "does not list model.tflite" in result.manifest["checks"][-1]["detail"]


# ---------------------------------------------------------------------------
# The closed loop: wired, run here only against fakes
# ---------------------------------------------------------------------------


def test_the_closed_loop_serves_the_litert_graph_and_records_what_ran(tmp_path):
    sim = litert_sim()
    result = run_vla_verify(request(litert_tree(tmp_path), litert_offline(), sim, threads=16))
    assert [s["mode"] for s in sim.specs] == ["tasks", "rollouts", "rollouts"]
    assert sim.scripts == [CLOSED_LOOP_SCRIPT] * 3
    for spec in sim.specs:
        assert "onnx" not in spec
        # The children use their own share of the CPUs.
        assert spec["litert"]["accelerator"] == "cpu" and spec["litert"]["threads"] is None
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "measured", closed
    assert closed["candidate_runtime_record"] == runtime("cpu", False, 4)
    assert closed["candidate_runtime"].startswith("ai-edge-litert CompiledModel, cpu")
    assert result.status is Status.PASSED


def test_a_closed_loop_candidate_on_another_accelerator_fails(tmp_path):
    sim = litert_sim(accelerator="cpu", tasks=listing(cuda=True))
    offline = ok_offline(offline_report(runtime=runtime("gpu", fully=True)))
    result = run_vla_verify(request(litert_tree(tmp_path), offline, sim, backend="gpu"))
    assert result.status is Status.FAILED_HARNESS
    detail = [c["detail"] for c in result.manifest["checks"] if c["name"] == ACCELERATOR_CHECK][-1]
    assert detail.startswith("closed loop: ") and "'cpu' accelerator" in detail


def _gpu_run(tmp_path, tree, cuda: bool = True):
    offline = ok_offline(offline_report(runtime=runtime("gpu", fully=True)))
    sim = litert_sim("gpu", fully=True, tasks=listing(cuda=cuda))
    return sim, run_vla_verify(request(tree, offline, sim, backend="gpu"))


def test_a_gpu_candidate_is_compared_with_a_reference_on_cuda(tmp_path):
    sim, result = _gpu_run(tmp_path, litert_tree(tmp_path))
    assert result.status is Status.PASSED, result.manifest["checks"]
    rollouts = [s for s in sim.specs if s["mode"] == "rollouts"]
    assert {(s["reference_device"], s["candidate_device"]) for s in rollouts} == {("cuda", "cuda")}
    closed = result.manifest["closed_loop"]
    assert {s["device"] for s in closed["devices"].values()} == {"cuda"}
    cached = json.loads(Path(closed["reference_run"]["cache_path"]).read_text("utf-8"))
    assert cached["fields"]["device"] == {
        "device": "cuda",
        "threads_per_child": None,
    }
    assert any("ran on CUDA" in t for t in result.manifest["limitations"])


def test_a_gpu_candidate_without_cuda_is_not_compared_with_a_cpu_reference(tmp_path):
    sim, result = _gpu_run(tmp_path, litert_tree(tmp_path), cuda=False)
    closed = result.manifest["closed_loop"]
    assert closed["status"] == "not_run" and result.status is Status.UNMEASURED
    assert "a CUDA GPU here, and this environment's torch sees none" in closed["reason"]
    assert not [s for s in sim.specs if s["mode"] == "rollouts"]


def test_a_reference_cached_on_one_device_class_never_answers_for_the_other(tmp_path):
    tree = litert_tree(tmp_path)
    _gpu_run(tmp_path, tree)
    (cuda_file,) = reference_cache_dir().glob("*.json")
    # A CPU candidate on the same host: the CUDA reference is said and not taken; it runs here.
    cpu = litert_sim(tasks=listing(cuda=True))
    result = run_vla_verify(request(tree, litert_offline(), cpu))
    assert [s.get("side") for s in cpu.specs if s["mode"] == "rollouts"] == [
        "reference",
        "candidate",
    ]
    closed = result.manifest["closed_loop"]
    assert closed["reference_run"]["source"] == "run"
    assert {s["device"] for s in closed["devices"].values()} == {"cpu"}
    said = [t for t in result.manifest["limitations"] if "a reference cached on cuda" in t]
    assert said and "the reference runs on the candidate's device class, cpu" in said[0]
    assert len(list(reference_cache_dir().glob("*.json"))) == 2
    # And the other way round: a GPU candidate does not take the CPU reference now cached.
    cuda_file.unlink()
    sim, again = _gpu_run(tmp_path, tree)
    assert [s.get("side") for s in sim.specs if s["mode"] == "rollouts"] == [
        "reference",
        "candidate",
    ]
    assert any("a reference cached on cpu" in t for t in again.manifest["limitations"])


# ---------------------------------------------------------------------------
# The scripts' LiteRT side, against stand-ins for ai-edge-litert
# ---------------------------------------------------------------------------


def _candidate_namespace() -> dict[str, Any]:
    class Refused(Exception):
        def __init__(self, message: str, refusal: dict[str, Any]) -> None:
            super().__init__(message)
            self.refusal = refusal

    namespace: dict[str, Any] = {"__name__": "candidate_under_test", "Refused": Refused}
    exec(compile(CANDIDATE_SOURCE, "<candidate>", "exec"), namespace)
    return namespace


class _Buffer:
    def __init__(self) -> None:
        self.value: Any = None

    def write(self, array: Any) -> None:
        self.value = array

    def read(self, count: int, dtype: Any) -> Any:
        return self.value.reshape(-1)[:count].astype(dtype)


def _litert_modules(monkeypatch, np, *, fails: str | None = None, names=None) -> dict[str, Any]:
    seen: dict[str, Any] = {"fed": []}
    signature_inputs = names or [e["name"] for e in INTERFACE["inputs"]]

    class Model:
        def get_signature_list(self) -> dict[str, Any]:
            return {"serving_default": {"inputs": signature_inputs, "outputs": ["output_0"]}}

        def get_input_tensor_details(self, key: str) -> dict[str, Any]:
            return {
                e["name"]: {"dtype": e["dtype"], "shape": e["shape"]} for e in INTERFACE["inputs"]
            }

        def get_output_tensor_details(self, key: str) -> dict[str, Any]:
            return {"output_0": {"dtype": "float32", "shape": [1, 50, 32]}}

        def create_input_buffer_by_name(self, key: str, name: str) -> _Buffer:
            return _Buffer()

        def create_output_buffer_by_name(self, key: str, name: str) -> _Buffer:
            return _Buffer()

        def run_by_name(self, key: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
            seen["fed"].append({n: b.value for n, b in inputs.items()})
            outputs["output_0"].value = np.full((1, 50, 32), 0.5, np.float32)

        def is_fully_accelerated(self) -> bool:
            return True

    class CompiledModel:
        @staticmethod
        def from_file(path: str, options: Any = None) -> Model:
            seen["options"] = options
            if fails:
                raise RuntimeError(fails)
            return Model()

    class Options:
        def __init__(self, hardware_accelerators: Any, cpu_options: Any, gpu_options: Any) -> None:
            self.accelerators, self.cpu, self.gpu = hardware_accelerators, cpu_options, gpu_options

    class GpuOptions:
        def __init__(
            self, enforce_f32: bool = False, constant_tensor_sharing: bool = False
        ) -> None:
            self.enforce_f32 = enforce_f32
            self.constant_tensor_sharing = constant_tensor_sharing

    class CpuOptions:
        def __init__(self, num_threads: int) -> None:
            self.num_threads = num_threads

    accelerator = type("HardwareAccelerator", (), {"CPU": 1, "GPU": 2, "NPU": 4})
    modules: dict[str, dict[str, Any]] = {
        "ai_edge_litert": {},
        "ai_edge_litert.compiled_model": {"CompiledModel": CompiledModel},
        "ai_edge_litert.hardware_accelerator": {"HardwareAccelerator": accelerator},
        "ai_edge_litert.options": {
            "Options": Options,
            "CpuOptions": CpuOptions,
            "GpuOptions": GpuOptions,
        },
    }
    for name, attrs in modules.items():
        module = type(sys)(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def _litert_spec(accelerator: str = "cpu", threads: int | None = 2) -> dict[str, Any]:
    return {
        "litert": {
            "path": "model.tflite",
            "accelerator": accelerator,
            "threads": threads,
            "inputs": [
                {"name": e["name"], "role": e["role"], "shape": e["shape"]}
                for e in INTERFACE["inputs"]
            ],
            "output": "output_0",
        }
    }


@pytest.mark.parametrize("accelerator, code", [("cpu", 1), ("gpu", 2), ("npu", 4)])
def test_the_script_compiles_for_that_accelerator_alone(monkeypatch, accelerator, code):
    np = pytest.importorskip("numpy")
    seen = _litert_modules(monkeypatch, np)
    monkeypatch.setattr(sys, "platform", "darwin")  # the GPU rules off Linux
    ns = _candidate_namespace()
    asked: list[str] = []
    ns["no_float_embedding_table"] = lambda path: asked.append(path) or True
    candidate = ns["open_candidate"](_litert_spec(accelerator, threads=None), 6)
    assert seen["options"].accelerators == code  # no CPU added to the set
    assert seen["options"].cpu.num_threads == 6  # None: the process's own count
    # Float32 on the GPU: its float16 default moved the actions by up to 1.88 (2026-12-10).
    assert seen["options"].gpu.enforce_f32 is True
    # Sharing on the GPU alone, and there only for a file whose embedding tables are int8.
    gpu = accelerator == "gpu"
    assert seen["options"].gpu.constant_tensor_sharing is gpu
    assert len(asked) == int(gpu)
    assert candidate.width == 48 and candidate.image_names == ["image0", "image1"]
    assert candidate.runtime == {
        "name": "ai-edge-litert",
        "api": "CompiledModel",
        "accelerator": accelerator,
        "threads": 6,
        "fully_accelerated": True,
        "gpu_precision": "float32" if gpu else None,
        "constant_tensor_sharing": True if gpu else None,
    }


def test_a_float_embedding_table_keeps_the_gpu_from_sharing_constants(monkeypatch):
    np = pytest.importorskip("numpy")
    seen = _litert_modules(monkeypatch, np)
    ns = _candidate_namespace()
    ns["no_float_embedding_table"] = lambda path: False
    candidate = ns["open_candidate"](_litert_spec("gpu", threads=None), 6)
    assert seen["options"].gpu.constant_tensor_sharing is False
    assert candidate.runtime["constant_tensor_sharing"] is False


class _Quant:
    def __init__(self, scales: int) -> None:
        self.scales = scales

    def ScaleLength(self) -> int:  # noqa: N802 -- flatbuffers' spelling
        return self.scales

    def DetailsType(self) -> int:  # noqa: N802
        return 0


class _Tensor:
    def __init__(self, kind: int, scales: int = 0, buffer: int = 1) -> None:
        self.kind, self.quant = kind, (_Quant(scales) if scales else None)
        self.buffer = buffer

    def Buffer(self) -> int:  # noqa: N802
        return self.buffer

    def Type(self) -> int:  # noqa: N802
        return self.kind

    def Quantization(self) -> _Quant | None:  # noqa: N802
        return self.quant


class _Op:
    def __init__(self, code: int, inputs: list[int], output: int) -> None:
        self.code, self.inputs, self.output = code, inputs, output

    def OpcodeIndex(self) -> int:  # noqa: N802
        return self.code

    def Inputs(self, i: int) -> int:  # noqa: N802
        return self.inputs[i]

    def OutputsLength(self) -> int:  # noqa: N802
        return 1

    def Outputs(self, i: int) -> int:  # noqa: N802
        return self.output


FLOAT32, INT8 = 0, 9
EMBEDDING_LOOKUP, DEQUANTIZE, FULLY_CONNECTED, GATHER = 7, 6, 9, 36


def _embedding_file(monkeypatch, tmp_path, tensors: list[_Tensor], ops: list[_Op]) -> str:
    codes = [EMBEDDING_LOOKUP, DEQUANTIZE, FULLY_CONNECTED, GATHER]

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

        def Tensors(self, i: int) -> _Tensor:  # noqa: N802
            return tensors[i]

    class Model:
        @staticmethod
        def GetRootAs(buf: Any, offset: int) -> Any:  # noqa: N802
            return Model()

        def OperatorCodesLength(self) -> int:  # noqa: N802
            return len(codes)

        def OperatorCodes(self, i: int) -> Code:  # noqa: N802
            return Code(codes[i])

        def SubgraphsLength(self) -> int:  # noqa: N802
            return 1

        def Subgraphs(self, i: int) -> Sub:  # noqa: N802
            return Sub()

    schema = type(sys)("ai_edge_litert.schema_py_generated")
    schema.Model = Model  # type: ignore[attr-defined]
    schema.BuiltinOperator = type(  # type: ignore[attr-defined]
        "BuiltinOperator",
        (),
        {"EMBEDDING_LOOKUP": EMBEDDING_LOOKUP, "DEQUANTIZE": DEQUANTIZE, "GATHER": GATHER},
    )
    schema.TensorType = type("TensorType", (), {"INT8": INT8, "FLOAT32": FLOAT32})  # type: ignore[attr-defined]
    package = type(sys)("ai_edge_litert")
    package.schema_py_generated = schema  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.schema_py_generated", schema)
    path = tmp_path / "model.tflite"
    path.write_bytes(b"TFL3" * 16)
    return str(path)


@pytest.mark.parametrize(
    "tensors, ops, shares",
    [
        # An int8 quantized table: sharing.
        ([_Tensor(FLOAT32), _Tensor(INT8, 1), _Tensor(FLOAT32)], [_Op(0, [0, 1], 2)], True),
        # A float32 table: never (the delegate stops the process on it with sharing).
        ([_Tensor(FLOAT32), _Tensor(FLOAT32), _Tensor(FLOAT32)], [_Op(0, [0, 1], 2)], False),
        # An int8 table read through a DEQUANTIZE.
        (
            [_Tensor(FLOAT32), _Tensor(INT8, 1), _Tensor(FLOAT32), _Tensor(FLOAT32)],
            [_Op(1, [1], 3), _Op(0, [0, 3], 2)],
            True,
        ),
        # INT8 without quantization parameters is not a quantized table.
        ([_Tensor(FLOAT32), _Tensor(INT8), _Tensor(FLOAT32)], [_Op(0, [0, 1], 2)], False),
        # No embedding at all: no float table to stop the delegate, so sharing (the graphs of
        # GR00T's vision, llm and head, which hold the blockwise int4 weights).
        ([_Tensor(FLOAT32), _Tensor(INT8, 1), _Tensor(FLOAT32)], [_Op(2, [0, 1], 2)], True),
        # A table read by GATHER (its first input) counts as one: float32, no sharing.
        ([_Tensor(FLOAT32), _Tensor(FLOAT32), _Tensor(FLOAT32)], [_Op(3, [1, 0], 2)], False),
        # An int8 GATHER table: sharing.
        ([_Tensor(FLOAT32), _Tensor(INT8, 1), _Tensor(FLOAT32)], [_Op(3, [1, 0], 2)], True),
        # A GATHER on an activation (no constant) is not a table.
        ([_Tensor(FLOAT32, buffer=0), _Tensor(INT8), _Tensor(FLOAT32)], [_Op(3, [0, 1], 2)], True),
        # Two tables, one float32: not every table is int8.
        (
            [_Tensor(FLOAT32), _Tensor(INT8, 1), _Tensor(FLOAT32), _Tensor(FLOAT32)],
            [_Op(0, [0, 1], 2), _Op(0, [0, 3], 2)],
            False,
        ),
    ],
)
def test_the_candidate_reads_whether_any_embedding_table_is_not_int8(
    monkeypatch, tmp_path, tensors, ops, shares
):
    path = _embedding_file(monkeypatch, tmp_path, tensors, ops)
    assert _candidate_namespace()["no_float_embedding_table"](path) is shares


def test_the_script_feeds_each_input_by_its_role_with_int32_tokens(monkeypatch):
    np = pytest.importorskip("numpy")
    seen = _litert_modules(monkeypatch, np)
    candidate = _candidate_namespace()["open_candidate"](_litert_spec(), 6)
    assert seen["options"].cpu.num_threads == 2  # the host's choice
    feeds = {
        "image0": np.zeros((1, 3, 512, 512), np.float32),
        "image1": np.ones((1, 3, 512, 512), np.float32),
        "image_mask": np.ones((1, 2), bool),
        "lang_tokens": np.arange(48, dtype=np.int64).reshape(1, 48),
        "lang_mask": np.ones((1, 48), bool),
        "state": np.full((1, 32), 2.0, np.float32),
        "noise": np.full((1, 50, 32), 3.0, np.float32),
    }
    out = candidate.run(feeds)
    assert out.shape == (1, 50, 32) and float(out.max()) == 0.5
    (fed,) = seen["fed"]
    assert fed["args_3"].dtype == np.int32 and fed["args_3"].tolist() == [list(range(48))]
    assert float(fed["args_1"].max()) == 1.0 and float(fed["args_0"].max()) == 0.0
    assert float(fed["args_5"].max()) == 2.0 and float(fed["args_6"].max()) == 3.0
    assert fed["args_2"].dtype == np.bool_


def test_a_compile_failure_is_the_scripts_refusal_with_the_runtimes_error(monkeypatch):
    np = pytest.importorskip("numpy")
    _litert_modules(monkeypatch, np, fails="Some ops are not accelerated.")
    ns = _candidate_namespace()
    with pytest.raises(ns["Refused"]) as caught:
        ns["open_candidate"](_litert_spec("npu"), 1)
    assert caught.value.refusal == {
        "kind": "accelerator",
        "accelerator": "npu",
        "error": "RuntimeError: Some ops are not accelerated.",
    }


def test_a_signature_that_is_not_the_recorded_interface_stops_the_script(monkeypatch):
    np = pytest.importorskip("numpy")
    names = [e["name"] for e in INTERFACE["inputs"]][::-1]
    _litert_modules(monkeypatch, np, names=names)
    with pytest.raises(RuntimeError, match="its convert.json says"):
        _candidate_namespace()["open_candidate"](_litert_spec(), 1)


def test_the_width_comes_from_the_interface_without_loading_the_graph():
    ns = _candidate_namespace()
    assert ns["candidate_width"](_litert_spec()) == 48


def test_both_scripts_serve_through_open_candidate_only():
    assert "open_candidate(spec" in OFFLINE_SCRIPT and "InferenceSession" not in (
        OFFLINE_SCRIPT.replace(CANDIDATE_SOURCE, "")
    )
    body = CLOSED_LOOP_SCRIPT.replace(CANDIDATE_SOURCE, "")
    assert "open_candidate(spec" in body and "InferenceSession" not in body
    assert '"width": candidate_width(spec)' in body
