"""π0.5 script pieces checked against the real libraries they run on: torch, ONNX, ONNX Runtime
and LeRobot. These skip where the libraries are absent (the development environment); they run
in the vla-pi05 stage environment, where convert and verify run them."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from litetune.vla_pi05_onnx import PI05_ONNX_EXPORT_SCRIPT
from litetune.vla_pi05_verify import OFFLINE_SCRIPT
from litetune.vla_verify import PI05_CLOSED_LOOP_SCRIPT


def _namespace(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "pi05_torch_test"}
    exec(compile(source, "<pi05-torch>", "exec"), namespace)
    return namespace


def test_the_embed_table_dequantizes_each_gathered_row_by_its_columns(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    # Five rows of seven hidden columns, three ids looked up: an axis that is not the hidden
    # columns cannot take seven scales on a [1, 3, 7] tensor.
    rng = np.random.default_rng(0)
    table = (rng.normal(0, 1, (5, 7)) * np.geomspace(0.01, 10.0, 7)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "ids"], ["rows"], name="gather", axis=0)],
        "embed",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])],
        [helper.make_tensor_value_info("rows", TensorProto.FLOAT, [1, 3, 7])],
        [numpy_helper.from_array(table, "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    src, dst = tmp_path / "embed.onnx", tmp_path / "out" / "embed.onnx"
    dst.parent.mkdir()
    onnx.save(model, str(src))
    ns = _namespace(PI05_ONNX_EXPORT_SCRIPT)
    ns["table_int8"](np, src, dst)

    session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    ids = np.array([[4, 0, 2]], np.int64)
    (got,) = session.run(None, {"ids": ids})
    q, scale, zero = ns["table_columns_int8"](np, table)
    want = (q.astype(np.float32) - zero.astype(np.float32)) * scale
    assert got.shape == (1, 3, 7)
    np.testing.assert_allclose(got[0], want[ids[0]], rtol=0, atol=1e-6)
    assert np.all(np.abs(got[0] - table[ids[0]]) <= scale / 2 + 1e-6)


def test_the_step_embeds_its_timestep_as_lerobot_does():
    torch = pytest.importorskip("torch")
    vla_utils = pytest.importorskip("lerobot.policies.common.vla_utils")
    ns = _namespace(PI05_ONNX_EXPORT_SCRIPT)
    # PI05Config's min_period / max_period and the expert's width (action_in_proj 1024).
    freqs = ns["time_frequencies"](torch, 1024, 4e-3, 4.0)
    for t in (1.0, 0.5, 0.1):
        time = torch.tensor([t], dtype=torch.float32)
        got = ns["time_embedding"](torch, time, freqs)
        want = vla_utils.create_sinusoidal_pos_embedding(
            time, 1024, 4e-3, 4.0, device=torch.device("cpu")
        )
        assert got.dtype == torch.float32 and tuple(got.shape) == (1, 1024)
        # The graph's argument is float32, LeRobot's float64: up to 1571 rad, an ulp of 1.2e-4.
        assert float((got.double() - want.double()).abs().max()) < 1e-3


class _Frames:
    """A LeRobotDataset of two episodes, each with frames 0 and 50 (two chunks' starts)."""

    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.index = [(e, f) for e in (3, 4) for f in (0, 50)]

    def select_columns(self, names: list[str]) -> dict[str, list[int]]:
        return {
            "episode_index": [e for e, _ in self.index],
            "frame_index": [f for _, f in self.index],
        }

    def __getitem__(self, row: int) -> dict[str, Any]:
        episode, frame = self.index[row]
        return {
            "episode_index": episode,
            "frame_index": frame,
            "task": "pick it up",
            "action": self.torch.zeros(50, 7),
            "action_is_pad": self.torch.zeros(50, dtype=self.torch.bool),
        }


class _OfflineCandidate:
    """`Pi05Candidate` with no graph: `run_all` answers each observation's noise doubled and
    records what the policy's referents were at that moment."""

    width, steps = 200, 10
    refuse = False
    stuck = False

    def __init__(self, policies: list[Any]) -> None:
        self.seconds: dict[str, list[float]] = {}
        self.runtime: dict[str, Any] = {}
        self.policies = policies
        self.alive_at_run: list[bool] = []
        self.work: Path | None = None

    def check(self, images: Any, keeps: Any, tokens: Any) -> None:
        if self.refuse:
            raise RuntimeError("an observation the export does not take")

    def run_all(self, feeds: list[Any], work: Path) -> list[np.ndarray]:
        self.alive_at_run = [p() is not None for p in self.policies]
        self.work = work
        (work / "left-over.npy").write_bytes(b"x")
        if self.stuck:
            # Something its removal cannot unlink, then the run's own failure.
            (work / "stuck").mkdir()
            raise RuntimeError("the graphs refused this observation")
        return [2 * np.asarray(f[4], np.float32) for f in feeds]


def _offline_run(
    monkeypatch,
    tmp_path: Path,
    after: Any = None,
    skip: int | None = None,
    refuse: bool = False,
    seen: list[Any] | None = None,
    stuck: bool = False,
) -> tuple[dict[str, Any], list[Any], dict[str, Any], _OfflineCandidate]:
    """The offline comparison's `run` on `_Frames`, with a policy whose predict_action_chunk
    calls PI05Pytorch.sample_actions as LeRobot's does and crops its chunk to 7 columns, `after`
    applied to the chunk before the crop; on call `skip` it does not call sample_actions."""
    import weakref

    torch = pytest.importorskip("torch")
    ns = _namespace(OFFLINE_SCRIPT)
    noises: list[Any] = [] if seen is None else seen
    modeling: Any = types.ModuleType("lerobot.policies.pi05.modeling_pi05")
    modeling.PI05Pytorch = type("PI05Pytorch", (), {"sample_actions": None})
    config = types.SimpleNamespace(
        chunk_size=50,
        max_action_dim=32,
        num_inference_steps=10,
        action_feature=types.SimpleNamespace(shape=(7,)),
        image_features={},
        rtc_config=None,
    )

    class Policy:
        def __init__(self) -> None:
            self.config = config

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch: Any, noise: Any) -> Any:
            noises.append(noise.clone())
            sample = modeling.PI05Pytorch.sample_actions
            if sample is None or len(noises) == skip:
                # LeRobot's own sample_actions: here the noise, halved.
                return (noise / 2)[:, :, :7]
            tokens = torch.zeros(1, 200, dtype=torch.long)
            masks = torch.ones(1, 200, dtype=torch.bool)
            chunk = sample(self, [], [], tokens, masks, noise=noise)
            return (after(chunk) if after else chunk)[:, :, :7]

    def pre(batch: dict[str, Any]) -> dict[str, Any]:
        return {**batch, "observation.language.attention_mask": torch.ones(1, 4)}

    meta = types.SimpleNamespace(root="/meta", features={"action": {"names": None}})
    datasets: Any = types.ModuleType("lerobot.datasets")
    datasets.LeRobotDatasetMetadata = lambda *a, **k: meta
    datasets.LeRobotDataset = lambda *a, **k: _Frames(torch)
    datasets.resolve_delta_timestamps = lambda *a: None
    policies: Any = types.ModuleType("lerobot.policies")
    policies.make_pre_post_processors = lambda **k: (pre, lambda x: x)
    pi05: Any = types.ModuleType("lerobot.policies.pi05")
    pi05.modeling_pi05 = modeling
    for name, module in {
        "lerobot.datasets": datasets,
        "lerobot.policies": policies,
        "lerobot.policies.pi05": pi05,
        "lerobot.policies.pi05.modeling_pi05": modeling,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    loaded: list[Any] = []

    def load(path: str) -> Policy:
        policy = Policy()
        loaded.append(weakref.ref(policy))
        return policy

    made: list[tuple[bool, _OfflineCandidate]] = []

    def make(spec: Any, threads: int, opened: bool = True) -> _OfflineCandidate:
        made.append((opened, _OfflineCandidate(loaded)))
        made[-1][1].refuse = refuse
        made[-1][1].stuck = stuck
        return made[-1][1]

    ns["check_metadata"] = lambda meta_, ds: ({}, None)
    ns["pi05_load"] = load
    ns["pi05_refuse_truncation"] = lambda pre_: {"longest": 4}
    ns["pi05_tokenizer_held"] = lambda pre_, interface: {"loaded": "f", "exported": "f"}
    ns["pi05_candidate"] = make
    ns["versions"] = lambda: {}
    spec = {
        "dataset": {"repo_id": "r", "root": "/d", "revision": "v"},
        "threads": 1,
        "policy": "/p",
        "pi05": {"interface": {"tokenizer_fingerprint": "f"}},
        "episodes": [3, 4],
        "seed": 7,
        "report": str(tmp_path / "out" / "report.json"),
        "stage_dir": str(tmp_path / "work"),
    }
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "work").mkdir(exist_ok=True)
    report = ns["run"](spec)
    # Made with no graph open: `run_all` opens them.
    assert [opened for opened, _ in made] == [False]
    return report, noises, ns, made[0][1]


def test_the_offline_comparison_draws_each_frames_own_noise(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    report, seen, ns, _ = _offline_run(monkeypatch, tmp_path)
    assert len(report["samples"]) == 4 and report["onnx_calls"] == 4
    # Reference then candidate for each frame, with the same noise.
    assert len(seen) == 8 and all(
        torch.equal(a, b) for a, b in zip(seen[::2], seen[1::2], strict=True)
    )
    for noise, (episode, frame) in zip(seen[::2], _Frames(torch).index, strict=True):
        generator = torch.Generator().manual_seed(ns["noise_seed"](7, episode, frame))
        assert torch.equal(noise, torch.randn((1, 50, 32), generator=generator))
    assert len({tuple(n.flatten()[:4].tolist()) for n in seen[::2]}) == 4
    # The reference is half the noise, the candidate twice it: 1.5 times its absolute sum apart.
    for sample, noise in zip(report["samples"], seen[::2], strict=True):
        want = (1.5 * noise[0, :, :7].double().abs()).sum(0)
        assert torch.allclose(torch.tensor(sample["norm_sum"], dtype=torch.float64), want)


def test_the_offline_comparison_frees_the_policy_before_the_graphs_run(monkeypatch, tmp_path):
    import gc

    # Automatic collection off, so that no collection between two lines frees the policy: only
    # the references `run` drops and `release_memory`'s own gc.collect() do.
    gc.disable()
    try:
        report, seen, _, candidate = _offline_run(monkeypatch, tmp_path)
    finally:
        gc.enable()
    assert len(report["samples"]) == 4 and len(seen) == 8
    assert candidate.alive_at_run == [False]
    # The intermediates' directory is made in the host's work directory (`stage_dir`), not
    # beside the report, and is gone after, a file left in it included.
    assert candidate.work is not None and candidate.work.parent == tmp_path / "work"
    assert list((tmp_path / "work").iterdir()) == []
    assert [p.name for p in (tmp_path / "out").iterdir()] == []


def test_a_work_directory_that_cannot_be_removed_does_not_hide_the_runs_failure(
    monkeypatch, tmp_path, capsys
):
    with pytest.raises(RuntimeError, match="the graphs refused this observation"):
        _offline_run(monkeypatch, tmp_path, stuck=True)
    assert "pi05: could not remove" in capsys.readouterr().err


def test_a_stage_with_no_room_on_its_disk_stops_before_writing(monkeypatch, tmp_path):
    import shutil
    import types as _types

    from litetune.vla_pi05_verify import PI05_CANDIDATE_SOURCE

    ns = _namespace(PI05_CANDIDATE_SOURCE)
    seen: list[int] = []

    def usage(path: Any) -> Any:
        seen.append(1)
        return _types.SimpleNamespace(free=10)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    with pytest.raises(RuntimeError, match="embed stage keeps 0.00 GB more"):
        ns["stage_room"](tmp_path, 11, "embed")
    ns["stage_room"](tmp_path, 10, "embed")
    assert len(seen) == 2


def test_an_observation_the_export_refuses_stops_the_run_at_its_first_reference(
    monkeypatch, tmp_path
):
    seen: list[Any] = []
    with pytest.raises(RuntimeError, match="does not take"):
        _offline_run(monkeypatch, tmp_path, refuse=True, seen=seen)
    # The first frame's reference, then the call that records what the graphs would be given.
    assert len(seen) == 2


def test_the_offline_comparison_refuses_a_policy_that_does_more_than_crop(monkeypatch, tmp_path):
    # The candidate's second chunk taken from a call that never reached sample_actions.
    with pytest.raises(RuntimeError, match="did not call sample_actions"):
        _offline_run(monkeypatch, tmp_path, skip=4)
    # A chunk run backwards in time: the graphs' chunk, computed apart, would not be.
    with pytest.raises(RuntimeError, match="more than crop"):
        _offline_run(monkeypatch, tmp_path, after=lambda chunk: chunk.flip(1))


def test_the_default_chunk_size_is_pi05configs():
    configuration = pytest.importorskip("lerobot.policies.pi05.configuration_pi05")
    from litetune.vla_pi05_verify import DEFAULT_CHUNK_SIZE

    fields = configuration.PI05Config.__dataclass_fields__
    assert fields["chunk_size"].default == DEFAULT_CHUNK_SIZE


# Run in a fresh interpreter: the closed loop's listing is a process of its own, where nothing
# has imported a policy package yet; in this one, other tests may have filled LeRobot's registry.
_LISTING_CONFIG = """
import json, sys
from pathlib import Path

ns = {"__name__": "pi05_listing_test"}
exec(compile(Path(sys.argv[1]).read_text(), "pi05_closed_loop", "exec"), ns)

class Listed(Exception):
    pass

def listed(spec):
    # The config is what this test reads; the rest of the listing needs a preprocessor.
    config = ns["_PI05_LISTING"]["config"]
    raise Listed({"type": type(config).__name__, "n_action_steps": config.n_action_steps})

ns["_smolvla_list_tasks"] = listed
try:
    ns["list_tasks"]({"policy": sys.argv[2]})
except Listed as done:
    print(json.dumps(done.args[0]))
"""


def test_the_listing_loads_a_pi05_config_in_a_fresh_process(tmp_path: Path):
    configuration = pytest.importorskip("lerobot.policies.pi05.configuration_pi05")
    policy = tmp_path / "policy"
    configuration.PI05Config(n_action_steps=7).save_pretrained(policy)
    script = tmp_path / "closed_loop.py"
    script.write_text(PI05_CLOSED_LOOP_SCRIPT, encoding="utf-8")

    run = subprocess.run(
        [sys.executable, "-c", _LISTING_CONFIG, str(script), str(policy)],
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out == {"type": "PI05Config", "n_action_steps": 7}


def test_the_action_tokens_bias_is_the_prefix_bias_with_zeros_appended():
    # `ExpertStep.bias` extends the pad mask with ones before the arithmetic so the graph holds
    # no concatenation with a constant (wrong on LiteRT's Metal GPU); the values must stay those
    # of LeRobot's mask: MASK_VALUE where the prefix pads, 0 on every other key.
    torch = pytest.importorskip("torch")
    from litetune import vla_pi05_script as ps

    ns = _namespace(ps.GRAPHS_SOURCE)
    model = types.SimpleNamespace(
        paligemma_with_expert=types.SimpleNamespace(gemma_expert=types.SimpleNamespace(model=None)),
        config=types.SimpleNamespace(chunk_size=5),
    )
    step = ns["ExpertStep"](torch, model, 7)
    pad = torch.tensor([[1, 1, 1, 0, 1, 0, 0]], dtype=torch.float32)
    old = torch.cat(
        [(pad.reshape(1, 1, 7) - 1.0) * (-ns["MASK_VALUE"]), torch.zeros(1, 1, 5)], dim=-1
    )
    assert torch.equal(step.bias(pad), old)


def test_a_gated_output_is_the_product_and_only_a_value_beyond_float32_range_moves():
    torch = pytest.importorskip("torch")
    from litetune import vla_pi05_script as ps

    ns = _namespace(ps.GRAPHS_SOURCE)
    gen = torch.Generator().manual_seed(0)
    y = torch.randn(50, 64, generator=gen) * 1e3
    gate = torch.randn(1, 64, generator=gen)
    assert torch.equal(ns["_gated"](torch, y, gate), y * gate)
    big = torch.tensor([[float("inf"), -float("inf"), 1.0]])
    clamped = ns["_gated"](torch, big, torch.ones(1, 3))
    limit = torch.tensor(ns["GATE_CLAMP"], dtype=torch.float32).item()
    assert clamped.tolist() == [[limit, -limit, 1.0]]


def _fully_connected_weights(path: Path) -> int:
    """The distinct constant buffers a .tflite's FULLY_CONNECTED ops read as their weight."""
    schema = pytest.importorskip("ai_edge_litert.schema_py_generated")
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    names = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
    codes = [
        max(model.OperatorCodes(i).BuiltinCode(), model.OperatorCodes(i).DeprecatedBuiltinCode())
        for i in range(model.OperatorCodesLength())
    ]
    buffers = set()
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if names[codes[op.OpcodeIndex()]] == "FULLY_CONNECTED":
            buffers.add(graph.Tensors(op.Inputs(1)).Buffer())
    return len(buffers)


def _tensor_ranks(path: Path, op_name: str) -> list[tuple[int, ...]]:
    """The ranks of each `op_name` op's inputs in a .tflite."""
    schema = pytest.importorskip("ai_edge_litert.schema_py_generated")
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    names = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
    codes = [
        max(model.OperatorCodes(i).BuiltinCode(), model.OperatorCodes(i).DeprecatedBuiltinCode())
        for i in range(model.OperatorCodesLength())
    ]
    out = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if names[codes[op.OpcodeIndex()]] == op_name:
            out.append(
                tuple(graph.Tensors(op.Inputs(j)).ShapeLength() for j in range(op.InputsLength()))
            )
    return out


@pytest.mark.parametrize("clamped", [True, False])
@pytest.mark.parametrize("rank", [2, 3])
def test_a_gated_projection_is_written_once_for_two_steps(tmp_path: Path, rank: int, clamped: bool):
    # The unrolled head multiplies each step's output projection by that step's constant gate;
    # without `_gated`'s clamp the converter folds the gate into the weight and writes it once
    # per step (the attention output projection at rank 2, the MLP's down projection at rank 3).
    torch = pytest.importorskip("torch")
    litert_torch = pytest.importorskip("litert_torch")
    from litetune import vla_pi05_script as ps

    ns = _namespace(ps.GRAPHS_SOURCE)
    gated = ns["_gated"] if clamped else (lambda torch, y, gate: y * gate)
    torch.manual_seed(0)
    module: Any = torch.nn.Module

    class TwoSteps(module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(64, 32, bias=False)
            shape = (1, 32) if rank == 2 else (1, 1, 32)
            self.register_buffer("g0", torch.randn(*shape))
            self.register_buffer("g1", torch.randn(*shape))

        def forward(self, x: Any) -> Any:
            a = gated(torch, self.proj(x), self.g0)
            return a + gated(torch, self.proj(torch.tanh(x)), self.g1)

    shape = (50, 64) if rank == 2 else (1, 50, 64)
    out = tmp_path / "two.tflite"
    with torch.no_grad():
        litert_torch.convert(TwoSteps().eval(), (torch.randn(*shape),)).export(str(out))
    assert _fully_connected_weights(out) == (1 if clamped else 2)


@pytest.mark.parametrize("reshaped", [True, False])
def test_the_attention_output_and_its_gate_meet_at_one_rank(tmp_path: Path, reshaped: bool):
    # The head's attention output is 2-D (n, width) and its gate 3-D (1, 1, width); the step
    # reshapes the gate to 2-D before `_gated` so the multiply's operands share a rank, the
    # shape LiteRT's Metal GPU computes right (a 2-D tensor times a 3-D constant it does not).
    torch = pytest.importorskip("torch")
    litert_torch = pytest.importorskip("litert_torch")
    from litetune import vla_pi05_script as ps

    ns = _namespace(ps.GRAPHS_SOURCE)
    torch.manual_seed(0)
    module: Any = torch.nn.Module

    class Step(module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = torch.nn.Linear(64, 32, bias=False)
            self.register_buffer("gate", torch.randn(1, 1, 32))

        def forward(self, o: Any) -> Any:
            n = o.shape[0]
            gate = self.gate.reshape(-1, self.gate.shape[-1]) if reshaped else self.gate
            return ns["_gated"](torch, self.o_proj(o), gate).reshape(1, n, -1)

    o = torch.randn(50, 64)
    with torch.no_grad():
        same = Step().eval()
        torch.manual_seed(0)
        want = (same.o_proj(o) * same.gate).reshape(1, 50, -1)
        assert torch.equal(same(o), want)
        out = tmp_path / "step.tflite"
        litert_torch.convert(same, (o,)).export(str(out))
    ranks = _tensor_ranks(out, "MUL")
    assert ranks
    assert all(len(set(r)) == 1 for r in ranks) == reshaped


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_merge_keeps_the_adapters_update_in_float32_and_loses_it_in_bfloat16(dtype):
    # `save_policy` merges π0.5 in float32: in LeRobot's bfloat16 a small LoRA update on a weight
    # of ordinary size is rounded away.
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    ns = _namespace(_VLA_TRAIN_SCRIPT)
    torch.manual_seed(0)
    module: Any = torch.nn.Module

    class Tiny(module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(64, 64, bias=False)

    base = Tiny().to(getattr(torch, dtype))
    config = peft.LoraConfig(r=4, lora_alpha=4, target_modules=["proj"], init_lora_weights=False)
    model = peft.get_peft_model(base, config)
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data = torch.full_like(param.data, 1e-2)
    before, expected = ns["expected_deltas"](model)
    assert set(expected) == {"proj.weight"}
    merged = model.merge_and_unload()
    after = merged.state_dict()
    got = ns["merge_change"](before, after, expected)
    assert got["changed_tensors"] == 1 and got["lost_tensors"] == 0
    # Each merge is base + update within its dtype's rounding; only float32 holds the update.
    kept = after["proj.weight"].float() - before["proj.weight"].float() - expected["proj.weight"]
    kept = (kept.abs().max() / expected["proj.weight"].abs().max()).item()
    assert (kept < 1e-3) if dtype == "float32" else (kept > 0.1)


# The base file's names in v044's layout (every key under `model.`) and in OpenPI's (no prefix,
# the time MLP as `action_time_mlp_in`), which LeRobot 0.7.1 renames on load (`pi05_state_name`).
LAYOUTS = {
    "lerobot": {
        "model.time_mlp_in.weight": "model.time_mlp_in.weight",
        "model.kept.weight": "model.kept.weight",
    },
    "openpi": {
        "model.time_mlp_in.weight": "action_time_mlp_in.weight",
        "model.kept.weight": "kept.weight",
    },
}


def _pi05_lora_checkpoint(tmp_path: Path, layout: str = "lerobot") -> tuple[Any, Path, Path, Any]:
    """A tiny stand-in for PI05Policy, its weights under `model.` as PI05Policy's are, its base
    written as a bfloat16 model.safetensors in `layout`'s names, and a LeRobot-shaped LoRA
    checkpoint of it on the time MLP whose config asks for bfloat16, as v044's does."""
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    configuration = pytest.importorskip("lerobot.policies.pi05.configuration_pi05")
    from safetensors.torch import save_file

    modeling = pytest.importorskip("lerobot.policies.pi05.modeling_pi05")
    policy_class = modeling.PI05Policy

    class LeRobotKeys:
        # PI05Policy's own load-time key conversion, run on a policy-less stand-in: litetune's
        # names are checked against LeRobot's code, not against litetune's own rule.
        config = configuration.PI05Config()
        _convert_openpi_state_dict = policy_class._convert_openpi_state_dict
        _fix_pytorch_state_dict_keys = policy_class._fix_pytorch_state_dict_keys
        _prepare_pretrained_state_dict = policy_class._prepare_pretrained_state_dict

    module: Any = torch.nn.Module
    base_dir = tmp_path / "base"
    base_dir.mkdir()

    class Inner(module):
        def __init__(self) -> None:
            super().__init__()
            self.time_mlp_in = torch.nn.Linear(64, 64, bias=False)
            self.kept = torch.nn.Linear(64, 64, bias=False)

    class Tiny(module):
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.config = config
            torch.manual_seed(0)
            self.model = Inner()

        @classmethod
        def from_pretrained(cls, name: Any, *, config: Any = None, revision: Any = None) -> Any:
            from safetensors.torch import load_file

            policies = pytest.importorskip("lerobot.configs.policies")
            config = (
                config if config is not None else policies.PreTrainedConfig.from_pretrained(name)
            )
            dtype = config.dtype
            policy = cls(config).to(getattr(torch, dtype) if isinstance(dtype, str) else dtype)
            # LeRobot's load renames OpenPI's keys and adds the prefix (modeling_pi05.py).
            state = load_file(str(Path(name) / "model.safetensors"))
            policy.load_state_dict(LeRobotKeys()._convert_openpi_state_dict(state))
            return policy

    base = Tiny(configuration.PI05Config()).to(torch.bfloat16)
    save_file(
        {LAYOUTS[layout][k]: v.contiguous() for k, v in base.state_dict().items()},
        str(base_dir / "model.safetensors"),
    )
    checkpoint = tmp_path / "checkpoint"
    configuration.PI05Config(dtype=torch.bfloat16).save_pretrained(checkpoint)
    lora = peft.LoraConfig(
        r=4, lora_alpha=4, target_modules=["time_mlp_in"], init_lora_weights=False
    )
    adapted = peft.get_peft_model(Tiny(configuration.PI05Config()), lora)
    for name, param in adapted.named_parameters():
        if "lora_" in name:
            param.data = torch.full_like(param.data, 1e-2)
    adapted.peft_config["default"].base_model_name_or_path = str(base_dir)
    adapted.save_pretrained(checkpoint)
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        (checkpoint / name).write_text(json.dumps({"name": name, "steps": []}), encoding="utf-8")
    return Tiny, base_dir, checkpoint, torch


def test_save_policy_merges_a_pi05_adapter_in_float32(tmp_path: Path):
    # `save_policy` builds the base in float32 for the merge, so the update survives it.
    Tiny, _, checkpoint, torch = _pi05_lora_checkpoint(tmp_path)
    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    ns = _namespace(_VLA_TRAIN_SCRIPT)
    ns["policy_class"] = lambda kind: Tiny

    policy, adapter = ns["save_policy"](checkpoint, tmp_path / "policy", "pi05")

    assert adapter["merge"]["changed_tensors"] == 1 and adapter["merge"]["lost_tensors"] == 0
    assert policy.model.time_mlp_in.weight.dtype == torch.float32


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_merged_pi05_is_written_in_its_bases_layout(tmp_path: Path, layout: str):
    # Each tensor the adapter left alone is the base's, byte for byte, under its name and in its
    # dtype; the adapted one is float32 under the base's name and holds the update, whether the
    # base names it as LeRobot does or as OpenPI does; the config asks for float32.
    Tiny, base_dir, checkpoint, torch = _pi05_lora_checkpoint(tmp_path, layout)
    from safetensors import safe_open

    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    ns = _namespace(_VLA_TRAIN_SCRIPT)
    ns["policy_class"] = lambda kind: Tiny
    names = LAYOUTS[layout]

    policy, _ = ns["save_policy"](checkpoint, tmp_path / "policy", "pi05")

    with (
        safe_open(str(base_dir / "model.safetensors"), "pt") as base,
        safe_open(str(tmp_path / "policy" / "model.safetensors"), "pt") as out,
    ):
        assert set(out.keys()) == set(base.keys()) == set(names.values())
        kept_name = names["model.kept.weight"]
        kept = out.get_tensor(kept_name)
        assert kept.dtype == torch.bfloat16
        assert torch.equal(kept.view(torch.int16), base.get_tensor(kept_name).view(torch.int16))
        mlp_name = names["model.time_mlp_in.weight"]
        mlp = out.get_tensor(mlp_name)
        assert mlp.dtype == torch.float32
        assert torch.equal(mlp, policy.model.time_mlp_in.weight.detach().float())
        assert not torch.equal(mlp, base.get_tensor(mlp_name).float())
    saved = json.loads((tmp_path / "policy" / "config.json").read_text(encoding="utf-8"))
    # LeRobot builds the policy in the config's dtype: in bfloat16 the update would round away.
    assert saved["dtype"] == "float32" and not saved["use_peft"]


def test_a_merge_whose_base_lacks_an_adapted_weight_is_refused(tmp_path: Path):
    Tiny, base_dir, checkpoint, torch = _pi05_lora_checkpoint(tmp_path)
    from safetensors.torch import save_file

    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    save_file(
        {"model.kept.weight": torch.zeros(64, 64, dtype=torch.bfloat16)},
        str(base_dir / "elsewhere.safetensors"),
    )
    ns = _namespace(_VLA_TRAIN_SCRIPT)
    ns["policy_class"] = lambda kind: Tiny
    policy = Tiny(types.SimpleNamespace(dtype=torch.float32))

    with pytest.raises(ValueError, match="has no model.time_mlp_in.weight"):
        ns["write_in_base_layout"](
            policy,
            base_dir / "elsewhere.safetensors",
            tmp_path / "out",
            ["model.time_mlp_in.weight"],
        )


def test_a_merge_whose_base_holds_an_adapted_weight_at_another_shape_is_refused(tmp_path: Path):
    Tiny, base_dir, _, torch = _pi05_lora_checkpoint(tmp_path)
    from safetensors.torch import save_file

    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    save_file(
        {"action_time_mlp_in.weight": torch.zeros(32, 64, dtype=torch.bfloat16)},
        str(base_dir / "narrow.safetensors"),
    )
    ns = _namespace(_VLA_TRAIN_SCRIPT)
    policy = Tiny(types.SimpleNamespace(dtype=torch.float32))
    with pytest.raises(
        ValueError, match=r"action_time_mlp_in.weight is \(64, 64\) merged and \(32, 64\)"
    ):
        ns["write_in_base_layout"](
            policy,
            base_dir / "narrow.safetensors",
            tmp_path / "out",
            ["model.time_mlp_in.weight"],
        )
    assert not (tmp_path / "out").exists()


def test_a_merged_pi05_keeps_its_bases_safetensors_metadata(tmp_path: Path):
    Tiny, base_dir, _, torch = _pi05_lora_checkpoint(tmp_path)
    configuration = pytest.importorskip("lerobot.policies.pi05.configuration_pi05")
    from safetensors import safe_open
    from safetensors.torch import save_file

    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    base = Tiny(configuration.PI05Config()).to(torch.bfloat16)
    metadata = {"format": "pt", "written_by": "the base's own save"}
    save_file(
        {k: v.contiguous() for k, v in base.state_dict().items()},
        str(base_dir / "tagged.safetensors"),
        metadata=metadata,
    )
    ns = _namespace(_VLA_TRAIN_SCRIPT)
    out = tmp_path / "out"
    out.mkdir()
    ns["write_in_base_layout"](
        Tiny(configuration.PI05Config()),
        base_dir / "tagged.safetensors",
        out,
        ["model.time_mlp_in.weight"],
    )
    with safe_open(str(out / "model.safetensors"), "pt") as written:
        assert written.metadata() == metadata


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_merged_pi05_loads_back_unchanged_as_lerobot_loads_it(tmp_path: Path, layout: str):
    # LeRobot's from_pretrained, given no config, builds the policy in the saved config's dtype:
    # the merged weights come back exactly as the merge left them, as convert and verify read it.
    Tiny, _, checkpoint, torch = _pi05_lora_checkpoint(tmp_path, layout)
    from litetune.vla_tune import _VLA_TRAIN_SCRIPT

    ns = _namespace(_VLA_TRAIN_SCRIPT)
    ns["policy_class"] = lambda kind: Tiny
    policy, _ = ns["save_policy"](checkpoint, tmp_path / "policy", "pi05")

    reload = ns["reload_check"](policy, tmp_path / "policy", "pi05")
    loaded = Tiny.from_pretrained(tmp_path / "policy")

    assert reload["max_abs_diff"] == 0.0 and reload["tensors"] == 2
    assert loaded.model.time_mlp_in.weight.dtype == torch.float32
    assert torch.equal(loaded.model.time_mlp_in.weight, policy.model.time_mlp_in.weight)


# -- the rank-2 rewrite of LiteRT#12496's fully connected ops (`vla_pi05.RANK2_FC_SOURCE`) --------

# Names as the π0.5 head graph's converter writes them (int4 head.tflite, 2026-12-27).
_HEAD = "__main__.head_graph.<locals>.Head"
_OUT_PROJ = f"{_HEAD}/torch.nn.modules.linear.Linear_action_out_proj;;{_HEAD};"
_IN_PROJ = f"{_HEAD}/torch.nn.modules.linear.Linear_action_in_proj;"


def _rank2_namespace() -> dict[str, Any]:
    pytest.importorskip("ai_edge_litert.compiled_model")
    pytest.importorskip("flatbuffers")
    from litetune.vla_pi05 import RANK2_FC_SOURCE

    ns: dict[str, Any] = {"__name__": "pi05_rank2_test", "os": __import__("os")}
    exec(compile(RANK2_FC_SOURCE, "<pi05-rank2>", "exec"), ns)
    return ns


def _stub_head(path: Path, outside: bool, int4: bool = False, two_codes: bool = False) -> None:
    """A graph of the head's shapes: two fully connected ops of one int8 weight on [1, 50, 64]
    inputs giving [50, 32] (LiteRT#12496's case), and three it must leave alone: float weights,
    keep_num_dims, and a two-dimensional input. `outside`: every buffer past the flatbuffer at
    an offset, as the converter writes a quantized file; otherwise inside it. `int4`: the
    weight int4 channelwise, two values to a byte, instead of int8."""
    flatbuffers = pytest.importorskip("flatbuffers")
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")

    rng = np.random.default_rng(3)
    m = s.ModelT()
    m.version = 3
    code = s.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = s.BuiltinOperator.FULLY_CONNECTED
    code.version = 4
    m.operatorCodes = [code]
    if two_codes:
        # A second FULLY_CONNECTED entry, at another version, which the second op reads.
        later = s.OperatorCodeT()
        later.builtinCode = later.deprecatedBuiltinCode = s.BuiltinOperator.FULLY_CONNECTED
        later.version = 5
        m.operatorCodes.append(later)
    blobs = [b""]

    def buffer(data: bytes) -> int:
        blobs.append(data)
        return len(blobs) - 1

    tensors: list[Any] = []

    def tensor(name: str, shape: list[int], ttype: int, buf: int = 0, scales: Any = None) -> int:
        t = s.TensorT()
        t.name, t.shape, t.type, t.buffer = name.encode(), shape, ttype, buf
        if scales is not None:
            q = s.QuantizationParametersT()
            q.scale, q.zeroPoint, q.quantizedDimension = list(scales), [0] * len(scales), 0
            t.quantization = q
        tensors.append(t)
        return len(tensors) - 1

    if int4:
        q = rng.integers(-7, 8, (32, 64)).astype(np.int8)
        nibbles = (q & 0xF).astype(np.uint8).reshape(32, 32, 2)
        data, wtype = (nibbles[..., 0] | (nibbles[..., 1] << 4)).tobytes(), s.TensorType.INT4
    else:
        data = rng.integers(-127, 128, (32, 64), dtype=np.int8).tobytes()
        wtype = s.TensorType.INT8
    w8 = tensor(
        "arith.constant1",
        [32, 64],
        wtype,
        buffer(data),
        rng.uniform(0.001, 0.01, 32).astype(np.float32),
    )
    wf = tensor(
        "arith.constant2",
        [16, 64],
        s.TensorType.FLOAT32,
        buffer(rng.standard_normal((16, 64)).astype(np.float32).tobytes()),
    )
    x1 = tensor("args_0", [1, 50, 64], s.TensorType.FLOAT32)
    x2 = tensor("args_1", [1, 50, 64], s.TensorType.FLOAT32)
    x3 = tensor("args_2", [50, 64], s.TensorType.FLOAT32)
    outs = [
        (x1, w8, tensor(_OUT_PROJ, [50, 32], s.TensorType.FLOAT32), False),
        (x2, w8, tensor(_OUT_PROJ + "1", [50, 32], s.TensorType.FLOAT32), False),
        (x1, wf, tensor(_IN_PROJ, [50, 16], s.TensorType.FLOAT32), False),
        (x2, w8, tensor(_IN_PROJ + "1", [1, 50, 32], s.TensorType.FLOAT32), True),
        (x3, w8, tensor(_IN_PROJ + "2", [50, 32], s.TensorType.FLOAT32), False),
    ]
    ops = []
    for k, (x, w, y, keep) in enumerate(outs):
        op = s.OperatorT()
        op.opcodeIndex = 1 if two_codes and k == 1 else 0
        op.inputs, op.outputs = [x, w, -1], [y]
        op.builtinOptionsType = s.BuiltinOptions.FullyConnectedOptions
        op.builtinOptions = s.FullyConnectedOptionsT()
        op.builtinOptions.keepNumDims = keep
        ops.append(op)
    sub = s.SubGraphT()
    sub.tensors, sub.operators = tensors, ops
    sub.inputs, sub.outputs = [x1, x2, x3], [y for _, _, y, _ in outs]
    m.subgraphs = [sub]
    sig = s.SignatureDefT()
    sig.signatureKey, sig.subgraphIndex = b"serving_default", 0

    def tmap(i: int) -> Any:
        tm = s.TensorMapT()
        tm.name, tm.tensorIndex = tensors[i].name, i
        return tm

    sig.inputs = [tmap(i) for i in sub.inputs]
    sig.outputs = [tmap(i) for i in sub.outputs]
    m.signatureDefs = [sig]
    m.buffers = []
    for blob in blobs:
        b = s.BufferT()
        if blob and not outside:
            b.data = np.frombuffer(blob, np.uint8)
        elif blob:
            b.offset, b.size = 1, len(blob)
        m.buffers.append(b)

    def pack() -> bytes:
        builder = flatbuffers.Builder(1024)
        builder.Finish(m.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())

    head = pack()
    if outside:
        at = -(-len(head) // 64) * 64
        for b, blob in zip(m.buffers, blobs, strict=True):
            if blob:
                b.offset, at = at, -(-(at + len(blob)) // 64) * 64
        head = pack()
        with path.open("wb") as f:
            f.write(head)
            for b, blob in zip(m.buffers, blobs, strict=True):
                if blob:
                    f.write(b"\0" * (b.offset - f.tell()))
                    f.write(blob)
    else:
        path.write_bytes(head)


def _graph(path: Path) -> tuple[list[tuple[str, list[str], list[str]]], dict[str, bytes]]:
    """Each op as (op, input names, output names), and each constant tensor's bytes by name."""
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")

    raw = path.read_bytes()
    m = s.Model.GetRootAs(raw, 0)
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if not k.startswith("_")}
    codes = [
        max(m.OperatorCodes(i).BuiltinCode(), m.OperatorCodes(i).DeprecatedBuiltinCode())
        for i in range(m.OperatorCodesLength())
    ]
    g = m.Subgraphs(0)

    def name(i: int) -> str:
        return "-" if i < 0 else g.Tensors(i).Name().decode()

    ops = []
    for o in range(g.OperatorsLength()):
        op = g.Operators(o)
        ops.append(
            (
                names[codes[op.OpcodeIndex()]],
                [name(int(i)) for i in op.InputsAsNumpy()],
                [name(int(i)) for i in op.OutputsAsNumpy()],
            )
        )
    consts = {}
    for t in range(g.TensorsLength()):
        tensor = g.Tensors(t)
        b = m.Buffers(tensor.Buffer())
        if b.DataLength():
            consts[tensor.Name().decode()] = b.DataAsNumpy().tobytes()
        elif b.Offset() > 1:
            consts[tensor.Name().decode()] = raw[b.Offset() : b.Offset() + b.Size()]
    return ops, consts


def _cpu_outputs(path: Path) -> dict[str, np.ndarray]:
    compiled = pytest.importorskip("ai_edge_litert.compiled_model")
    accel = pytest.importorskip("ai_edge_litert.hardware_accelerator")
    opts = pytest.importorskip("ai_edge_litert.options")
    model = compiled.CompiledModel.from_file(
        str(path),
        options=opts.Options(
            hardware_accelerators=accel.HardwareAccelerator.CPU,
            cpu_options=opts.CpuOptions(num_threads=1),
        ),
    )
    rng = np.random.default_rng(11)
    ins = model.get_input_tensor_details("serving_default")
    bufs = {}
    for name, d in ins.items():
        b = model.create_input_buffer_by_name("serving_default", name)
        b.write(rng.standard_normal([int(x) for x in d["shape"]]).astype(np.float32))
        bufs[name] = b
    outd = model.get_output_tensor_details("serving_default")
    outs = {n: model.create_output_buffer_by_name("serving_default", n) for n in outd}
    model.run_by_name("serving_default", bufs, outs)
    return {n: outs[n].read(int(np.prod(outd[n]["shape"])), np.float32) for n in outd}


@pytest.mark.parametrize("two_codes", [False, True], ids=["one-fc-code", "two-fc-codes"])
@pytest.mark.parametrize("int4", [False, True], ids=["int8", "int4"])
@pytest.mark.parametrize("outside", [True, False], ids=["buffers-outside", "buffers-inside"])
def test_rank2_puts_a_reshape_before_each_quantized_rank3_to_rank2_fully_connected(
    tmp_path: Path, outside: bool, int4: bool, two_codes: bool
):
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, outside, int4, two_codes)
    before_ops, before_consts = _graph(path)
    want = _cpu_outputs(path)

    assert ns["rank2_fully_connected"](path) == 2

    ops, consts = _graph(path)
    assert [o for o, _, _ in ops] == [
        "RESHAPE",
        "FULLY_CONNECTED",
        "RESHAPE",
        "FULLY_CONNECTED",
        "FULLY_CONNECTED",
        "FULLY_CONNECTED",
        "FULLY_CONNECTED",
    ]
    # Each rewritten op reads the reshape of its own input; its weight and output are the same.
    for (reshape, fc), (_, old_in, old_out) in zip(
        ((ops[0], ops[1]), (ops[2], ops[3])), before_ops[:2], strict=True
    ):
        assert reshape[1][0] == old_in[0] and reshape[2] == [old_in[0] + "/rank2"]
        assert fc[1] == [old_in[0] + "/rank2", *old_in[1:]] and fc[2] == old_out
        assert consts[old_in[0] + "/rank2_shape"] == np.array([50, 64], "<i4").tobytes()
    assert ops[4:] == before_ops[2:]
    # Every constant of the old graph keeps its bytes, the int8 weight among them.
    assert {k: v for k, v in consts.items() if not k.endswith("/rank2_shape")} == before_consts
    assert "arith.constant1" in before_consts
    if outside:
        s = pytest.importorskip("ai_edge_litert.schema_py_generated")

        m = s.Model.GetRootAs(path.read_bytes(), 0)
        offsets = [m.Buffers(i).Offset() for i in range(m.BuffersLength())]
        assert [o % 64 for o in offsets if o > 1] and all(o % 64 == 0 for o in offsets if o > 1)
    got = _cpu_outputs(path)
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].tobytes() == want[name].tobytes(), name


@pytest.mark.parametrize("int4", [True, False], ids=["int4", "int8"])
def test_verify_reads_from_the_file_whether_the_rank2_rewrite_is_still_needed(
    tmp_path: Path, int4: bool
):
    # Two int4 ops of LiteRT#12496's shape before the rewrite, none after; int8 ones, which
    # Linux's GPU accelerator compiled, are not counted.
    from litetune.vla_pi05_verify import PI05_CANDIDATE_SOURCE

    count = _namespace(PI05_CANDIDATE_SOURCE)["pi05_rank3_int4_fc"]
    path = tmp_path / "head.tflite"
    _stub_head(path, True, int4)
    assert count(str(path)) == (2 if int4 else 0)
    _rank2_namespace()["rank2_fully_connected"](path)
    assert count(str(path)) == 0


def test_rank2_leaves_a_file_with_no_such_op_byte_for_byte(tmp_path: Path):
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, True)
    assert ns["rank2_fully_connected"](path) == 2
    once, inode = path.read_bytes(), path.stat().st_ino
    assert ns["rank2_fully_connected"](path) == 0
    assert path.read_bytes() == once and path.stat().st_ino == inode
    assert not (tmp_path / "head.tflite.rank2").exists()


def _edit_first_fc(path: Path, change: Callable[[Any, Any], None]) -> None:
    """Unpack the stub graph at `path`, let `change` edit (model, first op's input tensor), and
    pack it again (the stub's buffers inside the flatbuffer, so nothing is past it)."""
    flatbuffers = pytest.importorskip("flatbuffers")
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")

    m = s.ModelT.InitFromPackedBuf(bytearray(path.read_bytes()), 0)
    sub = m.subgraphs[0]
    change(m, sub.tensors[sub.operators[0].inputs[0]])
    builder = flatbuffers.Builder(1 << 16)
    builder.Finish(m.Pack(builder), file_identifier=b"TFL3")
    path.write_bytes(bytes(builder.Output()))


def _quantize_input(m: Any, x: Any) -> None:
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")
    q = s.QuantizationParametersT()
    q.scale, q.zeroPoint = [0.5], [0]
    x.quantization = q


def _dynamic_input(m: Any, x: Any) -> None:
    x.shapeSignature = [1, -1, 64]


def _wider_input(m: Any, x: Any) -> None:
    x.shape = [1, 50, 65]


def _more_rows(m: Any, x: Any) -> None:
    x.shape = [1, 51, 64]


def _quantization(**fields: Any) -> Callable[[Any, Any], None]:
    """An input quantized by `fields` alone: a min, a max or details, with no scale."""

    def change(m: Any, x: Any) -> None:
        s = pytest.importorskip("ai_edge_litert.schema_py_generated")
        q = s.QuantizationParametersT()
        for name, value in fields.items():
            setattr(q, name, value)
        x.quantization = q

    return change


def _details_input(m: Any, x: Any) -> None:
    """An input quantized by its details alone (custom quantization), with no scale."""
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")
    custom = s.CustomQuantizationT()
    custom.custom = [1]
    q = s.QuantizationParametersT()
    q.detailsType, q.details = s.QuantizationDetails.CustomQuantization, custom
    x.quantization = q


def _large_options(m: Any, x: Any) -> None:
    op = m.subgraphs[0].operators[-1]
    op.largeCustomOptionsOffset, op.largeCustomOptionsSize = 4096, 8


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_quantize_input, "is quantized"),
        (_quantization(min=[0.0]), "is quantized"),
        (_quantization(max=[1.0]), "is quantized"),
        (_details_input, "is quantized"),
        (_dynamic_input, "dynamic shape"),
        (_wider_input, "does not flatten"),
        (_more_rows, "does not flatten"),
        (_large_options, "largeCustomOptionsOffset"),
    ],
    ids=[
        "quantized-input",
        "min",
        "max",
        "details",
        "shape-signature",
        "columns",
        "rows",
        "large-custom-options",
    ],
)
def test_rank2_refuses_an_op_its_reshape_would_not_keep(
    tmp_path: Path, change: Callable[[Any, Any], None], said: str
):
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, False)
    _edit_first_fc(path, change)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match=said):
        ns["rank2_fully_connected"](path)
    assert path.read_bytes() == before
    assert not (tmp_path / "head.tflite.rank2").exists()


def test_rank2_reuses_a_reshape_code_the_file_already_has(tmp_path: Path):
    # A RESHAPE entry already in the file, at an index other than 0: the new ops read it, and
    # no entry is added.
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, False)

    def add_reshape(m: Any, x: Any) -> None:
        code = s.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = s.BuiltinOperator.RESHAPE
        code.version = 1
        m.operatorCodes.append(code)

    _edit_first_fc(path, add_reshape)
    want = _cpu_outputs(path)
    assert ns["rank2_fully_connected"](path) == 2
    m = s.ModelT.InitFromPackedBuf(bytearray(path.read_bytes()), 0)
    assert [c.builtinCode for c in m.operatorCodes] == [
        s.BuiltinOperator.FULLY_CONNECTED,
        s.BuiltinOperator.RESHAPE,
    ]
    ops, _ = _graph(path)
    assert [o for o, _, _ in ops][:4] == [
        "RESHAPE",
        "FULLY_CONNECTED",
        "RESHAPE",
        "FULLY_CONNECTED",
    ]
    got = _cpu_outputs(path)
    assert all(got[n].tobytes() == want[n].tobytes() for n in want)


def test_rank2_flattens_a_batch_above_one_to_the_outputs_rows(tmp_path: Path):
    # [2, 25, 64] into [50, 32]: the reshape is to [batch * rows, columns].
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, False)

    def batch(m: Any, x: Any) -> None:
        x.shape = [2, 25, 64]

    _edit_first_fc(path, batch)
    want = _cpu_outputs(path)
    assert ns["rank2_fully_connected"](path) == 2
    _, consts = _graph(path)
    assert consts["args_0/rank2_shape"] == np.array([50, 64], "<i4").tobytes()
    got = _cpu_outputs(path)
    assert all(got[n].tobytes() == want[n].tobytes() for n in want)


def test_rank2_takes_the_converters_empty_quantization_and_matching_signature(tmp_path: Path):
    # The converter writes an empty QuantizationParametersT on a float input; a shape signature
    # equal to the shape is static.
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")
    ns = _rank2_namespace()
    path = tmp_path / "head.tflite"
    _stub_head(path, False)

    def empty(m: Any, x: Any) -> None:
        x.quantization = s.QuantizationParametersT()
        x.shapeSignature = list(x.shape)

    _edit_first_fc(path, empty)
    assert ns["rank2_fully_connected"](path) == 2
