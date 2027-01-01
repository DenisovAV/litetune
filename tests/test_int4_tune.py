"""`--recipe int4-tuned`: GPTQ's int4 tuned on a GPU (`int4_tune`), on the convert path.

The tuning script needs torch and a GPU, which the test environment does not have: its part of
`StageEnv.run` is faked (`TuneFake`), on top of `test_int4_gptq`'s GPTQ fake and `test_export`'s
exporter. What the script itself computes is checked where it runs, in the measurements.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from test_export import FakeToolchain, request_for, toolchain  # noqa: F401
from test_int4_gptq import GptqFake, gptq_request, split  # noqa: F401

from litetune import envs, int4_gptq, int4_tune
from litetune.checks import Outcome
from litetune.export import run_export
from litetune.recipes import ALIASES, resolve, tuned

TUNING = {
    "tuned": True,
    "device": "cuda",
    "steps": 400,
    "fit_rows": 768,
    "choose_rows": 96,
    "layers": 3,
    "norms": 2,
    "biases": 0,
    "kl_before": 0.2,
    "kl_after": 0.1,
}


class TuneFake(GptqFake):
    """`GptqFake`, and the tuning script: its GPU check and its tuning."""

    def __init__(self, exporter: FakeToolchain) -> None:
        super().__init__(exporter)
        self.probes: list[dict] = []
        self.tunes: list[dict] = []
        self.probe_answer: dict = {"method": "tuned", "device": "cuda"}
        self.tune_answer: dict = {"method": "tuned", "tuning": TUNING}
        self.tune_returncode = 0
        # The tuning runs past its time limit (`StageEnv.run` raising `TimeoutExpired`).
        self.tune_timeout = False
        self.tune_stderr = "Traceback\nRuntimeError: boom"

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if args[0] == "python" and Path(args[1]).name == "litetune_int4_tune.py":
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            if spec["mode"] == "probe":
                self.probes.append(spec)
                Path(args[3]).write_text(json.dumps(self.probe_answer), encoding="utf-8")
                return subprocess.CompletedProcess(args, 0, "", "")
            self.tunes.append(spec | {"timeout": timeout})
            if self.tune_timeout:
                raise subprocess.TimeoutExpired(args, timeout or 0)
            if self.tune_returncode:
                return subprocess.CompletedProcess(args, self.tune_returncode, "", self.tune_stderr)
            if self.tune_answer.get("method") == "tuned":
                Path(spec["out"]).mkdir(parents=True)
                (Path(spec["out"]) / "config.json").write_text("{}", encoding="utf-8")
            Path(args[3]).write_text(json.dumps(self.tune_answer), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout, **kwargs)


@pytest.fixture
def tune_fake(toolchain, monkeypatch) -> TuneFake:  # noqa: F811
    fake = TuneFake(toolchain)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def exporter_flags(call) -> dict[str, str]:
    return dict(a.removeprefix("--").split("=", 1) for a in call.argv[2:] if "=" in a)


def test_int4_tuned_names_int4s_layout_and_is_told_apart_by_its_name():
    assert "int4-tuned" in ALIASES
    assert resolve("int4-tuned") == resolve("int4")
    assert tuned("int4-tuned") and tuned(" int4-tuned ")
    assert not tuned("int4") and not tuned("dynamic_wi4b32_afp32")


def test_int4_tuned_exports_the_tuned_checkpoint_and_checks_the_bundle_against_it(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    result = run_export(gptq_request(request_for, split, ("int4-tuned",)))
    (export,) = result.exports
    assert export.ok, export.check.detail
    (gptq,) = tune_fake.gptq_runs
    (tune,) = tune_fake.tunes
    assert tune["gptq_checkpoint"] == gptq["out"]
    assert tune["data"] == str(split)
    (call,) = tune_fake.toolchain.exports
    assert exporter_flags(call)["model"] == tune["out"]
    (compared,) = tune_fake.compares
    assert compared["checkpoint"] == tune["out"]
    assert export.int4 is not None and export.int4["tuning"]["tuned"] is True
    assert "tuned on cuda for 400 steps" in export.check.detail
    # Both checkpoints are float copies of the model: neither outlives the sweep.
    assert not Path(gptq["out"]).exists() and not Path(tune["out"]).exists()


def test_int4_and_int4_tuned_make_two_files_from_one_gptq_run(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    result = run_export(gptq_request(request_for, split, ("int4", "int4-tuned")))
    assert [e.recipe for e in result.exports] == ["int4", "int4-tuned"]
    assert all(e.ok for e in result.exports), [e.check.detail for e in result.exports]
    assert len(tune_fake.gptq_runs) == 1 and len(tune_fake.tunes) == 1
    models = [exporter_flags(c)["model"] for c in tune_fake.toolchain.exports]
    assert models == [tune_fake.gptq_runs[0]["out"], tune_fake.tunes[0]["out"]]
    assert result.exports[0].int4 is not None and result.exports[0].int4["tuning"] is None


def test_without_a_gpu_int4_tuned_refuses_before_gptq_runs(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.probe_answer = {
        "method": "not_tuned",
        "reason": "int4-tuned tunes on a GPU, and the export environment sees none",
    }
    result = run_export(gptq_request(request_for, split, ("int8", "int4-tuned")))
    assert tune_fake.gptq_runs == [] and tune_fake.toolchain.exports == []
    assert result.exports == []
    assert result.not_attempted == ("int8", "int4-tuned")
    refused = next(c for c in result.checks.checks if c.name == int4_tune.CHECK_NAME)
    assert refused.outcome is Outcome.UNCHECKED
    assert "sees none" in refused.detail


def test_a_sweep_without_int4_tuned_asks_for_no_gpu(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.probe_answer = {"method": "not_tuned", "reason": "no GPU"}
    result = run_export(gptq_request(request_for, split, ("int4",)))
    assert tune_fake.probes == []
    assert result.exports[0].ok


def test_int4_tuned_with_one_table_for_the_lookup_and_the_head_is_refused_first(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    request = request_for(
        ("int4-tuned",), gptq=True, calibration_data=split, externalize_embedder=False
    )
    result = run_export(request)
    assert tune_fake.probes == [] and tune_fake.gptq_runs == []
    refused = next(c for c in result.checks.checks if c.name == int4_tune.CHECK_NAME)
    assert "--no-externalize-embedder" in refused.detail


def test_a_tuning_that_gains_too_little_exports_nothing_in_its_place(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.tune_answer = {
        "method": "not_tuned",
        "reason": "tuning moved the KL from 0.10000 to 0.09500, less than 10% nearer",
        "tuning": {"tuned": False},
    }
    result = run_export(gptq_request(request_for, split, ("int4", "int4-tuned")))
    plain, tuned_export = result.exports
    assert plain.ok
    assert tuned_export.artifact is None
    assert tuned_export.check.outcome is Outcome.UNCHECKED
    assert "less than 10% nearer" in tuned_export.check.detail
    assert "--recipe int4" in tuned_export.check.detail
    # Only GPTQ's file was exported: nothing in the tuned one's place.
    assert len(tune_fake.toolchain.exports) == 1


def test_a_tuning_step_that_fails_exports_nothing(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.tune_returncode = 1
    result = run_export(gptq_request(request_for, split, ("int4-tuned",)))
    (export,) = result.exports
    assert export.artifact is None and export.check.outcome is Outcome.UNCHECKED
    assert "the tuning step exited 1" in export.check.detail
    assert tune_fake.toolchain.exports == []


def test_a_tuning_step_that_raised_says_where(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.tune_returncode = 1
    tune_fake.tune_stderr = (
        "Traceback (most recent call last):\n"
        '  File "/work/tuned/litetune_int4_tune.py", line 812, in fit\n'
        "    loss.backward()\n"
        "RuntimeError: boom\n"
    )
    result = run_export(gptq_request(request_for, split, ("int4-tuned",)))
    (export,) = result.exports
    assert (
        "the tuning step exited 1: RuntimeError: boom (litetune_int4_tune.py line 812, in fit)"
        in export.check.detail
    )


def test_gptq_rounded_leaves_nothing_to_tune(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    tune_fake.gptq_report = {
        "method": "round_to_nearest",
        "reason": "no stack of decoder layers was found in the checkpoint",
    }
    result = run_export(gptq_request(request_for, split, ("int4-tuned",)))
    (export,) = result.exports
    assert export.artifact is None and export.check.outcome is Outcome.UNCHECKED
    assert "nothing to tune" in export.check.detail
    assert tune_fake.tunes == [] and tune_fake.toolchain.exports == []


def test_the_tuning_script_compiles():
    compile(int4_tune.tune_script(), "litetune_int4_tune.py", "exec")


@pytest.mark.parametrize(
    "tuning, writer",
    [({"tuned": True}, "the tuning"), ({"tuned": False}, "the GPTQ step"), (None, "the GPTQ step")],
)
def test_the_bundle_check_names_who_wrote_the_weights(tmp_path, tuning, writer):
    class Env:
        name = "export"

        def run(self, args, timeout=0, env=None):
            report = {"shipped": 3, "equal": 3, "unmatched": [], "absent": []}
            Path(args[3]).write_text(json.dumps(report), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")

    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ, checkpoint=tmp_path / "ck", report={"tuning": tuning}
    )
    held = int4_gptq.check_bundle(Env(), tmp_path / "b", weights, tmp_path / "w", timeout=5)
    assert held.passed
    assert held.detail == f"the bundle's 3 int4 fully connected weights are the 3 {writer} wrote"


@pytest.mark.parametrize(
    "report",
    [
        {"shipped": 3, "equal": 2, "unmatched": [{"tensor": "t"}], "absent": []},
        {"shipped": 3, "equal": 3, "unmatched": [], "absent": ["w"]},
        {"shipped": 3, "equal": 2, "unmatched": [], "absent": [], "written_matched": 3},
    ],
)
def test_every_bundle_check_detail_names_who_wrote_the_weights(report):
    assert "the tuning wrote" in int4_gptq.judge(report, "the tuning").detail


# -- the script's own decisions, run without torch ------------------------------------------------


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The tuning script's functions, the `__main__` part not run."""
    import sys

    pytest.importorskip("numpy")
    folder = tmp_path / "script"
    folder.mkdir()
    path = folder / "litetune_int4_tune.py"
    path.write_text(int4_tune.tune_script(), encoding="utf-8")
    (folder / int4_gptq.CORE_FILE.name).write_bytes(int4_gptq.CORE_FILE.read_bytes())
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    namespace = {"__name__": "litetune_int4_tune", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102
    return namespace


def _torch_with(kind: str | None, free: float):
    from types import SimpleNamespace

    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: kind == "cuda", mem_get_info=lambda: (free, free + 1)
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: kind == "mps")),
        mps=SimpleNamespace(
            recommended_max_memory=lambda: free + 1e9, driver_allocated_memory=lambda: 1e9
        ),
    )


@pytest.mark.parametrize(
    ("kind", "free", "setting", "said"),
    [
        ("cuda", 80e9, "cpu", "LITETUNE_DEVICE is cpu"),
        (None, 0, None, "sees none"),
        ("cuda", 1e9, None, "needs about 2 GB of free memory on the GPU"),
        ("mps", 1e9, None, "this mps has 1 GB"),
    ],
)
def test_the_script_refuses_to_tune_without_a_gpu_that_holds_the_model(
    script, kind, free, setting, said
):
    with pytest.raises(script["NotTuned"], match=said):
        script["tuning_device"](_torch_with(kind, free), setting, lambda: 2e9)


@pytest.mark.parametrize("kind", ["cuda", "mps"])
def test_the_script_tunes_on_a_gpu_with_room(script, kind):
    assert script["tuning_device"](_torch_with(kind, 3e9), None, lambda: 2e9) == (kind, 2e9)


@pytest.mark.parametrize(("kind", "setting"), [(None, None), ("cuda", "cpu")])
def test_no_checkpoint_is_read_before_a_gpu_is_found(script, kind, setting):
    def need():
        raise AssertionError("the checkpoint was read to size a GPU there is none of")

    with pytest.raises(script["NotTuned"]):
        script["tuning_device"](_torch_with(kind, 80e9), setting, need)


@pytest.mark.parametrize(
    ("before", "after", "kept"),
    [
        (0.1, 0.09, True),  # exactly the 10% asked for
        (0.1, 0.0901, False),
        (0.1, float("nan"), False),
        (float("nan"), 0.01, False),
        (0.0, 0.0, False),  # nothing to gain: no tuned file
        (0.1, float("-inf"), False),
    ],
)
def test_a_tuning_is_kept_only_where_it_brought_the_kl_ten_percent_nearer(
    script, before, after, kept
):
    assert script["gained"](before, after, int4_tune.TUNING["min_gain"]) is kept


def test_the_documented_gain_is_ten_percent():
    assert int4_tune.TUNING["min_gain"] == 0.1


def test_the_rows_held_back_are_never_fitted(script):
    ids = [[i, i + 1] for i in range(200)] + [[7]]  # the last predicts nothing
    settings = dict(int4_tune.TUNING)
    fit, choose = script["split_rows"](ids, settings)
    assert len(choose) == 25 and len(fit) == 175  # an eighth of 200 held back
    assert not {tuple(r) for r in fit} & {tuple(r) for r in choose}
    assert [7] not in fit + choose


def test_too_few_rows_is_no_tuning(script):
    with pytest.raises(script["NotTuned"], match="rows to tune on"):
        script["split_rows"]([[i, i] for i in range(40)], dict(int4_tune.TUNING))


@pytest.mark.parametrize(
    ("form", "w", "g", "want"),
    [("plain", 2.0, 0.5, 3.0), ("offset", 1.0, 0.5, 2.0)],  # (1 + 1) * 1.5 - 1
)
def test_a_tuned_norm_is_written_in_its_own_form(script, form, w, g, want):
    assert script["written_norm"](w, g, form) == want


def test_litetune_device_reaches_the_gpu_check_and_the_tuning(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
    monkeypatch,
):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    run_export(gptq_request(request_for, split, ("int4-tuned",)))
    assert tune_fake.probes[0]["settings"]["device"] == "cpu"
    assert tune_fake.tunes[0]["settings"]["device"] == "cpu"


def test_a_request_that_runs_no_gptq_refuses_int4_tuned(request_for):  # noqa: F811
    with pytest.raises(ValueError, match="runs no GPTQ"):
        request_for(("int4-tuned",))


def test_the_gpu_check_leaves_no_folder_behind(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    request = gptq_request(request_for, split, ("int4-tuned",))
    run_export(request)
    assert tune_fake.probes
    assert not list((request.output_dir / int4_gptq.WORK_DIR_NAME).glob("probe.*"))


def _fake_hub(monkeypatch, snapshot, headers):
    import sys
    import types

    hub = types.ModuleType("huggingface_hub")
    asked: list[str] = []

    def snapshot_download(model, allow_patterns=None, local_files_only=False):
        assert local_files_only is True
        if snapshot is None:
            raise FileNotFoundError("not in the cache")
        return str(snapshot)

    def get_safetensors_metadata(model):
        asked.append(model)
        t = types.SimpleNamespace(shape=headers)
        info = types.SimpleNamespace(tensors={"model.layers.0.mlp.up_proj.weight": t})
        return types.SimpleNamespace(files_metadata={"m.safetensors": info})

    hub.snapshot_download = snapshot_download
    hub.get_safetensors_metadata = get_safetensors_metadata
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return asked


def test_a_hub_id_in_the_cache_is_sized_without_the_network(script, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    save_file = pytest.importorskip("safetensors.numpy").save_file
    snap = tmp_path / "snap"
    snap.mkdir()
    save_file(
        {"model.layers.0.mlp.up_proj.weight": np.zeros((4, 8), np.float32)},
        str(snap / "model.safetensors"),
    )
    asked = _fake_hub(monkeypatch, snap, [99, 99])

    needed = script["bytes_needed"]("org/model", {"headroom_bytes": 0})

    assert needed == 4 * 8 * 5 and asked == []


@pytest.mark.parametrize("cached", [False, True])
def test_a_hub_id_not_in_the_cache_is_sized_from_the_hubs_headers(
    script, tmp_path, monkeypatch, cached
):
    pytest.importorskip("safetensors")
    empty = tmp_path / "snap"
    empty.mkdir()  # a snapshot of other files, no weights
    asked = _fake_hub(monkeypatch, empty if cached else None, [4, 8])

    needed = script["bytes_needed"]("org/model", {"headroom_bytes": 0})

    assert needed == 4 * 8 * 5 and asked == ["org/model"]


@pytest.mark.parametrize("int8_head", ["int4", "int4-tuned", "dynamic_wi4b32_emb8_afp32"])
def test_a_sweep_mixing_an_int8_head_with_int4_everywhere_is_refused_before_gptq(
    request_for,  # noqa: F811
    split,  # noqa: F811
    int8_head,
):
    # One GPTQ run serves every int4 recipe of a convert: it cannot both leave the projection in
    # float for an int8 rule and put it on its grid.
    with pytest.raises(ValueError, match="run them separately"):
        gptq_request(request_for, split, (int8_head, "dynamic_wi4b32_afp32"))
    # Either kind alone, or with recipes GPTQ does not serve, is a convert as before.
    gptq_request(request_for, split, (int8_head, "dynamic_wi8_afp32"))
    gptq_request(request_for, split, ("dynamic_wi4b32_afp32", "dynamic_wi8_afp32"))


def test_the_tuning_reads_general_text_whole_as_gptq_does_and_a_split_as_before(
    tune_fake,
    request_for,  # noqa: F811
    split,  # noqa: F811
):
    """General text is whole paragraphs for a checkpoint without a chat template in GPTQ and the
    tuning alike (`int4_gptq.calibration_ids`); a split's rows are not."""
    run_export(request_for(("int4-tuned",), gptq=True))
    (gptq,) = tune_fake.gptq_runs
    (tune,) = tune_fake.tunes
    assert gptq["rendering"]["whole_rows"] is True and tune["rendering"]["whole_rows"] is True
    run_export(gptq_request(request_for, split, ("int4-tuned",)))
    assert "whole_rows" not in tune_fake.gptq_runs[-1]["rendering"]
    assert "whole_rows" not in tune_fake.tunes[-1]["rendering"]


def test_the_tuning_script_reads_mobius_table_by_the_name_int4_onnx_gives_it():
    from litetune import int4_onnx

    assert f'"{int4_onnx.TABLE_8BIT_BLOCKS}"' in int4_tune.tune_script()
