"""GPTQ for the VLA policies whose int4 is cut into several graphs (π0.5, GR00T N1.7): the split
a policy that is not a tune output calibrates on (`vla_litert.with_training_split`), π0.5's host
side, and the script's stage-by-stage GPTQ (`vla_litert.GRAPHS_GPTQ_SOURCE`) on small torch
stand-ins, run where torch is installed."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path
from typing import Any

import pytest
import test_vla_pi05 as pi05_base
from test_vla_int4_gptq import BUNDLE_OK, SPLIT
from test_vla_pi05 import checks, detail, policy_dir

from litetune import int4_gptq, recipes, vla_litert, vla_pi05
from litetune.checks import Outcome
from litetune.events import EventStream
from litetune.vla_litert import Calibration, VlaLitertExportRequest
from litetune.vla_prepare import VlaPrepareRequest

run = pi05_base.run
_home_elsewhere = pi05_base._home_elsewhere


def _split_file(tmp_path: Path, name: str = "split.json") -> Path:
    path = tmp_path / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(SPLIT), encoding="utf-8")
    return path


def _train_config(policy: Path, dataset: dict[str, Any] | None) -> None:
    body: dict[str, Any] = {} if dataset is None else {"dataset": dataset}
    (policy / "train_config.json").write_text(json.dumps(body), encoding="utf-8")


def _lerobot_dataset(root: Path) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}", encoding="utf-8")
    return root


UNTUNED = Calibration(None, None, "not a tune output", untuned=True)


# ---------------------------------------------------------------------------
# The dataset a policy that is not a tune output was trained on
# ---------------------------------------------------------------------------


def test_the_training_dataset_is_lerobots_local_copy_then_the_hub_never_its_root(
    tmp_path, monkeypatch
):
    policy = tmp_path / "policy"
    policy.mkdir()
    home = tmp_path / "lerobot"
    monkeypatch.setenv("HF_LEROBOT_HOME", str(home))
    # A root the policy file names, even one holding a LeRobot dataset, is not followed.
    root = _lerobot_dataset(tmp_path / "root")
    _train_config(policy, {"repo_id": "org/set", "root": str(root)})
    assert vla_litert.training_dataset(policy) == ("org/set", "org/set")
    copy = _lerobot_dataset(home / "org" / "set")
    assert vla_litert.training_dataset(policy) == (
        str(copy.resolve()),
        "org/set (the local copy LeRobot reads)",
    )


@pytest.mark.parametrize(
    "repo_id",
    [
        "/etc/x",
        "../x",
        "org/..",
        "org/x..",
        "o..rg/set",
        "org/../../x",
        "org\\set",
        "org",
        "a/b/c",
        "org/.hidden/x",
        "-o/x",
    ],
)
def test_a_repo_id_that_is_not_an_owner_name_hub_id_is_no_training_dataset(
    tmp_path, monkeypatch, repo_id
):
    policy = tmp_path / "policy"
    policy.mkdir()
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "lerobot"))
    _train_config(policy, {"repo_id": repo_id})
    data, about = vla_litert.training_dataset(policy)
    assert data is None and "not an owner/name Hub id" in about


def test_a_local_copy_that_resolves_out_of_lerobot_home_is_not_read(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    policy.mkdir()
    home = tmp_path / "lerobot"
    (home / "org").mkdir(parents=True)
    outside = _lerobot_dataset(tmp_path / "outside")
    (home / "org" / "set").symlink_to(outside)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(home))
    _train_config(policy, {"repo_id": "org/set"})
    assert vla_litert.training_dataset(policy) == ("org/set", "org/set")


def test_lerobot_home_is_its_variable_then_hf_home_then_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "a"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "b"))
    assert vla_litert.lerobot_home() == tmp_path / "a"
    monkeypatch.delenv("HF_LEROBOT_HOME")
    assert vla_litert.lerobot_home() == tmp_path / "b" / "lerobot"
    monkeypatch.delenv("HF_HOME")
    assert vla_litert.lerobot_home() == Path.home() / ".cache" / "huggingface" / "lerobot"


@pytest.mark.parametrize(
    ("config", "said"),
    [
        (None, "no readable train_config.json"),
        ({}, "names no training dataset"),
        ({"repo_id": ""}, "names no training dataset"),
    ],
)
def test_no_training_dataset_says_why(tmp_path, config, said):
    policy = tmp_path / "policy"
    policy.mkdir()
    if config is not None:
        _train_config(policy, config)
    data, about = vla_litert.training_dataset(policy)
    assert data is None and said in about


class _Prepared:
    def __init__(self, path: Path | None, outcome: Outcome = Outcome.PASSED) -> None:
        self.split_path = path
        self.outcome = outcome
        self.checks = types.SimpleNamespace(
            checks=[
                types.SimpleNamespace(
                    name="vla prepare split", outcome=outcome, detail="the Hub did not answer"
                )
            ]
        )


def _prepare(monkeypatch, tmp_path: Path, made: str = "split") -> list[Any]:
    from litetune import vla_prepare

    calls: list[Any] = []

    def fake(request, events=None):
        calls.append(request)
        request.output_dir.mkdir(parents=True, exist_ok=True)
        if made == "split":
            path = request.output_dir / "split.json"
            path.write_text(json.dumps(SPLIT), encoding="utf-8")
            return _Prepared(path)
        if made == "garbage":
            path = request.output_dir / "split.json"
            path.write_text("{}", encoding="utf-8")
            return _Prepared(path)
        if made == "failed":
            return _Prepared(None, Outcome.FAILED)
        return _Prepared(None, Outcome.UNCHECKED)

    monkeypatch.setattr(vla_prepare, "run_vla_prepare", fake)
    return calls


def test_an_untuned_policy_calibrates_on_the_training_episodes_of_prepares_default_split(
    tmp_path, monkeypatch
):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path)
    work = tmp_path / "out" / "work"
    got = vla_litert.with_training_split(UNTUNED, policy, work, EventStream(echo_json=False))
    # prepare's defaults: the split `verify` scores the held-out episodes of.
    (request,) = calls
    default = VlaPrepareRequest(data="x", output_dir=work)
    assert request.data == "lerobot/libero" and request.output_dir == work
    assert (request.seed, request.heldout_fraction, request.heldout_size) == (
        default.seed,
        default.heldout_fraction,
        default.heldout_size,
    )
    assert got.split is not None and got.split.train_episodes == tuple(SPLIT["train_episodes"])
    assert got.origin == vla_litert.FROM_TRAINING
    assert got.sha256 == hashlib.sha256(json.dumps(SPLIT).encode()).hexdigest()
    assert "lerobot/libero" in got.detail and "training episodes" in got.detail
    # The split is read, then its folder removed: the frames come from the dataset.
    assert not work.exists()
    assert got.as_dict()["split"]["train_episodes"] == len(SPLIT["train_episodes"])


@pytest.mark.parametrize(
    ("made", "said"),
    [("none", "check did not pass"), ("garbage", "could not be read (VlaError)")],
)
def test_a_split_prepare_could_not_make_is_no_calibration_saying_why(
    tmp_path, monkeypatch, made, said
):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    _prepare(monkeypatch, tmp_path, made)
    work = tmp_path / "work"
    got = vla_litert.with_training_split(UNTUNED, policy, work, EventStream(echo_json=False))
    assert got.split is None and said in got.detail and got.detail.startswith(UNTUNED.detail)
    assert not work.exists()
    # prepare's own words, which may name a local path, stay out of the published detail; what
    # was tried is left out of the report by `local()`.
    assert "the Hub did not answer" not in got.detail and str(work) not in got.detail
    assert work in got.local()


def test_a_tune_output_or_a_given_split_is_kept_and_prepare_never_runs(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    calls = _prepare(monkeypatch, tmp_path)
    tuned = Calibration(None, None, "its litetune.json records no split")
    events = EventStream(echo_json=False)
    assert vla_litert.with_training_split(tuned, policy, tmp_path / "w", events) is tuned
    given = vla_litert.calibration_of("x", _split_file(tmp_path))
    assert vla_litert.training_calibration(given, policy, tmp_path, events) is given
    assert calls == []


def test_a_policy_without_a_training_dataset_is_no_calibration_and_prepare_never_runs(
    tmp_path, monkeypatch
):
    policy = tmp_path / "policy"
    policy.mkdir()
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path, EventStream(echo_json=False))
    assert got.split is None and "no readable train_config.json" in got.detail and calls == []


def test_the_training_dataset_is_looked_up_once_and_no_folder_of_the_output_is_removed(
    tmp_path, monkeypatch
):
    # No dataset at the first lookup, one at a second: prepare ran on
    # `<output>/unused`, and the folder was removed whoever made it.
    policy = tmp_path / "policy"
    policy.mkdir()
    out = tmp_path / "out"
    (out / "unused").mkdir(parents=True)
    (out / "unused" / "keep.txt").write_text("someone's", encoding="utf-8")
    answers = [(None, "its train_config.json names no dataset"), ("org/set", "org/set")]
    looked: list[Any] = []

    def training_dataset(path: Any) -> Any:
        looked.append(path)
        return answers[min(len(looked) - 1, 1)]

    monkeypatch.setattr(vla_litert, "training_dataset", training_dataset)
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, out, EventStream(echo_json=False))
    assert got.split is None and got.refused is Outcome.UNCHECKED
    assert "names no dataset" in got.detail
    assert len(looked) == 1 and calls == []
    assert (out / "unused" / "keep.txt").read_text(encoding="utf-8") == "someone's"


def test_the_split_is_made_of_the_dataset_the_one_lookup_named(tmp_path, monkeypatch):
    """The other order: a dataset at the first lookup and none at a second; the
    split is made of the first one's, with no second lookup."""
    policy = tmp_path / "policy"
    policy.mkdir()
    answers = [("org/set", "org/set"), (None, "its train_config.json names no dataset")]
    looked: list[Any] = []

    def training_dataset(path: Any) -> Any:
        looked.append(path)
        return answers[min(len(looked) - 1, 1)]

    monkeypatch.setattr(vla_litert, "training_dataset", training_dataset)
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path / "out", EventStream(False))
    assert len(looked) == 1 and [c.data for c in calls] == ["org/set"]
    assert got.split is not None


def test_multiples_are_bound_to_their_subgraph_and_tensor():
    """A constant folded into one graph's tensor is that tensor's alone."""
    off = {
        "multiples": [
            {"weight": "w", "factor": -0.1, "subgraph": 1, "tensor": "t"},
            {"weight": "w", "factor": 0.5, "subgraph": 0, "tensor": "t"},
        ]
    }
    assert _ns()["multiples_of"](off) == {(1, "t"): {"w": [-0.1]}, (0, "t"): {"w": [0.5]}}


def test_the_work_folder_is_in_the_output_folder_named_for_the_process(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    calls = _prepare(monkeypatch, tmp_path)
    vla_litert.training_calibration(
        UNTUNED, policy, tmp_path / "out", EventStream(echo_json=False), auto_provision=False
    )
    (request,) = calls
    assert request.output_dir.parent == tmp_path / "out"
    assert request.output_dir.name.startswith(".vla-calibration.partial-")
    assert request.auto_provision is False


def test_a_lerobot_home_under_the_working_directory_leaves_the_dataset_the_hubs(
    tmp_path, monkeypatch
):
    """The 2026-12-31 run: HF_LEROBOT_HOME=./lerobot without a copy of lerobot/libero in it.
    prepare is given the Hub id and reads it as one."""
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    work = tmp_path / "cwd"
    (work / "lerobot").mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setenv("HF_LEROBOT_HOME", "lerobot")
    assert vla_litert.training_dataset(policy) == ("lerobot/libero", "lerobot/libero")
    assert VlaPrepareRequest(data="lerobot/libero", output_dir=tmp_path / "o").repo_id == (
        "lerobot/libero"
    )


def test_a_split_of_a_hub_id_beside_its_owners_folder_says_so_in_the_report(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    work = tmp_path / "cwd"
    (work / "lerobot").mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path)
    got = vla_litert.with_training_split(
        UNTUNED, policy, tmp_path / "w", EventStream(echo_json=False)
    )
    assert got.split is not None
    said = f"lerobot/libero was read from the Hub at {'a' * 40}, not from the folder lerobot here"
    assert said in got.detail and said in got.as_dict()["detail"]
    assert str(tmp_path) not in got.detail
    # Without the folder, nothing of one.
    (work / "lerobot").rmdir()
    got = vla_litert.with_training_split(
        UNTUNED, policy, tmp_path / "w", EventStream(echo_json=False)
    )
    assert "read from the Hub" not in got.detail


@pytest.mark.parametrize(
    ("made", "refused"),
    [("none", Outcome.UNCHECKED), ("failed", Outcome.FAILED), ("garbage", Outcome.UNCHECKED)],
)
def test_a_named_dataset_prepare_cannot_split_refuses_int4_with_prepares_outcome(
    tmp_path, monkeypatch, made, refused
):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path, EventStream(False))
    assert got.split is None and got.refused is refused
    check = vla_litert.int4_refusal(got)
    assert check is not None and check.name == vla_litert.CALIBRATION_CHECK
    assert check.outcome is refused
    assert "prepare could not split lerobot/libero" in check.detail
    assert "int4 was not written" in check.detail
    assert "The run's other recipes are written as usual" in check.detail


@pytest.mark.parametrize("repo_id", ["org\\set", "a/b/c", "../x"])
def test_a_named_dataset_that_is_no_hub_id_refuses_int4(tmp_path, monkeypatch, repo_id):
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": repo_id})
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path, EventStream(False))
    assert calls == [] and got.refused is Outcome.UNCHECKED
    check = vla_litert.int4_refusal(got)
    assert check is not None and check.outcome is Outcome.UNCHECKED


@pytest.mark.parametrize("config", [None, {}, {"repo_id": ""}, {"repo_id": 7}])
def test_a_policy_that_names_no_dataset_gets_no_int4_and_is_told_what_to_do(
    tmp_path, monkeypatch, config
):
    policy = tmp_path / "policy"
    policy.mkdir()
    if config is not None:
        _train_config(policy, config)
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path, EventStream(False))
    assert calls == [] and got.split is None
    assert vla_litert.named_dataset(policy) is None
    check = vla_litert.int4_refusal(got)
    assert check is not None and check.outcome is Outcome.UNCHECKED
    assert check.detail.startswith("int4 was not written")
    assert "run litetune prepare on your own LeRobot dataset and tune on its split" in check.detail
    assert "--calibration-data" in check.detail
    # convert onnx has no such flag: its text does not name one.
    onnx = vla_litert.int4_refusal(got, flag=False)
    assert onnx is not None and "--calibration-data" not in onnx.detail
    assert "litetune prepare" in onnx.detail
    # Nothing was made in the output folder for a dataset there is none of.
    assert list(tmp_path.iterdir()) == [policy]


def test_a_split_or_no_int4_is_no_refusal(tmp_path):
    assert vla_litert.int4_refusal(None) is None
    given = vla_litert.calibration_of("x", _split_file(tmp_path))
    assert vla_litert.int4_refusal(given) is None
    assert vla_litert.without_int4(("fp16", "int4"), None) == ("fp16", "int4")
    refused = vla_litert.int4_refusal(UNTUNED)
    assert vla_litert.without_int4(("fp16", "int4", "int8"), refused) == ("fp16", "int8")


@pytest.mark.parametrize(
    ("record", "said"),
    [
        ({"path": "/gone/split.json", "sha256": "0" * 64}, "is not on this machine"),
        ({}, "records no split"),
        (None, "hashes to"),
    ],
)
def test_a_tune_output_whose_recorded_split_is_gone_or_changed_gets_no_int4(tmp_path, record, said):
    """The suspected risk: such a tune output is not `untuned`, so no default
    split is made for it; int4 is still refused, saying why."""
    tune = tmp_path / "tune"
    tune.mkdir()
    split = _split_file(tmp_path)
    recorded = record if record is not None else {"path": str(split), "sha256": "1" * 64}
    (tune / "litetune.json").write_text(
        json.dumps({"direction": "vla", "split": recorded}), encoding="utf-8"
    )
    got = vla_litert.calibration_of(str(tune), None)
    assert got.split is None and not got.untuned and said in got.detail
    events = EventStream(echo_json=False)
    assert vla_litert.training_calibration(got, tune, tmp_path, events) is got
    check = vla_litert.int4_refusal(got)
    assert check is not None and check.outcome is Outcome.UNCHECKED and said in check.detail
    # The short way back for a split that moved.
    assert "put the split back there" in check.detail


def test_a_dataset_that_is_also_a_path_names_no_flag_convert_onnx_lacks(tmp_path, monkeypatch):
    """The diagnosis is format-neutral; only `int4_refusal` gives the action, so the
    text `convert onnx` shows never names `--calibration-data`."""
    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lerobot" / "libero").mkdir(parents=True)
    calls = _prepare(monkeypatch, tmp_path)
    got = vla_litert.training_calibration(UNTUNED, policy, tmp_path, EventStream(False))
    assert calls == [] and got.split is None
    assert "also a path under the working directory" in got.detail
    assert "--calibration-data" not in got.detail
    onnx = vla_litert.int4_refusal(got, flag=False)
    assert onnx is not None and "--calibration-data" not in onnx.detail
    litert = vla_litert.int4_refusal(got)
    assert litert is not None and "--calibration-data" in litert.detail


# ---------------------------------------------------------------------------
# π0.5's host side
# ---------------------------------------------------------------------------


def _pi05(tmp_path: Path, run, **request: Any):
    model = policy_dir(tmp_path / "policy")
    request.setdefault("recipes", ("int4",))
    req = VlaLitertExportRequest(model=str(model), output_dir=tmp_path / "out", **request)
    return vla_pi05.run_pi05_litert_export(req)


def _gptq_answer(held: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "method": int4_gptq.GPTQ,
        "episodes": 4,
        "tasks": 1,
        "frames": 40,
        "layers_gptq": 12,
        "layers_rounded": [],
        "off_grid": {"prefix": {"ops": [], "in_graph": [], "regex": None}},
        "bundle_check": held if held is not None else dict(BUNDLE_OK),
    }


def _with_int4(run, account: dict[str, Any]) -> None:
    def answer(spec: dict[str, Any]) -> dict[str, Any]:
        got = pi05_base.FakePi05Run._answer(run, spec)
        got["recipes"]["int4"]["int4_weights"] = account
        return got

    run._answer = answer


def test_with_a_split_pi05s_int4_names_the_readback_rules_and_the_frames(tmp_path, run):
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    spec = run.calls[-1]["spec"]
    (entry,) = spec["recipes"]
    assert Path(entry["gptq"]["readback"]).name == vla_litert.READBACK_RULES_NAME
    assert entry["gptq"]["off_grid_rule"] == vla_litert.off_grid_rule()
    assert spec["calibration"]["episodes"] == SPLIT["train_episodes"]
    assert spec["calibration"]["block"] == vla_litert.INT4_BLOCK
    assert Path(spec["gptq_float_dir"]).name == vla_litert.GPTQ_FLOAT_DIR
    assert result.calibration is not None and result.calibration.origin == vla_litert.FROM_FLAG


def test_pi05s_int4_by_gptq_held_by_the_graphs_is_published_with_its_account(tmp_path, run):
    _with_int4(run, _gptq_answer())
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert "int4 weights by GPTQ on 40 frames of 4 training episodes" in detail(result, name)
    (export,) = result.exports
    assert not [c.caveat for c in export.checks.checks if c.caveat]
    report = json.loads((tmp_path / "out" / "int4" / "convert.json").read_text("utf-8"))
    assert report["int4_weights"]["method"] == int4_gptq.GPTQ
    assert report["int4_weights"]["calibration"]["origin"] == vla_litert.FROM_FLAG
    # The prefix graph is quantized with the readback rules; the embed graph with int4's own.
    assert report["recipe_rules"]["prefix"] == vla_litert.recipe_rules(
        "int4", None, readback=True, off_grid=None
    )
    assert report["recipe_rules"]["embed"] == vla_litert.recipe_rules("int4", None)
    assert not any("rounded to nearest" in t for t in report["limitations"])


def test_graphs_that_do_not_hold_gptqs_weights_fail_and_are_not_published(tmp_path, run):
    held = {
        **BUNDLE_OK,
        "equal": 2,
        "unmatched": [{"tensor": "fc7", "closest": "m.fc7", "max_abs_diff": 0.01}],
    }
    _with_int4(run, _gptq_answer(held))
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert checks(result)[name] == "failed"
    assert "embed.tflite, vision.tflite" in detail(result, name)
    assert not (tmp_path / "out" / "int4").exists()


def test_int4_pi05s_script_rounded_to_nearest_is_gptq_unfinished_and_not_published(tmp_path, run):
    _with_int4(run, {"method": int4_gptq.ROUND_TO_NEAREST, "reason": "no frame fits"})
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert result.outcome is Outcome.UNCHECKED and checks(result)[name] == "could_not_check"
    assert detail(result, name).startswith("GPTQ did not finish: no frame fits")
    assert not (tmp_path / "out" / "int4").exists()


def test_the_split_is_left_out_of_pi05s_report(tmp_path, run):
    split = _split_file(tmp_path, "my-secret-split.json")
    # A reason that names the split: the report keeps the reason, not the path.
    reason = f"{split} could not be read"
    _with_int4(run, {**_gptq_answer(), "reason": reason})
    result = _pi05(tmp_path, run, calibration_data=split)
    assert result.outcome is Outcome.PASSED
    text = (tmp_path / "out" / "int4" / "convert.json").read_text("utf-8")
    assert str(split) not in text and "could not be read" in text


def test_pi05s_script_gets_the_gptq_arithmetic_beside_it(tmp_path, run, monkeypatch):
    seen: list[bool] = []
    original = run.__class__.__call__

    def call(self, args, timeout=3600, env=None, **kwargs):
        seen.append((Path(args[1]).parent / int4_gptq.CORE_FILE.name).is_file())
        return original(self, args, timeout, env, **kwargs)

    monkeypatch.setattr(run.__class__, "__call__", call)
    _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    assert seen == [True]


def test_an_untuned_pi05_with_a_training_dataset_calibrates_on_prepares_split(
    tmp_path, run, monkeypatch
):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "HuggingFaceVLA/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path)
    req = VlaLitertExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=("int4",))
    result = vla_pi05.run_pi05_litert_export(req)
    assert [c.data for c in calls] == ["HuggingFaceVLA/libero"]
    assert result.calibration is not None and result.calibration.origin == vla_litert.FROM_TRAINING
    assert run.calls[-1]["spec"]["calibration"]["episodes"] == SPLIT["train_episodes"]
    assert run.calls[-1]["spec"]["recipes"][0]["gptq"] is not None


@pytest.mark.parametrize(("made", "outcome"), [("none", "could_not_check"), ("failed", "failed")])
def test_an_untuned_pi05_whose_training_dataset_prepare_cannot_split_converts_nothing(
    tmp_path, run, monkeypatch, made, outcome
):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "HuggingFaceVLA/libero"})
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    _prepare(monkeypatch, tmp_path, made)
    req = VlaLitertExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=("int4",))
    result = vla_pi05.run_pi05_litert_export(req)
    assert result.outcome.value == outcome
    assert checks(result)[vla_litert.CALIBRATION_CHECK] == outcome
    assert "prepare could not split HuggingFaceVLA/libero" in detail(
        result, vla_litert.CALIBRATION_CHECK
    )
    assert run.calls == [] and result.not_attempted == ("int4",)
    assert not (tmp_path / "out" / "int4").exists()


def test_a_gptq_step_that_did_not_finish_in_pi05s_script_publishes_nothing(tmp_path, run):
    _with_int4(run, {"method": int4_gptq.GPTQ_UNFINISHED, "reason": "the GPTQ step failed: boom"})
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    name = vla_litert.INT4_CHECK.format(recipe="int4")
    assert result.outcome is Outcome.UNCHECKED
    assert checks(result)[name] == "could_not_check"
    assert "GPTQ did not finish: the GPTQ step failed: boom" in detail(result, name)
    assert not (tmp_path / "out" / "int4").exists()


def test_a_gptq_step_that_raises_in_the_graphs_script_is_gptq_unfinished(tmp_path):
    ns = _ns()

    def broken() -> Any:
        raise ImportError("no datasets")

    ns["gptq_core"] = broken
    spec = {"calibration": {}, "gptq_float_dir": str(tmp_path / "g"), "gptq_threads": 12}
    torch = _Threads(1)
    got = ns["graphs_int4_by_gptq"](spec, torch, None, None, None, {}, {}, None, None, None, ())
    assert got == {
        "method": int4_gptq.GPTQ_UNFINISHED,
        "reason": "the GPTQ step failed: ImportError: no datasets",
    }
    assert torch.calls == [12, 1]


class _Threads:
    """torch's thread count as GPTQ sets it: each set, in order."""

    def __init__(self, now: int) -> None:
        self.now = now
        self.calls: list[int] = []

    def get_num_threads(self) -> int:
        return self.now

    def set_num_threads(self, n: int) -> None:
        self.calls.append(n)
        self.now = n


def test_gptq_and_its_calibration_run_on_every_core_not_the_parity_runs_one(tmp_path):
    """On an SME2 host the LiteRT parity runs keep one thread (`spec["threads"]`); GPTQ and the
    frames it calibrates on run on `spec["gptq_threads"]`, and the count is put back after."""
    ns = _ns()
    torch = _Threads(1)
    seen: list[int] = []

    def frames(*args: Any) -> Any:
        seen.append(torch.now)
        return [], {"episodes": 0, "tasks": 0, "frames": 0, "drawn": 0, "left_out": 0}

    ns["calibration_frames"] = frames
    ns["gptq_core"] = lambda: None
    spec = {
        "calibration": {"min_frames": 1},
        "gptq_float_dir": str(tmp_path / "g"),
        "gptq_threads": 12,
        "threads": 1,
    }
    got = ns["graphs_int4_by_gptq"](spec, torch, None, None, None, {}, {}, None, None, None, ())
    assert got["method"] == int4_gptq.ROUND_TO_NEAREST and seen == [12] and torch.now == 1
    recorded = ns["frames_now"](torch, spec, None, None, None)
    assert seen == [12, 12] and torch.now == 1
    assert recorded()[1]["frames"] == 0


def test_recipes_other_than_int4_never_make_a_split(tmp_path, run, monkeypatch):
    model = policy_dir(tmp_path / "policy")
    _train_config(model, {"repo_id": "HuggingFaceVLA/libero"})
    calls = _prepare(monkeypatch, tmp_path)
    req = VlaLitertExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=("fp16",))
    result = vla_pi05.run_pi05_litert_export(req)
    assert calls == [] and result.calibration is None
    assert run.calls[-1]["spec"]["calibration"] is None


# ---------------------------------------------------------------------------
# The script's stage-by-stage GPTQ, on small torch stand-ins
# ---------------------------------------------------------------------------


def _ns() -> dict[str, Any]:
    """π0.5's export script as a namespace: `GRAPHS_GPTQ_SOURCE` with what it reads."""
    ns: dict[str, Any] = {"__name__": "pi05_script"}
    exec(compile(vla_pi05.PI05_EXPORT_SCRIPT, "pi05_export", "exec"), ns)  # noqa: S102
    return ns


def _core():
    pytest.importorskip("numpy")
    from litetune import gptq_core

    return gptq_core


def _on_block_grid(np, core, values) -> bool:
    q, s = core.readback(values)
    return bool(np.array_equal(core.dequantize(q, s), values))


def _on_row_grid(np, core, values) -> bool:
    q, s = core.minmax_rows(values)
    return bool(np.array_equal(core.dequantize_rows(q, s), values))


def _two_stages(torch):
    """A tower of per-layer blocks (a ModuleList, as `prefix_graph` holds them) and a head fed by
    the tower's output: the head's stage lists its items from the tower once the tower's layers
    are quantized, as π0.5's head reads the prefix graph's keys and values."""

    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(64, 64, bias=False)
            self.b = torch.nn.Linear(64, 64, bias=False)

        def forward(self, h):
            return h + self.b(torch.relu(self.a(h)))

    class Tower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    class Head(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # `out` reads 48 inputs: no block of 32 divides them, so it is int4 a row.
            self.cut = torch.nn.Linear(64, 48, bias=False)
            self.out = torch.nn.Linear(48, 8, bias=False)

        def forward(self, h):
            return self.out(torch.tanh(self.cut(h)))

    torch.manual_seed(0)
    return Tower().eval(), Head().eval()


def test_each_stage_is_quantized_on_the_outputs_of_the_quantized_stages_before_it():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    tower, head = _two_stages(torch)
    xs = [torch.randn(6, 64) for _ in range(5)]
    seen: dict[str, Any] = {}
    linears = {
        **{f"tower.{n}": m for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)},
        **{f"head.{n}": m for n, m in head.named_modules() if isinstance(m, torch.nn.Linear)},
    }

    def head_items():
        # Called once the tower's stage is done: its weights are on the grid by now.
        seen["tower_at_head"] = {
            n: m.weight.detach().clone()
            for n, m in tower.named_modules()
            if isinstance(m, torch.nn.Linear)
        }
        with torch.no_grad():
            seen["fed"] = [tower(x) for x in xs]
        return list(range(len(xs)))

    stages = [
        {
            "name": "tower",
            "modules": [tower],
            "items": lambda: list(range(len(xs))),
            "run": lambda i: tower(xs[i]),
        },
        {
            "name": "head",
            "modules": [head],
            "items": head_items,
            "run": lambda i: head(seen["fed"][i]),
        },
    ]
    grid: dict[str, Any] = {}
    report = ns["fresh_report"]()
    account = ns["graphs_gptq"](torch, np, core, stages, linears, 0, 32, report, grid)
    assert sorted(grid) == sorted(linears)
    assert report["layers_gptq"] == 6 and report["layers_rounded"] == []
    for name, module in linears.items():
        values = module.weight.detach().numpy()
        assert np.array_equal(grid[name], values)
        on_grid = _on_row_grid if name == "head.out" else _on_block_grid
        assert on_grid(np, core, values), name
    for name, w in seen["tower_at_head"].items():
        assert np.array_equal(w.numpy(), grid[f"tower.{name}"])
    assert account["tower"]["layers"] == 4 and account["head"]["layers"] == 2
    assert account["tower"]["items"] == account["head"]["items"] == 5
    # The tower's blocks replayed one by one, as `sequential_gptq` replays a ModuleList.
    assert "replayed ModuleList" in account["tower"]["hessians"]
    # 6 rows a frame, 5 frames.
    assert account["head"]["rows"] == {"min": 30, "max": 30}


def test_a_layer_an_earlier_stage_took_is_not_taken_again():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    tower, _ = _two_stages(torch)
    xs = [torch.randn(4, 64) for _ in range(3)]
    linears = {n: m for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)}
    stage = {"modules": [tower], "items": lambda: list(range(3)), "run": lambda i: tower(xs[i])}
    grid: dict[str, Any] = {}
    report = ns["fresh_report"]()
    account = ns["graphs_gptq"](
        torch,
        np,
        core,
        [{**stage, "name": "one"}, {**stage, "name": "two"}],
        linears,
        0,
        32,
        report,
        grid,
    )
    assert account["one"]["layers"] == 4 and account["two"] == {"items": 3, "layers": 0}
    assert report["layers_gptq"] == 4


def test_a_stage_with_no_items_takes_no_layer():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _ns()
    tower, _ = _two_stages(torch)
    linears = {n: m for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)}
    report = ns["fresh_report"]()
    account = ns["graphs_gptq"](
        torch,
        np,
        _core(),
        [{"name": "none", "modules": [tower], "items": list, "run": tower}],
        linears,
        0,
        32,
        report,
        {},
    )
    assert account == {"none": {"items": 0, "layers": 0}} and report["layers_gptq"] == 0


def test_a_weight_whose_block_would_vanish_is_put_on_one_scale_a_row():
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, 64)).astype(np.float32)
    # Inputs with no correlation: GPTQ moves no error into the next block.
    h = np.diag(rng.uniform(0.5, 2.0, 64)).astype(np.float32)
    report = ns["fresh_report"]()
    values, rounded = ns["vanishing_grid"](np, core, "plain", w, h, 32, report)
    assert not rounded and report["rows_for_vanishing"] == []
    assert _on_block_grid(np, core, values)
    # One block of 32 so small that its float16 scale is 0: the generated rule writes this
    # weight int4 a row, so GPTQ computes it on that grid.
    w[1, 32:] *= np.float32(1e-9)
    values, rounded = ns["vanishing_grid"](np, core, "tiny", w, h, 32, report)
    assert not rounded and report["rows_for_vanishing"] == ["tiny"]
    assert _on_row_grid(np, core, values)
    q, s, _ = core.make_recoverable_rows(*core.gptq_rows(w, h), w)
    assert np.array_equal(values, core.dequantize_rows(q, s))
    assert report["layers_gptq"] == 2


def test_vanishing_blocks_reads_the_float16_scale_of_each_block():
    np = pytest.importorskip("numpy")
    ns = _ns()
    w = np.ones((2, 64), dtype=np.float32)
    assert not ns["vanishing_blocks"](np, w, 32)
    w[0, :32] = 1e-9
    assert ns["vanishing_blocks"](np, w, 32)
    # A width 32 does not divide has no blocks.
    assert not ns["vanishing_blocks"](np, np.full((2, 48), 1e-9, np.float32), 32)


def test_a_linear_layer_tied_to_an_embedding_table_is_not_a_target():
    torch = pytest.importorskip("torch")
    ns = _ns()

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = torch.nn.Embedding(10, 4)
            self.head = torch.nn.Linear(4, 10, bias=False)
            self.head.weight = self.table.weight
            self.proj = torch.nn.Linear(4, 4)

    assert list(ns["policy_linears"](torch, Tied())) == ["proj"]


def test_the_layers_a_run_reaches_are_listed_in_the_order_first_called():
    torch = pytest.importorskip("torch")
    ns = _ns()
    tower, head = _two_stages(torch)
    linears = {"h.out": head.out, "h.cut": head.cut, "t.a": tower.blocks[0].a}
    got = ns["reached_linears"](torch, lambda: head(torch.randn(2, 64)), linears)
    assert list(got) == ["h.cut", "h.out"]
    assert all(not m._forward_pre_hooks for m in linears.values())


def test_the_store_gives_back_what_it_was_given_and_clears(tmp_path):
    np = pytest.importorskip("numpy")
    ns = _ns()
    store = ns["ArrayStore"](tmp_path / "items")
    a, b = np.arange(6.0).reshape(2, 3), np.ones(4, np.float32)
    store.put(3, a, b)
    got = store.get(3, 2)
    assert np.array_equal(got[0], a) and np.array_equal(got[1], b) and got[1].dtype == b.dtype
    store.clear()
    assert not (tmp_path / "items").exists()


def test_the_frames_left_out_are_the_ones_the_graphs_were_not_cut_for(monkeypatch):
    torch = pytest.importorskip("torch")
    ns = _ns()
    batches = [{"n": i} for i in range(5)]
    ns["calibration_batches"] = lambda torch, policy, cal, guard: (
        [1, 2],
        1,
        list(range(5)),
        batches,
    )
    policy = types.SimpleNamespace(config=types.SimpleNamespace(chunk_size=3, max_action_dim=2))
    noises = []

    def record_one(batch, noise):
        noises.append(noise)
        return batch["n"]

    records, frames = ns["calibration_frames"](
        torch, policy, {"seed": 7}, record_one, lambda r: r % 2 == 0
    )
    assert records == [0, 2, 4]
    assert frames == {
        "episodes": 2,
        "tasks": 1,
        "frames": 3,
        "drawn": 5,
        "left_out": 2,
        "too_long": 0,
    }
    # Each frame its own seeded noise of the policy's shape.
    assert [tuple(n.shape) for n in noises] == [(1, 3, 2)] * 5
    again = torch.randn((1, 3, 2), generator=torch.Generator().manual_seed(7 + 1))
    assert torch.equal(noises[1], again)


def test_the_record_gives_the_frames_and_each_stages_account():
    ns = _ns()
    account = {
        "vision": {"items": 3, "layers": 2, "rows": {"min": 5, "max": 9}, "hessians": "a"},
        "empty": {"items": 0, "layers": 0},
        "head": {"items": 3, "layers": 1, "rows": {"min": 2, "max": 12}, "hessians": "b"},
    }
    report = ns["fresh_report"]()
    got = ns["graphs_gptq_record"](
        0.0,
        {"episodes": 2, "tasks": 1, "frames": 3, "left_out": 1},
        account,
        report,
        {"w": 1},
        {"graphs": ["vision"]},
    )
    assert got["method"] == "gptq" and got["grid"] == {"w": 1}
    assert (got["episodes"], got["tasks"], got["frames"], got["frames_left_out"]) == (2, 1, 3, 1)
    assert got["rows"] == {"min": 2, "max": 12}
    assert got["hessians"] == "vision: a; head: b"
    assert "hessians" not in got["stages"]["vision"] and got["graphs"] == ["vision"]


@pytest.mark.parametrize("policy", ["pi05", "groot"])
def test_the_audit_reads_its_marks_off_the_file_each_graph_was_quantized_from(tmp_path, policy):
    """A graph GPTQ wrote is quantized from its GPTQ file, and its vanishing marks are read off
    that file; the embed graph, which GPTQ does not write, off its float one."""
    from litetune import vla_groot

    script = vla_pi05.PI05_EXPORT_SCRIPT if policy == "pi05" else vla_groot.GROOT_EXPORT_SCRIPT
    ns: dict[str, Any] = {"__name__": "script"}
    exec(compile(script, policy, "exec"), ns)  # noqa: S102
    read: list[str] = []
    ns["vanishing_weights"] = lambda path, block: read.append(path) or ([], [])
    ns["int4_from_gptq"] = lambda *a: {"method": "gptq"}
    ns["rank2_fully_connected"] = lambda dst: 0
    ns["audit"] = lambda path: {}
    ns["weight_audit"] = lambda path, block, marked: {}

    class Graph:
        def signature(self):
            return [], []

    ns["open_graph"] = lambda *a: Graph()
    ns["graph_parity"] = lambda *a: {}
    ns["e2e"] = lambda *a: {}
    graphs = ns["GRAPHS"]
    spec = {
        "float_dir": str(tmp_path / "float"),
        "gptq_float_dir": str(tmp_path / "gptq"),
        "threads": 1,
        "width": 8,
    }
    entry = {
        "out_dir": str(tmp_path / "out"),
        "gptq": {"readback": "r"},
        "quantizer": "q",
        "weight_block": 32,
    }
    gptq = {"method": "gptq", "grid": {}, "graphs": [g for g in graphs if g != "embed"]}
    got = ns["recipe_answer"](
        spec, entry, None, None, {g: [] for g in graphs}, [], {"pad_token_id": 0}, None, {}, gptq
    )
    assert got["int4_weights"] == {"method": "gptq"}
    assert read == [
        str(tmp_path / ("float" if g == "embed" else "gptq") / f"{g}.tflite") for g in graphs
    ]


def test_stage_gptq_keeps_no_copy_of_the_weights_to_restore():
    """The float graphs are written before GPTQ runs: a failure rounds from them, so no copy of
    the policy's weights is held (π0.5's prefix alone is 8 GB in float32)."""
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _ns()
    tower, _ = _two_stages(torch)
    xs = [torch.randn(4, 64) for _ in range(2)]
    seen: dict[str, Any] = {}
    original = ns["sequential_gptq"]

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    ns["sequential_gptq"] = spy
    linears = {n: m for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)}
    ns["graphs_gptq"](
        torch,
        np,
        _core(),
        [{"name": "t", "modules": [tower], "items": lambda: [0, 1], "run": lambda i: tower(xs[i])}],
        linears,
        0,
        32,
        ns["fresh_report"](),
        {},
    )
    assert seen.get("restore") is False


def test_without_restore_a_failed_gptq_leaves_the_weights_it_wrote():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ns = _ns()
    tower, _ = _two_stages(torch)
    linears = {n: m for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear)}
    first = next(iter(linears))
    stage = ns["GraphStage"](torch, [tower], lambda i: tower(torch.randn(4, 64)))

    def quantise(names, h):
        for n in names:
            linears[n].weight.data.fill_(1.0)
        raise RuntimeError("stop")

    for restore, kept in ((True, False), (False, True)):
        with pytest.raises(RuntimeError):
            ns["sequential_gptq"](
                torch, np, _core(), stage, linears, [{"item": 0}], 0, quantise, restore=restore
            )
        assert bool((linears[first].weight == 1.0).all()) is kept


def test_a_split_prepare_wrote_but_did_not_pass_is_no_calibration(tmp_path, monkeypatch):
    from litetune import vla_prepare

    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})

    def failed(request, events=None):
        request.output_dir.mkdir(parents=True, exist_ok=True)
        path = request.output_dir / "split.json"
        path.write_text(json.dumps(SPLIT), encoding="utf-8")
        return _Prepared(path, Outcome.FAILED)

    monkeypatch.setattr(vla_prepare, "run_vla_prepare", failed)
    got = vla_litert.with_training_split(UNTUNED, policy, tmp_path / "w", EventStream(False))
    assert got.split is None and "prepare could not split" in got.detail
    # A split path that is not a file is none either.
    monkeypatch.setattr(
        vla_prepare, "run_vla_prepare", lambda request, events=None: _Prepared(tmp_path / "no")
    )
    got = vla_litert.with_training_split(UNTUNED, policy, tmp_path / "w", EventStream(False))
    assert got.split is None and "it wrote no split" in got.detail


def test_the_local_copy_prepare_was_given_is_left_out_of_the_report(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    policy.mkdir()
    home = tmp_path / "lerobot"
    copy = _lerobot_dataset(home / "org" / "set")
    monkeypatch.setenv("HF_LEROBOT_HOME", str(home))
    _train_config(policy, {"repo_id": "org/set"})
    _prepare(monkeypatch, tmp_path, "none")
    got = vla_litert.with_training_split(UNTUNED, policy, tmp_path / "w", EventStream(False))
    assert got.split is None and str(copy.resolve()) in [str(p) for p in got.local()]
    # A Hub id is no local path.
    _train_config(policy, {"repo_id": "org/other"})
    got = vla_litert.with_training_split(UNTUNED, policy, tmp_path / "w", EventStream(False))
    assert "org/other" not in got.local()


def test_a_hub_id_that_is_also_a_folder_under_the_working_directory_is_refused(
    tmp_path, monkeypatch
):
    policy = tmp_path / "policy"
    policy.mkdir()
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "lerobot"))
    _train_config(policy, {"repo_id": "org/set"})
    work = tmp_path / "cwd"
    _lerobot_dataset(work / "org" / "set")
    monkeypatch.chdir(work)
    calls = _prepare(monkeypatch, tmp_path)
    data, about = vla_litert.training_dataset(policy)
    assert data is None and "working directory" in about
    # The diagnosis names no flag: `int4_refusal` gives the action per format.
    assert "--calibration-data" not in about
    got = vla_litert.with_training_split(UNTUNED, policy, tmp_path / "w", EventStream(False))
    assert got.split is None and calls == [] and got.refused is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The calibration work folder, the stage, the drop of int4 alone
# ---------------------------------------------------------------------------


def test_a_folder_named_like_the_work_folder_is_never_removed(tmp_path, monkeypatch):
    """The work folder is made fresh (`tempfile.mkdtemp`), so a folder already named
    `.vla-calibration.partial-<pid>` (another run's, a pid reused) keeps what it holds."""
    import os

    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    calls = _prepare(monkeypatch, tmp_path)
    foreign = tmp_path / "out" / f".vla-calibration.partial-{os.getpid()}"
    foreign.mkdir(parents=True)
    (foreign / "keep.txt").write_text("theirs", encoding="utf-8")
    got = vla_litert.training_calibration(
        UNTUNED, policy, tmp_path / "out", EventStream(echo_json=False)
    )
    assert got.split is not None
    (request,) = calls
    assert request.output_dir != foreign and not request.output_dir.exists()
    assert (foreign / "keep.txt").read_text(encoding="utf-8") == "theirs"


def test_the_converts_stage_is_back_once_prepare_has_made_the_split(tmp_path, monkeypatch):
    """prepare starts and finishes its own stage; the convert's events after it carry the
    convert's stage again, not none."""
    from litetune import vla_prepare

    policy = tmp_path / "policy"
    policy.mkdir()
    _train_config(policy, {"repo_id": "lerobot/libero"})
    _prepare(monkeypatch, tmp_path)
    fake = vla_prepare.run_vla_prepare

    def staged(request, events=None):
        events.stage_started("prepare:vla")
        made = fake(request, events)
        events.stage_finished("passed")
        return made

    monkeypatch.setattr(vla_prepare, "run_vla_prepare", staged)
    events = EventStream(echo_json=False)
    seen: list[Any] = []
    events.subscribe(seen.append)
    events.stage_started("convert:litertlm:vla")
    vla_litert.training_calibration(UNTUNED, policy, tmp_path / "out", events)
    assert events.stage == "convert:litertlm:vla"
    events.note("after")
    assert seen[-1].stage == "convert:litertlm:vla"


@pytest.mark.parametrize(
    ("config", "made", "outcome"),
    [
        (None, None, "could_not_check"),
        ({"repo_id": "HuggingFaceVLA/libero"}, "none", "could_not_check"),
        ({"repo_id": "HuggingFaceVLA/libero"}, "failed", "failed"),
    ],
)
def test_without_calibration_pi05_drops_int4_alone_and_writes_the_other_recipes(
    tmp_path, run, monkeypatch, config, made, outcome
):
    model = policy_dir(tmp_path / "policy")
    if config is not None:
        _train_config(model, config)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "nowhere"))
    calls = _prepare(monkeypatch, tmp_path, made or "split")
    req = VlaLitertExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("fp16", "int4")
    )
    result = vla_pi05.run_pi05_litert_export(req)
    assert len(calls) == (0 if config is None else 1)
    assert [e["name"] for e in run.calls[-1]["spec"]["recipes"]] == ["fp16"]
    assert (tmp_path / "out" / "fp16").is_dir() and not (tmp_path / "out" / "int4").exists()
    assert [e.recipe for e in result.exports] == ["fp16", "int4"]
    assert checks(result)[vla_litert.CALIBRATION_CHECK] == outcome
    said = detail(result, vla_litert.CALIBRATION_CHECK)
    assert "int4 was not written" in said and "run litetune prepare" in said
    assert "--calibration-data" in said and "other recipes are written as usual" in said
    assert result.outcome.value == outcome


def test_pi05s_litert_int4_reads_its_frames_through_the_truncation_guard(tmp_path):
    ns = _ns()
    seen: dict[str, Any] = {}

    def by_gptq(*args: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"method": int4_gptq.GPTQ}

    ns["graphs_int4_by_gptq"] = by_gptq
    ns["calibration_record"] = lambda torch, policy: "record"
    ns["fits_layout"] = lambda lay: "fits"
    ns["int4_by_gptq"]({}, None, None, None, None, {}, {}, {})
    assert seen["guard"] is ns["pi05_calibration_guard"]


def test_a_frame_the_guard_refuses_is_left_out_and_counted_as_too_long():
    torch = pytest.importorskip("torch")
    ns = _ns()

    class Cut(Exception):
        pass

    def pre(batch):
        if int(batch["n"][0]) % 2:
            raise Cut("the tokenizer would cut it")
        return batch

    class Dataset:
        hf_dataset = {"episode_index": [0] * 6}

        def __getitem__(self, r):
            return {"n": r}

    installed: list[Any] = []

    def guard(p):
        installed.append(p)
        return Cut

    ns["calibration_dataset"] = lambda torch, policy, cal: (
        lambda episodes: Dataset(),
        pre,
        {0: "t"},
        [0],
    )
    ns["episodes_by_task"] = lambda rng, pool, task_of, n, frames: [0]
    ns["frames_by_task"] = lambda rng, row_tasks, frames: [0, 1, 2, 3]
    policy = types.SimpleNamespace(config=types.SimpleNamespace(chunk_size=1, max_action_dim=1))
    cal = {"seed": 0, "min_episodes": 1, "frames": 4}
    records, frames = ns["calibration_frames"](
        torch, policy, cal, lambda batch, noise: int(batch["n"][0]), lambda r: True, guard
    )
    assert installed == [pre]
    assert records == [0, 2]
    assert frames["left_out"] == 2 and frames["too_long"] == 2 and frames["drawn"] == 4


def _repeating_stage(torch, calls_of, trailing):
    """One graph whose layer `a` is called `calls_of(item)` times a frame (as the unrolled Euler
    steps call the head's), and work after its last call counted in `trailing`."""
    torch.manual_seed(0)
    a = torch.nn.Linear(64, 64, bias=False)

    def run(item):
        h = item
        for _ in range(calls_of(item)):
            h = torch.tanh(a(h))
        trailing.append(1)
        return h

    xs = [torch.randn(4, 64) for _ in range(3)]
    stage = {"name": "head", "modules": [a], "items": lambda: xs, "run": run}
    return a, stage


def test_a_layer_called_several_times_a_frame_stops_after_its_last_call_with_the_same_hessian():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    got: dict[str, Any] = {}
    for after in (True, False):
        trailing: list[int] = []
        a, stage = _repeating_stage(torch, lambda item: 3, trailing)
        seq = ns["sequential_gptq"]
        hs: list[Any] = []

        def capture(
            torch_,
            np_,
            core_,
            policy,
            targets,
            batches,
            seed,
            quantise_group,
            after=after,
            seq=seq,
            hs=hs,
            **kw,
        ):
            def keep(names, h):
                hs.append(h)
                return quantise_group(names, h)

            kw["after_last_call"] = after
            return seq(torch_, np_, core_, policy, targets, batches, seed, keep, **kw)

        ns["sequential_gptq"] = capture
        try:
            ns["graphs_gptq"](torch, np, core, [stage], {"a": a}, 0, 32, ns["fresh_report"](), {})
        finally:
            ns["sequential_gptq"] = seq
        got[after] = (hs[0], len(trailing))
    assert np.array_equal(got[True][0], got[False][0])
    # Measuring: 3 frames through the work after the last call, or none of them (frames 1 and 2
    # also run once whole to count their own calls, either way).
    assert got[False][1] - got[True][1] == 3


def test_a_frame_that_calls_the_layer_fewer_times_than_frame_0_stops_gptq():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    a, stage = _repeating_stage(torch, lambda item: 3, [])
    # Frame 0 calls `a` three times, frame 1 twice.
    stage["items"] = lambda: [torch.ones(4, 64), -torch.ones(4, 64)]
    stage["run"] = lambda item: [
        torch.tanh(a(item)) for _ in range(3 if float(item.sum()) > 0 else 2)
    ][-1]
    with pytest.raises(ValueError, match="read 2 inputs on frame 1, not the 3 of frame 0"):
        ns["graphs_gptq"](torch, np, core, [stage], {"a": a}, 0, 32, ns["fresh_report"](), {})


def test_a_frame_that_calls_the_layer_more_times_than_frame_0_stops_gptq():
    # Stopped at frame 0's count, frame 1's third input would be lost without a word.
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    core = _core()
    ns = _ns()
    a, stage = _repeating_stage(torch, lambda item: 3, [])
    # Frame 0 calls `a` twice, frame 1 three times.
    stage["items"] = lambda: [-torch.ones(4, 64), torch.ones(4, 64)]
    stage["run"] = lambda item: [
        torch.tanh(a(item)) for _ in range(3 if float(item.sum()) > 0 else 2)
    ][-1]
    with pytest.raises(ValueError, match="read 3 inputs on frame 1, not the 2 of frame 0"):
        ns["graphs_gptq"](torch, np, core, [stage], {"a": a}, 0, 32, ns["fresh_report"](), {})


def test_a_weight_that_is_a_constant_times_a_gptq_weight_gives_that_constant():
    np = pytest.importorskip("numpy")
    ns = _ns()
    v = np.arange(1.0, 13.0, dtype=np.float32).reshape(3, 4)
    grid = {
        "x": v,
        "same": v.copy() * 1.0,
        "other_shape": v.reshape(4, 3),
        "neg": -v,
        "zero": np.zeros_like(v),
    }
    found = ns["constant_multiples"](np, 0.125 * v, grid)
    # A negative constant too (SmolVLA's Euler step folded into its action projection).
    assert found == [
        {"weight": "neg", "factor": -0.125},
        {"weight": "same", "factor": 0.125},
        {"weight": "x", "factor": 0.125},
    ]
    # Not a multiple; equal values; nothing at all.
    bent = 0.125 * v
    bent[0, 0] += 1.0
    assert ns["constant_multiples"](np, bent, grid) == []
    assert ns["constant_multiples"](np, v, {"x": v}) == []
    assert ns["constant_multiples"](np, np.zeros_like(v), grid) == []
    # Each constant bound to the graph and tensor it was folded into.
    assert ns["multiples_of"](
        {
            "multiples": [
                {"weight": "x", "factor": 0.5, "subgraph": 0, "tensor": "t1"},
                {"weight": "x", "factor": 2, "subgraph": 1, "tensor": "t1"},
                {"weight": "y", "factor": 3.0, "subgraph": 0, "tensor": "t1"},
            ]
        }
    ) == {(0, "t1"): {"x": [0.5], "y": [3.0]}, (1, "t1"): {"x": [2.0]}}
    assert ns["multiples_of"](None) == {}


def test_a_block_32_int4_pi05_is_asked_for_by_name_passes_saying_it_is_rounded(
    tmp_path, run, monkeypatch
):
    from test_vla_groot_gptq import audited_as_int4

    name = vla_litert.LLM_INT4
    audited_as_int4(monkeypatch, name)
    result = _pi05(tmp_path, run, recipes=(name,))
    (export,) = result.exports
    check = next(
        c for c in export.checks.checks if c.name == vla_pi05.BUILD_CHECK.format(recipe=name)
    )
    assert check.outcome is Outcome.PASSED
    assert check.caveat == vla_litert.named_int4_caveat(name)


# ---------------------------------------------------------------------------
# The other recipes before GPTQ
# ---------------------------------------------------------------------------


def _recipes_spec(tmp_path: Path, calibration: bool = True) -> dict[str, Any]:
    return {
        "answer": str(tmp_path / "answer.json"),
        "calibration": {"episodes": [0]} if calibration else None,
        "recipes": [
            {"name": "int4", "gptq": {"readback": "int4.json"}},
            {"name": "fp16", "gptq": None},
            {"name": "int8"},
        ],
    }


def test_the_other_recipes_are_built_and_written_before_gptq_starts(tmp_path):
    ns = _ns()
    spec = _recipes_spec(tmp_path)
    seen: list[Any] = []

    def one(entry, gptq):
        seen.append((entry["name"], gptq))
        return {"ok": True}

    def make_gptq():
        written = json.loads(Path(spec["answer"]).read_text(encoding="utf-8"))
        seen.append(("gptq", sorted(written["recipes"]), written[vla_litert.PENDING_INT4]))
        return {"method": "gptq", "grid": {}}

    got = ns["recipes_then_int4"](spec, {"ok": True, "recipes": {}}, one, make_gptq)
    assert seen == [
        ("fp16", None),
        ("int8", None),
        ("gptq", ["fp16", "int8"], ["int4"]),
        ("int4", {"method": "gptq", "grid": {}}),
    ]
    assert vla_litert.PENDING_INT4 not in got and sorted(got["recipes"]) == ["fp16", "int4", "int8"]
    assert ns["PENDING_INT4"] == vla_litert.PENDING_INT4
    assert not Path(spec["answer"] + ".part").exists()


@pytest.mark.parametrize("fails", ["unfinished", "stopped"])
def test_an_int4_gptq_did_not_finish_gets_no_file_and_the_others_stand(tmp_path, fails):
    ns = _ns()
    spec = _recipes_spec(tmp_path)
    built: list[str] = []

    def one(entry, gptq):
        built.append(entry["name"])
        return {"ok": True}

    def make_gptq():
        if fails == "stopped":
            raise ns["Stopped"]("gptq", "too few frames")
        return {"method": "gptq_unfinished", "reason": "too few frames", "grid": {}}

    got = ns["recipes_then_int4"](spec, {"ok": True, "recipes": {}}, one, make_gptq)
    assert built == ["fp16", "int8"]
    assert got["recipes"]["fp16"] == got["recipes"]["int8"] == {"ok": True}
    int4 = got["recipes"]["int4"]
    assert int4["ok"] is False and int4["phase"] == "gptq" and "too few frames" in int4["reason"]
    assert (
        int4["int4_weights"]["method"] == "gptq_unfinished" and "grid" not in int4["int4_weights"]
    )


def test_without_int4_gptq_is_not_run_and_the_answer_is_written_after_each_recipe(tmp_path):
    ns = _ns()
    spec = _recipes_spec(tmp_path, calibration=False)
    spec["recipes"] = [r for r in spec["recipes"] if not r.get("gptq")]
    seen: list[Any] = []

    def one(entry, gptq):
        if Path(spec["answer"]).exists():
            seen.append(json.loads(Path(spec["answer"]).read_text(encoding="utf-8")))
        return {"ok": True}

    def make_gptq():
        raise AssertionError("GPTQ without int4")

    got = ns["recipes_then_int4"](spec, {"ok": True, "recipes": {}}, one, make_gptq)
    assert sorted(got["recipes"]) == ["fp16", "int8"]
    assert seen == [{"ok": True, "recipes": {"fp16": {"ok": True}}, "pending_recipes": ["int8"]}]
    assert json.loads(Path(spec["answer"]).read_text(encoding="utf-8")) == got
    assert ns["PENDING_RECIPES"] == vla_litert.PENDING_RECIPES


@pytest.mark.parametrize("script", ["pi05", "groot"])
def test_both_multi_graph_scripts_build_int4_last_and_write_their_answer_whole(script):
    from litetune import vla_groot

    source = vla_pi05.PI05_EXPORT_SCRIPT if script == "pi05" else vla_groot.GROOT_EXPORT_SCRIPT
    main = source[source.index("\ndef main(spec, answer):") :]
    assert "return recipes_then_int4(spec, answer, one, make_gptq)" in main
    assert main.count("int4_by_gptq(") == 1
    tail = source[source.index('if __name__ == "__main__":') :]
    assert "write_answer(spec, answer)" in tail and "json.dump(" not in tail


@pytest.mark.parametrize("script", ["pi05", "groot"])
def test_both_onnx_scripts_answer_their_recipes_in_turn_and_write_their_answer_whole(script):
    from litetune import vla_groot_onnx, vla_pi05_onnx

    source = (
        vla_pi05_onnx.PI05_ONNX_EXPORT_SCRIPT
        if script == "pi05"
        else vla_groot_onnx.GROOT_ONNX_EXPORT_SCRIPT
    )
    main = source[source.index("\ndef main(spec, answer):") :]
    assert main.count("return recipes_in_turn(spec, answer, lambda entry: onnx_recipe(") == 1
    tail = source[source.index('if __name__ == "__main__":') :]
    assert "write_answer(spec, answer)" in tail and "json.dump(" not in tail


def test_recipes_in_turn_writes_the_answer_after_each_recipe_and_answers_a_stop(tmp_path):
    ns = _ns()
    spec = _four_recipes_spec(tmp_path)
    seen: list[Any] = []

    def one(entry):
        if Path(spec["answer"]).exists():
            seen.append(json.loads(Path(spec["answer"]).read_text(encoding="utf-8")))
        if entry["name"] == "fp32":
            raise ns["Stopped"]("export", "no room")
        return {"ok": True}

    got = ns["recipes_in_turn"](spec, {"ok": True, "recipes": {}}, one)
    stopped = {"ok": False, "phase": "export", "reason": str(ns["Stopped"]("export", "no room"))}
    assert [sorted(s["recipes"]) for s in seen] == [
        ["int4"],
        ["fp32", "int4"],
        ["fp16", "fp32", "int4"],
    ]
    assert [s[vla_litert.PENDING_RECIPES] for s in seen] == [
        ["fp32", "fp16", "int8"],
        ["fp16", "int8"],
        ["int8"],
    ]
    assert seen[1]["recipes"]["fp32"] == stopped
    assert vla_litert.PENDING_RECIPES not in got and sorted(got["recipes"]) == [
        "fp16",
        "fp32",
        "int4",
        "int8",
    ]
    assert json.loads(Path(spec["answer"]).read_text(encoding="utf-8")) == got


@pytest.mark.parametrize(
    ("killed_in", "before"), [("fp32", ["int4"]), ("int8", ["int4", "fp32", "fp16"])]
)
def test_a_kill_during_an_onnx_recipe_leaves_the_recipes_answered_before_it(
    tmp_path, killed_in, before
):
    ns = _ns()
    spec = _four_recipes_spec(tmp_path)
    names = [e["name"] for e in spec["recipes"]]

    def one(entry):
        if entry["name"] == killed_in:
            raise KeyboardInterrupt
        return {"ok": True}

    with pytest.raises(KeyboardInterrupt):
        ns["recipes_in_turn"](spec, {"ok": True, "recipes": {}}, one)
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", names)
    assert got is not None
    for name in names:
        said = got["recipes"][name]
        assert (said == {"ok": True}) is (name in before), name
        if name not in before:
            assert said["reason"] == "not built: the script ended (killed)"


def test_the_answer_is_written_beside_and_renamed_over_the_answer_file(tmp_path, monkeypatch):
    # A host reading after a kill sees the previous answer or the new one, never half.
    import os

    ns = _ns()
    spec = {"answer": str(tmp_path / "answer.json")}
    Path(spec["answer"]).write_text('{"old": true}', encoding="utf-8")
    seen: list[Any] = []
    real = os.replace

    def replace(src, dst):
        seen.append(
            (
                str(src),
                str(dst),
                json.loads(Path(src).read_text(encoding="utf-8")),
                json.loads(Path(dst).read_text(encoding="utf-8")),
            )
        )
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    ns["write_answer"](spec, {"new": True})
    assert seen == [(spec["answer"] + ".part", spec["answer"], {"new": True}, {"old": True})]
    assert json.loads(Path(spec["answer"]).read_text(encoding="utf-8")) == {"new": True}


@pytest.mark.parametrize("killed", ["after_pending", "after_final"])
def test_a_kill_right_after_either_replacement_leaves_an_answer_the_host_reads(tmp_path, killed):
    # The script's own writes, then the host's reader on what a kill at that moment
    # leaves. After the pending answer: the others, int4 unfinished. After the final one: all.
    ns = _ns()
    spec = _recipes_spec(tmp_path)
    names = [e["name"] for e in spec["recipes"]]

    def make_gptq():
        if killed == "after_pending":
            raise KeyboardInterrupt  # the process ends here; the host reads what is on disk
        return {"method": "gptq", "grid": {}}

    answer = {"ok": True, "recipes": {}}
    try:
        answer = ns["recipes_then_int4"](spec, answer, lambda e, g: {"ok": True}, make_gptq)
        ns["write_answer"](spec, answer)
    except KeyboardInterrupt:
        pass
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", names)
    assert got is not None and sorted(got["recipes"]) == sorted(names)
    if killed == "after_final":
        assert got == answer and got["recipes"]["int4"] == {"ok": True}
    else:
        assert got["recipes"]["int4"]["int4_weights"]["method"] == int4_gptq.GPTQ_UNFINISHED


def _four_recipes_spec(tmp_path: Path) -> dict[str, Any]:
    spec = _recipes_spec(tmp_path)
    spec["recipes"].insert(1, {"name": "fp32", "gptq": None})
    return spec


@pytest.mark.parametrize(("killed_in", "before"), [("fp16", ["fp32"]), ("int8", ["fp32", "fp16"])])
def test_a_kill_during_a_recipe_leaves_the_recipes_answered_before_it(tmp_path, killed_in, before):
    # The script's own writes, then the host's reader on what a kill during a recipe leaves:
    # the recipes before it as answered, it and the rest not built, int4 not built either.
    ns = _ns()
    spec = _four_recipes_spec(tmp_path)
    names = [e["name"] for e in spec["recipes"]]

    def one(entry, gptq):
        if entry["name"] == killed_in:
            raise KeyboardInterrupt  # the process ends here; the host reads what is on disk
        return {"ok": True, "built": entry["name"]}

    def make_gptq():
        raise AssertionError("GPTQ after a kill")

    with pytest.raises(KeyboardInterrupt):
        ns["recipes_then_int4"](spec, {"ok": True, "recipes": {}}, one, make_gptq)
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", names)
    assert got is not None and sorted(got["recipes"]) == sorted(names)
    assert vla_litert.PENDING_RECIPES not in got and vla_litert.PENDING_INT4 not in got
    for name in ("fp32", "fp16", "int8"):
        said = got["recipes"][name]
        if name in before:
            assert said == {"ok": True, "built": name}
        else:
            assert said == {
                "ok": False,
                "phase": vla_litert.NOT_BUILT_PHASE,
                "reason": "not built: the script ended (killed)",
            }
    int4 = got["recipes"]["int4"]
    assert int4["ok"] is False and int4["phase"] == "gptq"
    assert int4["reason"] == "not built: the script ended before GPTQ started (killed)"
    assert int4["int4_weights"] == {"method": int4_gptq.GPTQ_UNFINISHED, "reason": int4["reason"]}
    assert vla_litert.NOT_BUILT_PHASE not in vla_litert.MODEL_PHASES


def test_a_kill_during_gptq_leaves_every_other_recipe_and_says_gptq_did_not_end(tmp_path):
    ns = _ns()
    spec = _four_recipes_spec(tmp_path)
    names = [e["name"] for e in spec["recipes"]]

    def make_gptq():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ns["recipes_then_int4"](
            spec, {"ok": True, "recipes": {}}, lambda e, g: {"ok": True}, make_gptq
        )
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", names)
    assert got is not None
    assert [got["recipes"][n] for n in ("fp32", "fp16", "int8")] == [{"ok": True}] * 3
    assert got["recipes"]["int4"]["reason"] == vla_litert.gptq_did_not_end("killed")
    assert "built before GPTQ started" in vla_litert.gptq_did_not_end("killed")


def test_a_kill_during_int4s_build_after_gptq_names_both(tmp_path):
    # GPTQ ended; the kill is in int4's quantization or check. The answer on disk still has int4
    # pending, and its reason says either may not have ended.
    ns = _ns()
    spec = _four_recipes_spec(tmp_path)
    names = [e["name"] for e in spec["recipes"]]

    def one(entry, gptq):
        if entry["name"] == "int4":
            raise KeyboardInterrupt
        return {"ok": True}

    with pytest.raises(KeyboardInterrupt):
        ns["recipes_then_int4"](
            spec, {"ok": True, "recipes": {}}, one, lambda: {"method": "gptq", "grid": {}}
        )
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", names)
    assert got is not None
    assert got["recipes"]["int4"]["reason"].startswith(
        "GPTQ or the int4 build did not end: killed."
    )


def test_an_int4_only_run_killed_during_gptq_leaves_int4_unfinished(tmp_path):
    # No other recipe to write an answer after: the one written before GPTQ is what is left.
    ns = _ns()
    spec = _recipes_spec(tmp_path)
    spec["recipes"] = [r for r in spec["recipes"] if r.get("gptq")]

    def make_gptq():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ns["recipes_then_int4"](
            spec, {"ok": True, "recipes": {}}, lambda e, g: {"ok": True}, make_gptq
        )
    got = vla_litert.answer_before_gptq(Path(spec["answer"]), "killed", ["int4"])
    assert got is not None
    assert got["recipes"]["int4"]["int4_weights"]["method"] == int4_gptq.GPTQ_UNFINISHED
    assert got["recipes"]["int4"]["reason"] == vla_litert.gptq_did_not_end("killed")


@pytest.mark.parametrize(
    "pending",
    [
        {vla_litert.PENDING_RECIPES: []},
        {vla_litert.PENDING_RECIPES: "int8"},
        {vla_litert.PENDING_INT4: []},
        {vla_litert.PENDING_INT4: "int4"},
        {vla_litert.PENDING_RECIPES: ["int8"], vla_litert.PENDING_INT4: None},
    ],
)
def test_a_pending_answer_with_a_malformed_list_is_not_taken(tmp_path, pending):
    path = tmp_path / "answer.json"
    path.write_text(
        json.dumps({"ok": True, "recipes": {"fp16": {"ok": True}}, **pending}), encoding="utf-8"
    )
    assert vla_litert.answer_before_gptq(path, "killed", ["fp16", "int8", "int4"]) is None


def test_a_pending_answer_that_still_misses_a_recipe_is_not_taken(tmp_path):
    path = tmp_path / "answer.json"
    path.write_text(
        json.dumps(
            {"ok": True, "recipes": {"fp16": {"ok": True}}, vla_litert.PENDING_RECIPES: ["int8"]}
        ),
        encoding="utf-8",
    )
    assert vla_litert.answer_before_gptq(path, "killed", ["fp16", "int8", "fp32"]) is None
    got = vla_litert.answer_before_gptq(path, "killed", ["fp16", "int8"])
    assert got is not None and got["recipes"]["int8"]["ok"] is False


def test_a_final_answer_that_misses_a_recipe_is_not_taken_after_a_kill(tmp_path):
    path = tmp_path / "answer.json"
    path.write_text(json.dumps({"ok": True, "recipes": {"fp16": {"ok": True}}}), encoding="utf-8")
    assert vla_litert.answer_before_gptq(path, "killed", ["fp16", "int4"]) is None
    assert vla_litert.answer_before_gptq(path, "killed", ["fp16"]) is not None
    path.write_text(json.dumps({"ok": True, "recipes": {"fp16": None}}), encoding="utf-8")
    assert vla_litert.answer_before_gptq(path, "killed", ["fp16"]) is None


@pytest.mark.parametrize(
    ("calibration", "gptq", "runs"),
    [(True, True, True), (False, True, False), (True, False, False), (False, False, False)],
)
def test_gptq_runs_only_with_an_int4_by_gptq_and_calibration(tmp_path, calibration, gptq, runs):
    ns = _ns()
    spec = _recipes_spec(tmp_path, calibration=calibration)
    if not gptq:
        spec["recipes"] = [r for r in spec["recipes"] if not r.get("gptq")]
    called: list[bool] = []

    def make_gptq():
        called.append(True)
        return {"method": "gptq", "grid": {}}

    assert ns["gptq_will_run"](spec) is runs
    ns["recipes_then_int4"](spec, {"ok": True, "recipes": {}}, lambda e, g: {"ok": True}, make_gptq)
    assert called == ([True] if runs else [])


# The names 0.13.3's two scripts deleted before their recipe loop (v0.13.3 vla_pi05.py:1854,
# vla_groot.py:2489).
FREED_IN_0133 = {
    "pi05": "del modules, policy, model, pwe, lm",
    "groot": "del modules, policy, backbone, lm",
}


@pytest.mark.parametrize("script", ["pi05", "groot"])
def test_a_run_without_gptq_frees_the_policy_before_the_recipes_as_0133_did(script):
    # An fp32/fp16/int8 run (or one with no calibration) holds no more than 0.13.3.
    from litetune import vla_groot

    source = vla_pi05.PI05_EXPORT_SCRIPT if script == "pi05" else vla_groot.GROOT_EXPORT_SCRIPT
    main = source[source.index("\ndef main(spec, answer):") :]
    lines = main.split("\n")
    at = lines.index("    return recipes_then_int4(spec, answer, one, make_gptq)")
    guard = "if not gptq_will_run(spec):" if script == "pi05" else "if not wants_gptq:"
    assert lines[at - 4] == f"    {guard}" and lines[at - 3].startswith("        # ")
    assert lines[at - 2 : at] == [f"        {FREED_IN_0133[script]}", "        gc.collect()"]
    if script == "groot":
        assert "wants_gptq = gptq_will_run(spec)" in main


def test_groots_tables_become_linear_only_inside_make_gptq():
    # The rewrite stays out of fp32/fp16/int8.
    from litetune import vla_groot

    source = vla_groot.GROOT_EXPORT_SCRIPT
    main = source[source.index("\ndef main(spec, answer):") :]
    main = main[: main.index('if __name__ == "__main__":')]
    assert main.count("tables_as_linear(") == 1
    inner = main[main.index("\n    def make_gptq():") :]
    inner = inner[: inner.index("\n\n    ", 1)]
    assert "tables_as_linear(" in inner
    assert source.count("tables_as_linear(") == 2  # its definition and that one call


def test_pi05s_gptq_graphs_are_given_the_readback_rules_its_report_records(tmp_path, run):
    """The script is handed the LLM's readback rules without its output-projection rule
    (`vla_litert.readback_rules`), the rules the report records for the graphs GPTQ wrote."""
    given: list[Any] = []

    def answer(spec: dict[str, Any]) -> dict[str, Any]:
        (entry,) = spec["recipes"]
        given.append(json.loads(Path(entry["gptq"]["readback"]).read_text(encoding="utf-8")))
        got = pi05_base.FakePi05Run._answer(run, spec)
        got["recipes"]["int4"]["int4_weights"] = account
        return got

    account = _gptq_answer()
    run._answer = answer
    result = _pi05(tmp_path, run, calibration_data=_split_file(tmp_path))
    assert result.outcome is Outcome.PASSED, [
        (n, v, detail(result, n)) for n, v in checks(result).items() if v != "passed"
    ]
    report = json.loads((tmp_path / "out" / "int4" / "convert.json").read_text("utf-8"))
    recorded = report["recipe_rules"]["prefix"]
    (rules,) = given
    assert rules == recorded[: len(rules)] == vla_litert.readback_base()
    assert recipes.HEAD_RULE_REGEX not in {r.get("regex") for r in rules}
    assert recipes.HEAD_RULE_REGEX in {
        r.get("regex") for r in recipes.readback_definition(vla_litert.LLM_INT4) or []
    }
