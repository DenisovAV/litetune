"""A `convert` with GPTQ killed part way and run again with the same `--output-dir`
(`int4_resume`): GPTQ's finished result is reused, the tuning continues from its last check, and
nothing is reused that this tool did not write for exactly the same inputs.

The scripts need torch, which the test environment does not have: GPTQ's and the tuning's part
of `StageEnv.run` are faked. The tuning's own save and resume run with torch in
`test_int4_tune_torch`.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_export import FakeToolchain, RecipeRun, toolchain  # noqa: F401
from test_int4_tune import TuneFake

import litetune
from litetune import envs, int4_gptq, int4_resume, int4_tune, owned
from litetune.export import ExportRequest, run_export

REPORT = {
    "method": "gptq",
    "rows": 256,
    "tokens": 1000,
    "layers_gptq": 3,
    "layers_rounded": [],
    "language_model": "model",
    "grid_keys": {},
}


class _GptqEnv:
    """GPTQ's script: writes the checkpoint its spec names and its report, or is killed
    (`kill`) once both are written, before the step could return."""

    name = "export"

    def __init__(self, kill: bool = False) -> None:
        self.specs: list[dict[str, Any]] = []
        self.kill = kill

    def run(self, args, timeout=None, env=None, **kwargs) -> subprocess.CompletedProcess:
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        out = Path(spec["out"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text("{}", encoding="utf-8")
        (out / "model.safetensors").write_bytes(b"gptq weights " + str(len(self.specs)).encode())
        (out / int4_gptq.CODES_NAME).write_bytes(b"codes")
        Path(args[3]).write_text(json.dumps(REPORT), encoding="utf-8")
        if self.kill:
            raise KeyboardInterrupt("killed")
        return subprocess.CompletedProcess(args, 0, "", "")


class _MustNotRun:
    name = "export"

    def run(self, args, *a, **kwargs):
        raise AssertionError("the script ran")


@pytest.fixture
def model(tmp_path) -> Path:
    folder = tmp_path / "tuned" / "model"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"float weights")
    return folder


@pytest.fixture
def rows(tmp_path) -> Path:
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt": "p", "completion": "c"}\n', encoding="utf-8")
    return path


def _gptq(env, model: Path, rows: Path, out: Path, **kwargs) -> int4_gptq.Int4Weights:
    return int4_gptq.run_gptq(
        env,
        str(model),
        int4_gptq.calibration_source(str(model), rows),
        None,
        rendering={},
        untie_head=False,
        timeout=None,
        store=int4_resume.Store(out),
        **kwargs,
    )


def _store(out: Path) -> Path:
    return out / int4_gptq.WORK_DIR_NAME / int4_resume.RESUME_DIR_NAME


# -- GPTQ ---------------------------------------------------------------------------------------


def test_a_finished_gptq_is_reused_by_a_rerun_and_says_so(tmp_path, model, rows):
    out = tmp_path / "out"
    first = _gptq(_GptqEnv(), model, rows, out)
    assert first.gptq and not first.reused and first.resume_key is not None
    assert first.checkpoint == _store(out) / first.resume_key / int4_gptq.CHECKPOINT_DIR_NAME
    written = (first.checkpoint / "model.safetensors").read_bytes()

    again = _gptq(_MustNotRun(), model, rows, out)

    assert again.gptq and again.reused and again.resume_key == first.resume_key
    assert again.checkpoint == first.checkpoint
    assert (again.checkpoint / "model.safetensors").read_bytes() == written
    assert again.report == REPORT and again.resume_record == first.resume_record
    assert again.as_dict()["resume"] == {"key": first.resume_key, "reused": True}
    assert first.as_dict()["resume"] == {"key": first.resume_key, "reused": False}
    said = int4_gptq.reused_said(again)
    assert said == f"; GPTQ's result reused from an earlier attempt (key {first.resume_key[:12]})"
    assert int4_gptq.reused_said(first) == ""


def _change_rows(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    rows.write_text('{"prompt": "q", "completion": "c"}\n', encoding="utf-8")
    return {}


def _change_weights(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    (model / "model.safetensors").write_bytes(b"float weights, another epoch")
    return {}


def _change_grid(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    return {"grid": int4_gptq.ONNX_GRID}


def _change_version(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    monkeypatch.setattr(litetune, "__version__", litetune.__version__ + ".post1")
    return {}


def _with_picture(rows: Path) -> Path:
    picture = rows.parent / "pictures" / "a.png"
    picture.parent.mkdir(exist_ok=True)
    picture.write_bytes(b"a picture")
    row = {
        "prompt": "p",
        "completion": "c",
        "image": "pictures/a.png",
        "image_sha256": owned.sha256_of(picture),
    }
    rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return picture


def _change_picture(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    # The same rows file, naming the same file; the picture's bytes are another's.
    (rows.parent / "pictures" / "a.png").write_bytes(b"another picture")
    return {}


def _change_template(model: Path, rows: Path, monkeypatch) -> dict[str, Any]:
    # Not a weight file: the chat template the rows are rendered by is in the model folder too.
    (model / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return {}


@pytest.mark.parametrize(
    "change",
    [
        _change_rows,
        _change_weights,
        _change_grid,
        _change_version,
        _change_template,
        _change_picture,
    ],
    ids=["rows", "weights", "grid", "version", "template", "picture"],
)
def test_any_input_changed_runs_gptq_again(tmp_path, model, rows, monkeypatch, change):
    out = tmp_path / "out"
    _with_picture(rows)
    first = _gptq(_GptqEnv(), model, rows, out)
    kwargs = change(model, rows, monkeypatch)
    env = _GptqEnv()

    again = _gptq(env, model, rows, out, **kwargs)

    assert len(env.specs) == 1 and again.gptq and not again.reused
    assert again.resume_key != first.resume_key


def test_a_picture_the_rows_name_is_in_the_key_by_its_content(tmp_path, model, rows):
    picture = _with_picture(rows)
    key = _gptq(_GptqEnv(), model, rows, tmp_path / "out").resume_key
    # Back to the bytes the key was made from: the same key, so it is the content that counts.
    picture.write_bytes(b"another picture")
    picture.write_bytes(b"a picture")
    again = _gptq(_MustNotRun(), model, rows, tmp_path / "out")
    assert again.reused and again.resume_key == key


def test_another_environment_runs_gptq_again(tmp_path, model, rows):
    out = tmp_path / "out"
    first_env = _GptqEnv()
    first_env.requirements = ("torch==2.9.0",)
    first = _gptq(first_env, model, rows, out)
    env = _GptqEnv()
    env.requirements = ("torch==2.9.1",)

    again = _gptq(env, model, rows, out)

    assert len(env.specs) == 1 and not again.reused
    assert again.resume_key != first.resume_key


def test_an_environment_naming_other_system_packages_runs_gptq_again(tmp_path, model, rows):
    out = tmp_path / "out"
    first_env = _GptqEnv()
    first_env.system_requirements = ("libgl1",)
    first = _gptq(first_env, model, rows, out)
    env = _GptqEnv()
    env.system_requirements = ("libgl1", "libsndfile1")

    again = _gptq(env, model, rows, out)

    assert len(env.specs) == 1 and not again.reused
    assert again.resume_key != first.resume_key


def test_a_gptq_killed_before_its_record_was_written_is_run_again(tmp_path, model, rows):
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        _gptq(_GptqEnv(kill=True), model, rows, out)
    (entry,) = _store(out).iterdir()
    # A kill the process does not live through leaves the checkpoint as it was written; the
    # record that it is complete is not there.
    assert (entry / int4_gptq.REPORT_NAME).is_file()
    assert not (entry / int4_resume.COMPLETE_NAME).exists()
    (entry / int4_gptq.CHECKPOINT_DIR_NAME).mkdir(exist_ok=True)
    (entry / int4_gptq.CHECKPOINT_DIR_NAME / "model.safetensors").write_bytes(b"half")
    # The entry is cleared before the step runs there again: what is in it is not written
    # through, a link among it included.
    (entry / "litetune_gptq.py").unlink()
    os.symlink(tmp_path / "elsewhere.py", entry / "litetune_gptq.py")
    env = _GptqEnv()

    again = _gptq(env, model, rows, out)

    assert not (tmp_path / "elsewhere.py").exists()
    assert len(env.specs) == 1 and again.gptq and not again.reused
    assert again.checkpoint == entry / int4_gptq.CHECKPOINT_DIR_NAME
    assert (again.checkpoint / "model.safetensors").read_bytes() == b"gptq weights 1"


def test_a_checkpoint_changed_since_its_record_is_not_reused(tmp_path, model, rows):
    out = tmp_path / "out"
    first = _gptq(_GptqEnv(), model, rows, out)
    assert first.checkpoint is not None
    (first.checkpoint / "model.safetensors").write_bytes(b"truncat")
    env = _GptqEnv()

    again = _gptq(env, model, rows, out)

    assert len(env.specs) == 1 and again.gptq and not again.reused


def test_a_record_for_another_key_is_not_reused(tmp_path, model, rows):
    out = tmp_path / "out"
    first = _gptq(_GptqEnv(), model, rows, out)
    assert first.resume_key is not None
    record = _store(out) / first.resume_key / int4_resume.COMPLETE_NAME
    said = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps(said | {"key": "0" * 64}), encoding="utf-8")
    env = _GptqEnv()

    again = _gptq(env, model, rows, out)

    assert len(env.specs) == 1 and not again.reused


def test_a_store_folder_that_is_a_link_is_refused_not_followed(tmp_path, model, rows):
    # It points at another output folder's store, which holds this very step, finished.
    first = _gptq(_GptqEnv(), model, rows, tmp_path / "elsewhere")
    elsewhere = _store(tmp_path / "elsewhere")
    held = sorted(p.relative_to(elsewhere) for p in elsewhere.rglob("*"))
    out = tmp_path / "out"
    (out / int4_gptq.WORK_DIR_NAME).mkdir(parents=True)
    os.symlink(elsewhere, _store(out), target_is_directory=True)

    weights = _gptq(_MustNotRun(), model, rows, out)

    assert weights.unfinished and not weights.reused
    assert weights.reason is not None and "is a symlink" in weights.reason
    assert sorted(p.relative_to(elsewhere) for p in elsewhere.rglob("*")) == held
    assert first.resume_key is not None and int4_resume.completed(
        int4_resume.Store(tmp_path / "elsewhere"), first.resume_key
    )


def test_an_entry_that_is_a_link_to_a_finished_one_is_refused_not_reused(tmp_path, model, rows):
    # The key does not depend on the output folder: an entry of another one, linked in, would
    # otherwise pass for this run's.
    first = _gptq(_GptqEnv(), model, rows, tmp_path / "a")
    assert first.resume_key is not None
    out = tmp_path / "b"
    _store(out).mkdir(parents=True)
    os.symlink(
        _store(tmp_path / "a") / first.resume_key,
        _store(out) / first.resume_key,
        target_is_directory=True,
    )

    weights = _gptq(_MustNotRun(), model, rows, out)

    assert weights.unfinished and not weights.reused
    assert weights.reason is not None and "is a symlink" in weights.reason
    assert (_store(tmp_path / "a") / first.resume_key / int4_resume.COMPLETE_NAME).is_file()


def test_a_model_that_is_no_folder_runs_in_a_folder_of_its_own_as_before(tmp_path, rows):
    env = _GptqEnv()
    out = tmp_path / "out"
    weights = _gptq(env, Path("google/functiongemma-270m-it"), rows, out)
    assert len(env.specs) == 1 and weights.gptq and weights.resume_key is None
    assert weights.kept == () and not _store(out).exists()
    assert weights.checkpoint is not None
    assert weights.checkpoint.parent.name.startswith("run.")


# -- the tuning's host side ---------------------------------------------------------------------


class _TuneEnv:
    name = "export"

    def __init__(self, returncode: int = -9) -> None:
        self.specs: list[dict[str, Any]] = []
        self.returncode = returncode

    def run(self, args, timeout=None, **kwargs) -> subprocess.CompletedProcess:
        self.specs.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(args, self.returncode, "", "killed")


def _tune(env, model: Path, gptq: int4_gptq.Int4Weights, out: Path, **kwargs):
    return int4_tune.run_tune(
        env,
        str(model),
        gptq,
        tmp_work(out),
        rendering={},
        device_setting=None,
        timeout=None,
        store=int4_resume.Store(out),
        **kwargs,
    )


def tmp_work(out: Path) -> Path:
    return out / "not-the-store"


def test_the_tuning_is_given_a_state_file_in_its_own_entry_and_the_same_one_again(
    tmp_path, model, rows
):
    out = tmp_path / "out"
    gptq = _gptq(_GptqEnv(), model, rows, out)
    env = _TuneEnv()
    killed = _tune(env, model, gptq, out)
    assert killed.unfinished and killed.returncode == -9
    # The state the script saved at its last check, as a kill leaves it.
    state = Path(env.specs[0]["resume_state"])
    state.write_bytes(b"state")

    _tune(env, model, gptq, out)

    first, second = env.specs[:2]
    assert state.parent.parent == _store(out) and state.name == int4_resume.STATE_NAME
    assert state.parent.name == first["resume_key"] != gptq.resume_key
    assert second["resume_state"] == str(state) and second["resume_key"] == first["resume_key"]
    assert Path(first["out"]).parent == state.parent
    assert state.read_bytes() == b"state"
    # What else the earlier attempt left there is not written through: a link is removed.
    (state.parent / "litetune_int4_tune.py").unlink()
    os.symlink(tmp_path / "elsewhere.py", state.parent / "litetune_int4_tune.py")
    _tune(env, model, gptq, out)
    assert not (tmp_path / "elsewhere.py").exists() and state.read_bytes() == b"state"
    assert killed.kept == (gptq.checkpoint.parent, state.parent)
    assert not tmp_work(out).exists()


def test_a_tuning_of_another_gptq_result_has_another_state(tmp_path, model, rows):
    out = tmp_path / "out"
    gptq = _gptq(_GptqEnv(), model, rows, out)
    env = _TuneEnv()
    _tune(env, model, gptq, out)
    _tune(env, model, replace(gptq, resume_record="f" * 64), out)
    first, second = env.specs
    assert first["resume_state"] != second["resume_state"]


def test_a_tuning_whose_gptq_result_is_not_in_the_store_saves_no_state(tmp_path, model, rows):
    out = tmp_path / "out"
    env = _TuneEnv()
    gptq = _gptq(_GptqEnv(), Path("google/functiongemma-270m-it"), rows, out)
    _tune(env, model, gptq, out)
    (spec,) = env.specs
    assert "resume_state" not in spec and "resume_key" not in spec
    assert Path(spec["out"]).parent == tmp_work(out)


def test_the_tuning_says_from_which_step_it_resumed():
    said = {
        "tuned": True,
        "device": "cuda",
        "steps": 400,
        "fit_rows": 768,
        "layers": 2,
        "norms": 1,
        "biases": 0,
        "choose_rows": 96,
        "kl_before": 0.1,
        "kl_after": 0.02,
    }
    assert "resumed" not in int4_tune.tuning_said({"tuning": said})
    text = int4_tune.tuning_said({"tuning": said | {"resumed_from_step": 240}})
    assert ", resumed from step 240 of an earlier attempt" in text


# -- a whole convert ----------------------------------------------------------------------------


@pytest.fixture
def tune_fake(toolchain, monkeypatch) -> TuneFake:  # noqa: F811
    fake = TuneFake(toolchain)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _request(model: Path, rows: Path, out: Path, recipes=("int4-tuned",)) -> ExportRequest:
    return ExportRequest(
        model=str(model),
        base_model="google/functiongemma-270m-it",
        output_dir=out,
        recipes=recipes,
        gptq=True,
        calibration_data=rows,
    )


def _bulky(out: Path) -> list[str]:
    """What the store holds that a finished convert removes: records, checkpoints, states."""
    if not _store(out).exists():
        return []
    return sorted(
        str(p.relative_to(_store(out)))
        for p in _store(out).glob("*/*")
        if p.name in (int4_resume.COMPLETE_NAME, *int4_resume.BULKY)
    )


def test_a_finished_convert_removes_what_the_store_kept(tune_fake, tmp_path, model, rows):
    out = tmp_path / "out"
    result = run_export(_request(model, rows, out, ("int4", "int4-tuned")))
    assert all(e.ok for e in result.exports), [e.check.detail for e in result.exports]
    assert len(tune_fake.gptq_runs) == 1 and len(tune_fake.tunes) == 1
    assert Path(tune_fake.gptq_runs[0]["out"]).parent.parent == _store(out)
    assert _bulky(out) == []
    # Its reports stay where the convert's record names them.
    assert Path(result.exports[0].int4["report"]).is_file()

    # Run again, nothing is reused: the store was cleared.
    run_export(_request(model, rows, out, ("int4",)))
    assert len(tune_fake.gptq_runs) == 2


def test_a_convert_whose_tuning_was_killed_keeps_gptq_for_the_rerun(
    tune_fake, tmp_path, model, rows
):
    out = tmp_path / "out"
    tune_fake.tune_returncode = -9
    killed = run_export(_request(model, rows, out))
    assert not killed.exports[0].ok
    (gptq_spec,) = tune_fake.gptq_runs
    entry = Path(gptq_spec["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()
    assert (entry / int4_gptq.CHECKPOINT_DIR_NAME / "config.json").is_file()

    tune_fake.tune_returncode = 0
    result = run_export(_request(model, rows, out))

    (export,) = result.exports
    assert export.ok, export.check.detail
    assert len(tune_fake.gptq_runs) == 1  # GPTQ did not run again
    first, second = tune_fake.tunes
    assert second["gptq_checkpoint"] == gptq_spec["out"]
    assert second["resume_state"] == first["resume_state"]
    assert "GPTQ's result reused from an earlier attempt (key " in export.check.detail
    assert export.int4 is not None and export.int4["resume"]["reused"] is True
    assert _bulky(out) == []


def test_an_interrupted_convert_keeps_the_store(tune_fake, tmp_path, model, rows, monkeypatch):
    out = tmp_path / "out"
    from litetune import export

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    original = export.export_recipe
    calls: list[str] = []

    def second_recipe_interrupted(request, recipe, *args, **kwargs):
        calls.append(recipe)
        if len(calls) == 2:
            interrupted()
        return original(request, recipe, *args, **kwargs)

    monkeypatch.setattr(export, "export_recipe", second_recipe_interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_export(_request(model, rows, out, ("int4", "int4-tuned")))
    entry = Path(tune_fake.gptq_runs[0]["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()
    assert (entry / int4_gptq.CHECKPOINT_DIR_NAME / "config.json").is_file()
    assert owned.real_folder(entry)


def test_a_finished_convert_clears_what_an_earlier_run_left_for_other_inputs(
    tune_fake, tmp_path, model, rows
):
    out = tmp_path / "out"
    tune_fake.tune_returncode = -9
    run_export(_request(model, rows, out))
    old = Path(tune_fake.gptq_runs[0]["out"]).parent
    assert (old / int4_resume.COMPLETE_NAME).is_file()
    assert (old / int4_gptq.CHECKPOINT_DIR_NAME).is_dir()

    # The rows changed: this run's GPTQ has another key, and the earlier entry is not its.
    rows.write_text('{"prompt": "q", "completion": "c"}\n', encoding="utf-8")
    tune_fake.tune_returncode = 0
    result = run_export(_request(model, rows, out))

    assert result.exports[0].ok, result.exports[0].check.detail
    assert Path(tune_fake.gptq_runs[1]["out"]).parent != old
    assert _bulky(out) == []
    assert not (old / int4_gptq.CHECKPOINT_DIR_NAME).exists()


def test_a_convert_whose_tuning_ran_out_of_time_keeps_gptq_for_the_rerun(
    tune_fake, tmp_path, model, rows
):
    out = tmp_path / "out"
    tune_fake.tune_timeout = True
    stopped = run_export(_request(model, rows, out))
    assert not stopped.exports[0].ok
    entry = Path(tune_fake.gptq_runs[0]["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()
    assert (entry / int4_gptq.CHECKPOINT_DIR_NAME / "config.json").is_file()

    tune_fake.tune_timeout = False
    run_export(_request(model, rows, out))
    assert len(tune_fake.gptq_runs) == 1  # GPTQ did not run again


def test_a_convert_whose_tuning_failed_otherwise_keeps_gptq_for_the_rerun(
    tune_fake, tmp_path, model, rows
):
    # A tuning that ran out of memory and exited 1, say: GPTQ's finished result is not redone.
    out = tmp_path / "out"
    tune_fake.tune_returncode = 1
    failed = run_export(_request(model, rows, out))
    assert not failed.exports[0].ok
    entry = Path(tune_fake.gptq_runs[0]["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()
    assert (entry / int4_gptq.CHECKPOINT_DIR_NAME / "config.json").is_file()

    tune_fake.tune_returncode = 0
    result = run_export(_request(model, rows, out))
    assert result.exports[0].ok, result.exports[0].check.detail
    assert len(tune_fake.gptq_runs) == 1  # GPTQ did not run again
    assert _bulky(out) == []


def test_a_convert_whose_export_failed_after_gptq_keeps_gptq_for_the_rerun(
    tune_fake,
    toolchain,  # noqa: F811
    tmp_path,
    model,
    rows,
):
    out = tmp_path / "out"
    toolchain.default = RecipeRun(returncode=1, stderr="Traceback\nRuntimeError: boom")
    failed = run_export(_request(model, rows, out, ("int4",)))
    assert not failed.exports[0].ok
    (gptq_spec,) = tune_fake.gptq_runs
    entry = Path(gptq_spec["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()

    toolchain.default = RecipeRun()
    result = run_export(_request(model, rows, out, ("int4",)))
    assert result.exports[0].ok, result.exports[0].check.detail
    assert len(tune_fake.gptq_runs) == 1  # GPTQ did not run again
    assert _bulky(out) == []


def test_a_tuning_that_gained_too_little_ends_the_convert_and_clears_the_store(
    tune_fake, tmp_path, model, rows
):
    out = tmp_path / "out"
    tune_fake.tune_answer = {
        "method": "not_tuned",
        "reason": "tuning moved the KL from 0.30000 to 0.29000, less than 10% nearer",
        "tuning": {"tuned": False, "kl_before": 0.3, "kl_after": 0.29},
    }
    run_export(_request(model, rows, out))
    assert len(tune_fake.gptq_runs) == 1
    assert _bulky(out) == []


def _gptq_kept_for_the_rerun(tune_fake):
    """GPTQ's entry is still complete after the convert that did not succeed."""
    entry = Path(tune_fake.gptq_runs[0]["out"]).parent
    assert (entry / int4_resume.COMPLETE_NAME).is_file()
    assert (entry / int4_gptq.CHECKPOINT_DIR_NAME / "config.json").is_file()


def test_an_int4_that_failed_beside_a_tuning_that_gained_too_little_keeps_gptq(
    tune_fake,
    toolchain,  # noqa: F811
    tmp_path,
    model,
    rows,
):
    # The tuning's answer ends int4-tuned by design; int4 failing is still a failure.
    tune_fake.tune_answer = {
        "method": "not_tuned",
        "reason": "tuning moved the KL from 0.30000 to 0.29000, less than 10% nearer",
        "tuning": {"tuned": False, "kl_before": 0.3, "kl_after": 0.29},
    }
    toolchain.default = RecipeRun(returncode=1, stderr="Traceback\nRuntimeError: boom")
    result = run_export(_request(model, rows, tmp_path / "out", ("int4", "int4-tuned")))
    assert not result.exports[0].ok
    _gptq_kept_for_the_rerun(tune_fake)


def test_a_tuning_that_never_started_for_want_of_gpu_memory_keeps_gptq(
    tune_fake, tmp_path, model, rows
):
    # Another process held the GPU: no KL was measured, so the rerun is to tune, on GPTQ's result.
    out = tmp_path / "out"
    tune_fake.tune_answer = {
        "method": "not_tuned",
        "reason": "the tuning needs about 20 GB of free memory on cuda, which has 3 GB",
        "tuning": {"tuned": False},
    }
    run_export(_request(model, rows, out))
    _gptq_kept_for_the_rerun(tune_fake)


def test_a_tuning_step_that_raised_keeps_gptq(tune_fake, tmp_path, model, rows, monkeypatch):
    def raised(*args, **kwargs):
        raise RuntimeError("a bug in the tuning step's caller")

    monkeypatch.setattr(int4_tune, "run_tune", raised)
    run_export(_request(model, rows, tmp_path / "out"))
    _gptq_kept_for_the_rerun(tune_fake)


@pytest.mark.parametrize(
    "exporter",
    [
        RecipeRun(returncode=-9, stderr="Killed"),
        RecipeRun(raises=OSError(28, "No space left on device")),
    ],
    ids=["killed", "raised"],
)
def test_an_export_killed_or_raising_after_gptq_keeps_gptq(
    tune_fake,
    toolchain,  # noqa: F811
    tmp_path,
    model,
    rows,
    exporter,
):
    toolchain.default = exporter
    failed = run_export(_request(model, rows, tmp_path / "out", ("int4",)))
    assert not failed.exports[0].ok
    _gptq_kept_for_the_rerun(tune_fake)


def test_a_recipe_gptq_does_not_serve_does_not_hold_the_store(
    tune_fake,
    toolchain,  # noqa: F811
    tmp_path,
    model,
    rows,
):
    failing = RecipeRun(returncode=1, stderr="Traceback\nRuntimeError: boom")
    toolchain.runs["dynamic_wi8_afp32"] = failing
    result = run_export(_request(model, rows, tmp_path / "out", ("int4", "int8")))
    assert [e.ok for e in result.exports] == [True, False]
    assert _bulky(tmp_path / "out") == []


def test_a_convert_gptq_serves_no_recipe_of_leaves_what_a_failed_one_kept(
    tune_fake, tmp_path, model, rows
):
    # The failed int4-tuned run kept GPTQ; an int8 convert into the same folder succeeding says
    # nothing about it, and the rerun of int4-tuned resumes from it.
    out = tmp_path / "out"
    tune_fake.tune_returncode = 1
    run_export(_request(model, rows, out))
    kept = _bulky(out)
    assert kept
    result = run_export(_request(model, rows, out, ("int8",)))
    assert [e.ok for e in result.exports] == [True]
    assert _bulky(out) == kept
    _gptq_kept_for_the_rerun(tune_fake)


def test_a_tuning_that_gained_too_little_is_told_from_one_that_gave_no_answer():
    failed = int4_gptq.unfinished("the tuning step exited 1: boom")
    busy = int4_gptq.unfinished("needs about 20 GB of free memory")
    busy.report = {"tuning": {"tuned": False}}
    declined = int4_gptq.unfinished("less than 10% nearer")
    declined.report = {"tuning": {"tuned": False, "kl_after": 0.29}}
    assert int4_resume.declined(declined)
    faulted = int4_gptq.unfinished("less than 10% nearer")
    faulted.report = {
        "tuning": {"tuned": False, "kl_after": 0.29, "stopped": "the gradient was not finite"}
    }
    assert not int4_resume.declined(faulted)
    finished = int4_gptq.Int4Weights(method=int4_gptq.GPTQ, reason="")
    finished.report = {"tuning": {"tuned": False, "kl_after": 0.29}}
    assert not int4_resume.declined(finished)
    tuned = int4_gptq.unfinished("the export of the tuned weights failed")
    tuned.report = {"tuning": {"tuned": True, "kl_after": 0.1}}
    assert not int4_resume.declined(tuned)
    assert not int4_resume.declined(failed)
    assert not int4_resume.declined(busy)
    assert not int4_resume.declined(None)


def test_the_store_is_kept_unless_the_convert_succeeded():
    assert int4_resume.keeps(succeeded=False)
    assert not int4_resume.keeps(succeeded=True)


def test_a_gptq_that_ran_out_of_time_is_said_so(tmp_path, model, rows):
    class _Slow:
        name = "export"

        def run(self, args, timeout=None, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout or 0)

    stopped = _gptq(_Slow(), model, rows, tmp_path / "out")
    assert stopped.unfinished
    assert stopped.reason == int4_gptq.timed_out(0)


def test_the_completion_record_is_written_where_files_cannot_be_flushed_for_reading(
    tmp_path, monkeypatch
):
    # Windows: `os.fsync` of a file opened for reading raises; litetune flushes none there.
    report = tmp_path / "report.json"
    report.write_text("{}", encoding="utf-8")
    str(report)  # the path's text is made now, by this host's rules, not by Windows's below

    def refused(fd):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "fsync", refused)
    monkeypatch.setattr(int4_resume.os, "name", "nt")
    digest = int4_resume._fsync_digest(report)
    monkeypatch.undo()
    assert digest == owned.sha256_of(report)
