"""A stage's record and refusals reach the caller: a report that could not be written is said in
the printed result and the exit code, a result `_report` could not print is an error, a bad
held-out request is refused rather than bent, and a failure is a line, not a traceback."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_embedding_tune import _argv, dispatched, split
from test_stt import prepare as stt_split
from test_stt import toolchain, trained
from test_stt import tune as stt_run
from test_stt_prepare import _rows_file, _speech
from test_vla_cli import _split as vla_split

from litetune import (
    cli,
    envs,
    lora,
    lora_adapter,
    owned,
    stt_dataset,
    stt_prepare,
    stt_tune,
    towers,
    vla_prepare,
    vla_tune,
)
from litetune.checks import Outcome
from litetune.verify import EXIT_CODES, Status

__all__ = ["dispatched", "split", "toolchain"]  # fixtures, imported so that pytest finds them

COULD_NOT_CHECK = cli.OUTCOME_EXIT_CODES[Outcome.UNCHECKED]


def _strict(text: str) -> Any:
    """JSON as a strict reader takes it: NaN and Infinity are not JSON."""

    def refuse(name: str) -> Any:
        raise ValueError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


def _refuse_install_of(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    real = owned.OwnedFolder.install

    def install(self: owned.OwnedFolder, relatives: Any) -> Any:
        relatives = list(relatives)
        if name in relatives:
            raise OSError("disk full")
        return real(self, relatives)

    monkeypatch.setattr(owned.OwnedFolder, "install", install)


# --- 1. prepare of speech rows: --heldout-fraction and --heldout-size ---------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {"heldout_size": 0},
        {"heldout_size": -3},
        {"heldout_fraction": float("nan")},
        {"heldout_fraction": float("nan"), "heldout_size": 2},
        {"heldout_fraction": 0.0},
        {"heldout_fraction": 1.0},
        {"heldout_fraction": float("inf")},
    ],
)
def test_a_held_out_request_out_of_range_is_refused_as_vla_prepare_refuses_it(tmp_path, kw):
    with pytest.raises(vla_prepare.VlaPrepareError) as vla:
        vla_prepare.VlaPrepareRequest(data=str(tmp_path), output_dir=tmp_path / "v", **kw)
    with pytest.raises(stt_dataset.SttError) as stt:
        stt_prepare.SttPrepareRequest(
            data=tmp_path / "rows.jsonl", output_dir=tmp_path / "p", base_model="w", **kw
        )
    assert str(stt.value) == str(vla.value)


def test_held_out_size_0_on_the_command_line_is_a_refusal_not_a_split(tmp_path, capsys):
    data = _rows_file(tmp_path, _speech(tmp_path, 4))
    argv = ["prepare", "--data", str(data), "--output-dir", str(tmp_path / "prep")]
    code = cli.main([*argv, "--base-model", "openai/whisper-tiny", "--heldout-size", "0"])
    assert code == EXIT_CODES[Status.ERROR]
    assert "--heldout-size must be at least 1, not 0" in capsys.readouterr().err
    assert not (tmp_path / "prep" / "split.json").exists()


def test_the_speech_prepare_report_is_strict_json(tmp_path, monkeypatch):
    # A non-finite number reaching the report (the request's checks bypassed here) is written
    # as a string, as every other stage writes it (`jsonfile.finite`).
    monkeypatch.setattr(stt_prepare.SttPrepareRequest, "__post_init__", lambda self: None)
    request = stt_prepare.SttPrepareRequest(
        data=_rows_file(tmp_path, _speech(tmp_path, 4)),
        output_dir=tmp_path / "prep",
        base_model="openai/whisper-tiny",
        heldout_fraction=float("nan"),
        heldout_size=2,
    )
    stt_prepare.run_stt_prepare(request)
    report = _strict((tmp_path / "prep" / "prepare.json").read_text(encoding="utf-8"))
    assert report["request"]["heldout_fraction"] == "nan"


# --- 2, 3 and vla_prepare: a report that could not be written ------------------------------------


def test_a_speech_prepare_report_that_cannot_be_written_is_could_not_check(tmp_path, monkeypatch):
    _refuse_install_of(monkeypatch, stt_prepare.REPORT_NAME)
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=_rows_file(tmp_path, _speech(tmp_path, 4)),
            output_dir=tmp_path / "prep",
            base_model="openai/whisper-tiny",
            min_heldout_examples=1,
        )
    )
    assert result.outcome is Outcome.UNCHECKED
    check = next(c for c in result.checks.checks if c.name == stt_prepare.REPORT_CHECK)
    assert "prepare.json could not be written (OSError: disk full)" in check.detail
    assert result.report_path is None
    assert any(stt_prepare.REPORT_CHECK in line for line in stt_prepare.summarise(result))


def test_a_speech_prepare_whose_report_is_lost_exits_could_not_check(tmp_path, monkeypatch, capsys):
    _refuse_install_of(monkeypatch, stt_prepare.REPORT_NAME)
    data = _rows_file(tmp_path, _speech(tmp_path, 4))
    argv = ["prepare", "--data", str(data), "--output-dir", str(tmp_path / "prep"), "--json"]
    argv += ["--base-model", "openai/whisper-tiny", "--min-heldout-examples", "1"]
    assert cli.main(argv) == COULD_NOT_CHECK
    printed = json.loads(capsys.readouterr().out)
    assert printed["split_written"] is True
    assert printed["outcome"] == Outcome.UNCHECKED.value


def test_a_speech_tune_report_that_cannot_be_written_is_could_not_check(
    toolchain, tmp_path, monkeypatch
):
    toolchain.answer = trained
    assert stt_split(tmp_path).outcome is Outcome.PASSED
    _refuse_install_of(monkeypatch, stt_tune.REPORT_NAME)
    result = stt_run(tmp_path)
    assert result.outcome is Outcome.UNCHECKED
    check = next(c for c in result.checks.checks if c.name == stt_tune.REPORT_CHECK)
    assert "tune.json could not be written (OSError: disk full)" in check.detail
    # The checkpoint it trained is still there, and said to be.
    trained_check = next(c for c in result.checks.checks if c.name == stt_tune.CHECKPOINT_CHECK)
    assert trained_check.outcome is Outcome.PASSED
    assert not (tmp_path / "tune" / "tune.json").exists()


def test_a_vla_prepare_report_that_cannot_be_written_is_could_not_check(tmp_path, monkeypatch):
    from test_vla_prepare import FakeRun, _info

    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    from conftest import buildable_here, mark_provisioned

    monkeypatch.setattr(
        envs.StageEnv, "provision", lambda self, events=None, force=False: mark_provisioned(self)
    )
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", FakeRun())
    local = tmp_path / "dataset"
    (local / "meta").mkdir(parents=True)
    (local / "meta" / "info.json").write_text(json.dumps(_info()), encoding="utf-8")
    _refuse_install_of(monkeypatch, vla_prepare.REPORT_NAME)
    result = vla_prepare.run_vla_prepare(
        vla_prepare.VlaPrepareRequest(data=str(local), output_dir=tmp_path / "out")
    )
    assert result.outcome is Outcome.UNCHECKED
    check = next(c for c in result.checks.checks if c.name == vla_prepare.REPORT_CHECK)
    assert "prepare.json could not be written (OSError: disk full)" in check.detail
    assert result.report_path is None
    assert (tmp_path / "out" / "split.json").is_file()


# --- 4 and 6: a robot or embedding tune whose tune.json cannot be written -----------------------


def _raise_disk_full(result: Any) -> Path:
    raise OSError("disk full")


def test_a_vla_tune_whose_report_is_lost_still_prints_its_result(tmp_path, monkeypatch, capsys):
    limitations: list[str] = []
    fake = SimpleNamespace(
        outcome=Outcome.PASSED,
        run_id="faked",
        request=SimpleNamespace(output_dir=tmp_path / "t"),
        limitations=limitations,
        limitation=limitations.append,
        as_dict=lambda: {"outcome": "passed", "limitations": limitations},
    )
    monkeypatch.setattr(vla_tune, "run_vla_tune", lambda req, events: fake)
    monkeypatch.setattr(vla_tune, "write_report", _raise_disk_full)
    code = cli.main(
        [
            "tune",
            "--model",
            "lerobot/smolvla_base",
            "--data",
            str(vla_split(tmp_path)),
            "--output-dir",
            str(tmp_path / "t"),
            "--json",
        ]
    )
    out, err = capsys.readouterr()
    assert code == COULD_NOT_CHECK
    printed = json.loads(out)
    assert printed["outcome"] == "passed"
    [said] = printed["limitations"]
    assert said.startswith("tune.json could not be written into") and "disk full" in said
    assert "this output is the run's only report" in err


def test_a_failed_vla_tune_whose_report_is_lost_stays_failed(tmp_path, monkeypatch, capsys):
    limitations: list[str] = []
    fake = SimpleNamespace(
        outcome=Outcome.FAILED,
        run_id="faked",
        request=SimpleNamespace(output_dir=tmp_path / "t"),
        limitations=limitations,
        limitation=limitations.append,
        as_dict=lambda: {"outcome": "failed", "limitations": limitations},
    )
    monkeypatch.setattr(vla_tune, "run_vla_tune", lambda req, events: fake)
    monkeypatch.setattr(vla_tune, "write_report", _raise_disk_full)
    argv = ["tune", "--model", "lerobot/smolvla_base", "--data", str(vla_split(tmp_path))]
    code = cli.main([*argv, "--output-dir", str(tmp_path / "t"), "--json"])
    assert code == cli.OUTCOME_EXIT_CODES[Outcome.FAILED]


def test_an_embedding_tune_whose_report_is_lost_still_prints_its_result(
    dispatched, split, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "write_embedding_report", _raise_disk_full)
    code = cli.main([*_argv(split, tmp_path), "--json"])
    out, err = capsys.readouterr()
    assert code == COULD_NOT_CHECK
    printed = json.loads(out)
    assert any("tune.json could not be written" in t for t in printed["limitations"])
    assert "this output is the run's only report" in err


# --- 5. verify of a Whisper: every verify flag is read or said not to apply ---------------------


def _verify_parser() -> argparse.ArgumentParser:
    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    parser: argparse.ArgumentParser = sub.choices["verify"]
    return parser


def test_every_verify_flag_is_read_by_the_whisper_path_or_named_as_not_applying():
    tree = ast.parse(inspect.getsource(cli._verify_stt))
    read = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "args"
    }
    not_for = {name for name, _flag in cli._NOT_FOR_STT_VERIFY}
    dests = {a.dest for a in _verify_parser()._actions if a.dest != "help"}
    unread = dests - read
    assert unread <= not_for, f"verify flags a Whisper run neither reads nor refuses: {unread}"
    # And a flag the list names is one it does not read, or the list hides a flag it uses.
    assert not (not_for & (read - {"json"}) - not_for), not_for & read


def test_every_listed_flag_whose_default_is_not_none_has_that_default_named():
    defaults = {a.dest: a.default for a in _verify_parser()._actions}
    for name, _flag in cli._NOT_FOR_STT_VERIFY:
        if defaults[name] is not None:
            assert cli._STT_VERIFY_DEFAULTS.get(name) == defaults[name], name


def _not_applicable(monkeypatch, tmp_path, *extra: str) -> tuple[str, ...]:
    from litetune import stt_verify

    seen: list[Any] = []

    def run(request: Any, events: Any) -> Any:
        seen.append(request)
        return SimpleNamespace(status=Status.PASSED.value, manifest={"status": "passed"})

    monkeypatch.setattr(stt_verify, "run_stt_verify", run)
    monkeypatch.setattr(stt_verify, "is_stt_run", lambda model, reference: True)
    argv = ["verify", "--model", "m", "--reference", "r", "--data", str(tmp_path), "--json"]
    assert cli.main([*argv, *extra]) == 0
    not_applicable: tuple[str, ...] = seen[0].not_applicable
    return not_applicable


def test_engine_rows_given_is_reported_as_not_applying_to_a_whisper(monkeypatch, tmp_path):
    assert "--engine-rows" in _not_applicable(monkeypatch, tmp_path, "--engine-rows", "50")


def test_engine_rows_left_at_its_default_is_not_reported(monkeypatch, tmp_path):
    assert "--engine-rows" not in _not_applicable(monkeypatch, tmp_path)


# --- 7. a result `_report` could not print is an error, in every handler ------------------------


def test_no_handler_drops_what_report_returns():
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    dropped = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
        and n.value.func.id == "_report"
    ]
    assert dropped == [], f"cli.py lines calling _report without reading its answer: {dropped}"


def test_no_handler_assigns_what_report_returns_and_then_ignores_it():
    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    for func in ast.walk(tree):
        if not isinstance(func, ast.FunctionDef):
            continue
        for node in ast.walk(func):
            if not (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "_report"
            ):
                continue
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            loads = {
                n.id
                for n in ast.walk(func)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            assert names <= loads, f"{func.name}: {names} from _report is never read"


# --- 8. litetune env: every stage environment is named ------------------------------------------


def test_every_stage_environment_folder_is_named_by_its_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    stages = [env for env in vars(envs).values() if isinstance(env, envs.StageEnv)]
    assert envs.NPU_VLA_HOST in stages
    for env in stages:
        env.path.mkdir(exist_ok=True)
    named = {e.path.name: e.stage for e in envs.cached_environments()}
    assert named[envs.NPU_VLA_HOST.path.name] == envs.NPU_VLA_HOST.name
    assert {env.path.name: env.name for env in stages} == named


# --- 9. towers and LoRA adapters: a failure is a line ---------------------------------------------


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "in.litertlm"
    model.write_bytes(b"bundle")
    return model


def _spec() -> dict[str, Any]:
    return {"mode": "drop", "names": ["vision"]}


def test_a_towers_environment_that_cannot_be_provisioned_is_a_refusal(tmp_path, monkeypatch):
    def fail(self: envs.StageEnv, events: Any = None, force: bool = False) -> Path:
        raise RuntimeError("pip could not reach the index")

    monkeypatch.setattr(envs.StageEnv, "provision", fail)
    with pytest.raises(towers.TowersError, match="could not be provisioned: pip could not reach"):
        towers._rebuild(
            _spec(),
            _model(tmp_path),
            tmp_path / "out.litertlm",
            env=envs.EXPORT,
            events=None,
            auto_provision=True,
            timeout=10,
        )


def _answers(text: str) -> Any:
    def run(self: envs.StageEnv, args: list[str], **kw: Any) -> subprocess.CompletedProcess:
        Path(args[3]).write_text(text, encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_a_towers_report_that_does_not_read_is_a_refusal(tmp_path, monkeypatch, text):
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _answers(text))
    with pytest.raises(towers.TowersError, match="report result.json"):
        towers._rebuild(
            _spec(),
            _model(tmp_path),
            tmp_path / "out.litertlm",
            env=envs.EXPORT,
            events=None,
            auto_provision=False,
            timeout=10,
        )
    assert not (tmp_path / "out.litertlm").exists()


def test_a_towers_refusal_exits_as_the_crash_it_replaces(tmp_path, monkeypatch, capsys):
    def fail(*args: Any, **kw: Any) -> Any:
        raise towers.TowersError("the rebuild script's report result.json could not be read")

    monkeypatch.setattr(cli, "drop_towers", fail)
    model = _model(tmp_path)
    code = cli.main(["towers", "--model", str(model), "--drop", "vision", "--output", "o"])
    assert code == EXIT_CODES[Status.ERROR]
    err = capsys.readouterr().err
    assert "could not be read" in err and "Traceback" not in err


def test_an_adapter_report_that_does_not_read_is_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(envs.StageEnv, "run", _answers("{not json"))
    with pytest.raises(lora.LoraError, match="report result.json could not be read"):
        lora_adapter.write_adapter(
            {"output": str(tmp_path / "a.tflite")}, env=envs.EXPORT, auto_provision=False
        )


def test_the_adapter_refusal_is_one_the_command_line_prints_as_a_line():
    assert issubclass(lora.LoraError, cli.REFUSALS)
