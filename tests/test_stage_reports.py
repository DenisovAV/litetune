"""A stage's record and refusals reach the caller: a report that could not be written is said in
the printed result and the exit code, a result `_report` could not print is an error, a bad
held-out request is refused rather than bent, and a failure is a line, not a traceback."""

from __future__ import annotations

import argparse
import ast
import errno
import inspect
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import test_lora_bundle as lora_bundle
import test_lora_orchestration as orchestration
import test_prepare
import test_stt
from test_embedding_tune import _argv, dispatched, split
from test_stt import prepare as stt_split
from test_stt import toolchain, trained
from test_stt import tune as stt_run
from test_stt_prepare import _rows_file, _speech
from test_vla_cli import _split as vla_split

from litetune import (
    cli,
    envs,
    lora_adapter,
    lora_export,
    owned,
    stt_dataset,
    stt_litert,
    stt_onnx,
    stt_prepare,
    stt_tune,
    towers,
    vla_prepare,
    vla_tune,
)
from litetune import prepare as prepare_mod
from litetune.checks import Outcome
from litetune.events import EventStream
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
    assert "prepare.json could not be written into " in check.detail
    assert "(OSError: disk full); this output is the run's only report" in check.detail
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
    assert "tune.json could not be written into " in check.detail
    assert "(OSError: disk full); this output is the run's only report" in check.detail
    # The checkpoint it trained is still there, and said to be.
    trained_check = next(c for c in result.checks.checks if c.name == stt_tune.CHECKPOINT_CHECK)
    assert trained_check.outcome is Outcome.PASSED
    assert not (tmp_path / "tune" / "tune.json").exists()


def test_the_reason_a_speech_tune_stopped_is_masked():
    said = stt_tune._stopped(OSError("401 for token hf_abcdefgh12345678ABCDEFGH12345678xy\nmore"))
    assert said.startswith("the run stopped before it finished (OSError: 401 for token ")
    assert "abcdefgh" not in said and "more" not in said


@pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt])
def test_a_speech_tune_that_raises_part_way_leaves_a_report_that_says_so(
    toolchain, tmp_path, monkeypatch, raised
):
    toolchain.answer = trained
    assert stt_split(tmp_path).outcome is Outcome.PASSED

    def boom(environ: Any) -> Any:
        raise raised(
            "the device probe broke\nwith hf_abcdefgh12345678ABCDEFGH12345678xy in its second line"
        )

    monkeypatch.setattr(stt_tune.devices, "device_setting", boom)
    with pytest.raises(raised):
        stt_run(tmp_path)
    report = _strict((tmp_path / "tune" / "tune.json").read_text(encoding="utf-8"))
    assert report["outcome"] == Outcome.UNCHECKED.value, report["outcome"]
    (stopped,) = [c for c in report["checks"] if c["name"] == stt_tune.RUN_CHECK]
    assert stopped["outcome"] == Outcome.UNCHECKED.value
    assert f"({raised.__name__}: the device probe broke)" in stopped["detail"]
    assert "hf_abcdefgh" not in json.dumps(report)


def _refuse_record(monkeypatch: pytest.MonkeyPatch) -> None:
    def record_files(self: owned.OwnedFolder, files: Any) -> None:
        raise OSError(28, "No space left on device", str(self.root / ".staging-abc" / "x"))

    monkeypatch.setattr(owned.OwnedFolder, "record_files", record_files)


def test_a_speech_prepare_report_written_but_not_recorded_says_it_was_written(
    tmp_path, monkeypatch, caplog
):
    _refuse_record(monkeypatch)
    with caplog.at_level("INFO"):
        result = stt_split(tmp_path)
    assert result.outcome is Outcome.UNCHECKED
    check = next(c for c in result.checks.checks if c.name == stt_prepare.REPORT_CHECK)
    assert "prepare.json was written, but the folder's ownership record" in check.detail
    assert "(OSError: No space left on device)" in check.detail
    assert "only report" not in check.detail and ".staging-" not in check.detail
    # Said in a line at the default level; the traceback only at debug.
    assert [r for r in caplog.records if r.exc_info] == []
    assert (tmp_path / "prep" / "prepare.json").is_file()


def test_a_speech_tune_report_written_but_not_recorded_says_it_was_written(
    toolchain, tmp_path, monkeypatch, caplog
):
    toolchain.answer = trained
    assert stt_split(tmp_path).outcome is Outcome.PASSED
    _refuse_record(monkeypatch)
    with caplog.at_level("INFO"):
        result = stt_run(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_tune.REPORT_CHECK)
    assert "tune.json was written, but the folder's ownership record" in check.detail
    assert ".staging-" not in check.detail
    assert [r for r in caplog.records if r.exc_info] == []


def test_a_report_write_failure_logs_no_traceback_and_no_staging_path(
    tmp_path, monkeypatch, caplog
):
    def install(self: owned.OwnedFolder, relatives: Any) -> Any:
        raise OSError(28, "No space left on device", str(self.root / ".staging-abc" / "x"))

    monkeypatch.setattr(owned.OwnedFolder, "install", install)
    with caplog.at_level("INFO"):
        result = stt_split(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_prepare.REPORT_CHECK)
    assert ".staging-" not in check.detail and "(OSError: No space left on device)" in check.detail
    assert [r for r in caplog.records if r.exc_info] == []
    assert any(".staging-" not in r.getMessage() and "prepare.json" in r.getMessage()
               for r in caplog.records if r.levelname == "WARNING")  # fmt: skip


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
    assert "prepare.json could not be written into " in check.detail
    assert "(OSError: disk full); this output is the run's only report" in check.detail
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


def test_a_vla_tune_report_written_but_not_recorded_says_it_was_written(
    tmp_path, monkeypatch, capsys
):
    limitations: list[str] = []
    out_dir = tmp_path / "t"
    fake = SimpleNamespace(
        outcome=Outcome.PASSED,
        run_id="faked",
        request=SimpleNamespace(output_dir=out_dir),
        limitations=limitations,
        limitation=limitations.append,
        as_dict=lambda: {"outcome": "passed", "limitations": limitations},
    )

    def record_outputs(out: Path, names: Any, *, run_id: str) -> None:
        raise OSError(28, "No space left on device", str(out / ".owned.tmp"))

    monkeypatch.setattr(vla_tune, "run_vla_tune", lambda req, events: fake)
    monkeypatch.setattr(owned, "record_outputs", record_outputs)
    code = cli.main(
        ["tune", "--model", "lerobot/smolvla_base", "--data", str(vla_split(tmp_path)),
         "--output-dir", str(out_dir), "--json"]
    )  # fmt: skip
    out, err = capsys.readouterr()
    assert code == COULD_NOT_CHECK
    [said] = json.loads(out)["limitations"]
    assert said.startswith(f"{out_dir / 'tune.json'} was written, but"), said
    assert "only report" not in said and ".owned.tmp" not in said
    assert (out_dir / "tune.json").is_file()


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
    assert not (not_for & (read - {"json"})), not_for & read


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
        raise RuntimeError(
            "pip could not reach the index with token=hf_abcdefgh12345678ABCDEFGH12345678xy\n"
            "pip said, at length:\n  ERROR: 403 from the index"
        )

    monkeypatch.setattr(envs.StageEnv, "provision", fail)
    with pytest.raises(
        towers.TowersError, match="could not be provisioned: pip could not reach"
    ) as got:
        towers._rebuild(
            _spec(),
            _model(tmp_path),
            tmp_path / "out.litertlm",
            env=envs.EXPORT,
            events=None,
            auto_provision=True,
            timeout=10,
        )
    said = str(got.value)
    assert "\n" not in said and "hf_abcdefgh" not in said and "pip said" not in said, said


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


# A field a fake report leaves out (`_reports`).
_MISSING: Any = object()


_PART = {"section_type": "TFLiteModel", "tower": "vision", "bytes": 7, "model_type": "vision"}


def _reports(fields: dict[str, Any], rebuilt_inside: bool = True) -> Any:
    """A rebuild that writes a bundle and a report of `fields` over a complete drop report."""

    def run(self: envs.StageEnv, args: list[str], **kw: Any) -> subprocess.CompletedProcess:
        work = Path(args[3]).parent
        rebuilt = (work if rebuilt_inside else work.parent) / "rebuilt.litertlm"
        rebuilt.write_bytes(b"rebuilt")
        report = {
            "builder": "0.21.0",
            "sections": [{"section_type": "TFLiteModel"}],
            "dropped": [_PART],
            "rebuilt": str(rebuilt),
            "reason": None,
            "min_runtime_version": None,
            **fields,
        }
        report = {k: v for k, v in report.items() if v is not _MISSING}
        Path(args[3]).write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    return run


def _drop(tmp_path: Path) -> dict[str, Any]:
    return towers._rebuild(
        _spec(),
        _model(tmp_path),
        tmp_path / "out.litertlm",
        env=envs.EXPORT,
        events=None,
        auto_provision=False,
        timeout=10,
    )


def test_a_complete_towers_report_is_published(tmp_path, monkeypatch):
    # The fake below is a report the checks accept, so each case after it fails on its field.
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports({}))
    assert _drop(tmp_path)["builder"] == "0.21.0"
    assert (tmp_path / "out.litertlm").read_bytes() == b"rebuilt"


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        ({"sections": None}, "'sections' is not a list of objects"),
        ({"sections": ["TFLiteModel"]}, "'sections' is not a list of objects"),
        ({"dropped": {}}, "'dropped' is not a list of sections"),
        ({"builder": 21}, "'builder' is not a string"),
        ({"min_runtime_version": ["1.0"]}, "'min_runtime_version' is not an object"),
        ({"rebuilt": 7}, "'rebuilt' is not a file in the run's own folder"),
    ],
)
def test_a_towers_report_missing_a_field_it_needs_publishes_nothing(
    tmp_path, monkeypatch, fields, said
):
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports(fields))
    with pytest.raises(towers.TowersError, match=f"cannot be used: .*{said}"):
        _drop(tmp_path)
    assert not (tmp_path / "out.litertlm").exists()


def test_a_towers_report_naming_a_file_outside_its_folder_publishes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports({}, rebuilt_inside=False))
    with pytest.raises(towers.TowersError, match="not a file in the run's own folder"):
        _drop(tmp_path)
    assert not (tmp_path / "out.litertlm").exists()


_COMPLETE_ADD = {
    "added": [_PART],
    "metadata_changes": [],
    "metadata_source": "bundle",
    "metadata_raw_differs": None,
    "tokens_checked": 3,
    "embedding_width": None,
}


def _add_rebuild(tmp_path: Path) -> dict[str, Any]:
    return towers._rebuild(
        {"mode": "add", "names": ["vision"]},
        _model(tmp_path),
        tmp_path / "out.litertlm",
        env=envs.EXPORT,
        events=None,
        auto_provision=False,
        timeout=10,
    )


def test_a_complete_add_report_is_published(tmp_path, monkeypatch):
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports(_COMPLETE_ADD))
    assert _add_rebuild(tmp_path)["tokens_checked"] == 3
    assert (tmp_path / "out.litertlm").exists()


@pytest.mark.parametrize(
    ("change", "said"),
    [
        *[
            pytest.param({k: _MISSING}, f"it has no {k!r}", id=f"no-{k}")
            for k in ("metadata_raw_differs", "tokens_checked", "embedding_width", "added",
                      "metadata_changes", "metadata_source", "builder", "sections")
        ],
        pytest.param({"metadata_raw_differs": 0}, "'metadata_raw_differs' is not a boolean",
                     id="differs-0"),
        pytest.param({"metadata_raw_differs": 1}, "'metadata_raw_differs' is not a boolean",
                     id="differs-1"),
        pytest.param({"tokens_checked": 3.0}, "'tokens_checked' is not a count", id="count-float"),
        pytest.param({"embedding_width": False}, "'embedding_width' is not a count",
                     id="width-bool"),
    ],
)  # fmt: skip
def test_an_add_report_short_of_a_field_it_reads_publishes_nothing(
    tmp_path, monkeypatch, change, said
):
    fields = {**_COMPLETE_ADD, **change}
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports(fields))
    with pytest.raises(towers.TowersError, match=f"cannot be used: (its )?{said}"):
        _add_rebuild(tmp_path)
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


def _adapter_report_replaced_by(base: type, text: str) -> Any:
    """`base` (an env running the real scripts), with the adapter script's report replaced."""

    class Env(base):
        def run(self, argv, timeout=None, env=None):
            done = super().run(argv, timeout, env)
            if Path(argv[1]).read_text(encoding="utf-8") == lora_adapter.ADAPTER_SCRIPT:
                said = Path(argv[3])
                if callable(text):
                    said.write_text(json.dumps(text(json.loads(said.read_text()))))
                else:
                    said.write_text(text, encoding="utf-8")
            return done

    return Env


# What the script's report can be, once it is not the script's: each is "could not check".
BAD_ADAPTER_REPORTS = [
    pytest.param("{not json", "could not be read (JSONDecodeError)", id="not-json"),
    pytest.param("[1, 2]", "a JSON list, not an object", id="a-list"),
    pytest.param('{"bytes": 3, "tensors_sha256": "' + "a" * 64 + '"}', "no 'sha256'", id="no-sha"),
    pytest.param(
        json.dumps({"sha256": "a" * 64, "tensors_sha256": "a" * 64, "bytes": "3"}),
        "'bytes' is a str, not a int",
        id="bytes-a-string",
    ),
    pytest.param(
        json.dumps({"sha256": "a" * 64, "tensors_sha256": "a" * 64, "bytes": True}),
        "'bytes' is a bool",
        id="bytes-a-bool",
    ),
    pytest.param(
        json.dumps({"sha256": "../x", "tensors_sha256": "a" * 64, "bytes": 3}),
        "'sha256' is not a SHA-256 hex digest",
        id="sha-a-path",
    ),
    pytest.param(
        json.dumps({"sha256": "a" * 64, "tensors_sha256": "a" * 64, "bytes": -1}),
        "'bytes' is negative",
        id="bytes-negative",
    ),
    # Well formed, and about other bytes: the file's own size and sha256 are what it is named by.
    pytest.param(
        lambda real: {**real, "sha256": "0" * 64, "tensors_sha256": "0" * 64, "bytes": 0},
        "it says 0 bytes, and the file holds",
        id="zero-bytes",
    ),
    pytest.param(
        lambda real: {**real, "sha256": "0" * 64},
        "its 'sha256' is not the file's",
        id="another-sha",
    ),
    pytest.param(
        lambda real: {**real, "tensors_sha256": "0" * 64},
        "its 'tensors_sha256' is not the file's tensors'",
        id="another-tensors-sha",
    ),
]


@pytest.mark.parametrize(("text", "said"), BAD_ADAPTER_REPORTS)
def test_an_adapter_convert_whose_report_is_not_the_script_s_exits_could_not_check(
    tmp_path, text, said
):
    adapter_dir = orchestration.tuned(tmp_path)
    base_artifact = tmp_path / "base.litertlm"
    base_artifact.write_bytes(b"a slotted base")
    Env = _adapter_report_replaced_by(orchestration.ConvertEnv, text)
    out = tmp_path / "adapters"

    result = lora_export.convert_adapter(
        adapter_dir,
        base_artifact,
        out,
        env=Env({base_artifact: [orchestration.make_base()]}),
        auto_provision=False,
    )

    assert cli.OUTCOME_EXIT_CODES[result.checks.outcome] == COULD_NOT_CHECK == 4
    (check,) = result.checks.checks
    assert said in check.detail and "Traceback" not in check.detail
    assert result.artifact is None
    assert not out.exists() or list(out.iterdir()) == []


@pytest.mark.parametrize(("text", "said"), BAD_ADAPTER_REPORTS)
def test_an_adapter_bundle_whose_report_is_not_the_script_s_exits_could_not_check(
    tmp_path, text, said
):
    lora_file, base_artifact, manifest = lora_bundle.measured(tmp_path)
    Env = _adapter_report_replaced_by(lora_bundle.HostEnv, text)
    out = tmp_path / "out"

    result, _ = lora_bundle.bundle(base_artifact, lora_file, manifest, out, Env())

    assert cli.OUTCOME_EXIT_CODES[result.checks.outcome] == COULD_NOT_CHECK == 4
    (check,) = result.checks.checks
    assert said in check.detail and "Traceback" not in check.detail
    assert result.artifact is None
    assert not out.exists() or list(out.iterdir()) == []


def test_an_adapter_script_that_fails_is_still_a_failed_check(tmp_path):
    # Only an unreadable report is "could not check": a script that exits non-zero failed.
    class Fails(lora_bundle.HostEnv):
        def run(self, argv, timeout=None, env=None):
            return subprocess.CompletedProcess(argv, 1, "", "boom\n")

    lora_file, base_artifact, manifest = lora_bundle.measured(tmp_path)
    result, _ = lora_bundle.bundle(base_artifact, lora_file, manifest, tmp_path / "out", Fails())
    assert result.checks.outcome is Outcome.FAILED


# --------------------------------------------------------------------------------------------
# Every `_tail` masks what it shows
# --------------------------------------------------------------------------------------------

_SECRET = "hf_abcdefgh12345678ABCDEFGH12345678xy"


def _modules_with_a_tail() -> list[Any]:
    import importlib
    import pkgutil

    import litetune

    found = []
    for info in pkgutil.iter_modules(litetune.__path__):
        path = Path(litetune.__path__[0]) / f"{info.name}.py"
        if path.is_file() and "def _tail(" in path.read_text(encoding="utf-8"):
            found.append(importlib.import_module(f"litetune.{info.name}"))
    return found


def test_the_modules_with_a_tail_are_found():
    names = {m.__name__.rsplit(".", 1)[1] for m in _modules_with_a_tail()}
    assert {"tune", "export", "container", "vla_verify", "npu_qualcomm"} <= names, names


@pytest.mark.parametrize("module", _modules_with_a_tail(), ids=lambda m: m.__name__)
def test_every_tail_of_a_child_s_output_masks_a_token(module):
    said = f"Traceback\n  loading with token {_SECRET}\nOSError: 401 with {_SECRET}"
    if module.__name__ == "litetune.container":
        shown = module._tail(subprocess.CompletedProcess([], 1, "", said), 60)
    else:
        shown = module._tail(said, 60)
    assert _SECRET not in shown and "abcdefgh" not in shown, shown
    assert "401" in shown


def test_a_tail_is_masked_before_it_is_cut():
    # Cut first, and the name of the value is gone: only the value is left to show.
    said = "x" * 50 + "\nAuthorization: Bearer " + "a1" * 20
    assert "a1a1" not in envs.masked_tail(said, 30)


# --------------------------------------------------------------------------------------------
# Two runs that claimed one empty folder
# --------------------------------------------------------------------------------------------


def test_the_second_of_two_runs_that_claimed_one_empty_folder_is_refused(tmp_path):
    out = tmp_path / "t"
    first, second = owned.claim(out, ["tune.json"]), owned.claim(out, ["tune.json"])
    assert first[1] is None and second[1] is None and first[0] != second[0]
    owned.write_marker(out, first[0])
    with pytest.raises(owned.OwnedPathError, match=f"claimed by another run \\({first[0]}\\)"):
        owned.write_marker(out, second[0])
    # The first run writes its marker again as before, and it still names the first run.
    owned.write_marker(out, first[0])
    assert owned.read_record(out, ["tune.json"]).run_id == first[0]


def test_a_marker_that_is_a_link_is_refused_not_passed(tmp_path):
    out = tmp_path / "t"
    out.mkdir()
    (tmp_path / "elsewhere").write_text("{}", encoding="utf-8")
    (out / owned.MARKER).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(owned.OwnedPathError, match="is a symlink"):
        owned.write_marker(out, "run")
    assert (tmp_path / "elsewhere").read_text(encoding="utf-8") == "{}"


# --------------------------------------------------------------------------------------------
# One process at a time in an output folder, for the whole run
# --------------------------------------------------------------------------------------------

_HOLDER = """
import sys, time
from pathlib import Path
from litetune import owned
out, how = Path(sys.argv[1]), sys.argv[2]
if how == "marked":
    run_id, why = owned.claim(out, ["tune.json"])
    assert why is None, why
    owned.write_marker(out, run_id)
elif how == "claimed":
    assert owned.claim(out, ["tune.json"])[1] is None
else:
    owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
print("held", flush=True)
time.sleep(600)
"""


def _held_by_another_process(tmp_path: Path, out: Path, how: str) -> subprocess.Popen[str]:
    script = tmp_path / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script), str(out), how],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "held"
    return proc


@pytest.mark.parametrize("how", ["claimed", "marked"])
def test_a_folder_another_running_process_claimed_is_refused_until_it_ends(tmp_path, how):
    # `marked`: the other run has written its marker and nothing else yet, so a claim that read
    # the marker alone would take its run id and write beside it.
    out = tmp_path / "t"
    holder = _held_by_another_process(tmp_path, out, how)
    try:
        run_id, why = owned.claim(out, ["tune.json"])
        assert run_id is None and why is not None and "in use by another litetune run" in why
        holder.kill()
        holder.wait(30)
        # Ended however it ended, it holds nothing: the run it started can be taken up again.
        run_id, why = owned.claim(out, ["tune.json"], resume=(how == "marked"))
        assert why is None and run_id is not None
    finally:
        holder.kill()
        holder.wait(30)


def test_a_prepare_folder_another_running_process_claimed_is_refused(tmp_path):
    out = tmp_path / "p"
    holder = _held_by_another_process(tmp_path, out, "folder")
    try:
        with pytest.raises(owned.FolderInUse, match="in use by another litetune run"):
            owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
    finally:
        holder.kill()
        holder.wait(30)


def test_a_run_gives_its_folder_back_when_it_ends(toolchain, tmp_path):
    toolchain.answer = trained
    assert stt_split(tmp_path).outcome is Outcome.PASSED
    stt_run(tmp_path)
    assert owned._HELD == {}


def test_a_refused_claim_holds_nothing(tmp_path):
    out = tmp_path / "t"
    out.mkdir()
    (out / "someone-else.txt").write_text("x", encoding="utf-8")
    assert owned.claim(out, ["tune.json"])[0] is None
    assert owned._HELD == {}


def test_a_refused_folder_claim_holds_nothing(tmp_path):
    out = tmp_path / "p"
    out.mkdir()
    (out / "someone-else.txt").write_text("x", encoding="utf-8")
    with pytest.raises(owned.RecordRefused):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
    assert owned._HELD == {}


def test_a_run_gives_its_folder_back_with_its_report(tmp_path):
    out = tmp_path / "t"
    run_id, why = owned.claim(out, ["tune.json"])
    assert run_id is not None, why
    owned.write_marker(out, run_id)
    assert owned._HELD != {}
    owned.write_report(out, ["tune.json"], run_id, b"{}")
    assert owned._HELD == {}


# --------------------------------------------------------------------------------------------
# Credentials masked by their value, in tails and in what a child's report says
# --------------------------------------------------------------------------------------------

ORDINARY = [
    "IndexError: token id 262144 is out of range for the embedding table",
    "ValueError: the pad token is not in the vocabulary",
    "RuntimeError: password-protected archives are not read",
    "only basic indexing is supported",
    "Basic usage: litetune tune --data x",
    "a basic error happened",
    "unexpected token '}' at line 3",
    '{"eos_token":2,"loss":0.5,"ok":true}',
    "f(token=None, x=1)",
    "max_tokens: 4096 next",
]
_X = "s3cr3tVALUE9xyzQ"
SECRETS = [
    (f'password="my pass phrase {_X}"', _X),
    (f'"password": "two words {_X}"', _X),
    (f"--password '{_X} with space'", _X),
    (f"token='{_X}", _X),
    (f"password=p@ss,word{_X}", _X),
    (f"password=ab;{_X}", _X),
    (f"Authorization: token {_X}", _X),
    (f"'Authorization': 'token {_X}'", _X),
    (f'Authorization: Digest username="u", response="{_X}"', _X),
    (f"token=b'{_X}'", _X),
    (f"token=('{_X}')", _X),
    (f'token=\\"{_X}\\"', _X),
    (f"password='it''s {_X}'", _X),
    (f'password="x\\"{_X}"', _X),
    (f"token => {_X}", _X),
    ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpw"),
    ("Basic dXNlcjpwYXNzd29yZA", "dXNlcjpw"),
    ("Basic dXNlcjpwYXNz", "dXNlcjpw"),
    (f"password={_X},token=hf_abcdefgh12345678ABCDEFGH12345678xy", _X),
    (f"password='{_X} Bearer abcdef123456", _X),
    (f"token={_X};Authorization: x", _X),
    ("password=123456", "123456"),
    (f"token=2,password={_X}", _X),
    ("token=123abc456", "123abc"),
    (f'{{"eos_token":2,"password":"two words {_X}"}}', _X),
    (f'{{"eos_token":2,"password": "{_X}"}}', _X),
    (f"token=None,--password {_X}", _X),
    (f"password=2024,{_X}", _X),
    (f"--password 1234){_X}", _X),
    (f"api_key=true,{_X}", _X),
    (f"password='ab {_X}", _X),
    (f"token=b'ab {_X}'", _X),
    (f"token=('ab {_X}')", _X),
    (f'token=\\"ab {_X}\\"', _X),
    ("eos_token=<eos>", "<eos>"),
    ("Authorization: Bearer abcdef123456xyz", "abcdef123456"),
    ("HF_TOKEN=abc12345678 then", "abc12345678"),
    ('{"token": "sk-12345abcdef"}', "sk-12345"),
    ("--token abc12345 --model x", "abc12345"),
    ("https://user:pw123456@host/x", "pw123456"),
    ("api_key='a1b2c3d4e5' next", "a1b2c3d4e5"),
    ("downloading hf_abcdefgh12345678ABCDEFGH12345678xy now", "abcdefgh1234"),
]


@pytest.mark.parametrize("module", _modules_with_a_tail(), ids=lambda m: m.__name__)
@pytest.mark.parametrize("line", ORDINARY)
def test_a_tail_leaves_an_ordinary_error_as_it_is(module, line):
    if module.__name__ == "litetune.container":
        pytest.skip("docker's output is masked fail-closed (`envs._masked`), by its own tests")
    assert module._tail(f"Traceback\n{line}", 400).endswith(line)


# Credentials side by side: each name with each separator, joined by each joiner, in pairs
# and triples. An unquoted value stops where the next credential's name starts.
_NEIGHBOUR_NAMES = ["password", "api_key", "token", "secret", "--password", "db_password"]
_NEIGHBOUR_SEPARATORS = ["=", "= ", ": ", ":"]
_NEIGHBOUR_JOINERS = [",", ";", "&", " ", ", "]


def _neighbours() -> list[Any]:
    import itertools

    cases = []
    for count in (2, 3):
        for names in itertools.permutations(_NEIGHBOUR_NAMES, count):
            for sep, join in itertools.product(_NEIGHBOUR_SEPARATORS, _NEIGHBOUR_JOINERS):
                values = [f"s3cr3tVALUE{i}xyzQ" for i in range(count)]
                text = join.join(f"{n}{sep}{v}" for n, v in zip(names, values, strict=True))
                cases.append((text, values))
    return cases


def test_neighbouring_credentials_are_each_masked():
    leaks = [
        (text, envs._masked_values(text))
        for text, values in _neighbours()
        if any(v in envs._masked_values(text) for v in values)
    ]
    assert leaks == [], f"{len(leaks)} leak, e.g. {leaks[:3]}"


@pytest.mark.parametrize(
    "text",
    ["password=s3cr3tVALUEtoken:abc", "password=hunter2-token=X9secret", "secret=ab_token:cd"],
)
def test_a_credential_name_inside_a_value_does_not_cut_it(text):
    # No delimiter before the name: it is part of the value, and the whole word is masked.
    said = envs._masked_values(text)
    assert said == text.split("=", 1)[0] + "=***", said


@pytest.mark.parametrize(
    "text",
    [
        "password=abc,api_key = s3cr3tVALUE9xyzQ",
        "password=ab!MySecretToken:xyz",
        "password=s3cr3tVALUEtoken:abc",
        "password = s3cr3tVALUE9xyzQ",
        "password : s3cr3tVALUE9xyzQ",
        "secret:s3cr3tVALUE9xyzQ tail",
        'password=abc,"api_key": "two words X9secret"',
        "password=abc,(token= X9secret",
    ],
)
def test_a_credential_masks_the_rest_of_its_line(text):
    said = envs._masked_values(text)
    name = re.match(r"\w+[ :=]*", text)
    assert name is not None and said == text[: name.end()] + "***", said


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("password S3cretValue9xQ-password=Zq7wLmN2pRt8Kd", "password ***"),
        ("the password is hunter2", "the password ***"),
        ("tokens=S3cretValue9xQ-password=Zq7wLmN2pRt8Kd", "tokens=***"),
        ("x password=\xa0S3cretValue9xQ", "x password=\xa0***"),
        ("--password\xa0S3cretValue9xQ", "--password\xa0***"),
        ("HF_TOKEN S3cretValue9xQ tail", "HF_TOKEN ***"),
        ('"token" S3cretValue9xQ', '"token" ***'),
        ("end_of_image_token without a token_str", "end_of_image_token without a token_str"),
        ("token id 262144 is out of range", "token id 262144 is out of range"),
    ],
)
def test_a_credential_s_name_and_a_space_take_its_value(text, shown):
    assert envs._masked_values(text) == shown


def test_a_line_of_counts_keeps_its_counts_and_masks_what_follows_them():
    assert envs._masked_values("max_tokens=512, token=None, ok") == "max_tokens=512, token=None, ok"
    said = envs._masked_values("max_tokens=512, password=X9secret, loss=1\nnext line")
    assert said == "max_tokens=512, password=***\nnext line", said


@pytest.mark.parametrize("unit", ["password=x,", "max_tokens=1,"])
def test_a_64_kib_line_is_masked_in_linear_time(unit):
    import time

    # 512 KiB of one line: linear work takes a fraction of a second, quadratic work on it
    # (each value read to the end of the line again) minutes. 5 s holds on a busy machine.
    line = unit * (512 * 1024 // len(unit))
    began = time.perf_counter()
    envs._masked_values(line)
    assert time.perf_counter() - began < 5


def test_a_towers_warning_masks_neighbouring_credentials():
    said = envs.masked_tail("password=abc,api_key= s3cr3tVALUE9xyzQ", 400)
    assert "s3cr3tVALUE9xyzQ" not in said and "abc" not in said, said


@pytest.mark.parametrize(
    "path", ["/Users/u/hf_downloads/out.litertlm", "/data/hf_modelcache1/x", "hf_checkpoints/a"]
)
def test_a_folder_named_hf_something_is_not_a_token(path):
    assert envs._masked_values(f"wrote {path}") == f"wrote {path}"
    assert envs.masked_tail(f"wrote {path}", 400) == f"wrote {path}"


def test_a_hugging_face_token_anywhere_is_masked():
    token = "hf_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z"  # 34 characters, as Hugging Face writes
    said = envs._masked_values(f"GET /api/models with {token} failed")
    assert token[3:] not in said and said == "GET /api/models with hf_*** failed", said


@pytest.mark.parametrize(("text", "secret"), SECRETS)
def test_the_value_mask_masks_every_credential_shape(text, secret):
    assert secret not in envs._masked_values(text)
    assert secret not in envs.masked_tail(text, 400)


# The shapes a child's message comes in: text, a list of lines, a dict of causes.
_SHAPES = {
    "text": lambda said: said,
    "list": lambda said: ["first line", said],
    "dict": lambda said: {"cause": said, "nested": [{"why": said}]},
}


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_towers_reason_from_its_child_is_masked(tmp_path, monkeypatch, shape):
    said = "download failed\nAuthorization: Bearer hf_abcdefgh12345678ABCDEFGH12345678xy"
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(
        envs.StageEnv, "run", _answers(json.dumps({"reason": _SHAPES[shape](said)}))
    )
    with pytest.raises(towers.TowersError) as got:
        _drop(tmp_path)
    assert "abcdefgh" not in str(got.value)
    # A reason that is not text is refused unprinted (`towers`: "a reason that is not text").
    assert ("download failed" if shape == "text" else "not text") in str(got.value)


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_speech_tune_refusal_from_its_child_is_masked(toolchain, tmp_path, shape):
    toolchain.returncode = stt_tune.REFUSED_EXIT
    toolchain.answer = lambda s, spec: {
        "stage": "load",
        "refused": _SHAPES[shape](
            "the checkpoint could not be read: Authorization: Bearer abcdef123456"
        ),
    }
    result = stt_run(tmp_path)
    shown = json.dumps(result.as_dict())
    assert "the checkpoint could not be read" in shown and "abcdef123456" not in shown


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_speech_convert_refusal_from_its_child_is_masked(toolchain, tmp_path, shape):
    toolchain.answer = trained
    assert stt_run(tmp_path).outcome is Outcome.PASSED
    toolchain.returncode = stt_litert.REFUSED_EXIT
    toolchain.answer = lambda s, spec: {
        "stage": "load",
        "refused": _SHAPES[shape](
            "the checkpoint could not be read: Authorization: Bearer abcdef123456"
        ),
    }
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    shown = json.dumps(result.as_dict())
    assert "the checkpoint could not be read" in shown and "abcdef123456" not in shown


def test_a_speech_onnx_refusal_from_its_child_is_masked(toolchain, tmp_path):
    from litetune import stt_onnx

    toolchain.returncode = stt_onnx.REFUSED_EXIT
    toolchain.answer = lambda s, spec: {
        "training_refused": "the cache could not be read: Authorization: Bearer abcdef123456"
    }
    with pytest.raises(stt_onnx.SttOnnxError) as got:
        stt_onnx.run_stt_onnx(
            stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onnx")
        )
    assert "the cache could not be read" in str(got.value)
    assert "abcdef123456" not in str(got.value)


def test_a_real_install_whose_move_fails_names_no_staging_path(tmp_path, monkeypatch, caplog):
    real = os.replace

    def replace(src: Any, dst: Any) -> None:
        if Path(dst).name == stt_prepare.REPORT_NAME:
            raise PermissionError(13, "Permission denied", str(src), str(dst))
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    with caplog.at_level("INFO"):
        result = stt_split(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_prepare.REPORT_CHECK)
    assert "Permission denied" in check.detail, check.detail
    assert "-staging-" not in check.detail and "-staging-" not in caplog.text, check.detail
    assert result.outcome is Outcome.UNCHECKED


def test_a_marker_write_killed_part_way_leaves_no_marker(tmp_path, monkeypatch):
    # Whole or not at all: a write that fails leaves no empty marker for later runs to refuse.
    out = tmp_path / "t"
    real = os.link

    def killed(src: Any, dst: Any) -> None:
        if Path(dst).name == owned.MARKER:
            raise KeyboardInterrupt
        real(src, dst)

    monkeypatch.setattr(os, "link", killed)
    with pytest.raises(KeyboardInterrupt):
        owned.write_marker(out, "first")
    monkeypatch.setattr(os, "link", real)
    assert not (out / owned.MARKER).exists()
    run_id, why = owned.claim(out, ["tune.json"])
    assert why is None and run_id is not None


def test_two_runs_that_do_not_share_a_lock_folder_do_not_both_write_a_marker(tmp_path, monkeypatch):
    # Each saw the folder without a marker (another LITETUNE_CACHE_DIR, a container): the
    # marker's own creation decides, not a look before it.
    out = tmp_path / "t"
    real = os.path.lexists
    monkeypatch.setattr(
        os.path, "lexists", lambda p: False if Path(p).name == owned.MARKER else real(p)
    )
    owned.write_marker(out, "first")
    with pytest.raises(owned.OwnedPathError, match="claimed by another run"):
        owned.write_marker(out, "second")
    assert owned.OwnedRecord.read(out, owned.MARKER).run_id == "first"
    owned.write_marker(out, "first")  # the same run, resumed
    assert [p.name for p in out.iterdir()] == [owned.MARKER]


def test_a_disk_without_hard_links_still_gives_the_marker_to_one_run(tmp_path, monkeypatch):
    def no_links(src: Any, dst: Any) -> None:
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    out = tmp_path / "t"
    owned.write_marker(out, "first")
    assert owned.OwnedRecord.read(out, owned.MARKER).run_id == "first"
    with pytest.raises(owned.OwnedPathError, match="claimed by another run"):
        owned.write_marker(out, "second")
    assert [p.name for p in out.iterdir()] == [owned.MARKER]


@pytest.mark.skipif(sys.platform == "win32", reason="flock: msvcrt's errors are read the same")
@pytest.mark.parametrize(
    ("code", "unknown"),
    [(errno.EWOULDBLOCK, False), (errno.EACCES, False), (errno.ENOLCK, True), (errno.EIO, True)],
)
def test_only_a_lock_another_process_has_refuses_the_folder(tmp_path, monkeypatch, code, unknown):
    import fcntl

    def refused(fd: int, op: int) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", refused)
    fd = os.open(tmp_path / "f", os.O_RDWR | os.O_CREAT)
    try:
        got = owned._try_lock(fd)
        # False: another process has it; an error: the lock could not be asked for.
        assert (isinstance(got, OSError) and got.errno == code) if unknown else got is False
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
def test_a_lock_the_disk_cannot_give_runs_unheld_and_leaks_nothing(tmp_path, monkeypatch):
    import fcntl

    def no_locks(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    opened: list[int] = []
    real_open, real_close = os.open, os.close
    monkeypatch.setattr(os, "open", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    closed: list[int] = []
    monkeypatch.setattr(os, "close", lambda fd: (closed.append(fd), real_close(fd))[1])
    owned.hold(tmp_path / "t")
    assert owned._HELD == {}
    assert opened and set(opened) <= set(closed)


@pytest.mark.skipif(sys.platform == "win32", reason="normcase lowers the key on Windows itself")
@pytest.mark.parametrize(("platform", "folded"), [("darwin", True), ("linux", False)])
def test_a_folder_s_lock_is_case_folded_on_macos_only(tmp_path, monkeypatch, platform, folded):
    monkeypatch.setattr(sys, "platform", platform)
    key = owned._lock_key(tmp_path / "Run")
    assert key.endswith("run" if folded else "Run")


def _no_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl

    def no_locks(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
@pytest.mark.parametrize("resume", [False, True], ids=["new", "resume"])
def test_without_locks_a_second_run_leaves_a_marked_folder_alone(tmp_path, monkeypatch, resume):
    _no_locks(monkeypatch)
    out = tmp_path / "t"
    first, why = owned.claim(out, ["tune.json", "train_config.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    (out / "train_config.json").write_text("first", encoding="utf-8")
    owned.release_all()  # the first run, still writing, in another process
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    second, why = owned.claim(out, ["tune.json", "train_config.json"], resume=resume)
    assert second is None
    # A's marker names a run without the lock that has not ended: only a new folder helps.
    assert why is not None and "could not lock it" in why and "--output-dir" in why, why
    assert "LITETUNE_CACHE_DIR" not in why
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
def test_without_locks_a_prepare_folder_with_a_record_is_refused(tmp_path, monkeypatch):
    _no_locks(monkeypatch)
    out = tmp_path / "p"
    out.mkdir()
    (out / "litetune-prepare.json").write_text("{}", encoding="utf-8")
    with pytest.raises(owned.FolderInUse, match="--output-dir"):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
def test_without_locks_an_empty_folder_is_claimed_unheld(tmp_path, monkeypatch):
    _no_locks(monkeypatch)
    run_id, why = owned.claim(tmp_path / "t", ["tune.json"])
    assert run_id is not None, why
    assert owned._HELD == {}


def _unlockable(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if kind == "cache-read-only":
        # A cache folder the lock file cannot be made in: here a path under a file.
        blocker = tmp_path / "cache-file"
        blocker.write_text("", encoding="utf-8")
        monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    else:
        _no_locks(monkeypatch)


_UNLOCKABLE = [
    "cache-read-only",
    pytest.param("no-locks", marks=pytest.mark.skipif(sys.platform == "win32", reason="flock")),
]


@pytest.mark.parametrize("kind", _UNLOCKABLE)
@pytest.mark.parametrize("resume", [False, True], ids=["new", "resume"])
def test_an_unheld_run_leaves_a_folder_another_run_marked_alone(
    tmp_path, monkeypatch, kind, resume
):
    # Two processes share the cache and the output directory; neither can hold the folder.
    # B comes after A's marker and before A's first file: B must not take A's run id.
    _unlockable(kind, tmp_path, monkeypatch)
    out = tmp_path / "t"
    first, why = owned.claim(out, ["tune.json", "train_config.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    owned.release_all()  # A, still writing, in another process
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    second, why = owned.claim(out, ["tune.json", "train_config.json"], resume=resume)
    assert second is None, "B took A's run id"
    assert why is not None and "could not lock it" in why and "--output-dir" in why, why
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("kind", _UNLOCKABLE)
def test_an_unheld_prepare_leaves_a_folder_with_a_record_alone(tmp_path, monkeypatch, kind):
    _unlockable(kind, tmp_path, monkeypatch)
    out = tmp_path / "p"
    out.mkdir()
    (out / "litetune-prepare.json").write_text("{}", encoding="utf-8")
    with pytest.raises(owned.FolderInUse, match="LITETUNE_CACHE_DIR"):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))


@pytest.mark.parametrize("kind", _UNLOCKABLE)
def test_an_unheld_run_still_claims_an_empty_folder(tmp_path, monkeypatch, kind):
    _unlockable(kind, tmp_path, monkeypatch)
    run_id, why = owned.claim(tmp_path / "t", ["tune.json"])
    assert run_id is not None, why
    assert owned._HELD == {}


def _marker_after_hold(monkeypatch: pytest.MonkeyPatch, plant: Callable[[Path], None]) -> None:
    # Another process's marker lands exactly between this run's `hold` and its `_claim`.
    real = owned.hold

    def hold(root: Path) -> str | None:
        said = real(root)
        plant(Path(root))
        return said

    monkeypatch.setattr(owned, "hold", hold)


@pytest.mark.parametrize("kind", _UNLOCKABLE)
def test_an_unheld_tune_never_takes_a_marker_that_came_after_its_check(tmp_path, monkeypatch, kind):
    _unlockable(kind, tmp_path, monkeypatch)
    out = tmp_path / "t"
    _marker_after_hold(monkeypatch, lambda root: owned.write_marker(root, "a" * 32))
    second, why = owned.claim(out, ["tune.json"])
    assert second is None, "B took A's run id"
    assert why is not None and "LITETUNE_CACHE_DIR" in why, why


@pytest.mark.parametrize("kind", _UNLOCKABLE)
def test_an_unheld_prepare_never_takes_a_record_that_came_after_its_check(
    tmp_path, monkeypatch, kind
):
    _unlockable(kind, tmp_path, monkeypatch)
    out = tmp_path / "p"

    def plant(root: Path) -> None:
        root.mkdir(exist_ok=True)
        (root / "litetune-prepare.json").write_text('{"files": {}}', encoding="utf-8")

    _marker_after_hold(monkeypatch, plant)
    with pytest.raises(owned.FolderInUse, match="LITETUNE_CACHE_DIR"):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))


@pytest.mark.parametrize("kind", _UNLOCKABLE)
def test_an_unheld_prepare_s_record_is_created_only_where_there_is_none(
    tmp_path, monkeypatch, kind
):
    # B claims the empty folder; A's record lands before B's first install: B installs nothing.
    _unlockable(kind, tmp_path, monkeypatch)
    out = tmp_path / "p"
    folder = owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
    (folder.stage() / "split.json").write_text("b", encoding="utf-8")
    out.mkdir(exist_ok=True)
    first = '{"files": {}, "written_by": "A"}'
    (out / "litetune-prepare.json").write_text(first, encoding="utf-8")
    with pytest.raises(owned.InstallError, match="another litetune run claimed"):
        folder.install(["split.json"])
    assert (out / "litetune-prepare.json").read_text(encoding="utf-8") == first
    assert not (out / "split.json").exists()


def test_a_resume_refused_for_a_read_only_cache_goes_on_with_a_writable_one(tmp_path, monkeypatch):
    # A run that held its folder, stopped; its resume meets a cache it cannot lock in.
    out = tmp_path / "t"
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    owned.release_all()
    _unlockable("cache-read-only", tmp_path, monkeypatch)
    refused, why = owned.claim(out, ["tune.json"], resume=True)
    assert refused is None and why is not None and "LITETUNE_CACHE_DIR" in why
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    resumed, why = owned.claim(out, ["tune.json"], resume=True)
    assert resumed == first, why


def test_a_resumed_run_s_marker_is_not_rewritten(tmp_path):
    out = tmp_path / "t"
    owned.write_marker(out, "first")
    stamp = (out / owned.MARKER).stat()
    owned.write_marker(out, "first")
    after = (out / owned.MARKER).stat()
    assert (after.st_ino, after.st_mtime_ns) == (stamp.st_ino, stamp.st_mtime_ns)
    assert [p.name for p in out.iterdir()] == [owned.MARKER]


def test_a_long_line_of_token_counts_is_read_in_one_pass():
    # One report line with a count after a token name many times: it was read again from each
    # count's end, one call deeper each time, and raised RecursionError past about 1000.
    line = ",".join(['{"eos_token":2,"loss":0.5}'] * 5000)
    assert envs._masked_values(line) == line
    said = envs._masked_values(line + ',{"password":"X9secret"}')
    assert said == line + ',{"password":***'


# --------------------------------------------------------------------------------------------
# What a child's report says is masked; what litetune reads on in it is not
# --------------------------------------------------------------------------------------------


def test_only_the_words_of_a_child_s_report_are_masked():
    read = envs.masked_messages(
        {
            "rebuilt": "/u/hf_downloads/work/rebuilt.litertlm",
            "files": {"int8": "/u/token=abc12345x/model.tflite"},
            "reason": "Authorization: Bearer abcdef123456",
            "refused": "token=abc12345x",
            "failed": 3,
        }
    )
    assert read["rebuilt"] == "/u/hf_downloads/work/rebuilt.litertlm"
    assert read["files"] == {"int8": "/u/token=abc12345x/model.tflite"}
    assert read["reason"] == "Authorization: ***" and read["refused"] == "token=***"
    assert read["failed"] == 3


def test_a_child_s_words_are_masked_in_every_shape_and_at_every_depth():
    bearer = "Authorization: Bearer abcdef123456"
    read = envs.masked_messages(
        {
            "refused": [bearer, ("token=abc12345x", 2)],
            "reason": {bearer: {"why": [bearer]}},
            "graphs": {"int4": {"error": bearer, "path": "/u/token=abc12345x/a.onnx"}},
            "probe": {"folders": [{"error": [bearer]}]},
            "files": ["/u/token=abc12345x/model.tflite"],
        }
    )
    shown = json.dumps(read)
    assert "abcdef123456" not in shown, shown
    assert read["refused"] == ["Authorization: ***", ("token=***", 2)]
    assert read["graphs"]["int4"]["path"] == "/u/token=abc12345x/a.onnx"
    assert read["files"] == ["/u/token=abc12345x/model.tflite"]


@pytest.mark.parametrize(
    ("report", "shown"),
    [
        ({"refused": {"password": "s3cr3tVALUE9xyzQ"}}, {"password": "***"}),
        ({"refused": {"password": ["a", "b"]}}, {"password": "***"}),
        ({"refused": {"api_key": {"v": "s3cr3tVALUE9xyzQ"}}}, {"api_key": "***"}),
        ({"refused": {"max_tokens": 512, "token": None}}, {"max_tokens": 512, "token": None}),
        (
            {"refused": {"password=abc": "timeout", "password=def": "permission denied"}},
            {"password=***": "timeout", "password=*** (2)": "permission denied"},
        ),
    ],
)
def test_a_secret_s_name_as_a_key_hides_its_value(report, shown):
    assert envs.masked_messages(report)["refused"] == shown


def _nested(depth: int) -> dict[str, Any]:
    report: dict[str, Any] = {"reason": "token=abc12345x"}
    for _ in range(depth):
        report = {"reason": [report]}
    return report


def test_a_report_nested_past_the_limit_is_refused_not_a_traceback():
    envs.masked_messages(_nested(envs.REPORT_DEPTH // 3))
    with pytest.raises(envs.ReportTooDeep):
        envs.masked_messages(_nested(500))


def test_a_towers_report_nested_500_deep_is_refused_in_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _answers(json.dumps(_nested(500))))
    with pytest.raises(towers.TowersError, match="deeper than") as got:
        _drop(tmp_path)
    assert "\n" not in str(got.value) and "abc12345x" not in str(got.value)


def test_a_speech_tune_report_nested_500_deep_reads_as_no_report(toolchain, tmp_path):
    toolchain.returncode = stt_tune.REFUSED_EXIT
    toolchain.answer = lambda s, spec: _nested(500)
    shown = json.dumps(stt_run(tmp_path).as_dict())
    assert "abc12345x" not in shown


@pytest.mark.parametrize("field", ["refused", "not_written", "qat_not_written"])
def test_a_whisper_int4_cache_note_is_masked(field):
    # `stt_litert`'s cache notes, "<path>: <error>", nested in the ONNX report's `int4`.
    read = envs.masked_messages({"int4": {"cache": {field: "/c: OSError: token=abcdefgh1234"}}})
    assert read["int4"]["cache"][field] == "/c: OSError: token=***"


@pytest.mark.parametrize("folder", ["hf_downloads", "hf_checkpoints"])
def test_a_towers_rebuild_under_a_folder_named_like_a_token_is_published(
    tmp_path, monkeypatch, folder
):
    # `hf_downloads` read as a Hugging Face token: the rebuilt file's path was masked, and the
    # rebuild refused as having written nothing.
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports({}))
    under = tmp_path / folder
    under.mkdir()
    _drop(under)
    assert (under / "out.litertlm").exists()


@pytest.mark.parametrize(
    "parts",
    [
        [{"tower": "vision"}],
        [{**_PART, "bytes": True}],
        [{**_PART, "bytes": -1}],
        [{**_PART, "model_type": None}],
        ["vision"],
    ],
    ids=["no-bytes-or-type", "bytes-bool", "bytes-negative", "type-null", "not-an-object"],
)
@pytest.mark.parametrize("mode", ["drop", "add"])
def test_a_towers_section_without_its_size_or_type_publishes_nothing(
    tmp_path, monkeypatch, parts, mode
):
    fields = {"dropped": parts} if mode == "drop" else {**_COMPLETE_ADD, "added": parts}
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: True))
    monkeypatch.setattr(envs.StageEnv, "run", _reports(fields))
    with pytest.raises(towers.TowersError, match="'bytes' and 'model_type'"):
        _drop(tmp_path) if mode == "drop" else _add_rebuild(tmp_path)
    assert not (tmp_path / "out.litertlm").exists()


def test_no_stage_python_is_started_with_the_working_directory_on_its_path():
    # `-c` and `-m` put the working directory first on `sys.path`: `-P` keeps it off, in the
    # scripts litetune stages as much as in `StageEnv.run`.
    import re

    from litetune import vla_verify

    source = Path(towers.__file__).parent
    bare = re.compile(r"""sys\.executable,\s*["']-[cm]["']""")
    # The closed-loop script's text is part of a robot's float-reference key
    # (`closed_loop_script_sha256`): a `-P` there would change the key and orphan every saved
    # LIBERO reference. Its probe stays as it is.
    keyed = {("vla_verify.py", '            [sys.executable, "-c", code],')}
    found = [
        (path.name, line)
        for path in sorted(source.glob("*.py"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if bare.search(line)
    ]
    assert [hit for hit in found if hit not in keyed] == []
    assert sorted(set(found) & keyed) == sorted(keyed)
    assert all(line in vla_verify.CLOSED_LOOP_SCRIPT for _, line in keyed)


def test_a_vla_tune_records_its_training_command_without_the_interpreter_s_flags():
    from litetune import vla_tune

    script = inspect.getsource(vla_tune)
    assert '"-P", "-m", spec["train_module"]' in script
    assert 'result.update(stage="train", argv=list(policy_args))' in script


def test_a_language_tune_report_written_but_not_recorded_says_it_was_written(
    monkeypatch, tmp_path, capsys, caplog
):
    from litetune.checks import Check, CheckSet
    from litetune.tune import TuneResult

    def fake_run_tune(request, events=None):
        checks = CheckSet(name="train")
        checks.add(Check.passed("training run", "faked"))
        return TuneResult(request=request, checks=checks, run_id="r")

    def not_recorded(result, path=None):
        raise owned.ReportNotRecorded(
            Path(result.request.output_dir) / "tune.json",
            PermissionError(13, "Permission denied", str(tmp_path / ".litetune-staging-x")),
        )

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    monkeypatch.setattr(cli, "write_report", not_recorded)
    with caplog.at_level("INFO"):
        code = cli.main(
            [
                "tune",
                "--model",
                "m",
                "--data",
                str(tmp_path / "d.jsonl"),
                "--output-dir",
                str(tmp_path / "run"),
            ]
        )
    out, err = capsys.readouterr()
    assert code == COULD_NOT_CHECK
    assert "tune.json was written" in err and "could not be written" not in err
    assert "staging" not in out + err
    loud = [r for r in caplog.records if r.levelno >= 20]
    assert not any(r.exc_info for r in loud)


# --------------------------------------------------------------------------------------------
# What the int4 steps quote of a child's stderr is masked (#269's general text, GPTQ, ONNX)
# --------------------------------------------------------------------------------------------

_TOKEN_34 = "hf_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z"
_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/w/step.py", line 12, in main\n'
    "    load()\n"
    f"OSError: 401 for token={_TOKEN_34}\n"
)


class _FailingEnv:
    def __init__(self, stderr: str) -> None:
        self.stderr = stderr

    def run(self, argv, timeout=None, env=None):
        return subprocess.CompletedProcess(argv, 1, "", self.stderr)


@pytest.mark.parametrize("stderr", [_TRACEBACK, f"fetching with {_TOKEN_34} failed\n"])
def test_the_int4_steps_mask_the_line_they_quote(stderr):
    from litetune import int4_gptq

    for said in (int4_gptq._last_line(stderr), int4_gptq.failure_line(stderr)):
        assert _TOKEN_34[3:] not in said and "***" in said, said


def test_a_general_text_build_s_failure_is_masked(tmp_path):
    from litetune import general_text

    path, why = general_text._build(
        _FailingEnv(f"fetching with {_TOKEN_34} failed\n"), tmp_path, tmp_path / "rows"
    )
    assert path is None and _TOKEN_34[3:] not in why and "***" in why, why


def test_a_gptq_step_s_failure_and_its_stderr_tail_are_masked(tmp_path, caplog):
    from litetune import int4_gptq

    source = int4_gptq.CalibrationSource(None, None, "none")
    weights = int4_gptq._run(
        _FailingEnv(_TRACEBACK),
        tmp_path / "s.py",
        tmp_path / "spec.json",
        tmp_path / "result.json",
        tmp_path,
        source,
        None,
        None,
    )
    shown = json.dumps(weights.as_dict()) + caplog.text
    assert _TOKEN_34[3:] not in shown, shown
    assert "OSError: 401 for token=***" in shown


def test_an_int4_tuning_step_s_failure_and_its_stderr_tail_are_masked(tmp_path, caplog):
    from litetune import int4_gptq, int4_tune

    gptq = int4_gptq.unfinished("x", int4_gptq.CalibrationSource(None, None, "none"))
    weights = int4_tune._run(
        _FailingEnv(_TRACEBACK),
        tmp_path / "s.py",
        tmp_path / "spec.json",
        tmp_path / "result.json",
        tmp_path,
        gptq,
        None,
    )
    shown = json.dumps(weights.as_dict()) + caplog.text
    assert _TOKEN_34[3:] not in shown, shown
    assert "OSError: 401 for token=***" in shown


def test_a_later_token_name_on_the_line_is_read_after_one_without_a_value():
    said = envs._masked_values("token id 5, HF_TOKEN abcdEF12345678 tail")
    assert said == "token id 5, HF_TOKEN ***", said


def test_a_tower_types_read_masks_the_stderr_line_it_quotes(tmp_path):
    from litetune import tower_types

    artifact = tmp_path / "model.litertlm"
    artifact.write_bytes(b"x")
    said = tower_types.read(_FailingEnv(_TRACEBACK), artifact, "fp32", {})
    assert not said.passed and _TOKEN_34[3:] not in said.detail, said.detail
    assert "token=***" in said.detail


def test_a_tower_types_report_too_deep_for_json_reads_in_one_line(tmp_path):
    from litetune import tower_types

    class Deep:
        def run(self, argv, timeout=None, env=None):
            Path(argv[3]).write_text('{"a":' * 100_000 + "1" + "}" * 100_000, encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")

    artifact = tmp_path / "model.litertlm"
    artifact.write_bytes(b"x")
    said = tower_types.read(Deep(), artifact, "fp32", {})
    assert not said.passed and said.detail.startswith("the weight types could not be read")


@pytest.mark.parametrize(
    ("report", "shown"),
    [
        ({"password": 123456}, {"password": "***"}),
        ({"api_key": True}, {"api_key": "***"}),
        ({"secret": "2024"}, {"secret": "***"}),
        ({"max_tokens": 512, "pad_tokens": None}, {"max_tokens": 512, "pad_tokens": None}),
    ],
)
def test_only_a_token_key_keeps_a_count_or_a_constant(report, shown):
    assert envs.masked_messages({"refused": report})["refused"] == shown
    assert envs._masked_values("password=123456") == "password=***"


def test_a_token_count_after_a_spaced_equals_sign_is_kept():
    assert envs._masked_values("x token =1,details") == "x token =1,details"


@pytest.mark.parametrize("first", ["unheld", "held"])
def test_two_prepares_into_one_empty_folder_keep_the_first_record(tmp_path, monkeypatch, first):
    # One prepare without the lock (a read-only cache), one with it: whichever installs first
    # creates the record, and the other installs nothing.
    out = tmp_path / "p"
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    writable = tmp_path / "cache"

    def claim(held: bool) -> owned.OwnedFolder:
        cache = writable if held else blocker / "cache"
        monkeypatch.setenv("LITETUNE_CACHE_DIR", str(cache))
        folder = owned.OwnedFolder.claim(
            out, "litetune-prepare.json", files=("split.json", "rows.json")
        )
        owned.release_all()  # the other process does not share this one's hold
        return folder

    unheld, held = claim(False), claim(True)
    a, b = (unheld, held) if first == "unheld" else (held, unheld)
    (a.stage() / "split.json").write_text("a", encoding="utf-8")
    a.install(["split.json"])
    record = (out / "litetune-prepare.json").read_bytes()
    # B writes a file A did not, so only the record stands between them.
    (b.stage() / "rows.json").write_text("b", encoding="utf-8")
    with pytest.raises(owned.InstallError, match="another litetune run claimed"):
        b.install(["rows.json"])
    assert (out / "litetune-prepare.json").read_bytes() == record
    assert not (out / "rows.json").exists()


@pytest.mark.parametrize(
    "line",
    [
        "max_new_tokens=448; the clip /data/a.wav is longer",
        "tokens=448. The file /out/x.onnx was kept",
        "num_tokens: 12/30 kept; dropped rows are listed in rows.json",
        "num_tokens: 12/30. Next batch failed",
        "Token is required (`token=True`), but no token found. You need to be logged in",
        "max_tokens=448.",
        "eos_token: 2: the template ends there",
        "pad_token='0' kept",
    ],
)
def test_a_token_count_before_punctuation_keeps_its_line(line):
    assert envs._masked_values(line) == line


@pytest.mark.parametrize(
    "line",
    [
        "token=448.S3cretValue9xQ",
        "token=12:S3cretValue9xQ",
        "token=12/S3cretValue9xQ",
        "token=12/9S3cretValue9xQ",
        'token="2 S3cretValue9xQ"',
        'token="2\'S3cretValue9xQ"',
    ],
)
def test_a_count_run_into_a_value_is_still_masked(line):
    said = envs._masked_values(line)
    assert "S3cret" not in said, said


def test_a_locked_prepare_refuses_a_folder_an_unlocked_one_is_still_writing(tmp_path, monkeypatch):
    # A, without the lock, installed train.jsonl and goes on; B, with the lock, comes for the
    # same folder with another split; A then writes heldout.jsonl. B is refused, A's files stay.
    out = tmp_path / "p"
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    writable = tmp_path / "cache"
    names = ("train.jsonl", "heldout.jsonl")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    a = owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names)
    (a.stage() / "train.jsonl").write_text("a train", encoding="utf-8")
    a.install(["train.jsonl"])
    marks = set(owned._MARKS)
    owned.release_all()  # B, in its own process, does not know A's run
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(writable))
    with pytest.raises(owned.UnheldRecord, match="could not lock it.*Pass a new --output-dir"):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names)
    owned._MARKS.update(marks)  # back in A's process
    (a.stage() / "heldout.jsonl").write_text("a heldout", encoding="utf-8")
    a.install(["heldout.jsonl"])
    assert (out / "train.jsonl").read_text(encoding="utf-8") == "a train"
    assert (out / "heldout.jsonl").read_text(encoding="utf-8") == "a heldout"
    a.release()  # A ended: its record is accepted as any finished one
    assert "unheld" not in json.loads((out / "litetune-prepare.json").read_text("utf-8"))
    owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names).release()


@pytest.mark.parametrize("resume", [False, True], ids=["new", "resume"])
def test_a_locked_tune_refuses_a_folder_an_unlocked_one_has_not_ended(
    tmp_path, monkeypatch, resume
):
    out, done = tmp_path / "t", tmp_path / "done"
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    ended, why = owned.claim(done, ["tune.json"])
    assert ended is not None, why
    owned.write_marker(done, ended)
    owned.release(done, ended)
    owned.release_all()  # the first run goes on in its own process
    before = (out / owned.MARKER).read_bytes()
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    second, why = owned.claim(out, ["tune.json"], resume=resume)
    assert second is None and why is not None and "Pass a new --output-dir" in why, why
    assert (out / owned.MARKER).read_bytes() == before
    again, why = owned.claim(done, ["tune.json"], resume=True)
    assert again == ended, why


def test_a_refused_claim_leaves_the_mark_of_the_run_still_going(tmp_path, monkeypatch):
    # In the unlocked run's own process, a second claim of its folder is refused; giving that
    # claim back must not take the mark out while the run goes on.
    out = tmp_path / "t"
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    again, why = owned.claim(out, ["tune.json"])
    assert again is None, why
    assert json.loads((out / owned.MARKER).read_text(encoding="utf-8"))["unheld"] == first


def _blocked_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A cache folder the lock file cannot be made in; returns a writable one to switch to."""
    blocker = tmp_path / "cache-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker / "cache"))
    return tmp_path / "cache"


def _forget_this_process() -> None:
    """What this process knows of its runs dropped, as if they ran in another one."""
    owned._MARKS.clear()
    owned._MARKED.clear()


def test_a_prepare_that_lost_the_race_leaves_the_unlocked_one_s_mark(tmp_path, monkeypatch):
    # Both claim the empty folder before either writes: A without the lock, B with it. A's
    # record goes in first; B's install is refused, and B's end takes nothing of A's out.
    out = tmp_path / "p"
    writable = _blocked_cache(tmp_path, monkeypatch)
    names = ("split.json", "rows.json")
    a = owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names)
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(writable))
    b = owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names)
    (a.stage() / "split.json").write_text("a", encoding="utf-8")
    a.install(["split.json"])
    _forget_this_process()  # A goes on in its own process
    record = (out / "litetune-prepare.json").read_bytes()
    (b.stage() / "rows.json").write_text("b", encoding="utf-8")
    with pytest.raises(owned.InstallError):
        b.install(["rows.json"])
    b.release()
    assert (out / "litetune-prepare.json").read_bytes() == record
    with pytest.raises(owned.UnheldRecord, match="Pass a new --output-dir"):
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=names)


def test_another_run_s_marked_record_is_neither_rewritten_nor_emptied(tmp_path, monkeypatch):
    out = tmp_path / "t"
    _blocked_cache(tmp_path, monkeypatch)
    first, why = owned.claim(out, ["model"])
    assert first is not None, why
    owned.write_marker(out, first)
    _forget_this_process()
    before = (out / owned.MARKER).read_bytes()
    record = owned.read_record(out, ["model"])
    with pytest.raises(owned.ClaimedElsewhere, match="Pass a new --output-dir"):
        record.settle({}, replace_all=True)
    owned.record_outputs(out, ["model"], run_id="another-run")
    with pytest.raises(owned.OwnedPathError, match="another run's"):
        owned.remove_recorded(out, ["model"], ["model"], run_id="another-run")
    owned.release(out, "another-run")
    assert (out / owned.MARKER).read_bytes() == before


def test_a_killed_unlocked_run_s_folder_names_only_a_new_output_dir(tmp_path, monkeypatch):
    out = tmp_path / "t"
    _blocked_cache(tmp_path, monkeypatch)
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    _forget_this_process()  # killed
    again, why = owned.claim(out, ["tune.json"], resume=True)
    assert again is None and why is not None and "Pass a new --output-dir" in why, why
    assert "LITETUNE_CACHE_DIR" not in why


def test_an_interrupted_speech_prepare_without_the_lock_leaves_no_mark(tmp_path, monkeypatch):
    writable = _blocked_cache(tmp_path, monkeypatch)
    out = tmp_path / "prep"

    def interrupted(request, events, result):
        (result.folder.stage() / stt_prepare.SPLIT_NAME).write_text("{}", encoding="utf-8")
        result.folder.install([stt_prepare.SPLIT_NAME])
        raise KeyboardInterrupt

    monkeypatch.setattr(stt_prepare, "_run", interrupted)
    request = stt_prepare.SttPrepareRequest(
        data=_rows_file(tmp_path, _speech(tmp_path, 4)),
        output_dir=out,
        base_model="openai/whisper-tiny",
    )
    with pytest.raises(KeyboardInterrupt):
        stt_prepare.run_stt_prepare(request)
    _forget_this_process()
    record = json.loads((out / stt_prepare.OWNER_MARKER).read_text(encoding="utf-8"))
    assert "unheld" not in record
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(writable))
    stt_prepare.claim_output_dir(out).release()


def test_a_run_s_end_takes_out_only_its_own_mark(tmp_path, monkeypatch):
    out = tmp_path / "t"
    _blocked_cache(tmp_path, monkeypatch)
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)
    # The marker now names another run without the lock: this run's end leaves it.
    marker = out / owned.MARKER
    other = json.loads(marker.read_text(encoding="utf-8"))
    other.update(run_id="b-run", unheld="b-run")
    marker.write_text(json.dumps(other), encoding="utf-8")
    before = marker.read_bytes()
    owned.release(out, first)
    assert marker.read_bytes() == before


def test_a_killed_unlocked_prepare_s_folder_names_only_a_new_output_dir(tmp_path, monkeypatch):
    out = tmp_path / "p"
    _blocked_cache(tmp_path, monkeypatch)
    a = owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
    (a.stage() / "split.json").write_text("a", encoding="utf-8")
    a.install(["split.json"])
    _forget_this_process()  # killed
    with pytest.raises(owned.UnheldRecord) as refused:
        owned.OwnedFolder.claim(out, "litetune-prepare.json", files=("split.json",))
    assert "Pass a new --output-dir" in str(refused.value)
    assert "LITETUNE_CACHE_DIR" not in str(refused.value)


def test_a_claim_gives_back_only_the_lock_it_took(tmp_path):
    # A holds the folder; B, in the same process, is refused it, and then a second folder
    # claim of the same process ends: A still holds the lock.
    out = tmp_path / "t"
    first, why = owned.claim(out, ["model"])
    assert first is not None, why
    owned.write_marker(out, first)
    (out / "model").mkdir()
    (out / "model" / "x.bin").write_bytes(b"not recorded")
    second, why = owned.claim(out, ["model"])
    assert second is None, why
    assert owned._lock_key(out) in owned._HELD
    p = tmp_path / "p"
    a = owned.OwnedFolder.claim(p, "litetune-prepare.json", files=("split.json",))
    b = owned.OwnedFolder.claim(p, "litetune-prepare.json", files=("split.json",))
    b.release()
    assert owned._lock_key(p) in owned._HELD
    a.release()
    assert owned._lock_key(p) not in owned._HELD


def test_a_guarded_claim_that_is_refused_gives_the_folder_back(tmp_path):
    out = tmp_path / "p"
    out.mkdir()
    (out / "litetune-prepare.json").write_text(
        json.dumps({"schema": owned.SCHEMA, "files": {}}), encoding="utf-8"
    )
    (out / "split.json").write_text("not this stage's", encoding="utf-8")
    with pytest.raises(owned.NotOurs):
        owned.OwnedFolder.claim(
            out, "litetune-prepare.json", files=("split.json",), guarded=("split.json",)
        )
    assert owned._lock_key(out) not in owned._HELD


def test_a_mark_that_could_not_be_taken_out_is_no_longer_this_process_s(tmp_path, monkeypatch):
    out = tmp_path / "t"
    _blocked_cache(tmp_path, monkeypatch)
    first, why = owned.claim(out, ["tune.json"])
    assert first is not None, why
    owned.write_marker(out, first)

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(owned, "write_owned", full)
        owned.release(out, first)
    again, why = owned.claim(out, ["tune.json"], resume=True)
    assert again is None and why is not None and "could not lock it" in why, why


def test_a_tune_whose_report_is_not_written_still_gives_its_folder_back(tmp_path, monkeypatch):
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    out = tmp_path / "run"

    def fake_run_tune(request: Any, events: Any = None) -> TuneResult:
        run_id, why = owned.claim(request.output_dir, ["tune.json"])
        assert run_id is not None, why
        result = TuneResult(request=request, checks=CheckSet(name="train"))
        result.run_id = run_id
        return result

    def unwritable(result: Any) -> Path:
        raise ValueError("not a number the report can hold")

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    monkeypatch.setattr(cli, "write_report", unwritable)
    cli.main(
        ["tune", "--model", "m", "--data", str(tmp_path / "d.jsonl"), "--output-dir", str(out)]
    )
    assert owned._lock_key(out) not in owned._HELD


def test_a_refused_folder_claim_leaves_the_lock_of_the_claim_that_holds_it(tmp_path):
    p = tmp_path / "p"
    a = owned.OwnedFolder.claim(p, "litetune-prepare.json", files=("split.json",))
    p.mkdir(exist_ok=True)
    (p / "someone-else.txt").write_text("x", encoding="utf-8")
    with pytest.raises(owned.RecordRefused):
        owned.OwnedFolder.claim(p, "litetune-prepare.json", files=("split.json",))
    assert owned._lock_key(p) in owned._HELD
    a.release()


# --- a stage that fails before it starts leaves the earlier report alone -------------------------


class _StartFails(EventStream):
    """An event stream whose first event, the stage's start, raises."""

    def __init__(self) -> None:
        super().__init__(echo_json=False)

    def stage_started(self, stage: str, **data: Any) -> None:
        raise RuntimeError("the event stream is gone")


def _start_fails_over(out: Path, run: Callable[[EventStream], object], report: str) -> None:
    before = (out / report).read_bytes()
    with pytest.raises(RuntimeError, match="the event stream is gone"):
        run(_StartFails())
    assert (out / report).read_bytes() == before
    assert owned._lock_key(out) not in owned._HELD


def test_a_whisper_convert_that_fails_to_start_keeps_the_earlier_report(toolchain, tmp_path):
    toolchain.answer = test_stt.exported()
    request = stt_litert.SttConvertRequest(
        model="openai/whisper-tiny", output_dir=tmp_path / "lit", recipes=("fp32",)
    )
    assert stt_litert.run_stt_convert(request).outcome is Outcome.PASSED
    _start_fails_over(
        tmp_path / "lit", lambda ev: stt_litert.run_stt_convert(request, ev), "convert.json"
    )


def test_a_whisper_onnx_convert_that_fails_to_start_keeps_the_earlier_report(toolchain, tmp_path):
    toolchain.answer = test_stt.built()
    request = stt_onnx.SttOnnxRequest(
        model="openai/whisper-tiny", output_dir=tmp_path / "onnx", providers=("cpu",)
    )
    assert stt_onnx.run_stt_onnx(request).outcome is Outcome.PASSED
    _start_fails_over(
        tmp_path / "onnx", lambda ev: stt_onnx.run_stt_onnx(request, ev), "convert.json"
    )


def test_a_whisper_tune_that_fails_to_start_keeps_the_earlier_report(toolchain, tmp_path):
    toolchain.answer = test_stt.trained
    assert test_stt.tune(tmp_path).outcome is Outcome.PASSED
    request = stt_tune.SttTuneRequest(
        data=tmp_path / "prep" / "split.json", output_dir=tmp_path / "tune"
    )
    _start_fails_over(tmp_path / "tune", lambda ev: stt_tune.run_stt_tune(request, ev), "tune.json")


def test_a_prepare_that_fails_to_start_keeps_the_earlier_report(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in test_prepare.rows(40)))
    request = prepare_mod.PrepareRequest(
        data=data,
        context_length=128,
        tokens=test_prepare.FakeTokenCounter(),
        output_dir=tmp_path / "prepared",
    )
    assert prepare_mod.prepare(request).outcome is Outcome.PASSED
    _start_fails_over(
        tmp_path / "prepared", lambda ev: prepare_mod.prepare(request, ev), "prepare.json"
    )


@pytest.mark.parametrize("stage", ["whisper", "robot"])
def test_a_prepare_that_starts_before_its_claim_touches_no_folder(stage, tmp_path):
    out = tmp_path / "p"

    def run(events: EventStream) -> object:
        if stage == "whisper":
            return stt_prepare.run_stt_prepare(
                stt_prepare.SttPrepareRequest(
                    data=test_stt.write_rows(tmp_path, 4),
                    output_dir=out,
                    base_model="openai/whisper-tiny",
                ),
                events,
            )
        return vla_prepare.run_vla_prepare(
            vla_prepare.VlaPrepareRequest(data="lerobot/pusht", output_dir=out), events
        )

    with pytest.raises(RuntimeError, match="the event stream is gone"):
        run(_StartFails())
    assert not out.exists()
