"""`convert onnx` (`litetune.onnx_convert`), driven against a stand-in for
`StageEnv.run` (`FakeRun`) that writes what onnxruntime-genai's model builder writes -- the
genai_config.json with a `search` block, the graph, and the tokenizer files the builder re-saves
through `AutoTokenizer.save_pretrained`, which kept a tuned checkpoint's absolute `vocab_file`
(2026-12-06) -- and answers the probe script. The probe script itself runs for real against a
fake `onnxruntime_genai` and `transformers` in `test_the_probe_script_*`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned

from litetune import cli, envs, onnx_convert
from litetune.checks import Outcome
from litetune.onnx_convert import (
    BUILDER_MODULE,
    DEFAULT_TIMEOUT_S,
    GENAI_CONFIG,
    GREEDY_SEARCH,
    ONNX_SCHEMA,
    PATH_LEFT_OUT,
    PROBE_SCRIPT_NAME,
    REPORT_NAME,
    FolderDigest,
    OnnxConvertError,
    OnnxExportRequest,
    OnnxFolderReport,
    folder_digests,
    onnx_folder,
    onnx_subfolders,
    probe_verdict,
    run_onnx_export,
    sampling_limitation,
    scrub_vocab_file,
    settings_not_applied,
)

GEMMA = "google/gemma-3-270m-it"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
GEMMA_CONFIG = {"model_type": "gemma3_text", "hidden_size": 640, "num_hidden_layers": 18}
QWEN_CONFIG = {"model_type": "qwen2", "hidden_size": 896, "num_hidden_layers": 24}

GEMMA_SEARCH = {
    "do_sample": True,
    "early_stopping": True,
    "max_length": 32768,
    "num_beams": 1,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 64,
    "top_p": 0.95,
}


def _checkpoint(
    tmp_path: Path,
    record: dict[str, Any] | None = None,
    name: str = "model",
    config: dict[str, Any] | None = None,
) -> Path:
    """A tuned checkpoint as `tune` leaves it: config, litetune.json, a generation config, and a
    tokenizer_config.json naming its tokenizer.model by absolute path."""
    model = tmp_path / name
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps(config or GEMMA_CONFIG), encoding="utf-8")
    (model / "generation_config.json").write_text(
        json.dumps({"top_k": 64, "top_p": 0.95}), encoding="utf-8"
    )
    if record is not None:
        (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {"bos_token": "<bos>", "vocab_file": str((model / "tokenizer.model").absolute())}
        ),
        encoding="utf-8",
    )
    return model


def _record(**extra: Any) -> dict[str, Any]:
    return {"base_model": GEMMA, "prompt_mode": "runtime_rendered", "decision": None, **extra}


OK_PROBE = {
    "ok": True,
    "versions": {"onnxruntime-genai": "0.20.0"},
    "same_text": True,
    "same_ids": True,
    "og_ids": [2, 105, 7],
    "hf_ids": [2, 105, 7],
}


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run`: the builder, the probe and pip."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    builder_returncode: int = 0
    builder_raises: BaseException | None = None
    builder_writes_nothing: bool = False
    # Text written into genai_config.json's model block, to plant a path.
    builder_extra: str = ""
    probe_answer: Any = None
    probe_writes: bool = True
    probe_returncode: int = 0
    search: dict[str, Any] = field(default_factory=lambda: dict(GEMMA_SEARCH))
    on_build: Callable[[Path], None] | None = None

    def __call__(
        self, args, timeout: int = 3600, env=None, **kwargs
    ) -> subprocess.CompletedProcess:
        self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
        if args[0] == "pip":
            return subprocess.CompletedProcess(args, 0, "onnxruntime-genai==0.20.0\n", "")
        if args[:3] == ["python", "-m", BUILDER_MODULE]:
            return self._build(args)
        if args[0] == "python" and Path(args[1]).name == PROBE_SCRIPT_NAME:
            return self._probe(args)
        raise AssertionError(args)

    def _build(self, args) -> subprocess.CompletedProcess:
        if self.builder_raises is not None:
            raise self.builder_raises
        flags = dict(zip(args[3::2], args[4::2], strict=True))
        out = Path(flags["-o"])
        if not self.builder_writes_nothing:
            out.mkdir(parents=True)
            config: dict[str, Any] = {
                "model": {"eos_token_id": [1, 106], "type": "gemma3_text"},
                "search": self.search,
            }
            if self.builder_extra:
                config["model"]["note"] = self.builder_extra
            (out / GENAI_CONFIG).write_text(json.dumps(config, indent=4), encoding="utf-8")
            (out / "model.onnx").write_bytes(b"graph" * 100)
            (out / "model.onnx.data").write_bytes(b"\x01" * 4096)
            (out / "tokenizer.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            # The builder re-saves the tokenizer (`save_pretrained`): a new file, the source's
            # keys kept, `vocab_file` among them, and model_max_length set to the context.
            source = json.loads(
                (Path(flags["-i"]) / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            saved = {**source, "model_max_length": 32768}
            (out / "tokenizer_config.json").write_text(
                json.dumps(saved, indent=2), encoding="utf-8"
            )
            if self.on_build is not None:
                self.on_build(out)
        return subprocess.CompletedProcess(args, self.builder_returncode, "", "builder said no")

    def _probe(self, args) -> subprocess.CompletedProcess:
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        answer = OK_PROBE if self.probe_answer is None else self.probe_answer
        if self.probe_writes and self.probe_returncode >= 0:
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.probe_returncode, "", "")

    @property
    def builds(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["argv"][:3] == ["python", "-m", BUILDER_MODULE]]

    @property
    def probes(self) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls
            if c["argv"][0] == "python" and Path(c["argv"][1]).name == PROBE_SCRIPT_NAME
        ]


@pytest.fixture(autouse=True)
def _home_elsewhere(monkeypatch):
    """The home folder is a needle (`local_paths`); the suite's temporary folders may sit under
    the real one, which would catch every planted path and hide which needle did."""
    monkeypatch.setenv("HOME", "/litetune-test-home")
    monkeypatch.setenv("USERPROFILE", "/litetune-test-home")


@pytest.fixture
def provisions(monkeypatch, tmp_path) -> list[str]:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    done: list[str] = []

    def provision(self, events=None, force: bool = False) -> Path:
        done.append(self.name)
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    return done


@pytest.fixture
def run(monkeypatch, provisions) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _request(model: Path | str, tmp_path: Path, **kw: Any) -> OnnxExportRequest:
    return OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=kw.pop("recipes", ("fp32",)), **kw
    )


def _every(result) -> list:
    return [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]


def _checks(result) -> dict[str, str]:
    return {c.name: c.outcome.value for c in _every(result)}


def _last(result) -> str:
    return _every(result)[-1].detail


def _report(tmp_path: Path, recipe: str = "fp32", out: str = "out") -> tuple[dict[str, Any], str]:
    text = (tmp_path / out / recipe / REPORT_NAME).read_text(encoding="utf-8")
    return json.loads(text), text


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipes, said",
    [((), "needs --recipe"), (("int4",), "0.2583"), (("dynamic_wi8_afp32",), "not one of them")],
)
def test_a_recipe_it_does_not_build_is_refused_before_anything(tmp_path, recipes, said):
    with pytest.raises(OnnxConvertError, match=said):
        OnnxExportRequest(model="m", output_dir=tmp_path, recipes=recipes)


@pytest.mark.parametrize("timeout", [0, -5])
def test_a_timeout_that_is_not_positive_is_refused(tmp_path, timeout):
    with pytest.raises(OnnxConvertError, match="positive"):
        OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",), timeout_s=timeout)


def test_a_repeated_recipe_is_built_once_and_only_asked_recipes_have_a_folder(tmp_path):
    request = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32", "fp32", "int8"))
    assert request.recipes == ("fp32", "int8")
    assert request.dir_for("int8") == tmp_path / "int8"
    one = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",))
    with pytest.raises(AssertionError):
        one.dir_for("int8")


def test_the_refusal_is_a_refusal_the_cli_reports():
    assert issubclass(OnnxConvertError, cli.REFUSALS)


# ---------------------------------------------------------------------------
# A run that publishes
# ---------------------------------------------------------------------------


def test_each_recipe_is_built_scrubbed_and_published_with_its_report(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8"), timeout_s=77))

    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.family == "gemma-3-text"
    precisions = []
    for build in run.builds:
        flags = dict(zip(build["argv"][3::2], build["argv"][4::2], strict=True))
        precisions.append(flags["-p"])
        assert flags["-i"] == str(model.absolute()) and flags["-e"] == "cpu"
        assert build["env"] == {"HF_HUB_OFFLINE": "1"} and build["timeout"] == 77
    assert sorted(precisions) == ["fp32", "int8"]
    assert len(run.probes) == 2 and all(p["env"] == {"HF_HUB_OFFLINE": "1"} for p in run.probes)
    for recipe in ("fp32", "int8"):
        folder = tmp_path / "out" / recipe
        report, text = _report(tmp_path, recipe)
        assert report["schema"] == ONNX_SCHEMA and report["recipe"] == recipe
        assert report["verified"] is False and report["outcome"] == "passed"
        argv = report["builder"]["argv"]
        assert dict(zip(argv[3::2], argv[4::2], strict=True)) == {
            "-i": "<checkpoint>",
            "-o": f"<output>/{recipe}",
            "-p": recipe,
            "-e": "cpu",
            "-c": "<cache>",
        }
        assert str(tmp_path) not in text
        tokenizer_config = json.loads(
            (folder / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        assert "vocab_file" not in tokenizer_config and tokenizer_config["bos_token"] == "<bos>"
        assert report["scrubbed"] == {"tokenizer_config.json": ["vocab_file"]}
        assert report["files"] == folder_digests(folder)[0].as_dict()
        assert REPORT_NAME not in report["files"]
        assert report["shipped_bytes"] == sum(f["bytes"] for f in report["files"].values())
        assert (
            json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))["search"]
            == GEMMA_SEARCH
        )
        assert report["sampling_defaults"] == GEMMA_SEARCH
        assert report["settings_not_applied"] == {"do_sample": True, "top_k": 64, "top_p": 0.95}
        assert any("do_sample=true" in t for t in report["limitations"])
        assert any("second <bos>" in t for t in report["limitations"])
        # The publish check is recorded where it can be: in the run's own report.
        names = [c["name"] for c in report["checks"]]
        assert f"onnx folder {recipe}" in names and f"onnx publish {recipe}" not in names
        assert "publish check" in report["checks_note"]
        parsed, problem = OnnxFolderReport.parse(report)
        assert problem is None and parsed is not None and parsed.as_dict() == report
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["fp32", "int8"]
    assert [e.recipe for e in result.exports] == ["fp32", "int8"]
    assert all(e.published and not e.verified for e in result.exports)
    assert _checks(result)["onnx publish int8"] == "passed"


def test_a_qwen_folder_carries_no_gemma_note(run, tmp_path):
    model = _checkpoint(tmp_path, _record(base_model=QWEN), config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, _ = _report(tmp_path)
    assert report["family"] == "qwen-2.5"
    assert not any("second <bos>" in t for t in report["limitations"])


def test_where_the_search_block_differs_from_the_generation_config_is_named(run, tmp_path):
    run.search = {**GEMMA_SEARCH, "do_sample": False, "num_beams": 4, "repetition_penalty": 1.0}
    model = _checkpoint(tmp_path, _record())
    (model / "generation_config.json").write_text(
        json.dumps({"repetition_penalty": 1.1}), encoding="utf-8"
    )
    run_onnx_export(_request(model, tmp_path))
    report, _ = _report(tmp_path)
    assert report["generation_config_differences"] == {
        "repetition_penalty": {"folder": 1.0, "checkpoint": 1.1}
    }
    assert report["settings_not_applied"] == {"num_beams": 4, "top_k": 64, "top_p": 0.95}
    said = " ".join(report["limitations"])
    assert "num_beams=4" in said and "repetition_penalty 1.0 (the checkpoint's" in said


def test_the_published_folder_is_recognised_and_its_report_matched(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    run_onnx_export(_request(model, tmp_path))
    folder = onnx_folder(tmp_path / "out" / "fp32")
    assert folder is not None and folder.convert_json_matches
    assert folder.family == "gemma-3-text" and folder.recipe == "fp32"
    assert onnx_subfolders(tmp_path / "out") == ["fp32"]
    (tmp_path / "out" / "fp32" / "model.onnx.data").write_bytes(b"\x02" * 4096)
    changed = onnx_folder(tmp_path / "out" / "fp32")
    assert changed is not None and not changed.convert_json_matches
    assert changed.family is None and changed.recipe is None
    assert "does not describe the files" in (changed.report_problem or "")
    (tmp_path / "out" / "fp32" / REPORT_NAME).unlink()
    bare = onnx_folder(tmp_path / "out" / "fp32")
    assert bare is not None and bare.report is None
    assert "no convert.json" in (bare.report_problem or "")
    assert onnx_folder(tmp_path / "out") is None
    assert onnx_folder(model) is None


@pytest.mark.parametrize(
    "edit, said",
    [
        (lambda r: {**r, "schema": "other/1"}, "not one `convert onnx` wrote"),
        (lambda r: {**r, "recipe": "int4"}, "names recipe 'int4'"),
        (lambda r: {**r, "family": "minicpm5"}, "names family 'minicpm5'"),
        (lambda r: {**r, "files": {"a": {"bytes": -1, "sha256": "x"}}}, "no readable file"),
    ],
)
def test_a_report_this_module_did_not_write_is_not_taken(run, tmp_path, edit, said):
    model = _checkpoint(tmp_path, _record())
    run_onnx_export(_request(model, tmp_path))
    path = tmp_path / "out" / "fp32" / REPORT_NAME
    path.write_text(json.dumps(edit(json.loads(path.read_text(encoding="utf-8")))))
    folder = onnx_folder(tmp_path / "out" / "fp32")
    assert folder is not None and folder.report is None and said in (folder.report_problem or "")


def test_an_unreadable_report_is_named(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")
    (folder / REPORT_NAME).write_text("{not json", encoding="utf-8")
    found = onnx_folder(folder)
    assert found is not None and "cannot be read" in (found.report_problem or "")


def test_a_folder_whose_files_cannot_be_read_is_still_recognised(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")

    def unreadable(path, needles=()):
        raise PermissionError("denied")

    monkeypatch.setattr(onnx_convert, "folder_digests", unreadable)
    found = onnx_folder(folder)
    assert found is not None and not found.convert_json_matches and found.files is None
    assert "could not be read" in (found.report_problem or "")


# ---------------------------------------------------------------------------
# No local path in what is published
# ---------------------------------------------------------------------------


def test_a_checkpoint_named_only_by_its_path_publishes_under_its_basename(run, tmp_path):
    model = _checkpoint(tmp_path, None, name="Qwen2.5-0.5B-Instruct", config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["identity"] == "Qwen2.5-0.5B-Instruct"
    assert report["request"]["model"] == "Qwen2.5-0.5B-Instruct"
    assert str(tmp_path) not in text


def test_a_relative_model_path_is_a_basename_in_the_report_and_a_needle(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _checkpoint(tmp_path / "ckpts" / "secret", None, "Qwen2.5-0.5B-Instruct", QWEN_CONFIG)
    relative = "ckpts/secret/Qwen2.5-0.5B-Instruct"
    result = run_onnx_export(_request(relative, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    _, text = _report(tmp_path)
    assert "ckpts/secret" not in text
    run.builder_extra = relative
    again = run_onnx_export(
        OnnxExportRequest(model=relative, output_dir=tmp_path / "again", recipes=("fp32",))
    )
    assert _checks(again)["onnx folder fp32"] == "failed"


def test_a_base_model_given_as_a_local_path_is_a_basename_and_a_needle(run, tmp_path):
    model = _checkpoint(tmp_path, None, config=QWEN_CONFIG)
    base = _checkpoint(tmp_path, None, name="Qwen2.5-0.5B-Instruct", config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, base_model=str(base.absolute())))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["request"]["base_model"] == "Qwen2.5-0.5B-Instruct"
    assert report["identity"] == "Qwen2.5-0.5B-Instruct"
    assert str(base) not in text
    run.builder_extra = str(base.absolute())
    again = run_onnx_export(
        OnnxExportRequest(
            model=str(model),
            output_dir=tmp_path / "again",
            recipes=("fp32",),
            base_model=str(base.absolute()),
        )
    )
    assert _checks(again)["onnx folder fp32"] == "failed"


def test_a_recorded_base_model_that_is_a_local_path_is_a_basename_and_a_needle(run, tmp_path):
    base = _checkpoint(tmp_path, None, name="gemma-3-270m-it")
    model = _checkpoint(tmp_path, _record(base_model=str(base.absolute())))
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["identity"] == "gemma-3-270m-it" and str(base) not in text
    run.builder_extra = f"see {base.absolute()}"
    again = run_onnx_export(
        OnnxExportRequest(model=str(model), output_dir=tmp_path / "again", recipes=("fp32",))
    )
    assert _checks(again)["onnx folder fp32"] == "failed"


def test_the_home_folder_is_a_needle(run, tmp_path):
    run.builder_extra = f"{Path.home()}/somewhere"
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx folder fp32"] == "failed"


def test_the_staging_folder_is_a_needle(run, tmp_path):
    run.on_build = lambda out: (out / "note.txt").write_text(
        str(out.parent / "cache"), encoding="utf-8"
    )
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx folder fp32"] == "failed"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_note_naming_a_local_path_never_reaches_the_folder(run, tmp_path):
    # A litetune.json without base_model, named by --base-model: the note names the sidecar.
    model = _checkpoint(tmp_path, {"prompt_mode": "runtime_rendered"})
    result = run_onnx_export(_request(model, tmp_path, base_model=GEMMA))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert any(str(model) in t for t in result.limitations)
    report, text = _report(tmp_path)
    assert str(tmp_path) not in text
    assert PATH_LEFT_OUT in report["limitations"]


def test_the_publish_guard_stops_a_report_that_names_a_local_path(run, tmp_path, monkeypatch):
    real = onnx_convert._folder_report

    def leaky(*args, **kwargs):
        report = real(*args, **kwargs)
        return OnnxFolderReport(**{**report.__dict__, "identity": str(tmp_path / "model")})

    monkeypatch.setattr(onnx_convert, "_folder_report", leaky)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []


# ---------------------------------------------------------------------------
# Refusals: could not check, nothing run
# ---------------------------------------------------------------------------


def _refused(run: FakeRun, result, said: str) -> None:
    assert result.outcome is Outcome.UNCHECKED
    assert said in result.checks.checks[-1].detail, result.checks.checks[-1].detail
    assert run.builds == []
    assert result.not_attempted == result.request.recipes


def test_a_hub_id_is_refused(run, tmp_path):
    result = run_onnx_export(OnnxExportRequest(model=GEMMA, output_dir=tmp_path, recipes=("fp32",)))
    _refused(run, result, "local checkpoint directory")


@pytest.mark.parametrize(
    "record, said",
    [
        (_record(decision={"labels": ["a"]}), "records a decision"),
        (_record(direction="embedding"), "embedding one"),
        (_record(delivery="adapter"), "delivered an adapter"),
        (_record(declarations_sha256="sha256:ab"), "records tool declarations"),
        (_record(prompt_mode="prerendered"), "'prerendered' prompts"),
    ],
)
def test_a_checkpoint_this_folder_would_not_serve_as_trained_is_refused(
    run, provisions, tmp_path, record, said
):
    model = _checkpoint(tmp_path, record)
    _refused(run, run_onnx_export(_request(model, tmp_path)), said)
    assert provisions == []


def test_a_lora_adapter_directory_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (model / "adapter_config.json").write_text("{}", encoding="utf-8")
    _refused(run, run_onnx_export(_request(model, tmp_path)), "LoRA adapter")


@pytest.mark.parametrize(
    "base, said",
    [
        ("openbmb/MiniCPM5-1B", "Invalid regex"),
        ("google/functiongemma-270m-it", "Trying to access property 'name' on null!"),
        ("Qwen/Qwen3.5-0.8B", "empty <think> block"),
        ("google/gemma-4-E2B-it", "gemma-4-26B-A4B"),
        ("org/some-llama", "no rule of litetune's names this checkpoint's family"),
        ("google/gemma-3-4b-it", "this size is not one litetune's rules claim"),
        ("google/gemma-3-27b-it", "this size is not one litetune's rules claim"),
        ("Qwen/Qwen3-4B", "this size is not one litetune's rules claim"),
        ("Qwen/Qwen2.5-7B-Instruct", "this size is not one litetune's rules claim"),
    ],
)
def test_what_the_scope_does_not_hold_is_refused_with_its_reason(run, tmp_path, base, said):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path, base_model=base)), said)


def test_a_size_the_onnx_table_does_not_hold_is_refused_even_where_a_rule_names_it(
    run, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        onnx_convert, "SIZES", tuple(s for s in onnx_convert.SIZES if s.name != "gemma-3-270m")
    )
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    _refused(run, result, "this size is not one litetune's rules claim")


def test_an_unnamed_gemma3_text_checkpoint_is_refused_until_named(run, tmp_path):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path)), "pass --base-model")


def test_base_model_cannot_relabel_a_checkpoint_that_says_what_it_is(run, tmp_path):
    config = {"model_type": "qwen3_5", "hidden_size": 1024, "num_hidden_layers": 24}
    model = _checkpoint(tmp_path, None, config=config)
    result = run_onnx_export(_request(model, tmp_path, base_model="Qwen/Qwen3-0.6B"))
    _refused(run, result, "the checkpoint itself is qwen-3.5")


def test_a_checkpoint_whose_config_is_not_the_named_size_is_refused(run, tmp_path):
    config = {"model_type": "gemma3_text", "hidden_size": 2560, "num_hidden_layers": 34}
    model = _checkpoint(tmp_path, None, config=config)
    result = run_onnx_export(_request(model, tmp_path, base_model=GEMMA))
    _refused(run, result, "it is not that model")


def test_a_base_model_of_another_family_than_the_record_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, base_model="Qwen/Qwen3-0.6B"))
    _refused(run, result, "different families")


def test_an_existing_folder_is_not_written_over(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (tmp_path / "out" / "int8").mkdir(parents=True)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    _refused(run, result, "already exists")
    assert not (tmp_path / "out" / "fp32").exists()


def test_a_folder_that_appears_during_the_build_is_left_alone(run, tmp_path):
    run.on_build = lambda out: (tmp_path / "out" / "fp32").mkdir()
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish fp32"] == "could_not_check"
    assert list((tmp_path / "out" / "fp32").iterdir()) == []


def test_a_platform_on_the_refused_list_is_refused(run, tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "REFUSED_PLATFORMS", frozenset({sys.platform}))
    _refused(run, run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path)), "not su")


def test_the_refused_platforms_start_empty():
    assert onnx_convert.REFUSED_PLATFORMS == frozenset()
    assert onnx_convert.host_refusal("win32") is None


def test_without_provisioning_an_environment_that_is_not_there_is_could_not_check(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, auto_provision=False))
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[onnx_convert.ENV_CHECK] == "could_not_check"
    assert "is not provisioned at" in result.checks.checks[-1].detail
    assert fake.calls == []


def test_a_provisioning_that_raises_is_could_not_check(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)

    def provision(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("no network")

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)[onnx_convert.ENV_CHECK] == "could_not_check"
    assert "no network" in result.checks.checks[-1].detail
    assert fake.builds == []


def test_an_output_folder_that_cannot_be_made_is_could_not_check(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    result = run_onnx_export(
        OnnxExportRequest(model=str(model), output_dir=blocker / "out", recipes=("fp32",))
    )
    assert _checks(result)[onnx_convert.OUTPUT_CHECK] == "could_not_check"
    assert run.builds == [] and result.not_attempted == ("fp32",)


# ---------------------------------------------------------------------------
# A build or probe that does not finish, or fails
# ---------------------------------------------------------------------------


def test_a_builder_that_exits_1_fails_the_recipe_and_publishes_nothing(run, tmp_path):
    run.builder_returncode = 1
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _checks(result)["onnx build fp32"] == "failed"
    assert "builder said no" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []
    assert result.exports[0].outcome is Outcome.FAILED and not result.exports[0].published


def test_a_builder_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.builder_returncode = -9
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx build fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_builder_that_runs_out_of_time_is_could_not_check(run, tmp_path):
    run.builder_raises = subprocess.TimeoutExpired("builder", 5)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path, timeout_s=5))
    assert _checks(result)["onnx build fp32"] == "could_not_check"
    assert "within 5s" in _last(result)


def test_a_builder_that_writes_no_folder_fails(run, tmp_path):
    run.builder_writes_nothing = True
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx build fp32"] == "failed"
    assert "wrote no genai_config.json" in _last(result)


def test_one_failed_recipe_does_not_stop_the_next(run, tmp_path):
    calls = {"n": 0}

    def fail_first(out: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            (out / "model.onnx").unlink()

    run.on_build = fail_first
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    assert _checks(result)["onnx build fp32"] == "failed"
    assert _checks(result)["onnx publish int8"] == "passed"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["int8"]
    assert [e.outcome for e in result.exports] == [Outcome.FAILED, Outcome.PASSED]


def test_an_unexpected_fault_in_one_recipe_keeps_the_other_published(run, tmp_path, monkeypatch):
    real = onnx_convert._probe

    def flaky(request, export, events, staging):
        if export.recipe == "int8":
            raise RuntimeError("something nobody expected")
        return real(request, export, events, staging)

    monkeypatch.setattr(onnx_convert, "_probe", flaky)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    assert _checks(result)["onnx publish fp32"] == "passed"
    assert _checks(result)["onnx folder int8"] == "could_not_check"
    assert "nothing published" in _last(result)
    assert (tmp_path / "out" / "fp32" / REPORT_NAME).is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["fp32"]


@pytest.mark.parametrize(
    "answer, outcome, said",
    [
        ({"ok": False, "phase": "og_load", "reason": "Invalid regex"}, "failed", "Invalid regex"),
        ({"ok": False, "phase": "og_render", "reason": "template"}, "failed", "og_render"),
        ({"ok": False, "phase": "import", "reason": "No module"}, "could_not_check", "import"),
        (
            {"ok": False, "phase": "hf_tokenizer", "reason": "gated"},
            "could_not_check",
            "hf_tokenizer",
        ),
        ({**OK_PROBE, "same_text": False}, "failed", "text identical: False, ids identical: True"),
        ({**OK_PROBE, "same_ids": False}, "failed", "ids identical: False"),
        ({**OK_PROBE, "same_ids": "yes"}, "could_not_check", "does not say what it compared"),
        ({**OK_PROBE, "og_ids": ["2"]}, "could_not_check", "does not say what it compared"),
        (["not", "a", "dict"], "could_not_check", "not an object"),
    ],
)
def test_the_probe_answer_is_read_strictly(run, tmp_path, answer, outcome, said):
    run.probe_answer = answer
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe fp32"] == outcome
    assert said in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


def test_a_probe_that_exits_non_zero_is_not_passed_whatever_it_wrote(run, tmp_path):
    run.probe_returncode = 1
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe fp32"] == "could_not_check"
    assert "exited 1" in _last(result)


def test_a_probe_that_exits_0_without_an_answer_is_could_not_check(run, tmp_path):
    run.probe_writes = False
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe fp32"] == "could_not_check"
    assert "no readable answer" in _last(result)


def test_a_probe_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.probe_returncode = -9
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe fp32"] == "could_not_check"


def test_probe_verdict_passes_only_a_whole_agreeing_answer():
    assert probe_verdict("p", OK_PROBE).outcome is Outcome.PASSED
    assert probe_verdict("p", {**OK_PROBE, "ok": "true"}).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------


def test_scrub_removes_the_key_and_reports_its_name_not_its_value(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"vocab_file": "/home/someone/tokenizer.model", "pad_token": "<pad>"}),
        encoding="utf-8",
    )
    assert scrub_vocab_file(tmp_path) == {"tokenizer_config.json": ["vocab_file"]}
    assert json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8")) == {
        "pad_token": "<pad>"
    }
    assert scrub_vocab_file(tmp_path) == {}
    (tmp_path / "tokenizer_config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not an object"):
        scrub_vocab_file(tmp_path)


def test_the_search_finds_a_path_split_across_two_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "_CHUNK", 8)
    (tmp_path / "f").write_bytes(b"0123456/home/someone/x9")
    files, leaks = folder_digests(tmp_path, [b"/home/someone"])
    assert leaks == {"f": ["/home/someone"]}
    assert files["f"].bytes == 23 and files.total_bytes == 23


def test_a_digest_round_trips_and_refuses_what_it_did_not_write(tmp_path):
    (tmp_path / "a").write_bytes(b"x")
    files, _ = folder_digests(tmp_path)
    assert FolderDigest.parse(files.as_dict()) == files
    assert FolderDigest.parse({"a": {"bytes": 1}}) is None
    assert FolderDigest.parse([]) is None


def test_the_settings_verify_does_not_apply_are_every_non_greedy_one():
    search = {**GREEDY_SEARCH, "num_beams": 4, "repetition_penalty": 1.1}
    assert settings_not_applied(search) == {"num_beams": 4, "repetition_penalty": 1.1}
    said = sampling_limitation(search) or ""
    assert "num_beams=4" in said and "repetition_penalty=1.1" in said
    assert settings_not_applied(dict(GREEDY_SEARCH)) == {}
    assert sampling_limitation(dict(GREEDY_SEARCH)) is None
    assert sampling_limitation(None) is None


def test_the_greedy_settings_cover_what_the_builder_writes():
    """Every key of the builder's search block (onnxruntime-genai 0.20.0's builders/base.py)
    but max_length and the cache layout."""
    written = {
        "diversity_penalty", "do_sample", "early_stopping", "length_penalty", "max_length",
        "min_length", "no_repeat_ngram_size", "num_beams", "num_return_sequences",
        "past_present_share_buffer", "repetition_penalty", "temperature", "top_k", "top_p",
    }  # fmt: skip
    assert set(GREEDY_SEARCH) == written - {"max_length", "past_present_share_buffer"}


_FAKE_OG = r"""
import json

class Model:
    def __init__(self, folder):
        if folder == "unloadable":
            raise RuntimeError("Invalid regex")

class Tokenizer:
    def __init__(self, model):
        pass
    def apply_chat_template(self, messages, add_generation_prompt=False):
        text = "".join(m["content"] for m in json.loads(messages))
        return "<bos>" + text + RENDER_SUFFIX
    def encode(self, text):
        return [len(w) for w in text.split()]
"""

_FAKE_TRANSFORMERS = r"""
class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "<bos>" + messages[0]["content"] + "|"
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [len(w) for w in text.split()]}

class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        if path == "gated":
            raise OSError("gated repo")
        return _Tok()
"""


def _run_probe(tmp_path: Path, folder: str = "f", checkpoint: str = "c", suffix: str = "|"):
    shim = tmp_path / "shim"
    (shim / "onnxruntime_genai").mkdir(parents=True, exist_ok=True)
    (shim / "onnxruntime_genai" / "__init__.py").write_text(
        f"RENDER_SUFFIX = {suffix!r}\n" + _FAKE_OG, encoding="utf-8"
    )
    (shim / "transformers").mkdir(exist_ok=True)
    (shim / "transformers" / "__init__.py").write_text(_FAKE_TRANSFORMERS, encoding="utf-8")
    script = tmp_path / PROBE_SCRIPT_NAME
    script.write_text(onnx_convert._PROBE_SCRIPT, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"folder": folder, "checkpoint": checkpoint, "answer": str(answer)}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(shim)},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(answer.read_text(encoding="utf-8"))


@pytest.mark.parametrize("suffix, same", [("|", True), ("|x", False)])
def test_the_probe_script_renders_through_both_and_compares(tmp_path, suffix, same):
    got = _run_probe(tmp_path, suffix=suffix)
    assert got["ok"] is True, got
    assert got["same_text"] is same
    assert probe_verdict("p", got).outcome is (Outcome.PASSED if same else Outcome.FAILED)


@pytest.mark.parametrize(
    "folder, checkpoint, phase", [("unloadable", "c", "og_load"), ("f", "gated", "hf_tokenizer")]
)
def test_the_probe_script_names_the_phase_it_stopped_at(tmp_path, folder, checkpoint, phase):
    got = _run_probe(tmp_path, folder=folder, checkpoint=checkpoint)
    assert got["ok"] is False and got["phase"] == phase


def test_the_probe_script_says_an_import_it_could_not_make(tmp_path):
    script = tmp_path / PROBE_SCRIPT_NAME
    script.write_text(onnx_convert._PROBE_SCRIPT, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"folder": "f", "checkpoint": "c", "answer": str(answer)}), encoding="utf-8"
    )
    empty = tmp_path / "empty"
    (empty / "onnxruntime_genai").mkdir(parents=True)
    (empty / "onnxruntime_genai" / "__init__.py").write_text(
        "raise ImportError('no og here')\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(empty)},
        check=False,
    )
    got = json.loads(answer.read_text(encoding="utf-8"))
    assert got["ok"] is False and got["phase"] == "import" and "no og here" in got["reason"]
    assert probe_verdict("p", got).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# Through the CLI
# ---------------------------------------------------------------------------


def _cli(model: Path, out: Path, *extra: str) -> int:
    return cli.main(["convert", "onnx", "--model", str(model), "--output-dir", str(out), *extra])


def test_the_cli_builds_and_exits_by_the_outcome(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, _record())
    assert _cli(model, tmp_path / "out", "--recipe", "int8", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == ONNX_SCHEMA and payload["outcome"] == "passed"
    assert [e["recipe"] for e in payload["exports"]] == ["int8"]
    assert [b["timeout"] for b in run.builds] == [DEFAULT_TIMEOUT_S]


def test_the_cli_passes_its_timeout(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    assert _cli(model, tmp_path / "out", "--recipe", "fp32", "--timeout-s", "9") == 0
    assert [b["timeout"] for b in run.builds] == [9]


def test_the_cli_reads_the_base_model_from_train_metrics(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, None)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"base_model": GEMMA}), encoding="utf-8")
    code = _cli(model, tmp_path / "out", "--recipe", "fp32", "--train-metrics", str(metrics))
    assert code == 0, capsys.readouterr()


def test_the_cli_exits_1_when_a_build_failed(run, tmp_path):
    run.builder_returncode = 1
    assert _cli(_checkpoint(tmp_path, _record()), tmp_path / "o", "--recipe", "fp32") == 1


def test_the_cli_help_names_exactly_the_sizes_accepted():
    parser = cli.build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    formats = next(
        a for a in commands.choices["convert"]._actions if isinstance(a, argparse._SubParsersAction)
    )
    description = formats.choices["onnx"].description or ""
    for size in onnx_convert.SIZES:
        assert size.name in description, size.name


def test_the_folder_reports_outcome_is_its_checks_outcome(tmp_path):
    """Read off the checks, not written as "passed": a report built while a check stands
    unchecked says so (publish stops such a recipe first today)."""
    from litetune.checks import Check, CheckSet

    model = _checkpoint(tmp_path, _record())
    request = _request(model, tmp_path)
    result = onnx_convert.OnnxExportResult(request=request, family="gemma-3-text")
    export = onnx_convert.OnnxExport(recipe="fp32", checks=CheckSet(name="r"))
    export.checks.add(Check.unchecked("onnx probe fp32", "stood"))
    staging = onnx_convert._Staging(tmp_path / "staging")
    staging.out.mkdir(parents=True)
    (staging.out / GENAI_CONFIG).write_text(json.dumps({"search": {}}), encoding="utf-8")
    files, _ = folder_digests(staging.out)
    report = onnx_convert._folder_report(request, result, export, staging, files, {}, {}, [])
    assert report.outcome == "could_not_check"


# ---------------------------------------------------------------------------
# Publishing is one rename that does not replace
# ---------------------------------------------------------------------------


def _leftovers(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "out").iterdir() if p.name.startswith("."))


def test_an_empty_folder_at_the_target_is_not_replaced_and_staging_is_cleaned(run, tmp_path):
    run.on_build = lambda out: (tmp_path / "out" / "fp32").mkdir()
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish fp32"] == "could_not_check"
    assert list((tmp_path / "out" / "fp32").iterdir()) == []
    assert _leftovers(tmp_path) == []
    assert not result.exports[0].published


def test_a_rename_that_fails_leaves_nothing_at_the_target(run, tmp_path, monkeypatch):
    import errno

    def full(src, dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(onnx_convert, "rename_no_replace", full)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish fp32"] == "could_not_check"
    assert "No space left on device" in _last(result) and "nothing was published" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


def test_publishing_moves_the_finished_folder_in_one_rename(run, tmp_path, monkeypatch):
    moves: list[tuple[Path, Path]] = []
    real = onnx_convert.rename_no_replace

    def watched(src, dst):
        assert (Path(src) / REPORT_NAME).is_file(), "the report goes in before the rename"
        moves.append((Path(src), Path(dst)))
        return real(src, dst)

    monkeypatch.setattr(onnx_convert, "rename_no_replace", watched)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert [dst for _, dst in moves] == [tmp_path / "out" / "fp32"]
    assert _leftovers(tmp_path) == []


def test_no_replace_rename_refuses_an_existing_target_and_keeps_the_source(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "f").write_text("x", encoding="utf-8")
    dst.mkdir()
    with pytest.raises(FileExistsError):
        onnx_convert.rename_no_replace(src, dst)
    assert (src / "f").is_file() and list(dst.iterdir()) == []
    dst.rmdir()
    method = onnx_convert.rename_no_replace(src, dst)
    assert (dst / "f").is_file() and not src.exists()
    if sys.platform in ("darwin", "linux"):
        assert method in (onnx_convert.RENAME_EXCL_METHOD, onnx_convert.RENAME_NOREPLACE_METHOD)


@pytest.mark.parametrize("missing", ["unavailable", "einval", "enosys"])
def test_without_the_primitive_the_rename_falls_back_and_says_so(tmp_path, monkeypatch, missing):
    import errno

    def native(src, dst):
        if missing == "unavailable":
            return None
        raise OSError(errno.EINVAL if missing == "einval" else errno.ENOSYS, missing)

    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", native)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    assert onnx_convert.rename_no_replace(src, dst) == onnx_convert.FALLBACK_METHOD
    assert dst.is_dir()
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(FileExistsError):
        onnx_convert.rename_no_replace(other, dst)


def test_the_fallback_is_named_in_the_publish_check(run, tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", lambda src, dst: None)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish fp32"] == "passed"
    detail = next(
        c.detail for c in result.exports[0].checks.checks if c.name == "onnx publish fp32"
    )
    assert onnx_convert.FALLBACK_METHOD in detail


# ---------------------------------------------------------------------------
# A malformed convert.json is not trusted, and never raises
# ---------------------------------------------------------------------------

_FIELDS = [
    "outcome", "checks", "request", "environment", "toolchain", "identity", "prompt_mode",
    "sampling_defaults", "settings_not_applied", "generation_config_differences", "scrubbed",
    "probe", "limitations",
]  # fmt: skip


def _malformed_cases() -> list[tuple[str, Any]]:
    cases: list[tuple[str, Any]] = []
    for name in _FIELDS:
        cases += [(name, 1), (name, "x" if name not in ("identity", "outcome") else 3)]
        if name not in ("toolchain", "prompt_mode", "sampling_defaults"):
            cases += [(name, None), (name, "<missing>")]
    cases += [("checks", [1]), ("limitations", [1]), ("checks", [{"name": 1}])]
    # Unhashable JSON values reach a membership test against a mapping or set.
    for name in ("recipe", "family", "prompt_mode", "outcome"):
        cases += [(name, []), (name, {})]
    return cases


@pytest.mark.parametrize("field_name, value", _malformed_cases())
def test_a_malformed_report_field_is_a_problem_not_an_exception(run, tmp_path, field_name, value):
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    path = tmp_path / "out" / "fp32" / REPORT_NAME
    report = json.loads(path.read_text(encoding="utf-8"))
    if value == "<missing>":
        report.pop(field_name)
    else:
        report[field_name] = value
    parsed, problem = OnnxFolderReport.parse(report)
    assert parsed is None and problem is not None and field_name in problem
    path.write_text(json.dumps(report), encoding="utf-8")
    folder = onnx_folder(tmp_path / "out" / "fp32")
    assert folder is not None and folder.report is None and folder.report_problem


def test_a_report_parse_that_raises_anyway_is_not_trusted(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")
    (folder / REPORT_NAME).write_text("{}", encoding="utf-8")

    def boom(value):
        raise RecursionError("deep")

    monkeypatch.setattr(OnnxFolderReport, "parse", staticmethod(boom))
    found = onnx_folder(folder)
    assert found is not None and found.report is None and "deep" in (found.report_problem or "")


@pytest.mark.parametrize(
    "code, raised",
    [("EACCES", PermissionError), ("ENOTEMPTY", FileExistsError), ("EEXIST", FileExistsError)],
)
def test_a_failure_of_the_primitive_is_not_papered_over_by_the_fallback(
    tmp_path, monkeypatch, code, raised
):
    import errno

    def native(src, dst):
        raise OSError(getattr(errno, code), code)

    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", native)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with pytest.raises(raised):
        onnx_convert.rename_no_replace(src, dst)
    assert src.is_dir() and not dst.exists()
