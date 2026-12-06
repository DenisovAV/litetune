"""`convert --format onnx` (`litetune.onnx_convert`), driven against a stand-in for
`StageEnv.run` (`FakeRun`) that writes what onnxruntime-genai's model builder writes -- the
genai_config.json with a checkpoint's sampling defaults, the graph, the tokenizer files with the
absolute `vocab_file` a tuned checkpoint carries -- and answers the probe script. The probe
script itself runs for real against a fake `onnxruntime_genai` and `transformers` in
`test_the_probe_script_renders_through_both_and_compares`.
"""

from __future__ import annotations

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
    GENAI_CONFIG,
    ONNX_SCHEMA,
    REPORT_NAME,
    OnnxConvertError,
    OnnxExportRequest,
    folder_digests,
    onnx_folder,
    run_onnx_export,
    sampling_limitation,
    scrub_vocab_file,
)

GEMMA = "google/gemma-3-270m-it"

GEMMA_SEARCH = {
    "do_sample": True,
    "max_length": 32768,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 64,
    "top_p": 0.95,
}


def _checkpoint(tmp_path: Path, record: dict[str, Any] | None = None, name: str = "model") -> Path:
    """A tuned checkpoint as `tune` leaves it: config, litetune.json, and a tokenizer_config.json
    naming its tokenizer.model by absolute path."""
    model = tmp_path / name
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps({"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"]})
    )
    if record is not None:
        (model / "litetune.json").write_text(json.dumps(record))
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {"bos_token": "<bos>", "vocab_file": str((model / "tokenizer.model").absolute())}
        )
    )
    return model


def _record(**extra: Any) -> dict[str, Any]:
    return {"base_model": GEMMA, "prompt_mode": "runtime_rendered", "decision": None, **extra}


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run`: the builder, the probe and pip."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    builder_returncode: int = 0
    builder_raises: BaseException | None = None
    builder_writes_nothing: bool = False
    # Text written into genai_config.json's model block, to plant a path.
    builder_extra: str = ""
    probe_answer: dict[str, Any] | None = None
    probe_returncode: int = 0
    search: dict[str, Any] = field(default_factory=lambda: dict(GEMMA_SEARCH))
    on_build: Callable[[Path], None] | None = None

    def __call__(
        self, args, timeout: int = 3600, env=None, **kwargs
    ) -> subprocess.CompletedProcess:
        self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
        if args[0] == "pip":
            return subprocess.CompletedProcess(args, 0, "onnxruntime-genai==0.20.0\n", "")
        if args[:3] == ["python", "-m", onnx_convert.BUILDER_MODULE]:
            return self._build(args)
        if args[0] == "python" and str(args[1]).endswith("onnx_probe.py"):
            return self._probe(args)
        raise AssertionError(args)

    def _build(self, args) -> subprocess.CompletedProcess:
        if self.builder_raises is not None:
            raise self.builder_raises
        flags = dict(zip(args[3::2], args[4::2], strict=True))
        out = Path(flags["-o"])
        if not self.builder_writes_nothing:
            out.mkdir(parents=True)
            config = {
                "model": {"eos_token_id": [1, 106], "type": "gemma3_text"},
                "search": self.search,
            }
            if self.builder_extra:
                config["model"]["note"] = self.builder_extra
            (out / GENAI_CONFIG).write_text(json.dumps(config, indent=4))
            (out / "model.onnx").write_bytes(b"graph" * 100)
            (out / "model.onnx.data").write_bytes(b"\x01" * 4096)
            (out / "tokenizer.json").write_text("{}")
            (out / "chat_template.jinja").write_text("{{ messages }}")
            # The builder copies the checkpoint's tokenizer_config.json, `vocab_file` included.
            source = Path(flags["-i"]) / "tokenizer_config.json"
            (out / "tokenizer_config.json").write_text(source.read_text())
            if self.on_build is not None:
                self.on_build(out)
        return subprocess.CompletedProcess(args, self.builder_returncode, "", "builder said no")

    def _probe(self, args) -> subprocess.CompletedProcess:
        spec = json.loads(Path(args[2]).read_text())
        answer = self.probe_answer or {
            "ok": True,
            "versions": {"onnxruntime-genai": "0.20.0"},
            "same_text": True,
            "same_ids": True,
            "og_ids": [2, 105, 7],
            "hf_ids": [2, 105, 7],
        }
        if self.probe_returncode >= 0:
            Path(spec["answer"]).write_text(json.dumps(answer))
        return subprocess.CompletedProcess(args, self.probe_returncode, "", "")

    @property
    def builds(self) -> list[dict[str, Any]]:
        return [
            c for c in self.calls if c["argv"][:3] == ["python", "-m", onnx_convert.BUILDER_MODULE]
        ]


@pytest.fixture
def run(monkeypatch, tmp_path) -> FakeRun:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _request(model: Path, tmp_path: Path, **kw: Any) -> OnnxExportRequest:
    return OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=kw.pop("recipes", ("fp32",)), **kw
    )


def _names(result) -> dict[str, str]:
    return {c.name: c.outcome.value for c in result.checks.checks}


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


def test_a_repeated_recipe_is_built_once(tmp_path):
    request = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32", "fp32", "int8"))
    assert request.recipes == ("fp32", "int8")


def test_the_refusal_is_a_refusal_the_cli_reports():
    assert issubclass(OnnxConvertError, cli.REFUSALS)


# ---------------------------------------------------------------------------
# A run that publishes
# ---------------------------------------------------------------------------


def test_each_recipe_is_built_scrubbed_and_published_with_its_report(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8"), timeout_s=77))

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.family == "gemma-3-text"
    assert [b["argv"][8] for b in run.builds] == ["fp32", "int8"]
    for build in run.builds:
        argv = build["argv"]
        assert argv[3:5] == ["-i", str(model.absolute())]
        assert argv[9:11] == ["-e", "cpu"]
        assert build["env"] == {"HF_HUB_OFFLINE": "1"}
        assert build["timeout"] == 77
    for recipe in ("fp32", "int8"):
        folder = tmp_path / "out" / recipe
        report = json.loads((folder / REPORT_NAME).read_text())
        text = (folder / REPORT_NAME).read_text()
        assert report["schema"] == ONNX_SCHEMA and report["recipe"] == recipe
        assert report["verified"] is False and report["unverified_reason"]
        assert report["builder"]["argv"][3:9] == [
            "-i",
            "<checkpoint>",
            "-o",
            f"<output>/{recipe}",
            "-p",
            recipe,
        ]
        assert report["builder"]["execution_provider"] == "cpu"
        # No local path anywhere in what travels with the folder.
        assert str(model) not in text and str(tmp_path) not in text
        tokenizer_config = json.loads((folder / "tokenizer_config.json").read_text())
        assert "vocab_file" not in tokenizer_config and tokenizer_config["bos_token"] == "<bos>"
        assert report["scrubbed"] == {"tokenizer_config.json": ["vocab_file"]}
        # The digests are the files as published, the report excluded.
        assert report["files"] == folder_digests(folder)[0]
        assert REPORT_NAME not in report["files"]
        assert report["shipped_bytes"] == sum(f["bytes"] for f in report["files"].values())
        # The sampling defaults stay where an app reads them, and the report says so.
        assert json.loads((folder / GENAI_CONFIG).read_text())["search"] == GEMMA_SEARCH
        assert report["sampling_defaults"] == GEMMA_SEARCH
        assert any("an app that honours them samples" in t for t in report["limitations"])
        assert any("second <bos>" in t for t in report["limitations"])
        assert report["checks"] and all(c["outcome"] == "passed" for c in report["checks"])
    # Nothing staged is left behind.
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["fp32", "int8"]
    assert [e.recipe for e in result.exports] == ["fp32", "int8"]


def test_the_published_folder_is_recognised_and_its_report_matched(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    run_onnx_export(_request(model, tmp_path))
    folder = onnx_folder(tmp_path / "out" / "fp32")
    assert folder is not None and folder.convert_json_matches
    assert folder.family == "gemma-3-text" and folder.recipe == "fp32"
    (tmp_path / "out" / "fp32" / "model.onnx.data").write_bytes(b"\x02" * 4096)
    changed = onnx_folder(tmp_path / "out" / "fp32")
    assert changed is not None and not changed.convert_json_matches
    assert "does not describe the files" in (changed.report_problem or "")
    (tmp_path / "out" / "fp32" / REPORT_NAME).unlink()
    bare = onnx_folder(tmp_path / "out" / "fp32")
    assert (
        bare is not None
        and bare.report is None
        and "no convert.json" in (bare.report_problem or "")
    )
    assert onnx_folder(tmp_path / "out") is None
    assert onnx_folder(model) is None


def test_a_checkpoint_without_a_record_converts_with_base_model_and_says_its_mode_is_unknown(
    run, tmp_path
):
    model = _checkpoint(tmp_path, None)
    result = run_onnx_export(_request(model, tmp_path, base_model=GEMMA))
    assert result.outcome is Outcome.PASSED
    assert result.prompt_mode is None
    assert any("no litetune.json naming its prompt mode" in t for t in result.limitations)


# ---------------------------------------------------------------------------
# Refusals: could not check, nothing run
# ---------------------------------------------------------------------------


def _refused(run: FakeRun, result, said: str) -> None:
    assert result.outcome is Outcome.UNCHECKED
    assert said in result.checks.checks[-1].detail, result.checks.checks[-1].detail
    assert run.builds == []


def test_a_hub_id_is_refused(run, tmp_path):
    result = run_onnx_export(OnnxExportRequest(model=GEMMA, output_dir=tmp_path, recipes=("fp32",)))
    _refused(run, result, "local checkpoint directory")


@pytest.mark.parametrize(
    "record, said",
    [
        (_record(decision={"labels": ["a"]}), "records a decision"),
        (_record(direction="embedding"), "embedding checkpoint"),
        (_record(delivery="adapter"), "delivered an adapter"),
        (_record(declarations_sha256="sha256:ab"), "records tool declarations"),
    ],
)
def test_a_checkpoint_this_folder_would_not_serve_as_trained_is_refused(
    run, tmp_path, record, said
):
    model = _checkpoint(tmp_path, record)
    _refused(run, run_onnx_export(_request(model, tmp_path)), said)


def test_a_lora_adapter_directory_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (model / "adapter_config.json").write_text("{}")
    _refused(run, run_onnx_export(_request(model, tmp_path)), "LoRA adapter")


@pytest.mark.parametrize(
    "base, said",
    [
        ("openbmb/MiniCPM5-1B", "Invalid regex"),
        ("google/functiongemma-270m-it", "Trying to access property 'name' on null!"),
        ("Qwen/Qwen3.5-0.8B", "empty <think> block"),
        ("google/gemma-4-E2B-it", "gemma-4-26B-A4B"),
        ("org/some-llama", "Gemma 3 text, Qwen 3 and Qwen 2.5 only"),
    ],
)
def test_a_family_outside_the_measured_three_is_refused_with_its_reason(run, tmp_path, base, said):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path, base_model=base)), said)


def test_an_unnamed_gemma3_text_checkpoint_is_refused_until_named(run, tmp_path):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path)), "pass --base-model")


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


def test_a_platform_on_the_refused_list_is_refused(run, tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "REFUSED_PLATFORMS", frozenset({sys.platform}))
    model = _checkpoint(tmp_path, _record())
    _refused(run, run_onnx_export(_request(model, tmp_path)), "not supported on")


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
    assert _names(result)[onnx_convert.ENV_CHECK] == "could_not_check"
    assert "is not provisioned at" in result.checks.checks[-1].detail
    assert fake.calls == []


# ---------------------------------------------------------------------------
# A build or probe that does not finish, or fails
# ---------------------------------------------------------------------------


def test_a_builder_that_exits_1_fails_the_recipe_and_publishes_nothing(run, tmp_path):
    run.builder_returncode = 1
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _names(result)["onnx build fp32"] == "failed"
    assert "builder said no" in result.checks.checks[-1].detail
    assert list((tmp_path / "out").iterdir()) == []


def test_a_builder_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.builder_returncode = -9
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx build fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_builder_that_runs_out_of_time_is_could_not_check(run, tmp_path):
    run.builder_raises = subprocess.TimeoutExpired("builder", 5)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, timeout_s=5))
    assert _names(result)["onnx build fp32"] == "could_not_check"
    assert "within 5s" in result.checks.checks[-1].detail


def test_a_builder_that_writes_no_folder_fails(run, tmp_path):
    run.builder_writes_nothing = True
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx build fp32"] == "failed"
    assert "wrote no genai_config.json" in result.checks.checks[-1].detail


def test_one_failed_recipe_does_not_stop_the_next(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    calls = {"n": 0}

    def fail_first(out: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            (out / "model.onnx").unlink()

    run.on_build = fail_first
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    assert _names(result)["onnx build fp32"] == "failed"
    assert _names(result)["onnx publish int8"] == "passed"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["int8"]


def test_a_probe_that_cannot_load_the_folder_fails_the_recipe(run, tmp_path):
    run.probe_answer = {"ok": False, "reason": "RuntimeError: Invalid regex"}
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx probe fp32"] == "failed"
    assert "Invalid regex" in result.checks.checks[-1].detail
    assert list((tmp_path / "out").iterdir()) == []


def test_a_probe_that_renders_differently_from_transformers_fails_the_recipe(run, tmp_path):
    run.probe_answer = {"ok": True, "same_text": True, "same_ids": False, "og_ids": [2, 2]}
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx probe fp32"] == "failed"
    assert "ids identical: False" in result.checks.checks[-1].detail


def test_a_probe_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.probe_returncode = -9
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx probe fp32"] == "could_not_check"


def test_a_folder_naming_a_local_path_fails_and_is_not_published(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    run.builder_extra = str(model.absolute() / "tokenizer.model")
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx folder fp32"] == "failed"
    detail = result.checks.checks[-1].detail
    assert GENAI_CONFIG in detail and str(model) not in detail
    assert list((tmp_path / "out").iterdir()) == []


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------


def test_scrub_removes_the_key_and_reports_its_name_not_its_value(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"vocab_file": "/home/someone/tokenizer.model", "pad_token": "<pad>"})
    )
    assert scrub_vocab_file(tmp_path) == {"tokenizer_config.json": ["vocab_file"]}
    assert json.loads((tmp_path / "tokenizer_config.json").read_text()) == {"pad_token": "<pad>"}
    assert scrub_vocab_file(tmp_path) == {}
    (tmp_path / "tokenizer_config.json").write_text("[]")
    with pytest.raises(ValueError, match="not an object"):
        scrub_vocab_file(tmp_path)


def test_the_search_finds_a_path_split_across_two_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "_CHUNK", 8)
    (tmp_path / "f").write_bytes(b"0123456/home/someone/x9")
    files, leaks = folder_digests(tmp_path, [b"/home/someone"])
    assert leaks == {"f": ["/home/someone"]}
    assert files["f"]["bytes"] == 23


def test_the_sampling_limitation_says_what_an_app_gets():
    assert "samples" in (sampling_limitation(GEMMA_SEARCH) or "")
    assert "penalises repetition" in (
        sampling_limitation({"do_sample": False, "repetition_penalty": 1.1}) or ""
    )
    assert sampling_limitation({"do_sample": False, "repetition_penalty": 1.0}) is None
    assert sampling_limitation(None) is None


_FAKE_OG = r"""
import json

class Model:
    def __init__(self, folder):
        self.folder = folder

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
        return _Tok()
"""


@pytest.mark.parametrize("suffix, same", [("|", True), ("|x", False)])
def test_the_probe_script_renders_through_both_and_compares(tmp_path, suffix, same):
    shim = tmp_path / "shim"
    (shim / "onnxruntime_genai").mkdir(parents=True)
    (shim / "onnxruntime_genai" / "__init__.py").write_text(
        f"RENDER_SUFFIX = {suffix!r}\n" + _FAKE_OG
    )
    (shim / "transformers").mkdir()
    (shim / "transformers" / "__init__.py").write_text(_FAKE_TRANSFORMERS)
    script = tmp_path / "onnx_probe.py"
    script.write_text(onnx_convert._PROBE_SCRIPT)
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"folder": "f", "checkpoint": "c", "answer": str(answer)}))
    proc = subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(shim)},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(answer.read_text())
    assert got["ok"] is True, got
    assert got["same_text"] is same
    assert got["versions"]["onnxruntime-genai"] is None or isinstance(
        got["versions"]["onnxruntime-genai"], str
    )


def test_the_probe_script_answers_a_failure_rather_than_crashing(tmp_path):
    script = tmp_path / "onnx_probe.py"
    script.write_text(onnx_convert._PROBE_SCRIPT)
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"folder": "f", "checkpoint": "c", "answer": str(answer)}))
    empty = tmp_path / "empty"
    (empty / "onnxruntime_genai").mkdir(parents=True)
    (empty / "onnxruntime_genai" / "__init__.py").write_text("raise ImportError('no og here')\n")
    subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(empty)},
        check=False,
    )
    got = json.loads(answer.read_text())
    assert got["ok"] is False and "no og here" in got["reason"]


# ---------------------------------------------------------------------------
# Through the CLI
# ---------------------------------------------------------------------------


def test_the_cli_builds_and_exits_by_the_outcome(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, _record())
    code = cli.main(
        [
            "convert",
            "--format",
            "onnx",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "int8",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == ONNX_SCHEMA and payload["outcome"] == "passed"
    assert [e["recipe"] for e in payload["exports"]] == ["int8"]


def test_the_cli_reads_the_base_model_from_train_metrics(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, None)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"base_model": GEMMA}))
    code = cli.main(
        [
            "convert",
            "--format",
            "onnx",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "fp32",
            "--train-metrics",
            str(metrics),
        ]
    )
    assert code == 0, capsys.readouterr()


def test_the_cli_exits_1_when_a_build_failed(run, tmp_path):
    run.builder_returncode = 1
    model = _checkpoint(tmp_path, _record())
    code = cli.main(
        ["convert", "--format", "onnx", "--model", str(model), "--output-dir", str(tmp_path / "o")]
        + ["--recipe", "fp32"]
    )
    assert code == 1


def test_an_output_folder_that_cannot_be_made_is_could_not_check(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    result = run_onnx_export(
        OnnxExportRequest(model=str(model), output_dir=blocker / "out", recipes=("fp32",))
    )
    assert result.outcome is Outcome.UNCHECKED
    assert run.builds == []


def test_a_folder_whose_files_cannot_be_read_is_still_recognised(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}")

    def unreadable(path, needles=()):
        raise PermissionError("denied")

    monkeypatch.setattr(onnx_convert, "folder_digests", unreadable)
    found = onnx_folder(folder)
    assert found is not None and not found.convert_json_matches
    assert "could not be read" in (found.report_problem or "")


def test_a_folder_the_run_cannot_read_back_is_could_not_check_not_a_crash(
    run, tmp_path, monkeypatch
):
    def unreadable(path, needles=()):
        raise PermissionError("denied")

    monkeypatch.setattr(onnx_convert, "folder_digests", unreadable)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path))
    assert _names(result)["onnx folder fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []
