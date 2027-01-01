"""The command line.

`verify` has to work standalone -- one artifact, one reference, one JSONL, no
job spec and no run directory -- so these tests drive `main()` exactly as a user
would, with only the two backends faked. Every other subcommand is driven the
same way: no network, no accelerator, no toolchain.
"""

import argparse
import codecs
import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from conftest import (
    FakeBackend,
    buildable_here,
    correct_texts,
    labelled_rows,
    machine,
    mark_provisioned,
    probe_answer,
    run_compose_script,
)

from litetune import envs, onnx_convert, onnx_verify
from litetune import verify as verify_module
from litetune.cli import (
    _runtime_established,
    build_parser,
    main,
    measurements_from_verify,
    runtime_from_verify,
    summarise,
)
from litetune.prompt_mode import PromptMode
from litetune.verify import BackendPair, Status


@pytest.fixture
def fake_backends(monkeypatch):
    """Install canned backends behind the CLI's own construction path.

    The signature follows `build_backends`, including the declarations it is
    handed: a double that takes fewer arguments than the function it replaces
    fails at the call rather than at the behaviour, and says nothing about
    either. These backends ignore the declarations deliberately -- the tests
    using this fixture are about what the manifest records, and the rendering
    they would feed is covered where the renderer itself is.
    """

    def install(candidate_texts, reference_texts):
        def build(request, declarations=None):
            return BackendPair(
                candidate=FakeBackend(texts=candidate_texts),
                reference=FakeBackend(model=request.reference, texts=reference_texts),
            )

        monkeypatch.setattr(verify_module, "build_backends", build)

    return install


def test_the_contract_takes_its_stop_token_from_the_training_record(tmp_path):
    """The bundle should declare the terminator the model was trained on.

    `Contract.stop_tokens` defaulted to empty and was populated only by hand.
    An empty declaration reads to a runtime as "this model has no stop token",
    and a runtime that waits for one the model never emits does not stop -- the
    same failure as training the wrong terminator, arriving from the other end.
    """
    metrics = tmp_path / "train.json"
    metrics.write_text(
        json.dumps(
            {"turn_terminator": {"ids": [106], "source": "chat_template", "text": "<end_of_turn>"}}
        ),
        encoding="utf-8",
    )

    (tmp_path / "m.litertlm").write_text("{}", encoding="utf-8")
    (tmp_path / "d.json").write_text("[]", encoding="utf-8")

    # Through the CLI, not by re-reading the file this test just wrote. The
    # first version asserted that `json.loads` works: deleting the whole
    # `--train-metrics` block from `cli.py` left the suite green.
    main(
        [
            "bundle",
            "--output-dir",
            str(tmp_path / "out"),
            "--model",
            str(tmp_path / "m.litertlm"),
            "--declarations",
            str(tmp_path / "d.json"),
            "--prompt-mode",
            "prerendered",
            "--base-model",
            "g",
            "--base-model-revision",
            "r",
            "--train-metrics",
            str(metrics),
        ]
    )

    contract = json.loads((tmp_path / "out" / "contract.json").read_text(encoding="utf-8"))
    assert contract["stop_tokens"] == ["<end_of_turn>"]
    assert any("chat_template" in note for note in contract["notes"])


def test_an_explicit_stop_token_still_wins(tmp_path):
    """The record is a default, not an override of the operator.

    The first version asserted `args.stop_token == ["<custom>"]` -- that
    `action="append"` works. Inverting the precedence rule in `cli.py` so the
    record overrides the operator, the exact opposite of this test's name, left
    the suite green.
    """
    metrics = tmp_path / "train.json"
    metrics.write_text(
        json.dumps({"turn_terminator": {"text": "<end_of_turn>", "source": "chat_template"}}),
        encoding="utf-8",
    )
    (tmp_path / "m.litertlm").write_text("{}", encoding="utf-8")
    (tmp_path / "d.json").write_text("[]", encoding="utf-8")

    main(
        [
            "bundle",
            "--output-dir",
            str(tmp_path / "out"),
            "--model",
            str(tmp_path / "m.litertlm"),
            "--declarations",
            str(tmp_path / "d.json"),
            "--prompt-mode",
            "prerendered",
            "--base-model",
            "g",
            "--base-model-revision",
            "r",
            "--train-metrics",
            str(metrics),
            "--stop-token",
            "<custom>",
        ]
    )

    contract = json.loads((tmp_path / "out" / "contract.json").read_text(encoding="utf-8"))
    assert contract["stop_tokens"] == ["<custom>"]


def test_max_tokens_reaches_the_request_it_names():
    """The generation limit was a spec field nothing read.

    `EvalSpec.max_tokens` was validated and hashed into the run's identity while
    `DecodeConfig` stayed at its default, so two runs declaring different limits
    were counted as different experiments and behaved identically. A setting
    that changes the bookkeeping and not the behaviour is worse than a missing
    one: the missing one is visible.
    """

    from litetune.cli import build_parser

    args = build_parser().parse_args(
        [
            "verify",
            "--model",
            "m.litertlm",
            "--reference",
            "r",
            "--data",
            "d.jsonl",
            "--max-tokens",
            "512",
        ]
    )

    # Through `run_verify`, not by re-doing `dataclasses.replace` here. The
    # first version asserted that `replace` works: changing `_verify` to pass
    # `decode=GREEDY` and discard `--max-tokens` entirely left the suite green.
    seen: dict[str, int] = {}

    def capture(request, **kwargs):
        seen["max_tokens"] = request.decode.max_tokens
        raise SystemExit(0)

    import litetune.cli as cli_module

    original = cli_module.run_verify
    cli_module.run_verify = capture
    try:
        with pytest.raises(SystemExit):
            cli_module._verify(args)
    finally:
        cli_module.run_verify = original

    assert seen["max_tokens"] == 512


def test_without_the_flag_the_default_limit_is_unchanged():
    from litetune.cli import build_parser
    from litetune.evaluate import GREEDY

    args = build_parser().parse_args(
        ["verify", "--model", "m.litertlm", "--reference", "r", "--data", "d.jsonl"]
    )

    assert args.max_tokens is None
    assert GREEDY.max_tokens == 256


def _captured_request(monkeypatch, entry_point: str, argv: list[str]):
    """Drive one stage's CLI function and return the request it was given.

    Through the stage's own `_verify`/`_prepare` rather than around it: asserting
    on the parsed namespace would pass while the flag never reached the request,
    which is the whole thing these tests exist to catch.
    """
    import litetune.cli as cli

    seen: dict[str, object] = {}

    def capture(request, **kwargs):
        seen["request"] = request
        raise SystemExit(0)

    monkeypatch.setattr(cli, entry_point, capture)
    args = cli.build_parser().parse_args(argv)
    with pytest.raises(SystemExit):
        {"run_verify": cli._verify, "prepare": cli._prepare}[entry_point](args)
    return seen["request"]


_VERIFY_ARGV = ["verify", "--model", "m.litertlm", "--reference", "r", "--data", "d.jsonl"]
_PREPARE_ARGV = ["prepare", "--data", "d.jsonl", "--output-dir", "out", "--context-length", "1024"]


def test_verify_carries_the_declarations_to_the_request(monkeypatch, tmp_path):
    """The flag exists so `verify` can refuse a set the checkpoint did not train
    on. It cannot refuse what never reached it."""
    decls = tmp_path / "declarations.json"

    request = _captured_request(
        monkeypatch, "run_verify", [*_VERIFY_ARGV, "--declarations", str(decls)]
    )

    assert request.declarations == decls


def test_verify_carries_the_decision_flags_to_the_request(monkeypatch, tmp_path):
    request = _captured_request(
        monkeypatch,
        "run_verify",
        [
            *_VERIFY_ARGV,
            "--calibration",
            str(tmp_path / "calibration.jsonl"),
            "--float-twin",
            str(tmp_path / "twin.litertlm"),
            "--engine-rows",
            "50",
            "--threads",
            "8",
        ],
    )

    assert request.calibration == tmp_path / "calibration.jsonl"
    assert request.float_twin == tmp_path / "twin.litertlm"
    assert (request.engine_rows, request.threads) == (50, 8)


def test_the_decision_flags_default_to_two_hundred_rows_and_threads_left_to_the_path(monkeypatch):
    request = _captured_request(monkeypatch, "run_verify", list(_VERIFY_ARGV))

    assert (request.calibration, request.float_twin) == (None, None)
    # Not given: each path resolves it (decision and embedding: DEFAULT_THREADS, 4; a VLA
    # export: four offline, every CPU of the machine in closed loop).
    assert (request.engine_rows, request.threads) == (200, None)


def test_verify_carries_the_backend_to_the_request(monkeypatch):
    request = _captured_request(monkeypatch, "run_verify", [*_VERIFY_ARGV, "--backend", "gpu"])
    assert request.backend == "gpu"


def test_verify_asks_for_the_cpu_backend_unless_told_otherwise(monkeypatch):
    """Every run before this flag existed measured on the CPU backend, and
    every number published so far is one of those runs."""
    request = _captured_request(monkeypatch, "run_verify", list(_VERIFY_ARGV))
    assert request.backend == "cpu"


def test_verify_refuses_a_backend_it_does_not_offer():
    with pytest.raises(SystemExit):
        build_parser().parse_args([*_VERIFY_ARGV, "--backend", "tpu"])


def test_verify_takes_npu_and_no_device_flags(monkeypatch, capsys):
    from litetune import cli

    request = _captured_request(monkeypatch, "run_verify", [*_VERIFY_ARGV, "--backend", "npu"])
    assert request.backend == "npu"
    assert not hasattr(request, "device") and not hasattr(request, "psexec")
    for flag in ("--device", "--psexec"):
        assert cli.main([*_VERIFY_ARGV, "--backend", "npu", flag, "x"]) != 0
        assert f"unrecognized arguments: {flag} x" in capsys.readouterr().err


def test_convert_takes_no_device_flag(capsys):
    from litetune import cli

    argv = [
        "convert",
        "litertlm",
        "--model",
        "m",
        "--output-dir",
        "o",
        "--npu",
        "PTL",
        "--device",
        "x",
    ]
    assert cli.main(argv) != 0
    assert "unrecognized arguments: --device x" in capsys.readouterr().err


def test_prepare_carries_the_declarations_to_the_request(monkeypatch, tmp_path):
    decls = tmp_path / "declarations.json"

    request = _captured_request(
        monkeypatch, "prepare", [*_PREPARE_ARGV, "--declarations", str(decls)]
    )

    assert request.declarations == decls


def test_tune_carries_the_declarations_to_the_request(monkeypatch, tmp_path):
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    decls = tmp_path / "declarations.json"
    seen = {}

    def fake_run_tune(request, events=None):
        seen["request"] = request
        return TuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            "--declarations",
            str(decls),
        ]
    )

    assert seen["request"].declarations == decls


def test_tune_carries_the_decision_to_the_request(monkeypatch, tmp_path):
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    decision = tmp_path / "decision.json"
    seen = {}

    def fake_run_tune(request, events=None):
        seen["request"] = request
        return TuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            "--decision",
            str(decision),
        ]
    )

    assert seen["request"].decision == decision


def test_the_tune_summary_says_the_run_moved_to_the_cpu(tmp_path):
    from litetune.checks import CheckSet
    from litetune.cli import summarise_tune
    from litetune.tune import (
        DtypeDecision,
        MicroBatchDecision,
        MpsOutOfMemory,
        TuneRequest,
        TuneResult,
    )

    request = TuneRequest(model="m", data=tmp_path / "d.jsonl", output_dir=tmp_path / "run")
    plain = TuneResult(request=request, checks=CheckSet(name="train"))
    retried = TuneResult(
        request=request,
        checks=CheckSet(name="train"),
        mps_out_of_memory=MpsOutOfMemory(
            returncode=1,
            seconds=12.5,
            matched="MPS backend out of memory",
            stderr_tail="",
            advice="",
            mps_memory=None,
            mps_limitations=(),
            removed=(),
            dtype=DtypeDecision("float32", "declared"),
            micro_batch=MicroBatchDecision(1, "declared"),
        ),
    )

    assert not any("MPS ran out of memory" in line for line in summarise_tune(plain))
    # An attempt, not a result: the CPU run's ending is the outcome line's.
    assert summarise_tune(retried)[2] == (
        "  MPS ran out of memory after 12.5s; the run was started again on the CPU"
    )


def test_the_verify_summary_says_the_reference_moved_to_the_cpu():
    from litetune.cli import summarise

    manifest = {
        "status": "passed",
        "measurements": {"reference": {"engine": {"mps_out_of_memory": {"retried_on": "cpu"}}}},
    }

    lines = summarise(manifest)

    assert lines[1] == (
        "  float reference: MPS ran out of memory; it was started again on the CPU from the "
        "first prompt"
    )
    assert not any("MPS ran out of memory" in line for line in summarise({"status": "passed"}))


def test_there_is_no_switch_for_the_cpu_retry(tmp_path):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "tune",
                "--model",
                "m",
                "--data",
                str(tmp_path / "d.jsonl"),
                "--output-dir",
                str(tmp_path / "run"),
                "--no-cpu-fallback",
            ]
        )


@pytest.mark.parametrize(("flags", "expected"), [([], None), (["--dtype", "bfloat16"], "bfloat16")])
def test_tune_tells_a_declared_dtype_from_the_default(monkeypatch, tmp_path, flags, expected):
    """No `--dtype` is "not declared", which `tune` resolves per device --
    float32 on mps -- and an explicit `--dtype bfloat16` is declared even
    though it names the general default. A parser default of "bfloat16" made
    the two indistinguishable."""
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    seen = {}

    def fake_run_tune(request, events=None):
        seen["request"] = request
        return TuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            *flags,
        ]
    )

    assert seen["request"].dtype == expected


@pytest.mark.parametrize(
    "stage, argv",
    [("verify", _VERIFY_ARGV), ("prepare", _PREPARE_ARGV), ("tune", ["tune", "--model", "m"])],
)
def test_declarations_are_optional_and_nothing_stands_in_for_them(stage, argv):
    """Absent is not a default that stands in for something: no stage invents a
    tool list the caller did not give it."""
    from litetune.cli import build_parser

    full = argv if stage != "tune" else [*argv, "--data", "d.jsonl", "--output-dir", "out"]
    args = build_parser().parse_args(full)

    assert args.declarations is None


def test_verify_runs_standalone_and_prints_a_result(tmp_path, capsys, write_split, fake_backends):
    rows = labelled_rows(16)
    fake_backends(correct_texts(rows), correct_texts(rows))
    code = main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "status: passed" in captured.out
    # Progress belongs to stderr; the result owns stdout.
    assert "verify" in captured.err


def test_json_writes_the_manifest_to_stdout(tmp_path, capsys, write_split, fake_backends):
    rows = labelled_rows(16)
    fake_backends(correct_texts(rows), correct_texts(rows))
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
            "--json",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["schema"] == "litetune.verify/1"
    assert manifest["status"] == "passed"


def test_limit_is_passed_through(tmp_path, capsys, write_split, fake_backends):
    rows = labelled_rows(40)
    fake_backends(correct_texts(rows)[:5], correct_texts(rows)[:5])
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
            "--limit",
            "5",
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out)["data"]["n"] == 5


def test_unmeasured_does_not_exit_zero(tmp_path, capsys, write_split, fake_backends):
    # A release gate must not read "we never measured quality" as success.
    rows = [{"prompt": f"do {i}"} for i in range(8)]
    fake_backends(["call:a{x:<escape>1<escape>}"], ["call:a{x:<escape>1<escape>}"])
    code = main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
        ]
    )
    assert code == 3
    assert "not measured" in capsys.readouterr().out


def test_an_unexpected_crash_makes_no_claim_about_the_model(
    tmp_path, capsys, write_split, monkeypatch
):
    def explode(*args, **kwargs):
        raise RuntimeError("something the harness never anticipated")

    monkeypatch.setattr("litetune.cli.run_verify", explode)
    code = main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(labelled_rows(2))),
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "no claim is made about the model" in captured.err
    assert captured.out == ""


def test_model_and_reference_and_data_are_all_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["verify", "--model", "m.litertlm"])


def test_summary_never_prints_a_bare_number():
    manifest = {
        "status": "passed",
        "quality": {
            "available": True,
            "candidate": {
                "exact_match": {"value": 0.8906, "ci95": 0.0284, "n": 640},
                "name_accuracy": {"value": 0.995, "ci95": 0.0055, "n": 640},
                "argument_accuracy": {"available": True, "value": 0.8448, "ci95": 0.0281},
            },
            "reference": {
                "exact_match": {"value": 0.9094, "ci95": 0.026, "n": 640},
                "name_accuracy": {"value": 0.9953, "ci95": 0.0053, "n": 640},
                "argument_accuracy": {"available": True, "value": 0.8744, "ci95": 0.0258},
            },
        },
        "attribution": {
            "conversion_cost": {"available": True, "value": 0.0297, "ci95": 0.017, "resolved": True}
        },
        "limitations": ["measured on the cpu backend"],
    }
    text = "\n".join(summarise(manifest))
    assert "0.8906 ±0.0284 (n=640)" in text
    assert "operation 0.9950" in text
    assert "conversion_cost: +0.0297 ±0.0170" in text


def test_summary_shows_a_paired_difference_by_its_ends():
    # A paired interval is not symmetric: the summary shows the ends the verdict read.
    manifest = {
        "status": "passed",
        "attribution": {
            "conversion_cost": {
                "available": True,
                "value": 0.0078,
                "ci95": 0.0103,
                "low": 0.0018,
                "high": 0.0182,
                "resolved": True,
            }
        },
    }
    text = "\n".join(summarise(manifest))
    assert "conversion_cost: +0.0078 [+0.0018, +0.0182]" in text and "±0.0103" not in text


def test_summary_says_when_a_difference_is_unresolved():
    manifest = {
        "status": "passed",
        "quality": {"available": False, "reason": "no labelled held-out data"},
        "attribution": {
            "conversion_cost": {
                "available": True,
                "value": 0.0297,
                "ci95": 0.0385,
                "resolved": False,
            }
        },
        "limitations": [],
    }
    text = "\n".join(summarise(manifest))
    assert "unresolved at this sample size" in text


def test_summary_of_a_non_passing_run_says_the_model_is_not_verified():
    text = "\n".join(
        summarise({"status": Status.FAILED_SMOKE.value, "quality": {"available": False}})
    )
    assert "not verified" in text


# ---------------------------------------------------------------------------
# The other subcommands
# ---------------------------------------------------------------------------


# The scripts of the ONNX paths, which no FakeToolchain answers.
ONNX_SCRIPTS = (
    onnx_convert.PROBE_SCRIPT_NAME,
    onnx_convert.GRAPH_NAMES_SCRIPT_NAME,
    onnx_convert.QUANTIZE_SCRIPT_NAME,
    onnx_convert.MEDIA_SCRIPT_NAME,
    onnx_verify.SCRIPT_NAME,
    onnx_verify.DECODE_SCRIPT_NAME,
)


@dataclass
class FakeToolchain:
    """Stands in for `envs.StageEnv.run`: writes files instead of converting."""

    calls: list[list[str]] = field(default_factory=list)
    pip_stdout: str = "transformers==5.5.0\n"
    # What the checkpoint's tokenizer carries, for the chat template script.
    chat_template: object = "{%- for m in messages %}{{ m.content }}{% endfor %}"
    embedded: dict[str, str | None] = field(default_factory=dict)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append(list(args))
        # llm_npu's script is not one this fake knows, and answering it as an export would
        # read as a success; tests/test_llm_npu.py's FakeRun drives it.
        assert not (len(args) > 1 and str(args[1]).endswith("npu_llm.py")), args
        # Nor are `convert onnx`'s builder, mobius and their scripts, or verify's for an ONNX
        # folder; tests/test_onnx_convert.py and tests/test_onnx_verify.py drive them.
        assert not (len(args) > 2 and args[2] == onnx_convert.BUILDER_MODULE), args
        assert list(args[:2]) != ["mobius", "build"], args
        assert not (len(args) > 1 and Path(args[1]).name in ONNX_SCRIPTS), args
        if args[0] == "pip":
            return subprocess.CompletedProcess(args, 0, self.pip_stdout, "")
        if args[0] == "python" and str(args[1]).endswith("litetune_gptq.py"):
            # The GPTQ step `convert` runs for an int4 recipe (on rows the model writes itself
            # when none are named): this fake has no torch, so the step reports, as the script
            # does for a model it cannot take, that GPTQ does not apply. tests/test_int4_gptq.py
            # drives the step itself.
            Path(args[3]).write_text(
                json.dumps({"method": "round_to_nearest", "reason": "the test fake runs no GPTQ"}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and str(args[1]).endswith(
            ("compose_template.py", "conversation_template.py")
        ):
            return run_compose_script(args, timeout, self.chat_template)[0]
        if args[:2] == ["python", "-c"]:
            # The device probe, answered the way every other probe fake in the
            # suite answers it. Without this a probe reaching this fake would
            # be parsed as an export's flags and raise `KeyError`.
            return subprocess.CompletedProcess(args, 0, probe_answer("cpu") + "\n", "")
        if args[0] == "python" and str(args[1]).endswith("litetune_int4_scales.py"):
            # The int4 block scales script (`int4_scales.SCRIPT`): a bundle with no int4 block
            # stored with a scale of 0. tests/test_int4_scales.py drives the script itself.
            Path(args[3]).write_text(
                json.dumps(
                    {"tensors": [], "unmendable": [], "unread": [], "read": 1, "written": False}
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and str(args[1]).endswith("repack.py"):
            # This fake has no export environment to run the repack script in:
            # the repack reports that and the export stays a passed, CPU-only one.
            # The template reading the script takes first is answered from what
            # the exporter below embedded, as `test_export.py`'s fake builder does.
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            if spec.get("template_out"):
                template = self.embedded.get(spec["artifact"])
                reading = {"sections": 1, "present": template is not None, "template": template}
                Path(spec["template_out"]).write_text(json.dumps(reading), encoding="utf-8")
            return subprocess.CompletedProcess(
                args, 1, "", "ModuleNotFoundError: No module named 'litert_lm_builder'"
            )
        flags = dict(a.removeprefix("--").split("=", 1) for a in args[2:] if "=" in a)
        out_dir = Path(flags["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.litertlm").write_bytes(b"\0" * 4096)
        # The override's text, as `package_model` reads it (`litert_lm_builder.py`).
        override = Path(flags.get("jinja_chat_template_override") or "")
        known = override.name != "" and override.is_file()
        template = override.read_text(encoding="utf-8") if known else None
        self.embedded[str((out_dir / "model.litertlm").absolute())] = template
        return subprocess.CompletedProcess(args, 0, "", "")

    @property
    def exports(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "litert-torch"]


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


# -- convert ----------------------------------------------------------------


def test_convert_sweeps_the_recipes_it_was_given(toolchain, tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/functiongemma-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
            "--recipe",
            "weight_only_wi8_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert [c[2] for c in toolchain.exports] == ["--model=google/functiongemma-270m-it"] * 2
    assert "dynamic_wi8_afp32" in captured.out
    # Export establishes that a file exists and nothing else.
    assert "produced, not verified" in captured.out
    assert "export" in captured.err


@pytest.mark.parametrize(
    "argv",
    [
        ["convert"],
        ["convert", "--model", "m", "--output-dir", "o", "--recipe", "x"],
        ["convert", "--format", "onnx", "--model", "m", "--output-dir", "o"],
    ],
    ids=["bare", "flags", "the-old-flag"],
)
def test_convert_names_its_format_as_a_subcommand_or_does_not_run(
    toolchain, tmp_path, capsys, monkeypatch, argv
):
    monkeypatch.chdir(tmp_path)
    code = main(argv)
    err = capsys.readouterr().err
    assert code == 4
    assert "litetune convert litertlm" in err and "litetune convert onnx" in err
    assert toolchain.calls == [] and not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["convert", "litertlm", "--format", "litertlm", "--model", "m", "--output-dir", "o"],
        ["convert", "--format", "onnx", "--model", "m", "--output-dir", "o"],
        ["convert", "--format=onnx", "--model", "m", "--output-dir", "o"],
        ["convert", "litertlm", "--format=litertlm", "--model", "m", "--output-dir", "o"],
    ],
)
def test_the_old_format_flag_is_said_to_be_gone(toolchain, capsys, argv):
    assert main(argv) == 4
    err = capsys.readouterr().err
    assert "`--format` is not a flag; the format is the subcommand" in err
    assert "litetune convert litertlm" in err and "litetune convert onnx" in err
    assert "convert needs a format" not in err
    assert toolchain.calls == []


@pytest.mark.parametrize(
    "argv",
    [["verify", "--format", "x"], ["prepare", "--formatter", "y"]],
)
def test_another_commands_format_flag_gets_no_convert_hint(capsys, argv):
    assert main(argv) == 4
    err = capsys.readouterr().err
    assert "litetune convert" not in err and "is gone" not in err


@pytest.mark.parametrize("fmt", ["litertlm", "onnx", "tflite"])
def test_a_usage_error_after_the_format_does_not_ask_for_one(toolchain, capsys, fmt):
    assert main(["convert", fmt, "--model", "m"]) == 4
    err = capsys.readouterr().err
    assert "--output-dir" in err
    assert "convert needs a format" not in err and "is gone" not in err


def test_convert_has_three_subcommands_and_no_fourth():
    for value in ("litertlm", "onnx", "tflite"):
        args = build_parser().parse_args(["convert", value, "--model", "m", "--output-dir", "o"])
        assert args.format == value
    with pytest.raises(SystemExit):
        build_parser().parse_args(["convert", "gguf", "--model", "m", "--output-dir", "o"])


def test_the_shared_flags_are_defined_once_for_both_formats():
    parser = build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    formats = next(
        a for a in commands.choices["convert"]._actions if isinstance(a, argparse._SubParsersAction)
    )
    flags = {
        name: {a.dest for a in sub._actions if a.option_strings}
        for name, sub in formats.choices.items()
    }
    shared = {"model", "output_dir", "train_metrics", "base_model", "timeout_s", "no_provision"}
    assert shared | {"json", "recipe", "help"} == flags["onnx"]
    assert shared <= flags["litertlm"] and "npu" in flags["litertlm"]
    assert shared | {"json", "recipe", "calibration_data", "help"} == flags["tflite"]


def _convert_format(parser: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser:
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    formats = next(
        a for a in commands.choices["convert"]._actions if isinstance(a, argparse._SubParsersAction)
    )
    return formats.choices[name]


def _action_spec(action: argparse.Action) -> dict:
    return {
        "option_strings": list(action.option_strings),
        "dest": action.dest,
        "default": action.default,
        "action": type(action).__name__,
        "type": getattr(action.type, "__name__", None) if action.type is not None else None,
        "nargs": action.nargs,
        "required": action.required,
        "choices": list(action.choices) if action.choices is not None else None,
        "help": action.help,
    }


def test_convert_litertlm_is_the_convert_it_replaced():
    """Every action of `convert litertlm`, as bcfe948's `convert` defined it less `--format`
    (dumped from that commit's parser), with the two help sentences that named `--format onnx`
    taken out of --recipe's and --no-provision's help, --npu's "verify cannot run such a file",
    wrong since `verify --backend npu` (0.10.3), replaced, and "a plain `convert`" in
    --externalize-embedder's help and "as convert does" in --lora-slots' spelled with
    `convert litertlm`, --lora-slot-targets' help turned to say that all is the default, and
    --recipe's help naming the precision names, the fp16 recipe and what --npu takes,
    and --lora-slots' saying Gemma 4 E2B's base carries the audio encoder too, and both
    naming LFM2.5 and Nemotron 3.5 Bolt E2B beside Gemma 4 E2B, and --calibration-data's
    saying the int4 block-32 recipes read it without --npu, for GPTQ, and --timeout-s's that,
    when given, it bounds their GPTQ step and bundle check, which otherwise have no limit, and
    that a GPTQ step it ends exports nothing for the recipe, and --calibration-data's that
    --lora-slots reads it too, and what a base calibrates on without it, and int4 standing for
    dynamic_wi4b32_afp32, and that a VLA policy's int4 reads it, and --externalize-embedder's
    saying the one-table rows were measured without it and what an int4 recipe does then, and
    --for-base's naming the record the adapter carries, and --lora-slots' taking a Hugging Face
    cache snapshot directory, and --timeout-s's default growing with a local checkpoint's
    weights, and --train-metrics' naming the type the exporter gives FunctionGemma now, and
    --npu's taking a SmolVLA policy for QCS8275, and --timeout-s' default for one, and
    --npu's Intel compile on Python 3.12 to 3.14 once the pack environment's numpy moved
    to 2.5.5, and on ai-edge-litert 2.5.0 and its Intel SDK 2.5.0, and --timeout-s' default for
    a GR00T N1.7 policy's export beside a SmolVLA one's, and --recipe's saying that with --npu
    the int8 and int4 choice is a language model's and a SmolVLA policy takes fp16, and
    --recipe's naming int4-tuned among the precision names and saying what it is, its biases
    too, --timeout-s's that it bounds int4-tuned's tuning too, and --calibration-data's that an
    LFM2.5-VL, SmolVLM2 or InternVL3 row keeps its picture, and that such a checkpoint trained on
    pictures is never calibrated on rows it writes itself, --recipe's that a
    bge-small-en-v1.5 fine-tune builds all four precisions when none is given,
    --timeout-s' default for a π0.5 policy's export, --calibration-data's that a SmolVLA
    policy's int4 reads it, and --npu's that a SmolVLA policy also compiles on a Mac in a Linux
    x86-64 container where Docker runs, and --calibration-data's that every VLA policy's int4
    reads it, the splits taken without it in order, and that with none int4 is not written, and
    that a split given with it that cannot be read stops the run before anything is converted,
    and --timeout-s' default for a Whisper's whole conversion, and --recipe's int4 and int4-tuned
    standing for dynamic_wi4b32_emb8_afp32, and --calibration-data's general text for a
    checkpoint with no tune record and its int4 recipes failing where they were rounded to
    nearest."""
    fixture = Path(__file__).parent / "fixtures" / "convert-litertlm-actions.json"
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    parser = _convert_format(build_parser(), "litertlm")
    got = sorted(
        (_action_spec(a) for a in parser._actions if a.dest != "help"), key=lambda s: s["dest"]
    )
    assert json.loads(json.dumps(got, default=str)) == expected


def test_the_shared_flags_come_from_one_definition(monkeypatch):
    from litetune import cli

    made: list[argparse.ArgumentParser] = []
    real = cli._convert_shared

    def counting(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(cli, "_convert_shared", counting)
    parser = build_parser()
    assert len(made) == 3
    shared = {"model", "output_dir", "train_metrics", "base_model", "timeout_s", "no_provision"}
    for name, parent in zip(("litertlm", "onnx", "tflite"), made, strict=True):
        sub = _convert_format(parser, name)
        mine = {a.dest: a for a in sub._actions if a.dest in shared | {"json"}}
        theirs = {a.dest: a for a in parent._actions if a.dest in shared | {"json"}}
        assert set(theirs) == shared | {"json"}
        # The very actions the parent defined: a parent's actions are shared, never copied.
        assert all(mine[d] is theirs[d] for d in theirs), name


def test_convert_tflite_refuses_a_family_with_no_bare_tflite_form(tmp_path, capsys):
    from litetune import cli

    checkpoint = tmp_path / "gemma"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "gemma3_text"}')
    out = tmp_path / "out"
    assert main(["convert", "tflite", "--model", str(checkpoint), "--output-dir", str(out)]) == 4
    err = capsys.readouterr().err
    assert "litetune convert did not run" in err
    assert f"{checkpoint} is not of a family convert tflite writes" in err
    assert all(family.name in err for family in cli.TFLITE_FAMILIES)
    assert "convert litertlm" in err and "convert onnx" in err
    assert not out.exists()


def test_convert_tflite_hands_the_checkpoint_to_the_first_family_that_takes_it(
    tmp_path, monkeypatch
):
    from litetune import cli

    calls: list[tuple[str, str]] = []

    def family(name: str, takes: bool, code: int):
        def accepts(model: str) -> bool:
            calls.append(("accepts", name))
            return takes

        def convert(args: argparse.Namespace) -> int:
            calls.append(("convert", name))
            assert args.model == "m" and args.recipe == ["int8"]
            return code

        return cli._TfliteFamily(name, accepts, convert)

    monkeypatch.setattr(
        cli,
        "TFLITE_FAMILIES",
        (family("no", False, 9), family("yes", True, 0), family("later", True, 1)),
    )
    argv = ["convert", "tflite", "--model", "m", "--output-dir", str(tmp_path), "--recipe", "int8"]
    assert main(argv) == 0
    assert calls == [("accepts", "no"), ("accepts", "yes"), ("convert", "yes")]


def test_convert_tflite_writes_a_whisper_through_its_litert_export(tmp_path, monkeypatch, capsys):
    from litetune import stt_litert

    seen: list[stt_litert.SttConvertRequest] = []

    def fake(request, events=None):
        seen.append(request)
        raise stt_litert.SttConvertError("stopped here by the test")

    monkeypatch.setattr(stt_litert, "run_stt_convert", fake)
    out = tmp_path / "out"
    argv = ["convert", "tflite", "--model", "openai/whisper-tiny", "--output-dir", str(out)]
    assert main([*argv, "--recipe", "int4", "--calibration-data", str(tmp_path / "c.json")]) == 4
    assert "stopped here by the test" in capsys.readouterr().err
    (request,) = seen
    assert request.model == "openai/whisper-tiny" and request.output_dir == out
    assert request.recipes == ("int4",)
    assert request.calibration_data == tmp_path / "c.json"
    assert request.auto_provision
    assert request.fmt == "tflite" and request.file_name == "model.tflite"


def test_convert_litertlm_writes_a_whisper_as_its_container(tmp_path, monkeypatch, capsys):
    from litetune import stt_litert

    seen: list[stt_litert.SttConvertRequest] = []

    def fake(request, events=None):
        seen.append(request)
        raise stt_litert.SttConvertError("stopped here by the test")

    monkeypatch.setattr(stt_litert, "run_stt_convert", fake)
    out = tmp_path / "out"
    argv = ["convert", "litertlm", "--model", "openai/whisper-tiny", "--output-dir", str(out)]
    assert main([*argv, "--recipe", "int8"]) == 4
    (request,) = seen
    assert request.fmt == "litertlm" and request.file_name == "model.litertlm"
    assert request.recipes == ("int8",)


@pytest.mark.parametrize(
    ("fmt", "flag", "named"),
    [
        ("tflite", ["--train-metrics", "m.json"], None),
        ("tflite", ["--base-model", "openai/whisper-tiny"], None),
        ("litertlm", ["--train-metrics", "m.json"], None),
        ("litertlm", ["--npu", "SM8750"], None),
        # A flag given as False or 0 is given all the same.
        ("litertlm", ["--no-externalize-embedder"], "--externalize-embedder"),
        ("litertlm", ["--cache-length", "0"], None),
        ("litertlm", ["--lora-slots", "0"], None),
    ],
)
def test_a_whisper_refuses_a_flag_its_export_does_not_read_naming_the_command(
    tmp_path, monkeypatch, capsys, fmt, flag, named
):
    from litetune import stt_litert

    ran: list[object] = []
    monkeypatch.setattr(stt_litert, "run_stt_convert", lambda *a, **k: ran.append(a))
    out = tmp_path / "out"
    argv = ["convert", fmt, "--model", "openai/whisper-tiny", "--output-dir", str(out), *flag]
    assert main(argv) == 4
    err = capsys.readouterr().err
    assert (
        f"{named or flag[0]}: openai/whisper-tiny is a Whisper, whose LiteRT export "
        f"(`litetune convert {fmt}`) reads only --recipe, --output-dir, --calibration-data, "
        "--timeout-s and --no-provision"
    ) in err
    assert not ran and not out.exists()


@pytest.mark.parametrize(
    ("fmt", "recipes", "said"),
    [
        ("litertlm", ["int8"], "--calibration-data is read by int4 alone"),
        ("tflite", ["fp16", "int8"], "--calibration-data is read by int4 alone"),
    ],
)
def test_a_whisper_refuses_calibration_data_it_would_not_read(
    tmp_path, monkeypatch, capsys, fmt, recipes, said
):
    from litetune import stt_litert

    ran: list[object] = []
    monkeypatch.setattr(stt_litert, "run_stt_convert", lambda *a, **k: ran.append(a))
    out = tmp_path / "out"
    split = tmp_path / "split.json"
    split.write_text("{}")
    argv = ["convert", fmt, "--model", "openai/whisper-tiny", "--output-dir", str(out)]
    argv += [x for r in recipes for x in ("--recipe", r)] + ["--calibration-data", str(split)]
    assert main(argv) == 4
    assert said in capsys.readouterr().err
    assert not ran and not out.exists()


def test_convert_onnx_model_help_says_it_takes_a_local_directory():
    onnx = {a.dest: a.help or "" for a in _convert_format(build_parser(), "onnx")._actions}
    litertlm = {a.dest: a.help or "" for a in _convert_format(build_parser(), "litertlm")._actions}
    assert "local checkpoint directory" in onnx["model"] and "HF id" not in onnx["model"]
    assert litertlm["model"] == "HF id or path of the checkpoint"


def test_convert_onnx_output_dir_help_names_a_folder_per_provider_and_recipe():
    onnx = {a.dest: a.help or "" for a in _convert_format(build_parser(), "onnx")._actions}
    litertlm = {a.dest: a.help or "" for a in _convert_format(build_parser(), "litertlm")._actions}
    assert "per execution provider and recipe" in onnx["output_dir"]
    assert litertlm["output_dir"] == "one directory per recipe"


@pytest.mark.parametrize("given", [" int8", "int8 "])
def test_convert_onnx_takes_a_recipe_with_spaces_round_it(given):
    args = build_parser().parse_args(
        ["convert", "onnx", "--model", "m", "--output-dir", "o", "--recipe", given]
    )
    assert args.recipe == ["int8"]


# litertlm-only flags `convert onnx`'s parser does not have, as a command line gives them.
_LITERTLM_ONLY = [
    ["--npu", "SM8750"],
    ["--weights", "int8"],
    ["--flag=--x=1"],
    ["--externalize-embedder"],
    ["--lora-slots", "16"],
    ["--for-base", "base"],
    ["--calibration-data", "train.jsonl"],
]


@pytest.mark.parametrize("given", _LITERTLM_ONLY, ids=[g[0] for g in _LITERTLM_ONLY])
def test_convert_onnx_takes_no_litertlm_flag(toolchain, tmp_path, capsys, given):
    code = main(
        [
            "convert",
            "onnx",
            "--model",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "int8",
            *given,
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "unrecognized arguments" in captured.err and given[0].split("=")[0] in captured.err
    assert toolchain.calls == []
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "recipes, said",
    [
        ([], "needs --recipe"),
        (["--recipe", "int2"], "'int2' is not one of them"),
        (["--recipe", "dynamic_wi8_afp32"], "'dynamic_wi8_afp32' is not one of them"),
        (["--recipe", "fp32", "--recipe", "bf16"], "'bf16' is not one of them"),
    ],
)
def test_convert_onnx_refuses_a_recipe_it_does_not_build(
    toolchain, tmp_path, capsys, recipes, said
):
    code = main(
        ["convert", "onnx", "--model", str(tmp_path), "--output-dir", str(tmp_path / "o")] + recipes
    )
    captured = capsys.readouterr()
    assert code == 4
    assert said in captured.err
    # A recipe the builder does not build is the parser's to refuse, as a usage error.
    assert ("argument --recipe" in captured.err) is bool(recipes)
    assert toolchain.calls == []


@pytest.mark.parametrize("recipe", ["fp32", "fp16", "int8", "int4"])
def test_convert_onnx_takes_every_recipe_it_builds(toolchain, tmp_path, capsys, recipe):
    main(
        ["convert", "onnx", "--model", str(tmp_path), "--output-dir", str(tmp_path / "o")]
        + ["--recipe", recipe]
    )
    err = capsys.readouterr().err
    assert "argument --recipe" not in err and "is not one of them" not in err


def test_convert_without_a_recipe_refuses_rather_than_choosing_one(tmp_path, capsys):
    code = main(["convert", "litertlm", "--model", "org/m", "--output-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 4
    # The refusal carries the measurement that justifies it.
    assert "0.024 exact match" in captured.err
    assert captured.out == ""


def test_convert_refuses_the_model_type_override(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-4-E2B-it",
            "--output-dir",
            str(tmp_path),
            "--recipe",
            "dynamic_wi4b32_afp32",
            "--flag=--litert_lm_model_type_override=gemma4",
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert "refuses" in captured.err
    assert "generic_model" in captured.err
    assert captured.out == ""


def test_convert_auto_corrects_a_gemma4_export_and_prints_the_reason(toolchain, tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-4-E2B-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            # Not a block-32 int4 recipe: the fake toolchain runs no GPTQ, and such a recipe fails.
            "dynamic_wi8_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    argv = toolchain.exports[0]
    assert "--externalize_embedder" in argv
    assert "--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm" in argv
    # Not "added --externalize_embedder": it is on by default now, so the caller
    # supplies it and the rule has nothing to add. It is still in the argv --
    # asserted above -- and the reason it is required lives in `--help` and in
    # `models.py` rather than in this run's output.
    assert "added --jinja_chat_template_override" in captured.out
    # The ceiling is stated, not implied.
    assert "NOT equivalent to Google's published" in captured.out
    # And the reason for the flag the rule still adds reached the user.
    assert "MiniJinja" in captured.err or "chat_template" in captured.err


def test_convert_will_not_guess_a_gemma4_template_and_exits_could_not_check(
    toolchain, tmp_path, capsys
):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-4-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi4b32_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 4
    assert toolchain.exports == []
    assert "not attempted" in captured.out


def test_convert_hands_a_qwen_export_the_composed_template(toolchain, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--output-dir",
            str(out),
            "--recipe",
            "dynamic_wi8_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    (argv,) = toolchain.exports
    (composed,) = out.glob("_litetune-chat-template-*.jinja")
    assert f"--jinja_chat_template_override={composed}" in argv
    assert "added --jinja_chat_template_override" in captured.out
    # The file the marker stood for, and the template's digest, on plain output.
    template = str(toolchain.chat_template).encode("utf-8")
    line = next(ln for ln in captured.out.splitlines() if "chat template:" in ln)
    assert str(composed) in line
    assert hashlib.sha256(template).hexdigest()[:12] in line


def test_convert_of_a_qwen_checkpoint_with_no_template_exits_failed(toolchain, tmp_path, capsys):
    toolchain.chat_template = None
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert toolchain.exports == []
    assert "the tokenizer carries no chat template" in captured.out
    assert "not attempted: dynamic_wi8_afp32" in captured.out
    # The advice, as typed, is a command line `convert` accepts.
    assert "pass --flag=--jinja_chat_template_override=<file>" in captured.out
    assert build_parser().parse_args(
        [
            "convert",
            "litertlm",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--recipe",
            "r",
            "--flag=--jinja_chat_template_override=x.jinja",
        ]
    ).flag == ["--jinja_chat_template_override=x.jinja"]


def test_convert_json_writes_the_report_to_stdout(toolchain, tmp_path, capsys):
    main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/functiongemma-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == "litetune.export/1"
    assert report["verified"] is False
    # The rules the export ran under are part of the record, not a detail: this
    # family needs a model-type override the caller did not pass, and a report
    # that did not name it could not explain the resulting bundle.
    assert report["model_rules"]["family"] == "functiongemma"


def test_convert_on_windows_is_refused_by_the_converter_and_says_so(tmp_path, capsys, monkeypatch):
    """What the `windows-latest` job runs against the installed wheel, on any machine here.

    A directory with nothing but a `config.json`: the refusal comes before the
    checkpoint is read for anything else, and before any environment is built.
    """
    monkeypatch.setattr(envs.wheels, "current_host", lambda: machine("win_amd64", (3, 12)))
    model = tmp_path / "tiny"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(model),
            "--base-model",
            "google/gemma-3-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
            "--json",
        ]
    )

    report = capsys.readouterr().out
    assert code == 4
    assert "litert-converter==0.6.0 publishes no wheel for win_amd64" in report
    assert json.loads(report)["outcome"] == "could_not_check"
    assert sorted(p.name for p in model.iterdir()) == ["config.json"]
    assert not (tmp_path / "out").exists()


# -- tune -------------------------------------------------------------------


def test_tune_parses_and_dispatches(monkeypatch, tmp_path, capsys):
    from litetune import cli
    from litetune.checks import Check, CheckSet
    from litetune.tune import TuneResult

    seen = {}

    def fake_run_tune(request, events=None):
        seen["request"] = request
        checks = CheckSet(name="train")
        checks.add(Check.passed("training run", "faked"))
        return TuneResult(request=request, checks=checks)

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    code = main(
        [
            "tune",
            "--model",
            "google/functiongemma-270m-it",
            "--data",
            str(tmp_path / "train.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            "--method",
            "lora",
            "--prompt-mode",
            "prerendered",
            "--epochs",
            "2",
            "--lora-rank",
            "8",
        ]
    )
    request = seen["request"]
    assert code == 0
    assert request.method == "lora"
    assert request.epochs == 2.0
    assert request.lora_rank == 8
    assert request.prompt_mode is PromptMode.PRERENDERED
    # The rate is the method's, and the report says which.
    assert request.rate == 2e-4
    assert "default for the method" in capsys.readouterr().out


def test_tune_leaves_an_undeclared_prompt_mode_to_the_training_prompts(monkeypatch, tmp_path):
    # Not a default: `None` reaches `run_tune`, which reads the split and refuses
    # one that mixes the two conventions.
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    seen = {}

    def fake_run_tune(request, events=None):
        seen["request"] = request
        return TuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    main(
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
    assert seen["request"].prompt_mode is None
    assert seen["request"].force_prompt_mode is False


def test_tune_refuses_to_force_a_prompt_mode_nobody_declared(monkeypatch, tmp_path, capsys):
    from litetune import cli

    def never(request, events=None):
        raise AssertionError("run_tune must not be reached")

    monkeypatch.setattr(cli, "run_tune", never)
    code = main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            "--force-prompt-mode",
        ]
    )
    captured = capsys.readouterr()
    assert code != 0
    assert "--prompt-mode" in captured.out + captured.err


@pytest.mark.parametrize("asked", ["nf4", "none", None])
def test_quantized_base_reaches_the_run(monkeypatch, tmp_path, asked):
    from litetune import cli

    seen = {}

    def stop(request, events=None):
        seen["asked"] = request.quantized_base
        raise cli.TuneError("stopped here")

    monkeypatch.setattr(cli, "run_tune", stop)
    flag = ["--quantized-base", asked] if asked else []
    main(
        ["tune", "--model", "m", "--data", str(tmp_path / "d.jsonl")]
        + ["--output-dir", str(tmp_path / "run"), "--method", "lora", *flag]
    )
    assert seen["asked"] == (asked or "auto")


@pytest.mark.parametrize(
    ("given", "named"),
    [
        (["--lora-rank", "8"], "--lora-rank"),
        (["--method", "full", "--lora-alpha", "16"], "--lora-alpha"),
        (["--method", "full", "--lora-dropout", "0.1", "--lora-rank", "4"], "--lora-dropout"),
        (["--adapter-targets", "attention"], "--adapter-targets"),
        (["--quantized-base", "nf4"], "--quantized-base"),
    ],
)
def test_tune_refuses_lora_flags_on_a_full_fine_tune(monkeypatch, tmp_path, capsys, given, named):
    # A flag that changed nothing reads as one that took effect, and the
    # recorded value then blocks a --resume that leaves it out.
    from litetune import cli

    def never(request, events=None):
        raise AssertionError("run_tune must not be reached")

    monkeypatch.setattr(cli, "run_tune", never)
    code = main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            *given,
        ]
    )
    captured = capsys.readouterr()
    said = captured.out + captured.err
    assert code == 4
    assert named in said
    assert "--method full" in said


def test_tune_into_another_runs_directory_keeps_that_runs_report(tmp_path, capsys):
    out = tmp_path / "run"
    (out / "model").mkdir(parents=True)
    (out / "model" / "config.json").write_text("{}", encoding="utf-8")
    (out / "tune.json").write_text('{"outcome": "passed"}', encoding="utf-8")

    # The split is missing too: the directory is refused first, before any
    # report of this run could sit beside the other run's model.
    code = main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "missing.jsonl"),
            "--output-dir",
            str(out),
        ]
    )

    assert code == 4
    assert (out / "tune.json").read_text(encoding="utf-8") == '{"outcome": "passed"}'
    captured = capsys.readouterr()
    assert "output directory" in captured.out + captured.err


def test_tune_resume_into_a_finished_run_keeps_that_runs_report(tmp_path, capsys):
    out = tmp_path / "run"
    (out / "model").mkdir(parents=True)
    (out / "model" / "config.json").write_text("{}", encoding="utf-8")
    (out / "metrics.json").write_text("{}", encoding="utf-8")
    (out / "tune.json").write_text('{"outcome": "passed"}', encoding="utf-8")
    data = tmp_path / "d.jsonl"
    data.write_text('{"prompt": "a", "completion": "b"}\n', encoding="utf-8")

    # A finished run removed its checkpoint, so --resume is refused for that.
    code = main(["tune", "--model", "m", "--data", str(data), "--output-dir", str(out), "--resume"])

    assert code != 0
    assert (out / "tune.json").read_text(encoding="utf-8") == '{"outcome": "passed"}'


def test_tune_refuses_an_unknown_method(tmp_path):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "tune",
                "--model",
                "m",
                "--data",
                str(tmp_path / "d.jsonl"),
                "--output-dir",
                str(tmp_path),
                "--prompt-mode",
                "prerendered",
                "--method",
                "distillation",
            ]
        )


# -- prepare ----------------------------------------------------------------


def _dataset(tmp_path: Path, n: int = 12) -> Path:
    path = tmp_path / "raw.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"set the background to colour {i}",
                    "target": {"name": "change_background_color", "args": {"color": f"c{i}"}},
                }
            )
            for i in range(n)
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_prepare_writes_a_content_keyed_split(tmp_path, capsys):
    code = main(
        [
            "prepare",
            "--data",
            str(_dataset(tmp_path)),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
        ]
    )
    captured = capsys.readouterr()
    assert (tmp_path / "out" / "train.jsonl").is_file()
    assert (tmp_path / "out" / "heldout.jsonl").is_file()
    assert "12 rows" in captured.out
    # No tokenizer was supplied, so no example was measured against the context
    # window: that check did not run, and the stage says so rather than passing.
    # This dataset's arguments are reported as a limitation, not a failed check,
    # so nothing failed: exit 4.
    assert code == 4
    assert "token lengths: not measured" in captured.out


def test_prepare_json_carries_the_spec_fragment(tmp_path, capsys):
    main(
        [
            "prepare",
            "--data",
            str(_dataset(tmp_path)),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
            "--heldout-size",
            "4",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["heldout"]["n"] == 4
    assert report["spec_fragment"]["eval"]["heldout_content_sha256"]


def _redirected_stdout(monkeypatch, encoding: str) -> Callable[[], str]:
    """stdout as Windows opens it for `> file`: the ANSI code page, `surrogateescape`.

    "Non-character devices such as disk files and pipes use the system locale
    encoding (i.e. the ANSI codepage)" (`sys.stdout`), and the error handler
    there is `surrogateescape` (`PyConfig.stdio_errors`) -- Python's
    documentation for both. Returns what reached the file, decoded.
    """
    written = io.BytesIO()
    stream = io.TextIOWrapper(written, encoding=encoding, errors="surrogateescape")
    monkeypatch.setattr(sys, "stdout", stream)

    def read() -> str:
        stream.flush()
        return written.getvalue().decode(encoding)

    return read


def test_prepare_summary_survives_a_stdout_that_cannot_hold_its_arrow(
    tmp_path, capsys, monkeypatch
):
    """`prepare > log.txt` on a cp1252 Windows: the `→` in the summary raised.

    `UnicodeEncodeError` is a `ValueError`, which `_report` does not catch, so a
    run that had written its split ended in "could not complete the run" --
    with the same exit code as a run whose summary landed, which is why the
    output is what is asserted here.
    """
    read = _redirected_stdout(monkeypatch, "cp1252")

    code = main(
        [
            "prepare",
            "--data",
            str(_dataset(tmp_path)),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
        ]
    )

    written = read()
    assert "12 rows \\u2192 " in written
    assert "token lengths: not measured — " in written, "what cp1252 holds is kept as it is"
    assert code == 4, "the outcome is the stage's: no tokenizer, so nothing was measured"
    assert "could not complete the run" not in capsys.readouterr().err


@pytest.mark.parametrize("command", ["verify", "convert litertlm"])
def test_help_survives_a_stdout_that_cannot_hold_its_dash(monkeypatch, capsys, command):
    """`litetune verify --help > help.txt` under cp932, Japanese Windows' code page.

    argparse writes the help text itself, and it has `—` in it, which cp932
    cannot encode: the run ended in `UnicodeEncodeError`. Written through the
    escape the summaries use, the dash arrives as `\\u2014` and the rest as is.
    """
    read = _redirected_stdout(monkeypatch, "cp932")

    code = main([*command.split(), "--help"])

    written = read()
    assert code == 0
    assert f"usage: litetune {command}" in written
    assert "\\u2014" in written
    assert "\u2014" not in written
    assert capsys.readouterr().err == ""


def test_prepare_names_the_encoding_of_a_utf16_dataset(tmp_path, capsys):
    """`prepare --data raw.jsonl` where PowerShell 5.1 wrote the file: a refusal, by name."""
    data = _dataset(tmp_path)
    data.write_bytes(data.read_text(encoding="utf-8").encode("utf-16"))

    code = main(
        [
            "prepare",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
        ]
    )

    err = capsys.readouterr().err
    assert code == 4
    assert f"{data} is UTF-16; save it as UTF-8 without a byte-order mark" in err
    assert "could not complete the run" not in err


def test_env_listing_survives_a_stdout_that_cannot_hold_what_it_names(tmp_path, monkeypatch):
    """The header's `—`, and a directory name from the user's own disk."""
    (tmp_path / "runtime-café").mkdir()
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path))
    read = _redirected_stdout(monkeypatch, "ascii")

    assert main(["env"]) == 0

    written = read()
    assert "\\u2014" in written
    assert "runtime-caf\\xe9" in written


def test_only_what_a_stream_cannot_encode_is_escaped():
    from litetune.cli import _encodable

    class Stream:
        def __init__(self, encoding, errors="strict"):
            self.encoding = encoding
            self.errors = errors

    assert _encodable("a → b — c", Stream("cp1252")) == "a \\u2192 b — c"
    assert _encodable("a → b", Stream("utf-8")) == "a → b"
    # A stream's own handler is honoured: under the POSIX locale stdout carries
    # `surrogateescape`, and a path decoded with it writes back as its bytes.
    assert _encodable("x\udcff", Stream("utf-8", "surrogateescape")) == "x\udcff"
    assert _encodable("a → b", Stream(None)) == "a → b"


def test_prepare_on_a_file_that_is_not_there_makes_no_claim(tmp_path, capsys):
    code = main(
        [
            "prepare",
            "--data",
            str(tmp_path / "absent.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
        ]
    )
    assert code == 4
    assert "no claim is made about the model" in capsys.readouterr().err


def test_prepare_refuses_a_declarations_file_rather_than_crashing(tmp_path, capsys):
    """Found in review: `DeclarationsError` was not a refusal, so a file with a
    shape the renderers disagree on printed a traceback and "could not complete
    the run", burying the sentence that says what to change."""
    bad = tmp_path / "tools.json"
    bad.write_text(
        '[{"type": "function", "function": {"name": "t", "description": "d",'
        ' "parameters": {"type": "object", "properties": {"x": {"type": "string",'
        ' "description": "d", "nullable": true}}}}}]',
        encoding="utf-8",
    )

    code = main(
        [
            "prepare",
            "--data",
            str(_dataset(tmp_path)),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
            "--declarations",
            str(bad),
        ]
    )

    err = capsys.readouterr().err
    assert code == 4
    assert "carries ['nullable']" in err
    assert "Traceback" not in err
    assert "could not complete the run" not in err


def test_prepare_carries_the_questions_to_the_request(monkeypatch, tmp_path):
    questions = tmp_path / "questions.json"

    request = _captured_request(
        monkeypatch, "prepare", [*_PREPARE_ARGV, "--questions", str(questions)]
    )

    assert request.questions == questions


def test_prepare_carries_the_calibration_split_to_the_request(monkeypatch):
    request = _captured_request(
        monkeypatch,
        "prepare",
        [*_PREPARE_ARGV, "--calibration-fraction", "0.2", "--calibration-size", "30"],
    )

    assert (request.calibration_fraction, request.calibration_size) == (0.2, 30)


def _decision_dataset(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "decisions.jsonl"
    data.write_text(
        "".join(
            json.dumps({"prompt": f"text {i} about {label}", "label": label}) + "\n"
            for label in ("sadness", "joy", "anger")
            for i in range(8)
        ),
        encoding="utf-8",
    )
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "question": "Which emotion does the text express?",
                "options": [{"id": "sadness"}, {"id": "joy"}, {"id": "anger"}],
            }
        ),
        encoding="utf-8",
    )
    return data, questions


def test_prepare_renders_decision_rows_and_says_what_it_asked(
    tmp_path, capsys, certify_on_few_rows
):
    data, questions = _decision_dataset(tmp_path)

    code = main(
        [
            "prepare",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
            "--questions",
            str(questions),
        ]
    )

    out = capsys.readouterr().out
    assert code == 4  # no tokenizer, so the length check could not run
    assert "decision: choice, 3 options: Which emotion does the text express?" in out
    assert "calibration.jsonl (2 for calibration)" in out
    assert str(tmp_path / "out" / "decision.json") in out
    assert (tmp_path / "out" / "decision.json").is_file()


def test_prepare_refuses_a_questions_file_rather_than_crashing(tmp_path, capsys):
    data, questions = _decision_dataset(tmp_path)
    questions.write_text(json.dumps({"question": "Which?", "options": ["sadness", "joy"]}))

    code = main(
        [
            "prepare",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "1024",
            "--questions",
            str(questions),
        ]
    )

    err = capsys.readouterr().err
    assert code == 4
    assert "options[0] must be an object" in err
    assert "Traceback" not in err
    assert "could not complete the run" not in err


# -- bundle -----------------------------------------------------------------


@pytest.fixture
def deliverable(tmp_path):
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"weights")
    declarations = tmp_path / "tools.json"
    declarations.write_text(
        json.dumps(
            [
                {
                    "type": "function",
                    "function": {"name": "change_background_color", "description": "d"},
                }
            ]
        ),
        encoding="utf-8",
    )
    return model, declarations


def _bundle_argv(tmp_path, model, declarations, *extra):
    return [
        "bundle",
        "--output-dir",
        str(tmp_path / "bundle"),
        "--model",
        str(model),
        "--declarations",
        str(declarations),
        "--prompt-mode",
        "prerendered",
        "--base-model",
        "google/functiongemma-270m-it",
        "--base-model-revision",
        "a" * 40,
        *extra,
    ]


def test_bundle_assembles_the_four_members(tmp_path, deliverable, capsys):
    model, declarations = deliverable
    code = main(_bundle_argv(tmp_path, model, declarations))
    out = capsys.readouterr().out
    bundle_dir = tmp_path / "bundle"
    assert (bundle_dir / "contract.json").is_file()
    assert (bundle_dir / "declarations.json").is_file()
    assert (bundle_dir / "report.json").is_file()
    assert (bundle_dir / "manifest.json").is_file()
    # No status was carried in, so the run is inconclusive: bundling re-measures
    # nothing and must not decide its own verdict.
    assert code == 2
    assert "prompt mode prerendered" in out
    assert "measurements not made" in out


def _without_prompt_mode(argv):
    at = argv.index("--prompt-mode")
    return argv[:at] + argv[at + 2 :]


def _train_metrics(tmp_path, **record):
    path = tmp_path / "train-metrics.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_bundle_takes_the_prompt_mode_from_the_training_record(tmp_path, deliverable):
    model, declarations = deliverable
    metrics = _train_metrics(
        tmp_path,
        prompt_mode="runtime_rendered",
        prompt_mode_decision={"prompt_mode": "runtime_rendered", "source": "inferred"},
    )
    main(
        _without_prompt_mode(
            _bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics))
        )
    )

    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text(encoding="utf-8"))
    assert contract["prompt_mode"] == "runtime_rendered"
    assert any("training run's record (inferred)" in note for note in contract["notes"])


def test_bundle_accepts_a_prompt_mode_that_agrees_with_the_record(tmp_path, deliverable):
    model, declarations = deliverable
    metrics = _train_metrics(tmp_path, prompt_mode="prerendered")
    main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text(encoding="utf-8"))
    assert contract["prompt_mode"] == "prerendered"


def test_bundle_refuses_a_prompt_mode_the_record_contradicts(tmp_path, deliverable, capsys):
    from litetune import cli

    model, declarations = deliverable
    metrics = _train_metrics(tmp_path, prompt_mode="runtime_rendered")
    code = main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "--prompt-mode is prerendered" in err
    assert "trained runtime_rendered" in err
    assert not (tmp_path / "bundle" / "contract.json").exists()


def test_bundle_refuses_a_training_record_whose_prompt_mode_it_cannot_read(
    tmp_path, deliverable, capsys
):
    from litetune import cli

    model, declarations = deliverable
    metrics = _train_metrics(tmp_path, prompt_mode="templated")
    # `--prompt-mode prerendered` is passed as well: a record that cannot be read
    # is refused, not replaced by the flag.
    code = main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "train-metrics.json" in err
    assert "records prompt_mode 'templated'" in err
    assert "runtime_rendered" in err
    assert not (tmp_path / "bundle" / "contract.json").exists()


def test_bundle_without_a_mode_or_a_training_record_does_not_run(tmp_path, deliverable, capsys):
    from litetune import cli

    model, declarations = deliverable
    code = main(_without_prompt_mode(_bundle_argv(tmp_path, model, declarations)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "no prompt mode" in err
    assert not (tmp_path / "bundle" / "contract.json").exists()


def test_bundle_carries_a_verify_manifest_into_the_report(tmp_path, deliverable, capsys):
    model, declarations = deliverable
    manifest = tmp_path / "verify.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "passed",
                "model": _measured(model),
                "reference": {"role": "float_twin"},
                "measurements": {
                    "candidate": {"label": "candidate"},
                    "reference": {"label": "reference"},
                },
                "attribution": {"conversion_cost": {"available": True, "value": 0.03}},
                "limitations": ["measured on the cpu backend"],
            }
        ),
        encoding="utf-8",
    )
    code = main(
        _bundle_argv(tmp_path, model, declarations, "--verify-manifest", str(manifest), "--json")
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["status"] == "passed"
    assert sorted(report["measurements"]) == ["tuned_converted", "tuned_float"]
    # The third point was never taken, and the bundle says which one and why.
    assert [m["point"] for m in report["measurements_not_made"]] == ["base_float"]
    assert "measured on the cpu backend" in report["limitations"]


def _measured(model: Path) -> dict:
    """The `model` entry verify writes for `model`: its path and sha256."""
    return {
        "path": str(model),
        "exists": True,
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }


def _manifest_file(tmp_path: Path, **fields) -> Path:
    path = tmp_path / "verify.json"
    path.write_text(json.dumps(fields), encoding="utf-8")
    return path


def test_bundle_refuses_a_manifest_that_measured_another_file(tmp_path, deliverable, capsys):
    """Audit 2026-12-17 #1: the digest was compared for decision models only, so a passing
    verify of one file was carried into the bundle of another, exit 0."""
    from litetune import cli

    model, declarations = deliverable
    other = tmp_path / "other.litertlm"
    other.write_bytes(b"the file verify measured")
    manifest = _manifest_file(tmp_path, status="passed", model=_measured(other))

    code = main(_bundle_argv(tmp_path, model, declarations, "--verify-manifest", str(manifest)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "is not the file verify measured" in err
    assert not (tmp_path / "bundle").exists()


def test_bundle_refuses_a_manifest_that_records_no_digest(tmp_path, deliverable, capsys):
    from litetune import cli

    model, declarations = deliverable
    manifest = _manifest_file(tmp_path, status="passed", model={"path": str(model)})

    code = main(_bundle_argv(tmp_path, model, declarations, "--verify-manifest", str(manifest)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "records no sha256 for the file it measured" in err
    assert not (tmp_path / "bundle").exists()


def test_bundle_checks_an_onnx_folder_against_the_files_verify_measured(tmp_path, capsys):
    from litetune import cli

    folder = tmp_path / "onnx"
    folder.mkdir()
    (folder / onnx_convert.GENAI_CONFIG).write_text("{}", encoding="utf-8")
    (folder / "model.onnx").write_bytes(b"graph")
    declarations = tmp_path / "tools.json"
    declarations.write_text("[]", encoding="utf-8")
    files, _ = onnx_convert.folder_digests(folder)
    measured = {"path": str(folder), "exists": True, "kind": "onnx", "files": files.as_dict()}
    manifest = _manifest_file(tmp_path, status="passed", model=measured)
    argv = _bundle_argv(tmp_path, folder, declarations, "--verify-manifest", str(manifest))

    assert main(argv) == 0
    capsys.readouterr()

    (folder / "model.onnx").write_bytes(b"another graph")
    argv[argv.index("--output-dir") + 1] = str(tmp_path / "again")
    code = main(argv)

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "is not the folder verify measured" in err
    assert "model.onnx" in err
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize(
    ("recorded", "given"),
    [
        ("failed_harness", "passed"),
        ("failed_gate", "passed"),
        ("inconclusive", "passed"),
        ("unmeasured", "passed"),
        ("failed_harness", "failed_gate"),
        ("error", "failed_harness"),
        # A verdict cannot be relabelled as no verdict, nor no verdict as one; a
        # harness fault does not take back a measured failure (`worst_status`).
        ("failed_gate", "failed_harness"),
        ("failed_gate", "inconclusive"),
        ("failed_smoke", "unmeasured"),
        ("inconclusive", "failed_gate"),
    ],
)
def test_status_cannot_better_the_verify_manifest(tmp_path, deliverable, capsys, recorded, given):
    """Audit 2026-12-17 #2: `--status passed` replaced a failed_harness manifest, exit 0."""
    from litetune import cli

    model, declarations = deliverable
    manifest = _manifest_file(tmp_path, status=recorded, model=_measured(model))

    code = main(
        _bundle_argv(
            tmp_path, model, declarations, "--verify-manifest", str(manifest), "--status", given
        )
    )

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert f"--status {given}" in err
    assert f"verify recorded {recorded}" in err
    assert not (tmp_path / "bundle").exists()


def test_status_cannot_stand_in_for_a_manifest_that_records_none(tmp_path, deliverable, capsys):
    from litetune import cli

    model, declarations = deliverable
    manifest = _manifest_file(tmp_path, model=_measured(model))

    code = main(
        _bundle_argv(
            tmp_path, model, declarations, "--verify-manifest", str(manifest), "--status", "passed"
        )
    )

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "--status passed" in err
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize(
    ("recorded", "given"),
    [
        ("passed", "passed"),
        ("passed", "failed_gate"),
        ("passed", "inconclusive"),
        ("inconclusive", "failed_harness"),
        ("unmeasured", "error"),
    ],
)
def test_status_may_repeat_or_worsen_the_verify_manifest(
    tmp_path, deliverable, capsys, recorded, given
):
    from litetune import cli

    model, declarations = deliverable
    manifest = _manifest_file(tmp_path, status=recorded, model=_measured(model))

    code = main(
        _bundle_argv(
            tmp_path,
            model,
            declarations,
            "--verify-manifest",
            str(manifest),
            "--status",
            given,
            "--json",
        )
    )

    report = json.loads(capsys.readouterr().out)
    assert report["status"] == given
    assert code == cli.EXIT_CODES[cli.Status(given)]


def test_a_lora_file_manifest_is_not_bundled_without_its_file(tmp_path, deliverable, capsys):
    """verify --lora-file records the base as `model`; its measurements are of base and adapter
    together, and a bundle of the base alone must not carry them."""
    from litetune import cli

    model, declarations = deliverable
    manifest = _manifest_file(
        tmp_path, status="passed", model=_measured(model), lora={"file": {"sha256": "ab" * 32}}
    )

    code = main(_bundle_argv(tmp_path, model, declarations, "--verify-manifest", str(manifest)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert "--lora-file" in err
    assert not (tmp_path / "bundle").exists()


def test_status_without_a_manifest_is_carried_as_given(tmp_path, deliverable, capsys):
    model, declarations = deliverable
    code = main(_bundle_argv(tmp_path, model, declarations, "--status", "passed", "--json"))

    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"


def _as_powershell_writes_it(path: Path, payload: dict) -> Path:
    """`verify --json > manifest.json` in Windows PowerShell 5.1: UTF-16LE, with a mark."""
    path.write_bytes(codecs.BOM_UTF16_LE + json.dumps(payload).encode("utf-16-le"))
    return path


def test_a_manifest_windows_powershell_wrote_is_read(tmp_path, deliverable, capsys):
    """Read as UTF-8 it raised `UnicodeDecodeError`, which the reader did not
    catch, so `bundle` ended in "could not complete the run" naming no file."""
    model, declarations = deliverable
    manifest = _as_powershell_writes_it(
        tmp_path / "verify.json", {"status": "passed", "model": _measured(model)}
    )

    code = main(
        _bundle_argv(tmp_path, model, declarations, "--verify-manifest", str(manifest), "--json")
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"


def test_training_metrics_windows_powershell_wrote_are_read(tmp_path, deliverable):
    model, declarations = deliverable
    metrics = _as_powershell_writes_it(
        tmp_path / "train.json",
        {"turn_terminator": {"text": "<end_of_turn>", "source": "chat_template"}},
    )

    main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text(encoding="utf-8"))
    assert "<end_of_turn>" in contract["stop_tokens"]


@pytest.mark.parametrize("flag", ["--verify-manifest", "--train-metrics"])
def test_a_record_that_is_not_text_is_refused_by_name(tmp_path, deliverable, capsys, flag):
    from litetune import cli

    model, declarations = deliverable
    record = tmp_path / "record.json"
    record.write_bytes('{"status": "passed", "note": "—"}'.encode("cp1252"))

    code = main(_bundle_argv(tmp_path, model, declarations, flag, str(record)))

    err = capsys.readouterr().err
    assert code == cli.EXIT_CODES[cli.Status.ERROR]
    assert f"{record} is not text in UTF-8, or in UTF-16 or UTF-32 with a byte-order mark" in err
    assert "could not complete the run" not in err


def test_the_base_model_is_read_from_metrics_windows_powershell_wrote(tmp_path):
    from litetune.cli import _read_base_model

    metrics = _as_powershell_writes_it(tmp_path / "train.json", {"base_model": "org/model"})

    assert _read_base_model(metrics) == "org/model"


def test_metrics_that_are_not_text_are_refused_by_name(tmp_path):
    from litetune.cli import _read_base_model
    from litetune.evaluate import DataError

    metrics = tmp_path / "train.json"
    metrics.write_bytes('{"base_model": "é"}'.encode("cp1252"))

    with pytest.raises(DataError, match="is not text in UTF-8") as caught:
        _read_base_model(metrics)
    assert str(metrics) in str(caught.value)


def test_a_reference_that_was_the_untuned_base_is_filed_under_the_right_point():
    points = measurements_from_verify(
        {
            "reference": {"role": "untuned_base"},
            "measurements": {"candidate": {}, "reference": {}},
        }
    )
    assert sorted(points) == ["base_float", "tuned_converted"]


def test_a_reference_that_was_never_run_is_not_recorded_as_a_measurement():
    points = measurements_from_verify(
        {
            "reference": {"role": "float_twin"},
            "measurements": {
                "candidate": {},
                "reference": {"available": False, "reason": "no labelled examples"},
            },
        }
    )
    assert sorted(points) == ["tuned_converted"]


def _decision_verify_manifest(**measurements) -> dict:
    return {
        "scorer": {"name": "option-scoring"},
        "reference": {"role": "float_twin"},
        "measurements": measurements,
    }


def test_a_decisions_float_point_is_the_reference_on_the_runtimes_own_rows():
    points = measurements_from_verify(
        _decision_verify_manifest(
            candidate={"rows": 200},
            reference={"rows": 1000},
            reference_on_runtime_rows={"rows": 200},
        )
    )

    assert points == {"tuned_converted": {"rows": 200}, "tuned_float": {"rows": 200}}


def test_a_decision_without_the_reference_on_the_runtimes_rows_records_no_float_point():
    points = measurements_from_verify(
        _decision_verify_manifest(candidate={"rows": 200}, reference={"rows": 1000})
    )

    assert sorted(points) == ["tuned_converted"]


def test_the_decision_summary_prints_both_agreements_beside_the_kl():
    manifest = {
        "scorer": {"name": "option-scoring"},
        "quality": {
            "available": True,
            "rows": 200,
            "argmax_agreement": 0.995,
            "answer_agreement": 0.97,
            "mean_kl": 0.0012,
        },
    }

    assert (
        "  runtime against reference on 200 rows: same top option 0.9950, same answer "
        "(abstentions included) 0.9700, mean KL 0.0012"
    ) in summarise(manifest)


def test_bundle_of_a_gemma4_model_carries_the_recorded_ceiling(tmp_path, deliverable, capsys):
    model, declarations = deliverable
    main(
        [
            "bundle",
            "--output-dir",
            str(tmp_path / "bundle"),
            "--model",
            str(model),
            "--declarations",
            str(declarations),
            "--prompt-mode",
            "runtime_rendered",
            "--base-model",
            "google/gemma-4-E2B-it",
            "--base-model-revision",
            "b" * 40,
        ]
    )
    assert "NOT equivalent to Google's published" in capsys.readouterr().out


def test_verify_prompt_mode_reaches_the_manifest(tmp_path, capsys, write_split, fake_backends):
    rows = labelled_rows(16)
    fake_backends(correct_texts(rows), correct_texts(rows))
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
            "--prompt-mode",
            "prerendered",
            "--json",
        ]
    )
    decision = json.loads(capsys.readouterr().out)["harness"]["prompt_mode_decision"]
    assert decision == {
        "prompt_mode": "prerendered",
        "source": "declared",
        "evidence": "the caller declared this mode; no inference was made",
        "marker_share": None,
        "ambiguous": False,
        "markers": [],
    }


# ---------------------------------------------------------------------------
# Boundaries: a value the run cannot honour must be refused, not rounded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--limit", "--max-tokens"])
@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_a_count_below_one_is_refused_not_rounded(flag, value):
    """`--limit 0` used to evaluate one example and report the request as 0.

    The slice check ran after the append, so the manifest recorded a limit the
    run did not use. `--max-tokens 0` was worse: falsy, so it was silently
    replaced by the default.
    """
    from litetune.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["verify", "--model", "m", "--reference", "r", "--data", "d", flag, value]
        )


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "abc"])
def test_a_threshold_that_is_not_a_finite_number_is_refused(value, capsys):
    """`--max-conversion-cost inf` passed every run (exit 0) and `-inf` failed every run: a
    gate that judges nothing. `nan` read as inconclusive. Found 2026-12-17 by a real run."""
    from litetune.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "verify",
                "--model",
                "m",
                "--reference",
                "r",
                "--data",
                "d",
                f"--max-conversion-cost={value}",
            ]
        )
    assert "--max-conversion-cost" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "0.05", "-0.5", "1"])
def test_a_finite_threshold_is_taken_as_given(value):
    from litetune.cli import build_parser

    args = build_parser().parse_args(
        ["verify", "--model", "m", "--reference", "r", "--data", "d"]
        + [f"--max-conversion-cost={value}"]
    )
    assert args.max_conversion_cost == float(value)


def test_a_rendering_fault_cannot_change_the_verdict(capsys):
    """A KeyError in the summary used to turn `passed` into exit 4.

    Exit 4 is "could not check". A formatting bug reporting it about a run that
    completed is the exact confusion this tool exists to prevent, arriving from
    inside the tool.
    """
    from litetune.cli import summarise

    # Manifests this function did not build: available with no value, and empty.
    assert summarise({"attribution": {"cost": {"available": True}}})
    assert summarise({})


# ---------------------------------------------------------------------------
# Output is not the verdict — and a guard that never fires is worse than none
# ---------------------------------------------------------------------------


def test_a_closed_pipe_does_not_change_the_verdict(monkeypatch):
    """`litetune verify --json | head`. The reader went away on purpose.

    The first version of this guard flushed nothing, so `print`'s buffer meant
    the pipe was only touched at interpreter exit, outside the try -- the fix
    never fired for a payload smaller than a pipe buffer, which is every real
    manifest, and the process exited 120: a code in neither of this tool's
    vocabularies.
    """
    import io

    from litetune import cli

    class ClosedPipe(io.StringIO):
        def write(self, *args):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            pass

    monkeypatch.setattr(cli, "_BROKEN_PIPE", False)
    monkeypatch.setattr(sys, "stdout", ClosedPipe())

    delivered = cli._report({"status": "passed"}, lambda: ["line"], as_json=True)

    assert delivered is True
    assert cli._BROKEN_PIPE is True


def test_a_write_that_fails_loses_the_deliverable(monkeypatch):
    """With `--json` the output *is* the result. A lost one is not a pass."""
    import io

    from litetune import cli

    class FullDisk(io.StringIO):
        def write(self, *args):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", FullDisk())

    assert cli._report({"status": "passed"}, lambda: ["line"], as_json=True) is False
    # The human summary is a rendering of a verdict the exit code already
    # carries, so losing it changes nothing.
    assert cli._report({"status": "passed"}, lambda: ["line"], as_json=False) is True


def test_a_rendering_fault_still_delivers_the_payload(capsys):
    """The summary is a rendering of the verdict, not the verdict."""
    from litetune import cli

    def boom():
        raise KeyError("value")

    assert cli._report({"status": "passed"}, boom, as_json=False) is True
    assert "summary unavailable" in capsys.readouterr().out


def test_the_degraded_summary_reads_the_key_the_payload_uses(capsys):
    """`prepare`, `tune` and `convert` key on `outcome`, not `status`."""
    from litetune import cli

    def boom():
        raise KeyError("value")

    cli._report({"outcome": "passed"}, boom, as_json=False)

    assert "status: passed" in capsys.readouterr().out


def test_the_help_advertises_only_codes_the_command_can_return():
    """Documentation contradicted by the code is the failure this tool is about.

    `bundle` was grouped with the stage commands and told the reader it returns
    0, 1 or 4 — while its default, fully successful invocation returns 2, which
    `test_bundle_writes_a_manifest_and_a_report` asserts and explains.
    """
    import contextlib
    import io

    from litetune.cli import build_parser

    def help_for(command: str) -> str:
        buffer = io.StringIO()
        with contextlib.suppress(SystemExit), contextlib.redirect_stdout(buffer):
            build_parser().parse_args([*command.split(), "--help"])
        return buffer.getvalue()

    # Five codes: it carries a status it did not produce.
    assert "2 inconclusive" in help_for("bundle")
    assert "2 inconclusive" in help_for("verify")
    # Three: these map an outcome and cannot reach 2 or 3.
    for stage in ("prepare", "tune", "convert litertlm", "convert onnx"):
        assert "2 inconclusive" not in help_for(stage)
        assert "3 nothing" not in help_for(stage)


def test_the_scorer_help_text_matches_scorers_describes():
    """`--scorer`'s help text and `SCORERS[name].describes` are the same claim,
    written by hand in two places with nothing holding them together -- they
    drifted out of step once already. Assert the predicate itself is shared,
    not merely that both mention the scorer's name.

    Whitespace is normalised before comparing: argparse rewraps the help
    string to the terminal width, which turns the single spaces in `describes`
    into newlines at different points than the source has them.
    """
    import contextlib
    import io
    import re

    from litetune.metrics import SCORERS

    def squeeze(text: str) -> str:
        return re.sub(r"\s+", " ", text)

    buffer = io.StringIO()
    with contextlib.suppress(SystemExit), contextlib.redirect_stdout(buffer):
        build_parser().parse_args(["verify", "--help"])
    help_text = squeeze(buffer.getvalue())

    tool_call_clause = squeeze(SCORERS["tool-call"].describes.removeprefix("correct means "))
    assert tool_call_clause in help_text

    exact_text_clause = squeeze(
        SCORERS["exact-text"].describes.removeprefix("correct means the generation ")
    )
    assert exact_text_clause in help_text


@pytest.mark.parametrize("scorer_name", ["tool-call", "exact-text"])
def test_the_manifest_records_the_scorer_it_was_run_with(
    tmp_path, capsys, write_split, fake_backends, scorer_name
):
    """Named for the manifest, this used to never read one: the help-text
    checks above compare `--help`'s text to `SCORERS` directly, so
    `scorer.means` could be emptied in the manifest itself and neither would
    notice. This runs `verify` for real and reads the manifest it writes --
    parametrised, since hardcoding `tool-call` here left `exact-text`'s
    manifest entry, or its `describes` string, unchecked by anything.
    """
    from litetune.metrics import SCORERS

    if scorer_name == "tool-call":
        rows = labelled_rows(8)
        texts = correct_texts(rows)
    else:
        rows = [{"prompt": f"classify {i}", "target": f"label_{i}"} for i in range(8)]
        texts = [row["target"] for row in rows]
    fake_backends(texts, texts)
    main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(write_split(rows)),
            "--scorer",
            scorer_name,
            "--json",
        ]
    )
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["scorer"] == {
        "name": scorer_name,
        "means": SCORERS[scorer_name].describes,
        "chosen_by": "--scorer",
    }


def test_main_is_reusable_in_one_process(tmp_path):
    """A sticky module flag made the second call redirect the caller's stdout.

    `_BROKEN_PIPE` was set once and never cleared, so every later `main()` in
    the same process replaced stdout — and under `contextlib.redirect_stdout`,
    which has no descriptor, the attempt raised and turned a good verdict into
    exit 4.
    """
    import contextlib
    import io

    from litetune import cli

    (tmp_path / "m.litertlm").write_text("{}", encoding="utf-8")
    (tmp_path / "d.json").write_text("[]", encoding="utf-8")

    def bundle_into(name: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return main(
                [
                    "bundle",
                    "--output-dir",
                    str(tmp_path / name),
                    "--model",
                    str(tmp_path / "m.litertlm"),
                    "--declarations",
                    str(tmp_path / "d.json"),
                    "--prompt-mode",
                    "prerendered",
                    "--base-model",
                    "g",
                    "--base-model-revision",
                    "r",
                ]
            )

    # Set it first: the flag is what a previous command's closed pipe leaves
    # behind, and a test that never sets it cannot notice that the reset is
    # gone. Removing `_BROKEN_PIPE = False` from `_run` used to leave this
    # green.
    cli._BROKEN_PIPE = True

    assert bundle_into("one") == 2
    assert cli._BROKEN_PIPE is False, "a stale flag silences the next command's output"
    assert bundle_into("two") == 2

    caller = io.StringIO()
    with contextlib.redirect_stdout(caller):
        print("the caller's own output")
    assert "the caller's own output" in caller.getvalue()


def test_every_status_a_bundle_can_carry_has_an_exit_code():
    """`_bundle` maps `RunStatus` through `Status`, and only one direction is
    guarded.

    `test_manifest` asserts `Status` is a subset of `RunStatus`; `manifest.py`
    invites growth in the other direction. One new `RunStatus` member and a
    completed bundle raises into the catch-all as exit 4.
    """
    from litetune.manifest import RunStatus
    from litetune.verify import EXIT_CODES, Status

    for status in RunStatus:
        assert EXIT_CODES[Status(status.value)] in {0, 1, 2, 3, 4}


def test_the_exit_code_table_matches_the_published_one():
    """Pins `EXIT_CODES` whole, not by membership.

    `{0,1,2,3,4}` membership above lets any status swap exit codes with any
    other -- `FAILED_SMOKE` at 2 and `INCONCLUSIVE` at 1 both still pass it --
    so this pins the exact mapping instead. It pins the dict this module
    holds, not the prose in README's Exit codes table: nothing in the suite
    reads `README.md`, so that table can drift out of step with this dict
    without any test here noticing.
    """
    from litetune.verify import EXIT_CODES, Status

    assert EXIT_CODES == {
        Status.PASSED: 0,
        Status.FAILED_SMOKE: 1,
        Status.FAILED_GATE: 1,
        Status.INCONCLUSIVE: 2,
        Status.UNMEASURED: 3,
        Status.FAILED_HARNESS: 4,
        Status.ERROR: 4,
    }


def test_every_outcome_a_stage_can_report_has_an_exit_code():
    from litetune.checks import Outcome
    from litetune.cli import OUTCOME_EXIT_CODES

    for outcome in Outcome:
        assert OUTCOME_EXIT_CODES[outcome] in {0, 1, 4}


def _run_with_a_dead_pipe(argv: list[str], *, break_stderr: bool = False) -> tuple[int, bytes]:
    """Run `argv` with one output stream whose reader is already gone.

    The read end is closed *before* the child starts, so the first write fails
    deterministically. Spawning `head` and waiting for it does not: a payload
    smaller than the pipe buffer is accepted whole, `head` exits afterwards, and
    nothing ever breaks — which is how the first version of this test passed
    against code that had the bug, testing nothing.
    """
    import os
    import subprocess

    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        if break_stderr:
            process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=write_end)
        else:
            process = subprocess.Popen(argv, stdout=write_end, stderr=subprocess.PIPE)
    finally:
        os.close(write_end)
    live = process.stdout if break_stderr else process.stderr
    captured = b""
    if live is not None:
        captured = live.read() or b""
        live.close()
    process.wait(timeout=60)
    return process.returncode, captured


def test_help_to_a_closed_pipe_is_not_a_failure():
    """`litetune verify --help | head` exited 120.

    argparse prints and then raises `SystemExit`, so the write is still in the
    buffer when the guard around `parse_args` would see it; the pipe only breaks
    during the interpreter's own exit flush, where `Py_FinalizeEx` sets status
    120 — a code in neither of this tool's vocabularies, for a request that was
    answered. Flushing inside the guard is what makes it observable.
    """
    import sys as _sys

    for command in (["--help"], ["verify", "--help"], ["bundle", "--help"]):
        returncode, stderr = _run_with_a_dead_pipe(
            [_sys.executable, "-m", "litetune.cli", *command]
        )

        assert returncode == 0, f"{command} exited {returncode}"
        assert b"BrokenPipeError" not in stderr


def test_help_longer_than_the_buffer_to_a_closed_pipe_answers_as_3_11_does(monkeypatch, capsys):
    """argparse 3.10 writes without a guard, so a help text past the stream's
    buffer raised out of `parse_args` and `main` exited 4. Forced here on any
    version by a write that raises as 3.10's does."""
    import argparse

    def closed(self, message, file=None):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(argparse.ArgumentParser, "_print_message", closed)
    monkeypatch.setattr("litetune.cli._silence_streams", lambda: None)
    assert main(["verify", "--help"]) == 0
    from litetune.cli import EXIT_CODES

    assert main(["verify", "--no-such-flag"]) == EXIT_CODES[Status.ERROR]


def test_a_closed_stderr_does_not_turn_a_failure_into_a_pass(tmp_path):
    """The single thing this tool exists to prevent, arriving from inside it.

    The event stream writes progress to stderr. With `2>&1 | head` the reader
    closes it mid-run, and the handler that caught the resulting
    `BrokenPipeError` returned 0 — so `bundle` on a missing model went from
    exit 4 to exit 0. A closed progress channel means the command was
    interrupted, not that it succeeded.
    """
    import subprocess
    import sys as _sys

    (tmp_path / "declarations.json").write_text("[]", encoding="utf-8")

    def bundle_into(name: str) -> list[str]:
        return [
            _sys.executable,
            "-m",
            "litetune.cli",
            "bundle",
            "--output-dir",
            str(tmp_path / name),
            "--model",
            str(tmp_path / "absent.litertlm"),
            "--declarations",
            str(tmp_path / "declarations.json"),
            "--prompt-mode",
            "prerendered",
            "--base-model",
            "g",
            "--base-model-revision",
            "r",
        ]

    intact = subprocess.run(bundle_into("a"), capture_output=True, timeout=120)

    broken, _ = _run_with_a_dead_pipe(bundle_into("b"), break_stderr=True)

    assert intact.returncode == 4
    assert broken == intact.returncode, f"exited {broken}"


def test_a_usage_error_to_a_closed_stderr_keeps_its_code():
    """argparse writes usage errors to stderr; flushing only stdout missed them.

    Left to the interpreter's exit flush, the process exits 120 instead of
    argparse's 2.
    """
    import sys as _sys

    returncode, _ = _run_with_a_dead_pipe(
        [_sys.executable, "-m", "litetune.cli", "not-a-command"], break_stderr=True
    )

    # Not `in (0, 2)`: the first version of this assertion admitted the answer
    # its own name rules out. 4, not argparse's 2, because a usage error is a
    # request litetune will not run -- and 2 is `inconclusive`, a statement
    # about a measurement.
    assert returncode == 4, f"exited {returncode}"


@pytest.mark.parametrize(
    ("platform", "fault", "code"),
    [
        ("win32", OSError(22, "Invalid argument"), 4),
        ("linux", BrokenPipeError(32, "Broken pipe"), 4),
        ("win32", BrokenPipeError(32, "Broken pipe"), 4),
        ("linux", OSError(22, "Invalid argument"), None),
        ("win32", OSError(5, "Access is denied"), None),
    ],
    ids=[
        "windows' closed pipe",
        "a posix closed pipe",
        "a broken pipe on windows",
        "einval on posix is another fault",
        "another windows fault",
    ],
)
def test_a_parser_that_cannot_write_its_usage_still_exits_4(monkeypatch, platform, fault, code):
    """The usage error above, in-process and on any host: Windows reports a
    write to a pipe whose reader has gone as `EINVAL`, not `BrokenPipeError`
    (`Popen._stdin_write`, `Lib/subprocess.py`), and argparse lets it out of
    `parse_args` on 3.10. Read as the closed pipe it is there and nowhere
    else, so POSIX keeps raising what it always raised."""
    from litetune import cli

    class Unwritable:
        def parse_args(self, argv):
            raise fault

    silenced: list[str] = []
    monkeypatch.setattr(cli.sys, "platform", platform)
    monkeypatch.setattr(cli, "build_parser", lambda: Unwritable())
    monkeypatch.setattr(cli, "_silence_streams", lambda: silenced.append("both"))

    if code is None:
        with pytest.raises(OSError) as caught:
            cli.main(["not-a-command"])
        assert caught.value is fault
        assert silenced == []
    else:
        assert cli.main(["not-a-command"]) == code
        assert silenced == ["both"], "nothing may be left buffered for a dead pipe"


def test_a_refusal_to_a_closed_stderr_keeps_its_code():
    """`litetune convert litertlm --model m --output-dir o 2>&1 | head`.

    Forgetting `--recipe` is the refusal `convert`'s own help describes, and its
    message is printed by `main` — *after* the guard that was supposed to cover
    stderr, which sits inside the `try` and cannot see the two handlers that
    follow it. So the flagship refusal still exited 120, the code the previous
    round set out to eliminate.
    """
    import subprocess
    import sys as _sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        argv = [
            _sys.executable,
            "-m",
            "litetune.cli",
            "convert",
            "litertlm",
            "--model",
            "org/nothing",
            "--output-dir",
            f"{tmp}/out",
        ]
        intact = subprocess.run(argv, capture_output=True, timeout=120)
        broken, _ = _run_with_a_dead_pipe(argv, break_stderr=True)

    assert intact.returncode == 4
    # The refusal this is about, not an argparse usage error on the way to it.
    assert b"0.024 exact match" in intact.stderr
    assert broken == intact.returncode, f"exited {broken}"


def test_a_usage_error_does_not_borrow_a_verdict_code():
    """argparse exits 2; here 2 means `inconclusive`.

    So a typo used to produce "the interval does not resolve the threshold" —
    a claim about a measurement that never ran. A malformed command line is a
    request litetune will not run, which is what 4 means everywhere else.
    """
    import subprocess
    import sys as _sys

    for argv in (["not-a-command"], ["verify"], ["prepare", "--bogus"]):
        finished = subprocess.run(
            [_sys.executable, "-m", "litetune.cli", *argv], capture_output=True, timeout=60
        )
        assert finished.returncode == 4, f"{argv} exited {finished.returncode}"

    helped = subprocess.run(
        [_sys.executable, "-m", "litetune.cli", "--help"], capture_output=True, timeout=60
    )
    assert helped.returncode == 0


def _stop_token_argv(tmp_path, *extra, base_model="google/functiongemma-270m-it"):
    model = tmp_path / "model.litertlm"
    model.write_bytes(b"artifact")
    declarations = tmp_path / "tools.json"
    declarations.write_text("[]", encoding="utf-8")
    return [
        "bundle",
        "--output-dir",
        str(tmp_path / "bundle"),
        "--model",
        str(model),
        "--declarations",
        str(declarations),
        "--prompt-mode",
        "prerendered",
        "--base-model",
        base_model,
        "--base-model-revision",
        "1234567890abcdef1234567890abcdef12345678",
        *extra,
    ]


def _stop_token_contract(tmp_path):
    return json.loads((tmp_path / "bundle" / "contract.json").read_text(encoding="utf-8"))


def test_the_family_stop_token_supplements_the_recorded_one(tmp_path):
    """Both, in that order: what the model emits, then where the app takes over."""
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"turn_terminator": {"text": "<end_of_turn>", "source": "chat template"}}),
        encoding="utf-8",
    )
    main(_stop_token_argv(tmp_path, "--train-metrics", str(metrics)))

    contract = _stop_token_contract(tmp_path)
    assert contract["stop_tokens"] == ["<end_of_turn>", "<start_function_response>"]
    notes = " ".join(contract["notes"])
    assert "litetune added the stop token(s) <start_function_response>" in notes
    assert "recorded terminator" in notes, "the trained one must stay attributed to the run"


def test_gemma_4_bundles_declare_the_stop_tokens_the_family_carries(tmp_path):
    """Declaring a family's stop tokens completes the contract, not the artifact.

    `models.RULES` gained Gemma 4's `<turn|>` and `<|tool_response>` so that
    scoring would trim them, and the same tuple reaches `contract.json` through
    `stop_tokens_for`. That is shipped output -- a consumer reading the contract
    rather than parsing the bundle is now told where the turn ends -- so it is
    asserted here instead of riding along as a side effect of a scoring change.

    The recorded terminator is one the family also declares, which is the case
    the de-duplication in `cli` exists for: `<turn|>` is not added twice, and
    only what litetune actually contributed is named in the notes.
    """
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"turn_terminator": {"text": "<turn|>", "source": "chat template"}}),
        encoding="utf-8",
    )
    main(
        _stop_token_argv(
            tmp_path, "--train-metrics", str(metrics), base_model="google/gemma-4-E2B-it"
        )
    )

    contract = _stop_token_contract(tmp_path)
    assert contract["stop_tokens"] == ["<turn|>", "<|tool_response>"]
    notes = " ".join(contract["notes"])
    assert "litetune added the stop token(s) <|tool_response>" in notes
    assert "<turn|>, <|tool_response>" not in notes, "the recorded one was not litetune's to add"


def test_a_family_stop_token_alone_says_the_trained_one_is_unrecorded(tmp_path):
    """Supplementing is not substituting.

    With no run and no `--stop-token`, the family's terminator would be the only
    one declared -- a bundle that tells the runtime where the application takes
    over but not where the turn ends. That is worse than declaring nothing,
    because it looks specified, so it is said out loud.
    """
    main(_stop_token_argv(tmp_path))

    contract = _stop_token_contract(tmp_path)
    assert contract["stop_tokens"] == ["<start_function_response>"]
    notes = " ".join(contract["notes"])
    assert "the terminator the model was actually trained to emit is unrecorded" in notes


def test_an_unrecorded_wire_convention_is_a_named_limitation(tmp_path):
    """A consumer that has to guess is told it has to guess."""
    main(_stop_token_argv(tmp_path))
    report = json.loads((tmp_path / "bundle" / "report.json").read_text(encoding="utf-8"))
    limitation = [line for line in report["limitations"] if "--wire-convention" in line]
    assert limitation, "an unrecorded convention must be reported, not silently omitted"
    assert "0.019-0.036" in limitation[0], "the cost of guessing wrong belongs in the text"


def test_a_recorded_wire_convention_raises_no_limitation(tmp_path):
    main(_stop_token_argv(tmp_path, "--wire-convention", "template_dictsort"))
    contract = _stop_token_contract(tmp_path)
    report = json.loads((tmp_path / "bundle" / "report.json").read_text(encoding="utf-8"))
    assert contract["wire_convention"] == "template_dictsort"
    assert not [line for line in report["limitations"] if "--wire-convention" in line]


def test_version_is_a_flag_and_not_an_abbreviation_of_verbose(capsys):
    """`litetune --version` is the first thing a new user types.

    It used to match `--verbose` through argparse's prefix abbreviation: the
    flag silently switched on debug logging and the user was then told they had
    not named a command. Declaring `--version` answers the question and removes
    the collision.
    """
    from litetune._version import __version__

    # `main` converts argparse's SystemExit into a return code -- the same path
    # that keeps `litetune --help | head` from exiting 120 on a closed pipe.
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"litetune {__version__}"


def test_verbose_still_needs_a_command(capsys):
    """`--verbose` modifies a run; it does not constitute one."""
    assert main(["--verbose"]) == 4
    assert "required: command" in capsys.readouterr().err


def test_convert_names_the_gpu_state_of_every_artifact(toolchain, tmp_path, capsys):
    """This suite's fake has no bundle builder, so the repack cannot be made:
    the export still passes, the line says CPU-only, and the note says why. A
    bundle without the key and one with it are otherwise indistinguishable."""
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/functiongemma-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "GPU activations not set: an app that passes none gets F16 on the GPU" in captured.out
    assert "No module named 'litert_lm_builder'" in captured.out, "the reason reaches the console"
    assert "prefer_activation_type could not be written" in captured.out


def test_convert_json_records_gpu_activation(toolchain, tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/functiongemma-270m-it",
            "--output-dir",
            str(tmp_path / "out"),
            "--recipe",
            "dynamic_wi8_afp32",
            "--json",
        ]
    )
    assert code == 0
    manifest = json.loads(capsys.readouterr().out)
    (export,) = manifest["exports"]
    assert export["gpu_activation"] is None
    assert export["gpu_activation_state"] == "unset"
    assert export["gpu_activation_note"]


@pytest.mark.parametrize(
    "declared, expect",
    [
        ("fp32", "GPU activations fp32 —"),
        ("fp16", "GPU activations fp16 (declared upstream, not fp32)"),
        ("fp32_fp16", "GPU activations fp32_fp16 (declared upstream, not fp32)"),
        (None, "GPU activations not set: an app that passes none gets F16 on the GPU"),
    ],
)
def test_the_convert_line_marks_an_upstream_declaration(declared, expect, tmp_path):
    """The console line is what a person reads. `fp16` is the fault itself and
    must not read the same as the good case. This suite's toolchain fake has no
    builder, so the line is tested directly rather than through `convert`."""
    from litetune.checks import Check
    from litetune.cli import _artifact_line
    from litetune.export import RecipeExport

    export = RecipeExport(
        recipe="dynamic_wi8_afp32",
        check=Check.passed("export dynamic_wi8_afp32", "x"),
        artifact=tmp_path / "model.litertlm",
        artifact_bytes=4096,
        shipped_bytes=4096,
        seconds=1.0,
        gpu_activation=declared,
    )

    assert expect in _artifact_line(export)


def test_the_verify_summary_prints_the_reasoning_count_for_each_side():
    from litetune.cli import summarise

    lines = summarise(
        {
            "status": "passed",
            "measurements": {
                "candidate": {
                    "reasoning_removed": {
                        "generations_with_reasoning": 3,
                        "over_generations_that_ran": 40,
                    }
                },
                "reference": {
                    "reasoning_removed": {
                        "generations_with_reasoning": 0,
                        "over_generations_that_ran": 40,
                    }
                },
            },
        }
    )
    assert "  reasoning removed before scoring: candidate 3 of 40, reference 0 of 40" in lines


def test_the_verify_summary_says_how_much_reasoning_never_closed():
    from litetune.cli import summarise

    lines = summarise(
        {
            "status": "passed",
            "measurements": {
                "candidate": {
                    "reasoning_removed": {
                        "generations_with_reasoning": 3,
                        "generations_with_unclosed_reasoning": 5,
                        "over_generations_that_ran": 40,
                    }
                }
            },
        }
    )
    assert "  reasoning removed before scoring: candidate 3 of 40 (5 never closed)" in lines


def test_the_tune_summary_says_when_the_mode_was_never_decided(monkeypatch, tmp_path, capsys):
    # The line a user reads after a run that stopped before the decision. Both
    # branches ran under existing tests; neither was asserted, so either could
    # print the other's sentence.
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.tune import TuneResult

    def fake_run_tune(request, events=None):
        return TuneResult(request=request, checks=CheckSet(name="train"))

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    main(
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

    assert "prompt mode not decided" in capsys.readouterr().out


def test_convert_help_names_the_recipe_litetune_defines(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["convert", "litertlm", "--help"])
    # Whitespace collapsed: argparse wraps help text, so a phrase that reaches
    # the user still breaks across lines in the captured output.
    out = " ".join(capsys.readouterr().out.split())
    assert "dynamic_wi4b32_emb8_afp32" in out
    # The catalogue's own one-line description reaches the user, the way the
    # scorer help is held to `SCORERS`' `describes`.
    assert "int4 weights in blocks of 32 with int8 embeddings, and under convert" in out


def test_bundle_takes_the_declarations_digest_from_the_training_record(tmp_path, deliverable):
    """`tune` records which declarations the model was trained against. A
    bundle given those carries that digest in its contract."""
    from litetune.storage import hash_file

    model, declarations = deliverable
    metrics = _train_metrics(tmp_path, declarations_sha256=hash_file(declarations))

    main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text(encoding="utf-8"))
    assert contract["declarations_sha256"] == hash_file(declarations)


def test_bundle_refuses_declarations_the_model_was_not_trained_against(
    tmp_path, deliverable, capsys
):
    """The same weights against a different tool list are a different model to
    the caller. The training record says which list; a bundle shipping another
    is refused rather than packaged."""
    model, declarations = deliverable
    metrics = _train_metrics(tmp_path, declarations_sha256="sha256:" + "0" * 64)

    code = main(_bundle_argv(tmp_path, model, declarations, "--train-metrics", str(metrics)))

    assert code != 0
    report = json.loads((tmp_path / "bundle" / "report.json").read_text(encoding="utf-8"))
    failed = [c for c in report["checks"]["checks"] if c["outcome"] == "failed"]
    assert any("different tool list" in c["detail"] for c in failed)


def test_the_summary_says_which_path_ran_and_prints_both_modes():
    """Found in review: the grammar-off number was printed as "candidate", the
    grammar-on number and the grammar's effect not at all, and nothing said which
    path had run."""
    from litetune.cli import summarise

    def score(value):
        return {"score": {"exact_match": {"value": value, "ci95": 0.02, "n": 640}}}

    lines = summarise(
        {
            "status": "passed",
            "harness": {"tool_path_selection": {"tool_path": True, "why": "w"}},
            "tool_path": {
                "modes": {"unconstrained": score(0.9125), "constrained": score(0.7422)},
                "grammar_effect": {
                    "available": True,
                    "value": 0.17,
                    "ci95": 0.03,
                    "resolved": True,
                },
            },
        }
    )
    text = "\n".join(lines)

    assert "path: tool path" in text
    assert "grammar off: the candidate above, the runtime's default: 0.9125" in text
    assert "grammar on: what an application that enables it gets: 0.7422" in text
    # Grammar on scored lower, so the grammar lowered the score; the manifest's
    # +0.17 printed bare read as a gain.
    assert "grammar_effect: the grammar lowered the score by 0.1700" in text


def test_the_grammar_effect_states_its_interval_the_way_it_states_its_value():
    from litetune.cli import summarise

    def said(value, low, high):
        effect = {"available": True, "value": value, "ci95": 0.07, "low": low, "high": high}
        return "\n".join(summarise({"status": "passed", "tool_path": {"grammar_effect": effect}}))

    # Grammar off minus grammar on: -0.1 is a grammar that raised the score by 0.1.
    assert "raised the score by 0.1000 [+0.0552, +0.1744]" in said(-0.1, -0.1744, -0.0552)
    assert "lowered the score by 0.1000 [+0.0552, +0.1744]" in said(0.1, 0.0552, 0.1744)


def test_the_constrained_cost_is_shown_by_its_ends():
    from litetune.cli import summarise

    cost = {"value": 0.0078, "ci95": 0.0103, "low": 0.0018, "high": 0.0182}
    constrained = {
        "available": True,
        "candidate": {"exact_match": {"value": 0.9, "ci95": 0.02, "n": 640}},
        "conversion_cost": cost,
    }
    text = "\n".join(
        summarise({"status": "passed", "structured_output": {"constrained": constrained}})
    )
    assert "against the reference 0.0078 [+0.0018, +0.0182]" in text


@pytest.mark.parametrize(
    "value, said",
    [
        (0.17, "the grammar lowered the score by 0.1700 ±0.0300"),
        (-0.05, "the grammar raised the score by 0.0500 ±0.0300"),
        # Found in review: the measured run's case printed "did not change the
        # score by 0.0000".
        (0.0, "the grammar did not change the score ±0.0300"),
    ],
)
def test_the_grammar_effect_says_which_way_it_moved_the_score(value, said):
    from litetune.cli import summarise

    lines = summarise(
        {
            "status": "passed",
            "tool_path": {
                "grammar_effect": {
                    "available": True,
                    "value": value,
                    "ci95": 0.03,
                    "resolved": False,
                }
            },
        }
    )

    assert f"grammar_effect: {said}  (unresolved at this sample size)" in "\n".join(lines)


def test_the_summary_says_when_the_grammar_on_run_was_not_made():
    from litetune.cli import summarise

    lines = summarise(
        {
            "status": "passed",
            "harness": {"tool_path_selection": {"tool_path": False, "why": "w"}},
            "tool_path": {
                "modes": {
                    "unconstrained": {
                        "score": {"exact_match": {"value": 0.9, "ci95": 0.02, "n": 640}}
                    },
                    "constrained": {"available": False, "reason": "no SentencePiece tokenizer"},
                },
                "grammar_effect": {"available": False, "reason": "not measured"},
            },
        }
    )
    text = "\n".join(lines)

    assert "path: text path" in text
    assert "grammar on: not measured" in text
    # Found in review: the grammar-off line said "the candidate above" when no
    # candidate line had been printed; a mode not measured is named alone.
    off = summarise(
        {
            "status": "failed_harness",
            "tool_path": {"modes": {"unconstrained": {"available": False, "reason": "r"}}},
        }
    )
    assert "  grammar off: not measured — r" in off
    assert "no SentencePiece tokenizer" in text
    assert "grammar_effect" not in text


def test_the_verify_declarations_help_says_which_checkpoints_need_them():
    """Found in review: it said any checkpoint that recorded declarations needs
    them; only a runtime_rendered one does."""
    from litetune.cli import build_parser

    verify = build_parser()._subparsers._group_actions[0].choices["verify"]
    (action,) = [a for a in verify._actions if "--declarations" in a.option_strings]

    assert "runtime_rendered checkpoint recorded declarations" in action.help
    assert "A prerendered checkpoint's prompts carry the tool list already" in action.help


# -- which runtime a bundle's numbers came from -------------------------------


_CPU = {"machine": "x86_64", "model": "AMD EPYC 7B12", "flags": ["avx2", "fma"], "count": 32}


def _manifest_measured_on(engine: dict) -> dict:
    engine = {"engine": "litert-lm", "cpu": _CPU, **engine}
    return {"measurements": {"candidate": {"available": True, "engine": engine}}}


def test_a_bundle_names_the_runtime_its_measurements_were_taken_on_not_its_own_pin():
    """A 0.1.9 manifest was measured on litert-lm 0.16.1; packed by a litetune
    pinning 0.17.1 it used to record 0.17.1, and the two do not give the same
    answers."""
    manifest = _manifest_measured_on({"runtime_version": "0.16.1"})

    established, notes = _runtime_established(manifest, {"litert-lm": "0.17.1", "numpy": "2.0.2"})

    assert established == {
        "litert-lm": "0.16.1",
        "numpy": "2.0.2",
        "cpu": "AMD EPYC 7B12",
        "cpu_features": "avx2 fma",
    }
    (note,) = notes
    assert "taken on litert-lm 0.16.1, and this litetune pins 0.17.1" in note


def test_the_manifests_runtime_pin_stands_in_when_it_read_no_version():
    """A 0.1.9 text-path manifest recorded only its requirements."""
    manifest = _manifest_measured_on({"requirements": ["litert-lm==0.16.1", "numpy==2.0.2"]})

    assert runtime_from_verify(manifest) == "0.16.1"


def test_a_manifest_that_names_no_runtime_is_said_to_name_none():
    established, notes = _runtime_established(_manifest_measured_on({}), {"litert-lm": "0.17.1"})

    assert established == {
        "litert-lm": "0.17.1",
        "cpu": "AMD EPYC 7B12",
        "cpu_features": "avx2 fma",
    }
    (note,) = notes
    assert "does not record which litert-lm" in note


def test_a_bundle_measured_on_its_own_pin_says_nothing_more():
    manifest = _manifest_measured_on({"runtime_version": "0.17.1"})

    assert _runtime_established(manifest, {"litert-lm": "0.17.1"}) == (
        {"litert-lm": "0.17.1", "cpu": "AMD EPYC 7B12", "cpu_features": "avx2 fma"},
        (),
    )
    assert _runtime_established({}, {"litert-lm": "0.17.1"}) == ({"litert-lm": "0.17.1"}, ())


def test_a_candidate_that_is_not_litert_lm_is_not_read_as_a_litert_lm_version():
    """Found in review: a transformers candidate's own version was recorded as
    the litert-lm the bundle was established against."""
    manifest = {
        "measurements": {
            "candidate": {"engine": {"engine": "transformers", "runtime_version": "4.57.0"}}
        }
    }

    assert runtime_from_verify(manifest) is None
    assert _runtime_established(manifest, {"litert-lm": "0.17.1"}) == ({"litert-lm": "0.17.1"}, ())


def test_a_current_manifest_that_could_not_read_its_runtime_is_not_stamped_with_the_pin():
    """Found in review: the key present and null means the driver was asked
    and could not say; the pin beside it is what was asked for, not what ran."""
    manifest = _manifest_measured_on(
        {"runtime_version": None, "requirements": ["litert-lm==0.17.1"]}
    )

    assert runtime_from_verify(manifest) is None
    established, notes = _runtime_established(manifest, {"litert-lm": "0.17.1"})
    (note,) = notes
    assert "does not record which litert-lm" in note


def test_a_bundle_names_the_cpu_its_numbers_were_computed_on():
    """The CPU model changes the arithmetic as much as the runtime version does,
    so it is established alongside it -- and said when it is missing."""
    with_cpu = _manifest_measured_on({"runtime_version": "0.17.1"})
    established, notes = _runtime_established(with_cpu, {"litert-lm": "0.17.1"})
    assert established["cpu"] == "AMD EPYC 7B12" and notes == ()

    without = _manifest_measured_on({"runtime_version": "0.17.1", "cpu": None})
    established, notes = _runtime_established(without, {"litert-lm": "0.17.1"})
    assert "cpu" not in established
    (note,) = notes
    assert "does not record which CPU model" in note


def test_a_pin_only_manifest_is_said_to_be_pinned_not_read():
    """Found in review: a 0.1.9 manifest's pin was stated as the runtime the
    numbers were taken on, with no word that it was only what was asked for."""
    manifest = _manifest_measured_on({"requirements": ["litert-lm==0.17.1"]})

    established, notes = _runtime_established(manifest, {"litert-lm": "0.17.1"})

    assert established["litert-lm"] == "0.17.1"
    (note,) = notes
    assert "records its runtime pin" in note


def test_the_version_the_driver_read_wins_over_the_pin():
    """What ran, not what was asked for; found by mutation, no fixture had both."""
    manifest = _manifest_measured_on(
        {"runtime_version": "0.16.1", "requirements": ["litert-lm==0.17.1"]}
    )

    assert runtime_from_verify(manifest) == "0.16.1"


def test_a_bundle_names_the_cpus_features_beside_its_name():
    """One Intel name has been seen with AVX-512 and without it, so the name
    alone does not say two bundles were measured on the same CPU."""
    manifest = _manifest_measured_on(
        {
            "runtime_version": "0.17.1",
            "cpu": {"model": "Intel(R) Xeon(R) CPU @ 2.20GHz", "flags": ["avx2", "avx512f"]},
        }
    )

    established, _ = _runtime_established(manifest, {"litert-lm": "0.17.1"})

    assert established["cpu"] == "Intel(R) Xeon(R) CPU @ 2.20GHz"
    assert established["cpu_features"] == "avx2 avx512f"
    no_flags = _manifest_measured_on(
        {"runtime_version": "0.17.1", "cpu": {"model": "Apple M4 Pro"}}
    )
    assert "cpu_features" not in _runtime_established(no_flags, {"litert-lm": "0.17.1"})[0]


def test_the_decision_summary_puts_a_resolved_cost_under_the_status():
    from litetune.cli import summarise_decision
    from litetune.metrics import COST_RESOLVED

    loud = f"{COST_RESOLVED}: the runtime loses 0.2 of decision accuracy"
    lines = summarise_decision({"status": "passed", "limitations": ["a note", loud]})
    assert lines[:2] == ["status: passed", f"  ⚠ {loud}"]
    assert "  note: a note" in lines and f"  note: {loud}" not in lines


@pytest.mark.parametrize(("trained", "expected"), [("passed", 4), ("failed", 1)])
def test_a_tune_report_that_cannot_be_written_still_shows_the_training_outcome(
    monkeypatch, tmp_path, capsys, trained, expected
):
    """Codex 2026-12-17: writing tune.json failed after training, and the result was never
    printed. The outcome is printed; the unwritten report is could-not-check beside it, and a
    run that failed still exits 1."""
    import json as json_module

    from litetune import cli
    from litetune.checks import Check, CheckSet
    from litetune.tune import TuneResult

    def fake_run_tune(request, events=None):
        checks = CheckSet(name="train")
        made = Check.passed if trained == "passed" else Check.failed
        checks.add(made("training run", "faked"))
        return TuneResult(request=request, checks=checks, run_id="r")

    def no_space(result, path=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "run_tune", fake_run_tune)
    monkeypatch.setattr(cli, "write_report", no_space)
    code = main(
        [
            "tune",
            "--model",
            "m",
            "--data",
            str(tmp_path / "d.jsonl"),
            "--output-dir",
            str(tmp_path / "run"),
            "--json",
        ]
    )

    captured = capsys.readouterr()
    report = json_module.loads(captured.out)
    assert report["outcome"] == trained
    assert any("tune.json could not be written" in text for text in report["limitations"])
    assert "No space left on device" in captured.err
    assert code == expected


def test_the_decision_summary_prints_a_threshold_just_under_one_as_such():
    """Audit 2026-12-17: 0.99995 printed as "abstain below 1.0000", which reads as refusing
    everything."""
    from litetune.cli import summarise_decision

    manifest = {
        "status": "passed",
        "decision": {
            "decision": {"type": "choice", "options": [{"id": "a"}, {"id": "b"}]},
            "fit": {
                "temperature": 1.0,
                "abstain_below": 0.9999537417177994,
                "rule": "error_budget",
            },
        },
    }
    (line,) = [t for t in summarise_decision(manifest) if "abstain below" in t]
    assert "abstain below 0.999954 (error_budget)" in line


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (["--lora-slots", "4"], "a LoRA base is shared by adapters of other tasks"),
        (["--for-base", "google/gemma-3-270m-it"], "a LoRA base is shared by adapters"),
        (["--npu", "SM8750"], "which --npu does not build"),
        ([], None),
    ],
)
def test_convert_litertlm_refuses_int4_tuned_where_it_cannot_be_made(tmp_path, extra, said):
    from litetune.cli import _tuned_int4_problem

    model = tmp_path / "model"
    model.mkdir()
    args = build_parser().parse_args(
        [
            "convert",
            "litertlm",
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "o"),
            "--recipe",
            "int4-tuned",
            *extra,
        ]
    )
    problem = _tuned_int4_problem(args)
    assert (problem is None) if said is None else (said in problem)


def test_convert_litertlm_refuses_int4_tuned_for_a_vla_policy(tmp_path):
    from litetune.cli import _tuned_int4_problem
    from litetune.vla_dataset import POLICY_TYPES

    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "config.json").write_text(json.dumps({"type": sorted(POLICY_TYPES)[0]}))
    args = build_parser().parse_args(
        [
            "convert",
            "litertlm",
            "--model",
            str(policy),
            "--output-dir",
            str(tmp_path / "o"),
            "--recipe",
            "int4-tuned",
        ]
    )
    assert "is for language models" in _tuned_int4_problem(args)


def test_tune_method_help_names_quantized_base() -> None:
    """`tune --help`'s `--method` line points at the QLoRA choice, which the site names too."""
    import argparse

    from litetune.cli import build_parser

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    tune = sub.choices["tune"]
    method = next(a for a in tune._actions if "--method" in a.option_strings)
    assert method.help is not None
    assert "--quantized-base" in method.help


@pytest.mark.parametrize("fmt", ["litertlm", "tflite", "onnx"])
def test_the_convert_timeout_help_gives_a_whispers_default(fmt, capsys):
    from litetune import cli as cli_module
    from litetune import stt_litert, stt_onnx

    assert stt_litert.DEFAULT_TIMEOUT_S == stt_onnx.DEFAULT_TIMEOUT_S
    assert stt_litert.DEFAULT_TIMEOUT_S == cli_module.WHISPER_TIMEOUT_S
    with pytest.raises(SystemExit):
        build_parser().parse_args(["convert", fmt, "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Whisper's whole" in text and str(stt_litert.DEFAULT_TIMEOUT_S) in text


def test_int4_recipes_one_gptq_run_cannot_serve_are_refused_without_a_traceback(tmp_path, capsys):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    argv = ["convert", "litertlm", "--model", str(checkpoint), "--output-dir", str(tmp_path / "o")]
    code = main([*argv, "--recipe", "int4", "--recipe", "dynamic_wi4b32_afp32", "--no-provision"])
    err = capsys.readouterr().err
    assert "one GPTQ run serves every int4 recipe" in err, err
    assert "Traceback" not in err, err
    assert code == 4
