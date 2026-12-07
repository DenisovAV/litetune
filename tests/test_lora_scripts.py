"""`scripts/lora_switch.py` and `scripts/lora_parity.py` refuse to report on a file never applied.

Both measure a base with a LoRA file attached; a runtime that did not apply
the file would hand back the base's own scores, and the timings or the parity
would describe the base alone. Neither script is a litetune module, so each is
loaded from its path; `lora_switch` gets a stand-in `litert_lm`, `lora_parity`
has its runtime and file readers replaced.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# lora_switch
# ---------------------------------------------------------------------------


def fake_litert_lm(shift_by_path: dict[str, float]) -> types.ModuleType:
    """A `litert_lm` whose sessions score the target `shift_by_path[file]` nats above the base."""
    module = types.ModuleType("litert_lm")

    class LoraConfig:
        def __init__(self, lora_path: str) -> None:
            self.lora_path = lora_path

    class LoraRankConfig:
        def __init__(self, lora_rank: int) -> None:
            self.lora_rank = lora_rank

    class Session:
        def __init__(self, shift: float) -> None:
            self.shift = shift

        def __enter__(self) -> Session:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def run_prefill(self, prompts: list[str]) -> None:
            return None

        def run_text_scoring(self, targets: list[str], store_token_lengths: bool) -> Any:
            return SimpleNamespace(token_scores=[[-1.0 + self.shift, -2.0 + self.shift]])

    class Engine:
        def __init__(self, path: str, backend: Any, cache_dir: str, lora_rank_config: Any):
            self.path = path

        def __enter__(self) -> Engine:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def create_session(
            self, apply_prompt_template: bool, lora_config: LoraConfig | None = None
        ) -> Session:
            return Session(shift_by_path[lora_config.lora_path] if lora_config else 0.0)

    module.LoraConfig = LoraConfig  # type: ignore[attr-defined]
    module.LoraRankConfig = LoraRankConfig  # type: ignore[attr-defined]
    module.Engine = Engine  # type: ignore[attr-defined]
    module.Backend = SimpleNamespace(CPU=lambda thread_count: ("cpu", thread_count))  # type: ignore[attr-defined]
    return module


def run_switch(monkeypatch, tmp_path: Path, shifts: dict[str, float]) -> tuple[int, Path]:
    monkeypatch.setitem(sys.modules, "litert_lm", fake_litert_lm(shifts))
    switch = load("lora_switch")
    out = tmp_path / "switch.json"
    argv = ["lora_switch.py", "--base", "b.litertlm", "--rank", "16", "--rounds", "2"]
    for path in shifts:
        argv += ["--lora", path]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    return switch.main(), out


def test_switching_between_applied_files_is_reported(monkeypatch, tmp_path, capsys):
    code, out = run_switch(monkeypatch, tmp_path, {"a.lora": 0.25, "b.lora": 0.5})

    assert code == 0, capsys.readouterr().err
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["threads"] == 4
    assert len(report["steps"]) == 2 * 3
    assert all(len(step["scores"]) == 2 for step in report["steps"])
    assert report["summary"]["switch_session_ms_median"] is not None


def test_the_memory_an_adapter_adds_is_measured_after_the_first_prefill(
    monkeypatch, tmp_path, capsys
):
    """The base-only session goes first, and its prefill's own allocations are not the file's:
    on Qwen3.5-0.8B (2026-12-07) the first prefill raised the high-water mark by 391 MiB and the
    adapter's first use by 15 more."""
    readings = iter([16.0, 2290.0, 2681.0, 2696.0, 2696.0, 2696.0])
    monkeypatch.setitem(sys.modules, "litert_lm", fake_litert_lm({"a.lora": 0.25}))
    switch = load("lora_switch")
    monkeypatch.setattr(switch, "peak_mib", lambda: next(readings))
    out = tmp_path / "switch.json"
    argv = ["lora_switch.py", "--base", "b", "--rank", "16", "--rounds", "2", "--lora", "a.lora"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])

    assert switch.main() == 0, capsys.readouterr().err

    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]
    assert summary["first_prefill_mib"] == 391.0
    assert summary["per_adapter_mib"] == 15.0


def test_a_file_that_scores_as_the_base_alone_fails_the_run(monkeypatch, tmp_path, capsys):
    code, out = run_switch(monkeypatch, tmp_path, {"a.lora": 0.25, "b.lora": 0.0})

    assert code == 1
    err = capsys.readouterr().err
    assert "a LoRA file was not applied" in err
    assert "round 0, b.lora" in err and "round 1, b.lora" in err
    assert "a.lora" not in err
    assert not out.exists()


# ---------------------------------------------------------------------------
# lora_parity
# ---------------------------------------------------------------------------


def run_parity(monkeypatch, tmp_path: Path, lora_report: dict[str, Any] | None) -> int:
    parity = load("lora_parity")
    reference = tmp_path / "reference"
    reference.mkdir()
    record = {"decision": {}, "turn_terminator": {"text": "<end_of_turn>"}}
    (reference / "litetune.json").write_text(json.dumps(record), encoding="utf-8")

    def score_run(script: str, spec: dict[str, Any], **kwargs: Any) -> Any:
        adapter = "lora_file" in spec
        return SimpleNamespace(
            failure=None,
            scores={0: [[-1.0], [-2.0]], 1: [[-2.5], [-0.5]]},
            report={"lora": lora_report} if adapter and lora_report is not None else {},
            ms={0: 1.0, 1: 1.0},
        )

    monkeypatch.setattr(parity, "decision_from", lambda raw, where: SimpleNamespace(ids=["a", "b"]))
    monkeypatch.setattr(
        parity,
        "read_decision_rows",
        lambda path, decision: SimpleNamespace(prompts=["p0", "p1"], targets=[0, 1]),
    )
    monkeypatch.setattr(
        parity, "run_script", lambda env, script, spec, **kw: score_run(script, spec)
    )
    monkeypatch.setattr(
        parity.lora_export, "read_base_section", lambda path: {"rank": 4, "recipe": "none"}
    )
    monkeypatch.setattr(parity.lora, "read_adapter", lambda path: None)
    monkeypatch.setattr(parity.lora, "check_adapter_file", lambda adapter, base: [])
    monkeypatch.setattr(
        parity.devices, "runtime_cpu_threads", lambda threads: SimpleNamespace(used=threads)
    )
    argv = ["lora_parity.py", "--merged", "m.litertlm", "--base", "b.litertlm"]
    argv += ["--lora-file", "a.lora", "--reference", str(reference), "--data", "held.jsonl"]
    argv += ["--rows", "0", "--out", str(tmp_path / "parity.json")]
    monkeypatch.setattr(sys, "argv", argv)
    return parity.main()


@pytest.mark.parametrize(
    "lora_report",
    [
        None,
        {"effect_nats": 0.0, "repeat_nats": 0.0},
        {"effect_nats": None, "repeat_nats": 0.0},
        {"effect_nats": 0.25},
    ],
    ids=["no-record", "zero", "none", "no-repeat"],
)
def test_parity_on_a_file_not_shown_bound_exits_non_zero(
    monkeypatch, tmp_path, capsys, lora_report
):
    assert run_parity(monkeypatch, tmp_path, lora_report) == 4

    assert "the adapter run" in capsys.readouterr().err
    assert not (tmp_path / "parity.json").exists()


def test_parity_on_a_bound_file_is_written(monkeypatch, tmp_path, capsys):
    code = run_parity(monkeypatch, tmp_path, {"effect_nats": 0.25, "repeat_nats": 0.0})

    assert code == 0, capsys.readouterr().err
    written = json.loads((tmp_path / "parity.json").read_text(encoding="utf-8"))
    assert written["lora_effect_nats"] == 0.25
    assert written["lora_repeat_nats"] == 0.0
