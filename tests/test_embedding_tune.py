"""`tune` for google/embeddinggemma-2, with no torch and no model in this process.

`StageEnv.run` is faked by `FakeEmbedToolchain`, this file's own: it answers
the device probe and, for the training script, reads the spec the stage wrote and
writes what a real run would -- a checkpoint directory and the metrics -- or
refuses, exits non-zero, times out. The script's helpers import nothing and are
`exec`'d here against plain values.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import planting
import pytest
from conftest import machine, mark_provisioned, probe_answer, progress_records, write_progress

from litetune import envs, models, wheels
from litetune.checks import Outcome
from litetune.cli import main
from litetune.decisions import Decision, Option
from litetune.embedding_tune import (
    _EMBED_TRAIN_SCRIPT,
    DATA_CHECK,
    DECIDER_PREFIX,
    DIRECTION,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_TYPE,
    EMBEDDING_REVISION,
    MODEL_CHECK,
    PROMPT_NAME,
    RECIPE,
    REFUSED_EXIT,
    EmbeddingRecord,
    EmbeddingTuneError,
    EmbeddingTuneRequest,
    LabelledText,
    labels_for,
    read_embedding_record,
    run_embedding_tune,
    write_embedding_record,
)
from litetune.tune import DEVICE_CHECK, ENV_CHECK, TRAINING_CHECK

# ---------------------------------------------------------------------------
# A fake EMBED_TRAIN environment
# ---------------------------------------------------------------------------


@dataclass
class FakeEmbedToolchain:
    """Stands in for `envs.StageEnv.run`: the device probe, then the training script."""

    probe_device: str | None = "cpu"
    probe_fields: dict[str, Any] = field(default_factory=dict)
    returncode: int = 0
    stderr: str = ""
    write_model: bool = True
    write_metrics: bool = True
    refuse_with: str | None = None
    raises: BaseException | None = None
    head_accuracy: float = 0.75
    metrics_overrides: dict[str, Any] = field(default_factory=dict)
    # What the fake script appends to `progress_out` while it "trains": by
    # default `conftest.progress_records` for the recipe's epochs and steps; a
    # string replaces that verbatim, "" writes none.
    progress_text: str | None = None
    specs: list[dict[str, Any]] = field(default_factory=list)
    calls: list[list[str]] = field(default_factory=list)
    child_envs: list[dict[str, str] | None] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.calls.append(list(args))
        if len(args) >= 2 and args[1] == "-c":
            stdout = probe_answer(self.probe_device, **self.probe_fields) + "\n"
            return subprocess.CompletedProcess(args, 0, stdout, "")
        self.child_envs.append(kwargs.get("env"))
        if self.raises is not None:
            raise self.raises
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        out = Path(spec["metrics_out"])
        if self.refuse_with is not None:
            out.write_text(json.dumps({"refused": self.refuse_with}), encoding="utf-8")
            return subprocess.CompletedProcess(args, REFUSED_EXIT, "", self.refuse_with)
        if self.progress_text is None:
            rows = Path(spec["train_rows"]).read_text(encoding="utf-8").splitlines()
            batch, epochs = spec["recipe"]["batch_size"], spec["recipe"]["epochs"]
            write_progress(spec, progress_records(epochs, epochs * -(-len(rows) // batch)))
        else:
            write_progress(spec, self.progress_text)
        if self.write_model:
            model_dir = Path(spec["model_dir"])
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {"model_type": EMBEDDING_MODEL_TYPE, "architectures": ["EmbeddingGemma2Model"]}
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_bytes(b"\0" * 16)
        if self.write_metrics:
            train = Path(spec["train_rows"]).read_text(encoding="utf-8").splitlines()
            heldout = Path(spec["heldout_rows"]).read_text(encoding="utf-8").splitlines()
            batch, epochs = spec["recipe"]["batch_size"], spec["recipe"]["epochs"]
            steps = epochs * -(-len(train) // batch)
            metrics = {
                "base_model": spec["model"],
                "base_model_revision": spec["revision"],
                "prefix": spec["prefix"],
                "labels": spec["labels"],
                "rows": {"train": len(train), "heldout": len(heldout)},
                "steps_done": steps,
                "steps_planned": steps,
                "train_seconds": 12.5,
                "device": spec["device"] or "cpu",
                "dtype": spec["recipe"]["dtype"],
                "head_heldout_accuracy": self.head_accuracy,
                "mps_environment": None,
            }
            metrics.update(self.metrics_overrides)
            out.write_text(json.dumps(metrics), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", self.stderr)


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeEmbedToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeEmbedToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


# ---------------------------------------------------------------------------
# A decision split, as `prepare` writes one
# ---------------------------------------------------------------------------

OPTIONS = ("refund", "card_lost", "balance")


def _decision(kind: str = "choice", none_option: str | None = None) -> Decision:
    if kind == "noul":
        return Decision("noul", "Is it urgent?", (Option("no"), Option("yes")))
    return Decision(
        "choice",
        "What does the customer want?",
        tuple(Option(o) for o in OPTIONS),
        none_option,
    )


def _write_split(path: Path, decision: Decision, rows: list[tuple[str, str]]) -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": decision.render(state),
                    "completion": label,
                    "target": label,
                    "source_line": i + 1,
                },
                sort_keys=True,
            )
            + "\n"
            for i, (state, label) in enumerate(rows)
        ),
        encoding="utf-8",
    )
    return path


def _rows(
    n: int, labels: tuple[str, ...] = OPTIONS, text: str = "customer message"
) -> list[tuple[str, str]]:
    return [(f"{text} {i}", labels[i % len(labels)]) for i in range(n)]


@dataclass
class Split:
    dir: Path
    train: Path
    heldout: Path
    decision: Path


def _split(
    tmp_path: Path,
    decision: Decision | None = None,
    train: list[tuple[str, str]] | None = None,
    heldout: list[tuple[str, str]] | None = None,
) -> Split:
    decision = decision or _decision()
    train = train if train is not None else _rows(20)
    heldout = heldout if heldout is not None else _rows(6, text="held-out message")
    root = tmp_path / "split"
    root.mkdir(exist_ok=True)
    decision_path = root / "decision.json"
    decision_path.write_text(decision.canonical_text(), encoding="utf-8")
    return Split(
        root,
        _write_split(root / "train.jsonl", decision, train),
        _write_split(root / "heldout.jsonl", decision, heldout),
        decision_path,
    )


@pytest.fixture
def split(tmp_path) -> Split:
    return _split(tmp_path)


def _request(split: Split, tmp_path: Path, **kwargs: Any) -> EmbeddingTuneRequest:
    params: dict[str, Any] = {
        "data": split.train,
        "heldout": split.heldout,
        "decision": split.decision,
        "output_dir": tmp_path / "tuned",
    }
    params.update(kwargs)
    return EmbeddingTuneRequest(**params)


def _check(result, name):
    return next(c for c in result.checks.checks if c.name == name)


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------


def test_a_run_writes_the_embedding_record_beside_the_checkpoint(toolchain, split, tmp_path):
    result = run_embedding_tune(_request(split, tmp_path))

    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert result.verified is False
    record = read_embedding_record(tmp_path / "tuned" / "model")
    assert record is not None
    assert record == result.record
    data = json.loads((tmp_path / "tuned" / "model" / "litetune.json").read_text())
    assert data["direction"] == "embedding"
    assert data["base_model"] == EMBEDDING_MODEL
    assert data["base_model_revision"] == EMBEDDING_REVISION
    assert data["prefix"] == "task: sentence similarity | query: "
    assert data["prompt_name"] == "SentenceSimilarity"
    assert data["labels"] == sorted(OPTIONS)
    assert data["rows"] == {"train": 20, "heldout": 6}
    # ceil(20 / 8) = 3 steps an epoch, two epochs.
    assert (data["steps_done"], data["steps_planned"]) == (6, 6)
    assert data["seconds"] == 12.5
    assert (data["device"], data["dtype"]) == ("cpu", "float32")
    assert data["head_heldout_accuracy"] == 0.75
    assert data["recipe"] == RECIPE.as_dict()
    assert data["decision"] == _decision().as_dict()
    assert data["decision_sha256"] == _decision().digest()


def test_the_report_is_written_and_names_the_direction(toolchain, split, tmp_path):
    from litetune.embedding_tune import write_report

    result = run_embedding_tune(_request(split, tmp_path))
    report = json.loads(write_report(result).read_text())
    assert report["direction"] == "embedding"
    assert report["outcome"] == "passed"
    assert report["verified"] is False
    assert report["request"]["environment"]["name"] == "embed-train"
    assert report["record"]["labels"] == sorted(OPTIONS)


def test_the_spec_carries_the_prefix_the_model_and_the_measured_recipe(toolchain, split, tmp_path):
    run_embedding_tune(_request(split, tmp_path))

    (spec,) = toolchain.specs
    assert spec["model"] == "google/embeddinggemma-2"
    assert spec["revision"] == "914f7f89142e33e77833254d9c9b90c3cef7303b"
    assert spec["model_type"] == "embedding_gemma2"
    assert spec["prompt_name"] == "SentenceSimilarity"
    assert spec["prefix"] == "task: sentence similarity | query: "
    assert spec["labels"] == ["balance", "card_lost", "refund"]
    recipe = spec["recipe"]
    assert recipe["learning_rate"] == 2e-5
    assert recipe["head_learning_rate"] == 1e-3
    assert recipe["weight_decay"] == 0.0
    assert recipe["batch_size"] == 8
    assert recipe["epochs"] == 2
    assert recipe["warmup_fraction"] == 0.1
    assert recipe["seed"] == 0
    assert recipe["max_seq_length"] == 128
    assert (recipe["embedding_dim"], recipe["head_hidden"]) == (768, 256)
    assert recipe["dtype"] == "float32"
    assert spec["model_dir"] == str(tmp_path / "tuned" / "model")


def test_the_script_is_given_the_states_not_the_rendered_prompts(toolchain, split, tmp_path):
    run_embedding_tune(_request(split, tmp_path))

    (spec,) = toolchain.specs
    rows = [json.loads(line) for line in Path(spec["train_rows"]).read_text().splitlines()]
    assert rows[0] == {"text": "customer message 0", "label": "refund"}
    assert len(rows) == 20
    assert all("Question:" not in r["text"] for r in rows)
    heldout = [json.loads(line) for line in Path(spec["heldout_rows"]).read_text().splitlines()]
    assert len(heldout) == 6 and heldout[0]["text"] == "held-out message 0"


def test_the_run_happens_in_embed_train(toolchain, split, tmp_path):
    seen: list[str] = []
    original = envs.StageEnv.run

    def spy(self, args, timeout: int = 3600, **kwargs):
        seen.append(self.name)
        return original(args, timeout=timeout, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(envs.StageEnv, "run", spy)
        run_embedding_tune(_request(split, tmp_path))
    assert seen == ["embed-train", "embed-train"]
    assert toolchain.calls[1][0] == "python"
    assert Path(toolchain.calls[1][1]).name == "embed_train_script.py"


def test_the_parent_imports_no_training_stack(toolchain, split, tmp_path):
    run_embedding_tune(_request(split, tmp_path))
    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules


def test_a_none_option_is_refused_before_the_environment(toolchain, tmp_path):
    decision = _decision(none_option="other")
    s = _split(
        tmp_path,
        decision,
        train=_rows(20, (*OPTIONS, "other")),
        heldout=_rows(4, (*OPTIONS, "other")),
    )
    with pytest.raises(EmbeddingTuneError, match="none_option \\('other'\\)"):
        run_embedding_tune(_request(s, tmp_path))
    assert toolchain.calls == []


# ---------------------------------------------------------------------------
# Endings
# ---------------------------------------------------------------------------


def test_a_model_the_script_refuses_is_a_failed_model_check(toolchain, split, tmp_path):
    toolchain.refuse_with = "config.json declares model_type 'gemma3_text'"
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    check = _check(result, MODEL_CHECK)
    assert "gemma3_text" in check.detail
    assert read_embedding_record(tmp_path / "tuned" / "model") is None


def test_a_non_zero_exit_is_a_failure_and_writes_no_record(toolchain, split, tmp_path):
    toolchain.returncode = 1
    toolchain.stderr = "Traceback: ValueError: boom"
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert "boom" in _check(result, TRAINING_CHECK).detail
    assert result.record is None
    assert not (tmp_path / "tuned" / "model" / "litetune.json").exists()


def test_an_out_of_memory_ending_is_could_not_check(toolchain, split, tmp_path):
    toolchain.returncode = 1
    toolchain.stderr = "torch.OutOfMemoryError: CUDA out of memory"
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.UNCHECKED


def test_a_killed_run_is_could_not_check(toolchain, split, tmp_path):
    toolchain.returncode = -9
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.UNCHECKED


def test_a_timeout_is_could_not_check(toolchain, split, tmp_path):
    toolchain.raises = subprocess.TimeoutExpired(cmd="python", timeout=5)
    result = run_embedding_tune(_request(split, tmp_path, timeout_s=5))
    assert result.outcome is Outcome.UNCHECKED
    assert "timeout" in _check(result, TRAINING_CHECK).detail


def test_exit_zero_without_a_checkpoint_is_a_failure(toolchain, split, tmp_path):
    toolchain.write_model = False
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert "no checkpoint" in _check(result, TRAINING_CHECK).detail


def test_exit_zero_without_metrics_is_a_failure(toolchain, split, tmp_path):
    toolchain.write_metrics = False
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert "no readable metrics" in _check(result, TRAINING_CHECK).detail


def test_metrics_with_other_labels_than_given_are_a_failure(toolchain, split, tmp_path):
    toolchain.metrics_overrides = {"labels": ["refund", "card_lost", "balance"]}
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert result.record is None


def test_a_stale_metrics_file_is_not_read_as_this_run(toolchain, split, tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    (out / "embed_metrics.json").write_text(json.dumps({"steps_done": 99}))
    toolchain.write_metrics = False
    recorded(tmp_path / "tuned")
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED


def test_an_unprovisioned_environment_is_could_not_check(monkeypatch, split, tmp_path):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def never(*args, **kwargs):
        raise AssertionError("nothing may run in an environment that is not there")

    monkeypatch.setattr(envs.StageEnv, "run", never)
    result = run_embedding_tune(_request(split, tmp_path, auto_provision=False))
    assert result.outcome is Outcome.UNCHECKED
    assert _check(result, ENV_CHECK).outcome is Outcome.UNCHECKED
    assert _check(result, DATA_CHECK).outcome is Outcome.PASSED


# ---------------------------------------------------------------------------
# The device
# ---------------------------------------------------------------------------


def test_the_probed_device_reaches_the_script_and_the_record(toolchain, split, tmp_path):
    toolchain.probe_device = "cuda"
    toolchain.probe_fields = {"cuda_build": "12.8", "device_count": 1}
    result = run_embedding_tune(_request(split, tmp_path))
    assert toolchain.specs[0]["device"] == "cuda"
    assert result.device == "cuda"
    assert result.record is not None and result.record.device == "cuda"


def test_litetune_device_cpu_overrides_the_probe(toolchain, split, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    toolchain.probe_device = "cuda"
    toolchain.probe_fields = {"cuda_build": "12.8", "device_count": 1}
    result = run_embedding_tune(_request(split, tmp_path))
    assert toolchain.specs[0]["device"] == "cpu"
    assert any("LITETUNE_DEVICE=cpu" in t for t in result.limitations)


def test_an_unknown_litetune_device_is_refused_before_the_environment(
    toolchain, split, tmp_path, monkeypatch
):
    monkeypatch.setenv("LITETUNE_DEVICE", "gpu")
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.UNCHECKED
    assert _check(result, DEVICE_CHECK).outcome is Outcome.UNCHECKED
    assert toolchain.calls == []


def test_an_mps_run_gets_the_memory_policy_in_its_environment(toolchain, split, tmp_path):
    from litetune import devices

    toolchain.probe_device = "mps"
    result = run_embedding_tune(_request(split, tmp_path))
    assert toolchain.specs[0]["device"] == "mps"
    assert result.mps_memory is not None
    (child_env,) = toolchain.child_envs
    assert child_env is not None and devices.HIGH_WATERMARK in child_env


def test_an_unanswered_probe_leaves_the_device_to_the_script(toolchain, split, tmp_path):
    toolchain.probe_device = None
    toolchain.probe_fields = {}
    result = run_embedding_tune(_request(split, tmp_path))
    assert toolchain.specs[0]["device"] is None
    assert any("not established" in t for t in result.limitations)


# ---------------------------------------------------------------------------
# Refusals of the request
# ---------------------------------------------------------------------------


def test_a_model_other_than_embeddinggemma_2_is_refused(split, tmp_path):
    with pytest.raises(
        EmbeddingTuneError, match="google/embeddinggemma-2, BAAI/bge-small-en-v1.5 only"
    ):
        _request(split, tmp_path, model="google/embeddinggemma-300m")


@pytest.mark.parametrize("model", ["google/embeddinggemma-2", "BAAI/bge-small-en-v1.5"])
def test_a_split_whose_rows_carry_a_clip_is_refused(toolchain, tmp_path, model):
    s = _split(tmp_path)
    lines = s.train.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0]) | {"audio": "clips/x.wav"}
    s.train.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(EmbeddingTuneError, match=r"1 row\(s\) of the training split .* 'audio'"):
        run_embedding_tune(_request(s, tmp_path, model=model))
    assert toolchain.calls == []


def test_verify_refuses_a_held_out_split_whose_rows_carry_a_clip(tmp_path):
    from litetune.embedding_verify import _read_states

    s = _split(tmp_path)
    lines = s.heldout.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0]) | {"audio": "clips/x.wav"}
    s.heldout.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(EmbeddingTuneError, match=r"1 row\(s\) of the held-out split .* 'audio'"):
        _read_states(s.heldout, _decision(), "held-out")


@pytest.mark.parametrize("model", ["google/embeddinggemma-2", "BAAI/bge-small-en-v1.5"])
def test_a_split_whose_rows_carry_a_video_is_refused(toolchain, tmp_path, model):
    s = _split(tmp_path)
    lines = s.train.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0]) | {"video": "video/m.json"}
    s.train.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(EmbeddingTuneError, match=r"1 row\(s\) of the training split .* 'video'"):
        run_embedding_tune(_request(s, tmp_path, model=model))
    assert toolchain.calls == []


def test_verify_refuses_a_held_out_split_whose_rows_carry_a_video(tmp_path):
    from litetune.embedding_verify import _read_states

    s = _split(tmp_path)
    lines = s.heldout.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0]) | {"video": "video/m.json"}
    s.heldout.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(EmbeddingTuneError, match="no embedding model litetune tunes sees a video"):
        _read_states(s.heldout, _decision(), "held-out")


def test_another_revision_is_refused(split, tmp_path):
    with pytest.raises(EmbeddingTuneError, match="914f7f89"):
        _request(split, tmp_path, revision="main")


def test_a_question_that_is_not_choice_is_refused(toolchain, tmp_path):
    decision = _decision("noul")
    s = _split(tmp_path, decision, train=_rows(10, ("no", "yes")), heldout=_rows(4, ("no", "yes")))
    with pytest.raises(EmbeddingTuneError, match="noul question"):
        run_embedding_tune(_request(s, tmp_path))
    assert toolchain.calls == []


def test_an_option_with_no_training_row_is_refused(toolchain, tmp_path):
    s = _split(tmp_path, train=_rows(10, ("refund", "card_lost")))
    with pytest.raises(EmbeddingTuneError, match="'balance'"):
        run_embedding_tune(_request(s, tmp_path))
    assert toolchain.calls == []


def test_fewer_than_two_labels_is_refused():
    one = Decision("choice", "Which?", (Option("only"),))
    with pytest.raises(EmbeddingTuneError, match="at least two"):
        labels_for(one, [LabelledText("x", "only")])


def test_a_row_not_rendered_with_the_decision_is_refused(toolchain, split, tmp_path):
    split.train.write_text(
        json.dumps({"prompt": "bare text", "completion": "refund", "source_line": 1}) + "\n"
    )
    with pytest.raises(EmbeddingTuneError, match=r"train\.jsonl:1"):
        run_embedding_tune(_request(split, tmp_path))


def test_a_rendered_state_holding_control_text_is_refused(toolchain, split, tmp_path):
    rows = [json.loads(line) for line in split.train.read_text(encoding="utf-8").splitlines()]
    rows[0]["prompt"] = "x<img>" + rows[0]["prompt"][rows[0]["prompt"].index("\n\nQuestion:") :]
    split.train.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(EmbeddingTuneError, match=r"train\.jsonl:1: the prompt contains '<img>'"):
        run_embedding_tune(_request(split, tmp_path))
    assert toolchain.calls == []


def test_a_text_in_both_splits_is_refused(toolchain, split, tmp_path):
    train = split.train.read_text(encoding="utf-8").splitlines()
    split.heldout.write_text(
        split.heldout.read_text(encoding="utf-8") + train[0] + "\n", encoding="utf-8"
    )
    with pytest.raises(
        EmbeddingTuneError, match=r"1 text\(s\) are in both the training split"
    ) as e:
        run_embedding_tune(_request(split, tmp_path))
    assert toolchain.calls == []
    # Named by digest, never by the row's text.
    assert re.search(r"whitespace collapsed: [0-9a-f]{64}\)", str(e.value))
    assert json.loads(train[0])["prompt"] not in str(e.value)
    assert "customer message 0" not in str(e.value)


def test_a_text_differing_only_in_whitespace_is_in_both_splits():
    from litetune.embedding_tune import texts_in_both

    both = texts_in_both([LabelledText("a  b ", "x")], [LabelledText(" a\tb", "y")])
    assert both == [hashlib.sha256(b"a b").hexdigest()]


def test_the_held_out_split_given_as_the_training_data_is_refused(toolchain, split, tmp_path):
    # `--data split/heldout.jsonl` with no `--heldout`: both name the same file.
    with pytest.raises(EmbeddingTuneError, match=r"are in both the training split"):
        run_embedding_tune(_request(split, tmp_path, data=split.heldout))
    assert toolchain.calls == []


def test_a_missing_heldout_split_is_refused(toolchain, split, tmp_path):
    split.heldout.unlink()
    with pytest.raises(EmbeddingTuneError, match="held-out split"):
        run_embedding_tune(_request(split, tmp_path))


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def _record(**overrides: Any) -> EmbeddingRecord:
    fields: dict[str, Any] = {
        "base_model": EMBEDDING_MODEL,
        "base_model_revision": EMBEDDING_REVISION,
        "prompt_name": PROMPT_NAME,
        "prefix": DECIDER_PREFIX,
        "labels": ("a", "b"),
        "rows": {"train": 10, "heldout": 4},
        "steps_done": 4,
        "steps_planned": 4,
        "seconds": 1.5,
        "device": "cpu",
        "dtype": "float32",
        "head_heldout_accuracy": 0.5,
        "recipe": RECIPE.as_dict(),
        "decision": _decision().as_dict(),
        "decision_sha256": _decision().digest(),
    }
    fields.update(overrides)
    return EmbeddingRecord(**fields)


def test_the_record_round_trips(tmp_path):
    record = _record()
    write_embedding_record(tmp_path, record)
    assert read_embedding_record(tmp_path) == record
    assert json.loads((tmp_path / "litetune.json").read_text())["direction"] == DIRECTION


def test_no_record_and_an_llm_record_are_not_embedding_records(tmp_path):
    assert read_embedding_record(tmp_path) is None
    (tmp_path / "litetune.json").write_text(json.dumps({"base_model": "google/gemma-3-270m"}))
    assert read_embedding_record(tmp_path) is None


@pytest.mark.parametrize(
    ("key", "value"),
    [("labels", "a,b"), ("steps_done", True), ("prefix", None), ("rows", [10, 4])],
)
def test_a_malformed_embedding_record_raises_naming_the_field(tmp_path, key, value):
    data = _record().as_dict()
    data[key] = value
    (tmp_path / "litetune.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=key):
        read_embedding_record(tmp_path)


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def _argv(split: Split, tmp_path: Path, *extra: str, model: str = EMBEDDING_MODEL) -> list[str]:
    return [
        "tune",
        "--model",
        model,
        "--data",
        str(split.train),
        "--output-dir",
        str(tmp_path / "run"),
        "--decision",
        str(split.decision),
        *extra,
    ]


def recorded(out: Path) -> Path:
    """Record what is in `out` as an earlier tune's (`owned.MARKER`)."""
    from litetune import owned
    from litetune.embedding_tune import WRITTEN_NAMES

    owned.write_marker(out, "earlier-run")
    owned.record_outputs(out, WRITTEN_NAMES, run_id="earlier-run")
    return out


@pytest.fixture
def dispatched(monkeypatch):
    """Which of the two stages `litetune tune` called, and with what."""
    from litetune import cli
    from litetune.checks import Check, CheckSet
    from litetune.embedding_tune import EmbeddingTuneResult
    from litetune.tune import TuneResult

    seen: dict[str, Any] = {}

    def fake_embedding(request, events=None):
        seen["embedding"] = request
        checks = CheckSet(name="train")
        checks.add(Check.passed("training run", "faked"))
        # As a run that claimed its output directory (`owned.claim`).
        return EmbeddingTuneResult(request=request, checks=checks, run_id="faked")

    def fake_llm(request, events=None):
        seen["llm"] = request
        checks = CheckSet(name="train")
        checks.add(Check.passed("training run", "faked"))
        return TuneResult(request=request, checks=checks)

    monkeypatch.setattr(cli, "run_embedding_tune", fake_embedding)
    monkeypatch.setattr(cli, "run_tune", fake_llm)
    return seen


def test_the_embedding_model_id_goes_to_the_embedding_path(dispatched, split, tmp_path):
    assert main(_argv(split, tmp_path)) == 0
    assert "llm" not in dispatched
    request = dispatched["embedding"]
    assert request.data == split.train
    # `prepare` writes the held-out split beside the training one.
    assert request.heldout == split.heldout
    assert request.decision == split.decision
    assert json.loads((tmp_path / "run" / "tune.json").read_text())["direction"] == "embedding"


def test_an_explicit_heldout_is_used(dispatched, split, tmp_path):
    other = tmp_path / "other.jsonl"
    assert main(_argv(split, tmp_path, "--heldout", str(other))) == 0
    assert dispatched["embedding"].heldout == other


def test_any_other_model_goes_to_the_llm_path_with_its_defaults(dispatched, split, tmp_path):
    assert main(_argv(split, tmp_path, model="google/gemma-3-270m-it")) == 0
    assert "embedding" not in dispatched
    request = dispatched["llm"]
    assert (request.method, request.epochs, request.batch_size) == ("full", 1.0, 8)
    # Not declared: `TuneRequest.seq_length` decides it once the split's media are known, 1024
    # for a split without a video (`tune.DEFAULT_MAX_SEQ_LENGTH`).
    assert (request.max_seq_length, request.seed) == (None, 0)
    assert (request.lora_rank, request.lora_alpha, request.lora_dropout) == (16, 32, 0.05)
    assert request.attn_implementation == "eager"


def test_a_local_embeddinggemma_path_is_not_the_embedding_path(dispatched, split, tmp_path):
    """Only the exact id: a directory is whatever its own record says, and `tune` takes ids."""
    main(_argv(split, tmp_path, model=str(tmp_path / "embeddinggemma-2")))
    assert "embedding" not in dispatched


@pytest.mark.parametrize(
    "extra",
    [
        ["--method", "lora"],
        ["--method", "full"],
        ["--lora-rank", "8"],
        ["--lora-alpha", "16"],
        ["--lora-dropout", "0.1"],
        ["--micro-batch-size", "2"],
        ["--attn-implementation", "sdpa"],
        ["--prompt-mode", "runtime_rendered"],
        ["--force-prompt-mode"],
        ["--declarations", "tools.json"],
    ],
)
def test_an_llm_flag_is_refused_by_name_not_ignored(dispatched, split, tmp_path, capsys, extra):
    code = main(_argv(split, tmp_path, *extra))
    assert code == 4
    assert dispatched == {}
    err = capsys.readouterr().err
    assert extra[0] in err
    assert "measured embedding recipe" in err


def test_without_a_recipe_flag_the_run_is_the_measured_recipe(dispatched, split, tmp_path):
    assert main(_argv(split, tmp_path)) == 0
    request = dispatched["embedding"]
    assert request.overrides == {}
    assert request.recipe == RECIPE


@pytest.mark.parametrize(
    ("flag", "value", "field", "expected"),
    [
        ("--learning-rate", "1e-4", "learning_rate", 1e-4),
        ("--epochs", "4", "epochs", 4),
        ("--batch-size", "16", "batch_size", 16),
        ("--seed", "3", "seed", 3),
        ("--max-seq-length", "256", "max_seq_length", 256),
    ],
)
def test_a_recipe_flag_sets_that_value_and_nothing_else(
    dispatched, split, tmp_path, flag, value, field, expected
):
    assert main(_argv(split, tmp_path, flag, value)) == 0
    request = dispatched["embedding"]
    assert request.overrides == {field: expected}
    assert request.recipe == dataclasses.replace(RECIPE, **{field: expected})
    assert type(getattr(request.recipe, field)) is type(getattr(RECIPE, field))


def test_a_part_of_an_epoch_is_refused_for_an_embedding_run(dispatched, split, tmp_path, capsys):
    assert main(_argv(split, tmp_path, "--epochs", "2.5")) == 4
    assert dispatched == {}
    assert "whole epochs" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"epochs": 0}, "--epochs"),
        ({"batch_size": 0}, "--batch-size"),
        ({"max_seq_length": True}, "--max-seq-length"),
        ({"learning_rate": float("nan")}, "--learning-rate"),
        ({"learning_rate": 0.0}, "--learning-rate"),
        ({"seed": -1}, "--seed"),
    ],
)
def test_a_recipe_value_out_of_range_is_refused_by_its_flag(split, tmp_path, kwargs, said):
    with pytest.raises(EmbeddingTuneError, match=said):
        _request(split, tmp_path, **kwargs)


def test_four_epochs_reach_the_script_and_the_record(toolchain, split, tmp_path):
    result = run_embedding_tune(_request(split, tmp_path, epochs=4))
    assert result.ok
    (spec,) = toolchain.specs
    assert spec["recipe"] == {**RECIPE.as_dict(), "epochs": 4}
    record = json.loads((tmp_path / "tuned" / "model" / "litetune.json").read_text())
    assert record["recipe"]["epochs"] == 4
    assert result.as_dict()["request"]["recipe"]["epochs"] == 4


def test_resume_is_refused_because_an_embedding_run_keeps_no_checkpoint(
    dispatched, split, tmp_path, capsys
):
    code = main(_argv(split, tmp_path, "--resume"))
    assert code == 4
    assert dispatched == {}
    err = capsys.readouterr().err
    assert "--resume" in err
    assert "keeps no checkpoint" in err


def test_bfloat16_is_refused_and_float32_accepted(dispatched, split, tmp_path, capsys):
    assert main(_argv(split, tmp_path, "--dtype", "bfloat16")) == 4
    assert "bfloat16 was not measured" in capsys.readouterr().err
    assert main(_argv(split, tmp_path, "--dtype", "float32")) == 0


def test_no_decision_is_refused(dispatched, split, tmp_path, capsys):
    argv = _argv(split, tmp_path)
    argv = argv[: argv.index("--decision")]
    assert main(argv) == 4
    assert "needs --decision" in capsys.readouterr().err
    assert dispatched == {}


def test_another_revision_is_refused_on_the_command_line(dispatched, split, tmp_path, capsys):
    assert main(_argv(split, tmp_path, "--revision", "main")) == 4
    assert EMBEDDING_REVISION in capsys.readouterr().err
    assert main(_argv(split, tmp_path, "--revision", EMBEDDING_REVISION)) == 0


def test_heldout_is_refused_for_an_llm(dispatched, split, tmp_path, capsys):
    argv = _argv(split, tmp_path, "--heldout", "h.jsonl", model="google/gemma-3-270m-it")
    assert main(argv) == 4
    assert "--heldout" in capsys.readouterr().err
    assert dispatched == {}


def test_a_request_refused_by_the_stage_exits_could_not_check(toolchain, split, tmp_path, capsys):
    split.heldout.unlink()
    assert main(_argv(split, tmp_path)) == 4
    assert "held-out split" in capsys.readouterr().err


def test_a_whole_run_through_the_command_line(toolchain, split, tmp_path):
    assert main(_argv(split, tmp_path)) == 0
    record = read_embedding_record(tmp_path / "run" / "model")
    assert record is not None and record.labels == ("balance", "card_lost", "refund")


# ---------------------------------------------------------------------------
# The script's helpers, run here
# ---------------------------------------------------------------------------


@pytest.fixture
def script() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "embed_train_script"}
    exec(compile(_EMBED_TRAIN_SCRIPT, "embed_train_script.py", "exec"), namespace)
    return namespace


def test_the_script_refuses_a_model_type_it_was_not_measured_on(script):
    refusal = script["model_type_refusal"]
    assert refusal({"model_type": "embedding_gemma2"}, "embedding_gemma2") is None
    assert "gemma3_text" in refusal({"model_type": "gemma3_text"}, "embedding_gemma2")
    assert "None" in refusal([], "embedding_gemma2")


def test_the_script_refuses_a_prompt_that_is_not_the_deciders(script):
    refusal = script["prefix_refusal"]
    prompts = {"SentenceSimilarity": DECIDER_PREFIX, "Classification": "task: classification | "}
    assert refusal(prompts, PROMPT_NAME, DECIDER_PREFIX) is None
    assert refusal({}, PROMPT_NAME, DECIDER_PREFIX) is not None
    assert refusal({PROMPT_NAME: "task: classification | query: "}, PROMPT_NAME, DECIDER_PREFIX)


def test_the_schedule_is_train_s5s(script):
    plan, factor = script["plan"], script["lr_factor"]
    # 100 rows at batch 8: 13 steps an epoch, 26 in two; warmup int(2.6) = 2.
    assert plan(100, 8, 2, 0.1) == (26, 2)
    # A run too short for a tenth to be a step still warms up for one.
    assert plan(4, 8, 2, 0.1) == (2, 1)
    steps, warm = 26, 2
    assert [factor(s, warm, steps) for s in range(3)] == [0.5, 1.0, 1.0]
    assert factor(25, warm, steps) == pytest.approx(1 / 24)
    assert factor(26, warm, steps) == 0.0


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), float("-inf")])
def test_the_script_stops_on_a_loss_that_is_not_finite(script, loss):
    with pytest.raises(ValueError, match="not finite"):
        script["finite_loss"](loss, 2, 7)
    assert script["finite_loss"](1.25, 2, 7) == 1.25


def test_every_embedding_training_loop_checks_its_loss():
    from litetune.embedding_tune import _EMBED_IMAGE_MULTITASK_SCRIPT, _EMBED_IMAGE_SCRIPT

    for source in (_EMBED_TRAIN_SCRIPT, _EMBED_IMAGE_SCRIPT, _EMBED_IMAGE_MULTITASK_SCRIPT):
        loop = source.rsplit("\ndef main():", 1)[1]
        assert loop.count("loss.backward()") == 1
        assert "finite_loss(" in loop.split("loss.backward()", 1)[0]


def test_the_script_batches_every_row_once_an_epoch(script):
    batches = script["epoch_batches"](10, 4, lambda order: order.reverse())
    assert batches == [[9, 8, 7, 6], [5, 4, 3, 2], [1, 0]]


def test_the_script_reports_accuracy_to_four_places(script):
    assert script["accuracy"](["a", "b", "a"], ["a", "b", "b"]) == 0.6667


def test_the_script_takes_the_parents_device(script):
    class NoCuda:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

    assert script["training_device"](NoCuda, "mps") == "mps"
    assert script["training_device"](NoCuda, None) == "cpu"


# ---------------------------------------------------------------------------
# Neighbours: the family rules and the environment
# ---------------------------------------------------------------------------


def test_embeddinggemma_2_is_no_llm_family():
    assert models.identify(EMBEDDING_MODEL) is None


def test_a_tuned_embeddinggemma_checkpoint_is_no_llm_family(tmp_path):
    """The directory `tune` writes: EG2's config.json and an embedding record."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "embedding_gemma2",
                "architectures": ["EmbeddingGemma2Model"],
                "text_config": {"model_type": "embedding_gemma2_text"},
                "vision_config": {"model_type": "gemma4_vision"},
            }
        )
    )
    write_embedding_record(tmp_path, _record())
    assert models.identify(str(tmp_path)) is None


def test_embed_train_installs_where_its_pins_have_wheels():
    pins = envs.EMBED_TRAIN.requirements
    assert wheels.gaps(pins, machine("linux_x86_64", (3, 11))) == []
    assert wheels.gaps(pins, machine("macosx_arm64", (3, 12))) == []
    blocked = [g.release.requirement for g in wheels.gaps(pins, machine("macosx_x86_64", (3, 12)))]
    assert "torch==2.15.0" in blocked


# ---------------------------------------------------------------------------
# Fix round 1: what the record binds, a rerun, the recipe's words, other devices
# ---------------------------------------------------------------------------


def test_the_record_carries_the_hash_of_the_training_split_tune_read(toolchain, split, tmp_path):
    from litetune.storage import hash_file

    result = run_embedding_tune(_request(split, tmp_path))
    assert result.record is not None
    assert result.record.train_sha256 == hash_file(split.train)
    on_disk = json.loads((tmp_path / "tuned" / "model" / "litetune.json").read_text())
    assert on_disk["train_sha256"] == hash_file(split.train)
    assert read_embedding_record(tmp_path / "tuned" / "model") == result.record


def test_a_record_without_a_train_hash_reads_as_none(tmp_path):
    data = _record().as_dict()
    del data["train_sha256"]
    (tmp_path / "litetune.json").write_text(json.dumps(data))
    record = read_embedding_record(tmp_path)
    assert record is not None and record.train_sha256 is None


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("train_sha256", 7, "train_sha256"),
        ("rows", {"train": 10, "heldout": True}, "heldout"),
        ("rows", {"train": 10.5, "heldout": 4}, "train"),
        ("labels", ["a", "a"], "repeats"),
        ("steps_done", 5, "steps_done"),
    ],
)
def test_a_record_that_contradicts_itself_is_refused(tmp_path, key, value, message):
    data = _record(steps_planned=4).as_dict()
    data[key] = value
    (tmp_path / "litetune.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        read_embedding_record(tmp_path)


def test_a_failed_rerun_into_the_same_directory_leaves_no_old_record(toolchain, split, tmp_path):
    first = run_embedding_tune(_request(split, tmp_path))
    record_path = tmp_path / "tuned" / "model" / "litetune.json"
    assert first.ok and record_path.is_file()

    toolchain.returncode = 1
    toolchain.stderr = "Traceback: ValueError: boom"
    second = run_embedding_tune(_request(split, tmp_path))
    assert second.outcome is Outcome.FAILED
    assert not record_path.exists()
    assert read_embedding_record(tmp_path / "tuned" / "model") is None


def test_the_recipes_schedule_text_is_derived_from_its_fraction():
    from litetune.embedding_tune import Recipe

    assert "10%" in RECIPE.schedule
    other = Recipe(warmup_fraction=0.25)
    assert "25%" in other.schedule and "10%" not in other.schedule
    assert other.as_dict()["schedule"] == other.schedule


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_a_run_off_the_cpu_records_that_the_recipe_was_measured_on_the_cpu(
    toolchain, split, tmp_path, device
):
    toolchain.probe_device = device
    if device == "cuda":
        toolchain.probe_fields = {"cuda_build": "12.8", "device_count": 1}
    result = run_embedding_tune(_request(split, tmp_path))
    texts = [t for t in result.limitations if "measured in float32 on the CPU only" in t]
    assert len(texts) == 1 and device in texts[0]
    assert 'MEASUREMENTS.md, "EmbeddingGemma 2: many labels"' in texts[0]


def test_a_cpu_run_makes_no_such_limitation(toolchain, split, tmp_path):
    result = run_embedding_tune(_request(split, tmp_path))
    assert not [t for t in result.limitations if "CPU only" in t]


def test_a_device_the_script_chose_is_noted_from_its_metrics(toolchain, split, tmp_path):
    toolchain.probe_device = None
    toolchain.probe_fields = {}
    toolchain.metrics_overrides = {"device": "cuda"}
    result = run_embedding_tune(_request(split, tmp_path))
    assert any("trained on cuda" in t for t in result.limitations)


def test_metrics_with_another_prefix_than_given_are_a_failure(toolchain, split, tmp_path):
    toolchain.metrics_overrides = {"prefix": "task: classification | query: "}
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert result.record is None
    assert "task: classification" in _check(result, TRAINING_CHECK).detail
    assert not (tmp_path / "tuned" / "model" / "litetune.json").exists()


def test_the_script_embeds_every_text_with_the_deciders_prefix():
    assert "st.tokenize([prefix + t for t in texts])" in _EMBED_TRAIN_SCRIPT
    assert 'prefix = spec["prefix"]' in _EMBED_TRAIN_SCRIPT
    # Both the training and the held-out pass go through `embed`.
    assert _EMBED_TRAIN_SCRIPT.count("embed([r[") == 2
    assert 'prefix_refusal(st.prompts, spec["prompt_name"], spec["prefix"])' in _EMBED_TRAIN_SCRIPT


def test_a_stale_complete_metrics_file_is_not_read_as_this_run(toolchain, split, tmp_path):
    out = tmp_path / "tuned"
    out.mkdir()
    stale = {
        "base_model": EMBEDDING_MODEL,
        "base_model_revision": EMBEDDING_REVISION,
        "prefix": DECIDER_PREFIX,
        "labels": sorted(OPTIONS),
        "rows": {"train": 20, "heldout": 6},
        "steps_done": 6,
        "steps_planned": 6,
        "train_seconds": 1.0,
        "device": "cpu",
        "dtype": "float32",
        "head_heldout_accuracy": 0.9,
        "mps_environment": None,
    }
    (out / "embed_metrics.json").write_text(json.dumps(stale))
    toolchain.write_metrics = False
    recorded(tmp_path / "tuned")
    result = run_embedding_tune(_request(split, tmp_path))
    assert result.outcome is Outcome.FAILED
    assert result.record is None
    assert "no readable metrics" in _check(result, TRAINING_CHECK).detail
    assert "no metrics file" in _check(result, TRAINING_CHECK).detail


def test_a_text_run_reports_progress_while_it_trains(toolchain, split, tmp_path, caplog):
    from litetune.events import EventStream

    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)
    # A previous run's last record, which this run must not report as its own.
    stale = tmp_path / "tuned" / "progress.jsonl"
    stale.parent.mkdir(parents=True)
    stale.write_text(
        json.dumps(
            {
                "epoch": 9,
                "epochs": 9,
                "step": 1,
                "steps": 1,
                "loss": 0.0,
                "seconds": 1.0,
                "epoch_end": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    recorded(tmp_path / "tuned")
    with caplog.at_level("WARNING", logger="litetune.progress"):
        result = run_embedding_tune(_request(split, tmp_path), events=events)

    assert result.ok
    (spec,) = toolchain.specs
    assert spec["progress_out"] == str(stale)
    progress = [e.data for e in seen if e.kind == "progress"]
    assert [d["epoch"] for d in progress if d["epoch_end"]] == list(range(1, RECIPE.epochs + 1))
    assert progress[-1]["step"] == progress[-1]["steps"]
    assert "progress" not in caplog.text


def test_a_text_run_with_no_progress_records_finishes_as_before(toolchain, split, tmp_path):
    from litetune.events import EventStream

    toolchain.progress_text = ""
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    result = run_embedding_tune(_request(split, tmp_path), events=events)

    assert result.ok
    assert [e for e in seen if e.kind == "progress"] == []


def test_a_stale_progress_file_that_cannot_be_removed_turns_progress_off(
    toolchain, split, tmp_path, caplog
):
    from litetune.events import EventStream

    (tmp_path / "tuned" / "progress.jsonl").mkdir(parents=True)
    seen: list = []
    events = EventStream(echo_json=False)
    events.subscribe(seen.append)

    recorded(tmp_path / "tuned")
    with caplog.at_level("WARNING", logger="litetune.progress"):
        result = run_embedding_tune(_request(split, tmp_path), events=events)

    assert result.ok
    assert toolchain.specs[0]["progress_out"] is None
    assert [e for e in seen if e.kind == "progress"] == []
    assert "no progress this run" in caplog.text


def test_a_text_split_runs_the_text_recipe_exactly_as_before_images(toolchain, split, tmp_path):
    """Image tuning added a script, flags and fields; a text split sees none of them."""
    from litetune.embedding_tune import write_report

    result = run_embedding_tune(_request(split, tmp_path))
    assert result.ok and result.modality == "text"
    out = tmp_path / "tuned"
    assert (out / "embed_train_script.py").read_text(encoding="utf-8") == _EMBED_TRAIN_SCRIPT
    assert not (out / "embed_image_train_script.py").exists()
    assert not (out / "embed_image_inputs").exists()
    (spec,) = toolchain.specs
    assert set(spec) == {
        "model",
        "revision",
        "model_type",
        "prompt_name",
        "prefix",
        "labels",
        "train_rows",
        "heldout_rows",
        "recipe",
        "device",
        "model_dir",
        "metrics_out",
        "progress_out",
    }
    record = json.loads((out / "model" / "litetune.json").read_text())
    assert "mirror" not in record and "mirror_swap" not in record
    assert (record["modality"], record["vision_tokens"]) == ("text", None)
    report = json.loads(write_report(result).read_text())
    assert "modality" not in report and "vision_tokens" not in report
    assert "modality" not in report["request"]
    assert report["request"]["recipe"] == RECIPE.as_dict()
    from litetune.embedding_tune import summarise

    assert summarise(result)[1] == (
        f"  embedding fine-tune of {EMBEDDING_MODEL} at {EMBEDDING_REVISION[:12]}, 3 options, "
        f"prefix {DECIDER_PREFIX!r}"
    )


def test_a_row_whose_prompt_is_the_bare_question_has_no_state_and_is_refused(
    toolchain, split, tmp_path
):
    bare = _decision().render("")
    split.train.write_text(
        json.dumps({"prompt": bare, "completion": "refund", "source_line": 1}) + "\n"
    )
    with pytest.raises(EmbeddingTuneError, match=r"train\.jsonl:1.*not a state"):
        run_embedding_tune(_request(split, tmp_path))


_EMBED_WRITTEN = (
    "model",
    "embed_image_inputs",
    "embed_train_script.py",
    "embed_train_spec.json",
    "embed_metrics.json",
    "embed_train_rows.jsonl",
    "progress.jsonl",
    "tune.json",
    ".litetune-tune-run",
)


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("kind", planting.KINDS)
@pytest.mark.parametrize("name", _EMBED_WRITTEN)
def test_nothing_planted_in_the_output_directory_is_written_through_or_deleted(
    toolchain, split, tmp_path, name, kind, claimed
):
    target = planting.outside(tmp_path)
    before = planting.tree(target)
    out = tmp_path / "tuned"
    if claimed and name != planting.MARKER:
        planting.mark(out)
    planted = out / name
    planting.plant(planted, kind, target)

    with pytest.raises(EmbeddingTuneError, match="training was not attempted"):
        run_embedding_tune(_request(split, tmp_path))

    assert planting.tree(target) == before
    assert planting.left_alone(planted, kind)
    assert toolchain.calls == []


def test_a_rerun_replaces_the_model_an_earlier_run_recorded(toolchain, split, tmp_path):
    out = tmp_path / "tuned"
    (out / "model").mkdir(parents=True)
    (out / "model" / "earlier.bin").write_bytes(b"earlier")
    recorded(out)

    result = run_embedding_tune(_request(split, tmp_path))

    assert not (out / "model" / "earlier.bin").exists()
    assert any("replaced the outputs an earlier run recorded" in t for t in result.limitations)


def test_a_report_path_inside_an_unclaimed_directory_is_refused(split, tmp_path):
    from litetune.checks import CheckSet
    from litetune.embedding_tune import EmbeddingTuneResult
    from litetune.embedding_tune import write_report as write

    out = tmp_path / "unclaimed"
    out.mkdir()
    result = EmbeddingTuneResult(
        request=_request(split, tmp_path, output_dir=out), checks=CheckSet(name="t")
    )

    with pytest.raises(OSError, match="is not this run's"):
        write(result, out / "report.json")
    assert list(out.iterdir()) == []


# --- review round: bounds, types, the token limit's note, a given 0 -------------------------------


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"seed": 2**32}, "--seed"),
        ({"seed": 1.5}, "--seed"),
        ({"seed": "3"}, "--seed"),
        ({"learning_rate": True}, "--learning-rate"),
        ({"learning_rate": "1e-4"}, "--learning-rate"),
        ({"epochs": 2.0}, "--epochs"),
    ],
)
def test_a_recipe_value_of_the_wrong_type_is_refused_by_its_flag(split, tmp_path, kwargs, said):
    with pytest.raises(EmbeddingTuneError, match=said):
        _request(split, tmp_path, **kwargs)


def test_the_largest_seed_numpy_takes_is_accepted(split, tmp_path):
    assert _request(split, tmp_path, seed=2**32 - 1).recipe.seed == 2**32 - 1


def test_an_integer_learning_rate_is_given_to_the_script_as_a_float(split, tmp_path):
    recipe = _request(split, tmp_path, learning_rate=1).recipe
    assert recipe.learning_rate == 1.0 and type(recipe.learning_rate) is float


@pytest.mark.parametrize(
    ("given", "says"),
    [
        (None, None),
        (128, None),
        (64, "is cut at 64 without a count"),
        (256, "trains as at 128"),
    ],
)
def test_a_given_token_limit_is_said_against_what_prepare_measured(
    toolchain, split, tmp_path, given, says
):
    result = run_embedding_tune(_request(split, tmp_path, max_seq_length=given))
    assert result.ok
    notes = [n for n in result.limitations if "--max-seq-length" in n]
    if says is None:
        assert notes == []
    else:
        assert len(notes) == 1 and says in notes[0]
        assert toolchain.specs[0]["recipe"]["max_seq_length"] == given


@pytest.mark.parametrize("flag", ["--lora-rank", "--lora-alpha", "--micro-batch-size"])
def test_a_given_zero_is_refused_by_name_not_read_as_absent(
    dispatched, split, tmp_path, capsys, flag
):
    assert main(_argv(split, tmp_path, flag, "0")) == 4
    assert dispatched == {}
    assert flag in capsys.readouterr().err


def test_a_given_zero_dropout_is_refused_by_name(dispatched, split, tmp_path, capsys):
    assert main(_argv(split, tmp_path, "--lora-dropout", "0")) == 4
    assert "--lora-dropout" in capsys.readouterr().err
