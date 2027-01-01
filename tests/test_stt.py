"""Speech to text (Whisper): prepare, tune, convert and verify, with no torch or runtime here.

`StageEnv.run` is faked by `FakeSttToolchain`, this file's own: it answers the device probe and,
for each stage script, reads the spec the stage wrote and writes what a real run would. The
scripts' pure helpers (the clip reader, the app's mask, the decode step) are `exec`'d against
plain values.
"""

from __future__ import annotations

import json
import subprocess
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import mark_provisioned, probe_answer

from litetune import envs, stt_dataset, stt_litert, stt_onnx, stt_prepare, stt_tune, stt_verify
from litetune.checks import Outcome
from litetune.cli import build_parser, main
from litetune.verify import EXIT_CODES, Status

RATE = stt_dataset.SAMPLE_RATE


def write_wav(
    path: Path, samples: int, *, rate: int = RATE, channels: int = 1, width: int = 2, value: int = 0
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(width)
        clip.setframerate(rate)
        frame = int(value).to_bytes(width, "little", signed=True) * channels
        clip.writeframes(frame * samples)
    return path


def write_rows(tmp_path: Path, n: int = 40, groups: int | None = None, **extra: Any) -> Path:
    rows = []
    for i in range(n):
        clip = write_wav(tmp_path / "clips" / f"c{i}.wav", RATE + i, value=i)
        row: dict[str, Any] = {"audio": str(clip), "completion": f"habari {i}", "language": "sw"}
        if groups:
            row["group"] = f"g{i % groups}"
        row.update(extra)
        rows.append(row)
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return data


def prepare(tmp_path: Path, n: int = 40, **kw: Any) -> stt_prepare.SttPrepareResult:
    data = write_rows(tmp_path, n, **kw)
    request = stt_prepare.SttPrepareRequest(
        data=data,
        output_dir=tmp_path / "prep",
        base_model="openai/whisper-tiny",
        heldout_size=8,
        min_heldout_examples=4,
    )
    return stt_prepare.run_stt_prepare(request)


# --- the shared module ---------------------------------------------------------------------------


def test_normalize_is_language_neutral():
    assert stt_dataset.normalize("  Habari, Dunia!  ") == "habari dunia"
    assert stt_dataset.normalize("ＡＢＣ") == "abc"  # NFKC folds full-width letters
    assert stt_dataset.normalize("l'eau — «oui»") == "l eau oui"


def test_scores_count_words_and_characters():
    s = stt_dataset.score("a b c d", "a x c")
    assert (s.word_errors, s.words) == (2, 4)
    assert s.chars == len("a b c d") and not s.exact
    assert stt_dataset.score("Same.", "same").exact


def test_corpus_wer_weights_rows_by_their_words():
    scores = [stt_dataset.score("a b c d", "a b c d"), stt_dataset.score("e", "f")]
    assert stt_dataset.corpus_wer(scores) == pytest.approx(1 / 5)
    assert stt_dataset.corpus_wer([]) is None


def test_paired_difference_resolves_a_clear_cost_and_not_none():
    worse = stt_dataset.paired_difference([0] * 50, [1] * 50, [10] * 50)
    assert worse is not None and worse.difference == pytest.approx(0.1)
    assert worse.resolved_worse and not worse.resolved_better
    same = stt_dataset.paired_difference([1] * 50, [1] * 50, [10] * 50)
    assert same is not None and same.difference == 0 and not same.resolved_worse
    assert same.rows_differing == 0
    assert stt_dataset.paired_difference([], [], []) is None


def test_paired_difference_is_the_same_on_every_call():
    a = stt_dataset.paired_difference([0, 1, 2, 0], [1, 1, 0, 3], [5, 6, 7, 8])
    b = stt_dataset.paired_difference([0, 1, 2, 0], [1, 1, 0, 3], [5, 6, 7, 8])
    assert a == b


def test_models_are_recognised_by_id_config_or_record(tmp_path):
    assert stt_dataset.is_stt_model("openai/whisper-small")
    assert not stt_dataset.is_stt_model("openai/whisper-large-v3")
    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "whisper"}')
    assert stt_dataset.is_stt_model(folder)
    (folder / "config.json").write_text('{"model_type": "gemma3"}')
    assert not stt_dataset.is_stt_model(folder)


def test_nothing_given_and_a_missing_path_are_not_a_whisper(tmp_path):
    assert not stt_dataset.is_stt_model(None)
    assert not stt_dataset.is_stt_model(tmp_path / "absent")
    assert not stt_dataset.is_stt_split(None)
    assert not stt_dataset.is_stt_litert_folder(None)
    assert not stt_dataset.is_stt_onnx_folder(None)
    record = tmp_path / "t"
    record.mkdir()
    (record / stt_dataset.RECORD_NAME).write_text(json.dumps({"direction": stt_dataset.DIRECTION}))
    assert stt_dataset.is_stt_model(record)
    (record / stt_dataset.RECORD_NAME).write_text(json.dumps({"direction": "vla"}))
    assert not stt_dataset.is_stt_model(record)


def test_a_split_is_known_by_its_kind(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, "train": [], "heldout": []}))
    assert stt_dataset.is_stt_split(path)
    path.write_text(json.dumps({"kind": "text", "train": [], "heldout": []}))
    assert not stt_dataset.is_stt_split(path)
    with pytest.raises(stt_dataset.SttError, match="not a split prepare wrote"):
        stt_dataset.read_split(path)


@pytest.mark.parametrize(
    ("rows", "said"),
    [
        ({"train": {}, "heldout": []}, "'train' is not a list"),
        ({"train": [1], "heldout": []}, r"train\[0\] is not an object"),
        ({"train": [], "heldout": [{"id": "a"}]}, r"heldout\[0\] lacks"),
    ],
)
def test_a_split_with_a_broken_row_is_refused_by_name(tmp_path, rows, said):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, **rows}))
    with pytest.raises(stt_dataset.SttError, match=said):
        stt_dataset.read_split(path)


def test_a_split_listing_one_clip_id_twice_is_refused(tmp_path):
    row = {"id": "a", "audio": "a.wav", "sha256": "0" * 64, "samples": 16000, "completion": "x"}
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, "train": [row], "heldout": [row]}))
    with pytest.raises(stt_dataset.SttError, match="'a' is listed twice"):
        stt_dataset.read_split(path)


@pytest.mark.parametrize("fmt", ["litertlm", "tflite", "onnx"])
def test_a_precision_folder_is_known_by_its_file_and_its_runs_record(tmp_path, fmt):
    folder = tmp_path / "c" / "x"
    folder.mkdir(parents=True)
    (folder / stt_dataset.FOLDER_FILES[fmt]).write_text("x")
    record = tmp_path / "c" / stt_dataset.CONVERT_RECORD_NAME
    is_folder = {
        "litertlm": stt_dataset.is_stt_litert_folder,
        "tflite": stt_dataset.is_stt_litert_folder,
        "onnx": stt_dataset.is_stt_onnx_folder,
    }
    assert set(is_folder) == set(stt_dataset.FOLDER_FILES)
    assert not is_folder[fmt](folder)  # no record
    record.write_text(json.dumps({"direction": "vla", "format": fmt}))
    assert not is_folder[fmt](folder)
    for other in set(stt_dataset.FOLDER_FILES) - {fmt}:
        # The record names a format whose file the folder does not hold.
        record.write_text(json.dumps({"direction": stt_dataset.DIRECTION, "format": other}))
        assert not stt_dataset.is_stt_litert_folder(folder)
        assert not stt_dataset.is_stt_onnx_folder(folder)
    record.write_text(json.dumps({"direction": stt_dataset.DIRECTION, "format": fmt}))
    assert is_folder[fmt](folder)
    other_kind = (
        stt_dataset.is_stt_litert_folder if fmt == "onnx" else stt_dataset.is_stt_onnx_folder
    )
    assert not other_kind(folder)


def test_each_litert_format_writes_the_file_stt_dataset_knows_its_folder_by():
    for fmt, name in stt_litert.FILE_NAMES.items():
        assert stt_dataset.FOLDER_FILES[fmt] == name
    assert set(stt_litert.FILE_NAMES) == set(stt_dataset.LITERT_FORMATS)


@pytest.mark.parametrize("fmt", ["litertlm", "tflite"])
def test_a_precision_folders_file_names_it_only_as_its_runs_format(tmp_path, fmt):
    folder = tmp_path / "c" / "int8"
    folder.mkdir(parents=True)
    for name in stt_litert.FILE_NAMES.values():
        (folder / name).write_bytes(b"x")
    (folder / "tokenizer.json").write_text("{}")
    (tmp_path / "c" / stt_dataset.CONVERT_RECORD_NAME).write_text(
        json.dumps({"direction": stt_dataset.DIRECTION, "format": fmt})
    )
    other = next(f for f in stt_litert.FILE_NAMES if f != fmt)
    assert stt_dataset.stt_litert_folder(folder) == folder
    assert stt_dataset.stt_litert_folder(folder / stt_litert.FILE_NAMES[fmt]) == folder
    # The other format's file, left beside it, is not what this run wrote.
    assert stt_dataset.stt_litert_folder(folder / stt_litert.FILE_NAMES[other]) is None
    assert stt_dataset.stt_litert_folder(folder / "tokenizer.json") is None


def test_sha256_file_reads_a_file_longer_than_one_block(tmp_path):
    import hashlib

    data = bytes(range(256)) * 9000  # 2.3 MB, three blocks
    (tmp_path / "f").write_bytes(data)
    assert stt_dataset.sha256_file(tmp_path / "f") == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("kitten", "sitting", 3),
        ("ab", "ba", 2),
        ("a", "abcd", 3),
        ("flaw", "lawn", 2),
    ],
)
def test_edit_distance_counts_each_edit_once(a, b, distance):
    assert stt_dataset.edit_distance(list(a), list(b)) == distance
    assert stt_dataset.edit_distance(list(b), list(a)) == distance


def test_corpus_cer_weights_rows_by_their_characters():
    scores = [stt_dataset.score("abcd", "abcd"), stt_dataset.score("e", "f")]
    assert stt_dataset.corpus_cer(scores) == pytest.approx(1 / 5)
    assert stt_dataset.corpus_cer([]) is None


def test_paired_difference_refuses_rows_that_do_not_pair():
    assert stt_dataset.paired_difference([0], [0, 1], [1, 1]) is None
    assert stt_dataset.paired_difference([0, 1], [0], [1, 1]) is None
    assert stt_dataset.paired_difference([0, 0], [0, 0], [0, 0]) is None


def test_paired_difference_interval_is_the_rows_percentiles():
    better = stt_dataset.paired_difference([1] * 30, [0] * 30, [4] * 30)
    assert better is not None and better.resolved_better and not better.resolved_worse
    assert (better.low, better.high) == (pytest.approx(-0.25), pytest.approx(-0.25))
    assert better.rows == 30 and better.rows_differing == 30
    # one row in ten worse: the interval brackets the difference and is not one point
    d = stt_dataset.paired_difference([0] * 40, [1] * 4 + [0] * 36, [1] * 40)
    assert d is not None and d.difference == pytest.approx(0.1) and d.rows_differing == 4
    assert 0 < d.low < 0.1 < d.high < 0.25
    # an interval whose top is zero is not resolved better
    edge = stt_dataset.PairedDifference(0.2, 0.1, -0.1, -0.2, 0.0, 10, 3)
    assert not edge.resolved_better and not edge.resolved_worse
    as_dict = better.as_dict()
    assert as_dict["interval_95"] == [better.low, better.high]
    assert as_dict["method"] == "percentile bootstrap over rows, 10000 resamples, seed 0"


def test_paired_difference_interval_matches_a_plain_bootstrap():
    import random

    rng = random.Random(7)
    ref = [rng.randrange(4) for _ in range(25)]
    cand = [rng.randrange(4) for _ in range(25)]
    units = [rng.randrange(1, 9) for _ in range(25)]
    d = stt_dataset.paired_difference(ref, cand, units)
    assert d is not None
    draws_rng = random.Random(0)
    draws = []
    for _ in range(10_000):
        picked = [draws_rng.randrange(25) for _ in range(25)]
        draws.append(sum(cand[i] - ref[i] for i in picked) / sum(units[i] for i in picked))
    draws.sort()
    assert (d.low, d.high) == (draws[249], draws[9750])


def test_a_clip_and_a_split_cannot_be_changed_after_reading():
    import dataclasses

    clip = stt_dataset.Clip("a", Path("a.wav"), "0", 1, "t", None, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        clip.text = "u"
    split = stt_dataset.SttSplit(Path("s"), {}, (), ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        split.train = (clip,)
    score = stt_dataset.score("a", "b")
    with pytest.raises(dataclasses.FrozenInstanceError):
        score.words = 0
    difference = stt_dataset.PairedDifference(0.2, 0.1, -0.1, -0.2, 0.0, 10, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        difference.low = 0.0


def test_a_split_hashes_its_own_file(tmp_path):
    import hashlib

    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, "train": [], "heldout": []}))
    split = stt_dataset.read_split(path)
    assert split.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_paired_difference_of_one_row_and_of_a_draw_without_units():
    one = stt_dataset.paired_difference([0], [1], [2])
    assert one is not None and one.difference == pytest.approx(0.5)
    # a resample that draws only the row without units counts as no difference, not as a cost
    d = stt_dataset.paired_difference([0, 0], [0, 1], [0, 1])
    assert d is not None and d.low == 0.0 and d.high == 1.0


def test_the_app_profile_constants():
    # The flutter_edge_ai_speech Whisper profile: 80 mel bins, 16 kHz, a 128-token decode window;
    # one feature hop (160) plus one sample is the shortest clip.
    assert stt_dataset.MEL_BINS == 80
    assert stt_dataset.SAMPLE_RATE == 16_000
    assert stt_dataset.WINDOW_SAMPLES == 480_000
    assert stt_dataset.MAX_TOKENS == 128
    assert stt_dataset.MIN_SAMPLES == 161


def _clip_reader() -> dict[str, Any]:
    scope: dict[str, Any] = {}
    exec(stt_dataset.CLIP_SOURCE, scope)  # noqa: S102 - the scripts' own source
    return scope


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"rate": 8000}, "at 8000 Hz"),
        ({"channels": 2}, "2 channel(s)"),
        ({"width": 1}, "8-bit"),
    ],
)
def test_the_clip_reader_refuses_another_format(tmp_path, kw, said):
    path = write_wav(tmp_path / "x.wav", 2000, **kw)
    *_, problem = _clip_reader()["read_wav"](str(path))
    assert problem is not None and said in problem


def test_the_clip_reader_refuses_a_clip_too_short_or_too_long(tmp_path):
    reader = _clip_reader()["read_wav"]
    *_, short = reader(str(write_wav(tmp_path / "s.wav", stt_dataset.MIN_SAMPLES - 1)))
    *_, long = reader(str(write_wav(tmp_path / "l.wav", stt_dataset.WINDOW_SAMPLES + 1)))
    *_, fits = reader(str(write_wav(tmp_path / "f.wav", stt_dataset.WINDOW_SAMPLES)))
    assert short is not None and "fewer than" in short
    assert long is not None and "30 s window" in long
    assert fits is None


def test_the_clip_reader_refuses_a_cut_file(tmp_path):
    path = write_wav(tmp_path / "c.wav", 4000)
    path.write_bytes(path.read_bytes()[:-100])
    *_, problem = _clip_reader()["read_wav"](str(path))
    assert problem is not None and "cut short" in problem


def test_clip_samples_refuses_changed_bytes(tmp_path):
    path = write_wav(tmp_path / "c.wav", 4000, value=3)
    scope = _clip_reader()
    with pytest.raises(ValueError, match="changed after prepare"):
        scope["clip_samples"](str(path), "0" * 64)


# --- prepare -------------------------------------------------------------------------------------


def test_prepare_writes_a_split_with_its_clips(tmp_path):
    result = prepare(tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    split = stt_dataset.read_split(tmp_path / "prep" / "split.json")
    assert len(split.train) + len(split.heldout) == 40
    assert len(split.heldout) == 8
    for clip in (*split.train, *split.heldout):
        assert clip.audio.is_file() and clip.audio.parent.name == "audio"
        assert stt_dataset.sha256_file(clip.audio) == clip.sha256


def test_prepare_keeps_a_group_on_one_side(tmp_path):
    result = prepare(tmp_path, groups=10)
    assert result.outcome is Outcome.PASSED
    split = stt_dataset.read_split(tmp_path / "prep" / "split.json")
    assert not {c.group for c in split.train} & {c.group for c in split.heldout}


def test_prepare_runs_again_into_its_own_folder(tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    assert prepare(tmp_path).outcome is Outcome.PASSED


def test_prepare_refuses_a_folder_it_did_not_write(tmp_path):
    (tmp_path / "prep").mkdir()
    (tmp_path / "prep" / "mine.txt").write_text("x")
    result = prepare(tmp_path)
    assert result.outcome is Outcome.UNCHECKED
    assert not (tmp_path / "prep" / "split.json").exists()


def test_prepare_refuses_a_prompt_and_names_the_row(tmp_path):
    data = write_rows(tmp_path, 4, prompt="say it")
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=data, output_dir=tmp_path / "p", base_model="openai/whisper-tiny"
        )
    )
    detail = " ".join(c.detail for c in result.checks.checks)
    assert result.outcome is not Outcome.PASSED and "prompt" in detail


def test_prepare_names_every_clip_it_cannot_read_and_hints_at_ffmpeg(tmp_path):
    data = write_rows(tmp_path, 6)
    write_wav(tmp_path / "clips" / "c1.wav", 3000, rate=44100)
    write_wav(tmp_path / "clips" / "c4.wav", 3000, channels=2)
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=data, output_dir=tmp_path / "p", base_model="openai/whisper-tiny"
        )
    )
    detail = " ".join(c.detail for c in result.checks.checks)
    assert "c1.wav" in detail and "c4.wav" in detail and "ffmpeg" in detail
    assert not (tmp_path / "p" / "split.json").exists()


def test_prepare_refuses_an_unknown_language(tmp_path):
    data = write_rows(tmp_path, 4, language="xx")
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=data, output_dir=tmp_path / "p", base_model="openai/whisper-tiny"
        )
    )
    assert result.outcome is not Outcome.PASSED
    assert "xx" in " ".join(c.detail for c in result.checks.checks)


def test_prepare_refuses_a_base_model_that_is_not_a_whisper(tmp_path):
    data = write_rows(tmp_path, 4)
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=data, output_dir=tmp_path / "p", base_model="google/gemma-3-270m-it"
        )
    )
    assert result.outcome is Outcome.UNCHECKED


# --- a fake toolchain ---------------------------------------------------------------------------


@dataclass
class FakeSttToolchain:
    """Stands in for `envs.StageEnv.run`: the device probe, then whichever stage script ran."""

    probe_device: str | None = "cuda"
    returncode: int = 0
    stderr: str = ""
    # Called with (script name, spec) and returns the result the script writes, or None.
    answer: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None
    specs: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    # The environment each stage script was run with (`env=`), in order.
    run_envs: list[Any] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        if len(args) >= 2 and args[1] == "-c":
            fields = (
                {"cuda_build": "12.8", "device_count": 1} if self.probe_device == "cuda" else {}
            )
            return subprocess.CompletedProcess(
                args, 0, probe_answer(self.probe_device, **fields) + "\n", ""
            )
        script = Path(args[1]).name
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append((script, spec))
        self.run_envs.append(kwargs.get("env"))
        result = self.answer(script, spec) if self.answer else None
        if result is not None:
            Path(spec["result_out"]).write_text(json.dumps(result), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", self.stderr)


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeSttToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeSttToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


MODEL_FILES = {
    "config.json": json.dumps({"model_type": "whisper", "num_mel_bins": 80}),
    "model.safetensors": "weights",
    "tokenizer.json": "{}",
    "generation_config.json": "{}",
}


def trained(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
    if script != stt_tune.SCRIPT_NAME:
        return None
    out = Path(spec["model_out"])
    out.mkdir(parents=True)
    for name, text in MODEL_FILES.items():
        (out / name).write_text(text)
    return {
        "stage": "done",
        "versions": {"torch": "2.15.0"},
        "language": "sw",
        "languages": {"sw": len(spec["train"])},
        "detected": None,
        "loss": {"first": 2.5, "last": 0.5, "last_20_mean": 0.7},
        "changed_tensors": 64,
        "train_seconds": 3.0,
    }


def tune(tmp_path: Path, **kw: Any) -> stt_tune.SttTuneResult:
    if not (tmp_path / "prep" / "split.json").exists():
        assert prepare(tmp_path).outcome is Outcome.PASSED
    request = stt_tune.SttTuneRequest(
        data=tmp_path / "prep" / "split.json", output_dir=tmp_path / "tune", **kw
    )
    return stt_tune.run_stt_tune(request)


# --- tune ----------------------------------------------------------------------------------------


def test_tune_writes_the_merged_checkpoint_and_its_record(toolchain, tmp_path):
    toolchain.answer = trained
    result = tune(tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    record = json.loads((tmp_path / "tune" / "litetune.json").read_text())
    assert record["direction"] == "stt" and record["language"] == "sw"
    assert record["base_revision"] == stt_dataset.MODELS["openai/whisper-tiny"]
    assert set(record["files"]) == set(MODEL_FILES)
    assert stt_dataset.is_stt_model(tmp_path / "tune")
    assert stt_dataset.checkpoint_dir(tmp_path / "tune") == tmp_path / "tune" / "model"
    assert (tmp_path / "tune" / "tune.json").is_file()


def test_tune_hands_the_script_the_defaults_and_the_steps(toolchain, tmp_path):
    toolchain.answer = trained
    result = tune(tmp_path)
    script, spec = toolchain.specs[-1]
    assert script == stt_tune.SCRIPT_NAME
    assert spec["method"] == "lora" and spec["lora_rank"] == 32 and spec["lora_alpha"] == 64
    assert spec["learning_rate"] == 1e-3 and spec["batch_size"] == 16
    assert spec["steps"] == result.steps == stt_tune.plan_steps(5.0, 32, 16) == 10
    assert spec["device"] == "cuda"
    assert all(Path(r["audio"]).is_file() for r in spec["train"])


def test_full_tuning_takes_its_own_rate_and_no_lora(toolchain, tmp_path):
    toolchain.answer = trained
    tune(tmp_path, method="full")
    spec = toolchain.specs[-1][1]
    assert spec["learning_rate"] == 1e-5 and spec["lora_rank"] is None


def test_a_transcript_too_long_fails_the_rows_check(toolchain, tmp_path):
    toolchain.returncode = stt_tune.REFUSED_EXIT
    toolchain.answer = lambda s, spec: {
        "stage": "data",
        "refused": "row-000003 (140 tokens)",
        "refused_check": "rows",
    }
    result = tune(tmp_path)
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert [c.name for c in failed] == [stt_tune.ROWS_CHECK]
    assert not (tmp_path / "tune" / "model").exists()
    assert (tmp_path / "tune" / "train.log").is_file()


def test_a_killed_run_is_could_not_check(toolchain, tmp_path):
    toolchain.returncode = -9
    toolchain.answer = lambda s, spec: {"stage": "train"}
    result = tune(tmp_path)
    assert result.outcome is Outcome.UNCHECKED
    assert not (tmp_path / "tune" / "model").exists()


def test_a_run_that_ends_before_saving_keeps_nothing(toolchain, tmp_path):
    toolchain.answer = lambda s, spec: {"stage": "train"}
    result = tune(tmp_path)
    assert result.outcome is Outcome.UNCHECKED
    assert not (tmp_path / "tune" / "litetune.json").exists()


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"method": "qlora"}, "--method"),
        ({"method": "full", "lora_rank": 8}, "--lora-rank"),
        ({"batch_size": 0}, "--batch-size"),
        ({"epochs": float("nan")}, "--epochs"),
        ({"model": "google/gemma-3-270m-it"}, "Whisper"),
    ],
)
def test_tune_refuses_a_request_it_cannot_run(tmp_path, kw, said):
    with pytest.raises(stt_tune.SttTuneError, match=said):
        stt_tune.SttTuneRequest(data=tmp_path / "s.json", output_dir=tmp_path / "t", **kw)


def test_the_training_script_compiles():
    compile(stt_tune._TRAIN_SCRIPT, "stt_train_script.py", "exec")
    assert "@" not in stt_tune._TRAIN_SCRIPT.split("def write")[0].replace("@property", "")


# --- convert litertlm -------------------------------------------------------------------------


SIGNATURES = {
    "encode": {"inputs": ["args_0"], "outputs": ["output_0"]},
    "decode": {"inputs": ["args_0", "args_1", "args_2"], "outputs": ["output_0"]},
}


SHARED_TABLE: dict[str, Any] = {"tensor": "embed", "int8_per_row": True, "shared": True}
# The script's read-back of the int8 output projection and the table against its grid
# (`match_head`): both exactly its values.
HEAD_SAME: dict[str, Any] = {"head": True, "table": True}
TUNED: dict[str, Any] = {"tuned": True, "kl_before": 0.02, "kl_kept": 0.015, "step_kept": 400}
TRAINED: dict[str, Any] = {"trained": True, "kl_before": 0.05, "kl_kept": 0.0125, "step_kept": 700}


def container_report(precision: str, **change: Any) -> dict[str, Any]:
    """What the script reads back from a precision's `.litertlm` (`read_container`) when it is
    the container the app reads."""
    return {
        "bytes": 100,
        "magic": "LITERTLM",
        "major_version": 1,
        "sections_in_file": True,
        "graph_metadata": ["min_runtime_version"],
        "sections": [
            {"type": "Speech2TextMetadataProto", "items": {"sha256": "m"}, "bytes": 8},
            {"type": "HF_Tokenizer_Zlib", "items": {"sha256": "t"}, "bytes": 40},
            {
                "type": "TFLiteModel",
                "items": {"model_type": "tf_lite_encoder_decoder", "sha256": "g"},
                "bytes": 50,
            },
        ],
        "graph_sha256": "graph-" + precision,
        "graph_same": True,
        "tokenizer_same": True,
        "tokenizer_size_matches": True,
        "metadata": {"asr_model_type": "whisper", "decode_stop_token_id": 50257},
        "stop_token_id": 50257,
        **change,
    }


def graph_report(precision: str, **change: Any) -> dict[str, Any]:
    """What the script reads back from a precision's bare `model.tflite` (`read_graph`) when it
    is the graph the export wrote."""
    return {
        "bytes": 50,
        "graph_sha256": "graph-" + precision,
        "graph_metadata": ["min_runtime_version"],
        "graph_same": True,
        **change,
    }


def exported(
    match: dict[str, Any] | None = None,
    fp32_diff: float = 1e-5,
    fc_found: int = 64,
    fp16_table: str = "float32",
    tables: list[dict[str, Any]] | None = None,
    tuning: dict[str, Any] | None = None,
    containers: dict[str, dict[str, Any]] | None = None,
    graphs: dict[str, dict[str, Any] | None] | None = None,
):
    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        if script != stt_litert.SCRIPT_NAME:
            return None
        files = {}
        for entry in spec["precisions"]:
            precision = entry["precision"]
            Path(entry["path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(entry["path"]).write_bytes(b"tflite " + precision.encode())
            files[precision] = {
                "signatures": SIGNATURES,
                "logits_max_abs": fp32_diff if precision == "fp32" else 0.3,
                "prompt_argmax_same": True,
                "seconds": 1.0,
            }
            # The script packs a container, or copies the graph as the folder's model.tflite.
            if "container" in entry:
                Path(entry["container"]).parent.mkdir(parents=True, exist_ok=True)
                Path(entry["container"]).write_bytes(b"litertlm " + precision.encode())
                files[precision]["container"] = (containers or {}).get(
                    precision
                ) or container_report(precision)
            else:
                Path(entry["tflite"]).parent.mkdir(parents=True, exist_ok=True)
                Path(entry["tflite"]).write_bytes(b"tflite " + precision.encode())
                files[precision]["graph"] = (
                    graphs[precision]
                    if graphs is not None and precision in graphs
                    else graph_report(precision)
                )
        result: dict[str, Any] = {
            "stage": "done",
            "wrapper": {"encoder_max_abs": 5e-5, "decoder_max_abs": 4e-5},
            "files": files,
        }
        if any(e["precision"] == "fp16" for e in spec["precisions"]):
            result["fp16_table"] = {
                "table": fp16_table,
                "bytes": 1,
                "fp32_bytes": 2,
                "fp32_shared": True,
                "shared": fp16_table == "float32",
            }
        if any(e["precision"] == "int4" for e in spec["precisions"]):
            trained = bool(spec["calibration"])
            result["int4"] = {
                "method": "qat" if trained else "round_to_nearest",
                "clips": len(spec["calibration"]),
                # Whisper tiny: 24 encoder and 40 decoder fully connected weights at int4, the
                # output projection at int8 in the embedding table's buffer, two convolutions
                # and every other constant float32.
                "fc_expected": 64,
                "fc_int4_found": fc_found,
                "head_expected": 1,
                "head_int8_found": 1,
                "not_int4_block32": [],
                "convs": 2,
                "conv_other": [],
                "quantized_other": [],
                "match": match
                if match is not None
                else {"pairs": 64, "unmatched": [], "absent": [], "head": HEAD_SAME}
                if trained
                else {},
                "tables": tables if tables is not None else [SHARED_TABLE],
            }
            if trained:
                result["int4"]["qat"] = TRAINED
                result["int4"]["tuning"] = (
                    tuning
                    if tuning is not None
                    else {"tuned": True, "kl_before": 0.02, "kl_kept": 0.015, "step_kept": 400}
                )
        return result

    return answer


def convert(tmp_path: Path, toolchain: FakeSttToolchain, **kw: Any) -> stt_litert.SttConvertResult:
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    return stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(tmp_path / "tune"), output_dir=tmp_path / "lit", **kw
        )
    )


def test_convert_writes_one_folder_per_precision(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    for precision in stt_litert.PRECISIONS:
        folder = tmp_path / "lit" / precision
        assert (folder / stt_litert.FILE_NAME).is_file() and (folder / "tokenizer.json").is_file()
        assert not (folder / "config.json").exists()
        assert stt_dataset.is_stt_litert_folder(folder)
        assert not stt_dataset.is_stt_model(folder)
    record = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert record["language"] == "sw" and record["format"] == "litertlm"
    assert record["files"]["int8"]["recipe"] == stt_litert.INT8_RECIPE
    assert record["files"]["fp16"]["storage"] == stt_litert.FP16_TABLES["float32"]["storage"]
    assert record["fp16_table"]["table"] == "float32"
    assert record["checkpoint_sha256"] == stt_dataset.checkpoint_digests(tmp_path / "tune")
    assert "model.safetensors" in record["checkpoint_sha256"]


def test_int4_is_trained_on_the_split_tune_recorded(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    spec = toolchain.specs[-1][1]
    # Every training clip but the ones QAT and the tuning choose their step by.
    assert len(spec["calibration"]) + len(spec["tuning"]["choose"]) == 32
    int4 = next(e for e in spec["precisions"] if e["precision"] == "int4")
    assert any(r.get("algorithm_key") == "dequantized_weight_recovery" for r in int4["rules"])


def test_int4_weights_that_are_not_the_scripts_fail(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported(
        match={"pairs": 63, "unmatched": ["decoder.layers.0.fc1"], "absent": [], "head": HEAD_SAME}
    )
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_litert.INT4_CHECK]
    assert not (tmp_path / "lit" / "int4").exists()


def test_an_fp32_file_off_the_graph_fails_parity(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported(fp32_diff=0.5)
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    assert stt_litert.PARITY_CHECK in [
        c.name for c in result.checks.checks if c.outcome is Outcome.FAILED
    ]


def test_a_base_without_a_split_rounds_int4_with_a_caveat(toolchain, tmp_path):
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model="openai/whisper-tiny", output_dir=tmp_path / "lit", recipes=("int4",)
        )
    )
    check = next(c for c in result.checks.checks if c.name == stt_litert.INT4_CHECK)
    assert check.outcome is Outcome.PASSED and check.caveat
    spec = toolchain.specs[-1][1]
    assert spec["revision"] == stt_dataset.MODELS["openai/whisper-tiny"]
    assert spec["calibration"] == []


def test_wrong_signatures_fail(toolchain, tmp_path):
    check = stt_litert._signature_check("fp16", {"signatures": {"serving_default": {}}})
    assert check.outcome is Outcome.FAILED
    assert stt_litert._signature_check("fp16", {}).outcome is Outcome.UNCHECKED


def test_convert_refuses_an_unknown_precision(tmp_path):
    with pytest.raises(stt_litert.SttConvertError, match="int2"):
        stt_litert.SttConvertRequest(
            model="openai/whisper-tiny", output_dir=tmp_path, recipes=("int2",)
        )


def test_the_export_script_compiles():
    compile(stt_litert._EXPORT_SCRIPT, "stt_export_script.py", "exec")


def test_the_app_mask_is_causal_and_masks_padding():
    import types

    np = pytest.importorskip("numpy")
    scope: dict[str, Any] = {"__file__": "stt_export_script.py"}
    exec(stt_litert._EXPORT_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102
    m = scope["app_mask"](types.SimpleNamespace(full=np.full), 4)[0, 0]
    assert m[0, 0] == 0 and m[0, 1] < -1e8
    assert (m[3, :4] == 0).all() and m[3, 4] < -1e8
    assert (m[10, :4] == 0).all() and (m[10, 4:] < -1e8).all()


# --- convert onnx ------------------------------------------------------------------------------


ONNX_TUNED_WEIGHTS = 21
# What an int4 folder's saved graphs hold (`int4_inventory`): every linear weight int4, the
# output projection int8 per row and read by the token lookup, the convolutions float.
ONNX_INT4_WEIGHTS: dict[str, dict[str, Any]] = {
    "encoder": {
        "matmul": 20,
        "matmul_int4": 20,
        "attention": 4,
        "attention_int4": 4,
        "conv": 2,
        "conv_float": 2,
        "float_matmul": 0,
        "float_table": 0,
        "head": None,
        "lookups": [],
        "other_dequantize": [],
    },
    "decoder": {
        "matmul": 24,
        "matmul_int4": 24,
        "attention": 0,
        "attention_int4": 0,
        "conv": 0,
        "conv_float": 0,
        "float_matmul": 0,
        "float_table": 0,
        "head": {"bits": 8, "block_size": 512, "blocks": 1, "K": 384},
        "lookups": [{"bits": 8, "reads_head": True}],
        "other_dequantize": [],
    },
}


def built(
    fail: set[str] = frozenset(),  # type: ignore[assignment]
    probe_same: bool = True,
    graphs: dict[str, Any] | None = None,
    int4: dict[str, Any] | None = None,
):
    """The ONNX build script's answer: every variant built, its table shared and, with
    calibration clips, its int4 the tuned weights; `graphs` and `int4` replace what it reports."""

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        if script != stt_onnx.SCRIPT_NAME:
            return None
        builds, folders, rewrites = {}, {}, {}
        tuned = bool(spec.get("calibration"))
        for v in spec["variants"]:
            ok = v["name"] not in fail
            if ok:
                Path(v["path"]).mkdir(parents=True)
                # The builder's whisper.py writes the provider in the encoder's and the decoder's
                # session_options; the CPU gets none.
                options: list[dict[str, Any]] = (
                    [] if v["provider"] == "cpu" else [{v["provider"]: {}}]
                )
                sessions = {"session_options": {"provider_options": options}}
                config = {"model": {"type": "whisper", "encoder": sessions, "decoder": sessions}}
                (Path(v["path"]) / "genai_config.json").write_text(json.dumps(config))
                (Path(v["path"]) / "tokenizer.json").write_text(json.dumps(TOKENIZER))
                quantized = v["precision"] in ("int8", "int4")
                rewrites[v["name"]] = {
                    "bytes_built": 3_000_000,
                    "bytes": 2_000_000,
                    "table": {
                        "kind": "quantized" if quantized else "float",
                        "table_bytes": 1_000_000,
                        **(
                            {
                                "bits": 8,
                                "block_size": 512 if v["precision"] == "int4" else 32,
                                "moved": 0.006,
                            }
                            if quantized
                            else {}
                        ),
                    },
                }
                if v["precision"] == "int8":
                    rewrites[v["name"]]["encoder_attention"] = {
                        "attention": 4,
                        "int8": 4,
                        "written": [f"a{i}" for i in range(4)],
                        "max_moved": 0.004,
                    }
                if v["precision"] == "int4":
                    rewrites[v["name"]]["int4_weights"] = ONNX_INT4_WEIGHTS
                if quantized and v["provider"] == "cpu":
                    rewrites[v["name"]]["float16_storage"] = {
                        "encoder": {
                            "tensors": 20,
                            "bytes_before": 12_000_000,
                            "bytes_after": 6_000_000,
                        },
                        "decoder": {
                            "tensors": 5,
                            "bytes_before": 1_000_000,
                            "bytes_after": 500_000,
                        },
                        "float32_left": [],
                    }
                if tuned and v["precision"] == "int4":
                    rewrites[v["name"]]["int4"] = {
                        "written": [f"w{i}" for i in range(ONNX_TUNED_WEIGHTS - 1)] + ["proj_out"],
                        "read_back_max_abs": 0.0,
                    }
            builds[v["name"]] = {"returncode": 0 if ok else 1, "seconds": 1.0, "tail": "boom"}
            if ok and v["provider"] == "cpu":
                folders[v["name"]] = {"tokens": [1, 2], "same": probe_same}
        out = {
            "stage": "done",
            "builds": builds,
            "graphs": rewrites if graphs is None else graphs,
            "probe": {"reference": [1, 2], "folders": folders},
        }
        if tuned:
            out["int4"] = (
                {"weights": ONNX_TUNED_WEIGHTS, "qat": TRAINED, "tuning": TUNED}
                if int4 is None
                else int4
            )
        return out

    return answer


def test_convert_onnx_writes_a_folder_per_provider_and_precision(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built()
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "onnx")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert len(result.folders) == 12
    assert stt_dataset.is_stt_onnx_folder(tmp_path / "onnx" / "cpu-int4")
    spec = toolchain.specs[-1][1]
    int4 = next(v for v in spec["variants"] if v["name"] == "cpu-int4")
    assert int4["options"] == ["--extra_options", "algo_config=k_quant"]
    assert spec["probe_clip"] is not None
    record = json.loads((tmp_path / "onnx" / "convert.json").read_text())
    assert record["checkpoint_sha256"] == stt_dataset.checkpoint_digests(tmp_path / "tune")


def test_a_whisper_webgpu_folder_adds_up_its_matmuls_in_float32(toolchain, tmp_path):
    toolchain.answer = built()
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onnx")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    for name in ("webgpu-fp32", "webgpu-int4"):
        left = json.loads((tmp_path / "onnx" / name / "genai_config.json").read_text())
        assert left["model"]["encoder"]["session_options"]["provider_options"] == [{"webgpu": {}}]
        check = stt_onnx.ACCUMULATION_CHECK.format(variant=name)
        assert not any(c.name == check for c in result.checks.checks)
    for name in ("webgpu-fp16", "webgpu-int8"):
        config = json.loads((tmp_path / "onnx" / name / "genai_config.json").read_text())
        for section in ("encoder", "decoder"):
            options = config["model"][section]["session_options"]["provider_options"]
            assert options == [{"webgpu": {"enableMatmulFp32Accumulation": "1"}}], (name, section)
        check = stt_onnx.ACCUMULATION_CHECK.format(variant=name)
        assert any(c.name == check and c.outcome is Outcome.PASSED for c in result.checks.checks)
    cpu = json.loads((tmp_path / "onnx" / "cpu-fp32" / "genai_config.json").read_text())
    assert cpu["model"]["encoder"]["session_options"]["provider_options"] == []
    # convert.json carries the check.
    said = (tmp_path / "onnx" / "convert.json").read_text()
    assert stt_onnx.ACCUMULATION_CHECK.format(variant="webgpu-fp16") in said


def test_a_whisper_webgpu_folder_with_no_webgpu_session_fails_and_is_not_kept(toolchain, tmp_path):
    answer = built()

    def plant(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        got = answer(script, spec)
        for v in spec["variants"]:
            if v["name"] == "webgpu-int8":
                (Path(v["path"]) / "genai_config.json").write_text('{"model": {}}')
        return got

    toolchain.answer = plant
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onnx")
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_onnx.ACCUMULATION_CHECK.format(variant="webgpu-int8")]
    assert not (tmp_path / "onnx" / "webgpu-int8").exists()


@pytest.mark.parametrize(
    "error",
    [
        OSError("gone"),
        UnicodeDecodeError("utf-8", b"", 0, 1, "bad"),
        ValueError("x"),
        KeyError("model"),
        TypeError("x"),
    ],
)
def test_a_whisper_config_that_cannot_be_edited_fails_its_check(
    toolchain, tmp_path, monkeypatch, error
):
    # As onnx_convert._webgpu_accumulation catches them: a check that fails, not a traceback.
    def refuse(path: Path) -> list[str]:
        raise error

    monkeypatch.setattr(stt_onnx.onnx_convert, "add_webgpu_fp32_accumulation", refuse)
    toolchain.answer = built()
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(
            model="openai/whisper-tiny", output_dir=tmp_path / "onnx", recipes=("fp16",)
        )
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_onnx.ACCUMULATION_CHECK.format(variant="webgpu-fp16")]
    assert not (tmp_path / "onnx" / "webgpu-fp16").exists()


def test_an_fp32_folder_that_decodes_otherwise_fails(toolchain, tmp_path):
    toolchain.answer = built(probe_same=False)
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(
            model="openai/whisper-tiny", output_dir=tmp_path / "onnx", providers=("cpu",)
        )
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_onnx.PROBE_CHECK.format(variant="cpu-fp32")]
    assert not (tmp_path / "onnx" / "cpu-int8").exists()


def test_a_build_that_fails_is_named(toolchain, tmp_path):
    toolchain.answer = built(fail={"cuda-fp16"})
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onnx")
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_onnx.BUILD_CHECK.format(variant="cuda-fp16")]


def test_the_onnx_script_compiles():
    compile(stt_onnx._ONNX_SCRIPT, "stt_onnx_script.py", "exec")


# --- verify --------------------------------------------------------------------------------------


TOKENIZER = {
    "added_tokens": [
        {"id": 50257, "content": "<|endoftext|>"},
        {"id": 50258, "content": "<|startoftranscript|>"},
        {"id": 50318, "content": "<|sw|>"},
        {"id": 50359, "content": "<|transcribe|>"},
        {"id": 50363, "content": "<|notimestamps|>"},
    ],
    "model": {"vocab": {"Ġ": 220}},
}


def converted_folder(tmp_path: Path, tuned: Path, fmt: str = "litertlm") -> Path:
    """The int8 folder a `convert litertlm` (or, with `fmt` "tflite", `convert tflite`) run
    wrote, with its convert.json."""
    root = tmp_path / "lit"
    name = stt_litert.FILE_NAMES[fmt]
    (root / "int8").mkdir(parents=True)
    (root / "int8" / name).write_bytes(b"x")
    (root / "int8" / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    digest = stt_dataset.sha256_file(root / "int8" / name)
    record = {
        "direction": "stt",
        "format": fmt,
        "outcome": "passed",
        "language": "sw",
        "model": str(tuned),
        "files": {"int8": {"sha256": digest, "graph_sha256": "graph-int8"}},
    }
    (root / "convert.json").write_text(json.dumps(record))
    return root / "int8"


def decoded(candidate_ids: Callable[[int], list[int]], text: Callable[[list[int]], str]):
    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        if script == "candidate.py":
            rows = {
                r["id"]: {"ids": candidate_ids(i), "capped": False}
                for i, r in enumerate(spec["rows"])
            }
            runtime = {"accelerator": spec.get("backend"), "fully_accelerated": True}
            out = {"stage": "done", "rows": rows, "runtime": runtime}
            if "container" in spec:
                out["container"] = container_report("int8")
            if "graph" in spec:
                out["graph"] = graph_report("int8")
            return out
        if script == "reference.py":
            sides = {}
            for side in spec["sides"]:
                sides[side["name"]] = {
                    r["id"]: {"ids": [7], "capped": False, "text": "habari"} for r in spec["rows"]
                }
            texts = {k: text(v) for k, v in spec["decode"].items()}
            return {"stage": "done", "sides": sides, "texts": texts}
        return None

    return answer


def verify(tmp_path: Path, toolchain: FakeSttToolchain, **kw: Any) -> stt_verify.SttVerifyRun:
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    return stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"), **kw)
    )


def test_special_ids_come_from_the_folders_tokenizer(tmp_path):
    (tmp_path / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    ids = stt_verify.special_ids(tmp_path, "sw")
    assert ids == {"prompt": [50258, 50318, 50359, 50363], "end": 50257, "space": 220}
    with pytest.raises(stt_verify.SttVerifyError, match="<|fr|>"):
        stt_verify.special_ids(tmp_path, "fr")


def test_verify_scores_both_sides_on_the_held_out_clips(toolchain, tmp_path):
    folder_answer = decoded(lambda i: [7], lambda ids: "habari")
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    _record_digests(folder, stt_dataset.checkpoint_digests(tmp_path / "tune"))
    toolchain.answer = folder_answer
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune"), max_conversion_cost=0.05
        )
    )
    assert run.status == "passed", run.manifest
    m = run.manifest["metrics"]
    assert m["reference"]["rows"] == 8 and m["candidate"]["wer"] == m["reference"]["wer"]
    assert m["candidate"]["rows_identical_to_reference"] == 8
    cost = run.manifest["conversion_cost"]
    assert cost["difference"] == 0 and cost["rows_differing"] == 0
    script, spec = toolchain.specs[-2]
    assert script == "candidate.py" and spec["ids"]["prompt"][1] == 50318


def test_a_resolved_cost_fails_the_gate_and_warns(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    _record_digests(folder, stt_dataset.checkpoint_digests(tmp_path / "tune"))
    toolchain.answer = decoded(lambda i: [9], lambda ids: "kwaheri sana")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune"), max_conversion_cost=0.05
        )
    )
    assert run.status == "failed_gate"
    assert any(str(t).startswith("conversion cost resolved") for t in run.manifest["limitations"])
    assert any("⚠" in line for line in stt_verify.summarise(run.manifest))


def test_without_a_threshold_a_measured_cost_passes_and_still_warns(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    toolchain.answer = decoded(lambda i: [9], lambda ids: "kwaheri")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"))
    )
    assert run.status == "passed"
    assert run.manifest["gate"]["outcome"] == "unchecked"
    assert any(str(t).startswith("conversion cost resolved") for t in run.manifest["limitations"])


def test_with_base_decodes_the_untuned_checkpoint_too(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"), with_base=True)
    )
    sides = toolchain.specs[-1][1]["sides"]
    assert [s["name"] for s in sides] == ["reference", "base"]
    assert sides[1]["model"] == "openai/whisper-tiny"
    assert run.manifest["tuning_gain"] is not None


def test_a_candidate_the_gpu_refuses_is_could_not_check(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    toolchain.returncode = 3
    toolchain.answer = lambda s, spec: {"stage": "load", "refused": "LiteRT could not compile"}
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"), backend="gpu")
    )
    assert run.status == "failed_harness"
    assert "could not compile" in json.dumps(run.manifest["checks"])


def test_the_gate_reads_the_interval():
    cost = stt_dataset.PairedDifference(0.3, 0.32, 0.02, 0.01, 0.03, 100, 10)
    assert stt_verify.gate(cost, 0.005)[0] == "failed_gate"
    assert stt_verify.gate(cost, 0.05)[0] == "passed"
    assert stt_verify.gate(cost, 0.02)[0] == "inconclusive"


def test_the_verify_scripts_compile():
    for source in (stt_verify.LITERT_SCRIPT, stt_verify.ONNX_SCRIPT, stt_verify.REFERENCE_SCRIPT):
        compile(source, "script.py", "exec")


def test_the_decode_step_suppresses_as_the_app_does():
    np = pytest.importorskip("numpy")
    scope: dict[str, Any] = {}
    exec(stt_verify.REFERENCE_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102
    ids = {"prompt": [1, 2], "end": 5, "space": 3}
    logits = np.array([0, 0, 0, 9, 0, 8, 0, 10], np.float32)
    assert scope["step"](np, logits, False, ids) == 3  # 7, above <|endoftext|>, suppressed
    assert scope["step"](np, logits, True, ids) in (0, 1, 2, 4)  # Ġ and the end too at step 0


# --- the CLI ---------------------------------------------------------------------------------


def test_prepare_with_a_whisper_base_model_is_the_speech_path(tmp_path, capsys):
    data = write_rows(tmp_path, 40)
    code = main(
        [
            "prepare",
            "--data",
            str(data),
            "--base-model",
            "openai/whisper-tiny",
            "--output-dir",
            str(tmp_path / "p"),
            "--heldout-size",
            "8",
            "--min-heldout-examples",
            "4",
        ]
    )
    assert code == 0, capsys.readouterr()
    assert stt_dataset.is_stt_split(tmp_path / "p" / "split.json")


def test_prepare_refuses_a_text_flag_on_speech_rows(tmp_path, capsys):
    data = write_rows(tmp_path, 4)
    code = main(
        [
            "prepare",
            "--data",
            str(data),
            "--base-model",
            "openai/whisper-tiny",
            "--output-dir",
            str(tmp_path / "p"),
            "--context-length",
            "512",
        ]
    )
    assert code == 4
    assert "--context-length" in capsys.readouterr().err


def test_tune_on_a_speech_split_refuses_an_llm_flag(toolchain, tmp_path, capsys):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    code = main(
        [
            "tune",
            "--model",
            "openai/whisper-tiny",
            "--data",
            str(tmp_path / "prep" / "split.json"),
            "--output-dir",
            str(tmp_path / "t"),
            "--dtype",
            "bfloat16",
        ]
    )
    assert code == 4 and "--dtype" in capsys.readouterr().err


def test_tune_on_a_speech_split_runs_the_whisper_path(toolchain, tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained
    code = main(
        [
            "tune",
            "--model",
            "openai/whisper-tiny",
            "--data",
            str(tmp_path / "prep" / "split.json"),
            "--output-dir",
            str(tmp_path / "t"),
            "--epochs",
            "1",
        ]
    )
    assert code == 0
    assert toolchain.specs[-1][1]["steps"] == 2


def test_tune_on_a_speech_split_takes_lora_dropout_and_keeps_its_steps(toolchain, tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained
    argv = [
        "tune",
        "--model",
        "openai/whisper-tiny",
        "--data",
        str(tmp_path / "prep" / "split.json"),
    ]
    assert main([*argv, "--output-dir", str(tmp_path / "t"), "--lora-dropout", "0.2"]) == 0
    spec = toolchain.specs[-1][1]
    # 32 clips at batch 16 for the default 5 epochs.
    assert (spec["lora_dropout"], spec["steps"]) == (0.2, 10)


def test_convert_of_a_whisper_refuses_an_llm_flag(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "openai/whisper-tiny",
            "--output-dir",
            str(tmp_path / "c"),
            "--base-model",
            "x/y",
        ]
    )
    assert code == 4 and "--base-model" in capsys.readouterr().err


def test_verify_takes_wer_as_its_scorer():
    args = build_parser().parse_args(
        ["verify", "--model", "m", "--reference", "r", "--data", "d", "--scorer", "wer"]
    )
    assert args.scorer == "wer"


def test_fp16_rules_leave_the_table_float32_or_make_it_int8() -> None:
    rules = stt_litert.precision_rules("fp16", tuned=False)
    assert set(rules) == set(stt_litert.FP16_TABLES)
    assert not any(r["operation"] == "EMBEDDING_LOOKUP" for r in rules["float32"])
    emb = [r for r in rules["int8"] if r["operation"] == "EMBEDDING_LOOKUP"]
    assert len(emb) == 1 and emb[0]["op_config"]["weight_tensor_config"]["num_bits"] == 8
    for table in rules.values():
        fc = [r for r in table if r["operation"] == "FULLY_CONNECTED"]
        cast = [r for r in fc if r["algorithm_key"] != "no_quantize"]
        assert cast and all(r["op_config"]["weight_tensor_config"]["num_bits"] == 16 for r in cast)
    # With the float32 table the output projection keeps reading the table's buffer.
    head = [r for r in rules["float32"] if r["algorithm_key"] == "no_quantize"]
    assert [(r["operation"], r["regex"]) for r in head] == [
        ("FULLY_CONNECTED", stt_litert.HEAD_SCOPE)
    ]
    assert not any(r["algorithm_key"] == "no_quantize" for r in rules["int8"])
    assert stt_litert.precision_rules("int8", tuned=False) == "dynamic_wi8_afp32"


def test_every_precision_names_what_its_file_stores() -> None:
    assert set(stt_litert.STORAGE) == set(stt_litert.PRECISIONS)
    assert stt_litert.STORAGE["fp16"].startswith("fp16 weights, float32 embedding table")
    assert stt_litert.FP16_TABLES["int8"]["storage"].startswith("fp16 weights, int8 embedding")


class _FakeOg:
    """onnxruntime-genai as far as `start_generator` uses it: an encoder that takes one dtype."""

    def __init__(self, np: Any, takes: Any) -> None:
        self.takes = takes
        self.fed: list[Any] = []
        outer = self

        class Generator:
            def __init__(self, model: Any, params: Any) -> None:
                self.named: dict[str, Any] = {}

            def set_inputs(self, named: dict[str, Any]) -> None:
                self.named = named

            def append_tokens(self, tokens: Any) -> None:
                dtype = self.named["audio_features"].dtype
                outer.fed.append(dtype)
                if dtype != outer.takes:
                    expected = "float16" if outer.takes == np.float16 else "float"  # noqa: B023
                    raise RuntimeError(
                        f"Unexpected input data type. expected: (tensor({expected}))"
                    )

        class GeneratorParams:
            def __init__(self, model: Any) -> None:
                pass

            def set_search_options(self, **kw: Any) -> None:
                pass

        self.Generator = Generator
        self.GeneratorParams = GeneratorParams
        self.NamedTensors = dict


@pytest.mark.parametrize("takes", ["float32", "float16"])
def test_an_onnx_encoder_gets_features_in_the_type_it_takes(takes):
    np = pytest.importorskip("numpy")
    scope: dict[str, Any] = {}
    exec(stt_dataset.GENERATOR_SOURCE, scope)  # noqa: S102 - the scripts' own source
    og = _FakeOg(np, np.dtype(takes).type)
    chosen: list[Any] = []
    features = np.zeros((1, 80, 3000), np.float32)
    for _ in range(2):
        scope["start_generator"](og, np, None, features, [1, 2], 128, chosen)
    assert chosen == [np.dtype(takes).type]
    # float16 is tried once, after float32's refusal; the next clip goes straight to it
    assert [np.dtype(d).name for d in og.fed] == (
        ["float32", "float32"] if takes == "float32" else ["float32", "float16", "float16"]
    )


def test_an_onnx_encoder_that_refuses_for_another_reason_is_not_retried():
    np = pytest.importorskip("numpy")
    scope: dict[str, Any] = {}
    exec(stt_dataset.GENERATOR_SOURCE, scope)  # noqa: S102
    og = _FakeOg(np, np.int8)  # refuses float32 naming tensor(float): not the float16 case
    with pytest.raises(RuntimeError, match=r"tensor\(float\)"):
        scope["start_generator"](og, np, None, np.zeros(3, np.float32), [1], 128, [])
    assert len(og.fed) == 1


def test_a_type_once_chosen_is_not_changed_by_a_later_refusal():
    # A clip after float32 was chosen is not retried in float16: the runtime's own refusal stands.
    np = pytest.importorskip("numpy")
    scope: dict[str, Any] = {}
    exec(stt_dataset.GENERATOR_SOURCE, scope)  # noqa: S102
    og = _FakeOg(np, np.float16)
    chosen = [np.float32]
    with pytest.raises(RuntimeError, match=r"tensor\(float16\)"):
        scope["start_generator"](og, np, None, np.zeros(3, np.float32), [1], 128, chosen)
    assert [np.dtype(d).name for d in og.fed] == ["float32"]
    assert chosen == [np.float32]


def test_the_onnx_script_registers_the_webgpu_plugin_before_it_loads_a_folder():
    # onnxruntime-genai 0.20 has no WebGPU provider of its own: without the plugin's
    # registration a webgpu folder is refused ("WebGPU execution provider is not supported in
    # this build", a Mac run on 2026-12-26).
    script = stt_verify.ONNX_SCRIPT
    registered = script.index("og.register_execution_provider_library(")
    assert script.index('if spec["provider"] == "webgpu":') < registered
    assert "onnxruntime_ep_webgpu.get_library_path()" in script
    assert registered < script.index('config = og.Config(spec["folder"])')


def _record_digests(folder: Path, digests: dict[str, str] | None) -> None:
    record_path = folder.parent / "convert.json"
    record = json.loads(record_path.read_text())
    record["checkpoint_sha256"] = digests
    record_path.write_text(json.dumps(record))


def test_checkpoint_digests_cover_the_weights_and_the_config(tmp_path):
    folder = tmp_path / "t" / "model"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    assert stt_dataset.checkpoint_digests(tmp_path / "t") is None  # no weights
    (folder / "model.safetensors").write_bytes(b"w")
    (folder / "tokenizer.json").write_text("{}")
    digests = stt_dataset.checkpoint_digests(tmp_path / "t")
    assert digests is not None and set(digests) == {"config.json", "model.safetensors"}
    assert stt_dataset.checkpoint_digests(tmp_path / "absent") is None


def test_verify_of_a_file_from_its_reference_says_so(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    _record_digests(folder, stt_dataset.checkpoint_digests(tmp_path / "tune"))
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"))
    )
    assert run.status == "passed" and run.manifest["reference_twin"] == "same"
    assert not any("not shown" in str(t) for t in run.manifest["limitations"])


@pytest.mark.parametrize(("gate", "status"), [(None, "unmeasured"), (0.05, "failed_harness")])
def test_verify_against_another_checkpoint_measures_no_cost(toolchain, tmp_path, gate, status):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    digests = dict(stt_dataset.checkpoint_digests(tmp_path / "tune") or {})
    digests["model.safetensors"] = "0" * 64
    _record_digests(folder, digests)
    before = len(toolchain.specs)
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune"), max_conversion_cost=gate
        )
    )
    assert run.status == status and run.manifest["reference_twin"] == "different"
    assert "differ" in json.dumps(run.manifest["checks"])
    assert len(toolchain.specs) == before  # nothing decoded


def test_verify_without_digests_to_compare_says_the_source_is_unshown(toolchain, tmp_path):
    run = verify(tmp_path, toolchain)
    assert run.manifest["reference_twin"] == "unknown"
    assert any("not shown to be the source" in str(t) for t in run.manifest["limitations"])


def test_a_threshold_against_a_reference_not_shown_to_be_the_source_is_not_a_pass(
    toolchain, tmp_path
):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    before = len(toolchain.specs)
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune"), max_conversion_cost=0.05
        )
    )
    assert run.manifest["reference_twin"] == "unknown"
    assert run.status == "failed_harness"
    assert "gate" not in run.manifest and len(toolchain.specs) == before  # refused before decoding
    twin = next(c for c in run.manifest["checks"] if c["name"] == stt_verify.TWIN_CHECK)
    assert twin["outcome"] == "could_not_check" and "--max-conversion-cost" in twin["detail"]


# --- int4 and probe checks that found nothing to compare ------------------------------------------


@pytest.mark.parametrize(
    ("info", "outcome"),
    [
        ({"method": "qat", "clips": 4, "match": {"pairs": 0}}, Outcome.UNCHECKED),
        ({"method": "qat", "clips": 4, "match": {}}, Outcome.UNCHECKED),
        (
            {
                "method": "qat",
                "clips": 4,
                "match": {"pairs": 64, "head": HEAD_SAME},
                "fc_expected": 64,
                "fc_int4_found": 64,
                "head_expected": 1,
                "head_int8_found": 1,
                "tables": [SHARED_TABLE],
                "qat": TRAINED,
                "tuning": TUNED,
            },
            Outcome.PASSED,
        ),
    ],
)
def test_an_int4_check_passes_only_on_weights_paired(info, outcome):
    check = stt_litert._int4_check(info)
    assert check.outcome is outcome, check.detail


def test_an_int4_check_says_when_the_cache_was_refused_or_not_written():
    info = {
        "method": "qat",
        "clips": 4,
        "match": {"pairs": 64, "head": HEAD_SAME},
        "fc_expected": 64,
        "fc_int4_found": 64,
        "head_expected": 1,
        "head_int8_found": 1,
        "tables": [SHARED_TABLE],
        "qat": TRAINED,
        "tuning": TUNED,
    }
    assert not stt_litert._int4_check(info).caveat
    info["cache"] = {"refused": "k: damaged", "not_written": "k: full", "qat_not_written": "q"}
    check = stt_litert._int4_check(info)
    assert check.outcome is Outcome.PASSED
    assert "the int4 cache entry was not read (k: damaged)" in check.caveat
    assert "the int4 weights were not kept for the next convert (k: full)" in check.caveat
    # The final entry written: the one kept after QAT missing spares no next convert anything.
    info["cache"] = {"written": "k", "qat_not_written": "q"}
    assert not stt_litert._int4_check(info).caveat


def test_an_int4_file_is_named_trained_only_when_calibration_clips_were_read(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    record = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert record["files"]["int4"]["recipe"] == stt_litert.recipe_name(
        "int4", tuned=True, int4=record["int4"]
    )
    assert record["files"]["int4"]["recipe"].startswith("readback_")
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model="openai/whisper-tiny", output_dir=tmp_path / "rtn", recipes=("int4",)
        )
    )
    record = json.loads((tmp_path / "rtn" / "convert.json").read_text())
    assert record["files"]["int4"]["recipe"] == stt_litert.recipe_name("int4", tuned=False)


def test_a_cpu_folder_the_probe_says_nothing_about_is_not_installed(toolchain, tmp_path):
    answer = built()

    def silent(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if out is not None:
            out["probe"]["folders"].pop("cpu-int8", None)
        return out

    toolchain.answer = silent
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onx")
    )
    probe = next(
        c for c in result.checks.checks if c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int8")
    )
    assert probe.outcome is Outcome.UNCHECKED
    assert not (tmp_path / "onx" / "cpu-int8").exists()


def test_a_quantized_file_with_logits_that_are_not_numbers_fails():
    entry = {"signatures": SIGNATURES, "logits_max_abs": float("nan"), "prompt_argmax_same": True}
    assert stt_litert._signature_check("int8", entry).outcome is Outcome.FAILED
    assert stt_litert._signature_check("int8", {**entry, "logits_max_abs": None}).outcome is (
        Outcome.FAILED
    )


def test_a_quantized_file_whose_first_token_moved_passes_with_a_caveat():
    entry = {"signatures": SIGNATURES, "logits_max_abs": 0.3, "prompt_argmax_same": False}
    check = stt_litert._signature_check("int4", entry)
    assert check.outcome is Outcome.PASSED and check.caveat
    same = stt_litert._signature_check("int4", {**entry, "prompt_argmax_same": True})
    assert same.outcome is Outcome.PASSED and not same.caveat


def test_onnx_refuses_a_recipe_named_twice(tmp_path):
    with pytest.raises(stt_onnx.SttOnnxError, match="names a precision twice"):
        stt_onnx.SttOnnxRequest(
            model="openai/whisper-tiny", output_dir=tmp_path, recipes=("int8", "int8")
        )


def test_onnx_of_a_checkpoint_with_no_tuned_language_says_which_it_built_for(toolchain, tmp_path):
    toolchain.answer = built()
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onx")
    )
    assert any("built for 'en', litetune's default" in n for n in result.limitations)


# --- the commands as a caller runs them -----------------------------------------------------------


def _gated_folder(tmp_path: Path, toolchain: FakeSttToolchain) -> Path:
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    _record_digests(folder, stt_dataset.checkpoint_digests(tmp_path / "tune"))
    return folder


@pytest.mark.parametrize(
    ("text", "status"), [("habari", Status.PASSED), ("kwaheri sana", Status.FAILED_GATE)]
)
def test_cli_verify_of_a_whisper_exits_by_its_gate(toolchain, tmp_path, text, status):
    folder = _gated_folder(tmp_path, toolchain)
    toolchain.answer = decoded(lambda i: [9], lambda ids: text)
    argv = ["verify", "--model", str(folder), "--reference", str(tmp_path / "tune")]
    argv += ["--data", str(tmp_path / "prep" / "split.json")]
    code = main([*argv, "--max-conversion-cost", "0.05", "--limit", "5"])
    assert code == EXIT_CODES[status]
    assert len(next(s for n, s in reversed(toolchain.specs) if n == "candidate.py")["rows"]) == 5


@pytest.mark.parametrize("extra", [["--scorer", "exact"], ["--reference-role", "untuned_base"]])
def test_cli_verify_of_a_whisper_refuses_an_llm_scorer_or_role(toolchain, tmp_path, extra):
    folder = _gated_folder(tmp_path, toolchain)
    before = len(toolchain.specs)
    data = ["--data", str(tmp_path / "prep" / "split.json")]
    code = main(
        ["verify", "--model", str(folder), "--reference", str(tmp_path / "tune"), *data, *extra]
    )
    assert code == EXIT_CODES[Status.ERROR] and len(toolchain.specs) == before


def test_a_threshold_of_zero_is_a_threshold():
    cost = stt_dataset.PairedDifference(0.25, 0.375, 0.125, 0.0625, 0.25, 40, 6)
    status, check, _ = stt_verify.gate(cost, 0.0)
    assert status == "failed_gate" and check is not None


def test_the_reference_scores_the_candidates_own_ids_with_the_tuned_tokenizer(toolchain, tmp_path):
    folder = _gated_folder(tmp_path, toolchain)
    toolchain.answer = decoded(lambda i: [100 + i], lambda ids: "habari")
    stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"))
    )
    cand = next(s for n, s in reversed(toolchain.specs) if n == "candidate.py")
    ref = next(s for n, s in reversed(toolchain.specs) if n == "reference.py")
    assert ref["decode"] == {r["id"]: [100 + i] for i, r in enumerate(cand["rows"])}
    assert ref["tokenizer"] == str(tmp_path / "tune" / "model")


@pytest.mark.parametrize("reference", [True, False])
def test_verify_takes_what_convert_litertlm_wrote(toolchain, tmp_path, reference):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(tmp_path / "tune"), output_dir=tmp_path / "lit", recipes=("int8",)
        )
    )
    folder = tmp_path / "lit" / "int8"
    (folder / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune") if reference else None
        )
    )
    assert run.manifest["reference_twin"] == "same" and run.status == "passed", run.manifest


def test_verify_takes_what_convert_onnx_wrote(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built()
    stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "onx")
    )
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=tmp_path / "onx" / "cpu-int8", reference=None)
    )
    assert run.manifest["reference_twin"] == "same" and run.status == "passed", run.manifest


def test_an_onnx_folder_that_did_not_load_fails_and_is_not_installed(toolchain, tmp_path):
    answer = built()

    def broken(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if out is not None:
            out["probe"]["folders"]["cpu-int8"] = {"error": "RuntimeError: bad graph"}
        return out

    toolchain.answer = broken
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onx")
    )
    probe = next(
        c for c in result.checks.checks if c.name == stt_onnx.PROBE_CHECK.format(variant="cpu-int8")
    )
    assert probe.outcome is Outcome.FAILED and "bad graph" in probe.detail
    assert not (tmp_path / "onx" / "cpu-int8").exists()


def test_wrong_signatures_on_one_precision_fail_the_whole_conversion(toolchain, tmp_path):
    answer = exported()

    def one_wrong(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if out is not None:
            out["files"]["int8"]["signatures"] = {"serving_default": {}}
        return out

    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = one_wrong
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "lit")
    )
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_litert.SIGNATURE_CHECK.format(precision="int8")]
    assert not any((tmp_path / "lit" / p).exists() for p in stt_litert.PRECISIONS)


def int4_info(method: str = "qat", **kw: Any) -> dict[str, Any]:
    """What the script records for a whisper-tiny int4 file that is right."""
    info: dict[str, Any] = {
        "method": method,
        "clips": 4,
        "match": {"pairs": 64, "unmatched": [], "absent": [], "head": HEAD_SAME}
        if method == "qat"
        else {},
        "fc_expected": 64,
        "fc_int4_found": 64,
        "head_expected": 1,
        "head_int8_found": 1,
        "not_int4_block32": [],
        "convs": 2,
        "conv_other": [],
        "quantized_other": [],
        "tables": [SHARED_TABLE],
    }
    if method == "qat":
        info["qat"] = TRAINED
        info["tuning"] = TUNED
    info.update(kw)
    return info


@pytest.mark.parametrize("key", ["unmatched", "absent"])
def test_each_int4_mismatch_fails(key):
    match = {"pairs": 64, "head": HEAD_SAME, key: ["decoder.layers.0.fc1"]}
    check = stt_litert._int4_check(int4_info(match=match))
    assert check.outcome is Outcome.FAILED and key in check.detail


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
def test_an_int4_file_with_a_fully_connected_weight_held_otherwise_fails(method):
    other = [{"tensor": "decoder.fc1", "type": 9}]
    check = stt_litert._int4_check(int4_info(method, not_int4_block32=other))
    assert check.outcome is Outcome.FAILED
    assert "neither int4 block-32 nor the int8 output projection" in check.detail
    assert "decoder.fc1" in check.detail


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
@pytest.mark.parametrize("found", [41, 63, 65, None])
def test_an_int4_file_with_a_fully_connected_weight_not_int4_fails(method, found):
    info = int4_info(method, fc_int4_found=found)
    if found is None:
        del info["fc_int4_found"]
    check = stt_litert._int4_check(info)
    assert check.outcome is Outcome.FAILED
    assert f"{found} int4 block-32 fully connected weights in the file where the model has 64" in (
        check.detail
    )


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
@pytest.mark.parametrize(
    ("change", "said"),
    [
        (
            {"head_int8_found": 0},
            "0 int8 per-row output projections in the file where the model has 1",
        ),
        (
            {"head_int8_found": 2},
            "2 int8 per-row output projections in the file where the model has 1",
        ),
        ({"head_expected": None}, "where the model has None"),
    ],
)
def test_an_int4_file_without_one_int8_output_projection_fails(method, change, said):
    check = stt_litert._int4_check(int4_info(method, **change))
    assert check.outcome is Outcome.FAILED
    assert said in check.detail


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"conv_other": [{"tensor": "conv1", "type": 17}]}, "convolutions not float32"),
        ({"quantized_other": [{"tensor": "positions", "type": 9}]}, "other constants not float32"),
    ],
)
def test_an_int4_file_with_a_convolution_or_other_constant_not_float_fails(method, change, said):
    check = stt_litert._int4_check(int4_info(method, **change))
    assert check.outcome is Outcome.FAILED
    assert said in check.detail
    assert str(next(iter(change.values()))[0]["tensor"]) in check.detail


@pytest.mark.parametrize(
    ("head", "said"),
    [
        ({"head": False, "table": True}, "int8 output projection is not the one the script wrote"),
        ({"head": None, "table": True}, "int8 output projection is not the one the script wrote"),
        ({"head": True, "table": False}, "int8 embedding table is not the one the script wrote"),
        ({"head": True, "table": None}, "int8 embedding table is not the one the script wrote"),
        (None, "int8 output projection is not the one the script wrote"),
    ],
)
def test_a_trained_int4_file_whose_int8_projection_is_not_the_scripts_fails(head, said):
    match = {"pairs": 64, "unmatched": [], "absent": []}
    if head is not None:
        match["head"] = head
    check = stt_litert._int4_check(int4_info(match=match))
    assert check.outcome is Outcome.FAILED and said in check.detail


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
def test_an_int4_file_with_int8_projection_in_the_tables_buffer_passes(method):
    check = stt_litert._int4_check(int4_info(method))
    assert check.outcome is Outcome.PASSED, check.detail
    if method == "qat":
        assert "the 64 int4 fully connected weights and the int8 output projection" in check.detail
        assert "the embedding table is the output projection's int8 tensor" in check.detail
    else:
        assert "the output projection int8 per row in the embedding table's buffer" in check.detail
    assert "the convolutions and every other constant" in check.detail


@pytest.mark.parametrize("method", ["qat", "round_to_nearest"])
@pytest.mark.parametrize(
    "tables",
    [
        None,
        [],
        [SHARED_TABLE, SHARED_TABLE],
        [{**SHARED_TABLE, "int8_per_row": False}],
        [{**SHARED_TABLE, "shared": False}],
    ],
)
def test_an_int4_file_whose_table_is_not_the_projections_int8_tensor_fails(method, tables):
    info = int4_info(method, tables=tables)
    if tables is None:
        del info["tables"]
    check = stt_litert._int4_check(info)
    assert check.outcome is Outcome.FAILED
    assert "embedding table" in check.detail


def test_a_tuned_int4_file_passes_without_a_caveat_and_names_the_kl():
    check = stt_litert._int4_check(int4_info())
    assert check.outcome is Outcome.PASSED and check.caveat is None
    assert "0.02 -> 0.015" in check.detail


@pytest.mark.parametrize(
    "tuning",
    [
        {"tuned": False, "reason": "the held-back KL came 1.9% nearer, under the 10% it takes"},
        None,
    ],
)
def test_an_int4_file_the_tuning_did_not_change_passes_with_the_reason(tuning):
    info = int4_info(tuning=tuning)
    if tuning is None:
        del info["tuning"]
    check = stt_litert._int4_check(info)
    assert check.outcome is Outcome.PASSED
    assert check.caveat is not None and check.caveat.startswith("int4 not tuned: ")
    assert (tuning or {}).get("reason", "the tuning did not run") in check.caveat


def test_a_trained_int4_file_names_qats_clips_and_kl():
    check = stt_litert._int4_check(int4_info())
    assert "QAT trained on 4 clips (held-back KL 0.05 -> 0.0125)" in check.detail
    assert "the tuning moved (held-back KL 0.02 -> 0.015)" in check.detail
    assert "earlier convert" not in check.detail


def test_an_int4_file_trained_by_an_earlier_convert_says_so():
    read = stt_litert._int4_check({**int4_info(), "cache": {"read": "/c/k"}})
    assert read.detail.endswith(
        "; trained by an earlier convert of this checkpoint and read back here"
    )
    assert "QAT trained on 4 clips" in read.detail


@pytest.mark.parametrize(
    "qat",
    [
        {
            "trained": False,
            "reason": "no check brought the held-back KL below the untrained grid's",
        },
        None,
    ],
)
def test_an_int4_file_qat_did_not_change_passes_with_the_reason(qat):
    info = int4_info(qat=qat, tuning={"tuned": False, "reason": "under the 10% it takes"})
    if qat is None:
        del info["qat"]
    check = stt_litert._int4_check(info)
    assert check.outcome is Outcome.PASSED
    assert "the float weights rounded to the grid gave" in check.detail
    assert check.caveat == (
        "int4 not trained by QAT: "
        + (qat or {}).get("reason", "QAT did not run")
        + "; int4 not tuned: under the 10% it takes"
    )


@pytest.mark.parametrize("tuned", [True, False])
def test_int4_rules_put_the_linears_at_int4_and_the_table_and_projection_at_int8(tuned):
    rules = stt_litert.precision_rules("int4", tuned=tuned)
    ops = [(r["operation"], r["regex"]) for r in rules]
    assert ops == [
        ("FULLY_CONNECTED", ".*"),
        ("EMBEDDING_LOOKUP", ".*"),
        ("FULLY_CONNECTED", stt_litert.HEAD_SCOPE),
    ]
    fc = rules[0]["op_config"]["weight_tensor_config"]
    assert (fc["num_bits"], fc["granularity"], fc["symmetric"]) == (4, "BLOCKWISE_32", True)
    assert rules[0]["algorithm_key"] == (
        "dequantized_weight_recovery" if tuned else "min_max_uniform_quantize"
    )
    # The table and the projection: one rule's config, so the quantizer gives both one int8
    # tensor; the projection's rule last, which the quantizer takes over the first one.
    assert rules[1]["op_config"] == rules[2]["op_config"]
    assert rules[1]["algorithm_key"] == rules[2]["algorithm_key"] == "min_max_uniform_quantize"
    table = rules[1]["op_config"]["weight_tensor_config"]
    assert (table["num_bits"], table["granularity"], table["symmetric"]) == (8, "CHANNELWISE", True)
    assert not any(r["operation"] in ("CONV_2D", "*") for r in rules)
    # The projection's config is its own copy: a change to it leaves the table's alone.
    rules[2]["op_config"]["weight_tensor_config"]["num_bits"] = 4
    assert rules[1]["op_config"]["weight_tensor_config"]["num_bits"] == 8


def test_the_scripts_are_handed_the_revision_and_the_language(toolchain, tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    spec = next(s for n, s in reversed(toolchain.specs) if n == stt_tune.SCRIPT_NAME)
    assert spec["revision"] == stt_dataset.MODELS["openai/whisper-tiny"]
    assert {r["language"] for r in spec["train"]} == {"sw"}
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(tmp_path / "tune"), output_dir=tmp_path / "lit", recipes=("int8",)
        )
    )
    assert toolchain.specs[-1][1]["language"] == "sw"
    toolchain.answer = built()
    stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model=str(tmp_path / "tune"), output_dir=tmp_path / "onx")
    )
    assert toolchain.specs[-1][1]["language"] == "sw"
    stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-base", output_dir=tmp_path / "onx2")
    )
    assert toolchain.specs[-1][1]["revision"] == stt_dataset.MODELS["openai/whisper-base"]


def test_tuning_gain_is_the_tuned_wer_minus_the_bases(toolchain, tmp_path):
    folder = _gated_folder(tmp_path, toolchain)
    answer = decoded(lambda i: [7], lambda ids: "habari")

    def worse_base(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if script == "reference.py" and out is not None and "base" in out["sides"]:
            for row in out["sides"]["base"].values():
                row["text"] = "maneno mengine kabisa"
        return out

    toolchain.answer = worse_base
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"), with_base=True)
    )
    gain = run.manifest["tuning_gain"]
    assert gain["base_wer"] > gain["tuned_wer"] and gain["difference"] < 0


def _scope(source: str) -> dict[str, Any]:
    scope: dict[str, Any] = {}
    exec(source.split("\nmain()\n")[0], scope)  # noqa: S102
    return scope


def test_the_decode_loop_drops_the_end_token_and_says_when_it_hit_the_cap():
    np = pytest.importorskip("numpy")
    loop = _scope(stt_verify.REFERENCE_SCRIPT)["decode_loop"]
    ids = {"prompt": [1, 2], "end": 5, "space": 3}

    def ends_after(n):
        def logits(toks):
            v = np.zeros(8, np.float32)
            v[5 if len(toks) >= 2 + n else 4] = 1.0
            return v

        return logits

    assert loop(np, ends_after(3), ids) == ([4, 4, 4], False)
    tokens, capped = loop(np, ends_after(10_000), ids)
    assert capped and len(tokens) == stt_dataset.MAX_TOKENS - 2 and 5 not in tokens


def test_convert_onnxs_probe_decodes_by_verifys_step():
    np = pytest.importorskip("numpy")
    policy = _scope(stt_onnx._ONNX_SCRIPT)["policy_step"]
    step = _scope(stt_verify.REFERENCE_SCRIPT)["step"]
    ids = {"prompt": [1, 2], "end": 5, "space": 3}
    rng = np.random.default_rng(0)
    for _ in range(200):
        logits = rng.normal(size=8).astype(np.float32)
        for first in (True, False):
            assert policy(np, logits, first, 5, 3) == step(np, logits, first, ids)


def test_the_training_labels_are_the_next_tokens_of_the_transcript():
    scope = _scope(stt_tune._TRAIN_SCRIPT)
    prompt, y = [1, 2, 3, 4], [1, 2, 3, 4, 10, 11, 12, 99]
    fed = y[:-1]
    labels: list[int | None] = [None] * len(fed)
    labels[scope["label_slice"](len(prompt), len(y))] = y[len(prompt) :]
    # Position i holds token fed[i] and is scored on the token that follows it.
    assert labels == [None, None, None, 10, 11, 12, 99]
    assert all(lab == y[i + 1] for i, lab in enumerate(labels) if lab is not None)


def test_with_base_and_no_recorded_base_is_noted(toolchain, tmp_path):
    folder = _gated_folder(tmp_path, toolchain)
    path = tmp_path / "tune" / stt_dataset.RECORD_NAME
    record = json.loads(path.read_text())
    del record["base_model"]
    path.write_text(json.dumps(record))
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    run = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"), with_base=True)
    )
    assert any(
        n.startswith("--with-base: the reference records no base")
        for n in run.manifest["limitations"]
    )
    assert "tuning_gain" not in run.manifest


@pytest.mark.parametrize(
    ("provider", "env"),
    [
        (None, envs.ONNX_RUNTIME),
        ("cuda", envs.ONNX_RUNTIME_CUDA),
        ("webgpu", envs.ONNX_RUNTIME_WEBGPU),
    ],
)
def test_an_onnx_candidate_runs_in_its_providers_environment(
    toolchain, tmp_path, monkeypatch, provider, env
):
    seen: list[Any] = []
    real = stt_verify.environment_check

    def spy(e, *args, **kw):
        seen.append(e)
        return real(e, *args, **kw)

    monkeypatch.setattr(stt_verify, "environment_check", spy)
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = tmp_path / "onx" / f"{provider or 'cpu'}-int8"
    folder.mkdir(parents=True)
    options = {"provider_options": [{provider: {}}]} if provider else {}
    (folder / "genai_config.json").write_text(
        json.dumps({"model": {"decoder": {"session_options": options}}})
    )
    (folder / "tokenizer.json").write_text(json.dumps(TOKENIZER))
    (folder.parent / "convert.json").write_text(
        json.dumps(
            {
                "direction": "stt",
                "format": "onnx",
                "outcome": "passed",
                "language": "sw",
                "model": str(tmp_path / "tune"),
                "folders": {folder.name: {}},
            }
        )
    )
    toolchain.answer = decoded(lambda i: [7], lambda ids: "habari")
    stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder, reference=str(tmp_path / "tune"), backend="gpu" if provider else "cpu"
        )
    )
    assert seen[0] is env and seen[1] is envs.TRAIN


def test_cli_convert_onnx_of_a_whisper_builds_its_folders(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = built()
    code = main(
        [
            "convert",
            "onnx",
            "--model",
            str(tmp_path / "tune"),
            "--output-dir",
            str(tmp_path / "o"),
            "--recipe",
            "int8",
        ]
    )
    assert code == 0
    name, spec = toolchain.specs[-1]
    assert name == stt_onnx.SCRIPT_NAME
    assert {v["precision"] for v in spec["variants"]} == {"int8"}


def test_cli_convert_onnx_of_a_whisper_refuses_a_base_model(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    before = len(toolchain.specs)
    code = main(
        [
            "convert",
            "onnx",
            "--model",
            str(tmp_path / "tune"),
            "--output-dir",
            str(tmp_path / "o"),
            "--base-model",
            "openai/whisper-tiny",
        ]
    )
    assert code == EXIT_CODES[Status.ERROR] and len(toolchain.specs) == before


def test_cli_convert_litertlm_of_a_whisper_takes_its_recipes(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = exported()
    main(
        [
            "convert",
            "litertlm",
            "--model",
            str(tmp_path / "tune"),
            "--output-dir",
            str(tmp_path / "l"),
            "--recipe",
            "int8",
        ]
    )
    name, spec = toolchain.specs[-1]
    assert name == stt_litert.SCRIPT_NAME
    assert [e["precision"] for e in spec["precisions"]] == ["int8"]


@pytest.mark.parametrize(("answer", "code"), [(True, 0), (False, None)])
def test_cli_tune_of_a_whisper_takes_its_method_and_exits_by_its_outcome(
    toolchain, tmp_path, answer, code
):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained if answer else (lambda script, spec: None)
    got = main(
        [
            "tune",
            "--model",
            "openai/whisper-tiny",
            "--data",
            str(tmp_path / "prep" / "split.json"),
            "--output-dir",
            str(tmp_path / "t"),
            "--method",
            "full",
        ]
    )
    assert toolchain.specs[-1][1]["method"] == "full"
    assert got == 0 if code == 0 else got != 0


def test_tune_records_its_split_by_an_absolute_path(toolchain, tmp_path, monkeypatch):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    monkeypatch.chdir(tmp_path)
    toolchain.answer = trained
    result = stt_tune.run_stt_tune(
        stt_tune.SttTuneRequest(data=Path("prep") / "split.json", output_dir=tmp_path / "t")
    )
    assert result.outcome is Outcome.PASSED
    record = json.loads((tmp_path / "t" / stt_dataset.RECORD_NAME).read_text())
    assert record["split"]["path"] == str((tmp_path / "prep" / "split.json").resolve())


def test_tune_with_a_device_setting_litetune_does_not_take_trains_nothing(
    toolchain, tmp_path, monkeypatch
):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    monkeypatch.setenv("LITETUNE_DEVICE", "tpu")
    toolchain.answer = trained
    before = len(toolchain.specs)
    result = tune(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_tune.DEVICE_CHECK)
    assert check.outcome is Outcome.UNCHECKED and "LITETUNE_DEVICE='tpu'" in check.detail
    assert len(toolchain.specs) == before


def test_tune_in_an_environment_that_is_not_ready_trains_nothing(toolchain, tmp_path, monkeypatch):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    monkeypatch.setattr(envs.StageEnv, "ready", property(lambda self: False))
    toolchain.answer = trained
    before = len(toolchain.specs)
    result = tune(tmp_path, auto_provision=False)
    check = next(c for c in result.checks.checks if c.name == stt_tune.ENV_CHECK)
    assert check.outcome is Outcome.UNCHECKED
    assert len(toolchain.specs) == before


def test_tune_on_a_speech_split_takes_micro_batch_and_dtype_float32(toolchain, tmp_path):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained
    argv = [
        "tune",
        "--model",
        "openai/whisper-tiny",
        "--data",
        str(tmp_path / "prep" / "split.json"),
    ]
    out = ["--output-dir", str(tmp_path / "t")]
    assert main([*argv, *out, "--micro-batch-size", "4", "--dtype", "float32"]) == 0
    spec = toolchain.specs[-1][1]
    assert (spec["micro_batch_size"], spec["steps"]) == (4, 10)


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (["--max-seq-length", "128"], "the app decodes at most 128 tokens"),
        (["--max-seq-length", "0"], "the app decodes at most 128 tokens"),
        (["--dtype", "bfloat16"], "trains in float32"),
    ],
)
def test_tune_on_a_speech_split_refuses_a_recipe_value_it_does_not_have(
    toolchain, tmp_path, capsys, extra, said
):
    assert prepare(tmp_path).outcome is Outcome.PASSED
    toolchain.answer = trained
    argv = [
        "tune",
        "--model",
        "openai/whisper-tiny",
        "--data",
        str(tmp_path / "prep" / "split.json"),
    ]
    assert main([*argv, "--output-dir", str(tmp_path / "t"), *extra]) != 0
    err = capsys.readouterr().err
    assert extra[0] in err and said in err


def test_a_precision_folders_litertlm_names_the_folder(tmp_path):
    # verify takes every other .litertlm as the file; a Whisper's names its precision folder.
    folder = converted_folder(tmp_path, tmp_path / "tune")
    assert stt_dataset.stt_litert_folder(folder / stt_litert.FILE_NAME) == folder
    assert stt_dataset.stt_litert_folder(folder) == folder
    assert stt_verify.is_stt_run(folder / stt_litert.FILE_NAME, None)
    other = tmp_path / "elsewhere" / stt_litert.FILE_NAME
    other.parent.mkdir()
    other.write_bytes(b"x")
    assert stt_dataset.stt_litert_folder(other) is None


def test_verify_takes_a_precision_folders_litertlm_as_its_folder(toolchain, tmp_path):
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    folder = converted_folder(tmp_path, tmp_path / "tune")
    toolchain.answer = decoded(lambda i: [9], lambda ids: "habari")
    by_folder = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(model=folder, reference=str(tmp_path / "tune"))
    )
    by_file = stt_verify.run_stt_verify(
        stt_verify.SttVerifyRequest(
            model=folder / stt_litert.FILE_NAME, reference=str(tmp_path / "tune")
        )
    )
    assert by_folder.status == "passed", [
        c for c in by_folder.manifest["checks"] if c["outcome"] != "passed"
    ]
    assert by_file.status == by_folder.status
    assert by_file.manifest["reference_twin"] == by_folder.manifest["reference_twin"]


@pytest.mark.parametrize(
    ("qat", "said"),
    [
        ({**TRAINED, "stopped": "max_steps", "max_steps": 700, "steps": 700}, True),
        ({**TRAINED, "stopped": "max_steps", "max_steps": 900, "steps": 900}, False),
        ({**TRAINED, "stopped": "patience", "steps": 700}, False),
    ],
)
def test_an_int4_check_says_when_its_step_cap_stopped_qat_still_improving(qat, said):
    caveat = f"QAT stopped at its {qat['steps']} steps with the held-back KL still falling"
    lit = stt_litert._int4_check({**int4_info(), "qat": qat, "tuning": TUNED})
    graph = {"int4": {"written": [f"w{i}" for i in range(3)], "read_back_max_abs": 0.0}}
    onnx = stt_onnx._int4_check("cpu-int4", graph, {"weights": 3, "qat": qat, "tuning": TUNED})
    for check in (lit, onnx):
        assert check.outcome is Outcome.PASSED, check.detail
        assert (caveat in (check.caveat or "")) is said


def test_the_docs_give_the_qat_step_cap_the_code_has():
    text = (Path(__file__).parents[1] / "docs" / "formats.md").read_text(encoding="utf-8")
    assert (
        f"after {stt_litert.QAT['max_steps']} steps, or after {stt_litert.QAT['epochs']} passes"
        in text
    )


def test_a_whisper_onnx_folder_s_error_is_masked_where_it_is_quoted(toolchain, tmp_path):
    # A folder's rewrite or probe that raised is quoted in its check and in the result: the
    # credential the error carries is masked, as the report's own messages are.
    answer = built()
    said = "OSError: fetch failed: Authorization: Bearer abcdef123456"

    def broken(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        got = answer(script, spec)
        if got is not None:
            got["graphs"]["cpu-int8"] = {"error": said}
            got["probe"]["folders"]["cpu-fp32"] = {"error": said}
        return got

    toolchain.answer = broken
    result = stt_onnx.run_stt_onnx(
        stt_onnx.SttOnnxRequest(model="openai/whisper-tiny", output_dir=tmp_path / "onnx")
    )
    shown = json.dumps(result.as_dict())
    assert "fetch failed" in shown and "abcdef123456" not in shown
    quoted = [c.detail for c in result.checks.checks if "fetch failed" in c.detail]
    assert len(quoted) == 2 and not any("abcdef123456" in d for d in quoted), quoted
