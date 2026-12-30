"""`convert litertlm` for a Whisper: the request's refusals, how each way an export ends is
judged, what `convert.json` and the summary say, and which files land where.

The export script is answered by `test_stt.FakeSttToolchain`; `ScriptRig` below adds what that
fake does not carry: the script's stdout, and a script that runs out of time.
"""

from __future__ import annotations

import dataclasses
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import test_stt
from test_stt import FakeSttToolchain, exported, toolchain, trained, tune, write_wav

from litetune import envs, recipes, stt_dataset, stt_litert
from litetune.checks import Check, CheckSet, Outcome

__all__ = ["toolchain"]  # the fixture, imported so that pytest finds it here

BASE = "openai/whisper-tiny"


@dataclass
class ScriptRig(FakeSttToolchain):
    """`FakeSttToolchain`, with a stdout for the stage script and an optional timeout."""

    stdout: str = ""
    times_out: bool = False

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        probe = len(args) >= 2 and args[1] == "-c"
        if self.times_out and not probe:
            raise subprocess.TimeoutExpired(args, timeout)
        proc = super().__call__(args, timeout=timeout, **kwargs)
        if not probe:
            proc.stdout = self.stdout
        return proc


@pytest.fixture
def rig(toolchain, monkeypatch) -> ScriptRig:
    fake = ScriptRig()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _base_convert(tmp_path: Path, **kw: Any) -> stt_litert.SttConvertResult:
    kw.setdefault("recipes", ("fp32",))
    return stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path / "lit", **kw)
    )


def _ending(
    rig: ScriptRig, tmp_path: Path, returncode: int, script: dict[str, Any], stderr: str = ""
) -> Check:
    """The one check an export that ends this way adds after the environment's."""
    rig.returncode = returncode
    rig.stderr = stderr
    rig.answer = lambda name, spec: script
    result = _base_convert(tmp_path)
    assert result.checks.checks[0].name == stt_litert.ENV_CHECK
    assert len(result.checks.checks) == 2, result.as_dict()
    assert not (tmp_path / "lit" / "fp32").exists()
    return result.checks.checks[1]


def _tuned(tmp_path: Path, toolchain: FakeSttToolchain) -> Path:
    toolchain.answer = trained
    assert tune(tmp_path).outcome is Outcome.PASSED
    return tmp_path / "tune"


# --- the request ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "said"),
    [
        ({"recipes": ("int8", "int8")}, "names a precision twice: int8, int8"),
        ({"timeout_s": 0}, "--timeout-s must be at least 1, got 0"),
        ({"model": "google/gemma-3-270m-it"}, "is not a Whisper checkpoint"),
    ],
)
def test_a_request_litert_cannot_run_is_refused_with_its_reason(tmp_path, kw, said):
    kw.setdefault("model", BASE)
    with pytest.raises(stt_litert.SttConvertError, match=said):
        stt_litert.SttConvertRequest(output_dir=tmp_path / "lit", **kw)


def test_a_one_second_timeout_is_taken(tmp_path):
    request = stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path, timeout_s=1)
    assert request.timeout_s == 1


def test_a_checked_request_cannot_be_changed_afterwards(tmp_path):
    request = stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.timeout_s = 0


# --- what each precision is quantized with ------------------------------------------------------


def test_fp16_is_refused_when_the_recipes_no_longer_hold_its_embedding_rule(monkeypatch):
    real = recipes.definition_of

    def without_embedding(name: str) -> Any:
        rules = real(name)
        if name == stt_litert._EMB8_RECIPE:
            return [r for r in rules if r.get("operation") != "EMBEDDING_LOOKUP"]
        return rules

    monkeypatch.setattr(recipes, "definition_of", without_embedding)
    with pytest.raises(stt_litert.SttConvertError, match="no longer hold the rules"):
        stt_litert.fp16_rules()


def test_int4_without_clips_is_the_int4_recipe_rounded_to_nearest():
    rules = stt_litert.precision_rules("int4", tuned=False)
    assert rules == stt_litert.int4_rules(tuned=False)
    assert not any(r.get("algorithm_key") == "dequantized_weight_recovery" for r in rules)
    assert [r["op_config"]["weight_tensor_config"]["num_bits"] for r in rules] == [4, 4, 4]


def test_int4_is_refused_when_the_recipes_no_longer_hold_the_shared_table_rule(monkeypatch):
    real = recipes.readback_definition

    def without_table(name: str, *, shared_table: bool = False) -> Any:
        rules = real(name, shared_table=shared_table) or []
        return [r for r in rules if r.get("operation") != "EMBEDDING_LOOKUP"]

    monkeypatch.setattr(recipes, "readback_definition", without_table)
    with pytest.raises(stt_litert.SttConvertError, match="no longer hold the rules"):
        stt_litert.int4_rules(tuned=True)


def test_convert_json_names_the_recipe_each_tuned_precision_was_built_with(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(model), output_dir=tmp_path / "lit")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    files = json.loads((tmp_path / "lit" / "convert.json").read_text())["files"]
    assert files["fp32"]["recipe"] is None
    assert files["fp16"]["recipe"] == "weight_only_wf16_emb32_afp32"
    assert files["int4"]["recipe"] == (
        f"readback_{stt_litert.INT4_RECIPE}, embedding table shared with the output projection, "
        "convolutions int4 channelwise (QAT, tuned)"
    )


@pytest.mark.parametrize("table", ["float32", "int8"])
def test_convert_json_names_the_fp16_table_the_script_chose(toolchain, tmp_path, table):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported(fp16_table=table)
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(model), output_dir=tmp_path / "lit")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    fp16 = json.loads((tmp_path / "lit" / "convert.json").read_text())["files"]["fp16"]
    assert fp16["recipe"] == stt_litert.FP16_TABLES[table]["recipe"]
    assert fp16["storage"] == stt_litert.FP16_TABLES[table]["storage"]


def test_convert_json_names_the_plain_int4_recipe_without_clips(toolchain, tmp_path):
    toolchain.answer = exported()
    result = _base_convert(tmp_path, recipes=("int4",))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    files = json.loads((tmp_path / "lit" / "convert.json").read_text())["files"]
    assert files["int4"]["recipe"] == (
        f"{stt_litert.INT4_RECIPE}, embedding table shared with the output projection, "
        "convolutions int4 channelwise"
    )
    int4 = toolchain.specs[-1][1]["precisions"][0]
    assert int4["rules"] == stt_litert.int4_rules(tuned=False)


# --- the script's encode and decode -------------------------------------------------------------


def test_the_export_traces_the_shapes_the_apps_whisper_profile_feeds():
    traced: list[tuple[str, list[Any]]] = []

    class Edge:
        def signature(self, name: str, module: Any, args: tuple[Any, ...]) -> Edge:
            traced.append((name, [a.shape for a in args]))
            return self

        def convert(self) -> Edge:
            return self

        def export(self, path: str) -> None:
            traced.append(("export", [path]))

    def zeros(*shape: int, dtype: Any = None) -> SimpleNamespace:
        return SimpleNamespace(shape=shape)

    scope: dict[str, Any] = {"__file__": "stt_export_script.py"}
    exec(stt_litert._EXPORT_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102
    fake_torch = SimpleNamespace(zeros=zeros, int32="int32")
    scope["export"](Edge(), fake_torch, "enc", "dec", 384, "out.tflite")
    assert traced == [
        ("encode", [(1, 80, 3000)]),
        ("decode", [(1, 1500, 384), (1, 128), (1, 1, 128, 128)]),
        ("export", ["out.tflite"]),
    ]


# --- the record and the summary ------------------------------------------------------------------


def _result(tmp_path: Path, **kw: Any) -> stt_litert.SttConvertResult:
    request = stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path)
    return stt_litert.SttConvertResult(request=request, checks=CheckSet(name="c"), **kw)


def test_the_record_gives_the_run_time_to_a_tenth_of_a_second(tmp_path):
    assert _result(tmp_path, seconds=12.345).as_dict()["seconds"] == 12.3
    assert _result(tmp_path).as_dict()["seconds"] is None


def test_the_summary_gives_each_file_in_mb_and_every_check_that_did_not_pass(tmp_path):
    result = _result(tmp_path, limitations=["a note"])
    result.files["int8"] = {"path": "lit/int8/model.litertlm", "bytes": 150_050_100}
    result.checks.add(Check.passed("fine", "all good"))
    result.checks.add(Check.failed("broken", "off by 0.5"))
    lines = stt_litert.summarise(result)
    assert lines[0] == "outcome: failed"
    assert lines[1] == (f"  int8: lit/int8/model.litertlm (150.1 MB; {stt_litert.STORAGE['int8']})")
    assert "  failed: broken: off by 0.5" in lines
    assert not any("fine" in line for line in lines)
    assert lines[-1] == "  note: a note"


def test_a_library_run_prints_no_events(toolchain, tmp_path, capsys):
    toolchain.answer = exported()
    assert _base_convert(tmp_path).outcome is Outcome.PASSED
    captured = capsys.readouterr()
    assert captured.out == "" and "stage_started" not in captured.err


# --- what the checkpoint is ---------------------------------------------------------------------


def _record_folder(tmp_path: Path, record: Any, name: str = "t") -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / stt_dataset.RECORD_NAME).write_text(json.dumps(record))
    return folder


def test_a_tune_record_is_found_beside_the_checkpoint_folder(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    from_inner = stt_litert.tune_record(str(model / "model"))
    assert from_inner is not None and from_inner["language"] == "sw"
    assert from_inner == stt_litert.tune_record(str(model))


def test_a_record_that_is_not_tunes_is_not_a_tune_record(tmp_path):
    good = {"direction": stt_dataset.DIRECTION, "schema": stt_dataset.RECORD_SCHEMA}
    assert stt_litert.tune_record(str(_record_folder(tmp_path, good, "ok"))) == good
    listed = _record_folder(tmp_path, [good], "list")
    other = _record_folder(tmp_path, {**good, "direction": "vla"}, "vla")
    schema = _record_folder(tmp_path, {**good, "schema": "other/1"}, "schema")
    for folder in (listed, other, schema):
        assert stt_litert.tune_record(str(folder)) is None


def _split(tmp_path: Path, count: int, groups: dict[int, str] | None = None) -> Path:
    rows = [
        {
            "id": f"r{i}",
            "audio": f"audio/{i}.wav",
            "sha256": f"{i:064x}",
            "samples": 1,
            "completion": "x",
            "group": (groups or {}).get(i),
        }
        for i in range(count)
    ]
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, "train": rows, "heldout": []}))
    return path


def test_qat_trains_on_every_training_clip_but_the_ones_it_chooses_its_step_by(tmp_path):
    count = stt_litert.TUNING["fit_rows"] + stt_litert.TUNING["choose_rows"] + 40
    path = _split(tmp_path, count)
    train, fit, choose = stt_litert.tuning_clips(path)
    order = list(range(count))  # every clip its own group
    random.Random(stt_litert.TUNING["seed"]).shuffle(order)
    held = order[-stt_litert.TUNING["choose_rows"] :]
    # The clips to choose by: the shuffle's last ones, in the split's order.
    assert [c.id for c in choose] == [f"r{i}" for i in sorted(held)]
    # The clips to train on: all the others, in the split's order.
    assert [c.id for c in train] == [f"r{i}" for i in range(count) if i not in held]
    # The tuning fits on the shuffle's first ones, in the shuffle's order.
    assert [c.id for c in fit] == [f"r{i}" for i in order[: stt_litert.TUNING["fit_rows"]]]
    assert stt_litert.tuning_clips(path) == (train, fit, choose)


@pytest.mark.parametrize(("count", "held"), [(10, 2), (4, 2), (3, 1), (1, 0)])
def test_the_clips_to_choose_by_are_at_most_half_the_split(tmp_path, monkeypatch, count, held):
    monkeypatch.setattr(
        stt_litert, "TUNING", {**stt_litert.TUNING, "fit_rows": 3, "choose_rows": 2}
    )
    train, fit, choose = stt_litert.tuning_clips(_split(tmp_path, count))
    assert len(choose) == held and len(train) == count - held
    assert len(fit) == min(3, count - held)
    assert not {c.id for c in choose} & ({c.id for c in train} | {c.id for c in fit})


def test_a_group_is_chosen_by_or_trained_on_never_both(tmp_path, monkeypatch):
    monkeypatch.setattr(
        stt_litert, "TUNING", {**stt_litert.TUNING, "fit_rows": 100, "choose_rows": 6}
    )
    # Twenty clips in groups of four, the same sentence read by four speakers.
    groups = {i: f"s{i // 4}" for i in range(20)}
    train, fit, choose = stt_litert.tuning_clips(_split(tmp_path, 20, groups))
    chosen = {groups[int(c.id[1:])] for c in choose}
    # Whole groups only: one of four, a second would pass the six asked for.
    assert len(choose) == 4 and len(chosen) == 1
    assert not chosen & {groups[int(c.id[1:])] for c in train + fit}
    assert len(train) == len(fit) == 16


def test_clips_of_the_same_bytes_are_one_group(tmp_path, monkeypatch):
    monkeypatch.setattr(
        stt_litert, "TUNING", {**stt_litert.TUNING, "fit_rows": 100, "choose_rows": 3}
    )
    path = _split(tmp_path, 12)
    split = json.loads(path.read_text())
    for row in split["train"]:  # six recordings, each in the split twice
        row["sha256"] = f"{int(row['id'][1:]) // 2:064x}"
    path.write_text(json.dumps(split))
    train, fit, choose = stt_litert.tuning_clips(path)
    pairs = lambda cs: {int(c.id[1:]) // 2 for c in cs}  # noqa: E731
    assert len(choose) == 2 and len(pairs(choose)) == 1
    assert not pairs(choose) & pairs(train + fit)


def test_qat_trains_on_at_most_its_count_of_clips_drawn_by_its_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(stt_litert, "QAT", {**stt_litert.QAT, "max_train_rows": 5})
    monkeypatch.setattr(
        stt_litert, "TUNING", {**stt_litert.TUNING, "fit_rows": 3, "choose_rows": 2}
    )
    train, fit, choose = stt_litert.tuning_clips(_split(tmp_path, 12))
    held = {c.id for c in choose}
    rest = sorted(i for i in range(12) if f"r{i}" not in held)
    drawn = random.Random(stt_litert.QAT["seed"]).sample(rest, 5)
    assert [c.id for c in train] == [f"r{i}" for i in sorted(drawn)]


def test_a_hub_checkpoint_is_noted_as_decoding_in_the_default_language(toolchain, tmp_path):
    toolchain.answer = exported()
    result = _base_convert(tmp_path)
    assert result.language == stt_dataset.DEFAULT_LANGUAGE
    assert any("has no litetune.json from tune" in t for t in result.limitations)


def test_a_tuned_checkpoint_carries_no_note_about_its_language(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("fp32",)
        )
    )
    assert result.language == "sw"
    assert not any("litetune.json" in t for t in result.limitations)


def test_calibration_data_that_is_not_a_split_is_refused(toolchain, tmp_path):
    broken = tmp_path / "rows.json"
    broken.write_text("{}")
    with pytest.raises(stt_litert.SttConvertError, match="calibration clips from"):
        _base_convert(tmp_path, recipes=("int4",), calibration_data=broken)


def test_calibration_data_given_is_what_qat_reads(toolchain, tmp_path):
    clip = write_wav(tmp_path / "audio" / "a.wav", 2000)
    row = {
        "id": "a",
        "audio": "audio/a.wav",
        "sha256": stt_dataset.sha256_file(clip),
        "samples": 2000,
        "completion": "habari",
        "language": "sw",
    }
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"kind": stt_dataset.SPLIT_KIND, "train": [row], "heldout": []}))
    toolchain.answer = exported()
    result = _base_convert(tmp_path, recipes=("int4",), calibration_data=split)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.calibration == {
        "split": str(split),
        "clips": 1,
        "tuning_clips": {"fit": 1, "choose": 0},
    }
    spec = toolchain.specs[-1][1]
    assert [c["completion"] for c in spec["calibration"]] == ["habari"]
    # One clip: QAT trains on it and the tuning fits on it; none is left to choose by.
    assert [c["completion"] for c in spec["tuning"]["fit"]] == ["habari"]
    assert spec["tuning"]["choose"] == []
    # A Hub id has no local weights to key a shared training by: this convert trains its own.
    assert result.checkpoint_sha256 is None and spec["int4_cache"] is None


def _key_parts(tmp_path: Path) -> tuple[dict[str, str], list[Any], dict[str, Any]]:
    train, fit, choose = stt_litert.tuning_clips(_split(tmp_path, 12))
    return {"model.safetensors": "a" * 64}, train, stt_litert.tuning_spec(fit, choose)


def test_the_int4_cache_is_keyed_by_checkpoint_clips_settings_and_version(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    digests, train, tuning = _key_parts(tmp_path)
    key = stt_litert.int4_cache(digests, train, tuning, "sw")
    assert key is not None and key.parent == stt_litert.envs.litetune_cache_root() / "stt-int4"
    # The same inputs, the same folder: the clips' paths are not part of it.
    moved = [dataclasses.replace(c, audio=Path("elsewhere") / c.audio.name) for c in train]
    assert stt_litert.int4_cache(digests, moved, tuning, "sw") == key
    others = [
        stt_litert.int4_cache({"model.safetensors": "b" * 64}, train, tuning, "sw"),
        stt_litert.int4_cache(digests, train[1:], tuning, "sw"),
        stt_litert.int4_cache(digests, train, {**tuning, "qat": {**tuning["qat"], "lr": 1}}, "sw"),
        stt_litert.int4_cache(digests, train, {**tuning, "choose": tuning["choose"][1:]}, "sw"),
        stt_litert.int4_cache(digests, train, tuning, "en"),
    ]
    monkeypatch.setattr(stt_litert, "__version__", "0.0.0")
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw"))
    monkeypatch.setattr(stt_litert, "__version__", stt_litert.__version__)
    monkeypatch.setattr(stt_litert, "TUNE_SOURCE", stt_litert.TUNE_SOURCE + "\n")
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw"))
    assert key not in others and len(set(others)) == len(others)


def test_a_checkpoint_with_no_local_weights_has_no_int4_cache(tmp_path):
    _, train, tuning = _key_parts(tmp_path)
    assert stt_litert.int4_cache(None, train, tuning, "sw") is None


# --- the environment ----------------------------------------------------------------------------


def test_an_environment_that_cannot_be_built_is_could_not_check(toolchain, tmp_path, monkeypatch):
    def broken(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("pip said no")

    monkeypatch.setattr(envs.StageEnv, "provision", broken)
    result = _base_convert(tmp_path)
    [check] = result.checks.checks
    assert check.name == stt_litert.ENV_CHECK and check.outcome is Outcome.UNCHECKED
    assert "could not be built: pip said no" in check.detail
    assert toolchain.specs == []


def test_an_environment_not_provisioned_is_could_not_check(toolchain, tmp_path):
    result = _base_convert(tmp_path, auto_provision=False)
    [check] = result.checks.checks
    assert check.name == stt_litert.ENV_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail.startswith(f"environment {envs.EXPORT.name!r} ")
    assert toolchain.specs == []


# --- the output folder --------------------------------------------------------------------------


def test_an_output_folder_litetune_did_not_write_is_refused(toolchain, tmp_path):
    (tmp_path / "lit").mkdir()
    (tmp_path / "lit" / "notes.txt").write_text("mine")
    with pytest.raises(stt_litert.SttConvertError, match="--output-dir"):
        _base_convert(tmp_path)
    assert (tmp_path / "lit" / "notes.txt").read_text() == "mine"


def test_a_converted_hub_checkpoint_carries_the_tokenizer_the_script_saved(toolchain, tmp_path):
    files = exported()

    def answer(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        saved = Path(spec["save_checkpoint"])
        saved.mkdir(parents=True)
        (saved / "tokenizer.json").write_text('{"saved": true}')
        return files(script, spec)

    toolchain.answer = answer
    result = _base_convert(tmp_path)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert (tmp_path / "lit" / "fp32" / "tokenizer.json").read_text() == '{"saved": true}'


def test_a_local_checkpoint_is_not_saved_again(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("fp32",)
        )
    )
    assert toolchain.specs[-1][1]["save_checkpoint"] is None


def test_converting_again_at_fewer_precisions_removes_the_others(toolchain, tmp_path):
    toolchain.answer = exported()
    assert _base_convert(tmp_path, recipes=("fp32", "int8")).outcome is Outcome.PASSED
    assert (tmp_path / "lit" / "fp32" / stt_litert.FILE_NAME).is_file()
    result = _base_convert(tmp_path, recipes=("int8",))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert not (tmp_path / "lit" / "fp32" / stt_litert.FILE_NAME).exists()
    assert (tmp_path / "lit" / "int8" / stt_litert.FILE_NAME).read_bytes() == b"litertlm int8"
    record = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert list(record["files"]) == ["int8"]


# --- how an export ends --------------------------------------------------------------------------


def test_the_export_log_keeps_the_scripts_stdout_and_stderr(rig, tmp_path):
    rig.stdout = "exporting the encoder\n"
    _ending(rig, tmp_path, 1, {"stage": "export"}, stderr="Traceback: boom")
    log = (tmp_path / "lit" / stt_litert.LOG_NAME).read_text()
    assert log == "exporting the encoder\nTraceback: boom"


def test_an_export_that_ran_out_of_time_keeps_nothing(rig, tmp_path):
    rig.times_out = True
    result = _base_convert(tmp_path, timeout_s=7)
    check = result.checks.checks[-1]
    assert check.name == stt_litert.EXPORT_CHECK and check.outcome is Outcome.UNCHECKED
    assert "no result after 7s" in check.detail
    assert not (tmp_path / "lit" / "fp32").exists()


def test_a_killed_export_is_could_not_check_and_names_its_stderr(rig, tmp_path):
    check = _ending(rig, tmp_path, -9, {"stage": "export"}, stderr="Killed")
    assert check.name == stt_litert.EXPORT_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail.endswith("stderr: Killed")


def test_a_killed_export_without_stderr_says_so(rig, tmp_path):
    check = _ending(rig, tmp_path, -9, {"stage": "export"})
    assert check.detail.endswith("stderr: none")


def test_a_checkpoint_the_script_refuses_fails_with_the_scripts_reason(rig, tmp_path):
    script = {"stage": "model", "refused": "x is a 'gemma3' checkpoint with None mel bins"}
    check = _ending(rig, tmp_path, stt_litert.REFUSED_EXIT, script)
    assert check.name == stt_litert.MODEL_CHECK and check.outcome is Outcome.FAILED
    assert check.detail == script["refused"]


def test_a_refusal_exit_without_a_reason_is_could_not_check(rig, tmp_path):
    check = _ending(rig, tmp_path, stt_litert.REFUSED_EXIT, {"stage": "model"}, stderr="gone")
    assert check.name == stt_litert.MODEL_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail == "the checkpoint could not be loaded: gone"


def test_a_checkpoint_that_does_not_load_is_could_not_check(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "model"}, stderr="OSError: no such repo")
    assert check.name == stt_litert.MODEL_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail == "the checkpoint could not be loaded: OSError: no such repo"


def test_a_checkpoint_that_does_not_load_without_stderr_says_so(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "model"})
    assert check.detail == "the checkpoint could not be loaded: no stderr"


def test_a_wrapper_off_transformers_fails_with_the_scripts_measurement(rig, tmp_path):
    wrapper = {"encoder_max_abs": 0.2, "decoder_max_abs": 1e-5}
    script = {"stage": "wrapper", "wrapper": wrapper, "failed": "differs by 0.2 (encoder)"}
    check = _ending(rig, tmp_path, 1, script, stderr="exit 1")
    assert check.name == stt_litert.WRAPPER_CHECK and check.outcome is Outcome.FAILED
    assert check.detail == "differs by 0.2 (encoder)" and check.observed == wrapper


def test_a_wrapper_stage_crash_fails_with_its_stderr(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "wrapper"}, stderr="RuntimeError: shape")
    assert check.name == stt_litert.WRAPPER_CHECK and check.outcome is Outcome.FAILED
    assert check.detail == "RuntimeError: shape"


def test_a_wrapper_stage_crash_without_stderr_says_so(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "wrapper"})
    assert check.detail == "no stderr"


def test_an_export_that_fails_later_names_its_stage_and_stderr(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "convert"}, stderr="ValueError: op")
    assert check.name == stt_litert.EXPORT_CHECK and check.outcome is Outcome.FAILED
    assert check.detail == "the export script exited 1 at its 'convert' stage: ValueError: op"


def test_an_export_that_fails_later_without_stderr_says_so(rig, tmp_path):
    check = _ending(rig, tmp_path, 1, {"stage": "convert"})
    assert check.detail.endswith("at its 'convert' stage: no stderr")


def test_an_export_that_exits_0_before_done_is_could_not_check(rig, tmp_path):
    check = _ending(rig, tmp_path, 0, {"stage": "model"})
    assert check.name == stt_litert.EXPORT_CHECK and check.outcome is Outcome.UNCHECKED
    assert check.detail == "the export script exited 0 at its 'model' stage"


# --- what a finished export is checked for ------------------------------------------------------


def test_the_wrapper_check_states_the_differences_the_script_measured(toolchain, tmp_path):
    toolchain.answer = exported()
    result = _base_convert(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_litert.WRAPPER_CHECK)
    assert check.outcome is Outcome.PASSED
    assert check.detail.startswith("encoder within 5e-05, decoder within 4e-05")
    assert check.observed == {"encoder_max_abs": 5e-5, "decoder_max_abs": 4e-5}


def test_fp32_logits_exactly_at_the_tolerance_pass_parity(toolchain, tmp_path):
    toolchain.answer = exported(fp32_diff=stt_litert.FLOAT_TOLERANCE)
    result = _base_convert(tmp_path)
    check = next(c for c in result.checks.checks if c.name == stt_litert.PARITY_CHECK)
    assert check.outcome is Outcome.PASSED, check.detail


def _script_scope() -> dict[str, Any]:
    scope: dict[str, Any] = {"__file__": "stt_export_script.py"}
    exec(stt_litert._EXPORT_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102
    return scope


def test_a_convolution_goes_on_the_quantizers_channelwise_int4_grid():
    import numpy as np

    rng = np.random.default_rng(0)
    w = rng.standard_normal((6, 4, 3)).astype(np.float32) * 0.05
    w[2] = 0.0
    q, s = _script_scope()["conv_grid"](w)
    assert q.dtype == np.int8 and s.dtype == np.float32 and s.shape == (6,)
    assert q.min() >= -8 and q.max() <= 7
    amax = np.abs(w.reshape(6, -1)).max(axis=1)
    live = [0, 1, 3, 4, 5]
    # One scale per output channel, max |w| / 7 at float32, and the largest code of each 7.
    np.testing.assert_array_equal(s[live], (amax[live] / np.float32(7)).astype(np.float32))
    assert (np.abs(q[live]).reshape(5, -1).max(axis=1) == 7).all()
    assert (q[2] == 0).all() and s[2] == np.float32(np.float32(1e-9) / np.float32(7))
    # litert-quantizer's min-max rounding of the values on the grid finds the same scale and codes.
    values = q.astype(np.float32) * s[:, None, None]
    bound = np.maximum(np.abs(values.reshape(6, -1)).max(axis=1), np.float32(1e-9))
    again = (bound / np.float32(7)).astype(np.float32)
    np.testing.assert_array_equal(again, s)
    np.testing.assert_array_equal(np.clip(np.rint(values / again[:, None, None]), -8, 7), q)


def test_a_convolution_scale_is_moved_to_the_one_the_quantizer_reads_back():
    import numpy as np

    conv_scale = _script_scope()["conv_scale"]
    rng = np.random.default_rng(1)
    for s in (rng.random(4096).astype(np.float32) * 0.1, np.float32([1e-3, 0.0371, 2.5])):
        got = conv_scale(s)
        back = np.maximum(np.float32(7) * got, np.float32(1e-9)) / np.float32(7)
        np.testing.assert_array_equal(back.astype(np.float32), got)
        assert np.abs(got - s).max() <= np.abs(s).max() * 1e-6


def test_a_convolutions_grid_values_are_its_codes_times_its_channels_scale():
    import numpy as np

    scope = _script_scope()
    q = np.arange(-8, 16).reshape(2, 4, 3).clip(-8, 7).astype(np.int8)
    s = np.float32([0.5, 0.25])
    got = scope["grid_values"](None, "encoder.conv2", q, s)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got[0], q[0] * np.float32(0.5))
    np.testing.assert_array_equal(got[1], q[1] * np.float32(0.25))


def test_a_convolution_pairs_only_with_the_file_weight_of_exactly_its_values():
    import numpy as np

    match_convs = _script_scope()["match_convs"]
    v1 = np.ones((2, 1, 3), np.float32)
    v2 = np.full((2, 1, 3), 2.0, np.float32)
    on_grid = {"encoder.conv1": v1, "encoder.conv2": v2, "decoder.fc": v1}
    off = v2.copy()
    off[0, 0, 0] = 2.5
    convs = [
        {"tensor": "a", "values": v1},
        {"tensor": "b", "values": off},
        {"tensor": "c", "values": None},
    ]
    assert match_convs(convs, on_grid) == {
        "paired": ["encoder.conv1"],
        "absent": ["encoder.conv2"],
        "unpaired": ["b", "c"],
    }
    convs[1]["values"] = v2
    assert match_convs(convs, on_grid)["paired"] == ["encoder.conv1", "encoder.conv2"]


def test_every_weight_of_the_int4_file_is_an_int4_module():
    scope = _script_scope()
    enc = SimpleNamespace(e=SimpleNamespace(conv1="c1", conv2="c2"))
    scope["all_linears"] = lambda torch, e, d: {"encoder.layers.0.fc1": "f", "proj_out": "p"}
    modules = scope["int4_modules"](None, enc, None)
    assert modules == {
        "encoder.layers.0.fc1": "f",
        "proj_out": "p",
        "encoder.conv1": "c1",
        "encoder.conv2": "c2",
    }
    assert [n for n in modules if scope["is_conv"](n)] == ["encoder.conv1", "encoder.conv2"]


@pytest.mark.parametrize(("fit", "choose"), [(63, 96), (768, 7), (0, 0)])
def test_the_tuning_declines_too_few_clips_and_keeps_the_grids_given(fit, choose):
    grids = {"decoder.layers.0.fc1": ("q", "s")}
    tuning = {
        **stt_litert.TUNING,
        "fit": [{}] * fit,
        "choose": [{}] * choose,
    }
    torch = SimpleNamespace(nn=SimpleNamespace(functional=None))
    kept, report = _script_scope()["tune_int4"](
        torch, None, None, None, None, None, None, None, {}, grids, tuning, "sw", lambda r: None
    )
    assert kept is grids
    assert report["tuned"] is False
    assert report["reason"] == (
        f"{fit} clips to fit on and {choose} to choose the step by; the tuning takes at least "
        f"{stt_litert.TUNING['min_fit_rows']} and {stt_litert.TUNING['min_choose_rows']}"
    )


def test_a_block32_tensor_is_int4_with_blocks_of_32():
    block32 = _script_scope()["block32"]

    def tensor(type_: int, details: int, size: int) -> SimpleNamespace:
        q = SimpleNamespace(detailsType=details, details=SimpleNamespace(blockSize=size))
        return SimpleNamespace(type=type_, quantization=q)

    assert block32(tensor(17, 2, 32))
    assert not block32(tensor(9, 2, 32))
    assert not block32(tensor(17, 1, 32))
    assert not block32(tensor(17, 2, 64))
    assert not block32(SimpleNamespace(type=17, quantization=None))


def test_the_script_is_handed_the_tunings_settings_and_its_clips(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
        )
    )
    tuning = toolchain.specs[-1][1]["tuning"]
    settings = {k: v for k, v in stt_litert.TUNING.items() if k not in ("fit_rows", "choose_rows")}
    assert {k: tuning[k] for k in settings} == settings
    assert set(tuning) == {*settings, "fit", "choose", "qat"}
    assert tuning["qat"] == stt_litert.QAT


@pytest.mark.parametrize(
    ("cuda", "mps", "device"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"), (False, None, "cpu")],
)
def test_qat_and_the_tuning_run_on_a_gpu_when_there_is_one(cuda, mps, device):
    backends = (
        SimpleNamespace()
        if mps is None
        else SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
    )
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)
    assert _script_scope()["training_device"](torch) == device


def test_the_script_names_its_int4_method_as_the_check_reads_it():
    # The check takes "qat" for weights the script trained and wrote; any other name for the
    # rounding the quantizer does by itself.
    assert (
        'info = {"method": "round_to_nearest" if not spec.get("calibration") else "qat",'
        in stt_litert._EXPORT_SCRIPT
    )
    assert stt_litert._int4_check({"method": "qat", "match": {}}).outcome is Outcome.UNCHECKED


# --- the .litertlm container ---------------------------------------------------------------------


def test_a_container_the_app_reads_passes():
    check = stt_litert._container_check("int8", test_stt.container_report("int8"))
    assert check.outcome is Outcome.PASSED
    assert "stop token 50257" in check.detail


def _with_section(kind: str, **items: Any) -> list[dict[str, Any]]:
    sections = test_stt.container_report("int8")["sections"]
    return [*sections, {"type": kind, "items": items, "bytes": 1}]


def _replaced(kind: str, **change: Any) -> list[dict[str, Any]]:
    return [
        {**x, **change} if x["type"] == kind else x
        for x in test_stt.container_report("int8")["sections"]
    ]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"sections": _with_section("TFLiteWeights")}, "sections litetune does not write"),
        ({"sections": _with_section("TFLiteModel")}, "2 TFLiteModel sections"),
        (
            {
                "sections": [
                    x
                    for x in test_stt.container_report("int8")["sections"]
                    if x["type"] != "HF_Tokenizer_Zlib"
                ]
            },
            "0 HF_Tokenizer_Zlib sections",
        ),
        (
            {"sections": _replaced("TFLiteModel", items={"model_type": "tf_lite_audio_encoder"})},
            "model type is 'tf_lite_audio_encoder'",
        ),
        (
            {
                "sections": _replaced(
                    "TFLiteModel",
                    items={"model_type": "tf_lite_encoder_decoder", "backend_constraint": "npu"},
                )
            },
            "bound to 'npu'",
        ),
        (
            {"sections": _replaced("Speech2TextMetadataProto", bytes=64 * 1024 + 1)},
            "over 65536",
        ),
        ({"magic": "LITERTLX"}, "where the app reads LITERTLM version 1"),
        ({"major_version": 2}, "'LITERTLM' version 2"),
        ({"sections_in_file": False}, "ends past the end of the file"),
        ({"graph_metadata": ["min_runtime_version", "LiteRtStamp"]}, "compiled for an NPU"),
        ({"graph_metadata": None}, "metadata was not read"),
        ({"graph_same": False}, "not the file the export wrote"),
        # Read back without the graph to compare with: not compared is not the same.
        ({"graph_same": None}, "not the file the export wrote"),
        ({"tokenizer_same": False}, "not the folder's tokenizer.json"),
        ({"tokenizer_size_matches": False}, "not the folder's tokenizer.json"),
        (
            {"metadata": {"asr_model_type": "moonshine", "decode_stop_token_id": 50257}},
            "does not name Whisper",
        ),
        (
            {"metadata": {"asr_model_type": "whisper", "decode_stop_token_id": 1}},
            "stops at 1, the tokenizer at 50257",
        ),
        (
            {
                "metadata": {
                    "asr_model_type": "whisper",
                    "decode_stop_token_id": 50257,
                    "decode_start_token_ids": [50258, 50318],
                }
            },
            "the metadata sets decode_start_token_ids",
        ),
        (
            {
                "metadata": {
                    "asr_model_type": "whisper",
                    "decode_stop_token_id": 50257,
                    "decode_statefully_after": 1,
                }
            },
            "the metadata sets decode_statefully_after",
        ),
    ],
)
def test_a_container_the_app_would_refuse_fails(change, said):
    check = stt_litert._container_check("int8", test_stt.container_report("int8", **change))
    assert check.outcome is Outcome.FAILED
    assert said in check.detail


def test_no_container_reported_fails():
    check = stt_litert._container_check("int8", None)
    assert check.outcome is Outcome.FAILED
    assert check.detail == "the script reports no container for this precision"


def test_a_failed_container_fails_the_convert(toolchain, tmp_path):
    toolchain.answer = test_stt.exported(
        containers={"int8": test_stt.container_report("int8", graph_same=False)}
    )
    result = _base_convert(tmp_path, recipes=("int8",))
    assert result.outcome is Outcome.FAILED
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_litert.CONTAINER_CHECK.format(precision="int8")]
    assert not (tmp_path / "lit" / "int8").exists()


def test_convert_json_records_the_graph_digest_verify_holds_each_container_to(toolchain, tmp_path):
    # verify fails the harness unless the container's graph is the one convert.json names.
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(model), output_dir=tmp_path / "lit")
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    files = json.loads((tmp_path / "lit" / "convert.json").read_text())["files"]
    for precision in stt_litert.PRECISIONS:
        assert files[precision]["graph_sha256"] == "graph-" + precision


def test_a_checkpoint_without_a_tokenizer_json_is_refused_before_any_export(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    (stt_dataset.checkpoint_dir(model) / "tokenizer.json").unlink()
    before = len(toolchain.specs)
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(model), output_dir=tmp_path / "lit")
    )
    assert result.outcome is not Outcome.PASSED
    failed = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert [c.name for c in failed] == [stt_litert.MODEL_CHECK]
    assert "no tokenizer.json" in failed[0].detail
    assert len(toolchain.specs) == before  # no script ran
