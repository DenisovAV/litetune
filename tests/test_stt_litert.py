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
from collections.abc import Callable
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
    assert [r["op_config"]["weight_tensor_config"]["num_bits"] for r in rules] == [4, 8, 8]


def test_int4_rules_are_the_int8_table_recipes_readback_rules(monkeypatch):
    asked: list[tuple[str, bool]] = []
    real = recipes.readback_definition

    def spy(name: str, *, shared_table: bool = False) -> Any:
        asked.append((name, shared_table))
        return real(name, shared_table=shared_table)

    monkeypatch.setattr(recipes, "readback_definition", spy)
    rules = stt_litert.int4_rules(tuned=True)
    assert asked == [(stt_litert._EMB8_RECIPE, False)]
    assert rules[:2] == recipes.without_head_rule(real(stt_litert._EMB8_RECIPE))


def test_the_language_models_head_rule_leaves_whispers_int4_rules_as_they_were(monkeypatch):
    # The rules file holds the language model's head rule too; Whisper scopes its own head
    # (`HEAD_SCOPE`), so its rules, and the cache key they enter, are those of the file without it.
    real = recipes.readback_definition
    full = real(stt_litert._EMB8_RECIPE) or []
    assert recipes.HEAD_RULE_REGEX in {r["regex"] for r in full}
    for tuned in (True, False):
        with_head = stt_litert.int4_rules(tuned=tuned)
        monkeypatch.setattr(
            recipes,
            "readback_definition",
            lambda name, *, shared_table=False: recipes.without_head_rule(
                real(name, shared_table=shared_table)
            ),
        )
        assert stt_litert.int4_rules(tuned=tuned) == with_head
        monkeypatch.setattr(recipes, "readback_definition", real)
        assert [r["regex"] for r in with_head] == [".*", ".*", stt_litert.HEAD_SCOPE]


@pytest.mark.parametrize("operation", ["EMBEDDING_LOOKUP", "FULLY_CONNECTED"])
@pytest.mark.parametrize("change", ["drop", "twice"])
def test_int4_is_refused_when_the_recipes_no_longer_hold_one_of_each_rule(
    monkeypatch, operation, change
):
    real = recipes.readback_definition

    def changed(name: str, *, shared_table: bool = False) -> Any:
        rules = real(name, shared_table=shared_table) or []
        if change == "drop":
            return [r for r in rules if r.get("operation") != operation]
        return rules + [r for r in rules if r.get("operation") == operation]

    monkeypatch.setattr(recipes, "readback_definition", changed)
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
        f"readback_{stt_litert._EMB8_RECIPE}, output projection int8 per row in the embedding "
        "table's buffer (QAT, tuned)"
    )
    assert files["int4"]["storage"] == stt_litert.STORAGE["int4"]


@pytest.mark.parametrize(
    ("qat", "tuning", "said"),
    [
        (True, True, "(QAT, tuned)"),
        (True, False, "(QAT)"),
        (False, True, "(tuned)"),
        (False, False, "(rounded to its grid, untrained)"),
    ],
)
def test_the_int4_recipe_names_what_made_its_weights(qat, tuning, said):
    info = {"qat": {"trained": qat}, "tuning": {"tuned": tuning}}
    name = stt_litert.recipe_name("int4", tuned=True, int4=info)
    assert name is not None and name.endswith(said) and name.startswith("readback_")
    assert stt_litert.recipe_name("int4", tuned=False, int4=info) == (
        f"{stt_litert._EMB8_RECIPE}, output projection int8 per row in the embedding table's buffer"
    )


def test_an_untrained_int4_that_started_from_gptq_is_named_so():
    info = {"qat": {"trained": False, "init": {"method": "gptq"}}, "tuning": {"tuned": False}}
    assert stt_litert.recipe_name("int4", tuned=True, int4=info).endswith("(GPTQ start, untrained)")
    check = stt_litert._int4_check(
        {**test_stt.int4_info(), "qat": info["qat"], "tuning": info["tuning"]}
    )
    assert "GPTQ's integers for the encoder" in check.detail


def test_an_int4_whose_tuning_was_not_kept_is_not_named_tuned(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported(tuning={"tuned": False, "reason": "too few clips"})
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
        )
    )
    files = json.loads((tmp_path / "lit" / "convert.json").read_text())["files"]
    assert files["int4"]["recipe"].endswith("(QAT)")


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
        f"{stt_litert._EMB8_RECIPE}, output projection int8 per row in the embedding table's "
        "buffer"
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


def test_a_split_prepared_again_since_tune_is_not_calibrated_on(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    split = Path(json.loads((model / stt_dataset.RECORD_NAME).read_text())["split"]["path"])
    split.write_text(split.read_text() + "\n")
    with pytest.raises(stt_litert.SttConvertError, match="is not the split tune trained on"):
        stt_litert.run_stt_convert(
            stt_litert.SttConvertRequest(
                model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
            )
        )
    # Given as the calibration split, it is calibrated on as it is now.
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("int4",), calibration_data=split
        )
    )
    assert result.calibration is not None
    assert result.calibration["sha256"] == stt_dataset.sha256_file(split)


def _relabelled(model: Path, detected: str | None) -> list[str | None]:
    """The tune's split with every other training row's language taken away, and its record
    naming `detected` as the language tune detected for such rows; the split's sha256 kept
    true. Returns the rows' languages as the split now has them."""
    record_path = model / stt_dataset.RECORD_NAME
    record = json.loads(record_path.read_text())
    split = Path(record["split"]["path"])
    data = json.loads(split.read_text())
    for i, row in enumerate(data["train"]):
        row["language"] = None if i % 2 else "en"
    split.write_text(json.dumps(data))
    record["split"]["sha256"] = stt_dataset.sha256_file(split)
    record["language"] = "en"
    record["detected_language"] = {"language": detected} if detected else None
    record_path.write_text(json.dumps(record))
    return [r["language"] for r in data["train"]]


@pytest.mark.parametrize("detected", ["sw", None])
def test_calibration_clips_with_no_language_take_the_one_tune_detected(
    toolchain, tmp_path, detected
):
    model = _tuned(tmp_path, toolchain)
    _relabelled(model, detected)
    toolchain.answer = exported()
    result = stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
        )
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    spec = toolchain.specs[-1][1]
    clips = spec["calibration"] + spec["tuning"]["fit"] + spec["tuning"]["choose"]
    assert {c["language"] for c in clips} == ({"en", "sw"} if detected else {"en", None})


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
        "sha256": stt_dataset.sha256_file(split),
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


PROC = {"preprocessor_config.json": "c" * 64, "tokenizer.json": "e" * 64}


def _key_parts(tmp_path: Path) -> tuple[dict[str, str], list[Any], dict[str, Any]]:
    train, fit, choose = stt_litert.tuning_clips(_split(tmp_path, 12))
    return {"model.safetensors": "a" * 64}, train, stt_litert.tuning_spec(fit, choose)


def test_the_int4_cache_is_keyed_by_checkpoint_clips_settings_and_version(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    digests, train, tuning = _key_parts(tmp_path)
    key = stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC)
    assert key is not None and key.parent == stt_litert.envs.litetune_cache_root() / "stt-int4"
    # The same inputs, the same folder: the clips' paths are not part of it.
    moved = [dataclasses.replace(c, audio=Path("elsewhere") / c.audio.name) for c in train]
    assert stt_litert.int4_cache(digests, moved, tuning, "sw", processor=PROC) == key
    others = [
        stt_litert.int4_cache({"model.safetensors": "b" * 64}, train, tuning, "sw", processor=PROC),
        stt_litert.int4_cache(digests, train[1:], tuning, "sw", processor=PROC),
        stt_litert.int4_cache(
            digests, train, {**tuning, "qat": {**tuning["qat"], "lr": 1}}, "sw", processor=PROC
        ),
        stt_litert.int4_cache(
            digests, train, {**tuning, "choose": tuning["choose"][1:]}, "sw", processor=PROC
        ),
        stt_litert.int4_cache(digests, train, tuning, "en", processor=PROC),
        # The same audio with another transcript, or another language, is other training.
        stt_litert.int4_cache(
            digests,
            [dataclasses.replace(train[0], text="nyingine"), *train[1:]],
            tuning,
            "sw",
            processor=PROC,
        ),
        stt_litert.int4_cache(
            digests,
            [dataclasses.replace(train[0], language="en"), *train[1:]],
            tuning,
            "sw",
            processor=PROC,
        ),
        stt_litert.int4_cache(
            digests,
            train,
            {**tuning, "fit": [{**tuning["fit"][0], "completion": "nyingine"}, *tuning["fit"][1:]]},
            "sw",
            processor=PROC,
        ),
    ]
    monkeypatch.setattr(stt_litert, "__version__", "0.0.0")
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
    monkeypatch.setattr(stt_litert, "__version__", stt_litert.__version__)
    monkeypatch.setattr(stt_litert, "TUNE_SOURCE", stt_litert.TUNE_SOURCE + "\n")
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
    monkeypatch.setattr(stt_litert, "TUNE_SOURCE", stt_litert.TUNE_SOURCE[:-1])
    # The feature extractor and the tokenizer the training reads beside the weights.
    others.append(
        stt_litert.int4_cache(
            digests, train, tuning, "sw", processor={**PROC, "tokenizer.json": "d" * 64}
        )
    )
    # The clip code and the GPTQ core the training script runs.
    monkeypatch.setattr(
        stt_litert.stt_dataset, "CLIP_SOURCE", stt_litert.stt_dataset.CLIP_SOURCE + "\n"
    )
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
    # The constants filled into the training source: its window, cut, prompt and end.
    for name, value in [
        ("MAX_TOKENS", 64),
        ("PROMPT_TOKENS", ("<|startoftranscript|>",)),
        ("END_TOKEN", "<|end|>"),
        ("WINDOW_SAMPLES", 1),
    ]:
        monkeypatch.setattr(stt_litert.stt_dataset, name, value)
        others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
        monkeypatch.undo()
        monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(stt_litert, "ATTENTION_NEG", -1e4)
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
    monkeypatch.undo()
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    core = tmp_path / "gptq_core.py"
    core.write_bytes(stt_litert.int4_gptq.CORE_FILE.read_bytes() + b"\n")
    monkeypatch.setattr(stt_litert.int4_gptq, "CORE_FILE", core)
    others.append(stt_litert.int4_cache(digests, train, tuning, "sw", processor=PROC))
    assert key not in others and len(set(others)) == len(others)


def test_the_key_names_every_value_filled_into_the_training_source():
    import re

    from litetune import stt_onnx

    assign = re.compile(r"^([A-Z][A-Z_]+) = (.+)$", re.M)
    own = {name for name, _ in assign.findall(stt_litert.TUNE_SOURCE)}
    read = set(re.findall(r"\b[A-Z][A-Z_]+\b", stt_litert.TUNE_SOURCE)) - own
    keyed = stt_litert.tune_constants()
    for script in (stt_litert._EXPORT_SCRIPT, stt_onnx._ONNX_SCRIPT):
        defined = dict(assign.findall(script))
        # Every name the training source reads from the script including it is in the key,
        # with the value that script holds.
        assert {n for n in read if n in defined} == set(keyed)
        for name, value in keyed.items():
            want = tuple(value) if isinstance(value, list) else value
            assert defined[name] == repr(want), name


def test_the_processor_digests_cover_the_files_beside_the_weights(tmp_path):
    for name in ("model.safetensors", "config.json", "tokenizer.json", "preprocessor_config.json"):
        (tmp_path / name).write_text(name)
    assert sorted(stt_dataset.processor_digests(tmp_path)) == [
        "preprocessor_config.json",
        "tokenizer.json",
    ]
    before = stt_dataset.processor_digests(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text("{}")
    assert stt_dataset.processor_digests(tmp_path) != before
    assert stt_dataset.processor_digests(tmp_path / "missing") == {}


def test_a_checkpoint_with_no_local_weights_has_no_int4_cache(tmp_path):
    _, train, tuning = _key_parts(tmp_path)
    assert stt_litert.int4_cache(None, train, tuning, "sw", processor={}) is None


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


def _quantizer_int8_rows(w: Any) -> tuple[Any, Any]:
    """litert-quantizer 0.12.0's channelwise symmetric int8 of `w` (rows, cols), written out:
    the bound max(|min|, |max|) per row at float32, at least 1e-9, over 127
    (`tensor_zp_scale_from_min_max`, uniform_quantize_tensor.py:550, 578-587), the codes
    rounded and clipped to the narrow range -127..127 (`uniform_quantize`, :325-331, 69-75)."""
    import numpy as np

    w = np.asarray(w, np.float32)
    lo = np.min(w, axis=1, keepdims=True)
    hi = np.max(w, axis=1, keepdims=True)
    bound = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), 1e-9)
    scale = bound / 127.0
    codes = np.clip(np.rint(np.divide(w, scale)), -127, 127)
    return codes, scale.reshape(-1)


def _head_weight() -> Any:
    import numpy as np

    rng = np.random.default_rng(0)
    w = rng.standard_normal((9, 64)).astype(np.float32) * 0.05
    w[2] = 0.0  # a row of zeros
    w[4, :3] = [0.7, -0.7, 0.35]  # two codes at the row's bound
    w[5] *= 1e-6
    return w


def test_the_output_projection_goes_on_the_quantizers_int8_per_row_grid():
    import numpy as np

    w = _head_weight()
    q, s = _script_scope()["head_grid"](w)
    assert q.dtype == np.int8 and s.dtype == np.float32 and s.shape == (9,)
    assert q.min() >= -127 and q.max() <= 127
    live = [0, 1, 3, 4, 5, 6, 7, 8]
    # One scale per row, the quantizer's own for the float weights, and each row's largest code
    # 127.
    codes, scale = _quantizer_int8_rows(w)
    np.testing.assert_array_equal(s[live], scale[live].astype(np.float32))
    np.testing.assert_array_equal(q, codes)
    assert (np.abs(q[live]).astype(int).max(axis=1) == 127).all()
    assert (q[2] == 0).all() and s[2] == np.float32(np.float32(1e-9) / np.float32(127))


def test_the_quantizer_reads_the_output_projections_grid_back_exactly():
    import numpy as np

    scope = _script_scope()
    q, s = scope["head_grid"](_head_weight())
    values = scope["grid_values"](None, "proj_out", q, s)
    assert values.dtype == np.float32
    codes, scale = _quantizer_int8_rows(values)
    np.testing.assert_array_equal(scale.astype(np.float32), s)
    np.testing.assert_array_equal(codes, q)
    # The file's values, the codes times the scales it stores, are the values written.
    np.testing.assert_array_equal((codes * scale[:, None]).astype(np.float32), values)


def test_an_output_projection_scale_is_moved_to_the_one_the_quantizer_reads_back():
    import numpy as np

    head_scale = _script_scope()["head_scale"]
    rng = np.random.default_rng(1)
    for s in (rng.random(4096).astype(np.float32) * 0.01, np.float32([1e-3, 0.0371, 2.5])):
        got = head_scale(s)
        assert got.dtype == np.float32
        back = np.maximum(np.float32(127) * got, np.float32(1e-9)) / np.float32(127)
        np.testing.assert_array_equal(back.astype(np.float32), got)
        assert np.abs(got - s).max() <= np.abs(s).max() * 1e-6
    moved = np.float32([0.0371]) * np.float32(1.0000001)
    assert np.array_equal(head_scale(moved), head_scale(head_scale(moved)))


def test_a_scale_that_never_settles_is_refused():
    import numpy as np

    scope = _script_scope()
    # A bound no scale is ever equal to again: the search gives up rather than loop.
    scope["HEAD_MIN_BOUND"] = float("nan")
    with pytest.raises(ValueError, match="does not settle"):
        scope["head_scale"](np.float32([0.5]))


def test_the_output_projections_grid_values_are_its_codes_times_its_rows_scale():
    import numpy as np

    scope = _script_scope()
    q = np.arange(-6, 6).reshape(2, 6).astype(np.int8)
    s = np.float32([0.5, 0.25])
    got = scope["grid_values"](None, "proj_out", q, s)
    assert got.dtype == np.float32 and got.shape == (2, 6)
    np.testing.assert_array_equal(got[0], q[0] * np.float32(0.5))
    np.testing.assert_array_equal(got[1], q[1] * np.float32(0.25))


def test_the_output_projection_is_rounded_on_its_own_grid_and_no_block_is_repaired():
    import numpy as np

    scope = _script_scope()
    w = _head_weight()
    q, s, changed = scope["grid_of"](None, "proj_out", w)
    want_q, want_s = scope["head_grid"](w)
    assert changed == 0
    np.testing.assert_array_equal(q, want_q)
    np.testing.assert_array_equal(s, want_s)


def test_every_weight_of_the_int4_file_is_a_fully_connected_one_and_the_convolutions_none():
    scope = _script_scope()
    enc = SimpleNamespace(e=SimpleNamespace(conv1="c1", conv2="c2"))
    scope["all_linears"] = lambda torch, e, d: {"encoder.layers.0.fc1": "f", "proj_out": "p"}
    modules = scope["int4_modules"](None, enc, None)
    assert modules == {"encoder.layers.0.fc1": "f", "proj_out": "p"}
    assert [n for n in modules if scope["is_head"](n)] == ["proj_out"]
    assert not scope["is_head"]("decoder.layers.0.fc1")


def _tensor(type_: int, shape: tuple[int, ...], scale: Any, dim: int = 0, zero: Any = None) -> Any:
    q = SimpleNamespace(scale=scale, quantizedDimension=dim, zeroPoint=zero)
    return SimpleNamespace(type=type_, shape=shape, quantization=q)


@pytest.mark.parametrize(
    ("tensor", "int8"),
    [
        (_tensor(9, (3, 4), [1.0, 2.0, 3.0]), True),
        (_tensor(9, (3, 4), [1.0, 2.0, 3.0], zero=[0, 0, 0]), True),
        (_tensor(9, (3, 4), [1.0, 2.0, 3.0], zero=[0, 1, 0]), False),
        (_tensor(17, (3, 4), [1.0, 2.0, 3.0]), False),
        (_tensor(9, (3, 4), [1.0]), False),
        (_tensor(9, (3, 4), [1.0, 2.0, 3.0], dim=1), False),
        (_tensor(9, (3, 4, 1), [1.0, 2.0, 3.0]), False),
        (_tensor(9, (3, 4), None), False),
        (SimpleNamespace(type=9, shape=(3, 4), quantization=None), False),
    ],
)
def test_an_int8_per_row_tensor_is_int8_with_a_symmetric_scale_for_each_row(tensor, int8):
    assert _script_scope()["per_row_int8"](tensor) is int8


def test_an_int8_tensors_values_are_its_codes_times_its_rows_scale():
    import numpy as np

    scope = _script_scope()
    codes = np.array([[-127, 0, 5], [1, 2, 127]], np.int8)
    scope["tensor_data"] = lambda model, raw, tensor: np.frombuffer(codes.tobytes(), np.uint8)
    got = scope["int8_values"](None, None, _tensor(9, (2, 3), [0.5, 0.25]))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, codes.astype(np.float32) * np.float32([[0.5], [0.25]]))


def test_the_output_projection_and_the_table_match_only_the_values_written():
    import numpy as np

    match_head = _script_scope()["match_head"]
    v = np.arange(6, dtype=np.float32).reshape(2, 3)
    off = v.copy()
    off[1, 2] = np.nextafter(off[1, 2], np.float32(9))
    on_grid = {"decoder.layers.0.fc1": v + 1, "proj_out": v}

    def found(head: Any, table: Any) -> dict[str, Any]:
        return {"int8": [{"values": head}], "tables": [{"values": table}]}

    assert match_head(found(v, v.copy()), on_grid) == {"head": True, "table": True}
    assert match_head(found(off, v), on_grid) == {"head": False, "table": True}
    assert match_head(found(v, off), on_grid) == {"head": True, "table": False}
    assert match_head(found(v, None), on_grid) == {"head": True, "table": False}
    assert match_head(found(v.reshape(3, 2), v), on_grid)["head"] is False
    assert match_head(found(v, v), {"decoder.layers.0.fc1": v}) == {"head": False, "table": False}
    two = {"int8": [{"values": v}, {"values": v}], "tables": []}
    assert match_head(two, on_grid) == {"head": None, "table": None}


def test_the_layout_records_counts_and_names_and_no_values():
    import numpy as np

    v = np.zeros((2, 2), np.float32)
    found = {
        "int4": [("a", v), ("b", v)],
        "int8": [{"tensor": "head", "buffer": 3, "values": v}],
        "other": [{"tensor": "x", "type": 1}],
        "tables": [{"tensor": "t", "int8_per_row": True, "shared": True, "values": v}],
        "convs": [{"tensor": "c1", "type": 0}, {"tensor": "c2", "type": 9}],
        "quantized_other": [{"tensor": "pos", "type": 1}],
    }
    assert _script_scope()["layout"](found) == {
        "fc_int4_found": 2,
        "head_int8_found": 1,
        "not_int4_block32": [{"tensor": "x", "type": 1}],
        "tables": [{"tensor": "t", "int8_per_row": True, "shared": True}],
        "convs": 2,
        "conv_other": [{"tensor": "c2", "type": 9}],
        "quantized_other": [{"tensor": "pos", "type": 1}],
    }


def _flatbuffer(np: Any) -> tuple[Any, dict[str, Any]]:
    """A model as litert-quantizer's `read_model` gives it, of the kinds of weight the int4 file
    holds, and the values each stands for."""
    rng = np.random.default_rng(5)
    fc = rng.integers(-8, 8, (2, 64)).astype(np.int8)
    fc_scales = np.array([[0.5, 0.25], [1.0, 2.0]], np.float16)
    head = rng.integers(-127, 128, (3, 4)).astype(np.int8)
    head_scales = [0.5, 0.25, 0.125]

    def buffer(data: Any = None) -> Any:
        return SimpleNamespace(data=None if data is None else np.frombuffer(data, np.uint8))

    nibbles = (fc.reshape(-1) & 0x0F).astype(np.uint8)
    packed = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
    buffers = [
        buffer(),  # activations
        buffer(packed.tobytes()),
        buffer(fc_scales.tobytes()),
        buffer(head.tobytes()),
        buffer(np.ones((2, 3, 1, 1), np.float32).tobytes()),  # a convolution
        buffer(np.ones((2, 2), np.float32).tobytes()),  # a fully connected weight at float
        buffer(np.ones((5, 2), np.float32).tobytes()),  # a position table
        buffer(np.ones(4, np.float16).tobytes()),  # a float16 constant
        buffer(np.ones(4, np.int8).tobytes()),  # an int8 constant
        buffer(np.ones((2, 2), np.int8).tobytes()),  # int8 with one scale for the whole weight
    ]

    def tensor(name: str, type_: int, shape: Any, buf: int, q: Any = None) -> Any:
        return SimpleNamespace(
            name=name.encode(), type=type_, shape=shape, buffer=buf, quantization=q
        )

    rows = SimpleNamespace(
        scale=head_scales, zeroPoint=[0, 0, 0], quantizedDimension=0, detailsType=0
    )
    blocks = SimpleNamespace(
        scale=None, detailsType=2, details=SimpleNamespace(blockSize=32, scales=1)
    )
    tensors = [
        tensor("fc", 17, (2, 64), 1, blocks),
        tensor("fc/scales", 1, (2, 2), 2),
        tensor("head", 9, (3, 4), 3, rows),
        tensor("table", 9, (3, 4), 3, rows),
        tensor("conv", 0, (2, 3, 1, 1), 4),
        tensor("fc_float", 0, (2, 2), 5),
        tensor("positions", 0, (5, 2), 6),
        tensor("half", 1, (4,), 7),
        tensor("int8_constant", 9, (4,), 8, SimpleNamespace(scale=[1.0], detailsType=0)),
        tensor("x", 0, (1, 4), 0),
        tensor(
            "fc_int8_tensorwise", 9, (2, 2), 9, SimpleNamespace(**{**vars(rows), "scale": [1.0]})
        ),
    ]
    op = lambda code, weight: SimpleNamespace(opcodeIndex=code, inputs=[9, weight])  # noqa: E731
    operators = [op(0, 0), op(0, 2), op(1, 3), op(2, 4), op(0, 5), op(3, 6), op(0, 0), op(0, 10)]
    model = SimpleNamespace(
        buffers=buffers,
        operatorCodes=[SimpleNamespace(builtinCode=c) for c in range(4)],
        subgraphs=[SimpleNamespace(operators=operators, tensors=tensors)],
    )
    want = {
        "fc": fc.astype(np.float32) * np.repeat(fc_scales.astype(np.float32), 32, axis=1),
        "head": head.astype(np.float32) * np.float32(head_scales)[:, None],
    }
    return model, want


def test_the_files_weights_are_read_as_the_file_holds_them(monkeypatch, tmp_path):
    """`int4_weights` on a model litert-quantizer's reader is faked to give: each kind of weight
    found once, a buffer two ops read counted once."""
    import sys
    import types

    import numpy as np

    from litetune import gptq_core

    model, want = _flatbuffer(np)
    tfl = types.ModuleType("litert_quantizer.utils.tfl_flatbuffer_utils")
    tfl.read_model = lambda path: model
    names = {0: "FULLY_CONNECTED", 1: "EMBEDDING_LOOKUP", 2: "CONV_2D", 3: "ADD"}
    tfl.TFL_OP_CODE_TO_NAME = names
    utils = types.ModuleType("litert_quantizer.utils")
    utils.tfl_flatbuffer_utils = tfl
    package = types.ModuleType("litert_quantizer")
    package.utils = utils
    monkeypatch.setitem(sys.modules, "litert_quantizer", package)
    monkeypatch.setitem(sys.modules, "litert_quantizer.utils", utils)
    monkeypatch.setitem(sys.modules, "litert_quantizer.utils.tfl_flatbuffer_utils", tfl)
    path = tmp_path / "model.tflite"
    path.write_bytes(b"")

    found = _script_scope()["int4_weights"](str(path), gptq_core)
    assert [n for n, _ in found["int4"]] == ["fc"]
    np.testing.assert_array_equal(found["int4"][0][1], want["fc"])
    assert [(h["tensor"], h["buffer"]) for h in found["int8"]] == [("head", 3)]
    np.testing.assert_array_equal(found["int8"][0]["values"], want["head"])
    assert found["other"] == [
        {"tensor": "fc_float", "type": 0},
        {"tensor": "fc_int8_tensorwise", "type": 9},
    ]
    assert [{k: t[k] for k in ("tensor", "int8_per_row", "shared")} for t in found["tables"]] == [
        {"tensor": "table", "int8_per_row": True, "shared": True}
    ]
    np.testing.assert_array_equal(found["tables"][0]["values"], want["head"])
    assert found["convs"] == [{"tensor": "conv", "type": 0}]
    # The float32 position table is not named; the float16 and int8 constants are, and no
    # weight's buffer, block-32 scales or activation is.
    assert found["quantized_other"] == [
        {"tensor": "half", "type": 1},
        {"tensor": "int8_constant", "type": 9},
    ]

    # A table in a buffer of its own is not shared, and one not int8 has no values.
    tensors = model.subgraphs[0].tensors
    tensors[3] = SimpleNamespace(**{**vars(tensors[3]), "buffer": 6})
    tensors[3].quantization = None
    tensors[3].type = 0
    found = _script_scope()["int4_weights"](str(path), gptq_core)
    assert found["tables"] == [
        {"tensor": "table", "int8_per_row": False, "shared": False, "values": None}
    ]
    assert {"tensor": "positions", "type": 0} not in found["quantized_other"]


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
    [(True, True, "cuda"), (False, True, "cpu"), (False, False, "cpu"), (False, None, "cpu")],
)
def test_where_the_convert_could_not_say_the_training_takes_cuda_never_mps(cuda, mps, device):
    # mps only with the memory limits the convert sets for it (`training_placement`).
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


# --- convert tflite: the bare graph --------------------------------------------------------------


def _converted(
    tmp_path: Path, toolchain: FakeSttToolchain, model: Path, fmt: str, out: str = "lit", **kw: Any
) -> stt_litert.SttConvertResult:
    toolchain.answer = kw.pop("answer", None) or exported()
    return stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(model=str(model), output_dir=tmp_path / out, fmt=fmt, **kw)
    )


def test_a_format_litert_does_not_write_is_refused(tmp_path):
    with pytest.raises(stt_litert.SttConvertError, match="litertlm or tflite, not 'onnx'"):
        stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path, fmt="onnx")


def test_a_request_writes_a_litertlm_unless_asked_for_the_bare_file(tmp_path):
    request = stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path)
    assert request.fmt == "litertlm" and request.file_name == "model.litertlm"
    bare = stt_litert.SttConvertRequest(model=BASE, output_dir=tmp_path, fmt="tflite")
    assert bare.file_name == "model.tflite"


def test_convert_tflite_writes_one_bare_tflite_per_precision(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    result = _converted(tmp_path, toolchain, model, "tflite")
    assert result.outcome is Outcome.PASSED, result.as_dict()
    record = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert record["format"] == "tflite"
    for precision in stt_litert.PRECISIONS:
        folder = tmp_path / "lit" / precision
        assert (folder / "model.tflite").read_bytes() == b"tflite " + precision.encode()
        assert not (folder / stt_litert.FILE_NAME).exists()
        assert (folder / "tokenizer.json").is_file()
        assert stt_dataset.is_stt_litert_folder(folder)
        entry = record["files"][precision]
        assert entry["path"] == str(folder / "model.tflite")
        assert entry["sha256"] == stt_dataset.sha256_file(folder / "model.tflite")
        assert entry["graph_sha256"] == "graph-" + precision
    names = [c.name for c in result.checks.checks]
    for precision in stt_litert.PRECISIONS:
        assert stt_litert.GRAPH_CHECK.format(precision=precision) in names
        assert stt_litert.CONTAINER_CHECK.format(precision=precision) not in names
    folders = next(c for c in result.checks.checks if c.name == stt_litert.FOLDER_CHECK)
    assert "each a model.tflite with the checkpoint's tokenizer" in folders.detail


def test_the_script_copies_the_graph_for_tflite_and_packs_it_for_litertlm(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    _converted(tmp_path, toolchain, model, "tflite", recipes=("int8",))
    (bare,) = toolchain.specs[-1][1]["precisions"]
    _converted(tmp_path, toolchain, model, "litertlm", out="lit2", recipes=("int8",))
    (packed,) = toolchain.specs[-1][1]["precisions"]
    assert bare["tflite"].endswith(str(Path("int8") / "model.tflite")) and "container" not in bare
    assert packed["container"].endswith(str(Path("int8") / "model.litertlm"))
    assert "tflite" not in packed
    # The same graph is made either way: the same rules, the same work-folder file.
    assert bare["rules"] == packed["rules"]
    assert Path(bare["path"]).name == Path(packed["path"]).name == stt_litert.GRAPH_NAME
    names = [
        c.name
        for c in _converted(
            tmp_path, toolchain, model, "litertlm", out="lit3", recipes=("int8",)
        ).checks.checks
    ]
    assert stt_litert.CONTAINER_CHECK.format(precision="int8") in names
    assert stt_litert.GRAPH_CHECK.format(precision="int8") not in names


def test_both_formats_read_one_int4_cache(toolchain, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "cache"))
    model = _tuned(tmp_path, toolchain)
    _converted(tmp_path, toolchain, model, "tflite", recipes=("int4",))
    bare = toolchain.specs[-1][1]
    _converted(tmp_path, toolchain, model, "litertlm", out="lit2", recipes=("int4",))
    packed = toolchain.specs[-1][1]
    assert bare["int4_cache"] is not None
    assert bare["int4_cache"] == packed["int4_cache"]
    assert Path(bare["int4_cache"]).parent.name == stt_litert.INT4_CACHE_DIR
    assert bare["calibration"] == packed["calibration"] and bare["tuning"] == packed["tuning"]


def test_a_graph_the_export_wrote_passes():
    check = stt_litert._graph_check("int8", test_stt.graph_report("int8"))
    assert check.outcome is Outcome.PASSED
    assert check.detail == "model.tflite (graph-int8) is the file the export wrote"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"graph_same": False}, "model.tflite is not the file the export wrote"),
        # Read back without the export's file to compare with: not compared is not the same.
        ({"graph_same": None}, "model.tflite is not the file the export wrote"),
        (
            {"graph_metadata": ["min_runtime_version", "LiteRtStamp"]},
            "model.tflite carries a LiteRtStamp: it is compiled for an NPU",
        ),
        ({"graph_metadata": None}, "model.tflite's metadata was not read"),
    ],
)
def test_a_graph_that_is_not_the_exports_fails(change, said):
    check = stt_litert._graph_check("int8", test_stt.graph_report("int8", **change))
    assert check.outcome is Outcome.FAILED
    assert check.name == stt_litert.GRAPH_CHECK.format(precision="int8")
    assert check.detail.startswith("the model.tflite is not the export's graph: ")
    assert said in check.detail


def test_a_graph_check_names_only_what_is_wrong():
    check = stt_litert._graph_check("int8", test_stt.graph_report("int8", graph_same=False))
    assert check.detail == (
        "the model.tflite is not the export's graph: model.tflite is not the file the export wrote"
    )


@pytest.mark.parametrize("found", [None, {}])
def test_no_graph_reported_fails(found):
    check = stt_litert._graph_check("int8", found)
    assert check.outcome is Outcome.FAILED
    assert check.detail == "the script reports no model.tflite for this precision"


@pytest.mark.parametrize(
    "graph", [test_stt.graph_report("int8", graph_same=False), None], ids=["other", "none"]
)
def test_a_bare_file_that_is_not_the_exports_graph_fails_the_convert(toolchain, tmp_path, graph):
    model = _tuned(tmp_path, toolchain)
    result = _converted(
        tmp_path,
        toolchain,
        model,
        "tflite",
        recipes=("int8",),
        answer=exported(graphs={"int8": graph}),
    )
    assert result.outcome is Outcome.FAILED
    failed = [c.name for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert failed == [stt_litert.GRAPH_CHECK.format(precision="int8")]
    assert not (tmp_path / "lit" / "int8").exists()


def test_converting_to_tflite_where_a_litertlm_was_removes_the_container(toolchain, tmp_path):
    model = _tuned(tmp_path, toolchain)
    assert _converted(tmp_path, toolchain, model, "litertlm", recipes=("int8",)).outcome is (
        Outcome.PASSED
    )
    assert (tmp_path / "lit" / "int8" / "model.litertlm").is_file()
    assert _converted(tmp_path, toolchain, model, "tflite", recipes=("int8",)).outcome is (
        Outcome.PASSED
    )
    assert (tmp_path / "lit" / "int8" / "model.tflite").is_file()
    assert not (tmp_path / "lit" / "int8" / "model.litertlm").exists()
    record = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert record["format"] == "tflite"


@pytest.mark.parametrize(
    ("fmt", "said"),
    [
        ("litertlm", "has no tokenizer.json, which each .litertlm carries"),
        ("tflite", "has no tokenizer.json, which each folder carries beside its model.tflite"),
    ],
)
def test_a_checkpoint_without_a_tokenizer_json_is_refused_naming_what_needs_it(
    toolchain, tmp_path, fmt, said
):
    model = _tuned(tmp_path, toolchain)
    (stt_dataset.checkpoint_dir(model) / "tokenizer.json").unlink()
    result = _converted(tmp_path, toolchain, model, fmt)
    (failed,) = [c for c in result.checks.checks if c.outcome is Outcome.FAILED]
    assert said in failed.detail


def test_convert_records_how_verify_decodes_its_rows(toolchain, tmp_path):
    toolchain.answer = exported()
    assert _base_convert(tmp_path).outcome is Outcome.PASSED
    base = json.loads((tmp_path / "lit" / "convert.json").read_text())
    assert base["decode"] == stt_dataset.DECODE_PER_ROW
    model = _tuned(tmp_path, toolchain)
    toolchain.answer = exported()
    stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit2", recipes=("fp32",)
        )
    )
    tuned = json.loads((tmp_path / "lit2" / "convert.json").read_text())
    assert tuned["decode"] == stt_dataset.DECODE_TUNED


def _int4_convert(
    toolchain: Any, tmp_path: Path, before: Callable[[], None] = lambda: None
) -> stt_litert.SttConvertResult:
    model = _tuned(tmp_path, toolchain)
    before()  # after the tune, so the setting reaches the convert only
    toolchain.answer = exported()
    return stt_litert.run_stt_convert(
        stt_litert.SttConvertRequest(
            model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
        )
    )


@pytest.mark.parametrize(("setting", "device"), [(None, "cuda"), ("cpu", "cpu")])
def test_the_int4_training_goes_where_litetune_device_and_the_probe_put_it(
    toolchain, tmp_path, monkeypatch, setting, device
):
    result = _int4_convert(
        toolchain,
        tmp_path,
        lambda: setting is None or monkeypatch.setenv("LITETUNE_DEVICE", setting),
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert toolchain.specs[-1][1]["training_device"] == device
    assert toolchain.run_envs[-1] is None


def test_a_litetune_device_it_does_not_take_is_refused(toolchain, tmp_path, monkeypatch):
    with pytest.raises(stt_litert.SttConvertError, match="LITETUNE_DEVICE"):
        _int4_convert(toolchain, tmp_path, lambda: monkeypatch.setenv("LITETUNE_DEVICE", "tpu"))


def test_int4_training_on_mps_runs_with_the_memory_limits_tune_sets(
    toolchain, tmp_path, monkeypatch
):
    seen: list[Any] = []

    def prepared(probe: Any, environ: Any) -> Any:
        seen.append(probe.device)
        return SimpleNamespace(
            child_env={"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.7"}, limitations=["mps note"]
        )

    def on_mps() -> None:
        toolchain.probe_device = "mps"
        monkeypatch.setattr(stt_litert.devices, "prepare_mps", prepared)

    result = _int4_convert(toolchain, tmp_path, on_mps)
    assert seen == ["mps"]
    assert toolchain.specs[-1][1]["training_device"] == "mps"
    assert toolchain.run_envs[-1] == {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.7"}
    assert "mps note" in result.limitations


def test_a_convert_with_nothing_to_train_asks_no_device(toolchain, tmp_path):
    toolchain.answer = exported()
    assert _base_convert(tmp_path).outcome is Outcome.PASSED
    assert "training_device" not in toolchain.specs[-1][1]


def test_an_fp16_file_holding_its_float32_table_twice_is_not_installed(toolchain, tmp_path):
    answer = exported()

    def unshared(script: str, spec: dict[str, Any]) -> dict[str, Any] | None:
        out = answer(script, spec)
        if out is not None and "fp16_table" in out:
            out["fp16_table"]["shared"] = False
        return out

    toolchain.answer = unshared
    result = _base_convert(tmp_path, recipes=("fp16",))
    check = next(c for c in result.checks.checks if c.name == stt_litert.FP16_CHECK)
    assert check.outcome is Outcome.FAILED and "holds it twice" in check.detail
    assert result.outcome is not Outcome.PASSED
    assert not (tmp_path / "lit" / "fp16" / "model.litertlm").exists()


def test_the_script_reads_whether_the_table_is_the_output_projections_buffer():
    scope: dict[str, Any] = {"__file__": "stt_export_script.py"}
    exec(stt_litert._EXPORT_SCRIPT.split("\nmain()\n")[0], scope)  # noqa: S102

    def model(table: int, head: int) -> tuple[SimpleNamespace, Callable[[str], str | None]]:
        tensors = [SimpleNamespace(buffer=b) for b in (0, table, head)]
        ops = [
            # An op with one input comes first: the reader looks at no operand it does not read.
            SimpleNamespace(opcodeIndex=2, inputs=[0]),
            SimpleNamespace(opcodeIndex=0, inputs=[0, 1]),
            SimpleNamespace(opcodeIndex=1, inputs=[0, 2]),
        ]
        codes = [SimpleNamespace(builtinCode=c) for c in ("lookup", "fc", "tanh")]
        names = {"lookup": "EMBEDDING_LOOKUP", "fc": "FULLY_CONNECTED", "tanh": "TANH"}
        return SimpleNamespace(
            subgraphs=[SimpleNamespace(operators=ops, tensors=tensors)], operatorCodes=codes
        ), names.get

    assert scope["table_shares_head"](*model(5, 5)) is True
    assert scope["table_shares_head"](*model(5, 6)) is False


@pytest.mark.parametrize("cached", [False, True])
def test_int4_training_mps_memory_refused_stops_the_convert_that_must_train(
    toolchain, tmp_path, monkeypatch, cached
):
    def refused(probe: Any, environ: Any) -> Any:
        raise stt_litert.devices.MpsMemoryRefused("no room")

    model = _tuned(tmp_path, toolchain)
    toolchain.probe_device = "mps"
    monkeypatch.setattr(stt_litert.devices, "prepare_mps", refused)
    entry = tmp_path / "cache" / "stt-int4" / "key"
    if cached:
        entry.mkdir(parents=True)
    monkeypatch.setattr(stt_litert, "int4_cache", lambda *a, **k: entry)

    def child(script: str, spec: dict[str, Any]) -> dict[str, Any]:
        # The script finds the entry unreadable and refuses with the reason it was given.
        toolchain.returncode = stt_litert.REFUSED_EXIT
        return {"stage": "tune int4", "training_refused": spec["training_refused"]}

    toolchain.answer = child
    with pytest.raises(stt_litert.SttConvertError, match="not attempted on mps: no room"):
        stt_litert.run_stt_convert(
            stt_litert.SttConvertRequest(
                model=str(model), output_dir=tmp_path / "lit", recipes=("int4",)
            )
        )
    ran = [spec for name, spec in toolchain.specs if name == stt_litert.SCRIPT_NAME]
    if not cached:
        # Nothing cached to spare the training: refused before anything is built.
        assert ran == []
        return
    # An entry there: the script runs, to read it, on no device given and without mps limits.
    assert ran[-1]["training_device"] is None and toolchain.run_envs[-1] is None
    assert ran[-1]["int4_cache"] == str(entry)
