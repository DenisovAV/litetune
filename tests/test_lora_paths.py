# ruff: noqa: F811 -- `split`, imported from test_decision_verify, is a fixture parameter here
"""Session-level LoRA, wired through: the base's slot check, the runtime script, verify, the CLI.

`test_lora.py` covers the slot contract, the adapter writer and its reader; this
file covers what consumes them. Nothing heavy runs: the converter is never
invoked, the runtime is `test_decision_verify`'s pure-Python `litert_lm`
stand-in (extended here with `LoraRankConfig` and `LoraConfig`, and a log of
what every Engine, session and conversation was handed), and the base's
`litetune.lora_base` section is answered by a fake export environment. The
adapter files are real: `lora_adapter.ADAPTER_SCRIPT` run by the host
interpreter, as `test_lora.py` does.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_decision_verify import (  # noqa: F401 - split and _probe_answers_cpu are fixtures
    FAKE_LITERT_LM,
    OPTIONS,
    FakeScoringEnv,
    _probe_answers_cpu,
    _run_engine_script,
    check,
    job_for,
    run,
    split,
)
from test_lora import MHA1, build_adapter, make_base

from litetune import decision_verify as decision_verify_module
from litetune import envs, lora
from litetune.checks import Check, CheckSet
from litetune.cli import main
from litetune.decision_verify import (
    LORA_CHECK,
    TWIN_CHECK,
    DecisionVerify,
    _check_lora,
    _lora_unbound,
)
from litetune.events import EventStream
from litetune.lora import LoraError, slot_shapes
from litetune.lora_export import (
    READ_SECTION_SCRIPT,
    AdapterResult,
    LoraBaseRequest,
    LoraBaseResult,
    check_signatures,
    read_base_section,
)
from litetune.storage import hash_file
from litetune.verify import Status, VerifyRequest, run_verify

# ---------------------------------------------------------------------------
# check_signatures: the slots the export read back, against the contract
# ---------------------------------------------------------------------------

EXPECTED = slot_shapes(MHA1, 4)
TOKENS = {"shape": [1, 128], "dtype": "int32", "quantized": False}


def slot_inputs(
    shapes: dict[str, tuple[int, int]], dtype: str = "float32", quantized: bool = False
) -> dict[str, dict[str, Any]]:
    """A signature's inputs as BASE_SCRIPT's `signatures` reports them, with a non-LoRA input."""
    inputs = {
        name: {"shape": list(shape), "dtype": dtype, "quantized": quantized}
        for name, shape in shapes.items()
    }
    return {"tokens": dict(TOKENS), **inputs}


def slotted() -> dict[str, dict[str, dict[str, Any]]]:
    return {
        "prefill_128": slot_inputs(EXPECTED),
        "decode": slot_inputs(EXPECTED),
        "embed": {"tokens": dict(TOKENS)},
    }


def test_exact_slots_on_prefill_and_decode_pass():
    assert check_signatures(slotted(), EXPECTED) == []


def test_a_base_without_slots_passes_when_none_are_expected():
    plain = {"prefill_128": {"tokens": dict(TOKENS)}, "decode": {"tokens": dict(TOKENS)}}

    assert check_signatures(plain, None) == []


def test_a_missing_slot_is_named_on_its_signature():
    signatures = slotted()
    gone = "lora_atten_v_b_prime_weight_1"
    del signatures["decode"][gone]

    problems = check_signatures(signatures, EXPECTED)

    assert problems == [f"decode: 1 slots missing, e.g. {gone}"]


def test_a_slot_of_the_wrong_shape_is_named():
    signatures = slotted()
    name = "lora_atten_k_b_prime_weight_0"
    signatures["prefill_128"][name]["shape"] = [4, 8]

    problems = check_signatures(signatures, EXPECTED)

    assert problems == [f"prefill_128: {name} is [4, 8], expected [4, 4]"]


def test_a_slot_that_is_not_float32_is_refused():
    signatures = slotted()
    name = "lora_atten_q_a_prime_weight_0"
    signatures["decode"][name]["dtype"] = "float16"

    problems = check_signatures(signatures, EXPECTED)

    assert problems == [f"decode: {name} is float16, not float32"]


def test_a_quantized_slot_is_refused():
    signatures = slotted()
    signatures["prefill_128"] = slot_inputs(EXPECTED, quantized=True)

    problems = check_signatures(signatures, EXPECTED)

    assert len(problems) == len(EXPECTED)
    assert all(p.startswith("prefill_128: ") for p in problems)
    assert all(p.endswith("carries quantization parameters") for p in problems)


def test_lora_inputs_on_a_signature_the_runtime_does_not_bind_are_refused():
    signatures = slotted()
    signatures["embed"] = slot_inputs(EXPECTED)

    problems = check_signatures(signatures, EXPECTED)

    assert problems == [f"signature embed has {len(EXPECTED)} LoRA inputs, expected none"]


def test_any_lora_input_is_refused_when_none_are_expected():
    signatures = {
        "prefill_128": {"tokens": dict(TOKENS)},
        "decode": slot_inputs({"lora_atten_q_a_prime_weight_0": (8, 4)}),
    }

    problems = check_signatures(signatures, None)

    assert problems == ["signature decode has 1 LoRA inputs, expected none"]


def test_no_prefill_or_decode_signature_is_refused():
    problems = check_signatures({"embed": {"tokens": dict(TOKENS)}}, EXPECTED)

    assert problems == ["no prefill_* or decode signature among ['embed']"]


# ---------------------------------------------------------------------------
# LoraBaseRequest
# ---------------------------------------------------------------------------


def test_a_recipe_the_converter_has_no_counterpart_for_is_refused_by_name(tmp_path):
    with pytest.raises(LoraError, match="'dynamic_wi4_afp32' has no counterpart"):
        LoraBaseRequest(
            model="google/gemma-3-270m", output_dir=tmp_path, recipe="dynamic_wi4_afp32"
        )


@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "openbmb/MiniCPM5-1B"])
@pytest.mark.parametrize("recipe", ["none", "dynamic_wi4_afp32", "dynamic_wi4b32_afp32"])
def test_an_export_hf_family_takes_convert_s_recipes_and_float32(tmp_path, model, recipe):
    request = LoraBaseRequest(model=model, output_dir=tmp_path, recipe=recipe)

    assert request.recipe == recipe


def test_a_recipe_export_hf_does_not_take_is_refused_for_its_family(tmp_path):
    with pytest.raises(LoraError, match="'dynamic_int8' is not one `export_hf` takes"):
        LoraBaseRequest(model="Qwen/Qwen3-0.6B", output_dir=tmp_path, recipe="dynamic_int8")


@pytest.mark.parametrize("recipe", ["dynamic_wi4_afp32", "dynamic_wi4b32_emb8_afp32"])
def test_an_unknown_family_takes_either_exporter_s_recipe_until_its_family_is_known(
    tmp_path, recipe
):
    """`export_lora_base` refuses the family itself, with its reason."""
    request = LoraBaseRequest(model="someone/unknown-7b", output_dir=tmp_path, recipe=recipe)

    assert request.recipe == recipe


def test_a_slotted_base_takes_no_float16_recipe_and_names_each_recipe_once():
    from litetune.lora_export import export_hf_recipes

    recipes = export_hf_recipes()
    assert len(recipes) == len(set(recipes))
    assert "none" in recipes
    assert "weight_only_wf16_afp32" not in recipes


def test_a_recipe_neither_exporter_takes_is_refused_for_an_unknown_family(tmp_path):
    with pytest.raises(LoraError, match="'fp16' is neither one"):
        LoraBaseRequest(model="someone/unknown-7b", output_dir=tmp_path, recipe="fp16")


@pytest.mark.parametrize("rank", [3, 6, 256, -4])
def test_a_slot_rank_outside_slot_ranks_is_refused(tmp_path, rank):
    with pytest.raises(LoraError, match=f"got {rank}"):
        LoraBaseRequest(model="google/gemma-3-270m", output_dir=tmp_path, recipe="none", rank=rank)


def test_rank_zero_is_the_merged_twin_and_accepted(tmp_path):
    request = LoraBaseRequest(
        model="google/gemma-3-270m", output_dir=str(tmp_path), recipe="none", rank=0
    )

    assert request.rank == 0
    assert request.output_dir == tmp_path


# ---------------------------------------------------------------------------
# ENGINE_SCRIPT with a LoRA file, against the fake runtime
# ---------------------------------------------------------------------------


def _patched(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, old
    return source.replace(old, new)


# The fake runtime, taking 0.20.0's LoRA arguments. Every Engine, session and
# conversation appends what it was handed to FAKE_LORA_LOG, and a session given
# a LoRA file scores every token FAKE_LORA_EFFECT (default 0.25) nats higher.
FAKE_LORA_LITERT_LM = FAKE_LITERT_LM
for _old, _new in (
    (
        "    def __init__(self, path, backend=None, cache_dir=None):\n        self.path = path\n",
        "    def __init__(self, path, backend=None, cache_dir=None, lora_rank_config=None):\n"
        "        self.path = path\n"
        "        self.serial = next(_ENGINES)\n"
        "        _log('engine', lora_rank_config and lora_rank_config.lora_rank, self.serial)\n",
    ),
    (
        "    def create_session(self, apply_prompt_template=True, sampler_config=None):\n"
        "        return _Session(self.bos_token_id)\n",
        "    def create_session(self, apply_prompt_template=True, sampler_config=None,\n"
        "                       lora_config=None):\n"
        "        _log('session', lora_config and lora_config.lora_path, self.serial)\n"
        "        return _Session(self.bos_token_id, lora_config)\n",
    ),
    (
        "    def create_conversation(self, sampler_config=None, max_output_tokens=None):\n",
        "    def create_conversation(self, sampler_config=None, max_output_tokens=None,\n"
        "                            lora_config=None):\n"
        "        _log('conversation', lora_config and lora_config.lora_path)\n",
    ),
    (
        "    def run_prefill(self, parts):\n",
        "    def run_prefill(self, parts):\n" "        _log('prefill', list(parts))\n",
    ),
    (
        "    def __init__(self, bos=None):\n",
        "    def __init__(self, bos=None, lora_config=None):\n"
        "        self.shift = (\n"
        "            float(os.environ.get('FAKE_LORA_EFFECT', '0.25')) if lora_config else 0.0\n"
        "        )\n",
    ),
    (
        "return _Result([true_score(ctx + target[:i], target[i]) for i in range(len(target))])",
        "return _Result(\n"
        "            [true_score(ctx + target[:i], target[i]) + self.shift"
        " for i in range(len(target))]\n"
        "        )",
    ),
):
    FAKE_LORA_LITERT_LM = _patched(FAKE_LORA_LITERT_LM, _old, _new)
FAKE_LORA_LITERT_LM = (
    "import json\n"
    + FAKE_LORA_LITERT_LM
    + """

class LoraRankConfig:
    def __init__(self, lora_rank):
        self.lora_rank = lora_rank


class LoraConfig:
    def __init__(self, lora_path):
        self.lora_path = lora_path


_ENGINES = __import__("itertools").count()


def _log(kind, value, engine=None):
    path = os.environ.get("FAKE_LORA_LOG")
    if path:
        with open(path, "a") as fh:
            fh.write(json.dumps({"kind": kind, "value": value, "engine": engine}) + "\\n")
"""
)

PROMPTS = ["text 1 about joy", "text 2 about fear", "weather 3"]


def _lora_run(tmp_path, *, method="rewind", effect=None, **spec_extra):
    log = tmp_path / "lora-log.jsonl"
    fake_env = {"FAKE_LORA_LOG": str(log)}
    if effect is not None:
        fake_env["FAKE_LORA_EFFECT"] = effect
    proc, rows, report = _run_engine_script(
        tmp_path,
        False,
        PROMPTS,
        OPTIONS,
        fake_source=FAKE_LORA_LITERT_LM,
        fake_env=fake_env,
        method=method,
        **spec_extra,
    )
    assert proc.returncode == 0, proc.stderr
    seen: dict[str, list[Any]] = {"engine": [], "session": [], "conversation": [], "prefill": []}
    for line in log.read_text().splitlines():
        entry = json.loads(line)
        seen[entry["kind"]].append(entry["value"])
    return rows, report, seen


@pytest.mark.parametrize("method", ["rewind", "fresh_engine"])
def test_every_engine_session_and_conversation_gets_the_lora_file(tmp_path, method):
    lora_file = str(tmp_path / "task.0123abcd.lora.tflite")

    rows, report, seen = _lora_run(tmp_path, method=method, lora_file=lora_file, lora_rank=16)

    assert len(rows) == len(PROMPTS) and not any("error" in r for r in rows)
    assert seen["engine"] and all(rank == 16 for rank in seen["engine"])
    if method == "fresh_engine":
        assert len(seen["engine"]) > 1
    assert seen["conversation"] and all(path == lora_file for path in seen["conversation"])
    # Exactly two sessions without the file: the probe's deliberate "without", twice.
    assert seen["session"].count(None) == 2
    assert all(path == lora_file for path in seen["session"] if path is not None)
    assert len(seen["session"]) > 3
    said = report["lora"]
    assert (said["file"], said["rank"]) == (lora_file, 16)
    probe = said["probe"]
    assert len(probe["with"]) == len(probe["without"]) == len(probe["without_again"]) > 0
    assert said["effect_nats"] == pytest.approx(0.25)
    # The fake runtime is deterministic: two runs without the file agree exactly.
    assert said["repeat_nats"] == 0.0
    assert _lora_unbound({"lora": said}, "the runtime") is None


@pytest.mark.parametrize("method", ["rewind", "fresh_engine"])
def test_the_binding_probe_scores_each_session_on_an_engine_of_its_own_when_fresh(tmp_path, method):
    """A family whose state carries from one session into the next on a shared Engine
    (LiteRT-LM#3165, `models.ModelRules.engine_per_prompt_reason`) is scored on fresh
    Engines, and so is its probe -- with the file, without, without again."""
    lora_file = str(tmp_path / "task.0123abcd.lora.tflite")

    _lora_run(tmp_path, method=method, lora_file=lora_file, lora_rank=16)

    log = [json.loads(x) for x in (tmp_path / "lora-log.jsonl").read_text().splitlines()]
    without = [i for i, e in enumerate(log) if e["kind"] == "session" and e["value"] is None]
    assert len(without) == 2
    # The probe's session with the file is the session just before the first without.
    with_file = max(i for i in range(without[0]) if log[i]["kind"] == "session")
    probe = (with_file, *without)
    # Each probe session on the Engine opened just before it, or all on one.
    own = [
        log[i - 1]["kind"] == "engine" and log[i - 1]["engine"] == log[i]["engine"] for i in probe
    ]
    engines = {log[i]["engine"] for i in probe}
    if method == "fresh_engine":
        assert own == [True] * 3 and len(engines) == 3
    else:
        assert own == [False] * 3 and len(engines) == 1


def test_a_file_that_changes_nothing_reports_an_effect_of_zero(tmp_path):
    _, report, _ = _lora_run(
        tmp_path, effect="0", lora_file=str(tmp_path / "x.lora.tflite"), lora_rank=4
    )

    assert report["lora"]["effect_nats"] == 0.0
    assert report["lora"]["repeat_nats"] == 0.0
    assert report["lora"]["probe"]["with"] == report["lora"]["probe"]["without"]
    assert _lora_unbound(report, "the runtime") is not None


def test_without_a_lora_file_nothing_lora_related_is_passed(tmp_path):
    rows, report, seen = _lora_run(tmp_path)

    assert len(rows) == len(PROMPTS)
    assert "lora" not in report
    assert seen["engine"] and seen["session"] and seen["conversation"]
    assert all(v is None for kind, values in seen.items() if kind != "prefill" for v in values)


# ---------------------------------------------------------------------------
# decision verify: the file against the base's section
# ---------------------------------------------------------------------------


class SectionEnv:
    """An export environment that answers READ_SECTION_SCRIPT from a dict of payloads by path."""

    name = "export"

    def __init__(
        self, sections: dict[Path, list[dict[str, Any]]] | None = None, returncode: int = 0
    ) -> None:
        self.sections = {str(Path(k).absolute()): v for k, v in (sections or {}).items()}
        self.returncode = returncode
        self.provisioned = 0
        self.reads: list[str] = []

    def provision(self, events: Any = None, force: bool = False) -> Path:
        self.provisioned += 1
        return Path("/nonexistent")

    def run(
        self, argv: list[str], timeout: float | None = None, env: Any = None
    ) -> subprocess.CompletedProcess[str]:
        assert Path(argv[1]).read_text(encoding="utf-8") == READ_SECTION_SCRIPT
        assert argv[3] == lora.BASE_SECTION_NAME
        self.reads.append(argv[2])
        if self.returncode:
            return subprocess.CompletedProcess(argv, self.returncode, "", "peek: not a litertlm")
        found = [json.dumps(p) for p in self.sections.get(argv[2], [])]
        return subprocess.CompletedProcess(argv, 0, "a log line\n" + json.dumps(found) + "\n", "")


@pytest.fixture
def adapter(tmp_path) -> tuple[Path, dict[str, Any]]:
    """A real adapter file for a rank-4 base, and that base's section."""
    where = tmp_path / "adapter"
    where.mkdir()
    output, _, base, _, _ = build_adapter(where)
    return output, base


def lora_job(tmp_path, lora_file, sections, **kwargs) -> DecisionVerify:
    model = tmp_path / "base.litertlm"
    model.write_bytes(b"bundle")
    params: dict[str, Any] = {
        "model": model,
        "reference": str(tmp_path / "checkpoint"),
        "heldout": tmp_path / "heldout.jsonl",
        "calibration": tmp_path / "calibration.jsonl",
        "lora_file": lora_file,
        "export_env": SectionEnv({model: sections}),
    }
    params.update(kwargs)
    return DecisionVerify(**params)


def adapter_record(lora_file: Path) -> dict[str, Any]:
    """The reference's record for the run `build_adapter` wrote `lora_file` from."""
    weights = Path(lora_file).parent / "adapter_model.safetensors"
    return {
        "delivery": "adapter",
        "adapter_sha256": hash_file(weights) if weights.is_file() else None,
    }


def check_lora(job, record=None):
    if record is None:
        record = adapter_record(job.lora_file)
    return _check_lora(job, record, EventStream(echo_json=False))


def test_a_file_that_matches_the_base_gives_the_rank_and_the_lora_record(tmp_path, adapter):
    lora_file, base = adapter
    job = lora_job(tmp_path, lora_file, [base])

    checked = check_lora(job)

    assert not isinstance(checked, Check), checked
    rank, record = checked
    assert rank == 4
    assert record["file"] == str(lora_file)
    assert record["bytes"] == lora_file.stat().st_size
    assert record["rank_trained"] == 2 and record["rank_slots"] == 4
    assert record["base"] == base
    assert record["adapter"]["lineage_id"] == base["lineage_id"]
    assert "decision" not in record["adapter"]
    assert record["sha256"] == hash_file(lora_file)
    assert job.export_env.provisioned == 1


def test_a_file_written_from_another_adapter_than_the_reference_merged_is_refused(
    tmp_path, adapter
):
    lora_file, base = adapter
    job = lora_job(tmp_path, lora_file, [base])
    other = "sha256:" + "0" * 64

    detail = _refusal(check_lora(job, {"delivery": "adapter", "adapter_sha256": other}))

    assert "the LoRA file was written from the PEFT adapter sha256:" in detail
    assert f"and the reference merged {other}" in detail


def test_a_reference_that_records_no_adapter_digest_is_refused(tmp_path, adapter):
    lora_file, base = adapter

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base]), {"delivery": "adapter"}))

    assert "records no adapter_sha256" in detail


def test_a_file_that_records_no_source_digest_is_refused(tmp_path, adapter, monkeypatch):
    lora_file, base = adapter
    real_read = lora.read_adapter

    def without_source(path, header_bytes=None):
        read = real_read(path, header_bytes)
        meta = {k: v for k, v in (read.metadata or {}).items() if k != "source_sha256"}
        return lora.AdapterFile(read.tensors, read.rank, meta, read.size)

    monkeypatch.setattr(lora, "read_adapter", without_source)

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base])))

    assert "records no source_sha256" in detail


def test_the_export_env_is_not_provisioned_when_auto_provision_is_off(tmp_path, adapter):
    lora_file, base = adapter
    job = lora_job(tmp_path, lora_file, [base], auto_provision=False)

    assert not isinstance(check_lora(job), Check)
    assert job.export_env.provisioned == 0


def test_a_float_twin_with_the_same_slots_at_recipe_none_passes(tmp_path, adapter):
    lora_file, base = adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    job.export_env.sections[str(twin.absolute())] = [{**base, "recipe": "none"}]

    assert not isinstance(check_lora(job), Check)


def _refusal(checked) -> str:
    assert isinstance(checked, Check), checked
    assert checked.name == LORA_CHECK
    assert checked.outcome.value == "failed"
    return checked.detail


def test_a_backend_other_than_the_cpu_is_refused(tmp_path, adapter):
    lora_file, base = adapter
    job = lora_job(tmp_path, lora_file, [base], backend="gpu")

    detail = _refusal(check_lora(job))

    assert "--backend gpu with --lora-file" in detail
    assert "CPU backend only" in detail
    assert job.export_env.reads == []


@pytest.mark.parametrize(
    ("record", "said"),
    [({}, "'merged'"), ({"delivery": "merged"}, "'merged'"), ({"delivery": "x"}, "'x'")],
)
def test_a_reference_not_trained_for_adapter_delivery_is_refused(tmp_path, adapter, record, said):
    lora_file, base = adapter

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base]), record))

    assert f"the reference records delivery {said}" in detail
    assert "tune --delivery adapter" in detail


def test_a_base_without_the_section_is_refused(tmp_path, adapter):
    lora_file, _ = adapter

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [])))

    assert f"carries no {lora.BASE_SECTION_NAME} section" in detail
    assert "convert litertlm --lora-slots" in detail


def test_a_base_whose_sections_cannot_be_read_is_refused(tmp_path, adapter):
    lora_file, base = adapter
    job = lora_job(tmp_path, lora_file, [base], export_env=SectionEnv(returncode=1))

    detail = _refusal(check_lora(job))

    assert "could not read" in detail and "not a litertlm" in detail


def test_a_base_with_two_sections_is_refused(tmp_path, adapter):
    lora_file, base = adapter

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base, base])))

    assert f"carries 2 {lora.BASE_SECTION_NAME} sections" in detail


def test_an_adapter_for_another_slot_rank_is_refused(tmp_path, adapter):
    lora_file, _ = adapter
    other = make_base(MHA1, 8)

    checked = check_lora(lora_job(tmp_path, lora_file, [other]))

    detail = _refusal(checked)
    assert "lora_rank is 4, the base's slots are rank 8" in detail
    assert checked.observed["problems"]


def test_an_adapter_of_another_lineage_is_refused(tmp_path, adapter):
    lora_file, _ = adapter
    other = make_base(MHA1, 4, revision="def456")

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [other])))

    assert "lineage_id: base" in detail


def test_a_file_that_is_not_an_adapter_is_refused(tmp_path, adapter):
    _, base = adapter
    junk = tmp_path / "junk.lora.tflite"
    junk.write_bytes(b"\0" * 64)

    detail = _refusal(check_lora(lora_job(tmp_path, junk, [base])))

    assert detail == f"{junk} is not a TFLite flatbuffer (no TFL3 identifier)"


def test_a_lora_file_that_is_not_there_is_refused(tmp_path, adapter):
    _, base = adapter
    missing = tmp_path / "absent.lora.tflite"

    detail = _refusal(check_lora(lora_job(tmp_path, missing, [base])))

    assert "absent.lora.tflite" in detail


def test_a_float_twin_without_the_section_is_refused(tmp_path, adapter):
    lora_file, base = adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")

    detail = _refusal(check_lora(lora_job(tmp_path, lora_file, [base], float_twin=twin)))

    assert f"the float twin carries no {lora.BASE_SECTION_NAME} section" in detail


def test_a_float_twin_that_is_not_recipe_none_is_refused(tmp_path, adapter):
    lora_file, base = adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"quantised")
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    job.export_env.sections[str(twin.absolute())] = [base]

    detail = _refusal(check_lora(job))

    assert f"the float twin's recipe is {base['recipe']!r}, not none" in detail


def test_a_float_twin_of_other_slots_is_refused(tmp_path, adapter):
    lora_file, base = adapter
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    other = {**make_base(MHA1, 8, revision="def456"), "recipe": "none"}
    job = lora_job(tmp_path, lora_file, [base], float_twin=twin)
    job.export_env.sections[str(twin.absolute())] = [other]

    checked = check_lora(job)

    detail = _refusal(checked)
    for key in ("slots_digest", "lineage_id", "rank"):
        assert f"the float twin's {key} is not the base's" in detail


# -- _lora_unbound -----------------------------------------------------------


def probe(effect: Any, repeat: Any = 0.0) -> dict[str, Any]:
    return {"lora": {"file": "f", "rank": 4, "effect_nats": effect, "repeat_nats": repeat}}


@pytest.mark.parametrize(
    ("effect", "repeat"),
    [
        (0.0, 0.0),
        (-0.5, 0.0),
        # Positive, and still below the floor: the old `effect > 0` took these as bound.
        (5e-4, 0.0),
        (0.05, 0.01),
        (0.1, 0.01),
    ],
)
def test_an_effect_not_above_the_floor_is_unbound(effect, repeat):
    said = _lora_unbound(probe(effect, repeat), "the runtime")

    assert said is not None
    assert said.startswith(f"the runtime scored the probe at most {effect} nats apart")
    assert "was not shown to be bound" in said


@pytest.mark.parametrize(
    ("effect", "repeat"),
    [(None, 0.0), (float("nan"), 0.0), (0.25, None), (0.25, float("inf")), (0.25, -1.0)],
)
def test_an_effect_or_repeat_that_is_not_a_number_is_unbound(effect, repeat):
    said = _lora_unbound(probe(effect, repeat), "the float twin")

    assert said is not None
    assert said.startswith("the float twin did not report the probe's effect and repeat")


def test_a_report_without_a_repeat_is_unbound():
    """The probe of a runtime script that scored without the file once has no floor."""
    said = _lora_unbound({"lora": {"effect_nats": 0.25}}, "the runtime")

    assert said is not None and "(effect 0.25, repeat None)" in said


@pytest.mark.parametrize("report", [{}, {"lora": None}, {"lora": "yes"}])
def test_a_report_without_the_lora_record_is_unbound(report):
    assert _lora_unbound(report, "the runtime") == (
        "the runtime did not report attaching the LoRA file"
    )


@pytest.mark.parametrize(("effect", "repeat"), [(0.25, 0.0), (2e-3, 0.0), (0.25, 0.02)])
def test_an_effect_above_the_floor_is_bound(effect, repeat):
    assert _lora_unbound(probe(effect, repeat), "the runtime") is None


# -- through verify_decision -------------------------------------------------


def bound(effect: float | None = 0.25) -> dict[str, Any]:
    return probe(effect)


def test_a_bound_lora_file_passes_and_reaches_every_engine_spec(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    model = tmp_path / "model.litertlm"
    runtime = FakeScoringEnv("runtime", report_extra=bound())
    job = job_for(
        s,
        tmp_path,
        lora_file=lora_file,
        export_env=SectionEnv({model: [base]}),
        runtime_env=runtime,
    )

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "passed", fields["checks"]
    assert fields["lora"]["rank_slots"] == 4
    assert fields["lora"]["file"] == str(lora_file)
    assert job.lora_rank == 4
    assert runtime.specs
    for spec in runtime.specs:
        assert spec["lora_file"] == str(lora_file.absolute())
        assert spec["lora_rank"] == 4
    # The reference is the merged float32 checkpoint: it never sees the file.
    assert all("lora_file" not in spec for spec in job.train_env.specs)


def test_a_refused_lora_file_ends_the_run_before_any_scoring(split, tmp_path, adapter):
    lora_file, _ = adapter
    s = split()
    job = job_for(s, tmp_path, lora_file=lora_file, export_env=SectionEnv())

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "failed_harness"
    assert "carries no litetune.lora_base section" in check(fields, LORA_CHECK)["detail"]
    assert job.train_env.specs == [] and job.runtime_env.specs == []


@pytest.mark.parametrize("report_extra", [bound(0.0), bound(None), {}])
def test_a_runtime_that_did_not_bind_the_file_is_a_harness_failure(
    split, tmp_path, adapter, report_extra
):
    lora_file, base = adapter
    s = split()
    model = tmp_path / "model.litertlm"
    job = job_for(
        s,
        tmp_path,
        lora_file=lora_file,
        export_env=SectionEnv({model: [base]}),
        runtime_env=FakeScoringEnv("runtime", report_extra=report_extra),
    )

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "failed_harness"
    assert check(fields, LORA_CHECK)["detail"].startswith("the runtime ")


def test_a_float_twin_that_did_not_bind_the_file_fails_the_twin_check(split, tmp_path, adapter):
    lora_file, base = adapter
    s = split()
    model = tmp_path / "model.litertlm"
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    runtime = FakeScoringEnv("runtime", report_extra=bound())
    real_run = runtime.run

    def unbound_after_the_first(argv, timeout=None, env=None):
        proc = real_run(argv, timeout, env)
        runtime.report_extra = bound(0.0)
        return proc

    runtime.run = unbound_after_the_first
    job = job_for(
        s,
        tmp_path,
        lora_file=lora_file,
        float_twin=twin,
        export_env=SectionEnv({model: [base], twin: [{**base, "recipe": "none"}]}),
        runtime_env=runtime,
    )

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "failed_harness"
    assert check(fields, TWIN_CHECK)["detail"].startswith("the float twin scored the probe")
    assert runtime.specs[-1]["model"] == str(twin)
    assert runtime.specs[-1]["lora_file"] == str(lora_file.absolute())


def test_a_float_twin_that_crashed_is_reported_as_the_crash(split, tmp_path, adapter):
    """Regression: a crashed twin reports no LoRA record, and was said to be unbound."""
    lora_file, base = adapter
    s = split()
    model = tmp_path / "model.litertlm"
    twin = tmp_path / "twin.litertlm"
    twin.write_bytes(b"float")
    runtime = FakeScoringEnv("runtime", report_extra=bound())
    real_run = runtime.run

    def crashes_after_the_first(argv, timeout=None, env=None):
        proc = real_run(argv, timeout, env)
        runtime.report_extra, runtime.returncode = {}, 1
        return proc

    runtime.run = crashes_after_the_first
    job = job_for(
        s,
        tmp_path,
        lora_file=lora_file,
        float_twin=twin,
        export_env=SectionEnv({model: [base], twin: [{**base, "recipe": "none"}]}),
        runtime_env=runtime,
    )

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "failed_harness"
    detail = check(fields, TWIN_CHECK)["detail"]
    assert detail.startswith("the script exited 1"), detail
    assert "LoRA" not in detail


def test_a_slotted_base_without_its_lora_file_is_refused(split, tmp_path, adapter):
    """A base with slots and no file scores every slot zero-filled: the bare base."""
    lora_file, base = adapter
    s = split()
    model = tmp_path / "model.litertlm"
    job = job_for(s, tmp_path, export_env=SectionEnv({model: [base]}))

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "failed_harness"
    detail = check(fields, LORA_CHECK)["detail"]
    assert "carries a litetune.lora_base section" in detail
    assert "--lora-file" in detail
    assert job.train_env.specs == [] and job.runtime_env.specs == []


def test_a_merged_export_of_an_adapter_run_is_verified_without_a_lora_file(
    split, tmp_path, adapter
):
    """The `--lora-slots 0` twin, or a plain convert, of the same checkpoint is a merged model."""
    lora_file, _ = adapter
    s = split()
    export_env = SectionEnv({})
    job = job_for(s, tmp_path, export_env=export_env)

    status, fields = run(job, {**s["record"], **adapter_record(lora_file)})

    assert status == "passed", fields["checks"]
    assert export_env.reads == [str((tmp_path / "model.litertlm").absolute())]


def test_a_merged_reference_is_not_read_for_slots(split, tmp_path):
    s = split()
    export_env = SectionEnv({})
    job = job_for(s, tmp_path, export_env=export_env)

    status, _ = run(job, s["record"])

    assert status == "passed"
    assert export_env.reads == [] and export_env.provisioned == 0


# ---------------------------------------------------------------------------
# verify: routing --lora-file
# ---------------------------------------------------------------------------


def _generative_lora_run(
    tmp_path, monkeypatch, checks, *, rank=4, backends="fake", probe_real=False, **request_kwargs
):
    """`run_verify` with `--lora-file` on a checkpoint without a decision, the file's probe
    answered by `checks` and both sides by canned text."""
    from conftest import FakeBackend

    from litetune.prompt_mode import PromptMode
    from litetune.verify import BackendPair

    rows = [{"prompt": f"classify {i}", "target": f"label_{i % 5}"} for i in range(40)]
    data = tmp_path / "held.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    seen: list[Any] = []

    def probe(job, record, prompts, targets, events):
        seen.append((job, prompts, targets))
        return checks, {"rank_slots": rank}, rank, ["a probe limitation"]

    if probe_real:
        real = decision_verify_module.verify_lora_generation

        def probe(job, record, prompts, targets, events):  # noqa: F811
            seen.append((job, prompts, targets))
            return real(job, record, prompts, targets, events)

    monkeypatch.setattr(decision_verify_module, "verify_lora_generation", probe)
    candidate = FakeBackend(texts=[r["target"] for r in rows])
    # A tune run's directory: its record is what the file is checked against.
    reference = tmp_path / "tuned-model"
    reference.mkdir(exist_ok=True)
    (reference / "litetune.json").write_text(json.dumps({"delivery": "adapter"}), "utf-8")
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference=str(reference),
        data=data,
        lora_file=tmp_path / "task.lora.tflite",
        scorer="exact-text",
        prompt_mode=request_kwargs.pop("prompt_mode", PromptMode.RUNTIME_RENDERED),
        **request_kwargs,
    )
    pair = BackendPair(
        candidate=candidate,
        reference=FakeBackend(model=str(reference), texts=[r["target"] for r in rows]),
    )
    return run_verify(request, backends=pair if backends else None), seen, candidate, rows


def test_a_generative_lora_run_probes_the_file_then_generates(tmp_path, monkeypatch):
    passed = [Check.passed(LORA_CHECK, "bound")]

    result, seen, candidate, rows = _generative_lora_run(tmp_path, monkeypatch, passed)

    assert result.status is Status.PASSED, result.manifest["checks"]
    assert result.manifest["lora"] == {"rank_slots": 4}
    assert "a probe limitation" in result.manifest["limitations"]
    ((job, prompts, targets),) = seen
    assert job.lora_file == tmp_path / "task.lora.tflite" and job.calibration is None
    assert prompts == [r["prompt"] for r in rows]
    assert targets == [r["target"] for r in rows]
    assert candidate.prompts_seen


def test_a_float_twin_beside_a_lora_file_stays_on_the_generative_path(tmp_path, monkeypatch):
    passed = [Check.passed(LORA_CHECK, "bound")]
    twin = tmp_path / "twin.litertlm"

    result, seen, candidate, _ = _generative_lora_run(
        tmp_path, monkeypatch, passed, float_twin=twin
    )

    assert result.status is Status.PASSED, result.manifest["checks"]
    ((job, _, _),) = seen
    assert job.float_twin == twin
    assert candidate.prompts_seen


def test_a_failed_lora_check_ends_the_run_before_any_generation(tmp_path, monkeypatch):
    failed = [Check.failed(LORA_CHECK, "the runtime did not bind it")]

    result, _, candidate, _ = _generative_lora_run(tmp_path, monkeypatch, failed)

    assert result.status is Status.FAILED_HARNESS
    assert any(c["detail"] == "the runtime did not bind it" for c in result.manifest["checks"])
    assert candidate.prompts_seen == []


def test_a_prerendered_checkpoint_is_not_probed(tmp_path, monkeypatch):
    from litetune.prompt_mode import PromptMode

    result, seen, candidate, _ = _generative_lora_run(
        tmp_path, monkeypatch, [], prompt_mode=PromptMode.PRERENDERED
    )

    assert result.status is Status.FAILED_HARNESS
    assert seen == [] and candidate.prompts_seen == []
    assert any(
        "a pre-rendered prompt would get twice" in c["detail"] for c in result.manifest["checks"]
    )


def test_a_lora_file_on_the_npu_is_refused(tmp_path):
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference="org/reference",
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
        backend="npu",
    )

    result = run_verify(request)

    assert result.status is Status.FAILED_HARNESS
    assert any("compiles no LoRA slots" in c["detail"] for c in result.manifest["checks"])


def test_the_rank_the_probe_read_reaches_the_backends(tmp_path, monkeypatch):
    """Without backends given, `build_backends` gets the request with the base's slot rank."""
    from conftest import FakeBackend

    from litetune import verify as verify_module
    from litetune.verify import BackendPair

    seen: list[Any] = []

    def build(request, declarations=None, pictures=None, audio=None):
        seen.append(request)
        rows = [{"prompt": f"classify {i}", "target": f"label_{i % 5}"} for i in range(40)]
        texts = [r["target"] for r in rows]
        return BackendPair(candidate=FakeBackend(texts=texts), reference=FakeBackend(texts=texts))

    monkeypatch.setattr(verify_module, "build_backends", build)
    passed = [Check.passed(LORA_CHECK, "bound")]

    result, _, _, _ = _generative_lora_run(tmp_path, monkeypatch, passed, rank=8, backends=None)

    (request,) = seen
    assert request.lora_rank == 8
    assert result.status is Status.PASSED, result.manifest["checks"]


def test_the_probe_reads_each_rows_completion_and_the_limit(tmp_path, monkeypatch):
    rows = [
        {"prompt": f"p{i}", "completion": f"written {i}", "target": f"scored {i}"} for i in range(5)
    ] + [{"prompt": "p5", "target": "only a target"}]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    from litetune.verify import _lora_probe_rows

    prompts, targets = _lora_probe_rows(data, None)
    assert targets == [f"written {i}" for i in range(5)] + ["only a target"]
    assert prompts == [r["prompt"] for r in rows]
    assert _lora_probe_rows(data, 2) == (["p0", "p1"], ["written 0", "written 1"])


def test_a_row_without_a_completion_is_probed_with_its_target_rendered_as_prepare_renders_it(
    tmp_path,
):
    """A held-out split of prompts and targets (audit 2): a call in the family's spelling, a
    schema row's JSON, as `prepare` writes each as a completion."""
    from litetune.metrics import ToolCall
    from litetune.models import wire_format_for
    from litetune.prepare import render_call
    from litetune.structured import render
    from litetune.verify import _lora_probe_rows

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    rows = [
        {"prompt": "wake me at 7", "target": {"name": "set_alarm", "args": {"hour": 7}}},
        {"prompt": "who", "schema": schema, "target": {"name": "Ada"}},
        {"prompt": "bare", "target": "text"},
        {"prompt": "unlabelled"},
    ]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    wire = wire_format_for("google/functiongemma-270m-it")

    prompts, targets = _lora_probe_rows(data, None, wire)

    assert prompts == [r["prompt"] for r in rows]
    assert targets == [
        render_call(ToolCall("set_alarm", {"hour": 7}), wire.name),
        render({"name": "Ada"}, schema),
        "text",
        None,
    ]
    # A family whose spelling is not known writes no call, rather than FunctionGemma's.
    from litetune.models import WireFormat

    unknown = WireFormat(family="gemma-3-text", name=None, reason="no format recorded")
    _, unknown_targets = _lora_probe_rows(data, None, unknown)
    assert unknown_targets == [None, render({"name": "Ada"}, schema), "text", None]
    # Nor where no family is named at all: FunctionGemma's is `prepare`'s default only for
    # a split prepared without a model.
    assert _lora_probe_rows(data, 1)[1] == [None]
    # Qwen's spelling for Qwen's calls.
    qwen = wire_format_for("Qwen/Qwen3-0.6B")
    _, qwen_targets = _lora_probe_rows(data, 1, qwen)
    assert qwen_targets == [render_call(ToolCall("set_alarm", {"hour": 7}), qwen.name)]
    assert qwen_targets != targets[:1]


def test_a_reference_without_a_training_record_is_refused_with_that_reason(tmp_path, monkeypatch):
    from litetune import verify as verify_module

    monkeypatch.setattr(verify_module, "read_training_record", lambda ref: None)
    result, seen, candidate, _ = _generative_lora_run(tmp_path, monkeypatch, [], probe_real=True)

    assert result.status is Status.FAILED_HARNESS
    assert seen == [] and candidate.prompts_seen == []
    assert any("has no litetune.json" in c["detail"] for c in result.manifest["checks"])


@pytest.fixture
def captured_job(monkeypatch):
    seen: list[DecisionVerify] = []

    def capture(job, record, events):
        seen.append(job)
        return "passed", {}

    monkeypatch.setattr(decision_verify_module, "verify_decision", capture)
    return seen


def _decision_reference(tmp_path: Path) -> str:
    reference = tmp_path / "checkpoint"
    reference.mkdir()
    record = {
        "base_model": "google/gemma-3-270m-it",
        "delivery": "adapter",
        "decision": {"type": "choice", "question": "Which?", "options": [{"id": "a"}]},
    }
    (reference / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    return str(reference)


def test_a_lora_file_runs_decision_verify_on_the_0_20_runtime(tmp_path, captured_job):
    lora_file = tmp_path / "task.lora.tflite"
    request = VerifyRequest(
        model=tmp_path / "base.litertlm",
        reference=_decision_reference(tmp_path),
        data=tmp_path / "held.jsonl",
        lora_file=lora_file,
    )

    result = run_verify(request)

    assert result.status is Status.PASSED
    (job,) = captured_job
    assert job.lora_file == lora_file
    assert job.runtime_env is envs.RUNTIME


def test_without_a_lora_file_decision_verify_stays_on_the_pinned_runtime(tmp_path, captured_job):
    request = VerifyRequest(
        model=tmp_path / "model.litertlm",
        reference=_decision_reference(tmp_path),
        data=tmp_path / "held.jsonl",
    )

    run_verify(request)

    (job,) = captured_job
    assert job.lora_file is None
    assert job.runtime_env is envs.RUNTIME


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_convert_for_base_with_a_recipe_is_refused(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(tmp_path / "adapter"),
            "--for-base",
            str(tmp_path / "base.litertlm"),
            "--recipe",
            "none",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 4
    assert "--for-base writes an adapter for a base already exported" in capsys.readouterr().err


def test_kv_cache_length_without_lora_slots_is_refused(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--recipe",
            "none",
            "--kv-cache-length",
            "1024",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 4
    assert "--kv-cache-length is read only with --lora-slots" in capsys.readouterr().err


def test_lora_slots_without_a_recipe_is_refused(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "16",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 4
    assert "--lora-slots needs --recipe" in capsys.readouterr().err


def test_lora_slots_with_a_recipe_the_converter_lacks_is_refused_by_name(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "16",
            "--recipe",
            "dynamic_wi4_afp32",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 4
    assert "'dynamic_wi4_afp32' has no counterpart" in capsys.readouterr().err


def test_lora_slots_of_a_rank_the_runtime_lacks_is_refused(tmp_path, capsys):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "10",
            "--recipe",
            "none",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 4
    assert "got 10" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--lora-slots", "16", "--recipe", "none", "--npu", "SM8650"],
        ["--lora-slots", "16", "--recipe", "none", "--flag=--x"],
        ["--lora-slots", "16", "--recipe", "none", "--base-model", "google/gemma-3-1b-it"],
        ["--for-base", "b.litertlm", "--no-externalize-embedder"],
    ],
)
def test_flags_the_lora_path_does_not_read_are_refused_not_ignored(tmp_path, capsys, extra):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--output-dir",
            str(tmp_path),
            *extra,
        ]
    )

    assert code == 4
    assert "not read with --lora-slots or --for-base" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--kv-cache-length", "1024"], ["--timeout-s", "60"]])
def test_for_base_refuses_the_base_export_s_flags(tmp_path, capsys, extra):
    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(tmp_path / "adapter"),
            "--for-base",
            "b.litertlm",
            "--output-dir",
            str(tmp_path),
            *extra,
        ]
    )

    assert code == 4
    assert "read with --lora-slots only" in capsys.readouterr().err


def test_for_base_honours_no_provision(tmp_path, monkeypatch, capsys):
    seen: dict[str, Any] = {}

    def fake_convert_adapter(adapter_dir, base_artifact, output_dir, **kwargs):
        seen.update(kwargs, adapter_dir=adapter_dir, base_artifact=base_artifact)
        checks = CheckSet(name="lora-adapter")
        checks.add(Check.passed("adapter", "written"))
        return AdapterResult(checks=checks, record={"artifact": "a.lora.tflite"})

    monkeypatch.setattr("litetune.cli.convert_adapter", fake_convert_adapter)
    adapter_dir = tmp_path / "adapter"

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(adapter_dir),
            "--for-base",
            "b.litertlm",
            "--output-dir",
            str(tmp_path / "out"),
            "--no-provision",
            "--json",
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert seen["auto_provision"] is False
    assert seen["adapter_dir"] == adapter_dir
    assert json.loads(capsys.readouterr().out)["adapter"] == {"artifact": "a.lora.tflite"}


def test_lora_slots_hands_every_recipe_its_request(tmp_path, monkeypatch, capsys):
    requests: list[LoraBaseRequest] = []

    def fake_export(request, events=None):
        requests.append(request)
        checks = CheckSet(name="lora-base")
        checks.add(Check.passed("export", "written"))
        return LoraBaseResult(request=request, checks=checks, record={"artifact": "b.litertlm"})

    monkeypatch.setattr("litetune.cli.export_lora_base", fake_export)

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "8",
            "--recipe",
            "none",
            "--recipe",
            "dynamic_wi8_afp32",
            "--kv-cache-length",
            "1024",
            "--timeout-s",
            "77",
            "--no-provision",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 0, capsys.readouterr().err
    assert [r.recipe for r in requests] == ["none", "dynamic_wi8_afp32"]
    assert all(r.rank == 8 and r.kv_cache_length == 1024 for r in requests)
    assert all(r.timeout_s == 77 and r.auto_provision is False for r in requests)


def test_lora_slots_exits_failed_when_one_recipe_failed_and_another_could_not_check(
    tmp_path, monkeypatch, capsys
):
    """A measured failure in one recipe is not hidden by another that could not be checked."""
    outcomes = iter(
        [Check.failed("export", "the section is wrong"), Check.unchecked("export", "killed")]
    )

    def fake_export(request, events=None):
        checks = CheckSet(name="lora-base")
        checks.add(next(outcomes))
        return LoraBaseResult(request=request, checks=checks, record={})

    monkeypatch.setattr("litetune.cli.export_lora_base", fake_export)

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            "google/gemma-3-270m",
            "--lora-slots",
            "8",
            "--recipe",
            "none",
            "--recipe",
            "dynamic_wi8_afp32",
            "--no-provision",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 1, capsys.readouterr().err


def test_tune_adapter_delivery_with_a_full_fine_tune_is_refused(tmp_path, capsys):
    data = tmp_path / "train.jsonl"
    data.write_text("", encoding="utf-8")

    code = main(
        [
            "tune",
            "--model",
            "google/gemma-3-270m-it",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--delivery",
            "adapter",
            "--method",
            "full",
        ]
    )

    assert code == 4
    assert "--delivery adapter ships a LoRA adapter" in capsys.readouterr().err


def test_verify_help_lists_lora_file(capsys):
    code = main(["verify", "--help"])

    assert code == 0
    assert "--lora-file" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# read_base_section, against the fake export env
# ---------------------------------------------------------------------------


def test_read_base_section_reads_the_last_stdout_line(tmp_path):
    base = make_base()
    artifact = tmp_path / "base.litertlm"

    assert read_base_section(artifact, env=SectionEnv({artifact: [base]})) == base
    assert read_base_section(artifact, env=SectionEnv({})) is None


class StuckEnv(SectionEnv):
    """An export environment whose read either times out or prints `stdout`."""

    def __init__(self, stdout: str | None) -> None:
        super().__init__()
        self.stdout = stdout

    def run(
        self, argv: list[str], timeout: float | None = None, env: Any = None
    ) -> subprocess.CompletedProcess[str]:
        if self.stdout is None:
            raise subprocess.TimeoutExpired(argv, timeout or 0)
        return subprocess.CompletedProcess(argv, 0, self.stdout, "")


@pytest.mark.parametrize(
    ("stdout", "said"),
    [
        (None, "no answer after"),
        ("", "printed nothing"),
        ("   \n", "printed nothing"),
        ("not json\n", "not the JSON list"),
        ('{"a": 1}\n', "not the JSON list"),
        ('["{not json"]\n', "section is not JSON"),
        ('["[1, 2]"]\n', "section is not a JSON object"),
    ],
    ids=["timeout", "empty", "blank", "garbage", "not-a-list", "bad-payload", "list-payload"],
)
def test_a_read_that_gives_no_answer_is_a_refusal_with_its_reason(tmp_path, stdout, said):
    with pytest.raises(LoraError, match=said):
        read_base_section(tmp_path / "base.litertlm", env=StuckEnv(stdout))


def test_check_lora_reports_a_read_that_timed_out(tmp_path, adapter):
    lora_file, _ = adapter
    job = lora_job(tmp_path, lora_file, [], export_env=StuckEnv(None))

    assert "no answer after" in _refusal(check_lora(job))


@pytest.mark.parametrize(
    ("family_model", "tool_path", "tolerance", "reason"),
    [
        # Measured on FunctionGemma's tool calls only: its text runs keep the default.
        ("google/functiongemma-270m-it", True, 2e-3, "fourth token"),
        ("google/functiongemma-270m-it", False, 1e-3, ""),
        ("google/gemma-3-270m-it", False, 1e-3, ""),
        # Qwen3.5's 5e-2 is for its decisions' option scores, not a generative twin.
        ("Qwen/Qwen3.5-0.8B", False, 1e-3, ""),
    ],
)
def test_the_generative_twin_is_held_to_the_tolerance_measured_for_its_path(
    tmp_path, monkeypatch, family_model, tool_path, tolerance, reason
):
    from litetune import models
    from litetune import verify as verify_module

    monkeypatch.setattr(
        verify_module, "_model_rules", lambda request: (family_model, models.identify(family_model))
    )
    monkeypatch.setattr(verify_module, "_tool_path_reason", lambda request, decl: (tool_path, ""))
    passed = [Check.passed(LORA_CHECK, "bound")]

    _, seen, _, _ = _generative_lora_run(tmp_path, monkeypatch, passed)

    ((job, _, _),) = seen
    assert job.twin_tolerance == tolerance
    assert reason in job.twin_tolerance_reason


def test_the_decision_probe_prefills_one_token_and_scores_the_rest(tmp_path):
    """The decision path's binding probe, as the generation scripts': one token prefilled,
    so every scored token is computed by decode (MEASUREMENTS.md, "A file dropped in decode")."""
    import re

    def pieces(text):
        # The fake's tokenizer: a `<...>` marker is one token, a word one, any other
        # character one.
        return re.findall(r"<[a-z_]+>|[A-Za-z_]+|.", text, flags=re.S)

    lora_file = str(tmp_path / "task.0123abcd.lora.tflite")

    _, report, _ = _lora_run(tmp_path, lora_file=lora_file, lora_rank=16)

    log = [json.loads(x) for x in (tmp_path / "lora-log.jsonl").read_text().splitlines()]
    without = [i for i, e in enumerate(log) if e["kind"] == "session" and e["value"] is None]
    assert len(without) == 2
    # The probe's session with the file is the session just before the first without it.
    with_file = max(i for i in range(without[0]) if log[i]["kind"] == "session")
    assert log[with_file]["value"] == lora_file
    for i in (with_file, *without):
        prefill = next(e for e in log[i + 1 :] if e["kind"] == "prefill")["value"]
        assert len(prefill) == 1 and len(pieces(prefill[0])) == 1, prefill
    assert len(pieces(report["lora"]["prefill"])) == 1


def test_a_decision_keeps_its_twin_tolerance_on_a_family_with_a_tool_path_one(
    tmp_path, captured_job
):
    """M13: FunctionGemma's tool-path tolerance never reaches its decisions."""
    from litetune.decision_verify import TWIN_TOLERANCE

    reference = tmp_path / "checkpoint"
    reference.mkdir()
    record = {
        "base_model": "google/functiongemma-270m-it",
        "delivery": "adapter",
        "decision": {"type": "choice", "question": "Which?", "options": [{"id": "a"}]},
    }
    (reference / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    request = VerifyRequest(
        model=tmp_path / "functiongemma.litertlm",
        reference=str(reference),
        data=tmp_path / "held.jsonl",
        lora_file=tmp_path / "task.lora.tflite",
    )

    run_verify(request)

    (job,) = captured_job
    assert job.twin_tolerance == TWIN_TOLERANCE
    assert job.twin_tolerance_reason == ""


def _for_base(model: Path, tmp_path: Path) -> list[str]:
    return [
        "convert",
        "litertlm",
        "--model",
        str(model),
        "--for-base",
        str(tmp_path / "b.litertlm"),
        "--output-dir",
        str(tmp_path / "out"),
        "--no-provision",
    ]


@pytest.mark.parametrize("given", ["run", "model"])
def test_for_base_given_the_run_or_its_model_is_refused_naming_the_adapter(tmp_path, capsys, given):
    """A user mistake, refused before anything runs: exit 4, not a failed check's 1."""
    run = tmp_path / "tuned"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (run / "model").mkdir()
    (run / "model" / "litetune.json").write_text("{}", encoding="utf-8")

    code = main(_for_base(run if given == "run" else run / "model", tmp_path))

    assert code == 4
    err = capsys.readouterr().err
    assert "litetune convert did not run" in err
    assert f"pass --model {run / 'adapter'}" in err


def test_for_base_given_a_merged_delivery_s_adapter_is_refused(tmp_path, capsys):
    run = tmp_path / "tuned"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (run / "model").mkdir()
    (run / "model" / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-3-270m", "delivery": "merged"}), encoding="utf-8"
    )
    (tmp_path / "b.litertlm").write_bytes(b"a base")

    code = main(_for_base(run / "adapter", tmp_path))

    assert code == 4
    err = capsys.readouterr().err
    assert "records delivery 'merged'" in err
    assert f"convert litertlm --model {run / 'model'}" in err


def test_lora_slots_given_a_tuned_checkpoint_is_refused_naming_its_base(tmp_path, capsys):
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    (model / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-3-270m-it", "base_model_revision": "a" * 40}),
        encoding="utf-8",
    )

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(model),
            "--lora-slots",
            "16",
            "--recipe",
            "dynamic_wi8_afp32",
            "--output-dir",
            str(tmp_path / "bases"),
            "--no-provision",
        ]
    )

    assert code == 4
    err = capsys.readouterr().err
    assert "litetune convert did not run" in err
    assert "export it from google/gemma-3-270m-it" in err


_LORA_DECISION = {"question": "Which one?", "options": [{"id": "a"}, {"id": "b"}]}

_BAD_DECISIONS = [
    ({**_LORA_DECISION, "question": "Which <img>?"}, None, "contains '<img>'"),
    (_LORA_DECISION, "sha256:" + "0" * 64, "digest is not its own"),
    (["a"], None, "expected an object with a 'question'"),
]


def _decision_record(decision: Any, digest: str | None, **fields: Any) -> dict[str, Any]:
    """A tune record of `decision`; its digest is the clean decision's unless `digest` is given
    (the first bad case is refused before its digest is read)."""
    from litetune.decisions import decision_from

    return {
        "base_model": "google/gemma-3-270m-it",
        "decision": decision,
        "decision_sha256": digest or decision_from(_LORA_DECISION, "q").digest(),
        **fields,
    }


class _Provisioned(Exception):
    """Raised where the adapter converter would provision its environment."""


@pytest.mark.parametrize(("decision", "digest", "said"), _BAD_DECISIONS)
def test_a_lora_slots_convert_refuses_a_recorded_decision_before_its_exporter(
    tmp_path, capsys, monkeypatch, decision, digest, said
):
    import litetune.cli as cli_module

    def must_not_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the exporter ran")

    monkeypatch.setattr(cli_module, "export_lora_base", must_not_run)
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    record = _decision_record(decision, digest)
    (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    flags = ["--lora-slots", "0", "--recipe", "dynamic_wi8_afp32"]

    code = main(
        ["convert", "litertlm", "--model", str(model), *flags, "--output-dir", str(tmp_path / "o")]
    )

    assert code == 4
    assert said in capsys.readouterr().err


def _adapter_run(tmp_path: Path, record: dict[str, Any]) -> tuple[Path, Path]:
    """A `tune --delivery adapter` output whose record is the sibling model/litetune.json, as
    an earlier litetune wrote it, and a base file to convert for."""
    adapter = tmp_path / "tuned" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tuned" / "model").mkdir()
    (tmp_path / "tuned" / "model" / "litetune.json").write_text(
        json.dumps({**record, "delivery": "adapter"}), encoding="utf-8"
    )
    base = tmp_path / "base.litertlm"
    base.write_bytes(b"base")
    return adapter, base


class _StopEnv:
    name = "export"

    def provision(self, *args: Any, **kwargs: Any) -> Any:
        raise _Provisioned


@pytest.mark.parametrize(("decision", "digest", "said"), _BAD_DECISIONS)
def test_a_for_base_convert_refuses_the_adapter_records_decision_before_provisioning(
    tmp_path, decision, digest, said
):
    from litetune.lora_export import convert_adapter
    from litetune.models import FlagRefused

    adapter, base = _adapter_run(tmp_path, _decision_record(decision, digest))

    with pytest.raises(FlagRefused, match=said):
        convert_adapter(adapter, base, tmp_path / "o", env=_StopEnv())


@pytest.mark.parametrize("record", [{"base_model": "google/gemma-3-270m-it"}, None])
def test_a_for_base_convert_of_an_adapter_without_a_decision_goes_on(tmp_path, record):
    from litetune.lora_export import convert_adapter

    fields = record if record is not None else _decision_record(_LORA_DECISION, None)
    adapter, base = _adapter_run(tmp_path, fields)

    with pytest.raises(_Provisioned):
        convert_adapter(adapter, base, tmp_path / "o", env=_StopEnv())


def test_a_for_base_convert_through_the_cli_refuses_the_adapter_records_decision(tmp_path, capsys):
    bad = {**_LORA_DECISION, "question": "Which <img>?"}
    adapter, base = _adapter_run(tmp_path, _decision_record(bad, None))

    code = main(
        [
            "convert",
            "litertlm",
            "--model",
            str(adapter),
            "--for-base",
            str(base),
            "--output-dir",
            str(tmp_path / "o"),
            "--no-provision",
        ]
    )

    assert code == 4
    assert "contains '<img>'" in capsys.readouterr().err
