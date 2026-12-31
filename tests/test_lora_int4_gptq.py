"""int4 LoRA bases by GPTQ: weights the exporter fused, the output projection Gemma 3 keeps tied
to its embedding table, rows the model writes itself, and the comparison that holds the bundle
to all three.

`gptq_core` runs for real with the host interpreter's numpy; `COMPARE_SCRIPT` runs for real on
`test_int4_gptq`'s stand-ins for ai-edge-quantizer and safetensors; `generated_rows` runs with a
word tokenizer and a numpy stand-in for torch.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_int4_gptq import (  # noqa: F401
    WordTokenizer,
    gptq_script_module,
    grid_weight,
    run_compare,
    tuned,
)
from test_lora_export_hf import (
    GEMMA4,
    GEMMA4_CONFIG,
    GEMMA4_GEOMETRY,
    GEMMA4_REVISION,
    FakeRunExport,
    HfEnv,
    VisionEnv,
    carried_audio,
    carried_vision,
    decoder_section,
    embedder_section,
    snapshot_dir,
)
from test_lora_export_hf import MODEL as QWEN
from test_lora_orchestration import MODEL, BaseEnv, tune_output

from litetune import export, general_text, gptq_core, int4_gptq, owned
from litetune.checks import Outcome
from litetune.lora_export import EXPORT_CHECK, LoraBaseRequest, export_lora_base
from litetune.recipes import readback_recipe

# ---------------------------------------------------------------------------
# Weights the exporter fused: Gemma 3's builder stores q, k and v as one
# ---------------------------------------------------------------------------


def test_a_fused_weight_is_matched_to_its_parts_row_after_row():
    q = np.arange(64, dtype=np.float32).reshape(2, 32)
    k, v = q + 100, q + 200
    fused = np.concatenate([q, k, v])
    report = gptq_core.match_exact([("qkv", fused)], {"q": q, "k": k, "v": v})
    assert report["fused"] == [{"tensor": "qkv", "weights": ["q", "k", "v"]}]
    assert report["shipped"] == 1 and report["equal"] == 1 and report["written_matched"] == 3
    assert report["unmatched"] == [] and report["absent"] == []


def test_a_fused_weight_with_one_row_off_is_unmatched_and_its_parts_absent():
    q = np.arange(64, dtype=np.float32).reshape(2, 32)
    k, v = q + 100, q + 200
    fused = np.concatenate([q, k, v])
    fused[5, 0] += 1
    report = gptq_core.match_exact([("qkv", fused)], {"q": q, "k": k, "v": v})
    assert report["fused"] == [] and [u["tensor"] for u in report["unmatched"]] == ["qkv"]
    assert report["absent"] == ["k", "q", "v"]


def test_a_part_already_matched_on_its_own_is_not_taken_again_by_a_fused_weight():
    q = np.arange(64, dtype=np.float32).reshape(2, 32)
    k = q + 100
    report = gptq_core.match_exact(
        [("q alone", q.copy()), ("qk", np.concatenate([q, k]))], {"q": q, "k": k}
    )
    assert [u["tensor"] for u in report["unmatched"]] == ["qk"]


def test_a_weight_that_is_one_part_with_rows_left_over_is_not_fused():
    q = np.arange(64, dtype=np.float32).reshape(2, 32)
    extra = np.concatenate([q, np.zeros((1, 32), np.float32)])
    report = gptq_core.match_exact([("q+", extra)], {"q": q})
    assert report["fused"] == [] and report["absent"] == ["q"]


def test_judge_says_how_many_written_weights_the_fused_ones_hold():
    verdict = int4_gptq.judge(
        {
            "shipped": 2,
            "equal": 2,
            "written_matched": 4,
            "fused": [{"tensor": "qkv", "weights": ["q", "k", "v"]}],
            "unmatched": [],
            "absent": [],
        }
    )
    assert verdict.passed
    assert "2 int4 fully connected weights hold the 4" in verdict.detail
    assert "1 of them fused" in verdict.detail


# ---------------------------------------------------------------------------
# The output projection kept tied to the embedding table
# ---------------------------------------------------------------------------


def table(rows: int = 8, cols: int = 64, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, cols)).astype(np.float32)


def test_a_tied_table_rounded_to_nearest_min_max_is_equal():
    t = table()
    q, s = gptq_core.rtn(t, clip=False)
    report = gptq_core.tied_table_report([("head", gptq_core.dequantize(q, s))], t, "embed")
    assert report["equal"] is True and report["max_abs_diff"] == 0.0


def test_a_tied_table_rounded_with_clipping_is_not_what_the_quantizer_stores():
    t = table()
    q, s = gptq_core.rtn(t, clip=True)
    report = gptq_core.tied_table_report([("head", gptq_core.dequantize(q, s))], t, "embed")
    assert report["equal"] is False and "not embed rounded" in report["detail"]


@pytest.mark.parametrize("count", [0, 2])
def test_anything_but_one_tied_weight_fails(count):
    t = table()
    q, s = gptq_core.rtn(t, clip=False)
    tied = [(f"head{i}", gptq_core.dequantize(q, s)) for i in range(count)]
    report = gptq_core.tied_table_report(tied, t, "embed")
    assert report["equal"] is False and f"{count} fully connected" in report["detail"]


def test_a_tied_table_missing_from_the_checkpoint_fails():
    report = gptq_core.tied_table_report([("head", table())], None, "embed")
    assert report["equal"] is False and "not in the GPTQ checkpoint" in report["detail"]


def test_a_tied_table_of_another_shape_fails():
    t = table()
    q, s = gptq_core.rtn(t[:4], clip=False)
    report = gptq_core.tied_table_report([("head", gptq_core.dequantize(q, s))], t, "embed")
    assert report["equal"] is False and "shape" in report["detail"]


def test_judge_fails_a_tied_table_that_is_not_rounded_as_the_quantizer_rounds():
    verdict = int4_gptq.judge(
        {
            "shipped": 1,
            "equal": 1,
            "unmatched": [],
            "absent": [],
            "tied": {"key": "embed", "equal": False, "detail": "head is not embed rounded"},
        }
    )
    assert not verdict.passed and "tied to the embedding" in verdict.detail


def test_judge_names_the_tied_table_when_it_passes():
    verdict = int4_gptq.judge(
        {
            "shipped": 1,
            "equal": 1,
            "unmatched": [],
            "absent": [],
            "tied": {"key": "model.embed_tokens.weight", "equal": True, "detail": "ok"},
            "lookup_tables": [{"tensor": "t", "type": 17, "block": 32, "shares_projection": True}],
        }
    )
    assert verdict.passed and "model.embed_tokens.weight" in verdict.detail


def tied_bundle(
    tmp_path: Path, head_values=None, tied_table="model.embed_tokens.weight", lookup=None
):
    q0, s0, w0 = grid_weight(0)
    t = table(8, 64, seed=3)
    hq, hs = gptq_core.rtn(t if head_values is None else head_values, clip=False)
    return run_compare(
        tmp_path,
        [("layer0/q_proj;", q0, s0), ("arith.constant27", hq, hs)],
        {"model.layers.0.q_proj.weight": w0, "model.embed_tokens.weight": t},
        on_grid=["model.layers.0.q_proj.weight"],
        tied_table=tied_table,
        embedding=[] if lookup else ["arith.constant27"],
        lookups={"arith.constant27": lookup} if lookup else None,
    )


def test_the_comparison_passes_a_tied_head_rounded_as_the_quantizer_rounds(tmp_path):
    report = tied_bundle(tmp_path)
    verdict = int4_gptq.judge(report)
    assert verdict.passed, report
    assert report["tied"]["tensor"] == "arith.constant27" and report["shipped"] == 1


def test_the_comparison_fails_a_tied_head_that_is_not_the_checkpoint_s_table(tmp_path):
    report = tied_bundle(tmp_path, head_values=table(8, 64, seed=4))
    verdict = int4_gptq.judge(report)
    assert not verdict.passed and "tied to the embedding" in verdict.detail


def test_without_a_tied_table_a_head_read_by_a_lookup_is_compared_as_any_other(tmp_path):
    # GPTQ untied the head (no `tied_table`): it must then equal a weight GPTQ wrote.
    report = tied_bundle(tmp_path, tied_table=None)
    assert "tied" not in report
    assert not int4_gptq.judge(report).passed
    assert [u["tensor"] for u in report["unmatched"]] == ["arith.constant27"]


def test_a_table_no_fully_connected_op_reads_leaves_no_tied_head(tmp_path):
    q0, s0, w0 = grid_weight(0)
    t = table(8, 64, seed=3)
    hq, hs = gptq_core.rtn(t, clip=False)
    report = run_compare(
        tmp_path,
        [("layer0/q_proj;", q0, s0), ("embedding", hq, hs)],
        {"model.layers.0.q_proj.weight": w0, "model.embed_tokens.weight": t},
        on_grid=["model.layers.0.q_proj.weight"],
        tied_table="model.embed_tokens.weight",
        lookup_only=["embedding"],
    )
    assert not int4_gptq.judge(report).passed
    assert "0 fully connected weights" in report["tied"]["detail"]


def test_the_comparison_is_given_the_tied_table_the_gptq_step_named(tmp_path, monkeypatch):
    seen = {}

    class Env:
        name = "export"

        def run(self, args, timeout=0, env=None):
            seen.update(json.loads(Path(args[2]).read_text(encoding="utf-8")))
            Path(args[3]).write_text(json.dumps({"shipped": 1, "equal": 1}), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")

    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ,
        checkpoint=tmp_path / "ck",
        report={"on_grid": ["a"], "tied_table": "model.embed_tokens.weight"},
    )
    int4_gptq.check_bundle(Env(), tmp_path / "b.litertlm", weights, tmp_path / "w", timeout=5)
    assert seen["tied_table"] == "model.embed_tokens.weight" and seen["on_grid"] == ["a"]


# ---------------------------------------------------------------------------
# Where the rows come from when nobody named them
# ---------------------------------------------------------------------------


def test_with_nothing_named_or_recorded_the_rows_are_the_model_s_own(tmp_path):
    source = int4_gptq.calibration_source(str(tmp_path / "base"), None, self_generated=True)
    assert source.origin == int4_gptq.SELF_GENERATED and source.path is None
    assert "rows the model writes itself" in source.detail


def test_without_self_generation_nothing_named_means_no_rows(tmp_path):
    source = int4_gptq.calibration_source(str(tmp_path / "base"), None)
    assert source.origin is None and source.path is None


def test_the_tune_record_wins_over_the_model_s_own_rows(tmp_path):
    split = tmp_path / "train.jsonl"
    split.write_text("{}\n", encoding="utf-8")
    model = tuned(tmp_path, data=str(split))
    source = int4_gptq.calibration_source(str(model), None, self_generated=True)
    assert source.origin == int4_gptq.FROM_TUNE and source.path == split


def test_the_flag_wins_over_the_model_s_own_rows(tmp_path):
    given = tmp_path / "union.jsonl"
    source = int4_gptq.calibration_source(str(tmp_path / "base"), given, self_generated=True)
    assert source.origin == int4_gptq.FROM_FLAG and source.path == given.absolute()


class SpecEnv:
    """Records the GPTQ step's spec and declines, so nothing else runs."""

    name = "export"

    def __init__(self) -> None:
        self.spec: dict = {}

    def run(self, args, timeout=0, env=None):
        import subprocess

        self.spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        report = {"method": "round_to_nearest", "reason": "declined"}
        Path(args[3]).write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")


def test_self_generated_rows_reach_the_step_as_a_request_to_write_them(tmp_path):
    env = SpecEnv()
    source = int4_gptq.calibration_source(str(tmp_path / "base"), None, self_generated=True)
    rendering = {"runtime_rendered": None, "tools": None, "call_probe": None, "source": None}
    int4_gptq.run_gptq(
        env,
        "google/gemma-3-270m-it",
        source,
        tmp_path / "work",
        rendering=rendering,
        untie_head=False,
        keep_tied_head=True,
        timeout=5,
    )
    assert env.spec["data"] is None and env.spec["keep_tied_head"] is True
    generate = env.spec["generate"]
    assert generate["out"] == str(tmp_path / "work" / int4_gptq.GENERATED_NAME)
    assert {k: generate[k] for k in int4_gptq.GENERATE} == int4_gptq.GENERATE


def test_named_rows_reach_the_step_with_no_request_to_write_any(tmp_path):
    env = SpecEnv()
    split = tmp_path / "train.jsonl"
    split.write_text("{}\n", encoding="utf-8")
    source = int4_gptq.calibration_source(str(tmp_path / "base"), split, self_generated=True)
    rendering = {"runtime_rendered": None, "tools": None, "call_probe": None, "source": None}
    int4_gptq.run_gptq(
        env,
        "m",
        source,
        tmp_path / "work",
        rendering=rendering,
        untie_head=True,
        timeout=5,
    )
    assert env.spec["data"] == str(split.absolute()) and env.spec["generate"] is None
    assert env.spec["keep_tied_head"] is False


def test_no_rows_at_all_rounds_without_running_the_step(tmp_path):
    env = SpecEnv()
    source = int4_gptq.calibration_source(str(tmp_path / "base"), None)
    weights = int4_gptq.run_gptq(
        env,
        "m",
        source,
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=5,
    )
    assert not weights.gptq and env.spec == {}


# ---------------------------------------------------------------------------
# `generated_rows`, with a word tokenizer and a numpy stand-in for torch
# ---------------------------------------------------------------------------


class FakeTorch:
    long = np.int64

    @staticmethod
    def full(shape, value, dtype=None):
        return np.full(shape, value, dtype=dtype)

    @staticmethod
    def zeros(shape, dtype=None):
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def tensor(values):
        return np.asarray(values)

    class no_grad:  # noqa: N801 -- torch's name
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False


class TemplateTokenizer(WordTokenizer):
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return super().decode([int(i) for i in ids])


class ScriptedModel:
    """Writes a fixed reply to whatever it is given: the user turn first, then the answer."""

    def __init__(self, tok: WordTokenizer, turns: list[str]) -> None:
        self.tok, self.turns = tok, list(turns)
        self.calls: list[dict] = []

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append({"ids": input_ids.copy(), "mask": attention_mask.copy(), **kwargs})
        out = []
        for row in input_ids:
            text = self.turns.pop(0)
            made = self.tok(text, add_special_tokens=False)["input_ids"] if text else []
            out.append(list(row) + made)
        return out


GEN = {"temperature": 1.0, "top_k": 64, "max_new_prompt": 4, "max_new_completion": 6, "batch": 2}


def test_the_model_writes_a_user_turn_then_answers_it_in_its_own_template(
    gptq_script_module,  # noqa: F811
    tmp_path,
):
    tok = TemplateTokenizer()
    model = ScriptedModel(tok, ["where is my card", "how do I pay", "it is on its way", "by card"])
    out = tmp_path / "generated.jsonl"
    rows = gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 2, str(out))
    assert rows == [
        {"prompt": "where is my card", "completion": "it is on its way"},
        {"prompt": "how do I pay", "completion": "by card"},
    ]
    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == rows
    opening = tok("<bos> <user>", False)["input_ids"]
    first, second = model.calls
    # The user turn is sampled where the template opens one, and stops at its end of turn.
    assert [list(r) for r in first["ids"]] == [opening, opening]
    assert first["eos_token_id"][0] == tok("<end>", False)["input_ids"][0]
    assert first["max_new_tokens"] == 4 and second["max_new_tokens"] == 6
    assert first["do_sample"] is True and first["top_k"] == 64
    # The reply is written to the user turn rendered with the generation prompt.
    rendered = tok("<bos> <user> where is my card <end> <model>", False)["input_ids"]
    assert list(second["ids"][0][-len(rendered) :]) == rendered


def test_prompts_of_different_lengths_are_padded_on_the_left(gptq_script_module, tmp_path):  # noqa: F811
    tok = TemplateTokenizer()
    model = ScriptedModel(tok, ["a", "b c d e", "x", "y"])
    gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 2, str(tmp_path / "g.jsonl"))
    reply = model.calls[1]
    assert reply["mask"][0][0] == 0 and reply["mask"][1][0] == 1
    assert reply["ids"][0][0] == TemplateTokenizer.pad_token_id


def test_empty_turns_and_empty_replies_are_dropped(gptq_script_module, tmp_path):  # noqa: F811
    tok = TemplateTokenizer()
    model = ScriptedModel(tok, ["", "how do I pay", ""])
    rows = gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 2, str(tmp_path / "g"))
    assert rows == []


def test_a_template_that_does_not_show_the_user_turn_once_is_refused(gptq_script_module, tmp_path):  # noqa: F811
    class NoTurn(TemplateTokenizer):
        def apply_chat_template(self, messages, **_):
            return "<bos>"

    with pytest.raises(ValueError, match="exactly once"):
        gptq_script_module.generated_rows(
            NoTurn(), ScriptedModel(NoTurn(), []), FakeTorch, GEN, 2, str(tmp_path / "g")
        )


# ---------------------------------------------------------------------------
# Gemma 3's builder path: GPTQ, the readback, the bundle check, and every way back to rounding
# ---------------------------------------------------------------------------

I4 = "dynamic_wi4b32_afp32"
GPTQ_REPORT = {
    "method": "gptq",
    "rows": 256,
    "tokens": 9000,
    "layers_gptq": 126,
    "layers_rounded": [],
    "on_grid": ["model.layers.0.self_attn.q_proj.weight"],
    "tied_table": "model.embed_tokens.weight",
    "head": {"name": "lm_head", "tied": True, "untied": False},
}


class GptqBaseEnv(BaseEnv):
    """`BaseEnv` that also fetches a snapshot, runs the GPTQ step and the comparison.

    Every `base.py` spec is kept in order (`base_specs`); `base_fails_with_readback` makes the
    converter refuse the readback rules; `gptq_report` is what the step reports, and
    `compare_report` what the comparison does.
    """

    def __init__(self, tmp_path: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self.snapshot = tmp_path / "hub" / "snapshots" / "c0ffee"
        self.snapshot.mkdir(parents=True)
        self.base_specs: list[dict] = []
        self.base_fails_with_readback = False
        self.base_times_out_with_readback = False
        self.base_always_fails = False
        self.fetch_fails = False
        self.gptq_report: dict = dict(GPTQ_REPORT)
        self.compare_report: dict = {
            "shipped": 90,
            "equal": 90,
            "written_matched": 126,
            "fused": [{"tensor": "qkv", "weights": ["q", "k", "v"]}],
            "unmatched": [],
            "absent": [],
            "tied": {"key": "model.embed_tokens.weight", "equal": True, "detail": "ok"},
            "lookup_tables": [{"tensor": "t", "type": 17, "block": 32, "shares_projection": True}],
        }
        self.gptq_spec: dict = {}
        self.checkpoint_seen_by_base: list[bool] = []
        self.gptq_raises: BaseException | None = None
        # The script names a refusal of the readback (`BASE_REFUSED_MARKER`).
        self.readback_stderr = (
            "litetune-base-refused: the readback rules refused the model: "
            "ValueError: readback refused a weight"
        )
        self.readback_returncode = 1
        # The time limit each GPTQ step and each comparison was given, in order.
        self.limits: dict[str, list] = {"litetune_gptq.py": [], "litetune_int4_compare.py": []}

    def run(self, argv, timeout=None, env=None):
        script = Path(argv[1]).name
        if script == "resolve.py":
            self.calls.append(script)
            if self.fetch_fails:
                return subprocess.CompletedProcess(argv, 1, "", "404 not found")
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({"path": str(self.snapshot)}) + "\n", ""
            )
        if script in self.limits:
            self.limits[script].append(timeout)
        if script == "litetune_gptq.py":
            self.calls.append(script)
            self.gptq_spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            if self.gptq_raises is not None:
                raise self.gptq_raises
            if self.gptq_report.get("method") == "gptq":
                out = Path(self.gptq_spec["out"])
                out.mkdir(parents=True)
                (out / "config.json").write_text("{}", encoding="utf-8")
            Path(argv[3]).write_text(json.dumps(self.gptq_report), encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if script == "litetune_int4_compare.py":
            self.calls.append(script)
            Path(argv[3]).write_text(json.dumps(self.compare_report), encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if script == "base.py":
            spec = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
            self.base_specs.append(spec)
            self.checkpoint_seen_by_base.append(Path(spec["checkpoint"]).is_dir())
            if spec.get("readback") and self.base_times_out_with_readback:
                self.calls.append(script)
                # The script moves the bundle into place before it writes its result.
                Path(spec["output"]).write_bytes(b"a bundle with no result")
                raise subprocess.TimeoutExpired(argv, timeout or 0)
            if self.base_always_fails or (spec.get("readback") and self.base_fails_with_readback):
                self.calls.append(script)
                Path(spec["output"]).write_bytes(b"a bundle with no result")
                code = self.readback_returncode
                return subprocess.CompletedProcess(argv, code, "", self.readback_stderr)
        return super().run(argv, timeout, env)


def gptq_export(
    tmp_path,
    env,
    *,
    model=MODEL,
    rank=4,
    recipe=I4,
    calibration_data=None,
    revision=None,
    gptq_timeout_s=None,
):
    request = LoraBaseRequest(
        model=model,
        output_dir=tmp_path / "bases",
        recipe=recipe,
        rank=rank,
        revision=revision,
        mlp=False,
        env=env,
        auto_provision=False,
        calibration_data=calibration_data,
        gptq_timeout_s=gptq_timeout_s,
    )
    return export_lora_base(request)


def record_of(result) -> dict:
    return json.loads(result.artifact.with_suffix(".json").read_text(encoding="utf-8"))


def test_an_int4_base_from_the_hub_is_gptq_on_rows_it_writes_itself(tmp_path):
    env = GptqBaseEnv(tmp_path)

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.calls == [
        "resolve.py",
        "litetune_gptq.py",
        "base.py",
        "litetune_int4_compare.py",
        "repack.py",
        "section.py",
        "read.py",
    ]
    # GPTQ ran on the snapshot at the revision fetched, kept the head tied, wrote its own rows.
    assert env.gptq_spec["model"] == str(env.snapshot)
    assert env.gptq_spec["keep_tied_head"] is True and env.gptq_spec["untie_head"] is False
    assert env.gptq_spec["data"] is None and env.gptq_spec["generate"] is not None
    # The converter exported GPTQ's checkpoint and quantised it by the readback rules.
    (spec,) = env.base_specs
    assert spec["checkpoint"] == env.gptq_spec["out"] and env.checkpoint_seen_by_base == [True]
    assert spec["readback"] == str(readback_recipe(I4))
    record = record_of(result)
    assert record["int4"]["method"] == "gptq"
    assert record["int4"]["calibration"]["origin"] == int4_gptq.SELF_GENERATED
    assert record["int4"]["bundle_check"]["passed"] is True
    assert record["base_model_revision"] == "c0ffee"
    assert result.payload is not None and result.payload["base_model_revision"] == "c0ffee"
    # The float copy GPTQ wrote is gone once the base is in place.
    assert not Path(env.gptq_spec["out"]).exists()


def test_rows_named_by_the_caller_calibrate_the_base(tmp_path):
    env = GptqBaseEnv(tmp_path)
    union = tmp_path / "union.jsonl"
    union.write_text('{"prompt": "p", "completion": "c"}\n', encoding="utf-8")

    result = gptq_export(tmp_path, env, calibration_data=union)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.gptq_spec["data"] == str(union.absolute()) and env.gptq_spec["generate"] is None
    assert record_of(result)["int4"]["calibration"]["origin"] == int4_gptq.FROM_FLAG


def test_a_merged_twin_calibrates_on_the_split_tune_recorded(tmp_path):
    env = GptqBaseEnv(tmp_path)
    checkpoint = tune_output(tmp_path)
    split = tmp_path / "train.jsonl"
    split.write_text('{"prompt": "p", "completion": "c"}\n', encoding="utf-8")
    (checkpoint.parent / "tune.json").write_text(
        json.dumps({"request": {"model_dir": str(checkpoint), "data": str(split)}}),
        encoding="utf-8",
    )

    result = gptq_export(tmp_path, env, model=str(checkpoint), rank=0)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "resolve.py" not in env.calls
    assert env.gptq_spec["model"] == str(checkpoint) and env.gptq_spec["data"] == str(split)
    assert record_of(result)["int4"]["calibration"]["origin"] == int4_gptq.FROM_TUNE


def test_a_bundle_without_gptq_s_weights_is_failed_and_not_kept(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.compare_report = {
        "shipped": 90,
        "equal": 89,
        "absent": [],
        "unmatched": [{"tensor": "qkv", "closest": "q", "max_abs_diff": 0.1}],
    }

    result = gptq_export(tmp_path, env)

    outcome, detail = next(
        (c.outcome, c.detail) for c in result.checks.checks if c.outcome is Outcome.FAILED
    )
    assert outcome is Outcome.FAILED and "does not hold the int4 weights GPTQ wrote" in detail
    assert result.artifact is None
    assert not list((tmp_path / "bases" / I4).glob("*.litertlm"))
    assert not Path(env.gptq_spec["out"]).exists()


def test_a_refused_readback_is_exported_again_rounded_and_said(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.base_fails_with_readback = True

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    first, again = env.base_specs
    assert first["readback"] is not None and again["readback"] is None
    assert again["checkpoint"] == MODEL and "litetune_int4_compare.py" not in env.calls
    int4 = record_of(result)["int4"]
    assert int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert "exported again rounded to nearest" in int4["reason"]
    assert int4["gptq_attempt"]["method"] == "gptq"


@pytest.mark.parametrize(
    "code, stderr",
    [
        (1, "Traceback\nRuntimeError: DefaultCPUAllocator: can't allocate memory"),
        (-9, ""),  # the out-of-memory killer: no words at all
    ],
)
def test_an_export_of_gptq_weights_killed_or_out_of_memory_is_not_repeated_rounded(
    tmp_path, code, stderr
):
    env = GptqBaseEnv(tmp_path)
    env.base_fails_with_readback = True
    env.readback_returncode, env.readback_stderr = code, stderr

    result = gptq_export(tmp_path, env)

    (only,) = env.base_specs
    assert only["readback"] is not None
    assert result.checks.outcome is Outcome.UNCHECKED, result.checks.as_dict()
    assert result.artifact is None
    assert not any("rounded to nearest, not computed" in t for t in result.limitations)


def test_a_gptq_step_that_declines_leaves_the_base_rounded_with_its_reason(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.gptq_report = {"method": "round_to_nearest", "reason": "the rows did not render"}

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    (spec,) = env.base_specs
    assert spec["readback"] is None and spec["checkpoint"] == MODEL
    int4 = record_of(result)["int4"]
    assert int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert int4["reason"] == "the rows did not render"
    (exported,) = [c for c in result.checks.checks if c.name == EXPORT_CHECK]
    assert exported.caveat == int4_gptq.rounded_caveat("the rows did not render")


def test_the_lora_summary_says_a_rounded_base_with_a_caveat(monkeypatch, tmp_path, capsys):
    from litetune import cli
    from litetune.checks import Check, CheckSet
    from litetune.lora_export import LoraBaseResult

    def fake(request, events=None):
        checks = CheckSet(name="lora-base")
        checks.add(Check(EXPORT_CHECK, Outcome.PASSED, "b.litertlm", caveat="int4 rounded"))
        return LoraBaseResult(request=request, checks=checks)

    monkeypatch.setattr(cli, "export_lora_base", fake)
    cli.main(
        [
            "convert",
            "litertlm",
            "--model",
            MODEL,
            "--output-dir",
            str(tmp_path / "out"),
            "--lora-slots",
            "16",
            "--recipe",
            I4,
        ]
    )
    out = capsys.readouterr().out
    assert f"    ! {EXPORT_CHECK} — int4 rounded" in out


def unfinished_base(result, env) -> dict:
    """No base was exported, neither GPTQ's nor one rounded to nearest in its place, and the
    run could not check rather than passed."""
    assert not env.base_specs and "base.py" not in env.calls
    assert result.artifact is None
    assert result.checks.outcome is Outcome.UNCHECKED, result.checks.as_dict()
    check = result.checks.checks[-1]
    assert check.name == EXPORT_CHECK and check.detail.startswith("GPTQ did not finish: ")
    assert not any("rounded to nearest, not computed" in t for t in result.limitations)
    int4 = check.observed["int4"]
    assert int4["method"] == int4_gptq.GPTQ_UNFINISHED
    return int4


def test_a_snapshot_that_cannot_be_fetched_for_gptq_exports_no_base(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.fetch_fails = True

    result = gptq_export(tmp_path, env)

    assert "litetune_gptq.py" not in env.calls
    assert "could not be fetched" in unfinished_base(result, env)["reason"]


@pytest.mark.parametrize("given", [None, 900])
def test_an_int4_base_gptq_step_and_check_have_the_limit_given_and_none_without(tmp_path, given):
    env = GptqBaseEnv(tmp_path)

    result = gptq_export(tmp_path, env, gptq_timeout_s=given)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.limits == {"litetune_gptq.py": [given], "litetune_int4_compare.py": [given]}


def test_an_int4_base_shows_the_gptq_steps_progress(tmp_path):
    import io

    from litetune.events import EventStream

    env = GptqBaseEnv(tmp_path)
    seen: list = []
    stream = EventStream(io.StringIO(), echo_json=False)
    stream.subscribe(seen.append)
    request = LoraBaseRequest(
        model=MODEL,
        output_dir=tmp_path / "bases",
        recipe=I4,
        rank=4,
        mlp=False,
        env=env,
        auto_provision=False,
    )

    export_lora_base(request, events=stream)

    assert Path(env.gptq_spec["progress_out"]).name == "progress.jsonl"
    assert any(
        e.data.get("message")
        == "int4: GPTQ computes the weights on the CPU, layer by layer (no time limit)"
        for e in seen
    )


def test_an_int4_base_gptq_step_out_of_the_time_given_exports_no_base(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.gptq_raises = subprocess.TimeoutExpired(["python"], 900)

    result = gptq_export(tmp_path, env, gptq_timeout_s=900)

    assert env.limits["litetune_gptq.py"] == [900]
    assert unfinished_base(result, env)["reason"] == (
        "the GPTQ step did not finish within --timeout-s (900 s); without --timeout-s it runs "
        "to completion"
    )


@pytest.mark.parametrize("recipe", ["none", "dynamic_wi8_afp32"])
def test_other_recipes_run_no_gptq_and_record_none(tmp_path, recipe):
    env = GptqBaseEnv(tmp_path)

    result = gptq_export(tmp_path, env, recipe=recipe)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert env.calls[0] == "base.py" and "litetune_gptq.py" not in env.calls
    assert env.base_specs[0]["readback"] is None
    assert "int4" not in record_of(result)


def test_the_check_names_the_export_once(tmp_path):
    env = GptqBaseEnv(tmp_path)
    result = gptq_export(tmp_path, env)
    assert [c.name for c in result.checks.checks].count(EXPORT_CHECK) == 1


# ---------------------------------------------------------------------------
# Every other family: `convert`'s own GPTQ inside the export_hf plan
# ---------------------------------------------------------------------------


def hf_export(
    tmp_path, monkeypatch, *, recipe=I4, calibration_data=None, int4=None, gptq_timeout_s=None
):
    fake = FakeRunExport(int4=int4)
    monkeypatch.setattr(export, "run_export", fake)
    env = HfEnv(snapshot_dir(tmp_path), [decoder_section(4), embedder_section()])
    request = LoraBaseRequest(
        model=QWEN,
        output_dir=tmp_path / "bases",
        recipe=recipe,
        rank=4,
        mlp=False,
        env=env,
        auto_provision=False,
        calibration_data=calibration_data,
        gptq_timeout_s=gptq_timeout_s,
    )
    return export_lora_base(request), fake


def test_an_export_hf_base_rounded_to_nearest_passes_with_a_caveat(tmp_path, monkeypatch):
    rounded = {"method": int4_gptq.ROUND_TO_NEAREST, "reason": "no stack of decoder layers"}
    result, _ = hf_export(tmp_path, monkeypatch, int4=rounded)
    (exported,) = [
        c for c in result.checks.checks if c.name == EXPORT_CHECK and c.outcome is Outcome.PASSED
    ]
    assert exported.caveat == int4_gptq.rounded_caveat("no stack of decoder layers")
    assert exported.as_dict()["caveat"] == exported.caveat


@pytest.mark.parametrize("given", [None, 900])
def test_the_export_hf_plan_carries_the_gptq_time_limit(tmp_path, monkeypatch, given):
    _, fake = hf_export(tmp_path, monkeypatch, gptq_timeout_s=given)
    (plan,) = fake.plans
    assert plan.gptq_timeout_s == given


def test_the_export_hf_plan_asks_for_gptq_with_the_model_s_own_rows_by_default(
    tmp_path, monkeypatch
):
    made = {"method": "gptq", "calibration": {"origin": int4_gptq.SELF_GENERATED}}
    result, fake = hf_export(tmp_path, monkeypatch, int4=made)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    (plan,) = fake.plans
    assert plan.gptq is True and plan.self_calibration is True and plan.calibration_data is None
    # A base calibrates on rows it writes, not on `convert`'s general text.
    assert plan.general_calibration is False
    assert record_of(result)["int4"] == made


def test_the_export_hf_plan_carries_the_rows_named(tmp_path, monkeypatch):
    union = tmp_path / "union.jsonl"
    _, fake = hf_export(tmp_path, monkeypatch, calibration_data=union)
    (plan,) = fake.plans
    assert plan.calibration_data == union


def test_a_plan_with_self_calibration_calibrates_an_untuned_snapshot_on_its_own_rows(tmp_path):
    plan = export.ExportRequest(
        model=str(snapshot_dir(tmp_path)),
        output_dir=tmp_path / "out",
        recipes=(I4,),
        gptq=True,
        self_calibration=True,
    )
    source = int4_gptq.calibration_source(
        plan.model, plan.calibration_data, self_generated=plan.self_calibration
    )
    assert source.origin == int4_gptq.SELF_GENERATED


def test_convert_s_own_plan_does_not_write_rows_of_its_own():
    assert export.ExportRequest.__dataclass_fields__["self_calibration"].default is False


def test_a_base_of_another_recipe_records_no_int4(tmp_path, monkeypatch):
    result, _ = hf_export(tmp_path, monkeypatch, recipe="none")
    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "int4" not in record_of(result)


# ---------------------------------------------------------------------------
# The command line: --calibration-data reaches a base, and nothing else on the LoRA path
# ---------------------------------------------------------------------------


def lora_convert(monkeypatch, tmp_path, *extra: str) -> tuple[int, list]:
    from litetune import cli
    from litetune.checks import CheckSet
    from litetune.lora_export import LoraBaseResult

    seen: list = []

    def fake(request, events=None):
        seen.append(request)
        return LoraBaseResult(request=request, checks=CheckSet(name="lora-base"))

    monkeypatch.setattr(cli, "export_lora_base", fake)
    code = cli.main(
        ["convert", "litertlm", "--model", MODEL, "--output-dir", str(tmp_path / "out"), *extra]
    )
    return code, seen


def test_calibration_data_reaches_an_int4_base(monkeypatch, tmp_path):
    rows = tmp_path / "union.jsonl"
    code, seen = lora_convert(
        monkeypatch, tmp_path, "--lora-slots", "16", "--recipe", I4, "--calibration-data", str(rows)
    )
    # An empty check set is could_not_check (4): what matters is the request.
    assert code == 4 and [r.calibration_data for r in seen] == [rows]


def test_without_calibration_data_a_base_gets_none(monkeypatch, tmp_path):
    code, seen = lora_convert(monkeypatch, tmp_path, "--lora-slots", "16", "--recipe", I4)
    assert code == 4 and seen[0].calibration_data is None


def test_a_base_s_gptq_step_has_the_time_limit_given_and_none_without(monkeypatch, tmp_path):
    _, seen = lora_convert(monkeypatch, tmp_path, "--lora-slots", "16", "--recipe", I4)
    assert seen[0].gptq_timeout_s is None and seen[0].timeout_s == export.HUB_EXPORT_TIMEOUT_S
    _, seen = lora_convert(
        monkeypatch, tmp_path, "--lora-slots", "16", "--recipe", I4, "--timeout-s", "900"
    )
    assert seen[0].gptq_timeout_s == 900 and seen[0].timeout_s == 900


def test_calibration_data_for_bases_of_no_int4_recipe_is_refused(monkeypatch, tmp_path, capsys):
    code, seen = lora_convert(
        monkeypatch,
        tmp_path,
        "--lora-slots",
        "16",
        "--recipe",
        "dynamic_wi8_afp32",
        "--calibration-data",
        str(tmp_path / "rows.jsonl"),
    )
    assert code != 0 and seen == []
    assert "--calibration-data is read by the int4 block-32 recipe" in capsys.readouterr().err


def test_a_slotted_base_gets_its_own_floor_and_more_for_large_weights(monkeypatch, tmp_path):
    from litetune import cli

    for by_weights, wanted in ((1800, 3600), (4920, 4920)):
        monkeypatch.setattr(cli, "default_export_timeout_s", lambda model, s=by_weights: s)
        _, seen = lora_convert(monkeypatch, tmp_path, "--lora-slots", "16", "--recipe", I4)
        assert [r.timeout_s for r in seen] == [wanted]


def test_calibration_data_with_for_base_is_refused(monkeypatch, tmp_path, capsys):
    code, seen = lora_convert(
        monkeypatch,
        tmp_path,
        "--for-base",
        str(tmp_path / "base.litertlm"),
        "--calibration-data",
        str(tmp_path / "rows.jsonl"),
    )
    assert code != 0 and seen == []
    assert "--calibration-data" in capsys.readouterr().err


def test_the_turn_ends_at_the_first_token_of_the_closing_that_is_not_whitespace(
    gptq_script_module,  # noqa: F811
    tmp_path,
):
    class NewlineFirst(TemplateTokenizer):
        """Closes a user turn with a newline token before its end-of-turn marker."""

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_):
            text = "<bos>" + "".join(f" <user> {m['content']} NL <end>" for m in messages)
            return text + (" <model>" if add_generation_prompt else "")

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return super().decode(ids).replace("NL", "\n")

    tok = NewlineFirst()
    model = ScriptedModel(tok, ["hi", "hello"])
    gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 1, str(tmp_path / "g"))
    assert model.calls[0]["eos_token_id"][0] == tok("<end>", False)["input_ids"][0]


def test_a_base_that_carries_its_encoders_gets_gptq_and_its_encoder_sections_read(
    tmp_path, monkeypatch
):
    import hashlib

    from litetune import llm_images

    fake = FakeRunExport(vision=carried_vision(), audio=carried_audio())
    monkeypatch.setattr(export, "run_export", fake)
    monkeypatch.setattr(
        llm_images, "TEMPLATE_SHA256", hashlib.sha256(b"{{ messages }}").hexdigest()
    )
    snap = snapshot_dir(tmp_path, "google--gemma-4-E2B-it", GEMMA4_REVISION, GEMMA4_CONFIG)
    sections = [decoder_section(4, geometry=GEMMA4_GEOMETRY), embedder_section()]
    request = LoraBaseRequest(
        model=GEMMA4,
        output_dir=tmp_path / "bases",
        recipe=I4,
        rank=4,
        mlp=False,
        env=HfEnv(snap, sections),
        vision_env=VisionEnv(snap, sections),
        auto_provision=False,
    )

    result = export_lora_base(request)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    (plan,) = fake.plans
    # GPTQ for the language model; the encoders, which the exporter quantizes itself, have their
    # sections read by the check, decided in one place for convert and LoRA bases alike
    # (`ExportRequest.exports_encoders`).
    assert plan.gptq is True and plan.exports_encoders is True


# ---------------------------------------------------------------------------
# Review round 1: what the builder path says when it rounds, and every way it can
# ---------------------------------------------------------------------------


def gptq_out(env: GptqBaseEnv) -> Path:
    return Path(env.gptq_spec["out"])


def test_a_refused_readback_says_the_converter_s_words_and_cleans_up(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.base_fails_with_readback = True

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    _, again = env.base_specs
    assert again["revision"] == "c0ffee"
    reason = record_of(result)["int4"]["reason"]
    assert "ValueError: readback refused a weight" in reason
    assert any("rounded to nearest, not computed by GPTQ" in t for t in result.limitations)
    assert not gptq_out(env).exists()


def test_a_readback_that_runs_out_of_time_is_not_exported_again(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.base_times_out_with_readback = True

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.UNCHECKED
    assert len(env.base_specs) == 1
    (check,) = [c for c in result.checks.checks if c.name == EXPORT_CHECK]
    assert check.observed["int4"]["method"] == "gptq"
    assert result.artifact is None and not gptq_out(env).exists()


def test_when_the_rounded_export_fails_too_the_failure_carries_the_gptq_attempt(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.base_always_fails = True

    result = gptq_export(tmp_path, env)

    assert result.checks.outcome is Outcome.FAILED and result.artifact is None
    (check,) = [c for c in result.checks.checks if c.name == EXPORT_CHECK]
    int4 = check.observed["int4"]
    assert int4["method"] == int4_gptq.ROUND_TO_NEAREST
    assert int4["gptq_attempt"]["method"] == "gptq"
    assert not gptq_out(env).exists()


def test_a_merged_twin_whose_readback_is_refused_is_exported_again_from_its_checkpoint(
    tmp_path,
):
    env = GptqBaseEnv(tmp_path)
    env.base_fails_with_readback = True
    checkpoint = tune_output(tmp_path)

    result = gptq_export(tmp_path, env, model=str(checkpoint), rank=0)

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    _, again = env.base_specs
    assert again["checkpoint"] == str(checkpoint) and again["readback"] is None


def test_a_revision_asked_for_wins_over_the_snapshot_s_name(tmp_path):
    env = GptqBaseEnv(tmp_path)

    result = gptq_export(tmp_path, env, revision="abc123")

    assert result.checks.outcome is Outcome.PASSED, result.checks.as_dict()
    assert record_of(result)["base_model_revision"] == "abc123"


def test_a_declined_gptq_step_is_said_in_the_limitations(tmp_path):
    env = GptqBaseEnv(tmp_path)
    env.gptq_report = {"method": "round_to_nearest", "reason": "the rows did not render"}

    result = gptq_export(tmp_path, env)

    assert any("the rows did not render" in t for t in result.limitations)


def test_a_gptq_base_says_nothing_about_rounding(tmp_path):
    env = GptqBaseEnv(tmp_path)
    result = gptq_export(tmp_path, env)
    assert not any("rounded to nearest" in t for t in result.limitations)


def test_a_base_and_its_twin_keep_reports_of_their_own(tmp_path):
    env = GptqBaseEnv(tmp_path)
    gptq_export(tmp_path, env)
    base_work = Path(env.gptq_spec["out"]).parent
    env2 = GptqBaseEnv(tmp_path / "second")
    gptq_export(tmp_path, env2, model=str(tune_output(tmp_path)), rank=0)
    twin_work = Path(env2.gptq_spec["out"]).parent
    assert base_work != twin_work and base_work.parent == twin_work.parent


def test_the_recorded_prompt_mode_renders_a_twin_s_calibration_rows(tmp_path):
    env = GptqBaseEnv(tmp_path)
    checkpoint = tune_output(tmp_path)
    record = json.loads((checkpoint / "litetune.json").read_text(encoding="utf-8"))
    record["prompt_mode"] = "prerendered"
    (checkpoint / "litetune.json").write_text(json.dumps(record), encoding="utf-8")

    gptq_export(tmp_path, env, model=str(checkpoint), rank=0)

    assert env.gptq_spec["rendering"] == int4_gptq.rendering_of(str(checkpoint), "prerendered")


def test_a_comparison_report_that_cannot_be_read_fails_the_bundle(tmp_path):
    class Env:
        name = "export"

        def run(self, args, timeout=0, env=None):
            Path(args[3]).write_text("[1, 2]", encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")

    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ, checkpoint=tmp_path / "ck", report={"on_grid": []}
    )
    held = int4_gptq.check_bundle(Env(), tmp_path / "b", weights, tmp_path / "w", timeout=5)
    assert not held.passed and "could not be read" in held.detail


def test_the_record_carries_how_many_rows_the_model_wrote():
    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ, report={"generated": {"asked": 256, "kept": 253}}
    )
    assert weights.as_dict()["generated"] == {"asked": 256, "kept": 253}


# ---------------------------------------------------------------------------
# The export_hf plan's own GPTQ step reads the self-calibration it is given
# ---------------------------------------------------------------------------


def test_the_plan_s_gptq_step_writes_its_own_rows_for_an_untuned_snapshot(tmp_path):
    env = SpecEnv()
    plan = export.ExportRequest(
        model=str(snapshot_dir(tmp_path)),
        output_dir=tmp_path / "out",
        recipes=(I4,),
        gptq=True,
        self_calibration=True,
        general_calibration=False,
        env=env,
    )
    plan.int4_weights()
    assert env.spec["data"] is None and env.spec["generate"] is not None


def test_convert_s_plan_calibrates_an_untuned_snapshot_on_general_text(tmp_path):
    env = SpecEnv()
    plan = export.ExportRequest(
        model=str(snapshot_dir(tmp_path)),
        output_dir=tmp_path / "out",
        recipes=(I4,),
        gptq=True,
        self_calibration=True,
        env=env,
    )
    plan.int4_weights()
    assert env.spec["data"] == str(general_text.rows_path())


def test_the_gptq_reports_outlive_the_export_s_working_directory(tmp_path):
    from litetune.lora_export import _keep_int4_reports

    made = tmp_path / "work" / "export" / int4_gptq.WORK_DIR_NAME
    made.mkdir(parents=True)
    (made / "gptq.json").write_text("{}", encoding="utf-8")
    (made / "generated.jsonl").write_text("{}\n", encoding="utf-8")
    (made / "litetune_gptq.py").write_text("", encoding="utf-8")
    int4 = {
        "report": str(made / "gptq.json"),
        "generated": {"file": str(made / "generated.jsonl")},
        "method": "gptq",
    }
    root = tmp_path / "bases"
    earlier = root / int4_gptq.WORK_DIR_NAME / "none" / "Qwen3-0.6B.lora4"
    earlier.mkdir(parents=True)
    (earlier / "gptq.json").write_text("an earlier run's", encoding="utf-8")
    made_dirs: list[Path] = []

    def keep_in() -> Path:
        made_dirs.append(
            owned.fresh_dir(root, f"{int4_gptq.WORK_DIR_NAME}/none", "Qwen3-0.6B.lora4.")
        )
        return made_dirs[-1]

    out = _keep_int4_reports(int4, made, keep_in)
    (kept,) = made_dirs
    assert out["report"] == str(kept / "gptq.json")
    assert out["generated"]["file"] == str(kept / "generated.jsonl")
    assert sorted(p.name for p in kept.iterdir()) == ["generated.jsonl", "gptq.json"]
    # Audit 2: an earlier folder at the name was removed whole; now it is left.
    assert (earlier / "gptq.json").read_text(encoding="utf-8") == "an earlier run's"


def test_a_base_with_encoders_calibrates_on_the_rows_it_was_given(tmp_path, monkeypatch):
    import hashlib

    from litetune import llm_images

    fake = FakeRunExport(vision=carried_vision(), audio=carried_audio())
    monkeypatch.setattr(export, "run_export", fake)
    monkeypatch.setattr(
        llm_images, "TEMPLATE_SHA256", hashlib.sha256(b"{{ messages }}").hexdigest()
    )
    snap = snapshot_dir(tmp_path, "google--gemma-4-E2B-it", GEMMA4_REVISION, GEMMA4_CONFIG)
    sections = [decoder_section(4, geometry=GEMMA4_GEOMETRY), embedder_section()]
    rows = tmp_path / "rows.jsonl"
    request = LoraBaseRequest(
        model=GEMMA4,
        output_dir=tmp_path / "bases",
        recipe=I4,
        rank=4,
        mlp=False,
        env=HfEnv(snap, sections),
        vision_env=VisionEnv(snap, sections),
        auto_provision=False,
        calibration_data=rows,
    )
    export_lora_base(request)
    (plan,) = fake.plans
    assert plan.gptq is True and plan.calibration_data == rows


# ---------------------------------------------------------------------------
# BASE_SCRIPT's readback rules, with stand-ins for ai-edge-quantizer
# ---------------------------------------------------------------------------


def readback_function(monkeypatch, ops):
    """`BASE_SCRIPT.readback` alone, with ai-edge-quantizer stood in for by `ops`: a list of
    (op name, weight buffer, scope) in one subgraph. Returns (readback, recorded rules)."""
    import ast
    import sys
    import types
    from types import SimpleNamespace as NS

    from litetune.lora_export import BASE_SCRIPT

    tree = ast.parse(BASE_SCRIPT)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "readback")
    scope: dict = {"json": json, "Path": Path}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "BASE_SCRIPT", "exec"), scope)

    names = sorted({name for name, _, _ in ops})
    codes = {i: n for i, n in enumerate(names)}
    tensors, operators = [], []
    for name, buffer, op_scope in ops:
        tensors.append(NS(buffer=buffer))
        operators.append(
            NS(opcodeIndex=names.index(name), inputs=[-1, len(tensors) - 1], scope=op_scope)
        )
    model = NS(
        subgraphs=[NS(operators=operators, tensors=tensors)],
        operatorCodes=[NS(builtinCode=i) for i in range(len(names))],
    )
    seen: dict = {}

    class Quantizer:
        def __init__(self, path):
            seen["path"] = path

        def load_quantization_recipe(self, rules):
            seen["rules"] = rules

        def quantize(self):
            return self

        def export_model(self, out, overwrite=False):
            seen["out"] = out

    tfu = types.ModuleType("tfl_flatbuffer_utils")
    tfu.TFL_OP_CODE_TO_NAME = codes
    tfu.read_model = lambda path: model
    tfu.get_op_scope = lambda op, tensors: op.scope
    quantizer = types.ModuleType("quantizer")
    quantizer.Quantizer = Quantizer
    utils = types.ModuleType("utils")
    utils.tfl_flatbuffer_utils = tfu
    pkg = types.ModuleType("litert_quantizer")
    pkg.quantizer = quantizer
    pkg.utils = utils
    for name, module in {
        "litert_quantizer": pkg,
        "litert_quantizer.quantizer": quantizer,
        "litert_quantizer.utils": utils,
        "litert_quantizer.utils.tfl_flatbuffer_utils": tfu,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return scope["readback"], seen


def test_readback_rounds_only_the_projection_that_shares_the_embedding_table(tmp_path, monkeypatch):
    readback, seen = readback_function(
        monkeypatch,
        [
            ("FULLY_CONNECTED", 1, "layer0/q;"),
            ("EMBEDDING_LOOKUP", 7, "embed;"),
            ("FULLY_CONNECTED", 7, "decode_logits.output"),
        ],
    )
    out, scopes = readback("model.tflite", readback_recipe(I4), tmp_path)

    assert scopes == ["decode_logits.output"] and out == str(tmp_path / "model_readback.tflite")
    rules = seen["rules"]
    base = json.loads(readback_recipe(I4).read_text(encoding="utf-8"))
    assert rules[: len(base)] == base
    (extra,) = rules[len(base) :]
    star = next(r for r in base if r["operation"] == "*")
    assert extra["operation"] == "FULLY_CONNECTED"
    assert extra["algorithm_key"] == star["algorithm_key"]
    assert extra["op_config"] == star["op_config"]
    import re

    assert re.search(extra["regex"], "decode_logits.output")
    assert not re.search(extra["regex"], "decode_logitsXoutput")
    assert not re.search(extra["regex"], "x decode_logits.output")


def test_readback_without_a_shared_table_adds_no_rule(tmp_path, monkeypatch):
    readback, seen = readback_function(
        monkeypatch,
        [("FULLY_CONNECTED", 1, "a;"), ("EMBEDDING_LOOKUP", 7, "embed;")],
    )
    _, scopes = readback("model.tflite", readback_recipe(I4), tmp_path)
    assert scopes == []
    assert seen["rules"] == json.loads(readback_recipe(I4).read_text(encoding="utf-8"))


def test_the_readback_rules_have_exactly_one_rule_for_every_op():
    rules = json.loads(readback_recipe(I4).read_text(encoding="utf-8"))
    assert [r["operation"] for r in rules].count("*") == 1


# ---------------------------------------------------------------------------
# generated_rows: more rows than a batch, and the tokenizer's corners
# ---------------------------------------------------------------------------


def test_rows_beyond_one_batch_are_written_in_chunks(gptq_script_module, tmp_path):  # noqa: F811
    tok = TemplateTokenizer()
    model = ScriptedModel(tok, ["a", "b c", "d", "x", "y", "z"])
    rows = gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 3, str(tmp_path / "g"))
    assert rows == [
        {"prompt": "a", "completion": "x"},
        {"prompt": "b c", "completion": "y"},
        {"prompt": "d", "completion": "z"},
    ]
    assert [len(c["ids"]) for c in model.calls] == [2, 1, 2, 1]


def test_without_a_pad_token_the_end_of_text_pads(gptq_script_module, tmp_path):  # noqa: F811
    class NoPad(TemplateTokenizer):
        pad_token_id = None

    tok = NoPad()
    model = ScriptedModel(tok, ["a", "b c d", "x", "y"])
    gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 2, str(tmp_path / "g"))
    reply = model.calls[1]
    assert reply["pad_token_id"] == tok.eos_token_id
    assert reply["ids"][0][0] == tok.eos_token_id


def test_an_end_of_text_given_as_a_list_is_a_stop_too(gptq_script_module, tmp_path):  # noqa: F811
    class TwoEnds(TemplateTokenizer):
        eos_token_id = [2, 9]

    tok = TwoEnds()
    model = ScriptedModel(tok, ["a", "x"])
    gptq_script_module.generated_rows(tok, model, FakeTorch, GEN, 1, str(tmp_path / "g"))
    assert model.calls[0]["eos_token_id"][1:] == [2, 9]


def test_no_end_of_turn_and_no_end_of_text_is_refused(gptq_script_module, tmp_path):  # noqa: F811
    class NoEnds(TemplateTokenizer):
        eos_token_id = None

        def apply_chat_template(self, messages, **_):
            return "<bos> <user> " + messages[0]["content"]

    tok = NoEnds()
    with pytest.raises(ValueError, match="neither"):
        gptq_script_module.generated_rows(
            tok, ScriptedModel(tok, []), FakeTorch, GEN, 1, str(tmp_path / "g")
        )


# ---------------------------------------------------------------------------
# The command line, review round 1
# ---------------------------------------------------------------------------


def test_calibration_data_with_one_int4_recipe_among_several_reaches_every_base(
    monkeypatch, tmp_path
):
    rows = tmp_path / "rows.jsonl"
    code, seen = lora_convert(
        monkeypatch,
        tmp_path,
        "--lora-slots",
        "16",
        "--recipe",
        "dynamic_wi8_afp32",
        "--recipe",
        I4,
        "--calibration-data",
        str(rows),
    )
    assert [r.calibration_data for r in seen] == [rows, rows]


def test_calibration_data_with_for_base_is_refused_as_read_with_slots_only(
    monkeypatch, tmp_path, capsys
):
    lora_convert(
        monkeypatch,
        tmp_path,
        "--for-base",
        str(tmp_path / "base.litertlm"),
        "--calibration-data",
        str(tmp_path / "rows.jsonl"),
    )
    assert "read with --lora-slots only" in capsys.readouterr().err


def test_a_run_that_ends_without_a_result_leaves_no_bundle_in_place(tmp_path):
    for flag in ("base_times_out_with_readback", "base_always_fails"):
        env = GptqBaseEnv(tmp_path / flag)
        setattr(env, flag, True)
        result = gptq_export(tmp_path / flag, env)
        assert result.artifact is None
        assert not list((tmp_path / flag / "bases" / I4).glob("*.litertlm")), flag


def test_two_int4_recipes_of_one_base_keep_reports_of_their_own(tmp_path, monkeypatch):
    calls = []

    def keep(int4, made_in, kept_in):
        calls.append(kept_in)
        return int4

    from litetune import lora_export

    monkeypatch.setattr(lora_export, "_keep_int4_reports", keep)
    for recipe in (I4, "dynamic_wi4b32_emb8_afp32"):
        hf_export(tmp_path / recipe, monkeypatch, recipe=recipe, int4={"method": "gptq"})
    first, second = (make() for make in calls)
    assert first.parent.name == I4 and second.parent.name == "dynamic_wi4b32_emb8_afp32"
    assert first.name.split(".lora")[0] == second.name.split(".lora")[0]


# ---------------------------------------------------------------------------
# The lookup of a LoRA base's tied table is judged as the projection's read (follow-up to #178)
# ---------------------------------------------------------------------------


def test_a_tied_lora_table_s_lookup_sharing_the_projection_s_read_passes(tmp_path):
    report = tied_bundle(tmp_path, lookup="shared")
    verdict = int4_gptq.judge(report)
    assert verdict.passed, report
    assert [t["shares_projection"] for t in report["lookup_tables"]] == [True]


@pytest.mark.parametrize(
    "lookup", ["type9", "block64", "scales32", "scaleshape", "zeropoints", "blockshape"]
)
def test_a_tied_lora_table_read_otherwise_by_its_lookup_fails_the_bundle(tmp_path, lookup):
    # The projection's values are compared; a lookup reading the same integers through scales,
    # a type, a block, zero points or a block shape of its own reads values never compared.
    report = tied_bundle(tmp_path, lookup=lookup)
    verdict = int4_gptq.judge(report)
    assert not verdict.passed
    assert "tied to the output projection" in verdict.detail


def test_a_tied_lora_table_with_no_lookup_reading_it_fails():
    verdict = int4_gptq.judge(
        {
            "shipped": 1,
            "equal": 1,
            "unmatched": [],
            "absent": [],
            "tied": {"key": "model.embed_tokens.weight", "equal": True, "detail": "ok"},
            "lookup_tables": [],
        }
    )
    assert not verdict.passed and "no embedding lookup" in verdict.detail


def test_a_tied_head_with_no_lookup_in_the_bundle_fails_as_a_weight_gptq_did_not_write(tmp_path):
    report = tied_bundle(tmp_path, lookup="nolookup")
    assert not int4_gptq.judge(report).passed


def test_a_second_reading_of_the_tied_table_with_other_scales_fails(tmp_path):
    # The lookup shares the first reading; a later signature reads the table's integers with
    # scales of its own, which make another table.
    report = tied_bundle(tmp_path, lookup="shared+split2x")
    verdict = int4_gptq.judge(report)
    assert not verdict.passed and report["readings_differ"] == [{"tensor": "head2x"}]


def test_a_weight_read_with_block_zero_points_fails(tmp_path):
    report = tied_bundle(tmp_path, lookup="fc_zeropoints")
    assert not int4_gptq.judge(report).passed
    assert {"tensor": "arith.constant27", "zero_points": True} in report["not_int4_block32"]


@pytest.mark.parametrize("lookup", ["fc_blockshape", "fc_emptyshape", "fc_qdim"])
def test_a_table_read_alike_by_both_but_laid_out_otherwise_fails(tmp_path, lookup):
    # The lookup shares the projection's read exactly, but that read is not the layout the
    # comparison decodes (rows of blocks of 32 along the input).
    report = tied_bundle(tmp_path, lookup=lookup)
    assert not int4_gptq.judge(report).passed
    (bad,) = report["not_int4_block32"]
    assert bad["tensor"] == "arith.constant27"


@pytest.mark.parametrize(
    "code, stderr, outcome",
    [
        # Killed: the out-of-memory killer says nothing at all.
        (-9, "", Outcome.UNCHECKED),
        # Out of memory, in the script's own words.
        (
            1,
            "Traceback\nRuntimeError: DefaultCPUAllocator: can't allocate memory",
            Outcome.UNCHECKED,
        ),
        # A crash the script did not name: not performed, rather than a verdict.
        (1, "Traceback\nImportError: no module named litert_torch", Outcome.UNCHECKED),
        # The script's own refusal of this checkpoint.
        (1, "litetune-base-refused: Gemma 3 with 7 layers", Outcome.FAILED),
        # Marked, but killed, or out of memory in its own words: the machine's still.
        (-9, "litetune-base-refused: Gemma 3 with 7 layers", Outcome.UNCHECKED),
        (
            1,
            "litetune-base-refused: the readback rules refused the model: RuntimeError: "
            "DefaultCPUAllocator: can't allocate memory",
            Outcome.UNCHECKED,
        ),
        # The same, with a shutdown warning printed after the marked line.
        (
            1,
            "litetune-base-refused: the readback rules refused the model: RuntimeError: "
            "DefaultCPUAllocator: can't allocate memory\n"
            "resource_tracker: There appear to be 1 leaked semaphore objects\n"
            "  warnings.warn('resource_tracker: ...')",
            Outcome.UNCHECKED,
        ),
    ],
)
def test_a_base_export_that_ends_on_the_machine_is_unchecked_and_a_refusal_failed(
    tmp_path, code, stderr, outcome
):
    env = GptqBaseEnv(tmp_path)
    env.base_always_fails = True
    env.readback_returncode, env.readback_stderr = code, stderr

    result = gptq_export(tmp_path, env, recipe="dynamic_wi8_afp32")

    assert result.checks.outcome is outcome, result.checks.as_dict()
    assert result.artifact is None


def test_a_base_never_written_is_not_said_to_be_rounded(tmp_path):
    """The GPTQ attempt and the rounded one both refused: no base, so no rounded base."""
    env = GptqBaseEnv(tmp_path)
    env.base_always_fails = True

    result = gptq_export(tmp_path, env)

    assert result.artifact is None
    assert not any("rounded to nearest, not computed" in t for t in result.limitations)


def test_a_gemma3_base_keeps_its_weights_in_the_graph():
    """litert-lm-builder 0.21.0 moves them out of it unless told, and litert-torch's
    `build_litertlm` calls `build(f)` bare."""
    from litetune.lora_export import BASE_SCRIPT

    tree = ast.parse(BASE_SCRIPT)
    (node,) = (
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "keep_weights_inline"
    )
    scope: dict[str, Any] = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "BASE_SCRIPT", "exec"), scope)

    class Builder:
        def build(self, stream, *, weights_in_model_graph=None):
            return stream, weights_in_model_graph

    scope["keep_weights_inline"](Builder)
    assert Builder().build("f") == ("f", True)
    main = BASE_SCRIPT[BASE_SCRIPT.index("def main(") :]
    assert main.index("keep_weights_inline(") < main.index("build_litertlm(")
