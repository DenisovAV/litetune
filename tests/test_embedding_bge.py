"""BAAI/bge-small-en-v1.5, the first exported embedding family: `embedding_models`, `tune`'s
generalisation to it, `embedding_encoder` (`convert onnx` and `convert litertlm` of its
checkpoint) and `verify` of its ONNX and LiteRT-LM files.

No model, runtime or exporter runs here. The export scripts' helpers that need only numpy are
`exec`'d in this process; the export environment is a fake that writes what the real scripts
write (`FakeExport`); `verify` runs on `test_embedding_verify`'s `FakeEmbedEnvs`. EmbeddingGemma
2's tune spec, training script and recipe are held to digests taken from origin/main at
85a253a0, before this family existed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import types
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pytest
import test_embedding_verify as verify_tests
from conftest import mark_provisioned
from test_embedding_tune import FakeEmbedToolchain, _split
from test_embedding_verify import GPU_WORKED, _checks, _setup, _verify

from litetune import cli, embedding_encoder, embedding_tokenizer, embedding_verify, envs, recipes
from litetune.checks import Outcome
from litetune.cli import main
from litetune.decisions import decision_from
from litetune.embedding_export import EMBEDDING_CONVERT_SCHEMA, EXPORT_KIND, REPORT_NAME
from litetune.embedding_models import (
    BGE_SMALL_EN_V15,
    DECIDER_PREFIX,
    EMBEDDING_GEMMA_2,
    EXPORT,
    GRAFT,
    UNIT_NORM_TOLERANCE,
    EmbeddingFamily,
    family_of,
    is_embedding_model,
)
from litetune.embedding_tune import (
    _EMBED_TRAIN_SCRIPT,
    _ENCODER_TRAIN_SCRIPT,
    _TRAIN_LOAD,
    MODULES_REFUSAL_SOURCE,
    RECIPE,
    EmbeddingRecord,
    EmbeddingTuneError,
    EmbeddingTuneRequest,
    derive_script,
    read_embedding_record,
    run_embedding_tune,
)
from litetune.embedding_verify import (
    CANDIDATE_IDS_SOURCE,
    ENCODER_REFERENCE_SCRIPT,
    ONNX_ENGINE_SCRIPT,
    REFERENCE_SCRIPT,
    convert_facts,
)
from litetune.storage import hash_file
from litetune.verify import Status

np: Any = pytest.importorskip("numpy")

BGE = BGE_SMALL_EN_V15.model

# `test_embedding_verify`'s fixtures: its evaluation helpers and its fake environments.
ev = verify_tests.ev
fake = verify_tests.fake


# ---------------------------------------------------------------------------
# The families
# ---------------------------------------------------------------------------


def test_each_family_is_found_by_its_exact_id_only():
    assert family_of(BGE) is BGE_SMALL_EN_V15
    assert family_of(EMBEDDING_GEMMA_2.model) is EMBEDDING_GEMMA_2
    for other in ("BAAI/bge-base-en-v1.5", "baai/bge-small-en-v1.5", "bge-small-en-v1.5"):
        assert family_of(other) is None
        assert not is_embedding_model(other)
    assert is_embedding_model(BGE) and is_embedding_model(EMBEDDING_GEMMA_2.model)


def test_bge_is_exported_and_embeddinggemma_2_is_grafted():
    assert BGE_SMALL_EN_V15.convert == EXPORT and BGE_SMALL_EN_V15.exported
    assert EMBEDDING_GEMMA_2.convert == GRAFT and not EMBEDDING_GEMMA_2.exported


# ---------------------------------------------------------------------------
# tune: EmbeddingGemma 2 unchanged, bge from its own files
# ---------------------------------------------------------------------------

# sha256 of what origin/main at 85a253a0 gave for EmbeddingGemma 2 (`_golden`): the spec of one
# request (json, sorted keys), the text training script, the recipe and the request's as_dict
# without its "environment", whose identity hashes the running interpreter's version
# (`StageEnv.identity`); that entry is checked against EMBED_TRAIN itself.
MAIN_EG2 = {
    "spec": "bf8ddf40aa0e3c8e2f97da2b7967e77d9d242ab81e0d1627f77598da260c1cae",
    "script": "1cc5b2edf1370c9e265a0a013cb02d9479bf9fb004a5356378c988083429b712",
    "recipe": "e08db19ab4d1d8ed60b748a5276f2c171d8b44d1b8a5cd29d237b66c6dae0612",
    "as_dict": "d052cfc5c99792294ccc9fea829e6c09ea770378d3bd607cb8d7e7ad0d3504f0",
}


# Every path `_golden` passes in, and the one the spec derives from them.
_GOLDEN_PATHS = (
    "/d/train.jsonl",
    "/d/heldout.jsonl",
    "/d/decision.json",
    "/o/tuned",
    "/o/tuned/model",
    "/w/train.jsonl",
    "/w/heldout.jsonl",
    "/w/m.json",
)


def _posix(value: Any) -> Any:
    """`value` with this platform's spelling of `_golden`'s paths as main's digests spelled them.

    The digests were taken on macOS; Windows writes the same `Path` with backslashes.
    """
    if isinstance(value, dict):
        return {k: _posix(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_posix(v) for v in value]
    if isinstance(value, str):
        return {str(Path(p)): p for p in _GOLDEN_PATHS}.get(value, value)
    return value


def _digest(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _golden(model: str | None = None) -> tuple[EmbeddingTuneRequest, dict[str, Any]]:
    kwargs: dict[str, Any] = {} if model is None else {"model": model}
    request = EmbeddingTuneRequest(
        data=Path("/d/train.jsonl"),
        heldout=Path("/d/heldout.jsonl"),
        decision=Path("/d/decision.json"),
        output_dir=Path("/o/tuned"),
        **kwargs,
    )
    spec = request.spec(
        labels=["a", "b"],
        train_rows=Path("/w/train.jsonl"),
        heldout_rows=Path("/w/heldout.jsonl"),
        metrics_out=Path("/w/m.json"),
        device="cpu",
    )
    return request, spec


def test_embeddinggemma_2s_spec_script_and_recipe_are_main_s_byte_for_byte():
    request, spec = _golden()
    assert _digest(_posix(spec)) == MAIN_EG2["spec"]
    assert request.text_script == ("embed_train_script.py", _EMBED_TRAIN_SCRIPT)
    assert _digest(_EMBED_TRAIN_SCRIPT) == MAIN_EG2["script"]
    assert _digest(request.recipe.as_dict()) == MAIN_EG2["recipe"]
    as_dict = request.as_dict()
    assert as_dict.pop("environment") == {
        "name": "embed-train",
        "identity": envs.EMBED_TRAIN.identity,
        "requirements": envs.shown_requirements(envs.EMBED_TRAIN.requirements),
    }
    assert _digest(_posix(as_dict)) == MAIN_EG2["as_dict"]


def test_bges_spec_is_its_own_files_on_the_same_recipe():
    request, spec = _golden(BGE)
    assert spec["model"] == BGE and spec["revision"] == BGE_SMALL_EN_V15.revision
    assert spec["model_type"] == "bert" and spec["prompt_name"] == ""
    assert spec["prefix"] == DECIDER_PREFIX
    assert spec["modules"] == ["Transformer", "Pooling", "Normalize"]
    assert spec["pooling"] == "cls"
    assert spec["recipe"] == {**RECIPE.as_dict(), "embedding_dim": 384}
    assert request.text_script == ("embed_train_script.py", _ENCODER_TRAIN_SCRIPT)


def test_the_encoder_script_is_embeddinggemma_2s_with_the_load_and_check_swapped():
    assert 'config_kwargs={"vision_config"' in _EMBED_TRAIN_SCRIPT
    assert 'config_kwargs={"vision_config"' not in _ENCODER_TRAIN_SCRIPT
    assert "def modules_refusal" in _ENCODER_TRAIN_SCRIPT
    assert "refusal = modules_refusal(" in _ENCODER_TRAIN_SCRIPT
    assert "refusal = prefix_refusal(st.prompts" not in _ENCODER_TRAIN_SCRIPT
    assert "measured on EmbeddingGemma 2 only" not in _ENCODER_TRAIN_SCRIPT
    ast.parse(_ENCODER_TRAIN_SCRIPT)
    # The training loop is the same text: everything after the load is EmbeddingGemma 2's.
    head, tail = _EMBED_TRAIN_SCRIPT.split(_TRAIN_LOAD)
    assert _ENCODER_TRAIN_SCRIPT.endswith(tail) and len(tail) > 1000


def test_derive_script_refuses_a_change_whose_text_is_not_there_once():
    assert derive_script("a b", (("a", "c"),)) == "c b"
    with pytest.raises(RuntimeError, match="has 0 of"):
        derive_script("a b", (("x", "y"),))
    with pytest.raises(RuntimeError, match="has 2 of"):
        derive_script("a a", (("a", "y"),))


def _modules_refusal() -> Any:
    space: dict[str, Any] = {"prefix_refusal": lambda prompts, name, prefix: f"prompt {name}"}
    exec(MODULES_REFUSAL_SOURCE, space)
    return space["modules_refusal"]


MODULES = ["Transformer", "Pooling", "Normalize"]
SPEC = {
    "modules": MODULES,
    "pooling": "cls",
    "recipe": {"embedding_dim": 384},
    "prompt_name": "",
    "prefix": DECIDER_PREFIX,
}


def test_modules_refusal_passes_the_familys_own_shape():
    assert _modules_refusal()(MODULES, "cls", 384, {}, SPEC) is None


@pytest.mark.parametrize(
    "names, pooling, dim, said",
    [
        (["Transformer", "Pooling"], "cls", 384, "modules are"),
        (MODULES, "mean", 384, "pools by 'mean'"),
        (MODULES, "cls", 768, "768 values"),
    ],
)
def test_modules_refusal_names_what_differs(names, pooling, dim, said):
    assert said in _modules_refusal()(names, pooling, dim, {}, SPEC)


def test_modules_refusal_checks_the_prompt_only_where_the_family_names_one():
    assert _modules_refusal()(MODULES, "cls", 384, {}, {**SPEC, "prompt_name": "Q"}) == "prompt Q"


def _bge_request(split: Any, tmp_path: Path, **changes: Any) -> EmbeddingTuneRequest:
    fields: dict[str, Any] = {
        "model": BGE,
        "data": split.train,
        "heldout": split.heldout,
        "decision": split.decision,
        "output_dir": tmp_path / "tuned",
    }
    return EmbeddingTuneRequest(**(fields | changes))


def test_another_model_is_refused_naming_every_family(tmp_path):
    split = _split(tmp_path)
    with pytest.raises(EmbeddingTuneError, match=f"{EMBEDDING_GEMMA_2.model}, {BGE} only"):
        _bge_request(split, tmp_path, model="BAAI/bge-base-en-v1.5")


def test_bge_at_another_revision_is_refused(tmp_path):
    split = _split(tmp_path)
    with pytest.raises(EmbeddingTuneError, match=BGE_SMALL_EN_V15.revision):
        _bge_request(split, tmp_path, revision="main")


def test_bge_takes_no_image_tasks(tmp_path):
    (tmp_path / "tasks.json").write_text("{}")
    with pytest.raises(EmbeddingTuneError, match="takes text only"):
        EmbeddingTuneRequest(model=BGE, tasks=tmp_path / "tasks.json", output_dir=tmp_path / "t")


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeEmbedToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    instance = BgeToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", instance)
    return instance


@dataclass
class BgeToolchain(FakeEmbedToolchain):
    """`FakeEmbedToolchain`, whose checkpoint also holds the tokenizer files sentence-transformers
    saves, cut at the training length as its save left them (`CUT_TOKENIZER`)."""

    def __call__(self, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        done = super().__call__(args, timeout, **kwargs)
        if len(args) >= 3 and args[1] != "-c" and self.write_model:
            model_dir = Path(self.specs[-1]["model_dir"])
            (model_dir / "tokenizer.json").write_text(json.dumps(CUT_TOKENIZER))
            (model_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 128}))
        return done


def test_a_bge_run_trains_with_the_encoder_script_and_records_bge(toolchain, tmp_path):
    split = _split(tmp_path)
    result = run_embedding_tune(
        EmbeddingTuneRequest(
            model=BGE,
            data=split.train,
            heldout=split.heldout,
            decision=split.decision,
            output_dir=tmp_path / "tuned",
        )
    )
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    spec = toolchain.specs[0]
    assert spec["model_type"] == "bert" and spec["pooling"] == "cls"
    script = Path(toolchain.calls[-1][1]).read_text(encoding="utf-8")
    assert script == _ENCODER_TRAIN_SCRIPT
    record = read_embedding_record(tmp_path / "tuned" / "model")
    assert record.base_model == BGE and record.base_model_revision == BGE_SMALL_EN_V15.revision
    assert record.prompt_name == "" and record.prefix == DECIDER_PREFIX
    assert record.recipe["embedding_dim"] == 384
    # The checkpoint takes the model's 512 tokens, not the 128 it was trained at.
    model = tmp_path / "tuned" / "model"
    saved = json.loads((model / "tokenizer.json").read_text())
    assert saved["truncation"] is None and saved["padding"] is None
    assert saved["model"] == CUT_TOKENIZER["model"]
    assert json.loads((model / "tokenizer_config.json").read_text())["model_max_length"] == 512
    assert spec["recipe"]["max_seq_length"] == 128


def test_a_bge_run_on_its_recipes_device_says_nothing_of_the_device(toolchain, tmp_path):
    toolchain.probe_device = "mps"
    toolchain.metrics_overrides = {"device": "mps"}
    split = _split(tmp_path)
    request = EmbeddingTuneRequest(
        model=BGE,
        data=split.train,
        heldout=split.heldout,
        decision=split.decision,
        output_dir=tmp_path / "tuned",
    )
    result = run_embedding_tune(request)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert not [t for t in result.limitations if "measured in float32" in t]
    toolchain.probe_device = "cpu"
    toolchain.metrics_overrides = {"device": "cpu"}
    again = run_embedding_tune(replace(request, output_dir=tmp_path / "again"))
    (said,) = [t for t in again.limitations if "measured in float32" in t]
    assert "on MPS only" in said and "this run trained on cpu" in said


def test_bge_refuses_image_rows(toolchain, tmp_path):
    split = _split(tmp_path)
    picture = tmp_path / "a.png"
    picture.write_bytes(b"\x89PNG")
    split.train.write_text(
        json.dumps({"image": str(picture), "completion": "refund", "target": "refund"}) + "\n"
    )
    with pytest.raises(EmbeddingTuneError, match="takes text only"):
        run_embedding_tune(_bge_request(split, tmp_path))
    assert toolchain.specs == []


def test_prepare_counts_bges_split_with_its_own_tokenizer_and_specials():
    import argparse

    args = argparse.Namespace(base_model=BGE, tokenizer=None, tokenizer_revision=None)
    counter = cli._token_counter(args)
    assert counter is not None
    assert (counter.model, counter.revision) == (BGE, BGE_SMALL_EN_V15.revision)
    assert counter.special_tokens is True and counter.env is envs.EMBED_TRAIN
    with pytest.raises(Exception, match="its own tokenizer"):
        cli._token_counter(
            argparse.Namespace(
                base_model=BGE, tokenizer="bert-base-uncased", tokenizer_revision=None
            )
        )
    with pytest.raises(Exception, match="is trained at"):
        cli._token_counter(
            argparse.Namespace(base_model=BGE, tokenizer=None, tokenizer_revision="main")
        )


# ---------------------------------------------------------------------------
# convert: the export's own logic
# ---------------------------------------------------------------------------


# A decision as `tune` records it beside the checkpoint, with its own digest.
RECORDED_DECISION = decision_from(
    {"question": "Which one?", "options": [{"id": "a"}, {"id": "b"}]}, "test"
)


def _record(**changes: Any) -> EmbeddingRecord:
    fields: dict[str, Any] = {
        "base_model": BGE,
        "base_model_revision": BGE_SMALL_EN_V15.revision,
        "prompt_name": "",
        "prefix": DECIDER_PREFIX,
        "steps_done": 1,
        "steps_planned": 1,
        "seconds": 1.0,
        "device": "cpu",
        "dtype": "float32",
        "recipe": {},
        "labels": ("a", "b"),
        "rows": {"train": 4, "heldout": 2},
        "decision": RECORDED_DECISION.as_dict(),
        "decision_sha256": RECORDED_DECISION.digest(),
    }
    fields.update(changes)
    return EmbeddingRecord(**fields)


def test_recipes_are_the_four_precisions_in_their_order():
    assert embedding_encoder.recipe_problem(["int4", "fp32"]) is None
    assert "int4-tuned" in str(embedding_encoder.recipe_problem(["int4-tuned"]))
    assert "repeats" in str(embedding_encoder.recipe_problem(["int8", "int8"]))
    request = embedding_encoder.EncoderExportRequest(
        model=Path("m"), output_dir=Path("o"), format="onnx", recipes=("int4", "fp32")
    )
    assert request.recipes == ("fp32", "int4")
    every = embedding_encoder.EncoderExportRequest(
        model=Path("m"), output_dir=Path("o"), format="litertlm"
    )
    assert every.recipes == ("fp32", "fp16", "int8", "int4")
    assert every.env is envs.EXPORT
    with pytest.raises(embedding_encoder.EncoderExportError):
        embedding_encoder.EncoderExportRequest(
            model=Path("m"),
            output_dir=Path("o"),
            format="tflite",
        )


def test_signatures_reach_the_familys_position_table_and_stop_there():
    assert embedding_encoder.signatures_for(BGE_SMALL_EN_V15) == (16, 32, 64, 128, 256, 512)
    other = EmbeddingFamily(**{**BGE_SMALL_EN_V15.__dict__, "max_input_tokens": 300})
    assert embedding_encoder.signatures_for(other) == (16, 32, 64, 128, 256, 300)
    none = EmbeddingFamily(**{**BGE_SMALL_EN_V15.__dict__, "max_input_tokens": None})
    with pytest.raises(embedding_encoder.EncoderExportError):
        embedding_encoder.signatures_for(none)


def test_litert_precisions_are_the_llm_paths_recipes():
    assert embedding_encoder.litert_recipe_argument("fp32") is None
    assert embedding_encoder.litert_recipe_argument("int8") == "dynamic_wi8_afp32"
    # An encoder's int4 keeps the layout it was built and measured with (`INT4_RECIPE`).
    assert embedding_encoder.litert_recipe_argument("int4") == "dynamic_wi4b32_afp32"
    assert embedding_encoder.litert_recipe_argument("fp16") == recipes.toolchain_argument("fp16")


def test_parity_texts_are_the_first_held_out_rows_beside_the_checkpoint(tmp_path):
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    with pytest.raises(embedding_encoder.EncoderExportError, match="no embed_heldout_rows"):
        embedding_encoder.parity_texts(model)
    rows = model.parent / embedding_encoder.HELDOUT_ROWS
    rows.write_text("".join(json.dumps({"text": f"t{i}", "label": "a"}) + "\n" for i in range(5)))
    texts, source = embedding_encoder.parity_texts(model, limit=3)
    assert texts == ["t0", "t1", "t2"] and source == rows
    rows.write_text(json.dumps({"label": "a"}) + "\n")
    with pytest.raises(embedding_encoder.EncoderExportError, match="has no 'text'"):
        embedding_encoder.parity_texts(model)


@pytest.mark.parametrize("rows", ["HELDOUT_ROWS", "TRAIN_ROWS"])
def test_a_row_state_holding_control_text_is_refused_by_line(tmp_path, rows):
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    path = model.parent / getattr(embedding_encoder, rows)
    lines = [{"text": "t0", "label": "a"}, {"text": "x<img>", "label": "a"}]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    read = {
        "HELDOUT_ROWS": embedding_encoder.parity_texts,
        "TRAIN_ROWS": embedding_encoder.calibration_texts,
    }[rows]
    with pytest.raises(
        embedding_encoder.EncoderExportError, match=r":2: the prompt contains '<img>'"
    ):
        read(model)


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"base_model": EMBEDDING_GEMMA_2.model}, "Google's file"),
        ({"base_model_revision": "main"}, "not " + BGE_SMALL_EN_V15.revision),
        ({"prefix": "query: "}, "the decider's prefix"),
        ({"prompt_name": "query"}, "the decider's prefix"),
    ],
)
def test_record_problem_holds_the_checkpoint_to_its_family(changes, said):
    assert said in str(embedding_encoder.record_problem(_record(**changes)))


def _as_image(record: EmbeddingRecord) -> EmbeddingRecord:
    # An image record carries a dozen fields of its own; only its modality is read here.
    object.__setattr__(record, "modality", "image")
    return record


def test_an_image_record_is_refused_by_convert_and_verify():
    assert "takes text" in str(embedding_encoder.record_problem(_as_image(_record())))
    assert "takes text" in str(embedding_verify._record_problem(_as_image(_record())))


def test_a_good_record_has_no_problem():
    assert embedding_encoder.record_problem(_record()) is None


# The tokenizer.json `tune`'s sentence-transformers save left in the checkpoint: cut at the
# training length, padded (`embedding_tokenizer`).
CUT_TOKENIZER: dict[str, Any] = {
    "version": "1.0",
    "truncation": {"direction": "Right", "max_length": 128, "strategy": "LongestFirst"},
    "padding": {"strategy": "BatchLongest", "pad_id": 0},
    "model": {"type": "WordPiece"},
}


def _weights(fmt: str, recipe: str, linears: int = 72) -> dict[str, Any]:
    """The audit a real file of `recipe` gives: every weight held in the recipe's type."""
    held = embedding_encoder.WEIGHT_TYPES[fmt][recipe]
    if fmt == "onnx":
        return {"weights": {held: linears}}
    return {
        "embedder": {"weights": {}, "largest_constant": held},
        "text_encoder": {"weights": {held: linears}, "largest_constant": held},
    }


# The refusals the runtimes gave the input past bge-small-en-v1.5 in the r2 converts.
REFUSALS = {
    "onnx": (
        "InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Non-zero status code "
        "returned while running Expand node. Name:'node_expand_1' Status Message: invalid "
        "expand shape"
    ),
    "litertlm": (
        "LiteRtLmError: litert_lm_embedding_engine_compute_embedding failed with status "
        "INVALID_ARGUMENT (3): Input sequence length (608) exceeds maximum supported signature "
        "length (512)."
    ),
}


def _inputs(fmt: str, long_tokens: int = 298, over_tokens: int = 620) -> dict[str, Any]:
    """The scripts' record of the long inputs for a file that embeds the long one whole and
    refuses the one past the model."""
    long = {"tokens": None, "cos": 0.99999, "within": True, "norms": UNIT}
    over: dict[str, Any] = {"tokens": None, "refused": REFUSALS[fmt]}
    if fmt == "onnx":
        long |= {"tokens": long_tokens, "ids_as_reference": True}
        over |= {"tokens": over_tokens, "past_limit": True}
    return {"long": long, "over": over}


REFERENCE = {"long_tokens": 298, "over_tokens": 620}
# `unit_norms` of vectors a normalising graph gave.
UNIT: dict[str, Any] = {"max_dev": 1e-7, "tolerance": 1e-3, "within": True}


def _padded(**changes: Any) -> dict[str, Any]:
    """`padded_check` of a batch with padding, as close to the texts alone as `cos_min`."""
    return {
        "rows": 4,
        "unusable_rows": 0,
        "cos_min": 0.9999,
        "padding": 9,
        "lengths": [5, 7, 9],
        "norms": UNIT,
    } | changes


def _parity(fmt: str = "onnx", **changes: Any) -> dict[str, Any]:
    parity = {
        "rows": 4,
        "finite": True,
        "unusable_rows": 0,
        "cos_min": 0.99995,
        "cos_mean": 0.99999,
        "norms": UNIT,
        "inputs": _inputs(fmt),
    }
    if fmt == "onnx":
        parity["padded"] = _padded()
    return parity | changes


def _verdict(fmt: str, recipe: str, parity: Any, normalize: bool = True) -> Any:
    return embedding_encoder.parity_verdict(fmt, recipe, parity, REFERENCE, normalize=normalize)


def test_parity_verdict_passes_at_the_floor_and_fails_under_it():
    floor = embedding_encoder.PARITY_FLOORS["int8"]
    passed = _verdict("onnx", "int8", _parity(cos_min=floor))
    assert passed.outcome is Outcome.PASSED, passed.detail
    under = _verdict("onnx", "int8", _parity(cos_min=floor - 1e-9))
    assert under.outcome is Outcome.FAILED and "does not compute the model" in under.detail


def _inputs_with(fmt: str, part: str, **changes: Any) -> dict[str, Any]:
    inputs = _inputs(fmt)
    inputs[part] = inputs[part] | changes
    return inputs


@pytest.mark.parametrize(
    "fmt, parity, said",
    [
        ("litertlm", _parity("litertlm", finite=False), "not all usable"),
        ("litertlm", _parity("litertlm", unusable_rows=1), "not all usable"),
        ("litertlm", _parity("litertlm", unusable_rows=None), "not all usable"),
        ("litertlm", None, "not all usable"),
        ("litertlm", _parity("litertlm", cos_min=None), "no least cosine"),
        ("litertlm", _parity("litertlm", cos_min=True), "no least cosine"),
        ("litertlm", _parity("litertlm", cos_min=float("nan")), "no least cosine"),
        ("onnx", _parity(padded=_padded(cos_min=0.5)), "padding leaks"),
        ("onnx", _parity(padded=_padded(cos_min=None)), "no usable"),
        (
            "onnx",
            _parity(padded=_padded(cos_min=float("nan"))),
            "no usable",
        ),
        ("onnx", _parity(padded=_padded(unusable_rows=1, cos_min=1.0)), "no usable"),
        ("onnx", _parity(padded=None), "holds no padding"),
        ("onnx", _parity(inputs=None), "no long inputs"),
        ("onnx", _parity(inputs=_inputs_with("onnx", "long", tokens=130)), "cuts or changes"),
        (
            "onnx",
            _parity(inputs=_inputs_with("onnx", "long", ids_as_reference=False)),
            "cuts or changes",
        ),
        ("onnx", _parity(inputs=_inputs_with("onnx", "over", tokens=512)), "it cuts the text"),
        ("onnx", _parity(inputs=_inputs_with("onnx", "long", cos=0.92)), "cuts or garbles"),
        (
            "litertlm",
            _parity("litertlm", inputs=_inputs_with("litertlm", "long", cos=None)),
            "cuts or garbles",
        ),
        (
            "litertlm",
            _parity("litertlm", inputs=_inputs_with("litertlm", "long", within=False)),
            "cuts or garbles",
        ),
        (
            "litertlm",
            _parity("litertlm", inputs=_inputs_with("litertlm", "over", refused=None)),
            "embedded rather than refused",
        ),
        (
            "litertlm",
            _parity(
                "litertlm",
                inputs=_inputs_with(
                    "litertlm", "over", refused=None, error="RuntimeError: out of memory"
                ),
            ),
            "failed with 'RuntimeError: out of memory', not the refusal litertlm gives",
        ),
        (
            "onnx",
            _parity(inputs=_inputs_with("onnx", "over", refused=None, error="Fail: allocate")),
            "not the refusal onnx gives",
        ),
        # A refusal by another type, or of the right type with another message, is not one.
        (
            "litertlm",
            _parity(
                "litertlm",
                inputs=_inputs_with(
                    "litertlm", "over", refused=REFUSALS["litertlm"].replace("LiteRtLm", "Os")
                ),
            ),
            "embedded rather than refused",
        ),
        (
            "onnx",
            _parity(
                inputs=_inputs_with(
                    "onnx", "over", refused="InvalidArgument: invalid shape of input_ids"
                )
            ),
            "embedded rather than refused",
        ),
        (
            "onnx",
            _parity(inputs=_inputs_with("onnx", "over", past_limit=False)),
            "not past the max_input_tokens",
        ),
    ],
)
def test_parity_verdict_fails_what_is_not_a_faithful_graph(fmt, parity, said):
    verdict = _verdict(fmt, "fp32", parity)
    assert verdict.outcome is Outcome.FAILED and said in verdict.detail, verdict.detail


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_parity_verdict_passes_a_faithful_file_of_either_format(fmt):
    verdict = _verdict(fmt, "fp32", _parity(fmt, cos_min=0.99995))
    assert verdict.outcome is Outcome.PASSED, verdict.detail
    assert "one past the model refused" in verdict.detail


def _script_space(fmt: str) -> dict[str, Any]:
    source = embedding_encoder.export_script(fmt)
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(source, space)
    return space


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_each_export_script_compiles(fmt):
    ast.parse(embedding_encoder.export_script(fmt))


def test_the_scripts_parity_takes_the_least_cosine_and_refuses_a_non_finite_file():
    parity = _script_space("onnx")["parity"]
    ref = np.eye(3)
    got = ref + np.array([[0, 0.1, 0], [0, 0, 0], [0, 0, 0]])
    p = parity(np, got, ref, 0.99)
    assert p["cos_min"] == pytest.approx(1 / np.sqrt(1.01)) and p["within"] is True
    assert parity(np, got, ref, 0.9999)["within"] is False
    got[1, 1] = np.nan
    bad = parity(np, got, ref, 0.5)
    assert bad["finite"] is False and bad["within"] is False and bad["cos_min"] is None


def test_the_bundle_metadata_declares_the_familys_specials_and_largest_signature():
    space = _script_space("litertlm")
    spec = {
        "bos_token_id": 101,
        "eos_token_id": 102,
        "signatures": [16, 512, 64],
        "activation_type": "fp32",
    }
    text = space["metadata_text"](spec)
    assert "generic_model {}" in text
    assert "bos_token { token_ids { ids: 101 } }" in text
    assert "eos_token { token_ids { ids: 102 } }" in text
    assert "max_input_length: 512" in text
    toml = space["toml_text"](spec)
    encoder = toml.split('model_type = "text_encoder"')[1].split("[[section]]")[0]
    assert 'prefer_activation_type = "fp32"' in encoder
    assert toml.count("prefer_activation_type") == 1
    assert 'section_type = "HF_Tokenizer"' in toml


# ---------------------------------------------------------------------------
# convert: the run, on a fake export environment
# ---------------------------------------------------------------------------


@dataclass
class FakeExport:
    """`StageEnv.run` for convert's scripts: sentence-transformers' reference, and the export
    script, which writes each precision's file and the answer."""

    parity_min: dict[str, float] = field(default_factory=dict)
    fail: dict[str, str] = field(default_factory=dict)
    stop: str | None = None
    leak: str | None = None
    # A path the script's record of each precision carries, as a rules file's would.
    recipe_path: str | None = None
    # Replace parts of one precision's record: {"audit": ..., "parity": {...}} per precision.
    record_changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Replace parts of the reference script's answer.
    reference_changes: dict[str, Any] = field(default_factory=dict)
    specs: list[dict[str, Any]] = field(default_factory=list)
    reference_specs: list[dict[str, Any]] = field(default_factory=list)
    envs_run: list[str] = field(default_factory=list)
    # Whether gptq_core.py sat beside each script when it ran.
    core_beside: list[bool] = field(default_factory=list)
    calibration: list[list[str]] = field(default_factory=list)
    # The tokenizer.json each export script was given, as it was when it ran.
    tokenizers_seen: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, stage, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.envs_run.append(stage.name)
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        if Path(args[1]).name == "embedding_reference.py":
            return self._reference(args, spec)
        self.specs.append(spec)
        self.core_beside.append((Path(args[1]).parent / embedding_encoder.GPTQ_CORE).is_file())
        self.tokenizers_seen.append(
            json.loads((Path(spec["tokenizer"]) / "tokenizer.json").read_text(encoding="utf-8"))
        )
        if "gptq" in spec:
            self.calibration.append(json.loads(Path(spec["gptq"]["calibration"]).read_text()))
        answer: dict[str, Any] = {"ok": True, "versions": {"x": "1"}, "recipes": {}, "linears": 72}
        if self.stop is not None:
            answer = {"ok": False, "phase": "export", "reason": self.stop}
        else:
            fmt = "onnx" if "opset" in spec else "litertlm"
            artifact = "model.onnx" if fmt == "onnx" else "model.litertlm"
            for recipe in spec["recipes"]:
                folder = Path(spec["out"]) / recipe
                folder.mkdir(parents=True)
                body = f"{recipe} graph".encode() + (self.leak or "").encode()
                (folder / artifact).write_bytes(body)
                if recipe in self.fail:
                    answer["recipes"][recipe] = {
                        "ok": False,
                        "phase": "quantize",
                        "reason": self.fail[recipe],
                    }
                    continue
                least = self.parity_min.get(recipe, 0.99999)
                parity: dict[str, Any] = {
                    "rows": 3,
                    "finite": True,
                    "unusable_rows": 0,
                    "cos_min": least,
                    "cos_mean": least,
                    "norms": UNIT,
                    "inputs": _inputs(fmt),
                }
                if fmt == "onnx":
                    parity["padded"] = _padded(rows=3, cos_min=0.99999)
                one = {
                    "ok": True,
                    "parity": parity,
                    "audit": _weights(fmt, recipe),
                    "recipe": {} if self.recipe_path is None else {"quantizer": self.recipe_path},
                    "bytes": len(body),
                    "seconds": 0.1,
                }
                changes = self.record_changes.get(recipe, {})
                one["parity"] |= changes.get("parity", {})
                if "audit" in changes:
                    one["audit"] = changes["audit"]
                answer["recipes"][recipe] = one
        Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    def _reference(self, args, spec) -> subprocess.CompletedProcess:
        self.reference_specs.append(spec)
        texts = json.loads(Path(spec["texts"]).read_text(encoding="utf-8"))
        np.save(spec["vectors"], np.eye(len(texts) + 1, 4))
        Path(spec["ids"]).write_text(json.dumps([[101, 102]] * (len(texts) + 1)))
        answer = {
            "ok": True,
            "rows": len(texts),
            "long": {"text": "long " * 300, "tokens": 298},
            "over": {"text": "over " * 600, "tokens": 620},
            "modules": spec["modules"],
            "max_seq_length": spec["max_input_tokens"],
        } | self.reference_changes
        Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")


@pytest.fixture
def export(monkeypatch, tmp_path) -> FakeExport:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    instance = FakeExport()

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    def run(self, args, timeout: int = 3600, **kwargs):
        return instance(self, args, timeout, **kwargs)

    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    return instance


def _checkpoint(tmp_path: Path, train_rows: int = 300) -> Path:
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    for name in ("model.safetensors", "config.json", "modules.json", "vocab.txt"):
        (model / name).write_text(name)
    (model / "tokenizer.json").write_text(json.dumps(CUT_TOKENIZER))
    (model / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 128}))
    (model.parent / embedding_encoder.HELDOUT_ROWS).write_text(
        "".join(json.dumps({"text": f"held {i}", "label": "a"}) + "\n" for i in range(3))
    )
    if train_rows:
        (model.parent / embedding_encoder.TRAIN_ROWS).write_text(
            "".join(
                json.dumps({"text": f"train {i}", "label": "a"}) + "\n" for i in range(train_rows)
            )
        )
    return model


def _export(tmp_path: Path, fmt: Any = "onnx", **kwargs: Any) -> Any:
    request = embedding_encoder.EncoderExportRequest(
        model=_checkpoint(tmp_path), output_dir=tmp_path / "out", format=fmt, **kwargs
    )
    return embedding_encoder.run_encoder_export(request, _record())


@pytest.mark.parametrize("fmt, env, artifact", [("onnx", "onnx-export", "model.onnx")])
def test_every_precision_is_published_with_its_report(export, tmp_path, fmt, env, artifact):
    result = _export(tmp_path, fmt)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert export.envs_run == [envs.EMBED_TRAIN.name, env]
    spec = export.specs[0]
    assert spec["prefix"] == DECIDER_PREFIX and spec["pooling"] == "cls"
    for recipe in embedding_encoder.PRECISIONS:
        folder = tmp_path / "out" / recipe
        report = json.loads((folder / REPORT_NAME).read_text())
        assert report["schema"] == EMBEDDING_CONVERT_SCHEMA and report["kind"] == EXPORT_KIND
        assert report["format"] == fmt and report["precision"] == recipe
        assert report["file"]["sha256"] == hash_file(folder / artifact)
        assert report["checkpoint"]["sha256"] == hash_file(
            tmp_path / "tuned/model/model.safetensors"
        )
        assert report["checkpoint"]["decision_sha256"] == _record().decision_sha256
        shipped = json.loads((folder / "tokenizer.json").read_text())
        assert shipped["truncation"] is None and shipped["padding"] is None
        assert shipped["model"] == CUT_TOKENIZER["model"]
        config = json.loads((folder / "tokenizer_config.json").read_text())
        assert config["model_max_length"] == 512
        assert (folder / "vocab.txt").read_text() == "vocab.txt"
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".")]


def test_a_bundle_carries_no_tokenizer_files_beside_it(export, tmp_path):
    result = _export(tmp_path, "litertlm", recipes=("int8",))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert export.envs_run == [envs.EMBED_TRAIN.name, "export"]
    spec = export.specs[0]
    assert spec["signatures"] == [16, 32, 64, 128, 256, 512]
    assert spec["bos_token_id"] == 101 and spec["eos_token_id"] == 102
    assert spec["quantizer"] == {"int8": "dynamic_wi8_afp32"}
    assert sorted(p.name for p in (tmp_path / "out" / "int8").iterdir()) == [
        REPORT_NAME,
        "model.litertlm",
    ]


def test_a_precision_under_its_floor_is_not_published_and_the_rest_are(export, tmp_path):
    export.parity_min = {"int4": 0.5}
    result = _export(tmp_path)
    assert result.outcome is Outcome.FAILED
    assert not (tmp_path / "out" / "int4").exists()
    assert (tmp_path / "out" / "int8" / "model.onnx").is_file()
    assert sorted(result.folders) == ["fp16", "fp32", "int8"]


def test_a_precision_the_script_could_not_build_is_a_failed_check(export, tmp_path):
    export.fail = {"fp16": "no"}
    result = _export(tmp_path)
    assert result.outcome is Outcome.FAILED
    checks = {c.name: c for c in result.checks.checks}
    assert checks["embedding onnx build fp16"].outcome is Outcome.FAILED
    assert not (tmp_path / "out" / "fp16").exists()


def test_an_export_that_stopped_publishes_nothing(export, tmp_path):
    export.stop = "boom"
    result = _export(tmp_path)
    assert result.outcome is Outcome.FAILED and result.folders == {}
    assert [p.name for p in (tmp_path / "out").iterdir()] == []


def test_a_file_that_names_a_local_path_is_not_published(export, tmp_path):
    export.leak = str(tmp_path / "tuned" / "model")
    result = _export(tmp_path, recipes=("fp32",))
    assert result.outcome is Outcome.FAILED
    assert not (tmp_path / "out" / "fp32").exists()


def test_an_existing_precision_folder_is_refused_before_anything_runs(export, tmp_path):
    (tmp_path / "out" / "int8").mkdir(parents=True)
    result = _export(tmp_path)
    assert result.outcome is Outcome.FAILED and export.specs == []
    assert "already exists" in result.checks.checks[0].detail


def test_an_embeddinggemma_2_record_is_refused(export, tmp_path):
    request = embedding_encoder.EncoderExportRequest(
        model=_checkpoint(tmp_path), output_dir=tmp_path / "out", format="onnx"
    )
    result = embedding_encoder.run_encoder_export(
        request, _record(base_model=EMBEDDING_GEMMA_2.model)
    )
    assert result.outcome is Outcome.FAILED and export.specs == []


def test_a_checkpoint_without_held_out_rows_is_refused(export, tmp_path):
    model = _checkpoint(tmp_path)
    (model.parent / embedding_encoder.HELDOUT_ROWS).unlink()
    request = embedding_encoder.EncoderExportRequest(
        model=model, output_dir=tmp_path / "out", format="onnx"
    )
    result = embedding_encoder.run_encoder_export(request, _record())
    assert result.outcome is Outcome.FAILED and export.specs == []


# ---------------------------------------------------------------------------
# convert: the CLI routes an exported family's checkpoint by what it is
# ---------------------------------------------------------------------------


def _tuned(tmp_path: Path, record: EmbeddingRecord | None = None) -> Path:
    from litetune.embedding_tune import write_embedding_record

    model = _checkpoint(tmp_path)
    write_embedding_record(model, record or _record())
    return model


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_convert_sends_a_bge_checkpoint_to_the_export(monkeypatch, tmp_path, fmt):
    seen: list[Any] = []

    def fake_run(request, record, events=None):
        seen.append(request)
        return embedding_encoder.EncoderExportResult(
            request=request, checks=embedding_encoder.CheckSet(name="x")
        )

    monkeypatch.setattr(embedding_encoder, "run_encoder_export", fake_run)
    model = _tuned(tmp_path)
    main(["convert", fmt, "--model", str(model), "--output-dir", str(tmp_path / "o"), "--json"])
    assert seen[0].format == fmt and seen[0].recipes == embedding_encoder.PRECISIONS
    main(
        [
            "convert",
            fmt,
            "--model",
            str(model),
            "--output-dir",
            str(tmp_path / "o2"),
            "--recipe",
            "int8",
            "--json",
        ]
    )
    assert seen[1].recipes == ("int8",)


@pytest.mark.parametrize("flag", [["--weights", "int8"], ["--npu", "SM8750"]])
def test_convert_litertlm_refuses_the_graft_flags_for_bge(monkeypatch, tmp_path, flag, capsys):
    monkeypatch.setattr(embedding_encoder, "run_encoder_export", pytest.fail)
    model = _tuned(tmp_path)
    code = main(
        ["convert", "litertlm", "--model", str(model), "--output-dir", str(tmp_path / "o"), *flag]
    )
    assert code != 0
    assert "pick its precisions with --recipe" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def test_the_encoder_reference_gives_the_prefix_as_text_and_drops_no_config():
    assert "prompt=found," in ENCODER_REFERENCE_SCRIPT
    assert 'found = spec["prefix"]' in ENCODER_REFERENCE_SCRIPT
    assert "config_kwargs" not in ENCODER_REFERENCE_SCRIPT
    assert "st.prompts.get" not in ENCODER_REFERENCE_SCRIPT
    assert "config_kwargs" in REFERENCE_SCRIPT
    for source in (ENCODER_REFERENCE_SCRIPT, ONNX_ENGINE_SCRIPT):
        ast.parse(source)


def test_candidate_ids_are_the_folders_tokenizer_and_compared_with_the_checkpoints(
    tmp_path, monkeypatch
):
    class Tokenizer:
        @staticmethod
        def from_file(path):
            assert path == "tok.json"
            return Tokenizer()

        def encode(self, text):
            return types.SimpleNamespace(ids=[101, len(text), 102])

    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=Tokenizer))
    space: dict[str, Any] = {"json": json, "Path": Path}
    exec(CANDIDATE_IDS_SOURCE, space)

    class St:
        def tokenizer(self, batch, **kwargs):
            assert kwargs == {"add_special_tokens": True, "truncation": False}
            return {"input_ids": [[101, len(batch[0]), 102], [0]]}

    spec = {"candidate_tokenizer": "tok.json", "ids_out": str(tmp_path / "ids.json")}
    said = space["candidate_ids"](St(), "p: ", ["ab", "c"], spec)
    assert said == {"rows": 2, "max": 3, "same_as_checkpoint": 1}
    assert json.loads((tmp_path / "ids.json").read_text()) == [[101, 5, 102], [101, 4, 102]]
    assert space["candidate_ids"](St(), "p: ", ["x"], {}) is None


def _bge_setup(tmp_path: Path, fmt: str = "litertlm") -> Any:
    s = _setup(
        tmp_path,
        record={
            "base_model": BGE,
            "base_model_revision": BGE_SMALL_EN_V15.revision,
            "prompt_name": "",
            "recipe": {**RECIPE.as_dict(), "embedding_dim": 384},
        },
    )
    if fmt == "onnx":
        onnx = s.model.parent / "model.onnx"
        onnx.write_bytes(b"onnx graph")
        (onnx.parent / "tokenizer.json").write_text("{}")
        s.model.unlink()
        s.model = onnx
    return s


def test_a_bge_bundle_is_measured_with_its_own_reference_and_input_cap(fake, tmp_path):
    s = _bge_setup(tmp_path)
    result = _verify(s)
    m = result.manifest
    assert result.status is Status.PASSED, m["checks"]
    assert fake.sources["reference"] == ENCODER_REFERENCE_SCRIPT
    assert "candidate_tokenizer" not in fake.specs["reference"]
    assert fake.specs["candidate"]["max_input_length"] == 512
    assert m["measurements"]["candidate"]["engine"]["engine"] == "litert-lm"
    assert _checks(m)["the reference is an embedding checkpoint"]["detail"].startswith(BGE)
    assert any("gain over the untuned" in note for note in m["limitations"])


def test_an_embeddinggemma_2_bundle_keeps_its_reference_and_input_cap(fake, tmp_path):
    s = _setup(tmp_path)
    assert _verify(s).status is Status.PASSED
    assert fake.sources["reference"] == REFERENCE_SCRIPT
    assert fake.specs["candidate"]["max_input_length"] == embedding_verify.MAX_INPUT_TOKENS


def test_a_bge_onnx_file_runs_on_onnxruntimes_cpu_provider(fake, tmp_path):
    s = _bge_setup(tmp_path, "onnx")
    result = _verify(s, threads=3)
    m = result.manifest
    assert result.status is Status.PASSED, m["checks"]
    assert ("candidate", envs.ONNX_RUNTIME.name) in fake.runs
    assert fake.sources["candidate"] == ONNX_ENGINE_SCRIPT
    candidate = fake.specs["candidate"]
    assert candidate["output"] == "sentence_embedding" and candidate["threads"] == 3
    assert fake.specs["reference"]["candidate_tokenizer"] == str(s.model.parent / "tokenizer.json")
    engine = m["measurements"]["candidate"]["engine"]
    assert engine["engine"] == "onnxruntime" and engine["runtime_version"] == "1.32.0"
    assert engine["providers"] == ["CPUExecutionProvider"]
    notes = " ".join(m["limitations"])
    assert "onnxruntime's CPU execution provider, 3 threads" in notes
    assert "tokenizers library" in notes and "LiteRT-LM" not in notes.split("reference")[0]


def test_a_bge_onnx_file_runs_on_webgpu_with_the_gpu(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")  # the fakes' GPU readings are macOS's
    fake.gpu_device = GPU_WORKED
    s = _onnx_folder(tmp_path, fake)
    result = _verify(s, backend="gpu")
    m = result.manifest
    assert result.status is Status.PASSED, m["checks"]
    assert ("candidate", envs.ONNX_RUNTIME_WEBGPU.name) in fake.runs
    assert fake.specs["candidate"]["backend"] == "gpu"
    assert m["measurements"]["candidate"]["engine"]["backend_observed"] is True
    assert any("WebGPU plugin execution provider" in n for n in m["limitations"])


def test_a_bge_onnx_text_past_the_position_table_is_refused(fake, tmp_path):
    fake.onnx_extra_tokens = 600
    s = _bge_setup(tmp_path, "onnx")
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert "past the 512 positions" in _checks(result.manifest)["candidate embeddings"]["detail"]


@pytest.mark.parametrize(
    "kwargs, said",
    [
        ({"backend": "npu"}, "writes no NPU file"),
        ({"with_base": True}, "no such file of"),
    ],
)
def test_bge_refuses_what_has_no_file_of_it(fake, tmp_path, kwargs, said):
    result = _verify(_bge_setup(tmp_path), **kwargs)
    assert result.status is Status.FAILED_HARNESS
    assert said in json.dumps(result.manifest["checks"]) and fake.runs == []


def test_an_onnx_file_without_its_tokenizer_is_refused(fake, tmp_path):
    s = _bge_setup(tmp_path, "onnx")
    (s.model.parent / "tokenizer.json").unlink()
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS and fake.runs == []
    assert "no tokenizer.json" in json.dumps(result.manifest["checks"])


def test_an_onnx_file_for_an_embeddinggemma_2_reference_is_refused(fake, tmp_path):
    s = _setup(tmp_path)
    onnx = s.model.parent / "model.onnx"
    onnx.write_bytes(b"x")
    s.model = onnx
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS and fake.runs == []
    assert "does not write to ONNX" in json.dumps(result.manifest["checks"])


def _export_report(folder: Path, artifact: str, **changes: Any) -> None:
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": hash_file(p).removeprefix("sha256:")}
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != REPORT_NAME
    }
    report = {
        "schema": EMBEDDING_CONVERT_SCHEMA,
        "kind": EXPORT_KIND,
        "format": "onnx" if artifact.endswith(".onnx") else "litertlm",
        "precision": "int8",
        "modality": "text",
        "file": {"name": artifact, "sha256": hash_file(folder / artifact)},
        "files": files,
        "checkpoint": {"sha256": "sha256:c", "decision_sha256": "sha256:d"},
        "max_input_tokens": 512,
        "audit": {"ops": {"Add": 122, "MatMul": 24, "MatMulNBits": 72}},
    } | changes
    (folder / REPORT_NAME).write_text(json.dumps(report))


def test_convert_facts_read_an_export_report_of_this_file(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"graph")
    _export_report(tmp_path, "model.onnx")
    facts, source = convert_facts(tmp_path / "model.onnx")
    assert facts is not None and source == str(tmp_path / REPORT_NAME)
    assert (facts.format, facts.weights) == ("onnx", "int8")
    assert (facts.checkpoint_sha256, facts.decision_sha256) == ("sha256:c", "sha256:d")
    assert facts.max_input_tokens == 512
    assert facts.weight_ops == {"MatMul": 24, "MatMulNBits": 72}
    _export_report(tmp_path, "model.onnx", max_input_tokens=True, audit={"ops": {"MatMul": "9"}})
    facts, _ = convert_facts(tmp_path / "model.onnx")
    assert facts is not None and facts.max_input_tokens is None and facts.weight_ops == {}


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"format": "tflite"}, "records the format"),
        ({"modality": "image"}, "records the format"),
        ({"file": {"sha256": "sha256:other"}}, "describes another file"),
    ],
)
def test_convert_facts_refuse_an_export_report_they_cannot_believe(tmp_path, changes, said):
    (tmp_path / "model.onnx").write_bytes(b"graph")
    _export_report(tmp_path, "model.onnx", **changes)
    facts, why = convert_facts(tmp_path / "model.onnx")
    assert facts is None and said in why


def test_a_bge_file_converted_from_another_checkpoint_is_refused(fake, tmp_path):
    s = _bge_setup(tmp_path, "onnx")
    _export_report(s.model.parent, "model.onnx", checkpoint={"sha256": "sha256:other"})
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert "not converted from this reference" in json.dumps(result.manifest["checks"])


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"base_model_revision": "main"}, "not BAAI/bge-small-en-v1.5 at"),
        ({"prompt_name": "SentenceSimilarity"}, "the decider's prefix"),
    ],
)
def test_verify_holds_a_bge_record_to_its_family(fake, tmp_path, changes, said):
    s = _setup(
        tmp_path,
        record={
            "base_model": BGE,
            "base_model_revision": BGE_SMALL_EN_V15.revision,
            "prompt_name": "",
        }
        | changes,
    )
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert said in json.dumps(result.manifest["checks"])


def test_litert_int4_is_calibrated_on_drawn_training_rows_with_the_readback_rules(export, tmp_path):
    result = _export(tmp_path, "litertlm", recipes=("int8", "int4"))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    gptq = export.specs[0]["gptq"]
    assert gptq["readback"] == str(recipes.readback_recipe(embedding_encoder.INT4_RECIPE))
    assert gptq["batch"] == embedding_encoder.GPTQ_BATCH
    assert export.core_beside == [True]
    drawn = export.calibration[0]
    assert len(drawn) == embedding_encoder.CALIBRATION_ROWS == 256
    numbers = [int(t.split()[1]) for t in drawn]
    assert numbers == sorted(numbers) and len(set(numbers)) == 256 and max(numbers) > 255
    texts, _ = embedding_encoder.calibration_texts(tmp_path / "tuned" / "model")
    assert texts == drawn


def test_fewer_training_rows_than_the_draw_are_all_taken(tmp_path):
    model = _checkpoint(tmp_path, train_rows=20)
    texts, source = embedding_encoder.calibration_texts(model)
    assert texts == [f"train {i}" for i in range(20)]
    assert source == model.parent / embedding_encoder.TRAIN_ROWS


@pytest.mark.parametrize("fmt, recipes_asked", [("onnx", ("int4",)), ("litertlm", ("int8",))])
def test_only_litert_int4_reads_training_rows(export, tmp_path, fmt, recipes_asked):
    request = embedding_encoder.EncoderExportRequest(
        model=_checkpoint(tmp_path, train_rows=0),
        output_dir=tmp_path / "out",
        format=fmt,
        recipes=recipes_asked,
    )
    result = embedding_encoder.run_encoder_export(request, _record())
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert "gptq" not in export.specs[0] and export.core_beside == [False]


def test_litert_int4_without_training_rows_is_refused_before_anything_runs(export, tmp_path):
    request = embedding_encoder.EncoderExportRequest(
        model=_checkpoint(tmp_path, train_rows=0),
        output_dir=tmp_path / "out",
        format="litertlm",
    )
    result = embedding_encoder.run_encoder_export(request, _record())
    assert result.outcome is Outcome.FAILED and export.specs == []
    assert embedding_encoder.TRAIN_ROWS in result.checks.checks[0].detail


def test_the_gptq_groups_are_every_fully_connected_weight_of_a_layer_once():
    groups = _script_space("litertlm")["GPTQ_GROUPS"]
    assert groups[0] == ("query", "key", "value")
    flat = [name for group in groups for name in group]
    assert sorted(flat) == ["attn_out", "inter", "key", "out", "query", "value"]


def test_a_report_that_would_name_a_home_path_is_not_published(export, tmp_path):
    export.recipe_path = str(Path.home() / "rules" / "weight_only_wf16_afp32.json")
    result = _export(tmp_path, recipes=("fp16",))
    assert result.outcome is Outcome.FAILED
    assert "would name a local path" in json.dumps(result.checks.as_dict())
    assert not (tmp_path / "out" / "fp16").exists()


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_no_written_file_names_the_home_or_working_folders(export, tmp_path, fmt):
    result = _export(tmp_path, fmt)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    needles = [str(Path.home()).encode(), str(tmp_path).encode()]
    written = [p for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert written
    for path in written:
        assert not [n for n in needles if n in path.read_bytes()], path


def test_the_litert_script_records_a_rules_file_by_its_name_only():
    source = embedding_encoder.export_script("litertlm")
    assert '"quantizer": Path(argument).name if argument else None' in source
    assert '"quantizer": argument,' not in source


# ---------------------------------------------------------------------------
# The review round of 2026-12-25: input length, unusable vectors, held weights, the reference
# ---------------------------------------------------------------------------


def _numpy_torch() -> Any:
    """The two functions of torch `pool` calls, and a Module, over numpy arrays."""

    class Module:
        def __init__(self) -> None:
            pass

        def eval(self) -> Any:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

    def normalize(v: Any, p: int, dim: int) -> Any:
        return v / np.linalg.norm(v, axis=dim, keepdims=True)

    return types.SimpleNamespace(
        clamp=lambda x, min: np.maximum(x, min),
        nn=types.SimpleNamespace(
            Module=Module, functional=types.SimpleNamespace(normalize=normalize)
        ),
    )


def test_the_scripts_pooling_takes_the_first_token_or_the_masked_mean_in_numpy():
    pool = _script_space("onnx")["pool"]
    torch = _numpy_torch()
    hidden = np.array([[[3.0, 4.0], [1.0, 0.0], [9.0, 9.0]]])
    mask = np.array([[1, 1, 0]])
    assert pool(torch, hidden, mask, "cls", False).tolist() == [[3.0, 4.0]]
    assert pool(torch, hidden, mask, "cls", True) == pytest.approx(np.array([[0.6, 0.8]]))
    assert pool(torch, hidden, mask, "mean", False).tolist() == [[2.0, 2.0]]
    with pytest.raises(ValueError, match="no pooling named"):
        pool(torch, hidden, mask, "max", False)


def test_the_encoders_inputs_add_each_positions_row_and_the_first_token_type():
    space = _script_space("litertlm")
    embeddings = np.array([[[1.0, 1.0], [2.0, 2.0]]])
    positions = np.array([[10.0, 0.0], [0.0, 10.0], [99.0, 99.0]])
    token_type = np.array([0.5, -0.5])
    out = space["with_positions"](embeddings, positions, token_type)
    assert out.tolist() == [[[11.5, 0.5], [2.5, 11.5]]]


def test_the_padding_bias_is_minus_ten_thousand_on_padding_only():
    bias = _script_space("litertlm")["padding_bias"](np.array([[1.0, 1.0, 0.0]]))
    assert bias.shape == (1, 1, 1, 3)
    assert bias.reshape(-1).tolist() == [0.0, 0.0, -10000.0]


def test_the_litert_text_encoder_adds_the_token_type_row_and_masks_padding():
    space = _script_space("litertlm")
    torch = _numpy_torch()
    seen: list[Any] = []

    class Layer:
        def __call__(self, h: Any, attention_mask: Any) -> Any:
            seen.append(attention_mask)
            return (h * 2.0,)

    model = types.SimpleNamespace(
        embeddings=types.SimpleNamespace(
            word_embeddings=None,
            position_embeddings=types.SimpleNamespace(weight=np.array([[1.0, 0.0], [0.0, 1.0]])),
            token_type_embeddings=types.SimpleNamespace(
                weight=np.array([[0.0, 2.0], [50.0, 50.0]])
            ),
            LayerNorm=lambda h: h,
        ),
        encoder=types.SimpleNamespace(layer=[Layer()]),
    )
    _, encoder = space["graphs"](torch, model, {"pooling": "cls", "normalize": False})
    out = encoder(np.zeros((1, 2, 2)), np.array([[1.0, 0.0]]))
    assert out.tolist() == [[2.0, 4.0]]
    assert seen[0].reshape(-1).tolist() == [0.0, -10000.0]


def test_the_scripts_parity_fails_a_zero_or_non_finite_row_on_either_side():
    parity = _script_space("onnx")["parity"]
    ref = np.eye(3)
    good = parity(np, ref.copy(), ref, 0.99)
    assert good["within"] is True and good["unusable_rows"] == 0 and good["cos_min"] == 1.0
    zero = ref.copy()
    zero[2] = 0.0
    p = parity(np, zero, ref, 0.5)
    assert p["within"] is False and p["unusable_rows"] == 1 and p["cos_min"] is None
    bad_ref = ref.copy()
    bad_ref[0, 0] = np.nan
    assert parity(np, ref.copy(), bad_ref, 0.5)["within"] is False
    assert parity(np, ref[:2], ref, 0.5)["within"] is False


MASK = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]])


def test_the_padded_check_takes_the_least_cosine_and_none_for_an_unusable_row():
    check = _script_space("onnx")["padded_check"]
    alone = np.eye(3)
    batch = alone.copy()
    batch[1] = [0.0, 1.0, 1.0]
    said = check(np, batch, alone, MASK, 1e-3)
    assert said["cos_min"] == pytest.approx(1 / np.sqrt(2)) and said["unusable_rows"] == 0
    assert (said["padding"], said["lengths"], said["rows"]) == (3, [1, 2, 3], 3)
    # The scaled row's norm is sqrt(2): not unit length.
    assert said["norms"]["within"] is False
    assert said["norms"]["max_dev"] == pytest.approx(np.sqrt(2) - 1)
    batch[2] = np.nan
    nan = check(np, batch, alone, MASK, 1e-3)
    assert nan["unusable_rows"] == 1 and nan["cos_min"] is None
    assert check(np, alone, alone, MASK, None)["norms"] is None


def test_a_padded_batch_of_fewer_rows_than_texts_is_not_usable():
    # Codex's case: one row back for the texts given; the check is the texts', not the batch's.
    check = _script_space("onnx")["padded_check"]
    alone = np.eye(3)
    said = check(np, alone[:1], alone, MASK, 1e-3)
    assert said["unusable_rows"] is None and said["cos_min"] is None
    assert said["rows"] == 3 and said["shape"] == [[1, 3], [3, 3]]
    verdict = _verdict("onnx", "fp32", _parity(padded=said))
    assert verdict.outcome is Outcome.FAILED and "no usable vectors" in verdict.detail


def test_the_padded_batch_is_right_padded_with_its_mask():
    x, m, picked = _script_space("onnx")["padded_batch"](np, [[1, 2, 3], [4]], 0)
    assert x.tolist() == [[1, 2, 3], [4, 0, 0]] and m.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert picked == [0, 1]


def test_the_padded_batch_holds_texts_of_differing_lengths_when_the_first_are_equal():
    padded_rows = _script_space("onnx")["padded_rows"]
    ids = [[1, 2]] * 9 + [[1, 2, 3], [1], [1, 2]]
    # The first of each length, then the next in order: three lengths among eight.
    assert padded_rows(ids) == [0, 1, 2, 3, 4, 5, 9, 10]
    assert padded_rows([[1], [1, 2]], size=8) == [0, 1]
    with pytest.raises(ValueError, match="all one token length"):
        padded_rows([[1, 2]] * 9)


def test_a_padded_batch_without_padding_fails_the_verdict():
    for padded in (_padded(padding=0), _padded(lengths=[7]), _padded(padding=None)):
        verdict = _verdict("onnx", "fp32", _parity(padded=padded))
        assert verdict.outcome is Outcome.FAILED and "holds no padding" in verdict.detail


@pytest.mark.parametrize(
    "fmt, part",
    [
        ("onnx", "texts"),
        ("onnx", "long"),
        ("onnx", "padded"),
        ("litertlm", "texts"),
        ("litertlm", "long"),
    ],
)
def test_vectors_that_are_not_unit_length_fail_the_verdict(fmt, part):
    scaled = {"max_dev": 6.0, "tolerance": 1e-3, "within": False}
    parity = _parity(fmt)
    if part == "texts":
        parity["norms"] = scaled
    elif part == "long":
        parity["inputs"]["long"] = parity["inputs"]["long"] | {"norms": scaled}
    else:
        parity["padded"] = _padded(norms=scaled)
    verdict = _verdict(fmt, "fp32", parity)
    assert verdict.outcome is Outcome.FAILED and "not unit length" in verdict.detail
    # A family whose modules do not normalise is not held to it.
    assert _verdict(fmt, "fp32", parity, normalize=False).outcome is Outcome.PASSED
    missing = _parity(fmt, norms=None)
    assert _verdict(fmt, "fp32", missing).outcome is Outcome.FAILED


def test_codexs_scaled_reference_passes_the_cosine_and_fails_the_norms():
    space = _script_space("onnx")
    ref = np.eye(4)[:3]
    got = 7.0 * ref
    one = space["parity"](np, got, ref, 0.9999)
    assert one["within"] is True and one["cos_min"] == 1.0 and one["max_abs"] == 6.0
    norms = space["unit_norms"](np, got, 1e-3)
    assert norms == {"max_dev": 6.0, "tolerance": 1e-3, "within": False}
    assert space["unit_norms"](np, ref, 1e-3)["within"] is True
    assert space["unit_norms"](np, ref * (1 + 1.5e-3), 1e-3)["within"] is False
    assert space["unit_norms"](np, np.zeros((0, 4)), 1e-3)["within"] is False
    assert space["unit_norms"](np, np.full((1, 4), np.nan), 1e-3) == {
        "max_dev": None,
        "tolerance": 1e-3,
        "within": False,
    }


def test_the_export_reads_sentence_transformers_vectors_only_for_the_same_ids(tmp_path):
    reference = _script_space("onnx")["reference"]
    vectors = np.arange(12.0).reshape(3, 4)
    np.save(tmp_path / "v.npy", vectors)
    (tmp_path / "ids.json").write_text(json.dumps([[101, 1, 102], [101, 2, 102], [101, 9, 102]]))
    spec = {"reference": {"vectors": str(tmp_path / "v.npy"), "ids": str(tmp_path / "ids.json")}}
    ref, long_ref, long_ids = reference(np, spec, [[101, 1, 102], [101, 2, 102]])
    assert ref.tolist() == vectors[:2].tolist() and long_ref.tolist() == vectors[2].tolist()
    assert long_ids == [101, 9, 102]
    with pytest.raises(ValueError, match="other ids than sentence-transformers' for 1 of 2"):
        reference(np, spec, [[101, 1, 102], [101, 3, 102]])
    with pytest.raises(ValueError, match="holds 3 vectors for 1 texts"):
        reference(np, spec, [[101, 1, 102]])


def _sized_text() -> Any:
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(embedding_encoder.REFERENCE_SCRIPT, space)
    return space["sized_text"]


def _words(text: str) -> int:
    """A tokenizer of one token per word, with two special tokens."""
    return len(text.split()) + 2


def _decode(ids: list[int]) -> str:
    return " ".join(f"w{i}" for i in ids)


def test_the_long_input_is_cut_from_ids_to_at_most_its_length():
    sized_text = _sized_text()
    pool = list(range(5))
    long = sized_text(_words, _decode, pool, "p: ", 10, over=False)
    # "p:" and two special tokens: seven ids, the pool cycled.
    assert long == "w0 w1 w2 w3 w4 w0 w1" and _words("p: " + long) == 10
    over = sized_text(_words, _decode, pool, "p: ", 12, over=True)
    assert over == "w0 w1 w2 w3 w4 w0 w1 w2 w3" and _words("p: " + over) == 12
    assert sized_text(_words, _decode, [], "", 10, over=False) is None
    assert sized_text(_words, _decode, [], "", 10, over=True) is None


def test_two_texts_each_under_the_model_give_a_long_input_under_it():
    # Codex's case: two held-out texts of 270 tokens each. Joining them crossed 512 before the
    # old probe stopped; the ids cut stops at the long input's length.
    sized_text = _sized_text()
    pool = list(range(270)) + list(range(1000, 1270))
    long = sized_text(_words, _decode, pool, "", 300, over=False)
    assert _words(long) == 300
    over = sized_text(_words, _decode, pool, "", 600, over=True)
    assert _words(over) == 600


def test_the_long_input_never_passes_its_length_when_a_cut_jumps():
    # A decoded id that re-tokenizes into more than one token: the cut keeps the last text
    # at or under the length, never the one past it.
    sized_text = _sized_text()

    def count(text: str) -> int:
        return sum(3 if w == "w9" else 1 for w in text.split())

    long = sized_text(count, _decode, [1, 2, 9, 4], "", 4, over=False)
    assert long == "w1 w2" and count(long) == 2
    assert sized_text(count, _decode, [9], "", 2, over=False) is None


def test_the_reference_script_cuts_the_long_inputs_from_ids_either_side_of_the_limit():
    source = embedding_encoder.REFERENCE_SCRIPT
    assert 'sized_text(count, decode, pool, prefix, spec["long_tokens"], over=False)' in source
    assert 'sized_text(count, decode, pool, prefix, spec["over_tokens"], over=True)' in source
    assert 'if not spec["long_tokens"] <= limit < spec["over_tokens"]:' in source
    assert "joined_to" not in source


def _fake_onnx(monkeypatch) -> None:
    onnx = types.ModuleType("onnx")
    names = {1: "FLOAT", 10: "FLOAT16"}
    onnx.TensorProto = types.SimpleNamespace(  # type: ignore[attr-defined]
        DataType=types.SimpleNamespace(Name=names.__getitem__)
    )
    helper = types.SimpleNamespace(get_attribute_value=lambda a: a.value)
    onnx.helper = helper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    monkeypatch.setitem(sys.modules, "onnx.helper", helper)


def _node(op: str, inputs: list[str], outputs: list[str], **attrs: Any) -> Any:
    attribute = [types.SimpleNamespace(name=k, value=v) for k, v in attrs.items()]
    return types.SimpleNamespace(op_type=op, input=inputs, output=outputs, attribute=attribute)


def test_onnx_weights_are_counted_by_the_initializer_each_matmul_reads(monkeypatch):
    _fake_onnx(monkeypatch)
    weight_types = _script_space("onnx")["weight_types"]
    graph = types.SimpleNamespace(
        initializer=[
            types.SimpleNamespace(name="w32", data_type=1),
            types.SimpleNamespace(name="w16", data_type=10),
        ],
        node=[
            _node("Transpose", ["w32"], ["w32t"]),
            _node("MatMul", ["x", "w32t"], ["a"]),
            _node("Cast", ["w16"], ["w16f"]),
            _node("MatMul", ["x", "w16f"], ["b"]),
            # Attention: a key transposed, and a value, both activations.
            _node("Transpose", ["k"], ["kt"]),
            _node("MatMul", ["q", "kt"], ["s"]),
            _node("MatMul", ["s", "v"], ["c"]),
            _node("MatMulNBits", ["x", "packed", "scales"], ["d"], bits=4),
        ],
    )
    assert weight_types(types.SimpleNamespace(graph=graph)) == {
        "FLOAT": 1,
        "FLOAT16": 1,
        "MatMulNBits:4": 1,
    }


class _Flat:
    """Just enough of a .tflite flatbuffer's accessors for `tensor_types` and `weight_audit`."""

    class Tensor:
        def __init__(self, buffer: int, kind: int) -> None:
            self.buffer, self.kind = buffer, kind

        def Buffer(self) -> int:  # noqa: N802 -- the flatbuffer's accessor names
            return self.buffer

        def Type(self) -> int:  # noqa: N802
            return self.kind

    class Op:
        def __init__(self, code: int, inputs: list[int], outputs: list[int]) -> None:
            self.code, self.inputs, self.outputs = code, inputs, outputs

        def OpcodeIndex(self) -> int:  # noqa: N802
            return self.code

        def InputsLength(self) -> int:  # noqa: N802
            return len(self.inputs)

        def Inputs(self, k: int) -> int:  # noqa: N802
            return self.inputs[k]

        def OutputsLength(self) -> int:  # noqa: N802
            return len(self.outputs)

        def Outputs(self, k: int) -> int:  # noqa: N802
            return self.outputs[k]

    class Sub:
        def __init__(self, tensors: list[Any], ops: list[Any]) -> None:
            self.tensors, self.ops = tensors, ops

        def TensorsLength(self) -> int:  # noqa: N802
            return len(self.tensors)

        def Tensors(self, t: int) -> Any:  # noqa: N802
            return self.tensors[t]

        def OperatorsLength(self) -> int:  # noqa: N802
            return len(self.ops)

        def Operators(self, o: int) -> Any:  # noqa: N802
            return self.ops[o]

    class Buf:
        def __init__(self, size: int) -> None:
            self.size = size

        def DataLength(self) -> int:  # noqa: N802
            return self.size

        def Size(self) -> int:  # noqa: N802
            return self.size

    class Code:
        def __init__(self, code: int) -> None:
            self.code = code

        def BuiltinCode(self) -> int:  # noqa: N802
            return self.code

        def DeprecatedBuiltinCode(self) -> int:  # noqa: N802
            return self.code

    class Model:
        def __init__(self, subs: list[Any], buffers: list[int], codes: list[int]) -> None:
            self.subs = subs
            self.buffers = [_Flat.Buf(n) for n in buffers]
            self.codes = [_Flat.Code(c) for c in codes]

        def SubgraphsLength(self) -> int:  # noqa: N802
            return len(self.subs)

        def Subgraphs(self, g: int) -> Any:  # noqa: N802
            return self.subs[g]

        def Buffers(self, i: int) -> Any:  # noqa: N802
            return self.buffers[i]

        def OperatorCodes(self, i: int) -> Any:  # noqa: N802
            return self.codes[i]


FLAT_SCHEMA = types.SimpleNamespace(
    TensorType=types.SimpleNamespace(FLOAT32=0, FLOAT16=1, INT8=9, INT4=17),
    BuiltinOperator=types.SimpleNamespace(DEQUANTIZE=6, FULLY_CONNECTED=9),
)


def _two_signatures() -> Any:
    """Two signatures sharing their buffers: an INT8 weight read by a FULLY_CONNECTED, a FLOAT16
    one read through a DEQUANTIZE, and a float32 bias."""
    t = _Flat.Tensor

    def sub() -> Any:
        tensors = [t(0, 0), t(1, 9), t(2, 1), t(0, 0), t(3, 0)]
        ops = [_Flat.Op(0, [0, 1, 4], [0]), _Flat.Op(1, [2], [3]), _Flat.Op(0, [0, 3], [0])]
        return _Flat.Sub(tensors, ops)

    return _Flat.Model([sub(), sub()], [0, 100, 50, 10], [9, 6])


def test_litert_constants_are_counted_once_per_buffer():
    space = _script_space("litertlm")
    space["flatbuffer"] = lambda path: (FLAT_SCHEMA, _two_signatures())
    assert space["tensor_types"]("x.tflite") == {
        "constants": {"FLOAT16": 1, "FLOAT32": 1, "INT8": 1},
        "bytes": {"FLOAT16": 50, "FLOAT32": 10, "INT8": 100},
    }


def test_litert_weights_are_each_fully_connected_weight_through_its_dequantize():
    space = _script_space("litertlm")
    space["flatbuffer"] = lambda path: (FLAT_SCHEMA, _two_signatures())
    assert space["weight_audit"]("x.tflite") == {
        "weights": {"FLOAT16": 1, "INT8": 1},
        "largest_constant": "INT8",
    }


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
@pytest.mark.parametrize("recipe", embedding_encoder.PRECISIONS)
def test_a_file_holding_every_weight_in_its_recipes_type_has_no_problem(fmt, recipe):
    assert embedding_encoder.weights_problem(fmt, recipe, _weights(fmt, recipe), 72) is None


@pytest.mark.parametrize(
    "fmt, recipe, audit, linears, said",
    [
        # A quantizer that skipped every weight: a float graph under an integer name.
        ("onnx", "int8", _weights("onnx", "fp32"), 72, "not all MatMulNBits:8"),
        ("onnx", "int4", _weights("onnx", "int8"), 72, "not all MatMulNBits:4"),
        ("onnx", "int8", {"weights": {"MatMulNBits:8": 71, "FLOAT": 1}}, 72, "not all"),
        ("onnx", "fp16", _weights("onnx", "fp16", 71), 72, "not all FLOAT16"),
        ("litertlm", "fp16", _weights("litertlm", "fp32"), 72, "not all FLOAT16"),
        ("litertlm", "int8", _weights("litertlm", "fp32"), 72, "not all INT8"),
        (
            "litertlm",
            "int8",
            {**_weights("litertlm", "int8"), "embedder": {"largest_constant": "FLOAT32"}},
            72,
            "token table as 'FLOAT32'",
        ),
        ("onnx", "fp32", _weights("onnx", "fp32"), None, "counts no fully connected"),
        ("onnx", "fp32", _weights("onnx", "fp32"), True, "counts no fully connected"),
        ("onnx", "fp32", None, 72, "not all FLOAT"),
    ],
)
def test_a_file_not_holding_its_recipes_weights_is_named(fmt, recipe, audit, linears, said):
    problem = embedding_encoder.weights_problem(fmt, recipe, audit, linears)
    assert problem is not None and said in problem, problem


def test_a_file_whose_weights_are_not_its_recipes_is_not_published(export, tmp_path):
    export.record_changes = {"int8": {"audit": _weights("onnx", "fp32")}}
    result = _export(tmp_path, recipes=("fp32", "int8"))
    assert result.outcome is Outcome.FAILED
    checks = {c.name: c for c in result.checks.checks}
    assert checks["embedding onnx build int8"].outcome is Outcome.FAILED
    assert "the file is not int8" in checks["embedding onnx build int8"].detail
    assert not (tmp_path / "out" / "int8").exists() and (tmp_path / "out" / "fp32").is_dir()


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_the_export_is_given_the_tokenizer_uncut_and_the_reference_at_the_models_length(
    export, tmp_path, fmt
):
    result = _export(tmp_path, fmt, recipes=("fp32",))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    (seen,) = export.tokenizers_seen
    assert seen["truncation"] is None and seen["padding"] is None
    (ref,) = export.reference_specs
    assert ref["max_input_tokens"] == 512 and ref["modules"] == [
        "Transformer",
        "Pooling",
        "Normalize",
    ]
    assert (ref["long_tokens"], ref["over_tokens"]) == (300, 600)
    given = export.specs[0]["reference"]
    assert given["long_tokens"] == 298 and given["over_tokens"] == 620
    assert given["vectors"] == ref["vectors"] and given["ids"] == ref["ids"]
    # The checkpoint itself is left as tune wrote it.
    checkpoint = json.loads((tmp_path / "tuned/model/tokenizer.json").read_text())
    assert checkpoint == CUT_TOKENIZER


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"ok": False, "reason": "boom"}, "the reference stopped: boom"),
        ({"max_seq_length": 128}, "max_seq_length 128, not the model's 512"),
        ({"rows": 2}, "embedded 2 texts, not 3"),
        ({"long": {"text": "x", "tokens": 130}}, "long input is 130 tokens, not 284 to 300"),
        ({"long": {"text": "x", "tokens": 283}}, "long input is 283 tokens"),
        ({"long": {"text": "x", "tokens": 301}}, "long input is 301 tokens"),
        ({"over": {"text": "x", "tokens": 513}}, "not 600 or more"),
        ({"over": {"text": "x", "tokens": 599}}, "not 600 or more"),
        ({"over": {"tokens": 600}}, "no long inputs' texts"),
    ],
)
def test_a_reference_that_cannot_stand_for_the_checkpoint_stops_the_export(
    export, tmp_path, changes, said
):
    export.reference_changes = changes
    result = _export(tmp_path, recipes=("fp32",))
    assert result.outcome is Outcome.FAILED and export.specs == []
    checks = {c.name: c for c in result.checks.checks}
    assert said in checks[embedding_encoder.REFERENCE_CHECK].detail
    assert result.folders == {}


def test_a_long_input_the_file_cuts_is_not_published(export, tmp_path):
    cut = _inputs("litertlm")
    cut["long"] = {"tokens": None, "cos": 0.92, "within": False}
    cut["over"] = {"tokens": None, "refused": None}
    export.record_changes = {"fp32": {"parity": {"inputs": cut}}}
    result = _export(tmp_path, "litertlm", recipes=("fp32", "fp16"))
    assert result.outcome is Outcome.FAILED and sorted(result.folders) == ["fp16"]
    checks = {c.name: c for c in result.checks.checks}
    assert "cuts or garbles a long input" in checks["embedding litertlm parity fp32"].detail


def test_litert_parity_runs_on_the_threads_verify_runs_litert_on(export, tmp_path, monkeypatch):
    asked: list[Any] = []

    def threads(requested: int | None) -> Any:
        asked.append(requested)
        return types.SimpleNamespace(used=1)

    monkeypatch.setattr(embedding_encoder.devices, "runtime_cpu_threads", threads)
    result = _export(tmp_path, "litertlm", recipes=("fp32",))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert export.specs[0]["cpu_threads"] == 1 and asked == [embedding_encoder.REFERENCE_THREADS]


def test_the_litert_script_runs_the_engine_on_the_threads_it_is_given():
    source = embedding_encoder.export_script("litertlm")
    assert "thread_count=4" not in source
    assert "litert_lm.Backend.CPU(thread_count=threads)" in source


# -- the tokenizer files ---------------------------------------------------------------------


def _cut_checkpoint(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tokenizer.json").write_text(json.dumps(CUT_TOKENIZER))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 128, "do_lower_case": True})
    )
    (folder / "vocab.txt").write_text("[PAD]\n[CLS]\n")
    return folder


def test_the_tokenizer_is_written_uncut_at_the_models_length(tmp_path):
    source = _cut_checkpoint(tmp_path / "ckpt")
    assert embedding_tokenizer.cut_problem(source, 512) is not None
    written = embedding_tokenizer.write_uncut(source, tmp_path / "out", 512)
    assert written == ["tokenizer.json", "tokenizer_config.json", "vocab.txt"]
    shipped = json.loads((tmp_path / "out" / "tokenizer.json").read_text())
    assert shipped == CUT_TOKENIZER | {"truncation": None, "padding": None}
    config = json.loads((tmp_path / "out" / "tokenizer_config.json").read_text())
    assert config == {"model_max_length": 512, "do_lower_case": True}
    assert (tmp_path / "out" / "vocab.txt").read_text() == "[PAD]\n[CLS]\n"
    assert embedding_tokenizer.cut_problem(tmp_path / "out", 512) is None
    # The source is left alone; written over itself, it is uncut in place.
    assert json.loads((source / "tokenizer.json").read_text()) == CUT_TOKENIZER
    embedding_tokenizer.write_uncut(source, source, 512)
    assert embedding_tokenizer.cut_problem(source, 512) is None
    assert (source / "vocab.txt").read_text() == "[PAD]\n[CLS]\n"


@pytest.mark.parametrize(
    "tokenizer, config, said",
    [
        ({"truncation": {"max_length": 128}, "padding": None}, None, "truncates"),
        ({"truncation": None, "padding": {"strategy": "BatchLongest"}}, None, "pads"),
        ({"truncation": None, "padding": None}, {"model_max_length": 128}, "model_max_length 128"),
        ({"truncation": None, "padding": None}, {}, "model_max_length None"),
        (["not", "an", "object"], None, "not a JSON object"),
        (None, None, "could not be read"),
    ],
)
def test_a_tokenizer_that_would_cut_a_text_is_named(tmp_path, tokenizer, config, said):
    if tokenizer is not None:
        (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    if config is not None:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    problem = embedding_tokenizer.cut_problem(tmp_path, 512)
    assert problem is not None and said in problem, problem


def test_writing_a_tokenizer_from_a_folder_without_one_is_refused(tmp_path):
    with pytest.raises(embedding_tokenizer.TokenizerFileError, match="no tokenizer.json"):
        embedding_tokenizer.write_uncut(tmp_path, tmp_path / "out", 512)
    (tmp_path / "tokenizer.json").write_text("{")
    with pytest.raises(embedding_tokenizer.TokenizerFileError, match="could not be read"):
        embedding_tokenizer.write_uncut(tmp_path, tmp_path / "out", 512)


# -- verify ----------------------------------------------------------------------------------


def test_the_encoder_reference_runs_at_the_length_it_is_given(fake, tmp_path):
    assert '    st.max_seq_length = spec["max_seq_length"]\n' in ENCODER_REFERENCE_SCRIPT
    assert "st.max_seq_length = spec" not in REFERENCE_SCRIPT
    result = _verify(_bge_setup(tmp_path))
    assert result.status is Status.PASSED, result.manifest["checks"]
    assert fake.specs["reference"]["max_seq_length"] == 512


def test_an_embeddinggemma_2_reference_is_given_no_length(fake, tmp_path):
    assert _verify(_setup(tmp_path)).status is Status.PASSED
    assert "max_seq_length" not in fake.specs["reference"]


def test_onnx_ids_other_than_the_checkpoints_fail_the_run(fake, tmp_path):
    fake.onnx_ids_differ = 1
    s = _bge_setup(tmp_path, "onnx")
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    detail = _checks(result.manifest)["candidate embeddings"]["detail"]
    # Every training and held-out text of the fixture, one of them given other ids.
    texts = 12 * len(verify_tests.OPTIONS) + verify_tests.HELDOUT_ROWS
    assert f"for {texts - 1} of {texts} texts only" in detail
    assert ("candidate", envs.ONNX_RUNTIME.name) not in fake.runs


def _onnx_folder(tmp_path: Path, fake: Any) -> Any:
    s = _bge_setup(tmp_path, "onnx")
    (s.model.parent / "tokenizer.json").write_text(json.dumps({"truncation": None}))
    (s.model.parent / "vocab.txt").write_text("[PAD]\n")
    _export_report(
        s.model.parent,
        "model.onnx",
        checkpoint={
            "sha256": hash_file(s.reference / "model.safetensors"),
            "decision_sha256": None,
        },
    )
    return s


def test_an_onnx_folder_whose_files_are_its_reports_passes(fake, tmp_path):
    s = _onnx_folder(tmp_path, fake)
    result = _verify(s)
    assert result.status is Status.PASSED, result.manifest["checks"]


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda folder: (folder / "tokenizer.json").write_text("{}"), "it was changed"),
        (lambda folder: (folder / "vocab.txt").write_text("[UNK]\n"), "it was changed"),
        (lambda folder: (folder / "vocab.txt").unlink(), "there is no"),
    ],
)
def test_an_onnx_folder_whose_tokenizer_was_changed_is_refused(fake, tmp_path, change, said):
    s = _onnx_folder(tmp_path, fake)
    change(s.model.parent)
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert said in _checks(result.manifest)["candidate embeddings"]["detail"]
    assert fake.runs == []


def test_an_onnx_report_without_the_tokenizers_digest_is_refused(fake, tmp_path):
    s = _onnx_folder(tmp_path, fake)
    report = json.loads((s.model.parent / REPORT_NAME).read_text())
    del report["files"]["tokenizer.json"]
    (s.model.parent / REPORT_NAME).write_text(json.dumps(report))
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert "records no sha256 of the tokenizer.json" in json.dumps(result.manifest["checks"])


def test_a_report_of_another_format_than_the_files_is_refused(fake, tmp_path):
    s = _onnx_folder(tmp_path, fake)
    report = json.loads((s.model.parent / REPORT_NAME).read_text())
    (s.model.parent / REPORT_NAME).write_text(json.dumps(report | {"format": "litertlm"}))
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS
    assert "records a litertlm file, and" in json.dumps(result.manifest["checks"])


def test_convert_facts_carry_an_export_reports_file_digests(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"graph")
    (tmp_path / "tokenizer.json").write_text("{}")
    _export_report(tmp_path, "model.onnx")
    facts, _ = convert_facts(tmp_path / "model.onnx")
    assert facts is not None
    assert facts.files == {
        "model.onnx": hash_file(tmp_path / "model.onnx").removeprefix("sha256:"),
        "tokenizer.json": hash_file(tmp_path / "tokenizer.json").removeprefix("sha256:"),
    }


def _onnx_engine(monkeypatch, tmp_path, rows: list[list[int]], backend: str = "cpu") -> Any:
    """ONNX_ENGINE_SCRIPT's main on a fake onnxruntime that records what it is fed."""
    fed: list[dict[str, Any]] = []

    class Session:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def get_providers(self) -> list[str]:
            return ["WebGpuExecutionProvider"] if backend == "gpu" else ["CPUExecutionProvider"]

        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            fed.append(feeds)
            return [np.full((1, 4), 0.5)]

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = types.SimpleNamespace  # type: ignore[attr-defined]
    ort.InferenceSession = Session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(ONNX_ENGINE_SCRIPT, space)
    space["cpu_report"] = lambda: {}
    space["device_report"] = lambda: {}
    (tmp_path / "ids.json").write_text(json.dumps(rows))
    spec = {
        "model": "m.onnx",
        "ids": str(tmp_path / "ids.json"),
        "backend": backend,
        "threads": 2,
        "output": "sentence_embedding",
        "out": str(tmp_path / "out.npy"),
        "report": str(tmp_path / "report.json"),
        "profile_prefix": str(tmp_path / "profile"),
        "max_input_tokens": 4,
        "weight_ops": {"MatMul": 2},
        "unit_tolerance": 1e-3,
        "embedding_dim": 4,
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "spec.json")])
    return space, fed


def test_the_onnx_engine_feeds_each_texts_ids_with_every_token_attended(monkeypatch, tmp_path):
    rows = [[101, 7, 8, 102], [101, 9, 102]]
    space, fed = _onnx_engine(monkeypatch, tmp_path, rows)
    assert space["main"]() == 0
    assert [f["input_ids"].tolist() for f in fed] == [[row] for row in rows]
    assert [f["attention_mask"].tolist() for f in fed] == [[[1] * len(row)] for row in rows]
    assert [f["input_ids"].dtype for f in fed] == [np.int64, np.int64]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["rows"] == 2 and report["placement"] is None


def test_placement_counts_each_providers_operators_from_the_profile():
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(ONNX_ENGINE_SCRIPT, space)

    def event(op: str, provider: str, name: str = "_kernel_time") -> dict[str, Any]:
        return {"cat": "Node", "name": f"n{name}", "args": {"op_name": op, "provider": provider}}

    events = [
        event("MatMul", "WebGpuExecutionProvider"),
        event("MatMul", "WebGpuExecutionProvider"),
        event("Shape", "CPUExecutionProvider"),
        event("MatMul", "CPUExecutionProvider", "_fence_before"),
        {"cat": "Session", "name": "model_run", "args": {}},
    ]
    placed = space["placement_of"](events)
    assert placed == {
        "CPUExecutionProvider": {"Shape": 1},
        "WebGpuExecutionProvider": {"MatMul": 2},
    }
    assert space["off_gpu"](placed) == {}
    moved = placed | {"CPUExecutionProvider": {"Shape": 1, "MatMulNBits": 3}}
    assert space["off_gpu"](moved) == {"CPUExecutionProvider": {"MatMulNBits": 3}}


@pytest.mark.parametrize(
    "placed, refused",
    [
        ({"WebGpuExecutionProvider": {"MatMul": 2}, "CPUExecutionProvider": {"Shape": 1}}, None),
        (
            {"WebGpuExecutionProvider": {"Add": 2}, "CPUExecutionProvider": {"MatMul": 1}},
            "ran weight operators elsewhere",
        ),
        ({"CPUExecutionProvider": {"Add": 1}}, "not the graph's {'MatMul': 2}"),
        # Codex's case: WebGPU nodes and no weight operator recorded at all.
        (
            {"WebGpuExecutionProvider": {"Add": 2}, "CPUExecutionProvider": {"Shape": 1}},
            "shows {'MatMul': 0, 'MatMulNBits': 0} weight operators on WebGPU",
        ),
        ({"WebGpuExecutionProvider": {"MatMul": 1}}, "not the graph's {'MatMul': 2}"),
        ({"WebGpuExecutionProvider": {"MatMul": 3}}, "not the graph's {'MatMul': 2}"),
    ],
)
def test_a_gpu_run_with_a_weight_operator_off_webgpu_is_refused(
    monkeypatch, tmp_path, placed, refused
):
    space, fed = _onnx_engine(monkeypatch, tmp_path, [[101, 102]], backend="gpu")
    space["session_for"] = lambda ort, spec, options=None: sys.modules[
        "onnxruntime"
    ].InferenceSession()
    space["placement"] = lambda ort, spec, row: placed
    code = space["main"]()
    report = json.loads((tmp_path / "report.json").read_text())
    if refused:
        assert code == space["REFUSED_EXIT"] and refused in report["error"], report["error"]
        assert fed == []
    else:
        assert code == 0 and report["placement"] == placed


def test_the_placement_check_needs_every_weight_operator_the_audit_counts():
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(ONNX_ENGINE_SCRIPT, space)
    problem = space["placement_problem"]
    on = {"WebGpuExecutionProvider": {"MatMul": 24, "MatMulNBits": 72}}
    assert problem(on, {"MatMul": 24, "MatMulNBits": 72}) is None
    assert "not the graph's" in problem(on, {"MatMul": 24, "MatMulNBits": 73})
    assert "counts no weight operators" in problem(on, {})
    assert "counts no weight operators" in problem(on, {"MatMul": 0})
    assert space["WEIGHT_OPS"] == embedding_verify.WEIGHT_OPS


def test_the_onnx_engine_refuses_a_text_past_the_files_limit_before_any_session(
    monkeypatch, tmp_path
):
    space, fed = _onnx_engine(monkeypatch, tmp_path, [[101, 1, 2, 102], [101, 1, 2, 3, 102]])
    opened: list[Any] = []
    space["session_for"] = lambda *a, **k: opened.append(a)
    assert space["main"]() == space["REFUSED_EXIT"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert "1 texts are past the 4 tokens the file takes (rows [1])" in report["error"]
    assert opened == [] and fed == []


def test_a_bge_onnx_gpu_run_records_where_its_nodes_ran(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")  # the fakes' GPU readings are macOS's
    fake.gpu_device = GPU_WORKED
    s = _onnx_folder(tmp_path, fake)
    result = _verify(s, backend="gpu")
    assert result.status is Status.PASSED, result.manifest["checks"]
    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert engine["placement"] == {"WebGpuExecutionProvider": {"MatMul": 96}}
    candidate = fake.specs["candidate"]
    assert candidate["profile_prefix"].endswith("candidate-placement")
    # The runner is given the audit's weight operators and the file's limit.
    assert candidate["weight_ops"] == {"MatMul": 24, "MatMulNBits": 72}
    assert candidate["max_input_tokens"] == 512
    assert any(
        "each MatMul and MatMulNBits convert's audit counts in the graph ran on it" in n
        for n in result.manifest["limitations"]
    )


@pytest.mark.parametrize("ops", [{}, {"Add": 3}, {"MatMul": 0}])
def test_a_gpu_run_of_an_onnx_file_whose_audit_counts_no_weights_is_refused(
    fake, tmp_path, monkeypatch, ops
):
    monkeypatch.setattr(sys, "platform", "darwin")  # the fakes' GPU readings are macOS's
    fake.gpu_device = GPU_WORKED
    s = _onnx_folder(tmp_path, fake)
    report = json.loads((s.model.parent / REPORT_NAME).read_text())
    (s.model.parent / REPORT_NAME).write_text(json.dumps(report | {"audit": {"ops": ops}}))
    result = _verify(s, backend="gpu")
    assert result.status is Status.FAILED_HARNESS and fake.runs == []
    assert "records no MatMul or MatMulNBits" in json.dumps(result.manifest["checks"])


def test_a_gpu_run_of_an_untied_onnx_file_is_refused(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")  # the fakes' GPU readings are macOS's
    fake.gpu_device = GPU_WORKED
    result = _verify(_bge_setup(tmp_path, "onnx"), backend="gpu")
    assert result.status is Status.FAILED_HARNESS and fake.runs == []
    assert "records no MatMul or MatMulNBits" in json.dumps(result.manifest["checks"])


@pytest.mark.parametrize("recorded", [None, 128, 513])
def test_an_onnx_file_recording_another_limit_than_the_models_is_refused(fake, tmp_path, recorded):
    s = _onnx_folder(tmp_path, fake)
    report = json.loads((s.model.parent / REPORT_NAME).read_text())
    (s.model.parent / REPORT_NAME).write_text(json.dumps(report | {"max_input_tokens": recorded}))
    result = _verify(s)
    assert result.status is Status.FAILED_HARNESS and fake.runs == []
    assert f"records the file takes {recorded!r} tokens, not the 512" in json.dumps(
        result.manifest["checks"]
    )


# -- the family's name in every message ------------------------------------------------------


@pytest.mark.parametrize("model", [BGE, EMBEDDING_GEMMA_2.model])
def test_prepare_names_the_embedding_model_it_refuses_a_decision_for(model):
    from litetune import prepare

    ranking = types.SimpleNamespace(type="ranking", none_option=None)
    said = prepare.embedding_decision_refusal(cast(Any, ranking), model)
    assert said is not None and f". {model} is trained for a choice question" in said
    assert (prepare.IMAGE_RECIPE_TOO in said) is (model != BGE)
    abstains = types.SimpleNamespace(type="choice", none_option="other")
    none = prepare.embedding_decision_refusal(cast(Any, abstains), model)
    assert none is not None and (prepare.IMAGE_RECIPE_TOO in none) is (model != BGE)
    assert prepare.EMBEDDING_NOT_A_DECISION.format(model=model).startswith(f"{model} is trained")


def test_embeddinggemma_2s_refusals_read_as_they_did():
    from litetune import prepare

    ranking = types.SimpleNamespace(type="ranking", none_option=None)
    assert prepare.embedding_decision_refusal(cast(Any, ranking)) == (
        "the decision is a ranking question. google/embeddinggemma-2 is trained for a choice "
        "question only: the text recipe was measured on that type, the image recipe follows the "
        "same rule, and it is the one flutter_edge_ai's embedding decider answers"
    )


def test_prepare_refuses_non_decision_rows_naming_bge(tmp_path):
    from litetune import prepare

    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"prompt": "a", "completion": "b"}) + "\n")
    with pytest.raises(prepare.PrepareError) as raised:
        prepare.prepare(
            prepare.PrepareRequest(
                data=rows, output_dir=tmp_path / "out", context_length=512, base_model=BGE
            )
        )
    assert str(raised.value).startswith(f"{BGE} is trained by litetune on a decision only")


# -- the scripts' long inputs ----------------------------------------------------------------


class InvalidArgument(Exception):
    """onnxruntime's error type of that name."""


class LiteRtLmError(Exception):
    """litert_lm's error type of that name."""


ONNX_OVER = "Non-zero status code returned while running Expand node. Status Message: invalid "
ONNX_OVER += "expand shape"


def _onnx_inputs_spec(**changes: Any) -> dict[str, Any]:
    return {
        "prefix": "p: ",
        "reference": {"long_text": "a", "over_text": "a b c d e"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["onnx"]),
        "max_input_tokens": 4,
        "unit_tolerance": 1e-3,
        "embedding_dim": 2,
    } | changes


class _Shipped:
    def encode(self, text: str) -> Any:
        return types.SimpleNamespace(ids=[101, *range(len(text.split())), 102])


def _past_four(error: Exception) -> Any:
    fed: list[Any] = []

    class Session:
        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            fed.append(feeds)
            if feeds["input_ids"].shape[1] > 4:
                raise error
            return [np.array([[0.0, 1.0]])]

    return Session(), fed


def test_the_onnx_script_embeds_the_long_input_whole_and_records_the_refusal():
    run_inputs = _script_space("onnx")["run_inputs"]
    session, fed = _past_four(InvalidArgument(ONNX_OVER))
    spec = _onnx_inputs_spec()
    checks = run_inputs(np, session, _Shipped(), spec, np.array([0.0, 1.0]), [101, 0, 1, 102], 0.99)
    assert checks["long"] == {
        "tokens": 4,
        "cos": 1.0,
        "within": True,
        "ids_as_reference": True,
        "norms": {"max_dev": 0.0, "tolerance": 1e-3, "within": True},
    }
    assert checks["over"] == {
        "tokens": 8,
        "refused": f"InvalidArgument: {ONNX_OVER}",
        "past_limit": True,
    }
    assert fed[0]["attention_mask"].tolist() == [[1, 1, 1, 1]]
    other = run_inputs(np, session, _Shipped(), spec, np.array([0.0, 1.0]), [101, 102], 0.99)
    assert other["long"]["ids_as_reference"] is False
    # An over input the file's limit does not reach is said so.
    wide = run_inputs(
        np, session, _Shipped(), spec | {"max_input_tokens": 8}, np.zeros(2), [101], 0.99
    )
    assert wide["over"]["past_limit"] is False


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(ONNX_OVER),  # the message, by another type
        InvalidArgument("Status Message: out of memory"),  # the type, another message
        MemoryError("allocate"),
    ],
)
def test_the_onnx_script_does_not_take_another_error_for_the_refusal(error):
    run_inputs = _script_space("onnx")["run_inputs"]
    session, _ = _past_four(error)
    checks = run_inputs(
        np, session, _Shipped(), _onnx_inputs_spec(), np.array([0.0, 1.0]), [101, 102], 0.99
    )
    assert checks["over"]["refused"] is None
    assert checks["over"]["error"] == f"{type(error).__name__}: {error}"
    inputs = _inputs_with("onnx", "over", refused=None, error=checks["over"]["error"])
    verdict = _verdict("onnx", "fp32", _parity(inputs=inputs))
    assert verdict.outcome is Outcome.FAILED and "not the refusal onnx gives" in verdict.detail


def test_the_onnx_script_records_an_input_past_the_model_it_embedded():
    run_inputs = _script_space("onnx")["run_inputs"]

    class Session:
        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            return [np.array([[1.0, 0.0]])]

    class Shipped:
        def encode(self, text: str) -> Any:
            return types.SimpleNamespace(ids=[101, 102])

    spec = _onnx_inputs_spec(prefix="", reference={"long_text": "a", "over_text": "b"})
    checks = run_inputs(np, Session(), Shipped(), spec, np.array([0.0, 1.0]), [101, 102], 0.99)
    assert checks["over"]["refused"] is None and "error" not in checks["over"]
    assert checks["long"]["within"] is False and checks["long"]["cos"] == 0.0


def _fake_litert_lm(monkeypatch, refuses: bool, error: Exception | None = None) -> list[Any]:
    calls: list[Any] = []

    class Engine:
        def __init__(self, path: str, **kwargs: Any) -> None:
            calls.append(("engine", kwargs))

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def compute_embedding(self, text: str, options: Any) -> Any:
            # The graph's own vectors: the engine is not asked to normalise them.
            assert options["normalize"] is False
            calls.append(text)
            if refuses and text.endswith("past"):
                raise error or LiteRtLmError(REFUSALS["litertlm"].removeprefix("LiteRtLmError: "))
            return types.SimpleNamespace(embedding=[0.0, 1.0])

    class Backend:
        @staticmethod
        def CPU(**kwargs: Any) -> Any:  # noqa: N802 -- the runtime's name
            return ("cpu", kwargs)

    module = types.ModuleType("litert_lm")
    module.EmbeddingEngine = Engine  # type: ignore[attr-defined]
    module.Backend = Backend  # type: ignore[attr-defined]
    module.EmbeddingOptions = lambda **kw: kw  # type: ignore[attr-defined]
    module.InputOverflowStrategy = types.SimpleNamespace(ERROR="ERROR")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litert_lm", module)
    return calls


@pytest.mark.parametrize("threads, backend", [(1, {"thread_count": 1}), (None, {})])
def test_the_bundle_runs_on_the_threads_given_and_must_refuse_the_input_past_it(
    monkeypatch, tmp_path, threads, backend
):
    calls = _fake_litert_lm(monkeypatch, refuses=True)
    run_bundle = _script_space("litertlm")["run_bundle"]
    spec = {
        "cpu_threads": threads,
        "signatures": [16, 512],
        "prefix": "p: ",
        "reference": {"long_text": "long", "over_text": "past"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["litertlm"]),
        "unit_tolerance": 1e-3,
        "embedding_dim": 2,
    }
    got, checks = run_bundle(np, tmp_path / "m", ["a"], spec, tmp_path, np.array([0.0, 1.0]), 0.99)
    assert got.tolist() == [[0.0, 1.0]]
    engine = calls[0][1]
    assert engine["backend"] == ("cpu", backend) and engine["max_input_length"] == 512
    assert calls[1:] == ["p: a", "p: long", "p: past"]
    assert checks["long"]["within"] is True
    assert checks["over"]["refused"] == REFUSALS["litertlm"]


def test_a_bundle_that_embeds_the_input_past_the_model_is_recorded_so(monkeypatch, tmp_path):
    _fake_litert_lm(monkeypatch, refuses=False)
    run_bundle = _script_space("litertlm")["run_bundle"]
    spec = {
        "cpu_threads": 1,
        "signatures": [512],
        "prefix": "",
        "reference": {"long_text": "long", "over_text": "past"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["litertlm"]),
        "unit_tolerance": 1e-3,
        "embedding_dim": 2,
    }
    _, checks = run_bundle(np, tmp_path / "m", [], spec, tmp_path, np.array([0.0, 1.0]), 0.99)
    assert checks["over"] == {"tokens": None, "refused": None}


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("exceeds maximum supported signature length"),
        LiteRtLmError("RESOURCE_EXHAUSTED: could not allocate"),
    ],
)
def test_a_bundle_failing_the_input_past_it_otherwise_is_not_a_refusal(
    monkeypatch, tmp_path, error
):
    _fake_litert_lm(monkeypatch, refuses=True, error=error)
    run_bundle = _script_space("litertlm")["run_bundle"]
    spec = {
        "cpu_threads": 1,
        "signatures": [512],
        "prefix": "",
        "reference": {"long_text": "long", "over_text": "past"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["litertlm"]),
        "unit_tolerance": 1e-3,
        "embedding_dim": 2,
    }
    _, checks = run_bundle(np, tmp_path / "m", [], spec, tmp_path, np.array([0.0, 1.0]), 0.99)
    assert checks["over"]["refused"] is None
    assert checks["over"]["error"] == f"{type(error).__name__}: {error}"


@pytest.mark.parametrize("fmt", ["onnx", "litertlm"])
def test_each_script_is_given_its_runtimes_refusal(export, tmp_path, fmt):
    result = _export(tmp_path, fmt, recipes=("fp32",))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert export.specs[0]["over_refusal"] == list(embedding_encoder.OVER_REFUSALS[fmt])
    assert export.specs[0]["max_input_tokens"] == 512
    assert export.specs[0]["unit_tolerance"] == UNIT_NORM_TOLERANCE == 1e-3


def test_the_bundle_packs_the_tokenizer_convert_ships_not_the_checkpoints():
    source = embedding_encoder.export_script("litertlm")
    assert 'tokenizer_json = Path(spec["tokenizer"]) / "tokenizer.json"' in source
    assert 'Path(spec["model"]) / "tokenizer.json"' not in source
    assert 'AutoTokenizer.from_pretrained(spec["tokenizer"])' in source


def test_the_onnx_script_records_the_padded_batch_and_the_long_inputs_for_the_verdict():
    source = embedding_encoder.export_script("onnx")
    assert 'check["padded"] = padded_check(np, padded["batch"], got[padded["rows"]],' in source
    assert 'check["norms"] = unit_norms(np, got, spec["unit_tolerance"])' in source
    litert = embedding_encoder.export_script("litertlm")
    main = litert[litert.index("def main():") :]
    assert 'check["norms"] = unit_norms(np, got, spec["unit_tolerance"])' in main
    assert 'check["inputs"] = phase("inputs", lambda: run_inputs(' in source


def test_the_webgpu_library_is_registered_once_for_both_sessions(monkeypatch):
    registered: list[str] = []
    devices: list[Any] = []

    def register(name: str, path: str) -> None:
        if registered:
            raise RuntimeError("EP library is already registered")
        registered.append(name)
        devices.append(types.SimpleNamespace(ep_name=name))

    class Options:
        def add_provider_for_devices(self, found: Any, settings: Any) -> None:
            assert found == devices

    class Session:
        def __init__(self, model: str, options: Any) -> None:
            self.model, self.fallback = model, True

        def disable_fallback(self) -> None:
            self.fallback = False

    ort = types.SimpleNamespace(
        SessionOptions=Options,
        register_execution_provider_library=register,
        get_ep_devices=lambda: list(devices),
        InferenceSession=Session,
    )
    plugin = types.ModuleType("onnxruntime_ep_webgpu")
    plugin.get_ep_name = lambda: "WebGpuExecutionProvider"
    plugin.get_library_path = lambda: "lib.dylib"
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(ONNX_ENGINE_SCRIPT, space)
    spec = {"backend": "gpu", "model": "m.onnx"}
    sessions = [space["session_for"](ort, spec), space["session_for"](ort, spec, Options())]
    assert [s.model for s in sessions] == ["m.onnx", "m.onnx"]
    assert registered == ["WebGpuExecutionProvider"]
    # Both the placement session and the measured one run with the CPU fallback off.
    assert [s.fallback for s in sessions] == [False, False]


def test_gptq_records_its_own_seconds_apart_from_the_recipes(monkeypatch, tmp_path):
    # gptq_encoder on fakes and a clock each step moves by its own amount: GPTQ's seconds are
    # its arithmetic's alone, the export's its own, the folded encoder's and the batches' in
    # neither.
    space = _script_space("litertlm")
    space["__file__"] = str(tmp_path / "script.py")
    monkeypatch.setattr(sys, "path", list(sys.path))
    now = [0.0]

    def tick(seconds: float, value: Any = None) -> Any:
        now[0] += seconds
        return value

    space["time"] = types.SimpleNamespace(time=lambda: now[0])
    space["folded_encoder"] = lambda torch, model, spec: tick(1000.0, "encoder")
    space["parity"] = lambda np, got, ref, floor: {"within": True}
    space["calibration_batches"] = lambda *a: tick(50.0, ["batch"])
    space["gptq_layers"] = lambda torch, np, core, encoder, batches: tick(
        100.0, ({"w": 1}, {"weights": 1})
    )

    class Converter:
        def signature(self, name: str, encoder: Any, sample_kwargs: Any) -> Any:
            return tick(3.0, self)

        def convert(self) -> Any:
            return types.SimpleNamespace(export=lambda path: tick(7.0))

    litert_torch = types.ModuleType("litert_torch")
    litert_torch.signature = Converter().signature
    monkeypatch.setitem(sys.modules, "litert_torch", litert_torch)
    monkeypatch.setitem(sys.modules, "gptq_core", types.ModuleType("gptq_core"))

    class NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    torch = types.SimpleNamespace(
        no_grad=NoGrad,
        stack=lambda rows: types.SimpleNamespace(numpy=lambda: np.zeros((0, 4))),
        zeros=lambda shape: None,
        ones=lambda shape: None,
    )
    (tmp_path / "calibration.json").write_text(json.dumps(["a", "b"]))
    spec = {
        "gptq": {"calibration": str(tmp_path / "calibration.json"), "batch": 1},
        "parity_floors": {"fp32": 0.9999},
        "embedding_dim": 4,
        "signatures": [16, 32],
    }
    _, written, report = space["gptq_encoder"](torch, np, None, None, spec, [], None, tmp_path)
    assert written == {"w": 1}
    assert report["seconds"] == 100.0 and report["export_seconds"] == 7.0
    assert report["rows"] == 2


class _FallingBackSession:
    """onnxruntime's Python session as it behaves when its provider fails mid-run: with the
    fallback on (its default), the run goes on on the CPU and the providers say so; with it
    off, the run raises."""

    def __init__(self, model: str, options: Any, fail_at: int) -> None:
        self.providers = ["WebGpuExecutionProvider", "CPUExecutionProvider"]
        self.fallback, self.runs, self.fail_at = True, 0, fail_at

    def disable_fallback(self) -> None:
        self.fallback = False

    def get_providers(self) -> list[str]:
        return list(self.providers)

    def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
        self.runs += 1
        if self.runs == self.fail_at:
            if not self.fallback:
                raise RuntimeError("WebGPU: device lost")
            self.providers = ["CPUExecutionProvider"]
        return [np.full((1, 4), 0.5)]


def _webgpu_engine(monkeypatch, tmp_path, fail_at: int) -> Any:
    space, _ = _onnx_engine(monkeypatch, tmp_path, [[101, 102]] * 3, backend="gpu")
    devices = [types.SimpleNamespace(ep_name="WebGpuExecutionProvider")]
    options = types.SimpleNamespace(add_provider_for_devices=lambda found, settings: None)
    ort = sys.modules["onnxruntime"]
    ort.SessionOptions = lambda: options  # type: ignore[attr-defined]
    ort.get_ep_devices = lambda: devices  # type: ignore[attr-defined]
    ort.InferenceSession = lambda model, opts: _FallingBackSession(  # type: ignore[attr-defined]
        model, opts, fail_at
    )
    plugin = types.ModuleType("onnxruntime_ep_webgpu")
    plugin.get_ep_name = lambda: "WebGpuExecutionProvider"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    space["placement"] = lambda ort, spec, row: {"WebGpuExecutionProvider": {"MatMul": 2}}
    return space


def test_a_webgpu_failure_inside_the_measured_run_stops_it(monkeypatch, tmp_path):
    space = _webgpu_engine(monkeypatch, tmp_path, fail_at=2)
    with pytest.raises(RuntimeError, match="device lost"):
        space["main"]()
    assert not (tmp_path / "out.npy").exists()


def test_a_measured_session_that_left_webgpu_is_refused(monkeypatch, tmp_path):
    # Were the fallback left on, the CPU would have run the second text: the providers after
    # the run say so.
    space = _webgpu_engine(monkeypatch, tmp_path, fail_at=2)
    real = space["session_for"]

    def fallback_on(ort: Any, spec: Any, options: Any = None) -> Any:
        session = real(ort, spec, options)
        session.fallback = True
        return session

    space["session_for"] = fallback_on
    assert space["main"]() == space["REFUSED_EXIT"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert "lists ['CPUExecutionProvider'] after the run" in report["error"]


def test_a_webgpu_run_without_a_failure_passes(monkeypatch, tmp_path):
    space = _webgpu_engine(monkeypatch, tmp_path, fail_at=0)
    assert space["main"]() == 0


@pytest.mark.parametrize("scale, refused", [(7.0, True), (1.0005, False), (1.0, False)])
def test_the_onnx_engine_refuses_vectors_the_graph_did_not_normalise(
    monkeypatch, tmp_path, scale, refused
):
    space, _ = _onnx_engine(monkeypatch, tmp_path, [[101, 102], [101, 7, 102]])
    ort = sys.modules["onnxruntime"]

    class Scaled(ort.InferenceSession):
        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            return [np.full((1, 4), 0.5 * scale)]

    ort.InferenceSession = Scaled
    code = space["main"]()
    if refused:
        report = json.loads((tmp_path / "report.json").read_text())
        assert code == space["REFUSED_EXIT"] and "not unit length" in report["error"]
        assert not (tmp_path / "out.npy").exists()
    else:
        assert code == 0
        assert np.allclose(np.linalg.norm(np.load(tmp_path / "out.npy"), axis=1), 1.0)


def test_a_bundle_that_does_not_normalise_is_recorded_so(monkeypatch, tmp_path):
    _fake_litert_lm(monkeypatch, refuses=True)
    module = sys.modules["litert_lm"]
    engine = module.EmbeddingEngine

    class Scaled(engine):
        def compute_embedding(self, text: str, options: Any) -> Any:
            answer = super().compute_embedding(text, options)
            return types.SimpleNamespace(embedding=[7.0 * x for x in answer.embedding])

    module.EmbeddingEngine = Scaled
    run_bundle = _script_space("litertlm")["run_bundle"]
    spec = {
        "cpu_threads": 1,
        "signatures": [512],
        "prefix": "",
        "reference": {"long_text": "long", "over_text": "past"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["litertlm"]),
        "unit_tolerance": 1e-3,
        "embedding_dim": 2,
    }
    _, checks = run_bundle(np, tmp_path / "m", ["a"], spec, tmp_path, np.array([0.0, 1.0]), 0.99)
    assert checks["long"]["within"] is True
    assert checks["long"]["norms"] == {"max_dev": 6.0, "tolerance": 1e-3, "within": False}


def test_verify_gives_the_onnx_runner_the_norm_tolerance(fake, tmp_path):
    s = _onnx_folder(tmp_path, fake)
    assert _verify(s).status is Status.PASSED
    assert fake.specs["candidate"]["unit_tolerance"] == UNIT_NORM_TOLERANCE


def _two_rows(first: list[float]) -> Any:
    """A graph that gives a valid first row and an extra NaN row for one text."""
    return np.array([first, [np.nan] * len(first)])


def test_one_vector_takes_only_a_one_row_output_of_the_width():
    one_vector = _script_space("onnx")["one_vector"]
    assert one_vector(np, [[0.0, 1.0]], 2).tolist() == [0.0, 1.0]
    for bad in (_two_rows([0.0, 1.0]), [[0.0, 1.0, 0.0]], [0.0, 1.0], np.zeros((0, 2))):
        with pytest.raises(ValueError, match="one text gave an output shaped"):
            one_vector(np, bad, 2)


def test_the_onnx_script_refuses_a_text_that_gives_two_vectors(monkeypatch, tmp_path):
    space = _script_space("onnx")

    class Session:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            if feeds["input_ids"].shape[0] == 1:
                return [_two_rows([0.0, 1.0])]
            return [np.tile([0.0, 1.0], (feeds["input_ids"].shape[0], 1))]

    ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(), InferenceSession=Session
    )
    with pytest.raises(ValueError, match=r"shaped \[2, 2\], not \[1, 2\]"):
        space["run_file"](np, ort, tmp_path / "m.onnx", [[101, 102], [101, 7, 102]], 0, 1, 2)
    run_inputs = space["run_inputs"]
    with pytest.raises(ValueError, match=r"shaped \[2, 2\], not \[1, 2\]"):
        run_inputs(np, Session(), _Shipped(), _onnx_inputs_spec(), np.zeros(2), [101], 0.99)


def test_the_onnx_engine_refuses_a_text_that_gives_two_vectors(monkeypatch, tmp_path):
    space, _ = _onnx_engine(monkeypatch, tmp_path, [[101, 102], [101, 7, 102]])
    ort = sys.modules["onnxruntime"]

    class TwoRows(ort.InferenceSession):
        def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
            return [_two_rows([0.5, 0.5, 0.5, 0.5])]

    ort.InferenceSession = TwoRows
    assert space["main"]() == space["REFUSED_EXIT"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert "text 0 gave an output shaped [2, 4], not [1, 4]" in report["error"]
    assert not (tmp_path / "out.npy").exists()


def test_verify_gives_the_onnx_runner_the_models_width(fake, tmp_path):
    s = _onnx_folder(tmp_path, fake)
    assert _verify(s).status is Status.PASSED
    assert fake.specs["candidate"]["embedding_dim"] == 384


def test_a_bundle_giving_a_vector_of_another_width_is_refused(monkeypatch, tmp_path):
    _fake_litert_lm(monkeypatch, refuses=True)
    run_bundle = _script_space("litertlm")["run_bundle"]
    spec = {
        "cpu_threads": 1,
        "signatures": [512],
        "prefix": "",
        "reference": {"long_text": "long", "over_text": "past"},
        "over_refusal": list(embedding_encoder.OVER_REFUSALS["litertlm"]),
        "unit_tolerance": 1e-3,
        "embedding_dim": 3,
    }
    with pytest.raises(ValueError, match=r"shaped \[1, 2\], not \[1, 3\]"):
        run_bundle(np, tmp_path / "m", ["a"], spec, tmp_path, np.array([0.0, 1.0]), 0.99)


def test_a_recipe_flag_on_bge_keeps_its_own_embedding_width():
    request = EmbeddingTuneRequest(
        data=Path("/d/train.jsonl"),
        heldout=Path("/d/heldout.jsonl"),
        decision=Path("/d/decision.json"),
        output_dir=Path("/o/tuned"),
        model=BGE,
        epochs=3,
        max_seq_length=512,
    )
    assert request.recipe.as_dict() == {
        **RECIPE.as_dict(),
        "embedding_dim": 384,
        "epochs": 3,
        "max_seq_length": 512,
    }


def test_a_token_limit_past_bges_position_table_is_refused():
    with pytest.raises(EmbeddingTuneError, match="positions for 512 tokens"):
        EmbeddingTuneRequest(
            data=Path("/d/train.jsonl"),
            heldout=Path("/d/heldout.jsonl"),
            decision=Path("/d/decision.json"),
            output_dir=Path("/o/tuned"),
            model=BGE,
            max_seq_length=513,
        )


def test_a_run_refused_at_its_marker_is_a_refusal_in_a_line(toolchain, tmp_path, monkeypatch):
    from litetune import owned
    from litetune.embedding_tune import EmbeddingTuneError

    def refused(out: Path, run_id: str) -> None:
        raise owned.OwnedPathError(f"{out} was claimed by another run (abc)")

    monkeypatch.setattr(owned, "write_marker", refused)
    split = _split(tmp_path)
    with pytest.raises(EmbeddingTuneError, match="training was not attempted: .* another run"):
        run_embedding_tune(
            EmbeddingTuneRequest(
                model=BGE,
                data=split.train,
                heldout=split.heldout,
                decision=split.decision,
                output_dir=tmp_path / "tuned",
            )
        )
    assert owned._HELD == {}
