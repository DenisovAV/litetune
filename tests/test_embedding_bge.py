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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import test_embedding_verify as verify_tests
from conftest import mark_provisioned
from test_embedding_tune import FakeEmbedToolchain, _split
from test_embedding_verify import GPU_WORKED, _checks, _setup, _verify

from litetune import cli, embedding_encoder, embedding_verify, envs, recipes
from litetune.checks import Outcome
from litetune.cli import main
from litetune.embedding_export import EMBEDDING_CONVERT_SCHEMA, EXPORT_KIND, REPORT_NAME
from litetune.embedding_models import (
    BGE_SMALL_EN_V15,
    DECIDER_PREFIX,
    EMBEDDING_GEMMA_2,
    EXPORT,
    GRAFT,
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
# request (json, sorted keys), the text training script, the recipe and the request's as_dict.
MAIN_EG2 = {
    "spec": "bf8ddf40aa0e3c8e2f97da2b7967e77d9d242ab81e0d1627f77598da260c1cae",
    "script": "1cc5b2edf1370c9e265a0a013cb02d9479bf9fb004a5356378c988083429b712",
    "recipe": "e08db19ab4d1d8ed60b748a5276f2c171d8b44d1b8a5cd29d237b66c6dae0612",
    "as_dict": "e1ab32d22701d7f35ea532e1553fd2d7d7af1a3c31deb4133b144b9902b66e4c",
}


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
    assert _digest(spec) == MAIN_EG2["spec"]
    assert request.text_script == ("embed_train_script.py", _EMBED_TRAIN_SCRIPT)
    assert _digest(_EMBED_TRAIN_SCRIPT) == MAIN_EG2["script"]
    assert _digest(request.recipe.as_dict()) == MAIN_EG2["recipe"]
    assert _digest(request.as_dict()) == MAIN_EG2["as_dict"]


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

    instance = FakeEmbedToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", instance)
    return instance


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
        "decision_sha256": "sha256:" + "d" * 64,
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


def _parity(**changes: Any) -> dict[str, Any]:
    return {"rows": 4, "finite": True, "cos_min": 0.9995, "cos_mean": 0.9999} | changes


def test_parity_verdict_passes_at_the_floor_and_fails_under_it():
    floor = embedding_encoder.PARITY_FLOORS["int8"]
    passed = embedding_encoder.parity_verdict("onnx", "int8", _parity(cos_min=floor))
    assert passed.outcome is Outcome.PASSED
    under = embedding_encoder.parity_verdict("onnx", "int8", _parity(cos_min=floor - 1e-9))
    assert under.outcome is Outcome.FAILED and "does not compute the model" in under.detail


@pytest.mark.parametrize(
    "parity, said",
    [
        (_parity(finite=False), "not all finite"),
        (_parity(cos_min=None), "no least cosine"),
        (_parity(cos_min=True), "no least cosine"),
        (_parity(cos_min=0.99999, padded_batch_vs_alone_cos_min=0.5), "padding leaks"),
        (None, "not all finite"),
    ],
)
def test_parity_verdict_fails_what_is_not_a_faithful_graph(parity, said):
    verdict = embedding_encoder.parity_verdict("litertlm", "fp32", parity)
    assert verdict.outcome is Outcome.FAILED and said in verdict.detail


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


def test_the_scripts_pooling_is_the_first_token_or_the_masked_mean():
    torch = pytest.importorskip("torch")
    pool = _script_space("onnx")["pool"]
    hidden = torch.tensor([[[3.0, 4.0], [1.0, 0.0], [9.0, 9.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert pool(torch, hidden, mask, "cls", False).tolist() == [[3.0, 4.0]]
    assert pool(torch, hidden, mask, "cls", True).tolist() == pytest.approx([[0.6, 0.8]])
    assert pool(torch, hidden, mask, "mean", False).tolist() == [[2.0, 2.0]]


# ---------------------------------------------------------------------------
# convert: the run, on a fake export environment
# ---------------------------------------------------------------------------


@dataclass
class FakeExport:
    """`StageEnv.run` for the export script: writes each precision's file and the answer."""

    parity_min: dict[str, float] = field(default_factory=dict)
    fail: dict[str, str] = field(default_factory=dict)
    stop: str | None = None
    leak: str | None = None
    # A path the script's record of each precision carries, as a rules file's would.
    recipe_path: str | None = None
    specs: list[dict[str, Any]] = field(default_factory=list)
    envs_run: list[str] = field(default_factory=list)
    # Whether gptq_core.py sat beside each script when it ran.
    core_beside: list[bool] = field(default_factory=list)
    calibration: list[list[str]] = field(default_factory=list)

    def __call__(self, stage, args, timeout: int = 3600, **kwargs) -> subprocess.CompletedProcess:
        self.envs_run.append(stage.name)
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        self.core_beside.append((Path(args[1]).parent / embedding_encoder.GPTQ_CORE).is_file())
        if "gptq" in spec:
            self.calibration.append(json.loads(Path(spec["gptq"]["calibration"]).read_text()))
        answer: dict[str, Any] = {"ok": True, "versions": {"x": "1"}, "recipes": {}}
        if self.stop is not None:
            answer = {"ok": False, "phase": "export", "reason": self.stop}
        else:
            artifact = "model.onnx" if "opset" in spec else "model.litertlm"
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
                answer["recipes"][recipe] = {
                    "ok": True,
                    "parity": {"rows": 3, "finite": True, "cos_min": least, "cos_mean": least},
                    "audit": {},
                    "recipe": {} if self.recipe_path is None else {"quantizer": self.recipe_path},
                    "bytes": len(body),
                    "seconds": 0.1,
                }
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
    for name in ("model.safetensors", "config.json", "tokenizer.json", "modules.json"):
        (model / name).write_text(name)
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
    assert export.envs_run == [env]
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
        assert (folder / "tokenizer.json").read_text() == "tokenizer.json"
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".")]


def test_a_bundle_carries_no_tokenizer_files_beside_it(export, tmp_path):
    result = _export(tmp_path, "litertlm", recipes=("int8",))
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()
    assert export.envs_run == ["export"]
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
    monkeypatch.setattr(embedding_verify, "gpu_read_here", lambda: True)
    fake.gpu_device = GPU_WORKED
    s = _bge_setup(tmp_path, "onnx")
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
    report = {
        "schema": EMBEDDING_CONVERT_SCHEMA,
        "kind": EXPORT_KIND,
        "format": "onnx",
        "precision": "int8",
        "modality": "text",
        "file": {"name": artifact, "sha256": hash_file(folder / artifact)},
        "checkpoint": {"sha256": "sha256:c", "decision_sha256": "sha256:d"},
    } | changes
    (folder / REPORT_NAME).write_text(json.dumps(report))


def test_convert_facts_read_an_export_report_of_this_file(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"graph")
    _export_report(tmp_path, "model.onnx")
    facts, source = convert_facts(tmp_path / "model.onnx")
    assert facts is not None and source == str(tmp_path / REPORT_NAME)
    assert (facts.format, facts.weights) == ("onnx", "int8")
    assert (facts.checkpoint_sha256, facts.decision_sha256) == ("sha256:c", "sha256:d")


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
    assert gptq["readback"] == str(recipes.readback_recipe("int4"))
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
