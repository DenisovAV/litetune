"""bge-small-en-v1.5 on its real files, skipped unless the files are given.

`test_embedding_bge.py` runs every piece against fakes. These run the real ones:

- `LITETUNE_BGE_BASE`: a local snapshot of `BAAI/bge-small-en-v1.5` at the family's revision.
  Its `config.json`, `modules.json` and `1_Pooling/config.json` are read against
  `BGE_SMALL_EN_V15`, so a family field that no longer says what the checkpoint says fails here.
- `LITETUNE_BGE_TUNED`: the `model` directory a `tune --model BAAI/bge-small-en-v1.5` run wrote.
  `convert onnx` and `convert litertlm` of it run at fp32 in the real export environments
  (provisioned already, or provisioned here, which needs the network), and every precision has
  to pass its own parity check against sentence-transformers and publish no local path. Each
  file embeds a long input (284 to 300 tokens) to the floor against sentence-transformers'
  vector of the whole text and refuses one past the model's 512 positions with its runtime's
  error for it (`OVER_REFUSALS`); the checkpoint and the tokenizer shipped cut no text.

    LITETUNE_BGE_BASE=<snapshot> LITETUNE_BGE_TUNED=<tune-dir>/model \
        pytest tests/test_embedding_bge_real.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from litetune import embedding_encoder, embedding_tokenizer
from litetune.checks import Outcome
from litetune.embedding_models import BGE_SMALL_EN_V15
from litetune.embedding_tune import read_embedding_record

BASE = os.environ.get("LITETUNE_BGE_BASE")
TUNED = os.environ.get("LITETUNE_BGE_TUNED")


@pytest.mark.skipif(not BASE, reason="LITETUNE_BGE_BASE names no bge-small-en-v1.5 snapshot")
def test_the_family_says_what_the_checkpoint_says():
    base = Path(str(BASE))
    config = json.loads((base / "config.json").read_text())
    assert config["model_type"] == BGE_SMALL_EN_V15.model_type
    assert config["hidden_size"] == BGE_SMALL_EN_V15.embedding_dim
    assert config["max_position_embeddings"] == BGE_SMALL_EN_V15.max_input_tokens
    assert config["pad_token_id"] == BGE_SMALL_EN_V15.pad_token_id
    assert "vision_config" not in config and "audio_config" not in config
    assert BGE_SMALL_EN_V15.modalities == ("text",)

    modules = [m["type"] for m in json.loads((base / "modules.json").read_text())]
    assert modules == [
        "sentence_transformers.models.Transformer",
        "sentence_transformers.models.Pooling",
        "sentence_transformers.models.Normalize",
    ]
    assert BGE_SMALL_EN_V15.normalize is True
    pooling = json.loads((base / "1_Pooling" / "config.json").read_text())
    assert pooling["pooling_mode_cls_token"] is True and BGE_SMALL_EN_V15.pooling == "cls"
    assert pooling["word_embedding_dimension"] == BGE_SMALL_EN_V15.embedding_dim

    tokenizer = json.loads((base / "tokenizer.json").read_text())
    template = tokenizer["post_processor"]["single"]
    assert template[0]["SpecialToken"]["id"] == "[CLS]"
    assert template[-1]["SpecialToken"]["id"] == "[SEP]"
    special = tokenizer["post_processor"]["special_tokens"]
    assert special["[CLS]"]["ids"] == [BGE_SMALL_EN_V15.bos_token_id]
    assert special["[SEP]"]["ids"] == [BGE_SMALL_EN_V15.eos_token_id]


@pytest.mark.skipif(not TUNED, reason="LITETUNE_BGE_TUNED names no bge-small-en-v1.5 fine-tune")
@pytest.mark.parametrize("fmt", embedding_encoder.FORMATS)
def test_a_real_export_passes_its_parity_and_names_no_local_path(fmt, tmp_path):
    model = Path(str(TUNED))
    record = read_embedding_record(model)
    assert record is not None and record.base_model == BGE_SMALL_EN_V15.model
    request = embedding_encoder.EncoderExportRequest(
        model=model, output_dir=tmp_path / "out", format=fmt, recipes=("fp32",)
    )
    result = embedding_encoder.run_encoder_export(request, record)
    assert result.outcome is Outcome.PASSED, result.checks.as_dict()

    folder = tmp_path / "out" / "fp32"
    report = json.loads((folder / embedding_encoder.REPORT_NAME).read_text())
    floor = embedding_encoder.PARITY_FLOORS["fp32"]
    assert report["parity"]["within"] is True and report["parity"]["unusable_rows"] == 0
    assert report["parity"]["cos_min"] >= floor
    # The graph's own vectors are unit length, the .litertlm's with the engine not normalising.
    assert report["parity"]["norms"]["within"] is True
    assert report["parity"]["inputs"]["long"]["norms"]["within"] is True
    long, over = report["parity"]["inputs"]["long"], report["parity"]["inputs"]["over"]
    assert long["within"] is True and long["cos"] >= floor
    kind, part = embedding_encoder.OVER_REFUSALS[fmt]
    assert over["refused"].startswith(f"{kind}: ") and part in over["refused"], over
    assert "error" not in over
    if fmt == "onnx":
        least = embedding_encoder.LONG_INPUT_TOKENS - embedding_encoder.LONG_INPUT_SLACK
        assert least <= long["tokens"] <= embedding_encoder.LONG_INPUT_TOKENS
        assert over["tokens"] >= embedding_encoder.OVER_INPUT_TOKENS
        assert over["past_limit"] is True and report["max_input_tokens"] == 512
        assert embedding_tokenizer.cut_problem(folder, 512) is None
        padded = report["parity"]["padded"]
        assert padded["cos_min"] >= floor and padded["norms"]["within"] is True
        assert padded["padding"] > 0 and len(padded["lengths"]) > 1
        assert report["audit"]["weights"] == {"FLOAT": 72}
    else:
        assert report["audit"]["text_encoder"]["weights"] == {"FLOAT32": 72}
        assert report["audit"]["embedder"]["largest_constant"] == "FLOAT32"
    assert (folder / embedding_encoder.ARTIFACT[fmt]).is_file()
    for path in folder.iterdir():
        if path.suffix == ".json":
            text = path.read_text()
            for needle in (str(Path.home()), str(model.resolve()), str(tmp_path)):
                assert needle not in text, (path.name, needle)


@pytest.mark.skipif(not TUNED, reason="LITETUNE_BGE_TUNED names no bge-small-en-v1.5 fine-tune")
def test_the_tuned_checkpoints_tokenizer_cuts_no_text():
    assert embedding_tokenizer.cut_problem(Path(str(TUNED)), 512) is None
