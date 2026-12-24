"""`int4-tuned` on rows with a picture: the tuning step's rows for a picture checkpoint.

The tuning script runs with torch, which the test environment does not have: its row-making
parts run here on `test_int4_gptq_pictures`' numpy stand-in for torch, with the model and the
rendering replaced by stand-ins. What the tuning then computes is checked where it runs, in the
measurements (docs/notes/vlm-pictures.md).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from test_int4_gptq_pictures import IMAGES, _np_torch, _tuned

from litetune import envs, int4_gptq, int4_tune, models, tune
from litetune.onnx_convert import OnnxExportRequest


@pytest.fixture
def script(tmp_path):
    import importlib.util

    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = tmp_path / "litetune_int4_tune.py"
    path.write_text(int4_tune.tune_script(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_litetune_tune_pictures_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _torch():
    torch = _np_torch()
    torch.bool = np.bool_
    return torch


def test_the_tuning_script_renders_pictures_with_trainings_own_source():
    assert tune.PICTURE_EXAMPLES_SOURCE in int4_tune.tune_script()


def test_rows_are_pictures_only_for_a_checkpoint_trained_on_pictures(script):
    pictures, text = [{"prompt": "p", "image": "images/a.png"}], [{"prompt": "p"}]
    assert script.has_pictures({"images": IMAGES}, pictures)
    assert not script.has_pictures({}, pictures)  # a text checkpoint's spec
    assert not script.has_pictures({"images": IMAGES}, text)
    assert not script.has_pictures({"images": IMAGES}, None)


def test_a_text_row_is_the_row_it_always_was(script):
    row = script.tuned_row(_torch(), [5, 6, 7])
    assert set(row) == {"input_ids", "attention_mask", "positions"}
    assert row["input_ids"].tolist() == [[5, 6, 7]]
    assert row["input_ids"].dtype == np.int64
    assert row["attention_mask"].tolist() == [[1, 1, 1]]
    # Every token but the last, which predicts nothing in the row.
    assert row["positions"].tolist() == [[True, True, False]]


def test_a_picture_row_is_its_embeddings_with_the_kl_after_the_picture(script):
    embeds = np.arange(10, dtype=np.float32).reshape(1, 5, 2)
    row = script.tuned_row(_torch(), {"ids": [1, 99, 99, 2, 3], "embeds": embeds}, 2)
    assert set(row) == {"inputs_embeds", "attention_mask", "positions"}
    assert row["inputs_embeds"].tolist() == embeds.tolist()
    assert row["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]
    assert row["positions"].tolist() == [[False, False, True, True, False]]


def test_picture_rows_are_split_as_text_rows_are(script):
    one = {"ids": [7], "embeds": np.zeros((1, 1, 2))}
    rows = [{"ids": [i, i], "embeds": np.zeros((1, 2, 2))} for i in range(80)] + [one]
    settings = dict(int4_tune.TUNING)
    fit, choose = script.split_rows(rows, settings)
    assert len(choose) == 10 and len(fit) == 70  # an eighth held back
    assert one not in fit + choose  # a row of one token predicts nothing


class _Tok:
    def convert_tokens_to_ids(self, token):
        return {"<image>": 99}[token]


class _Model:
    def __init__(self):
        self.owner = None

    def get_submodule(self, name):
        self.owner = name
        return "the language model"


def test_picture_rows_are_drawn_rendered_and_split_as_text_rows_are(script, tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    rows = [
        {"prompt": f"p{i}", "completion": "c", "image": f"images/{i}.png", "image_sha256": "x"}
        for i in range(100)
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = {"model": "m", "data": str(data), "data_dir": str(tmp_path), "images": IMAGES}
    settings = dict(int4_tune.TUNING) | {"fit_rows": 72, "choose_rows": 9, "seed": 5}
    seen = {}

    def picture_examples(spec_, tok, processor, drawn):
        seen["drawn"] = [r["prompt"] for r in drawn]
        seen["processor"] = processor
        # The picture's soft tokens (99) after a token, then the prompt and the answer.
        return [([1, 99, 99, 4, 5, 6], None, {}) for _ in drawn], [6], [2] * len(drawn)

    def picture_rows(model, torch, language_model, examples):
        seen["language_model"] = language_model
        return [
            {"ids": e[0], "embeds": np.full((1, 6, 2), i, np.float32)}
            for i, e in enumerate(examples)
        ]

    monkeypatch.setattr(script, "picture_examples", picture_examples)
    monkeypatch.setattr(script, "picture_rows", picture_rows)
    model = _Model()
    got = script.picture_rows_for(
        _torch(), model, "model.language_model", _Tok(), "proc", spec, settings
    )

    expected = [r["prompt"] for r in rows]
    random.Random(5).shuffle(expected)
    assert seen["drawn"] == expected[:81]
    assert seen["processor"] == "proc"
    assert model.owner == "model.language_model"
    assert seen["language_model"] == "the language model"
    fit, choose = got("fit"), got("choose")
    assert len(choose) == 9 and len(fit) == 72
    # The rows held back are the first ones drawn, as `split_rows` holds back text rows.
    assert [r["inputs_embeds"][0, 0, 0] for r in choose] == list(range(9))
    for row in fit + choose:
        assert set(row) == {"inputs_embeds", "attention_mask", "positions"}
        # From the picture's last soft token to the last but one.
        assert row["positions"].tolist() == [[False, False, True, True, True, False]]


class _Stop(Exception):
    pass


def _tune_main_loads(script, tmp_path, monkeypatch, spec_extra, row):
    """`tune_main` up to the model's load, with torch and transformers stand-ins: what it loaded."""
    seen = {}

    def loader(name):
        class Loader:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                seen["model"] = name
                raise _Stop

        return Loader

    class TokenizerLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            seen["tokenizer"] = "AutoTokenizer"
            return object()

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = TokenizerLoader
    transformers.AutoModelForCausalLM = loader("AutoModelForCausalLM")
    transformers.AutoModelForImageTextToText = loader("AutoModelForImageTextToText")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    safetensors = types.ModuleType("safetensors")
    safetensors.numpy = types.ModuleType("safetensors.numpy")
    safetensors.numpy.load_file = safetensors.numpy.save_file = None
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.numpy", safetensors.numpy)
    monkeypatch.setattr(script, "tuning_device", lambda torch, setting, need: ("cuda", 0))

    def picture_processor(spec):
        seen["processor"] = spec["model"]
        return types.SimpleNamespace(tokenizer="the processor's")

    monkeypatch.setattr(script, "picture_processor", picture_processor)
    data = tmp_path / "rows.jsonl"
    data.write_text(row * 4, encoding="utf-8")
    report = tmp_path / "gptq.json"
    report.write_text("{}", encoding="utf-8")
    spec = {
        "model": "m",
        "data": str(data),
        "gptq_report": str(report),
        "settings": dict(int4_tune.TUNING) | {"device": None},
        **spec_extra,
    }
    with pytest.raises(_Stop):
        script.tune_main(spec, str(tmp_path / "result.json"))
    return seen


def test_a_picture_checkpoint_is_tuned_by_its_processor_and_its_familys_class(
    script, tmp_path, monkeypatch
):
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    extra = {"images": IMAGES, "data_dir": "/split", "auto_model": "AutoModelForImageTextToText"}
    seen = _tune_main_loads(script, tmp_path, monkeypatch, extra, row)
    assert seen == {"processor": "m", "model": "AutoModelForImageTextToText"}


@pytest.mark.parametrize(
    "extra, row",
    [
        ({}, '{"prompt": "p", "completion": "c"}\n'),
        # A picture checkpoint's rows without a picture: text rows, its tokenizer.
        ({"images": IMAGES, "data_dir": "/split"}, '{"prompt": "p", "completion": "c"}\n'),
    ],
)
def test_a_text_checkpoint_is_tuned_as_it_was(script, tmp_path, monkeypatch, extra, row):
    seen = _tune_main_loads(script, tmp_path, monkeypatch, extra, row)
    assert seen == {"tokenizer": "AutoTokenizer", "model": "AutoModelForCausalLM"}


# -- the host side ---------------------------------------------------------------------------------


class _Env:
    name = "export-vision"

    def __init__(self):
        self.specs = []

    def run(self, args, timeout=None, **kwargs):
        self.specs.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(args, 1, "", "stopped by the test")


def _spec_tuned(tmp_path, model):
    source = int4_gptq.calibration_source(str(model), None)
    checkpoint = tmp_path / "gptq" / "checkpoint"
    checkpoint.mkdir(parents=True)
    report = tmp_path / "gptq" / "gptq.json"
    report.write_text("{}", encoding="utf-8")
    gptq = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ,
        checkpoint=checkpoint,
        report_path=report,
        report={},
        calibration=source,
    )
    env = _Env()
    weights = int4_tune.run_tune(
        env, str(model), gptq, tmp_path / "tuned", rendering={}, device_setting=None, timeout=None
    )
    assert weights.unfinished
    return env.specs[0]


def test_the_tuning_of_a_picture_checkpoint_is_given_its_picture_spec_and_class(tmp_path):
    model, split = _tuned(tmp_path, IMAGES)
    (model / "config.json").write_text(json.dumps({"model_type": "lfm2_vl"}), encoding="utf-8")
    spec = _spec_tuned(tmp_path, model)
    assert spec["images"] == IMAGES and spec["data_dir"] == str(split.parent)
    rules = models.identify(str(model))
    assert rules is not None and rules.auto_model is not None
    assert spec["auto_model"] == rules.auto_model


def test_the_tuning_of_a_text_checkpoint_is_given_what_it_was(tmp_path):
    model, _ = _tuned(tmp_path, None, "Qwen/Qwen3-0.6B")
    spec = _spec_tuned(tmp_path, model)
    assert not {"images", "data_dir", "auto_model"} & set(spec)


def test_convert_onnx_tunes_a_picture_checkpoint_where_its_processor_runs(tmp_path):
    # The build environment holds no Pillow or torchvision; `convert litertlm`'s GPTQ step
    # calibrates the same rows in EXPORT_VISION.
    model, _ = _tuned(tmp_path, IMAGES)
    picture = OnnxExportRequest(model=str(model), output_dir=tmp_path / "o", recipes=("int4",))
    assert picture.tuning_env is envs.EXPORT_VISION
    text, _ = _tuned(tmp_path / "text", None, "Qwen/Qwen3-0.6B")
    plain = OnnxExportRequest(model=str(text), output_dir=tmp_path / "o", recipes=("int4",))
    assert plain.tuning_env is plain.build_env
