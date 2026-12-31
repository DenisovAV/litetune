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
from test_int4_gptq_pictures import IMAGES, _expected, _np_torch, _picture_rows, _tuned

from litetune import envs, int4_gptq, int4_tune, llm_images, onnx_convert, tune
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
        return {"<image>": 99, "<|image|>": 99}[token]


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


def test_a_gemma_4_picture_spec_without_an_image_token_reads_its_processors_own(
    script, tmp_path, monkeypatch
):
    # Gemma 4's picture spec carries no `image_token`; its soft tokens are `<|image|>`, as
    # `build_image_examples` reads them (int4-tuned failed with KeyError: 'image_token').
    data = tmp_path / "train.jsonl"
    rows = [{"prompt": f"p{i}", "completion": "c", "image": "a.png"} for i in range(100)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    images = {k: v for k, v in IMAGES.items() if k != "image_token"}
    spec = {"model": "m", "data": str(data), "data_dir": str(tmp_path), "images": images}
    settings = dict(int4_tune.TUNING) | {"fit_rows": 72, "choose_rows": 9, "seed": 5}
    monkeypatch.setattr(
        script,
        "picture_examples",
        lambda spec_, tok, proc, drawn: (
            [([1, 99, 99, 4, 5, 6], None, {}) for _ in drawn],
            [6],
            [],
        ),
    )
    monkeypatch.setattr(
        script,
        "picture_rows",
        lambda model, torch, lm, examples: [
            {"ids": e[0], "embeds": np.zeros((1, 6, 2), np.float32)} for e in examples
        ],
    )
    got = script.picture_rows_for(
        _torch(), _Model(), "model.language_model", _Tok(), "proc", spec, settings
    )
    assert got("fit")[0]["positions"].tolist() == [[False, False, True, True, True, False]]


def test_audio_rows_take_the_kl_from_the_clips_last_soft_token_on(script, tmp_path, monkeypatch):
    data = tmp_path / "train.jsonl"
    rows = [{"prompt": f"p{i}", "completion": "c", "audio": f"clips/{i}.wav"} for i in range(100)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = {"model": "m", "data": str(data), "data_dir": str(tmp_path)}
    spec["audio"] = {"audio_token": "<|audio|>"}
    settings = dict(int4_tune.TUNING) | {"fit_rows": 72, "choose_rows": 9, "seed": 5}
    seen = {}

    def audio_examples(spec_, tok, processor, drawn):
        seen["drawn"] = [r["prompt"] for r in drawn]
        # A token, the clip's three soft tokens (77), then the prompt's end and the answer.
        return [([1, 77, 77, 77, 5, 6, 7], None, {}) for _ in drawn], [7], [3] * len(drawn)

    monkeypatch.setattr(script, "audio_examples", audio_examples)
    monkeypatch.setattr(
        script,
        "picture_rows",
        lambda model, torch, lm, examples: [
            {"ids": e[0], "embeds": np.zeros((1, 7, 2), np.float32)} for e in examples
        ],
    )

    class _AudioTok:
        def convert_tokens_to_ids(self, token):
            return {"<|audio|>": 77}[token]

    got = script.audio_rows_for(
        _torch(), _Model(), "model.language_model", _AudioTok(), "proc", spec, settings
    )
    expected = [r["prompt"] for r in rows]
    random.Random(5).shuffle(expected)
    assert seen["drawn"] == expected[:81]
    assert len(got("fit")) == 72 and len(got("choose")) == 9
    for row in got("fit") + got("choose"):
        # From the clip's last soft token (index 3) to the last but one.
        assert row["positions"].tolist() == [[False, False, False, True, True, True, False]]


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


def test_a_text_checkpoint_is_tuned_as_it_was(script, tmp_path, monkeypatch):
    seen = _tune_main_loads(
        script, tmp_path, monkeypatch, {}, '{"prompt": "p", "completion": "c"}\n'
    )
    assert seen == {"tokenizer": "AutoTokenizer", "model": "AutoModelForCausalLM"}


def test_a_picture_checkpoints_text_rows_are_not_tuned_on(script, tmp_path, monkeypatch):
    # The parent never gives such rows (`int4_gptq.picture_rows_problem`); the step refuses too.
    result = tmp_path / "result.json"
    with pytest.raises(SystemExit):
        _tune_main_loads(
            script,
            tmp_path,
            monkeypatch,
            {"images": IMAGES, "data_dir": "/split"},
            '{"prompt": "p", "completion": "c"}\n',
        )
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == "unfinished"
    assert "carry none" in report["reason"]


class _FakeModel:
    def eval(self):
        return self

    def parameters(self):
        return []

    # A table with a weight: the student reads it at int8 (`int8_rows`, a stand-in here).
    table = types.SimpleNamespace(weight=None)

    def get_output_embeddings(self):
        return None

    def get_input_embeddings(self):
        return self.table

    def named_modules(self):
        return [("", self), ("model.embed_tokens", self.table), ("model.norm", object())]

    def get_submodule(self, name):
        weight = types.SimpleNamespace(
            detach=lambda: types.SimpleNamespace(
                float=lambda: types.SimpleNamespace(
                    numpy=lambda: types.SimpleNamespace(copy=lambda: name)
                )
            )
        )
        return types.SimpleNamespace(weight=weight)


RECORDS: list[dict] = []
RESUMES: list[dict | None] = []
NORMS: list[list[str]] = []


def _tune_main_order(script, tmp_path, monkeypatch, spec_extra, row, norms=(), gptq_extra=None):
    """`tune_main` from the model's load to the tuning, every step a stand-in: the order they
    ran in."""
    order = []

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _FakeModel()

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    torch.nn = types.SimpleNamespace(Parameter=lambda w, requires_grad=True: w)
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: "tok")
    transformers.AutoModelForCausalLM = Loader
    transformers.AutoModelForImageTextToText = Loader
    safetensors = types.ModuleType("safetensors")
    safetensors.safe_open = None
    safetensors.numpy = types.ModuleType("safetensors.numpy")
    safetensors.numpy.load_file = safetensors.numpy.save_file = None
    for name, module in (
        ("torch", torch),
        ("transformers", transformers),
        ("safetensors", safetensors),
        ("safetensors.numpy", safetensors.numpy),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(script, "tuning_device", lambda torch, setting, need: ("cuda", 0))
    monkeypatch.setattr(
        script, "picture_processor", lambda spec: types.SimpleNamespace(tokenizer="ptok")
    )
    monkeypatch.setattr(script, "norms_in", lambda torch, model, owner: list(norms))
    monkeypatch.setattr(script, "norm_form", lambda torch, norm, device: "plain")
    monkeypatch.setattr(script, "int8_rows", lambda torch, weight: weight)
    monkeypatch.setattr(
        script, "picture_rows_for", lambda *a: order.append("picture rows") or "picture"
    )
    monkeypatch.setattr(script, "rows_for", lambda *a: order.append("text rows") or "text")
    monkeypatch.setattr(script, "place", lambda *a: order.append("place"))

    def tune_int4(torch, np, core, model, rows, *args, resume=None):
        order.append(f"tune on {rows}")
        RECORDS.append(args[-1])
        NORMS.append(list(args[1]))
        RESUMES.append(resume)
        raise _Stop

    monkeypatch.setattr(script, "tune_int4", tune_int4)
    data = tmp_path / "rows.jsonl"
    data.write_text(row * 4, encoding="utf-8")
    report = tmp_path / "gptq.json"
    report.write_text(
        json.dumps(
            {"language_model": "model.language_model", "grid_keys": {}} | (gptq_extra or {})
        ),
        encoding="utf-8",
    )
    (tmp_path / "gptq").mkdir()
    spec = {
        "model": "m",
        "data": str(data),
        "gptq_report": str(report),
        "gptq_checkpoint": str(tmp_path / "gptq"),
        "rendering": {},
        "settings": dict(int4_tune.TUNING) | {"device": None},
        **spec_extra,
    }
    with pytest.raises(_Stop):
        script.tune_main(spec, str(tmp_path / "result.json"))
    return order


def test_picture_rows_are_made_before_the_language_model_goes_to_the_gpu(
    script, tmp_path, monkeypatch
):
    # The vision tower stays on the CPU, and the rows are made through it first.
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    extra = {"images": IMAGES, "data_dir": "/split", "auto_model": "AutoModelForImageTextToText"}
    order = _tune_main_order(script, tmp_path, monkeypatch, extra, row)
    assert order == ["picture rows", "place", "tune on picture"]


def test_text_rows_are_made_after_the_model_is_placed_as_they_were(script, tmp_path, monkeypatch):
    order = _tune_main_order(
        script, tmp_path, monkeypatch, {}, '{"prompt": "p", "completion": "c"}\n'
    )
    assert order == ["place", "text rows", "tune on text"]


def test_the_record_names_what_the_student_computes_in_float(script, tmp_path, monkeypatch):
    # The token table is not GPTQ's to put on the grid: on LiteRT the student reads it at int8
    # per channel, as the file stores it, so nothing is left in float, and the record says so.
    RECORDS.clear()
    _tune_main_order(script, tmp_path, monkeypatch, {}, '{"prompt": "p", "completion": "c"}\n')
    assert RECORDS[-1]["student_in_float"] == []
    assert RECORDS[-1]["student_table"] == "int8 per channel, as the file stores it"


def test_what_the_exporter_keeps_as_the_float_models_is_neither_tuned_nor_said_to_be_on_the_grid(
    script, tmp_path, monkeypatch
):
    # Gemma 4 on ONNX: mobius computes the per-layer projection and its norm in the embedding
    # graph from the float checkpoint. GPTQ left the projection off its grid (`dense`); the norm
    # is not tuned, and the record names both, the projection among what the student computes
    # in float.
    RECORDS.clear()
    NORMS.clear()
    lm = "model.language_model"
    _tune_main_order(
        script,
        tmp_path,
        monkeypatch,
        {"target": "onnx"},
        '{"prompt": "p", "completion": "c"}\n',
        norms=(f"{lm}.layers.0.input_layernorm", f"{lm}.per_layer_projection_norm"),
        gptq_extra={
            "dense": [f"{lm}.per_layer_model_projection"],
            "dense_endings": list(onnx_convert.GEMMA4_EMBEDDING_GRAPH),
        },
    )
    assert NORMS[-1] == [f"{lm}.layers.0.input_layernorm"]
    assert RECORDS[-1]["norms_untuned"] == [f"{lm}.per_layer_projection_norm"]
    assert RECORDS[-1]["student_in_float"] == [
        "model.embed_tokens",
        f"{lm}.per_layer_model_projection",
    ]


def test_a_norm_is_tuned_where_the_exporter_keeps_nothing_as_the_float_models(
    script, tmp_path, monkeypatch
):
    NORMS.clear()
    RECORDS.clear()
    lm = "model.language_model"
    norms = (f"{lm}.layers.0.input_layernorm", f"{lm}.per_layer_projection_norm")
    _tune_main_order(
        script,
        tmp_path,
        monkeypatch,
        {"target": "onnx"},
        '{"prompt": "p", "completion": "c"}\n',
        norms=norms,
    )
    assert NORMS[-1] == list(norms)
    assert RECORDS[-1]["norms_untuned"] == []


def test_the_script_hands_the_tuning_the_state_file_the_spec_names(script, tmp_path, monkeypatch):
    # The host names where the state is saved and resumed from (`int4_resume`); the script
    # gives exactly that to `tune_int4`, and nothing where the spec names none.
    RESUMES.clear()
    row = '{"prompt": "p", "completion": "c"}\n'
    extra = {"resume_state": str(tmp_path / "tune_state.pt"), "resume_key": "k" * 64}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _tune_main_order(script, tmp_path / "a", monkeypatch, extra, row)
    _tune_main_order(script, tmp_path / "b", monkeypatch, {}, row)
    assert RESUMES == [{"path": str(tmp_path / "tune_state.pt"), "key": "k" * 64}, None]


def test_the_tuning_says_its_kl_is_on_the_rows_that_chose_the_step():
    said = {
        "tuned": True,
        "device": "cuda",
        "steps": 400,
        "fit_rows": 768,
        "layers": 2,
        "norms": 1,
        "biases": 0,
        "choose_rows": 96,
        "kl_before": 0.1,
        "kl_after": 0.02,
        "student_in_float": ["lm_head", "model.embed_tokens"],
    }
    text = int4_tune.tuning_said({"tuning": said})
    assert "the 96 held-back rows that chose the step" in text
    assert "with lm_head, model.embed_tokens in float" in text
    assert "in float" not in int4_tune.tuning_said({"tuning": said | {"student_in_float": []}})
    untuned = said | {"norms_untuned": ["model.language_model.per_layer_projection_norm"]}
    assert (
        "model.language_model.per_layer_projection_norm left as the float model's"
        in int4_tune.tuning_said({"tuning": untuned})
    )
    assert "left as the float model's" not in text


# -- the host side ---------------------------------------------------------------------------------


class _Env:
    name = "export-vision"

    def __init__(self):
        self.specs = []

    def run(self, args, timeout=None, **kwargs):
        self.specs.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        return subprocess.CompletedProcess(args, 1, "", "stopped by the test")


def _spec_tuned(tmp_path, model, data=None, **kwargs):
    source = int4_gptq.calibration_source(str(model), data)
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
        env,
        str(model),
        gptq,
        tmp_path / "tuned",
        rendering={},
        device_setting=None,
        timeout=None,
        **kwargs,
    )
    assert weights.unfinished
    return env.specs[0] if env.specs else weights


def test_the_tuning_of_a_picture_checkpoint_is_given_its_picture_spec_and_class(tmp_path):
    model, _ = _tuned(tmp_path, records=False)
    data = _picture_rows(tmp_path)
    spec = _spec_tuned(tmp_path, model, data)
    assert spec["images"] == _expected(llm_images.LFM25_VL_450M)
    assert spec["data_dir"] == str(data.parent)
    assert spec["auto_model"] == "AutoModelForImageTextToText"


def test_the_tuning_reads_the_checkpoints_records_and_its_base_models_family(tmp_path):
    model, _ = _tuned(tmp_path, records=False)
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    spec = _spec_tuned(tmp_path, shadow, _picture_rows(tmp_path), record_of=str(model))
    assert spec["images"] == _expected(llm_images.LFM25_VL_450M)
    custom = tmp_path / "custom"
    custom.mkdir()
    spec = _spec_tuned(
        tmp_path / "b", custom, _picture_rows(tmp_path), base_model="LiquidAI/LFM2.5-VL-450M"
    )
    assert spec["auto_model"] == "AutoModelForImageTextToText" and "images" not in spec


def test_a_picture_checkpoint_is_not_tuned_on_text_rows(tmp_path):
    model, _ = _tuned(tmp_path)
    weights = _spec_tuned(tmp_path, model, _picture_rows(tmp_path, text=True, rows=20))
    assert isinstance(weights, int4_gptq.Int4Weights)
    assert "carry none" in str(weights.reason)


def test_the_tuning_of_a_text_checkpoint_is_given_what_it_was(tmp_path):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B")
    spec = _spec_tuned(tmp_path, model)
    assert not {"images", "data_dir", "auto_model"} & set(spec)


def test_convert_onnx_tunes_a_picture_checkpoint_where_its_processor_runs(tmp_path):
    # The build environment holds no Pillow or torchvision; `convert litertlm`'s GPTQ step
    # calibrates the same rows in EXPORT_VISION.
    model, _ = _tuned(tmp_path)
    picture = OnnxExportRequest(model=str(model), output_dir=tmp_path / "o", recipes=("int4",))
    assert picture.tuning_env is envs.EXPORT_VISION
    text, _ = _tuned(tmp_path / "text", "Qwen/Qwen3-0.6B")
    plain = OnnxExportRequest(model=str(text), output_dir=tmp_path / "o", recipes=("int4",))
    assert plain.tuning_env is plain.build_env


@pytest.mark.parametrize("held", ["[]", "null", '"text"'])
def test_records_beside_that_are_not_objects_are_no_crash(tmp_path, held):
    # A tune.json or train_config.json that holds another JSON value is no record of this
    # checkpoint's training; reading it is no AttributeError.
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B")
    for name in ("tune.json", "train_config.json"):
        (model.parent / name).write_text(held, encoding="utf-8")
    records, said = int4_gptq._tune_records(model)
    assert records == [] and "not an object" in said
    assert int4_gptq.checkpoint_pictures(str(model)) is None
    request = OnnxExportRequest(model=str(model), output_dir=tmp_path / "o", recipes=("int4",))
    assert request.tuning_env is request.build_env


def test_a_config_beside_that_contradicts_the_record_tunes_nothing(tmp_path):
    from test_int4_gptq_pictures import _beside

    beside = {**_beside(llm_images.LFM25_VL_450M), "vision_tokens": 81}
    model, _ = _tuned(tmp_path, beside=beside)
    weights = _spec_tuned(tmp_path, model, _picture_rows(tmp_path))
    assert isinstance(weights, int4_gptq.Int4Weights)
    assert "records images.vision_tokens 81" in str(weights.reason)


def test_the_tuning_reads_the_picture_evidence_with_its_base_model(tmp_path):
    # A copy whose record names no model, its template kept: SmolVLM2's by `--base-model`, and
    # its records then disagree, which the tuning refuses as the GPTQ step does.
    model, _ = _tuned(
        tmp_path,
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        pictures=False,
        template=True,
        records=False,
    )
    (model / "litetune.json").write_text(json.dumps({}), encoding="utf-8")
    weights = _spec_tuned(
        tmp_path,
        model,
        _picture_rows(tmp_path),
        base_model="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    )
    assert isinstance(weights, int4_gptq.Int4Weights)
    assert "disagrees on whether" in str(weights.reason)


def test_a_text_checkpoint_is_not_tuned_on_rows_with_a_video(tmp_path):
    from test_int4_gptq_pictures import _video_rows

    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B", pictures=False)
    weights = _spec_tuned(tmp_path, model, _video_rows(tmp_path))
    assert isinstance(weights, int4_gptq.Int4Weights)
    assert "20 of the rows carry a video" in str(weights.reason)
    assert "would fit its int4 to answers to videos" in str(weights.reason)


def test_an_onnx_head_is_read_in_float_where_onnxruntime_is_not_installed(
    script, tmp_path, monkeypatch
):
    # A checkpoint trained on pictures tunes in the vision export environment, which holds no
    # onnxruntime: the builder's 8 bits cannot be computed there, so the student reads the head
    # in float, as before, and the record says so (and gives the write step no codes to hold).
    class Weight:
        def detach(self):
            return self

        def to(self, device):
            return self

    head = types.SimpleNamespace(weight=Weight(), bias=None)

    def no_ort(torch, np, weight):
        raise ModuleNotFoundError("No module named 'onnxruntime'", name="onnxruntime")

    monkeypatch.setattr(script, "builder_head8", no_ort)
    monkeypatch.setattr(_FakeModel, "get_output_embeddings", lambda self: head)
    RECORDS.clear()
    _tune_main_order(
        script,
        tmp_path,
        monkeypatch,
        {"target": "onnx"},
        '{"prompt": "p", "completion": "c"}\n',
        gptq_extra={"head": {"name": "lm_head"}},
    )
    assert RECORDS[-1]["student_head"] == {"stored": "in float: onnxruntime is not here"}
    assert "lm_head" in RECORDS[-1]["student_in_float"]
