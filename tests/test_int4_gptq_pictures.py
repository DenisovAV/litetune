"""int4 by GPTQ on rows with a picture: the rows `tune` trained a picture checkpoint on.

The GPTQ script runs in an environment with torch, which the test environment does not
have: the parts that touch tensors run here on a numpy stand-in for the few torch calls
they make (`_np_torch`), and the model is a stand-in that calls the hook a real one would.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from litetune import int4_gptq, tune

IMAGES = {
    "vision_tokens": 64,
    "template_repo": "org/model",
    "template_revision": "abc",
    "template_sha256": hashlib.sha256(b"{{ messages }}").hexdigest(),
    "template_file": "litetune_bundle_template.jinja",
    "processor_settings": {"do_image_splitting": False},
    "picture_size": [512, 512],
    "image_token": "<image>",
}


@pytest.fixture
def script(tmp_path):
    import importlib.util

    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = tmp_path / "litetune_gptq.py"
    path.write_text(int4_gptq.gptq_script(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_litetune_gptq_pictures_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tensor(np.ndarray):
    """numpy with the torch methods the picture path calls on its tensors."""

    def detach(self):
        return self

    def float(self):
        return self.astype(np.float32).view(_Tensor)

    def is_floating_point(self):
        return self.dtype.kind == "f"

    def to(self, dtype):
        return self.astype(dtype).view(_Tensor)


def _t(array):
    return np.asarray(array).view(_Tensor)


def _np_torch():
    return types.SimpleNamespace(
        long=np.int64,
        float32=np.float32,
        zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype),
        ones=lambda shape, dtype=None: np.ones(shape, dtype=dtype),
        full=lambda shape, value, dtype=None: np.full(shape, value, dtype=dtype),
        tensor=lambda data, dtype=None: np.array(data, dtype=dtype),
        cat=lambda parts, dim=0: _t(np.concatenate(parts, axis=dim)),
        no_grad=contextlib.nullcontext,
    )


def test_the_gptq_script_renders_pictures_with_trainings_own_source(script):
    # One source for both: the rows GPTQ calibrates on are the sequences `tune` trained on.
    assert tune.PICTURE_EXAMPLES_SOURCE in int4_gptq.gptq_script()
    assert tune.PICTURE_EXAMPLES_SOURCE in tune._TRAIN_SCRIPT
    assert script.build_image_examples.__doc__ == tune_source_doc("build_image_examples")


def tune_source_doc(name):
    scope: dict = {"RunRefused": ValueError, "Path": Path, "IGNORE_INDEX": -100}
    exec(compile(tune.PICTURE_EXAMPLES_SOURCE, "pictures", "exec"), scope)  # noqa: S102
    return scope[name].__doc__


def test_text_rows_are_the_batch_they_always_were(script):
    torch = _np_torch()
    inputs, mask = script.model_inputs(torch, [[5, 6, 7], [8]], 0)
    assert set(inputs) == {"input_ids", "attention_mask"}
    assert inputs["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert inputs["attention_mask"] is mask


def test_rows_with_a_picture_are_given_as_embeddings_padded_with_zeros(script):
    torch = _np_torch()
    a = {"ids": [1, 2, 3], "embeds": np.arange(6, dtype=np.float32).reshape(1, 3, 2) + 1}
    b = {"ids": [4], "embeds": np.full((1, 1, 2), 9.0, dtype=np.float32)}
    inputs, mask = script.model_inputs(torch, [a, b], 7)
    assert set(inputs) == {"inputs_embeds", "attention_mask"}
    assert inputs["inputs_embeds"].tolist() == [
        [[1, 2], [3, 4], [5, 6]],
        [[9, 9], [0, 0], [0, 0]],
    ]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert script.row_length(a) == 3 and script.row_length([1, 2]) == 2


class _LanguageModel:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, hook, with_kwargs=False):
        assert with_kwargs
        self.hooks.append(hook)
        lm = self

        class Handle:
            def remove(self):
                lm.hooks.remove(hook)

        return Handle()


class _VisionLanguageModel:
    """Splices a picture's features in where the ids say, then calls its language model."""

    def __init__(self, give_embeds=True):
        self.language_model = _LanguageModel()
        self.give_embeds = give_embeds
        self.calls = []

    def __call__(self, input_ids, attention_mask, use_cache, **extra):
        self.calls.append({"input_ids": input_ids, "extra": extra})
        ids = np.asarray(input_ids)
        embeds = np.stack([ids, ids * 10], axis=-1).astype(np.float32).view(_Tensor)
        picture = np.asarray(extra["pixel_values"]).reshape(-1)
        embeds[0, ids[0] == 99, 0] = picture[0]
        kwargs = {"inputs_embeds": embeds} if self.give_embeds else {"input_ids": ids}
        for hook in list(self.language_model.hooks):
            hook(self.language_model, (), kwargs)
        raise AssertionError("the language model ran past the hook")


def test_each_picture_row_is_the_language_models_input_with_the_picture_spliced_in(script):
    torch = _np_torch()
    model = _VisionLanguageModel()
    example = ([3, 99, 4], [-100, -100, 4], {"pixel_values": _t(np.full((1, 2), 0.5))})
    rows = script.picture_rows(model, torch, model.language_model, [example])
    assert [r["ids"] for r in rows] == [[3, 99, 4]]
    assert rows[0]["embeds"].tolist() == [[[3, 30], [0.5, 990], [4, 40]]]
    # The processor's inputs went to the model with the ids; the hook is gone afterwards.
    assert model.calls[0]["extra"]["pixel_values"].tolist() == [[0.5, 0.5]]
    assert not model.language_model.hooks


def test_a_language_model_given_no_embeddings_is_refused(script):
    torch = _np_torch()
    model = _VisionLanguageModel(give_embeds=False)
    example = ([3, 99], [-100, 4], {"pixel_values": _t(np.zeros((1, 2)))})
    with pytest.raises(ValueError, match="not given inputs_embeds"):
        script.picture_rows(model, torch, model.language_model, [example])
    assert not model.language_model.hooks


def test_the_template_is_the_copy_tune_kept_held_to_its_digest(script, tmp_path, monkeypatch):
    def fetched(images, media="pictures"):
        raise AssertionError("fetched although a copy is kept")

    monkeypatch.setattr(script, "bundle_template", fetched)
    (tmp_path / IMAGES["template_file"]).write_bytes(b"{{ messages }}")
    assert script.picture_template(tmp_path, IMAGES) == "{{ messages }}"
    (tmp_path / IMAGES["template_file"]).write_bytes(b"{{ other }}")
    with pytest.raises(ValueError, match="hashes to"):
        script.picture_template(tmp_path, IMAGES)


def test_without_a_kept_copy_the_template_is_fetched_as_training_fetched_it(
    script, tmp_path, monkeypatch
):
    monkeypatch.setattr(script, "bundle_template", lambda images: (b"t", "d", "r"))
    assert script.picture_template(tmp_path, IMAGES) == "t"


def _main_with_pictures(script, tmp_path, monkeypatch, spec_extra, rows_text):
    """main() up to rendering, with torch and transformers stand-ins; what it rendered with."""
    seen = {}

    class Loaded:
        chat_template = "t"

        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            seen.setdefault("loaded", []).append(args[0])
            return Loaded()

    class Processor:
        tokenizer = types.SimpleNamespace(pad_token_id=0, chat_template="t")

    class ProcessorLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            seen["processor"] = args[0]
            return Processor()

    def build_image_examples(tok, processor, rows, data_dir, *args):
        seen["pictures"] = (data_dir, [r.get("image") for r in rows], args[1])
        raise ValueError("stop here")

    def calibration_ids(*args, **kwargs):
        seen["text"] = True
        raise ValueError("stop here")

    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None
    torch.float32 = "float32"
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    transformers.AutoProcessor = ProcessorLoader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(script, "calibration_ids", calibration_ids)
    monkeypatch.setattr(script, "build_image_examples", build_image_examples)
    monkeypatch.setattr(script, "set_processor", lambda p, s: seen.setdefault("settings", s))
    monkeypatch.setattr(script, "picture_template", lambda model, images: "the bundle's")
    data = tmp_path / "rows.jsonl"
    data.write_text(rows_text * 20, encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model": "m",
                "data": str(data),
                "min_rows": 16,
                "rows": 256,
                "seed": 0,
                "max_tokens": 512,
                "rendering": {"runtime_rendered": True},
                **spec_extra,
            }
        ),
        encoding="utf-8",
    )
    result = tmp_path / "gptq.json"
    with pytest.raises(SystemExit):
        script.main(str(spec), str(result))
    return seen, json.loads(result.read_text(encoding="utf-8"))


def test_rows_with_a_picture_are_rendered_as_training_rendered_them(script, tmp_path, monkeypatch):
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    seen, report = _main_with_pictures(
        script, tmp_path, monkeypatch, {"images": IMAGES, "data_dir": "/split"}, row
    )
    assert seen["pictures"] == ("/split", ["images/a.png"] * 20, "the bundle's")
    assert "text" not in seen
    assert seen["processor"] == "m" and seen["settings"] == IMAGES["processor_settings"]
    assert report["reason"].startswith("the calibration rows could not be rendered")


@pytest.mark.parametrize(
    "extra, row",
    [
        # A text checkpoint: no picture spec, the rows as they always were.
        ({}, '{"prompt": "p", "completion": "c"}\n'),
        # A picture checkpoint calibrated on text rows (`--calibration-data`): text.
        ({"images": IMAGES, "data_dir": "/split"}, '{"prompt": "p", "completion": "c"}\n'),
    ],
)
def test_text_rows_are_rendered_as_text_rows_are(script, tmp_path, monkeypatch, extra, row):
    seen, _ = _main_with_pictures(script, tmp_path, monkeypatch, extra, row)
    assert seen.get("text") is True and "pictures" not in seen and "processor" not in seen


def _tuned(tmp_path, images=None, base="LiquidAI/LFM2.5-VL-450M"):
    out = tmp_path / "tuned"
    model = out / "model"
    model.mkdir(parents=True)
    (model / "litetune.json").write_text(json.dumps({"base_model": base}), encoding="utf-8")
    split = tmp_path / "split" / "train.jsonl"
    split.parent.mkdir()
    split.write_text("{}\n", encoding="utf-8")
    (out / "tune.json").write_text(
        json.dumps({"request": {"model_dir": str(model), "data": str(split)}}), encoding="utf-8"
    )
    config = {"model_dir": str(model), "data": str(split), "images": images}
    (out / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    return model, split


def _spec_of(tmp_path, model):
    source = int4_gptq.calibration_source(str(model), None)
    spec = tmp_path / "spec.json"
    int4_gptq._write_spec(
        spec,
        model=str(model),
        source=source,
        work=tmp_path,
        checkpoint=tmp_path / "ck",
        rendering={},
        untie_head=False,
        keep_tied_head=False,
        progress_out=None,
    )
    return json.loads(spec.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "base",
    [
        "LiquidAI/LFM2.5-VL-450M",
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "OpenGVLab/InternVL3-1B-hf",
    ],
)
def test_the_gptq_step_is_given_the_picture_spec_tune_trained_with(tmp_path, base):
    model, split = _tuned(tmp_path, IMAGES, base)
    assert int4_gptq.recorded_images(str(model)) == IMAGES
    spec = _spec_of(tmp_path, model)
    assert spec["images"] == IMAGES and spec["data_dir"] == str(split.parent)


def test_gemma_4_e2b_trained_on_pictures_calibrates_on_their_text_as_measured(tmp_path):
    # Its language model takes per-layer inputs from the token ids beside the embeddings,
    # which the picture rows' seam does not carry (`PictureSpec.gptq_pictures`).
    model, _ = _tuned(tmp_path, IMAGES, "google/gemma-4-E2B-it")
    assert int4_gptq.recorded_images(str(model)) is None
    assert "images" not in _spec_of(tmp_path, model)


def test_a_text_checkpoints_spec_is_what_it_was(tmp_path):
    model, _ = _tuned(tmp_path, None)
    assert int4_gptq.recorded_images(str(model)) is None
    spec = _spec_of(tmp_path, model)
    assert "images" not in spec and "data_dir" not in spec
    assert int4_gptq.recorded_images("Qwen/Qwen3-0.6B") is None


def test_the_record_says_the_rows_had_pictures():
    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ, report={"pictures": {"rows": 40, "soft_tokens": [64, 64]}}
    )
    assert weights.as_dict()["pictures"] == {"rows": 40, "soft_tokens": [64, 64]}
    assert int4_gptq.Int4Weights(method=int4_gptq.GPTQ, report={}).as_dict()["pictures"] is None


class _ScriptMustNotRun:
    name = "export-vision"

    def run(self, *args, **kwargs):
        raise AssertionError("the GPTQ script ran")


def _rows_file(tmp_path, image):
    picture = tmp_path / "x.png"
    picture.write_bytes(b"picture")
    data = tmp_path / "elsewhere" / "rows.jsonl"
    data.parent.mkdir(exist_ok=True)
    (data.parent / "images").mkdir(exist_ok=True)
    (data.parent / "images" / "a.png").write_bytes(b"picture")
    row = {
        "prompt": "p",
        "completion": "c",
        "image": image,
        "image_sha256": hashlib.sha256(b"picture").hexdigest(),
    }
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return data


@pytest.mark.parametrize(
    "image", ["../x.png", str(Path("/tmp/x.png")), "images\\a.png", "C:/x.png", "images/none.png"]
)
def test_a_picture_the_split_does_not_hold_is_refused_before_the_script_runs(tmp_path, image):
    # `--calibration-data` is a file `tune` never read: its pictures are held to what a
    # split's are (`llm_images.split_media`) before the script reads any.
    model, _ = _tuned(tmp_path, IMAGES)
    source = int4_gptq.calibration_source(str(model), _rows_file(tmp_path, image))
    weights = int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        source,
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
    )
    assert weights.unfinished
    assert weights.reason.startswith("the calibration rows' pictures were refused: ")
    assert not (tmp_path / "work").exists()


def test_rows_whose_pictures_the_split_holds_go_to_the_script(tmp_path):
    model, _ = _tuned(tmp_path, IMAGES)
    source = int4_gptq.calibration_source(str(model), _rows_file(tmp_path, "images/a.png"))
    with pytest.raises(AssertionError, match="the GPTQ script ran"):
        int4_gptq.run_gptq(
            _ScriptMustNotRun(),
            str(model),
            source,
            tmp_path / "work",
            rendering={},
            untie_head=False,
            timeout=None,
        )
