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


class _Gemma4Model(_VisionLanguageModel):
    """As `_VisionLanguageModel`, handing its language model per-layer inputs too, as Gemma 4's
    multimodal model does."""

    def __call__(self, input_ids, attention_mask, use_cache, **extra):
        ids = np.asarray(input_ids)
        per_layer = np.stack([ids * 100, ids * 1000], axis=-1)[..., None].astype(np.float32)
        original = list(self.language_model.hooks)

        def wrap(hook):
            def with_per_layer(mod, args, kwargs):
                return hook(mod, args, {**kwargs, "per_layer_inputs": per_layer.view(_Tensor)})

            return with_per_layer

        self.language_model.hooks[:] = [wrap(h) for h in original]
        try:
            return super().__call__(input_ids, attention_mask, use_cache, **extra)
        finally:
            self.language_model.hooks[:] = original


def test_a_gemma_4_picture_row_keeps_its_per_layer_inputs(script):
    torch = _np_torch()
    model = _Gemma4Model()
    example = ([3, 99, 4], [-100, -100, 4], {"pixel_values": _t(np.full((1, 2), 0.5))})
    (row,) = script.picture_rows(model, torch, model.language_model, [example])
    assert row["embeds"].tolist() == [[[3, 30], [0.5, 990], [4, 40]]]
    assert row["per_layer"].shape == (1, 3, 2, 1)
    assert row["per_layer"][0, :, :, 0].tolist() == [[300, 3000], [9900, 99000], [400, 4000]]


def test_a_row_without_per_layer_inputs_carries_none(script):
    torch = _np_torch()
    model = _VisionLanguageModel()
    example = ([3, 99], [-100, 4], {"pixel_values": _t(np.zeros((1, 2)))})
    (row,) = script.picture_rows(model, torch, model.language_model, [example])
    assert "per_layer" not in row


def test_per_layer_inputs_are_padded_with_zeros_under_the_same_mask(script):
    torch = _np_torch()
    a = {
        "ids": [1, 2],
        "embeds": np.ones((1, 2, 2), dtype=np.float32),
        "per_layer": np.arange(1, 5, dtype=np.float32).reshape(1, 2, 2, 1),
    }
    b = {
        "ids": [3],
        "embeds": np.ones((1, 1, 2), dtype=np.float32),
        "per_layer": np.full((1, 1, 2, 1), 7.0, dtype=np.float32),
    }
    inputs, mask = script.model_inputs(torch, [a, b], 0)
    assert set(inputs) == {"inputs_embeds", "attention_mask", "per_layer_inputs"}
    assert inputs["per_layer_inputs"].shape == (2, 2, 2, 1)
    assert inputs["per_layer_inputs"][..., 0].tolist() == [
        [[1, 2], [3, 4]],
        [[7, 7], [0, 0]],
    ]
    assert mask.tolist() == [[1, 1], [1, 0]]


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


def _main_with_pictures(
    script,
    tmp_path,
    monkeypatch,
    spec_extra,
    rows_text,
    processor_fails=False,
    model=None,
    torch_nn=None,
    calibration=None,
):
    """main() up to rendering, with torch and transformers stand-ins; what it rendered with.
    `model`: what the model's load gives, a stand-in that stops at its first use by default;
    `torch_nn`: the stand-in's `torch.nn`, for a run past rendering; `calibration`: what text
    rows render to, where they render at all (they stop the run by default)."""
    seen = {}

    class Loaded:
        chat_template = "t"

        def eval(self):
            return self

    class Loader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            seen.setdefault("loaded", []).append(args[0])
            return model if model is not None else Loaded()

    class Processor:
        tokenizer = types.SimpleNamespace(pad_token_id=0, chat_template="t")

    class ProcessorLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            seen["processor"] = args[0]
            if processor_fails:
                raise ValueError("no such processor")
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
    torch.no_grad = contextlib.nullcontext
    if torch_nn is not None:
        torch.nn = torch_nn
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Loader
    transformers.AutoModelForCausalLM = Loader
    transformers.AutoProcessor = ProcessorLoader
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        script, "calibration_ids", calibration_ids if calibration is None else calibration
    )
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
    # litetune's own picture path failing exports nothing; it is no finding about GPTQ.
    assert report["method"] == int4_gptq.GPTQ_UNFINISHED
    assert report["reason"].startswith("the rows with a picture could not be rendered")


def test_a_processor_that_does_not_load_exports_nothing_and_says_so(script, tmp_path, monkeypatch):
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    seen, report = _main_with_pictures(
        script,
        tmp_path,
        monkeypatch,
        {"images": IMAGES, "data_dir": "/split"},
        row,
        processor_fails=True,
    )
    assert report["method"] == int4_gptq.GPTQ_UNFINISHED
    assert report["reason"].startswith("the checkpoint's processor could not be loaded")
    assert "no such processor" in report["reason"] and "loaded" not in seen


def test_text_rows_are_rendered_as_text_rows_are(script, tmp_path, monkeypatch):
    # A text checkpoint: no picture spec, the rows as they always were.
    seen, report = _main_with_pictures(
        script, tmp_path, monkeypatch, {}, '{"prompt": "p", "completion": "c"}\n'
    )
    assert seen.get("text") is True and "pictures" not in seen and "processor" not in seen
    assert report["method"] == int4_gptq.ROUND_TO_NEAREST  # the stand-in's ValueError, as before


def test_a_picture_checkpoints_text_rows_are_refused_in_the_step_too(script, tmp_path, monkeypatch):
    seen, report = _main_with_pictures(
        script,
        tmp_path,
        monkeypatch,
        {"images": IMAGES, "data_dir": "/split"},
        '{"prompt": "p", "completion": "c"}\n',
    )
    assert report["method"] == int4_gptq.GPTQ_UNFINISHED
    assert "carry none" in report["reason"]
    assert not {"text", "pictures", "processor", "loaded"} & set(seen)


class _Linear:
    in_features = 33  # not a multiple of the group: GPTQ stops there, after the rows are made


class _Layers:
    pass


class _PictureModel:
    """What main() asks of a loaded picture model, up to the rows it calibrates on."""

    def __init__(self, layers):
        self.language_model = types.SimpleNamespace(children=lambda: iter([layers]))
        self.linear = _Linear()

    def eval(self):
        return self

    def get_output_embeddings(self):
        return None

    def get_input_embeddings(self):
        return None

    def named_modules(self):
        return [
            ("model", self),
            ("model.language_model", self.language_model),
            ("model.language_model.layers.0.q_proj", self.linear),
        ]

    def children(self):
        return iter([self.language_model])

    def get_submodule(self, name):
        assert name == "model.language_model"
        return self.language_model


def test_a_picture_checkpoint_calibrates_on_the_rows_the_model_gives_its_decoder(
    script, tmp_path, monkeypatch
):
    """main() past rendering: the rows GPTQ calibrates on are `picture_rows`', computed through
    the module that holds the decoder stack from the rendered examples, not the text rows."""
    layers = _Layers()
    model = _PictureModel(layers)
    seen = {}
    examples = [([1, 99, 2], [-100, -100, 2], {})] * 20

    def picture_examples(spec, tok, processor, rows):
        seen["rendered"] = len(rows)
        return examples, [2], [64] * len(rows)

    def picture_rows(model_, torch, language_model, given):
        seen["picture_rows"] = (model_ is model, language_model is model.language_model, given)
        return [{"ids": [1, 99, 2], "embeds": np.zeros((1, 3, 2), np.float32)}] * 20

    monkeypatch.setattr(script, "picture_examples", picture_examples)
    monkeypatch.setattr(script, "picture_rows", picture_rows)
    monkeypatch.setattr(script, "decoder_layers", lambda model_, torch: layers)
    monkeypatch.setattr(script, "row_length", lambda r: seen.setdefault("rows", []).append(r) or 3)
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    torch_nn = types.SimpleNamespace(Linear=_Linear)
    _, report = _main_with_pictures(
        script,
        tmp_path,
        monkeypatch,
        {"images": IMAGES, "data_dir": "/split", "auto_model": "AutoModelForCausalLM"},
        row,
        model=model,
        torch_nn=torch_nn,
    )
    assert seen["rendered"] == 20
    assert seen["picture_rows"] == (True, True, examples)
    assert all(isinstance(r, dict) and "embeds" in r for r in seen["rows"])
    assert report["method"] == int4_gptq.ROUND_TO_NEAREST
    assert "input width" in report["reason"]


def test_rows_that_do_not_run_through_the_model_export_nothing(script, tmp_path, monkeypatch):
    layers = _Layers()
    model = _PictureModel(layers)

    def picture_rows(*args):
        raise ValueError("the language model was not given inputs_embeds for a row")

    monkeypatch.setattr(
        script, "picture_examples", lambda *a: ([([1, 2], [-100, 2], {})], [2], [64])
    )
    monkeypatch.setattr(script, "picture_rows", picture_rows)
    monkeypatch.setattr(script, "decoder_layers", lambda model_, torch: layers)
    row = '{"prompt": "p", "completion": "c", "image": "images/a.png", "image_sha256": "x"}\n'
    _, report = _main_with_pictures(
        script,
        tmp_path,
        monkeypatch,
        {"images": IMAGES, "data_dir": "/split"},
        row,
        model=model,
        torch_nn=types.SimpleNamespace(Linear=_Linear),
    )
    assert report["method"] == int4_gptq.GPTQ_UNFINISHED
    assert report["reason"].startswith("the rows with a picture could not be run through the model")


class _NoDecoder:
    """A loaded model whose `get_decoder` gives nothing, with a stack elsewhere or none; the
    stand-in tokenizer too (`_main_with_pictures` loads both with one loader)."""

    chat_template = "t"
    pad_token_id = 0

    def __init__(self, decoder=None, stacks=()):
        self.decoder, self.stacks = decoder, list(stacks)

    def eval(self):
        return self

    def get_decoder(self):
        return self.decoder

    def modules(self):
        yield self
        yield from self.stacks


class _ModuleList(list):
    def modules(self):
        yield self


@pytest.mark.parametrize("asks", [True, False])
def test_a_decoder_get_decoder_does_not_give_ends_unfinished_not_rounded(
    script, tmp_path, monkeypatch, asks
):
    # Without `get_decoder` to ask, a model with no stack rounds to nearest as it always did.
    model = (
        _NoDecoder()
        if asks
        else types.SimpleNamespace(
            chat_template="t", pad_token_id=0, eval=lambda: model, modules=lambda: iter(())
        )
    )
    torch_nn = types.SimpleNamespace(Linear=_Linear, ModuleList=_ModuleList)
    _, report = _main_with_pictures(
        script,
        tmp_path,
        monkeypatch,
        {"batch": 8},
        '{"prompt": "p", "completion": "c"}\n',
        model=model,
        torch_nn=torch_nn,
        calibration=lambda *a: ([[1, 2, 3]] * 20, [3]),
    )
    if asks:
        assert report["method"] == int4_gptq.GPTQ_UNFINISHED
        assert "where the checkpoint's get_decoder() points" in report["reason"]
    else:
        assert report["method"] == int4_gptq.ROUND_TO_NEAREST
        assert report["reason"] == "no stack of decoder layers was found in the checkpoint"


# -- the host side: the picture spec from the checkpoint's own record -----------------------------

_BASES = (
    "LiquidAI/LFM2.5-VL-450M",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "OpenGVLab/InternVL3-1B-hf",
)


# Each model's `config.json` `model_type`, which `models.identify` reads beside the record.
_MODEL_TYPES = {
    "LiquidAI/LFM2.5-VL-450M": "lfm2_vl",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "smolvlm",
    "OpenGVLab/InternVL3-1B-hf": "internvl",
    "google/gemma-4-E2B-it": "gemma4",
}


def _record(spec):
    """The `images` record `tune` writes into a checkpoint's litetune.json for `spec`'s model."""
    from litetune.llm_images import PROCESSOR_FILES, TEMPLATE_FILE, pinned_template_sha256

    return {
        "vision_tokens": spec.vision_tokens,
        "template_repo": spec.template_source or "org/model",
        "template_revision": spec.template_revision,
        "template_file": TEMPLATE_FILE,
        "template_sha256": pinned_template_sha256(spec),
        "processor_sha256": {name: None for name in PROCESSOR_FILES},
        "frozen": {
            "checked": len(spec.frozen_prefixes),
            "per_prefix": {p: 1 for p in spec.frozen_prefixes},
            "changed": [],
            "missing": [],
        },
    }


def _expected(spec):
    """What the GPTQ step and the tuning are given for a checkpoint of `spec`'s model."""
    record = _record(spec)
    return json.loads(
        json.dumps(
            {
                "vision_tokens": record["vision_tokens"],
                "template_repo": record["template_repo"],
                "template_revision": record["template_revision"],
                "template_file": record["template_file"],
                "template_sha256": record["template_sha256"],
                **({"template_text": spec.template_text} if spec.template_text else {}),
                **dict(spec.script),
            }
        )
    )


def _beside(spec):
    """The `images` `tune` writes into train_config.json for a run on `spec`'s model: the settings
    the record and the spec pin, and the metadata `UNPINNED_PICTURE_FIELDS` allows."""
    from litetune.llm_images import PROCESSOR_FILES

    return {
        **_expected(spec),
        "processor_files": list(PROCESSOR_FILES),
        "frozen_prefixes": list(spec.frozen_prefixes),
    }


_SAID = object()


def _tuned(
    tmp_path,
    base="LiquidAI/LFM2.5-VL-450M",
    pictures=True,
    beside=_SAID,
    records=True,
    template=None,
):
    """A checkpoint `tune` wrote from `base`: its litetune.json, with the picture record when
    `pictures`, and the bundle template kept beside it when `template` (`pictures` unless named);
    with `records`, the tune.json and train_config.json beside it, the latter's `images`
    `beside` (what `tune` writes for the run unless named)."""
    from litetune import llm_images

    out = tmp_path / "tuned"
    model = out / "model"
    model.mkdir(parents=True)
    spec = llm_images.picture_spec_for(base)
    sidecar = {"base_model": base}
    if pictures and spec is not None:
        sidecar["images"] = _record(spec)
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    (model / "config.json").write_text(
        json.dumps({"model_type": _MODEL_TYPES.get(base, "qwen3")}), encoding="utf-8"
    )
    if (pictures if template is None else template) and spec is not None:
        (model / llm_images.TEMPLATE_FILE).write_text("the template", encoding="utf-8")
    if beside is _SAID:
        beside = _beside(spec) if pictures and spec is not None else None
    split = tmp_path / "split" / "train.jsonl"
    split.parent.mkdir()
    split.write_text("{}\n", encoding="utf-8")
    if records:
        (out / "tune.json").write_text(
            json.dumps({"request": {"model_dir": str(model), "data": str(split)}}),
            encoding="utf-8",
        )
        config = {"model_dir": str(model), "data": str(split), "images": beside}
        (out / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    return model, split


class _ScriptMustNotRun:
    """Stops `run_gptq` where it would run the script, once the spec is written."""

    name = "export-vision"

    def run(self, args, *a, **kwargs):
        raise AssertionError("the GPTQ script ran")


def _spec_of(tmp_path, model, data=None, **kwargs):
    """The spec `run_gptq` writes for `model`, calibrated on `data` (the recorded split unless
    named)."""
    source = int4_gptq.calibration_source(str(model), data)
    work = tmp_path / "work"
    with pytest.raises(AssertionError, match="the GPTQ script ran"):
        int4_gptq.run_gptq(
            _ScriptMustNotRun(),
            kwargs.pop("load", str(model)),
            source,
            work,
            rendering={},
            untie_head=False,
            timeout=None,
            **kwargs,
        )
    return json.loads((work / "gptq_spec.json").read_text(encoding="utf-8"))


def _run(tmp_path, model, data=None, **kwargs):
    return int4_gptq.run_gptq(
        _ScriptMustNotRun(),
        str(model),
        int4_gptq.calibration_source(str(model), data, **kwargs),
        tmp_path / "work",
        rendering={},
        untie_head=False,
        timeout=None,
    )


def _picture_rows(tmp_path, image="images/a.png", rows=1, text=False):
    picture = tmp_path / "x.png"
    picture.write_bytes(b"picture")
    data = tmp_path / "elsewhere" / "rows.jsonl"
    data.parent.mkdir(exist_ok=True)
    (data.parent / "images").mkdir(exist_ok=True)
    (data.parent / "images" / "a.png").write_bytes(b"picture")
    row = {"prompt": "p", "completion": "c"}
    if not text:
        row |= {"image": image, "image_sha256": hashlib.sha256(b"picture").hexdigest()}
    data.write_text((json.dumps(row) + "\n") * rows, encoding="utf-8")
    return data


@pytest.mark.parametrize("base", _BASES)
def test_the_picture_spec_comes_from_the_checkpoint_alone(tmp_path, base):
    """A picture checkpoint copied without the files beside it: its own litetune.json and its
    model's spec give what the rows are rendered with, as `convert` reads them."""
    from litetune import llm_images

    model, _ = _tuned(tmp_path, base, records=False)
    expected = _expected(llm_images.picture_spec_for(base))
    assert int4_gptq.checkpoint_pictures(str(model)) == expected
    data = _picture_rows(tmp_path)
    spec = _spec_of(tmp_path, model, data)
    assert spec["images"] == expected and spec["data_dir"] == str(data.parent)
    assert spec["auto_model"] == "AutoModelForImageTextToText"


@pytest.mark.parametrize("base", _BASES)
def test_a_config_beside_that_agrees_may_add_only_metadata_the_rows_are_not_rendered_by(
    tmp_path, base
):
    from litetune import llm_images

    spec = llm_images.picture_spec_for(base)
    expected = _expected(spec)
    model, _ = _tuned(tmp_path, base, beside=_beside(spec))
    # What `tune` writes beside the settings, for its merge and record: allowed, and not given
    # to the rows.
    assert int4_gptq.checkpoint_pictures(str(model)) == expected
    assert set(_beside(spec)) - set(expected) == int4_gptq.UNPINNED_PICTURE_FIELDS


@pytest.mark.parametrize("key", ["template_image", "answer_prefix", "vision_module"])
def test_a_config_beside_that_adds_a_setting_the_record_does_not_pin_is_refused(tmp_path, key):
    # LFM2.5-VL's spec gives none of these; a config beside it that does would render the rows
    # by a setting nothing holds to the run (a `template_image` the template never writes fails
    # every row with a picture).
    from litetune import llm_images

    spec = llm_images.LFM25_VL_450M
    assert key not in _expected(spec)
    model, _ = _tuned(tmp_path, beside={**_beside(spec), key: "absent-marker"})
    with pytest.raises(int4_gptq.PictureRecordError, match=f"records images.{key}, which"):
        int4_gptq.checkpoint_pictures(str(model))
    weights = _run(tmp_path, model, _picture_rows(tmp_path))
    assert weights.unfinished and f"images.{key}" in weights.reason
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize(
    "key, value",
    [("picture_size", [384, 384]), ("vision_tokens", 81), ("image_token", "<|image|>")],
)
def test_a_config_beside_that_contradicts_the_record_is_refused(tmp_path, key, value):
    from litetune import llm_images

    model, _ = _tuned(tmp_path, beside={**_beside(llm_images.LFM25_VL_450M), key: value})
    with pytest.raises(int4_gptq.PictureRecordError, match=f"records images.{key} "):
        int4_gptq.checkpoint_pictures(str(model))
    weights = _run(tmp_path, model, _picture_rows(tmp_path))
    assert weights.unfinished and f"images.{key}" in weights.reason
    assert not (tmp_path / "work").exists()


def test_a_config_beside_whose_images_are_not_an_object_is_refused(tmp_path):
    model, _ = _tuned(tmp_path, beside=["not", "an", "object"])
    with pytest.raises(int4_gptq.PictureRecordError, match="records 'images' as"):
        int4_gptq.checkpoint_pictures(str(model))


def test_a_record_that_is_not_its_models_is_refused_not_read_as_text(tmp_path):
    model, _ = _tuned(tmp_path)
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar["images"]["vision_tokens"] = 280
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(int4_gptq.PictureRecordError, match="could not be read"):
        int4_gptq.checkpoint_pictures(str(model))


_GEMMA4_BASES = (
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-31B-it",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
)


@pytest.mark.parametrize("base", _GEMMA4_BASES)
def test_a_gemma_4_picture_checkpoint_calibrates_on_its_pictures(tmp_path, base):
    # Its language model is given the per-layer inputs beside the embeddings
    # (`picture_rows`), so its GPTQ calibrates on the rows with their picture.
    from litetune import llm_images

    spec = llm_images.picture_spec_for(base)
    assert spec is not None and spec.gptq_pictures
    model, _ = _tuned(tmp_path, base, records=False)
    expected = _expected(spec)
    assert int4_gptq.checkpoint_pictures(str(model)) == expected
    data = _picture_rows(tmp_path)
    gptq = _spec_of(tmp_path, model, data)
    assert gptq["images"] == expected and gptq["data_dir"] == str(data.parent)
    # Gemma 4's rules name no class: `AutoModelForCausalLM` maps `gemma4` to
    # `Gemma4ForConditionalGeneration` in transformers 5.27.1, the model with its towers.
    assert "auto_model" not in gptq


def test_a_gemma_4_picture_checkpoint_is_not_calibrated_on_text_rows(tmp_path):
    model, _ = _tuned(tmp_path, "google/gemma-4-E2B-it")
    weights = _run(tmp_path, model, _picture_rows(tmp_path, text=True, rows=20))
    assert weights.unfinished
    assert "was trained on pictures, and the calibration rows" in weights.reason
    assert not (tmp_path / "work").exists()


def test_a_text_checkpoints_spec_is_what_it_was(tmp_path):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B")
    assert int4_gptq.checkpoint_pictures(str(model)) is None
    spec = _spec_of(tmp_path, model)
    assert not {"images", "data_dir", "auto_model"} & set(spec)
    assert int4_gptq.checkpoint_pictures("Qwen/Qwen3-0.6B") is None


def test_a_picture_checkpoint_is_not_calibrated_on_text_rows(tmp_path):
    model, _ = _tuned(tmp_path)
    weights = _run(tmp_path, model, _picture_rows(tmp_path, text=True, rows=20))
    assert weights.unfinished
    assert "was trained on pictures, and the calibration rows" in weights.reason
    assert "carry none" in weights.reason
    assert not (tmp_path / "work").exists()


def test_a_picture_checkpoint_is_not_calibrated_on_rows_it_writes_itself(tmp_path):
    model, _ = _tuned(tmp_path, records=False)
    weights = _run(tmp_path, model, None, self_generated=True)
    assert weights.unfinished
    assert "rows the model writes itself are text" in weights.reason


def test_a_picture_checkpoint_never_asks_for_rows_of_its_own(tmp_path):
    # Too few rows rounds, as for any checkpoint; it never asks the model for text in their place.
    model, _ = _tuned(tmp_path)
    spec = _spec_of(tmp_path, model, _picture_rows(tmp_path), may_generate=True)
    assert spec["generate"] is None


def test_a_calibration_file_that_is_not_utf8_is_refused_not_raised(tmp_path):
    model, _ = _tuned(tmp_path)
    data = tmp_path / "rows.jsonl"
    data.write_bytes(b"\xff\xfe not text\n")
    weights = _run(tmp_path, model, data)
    assert weights.unfinished
    assert weights.reason.startswith("the calibration rows' pictures were refused: ")


def test_a_repaired_copy_is_read_by_the_checkpoints_records(tmp_path):
    from litetune import llm_images

    # The exporter's repaired copy (`export.repaired_checkpoint`) holds no record of its own here.
    model, _ = _tuned(tmp_path, records=False)
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    data = _picture_rows(tmp_path)
    spec = _spec_of(tmp_path, model, data, load=str(shadow), record_of=str(model))
    assert spec["model"] == str(shadow)
    assert spec["images"] == _expected(llm_images.LFM25_VL_450M)
    assert spec["auto_model"] == "AutoModelForImageTextToText"


def test_the_loader_is_the_family_base_model_names(tmp_path):
    # A local checkpoint with no record of its own, named by --base-model, as `convert` plans it.
    model = tmp_path / "custom"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "other"}), encoding="utf-8")
    assert int4_gptq.loader_fields(str(model)) == {}
    assert int4_gptq.loader_fields(str(model), "LiquidAI/LFM2.5-VL-450M") == {
        "auto_model": "AutoModelForImageTextToText"
    }


def test_the_record_says_the_rows_had_pictures():
    weights = int4_gptq.Int4Weights(
        method=int4_gptq.GPTQ, report={"pictures": {"rows": 40, "soft_tokens": [64, 64]}}
    )
    assert weights.as_dict()["pictures"] == {"rows": 40, "soft_tokens": [64, 64]}
    assert int4_gptq.Int4Weights(method=int4_gptq.GPTQ, report={}).as_dict()["pictures"] is None


@pytest.mark.parametrize(
    "image", ["../x.png", str(Path("/tmp/x.png")), "images\\a.png", "C:/x.png", "images/none.png"]
)
def test_a_picture_the_split_does_not_hold_is_refused_before_the_script_runs(tmp_path, image):
    # `--calibration-data` is a file `tune` never read: its pictures are held to what a
    # split's are (`llm_images.split_media`) before the script reads any.
    model, _ = _tuned(tmp_path)
    weights = _run(tmp_path, model, _picture_rows(tmp_path, image))
    assert weights.unfinished
    assert weights.reason.startswith("the calibration rows' pictures were refused: ")
    assert not (tmp_path / "work").exists()


def test_rows_whose_pictures_the_split_holds_go_to_the_script(tmp_path):
    model, _ = _tuned(tmp_path)
    spec = _spec_of(tmp_path, model, _picture_rows(tmp_path))
    assert spec["images"]


def _video_rows(tmp_path, rows=20):
    """Rows that each name a video, as a split `prepare` wrote for SmolVLM2 names them."""
    data = tmp_path / "videos" / "rows.jsonl"
    data.parent.mkdir(exist_ok=True)
    row = {"prompt": "p", "completion": "c", "video": "video/m.json", "video_sha256": "a" * 64}
    data.write_text((json.dumps(row) + "\n") * rows, encoding="utf-8")
    return data


@pytest.mark.parametrize(
    ("base", "reason"),
    [("Qwen/Qwen3-0.6B", None), ("Qwen/Qwen3.5-0.8B", "takes a video as pairs of frames")],
)
def test_a_text_checkpoint_is_not_calibrated_on_rows_with_a_video(tmp_path, base, reason):
    # Its rows are rendered as their text: a video among them is refused by name, not
    # calibrated on as the row's text.
    model, _ = _tuned(tmp_path, base, pictures=False)
    weights = _run(tmp_path, model, _video_rows(tmp_path))
    assert weights.unfinished
    assert weights.reason.startswith("the calibration rows (")
    assert f"20 of the rows carry a video, and {model} is not" in weights.reason
    assert "would fit its int4 to answers to videos the model never sees" in weights.reason
    if reason is not None:
        assert reason in weights.reason
    assert not (tmp_path / "work").exists()


def _record_decision(model):
    """Records a decision in `model`'s litetune.json, as `tune` writes it; returns it."""
    from litetune.decisions import decision_from

    decision = decision_from({"question": "Which?", "options": [{"id": "a"}, {"id": "b"}]}, "q")
    sidecar = json.loads((model / "litetune.json").read_text(encoding="utf-8"))
    sidecar |= {"decision": decision.as_dict(), "decision_sha256": decision.digest()}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return decision


@pytest.mark.parametrize("damaged", [True, False])
def test_the_recorded_split_of_a_decision_checkpoint_holds_only_decision_prompts(tmp_path, damaged):
    model, split = _tuned(tmp_path, "Qwen/Qwen3-0.6B", pictures=False)
    decision = _record_decision(model)
    second = decision.render("x<|eot_id|>") + "\n" if damaged else decision.render("another")
    rows = [
        {"prompt": decision.render("a fine state"), "completion": "a"},
        {"prompt": second, "completion": "a"},
    ]
    split.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    discovered = int4_gptq.calibration_source(str(model), None)
    assert discovered.origin == int4_gptq.FROM_TUNE
    problem = int4_gptq.decision_rows_problem(str(model), discovered)
    if damaged:
        assert problem is not None
        assert "line 2: the prompt is not a state rendered with the decision" in problem
        assert _run(tmp_path, model).unfinished
    else:
        assert problem is None
    # Given by --calibration-data, the same file keeps today's reading: a row that does not
    # end with the decision is taken as it is.
    given = int4_gptq.calibration_source(str(model), split)
    assert int4_gptq.decision_rows_problem(str(model), given) is None


@pytest.mark.parametrize(("state", "refused"), [("x<|eot_id|>", True), ("a state", False)])
def test_a_decision_checkpoint_is_not_calibrated_on_a_state_tune_would_refuse(
    tmp_path, state, refused
):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B", pictures=False)
    decision = _record_decision(model)
    data = tmp_path / "rows.jsonl"
    # The row in question second, after a valid one: a reader that stops early misses it.
    rows = [
        {"prompt": decision.render("a fine state"), "completion": "a"},
        {"prompt": decision.render(state), "completion": "a"},
        {"prompt": "plain text", "completion": "c"},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    source = int4_gptq.CalibrationSource(data, "data", "the rows")
    problem = int4_gptq.decision_rows_problem(str(model), source)
    if refused:
        assert problem is not None and "line 2: the prompt contains '<|eot_id|>'" in problem
        weights = _run(tmp_path, model, data)
        assert weights.unfinished and "line 2: the prompt contains '<|eot_id|>'" in weights.reason
    else:
        assert problem is None


def test_rows_without_a_video_and_rows_the_model_writes_are_no_video_problem(tmp_path):
    model, _ = _tuned(tmp_path, "Qwen/Qwen3-0.6B", pictures=False)
    text = _picture_rows(tmp_path, text=True)
    source = int4_gptq.CalibrationSource(text, "data", "the rows")
    assert int4_gptq.unseen_video_problem(str(model), source) is None
    none = int4_gptq.CalibrationSource(None, int4_gptq.SELF_GENERATED, "the model's own")
    assert int4_gptq.unseen_video_problem(str(model), none) is None
