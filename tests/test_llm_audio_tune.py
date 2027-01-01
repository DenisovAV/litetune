"""`tune` on Gemma 4 E2B rows that carry an audio clip: the parent's choices and the real script.

The parent is driven with `test_tune`'s `FakeTrainer`. The script runs for real
against stubs of torch (`test_llm_images_tune`'s), numpy, transformers, peft and
huggingface_hub written here: the processor stub expands the template's audio
placeholder into `LITETUNE_STUB_SOFT` soft tokens between the two markers and
returns features made from the samples it was given. The audio attention
source (`llm_audio.AUDIO_ATTENTION_SOURCE`, run against a real tower shape in
`test_llm_audio`) is swapped for a stub that logs its calls, so a test here
fails when the script stops making one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import mark_provisioned
from llm_audio_fixtures import attention_ok, write_wav
from llm_image_fixtures import frozen_ok, pin_template
from test_llm_audio_prepare import NO_AUDIO
from test_llm_images_tune import _STUB_HUB, _STUB_TORCH_IMAGES
from test_llm_images_tune import _split as picture_split
from test_tune import _STUB_PEFT, FakeTrainer, check_named, run_real_script, stub_log

from litetune import envs, llm_images
from litetune import tune as tune_module
from litetune.checks import Outcome
from litetune.llm_audio import (
    AUDIO_ATTENTION_SOURCE,
    AUDIO_SPECS,
    MAX_AUDIO_TOKENS,
    audio_models,
    audio_record,
)
from litetune.llm_images import (
    FROZEN_PREFIXES,
    PROCESSOR_FILES,
    TEMPLATE_FILE,
    TEMPLATE_REVISION,
    processor_file_digest,
)
from litetune.prompt_mode import PromptMode, PromptModeDecision
from litetune.tune import (
    _TRAIN_SCRIPT,
    AUDIO_CHECK,
    AUDIO_MICRO_BATCH_SOURCE,
    AUDIO_RECORD_CHECK,
    DELIVERY_CHECK,
    FROZEN_CHECK,
    IMAGE_MICRO_BATCH_SOURCE,
    TRAINING_CHECK,
    TuneRequest,
    _refuse_audio_here,
    decide_micro_batch_size,
    run_tune,
)

MODEL = "google/gemma-4-E2B-it"
TEMPLATE_REPO = "litert-community/gemma-4-E2B-it-litert-lm"
BUNDLE_TEMPLATE = "{{ bos_token }}<|turn>user\n{# the bundle's #}"
REVISION = "b3ca0d2f076785a8f4b2219ddbd2bdb99954eae1"
AUDIO_SPEC = {
    "max_audio_tokens": MAX_AUDIO_TOKENS,
    "order": "text,audio",
    "audio_token": "<|audio|>",
    "template_repo": TEMPLATE_REPO,
    "template_revision": TEMPLATE_REVISION,
    "template_file": TEMPLATE_FILE,
    "processor_files": list(PROCESSOR_FILES),
    "frozen_prefixes": list(FROZEN_PREFIXES),
}


def _split(tmp_path: Path, n: int = 8, prompt: str = "which word is this") -> Path:
    split = tmp_path / "split"
    audio = split / "audio"
    audio.mkdir(parents=True)
    lines = []
    for i in range(n):
        staged = write_wav(tmp_path / "staged" / f"{i}.wav", seed=i)
        sha = hashlib.sha256(staged.read_bytes()).hexdigest()
        (audio / f"{sha}.wav").write_bytes(staged.read_bytes())
        lines.append(
            json.dumps(
                {
                    "prompt": prompt,
                    "completion": "yes" if i % 2 else "no",
                    "target": None,
                    "audio": f"audio/{sha}.wav",
                    "audio_sha256": sha,
                    "source_line": i + 1,
                }
            )
        )
    (split / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split / "train.jsonl"


def _request(tmp_path: Path, **kwargs: Any) -> TuneRequest:
    params: dict[str, Any] = {
        "model": MODEL,
        "data": kwargs.pop("data", None) or _split(tmp_path),
        "output_dir": tmp_path / "tuned",
        "method": "lora",
    }
    params.update(kwargs)
    return TuneRequest(**params)


def _text_split(tmp_path: Path) -> Path:
    data = tmp_path / "text.jsonl"
    data.write_text(
        "".join(json.dumps({"prompt": f"q {i}", "completion": "a"}) + "\n" for i in range(8)),
        encoding="utf-8",
    )
    return data


# ---------------------------------------------------------------------------
# The parent
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    pin_template(monkeypatch, BUNDLE_TEMPLATE)


@pytest.fixture
def trainer(monkeypatch, tmp_path) -> FakeTrainer:
    """`test_tune`'s fake training environment, every stage environment answering."""
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeTrainer()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def test_a_split_with_clips_trains_in_train_audio_with_the_audio_spec(trainer, tmp_path):
    result = run_tune(_request(tmp_path))
    seen = check_named(result, AUDIO_CHECK)
    assert seen.outcome is Outcome.PASSED
    assert seen.observed["clips"] == 8 and seen.observed["rows"] == 8
    assert result.request.env is envs.TRAIN_AUDIO
    assert result.request.trains_audio and not result.request.trains_pictures
    (config,) = trainer.configs
    assert config["audio"] == {**AUDIO_SPEC, "template_sha256": tune_module.TEMPLATE_SHA256}
    assert config["images"] is None
    assert config["prompt_mode"] == "runtime_rendered"
    # LoRA on the text tower only.
    assert config["lora_container"] == "language_model"
    assert config["micro_batch_size"] == 1
    assert config["micro_batch_size_source"] == AUDIO_MICRO_BATCH_SOURCE
    report = result.as_dict()
    assert report["request"]["environment"]["name"] == envs.TRAIN_AUDIO.name


def test_text_and_picture_runs_carry_no_audio_spec(trainer, tmp_path):
    """Not even a null: a text or picture run's spec and report are what they were."""
    text = run_tune(_request(tmp_path / "t", data=_text_split(tmp_path)))
    assert text.request.env is envs.TRAIN
    assert not text.request.trains_audio
    pictures = run_tune(_request(tmp_path / "p", data=picture_split(tmp_path)))
    assert pictures.request.env is envs.TRAIN_VISION
    for result, config in zip((text, pictures), trainer.configs, strict=True):
        assert "audio" not in config
        assert "audio" not in result.as_dict()["request"]
        assert not any(c.name == AUDIO_CHECK for c in result.checks.checks)


def _metrics_payload() -> dict[str, Any]:
    return {
        "n_examples": 8,
        "supervised_tokens": 8,
        "total_tokens": 80,
        "masked_tokens": 72,
        "supervised_token_fraction": 0.1,
        "epochs": [],
    }


def test_metrics_without_an_audio_record_say_nothing_of_audio():
    shown = tune_module.TrainingMetrics.from_dict(_metrics_payload()).as_dict()
    assert "audio" not in shown
    record = _audio_metrics()["audio"]
    with_audio = tune_module.TrainingMetrics.from_dict({**_metrics_payload(), "audio": record})
    assert with_audio.as_dict()["audio"] == record


def test_a_picture_refusal_outside_the_family_is_named_for_pictures(trainer, tmp_path):
    """A row's `audio` is not read there, so it does not name the refusal either."""
    data = tmp_path / "rows.jsonl"
    rows = [
        {"prompt": "p", "completion": "c", "audio": "audio/x.wav"},
        {"prompt": "p", "completion": "c", "image": "images/x.jpg", "image_sha256": "0" * 64},
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = run_tune(_request(tmp_path, model="google/gemma-3-270m-it", data=data))
    refused = check_named(result, tune_module.IMAGES_CHECK)
    assert refused.outcome is Outcome.FAILED and "gives no picture" in refused.detail
    assert not any(c.name == AUDIO_CHECK for c in result.checks.checks)
    assert trainer.calls == []


@pytest.mark.parametrize(
    ("model", "spec"),
    [
        ("google/gemma-4-E4B-it", llm_images.GEMMA4_E4B),
        ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", llm_images.BOLT_E2B),
        ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", llm_images.BOLT_E4B),
    ],
)
def test_the_other_audio_models_train_their_clips_with_their_spec(trainer, tmp_path, model, spec):
    result = run_tune(_request(tmp_path, model=model))
    assert check_named(result, AUDIO_CHECK).outcome is Outcome.PASSED
    assert result.request.trains_audio
    assert result.request.env is envs.TRAIN_AUDIO
    (config,) = trainer.configs
    audio = config["audio"]
    assert audio["template_revision"] == spec.template_revision
    assert audio["template_sha256"] == spec.template_sha256
    assert audio["frozen_prefixes"] == list(spec.frozen_prefixes)
    assert audio["max_audio_tokens"] == MAX_AUDIO_TOKENS
    assert "template_text" not in audio


@pytest.mark.parametrize(
    "model", ["google/gemma-4-31B-it", "google/gemma-3-270m-it", "google/gemma-4-E4B"]
)
def test_a_model_that_takes_no_clips_is_refused_naming_the_audio_models(tmp_path, model):
    refused = _refuse_audio_here(_request(tmp_path, model=model), PromptMode.RUNTIME_RENDERED)
    assert refused is not None and refused.outcome is Outcome.FAILED
    assert f"{model} is not {audio_models()}, the models litetune trains on audio" in (
        refused.detail
    )
    for spec in AUDIO_SPECS:
        assert spec.model in refused.detail


@pytest.mark.parametrize("model", NO_AUDIO)
def test_tune_refuses_a_split_with_clips_for_a_model_that_takes_none(trainer, tmp_path, model):
    # Not trained as the rows' text: the answers would be to clips the model never hears.
    result = run_tune(_request(tmp_path, model=model))
    refused = check_named(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert model in refused.detail and "carry an audio clip" in refused.detail
    assert trainer.configs == []


def test_a_split_that_cannot_be_read_again_for_its_clips_is_refused(trainer, tmp_path, monkeypatch):
    # The count of rows with a clip fails closed: a read fault is a refusal, never "no clips".
    def unreadable(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(tune_module, "audio_rows_in", unreadable)
    result = run_tune(_request(tmp_path, model="Qwen/Qwen3-0.6B"))
    refused = check_named(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED and "Input/output error" in refused.detail
    assert trainer.configs == []


def test_a_checkpoint_of_another_audio_model_is_refused_naming_its_base(tmp_path):
    checkpoint = tmp_path / "e4b-tuned"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(
        json.dumps({"base_model": "google/gemma-4-E4B-it"}), encoding="utf-8"
    )
    refused = _refuse_audio_here(
        _request(tmp_path, model=str(checkpoint)), PromptMode.RUNTIME_RENDERED
    )
    assert refused is not None
    assert "a checkpoint trained from google/gemma-4-E4B-it" in refused.detail
    assert "train again from --model google/gemma-4-E4B-it" in refused.detail


def test_one_clip_per_forward_unless_one_was_declared():
    decided = decide_micro_batch_size(None, 8, "cuda", audio=True)
    assert (decided.size, decided.source) == (1, AUDIO_MICRO_BATCH_SOURCE)
    assert decide_micro_batch_size(1, 8, "cuda", audio=True).source == "declared"
    # The picture path keeps its own source.
    assert decide_micro_batch_size(None, 8, "mps", pictures=True).source == (
        IMAGE_MICRO_BATCH_SOURCE
    )


@pytest.mark.parametrize(
    ("kwargs", "said"),
    [
        ({"model": "google/gemma-4-E2B"}, "is not google/gemma-4-E2B-it, google/gemma-4-E4B-it"),
        ({"model": "google/gemma-4-E2B"}, "name it as --model google/gemma-4-E2B-it"),
        ({"method": "full"}, "--method full was asked"),
        (
            {"prompt_mode": PromptMode.PRERENDERED, "force_prompt_mode": True},
            "the prompt mode is prerendered",
        ),
        ({"micro_batch_size": 2}, "--micro-batch-size 2 was asked"),
    ],
)
def test_what_cannot_train_clips_is_refused_before_the_environment(trainer, tmp_path, kwargs, said):
    result = run_tune(_request(tmp_path, **kwargs))
    refused = check_named(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert said in refused.detail
    assert "audio clip" in refused.detail
    assert trainer.calls == []


def test_a_declared_micro_batch_of_one_is_kept_for_clips(trainer, tmp_path):
    result = run_tune(_request(tmp_path, micro_batch_size=1))
    assert check_named(result, AUDIO_CHECK).outcome is Outcome.PASSED
    assert trainer.configs[0]["micro_batch_size"] == 1


def test_declarations_with_clips_are_refused(trainer, tmp_path):
    tools = tmp_path / "tools.json"
    tools.write_text("[]", encoding="utf-8")
    result = run_tune(_request(tmp_path, declarations=tools))
    assert "carry an audio clip, and declarations were given" in (
        check_named(result, AUDIO_CHECK).detail
    )
    assert trainer.calls == []


def test_a_decision_with_clips_is_refused(tmp_path):
    request = _request(tmp_path, decision=tmp_path / "decision.json")
    refused = _refuse_audio_here(request, PromptMode.RUNTIME_RENDERED)
    assert refused is not None and "a decision was given" in refused.detail


def test_a_family_with_no_template_repository_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(tune_module, "bundle_template_repo", lambda model: None)
    refused = _refuse_audio_here(_request(tmp_path), PromptMode.RUNTIME_RENDERED)
    assert refused is not None and "no bundle template to train the audio clips on" in (
        refused.detail
    )


def test_adapter_delivery_with_clips_trains_on_gemma4(trainer, tmp_path):
    """Gemma 4 E2B's base keeps its audio encoder (`ModelRules.lora_base_audio`)."""
    result = run_tune(_request(tmp_path, delivery="adapter"))
    assert not any(c.name == DELIVERY_CHECK for c in result.checks.checks)
    assert trainer.calls


def test_clips_with_an_adapter_are_refused_where_the_base_has_no_audio_encoder(tmp_path):
    from litetune import models

    rules = models.identify("google/gemma-3-270m-it")
    request = _request(tmp_path, model="google/gemma-3-270m-it", delivery="adapter")

    refused = tune_module._refuse_adapter_delivery(request, rules, pictures=False, audio=True)

    assert refused is not None
    # The families whose base keeps an audio encoder, of those litetune trains on clips.
    assert "an audio encoder only for nemotron-3.5-bolt-e2b, gemma-4-e2b;" in refused.detail


def test_a_clip_changed_since_prepare_is_refused_before_the_environment(trainer, tmp_path):
    data = _split(tmp_path)
    next((data.parent / "audio").iterdir()).write_bytes(b"another clip")
    result = run_tune(_request(tmp_path, data=data))
    refused = check_named(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert "changed after `prepare` wrote the split" in refused.detail
    assert trainer.calls == []


def test_a_split_of_clips_and_pictures_is_refused(trainer, tmp_path):
    data = _split(tmp_path)
    lines = data.read_text(encoding="utf-8").splitlines()
    picture = data.parent / "images" / ("0" * 64 + ".jpg")
    picture.parent.mkdir()
    picture.write_bytes(b"x")
    lines[3] = json.dumps({"prompt": "p", "completion": "c", "image": "images/x.jpg"})
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = run_tune(_request(tmp_path, data=data))
    refused = check_named(result, AUDIO_CHECK)
    assert refused.outcome is Outcome.FAILED
    assert "A split carries one kind of media" in refused.detail
    assert trainer.calls == []


def _audio_metrics(**changes: Any) -> dict[str, Any]:
    record = {
        "max_audio_tokens": MAX_AUDIO_TOKENS,
        "order": "text,audio",
        "template_sha256": tune_module.TEMPLATE_SHA256,
        "processor_sha256": {name: "a" * 64 for name in PROCESSOR_FILES},
        "frozen": frozen_ok(),
        "attention": attention_ok(),
    }
    record.update(changes)
    return {"audio": record}


def test_a_run_whose_record_convert_reads_passes_both_checks(trainer, tmp_path):
    trainer.metrics_extra = _audio_metrics()
    result = run_tune(_request(tmp_path))
    assert check_named(result, FROZEN_CHECK).outcome is Outcome.PASSED
    assert check_named(result, AUDIO_RECORD_CHECK).outcome is Outcome.PASSED


@pytest.mark.parametrize(
    ("changes", "check", "said"),
    [
        (
            {"frozen": {**frozen_ok(), "changed": ["model.audio_tower.x"]}},
            FROZEN_CHECK,
            "1 tensor(s) changed",
        ),
        ({"attention": None}, AUDIO_RECORD_CHECK, "mask was checked"),
        (
            {"attention": {**attention_ok(), "padding": {"padding_drift": 0.04}}},
            AUDIO_RECORD_CHECK,
            "output unmoved by padding",
        ),
    ],
)
def test_a_record_that_does_not_show_a_sound_run_fails(trainer, tmp_path, changes, check, said):
    trainer.metrics_extra = _audio_metrics(**changes)
    result = run_tune(_request(tmp_path))
    failed = check_named(result, check)
    assert failed.outcome is Outcome.FAILED
    assert said in failed.detail
    assert result.outcome is not Outcome.PASSED


def test_a_run_that_reported_no_audio_record_is_unchecked(trainer, tmp_path):
    result = run_tune(_request(tmp_path))
    assert check_named(result, FROZEN_CHECK).outcome is Outcome.UNCHECKED
    assert "audio tower" in check_named(result, FROZEN_CHECK).detail
    assert check_named(result, AUDIO_RECORD_CHECK).outcome is Outcome.UNCHECKED


def test_a_text_run_has_neither_audio_check(trainer, tmp_path):
    result = run_tune(_request(tmp_path, data=_text_split(tmp_path)))
    assert check_named(result, TRAINING_CHECK).outcome is Outcome.PASSED
    names = {c.name for c in result.checks.checks}
    assert FROZEN_CHECK not in names and AUDIO_RECORD_CHECK not in names


# ---------------------------------------------------------------------------
# The real script, against stubs
# ---------------------------------------------------------------------------

_STUB_NUMPY = """
import struct

float32 = "float32"


class _Array(list):
    dtype = None

    def astype(self, dtype):
        out = _Array(self)
        out.dtype = dtype
        return out

    def __truediv__(self, divisor):
        out = _Array([value / divisor for value in self])
        out.dtype = self.dtype
        return out


def frombuffer(data, dtype=None):
    if dtype != "<i2":
        raise TypeError("the stub reads little-endian int16 only, not %r" % (dtype,))
    out = _Array(struct.unpack("<%dh" % (len(data) // 2), data))
    out.dtype = dtype
    return out
"""

_STUB_TRANSFORMERS_AUDIO = """
import json
import os
import re
from pathlib import Path

import torch

SPECIAL = {"<bos>": 2, "<|audio>": 256000, "<|audio|>": 258881, "<audio|>": 258883,
           "<turn|>": 106}


def _log(record):
    with open(os.environ["LITETUNE_STUB_LOG"], "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\\n")


def _ids(text):
    out = []
    for piece in re.split(r"(<bos>|<\\|audio>|<\\|audio\\|>|<audio\\|>|<turn\\|>)", text):
        if piece in SPECIAL:
            out.append(SPECIAL[piece])
        else:
            out.extend(1000 + len(word) for word in piece.split())
    return out


class _Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def convert_tokens_to_ids(self, token):
        return SPECIAL[token]

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": ([2] if add_special_tokens else []) + _ids(text)}

    def apply_chat_template(self, messages, chat_template=None, tokenize=False,
                            add_generation_prompt=False, tools=None):
        _log({"event": "chat_template", "template": chat_template, "messages": messages})
        out = "<bos>user "
        content = messages[0]["content"]
        if isinstance(content, str):
            out += content
        else:
            for part in content:
                out += "<|audio|>" if part["type"] == "audio" else part["text"]
        out += "<turn|>\\nmodel "
        if len(messages) > 1:
            out += messages[1]["content"] + "<turn|>\\n"
        return out

    def decode(self, ids):
        return " ".join(f"<{i}>" for i in ids)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "chat_template.jinja"):
            (Path(path) / name).write_text(name, encoding="utf-8")
        (Path(path) / "tokenizer_config.json").write_text(
            json.dumps({"name": "tokenizer_config.json", "vocab_file": str(path)}),
            encoding="utf-8",
        )


class Gemma4AudioFeatureExtractor:
    pass


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.feature_extractor = Gemma4AudioFeatureExtractor()

    def __call__(self, text=None, audio=None, return_tensors=None, add_special_tokens=True):
        soft = int(os.environ.get("LITETUNE_STUB_SOFT", "4"))
        samples = audio[0]
        _log({"event": "processor", "text": text, "clips": len(audio),
              "samples": len(samples), "first": list(samples[:3]), "dtype": samples.dtype,
              "add_special_tokens": add_special_tokens})
        expanded = text.replace("<|audio|>", "<|audio>" + "<|audio|>" * soft + "<audio|>")
        ids = _ids(expanded)
        # Features made from the clip, so a test can tell whose reached where.
        features = torch._Tensor([[float(samples[0]), float(len(samples))]])
        features.floating = True
        return {
            "input_ids": torch._Tensor([torch._Tensor(ids)]),
            "attention_mask": torch._Tensor([torch._Tensor([1] * len(ids))]),
            "input_features": features,
            "input_features_mask": torch._Tensor([[True, True, False]]),
            "mm_token_type_ids": torch._Tensor(
                [torch._Tensor([3 if i == 258881 else 0 for i in ids])]
            ),
        }

    def save_pretrained(self, path):
        (Path(path) / "processor_config.json").write_text(
            json.dumps({"feature_extractor": "Gemma4AudioFeatureExtractor"}), encoding="utf-8"
        )


class AutoProcessor:
    @staticmethod
    def from_pretrained(model, **kwargs):
        _log({"event": "load_processor", "model": model})
        return _Processor()


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, **kwargs):
        raise AssertionError("an audio run takes the processor's tokenizer")


class _Logits:
    def __init__(self, rows, positions):
        self.rows = rows
        self.positions = positions
        self.shape = (rows, positions, 7)

    def float(self):
        return self

    def reshape(self, *shape):
        return self


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _Config:
    use_cache = True

    def __init__(self):
        self.audio_config = object()
        self.text_config = object()
        # The commit transformers resolved the base to, which an adapter's records name.
        self._commit_hash = "c0ffee"


class _Parameter:
    requires_grad = True

    def __init__(self, value=1):
        self.value = value

    def numel(self):
        return 1000

    def detach(self):
        return _Parameter(self.value)

    def to(self, device):
        return self

    def copy_(self, other):
        self.value = other.value
        return self


def _state(tag):
    names = [
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
        "model.embed_vision.embedding_projection.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.audio_tower.layers.0.ffw_layer_1.weight",
        "model.embed_audio.embedding_projection.weight",
        "model.language_model.embed_tokens_per_layer.weight",
    ]
    out = {name: torch._Weight(name) for name in names}
    if tag in ("float32", "merged") and os.environ.get("LITETUNE_STUB_FLOAT32_RELOAD"):
        # A float32 reload: every tensor's bytes differ from the training load's, as a
        # model loaded in bfloat16 and one loaded in float32 do.
        out = {name: torch._Weight("float32:" + name) for name in names}
    if tag == "merged" and os.environ.get("LITETUNE_STUB_CHANGE_FROZEN"):
        out[names[4]] = torch._Weight("changed")
    return out


class _Inner:
    def __init__(self):
        self.audio_tower = None if os.environ.get("LITETUNE_STUB_NO_AUDIO_TOWER") else object()


class _Model:
    def __init__(self, tag):
        self.tag = tag
        self.config = _Config()
        self.model = _Inner()
        self._parameter = _Parameter()

    def parameters(self):
        return [self._parameter]

    def named_parameters(self):
        return [("weight", self._parameter)]

    def train(self):
        return self

    def to(self, device):
        return self

    def float(self):
        return self

    def gradient_checkpointing_enable(self):
        pass

    def state_dict(self):
        return _state(self.tag)

    def __call__(self, input_ids=None, attention_mask=None, logits_to_keep=None, **inputs):
        _log({"event": "forward", "rows": len(input_ids), "width": len(input_ids[0]),
              "kept": list(logits_to_keep),
              "inputs": {k: {"value": list(v), "dtypes": list(getattr(v, "moves", []))[:-1]}
                         for k, v in inputs.items()}})
        return _Output(_Logits(len(input_ids), len(logits_to_keep)))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / (self.tag + ".json")).write_text("{}", encoding="utf-8")
        if self.tag == "adapter":
            (Path(path) / "adapter_model.safetensors").write_bytes(b"adapter")
            return
        audio = {"model_type": "gemma4_audio"}
        config = {"model_type": "gemma4", "audio_config": audio}
        (Path(path) / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def merge_and_unload(self):
        return _Model("merged")


class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(model, **kwargs):
        _log({"event": "load_model", "dtype": kwargs.get("dtype")})
        # The float32 reload of an adapter delivery is told apart from the
        # training load by its tag.
        return _Model("float32" if kwargs.get("dtype") == "float32" else "full")
"""

# Stands in for `llm_audio.AUDIO_ATTENTION_SOURCE` in the script: the
# check, logging each call with the model it was given.
_STUB_ATTENTION = """
AUDIO_PADDING_TOLERANCE = 1e-4


def _attention_log(record):
    import json
    import os

    with open(os.environ["LITETUNE_STUB_LOG"], "a", encoding="utf-8") as sink:
        sink.write(json.dumps(record) + "\\n")


def check_audio_padding(model, features, mask, torch):
    import os

    _attention_log({"event": "check_audio_padding", "tag": model.tag,
                    "features": list(features), "mask": list(mask)})
    if os.environ.get("LITETUNE_STUB_PADDING_RAISES"):
        raise ValueError("stub: the audio tower's output at a clip's frames moved by 0.04")
    return {"padding_drift": 0.0, "padding_frames": 48, "mask_dtype": "torch.float32"}
"""


def test_the_script_carries_the_audio_attention_source_once():
    assert _TRAIN_SCRIPT.count(AUDIO_ATTENTION_SOURCE) == 1


_SCRIPT = _TRAIN_SCRIPT.replace(AUDIO_ATTENTION_SOURCE, _STUB_ATTENTION)


@pytest.fixture
def audio_stubs(tmp_path):
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "torch.py").write_text(_STUB_TORCH_IMAGES, encoding="utf-8")
    (stubs / "numpy.py").write_text(_STUB_NUMPY, encoding="utf-8")
    (stubs / "transformers.py").write_text(_STUB_TRANSFORMERS_AUDIO, encoding="utf-8")
    (stubs / "peft.py").write_text(_STUB_PEFT, encoding="utf-8")
    (stubs / "huggingface_hub.py").write_text(_STUB_HUB, encoding="utf-8")
    snapshot = tmp_path / "hub" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "chat_template.jinja").write_bytes(BUNDLE_TEMPLATE.encode())
    return stubs, tmp_path / "stub.log"


def _run(tmp_path, audio_stubs, extra_env: dict[str, str] | None = None, **kwargs: Any):
    params = {"trains_audio": True, "env": envs.TRAIN_AUDIO, **kwargs}
    request = _request(tmp_path, **params)
    template = tmp_path / "hub" / "snapshots" / REVISION / "chat_template.jinja"
    proc = run_real_script(
        request,
        audio_stubs,
        decision=PromptModeDecision(PromptMode.RUNTIME_RENDERED, "inferred", "bare prompts"),
        lora_container="language_model",
        script_source=_SCRIPT,
        extra_env={"LITETUNE_STUB_TEMPLATE": str(template), **(extra_env or {})},
    )
    return request, proc


def _first_sample(seed: int) -> float:
    # `write_wav` repeats the frame bytes (seed, seed + 1): one little-endian int16.
    return (seed + (seed + 1) * 256) / 32768


def test_the_script_trains_each_clip_after_its_text_through_the_bundle_template(
    tmp_path, audio_stubs
):
    request, proc = _run(tmp_path, audio_stubs)
    assert proc.returncode == 0, proc.stderr
    log = stub_log(audio_stubs)

    (hub,) = [e for e in log if e["event"] == "hub"]
    assert hub == {"event": "hub", "repo_id": TEMPLATE_REPO, "revision": TEMPLATE_REVISION}
    rendered = [e for e in log if e["event"] == "chat_template"]
    assert rendered and all(e["template"] == BUNDLE_TEMPLATE for e in rendered)
    rows = [e for e in rendered if not isinstance(e["messages"][0]["content"], str)]
    assert len(rows) == 8
    # The text, then the clip: flutter_edge_ai's order for Gemma 4.
    assert rows[0]["messages"][0]["content"] == [
        {"type": "text", "text": "which word is this"},
        {"type": "audio"},
    ]
    processed = [e for e in log if e["event"] == "processor"]
    assert len(processed) == 8
    assert all(e["clips"] == 1 and e["samples"] == 16_000 for e in processed)
    assert all(e["add_special_tokens"] is False for e in processed)
    # The WAV's int16 samples over 32768, as float32.
    assert all(e["dtype"] == "float32" for e in processed)
    assert processed[0]["first"] == [_first_sample(0)] * 3
    assert processed[3]["first"] == [_first_sample(3)] * 3

    forwards = [e for e in log if e["event"] == "forward"]
    assert forwards and all(e["rows"] == 1 for e in forwards)
    inputs = forwards[0]["inputs"]
    assert set(inputs) == {"input_features", "input_features_mask", "mm_token_type_ids"}
    # The features in the training dtype; the mask is not a float and is not cast.
    assert inputs["input_features"]["dtypes"] == ["bfloat16"]
    assert inputs["input_features_mask"]["dtypes"] == []
    types = inputs["mm_token_type_ids"]["value"][0]
    assert len(types) == forwards[0]["width"] and types[-1] == 0

    targets = [e["targets"] for e in log if e["event"] == "cross_entropy"]
    assert {tuple(t[0]) for t in targets} == {(1000 + len("yes"), 106), (1000 + len("no"), 106)}


def test_the_audio_mask_is_checked_after_the_load_and_before_training(tmp_path, audio_stubs):
    _, proc = _run(tmp_path, audio_stubs)
    assert proc.returncode == 0, proc.stderr
    log = stub_log(audio_stubs)
    events = [e["event"] for e in log]
    check = events.index("check_audio_padding")
    assert events.index("load_model") < check < events.index("forward")
    assert events.count("check_audio_padding") == 1
    checked = log[check]
    assert checked["tag"] == "full"
    # The first row's clip: its features and its mask, as the processor gave them.
    assert checked["features"] == [[_first_sample(0), 16_000.0]]
    assert checked["mask"] == [[True, True, False]]


@pytest.mark.parametrize(
    ("switch", "said"),
    [
        ("LITETUNE_STUB_PADDING_RAISES", "moved by 0.04"),
        ("LITETUNE_STUB_NO_AUDIO_TOWER", "which has no audio tower"),
    ],
)
def test_a_tower_the_guards_refuse_stops_the_run_before_training(
    tmp_path, audio_stubs, switch, said
):
    request, proc = _run(tmp_path, audio_stubs, extra_env={switch: "1"})
    assert proc.returncode != 0
    assert said in proc.stderr
    assert not any(e["event"] == "forward" for e in stub_log(audio_stubs))
    assert not (request.model_dir / "litetune.json").exists()


def test_the_checkpoint_keeps_the_template_and_records_what_convert_and_verify_read(
    tmp_path, audio_stubs
):
    request, proc = _run(tmp_path, audio_stubs)
    assert proc.returncode == 0, proc.stderr
    model = request.model_dir
    assert (model / TEMPLATE_FILE).read_bytes() == BUNDLE_TEMPLATE.encode()
    # `llm_audio.audio_record` raises for a record `record_problem` refuses.
    record = audio_record(model)
    assert record is not None
    assert record["template_sha256"] == hashlib.sha256(BUNDLE_TEMPLATE.encode()).hexdigest()
    assert record["template_revision"] == REVISION
    assert record["template_repo"] == TEMPLATE_REPO
    assert record["order"] == "text,audio"
    assert record["max_audio_tokens"] == MAX_AUDIO_TOKENS
    assert record["feature_extractor"] == "Gemma4AudioFeatureExtractor"
    assert record["soft_tokens"] == {"min": 4, "max": 4, "rows": 8}
    assert record["attention"] == attention_ok()
    for name in PROCESSOR_FILES:
        assert record["processor_sha256"][name] == processor_file_digest(model / name)
    assert record["frozen"] == {
        "checked": 6,
        "per_prefix": {p: 1 for p in FROZEN_PREFIXES},
        "changed": [],
        "missing": [],
    }
    sidecar = json.loads((model / "litetune.json").read_text())
    assert "images" not in sidecar
    metrics = json.loads((request.output_dir / "metrics.json").read_text())
    assert metrics["audio"] == record
    assert metrics["images"] is None


def test_the_script_names_an_audio_tensor_the_merge_touched(tmp_path, audio_stubs):
    request, proc = _run(tmp_path, audio_stubs, extra_env={"LITETUNE_STUB_CHANGE_FROZEN": "1"})
    assert proc.returncode == 0, proc.stderr
    frozen = json.loads((request.output_dir / "metrics.json").read_text())["audio"]["frozen"]
    assert frozen["changed"] == ["model.audio_tower.layers.0.ffw_layer_1.weight"]


def test_an_adapter_merge_is_compared_with_the_float32_base_it_merges_into(tmp_path, audio_stubs):
    """The training load's frozen tensors differ from the float32 reload's by their type: an
    adapter merge compared with the training load would report every one of them changed."""
    request, proc = _run(
        tmp_path,
        audio_stubs,
        delivery="adapter",
        extra_env={"LITETUNE_STUB_FLOAT32_RELOAD": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    frozen = json.loads((request.output_dir / "metrics.json").read_text())["audio"]["frozen"]
    assert frozen["changed"] == [] and frozen["missing"] == []
    assert frozen["checked"] == 6


def test_an_adapter_merge_that_touched_a_tower_is_still_named(tmp_path, audio_stubs):
    request, proc = _run(
        tmp_path,
        audio_stubs,
        delivery="adapter",
        extra_env={"LITETUNE_STUB_FLOAT32_RELOAD": "1", "LITETUNE_STUB_CHANGE_FROZEN": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    frozen = json.loads((request.output_dir / "metrics.json").read_text())["audio"]["frozen"]
    assert frozen["changed"] == ["model.audio_tower.layers.0.ffw_layer_1.weight"]


def test_a_clip_changed_before_the_script_reads_it_stops_training(tmp_path, audio_stubs):
    data = _split(tmp_path)
    next((data.parent / "audio").iterdir()).write_bytes(b"swapped")
    _, proc = _run(tmp_path, audio_stubs, data=data)
    assert proc.returncode != 0
    assert "changed after prepare wrote the split" in proc.stderr


def test_a_clip_of_another_format_stops_training(tmp_path, audio_stubs):
    data = _split(tmp_path)
    lines = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    stereo = write_wav(tmp_path / "stereo.wav", channels=2)
    sha = hashlib.sha256(stereo.read_bytes()).hexdigest()
    (data.parent / "audio" / f"{sha}.wav").write_bytes(stereo.read_bytes())
    lines[2].update(audio=f"audio/{sha}.wav", audio_sha256=sha)
    data.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    _, proc = _run(tmp_path, audio_stubs, data=data)
    assert proc.returncode != 0
    assert "source line 3: the audio clip" in proc.stderr
    assert "is not one litetune trains: it is 2 channel(s) of 16-bit PCM at 16000 Hz" in (
        proc.stderr
    )


@pytest.mark.parametrize(
    ("shape", "cut", "said"),
    [
        ({}, 1, "declares 16000 samples, 32000 bytes, and holds 31999"),
        ({"samples": 130_720}, 0, "8.17 s long, over the 8.16 s"),
    ],
)
def test_a_clip_prepare_would_refuse_stops_training(tmp_path, audio_stubs, shape, cut, said):
    """A clip cut short after its header, and one over the encoder's window that still gives
    204 soft tokens, are refused by the reader `prepare` uses, not by a token count."""
    data = _split(tmp_path)
    lines = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    clip = write_wav(tmp_path / "odd.wav", **shape)
    if cut:
        clip.write_bytes(clip.read_bytes()[:-cut])
    sha = hashlib.sha256(clip.read_bytes()).hexdigest()
    (data.parent / "audio" / f"{sha}.wav").write_bytes(clip.read_bytes())
    lines[1].update(audio=f"audio/{sha}.wav", audio_sha256=sha)
    data.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    _, proc = _run(tmp_path, audio_stubs, data=data)
    assert proc.returncode != 0
    assert "source line 2: the audio clip" in proc.stderr
    assert said in proc.stderr


@pytest.mark.parametrize("soft", ["0", str(MAX_AUDIO_TOKENS + 1)])
def test_a_clip_outside_the_encoder_window_stops_training(tmp_path, audio_stubs, soft):
    _, proc = _run(tmp_path, audio_stubs, extra_env={"LITETUNE_STUB_SOFT": soft})
    assert proc.returncode != 0
    assert f"became {soft} audio tokens" in proc.stderr


def test_a_row_too_long_with_its_clip_stops_training_naming_the_clip(tmp_path, audio_stubs):
    _, proc = _run(tmp_path, audio_stubs, max_seq_length=12)
    assert proc.returncode != 0
    assert "tokens with its audio clip audio/" in proc.stderr
    assert "over max_seq_length 12" in proc.stderr


def test_the_script_refuses_a_template_that_is_not_the_pinned_one(
    tmp_path, audio_stubs, monkeypatch
):
    monkeypatch.setattr(tune_module, "TEMPLATE_SHA256", "0" * 64)
    _, proc = _run(tmp_path, audio_stubs)
    assert proc.returncode != 0
    assert "not the " + "0" * 64 + " this litetune trains audio clips with" in proc.stderr
