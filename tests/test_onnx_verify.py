"""`verify` of a folder onnxruntime-genai loads (`litetune.onnx_verify` and its hooks in
`litetune.verify`).

The runtime script runs for real, with the host interpreter, against a fake `onnxruntime_genai`
on `PYTHONPATH` (`shim`): its rendering, search options, token cap, eos handling and per-row
errors are exercised as written. The decode script and the reference side of the rendering
check run for real against a fake `transformers` whose tokenizer renders as the fake runtime
does and whose `decode` cleans up spaces the way a wrapper can.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import types
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend, buildable_here, mark_provisioned

from litetune import cli, envs, llm_audio, onnx_convert, onnx_verify
from litetune import verify as verify_module
from litetune.evaluate import DARWIN_EVIDENCE, LINUX_VULKAN_PACKAGES, DecodeConfig, Generation
from litetune.events import EventStream
from litetune.onnx_convert import GENAI_CONFIG, GREEDY_SEARCH, REPORT_NAME, OnnxFolderReport
from litetune.onnx_convert import folder_digests as real_folder_digests
from litetune.prompt_mode import PromptMode
from litetune.verify import BackendPair, Status, VerifyRequest, run_verify

EOS = 106
PROMPTS = ["What is my balance?", "Card lost", "Exchange rate"]
GEMMA_SEARCH = {"do_sample": True, "top_k": 64, "top_p": 0.95, "repetition_penalty": 1.0}

# A user turn as both fakes render it, and the ids both encode it to.
_RENDER = """
def content_text(content):
    # A turn with a picture: its placeholder, then the text; with a clip, the text and then its
    # placeholder.
    if isinstance(content, list):
        names = {"image": "<image>", "audio": "<audio>"}
        return " " + " ".join(names.get(p["type"]) or p["text"] for p in content)
    return content


def render_text(content):
    return "<bos><u>" + content_text(content) + "</u><m>"


def encode_text(text):
    # Each placeholder alone is one id of its own, as a special token is.
    special = {"<image>": 396, "<audio>": 397}
    return [special.get(word, len(word)) for word in text.split()]
"""

_FAKE_OG = (
    _RENDER
    + r'''
import json
import os

LOG = os.environ.get("FAKE_OG_LOG")
EOS = 106


def _log(entry):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# Each Config, clear_providers, plugin registration and Model is logged, so a test can see
# which path cleared the folder's providers and when the WebGPU plugin was registered.
class Config:
    def __init__(self, folder):
        self.folder = folder
        self.cleared = False
        _log({"call": "Config"})
        # What the runtime would open each model's session on, read off the folder it is given.
        with open(os.path.join(folder, "genai_config.json"), encoding="utf-8") as f:
            model = json.load(f)["model"]
        _log({
            "config_folder": folder,
            "options": {
                name: section["session_options"]["provider_options"]
                for name, section in model.items()
                if isinstance(section, dict) and "session_options" in section
            },
            "files": sorted(os.listdir(folder)),
        })

    def clear_providers(self):
        self.cleared = True
        _log({"call": "clear_providers"})


def register_execution_provider_library(name, path):
    _log({"call": "register", "name": name, "path": path})


class Model:
    def __init__(self, source):
        self.folder = source.folder if isinstance(source, Config) else source
        _log({"call": "Model", "cleared": isinstance(source, Config) and source.cleared})


class Tokenizer:
    def __init__(self, model):
        pass

    def apply_chat_template(self, messages, add_generation_prompt=False, tools=None):
        if tools is not None:
            _log({"call": "apply_chat_template", "tools": json.loads(tools)})
        content = json.loads(messages)[0]["content"]
        if "unrenderable" in content_text(content):
            raise RuntimeError("template failed")
        return render_text(content)

    def encode(self, text):
        return encode_text(text)


# A picture: `Images.open` logs the path; the processor expands the placeholder ("<image>",
# id 396) into FAKE_OG_IMAGE_TOKENS copies of it between `<|image_start|>` and `<|image_end|>`
# (ids 15 and 13), as onnxruntime-genai's LFM2-VL processor does into soft tokens;
# FAKE_OG_PROCESSOR_BOS puts one more id first, as a processor that adds a BOS would.
class Images:
    @staticmethod
    def open(*paths):
        _log({"call": "Images.open", "paths": list(paths)})
        return list(paths)


# A clip, likewise: `<audio>` (id 397) between `<|audio_start|>` and `<|audio_end|>` (ids 15
# and 13); FAKE_OG_WRAP writes `<nl>` (id 4) on both sides of a clip or a picture, as
# onnxruntime-genai's Gemma 4 processor writes "\n\n" (gemma4_multimodal_processor.cpp:219).
class Audios:
    @staticmethod
    def open(*paths):
        _log({"call": "Audios.open", "paths": list(paths)})
        return list(paths)


class _Tensor:
    def __init__(self, ids):
        self.ids = ids

    def as_numpy(self):
        import numpy as np

        return np.array([self.ids], dtype=np.int64)


class _Processor:
    def __call__(self, text, images=None, audios=None):
        n = int(os.environ.get("FAKE_OG_IMAGE_TOKENS", "4"))
        wrap = "<nl> " if os.environ.get("FAKE_OG_WRAP") else ""
        picture = wrap + "<|image_start|> " + "<image> " * n + "<|image_end|> " + wrap
        clip = wrap + "<|audio_start|> " + "<audio> " * n + "<|audio_end|> " + wrap
        _log({"call": "processor", "images": images is not None, "audios": audios is not None})
        ids = encode_text(text.replace("<image>", picture).replace("<audio>", clip))
        if os.environ.get("FAKE_OG_PROCESSOR_BOS"):
            ids = [2] + ids
        return {"input_ids": _Tensor(ids)}


def _multimodal_processor(self):
    _log({"call": "create_multimodal_processor"})
    return _Processor()


Model.create_multimodal_processor = _multimodal_processor


class GeneratorParams:
    def __init__(self, model):
        self.options = {}

    def set_search_options(self, **options):
        self.options = options
        _log({"options": options})


class Generator:
    """Answers [10, 11, EOS]; "ramble" never stops; "quit" is done after one token."""

    def __init__(self, model, params):
        self.max_length = params.options["max_length"]
        self.prompt = 0
        self.out = []
        self.kind = "answer"

    def append_tokens(self, ids):
        self.prompt = len([int(i) for i in ids])

    def set_inputs(self, inputs):
        self.prompt = len(inputs["input_ids"].ids)
        _log({"call": "set_inputs", "prompt": self.prompt})

    def mark(self, kind):
        self.kind = kind

    def is_done(self):
        if self.out and self.out[-1] == EOS:
            return True
        if self.kind == "quit" and self.out:
            return True
        return self.prompt + len(self.out) >= self.max_length

    def generate_next_token(self):
        if self.kind == "ramble":
            self.out.append(7)
        else:
            self.out.append([10, 11, EOS][len(self.out)])

    def get_next_tokens(self):
        return [self.out[-1]]


_Generator = Generator


class Generator(_Generator):
    def __init__(self, model, params):
        super().__init__(model, params)
        self.params = params

    def append_tokens(self, ids):
        super().append_tokens(ids)
        # The fake renders "ramble" and "quit" prompts with a word count the test chooses.
        if self.prompt > 6:
            self.mark("ramble")
        if self.prompt == 5:
            self.mark("quit")
'''
)

_FAKE_EP_WEBGPU = r"""
def get_ep_name():
    return "fake-webgpu-ep"


def get_library_path():
    return "/fake/libwebgpu_ep.so"
"""

_FAKE_TRANSFORMERS = (
    _RENDER
    + r"""

class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return render_text(messages[0]["content"])

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": encode_text(text)}

    def decode(self, ids, skip_special_tokens=True):
        words = []
        for i in ids:
            if i == 106:
                if not skip_special_tokens:
                    words.append("<end_of_turn>")
            elif i == 11:
                words.append(" .")
            else:
                words.append(f"t{i}")
        # A wrapper's clean-up: " ." becomes "." -- what a raw tokenizer would not do.
        return "".join(words).replace(" .", ".")


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tok()
"""
)


@pytest.fixture
def shim(tmp_path) -> Path:
    root = tmp_path / "shim"
    for package, source in (
        ("onnxruntime_genai", _FAKE_OG),
        ("onnxruntime_ep_webgpu", _FAKE_EP_WEBGPU),
        ("transformers", _FAKE_TRANSFORMERS),
    ):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text(source, encoding="utf-8")
    return root


@pytest.fixture
def runs(monkeypatch, tmp_path, shim) -> list[list[str]]:
    """`StageEnv.run` running each script for real with the fakes on PYTHONPATH."""
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    calls: list[list[str]] = []
    log = tmp_path / "og.log"
    no_pillow = tmp_path / "no-pillow"
    (no_pillow / "PIL").mkdir(parents=True)
    (no_pillow / "PIL" / "__init__.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'PIL'\")\n", encoding="utf-8"
    )

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    def run(self, args, timeout: int = 3600, env=None) -> subprocess.CompletedProcess:
        calls.append([self.name, *args])
        assert args[0] == "python", args
        # This interpreter has Pillow; an environment that pins none must not seem to.
        pillow = any(r.startswith("pillow==") for r in self.requirements)
        path = str(shim) if pillow else os.pathsep.join([str(no_pillow), str(shim)])
        return subprocess.run(
            [sys.executable, *args[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": path, "FAKE_OG_LOG": str(log)},
            check=False,
        )

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    return calls


def _og_log(tmp_path: Path) -> list[dict[str, Any]]:
    log = tmp_path / "og.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def _options(tmp_path: Path) -> list[dict[str, Any]]:
    return [e["options"] for e in _og_log(tmp_path) if "options" in e]


def _calls(tmp_path: Path) -> list[dict[str, Any]]:
    return [e for e in _og_log(tmp_path) if "call" in e]


# The checkpoint each family's folder is taken to be built from: the size verify checks the
# reference against (`verify._onnx_comparable`).
FOLDER_IDENTITY = {
    "gemma-3-text": "gemma-3-270m-it",
    "qwen-3.5": "Qwen3.5-4B",
    "functiongemma": "functiongemma-270m-it",
    "lfm2.5-vl": "LFM2.5-VL-450M",
}
# gemma-3-270m's shapes, as its config.json gives them.
GEMMA_270M_CONFIG = {"model_type": "gemma3_text", "hidden_size": 640, "num_hidden_layers": 18}


def _folder(
    tmp_path: Path,
    report: bool = True,
    search: dict | None = None,
    eos: Any = (1, EOS),
    family: str = "gemma-3-text",
    provider: str = "cpu",
    options: Any = None,
    processor: dict[str, Any] | None = None,
    identity: str | None = None,
    checks: tuple[dict[str, Any], ...] = (),
) -> Path:
    """A folder as `convert onnx` publishes one; genai_config.json names `provider` as the
    builder's `-e` does (none for the CPU), or `options` verbatim. With `processor`, an
    LFM2.5-VL folder's vision model and that processor_config.json. `checks`: the ones its
    convert.json records."""
    folder = tmp_path / "onnx" / "fp32"
    folder.mkdir(parents=True)
    if options is None:
        options = [] if provider == "cpu" else [{provider: {}}]
    model: dict[str, Any] = {
        "decoder": {
            "sliding_window": {"window_size": 512},
            "session_options": {"provider_options": options},
        }
    }
    if eos is not None:
        model["eos_token_id"] = list(eos)
    if processor is not None:
        # The vision and embedding models open their sessions on the decoder's providers
        # (builders/lfm2_vl.py in onnxruntime-genai 0.20.0).
        model["vision"] = {
            "filename": "vision.onnx",
            "config_filename": "processor_config.json",
            "session_options": {"provider_options": options},
        }
        model["embedding"] = {
            "filename": "embeddings.onnx",
            "session_options": {"provider_options": options},
        }
        (folder / "vision.onnx").write_bytes(b"vision")
        (folder / "embeddings.onnx").write_bytes(b"embeddings")
        (folder / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    config = {"model": model, "search": search if search is not None else GEMMA_SEARCH}
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.onnx").write_bytes(b"graph")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    if report:
        files, _ = real_folder_digests(folder)
        written = OnnxFolderReport(
            recipe="fp32",
            family=family,
            identity=identity or FOLDER_IDENTITY.get(family, "gemma-3-270m-it"),
            prompt_mode="runtime_rendered",
            outcome="passed",
            checks=checks,
            request={},
            environment={},
            toolchain=None,
            files=files,
            sampling_defaults=None,
            settings_not_applied={},
            generation_config_differences={},
            scrubbed={},
            probe={},
            limitations=(),
            execution_provider=provider if provider in onnx_convert.EXECUTION_PROVIDERS else "cpu",
        )
        (folder / REPORT_NAME).write_text(json.dumps(written.as_dict()), encoding="utf-8")
    return folder


def _reference(tmp_path: Path, eos: Any = (1, EOS), **record: Any) -> Path:
    ref = tmp_path / "ref"
    ref.mkdir(exist_ok=True)
    (ref / "config.json").write_text(json.dumps(GEMMA_270M_CONFIG), encoding="utf-8")
    if eos is not None:
        (ref / "generation_config.json").write_text(
            json.dumps({"eos_token_id": list(eos)}), encoding="utf-8"
        )
    (ref / "litetune.json").write_text(
        json.dumps(
            {"base_model": "google/gemma-3-270m-it", "prompt_mode": "runtime_rendered", **record}
        ),
        encoding="utf-8",
    )
    return ref


def _rows(path: Path, prompts=PROMPTS, target: str = "t10.") -> Path:
    path.write_text(
        "".join(json.dumps({"prompt": p, "target": target}) + "\n" for p in prompts),
        encoding="utf-8",
    )
    return path


def _request(tmp_path: Path, **kwargs: Any) -> VerifyRequest:
    fields: dict[str, Any] = {
        "model": kwargs.pop("model", None) or _folder(tmp_path),
        "reference": str(kwargs.pop("reference", None) or _reference(tmp_path)),
        "data": kwargs.pop("data", None) or _rows(tmp_path / "held.jsonl"),
        "scorer": "exact-text",
    }
    return VerifyRequest(**fields, **kwargs)


def _detail(result, name: str) -> str:
    return next(c["detail"] for c in result.manifest["checks"] if c["name"] == name)


# ---------------------------------------------------------------------------
# The runtime and decode scripts
# ---------------------------------------------------------------------------


def _generate(
    folder: Path, prompts: list[str], max_tokens: int = 256
) -> tuple[list[Generation], onnx_verify.OnnxTextBackend]:
    backend = onnx_verify.OnnxTextBackend(folder=folder, decode=DecodeConfig(max_tokens=max_tokens))
    return backend.generate(prompts), backend


def test_each_row_is_decoded_by_the_references_own_call(runs, tmp_path):
    gens, backend = _generate(_folder(tmp_path), ["hi there", "Card lost"])
    # The wrapper's clean-up reached the text: "t10 ." would be the raw tokens.
    assert [g.text for g in gens] == ["t10.<end_of_turn>"] * 2
    assert all(g.ok for g in gens)
    envs_used = [c[0] for c in runs]
    assert envs_used == ["onnx-runtime", "train"]
    assert Path(runs[1][2]).name == onnx_verify.DECODE_SCRIPT_NAME
    described = backend.describe()
    assert described["per_row"][0]["ids"] == [10, 11, EOS]
    assert described["stops"] == {"eos": 2}
    assert described["run_report"]["eos_token_id"] == [1, EOS]


def test_every_search_setting_reaches_the_runtime_at_its_greedy_value(runs, tmp_path):
    search = {**GEMMA_SEARCH, "num_beams": 4, "repetition_penalty": 1.1, "no_repeat_ngram_size": 3}
    folder = _folder(tmp_path, search=search)
    _, backend = _generate(folder, ["hi"])
    options = _options(tmp_path)
    assert options == [{**GREEDY_SEARCH, "max_length": 1024, "batch_size": 1}]
    assert options[0]["repetition_penalty"] == 1.0 and options[0]["num_beams"] == 1
    left = backend.describe()["generation_settings_not_applied"]
    assert left == {
        "do_sample": True,
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.1,
        "top_k": 64,
        "top_p": 0.95,
    }
    said = " ".join(onnx_verify.limitations(backend))
    assert "num_beams=4" in said and "repetition_penalty=1.1" in said


def test_a_folder_whose_search_cannot_be_read_says_so(runs, tmp_path):
    folder = _folder(tmp_path)
    _, backend = _generate(folder, ["hi"])
    (folder / GENAI_CONFIG).write_text("{broken", encoding="utf-8")
    assert any("is not known" in t for t in onnx_verify.limitations(backend))


def test_the_token_cap_is_enforced_in_the_loop_and_the_stop_recorded(runs, tmp_path):
    gens, backend = _generate(_folder(tmp_path), ["a b c d e f g h"], max_tokens=5)
    assert gens[0].text == "t7t7t7t7t7"
    assert backend.describe()["stops"] == {"max_tokens": 1}
    assert backend.describe()["per_row"] == [
        {
            "index": 0,
            "stop": "max_tokens",
            "prompt_tokens": 8,
            "generated_tokens": 5,
            "ids": [7] * 5,
        }
    ]


def test_an_eos_at_the_cap_is_an_eos(runs, tmp_path):
    _, backend = _generate(_folder(tmp_path), ["hi"], max_tokens=3)
    assert backend.describe()["stops"] == {"eos": 1}


def test_a_row_the_runtime_ended_otherwise_is_not_an_answer(runs, tmp_path):
    # Five ids rendered: the fake generator is done after one token, with no eos.
    gens, _ = _generate(_folder(tmp_path), ["a b c d e"])
    assert gens[0].harness_error is not None and "without an eos" in gens[0].harness_error


def test_a_folder_without_eos_ids_fails_the_script_not_silently(runs, tmp_path):
    gens, _ = _generate(_folder(tmp_path, eos=None), ["hi", "there"])
    assert all(g.harness_error is not None for g in gens)
    assert "names no eos ids" in (gens[0].harness_error or "")


def test_max_length_covers_a_long_prompt_and_the_cap(runs, tmp_path):
    long_prompt = " ".join(["w"] * 1200)
    _generate(_folder(tmp_path), [long_prompt], max_tokens=7)
    prompt_tokens = len(f"<bos><u>{long_prompt}</u><m>".split())
    assert _options(tmp_path)[0]["max_length"] == prompt_tokens + 7


def test_a_window_larger_than_the_floor_raises_the_floor(runs, tmp_path):
    folder = _folder(tmp_path)
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    config["model"]["decoder"]["sliding_window"]["window_size"] = 2048
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    _generate(folder, ["hi"])
    assert _options(tmp_path)[0]["max_length"] == 2048


def test_a_row_the_runtime_raises_on_is_not_scored_and_the_split_goes_on(runs, tmp_path):
    gens, _ = _generate(_folder(tmp_path), ["fine", "unrenderable prompt", "fine too"])
    assert gens[0].ok and gens[2].ok
    assert gens[1].harness_error is not None and "template failed" in gens[1].harness_error


def test_rows_are_parsed_strictly(tmp_path):
    path = tmp_path / "rows.jsonl"
    lines = [
        {"index": 0, "ids": [1, 2], "stop": "eos", "prompt_tokens": 3},
        {"index": 1, "ids": [1, "x"], "stop": "eos", "prompt_tokens": 3},
        {"index": 2, "ids": [1], "stop": "sideways", "prompt_tokens": 3},
        {"index": 3, "ids": [1], "stop": "eos", "prompt_tokens": -1},
        {"index": 4, "ids": [1], "stop": "eos", "prompt_tokens": 3},
        {"index": 4, "ids": [2], "stop": "eos", "prompt_tokens": 3},
        {"index": True, "ids": [1], "stop": "eos", "prompt_tokens": 3},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")
    rows, faults = onnx_verify.parse_rows(path)
    assert list(rows) == [0]
    assert sorted(faults) == [1, 2, 3, 4]
    assert "two rows" in faults[4]


def test_an_environment_that_cannot_be_built_is_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def provision(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("no network")

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    gens, _ = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].harness_error is not None and "no network" in gens[0].harness_error


def test_without_provisioning_an_unready_environment_is_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    backend = onnx_verify.OnnxTextBackend(folder=_folder(tmp_path), auto_provision=False)
    gens = backend.generate(["hi"])
    assert gens[0].harness_error is not None and "is not provisioned" in gens[0].harness_error


def test_a_generation_that_runs_out_of_time_keeps_what_it_has(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None: self.path)

    def run(self, args, timeout=3600, env=None):
        raise subprocess.TimeoutExpired(args, timeout, stderr="slow")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    gens, _ = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].harness_error is not None and "timeout" in gens[0].harness_error


def test_a_generation_that_cannot_start_is_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None: self.path)

    def run(self, args, timeout=3600, env=None):
        raise OSError("no interpreter")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    gens, _ = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].harness_error is not None and "no interpreter" in gens[0].harness_error


def test_the_runtime_version_is_named_when_it_is_not_the_pin():
    backend = onnx_verify.OnnxTextBackend(folder=Path("nowhere"))
    backend.report = onnx_verify.OnnxRunReport({"onnxruntime-genai": "0.21.0"}, (1,), 1024)
    assert any("not the pinned 0.20.0" in t for t in onnx_verify.limitations(backend))
    backend.report = None
    assert any("did not report" in t for t in onnx_verify.limitations(backend))


def test_a_candidate_that_is_not_greedy_cannot_be_built():
    with pytest.raises(ValueError, match="greedily"):
        onnx_verify.OnnxTextBackend(folder=Path("f"), decode=DecodeConfig(temperature=0.7))


def test_the_rendering_check_takes_audio_only_with_the_trained_template_and_tools_beside_it():
    clip = ({"path": "a", "sha256": "b"},)
    with pytest.raises(ValueError, match="template"):
        onnx_verify.OnnxRenderingProbe(model=Path("f"), reference="r", audio=clip)
    with pytest.raises(ValueError, match="pictures or audio clips, not both"):
        onnx_verify.OnnxRenderingProbe(
            model=Path("f"),
            reference="r",
            audio=clip,
            images=({"path": "p", "sha256": "s"},),
            template="t",
        )
    onnx_verify.OnnxRenderingProbe(model=Path("f"), reference="r", audio=clip, template="t")
    # Declarations are rendered beside the one message (the tool path), as on a text folder.
    onnx_verify.OnnxRenderingProbe(model=Path("f"), reference="r", declarations=[{}])


def test_the_rendering_check_renders_pictures_only_with_the_trained_template():
    with pytest.raises(ValueError, match="template"):
        onnx_verify.OnnxRenderingProbe(
            model=Path("f"), reference="r", images=({"path": "p", "sha256": "s"},)
        )
    with pytest.raises(ValueError, match="template"):
        onnx_verify.OnnxRenderingProbe(model=Path("f"), reference="r", template="t")


def test_the_render_mode_writes_rows_the_rendering_check_compares(runs, tmp_path):
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path))
    )
    comparison = probe.observe(["hi there", "Card lost"])
    assert comparison.agrees and comparison.compared == 2 and comparison.prefill_sent == 0
    assert comparison.check().outcome.value == "passed"
    assert [c[0] for c in runs] == ["onnx-runtime", "train"]


@pytest.mark.parametrize("thinking", [False, None])
def test_the_rendering_check_hands_the_reference_the_trained_setting(runs, tmp_path, thinking):
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path)), enable_thinking=thinking
    )
    seen: list[dict[str, Any]] = []
    real_run = envs.StageEnv.run

    def run(self, args, timeout: int = 3600, env=None):
        if self.name == "train":
            seen.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        return real_run(self, args, timeout=timeout, env=env)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(envs.StageEnv, "run", run)
        probe.observe(["hi there"])
    assert seen and all(s["enable_thinking"] is thinking for s in seen)


def test_a_rendering_the_runtime_fails_on_fails_the_check(runs, tmp_path):
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path))
    )
    comparison = probe.observe(["hi", "unrenderable"])
    assert comparison.mismatches[0].kind == "unrendered"
    assert comparison.check().outcome.value == "failed"


# ---------------------------------------------------------------------------
# eos ids, both sides
# ---------------------------------------------------------------------------


def test_eos_ids_are_compared_with_the_reference(tmp_path):
    folder = _folder(tmp_path)
    assert onnx_verify.eos_comparison(folder, str(_reference(tmp_path))) == (None, None)
    other = tmp_path / "other"
    other.mkdir()
    (other / "generation_config.json").write_text(json.dumps({"eos_token_id": 1}), encoding="utf-8")
    problem, _ = onnx_verify.eos_comparison(folder, str(other))
    assert problem is not None and "[1, 106]" in problem


def test_the_reference_config_stands_in_for_a_generation_config_without_eos(tmp_path):
    ref = _reference(tmp_path, eos=None)
    (ref / "config.json").write_text(json.dumps({"eos_token_id": [1, EOS]}), encoding="utf-8")
    assert onnx_verify.eos_comparison(_folder(tmp_path), str(ref)) == (None, None)


def test_eos_ids_not_compared_are_said(tmp_path):
    folder = _folder(tmp_path)
    _, said = onnx_verify.eos_comparison(folder, "google/gemma-3-270m-it")
    assert said is not None and "not a local folder" in said
    bare = tmp_path / "bare"
    bare.mkdir()
    _, said = onnx_verify.eos_comparison(folder, str(bare))
    assert said is not None and "names no eos ids" in said


def _qwen35_reference(tmp_path: Path, added: list[dict[str, Any]]) -> Path:
    """A Qwen3.5-4B `tune` wrote: its config.json names <|endoftext|> alone as its end."""
    ref = _reference(tmp_path, eos=None, base_model="Qwen/Qwen3.5-4B", enable_thinking=False)
    (ref / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_text",
                "hidden_size": 2560,
                "num_hidden_layers": 32,
                "eos_token_id": 248044,
            }
        ),
        encoding="utf-8",
    )
    (ref / "tokenizer.json").write_text(json.dumps({"added_tokens": added}), encoding="utf-8")
    return ref


IM_END = {"id": 248046, "content": "<|im_end|>", "special": True}
ENDOFTEXT = {"id": 248044, "content": "<|endoftext|>", "special": True}


def test_the_reference_stop_tokens_count_beside_its_eos_ids(tmp_path):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT, IM_END]))
    assert onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",)) == (None, None)
    problem, _ = onnx_verify.eos_comparison(folder, ref)
    assert problem is not None and "[248044]" in problem


def test_a_stop_token_the_reference_tokenizer_does_not_name_is_said(tmp_path):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT]))
    problem, said = onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",))
    assert problem is None and said is not None and "'<|im_end|>'" in said[:200]


def test_a_folder_missing_an_id_the_reference_stops_on_does_not_compare(tmp_path):
    folder = _folder(tmp_path, eos=(248044,), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT, IM_END]))
    problem, said = onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",))
    assert said is None and problem is not None and "[248044, 248046]" in problem


def test_an_unread_stop_token_still_shows_an_eos_id_the_folder_lacks(tmp_path):
    folder = _folder(tmp_path, eos=(248046,), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT]))
    problem, said = onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",))
    assert said is None and problem is not None and "cannot be the same set" in problem


@pytest.mark.parametrize("bad", ["248046", -1, None, True])
def test_a_malformed_added_token_id_is_not_read(tmp_path, bad):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT, {**IM_END, "id": bad}]))
    problem, said = onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",))
    assert problem is None and said is not None and "'<|im_end|>'" in said


def test_a_folder_with_more_ids_than_an_unread_token_can_add_does_not_compare(tmp_path):
    folder = _folder(tmp_path, eos=(248044, 248046, 248047), family="qwen-3.5")
    ref = str(_qwen35_reference(tmp_path, [ENDOFTEXT]))
    problem, said = onnx_verify.eos_comparison(folder, ref, ("<|im_end|>",))
    assert said is None and problem is not None and "cannot be the same set" in problem


def test_a_reference_with_no_eos_ids_still_stops_on_its_stop_tokens(tmp_path):
    folder = _folder(tmp_path, eos=(248044,), family="qwen-3.5")
    ref = _qwen35_reference(tmp_path, [ENDOFTEXT, IM_END])
    (ref / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}), encoding="utf-8")
    problem, said = onnx_verify.eos_comparison(folder, str(ref), ("<|im_end|>",))
    assert said is None and problem is not None and "[248046]" in problem
    folder = _folder(tmp_path / "b", eos=(248046,), family="qwen-3.5")
    assert onnx_verify.eos_comparison(folder, str(ref), ("<|im_end|>",)) == (None, None)


def test_a_qwen35_verify_records_an_unread_stop_token_as_a_limitation(tmp_path, monkeypatch):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = _qwen35_reference(tmp_path, [ENDOFTEXT])
    request = _request(
        tmp_path, model=folder, reference=ref, prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    monkeypatch.setattr(
        verify_module,
        "device_setting",
        lambda env: (_ for _ in ()).throw(verify_module.DeviceSettingError("stop here")),
    )
    result = run_verify(request, EventStream())
    assert any("'<|im_end|>'" in t for t in result.manifest["limitations"])


def test_verify_says_when_a_qwen35_references_stop_token_is_unread(tmp_path):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = _qwen35_reference(tmp_path, [ENDOFTEXT])
    request = _request(
        tmp_path, model=folder, reference=ref, prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    said = verify_module._onnx_eos_unread(folder, request)
    assert said is not None and "'<|im_end|>'" in said
    (ref / "tokenizer.json").write_text(
        json.dumps({"added_tokens": [ENDOFTEXT, IM_END]}), encoding="utf-8"
    )
    assert verify_module._onnx_eos_unread(folder, request) is None


def test_a_qwen35_folders_reference_stops_where_its_bundle_does_and_renders_thinking_off(
    tmp_path,
):
    folder = _folder(tmp_path, eos=(248044, 248046), family="qwen-3.5")
    ref = _qwen35_reference(tmp_path, [ENDOFTEXT, IM_END])
    request = _request(
        tmp_path, model=folder, reference=ref, prompt_mode=PromptMode.RUNTIME_RENDERED
    )
    pair = verify_module.build_backends(request)
    assert pair.reference.stop_tokens == ("<|im_end|>",)
    assert pair.reference.enable_thinking is False
    assert pair.rendering.enable_thinking is False
    assert verify_module._onnx_comparable(request, onnx_convert.onnx_folder(folder)) is None


# ---------------------------------------------------------------------------
# verify, end to end
# ---------------------------------------------------------------------------


def _pair(folder: Path, reference: Path, texts: list[str]) -> BackendPair:
    return BackendPair(
        candidate=onnx_verify.OnnxTextBackend(folder=folder),
        reference=FakeBackend(texts=texts, prompt_mode=PromptMode.RUNTIME_RENDERED),
        rendering=onnx_verify.OnnxRenderingProbe(model=folder, reference=str(reference)),
    )


def test_verify_measures_an_onnx_folder_against_the_reference(runs, tmp_path, monkeypatch):
    folder, reference = _folder(tmp_path), _reference(tmp_path)
    reads: list[Path] = []

    def counting(path, needles=()):
        reads.append(path)
        return real_folder_digests(path, needles)

    monkeypatch.setattr(onnx_convert, "folder_digests", counting)
    rows = tmp_path / "rows.jsonl"
    request = _request(tmp_path, model=folder, reference=reference, dump_rows=rows)
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    manifest = result.manifest
    assert result.status is Status.PASSED, manifest["checks"]
    assert reads == [folder]
    assert manifest["harness"]["onnx"] == {
        "family": "gemma-3-text",
        "recipe": "fp32",
        "execution_provider": "cpu",
        "convert_json_matches": True,
        "report_problem": None,
    }
    assert manifest["model"]["kind"] == "onnx"
    assert set(manifest["model"]["files"]) == {GENAI_CONFIG, "model.onnx", "tokenizer.json"}
    assert manifest["harness"]["rendering_check"]["prompts_compared"] == 3
    assert manifest["quality"]["agreement_with_reference"]["value"] == 1.0
    candidate = manifest["measurements"]["candidate"]
    assert candidate["engine"]["engine"] == "onnxruntime-genai"
    assert candidate["engine"]["backend"] == "cpu"
    assert candidate["engine"]["execution_provider"] == "cpu"
    assert candidate["decode_enforced"] is True
    limitations = " ".join(manifest["limitations"])
    assert "onnxruntime's CPU execution provider" in limitations
    assert "top_k=64" in limitations
    assert "the runtime did not consume" not in limitations
    assert "litert-lm's GPU backend" not in limitations
    assert "eos" not in limitations
    assert manifest["rows_file"]["path"] == str(rows)
    assert len(rows.read_text(encoding="utf-8").splitlines()) == 3
    assert "  onnx folder: gemma-3-text, fp32" in cli.summarise(manifest)


def test_a_folder_without_its_report_is_measured_and_says_so(runs, tmp_path):
    folder, reference = _folder(tmp_path, report=False), _reference(tmp_path)
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    result = run_verify(
        _request(tmp_path, model=folder, reference=reference), EventStream(), backends=pair
    )
    assert result.status is Status.PASSED, result.manifest["checks"]
    assert result.manifest["harness"]["onnx"]["convert_json_matches"] is False
    assert any("has no convert.json" in t for t in result.manifest["limitations"])
    problem = result.manifest["harness"]["onnx"]["report_problem"]
    assert "no convert.json" in problem
    assert f"  onnx folder: {problem}" in cli.summarise(result.manifest)


def test_a_folder_whose_files_cannot_be_read_records_why(tmp_path, monkeypatch):
    def unreadable(path, needles=()):
        raise PermissionError("denied")

    folder = _folder(tmp_path)
    monkeypatch.setattr(onnx_convert, "folder_digests", unreadable)
    result = run_verify(_request(tmp_path, model=folder, backend="gpu"), EventStream())
    assert result.manifest["model"]["files"] is None
    assert "denied" in result.manifest["model"]["provenance_error"]


def test_a_different_answer_is_scored_against_the_candidate(runs, tmp_path):
    folder, reference = _folder(tmp_path), _reference(tmp_path)
    pair = _pair(folder, reference, ["t10.<end_of_turn>", "t9<end_of_turn>", "t9"])
    result = run_verify(
        _request(tmp_path, model=folder, reference=reference), EventStream(), backends=pair
    )
    quality = result.manifest["quality"]
    assert quality["candidate"]["exact_match"]["value"] == 1.0
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(1 / 3)


def test_the_real_backends_for_a_folder_are_onnx_and_the_reference_is_transformers(tmp_path):
    request = _request(tmp_path, prompt_mode=PromptMode.RUNTIME_RENDERED)
    pair = verify_module.build_backends(request)
    assert isinstance(pair.candidate, onnx_verify.OnnxTextBackend)
    assert isinstance(pair.rendering, onnx_verify.OnnxRenderingProbe)
    assert pair.rendering.runtime_env is envs.ONNX_RUNTIME
    assert pair.reference.name == "transformers"
    assert pair.candidate.provider == "cpu" and pair.candidate.env is envs.ONNX_RUNTIME


@pytest.mark.parametrize(
    "provider, env",
    [("cuda", envs.ONNX_RUNTIME_CUDA), ("webgpu", envs.ONNX_RUNTIME_WEBGPU)],
)
def test_a_gpu_folder_runs_in_its_providers_environment_and_renders_on_the_cpu_one(
    tmp_path, provider, env
):
    folder = _folder(tmp_path, provider=provider)
    request = _request(tmp_path, model=folder, backend="gpu")
    pair = verify_module.build_backends(request)
    assert isinstance(pair.candidate, onnx_verify.OnnxTextBackend)
    assert pair.candidate.provider == provider and pair.candidate.env is env
    assert pair.candidate.backend == "gpu"
    assert isinstance(pair.rendering, onnx_verify.OnnxRenderingProbe)
    assert pair.rendering.runtime_env is envs.ONNX_RUNTIME


# ---------------------------------------------------------------------------
# Refused before anything runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, said",
    [
        (
            {"backend": "gpu"},
            "--backend gpu: this folder is built for onnxruntime's cpu execution provider, "
            "which its genai_config.json opens the session on; measure it with --backend cpu",
        ),
        ({"backend": "npu"}, onnx_verify.NPU_REFUSAL),
        ({"decode": DecodeConfig(temperature=0.5)}, "greedily only"),
        ({"calibration": Path("c.jsonl")}, "option scoring"),
        ({"float_twin": Path("twin.litertlm")}, "option scoring"),
        ({"lora_file": Path("a.lora.tflite")}, "option scoring"),
        ({"engine_rows": 50}, "option scoring"),
        ({"threads": 2}, "option scoring"),
        ({"train_data": Path("t.jsonl")}, "--train-data"),
        ({"with_base": True}, "--with-base"),
        ({"declarations": Path("tools.json")}, "--declarations was given"),
    ],
)
def test_what_an_onnx_folder_is_not_measured_with_is_refused(tmp_path, kwargs, said):
    result = run_verify(_request(tmp_path, **kwargs), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert said in _detail(result, "candidate")


@pytest.mark.parametrize(
    "record, said",
    [
        ({"decision": {"options": ["a", "b"]}}, "option scoring"),
        ({"direction": "embedding"}, "embedding checkpoint"),
        ({"declarations_sha256": "sha256:ab"}, "records tool declarations"),
    ],
)
def test_a_reference_the_folder_cannot_be_measured_against_is_refused(tmp_path, record, said):
    reference = _reference(tmp_path, **record)
    result = run_verify(_request(tmp_path, reference=reference), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert said in _detail(result, "candidate")


def test_a_folder_stopping_on_other_eos_ids_than_the_reference_is_not_compared(tmp_path):
    reference = _reference(tmp_path, eos=(1,))
    result = run_verify(_request(tmp_path, reference=reference), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "eos ids [1, 106]" in _detail(result, "comparable measurement")


def test_a_folder_built_from_another_family_than_the_reference_is_not_compared(tmp_path):
    folder = _folder(tmp_path, family="qwen-2.5")
    result = run_verify(_request(tmp_path, model=folder), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "qwen-2.5" in _detail(result, "comparable measurement")


def test_a_folder_built_from_another_size_of_the_family_is_not_compared(tmp_path):
    # Built from gemma-3-270m-it; the reference is a gemma-3-1b-it fine-tune.
    reference = _reference(tmp_path, base_model="google/gemma-3-1b-it")
    config = {"model_type": "gemma3_text", "hidden_size": 1152, "num_hidden_layers": 26}
    (reference / "config.json").write_text(json.dumps(config), encoding="utf-8")
    request = _request(tmp_path, reference=reference)
    said = verify_module._onnx_comparable(request, onnx_convert.onnx_folder(request.model))
    assert said is not None and "built from gemma-3-270m-it" in said and "1152" in said, said


def test_a_local_reference_no_family_rule_claims_is_checked_by_its_config(tmp_path):
    # A Qwen3-4B fine-tune in a folder whose name and record say nothing of its family.
    folder = _folder(tmp_path, family="qwen-3", identity="Qwen3-0.6B")
    reference = tmp_path / "ckpt"
    reference.mkdir()
    config = {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36}
    (reference / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (reference / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, EOS]}), encoding="utf-8"
    )
    assert verify_module.models.identify(str(reference)) is None
    request = _request(tmp_path, model=folder, reference=reference)
    said = verify_module._onnx_comparable(request, onnx_convert.onnx_folder(folder))
    assert said is not None and "built from Qwen3-0.6B" in said and "2560" in said, said


@pytest.mark.parametrize(
    "reference, refused",
    [("google/gemma-3-1b-it", True), ("google/gemma-3-270m-it", False)],
)
def test_a_reference_named_by_its_hub_id_is_checked_by_the_size_it_names(
    tmp_path, monkeypatch, reference, refused
):
    monkeypatch.setattr(onnx_verify, "eos_comparison", lambda *a, **k: (None, None))
    folder = onnx_convert.onnx_folder(_folder(tmp_path))
    request = _request(tmp_path, model=folder.path, reference=reference)
    said = verify_module._onnx_comparable(request, folder)
    assert (said is not None) is refused, said
    if refused:
        assert "it is gemma-3-1b, where the folder is gemma-3-270m" in said


def test_a_functiongemma_folder_against_its_bare_checkpoint_reads_functiongemma_calls(tmp_path):
    # `convert onnx --base-model google/functiongemma-270m-it` of a checkpoint whose config.json
    # says only gemma3_text: its family is the one convert recorded, calls and all.
    folder = _folder(tmp_path, family="functiongemma", identity="google/functiongemma-270m-it")
    reference = str(_unrecorded_reference(tmp_path))
    request = _request(
        tmp_path, model=folder, reference=reference, declarations=tmp_path / "tools.json"
    )
    assert verify_module._tools_model(request) == "google/functiongemma-270m-it"
    assert verify_module._onnx_refusal(request, onnx_convert.onnx_folder(folder)) is None
    pair = verify_module._onnx_backends(request, None, DECLARATIONS)
    assert isinstance(pair.candidate, onnx_verify.OnnxToolPathBackend)
    assert pair.candidate.wire == "functiongemma"


def _unrecorded_reference(tmp_path: Path, hidden_size: int = 640, layers: int = 18) -> Path:
    """A local Gemma 3 checkpoint with no litetune.json: its config.json says `gemma3_text`,
    which FunctionGemma shares, so `models.identify` calls it gemma3-text-unidentified."""
    ref = tmp_path / "bare-ref"
    ref.mkdir()
    config = {"model_type": "gemma3_text", "hidden_size": hidden_size, "num_hidden_layers": layers}
    (ref / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (ref / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, EOS]}), encoding="utf-8"
    )
    return ref


def test_a_reference_convert_identified_by_base_model_is_measured(runs, tmp_path):
    """Audit 2: convert onnx --base-model accepted a local gemma3_text checkpoint, and verify
    refused that same checkpoint as another family."""
    from litetune import models

    folder, reference = _folder(tmp_path), _unrecorded_reference(tmp_path)
    assert models.identify(str(reference)).family == "gemma3-text-unidentified"
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    request = _request(tmp_path, model=folder, reference=reference)
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    assert result.status is Status.PASSED, result.manifest["checks"]
    assert result.manifest["model_rules"]["family"] == "gemma-3-text"


def test_a_reference_convert_did_not_identify_says_so_in_a_limitation(runs, tmp_path):
    folder, reference = _folder(tmp_path, report=False), _unrecorded_reference(tmp_path)
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    request = _request(tmp_path, model=folder, reference=reference)
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    assert result.manifest["model_rules"]["family"] == "gemma3-text-unidentified"
    note = next(t for t in result.manifest["limitations"] if "says only `gemma3_text`" in t)
    assert "the folder's convert.json cannot be used" in note


def test_an_identified_reference_carries_no_such_limitation(runs, tmp_path):
    folder, reference = _folder(tmp_path), _unrecorded_reference(tmp_path)
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    request = _request(tmp_path, model=folder, reference=reference)
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    assert not any("says only `gemma3_text`" in t for t in result.manifest["limitations"])


def test_a_reference_not_the_size_convert_was_given_is_still_refused(tmp_path):
    reference = _unrecorded_reference(tmp_path, hidden_size=1152, layers=26)
    result = run_verify(_request(tmp_path, reference=reference), EventStream())
    assert result.status is Status.FAILED_HARNESS
    detail = _detail(result, "comparable measurement")
    assert "is not that model" in detail and "hidden_size 1152" in detail


def test_a_hub_id_reference_says_its_eos_ids_were_not_compared(tmp_path, monkeypatch):
    request = _request(tmp_path, reference="google/gemma-3-270m-it", backend="cpu")
    monkeypatch.setattr(
        verify_module,
        "device_setting",
        lambda env: (_ for _ in ()).throw(verify_module.DeviceSettingError("stop here")),
    )
    result = run_verify(request, EventStream())
    assert any("not a local folder" in t for t in result.manifest["limitations"])


def test_a_convert_output_root_gets_a_hint_naming_its_folders(tmp_path):
    folder = _folder(tmp_path)
    result = run_verify(_request(tmp_path, model=folder.parent), EventStream())
    assert result.status is Status.FAILED_HARNESS
    detail = _detail(result, "candidate")
    assert "it holds the ONNX folders fp32" in detail and str(folder) in detail


def test_a_split_with_pictures_is_refused(tmp_path):
    picture = tmp_path / "p.png"
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    digest = hashlib.sha256(picture.read_bytes()).hexdigest()
    data = tmp_path / "pictures.jsonl"
    data.write_text(
        json.dumps(
            {"prompt": "what is it", "target": "x", "image": "p.png", "image_sha256": digest}
        )
        + "\n",
        encoding="utf-8",
    )
    result = run_verify(_request(tmp_path, data=data), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == onnx_verify.PICTURES_REFUSAL


def test_a_prerendered_measurement_is_refused(tmp_path):
    reference = _reference(tmp_path, prompt_mode="prerendered")
    result = run_verify(_request(tmp_path, reference=reference), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "prerendered" in _detail(result, verify_module.CONTRACT_CHECK)


def test_a_malformed_report_is_not_trusted_and_the_folder_is_still_measured(runs, tmp_path):
    folder, reference = _folder(tmp_path), _reference(tmp_path)
    path = folder / REPORT_NAME
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "limitations": 1}))
    pair = _pair(folder, reference, ["t10.<end_of_turn>"] * 3)
    result = run_verify(
        _request(tmp_path, model=folder, reference=reference), EventStream(), backends=pair
    )
    assert result.status is Status.PASSED, result.manifest["checks"]
    onnx = result.manifest["harness"]["onnx"]
    assert onnx["convert_json_matches"] is False and "limitations" in onnx["report_problem"]
    assert any("limitations" in t for t in result.manifest["limitations"])


def test_a_split_with_audio_clips_is_refused(tmp_path):
    from llm_audio_fixtures import write_wav

    clip = write_wav(tmp_path / "audio" / "a.wav")
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    data = tmp_path / "clips.jsonl"
    data.write_text(
        json.dumps(
            {"prompt": "which word", "target": "x", "audio": "audio/a.wav", "audio_sha256": digest}
        )
        + "\n",
        encoding="utf-8",
    )
    # A Gemma 4 E2B folder without the speech model mobius writes is refused for the clips.
    reference = _reference(tmp_path, base_model="google/gemma-4-E2B-it")
    folder = _folder(tmp_path, family="gemma-4-e2b")
    result = run_verify(
        _request(tmp_path, model=folder, data=data, reference=reference), EventStream()
    )
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == onnx_verify.AUDIO_REFUSAL.format(
        why="has no speech model (its genai_config.json names none)"
    )


# ---------------------------------------------------------------------------
# Execution providers: which --backend measures which folder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider, backend, said",
    [
        (
            "cpu",
            "gpu",
            "--backend gpu: this folder is built for onnxruntime's cpu execution provider, "
            "which its genai_config.json opens the session on; measure it with --backend cpu",
        ),
        (
            "webgpu",
            "cpu",
            "--backend cpu: this folder is built for onnxruntime's webgpu execution provider, "
            "which its genai_config.json opens the session on; measure it with --backend gpu",
        ),
        (
            "cuda",
            "cpu",
            "--backend cpu: this folder is built for onnxruntime's cuda execution provider, "
            "which its genai_config.json opens the session on; measure it with --backend gpu",
        ),
    ],
)
def test_a_backend_that_is_not_the_folders_provider_is_refused(tmp_path, provider, backend, said):
    folder = _folder(tmp_path, provider=provider)
    result = run_verify(_request(tmp_path, model=folder, backend=backend), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == said


@pytest.mark.parametrize("provider", ["cpu", "cuda", "webgpu"])
def test_no_onnx_folder_is_measured_on_an_npu(tmp_path, provider):
    folder = _folder(tmp_path, provider=provider)
    result = run_verify(_request(tmp_path, model=folder, backend="npu"), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == onnx_verify.NPU_REFUSAL


@pytest.mark.parametrize(
    "options, named",
    [
        ([{"dml": {}}], "dml"),
        ([{"cuda": {}}, {"webgpu": {}}], "cuda, webgpu"),
        ("cuda", "a provider list it cannot read"),
    ],
)
def test_a_folder_on_a_provider_verify_does_not_run_is_refused(tmp_path, options, named):
    folder = _folder(tmp_path, options=options)
    result = run_verify(_request(tmp_path, model=folder, backend="gpu"), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == (
        f"this folder's genai_config.json opens its session on {named}, not on one of the "
        "execution providers verify runs (cpu, cuda, webgpu)"
    )


def test_a_folder_whose_genai_config_has_the_wrong_shape_is_refused_not_raised(tmp_path):
    folder = _folder(tmp_path)
    (folder / GENAI_CONFIG).write_text(json.dumps({"model": {"decoder": "x"}}), encoding="utf-8")
    result = run_verify(_request(tmp_path, model=folder), EventStream())
    assert result.status is Status.FAILED_HARNESS


def test_a_cuda_folder_is_refused_on_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module.sys, "platform", "darwin")
    folder = _folder(tmp_path, provider="cuda")
    result = run_verify(_request(tmp_path, model=folder, backend="gpu"), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == (
        "this folder is built for onnxruntime's CUDA execution provider, and "
        "onnxruntime-genai-cuda 0.20.0 publishes no wheel for macOS: measure it on Linux or "
        "Windows with an NVIDIA GPU"
    )


def test_a_webgpu_folder_is_not_refused_on_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module.sys, "platform", "darwin")
    folder = _folder(tmp_path, provider="webgpu")
    result = run_verify(
        _request(tmp_path, model=folder, backend="gpu", decode=DecodeConfig(temperature=0.5)),
        EventStream(),
    )
    # Past the provider checks: the next refusal in line is the one that stops it.
    assert "greedily only" in _detail(result, "candidate")


# ---------------------------------------------------------------------------
# The runtime script's provider preparation, run in this process
# ---------------------------------------------------------------------------


def _module(name: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    exec(compile(source, f"<fake {name}>", "exec"), module.__dict__)
    return module


def _run_script_generate(
    monkeypatch,
    tmp_path: Path,
    provider: str,
    *,
    platform: str = "darwin",
    vulkan: tuple[Any, str | None] = (None, "not asked"),
    readings: list[dict[str, Any]] | None = None,
    prompts: list[str] | None = None,
    plugin: bool = True,
    preload_error: Exception | None = None,
    device_report: Callable[[], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """RUNTIME_SCRIPT's generate mode, exec'd here with the fake runtime, the host platform
    and Vulkan's answer replaced: (the run report, the runtime's calls, the namespace).
    Without `plugin` importing the WebGPU plugin raises ImportError."""
    log = tmp_path / "og.log"
    monkeypatch.setenv("FAKE_OG_LOG", str(log))
    og = _module("onnxruntime_genai", _FAKE_OG)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime_ep_webgpu",
        _module("ep", _FAKE_EP_WEBGPU) if plugin else None,
    )
    preloaded: list[bool] = []

    def preload_dlls() -> None:
        if preload_error is not None:
            raise preload_error
        preloaded.append(True)

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.preload_dlls = preload_dlls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    ns: dict[str, Any] = {"__name__": "onnx_runtime_under_test"}
    exec(compile(onnx_verify.RUNTIME_SCRIPT, onnx_verify.SCRIPT_NAME, "exec"), ns)
    ns["sys"] = types.SimpleNamespace(platform=platform, byteorder=sys.byteorder)
    asked: list[bool] = []

    def vulkan_devices():
        asked.append(True)
        return vulkan

    ns["vulkan_devices"] = vulkan_devices
    taken = iter(readings or [{"platform": platform, "n": 1}, {"platform": platform, "n": 2}])
    ns["device_report"] = device_report or (lambda: next(taken))
    folder = _folder(tmp_path, provider=provider)
    spec = {
        "mode": "generate",
        "provider": provider,
        "folder": str(folder),
        "prompts": prompts or ["hi"],
        "max_tokens": 8,
        "min_max_length": 64,
        "search": dict(GREEDY_SEARCH),
        "out": str(tmp_path / "rows.jsonl"),
        "report": str(tmp_path / "report.json"),
    }
    ns["run_generate"](spec, og)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    return report, _calls(tmp_path), {"vulkan_asked": bool(asked), "preloaded": preloaded}


def test_webgpu_registers_its_plugin_before_the_folder_loads(monkeypatch, tmp_path):
    report, calls, _ = _run_script_generate(monkeypatch, tmp_path, "webgpu")
    assert calls[0] == {
        "call": "register",
        "name": "fake-webgpu-ep",
        "path": "/fake/libwebgpu_ep.so",
    }
    assert calls[1] == {"call": "Model", "cleared": False}
    assert {"call": "clear_providers"} not in calls
    assert report["device"] == {
        "at_engine": {"platform": "darwin", "n": 1},
        "after_generation": {"platform": "darwin", "n": 2},
    }
    assert "gpu_unavailable" not in report
    assert (tmp_path / "rows.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_the_cpu_provider_registers_nothing_and_reads_no_device(monkeypatch, tmp_path):
    report, calls, seen = _run_script_generate(monkeypatch, tmp_path, "cpu", platform="linux")
    assert calls == [{"call": "Model", "cleared": False}]
    assert "device" not in report and not seen["vulkan_asked"]


def test_cuda_preloads_its_libraries_and_reads_the_device(monkeypatch, tmp_path):
    report, calls, seen = _run_script_generate(monkeypatch, tmp_path, "cuda", platform="linux")
    assert seen["preloaded"] == [True] and report["preloaded"] is True
    assert not seen["vulkan_asked"]
    assert [c["call"] for c in calls] == ["Model"]
    assert set(report["device"]) == {"at_engine", "after_generation"}


def test_webgpu_on_macos_does_not_ask_vulkan(monkeypatch, tmp_path):
    _, _, seen = _run_script_generate(monkeypatch, tmp_path, "webgpu", platform="darwin")
    assert not seen["vulkan_asked"]


LLVMPIPE = {"name": "llvmpipe (LLVM 15.0.7, 256 bits)", "type": "cpu"}


@pytest.mark.parametrize(
    "devices, unavailable",
    [
        (
            [LLVMPIPE],
            "Vulkan lists no GPU on this host, only: llvmpipe (LLVM 15.0.7, 256 bits) (cpu)",
        ),
        ([{"name": "odd", "type": "other"}], "Vulkan lists no GPU on this host, only: odd (other)"),
        ([], "Vulkan lists no GPU on this host, only: none"),
        ([LLVMPIPE, {"name": "NVIDIA L4", "type": "discrete"}], None),
        ([{"name": "Intel Arc", "type": "integrated"}], None),
        (
            [{"name": "virtio-gpu", "type": "virtual"}],
            "Vulkan lists no GPU on this host, only: virtio-gpu (virtual)",
        ),
    ],
)
def test_webgpu_on_linux_needs_a_vulkan_device_that_is_not_the_cpu(
    monkeypatch, tmp_path, devices, unavailable
):
    report, calls, seen = _run_script_generate(
        monkeypatch, tmp_path, "webgpu", platform="linux", vulkan=(devices, None)
    )
    assert seen["vulkan_asked"]
    assert report["vulkan"] == devices
    assert report.get("gpu_unavailable") == unavailable
    loaded = any(c["call"] == "Model" for c in calls)
    assert loaded is (unavailable is None)
    assert (tmp_path / "rows.jsonl").exists() is (unavailable is None)


def test_webgpu_on_linux_without_a_vulkan_loader_is_refused_and_says_why(monkeypatch, tmp_path):
    report, calls, _ = _run_script_generate(
        monkeypatch,
        tmp_path,
        "webgpu",
        platform="linux",
        vulkan=(None, "no Vulkan loader (libvulkan.so.1): not found"),
    )
    assert report["gpu_unavailable"] == (
        "Vulkan could not be asked for its devices: no Vulkan loader (libvulkan.so.1): not found"
    )
    assert report["vulkan"] == {"error": "no Vulkan loader (libvulkan.so.1): not found"}
    assert not any(c["call"] == "Model" for c in calls)


def test_a_run_report_saying_no_gpu_makes_every_row_a_harness_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None: self.path)
    reason = "Vulkan lists no GPU on this host, only: llvmpipe (LLVM 15.0.7, 256 bits) (cpu)"

    def run(self, args, timeout=3600, env=None):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        Path(spec["report"]).write_text(
            json.dumps({"versions": {}, "eos_token_id": [EOS], "gpu_unavailable": reason}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    backend = onnx_verify.OnnxTextBackend(
        folder=_folder(tmp_path, provider="webgpu"),
        provider="webgpu",
        env=envs.ONNX_RUNTIME_WEBGPU,
    )
    gens = backend.generate(["a", "b"])
    advice = LINUX_VULKAN_PACKAGES[0].upper() + LINUX_VULKAN_PACKAGES[1:]
    assert [g.harness_error for g in gens] == [f"{reason}. {advice}"] * 2
    assert backend.report is not None and backend.report.gpu_unavailable == reason
    assert backend.describe()["run_report"]["gpu_unavailable"] == reason


# ---------------------------------------------------------------------------
# What a GPU run's readings establish
# ---------------------------------------------------------------------------


def _darwin(at_clients: dict[str, int] | None, end_clients: dict[str, int] | None, looked=True):
    def reading(clients):
        return {
            "platform": "darwin",
            "looked": looked,
            "gpu_client": "AGXDeviceUserClient" if clients else None,
            "gpu_clients": clients or {},
        }

    return {"at_engine": reading(at_clients), "after_generation": reading(end_clients)}


def _linux(listed: bool, gpus: int, mib: int = 312) -> dict[str, Any]:
    smi = {"listed": listed, "gpus": gpus, "used_memory_mib": mib}
    return {
        "at_engine": {"platform": "linux", "nvidia_smi": smi},
        "after_generation": {"platform": "linux", "nvidia_smi": smi},
    }


def test_a_gpu_run_on_macos_is_read_off_the_kernel():
    assert onnx_verify.gpu_reading("webgpu", _darwin({"7": 100}, {"7": 900})) == (
        True,
        DARWIN_EVIDENCE,
    )
    assert onnx_verify.gpu_reading("webgpu", _darwin(None, None)) == (False, None)
    assert onnx_verify.gpu_reading("webgpu", _darwin({"7": 100}, {"7": 900}, looked=False)) == (
        None,
        None,
    )


NVIDIA_VK = {"name": "NVIDIA L4", "type": "discrete", "vendor_id": 0x10DE}
AMD_VK = {"name": "AMD Radeon", "type": "discrete", "vendor_id": 0x1002}
LLVMPIPE_VK = {"name": "llvmpipe", "type": "cpu", "vendor_id": 0x10005}


@pytest.mark.parametrize("provider", ["cuda", "webgpu"])
def test_a_gpu_run_on_linux_is_placed_by_nvidia_smi_on_a_one_gpu_host(provider):
    vulkan = [NVIDIA_VK, LLVMPIPE_VK]
    observed, evidence = onnx_verify.gpu_reading(provider, _linux(True, 1, mib=312), vulkan)
    assert observed is True
    assert evidence == onnx_verify.NVIDIA_EVIDENCE.format(mib=312)
    assert "312 MiB" in (evidence or "")
    assert onnx_verify.gpu_reading(provider, _linux(True, 2), vulkan) == (None, None)
    assert onnx_verify.gpu_reading(provider, _linux(False, 1), vulkan) == (None, None)


@pytest.mark.parametrize(
    "vulkan",
    [
        None,
        [],
        [LLVMPIPE_VK],
        [AMD_VK],
        [NVIDIA_VK, AMD_VK],
        [NVIDIA_VK, NVIDIA_VK],
        {"error": "x"},
    ],
)
def test_webgpu_on_linux_is_placed_only_when_vulkan_lists_one_gpu_and_it_is_nvidias(vulkan):
    assert onnx_verify.gpu_reading("webgpu", _linux(True, 1), vulkan) == (None, None)
    # CUDA is NVIDIA's by construction; Vulkan's list does not enter into it.
    assert onnx_verify.gpu_reading("cuda", _linux(True, 1), vulkan)[0] is True


def test_nothing_is_read_for_the_cpu_or_without_a_reading():
    assert onnx_verify.gpu_reading("cpu", _linux(True, 1)) == (None, None)
    assert onnx_verify.gpu_reading("cpu", _darwin({"7": 1}, {"7": 9})) == (None, None)
    assert onnx_verify.gpu_reading("webgpu", None) == (None, None)
    assert onnx_verify.gpu_reading("webgpu", {"at_engine": {}}) == (None, None)
    assert onnx_verify.gpu_reading("webgpu", {"after_generation": {"platform": "win32"}}) == (
        None,
        None,
    )


def _described(provider: str, device: dict[str, Any] | None, vulkan: Any = None) -> dict[str, Any]:
    backend = onnx_verify.OnnxTextBackend(folder=Path("nowhere"), provider=provider)
    backend.report = onnx_verify.OnnxRunReport({}, (EOS,), 1024, device=device, vulkan=vulkan)
    return backend.describe()


def test_the_candidate_describes_its_provider_and_what_placed_it():
    shown = _described("webgpu", _linux(True, 1, mib=99), [NVIDIA_VK])
    assert shown["backend"] == "gpu" and shown["execution_provider"] == "webgpu"
    assert shown["backend_observed"] is True and shown["gpu_unused"] is False
    assert shown["gpu_evidence"] == onnx_verify.NVIDIA_EVIDENCE.format(mib=99)
    assert shown["run_report"]["device"] == _linux(True, 1, mib=99)
    unused = _described("cuda", _darwin(None, None))
    assert unused["backend"] == "gpu" and unused["execution_provider"] == "cuda"
    assert unused["backend_observed"] is False and unused["gpu_unused"] is True
    assert unused["gpu_evidence"] is None
    cpu = _described("cpu", None)
    assert cpu["backend"] == "cpu" and cpu["execution_provider"] == "cpu"
    assert cpu["backend_observed"] is False and cpu["gpu_unused"] is False
    assert cpu["gpu_evidence"] is None


def test_a_run_report_keeps_its_device_readings():
    report = onnx_verify.OnnxRunReport(
        {"onnxruntime-genai": "0.20.0"},
        (EOS,),
        1024,
        device=_linux(True, 1),
        gpu_unavailable="no gpu",
        vulkan=[LLVMPIPE],
    )
    assert report.as_dict()["device"] == _linux(True, 1)
    assert report.as_dict()["gpu_unavailable"] == "no gpu"
    assert report.as_dict()["vulkan"] == [LLVMPIPE]


def test_a_run_report_file_is_parsed_with_its_device_fields(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "versions": {},
                "eos_token_id": [EOS],
                "max_length_floor": 64,
                "device": _linux(True, 1),
                "gpu_unavailable": "why",
                "vulkan": [LLVMPIPE],
            }
        ),
        encoding="utf-8",
    )
    parsed = onnx_verify.OnnxRunReport.parse(path)
    assert parsed is not None
    assert parsed.device == _linux(True, 1) and parsed.gpu_unavailable == "why"
    path.write_text(
        json.dumps({"versions": {}, "device": "x", "gpu_unavailable": 3}), encoding="utf-8"
    )
    junk = onnx_verify.OnnxRunReport.parse(path)
    assert junk is not None and junk.device is None and junk.gpu_unavailable is None


# ---------------------------------------------------------------------------
# CUDA's libraries on Linux
# ---------------------------------------------------------------------------


def _nvidia_libs(env: envs.StageEnv, *names: str) -> list[str]:
    made = []
    for name in names:
        lib = env.path / "lib" / "python3.12" / "site-packages" / "nvidia" / name / "lib"
        lib.mkdir(parents=True)
        made.append(str(lib))
    return sorted(made)


def test_the_nvidia_wheels_library_folders_go_on_ld_library_path_on_linux(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(onnx_verify.sys, "platform", "linux")
    env = envs.ONNX_RUNTIME_CUDA
    assert onnx_verify.cuda_library_path(env) is None
    libs = _nvidia_libs(env, "cublas", "cudnn")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert onnx_verify.cuda_library_path(env) == os.pathsep.join(libs)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib")
    assert onnx_verify.cuda_library_path(env) == os.pathsep.join([*libs, "/usr/local/lib"])


def test_no_library_path_is_built_off_linux(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    _nvidia_libs(envs.ONNX_RUNTIME_CUDA, "cublas")
    for platform in ("darwin", "win32"):
        monkeypatch.setattr(onnx_verify.sys, "platform", platform)
        assert onnx_verify.cuda_library_path(envs.ONNX_RUNTIME_CUDA) is None


@pytest.mark.parametrize("provider, passed", [("cuda", True), ("webgpu", False), ("cpu", False)])
def test_only_a_cuda_run_is_given_the_library_path(tmp_path, monkeypatch, provider, passed):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    monkeypatch.setattr(onnx_verify.sys, "platform", "linux")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None: self.path)
    env = onnx_verify.RUNTIME_ENVS[provider]
    libs = _nvidia_libs(env, "cublas")
    seen: list[Any] = []

    def run(self, args, timeout=3600, env=None):
        seen.append(env)
        return subprocess.CompletedProcess(args, 1, "", "stopped here")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    onnx_verify.OnnxTextBackend(
        folder=_folder(tmp_path, provider=provider), provider=provider, env=env
    ).generate(["hi"])
    assert seen[0] == ({"LD_LIBRARY_PATH": os.pathsep.join(libs)} if passed else None)


def test_each_provider_runs_in_its_own_environment():
    assert onnx_verify.RUNTIME_ENVS == {
        "cpu": envs.ONNX_RUNTIME,
        "cuda": envs.ONNX_RUNTIME_CUDA,
        "webgpu": envs.ONNX_RUNTIME_WEBGPU,
    }


# ---------------------------------------------------------------------------
# The rendering path loads a GPU folder on the CPU; generation does not
# ---------------------------------------------------------------------------


def test_the_render_mode_clears_the_providers_and_generate_keeps_them(runs, tmp_path):
    folder = _folder(tmp_path, provider="webgpu")
    probe = onnx_verify.OnnxRenderingProbe(model=folder, reference=str(_reference(tmp_path)))
    assert probe.observe(["hi"]).agrees
    assert _calls(tmp_path) == [
        {"call": "Config"},
        {"call": "clear_providers"},
        {"call": "Model", "cleared": True},
    ]
    (tmp_path / "og.log").unlink()
    _generate(_folder(tmp_path / "cpu"), ["hi"])
    assert _calls(tmp_path) == [{"call": "Model", "cleared": False}]


# ---------------------------------------------------------------------------
# verify, end to end, on a WebGPU folder
# ---------------------------------------------------------------------------


@pytest.fixture
def gpu_runs(runs, monkeypatch, tmp_path):
    """`runs`, with the runtime script's generate mode exec'd in this process on a host that
    reports `gpu_runs.device` (set by the test) and offers a discrete Vulkan GPU: the run
    then does not depend on the machine the suite runs on."""
    subprocess_run = envs.StageEnv.run
    state: dict[str, Any] = {"device": None, "platform": "linux"}

    def run(self, args, timeout: int = 3600, env=None):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        if Path(args[1]).name != onnx_verify.SCRIPT_NAME or spec.get("mode") != "generate":
            return subprocess_run(self, args, timeout=timeout, env=env)
        runs.append([self.name, *args])
        monkeypatch.setenv("FAKE_OG_LOG", str(tmp_path / "og.log"))
        og = _module("onnxruntime_genai", _FAKE_OG)
        monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", _module("ep", _FAKE_EP_WEBGPU))
        ns: dict[str, Any] = {"__name__": "onnx_runtime_under_test"}
        exec(compile(onnx_verify.RUNTIME_SCRIPT, onnx_verify.SCRIPT_NAME, "exec"), ns)
        ns["sys"] = types.SimpleNamespace(platform=state["platform"], byteorder=sys.byteorder)
        ns["vulkan_devices"] = lambda: ([dict(NVIDIA_VK)], None)
        device = state["device"] or {}
        taken = iter([device.get("at_engine", {}), device.get("after_generation", {})])
        ns["device_report"] = lambda: next(taken)
        ns["run_generate"](spec, og)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(envs.StageEnv, "run", run)
    return state


def _webgpu_verify(tmp_path: Path) -> Any:
    folder, reference = _folder(tmp_path, provider="webgpu"), _reference(tmp_path)
    pair = BackendPair(
        candidate=onnx_verify.OnnxTextBackend(
            folder=folder, provider="webgpu", env=envs.ONNX_RUNTIME_WEBGPU
        ),
        reference=FakeBackend(
            texts=["t10.<end_of_turn>"] * 3, prompt_mode=PromptMode.RUNTIME_RENDERED
        ),
        rendering=onnx_verify.OnnxRenderingProbe(model=folder, reference=str(reference)),
    )
    request = _request(tmp_path, model=folder, reference=reference, backend="gpu")
    return run_verify(request, EventStream(echo_json=False), backends=pair)


def test_verify_measures_a_webgpu_folder_on_the_gpu_it_was_placed_on(gpu_runs, tmp_path):
    gpu_runs["device"] = _linux(True, 1, mib=312)
    result = _webgpu_verify(tmp_path)
    manifest = result.manifest
    assert result.status is Status.PASSED, manifest["checks"]
    assert manifest["harness"]["onnx"]["execution_provider"] == "webgpu"
    engine = manifest["measurements"]["candidate"]["engine"]
    assert engine["backend"] == "gpu" and engine["execution_provider"] == "webgpu"
    assert engine["backend_observed"] is True
    limitations = " ".join(manifest["limitations"])
    assert (
        "measured on the gpu backend of onnxruntime-genai: onnxruntime's webgpu execution "
        "provider, which the folder is built for; "
        + onnx_verify.NVIDIA_EVIDENCE.format(mib=312)
        + ". Another GPU, or another provider, is not measured by this number"
    ) in limitations
    assert "no reading showed the work on a GPU" not in limitations
    assert "onnxruntime's CPU execution provider" not in limitations


def test_on_windows_a_gpu_run_says_litetune_does_not_read_where_it_ran(
    gpu_runs, tmp_path, monkeypatch
):
    monkeypatch.setattr(verify_module.sys, "platform", "win32")
    gpu_runs["device"] = {"after_generation": {"platform": "win32", "looked": True}}
    result = _webgpu_verify(tmp_path)
    engine = result.manifest["measurements"]["candidate"]["engine"]
    assert engine["backend_observed"] is False
    assert onnx_verify.WINDOWS_UNREAD in result.manifest["limitations"]


@pytest.mark.parametrize("device", [_linux(True, 2), _linux(False, 1), None])
def test_a_webgpu_run_no_reading_placed_says_it_may_not_be_a_gpu_number(gpu_runs, tmp_path, device):
    gpu_runs["device"] = device
    result = _webgpu_verify(tmp_path)
    manifest = result.manifest
    engine = manifest["measurements"]["candidate"]["engine"]
    assert engine["backend"] == "gpu" and engine["backend_observed"] is False
    limitations = " ".join(manifest["limitations"])
    assert (
        "asked onnxruntime-genai for its gpu backend; nothing established which device served "
        "the run: the folder is built for onnxruntime's webgpu execution provider and the "
        "runtime was asked for it, but no reading showed the work on a GPU"
    ) in limitations
    assert "may not be a GPU number" in limitations
    assert "Another GPU, or another provider" not in limitations


# ---------------------------------------------------------------------------
# Review round: GPU notes, CUDA hosts, Vulkan, preload, versions, the report file
# ---------------------------------------------------------------------------

LITERTLM_NOTES = ("bundle declares", "override", "F16 default")


def test_an_onnx_gpu_run_carries_no_litertlm_activation_note(gpu_runs, tmp_path):
    gpu_runs["device"] = _linux(True, 1)
    limitations = _webgpu_verify(tmp_path).manifest["limitations"]
    assert limitations
    for note in LITERTLM_NOTES:
        assert not any(note in t for t in limitations), note


def test_a_macos_gpu_run_whose_readings_show_no_work_says_so(gpu_runs, tmp_path):
    gpu_runs["device"] = _darwin(None, None)
    manifest = _webgpu_verify(tmp_path).manifest
    engine = manifest["measurements"]["candidate"]["engine"]
    assert engine["gpu_unused"] is True and engine["backend_observed"] is False
    assert any("showed no GPU work" in t for t in manifest["limitations"])
    for note in LITERTLM_NOTES:
        assert not any(note in t for t in manifest["limitations"]), note


def test_a_cuda_folder_is_not_refused_on_linux(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_module.sys, "platform", "linux")
    folder = _folder(tmp_path, provider="cuda")
    result = run_verify(
        _request(tmp_path, model=folder, backend="gpu", decode=DecodeConfig(temperature=0.5)),
        EventStream(),
    )
    # Past the provider checks: the next refusal in line is the one that stops it.
    assert "greedily only" in _detail(result, "candidate")


# vulkan_devices against a fake libvulkan --------------------------------------------------


class FakeVulkan:
    """libvulkan.so.1 as `vulkan_devices` calls it: each device's VkPhysicalDeviceProperties is
    written into the caller's buffer with the four leading uint32s set to values that are not
    device types, deviceType at offset 16 and deviceName at offset 20."""

    def __init__(
        self,
        devices: list[tuple[str, int]],
        create: int = 0,
        first: int = 0,
        second: int = 0,
    ) -> None:
        self.devices, self.create, self.first, self.second = devices, create, first, second
        self.destroyed = 0

    def vkCreateInstance(self, info, allocator, instance):
        if self.create == 0:
            instance._obj.value = 4242
        return self.create

    def vkEnumeratePhysicalDevices(self, instance, count, handles):
        count._obj.value = len(self.devices)
        if handles is None:
            return self.first
        for i in range(len(self.devices)):
            handles[i] = 100 + i
        return self.second

    def vkGetPhysicalDeviceProperties(self, handle, props):
        name, kind = self.devices[handle.value - 100]
        order = sys.byteorder
        lead = b"".join((9 + i).to_bytes(4, order) for i in range(4))
        props[0:16] = lead
        # vendorID, the third uint32: a vendor per device, from its kind.
        props[8:12] = (0x10DE + kind).to_bytes(4, order)
        props[16:20] = kind.to_bytes(4, order)
        props[20 : 20 + len(name) + 1] = name.encode() + b"\0"
        props[20 + len(name) + 1 : 300] = b"\x7f" * (300 - 21 - len(name))

    def vkDestroyInstance(self, instance, allocator):
        self.destroyed += 1


def _vulkan_devices(monkeypatch, vk: FakeVulkan | OSError) -> tuple[Any, str | None]:
    import ctypes

    def cdll(name):
        assert name == "libvulkan.so.1"
        if isinstance(vk, OSError):
            raise vk
        return vk

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    ns: dict[str, Any] = {"__name__": "onnx_runtime_under_test"}
    exec(compile(onnx_verify.RUNTIME_SCRIPT, onnx_verify.SCRIPT_NAME, "exec"), ns)
    return ns["vulkan_devices"]()


def test_vulkan_devices_reads_each_devices_name_and_type(monkeypatch):
    vk = FakeVulkan(
        [
            ("NVIDIA L4", 2),
            ("Intel(R) Graphics", 1),
            ("virtio", 3),
            ("llvmpipe (LLVM 15.0.7, 256 bits)", 4),
            ("other", 0),
            ("future", 9),
        ]
    )
    assert _vulkan_devices(monkeypatch, vk) == (
        [
            {"name": "NVIDIA L4", "type": "discrete", "vendor_id": 0x10DE + 2},
            {"name": "Intel(R) Graphics", "type": "integrated", "vendor_id": 0x10DE + 1},
            {"name": "virtio", "type": "virtual", "vendor_id": 0x10DE + 3},
            {"name": "llvmpipe (LLVM 15.0.7, 256 bits)", "type": "cpu", "vendor_id": 0x10DE + 4},
            {"name": "other", "type": "other", "vendor_id": 0x10DE},
            {"name": "future", "type": "9", "vendor_id": 0x10DE + 9},
        ],
        None,
    )
    assert vk.destroyed == 1


def test_vulkan_devices_takes_an_incomplete_list(monkeypatch):
    vk = FakeVulkan([("NVIDIA L4", 2)], second=5)
    assert _vulkan_devices(monkeypatch, vk) == (
        [{"name": "NVIDIA L4", "type": "discrete", "vendor_id": 0x10DE + 2}],
        None,
    )


def test_vulkan_devices_says_when_there_is_no_loader(monkeypatch):
    devices, error = _vulkan_devices(monkeypatch, OSError("not found"))
    assert devices is None and error == "no Vulkan loader (libvulkan.so.1): not found"


def test_vulkan_devices_says_when_the_instance_is_not_made(monkeypatch):
    vk = FakeVulkan([("NVIDIA L4", 2)], create=-9)
    assert _vulkan_devices(monkeypatch, vk) == (None, "vkCreateInstance returned -9")
    assert vk.destroyed == 0


@pytest.mark.parametrize(
    "first, second, code",
    [(-3, 0, -3), (5, 0, 5), (0, -4, -4), (0, 1, 1)],
)
def test_vulkan_devices_says_when_enumeration_fails(monkeypatch, first, second, code):
    vk = FakeVulkan([("NVIDIA L4", 2)], first=first, second=second)
    assert _vulkan_devices(monkeypatch, vk) == (
        None,
        f"vkEnumeratePhysicalDevices returned {code}",
    )
    assert vk.destroyed == 1


# Vulkan before the WebGPU plugin ---------------------------------------------------------


def test_webgpu_on_linux_does_not_import_the_plugin_when_vulkan_offers_no_gpu(
    monkeypatch, tmp_path
):
    report, calls, _ = _run_script_generate(
        monkeypatch, tmp_path, "webgpu", platform="linux", vulkan=([LLVMPIPE], None), plugin=False
    )
    assert report["gpu_unavailable"].startswith("Vulkan lists no GPU on this host")
    assert calls == []


def test_webgpu_on_linux_imports_the_plugin_once_vulkan_offers_a_gpu(monkeypatch, tmp_path):
    with pytest.raises(ImportError):
        _run_script_generate(
            monkeypatch,
            tmp_path,
            "webgpu",
            platform="linux",
            vulkan=([{"name": "NVIDIA L4", "type": "discrete"}], None),
            plugin=False,
        )


# CUDA's preload --------------------------------------------------------------------------


def test_a_failed_preload_is_recorded_and_the_rows_still_run(monkeypatch, tmp_path):
    report, calls, _ = _run_script_generate(
        monkeypatch,
        tmp_path,
        "cuda",
        platform="linux",
        preload_error=RuntimeError("no libcudnn"),
        prompts=["hi", "there"],
    )
    assert report["preloaded"] == "RuntimeError: no libcudnn"
    assert [c["call"] for c in calls] == ["Model"]
    rows = (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["stop"] for r in rows] == ["eos", "eos"]


def _with_report(provider: str, **fields: Any) -> onnx_verify.OnnxTextBackend:
    backend = onnx_verify.OnnxTextBackend(folder=Path("nowhere"), provider=provider)
    versions = fields.pop("versions", {"onnxruntime-genai": onnx_verify.RUNTIME_VERSION})
    backend.report = onnx_verify.OnnxRunReport(versions, (EOS,), 1024, **fields)
    return backend


def test_both_onnxruntime_builds_installed_is_a_limitation():
    backend = _with_report("cuda")
    assert backend.report is not None
    backend.report = onnx_verify.OnnxRunReport(
        {"onnxruntime-genai-cuda": "0.20.0", "onnxruntime": "1.32.0", "onnxruntime-gpu": "1.32.0"},
        (EOS,),
        1024,
    )
    said = " ".join(onnx_verify.limitations(backend))
    assert "both onnxruntime 1.32.0 and onnxruntime-gpu 1.32.0 are installed" in said
    backend.report = onnx_verify.OnnxRunReport(
        {"onnxruntime-genai-cuda": "0.20.0", "onnxruntime-gpu": "1.32.0"}, (EOS,), 1024
    )
    assert "both onnxruntime" not in " ".join(onnx_verify.limitations(backend))


def test_a_cuda_run_whose_preload_failed_says_so():
    said = onnx_verify.limitations(_with_report("cuda", preloaded="RuntimeError: no libcudnn"))
    assert (
        "onnxruntime.preload_dlls(), which loads the CUDA libraries of the nvidia-* wheels "
        "before the folder does, failed (RuntimeError: no libcudnn); the run went on without it "
        "(on Linux LD_LIBRARY_PATH also names them; on Windows nothing else does)"
    ) in said
    for quiet in (_with_report("cuda", preloaded=True), _with_report("webgpu", preloaded="x")):
        assert not any("preload_dlls" in t for t in onnx_verify.limitations(quiet))


def test_a_run_report_file_keeps_vulkan_and_preloaded(tmp_path):
    path = tmp_path / "report.json"
    for preloaded in (True, "RuntimeError: x"):
        path.write_text(
            json.dumps({"versions": {}, "vulkan": [LLVMPIPE], "preloaded": preloaded}),
            encoding="utf-8",
        )
        parsed = onnx_verify.OnnxRunReport.parse(path)
        assert parsed is not None and parsed.vulkan == [LLVMPIPE]
        assert parsed.preloaded == preloaded and parsed.as_dict()["preloaded"] == preloaded
    path.write_text(json.dumps({"versions": {}, "preloaded": 3}), encoding="utf-8")
    parsed = onnx_verify.OnnxRunReport.parse(path)
    assert parsed is not None and parsed.preloaded is None


# Which runtime ran -----------------------------------------------------------------------


def test_the_cuda_runtime_names_its_version_under_its_own_distribution():
    backend = _with_report(
        "cuda",
        versions={"onnxruntime-genai": None, "onnxruntime-genai-cuda": onnx_verify.RUNTIME_VERSION},
    )
    assert backend.runtime_version == onnx_verify.RUNTIME_VERSION
    said = " ".join(onnx_verify.limitations(backend))
    assert "did not report" not in said and "not the pinned" not in said
    assert _with_report("cpu", versions={}).runtime_version is None


def test_the_runtime_script_reports_every_distribution_a_provider_installs(monkeypatch, tmp_path):
    import importlib.metadata

    installed = {
        "onnxruntime-genai-cuda": "0.20.0",
        "onnxruntime-gpu": "1.32.0",
        "onnxruntime-ep-webgpu": "0.6.0",
        "numpy": "2.4.6",
    }

    def version(name):
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    report, _, _ = _run_script_generate(monkeypatch, tmp_path, "cuda", platform="linux")
    assert report["versions"] == {
        "onnxruntime-genai": None,
        "onnxruntime-genai-cuda": "0.20.0",
        "onnxruntime": None,
        "onnxruntime-gpu": "1.32.0",
        "onnxruntime-ep-webgpu": "0.6.0",
        "numpy": "2.4.6",
    }


# The run report is written whole ---------------------------------------------------------


def test_the_run_report_replaces_the_old_one_whole_and_leaves_no_partial(monkeypatch, tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text("stale, not json", encoding="utf-8")
    seen: list[tuple[Any, list[str]]] = []

    def reading() -> dict[str, Any]:
        # Taken after a write: the report is whole JSON, with no partial beside it.
        whole = json.loads(report_path.read_text(encoding="utf-8"))
        seen.append((whole, [p.name for p in tmp_path.glob("*.partial")]))
        return {"platform": "darwin"}

    report, _, _ = _run_script_generate(monkeypatch, tmp_path, "webgpu", device_report=reading)
    assert len(seen) == 2
    assert all(whole["eos_token_id"] == [1, EOS] and left == [] for whole, left in seen)
    assert report["device"] == {
        "at_engine": {"platform": "darwin"},
        "after_generation": {"platform": "darwin"},
    }
    assert list(tmp_path.glob("*.partial")) == []


def test_a_run_killed_while_writing_its_report_leaves_the_last_whole_one(monkeypatch, tmp_path):
    real = Path.write_text

    def torn(self, data, *args, **kwargs):
        # The process dies halfway through writing: half the text, then nothing more.
        real(self, data[: len(data) // 2], *args, **kwargs)
        raise OSError("killed while writing")

    def reading() -> dict[str, Any]:
        monkeypatch.setattr(Path, "write_text", torn)
        return {"platform": "darwin"}

    with pytest.raises(OSError, match="killed while writing"):
        _run_script_generate(monkeypatch, tmp_path, "webgpu", device_report=reading)
    monkeypatch.setattr(Path, "write_text", real)
    whole = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert whole["eos_token_id"] == [1, EOS] and "device" not in whole


# ---------------------------------------------------------------------------
# Rows with a picture: an LFM2.5-VL folder
# ---------------------------------------------------------------------------


def _resize(**attrs: Any) -> dict[str, Any]:
    resize = {"height": 512, "width": 512, "smart_resize": 0, **attrs}
    return {
        "processor": {
            "transforms": [
                {"operation": {"type": "DecodeImage"}},
                {"operation": {"type": "Resize", "attrs": resize}},
            ]
        }
    }


def _vl_folder(tmp_path: Path, **resize: Any) -> Path:
    return _folder(tmp_path, family="lfm2.5-vl", processor=_resize(**resize))


def _pictures(tmp_path: Path, n: int = 2, *, wrong: int | None = None) -> list[dict[str, str]]:
    out = []
    for i in range(n):
        path = tmp_path / "pics" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"picture {i}".encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out.append({"path": str(path), "sha256": "0" * 64 if i == wrong else digest})
    return out


# The reference's ids for `<|image_start|>`, `<image>` and `<|image_end|>`: the fake processor's
# (`_FAKE_OG`, each word's length, the placeholder 396).
REFERENCE_AROUND = (15, 396, 13)


def _picture_backend(
    folder: Path,
    pictures: list[dict[str, str]],
    tokens: int = 4,
    around: tuple[int, int, int] = REFERENCE_AROUND,
):
    return onnx_verify.OnnxTextBackend(
        folder=folder,
        decode=DecodeConfig(max_tokens=8),
        images=tuple(pictures),
        image_token="<image>",
        vision_tokens=tokens,
        reference_around=around,
    )


def test_a_picture_row_goes_through_the_folders_processor_and_its_ids(runs, tmp_path):
    folder = _vl_folder(tmp_path)
    pictures = _pictures(tmp_path)
    backend = _picture_backend(folder, pictures)
    out = backend.generate(["which bean", "which leaf"])
    assert [g.text for g in out] == ["t10.<end_of_turn>"] * 2, out
    calls = _calls(tmp_path)
    assert [c["paths"] for c in calls if c["call"] == "Images.open"] == [
        [p["path"]] for p in pictures
    ]
    assert sum(c["call"] == "create_multimodal_processor" for c in calls) == 1
    # The generator is given the processor's ids, the placeholder expanded, not the rendering's:
    # the rendering's four, the placeholder's three more soft tokens and the two markers.
    given = [c["prompt"] for c in calls if c["call"] == "set_inputs"]
    rendered = len("<bos><u> <image> which bean</u><m>".split())
    assert given == [rendered + 3 + 2] * 2
    rows = backend.describe()["per_row"]
    assert [r["image_tokens"] for r in rows] == [4, 4]
    assert [r["prompt_tokens"] for r in rows] == given
    described = backend.describe()
    assert described["vision_backend"] == "cpu" and described["vision_tokens"] == 4
    assert described["image_tokens_unlike_training"] == []
    assert not any("soft tokens" in t for t in onnx_verify.limitations(backend))


def test_a_text_row_is_appended_as_before(runs, tmp_path):
    folder = _folder(tmp_path)
    backend = onnx_verify.OnnxTextBackend(folder=folder)
    backend.generate(["which bean"])
    calls = [c["call"] for c in _calls(tmp_path)]
    assert "set_inputs" not in calls and "Images.open" not in calls
    assert "create_multimodal_processor" not in calls
    assert "image_tokens" not in backend.describe()["per_row"][0]
    assert "vision_backend" not in backend.describe()


def test_a_picture_that_is_not_the_splits_is_not_sent(runs, tmp_path):
    folder = _vl_folder(tmp_path)
    backend = _picture_backend(folder, _pictures(tmp_path, wrong=1))
    out = backend.generate(["which bean", "which leaf"])
    assert out[0].harness_error is None
    assert out[1].harness_error is not None and "not the one the split names" in (
        out[1].harness_error
    )
    assert [c["paths"] for c in _calls(tmp_path) if c["call"] == "Images.open"] == [
        [str(tmp_path / "pics" / "0.png")]
    ]


def _exif_pictures(tmp_path: Path, orientations: list[int | None]) -> list[dict[str, str]]:
    """Real PNGs, 3 by 2, each carrying the EXIF Orientation given for it (None: no tag)."""
    image = pytest.importorskip("PIL.Image")
    out = []
    for i, orientation in enumerate(orientations):
        path = tmp_path / "pics" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        exif = image.Exif()
        if orientation is not None:
            exif[0x0112] = orientation
        image.new("RGB", (3, 2), (i, 0, 0)).save(path, format="PNG", exif=exif.tobytes())
        out.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return out


def _scripts(runs) -> list[tuple[str, str]]:
    return [(c[0], Path(c[2]).name) for c in runs]


def test_a_picture_its_exif_turns_is_opened_as_an_upright_copy(runs, tmp_path):
    """onnxruntime-genai does not turn a picture by its EXIF Orientation, and the reference
    does: the candidate opens an upright copy of a turned picture, and the split's own file
    where nothing turns it. The copy's pixels: `test_picture_orientation`."""
    pictures = _exif_pictures(tmp_path, [6, None, 1, 3])
    backend = _picture_backend(_vl_folder(tmp_path), pictures)
    out = backend.generate(["a", "b", "c", "d"])
    assert [g.harness_error for g in out] == [None] * 4, out
    opened = [c["paths"] for c in _calls(tmp_path) if c["call"] == "Images.open"]
    assert [len(paths) for paths in opened] == [1] * 4
    assert [opened[1], opened[2]] == [[pictures[1]["path"]], [pictures[2]["path"]]]
    # The copies: under litetune's cache folder, in a folder of this run's that went with it.
    root = envs.litetune_cache_root() / onnx_verify.UPRIGHT_COPIES
    for index in (0, 3):
        copy = Path(opened[index][0])
        assert copy.name == f"{index}.png" and copy.parent.parent == root
        assert not copy.parent.exists()
    assert not root.exists()
    # Written in the environment that has Pillow, the reference's for rows with a picture,
    # not the one that decodes the ids, and before the candidate generates.
    scripts = _scripts(runs)
    assert ("train", onnx_verify.UPRIGHT_SCRIPT_NAME) not in scripts
    assert scripts.index(("train-vision", onnx_verify.UPRIGHT_SCRIPT_NAME)) < scripts.index(
        ("onnx-runtime", onnx_verify.SCRIPT_NAME)
    )
    assert ("train", onnx_verify.DECODE_SCRIPT_NAME) in scripts
    described = backend.describe()
    assert described["pictures_given_upright"] == [0, 3]
    assert described["upright_copies_environment"] == "train-vision"


def test_the_fake_environments_have_pillow_only_where_the_real_ones_pin_it(runs, tmp_path):
    """What hid a run of the upright script in `envs.TRAIN`: every script ran under this
    interpreter, which has Pillow. `runs` now takes it away where the environment pins none."""
    script = tmp_path / "pil.py"
    script.write_text("import PIL.Image", encoding="utf-8")
    without = envs.TRAIN.run(["python", str(script)])
    assert without.returncode != 0 and "ModuleNotFoundError" in without.stderr
    assert envs.TRAIN_VISION.run(["python", str(script)]).returncode == 0
    assert envs.ONNX_RUNTIME.run(["python", str(script)]).returncode != 0


def test_the_upright_copies_are_written_in_the_backends_picture_environment(runs, tmp_path):
    here = replace(envs.TRAIN_VISION, name="pictures-here")
    backend = replace(
        _picture_backend(_vl_folder(tmp_path), _exif_pictures(tmp_path, [6])), picture_env=here
    )
    out = backend.generate(["a"])
    assert out[0].harness_error is None, out
    assert [
        name for name, script in _scripts(runs) if script == onnx_verify.UPRIGHT_SCRIPT_NAME
    ] == ["pictures-here"]


def test_verify_gives_the_candidate_the_references_environment_for_its_copies(
    tmp_path, monkeypatch
):
    other = replace(envs.TRAIN_VISION, name="the-picture-reference")
    monkeypatch.setattr(envs, "TRAIN_VISION", other)
    request = _request(tmp_path, model=_vl_folder(tmp_path), reference=_vl_reference(tmp_path))
    pictures = verify_module.PictureInputs(
        images=tuple(_pictures(tmp_path)),
        template="the template",
        vision_tokens=256,
        template_sha256="a" * 64,
    )
    pair = verify_module.build_backends(request, None, pictures)
    assert isinstance(pair.candidate, onnx_verify.OnnxTextBackend)
    assert pair.reference.env is other and pair.candidate.picture_env is other
    assert pair.candidate.decode_env is envs.TRAIN


def test_the_picture_environment_is_made_ready_before_rows_with_a_picture_run(
    runs, monkeypatch, tmp_path
):
    real = envs.StageEnv.provision
    asked: list[str] = []

    def provision(self, events=None, force: bool = False) -> Path:
        asked.append(self.name)
        if self.name == "train-vision":
            raise RuntimeError("no network")
        return real(self, events=events, force=force)

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    backend = _picture_backend(_vl_folder(tmp_path), _exif_pictures(tmp_path, [6]))
    out = backend.generate(["a"])
    assert out[0].harness_error is not None and "'train-vision' unavailable" in out[0].harness_error
    assert runs == []
    # Rows without a picture ask for no such environment.
    asked.clear()
    gens, _ = _generate(_folder(tmp_path / "text"), ["hi"])
    assert gens[0].harness_error is None and "train-vision" not in asked


def test_rows_without_a_picture_do_not_run_the_upright_step(runs, tmp_path):
    _generate(_folder(tmp_path), ["hi"])
    assert onnx_verify.UPRIGHT_SCRIPT_NAME not in [script for _, script in _scripts(runs)]
    assert "train-vision" not in _which(runs)


def test_the_upright_step_gets_a_prompts_budget_for_each_still_picture(runs, monkeypatch, tmp_path):
    timeouts = _timed_runs(runs, monkeypatch, [False])
    pictures = _exif_pictures(tmp_path, [6, None, 3])
    backend = _picture_backend(_vl_folder(tmp_path), pictures)
    backend.generate(["a", "b", "c"])
    assert [t for s, t in timeouts if s == onnx_verify.UPRIGHT_SCRIPT_NAME] == [
        3 * backend.timeout_s
    ]
    # A video's entry is not a still picture and adds nothing; there is always one budget.
    counted: list[int] = []

    def run(self, args, timeout: int = 3600, env=None):
        counted.append(timeout)
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(envs.StageEnv, "run", run)
    video = {"path": "v", "sha256": "0" * 64, "kind": "video"}
    with onnx_verify.upright_folder() as folder:
        backend._upright(tmp_path, folder, [video, pictures[0], video])
        backend._upright(tmp_path, folder, [video])
    assert counted == [backend.timeout_s, backend.timeout_s]


@pytest.mark.parametrize(
    "failure", ["timeout", "no report", "a wrong index", "twice", "a wrong entry", "one mapping"]
)
def test_pictures_whose_orientation_was_not_read_are_not_generated(
    runs, monkeypatch, tmp_path, failure
):
    real = envs.StageEnv.run
    reports = {
        "a wrong index": {"turned": {"7": {"path": "x", "sha256": "y"}}, "failed": {}},
        "twice": {"turned": {"0": {"path": "x", "sha256": "y"}}, "failed": {"0": "why"}},
        "a wrong entry": {"turned": {"0": {"path": "x"}}, "failed": {}},
        "one mapping": {"0": {"path": "x", "sha256": "y"}},
    }
    if failure == "no report":
        monkeypatch.setattr(onnx_verify, "UPRIGHT_SCRIPT", "raise SystemExit('no pillow here')")
    elif failure in reports:
        wrong = "import json, sys\nspec = json.load(open(sys.argv[1]))\n"
        wrong += f"open(spec['out'], 'w').write(json.dumps({reports[failure]!r}))"
        monkeypatch.setattr(onnx_verify, "UPRIGHT_SCRIPT", wrong)

    def run(self, args, timeout: int = 3600, env=None):
        if failure == "timeout" and Path(args[1]).name == onnx_verify.UPRIGHT_SCRIPT_NAME:
            raise subprocess.TimeoutExpired(args, timeout)
        return real(self, args, timeout=timeout, env=env)

    monkeypatch.setattr(envs.StageEnv, "run", run)
    backend = _picture_backend(_vl_folder(tmp_path), _exif_pictures(tmp_path, [6, None]))
    out = backend.generate(["a", "b"])
    said = {
        "timeout": "EXIF orientations were not read: TimeoutExpired",
        "no report": "upright-pictures script exited 1: no pillow here",
        "a wrong index": "report names '7' wrongly",
        "twice": "report names '0' wrongly",
        "a wrong entry": "report names '0' wrongly",
        "one mapping": "report is not its two mappings",
    }[failure]
    assert all(g.harness_error is not None and said in g.harness_error for g in out), out
    assert "onnx-runtime" not in _which(runs)
    assert not (envs.litetune_cache_root() / onnx_verify.UPRIGHT_COPIES).exists()


def test_a_turned_picture_whose_copy_was_not_written_is_that_rows_error(runs, tmp_path):
    """Never the stored pixels in the copy's place: the reference read the picture upright."""
    pictures = _exif_pictures(tmp_path, [6, None, 3])
    # A PNG that carries Orientation 6 and whose pixels Pillow cannot decode.
    broken = Path(pictures[0]["path"])
    data = broken.read_bytes()
    cut = data[: data.index(b"IDAT") + 8] + b"\x00" * 8
    broken.write_bytes(cut)
    pictures[0]["sha256"] = hashlib.sha256(cut).hexdigest()
    backend = _picture_backend(_vl_folder(tmp_path), pictures)
    out = backend.generate(["a", "b", "c"])
    assert out[0].harness_error is not None
    assert "no upright copy could be written of this picture" in out[0].harness_error
    assert [g.harness_error for g in out[1:]] == [None, None]
    opened = [c["paths"][0] for c in _calls(tmp_path) if c["call"] == "Images.open"]
    assert len(opened) == 2 and opened[0] == pictures[1]["path"]
    assert backend.describe()["pictures_given_upright"] == [2]
    assert pictures[0]["path"] not in opened and Path(opened[1]).name == "2.png"


@pytest.mark.parametrize("change", [None, "the upright script", "its environment"])
def test_kept_ids_of_picture_rows_are_named_by_what_turns_the_pictures(
    runs, monkeypatch, tmp_path, change
):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _vl_folder(tmp_path)
    pictures = _exif_pictures(tmp_path, [6, None])
    _picture_backend(folder, pictures).generate(["a", "b"])
    assert len(_kept()) == 1
    fail[0] = False
    runs.clear()
    backend = _picture_backend(folder, pictures)
    if change == "the upright script":
        monkeypatch.setattr(
            onnx_verify, "UPRIGHT_SCRIPT", onnx_verify.UPRIGHT_SCRIPT + "\n# changed\n"
        )
    elif change == "its environment":
        other = replace(envs.TRAIN_VISION, requirements=(*envs.TRAIN_VISION.requirements, "x==1"))
        backend = replace(backend, picture_env=other)
    backend.generate(["a", "b"])
    if change is None:
        # The copies' paths are each run's own and are not in the name, so the kept ids are
        # this split's; and they are looked for before any copy is made: only the decode ran.
        assert _scripts(runs) == [("train", onnx_verify.DECODE_SCRIPT_NAME)]
        assert backend.describe()["pictures_given_upright"] is None
    else:
        assert "onnx-runtime" in _which(runs)


def test_kept_ids_of_text_rows_are_not_named_by_the_upright_script(runs, monkeypatch, tmp_path):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    fail[0] = False
    runs.clear()
    monkeypatch.setattr(onnx_verify, "UPRIGHT_SCRIPT", onnx_verify.UPRIGHT_SCRIPT + "\n# x\n")
    _generate(folder, ["hi there"])
    assert _which(runs) == ["train"]


def test_a_picture_given_other_soft_tokens_than_training_is_said(runs, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_OG_IMAGE_TOKENS", "3")
    backend = _picture_backend(_vl_folder(tmp_path), _pictures(tmp_path))
    backend.generate(["which bean", "which leaf"])
    assert backend.describe()["image_tokens_unlike_training"] == [0, 1]
    said = [t for t in onnx_verify.limitations(backend) if "soft tokens" in t]
    assert said and "2 of 2 pictures" in said[0] and "row 0: 3" in said[0]


def test_a_prompt_the_processor_gives_otherwise_than_the_rendering_is_not_run(
    runs, tmp_path, monkeypatch
):
    # The rendering check compares the rendered ids; the generator is given the processor's,
    # which are held to them, the picture's soft tokens taken as one run.
    monkeypatch.setenv("FAKE_OG_PROCESSOR_BOS", "1")
    backend = _picture_backend(_vl_folder(tmp_path), _pictures(tmp_path))
    out = backend.generate(["which bean"])
    assert out[0].harness_error is not None
    assert "the folder's processor gave the prompt [2, 8, 15, 396, 13, 5, 11]" in (
        out[0].harness_error
    )
    assert "the rendering gives [8, 15, 396, 13, 5, 11]" in out[0].harness_error
    assert not [c for c in _calls(tmp_path) if c["call"] == "set_inputs"]


def test_collapse_and_expand_are_each_others_reading():
    namespace: dict[str, Any] = {}
    source = onnx_verify.RUNTIME_SCRIPT
    start = source.index("def collapse(")
    exec(source[start : source.index("def run_generate", start)], namespace)  # noqa: S102
    assert onnx_verify.PICTURE_MARKERS == ("<|image_start|>", "<|image_end|>")
    assert namespace["collapse"]([1, 9, 9, 9, 2, 9, 3], 9) == [1, 9, 2, 9, 3]
    assert namespace["expand"]([1, 9, 2], 9, [7, 9, 8]) == [1, 7, 9, 8, 2]


def test_a_picture_row_needs_its_placeholder_and_soft_tokens():
    with pytest.raises(ValueError, match="placeholder"):
        onnx_verify.OnnxTextBackend(folder=Path("f"), images=({"path": "p", "sha256": "s"},))


def test_the_render_mode_renders_a_picture_row_as_tune_did(runs, tmp_path):
    folder = _vl_folder(tmp_path)
    pictures = _pictures(tmp_path)
    probe = onnx_verify.OnnxRenderingProbe(
        model=folder,
        reference=str(_reference(tmp_path)),
        images=tuple(pictures),
        template="{{ the template tune used }}",
    )
    seen: list[dict[str, Any]] = []
    real_run = probe._run

    def recording(env, source, spec, events, sections=False):
        rows, found = real_run(env, source, spec, events, sections)
        seen.append({"spec": spec, "rows": rows})
        return rows, found

    probe._run = recording
    comparison = probe.observe(["which bean", "which leaf"])
    assert comparison.agrees and comparison.compared == 2, comparison
    runtime, reference = seen
    assert runtime["spec"]["images"] == pictures and "template" not in runtime["spec"]
    assert reference["spec"]["template"] == "{{ the template tune used }}"
    assert [r["rendered"].split()[:2] for r in runtime["rows"]] == [["<bos><u>", "<image>"]] * 2


def test_a_rendering_check_that_drops_the_picture_disagrees(runs, tmp_path, monkeypatch):
    folder = _vl_folder(tmp_path)
    # The reference renders the turn with the template only for a picture row; without it,
    # its text turn has no placeholder and the ids differ.
    probe = onnx_verify.OnnxRenderingProbe(
        model=folder,
        reference=str(_reference(tmp_path)),
        images=tuple(_pictures(tmp_path)),
        template="t",
    )
    real_run = probe._run

    def without_template(env, source, spec, events, sections=False):
        return real_run(env, source, {k: v for k, v in spec.items() if k != "template"}, events)

    monkeypatch.setattr(probe, "_run", without_template)
    comparison = probe.observe(["which bean", "which leaf"])
    assert not comparison.agrees


@pytest.mark.parametrize(
    "resize, said",
    [
        ({"smart_resize": 1}, "keeps each picture's aspect and size (smart_resize)"),
        ({"height": 384}, "resizes each to 384 x 512"),
    ],
)
def test_a_folder_whose_processor_is_not_trainings_is_refused(tmp_path, resize, said):
    folder = _vl_folder(tmp_path, **resize)
    refused = onnx_verify.picture_refusal(folder, "lfm2.5-vl")
    assert refused is not None and said in refused and "512 x 512, straight" in refused


def test_a_folder_with_the_trained_processor_takes_pictures(tmp_path):
    assert onnx_verify.picture_refusal(_vl_folder(tmp_path), "lfm2.5-vl") is None


def test_a_folder_without_a_vision_model_or_a_picture_family_is_refused(tmp_path):
    assert (
        onnx_verify.picture_refusal(_folder(tmp_path / "text"), "gemma-3-text")
        == onnx_verify.PICTURES_REFUSAL
    )
    other = onnx_verify.picture_refusal(_vl_folder(tmp_path / "other"), "gemma-3-text")
    assert other is not None and "gemma-3-text" in other
    unreadable = _vl_folder(tmp_path / "unreadable")
    (unreadable / "processor_config.json").write_text("{", encoding="utf-8")
    said = onnx_verify.picture_refusal(unreadable, "lfm2.5-vl")
    assert said is not None and "could not be read" in said
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / GENAI_CONFIG).write_text("{", encoding="utf-8")
    said = onnx_verify.picture_refusal(broken, "lfm2.5-vl")
    assert said is not None and "could not be read" in said


def _vl_reference(tmp_path: Path) -> Path:
    from test_lfm_vl import _vl_checkpoint

    from litetune.llm_images import processor_digests

    reference = _vl_checkpoint(tmp_path)
    # LFM2.5-VL-450M's shapes, which its folder is checked against.
    shapes = {"hidden_size": 1024, "num_hidden_layers": 16}
    config = {"model_type": "lfm2_vl", "text_config": shapes}
    (reference / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (reference / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, EOS]}), encoding="utf-8"
    )
    # Its markers and soft token at the ids the fake processor gives them (`REFERENCE_AROUND`),
    # and the record's digests of the files as they now are.
    _reference_tokenizer(reference)
    sidecar = json.loads((reference / "litetune.json").read_text(encoding="utf-8"))
    sidecar["images"]["processor_sha256"] = processor_digests(reference)
    (reference / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return reference


def _reference_tokenizer(
    reference: Path,
    names: tuple[str, str, str] = ("<|image_start|>", "<image>", "<|image_end|>"),
    ids: tuple[int, int, int] = REFERENCE_AROUND,
) -> None:
    added = [{"id": i, "content": n, "special": True} for n, i in zip(names, ids, strict=True)]
    (reference / "tokenizer.json").write_text(json.dumps({"added_tokens": added}), encoding="utf-8")


def _picture_split(tmp_path: Path) -> Path:
    from test_llm_images_verify import _split as split

    return split(tmp_path, n=3)


def test_verify_builds_the_onnx_pair_for_pictures_with_what_tune_trained(tmp_path):
    folder = _vl_folder(tmp_path)
    reference = _vl_reference(tmp_path)
    request = _request(tmp_path, model=folder, reference=reference)
    pictures = verify_module.PictureInputs(
        images=tuple(_pictures(tmp_path)),
        template="the template",
        vision_tokens=256,
        template_sha256="a" * 64,
    )
    pair = verify_module.build_backends(request, None, pictures)
    candidate, reference_side, rendering = pair.candidate, pair.reference, pair.rendering
    assert isinstance(candidate, onnx_verify.OnnxTextBackend)
    assert candidate.images == pictures.images and candidate.image_token == "<image>"
    assert candidate.vision_tokens == 256
    assert reference_side.env is envs.TRAIN_VISION
    assert reference_side.images == pictures.images and reference_side.template == "the template"
    assert reference_side.vision_tokens == 256
    assert isinstance(rendering, onnx_verify.OnnxRenderingProbe)
    assert rendering.reference_env is envs.TRAIN_VISION
    assert rendering.images == pictures.images and rendering.template == "the template"
    text = verify_module.build_backends(_request(tmp_path / "t", model=_folder(tmp_path / "t")))
    assert text.reference.env is envs.TRAIN and text.reference.images is None
    assert text.candidate.images is None and text.rendering.images is None


def test_verify_measures_a_vl_folder_on_pictures(runs, tmp_path):
    from litetune.llm_images import LFM25_VL_450M

    folder, reference = _vl_folder(tmp_path), _vl_reference(tmp_path)
    request = _request(tmp_path, model=folder, reference=reference, data=_picture_split(tmp_path))
    split = verify_module.load_split(request.data)
    assert split.images is not None and len(split.images) == 3
    pair = BackendPair(
        candidate=onnx_verify.OnnxTextBackend(
            folder=folder,
            images=tuple({"path": str(i.file), "sha256": i.sha256} for i in split.images),
            image_token=LFM25_VL_450M.image_token,
            vision_tokens=4,
            reference_around=REFERENCE_AROUND,
        ),
        reference=FakeBackend(
            texts=["t10.<end_of_turn>"] * 3, prompt_mode=PromptMode.RUNTIME_RENDERED
        ),
    )
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    manifest = result.manifest
    # Measured (the fake's answers are not the labels, so no quality verdict is reached).
    assert result.status is Status.UNMEASURED, manifest["checks"]
    checks = {c["name"]: c["outcome"] for c in manifest["checks"]}
    assert checks[verify_module.PICTURES_CHECK] == "passed"
    engine = manifest["measurements"]["candidate"]["engine"]
    assert [r["image_tokens"] for r in engine["per_row"]] == [4, 4, 4]
    limitations = manifest["limitations"]
    assert onnx_verify.PICTURES_COMPARED.format(tokens=256) in limitations
    assert verify_module.PICTURE_PREFILL_UNCHECKED not in limitations
    assert verify_module.PICTURES_COMPARED.format(tokens=256) not in limitations
    assert manifest["harness"]["pictures"]["candidate_vision_backend"] == "cpu"


def test_a_cpu_picture_run_names_no_litert_lm_thread_setting(runs, tmp_path):
    # PICTURE_THREADS is about litert-lm's Engine; an ONNX folder's vision model runs on the
    # folder's provider, said by its own limitation.
    from litetune.llm_images import LFM25_VL_450M

    folder, reference = _vl_folder(tmp_path), _vl_reference(tmp_path)
    request = _request(tmp_path, model=folder, reference=reference, data=_picture_split(tmp_path))
    split = verify_module.load_split(request.data)
    assert split.images is not None
    pair = BackendPair(
        candidate=onnx_verify.OnnxTextBackend(
            folder=folder,
            images=tuple({"path": str(i.file), "sha256": i.sha256} for i in split.images),
            image_token=LFM25_VL_450M.image_token,
            vision_tokens=4,
            reference_around=REFERENCE_AROUND,
        ),
        reference=FakeBackend(
            texts=["t10.<end_of_turn>"] * 3, prompt_mode=PromptMode.RUNTIME_RENDERED
        ),
    )
    manifest = run_verify(request, EventStream(echo_json=False), backends=pair).manifest
    assert not [t for t in manifest["limitations"] if "litert-lm 0.18.0's Engine" in t]
    assert verify_module.PICTURE_BACKEND_UNKNOWN not in manifest["limitations"]
    engine = manifest["measurements"]["candidate"]["engine"]
    assert engine["vision_execution_provider"] == "cpu"


def test_a_folder_whose_vision_model_reads_another_processor_is_refused(tmp_path):
    # The runtime reads the processor the vision model names; a straight 512 x 512 file beside
    # it is not the one a picture would go through.
    folder = _vl_folder(tmp_path)
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    config["model"]["vision"]["config_filename"] = "other_processor.json"
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (folder / "other_processor.json").write_text(
        json.dumps(_resize(smart_resize=1)), encoding="utf-8"
    )
    refused = onnx_verify.picture_refusal(folder, "lfm2.5-vl")
    assert refused is not None and "names no vision model reading processor_config.json" in (
        refused
    )


@pytest.mark.parametrize(
    "processor",
    [
        {"processor": None},
        {"processor": {"transforms": ["not a step"]}},
        {"processor": {"transforms": [{"operation": {"type": "Resize", "attrs": "bad"}}]}},
        ["not", "an", "object"],
    ],
)
def test_a_processor_of_another_shape_is_refused_not_raised(tmp_path, processor):
    folder = _vl_folder(tmp_path)
    (folder / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    with pytest.raises(ValueError):
        onnx_convert.picture_size_of(folder)
    refused = onnx_verify.picture_refusal(folder, "lfm2.5-vl")
    assert refused is not None and "could not be read" in refused


def test_a_processor_of_another_shape_fails_the_harness(tmp_path):
    folder = _vl_folder(tmp_path)
    (folder / "processor_config.json").write_text(json.dumps({"processor": None}), "utf-8")
    request = _request(
        tmp_path, model=folder, reference=_vl_reference(tmp_path), data=_picture_split(tmp_path)
    )
    result = run_verify(request, EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "could not be read" in _detail(result, "candidate")


@pytest.mark.parametrize("vision", [[{"webgpu": {}}], [{"cuda": {}}]])
def test_a_folder_whose_sessions_are_on_different_providers_is_refused(tmp_path, vision):
    # A CPU decoder beside a vision model opened on a GPU: run as a CPU folder, it would send
    # every picture through the GPU.
    folder = _vl_folder(tmp_path)
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    config["model"]["vision"]["session_options"]["provider_options"] = vision
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    assert onnx_convert.provider_of(folder) is None
    providers = onnx_convert.session_providers(folder)
    assert providers is not None and providers["decoder"] == "cpu"
    assert providers["vision"] == next(iter(vision[0]))
    result = run_verify(_request(tmp_path, model=folder, backend="cpu"), EventStream())
    assert result.status is Status.FAILED_HARNESS
    said = _detail(result, "candidate")
    assert said.startswith("this folder's genai_config.json opens its sessions on different")
    assert f"vision: {next(iter(vision[0]))}" in said and "decoder: no provider" in said


@pytest.mark.parametrize("provider", ["cpu", "cuda", "webgpu"])
def test_a_folder_whose_sessions_agree_runs_on_their_provider(tmp_path, provider):
    folder = _folder(tmp_path, family="lfm2.5-vl", provider=provider, processor=_resize())
    assert onnx_convert.provider_of(folder) == provider
    # Each session by name, the vision model's on the folder's provider (WebGPU's among them).
    assert onnx_convert.session_providers(folder) == {
        "decoder": provider,
        "vision": provider,
        "embedding": provider,
    }


def test_verify_refuses_pictures_for_a_folder_resized_unlike_training(tmp_path):
    folder = _vl_folder(tmp_path, smart_resize=1)
    request = _request(
        tmp_path, model=folder, reference=_vl_reference(tmp_path), data=_picture_split(tmp_path)
    )
    result = run_verify(request, EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "smart_resize" in _detail(result, "candidate")


def _configs(tmp_path: Path) -> list[dict[str, Any]]:
    return [e for e in _og_log(tmp_path) if "config_folder" in e]


def test_a_gpu_vl_folder_is_rendered_from_a_twin_that_names_no_provider(runs, tmp_path):
    folder = _folder(tmp_path, family="lfm2.5-vl", provider="webgpu", processor=_resize())
    probe = onnx_verify.OnnxRenderingProbe(
        model=folder,
        reference=str(_reference(tmp_path)),
        images=tuple(_pictures(tmp_path)),
        template="t",
    )
    assert probe.observe(["which bean", "which leaf"]).agrees
    (seen,) = _configs(tmp_path)
    assert seen["config_folder"] != str(folder)
    assert seen["options"] == {"decoder": [{"webgpu": {}}], "vision": [], "embedding": []}
    assert seen["files"] == sorted(p.name for p in folder.iterdir())
    # The twin is gone once the script is, and the folder itself is as it was.
    assert not Path(seen["config_folder"]).exists()
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    assert config["model"]["vision"]["session_options"]["provider_options"] == [{"webgpu": {}}]
    calls = [c["call"] for c in _calls(tmp_path)]
    assert calls[:3] == ["Config", "clear_providers", "Model"]


@pytest.mark.parametrize("provider", ["cpu", "webgpu"])
def test_a_text_folder_or_a_cpu_vl_folder_is_rendered_from_itself(runs, tmp_path, provider):
    folders = [
        _folder(tmp_path / "text", provider=provider),
        _folder(tmp_path / "vl", family="lfm2.5-vl", processor=_resize()),
    ]
    for folder in folders:
        probe = onnx_verify.OnnxRenderingProbe(model=folder, reference=str(_reference(tmp_path)))
        probe.observe(["which bean"])
    assert [c["config_folder"] for c in _configs(tmp_path)] == [str(f) for f in folders]


# ---------------------------------------------------------------------------
# A picture's markers held to the reference's ids, not the folder's own
# ---------------------------------------------------------------------------


def test_a_folder_whose_markers_sit_on_other_ids_than_the_references_is_not_run(runs, tmp_path):
    # The folder's processor writes its `<|image_start|>` and `<|image_end|>` where its own
    # tokenizer puts them (15 and 13 here); the reference's are the other way round.
    backend = _picture_backend(_vl_folder(tmp_path), _pictures(tmp_path), around=(13, 396, 15))
    out = backend.generate(["which bean"])
    assert out[0].harness_error is not None
    assert "the rendering gives [8, 13, 396, 15, 5, 11]" in out[0].harness_error
    assert not [c for c in _calls(tmp_path) if c["call"] == "set_inputs"]


def test_a_folder_whose_soft_token_is_not_the_references_is_not_run(runs, tmp_path):
    backend = _picture_backend(_vl_folder(tmp_path), _pictures(tmp_path), around=(15, 395, 13))
    out = backend.generate(["which bean"])
    assert out[0].harness_error is not None and "395" in out[0].harness_error


def test_the_references_ids_are_read_in_order_and_each_once(tmp_path):
    _reference_tokenizer(tmp_path, ("<img>", "<IMG_CONTEXT>", "</img>"), (7, 9, 8))
    assert onnx_verify.reference_picture_ids(str(tmp_path), ["</img>", "<img>"]) == ((8, 7), None)
    ids, unread = onnx_verify.reference_picture_ids(str(tmp_path), ["<img>", "<image>"])
    assert ids is None and "does not name <image> once" in str(unread)
    twice = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    twice["added_tokens"].append({"id": 10, "content": "<img>"})
    (tmp_path / "tokenizer.json").write_text(json.dumps(twice), encoding="utf-8")
    ids, unread = onnx_verify.reference_picture_ids(str(tmp_path), ["<img>"])
    assert ids is None and "does not name <img> once" in str(unread)
    ids, unread = onnx_verify.reference_picture_ids("org/not-here", ["<img>"])
    assert ids is None and "could not be read" in str(unread)


@pytest.mark.parametrize(
    "base, names",
    [
        ("LiquidAI/LFM2.5-VL-450M", ("<|image_start|>", "<image>", "<|image_end|>")),
        (
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            ("<global-img>", "<image>", "<fake_token_around_image>"),
        ),
        ("OpenGVLab/InternVL3-1B-hf", ("<img>", "<IMG_CONTEXT>", "</img>")),
    ],
)
def test_verify_reads_each_familys_markers_under_the_checkpoints_own_names(tmp_path, base, names):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "litetune.json").write_text(json.dumps({"base_model": base}), encoding="utf-8")
    _reference_tokenizer(reference, names, (101, 102, 103))
    request = _request(tmp_path, model=_vl_folder(tmp_path), reference=reference)
    assert verify_module._reference_around(request) == ((101, 102, 103), None)
    _reference_tokenizer(reference, ("<a>", "<b>", "<c>"), (101, 102, 103))
    around, unread = verify_module._reference_around(request)
    assert around is None and names[0] in str(unread)


def test_verify_hands_the_candidate_the_references_ids_around_a_picture(tmp_path):
    folder = _vl_folder(tmp_path)
    request = _request(tmp_path, model=folder, reference=_vl_reference(tmp_path))
    pictures = verify_module.PictureInputs(
        images=tuple(_pictures(tmp_path)),
        template="the template",
        vision_tokens=256,
        template_sha256="a" * 64,
    )
    candidate = verify_module.build_backends(request, None, pictures).candidate
    assert isinstance(candidate, onnx_verify.OnnxTextBackend)
    assert candidate.reference_around == REFERENCE_AROUND
    # Read from the reference each time, not the fake processor's ids.
    _reference_tokenizer(Path(request.reference), ids=(31, 32, 33))
    candidate = verify_module.build_backends(request, None, pictures).candidate
    assert isinstance(candidate, onnx_verify.OnnxTextBackend)
    assert candidate.reference_around == (31, 32, 33)


def test_verify_refuses_pictures_where_the_references_markers_cannot_be_read(tmp_path):
    folder = _vl_folder(tmp_path)
    reference = _vl_reference(tmp_path)
    _reference_tokenizer(reference, ("<a>", "<b>", "<c>"))
    sidecar = json.loads((reference / "litetune.json").read_text(encoding="utf-8"))
    from litetune.llm_images import processor_digests

    sidecar["images"]["processor_sha256"] = processor_digests(reference)
    (reference / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    request = _request(tmp_path, model=folder, reference=reference, data=_picture_split(tmp_path))
    result = run_verify(request, EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "does not name <|image_start|>" in _detail(result, "candidate")


# A tokenizer.json nested past the interpreter's recursion limit: as unreadable as one that is not
# JSON, said the same way, not a RecursionError.
_DEEP_JSON = "[" * 100_000 + "]" * 100_000


def test_a_reference_tokenizer_nested_too_deeply_is_unread_not_a_crash(tmp_path):
    (tmp_path / "tokenizer.json").write_text(_DEEP_JSON, encoding="utf-8")
    ids, unread = onnx_verify.reference_picture_ids(str(tmp_path), ["<img>"])
    assert ids is None and "could not be read" in str(unread)


def test_verify_refuses_a_reference_tokenizer_nested_too_deeply(tmp_path):
    folder = _vl_folder(tmp_path)
    reference = _vl_reference(tmp_path)
    (reference / "tokenizer.json").write_text(_DEEP_JSON, encoding="utf-8")
    from litetune.llm_images import processor_digests

    sidecar = json.loads((reference / "litetune.json").read_text(encoding="utf-8"))
    sidecar["images"]["processor_sha256"] = processor_digests(reference)
    (reference / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    request = _request(tmp_path, model=folder, reference=reference, data=_picture_split(tmp_path))
    around, unread = verify_module._reference_around(request)
    assert around is None and "could not be read" in str(unread)
    result = run_verify(request, EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "could not be read" in _detail(result, "candidate")


# ---------------------------------------------------------------------------
# The tool path
# ---------------------------------------------------------------------------

DECLARATIONS = [
    {
        "type": "function",
        "function": {
            "name": "set_alarm",
            "description": "Set an alarm",
            "parameters": {
                "type": "object",
                "properties": {"time": {"type": "string", "description": "HH:MM"}},
                "required": ["time"],
            },
        },
    }
]
CALL = "<start_function_call>call:set_alarm{time:<escape>07:00<escape>}<end_function_call>"


class _Texts(onnx_verify.OnnxTextBackend):
    """The text backend answering what a test gives it, a string or a harness error each row."""

    answers: list[str | Exception] = []

    def generate(self, prompts, events=None):
        return [
            Generation(i, p, harness_error=str(a))
            if isinstance(a, Exception)
            else Generation(i, p, text=a, returncode=0)
            for i, (p, a) in enumerate(zip(prompts, self.answers, strict=True))
        ]


def _tool_backend(answers: list[str | Exception]) -> onnx_verify.OnnxToolPathBackend:
    text = _Texts(folder=Path("f"), declarations=DECLARATIONS)
    text.answers = answers
    return onnx_verify.OnnxToolPathBackend(
        model=Path("f"), declarations=DECLARATIONS, text=text, wire="functiongemma"
    )


def test_each_reply_is_read_as_calls_by_the_familys_format():
    backend = _tool_backend([CALL, "No alarm needed.", CALL.replace("<escape>}", "")])
    gens = backend.generate(["a", "b", "c"])
    rows = backend.rows["unconstrained"]
    assert [r.calls for r in rows[:2]] == [
        ({"name": "set_alarm", "arguments": {"time": "07:00"}},),
        (),
    ]
    assert rows[2].kind == "parse" and rows[2].refused
    assert [g.text for g in gens] == [CALL, "No alarm needed.", CALL.replace("<escape>}", "")]
    assert backend.scores_structurally
    assert sorted(backend.rows) == ["unconstrained"]
    assert backend.unavailable == {"constrained": onnx_verify.GRAMMAR_UNAVAILABLE}
    described = backend.describe()
    assert described["path"] == "tool path"
    assert described["calls_read_by"] == onnx_verify.CALLS_READ_BY
    assert described["engine"] == onnx_verify.ENGINE


def test_a_row_the_runtime_could_not_answer_leaves_the_mode_unmeasured():
    backend = _tool_backend([CALL, RuntimeError("out of memory"), CALL])
    gens = backend.generate(["a", "b", "c"])
    assert backend.rows == {}
    assert all(g.harness_error is not None for g in gens)
    assert "out of memory" in backend.unavailable["unconstrained"]


def test_a_run_that_never_started_keeps_its_own_reason():
    backend = _tool_backend([RuntimeError("no env"), RuntimeError("no env")])
    gens = backend.generate(["a", "b"])
    assert [g.harness_error for g in gens] == ["no env", "no env"]
    assert backend.rows == {}


class _EndedBadly(_Texts):
    """Every row answered, then the batch exited non-zero."""

    def generate(self, prompts, events=None):
        return [
            Generation(i, p, text=a, returncode=0, stderr="boom", batch_returncode=-11)
            for i, (p, a) in enumerate(zip(prompts, self.answers, strict=True))
        ]


def test_a_batch_that_ended_badly_after_its_last_row_still_says_so():
    text = _EndedBadly(folder=Path("f"), declarations=DECLARATIONS)
    text.answers = [CALL, "No."]
    backend = onnx_verify.OnnxToolPathBackend(
        model=Path("f"), declarations=DECLARATIONS, text=text, wire="functiongemma"
    )
    gens = backend.generate(["a", "b"])
    assert [(g.batch_returncode, g.stderr) for g in gens] == [(-11, "boom")] * 2
    assert [g.text for g in gens] == [CALL, "No."]


def test_the_tool_backend_needs_its_familys_call_format():
    text = _Texts(folder=Path("f"), declarations=DECLARATIONS)
    text.answers = [CALL]
    backend = onnx_verify.OnnxToolPathBackend(model=Path("f"), declarations=DECLARATIONS, text=text)
    with pytest.raises(ValueError, match="call format"):
        backend.generate(["a"])


def test_the_tool_backend_needs_a_text_backend_given_the_declarations():
    backend = onnx_verify.OnnxToolPathBackend(model=Path("f"), declarations=DECLARATIONS)
    with pytest.raises(ValueError, match="text backend"):
        backend.generate(["a"])
    text = onnx_verify.OnnxTextBackend(folder=Path("f"))
    backend = onnx_verify.OnnxToolPathBackend(model=Path("f"), declarations=DECLARATIONS, text=text)
    with pytest.raises(ValueError, match="given declarations"):
        backend.generate(["a"])


def test_every_prompt_is_rendered_with_the_declarations_an_app_hands_over(runs, tmp_path):
    backend = onnx_verify.OnnxTextBackend(folder=_folder(tmp_path), declarations=DECLARATIONS)
    gens = backend.generate(["hi there", "Card lost"])
    assert all(g.ok for g in gens)
    rendered = [e for e in _calls(tmp_path) if e["call"] == "apply_chat_template"]
    assert [e["tools"] for e in rendered] == [DECLARATIONS, DECLARATIONS]


def test_a_text_prompt_is_rendered_with_no_declarations(runs, tmp_path):
    backend = onnx_verify.OnnxTextBackend(folder=_folder(tmp_path))
    backend.generate(["hi there"])
    assert not [e for e in _calls(tmp_path) if e["call"] == "apply_chat_template"]


def test_the_rendering_check_renders_the_declarations_on_both_sides(runs, tmp_path):
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path)), declarations=DECLARATIONS
    )
    probe.observe(["hi there"])
    rendered = [e for e in _calls(tmp_path) if e["call"] == "apply_chat_template"]
    assert [e["tools"] for e in rendered] == [DECLARATIONS]


def test_a_family_whose_calls_litetune_reads_is_not_refused_for_its_declarations(tmp_path):
    reference = _reference(tmp_path, base_model="google/functiongemma-270m-it")
    request = _request(tmp_path, reference=reference)
    folder = onnx_convert.onnx_folder(Path(request.model))
    assert folder is not None
    assert verify_module._onnx_refusal(request, folder) is None
    request = _request(
        tmp_path, model=request.model, reference=reference, declarations=Path("tools.json")
    )
    assert verify_module._onnx_refusal(request, folder) is None


def test_the_tool_path_candidate_is_built_for_a_run_with_declarations(tmp_path):
    reference = _reference(tmp_path, base_model="google/functiongemma-270m-it")
    request = _request(tmp_path, reference=reference)
    pair = verify_module._onnx_backends(request, None, DECLARATIONS)
    assert isinstance(pair.candidate, onnx_verify.OnnxToolPathBackend)
    assert pair.candidate.wire == "functiongemma"
    assert pair.candidate.text is not None
    assert pair.candidate.text.declarations == DECLARATIONS
    assert pair.reference.declarations == DECLARATIONS
    assert pair.rendering is not None and pair.rendering.declarations == DECLARATIONS
    text = verify_module._onnx_backends(request, None, None)
    assert isinstance(text.candidate, onnx_verify.OnnxTextBackend)


class _Versioned(_Texts):
    @property
    def runtime_version(self) -> str | None:
        return "0.20.0"


def test_an_onnx_tool_path_carries_no_litert_lm_source_caveat():
    from litetune.toolpath import GRAMMAR_OFF_BY_DEFAULT_IN, ToolPathBackend

    assert onnx_verify.OnnxToolPathBackend.grammar_default_read_from is None
    assert ToolPathBackend.grammar_default_read_from == GRAMMAR_OFF_BY_DEFAULT_IN
    said: list[str] = []
    run = types.SimpleNamespace(limitation=said.append)
    # A version the runtime reports, as a real run's does: a caveat read from litert-lm's source
    # would differ from it, and is still not said.
    text = _Versioned(folder=Path("f"), declarations=DECLARATIONS)
    text.answers = [CALL]
    backend = onnx_verify.OnnxToolPathBackend(
        model=Path("f"), declarations=DECLARATIONS, text=text, wire="functiongemma"
    )
    backend.generate(["a"])
    assert backend.runtime_version == "0.20.0"
    verify_module._runtime_version_limitation(run, backend)
    assert said == []


# ---- proposed tests (coverage review) ----

_HF_LOGS_TOOLS = r"""
import json as _json, os as _os
_orig_act = _Tok.apply_chat_template
def _logged_act(self, messages, *a, **kw):
    with open(_os.environ["FAKE_OG_LOG"], "a", encoding="utf-8") as f:
        f.write(_json.dumps({"call": "hf_apply_chat_template", "tools": kw.get("tools")}) + "\n")
    return _orig_act(self, messages, *a, **kw)
_Tok.apply_chat_template = _logged_act
"""


def test_the_reference_side_of_the_rendering_check_gets_the_declarations(runs, tmp_path, shim):
    with (shim / "transformers" / "__init__.py").open("a", encoding="utf-8") as f:
        f.write(_HF_LOGS_TOOLS)
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path)), declarations=DECLARATIONS
    )
    probe.observe(["hi there"])
    hf = [e for e in _calls(tmp_path) if e["call"] == "hf_apply_chat_template"]
    assert hf and all(e["tools"] == DECLARATIONS for e in hf)


def test_a_call_inside_a_closed_think_block_is_not_read_as_a_call():
    backend = _tool_backend(
        ["<think>\n" + CALL + "\n</think>\nNo alarm.", "<think>x</think>" + CALL]
    )
    backend.generate(["a", "b"])
    rows = backend.rows["unconstrained"]
    assert rows[0].calls == ()
    assert rows[1].calls == ({"name": "set_alarm", "arguments": {"time": "07:00"}},)


def test_build_backends_measures_an_onnx_folder_through_the_tool_path(tmp_path):
    reference = _reference(tmp_path, base_model="google/functiongemma-270m-it")
    request = _request(tmp_path, reference=reference, prompt_mode=PromptMode.RUNTIME_RENDERED)
    pair = verify_module.build_backends(request, DECLARATIONS)
    assert isinstance(pair.candidate, onnx_verify.OnnxToolPathBackend)
    assert pair.candidate.text.declarations == DECLARATIONS


def test_a_tool_path_run_records_no_unconsumed_stop_token_for_an_onnx_folder(tmp_path):
    # Its text is decoded with special tokens kept, as the text path's is, so a stop token at the
    # end of a reply is the one it generated, not one a runtime failed to consume.
    rows_ = [
        {"prompt": f"p{i}", "target": {"name": "set_alarm", "args": {"time": "07:00"}}}
        for i in range(4)
    ]
    split = tmp_path / "heldout.jsonl"
    split.write_text("\n".join(json.dumps(r) for r in rows_) + "\n", encoding="utf-8")
    folder = _folder(tmp_path, family="functiongemma")
    text = _Texts(folder=folder, declarations=DECLARATIONS)
    text.answers = [CALL + "<end_of_turn>"] * len(rows_)
    candidate = onnx_verify.OnnxToolPathBackend(
        model=folder, declarations=DECLARATIONS, text=text, wire="functiongemma"
    )
    request = VerifyRequest(
        model=folder,
        reference="google/functiongemma-270m-it",
        data=split,
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    reference = FakeBackend(
        model="google/functiongemma-270m-it",
        texts=[CALL] * len(rows_),
        prompt_mode=PromptMode.RUNTIME_RENDERED,
    )
    result = run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))
    assert result.status is not Status.ERROR, [
        c for c in result.manifest["checks"] if c.get("outcome") != "passed"
    ]
    trimmed = result.manifest["measurements"]["candidate"]["terminators_trimmed"]
    assert trimmed["generations_trimmed"] == len(rows_)
    assert not any("did not consume" in t for t in result.manifest["limitations"])
    assert any("CPU execution provider" in t for t in result.manifest["limitations"])
    # What an app has to set to get the text the calls were read from is said in the report.
    assert onnx_verify.CALLS_READ_BY in result.manifest["limitations"]
    # The text backend's caveats reach the report through the tool path too.
    said = result.manifest["limitations"]
    assert any("did not report which onnxruntime-genai" in t for t in said)
    assert result.manifest["tool_path"]["default_established_on"] is None


# ---------------------------------------------------------------------------
# Folders mobius built (`onnx_mobius`): Gemma 4 and Nemotron 3.5 Bolt
# ---------------------------------------------------------------------------

BOLT_FAMILY = "nemotron-3.5-bolt-e2b"


def _mobius_folder(tmp_path: Path, takes_audio: bool = True, soft_tokens: int = 280) -> Path:
    from test_onnx_convert import FEATURE_EXTRACTOR, write_mobius_folder

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir(parents=True)
    config: dict[str, Any] = {"vision_config": {}, "audio_config": {} if takes_audio else None}
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"feature_extractor": FEATURE_EXTRACTOR}), encoding="utf-8"
    )
    folder = tmp_path / "mobius"
    folder.mkdir()
    write_mobius_folder(folder, checkpoint, "cpu", soft_tokens)
    return folder


def test_a_mobius_folder_is_taken_for_pictures_when_its_processor_gives_the_trained_budget(
    tmp_path,
):
    assert onnx_verify.picture_refusal(_mobius_folder(tmp_path), BOLT_FAMILY) is None
    other = _mobius_folder(tmp_path / "x", soft_tokens=70)
    said = onnx_verify.picture_refusal(other, BOLT_FAMILY) or ""
    assert "[16, 70, 3]" in said and "Convert the checkpoint again" in said
    # The builder's check is not asked of it: Bolt has no PICTURE_SIZES entry.
    assert BOLT_FAMILY not in onnx_convert.PICTURE_SIZES


def test_a_mobius_folder_naming_another_picture_processor_is_refused(tmp_path):
    folder = _mobius_folder(tmp_path)
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    config["model"]["vision"]["config_filename"] = "processor_config.json"
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    said = onnx_verify.picture_refusal(folder, BOLT_FAMILY) or ""
    assert "no vision model reading image_processor.json" in said


def test_a_mobius_folder_is_taken_for_audio_when_its_features_are_the_reference_s(tmp_path):
    folder = _mobius_folder(tmp_path)
    reference = tmp_path / "ckpt"
    assert onnx_verify.audio_refusal(folder, BOLT_FAMILY, str(reference)) is None
    processor = json.loads((reference / "processor_config.json").read_text(encoding="utf-8"))
    processor["feature_extractor"]["feature_size"] = 80
    (reference / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    said = onnx_verify.audio_refusal(folder, BOLT_FAMILY, str(reference)) or ""
    assert "feature_size 128 (the checkpoint's: 80)" in said


def test_audio_is_refused_on_a_folder_whose_family_has_no_onnx_audio_path(tmp_path):
    folder = _mobius_folder(tmp_path)
    said = onnx_verify.audio_refusal(folder, "gemma-3-text", str(tmp_path / "ckpt"))
    assert said == onnx_verify.AUDIO_REFUSAL.format(
        why="is of gemma-3-text, for which `convert onnx` builds no audio model"
    )
    said = onnx_verify.audio_refusal(folder, "gemma-4-31b", str(tmp_path / "ckpt")) or ""
    assert "is of gemma-4-31b" in said


def _clips(tmp_path: Path, n: int = 2) -> list[dict[str, str]]:
    out = []
    for i in range(n):
        path = tmp_path / "clips" / f"{i}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"clip {i}".encode())
        out.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return out


def _trained(media: str, form: tuple[str, str] | None) -> onnx_verify.TrainedIds:
    return onnx_verify.TrainedIds(
        reference="ref",
        env=envs.TRAIN_AUDIO,
        template="the trained template",
        media=media,  # type: ignore[arg-type]
        form=form,
    )


def _audio_backend(folder: Path, clips, trained: onnx_verify.TrainedIds | None):
    return onnx_verify.OnnxTextBackend(
        folder=folder,
        decode=DecodeConfig(max_tokens=8),
        audios=tuple(clips),
        audio_token="<audio>",
        reference_audio_around=(15, 397, 13),
        trained_ids=trained,
    )


def test_an_audio_row_goes_through_the_folders_processor_held_to_the_declared_wrap(
    runs, tmp_path, monkeypatch
):
    # The fake tokenizers split on spaces, so the declared wrap carries one after it.
    monkeypatch.setenv("FAKE_OG_WRAP", "1")
    folder = _mobius_folder(tmp_path)
    clips = _clips(tmp_path)
    backend = _audio_backend(folder, clips, _trained("audio", ("<audio>", "<nl> <audio> <nl> ")))
    out = backend.generate(["which word", "which digit"])
    assert [g.text for g in out] == ["t10.<end_of_turn>"] * 2, out
    calls = _calls(tmp_path)
    assert [c["paths"] for c in calls if c["call"] == "Audios.open"] == [[c["path"]] for c in clips]
    assert all(c["audios"] and not c["images"] for c in calls if c["call"] == "processor")
    # The reference's ids were read in its own environment, before the runtime ran.
    assert [r[0] for r in runs][:2] == ["train-audio", "onnx-runtime"]
    rows = backend.describe()["per_row"]
    assert [r["audio_tokens"] for r in rows] == [4, 4]
    assert backend.describe()["audio_tokens"] == [4, 4]


def test_an_audio_row_whose_wrap_is_not_declared_is_not_measured(runs, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_OG_WRAP", "1")
    backend = _audio_backend(_mobius_folder(tmp_path), _clips(tmp_path), _trained("audio", None))
    out = backend.generate(["which word", "which digit"])
    assert all(g.harness_error and "around its clip" in g.harness_error for g in out), out


def test_a_picture_row_the_runtime_wraps_otherwise_than_training_is_not_measured(
    runs, tmp_path, monkeypatch
):
    # Pictures declare no wrap: the folder's template is to make the runtime's the trained ids.
    monkeypatch.setenv("FAKE_OG_WRAP", "1")
    backend = onnx_verify.OnnxTextBackend(
        folder=_mobius_folder(tmp_path),
        decode=DecodeConfig(max_tokens=8),
        images=tuple(_pictures(tmp_path)),
        image_token="<image>",
        vision_tokens=4,
        reference_around=REFERENCE_AROUND,
        trained_ids=_trained("picture", None),
    )
    out = backend.generate(["which bean", "which leaf"])
    assert all(g.harness_error and "around its picture" in g.harness_error for g in out), out
    monkeypatch.delenv("FAKE_OG_WRAP")
    out = backend.generate(["which bean", "which leaf"])
    assert all(g.ok for g in out), out


def test_an_onnx_candidate_takes_pictures_or_clips_not_both(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        onnx_verify.OnnxTextBackend(
            folder=tmp_path,
            images=tuple(_pictures(tmp_path)),
            image_token="<image>",
            vision_tokens=4,
            reference_around=REFERENCE_AROUND,
            audios=tuple(_clips(tmp_path)),
            audio_token="<audio>",
            reference_audio_around=(15, 397, 13),
        )
    with pytest.raises(ValueError, match="placeholder and the ids around it"):
        onnx_verify.OnnxTextBackend(folder=tmp_path, audios=tuple(_clips(tmp_path)))


def test_the_audio_limitation_names_the_runtime_s_wrap_for_a_mobius_family():
    said = onnx_verify.audio_compared(BOLT_FAMILY)
    assert "'\\n\\n' before and '\\n\\n' after" in said
    assert "gemma4_multimodal_processor.cpp:219" in said


def test_a_folder_without_its_convert_json_is_read_as_the_reference_s_family(tmp_path):
    # The audio limitation, as the refusals before it, names the wrap of the family the folder
    # is taken for, not none.
    from litetune import onnx_convert

    folder = _mobius_folder(tmp_path)
    (folder / "convert.json").unlink(missing_ok=True)
    onnx = onnx_convert.onnx_folder(folder)
    assert onnx is not None and onnx.family is None
    reference = _reference(tmp_path, base_model="nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16")
    request = _request(tmp_path, model=folder, reference=reference)
    family = verify_module._onnx_family(onnx, request)
    assert family == BOLT_FAMILY
    assert "'\\n\\n' before and '\\n\\n' after" in onnx_verify.audio_compared(family)


def test_a_mobius_folder_s_ids_are_held_to_the_reference_s_with_only_the_audio_wrap_declared(
    tmp_path,
):
    reference = _reference(tmp_path, base_model="nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16")
    request = _request(tmp_path, reference=reference)
    audio = verify_module.AudioInputs(
        clips=tuple(_clips(tmp_path)),
        template="audio template",
        template_sha256="a",
        tokens_differ=0,
    )
    pictures = verify_module.PictureInputs(
        images=tuple(_pictures(tmp_path)),
        template="picture template",
        vision_tokens=280,
        template_sha256="p",
    )
    heard = verify_module._trained_ids(request, None, audio, envs.TRAIN_AUDIO)
    assert heard == onnx_verify.TrainedIds(
        reference=str(reference),
        env=envs.TRAIN_AUDIO,
        template="audio template",
        media="audio",
        form=("<|audio|>", "\n\n<|audio|>\n\n"),
    )
    seen = verify_module._trained_ids(request, pictures, None, envs.TRAIN_VISION)
    assert seen is not None and seen.media == "picture" and seen.form is None
    assert seen.template == "picture template"
    assert verify_module._trained_ids(request, None, None, envs.TRAIN) is None
    # A family the builder builds keeps its processor held to the folder's own rendering.
    (tmp_path / "lfm").mkdir()
    lfm = _reference(tmp_path / "lfm", base_model="LiquidAI/LFM2.5-VL-450M")
    other = _request(tmp_path / "lfm", reference=lfm)
    assert verify_module._trained_ids(other, pictures, None, envs.TRAIN_VISION) is None
    # And the rendering check's reference writes the folder's bare picture part.
    assert verify_module._own_image_form(request, pictures) == ("\n\n<|image|>\n\n", "<|image|>")


def test_a_clip_that_is_not_the_splits_is_not_sent(runs, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_OG_WRAP", "1")
    clips = _clips(tmp_path)
    clips[1] = {**clips[1], "sha256": "0" * 64}
    backend = _audio_backend(
        _mobius_folder(tmp_path), clips, _trained("audio", ("<audio>", "<nl> <audio> <nl> "))
    )
    out = backend.generate(["which word", "which digit"])
    assert out[0].harness_error is None
    assert "not the one the split names" in (out[1].harness_error or "")
    assert [c["paths"] for c in _calls(tmp_path) if c["call"] == "Audios.open"] == [
        [clips[0]["path"]]
    ]


def test_a_mobius_picture_given_fewer_soft_tokens_than_its_budget_is_not_unlike_training(
    runs, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_OG_IMAGE_TOKENS", "3")
    backend = onnx_verify.OnnxTextBackend(
        folder=_mobius_folder(tmp_path),
        decode=DecodeConfig(max_tokens=8),
        images=tuple(_pictures(tmp_path)),
        image_token="<image>",
        vision_tokens=4,
        reference_around=REFERENCE_AROUND,
        trained_ids=_trained("picture", None),
    )
    backend.generate(["which bean", "which leaf"])
    assert backend.describe()["image_tokens_unlike_training"] == []
    said = onnx_verify.limitations(backend)
    assert not any("pictures more soft tokens" in t for t in said)
    assert any("at most 4 soft tokens" in t and "not compared" in t for t in said)
    monkeypatch.setenv("FAKE_OG_IMAGE_TOKENS", "5")
    backend.generate(["which bean", "which leaf"])
    assert backend.describe()["image_tokens_unlike_training"] == [0, 1]
    assert any("more soft tokens than the 4 at most" in t for t in onnx_verify.limitations(backend))


def _audio_reference(tmp_path: Path, names: tuple[str, str, str]) -> Path:
    """A Gemma 4 checkpoint `tune` trained on audio rows, whose processor_config.json computes
    the features the mobius folder's does and whose tokenizer.json names `names`."""
    from llm_audio_fixtures import write_audio_checkpoint
    from test_onnx_convert import FEATURE_EXTRACTOR

    from litetune.llm_images import processor_digests

    reference = write_audio_checkpoint(tmp_path / "tuned" / "model")
    (reference / "config.json").write_text(
        json.dumps({"vision_config": {}, "audio_config": {}}), encoding="utf-8"
    )
    (reference / "processor_config.json").write_text(
        json.dumps({"feature_extractor": FEATURE_EXTRACTOR}), encoding="utf-8"
    )
    _reference_tokenizer(reference, names, (255999, 258881, 258882))
    sidecar = json.loads((reference / "litetune.json").read_text(encoding="utf-8"))
    sidecar["audio"]["processor_sha256"] = processor_digests(reference)
    (reference / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return reference


def _audio_onnx_request(
    tmp_path: Path, names: tuple[str, str, str], provider: str = "cpu", **kwargs: Any
) -> VerifyRequest:
    from test_llm_audio_verify import _split as audio_split
    from test_onnx_convert import write_mobius_folder

    reference = _audio_reference(tmp_path, names)
    folder = tmp_path / "mobius"
    folder.mkdir()
    write_mobius_folder(folder, reference, provider)
    return _request(
        tmp_path, model=folder, reference=reference, data=audio_split(tmp_path, n=2), **kwargs
    )


GEMMA4_AUDIO_NAMES = (llm_audio.START_OF_AUDIO, llm_audio.AUDIO_TOKEN, llm_audio.END_OF_AUDIO)


def test_verify_refuses_audio_where_the_references_audio_markers_cannot_be_read(tmp_path):
    # The folder's processor is held to the reference's ids around each clip: a reference whose
    # tokenizer.json does not name Gemma 4's audio markers gives none to hold it to.
    names = ("<|image_start|>", llm_audio.AUDIO_TOKEN, llm_audio.END_OF_AUDIO)
    request = _audio_onnx_request(tmp_path, names)
    assert onnx_verify.audio_refusal(Path(request.model), "gemma-4-e2b", request.reference) is None
    result = run_verify(request, EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert f"does not name {llm_audio.START_OF_AUDIO}" in _detail(result, "candidate")


def test_an_onnx_folder_is_not_held_to_litert_lms_cpu_audio_backend(tmp_path, monkeypatch):
    from llm_image_fixtures import pin_template

    pin_template(monkeypatch)
    request = _audio_onnx_request(tmp_path, GEMMA4_AUDIO_NAMES, "webgpu", backend="gpu")
    rendered = PromptMode.RUNTIME_RENDERED
    pair = BackendPair(
        candidate=FakeBackend(texts=["yes", "no"], prompt_mode=rendered),
        reference=FakeBackend(texts=["yes", "no"], prompt_mode=rendered),
    )
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    # The folder runs its audio model on the provider it was built for; the LiteRT-LM rule
    # that refuses a non-CPU backend for clips is not its.
    audio = next(c for c in result.manifest["checks"] if c["name"] == verify_module.AUDIO_CHECK)
    assert audio["outcome"] == "passed", audio
    assert "pass --backend cpu" not in json.dumps(result.manifest["checks"])
    # Its audio model runs on the folder's provider, not on LiteRT-LM's CPU audio backend.
    assert audio["observed"]["audio_backend"] == "webgpu", audio


# The ids decode step: its own budget, and ids kept on disk until it succeeds (2026-12-26: a
# WebGPU split generated 1,000 rows for three hours, then lost them to a 300 s decode limit).


class _Notes:
    def __init__(self) -> None:
        self.notes: list[str] = []

    def note(self, message: str, **_: Any) -> None:
        self.notes.append(message)


def _timed_runs(runs, monkeypatch, fail_decode: list[bool], generate=None):
    """`runs`, recording each call's timeout; the decode script raises TimeoutExpired while
    `fail_decode[0]` is true; `generate`, when given, replaces the generation script's run."""
    real = envs.StageEnv.run
    timeouts: list[tuple[str, int]] = []

    def run(self, args, timeout: int = 3600, env=None):
        script = Path(args[1]).name
        timeouts.append((script, timeout))
        if script == onnx_verify.DECODE_SCRIPT_NAME and fail_decode[0]:
            runs.append([self.name, *args])
            raise subprocess.TimeoutExpired(args, timeout, stderr="slow import")
        if script == onnx_verify.SCRIPT_NAME and generate is not None:
            runs.append([self.name, *args])
            return generate(self, args, timeout)
        return real(self, args, timeout=timeout, env=env)

    monkeypatch.setattr(envs.StageEnv, "run", run)
    return timeouts


def _kept_root() -> Path:
    return envs.litetune_cache_root() / onnx_verify.KEPT_GENERATIONS


def _kept() -> list[Path]:
    root = _kept_root()
    return (
        sorted(p for p in root.iterdir() if (p / onnx_verify.KEPT_MARKER).is_file())
        if root.exists()
        else []
    )


def _which(runs) -> list[str]:
    return [c[0] for c in runs]


def test_the_decode_step_gets_a_budget_for_the_whole_split(runs, monkeypatch, tmp_path):
    timeouts = _timed_runs(runs, monkeypatch, [False])
    prompts = [f"p{i}" for i in range(5)]
    _generate(_folder(tmp_path), prompts)
    decode = [t for s, t in timeouts if s == onnx_verify.DECODE_SCRIPT_NAME]
    assert decode == [onnx_verify.decode_budget(len(prompts))]
    assert decode[0] > onnx_verify.OnnxTextBackend(folder=tmp_path).timeout_s
    assert onnx_verify.decode_budget(1000) == 3800


def test_a_failed_decode_keeps_the_ids_and_the_next_run_decodes_them_without_generating(
    runs, monkeypatch, tmp_path
):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    gens, _ = _generate(folder, ["hi there", "Card lost"])
    assert all(g.harness_error is not None for g in gens)
    [kept] = _kept()
    assert f"kept in {kept}" in (gens[0].harness_error or "")
    assert f"within {onnx_verify.decode_budget(2)}s" in (
        gens[0].harness_error or ""
    )  # the budget and the stderr are said
    assert "slow import" in (gens[0].harness_error or "")

    # A second failed decode keeps them still, and does not generate.
    runs.clear()
    gens, _ = _generate(folder, ["hi there", "Card lost"])
    assert _which(runs) == ["train"] and f"kept in {kept}" in (gens[0].harness_error or "")

    fail[0] = False
    runs.clear()
    notes = _Notes()
    backend = onnx_verify.OnnxTextBackend(folder=folder)
    gens = backend.generate(["hi there", "Card lost"], notes)
    assert [g.text for g in gens] == ["t10.<end_of_turn>"] * 2 and all(g.ok for g in gens)
    assert _which(runs) == ["train"]  # only the decode ran
    described = backend.describe()
    assert described["per_row"][0]["ids"] == [10, 11, EOS]
    assert described["run_report"]["eos_token_id"] == [1, EOS]  # the kept report came along
    reused = described["generations_reused"]
    assert reused is not None and reused["from"] == str(kept) and reused["made_at"]
    assert any(
        "generations were made by an earlier run" in t for t in onnx_verify.limitations(backend)
    )
    assert any("generated earlier" in n and str(kept) in n for n in notes.notes)
    assert not any(": generating" in n for n in notes.notes)
    assert _kept() == [] and not kept.exists()  # decoded, so nothing is kept any more


def test_a_run_that_generated_says_it_reused_nothing(runs, tmp_path):
    gens, backend = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].ok and backend.describe()["generations_reused"] is None


@pytest.mark.parametrize(
    "change",
    [
        "prompts",
        "max_tokens",
        "declarations",
        "a file's content",
        "a large file's mtime",
        "a new file",
        "the script",
        "the environment",
        "the host",
    ],
)
def test_kept_ids_are_not_reused_when_what_decides_them_changes(
    runs, monkeypatch, tmp_path, change
):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    monkeypatch.setattr(onnx_verify, "KEY_HASHED_BYTES", 64)
    big = folder / "model.onnx.data"
    big.write_bytes(b"w" * 100)
    _generate(folder, ["hi there"])
    assert len(_kept()) == 1
    fail[0] = False
    runs.clear()
    prompts, kwargs = ["hi there"], {}
    if change == "prompts":
        prompts = ["something else"]
    elif change == "max_tokens":
        kwargs = {"decode": DecodeConfig(max_tokens=8)}
    elif change == "declarations":
        kwargs = {"declarations": ('{"name": "f"}',)}
    elif change == "a file's content":
        config = folder / "genai_config.json"
        config.write_text(config.read_text(encoding="utf-8") + " ", encoding="utf-8")
    elif change == "a large file's mtime":
        os.utime(big, ns=(1, 1))
    elif change == "a new file":
        (folder / "extra.json").write_text("{}", encoding="utf-8")
    elif change == "the script":
        monkeypatch.setattr(
            onnx_verify, "RUNTIME_SCRIPT", onnx_verify.RUNTIME_SCRIPT + "\n# changed\n"
        )
    elif change == "the environment":
        monkeypatch.setattr(envs.StageEnv, "identity", property(lambda self: "another"))
    elif change == "the host":
        monkeypatch.setattr(onnx_verify, "_host", lambda: "another-host")
    backend = onnx_verify.OnnxTextBackend(folder=folder, **kwargs)
    backend.generate(prompts)
    assert _which(runs)[0] == "onnx-runtime"


def test_kept_ids_are_reused_under_another_spelling_of_the_folder_and_past_a_dotfile(
    runs, monkeypatch, tmp_path
):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    (folder / ".DS_Store").write_bytes(b"finder")
    fail[0] = False
    runs.clear()
    monkeypatch.chdir(folder.parent)
    gens, _ = _generate(Path(".") / folder.name, ["hi there"])
    assert gens[0].ok and _which(runs) == ["train"]


def test_a_kept_folder_without_its_marker_is_generated_again(runs, monkeypatch, tmp_path):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    [kept] = _kept()
    (kept / onnx_verify.KEPT_MARKER).unlink()
    fail[0] = False
    runs.clear()
    gens, _ = _generate(folder, ["hi there"])
    assert gens[0].ok and _which(runs) == ["onnx-runtime", "train"]


@pytest.mark.parametrize("broken", ["rows", "about"])
def test_kept_ids_that_cannot_be_read_are_generated_again_not_raised(
    runs, monkeypatch, tmp_path, broken
):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    [kept] = _kept()
    if broken == "rows":
        (kept / "generations.jsonl").unlink()
    else:
        (kept / onnx_verify.KEPT_ABOUT).write_text("not json", encoding="utf-8")
    fail[0] = False
    runs.clear()
    gens, backend = _generate(folder, ["hi there"])
    assert gens[0].ok and _which(runs) == ["onnx-runtime", "train"]
    assert backend.describe()["generations_reused"] is None


def test_a_generation_that_ran_out_of_time_is_not_kept(runs, monkeypatch, tmp_path):
    def generate(self, args, timeout):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        Path(spec["out"]).write_text(
            json.dumps({"index": 0, "ids": [10, EOS], "stop": "eos", "prompt_tokens": 3}) + "\n",
            encoding="utf-8",
        )
        raise subprocess.TimeoutExpired(args, timeout, stderr="slow")

    _timed_runs(runs, monkeypatch, [True], generate=generate)
    gens, _ = _generate(_folder(tmp_path), ["a", "b"])
    assert _kept() == []
    assert all("kept in" not in (g.harness_error or "") for g in gens)


def test_a_generation_that_wrote_every_row_then_exited_non_zero_is_kept_with_its_status(
    runs, monkeypatch, tmp_path
):
    real = envs.StageEnv.run

    def generate(self, args, timeout):
        done = real(self, args, timeout=timeout)
        return subprocess.CompletedProcess(args, -11, done.stdout, "crashed at teardown")

    fail = [True]
    _timed_runs(runs, monkeypatch, fail, generate=generate)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    [kept] = _kept()
    about = json.loads((kept / onnx_verify.KEPT_ABOUT).read_text(encoding="utf-8"))
    assert about["returncode"] == -11 and "crashed at teardown" in about["stderr"]
    fail[0] = False
    runs.clear()
    first, _ = _generate(folder, ["hi there"])
    assert _which(runs) == ["train"]
    # The reuse scores the rows as the first run would have: the status is replayed, not hidden.
    _timed_runs(runs, monkeypatch, [False], generate=generate)
    again, _ = _generate(_folder(tmp_path / "other"), ["hi there"])
    assert [g.text for g in first] == [g.text for g in again]
    assert [g.ok for g in first] == [g.ok for g in again]
    assert [g.batch_returncode for g in first] == [g.batch_returncode for g in again] == [-11]
    assert "crashed at teardown" in first[0].stderr


def test_a_run_that_found_no_gpu_keeps_nothing(runs, monkeypatch, tmp_path, caplog):
    def generate(self, args, timeout):
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        Path(spec["report"]).write_text(
            json.dumps({"versions": {}, "eos_token_id": [EOS], "gpu_unavailable": "no GPU"}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, "", "")

    _timed_runs(runs, monkeypatch, [False], generate=generate)
    backend = onnx_verify.OnnxTextBackend(
        folder=_folder(tmp_path, provider="webgpu"), provider="webgpu", env=envs.ONNX_RUNTIME_WEBGPU
    )
    with caplog.at_level(logging.WARNING, logger="litetune.onnx_verify"):
        backend.generate(["a"])
    assert not _kept_root().exists() or list(_kept_root().iterdir()) == []
    # Nothing was attempted, so there is no failed copy to warn about.
    assert "could not keep" not in caplog.text


def test_a_cache_that_cannot_be_written_neither_fails_the_run_nor_promises_kept_ids(
    runs, monkeypatch, tmp_path
):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(blocker))
    fail = [False]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    gens, _ = _generate(folder, ["hi"])
    assert gens[0].ok
    fail[0] = True
    gens, _ = _generate(folder, ["hi"])
    said = gens[0].harness_error or ""
    assert "kept in" not in said and "could not be kept" in said


def test_a_successful_split_keeps_its_ids_until_decoded_and_nothing_after(
    runs, monkeypatch, tmp_path
):
    seen: list[list[Path]] = []
    real = envs.StageEnv.run

    def run(self, args, timeout: int = 3600, env=None):
        if Path(args[1]).name == onnx_verify.DECODE_SCRIPT_NAME:
            seen.append(_kept())
        return real(self, args, timeout=timeout, env=env)

    monkeypatch.setattr(envs.StageEnv, "run", run)
    gens, _ = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].ok
    assert len(seen) == 1 and len(seen[0]) == 1  # kept while the decode ran
    assert _kept() == [] and (not _kept_root().exists() or list(_kept_root().iterdir()) == [])


def test_a_miss_says_kept_generations_exist_that_are_not_this_splits(runs, monkeypatch, tmp_path):
    fail = [True]
    _timed_runs(runs, monkeypatch, fail)
    folder = _folder(tmp_path)
    _generate(folder, ["hi there"])
    fail[0] = False
    notes = _Notes()
    onnx_verify.OnnxTextBackend(folder=folder).generate(["other"], notes)
    assert any("none of them this split's" in n for n in notes.notes)


# ---------------------------------------------------------------------------
# Rows with a video: its frames as pictures, through one processor call
# ---------------------------------------------------------------------------


def _videos(tmp_path: Path, counts: tuple[int, ...] = (3, 2)) -> list[dict[str, Any]]:
    from llm_video_fixtures import write_video

    from litetune import llm_video

    out = []
    for seed, count in enumerate(counts, start=1):
        path, sha = write_video(tmp_path / "split", count=count, seed=seed)
        out.append(llm_video.video_entry(path, sha, llm_video.SMOLVLM2_500M_VIDEO))
    return out


def _frame_paths(entry: dict[str, Any]) -> list[str]:
    manifest = json.loads(Path(entry["path"]).read_text(encoding="utf-8"))
    folder = Path(entry["path"]).resolve().parent
    return [str(folder / f["image"]) for f in manifest["frames"]]


def test_a_video_row_goes_through_the_folders_processor_as_its_frames_in_order(runs, tmp_path):
    videos = _videos(tmp_path)
    backend = _picture_backend(_vl_folder(tmp_path), videos)
    out = backend.generate(["what moves first", "what moves last"])
    assert [g.text for g in out] == ["t10.<end_of_turn>"] * 2, out
    calls = _calls(tmp_path)
    # Each row's frames, in the manifest's order, in one call.
    assert [c["paths"] for c in calls if c["call"] == "Images.open"] == [
        _frame_paths(v) for v in videos
    ]
    rows = backend.describe()["per_row"]
    assert [r["frames"] for r in rows] == [3, 2]
    assert [r["image_tokens"] for r in rows] == [3 * 4, 2 * 4]
    assert backend.describe()["image_tokens_unlike_training"] == []
    assert not any("soft tokens" in t for t in onnx_verify.limitations(backend))


def test_a_video_row_is_rendered_as_its_turn_with_an_image_part_a_frame(runs, tmp_path):
    from litetune import llm_video

    (video,) = _videos(tmp_path, (3,))
    probe = onnx_verify.OnnxRenderingProbe(
        model=_vl_folder(tmp_path),
        reference=str(_reference(tmp_path)),
        images=(video,),
        template="{{ the template tune used }}",
    )
    seen: list[dict[str, Any]] = []
    real_run = probe._run

    def recording(env, source, spec, events, sections=False):
        rows, found = real_run(env, source, spec, events, sections)
        seen.append({"spec": spec, "rows": rows})
        return rows, found

    probe._run = recording
    comparison = probe.observe(["what moves first"])
    assert comparison.agrees and comparison.compared == 1, comparison
    runtime, reference = seen
    assert runtime["spec"]["images"] == [video]
    assert reference["spec"]["videos"] == [video]
    rendered = runtime["rows"][0]["rendered"]
    assert rendered.split().count("<image>") == 3
    turn, _ = llm_video.entry_turn("what moves first", video)
    assert rendered.split()[1:3] == turn[0]["text"].split()[:2]


def test_frames_given_other_soft_tokens_than_training_are_said_per_frame(
    runs, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_OG_IMAGE_TOKENS", "3")
    backend = _picture_backend(_vl_folder(tmp_path), _videos(tmp_path))
    backend.generate(["what moves first", "what moves last"])
    assert backend.describe()["image_tokens_unlike_training"] == [0, 1]
    said = [t for t in onnx_verify.limitations(backend) if "soft tokens" in t]
    assert said and "row 0: 9 for 3 frames" in said[0] and "row 1: 6 for 2 frames" in said[0]


def test_a_video_whose_frame_changed_is_not_sent(runs, tmp_path):
    videos = _videos(tmp_path)
    (Path(_frame_paths(videos[1])[0])).write_bytes(b"other")
    out = _picture_backend(_vl_folder(tmp_path), videos).generate(["a", "b"])
    assert out[0].harness_error is None
    assert out[1].harness_error is not None and "the video manifest" in out[1].harness_error
    assert len([c for c in _calls(tmp_path) if c["call"] == "Images.open"]) == 1


@pytest.mark.parametrize(
    "tokens, frames, unlike", [(12, 3, False), (4, 3, True), (12, None, True), (4, None, False)]
)
def test_a_rows_soft_tokens_are_held_to_its_frames_each(tokens, frames, unlike):
    backend = _picture_backend(Path("f"), [{"path": "p", "sha256": "s"}])
    assert backend.unlike_training(tokens, frames) is unlike


def test_a_runtime_row_whose_frames_are_unreadable_is_a_fault(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"index": 0, "ids": [10, EOS], "stop": "eos", "prompt_tokens": 9, "frames": 3},
        {"index": 1, "ids": [10, EOS], "stop": "eos", "prompt_tokens": 9, "frames": 0},
        {"index": 2, "ids": [10, EOS], "stop": "eos", "prompt_tokens": 9, "frames": "3"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    parsed, faults = onnx_verify.parse_rows(path)
    assert parsed[0].frames == 3 and parsed[0].as_dict()["frames"] == 3
    assert set(faults) == {1, 2} and "frames unreadably" in faults[1]


@pytest.mark.parametrize(
    "observed, refused",
    [
        (None, "records no passed 'onnx own layout' check"),
        ({"vision_batch": 16, "max_frames": None}, "recorded exported for 16 pictures in one run"),
        ({"vision_batch": 64, "max_frames": 64}, None),
    ],
)
def test_verify_sends_a_folder_a_video_only_where_its_record_takes_the_frames(
    tmp_path, observed, refused
):
    from test_llm_video_verify import _reference as video_reference
    from test_llm_video_verify import _split as video_split

    checks = (
        ()
        if observed is None
        else ({"name": "onnx own layout", "outcome": "passed", "detail": "", "observed": observed},)
    )
    folder = _folder(
        tmp_path, family="smolvlm2", identity="SmolVLM2-500M", processor=_resize(), checks=checks
    )
    request = _request(
        tmp_path, model=folder, reference=video_reference(tmp_path), data=video_split(tmp_path)
    )
    result = run_verify(request, EventStream())
    candidate = [c for c in result.manifest["checks"] if c["name"] == "candidate"]
    if refused is None:
        assert not any("carry videos" in c["detail"] for c in candidate), candidate
    else:
        assert result.status is Status.FAILED_HARNESS
        assert candidate and refused in candidate[-1]["detail"], result.manifest["checks"]
        assert candidate[-1]["detail"].startswith("the held-out rows carry videos")
