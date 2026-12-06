"""`verify` of a folder onnxruntime-genai loads (`litetune.onnx_verify` and its hooks in
`litetune.verify`).

The runtime script runs for real, with the host interpreter, against a fake `onnxruntime_genai`
and `tokenizers` on `PYTHONPATH` (`_SHIM`): its rendering, search options, token cap, eos
handling, per-row errors and decoding are exercised as written. The reference side of the
rendering check runs `rendering._REFERENCE_SCRIPT` for real against a fake `transformers` that
renders as the fake runtime does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend, buildable_here, mark_provisioned

from litetune import envs, onnx_verify
from litetune import verify as verify_module
from litetune.evaluate import DecodeConfig, Generation
from litetune.events import EventStream
from litetune.onnx_convert import GENAI_CONFIG, ONNX_SCHEMA, REPORT_NAME, folder_digests
from litetune.prompt_mode import PromptMode
from litetune.verify import BackendPair, Status, VerifyRequest, run_verify

EOS = 106
PROMPTS = ["What is my balance?", "Card lost", "Exchange rate"]

# A user turn as both fakes render it, and the ids both encode it to.
_RENDER = """
def render_text(content):
    return "<bos><u>" + content + "</u><m>"


def encode_text(text):
    return [len(word) for word in text.split()]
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


class Model:
    def __init__(self, folder):
        self.folder = folder


class Tokenizer:
    def __init__(self, model):
        pass

    def apply_chat_template(self, messages, add_generation_prompt=False):
        content = json.loads(messages)[0]["content"]
        if "unrenderable" in content:
            raise RuntimeError("template failed")
        return render_text(content)

    def encode(self, text):
        return encode_text(text)


class GeneratorParams:
    def __init__(self, model):
        self.options = {}

    def set_search_options(self, **options):
        self.options = options
        _log({"options": options})


class Generator:
    """Answers [10, 11, EOS]; a prompt holding "ramble" never stops; "boom" raises."""

    def __init__(self, model, params):
        self.max_length = params.options["max_length"]
        self.prompt = 0
        self.out = []
        self.ramble = False

    def append_tokens(self, ids):
        ids = [int(i) for i in ids]
        if 4 in ids and len(ids) == 99:
            raise RuntimeError("never")
        self.prompt = len(ids)
        self.ramble = self.prompt > 6

    def is_done(self):
        if self.out and self.out[-1] == EOS:
            return True
        return self.prompt + len(self.out) >= self.max_length

    def generate_next_token(self):
        if self.ramble:
            self.out.append(7)
        else:
            self.out.append([10, 11, EOS][len(self.out)])

    def get_next_tokens(self):
        return [self.out[-1]]
'''
)

_FAKE_TOKENIZERS = r"""
class Tokenizer:
    @staticmethod
    def from_file(path):
        return Tokenizer()

    def decode(self, ids, skip_special_tokens=True):
        words = []
        for i in ids:
            if i == 106:
                if not skip_special_tokens:
                    words.append("<end_of_turn>")
            else:
                words.append(f"t{i}")
        return " ".join(words)
"""

_FAKE_TRANSFORMERS = (
    _RENDER
    + r"""

class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        return render_text(messages[0]["content"])

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": encode_text(text)}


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
        ("tokenizers", _FAKE_TOKENIZERS),
        ("transformers", _FAKE_TRANSFORMERS),
    ):
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text(source)
    return root


@pytest.fixture
def runs(monkeypatch, tmp_path, shim) -> list[list[str]]:
    """`StageEnv.run` running each script for real with the fakes on PYTHONPATH."""
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    calls: list[list[str]] = []
    log = tmp_path / "og.log"

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    def run(self, args, timeout: int = 3600, env=None) -> subprocess.CompletedProcess:
        calls.append([self.name, *args])
        assert args[0] == "python", args
        return subprocess.run(
            [sys.executable, *args[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": str(shim), "FAKE_OG_LOG": str(log)},
            check=False,
        )

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    monkeypatch.setattr(envs.StageEnv, "run", run)
    return calls


def _options(tmp_path: Path) -> list[dict[str, Any]]:
    log = tmp_path / "og.log"
    if not log.exists():
        return []
    return [json.loads(line)["options"] for line in log.read_text().splitlines()]


def _folder(tmp_path: Path, report: bool = True, search: dict | None = None) -> Path:
    folder = tmp_path / "onnx" / "fp32"
    folder.mkdir(parents=True)
    config = {
        "model": {
            "eos_token_id": [1, EOS],
            "decoder": {"sliding_window": {"window_size": 512}},
        },
        "search": search
        if search is not None
        else {"do_sample": True, "top_k": 64, "top_p": 0.95, "repetition_penalty": 1.0},
    }
    (folder / GENAI_CONFIG).write_text(json.dumps(config))
    (folder / "model.onnx").write_bytes(b"graph")
    (folder / "tokenizer.json").write_text("{}")
    if report:
        files, _ = folder_digests(folder)
        (folder / REPORT_NAME).write_text(
            json.dumps(
                {"schema": ONNX_SCHEMA, "family": "gemma-3-text", "recipe": "fp32", "files": files}
            )
        )
    return folder


def _reference(tmp_path: Path, **record: Any) -> Path:
    ref = tmp_path / "ref"
    ref.mkdir(exist_ok=True)
    (ref / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}))
    (ref / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, EOS]}))
    (ref / "litetune.json").write_text(
        json.dumps(
            {"base_model": "google/gemma-3-270m-it", "prompt_mode": "runtime_rendered", **record}
        )
    )
    return ref


def _rows(path: Path, prompts=PROMPTS, target: str = "t10 t11") -> Path:
    path.write_text("".join(json.dumps({"prompt": p, "target": target}) + "\n" for p in prompts))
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
# The runtime script
# ---------------------------------------------------------------------------


def _generate(
    folder: Path, prompts: list[str], max_tokens: int = 256
) -> tuple[list[Generation], onnx_verify.OnnxTextBackend]:
    backend = onnx_verify.OnnxTextBackend(folder=folder, decode=DecodeConfig(max_tokens=max_tokens))
    return backend.generate(prompts), backend


def test_each_row_is_rendered_as_an_app_does_and_decoded_with_its_special_tokens(runs, tmp_path):
    gens, backend = _generate(_folder(tmp_path), ["hi there", "Card lost"])
    assert [g.text for g in gens] == ["t10 t11 <end_of_turn>"] * 2
    assert all(g.ok for g in gens)
    # Greedy, no repetition penalty, and a KV capacity no smaller than the sliding window.
    options = _options(tmp_path)
    assert (
        options
        == [{"do_sample": False, "repetition_penalty": 1.0, "max_length": 1024, "batch_size": 1}]
        * 2
    )
    described = backend.describe()
    assert described["engine"] == "onnxruntime-genai" and described["backend"] == "cpu"
    assert described["stops"] == {"eos": 2}
    assert described["eos_token_id"] == [1, EOS]
    assert described["max_length_floor"] == 1024
    assert described["generation_settings_not_applied"] == {
        "do_sample": True,
        "top_k": 64,
        "top_p": 0.95,
    }
    assert "skip_special_tokens=False" in described["decoder"]


def test_the_token_cap_is_enforced_in_the_loop_and_the_stop_recorded(runs, tmp_path):
    gens, backend = _generate(_folder(tmp_path), ["a b c d e f g h"], max_tokens=5)
    assert gens[0].text == "t7 t7 t7 t7 t7"
    assert backend.describe()["stops"] == {"max_tokens": 1}
    assert backend.describe()["generated_tokens"] == 5
    assert backend.describe()["per_row"] == [
        {"index": 0, "stop": "max_tokens", "prompt_tokens": 8, "generated_tokens": 5}
    ]


def test_max_length_covers_a_long_prompt_and_the_cap(runs, tmp_path):
    long_prompt = " ".join(["w"] * 1200)
    _generate(_folder(tmp_path), [long_prompt], max_tokens=7)
    prompt_tokens = len(f"<bos><u>{long_prompt}</u><m>".split())
    assert _options(tmp_path)[0]["max_length"] == prompt_tokens + 7


def test_a_window_larger_than_the_floor_raises_the_floor(runs, tmp_path):
    folder = _folder(tmp_path)
    config = json.loads((folder / GENAI_CONFIG).read_text())
    config["model"]["decoder"]["sliding_window"]["window_size"] = 2048
    (folder / GENAI_CONFIG).write_text(json.dumps(config))
    _generate(folder, ["hi"])
    assert _options(tmp_path)[0]["max_length"] == 2048


def test_a_row_the_runtime_raises_on_is_not_scored_and_the_split_goes_on(runs, tmp_path):
    gens, _ = _generate(_folder(tmp_path), ["fine", "unrenderable prompt", "fine too"])
    assert gens[0].ok and gens[2].ok
    assert gens[1].harness_error is not None and "template failed" in gens[1].harness_error


def test_an_environment_that_cannot_be_built_is_not_a_model_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def provision(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("no network")

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    gens, _ = _generate(_folder(tmp_path), ["hi"])
    assert gens[0].harness_error is not None and "no network" in gens[0].harness_error


def test_the_render_mode_writes_rows_the_rendering_check_compares(runs, tmp_path):
    folder = _folder(tmp_path)
    probe = onnx_verify.OnnxRenderingProbe(model=folder, reference=str(_reference(tmp_path)))
    comparison = probe.observe(["hi there", "Card lost"])
    assert comparison.agrees and comparison.compared == 2
    assert comparison.prefill_sent == 0
    assert comparison.check().outcome.value == "passed"
    assert [c[0] for c in runs] == ["onnx-runtime", "train"]


def test_a_rendering_the_runtime_fails_on_fails_the_check(runs, tmp_path):
    folder = _folder(tmp_path)
    probe = onnx_verify.OnnxRenderingProbe(model=folder, reference=str(_reference(tmp_path)))
    comparison = probe.observe(["hi", "unrenderable"])
    assert not comparison.agrees
    assert comparison.mismatches[0].kind == "unrendered"
    assert comparison.check().outcome.value == "failed"


def test_settings_not_applied_name_only_what_an_app_would_get_differently():
    assert onnx_verify.settings_not_applied({"do_sample": False, "repetition_penalty": 1.1}) == {
        "repetition_penalty": 1.1
    }
    assert onnx_verify.settings_not_applied({"do_sample": False, "top_k": 50}) == {}
    assert onnx_verify.settings_not_applied(None) == {}


# ---------------------------------------------------------------------------
# verify, end to end
# ---------------------------------------------------------------------------


def _pair(tmp_path: Path, folder: Path, reference: Path, texts: list[str]) -> BackendPair:
    return BackendPair(
        candidate=onnx_verify.OnnxTextBackend(folder=folder),
        reference=FakeBackend(texts=texts, prompt_mode=PromptMode.RUNTIME_RENDERED),
        rendering=onnx_verify.OnnxRenderingProbe(model=folder, reference=str(reference)),
    )


def test_verify_measures_an_onnx_folder_against_the_reference(runs, tmp_path):
    folder, reference = _folder(tmp_path), _reference(tmp_path)
    rows = tmp_path / "rows.jsonl"
    request = _request(tmp_path, model=folder, reference=reference, dump_rows=rows)
    pair = _pair(tmp_path, folder, reference, ["t10 t11 <end_of_turn>"] * 3)
    result = run_verify(request, EventStream(echo_json=False), backends=pair)
    manifest = result.manifest
    assert result.status is Status.PASSED, manifest["checks"]
    assert manifest["harness"]["onnx"] == {
        "family": "gemma-3-text",
        "recipe": "fp32",
        "convert_json_matches": True,
    }
    assert manifest["model"]["kind"] == "onnx"
    assert set(manifest["model"]["files"]) == {GENAI_CONFIG, "model.onnx", "tokenizer.json"}
    assert manifest["harness"]["rendering_check"]["prompts_compared"] == 3
    assert manifest["quality"]["agreement_with_reference"]["value"] == 1.0
    candidate = manifest["measurements"]["candidate"]
    assert candidate["engine"]["engine"] == "onnxruntime-genai"
    assert candidate["decode_enforced"] is True
    limitations = " ".join(manifest["limitations"])
    assert "onnxruntime's CPU execution provider" in limitations
    assert "top_k=64" in limitations
    # The terminator is the stop token the runtime generated, not one it failed to consume.
    assert "the runtime did not consume" not in limitations
    assert "litert-lm's GPU backend" not in limitations
    assert manifest["rows_file"]["path"] == str(rows)
    assert len(rows.read_text().splitlines()) == 3


def test_a_folder_without_its_report_is_measured_and_says_so(runs, tmp_path):
    folder, reference = _folder(tmp_path, report=False), _reference(tmp_path)
    pair = _pair(tmp_path, folder, reference, ["t10 t11 <end_of_turn>"] * 3)
    result = run_verify(
        _request(tmp_path, model=folder, reference=reference), EventStream(), backends=pair
    )
    assert result.status is Status.PASSED, result.manifest["checks"]
    assert result.manifest["harness"]["onnx"]["convert_json_matches"] is False
    assert any("has no convert.json" in t for t in result.manifest["limitations"])


def test_a_different_answer_is_scored_against_the_candidate(runs, tmp_path):
    folder, reference = _folder(tmp_path), _reference(tmp_path)
    pair = _pair(tmp_path, folder, reference, ["t10 t11 <end_of_turn>", "t9 <end_of_turn>", "t9"])
    result = run_verify(
        _request(tmp_path, model=folder, reference=reference), EventStream(), backends=pair
    )
    quality = result.manifest["quality"]
    assert quality["candidate"]["exact_match"]["value"] == 1.0
    assert quality["reference"]["exact_match"]["value"] == pytest.approx(1 / 3)


def test_the_real_backends_for_a_folder_are_onnx_and_the_reference_is_transformers(tmp_path):
    folder = _folder(tmp_path)
    request = _request(tmp_path, model=folder, prompt_mode=PromptMode.RUNTIME_RENDERED)
    pair = verify_module.build_backends(request)
    assert isinstance(pair.candidate, onnx_verify.OnnxTextBackend)
    assert isinstance(pair.rendering, onnx_verify.OnnxRenderingProbe)
    assert pair.rendering.runtime_env is envs.ONNX_RUNTIME
    assert pair.reference.name == "transformers"


# ---------------------------------------------------------------------------
# Refused before anything runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, said",
    [
        ({"backend": "gpu"}, "--backend gpu: an ONNX folder is measured on"),
        ({"backend": "npu"}, "--backend npu: an ONNX folder is measured on"),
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


def test_a_split_with_pictures_is_refused(tmp_path):
    picture = tmp_path / "p.png"
    picture.write_bytes(b"\x89PNG\r\n\x1a\n")
    import hashlib

    digest = hashlib.sha256(picture.read_bytes()).hexdigest()
    data = tmp_path / "pictures.jsonl"
    data.write_text(
        json.dumps(
            {"prompt": "what is it", "target": "x", "image": "p.png", "image_sha256": digest}
        )
        + "\n"
    )
    result = run_verify(_request(tmp_path, data=data), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == onnx_verify.PICTURES_REFUSAL


def test_a_prerendered_measurement_is_refused(tmp_path):
    reference = _reference(tmp_path, prompt_mode="prerendered")
    result = run_verify(_request(tmp_path, reference=reference), EventStream())
    assert result.status is Status.FAILED_HARNESS
    assert "prerendered" in _detail(result, verify_module.CONTRACT_CHECK)
