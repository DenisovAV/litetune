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
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeBackend, buildable_here, mark_provisioned

from litetune import cli, envs, onnx_convert, onnx_verify
from litetune import verify as verify_module
from litetune.evaluate import DecodeConfig, Generation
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
    """Answers [10, 11, EOS]; "ramble" never stops; "quit" is done after one token."""

    def __init__(self, model, params):
        self.max_length = params.options["max_length"]
        self.prompt = 0
        self.out = []
        self.kind = "answer"

    def append_tokens(self, ids):
        self.prompt = len([int(i) for i in ids])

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
    for package, source in (("onnxruntime_genai", _FAKE_OG), ("transformers", _FAKE_TRANSFORMERS)):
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
    return [json.loads(line)["options"] for line in log.read_text(encoding="utf-8").splitlines()]


def _folder(
    tmp_path: Path,
    report: bool = True,
    search: dict | None = None,
    eos: Any = (1, EOS),
    family: str = "gemma-3-text",
) -> Path:
    folder = tmp_path / "onnx" / "fp32"
    folder.mkdir(parents=True)
    model: dict[str, Any] = {"decoder": {"sliding_window": {"window_size": 512}}}
    if eos is not None:
        model["eos_token_id"] = list(eos)
    config = {"model": model, "search": search if search is not None else GEMMA_SEARCH}
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.onnx").write_bytes(b"graph")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    if report:
        files, _ = real_folder_digests(folder)
        written = OnnxFolderReport(
            recipe="fp32",
            family=family,
            identity="gemma-3-270m-it",
            prompt_mode="runtime_rendered",
            outcome="passed",
            checks=(),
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
        )
        (folder / REPORT_NAME).write_text(json.dumps(written.as_dict()), encoding="utf-8")
    return folder


def _reference(tmp_path: Path, eos: Any = (1, EOS), **record: Any) -> Path:
    ref = tmp_path / "ref"
    ref.mkdir(exist_ok=True)
    (ref / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}), encoding="utf-8")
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


def test_the_rendering_check_takes_no_tools():
    with pytest.raises(ValueError, match="without tools"):
        onnx_verify.OnnxRenderingProbe(model=Path("f"), reference="r", declarations=[{}])


def test_the_render_mode_writes_rows_the_rendering_check_compares(runs, tmp_path):
    probe = onnx_verify.OnnxRenderingProbe(
        model=_folder(tmp_path), reference=str(_reference(tmp_path))
    )
    comparison = probe.observe(["hi there", "Card lost"])
    assert comparison.agrees and comparison.compared == 2 and comparison.prefill_sent == 0
    assert comparison.check().outcome.value == "passed"
    assert [c[0] for c in runs] == ["onnx-runtime", "train"]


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
        "convert_json_matches": True,
        "report_problem": None,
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


# ---------------------------------------------------------------------------
# Refused before anything runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, said",
    [
        ({"backend": "gpu"}, "--backend gpu: an ONNX folder is measured on"),
        ({"backend": "npu"}, "--backend npu: an ONNX folder is measured on"),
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
    # No ONNX folder is built from Gemma 4 (`convert onnx` takes Gemma 3, Qwen 3 and Qwen 2.5);
    # one that said so would still be refused for the clips.
    reference = _reference(tmp_path, base_model="google/gemma-4-E2B-it")
    folder = _folder(tmp_path, family="gemma-4-e2b")
    result = run_verify(
        _request(tmp_path, model=folder, data=data, reference=reference), EventStream()
    )
    assert result.status is Status.FAILED_HARNESS
    assert _detail(result, "candidate") == verify_module.ONNX_AUDIO
