"""`convert onnx` (`litetune.onnx_convert`), driven against a stand-in for
`StageEnv.run` (`FakeRun`) that writes what onnxruntime-genai's model builder writes -- the
genai_config.json with a `search` block, the graph, and the tokenizer files the builder re-saves
through `AutoTokenizer.save_pretrained`, which kept a tuned checkpoint's absolute `vocab_file`
(2026-12-06) -- and answers the probe script. The probe script itself runs for real against a
fake `onnxruntime_genai` and `transformers` in `test_the_probe_script_*`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned

from litetune import cli, envs, int4_onnx, onnx_convert, onnx_templates
from litetune.checks import Outcome
from litetune.onnx_convert import (
    BUILDER_MODULE,
    DEFAULT_TIMEOUT_S,
    GENAI_CONFIG,
    GREEDY_SEARCH,
    ONNX_SCHEMA,
    PATH_LEFT_OUT,
    PROBE_SCRIPT_NAME,
    REPORT_NAME,
    FolderDigest,
    OnnxConvertError,
    OnnxExportRequest,
    OnnxFolderReport,
    folder_digests,
    onnx_folder,
    onnx_subfolders,
    probe_verdict,
    run_onnx_export,
    sampling_limitation,
    scrub_vocab_file,
    settings_not_applied,
)

GEMMA = "google/gemma-3-270m-it"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
GEMMA_CONFIG = {"model_type": "gemma3_text", "hidden_size": 640, "num_hidden_layers": 18}
QWEN_CONFIG = {"model_type": "qwen2", "hidden_size": 896, "num_hidden_layers": 24}

GEMMA_SEARCH = {
    "do_sample": True,
    "early_stopping": True,
    "max_length": 32768,
    "num_beams": 1,
    "repetition_penalty": 1.0,
    "temperature": 1.0,
    "top_k": 64,
    "top_p": 0.95,
}


def _checkpoint(
    tmp_path: Path,
    record: dict[str, Any] | None = None,
    name: str = "model",
    config: dict[str, Any] | None = None,
) -> Path:
    """A tuned checkpoint as `tune` leaves it: config, litetune.json, a generation config, and a
    tokenizer_config.json naming its tokenizer.model by absolute path."""
    model = tmp_path / name
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps(config or GEMMA_CONFIG), encoding="utf-8")
    (model / "generation_config.json").write_text(
        json.dumps({"top_k": 64, "top_p": 0.95}), encoding="utf-8"
    )
    if record is not None:
        (model / "litetune.json").write_text(json.dumps(record), encoding="utf-8")
    (model / "tokenizer_config.json").write_text(
        json.dumps(
            {"bos_token": "<bos>", "vocab_file": str((model / "tokenizer.model").absolute())}
        ),
        encoding="utf-8",
    )
    return model


def _record(**extra: Any) -> dict[str, Any]:
    return {"base_model": GEMMA, "prompt_mode": "runtime_rendered", "decision": None, **extra}


OK_PROBE = {
    "ok": True,
    "versions": {"onnxruntime-genai": "0.20.0"},
    "same_text": True,
    "same_ids": True,
    "og_ids": [2, 105, 7],
    "hf_ids": [2, 105, 7],
}


def _is_build(args: list[str]) -> bool:
    """The builder, started as a module or by `ALIAS_LAUNCHER` (which runs that module)."""
    return args[:3] == ["python", "-m", BUILDER_MODULE] or (
        args[:2] == ["python", "-c"] and f'"{BUILDER_MODULE}"' in args[2]
    )


@dataclass
class FakeRun:
    """Stands in for `StageEnv.run`: the builder, the probe and pip."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    builder_returncode: int = 0
    builder_raises: BaseException | None = None
    builder_writes_nothing: bool = False
    # Text written into genai_config.json's model block, to plant a path.
    builder_extra: str = ""
    probe_answer: Any = None
    probe_writes: bool = True
    probe_returncode: int = 0
    search: dict[str, Any] = field(default_factory=lambda: dict(GEMMA_SEARCH))
    on_build: Callable[[Path], None] | None = None
    # provider_options written for a given `-e` instead of the builder's own, to plant a folder
    # that opens its session elsewhere than asked.
    written_options: dict[str, Any] = field(default_factory=dict)
    # Every spec the probe was handed, read before the staging folder goes.
    probe_specs: list[dict[str, Any]] = field(default_factory=list)
    # `mobius build` (`onnx_mobius.mobius_argv`), for the families mobius builds: what it exits,
    # the picture budget its image_processor.json writes, and a hook to change its folder.
    mobius_returncode: int = 0
    mobius_soft_tokens: int = 280
    on_mobius: Callable[[Path], None] | None = None
    # The quantize and media scripts' answers (None: the passing one), and the specs handed them.
    quantize_answer: Any = None
    media_answer: Any = None
    graph_names_answer: Any = None
    quantize_specs: list[dict[str, Any]] = field(default_factory=list)
    media_specs: list[dict[str, Any]] = field(default_factory=list)
    # `int4_onnx.head8`'s answer (None: a digest and the values written) and the specs it got.
    head8_answer: Any = None
    head8_specs: list[dict[str, Any]] = field(default_factory=list)

    def __call__(
        self, args, timeout: int = 3600, env=None, **kwargs
    ) -> subprocess.CompletedProcess:
        self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
        if args[0] == "pip":
            return subprocess.CompletedProcess(args, 0, "onnxruntime-genai==0.20.0\n", "")
        if _is_build(args):
            return self._build(args)
        if args[:2] == ["mobius", "build"]:
            return self._mobius(args)
        if args[0] == "python" and Path(args[1]).name == PROBE_SCRIPT_NAME:
            return self._probe(args)
        if args[0] == "python" and Path(args[1]).name == onnx_convert.QUANTIZE_SCRIPT_NAME:
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.quantize_specs.append(spec)
            got = self.quantize_answer or quantized_answer(spec["bits"])
            Path(spec["answer"]).write_text(json.dumps(got), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and Path(args[1]).name == onnx_convert.GRAPH_NAMES_SCRIPT_NAME:
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            names = {g: f"{spec['shown']}/{Path(g).parent.name}" for g in spec["graphs"]}
            got = self.graph_names_answer or {"ok": True, "names": names}
            Path(spec["answer"]).write_text(json.dumps(got), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and Path(args[1]).name == onnx_convert.MEDIA_SCRIPT_NAME:
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.media_specs.append(spec)
            got = self.media_answer or MEDIA_OK
            Path(spec["answer"]).write_text(json.dumps(got), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "python" and Path(args[1]).name == int4_onnx.HEAD8_SCRIPT_NAME:
            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.head8_specs.append(spec)
            Path(spec["values"]).write_bytes(b"head8 values")
            got = self.head8_answer or {"digest": HEAD8_DIGEST, "shape": [8, 4]}
            Path(args[3]).write_text(json.dumps(got), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    def _mobius(self, args) -> subprocess.CompletedProcess:
        flags = dict(zip(args[2::2], args[3::2], strict=True))
        assert set(flags) == {"--model", "--output", "--runtime", "--dtype", "--ep"}, args
        assert flags["--runtime"] == "ort-genai" and flags["--dtype"] in ("f32", "f16"), args
        out, model = Path(flags["--output"]), Path(flags["--model"])
        out.mkdir(parents=True)
        write_mobius_folder(out, model, flags["--ep"], self.mobius_soft_tokens)
        if self.on_mobius is not None:
            self.on_mobius(out)
        return subprocess.CompletedProcess(args, self.mobius_returncode, "", "mobius said no")

    def _build(self, args) -> subprocess.CompletedProcess:
        if self.builder_raises is not None:
            raise self.builder_raises
        # The flags up to the builder's `-c` pair up; `--extra_options` takes a list after them.
        # (Qwen 3.5's launcher is `python -c <code>`, whose `-c` comes first.)
        head = args[3 : args.index("-c", 3) + 2]
        flags = dict(zip(head[::2], head[1::2], strict=True))
        out = Path(flags["-o"])
        if not self.builder_writes_nothing:
            out.mkdir(parents=True)
            # The builder names `-e` in the decoder's provider_options; the CPU gets none.
            provider = flags["-e"]
            options: Any = [] if provider == "cpu" else [{provider: {}}]
            options = self.written_options.get(provider, options)
            config: dict[str, Any] = {
                "model": {
                    "eos_token_id": [1, 106],
                    "type": "gemma3_text",
                    "decoder": {"session_options": {"provider_options": options}},
                },
                "search": self.search,
            }
            if self.builder_extra:
                config["model"]["note"] = self.builder_extra
            (out / GENAI_CONFIG).write_text(json.dumps(config, indent=4), encoding="utf-8")
            (out / "model.onnx").write_bytes(b"graph" * 100)
            (out / "model.onnx.data").write_bytes(b"\x01" * 4096)
            (out / "tokenizer.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            # The builder re-saves the tokenizer (`save_pretrained`): a new file, the source's
            # keys kept, `vocab_file` among them, and model_max_length set to the context.
            source = json.loads(
                (Path(flags["-i"]) / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            saved = {**source, "model_max_length": 32768}
            (out / "tokenizer_config.json").write_text(
                json.dumps(saved, indent=2), encoding="utf-8"
            )
            if self.on_build is not None:
                self.on_build(out)
        return subprocess.CompletedProcess(args, self.builder_returncode, "", "builder said no")

    def _probe(self, args) -> subprocess.CompletedProcess:
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.probe_specs.append(spec)
        answer = OK_PROBE if self.probe_answer is None else self.probe_answer
        if self.probe_answer is None and spec.get("conversations"):
            n = len(spec["conversations"])
            answer = {**answer, "conversations": {"same": n, "n": n, "first_difference": None}}
        if self.probe_writes and self.probe_returncode >= 0:
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.probe_returncode, "", "")

    @property
    def builds(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if _is_build(c["argv"])]

    @property
    def probes(self) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls
            if c["argv"][0] == "python" and Path(c["argv"][1]).name == PROBE_SCRIPT_NAME
        ]


# The Gemma4LogMel settings mobius fe7043a1 wrote for Nemotron 3.5 Bolt E2B (its
# audio_feature_extraction.json, 2026-12-24), and the checkpoint feature_extractor they read.
LOG_MEL = {
    "feature_size": 128,
    "sampling_rate": 16000,
    "frame_length_ms": 20.0,
    "hop_length_ms": 10.0,
    "min_frequency": 0.0,
    "max_frequency": 8000.0,
    "preemphasis": 0.0,
    "preemphasis_htk_flavor": 1,
    "fft_overdrive": 0,
    "mel_floor": 0.001,
}
FEATURE_EXTRACTOR = {
    "feature_size": 128,
    "sampling_rate": 16000,
    "frame_length": 320,
    "hop_length": 160,
    "min_frequency": 0.0,
    "max_frequency": 8000.0,
    "preemphasis": 0.0,
    "mel_floor": 0.001,
}


def write_mobius_folder(out: Path, model: Path, provider: str, soft_tokens: int = 280) -> None:
    """The folder `mobius build --runtime ort-genai` wrote for Bolt E2B (2026-12-24), its graphs
    stood in for: a speech model only where the checkpoint's config.json has an audio_config."""
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    takes_audio = isinstance(config.get("audio_config"), dict)
    options: Any = [] if provider == "cpu" else [{provider: {}}]
    sessions = {"session_options": {"log_id": "onnxruntime-genai", "provider_options": options}}
    sections: dict[str, Any] = {
        "decoder": {"filename": "decoder/model.onnx", **sessions},
        "embedding": {"filename": "embedding/model.onnx", **sessions},
        "vision": {
            "filename": "vision_encoder/model.onnx",
            "config_filename": "image_processor.json",
            **sessions,
        },
    }
    if takes_audio:
        sections["speech"] = {
            "filename": "audio_encoder/model.onnx",
            "config_filename": "audio_feature_extraction.json",
            **sessions,
        }
    genai = {
        "model": {
            "type": "gemma4",
            "vocab_size": 262144,
            "eos_token_id": [1, 106, 50],
            **sections,
        },
        "search": {**GEMMA_SEARCH, "max_length": 131072, "past_present_share_buffer": True},
    }
    (out / GENAI_CONFIG).write_text(json.dumps(genai, indent=1), encoding="utf-8")
    for part in sections.values():
        graph = out / part["filename"]
        graph.parent.mkdir(exist_ok=True)
        graph.write_bytes(b"graph" * 100)
        (graph.parent / "model.onnx.data").write_bytes(b"\x01" * 4096)
    transform = {"patch_size": 16, "max_soft_tokens": soft_tokens, "pooling_kernel_size": 3}
    (out / "image_processor.json").write_text(
        json.dumps(
            {
                "processor": {
                    "name": "gemma_4_image_processing",
                    "transforms": [
                        {"operation": {"name": "decode_image", "type": "DecodeImage"}},
                        {
                            "operation": {
                                "name": "gemma4_image_transform",
                                "type": "Gemma4ImageTransform",
                                "attrs": transform,
                            }
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    if takes_audio:
        (out / "audio_feature_extraction.json").write_text(
            json.dumps(
                {
                    "feature_extraction": {
                        "sequence": [
                            {"operation": {"name": "audio_decoder", "type": "AudioDecoder"}},
                            {
                                "operation": {
                                    "name": "gemma4_log_mel",
                                    "type": "Gemma4LogMel",
                                    "attrs": LOG_MEL,
                                }
                            },
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
    (out / "tokenizer.json").write_text("{}", encoding="utf-8")
    (out / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    source = json.loads((model / "tokenizer_config.json").read_text(encoding="utf-8"))
    (out / "tokenizer_config.json").write_text(json.dumps(source), encoding="utf-8")


def quantized_answer(bits: int) -> dict[str, Any]:
    """What `onnx_mobius.QUANTIZE_SOURCE` read back from Bolt E2B's graphs at `bits`: 276
    decoder MatMuls, one of them the output projection, and the embedding graph's two tables and
    one MatMul."""
    by_bits = {"4": 275, "8": 1} if bits == 4 else {"8": 276}
    return {
        "ok": True,
        "graphs": {
            "decoder": {
                "float_matmul": 0,
                "matmulnbits": by_bits,
                "gather_block_quantized": {},
                "blocks": [32],
                "float_gather": 0,
                "four_bit_without_zero_points": 0,
                "lm_head_bits": 8,
            },
            "embedding": {
                "float_matmul": 0,
                "matmulnbits": {"8": 1},
                "gather_block_quantized": {"8": 2},
                "blocks": [32],
                "float_gather": 0,
                "four_bit_without_zero_points": 0,
                "lm_head_bits": None,
            },
        },
    }


HEAD8_DIGEST = "8" * 64

MEDIA_OK = {
    "ok": True,
    "picture": {
        "same": True,
        "og": [2, 105, 255999, 258880, 258882],
        "hf": [2, 105, 255999, 258880, 258882],
        "og_tokens": 284,
        "hf_tokens": 284,
    },
    "audio": {
        "same": True,
        "og": [2, 105, 256000, 258881, 258883],
        "hf": [2, 105, 256000, 258881, 258883],
        "og_tokens": 35,
        "hf_tokens": 35,
    },
}


@pytest.fixture(autouse=True)
def _home_elsewhere(monkeypatch):
    """The home folder is a needle (`local_paths`); the suite's temporary folders may sit under
    the real one, which would catch every planted path and hide which needle did."""
    monkeypatch.setenv("HOME", "/litetune-test-home")
    monkeypatch.setenv("USERPROFILE", "/litetune-test-home")


@pytest.fixture
def provisions(monkeypatch, tmp_path) -> list[str]:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    done: list[str] = []

    def provision(self, events=None, force: bool = False) -> Path:
        done.append(self.name)
        mark_provisioned(self)
        return self.path

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    return done


@pytest.fixture
def run(monkeypatch, provisions) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _request(model: Path | str, tmp_path: Path, **kw: Any) -> OnnxExportRequest:
    return OnnxExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=kw.pop("recipes", ("fp32",)), **kw
    )


def _every(result) -> list:
    return [*result.checks.checks, *(c for e in result.exports for c in e.checks.checks)]


def _checks(result) -> dict[str, str]:
    return {c.name: c.outcome.value for c in _every(result)}


def _detail_of(result, name: str) -> str:
    return next(c.detail for c in _every(result) if c.name == name)


def _last(result) -> str:
    return _every(result)[-1].detail


def _report(
    tmp_path: Path, variant: str = "cpu-fp32", out: str = "out"
) -> tuple[dict[str, Any], str]:
    text = (tmp_path / out / variant / REPORT_NAME).read_text(encoding="utf-8")
    return json.loads(text), text


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipes, said",
    [((), "needs --recipe"), (("dynamic_wi8_afp32",), "not one of them")],
)
def test_a_recipe_it_does_not_build_is_refused_before_anything(tmp_path, recipes, said):
    with pytest.raises(OnnxConvertError, match=said):
        OnnxExportRequest(model="m", output_dir=tmp_path, recipes=recipes)


@pytest.mark.parametrize("timeout", [0, -5])
def test_a_timeout_that_is_not_positive_is_refused(tmp_path, timeout):
    with pytest.raises(OnnxConvertError, match="positive"):
        OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",), timeout_s=timeout)


def test_a_repeated_recipe_is_built_once_and_only_asked_recipes_have_a_folder(tmp_path):
    request = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32", "fp32", "int8"))
    assert request.recipes == ("fp32", "int8")
    assert request.dir_for("cuda", "int8") == tmp_path / "cuda-int8"
    one = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=("fp32",))
    with pytest.raises(AssertionError):
        one.dir_for("cpu", "int8")
    with pytest.raises(AssertionError):
        one.dir_for("cuda", "fp32")


def test_the_refusal_is_a_refusal_the_cli_reports():
    assert issubclass(OnnxConvertError, cli.REFUSALS)


@pytest.mark.parametrize("recipe", ["fp32", "fp16", "int8", "int4"])
def test_every_recipe_is_taken(tmp_path, recipe):
    request = OnnxExportRequest(model="m", output_dir=tmp_path, recipes=(recipe,))
    assert request.recipes == (recipe,)


def test_each_recipe_is_built_for_every_provider_but_the_refused_pairs_in_order():
    assert onnx_convert.variants(("fp32", "fp16", "int8", "int4")) == (
        ("cpu", "fp32"),
        ("webgpu", "fp32"),
        ("cuda", "fp16"),
        ("webgpu", "fp16"),
        ("cpu", "int8"),
        ("cuda", "int8"),
        ("webgpu", "int8"),
        ("cpu", "int4"),
        ("cuda", "int4"),
        ("webgpu", "int4"),
    )
    # Recipe by recipe, in the order asked.
    assert onnx_convert.variants(("int8", "fp32")) == (
        ("cpu", "int8"),
        ("cuda", "int8"),
        ("webgpu", "int8"),
        ("cpu", "fp32"),
        ("webgpu", "fp32"),
    )
    assert set(onnx_convert.PAIR_REFUSALS) == {("cuda", "fp32"), ("cpu", "fp16")}
    request = OnnxExportRequest(model="m", output_dir=Path("o"), recipes=("fp16", "int8"))
    assert request.refused_pairs == (("cpu", "fp16"),)
    assert request.variants == onnx_convert.variants(("fp16", "int8"))


@pytest.mark.parametrize(
    "provider, recipe, extra",
    [
        ("cpu", "fp32", []),
        ("cuda", "fp16", []),
        ("webgpu", "int8", []),
        ("cuda", "int4", ["--extra_options", "algo_config=k_quant_last"]),
        ("webgpu", "int4", ["--extra_options", "algo_config=k_quant_last"]),
    ],
)
def test_the_builder_is_asked_for_the_provider_and_int4_gets_k_quant_last(provider, recipe, extra):
    from pathlib import PurePosixPath

    argv = onnx_convert.builder_argv(
        PurePosixPath("/m"), PurePosixPath("/o"), PurePosixPath("/c"), provider, recipe
    )
    assert argv == [
        "python", "-m", BUILDER_MODULE, "-i", "/m", "-o", "/o", "-p", recipe, "-e", provider,
        "-c", "/c", *extra,
    ]  # fmt: skip
    assert onnx_convert.recorded_argv(provider, recipe) == [
        "python", "-m", BUILDER_MODULE, "-i", "<checkpoint>", "-o", f"<output>/{provider}-{recipe}",
        "-p", recipe, "-e", provider, "-c", "<cache>", *extra,
    ]  # fmt: skip


def test_an_int4_run_hands_the_builder_k_quant_last_and_records_it(run, tmp_path):
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=("int4",))
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert [b["argv"][-2:] for b in run.builds] == [
        ["--extra_options", "algo_config=k_quant_last"]
    ] * 3
    report, _ = _report(tmp_path, "cuda-int4")
    assert report["builder"]["options"] == ["--extra_options", "algo_config=k_quant_last"]
    assert report["builder"]["argv"][-2:] == ["--extra_options", "algo_config=k_quant_last"]
    assert _detail_of(result, "onnx build cuda-int4") == (
        "-p int4 -e cuda --extra_options algo_config=k_quant_last"
    )


def test_a_refused_pair_is_a_limitation_of_the_run_and_never_a_folder(run, tmp_path):
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=("fp16",))
    )
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert [(b["argv"][10], b["argv"][8]) for b in run.builds] == [
        ("cuda", "fp16"),
        ("webgpu", "fp16"),
    ]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cuda-fp16", "webgpu-fp16"]
    refusal = onnx_convert.PAIR_REFUSALS[("cpu", "fp16")]
    assert result.limitations.count(refusal) == 1
    assert onnx_convert.PAIR_REFUSALS[("cuda", "fp32")] not in result.limitations
    assert refusal in _report(tmp_path, "cuda-fp16")[0]["limitations"]
    assert not any(c.name.endswith("cpu-fp16") for c in _every(result))


# ---------------------------------------------------------------------------
# A run that publishes
# ---------------------------------------------------------------------------


FP32_INT8 = [
    ("cpu", "fp32"),
    ("webgpu", "fp32"),
    ("cpu", "int8"),
    ("cuda", "int8"),
    ("webgpu", "int8"),
]


def test_each_recipe_is_built_scrubbed_and_published_with_its_report(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8"), timeout_s=77))

    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.family == "gemma-3-text"
    built = []
    for build in run.builds:
        flags = dict(zip(build["argv"][3::2], build["argv"][4::2], strict=True))
        built.append((flags["-e"], flags["-p"]))
        assert flags["-i"] == str(model.absolute())
        assert (
            Path(flags["-o"]).parent.name == f".{flags['-e']}-{flags['-p']}.partial-{os.getpid()}"
        )
        assert build["env"] == {"HF_HUB_OFFLINE": "1"} and build["timeout"] == 77
    assert built == FP32_INT8
    assert len(run.probes) == 5 and all(p["env"] == {"HF_HUB_OFFLINE": "1"} for p in run.probes)
    for provider, recipe in FP32_INT8:
        variant = f"{provider}-{recipe}"
        folder = tmp_path / "out" / variant
        report, text = _report(tmp_path, variant)
        assert report["schema"] == ONNX_SCHEMA and report["recipe"] == recipe
        assert report["execution_provider"] == provider
        assert report["builder"]["execution_provider"] == provider
        assert report["builder"]["options"] == []
        assert report["verified"] is False and report["outcome"] == "passed"
        argv = report["builder"]["argv"]
        assert dict(zip(argv[3::2], argv[4::2], strict=True)) == {
            "-i": "<checkpoint>",
            "-o": f"<output>/{variant}",
            "-p": recipe,
            "-e": provider,
            "-c": "<cache>",
        }
        assert str(tmp_path) not in text
        tokenizer_config = json.loads(
            (folder / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        assert "vocab_file" not in tokenizer_config and tokenizer_config["bos_token"] == "<bos>"
        assert report["scrubbed"] == {"tokenizer_config.json": ["vocab_file"]}
        assert report["files"] == folder_digests(folder)[0].as_dict()
        assert REPORT_NAME not in report["files"]
        assert report["shipped_bytes"] == sum(f["bytes"] for f in report["files"].values())
        assert (
            json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))["search"]
            == GEMMA_SEARCH
        )
        assert report["sampling_defaults"] == GEMMA_SEARCH
        assert report["settings_not_applied"] == {"do_sample": True, "top_k": 64, "top_p": 0.95}
        assert any("do_sample=true" in t for t in report["limitations"])
        assert any("second <bos>" in t for t in report["limitations"])
        backend = "cpu" if provider == "cpu" else "gpu"
        assert (
            onnx_convert.PROVIDER_ONLY.format(provider=provider, backend=backend)
            in report["limitations"]
        )
        not_loaded = onnx_convert.NOT_LOADED_ON_PROVIDER.format(provider=provider)
        assert (not_loaded in report["limitations"]) is (provider != "cpu")
        # The publish check is recorded where it can be: in the run's own report.
        names = [c["name"] for c in report["checks"]]
        assert f"onnx folder {variant}" in names and f"onnx publish {variant}" not in names
        assert "publish check" in report["checks_note"]
        parsed, problem = OnnxFolderReport.parse(report)
        assert problem is None and parsed is not None and parsed.as_dict() == report
        found = onnx_folder(folder)
        assert found is not None and found.execution_provider == provider
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(
        f"{p}-{r}" for p, r in FP32_INT8
    )
    assert [(e.execution_provider, e.recipe) for e in result.exports] == FP32_INT8
    assert all(e.published and not e.verified for e in result.exports)
    assert _checks(result)["onnx publish cuda-int8"] == "passed"
    # The pair not built is a limitation of the run, and of every folder it published.
    refusal = onnx_convert.PAIR_REFUSALS[("cuda", "fp32")]
    assert refusal in result.limitations
    assert refusal in _report(tmp_path, "webgpu-int8")[0]["limitations"]
    assert onnx_convert.PAIR_REFUSALS[("cpu", "fp16")] not in result.limitations
    assert "built as cpu-fp32, webgpu-fp32, cpu-int8, cuda-int8, webgpu-int8" in _detail_of(
        result, "onnx request"
    )


def test_a_qwen_folder_carries_no_gemma_note(run, tmp_path):
    model = _checkpoint(tmp_path, _record(base_model=QWEN), config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, _ = _report(tmp_path)
    assert report["family"] == "qwen-2.5"
    assert not any("second <bos>" in t for t in report["limitations"])


def test_where_the_search_block_differs_from_the_generation_config_is_named(run, tmp_path):
    run.search = {**GEMMA_SEARCH, "do_sample": False, "num_beams": 4, "repetition_penalty": 1.0}
    model = _checkpoint(tmp_path, _record())
    (model / "generation_config.json").write_text(
        json.dumps({"repetition_penalty": 1.1}), encoding="utf-8"
    )
    run_onnx_export(_request(model, tmp_path))
    report, _ = _report(tmp_path)
    assert report["generation_config_differences"] == {
        "repetition_penalty": {"folder": 1.0, "checkpoint": 1.1}
    }
    assert report["settings_not_applied"] == {"num_beams": 4, "top_k": 64, "top_p": 0.95}
    said = " ".join(report["limitations"])
    assert "num_beams=4" in said and "repetition_penalty 1.0 (the checkpoint's" in said


def test_the_published_folder_is_recognised_and_its_report_matched(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    run_onnx_export(_request(model, tmp_path))
    folder = onnx_folder(tmp_path / "out" / "cpu-fp32")
    assert folder is not None and folder.convert_json_matches
    assert folder.family == "gemma-3-text" and folder.recipe == "fp32"
    assert folder.execution_provider == "cpu"
    assert onnx_subfolders(tmp_path / "out") == ["cpu-fp32", "webgpu-fp32"]
    (tmp_path / "out" / "cpu-fp32" / "model.onnx.data").write_bytes(b"\x02" * 4096)
    changed = onnx_folder(tmp_path / "out" / "cpu-fp32")
    assert changed is not None and not changed.convert_json_matches
    assert changed.family is None and changed.recipe is None
    assert "does not describe the files" in (changed.report_problem or "")
    (tmp_path / "out" / "cpu-fp32" / REPORT_NAME).unlink()
    bare = onnx_folder(tmp_path / "out" / "cpu-fp32")
    assert bare is not None and bare.report is None
    assert "no convert.json" in (bare.report_problem or "")
    assert onnx_folder(tmp_path / "out") is None
    assert onnx_folder(model) is None


@pytest.mark.parametrize(
    "edit, said",
    [
        (lambda r: {**r, "schema": "other/1"}, "not one `convert onnx` wrote"),
        (lambda r: {**r, "recipe": "int3"}, "names recipe 'int3'"),
        (lambda r: {**r, "family": "granite-4"}, "names family 'granite-4'"),
        (lambda r: {**r, "files": {"a": {"bytes": -1, "sha256": "x"}}}, "no readable file"),
    ],
)
def test_a_report_this_module_did_not_write_is_not_taken(run, tmp_path, edit, said):
    model = _checkpoint(tmp_path, _record())
    run_onnx_export(_request(model, tmp_path))
    path = tmp_path / "out" / "cpu-fp32" / REPORT_NAME
    path.write_text(json.dumps(edit(json.loads(path.read_text(encoding="utf-8")))))
    folder = onnx_folder(tmp_path / "out" / "cpu-fp32")
    assert folder is not None and folder.report is None and said in (folder.report_problem or "")


def _published_report(run, tmp_path: Path) -> dict[str, Any]:
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    return _report(tmp_path)[0]


ACC = {"enableMatmulFp32Accumulation": "1"}


def _options(tmp_path: Path, variant: str) -> Any:
    config = json.loads((tmp_path / "out" / variant / GENAI_CONFIG).read_text("utf-8"))
    return config["model"]["decoder"]["session_options"]["provider_options"]


@pytest.mark.parametrize("recipe", ["fp16", "int8"])
def test_a_webgpu_fp16_or_int8_folder_adds_up_its_matmuls_in_float32(run, tmp_path, recipe):
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=(recipe,))
    )
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert _options(tmp_path, f"webgpu-{recipe}") == [{"webgpu": ACC}]
    check = f"onnx webgpu accumulation webgpu-{recipe}"
    assert _checks(result)[check] == "passed"
    assert _detail_of(result, check).startswith(
        "enableMatmulFp32Accumulation=1 in the webgpu provider_options of decoder:"
    )
    # Only WebGPU: a CUDA folder keeps the builder's options, a CPU folder has none.
    assert _options(tmp_path, f"cuda-{recipe}") == [{"cuda": {}}]
    if recipe != "fp16":
        assert _options(tmp_path, f"cpu-{recipe}") == []
    assert not any(c.startswith("onnx webgpu accumulation c") for c in _checks(result))
    # The folder's report describes the edited file, so the folder is still recognised.
    folder = onnx_folder(tmp_path / "out" / f"webgpu-{recipe}")
    assert folder is not None and folder.convert_json_matches


@pytest.mark.parametrize("recipe", ["fp32", "int4"])
def test_a_webgpu_fp32_or_int4_folder_is_left_as_the_builder_wrote_it(run, tmp_path, recipe):
    # fp32's MatMuls add up in float32 already (matmul.cc:314-315); int4's answers did not move
    # with the option, and its prefill was slower.
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=(recipe,))
    )
    assert result.outcome is Outcome.PASSED
    assert _options(tmp_path, f"webgpu-{recipe}") == [{"webgpu": {}}]
    assert not any(c.startswith("onnx webgpu accumulation") for c in _checks(result))


def test_the_accumulation_replaces_a_value_the_builder_wrote_and_keeps_its_other_options(
    run, tmp_path
):
    written = [{"webgpu": {"enableGraphCapture": "0", "enableMatmulFp32Accumulation": "0"}}]
    run.written_options = {"webgpu": written}
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path, recipes=("fp16",)))
    assert _options(tmp_path, "webgpu-fp16") == [
        {"webgpu": {"enableGraphCapture": "0", "enableMatmulFp32Accumulation": "1"}}
    ]


def test_the_accumulation_reads_the_provider_s_name_without_case(tmp_path):
    # As onnxruntime-genai does (config.cpp:238-239); a WebGPU session among others is the
    # only one edited.
    path = tmp_path / GENAI_CONFIG
    sessions = [{"WebGPU": {}}, {"cuda": {}}]
    path.write_text(
        json.dumps({"model": {"decoder": {"session_options": {"provider_options": sessions}}}})
    )
    assert onnx_convert.add_webgpu_fp32_accumulation(path) == ["decoder"]
    options = json.loads(path.read_text())["model"]["decoder"]["session_options"][
        "provider_options"
    ]
    assert options == [{"WebGPU": ACC}, {"cuda": {}}]


@pytest.mark.parametrize("provider", ["webgpu", "WebGPU", "WEBGPU"])
def test_which_folders_add_up_in_float32_reads_the_provider_without_case(provider):
    # Whisper's request takes its providers as given (stt_onnx.SttOnnxRequest.providers).
    assert onnx_convert.accumulates_in_float32(provider, "fp16")
    assert onnx_convert.accumulates_in_float32(provider, "int8")
    assert not onnx_convert.accumulates_in_float32(provider, "int4")
    assert not onnx_convert.accumulates_in_float32(provider, "fp32")
    assert not onnx_convert.accumulates_in_float32("cuda", "fp16")


def test_a_config_with_no_webgpu_session_is_refused(tmp_path):
    path = tmp_path / GENAI_CONFIG
    path.write_text(
        json.dumps({"model": {"decoder": {"session_options": {"provider_options": []}}}})
    )
    with pytest.raises(ValueError, match="no session opens on the webgpu provider"):
        onnx_convert.add_webgpu_fp32_accumulation(path)


def test_a_session_nested_in_the_decoder_s_pipeline_adds_up_in_float32_too(run, tmp_path):
    def nest(out: Path) -> None:
        path = out / GENAI_CONFIG
        config = json.loads(path.read_text("utf-8"))
        session = {
            "filename": "part.onnx",
            "session_options": {"provider_options": [{"webgpu": {}}]},
        }
        config["model"]["decoder"]["pipeline"] = [{"part": session}]
        path.write_text(json.dumps(config), "utf-8")

    run.on_build = nest
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=("int8",))
    )
    config = json.loads((tmp_path / "out" / "webgpu-int8" / GENAI_CONFIG).read_text("utf-8"))
    part = config["model"]["decoder"]["pipeline"][0]["part"]
    assert part["session_options"]["provider_options"] == [{"webgpu": ACC}]
    assert "decoder.pipeline.part" in _detail_of(result, "onnx webgpu accumulation webgpu-int8")


def test_a_config_the_accumulation_cannot_edit_fails_and_publishes_nothing(
    run, tmp_path, monkeypatch
):
    def refuse(path: Path) -> list[str]:
        raise OSError("read-only")

    monkeypatch.setattr(onnx_convert, "add_webgpu_fp32_accumulation", refuse)
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, _record()), tmp_path, recipes=("fp16",))
    )
    assert result.outcome is Outcome.FAILED
    assert _checks(result)["onnx webgpu accumulation webgpu-fp16"] == "failed"
    assert "read-only" in _detail_of(result, "onnx webgpu accumulation webgpu-fp16")
    assert not (tmp_path / "out" / "webgpu-fp16").exists()
    assert (tmp_path / "out" / "cuda-fp16").exists()


@pytest.mark.parametrize(
    "written, opens_on",
    [([], "cpu"), ([{"cuda": {}}], "cuda"), ("x", "a provider list it cannot read")],
)
def test_a_build_whose_folder_names_another_provider_fails_and_publishes_nothing(
    run, tmp_path, written, opens_on
):
    run.written_options = {"webgpu": written}
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _checks(result)["onnx build webgpu-fp32"] == "failed"
    assert _detail_of(result, "onnx build webgpu-fp32") == (
        f"the builder was asked for -e webgpu and its genai_config.json opens the session on "
        f"{opens_on}"
    )
    assert _checks(result)["onnx publish cpu-fp32"] == "passed"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cpu-fp32"]
    webgpu = next(e for e in result.exports if e.execution_provider == "webgpu")
    assert not webgpu.published
    assert not any(c.name == "onnx probe webgpu-fp32" for c in _every(result))


@pytest.mark.parametrize("recipe", ["int4", "fp16"])
def test_a_report_from_before_providers_naming_a_recipe_that_version_did_not_build_is_refused(
    run, tmp_path, recipe
):
    report = _published_report(run, tmp_path)
    old = {k: v for k, v in report.items() if k != "execution_provider"}
    old.update(schema=onnx_convert.ONNX_SCHEMA_CPU_ONLY, recipe=recipe)
    parsed, problem = OnnxFolderReport.parse(old)
    assert parsed is None
    assert problem == (
        f"its convert.json is an litetune.convert.onnx/1 report naming {recipe!r}; that version "
        "built fp32, int8 only"
    )
    old["recipe"] = "int8"
    assert OnnxFolderReport.parse(old)[0] is not None


def test_a_report_from_before_providers_were_recorded_is_read_as_cpu(run, tmp_path):
    report = _published_report(run, tmp_path)
    old = {k: v for k, v in report.items() if k != "execution_provider"}
    old["schema"] = onnx_convert.ONNX_SCHEMA_CPU_ONLY
    parsed, problem = OnnxFolderReport.parse(old)
    assert problem is None and parsed is not None and parsed.execution_provider == "cpu"
    # A /1 report says nothing of providers: a field of that name is not read.
    parsed, _ = OnnxFolderReport.parse({**old, "execution_provider": "webgpu"})
    assert parsed is not None and parsed.execution_provider == "cpu"


def test_a_current_report_round_trips_its_provider(run, tmp_path):
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    report, _ = _report(tmp_path, "webgpu-fp32")
    assert report["schema"] == "litetune.convert.onnx/2"
    parsed, problem = OnnxFolderReport.parse(report)
    assert problem is None and parsed is not None
    assert parsed.execution_provider == "webgpu" and parsed.as_dict() == report


@pytest.mark.parametrize(
    "edit, said",
    [
        (lambda r: {**r, "execution_provider": "dml"}, "names execution provider 'dml'"),
        (lambda r: {**r, "execution_provider": ["cpu"]}, "names execution provider ['cpu']"),
        (
            lambda r: {k: v for k, v in r.items() if k != "execution_provider"},
            "names execution provider None",
        ),
        (lambda r: {**r, "execution_provider": "cuda"}, "names cuda-fp32, a pair"),
        (
            lambda r: {**r, "execution_provider": "cpu", "recipe": "fp16"},
            "names cpu-fp16, a pair",
        ),
    ],
)
def test_a_report_naming_a_provider_or_pair_convert_does_not_build_is_refused(
    run, tmp_path, edit, said
):
    report = _published_report(run, tmp_path)
    parsed, problem = OnnxFolderReport.parse(edit(report))
    assert parsed is None and said in (problem or ""), problem


def _genai(tmp_path: Path, config: Any) -> Path:
    folder = tmp_path / "f"
    folder.mkdir(exist_ok=True)
    text = config if isinstance(config, str) else json.dumps(config)
    (folder / GENAI_CONFIG).write_text(text, encoding="utf-8")
    return folder


def _with_options(options: Any) -> dict[str, Any]:
    return {"model": {"decoder": {"session_options": {"provider_options": options}}}}


@pytest.mark.parametrize(
    "config, provider",
    [
        (_with_options([]), "cpu"),
        ({"model": {"decoder": {"session_options": {}}}}, "cpu"),
        ({"model": {}}, "cpu"),
        (_with_options([{"cuda": {"enable_cuda_graph": "0"}}]), "cuda"),
        (_with_options([{"webgpu": {}}]), "webgpu"),
        (_with_options([{"dml": {}}]), None),
        (_with_options([{"cuda": {}}, {"webgpu": {}}]), None),
        (_with_options([{"cuda": {}, "webgpu": {}}]), None),
        (_with_options("cuda"), None),
        (_with_options(["cuda"]), None),
        ("{not json", None),
    ],
)
def test_the_provider_is_read_off_genai_config(tmp_path, config, provider):
    assert onnx_convert.provider_of(_genai(tmp_path, config)) == provider


@pytest.mark.parametrize(
    "config",
    [
        [],
        {"model": "x"},
        {"model": {"decoder": "x"}},
        {"model": {"decoder": {"session_options": "x"}}},
    ],
)
def test_a_genai_config_of_the_wrong_shape_has_no_provider(tmp_path, config):
    assert onnx_convert.provider_of(_genai(tmp_path, config)) is None


def _sessions(**options: Any) -> dict[str, Any]:
    # Each section names its graph, as every section the builder and mobius write for a model
    # that has that part does.
    return {
        "model": {
            name: {"filename": f"{name}.onnx", "session_options": {"provider_options": value}}
            for name, value in options.items()
        }
    }


@pytest.mark.parametrize(
    "config, provider",
    [
        (_sessions(decoder=[{"webgpu": {}}], vision=[{"webgpu": {"a": "1"}}]), "webgpu"),
        (_sessions(decoder=[], vision=[], embedding=[]), "cpu"),
        (_sessions(decoder=[{"webgpu": {}}], vision=[]), None),
        (_sessions(decoder=[], embedding=[{"cuda": {}}]), None),
        (_sessions(decoder=[], speech=[{"dml": {}}]), None),
        (_sessions(decoder=[], vision="x"), None),
    ],
)
def test_every_session_opens_on_the_provider_the_folder_is_named_for(tmp_path, config, provider):
    # The runtime opens the vision, embedding and speech graphs on their own sections'
    # providers: a folder whose vision runs on the CPU is not a WebGPU folder.
    assert onnx_convert.provider_of(_genai(tmp_path, config)) == provider


def test_the_sessions_providers_are_named_one_by_one(tmp_path):
    folder = _genai(tmp_path, _sessions(decoder=[{"webgpu": {}}], vision=[]))
    assert onnx_convert.session_providers(folder) == {"decoder": "webgpu", "vision": "cpu"}
    assert onnx_convert._sessions_said(folder) == "different providers: decoder webgpu, vision cpu"


def test_a_section_naming_no_graph_opens_no_session(tmp_path):
    # mobius writes a speech block for a model that takes no audio, naming no graph: the runtime
    # opens no session for it, so its empty provider list does not make a cuda folder mixed.
    config = _sessions(decoder=[{"cuda": {}}], vision=[{"cuda": {}}])
    config["model"]["speech"] = {"session_options": {"provider_options": []}}
    folder = _genai(tmp_path, config)
    assert onnx_convert.session_providers(folder) == {"decoder": "cuda", "vision": "cuda"}
    assert onnx_convert.provider_of(folder) == "cuda"


def test_a_section_without_its_own_options_opens_on_the_decoders(tmp_path):
    # onnxruntime-genai 0.20.0 gives a vision, embedding or speech section without
    # session_options the decoder's (`models/multi_modal.cpp:82,88,93`).
    config = _sessions(decoder=[{"cuda": {}}])
    config["model"]["vision"] = {"filename": "vision.onnx"}
    folder = _genai(tmp_path, config)
    assert onnx_convert.session_providers(folder) == {"decoder": "cuda", "vision": "cuda"}
    assert onnx_convert.provider_of(folder) == "cuda"


def test_a_folder_without_genai_config_has_no_provider(tmp_path):
    assert onnx_convert.provider_of(tmp_path) is None


def test_a_folder_says_the_provider_its_genai_config_names_whatever_convert_json_says(
    run, tmp_path
):
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    folder = onnx_folder(tmp_path / "out" / "webgpu-fp32")
    assert folder is not None and folder.report is not None
    assert folder.execution_provider == folder.report.execution_provider == "webgpu"


def test_an_unreadable_report_is_named(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")
    (folder / REPORT_NAME).write_text("{not json", encoding="utf-8")
    found = onnx_folder(folder)
    assert found is not None and "cannot be read" in (found.report_problem or "")


def test_a_folder_whose_files_cannot_be_read_is_still_recognised(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")

    def unreadable(path, needles=()):
        raise PermissionError("denied")

    monkeypatch.setattr(onnx_convert, "folder_digests", unreadable)
    found = onnx_folder(folder)
    assert found is not None and not found.convert_json_matches and found.files is None
    assert "could not be read" in (found.report_problem or "")


# ---------------------------------------------------------------------------
# No local path in what is published
# ---------------------------------------------------------------------------


def test_a_checkpoint_named_only_by_its_path_publishes_under_its_basename(run, tmp_path):
    model = _checkpoint(tmp_path, None, name="Qwen2.5-0.5B-Instruct", config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["identity"] == "Qwen2.5-0.5B-Instruct"
    assert report["request"]["model"] == "Qwen2.5-0.5B-Instruct"
    assert str(tmp_path) not in text


@pytest.mark.parametrize("home, recipe", [("/cpu", "fp32"), ("/webgpu", "fp32"), ("/cuda", "int8")])
def test_a_root_folder_named_as_a_provider_is_not_found_in_the_recorded_command(
    run, tmp_path, monkeypatch, home, recipe
):
    # The home folder is always a needle, so this stands for `--output-dir /cpu` (or a model
    # there) without writing to /: each report's builder command names `<output>/cpu-fp32`.
    # `cuda-fp32` is not built, so CUDA's case is int8.
    monkeypatch.setenv("HOME", home)
    model = _checkpoint(tmp_path, None, name="Qwen2.5-0.5B-Instruct", config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, recipes=(recipe,)))
    assert result.outcome is Outcome.PASSED, _checks(result)
    folder = tmp_path / "out" / f"{home.strip('/')}-{recipe}"
    report = json.loads((folder / "convert.json").read_text(encoding="utf-8"))
    assert f"<output>/{folder.name}" in report["builder"]["argv"]


def test_a_relative_model_path_is_a_basename_in_the_report_and_a_needle(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _checkpoint(tmp_path / "ckpts" / "secret", None, "Qwen2.5-0.5B-Instruct", QWEN_CONFIG)
    relative = "ckpts/secret/Qwen2.5-0.5B-Instruct"
    result = run_onnx_export(_request(relative, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    _, text = _report(tmp_path)
    assert "ckpts/secret" not in text
    run.builder_extra = relative
    again = run_onnx_export(
        OnnxExportRequest(model=relative, output_dir=tmp_path / "again", recipes=("fp32",))
    )
    assert _checks(again)["onnx folder cpu-fp32"] == "failed"


def test_a_base_model_given_as_a_local_path_is_a_basename_and_a_needle(run, tmp_path):
    model = _checkpoint(tmp_path, None, config=QWEN_CONFIG)
    base = _checkpoint(tmp_path, None, name="Qwen2.5-0.5B-Instruct", config=QWEN_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, base_model=str(base.absolute())))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["request"]["base_model"] == "Qwen2.5-0.5B-Instruct"
    assert report["identity"] == "Qwen2.5-0.5B-Instruct"
    assert str(base) not in text
    run.builder_extra = str(base.absolute())
    again = run_onnx_export(
        OnnxExportRequest(
            model=str(model),
            output_dir=tmp_path / "again",
            recipes=("fp32",),
            base_model=str(base.absolute()),
        )
    )
    assert _checks(again)["onnx folder cpu-fp32"] == "failed"


def test_a_recorded_base_model_that_is_a_local_path_is_a_basename_and_a_needle(run, tmp_path):
    base = _checkpoint(tmp_path, None, name="gemma-3-270m-it")
    model = _checkpoint(tmp_path, _record(base_model=str(base.absolute())))
    result = run_onnx_export(_request(model, tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    report, text = _report(tmp_path)
    assert report["identity"] == "gemma-3-270m-it" and str(base) not in text
    run.builder_extra = f"see {base.absolute()}"
    again = run_onnx_export(
        OnnxExportRequest(model=str(model), output_dir=tmp_path / "again", recipes=("fp32",))
    )
    assert _checks(again)["onnx folder cpu-fp32"] == "failed"


def test_the_home_folder_is_a_needle(run, tmp_path):
    run.builder_extra = f"{Path.home()}/somewhere"
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx folder cpu-fp32"] == "failed"


def test_the_staging_folder_is_a_needle(run, tmp_path):
    run.on_build = lambda out: (out / "note.txt").write_text(
        str(out.parent / "cache"), encoding="utf-8"
    )
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx folder cpu-fp32"] == "failed"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_note_naming_a_local_path_never_reaches_the_folder(run, tmp_path):
    # A litetune.json without base_model, named by --base-model: the note names the sidecar.
    model = _checkpoint(tmp_path, {"prompt_mode": "runtime_rendered"})
    result = run_onnx_export(_request(model, tmp_path, base_model=GEMMA))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert any(str(model) in t for t in result.limitations)
    report, text = _report(tmp_path)
    assert str(tmp_path) not in text
    assert PATH_LEFT_OUT in report["limitations"]


def test_the_publish_guard_stops_a_report_that_names_a_local_path(run, tmp_path, monkeypatch):
    real = onnx_convert._folder_report

    def leaky(*args, **kwargs):
        report = real(*args, **kwargs)
        return OnnxFolderReport(**{**report.__dict__, "identity": str(tmp_path / "model")})

    monkeypatch.setattr(onnx_convert, "_folder_report", leaky)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish cpu-fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []


# ---------------------------------------------------------------------------
# Refusals: could not check, nothing run
# ---------------------------------------------------------------------------


def _refused(run: FakeRun, result, said: str) -> None:
    assert result.outcome is Outcome.UNCHECKED
    assert said in result.checks.checks[-1].detail, result.checks.checks[-1].detail
    assert run.builds == []
    assert result.not_attempted == result.request.recipes


def test_a_hub_id_is_refused(run, tmp_path):
    result = run_onnx_export(OnnxExportRequest(model=GEMMA, output_dir=tmp_path, recipes=("fp32",)))
    _refused(run, result, "local checkpoint directory")


@pytest.mark.parametrize(
    "record, said",
    [
        (_record(decision={"labels": ["a"]}), "records a decision"),
        (_record(direction="embedding"), "embedding one"),
        (_record(delivery="adapter"), "delivered an adapter"),
        (_record(declarations_sha256="sha256:ab"), "records tool declarations"),
        (_record(prompt_mode="prerendered"), "'prerendered' prompts"),
    ],
)
def test_a_checkpoint_this_folder_would_not_serve_as_trained_is_refused(
    run, provisions, tmp_path, record, said
):
    model = _checkpoint(tmp_path, record)
    _refused(run, run_onnx_export(_request(model, tmp_path)), said)
    assert provisions == []


def test_a_checkpoint_trained_on_declarations_is_refused_naming_its_model(run, tmp_path):
    model = _checkpoint(tmp_path, _record(declarations_sha256="sha256:ab"))
    result = run_onnx_export(_request(model, tmp_path))
    _refused(run, result, "records no tool path for " + result.identity)


FUNCTIONGEMMA = "google/functiongemma-270m-it"


def test_a_functiongemma_trained_on_declarations_is_built_with_tools_kept_raw(run, tmp_path):
    record = _record(base_model=FUNCTIONGEMMA, declarations_sha256="sha256:ab")
    result = run_onnx_export(_request(_checkpoint(tmp_path, record), tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert result.family == "functiongemma"
    written = onnx_templates.folder_template("functiongemma", "{{ messages }}")
    assert written is not None
    folders = [e.folder for e in result.exports if e.folder is not None]
    assert folders
    for folder in folders:
        assert (folder / "chat_template.jinja").read_text(encoding="utf-8") == written[0]
    assert run.probe_specs
    for spec in run.probe_specs:
        assert spec["conversations"] == onnx_templates.probe_cases(True)


def test_a_functiongemma_named_by_base_model_is_built(run, tmp_path):
    model = _checkpoint(tmp_path, None)
    result = run_onnx_export(_request(model, tmp_path, base_model=FUNCTIONGEMMA))
    assert result.outcome is Outcome.PASSED, _checks(result)


def test_a_family_without_a_tool_path_is_probed_without_declarations(run, tmp_path):
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert run.probe_specs
    for spec in run.probe_specs:
        assert spec["conversations"] == onnx_templates.probe_cases(False)
        assert all(case["tools"] is None for case in spec["conversations"])


def test_a_lora_adapter_directory_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (model / "adapter_config.json").write_text("{}", encoding="utf-8")
    _refused(run, run_onnx_export(_request(model, tmp_path)), "LoRA adapter")


@pytest.mark.parametrize(
    "base, said",
    [
        ("Qwen/Qwen3.5-9B", "convert onnx has not been built for this size"),
        ("Qwen/Qwen3.5-35B-A3B", "convert onnx has not been built for this size"),
        ("Qwen/Qwen3.5-27B", "convert onnx has not been built for this size"),
        ("google/gemma-4-26B-A4B-it", "not 26B-A4B (a mixture of experts) or 12B"),
        ("google/gemma-4-12B-it", "gemma-4: not built through mobius here"),
        ("org/some-llama", "no rule of litetune's names this checkpoint's family"),
        ("google/gemma-3-4b-it", "convert onnx has not been built for this size"),
        ("google/gemma-3-27b-it", "convert onnx has not been built for this size"),
        ("Qwen/Qwen3-4B", "convert onnx has not been built for this size"),
        ("Qwen/Qwen2.5-7B-Instruct", "convert onnx has not been built for this size"),
    ],
)
def test_what_the_scope_does_not_hold_is_refused_with_its_reason(run, tmp_path, base, said):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path, base_model=base)), said)


def test_a_size_the_onnx_table_does_not_hold_is_refused_even_where_a_rule_names_it(
    run, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        onnx_convert, "SIZES", tuple(s for s in onnx_convert.SIZES if s.name != "gemma-3-270m")
    )
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    _refused(run, result, "convert onnx has not been built for this size")


def test_an_unnamed_gemma3_text_checkpoint_is_refused_until_named(run, tmp_path):
    model = _checkpoint(tmp_path, None)
    _refused(run, run_onnx_export(_request(model, tmp_path)), "pass --base-model")


def test_base_model_cannot_relabel_a_checkpoint_that_says_what_it_is(run, tmp_path):
    config = {"model_type": "qwen3_5", "hidden_size": 1024, "num_hidden_layers": 24}
    model = _checkpoint(tmp_path, None, config=config)
    result = run_onnx_export(_request(model, tmp_path, base_model="Qwen/Qwen3-0.6B"))
    _refused(run, result, "the checkpoint itself is qwen-3.5")


def test_a_checkpoint_whose_config_is_not_the_named_size_is_refused(run, tmp_path):
    config = {"model_type": "gemma3_text", "hidden_size": 2560, "num_hidden_layers": 34}
    model = _checkpoint(tmp_path, None, config=config)
    result = run_onnx_export(_request(model, tmp_path, base_model=GEMMA))
    _refused(run, result, "it is not that model")


def test_a_base_model_of_another_family_than_the_record_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, base_model="Qwen/Qwen3-0.6B"))
    _refused(run, result, "different families")


def test_an_existing_folder_is_not_written_over(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (tmp_path / "out" / "cuda-int8").mkdir(parents=True)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    _refused(run, result, "already exists")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cuda-int8"]


def test_a_linked_output_root_is_written_under_the_folder_it_points_at(run, tmp_path):
    """Owner, 2026-12-17: --output-dir may be a link (audit 2 had it published through one
    unchecked); it is resolved once, and a link below it is refused."""
    model = _checkpoint(tmp_path, _record())
    (tmp_path / "actual").mkdir()
    (tmp_path / "out").symlink_to(tmp_path / "actual")
    request = _request(model, tmp_path)
    assert request.output_dir == (tmp_path / "actual").resolve()
    result = run_onnx_export(request)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert sorted(p.name for p in (tmp_path / "actual").iterdir()) == ["cpu-fp32", "webgpu-fp32"]


def test_a_link_at_a_recipe_folder_is_refused(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    (tmp_path / "out").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "out" / "cpu-fp32").symlink_to(tmp_path / "elsewhere")
    result = run_onnx_export(_request(model, tmp_path))
    _refused(run, result, "already exists")
    assert list((tmp_path / "elsewhere").iterdir()) == []


def test_a_folder_that_appears_during_the_build_is_left_alone(run, tmp_path):
    run.on_build = lambda out: (tmp_path / "out" / "cpu-fp32").mkdir(exist_ok=True)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish cpu-fp32"] == "could_not_check"
    assert list((tmp_path / "out" / "cpu-fp32").iterdir()) == []
    assert _checks(result)["onnx publish webgpu-fp32"] == "passed"


def test_a_platform_on_the_refused_list_is_refused(run, tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "REFUSED_PLATFORMS", frozenset({sys.platform}))
    _refused(run, run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path)), "not su")


def test_the_refused_platforms_start_empty():
    assert onnx_convert.REFUSED_PLATFORMS == frozenset()
    assert onnx_convert.host_refusal("win32") is None


def test_without_provisioning_an_environment_that_is_not_there_is_could_not_check(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, auto_provision=False))
    assert result.outcome is Outcome.UNCHECKED
    assert _checks(result)[onnx_convert.ENV_CHECK] == "could_not_check"
    assert "is not provisioned at" in result.checks.checks[-1].detail
    assert fake.calls == []


def test_a_provisioning_that_raises_is_could_not_check(tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    buildable_here(monkeypatch)

    def provision(self, events=None, force: bool = False) -> Path:
        raise RuntimeError("no network")

    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    fake = FakeRun()
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)[onnx_convert.ENV_CHECK] == "could_not_check"
    assert "no network" in result.checks.checks[-1].detail
    assert fake.builds == []


def test_an_output_folder_that_cannot_be_made_is_could_not_check(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    result = run_onnx_export(
        OnnxExportRequest(model=str(model), output_dir=blocker / "out", recipes=("fp32",))
    )
    assert _checks(result)[onnx_convert.OUTPUT_CHECK] == "could_not_check"
    assert run.builds == [] and result.not_attempted == ("fp32",)


# ---------------------------------------------------------------------------
# A build or probe that does not finish, or fails
# ---------------------------------------------------------------------------


def test_a_builder_that_exits_1_fails_the_recipe_and_publishes_nothing(run, tmp_path):
    run.builder_returncode = 1
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert _checks(result)["onnx build cpu-fp32"] == "failed"
    assert "builder said no" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []
    assert result.exports[0].outcome is Outcome.FAILED and not result.exports[0].published


def test_a_builder_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.builder_returncode = -9
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx build cpu-fp32"] == "could_not_check"
    assert list((tmp_path / "out").iterdir()) == []


def test_a_builder_that_runs_out_of_time_is_could_not_check(run, tmp_path):
    run.builder_raises = subprocess.TimeoutExpired("builder", 5)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path, timeout_s=5))
    assert _checks(result)["onnx build cpu-fp32"] == "could_not_check"
    assert "within 5s" in _last(result)


def test_a_builder_that_writes_no_folder_fails(run, tmp_path):
    run.builder_writes_nothing = True
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx build cpu-fp32"] == "failed"
    assert "wrote no genai_config.json" in _last(result)


def test_one_failed_recipe_does_not_stop_the_next(run, tmp_path):
    calls = {"n": 0}

    def fail_first(out: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            (out / "model.onnx").unlink()

    run.on_build = fail_first
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    assert _checks(result)["onnx build cpu-fp32"] == "failed"
    assert _checks(result)["onnx publish cuda-int8"] == "passed"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "cpu-int8",
        "cuda-int8",
        "webgpu-fp32",
        "webgpu-int8",
    ]
    assert [e.outcome for e in result.exports] == [Outcome.FAILED] + [Outcome.PASSED] * 4


def test_an_unexpected_fault_in_one_recipe_keeps_the_other_published(run, tmp_path, monkeypatch):
    real = onnx_convert._probe

    def flaky(request, export, events, staging, *rest):
        if export.recipe == "int8":
            raise RuntimeError("something nobody expected")
        return real(request, export, events, staging, *rest)

    monkeypatch.setattr(onnx_convert, "_probe", flaky)
    model = _checkpoint(tmp_path, _record())
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32", "int8")))
    assert _checks(result)["onnx publish cpu-fp32"] == "passed"
    assert _checks(result)["onnx folder cpu-int8"] == "could_not_check"
    assert "nothing published" in _last(result)
    assert (tmp_path / "out" / "cpu-fp32" / REPORT_NAME).is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cpu-fp32", "webgpu-fp32"]


@pytest.mark.parametrize(
    "answer, outcome, said",
    [
        ({"ok": False, "phase": "og_load", "reason": "Invalid regex"}, "failed", "Invalid regex"),
        ({"ok": False, "phase": "og_render", "reason": "template"}, "failed", "og_render"),
        ({"ok": False, "phase": "import", "reason": "No module"}, "could_not_check", "import"),
        (
            {"ok": False, "phase": "hf_tokenizer", "reason": "gated"},
            "could_not_check",
            "hf_tokenizer",
        ),
        ({**OK_PROBE, "same_text": False}, "failed", "text identical: False, ids identical: True"),
        ({**OK_PROBE, "same_ids": False}, "failed", "ids identical: False"),
        ({**OK_PROBE, "same_ids": "yes"}, "could_not_check", "does not say what it compared"),
        ({**OK_PROBE, "og_ids": ["2"]}, "could_not_check", "does not say what it compared"),
        (["not", "a", "dict"], "could_not_check", "not an object"),
    ],
)
def test_the_probe_answer_is_read_strictly(run, tmp_path, answer, outcome, said):
    run.probe_answer = answer
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == outcome
    assert said in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


def test_a_probe_that_exits_non_zero_is_not_passed_whatever_it_wrote(run, tmp_path):
    run.probe_returncode = 1
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == "could_not_check"
    assert "exited 1" in _last(result)


def test_a_probe_that_exits_0_without_an_answer_is_could_not_check(run, tmp_path):
    run.probe_writes = False
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == "could_not_check"
    assert "no readable answer" in _last(result)


def test_a_probe_killed_by_a_signal_is_could_not_check(run, tmp_path):
    run.probe_returncode = -9
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == "could_not_check"


def test_probe_verdict_passes_only_a_whole_agreeing_answer():
    assert probe_verdict("p", OK_PROBE).outcome is Outcome.PASSED
    assert probe_verdict("p", {**OK_PROBE, "ok": "true"}).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------


def test_scrub_removes_the_key_and_reports_its_name_not_its_value(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"vocab_file": "/home/someone/tokenizer.model", "pad_token": "<pad>"}),
        encoding="utf-8",
    )
    assert scrub_vocab_file(tmp_path) == {"tokenizer_config.json": ["vocab_file"]}
    assert json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8")) == {
        "pad_token": "<pad>"
    }
    assert scrub_vocab_file(tmp_path) == {}
    (tmp_path / "tokenizer_config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not an object"):
        scrub_vocab_file(tmp_path)


def test_the_search_finds_a_path_split_across_two_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "_CHUNK", 8)
    (tmp_path / "f").write_bytes(b"0123456/home/someone/x9")
    files, leaks = folder_digests(tmp_path, [b"/home/someone"])
    assert leaks == {"f": ["/home/someone"]}
    assert files["f"].bytes == 23 and files.total_bytes == 23


def test_a_digest_round_trips_and_refuses_what_it_did_not_write(tmp_path):
    (tmp_path / "a").write_bytes(b"x")
    files, _ = folder_digests(tmp_path)
    assert FolderDigest.parse(files.as_dict()) == files
    assert FolderDigest.parse({"a": {"bytes": 1}}) is None
    assert FolderDigest.parse([]) is None


def test_the_settings_verify_does_not_apply_are_every_non_greedy_one():
    search = {**GREEDY_SEARCH, "num_beams": 4, "repetition_penalty": 1.1}
    assert settings_not_applied(search) == {"num_beams": 4, "repetition_penalty": 1.1}
    said = sampling_limitation(search) or ""
    assert "num_beams=4" in said and "repetition_penalty=1.1" in said
    assert settings_not_applied(dict(GREEDY_SEARCH)) == {}
    assert sampling_limitation(dict(GREEDY_SEARCH)) is None
    assert sampling_limitation(None) is None


def test_the_greedy_settings_cover_what_the_builder_writes():
    """Every key of the builder's search block (onnxruntime-genai 0.20.0's builders/base.py)
    but max_length and the cache layout."""
    written = {
        "diversity_penalty", "do_sample", "early_stopping", "length_penalty", "max_length",
        "min_length", "no_repeat_ngram_size", "num_beams", "num_return_sequences",
        "past_present_share_buffer", "repetition_penalty", "temperature", "top_k", "top_p",
    }  # fmt: skip
    assert set(GREEDY_SEARCH) == written - {"max_length", "past_present_share_buffer"}


# Records each Config, clear_providers and Model call in FAKE_OG_LOG, so a test can see that the
# probe cleared the folder's providers before loading it.
_FAKE_OG = r"""
import json
import os


def _log(entry):
    if os.environ.get("FAKE_OG_LOG"):
        with open(os.environ["FAKE_OG_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


class Config:
    def __init__(self, folder):
        self.folder = folder
        self.cleared = False
        _log({"call": "Config", "folder": folder})

    def clear_providers(self):
        self.cleared = True
        _log({"call": "clear_providers"})


class Model:
    def __init__(self, source):
        folder = source.folder if isinstance(source, Config) else source
        cleared = source.cleared if isinstance(source, Config) else False
        _log({"call": "Model", "folder": folder, "cleared": cleared})
        if folder == "unloadable":
            raise RuntimeError("Invalid regex")

class Tokenizer:
    def __init__(self, model):
        pass
    def apply_chat_template(self, messages, add_generation_prompt=False):
        text = "".join(m["content"] for m in json.loads(messages))
        return "<bos>" + text + RENDER_SUFFIX
    def encode(self, text):
        return [len(w) for w in text.split()]
"""

_FAKE_TRANSFORMERS = r"""
class _Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "<bos>" + messages[0]["content"] + "|"
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [len(w) for w in text.split()]}

class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        if path == "gated":
            raise OSError("gated repo")
        return _Tok()
"""


def _run_probe(
    tmp_path: Path,
    folder: str = "f",
    checkpoint: str = "c",
    suffix: str = "|",
    transformers: str = _FAKE_TRANSFORMERS,
    **spec_extra: Any,
):
    shim = tmp_path / "shim"
    (shim / "onnxruntime_genai").mkdir(parents=True, exist_ok=True)
    (shim / "onnxruntime_genai" / "__init__.py").write_text(
        f"RENDER_SUFFIX = {suffix!r}\n" + _FAKE_OG, encoding="utf-8"
    )
    (shim / "transformers").mkdir(exist_ok=True)
    (shim / "transformers" / "__init__.py").write_text(transformers, encoding="utf-8")
    script = tmp_path / PROBE_SCRIPT_NAME
    script.write_text(onnx_convert._PROBE_SCRIPT, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {"folder": folder, "checkpoint": checkpoint, "answer": str(answer), **spec_extra}
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(shim), "FAKE_OG_LOG": str(tmp_path / "og.log")},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(answer.read_text(encoding="utf-8"))


def _og_calls(tmp_path: Path) -> list[dict[str, Any]]:
    log = tmp_path / "og.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


# A tokenizer whose template, like Qwen3.5-4B's, renders otherwise with thinking off.
_THINKING_TRANSFORMERS = _FAKE_TRANSFORMERS.replace(
    """    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "<bos>" + messages[0]["content"] + "|"
""",
    """    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None):
        return "<bos>" + messages[0]["content"] + ("|off" if enable_thinking is False else "|")
""",
)


@pytest.mark.parametrize("thinking, same", [(False, True), (None, False)])
def test_the_probe_script_renders_the_reference_with_the_setting_it_is_handed(
    tmp_path, thinking, same
):
    assert _THINKING_TRANSFORMERS != _FAKE_TRANSFORMERS
    got = _run_probe(
        tmp_path, suffix="|off", transformers=_THINKING_TRANSFORMERS, enable_thinking=thinking
    )
    assert got["ok"] is True, got
    assert got["same_text"] is same


@pytest.mark.parametrize("suffix, same", [("|", True), ("|x", False)])
def test_the_probe_script_renders_through_both_and_compares(tmp_path, suffix, same):
    got = _run_probe(tmp_path, suffix=suffix)
    assert got["ok"] is True, got
    assert got["same_text"] is same
    assert probe_verdict("p", got).outcome is (Outcome.PASSED if same else Outcome.FAILED)


def test_the_probe_script_loads_the_folder_with_its_providers_cleared(tmp_path):
    """A folder built for CUDA or WebGPU is rendered on the CPU: the probe opens it through a
    Config whose providers it cleared, not by its path."""
    got = _run_probe(tmp_path)
    assert got["ok"] is True, got
    assert _og_calls(tmp_path) == [
        {"call": "Config", "folder": "f"},
        {"call": "clear_providers"},
        {"call": "Model", "folder": "f", "cleared": True},
    ]


@pytest.mark.parametrize(
    "folder, checkpoint, phase", [("unloadable", "c", "og_load"), ("f", "gated", "hf_tokenizer")]
)
def test_the_probe_script_names_the_phase_it_stopped_at(tmp_path, folder, checkpoint, phase):
    got = _run_probe(tmp_path, folder=folder, checkpoint=checkpoint)
    assert got["ok"] is False and got["phase"] == phase


def test_the_probe_script_says_an_import_it_could_not_make(tmp_path):
    script = tmp_path / PROBE_SCRIPT_NAME
    script.write_text(onnx_convert._PROBE_SCRIPT, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"folder": "f", "checkpoint": "c", "answer": str(answer)}), encoding="utf-8"
    )
    empty = tmp_path / "empty"
    (empty / "onnxruntime_genai").mkdir(parents=True)
    (empty / "onnxruntime_genai" / "__init__.py").write_text(
        "raise ImportError('no og here')\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, str(script), str(spec)],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(empty)},
        check=False,
    )
    got = json.loads(answer.read_text(encoding="utf-8"))
    assert got["ok"] is False and got["phase"] == "import" and "no og here" in got["reason"]
    assert probe_verdict("p", got).outcome is Outcome.UNCHECKED


def test_a_folder_that_renders_every_tool_case_alike_passes():
    got = {**OK_PROBE, "conversations": {"same": 10, "n": 10, "first_difference": None}}
    assert probe_verdict("p", got).outcome is Outcome.PASSED


def test_a_folder_that_renders_one_tool_case_otherwise_is_not_published():
    first = {"case": 3, "hf": "a", "og": "b"}
    got = {**OK_PROBE, "conversations": {"same": 9, "n": 10, "first_difference": first}}
    check = probe_verdict("p", got)
    assert check.outcome is Outcome.FAILED
    assert "1 of 10 conversations otherwise" in check.detail
    assert check.observed == {"first_difference": first}


@pytest.mark.parametrize(
    "tools",
    [
        {"same": 0, "n": 0},
        {"same": 11, "n": 10},
        {"same": True, "n": 1},
        {"same": "10", "n": 10},
        {"same": -1, "n": 3},
        {"n": 10},
        [10, 10],
    ],
)
def test_a_tool_case_answer_that_does_not_count_is_not_a_verdict(tools):
    assert probe_verdict("p", {**OK_PROBE, "conversations": tools}).outcome is Outcome.UNCHECKED


# ---------------------------------------------------------------------------
# Through the CLI
# ---------------------------------------------------------------------------


def _cli(model: Path, out: Path, *extra: str) -> int:
    return cli.main(["convert", "onnx", "--model", str(model), "--output-dir", str(out), *extra])


def test_the_cli_builds_and_exits_by_the_outcome(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, _record())
    assert _cli(model, tmp_path / "out", "--recipe", "int8", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == ONNX_SCHEMA and payload["outcome"] == "passed"
    assert [e["variant"] for e in payload["exports"]] == ["cpu-int8", "cuda-int8", "webgpu-int8"]
    assert [b["timeout"] for b in run.builds] == [DEFAULT_TIMEOUT_S] * 3


def test_the_cli_passes_its_timeout(run, tmp_path):
    model = _checkpoint(tmp_path, _record())
    assert _cli(model, tmp_path / "out", "--recipe", "fp32", "--timeout-s", "9") == 0
    assert [b["timeout"] for b in run.builds] == [9, 9]


def test_the_cli_reads_the_base_model_from_train_metrics(run, tmp_path, capsys):
    model = _checkpoint(tmp_path, None)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"base_model": GEMMA}), encoding="utf-8")
    code = _cli(model, tmp_path / "out", "--recipe", "fp32", "--train-metrics", str(metrics))
    assert code == 0, capsys.readouterr()


def test_the_cli_exits_1_when_a_build_failed(run, tmp_path):
    run.builder_returncode = 1
    assert _cli(_checkpoint(tmp_path, _record()), tmp_path / "o", "--recipe", "fp32") == 1


def test_the_cli_help_names_exactly_the_sizes_accepted():
    parser = cli.build_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    formats = next(
        a for a in commands.choices["convert"]._actions if isinstance(a, argparse._SubParsersAction)
    )
    description = formats.choices["onnx"].description or ""
    for size in onnx_convert.SIZES:
        assert size.name in description, size.name


def test_the_folder_reports_outcome_is_its_checks_outcome(tmp_path):
    """Read off the checks, not written as "passed": a report built while a check stands
    unchecked says so (publish stops such a recipe first today)."""
    from litetune.checks import Check, CheckSet

    model = _checkpoint(tmp_path, _record())
    request = _request(model, tmp_path)
    result = onnx_convert.OnnxExportResult(request=request, family="gemma-3-text")
    export = onnx_convert.OnnxExport(recipe="fp32", checks=CheckSet(name="r"))
    export.checks.add(Check.unchecked("onnx probe cpu-fp32", "stood"))
    staging = onnx_convert._Staging(tmp_path / "staging")
    staging.out.mkdir(parents=True)
    (staging.out / GENAI_CONFIG).write_text(json.dumps({"search": {}}), encoding="utf-8")
    files, _ = folder_digests(staging.out)
    report = onnx_convert._folder_report(request, result, export, staging, files, {}, {}, [])
    assert report.outcome == "could_not_check"


# ---------------------------------------------------------------------------
# Publishing is one rename that does not replace
# ---------------------------------------------------------------------------


def _leftovers(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "out").iterdir() if p.name.startswith("."))


def test_an_empty_folder_at_the_target_is_not_replaced_and_staging_is_cleaned(run, tmp_path):
    run.on_build = lambda out: (tmp_path / "out" / "cpu-fp32").mkdir(exist_ok=True)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish cpu-fp32"] == "could_not_check"
    assert list((tmp_path / "out" / "cpu-fp32").iterdir()) == []
    assert _checks(result)["onnx publish webgpu-fp32"] == "passed"
    assert _leftovers(tmp_path) == []
    assert not result.exports[0].published


def test_a_rename_that_fails_leaves_nothing_at_the_target(run, tmp_path, monkeypatch):
    import errno

    def full(src, dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(onnx_convert, "rename_no_replace", full)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish cpu-fp32"] == "could_not_check"
    assert "No space left on device" in _last(result) and "nothing was published" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


def test_publishing_moves_the_finished_folder_in_one_rename(run, tmp_path, monkeypatch):
    moves: list[tuple[Path, Path]] = []
    real = onnx_convert.rename_no_replace

    def watched(src, dst):
        assert (Path(src) / REPORT_NAME).is_file(), "the report goes in before the rename"
        moves.append((Path(src), Path(dst)))
        return real(src, dst)

    monkeypatch.setattr(onnx_convert, "rename_no_replace", watched)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert [dst for _, dst in moves] == [tmp_path / "out" / v for v in ("cpu-fp32", "webgpu-fp32")]
    assert _leftovers(tmp_path) == []


def test_no_replace_rename_refuses_an_existing_target_and_keeps_the_source(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "f").write_text("x", encoding="utf-8")
    dst.mkdir()
    with pytest.raises(FileExistsError):
        onnx_convert.rename_no_replace(src, dst)
    assert (src / "f").is_file() and list(dst.iterdir()) == []
    dst.rmdir()
    method = onnx_convert.rename_no_replace(src, dst)
    assert (dst / "f").is_file() and not src.exists()
    if sys.platform in ("darwin", "linux"):
        assert method in (onnx_convert.RENAME_EXCL_METHOD, onnx_convert.RENAME_NOREPLACE_METHOD)


@pytest.mark.parametrize("missing", ["unavailable", "einval", "enosys"])
def test_without_the_primitive_the_rename_falls_back_and_says_so(tmp_path, monkeypatch, missing):
    import errno

    def native(src, dst):
        if missing == "unavailable":
            return None
        raise OSError(errno.EINVAL if missing == "einval" else errno.ENOSYS, missing)

    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", native)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    assert onnx_convert.rename_no_replace(src, dst) == onnx_convert.FALLBACK_METHOD
    assert dst.is_dir()
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(FileExistsError):
        onnx_convert.rename_no_replace(other, dst)


def test_the_fallback_is_named_in_the_publish_check(run, tmp_path, monkeypatch):
    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", lambda src, dst: None)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx publish cpu-fp32"] == "passed"
    detail = next(
        c.detail for c in result.exports[0].checks.checks if c.name == "onnx publish cpu-fp32"
    )
    assert onnx_convert.FALLBACK_METHOD in detail


# ---------------------------------------------------------------------------
# A malformed convert.json is not trusted, and never raises
# ---------------------------------------------------------------------------

_FIELDS = [
    "outcome", "checks", "request", "environment", "toolchain", "identity", "prompt_mode",
    "sampling_defaults", "settings_not_applied", "generation_config_differences", "scrubbed",
    "probe", "limitations",
]  # fmt: skip


def _malformed_cases() -> list[tuple[str, Any]]:
    cases: list[tuple[str, Any]] = []
    for name in _FIELDS:
        cases += [(name, 1), (name, "x" if name not in ("identity", "outcome") else 3)]
        if name not in ("toolchain", "prompt_mode", "sampling_defaults"):
            cases += [(name, None), (name, "<missing>")]
    cases += [("checks", [1]), ("limitations", [1]), ("checks", [{"name": 1}])]
    # Unhashable JSON values reach a membership test against a mapping or set.
    for name in ("recipe", "family", "prompt_mode", "outcome"):
        cases += [(name, []), (name, {})]
    return cases


@pytest.mark.parametrize("field_name, value", _malformed_cases())
def test_a_malformed_report_field_is_a_problem_not_an_exception(run, tmp_path, field_name, value):
    run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    path = tmp_path / "out" / "cpu-fp32" / REPORT_NAME
    report = json.loads(path.read_text(encoding="utf-8"))
    if value == "<missing>":
        report.pop(field_name)
    else:
        report[field_name] = value
    parsed, problem = OnnxFolderReport.parse(report)
    assert parsed is None and problem is not None and field_name in problem
    path.write_text(json.dumps(report), encoding="utf-8")
    folder = onnx_folder(tmp_path / "out" / "cpu-fp32")
    assert folder is not None and folder.report is None and folder.report_problem


def test_a_report_parse_that_raises_anyway_is_not_trusted(tmp_path, monkeypatch):
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / GENAI_CONFIG).write_text("{}", encoding="utf-8")
    (folder / REPORT_NAME).write_text("{}", encoding="utf-8")

    def boom(value):
        raise RecursionError("deep")

    monkeypatch.setattr(OnnxFolderReport, "parse", staticmethod(boom))
    found = onnx_folder(folder)
    assert found is not None and found.report is None and "deep" in (found.report_problem or "")


@pytest.mark.parametrize(
    "code, raised",
    [("EACCES", PermissionError), ("ENOTEMPTY", FileExistsError), ("EEXIST", FileExistsError)],
)
def test_a_failure_of_the_primitive_is_not_papered_over_by_the_fallback(
    tmp_path, monkeypatch, code, raised
):
    import errno

    def native(src, dst):
        raise OSError(getattr(errno, code), code)

    monkeypatch.setattr(onnx_convert, "_native_rename_no_replace", native)
    monkeypatch.setattr(onnx_convert.sys, "platform", "linux")
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with pytest.raises(raised):
        onnx_convert.rename_no_replace(src, dst)
    assert src.is_dir() and not dst.exists()


# ---------------------------------------------------------------------------
# Qwen 3.5
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures"
QWEN35_4B_TEMPLATE = (FIXTURES / "qwen3.5-4b-851bf6e.chat_template.jinja").read_text(
    encoding="utf-8"
)
QWEN35_08B_TEMPLATE = (FIXTURES / "qwen3.5-0.8b-2fc0636.chat_template.jinja").read_text(
    encoding="utf-8"
)
# config.json of a Qwen3.5-4B `tune` wrote: the text model's class, its shapes at the top.
QWEN35_4B_TUNED_CONFIG = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5_text",
    "hidden_size": 2560,
    "num_hidden_layers": 32,
}
# Qwen/Qwen3.5-0.8B's own, its text shapes under text_config.
QWEN35_08B_BASE_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {"model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 24},
}


def _qwen35_4b(tmp_path: Path, **record: Any) -> Path:
    return _checkpoint(
        tmp_path,
        _record(base_model="Qwen/Qwen3.5-4B", enable_thinking=False, **record),
        config=QWEN35_4B_TUNED_CONFIG,
    )


def _writes_template(text: str) -> Callable[[Path], None]:
    def write(out: Path) -> None:
        (out / "chat_template.jinja").write_text(text, encoding="utf-8", newline="")

    return write


@pytest.mark.parametrize(
    "recipe, pairs",
    [("fp32", ["exclude_mtp=true"]), ("int4", ["algo_config=k_quant_last", "exclude_mtp=true"])],
)
def test_qwen35_is_built_without_its_mtp_head_by_the_alias_launcher(recipe, pairs):
    from pathlib import PurePosixPath

    argv = onnx_convert.builder_argv(
        PurePosixPath("/m"), PurePosixPath("/o"), PurePosixPath("/c"), "cpu", recipe, "qwen-3.5"
    )
    assert argv[:2] == ["python", "-c"]
    assert '{"Qwen3_5ForCausalLM": "Qwen3_5ForConditionalGeneration"}' in argv[2]
    assert argv[3:] == [
        "-i", "/m", "-o", "/o", "-p", recipe, "-e", "cpu", "-c", "/c", "--extra_options", *pairs,
    ]  # fmt: skip
    assert onnx_convert.recorded_argv("cpu", recipe, "qwen-3.5")[3:5] == ["-i", "<checkpoint>"]


def test_every_other_family_is_built_by_the_module_as_before():
    from pathlib import PurePosixPath

    for family in ("gemma-3-text", "qwen-3", "lfm2", None):
        argv = onnx_convert.builder_argv(
            PurePosixPath("/m"), PurePosixPath("/o"), PurePosixPath("/c"), "cpu", "fp32", family
        )
        assert argv[:3] == ["python", "-m", BUILDER_MODULE]
        assert "--extra_options" not in argv


def _launch(code: str, architectures: list[str] | None) -> list[str] | None:
    """Run `ALIAS_LAUNCHER` against a stand-in transformers and runpy: what the builder module,
    loading its config, sees as the class (None where the config names none)."""
    import sys
    import types

    seen: list[list[str] | None] = []
    loaded: list[tuple[Any, ...]] = []

    class AutoConfig:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
            loaded.append((args, kwargs))
            return types.SimpleNamespace(
                architectures=None if architectures is None else list(architectures)
            )

    def run_module(name: str, **kwargs: Any) -> None:
        assert name == BUILDER_MODULE
        assert kwargs == {"run_name": "__main__", "alter_sys": True}
        config = sys.modules["transformers"].AutoConfig.from_pretrained(
            "/m", trust_remote_code=False
        )
        assert loaded[-1] == (("/m",), {"trust_remote_code": False})
        seen.append(config.architectures)

    fake_transformers = types.SimpleNamespace(AutoConfig=AutoConfig)
    fake_runpy = types.SimpleNamespace(run_module=run_module)
    saved = {k: sys.modules.get(k) for k in ("transformers", "runpy")}
    sys.modules["transformers"] = fake_transformers  # type: ignore[assignment]
    sys.modules["runpy"] = fake_runpy  # type: ignore[assignment]
    try:
        exec(compile(code, "<launcher>", "exec"), {})
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return seen[0]


@pytest.mark.parametrize(
    "given, seen",
    [
        (["Qwen3_5ForCausalLM"], ["Qwen3_5ForConditionalGeneration"]),
        (["Qwen3_5ForConditionalGeneration"], ["Qwen3_5ForConditionalGeneration"]),
        (["SomethingElse", "Qwen3_5ForCausalLM"], ["SomethingElse", "Qwen3_5ForCausalLM"]),
        (["Qwen3_5ForCausalLM", "Extra"], ["Qwen3_5ForConditionalGeneration", "Extra"]),
        ([], []),
        (None, None),
    ],
)
def test_the_launcher_renames_only_the_tuned_class_and_runs_the_builder(given, seen):
    code = onnx_convert.builder_launcher("qwen-3.5")[2]
    assert _launch(code, given) == seen


def test_the_4bs_template_is_closed_into_the_08bs_byte_for_byte():
    assert onnx_convert.thinking_off_template(QWEN35_4B_TEMPLATE) == QWEN35_08B_TEMPLATE


@pytest.mark.parametrize(
    "text",
    [
        QWEN35_08B_TEMPLATE,
        QWEN35_4B_TEMPLATE + "\n",
        QWEN35_4B_TEMPLATE.replace("<|im_start|>", "<|im_begin|>", 1),
        "{{ messages }}",
    ],
)
def test_any_other_template_is_not_rewritten(text):
    assert onnx_convert.thinking_off_template(text) is None


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_a_template_with_the_4bs_sha_but_not_its_block_is_not_rewritten(monkeypatch):
    other = QWEN35_4B_TEMPLATE.replace(onnx_convert.QWEN35_THINKING_BLOCK, "{# other #}")
    assert other != QWEN35_4B_TEMPLATE
    monkeypatch.setattr(onnx_convert.models, "QWEN35_4B_TEMPLATE_SHA256", _sha(other))
    assert onnx_convert.thinking_off_template(other) is None


def test_a_template_cut_before_the_4bs_block_is_not_rewritten():
    cut = QWEN35_4B_TEMPLATE.removesuffix(onnx_convert.QWEN35_THINKING_BLOCK)
    assert cut + onnx_convert.QWEN35_CLOSED_BLOCK == QWEN35_08B_TEMPLATE
    assert onnx_convert.thinking_off_template(cut) is None


@pytest.fixture
def root_home(monkeypatch):
    monkeypatch.setattr(onnx_convert, "_one_name_homes", lambda: frozenset({b"/root"}))


@pytest.mark.parametrize(
    "content, named",
    [
        (b'{"vocab": {"/root": 13685}}', False),
        (b"\x1a>/model/layers.3/attn/q_rotary/MRotaryEmbedding/root_input/Cast/output_0", False),
        (b'{"path": "/root/w/q08/tuned/model"}', True),
        (b'{"path": "/root\\\\cache"}', True),
    ],
)
def test_root_is_a_local_path_only_where_a_path_continues(tmp_path, root_home, content, named):
    f = tmp_path / "f"
    f.write_bytes(content)
    _, found = onnx_convert.digest_and_search(f, [b"/root"])
    assert (found == [b"/root"]) is named


@pytest.mark.parametrize(
    "content, named",
    [
        (b'"/home/me"', True),
        (b"/home/me/x", True),
        (b"\x0a\x08/home/meB\x12", True),
        (b"/home/me", True),
        (b"/home/m", False),
    ],
)
def test_a_longer_path_is_named_wherever_it_is(tmp_path, root_home, content, named):
    f = tmp_path / "f"
    f.write_bytes(content)
    _, found = onnx_convert.digest_and_search(f, [b"/home/me"])
    assert bool(found) is named


@pytest.mark.parametrize(
    "needle, content",
    [
        (b"ckpts/q08", b'{"_name_or_path": "ckpts/q08"}'),
        (b"/data", b'{"_name_or_path": "/data"}'),
        (b"D:\\data", b"\x0aD:\\dataB"),
        (b"C:\\Users\\me", b"\x0aC:\\Users\\meB"),
        (b"C:\\\\Users\\\\me", b'{"p": "C:\\\\Users\\\\me"}'),
    ],
)
def test_a_path_that_is_not_a_one_name_home_is_named_wherever_it_is(
    tmp_path, root_home, needle, content
):
    f = tmp_path / "f"
    f.write_bytes(content)
    assert onnx_convert.digest_and_search(f, [needle])[1] == [needle]


@pytest.mark.parametrize(
    "paths, expected",
    [
        ([PurePosixPath("/root")], {b"/root"}),
        ([PurePosixPath("/home/me")], set()),
        ([PurePosixPath("/")], set()),
        # a home that links elsewhere: each spelling judged by itself
        ([PurePosixPath("/root"), PurePosixPath("/home/alice")], {b"/root"}),
        ([PurePosixPath("/home/alice"), PurePosixPath("/root")], {b"/root"}),
        ([PureWindowsPath("C:\\")], set()),
        ([PureWindowsPath("C:\\root")], set()),
        ([PureWindowsPath("C:\\Users\\me")], set()),
    ],
)
def test_only_a_posix_folder_of_one_name_needs_a_path_below_it(paths, expected):
    assert onnx_convert.one_name_posix_paths(paths) == expected


class _LinkedHome:
    @staticmethod
    def absolute() -> PurePosixPath:
        return PurePosixPath("/home/alice")

    @staticmethod
    def resolve() -> PurePosixPath:
        return PurePosixPath("/root")


def test_a_home_that_links_to_root_gives_root_its_exception(monkeypatch):
    monkeypatch.setattr(onnx_convert.Path, "home", classmethod(lambda cls: _LinkedHome()))
    assert onnx_convert._one_name_homes() == {b"/root"}


def test_no_needles_reads_no_home(tmp_path, monkeypatch):
    def no_home() -> frozenset[bytes]:
        raise RuntimeError("no home")

    monkeypatch.setattr(onnx_convert, "_one_name_homes", no_home)
    f = tmp_path / "f"
    f.write_bytes(b"/root")
    assert onnx_convert.digest_and_search(f, ())[1] == []


@pytest.mark.parametrize("split", [1, 3, 5, 6])
@pytest.mark.parametrize("named", [True, False])
def test_a_path_split_across_chunks_is_decided_by_the_byte_after_it(
    tmp_path, monkeypatch, root_home, split, named
):
    """`split` bytes of `/root` and the byte after it lie in the first 16-byte chunk: the
    chunk ends inside the needle, right after it, or right after the byte that decides it."""
    monkeypatch.setattr(onnx_convert, "_CHUNK", 16)
    needle = b"/root"
    pad = b"x" * (16 - split)
    after = b"/" if named else b"_"
    f = tmp_path / "f"
    f.write_bytes(pad + needle + after + b"y" * 20)
    digest, found = onnx_convert.digest_and_search(f, [needle])
    assert bool(found) is named
    assert digest.bytes == len(pad) + len(needle) + 1 + 20


@pytest.mark.parametrize("pad", [0, 11, 16, 27])
def test_a_one_name_home_at_the_end_of_the_file_is_not_named(tmp_path, monkeypatch, root_home, pad):
    monkeypatch.setattr(onnx_convert, "_CHUNK", 16)
    f = tmp_path / "f"
    f.write_bytes(b"x" * pad + b"/root")
    assert onnx_convert.digest_and_search(f, [b"/root"])[1] == []


@pytest.mark.parametrize("split", [1, 4, 10, 11])
def test_a_longer_path_split_across_chunks_is_named(tmp_path, monkeypatch, split):
    """`split` bytes of an 11-byte path lie in the first 16-byte chunk; at 11 the path ends
    right at the chunk's end and is decided in the next window."""
    monkeypatch.setattr(onnx_convert, "_CHUNK", 16)
    needle = b"C:\\Users\\me"
    assert len(needle) == 11
    f = tmp_path / "f"
    f.write_bytes(b"x" * (16 - split) + needle + b"y" * 20)
    assert onnx_convert.digest_and_search(f, [needle])[1] == [needle]


def _engine_template(text: str) -> str:
    """`text` as the folder of a Qwen 3.5 checkpoint carries it (`onnx_templates`)."""
    from litetune import onnx_templates

    written = onnx_templates.folder_template("qwen-3.5", text)
    assert written is not None
    return written[0]


def test_a_closed_template_that_is_not_the_08bs_is_not_written(monkeypatch):
    monkeypatch.setattr(onnx_convert, "QWEN35_SMALL_TEMPLATE_SHA256", "0" * 64)
    assert onnx_convert.thinking_off_template(QWEN35_4B_TEMPLATE) is None


def test_a_4b_trained_with_thinking_off_gets_the_closed_template_in_every_folder(run, tmp_path):
    run.on_build = _writes_template(QWEN35_4B_TEMPLATE)
    result = run_onnx_export(_request(_qwen35_4b(tmp_path), tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    for variant in ("cpu-fp32", "webgpu-fp32"):
        folder = tmp_path / "out" / variant
        assert (folder / "chat_template.jinja").read_bytes() == _engine_template(
            QWEN35_08B_TEMPLATE
        ).encode()
        assert "Qwen/Qwen3.5-0.8B's template byte for byte" in _detail_of(
            result, f"onnx template {variant}"
        )
        report, _ = _report(tmp_path, variant)
        assert report["builder"]["options"] == ["--extra_options", "exclude_mtp=true"]
        assert report["builder"]["argv"][:2] == ["python", "-c"]
        assert report["builder"]["argv"][-2:] == ["--extra_options", "exclude_mtp=true"]
        assert report["family"] == "qwen-3.5"
        assert onnx_convert.QWEN35_LATER_TURNS in report["limitations"]
        assert "exclude_mtp=true" in _detail_of(result, f"onnx build {variant}")
    assert all(b["argv"][:2] == ["python", "-c"] for b in run.builds)


@pytest.mark.parametrize(
    "written",
    [
        QWEN35_4B_TEMPLATE.replace("\n", "\r\n").encode("utf-8"),
        QWEN35_4B_TEMPLATE.encode("utf-8") + b"\n",
    ],
)
def test_a_template_not_the_4bs_bytes_is_left_to_the_probe(run, tmp_path, written):
    run.on_build = lambda out: (out / "chat_template.jinja").write_bytes(written)
    result = run_onnx_export(_request(_qwen35_4b(tmp_path), tmp_path, recipes=("fp32",)))
    assert (tmp_path / "out" / "cpu-fp32" / "chat_template.jinja").read_bytes() == (
        _engine_template(written.decode("utf-8")).encode("utf-8")
    )
    assert "onnx template cpu-fp32" not in _checks(result)


def test_a_template_that_is_not_utf8_fails_its_check(run, tmp_path):
    run.on_build = lambda out: (out / "chat_template.jinja").write_bytes(b"\xff\xfe{{")
    result = run_onnx_export(_request(_qwen35_4b(tmp_path), tmp_path, recipes=("fp32",)))
    assert _checks(result)["onnx template cpu-fp32"] == "failed"
    assert "could not be read" in _detail_of(result, "onnx template cpu-fp32")


def test_a_4b_trained_with_thinking_on_keeps_the_builders_template(run, tmp_path):
    run.on_build = _writes_template(QWEN35_4B_TEMPLATE)
    model = _checkpoint(
        tmp_path,
        _record(base_model="Qwen/Qwen3.5-4B", enable_thinking=True),
        config=QWEN35_4B_TUNED_CONFIG,
    )
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    folder = tmp_path / "out" / "cpu-fp32"
    assert (folder / "chat_template.jinja").read_bytes() == _engine_template(
        QWEN35_4B_TEMPLATE
    ).encode()
    assert "onnx template cpu-fp32" not in _checks(result)


def test_the_probe_renders_the_reference_with_the_trained_setting(run, tmp_path):
    run.on_build = _writes_template(QWEN35_4B_TEMPLATE)
    run_onnx_export(_request(_qwen35_4b(tmp_path), tmp_path, recipes=("fp32",)))
    assert run.probe_specs and all(s["enable_thinking"] is False for s in run.probe_specs)


def test_a_checkpoint_trained_with_its_thinking_unset_keeps_the_builders_template(run, tmp_path):
    run.on_build = _writes_template(QWEN35_4B_TEMPLATE)
    model = _checkpoint(
        tmp_path, _record(base_model="Qwen/Qwen3.5-4B"), config=QWEN35_4B_TUNED_CONFIG
    )
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    folder = tmp_path / "out" / "cpu-fp32"
    assert (folder / "chat_template.jinja").read_bytes() == _engine_template(
        QWEN35_4B_TEMPLATE
    ).encode()
    assert "onnx template cpu-fp32" not in _checks(result)


def test_a_base_qwen35_is_sized_from_its_text_config(run, tmp_path):
    model = _checkpoint(tmp_path, None, name="Qwen3.5-0.8B", config=QWEN35_08B_BASE_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_a_tuned_2b_is_taken(run, tmp_path):
    config = {**QWEN35_4B_TUNED_CONFIG, "hidden_size": 2048, "num_hidden_layers": 24}
    model = _checkpoint(tmp_path, _record(base_model="Qwen/Qwen3.5-2B"), config=config)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert onnx_convert.size_of("Qwen/Qwen3.5-2B").name == "Qwen3.5-2B"


def test_another_familys_text_config_is_not_read(run, tmp_path):
    config = {**GEMMA_CONFIG, "text_config": {"hidden_size": 1, "num_hidden_layers": 1}}
    model = _checkpoint(tmp_path, _record(), config=config)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_a_tuned_qwen35_whose_text_config_is_not_an_object_is_sized_from_the_top(run, tmp_path):
    config = {**QWEN35_4B_TUNED_CONFIG, "text_config": "not an object"}
    model = _checkpoint(tmp_path, _record(base_model="Qwen/Qwen3.5-4B"), config=config)
    result = run_onnx_export(_request(model, tmp_path, recipes=("fp32",)))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_a_qwen35_name_no_rule_claims_is_refused_for_its_size():
    said = onnx_convert.family_refusal(None, "someone/my-qwen3.5-omni")
    assert said is not None and "has not been built for this size" in said


def test_a_qwen35_whose_text_config_is_another_size_is_refused(run, tmp_path):
    config = {**QWEN35_08B_BASE_CONFIG, "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 2560, "num_hidden_layers": 32}}  # fmt: skip
    model = _checkpoint(tmp_path, None, name="Qwen3.5-0.8B", config=config)
    _refused(run, run_onnx_export(_request(model, tmp_path)), "it is not that model")


# ---------------------------------------------------------------------------
# LFM2.5-VL: a folder that takes a picture
# ---------------------------------------------------------------------------

VL = "LiquidAI/LFM2.5-VL-450M"
VL_CONFIG = {
    "model_type": "lfm2_vl",
    "text_config": {"model_type": "lfm2", "hidden_size": 1024, "num_hidden_layers": 16},
    "vision_config": {"hidden_size": 768, "num_hidden_layers": 12},
}


def _processor(smart_resize: int = 1, resizes: int = 1) -> dict[str, Any]:
    """The processor_config.json builders/lfm2_vl.py writes (onnxruntime-genai 0.20.0)."""
    resize = {
        "operation": {
            "name": "resize",
            "type": "Resize",
            "attrs": {
                "height": 512,
                "width": 512,
                "interpolation": "LINEAR",
                "smart_resize": smart_resize,
                "min_pixels": 65536,
                "max_pixels": 262144,
                "patch_size": 16,
                "merge_size": 2,
            },
        }
    }
    decode = {"operation": {"name": "decode_image", "type": "DecodeImage"}}
    return {
        "processor": {
            "name": "lfm2_vl_image_processor",
            "transforms": [decode] + [resize] * resizes,
        }
    }


def _vl_build(
    graphs: tuple[str, ...] = ("vision.onnx", "embeddings.onnx"),
    vision: Any = "default",
    processor: Any = "default",
) -> Callable[[Path], None]:
    """What the builder adds for an lfm2_vl checkpoint given exclude_embeds=true."""

    def build(out: Path) -> None:
        for name in graphs:
            (out / name).write_bytes(b"graph")
        config = json.loads((out / GENAI_CONFIG).read_text(encoding="utf-8"))
        config["model"]["type"] = "lfm2_vl"
        if vision == "default":
            # On the decoder's provider, as onnxruntime-genai 0.20.0's builder writes it.
            config["model"]["vision"] = {
                "filename": "vision.onnx",
                "config_filename": "processor_config.json",
                "session_options": config["model"]["decoder"].get("session_options", {}),
            }
        elif vision is not None:
            config["model"]["vision"] = vision
        (out / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
        written = _processor() if processor == "default" else processor
        if written is not None:
            (out / "processor_config.json").write_text(
                written if isinstance(written, str) else json.dumps(written), encoding="utf-8"
            )

    return build


def _vl_checkpoint(tmp_path: Path, config: dict[str, Any] | None = None) -> Path:
    return _checkpoint(tmp_path, _record(base_model=VL), config=config or VL_CONFIG)


def test_a_family_s_builder_options_go_in_one_list_with_the_recipes():
    assert onnx_convert.builder_options("fp32", "lfm2.5-vl") == (
        "--extra_options",
        "exclude_embeds=true",
    )
    assert onnx_convert.builder_options("int4", "lfm2.5-vl") == (
        "--extra_options",
        "algo_config=k_quant_last",
        "exclude_embeds=true",
    )
    for family in (None, "gemma-3-text", "lfm2.5", "qwen-2.5"):
        assert onnx_convert.builder_options("fp32", family) == ()
        assert onnx_convert.builder_options("int4", family) == (
            "--extra_options",
            *onnx_convert.RECIPE_OPTIONS["int4"],
        )


def test_only_the_picture_families_and_qwen_35_have_options_of_their_own():
    assert dict(onnx_convert.FAMILY_OPTIONS) == {
        "qwen-3.5": ("exclude_mtp=true",),
        "lfm2.5-vl": ("exclude_embeds=true",),
        "smolvlm2": ("exclude_embeds=true",),
        "internvl3": ("exclude_embeds=true",),
    }
    assert dict(onnx_convert.PICTURE_SIZES) == {
        "lfm2.5-vl": (512, 512),
        "smolvlm2": (512, 512),
        "internvl3": (448, 448),
    }


def test_the_picture_size_is_the_one_tune_and_the_bundle_use():
    from litetune.llm_images import LFM25_VL_450M

    fields = LFM25_VL_450M.bundle_image_fields
    assert onnx_convert.PICTURE_SIZES[LFM25_VL_450M.family] == (
        fields["image_tensor_height"],
        fields["image_tensor_width"],
    )


@pytest.mark.parametrize("recipe", ["fp32", "int4"])
def test_an_lfm2_5_vl_checkpoint_is_built_with_its_vision_model_and_a_straight_resize(
    run, tmp_path, recipe
):
    run.on_build = _vl_build()
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path), tmp_path, recipes=(recipe,)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.family == "lfm2.5-vl"
    options = list(onnx_convert.builder_options(recipe, "lfm2.5-vl"))
    for build in run.builds:
        assert build["argv"][-len(options) :] == options
        assert build["argv"].count("--extra_options") == 1
    variant = f"cpu-{recipe}"
    folder = tmp_path / "out" / variant
    resize = json.loads((folder / "processor_config.json").read_text(encoding="utf-8"))[
        "processor"
    ]["transforms"][1]["operation"]["attrs"]
    assert resize["smart_resize"] == 0 and (resize["height"], resize["width"]) == (512, 512)
    assert onnx_convert.picture_size_of(folder) == (512, 512)
    report, _ = _report(tmp_path, variant)
    assert report["builder"]["options"] == options
    assert report["builder"]["argv"][-len(options) :] == options
    assert (
        report["files"]["processor_config.json"]
        == (folder_digests(folder)[0].as_dict()["processor_config.json"])
    )
    assert _checks(result)[f"onnx pictures {variant}"] == "passed"
    assert "512 x 512, straight" in _detail_of(result, f"onnx pictures {variant}")
    assert "exclude_embeds=true" in _detail_of(result, f"onnx build {variant}")


def test_no_other_family_gets_the_picture_check_or_options(run, tmp_path):
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert not any(name.startswith("onnx pictures") for name in _checks(result))
    assert all("--extra_options" not in b["argv"] for b in run.builds)


@pytest.mark.parametrize(
    "build, said",
    [
        (_vl_build(graphs=("embeddings.onnx",)), "wrote no vision.onnx"),
        (_vl_build(graphs=("vision.onnx",)), "wrote no embeddings.onnx"),
        (_vl_build(processor=None), "wrote no processor_config.json"),
        (_vl_build(vision=None), "names no vision model"),
        (_vl_build(vision={"config_filename": "other.json"}), "names no vision model"),
        (_vl_build(processor="not json"), "could not be read"),
        (_vl_build(processor=_processor(resizes=2)), "2 Resize steps"),
        (_vl_build(processor={"processor": {}}), "could not be read"),
    ],
)
def test_a_vl_folder_without_what_a_picture_needs_fails_and_publishes_nothing(
    run, tmp_path, build, said
):
    run.on_build = build
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED, result.as_dict()
    assert _checks(result)["onnx pictures cpu-fp32"] == "failed"
    assert said in _detail_of(result, "onnx pictures cpu-fp32")
    assert not (tmp_path / "out" / "cpu-fp32").exists()


def test_a_vl_folder_whose_vision_opens_on_another_provider_fails(run, tmp_path):
    vision = {
        "filename": "vision.onnx",
        "config_filename": "processor_config.json",
        "session_options": {"provider_options": [{"webgpu": {}}]},
    }
    run.on_build = _vl_build(vision=vision)
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED, result.as_dict()
    assert _checks(result)["onnx build cpu-fp32"] == "failed"
    assert _detail_of(result, "onnx build cpu-fp32").endswith(
        "opens the session on different providers: decoder cpu, vision webgpu"
    )
    assert not (tmp_path / "out" / "cpu-fp32").exists()


def test_a_run_without_int4_tuned_reads_no_tuning_records(run, tmp_path, monkeypatch):
    # `tuning_env` reads the records of the checkpoint's training; a run that tunes nothing
    # has no reason to, and a record it cannot read is no reason to stop it.
    def unread(self):
        raise AssertionError("tuning_env was read by a run without int4-tuned")

    monkeypatch.setattr(onnx_convert.OnnxExportRequest, "tuning_env", property(unread))
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()


def test_a_vl_checkpoint_is_sized_by_its_text_config(run, tmp_path):
    config = {**VL_CONFIG, "text_config": {"hidden_size": 2048, "num_hidden_layers": 16}}
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path, config), tmp_path))
    _refused(run, result, "hidden_size 2048, 16 layers")
    # The vision tower's shape at the top level is not what is compared.
    top = {"model_type": "lfm2_vl", "hidden_size": 1024, "num_hidden_layers": 16}
    assert (
        onnx_convert.config_refusal(_vl_checkpoint(tmp_path / "top", top), _vl_size()) is not None
    )


def _vl_size() -> onnx_convert.Size:
    size = onnx_convert.size_of(VL)
    assert size is not None and size.text_config == "text_config"
    return size


def test_a_text_model_is_still_sized_at_the_top_level(tmp_path):
    size = onnx_convert.size_of(GEMMA)
    assert size is not None and size.text_config is None
    model = _checkpoint(tmp_path, None, config={**GEMMA_CONFIG, "text_config": {}})
    assert onnx_convert.config_refusal(model, size) is None


@pytest.mark.parametrize(
    "attrs, size",
    [
        ({"height": 512, "width": 512, "smart_resize": 0}, (512, 512)),
        ({"height": 384, "width": 512}, (384, 512)),
        ({"height": 512, "width": 512, "smart_resize": 1}, None),
        ({"height": 512, "width": 512, "smart_resize": 0, "keep_aspect_ratio": 0}, (512, 512)),
    ],
)
def test_the_size_a_processor_resizes_to_is_read_straight_or_not_at_all(tmp_path, attrs, size):
    config = _processor()
    config["processor"]["transforms"][1]["operation"]["attrs"] = attrs
    (tmp_path / "processor_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert onnx_convert.picture_size_of(tmp_path) == size


def test_a_resize_without_its_size_is_not_read(tmp_path):
    config = _processor()
    config["processor"]["transforms"][1]["operation"]["attrs"] = {"smart_resize": 0}
    (tmp_path / "processor_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="no height and width"):
        onnx_convert.picture_size_of(tmp_path)


def test_resizing_straight_touches_the_resize_alone(tmp_path):
    (tmp_path / "processor_config.json").write_text(json.dumps(_processor()), encoding="utf-8")
    onnx_convert.resize_straight(tmp_path, (512, 512))
    written = json.loads((tmp_path / "processor_config.json").read_text(encoding="utf-8"))
    expected = _processor(smart_resize=0)
    assert written == expected


def test_the_probe_loads_a_gpu_vl_folder_from_a_twin_naming_no_provider(tmp_path):
    """A vision and an embedding model open their sessions on the decoder's providers, and
    `clear_providers` clears the decoder's alone: such a folder is opened from a twin."""
    folder = tmp_path / "webgpu-fp32"
    folder.mkdir()
    webgpu = {"session_options": {"provider_options": [{"webgpu": {}}]}}
    config = {"model": {"decoder": webgpu, "vision": webgpu, "embedding": webgpu}}
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (folder / "vision.onnx").write_bytes(b"vision")
    got = _run_probe(tmp_path, folder=str(folder))
    assert got["ok"] is True, got
    opened = _og_calls(tmp_path)[0]["folder"]
    assert opened != str(folder) and not Path(opened).exists()
    assert json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8")) == config


def test_the_probe_loads_a_text_gpu_folder_itself(tmp_path):
    folder = tmp_path / "webgpu-fp32"
    folder.mkdir()
    webgpu = {"session_options": {"provider_options": [{"webgpu": {}}]}}
    (folder / GENAI_CONFIG).write_text(json.dumps({"model": {"decoder": webgpu}}), "utf-8")
    assert _run_probe(tmp_path, folder=str(folder))["ok"] is True
    assert _og_calls(tmp_path)[0] == {"call": "Config", "folder": str(folder)}


def test_the_twin_names_no_provider_and_links_every_other_file(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    webgpu = {"session_options": {"provider_options": [{"webgpu": {}}]}}
    config = {"model": {"decoder": webgpu, "vision": webgpu, "embedding": webgpu}}
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (folder / "vision.onnx").write_bytes(b"vision")
    namespace: dict[str, Any] = {}
    exec("import json, os, sys\n" + onnx_convert.CPU_CONFIG_SOURCE, namespace)  # noqa: S102
    twin = Path(namespace["cpu_folder"](str(folder)))
    written = json.loads((twin / GENAI_CONFIG).read_text(encoding="utf-8"))["model"]
    assert written["vision"]["session_options"]["provider_options"] == []
    assert written["embedding"]["session_options"]["provider_options"] == []
    # The decoder's are the runtime's to clear (`clear_providers`), as for every folder.
    assert written["decoder"] == webgpu
    assert (twin / "vision.onnx").read_bytes() == b"vision"
    assert sorted(p.name for p in twin.iterdir()) == sorted(p.name for p in folder.iterdir())
    import atexit

    atexit.unregister(namespace["_remove_twin"])
    namespace["_remove_twin"](str(twin))
    assert not twin.exists()


def test_the_twin_hard_links_a_subfolder_file_by_file_where_links_are_refused(
    tmp_path, monkeypatch
):
    # A mobius folder keeps its graphs in subfolders; where os.symlink is refused (Windows
    # without Developer Mode) a folder cannot be hard-linked, so its files are, one by one.
    folder = tmp_path / "f"
    (folder / "decoder").mkdir(parents=True)
    (folder / "decoder" / "model.onnx").write_bytes(b"decoder")
    cuda = {"filename": "x.onnx", "session_options": {"provider_options": [{"cuda": {}}]}}
    config = {"model": {"decoder": cuda, "vision": cuda}}
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")
    namespace: dict[str, Any] = {}
    exec("import json, os, sys\n" + onnx_convert.CPU_CONFIG_SOURCE, namespace)  # noqa: S102

    def refused(*args: Any, **kwargs: Any) -> None:
        raise OSError("symbolic links are not allowed")

    monkeypatch.setattr(os, "symlink", refused)
    twin = Path(namespace["cpu_folder"](str(folder)))
    linked = twin / "decoder" / "model.onnx"
    assert linked.read_bytes() == b"decoder"
    assert linked.stat().st_ino == (folder / "decoder" / "model.onnx").stat().st_ino
    import atexit

    atexit.unregister(namespace["_remove_twin"])
    namespace["_remove_twin"](str(twin))


def test_a_processor_the_rewrite_left_unstraight_fails(run, tmp_path, monkeypatch):
    run.on_build = _vl_build()
    monkeypatch.setattr(onnx_convert, "resize_straight", lambda folder, size: None)
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path), tmp_path))
    assert _checks(result)["onnx pictures cpu-fp32"] == "failed"
    assert "resizes to None, not (512, 512) straight" in _detail_of(
        result, "onnx pictures cpu-fp32"
    )
    assert not (tmp_path / "out" / "cpu-fp32").exists()


# -- MiniCPM5's tokenizer.json, rewritten for onnxruntime-extensions ---------------------------

MINICPM5_CONFIG = {"model_type": "llama", "hidden_size": 1536, "num_hidden_layers": 24}
GRANITE_CONFIG = {"model_type": "granite", "hidden_size": 2560, "num_hidden_layers": 40}


def _minicpm5_tokenizer() -> dict[str, Any]:
    """openbmb/MiniCPM5-1B's tokenizer.json at 87179e5, its pre-tokenizer as published and the
    rest cut down to what the rewrite must leave alone."""
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "\\p{N}{1,3}"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": (
                            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?"
                            "[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                        )
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "model": {"type": "BPE", "vocab": {"é": 0, "日": 1}},
    }


# Llama 3's pre-tokenizer pattern, which onnxruntime-extensions ff54fe1 has code for whole
# (operators/tokenizer/bpe_utils.hpp:790-830, each alternative there).
LLAMA3_PATTERN = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+"
    "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)


def test_minicpm5s_second_split_is_rewritten_to_llama3s_and_nothing_else_changes():
    data = _minicpm5_tokenizer()
    out = onnx_convert.rewritten_pre_tokenizer(data)
    assert out is not None
    assert out["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] == LLAMA3_PATTERN
    out["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] = data["pre_tokenizer"][
        "pretokenizers"
    ][1]["pattern"]["Regex"]
    assert out == data
    assert data == _minicpm5_tokenizer()  # the input is not edited in place


def _edited(edit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    data = _minicpm5_tokenizer()
    edit(data)
    return data


@pytest.mark.parametrize(
    "data",
    [
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"][0]["pattern"].update(Regex="\\p{N}")),
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"][0].update(behavior="Removed")),
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"][1].update(invert=True)),
        _edited(
            lambda d: d["pre_tokenizer"]["pretokenizers"][1]["pattern"].update(Regex=LLAMA3_PATTERN)
        ),
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"].pop(0)),
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"].pop()),
        _edited(lambda d: d["pre_tokenizer"]["pretokenizers"][2].update(add_prefix_space=True)),
        _edited(lambda d: d["pre_tokenizer"].update(type="Split")),
        _edited(lambda d: d.update(pre_tokenizer=None)),
        _edited(lambda d: d.pop("pre_tokenizer")),
        [],
    ],
)
def test_a_pre_tokenizer_other_than_the_measured_one_is_not_rewritten(data):
    assert onnx_convert.rewritten_pre_tokenizer(data) is None


def _write_minicpm5_tokenizer(out: Path) -> None:
    (out / "tokenizer.json").write_text(json.dumps(_minicpm5_tokenizer()), encoding="utf-8")


def test_a_minicpm5_folder_carries_the_rewritten_tokenizer(run, tmp_path):
    run.on_build = _write_minicpm5_tokenizer
    model = _checkpoint(tmp_path, None, config=MINICPM5_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, base_model="openbmb/MiniCPM5-1B"))
    assert result.outcome is Outcome.PASSED, _every(result)
    assert _checks(result)["onnx tokenizer cpu-fp32"] == "passed"
    for variant in ("cpu-fp32", "webgpu-fp32"):
        data = json.loads((tmp_path / "out" / variant / "tokenizer.json").read_text("utf-8"))
        assert data["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] == LLAMA3_PATTERN
        assert data["model"]["vocab"] == {"é": 0, "日": 1}


def test_a_minicpm5_folder_whose_tokenizer_is_not_the_measured_one_is_not_published(run, tmp_path):
    def write(out: Path) -> None:
        data = _minicpm5_tokenizer()
        data["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] = "\\p{N}+"
        (out / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")

    run.on_build = write
    model = _checkpoint(tmp_path, None, config=MINICPM5_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, base_model="openbmb/MiniCPM5-1B"))
    assert _checks(result)["onnx tokenizer cpu-fp32"] == "failed"
    assert "does not pre-tokenize as openbmb/MiniCPM5-1B's does" in _detail_of(
        result, "onnx tokenizer cpu-fp32"
    )
    assert not (tmp_path / "out" / "cpu-fp32").exists()
    assert run.probes == []


def test_another_familys_tokenizer_is_left_as_the_builder_wrote_it(run, tmp_path):
    run.on_build = _write_minicpm5_tokenizer
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED
    assert "onnx tokenizer cpu-fp32" not in _checks(result)
    data = json.loads((tmp_path / "out" / "cpu-fp32" / "tokenizer.json").read_text("utf-8"))
    assert data == _minicpm5_tokenizer()


# LiquidAI/LFM2.5-230M's decoder as published, and a vocabulary to show nothing else moves.
LFM_DECODER = {
    "type": "Sequence",
    "decoders": [
        {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}
    ],
}


# google/gemma-3-270m-it's: three decoders in order, which do not reduce to one.
GEMMA3_DECODER = {
    "type": "Sequence",
    "decoders": [{"type": "Replace"}, {"type": "ByteFallback"}, {"type": "Fuse"}],
}


def _lfm_tokenizer() -> dict[str, Any]:
    return {"model": {"type": "BPE", "vocab": {"Ġ": 0, "a": 1}}, "decoder": LFM_DECODER}


def test_a_one_decoder_sequence_is_written_as_that_decoder_and_nothing_else_changes():
    data = _lfm_tokenizer()
    out = onnx_convert.unwrapped_decoder(data)
    assert out is not None
    assert out["decoder"] == LFM_DECODER["decoders"][0]
    out["decoder"] = LFM_DECODER
    assert out == data
    assert data == _lfm_tokenizer()  # the input is not edited in place


@pytest.mark.parametrize(
    "decoder",
    [
        {"type": "ByteLevel", "add_prefix_space": True},
        GEMMA3_DECODER,
        {"type": "Sequence", "decoders": []},
        # Only a Sequence is unwrapped, whatever else carries a one-entry `decoders`.
        {"type": "Fuse", "decoders": [{"type": "ByteLevel"}]},
        # Only a ByteLevel inside it: unwrapping these would leave llguidance as unable to read
        # them, and none was measured.
        {"type": "Sequence", "decoders": [{"type": "Replace"}]},
        {"type": "Sequence", "decoders": [LFM_DECODER]},
        # A ByteLevel followed by another step is two steps, not one.
        {"type": "Sequence", "decoders": [{"type": "ByteLevel"}, {"type": "Fuse"}]},
        {"type": "Sequence", "decoders": ["ByteLevel"]},
        {"type": "Sequence"},
        None,
    ],
)
def test_any_other_decoder_is_not_rewritten(decoder):
    assert onnx_convert.unwrapped_decoder({"decoder": decoder}) is None


def test_a_tokenizer_with_no_decoder_or_not_an_object_is_not_rewritten():
    assert onnx_convert.unwrapped_decoder({"model": {}}) is None
    assert onnx_convert.unwrapped_decoder([]) is None


def test_an_lfm_folder_carries_its_decoder_unwrapped(run, tmp_path):
    build = _vl_build()

    def write(out: Path) -> None:
        build(out)
        (out / "tokenizer.json").write_text(json.dumps(_lfm_tokenizer()), encoding="utf-8")

    run.on_build = write
    result = run_onnx_export(_request(_vl_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.PASSED, _every(result)
    assert result.family == "lfm2.5-vl"
    for variant in ("cpu-fp32", "webgpu-fp32"):
        assert _checks(result)[f"onnx tokenizer decoder {variant}"] == "passed"
        data = json.loads((tmp_path / "out" / variant / "tokenizer.json").read_text("utf-8"))
        assert data["decoder"] == LFM_DECODER["decoders"][0]
        assert data["model"] == _lfm_tokenizer()["model"]
        folder = tmp_path / "out" / variant
        report = json.loads((folder / "convert.json").read_text("utf-8"))
        assert report["files"] == folder_digests(folder)[0].as_dict()


def test_gemma_3s_decoder_is_left_as_the_builder_wrote_it(run, tmp_path):
    data = {"model": {"type": "BPE"}, "decoder": GEMMA3_DECODER}
    run.on_build = lambda out: (out / "tokenizer.json").write_text(
        json.dumps(data), encoding="utf-8"
    )
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, _every(result)
    assert "onnx tokenizer decoder cpu-fp32" not in _checks(result)
    written = json.loads((tmp_path / "out" / "cpu-fp32" / "tokenizer.json").read_text("utf-8"))
    assert written == data


def test_a_folder_with_no_tokenizer_json_is_published_without_a_decoder_check(run, tmp_path):
    run.on_build = lambda out: (out / "tokenizer.json").unlink(missing_ok=True)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert result.outcome is Outcome.PASSED, _every(result)
    assert not (tmp_path / "out" / "cpu-fp32" / "tokenizer.json").exists()
    assert "onnx tokenizer decoder cpu-fp32" not in _checks(result)


def test_a_folder_whose_tokenizer_cannot_be_read_is_not_published(run, tmp_path):
    run.on_build = lambda out: (out / "tokenizer.json").write_text("{", encoding="utf-8")
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx tokenizer decoder cpu-fp32"] == "failed"
    assert not (tmp_path / "out" / "cpu-fp32").exists()


def test_granite_4_1_is_built_as_the_builder_routes_it(run, tmp_path):
    model = _checkpoint(tmp_path, None, config=GRANITE_CONFIG)
    result = run_onnx_export(_request(model, tmp_path, base_model="ibm-granite/granite-4.1-3b"))
    assert result.outcome is Outcome.PASSED, _every(result)
    assert result.family == "granite-4.1"
    assert "onnx tokenizer cpu-fp32" not in _checks(result)


@pytest.mark.parametrize(
    "base, config",
    [
        ("openbmb/MiniCPM5-1B", {**MINICPM5_CONFIG, "num_hidden_layers": 32}),
        ("ibm-granite/granite-4.1-3b", {**GRANITE_CONFIG, "hidden_size": 4096}),
        ("ibm-granite/granite-4.1-8b", GRANITE_CONFIG),
        ("openbmb/MiniCPM5-4B", MINICPM5_CONFIG),
    ],
)
def test_a_minicpm5_or_granite_checkpoint_that_is_not_the_measured_size_is_refused(
    run, tmp_path, base, config
):
    result = run_onnx_export(
        _request(_checkpoint(tmp_path, None, config=config), tmp_path, base_model=base)
    )
    assert result.outcome is not Outcome.PASSED
    assert run.builds == []


# ---- proposed tests (coverage review) ----


def test_a_probe_answer_without_conversations_is_not_published(run, tmp_path):
    run.probe_answer = OK_PROBE
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == "could_not_check"
    assert "how it rendered the" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


_CONV_OG = _FAKE_OG.replace(
    """    def apply_chat_template(self, messages, add_generation_prompt=False):
        text = "".join(m["content"] for m in json.loads(messages))
        return "<bos>" + text + RENDER_SUFFIX
    def encode(self, text):
        return [len(w) for w in text.split()]""",
    """    def apply_chat_template(self, messages, add_generation_prompt=False, tools=None):
        text = "".join(m["content"] for m in json.loads(messages))
        if tools is not None:
            text += " T" + str(len(json.loads(tools)))
        return "<bos>" + text + RENDER_SUFFIX
    def encode(self, text):
        return [99 if "ZZ" in w else len(w) for w in text.split()]""",
)
_CONV_TRANSFORMERS = _FAKE_TRANSFORMERS.replace(
    """    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "<bos>" + messages[0]["content"] + "|"
""",
    """    def apply_chat_template(self, messages, tools=None, tokenize=False,
                            add_generation_prompt=False, enable_thinking=None):
        text = "".join(m["content"] for m in messages)
        if tools is not None:
            text += " T" + str(len(tools))
        return "<bos>" + text + ("|off" if enable_thinking is False else "|")
""",
)


def _case(content, tools=None):
    return {
        "messages": [{"role": "user", "content": content}],
        "tools": tools,
        "add_generation_prompt": True,
    }


def _conv_probe(tmp_path, cases, suffix="|", thinking=None):
    assert "ZZ" in _CONV_OG and "enable_thinking" in _CONV_TRANSFORMERS
    shim = tmp_path / "shim"
    (shim / "onnxruntime_genai").mkdir(parents=True, exist_ok=True)
    got = _run_probe(
        tmp_path,
        suffix=suffix,
        transformers=_CONV_TRANSFORMERS,
        conversations=cases,
        enable_thinking=thinking,
    )
    return got


def test_probe_script_renders_conversations_with_tools_and_thinking(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_FAKE_OG", _CONV_OG)
    tools = [onnx_templates.TOOL_DECLARATIONS[0]]
    got = _conv_probe(tmp_path, [_case("a"), _case("b", tools)], suffix="|off", thinking=False)
    assert got["ok"] is True, got
    assert got["conversations"] == {"same": 2, "n": 2, "first_difference": None}


def test_probe_script_counts_a_case_whose_ids_differ(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_FAKE_OG", _CONV_OG)
    got = _conv_probe(tmp_path, [_case("a"), _case("xZZ")])
    assert got["conversations"]["same"] == 1 and got["conversations"]["n"] == 2
    assert got["conversations"]["first_difference"]["case"] == 1
    first = got["conversations"]["first_difference"]
    # The same text, so the difference is shown where the ids part, not as two equal texts.
    assert "og" not in first and first["og_ids"] != first["hf_ids"]
    # Each window starts at most 8 ids before the part, so its first difference sits at id_at.
    og_ids, hf_ids, at = first["og_ids"], first["hf_ids"], first["id_at"]
    start = max(0, at - 8)
    parted = next(
        (k for k in range(min(len(og_ids), len(hf_ids))) if og_ids[k] != hf_ids[k]),
        min(len(og_ids), len(hf_ids)),
    )
    assert start + parted == at


def test_a_probe_answer_for_fewer_conversations_than_it_was_given_is_not_published(run, tmp_path):
    def short(spec_n: int) -> dict[str, Any]:
        return {**OK_PROBE, "conversations": {"same": spec_n - 1, "n": spec_n - 1}}

    run.probe_answer = short(len(onnx_templates.probe_cases(False)))
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result)["onnx probe cpu-fp32"] == "could_not_check"
    assert "conversations it was given" in _last(result)
    assert list((tmp_path / "out").iterdir()) == []


QWEN3_CONFIG = {"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28}


def test_a_template_with_a_test_the_rewrite_cannot_write_whole_is_not_published(run, tmp_path):
    run.on_build = _writes_template("{% if '</think>' not in content %}{{ content }}{% endif %}")
    model = _checkpoint(tmp_path, _record(base_model="Qwen/Qwen3-0.6B"), config=QWEN3_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert _checks(result)["onnx template engine cpu-fp32"] == "failed", _checks(result)
    assert "not in" in _detail_of(result, "onnx template engine cpu-fp32")
    assert list((tmp_path / "out").iterdir()) == []


def test_a_folder_of_a_family_with_nothing_to_write_needs_no_template(run, tmp_path):
    # Gemma 3's template is kept as the builder copied it, so a builder that wrote none is no
    # failure of the template step.
    run.on_build = lambda out: (out / "chat_template.jinja").unlink(missing_ok=True)
    result = run_onnx_export(_request(_checkpoint(tmp_path, _record()), tmp_path))
    assert _checks(result).get("onnx template engine cpu-fp32") != "failed", _checks(result)


def test_a_folder_without_the_template_its_family_needs_written_is_not_published(run, tmp_path):
    # Qwen3 needs its `in` tests written; a builder that wrote no chat_template.jinja leaves
    # nothing to write them into.
    run.on_build = lambda out: (out / "chat_template.jinja").unlink(missing_ok=True)
    model = _checkpoint(tmp_path, _record(base_model="Qwen/Qwen3-0.6B"), config=QWEN3_CONFIG)
    result = run_onnx_export(_request(model, tmp_path))
    assert _checks(result)["onnx template engine cpu-fp32"] == "failed", _checks(result)
    assert "wrote no chat_template.jinja" in _detail_of(result, "onnx template engine cpu-fp32")
    assert list((tmp_path / "out").iterdir()) == []


def test_a_functiongemma_named_by_its_snapshot_path_is_probed_on_its_tool_path(run, tmp_path):
    # The tool path is decided on the name as given, not on the shortened one a report carries
    # (a snapshot's last component is its revision).
    snapshot = tmp_path / "hub" / "models--google--functiongemma-270m-it" / "snapshots" / "39eccb0"
    snapshot.mkdir(parents=True)
    record = _record(base_model=str(snapshot), declarations_sha256="sha256:ab")
    result = run_onnx_export(_request(_checkpoint(tmp_path, record), tmp_path))
    assert result.outcome is Outcome.PASSED, _checks(result)
    assert result.tool_path is True
    assert run.probe_specs
    assert all(s["conversations"] == onnx_templates.probe_cases(True) for s in run.probe_specs)


def test_a_reference_that_cannot_render_a_conversation_is_not_the_folders_fault(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sys.modules[__name__], "_FAKE_OG", _CONV_OG)
    raising = _CONV_TRANSFORMERS.replace(
        '        text = "".join(m["content"] for m in messages)\n',
        '        text = "".join(m["content"] for m in messages)\n'
        '        if text == "boom":\n'
        '            raise ValueError("the checkpoint template failed")\n',
    )
    assert raising != _CONV_TRANSFORMERS
    got = _run_probe(tmp_path, transformers=raising, conversations=[_case("boom")])
    assert got["ok"] is False and got["phase"] == "hf_tokenizer", got
    assert probe_verdict("p", got).outcome is Outcome.UNCHECKED
