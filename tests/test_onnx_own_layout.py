"""litetune's own ONNX layout (`onnx_own_layout`): SmolVLM2-500M's folder, typed lfm2_vl.

The host's part runs here on files shaped as the builder writes them; the environment's
script (`PARTS_SOURCE`) runs on `FakeOwnRun`, which writes what it would. Nothing is fetched,
and no graph is built.
"""

from __future__ import annotations

import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_onnx_convert import (  # noqa: F401 -- the fixtures are used by name
    FakeRun,
    _checks,
    _detail_of,
    _home_elsewhere,
    _record,
    _report,
    _request,
    provisions,
)
from test_template_checks import _fixture, _render

from litetune import onnx_convert
from litetune.checks import Outcome
from litetune.llm_images import INTERNVL3_1B, INTERNVL3_TEMPLATE, SMOLVLM2_500M, SMOLVLM2_TEMPLATE
from litetune.onnx_convert import GENAI_CONFIG, run_onnx_export
from litetune.onnx_own_layout import (
    CHAT_TEMPLATE_FILE,
    EMBEDDINGS_GRAPH,
    INTERNVL3_LAYOUT,
    PARTS_META,
    PARTS_SCRIPT_NAME,
    PARTS_SOURCE,
    SMOLVLM2_LAYOUT,
    TEXT_DIR,
    VISION_GRAPH,
    finish_folder,
    layout_for,
    processor_config,
    rename_tokens,
)

SMOL = SMOLVLM2_500M.model
CHECKPOINT_TEMPLATE = _fixture("smolvlm2-500m-4cde9d2.chat_template.jinja")
# SmolVLM2's ids for the tokens the layout renames and the placeholder (its tokenizer.json).
ADDED = [
    {"id": 1, "content": "<|im_start|>"},
    {"id": 49152, "content": "<global-img>"},
    {"id": 49189, "content": "<fake_token_around_image>"},
    {"id": 49190, "content": "<image>"},
    {"id": 49279, "content": "<end_of_utterance>"},
]
SMOL_CONFIG = {
    "model_type": "smolvlm",
    "text_config": {"hidden_size": 960, "num_hidden_layers": 32},
}


def _tokenizer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tokenizer.json").write_text(
        json.dumps({"added_tokens": [dict(a) for a in ADDED], "model": {"vocab": {}}}),
        encoding="utf-8",
    )
    decoder = {str(a["id"]): {"content": a["content"]} for a in ADDED}
    (folder / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": decoder,
                "extra_special_tokens": ["<global-img>", "<fake_token_around_image>"],
                "chat_template": "the checkpoint's",
            }
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


def test_only_smolvlm2_and_internvl3_are_laid_out_by_litetune():
    assert layout_for("smolvlm2") is SMOLVLM2_LAYOUT
    assert layout_for("internvl3") is INTERNVL3_LAYOUT
    assert layout_for("lfm2.5-vl") is None and layout_for(None) is None


def test_verify_gives_the_rendering_check_the_layouts_form_for_pictures_alone():
    """The reference side of the rendering check writes the folder's image part for a
    SmolVLM2 checkpoint's picture rows, and nothing for its text rows or another family's."""
    from types import SimpleNamespace

    from litetune import verify

    pictures: Any = object()
    smol: Any = SimpleNamespace(reference=SMOL)
    lfm: Any = SimpleNamespace(reference="LiquidAI/LFM2.5-VL-450M")
    assert verify._own_image_form(smol, pictures) == SMOLVLM2_LAYOUT.reference_image_form
    assert verify._own_image_form(smol, None) is None
    assert verify._own_image_form(lfm, pictures) is None
    trained, folder = SMOLVLM2_LAYOUT.reference_image_form
    assert trained == SMOLVLM2_500M.script["template_image"]
    assert folder == "<fake_token_around_image><image>"


def test_the_onnx_rendering_probe_sends_the_form_to_the_reference_side_only(monkeypatch):
    from litetune import onnx_verify

    seen: list[dict[str, Any]] = []

    def run(self, env, source, spec, events, sections=False):
        seen.append(spec)
        return [{"index": 0, "rendered": "r", "ids": [1]}], None

    monkeypatch.setattr(onnx_verify.OnnxRenderingProbe, "_run", run)
    probe = onnx_verify.OnnxRenderingProbe(
        model=Path("f"),
        reference=SMOL,
        images=({"path": "p.png", "sha256": "s"},),
        template="t",
        image_form=("<a>", "<b>"),
    )
    probe.observe(["q"])
    runtime, reference = seen
    assert "image_form" not in runtime
    assert reference["image_form"] == ["<a>", "<b>"] and reference["template"] == "t"


def test_the_layout_is_the_spec_s_picture():
    layout = SMOLVLM2_LAYOUT
    assert layout.tokens_per_picture == SMOLVLM2_500M.vision_tokens == 64
    assert (layout.side, layout.side) == onnx_convert.PICTURE_SIZES["smolvlm2"]
    assert layout.max_num_patches == 1024
    # patch 16, merged 4 x 4: the runtime's count, ceil(512/16)/4 squared, is the spec's.
    assert (layout.side // layout.patch_size // layout.spatial_merge_size) ** 2 == 64
    assert layout.trained_image_part == SMOLVLM2_500M.script["template_image"]


def test_the_runtime_writes_a_picture_where_the_checkpoints_processor_does():
    """`<|image_end|><image>`, expanded by the runtime into `<|image_start|>`, the soft
    tokens and `<|image_end|>`, is in the checkpoint's names its processor's layout."""
    layout = SMOLVLM2_LAYOUT
    soft = "<image>" * 3
    expanded = layout.image_part.replace("<image>", "<|image_start|>" + soft + "<|image_end|>")
    for theirs, ours in layout.renames.items():
        expanded = expanded.replace(ours, theirs)
    trained = layout.trained_image_part.replace("<image_soft_token>", soft)
    assert expanded == trained
    assert layout.image_part_as_checkpoint_spells_it == "<fake_token_around_image><image>"
    assert layout.reference_image_form == (
        trained.replace(soft, "<image_soft_token>"),
        ("<fake_token_around_image><image>"),
    )


@pytest.mark.parametrize(
    "messages, gen",
    [
        ([{"role": "user", "content": "hi"}], True),
        ([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], True),
        ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], False),
        ([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], True),
    ],
)
def test_the_folder_template_renders_text_as_the_checkpoints(messages, gen):
    ours = _render(SMOLVLM2_LAYOUT.template, messages, gen)["text"]
    assert ours == _render(CHECKPOINT_TEMPLATE, messages, gen)["text"]
    assert ours == _render(SMOLVLM2_TEMPLATE, messages, gen)["text"]


def test_the_folder_template_writes_a_picture_as_the_rendering_check_reads_it():
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}]
    ours = _render(SMOLVLM2_LAYOUT.template, messages, True)["text"]
    trained = _render(SMOLVLM2_TEMPLATE, messages, True)["text"]
    assert ours == "<|im_start|>User:<|image_end|><image>q<end_of_utterance>\nAssistant:"
    old, new = SMOLVLM2_LAYOUT.reference_image_form
    assert trained.replace(old, new) == ours.replace("<|image_end|>", "<fake_token_around_image>")


def test_the_folder_template_has_no_capitalize():
    assert "capitalize" not in SMOLVLM2_LAYOUT.template
    assert "capitalize" in SMOLVLM2_TEMPLATE


def test_the_processor_resizes_straight_and_normalises_as_trained(tmp_path):
    config = processor_config(SMOLVLM2_LAYOUT)
    (tmp_path / "processor_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert onnx_convert.picture_size_of(tmp_path) == (512, 512)
    steps = {
        t["operation"]["type"]: t["operation"].get("attrs")
        for t in config["processor"]["transforms"]
    }
    assert steps["Normalize"] == {"mean": [0.5] * 3, "std": [0.5] * 3}
    assert steps["Resize"]["interpolation"] == "LINEAR"
    assert list(steps) == [
        "DecodeImage",
        "Resize",
        "Rescale",
        "Normalize",
        "Permute3D",
        "PixtralImageSizes",
    ]


def test_the_tokens_are_renamed_where_the_runtime_reads_them(tmp_path):
    _tokenizer(tmp_path)
    rename_tokens(tmp_path, SMOLVLM2_LAYOUT.renames)
    added = json.loads((tmp_path / "tokenizer.json").read_text())["added_tokens"]
    by_id = {a["id"]: a["content"] for a in added}
    assert by_id[49152] == "<|image_start|>" and by_id[49189] == "<|image_end|>"
    assert by_id[49190] == "<image>"
    config = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert config["added_tokens_decoder"]["49189"]["content"] == "<|image_end|>"
    assert config["extra_special_tokens"] == ["<|image_start|>", "<|image_end|>"]
    assert "chat_template" not in config


def test_a_tokenizer_without_a_token_or_with_its_new_name_taken_is_refused(tmp_path):
    _tokenizer(tmp_path)
    with pytest.raises(ValueError, match="holds '<absent>' 0 times"):
        rename_tokens(tmp_path, {"<absent>": "<y>"})
    with pytest.raises(ValueError, match="holds '<image>' already"):
        rename_tokens(tmp_path, {"<global-img>": "<image>"})


def _builder_folder(folder: Path, provider_options: Any = ()) -> None:
    _tokenizer(folder)
    config = {
        "model": {
            "type": "llama",
            "decoder": {"session_options": {"provider_options": list(provider_options)}},
        }
    }
    (folder / GENAI_CONFIG).write_text(json.dumps(config), encoding="utf-8")


def test_the_finished_folder_is_typed_lfm2_vl_with_both_models(tmp_path):
    _builder_folder(tmp_path, [{"webgpu": {}}])
    finish_folder(tmp_path, SMOLVLM2_LAYOUT)
    model = json.loads((tmp_path / GENAI_CONFIG).read_text())["model"]
    assert model["type"] == "lfm2_vl"
    assert model["vision"]["filename"] == VISION_GRAPH
    assert model["vision"]["config_filename"] == "processor_config.json"
    assert (model["vision"]["patch_size"], model["vision"]["spatial_merge_size"]) == (16, 4)
    assert model["embedding"]["filename"] == EMBEDDINGS_GRAPH
    # Both open their sessions where the decoder does.
    for section in ("vision", "embedding"):
        assert model[section]["session_options"]["provider_options"] == [{"webgpu": {}}]
    assert (tmp_path / CHAT_TEMPLATE_FILE).read_text() == SMOLVLM2_LAYOUT.template
    assert onnx_convert.picture_size_of(tmp_path) == (512, 512)


def test_the_parts_script_is_python():
    compile(PARTS_SOURCE, PARTS_SCRIPT_NAME, "exec")
    assert "PARITY_TOLERANCE = 0.0001" in PARTS_SOURCE


def _parts_namespace() -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "litetune_parts_under_test"}
    exec(compile(PARTS_SOURCE, PARTS_SCRIPT_NAME, "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("gap", [0.0, 1e-6, 1e-4])
def test_the_parts_script_takes_a_gap_within_the_tolerance(gap):
    assert _parts_namespace()["held"]("x", gap) == gap


@pytest.mark.parametrize("gap", [1.0001e-4, 0.1, float("nan"), float("inf"), float("-inf")])
def test_the_parts_script_refuses_a_gap_beyond_it_or_not_a_number(gap):
    with pytest.raises(ValueError, match="more than 0.0001"):
        _parts_namespace()["held"]("the text decoder's logits", gap)


class _Array(np.ndarray):
    """numpy with the torch methods `text_parity` calls on its logits."""

    def abs(self):
        return np.abs(self).view(_Array)


def _logits(values: list[float]) -> Any:
    return type("Out", (), {"logits": np.asarray([values], dtype=np.float32).view(_Array)})


@pytest.mark.parametrize(
    "ours, refused",
    [
        ([2.0, -4.0], False),
        ([2.0, -4.0002], False),
        ([2.0, -4.4], True),
        ([2.0, float("nan")], True),
    ],
)
def test_the_text_decoders_logits_are_held_to_the_checkpoints(monkeypatch, ours, refused):
    import contextlib
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    parity = _parts_namespace()["text_parity"]
    theirs = _logits([2.0, -4.0])

    def run(model):
        return lambda input_ids: model

    if refused:
        with pytest.raises(ValueError, match="text decoder saved for the builder"):
            parity(run(theirs), run(_logits(ours)), ids=None)
    else:
        assert parity(run(theirs), run(_logits(ours)), ids=None) <= 1e-4


def test_the_parts_script_answers_a_failure_rather_than_raise(tmp_path):
    # Run as convert runs it, in an environment without torch: the answer says why.
    import subprocess
    import sys

    script = tmp_path / PARTS_SCRIPT_NAME
    script.write_text(PARTS_SOURCE, encoding="utf-8")
    answer = tmp_path / "answer.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "mode": "parts",
                "family": "smolvlm2",
                "model": "m",
                "out": str(tmp_path),
                "answer": str(answer),
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(spec)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(answer.read_text(encoding="utf-8"))
    assert got["ok"] is False and got["reason"].startswith("ModuleNotFoundError")


def test_the_parts_script_strips_what_names_a_path():
    class Message:
        def __init__(self, **groups):
            self.metadata_props = ["a path"]
            self.doc_string = "a trace"
            for name, items in groups.items():
                setattr(self, name, items)

    node = Message()
    graph = Message(node=[node], input=[], output=[], value_info=[], initializer=[])
    function = Message(node=[], input=[], output=[], value_info=[], initializer=[])
    model = Message()
    model.graph = graph
    model.functions = [function]
    _parts_namespace()["stripped"](model)
    for item in (model, graph, function, node):
        assert item.metadata_props == [] and item.doc_string == ""


# ---------------------------------------------------------------------------
# convert onnx, on fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeOwnRun(FakeRun):
    """`FakeRun`, taught the parts script: it writes what the real one would."""

    parts_fail: bool = False
    rows: int = 64
    modes: list[str] = field(default_factory=list)
    # The parts specs the script was given, each run.
    specs: list[dict[str, Any]] = field(default_factory=list)
    # What the parts' answer says of their agreement with the checkpoint, over the defaults.
    gaps: dict[str, Any] = field(default_factory=dict)
    # The folder the parts were written into, each run.
    parts_dirs: list[Path] = field(default_factory=list)

    def __call__(self, args, timeout: int = 3600, env=None, **kwargs):
        if args[0] == "python" and Path(args[1]).name == PARTS_SCRIPT_NAME:
            self.calls.append({"argv": list(args), "timeout": timeout, "env": env})
            import subprocess

            spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
            self.modes.append(spec["mode"])
            if spec["mode"] == "parts":
                self.specs.append(spec)
                out = Path(spec["out"])
                self.parts_dirs.append(out)
                _tokenizer(out / TEXT_DIR)
                (out / VISION_GRAPH).write_bytes(b"vision")
                (out / "embed_weight.npy").write_bytes(b"weight")
                frames = spec.get("max_frames")
                meta = {
                    "image_token_id": 49190,
                    "tokens_per_picture": self.rows,
                    "wrapper_vs_transformers": 0.0,
                    "graph_vs_wrapper": 1e-6,
                    "text_decoder_vs_checkpoint": 0.0,
                    "batch_vs_alone": 0.0,
                    "vision_attention": {"op": "com.microsoft.MultiHeadAttention", "nodes": 12},
                    # The bound and the frames the script was told, as the real one records them.
                    "vision_batch": spec.get("vision_batch"),
                    "max_frames": frames,
                    "vision_rows_at_max_frames": frames * self.rows if frames else None,
                    "peak_rss_mb_before_max_frames": 2048.0 if frames else None,
                    "vision_peak_rss_mb_at_max_frames": 5120.5 if frames else None,
                    **self.gaps,
                }
                (out / PARTS_META).write_text(json.dumps(meta), encoding="utf-8")
                answer: dict[str, Any] = (
                    {"ok": False, "reason": "boom"} if self.parts_fail else {"ok": True, **meta}
                )
            else:
                Path(spec["out"]).write_bytes(b"embeddings")
                answer = {"ok": True, "dtype": "float32"}
            Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout=timeout, env=env, **kwargs)


@pytest.fixture
def own_run(provisions, monkeypatch):  # noqa: F811 -- the fixture of that name
    from litetune import envs

    fake = FakeOwnRun()
    fake.on_build = lambda out: _tokenizer(out)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _smol_checkpoint(tmp_path: Path) -> Path:
    from test_onnx_convert import _checkpoint

    return _checkpoint(tmp_path, _record(base_model=SMOL), config=SMOL_CONFIG)


@pytest.mark.parametrize("recipe", ["fp32", "int8", "int4"])
def test_a_smolvlm2_checkpoint_is_built_in_litetunes_own_layout(own_run, tmp_path, recipe):
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path, recipes=(recipe,)))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.family == "smolvlm2"
    modes = own_run.modes
    # The parts once, the embeddings once per folder.
    assert modes.count("parts") == 1
    assert modes.count("embeddings") == len(result.exports)
    for build in own_run.builds:
        model = Path(build["argv"][build["argv"].index("-i") + 1])
        assert model.name == TEXT_DIR
        assert "exclude_embeds=true" in build["argv"]
    folder = tmp_path / "out" / f"cpu-{recipe}"
    model = json.loads((folder / GENAI_CONFIG).read_text())["model"]
    assert model["type"] == "lfm2_vl"
    for name in (VISION_GRAPH, EMBEDDINGS_GRAPH, CHAT_TEMPLATE_FILE, "processor_config.json"):
        assert (folder / name).is_file(), name
    assert _checks(result)["onnx own layout"] == "passed"
    assert "gives 64 rows" in _detail_of(result, "onnx own layout")
    assert _checks(result)[f"onnx pictures cpu-{recipe}"] == "passed"
    report, _ = _report(tmp_path, f"cpu-{recipe}")
    assert report["family"] == "smolvlm2"
    # The staging of the parts is gone, and nothing of it was published.
    assert not any(p.name.startswith(".parts") for p in (tmp_path / "out").iterdir())
    webgpu = json.loads((tmp_path / "out" / f"webgpu-{recipe}" / GENAI_CONFIG).read_text())
    sessions = [
        section["session_options"]["provider_options"]
        for section in webgpu["model"].values()
        if isinstance(section, dict) and "session_options" in section
    ]
    want = (
        [{"webgpu": {"enableMatmulFp32Accumulation": "1"}}]
        if recipe == "int8"
        else [{"webgpu": {}}]
    )
    assert len(sessions) >= 2 and all(options == want for options in sessions)


def test_parts_that_failed_build_nothing(own_run, tmp_path):
    own_run.parts_fail = True
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert "the parts were not written: boom" in _detail_of(result, "onnx own layout")
    assert own_run.builds == [] and result.exports == []
    assert not any(p.name.startswith(".parts") for p in (tmp_path / "out").iterdir())


@pytest.mark.parametrize(
    "gaps",
    [
        {"text_decoder_vs_checkpoint": 0.1},
        {"batch_vs_alone": 0.1},
        {"batch_vs_alone": None},
        {"text_decoder_vs_checkpoint": float("nan")},
        {"graph_vs_wrapper": float("nan")},
        {"wrapper_vs_transformers": float("inf")},
        {"text_decoder_vs_checkpoint": None},
    ],
)
def test_parts_that_do_not_agree_with_the_checkpoint_build_nothing(own_run, tmp_path, gaps):
    # The script holds each comparison to PARITY_TOLERANCE itself; an answer that says
    # otherwise, a NaN among them, is not taken on its word.
    own_run.gaps = gaps
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED
    said = _detail_of(result, "onnx own layout")
    assert said.startswith("the parts' agreement with the checkpoint is not within 0.0001")
    assert next(iter(gaps)) in said
    assert own_run.builds == []


def test_the_parts_agreement_is_observed_all_three(own_run, tmp_path):
    own_run.gaps = {"text_decoder_vs_checkpoint": 2e-6}
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    (check,) = [c for c in result.checks.checks if c.name == "onnx own layout"]
    assert check.observed == {
        "wrapper_vs_transformers": 0.0,
        "graph_vs_wrapper": 1e-6,
        "text_decoder_vs_checkpoint": 2e-6,
        "batch_vs_alone": 0.0,
        "vision_batch": 64,
        "max_frames": 64,
        "vision_rows_at_max_frames": 64 * 64,
        "peak_rss_mb_before_max_frames": 2048.0,
        "vision_peak_rss_mb_at_max_frames": 5120.5,
        "vision_attention": {"op": "com.microsoft.MultiHeadAttention", "nodes": 12},
    }
    assert "its attention 12 com.microsoft.MultiHeadAttention nodes;" in check.detail


@pytest.mark.parametrize(
    "told",
    [
        None,
        "com.microsoft.MultiHeadAttention",
        {"op": "Softmax", "nodes": 12},
        {"op": "com.microsoft.Attention", "nodes": 12},
        {"op": "com.microsoft.MultiHeadAttention", "nodes": 0},
        {"op": "com.microsoft.MultiHeadAttention", "nodes": True},
        {"op": "com.microsoft.MultiHeadAttention", "nodes": "12"},
        {"op": "com.microsoft.MultiHeadAttention"},
    ],
    ids=["none", "not-an-object", "eager", "attention", "no-node", "bool", "str", "no-count"],
)
def test_parts_whose_vision_attention_is_not_multi_head_attention_build_nothing(
    own_run, tmp_path, told
):
    # Eager attention holds every layer's scores for all the pictures of a run, and the
    # runtime runs the graph once over a video's frames.
    own_run.gaps = {"vision_attention": told}
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED
    said = _detail_of(result, "onnx own layout")
    assert said.startswith(f"vision.onnx's attention is said to be {told!r}, not "), said
    assert own_run.builds == []


def _graph(*ops: tuple[str, str]) -> Any:
    import types

    nodes = [types.SimpleNamespace(domain=domain, op_type=op) for domain, op in ops]
    return types.SimpleNamespace(graph=types.SimpleNamespace(node=nodes))


MHA = ("com.microsoft", "MultiHeadAttention")


def test_the_parts_script_counts_the_vision_graphs_multi_head_attention():
    held = _parts_namespace()["attention_held"]
    assert held(_graph(("", "MatMul"), MHA, ("", "Add"), MHA)) == 2


@pytest.mark.parametrize(
    "ops",
    [
        (("", "MatMul"), ("", "Softmax"), ("", "MatMul")),
        (MHA, ("", "Softmax")),
        (("", "MatMul"), ("", "Add")),
        (("", "MultiHeadAttention"),),
        (("com.microsoft", "Attention"),),
    ],
    ids=["eager", "one-layer-eager", "none", "default-domain", "packed-attention"],
)
def test_the_parts_script_refuses_a_vision_graph_whose_attention_is_eager(ops):
    with pytest.raises(ValueError, match="its attention was written eager"):
        _parts_namespace()["attention_held"](_graph(*ops))


def test_the_tower_is_switched_after_its_reference_rows_and_exported_with_the_table():
    # The wrapper's rows are held to get_image_features' read with eager attention.
    reference = PARTS_SOURCE.index("        reference = pooled.reshape(-1, hidden)\n")
    switch = PARTS_SOURCE.index(
        "        cfg.vision_config._attn_implementation = MHA_IMPLEMENTATION\n"
    )
    wrapped = PARTS_SOURCE.index("        wrapped = wrapper(patches, mask, shapes)\n")
    assert reference < switch < wrapped
    assert "external_data=False, custom_translation_table=table)" in PARTS_SOURCE
    assert "    attention_nodes = attention_held(graph)\n" in PARTS_SOURCE


def test_the_parts_go_into_a_folder_no_other_run_has(own_run, tmp_path, monkeypatch):
    # A folder an earlier run, or another process with this one's id, left is not this run's
    # to write into or remove.
    out = tmp_path / "out"
    out.mkdir()
    left = out / f".parts.partial-{os.getpid()}"
    left.mkdir()
    (left / "theirs").write_text("kept", encoding="utf-8")
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    (used,) = own_run.parts_dirs
    assert used != left and used.parent == out and not used.exists()
    assert (left / "theirs").read_text(encoding="utf-8") == "kept"


def test_a_run_refused_before_the_parts_removes_nothing(own_run, tmp_path, monkeypatch):
    from litetune import onnx_convert

    out = tmp_path / "out"
    out.mkdir()
    left = out / f".parts.partial-{os.getpid()}"
    left.mkdir()
    monkeypatch.setattr(onnx_convert, "_tuned_int4", lambda *a: "no GPU to tune on")
    result = run_onnx_export(
        _request(_smol_checkpoint(tmp_path), tmp_path, recipes=("int4-tuned",))
    )
    assert result.exports == [] and own_run.parts_dirs == []
    assert left.is_dir()
    assert not [p for p in out.iterdir() if p.name.startswith(".parts") and p != left]


def test_a_vision_graph_at_other_rows_builds_nothing(own_run, tmp_path):
    own_run.rows = 1024
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert "gives 1024 rows for a picture, where smolvlm2 is trained at 64" in _detail_of(
        result, "onnx own layout"
    )
    assert own_run.builds == []


# ---------------------------------------------------------------------------
# InternVL3-1B's layout
# ---------------------------------------------------------------------------

IVL_TEMPLATE = _fixture("internvl3-1b-hf-014c058.chat_template.jinja")
IVL_PICTURE = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}]


def test_internvl3s_layout_is_its_specs_picture():
    layout = INTERNVL3_LAYOUT
    assert layout.tokens_per_picture == INTERNVL3_1B.vision_tokens == 256
    assert (layout.side, layout.side) == onnx_convert.PICTURE_SIZES["internvl3"] == (448, 448)
    # 32 x 32 patches of 14, merged 2 x 2: the runtime's count is the spec's.
    assert layout.max_num_patches == 1024
    assert (layout.side // layout.patch_size // layout.spatial_merge_size) ** 2 == 256
    assert layout.mean == (0.485, 0.456, 0.406) and layout.std == (0.229, 0.224, 0.225)


def test_internvl3s_picture_reaches_the_model_as_its_processor_writes_it():
    """The runtime writes `<image>` as `<|image_start|>`, the soft tokens and `<|image_end|>`;
    in the checkpoint's names that is `<img>`, `<IMG_CONTEXT>` x n and `</img>`."""
    layout = INTERNVL3_LAYOUT
    soft = "<image>" * 3
    expanded = layout.image_part.replace("<image>", "<|image_start|>" + soft + "<|image_end|>")
    for theirs, ours in layout.renames.items():
        expanded = expanded.replace(ours, theirs)
    assert expanded == "<img>" + "<IMG_CONTEXT>" * 3 + "</img>"
    assert layout.reference_image_form == ("<img><image_soft_token></img>", "<IMG_CONTEXT>")


def test_internvl3s_folder_template_is_the_checkpoints_in_the_folders_names():
    ours = _render(INTERNVL3_LAYOUT.template, IVL_PICTURE, True)["text"]
    assert ours == _render(IVL_TEMPLATE, IVL_PICTURE, True)["text"].replace(
        "<IMG_CONTEXT>", "<image>"
    )
    for messages, gen in (
        ([{"role": "user", "content": "hi"}], True),
        ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], False),
    ):
        assert _render(INTERNVL3_LAYOUT.template, messages, gen) == _render(
            IVL_TEMPLATE, messages, gen
        )
    old, new = INTERNVL3_LAYOUT.reference_image_form
    trained = _render(INTERNVL3_TEMPLATE, IVL_PICTURE, True)["text"]
    assert trained.replace(old, new) == ours.replace("<image>", "<IMG_CONTEXT>")


def test_internvl3s_tokens_are_renamed(tmp_path):
    tokens = [
        {"id": 151644, "content": "<|im_start|>"},
        {"id": 151665, "content": "<img>"},
        {"id": 151666, "content": "</img>"},
        {"id": 151667, "content": "<IMG_CONTEXT>"},
    ]
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"added_tokens": tokens, "model": {"vocab": {}}}), encoding="utf-8"
    )
    rename_tokens(tmp_path, INTERNVL3_LAYOUT.renames)
    added = json.loads((tmp_path / "tokenizer.json").read_text())["added_tokens"]
    assert {a["id"]: a["content"] for a in added} == {
        151644: "<|im_start|>",
        151665: "<|image_start|>",
        151666: "<|image_end|>",
        151667: "<image>",
    }


def test_internvl3s_processor_resizes_to_448_with_imagenets_normalisation(tmp_path):
    config = processor_config(INTERNVL3_LAYOUT)
    (tmp_path / "processor_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert onnx_convert.picture_size_of(tmp_path) == (448, 448)
    steps = {
        t["operation"]["type"]: t["operation"].get("attrs")
        for t in config["processor"]["transforms"]
    }
    assert steps["Normalize"] == {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def test_the_parts_script_builds_internvl3s_parts():
    assert '"internvl3": internvl3_parts' in PARTS_SOURCE
    assert "Qwen2ForCausalLM" in PARTS_SOURCE


def test_verify_counts_a_pictures_soft_tokens_by_the_folders_name_for_them():
    """InternVL3's folder knows `<IMG_CONTEXT>` as `<image>`, and the runtime refuses a
    placeholder that is not one id; the other families' placeholder keeps its name."""
    from types import SimpleNamespace

    from litetune import verify

    def token(model: str) -> str:
        request: Any = SimpleNamespace(reference=model)
        return verify._folder_image_token(request)

    assert token(INTERNVL3_1B.model) == "<image>" != INTERNVL3_1B.image_token
    assert token(SMOL) == "<image>" == SMOLVLM2_500M.image_token
    assert token("LiquidAI/LFM2.5-VL-450M") == "<image>"


# ---------------------------------------------------------------------------
# A video's frames through vision.onnx in one run
# ---------------------------------------------------------------------------


def test_the_vision_batch_is_the_video_specs_max_frames_where_one_names_the_layout():
    from litetune import llm_video
    from litetune.onnx_own_layout import PICTURE_BATCH, VISION_BATCH, max_frames_of

    assert llm_video.SMOLVLM2_500M_VIDEO.picture is SMOLVLM2_LAYOUT.picture
    assert VISION_BATCH["smolvlm2"] == llm_video.SMOLVLM2_500M_VIDEO.max_frames == 64
    assert max_frames_of(SMOLVLM2_LAYOUT) == 64
    # No video spec names InternVL3's picture: the bound pictures always had.
    assert max_frames_of(INTERNVL3_LAYOUT) is None
    assert VISION_BATCH["internvl3"] == PICTURE_BATCH == 16


@pytest.mark.parametrize("frames, bound", [(100, 100), (8, 16)])
def test_the_bound_follows_the_specs_not_a_number_of_its_own(monkeypatch, frames, bound):
    from dataclasses import replace

    from litetune import llm_video, onnx_own_layout

    spec = replace(llm_video.SMOLVLM2_500M_VIDEO, max_frames=frames)
    monkeypatch.setattr(llm_video, "VIDEO_SPECS", (spec,))
    assert onnx_own_layout.vision_batch(SMOLVLM2_LAYOUT) == bound


def test_the_vision_graph_is_exported_for_the_bound_it_is_given():
    assert 'Dim("num_images", max=int(spec["vision_batch"]))' in PARTS_SOURCE
    assert "max=16" not in PARTS_SOURCE


def test_convert_gives_the_parts_script_the_layouts_bound_and_frames(own_run, tmp_path):
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.PASSED, result.as_dict()
    (spec,) = own_run.specs
    assert spec["vision_batch"] == 64 and spec["max_frames"] == 64
    said = _detail_of(result, "onnx own layout")
    assert "exported for up to 64 pictures in one run" in said
    assert "64 pictures in one batch, as a video's frames are sent, gave 4096 rows" in said
    assert "5120.5 MiB after that run" in said


@pytest.mark.parametrize(
    "gaps, said",
    [
        ({"vision_batch": 16}, "was exported for 16 pictures in one run, where smolvlm2 takes 64"),
        ({"max_frames": None}, "was run on None pictures in one batch"),
        ({"max_frames": 1}, "was run on 1 pictures in one batch"),
        ({"vision_rows_at_max_frames": 64}, "gives 64 rows for 64 pictures in one batch"),
        ({"vision_rows_at_max_frames": None}, "gives None rows for 64 pictures in one batch"),
    ],
)
def test_parts_that_do_not_take_a_videos_frames_build_nothing(own_run, tmp_path, gaps, said):
    own_run.gaps = gaps
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    assert result.outcome is Outcome.FAILED
    assert said in _detail_of(result, "onnx own layout")
    assert own_run.builds == []


def test_convert_gives_internvl3s_parts_the_bound_pictures_always_had(monkeypatch, tmp_path):
    # Its picture is no video spec's: the graph is exported for 16 pictures, no run on a
    # video's frames is asked, and the batch parity is checked as for any layout. Not run on a
    # real conversion yet.
    import io
    import types

    from litetune.events import EventStream

    asked: list[dict[str, Any]] = []
    rows = INTERNVL3_LAYOUT.tokens_per_picture
    answer = {
        "ok": True,
        "wrapper_vs_transformers": 0.0,
        "graph_vs_wrapper": 1e-6,
        "text_decoder_vs_checkpoint": 0.0,
        "batch_vs_alone": 0.0,
        "vision_attention": {"op": "com.microsoft.MultiHeadAttention", "nodes": 24},
        "tokens_per_picture": rows,
        "vision_batch": 16,
        "max_frames": None,
        "vision_rows_at_max_frames": None,
        "peak_rss_mb_before_max_frames": None,
        "vision_peak_rss_mb_at_max_frames": None,
    }

    def parts(request, folder, spec, mode):
        asked.append(spec)
        return answer, ""

    monkeypatch.setattr(onnx_convert, "_run_parts_script", parts)
    from litetune.checks import CheckSet

    result = types.SimpleNamespace(checks=CheckSet("convert"))
    request: Any = types.SimpleNamespace(model=tmp_path / "ivl")
    events = EventStream(io.StringIO())
    assert onnx_convert._own_parts(request, result, events, INTERNVL3_LAYOUT, tmp_path / "p")
    (spec,) = asked
    assert (spec["vision_batch"], spec["max_frames"]) == (16, None)
    (check,) = result.checks.checks
    assert check.outcome is Outcome.PASSED
    assert (
        "exported for up to 16 pictures in one run, its attention 24 "
        "com.microsoft.MultiHeadAttention nodes;" in check.detail
    )
    assert "two pictures in one batch give each one's rows alone" in check.detail
    assert "as a video's frames are sent" not in check.detail
    assert check.observed["batch_vs_alone"] == 0.0
    assert "batch_gap = batch_parity(run, patches.numpy(), second.numpy())" in PARTS_SOURCE
    assert PARTS_SOURCE.count("return vision_parts(spec, model, Vision().eval(),") == 2


def test_internvl3_parts_are_not_run_on_frames_it_has_no_video_for():
    from litetune.onnx_convert import batch_problem

    rows = INTERNVL3_LAYOUT.tokens_per_picture
    got = {"vision_batch": 16, "max_frames": None, "vision_rows_at_max_frames": None}
    assert batch_problem(got, INTERNVL3_LAYOUT) is None
    assert "where internvl3 takes 16" in str(
        batch_problem({**got, "vision_batch": 64}, INTERNVL3_LAYOUT)
    )
    assert batch_problem(
        {**got, "max_frames": 16, "vision_rows_at_max_frames": 16 * rows}, INTERNVL3_LAYOUT
    )


class _Graph:
    """vision.onnx as a function of its patches: each picture's rows its patches' row sums,
    `rows` per picture, so a batch gives each picture's rows in order unless `mix` says how a
    broken batch axis would move them."""

    def __init__(self, rows: int = 4, mix: str | None = None) -> None:
        self.rows = rows
        self.mix = mix
        self.batches: list[int] = []

    def __call__(self, patches):
        self.batches.append(int(patches.shape[0]))
        per = patches.reshape(patches.shape[0], self.rows, -1).sum(-1)
        if self.mix == "reversed":
            per = per[::-1]
        if self.mix == "first" and per.shape[0] > 1:
            per = np.repeat(per[:1], per.shape[0], axis=0)
        return per.reshape(-1, 1).astype(np.float32)


def _pictures(seed: int) -> Any:
    return np.random.default_rng(seed).uniform(-1, 1, size=(1, 8, 3)).astype(np.float32)


def test_two_pictures_in_one_batch_give_each_ones_rows_alone_in_order():
    graph = _Graph()
    gap = _parts_namespace()["batch_parity"](graph, _pictures(1), _pictures(2))
    assert gap == 0.0
    # The two together, then each alone.
    assert graph.batches == [2, 1, 1]


@pytest.mark.parametrize("mix", ["reversed", "first"])
def test_a_batch_axis_that_moves_a_pictures_rows_is_refused(mix):
    with pytest.raises(ValueError, match="two pictures in one batch and for each alone"):
        _parts_namespace()["batch_parity"](_Graph(mix=mix), _pictures(1), _pictures(2))


def test_the_batch_parity_takes_two_different_pictures():
    parity = _parts_namespace()["batch_parity"]
    with pytest.raises(ValueError, match="two different pictures"):
        parity(_Graph(), _pictures(1), _pictures(1))
    with pytest.raises(ValueError, match="two different pictures"):
        parity(_Graph(), np.concatenate([_pictures(1), _pictures(2)]), _pictures(3))


def test_the_script_checks_the_batch_on_a_second_picture_and_runs_the_frames():
    # The source as it calls them in `vision_parts`.
    assert "batch_gap = batch_parity(run, patches.numpy(), second.numpy())" in PARTS_SOURCE
    # On every layout a video spec names; `batch_problem` refuses an answer without its rows.
    assert "    if frames:\n        at_frames = max_frames_run(run, int(frames)" in PARTS_SOURCE
    for key in onnx_convert.BATCH_FACTS + ("batch_vs_alone",):
        assert f'"{key}"' in PARTS_SOURCE, key


def test_the_frames_run_gives_rows_per_picture_and_the_peak_rss():
    namespace = _parts_namespace()
    graph = _Graph(rows=4)
    got = namespace["max_frames_run"](graph, 64, 4, 6, 4)
    assert graph.batches == [64]
    assert got["vision_rows_at_max_frames"] == 256
    assert isinstance(got["vision_peak_rss_mb_at_max_frames"], float)
    assert got["vision_peak_rss_mb_at_max_frames"] >= got["peak_rss_mb_before_max_frames"] > 0


def test_frames_that_give_other_rows_or_cannot_run_are_refused():
    namespace = _parts_namespace()
    with pytest.raises(
        ValueError, match="gives 128 rows for 64 pictures in one batch, not 64 of 4"
    ):
        namespace["max_frames_run"](_Graph(rows=2), 64, 4, 6, 4)

    def out_of_memory(patches):
        raise MemoryError("bad allocation")

    with pytest.raises(RuntimeError, match="did not run 64 pictures in one batch: MemoryError"):
        namespace["max_frames_run"](out_of_memory, 64, 4, 6, 4)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no `resource` module")
@pytest.mark.parametrize("platform, peak", [("darwin", 3 * 1024 * 1024), ("linux", 3 * 1024)])
def test_the_peak_rss_is_read_in_the_platforms_unit(monkeypatch, platform, peak):
    import resource
    import sys
    import types

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=peak))
    assert _parts_namespace()["peak_rss_mb"]() == 3.0


def _folder(observed: dict[str, Any] | None, outcome: str = "passed") -> Any:
    from types import SimpleNamespace

    checks = (
        []
        if observed is None
        else [{"name": "onnx own layout", "outcome": outcome, "observed": observed}]
    )
    return SimpleNamespace(report=SimpleNamespace(checks=tuple(checks)), report_problem=None)


def test_a_folder_is_taken_for_a_video_where_its_record_says_the_frames():
    from types import SimpleNamespace

    from litetune.onnx_convert import folder_frames_problem

    assert folder_frames_problem(_folder({"vision_batch": 64, "max_frames": 64}), 64) is None
    for observed in (
        {"vision_batch": 16, "max_frames": None},
        {"vision_batch": 64, "max_frames": 16},
        {},
    ):
        assert "convert the checkpoint again" in str(folder_frames_problem(_folder(observed), 64))
    assert "records no passed" in str(folder_frames_problem(_folder(None), 64))
    assert "records no passed" in str(
        folder_frames_problem(_folder({"vision_batch": 64, "max_frames": 64}, "failed"), 64)
    )
    bare = SimpleNamespace(report=None, report_problem="no convert.json")
    assert "has no convert.json" in str(folder_frames_problem(bare, 64))


def test_the_registry_reads_whether_a_video_fits_the_vision_graph(monkeypatch):
    from dataclasses import replace

    from litetune import llm_video, onnx_own_layout
    from litetune.onnx_own_layout import frames_problem

    spec = llm_video.SMOLVLM2_500M_VIDEO
    assert frames_problem(spec) is None
    monkeypatch.setattr(onnx_own_layout, "VISION_BATCH", {"smolvlm2": 16, "internvl3": 16})
    assert "takes at most 16 pictures in one run" in str(frames_problem(spec))
    gemma = llm_video.llm_images.GEMMA4_E2B
    assert "lays out no vision graph of its own" in str(
        frames_problem(replace(spec, picture=gemma))
    )


def _vision_graph(dim_param: str, dim_value: int) -> Any:
    dim = types.SimpleNamespace(dim_param=dim_param, dim_value=dim_value)
    other = types.SimpleNamespace(dim_param="", dim_value=1)

    def given(name, first):
        shape = types.SimpleNamespace(dim=[first, other])
        return types.SimpleNamespace(
            name=name, type=types.SimpleNamespace(tensor_type=types.SimpleNamespace(shape=shape))
        )

    inputs = [given("spatial_shapes", other), given("pixel_values", dim)]
    return types.SimpleNamespace(graph=types.SimpleNamespace(input=inputs))


def test_the_parts_script_takes_a_vision_graph_whose_picture_axis_a_run_sets():
    assert _parts_namespace()["picture_axis_held"](_vision_graph("num_images", 0), 16) is None


def test_the_parts_script_refuses_a_vision_graph_fixed_to_one_picture():
    # InternVL3-1B-hf's, exported on a one-picture example: pixel_values [1, 1024, 588].
    with pytest.raises(ValueError, match=r"takes 1 picture\(s\) per run, not up to 16"):
        _parts_namespace()["picture_axis_held"](_vision_graph("", 1), 16)


def test_the_vision_graph_is_exported_on_two_different_pictures():
    # torch.export fixes a dynamic axis whose example size is 1; the second picture is the
    # one the batch parity takes.
    assert (
        "wrapper, (torch.cat([patches, second]), mask.repeat(2, 1), shapes.repeat(2, 1)),"
        in PARTS_SOURCE
    )
    assert "second = to_patches(picture.flip(-1), grid, patch)\n" in PARTS_SOURCE
    assert '    picture_axis_held(graph, int(spec["vision_batch"]))\n' in PARTS_SOURCE


def test_windows_reads_its_peak_working_set_not_getrusage(monkeypatch):
    # Windows has no `resource`; the script asks the process's own memory counters there.
    namespace = _parts_namespace()
    monkeypatch.setattr(sys, "platform", "win32")
    namespace["windows_peak_working_set_mb"] = lambda: 12.5
    assert namespace["peak_rss_mb"]() == 12.5
    assert "PeakWorkingSetSize" in PARTS_SOURCE and "K32GetProcessMemoryInfo" in PARTS_SOURCE


def test_a_peak_rss_the_script_could_not_read_is_said_so_not_none_mib(own_run, tmp_path):
    own_run.gaps = {"peak_rss_mb_before_max_frames": None, "vision_peak_rss_mb_at_max_frames": None}
    result = run_onnx_export(_request(_smol_checkpoint(tmp_path), tmp_path))
    said = _detail_of(result, "onnx own layout")
    assert "gave 4096 rows, the script's peak RSS could not be read on this platform" in said
    assert "None MiB" not in said
