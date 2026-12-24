"""OpenGVLab/InternVL3-1B-hf: its rule, its template, its picture spec, and the paths that read
them.

The checkpoint's template is the fixture `internvl3-1b-hf-014c058.chat_template.jinja`
(`fixtures/README.md`); its bundles carry `models.INTERNVL3_TEMPLATE_FILE`, that template with
an image part written for LiteRT-LM's FastVLM processor. `convert` runs on `test_export`'s
`FakeToolchain`, whose repack reads the fake bundle's LlmMetadata and its vision graphs'
shapes. Nothing is fetched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import buildable_here, mark_provisioned
from test_embedding_prepare_images import FakeImageInspector, _fake_image, _rows_file
from test_export import FAKE_TOML, FakeToolchain
from test_smolvlm2 import _Counter, _picture_turn, _script_functions, _split
from test_template_checks import _compose, _fixture, _minijinja, _render
from test_tune import FakeTrainer, check_named

from litetune import envs, export, llm_images, models
from litetune.checks import Outcome
from litetune.export import EXTENSION_FLAG, REFUSED_SUFFIX, ExportRequest, run_export
from litetune.fast_vlm_export import INTERNVL3_FILE, INTERNVL3_SOURCE
from litetune.llm_images import (
    INTERNVL3_1B,
    INTERNVL3_TEMPLATE,
    PROCESSOR_FILES,
    RECORD_KEY,
    TEMPLATE_FILE,
    checkpoint_spec,
    picture_spec_for,
    processor_digests,
)
from litetune.models import identify, plan_export, renders_declarations_for
from litetune.prepare import (
    LLM_IMAGE_LENGTHS,
    LLM_IMAGES_READ,
    PrepareRequest,
    llm_image_lengths,
    llm_images_read,
    prepare,
)
from litetune.template_checks import TOOLS, single_turn_differences
from litetune.tune import IMAGES_CHECK, TuneRequest, run_tune

IVL = "OpenGVLab/InternVL3-1B-hf"
CHECKPOINT_TEMPLATE = _fixture("internvl3-1b-hf-014c058.chat_template.jinja")
SNAPSHOT = "/hf/hub/models--OpenGVLab--InternVL3-1B-hf/snapshots/" + "0" * 40
TEMPLATE_IMAGE = INTERNVL3_1B.script["template_image"]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [IVL, IVL.lower(), SNAPSHOT])
def test_the_checkpoint_is_claimed_by_its_own_rule(model):
    assert identify(model).family == "internvl3"


@pytest.mark.parametrize(
    "model",
    [
        # The remote-code checkpoint of the same weights, which loads only with remote code.
        "OpenGVLab/InternVL3-1B",
        "OpenGVLab/InternVL3-2B-hf",
        "OpenGVLab/InternVL3_5-1B-HF",
        "OpenGVLab/InternVL3-1B-hf-Extra",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ],
)
def test_its_siblings_are_not_claimed(model):
    rules = identify(model)
    assert rules is None or rules.family != "internvl3", model


def test_a_tuned_checkpoint_is_claimed_through_its_record(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": IVL}), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps(
            {"model_type": "internvl", "architectures": ["InternVLForConditionalGeneration"]}
        ),
        encoding="utf-8",
    )
    assert identify(str(checkpoint)).family == "internvl3"


def test_the_rule_loads_and_scopes_as_a_vision_language_model():
    rules = identify(IVL)
    assert rules.auto_model == "AutoModelForImageTextToText"
    assert rules.lora_container == "language_model"
    assert "72 modules in the vision tower beside 168" in rules.lora_container_reason
    assert rules.export_extension == (INTERNVL3_FILE, INTERNVL3_SOURCE)
    assert "AutoModelForImageTextToText" in rules.export_extension_reason


def test_the_bundle_carries_the_packaged_template():
    plan = plan_export(IVL, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    packaged = models.packaged_template(models.INTERNVL3_TEMPLATE_FILE)
    assert plan.added == (f"{models.TEMPLATE_FLAG}={packaged}",)
    assert Path(packaged).read_bytes().decode("utf-8") == INTERNVL3_TEMPLATE


def test_its_text_rows_record_no_tool_path_and_say_why():
    renders, why = renders_declarations_for(IVL)
    assert renders is False
    assert "never read `tools`" in why
    wire = models.wire_format_for(IVL)
    assert wire.name is None and wire.reason.endswith(why)


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------


def test_the_fixture_is_the_checkpoints_template():
    digest = hashlib.sha256(CHECKPOINT_TEMPLATE.encode("utf-8")).hexdigest()
    assert digest == "b3e3fa7cdeceec1d3dfe0d17b77724baf3857714e688f3a700261567e96140eb"
    assert INTERNVL3_1B.template_revision == "014c0583a0d4bedf29fbe2dbff4f865eb998e171"


def test_the_packaged_template_is_the_checkpoints_with_its_image_part_alone_edited():
    part = "{{ '<IMG_CONTEXT>\n' }}"
    assert CHECKPOINT_TEMPLATE.count(part) == 1
    edited = CHECKPOINT_TEMPLATE.replace(part, "{{ '" + TEMPLATE_IMAGE + "\n' }}")
    assert INTERNVL3_TEMPLATE == edited
    digest = hashlib.sha256(INTERNVL3_TEMPLATE.encode("utf-8")).hexdigest()
    assert digest == INTERNVL3_1B.template_sha256
    assert "<image_soft_token>" in TEMPLATE_IMAGE


def test_the_template_renders_single_turns_as_the_checkpoints_through_transformers(tmp_path):
    """What `_INTERNVL3_TEMPLATE_REASON` says: a text turn renders as the checkpoint's own,
    every single-turn case."""
    special = {"eos_token": "<|im_end|>"}
    renders = _compose(tmp_path, CHECKPOINT_TEMPLATE, INTERNVL3_TEMPLATE, special=special)
    differences = single_turn_differences(renders["reference"], renders["candidates"]["canonical"])
    assert differences == [], differences[:3]


@pytest.mark.parametrize(
    ("messages", "gen", "expected"),
    [
        (
            [{"role": "user", "content": "hi"}],
            True,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        ),
        (
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
            False,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nyo<|im_end|>\n",
        ),
        (
            _picture_turn(),
            True,
            "<|im_start|>user\n" + TEMPLATE_IMAGE + "\nq<|im_end|>\n<|im_start|>assistant\n",
        ),
    ],
)
def test_the_runtime_renders_the_template_as_transformers_does(messages, gen, expected):
    """MiniJinja, as LiteRT-LM hands the turn over, and the renderer that stands for
    transformers' Jinja2 give the same text; no system turn is written."""
    assert _render(INTERNVL3_TEMPLATE, messages, gen)["text"] == expected
    assert _minijinja(INTERNVL3_TEMPLATE, messages, gen) == {"text": expected}


def test_a_picture_reaches_the_processor_as_the_checkpoints_template_writes_it():
    """`tune` and the reference hand the processor the bundle template's rendering with
    `template_image` replaced by `<IMG_CONTEXT>`: the checkpoint's own rendering of the
    turn."""
    processor_text = _script_functions("processor_text")["processor_text"]
    ours = _render(INTERNVL3_TEMPLATE, _picture_turn(), True)["text"]
    theirs = _render(CHECKPOINT_TEMPLATE, _picture_turn(), True)["text"]
    assert processor_text(ours, INTERNVL3_1B.script) == theirs


@pytest.mark.parametrize("template", [CHECKPOINT_TEMPLATE, INTERNVL3_TEMPLATE])
def test_neither_template_reads_tools(template):
    """What `_INTERNVL3_NO_TOOL_PATH_REASON` says."""
    for messages, gen in (
        ([{"role": "user", "content": "q"}], True),
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], False),
    ):
        plain = _render(template, messages, gen)["text"]
        assert _render(template, messages, gen, tools=list(TOOLS))["text"] == plain
    assert "tool" not in template


def test_the_answer_follows_the_generation_prompt_directly():
    class Tok:
        def apply_chat_template(self, messages, chat_template, tokenize, add_generation_prompt):
            return _render(chat_template, messages, add_generation_prompt)["text"]

    script = _script_functions("picture_answer_prefix")
    assert "answer_prefix" not in INTERNVL3_1B.script
    assert script["picture_answer_prefix"](Tok(), INTERNVL3_TEMPLATE, "") == ""
    with pytest.raises(script["RunRefused"], match="does not write"):
        script["picture_answer_prefix"](Tok(), INTERNVL3_TEMPLATE, " ")


# ---------------------------------------------------------------------------
# The picture spec
# ---------------------------------------------------------------------------


def test_the_spec_is_found_by_id_and_through_a_record(tmp_path):
    assert picture_spec_for(IVL) is INTERNVL3_1B
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": IVL}), encoding="utf-8")
    assert checkpoint_spec(str(checkpoint)) is INTERNVL3_1B
    assert picture_spec_for("OpenGVLab/InternVL3-1B") is None


def test_the_spec_is_what_the_bundle_and_the_processor_give():
    spec = INTERNVL3_1B
    assert (spec.vision_tokens, spec.picture_tokens, spec.max_num_patches) == (256, 258, 1024)
    assert spec.bundle_model_type == "fast_vlm" and not spec.bundle_markers
    assert spec.bundle_image_fields == {"image_tensor_height": 448, "image_tensor_width": 448}
    assert spec.encoder_rows == 256
    assert spec.script["processor_settings"] == {"crop_to_patches": False, "do_resize": False}
    assert spec.script["picture_size"] == [448, 448]
    assert spec.script["image_token"] == "<IMG_CONTEXT>"
    assert spec.script["vision_module"] == "vision_tower"
    assert spec.vision_extension == INTERNVL3_SOURCE
    assert spec.vision_extension_file == INTERNVL3_FILE
    assert TEMPLATE_IMAGE == (spec.start_of_image + "<image_soft_token>" + spec.end_of_image)
    assert spec.frozen_prefixes == (
        "model.vision_tower.",
        "model.multi_modal_projector.",
        "model.language_model.embed_tokens.",
    )


def test_the_extension_types_the_bundle_and_clears_the_start_token():
    compile(INTERNVL3_SOURCE, INTERNVL3_FILE, "exec")
    assert "IMAGE_SIZE = 448" in INTERNVL3_SOURCE
    assert "MEAN = (0.485, 0.456, 0.406)" in INTERNVL3_SOURCE
    assert 'ClearField("start_token")' in INTERNVL3_SOURCE
    assert "hidden[:, 1:, :]" in INTERNVL3_SOURCE
    assert 'model_types = ("internvl",)' in INTERNVL3_SOURCE


def _extension_namespace() -> dict[str, Any]:
    """The extension's `_default_rope`, run here without litert-torch."""
    import ast

    tree = ast.parse(INTERNVL3_SOURCE)
    body: list[ast.stmt] = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_default_rope"
    ]
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), INTERNVL3_FILE, "exec"), namespace)
    return namespace


def test_the_dynamic_rope_is_written_as_the_default_one_up_to_its_length():
    from types import SimpleNamespace

    default_rope = _extension_namespace()["_default_rope"]
    dynamic = {"factor": 2.0, "rope_theta": 1e6, "rope_type": "dynamic", "type": "dynamic"}
    config = SimpleNamespace(rope_parameters=dict(dynamic), max_position_embeddings=32768)
    default_rope(config, 4096)
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 1e6}
    longer = SimpleNamespace(rope_parameters=dict(dynamic), max_position_embeddings=32768)
    with pytest.raises(ValueError, match="only up to 32768"):
        default_rope(longer, 32769)
    plain = SimpleNamespace(rope_parameters={"rope_type": "default", "rope_theta": 1.0})
    assert default_rope(plain, 10**9) is plain


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def test_prepare_reads_its_pictures_and_says_what_they_cost(tmp_path):
    rows = []
    for label in ("angular_leaf_spot", "bean_rust", "healthy"):
        for i in range(12):
            _fake_image(tmp_path / "pics" / f"{label}-{i}.jpg", fmt="JPEG", width=500, height=500)
            rows.append({"prompt": "which", "completion": label, "image": f"pics/{label}-{i}.jpg"})
    request = PrepareRequest(
        data=_rows_file(tmp_path, rows),
        output_dir=tmp_path / "split",
        context_length=4096,
        base_model=IVL,
        images=FakeImageInspector(),
        tokens=_Counter(),
    )
    result = prepare(request)
    assert result.outcome is not Outcome.FAILED and result.images is not None
    lengths = llm_image_lengths(INTERNVL3_1B)
    assert "its text plus 258 tokens" in lengths
    assert "(256 soft tokens and the two markers around them)" in lengths
    assert lengths in result.limitations and LLM_IMAGE_LENGTHS not in result.limitations
    read = llm_images_read(INTERNVL3_1B)
    assert IVL in read and "0.13.0 and earlier" in read
    assert read in result.limitations and LLM_IMAGES_READ not in result.limitations


# ---------------------------------------------------------------------------
# tune: the parent
# ---------------------------------------------------------------------------


@pytest.fixture
def trainer(monkeypatch, tmp_path) -> FakeTrainer:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeTrainer()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def test_a_split_with_pictures_trains_with_the_packaged_template(trainer, tmp_path):
    request = TuneRequest(
        model=IVL, data=_split(tmp_path), output_dir=tmp_path / "tuned", method="lora"
    )
    result = run_tune(request)
    assert check_named(result, IMAGES_CHECK).outcome is Outcome.PASSED
    assert result.request.env is envs.TRAIN_VISION
    (config,) = trainer.configs
    images = config["images"]
    assert images["template_repo"] == IVL
    assert images["template_text"] == INTERNVL3_TEMPLATE
    assert images["template_sha256"] == INTERNVL3_1B.template_sha256
    assert images["vision_tokens"] == 256
    assert images["template_image"] == TEMPLATE_IMAGE
    assert images["image_token"] == "<IMG_CONTEXT>"
    assert config["auto_model"] == "AutoModelForImageTextToText"
    assert config["lora_container"] == "language_model"


def test_a_text_split_loads_with_the_rules_class_too(trainer, tmp_path):
    request = TuneRequest(
        model=IVL,
        data=_split(tmp_path, pictures=False),
        output_dir=tmp_path / "tuned",
        method="lora",
    )
    result = run_tune(request)
    assert result.request.env is envs.TRAIN
    (config,) = trainer.configs
    assert config["images"] is None
    assert config["auto_model"] == "AutoModelForImageTextToText"


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------

VISION_TOML = FAKE_TOML + "".join(
    f'\n[[section]]\nmodel_type = "{kind}"\nsection_type = "TFLiteModel"\n'
    f'data_path = "{kind}.tflite"\n'
    for kind in ("vision_encoder", "vision_adapter")
)


def _fast_vlm(height: int = 448, width: int = 448) -> str:
    fields = {"image_tensor_height": height, "image_tensor_width": width}
    return "llm_model_type: " + json.dumps({"fast_vlm": fields}) + "\n"


def _graphs(encoder_rows: int = 256, adapter_rows: int = 256) -> dict[str, dict]:
    return {
        "vision_encoder.tflite": {
            "inputs": {"images": [1, 448, 448, 3]},
            "outputs": {"features": [1, encoder_rows, 4096]},
        },
        "vision_adapter.tflite": {
            "inputs": {"soft_tokens": [1, adapter_rows, 4096]},
            "outputs": {"mm_embedding": [1, adapter_rows, 896]},
        },
    }


def _checkpoint(tmp_path: Path) -> Path:
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    for name in PROCESSOR_FILES:
        text = json.dumps({"name": name}) if name == "tokenizer_config.json" else name
        (model / name).write_text(text, encoding="utf-8")
    (model / TEMPLATE_FILE).write_bytes(INTERNVL3_TEMPLATE.encode())
    (model / "config.json").write_text("{}", encoding="utf-8")
    record = {
        "vision_tokens": 256,
        "template_sha256": INTERNVL3_1B.template_sha256,
        "processor_sha256": processor_digests(model),
        "frozen": {
            "checked": 3,
            "per_prefix": {p: 1 for p in INTERNVL3_1B.frozen_prefixes},
            "changed": [],
            "missing": [],
        },
    }
    sidecar = {"base_model": IVL, "prompt_mode": "runtime_rendered", RECORD_KEY: record}
    (model / "litetune.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return model


@pytest.fixture
def vision_bundle(monkeypatch, tmp_path) -> FakeToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))

    def fake_provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeToolchain()
    monkeypatch.setattr(envs.StageEnv, "provision", fake_provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    fake.repack_toml = VISION_TOML
    fake.metadata_extra = _fast_vlm()
    fake.repack_graphs = _graphs()
    return fake


def _export_request(tmp_path: Path, model: Path | str) -> ExportRequest:
    return ExportRequest(
        model=str(model), output_dir=tmp_path / "out", recipes=("dynamic_wi8_afp32",)
    )


def test_a_picture_checkpoint_exports_through_the_fast_vlm_extension(tmp_path, vision_bundle):
    model = _checkpoint(tmp_path)
    request = _export_request(tmp_path, model)
    assert request.env is envs.EXPORT_VISION and request.picture is INTERNVL3_1B
    (exported,) = run_export(request).exports
    assert exported.ok, exported.check.detail
    (call,) = vision_bundle.exports
    for flag in INTERNVL3_1B.export_flags:
        assert flag in call.argv
    extension = (tmp_path / "out" / INTERNVL3_FILE).absolute()
    assert f"{EXTENSION_FLAG}={extension}" in call.argv
    assert extension.read_text(encoding="utf-8") == INTERNVL3_SOURCE
    assert f"{models.TEMPLATE_FLAG}={(model / TEMPLATE_FILE).absolute()}" in call.argv
    vision = exported.vision
    assert vision is not None
    assert (vision["image_tensor_height"], vision["image_tensor_width"]) == (448, 448)
    assert (vision["encoder_output_rows"], vision["adapter_output_rows"]) == (256, 256)


def _refused(tmp_path: Path) -> str:
    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.check.outcome is Outcome.FAILED
    artifact = Path(exported.check.observed["artifact"])
    assert artifact.with_name(artifact.name + REFUSED_SUFFIX).exists()
    return exported.check.detail


def test_a_bundle_that_sizes_a_picture_otherwise_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = _fast_vlm(width=512)
    assert "sets fast_vlm image_tensor_width 512" in _refused(tmp_path)


def test_an_encoder_that_gives_the_unshuffled_rows_is_refused(tmp_path, vision_bundle):
    vision_bundle.repack_graphs = _graphs(encoder_rows=1024)
    assert "gives 1024 rows and an adapter that takes 256" in _refused(tmp_path)


def test_its_text_rows_export_through_the_extension_with_the_packaged_template(
    tmp_path, vision_bundle
):
    vision_bundle.repack_toml = FAKE_TOML
    vision_bundle.repack_graphs = {}
    vision_bundle.metadata_extra = ""
    vision_bundle.chat_template = CHECKPOINT_TEMPLATE
    vision_bundle.special_tokens = {"eos_token": "<|im_end|>"}
    request = _export_request(tmp_path, IVL)
    assert request.env is envs.EXPORT and request.picture is None
    module = (tmp_path / "out" / INTERNVL3_FILE).absolute()
    assert request.extension_to_write == (module, INTERNVL3_SOURCE)
    assert f"{EXTENSION_FLAG}={module}" in request.extra_flags
    packaged = models.packaged_template(models.INTERNVL3_TEMPLATE_FILE)
    assert f"{models.TEMPLATE_FLAG}={packaged}" in request.argv("dynamic_wi8_afp32")


def test_the_exporter_writes_the_template_as_it_is():
    assert export.as_exporter_writes(INTERNVL3_TEMPLATE) == INTERNVL3_TEMPLATE


def test_its_pictures_are_measured_with_its_spec_in_the_reference():
    from litetune.evaluate import HuggingFaceBackend

    picture = ({"path": "p.jpg", "sha256": "0" * 64},)
    backend = HuggingFaceBackend(model=IVL, images=picture, template="t", vision_tokens=256)
    spec = backend._spec_inputs(["q"])
    assert spec["auto_model"] == "AutoModelForImageTextToText"
    assert spec["picture"] == dict(INTERNVL3_1B.script)


def test_llm_images_names_eight_picture_models():
    assert llm_images.PICTURE_SPECS[-1] is INTERNVL3_1B
    assert len(llm_images.PICTURE_SPECS) == 8
