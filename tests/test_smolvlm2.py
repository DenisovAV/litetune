"""HuggingFaceTB/SmolVLM2-500M-Video-Instruct: its rule, its template, its picture spec, and
the paths that read them.

The checkpoint's template is the fixture `smolvlm2-500m-4cde9d2.chat_template.jinja`
(`fixtures/README.md`); its bundles carry `models.SMOLVLM2_TEMPLATE_FILE`, that template
with an image part written for LiteRT-LM's FastVLM processor. `convert` runs on
`test_export`'s `FakeToolchain`, whose repack reads the fake bundle's LlmMetadata and its
vision graphs' shapes. Nothing is fetched.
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
from test_template_checks import _compose, _fixture, _minijinja, _render
from test_tune import FakeTrainer, check_named

from litetune import envs, export, llm_images, models
from litetune.checks import Outcome
from litetune.export import EXTENSION_FLAG, REFUSED_SUFFIX, ExportRequest, run_export
from litetune.fast_vlm_export import SMOLVLM2_FILE, SMOLVLM2_SOURCE
from litetune.llm_images import (
    PROCESSOR_FILES,
    RECORD_KEY,
    SMOLVLM2_500M,
    SMOLVLM2_TEMPLATE,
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

SMOL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
CHECKPOINT_TEMPLATE = _fixture("smolvlm2-500m-4cde9d2.chat_template.jinja")
SNAPSHOT = "/hf/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/" + "0" * 40
TEMPLATE_IMAGE = SMOLVLM2_500M.script["template_image"]


def _script_functions(*names: str) -> dict[str, Any]:
    """The training script's own functions `names`, and its `RunRefused`, run here: they
    live in `tune._TRAIN_SCRIPT`, not in `litetune.tune`."""
    import ast

    from litetune import tune

    tree = ast.parse(tune._TRAIN_SCRIPT)
    wanted = {"RunRefused", *names}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)]
    module = ast.Module(body=[n for n in body if n.name in wanted], type_ignores=[])
    namespace: dict[str, Any] = {}
    exec(compile(module, "train_script", "exec"), namespace)
    assert wanted <= set(namespace)
    return namespace


def _picture_turn(text: str = "q") -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [SMOL, SMOL.lower(), SNAPSHOT])
def test_the_checkpoint_is_claimed_by_its_own_rule(model):
    assert identify(model).family == "smolvlm2"


@pytest.mark.parametrize(
    "model",
    [
        "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        "HuggingFaceTB/SmolVLM-500M-Instruct",
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct-Extra",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
    ],
)
def test_its_siblings_are_not_claimed(model):
    rules = identify(model)
    assert rules is None or rules.family != "smolvlm2", model


def test_a_tuned_checkpoint_is_claimed_through_its_record(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": SMOL}), encoding="utf-8")
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "smolvlm", "architectures": ["SmolVLMForConditionalGeneration"]}),
        encoding="utf-8",
    )
    assert identify(str(checkpoint)).family == "smolvlm2"


def test_the_rule_loads_and_scopes_as_a_vision_language_model():
    rules = identify(SMOL)
    assert rules.auto_model == "AutoModelForImageTextToText"
    assert rules.lora_container == "text_model"
    assert "36 modules in the vision tower beside 224" in rules.lora_container_reason
    assert rules.export_extension == (SMOLVLM2_FILE, SMOLVLM2_SOURCE)
    assert "AutoModelForImageTextToText" in rules.export_extension_reason


def test_the_bundle_carries_the_packaged_template():
    plan = plan_export(SMOL, (), ("dynamic_wi8_afp32",))
    assert plan.usable
    packaged = models.packaged_template(models.SMOLVLM2_TEMPLATE_FILE)
    # And the cache every SmolVLM2 bundle is built for (`_SMOLVLM2_CACHE_REASON`).
    assert plan.added == (f"{models.TEMPLATE_FLAG}={packaged}", "--cache_length=8192")
    assert Path(packaged).read_bytes().decode("utf-8") == SMOLVLM2_TEMPLATE


def test_its_text_rows_record_no_tool_path_and_say_why():
    renders, why = renders_declarations_for(SMOL)
    assert renders is False
    assert "never read `tools`" in why
    wire = models.wire_format_for(SMOL)
    assert wire.name is None and wire.reason.endswith(why)


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------


def test_the_fixture_is_the_checkpoints_template():
    digest = hashlib.sha256(CHECKPOINT_TEMPLATE.encode("utf-8")).hexdigest()
    assert digest == "af80b984f1e7c2dff1bb2dc3ecbf83fe385ab1cf84118b810e4bf64e73b414b8"
    assert SMOLVLM2_500M.template_revision == "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def test_the_packaged_template_is_the_checkpoints_with_its_image_part_alone_edited():
    assert CHECKPOINT_TEMPLATE.count("{{ '<image>' }}") == 1
    edited = CHECKPOINT_TEMPLATE.replace("{{ '<image>' }}", "{{ '" + TEMPLATE_IMAGE + "' }}")
    assert SMOLVLM2_TEMPLATE == edited
    digest = hashlib.sha256(SMOLVLM2_TEMPLATE.encode("utf-8")).hexdigest()
    assert digest == SMOLVLM2_500M.template_sha256
    assert "<image_soft_token>" in TEMPLATE_IMAGE


def test_the_template_renders_single_turns_as_the_checkpoints_through_transformers(tmp_path):
    """What `_SMOLVLM2_TEMPLATE_REASON` says: a text turn renders as the checkpoint's own,
    every single-turn case; `capitalize` is what the renderer does not vouch for."""
    # No BOS is declared: the bundle carries no start token, and the template prints it
    # (`fast_vlm_export`).
    special = {"eos_token": "<end_of_utterance>"}
    renders = _compose(tmp_path, CHECKPOINT_TEMPLATE, SMOLVLM2_TEMPLATE, special=special)
    differences = single_turn_differences(renders["reference"], renders["candidates"]["canonical"])
    assert differences == [], differences[:3]


@pytest.mark.parametrize(
    ("messages", "gen", "expected"),
    [
        (
            [{"role": "user", "content": "hi"}],
            True,
            "<|im_start|>User: hi<end_of_utterance>\nAssistant:",
        ),
        (
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
            False,
            "<|im_start|>User: hi<end_of_utterance>\nAssistant: yo<end_of_utterance>\n",
        ),
        (
            _picture_turn(),
            True,
            "<|im_start|>User:" + TEMPLATE_IMAGE + "q<end_of_utterance>\nAssistant:",
        ),
    ],
)
def test_the_runtime_renders_the_template_as_transformers_does(messages, gen, expected):
    """MiniJinja, as LiteRT-LM hands the turn over, and the renderer that stands for
    transformers' Jinja2 give the same text."""
    assert _render(SMOLVLM2_TEMPLATE, messages, gen)["text"] == expected
    assert _minijinja(SMOLVLM2_TEMPLATE, messages, gen) == {"text": expected}


def test_a_picture_reaches_the_processor_as_the_checkpoints_template_writes_it():
    """`tune` and the reference hand the processor the bundle template's rendering with
    `template_image` replaced by `<image>`: the checkpoint's own rendering of the turn."""
    processor_text = _script_functions("processor_text")["processor_text"]
    ours = _render(SMOLVLM2_TEMPLATE, _picture_turn(), True)["text"]
    theirs = _render(CHECKPOINT_TEMPLATE, _picture_turn(), True)["text"]
    assert processor_text(ours, SMOLVLM2_500M.script) == theirs


@pytest.mark.parametrize("template", [CHECKPOINT_TEMPLATE, SMOLVLM2_TEMPLATE])
def test_neither_template_reads_tools(template):
    """What `_SMOLVLM2_NO_TOOL_PATH_REASON` says."""
    for messages, gen in (
        ([{"role": "user", "content": "q"}], True),
        ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], False),
    ):
        plain = _render(template, messages, gen)["text"]
        assert _render(template, messages, gen, tools=list(TOOLS))["text"] == plain
    assert "tool" not in template


def test_the_answer_follows_a_space_after_the_generation_prompt():
    """`answer_prefix`: what `tune`'s probe of the template finds, through transformers'
    renderer."""

    class Tok:
        def apply_chat_template(self, messages, chat_template, tokenize, add_generation_prompt):
            return _render(chat_template, messages, add_generation_prompt)["text"]

    script = _script_functions("picture_answer_prefix")
    prefix = script["picture_answer_prefix"]
    assert prefix(Tok(), SMOLVLM2_TEMPLATE, " ") == " "
    assert prefix(Tok(), SMOLVLM2_TEMPLATE, "") == ""
    with pytest.raises(script["RunRefused"], match="does not write"):
        prefix(Tok(), SMOLVLM2_TEMPLATE, "  ")


def test_a_rendering_without_the_image_part_once_is_refused():
    script = _script_functions("processor_text")
    with pytest.raises(script["RunRefused"], match="2 times"):
        script["processor_text"](TEMPLATE_IMAGE * 2, SMOLVLM2_500M.script)
    # A rendering with no image part would hand the processor a picture and no place for it.
    with pytest.raises(script["RunRefused"], match="0 times"):
        script["processor_text"]("User: q", SMOLVLM2_500M.script)
    assert script["processor_text"]("plain", {}) == "plain"


# ---------------------------------------------------------------------------
# The picture spec
# ---------------------------------------------------------------------------


def test_the_spec_is_found_by_id_and_through_a_record(tmp_path):
    assert picture_spec_for(SMOL) is SMOLVLM2_500M
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "litetune.json").write_text(json.dumps({"base_model": SMOL}), encoding="utf-8")
    assert checkpoint_spec(str(checkpoint)) is SMOLVLM2_500M
    assert picture_spec_for("someorg/SmolVLM2-500M-Video-Instruct") is None


def test_the_spec_is_what_the_bundle_and_the_processor_give():
    spec = SMOLVLM2_500M
    assert (spec.vision_tokens, spec.picture_tokens) == (64, 67)
    assert spec.bundle_model_type == "fast_vlm" and not spec.bundle_markers
    assert spec.bundle_image_fields == {"image_tensor_height": 512, "image_tensor_width": 512}
    assert spec.encoder_rows == 64
    assert spec.script["processor_settings"] == {"do_image_splitting": False, "do_resize": False}
    assert spec.script["picture_size"] == [512, 512]
    assert spec.script["vision_module"] == "vision_model"
    assert spec.vision_extension == SMOLVLM2_SOURCE
    assert spec.vision_extension_file == SMOLVLM2_FILE
    # The markers the processor writes around the soft tokens, which the template writes too.
    assert TEMPLATE_IMAGE == (spec.start_of_image + "<image_soft_token>" + spec.end_of_image)


def test_the_extension_types_the_bundle_and_clears_the_start_token():
    compile(SMOLVLM2_SOURCE, SMOLVLM2_FILE, "exec")
    assert "IMAGE_SIZE = 512" in SMOLVLM2_SOURCE
    assert 'ClearField("start_token")' in SMOLVLM2_SOURCE
    assert "pixel_shuffle" in SMOLVLM2_SOURCE
    assert 'model_types = ("smolvlm",)' in SMOLVLM2_SOURCE


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


class _Counter:
    def describe(self):
        return {"counter": "fake"}

    def count(self, texts):
        return [1 for _ in texts]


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
        base_model=SMOL,
        images=FakeImageInspector(),
        tokens=_Counter(),
    )
    result = prepare(request)
    assert result.outcome is not Outcome.FAILED and result.images is not None
    lengths = llm_image_lengths(SMOLVLM2_500M)
    assert "its text plus 67 tokens" in lengths
    assert "(64 soft tokens and the three markers around them)" in lengths
    assert lengths in result.limitations and LLM_IMAGE_LENGTHS not in result.limitations
    read = llm_images_read(SMOLVLM2_500M)
    assert SMOL in read and "0.13.0 and earlier" in read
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


def _split(tmp_path: Path, pictures: bool = True) -> Path:
    split = tmp_path / "split"
    images = split / "images"
    images.mkdir(parents=True)
    lines = []
    for i in range(8):
        row: dict[str, Any] = {"prompt": "which", "completion": "healthy", "source_line": i + 1}
        if pictures:
            data = f"picture {i}".encode()
            sha = hashlib.sha256(data).hexdigest()
            (images / f"{sha}.jpg").write_bytes(data)
            row |= {"image": f"images/{sha}.jpg", "image_sha256": sha}
        lines.append(json.dumps(row))
    (split / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split / "train.jsonl"


def test_a_split_with_pictures_trains_with_the_packaged_template(trainer, tmp_path):
    request = TuneRequest(
        model=SMOL, data=_split(tmp_path), output_dir=tmp_path / "tuned", method="lora"
    )
    result = run_tune(request)
    assert check_named(result, IMAGES_CHECK).outcome is Outcome.PASSED
    assert result.request.env is envs.TRAIN_VISION
    (config,) = trainer.configs
    images = config["images"]
    assert images["template_repo"] == SMOL
    assert images["template_text"] == SMOLVLM2_TEMPLATE
    assert images["template_sha256"] == SMOLVLM2_500M.template_sha256
    assert images["vision_tokens"] == 64
    assert images["template_image"] == TEMPLATE_IMAGE and images["answer_prefix"] == " "
    assert config["auto_model"] == "AutoModelForImageTextToText"
    assert config["lora_container"] == "text_model"


def test_a_text_split_loads_with_the_rules_class_too(trainer, tmp_path):
    request = TuneRequest(
        model=SMOL,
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


def _fast_vlm(height: int = 512, width: int = 512) -> str:
    fields = {"image_tensor_height": height, "image_tensor_width": width}
    return "llm_model_type: " + json.dumps({"fast_vlm": fields}) + "\n"


def _graphs(encoder_rows: int = 64, adapter_rows: int = 64) -> dict[str, dict]:
    return {
        "vision_encoder.tflite": {
            "inputs": {"images": [1, 512, 512, 3]},
            "outputs": {"features": [1, encoder_rows, 12288]},
        },
        "vision_adapter.tflite": {
            "inputs": {"soft_tokens": [1, adapter_rows, 12288]},
            "outputs": {"mm_embedding": [1, adapter_rows, 960]},
        },
    }


def _checkpoint(tmp_path: Path) -> Path:
    model = tmp_path / "tuned" / "model"
    model.mkdir(parents=True)
    for name in PROCESSOR_FILES:
        text = json.dumps({"name": name}) if name == "tokenizer_config.json" else name
        (model / name).write_text(text, encoding="utf-8")
    (model / TEMPLATE_FILE).write_bytes(SMOLVLM2_TEMPLATE.encode())
    (model / "config.json").write_text("{}", encoding="utf-8")
    record = {
        "vision_tokens": 64,
        "template_sha256": SMOLVLM2_500M.template_sha256,
        "processor_sha256": processor_digests(model),
        "frozen": {
            "checked": 3,
            "per_prefix": {p: 1 for p in SMOLVLM2_500M.frozen_prefixes},
            "changed": [],
            "missing": [],
        },
    }
    sidecar = {"base_model": SMOL, "prompt_mode": "runtime_rendered", RECORD_KEY: record}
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
    assert request.env is envs.EXPORT_VISION and request.picture is SMOLVLM2_500M
    (exported,) = run_export(request).exports
    assert exported.ok, exported.check.detail
    (call,) = vision_bundle.exports
    for flag in SMOLVLM2_500M.export_flags:
        assert flag in call.argv
    extension = (tmp_path / "out" / SMOLVLM2_FILE).absolute()
    assert f"{EXTENSION_FLAG}={extension}" in call.argv
    assert extension.read_text(encoding="utf-8") == SMOLVLM2_SOURCE
    assert f"{models.TEMPLATE_FLAG}={(model / TEMPLATE_FILE).absolute()}" in call.argv
    assert sum(a.startswith(models.TEMPLATE_FLAG) for a in call.argv) == 1
    vision = exported.vision
    assert vision is not None
    assert (vision["image_tensor_height"], vision["image_tensor_width"]) == (512, 512)
    assert (vision["encoder_output_rows"], vision["adapter_output_rows"]) == (64, 64)


def _refused(tmp_path: Path) -> str:
    (exported,) = run_export(_export_request(tmp_path, _checkpoint(tmp_path))).exports
    assert exported.check.outcome is Outcome.FAILED
    artifact = Path(exported.check.observed["artifact"])
    assert artifact.with_name(artifact.name + REFUSED_SUFFIX).exists()
    return exported.check.detail


def test_a_bundle_that_sizes_a_picture_otherwise_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = _fast_vlm(width=384)
    assert "sets fast_vlm image_tensor_width 384" in _refused(tmp_path)


def test_a_bundle_typed_otherwise_is_refused(tmp_path, vision_bundle):
    vision_bundle.metadata_extra = "llm_model_type: " + json.dumps({"gemma4": {}}) + "\n"
    assert "sets fast_vlm image_tensor_height None" in _refused(tmp_path)


def test_an_encoder_that_gives_the_unshuffled_rows_is_refused(tmp_path, vision_bundle):
    """The community file's encoder: 1,024 rows, the shuffle left to the adapter (#3246)."""
    vision_bundle.repack_graphs = _graphs(encoder_rows=1024)
    assert "gives 1024 rows and an adapter that takes 64" in _refused(tmp_path)


def test_its_text_rows_export_through_the_extension_with_the_packaged_template(
    tmp_path, vision_bundle
):
    vision_bundle.repack_toml = FAKE_TOML
    vision_bundle.repack_graphs = {}
    vision_bundle.metadata_extra = ""
    vision_bundle.chat_template = CHECKPOINT_TEMPLATE
    vision_bundle.special_tokens = {"bos_token": "<|im_start|>", "eos_token": "<end_of_utterance>"}
    request = _export_request(tmp_path, SMOL)
    assert request.env is envs.EXPORT and request.picture is None
    module = (tmp_path / "out" / SMOLVLM2_FILE).absolute()
    assert request.extension_to_write == (module, SMOLVLM2_SOURCE)
    assert f"{EXTENSION_FLAG}={module}" in request.extra_flags
    packaged = models.packaged_template(models.SMOLVLM2_TEMPLATE_FILE)
    assert f"{models.TEMPLATE_FLAG}={packaged}" in request.argv("dynamic_wi8_afp32")


def test_the_exporter_writes_the_template_as_it_is():
    assert export.as_exporter_writes(SMOLVLM2_TEMPLATE) == SMOLVLM2_TEMPLATE


def test_its_pictures_are_measured_with_its_spec_in_the_reference():
    from litetune.evaluate import HuggingFaceBackend

    picture = ({"path": "p.jpg", "sha256": "0" * 64},)
    backend = HuggingFaceBackend(model=SMOL, images=picture, template="t", vision_tokens=64)
    spec = backend._spec_inputs(["q"])
    assert spec["auto_model"] == "AutoModelForImageTextToText"
    assert spec["picture"] == dict(SMOLVLM2_500M.script)


def test_llm_images_names_its_picture_spec():
    assert SMOLVLM2_500M in llm_images.PICTURE_SPECS


def test_a_generation_ending_in_the_end_of_utterance_is_scored_without_it():
    """SmolVLM2's template closes a turn with `<end_of_utterance>` and its generation config
    stops at it: scoring trims it as the end of the answer, as every family's close is."""
    from litetune.metrics import terminators_of, trim_terminator

    with terminators_of("smolvlm2"):
        assert trim_terminator("bean_rust<end_of_utterance>") == "bean_rust"
    assert "<end_of_utterance>" in SMOLVLM2_TEMPLATE


def test_a_qwen_generation_is_scored_as_before_the_end_of_utterance():
    # `<end_of_utterance>` ends SmolVLM2's answers only: a Qwen target that ends with it,
    # or a Qwen generation that emits it, is scored as on main.
    from litetune.liveness import ends_with_terminator
    from litetune.metrics import (
        active_terminators,
        reproduces_target,
        terminators_of,
        trim_terminator,
    )

    for family in (None, "qwen-3"):
        with terminators_of(family):
            assert "<end_of_utterance>" not in active_terminators()
            assert trim_terminator("yes<end_of_utterance><|im_end|>") == "yes<end_of_utterance>"
            assert not reproduces_target("yes", "yes<end_of_utterance>")
            assert not ends_with_terminator("yes<end_of_utterance>")
    with terminators_of("smolvlm2"):
        assert reproduces_target("yes", "yes<end_of_utterance>")
        assert ends_with_terminator("yes<end_of_utterance>")
    assert "<end_of_utterance>" not in active_terminators()


def test_verify_scores_the_end_of_utterance_for_a_smolvlm2_reference_only(tmp_path):
    from litetune.verify import _scored_family

    assert _scored_family("HuggingFaceTB/SmolVLM2-500M-Video-Instruct") == "smolvlm2"
    assert _scored_family("Qwen/Qwen3-0.6B") == "qwen-3"
    assert _scored_family(str(tmp_path / "nothing-here")) is None


def test_a_picture_split_does_not_train_from_a_checkpoint_of_its_own(trainer, tmp_path):
    # Its record would name the first checkpoint's path as the base, and every stage after
    # `tune` reads a picture checkpoint's model through one record only: refused before
    # training, naming the base to train from.
    request = TuneRequest(
        model=str(_checkpoint(tmp_path)),
        data=_split(tmp_path),
        output_dir=tmp_path / "again",
        method="lora",
    )
    result = run_tune(request)
    check = check_named(result, IMAGES_CHECK)
    assert check.outcome is Outcome.FAILED
    assert f"is a checkpoint trained from {SMOL}" in check.detail
    assert f"train again from --model {SMOL}" in check.detail
    assert trainer.configs == []


def test_a_picture_split_trains_from_the_base_named_in_any_case(trainer, tmp_path):
    request = TuneRequest(
        model=SMOL.lower(), data=_split(tmp_path), output_dir=tmp_path / "tuned", method="lora"
    )
    assert check_named(run_tune(request), IMAGES_CHECK).outcome is Outcome.PASSED


def test_an_extension_under_a_path_with_a_comma_is_refused_before_exporting(
    tmp_path, vision_bundle
):
    # litert-torch splits --extension_modules on commas: the module would not be found.
    model = _checkpoint(tmp_path)
    out = tmp_path / "a,b"
    request = ExportRequest(model=str(model), output_dir=out, recipes=("dynamic_wi8_afp32",))
    result = run_export(request)
    assert result.exports == [] and vision_bundle.exports == []
    assert result.not_attempted == ("dynamic_wi8_afp32",)
    (check,) = [c for c in result.checks.checks if c.name == "pictures"]
    assert check.outcome is Outcome.FAILED
    assert "modules separated by commas" in check.detail and "nothing was exported" in check.detail
    assert not (out / SMOLVLM2_FILE).exists()


def test_a_text_extension_under_a_path_with_a_comma_is_refused_too(tmp_path, vision_bundle):
    vision_bundle.repack_toml = FAKE_TOML
    request = ExportRequest(model=SMOL, output_dir=tmp_path / "a,b", recipes=("dynamic_wi8_afp32",))
    result = run_export(request)
    assert result.exports == [] and vision_bundle.exports == []
    (check,) = [c for c in result.checks.checks if c.name == "export extension"]
    assert check.outcome is Outcome.FAILED


def test_tune_and_prepare_read_smolvlm2s_turn_opening_for_it_only(tmp_path):
    # A split that opens its turns as SmolVLM2's template does is rendered for SmolVLM2, and
    # bare text for any other family: a Qwen split is decided and refused as on main.
    from litetune.prepare import PrepareError, _family_of, _refuse_mixed_prompt_modes
    from litetune.prompt_mode import PromptMode
    from litetune.tune import decide_prompt_mode

    opened = "<|im_start|>User: which?<end_of_utterance>\nAssistant:"
    assert _family_of(SMOL) == "smolvlm2" and _family_of("Qwen/Qwen3-0.6B") == "qwen-3"
    assert decide_prompt_mode([opened] * 4, None, family="smolvlm2").mode is PromptMode.PRERENDERED
    for family in (None, "qwen-3"):
        mode = decide_prompt_mode([opened] * 4, None, family=family).mode
        assert mode is PromptMode.RUNTIME_RENDERED

    class Row:
        def __init__(self, prompt: str, lineno: int) -> None:
            self.prompt, self.lineno = prompt, lineno

    rows = [Row(opened, 1), Row("which?", 2)]
    with pytest.raises(PrepareError, match="1 prompt"):
        _refuse_mixed_prompt_modes(tmp_path / "t.jsonl", rows, "smolvlm2")
    _refuse_mixed_prompt_modes(tmp_path / "t.jsonl", rows, "qwen-3")


def test_a_verify_run_scores_under_its_references_family(monkeypatch):
    from types import SimpleNamespace

    from litetune import metrics, verify

    monkeypatch.setattr(verify, "_verify_artifact", lambda *a: metrics.active_terminators())
    smol = verify._run_verify(SimpleNamespace(reference=SMOL))
    qwen = verify._run_verify(SimpleNamespace(reference="Qwen/Qwen3-0.6B"))
    assert "<end_of_utterance>" in smol and "<end_of_utterance>" not in qwen
    assert "<end_of_utterance>" not in metrics.active_terminators()
