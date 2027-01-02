"""`tower_types`: the vision and audio encoders of a bundle hold the precision its recipe names.

The exporter is `test_export`'s fake, which stores each encoder as litert-torch 0.11.1 does for the
flags it is given. `tower_types.SCRIPT` runs for real on a file of bytes, through fake
`ai_edge_litert` and `litert_quantizer` modules that give its graphs; the flatbuffer reading itself
was run on bundles of a small Gemma 4.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import buildable_here, mark_provisioned
from llm_image_fixtures import pin_template, write_checkpoint
from test_export import FakeToolchain
from test_llm_images_export import MULTIMODAL_TOML, _gemma4
from test_smolvlm2 import VISION_TOML as SMOLVLM2_TOML
from test_smolvlm2 import _checkpoint as smolvlm2_checkpoint
from test_smolvlm2 import _fast_vlm, _graphs

from litetune import envs, tower_types
from litetune.export import REFUSED_SUFFIX, ExportRequest, run_export
from litetune.recipes import toolchain_argument

VISION = "--vision_encoder_quantization_recipe"
AUDIO = "--audio_encoder_quantization_recipe"
BOTH = {
    "vision_encoder_quantization_recipe": True,
    "audio_encoder_quantization_recipe": True,
}


@pytest.fixture
def toolchain(monkeypatch, tmp_path) -> FakeToolchain:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    pin_template(monkeypatch)

    def provision(self, events=None, force: bool = False) -> Path:
        mark_provisioned(self)
        return self.path

    fake = FakeToolchain(repack_toml=MULTIMODAL_TOML, metadata_extra=_gemma4())
    monkeypatch.setattr(envs.StageEnv, "provision", provision)
    buildable_here(monkeypatch)
    monkeypatch.setattr(envs.StageEnv, "run", fake)
    return fake


def _export(tmp_path: Path, recipe: str, **kwargs):
    model = write_checkpoint(tmp_path / "pictures" / "model")
    result = run_export(
        ExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=(recipe,), **kwargs)
    )
    (export,) = result.exports
    return export


def _recipes(argv) -> dict[str, str]:
    return dict(a.split("=", 1) for a in argv if a.startswith((VISION, AUDIO)))


# ---------------------------------------------------------------------------
# The exporter's command line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["none", "fp32", "weight_only_wf16_afp32", "fp16"])
def test_a_float_recipe_is_the_encoders_recipe_too(tmp_path, toolchain, recipe):
    export = _export(tmp_path, recipe)
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    wanted = toolchain_argument(recipe)
    assert _recipes(call.argv) == {VISION: wanted, AUDIO: wanted}
    assert f"--quantization_recipe={wanted}" in call.argv
    stored = "FLOAT32" if recipe in ("none", "fp32") else "FLOAT16"
    types = export.as_dict()["weight_types"]
    assert types["passed"] is True
    for section in ("vision_encoder", "vision_adapter", "audio_encoder_hw", "audio_adapter"):
        assert list(types["sections"][section]["FULLY_CONNECTED"]) == [stored]
    assert "prefill_decode" in types["sections"]


def test_an_int8_recipe_leaves_the_encoders_to_the_exporter(tmp_path, toolchain):
    export = _export(tmp_path, "dynamic_wi8_afp32")
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    assert _recipes(call.argv) == {}
    sections = export.as_dict()["weight_types"]["sections"]
    assert sections["vision_encoder"]["FULLY_CONNECTED"] == {"INT8": 15}


def test_an_int8_bundle_whose_types_cannot_be_read_is_kept_and_says_so(tmp_path, toolchain):
    toolchain.types_returncode = 1
    export = _export(tmp_path, "dynamic_wi8_afp32")
    assert export.ok, export.check.detail
    types = export.as_dict()["weight_types"]
    assert types["passed"] is False and types["sections"] is None


@pytest.mark.parametrize("spelled", [VISION, "--vision-encoder-quantization-recipe"])
def test_a_callers_own_encoder_recipe_wins_and_is_recorded(tmp_path, toolchain, spelled):
    export = _export(tmp_path, "none", extra_flags=(f"{spelled}=dynamic_wi8_afp32",))
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    named = [a for a in call.argv if "vision" in a and "quantization" in a]
    assert named == [f"{spelled}=dynamic_wi8_afp32"]
    # The other encoder's is still litetune's, and still held to the recipe.
    assert f"{AUDIO}=none" in call.argv
    types = export.as_dict()["weight_types"]
    assert types["detail"] == (
        "audio encoder: none's own types, checked; "
        "vision encoder: the recipe is the caller's own --flag, not checked"
    )


@pytest.mark.parametrize("recipe", ["fp32", "fp16"])
def test_a_model_that_takes_pictures_alone_is_judged_on_its_vision_encoder(
    tmp_path, toolchain, recipe
):
    toolchain.repack_toml = SMOLVLM2_TOML
    toolchain.metadata_extra = _fast_vlm()
    toolchain.repack_graphs = _graphs()
    model = smolvlm2_checkpoint(tmp_path)
    (export,) = run_export(
        ExportRequest(model=str(model), output_dir=tmp_path / "out", recipes=(recipe,))
    ).exports
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    assert _recipes(call.argv) == {VISION: toolchain_argument(recipe)}
    types = export.as_dict()["weight_types"]
    assert types["detail"] == f"vision encoder: {recipe}'s own types, checked"
    assert set(types["sections"]) == {"prefill_decode", "vision_encoder", "vision_adapter"}


def test_only_an_exported_encoder_is_given_a_recipe():
    assert tower_types.flags_for("none", {"export_vision_encoder"}, ()) == [f"{VISION}=none"]
    assert tower_types.flags_for("none", (), ()) == []


def test_a_text_export_is_given_no_encoder_recipe_and_read_for_none(tmp_path, toolchain):
    toolchain.repack_toml = None
    toolchain.metadata_extra = ""
    request = ExportRequest(
        model="google/functiongemma-270m-it", output_dir=tmp_path / "out", recipes=("none",)
    )
    (export,) = run_export(request).exports
    assert export.ok, export.check.detail
    (call,) = toolchain.exports
    assert _recipes(call.argv) == {}
    assert "weight_types" not in export.as_dict()
    assert not any(str(c.argv[1]).endswith(tower_types.SCRIPT_NAME) for c in toolchain.calls)


# ---------------------------------------------------------------------------
# The bundle that is refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", ["none", "fp32", "weight_only_wf16_afp32", "fp16"])
def test_a_float_bundle_with_int8_encoders_is_refused_and_set_aside(tmp_path, toolchain, recipe):
    towers = {"FULLY_CONNECTED": {"INT8": 15}}
    toolchain.types_report = {"sections": {"vision_encoder": towers, "audio_encoder_hw": towers}}
    export = _export(tmp_path, recipe)
    assert not export.ok and export.artifact is None
    assert f"encoders are not {recipe}" in export.check.detail
    assert "15 FULLY_CONNECTED INT8" in export.check.detail
    assert export.as_dict()["weight_types"]["passed"] is False
    out = tmp_path / "out"
    assert not list(out.rglob("*.litertlm")) and list(out.rglob(f"*{REFUSED_SUFFIX}"))


def test_a_float_bundle_whose_types_cannot_be_read_is_refused(tmp_path, toolchain):
    toolchain.types_returncode = 1
    export = _export(tmp_path, "none")
    assert not export.ok
    assert "could not be read (exit 1): no such file" in export.check.detail


def _towers(**changed) -> dict:
    fc = {"FULLY_CONNECTED": {"FLOAT16": 2}}
    return {
        "vision_encoder": fc | {"BATCH_MATMUL": {"FLOAT32": 1}},
        "vision_adapter": fc,
        "audio_encoder_hw": fc | {"CONV_2D": {"FLOAT32": 1}},
        "audio_adapter": fc,
    } | changed


@pytest.mark.parametrize(
    ("changed", "passes"),
    [
        ({}, True),
        ({"vision_adapter": {}}, True),
        ({"vision_encoder": {}, "vision_adapter": {}}, False),
        ({"audio_adapter": {"FULLY_CONNECTED": {"FLOAT16": 1, "INT8": 1}}}, False),
        ({"audio_adapter": {"FULLY_CONNECTED": {"FLOAT32": 1}}}, False),
        ({"vision_adapter": {"FULLY_CONNECTED": {"INT8": 1}}}, False),
        ({"audio_encoder_hw": {"CONV_2D": {"INT8": 1}}}, False),
        ({"vision_encoder": {"EMBEDDING_LOOKUP": {"FLOAT32": 1}}}, False),
        ({"prefill_decode": {"FULLY_CONNECTED": {"INT8": 1}}}, True),
    ],
)
def test_an_fp16_encoder_casts_its_linears_and_holds_no_integer(changed, passes):
    held = tower_types.judge(_towers(**changed), "fp16", BOTH)
    assert held.passed is passes, held.detail


def test_a_refusal_names_every_wrong_operator_of_the_section():
    vision = {
        "CONV_2D": {"INT8": 1},
        "ADD": {"FLOAT32": 1},
        "FULLY_CONNECTED": {"INT8": 144, "FLOAT32": 2, "FLOAT16": 3},
    }
    held = tower_types.judge(_towers(vision_encoder=vision), "fp16", BOTH)
    assert not held.passed
    assert held.detail == (
        "vision_encoder holds 1 CONV_2D INT8 where fp16 stores FLOAT32; "
        "144 FULLY_CONNECTED INT8 where fp16 stores FLOAT16; "
        "2 FULLY_CONNECTED FLOAT32 where fp16 stores FLOAT16"
    )


def test_an_fp32_encoder_holds_no_fp16_weight():
    assert not tower_types.judge(_towers(), "fp32", BOTH).passed


def test_the_report_says_which_encoders_were_checked():
    ours = BOTH | {"vision_encoder_quantization_recipe": False}
    asked = "the recipe is the caller's own --flag, not checked"
    said = {
        ("fp16", True): "vision and audio encoder: fp16's own types, checked",
        ("fp16", False): "audio encoder: fp16's own types, checked; vision encoder: " + asked,
        ("int8", True): "vision and audio encoder: the exporter's own recipe, not checked",
        ("int8", False): "audio encoder: the exporter's own recipe, not checked; vision encoder: "
        + asked,
    }
    for (recipe, both), detail in said.items():
        held = tower_types.judge(_towers(), recipe, BOTH if both else ours)
        assert held.passed and held.detail == detail
    none_of_ours = {"vision_encoder_quantization_recipe": False}
    held = tower_types.judge(_towers(), "fp16", none_of_ours)
    assert held.passed and held.detail == "vision encoder: " + asked


def test_an_encoder_the_caller_set_is_not_judged_and_the_other_is():
    ours = BOTH | {"vision_encoder_quantization_recipe": False}
    int8 = {"FULLY_CONNECTED": {"INT8": 1}}
    assert tower_types.judge(_towers(vision_encoder=int8), "fp16", ours).passed
    assert not tower_types.judge(_towers(audio_adapter=int8), "fp16", ours).passed


# ---------------------------------------------------------------------------
# tower_types.SCRIPT, on graphs a fake schema gives
# ---------------------------------------------------------------------------

FAKE_SCHEMA = r"""
import json
import os

SECTIONS = json.loads(open(os.environ["FAKE_GRAPHS"], encoding="utf-8").read())


class BuiltinOperator:
    CONV_2D = 3
    DEQUANTIZE = 6
    FULLY_CONNECTED = 9
    BATCH_MATMUL = 126
    BROADCAST_TO = 130


class TensorType:
    FLOAT32 = 0
    FLOAT16 = 1
    INT32 = 2
    INT8 = 9


class _Code:
    # A code above 127 is only in BuiltinCode, and older files fill only the deprecated one.
    def __init__(self, n):
        self.n = n

    def BuiltinCode(self):
        return self.n if self.n > 127 else 0

    def DeprecatedBuiltinCode(self):
        return min(self.n, 127)


class _Tensor:
    def __init__(self, index, doc):
        self.index, self.doc = index, doc

    def Type(self):
        return getattr(TensorType, self.doc["type"])

    def Buffer(self):
        return self.doc.get("buffer", self.index)

    def ExternalBuffer(self):
        return self.doc.get("external", 0)

    def ShapeLength(self):
        return len(self.doc["shape"])

    def Shape(self, d):
        return self.doc["shape"][d]


class _Op:
    def __init__(self, doc):
        self.code, self.inputs, self.output = doc

    def OpcodeIndex(self):
        return self.code

    def InputsLength(self):
        return len(self.inputs)

    def Inputs(self, i):
        return self.inputs[i]

    def Outputs(self, i):
        return self.output


class _Buffer:
    def __init__(self, held):
        self.held = held

    def DataLength(self):
        return 4 if self.held == "inline" else 0

    def Offset(self):
        return 64 if self.held == "external" else 0


class Model:
    def __init__(self, doc):
        self.doc = doc

    @staticmethod
    def GetRootAs(data, begin):
        return Model(SECTIONS[begin // 16])

    def OperatorCodesLength(self):
        return len(self.doc["codes"])

    def OperatorCodes(self, i):
        return _Code(self.doc["codes"][i])

    def Buffers(self, i):
        return _Buffer(self.doc["buffers"].get(str(i)))

    def SubgraphsLength(self):
        return len(self.doc["graphs"])

    def Subgraphs(self, g):
        return _Graph(self.doc["graphs"][g])


class _Graph:
    def __init__(self, doc):
        self.doc = doc

    def Tensors(self, i):
        assert i >= 0  # -1 is an input left out
        return _Tensor(i, self.doc["tensors"][i])

    def OperatorsLength(self):
        return len(self.doc["ops"])

    def Operators(self, i):
        return _Op(self.doc["ops"][i])
"""

FAKE_LITERTLM = r"""
import json
import os
from types import SimpleNamespace

SECTIONS = json.loads(open(os.environ["FAKE_GRAPHS"], encoding="utf-8").read())


class LiteRTLMFile:
    def __init__(self, path):
        self.sections = [SimpleNamespace(beginOffset=16 * i) for i in range(len(SECTIONS))]

    def get_model_type(self, i):
        return SECTIONS[i]["name"]
"""


def _run_script(tmp_path: Path, sections: list[dict]) -> dict:
    for name, text in {
        "ai_edge_litert/__init__.py": "",
        "ai_edge_litert/schema_py_generated.py": FAKE_SCHEMA,
        "litert_quantizer/__init__.py": "",
        "litert_quantizer/utils/__init__.py": "",
        "litert_quantizer/utils/litertlm_utils.py": FAKE_LITERTLM,
    }.items():
        path = tmp_path / "fakes" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    script, graphs, bundle, out = (
        tmp_path / n for n in ("script.py", "graphs.json", "model.litertlm", "out.json")
    )
    script.write_text(tower_types.SCRIPT, encoding="utf-8")
    graphs.write_text(json.dumps(sections), encoding="utf-8")
    bundle.write_bytes(
        b"".join(b"\0" * 4 + (b"TFL3" if "graphs" in s else b"SP  ") + b"\0" * 8 for s in sections)
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(bundle), str(out)],
        env=os.environ | {"FAKE_GRAPHS": str(graphs), "PYTHONPATH": str(tmp_path / "fakes")},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(out.read_text(encoding="utf-8"))["sections"]


def _tensor(kind: str, *shape: int, **more) -> dict:
    return {"type": kind, "shape": list(shape)} | more


def test_the_script_counts_each_weight_by_its_operator_and_stored_type(tmp_path):
    vision = {
        "name": "tf_lite_vision_encoder",
        "codes": [9, 6, 3, 130],
        "buffers": {
            "1": "external",
            "4": "inline",
            "5": "external",
            "6": "inline",
            "8": "inline",
            "9": "inline",
        },
        "graphs": [
            {
                "tensors": [
                    _tensor("FLOAT32", 1, 8),  # an activation, which has no data
                    _tensor("FLOAT16", 8, 8),
                    _tensor("FLOAT32", 8, 8),  # tensor 1, dequantized
                    _tensor("FLOAT32", 1, 8),
                    _tensor("FLOAT32", 8),  # a bias
                    _tensor("INT8", 8, 8),
                    _tensor("FLOAT32", 4, 3, 3, 1),
                    _tensor("FLOAT32", 1, 8),
                    _tensor("INT32", 2, 2),
                    _tensor("FLOAT32", 1, 1),  # a scalar
                    _tensor("FLOAT16", 8, 8, buffer=1),  # tensor 1's own buffer, read again
                    _tensor("FLOAT32", 8, 8),  # tensor 10, dequantized
                ],
                "ops": [
                    [1, [1], 2],
                    [0, [0, 2, 4], 3],
                    [0, [3, 5, -1], 7],
                    [2, [7, 6, 4], 7],
                    [3, [6, 8], 7],
                    [2, [7, 9], 7],
                    [1, [10], 11],
                    [0, [7, 11], 7],
                ],
            }
        ],
    }
    tokenizer = {"name": None}
    assert _run_script(tmp_path, [tokenizer, vision]) == {
        "vision_encoder": {
            "FULLY_CONNECTED": {"FLOAT16": 1, "INT8": 1},
            "CONV_2D": {"FLOAT32": 1},
            "BROADCAST_TO": {"FLOAT32": 1},
        }
    }


def test_the_script_counts_weights_kept_in_the_bundles_own_sections(tmp_path):
    adapter = {
        "name": "tf_lite_vision_adapter",
        "codes": [9],
        "buffers": {},
        "graphs": [
            {
                "tensors": [
                    _tensor("FLOAT32", 1, 8),
                    _tensor("INT8", 8, 8, buffer=0, external=2147483648),
                    _tensor("INT8", 8, 8, buffer=0, external=2147483649),
                    _tensor("FLOAT32", 1, 8),
                ],
                "ops": [[0, [0, 1], 3], [0, [3, 2], 0], [0, [0, 1], 3]],
            }
        ],
    }
    assert _run_script(tmp_path, [adapter]) == {"vision_adapter": {"FULLY_CONNECTED": {"INT8": 2}}}
