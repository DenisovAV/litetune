"""The number types a bundle's weights are stored in, section by section, and whether its vision and
audio encoders hold the precision its recipe names.

litert-torch 0.11.1 quantizes the encoders by recipes of their own, `dynamic_wi8_afp32` unless
`--vision_encoder_quantization_recipe` and `--audio_encoder_quantization_recipe` say otherwise
(`generative/export_hf/core/exportable_module_config.py:254-255`), whatever
`--quantization_recipe` asks for the language model. So `convert` names both for a float recipe
(`flags_for`), and after the export reads the types back: an fp32 or fp16 bundle whose encoders
hold another type is refused (`judge`). An int8 or int4 recipe keeps the exporter's int8 encoders.

A weight is a constant of two or more dimensions an operator reads, directly or through a
DEQUANTIZE, and its type is the one it is stored in; a bias or a scalar is not one. litetune's
fp16 recipe casts fully connected and embedding weights alone
(`recipes/weight_only_wf16_afp32.json`), so the other operators' weights stay FLOAT32 in it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litetune import envs
from litetune.recipes import NO_QUANTIZATION, resolve, toolchain_argument

SCRIPT_NAME = "litetune_tower_types.py"
TIMEOUT_S = 300

# The exporter's keyword for each encoder's own recipe, by the one that exports the encoder.
RECIPE_KEYS: dict[str, str] = {
    "export_vision_encoder": "vision_encoder_quantization_recipe",
    "export_audio_encoder": "audio_encoder_quantization_recipe",
}
# The sections each of those recipes quantizes (`export_lib.py:1357`, `:1457`), `tf_lite_` dropped.
SECTIONS: dict[str, tuple[str, ...]] = {
    "vision_encoder_quantization_recipe": ("vision_encoder", "vision_adapter"),
    "audio_encoder_quantization_recipe": ("audio_encoder_hw", "audio_adapter"),
}
# The type a float recipe stores fully connected and embedding weights in.
FLOAT_RECIPES: dict[str, str] = {
    NO_QUANTIZATION: "FLOAT32",
    "weight_only_wf16_afp32": "FLOAT16",
}
CAST_OPS = ("FULLY_CONNECTED", "EMBEDDING_LOOKUP")


def flags_for(recipe: str, encoders: Collection[str], given: Collection[str]) -> list[str]:
    """The exporter flags that give each exported encoder the recipe's own precision: none for a
    recipe that is not float, nor for an encoder whose recipe the caller set (`given`)."""
    if resolve(recipe) not in FLOAT_RECIPES:
        return []
    return [
        f"--{key}={toolchain_argument(recipe)}"
        for encoder, key in RECIPE_KEYS.items()
        if encoder in encoders and key not in given
    ]


@dataclass(frozen=True)
class WeightTypes:
    """Each section's weights by operator and stored type, and the verdict on the encoders."""

    passed: bool
    detail: str
    # {section: {operator: {type: weights}}}; None where the bundle could not be read.
    sections: dict[str, dict[str, dict[str, int]]] | None = field(default=None)

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "detail": self.detail, "sections": self.sections}


def _named(keys: Collection[str]) -> str:
    """The encoders of these recipe keywords: "vision and audio encoder"."""
    return " and ".join(key.split("_", 1)[0] for key in keys) + " encoder"


def judge(
    sections: dict[str, dict[str, dict[str, int]]], recipe: str, encoders: Mapping[str, bool]
) -> WeightTypes:
    """The verdict on `SCRIPT`'s reading. `encoders` names each encoder recipe keyword of this
    export, and whether litetune set it: one the caller set is recorded and not judged."""
    want = FLOAT_RECIPES.get(resolve(recipe))
    judged = [key for key, ours in encoders.items() if ours]
    given = [key for key, ours in encoders.items() if not ours]
    asked = [f"{_named(given)}: the recipe is the caller's own --flag, not checked"] * bool(given)
    if want is None:
        exported = [f"{_named(judged)}: the exporter's own recipe, not checked"] * bool(judged)
        return WeightTypes(True, "; ".join(exported + asked), sections)
    for key in judged:
        held = [s for s in SECTIONS[key] if sections.get(s)]
        if not held:
            return WeightTypes(
                False, f"no weight was found in {' or '.join(SECTIONS[key])}", sections
            )
        for section in held:
            wrong = [
                f"{n} {op} {stored} where {recipe} stores {wanted}"
                for op, types in sections[section].items()
                for wanted in [want if op in CAST_OPS else "FLOAT32"]
                for stored, n in types.items()
                if stored != wanted
            ]
            if wrong:
                return WeightTypes(False, f"{section} holds {'; '.join(wrong)}", sections)
    checked = [f"{_named(judged)}: {recipe}'s own types, checked"] * bool(judged)
    return WeightTypes(True, "; ".join(checked + asked), sections)


def read(
    env: envs.StageEnv,
    artifact: Path,
    recipe: str,
    encoders: Mapping[str, bool],
    *,
    timeout: int = TIMEOUT_S,
    environ: dict[str, str] | None = None,
) -> WeightTypes:
    """Run `SCRIPT` on `artifact` in the export environment, beside it, and judge its reading."""
    work: Path | None = None
    try:
        work = Path(tempfile.mkdtemp(prefix=f".{artifact.stem}-types-", dir=artifact.parent))
        script, result = work / SCRIPT_NAME, work / "result.json"
        script.write_text(SCRIPT, encoding="utf-8")
        proc = env.run(
            ["python", str(script), str(artifact.absolute()), str(result)],
            timeout=timeout,
            env=environ,
        )
        if proc.returncode != 0 or not result.is_file():
            tail = (proc.stderr or "").strip().splitlines()
            return WeightTypes(
                False,
                f"the weight types could not be read (exit {proc.returncode}): "
                f"{envs.masked_tail(tail[-1], 2000) if tail else 'no stderr'}",
            )
        report = json.loads(result.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("sections"), dict):
            raise ValueError("no sections in it")
        return judge(report["sections"], recipe, encoders)
    except subprocess.TimeoutExpired:
        return WeightTypes(False, f"the weight types could not be read within {timeout} s")
    except envs.UNREADABLE_REPORT as exc:
        return WeightTypes(False, f"the weight types could not be read: {exc}")
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


SCRIPT = r'''
"""argv: bundle result.json. The stored types of every TFLite section's weights, by operator;
see litetune/tower_types.py."""
import json
import mmap
import sys
from pathlib import Path

# Shapes, axes and masks: constants, not weights.
NOT_WEIGHTS = ("INT32", "INT64", "BOOL", "STRING")


def main(path, result_path):
    from ai_edge_litert import schema_py_generated as schema
    from litert_quantizer.utils import litertlm_utils

    ops = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
    types = {v: k for k, v in vars(schema.TensorType).items() if isinstance(v, int)}
    bundle = litertlm_utils.LiteRTLMFile(path)
    out = {}
    with open(path, "rb") as handle, mmap.mmap(
        handle.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        for index, section in enumerate(bundle.sections):
            begin = int(section.beginOffset)
            if bytes(data[begin + 4:begin + 8]) != b"TFL3":
                continue
            kind = str(bundle.get_model_type(index) or f"section {index}")
            counts = out.setdefault(kind.lower().removeprefix("tf_lite_"), {})
            model = schema.Model.GetRootAs(data, begin)
            codes = []
            for i in range(model.OperatorCodesLength()):
                code = model.OperatorCodes(i)
                number = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
                codes.append(ops.get(number, str(number)))

            def where(tensor):
                """What holds a constant's bytes, or None: a buffer of the graph, or one of the
                bundle's own weight sections (`--externalize_weights`)."""
                if tensor.ExternalBuffer():
                    return "external", tensor.ExternalBuffer()
                buffer = model.Buffers(tensor.Buffer())
                held = buffer.DataLength() > 0 or buffer.Offset() > 1
                return ("buffer", tensor.Buffer()) if held else None

            seen = set()
            for g in range(model.SubgraphsLength()):
                graph = model.Subgraphs(g)
                operators = [graph.Operators(i) for i in range(graph.OperatorsLength())]
                stored = {
                    op.Outputs(0): op.Inputs(0)
                    for op in operators if codes[op.OpcodeIndex()] == "DEQUANTIZE"
                }
                for op in operators:
                    name = codes[op.OpcodeIndex()]
                    if name == "DEQUANTIZE":
                        continue
                    for i in range(op.InputsLength()):
                        at = op.Inputs(i)
                        if at < 0:
                            continue
                        tensor = graph.Tensors(stored.get(at, at))
                        kind_of = types.get(tensor.Type(), str(tensor.Type()))
                        size = 1
                        for d in range(tensor.ShapeLength()):
                            size *= tensor.Shape(d)
                        at = where(tensor)
                        if (
                            kind_of in NOT_WEIGHTS or tensor.ShapeLength() < 2 or size < 2
                            or at is None or (name, at) in seen
                        ):
                            continue
                        seen.add((name, at))
                        held = counts.setdefault(name, {})
                        held[kind_of] = held.get(kind_of, 0) + 1
            model = graph = operators = op = tensor = code = None  # no view outlives the map
    Path(result_path).write_text(json.dumps({"sections": out}), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
'''
