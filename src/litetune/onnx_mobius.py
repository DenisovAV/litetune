"""Gemma 4 on `convert onnx`: Microsoft's mobius exporter in place of onnxruntime-genai's builder.

onnxruntime-genai 0.20.0's builder routes Gemma 4 to a class written for gemma-4-26B-A4B, text
only. mobius v0.2.0 (`envs.ONNX_MOBIUS`, commit `MOBIUS_COMMIT`) writes the folder
onnxruntime-genai 0.20.0 loads as `"type": "gemma4"`: `decoder/`, `embedding/`,
`vision_encoder/` and, for a checkpoint whose `config.json` has an `audio_config`,
`audio_encoder/`, each a `model.onnx` with its data, and the processors the runtime reads a
picture (`IMAGE_PROCESSOR`) and an audio clip (`AUDIO_PROCESSOR`) with. Gemma 4 E2B and E4B and
Nemotron 3.5 Bolt E2B and E4B, tuned on pictures and on audio clips and built that way, are
measured against their float checkpoints in MEASUREMENTS.md, *Gemma 4 and Nemotron 3.5 Bolt
tuned on pictures and audio clips*.

What this module adds to mobius' folder, each checked by reading it back:

- `genai_config.json` (`edit_genai_config`): a checkpoint that takes pictures alone gets
  `model.speech = {"config_filename": ""}`, without which onnxruntime-genai 0.20.0 refuses the
  folder ("speech.config_filename is set but speech.filename is missing": `config.h:363`,
  `models/model.cpp:1811-1822`); `search.max_length` becomes `MAX_LENGTH`.
- the chat template (`folder_template`): for a checkpoint `tune` trained on pictures or audio,
  the bundle template it trained with, its image part made bare. onnxruntime-genai 0.20.0's
  Gemma 4 processor writes `"\\n\\n"` on both sides of each picture's soft tokens
  (`gemma4_multimodal_processor.cpp:193-194`) and the bundle template renders an image part as
  `'\\n\\n<|image|>\\n\\n'`, so the bare part rebuilds the string `tune` trained on. An audio
  clip gets the same `"\\n\\n"` on both sides (`:219`), and the trained template's audio part is
  bare already: no template can take those away (`MobiusPath.runtime_wrap`).
- int8 and int4 (`QUANTIZE_SOURCE`): mobius writes float graphs only (it reads quantized
  checkpoints, not float ones: `_configs/_quantization.py`), so the decoder's MatMuls are
  quantized after the export by onnxruntime's `MatMulNBitsQuantizer` as the builder calls it:
  int4 is k_quant at 4 bits in blocks of 32 with the output projection at 8, int8 is 8 bits in
  blocks of 32. The embedding graph's token and per-layer tables become 8-bit
  `GatherBlockQuantized` in blocks of 32, written here (`gather_8bit`), and its one MatMul 8-bit
  MatMulNBits. The vision and audio towers stay float at every recipe.
- the graph names (`GRAPH_NAMES_SOURCE`): mobius names each graph `<--model>/<component>`
  (`integrations/transformers/_builder.py:687-691`), which for a checkpoint directory is its
  absolute path; the folder is published without it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Any, Final

from litetune import inputs
from litetune.llm_images import PictureSpec

# mobius v0.2.0's tag (git only: PyPI's mobius-onnx stops at 0.1.0, read 2026-12-24).
MOBIUS_COMMIT: Final = "fe7043a1356da535963822fda1a74f6e37046ba6"
GENAI_CONFIG: Final = "genai_config.json"
# What mobius writes `model.type` as for a checkpoint it reads with `--model <directory>`.
# With `--config` it writes `gemma4_text`, which onnxruntime-genai 0.20.0 takes for a text model
# and loads without its vision and speech sections (mobius `integrations/ort_genai/
# auto_export.py:2138-2147`, `:158-166`).
GENAI_TYPE: Final = "gemma4"
IMAGE_PROCESSOR: Final = "image_processor.json"
AUDIO_PROCESSOR: Final = "audio_feature_extraction.json"
# The models of a mobius folder, by their genai_config.json section.
SECTIONS: Final = ("decoder", "embedding", "vision", "speech")
# The KV cache length the folder's search block names: with `past_present_share_buffer` true the
# runtime allocates the cache at `max_length`, and mobius copies the checkpoint's context,
# 131072. 4096 is the cache length a Gemma 4 `.litertlm` bundle is exported with
# (`export.py`, `--cache_length=4096`); verify sets its own per row (`onnx_verify.max_length`).
MAX_LENGTH: Final = 4096
# mobius' audio tower takes no head count from the config (`_configs/per_model/_gemma4_audio.py:
# 31-39`) and builds 8 heads, a convolution kernel of 5 and a left context of 13
# (`models/gemma4.py:3305-3309` at `MOBIUS_COMMIT`). Every Gemma 4 audio tower has these
# (google/gemma-4-E2B-it, -E4B-it, NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 and -E4B-BF16 config.json).
AUDIO_FIXED: Final[Mapping[str, int]] = MappingProxyType(
    {"num_attention_heads": 8, "conv_kernel_size": 5, "attention_context_left": 13}
)
# The block every quantized weight is stored in, as the builder's int4 and int8 do
# (`--extra_options` block_size, default 32, quantization/quant_config.py in onnxruntime-genai
# 0.20.0).
BLOCK: Final = 32


@dataclass(frozen=True)
class BuilderPath:
    """A family built by onnxruntime-genai's builder. Its options, aliases, dense modules and
    picture size stay in `onnx_convert`'s family-keyed tables (`FAMILY_OPTIONS`,
    `ARCHITECTURE_ALIASES`, `FAMILY_DENSE`, `PICTURE_SIZES`, `onnx_own_layout.OWN_LAYOUTS`)."""


@dataclass(frozen=True)
class MobiusPath:
    """A family built by mobius (this module): what the folder is held to."""

    # Budget, pooling, markers, whether it takes audio, and the trained template's sha256.
    spec: PictureSpec
    # (the trained template's image part as it renders, the folder template's): see the module
    # docstring.
    folder_image_part: tuple[str, str] = ("\n\n<|image|>\n\n", "<|image|>")
    # What the runtime writes around a media item that training did not, by row kind: an audio
    # clip's `"\n\n"` on both sides (`gemma4_multimodal_processor.cpp:219`).
    runtime_wrap: Mapping[str, tuple[str, str]] = field(
        default_factory=lambda: MappingProxyType({"audio": ("\n\n", "\n\n")})
    )
    # Modules kept in float whatever the recipe, which int4-tuned's GPTQ leaves off its grid.
    dense: tuple[str, ...] = ()

    @property
    def takes_audio(self) -> bool:
        return self.spec.takes_audio


Exporter = BuilderPath | MobiusPath


# -- the export --------------------------------------------------------------------------------


def mobius_dtype(provider: str, recipe: str) -> str:
    """The float type mobius exports a variant from: f32 for the CPU's (the quantized recipes are
    made from it), f16 for CUDA's and WebGPU's but webgpu-fp32. bf16 is never asked: onnxruntime
    1.32.0's CPU provider has no bf16 MatMul (the spike's bf16 folder failed at load)."""
    if provider == "cpu" or recipe == "fp32":
        return "f32"
    return "f16"


def mobius_argv(model: PurePath, out: PurePath, provider: str, recipe: str) -> list[str]:
    """mobius' command line inside the environment. `--model <directory>`, never `--config`
    (`GENAI_TYPE`)."""
    return [
        "mobius",
        "build",
        "--model",
        str(model),
        "--output",
        str(out),
        "--runtime",
        "ort-genai",
        "--dtype",
        mobius_dtype(provider, recipe),
        "--ep",
        provider,
    ]


def quantized_bits(recipe: str) -> int | None:
    """The bits a recipe's decoder layers are quantized to after the export; None for a float
    one. `int4-tuned` is built as `int4` and its weights then rewritten (`int4_onnx`)."""
    return {"int8": 8, "int4": 4, "int4-tuned": 4}.get(recipe)


def accuracy_level(provider: str) -> int:
    """MatMulNBits' `accuracy_level`, the builder's default per provider: 4 (int8 compute) for
    the CPU and WebGPU, 0 for CUDA (quantization/quant_config.py, `accuracy_level`, in
    onnxruntime-genai 0.20.0)."""
    return 4 if provider in ("cpu", "webgpu") else 0


# -- the checkpoint ----------------------------------------------------------------------------


def config_refusal(config: Mapping[str, Any], exporter: MobiusPath) -> str | None:
    """Why the checkpoint's config.json is not one mobius builds for `exporter` as litetune serves
    it, or None: it takes pictures (`vision_config`), it takes audio exactly where its spec says
    (`audio_config`), and its audio tower has the shape mobius builds (`AUDIO_FIXED`)."""
    name = exporter.spec.model
    if not inputs.has_vision(config):
        return (
            f"the checkpoint is taken for {name}, which takes pictures, and its config.json has "
            "no vision_config"
        )
    audio = config.get("audio_config")
    if exporter.takes_audio != inputs.has_audio(config):
        return (
            f"the checkpoint is taken for {name}, which "
            + ("takes audio clips" if exporter.takes_audio else "takes no audio clips")
            + f", and its config.json's audio_config is {'null' if audio is None else 'set'}"
        )
    if isinstance(audio, Mapping):
        off = {k: audio.get(k) for k, v in AUDIO_FIXED.items() if audio.get(k) != v}
        if off:
            shown = ", ".join(f"{k} {v!r}" for k, v in off.items())
            wanted = ", ".join(f"{k} {v}" for k, v in AUDIO_FIXED.items())
            return (
                f"its audio_config has {shown}; mobius {MOBIUS_COMMIT[:8]} builds the audio "
                f"tower with {wanted} whatever the config says (_configs/per_model/"
                "_gemma4_audio.py:31-39, models/gemma4.py:3305-3309), so it would not be this "
                "checkpoint's tower"
            )
    return None


# -- genai_config.json -------------------------------------------------------------------------


def read_config(folder: Path) -> dict[str, Any]:
    """The folder's genai_config.json. Raises `OSError`/`ValueError`."""
    config = json.loads((folder / GENAI_CONFIG).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError(f"{GENAI_CONFIG} has no model object")
    return config


def graph_file(folder: Path, section: str) -> str | None:
    """The graph genai_config.json names for one model (`SECTIONS`), relative to the folder, or
    None where it names none."""
    model = read_config(folder)["model"]
    part = model.get(section)
    name = part.get("filename") if isinstance(part, dict) else None
    return name if isinstance(name, str) and name else None


def edit_genai_config(folder: Path, takes_audio: bool) -> dict[str, Any]:
    """The edits of the module docstring, written and read back; returns what was set.
    Raises `ValueError` for a folder whose file does not read back as written."""
    path = folder / GENAI_CONFIG
    config = read_config(folder)
    edits: dict[str, Any] = {}
    if not takes_audio:
        config["model"]["speech"] = {"config_filename": ""}
        edits["model.speech"] = {"config_filename": ""}
    search = config.get("search")
    if not isinstance(search, dict):
        raise ValueError(f"{GENAI_CONFIG} has no search block")
    edits["search.max_length"] = {"was": search.get("max_length"), "now": MAX_LENGTH}
    search["max_length"] = MAX_LENGTH
    path.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    back = read_config(folder)
    if back["search"].get("max_length") != MAX_LENGTH:
        raise ValueError(f"{GENAI_CONFIG}'s search.max_length did not read back as written")
    if not takes_audio and back["model"].get("speech") != {"config_filename": ""}:
        raise ValueError(f"{GENAI_CONFIG}'s model.speech did not read back as written")
    return edits


def folder_problem(folder: Path, takes_audio: bool) -> str | None:
    """Why mobius' folder is not one that takes what the checkpoint takes, or None: `GENAI_TYPE`,
    a decoder, embedding and vision graph on disk, the vision model reading `IMAGE_PROCESSOR`,
    and a speech graph reading `AUDIO_PROCESSOR` exactly where the checkpoint takes audio."""
    config = read_config(folder)
    model = config["model"]
    if model.get("type") != GENAI_TYPE:
        return (
            f"{GENAI_CONFIG} types the model {model.get('type')!r}, not {GENAI_TYPE!r}: "
            "onnxruntime-genai would load it without its vision and speech models"
        )
    wanted = ("decoder", "embedding", "vision", *(("speech",) if takes_audio else ()))
    for section in wanted:
        name = graph_file(folder, section)
        if name is None:
            return f"{GENAI_CONFIG} names no {section} graph, and the checkpoint takes it"
        if not (folder / name).is_file():
            return f"{GENAI_CONFIG} names {name} for its {section} model, and mobius wrote none"
    vision = model["vision"]
    if vision.get("config_filename") != IMAGE_PROCESSOR:
        read = vision.get("config_filename")
        return f"{GENAI_CONFIG}'s vision model reads {read!r}, not {IMAGE_PROCESSOR}"
    speech = model.get("speech")
    if takes_audio:
        if not isinstance(speech, dict) or speech.get("config_filename") != AUDIO_PROCESSOR:
            return f"{GENAI_CONFIG}'s speech model reads no {AUDIO_PROCESSOR}"
    elif speech is not None and graph_file(folder, "speech") is not None:
        return f"{GENAI_CONFIG} names a speech graph, and the checkpoint takes no audio clips"
    for processor in (IMAGE_PROCESSOR, *((AUDIO_PROCESSOR,) if takes_audio else ())):
        if not (folder / processor).is_file():
            return f"mobius wrote no {processor}"
    return None


def _transform(path: Path, kind: str, key: str) -> dict[str, Any]:
    """The attrs of the one `kind` operation in a processor file's `key` list."""
    data = json.loads(path.read_text(encoding="utf-8"))
    outer = data.get("processor" if key == "transforms" else "feature_extraction")
    steps = outer.get(key) if isinstance(outer, dict) else None
    if not isinstance(steps, list):
        raise ValueError(f"{path.name} lists no {key}")
    found = [
        s["operation"].get("attrs") or {}
        for s in steps
        if isinstance(s, dict)
        and isinstance(s.get("operation"), dict)
        and s["operation"].get("type") == kind
    ]
    if len(found) != 1 or not isinstance(found[0], dict):
        raise ValueError(f"{path.name} has {len(found)} {kind} steps, not one")
    return dict(found[0])


def image_processor_problem(folder: Path, spec: PictureSpec) -> str | None:
    """Why the folder's picture processor does not give a picture the budget `tune` trained
    with, or None: onnxruntime-extensions' `Gemma4ImageTransform` at patch 16, `spec`'s soft
    tokens, and pooling whose square is `spec`'s patches per soft token. Raises `OSError`/
    `ValueError` for a file not of that shape."""
    attrs = _transform(folder / IMAGE_PROCESSOR, "Gemma4ImageTransform", "transforms")
    kernel = attrs.get("pooling_kernel_size")
    seen = (attrs.get("patch_size"), attrs.get("max_soft_tokens"), kernel)
    wanted_kernel = round(spec.patches_per_soft_token**0.5)
    if seen != (16, spec.vision_tokens, wanted_kernel):
        return (
            f"{IMAGE_PROCESSOR}'s Gemma4ImageTransform has patch_size, max_soft_tokens and "
            f"pooling_kernel_size {list(seen)}, where `tune` trains {spec.name} pictures at "
            f"[16, {spec.vision_tokens}, {wanted_kernel}]"
        )
    return None


# What onnxruntime-extensions' `Gemma4LogMel` names each setting of transformers'
# `Gemma4AudioFeatureExtractor` in the checkpoint's processor_config.json, and how the value is
# read: frames and hops are given in samples there and in milliseconds here.
_LOG_MEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "feature_size": "feature_size",
        "sampling_rate": "sampling_rate",
        "min_frequency": "min_frequency",
        "max_frequency": "max_frequency",
        "preemphasis": "preemphasis",
        "mel_floor": "mel_floor",
    }
)


def audio_processor_problem(folder: Path, checkpoint: Path) -> str | None:
    """Why the folder's audio feature extraction is not the checkpoint's, or None: each setting
    of `Gemma4LogMel` against the checkpoint's `feature_extractor` in processor_config.json.
    Raises `OSError`/`ValueError` for a file not of that shape."""
    attrs = _transform(folder / AUDIO_PROCESSOR, "Gemma4LogMel", "sequence")
    processor = json.loads((checkpoint / "processor_config.json").read_text(encoding="utf-8"))
    theirs = processor.get("feature_extractor") if isinstance(processor, dict) else None
    if not isinstance(theirs, dict):
        raise ValueError("the checkpoint's processor_config.json has no feature_extractor")
    rate = theirs.get("sampling_rate")
    if not isinstance(rate, int | float) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("the checkpoint's feature_extractor names no sampling_rate")
    missing = [n for n in (*_LOG_MEL.values(), "frame_length", "hop_length") if n not in theirs]
    if missing:
        # Where the checkpoint names no value, transformers and the runtime each take their own
        # default, which nothing here compares.
        raise ValueError(f"the checkpoint's feature_extractor names no {', '.join(missing)}")
    wanted: dict[str, Any] = {ours: theirs.get(name) for ours, name in _LOG_MEL.items()}
    for ours, name in (("frame_length_ms", "frame_length"), ("hop_length_ms", "hop_length")):
        samples = theirs.get(name)
        wanted[ours] = samples * 1000.0 / rate if isinstance(samples, int | float) else samples
    off = {k: (attrs.get(k), v) for k, v in wanted.items() if attrs.get(k) != v}
    if off:
        shown = ", ".join(f"{k} {a!r} (the checkpoint's: {b!r})" for k, (a, b) in off.items())
        return f"{AUDIO_PROCESSOR}'s Gemma4LogMel is not the checkpoint's: {shown}"
    return None


def share_buffer(folder: Path) -> bool | None:
    """genai_config.json's `search.past_present_share_buffer`: False where it names none, the
    runtime's default (`config.h:950` in onnxruntime-genai 0.20.0), None where it is not a bool."""
    value = (read_config(folder).get("search") or {}).get("past_present_share_buffer", False)
    return value if isinstance(value, bool) else None


# A folder whose KV cache is not one shared buffer: onnxruntime-genai 0.20.0's `rewind_to`
# stopped there ("Requested length of rewind is greater than the current length",
# `models/io/dynamic_kv_cache.cpp:49-50`) on the spike's 31B-shaped folder and its E2B f16 CPU
# one, and ran on its E2B f32 one, whose buffer is shared.
REWIND_LIMITATION: Final = (
    "the folder's KV cache is not one shared buffer (genai_config.json: "
    "past_present_share_buffer false), and onnxruntime-genai 0.20.0's Generator.rewind_to "
    "stops on such a folder (dynamic_kv_cache.cpp:49-50): an app that edits its history must "
    "start a new generator. verify starts one per row and never rewinds"
)
REWIND_UNREAD: Final = (
    "genai_config.json's search.past_present_share_buffer could not be read, so whether "
    "onnxruntime-genai 0.20.0's Generator.rewind_to works on this folder is not known"
)
TOWERS_FLOAT: Final = (
    "the vision{audio} tower{s} stay{verb} in float at every recipe ({dtype}); a .litertlm "
    "bundle's exporter quantizes them its own way, so the two paths differ there"
)
QUANTIZED_MEANS: Final = (
    "{recipe} here: the decoder layers' MatMuls at {bits} bits in blocks of 32{zeros}, the "
    "output projection and the token and per-layer embedding tables at 8 bits in blocks of 32, "
    "quantized after mobius' float export by onnxruntime's MatMulNBitsQuantizer ({algo}) and "
    "litetune's own GatherBlockQuantized pass"
)
AUDIO_WRAP: Final = (
    "onnxruntime-genai 0.20.0 writes \\n\\n on both sides of each audio clip's tokens "
    "(gemma4_multimodal_processor.cpp:219); the model was trained, and its LiteRT bundle runs, "
    "without them, so an audio row's ids differ from the trained ones there. One clip per "
    "prompt is the runtime's limit (gemma4_multimodal_processor.cpp:207-212)"
)


# -- the chat template -------------------------------------------------------------------------


def _literal(rendered: str) -> str:
    """A rendered string as the bundle templates write it, a single-quoted Jinja literal with
    `\\n` escapes."""
    return "'" + rendered.replace("\\", "\\\\").replace("\n", "\\n").replace("'", "\\'") + "'"


def folder_template(trained: str, exporter: MobiusPath) -> str:
    """`trained`, the bundle template `tune` trained with, with its image part written as the
    folder's (`MobiusPath.folder_image_part`). Raises `ValueError` unless the trained part is
    written exactly once."""
    old, new = (_literal(p) for p in exporter.folder_image_part)
    found = trained.count(old)
    if found != 1:
        raise ValueError(
            f"the trained template writes its image part {old} {found} times, not once, so "
            "which one to make bare is not known"
        )
    return trained.replace(old, new)


# -- the graph names ---------------------------------------------------------------------------


def graph_names_spec(folder: Path, checkpoint: str, shown: str, answer: Path) -> dict[str, Any]:
    """What `GRAPH_NAMES_SOURCE` is handed: the graphs genai_config.json names, the `--model`
    text mobius was given, and the name to put in its place."""
    return {
        "folder": str(folder),
        "graphs": [g for s in SECTIONS if (g := graph_file(folder, s)) is not None],
        "checkpoint": checkpoint,
        "shown": shown,
        "answer": str(answer),
    }


def graph_names_problem(answer: Any, spec: Mapping[str, Any]) -> str | None:
    """Why the renamed graphs, as the script read them back, still carry the checkpoint's path or
    are not all there, or None."""
    if not isinstance(answer, dict) or answer.get("ok") is not True:
        reason = answer.get("reason") if isinstance(answer, dict) else answer
        return f"the graphs were not renamed: {str(reason)[-600:]}"
    names = answer.get("names")
    if not isinstance(names, dict) or set(names) != set(spec["graphs"]):
        return f"the renaming read back {names!r:.300}, not each of {spec['graphs']}"
    for graph, name in names.items():
        if not isinstance(name, str) or spec["checkpoint"] in name:
            return f"{graph} is named {name!r} after the renaming"
    return None


# Runs inside envs.ONNX_MOBIUS: `python GRAPH_NAMES_SOURCE spec.json` (`graph_names_spec`). Each
# graph is read without its weights, its name's `--model` prefix replaced, and the file written
# through a staging name and read back; its weights stay where the file points.
GRAPH_NAMES_SOURCE: Final = r'''
"""Each graph of a mobius folder named without the checkpoint's path."""
import json
import os
import sys
import traceback
from pathlib import Path


def main(spec):
    import onnx

    folder = Path(spec["folder"])
    prefix = spec["checkpoint"] + "/"
    names = {}
    for graph in spec["graphs"]:
        path = folder / graph
        model = onnx.load(str(path), load_external_data=False)
        old = model.graph.name
        if not old.startswith(prefix):
            raise ValueError("%s is named %r, not %s<component>" % (graph, old, prefix))
        model.graph.name = spec["shown"] + "/" + old[len(prefix):]
        staged = path.with_name(path.name + ".renamed")
        onnx.save(model, str(staged))
        os.replace(staged, path)
        names[graph] = onnx.load(str(path), load_external_data=False).graph.name
    return {"ok": True, "names": names}


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        answer = main(spec)
    except Exception as exc:
        answer = {"ok": False, "reason": "%s: %s\n%s" % (type(exc).__name__, exc,
                                                         traceback.format_exc()[-1500:])}
    Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
'''


# -- int8 and int4 -----------------------------------------------------------------------------


def quantize_spec(
    folder: Path, provider: str, recipe: str, vocab_size: int, answer: Path
) -> dict[str, Any]:
    """What `QUANTIZE_SOURCE` is handed for one variant."""
    bits = quantized_bits(recipe)
    assert bits is not None, recipe
    return {
        "folder": str(folder),
        "bits": bits,
        "block": BLOCK,
        "accuracy_level": accuracy_level(provider),
        "vocab_size": vocab_size,
        "answer": str(answer),
    }


def quant_problem(answer: Mapping[str, Any], bits: int) -> str | None:
    """Why the quantized graphs, as the script read them back, are not the recipe, or None.

    Decoder: no MatMul with a float weight left, every MatMulNBits in blocks of `BLOCK`, at
    `bits` but the one output projection at 8, and a zero-points input on each 4-bit node
    (`int4_onnx` rewrites only nodes with one). Embedding: no Gather on a float table, every
    GatherBlockQuantized and MatMulNBits at 8 bits in blocks of `BLOCK`."""
    graphs = answer.get("graphs")
    if not isinstance(graphs, dict) or set(graphs) != {"decoder", "embedding"}:
        return "the quantization's answer does not read back the decoder and embedding graphs"
    decoder, embedding = graphs["decoder"], graphs["embedding"]
    for name, graph in graphs.items():
        if not isinstance(graph, dict):
            return f"the {name} graph's read-back is not an object"
        if graph.get("float_matmul") != 0:
            return f"{graph.get('float_matmul')!r} MatMuls of the {name} graph keep a float weight"
        if graph.get("blocks") != [BLOCK]:
            return f"the {name} graph's quantized weights are in blocks of {graph.get('blocks')!r}"
    by_bits = decoder.get("matmulnbits")
    if not isinstance(by_bits, dict):
        return "the decoder's read-back counts no MatMulNBits"
    wanted_heads = 1 if bits == 4 else 0
    if bits == 4 and (by_bits.get("8") != wanted_heads or set(by_bits) != {"4", "8"}):
        return (
            f"the int4 decoder has MatMulNBits at {by_bits!r} bits, where every layer's is 4 and "
            "the one output projection 8"
        )
    if bits == 8 and set(by_bits) != {"8"}:
        return f"the int8 decoder has MatMulNBits at {by_bits!r} bits, not 8 alone"
    if decoder.get("lm_head_bits") != 8:
        return f"the decoder's output projection is at {decoder.get('lm_head_bits')!r} bits, not 8"
    if bits == 4 and decoder.get("four_bit_without_zero_points") != 0:
        return (
            f"{decoder.get('four_bit_without_zero_points')!r} 4-bit MatMulNBits nodes have no "
            "zero points"
        )
    if embedding.get("float_gather") != 0:
        return (
            f"{embedding.get('float_gather')!r} Gathers of the embedding graph read a float table"
        )
    tables = embedding.get("gather_block_quantized")
    if not isinstance(tables, dict) or set(tables) != {"8"} or tables["8"] < 1:
        return f"the embedding graph's tables are GatherBlockQuantized at {tables!r} bits, not 8"
    if set(embedding.get("matmulnbits") or {"8": 0}) != {"8"}:
        return f"the embedding graph's MatMulNBits are at {embedding.get('matmulnbits')!r} bits"
    return None


def quant_said(answer: Mapping[str, Any], bits: int) -> str:
    """The check's sentence for a quantization `quant_problem` passed."""
    graphs = answer["graphs"]
    decoder, embedding = graphs["decoder"], graphs["embedding"]
    counts = ", ".join(f"{n} at {b} bits" for b, n in sorted(decoder["matmulnbits"].items()))
    return (
        f"decoder: {counts} (the output projection at 8), blocks of {BLOCK}"
        + (", each 4-bit node with zero points" if bits == 4 else "")
        + f"; embedding: {embedding['gather_block_quantized']['8']} tables as 8-bit "
        f"GatherBlockQuantized and {sum((embedding.get('matmulnbits') or {}).values())} MatMul "
        "at 8 bits; no float MatMul or table left in either, read back from the files written"
    )


# Runs inside envs.ONNX_MOBIUS: `python QUANTIZE_SOURCE spec.json` (`quantize_spec`). Writes the
# answer {"ok": true, "graphs": {...read-back counts...}} or {"ok": false, "reason"}; exits 0
# once it is written. One graph in memory at a time.
QUANTIZE_SOURCE: Final = r'''
"""The decoder and embedding graphs of a mobius folder quantized in place."""
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np


def answer(spec, **fields):
    Path(spec["answer"]).write_text(json.dumps(fields), encoding="utf-8")
    sys.exit(0)


def attrs(onnx, node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def save(onnx, model, path):
    "Written beside the graph, then moved over it: onnx appends to a data file it finds."
    staging = path.parent / ".quantized"
    staging.mkdir(exist_ok=True)
    for old in staging.iterdir():
        old.unlink()
    data = path.name + ".data"
    onnx.save_model(model, str(staging / path.name), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=data, size_threshold=1024)
    for name in (path.name, data):
        os.replace(staging / name, path.parent / name)
    staging.rmdir()


# protobuf holds no message of 2 GiB or more, so no tensor whose bytes are that many can sit in
# the graph: Bolt E2B's per-layer table, 262144 rows of 35 x 256, is 2.35e9 bytes at 8 bits
# (2026-12-25, `onnx.save_model` refused it). Such a table's codes are written straight to a
# file of their own beside the graph, which the graph names as external data.
IN_GRAPH_LIMIT = 1 << 30


def external(onnx, array, name, folder, location):
    "A TensorProto of `array` whose bytes are appended to `folder / location`, not held in it."
    from onnx import TensorProto, helper

    target = folder / location
    offset = target.stat().st_size if target.exists() else 0
    with open(target, "ab") as out:
        out.write(np.ascontiguousarray(array).tobytes())
    tensor = TensorProto()
    tensor.name = name
    tensor.data_type = helper.np_dtype_to_tensor_dtype(array.dtype)
    tensor.dims.extend(array.shape)
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in (("location", location), ("offset", str(offset)),
                       ("length", str(array.nbytes))):
        entry = tensor.external_data.add()
        entry.key, entry.value = key, value
    return tensor


def blocks_8bit(x, block):
    """`x`, a float32 table, at 8 bits in blocks of `block` along the row, symmetric: the uint8
    codes round(x / s) + 128 and the scales s = max|x| / 127 per block (`gather_8bit`)."""
    rows, cols = x.shape
    q = np.empty((rows, cols), np.uint8)
    s = np.empty((rows, cols // block), np.float32)
    step = 4096
    for r in range(0, rows, step):
        xb = x[r:r + step].reshape(-1, cols // block, block)
        scale = np.abs(xb).max(-1) / 127.0
        safe = np.where(scale == 0, 1.0, scale)
        q[r:r + step] = (np.clip(np.rint(xb / safe[..., None]), -127, 127) + 128).astype(
            np.uint8).reshape(-1, cols)
        s[r:r + step] = scale
    return q, s


def gather_8bit(onnx, graph, block, folder=None, location=None):
    """Each Gather of a 2-D float initializer on axis 0 as GatherBlockQuantized, 8 bits in blocks
    of `block` along the row, symmetric: q = round(x / s) + 128 with s = max|x| / 127 per block,
    and no zero points, which the op reads as 128 for uint8 data (onnxruntime 1.32.0, measured
    2026-12-24; onnxruntime-genai 0.20.0's builder writes its tied 8-bit table the same way,
    builders/base.py `make_embedding_lookup`)."""
    from onnx import helper, numpy_helper

    inits = {i.name: i for i in graph.initializer}
    done = 0
    nodes = list(graph.node)
    for node in nodes:
        if node.op_type != "Gather" or node.input[0] not in inits:
            continue
        table = inits[node.input[0]]
        if len(table.dims) != 2 or table.data_type not in (1, 10, 16):
            continue
        if attrs(onnx, node).get("axis", 0) != 0 or table.dims[1] % block:
            raise ValueError("%s gathers %s on another axis or in rows of %d, not a multiple "
                             "of %d" % (node.name, table.name, table.dims[1], block))
        # The scales keep the table's float type (bfloat16's as float32), read from its type,
        # not from a second copy of the table; float32 is not copied again.
        dtype = (helper.tensor_dtype_to_np_dtype(table.data_type) if table.data_type != 16
                 else np.float32)
        x = numpy_helper.to_array(table).astype(np.float32, copy=False)
        q, s = blocks_8bit(x, block)
        x = None
        q_name, s_name = table.name + "_Q8G%d" % block, table.name + "_scale"
        graph.initializer.remove(table)
        if q.nbytes >= IN_GRAPH_LIMIT:
            if folder is None:
                raise ValueError("%s is %d bytes at 8 bits, more than a graph holds, and no "
                                 "folder was given to write it beside" % (table.name, q.nbytes))
            codes = external(onnx, q, q_name, folder, location)
        else:
            codes = numpy_helper.from_array(q, q_name)
        q = None
        graph.initializer.extend([codes, numpy_helper.from_array(s.astype(dtype), s_name)])
        new = helper.make_node("GatherBlockQuantized", [q_name, node.input[1], s_name],
                               list(node.output), name=node.name + "_Q8", domain="com.microsoft",
                               bits=8, block_size=block, gather_axis=0, quantize_axis=1)
        graph.node.insert(list(graph.node).index(node), new)
        graph.node.remove(node)
        done += 1
    return done


def matmuls(onnx, model):
    inits = {i.name for i in model.graph.initializer}
    return [n for n in model.graph.node if n.op_type == "MatMul" and n.input[1] in inits]


def quantize_decoder(spec, path):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        KQuantWeightOnlyQuantConfig, MatMulNBitsQuantizer)

    model = onnx.load(str(path), load_external_data=True)
    inits = {i.name: i for i in model.graph.initializer}
    found = matmuls(onnx, model)
    # The output projection is the one MatMul whose weight maps the hidden state onto the
    # vocabulary: read from the weight's shape, not the node's name.
    heads = [n for n in found if list(inits[n.input[1]].dims)[-1] == spec["vocab_size"]]
    if len(heads) != 1:
        raise ValueError("%d MatMuls of the decoder end on the vocabulary, not one" % len(heads))
    head = heads[0].name
    bits = spec["bits"]
    if bits == 4:
        # As the builder's k_quant_last: every MatMul named at 4 bits (onnxruntime's k_quant
        # takes 4 for a node it is not told about) and the output projection at 8. k_quant does
        # not read `is_symmetric` (`int4_onnx.head8`): every node it writes has zero points.
        config = KQuantWeightOnlyQuantConfig(customized_weight_config={
            **{n.name: {"bits": 4} for n in found}, head: {"bits": 8}})
        quant = MatMulNBitsQuantizer(model, bits=4, block_size=spec["block"], is_symmetric=True,
                                     accuracy_level=spec["accuracy_level"], algo_config=config)
    else:
        quant = MatMulNBitsQuantizer(model, bits=8, block_size=spec["block"], is_symmetric=True,
                                     accuracy_level=spec["accuracy_level"])
    quant.process()
    out = quant.model.model
    quant = model = None
    save(onnx, out, path)
    return head


def quantize_embedding(spec, path):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    model = onnx.load(str(path), load_external_data=True)
    # A table too large for the graph goes to a file of its own; one an earlier attempt left is
    # not appended to.
    location = path.name + ".tables.data"
    (path.parent / location).unlink(missing_ok=True)
    tables = gather_8bit(onnx, model.graph, spec["block"], path.parent, location)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))
    if matmuls(onnx, model):
        quant = MatMulNBitsQuantizer(model, bits=8, block_size=spec["block"], is_symmetric=True,
                                     accuracy_level=spec["accuracy_level"])
        quant.process()
        model = quant.model.model
    save(onnx, model, path)
    return tables


def read_back(path, head=None):
    "What the graph written holds, counted from the file."
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    inits = {i.name: i for i in model.graph.initializer}
    out = {"float_matmul": len(matmuls(onnx, model)), "matmulnbits": {},
           "gather_block_quantized": {}, "blocks": set(), "float_gather": 0,
           "four_bit_without_zero_points": 0, "lm_head_bits": None}
    for node in model.graph.node:
        a = attrs(onnx, node)
        if node.op_type == "MatMulNBits":
            key = str(a.get("bits"))
            out["matmulnbits"][key] = out["matmulnbits"].get(key, 0) + 1
            out["blocks"].add(a.get("block_size"))
            if a.get("bits") == 4 and (len(node.input) < 4 or not node.input[3]):
                out["four_bit_without_zero_points"] += 1
            if head is not None and node.name.startswith(head):
                out["lm_head_bits"] = a.get("bits")
        elif node.op_type == "GatherBlockQuantized":
            key = str(a.get("bits"))
            out["gather_block_quantized"][key] = out["gather_block_quantized"].get(key, 0) + 1
            out["blocks"].add(a.get("block_size"))
        elif node.op_type == "Gather" and node.input[0] in inits:
            table = inits[node.input[0]]
            if len(table.dims) == 2 and table.data_type in (1, 10, 16):
                out["float_gather"] += 1
    out["blocks"] = sorted(b for b in out["blocks"] if b is not None)
    return out


def main(spec):
    folder = Path(spec["folder"])
    config = json.loads((folder / "genai_config.json").read_text(encoding="utf-8"))["model"]
    decoder = folder / config["decoder"]["filename"]
    embedding = folder / config["embedding"]["filename"]
    head = quantize_decoder(spec, decoder)
    tables = quantize_embedding(spec, embedding)
    answer(spec, ok=True, tables=tables, graphs={"decoder": read_back(decoder, head),
                                                  "embedding": read_back(embedding)})


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        main(spec)
    except Exception as exc:
        answer(spec, ok=False, reason="%s: %s\n%s" % (type(exc).__name__, exc,
                                                       traceback.format_exc()[-1500:]))
'''


# -- media ids ---------------------------------------------------------------------------------


def media_spec(
    folder: Path,
    checkpoint: Path,
    exporter: MobiusPath,
    template: str | None,
    answer: Path,
    work: Path,
) -> dict[str, Any]:
    """What `MEDIA_SOURCE` is handed: the folder, the checkpoint, the trained template (None:
    the checkpoint's own) and what the transformers side writes around each media item's
    placeholder before its processor expands it: for audio the runtime's wrap, which training
    did not have (`MobiusPath.runtime_wrap`); for a picture nothing where the folder carries the
    trained template, and where it carries the checkpoint's own (a checkpoint trained on text)
    the trained part's text around the placeholder, which is what the runtime's wrap gives that
    template's bare part: the picture form a picture checkpoint is trained on."""
    spec = exporter.spec
    trained, _ = exporter.folder_image_part
    before, token, after = trained.partition(spec.image_token)
    if not token:
        raise ValueError(f"{trained!r} has no {spec.image_token}")
    return {
        "folder": str(folder),
        "checkpoint": str(checkpoint),
        "template": template,
        "image_token": spec.image_token,
        "image_part": list(exporter.folder_image_part),
        "audio": exporter.takes_audio,
        "audio_wrap": list(exporter.runtime_wrap.get("audio", ("", ""))),
        "picture_wrap": ["", ""] if template is not None else [before, after],
        "work": str(work),
        "answer": str(answer),
    }


def media_problem(answer: Any, takes_audio: bool) -> tuple[str | None, bool]:
    """(why the runtime's processor ids are not the ones training made, or None; whether that is
    a statement about the folder rather than the harness)."""
    if not isinstance(answer, dict):
        return f"the media check's answer is not an object: {answer!r:.200}", False
    if answer.get("ok") is not True:
        reason = str(answer.get("reason"))[-600:]
        return f"the media check stopped at {answer.get('phase')!r}: {reason}", (
            answer.get("phase") in ("og_load", "og_process")
        )
    for kind in ("picture", *(("audio",) if takes_audio else ())):
        row = answer.get(kind)
        if not isinstance(row, dict) or not isinstance(row.get("same"), bool):
            return f"the media check's answer does not say how the {kind} ids compared", False
        if row["same"] is not True:
            return (
                f"onnxruntime-genai's processor gives a {kind} prompt ids that are not the ones "
                f"`tune` trained on (collapsed, the runtime's {row.get('og')!r:.300} and the "
                f"trained {row.get('hf')!r:.300})"
            ), True
    return None, True


# Runs inside envs.ONNX_MOBIUS. Spec: `media_spec`. Renders one user turn with a picture (and one
# with an audio clip) through the folder's template as an app does, runs it through the folder's
# multimodal processor, and compares the ids with the ones transformers' processor gives the
# trained template's rendering (the checkpoint's own when `template` is None); for audio, with
# the runtime's wrap written around the clip's placeholder first. Each run of a soft token is
# collapsed to one on both sides: the counts depend on each processor's resize, which is not
# what this compares. Writes {"ok": true, "picture": {...}, "audio": {...}} or
# {"ok": false, "phase", "reason"}.
MEDIA_SOURCE: Final = r'''
"""A mobius folder's multimodal processor against transformers' on one picture and one clip."""
import json
import os
import struct
import sys
import traceback
import wave
import zlib
from pathlib import Path


class Stopped(Exception):
    def __init__(self, phase, exc):
        super().__init__("%s: %s\n%s" % (type(exc).__name__, exc, traceback.format_exc()[-1500:]))
        self.phase = phase


def phase(name, fn):
    try:
        return fn()
    except Exception as exc:
        raise Stopped(name, exc) from exc


def picture(path, width=320, height=240):
    "A PNG of a smooth gradient, written without Pillow."
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + b"".join(bytes((x * 255 // width, y * 255 // height, 128))
                                      for x in range(width)) for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def clip(path, seconds=1.0, rate=16000):
    "A 440 Hz tone, 16-bit mono PCM; returns the samples as floats."
    import math
    samples = [0.3 * math.sin(2 * math.pi * 440 * i / rate) for i in range(int(seconds * rate))]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(s * 32767)) for s in samples))
    return [int(s * 32767) / 32767 for s in samples]


def collapse(ids, soft):
    out = []
    for i in ids:
        if not (out and i in soft and out[-1] == i):
            out.append(i)
    return out


def main(spec):
    import numpy as np
    og = phase("import", lambda: __import__("onnxruntime_genai"))
    transformers = phase("import", lambda: __import__("transformers"))
    from PIL import Image

    work = Path(spec["work"])
    work.mkdir(parents=True, exist_ok=True)
    pic, wav = work / "picture.png", work / "clip.wav"
    phase("media", lambda: picture(pic))
    samples = phase("media", lambda: clip(wav))
    proc = phase("hf_processor", lambda: transformers.AutoProcessor.from_pretrained(
        spec["checkpoint"]))
    tok = proc.tokenizer
    template = spec["template"]
    # The twin is the harness's, not the folder's: a failure to make it is no statement about
    # the folder (`media_problem`), as in the probe.
    twin = phase("cpu_twin", lambda: cpu_folder(spec["folder"]))
    model = phase("og_load", lambda: og.Model(cpu_config(og, twin)))
    otok = og.Tokenizer(model)
    mm = phase("og_load", lambda: model.create_multimodal_processor())
    soft = {tok.convert_tokens_to_ids(t) for t in ("<|image|>", "<|audio|>")}
    out = {"ok": True}
    kinds = [("picture", {"type": "image"}, True)]
    if spec["audio"]:
        kinds.append(("audio", {"type": "audio"}, False))
    for kind, part, first in kinds:
        text = {"type": "text", "text": "litetune media check: what is this?"}
        content = [part, text] if first else [text, part]
        messages = [{"role": "user", "content": content}]
        rendered = phase("og_process", lambda: otok.apply_chat_template(
            json.dumps(messages), add_generation_prompt=True))
        if kind == "picture":
            inputs = phase("og_process", lambda: mm(rendered, images=og.Images.open(str(pic))))
        else:
            inputs = phase("og_process", lambda: mm(rendered, audios=og.Audios.open(str(wav))))
        given = inputs["input_ids"]
        given = given.as_numpy() if hasattr(given, "as_numpy") else np.asarray(given)
        og_ids = [int(i) for i in given.reshape(-1)]
        kw = {"chat_template": template} if template is not None else {}
        hf_text = phase("hf_processor", lambda: proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kw))
        if kind == "audio":
            before, after = spec["audio_wrap"]
            hf_text = hf_text.replace("<|audio|>", before + "<|audio|>" + after, 1)
            media = {"audio": [np.asarray(samples, dtype=np.float32)]}
        else:
            before, after = spec["picture_wrap"]
            token = spec["image_token"]
            hf_text = hf_text.replace(token, before + token + after, 1)
            media = {"images": [Image.open(pic).convert("RGB")]}
        hf_ids = phase("hf_processor", lambda: [int(i) for i in proc(
            text=[hf_text], return_tensors="np", add_special_tokens=False, **media)
            ["input_ids"][0]])
        a, b = collapse(og_ids, soft), collapse(hf_ids, soft)
        out[kind] = {"same": a == b, "og": a, "hf": b, "og_tokens": len(og_ids),
                     "hf_tokens": len(hf_ids)}
    return out
'''


def media_script(cpu_config_source: str) -> str:
    """`MEDIA_SOURCE` with the CPU-twin loader the probe uses (`onnx_convert.CPU_CONFIG_SOURCE`),
    and its entry point."""
    return (
        MEDIA_SOURCE
        + cpu_config_source
        + r"""

if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = main(spec)
    except Stopped as exc:
        answer = {"ok": False, "phase": exc.phase, "reason": str(exc)}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
"""
    )


def sections_present(folder: Path) -> Sequence[str]:
    """The genai_config.json model sections that name a graph."""
    return [s for s in SECTIONS if graph_file(folder, s) is not None]
