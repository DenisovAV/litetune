"""The ONNX folder `convert onnx` writes itself for a model the builder has no class for.

onnxruntime-genai 0.20.0's builder writes a picture folder for LFM2-VL alone
(`builders/lfm2_vl.py`). For SmolVLM2-500M and InternVL3-1B litetune writes one in that
folder's layout and declares it `model.type: "lfm2_vl"`, so that the runtime's shipped LFM2-VL
processor and pipeline run it, and nothing upstream changes. For SmolVLM2-500M:

- `vision.onnx`: the checkpoint's vision tower and connector by `torch.onnx` (dynamo, opset 21,
  fp32 at every recipe), its attention as onnxruntime's MultiHeadAttention
  (`multi_head_attention`). It takes the patches the runtime's processor writes,
  `[pictures, 1024, 768]`, rebuilds the picture from them and gives 64 rows of 960 for each;
- `embeddings.onnx`: the token embedding table and a masked scatter of those rows into the
  placeholder's positions, the graph the builder writes for LFM2-VL
  (`builders/lfm2_vl.py:481-525`), at the dtype the decoder takes its `inputs_embeds` in;
- the decoder: the builder's, built from the checkpoint's text decoder saved as a
  `LlamaForCausalLM` with `exclude_embeds=true`;
- the processor (`processor_config.json`): one straight resize to 512 x 512, bilinear, then
  the checkpoint's normalisation, the same picture `tune` trains on and the LiteRT bundle is
  given;
- two tokens renamed in the folder's own tokenizer, so that the strings the LFM2-VL
  processor writes around a picture land on SmolVLM2's ids (`OwnLayout.renames`): it writes
  each `<image>` of a prompt as `<|image_start|>`, the soft tokens and `<|image_end|>`
  (`lfm2_vl_image_processor.h:14-16` at v0.20.0), and the folder's template writes an image
  part as `<|image_end|><image>`, so a picture reaches the model as
  `<fake_token_around_image><global-img><image>` x 64 `<fake_token_around_image>`, the
  checkpoint's processor's layout;
- the folder's chat template: the bundle template with that image part, and its
  `capitalize` filter written out for the three roles, which onnxruntime-genai 0.20.0's
  template engine does not have ("Value is not callable: null", 2026-12-23).

Measured before this module (2026-12-23, lora_project/measurements/2026-12-23-vlm-tune-spike/
notes/onnx-ortgenai-own-layout.md): the prompt ids the runtime's processor gave equalled the
checkpoint's processor's, 102 of 102, and on 128 beans pictures a tuned SmolVLM2-500M's greedy
answers were transformers' on all 128 with each picture handed over as a PNG, 127 with the
JPEG, the one row a near-tie that the runtime's JPEG decoder tips. Nothing in this layout
depends on the decoder's family beyond the token names; the risk is the runtime's: a release
that gives `lfm2_vl` logic of LFM2's own would break these folders, which verify would show.

InternVL3-1B's folder is the same, with its own parts: a vision graph of 1,024 patches of
14 x 14 to 256 rows of 896, the decoder saved as a `Qwen2ForCausalLM`, a straight resize to
448 x 448 and ImageNet's normalisation, and `<img>`, `</img>` and `<IMG_CONTEXT>` renamed
(`INTERNVL3_LAYOUT`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from litetune import llm_video
from litetune.llm_images import (
    INTERNVL3_1B,
    INTERNVL3_TEMPLATE,
    SMOLVLM2_500M,
    SMOLVLM2_TEMPLATE,
    PictureSpec,
)
from litetune.llm_video import VideoSpec

PARTS_SCRIPT_NAME: Final = "onnx_own_layout.py"
PARTS_DIR: Final = "parts"
TEXT_DIR: Final = "text"
PARTS_META: Final = "parts.json"
VISION_GRAPH: Final = "vision.onnx"
EMBEDDINGS_GRAPH: Final = "embeddings.onnx"
EMBED_WEIGHT: Final = "embed_weight.npy"
CHAT_TEMPLATE_FILE: Final = "chat_template.jinja"
# The most a wrapper's rows may differ from transformers' `get_image_features`, and the
# exported graph's from the wrapper's, on one random picture, as a share of the largest value
# in the rows. Measured 2026-12-23: the wrappers' were 0.0 against transformers; onnxruntime's
# rows were 1.7e-6 of the largest from torch's for a tuned SmolVLM2-500M and 1.49e-5 for a
# tuned InternVL3-1B, whose vision tower is 24 layers of 1,024 in fp32. A patch or channel in
# the wrong place moves rows by their own size, far above this.
PARITY_TOLERANCE: Final = 1e-4
# The most pictures one run of `vision.onnx` was exported for before a video's frames went
# through it: `torch.export.Dim("num_images", max=16)`. A layout whose picture spec a
# `llm_video.VideoSpec` names takes that spec's `max_frames` in one run instead (`VISION_BATCH`).
PICTURE_BATCH: Final = 16

# The roles a template written out of `capitalize` names, the three this path renders.
_ROLES: Final = (("user", "User"), ("assistant", "Assistant"), ("system", "System"))


def _without_capitalize(template: str) -> str:
    """`template` with its one `message['role'] | capitalize` written out for `_ROLES`."""
    capitalized = "{{message['role'] | capitalize}}"
    if template.count(capitalized) != 1:
        raise ValueError(f"the template does not write {capitalized} once")
    chain = "".join(
        f"{{% {'if' if i == 0 else 'elif'} message['role'] == '{role}' %}}{shown}"
        for i, (role, shown) in enumerate(_ROLES)
    )
    return template.replace(capitalized, chain + "{% else %}{{ message['role'] }}{% endif %}")


@dataclass(frozen=True)
class OwnLayout:
    """One family's folder in LFM2-VL's layout: what the folder renames, writes and checks."""

    family: str
    # The picture spec whose pictures, and whose videos' frames, the folder is sent.
    picture: PictureSpec
    # The checkpoint's token -> the name the runtime's LFM2-VL processor writes it by.
    renames: Mapping[str, str]
    # What the folder's template writes for an image part, in the folder's names.
    image_part: str
    # The bundle template's image part (`llm_images.PictureSpec.script["template_image"]`).
    trained_image_part: str
    # The folder's chat template.
    template: str
    patch_size: int
    spatial_merge_size: int
    side: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    # The rows one picture becomes.
    tokens_per_picture: int

    @property
    def image_part_as_checkpoint_spells_it(self) -> str:
        """`image_part` in the checkpoint's own token names, as its tokenizer reads them."""
        text = self.image_part
        for theirs, ours in self.renames.items():
            text = text.replace(ours, theirs)
        return text

    @property
    def reference_image_form(self) -> tuple[str, str]:
        """(the bundle template's image part, `image_part` as the checkpoint spells it): what
        the rendering check's reference side writes in place of the one to give the ids the
        folder's template gives."""
        return self.trained_image_part, self.image_part_as_checkpoint_spells_it

    @property
    def max_num_patches(self) -> int:
        return (self.side // self.patch_size) ** 2


SMOLVLM2_LAYOUT: Final = OwnLayout(
    family="smolvlm2",
    picture=SMOLVLM2_500M,
    renames=MappingProxyType(
        {"<global-img>": "<|image_start|>", "<fake_token_around_image>": "<|image_end|>"}
    ),
    image_part="<|image_end|><image>",
    trained_image_part=SMOLVLM2_500M.script["template_image"],
    template=_without_capitalize(SMOLVLM2_TEMPLATE).replace(
        SMOLVLM2_500M.script["template_image"], "<|image_end|><image>"
    ),
    patch_size=16,
    spatial_merge_size=4,
    side=512,
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    tokens_per_picture=SMOLVLM2_500M.vision_tokens,
)

# InternVL3-1B's three tokens take the LFM2-VL names, so that the processor's
# `<|image_start|>`, 256 `<image>` and `<|image_end|>` are `<img>`, 256 `<IMG_CONTEXT>` and
# `</img>`, the checkpoint's processor's layout (`processing_internvl.py`); the folder's
# template writes an image part as `<image>` alone, with the newline after it the
# checkpoint's writes. Its template has no `capitalize`.
INTERNVL3_LAYOUT: Final = OwnLayout(
    family="internvl3",
    picture=INTERNVL3_1B,
    renames=MappingProxyType(
        {"<img>": "<|image_start|>", "</img>": "<|image_end|>", "<IMG_CONTEXT>": "<image>"}
    ),
    image_part="<image>",
    trained_image_part=INTERNVL3_1B.script["template_image"],
    template=INTERNVL3_TEMPLATE.replace(INTERNVL3_1B.script["template_image"], "<image>"),
    patch_size=14,
    spatial_merge_size=2,
    side=448,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    tokens_per_picture=INTERNVL3_1B.vision_tokens,
)

OWN_LAYOUTS: Final[Mapping[str, OwnLayout]] = MappingProxyType(
    {"smolvlm2": SMOLVLM2_LAYOUT, "internvl3": INTERNVL3_LAYOUT}
)


def layout_for(family: str | None) -> OwnLayout | None:
    return OWN_LAYOUTS.get(family or "")


def max_frames_of(layout: OwnLayout) -> int | None:
    """The most frames one video gives for the `llm_video.VIDEO_SPECS` whose picture is the
    layout's, or None where no video spec names it."""
    frames = [s.max_frames for s in llm_video.VIDEO_SPECS if s.picture is layout.picture]
    return max(frames) if frames else None


def vision_batch(layout: OwnLayout) -> int:
    """The most pictures `vision.onnx` takes in one run, as its export declares it: a video's
    frames go through it in one batch (onnxruntime-genai 0.20.0's `lfm2_vl` runs the generic
    `VisionState` once over every image of the prompt, `multi_modal.cpp:171-183` and
    `810-811`), so the larger of `PICTURE_BATCH` and the video specs' `max_frames`
    (`max_frames_of`)."""
    frames = max_frames_of(layout)
    return PICTURE_BATCH if frames is None else max(PICTURE_BATCH, frames)


# Each layout's bound, by family: what the parts script exports `vision.onnx` for, and what
# `convert onnx` reads back from it.
VISION_BATCH: Final[Mapping[str, int]] = MappingProxyType(
    {family: vision_batch(layout) for family, layout in OWN_LAYOUTS.items()}
)


def frames_problem(spec: VideoSpec) -> str | None:
    """Why a folder `convert onnx` builds cannot take a video of `spec` in one run of its vision
    graph, or None: its family is not laid out by litetune (`OWN_LAYOUTS`), the layout's picture
    is not the spec's, or the graph's bound (`VISION_BATCH`) is below `spec.max_frames`."""
    layout = layout_for(spec.picture.family)
    if layout is None:
        return (
            f"convert onnx lays out no vision graph of its own for {spec.picture.family}, so no "
            f"bound on the frames of a {spec.model} video in one run is declared"
        )
    if layout.picture is not spec.picture:
        return (
            f"the {layout.family} layout is built for {layout.picture.model}'s pictures, not "
            f"{spec.model}'s"
        )
    bound = VISION_BATCH[layout.family]
    if bound < spec.max_frames:
        return (
            f"{VISION_GRAPH} takes at most {bound} pictures in one run, and a {spec.model} video "
            f"gives up to {spec.max_frames} frames (recipe {spec.recipe})"
        )
    return None


# -- the host's part: the folder's files, once the graphs are written -----------------------------


def _step(name: str, kind: str, **attrs: Any) -> dict[str, Any]:
    return {"operation": {"name": name, "type": kind, **({"attrs": attrs} if attrs else {})}}


def processor_config(layout: OwnLayout) -> dict[str, Any]:
    """The processor the runtime runs a picture through: decoded to RGB, resized straight to
    `side` x `side`, bilinear (onnxruntime-extensions' `Resize` with `smart_resize` 0, which a
    builder LFM2.5-VL folder gave the trained processor's pixels with to 1.2e-7,
    `onnx_convert.STRAIGHT_RESIZE`), rescaled, normalised, channels first."""
    return {
        "processor": {
            "name": f"{layout.family}_as_lfm2_vl",
            "transforms": [
                _step("decode_image", "DecodeImage", color_space="RGB"),
                _step(
                    "resize",
                    "Resize",
                    height=layout.side,
                    width=layout.side,
                    interpolation="LINEAR",
                    smart_resize=0,
                ),
                _step("rescale", "Rescale", rescale_factor=1 / 255),
                _step("normalize", "Normalize", mean=list(layout.mean), std=list(layout.std)),
                _step("to_channel_first", "Permute3D", dims=[2, 0, 1]),
                _step("image_sizes", "PixtralImageSizes"),
            ],
        }
    }


def rename_tokens(folder: Path, renames: Mapping[str, str]) -> None:
    """Rename `renames` in the folder's tokenizer.json and tokenizer_config.json. Raises
    `ValueError` where a token is not there once, or a new name is taken already."""
    path = folder / "tokenizer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    added = data.get("added_tokens") if isinstance(data, dict) else None
    if not isinstance(added, list):
        raise ValueError("tokenizer.json lists no added tokens")
    contents = [a.get("content") for a in added if isinstance(a, dict)]
    for theirs, ours in renames.items():
        if contents.count(theirs) != 1:
            raise ValueError(f"tokenizer.json holds {theirs!r} {contents.count(theirs)} times")
        if ours in contents:
            raise ValueError(f"tokenizer.json holds {ours!r} already")
    for entry in added:
        if isinstance(entry, dict) and entry.get("content") in renames:
            entry["content"] = renames[entry["content"]]
    vocab = (data.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        for theirs, ours in renames.items():
            if theirs in vocab:
                vocab[ours] = vocab.pop(theirs)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    config_path = folder / "tokenizer_config.json"
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for entry in (config.get("added_tokens_decoder") or {}).values():
        if isinstance(entry, dict) and entry.get("content") in renames:
            entry["content"] = renames[entry["content"]]
    for key in ("extra_special_tokens", "additional_special_tokens"):
        if isinstance(config.get(key), list):
            config[key] = [renames.get(t, t) for t in config[key]]
    # The template is the folder's own file (`CHAT_TEMPLATE_FILE`); none here competes with it.
    config.pop("chat_template", None)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def finish_folder(folder: Path, layout: OwnLayout) -> None:
    """Make the builder's decoder folder, with `vision.onnx` and `embeddings.onnx` already in
    it, the LFM2-VL-typed folder the runtime runs a picture through."""
    config_path = folder / "genai_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = config["model"]
    session = {
        "log_id": "onnxruntime-genai",
        "provider_options": model["decoder"]["session_options"].get("provider_options", []),
    }
    model["type"] = "lfm2_vl"
    model["embedding"] = {
        "filename": EMBEDDINGS_GRAPH,
        "inputs": {"input_ids": "input_ids", "image_features": "image_features"},
        "outputs": {"inputs_embeds": "inputs_embeds"},
        "session_options": dict(session),
    }
    model["vision"] = {
        "filename": VISION_GRAPH,
        "config_filename": "processor_config.json",
        "patch_size": layout.patch_size,
        "spatial_merge_size": layout.spatial_merge_size,
        "max_num_patches": layout.max_num_patches,
        "inputs": {
            "pixel_values": "pixel_values",
            "attention_mask": "pixel_attention_mask",
            "image_sizes": "spatial_shapes",
        },
        "outputs": {"image_features": "image_features"},
        "session_options": dict(session),
    }
    config_path.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    (folder / "processor_config.json").write_text(
        json.dumps(processor_config(layout), indent=2) + "\n", encoding="utf-8"
    )
    rename_tokens(folder, layout.renames)
    (folder / CHAT_TEMPLATE_FILE).write_text(layout.template, encoding="utf-8")


# -- the environment's part: the graphs and the text checkpoint, in envs.ONNX_EXPORT -------------

# Spec: {"mode": "parts", "family", "model", "out", "vision_batch", "max_frames", "answer"}
# writes into `out` the text checkpoint the builder is given (`text/`), `vision.onnx` exported
# for up to `vision_batch` pictures in one run, the embedding table (`embed_weight.npy`) and
# `parts.json`; with `max_frames` (None for a layout no video spec names) it also runs the graph
# once on that many pictures in one batch and records the rows and the process's peak RSS;
# {"mode": "embeddings", "decoder", "weight", "out", "image_token_id", "answer"} writes
# `embeddings.onnx` at the dtype the decoder takes `inputs_embeds` in. Each writes
# {"ok": true, ...} or {"ok": false, "reason"} to `answer`.
PARTS_SOURCE: Final = (
    r'''
"""litetune's own ONNX layout: the parts the builder does not write. See onnx_own_layout."""
import json
import math
import os
import sys
import traceback

PARITY_TOLERANCE = '''
    + repr(PARITY_TOLERANCE)
    + r"""


def held(what, gap):
    "`gap`, a difference relative to the larger output, held to PARITY_TOLERANCE: one above it, "
    "or one that is not a finite number (a NaN compares false with every bound), is refused."
    if not math.isfinite(gap) or gap > PARITY_TOLERANCE:
        raise ValueError("%s differs by %r, more than %g" % (what, gap, PARITY_TOLERANCE))
    return gap


# `model` without the exporter's metadata: torch.onnx writes each node's stack trace, which
# names this script's path and the environment's, and the folder carries no local path
# (`onnx_convert.local_paths`).
def stripped(model):
    def clear(message):
        if hasattr(message, "metadata_props"):
            del message.metadata_props[:]
        if hasattr(message, "doc_string"):
            message.doc_string = ""

    clear(model)
    graphs = [model.graph] + [f for f in model.functions]
    for graph in graphs:
        clear(graph)
        for group in ("node", "input", "output", "value_info", "initializer"):
            for item in getattr(graph, group, ()):
                clear(item)
    return model


def to_patches(picture, grid, patch):
    "A [1, 3, h, w] picture as the runtime's processor gives it: its patches, row by row, each "
    "patch's pixels (y, x, channel)."
    return picture.reshape(1, 3, grid, patch, grid, patch).permute(
        0, 2, 4, 3, 5, 1).reshape(1, grid * grid, patch * patch * 3)


def graph_run(session, grid):
    "vision.onnx on a batch of patches, with the mask and shapes the runtime's processor gives."
    import numpy as np

    def run(patches):
        n = patches.shape[0]
        return session.run(None, {
            "pixel_values": patches,
            "pixel_attention_mask": np.ones((n, grid * grid), dtype=np.int64),
            "spatial_shapes": np.tile(np.array([[grid, grid]], dtype=np.int64), (n, 1)),
        })[0]

    return run


def batch_parity(run, first, second):
    "The graph's rows for two different pictures in one batch against each picture's alone, "
    "concatenated in order: a picture's rows that land on the other's, or a batch axis the "
    "patch rebuild mixes up, moves them by their own size."
    import numpy as np

    if first.shape[0] != 1 or second.shape[0] != 1 or np.array_equal(first, second):
        raise ValueError("the batch parity takes two different pictures, one each")
    together = run(np.concatenate([first, second]))
    alone = np.concatenate([run(first), run(second)])
    if together.shape != alone.shape:
        raise ValueError("vision.onnx gives %s rows for two pictures in one batch and %s for each "
                         "alone" % (list(together.shape), list(alone.shape)))
    scale = float(np.abs(alone).max()) or 1.0
    return held("vision.onnx's rows for two pictures in one batch and for each alone",
                float(np.abs(together - alone).max()) / scale)


def windows_peak_working_set_mb():
    "This process's peak working set in MiB, by K32GetProcessMemoryInfo; None if it fails."
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    if not kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)


def peak_rss_mb():
    "This process's peak resident set so far, in MiB. ru_maxrss is in bytes on macOS "
    "(getrusage(2): 'the maximum resident set size utilized (in bytes)') and in kilobytes on "
    "Linux (getrusage(2), Linux man-pages: 'in kilobytes'); Windows has no getrusage, and its "
    "peak working set is PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize, in bytes "
    "(K32GetProcessMemoryInfo, psapi.h)."
    if sys.platform == "win32":
        return windows_peak_working_set_mb()
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)


def max_frames_run(run, frames, patches_per_picture, patch_values, rows_per_picture):
    "The graph on `frames` random pictures in one batch, as a video of that many frames is sent: "
    "the rows it gives, which must be `rows_per_picture` each, and the peak RSS before and after. "
    "A measurement, not a cap; a run that cannot allocate fails the parts, named."
    import numpy as np

    patches = np.random.default_rng(0).uniform(
        -1.0, 1.0, size=(frames, patches_per_picture, patch_values)).astype(np.float32)
    before = peak_rss_mb()
    try:
        rows = run(patches)
    except Exception as exc:
        raise RuntimeError("vision.onnx did not run %d pictures in one batch: %s: %s"
                           % (frames, type(exc).__name__, exc)) from exc
    after = peak_rss_mb()
    if rows.shape[0] != frames * rows_per_picture:
        raise ValueError("vision.onnx gives %d rows for %d pictures in one batch, not %d of %d"
                         % (rows.shape[0], frames, frames, rows_per_picture))
    if not np.isfinite(rows).all():
        raise ValueError("vision.onnx gives rows that are not finite for %d pictures in one batch"
                         % frames)
    return {
        "vision_rows_at_max_frames": int(rows.shape[0]),
        "peak_rss_mb_before_max_frames": before,
        "vision_peak_rss_mb_at_max_frames": after,
    }


def text_parity(model, text, ids):
    "The text decoder saved for the builder against the checkpoint's, on one prompt."
    import torch

    with torch.no_grad():
        theirs = model(input_ids=ids).logits
        ours = text(input_ids=ids).logits
    gap = float((theirs - ours).abs().max()) / (float(theirs.abs().max()) or 1.0)
    return held("the text decoder saved for the builder gives logits that", gap)


def save_text(spec, text, model):
    "Save `text`, the checkpoint's decoder as the class the builder reads, with its tokenizer."
    import transformers

    text_dir = os.path.join(spec["out"], "text")
    os.makedirs(text_dir, exist_ok=True)
    text.generation_config = model.generation_config
    text.save_pretrained(text_dir, safe_serialization=True)
    transformers.AutoTokenizer.from_pretrained(spec["model"]).save_pretrained(text_dir)


# Check `wrapper` against `get_image_features` on `picture`, export it as vision.onnx, check
# the graph against it, and write the embedding table and parts.json.
def picture_axis_held(graph, bound):
    "vision.onnx's `pixel_values` with a picture axis a run sets, not one the export fixed."
    (axis,) = [i.type.tensor_type.shape.dim[0] for i in graph.graph.input
               if i.name == "pixel_values"]
    if not axis.dim_param:
        raise ValueError("vision.onnx takes %d picture(s) per run, not up to %d: its picture "
                         "axis came out fixed" % (axis.dim_value, bound))


# The vision tower's attention as onnxruntime's MultiHeadAttention (com.microsoft), not the
# MatMul, Softmax and MatMul torch.onnx writes of the eager one. Eager, every layer holds its
# scores, [pictures, heads, 1024, 1024] in fp32, 48 MiB a picture for SmolVLM2's 12 heads, and
# onnxruntime-genai runs the graph once over every frame of a video (`multi_modal.cpp:810-811`
# at v0.20.0): a convert of SmolVLM2-500M with the eager graph went from a peak RSS of 6,226 MiB
# to 16,561 MiB running it on 64 pictures (2026-12-27). onnxruntime 1.32.0's CPU kernel for
# MultiHeadAttention keeps no score matrix where it takes its flash path: fp32, no mask, bias or
# past input (the nodes here take only q, k and v), `ORT_DISABLE_FLASH_ATTENTION` unset and an
# L2 cache size reported (`multihead_attention.cc:206-221`); otherwise it allocates
# batch × heads × rows × rows (`attention_cpu_base.h:144-145`). One SigLIP layer at SmolVLM2's
# size, 16 pictures, took 981 MiB beside the eager graph's 2,403 on that provider without its
# arena, and the WebGPU plugin 0.6.0 runs it on the GPU (an M5 Pro Mac, 2026-12-28). The tower
# is switched to it after the reference rows are read with eager attention, so the wrapper's
# rows are held to those.
MHA_IMPLEMENTATION = "litetune_mha"
MHA_DOMAIN = "com.microsoft"
_MHA_TABLE = []


def multi_head_attention():
    "Register the attention implementation the tower is switched to, once per process, and "
    "give torch.onnx's translation table for it: a custom op whose eager body is PyTorch's "
    "scaled dot-product attention and whose graph is one MultiHeadAttention node. onnx has no "
    "schema for onnxruntime's contrib operators, so the one onnxscript needs is registered "
    "(the operator's inputs and attributes, onnxruntime's docs/ContribOperators.md)."
    if _MHA_TABLE:
        return _MHA_TABLE[0]
    import onnxscript
    import torch
    from onnx import defs
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    @torch.library.custom_op("litetune::multi_head_attention", mutates_args=())
    def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, num_heads: int,
               scale: float) -> torch.Tensor:
        b, s, e = query.shape

        def split(t):
            return t.reshape(b, s, num_heads, e // num_heads).transpose(1, 2)

        out = torch.nn.functional.scaled_dot_product_attention(
            split(query), split(key), split(value), scale=scale)
        return out.transpose(1, 2).reshape(b, s, e)

    @attend.register_fake
    def _(query, key, value, num_heads, scale):
        return torch.empty_like(query)

    def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0,
                  **kwargs):
        # The wrappers give every patch of a full picture and no mask, as the runtime's
        # processor gives the graph; a mask here would be one the graph does not apply.
        if attention_mask is not None:
            raise ValueError("the vision tower was given an attention mask, which the graph's "
                             "MultiHeadAttention would not apply")
        b, h, s, d = query.shape

        def flat(t):
            return t.transpose(1, 2).reshape(b, s, h * d)

        out = attend(flat(query), flat(key), flat(value), h, float(scaling))
        return out.reshape(b, s, h, d), None

    AttentionInterface.register(MHA_IMPLEMENTATION, attention)
    AttentionMaskInterface.register(MHA_IMPLEMENTATION, sdpa_mask)
    given = defs.OpSchema.FormalParameter
    if not defs.has("MultiHeadAttention", MHA_DOMAIN):
        defs.register_schema(defs.OpSchema(
            "MultiHeadAttention", MHA_DOMAIN, 1,
            inputs=[given("query", "T"), given("key", "T"), given("value", "T")],
            outputs=[given("output", "T")],
            type_constraints=[("T", ["tensor(float)", "tensor(float16)"], "")],
            attributes=[defs.OpSchema.Attribute("num_heads", defs.OpSchema.AttrType.INT, ""),
                        defs.OpSchema.Attribute("scale", defs.OpSchema.AttrType.FLOAT, "")]))
    contrib = onnxscript.values.Opset(MHA_DOMAIN, 1)

    def to_onnx(query, key, value, num_heads: int, scale: float):
        return contrib.MultiHeadAttention(query, key, value, num_heads=num_heads, scale=scale)

    _MHA_TABLE.append({torch.ops.litetune.multi_head_attention.default: to_onnx})
    return _MHA_TABLE[0]


def attention_held(graph):
    "The number of MultiHeadAttention nodes in vision.onnx; refuses a graph with a Softmax "
    "left, which is attention torch.onnx wrote eager, or with no MultiHeadAttention at all."
    ops = [(node.domain, node.op_type) for node in graph.graph.node]
    eager = sum(1 for _, op in ops if op == "Softmax")
    fused = sum(1 for op in ops if op == (MHA_DOMAIN, "MultiHeadAttention"))
    if eager or not fused:
        raise ValueError("vision.onnx has %d Softmax and %d MultiHeadAttention nodes: its "
                         "attention was written eager, holding every layer's scores"
                         % (eager, fused))
    return fused


def vision_parts(spec, model, wrapper, picture, grid, patch, hidden, embedding, text_gap):
    import numpy as np
    import onnx
    import onnxruntime
    import torch
    from onnx import TensorProto, helper

    out = spec["out"]
    cfg = model.config
    patches = to_patches(picture, grid, patch)
    mask = torch.ones(1, grid * grid, dtype=torch.int64)
    shapes = torch.tensor([[grid, grid]])
    with torch.no_grad():
        kwargs = {}
        if hasattr(cfg, "vision_feature_layer"):
            kwargs = {"vision_feature_layer": cfg.vision_feature_layer,
                      "vision_feature_select_strategy": cfg.vision_feature_select_strategy}
        pooled = model.model.get_image_features(spec["picture_input"](picture), **kwargs)
        pooled = pooled.pooler_output
        # transformers 5.27.1 gives SmolVLM2 one tensor per picture.
        if isinstance(pooled, (list, tuple)):
            pooled = torch.cat(list(pooled))
        reference = pooled.reshape(-1, hidden)
        table = multi_head_attention()
        cfg.vision_config._attn_implementation = MHA_IMPLEMENTATION
        wrapped = wrapper(patches, mask, shapes)
    scale = float(wrapped.abs().max()) or 1.0
    wrapper_gap = held("the vision wrapper's rows and get_image_features'",
                       float((reference - wrapped).abs().max()) / scale)
    path = os.path.join(out, "vision.onnx")
    pictures = torch.export.Dim("num_images", max=int(spec["vision_batch"]))
    # Another picture of the same kind: the first mirrored, which random pixels are not.
    second = to_patches(picture.flip(-1), grid, patch)
    # Exported on two pictures, not one: torch.export specializes a dynamic axis whose example
    # size is 1, and `torch.onnx.export` then writes the graph for one picture only
    # (InternVL3-1B-hf's wrapper on a one-picture example, torch.export.export: "You marked
    # num_images as dynamic but your code specialized it to be a constant (1)").
    torch.onnx.export(
        wrapper, (torch.cat([patches, second]), mask.repeat(2, 1), shapes.repeat(2, 1)), path,
        input_names=["pixel_values", "pixel_attention_mask", "spatial_shapes"],
        output_names=["image_features"],
        dynamic_shapes=({0: pictures}, {0: pictures}, {0: pictures}),
        dynamo=True, opset_version=21, external_data=False, custom_translation_table=table)
    graph = onnx.load(path)
    names = [i.name for i in graph.graph.input]
    picture_axis_held(graph, int(spec["vision_batch"]))
    attention_nodes = attention_held(graph)
    # The runtime's LFM2-VL processor hands these two whatever the picture; the graph takes
    # them unused (lfm2_vl_image_processor.cpp:348-353 at v0.20.0). An input the wrapper does not
    # read keeps the exporter's example shape rather than `pictures` (InternVL3-1B's
    # `spatial_shapes` came out [1, 2], and two pictures in one run were refused: "Got invalid
    # dimensions for input: spatial_shapes ... index: 0 Got: 2 Expected: 1", convert onnx of
    # OpenGVLab/InternVL3-1B-hf at 014c0583, 2026-12-28), so one no node reads is declared
    # with the picture axis too.
    read = {name for node in graph.graph.node for name in node.input}
    for name, shape in (("pixel_attention_mask", ["num_images", grid * grid]),
                        ("spatial_shapes", ["num_images", 2])):
        if name not in names:
            graph.graph.input.append(helper.make_tensor_value_info(name, TensorProto.INT64, shape))
        elif name not in read:
            (given,) = [i for i in graph.graph.input if i.name == name]
            given.CopyFrom(helper.make_tensor_value_info(
                name, given.type.tensor_type.elem_type, shape))
    stripped(graph)
    onnx.save(graph, path)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    feeds = {"pixel_values": patches.numpy(), "pixel_attention_mask": mask.numpy(),
             "spatial_shapes": shapes.numpy()}
    graph_rows = session.run(None, feeds)[0]
    graph_gap = held("vision.onnx's rows and the wrapper's",
                     float(np.abs(graph_rows - wrapped.numpy()).max()) / scale)
    run = graph_run(session, grid)
    batch_gap = batch_parity(run, patches.numpy(), second.numpy())
    frames = spec.get("max_frames")
    at_frames = {"vision_rows_at_max_frames": None, "peak_rss_mb_before_max_frames": None,
                 "vision_peak_rss_mb_at_max_frames": None}
    if frames:
        at_frames = max_frames_run(run, int(frames), grid * grid, patch * patch * 3,
                                   int(graph_rows.shape[0]))
    weight = embedding.weight.detach().numpy()
    np.save(os.path.join(out, "embed_weight.npy"), weight.astype(np.float32))
    meta = {
        "image_token_id": int(cfg.image_token_id),
        "patch_size": int(patch),
        "grid": int(grid),
        "hidden_size": int(hidden),
        "tokens_per_picture": int(graph_rows.shape[0]),
        "wrapper_vs_transformers": wrapper_gap,
        "graph_vs_wrapper": graph_gap,
        "text_decoder_vs_checkpoint": text_gap,
        "batch_vs_alone": batch_gap,
        "vision_attention": {"op": "%s.MultiHeadAttention" % MHA_DOMAIN, "nodes": attention_nodes},
        "vision_batch": int(spec["vision_batch"]),
        "max_frames": int(frames) if frames else None,
        **at_frames,
    }
    with open(os.path.join(out, "parts.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return meta


def text_config_of(tc):
    "The text config's fields, for the class the builder reads."
    return {k: v for k, v in tc.to_dict().items() if k not in (
        "architectures", "model_type", "transformers_version", "_name_or_path")}


def smolvlm2_parts(spec):
    import torch
    import transformers

    model = transformers.AutoModelForImageTextToText.from_pretrained(
        spec["model"], dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    tc, vc = cfg.text_config, cfg.vision_config
    patch = vc.patch_size
    grid = vc.image_size // patch
    hidden = tc.hidden_size

    # The text decoder as the Llama it is, for the builder.
    lcfg = transformers.LlamaConfig(**text_config_of(tc))
    lcfg.architectures = ["LlamaForCausalLM"]
    lcfg.tie_word_embeddings = cfg.tie_word_embeddings
    llama = transformers.LlamaForCausalLM(lcfg).eval()
    llama.model.load_state_dict(model.model.text_model.state_dict(), strict=True)
    llama.lm_head.weight.data.copy_(model.lm_head.weight.data)
    save_text(spec, llama, model)

    class Text(torch.nn.Module):
        def forward(self, input_ids):
            hidden_states = model.model.text_model(input_ids=input_ids).last_hidden_state
            return type("Out", (), {"logits": model.lm_head(hidden_states)})

    ids = torch.tensor([[1, 11126, 42, 15876, 49279, 198, 9519, 9531, 42]])
    text_gap = text_parity(Text(), llama, ids)

    vision, connector = model.model.vision_model, model.model.connector
    positions = torch.arange(grid * grid)

    class Vision(torch.nn.Module):
        # The runtime's processor gives each picture as its patches, row by row, each patch's
        # pixels (y, x, channel); every patch of a 512 x 512 picture is real, so the positions
        # are 0 to 1023, which SmolVLMVisionEmbeddings' bucketize gives such a picture.
        def forward(self, pixel_values, pixel_attention_mask, spatial_shapes):
            n = pixel_values.shape[0]
            img = pixel_values.reshape(n, grid, grid, patch, patch, 3).permute(
                0, 5, 1, 3, 2, 4).reshape(n, 3, grid * patch, grid * patch)
            embedded = vision.embeddings.patch_embedding(img).flatten(2).transpose(1, 2)
            embedded = embedded + vision.embeddings.position_embedding(positions)[None]
            hidden_states = vision.encoder(inputs_embeds=embedded).last_hidden_state
            return connector(vision.post_layernorm(hidden_states)).reshape(-1, hidden)

    torch.manual_seed(0)
    picture = torch.rand(1, 3, grid * patch, grid * patch) * 2 - 1
    # SmolVLM's get_image_features takes pictures per prompt: [prompts, pictures, 3, h, w].
    spec = {**spec, "picture_input": lambda x: x[:, None]}
    return vision_parts(spec, model, Vision().eval(), picture, grid, patch, hidden,
                        model.model.text_model.get_input_embeddings(), text_gap)


def internvl3_parts(spec):
    import torch
    import transformers

    model = transformers.AutoModelForImageTextToText.from_pretrained(
        spec["model"], dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    tc, vc = cfg.text_config, cfg.vision_config
    patch = vc.patch_size[0]
    grid = vc.image_size[0] // patch
    hidden = tc.hidden_size

    # The text decoder as the Qwen2 it is, for the builder, with its dynamic rope written as
    # the default one: transformers' dynamic rope recomputes its frequencies only past
    # `max_position_embeddings`, and below it the two are the same (`fast_vlm_export`).
    fields = text_config_of(tc)
    rope = dict(tc.rope_parameters or {})
    if rope.get("rope_type") == "dynamic":
        fields["rope_parameters"] = {"rope_type": "default", "rope_theta": rope["rope_theta"]}
        fields.pop("rope_scaling", None)
    qcfg = transformers.Qwen2Config(**fields)
    qcfg.architectures = ["Qwen2ForCausalLM"]
    qcfg.tie_word_embeddings = False
    qwen = transformers.Qwen2ForCausalLM(qcfg).eval()
    qwen.model.load_state_dict(model.model.language_model.state_dict(), strict=True)
    qwen.lm_head.weight.data.copy_(model.lm_head.weight.data)
    save_text(spec, qwen, model)
    ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]])
    text_gap = text_parity(model, qwen, ids)

    core = model.model

    class Vision(torch.nn.Module):
        # The runtime's processor gives each picture as its patches, row by row, each patch's
        # pixels (y, x, channel): rebuilt, they are the picture `get_image_features` takes.
        def forward(self, pixel_values, pixel_attention_mask, spatial_shapes):
            n = pixel_values.shape[0]
            img = pixel_values.reshape(n, grid, grid, patch, patch, 3).permute(
                0, 5, 1, 3, 2, 4).reshape(n, 3, grid * patch, grid * patch)
            rows = core.get_image_features(
                img, vision_feature_layer=cfg.vision_feature_layer,
                vision_feature_select_strategy=cfg.vision_feature_select_strategy,
            ).pooler_output
            return rows.reshape(-1, hidden)

    torch.manual_seed(0)
    picture = torch.randn(1, 3, grid * patch, grid * patch)
    spec = {**spec, "picture_input": lambda x: x}
    return vision_parts(spec, model, Vision().eval(), picture, grid, patch, hidden,
                        core.language_model.get_input_embeddings(), text_gap)


def embeddings(spec):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    decoder = onnx.load(spec["decoder"], load_external_data=False)
    (embeds,) = [i for i in decoder.graph.input if i.name == "inputs_embeds"]
    elem = embeds.type.tensor_type.elem_type
    dtype = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16}[elem]
    weight = np.load(spec["weight"]).astype(dtype)
    hidden = int(weight.shape[1])
    nodes = [
        helper.make_node("Gather", ["embed_weight", "input_ids"], ["emb"], axis=0),
        helper.make_node("Shape", ["emb"], ["emb_shape"]),
        helper.make_node("Reshape", ["emb", "flat_shape"], ["flat"]),
        helper.make_node("Equal", ["input_ids", "image_token_id"], ["is_image"]),
        helper.make_node("Reshape", ["is_image", "minus_one"], ["is_image_flat"]),
        helper.make_node("NonZero", ["is_image_flat"], ["nonzero"]),
        helper.make_node("Transpose", ["nonzero"], ["index"], perm=[1, 0]),
        helper.make_node("Cast", ["image_features"], ["features"], to=elem),
        helper.make_node("ScatterND", ["flat", "index", "features"], ["scattered"]),
        helper.make_node("Reshape", ["scattered", "emb_shape"], ["inputs_embeds"]),
    ]
    graph = helper.make_graph(
        nodes, "litetune_embeddings",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64,
                                       ["batch_size", "sequence_length"]),
         helper.make_tensor_value_info("image_features", TensorProto.FLOAT,
                                       ["num_image_tokens", hidden])],
        [helper.make_tensor_value_info("inputs_embeds", elem,
                                       ["batch_size", "sequence_length", hidden])],
        [numpy_helper.from_array(weight, "embed_weight"),
         numpy_helper.from_array(np.array([-1, hidden], np.int64), "flat_shape"),
         numpy_helper.from_array(np.array([-1], np.int64), "minus_one"),
         numpy_helper.from_array(np.array(spec["image_token_id"], np.int64), "image_token_id")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, spec["out"])
    return {"dtype": {np.float32: "float32", np.float16: "float16"}[dtype]}


def main(spec):
    if spec["mode"] == "parts":
        return {"smolvlm2": smolvlm2_parts, "internvl3": internvl3_parts}[spec["family"]](spec)
    return embeddings(spec)


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    try:
        answer = {"ok": True, **main(spec)}
    except Exception as exc:
        answer = {"ok": False, "reason": "%s: %s\n%s" % (
            type(exc).__name__, exc, traceback.format_exc()[-1500:])}
    with open(spec["answer"], "w", encoding="utf-8") as f:
        json.dump(answer, f)
"""
)
