"""`convert litertlm` for a π0.5 policy (LeRobot's `pi05`): four LiteRT graphs per recipe.

`convert litertlm --model <π0.5 policy>` lands here, chosen by what the checkpoint is
(`is_pi05_policy`: a LeRobot policy directory whose config.json says type `pi05`, or a tune output
whose litetune.json names that policy), with no flag of its own. The policy is PaliGemma (a SigLIP
tower and Gemma 2B) and a Gemma 300M action expert that attends to the prefix's cached keys and
values (lerobot 0.7.1 `policies/pi05/modeling_pi05.py`, `sample_actions`); the graphs cut it where
LeRobot's own inference cuts it:

- `embed.tflite`: the language model's token embedding, ids (1, W) int32 to (1, W, 2048), the
  table lookup times Gemma's embed scale.
- `vision.tflite`: the SigLIP tower and projector on one camera's preprocessed image (1, 3, 224,
  224) in [-1, 1], to its 256 image tokens (1, 256, 2048). Called once per present camera.
- `prefix.tflite`: Gemma 2B on the prefix (every camera's image tokens, then the prompt's), its pad
  mask and positions, to each layer's keys and values after the rotary embedding, (18, P, 256)
  each: the DynamicCache LeRobot keeps, as tensors.
- `head.tflite`: the action expert on those keys and values, the pad mask, the count of valid
  prefix tokens and the flow-matching noise, the Euler steps unrolled (ten on the published
  checkpoints), to sample_actions' (1, chunk_size, max_action_dim).

The host does what LeRobot does around the model: the preprocessor (normalisation, the state's
256 bins written into the prompt, the PaliGemma tokenizer padding to W, `policy_preprocessor.json`
and its state file copied beside the graphs), the image resize with padding to 224 and `* 2 - 1`,
the prefix assembled from the image tokens and the language embedding with its pad mask and
positions (cumsum of the mask, minus one), the offset of the action tokens' positions (the mask's
sum), and the postprocessor. An empty camera (a checkpoint's `empty_cameras`) is masked out of
every attention, so its image tokens are fed as zeros and the vision graph is not run for it; the
end-to-end parity, which LeRobot runs with its -1 image through the tower, measures what that
changes. convert.json's `interface` records all of it.

W is the policy's own `tokenizer_max_length` (200 on the published checkpoints). LeRobot cuts a
longer prompt without saying so; litetune refuses one (`pi05_refuse_truncation` in every script
that preprocesses).

The rewrites the graphs need are `PATCHES`, applied in the export process only, never to the
policy a user runs. Each graph is compared with what LeRobot computed for it on the same inputs,
as rewritten torch (`patches.effect`) and as LiteRT on the CPU (each recipe's per-graph parity),
and the four end to end, with the host glue above, against LeRobot's `predict_action_chunk` with
the same noise. The parity inputs are `PARITY_INPUTS` seeded observations (random images and
state, an instruction of seeded words) through the policy's own preprocessor. Recipes are
`vla_litert`'s (fp32, fp16, int8, int4 and any quantizer recipe by name), applied to each graph,
with GR00T's int4 selection (`vla_groot.generated`): a fully connected weight whose input
dimension a block of 32 does not divide is written int4 channelwise (SigLIP's MLP, 4304 wide), as
is one with a block whose int4 scale would be 0 in float16; each graph's flatbuffer is audited and
the weights each generated rule chose are recorded in the build check and in convert.json.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NoReturn, TypeGuard

from litetune import devices, envs, int4_gptq, recipes, vla_int4_tune
from litetune import vla_groot as vg
from litetune import vla_litert as vl
from litetune import vla_pi05_script as ps
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import (
    FolderDigest,
    folder_digests,
    local_paths,
    rename_no_replace,
    shareable_name,
)
from litetune.vla_convert import PolicySource, copy_exclusive, resolve_policy
from litetune.vla_convert import _source_block as source_block
from litetune.vla_dataset import (
    CONVERT_RECORD_NAME,
    DIRECTION,
    RECORD_NAME,
    VlaError,
)
from litetune.vla_pi05_verify import CLOSED_LOOP_ACTION_STEPS

logger = logging.getLogger(__name__)

POLICY_TYPE: Final = "pi05"
LABEL: Final = "π0.5"
SCHEMA: Final = "litetune.convert.vla-litert-pi05/1"
FORMAT: Final = vl.FORMAT
COMMAND: Final = vl.COMMAND
SCRIPT_NAME: Final = "vla_pi05_litert_export.py"
GRAPHS: Final = ("embed", "vision", "prefix", "head")
GRAPH_FILES: Final[Mapping[str, str]] = {g: f"{g}.tflite" for g in GRAPHS}
FLOAT_DIR: Final = "_float"
RESERVED: Final = frozenset(n.casefold() for n in (*GRAPH_FILES.values(), CONVERT_RECORD_NAME))
PARITY_INPUTS: Final = 4
PARITY_SEED: Final = 0
# The variants LeRobot's PI05Config takes and the one pair the graphs were written and measured
# for (lerobot 0.7.1 configuration_pi05.py: either may be gemma_300m or gemma_2b).
VLM_VARIANT: Final = "gemma_2b"
EXPERT_VARIANT: Final = "gemma_300m"
# A bound on the whole script, not a measurement of it.
DEFAULT_TIMEOUT_S: Final = 8 * 3600

REQUEST_CHECK: Final = vl.REQUEST_CHECK
ENV_CHECK: Final = vl.ENV_CHECK
OUTPUT_CHECK: Final = vl.OUTPUT_CHECK
EXPORT_CHECK: Final = vl.EXPORT_CHECK
INTERFACE_CHECK: Final = vl.INTERFACE_CHECK
BUILD_CHECK: Final = vl.BUILD_CHECK
PARITY_CHECK: Final = vg.PARITY_CHECK
E2E_CHECK: Final = vg.E2E_CHECK
AUDIT_CHECK: Final = vg.AUDIT_CHECK
FOLDER_CHECK: Final = vl.FOLDER_CHECK
PUBLISH_CHECK: Final = vl.PUBLISH_CHECK
MODEL_PHASES: Final = vg.MODEL_PHASES


class Pi05LitertConvertError(VlaError):
    """A π0.5 `convert litertlm` request that cannot be run as asked; said before anything runs."""


def _json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def is_pi05_policy(path: Path) -> bool:
    """A π0.5 checkpoint: a LeRobot policy directory of type `pi05`, or a VLA tune output whose
    litetune.json names that policy or, naming none, whose policy/ folder is one."""
    if not path.is_dir():
        return False
    record = _json_object(path / RECORD_NAME)
    if record is not None and record.get("direction") == DIRECTION:
        if "policy" in record:
            return record.get("policy") == POLICY_TYPE
        path = path / "policy"
    config = _json_object(path / "config.json")
    return config is not None and config.get("type") == POLICY_TYPE


def config_refusal(config: Mapping[str, Any]) -> str | None:
    """Why `convert litertlm` or `convert onnx` does not export a π0.5 policy with this
    config.json, or None.

    Each refused setting moves work into or out of what the graphs cover in a way no run here
    has checked (lerobot 0.7.1, `policies/pi05/`)."""
    if config.get("type") != POLICY_TYPE:
        return f"the policy's config.json says type {config.get('type')!r}, not {POLICY_TYPE!r}"
    for key, wanted in (
        ("paligemma_variant", VLM_VARIANT),
        ("action_expert_variant", EXPERT_VARIANT),
    ):
        got = config.get(key, wanted)
        if got != wanted:
            return (
                f"the policy's {key} is {got!r}: the graphs are written and measured for "
                f"{VLM_VARIANT} with a {EXPERT_VARIANT} action expert only"
            )
    features = config.get("input_features")
    if not isinstance(features, dict) or not any(
        isinstance(f, dict) and f.get("type") == "VISUAL" for f in features.values()
    ):
        return "the policy's config.json lists no VISUAL input feature; π0.5 needs a camera"
    resolution = config.get("image_resolution", [224, 224])
    if not isinstance(resolution, list) or len(resolution) != 2 or resolution[0] != resolution[1]:
        return f"the policy's image_resolution {resolution!r} is not square"
    if config.get("use_visual_memory") or config.get("use_proprioceptive_memory"):
        return (
            "the policy uses MEM observation memory (use_visual_memory or "
            "use_proprioceptive_memory): its histories enter the prefix in a way the graphs do "
            "not cover"
        )
    rtc = config.get("rtc_config")
    if isinstance(rtc, dict) and rtc.get("enabled", True):
        # RTCConfig.enabled defaults to True (lerobot 0.7.1 policies/rtc/configuration_rtc.py),
        # and PI05Policy.select_action asserts RTC is off (modeling_pi05.py:1489).
        return (
            "the policy enables real-time chunking (rtc_config.enabled): LeRobot's select_action "
            "refuses it, and its guidance is an input the graphs do not take"
        )
    delay = config.get("rtc_training_max_delay", 0)
    if delay is None:
        delay = 0
    if not isinstance(delay, int) or isinstance(delay, bool):
        # PI05Config.rtc_training_max_delay is an int (configuration_pi05.py:79).
        return f"the policy's config.json: rtc_training_max_delay {delay!r} is not an integer"
    if delay > 0:
        return (
            "the policy was trained for real-time chunking (rtc_training_max_delay > 0): its "
            "clean action prefix is an input the graphs do not take"
        )
    if config.get("use_relative_actions"):
        return (
            "the policy sets use_relative_actions: its actions are decoded against the state "
            "outside the graphs, and no export with that has been checked"
        )
    if config.get("use_peft"):
        return (
            "the policy holds a PEFT adapter (use_peft): convert reads a plain policy, which "
            "`tune` writes with the adapter merged"
        )
    # A config without it takes PI05Config's default (lerobot 0.7.1 configuration_pi05.py:89).
    width = config.get("tokenizer_max_length", PI05_TOKENIZER_MAX_LENGTH)
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        return f"the policy's config.json has no usable tokenizer_max_length ({width!r})"
    return None


# The rewrites the conversion needs, in the order the script applies them. Every run measures
# their effect again (`patches.effect`: each rewritten graph in torch against what LeRobot
# computed on the same inputs; `empty_camera` the prefix with an empty camera's tokens zeroed).
PATCHES: Final = (
    {
        "name": "pi05_strict_load",
        "where": "lerobot.policies.pi05.PI05Policy.from_pretrained",
        "why": "it catches a failed state-dict load, prints it, and returns the policy with its "
        "random weights",
        "how": "the policy built from its config in float32 on the CPU, its model.safetensors "
        "through LeRobot's own _convert_openpi_state_dict, loaded with strict=True; "
        "torch.compile and gradient checkpointing off",
        "effect": "a missing or unexpected key stops the load",
    },
    {
        "name": "prefix_cache_as_tensors",
        "where": "PI05Pytorch.sample_actions (the prefix pass with use_cache=True) and "
        "denoise_step (clone_past_key_values)",
        "why": "the prefix's keys and values live in a transformers DynamicCache, which a graph "
        "can neither return nor take",
        "how": "the prefix graph returns every layer's keys and values after the rotary "
        "embedding as (layers, prefix, head_dim) tensors, and the head reads them; the last "
        "layer stops at its keys and values, which is all that is read of it",
        "effect": "the same values",
    },
    {
        "name": "masks_from_the_pad_mask",
        "where": "make_att_2d_masks and prepare_attention_masks_4d (lerobot policies/common/"
        "vla_utils.py)",
        "why": "the 4-D masks are built from boolean tensors by comparisons of cumulative sums",
        "how": "the prefix's mask built in the graph from the float pad mask as its outer "
        "product, (keep - 1) times LeRobot's mask value; the action tokens' mask is the pad "
        "mask over the prefix and 0 over the 50 action tokens, which is what LeRobot's "
        "attention-mask pattern [1, 0, ..., 0] gives; positions are handed in as float32",
        "effect": "the same additive values",
    },
    {
        "name": "attention_3d",
        "where": "GemmaAttention (eager) in both the prefix and the action expert",
        "why": "repeat_kv makes a 5-D expand, and transformers' attention dispatch is not "
        "traceable",
        "how": "attention in explicit (heads, tokens, head_dim) tensors, the one key/value head "
        "broadcast across the eight query heads",
        "effect": "the same arithmetic",
    },
    {
        "name": "time_embedding_constants",
        "where": "PI05Pytorch.embed_suffix (create_sinusoidal_pos_embedding, float64)",
        "why": "the sinusoidal time embedding is computed in float64, which litert-torch "
        "converts with enable_x64 off",
        "how": "each Euler step's embedding computed at export by LeRobot's own function and "
        "folded in as a float32 constant (the head graph's steps are fixed)",
        "effect": "the same values",
    },
    {
        "name": "euler_steps_unrolled",
        "where": "lerobot policies/common/flow_matching.py euler_integrate",
        "why": "the loop runs on the host around denoise_step",
        "how": "num_inference_steps steps of x + dt * v unrolled in the head graph, t from 1 in "
        "steps of -1 / num_inference_steps, as LeRobot's NOISE_AT_ONE schedule",
        "effect": "the same arithmetic",
    },
    {
        "name": "empty_camera_not_encoded",
        "where": "PI05Policy._preprocess_images and PI05Pytorch.embed_prefix",
        "why": "LeRobot runs the vision tower on a -1 image for each empty camera and masks its "
        "tokens out of every attention",
        "how": "the host feeds zeros for an empty camera's tokens and does not run the vision "
        "graph for it",
        "effect": "measured on every run: the prefix with those tokens zeroed against LeRobot's "
        "keys and values at the valid positions (`patches.effect` empty_camera), and end to end",
    },
)

# PI05Config's tokenizer_max_length (lerobot 0.7.1 configuration_pi05.py:89).
PI05_TOKENIZER_MAX_LENGTH: Final = 200
NOT_VERIFIED: Final = vg.NOT_VERIFIED
# Where convert's parity ran, and where verify runs the graphs.
CPU_ONLY: Final = (
    "the parity run used LiteRT's CompiledModel with the CPU accelerator; verify --backend gpu "
    "runs the graphs on LiteRT's GPU accelerator"
)
RANDOM_INPUTS: Final = vg.RANDOM_INPUTS
TOKENIZER_MODEL: Final = (
    "the preprocessor tokenizes with the tokenizer its config names (π0.5: "
    "google/paligemma-3b-pt-224 on the Hub, a gated repository whose licence the Hugging Face "
    "token must have accepted); it is not copied into this folder"
)
TOKENIZER_IN_FOLDER: Final = (
    "the preprocessor tokenizes with the tokenizer the policy carries (LeRobot saved it into the "
    "checkpoint), copied into this folder as {name}/ with the processor files"
)


def tokenizer_limitation(interface: Mapping[str, Any]) -> str:
    """What the folder's limitations say about its tokenizer (`tokenizer_reference`)."""
    if interface.get("tokenizer_source") == "folder":
        return TOKENIZER_IN_FOLDER.format(name=interface.get("tokenizer"))
    return TOKENIZER_MODEL


# A Hub id as LeRobot names a tokenizer: `org/name`, optionally `@revision`
# (lerobot 0.7.1 utils/hub.py split_hub_reference).
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+(@[\w./-]+)?")
TOKENIZER_FINGERPRINT = re.compile(r"[0-9a-f]{64}")


def state_problem(raw: Any) -> str | None:
    """Why the preprocessor would not normalise the state the prompt carries, or None: LeRobot's
    π0.5 tokenizer step digitizes `observation.state` (lerobot 0.7.1 processor_pi05.py), so the
    normalizer must list that key as the state, normalised as the preprocessor's STATE type is
    (`raw_interface_problem` holds that to the config). A STATE-typed feature by another name
    does not count."""
    if not isinstance(raw, dict):
        return "the script's answer has no interface"
    state = raw.get("state_feature")
    normalization = raw.get("normalization")
    if not (isinstance(state, dict) and state.get("key") == "observation.state"):
        return "the policy's preprocessor does not normalise observation.state"
    if state.get("type") != "STATE":
        return f"the policy's preprocessor types observation.state as {state.get('type')!r}"
    if not (isinstance(normalization, dict) and state.get("mode") == normalization.get("STATE")):
        return (
            f"the policy's preprocessor normalises observation.state as {state.get('mode')!r}, "
            "not as its state type"
        )
    return None


def tokenizer_problem(raw: Any, processor_files: Sequence[str]) -> str | None:
    """Why a folder could not name the tokenizer the policy tokenizes with, or None: a Hub id, or
    a folder of the policy's own that its processor files declare, and so the folder carries
    (`tokenizer_reference`), with the tokenizer's fingerprint. A tune output's tokenizer is such a
    folder; naming the path LeRobot resolved it to would name the tuning machine's disk."""
    if not isinstance(raw, dict):
        return "the script's answer has no interface"
    name, where = raw.get("tokenizer"), raw.get("tokenizer_source")
    fingerprint = raw.get("tokenizer_fingerprint")
    if not (isinstance(fingerprint, str) and TOKENIZER_FINGERPRINT.fullmatch(fingerprint)):
        return f"the script's interface has tokenizer_fingerprint {fingerprint!r}"
    if not (isinstance(name, str) and name):
        return "the script's interface names no tokenizer"
    if where == "hub":
        if not _HUB_ID.fullmatch(name):
            return "the policy's tokenizer is neither a Hub id nor a folder of the policy's own"
        return None
    if where == "folder":
        prefix = name.rstrip("/") + "/"
        if name.startswith(("/", ".")) or not any(f.startswith(prefix) for f in processor_files):
            return (
                f"the policy's tokenizer is its folder {name}/, which its processor files do not "
                "declare: the exported folder would not carry it"
            )
        return None
    return f"the script's interface has tokenizer_source {where!r}"


# -- the interface --------------------------------------------------------------------------------

ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("input_ids",),
    "vision": ("image",),
    "prefix": ("prefix_embs", "pad_mask", "position_ids"),
    "head": ("keys", "values", "pad_mask", "offset", "noise"),
}
OUT_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "embed": ("lang_embs",),
    "vision": ("image_embs",),
    "prefix": ("keys", "values"),
    "head": ("actions",),
}

_NUMBERS: Final = (
    "width",
    "tokens_per_image",
    "prefix_length",
    "layers",
    "head_dim",
    "hidden",
    "max_state_dim",
    "max_action_dim",
    "chunk_size",
    "n_action_steps",
    "num_inference_steps",
)


def _positive(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


# The normalization the preprocessor, the postprocessor and the config each say (`pi05_interface`).
NORMALIZATION_FIELDS: Final = (
    "normalization",
    "postprocessor_normalization",
    "config_normalization",
)


def raw_interface_problem(raw: Any) -> str | None:
    """Why the script's interface is not usable, or None."""
    if not isinstance(raw, dict):
        return "the script's answer has no interface"
    for key in _NUMBERS:
        if not _positive(raw.get(key)):
            return f"the script's interface has {key} {raw.get(key)!r}"
    keys, present = raw.get("camera_keys"), raw.get("cameras")
    if not (isinstance(keys, list) and keys and all(isinstance(c, str) for c in keys)):
        return "the script's interface lists no camera keys"
    if not (isinstance(present, list) and present and all(c in keys for c in present)):
        return "the script's interface lists no present camera among its camera keys"
    if keys[: len(present)] != present:
        return "the script's interface does not put the present cameras first"
    if raw["prefix_length"] != len(keys) * raw["tokens_per_image"] + raw["width"]:
        return (
            f"the script's interface has a prefix of {raw['prefix_length']} tokens, not "
            f"{len(keys)} cameras x {raw['tokens_per_image']} + {raw['width']}"
        )
    if not _number(raw.get("pad_token_id")):
        return f"the script's interface has pad_token_id {raw.get('pad_token_id')!r}"
    if not isinstance(raw.get("tokenizer"), str):
        return "the script's interface names no tokenizer"
    norms: dict[str, dict[str, Any]] = {}
    for key in NORMALIZATION_FIELDS:
        value = raw.get(key)
        if not (isinstance(value, dict) and value):
            return f"the script's interface has no usable {key} ({value!r})"
        norms[key] = value
    if "ACTION" not in norms["postprocessor_normalization"]:
        return "the policy's postprocessor does not unnormalize the action"
    # The state reaches the prompt as bins of its normalised value, so the preprocessor must
    # handle it; its mode is held to the config's below with the other types.
    if "STATE" not in norms["normalization"]:
        return "the policy's preprocessor does not normalise the state"
    # Each processor against the config, feature type by feature type, over the types that
    # processor handles; a type the config leaves out is IDENTITY, as in LeRobot's normalizer.
    config = norms["config_normalization"]
    for which in ("normalization", "postprocessor_normalization"):
        differ = {
            t: (m, config.get(t, "IDENTITY"))
            for t, m in norms[which].items()
            if m != config.get(t, "IDENTITY")
        }
        if differ:
            side = "preprocessor" if which == "normalization" else "postprocessor"
            return (
                f"the policy's {side} and its config.json normalise differently ("
                + ", ".join(f"{t}: {a} against {b}" for t, (a, b) in sorted(differ.items()))
                + "): which the policy was trained with is not known"
            )
    return None


def graph_signature_problem(signatures: Any) -> str | None:
    """Why the float graphs' signatures are not the four graphs with their roles, or None."""
    if not isinstance(signatures, dict) or set(signatures) != set(GRAPHS):
        shown = sorted(signatures) if isinstance(signatures, dict) else signatures
        return f"the script reports graphs {shown!r}"
    for g in GRAPHS:
        entry = signatures[g]
        ins = entry.get("inputs") if isinstance(entry, dict) else None
        outs = entry.get("outputs") if isinstance(entry, dict) else None
        if not (isinstance(ins, list) and isinstance(outs, list)):
            return f"the script reports no signature for {g}"
        if len(ins) != len(ROLES[g]) or len(outs) != len(OUT_ROLES[g]):
            return (
                f"{g} takes {len(ins)} input(s) and returns {len(outs)}; the interface has "
                f"{len(ROLES[g])} and {len(OUT_ROLES[g])}"
            )
    return None


INTERFACE_FIELDS: Final = (
    "camera_keys",
    "cameras",
    "empty_cameras",
    "camera_shapes",
    "image_resolution",
    "state_dim",
    "action_dim",
    "max_state_dim",
    "max_action_dim",
    "chunk_size",
    "n_action_steps",
    "num_inference_steps",
    "width",
    "tokens_per_image",
    "prefix_length",
    "layers",
    "head_dim",
    "hidden",
    "tokenizer",
    "tokenizer_source",
    "tokenizer_fingerprint",
    "state_feature",
    "pad_token_id",
    "template",
    *NORMALIZATION_FIELDS,
)


def host_block(raw: Mapping[str, Any]) -> dict[str, str]:
    """The host's part between the graphs, as text: what both runtimes' convert.json say."""
    width, per = raw["width"], raw["tokens_per_image"]
    return {
        "preprocess": "the policy's preprocessor (policy_preprocessor.json beside the graphs) on "
        "one observation: the state normalised and written into the prompt as 256 bins "
        f"(template), the prompt tokenized and right-padded to {width} tokens; a prompt longer "
        f"than {width} tokens is refused, never cut",
        "images": "each camera in camera_keys order: resized with padding to image_resolution "
        "(LeRobot's resize_with_pad_torch) and scaled from [0, 1] to [-1, 1], (1, 3, H, W); an "
        "empty camera (empty_cameras) is not encoded: its image tokens are zeros",
        "prefix_embs": f"each camera's {per} image tokens in camera_keys order, then embed's "
        f"language embedding: (1, prefix_length, hidden)",
        "pad_mask": f"float32 (1, prefix_length): each camera's 1 (present) or 0 (empty) "
        f"repeated over its {per} tokens, then the prompt's attention mask",
        "position_ids": "float32 (1, prefix_length): cumsum(pad_mask) - 1",
        "offset": "float32 (1,): sum(pad_mask), where the action tokens' positions start",
        "noise": "the flow-matching start at t = 1, standard normal, (1, chunk_size, "
        "max_action_dim); the same noise gives the same actions",
        "actions": "actions[:, :, :action_dim] is the chunk LeRobot's predict_action_chunk "
        "returns, before the postprocessor (policy_postprocessor.json). How many of its actions "
        "a robot runs before the next chunk is the host's: n_action_steps is the checkpoint's "
        "own value, closed_loop_n_action_steps the one verify's LIBERO closed loop runs "
        "(LeRobot's LIBERO setting for π0.5)",
    }


def interface_block(raw: Mapping[str, Any], signatures: Mapping[str, Any]) -> dict[str, Any]:
    """convert.json's `interface`: each graph's file, inputs and outputs with their roles, and
    the host glue that joins them."""
    graphs = {}
    for g in GRAPHS:
        graphs[g] = {
            "file": GRAPH_FILES[g],
            "signature": vl.SIGNATURE,
            "inputs": [
                {**e, "role": r} for e, r in zip(signatures[g]["inputs"], ROLES[g], strict=True)
            ],
            "outputs": [
                {**e, "role": r}
                for e, r in zip(signatures[g]["outputs"], OUT_ROLES[g], strict=True)
            ],
            "calls": "once per present camera" if g == "vision" else "once per observation",
        }
    return {
        "policy": POLICY_TYPE,
        "graphs": graphs,
        "order": list(GRAPHS),
        **{k: raw.get(k) for k in INTERFACE_FIELDS},
        "closed_loop_n_action_steps": CLOSED_LOOP_ACTION_STEPS,
        "host": host_block(raw),
    }


def interface_check(raw: Mapping[str, Any]) -> Check:
    return Check.passed(
        INTERFACE_CHECK,
        f"{len(raw['cameras'])} camera(s) and {len(raw['camera_keys']) - len(raw['cameras'])} "
        f"empty one(s) of {raw['tokens_per_image']} tokens, prompts padded to {raw['width']} "
        f"tokens, a prefix of {raw['prefix_length']}, actions {raw['chunk_size']}x"
        f"{raw.get('action_dim')} of {raw['chunk_size']}x{raw['max_action_dim']} after "
        f"{raw['num_inference_steps']} Euler steps",
    )


# -- verdicts on the script's answer --------------------------------------------------------------

_STATS: Final = ("max_abs", "mean_abs", "reference_mean_abs")


def _stats_problem(block: Any) -> str | None:
    if not isinstance(block, dict) or not all(_number(block.get(k)) for k in _STATS):
        return "the parity block does not say what it compared"
    if not isinstance(block.get("finite"), bool):
        return "the parity block does not say whether LiteRT's outputs are finite"
    return None


# fp32 is the float policy rewritten, not an approximation of it: chained against LeRobot's
# predict_action_chunk on v044 it measured mean |Δ| 2.4e-6 (LiteRT) and 3.0e-6 (ONNX) of the mean
# |action|, the ONNX chain's cosine 1 - 1e-11 (2026-12-24, MEASUREMENTS.md *A robot policy: π0.5
# in LIBERO*). A rewrite that changes the policy's function moves it by far more than these bounds,
# which stop an fp32 that does: a lower recipe is recorded, not gated.
FP32_MAX_RELATIVE_MEAN: Final = 1e-3
FP32_MIN_COSINE: Final = 0.9999


def fp32_problem(
    recipe: str, block: Mapping[str, Any], cosine_required: bool = False
) -> str | None:
    """Why an fp32 chain is not the policy's function, or None (any other recipe: None). A name
    is the recipe it stands for (`vla_litert.resolve`): "none" is fp32's too.
    `cosine_required` for ONNX, whose chain carries a cosine (vla_pi05_onnx.onnx_e2e)."""
    if vl.resolve(recipe) != recipes.NO_QUANTIZATION:
        return None
    reference = block.get("reference_mean_abs")
    if not _number(reference) or reference <= 0:
        return "the chained parity has no reference mean |action| to hold fp32 to"
    relative = block["mean_abs"] / reference
    if relative > FP32_MAX_RELATIVE_MEAN:
        return (
            f"fp32's chained mean |Δ| is {relative:.3g} of the mean |action|, over "
            f"{FP32_MAX_RELATIVE_MEAN:g}: the graphs are not the policy's function"
        )
    # ONNX's chain carries a cosine (vla_pi05_onnx.onnx_e2e), and its fp32 must have a finite one;
    # LiteRT's does not, and its fp32 is held to the mean |Δ| above alone.
    cosine = block.get("cosine")
    if cosine is None and not cosine_required:
        return None
    if not (_number(cosine) and math.isfinite(cosine)):
        return f"fp32's chained cosine is not a finite number ({cosine!r})"
    if cosine < FP32_MIN_COSINE:
        return (
            f"fp32's chained cosine is {cosine:.6f}, under {FP32_MIN_COSINE}: the graphs are not "
            "the policy's function"
        )
    return None


def raw_check(name: str, block: Mapping[str, Any]) -> Check | None:
    """The chain's actions in robot units (`raw`, both chunks through the policy's
    postprocessor) as a check when they stop the recipe, or None: what a robot would be sent
    must be finite on both sides, whatever the normalized chunk was."""
    raw = block.get("raw")
    if not isinstance(raw, dict) or not all(_number(raw.get(k)) for k in ("max_abs", "mean_abs")):
        return Check.unchecked(name, "the chained parity has no comparison in robot units")
    if raw.get("reference_finite") is not True:
        return Check.unchecked(name, "LeRobot's actions in robot units are not finite")
    if raw.get("finite") is not True or not all(
        math.isfinite(raw[k]) for k in ("max_abs", "mean_abs")
    ):
        return Check.failed(name, "the chained graphs' actions in robot units are not finite")
    return None


def e2e_verdict(recipe: str, block: Any) -> Check:
    """The four graphs chained with the host glue against LeRobot's predict_action_chunk."""
    name = E2E_CHECK.format(recipe=recipe)
    problem = _stats_problem(block)
    if problem:
        return Check.unchecked(name, problem)
    assert isinstance(block, dict)
    if block.get("reference_finite") is not True:
        return Check.unchecked(name, "LeRobot's actions are not finite")
    if not block["finite"] or not all(math.isfinite(block[k]) for k in ("max_abs", "mean_abs")):
        return Check.failed(name, "the chained graphs returned actions that are not finite")
    stopped = raw_check(name, block)
    if stopped is not None:
        return stopped
    off = fp32_problem(recipe, block)
    if off is not None:
        return Check.failed(name, off)
    return Check.passed(
        name,
        f"embed, vision, prefix and head chained in LiteRT on the CPU against LeRobot's "
        f"predict_action_chunk, same noise, {block.get('probe_inputs')} seeded observations: "
        f"max |Δ| {block['max_abs']:.3g}, mean |Δ| {block['mean_abs']:.3g} over the normalized "
        f"chunk (mean |action| {block['reference_mean_abs']:.3g}); "
        + (
            f"fp32 held to mean |Δ| within {FP32_MAX_RELATIVE_MEAN:g} of it"
            if vl.resolve(recipe) == recipes.NO_QUANTIZATION
            else "recorded, no threshold"
        ),
    )


def _phase_check(name: str, answer: Mapping[str, Any], what: str) -> Check:
    phase = answer.get("phase")
    reason = vl._reason(answer.get("reason"))
    if phase in MODEL_PHASES:
        return Check.failed(name, f"{what} stopped at {phase}: {reason}")
    return Check.unchecked(name, f"{what} stopped at {phase!r}, not at the policy: {reason}")


# -- the request and the result -------------------------------------------------------------------


def stage_env(request: vl.VlaLitertExportRequest) -> envs.StageEnv:
    return request.env if request.env is not None else envs.VLA_PI05


@dataclass
class Pi05LitertExport:
    """One recipe: its checks, and the folder when it was published."""

    recipe: str
    checks: CheckSet
    folder: Path | None = None
    files: FolderDigest | None = None
    graphs: Mapping[str, Any] | None = None
    e2e: Mapping[str, Any] | None = None
    # How the int4 recipe's weights were made (`vl.int4_record`); None for any other recipe.
    int4: dict[str, Any] | None = None

    @property
    def recipe_name(self) -> str:
        return vl.resolve(self.recipe)

    @property
    def published(self) -> bool:
        return self.folder is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "recipe": self.recipe,
            "recipe_name": self.recipe_name,
            "outcome": self.checks.outcome.value,
            "published": self.published,
            "folder": str(self.folder) if self.folder is not None else None,
            "shipped_bytes": self.files.total_bytes if self.files is not None else None,
            "files": self.files.as_dict() if self.files is not None else None,
            "graphs": dict(self.graphs) if self.graphs is not None else None,
            "e2e": dict(self.e2e) if self.e2e is not None else None,
            "int4_weights": self.int4,
            "checks": self.checks.as_dict(),
            "verified": False,
        }


@dataclass
class Pi05LitertExportResult:
    request: vl.VlaLitertExportRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:litertlm:vla:pi05"))
    interface: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    patches: dict[str, Any] | None = None
    probes: list[Any] | None = None
    threads: devices.CpuThreads | None = None
    exports: list[Pi05LitertExport] = field(default_factory=list)
    not_attempted: tuple[str, ...] = ()
    limitations: list[str] = field(default_factory=list)
    seconds: dict[str, Any] = field(default_factory=dict)
    float_bytes: dict[str, Any] | None = None
    peak_rss_bytes: int | None = None
    policy: str = POLICY_TYPE
    # The split GPTQ calibrates the int4 recipe on, or why there is none (`vl.calibration_for`).
    calibration: vl.Calibration | None = None

    @property
    def outcome(self) -> Outcome:
        every = CheckSet(name="all", checks=list(self.checks.checks))
        for export in self.exports:
            every.checks.extend(export.checks.checks)
        return every.outcome

    def as_dict(self) -> dict[str, Any]:
        env = stage_env(self.request)
        return {
            "schema": SCHEMA,
            "direction": DIRECTION,
            "format": FORMAT,
            "kind": FORMAT,
            "verified": False,
            "outcome": self.outcome.value,
            "policy": self.policy,
            "interface": self.interface,
            "source": self.source,
            "versions": self.versions,
            "patches": self.patches,
            "probes": self.probes,
            "parity_threads": self.threads.as_dict() if self.threads is not None else None,
            "float_bytes": self.float_bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "calibration": self.calibration.as_dict() if self.calibration is not None else None,
            "exports": [e.as_dict() for e in self.exports],
            "not_attempted": list(self.not_attempted),
            "request": {
                **self.request.as_dict(),
                "environment": {"name": env.name, "identity": env.identity},
            },
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
        }


class _RecipeStopped(Exception):
    """One recipe stopped; its check is already recorded."""


def _add(checks: CheckSet, events: EventStream, check: Check) -> Check:
    checks.add(check)
    events.check(check)
    return check


def _stop(checks: CheckSet, events: EventStream, check: Check) -> NoReturn:
    _add(checks, events, check)
    raise _RecipeStopped(check.name)


def _stopped(
    result: Pi05LitertExportResult, events: EventStream, check: Check
) -> Pi05LitertExportResult:
    _add(result.checks, events, check)
    result.not_attempted = tuple(result.request.recipes)
    events.stage_finished(result.outcome.value, attempted=0)
    return result


@dataclass(frozen=True)
class _Staging:
    root: Path

    def out(self, recipe: str) -> Path:
        return self.root / recipe

    @property
    def float_dir(self) -> Path:
        return self.root / FLOAT_DIR

    @property
    def gptq_float_dir(self) -> Path:
        return self.root / vl.GPTQ_FLOAT_DIR

    @property
    def script(self) -> Path:
        return self.root / SCRIPT_NAME

    @property
    def spec(self) -> Path:
        return self.root / "spec.json"

    @property
    def answer(self) -> Path:
        return self.root / "answer.json"


def script_spec(
    request: vl.VlaLitertExportRequest,
    source: PolicySource,
    staging: _Staging,
    threads: int,
    calibration: vl.Calibration | None = None,
) -> dict[str, Any]:
    """What the script is told: the policy, each recipe's rules and folder, the parity draw.
    With a split to calibrate on, the int4 recipe also names the readback rules its GPTQ graphs
    are quantized with, and the script writes those graphs into `gptq_float_dir`; without one
    int4 is the rules alone, rounded to nearest."""
    cal = (
        vl.calibration_spec(calibration, source.policy_dir, request.timeout_s)
        if calibration is not None
        else None
    )
    # The LLM's readback rules without its output-projection rule (`vl.readback_rules`), as the
    # report records them.
    readback = vl.readback_rules(staging.root)
    return {
        "policy": str(source.policy_dir.absolute()),
        "float_dir": str(staging.float_dir),
        "gptq_float_dir": str(staging.gptq_float_dir),
        "calibration": cal,
        "recipes": [
            {
                "name": recipe,
                "resolved": vl.resolve(recipe),
                "quantizer": vl.quantizer_argument(recipe),
                "generated": vg.generated(recipe),
                "out_dir": str(staging.out(recipe)),
                "weight_block": vl.INT4_BLOCK,
                "gptq": (
                    {"readback": str(readback), "off_grid_rule": vl.off_grid_rule()}
                    if vl.gptq_applies(recipe) and cal is not None and readback is not None
                    else None
                ),
            }
            for recipe in request.recipes
        ],
        "probe_inputs": PARITY_INPUTS,
        "seed": PARITY_SEED,
        "threads": threads,
        # GPTQ and its calibration on request.threads, which convert leaves unset: every core
        # (`with_gptq_threads`);
        # `threads` is the LiteRT parity runs', one on an SME2 host
        # (`devices.runtime_cpu_threads`).
        "gptq_threads": request.threads or os.cpu_count() or 1,
        "answer": str(staging.answer),
    }


# -- the run --------------------------------------------------------------------------------------


def run_pi05_litert_export(
    request: vl.VlaLitertExportRequest, events: EventStream | None = None
) -> Pi05LitertExportResult:
    """Export, check and publish every requested recipe of a π0.5 policy. Raises nothing about
    the policy: every refusal and failure is a check in the result, and a recipe is published
    only when its own checks passed."""
    envs.forget_reported_drops()
    events = events or EventStream(echo_json=False)
    events.stage_started(
        "convert-litertlm-vla-pi05", model=request.model, recipes=list(request.recipes)
    )
    result = Pi05LitertExportResult(request=request)
    env = stage_env(request)
    if not env.ready:
        refusal = env.refusal()
        if refusal:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refusal))
    source, refused = resolve_policy(Path(request.model), COMMAND, RESERVED)
    if refused or source is None:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, refused or "not π0.5"))
    if any(vl.gptq_applies(r) for r in request.recipes):
        try:
            vla_int4_tune.tuning_spec(request.timeout_s)
        except devices.DeviceSettingError as exc:
            return _stopped(result, events, Check.unchecked(REQUEST_CHECK, str(exc)))
        try:
            result.calibration = vl.calibration_for(request)
        except VlaError as exc:
            return _stopped(
                result,
                events,
                Check.unchecked(REQUEST_CHECK, f"{vl.FROM_FLAG} is not a VLA split: {exc}"),
            )
    elif request.calibration_data is not None:
        return _stopped(
            result,
            events,
            Check.unchecked(
                REQUEST_CHECK,
                f"{vl.FROM_FLAG} is read by the int4 recipe, whose weights GPTQ computes; none "
                f"of {', '.join(request.recipes)} is int4",
            ),
        )
    for recipe in request.recipes:
        target = request.dir_for(recipe)
        if target.exists() or target.is_symlink():
            return _stopped(
                result,
                events,
                Check.unchecked(
                    REQUEST_CHECK,
                    f"{target} already exists; nothing is written over it. Use another "
                    "--output-dir",
                ),
            )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK,
            f"{LABEL} policy ({shareable_name(request.model)}), recipes "
            + ", ".join(
                r if vl.resolve(r) == r else f"{r} ({vl.resolve(r)})" for r in request.recipes
            ),
        ),
    )
    try:
        result.source = source_block(source)
    except OSError as exc:
        logger.exception("could not hash the policy files of %s", source.policy_dir)
        return _stopped(
            result,
            events,
            Check.unchecked(REQUEST_CHECK, f"the policy's files could not be read: {exc}"),
        )
    try:
        for recipe in request.recipes:
            vl.definition_of(recipe)
    except recipes.RecipeDefinitionError as exc:
        return _stopped(result, events, Check.unchecked(REQUEST_CHECK, str(exc)))
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return _stopped(
            result, events, Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}")
        )
    if not env.ready:
        return _stopped(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"),
        )
    _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))
    int4_stop: Check | None = None
    dropped: tuple[str, ...] = ()
    if result.calibration is not None:
        result.calibration = vl.training_calibration(
            result.calibration,
            source.policy_dir,
            request.output_dir,
            events,
            request.auto_provision,
        )
        int4_stop = vl.int4_refusal(result.calibration, flag=True)
        if int4_stop is not None:
            # int4 alone is dropped: the run's other recipes are converted as usual.
            kept = vl.without_int4(request.recipes, int4_stop)
            if not kept:
                return _stopped(result, events, int4_stop)
            dropped = tuple(r for r in request.recipes if r not in kept)
            request = dataclasses.replace(request, recipes=kept)
    result.threads = devices.runtime_cpu_threads(request.threads or os.cpu_count() or 1)
    said = result.threads.limitation("the parity runs")
    if said:
        result.limitations.append(said.replace("LiteRT-LM", "LiteRT"))
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        staging = _Staging(request.output_dir / f".vla-litert-pi05.partial-{os.getpid()}")
        staging.root.mkdir()
    except OSError as exc:
        logger.exception("could not make the output folder %s", request.output_dir)
        return _stopped(
            result,
            events,
            Check.unchecked(OUTPUT_CHECK, f"{request.output_dir} could not be made: {exc}"),
        )
    try:
        answer = _run_script(request, result, source, staging, events)
        if answer is not None:
            for recipe in request.recipes:
                export = Pi05LitertExport(
                    recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:pi05:{recipe}")
                )
                result.exports.append(export)
                _finish_one(request, result, source, export, answer, staging, events)
        else:
            result.not_attempted = tuple(request.recipes)
    finally:
        if staging.root.exists():
            try:
                shutil.rmtree(staging.root)
            except OSError as exc:
                logger.exception("the staging folder %s was not removed", staging.root)
                result.limitations.append(
                    f"the staging folder {staging.root} was not removed: {exc}"
                )
    for recipe in dropped:
        export = Pi05LitertExport(
            recipe=recipe, checks=CheckSet(name=f"convert:litertlm:vla:pi05:{recipe}")
        )
        assert int4_stop is not None
        _add(export.checks, events, int4_stop)
        result.exports.append(export)
    events.stage_finished(result.outcome.value, attempted=len(result.exports))
    return result


def _run_script(
    request: vl.VlaLitertExportRequest,
    result: Pi05LitertExportResult,
    source: PolicySource,
    staging: _Staging,
    events: EventStream,
) -> dict[str, Any] | None:
    assert result.threads is not None
    env = stage_env(request)
    staging.script.write_text(PI05_EXPORT_SCRIPT, encoding="utf-8")
    # The GPTQ arithmetic, imported by the script from beside it (`int4_gptq.CORE_FILE`).
    shutil.copyfile(int4_gptq.CORE_FILE, staging.root / int4_gptq.CORE_FILE.name)
    spec = script_spec(request, source, staging, result.threads.used or 1, result.calibration)
    staging.spec.write_text(json.dumps(spec), encoding="utf-8")
    events.note(
        f"exporting {', '.join(request.recipes)} to LiteRT (four graphs) in {env.name}",
        recipes=list(request.recipes),
    )
    started = time.monotonic()
    said = "no stderr"

    def unchecked(detail: str) -> None:
        _add(result.checks, events, Check.unchecked(EXPORT_CHECK, detail))

    def ended(detail: str) -> dict[str, Any] | None:
        # A script that ended during a recipe, GPTQ or int4's build leaves the answer it wrote after
        # its last recipe: the recipes answered are kept, the others not built, int4 GPTQ
        # unfinished. One that ended after its final answer was in place leaves that answer
        # (`vl.answer_before_gptq`). Either is checked as usual.
        kept = vl.answer_before_gptq(staging.answer, detail, [e["name"] for e in spec["recipes"]])
        if kept is None:
            unchecked(detail)
        else:
            events.note(f"the export script did not end normally ({detail}); its answer is checked")
        return kept

    try:
        proc = env.run(
            ["python", str(staging.script), str(staging.spec)], timeout=request.timeout_s
        )
    except subprocess.TimeoutExpired:
        result.seconds["script"] = round(time.monotonic() - started, 3)
        answer = ended(f"no result within {request.timeout_s}s")
    except OSError as exc:
        logger.exception("the export script could not be started")
        unchecked(f"the export script could not be started: {type(exc).__name__}: {exc}")
        return None
    else:
        result.seconds["script"] = round(time.monotonic() - started, 3)
        said = envs.masked_tail((proc.stderr or "").strip(), 600) or "no stderr"
        reading = read_returncode(proc.returncode)
        if not reading.conclusive:
            answer = ended(f"{reading.describe('the export script')}: {said}")
        elif proc.returncode != 0:
            answer = ended(f"the export script exited {proc.returncode}: {said}")
        else:
            try:
                answer = json.loads(staging.answer.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                unchecked(f"the export script exited 0 with no readable answer ({exc}): {said}")
                return None
            if not isinstance(answer, dict):
                # JSON null included: it is no answer, and no `ended` said why.
                unchecked(f"the export script's answer is not an object: {said}")
                return None
    if answer is None:
        # `ended` recorded why there is none.
        return None
    versions = answer.get("versions")
    result.versions = dict(versions) if isinstance(versions, dict) else None
    patches = answer.get("patches")
    if isinstance(patches, dict):
        result.patches = {
            "applied": [dict(p) for p in PATCHES],
            "counts": patches.get("counts"),
            "effect": patches.get("effect"),
        }
    probes = answer.get("probes")
    result.probes = list(probes) if isinstance(probes, list) else None
    if _positive(answer.get("peak_rss_bytes")):
        result.peak_rss_bytes = answer["peak_rss_bytes"]
    if answer.get("ok") is not True:
        _add(result.checks, events, _phase_check(EXPORT_CHECK, answer, "the export"))
        return None
    raw = answer.get("interface")
    problem = (
        raw_interface_problem(raw)
        or graph_signature_problem(answer.get("signatures"))
        or tokenizer_problem(raw, source.processor_files)
        or state_problem(raw)
    )
    if problem or not isinstance(raw, dict):
        unchecked(problem or "no interface")
        return None
    seconds = answer.get("export_seconds")
    if isinstance(seconds, dict):
        result.seconds["export_float"] = {k: v for k, v in seconds.items() if _number(v)}
    floats = answer.get("float_bytes")
    result.float_bytes = dict(floats) if isinstance(floats, dict) else None
    _add(
        result.checks,
        events,
        Check.passed(
            EXPORT_CHECK,
            f"litert_torch.convert of {', '.join(GRAPHS)} with {len(PATCHES)} rewrites"
            + (
                f" in {sum(seconds.values()):.0f}s"
                if isinstance(seconds, dict) and all(_number(v) for v in seconds.values())
                else ""
            ),
        ),
    )
    result.interface = interface_block(raw, answer["signatures"])
    _add(result.checks, events, interface_check(raw))
    return answer


def _finish_one(
    request: vl.VlaLitertExportRequest,
    result: Pi05LitertExportResult,
    source: PolicySource,
    export: Pi05LitertExport,
    answer: Mapping[str, Any],
    staging: _Staging,
    events: EventStream,
) -> None:
    recipe = export.recipe
    try:
        unbuilt = (
            vl.unbuilt_int4(recipe, answer, result.calibration) if vl.gptq_applies(recipe) else None
        )
        if unbuilt is not None:
            # No file for an int4 GPTQ did not finish: its reason is the recipe's check.
            export.int4 = unbuilt
            _stop(
                export.checks,
                events,
                vl.int4_verdict(recipe, unbuilt, ", ".join(GRAPH_FILES.values())),
            )
        out, got = _built(export, answer, staging, events)
        graphs = got.get("graphs")
        if not isinstance(graphs, dict):
            _stop(
                export.checks,
                events,
                Check.unchecked(BUILD_CHECK.format(recipe=recipe), "no per-graph answer"),
            )
        export.graphs = graphs
        export.e2e = got.get("e2e") if isinstance(got.get("e2e"), dict) else None
        if vl.gptq_applies(recipe):
            export.int4 = vl.int4_record(got, result.calibration)
            held = vl.int4_verdict(recipe, export.int4, ", ".join(GRAPH_FILES.values()))
            if held.outcome is not Outcome.PASSED:
                _stop(export.checks, events, held)
            _add(export.checks, events, held)
        assert result.interface is not None
        listed = answer.get("embed_ops")
        embed_ops: list[str] = [str(op) for op in listed] if isinstance(listed, list) else []
        verdicts = []
        for g in GRAPHS:
            entry = graphs.get(g)
            block: dict[str, Any] = entry if isinstance(entry, dict) else {}
            verdicts.append(vg.graph_audit_verdict(recipe, g, block.get("dtype_audit"), embed_ops))
            verdicts.append(vg.graph_parity_verdict(recipe, g, block, result.interface))
        verdicts.append(e2e_verdict(recipe, export.e2e))
        for check in verdicts:
            if check.outcome is not Outcome.PASSED:
                _stop(export.checks, events, check)
            _add(export.checks, events, check)
        for name in source.processor_files:
            copy_exclusive(source.policy_dir / name, out / name)
        needles = local_paths(
            request.model,
            source.policy_dir,
            staging.root,
            request.output_dir,
            *(result.calibration.local() if result.calibration is not None else ()),
        )
        files, leaks = folder_digests(out, needles)
        if leaks:
            _stop(
                export.checks,
                events,
                Check.failed(
                    FOLDER_CHECK.format(recipe=recipe),
                    f"{', '.join(sorted(leaks))} name a local path; nothing was published",
                ),
            )
        _add(
            export.checks,
            events,
            Check.passed(
                FOLDER_CHECK.format(recipe=recipe), f"{len(files)} files, no local path in any"
            ),
        )
        report = folder_report(request, result, export, got, files, needles)
        _publish(request, export, events, out, files, report, needles)
    except _RecipeStopped:
        pass
    except Exception as exc:  # noqa: BLE001 -- one recipe's fault must not lose the others'
        logger.exception("finishing %s stopped", recipe)
        _add(
            export.checks,
            events,
            Check.unchecked(
                FOLDER_CHECK.format(recipe=recipe),
                f"{type(exc).__name__}: {exc}; nothing published",
            ),
        )


def _built(
    export: Pi05LitertExport, answer: Mapping[str, Any], staging: _Staging, events: EventStream
) -> tuple[Path, Mapping[str, Any]]:
    name = BUILD_CHECK.format(recipe=export.recipe)
    built = answer.get("recipes")
    got = built.get(export.recipe) if isinstance(built, dict) else None
    if not isinstance(got, dict):
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"the export script's answer says nothing of {export.recipe}"),
        )
    if got.get("ok") is not True:
        _stop(export.checks, events, _phase_check(name, got, export.recipe))
    out = staging.out(export.recipe)
    missing = [f for f in GRAPH_FILES.values() if not (out / f).is_file()]
    if missing:
        _stop(
            export.checks,
            events,
            Check.failed(name, f"the script reported {export.recipe} and wrote no {missing}"),
        )
    resolved = export.recipe_name
    how = (
        "litert_torch.convert, no quantization"
        if resolved == recipes.NO_QUANTIZATION
        else f"litert-quantizer {resolved} ({vl.source_of(export.recipe)} recipe) of each "
        "float graph"
    )
    given = got.get("graphs")
    graphs: dict[str, Any] = given if isinstance(given, dict) else {}
    chosen = [
        f"{g} {one.get('weights')} {one.get('select')} ({one.get('weight_shapes')})"
        for g, block in graphs.items()
        if isinstance(block, dict) and isinstance(block.get("generated"), list)
        for one in block["generated"]
        if isinstance(one, dict) and _positive(one.get("weights"))
    ]
    if chosen:
        how += f"; weights chosen by the generated rules: {', '.join(chosen)}"
    # How the VLA int4's weights were made is `vl.int4_verdict`'s check; another block-32 int4
    # asked for by name is rounded to nearest, and its pass says so.
    caveat = vl.named_int4_caveat(resolved)
    _add(export.checks, events, dataclasses.replace(Check.passed(name, how), caveat=caveat))
    return out, got


def folder_report(
    request: vl.VlaLitertExportRequest,
    result: Pi05LitertExportResult,
    export: Pi05LitertExport,
    got: Mapping[str, Any],
    files: FolderDigest,
    needles: Sequence[bytes],
) -> dict[str, Any]:
    """The convert.json written into a recipe's folder, with no local path in it."""

    def local(text: str) -> bool:
        return any(n in text.encode("utf-8") for n in needles)

    shareable = [t for t in result.limitations if not local(t)]
    limitations = [
        NOT_VERIFIED,
        CPU_ONLY,
        RANDOM_INPUTS,
        tokenizer_limitation(result.interface or {}),
        *shareable,
    ]
    by_gptq = export.int4 is not None and export.int4.get("method") == int4_gptq.GPTQ
    if export.int4 is not None and not by_gptq:
        limitations.append(
            "int4 weights were rounded to nearest, not computed by GPTQ: "
            + str(vl._no_local(export.int4.get("reason"), needles))
        )
    if len(shareable) < len(result.limitations):
        limitations.append(vl.PATH_LEFT_OUT)
    checks = [*result.checks.checks, *export.checks.checks]
    so_far = CheckSet(name="so far", checks=list(checks))
    given = got.get("graphs")
    graphs: dict[str, Any] = given if isinstance(given, dict) else {}
    seconds = dict(result.seconds)
    if _number(got.get("seconds")):
        seconds["recipe"] = float(got["seconds"])
    env = stage_env(request)
    said = (export.int4 or {}).get("off_grid")
    off_grid: dict[str, Any] = said if by_gptq and isinstance(said, dict) else {}
    return {
        "schema": SCHEMA,
        "direction": DIRECTION,
        "format": FORMAT,
        "kind": FORMAT,
        "policy": POLICY_TYPE,
        "recipe": export.recipe,
        "recipe_name": export.recipe_name,
        "recipe_source": vl.source_of(export.recipe),
        "recipe_rules": {
            g: vl.recipe_rules(
                export.recipe,
                (graphs.get(g) or {}).get("generated"),
                readback=by_gptq and g in off_grid,
                off_grid=off_grid.get(g),
            )
            for g in GRAPHS
        },
        "verified": False,
        "outcome": so_far.outcome.value,
        "checks": [
            {
                k: vl.PATH_LEFT_OUT if k in ("detail", "caveat") and local(v) else v
                for k, v in c.as_dict().items()
            }
            for c in checks
        ],
        "checks_note": vl.PUBLISH_WHERE,
        "interface": result.interface,
        "source": result.source,
        "exporter": {
            "litert_torch_convert": {"enable_x64": False, "signature": vl.SIGNATURE},
            "quantizer": (
                None
                if export.recipe_name == recipes.NO_QUANTIZATION
                else {"package": "litert-quantizer", "recipe": export.recipe_name}
            ),
        },
        "patches": result.patches,
        "parity": {
            "graphs": {g: (graphs.get(g) or {}).get("parity") for g in GRAPHS},
            "e2e": got.get("e2e"),
            "probes": result.probes,
            "seed": PARITY_SEED,
            "threads": got.get("threads"),
            "runtime": "ai-edge-litert CompiledModel, HardwareAccelerator.CPU",
            "reference": "LeRobot's own modules and predict_action_chunk, torch CPU float32",
        },
        "dtype_audit": {g: (graphs.get(g) or {}).get("dtype_audit") for g in GRAPHS},
        "generated_rule": {g: (graphs.get(g) or {}).get("generated") for g in GRAPHS},
        # How many fully connected ops each graph's rank-2 rewrite changed (`RANK2_FC_SOURCE`);
        # verify on Linux's GPU reads it to tell a rewritten int4 folder from an earlier one.
        "rank2_fully_connected": {
            g: (graphs.get(g) or {}).get("rank2_fully_connected") for g in GRAPHS
        },
        "int4_weights": vl._no_local(export.int4, needles) if export.int4 is not None else None,
        "files": files.as_dict(),
        "shipped_bytes": files.total_bytes,
        "versions": result.versions,
        "environment": {"name": env.name, "identity": env.identity},
        "request": {
            "model": shareable_name(request.model),
            "recipe": export.recipe,
            "timeout_s": request.timeout_s,
        },
        "seconds": seconds,
        "peak_rss_bytes": result.peak_rss_bytes,
        "limitations": limitations,
    }


def _publish(
    request: vl.VlaLitertExportRequest,
    export: Pi05LitertExport,
    events: EventStream,
    out: Path,
    files: FolderDigest,
    report: Mapping[str, Any],
    needles: Sequence[bytes],
) -> None:
    name = PUBLISH_CHECK.format(recipe=export.recipe)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    if any(n in text.encode("utf-8") for n in needles):
        _stop(export.checks, events, Check.unchecked(name, "the report would name a local path"))
    target = request.dir_for(export.recipe)
    (out / CONVERT_RECORD_NAME).write_text(text, encoding="utf-8")
    try:
        method = rename_no_replace(out, target)
    except OSError as exc:
        logger.exception("publishing %s failed", target)
        _stop(
            export.checks,
            events,
            Check.unchecked(name, f"{target} was not published: {exc}; nothing was published"),
        )
    export.folder, export.files = target, files
    _add(
        export.checks,
        events,
        Check.passed(
            name, f"{target} ({files.total_bytes:,} bytes in {len(files)} files), by {method}"
        ),
    )
    events.artifact(str(target), name=f"litert vla pi05 {export.recipe}", verified=False)


def summarise(result: Pi05LitertExportResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model} ({LABEL}): LiteRT embed, vision, prefix and head, "
        f"{', '.join(result.request.recipes)}",
    ]
    if result.interface is not None:
        lines.append(
            f"  interface: {len(result.interface['cameras'])} camera(s), prompt "
            f"{result.interface['width']} tokens, prefix {result.interface['prefix_length']}, "
            f"actions {result.interface['chunk_size']}x{result.interface['action_dim']}"
        )
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
    for export in result.exports:
        label = export.recipe
        if export.recipe_name != export.recipe:
            label += f" ({export.recipe_name})"
        if export.files is not None:
            lines.append(f"  {label}: {export.files.total_bytes:,} bytes — {export.folder}")
        e2e = export.e2e
        if isinstance(e2e, dict) and _number(e2e.get("max_abs")):
            lines.append(
                f"  {label}: end to end max |Δ| {e2e['max_abs']:.3g}, mean |Δ| "
                f"{e2e.get('mean_abs', float('nan')):.3g} against LeRobot fp32"
            )
        for check in export.checks.checks:
            if check.outcome is not Outcome.PASSED:
                lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
            elif check.caveat:
                lines.append(f"  ! {label}: {check.caveat}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    if any(e.published for e in result.exports):
        lines.append(f"  note: {NOT_VERIFIED}")
    return lines


# -- verify ---------------------------------------------------------------------------------------

# What the verify scripts read off a folder's interface, for either runtime's candidate.
CANDIDATE_FIELDS: Final = (
    "width",
    "tokens_per_image",
    "prefix_length",
    "hidden",
    "camera_keys",
    "cameras",
    "chunk_size",
    "max_action_dim",
    "num_inference_steps",
)


# The accelerators a π0.5 folder is served on (`Pi05Candidate`).
ACCELERATORS: Final = ("cpu", "gpu")


def pi05_graphs(model: Path, interface: Mapping[str, Any], backend: str) -> dict[str, Any] | str:
    """What the verify scripts need to serve a π0.5 LiteRT folder (`PI05_CANDIDATE_SOURCE`),
    read off its convert.json interface, or why it cannot be. `threads` is set by the run."""
    if backend not in ACCELERATORS:
        return (
            f"--backend {backend}: a {LABEL} folder is verified on {' or '.join(ACCELERATORS)}. "
            "litetune builds no π0.5 folder for an NPU: `convert litertlm --npu` compiles "
            "SmolVLA's one graph and refuses π0.5's four"
        )
    graphs = interface.get("graphs")
    if not isinstance(graphs, dict) or set(graphs) != set(GRAPHS):
        return f"its {CONVERT_RECORD_NAME} interface does not name the graphs {', '.join(GRAPHS)}"
    paths: dict[str, str] = {}
    signatures: dict[str, Any] = {}
    for g in GRAPHS:
        entry = graphs[g]
        file = entry.get("file") if isinstance(entry, dict) else None
        ins = entry.get("inputs") if isinstance(entry, dict) else None
        outs = entry.get("outputs") if isinstance(entry, dict) else None
        if file != GRAPH_FILES[g] or not isinstance(ins, list) or not isinstance(outs, list):
            return f"its {CONVERT_RECORD_NAME} interface entry for {g} is not {GRAPH_FILES[g]}"
        if [e.get("role") if isinstance(e, dict) else None for e in ins] != list(ROLES[g]):
            return f"its {CONVERT_RECORD_NAME} interface gives {g} inputs other than {ROLES[g]}"
        paths[g] = str(model / file)
        signatures[g] = {
            "inputs": [{"name": e.get("name")} for e in ins],
            "outputs": [{"name": e.get("name")} for e in outs if isinstance(e, dict)],
        }
    problem = raw_interface_problem(dict(interface)) or unfingerprinted(interface)
    if problem:
        return f"its {CONVERT_RECORD_NAME} interface: {problem.replace('the script', 'it')}"
    return {
        "runtime": "litert",
        "paths": paths,
        "accelerator": backend,
        "threads": None,
        "interface": {"graphs": signatures, **candidate_interface(interface)},
    }


def candidate_interface(interface: Mapping[str, Any]) -> dict[str, Any]:
    """What the candidate side reads off the interface: its shapes, and the fingerprint of the
    tokenizer the export was converted with, which the offline run holds the policy's tokenizer
    to (`vla_pi05_verify.pi05_tokenizer_held`)."""
    fields = (*CANDIDATE_FIELDS, "tokenizer_fingerprint")
    return {k: interface[k] for k in fields}


def unfingerprinted(interface: Mapping[str, Any]) -> str | None:
    """Why verify cannot hold the policy's tokenizer to the one the folder was converted with, or
    None: its interface must record that tokenizer's fingerprint (`tokenizer_problem`)."""
    fingerprint = interface.get("tokenizer_fingerprint")
    if isinstance(fingerprint, str) and TOKENIZER_FINGERPRINT.fullmatch(fingerprint):
        return None
    return (
        f"it records no tokenizer_fingerprint ({fingerprint!r}), the tokenizer the graphs were "
        "checked on: convert the policy again with this litetune"
    )


def pi05_tokenizer(policy: Path) -> str | None:
    """The tokenizer a π0.5 policy's config names (text_tokenizer_name; PI05Config's default when
    it names none); None when config.json cannot be read."""
    config = _json_object(policy / "config.json")
    if config is None:
        return None
    name = config.get("text_tokenizer_name", "google/paligemma-3b-pt-224")
    return name if isinstance(name, str) and name else None


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GRAPHS",
    "PATCHES",
    "SCHEMA",
    "Pi05LitertExportResult",
    "config_refusal",
    "e2e_verdict",
    "interface_block",
    "is_pi05_policy",
    "pi05_graphs",
    "run_pi05_litert_export",
    "summarise",
]


# LiteRT's GPU accelerator without constant tensor sharing (Linux, `vla_pi05_verify`) cannot build
# a FULLY_CONNECTED whose weights are quantized, whose input has more than two dimensions and
# whose output has two (keep_num_dims false): "Unable to parse bc coord for BATCH axis". Its
# int8 and blockwise int4 branches add no reshape of the output (google-ai-edge/LiteRT#12496;
# its fix, pull request #12497, was open and unmerged on 2026-12-27). Remove this rewrite once a
# release carries #12497.
RANK2_FC_SOURCE: Final = r'''
# A buffer past the flatbuffer is laid at a multiple of this: a multiple of the 16 bytes the
# converter's own files align them to (v044's fp32 head and vision: every offset a multiple of 16,
# not all of 64).
RANK2_ALIGN = 64


def rank2_check(path, x, w, y):
    """Raise unless the op whose input `x`, weights `w` and output `y` are is one the RESHAPE to
    [rows, columns] keeps exactly: a float input with a static shape (the new tensor carries no
    quantization and no shape signature), `x`'s columns the weights' and its rows the output's.
    The converter's input carries an empty QuantizationParametersT, which is no quantization."""
    q = x.quantization
    quantized = q is not None and (
        q.details is not None
        or any(v is not None and len(v) for v in (q.scale, q.zeroPoint, q.min, q.max))
    )
    if quantized:
        raise RuntimeError(
            f"{path}: {x.name!r} is quantized; the rewrite reshapes float inputs only"
        )
    if x.shapeSignature is not None and list(x.shapeSignature) != list(x.shape):
        raise RuntimeError(
            f"{path}: {x.name!r} has a dynamic shape {list(x.shapeSignature)}; the rewrite "
            "reshapes static shapes only"
        )
    rows = 1
    for d in x.shape[:-1]:
        rows *= int(d)
    if int(x.shape[-1]) != int(w.shape[1]) or rows != int(y.shape[0]):
        raise RuntimeError(
            f"{path}: {x.name!r} {list(x.shape)} does not flatten to the weights' "
            f"{list(w.shape)} and the output's {list(y.shape)}"
        )


def rank2_fully_connected(path):
    """Give each FULLY_CONNECTED of the .tflite at `path` that LiteRT#12496 stops (quantized
    weights, an input of more than two dimensions, a two-dimensional output) a two-dimensional
    input, through a RESHAPE in front of it to [rows, input columns], the output's own rows. The
    weights and every other tensor keep their bytes; the file is written again only when an op
    changes. Returns how many ops changed."""
    import flatbuffers
    import numpy as np
    from ai_edge_litert import schema_py_generated as schema

    with open(path, "rb") as f:
        raw = f.read()
    model = schema.ModelT.InitFromPackedBuf(bytearray(raw), 0)
    codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
    # Every FULLY_CONNECTED entry: a file may hold one per operator version.
    fully_connected = {
        i for i, c in enumerate(codes) if c == schema.BuiltinOperator.FULLY_CONNECTED
    }
    if not fully_connected:
        return 0
    quantized = {schema.TensorType.INT8, schema.TensorType.INT4}
    reshape = None
    changed = 0
    for sub in model.subgraphs or []:
        ops = []
        for op in sub.operators or []:
            if op.opcodeIndex in fully_connected:
                x, w, y = (sub.tensors[i] for i in (op.inputs[0], op.inputs[1], op.outputs[0]))
                # A two-dimensional output from a wider input is keep_num_dims false.
                if w.type in quantized and len(x.shape) > 2 and len(y.shape) == 2:
                    rank2_check(path, x, w, y)
                    if reshape is None:
                        if schema.BuiltinOperator.RESHAPE in codes:
                            reshape = codes.index(schema.BuiltinOperator.RESHAPE)
                        else:
                            code = schema.OperatorCodeT()
                            code.builtinCode = schema.BuiltinOperator.RESHAPE
                            code.deprecatedBuiltinCode = schema.BuiltinOperator.RESHAPE
                            code.version = 1
                            model.operatorCodes.append(code)
                            reshape = len(model.operatorCodes) - 1
                    shape = [int(np.prod(x.shape[:-1])), int(x.shape[-1])]
                    data = schema.BufferT()
                    data.data = np.frombuffer(np.array(shape, "<i4").tobytes(), np.uint8)
                    model.buffers.append(data)
                    target = schema.TensorT()
                    target.shape, target.type = [2], schema.TensorType.INT32
                    target.buffer = len(model.buffers) - 1
                    target.name = (x.name or b"") + b"/rank2_shape"
                    flat = schema.TensorT()
                    flat.shape, flat.type, flat.buffer = shape, x.type, 0
                    flat.name = (x.name or b"") + b"/rank2"
                    sub.tensors += [target, flat]
                    step = schema.OperatorT()
                    step.opcodeIndex = reshape
                    step.inputs = [op.inputs[0], len(sub.tensors) - 2]
                    step.outputs = [len(sub.tensors) - 1]
                    step.builtinOptionsType = schema.BuiltinOptions.ReshapeOptions
                    step.builtinOptions = schema.ReshapeOptionsT()
                    step.builtinOptions.newShape = shape
                    ops.append(step)
                    op.inputs = [len(sub.tensors) - 1] + list(op.inputs[1:])
                    changed += 1
            ops.append(op)
        sub.operators = ops
    if not changed:
        return 0
    for sub in model.subgraphs or []:
        for op in sub.operators or []:
            if op.largeCustomOptionsOffset:
                # Options laid past the flatbuffer, which the packing below would not carry.
                raise RuntimeError(
                    f"{path}: an op keeps its custom options past the flatbuffer "
                    "(largeCustomOptionsOffset), which this rewrite does not lay out again"
                )
    # A buffer past the flatbuffer (offset, size) is laid back past the new one, at the
    # converter's alignment; a buffer inside it stays inside.
    outside = {}
    for i, b in enumerate(model.buffers):
        if b.offset is not None and b.offset > 1:
            outside[i] = raw[b.offset:b.offset + b.size]
            b.offset = 1  # nonzero, so both packings below lay the same fields

    def pack():
        builder = flatbuffers.Builder(1 << 20)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())

    first = pack()
    at = -(-len(first) // RANK2_ALIGN) * RANK2_ALIGN
    for i, blob in outside.items():
        model.buffers[i].offset = at
        at = -(-(at + len(blob)) // RANK2_ALIGN) * RANK2_ALIGN
    packed = pack()
    if len(packed) != len(first):
        raise RuntimeError(f"{path}: the rewritten flatbuffer changed size between packings")
    staged = str(path) + ".rank2"
    with open(staged, "wb") as out:
        out.write(packed)
        for i, blob in outside.items():
            out.write(b"\0" * (model.buffers[i].offset - out.tell()))
            out.write(blob)
    os.replace(staged, path)
    return changed
'''

# Runs inside envs.VLA_PI05. Spec: `script_spec`. Writes the answer:
#   {"ok": true, "versions", "interface", "signatures": {graph: {inputs, outputs}}, "embed_ops",
#    "probes", "patches": {"counts", "effect"}, "export_seconds", "float_bytes", "peak_rss_bytes",
#    "recipes": {name: {"ok": true, "graphs": {graph: {"parity", "dtype_audit", "generated",
#                       "quantize_seconds", "rank2_fully_connected", "litert_inputs",
#                       "litert_outputs"}}, "e2e", "seconds"}
#                     | {"ok": false, "phase", "reason"}}}
#   or {"ok": false, "phase", "reason", "versions"}; exits 0 once written.
_LITERT_BODY: Final = r'''
# -- π0.5 to LiteRT --------------------------------------------------------------------------------
VERSIONED = ("lerobot", "torch", "transformers", "litert-torch", "litert-converter",
             "ai-edge-litert", "litert-quantizer", "jax", "jaxlib", "numpy")
SIGNATURE = "serving_default"
GRAPHS = ("embed", "vision", "prefix", "head")


def peak_rss():
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def chain(np, graphs, r, lay):
    """The four graphs end to end on one LeRobot-preprocessed observation, the host glue as
    convert.json describes it: (1, chunk_size, max_action_dim)."""
    times = {}
    images, masks = camera_feeds(r)
    started = time.perf_counter()
    (lang,) = graphs["embed"](r["tokens"].numpy().astype(np.int32))
    times["embed"] = time.perf_counter() - started
    started = time.perf_counter()
    embs = [graphs["vision"](img)[0] if keep else None for img, keep in zip(images, masks)]
    times["vision"] = time.perf_counter() - started
    embs, pad, pos, offset = prefix_of(np, embs, masks, lang, r["masks"].numpy(),
                                       lay["tokens_per_image"], lay["hidden"])
    started = time.perf_counter()
    keys, values = graphs["prefix"](embs, pad, pos)
    times["prefix"] = time.perf_counter() - started
    started = time.perf_counter()
    (pred,) = graphs["head"](keys, values, pad, offset, r["noise"].numpy())
    times["head"] = time.perf_counter() - started
    return pred, times


def e2e(torch, np, graphs, records, lay, post):
    """The chain against LeRobot's predict_action_chunk with the same noise: the chunk the policy
    returns (normalized, cropped to its action columns), sample_actions' whole output, and both
    chunks through the policy's postprocessor."""
    chunks, preds, raws, times = [], [], [], []
    for r in records:
        pred, t = chain(np, graphs, r, lay)
        times.append(t)
        dims = int(r["chunk"].shape[2])
        chunk = pred[:, :, :dims]
        chunks.append(compare(np, [chunk], [r["chunk"].numpy()]))
        preds.append(compare(np, [pred], [r["action_pred"].numpy()]))
        raw = post(torch.from_numpy(chunk.copy()))
        raw_ref = post(r["chunk"].clone())
        raws.append(compare(np, [np.asarray(raw)], [np.asarray(raw_ref)]))
    block = summary(np, chunks)
    block["over"] = "the chunk predict_action_chunk returns: normalized, chunk x action columns"
    block["prediction"] = summary(np, preds)
    block["raw"] = summary(np, raws)
    block["probe_inputs"] = len(records)
    block["seconds_median"] = {g: float(np.median([t[g] for t in times])) for g in GRAPHS}
    return block


def empty_camera_effect(torch, np, module, records, lay):
    """The prefix graph in torch on the host's prefix (an empty camera's tokens zeros) against
    LeRobot's keys and values at the valid positions: what not encoding an empty camera
    changes."""
    per = []
    for r in records:
        images, masks = camera_feeds(r)
        embs = [e.numpy() if keep else None for e, keep in zip(r["image_embs"], masks)]
        embs, pad, pos, _ = prefix_of(np, embs, masks, r["lang"].numpy(),
                                      r["masks"].numpy(),
                                      lay["tokens_per_image"], lay["hidden"])
        with torch.no_grad():
            k, v = module(torch.from_numpy(embs), torch.from_numpy(pad), torch.from_numpy(pos))
        keep = pad[0] > 0
        per.append(compare(np, [k.numpy()[:, keep], v.numpy()[:, keep]],
                           [r["keys"].numpy()[:, keep], r["values"].numpy()[:, keep]]))
    return summary(np, per)


def recipe_answer(spec, entry, np, torch, inputs, records, lay, post, vanishing, gptq=None):
    """One recipe: each graph quantized from its float file, audited and compared, then the four
    chained. `vanishing` caches `vanishing_weights` per graph file and block across recipes.
    int4 with GPTQ's weights (`gptq`) is quantized from the GPTQ graphs instead
    (`int4_from_gptq`); an int4 GPTQ did not finish never gets here (`recipes_then_int4`)."""
    from pathlib import Path

    def vanishing_of(g, src, block):
        if (str(src), block) not in vanishing:
            vanishing[(str(src), block)] = vanishing_weights(str(src), block)
        return vanishing[(str(src), block)]

    started = time.time()
    out_dir = Path(entry["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_answer = {g: {"generated": None, "quantize_seconds": None} for g in GRAPHS}
    int4 = None
    if entry.get("gptq") and gptq is not None:
        int4 = {k: v for k, v in gptq.items() if k != "grid"}
        if gptq["method"] == "gptq":
            int4 = int4_from_gptq(spec, entry, np, gptq, graphs_answer, out_dir, vanishing_of)
        if int4["method"] != "gptq":
            # The quantizer refused GPTQ's weights: no int4 rounded to nearest in their place.
            return gptq_not_finished(int4)
    for g in GRAPHS:
        src = Path(spec["float_dir"]) / f"{g}.tflite"
        dst = out_dir / f"{g}.tflite"
        block = graphs_answer[g]
        if int4 is not None and int4["method"] == "gptq":
            # Built by `int4_from_gptq`, from the file the audit reads its selection off.
            if g in gptq["graphs"]:
                src = Path(spec["gptq_float_dir"]) / f"{g}.tflite"
        elif entry["quantizer"] is None:
            phase("quantize", lambda: link_or_copy(src, dst))
        else:
            block["generated"] = build_graph(entry, src, dst, entry["quantizer"], g, vanishing_of,
                                             block)
        # `RANK2_FC_SOURCE`: a quantized file's fully connected ops LiteRT#12496 stops. A recipe
        # with no quantizer has no quantized weights, and its file (7.5 GB for fp32's prefix) is
        # not read into memory to find that out.
        block["rank2_fully_connected"] = (
            0
            if entry["quantizer"] is None
            else phase("quantize", lambda: rank2_fully_connected(dst))
        )
        marked = phase("audit", lambda: vanishing_of(g, src, entry["weight_block"]))[0]
        block["dtype_audit"] = phase("audit", lambda: {
            **audit(str(dst)),
            "weights": weight_audit(str(dst), entry["weight_block"], set(marked))})
        graph = phase("compile", lambda: open_graph(dst, "cpu", spec["threads"]))
        ins, outs = graph.signature()
        block["litert_inputs"], block["litert_outputs"] = ins, outs
        block["parity"] = phase("parity", lambda: graph_parity(np, graph, inputs[g]))
        del graph
        gc.collect()
        graphs_answer[g] = block
    graphs = {g: phase("compile", lambda g=g: open_graph(out_dir / f"{g}.tflite", "cpu",
                                                         spec["threads"])) for g in GRAPHS}
    block = phase("parity", lambda: e2e(torch, np, graphs, records, lay, post))
    del graphs
    gc.collect()
    answer = {"ok": True, "graphs": graphs_answer, "e2e": block, "threads": spec["threads"],
              "seconds": time.time() - started}
    if int4 is not None:
        answer["int4_weights"] = int4
    return answer


def noise_shape(policy):
    cfg = policy.config
    return (1, int(cfg.chunk_size), int(cfg.max_action_dim))


# What a calibration record keeps of `record`'s: the graphs' inputs, not LeRobot's intermediates.
CALIBRATION_KEEPS = ("images", "img_masks", "tokens", "masks", "lang", "pad", "noise")


def calibration_record(torch, policy):
    """One calibration frame (already preprocessed) through `record`, kept light: the inputs
    the graphs are fed, and the prefix length and image masks `fits` checks."""
    def one(batch, noise):
        r = record(torch, policy, lambda b: b, [batch], [noise])[0]
        kept = {k: r[k] for k in CALIBRATION_KEEPS}
        kept["prefix_length"] = int(r["prefix_embs"].shape[1])
        return kept
    return one


def fits_layout(lay):
    """Whether a calibration record is one the graphs were cut for (`layout`): the prompt width,
    the cameras and which are empty, the prefix length."""
    masks = [k in lay["cameras"] for k in lay["camera_order"]]

    def fits(r):
        return (int(r["tokens"].shape[0]) == 1 and int(r["tokens"].shape[1]) == lay["width"]
                and [bool(m.reshape(-1)[0]) for m in r["img_masks"]] == masks
                and r["prefix_length"] == lay["prefix_length"])
    return fits


def pi05_stages(torch, np, modules, records, lay, store, heads=None):
    """GPTQ's stages for π0.5 (`graphs_gptq`): the vision graph on each present camera's image,
    the prefix graph on the prefix the host builds from the vision graph's tokens (`prefix_of`,
    as `chain` does), the head on the prefix graph's keys and values with the frame's noise. The
    keys and values are kept in `store`. `heads(items, cache)` gives the head's stages in the head
    graph's place, from `items()`, which stores every frame's keys and values once the prefix is
    quantized, and `cache(i)`, frame i's (keys, values, pad mask, offset) as tensors."""
    held = {}

    def vision_items():
        return [(i, c) for i, r in enumerate(records)
                for c, keep in enumerate(camera_feeds(r)[1]) if keep]

    def vision_run(item):
        i, c = item
        return modules["vision"](records[i]["images"][c].float())

    def prefix_items():
        for i, r in enumerate(records):
            images, masks = camera_feeds(r)
            with torch.no_grad():
                embs = [modules["vision"](torch.from_numpy(img)).numpy() if keep else None
                        for img, keep in zip(images, masks)]
            held[i] = prefix_of(np, embs, masks, r["lang"].numpy(), r["masks"].numpy(),
                                lay["tokens_per_image"], lay["hidden"])
        return list(range(len(records)))

    def prefix_run(i):
        embs, pad, pos, _ = held[i]
        return modules["prefix"](torch.from_numpy(embs), torch.from_numpy(pad),
                                 torch.from_numpy(pos))

    def head_items():
        for i in range(len(records)):
            with torch.no_grad():
                keys, values = prefix_run(i)
            store.put(i, keys.numpy(), values.numpy())
            _, pad, _, offset = held[i]
            held[i] = (None, pad, None, offset)
        return list(range(len(records)))

    def cache(i):
        keys, values = store.get(i, 2)
        _, pad, _, offset = held[i]
        return tuple(torch.from_numpy(a) for a in (keys, values, pad, offset))

    def head_run(i):
        return modules["head"](*cache(i), records[i]["noise"])

    head = ([{"name": "head", "modules": [modules["head"]], "items": head_items,
              "run": head_run}] if heads is None else heads(head_items, cache))
    return [{"name": "vision", "modules": [modules["vision"]], "items": vision_items,
             "run": vision_run},
            {"name": "prefix", "modules": [modules["prefix"]], "items": prefix_items,
             "run": prefix_run},
            *head]


def pi05_calibration_guard(pre):
    """`pi05_refuse_truncation` on the preprocessor the calibration frames are read with, as
    the export's own carries it: a frame whose prompt the tokenizer would cut is left out
    (`calibration_frames`), not calibrated on cut. Returns the exception that says so."""
    pi05_refuse_truncation(pre)
    return Pi05Truncated


def int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, lay):
    """`graphs_int4_by_gptq` over π0.5's vision, prefix and head graphs (`pi05_stages`)."""
    return graphs_int4_by_gptq(
        spec, torch, np, litert_torch, policy, modules, inputs, calibration_record(torch, policy),
        fits_layout(lay), lambda records, store: pi05_stages(torch, np, modules, records, lay,
                                                             store),
        ("vision", "prefix", "head"), guard=pi05_calibration_guard)


def main(spec, answer):
    from pathlib import Path

    torch = phase("import", lambda: __import__("torch"))
    np = phase("import", lambda: __import__("numpy"))
    litert_torch = phase("import", lambda: __import__("litert_torch"))
    phase("import", lambda: __import__("ai_edge_litert.compiled_model"))
    phase("import", lambda: __import__("litert_quantizer.quantizer"))
    torch.set_num_threads(spec["threads"])
    policy = phase("load", lambda: load(spec["policy"]))
    pre, post = phase("load", lambda: processors(policy, spec["policy"]))
    phase("load", lambda: pi05_refuse_truncation(pre))
    generator = torch.Generator().manual_seed(spec["seed"])
    probes, noises = [], []
    cfg = policy.config

    def draw_all():
        for _ in range(spec["probe_inputs"]):
            probes.append(draw(torch, policy, generator))
            noises.append(torch.randn(1, cfg.chunk_size, cfg.max_action_dim,
                                      generator=generator))

    phase("inputs", draw_all)
    records = phase("reference", lambda: record(torch, policy, pre, probes, noises))
    lay = phase("interface", lambda: layout(policy, records))
    iface = phase("interface", lambda: pi05_interface(policy, pre, lay, post, spec["policy"]))
    lay["hidden"] = iface["hidden"]
    answer["interface"] = iface
    answer["probes"] = [{"task": p["task"][0], "prompt_tokens": int(r["masks"].sum())}
                        for p, r in zip(probes, records)]
    model = policy.model
    pwe = model.paligemma_with_expert
    lm = pwe.paligemma.model.language_model
    # The expert's language-model head is stored and never read (its embed_tokens is None).
    pwe.gemma_expert.lm_head = None
    gc.collect()
    inputs = phase("inputs", lambda: graph_inputs(torch, np, records, lay))
    counts = {"vision_parity_inputs": len(inputs["vision"])}

    def build():
        return {"embed": embed_graph(torch, lm.embed_tokens),
                "vision": vision_graph(torch, pwe),
                "prefix": prefix_graph(torch, lm, lay["prefix_length"]),
                "head": head_graph(torch, model, lay["prefix_length"],
                                   lay["num_inference_steps"])}

    modules = phase("patch", build)
    answer["patches"] = {"counts": counts}
    effect = phase("patch", lambda: torch_effect(torch, np, modules, inputs, GRAPHS))
    effect["empty_camera"] = phase("patch", lambda: empty_camera_effect(
        torch, np, modules["prefix"], records, lay))
    answer["patches"]["effect"] = effect
    float_dir = Path(spec["float_dir"])
    float_dir.mkdir(parents=True, exist_ok=True)
    answer["export_seconds"], answer["float_bytes"] = {}, {}
    for g in GRAPHS:
        sample = tuple(torch.from_numpy(np.asarray(a)) for a in inputs[g][0]["inputs"])

        def export(g=g, sample=sample):
            with torch.no_grad():
                converted = litert_torch.convert(modules[g], sample, enable_x64=False)
            converted.export(str(float_dir / f"{g}.tflite"))

        started = time.time()
        phase("export", export)
        answer["export_seconds"][g] = time.time() - started
        answer["float_bytes"][g] = os.path.getsize(float_dir / f"{g}.tflite")
        gc.collect()
    answer["signatures"] = {g: phase("export", lambda g=g: float_signature(
        str(float_dir / f"{g}.tflite"))) for g in GRAPHS}
    answer["embed_ops"] = sorted(phase("export", lambda: audit(str(float_dir / "embed.tflite")))
                                 ["ops"])
    vanishing = {}

    def one(entry, gptq):
        return recipe_answer(spec, entry, np, torch, inputs, records, lay, post, vanishing, gptq)

    def make_gptq():
        # After the float graphs and the other recipes: they never see GPTQ's weights.
        return int4_by_gptq(spec, torch, np, litert_torch, policy, modules, inputs, lay)

    if not gptq_will_run(spec):
        # Nothing reads the policy again: freed before the recipes, as 0.13.3 did.
        del modules, policy, model, pwe, lm
        gc.collect()
    return recipes_then_int4(spec, answer, one, make_gptq)


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    answer = {"ok": True, "versions": versions(), "recipes": {}}
    try:
        answer = main(spec, answer)
    except Stopped as exc:
        answer.update({"ok": False, "phase": exc.phase, "reason": str(exc)})
    answer["peak_rss_bytes"] = peak_rss()
    write_answer(spec, answer)
'''

PI05_EXPORT_SCRIPT: Final = (
    ps.SCRIPT_HEAD
    + vl.SCRIPT_TOOLS
    + ps.GROOT_HELPERS
    + ps.LOADER_SOURCE
    + ps.GRAPHS_SOURCE
    + RANK2_FC_SOURCE
    + vl.graphs_int4_sources()
    + _LITERT_BODY
)
