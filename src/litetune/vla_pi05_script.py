"""The π0.5 export scripts' shared source: what runs inside `envs.VLA_PI05`, as text.

`vla_pi05` (LiteRT) and `vla_pi05_onnx` (ONNX) each paste these pieces into the script they write
into the staging folder and run in the environment; the verify scripts paste the loader and the
candidate. Nothing here is imported by the export environment: it is source. The GR00T scripts'
generic helpers (phases, the CompiledModel wrapper, the statistics, the flatbuffer readers) are
taken from `vla_groot`'s script body by name (`script_functions`), so the two families measure
with one code.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Final

from litetune import vla_groot as vg


def script_functions(source: str, names: Sequence[str]) -> str:
    """The top-level functions and classes `names` of a script's `source`, in that order, as
    their source text. Raises ValueError for a name the source does not define: a script built
    without one of its helpers must not be written."""
    tree = ast.parse(source)
    found = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    missing = [n for n in names if n not in found]
    if missing:
        raise ValueError(f"the script source defines no {', '.join(missing)}")
    parts = []
    for name in names:
        segment = ast.get_source_segment(source, found[name])
        if segment is None:
            raise ValueError(f"the source of {name} could not be read back")
        parts.append(segment)
    return "\n\n\n".join(parts) + "\n\n\n"


# From GR00T's export script: phases and versions, the policy's processors, LiteRT's CompiledModel
# on one accelerator, the flatbuffer signature reader, the statistics, and int4's vanishing-block
# selection. Each reads the globals the π0.5 script defines (VERSIONED, SIGNATURE).
GROOT_HELPERS: Final = script_functions(
    vg._GROOT_SCRIPT_BODY,
    (
        "Stopped",
        "phase",
        "versions",
        "processors",
        "camera_shape",
        "open_graph",
        "_index",
        "Graph",
        "float_signature",
        "compare",
        "summary",
        "graph_parity",
        "link_or_copy",
        "vanishing_weights",
        "generated_rule",
    ),
)

SCRIPT_HEAD: Final = r'''
"""Export a π0.5 policy (LeRobot pi05) as graphs, build each recipe, compare them with LeRobot."""
import collections
import gc
import importlib.metadata
import json
import mmap
import os
import sys
import time
import traceback
'''

# How every π0.5 script loads the policy: LeRobot's own PI05Policy built in float32 on the CPU,
# torch.compile and gradient checkpointing off, every weight from the policy's model.safetensors
# through LeRobot's own key conversion and loaded with strict=True (vla_pi05.PATCHES pi05_strict
# _load). The export, verify and tune scripts each put it ahead of their own source.
LOADER_SOURCE: Final = r'''
def pi05_config(path):
    """The policy's config as the graphs run it: CPU, float32, no torch.compile, no gradient
    checkpointing (v044's config.json asks for both; they change no inference arithmetic)."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig

    config = PreTrainedConfig.from_pretrained(path)
    config.device = "cpu"
    config.dtype = torch.float32
    config.compile_model = False
    config.gradient_checkpointing = False
    return config


def pi05_load(path):
    """PI05Policy in float32 on the CPU. LeRobot's from_pretrained catches a failed load and
    returns the policy with its random weights (lerobot 0.7.1 modeling_pi05.py, from_pretrained);
    here the same key conversion runs and load_state_dict is strict, so a missing or unexpected
    key stops the load. The policy is built under transformers' no_init_weights: every weight is
    then overwritten by the strict load, and the random initialisation it skips took 349 s of a
    634 s load on this project's Mac mini (2026-12-24)."""
    from pathlib import Path

    import torch
    from lerobot.policies.pi05 import PI05Policy
    from safetensors.torch import load_file
    from transformers.initialization import no_init_weights

    config = pi05_config(path)
    with no_init_weights():
        policy = PI05Policy(config)
    state = load_file(str(Path(path) / "model.safetensors"))
    state = policy._convert_openpi_state_dict(state)
    policy.load_state_dict(state, strict=True)
    del state
    policy = policy.eval().to("cpu", torch.float32)
    policy.config.device = "cpu"
    return policy


LOAD_OPTIONS = ("force_download", "resume_download", "proxies", "token", "cache_dir",
                "local_files_only", "revision")


def pi05_strict_from_pretrained(adjust=None):
    """PI05Policy.from_pretrained, as LeRobot's own scripts call it (lerobot-train, lerobot-eval,
    PEFT's base load), replaced by `pi05_load`'s strict load: the same key conversion, a missing
    or unexpected key stops the load instead of leaving random weights (lerobot 0.7.1
    modeling_pi05.py from_pretrained catches the failure). `adjust(config)` runs on the config
    before the policy is built. The policy is returned as LeRobot's returns it, on the CPU, for
    the caller to move."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05 import PI05Policy
    from safetensors.torch import load_file
    from transformers.initialization import no_init_weights
    from transformers.utils import cached_file

    def from_pretrained(cls, pretrained_name_or_path, *, config=None, strict=True, **kwargs):
        options = {k: kwargs.pop(k) for k in LOAD_OPTIONS if k in kwargs}
        if config is None:
            config = PreTrainedConfig.from_pretrained(pretrained_name_or_path, **options, **kwargs)
        if adjust is not None:
            adjust(config)
        with no_init_weights():
            policy = cls(config, **kwargs)
        path = cached_file(str(pretrained_name_or_path), "model.safetensors",
                           **{k: v for k, v in options.items() if k != "resume_download"})
        state = policy._convert_openpi_state_dict(load_file(path))
        policy.load_state_dict(state, strict=True)
        del state
        return policy

    PI05Policy.from_pretrained = classmethod(from_pretrained)
    return from_pretrained


def pi05_empty_cameras(config):
    """The camera keys LeRobot adds for `empty_cameras` (PI05Config.validate_features): never in
    a batch, so the policy feeds each as a -1 image with its mask False."""
    return [f"observation.images.empty_camera_{i}" for i in range(int(config.empty_cameras))]


def pi05_cameras(config):
    """The cameras an observation carries: the VISUAL features but the empty ones."""
    empty = set(pi05_empty_cameras(config))
    return [k for k in config.image_features if k not in empty]


class Pi05Truncated(Exception):
    def __init__(self, tokens, width):
        super().__init__(f"a prompt is {tokens} tokens; the policy's tokenizer keeps {width} and "
                         "cuts the rest without saying so")
        self.tokens = tokens
        self.width = width


def pi05_refuse_truncation(pre):
    """The preprocessor's tokenizer step with its silent cut refused: LeRobot tokenizes the prompt
    with truncation to tokenizer_max_length (lerobot 0.7.1 processor/tokenizer_processor.py
    _tokenize_text), so a longer prompt would reach the model cut. Each text is counted without
    truncation first and a longer one raises Pi05Truncated. Returns the longest prompt seen in a
    dict the step updates."""
    from lerobot.processor.tokenizer_processor import TokenizerProcessorStep

    steps = [s for s in pre.steps if isinstance(s, TokenizerProcessorStep)]
    if len(steps) != 1:
        raise RuntimeError(f"the preprocessor has {len(steps)} tokenizer steps, not one")
    step = steps[0]
    seen = {"longest": 0}
    original = step._tokenize_text

    def tokenize(text):
        texts = [text] if isinstance(text, str) else list(text)
        for one in texts:
            n = len(step.input_tokenizer(one, truncation=False, padding=False)["input_ids"])
            seen["longest"] = max(seen["longest"], n)
            if n > step.max_length:
                raise Pi05Truncated(n, step.max_length)
        return original(text)

    step._tokenize_text = tokenize
    return seen


def pi05_truncated(tokens, width):
    raise Pi05Truncated(tokens, width)


def pi05_refuse_every_truncation(refuse=pi05_truncated):
    """`pi05_refuse_truncation` for every tokenizer step LeRobot builds itself (lerobot-train and
    lerobot-eval build their own preprocessors): TokenizerProcessorStep._tokenize_text counts each
    text without truncation first and calls `refuse(tokens, width)`, which raises, for one longer
    than the step keeps."""
    from lerobot.processor.tokenizer_processor import TokenizerProcessorStep

    original = TokenizerProcessorStep._tokenize_text

    def tokenize(self, text):
        for one in [text] if isinstance(text, str) else list(text):
            n = len(self.input_tokenizer(one, truncation=False, padding=False)["input_ids"])
            if n > self.max_length:
                refuse(n, self.max_length)
        return original(self, text)

    TokenizerProcessorStep._tokenize_text = tokenize
    return tokenize

def pi05_prompt_tokens(pre, config, language):
    """The prompt length an instruction gets before the run: the policy's preprocessor's own
    template (lerobot 0.7.1 policies/pi05/processor_pi05.py,
    Pi05PrepareStateTokenizerProcessorStep) with every state bin written as each value it can
    take, the longest of them, tokenized with no truncation. A bin is np.digitize over 256 edges
    from -1, less one: -1 for a state below -1, up to 255. The state is the run's, so each run
    refuses a longer prompt as it meets one (`pi05_refuse_truncation`)."""
    step = next(s for s in pre.steps if type(s).__name__ == "TokenizerProcessorStep")
    dims = int(config.robot_state_feature.shape[0])
    cleaned = language.strip().replace("_", " ").replace("\n", " ")
    longest = 0
    for value in range(-1, 256):
        text = f"Task: {cleaned}, State: {' '.join([str(value)] * dims)};\nAction: "
        ids = step.input_tokenizer(text, truncation=False, padding=False)["input_ids"]
        longest = max(longest, len(ids))
    return longest


def pi05_trained_tasks(dataset):
    """The instructions of the episodes `dataset` trains on, in order, each once, or None if it
    lists none. lerobot-train is given the run's episodes (`--dataset.episodes`), which the
    dataset keeps as `episodes`; each episode's row of its metadata holds that episode's own
    "tasks" (lerobot 0.7.1 datasets/dataset_metadata.py). With every episode (`episodes` None),
    the dataset's task table (`meta.tasks`), indexed by instruction."""
    meta = dataset.meta
    selected = getattr(dataset, "episodes", None)
    if selected is None:
        table = getattr(meta, "tasks", None)
        return None if table is None else [str(t) for t in table.index]
    rows = getattr(meta, "episodes", None)
    if rows is None:
        return None
    out = []
    for episode in selected:
        for task in rows[int(episode)]["tasks"]:
            if str(task) not in out:
                out.append(str(task))
    return out


def pi05_preflight_prompts(refuse=pi05_truncated):
    """Before lerobot-train builds its optimizer, every task of the dataset it trains on as the
    longest prompt it can make (`pi05_prompt_tokens`: each state bin at its widest), and
    `refuse(tokens, width)`, which raises, for one longer than the tokenizer keeps: a cut prompt
    met at step 500 would come after 500 updates. lerobot-train (lerobot 0.7.1
    scripts/lerobot_train.py) builds the dataset with make_train_eval_datasets, then the
    processors with make_pre_post_processors, then the optimizer; both names are read off their
    packages when lerobot-train is imported, so they are replaced there first."""
    import lerobot.datasets as datasets
    import lerobot.policies as policies

    seen = {}
    make_datasets = datasets.make_train_eval_datasets
    make_processors = policies.make_pre_post_processors

    def train_eval_datasets(*args, **kwargs):
        out = make_datasets(*args, **kwargs)
        seen["dataset"] = out[0]
        return out

    def pre_post_processors(*args, **kwargs):
        pre, post = make_processors(*args, **kwargs)
        config = kwargs["policy_cfg"] if "policy_cfg" in kwargs else args[0]
        if "dataset" not in seen:
            raise RuntimeError("lerobot-train built its processors before its dataset")
        tasks = pi05_trained_tasks(seen["dataset"])
        if tasks is None:
            raise RuntimeError("the training dataset lists no tasks to check the prompts of")
        step = next(s for s in pre.steps if type(s).__name__ == "TokenizerProcessorStep")
        for task in tasks:
            n = pi05_prompt_tokens(pre, config, str(task))
            if n > step.max_length:
                refuse(n, step.max_length)
        return pre, post

    datasets.make_train_eval_datasets = train_eval_datasets
    policies.make_pre_post_processors = pre_post_processors
    return pre_post_processors


def tokenizer_fingerprint(tokenizer):
    """The sha256 of what `tokenizer` computes: its tokenizers JSON, keys sorted, without the
    truncation and padding LeRobot's tokenizer step sets on each call (lerobot 0.7.1
    processor/tokenizer_processor.py). Bytes do not identify a tokenizer: the one a tune output
    carries, which LeRobot wrote with save_pretrained, and the Hub files it was loaded from differ
    in bytes and have one fingerprint (google/paligemma-3b-pt-224 at 35e4f464 and the tokenizer/
    a one-step `tune` of v044 wrote on a Mac, 2026-12-25)."""
    import hashlib
    import json

    data = json.loads(tokenizer.backend_tokenizer.to_str())
    data.pop("truncation")
    data.pop("padding")
    text = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenizer_reference(step, policy_dir):
    """How a folder names the tokenizer `step` loaded: a Hub id as the processor names it, or the
    tokenizer LeRobot saved into the checkpoint (a tune output's `tokenizer/`, a processor
    artifact LeRobot resolves to this machine's path when it loads the policy, lerobot 0.7.1
    processor/pipeline.py _resolve_artifact_paths) as that folder relative to the policy, where
    `convert` copies it with the processor files. A local tokenizer outside the policy is refused:
    no folder could carry it."""
    from pathlib import Path

    name = step.tokenizer_name
    if not isinstance(name, str) or not name:
        raise RuntimeError("the preprocessor's tokenizer step names no tokenizer")
    path = Path(name)
    if not (path.is_absolute() or path.exists()):
        return {"tokenizer": name, "tokenizer_source": "hub"}
    try:
        inside = path.resolve().relative_to(Path(policy_dir).resolve())
    except ValueError:
        raise RuntimeError(
            "the preprocessor's tokenizer is a local folder outside the policy"
        ) from None
    return {"tokenizer": inside.as_posix(), "tokenizer_source": "folder"}
'''

# The graphs (vla_pi05.PATCHES says why each rewrite is there) and the host glue that joins them,
# shared by the LiteRT and ONNX export scripts.
GRAPHS_SOURCE: Final = r'''
# The large negative value LeRobot's attention masks hold (lerobot.utils.constants
# OPENPI_ATTENTION_MASK_VALUE), as float32.
MASK_VALUE = -2.3819763e38
# `_gated`'s clamp, just below float32's largest finite value: it changes only a value beyond it.
GATE_CLAMP = 3.0e38
# The words seeded instructions are drawn from: the parity inputs are random, and an instruction
# is text the policy's own preprocessor turns into its prompt (with the state's bins) and
# tokenizes, so the right padding is the one a real instruction gets.
WORDS = ("pick", "up", "the", "black", "bowl", "place", "it", "on", "plate", "next", "to",
         "cookie", "box", "open", "top", "drawer", "and", "put", "inside", "of", "cabinet",
         "turn", "stove", "red", "mug", "left", "right", "between", "table", "center")


def load(path):
    return pi05_load(path)


def draw(torch, policy, generator):
    """One seeded observation as LeRobot hands it to the preprocessor: every camera a float image
    in [0, 1] at its feature's shape, the state standard normal in the robot's units, an
    instruction of seeded words. The empty cameras are left out, as a robot leaves them."""
    cfg = policy.config
    batch = {}
    for key in pi05_cameras(cfg):
        c, h, w = camera_shape(cfg.image_features[key])
        batch[key] = torch.rand(1, c, h, w, generator=generator)
    state = cfg.robot_state_feature
    batch["observation.state"] = torch.randn(1, int(state.shape[0]), generator=generator)
    count = int(torch.randint(3, 16, (1,), generator=generator))
    picks = torch.randint(0, len(WORDS), (count,), generator=generator).tolist()
    batch["task"] = [" ".join(WORDS[i] for i in picks)]
    return batch


def record(torch, policy, pre, probes, noises):
    """predict_action_chunk of the unmodified policy on every probe, and what it computed on the
    way, each captured where LeRobot computes it: the preprocessed images and their masks and the
    vision tower's output per camera (PI05Pytorch._embed_images), the language embedding, the
    prefix, its pad mask and positions, the prefix's per-layer keys and values (the DynamicCache
    PaliGemmaWithExpertModel.forward returns), sample_actions' (1, chunk_size, max_action_dim)."""
    model = policy.model
    pwe = model.paligemma_with_expert
    cls, pcls = type(model), type(pwe)
    captured = {}
    originals = {"embed_images": cls._embed_images, "embed_prefix": cls.embed_prefix,
                 "sample_actions": cls.sample_actions, "embed_lang": pcls.embed_language_tokens,
                 "forward": pcls.forward}

    def embed_images(self, images, img_masks):
        out = originals["embed_images"](self, images, img_masks)
        captured["images"] = [i.detach().clone().float() for i in images]
        captured["img_masks"] = [m.detach().clone() for m in img_masks]
        captured["image_embs"] = [o.detach().clone().float() for o in out]
        return out

    def embed_prefix(self, images, img_masks, tokens, masks, states=None, state_masks=None):
        embs, pad, att = originals["embed_prefix"](self, images, img_masks, tokens, masks, states,
                                                   state_masks)
        captured["tokens"], captured["masks"] = tokens.clone(), masks.clone()
        captured["prefix_embs"], captured["pad"] = embs.detach().clone().float(), pad.clone()
        return embs, pad, att

    def embed_lang(self, tokens):
        out = originals["embed_lang"](self, tokens)
        captured["lang"] = out.detach().clone().float()
        return out

    def forward(self, *args, **kwargs):
        out = originals["forward"](self, *args, **kwargs)
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None and embeds[1] is None:
            keys, values = [], []
            for layer in out[1]:
                keys.append(layer[0][0, 0].detach().clone().float())
                values.append(layer[1][0, 0].detach().clone().float())
            captured["keys"], captured["values"] = torch.stack(keys), torch.stack(values)
            captured["positions"] = kwargs["position_ids"].clone()
        return out

    def sample_actions(self, *args, **kwargs):
        out = originals["sample_actions"](self, *args, **kwargs)
        captured["action_pred"] = out.detach().clone().float()
        return out

    cls._embed_images, cls.embed_prefix, cls.sample_actions = (embed_images, embed_prefix,
                                                              sample_actions)
    pcls.embed_language_tokens, pcls.forward = embed_lang, forward
    records = []
    try:
        for batch, noise in zip(probes, noises):
            captured.clear()
            processed = pre(dict(batch))
            policy.reset()
            with torch.no_grad():
                chunk = policy.predict_action_chunk(processed, noise=noise.clone())
            if len(captured["images"]) != len(captured["image_embs"]):
                raise ValueError("the vision tower did not return one output per camera")
            records.append({**captured, "chunk": chunk.detach().clone().float(),
                            "noise": noise.clone()})
    finally:
        cls._embed_images, cls.embed_prefix, cls.sample_actions = (
            originals["embed_images"], originals["embed_prefix"], originals["sample_actions"])
        pcls.embed_language_tokens, pcls.forward = originals["embed_lang"], originals["forward"]
    return records


def layout(policy, records):
    """What every probe shares and the graphs fix: the prompt width, the tokens per image, the
    prefix length, the cameras in the order the prefix holds them, which of them are empty.
    Raises when the probes disagree (the graphs could not serve them all)."""
    cfg = policy.config
    first = records[0]
    width = int(first["tokens"].shape[1])
    per_image = int(first["image_embs"][0].shape[1])
    cams = len(first["images"])
    prefix = int(first["prefix_embs"].shape[1])
    if prefix != cams * per_image + width:
        raise ValueError(f"the prefix is {prefix} tokens, not {cams} x {per_image} + {width}")
    for r in records:
        if int(r["tokens"].shape[0]) != 1:
            raise ValueError("the preprocessor returned a batch of more than one")
        if int(r["tokens"].shape[1]) != width or len(r["images"]) != cams:
            raise ValueError("two probes reached the model with different prompt widths or "
                             "camera counts")
        if int(r["prefix_embs"].shape[1]) != prefix:
            raise ValueError("two probes have different prefix lengths")
        positions = torch_positions(r["pad"])
        if positions.tolist() != r["positions"].tolist():
            raise ValueError("LeRobot's prefix positions are not cumsum(pad mask) - 1")
    empty = pi05_empty_cameras(cfg)
    keys = list(cfg.image_features)
    present = pi05_cameras(cfg)
    order = present + [k for k in keys if k not in present]
    masks = [bool(m.reshape(-1)[0]) for m in first["img_masks"]]
    if masks != [k in present for k in order]:
        raise ValueError(f"the image masks {masks} are not the cameras {order} with the empty "
                         "ones masked")
    return {"width": width, "tokens_per_image": per_image, "prefix_length": prefix,
            "camera_order": order, "cameras": present, "empty_cameras": empty,
            "chunk_size": int(cfg.chunk_size), "max_action_dim": int(cfg.max_action_dim),
            "num_inference_steps": int(cfg.num_inference_steps)}


def torch_positions(pad):
    import torch

    return torch.cumsum(pad.to(torch.long), dim=1) - 1


def pad_mask_of(np, img_masks, masks, per_image):
    """The prefix's pad mask as the host builds it: each camera's mask repeated over its tokens,
    then the prompt's attention mask; float32 (1, prefix), 1 kept, 0 padded."""
    parts = [np.full((1, per_image), float(bool(np.asarray(m).reshape(-1)[0])), np.float32)
             for m in img_masks]
    parts.append(np.asarray(masks, np.float32).reshape(1, -1))
    return np.concatenate(parts, 1)


def positions_of(np, pad):
    """LeRobot's prefix positions, cumsum(pad mask) - 1, as float32 (exact below 2**24)."""
    return (np.cumsum(np.asarray(pad, np.float64), 1) - 1).astype(np.float32)


def rope(torch, x, cos, sin):
    """Gemma's rotary embedding (transformers apply_rotary_pos_emb, rotate_half) on (h, n, d)."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


def rope_tables(torch, positions, inv_freq, scale):
    """cos and sin of Gemma's default rotary embedding at float positions, (1, n, head_dim)."""
    freqs = positions.reshape(1, -1, 1) * inv_freq.reshape(1, 1, -1)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos() * scale, emb.sin() * scale


def embed_graph(torch, embed):
    """The language model's embedding: ids (1, width) int32 to (1, width, 2048), the table
    lookup times Gemma's embed_scale, as LeRobot's GemmaTextScaledWordEmbedding computes it."""
    nn = torch.nn

    class Embed(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(embed.weight.detach().float().clone(), requires_grad=False)
            self.register_buffer("scale", embed.embed_scale.detach().float().clone().reshape(1))

        def forward(self, ids):
            return nn.functional.embedding(ids, self.table) * self.scale

    return Embed().eval()


def vision_graph(torch, pwe):
    """PaliGemma's SigLIP tower and projector on one camera's preprocessed image (1, 3, 224, 224)
    in [-1, 1], to its (1, 256, 2048) image tokens: LeRobot's own embed_image with eager
    attention."""
    nn = torch.nn
    pwe.paligemma.model.vision_tower.config._attn_implementation = "eager"

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = pwe

        def forward(self, image):
            return self.p.embed_image(image)

    return Vision().eval()


def prefix_graph(torch, lm, length):
    """PaliGemma's Gemma on the prefix (1, length, 2048), its pad mask and positions (both
    float32), to every layer's keys and values after the rotary embedding, (layers, length,
    head_dim) each: what LeRobot's DynamicCache holds (one key/value head). The mask is built in
    the graph from the pad mask as LeRobot builds it (valid i and valid j: 0, else MASK_VALUE);
    attention is in explicit 3-D tensors; the last layer stops at its keys and values."""
    nn = torch.nn
    rot = lm.rotary_emb

    class Prefix(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = lm.layers
            self.register_buffer("inv", rot.inv_freq.detach().float().clone())
            self.scale = float(rot.attention_scaling)

        def forward(self, embs, pad, positions):
            n = length
            keep = torch.matmul(pad.reshape(1, n, 1), pad.reshape(1, 1, n))
            bias = (keep - 1.0) * (-MASK_VALUE)
            cos, sin = rope_tables(torch, positions, self.inv, self.scale)
            h = embs
            ks, vs = [], []
            last = len(self.layers) - 1
            for i, layer in enumerate(self.layers):
                x, _ = layer.input_layernorm(h)
                a = layer.self_attn
                hd = a.head_dim
                q = a.q_proj(x).reshape(n, -1, hd).transpose(0, 1)
                k = a.k_proj(x).reshape(n, -1, hd).transpose(0, 1)
                v = a.v_proj(x).reshape(n, -1, hd).transpose(0, 1)
                if k.shape[0] != 1:
                    raise ValueError("the prefix graph is written for one key/value head")
                q, k = rope(torch, q, cos, sin), rope(torch, k, cos, sin)
                ks.append(k.reshape(n, hd))
                vs.append(v.reshape(n, hd))
                if i == last:
                    break
                sc = torch.matmul(q, k.transpose(1, 2)) * a.scaling + bias
                p = torch.softmax(sc, dim=-1)
                o = torch.matmul(p, v).transpose(0, 1).reshape(1, n, -1)
                h = h + a.o_proj(o)
                x, _ = layer.post_attention_layernorm(h)
                h = h + layer.mlp(x)
            return torch.stack(ks), torch.stack(vs)

    return Prefix().eval()


class ExpertStep:
    """One denoising step of the action expert, the arithmetic LeRobot's denoise_step does with
    the prefix's keys and values as tensors: the suffix embedded (action_in_proj; the time MLP on
    the timestep's sinusoidal embedding as the adaRMS condition), the 18 expert layers attending
    to the prefix's valid keys and to all 50 action tokens, the final adaRMS norm,
    action_out_proj. Shared by the unrolled LiteRT head and the ONNX step graph."""

    def __init__(self, torch, model, length):
        self.torch = torch
        self.model = model
        self.expert = model.paligemma_with_expert.gemma_expert.model
        self.length = length
        self.horizon = int(model.config.chunk_size)

    def tables(self, offset, inv, scale):
        torch = self.torch
        positions = offset.reshape(1, 1) + torch.arange(self.horizon, dtype=torch.float32)
        return rope_tables(torch, positions, inv, scale)

    def bias(self, pad):
        """The attention bias over the prefix's keys then the action tokens': MASK_VALUE where
        the prefix pads, 0 elsewhere. The pad mask is extended with ones before the arithmetic,
        the same values as appending zeros to the prefix's bias: on LiteRT's Metal GPU
        (ai-edge-litert 2.4.1) a softmax of scores plus that concatenation, its second part a
        constant, put probability on masked keys (max |Δ| 0.865 against the CPU on random
        scores, 2026-12-26), and this order matched the CPU to 5.4e-7."""
        torch = self.torch
        full = torch.cat([pad.reshape(1, self.length), torch.ones(1, self.horizon)], dim=-1)
        return (full.reshape(1, 1, self.length + self.horizon) - 1.0) * (-MASK_VALUE)

    def velocity(self, x, time_emb, keys, values, bias, cos, sin):
        torch = self.torch
        m = self.model
        n = self.horizon
        t = m.time_mlp_in(time_emb)
        t = torch.nn.functional.silu(t)
        t = m.time_mlp_out(t)
        cond = torch.nn.functional.silu(t)
        h = m.action_in_proj(x)
        for i, layer in enumerate(self.expert.layers):
            xn, gate = layer.input_layernorm(h, cond=cond)
            a = layer.self_attn
            hd = a.head_dim
            q = a.q_proj(xn).reshape(n, -1, hd).transpose(0, 1)
            k = a.k_proj(xn).reshape(n, -1, hd).transpose(0, 1)
            v = a.v_proj(xn).reshape(n, -1, hd).transpose(0, 1)
            q, k = rope(torch, q, cos, sin), rope(torch, k, cos, sin)
            k_all = torch.cat([keys[i].reshape(1, self.length, hd), k], dim=1)
            v_all = torch.cat([values[i].reshape(1, self.length, hd), v], dim=1)
            if i == 0:
                # The bias repeated to the scores' own shape, so that their sum has operands of
                # one rank: the converter writes a (1, 1, keys) bias as (1, keys) beside the
                # (heads, n, keys) scores, and `expand` it removes again.
                bias = bias.repeat(q.shape[0], n, 1)
            sc = torch.matmul(q, k_all.transpose(1, 2)) * a.scaling + bias
            p = torch.softmax(sc, dim=-1)
            o = torch.matmul(p, v_all).transpose(0, 1).reshape(n, -1)
            h = h + _gated(torch, a.o_proj(o), gate.reshape(-1, gate.shape[-1])).reshape(1, n, -1)
            xn, gate = layer.post_attention_layernorm(h, cond=cond)
            h = h + _gated(torch, layer.mlp(xn), gate)
        h, _ = self.expert.norm(h, cond)
        return m.action_out_proj(h)


def _gated(torch, y, gate):
    """`y * gate`, written for LiteRT. Each Euler step's gate is a constant of the unrolled head,
    and the converter's fully connected and multiply fusion (FuseFullyConnectedAndMul,
    tensorflow/compiler/mlir/lite/transforms/optimize_pass.cc) folds a constant multiply of the
    same rank into the weight before it, writing that weight once per step. Clamping `y` to
    ±GATE_CLAMP, which changes only a value beyond 3e38, keeps the multiply apart and the weight
    once. The operands are of one rank, (n, width) by (1, width) or (1, n, width) by
    (1, 1, width): LiteRT's Metal GPU (ai-edge-litert 2.4.1) multiplied a 2-D tensor by a
    constant (1, 1, width) wrongly (max |Δ| 13.6 against the CPU on random inputs,
    2026-12-26)."""
    return torch.clamp(y, -GATE_CLAMP, GATE_CLAMP) * gate


def step_times(steps):
    """The timestep of each Euler step, as LeRobot's euler_integrate computes it (NOISE_AT_ONE,
    uniform, no RTC): 1 + k * (-1 / steps) in Python floats, then float32."""
    dt = -1.0 / steps
    return [1.0 + k * dt for k in range(steps)], dt


def time_embeddings(torch, model, steps):
    """The sinusoidal embedding of each Euler step's timestep as LeRobot computes it in
    embed_suffix (create_sinusoidal_pos_embedding in float64, cast to float32), (steps, 1,
    width)."""
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

    times, _ = step_times(steps)
    rows = []
    for t in times:
        tt = torch.full((1,), t, dtype=torch.float32)
        emb = create_sinusoidal_pos_embedding(tt, model.action_in_proj.out_features,
                                              min_period=model.config.min_period,
                                              max_period=model.config.max_period,
                                              device=tt.device)
        rows.append(emb.type(torch.float32))
    return torch.stack(rows)


def head_graph(torch, model, length, steps):
    """The action expert on the prefix's keys and values, its pad mask, the count of its valid
    tokens (the suffix's position offset) and the noise, the Euler steps unrolled (steps of
    -1/steps from t = 1), each step's time embedding a float32 constant computed as LeRobot
    computes it: the (1, chunk_size, max_action_dim) sample_actions returns."""
    nn = torch.nn
    expert_step = ExpertStep(torch, model, length)
    rot = model.paligemma_with_expert.gemma_expert.model.rotary_emb
    _, dt = step_times(steps)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model
            self.register_buffer("temb", time_embeddings(torch, model, steps))
            self.register_buffer("inv", rot.inv_freq.detach().float().clone())
            self.scale = float(rot.attention_scaling)

        def forward(self, keys, values, pad, offset, noise):
            cos, sin = expert_step.tables(offset, self.inv, self.scale)
            bias = expert_step.bias(pad)
            x = noise
            for k in range(steps):
                v = expert_step.velocity(x, self.temb[k], keys, values, bias, cos, sin)
                x = x + dt * v
            return x

    return Head().eval()


def graph_inputs(torch, np, records, lay):
    """Per graph, per probe: the inputs (numpy, the graph's dtypes) and LeRobot's output for them.

    embed: the prompt's ids -> LeRobot's language embedding; vision: each present camera's
    preprocessed image -> its image tokens; prefix: LeRobot's prefix, pad mask and positions ->
    its cached keys and values; head: those keys and values, the pad mask, the offset and the
    noise -> sample_actions' output."""
    out = {"embed": [], "vision": [], "prefix": [], "head": []}
    for r in records:
        pad = r["pad"].numpy().astype(np.float32)
        out["embed"].append({"inputs": (r["tokens"].numpy().astype(np.int32),),
                             "golden": [r["lang"].numpy()], "n": None})
        for image, mask, emb in zip(r["images"], r["img_masks"], r["image_embs"]):
            if bool(mask.reshape(-1)[0]):
                out["vision"].append({"inputs": (image.numpy(),), "golden": [emb.numpy()],
                                      "n": None})
        out["prefix"].append({"inputs": (r["prefix_embs"].numpy(), pad,
                                         r["positions"].numpy().astype(np.float32)),
                              "golden": [r["keys"].numpy(), r["values"].numpy()], "n": None})
        offset = np.asarray([pad.sum()], np.float32)
        out["head"].append({"inputs": (r["keys"].numpy(), r["values"].numpy(), pad, offset,
                                       r["noise"].numpy()),
                            "golden": [r["action_pred"].numpy()], "n": None})
    return out


def prefix_of(np, image_embs, img_masks, lang, masks, per_image, hidden):
    """The host glue before the prefix graph: each present camera's image tokens (an empty
    camera's are zeros: its mask keeps them out of every attention), the language embedding after
    them; the pad mask, the positions, the suffix's offset."""
    parts = [np.asarray(e, np.float32) if e is not None
             else np.zeros((1, per_image, hidden), np.float32) for e in image_embs]
    parts.append(np.asarray(lang, np.float32))
    embs = np.concatenate(parts, 1)
    pad = pad_mask_of(np, img_masks, masks, per_image)
    return embs, pad, positions_of(np, pad), np.asarray([pad.sum()], np.float32)


def torch_effect(torch, np, modules, inputs, graphs):
    """Each rewritten graph in torch against LeRobot on the same inputs: what the rewrites
    changed."""
    effect = {}
    for g in graphs:
        per = []
        for entry in inputs[g]:
            args = [torch.from_numpy(np.asarray(a)) for a in entry["inputs"]]
            with torch.no_grad():
                out = modules[g](*args)
            out = [o.numpy() for o in (out if isinstance(out, (tuple, list)) else [out])]
            per.append(compare(np, out, entry["golden"], entry["n"]))
        effect[g] = summary(np, per)
    return effect


def camera_feeds(r):
    """A record's preprocessed images and masks as numpy, in the prefix's camera order."""
    return ([i.numpy() for i in r["images"]],
            [bool(m.reshape(-1)[0]) for m in r["img_masks"]])


def processor_normalization(pipeline):
    """What the pipeline's one normalizer or unnormalizer step applies, as text: per feature type
    among the features it handles, its norm_map's mode, IDENTITY for a type the map leaves out
    (_NormalizationMixin, lerobot processor/normalize_processor.py:332). The postprocessor
    handles the action alone, whatever else its norm_map lists."""
    steps = [s for s in pipeline.steps if getattr(s, "norm_map", None) is not None]
    if len(steps) != 1:
        raise RuntimeError(f"the processor has {len(steps)} normalizing steps, not one")
    step = steps[0]
    text = lambda x: str(getattr(x, "value", x))  # noqa: E731
    modes = {text(k): text(v) for k, v in step.norm_map.items()}
    handled = sorted({text(f.type) for f in (getattr(step, "features", None) or {}).values()})
    if not handled:
        raise RuntimeError("the processor's normalizing step handles no feature")
    return {t: modes.get(t, "IDENTITY") for t in handled}


def state_normalization(pipeline):
    """How the pipeline's normalizer types and normalises `observation.state`, the key the state
    reaches the prompt by (lerobot 0.7.1 policies/pi05/processor_pi05.py reads OBS_STATE before
    it digitizes it), as text; None when its features do not list that key."""
    step = next(s for s in pipeline.steps if getattr(s, "norm_map", None) is not None)
    feature = (getattr(step, "features", None) or {}).get("observation.state")
    if feature is None:
        return None
    text = lambda x: str(getattr(x, "value", x))  # noqa: E731
    kind = text(feature.type)
    modes = {text(k): text(v) for k, v in step.norm_map.items()}
    return {"key": "observation.state", "type": kind, "mode": modes.get(kind, "IDENTITY")}


def pi05_interface(policy, pre, lay, post, policy_dir):
    cfg = policy.config
    state, action = cfg.robot_state_feature, cfg.action_feature
    expert = policy.model.paligemma_with_expert.gemma_expert.model
    tokenizer = next(s for s in pre.steps if type(s).__name__ == "TokenizerProcessorStep")
    return {
        "camera_keys": lay["camera_order"],
        "cameras": lay["cameras"],
        "empty_cameras": lay["empty_cameras"],
        "camera_shapes": {k: camera_shape(cfg.image_features[k]) for k in lay["camera_order"]},
        "image_resolution": [int(x) for x in cfg.image_resolution],
        "state_dim": int(state.shape[0]) if state is not None else None,
        "action_dim": int(action.shape[0]) if action is not None else None,
        "max_state_dim": int(cfg.max_state_dim),
        "max_action_dim": int(cfg.max_action_dim),
        "chunk_size": int(cfg.chunk_size),
        "n_action_steps": int(cfg.n_action_steps),
        "num_inference_steps": int(cfg.num_inference_steps),
        "width": lay["width"],
        "tokens_per_image": lay["tokens_per_image"],
        "prefix_length": lay["prefix_length"],
        "layers": len(expert.layers),
        "head_dim": int(expert.layers[0].self_attn.head_dim),
        "hidden": int(policy.model.paligemma_with_expert.paligemma.config.text_config
                      .hidden_size),
        **tokenizer_reference(tokenizer, policy_dir),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer.input_tokenizer),
        "pad_token_id": int(tokenizer.input_tokenizer.pad_token_id),
        "template": "Task: {task}, State: {state_bins};\nAction: ",
        # What the processors beside the graphs apply; the config's mapping beside it, which
        # the host refuses when it differs (`vla_pi05.raw_interface_problem`).
        "normalization": processor_normalization(pre),
        "state_feature": state_normalization(pre),
        "postprocessor_normalization": processor_normalization(post),
        "config_normalization": {str(getattr(k, "value", k)): str(getattr(v, "value", v))
                                 for k, v in cfg.normalization_mapping.items()},
    }
'''

__all__ = ["GRAPHS_SOURCE", "GROOT_HELPERS", "LOADER_SOURCE", "SCRIPT_HEAD", "script_functions"]
