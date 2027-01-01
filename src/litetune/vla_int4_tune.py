"""Tuning after GPTQ: what brings SmolVLA's four-bit actions near the float policy's.

Without a GPU, `int4` is GPTQ's alone, every linear layer four bits in either format. Where the
export environment sees a GPU, the script of `convert litertlm` or `convert onnx` puts every
linear layer on the four-bit grid of its format by GPTQ (LiteRT's blocks of 32 cannot hold
SmolVLA's 720-wide layers, which are int4 with one scale a row there) and tunes what is not an
integer: the grids' scales, one bias per output, and the norms.
The integers stay GPTQ's. The teacher is the float policy itself: on frames of the split's
training episodes and the same noise, the loss is the distance between the two policies' action
chunks. No label is read, and no recipe name or flag is added: `int4` is this where it can run
and the untuned file where it cannot, and the report says which and why.

On lerobot/smolvla_libero the tuned files completed 0.8400 (ONNX) and 0.8425 (LiteRT) of 400
LIBERO episodes against 0.8350 for float32 (MEASUREMENTS.md, "int4 tuned on a GPU").

`TUNE_SOURCE` runs inside the export environment, embedded in both scripts after
`vla_litert.GPTQ_CALIBRATION_SOURCE`, whose dataset helpers it uses.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Final

from litetune import devices

# MatMulNBits' block for the tuned ONNX file: 16 input columns with a zero point each.
TUNED_ONNX_BLOCK: Final = 16

# What the script tunes with (`TUNE_SOURCE`), the settings of the measured ONNX file: frames to
# fit on and frames of other episodes to choose the best step by; episodes drawn per task; each
# phase is (steps, learning rate), and starts from the best step so far. 4e-4 diverged.
TUNING: Final[Mapping[str, Any]] = {
    "fit_frames": 800,
    "choose_frames": 100,
    "episodes_per_task": 12,
    "min_episodes": 60,
    "min_fit_frames": 64,
    "min_choose_frames": 8,
    "hessian_frames": 256,
    "batch": 8,
    "phases": [[160, 2e-4], [240, 1e-4]],
    "check_every": 40,
    "min_gain": 0.1,
    "seed": 5,
}


# The share of the script's time limit tuning may take: the rest is for the untuned file, should
# the tuned file not be kept. Its GPTQ took 4798 s on a Mac mini's CPU (MEASUREMENTS.md, "int4
# with int8 layers").
TIME_SHARE: Final = 0.5


def tuning_spec(timeout_s: float) -> dict[str, Any]:
    """`TUNING`, with the operator's `LITETUNE_DEVICE` ("cpu" there means no tuning) and the
    seconds it may take of the script's `timeout_s`."""
    return {
        **TUNING,
        "device": devices.device_setting(os.environ),
        "max_seconds": timeout_s * TIME_SHARE,
    }


def tuned(record: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The account of the tuning an int4 record holds, when the file is the tuned one."""
    said = record.get("tuning") if isinstance(record, Mapping) else None
    return said if isinstance(said, dict) and said.get("tuned") is True else None


def tuning_note(record: Mapping[str, Any]) -> str:
    """What the int4 check adds about tuning: what it did, or why not."""
    said = record.get("tuning")
    if not isinstance(said, dict):
        return ""
    if said.get("tuned") is not True:
        return f"; not tuned: {said.get('reason')}"
    return (
        f"; tuned on {said.get('device')} for {said.get('steps')} steps on "
        f"{said.get('fit_frames')} frames of {said.get('fit_episodes')} training episodes: "
        f"distance to the float policy's actions {said.get('error_before'):.4f} before, "
        f"{said.get('error_after'):.4f} after, on {said.get('choose_frames')} frames of "
        f"{said.get('choose_episodes')} others, which also chose the step"
    )


TUNE_SOURCE: Final = r'''
import os
import re

# Free GPU memory asked for a micro-batch of so many frames, most first; below the last, no tuning.
# lerobot/smolvla_libero's peaked at 25.5, 16.4 and 13.0 GB on a Mac's GPU (2026-12-21).
MICRO_BATCHES = ((4, 28e9), (2, 18e9), (1, 14e9))
# What the frames held in memory may take; larger pictures give fewer frames.
FRAME_BYTES = 8e9
# Embedding tables of at least this many values (the token table) are int8 by rows in the ONNX
# file, and in the policy while it is tuned for one.
TABLE_VALUES = 4_000_000
# Steps after which the time the rest will take is known well enough to give up on it.
PACE_STEPS = 10


class NotTuned(Exception):
    """Why int4 is not tuned on this machine or with these frames."""


def available_memory():
    """The machine's memory not in use by any program: a Mac's GPU shares it, and Metal counts
    only what this process holds. psutil is accelerate's own dependency."""
    import psutil

    return psutil.virtual_memory().available


def without_paths(text):
    """`text` with each absolute path cut to its last part: a record is published, and a path
    names the machine it was made on."""
    return re.sub(r"(?<![\w.])(?:[A-Za-z]:)?[\\/](?:[^\s'\":,\\/]+[\\/])+", "", text)


def parity_problem(block):
    """What a parity block says is wrong with a file, or None. A file whose signature or output is
    not the interface's has not been run on every input."""
    if len(block.get("per_input") or ()) != block["probe_inputs"]:
        return "it does not take the policy's inputs or return its actions"
    if block.get("finite") is not True:
        return "its actions are not finite"
    return None


def tuning_device(torch, setting):
    """(device, frames per micro-batch) of the GPU to tune on, or NotTuned."""
    if setting == "cpu":
        raise NotTuned("LITETUNE_DEVICE is cpu")
    if torch.cuda.is_available():
        device, free = "cuda", torch.cuda.mem_get_info()[0]
    elif torch.backends.mps.is_available():
        device = "mps"
        free = min(torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory(),
                   available_memory())
    else:
        raise NotTuned("no GPU to tune int4 on")
    for micro, needed in MICRO_BATCHES:
        if free >= needed:
            return device, micro
    raise NotTuned(f"tuning int4 takes {MICRO_BATCHES[-1][1] / 1e9:.0f} GB of free GPU memory, "
                   f"and this {device} has {free / 1e9:.0f}")


def free_memory(torch, device):
    if device in ("cuda", "mps"):
        getattr(torch, device).empty_cache()


def release_gpu(torch):
    """Give back what the tuning held: the export after it runs on the CPU, beside it on a Mac."""
    import gc

    gc.collect()
    free_memory(torch, "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu")


def held_out(rng, episodes, task_of):
    """`episodes` as (to fit on, to choose the best step by): about one in six of each task's, and
    none of a task that has only one."""
    by_task = {}
    for e in episodes:
        by_task.setdefault(task_of[e], []).append(e)
    choose = set()
    for task in sorted(by_task):
        own = by_task[task]
        if len(own) > 1:
            choose.update(rng.sample(own, max(1, len(own) // 6)))
    return [e for e in episodes if e not in choose], sorted(choose)


def hessian_share(episodes, wanted):
    index = list(range(0, len(episodes), max(1, len(episodes) // wanted)))
    return {"hessian_index": index, "hessian_frames": len(index),
            "hessian_episodes": len({episodes[i] for i in index})}


def tuning_frames(torch, policy, cal, tune):
    """The frames to fit on and to choose by, each through the policy's own preprocessor:
    ({key: tensor over frames} twice, a record). Episodes of one part are not in the other."""
    import random
    from torch.utils.data import default_collate

    rng = random.Random(cal["seed"])
    dataset_of, pre, task_of, pool = calibration_dataset(torch, policy, cal)
    tasks = len({task_of[e] for e in pool})
    wanted = max(tune["min_episodes"], tune["episodes_per_task"] * tasks)
    episodes = episodes_by_task(rng, pool, task_of, wanted, tune["fit_frames"])
    fit, choose = held_out(rng, episodes, task_of)
    if not choose:
        raise NotTuned(f"no two training episodes of one task among the {len(episodes)} drawn, so "
                       "none to hold out while tuning")
    dataset = dataset_of(episodes)
    of_row = [int(e) for e in dataset.hf_dataset["episode_index"]]
    width = policy.config.tokenizer_max_length
    keys = [*policy.config.image_features, "observation.state",
            "observation.language.tokens", "observation.language.attention_mask"]

    def frame_bytes(row):
        batch = pre(default_collate([dataset[row]]))
        return sum(batch[k].numel() * 2 for k in policy.config.image_features if k in batch)

    room = FRAME_BYTES / max(1, frame_bytes(0)) / (tune["fit_frames"] + tune["choose_frames"])

    def taken(part, frames):
        frames = min(frames, int(frames * room))
        part = set(part)
        rows = [r for r, e in enumerate(of_row) if e in part]
        rows = [rows[i] for i in frames_by_task(rng, [task_of[of_row[r]] for r in rows], frames)]
        held = {}
        for r in rows:
            batch = pre(default_collate([dataset[r]]))
            for key in keys:
                if key not in batch:
                    continue
                v = batch[key]
                if key.startswith("observation.language."):
                    # Padding is masked out; the graph's language input is this wide.
                    v = torch.nn.functional.pad(v, (0, width - v.shape[-1]))
                elif key != "observation.state":
                    v = v.to(torch.float16)  # pixels in [0, 1], within 2.5e-4
                held.setdefault(key, []).append(v)
        # One key at a time, so only one is ever held twice.
        return {k: torch.cat(held.pop(k)) for k in list(held)}, [of_row[r] for r in rows]

    fit_batch, fit_of = taken(fit, tune["fit_frames"])
    choose_batch, choose_of = taken(choose, tune["choose_frames"])
    n_fit, n_choose = len(fit_of), len(choose_of)
    if n_fit < tune["min_fit_frames"] or n_choose < tune["min_choose_frames"]:
        raise NotTuned(f"{n_fit} frames to tune on and {n_choose} to hold out, fewer than "
                       f"{tune['min_fit_frames']} and {tune['min_choose_frames']}")
    return fit_batch, choose_batch, {
        "tasks": len({task_of[e] for e in fit_of}), "fit_episodes": len(set(fit_of)),
        "fit_frames": n_fit, "choose_episodes": len(set(choose_of)), "choose_frames": n_choose,
        # The first pass over the policy, for GPTQ, takes these of the frames to fit on.
        **hessian_share(fit_of, tune["hessian_frames"])}


def policy_actions(torch, policy, batch, index, noise, device):
    """`sample_actions` on the frames `index` names, as `predict_action_chunk` prepares them but
    with gradients, over the action's own columns."""
    part = {k: v[index].to(device) for k, v in batch.items()}
    part = {k: v.float() if v.is_floating_point() else v for k, v in part.items()}
    part = policy._prepare_batch(part)
    images, masks = policy.prepare_images(part)
    out = policy.model.sample_actions(
        images, masks, part["observation.language.tokens"],
        part["observation.language.attention_mask"].bool(), policy.prepare_state(part),
        noise=noise.to(device))
    return out[:, :, :policy.config.action_feature.shape[0]].float()


def frame_noise(torch, policy, count, seed):
    cfg = policy.config
    return torch.randn((count, cfg.chunk_size, cfg.max_action_dim),
                       generator=torch.Generator().manual_seed(seed))


def layer_statistics(torch, policy, batch, index, size, device, seed):
    """What each linear layer reads and gives in the float policy on the frames `index` names:
    ({name: 2/N X^T X, float64}, {name: rms of the output around its mean over rows}). A layer no
    frame reaches is in neither."""
    import math

    linears = {n: m for n, m in policy.model.named_modules() if isinstance(m, torch.nn.Linear)}
    sums, rows, spread, calls, now = {}, {}, {}, {}, {}

    def hook_for(name):
        def hook(module, inputs, output):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            y = output.detach().reshape(-1, output.shape[-1]).float()
            part = x.T @ x
            now[name] = part if name not in now else now[name] + part
            rows[name] = rows.get(name, 0) + int(x.shape[0])
            var = y.var(dim=0, unbiased=False).mean()
            spread[name] = var if name not in spread else spread[name] + var
            calls[name] = calls.get(name, 0) + 1
        return hook

    hooks = [m.register_forward_hook(hook_for(n)) for n, m in linears.items()]
    try:
        with torch.no_grad():
            noise = frame_noise(torch, policy, len(index), seed)
            for i in range(0, len(index), size):
                policy_actions(torch, policy, batch, index[i:i + size], noise[i:i + size], device)
                # A sum a batch in float32 on the GPU, the whole in float64 on the CPU.
                for name, part in now.items():
                    part = part.cpu().double()
                    sums[name] = part if name not in sums else sums[name] + part
                now.clear()
    finally:
        for h in hooks:
            h.remove()
    return ({n: (2.0 / rows[n]) * v.numpy() for n, v in sums.items()},
            {n: math.sqrt(float(v) / calls[n]) for n, v in spread.items()})


def grids(np, core, weights, hessians, target, block):
    """Every weight (N, K) on four bits by GPTQ, each from the float policy's own Hessian.
    `target` "onnx": blocks of `block` with zero points, {"q", "z", "s"}. "litert": symmetric
    blocks of `core.GROUP`; a width it does not divide, or one block wide, is int4 with one scale
    a row, {"w": values on that grid}, as `VLA_INT4`'s rules write them. Layers whose Hessians
    are equal, every entry (those that read one input), share one inverse."""
    import hashlib

    out = {}
    shared = {}
    for name in weights:
        h = np.ascontiguousarray(hessians[name])
        key = hashlib.sha256(memoryview(h)).hexdigest() + str(h.shape) + str(h.dtype)
        shared.setdefault(key, []).append(name)
    for names in shared.values():
        h = hinv = None
        for name in names:
            w = weights[name]
            k = w.shape[1]
            if target == "litert" and (k % core.GROUP or k == core.GROUP):
                if hinv is None:
                    hinv = core.inverse_factor(hessians[name])
                q, s = core.gptq_rows(w, hessians[name], hinv=hinv)
                q, s, _ = core.make_recoverable_rows(q, s, w)
                out[name] = {"w": core.dequantize_rows(q, s)}
                continue
            if hinv is None:
                h = padded_square(np, hessians[name], block)
                hinv = core.inverse_factor(h)
            padded = np.zeros((w.shape[0], h.shape[0]), dtype=np.float32)
            padded[:, :k] = w
            if target == "litert":
                q, s = core.gptq(padded, h, hinv=hinv)
                out[name] = {"q": q, "s": s}
            else:
                q, s, z = core.gptq_affine(padded, h, block, hinv=hinv)
                out[name] = {"q": q, "s": s, "z": z}
    return out


def padded_square(np, h, block):
    """Hessian `h` padded to whole blocks: the padding's diagonal is the mean of the live one,
    which leaves GPTQ's damping as it was, and correlates with nothing."""
    k = h.shape[0]
    kp = -(-k // block) * block
    if kp == k:
        return h
    live = np.diag(h)[np.diag(h) > 0]
    out = np.zeros((kp, kp), dtype=np.float64)
    out[:k, :k] = h
    out[np.arange(k, kp), np.arange(k, kp)] = float(live.mean()) if live.size else 1.0
    return out


def student_layer(torch, linear, grid, unit, target, device):
    """A drop-in for `linear` on its grid, whose scales and bias are trained and whose integers
    are not. `unit`, the rms of the layer's output, is what one unit of the bias moves it by."""
    nn, F = torch.nn, torch.nn.functional

    def int8_input(x):
        """LiteRT's dynamic int8: one asymmetric scale per row of the input, gradient 1."""
        with torch.no_grad():
            lo = x.amin(-1, keepdim=True).clamp(max=0)
            hi = x.amax(-1, keepdim=True).clamp(min=0)
            s = ((hi - lo) / 255).clamp_min(1e-12)
            zero = torch.round(-128 - lo / s).clamp(-128, 127)
            y = (torch.clamp(torch.round(x / s) + zero, -128, 127) - zero) * s
        return x + (y - x).detach()

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            # The policy reads a layer's weight for its dtype and device.
            self.weight = nn.Parameter(linear.weight.detach().to(device), requires_grad=False)
            self.bias = None
            self.start = (torch.zeros(self.out_features, device=device) if linear.bias is None
                          else linear.bias.detach().float().to(device))
            self.shift = nn.Parameter(torch.zeros(self.out_features, device=device))
            if "q" in grid:
                self.scales = torch.from_numpy(grid["s"]).to(device)
                q = torch.from_numpy(grid["q"]).float()
                q = q.reshape(self.out_features, self.scales.shape[1], -1)
                if "z" in grid:
                    q = q - torch.from_numpy(grid["z"]).float()[:, :, None]
                self.integers = q.to(device)
                self.gain = nn.Parameter(torch.zeros_like(self.scales))
            else:
                self.values = torch.from_numpy(grid["w"]).to(device)
                self.gain = nn.Parameter(torch.zeros((self.out_features, 1), device=device))

        def place(self):
            """The weight and bias of this step, made once for all the calls of the layer."""
            if "q" in grid:
                s = self.scales * (1 + self.gain)
                if target == "litert":
                    # As the file stores a block's scale (`core.stored_scale`), gradient 1.
                    kept = s.detach().to(torch.bfloat16).to(torch.float16).float()
                    s = s + (kept - s).detach()
                w = (self.integers * s[:, :, None]).reshape(self.out_features, -1)
                self.placed = w[:, :self.in_features]
            else:
                self.placed = self.values * (1 + self.gain)
            self.offset = self.start + self.shift * unit

        def forward(self, x):
            return F.linear(int8_input(x) if target == "litert" else x, self.placed, self.offset)

    return Student()


def tuned_norms(torch, model, target):
    """The norms whose scale is tuned. LiteRT's file leaves the vision encoder's alone, as the
    measured one did."""
    return {n: m for n, m in model.named_modules()
            if (type(m).__name__ == "LayerNorm" or "RMSNorm" in type(m).__name__)
            and getattr(m, "weight", None) is not None
            and not (target == "litert" and "vision_model" in n)}


def rows_int8(np, table):
    """A table as int8 with one scale a row: (integers, scales (rows, 1))."""
    s = np.maximum(np.abs(table).max(axis=1, keepdims=True), 1e-12).astype(np.float32) / 127
    s = s.astype(np.float32)
    return np.rint(table / s).astype(np.int8), s


def tuned_int4(torch, np, core, load_policy, cal, target, block):
    """Every linear layer of the policy on `target`'s four-bit grid, tuned
    to the float policy's actions. Returns ({"layers": {name: {"q", "s"[, "z"]} or {"w"}, each
    with "b"}, "norms": {name: weight}}, record); raises NotTuned where it cannot run or does not
    bring the actions nearer the float policy's."""
    import math

    started = time.time()
    tune = cal["tune"]
    device, micro = tuning_device(torch, tune["device"])
    teacher = load_policy()
    fit, choose, record = tuning_frames(torch, teacher, cal, tune)
    record["frames_seconds"] = time.time() - started
    if device == "mps":
        # Past what macOS recommends the Mac swaps; fail there instead, and take a smaller batch.
        torch.mps.set_per_process_memory_fraction(1.0)
    student = None
    try:
        teacher.model.to(device)
        for p in teacher.model.parameters():
            p.requires_grad_(False)
        index = record.pop("hessian_index")
        hessians, units = layer_statistics(torch, teacher, fit, index, tune["batch"], device,
                                           cal["seed"])
        linears = {n: m for n, m in teacher.model.named_modules()
                   if isinstance(m, torch.nn.Linear) and n in hessians}
        weights = {n: m.weight.detach().float().cpu().numpy() for n, m in linears.items()}
        began = time.time()
        grid = grids(np, core, weights, hessians, target, block)
        record["gptq_seconds"] = time.time() - began
        hessians.clear()
        weights.clear()

        student = load_policy()
        student.model.to(device)
        for p in student.model.parameters():
            p.requires_grad_(False)
        layers = {}
        for name in grid:
            linear = student.model.get_submodule(name)
            layers[name] = student_layer(torch, linear, grid[name], units[name], target, device)
            student.model.set_submodule(name, layers[name])
        norms = tuned_norms(torch, student.model, target)
        starts = {n: m.weight.detach().clone() for n, m in norms.items()}
        gains = {n: torch.nn.Parameter(torch.zeros_like(w)) for n, w in starts.items()}
        for m in norms.values():
            # A plain tensor in the parameter's place, set by `place` from the gain.
            del m._parameters["weight"]
        if target == "onnx":
            for m in student.model.modules():
                if isinstance(m, torch.nn.Embedding) and m.weight.numel() >= TABLE_VALUES:
                    q, s = rows_int8(np, m.weight.detach().float().cpu().numpy())
                    m.weight.data.copy_(torch.from_numpy(q * s))
        params = [p for layer in layers.values() for p in (layer.gain, layer.shift)]
        params += list(gains.values())

        def place():
            for layer in layers.values():
                layer.place()
            for n, m in norms.items():
                m.weight = starts[n] * (1 + gains[n])

        def actions(policy, batch, count, noise):
            size = tune["batch"]
            with torch.no_grad():
                return torch.cat([policy_actions(torch, policy, batch,
                                                 list(range(i, min(i + size, count))),
                                                 noise[i:i + size], device).cpu()
                                  for i in range(0, count, size)])

        chunk = teacher.config.chunk_size
        # The first fifth of a chunk weighs ten times the rest, and is what the steps are judged
        # by: a robot acts on the start of a chunk and then asks for the next.
        first = max(1, chunk // 5)
        weight = torch.full((chunk,), 0.1)
        weight[:first] = 1.0
        weight = (weight / weight.mean()).to(device)[None, :, None]
        n_choose = record["choose_frames"]
        choose_noise = frame_noise(torch, teacher, n_choose, tune["seed"] + 1)
        wanted = actions(teacher, choose, n_choose, choose_noise)
        best = {"error": math.inf, "step": 0, "params": None}
        checks = []

        def check(step):
            with torch.no_grad():
                place()
            got = actions(student, choose, n_choose, choose_noise)
            error = float((got - wanted)[:, :first].abs().mean())
            checks.append([step, error])
            if error < best["error"]:
                best.update({"error": error, "step": step,
                             "params": [p.detach().cpu().clone() for p in params]})

        def gradients(rows, noise):
            """One batch's gradients, in micro-batches; a smaller one where memory runs out."""
            nonlocal micro
            with torch.no_grad():
                target_actions = policy_actions(torch, teacher, fit, rows, noise, device)
            while True:
                try:
                    for p in params:
                        p.grad = None
                    for i in range(0, len(rows), micro):
                        place()
                        part = rows[i:i + micro]
                        got = policy_actions(torch, student, fit, part, noise[i:i + micro], device)
                        loss = torch.nn.functional.smooth_l1_loss(
                            got, target_actions[i:i + micro], reduction="none", beta=0.05)
                        loss = (loss * weight).mean() * len(part) / len(rows)
                        loss.backward()
                    return
                except RuntimeError as exc:
                    if "out of memory" not in str(exc) or micro == 1:
                        raise
                # The failed attempt's graph, or the next one runs on top of it.
                got = loss = None
                micro //= 2
                free_memory(torch, device)

        check(0)
        generator = torch.Generator().manual_seed(tune["seed"])
        order, done = [], 0
        stopped = None
        loop, total = time.time(), sum(steps for steps, _ in tune["phases"])
        for steps, rate in tune["phases"]:
            with torch.no_grad():
                for p, v in zip(params, best["params"]):
                    p.copy_(v.to(device))
            optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0, betas=(0.9, 0.95))
            for i in range(1, steps + 1):
                for group in optimizer.param_groups:
                    cosine = 0.5 * (1 + math.cos(math.pi * i / steps))
                    group["lr"] = rate * (0.05 + 0.95 * cosine) * min(1.0, i / 10)
                if len(order) < tune["batch"]:
                    order = torch.randperm(record["fit_frames"], generator=generator).tolist()
                rows, order = order[:tune["batch"]], order[tune["batch"]:]
                noise = torch.randn((len(rows), chunk, teacher.config.max_action_dim),
                                    generator=generator)
                gradients(rows, noise)
                size = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if not math.isfinite(size):
                    stopped = f"the gradient was not finite at step {done + i}"
                    break
                optimizer.step()
                if done + i == PACE_STEPS:
                    now = time.time()
                    whole = now - started + (now - loop) / PACE_STEPS * (total - PACE_STEPS)
                    if whole > tune["max_seconds"]:
                        raise NotTuned(f"tuning int4 on this {device} would take about "
                                       f"{whole / 60:.0f} minutes, more than the "
                                       f"{tune['max_seconds'] / 60:.0f} the time limit leaves it")
                if i % tune["check_every"] == 0 or i == steps:
                    check(done + i)
            done += i
            if stopped:
                break
        before, after = checks[0][1], best["error"]
        record.update({"device": device, "micro_batch": micro, "batch": tune["batch"],
                       "steps": done, "best_step": best["step"], "checks": checks,
                       "stopped": stopped, "error_before": before, "error_after": after,
                       "error_over": f"mean |difference| of the first {first} actions of a chunk"})
        # `not <=`: an error that is not a number is no gain either.
        if not after <= before * (1 - tune["min_gain"]):
            raise NotTuned(f"tuning moved the distance to the float policy's actions from "
                           f"{before:.4f} to {after:.4f}, less than {tune['min_gain']:.0%} nearer")
        with torch.no_grad():
            for p, v in zip(params, best["params"]):
                p.copy_(v.to(device))
            place()
        out = {"layers": {}, "norms": {n: m.weight.detach().cpu() for n, m in norms.items()}}
        for name, layer in layers.items():
            one = {"b": layer.offset.detach().cpu()}
            if "q" in grid[name]:
                s = (layer.scales * (1 + layer.gain)).detach().cpu().numpy()
                one.update(grid[name])
                one["s"] = s
            else:
                one["w"] = layer.placed.detach().cpu().numpy()
            out["layers"][name] = one
        record.update({"tuned": True, "layers": len(layers), "norms": len(norms),
                       "seconds": time.time() - started})
        return out, record
    finally:
        # The export that follows runs on the CPU: give the GPU's memory back.
        teacher.model.to("cpu")
        if student is not None:
            student.model = None
        free_memory(torch, device)


def put_tuned(torch, np, core, policy, tuned):
    """The tuned weights, biases and norms written into `policy`, whose module a graph is then
    exported from. Returns the undo."""
    modules = dict(policy.model.named_modules())
    saved = []

    def undo():
        with torch.no_grad():
            for module, weight, bias in reversed(saved):
                module.weight.copy_(weight)
                if bias is None:
                    if getattr(module, "bias", None) is not None:
                        module.bias = None
                else:
                    module.bias.copy_(bias)

    try:
        with torch.no_grad():
            for name, one in tuned["layers"].items():
                m = modules[name]
                saved.append((m, m.weight.detach().clone(),
                              None if m.bias is None else m.bias.detach().clone()))
                if "z" in one:
                    w = core.dequantize_affine(one["q"], one["s"], one["z"])
                elif "q" in one:
                    w = core.dequantize(one["q"], one["s"])
                else:
                    w = one["w"]
                m.weight.copy_(torch.from_numpy(np.ascontiguousarray(w[:, :m.in_features])))
                if m.bias is None:
                    m.bias = torch.nn.Parameter(one["b"].clone().to(m.weight.dtype),
                                                requires_grad=False)
                else:
                    m.bias.copy_(one["b"])
            for name, w in tuned["norms"].items():
                m = modules[name]
                saved.append((m, m.weight.detach().clone(),
                              None if getattr(m, "bias", None) is None
                              else m.bias.detach().clone()))
                m.weight.copy_(w)
    except Exception:
        undo()
        raise
    return undo


def tune_or_reason(torch, np, load_policy, cal, target, block):
    """`tuned_int4`, or why the untuned file is made instead: (tuned or None, record). A failure
    here never stops a conversion."""
    try:
        out = tuned_int4(torch, np, gptq_core(), load_policy, cal, target, block)
    except NotTuned as exc:
        out = None, {"tuned": False, "reason": without_paths(str(exc))}
    except Exception as exc:  # noqa: BLE001 -- the untuned file is made instead, saying why
        out = None, {"tuned": False,
                     "reason": without_paths(f"tuning failed: {type(exc).__name__}: {exc}")[:600],
                     "traceback": [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}"
                                   for f in traceback.extract_tb(exc.__traceback__)][-12:]}
    try:
        release_gpu(torch)
    except Exception as exc:  # noqa: BLE001 -- a GPU in a bad state must not stop the conversion
        out[1]["gpu_not_released"] = without_paths(f"{type(exc).__name__}: {exc}")[:300]
    return out


def not_kept(tuning, why):
    """The tuning's account once its file is not the one made: "tuned" false, and why."""
    return {**tuning, "tuned": False, "reason": without_paths(why)[:600]}
'''
