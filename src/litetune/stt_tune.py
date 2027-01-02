"""`tune` for a Whisper checkpoint on a speech split (`stt_prepare`).

`litetune tune --model openai/whisper-tiny --data D/split.json --output-dir T` lands here when
`--data` is a speech split (`stt_dataset.is_stt_split`). The training runs in `envs.TRAIN` as a
generated script; this process imports neither torch nor transformers.

**What is trained.** Each training clip becomes the sequence the app decodes
(`stt_dataset.PROMPT_TOKENS` with the row's language, then the transcript, then
`<|endoftext|>`), and the loss is taken on the transcript and the end token only. A row whose
sequence is longer than `stt_dataset.MAX_TOKENS`, the most the app decodes, is refused by id:
trained on, it would teach a transcript the app cuts. The clip goes in as the app gives it, a
30 s window zero padded, through the checkpoint's own feature extractor.

**Defaults, and where each comes from.**

- `--method lora`, rank 32, alpha 64, dropout 0.05, on every attention and MLP projection of the
  encoder and the decoder (`q_proj k_proj v_proj out_proj fc1 fc2`), merged into the weights
  after training: the configuration the spike measured on whisper-tiny and FLEURS Swahili
  (`measurements/2026-12-24-stt-spike/`, WER 1.1034 to 0.3533 on 487 held-out clips).
- learning rate 1e-3 for LoRA (that spike) and 1e-5 for `--method full`, the rate of
  Hugging Face's Whisper fine-tuning guide ("Fine-Tune Whisper For Multilingual ASR with
  Transformers", `learning_rate=1e-5`); linear warm-up over the first 50 steps (at most a tenth
  of the run), then cosine decay to 0; AdamW without weight decay; gradients clipped at 1.0.
- batch 16 and 5 epochs: the spike's.
- seed 0: litetune's default for every tune path.

**A row without a language.** The base checkpoint's own language detection
(`WhisperForConditionalGeneration.detect_language`) is run on those clips before training and
the most common answer is used for all of them; `T/litetune.json` records it, and `verify`
decodes those rows with it.

**What is written.** `T/model/` is a plain Hugging Face Whisper checkpoint (weights, config,
tokenizer and feature extractor), loaded back and compared tensor by tensor before it is moved
into place. `T/litetune.json` records the run (`stt_dataset.RECORD_SCHEMA`) with the sha256 of
every file in `T/model/`; `T/tune.json` is the report; `T/train.log` the script's output.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import devices, envs, jsonfile, owned, stt_dataset
from litetune._version import __version__
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.owned import InstallError, NotOurs, OwnedFolder, RecordRefused
from litetune.stt_dataset import SttError
from litetune.tune import _GPU_FAILURE_RE, DEVICE_CHECK, ENV_CHECK, METHODS, TRAINING_CHECK, _tail

logger = logging.getLogger(__name__)

SCHEMA: Final = "litetune.tune-stt/1"
MODEL_DIR: Final = "model"
REPORT_NAME: Final = "tune.json"
LOG_NAME: Final = "train.log"
OWNER_MARKER: Final = ".litetune-tune-stt-run"
STAGE_FILES: Final = (stt_dataset.RECORD_NAME, REPORT_NAME, LOG_NAME)
SCRIPT_NAME: Final = "stt_train_script.py"
SPEC_NAME: Final = "stt_train_spec.json"
RESULT_NAME: Final = "stt_train_result.json"

DEFAULT_METHOD: Final = "lora"
DEFAULT_EPOCHS: Final = 5.0
DEFAULT_BATCH_SIZE: Final = 16
DEFAULT_SEED: Final = 0
DEFAULT_LORA_RANK: Final = 32
DEFAULT_LORA_ALPHA: Final = 64
LORA_DROPOUT: Final = 0.05
LORA_TARGETS: Final = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
DEFAULT_LEARNING_RATE: Final = {"lora": 1e-3, "full": 1e-5}
WARMUP_STEPS: Final = 50
DEFAULT_TIMEOUT_S: Final = 12 * 3600
# The most clips without a language the base model is asked about; the answer is a majority,
# and a few dozen clips settle one.
DETECT_CLIPS: Final = 64

REQUEST_CHECK: Final = "stt tune request"
DATA_CHECK: Final = "speech split"
MODEL_CHECK: Final = "base Whisper checkpoint"
ROWS_CHECK: Final = "transcripts fit the decoder"
CHECKPOINT_CHECK: Final = "merged checkpoint written"
REPORT_CHECK: Final = "tune.json written"
# The check a run that raised part-way records, so its tune.json does not read as passed.
RUN_CHECK: Final = "stt tune finished"

REFUSED_EXIT: Final = 3

# The LLM and VLA flags this path does not read, refused by name rather than ignored.
OTHER_FLAGS: Final[tuple[tuple[str, str], ...]] = (
    ("prompt_mode", "--prompt-mode"),
    ("force_prompt_mode", "--force-prompt-mode"),
    ("declarations", "--declarations"),
    ("decision", "--decision"),
    ("heldout", "--heldout"),
    ("tasks", "--tasks"),
    ("vision_tokens", "--vision-tokens"),
    ("adapter_targets", "--adapter-targets"),
    ("quantized_base", "--quantized-base"),
    ("delivery", "--delivery"),
    ("attn_implementation", "--attn-implementation"),
    ("resume", "--resume"),
)

# The LLM recipe flag this path has no value for, with why; refused with the reason.
UNSET_RECIPE_FLAGS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "max_seq_length",
        "--max-seq-length",
        f"the app decodes at most {stt_dataset.MAX_TOKENS} tokens, the prompt and the end token "
        "included, and the run refuses a longer transcript by its row; the recipe has no token "
        "limit of its own to set",
    ),
)

# The one dtype the Whisper script trains in (`torch.float32` where it loads the base).
TRAIN_DTYPE: Final = "float32"


class SttTuneError(SttError):
    """A speech tune request that cannot run, with the reason. Not a statement about a model."""


def _train_env() -> envs.StageEnv:
    return envs.TRAIN


@dataclass(frozen=True)
class SttTuneRequest:
    """One Whisper fine-tune. A field left None takes the default its constant documents."""

    data: Path
    output_dir: Path
    model: str = "openai/whisper-tiny"
    method: str = DEFAULT_METHOD
    lora_rank: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float | None = None
    learning_rate: float | None = None
    batch_size: int | None = None
    # Clips per forward pass; a batch is accumulated over passes of this many. None: one pass.
    micro_batch_size: int | None = None
    epochs: float | None = None
    seed: int | None = None
    # Read to be refused unless it is TRAIN_DTYPE, the only dtype the script trains in.
    dtype: str | None = None
    revision: str | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    env: envs.StageEnv = field(default_factory=_train_env)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", Path(self.data))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.method not in METHODS:
            raise SttTuneError(
                f"--method {self.method}: a Whisper run is one of {', '.join(METHODS)}"
            )
        if self.method != "lora":
            given = [
                f
                for f, v in (
                    ("--lora-rank", self.lora_rank),
                    ("--lora-alpha", self.lora_alpha),
                    ("--lora-dropout", self.lora_dropout),
                )
                if v is not None
            ]
            if given:
                raise SttTuneError(
                    f"{', '.join(given)}: read with --method lora only; this is a {self.method} run"
                )
        for flag, value in (
            ("--lora-rank", self.lora_rank),
            ("--lora-alpha", self.lora_alpha),
            ("--batch-size", self.batch_size),
            ("--micro-batch-size", self.micro_batch_size),
        ):
            if value is not None and (isinstance(value, bool) or value < 1):
                raise SttTuneError(f"{flag} must be a positive integer, got {value!r}")
        batch = self.batch_size or DEFAULT_BATCH_SIZE
        if self.micro_batch_size is not None and self.micro_batch_size > batch:
            raise SttTuneError(
                f"--micro-batch-size {self.micro_batch_size}: more than the batch of {batch} "
                "clips it splits"
            )
        if self.dtype is not None and self.dtype != TRAIN_DTYPE:
            raise SttTuneError(
                f"--dtype {self.dtype}: the Whisper recipe trains in {TRAIN_DTYPE} on every "
                f"device; pass --dtype {TRAIN_DTYPE} or leave it out"
            )
        for flag, number in (("--learning-rate", self.learning_rate), ("--epochs", self.epochs)):
            if number is not None and not (math.isfinite(number) and number > 0):
                raise SttTuneError(f"{flag} must be a positive number, got {number!r}")
        if self.seed is not None and (isinstance(self.seed, bool) or self.seed < 0):
            raise SttTuneError(f"--seed must be a non-negative integer, got {self.seed!r}")
        if self.lora_dropout is not None and (
            isinstance(self.lora_dropout, bool)
            or not isinstance(self.lora_dropout, int | float)
            or not (math.isfinite(self.lora_dropout) and 0 <= self.lora_dropout < 1)
        ):
            raise SttTuneError(
                f"--lora-dropout must be at least 0 and below 1, got {self.lora_dropout!r}"
            )
        if self.timeout_s < 1:
            raise SttTuneError(f"--timeout-s must be at least 1, got {self.timeout_s}")
        if self.model_is_local and self.revision is not None:
            raise SttTuneError(
                f"--revision {self.revision}: {self.model} is a local folder, which has no revision"
            )
        if not stt_dataset.is_stt_model(self.model):
            raise SttTuneError(
                f"--model {self.model}: --data is a speech split, which trains a Whisper "
                f"checkpoint "
                f"({', '.join(stt_dataset.MODELS)}, or a local folder of one)"
            )

    @property
    def model_is_local(self) -> bool:
        return Path(self.model).is_dir()

    @property
    def resolved_revision(self) -> str | None:
        if self.model_is_local:
            return None
        return self.revision or stt_dataset.MODELS.get(self.model)

    @property
    def rate(self) -> float:
        return (
            self.learning_rate
            if self.learning_rate is not None
            else DEFAULT_LEARNING_RATE[self.method]
        )

    def settings(self) -> dict[str, Any]:
        lora = self.method == "lora"
        return {
            "method": self.method,
            "epochs": self.epochs if self.epochs is not None else DEFAULT_EPOCHS,
            "batch_size": self.batch_size or DEFAULT_BATCH_SIZE,
            "learning_rate": self.rate,
            "warmup_steps": WARMUP_STEPS,
            "seed": self.seed if self.seed is not None else DEFAULT_SEED,
            "lora_rank": (self.lora_rank or DEFAULT_LORA_RANK) if lora else None,
            "lora_alpha": (self.lora_alpha or DEFAULT_LORA_ALPHA) if lora else None,
            "lora_dropout": (
                (self.lora_dropout if self.lora_dropout is not None else LORA_DROPOUT)
                if lora
                else None
            ),
            "lora_targets": list(LORA_TARGETS) if lora else None,
            # Only when given, so a run without it records and trains as before.
            **(
                {"micro_batch_size": self.micro_batch_size}
                if self.micro_batch_size is not None
                else {}
            ),
            **({"dtype": self.dtype} if self.dtype is not None else {}),
        }


def plan_steps(epochs: float, rows: int, batch_size: int) -> int:
    """Optimizer steps for `epochs` passes over `rows` at `batch_size`: each pass ends on its own
    partial batch, as the training loop takes them (one shuffled order per pass)."""
    return max(1, math.ceil(epochs * math.ceil(rows / batch_size)))


@dataclass
class SttTuneResult:
    request: SttTuneRequest
    checks: CheckSet
    split_path: Path | None = None
    split_sha256: str | None = None
    train_rows: int = 0
    steps: int = 0
    device: str | None = None
    seconds: float | None = None
    returncode: int | None = None
    script: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    model_dir: Path | None = None
    run_id: str | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def limitation(self, text: str) -> None:
        if text not in self.limitations:
            self.limitations.append(text)

    def as_dict(self) -> dict[str, Any]:
        r = self.request
        return {
            "schema": SCHEMA,
            "litetune_version": __version__,
            "outcome": self.outcome.value,
            "direction": stt_dataset.DIRECTION,
            "model": r.model,
            "revision": r.resolved_revision,
            "data": str(r.data),
            "split_sha256": self.split_sha256,
            "output_dir": str(r.output_dir),
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "settings": r.settings(),
            "train_rows": self.train_rows,
            "steps": self.steps,
            "device": self.device,
            "seconds": round(self.seconds, 3) if self.seconds is not None else None,
            "language": self.script.get("language"),
            "detected_language": self.script.get("detected"),
            "loss": self.script.get("loss"),
            "versions": self.script.get("versions"),
            "checks": self.checks.as_dict()["checks"],
            "limitations": self.limitations,
        }


def summarise(result: SttTuneResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    s = result.request.settings()
    lines.append(
        f"  {result.request.model} ({s['method']}), {result.train_rows} clips, "
        f"{result.steps} steps "
        f"at batch {s['batch_size']}, learning rate {s['learning_rate']:g}"
    )
    loss = result.script.get("loss") or {}
    if loss.get("first") is not None and loss.get("last") is not None:
        lines.append(f"  loss {loss['first']:.4f} → {loss['last']:.4f}")
    if result.model_dir is not None:
        lines.append(f"  {result.model_dir}")
    for check in result.checks.checks:
        if check.outcome != Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name}: {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines


# --- the script that runs in envs.TRAIN ----------------------------------------------------------

_TRAIN_SCRIPT: Final = (
    (
        r"""
import json, math, os, random, sys, time

REFUSED_EXIT = @REFUSED_EXIT@
WINDOW = @WINDOW@
SAMPLE_RATE = @SAMPLE_RATE@
MAX_TOKENS = @MAX_TOKENS@
MEL_BINS = @MEL_BINS@
PROMPT_TOKENS = @PROMPT_TOKENS@
END_TOKEN = @END_TOKEN@
LANGUAGES = @LANGUAGES@
"""
        + stt_dataset.CLIP_SOURCE
        + r"""

def write(path, record):
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1)
    os.replace(path + ".tmp", path)


def label_slice(prompt_len, sequence_len):
    # The decoder is fed the sequence without its last token, and position i is scored on
    # token i + 1: the transcript and the end token, sequence[prompt_len:], are the labels of
    # positions prompt_len - 1 to sequence_len - 2.
    return slice(prompt_len - 1, sequence_len - 1)


def passes(batch, micro):
    # The batch's forward passes, each with what its mean loss is weighted by. The loss is the
    # mean over the batch's labelled tokens (the transcript and the end token of each row), so a
    # pass over part of the batch counts by its share of them, and the gradients the passes add
    # up are the whole batch's. One pass over the whole batch, without a micro-batch: weight None.
    if not micro or micro >= len(batch):
        return [(batch, None)]
    labelled = sum(len(y) - len(prompt) for _, prompt, y in batch)
    parts = [batch[first:first + micro] for first in range(0, len(batch), micro)]
    return [(part, sum(len(y) - len(prompt) for _, prompt, y in part) / labelled)
            for part in parts]


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    out = {"stage": "model"}
    result_path = spec["result_out"]

    def refuse(check, text):
        out.update(refused=text, refused_check=check)
        write(result_path, out)
        sys.exit(REFUSED_EXIT)

    import numpy as np
    import torch
    import transformers
    out["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    write(result_path, out)
    seed = spec["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = spec.get("device") or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    out["device"] = device
    kw = {"revision": spec["revision"]} if spec.get("revision") else {}
    config = transformers.AutoConfig.from_pretrained(spec["model"], **kw)
    if config.model_type != "whisper":
        refuse("model", "%s is a %r checkpoint, not a Whisper" % (spec["model"], config.model_type))
    if config.num_mel_bins != MEL_BINS:
        refuse("model", "%s takes %d mel bins; the app's Whisper profile gives %d"
               % (spec["model"], config.num_mel_bins, MEL_BINS))
    processor = transformers.WhisperProcessor.from_pretrained(spec["model"], **kw)
    tok = processor.tokenizer
    model = transformers.WhisperForConditionalGeneration.from_pretrained(
        spec["model"], dtype=torch.float32, **kw)
    model.to(device)

    def features(clips):
        batch = np.zeros((len(clips), WINDOW), np.float32)
        for j, clip in enumerate(clips):
            samples = clip_samples(clip["audio"], clip["sha256"])
            batch[j, : len(samples)] = samples
        return torch.from_numpy(processor.feature_extractor(
            list(batch), sampling_rate=SAMPLE_RATE, return_tensors="np").input_features).to(device)

    # -- a language for the rows that give none ------------------------------------------------
    out["stage"] = "language"
    write(result_path, out)
    rows = spec["train"]
    unset = [r for r in rows if not r.get("language")]
    detected = None
    if unset:
        model.eval()
        votes = {}
        ask = unset[: spec["detect_clips"]]
        with torch.no_grad():
            for i in range(0, len(ask), 8):
                ids = model.detect_language(input_features=features(ask[i : i + 8]))
                for token in tok.convert_ids_to_tokens(ids.view(-1).tolist()):
                    votes[token] = votes.get(token, 0) + 1
        token = max(sorted(votes), key=lambda t: votes[t])
        detected = {"language": token.strip("<|>"), "votes": votes, "clips": len(ask)}
        if detected["language"] not in LANGUAGES:
            refuse("model", "the base model detected %r on the rows without a language, which is "
                   "not a Whisper language token" % token)
    out["detected"] = detected

    # -- the sequences --------------------------------------------------------------------------
    out["stage"] = "data"
    write(result_path, out)
    end = tok.convert_tokens_to_ids(END_TOKEN)
    data, long, languages = [], [], {}
    for r in rows:
        lang = r.get("language") or detected["language"]
        languages[lang] = languages.get(lang, 0) + 1
        prompt = [tok.convert_tokens_to_ids(t.replace("{language}", lang)) for t in PROMPT_TOKENS]
        y = prompt + tok.encode(" " + r["completion"].strip(), add_special_tokens=False) + [end]
        if len(y) > MAX_TOKENS:
            long.append("%s (%d tokens)" % (r["id"], len(y)))
            continue
        data.append((r, prompt, y))
    if long:
        refuse("rows", "%d transcript(s) are longer than the %d tokens the app decodes, prompt and "
               "end token included: %s%s. Shorten or split them" % (
                   len(long), MAX_TOKENS, ", ".join(long[:10]),
                   " and more" if len(long) > 10 else ""))
    out["languages"] = languages
    # The rows' own majority, the detected language counted only for the rows that gave none.
    out["language"] = max(sorted(languages), key=lambda k: languages[k])

    # -- training ---------------------------------------------------------------------------------
    out["stage"] = "train"
    write(result_path, out)
    if spec["method"] == "lora":
        import peft
        out["versions"]["peft"] = peft.__version__
        model = peft.get_peft_model(model, peft.LoraConfig(
            r=spec["lora_rank"], lora_alpha=spec["lora_alpha"], lora_dropout=spec["lora_dropout"],
            target_modules=spec["lora_targets"]))
    before = {k: v.detach().to("cpu").clone()
              for k, v in model.state_dict().items() if "lora_" not in k}
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    out["trainable_parameters"] = sum(p.numel() for p in params)
    bs, steps = spec["batch_size"], spec["steps"]
    opt = torch.optim.AdamW(params, lr=spec["learning_rate"], weight_decay=0.0)
    warm = max(1, min(spec["warmup_steps"], steps // 10))

    def rate(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    shuffler = random.Random(seed)
    order, losses, step, started = [], [], 0, time.time()
    while step < steps:
        if not order:
            order = list(range(len(data)))
            shuffler.shuffle(order)
        batch = [data[order.pop()] for _ in range(min(bs, len(order)))]
        value = 0.0
        for part, share in passes(batch, spec.get("micro_batch_size")):
            x = features([r for r, _, _ in part])
            width = max(len(y) for _, _, y in part) - 1
            inp = torch.full((len(part), width), end, dtype=torch.long)
            lab = torch.full((len(part), width), -100, dtype=torch.long)
            for j, (_, prompt, y) in enumerate(part):
                inp[j, : len(y) - 1] = torch.tensor(y[:-1])
                lab[j, label_slice(len(prompt), len(y))] = torch.tensor(y[len(prompt):])
            loss = model(input_features=x, decoder_input_ids=inp.to(device),
                         labels=lab.to(device)).loss
            if share is not None:
                loss = loss * share
            value += float(loss.item())
            if not math.isfinite(value):
                out.update(failed="the loss is %r at step %d" % (value, step + 1))
                write(result_path, out)
                sys.exit(1)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        losses.append(value)
        if step == 1 or step % 20 == 0 or step == steps:
            print("step %d/%d loss %.4f lr %.2e %.0fs" % (
                step, steps, value, sched.get_last_lr()[0], time.time() - started), flush=True)
    tail = losses[-20:]
    out["loss"] = {"first": losses[0], "last": losses[-1], "last_20_mean": sum(tail) / len(tail)}
    out["train_seconds"] = time.time() - started

    # -- the merged checkpoint --------------------------------------------------------------------
    out["stage"] = "save"
    write(result_path, out)
    if spec["method"] == "lora":
        model = model.merge_and_unload()
    model = model.to("cpu").float().eval()
    saved = model.state_dict()
    plain = {k.replace("base_model.model.", "").replace(".base_layer", ""): v
             for k, v in before.items()}
    changed = sum(1 for k, v in saved.items() if k in plain and not torch.equal(plain[k], v))
    if changed == 0:
        out.update(failed="no tensor of the base changed in training")
        write(result_path, out)
        sys.exit(1)
    out["changed_tensors"] = changed
    model.save_pretrained(spec["model_out"])
    processor.save_pretrained(spec["model_out"])
    back = transformers.WhisperForConditionalGeneration.from_pretrained(
        spec["model_out"], dtype=torch.float32)
    differ = [k for k, v in back.state_dict().items()
              if k not in saved or not torch.equal(saved[k], v)]
    if differ:
        out.update(failed="the checkpoint read back differs from the one saved in %d tensor(s): %s"
                   % (len(differ), ", ".join(differ[:5])))
        write(result_path, out)
        sys.exit(1)
    out["stage"] = "done"
    write(result_path, out)


main()
"""
    )
    .replace("@REFUSED_EXIT@", repr(REFUSED_EXIT))
    .replace("@WINDOW@", repr(stt_dataset.WINDOW_SAMPLES))
    .replace("@SAMPLE_RATE@", repr(stt_dataset.SAMPLE_RATE))
    .replace("@MAX_TOKENS@", repr(stt_dataset.MAX_TOKENS))
    .replace("@MEL_BINS@", repr(stt_dataset.MEL_BINS))
    .replace("@PROMPT_TOKENS@", repr(stt_dataset.PROMPT_TOKENS))
    .replace("@END_TOKEN@", repr(stt_dataset.END_TOKEN))
    .replace("@LANGUAGES@", repr(stt_dataset.LANGUAGES))
)


# --- the run ------------------------------------------------------------------------------------


def _add(result: SttTuneResult, events: EventStream, check: Check) -> Check:
    result.checks.add(check)
    events.check(check)
    return check


def _model_files(model_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        p.name: {"bytes": p.stat().st_size, "sha256": stt_dataset.sha256_file(p)}
        for p in sorted(model_dir.iterdir())
        if p.is_file()
    }


def claim_output_dir(output_dir: Path) -> OwnedFolder:
    return OwnedFolder.claim(
        output_dir, OWNER_MARKER, files=STAGE_FILES, folders=(MODEL_DIR,), guarded=STAGE_FILES
    )


def run_stt_tune(request: SttTuneRequest, events: EventStream | None = None) -> SttTuneResult:
    """Train, merge and check one Whisper checkpoint; a request that cannot run raises
    `SttTuneError`, everything after the environment is involved is a check in the result."""
    events = events or EventStream(echo_json=False)
    result = SttTuneResult(request=request, checks=CheckSet(name=f"train:{request.model}:stt"))
    try:
        split = stt_dataset.read_split(request.data)
    except (OSError, SttError) as exc:
        raise SttTuneError(f"--data {request.data}: {exc}") from exc
    if not split.train:
        raise SttTuneError(f"--data {request.data} has no training clips")
    try:
        folder = claim_output_dir(request.output_dir)
    except (RecordRefused, NotOurs, OSError) as exc:
        raise SttTuneError(f"--output-dir: {exc}") from exc
    result.run_id = folder.marker
    # The report is written only once the stage began: a failure before that leaves an
    # earlier run's tune.json as it was, and only gives the folder back.
    started = False
    try:
        events.stage_started("train", model=request.model, direction=stt_dataset.DIRECTION)
        started = True
        _run(request, events, result, split, folder)
    except BaseException as exc:
        # The report the `finally` writes says so: without this it would carry the checks that
        # had passed so far, and a run that stopped half-way would read as passed.
        _add(result, events, Check.unchecked(RUN_CHECK, _stopped(exc)))
        raise
    finally:
        if started:
            _write_report(result, events, folder)
        try:
            folder.discard_staging()
        except OSError:
            logger.exception("could not remove the staging folder in %s", folder.root)
        folder.release()
    events.stage_finished(result.outcome.value, direction=stt_dataset.DIRECTION)
    return result


def _stopped(exc: BaseException) -> str:
    """Why the run stopped, in a line: the exception's type and the end of its first line."""
    first = (str(exc).strip().splitlines() or [""])[0]
    said = _tail(first, 300)
    return f"the run stopped before it finished ({type(exc).__name__}{': ' + said if said else ''})"


def _write_report(result: SttTuneResult, events: EventStream, folder: OwnedFolder) -> None:
    try:
        text = json.dumps(jsonfile.finite(result.as_dict()), indent=2)
        owned.install_report(folder, REPORT_NAME, text)
    except (OSError, ValueError, RecordRefused, NotOurs, InstallError) as exc:
        # Said in the result the command prints, as a check that did not run, so the command
        # does not exit 0 on a run whose record is lost.
        said = owned.report_unwritten(folder.root / REPORT_NAME, exc)
        logger.warning("%s", said)
        logger.debug("the report's write failed", exc_info=exc)
        check = Check.unchecked(REPORT_CHECK, said)
        result.checks.add(check)
        events.check(check)
        return
    events.artifact(str(folder.root / REPORT_NAME), name=REPORT_NAME)


def _run(
    request: SttTuneRequest,
    events: EventStream,
    result: SttTuneResult,
    split: stt_dataset.SttSplit,
    folder: OwnedFolder,
) -> None:
    settings = request.settings()
    result.split_path = split.path
    result.split_sha256 = split.sha256
    result.train_rows = len(split.train)
    seconds = sum(c.samples for c in split.train) / stt_dataset.SAMPLE_RATE
    result.steps = plan_steps(settings["epochs"], len(split.train), settings["batch_size"])
    _add(
        result,
        events,
        Check.passed(
            DATA_CHECK,
            f"{len(split.train)} training clips ({seconds:.0f} s); "
            f"{len(split.heldout)} held out for verify",
            observed={
                "train": len(split.train),
                "heldout": len(split.heldout),
                "steps": result.steps,
            },
        ),
    )
    try:
        setting = devices.device_setting(os.environ)
    except devices.DeviceSettingError as exc:
        _add(result, events, Check.unchecked(DEVICE_CHECK, f"training was not attempted: {exc}"))
        return

    env = request.env
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 - a provisioning fault is the machine's, not the model's
        logger.exception("could not provision %s", env.name)
        _add(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} could not be built: {exc}"),
        )
        return
    if not env.ready:
        _add(
            result,
            events,
            Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"),
        )
        return
    _add(
        result,
        events,
        Check.passed(
            ENV_CHECK,
            f"{env.name} ({env.identity}) ready at {env.path}",
            observed={"name": env.name},
        ),
    )

    probe = devices.apply_device_setting(envs.resolve_device(env, events=events), setting)
    result.device = probe.device
    child_env: dict[str, str] | None = None
    if not probe.answered:
        result.limitation(f"{probe.detail}; the training script chose the device itself")
    elif probe.cuda_build_without_a_device or probe.cpu_on_macos:
        result.limitation(probe.detail)
    if probe.device == "mps":
        try:
            memory = devices.prepare_mps(probe, os.environ)
        except devices.MpsMemoryRefused as exc:
            _add(
                result,
                events,
                Check.unchecked(DEVICE_CHECK, f"training was not attempted on mps: {exc}"),
            )
            return
        child_env = memory.child_env
        for text in memory.limitations:
            result.limitation(text)

    staging = folder.stage()
    model_out = staging / MODEL_DIR
    local = Path(request.model)
    spec = {
        # A tune output is read through its merged checkpoint, as `convert` reads it.
        "model": str(stt_dataset.checkpoint_dir(local)) if local.is_dir() else request.model,
        "revision": request.resolved_revision,
        "device": probe.device,
        "seed": settings["seed"],
        "method": settings["method"],
        "lora_rank": settings["lora_rank"],
        "lora_alpha": settings["lora_alpha"],
        "lora_dropout": settings["lora_dropout"],
        "lora_targets": settings["lora_targets"],
        "learning_rate": settings["learning_rate"],
        "warmup_steps": settings["warmup_steps"],
        "batch_size": settings["batch_size"],
        **(
            {"micro_batch_size": settings["micro_batch_size"]}
            if "micro_batch_size" in settings
            else {}
        ),
        "steps": result.steps,
        "detect_clips": DETECT_CLIPS,
        "train": [
            {
                "id": c.id,
                "audio": str(c.audio),
                "sha256": c.sha256,
                "completion": c.text,
                "language": c.language,
            }
            for c in split.train
        ],
        "model_out": str(model_out),
        "result_out": str(staging / RESULT_NAME),
    }
    (staging / SCRIPT_NAME).write_text(_TRAIN_SCRIPT, encoding="utf-8")
    (staging / SPEC_NAME).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    events.note(
        f"training {request.model} ({settings['method']}) on {len(split.train)} clips, "
        f"{result.steps} steps at batch {settings['batch_size']}",
        device=probe.device,
    )
    started = time.perf_counter()
    try:
        proc = env.run(
            ["python", str(staging / SCRIPT_NAME), str(staging / SPEC_NAME)],
            timeout=request.timeout_s,
            env=child_env,
        )
    except subprocess.TimeoutExpired as exc:
        result.seconds = time.perf_counter() - started
        (staging / LOG_NAME).write_text(_drained(exc), encoding="utf-8")
        _add(
            result,
            events,
            Check.unchecked(
                TRAINING_CHECK,
                f"no result after {request.timeout_s}s (timeout): the run did not finish, which "
                "says nothing about the model or the data; no checkpoint was kept",
            ),
        )
        _install_log(result, folder)
        return
    except OSError as exc:
        _add(
            result,
            events,
            Check.unchecked(TRAINING_CHECK, f"the training script could not be started: {exc}"),
        )
        return
    result.seconds = time.perf_counter() - started
    result.returncode = proc.returncode
    (staging / LOG_NAME).write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    try:
        loaded = json.loads((staging / RESULT_NAME).read_text(encoding="utf-8"))
        result.script = envs.masked_messages(loaded) if isinstance(loaded, dict) else {}
    except envs.UNREADABLE_REPORT:
        result.script = {}
    stage = result.script.get("stage")
    stderr = proc.stderr or ""
    failed_check = CHECKPOINT_CHECK if stage in ("save", "done") else TRAINING_CHECK

    reading = read_returncode(proc.returncode)
    if not reading.conclusive:
        _add(
            result,
            events,
            Check.unchecked(
                failed_check,
                f"training was {reading.describe('the model or the data')}. "
                f"stderr: {_tail(stderr) or 'none'}",
            ),
        )
    elif proc.returncode == REFUSED_EXIT and "refused" in result.script:
        name = ROWS_CHECK if result.script.get("refused_check") == "rows" else MODEL_CHECK
        _add(result, events, Check.failed(name, str(result.script["refused"])))
    elif proc.returncode != 0 and (gpu := _GPU_FAILURE_RE.search(stderr)) is not None:
        _add(
            result,
            events,
            Check.unchecked(
                failed_check,
                f"training exited {proc.returncode} on a machine failure ({gpu.group(0)}), "
                "which says "
                f"nothing about the model or the data: {_tail(stderr) or 'no stderr'}",
            ),
        )
    elif proc.returncode != 0 and stage == "model":
        _add(
            result,
            events,
            Check.unchecked(
                MODEL_CHECK,
                f"the base checkpoint could not be loaded: {_tail(stderr) or 'no stderr'}",
            ),
        )
    elif proc.returncode != 0:
        why = _tail(str(result.script.get("failed") or stderr)) or "no stderr"
        _add(
            result,
            events,
            Check.failed(
                failed_check,
                f"the training script exited {proc.returncode} at its {stage!r} stage: {why}",
            ),
        )
    elif stage != "done" or not (model_out / "config.json").is_file():
        _add(
            result,
            events,
            Check.unchecked(
                CHECKPOINT_CHECK, f"the training script exited 0 at its {stage!r} stage"
            ),
        )
    if result.checks.outcome != Outcome.PASSED:
        _install_log(result, folder)
        return

    loss = result.script.get("loss") or {}
    _add(
        result,
        events,
        Check.passed(
            TRAINING_CHECK,
            f"{result.steps} steps on {result.device or result.script.get('device')}, loss "
            f"{loss.get('first', float('nan')):.4f} → {loss.get('last', float('nan')):.4f}",
            observed={"loss": loss, "seconds": round(result.script.get("train_seconds") or 0.0, 1)},
        ),
    )
    if result.script.get("detected"):
        found = result.script["detected"]
        result.limitation(
            f"{sum(1 for c in split.train if not c.language)} training row(s) give no "
            "language; the "
            f"base model detected {found['language']!r} on {found['clips']} of them and they were "
            "trained with it"
        )
    record = {
        "schema": stt_dataset.RECORD_SCHEMA,
        "direction": stt_dataset.DIRECTION,
        "litetune_version": __version__,
        # A local base by its absolute path: `verify --with-base` reads it from elsewhere.
        "base_model": str(Path(request.model).resolve())
        if request.model_is_local
        else request.model,
        "base_revision": request.resolved_revision,
        "language": result.script.get("language"),
        "languages": result.script.get("languages"),
        "detected_language": result.script.get("detected"),
        "split": {"path": str(split.path.resolve()), "sha256": result.split_sha256},
        "settings": settings,
        "steps": result.steps,
        "loss": loss,
        "versions": result.script.get("versions"),
        "files": _model_files(model_out),
    }
    (staging / stt_dataset.RECORD_NAME).write_text(json.dumps(record, indent=1), encoding="utf-8")
    names = [f"{MODEL_DIR}/{p.name}" for p in sorted(model_out.iterdir()) if p.is_file()]
    stale = [k for k in folder.previous if k.startswith(f"{MODEL_DIR}/") and k not in names]
    try:
        folder.remove_owned(stale)
        folder.install([*names, LOG_NAME, stt_dataset.RECORD_NAME])
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs, InstallError) as exc:
        _add(
            result,
            events,
            Check.unchecked(
                CHECKPOINT_CHECK, f"the checkpoint could not be moved into place: {exc}"
            ),
        )
        return
    result.model_dir = request.output_dir / MODEL_DIR
    events.artifact(str(result.model_dir), name=MODEL_DIR)
    _add(
        result,
        events,
        Check.passed(
            CHECKPOINT_CHECK,
            f"{len(names)} files in {result.model_dir}, read back identical; "
            f"{result.script.get('changed_tensors')} tensors differ from the base",
            observed={"changed_tensors": result.script.get("changed_tensors")},
        ),
    )


def _drained(exc: subprocess.TimeoutExpired) -> str:
    """What a timed-out script wrote before it was stopped (`envs` drains it into `exc`)."""
    parts = []
    for out in (exc.output, exc.stderr):
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        parts.append(out or "")
    return "".join(parts)


def _install_log(result: SttTuneResult, folder: OwnedFolder) -> None:
    try:
        folder.install([LOG_NAME])
    except (OSError, RecordRefused, NotOurs, InstallError):
        logger.exception("could not keep %s", LOG_NAME)
        return
    result.limitation(f"the training script's output is in {folder.root / LOG_NAME}")


def model_language(model: Path) -> str | None:
    """The language a tuned checkpoint recorded (`litetune.json`), or None."""
    for place in (model, model.parent):
        try:
            record = json.loads((place / stt_dataset.RECORD_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("direction") == stt_dataset.DIRECTION:
            language = record.get("language")
            return language if isinstance(language, str) else None
    return None
