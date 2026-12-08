# litetune

[litetune.dev](https://litetune.dev) · [Measurements](https://litetune.dev/measurements) · [Models](https://litetune.dev/models)

**litetune is an open-source command-line tool that fine-tunes small language
models such as Gemma and Qwen (full or LoRA) for on-device use, converts them to
`.litertlm` for LiteRT-LM on native devices or to a folder onnxruntime-genai loads, and
checks the converted model against the float model it came from.**

![Terminal recording: litetune prepare, tune, convert and verify on google/gemma-3-270m-it, ending with the converted model checked against the float model](https://raw.githubusercontent.com/DenisovAV/litetune/main/website/web/images/litetune-0.9.1-demo.gif)

*A real run of litetune 0.9.1 on an Apple M5 Pro: google/gemma-3-270m-it, LoRA, 2,800 banking77 rows to train on and 200 held out. The commands ran for nine and a half minutes; the recording cuts every pause to 1.5 s. In 0.11.0 `convert` is `convert litertlm`.*

Getting from a Hugging Face checkpoint to a model that works inside your app is
a long road — LoRA, merge, export to `.litertlm`, bundle metadata — and a
mistake at any step produces a file of the right size that loads without error
and is broken while every check stays green. litetune walks that road and knows
the traps on it.

Any task shaped as prompt → completion works. What "correct" means is the one
thing you choose: `--scorer tool-call` for function calling, where the operation
name and every argument value must match, or `--scorer exact-text` where there
is one right string. Everything after scoring — the paired comparison, the
intervals, whether a difference resolves, the exit code — reads only whether
each example was right, so it does not know or care which task you brought.

- **prepare** — validate the data and make a reproducible train/held-out split
- **tune** — LoRA or full fine-tuning, with the wiring the export needs
- **convert** — checkpoint to `.litertlm` (`convert litertlm`) or to an onnxruntime-genai
  folder (`convert onnx`), across quantization recipes
- **verify** — compare the converted model with its float reference before you ship
- **bundle** — package the artifact with what was measured about it

`litetune env` shows the environments the stages cached, and `--clean` removes
them.

Bring your own checkpoint and skip the first two steps, or bring a `.litertlm`
and its float checkpoint and run only `verify`.

> **Alpha.** Measured end to end on twelve language models —
> `google/functiongemma-270m-it` with the tool-call scorer and eleven Gemma, Qwen,
> MiniCPM5 and Granite checkpoints with `exact-text` on the same 77-way intent task,
> [listed under Limitations](#limits-on-the-numbers) — and on EmbeddingGemma 2, an
> embedding model, as a [decider](#what-the-model-does); all in [MEASUREMENTS.md](MEASUREMENTS.md). Qwen 3.5
> and Gemma 4 carry conditions of their own: [Qwen 3.5 and Gemma 4](#qwen-35-and-gemma-4).
> Try it on yours and open an issue.

---

## Contents

- [Install](#install)
- [Quickstart: from your data to a shippable bundle](#from-your-data-to-a-shippable-bundle):
  [a classifier](#a-classifier-text-in-one-label-out),
  [a tool-calling model and the bundle step](#a-tool-calling-model-and-the-bundle-step)
- [Your data](#your-data)
- [Load it in your app](#load-it-in-your-app)
- [What you start from: models and inputs](#what-you-start-from-models-and-inputs): pictures, audio
- [What the model does](#what-the-model-does): tool calling, decisions, EmbeddingGemma 2
- [What you ship: formats, delivery, NPU targets](#what-you-ship-formats-delivery-npu-targets):
  a `.litertlm` and its recipes, ONNX, LoRA files, NPU bundles, Gemma 4 towers
- [What it knows that a shell script does not](#what-it-knows-that-a-shell-script-does-not)
- [Limitations](#limitations), with what was measured on GPUs and NPUs under
  [Limits on the numbers](#limits-on-the-numbers)
- [Reference](#reference): install in detail ([Windows](#windows)), which runtime each version
  measures on, which device each stage uses, training progress and `--resume`, which rows
  were wrong, exit codes
- [Contributing](#contributing)

---

## Install

```bash
pip install litetune
```

Or through Homebrew, which brings its own Python 3.12:

```bash
brew install DenisovAV/tap/litetune
```

Each of `tune`, `convert` and `verify` installs what it needs into a cached
environment of its own the first time it runs ([sizes](#stage-environments)).
Where each stage runs:

| stage | Linux | macOS on Apple Silicon | Windows x64 | Python |
|---|---|---|---|---|
| `prepare`, `bundle` | yes | yes | yes | 3.10–3.13; `prepare --tokenizer` as `tune` |
| `tune` | yes | yes | yes, on the CPU unless [you ask for CUDA](#windows) | 3.10–3.12; 3.13 on Linux x86_64 only |
| `convert litertlm` of a language model | x86_64 only | yes | no: [why, and two ways round it](#windows) | 3.10–3.12 |
| `convert litertlm` of EmbeddingGemma 2 | yes | yes | yes; only `--npu PTL\|LNL` of a text checkpoint has been run there, and that compile needs Python 3.12 | 3.10–3.12 |
| `verify` of a `.litertlm` | yes | yes | yes | 3.10–3.12 |
| `convert onnx` | yes | yes | yes | 3.11–3.14 |
| `verify` of an ONNX folder | yes | yes | yes | 3.11–3.12; 3.13 on Linux x86_64 only |

No stage that builds an environment runs on an Intel Mac, a 32-bit Python, an
ARM64 Python on Windows or musl Linux (Alpine): the pinned wheels do not exist
there, and the stage says so before pip runs. A Qualcomm `--npu` compile runs on
Linux x86-64 only, an Intel one on Windows x64. The glibc and macOS minimums, the
wheel check, Windows and the Python ceilings are under
[Install in detail](#install-in-detail).

On Linux you also need
`libvulkan1` —
`litert-lm` `dlopen()`s a Vulkan-linked library even for the CPU backend, and
without it every invocation, `--help` included, dies in under a second:

```bash
sudo apt-get install -y libvulkan1     # Debian/Ubuntu
```

macOS needs nothing extra; Colab works out of the box.

---

## From your data to a shippable bundle

Five commands, in order: the classifier below needs four of them, the tool-calling
model all five. Each is separate because each fails differently, and a single
`run` would hide which one you are in.

### A classifier: text in, one label out

The task of the recording above: a customer's message in, one of 77 intent labels
out. Each line of `raw.jsonl` is one example, the message and its label:

```json
{"prompt": "I am still waiting on my card?", "target": "card_arrival"}
```

```bash
# 1. Validate and split the data: a fifth is held out and never trained on.
litetune prepare --data raw.jsonl --output-dir data --context-length 512 \
                 --tokenizer google/gemma-3-270m-it

# 2. Fine-tune with LoRA. Chooses CUDA, then MPS on a Mac, then CPU.
#    On a CPU add --dtype float32: on the one CPU measured, bfloat16 ran single-threaded.
#    The prompts are bare text, so the runtime applies the model's chat template.
litetune tune --model google/gemma-3-270m-it --data data/train.jsonl \
              --output-dir tuned --method lora --prompt-mode runtime_rendered

# 3. Convert with two quantization recipes.
litetune convert litertlm --model tuned/model --output-dir artifacts \
                 --recipe dynamic_wi8_afp32 --recipe weight_only_wi8_afp32

# 4. Compare a converted model with the float model it came from.
#    Take <name> from the path step 3 prints for that recipe.
litetune verify --model artifacts/dynamic_wi8_afp32/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --scorer exact-text
```

`convert litertlm` prints each recipe's artifact on a line of its summary,
`<recipe>: <size> bytes … — <path>`. `verify` prints what the conversion cost on
the held-out rows and exits with its verdict ([Exit codes](#exit-codes)). The
`.litertlm` is what this classifier ships, and what an app loads
([Load it in your app](#load-it-in-your-app)). The fifth step, `bundle`, packages a
model with the tools it is called with, or with a decision, and asks for
`--declarations` for every model but a
[decision model](#decisions-a-model-that-chooses-among-options); the next example
uses it.

### A tool-calling model, and the bundle step

FunctionGemma 270M, called with tools your application renders into every prompt
— the first row under [Your data](#your-data) has that shape. When the runtime
renders the tools instead, see
[Tool calling through the runtime](#tool-calling-through-the-runtime).

```bash
# 1. Validate and split the data. Seconds.
#    Without --tokenizer it cannot measure token lengths, so it splits the file
#    and exits 4 — "could not check" — rather than implying the rows all fit.
litetune prepare --data raw.jsonl --output-dir data --context-length 1024 \
                 --tokenizer google/functiongemma-270m-it

# 2. Fine-tune. Chooses CUDA, then MPS on a Mac, then CPU.
#    On a CPU add --dtype float32: on the one CPU measured, bfloat16 ran single-threaded.
#    Declare the prompt mode rather than leave it to be read off the prompts:
#    these carry FunctionGemma's control tokens, so prerendered. It is recorded
#    beside the checkpoint, where steps 4 and 5 take it from.
litetune tune --model google/functiongemma-270m-it --data data/train.jsonl \
              --output-dir tuned --method lora --prompt-mode prerendered \
              --revision <commit-sha>

# 3. Convert, sweeping recipes rather than trusting a default.
litetune convert litertlm --model tuned/model --output-dir artifacts \
                 --recipe dynamic_wi8_afp32 --recipe weight_only_wi8_afp32

# 4. Compare the converted model with its float twin.
#    `convert litertlm` names the artifact; look the filename up rather than build it.
#    The prompt mode is read from the record step 2 left beside tuned/model,
#    and a --prompt-mode that disagrees with it is refused.
litetune verify --model artifacts/weight_only_wi8_afp32/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --json > manifest.json

# 5. Package the artifact with what was measured about it.
litetune bundle --output-dir bundle \
                --model artifacts/weight_only_wi8_afp32/<name>.litertlm \
                --declarations tools.json \
                --base-model google/functiongemma-270m-it \
                --base-model-revision <commit-sha> \
                --adapter tuned/adapter \
                --train-metrics tuned/metrics.json \
                --verify-manifest manifest.json
```

- `tools.json` is the list of tools the model is called with, as OpenAI function
  objects: the declarations your application renders into its prompts. `bundle`
  carries it as `declarations.json`; [Tool calling through the
  runtime](#tool-calling-through-the-runtime) says what the file may hold.
- `<commit-sha>` is a Hugging Face Hub commit of `google/functiongemma-270m-it`:
  step 2 trains from it and step 5 records it, so the bundle names the weights it
  started from. `main` and the other branch names litetune knows (`master`,
  `develop` and the like, or `refs/heads/…`) are refused, and a revision that is
  not a full commit sha is recorded as a weaker pin; see `--base-model-revision`
  under [Other flags](#other-flags-that-decide-something).

While step 2 trains, `tune` prints a progress line with the time left, and a run
that stops part way continues with the same command and `--resume`:
[how both work](#training-progress-and---resume).

**Step 3 already gives you something shippable** — one `.litertlm` per recipe,
under `artifacts/<recipe>/`; what is in it, and what each recipe costs, is under
[A `.litertlm` bundle](#a-litertlm-bundle-for-litert-lm-convert-litertlm).
Steps 1–3 are also the part most tooling makes you assemble by hand; see [What it knows](#what-it-knows-that-a-shell-script-does-not)
for what they do beyond calling the exporter yourself.

**Steps 4 and 5 are what makes it trustworthy.** `--reference` is the **float
twin**: the same weights before conversion. That is what makes the difference
between the two the conversion cost rather than a mixture of that and whatever
training did. Point it at a different checkpoint — an untuned base, say — and
pass `--reference-role untuned_base`, and both the training gain and the
conversion cost come back unavailable, because one number cannot separate two
effects.

If you already have a `.litertlm` and the checkpoint it came from, step 4 runs on
its own. To see which held-out rows the converted model got wrong, add
`--dump-rows rows.jsonl` to step 4: [Which rows were wrong](#which-rows-were-wrong).

### Other flags that decide something

| Flag | Why it matters |
|---|---|
| `--prompt-mode` | Optional, never defaulted. `prerendered` means the prompt already carries its control tokens — your app renders the tool declarations into it — and the runtime must not template it again; `runtime_rendered` means the prompt is bare text and the runtime applies the model's chat template. Without the flag `tune` reads the mode off the training prompts (control tokens in at least 90% of them: `prerendered`; in at most 10%: `runtime_rendered`) and refuses a split in between. A declared mode the prompts contradict is refused unless you add `--force-prompt-mode`. `tune` records the mode beside the checkpoint; `verify` reads it through `--reference` and `bundle` through `--train-metrics`, and each refuses a different value — the wrong mode produces a fluent wrong answer, not an error. |
| `--adapter` | For a LoRA run, pass `<tune output>/adapter`, from outside `--output-dir`. Without it the bundle carries only the merged weights. |
| `--dtype` | Training precision for `tune`. Default `bfloat16`, except on `mps`, where it is `float32`, the dtype the float reference loads at; pass `--dtype bfloat16` to train in it there. Only the float32 default has had a guarded MPS training run, reported in #63, and neither dtype has an MPS model-quality result. The report's `request` records what you passed (`dtype_declared`), what the run trained in (`dtype`) and why (`dtype_source`); a run that stopped before its device was known, or was refused on `mps`, records `dtype: null` and an `undecided` source. On the one CPU measured, bfloat16 matmuls ran single-threaded, and `--dtype float32` trains on every core instead of one. It is not a mismatch with the rest of the pipeline — export passes no dtype at all, and the float reference always loads at float32 whatever this flag says. What it changes is comparability with a particular published run: [MEASUREMENTS.md](MEASUREMENTS.md) records the banking77 runs' dtype — bfloat16, trained on a GPU where this flag's reason does not apply — and says nothing about the headline table's, so the report records yours. |
| `--micro-batch-size` | Examples in one training forward. `--batch-size` remains the optimiser batch: losses are weighted by their number of supervised tokens, gradients accumulate across its microbatches, and the optimiser still steps once per effective batch. The default is 1 on MPS to bound unified-memory use and the full `--batch-size` on CPU and CUDA, preserving their previous path. |
| `--base-model-revision` | Takes a commit sha. `main` and other moving refs are refused: they resolve to different weights on different days while the bundle reads identically. |
| `--scorer` | What counts as correct, on `verify`. `tool-call` (default) or `exact-text`. It has to match the shape of your targets; nothing else in the pipeline changes. The manifest records which one ran, because two manifests scored differently are not comparable. |
| `--wire-convention` | Which property order your tool declarations were rendered in. Optional; unset is recorded as unknown rather than guessed. It applies to prompts your application renders. When the runtime renders the declarations, litetune settles the order itself — see [Tool calling through the runtime](#tool-calling-through-the-runtime). See [MEASUREMENTS.md](MEASUREMENTS.md). |

---

## Your data

One JSON object per line. Scoring rows need a `prompt` and a `target`; training
rows add the `completion` text the model should produce, or let `prepare` derive
it from the target.

**The shape of the target is how you declare the task.** An object with a `name`
is a tool call:

```json
{"prompt": "<start_of_turn>developer\nYou are a model that can do function calling with the following functions\n<start_function_declaration>declaration:set_alarm{description:<escape>Sets an alarm<escape>,parameters:{properties:{hour:{description:<escape>Hour of the alarm<escape>,type:<escape>STRING<escape>}},required:[<escape>hour<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\n<end_of_turn>\n<start_of_turn>user\nset an alarm for 7\n<end_of_turn>\n<start_of_turn>model\n", "target": {"name": "set_alarm", "args": {"hour": "7"}}}
```

A bare string is the answer itself:

```json
{"prompt": "classify the sentiment: it was fine", "target": "neutral"}
```

Two shapes rather than a target plus a `--target-kind`, because those two could
disagree and a shape cannot disagree with itself. Match it with `--scorer` when
you get to `verify`.

**The prompt is exactly what your application will send the model.** An
application that renders the tool declarations and every turn marker into the
prompt itself sends a prompt the runtime must not template again, and `tune`
trains it `prerendered`. The sentiment row is bare text for a runtime that
applies the model's own chat template, so it trains `runtime_rendered` — as does
a tool call whose declarations the runtime renders, below in
[Tool calling through the runtime](#tool-calling-through-the-runtime). `tune`
tells the two apart by the control tokens in the prompts, and refuses a file
that mixes them unless you declare which one it is.

`prepare` splits one raw file into `train.jsonl` and `heldout.jsonl`; it refuses
malformed JSON and rows with no `prompt`. Given
`--tokenizer` it also reports the token-length distribution, so a row too long
for the sequence limit fails before you rent a GPU rather than after.

The held-out rows — a fifth of the file by default, `--heldout-fraction` or
`--heldout-size` to change it — are never trained on. Scoring a model on rows it was fitted to
measures memorisation rather than whether it answers new inputs. The split is
derived from the file's content hash, so re-running `prepare` puts the same rows
on the same side.

---

## Load it in your app

The output of `convert litertlm` is a `.litertlm` bundle: what LiteRT-LM loads — natively on
Android, iOS, macOS, Linux and Windows, with GPU acceleration on each (what litetune
has measured on a GPU is under [Limits on the numbers](#limits-on-the-numbers)). The
`flutter_gemma` plugin runs it through the LiteRT-LM C API on all five;
Google's [AI Edge Gallery](https://github.com/google-ai-edge/gallery) loads
the file directly if you only want to try it on a device. Web exists as a
text-only preview that supports neither function calling nor LoRA, so a
tuned tool-calling model is native-only for now. `convert litertlm --npu` also compiles a
generation bundle for a Qualcomm NPU, for the families that have run on one
([below](#a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu)), and `verify --backend
npu` measures it on a phone with that SoC; an Intel Lunar
Lake NPU ran single-chunk prompts of a hand-compiled one. The conditions are under
[Limitations](#limitations).

A folder from `convert onnx` is what onnxruntime-genai's `og.Model(folder)`
loads, on the CPU, the one execution provider litetune builds for and verifies on.
It is the layout flutter_edge_ai's ONNX package reads; no folder has been run in
flutter_edge_ai ([the ONNX section](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).

**What the app has to do itself**, since nothing here configures it. An app targeting
API 31+ must declare `<uses-native-library android:name="libOpenCL.so"
android:required="false"/>` (plus the `-pixel`/`-car` names the loader also
tries) or the runtime reports "Can not find OpenCL library on this device":
in that case it is the missing declaration, not the device — though the
same string covers devices with no public OpenCL at all. Set an output cap
and a `maxNumTokens`: the bundle's KV cache is 4096 and a run that does not
stop fills it (13 of 20 GPU rows ran to 3,500 `<pad>` tokens and 53 s each
before the fp32 fix; capping at 1024 cut that to 6 s by cutting the garbage,
not by fixing it). And give `EngineConfig.cacheDir` a writable directory.

A decision model is made for flutter_edge_ai's `InferenceModel.createDecider`, which
is a proposal ([Decisions](#decisions-a-model-that-chooses-among-options)); an
EmbeddingGemma 2 file for its `EmbeddingModel.createDecider`
([Decisions on EmbeddingGemma 2](#decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options)).

A model trained on prompts the app renders (`prerendered`) has to be called that way, and a tool-calling model
measured through the runtime's tool path has to be served the way it was measured:
[who serves it this way](#tool-calling-through-the-runtime).

---

## What you start from: models and inputs

The walkthrough above starts from text and a language model. Below: which models
litetune takes, then the two kinds of rows that carry more than text — a picture,
for Gemma 4 E2B and EmbeddingGemma 2, and an audio clip, for Gemma 4 E2B. The
conditions some families carry are under [Qwen 3.5 and Gemma 4](#qwen-35-and-gemma-4);
what was measured is in [MEASUREMENTS.md](MEASUREMENTS.md) and on
[litetune.dev/models](https://litetune.dev/models).

### Model families

#### Language models

One row per family and size litetune has rules for, and what each path accepts
as the code stands. "Measured end to end" links the section of MEASUREMENTS.md
with that checkpoint's conversion cost; the twelve are listed under
[Limits on the numbers](#limits-on-the-numbers).

| model | measured end to end | `convert litertlm` | `convert onnx` | LoRA files | NPU (Qualcomm) | pictures | audio |
|---|---|---|---|---|---|---|---|
| FunctionGemma 270M | [yes](MEASUREMENTS.md#the-headline-numbers) | yes | refused ([why](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | attention, MLP | refused | no | no |
| Gemma 3 270M | [yes](MEASUREMENTS.md#a-second-family-and-the-second-scorer) | yes | yes | attention, MLP | yes | no | no |
| Gemma 3 1B | [yes](MEASUREMENTS.md#the-same-family-four-times-the-size) | yes | yes | attention, MLP | no | no | no |
| Gemma 4 E2B | [yes](MEASUREMENTS.md#a-third-family-and-the-marker-the-vocabulary-did-not-know) | yes, the variant named | refused ([why](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | attention only | no ([why](#known-to-be-broken)) | `google/gemma-4-E2B-it` only | `google/gemma-4-E2B-it` only |
| Gemma 4 E4B | no | yes, the variant named | refused ([why](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | refused ([why](#decisions-as-lora-files-on-one-base-experimental)) | no ([why](#known-to-be-broken)) | no | no |
| Qwen3 0.6B | [yes](MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma) | yes | yes | attention, MLP | yes | no | no |
| Qwen3 1.7B | [yes](MEASUREMENTS.md#the-two-qwen-families-one-size-up) | yes | yes | attention, MLP | no | no | no |
| Qwen2.5 0.5B Instruct | [yes](MEASUREMENTS.md#a-fifth-family-and-the-first-where-channelwise-four-bits-answered) | yes | yes | attention, MLP | yes | no | no |
| Qwen2.5 1.5B Instruct | [yes](MEASUREMENTS.md#the-two-qwen-families-one-size-up) | yes | yes | attention, MLP | no | no | no |
| Qwen 3.5 | [0.8B and 2B](MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35) | yes | refused ([why](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | attention, MLP | no | no | no |
| MiniCPM5 1B | [yes](MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35) | yes | refused ([why](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | attention, MLP | yes | no | no |
| Granite 4.1 3B | [yes](MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35) | yes | no | refused ([why](#decisions-as-lora-files-on-one-base-experimental)) | no | no | no |

- **`convert litertlm`**: the export flags each family needs are in the table
  under [What it knows](#what-it-knows-that-a-shell-script-does-not). The Gemma 3,
  Qwen3, Qwen2.5, MiniCPM5 and Granite rules name their sizes, and another size of
  those families matches no rule and exports under the unknown-family note; the
  FunctionGemma and Qwen 3.5 rules take any size; a bare `gemma-4` is refused
  until you name `E2B` or `E4B`.
- **`convert onnx`**: a checkpoint trained on tool declarations, a decision
  checkpoint or a LoRA adapter is refused whatever its family
  ([the ONNX section](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).
- **LoRA files** are for decision models: q, k, v and o slots, and with
  `--lora-slot-targets all` the MLP's too, which is experimental and measured on
  some of these only ([the LoRA section](#decisions-as-lora-files-on-one-base-experimental)).
- **NPU (Qualcomm)**: `convert litertlm --npu` takes the four checkpoints marked
  ([NPU targets](#npu-targets)).
- **Pictures and audio**: rows that carry them are trained for
  `google/gemma-4-E2B-it` and checkpoints tuned from it; another id of the
  family is refused ([Pictures](#pictures), [Audio clips](#audio-clips)).

#### EmbeddingGemma 2: an embedding model

EmbeddingGemma 2 is the one embedding model litetune fine-tunes, and what it
fine-tunes it for is a decision
([Decisions on EmbeddingGemma 2](#decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options)).
litetune's path is for Google's EmbeddingGemma 2
text tower, a 270M-parameter `.litertlm`: it fine-tunes that model on a
decision's rows and writes the result into Google's own file, so the app loads
one `.litertlm` and calls the same `createDecider` it already does. Nothing
ships beside it.

```bash
litetune prepare --data rows.jsonl --questions questions.json --output-dir data \
                 --context-length 128 --base-model google/embeddinggemma-2 \
                 --tokenizer google/embeddinggemma-2 \
                 --tokenizer-revision 914f7f89142e33e77833254d9c9b90c3cef7303b

litetune tune --model google/embeddinggemma-2 --data data/train.jsonl \
              --decision data/decision.json --output-dir tuned

litetune convert litertlm --model tuned/model --output-dir artifacts            # int4, Google's size

litetune verify --model artifacts/int4/model.litertlm --reference tuned/model \
                --data data/heldout.jsonl --with-base --json > manifest.json
```

The rows and `questions.json` are the ones in
[Decisions](#decisions-a-model-that-chooses-among-options), for a
`choice` question without a `none_option`; `noul`, `score` and a
`none_option` are refused, since the embedding decider does not define them.

- **prepare** measures every row's length behind the decider's prefix
  (`task: sentence similarity | query: `) when given the tokenizer, and writes
  no split when one is longer than `--context-length` or the recipe's 128
  tokens, whichever is smaller. It names any option with fewer than ten
  training rows, and says `verify` will refuse that split: its gated decider
  is fitted on ten per option.
- **tune** fine-tunes the whole text tower with a throwaway classification
  head, in float32, with the one recipe that was measured: there are no
  training flags, and the LLM ones are refused. It runs in an environment of
  its own (torch 2.9.1, transformers 5.19.0, sentence-transformers 6.1.0),
  whose torch publishes Linux wheels for glibc 2.28 and later and a macOS
  wheel for Apple Silicon only.
- **convert litertlm** checks Google's file and the base checkpoint by their sha256,
  maps every weight and norm of the fine-tune onto Google's graph, writes them
  as int4 (the default, 164,626,432 bytes, Google's size) or int8
  (300,089,344), repacks with the LiteRT-LM builder, and reads the result back
  against Google's file byte for byte outside what it wrote. It refuses a
  weight it cannot place rather than leave Google's in the file.
- **verify** embeds every training and held-out row with the float32
  fine-tune (sentence-transformers) and with the file (LiteRT-LM's
  `EmbeddingEngine`, CPU), and with `--with-base` with Google's file too. It
  fits the centroid decider on ten examples per option, five draws, and gates
  on the paired accuracy difference between the fine-tune and the file: it
  passes when every draw's upper 95 % bound is within `--max-conversion-cost`
  (0.01), fails when any draw's lower bound is above it, and is inconclusive
  otherwise. With the `convert.json` that `convert litertlm` wrote beside the file, it
  refuses a file grafted from another checkpoint; without it, it says the
  file is not tied to the reference.
- **bundle** does not apply: the path ends at `verify`, and the app loads
  `model.litertlm`.

### Pictures

#### Gemma 4 E2B tuned on pictures

`google/gemma-4-E2B-it` can be tuned on rows that carry a picture and still take
pictures after `convert litertlm`. Each row is a prompt, the answer, and a picture beside
it, PNG or JPEG:

```json
{"prompt": "Which of these does this bean leaf show: angular_leaf_spot, bean_rust or healthy? Answer with the label only.", "target": "bean_rust", "image": "leaves/0412.jpg"}
```

```bash
litetune prepare --data rows.jsonl --output-dir split --base-model google/gemma-4-E2B-it
litetune tune --model google/gemma-4-E2B-it --data split/train.jsonl --output-dir run
litetune convert litertlm --model run/model --recipe dynamic_wi8_afp32 --output-dir conv
litetune verify --model conv/dynamic_wi8_afp32/model.litertlm --reference run/model \
                --data split/heldout.jsonl --scorer exact-text
```

- **prepare** copies each picture byte for byte as `images/<sha256>.<ext>` and keeps rows
  that share a picture in the same half of the split. It refuses a picture it cannot
  decode, a format other than PNG or JPEG, more than one picture in a row, rows with
  and without pictures in one file, and rows with pictures when `--base-model` is not
  given: pictures are used for `google/gemma-4-E2B-it` and for EmbeddingGemma 2 only.
  For any other model an `image` field is left out and the report says so.
- **tune** trains LoRA on the text tower (the seven projections), with the vision and
  audio towers and the token embeddings frozen and checked unchanged after the merge.
  The prompt is rendered with the template the converted bundle will carry --
  `litert-community/gemma-4-E2B-it-litert-lm` at `b3ca0d2f`, sha256 `02b3091a...`,
  refused if it differs -- with the picture before the text, as flutter_edge_ai sends
  it, at up to 280 soft tokens per picture. That template puts blank lines around the
  picture where the checkpoint's own template does not, so a model tuned on the
  checkpoint's template would be trained on a prompt the app never sends. It runs in
  the `train-vision` environment (`train` plus `torchvision==0.20.1` and
  `pillow==12.3.0`; the Gemma 4 image processor does not load without torchvision).
- **convert litertlm** exports the tuned checkpoint with its vision encoder (litert-torch's
  `image_text_to_text` task, 280 soft tokens, `max_num_patches` 2520) in the
  `export-vision` environment (`export` plus `torchvision==0.29.2`), reads the bundle
  back for its vision sections, image markers, budget, template and any backend
  constraints. It adds no constraint to the vision encoder or adapter. Google's
  own E2B bundle at `b3ca0d2f` constrains its vision adapter to the CPU; litetune
  does not copy that constraint.
- **verify** gives the reference each picture through the checkpoint's processor and
  the same template, and the candidate the picture's bytes in the message shape the
  app sends. Verify gives its candidate vision backend the value from `--backend`
  unless the bundle's vision encoder constraints exclude it; duplicate encoder
  sections are intersected, while an unconstrained one allows both. If a CPU request
  meets a GPU-only encoder, verify refuses before the candidate and says to pass
  `--backend gpu` so the GPU safeguards apply. It records encoder and adapter
  constraints, but leaves an adapter constraint to LiteRT-LM. When the adapter
  excludes the backend given, the manifest states the measured limitation:
  measured on one Mac with litert-lm 0.18.0: an EmbeddingGemma 2 file whose vision
  adapter is constrained to cpu ran with a GPU vision backend; which device the
  adapter used was not observed. Nothing litetune reads shows which device the vision encoder
  itself ran on.
  GPU picture verification uses the same platform observation and software-adapter
  refusal rules as GPU text verification. On the beans bundle, CPU text and vision
  scored 0.8867; GPU text with CPU vision and GPU text with GPU vision both scored
  0.8800 on 300 held-out pictures on an NVIDIA A100 under Linux with LiteRT-LM 0.18.0,
  and both on the GPU 0.8733 on an Apple M5 Pro against its CPU's 0.8833
  ([MEASUREMENTS.md](MEASUREMENTS.md#two-more-seeds-int4-and-the-gpu)). GPU vision
  has been measured for Gemma 4 on an A100 and M5 Pro, and for EmbeddingGemma 2
  on an M5 Pro; an outside harness also measured EmbeddingGemma 2 on Intel GPUs.
  It has not been measured on phones, on Windows GPUs for Gemma 4, or on Linux
  GPUs for EmbeddingGemma 2.

The bundle keeps the sampler the exporter writes, TOP_P with top_k 64 and
temperature 1.0, as litetune's text bundles get the Gemma 4 family default from
flutter_edge_ai: an app that passes no sampler samples. `verify` sends top_k 1 in
its place, so its number is for an app that passes top_k 1 itself; for a label like
the one above, pass it. What has been measured is in
[MEASUREMENTS.md](MEASUREMENTS.md#gemma-4-e2b-tuned-on-pictures-beans).

#### EmbeddingGemma 2 on images

The same four stages fine-tune a decider whose inputs are pictures. Each row
names an image file instead of a state, relative to the rows file or absolute;
a rows file is all image rows or all text rows:

```
{"image": "leaves/0001.jpg", "label": "bean_rust"}
{"image": "leaves/0002.png", "label": "healthy"}
```

An optional string `group`, on image or text rows, keeps related rows in one
split. Picture identity still groups identical bytes, so a duplicate picture
shared by two named groups joins those groups. A group's split is drawn from its
name and `--seed` alone, not from the rest of the file, so rows files prepared
with one seed put a group they share on the same side; the sizes come out near
the fractions asked for rather than exact. Two cases depend on the rest of the
file: a split that would otherwise be empty takes a group from another, which
`prepare` names among its limitations, and groups joined by a shared picture
are placed together by the smallest name among them. `tune --tasks` refuses a
pair of files that put one group on two sides:

```
{"image": "frames/001.png", "label": "left", "group": "run-17"}
```

```bash
litetune prepare --data rows.jsonl --questions questions.json --output-dir data \
                 --base-model google/embeddinggemma-2

litetune tune --model google/embeddinggemma-2 --data data/train.jsonl \
              --decision data/decision.json --vision-tokens 70 --output-dir tuned

litetune convert litertlm --model tuned/model --output-dir artifacts            # int8 for images

litetune verify --model artifacts/int8/model.litertlm --reference tuned/model \
                --data data/heldout.jsonl --with-base --json > manifest.json
```

A question about pictures whose mirror image means the same -- no text, no
HUD, no light from one side -- can say so with `mirror`: every training picture
is also trained as its horizontal mirror, and the two options of each pair are
exchanged on the copy. `"mirror": []` flips without exchanging; without
`mirror` there are no copies. Each id must be one of the question's options,
in at most one pair. Held-out pictures are never mirrored:

```json
{"type": "choice", "question": "Which way does the path turn?",
 "options": [{"id": "left"}, {"id": "right"}, {"id": "straight"}],
 "mirror": [["left", "right"]]}
```

`prepare` checks it, refuses it on text rows, and writes it into
`decision.json`, where `tune` reads it.

Several image questions can share one text-tower fine-tune. Prepare each
question's rows on its own, with the same `--seed`. Each task names the
training split and the `decision.json` beside it, as `prepare` wrote them, with
paths relative to `tasks.json`; the held-out split is the `heldout.jsonl` there,
and each question's `mirror` comes from its `decision.json`:

```json
{"tasks": [
  {"name": "zones", "data": "zones/data/train.jsonl", "decision": "zones/data/decision.json"},
  {"name": "near", "data": "near/data/train.jsonl", "decision": "near/data/decision.json"},
  {"name": "steer", "data": "steer/data/train.jsonl", "decision": "steer/data/decision.json"}
]}
```

```bash
litetune tune --model google/embeddinggemma-2 --tasks tasks.json \
              --vision-tokens 70 --output-dir tuned
```

The run uses one head and class weights per task, shuffles all tasks' training
items together, caches a shared picture input once, and trains three epochs
where one question trains two. `--data`, `--heldout` and `--decision` are
refused beside `--tasks`, and so are two tasks with one name or one decision. To verify one task, pass its
held-out file; `verify` selects the recorded task by the `decision.json` beside
that file, and refuses a training split other than the one the task was tuned
on. Across all tasks, a picture or supplied `group` cannot occur in training
rows of one task and held-out rows of another; `verify` refuses the same
leakage against the training pictures and groups recorded by `tune`. A tune of
several questions has one measurement, with linear probes on one game's frames
([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-on-images-several-questions)).

`questions.json` is a `choice` question without a `none_option`, as for text.
`--context-length` and `--tokenizer` are refused for image rows: there is no
text to measure.

- **prepare** opens every picture with the Pillow `tune` trains with and
  accepts PNG and JPEG only (an MPO file, which some cameras write, is taken at
  its first frame; any other file of more than one frame is refused). It copies
  each picture byte for byte into the split, as `images/<sha256>.<ext>`, and
  never re-encodes it. Rows that give the same bytes stay in one split, so no
  held-out row scores a picture the model was trained on; the same picture
  under two labels is refused.
- **tune** needs `--vision-tokens`, 70 or 140: the most soft tokens a picture
  becomes, the budget the model is tuned at. The processor keeps the aspect
  ratio, so a picture may take fewer: at 70, each 500×500 picture of the run
  below took 64. The vision tower, its adapter (`embed_vision`) and the token
  embeddings are frozen, and each picture's input is computed once and cached
  under the output directory (`embed_image_inputs`); the rest of the text tower
  is trained, in float32, with a throwaway classification head on the mean
  pool, with the question's `mirror` copies when it has one. The recipe comes from unpublished runs on one task family -- game
  frames -- on Apple's GPU and on CUDA; litetune has measured it once, below.
- **convert litertlm** writes `artifacts/int8/model.litertlm`: Google's
  `embeddinggemma-2-text-vision-440m.litertlm` (checked by its sha256, revision
  `e301f74d`, or given with `--base-litertlm-440m`) with its four text-tower
  sections replaced by the fine-tune's graft and the other seven kept as Google
  wrote them, read back against both inputs. The weights default to int8
  (523,173,888 bytes); `--weights int4` writes 387,710,976, Google's size. It
  first refuses a checkpoint whose frozen tensors differ from the base's, since
  the vision sections it keeps are computed from them. With `--npu <SoC>` (int8,
  Linux x86-64, as for text) it also compiles the graft's text encoder as in
  [On a Qualcomm NPU](#on-a-qualcomm-npu-convert-litertlm---npu)
  and writes `artifacts/int8-npu-<SoC>/model.litertlm`: Google's
  `embeddinggemma-2-text-vision-440m_Qualcomm_<SoC>.litertlm` (same revision,
  checked by its sha256) with only its compiled text encoder replaced. The vision
  encoder there is Google's own NPU build, and the embedder Google's int4 one.
  `verify --backend npu` runs it on a phone with that SoC
  ([On a Qualcomm phone](#on-a-qualcomm-phone-verify---backend-npu)); one such file has run, by hand, on a Galaxy S25
  Ultra's NPU (SM8750), measured in [MEASUREMENTS.md](MEASUREMENTS.md).
  With `--npu PTL|LNL` the Intel files are written as described in
  [On an Intel NPU](#on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu), and `verify --backend npu` measures them.
- **verify** embeds every picture with the float32 fine-tune (transformers, on
  the device `tune` would use -- CUDA or MPS when there is one, the CPU with
  `LITETUNE_DEVICE=cpu` -- with the checkpoint's own processor at the tuned
  budget) and with
  the file (LiteRT-LM's `EmbeddingEngine`, each picture given as its bytes),
  and with `--with-base` with Google's 440m file. With `--backend gpu`, on
  macOS, Windows and Linux as for text, litetune gives the GPU backend to both
  the text tower and vision encoder unless the file's vision encoder constraints
  exclude it. Adapter constraints are recorded and left to LiteRT-LM. `convert litertlm`
  writes no vision constraint; Google's E2B bundle constrains only its adapter.
  On one Mac that verify passed on the beans
  file at 55.8 ms per picture, against 154.5 ms with the vision encoder on the
  CPU ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-int8-file-on-a-macs-cpu-and-gpu-and-on-windows)); it has not
  been run with the vision encoder on a Windows or Linux GPU. It refuses a picture
  in both splits, a reference whose soft tokens for a picture differ from the
  count `tune` recorded (the engine reports none, so the file's count is not
  compared), and a `convert.json` that records another budget. Nothing litetune
  reads shows which device the vision encoder itself ran on; the manifest records
  the backend it gave the engine. On the CPU, LiteRT-LM 0.18.0 sets no thread count for the vision encoder, so the
  file and Google's are embedded one after the other, and on a Mac whose CPU
  has SME2, where litetune holds LiteRT-LM to one thread, the file is embedded
  twice and a difference between the two runs fails the harness. GPU image runs
  also repeat the candidate and fail on a difference. The gate is
  the one for text.

In the app, the budget has to be the one tuned at. flutter_edge_ai's
`LiteRtEmbeddingBackend(visionTokensPerImage: N)` sets it, and its default is
140 (flutter_edge_ai_litertlm 1.17.0,
`lib/src/embedding/litert_embedding_backend.dart`); the `.litertlm` does not
record it, so a file tuned at 70 and loaded at the default embeds at 140:

```dart
await FlutterEdgeAi.initialize(
  embeddingBackends: const [LiteRtEmbeddingBackend(visionTokensPerImage: 70)],
);
final embedder = await FlutterEdgeAi.getActiveEmbedder(supportImage: true);
```

Options' examples are then `EmbeddingInput.image(bytes)`; the task prefix
reaches text only, and litetune trains and verifies each picture with no task
prompt. Train on the pictures in the format the app will give (the
flutter_edge_ai_litertlm README's `uprightAndSmall` hands the engine a PNG):
prepare keeps the bytes it is given, and on 1005 crops from an unpublished
fine-tune, each embedded as PNG and as JPEG, the two vectors' mean cosine was
0.918 (0.982 on the base model).

What has and has not been measured
([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-on-images-beans)):

- One run, on beans (three options, 1,295 leaf photos, 300 held out), at 70
  vision tokens. On the 10-shot centroid decider the float32 fine-tune scored
  0.9287, the int8 file 0.9347, the int4 file 0.9413 and Google's 440m file
  0.8233. Both files' gate was inconclusive: the conversion cost per draw was
  -0.0100 to -0.0033 (int8) and -0.0167 to -0.0067 (int4), with intervals of
  ±0.016 to ±0.023 at 300 held-out rows, wider than the 0.01 threshold. Their
  gain over Google's file, +0.1113 (int8) and +0.1180 (int4), was resolved in
  every draw. This was litetune's first int4 image file.
- The same int8 file was measured first with its text tower given a Mac's GPU
  and vision encoder given the CPU, and later through verify with both given the
  Mac's GPU. It was also measured on the Mac's and Windows' CPUs, and its SM8750
  file on a Galaxy S25 Ultra's NPU.
- Not measured here: 140 vision tokens, mirrored copies (one several-question
  run used them, in [MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-on-images-several-questions)),
  and flutter_edge_ai on the NPU file. Through flutter_edge_ai on a Galaxy S25
  Ultra's and a Pixel 8a's CPU the int8 file's vectors matched the host's to
  within 1.5e-7 per value, and the k=10 decider gave the host's answer on every
  held-out picture in all five draws ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-int8-file-through-flutter_edge_ai-on-two-phones)).

### Audio clips

#### Gemma 4 E2B tuned on audio clips

`google/gemma-4-E2B-it` can also be tuned on rows that carry an audio clip, and
take audio after `convert litertlm`. Each row is a prompt, the answer, and a clip: a WAV
file of 16 kHz, mono, 16-bit PCM, from 161 samples (one soft token) to 8.16 s:

```json
{"prompt": "Which one of these words is spoken in the audio clip: yes, no, up, down? Answer with the word only.", "target": "yes", "audio": "clips/0412.wav"}
```

The commands are the picture ones; nothing tells litetune the rows are audio but
the rows themselves:

```bash
litetune prepare --data rows.jsonl --output-dir split --base-model google/gemma-4-E2B-it
litetune tune --model google/gemma-4-E2B-it --data split/train.jsonl --output-dir run
litetune convert litertlm --model run/model --recipe dynamic_wi8_afp32 --output-dir conv
litetune verify --model conv/dynamic_wi8_afp32/model.litertlm --reference run/model \
                --data split/heldout.jsonl --scorer exact-text
```

- **prepare** reads each clip and copies it byte for byte as `audio/<sha256>.wav`.
  It keeps rows that share a clip in the same half of the split, and a `group`
  (a speaker, say) keeps its rows together.
  - It refuses any other format: MP3, FLAC, float or 8-bit WAV, stereo, another
    sample rate. LiteRT-LM would decode and resample those itself, while the
    reference's feature extractor takes samples and assumes 16 kHz, so the two
    sides would not hear the same thing.
  - It refuses a clip longer than 8.16 s, the one window the exported audio
    encoder takes. LiteRT-LM cuts a longer clip into windows encoded apart, the
    reference encodes it whole, and that has not been measured.
  - It refuses a file whose samples are shorter than its header says, a row with
    both a picture and a clip, rows with and without clips in one file, and rows
    with clips when `--base-model` is not given or names another id of the
    gemma-4-e2b family.
  - For a model outside that family an `audio` field is left out and the report
    says so.
- **tune** trains as for pictures: LoRA on the text tower, the towers and token
  embeddings frozen and checked unchanged after the merge, the bundle's template.
  - The turn is the text and then the clip, the order flutter_edge_ai gives Gemma 4.
  - It trains one clip per forward.
  - It runs in the `train-audio` environment: `train-vision` with
    `torch==2.9.1` and `torchvision==0.24.1`. transformers 5.16.1 builds the audio
    tower's mask with a function torch 2.5.1 does not have. This environment
    does not install on Intel Macs or on a glibc older than 2.28: torch 2.9.1
    publishes no wheel for either.
- **convert litertlm** exports the audio encoder (litert-torch's `multimodal_lm` task, no
  vision encoder) in the `export-vision` environment. It reads the bundle back for
  its audio sections, audio markers and template.
- **verify** gives the reference each clip's samples through the checkpoint's
  processor. It gives the candidate the clip's bytes in the message shape the app
  sends, with LiteRT-LM's CPU audio backend; `--backend gpu` and `--backend npu`
  are refused for audio clips, since only the CPU audio backend has been measured.

**Gemma 4 audio under eager attention.** transformers 5.16.1 inverts the audio
tower's attention mask when the model is loaded with `attn_implementation="eager"`,
as litetune loads Gemma 4. The mask arrives as an additive float mask, and the
audio attention applies `logical_not` to it, so it masks every position it should
allow and allows every one it should mask. In a spike outside litetune, the inverted mask cut an untuned E2B's
exact-match accuracy on held-out Speech Commands clips by more than half
([MEASUREMENTS.md](MEASUREMENTS.md#gemma-4-e2b-tuned-on-audio-clips-speech-commands)).

- `tune` and `verify`'s reference give the audio tower a bool mask and leave the
  text tower's attention as it is.
- Before the first row, each checks that the mask the audio attention receives is
  bool, and that padding a clip does not move the tower's output at the clip's
  frames. Either failure stops the run.
- transformers 5.20.0 changed the audio attention upstream
  (huggingface/transformers#49404). litetune's fix must go when its pin reaches
  that release, and the padding check stops a run in which it was left behind.

What has been measured is in
[MEASUREMENTS.md](MEASUREMENTS.md#gemma-4-e2b-tuned-on-audio-clips-speech-commands):
a reference of 0.9284 on 656 held-out clips, an int8 bundle 0.0168 below it and a
float32 bundle 0.0183 below it.

---

## What the model does

Any task shaped as prompt → completion is the walkthrough above. Two tasks get more
from litetune: a tool-calling model whose tools the runtime renders, and a decision
model that picks one of a fixed list of options — as its own `.litertlm`, abstention
included, as a [LoRA file on a shared base](#decisions-as-lora-files-on-one-base-experimental),
or on EmbeddingGemma 2, an embedding model, where abstaining is the app's
calibration and `verify` reports it ungated. Robot actions are not a task litetune
0.11.0 has: [Not built yet](#not-built-yet).

### Tool calling through the runtime

The walkthrough above renders the declarations into every prompt itself. The
other way is to let the runtime do it: bare prompts, and the declarations passed
as a file to `create_conversation(tools=...)`. Then they are an input to every
stage, not only to `bundle`:

```bash
litetune prepare --data raw.jsonl --output-dir data --context-length 1024 \
                 --tokenizer google/functiongemma-270m-it \
                 --base-model google/functiongemma-270m-it --declarations tools.json

litetune tune --model google/functiongemma-270m-it --data data/train.jsonl \
              --output-dir tuned --method lora \
              --prompt-mode runtime_rendered --declarations tools.json

# convert as in step 3, then:
litetune verify --model artifacts/<recipe>/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --declarations tools.json --json > manifest.json
```

`tools.json` is a list of OpenAI function objects, the shape `bundle` takes.

**The order of its keys is settled for you.** The runtime prints a declaration's
keys in the order it is given; FunctionGemma's own chat template sorts them with
`dictsort`, which ignores case. So litetune sorts every mapping in the file the
same way when it reads it, and the training prompt and the runtime then render
the same tokens — the rendering check compares them on every `verify`.

It refuses what the two still render differently, and what a call could not
carry back:

- any schema key the template does not print — among them `nullable`,
  `default`, `format`, `minimum`, `additionalProperties`, a function-level
  `strict`, and `enum` on anything but a string;
- a tool or property with no `description`;
- a property named `description`, `type`, `properties`, `required` or
  `nullable`, and two properties equal but for case;
- an empty collection, and an object property with no properties;
- a type written other than as one of the seven JSON Schema names, in lowercase
  or in capitals;
- a tool or argument name the runtime's call parser cannot read
  (`[a-zA-Z_][a-zA-Z0-9_.-]*`, and not `call`, `true`, `false`, `null` or an
  exponent like `e5` or `e-3`, which its lexer reads as other tokens);
- a key given twice in one object, a tool declared twice, and text that is not
  valid Unicode;
- a description, an enum value or a property name holding `<escape>`, a
  declaration marker or a turn marker, which would end the declaration it is
  written in.

Some are capability you give up — `nullable`, the reserved names, `enum` on a
number, and OpenAI's strict mode; the rest you fix by writing the file
differently. Whatever you remove, remove from what your application sends too:
the runtime renders what it is given. `google/mobile-actions` meets one of them
itself — its tools with no arguments carry `"properties": {}`. The disagreement
is Google's:
[LiteRT-LM#3638](https://github.com/google-ai-edge/LiteRT-LM/issues/3638).

**A call is trained the way the runtime reads one**: inside
`<start_function_call>` and `<end_function_call>`, strings between `<escape>`
markers, numbers, booleans and null bare, and the arguments in the same order as
the declarations — `call:set_alarm{hour:7,label:<escape>wake<escape>}`. Only what
the runtime reads back is trained: a string holding an escape, the end-of-call
marker or one of FunctionGemma's stop tokens (`<end_of_turn>`,
`<start_function_response>`, `<eos>`), NaN or infinity, an integer a double
cannot hold exactly and a name outside its grammar are refused with the row
named, and so is a target whose arguments contradict its declaration.
The order is not cosmetic: with constrained decoding on, the runtime enforces
the declared property order, and an argument out of it is dropped from the
call. So a `runtime_rendered` bundle ships its declarations in the order the
model learned, and its contract's `declarations_sha256` names that list.

**Who serves it this way.** LiteRT-LM's Python API, as
`create_conversation(tools=...)` handed each entry of the bundle's
`declarations.json` whole, `{"type": "function", ...}` — which is how `verify`
asks. A Python function handed as a tool gets a schema the binding writes
itself, and does not render what was trained. Constrained decoding is off
unless you pass a `ConstrainedDecodingConfig` that enables it. Automatic tool
calling is on unless you turn it off: with it on, the binding runs the tools
itself and loops until the model answers in prose, so you are never handed the
call; `verify` measures with it off.

On Kotlin, an `OpenApiTool` returning each entry's `function` object from the
bundle's `declarations.json` — not the whole `{"type": "function", ...}` entry,
which it refuses — registered in the file's order. Parse the file into a JSON
object that keeps its keys' order and hand it on; a data class serialised back
out can reorder the keys. The reflection-based `@Tool` path writes its own keys,
order and `nullable`, so it renders what was trained only for a tool declared
with no `parameters` at all. Constrained decoding there is
`ExperimentalFlags.enableConversationConstrainedDecoding`, off by default and
global to the process, read when a conversation is created. Automatic tool
calling is on by default in Kotlin too; turn it off to be handed the call. Up
to LiteRT-LM 0.16.1 the runtime reads every number in a call as a double, so an
integer argument arrives as `7.0`; from 0.17.1 an integer that fits in 64 bits
arrives as one (`fc_parser.rs`). Read it as a number either way.

flutter_gemma uses this path for FunctionGemma on a `.litertlm` from core 1.8.4
with `flutter_gemma_litertlm` 1.7.1: it hands the runtime the declarations
(`_nativeToolsJson` in `lib/src/ffi/ffi_inference_model.dart`) and creates the
conversation with constrained decoding on (`lib/src/ffi/litert_lm_client.dart`),
so the grammar-on number is its path; releases before core 1.8.4 render
FunctionGemma's declarations in Dart and are not served the way it is measured.
`flutter_gemma_litertlm` 1.8.0 ships LiteRT-LM 0.17.1; `flutter_edge_ai_litertlm`
1.22.0 runs LiteRT-LM 0.20.0 (its CHANGELOG; the native tag is `native-v0.20.0`), the
runtime this litetune verifies on.

**`verify` picks the path from the model, not from a flag.** With declarations
and a family whose runtime renders them, it asks the runtime for a structured
call instead of reading text, twice: with constrained decoding off — the
runtime's default, and what the reference is compared with — and on, which is
what an application that enables it gets. How far the two differ, and which way,
is reported. A prompt the runtime gives no reply to is scored as a wrong answer
and counted apart by reason: its call parser rejecting what the model wrote, or
a prompt reaching the bundle's token limit. Any other reason, on any prompt,
leaves that mode unmeasured — with the grammar off the run ends as a harness
failure, with it on the mode is reported as not measured and the grammar-off
number stands — and anything else going wrong ends the run. The reference's
text is read the way the runtime reads a reply, only between the call markers,
and a reply with more than one call is a wrong answer on both sides.

**What it refuses.** Structured targets in `runtime_rendered` without
`--declarations`: their descriptions and types are your application's contract
and cannot be read off the targets. `--declarations` for a `runtime_rendered`
split of a family whose runtime litetune does not record as rendering them. A
structured target for a family whose call format litetune has not measured:
supply each row's `completion` instead. In `tune`, a row with a target and no
completion — run `prepare`, which writes it — and a call row whose completion
the runtime would not read as exactly its target's call, with the target's
types, and nothing after it: no call markers, as in a split prepared by 0.1.6
or earlier, a number written as a string, text after the call, or a stop token
inside a string. Drop such a completion so `prepare` renders it. A call to a
tool the declarations do not offer, and a call in a row whose target is text.
Marked calls in `runtime_rendered` for a local checkpoint whose `config.json`
says `gemma3_text`, which is FunctionGemma and Gemma 3 alike: say which it is in
its `litetune.json`. `verify` without `--declarations`
for a `runtime_rendered` checkpoint that recorded some, and `--scorer
exact-text` on the tool path. In `prerendered` the declarations file's bytes are
the record, so the file `tune` read has to reach `verify` and `bundle`
unchanged. `prepare` without `--base-model` still renders FunctionGemma's
format, and the report says that it assumed it.

### Decisions: a model that chooses among options

A decision model answers a question about a text with one of a fixed list of
options: which emotion, which support issue, yes or no. It is an ordinary
`.litertlm`, made for flutter_edge_ai's `InferenceModel.createDecider`, which
is to score every option's log-probability through the runtime instead of
letting the model generate (a proposal; see below). litetune trains it,
measures it the way `createDecider` is to use it, and writes the question, the
options and the calibration into the `.litertlm` itself. Nothing ships beside
it.

Rows carry the text and the option it should get; `questions.json` names the
question and the options, in the order the prompt lists them:

```json
{"prompt": "i finally got the job and cannot stop smiling", "label": "joy"}
```

```json
{"type": "choice", "question": "Which emotion does the text express?",
 "options": [{"id": "sadness"}, {"id": "joy"}, {"id": "anger", "description": "cross or annoyed"}],
 "none_option": "none_of_these"}
```

A row whose `label` is `null` is outside every option and is trained as the
`none_option`. `type` is `choice`, `noul` (options `no`, `yes`) or `score`
(levels lowest first, given as their text). Then:

```bash
litetune prepare --data rows.jsonl --questions questions.json --output-dir data \
                 --context-length 2048 --base-model google/gemma-3-270m-it \
                 --tokenizer google/gemma-3-270m-it

litetune tune --model google/gemma-3-270m-it --data data/train.jsonl \
              --decision data/decision.json --output-dir tuned --method lora \
              --epochs 2 --prompt-mode runtime_rendered --max-seq-length 2048

litetune convert litertlm --model tuned/model --train-metrics tuned/metrics.json \
                 --output-dir artifacts --recipe dynamic_wi8_afp32 --recipe none

litetune verify --model artifacts/dynamic_wi8_afp32/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --calibration data/calibration.jsonl \
                --float-twin artifacts/none/<name>.litertlm --json > manifest.json

litetune bundle --output-dir bundle --model artifacts/dynamic_wi8_afp32/<name>.litertlm \
                --verify-manifest manifest.json --train-metrics tuned/metrics.json \
                --base-model google/gemma-3-270m-it --base-model-revision <sha>
```

What each stage does differently for a decision:

- **prepare** renders every row into the prompt `createDecider` sends — the
  text, the question, one option per line, "Answer with the id of one option."
  — with the option id as the completion. It sets a tenth of the rows aside as
  `calibration.jsonl` and writes `decision.json`. It refuses a label outside the
  options and refuses to write a split in which some option has no training row.
  The prompt is pinned by golden strings that litetune's renderer tests against
  and that flutter_edge_ai's proposed renderer is to test against too
  (`tests/fixtures/decision-contract-v1.json`).
- **tune** checks every row against `decision.json` and records the decision
  beside the checkpoint, where the later stages read it.
- **convert litertlm** names `--prefill_lengths=128`, the exporter's own default, so a
  decision bundle keeps the signature it was measured with. Up to 0.8.2 it
  added an 8-token signature because litetune's mode `once` re-prefilled one
  token on LiteRT-LM 0.18.0; on 0.19, with the #3561 fix, mode `plain` needs no
  re-prefill. With a `prefill_8` signature an Intel Arc B390 under Direct3D 12
  answered wrong
  ([MEASUREMENTS.md](MEASUREMENTS.md#why-the-decision-failed-on-intel-arc),
  google-ai-edge/LiteRT-LM#4460). A decision bundle converted by litetune 0.8.2
  or earlier carries that signature; converting it again drops it. Whether a
  decision without it agrees with the CPU on an Arc GPU was not measured.
- **verify** scores every option on every calibration and held-out row with the
  float checkpoint, sixteen rows of a similar length at a time (the most
  padded batch is checked row by row first, and falls back to one row at a
  time if it differs), fits a temperature and, for `choice`, the threshold below
  which an answer abstains, then scores 200 held-out rows, spread through the
  split, through the runtime and compares. It refuses a runtime that scored
  another prompt than the reference, a runtime whose answers agree with the
  reference's on fewer than 95 % of rows, a float twin whose per-token scores
  differ by more than 1e-3 nats, and a threshold that answers no in-scope row.
  A self-check still distinguishes the old #3561 behavior: on LiteRT-LM 0.19.1
  and 0.20.0 it says `not dropped` and selects mode `plain`; on 0.18.0 it says `dropped`
  and selects the compatibility mode `once`.
- **bundle** writes the decision and its calibration into the `.litertlm` as a
  `litetune.decision` section when verify passed or was inconclusive. With any
  other status it bundles the file without the section, taking out one an
  earlier bundle left, and carries that status: a failed gate exits 1, a verify
  that could not check exits 4. With the section, it prints the call:

  ```dart
  final decider = await model.createDecider(
    options: [DeciderOption('sadness'), DeciderOption('joy'), DeciderOption('anger')],
  );
  ```

The app passes every trained option, in any order, and never the
`none_option`: the prompt lists them in the trained order, and the question,
the `none_option` and the calibration come from the section.
flutter_edge_ai's `createDecider` for a `.litertlm` is a proposal at the time
of writing; until it ships, that call throws `DeciderUnsupportedException`.

What has and has not been measured:

- Decisions are trained and measured on several tasks on
  `google/gemma-3-270m-it`, and on one task, emotion with six options, on
  `gemma-3-1b-it`, `functiongemma-270m-it`, `gemma-4-E2B-it`, Qwen3 0.6B and
  1.7B, Qwen2.5 0.5B and 1.5B Instruct, `MiniCPM5-1B`, `granite-4.1-3b` and
  `Qwen3.5-0.8B`.
  Each passed `verify` but `gemma-3-1b-it`, whose abstain rule was wrong on
  more held-out rows than its budget allowed
  ([MEASUREMENTS.md](MEASUREMENTS.md#every-family-on-emotion)). Another model
  of a family litetune has a rule for is accepted with a limitation saying
  which of its family's models were measured; for every family but Gemma 3
  text `verify` also needs `--float-twin`, which checks the runtime's scoring
  method on the checkpoint. A model with no family rule is refused. `choice`
  questions have been measured on several tasks, `noul` on two and `score` on
  one. As `noul`,
  SST-2's eight-bit bundle answered as the reference did on 0.9767 of 300 rows
  and passed verify's 0.95 gate. Irony's, trained for two epochs, did so on
  0.9367 and was refused; trained for four or six, it passed at 0.9667 and
  0.9500, and its reference's accuracy did not change by a resolved amount. As
  `score`, SST-5's five levels passed at 0.9567
  ([MEASUREMENTS.md](MEASUREMENTS.md#decisions-a-model-that-chooses-among-options)).
- It needs training on the task: the untuned model, and a model trained on
  other tasks, chose far worse.
- `verify` measures scoring on the CPU backend. With `--backend gpu` it asks
  for the GPU, and calls the scores measured there only when the platform's
  reading shows every run on it (how each platform is read, and what Linux
  needs: [Limitations](#limitations)). On macOS LiteRT-LM's package gives a few rows
  wrong scores, at different rows in each run, so on every platform every row
  is scored twice, the rows that differ five more times, and the scores most
  of the readings gave are kept (a family that scores each option on an
  Engine of its own is refused on the GPU). One emotion bundle has been run so
  on each platform: it passed on a Mac and on an NVIDIA L4 under Linux, where
  the two runs agreed on all 300 rows, and failed the harness on an Intel Arc
  B390 under Windows, where they differed on 111 rows and the third run
  settled none ([MEASUREMENTS.md](MEASUREMENTS.md#the-gpu-on-windows-and-linux)): on that
  integrated GPU and on an Arc 140V, both under Direct3D 12, LiteRT-LM's GPU path
  gave other answers than its CPU path on 40 prompts, in plain generation too, on
  litert-lm 0.18.0 on both and 0.19.0 on the B390
  ([MEASUREMENTS.md](MEASUREMENTS.md#why-the-decision-failed-on-intel-arc)). It is measured against
  the float reference on LiteRT-LM 0.18.0, on one unreleased nightly with the #3561
  fix, and in mode `plain` on 0.19.1 and 0.20.0 only (MEASUREMENTS.md, "On LiteRT-LM
  0.19.1" and "On LiteRT-LM 0.20.0"). On a Mac CPU with SME2 it scores on one thread
  ([Which runtime each version measures on](#which-runtime-each-version-measures-on)). On another runtime, `verify` needs `--float-twin` to say more than
  "could not check". One phone, a Galaxy S24, scored three bundles on its CPU
  and GPU with a port of verify's runtime scoring: SST-5's agreed with the
  reference on 0.9433 of the rows on both, under the 0.95 floor. Every row
  where its CPU chose otherwise, and 14 of the 17 on its GPU, was one where the
  reference's best two levels were under 0.2 nats apart
  ([MEASUREMENTS.md](MEASUREMENTS.md#the-three-passing-bundles-on-a-phone)).
- A decision costs one scoring pass per option, so the cost grows with the
  option count. On CLINC150 (150 intents), a
  frozen embedding model with a linear head was more accurate (0.954 against
  0.903); with 55 options the difference was not resolved.
- Without out-of-scope rows (`label: null`) in the calibration split, the
  threshold caps the error on answered rows and does not reject out-of-scope
  inputs reliably.
- One question per model. The order the app lists the options in is not
  used, and another order than the trained one is not measured. Without
  `--questions` the prompt asks a generic question, which is not measured.

#### Decisions on EmbeddingGemma 2: an embedding model fine-tuned for your options

The other decider flutter_edge_ai has, `EmbeddingModel.createDecider`, embeds
the input and answers with the option whose examples' centroid is nearest; any
embedding model can serve it. litetune fine-tunes
EmbeddingGemma 2 for it, and the file it writes is what the app loads
([EmbeddingGemma 2: an embedding model](#embeddinggemma-2-an-embedding-model)).

In the app:

```dart
// ignore_for_file: experimental_member_use
final decider = await embedder.createDecider(
  options: [
    DeciderOption('card_lost', examples: [
      EmbeddingInput.text('I think I left my card in the shop'),
      EmbeddingInput.text('my card is gone and I need to block it'),
    ]),
    DeciderOption('refund', examples: [
      EmbeddingInput.text('I want my money back for this order'),
      EmbeddingInput.text('please refund the duplicate charge'),
    ]),
  ],
  embedderId: 'banking-v1',
);
```

`embedder` is the `EmbeddingModel` loaded from the file (flutter_edge_ai's
README, "Pick one of N options"). The examples are the app's own; verify
measured ten per option. The default calibration, `crossFit`, needs at least
two inputs per option and abstains below a threshold it fits on them. verify
gates on every request answered, which is
`calibration: const EmbeddingDeciderCalibration.none()`, and reports the
`crossFit` abstention beside it, ungated, for options without a description.

Every int4 file is the same size and is named `model.litertlm`, so two
fine-tunes are told apart only by their bytes: give the decider an
`embedderId` that changes with the file, the same one to `loadDecider` for a
saved decider, and rename the file before shipping more than one.

What has and has not been measured
([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file)):

- litetune's own stages, end to end on banking77 (77 options), passed
  `verify` with both files: a conversion cost of -0.0002 (int8) and +0.0037
  (int4) on the 10-shot centroid decider, the int4 cost resolved in three of
  five draws and under 0.01 in all of them. On CLINC150 (150 options), run
  from the published 0.7.0, both passed too: -0.0001 (int8) and +0.0026
  (int4). On banking77 and CLINC150 with the
  decider's prefix, an earlier measurement gave int4 costs of 0.0027 and
  0.0017 and int8 0.0002; on emotion (six options), behind a classification
  prefix, both files' centroid of every training row was within 0.0005 of the
  fine-tune's.
- The fine-tune helps where the decider has few examples: at ten per option
  the files beat Google's by +0.014 (int4) and +0.018 (int8) in litetune's
  run, and the float32 fine-tune beat it by +0.030 to +0.054 at five or ten
  per option in the earlier measurement. A linear layer fitted on every training row did not help:
  Google's file scored 0.9534 against the fine-tune's 0.9389 in litetune's
  run.
- The app's default calibration, `crossFit`, abstains below a threshold it
  fits on the examples. verify fits it the same way and reports it, ungated:
  at ten per option the fine-tuned files answered 0.9068–0.9094 of the
  requests on banking77 and 0.9061–0.9082 on CLINC150, and were right on
  0.9660–0.9702 and 0.9942–0.9948 of those, where Google's file answered
  0.9558 and 0.9581 and was right on 0.9268 and 0.9594. The rows verify
  scores are all in scope.
- With a fine-tuned file, `crossFit` with keep 0.98 answered 0.9541
  (banking77) and 0.9470 (CLINC150) and refused 0.9500 of CLINC150's
  out-of-scope requests, against 0.9062 for Google's file at the default;
  `fromLabelled` fitted on in-scope requests refused 0.0988 of them, and
  `minSimilarity` 0.875 answered 0.8389 of banking77. Measured at ten per option, out-of-scope on CLINC150
  only; see [MEASUREMENTS.md](MEASUREMENTS.md).
- Option descriptions, which the app adds to an option's centroid, were not
  used in training and are not measured.
- Measured on LiteRT-LM 0.18.0 from PyPI: on an x86 host's CPU, and with
  `verify --backend gpu` on a Mac's GPU, which passed the same gate (0.9311
  against the reference's 0.9312) with vectors further from the reference
  (cosine 0.9969 against 0.99928 on the CPU); see *The CPU and the GPU on a
  Mac* in MEASUREMENTS.md. The beans image file has also run `verify --backend
  gpu` on Windows (an Intel Arc B390) and on Linux (an NVIDIA L4), see *The GPU
  on Windows and Linux*; a text file has not been measured on a GPU there. The app's own runtime build, a phone's CPU
  through the app, Google's NPU files and the web are not measured here (an NPU
  file `convert litertlm --npu` wrote is, below). Training was measured on the CPU only.
- On a 32-vCPU Intel Xeon, at four threads, verify took 47 minutes (int8) and
  35 (int4) on 11,775 rows with `--with-base`, Google's file embedded beside
  the candidate; the previous litetune, embedding one after the other on the
  same machine, took 76 and 62.

---

## What you ship: formats, delivery, NPU targets

In reading order:

- a `.litertlm` for LiteRT-LM, one per recipe: the primary output;
- an ONNX folder for onnxruntime-genai, the other format;
- a decision delivered as a LoRA file on one shared `.litertlm` base;
- a file compiled for an NPU: a language model's generation bundle for a Qualcomm
  NPU, for four checkpoints, and an EmbeddingGemma 2 file for a Qualcomm or an
  Intel NPU;
- `towers`, which drops Gemma 4's vision and audio towers from a bundle or adds
  them.

### A `.litertlm` bundle for LiteRT-LM: `convert litertlm`

The primary output, and the one both walkthroughs make: one `.litertlm` per
recipe, under `<output-dir>/<recipe>/`, its path printed in `convert litertlm`'s
summary. LiteRT-LM loads it natively on Android, iOS, macOS, Linux and Windows, on
the CPU or the GPU; which apps load it is under
[Load it in your app](#load-it-in-your-app). A file compiled for an NPU is a
different one: [NPU targets](#npu-targets).

**What litetune puts into it** beside the weights the recipe quantised, each
explained under [What it knows](#what-it-knows-that-a-shell-script-does-not):

- the export flags its family needs, among them the model type that gives
  FunctionGemma its tool-call channel and a chat template the runtime can
  execute; every bundle's template is checked after export to hold a LiteRT-LM
  conversation past its first message, and a bundle that does not, or could not
  be checked, says so in `convert litertlm`'s report;
- for a checkpoint with a SentencePiece `tokenizer.model`, a SentencePiece
  tokenizer section rather than an HF one, which would lose FST-constrained
  decoding: `tune` copies the file back beside the checkpoint and records in
  `metrics.json` whether it managed to;
- `prefer_activation_type = fp32`, which `convert litertlm` writes into every
  bundle that does not already declare one: without it the GPU text executor
  computes in F16, which in the runs measured gave `<pad>` floods and other
  invalid replies while the engine reported success. A bundle that could not be repacked
  is named in the limitations
  ([Limits on the numbers](#limits-on-the-numbers));
- for a Gemma 4 E2B tuned on pictures or audio clips, its vision or audio
  encoder ([Pictures](#pictures), [Audio clips](#audio-clips)).

**What travels beside it.** A bundle is model, declarations, contract and report,
because the last three cannot be recovered from the file: `bundle` (step 5)
writes the tool declarations as `declarations.json`, and a `contract.json` with
the prompt mode the model must be called in, its stop tokens, the base model and
its revision. The wrong prompt mode produces a fluent wrong answer, not an error.
For a decision model `bundle` writes the question, the options and the
calibration into the `.litertlm` itself, and only after a `verify` that passed or
was inconclusive ([Decisions](#decisions-a-model-that-chooses-among-options)).

**What `verify` checks.** It runs the file on LiteRT-LM, on this machine's CPU or,
with `--backend gpu`, its GPU, against the float twin on the held-out rows. In
`runtime_rendered` it first checks that the runtime renders every held-out prompt
to the reference's token ids; then it reports the conversion cost with its interval and
gives the verdict as the exit code ([Exit codes](#exit-codes)). With tool
declarations, for a family whose runtime renders them, it asks the runtime for
structured calls, with constrained decoding off and on ([Tool calling through the runtime](#tool-calling-through-the-runtime)).
The conditions are under [Limits on the numbers](#limits-on-the-numbers).

#### Recipes

The recipes are
[AI Edge Quantizer](https://github.com/google-ai-edge/ai-edge-quantizer)'s,
applied by `litert-torch export_hf` during `convert litertlm`, and `--recipe` passes a
name litetune does not know straight through to it. litetune defines exactly one
of its own, shipped as a quantizer recipe file inside the package; what it adds
to the rest is a measurement of what each costs on your task. The costs below
were taken on litert-lm 0.16.1, the runtime 0.1.x pins, and the four-bit rows
give 0.17.1's beside them, the runtime litetune 0.2.0 – 0.3.0 pin. The two runs
differ in runtime, transport and possibly CPU; see
[MEASUREMENTS.md](MEASUREMENTS.md#four-bits-on-litert-lm-0171) for both.

| recipe | |
|---|---|
| `dynamic_wi8_afp32` | the toolchain's default; its own docstring warns quality "may suffer" |
| `weight_only_wi8_afp32` | dequantizes before compute, so slower by an unmeasured amount |
| `dynamic_wi4_afp32` | 4-bit channelwise. On 0.16.1 refused on three of the four models measured — a leaked `<bos>` on gemma-3-270m, degenerate repetition on Qwen3 and, past the gate, on 65 of 600 rows on gemma-3-1b — and on Qwen2.5-0.5B it ran all 600 and cost +0.2567, a third of the model's accuracy. On 0.17.1 the same three refused, all for repetition, and Qwen2.5-0.5B cost +0.2683 |
| `weight_only_wi4_afp32` | 4-bit channelwise, dequantised before compute. On 0.16.1 refused on all four, and always the same way: prompts that never finished; on Qwen2.5-0.5B the gate opened and one generation of 600 still hit litetune's 300 s per-prompt limit. On 0.17.1 the other three refused again, and Qwen2.5-0.5B cost +0.2500 against its float 0.7700, the transport no longer cutting a single prompt at 300 s but giving the split 300 s per prompt as one budget |
| `dynamic_wi4b32_afp32` | 4-bit in blocks of 32. Reached a score on all four; cost +0.0350 on a tuned Qwen3-0.6B, +0.0767 on a tuned Qwen2.5-0.5B, +0.0883 on a tuned gemma-3-1b and +0.3483 on a tuned gemma-3-270m on 0.16.1, and +0.0283, +0.0767, +0.0833 and +0.3650 on 0.17.1 |
| `dynamic_wi4b32_emb8_afp32` | litetune's own: those weights with int8 embeddings. +0.0550, +0.0917, +0.0883 and +0.3200 on the same four on 0.16.1, and +0.0500, +0.0833, +0.0783 and +0.4067 on 0.17.1 |

`--recipe` has no default. A sweep of one is not a comparison. **At four bits,
on litert-lm 0.16.1, every model measured here lost accuracy the sample
resolves, and how much does not follow from its family or its parameter count:
3.50 points on Qwen3-0.6B, 7.67 on Qwen2.5-0.5B, 8.83 on Gemma 3 1B and 34.83 on
the 270M** — see [MEASUREMENTS.md](MEASUREMENTS.md) for the intervals, the
refusals and what those numbers do not establish.

### An ONNX folder for onnxruntime-genai: `convert onnx`

```
litetune convert onnx --model ./tuned/model --train-metrics ./tuned/metrics.json \
                 --recipe fp32 --recipe int8 --output-dir ./onnx
litetune verify --model ./onnx/int8 --reference ./tuned/model --data ./prepared/heldout.jsonl \
                --scorer exact-text
```

- **Writes** one folder per recipe, `onnx/fp32/` and `onnx/int8/`, laid out the way
  onnxruntime-genai's model builder lays it out: `genai_config.json`, `model.onnx`,
  `model.onnx.data`, the tokenizer files and the chat template, plus a `convert.json` with
  every file's sha256. That folder is what `og.Model(folder)` loads, and the layout
  flutter_edge_ai's ONNX package reads; no folder has been run in flutter_edge_ai.
- **Built by** onnxruntime-genai 0.20.0's model builder for the CPU, in an environment of
  its own (`onnx-export`: torch 2.15.0, transformers 5.26.0, onnxruntime 1.32.0); Python
  3.11–3.14.
- **Recipes:** `fp32` and `int8` (the builder's `-p int8`), and no default. `int4` is
  refused: the builder's default int4 (RTN, block 32) cost a tuned gemma-3-270m-it 0.2583
  exact match on banking77, resolved, in a research run before this command existed
  ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)).
- **Families:** gemma-3-270m and gemma-3-1b (Gemma 3 text), Qwen3-0.6B and Qwen3-1.7B,
  Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, from a local directory, each checked
  against its own `config.json`. Refused with the reason: MiniCPM5 (onnxruntime-genai's
  tokenizer rejects its tokenizer), FunctionGemma and any checkpoint trained with tool
  declarations (onnxruntime-genai's template engine fails on tools), Qwen 3.5, Gemma 4,
  EmbeddingGemma 2, decision checkpoints, LoRA adapters, a checkpoint trained on
  pre-rendered prompts. The reasons for MiniCPM5, FunctionGemma, Qwen 3.5 and Gemma 4 were
  observed on 2026-12-06 ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)).
  `convert litertlm`'s own flags are not `convert onnx`'s: its parser rejects them.
- **Nothing local in the folder.** A tuned Gemma 3's `tokenizer_config.json` reached the
  builder's folder with the absolute path of its tokenizer model (`vocab_file`); convert
  removes that key, and refuses to publish a folder in which any file names a local path it
  knows: the checkpoint's, the base model's, the output's or the home directory. A folder is
  published whole or not at all.
- **`genai_config.json` keeps the builder's sampling settings** (a Gemma 3 folder samples,
  top_k 64), because that is what an app reads. `convert.json` names them, and where they
  differ from the checkpoint's `generation_config.json` (Qwen2.5's `repetition_penalty` 1.1
  arrives as 1.0).
- **verify** recognises the folder by its `genai_config.json` and runs it through
  onnxruntime-genai on the CPU as the candidate, against the same float reference as a
  `.litertlm`: greedy, every search setting of the folder pinned to its greedy value, the
  prompt rendered by the folder's own template and tokenizer and checked token for token
  against transformers', and the generated ids decoded by the reference's own call, because
  onnxruntime-genai's decoder drops special tokens. `--backend` other than `cpu`, decision,
  embedding, tool and picture checks are refused for a folder.
- **Measured:** banking77 fine-tunes of gemma-3-270m-it and Qwen2.5-0.5B-Instruct, 600
  held-out rows: fp32 gave the reference's text on every row, int8's cost did not resolve
  on either ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)).
  gemma-3-1b, Qwen 3 and Qwen2.5-1.5B were not measured on this path.
- **Windows:** `convert onnx` and `verify` of its folders run on Windows x64, unlike
  `convert litertlm`: every pin of both environments installs there. On a Panther Lake
  laptop under Windows 11 with Python 3.12, a tuned gemma-3-270m-it converted at fp32 and
  int8 and both folders verified on 20 held-out rows
  ([MEASUREMENTS.md](MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)). The folder is
  not byte-identical to one built on a Mac: the rotary tables the builder computes differ
  by at most one float32 step, and 146 of an int8 folder's 435,814,400 quantized weight
  bytes by one quantization step. On those 20 rows the Windows int8 folder answered one
  row differently from the Mac's.

### Decisions as LoRA files on one base (experimental)

Instead of one `.litertlm` per task, a decision can ship as a small LoRA file
that LiteRT-LM 0.20.0 attaches per session to one shared base. On Gemma 3 270M
at rank 16 the int8 base is 285 MB and each task's file 6 MB. A task merged
through litetune's usual exporter (`export_hf`) is 456 MB; the same weights
merged through the slotted base's converter (`--lora-slots 0`) are 284.3 MB, so
the smaller size of one task is the exporter's doing. What LoRA delivery saves
is every further task's copy of about 285 MB. Accepted for FunctionGemma 270M
and Gemma 3 270M and 1B, exported through litert-torch's Gemma 3 builder, and
for Qwen 3, Qwen 2.5, MiniCPM5 and Qwen 3.5, exported through `export_hf` as
`convert litertlm` exports them (measured on Qwen3-0.6B, Qwen2.5-0.5B-Instruct and
MiniCPM5-1B on Linux: float32 parity within 2.7e-4 nats, where Gemma 3 1B's was
2.8e-4; Qwen3.5-0.8B's, within 5.7e-5 nats, was measured with the spike's own slots
script and file writer). Qwen 3.5's attention slots sit on its full-attention layers only, six of
Qwen3.5-0.8B's 24: the other 18 are linear-attention layers without q, k, v and o.
`export_hf` has no LoRA inputs in the litert-torch litetune pins,
so litetune adds them in the exporter's process, the way
google-ai-edge/litert-torch#1321 (not yet merged) does, and refuses to when the
installed litert-torch is not the one that was written against. Gemma 4 E2B
(`google/gemma-4-E2B-it`) exports through `export_hf` too, with two differences.
Its slots are sized layer by layer: the full-attention layers have a head size of
512 against 256, and its last 20 of 35 layers reuse earlier layers' keys and
values and have no k or v projection, so they get q and o slots only (200 slots
at any rank). And its base carries the vision encoder, exported as `convert
litertlm` exports a checkpoint trained on pictures; a picture through such a base
was measured on a CPU outside litetune, and in no app ([Pictures](#pictures), above).
Other families are refused by name: Gemma 4 E4B and the
larger variants, and Granite 4.1, have not been exported with slots.

```bash
# Once per base model, recipe and rank: a base with LoRA inputs. Its revision
# is the Hub commit it was exported from, `base_model_revision` in
# bases/dynamic_wi8_afp32/<base>.json.
litetune convert litertlm --model google/gemma-3-270m-it --lora-slots 16 \
                 --recipe dynamic_wi8_afp32 --output-dir bases

# Per task: train an adapter on that revision, write it for that base, verify, bundle.
litetune tune --model google/gemma-3-270m-it --revision <revision> \
              --data data/train.jsonl --decision data/decision.json \
              --method lora --delivery adapter --output-dir tuned
litetune convert litertlm --model tuned/adapter --for-base bases/dynamic_wi8_afp32/<base>.litertlm \
                 --output-dir adapters
litetune verify --model bases/dynamic_wi8_afp32/<base>.litertlm \
                --lora-file adapters/<task>.<8hex>.lora.tflite --reference tuned/model \
                --data data/heldout.jsonl --calibration data/calibration.jsonl --json > manifest.json
litetune bundle --output-dir bundle --model bases/dynamic_wi8_afp32/<base>.litertlm \
                --lora-file adapters/<task>.<8hex>.lora.tflite --verify-manifest manifest.json \
                --base-model google/gemma-3-270m-it --base-model-revision <revision>
```

Each adapter file is named `<task>.<8hex>.lora.tflite`: `<task>` is the name of
the tune run's output directory (`tuned` above, so name it after the task) and
the hex the start of the file's sha256. `bundle` writes its copy under a name of
the same form.

- **Training targets.** LiteRT-LM names LoRA inputs for attention only, so
  `--delivery adapter` trains q, k, v and o, where the merged path trains all
  seven projections. On banking77 and CLINC150 that cost 2 to 8 points of the
  float32 reference's accuracy. For FunctionGemma, Gemma 3, Qwen 3, Qwen 2.5,
  MiniCPM5 and Qwen 3.5 (Gemma 4 E2B gets attention slots only),
  `--adapter-targets all` together with `convert litertlm --lora-slot-targets all`
  adds the MLP's gate, up and down under attention names with indices past the
  last layer. Measured on real checkpoints for Gemma 3 270M, Qwen3-0.6B and
  Qwen3.5-0.8B; for Qwen 2.5 and MiniCPM5 only on tiny random models; for
  FunctionGemma and Gemma 3 1B not at all.
  LiteRT-LM 0.20.0 binds those by name and size, but that is undocumented
  behaviour, so `verify` then requires `--float-twin`. On Qwen 3.5 an attention
  adapter reaches q, k, v and o of the six full-attention layers alone, so train
  it with `--adapter-targets all`: that is the seven projections litetune's
  merged Qwen 3.5 run trains. Gemma 4 E2B takes attention adapters only: its
  KV-shared layers have an MLP twice as wide as the others, and no base with
  MLP slots has been exported for it, so `--adapter-targets all` and
  `--lora-slot-targets all` are refused for it.
- **Pictures.** `tune --delivery adapter` refuses rows that carry a picture:
  `verify --lora-file` measures a file on decision rows, and a decision on
  picture rows is refused. The runtime itself applies a Gemma 4 E2B LoRA file in
  a session that is sent a picture (beans, measured outside litetune; see
  MEASUREMENTS.md).
- **Matching.** The base carries a `litetune.lora_base` section and the adapter
  a `litetune.adapter` entry. `convert litertlm --for-base` refuses an adapter whose
  base model, revision, rank, targets or layers do not fit the base (the
  revision is read from the tune run's `model/litetune.json` beside the
  adapter, and a run that recorded none is refused). `verify`
  and `bundle` refuse a file whose lineage, slots, rank or source run differ
  (the source run: the PEFT adapter the reference merged), or whose
  calibration was measured on another build of the base. The runtime checks
  only each tensor's byte size and the rank, and fills an input the file has
  no tensor for with zeros.
- **The decision lives in the adapter.** The base is shared, so `bundle
  --lora-file` writes the question, the options and the calibration into a copy
  of the adapter, and only when `verify` passed or was inconclusive.
- **Same function in float32, not in int8.** In float32, base plus adapter
  scored as the merged model (9.5e-5 nats). On an int8 base the merged model
  quantises W + BA, while the adapter adds a float32 BA to a quantised W. On
  Gemma 3 270M, over four int8 comparisons, the adapter's accuracy was within 2
  points of the merged model's; the largest gap on any family was Gemma 4 E2B's
  on banking77, 3.0 points on 100 rows.
- **Runtime.** The LoRA works in Google's PyPI wheel and in litertlm_dart
  0.20.1, whose native libraries carry a backport that loads a text LoRA
  (`ConversationConfig.loraConfig`, `EngineConfig.loraRank`). Through
  litertlm_dart, with Gemma 3 270M, in a plain Dart program on a Mac's CPU and in a Flutter
  app on a Galaxy S25 Ultra's CPU and GPU, base plus adapter scored as the merged model
  in float32 (within 7.1e-5 nats), and in float32 on the CPU gave the same
  answers on every row. On that phone's GPU litertlm_dart 0.20.1 wrote its
  weight cache beside the model, so a model in a directory the app cannot write
  needed `EngineConfig.cacheDir`. An app
  whose LiteRT-LM is built from the public v0.20.0 source does not get the
  adapter applied: that source answers a text LoRA with "Lora is not
  supported." (`resource_manager.cc`). How an app or plugin on such a build
  surfaces that error has not been checked. `verify --lora-file` runs on the
  CPU only and refuses the GPU, and a base with slots is not compiled for an
  NPU.

Measured in [MEASUREMENTS.md](MEASUREMENTS.md#decisions-as-lora-files-on-one-base):
parity, accuracy on three tasks, sizes, switching between adapters, and the
same files through litertlm_dart on a Mac and a phone. With
4 CPU threads, a session that prefills one short prompt and scores one target
took 51 ms once its adapter had been used.

### NPU targets

`convert litertlm --npu <SoC>` writes one file per SoC, and `--npu` repeats to
compile for several SoCs of one vendor in one run (Qualcomm and Intel compile on
different hosts, so a mix is refused): a generation bundle for a Qualcomm NPU, for the four
language-model checkpoints it accepts (below), and an EmbeddingGemma 2 file for a
Qualcomm or an Intel NPU. A Qualcomm compile runs on Linux x86-64, an Intel one on
Windows x64. `verify --backend npu` measures what it wrote on the device.

#### A generation bundle for a Qualcomm NPU: `convert litertlm --npu`

```
litetune convert litertlm --model ./tuned/model --output-dir ./out --npu SM8750 \
                 --calibration-data ./prepared/train.jsonl
```

- **Writes** `out/npu-SM8750/model.litertlm` and its own `convert.json` — the file's
  sha256, the SoC, the cache length, the calibration set's length range, the exporter
  flags and the toolchain versions — instead of the CPU/GPU bundles. `--npu` repeats for
  SM8550, SM8650, SM8750 and SM8850; every SoC is compiled before any is published, and
  each SoC's directory is created new and written whole.
- **Families:** `gemma-3-text` (270M), `qwen-3` (0.6B), `qwen-2.5` (0.5B) and `minicpm5`
  (1B), the families and sizes whose bundles have run on an SM8750 NPU through these stages
  (how, under *What it cannot check*). A checkpoint is sized by the parameters in its own
  safetensors besides the output layer, within 1% of its family's measured count (room for
  added tokens), and by its name only when it has none; a larger size of the same family
  is refused, as is any other family — Gemma 4 and Qwen 3.5 with the defect that stops
  them, FunctionGemma because tool prompts have not been measured on this toolchain.
  **Generation only:** a decision checkpoint is refused —
  option scoring rewinds the session to the prompt once per option, and LiteRT-LM's NPU
  executor rolls back one token only.
- **How:** litert-torch's `npu_export` stages — export with a split KV cache, prefill
  128 and `--cache-length` (default 1024), the family's own exporter flags; static-range
  calibration; A16W8 quantization; the Qualcomm compile per SoC.
- **Calibration decides the longest prompt it serves.** Half the 64 calibration prompts
  are the data's own, half are packed from its examples up to `--cache-length` minus 128
  tokens for the reply; each is rendered once with the template the bundle carries, its
  text handed over as text parts the way LiteRT-LM hands it, and decoded for up to 128
  steps, stopping at a stop token. The report records how many steps the
  replies ran (`calibration.decode`), and when they fell short of 128 says that longer
  replies reach positions the calibration saw less often or not at all. The longest prompt
  must come within one prefill chunk (128 tokens) of that limit, or the run is refused.
  A bundle calibrated on short prompts answered two-chunk prompts
  and turned five-chunk ones into repetition; calibrated on prompts that long, the same
  model answered them, and the boundary sat at the longest calibration prompt. The report
  names that length (`longest_calibrated_tokens`); do not serve longer prompts. A training
  prompt longer than the limit is refused — raise `--cache-length` (a multiple of 128 from
  256 to 4096; only 1024 has run on a device, and any other carries a limitation).
- **How long a reply holds is per family, and 128 tokens is not it.** The 128 tokens the
  cache keeps free are a reservation. On an SM8750 NPU, Gemma 3 270M held to
  classification-length answers (about five tokens) and turned most 128-token replies into
  repetition; none of Qwen3-0.6B's replies of up to 128 tokens repeated itself;
  MiniCPM5-1B's 128-token replies found what float32's found but left its wording early,
  and one looped; the Qwen2.5 fine-tune was measured on its labels only. Each
  report carries its family's line
  ([MEASUREMENTS.md](MEASUREMENTS.md#llms-on-a-qualcomm-npu)).
- **A fix of the exporter's output:** the prefill graph never reads the last layer's KV
  cache, so the quantizer leaves those two inputs FLOAT32 where every other graph has
  INT16, and the bundle does not load (Qwen and MiniCPM; Gemma 3 loads anyway, for a
  reason not traced). litetune gives the two unused inputs their decode twins' type before
  packing, and refuses a compiled bundle whose KV inputs are not all INT16.
- **Linux x86-64 only**, with `libc++1`, `libatomic1` and `libvulkan1`; the first run builds the
  `npu-llm` environment (the export pins plus Qualcomm's SDK, which downloads QAIRT
  2.50.0.260828). On 32 vCPUs stages 1–3 took 4–8 min for a model whose calibration replies
  stop early and 28–69 min for one that thinks through all 128 calibration steps (MiniCPM5,
  Qwen3); each compile took 1–3 min.
- **What it checks:** each compiled file's prefill/decode graph has exactly the `prefill_128`
  and `decode` signatures and its aux graph the two mask signatures, each one `DISPATCH_OP`;
  both graphs carry the SoC's stamp, the file names its QAIRT build, and its metadata,
  tokenizer, chat template and stop tokens are the file's before the compile; every KV
  input is INT16 with one quantization across graphs. A compiled file that fails any of
  these, or cannot be read, fails the run.
- **What it cannot check:** what a device does with the file — LiteRT-LM's CPU and GPU
  cannot run its `DISPATCH_OP`s. `verify --backend npu` measures it on a phone (below). On a
  device, only SM8750 has run such bundles: one Galaxy S25 Ultra, bundles of all four
  families built by this path, and a banking77 fine-tune of each measured by `verify`
  ([MEASUREMENTS.md](MEASUREMENTS.md#llms-on-a-qualcomm-npu)). For SM8550, SM8650 and
  SM8850 the compiled files were only compared, in structure, with Google's gemma-3-270m-it
  NPU files; none has run, and each of those bundles says so in its report.

##### Measuring it on the phone: `verify --backend npu`

```
litetune verify --model ./out/npu-SM8750/model.litertlm --reference ./tuned/model \
  --data ./prepared/heldout.jsonl --scorer exact-text --backend npu
```

The phone, the runner build and the clean-up are those of
[the EmbeddingGemma 2 phone path](#on-a-qualcomm-phone-verify---backend-npu): a phone with
the file's SoC that `adb` reaches, the runner APK built from `runners/android`, a directory
of the run's own on the phone and nothing left there afterwards (what could not be removed
is a limitation of the run). The runner drives LiteRT-LM 0.18.0's Engine and Conversation C
API from the same `native-v0.18.0-h` archive; the float reference runs here, as it does for
`--backend cpu`, and both are scored the same way, with the same paired interval.

- **Every prompt, twice on the phone:** first rendered through the bundle's template and
  tokenized as prefill tokenizes it, for the rendering check, which compares those ids and
  the prefill count the runtime reports with the reference's on every prompt; then sent on
  a conversation of its own with `top_k` 1 and the decoding cap. With declarations the tool
  path runs both decoding modes, constrained decoding off and on, as on the CPU.
- **Proof it ran on the NPU:** the runner's logcat must show `prefill_128`, `decode` and
  both mask signatures each initialised with a QNN context, with the dispatch, QNN and the
  HTP Skel from the runner's own APK; otherwise the run is not scored.
- **Per row:** the manifest records milliseconds per prompt on the phone, from creating
  its conversation to closing it.
- **Refused before the phone is used:** a decision checkpoint (option scoring rewinds to
  the prompt, and the NPU executor rolls back one token only), rows with pictures,
  pre-rendered prompts and `--lora-file`. A prompt longer than the bundle's longest
  calibration prompt is a limitation of the run.
- **Measured:** banking77 fine-tunes of gemma-3-270m-it, Qwen3-0.6B, Qwen2.5-0.5B-Instruct
  and MiniCPM5-1B on one Galaxy S25 Ultra (SM8750), 600 held-out rows each
  ([MEASUREMENTS.md](MEASUREMENTS.md#verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05)).
  The tool path's two modes ran on that phone's NPU; no tool-calling model was measured
  there.

#### EmbeddingGemma 2 on NPUs

##### On a Qualcomm NPU: `convert litertlm --npu`

Google's NPU files of EmbeddingGemma 2 hold the text encoder compiled for one SoC, so
the graft has nothing to rewrite in them. `--npu` compiles the int8 graft's encoder
instead, once per SoC, and keeps everything else of the graft:

```
litetune convert litertlm --model ./tuned/model --output-dir ./out --weights int8 --npu SM8750
```

- **Writes** `out/int8/model.litertlm` (the CPU/GPU file, as without `--npu`) and
  `out/int8-npu-SM8750/model.litertlm` with its own `convert.json`, which names the
  file's sha256, the SoC it is stamped for, the QNN context, the QAIRT build and the
  graft it came from. `--npu` repeats; the SoCs are SM8550, SM8650, SM8750 and SM8850,
  the four Google publishes NPU files for. Publishing starts once every SoC has compiled.
  Each SoC's directory is then created new and written whole, model and report; a
  failure stops the SoCs after it, nothing written is removed, and the main
  `convert.json` says, from what is on disk, which SoCs were published and which
  directories were written in part.
- **int8 only.** The int4 encoder's int4 FULLY_CONNECTED ops stay on the CPU (194
  partitions per signature), and that file did not load on a phone's NPU.
- **Linux x86-64 only**, with the Debian packages `libc++1` and `libatomic1`. The first
  run builds the `npu-qualcomm` environment, which downloads Qualcomm's QAIRT
  2.50.0.260828 while it installs ai-edge-litert-sdk-qualcomm 2.3.0. A compile took
  215–321 s per SoC on 32 vCPUs.
- **What it checks:** every signature (128, 256, 512 and 1024 tokens, Google's four)
  compiled to one `DISPATCH_OP`, all of them over one QNN context no larger than twice
  the encoder's weight bytes, stamped for the SoC, its inputs and outputs unchanged; the
  file read back section by section. The size bound is evidence of weight sharing, not
  proof: the int8 graft's context was 1.24x its weights compiled with weight sharing and
  4.29x without.
- **What it cannot check here:** LiteRT-LM's CPU and GPU cannot run a `DISPATCH_OP`,
  so `verify` on this machine refuses such a file; `verify --backend npu` runs it on a
  phone with that SoC ([below](#on-a-qualcomm-phone-verify---backend-npu)),
  with flutter_edge_ai's LiteRT-LM build and the QAIRT 2.50 runtime; an older runtime
  was not tried.
- **Measured once:** an SM8750 file of the banking77 fine-tune ran on a Galaxy S25
  Ultra's NPU at a median of 9.6–10.3 ms per text over two runs, and its 10-shot centroid decider scored 0.9316
  against 0.9312 for the float32 reference ([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-on-a-qualcomm-npu)).
  No other SoC's file has run on a device.

##### On an Intel NPU: `convert litertlm --npu PTL|LNL` and `verify --backend npu`

`--npu` takes Intel's Panther Lake (`PTL`) and Lunar Lake (`LNL`) beside the Qualcomm
SoCs above. Both run on the Windows x86-64 machine you run litetune on: the compile on any
such machine, no NPU needed; the measurement on one with the NPU the file was compiled for:

```
litetune convert litertlm --model ./tuned/model --output-dir ./out --weights int8 --npu PTL
litetune verify --model ./out/int8-npu-PTL/model.litertlm --reference ./tuned/model \
  --data ./split/heldout.jsonl --backend npu --with-base
```

- **The machine:** Windows x86-64; Python 3.12 exactly for `convert litertlm`: its compile
  environment pins numpy 2.5.4, which has no wheel below 3.12, and its pack environment
  numpy 2.0.2, which has none from 3.13; network access to PyPI and OpenVINO's archive
  (`convert litertlm`) and to GitHub and Hugging Face (`verify`). Elsewhere both are refused. The run
  needs the NPU generation the file was compiled for, read from the NPU's PCI id, and
  refuses another. litetune started from a session over `ssh` reached the NPU on
  a Panther Lake and a Lunar Lake laptop
  ([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags)).
- **convert litertlm** writes `out/int8-npu-<SOC>/model.litertlm` with its own `convert.json`. It
  cuts the int8 graft's text encoder, rewrites every RMSNorm to scale its input by 1/16
  before squaring (the square overflowed float16 inside OpenVINO), compiles it with
  ai-edge-litert 2.3.0 and ai-edge-litert-sdk-intel 2.3.0 (OpenVINO 2026.3.1; weight
  sharing, `NPUW_ONLINE_PIPELINE=NONE`) in a stage environment of its own (`npu-intel`),
  and packs and reads back the file. The SDK's source distribution is pinned by sha256,
  every other package by version (checked again before the compile), the two NPU compiler
  DLLs the SDK fetches by sha256. Checked: every signature one `DISPATCH_OP`, stamped
  `IntelOpenVINO/<SOC>`, inputs and outputs unchanged. int8 only. The local half (the
  cut, the RMSNorm rewrite, the pack) is tested on a synthetic file by
  `tests/test_npu_intel_export_env.py`, a local check: CI does not provision the
  environment it needs and skips it. For a checkpoint tuned on
  images, `PTL` splices the compiled text encoder into Google's
  `embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm`; Google publishes no Lunar Lake
  file, so `LNL` compiles the vision encoder too and packs both with the CPU file's other
  sections.
- **verify --backend npu** downloads flutter_edge_ai's `native-v0.18.0-h` Windows
  libraries once into `~/.cache/litetune/intel-native` (under `XDG_CACHE_HOME` when set),
  each file held to a pinned sha256 on every run, and embeds every input through
  LiteRT-LM's C API (`LiteRtLm.dll`) on the NPU, in a process of its own; the decider, the
  gate and the report are the CPU path's. It fails the run unless the runtime's log shows
  NPU dispatch for every signature the run uses, the libraries were loaded from that
  directory with their pinned bytes, and the first input embedded twice gave the same
  vector. With `--with-base`, Google's Intel file for the SoC is downloaded and run the
  same way (PTL only).
- **Measured once**, by an earlier version of these commands that reached the machine over
  `ssh`, on a Core Ultra X7 358H: the beans image
  checkpoint's PTL file scored 0.9347 on the 10-shot decider against 0.9287 for the float32
  reference and 0.8273 for Google's PTL file, 52.3 ms per picture; at 300 held-out pictures
  the gate was inconclusive. No LNL image file has been converted or run by litetune.

##### On a Qualcomm phone: `verify --backend npu`

A file `convert litertlm --npu SM8550|SM8650|SM8750|SM8850` wrote, text or pictures, is measured on
an Android phone with that SoC that `adb` reaches from the machine you run litetune on:

```
litetune verify --model ./out/int8-npu-SM8750/model.litertlm --reference ./tuned/model \
  --data ./split/heldout.jsonl --backend npu --with-base
```

- **What you need here:** an Android SDK (`ANDROID_HOME`, or where Android Studio puts
  it) and a JDK 17 to 24 (`JAVA_HOME`; on macOS Android Studio's own runtime and
  Homebrew's `openjdk@21` and `@17` are also looked for), to build the runner; `adb`, on
  PATH or in the SDK's `platform-tools`; network to GitHub, Maven Central, Google's Maven
  repository and Gradle's servers for the first build.
- **The phone:** arm64, Android 12 (API 31) or later, with USB debugging on, its
  `ro.soc.model` the file's SoC (another is refused before anything is installed). litetune
  uses the device `ANDROID_SERIAL` names whenever it is set (a forwarded `host:port` serial
  works the same way), else the one device `adb devices` lists as ready; none, or several
  without `ANDROID_SERIAL`, is refused with what `adb devices` listed. litetune only uses
  a phone `adb` already reaches; it never reserves one.
- **The runner** is an instrumentation APK built from `runners/android` in litetune's
  package with Gradle 8.14.3: LiteRT-LM's EmbeddingEngine C API from flutter_edge_ai's
  `native-v0.18.0-h` Android archive (`libLiteRtLm.so`, `libLiteRtDispatch_Qualcomm.so`)
  through a JNI shim, and Qualcomm's QNN runtime 2.50.0 from Maven Central. The archive,
  its three libraries, the QNN runtime and Gradle are each held to a pinned sha256 before
  the build. It is a port of the harnesses the phone measurements above ran, with their
  calls and settings. The APKs are kept in `~/.cache/litetune/android-runner` (under
  `XDG_CACHE_HOME` when set), keyed by the runner's source and every pin, and built
  again only when one of them changes. A build on an Apple M5 Pro took 46 s, the three
  downloads included, with Gradle's own cache already holding the Android plugin.
- **On the phone**, litetune takes a lock (`/data/local/tmp/litetune-verify.lock`) and
  refuses a phone another verify holds, saying how to remove a lock a stopped run left;
  refuses, without touching them, runner packages that are already installed, and says
  how to uninstall them; installs both APKs, never over an installed one; after an
  install that failed or lost its answer, uninstalls a runner package it finds there all
  the same, since only this run can have put it there, and reports it; pushes the file, a spec and the inputs to a
  directory of the run's own, `/data/local/tmp/litetune-verify-<run id>`, and reads each
  back by size and sha256; runs `am instrument` once per file, the candidate first;
  pulls each run's `vectors.bin` and `run.json`; then uninstalls the packages it
  installed, removes its own directory and releases the lock. Whatever adb says on a
  failure, a timeout included, is kept in the report; a cleanup that did not finish is
  a limitation.
- **What it checks:** the decider, the gate and the report are the CPU path's. A run
  counts only when the runner's own logcat lines (its process id) show, for every
  signature the run uses -- the four text encoder signatures, and `vision_<tokens>` for
  pictures -- the dispatch initialising it followed by a QNN context, the Qualcomm
  dispatch loaded from the APK, QNN loaded and a DSP session opened, as every NPU run of
  the measurements logged them; when the runner says it read this run's spec, byte for
  byte, so a run never takes another's output; when the libraries mapped into the
  runner's process are the APK's, byte for byte; when the model it read has the sha256
  that was pushed; when the engine's own vectors were unit length (within 1e-4; the
  phone runs measured by hand were all within 1.1e-6), since the runner normalises
  again before it writes them; and when its first input, embedded twice, gave the same
  vector both times. The HTP Skel runs on the DSP, which no process map shows. FastRPC
  logs two lines for it in the runner's process, the file it read for the DSP and the
  module the DSP opened (both were there in every measured run); a Skel named in either
  must be the SoC's (`libQnnHtpV79Skel.so` for SM8750), from the APK's directory, with
  the APK's bytes, or the run fails. It is held only when both lines are there; with one
  or neither, the report says that only the libraries in the runner's own process were
  held. With `--with-base`,
  Google's Qualcomm file for the SoC is downloaded here, held to its pinned sha256,
  pushed and run the same way.
- **Measured once,** on 2026-11-12, with the runner as it was before the lock, the
  spec digest, the Skel check and the raw-norm check were added: a Galaxy S25 Ultra
  (SM-S938U1, SM8750, Android API 35) reached through `adb`, a picture checkpoint with
  three options at 70 vision tokens, 2,157 training and 3,386 held-out pictures,
  `--with-base`. The runner's logcat showed a QNN context for `encoder_1x128`, `_256`,
  `_512`, `_1024` and `vision_70`, for both files. The 10-shot decider scored 0.8679
  against 0.8719 for the float32 reference; the five draws' costs, +0.0021 to +0.0059,
  each ±0.0067 to ±0.0071, straddle the 0.01 threshold, so the gate was inconclusive.
  Over Google's SM8750 text-vision file the candidate gained +0.3592
  on the 10-shot decider (mean of five draws) and +0.2250 ±0.0187 on the centroid of
  every training row. A median of 74.5 ms per picture, Google's file 71.6 ms.

### Gemma 4 towers: drop them, or take them from another bundle

Google's Gemma 4 E2B CPU/GPU bundle carries its vision and audio towers as six
sections of their own. An application that only sends text can ship without
them:

```bash
litetune towers --model gemma-4-E2B-it.litertlm --drop vision --drop audio \
                --output gemma-4-E2B-it-text.litertlm
```

A section belongs to a tower by its `section_type` (a TFLite graph or its
weights) together with a `model_type` litetune assigns to that tower, from the
names litert-lm-builder 0.20.0's `get_all_tflite_model_types()` lists (the same as 0.19.1's); every other section is kept. The new file is read back before it
is written to `--output`: every section, the metadata included, byte for byte
against the section it came from. A file its own header does not fit -- cut
short, or naming sections outside it or overlapping -- what the builder cannot
write back (a section `unpack` leaves out, such as TTS or ASR metadata, or a
model type it does not know), a tower the bundle does not carry and an existing
output are refused. The work directory beside `--output` needs about the
bundle's size plus the result's.

On Google's bundle the six tower sections are 332,387,932 of 2,588,147,712
bytes. The bundle `litetune towers --drop vision --drop audio` wrote from it
answered eight greedy prompts on litert-lm 0.18.0's CPU backend exactly as the
full bundle did, at a peak RSS within 1 MB of it, and every image or audio input
to it through the Python API raised an error rather than producing text; opened
with a vision backend, its engine is not created at all
([MEASUREMENTS.md](MEASUREMENTS.md#gemma-4-e2b-without-its-towers)). What your
model answers is `verify`'s to say.

The other way round, towers from one bundle into another — Google's E2B towers
into a text-only build compiled for a Qualcomm NPU:

```bash
litetune towers --model gemma-4-E2B-it-npu.litertlm --add vision --add audio \
                --from gemma-4-E2B-it.litertlm --metadata-from-donor \
                --output gemma-4-E2B-it-npu-towers.litertlm
```

The bundle's own sections stay byte for byte. The donor must carry each whole
tower, and each adapter it gives must write as many values per token as the
bundle's embedder, as the graphs' signatures say: LiteRT-LM copies the one into
the other without comparing them. The metadata kept must be Gemma 4's and name,
as a string, the token each added tower's input starts with, and every
`token_str` and token id it names must be the same piece, of the same type, at
the same id in both tokenizers. `--metadata-from-donor` replaces the bundle's
whole LlmMetadata with the donor's -- its prompt template, its stop tokens, its
model type, which selects the runtime's model-specific code paths, and every
other field the two differ in, each the builder's text form shows listed in the
report as old → new. It is
refused when the two differ in `max_num_tokens` or `kv_cache_init_value`, which
LiteRT-LM's NPU executor reads, or in the settings of a tower the bundle keeps,
and required when the bundle's own metadata is not Gemma 4's or names no such
token, as the text-only build's did not. Without it, the bundle's settings for
the added towers must equal the donor's. With `--add` the work directory needs
the donor's size on top. This is not an operation LiteRT-LM offers; it was
measured on one SM8850 phone, through flutter_gemma's LiteRT-LM 0.18.0 C API and
Qualcomm dispatch with QNN 2.51.0 (not the `litertlm-android` AAR's `Backend.NPU`,
which was not tried), where what this command wrote answered an image and an
audio turn and its text answers did not change; a turn carrying both was
answered for the image alone, as Google's own bundles answer it through the same
runtime ([MEASUREMENTS.md](MEASUREMENTS.md#towers-grafted-into-an-sm8850-npu-bundle)).

## What it knows that a shell script does not

Each of these was paid for once, by an artifact that looked fine and was not.

**Export flags keyed on model identity.** They are in no documentation, and
`config.json` does not contain enough to derive them:

| family | flags litetune adds |
|---|---|
| `functiongemma` | `--litert_lm_model_type_override=function_gemma`, `--jinja_chat_template_override=<litetune's own template>` |
| `gemma-3-text` (Gemma 3 270M and 1B) | `--litert_lm_model_type_override=gemma3` |
| `gemma-4-e2b` | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm` |
| `gemma-4-e4b` | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E4B-it-litert-lm` |
| `qwen-3` (Qwen3 0.6B and 1.7B) | `--jinja_chat_template_override=<LiteRT-LM's canonical chat template if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `qwen-2.5` (Qwen2.5 0.5B and 1.5B Instruct) | `--jinja_chat_template_override=<the checkpoint's own chat template behind litetune's text-parts block>` |
| `qwen-3.5` | `--jinja_chat_template_override=<LiteRT-LM's Qwen 3.5 template with four edits if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `minicpm5` (MiniCPM5 1B) | `--jinja_chat_template_override=<LiteRT-LM's MiniCPM5 template with one edit if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `granite-4.1` (granite-4.1 3B) | `--jinja_chat_template_override=<the checkpoint's own chat template behind litetune's text-parts block>` |

**A LoRA scope keyed on model identity.** On a multimodal checkpoint the
vision and audio towers use the same projection names as the text layers, so
`--method lora` scoped by name alone reaches all three, and peft refuses the
tower ones rather than adapting them -- transformers wraps those in
`Gemma4ClippableLinear` and peft dispatches on a bare `nn.Linear` -- so such a
run stops before its first step. For the Gemma 4
families litetune restricts the run to modules under `language_model` and
hands peft a regex rather than a name list, because peft matches a plain
`target_modules` list by name suffix and a suffix cannot say "only under this
container". `tune` reports it on the run, in plain output as well as
`--json`, and `convert litertlm --json` and every verify manifest carry it under
`model_rules.rules.lora_container` in convert's output and
`model_rules.lora_container` in a verify manifest, which nest it differently.
What
the projection set is worth was measured once: the seven names litetune uses
against the two peft's own Gemma 4 default would have chosen, 24 points apart
on banking77, in [MEASUREMENTS.md](MEASUREMENTS.md).

Without the first, FunctionGemma exports as a generic model — its `config.json`
says `gemma3_text`, which the exporter does not recognise, so it falls through a
silent catch-all. The runtime then builds no tool-call channel at all. An app
that parses the response text sees nothing wrong; an app that passes tools
natively receives no calls. The export succeeds, the file is the right size,
every liveness check is green.

**A trained checkpoint is told what it came from.** `tune` writes
`litetune.json` beside the model, and `convert litertlm` reads it (`convert onnx` reads it
too, for the model it came from and its prompt mode). This is not
bookkeeping: the per-family export flags key on the model's *name*, a directory
has none, and `transformers` 5.x deletes `_name_or_path` from `config.json` on
save — so without it a checkpoint this tool produced would export with none of
the flags its family requires, successfully and silently. `config.json` cannot
stand in: FunctionGemma and Gemma 3 270M/1B all declare `model_type:
gemma3_text` and need different values. A checkpoint from elsewhere says so with
`--base-model` or `--train-metrics`; one that says nothing is refused rather than
guessed at, because guessing wrong ships a bundle with no tool-call channel that
passes every check.

**The prompt template has to be one the device can execute.** FunctionGemma's
own template uses `macro` and `dictsort`; LiteRT-LM renders with MiniJinja,
which supports neither. A bundle carrying it exports cleanly, is the right size,
passes every liveness check, and still answers a plain text prompt — then
fails the native tool-call path, where LiteRT-LM routes the call through the
chat template, with `litert_lm_conversation_send_message_stream failed`, which
is the whole error the Python binding raises. The split is in the runtime, so
every consumer that hands it tools sees it, whatever it is written in. litetune
ships a template the runtime can run and passes it on export. Measured on the
same checkpoint: with the override the runtime answers
`[tool_call] set_alarm{hour:7}`; without it, `INTERNAL: Failed to apply
template`.

**From LiteRT-LM 0.18.0 a template is handed a list of parts.** The runtime gives
the bundle's template each message's content as `[{"type": "text", "text": ...}]`
where 0.17.1 gave it the string, and a template written for a string may print the
list, drop the user's text or fail: measured on 2026-10-08, a Qwen3 0.6B bundle
rendered `<|im_start|>user\n<|im_end|>` with no error and every send to a Qwen2.5
0.5B Instruct bundle failed. For a checkpoint either rule claims -- a name that
contains Qwen3-0.6B or Qwen3-1.7B, Base included, or ends in Qwen2.5-0.5B-Instruct or
Qwen2.5-1.5B-Instruct, under any
organisation, a local snapshot of either and what `tune` made from either, but not
a Hub repack named for its format, such as `-FP8`, `-GGUF` or `-bnb-4bit`, nor a
local checkpoint whose `config.json` has a `quantization_config` -- `convert litertlm`
reads the checkpoint's own chat template the way the exporter reads it, through
`transformers.AutoTokenizer` in the export environment and, when the tokenizer has
none, the checkpoint's `chat_template.json`. It writes that template unchanged behind
a block that turns a list of text parts back into the string, to
`_litetune-chat-template-<digest>.jinja` in the output directory, hands that file to
every recipe, and reads each bundle's template back: a bundle that does not carry
exactly that text is a failed recipe. `convert litertlm` then tries to rename it to
`model.litertlm.refused`, so that nothing takes it for one that passed, and the result
names the path the bundle ends up at, which is the original one if the rename fails.
A bundle whose header cannot be read, or whose header or sections run past the end
of the file, fails the same way for every family. A tokenizer with several named
templates gets its `default` composed; the exporter left alone never selects
`default`: it unpacks the dict -- that is, its keys -- into three values
(`litert_lm_builder.py:320`), which raises unless there are exactly three templates
and otherwise takes their names for prompt parts. `convert litertlm` refuses, and exports
nothing, for a checkpoint with no template, one that is only whitespace, one with a
carriage return (the exporter reads the file in text mode, which would turn it into
a newline), and one the block is not for: before any export it renders single-turn
prompts -- with and without a system message, in one part and two, with
`enable_thinking` undefined, true and false, with no tools and with one -- as strings
through the template alone with transformers, as training did, and as parts through the
block with the export environment's Jinja2 configured as LiteRT-LM's MiniJinja, and each
pair must print the same; a template using what that renderer does not vouch for is not
checked, and nothing is exported. Neither renderer is LiteRT-LM; `verify`'s rendering
check is what checks the runtime. For Qwen3 0.6B and 1.7B the bundle carries LiteRT-LM v0.18.0's
own Qwen 3 template instead, because Qwen3's template breaks a LiteRT-LM conversation at
its second message -- when that template prints those prompts as the checkpoint's own does,
and either the `litetune.json` beside the checkpoint records that `tune` trained it
`runtime_rendered` without declarations, or there is no `litetune.json` at all and the
checkpoint's template is `Qwen/Qwen3-0.6B`'s own, byte for byte, as when the base model
is converted as published (a `litetune.json` that is there and cannot be read keeps the
checkpoint's own template). Every bundle's template, of any family, is checked
after export to hold a LiteRT-LM conversation past its first message in those contexts,
and a bundle that does not, or could not be checked, says so in `convert litertlm`'s report. A template you pass yourself with
`--flag=--jinja_chat_template_override=<file>` is used as given, with no block, so
on LiteRT-LM 0.18.0 it has to read a list of parts itself, and `convert litertlm` says so in
a note. A metadata override (`--litert_lm_llm_metadata_override`) is refused for
these checkpoints, with your template or litetune's: the exporter puts it in place of
the metadata it builds, which is the only way a template reaches the bundle. A tool
response LiteRT-LM sends as a `tool_response` part stays a list, as on 0.17.1, and
neither Qwen3-0.6B's nor Qwen2.5-0.5B-Instruct's template reads it as text, so tool
use with these bundles is not covered.

**Exporter flags are read once, as the exporter reads them.** `litert-torch export_hf`
parses its command line with Fire, and `convert litertlm` parses every `--flag=` the same way
before deciding anything: `-` and `_` in a name are one, `--name` alone is True and
`--no<name>` alone is `<name>=False`, a value is the Python literal Fire makes of it
(`None`, `0`, `''`, a quoted string), and of a repeated name the last wins. The
exporter is then handed one argument per name, the one in effect, so what `convert litertlm`
reports is what the exporter acts on. Refused, each with what to pass instead: an
argument Fire would take as positional (no leading hyphen and letter), a bare `--`,
a value in the next argument (give it in the same one, `--flag=--name=value`), and
`--model`, `--output_dir` or `--quantization_recipe`, which `convert litertlm` passes from its
own `--model`, `--output-dir` and `--recipe`.

**A bundle of a checkpoint these two rules claim needs converting again**, unless it
was converted with a template of your own, when:

- litetune 0.3.0 or earlier converted it: it carries the checkpoint's template
  alone;
- litetune 0.4.0 converted it under a name 0.4.0 did not claim: 0.4.0 claimed only
  `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-0.6B-Base` and `Qwen/Qwen2.5-0.5B-Instruct` -- as
  Hub ids, local snapshots, paths ending in one of those names and what `tune` made
  from them -- so another organisation's copy, or a fine-tune under its own name,
  carries its template alone too;
- litetune 0.5.1 or earlier converted a Qwen3-1.7B or Qwen2.5-1.5B-Instruct
  checkpoint: no release up to 0.5.1 claimed those names.

`verify` refuses a bundle of any of these kinds at its rendering check and names this as a
possible cause.

A bundle litetune 0.4.0 converted from a checkpoint it claimed carries the template
of `Qwen/Qwen3-0.6B` at `c1899de` or `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576` behind
the block, whatever the checkpoint's own was. For those two checkpoints and what
`tune` made from them that is their own template, and converting again gives the
same bundle but for Jinja comments (MEASUREMENTS.md, the 0.18.0 section).
Qwen3-0.6B-Base and its fine-tunes got Qwen3-0.6B's: rendered by transformers'
Jinja2 on 2026-10-12, Qwen3-0.6B-Base's template at `da87bfb` and Qwen3-0.6B's at
`c1899de` print the same prompt for one user turn and for a two-turn text
conversation, and differ only where a message carries a tool response, reasoning
content or content that is not a string. Other revisions of either repository were
not compared.

Any other family's template is not rewritten: `convert litertlm` says so in its note on a
checkpoint it has no rules for, and `verify`'s rendering check is what shows whether
it reads a list.

**The terminator comes from the chat template, not from `eos_token_id`.** They
are not always the same token, and a model trained to emit the wrong one never
closes its turn — on a device it emits call after call, and a consumer that
delimits the reply by the turn marker cannot find the end of one.

**The adapter is saved before the merge.** A merged checkpoint cannot be
un-merged, so the rank-16 delta is the only form you can re-apply to a different
base, inspect, or ship on its own.

**`tokenizer.model` is carried back.** `transformers` 5.x stopped writing it and
the tokenizer classes stopped exposing `vocab_file`, so the exporter's
SentencePiece branch never fires and the bundle silently gets an HF tokenizer
section — losing FST-constrained decoding, which is SentencePiece-only. `tune`
copies the file back and records in `metrics.json` whether it managed to.

**`metrics.json` records which device trained the checkpoint.** `tune`
resolves the device once, before training starts, and writes it to `device` as
`"cuda"`, `"mps"` or `"cpu"` — the field is absent only in a `metrics.json`
written by a version of litetune that predates it, never a guessed value. It is
the durable answer to where a given checkpoint was trained. Beside it,
`device_probe` says who chose the device (the probe, or `LITETUNE_DEVICE`) and
what torch reported, `host` names the operating system, its version, the
machine and, on macOS, the chip, `dtype_source` says whether the dtype was
declared or the default for that device. `batch_size`, `micro_batch_size`,
`micro_batch_size_source` and `gradient_accumulation_steps` record the
effective optimiser batch and how its forwards were split. `mps_environment`
holds the three MPS variables as the training script read them. `mps_memory`,
`pad_to_multiple_of` and `mps_memory_sampled_max` are null off `mps`. On `mps`,
`mps_memory` records who set the limit, litetune's computed budget beside the
limits in force, the recommended working set, both watermark ratios and who
set them, the memory reading and swap use at the start;
`mps_memory_sampled_max` is the largest of torch's
`current_allocated_memory()` and `driver_allocated_memory()` over samples taken
after each forward pass, backward pass and optimiser step — the largest value
at those points, not a peak — and a script that did not see the variables
litetune sent is a limitation. The reference side records the same probe,
host and memory policy in the verify manifest's reference engine, with the
counters sampled after each generate call.

**Minimum `transformers` per family.** Gemma 4 and Qwen3.5 fail at tokenizer
load on every 4.x release, and Gemma 4 needs 5.5.0 for `AutoConfig` to recognise
the architecture. litetune refuses with the version rather than letting you find
out from an `AttributeError`.

**One environment per stage.** The training stack and the export toolchain pin
incompatible dependencies and cannot share an interpreter.

---

## Limitations

### Known to be broken

- **FunctionGemma does not always stop on the device.** 8 of 640 responses ran to
  the token limit — two carried 350 and 351 identical calls — and 13.4% carried
  more than one call, against 5% on the cloud CPU. The bundle names
  `<end_of_turn>` and `<start_function_response>` as stop tokens, so whatever
  stops the float path is not stopping this one. Not diagnosed.
- **Peak memory is not bounded.** A training run on 8,693 examples was
  OOM-killed at 32 GiB more than once. There is no preflight check; a death with
  no Python traceback is probably this.
- **A Gemma 3 270M NPU bundle needs `cache_length` ≤ 896 at `prefill_128` on
  SM8750 and SM8850; above that it keeps only the first prefill chunk.**
  Google's published 270M
  and 1B `sm8750` bundles on a Galaxy S25, its 270M `sm8850` bundle on a
  Galaxy S26 and every litetune build at `cache_length` 1024 lose everything
  after the first 128-token chunk: a 245-token prompt with the question at the
  end is answered as if the question were not there, and a tool prompt is
  garbage — reported and bisected from this project as
  [LiteRT-LM#3508](https://github.com/google-ai-edge/LiteRT-LM/issues/3508).
  On SM8750 the loss tracks the compiled prefill graph's attention mask
  crossing about 1.0 MiB — `128 × (cache_length + 128) × 4 B × 2` for a
  `prefill_128` export, the size defect in
  [litert-torch#1184](https://github.com/google-ai-edge/litert-torch/issues/1184).
  Every bundle that failed in the issue is above that line; the one published
  bundle that works on SM8850 (1B, 1.375 MiB) is above it too, so the rule is
  a measured boundary for the 270M graphs on both SoCs, not yet a traced
  cause. **The boundary is per model, not a number to carry across.** Reading
  the SRQ graphs, the operand of the failing add is the int16 mask tiled over
  the query heads inside the compiled prefill graph —
  `2 B × num_attention_heads × prefill × (cache_length + prefill)` — which for
  Gemma 3's four heads is the same number as the count above over the bundle's
  two fp32 mask inputs, and for a sixteen-head model is not: Qwen3-0.6B is
  4.0 MiB at `cache_length` 896, still above the line
  ([LiteRT-LM#3508, 2026-09-11](https://github.com/google-ai-edge/LiteRT-LM/issues/3508)).
  At 896 the mask is exactly 1.0 MiB and all five chunks of a tool
  prompt survive; 768, further below the line, keeps the context too (checked
  on two-chunk prompts). So the FunctionGemma NPU bundle is
  `prefill_lengths = [128]`, `cache_length` 896: about 640 tokens of
  declarations plus request, and about 250 for the reply.
  That boundary is the earlier toolchain's (LiteRT-LM 0.16 runtime, QAIRT 2.47).
  On the one `convert litertlm --npu` uses (litert-torch-nightly 0.10.0.dev20260926, QAIRT
  2.50, a LiteRT-LM 0.18 runtime) a Gemma 3 270M bundle at `cache_length` 1024 kept
  two-chunk prompts on an SM8750 phone, and five-chunk prompts once it was calibrated
  on prompts that long ([MEASUREMENTS.md](MEASUREMENTS.md#llms-on-a-qualcomm-npu)).
- **A Qualcomm NPU bundle loads only in an app whose QAIRT is at least as new
  as the compiler's.** The public `ai-edge-litert-sdk-qualcomm` 2.2.0 writes
  QAIRT 2.47 context binaries. An app whose QNN libraries are QAIRT 2.44
  (what the `flutter_gemma` example app loaded on 2026-09-07) fails with
  `Failed to create engine`; the logcat line is `Context binary (2.47.0) is
  newer than the current SDK (2.44.0)`. The `native-v0.16.0` runtime tarball
  from the same project carries 2.47 and loads Google's 2.44-built bundles as
  well as ours; it is the runtime behind the S25 numbers in this file. On
  LiteRT-LM 0.18.0 through `native-v0.18.0-a`'s dispatch, a 2.47 context binary
  was not enough: QAIRT 2.47 libraries created no engine on an SM8850 phone, and
  QNN 2.51.0's did (MEASUREMENTS.md, *Towers grafted into an SM8850 NPU bundle*).
  The Maven `litertlm-android` 0.16.1 AAR cannot reach the
  Qualcomm NPU with any public dispatch library
  ([LiteRT#6889](https://github.com/google-ai-edge/LiteRT/issues/6889)).
- **An Intel NPU keeps only the first prefill chunk, and not for the Qualcomm
  reason.** The `dynamic_wi8_afp32` graph of the same export (the OpenVINO
  compiler rejects the static-int8 stage that follows it), compiled for Lunar
  Lake with `ai-edge-litert-sdk-intel` 2.2.0 and run on a Core Ultra 7 258V
  through the LiteRT-LM C API, answers single-chunk prompts 20/20 and loses
  every multi-chunk prompt regardless of `cache_length` — byte-identical
  output at 896 and 1024. So the mask-size rule is Qualcomm's alone; Intel's
  cause is not found. As of 2026-09-08 there was no Google Gemma 3 Intel
  bundle to compare against.
- **Gemma 4 cannot be built for an NPU with the public exporter.** On the
  transformers this tool pins (5.16.1; ≥ 5.14 removes `global_head_dim`) the
  split-cache NPU export in litert-torch-nightly 0.10.0.dev20260826 fails
  before the graph, and a bundle built on transformers 5.13.1 loads on the
  Snapdragon 8 Elite and returns garbage: Google's published Qualcomm Gemma 4
  bundle carries a per-layer-embedder layout the public exporter does not
  produce, and the runtime's NPU path expects that layout. The regular
  CPU/GPU export of Gemma 4 completes on the same pin, and a CPU one now has a
  conversion-cost figure — see [MEASUREMENTS.md](MEASUREMENTS.md).

### Limits on the numbers

- **Some of them are litert-lm 0.16.1's.** The four banking77 eight-bit pairs,
  the four-bit recipes on the same four checkpoints, the tuned Gemma 4 E2B's
  eight-bit pair and FunctionGemma's tool path were re-measured on 0.17.1,
  which 0.2.0 – 0.3.0 pin, and again on 0.18.0; among what was not are the
  headline FunctionGemma runs,
  the conversions of Gemma 4's base weights, the runs on untuned bases and the
  phone runs.
  [MEASUREMENTS.md](MEASUREMENTS.md#which-runtime-a-number-was-taken-on) says
  which is which. The first results tables, FunctionGemma on
  `google/mobile-actions` and Gemma 3 270M and Qwen3-0.6B on banking77, are
  0.16.1 numbers, with their intervals, in
  [The headline numbers](MEASUREMENTS.md#the-headline-numbers),
  [A second family](MEASUREMENTS.md#a-second-family-and-the-second-scorer) and
  [A fourth family](MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma).
- **Measured on twelve language models, all twelve fine-tuned here.**
  `google/functiongemma-270m-it` with the tool-call scorer, and
  `google/gemma-3-270m-it`, `google/gemma-3-1b-it`, `Qwen/Qwen3-0.6B`,
  `Qwen/Qwen3-1.7B`, `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`,
  `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `openbmb/MiniCPM5-1B`,
  `ibm-granite/granite-4.1-3b` and `google/gemma-4-E2B-it` with `exact-text`, each with a conversion
  cost against its own float twin. Only FunctionGemma also has a training gain:
  no banking77 run has an untuned base figure to subtract — Gemma 3 270M's base
  was run and refused to score, the 1B's and Qwen2.5 0.5B's scored 0.0000 on
  both sides, Qwen3 0.6B's never reached the base step at all, the Qwen3 1.7B
  and Qwen2.5 1.5B runs did not score one, nor did the Qwen3.5, MiniCPM5 and
  granite runs, and Gemma 4's tuned run records no
  base figure either — and every one of those manifests
  records the gain as unavailable. `gemma-4-E2B-it` carries a second,
  earlier run as well: two conversions of its untouched base weights against
  the float reference, on prompts that list all 77 labels rather than the
  prompts the tuned runs use, so that figure is not comparable with the eleven
  above it. Every headline candidate was evaluated on LiteRT-LM's CPU backend,
  and two Qwen3 artifacts also on a phone's CPU and GPU. EmbeddingGemma 2, an
  embedding model, is measured in sections of its own.
  A Gemma 4 without its variant
  is still refused unless you supply the template override yourself.
- **The turn-terminator vocabulary is a static list.** `exact-text` scoring and
  the liveness checks both trim against a fixed set of strings, recorded
  verbatim at `harness.terminators` in every verify manifest. A family whose
  chat template closes a turn with a marker outside that list would otherwise
  have its reference score at zero, which is a fact about the vocabulary
  rather than the model — so `verify` stops before scoring either side and
  reports a harness failure instead of a conversion cost. That is the safe
  direction, not a fix: the run still cannot be measured until the vocabulary
  knows the marker. Gemma 4 is the case that proved it — it closes a turn with
  `<turn|>`, all 600 reference generations ended there, and the comparison was
  refused until the vocabulary learned the marker. Resolving it from the bundle contract instead of
  hardcoding is a follow-up. To find your own
  model's marker before then, `tune` records it at `turn_terminator.text` in
  `metrics.json` and `bundle` carries it into `contract.json`'s `stop_tokens`.

- **In `runtime_rendered`, `verify` refuses to compare two sides that were shown
  different prompts.** Before generating anything it renders every held-out
  prompt through the runtime's own conversation path and through the
  reference's chat template, and compares the token ids; on the first 8, or on
  all of them if the split is shorter, it also compares the prefill count the
  runtime reports when the prompt is actually sent. Any difference is a harness failure (exit 4) with the prompt, both
  counts and the first differing position at `harness.rendering_check`, not a
  conversion cost. On every tuned export of both families all 600 banking77
  prompts matched, and on the `gemma-3-270m-it` base export too; a rendering that adds
  an empty `<think></think>` is refused on every prompt, which is constructed
  in the tests rather than seen in a run. Reasoning is removed from both sides before scoring,
  through the last `[/thought]` or `</think>`, and counted per side at
  `measurements.<side>.reasoning_removed`, including generations that never
  closed it.
- **The candidate runs on CPU unless you pass `--backend gpu`; the reference
  resolves its own device, and your users run on a phone.** On one Snapdragon
  Galaxy S24 (`SC-51E`), the `dynamic_wi8_afp32` bundle on the device's CPU
  scored 0.8703 ±0.026 on the 640 held-out rows against 0.8906 for the cloud
  CPU run that produced it (run A in [MEASUREMENTS.md](MEASUREMENTS.md); runs
  B and C scored 0.9016 and 0.8969, both just outside that interval). So the
  reference number predicted the phone to within about 0.03. One device, one
  recipe, and not re-measured since the runtime moved to 0.17.1.
- **On a GPU box or a Mac on `mps`, the reference and the candidate can run
  on different hardware, and it is recorded rather than refused.** The
  candidate runs on the `litert-lm` backend `--backend` names, `cpu` by
  default, and the reference resolves its own device; where the reference
  lands on `cuda` or `mps`, the two sides differ in hardware as well as in
  conversion. `harness.device_mismatch` in the manifest names both devices and
  both engines, and the same text is carried into the run's limitations, so
  the conversion-cost number does not silently carry a hardware difference
  too. To put the reference on the CPU beside a CPU candidate, set
  `LITETUNE_DEVICE=cpu`.
- **The GPU number is 20 rows.** Same device, same bundle, GPU backend: 20/20
  tool names and 15/20 exact (CPU: 20/20, 14/20) at 1.8× the CPU speed — with
  `prefer_activation_type = fp32` in the bundle. Without it the GPU text
  executor computes in F16 and returns `<pad>` floods and invented tool names
  (3/20), while the engine reports success. `convert litertlm` writes that key into
  every bundle it produces that does not already declare one; `--json` records
  what each carries as `exports[].gpu_activation`, and a bundle that could not
  be repacked is named in the limitations: an app that loads it without an
  activation override gets the F16 default. litetune cannot drive a phone GPU
  from a laptop, so a device run is a separate job.
- **`verify --backend gpu` asks for this machine's GPU, with fp32 passed by
  litetune, and calls a run measured there only when the platform's reading
  shows it.** The activation type is passed on every GPU run of a text,
  tool or decision bundle (an EmbeddingGemma 2 file's engine takes none), so a
  bundle
  without the key is measured rather than flooding — upstream calls the
  option experimental. On an M4 Pro's GPU with litert-lm 0.16.1, the
  FunctionGemma bundles above, 40 held-out rows through the tool path with
  grammar off: a bundle without the key answered identically to one with it
  on all 40 rows, and the same bundle with the override withheld flooded
  `<pad>` on all 40. Because that number is for the bundle *plus* the
  override, `verify` reads the bundle's own key and says so in the manifest
  when it is not `fp32`. GPU and CPU still do not agree row for row: the
  function name matched on all 40, the whole first call on 29, and every
  difference was a free-form date. litert-lm reports no device back, so
  litetune reads it from elsewhere. On macOS it asks the kernel: a GPU
  engine's process owns a GPU user client, and the run is recorded as measured
  on the GPU only when that client's GPU time grew while it generated —
  measured on the same M4 Pro, where a CPU engine owned none. On Windows it
  reads the process's own GPU engine counters
  (`Win32_PerfRawData_GPUPerformanceCounters_GPUEngine`) at the same two
  points, on the adapter the runtime named only: the driver script maps that
  name to its LUID through DXGI's adapter list, and only counters present at
  both readings count. On the Panther Lake machine the process held counters
  on the Intel Arc B390 and on the Microsoft Basic Render Driver; a GPU
  engine's process had them from construction and the Arc's running time grew
  with work, and a CPU engine's process had none. Without an adapter line, or
  when DXGI lists no hardware adapter of that name, or two (identical cards a
  name cannot tell apart), nothing is observed. A run
  either reading shows doing no GPU work is said not to have used the GPU — in
  the limitations on the text and tool paths, and as a harness failure for a
  decision bundle and an EmbeddingGemma 2 file. On Linux the kernel is not
  asked: the run is measured on the GPU when LiteRT-LM names a hardware
  adapter on its stderr as it builds its GPU environment ("Selected adapter:
  …"), that adapter is NVIDIA's, and `nvidia-smi`, on a host where it lists
  one GPU, lists the process after the work: a context held on the host's
  only NVIDIA GPU, which places the run there and is not a reading of each
  operation. With the adapter alone, an adapter of another vendor (which
  nvidia-smi does not see), or several NVIDIA GPUs (which it does not
  identify by anything the runtime prints), the manifest says it was
  selected, not measured on; a finished run that
  names no adapter fails the harness. On every platform a GPU run
  whose adapter is a software one (`adapterType` with `cpu` or `software` in
  it, or llvmpipe, lavapipe, SwiftShader or WARP by name) is a harness
  failure: on an Ubuntu host with an NVIDIA L4 and without `libegl1`
  the runtime used Mesa's llvmpipe and reported success, at 11.4 s for an
  EmbeddingGemma 2 picture against 0.6 s on the CPU backend. **On Ubuntu with an NVIDIA GPU, install
  `libnvidia-gl-<driver version>` (the one matching the installed driver,
  e.g. `libnvidia-gl-580-server`) and `libegl1`**: the runtime's GPU path
  there is WebGPU over Vulkan, that package holds NVIDIA's Vulkan driver, and
  the driver loads `libEGL.so.1` from `libegl1` — on the one host measured,
  without `libegl1` Vulkan offered only llvmpipe and `verify --backend gpu`
  refuses. litetune's text, picture and tool-path GPU runs now use a cache directory of their own. If you ran
  `verify --backend gpu` on Linux before installing `libegl1`, that refused run
  may have written `…_mldrift_weight_cache.bin` and
  `…_mldrift_program_cache.bin` beside the model; a later app or CLI run that
  opens the same file with its default cache can read them and give wrong text.
  Delete those `…mldrift…cache.bin` files. The measured llvmpipe-to-NVIDIA case
  is recorded in [MEASUREMENTS.md](MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter).
  A run nothing
  established is recorded as asked for, not measured; on other platforms a
  decision bundle and an EmbeddingGemma 2 file are refused on the GPU. On a host
  without a usable GPU, a GPU engine has been measured to produce nothing, so
  a GPU split on the text path first runs one prompt within one prompt's
  budget and stops there if it gets no answer or names a software adapter.
  The tool path has no such
  check yet: there each decoding mode waits out its own budget, an hour.
- **The NPU number is 20 rows on one SoC.** The same
  `functiongemma-270m-it` (base weights, not the fine-tune) through
  litert-torch's `npu_export` stages for a Snapdragon 8 Elite (`SM8750`,
  Galaxy S25), on the phone's NPU through the LiteRT-LM C API, greedy,
  `cache_length` 896. Five-chunk tool prompts of 579–635 tokens produced a
  parseable call on 13/20 rows, the right tool name on 12/20 and an exact
  match on 3/20, at a median 441 ms per prompt including that prefill. The
  same static-int8 graph on the CPU interpreter scored 20/20, 18/20 and 12/20,
  so the nine exact rows the NPU loses are its own decode: one to syntax the
  runtime's parser rejects (a stray `}`), one to a prose reply instead of a
  call, one to the wrong tool named first of two calls, six to a wrong or
  missing argument in an otherwise well-formed call.
  Not diagnosed beyond that; not yet measured on the fine-tuned weights. The
  full table across prompt sets is in [MEASUREMENTS.md](MEASUREMENTS.md).
- **Two prompt renderings are in the field** for the same model, and they
  disagree for every declaration with more than one property. Costly on a base
  checkpoint, near-free after fine-tuning; `contract.json` records which you
  used. See [MEASUREMENTS.md](MEASUREMENTS.md).

### Qwen 3.5 and Gemma 4

Qwen3.5's rule hands the exporter LiteRT-LM's Qwen 3.5 chat template, edited
so that it renders a single turn as the checkpoint's own does, needs a
`transformers` floor, and gives every prompt `verify` scores an Engine of its
own (google-ai-edge/LiteRT-LM#3165). Gemma 4 exports once you name the variant
— `E2B` or `E4B` — because the chat template override is per-variant; a bare
`gemma-4` is refused rather than guessed at, and the refusal names the flag
to pass if you want to choose the template yourself. It carries two numbers
the others do not: an earlier conversion cost measured on its untouched base
weights, which used prompts listing all 77 labels and so does not sit beside
the other eleven models' runs, and a comparison of two LoRA runs that differ only in
which projections they adapt — the seven litetune names against the two peft
would have chosen, which is 24 points apart. On a multimodal checkpoint
litetune keeps a LoRA run inside the text tower; `tune` says so in its own
output.

### Not built yet

- **Nothing here configures the app that loads the bundle**: see
  [Load it in your app](#load-it-in-your-app).
- **Decoding parameters reach only one side.** litetune passes none to the
  device, so the reference is held to an explicit token limit while the device
  runs to the runtime's own. The manifest says so and counts unterminated
  generations.
- **`convert litertlm --npu` does not compile a tool-calling model.** It compiles an
  EmbeddingGemma 2 encoder and a generation bundle for `gemma-3-text`, `qwen-3`,
  `qwen-2.5` and `minicpm5` (above), and
  refuses FunctionGemma. The tool-calling NPU bundle described under
  *Known to be broken* was built by hand: the four functions in litert-torch's
  `generative/export_hf/experimental/npu_export/stages.py` — `npu_export`,
  `npu_calibrate` on 64 tool prompts disjoint from the scored set,
  `npu_quantize`, `npu_compile` — with the compile on Linux x86_64 through
  `ai-edge-litert-sdk-qualcomm` 2.2.0, one compile per SoC, `cache_length`
  896. The device outputs came from a C-API harness that is not in this
  repository and were scored outside `verify` (litetune's call parser plus a
  short comparison script), before `verify --backend npu` existed; a
  tool-calling NPU bundle has still not been measured through it. litert-torch's
  documented one-step `export-hf --aot_backend=qualcomm` is not this path: its
  float bundle of `gemma-3-270m-it` loads on the HTP and is garbage on every
  row, single-chunk included. For a tool-calling model, "NPU" here means the
  four NPU bullets under *Known to be broken*, not a flag.
- **No library API**, and no single `run` command.
- **Robot actions (VLA).** A vision-language-action task — a policy such as
  SmolVLA that turns camera images, robot state and an instruction into actions —
  is in development and is not in 0.11.0: no subcommand or flag takes such a
  model, and nothing about one has been measured.

---

## Reference

### Install in detail

**Linux, macOS on Apple Silicon or Windows on x64**, Python 3.10–3.12 — with
an LLM's `convert litertlm` needing Linux x86_64 or an Apple Silicon Mac, for the reason below,
and `convert onnx` and `verify` of its folders Python 3.11 or newer (the ceilings are below).
The pinned wheels set the minimums. On Linux: glibc 2.27 for `convert litertlm`,
`verify` of a `.litertlm` and `towers` (`litert-lm-api` and `litert-converter` are
`manylinux_2_27`), and 2.28 for `convert onnx` and `verify` of its folders (`onnxruntime`
and `onnxruntime-genai` are `manylinux_2_28`); for `tune`, glibc 2.17 on Python 3.10–3.12, where it pins
`sentencepiece==0.2.0` (`manylinux2014`), and 2.27 on 3.13, where it pins
`sentencepiece==0.2.1`, the first with cp313 wheels and `manylinux_2_27`. On
macOS: 12 for `convert litertlm`, `verify` of a `.litertlm` and `towers` (`litert-lm-api` is
`macosx_12_0_arm64`), 14 for `convert onnx` and `verify` of its folders (`onnxruntime` is
`macosx_14_0_arm64`) and 11 for `tune`. musl Linux, Alpine's, has none of them. Each stage checks, before pip runs, that
every pin it installs publishes a wheel on PyPI that this interpreter accepts —
the whole tag, matched as pip matches it — and refuses by naming the one that
does not: the runtime's native library `litert-lm-api` and `torch==2.5.1`
publish none for Intel Macs, 32-bit Python or an ARM64 Python on Windows, so no
stage that builds an environment runs there. The tag is the interpreter's, not
the machine's: an x64 Python on Windows 11 on Arm, which runs x64 programs under
emulation, is checked as x64 and pip installs `win_amd64` wheels into it, as for
any x64 install; litetune has not been run there. Installing from another index
or a wheelhouse that has a wheel PyPI lacks, set
`LITETUNE_ALLOW_MISSING_WHEELS=1`: the refusal becomes a note, and pip is asked.

#### Windows

**Windows runs everything but an LLM's `convert litertlm`.** `prepare`, `tune`, `verify`
and `bundle` install and run on Windows x64, and so does `convert onnx`
([above](#an-onnx-folder-for-onnxruntime-genai-convert-onnx)): every pin in those environments has a
wheel that installs there — `win_amd64` for the ones with native code,
`litert-lm-api` included, and `py3-none-any` for the rest. So does `convert litertlm` for an
EmbeddingGemma 2 checkpoint, `--npu PTL|LNL` included (Python 3.12 exactly there),
because its environment does not install `litert-torch`: on a Panther Lake and a
Lunar Lake laptop under Windows 11 with Python 3.12, `convert litertlm --weights int8 --npu`
wrote a text checkpoint's file
([MEASUREMENTS.md](MEASUREMENTS.md#embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags));
a run without `--npu`, or of an image checkpoint, has not been made there.
An LLM's `convert litertlm` cannot,
because [`litert-converter`](https://pypi.org/project/litert-converter/) — the
MLIR converter `litert-torch` depends on — has never published a Windows wheel
or a source distribution, so `convert litertlm` refuses there before installing anything
and says where it does run.
Upstream tracks it as
[litert-torch#968](https://github.com/google-ai-edge/litert-torch/issues/968),
where a collaborator says Windows is planned and gives no date. Google's
[verified platforms](https://developers.google.com/edge/litert/cli/troubleshooting)
page says the same: "Windows: `litert compile` and `litert convert` not
supported yet." The same gap covers ARM Linux and Intel macOS. There are wheels
for macOS on Apple Silicon, though upstream's README still names Linux as its
operating system.

Two ways round it. Run everything under WSL2 with Ubuntu — install
`pythonX.Y-dev`, or the build stops on a missing `libpython3.x.so`
([litert-torch#74](https://github.com/google-ai-edge/litert-torch/issues/74)),
and keep the checkout and `~/.cache/litetune` on the Linux filesystem rather
than under `/mnt/c`. Or
convert on any Linux machine and bring the `.litertlm` back: `verify` takes it
with the float checkpoint it came from and asks nothing of the export
environment.

`tune` on Windows trains on the CPU unless you say otherwise, and that is
PyTorch's packaging rather than litetune's: every CUDA dependency of
`torch==2.5.1` is marked `platform_system == "Linux"`, so the wheel PyPI serves
Windows is the CPU build. `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124`
reaches the stage install and gets you the CUDA one — after `litetune env
--clean`, because an environment's identity is a hash of the interpreter and
the pins, which an index does not change, so a cached CPU environment would be
reused in silence. Either way the run records what it got: `device` and
`cuda_build` are in the training metrics.

#### Python versions

Python 3.13 runs `bundle`, and `prepare` without `--tokenizer`, everywhere;
`tune`, and `prepare --tokenizer`, on Linux x86_64 only; and `convert litertlm` and
`verify` of a `.litertlm` nowhere. Each stage builds its environment from the interpreter you
launched: `torch==2.5.1` publishes its one cp313 wheel for manylinux x86_64,
and `numpy==2.0.2`, pinned for `convert litertlm` and `verify` of a `.litertlm`, publishes
none past 3.12. Past a ceiling the command refuses and names the pin that set it.
`convert onnx` is the other way round: its environment installs on Python 3.11 to 3.14 and
refuses 3.10, by the wheels `onnxruntime==1.32.0`, `onnxruntime-genai==0.20.0` and
`numpy==2.4.6` publish. `verify` of its folder needs that runtime and `tune`'s environment
for the float reference, so it runs on 3.11 and 3.12, on 3.13 on Linux x86_64 only, and on
3.14 nowhere.

#### Stage environments

Each of `tune`, `convert litertlm`, `convert onnx` and `verify` builds its environment on first use and
caches it. Measured on macOS:

| stage | pulls | size |
|---|---|---|
| `verify` of a `.litertlm` | the runtime (`litert-lm`, `numpy`) for the candidate, and `tune`'s environment for the float reference | **~740 MB** for the two |
| `tune` | `torch`, `transformers`, `peft` | 588 MB |
| `convert litertlm` | the `litert-torch` export toolchain | **1.6 GB** |
| `bundle`, `prepare` | nothing | — |
| `convert onnx` | onnxruntime-genai and the builder's toolchain (`torch`, `transformers`, `onnx`) | not measured |
| `verify` of its folder | onnxruntime-genai's runtime, plus `tune`'s environment for the reference | not measured |

On Linux the training environment is larger: the `torch` wheel pulls its CUDA
dependencies, several hundred megabytes each.

`litetune env` shows what is on disk and `litetune env --clean` removes it; the
next stage that needs one rebuilds it. Worth knowing because a provision that
died halfway leaves a directory that looks like a working one from the outside,
and because the cache key includes the Python version — running litetune under
two Python versions builds two sets, while two interpreters of the same version
share one.

### Which runtime each version measures on

A number from `verify` belongs to the runtime *and* the CPU that produced it --
its model name and its instruction-set features together. On one CPU model litert-lm 0.17.1 and 0.16.1 gave the same per-token scores on
1 of 36 prompt-bundle scorings, and one runtime on an Intel and an AMD server CPU
on none, while
each runtime on one CPU model reproduced every score to the bit -- 0.17.1 on the
Intel model with 1, 4, 8, 16 or 32 threads alike ([MEASUREMENTS.md](MEASUREMENTS.md#which-runtime-a-number-was-taken-on)).
So each litetune release pins one runtime, and from 0.2.0 every
`verify` manifest records the litert-lm version and the CPU its candidate ran on
where the driver could read them, and says so when it could not read the version; 0.1.x recorded the version on the
tool path only and the CPU nowhere.

On a Mac whose CPU has SME2 (`sysctl hw.optional.arm.FEAT_SME2` prints 1),
Google's litert-lm 0.18.0 wheel gave results that depend on the thread count
(XNNPACK #11789): on an M5 Pro, an int8 decision bundle scored at four threads
differed from one thread by up to 0.481 nats a token on 12 of 50 rows, and one
thread gave the scores of a run with SME hidden, bit for bit. So on such a CPU,
or a Mac whose answer litetune cannot read, every LiteRT-LM CPU run `verify`
drives uses one thread, whatever `--threads` asks: option scoring and its float
twin, EmbeddingGemma 2's engines, text and tool generation, and the rendering
check. The manifest records the threads used, the threads asked for and why,
and says so in its limitations; what one thread changes in generated text was
not measured. Off such a CPU nothing changes.

Which runtime and toolchain every release pinned, from 0.1.0 on, and which release
to install to reproduce a published number, are in MEASUREMENTS.md under
[Which runtime each release pins](MEASUREMENTS.md#which-runtime-each-release-pins).

### Which device each stage uses

`tune` and `verify`'s float reference resolve the device once per run, by
asking the stage environment's own torch, in this order: CUDA if
`torch.cuda.is_available()`, then Apple's GPU through Metal (`mps`) if
`torch.backends.mps.is_available()`, then the CPU. A decision's float
reference does the same, in batches of 64 rows on `mps` instead of 16. Where
the MPS memory policy is refused, or the reference runs out of MPS memory or
stops on an operation MPS does not implement, it is scored on the CPU instead,
and the limitations say so. With `PYTORCH_ENABLE_MPS_FALLBACK=1` set in your
environment such an operation runs on the CPU inside the MPS run, and the
limitations say that instead.
When a Mac lands on the CPU
the report carries what torch answered for `is_built()` and `is_available()`
and names no cause beyond them, since `is_available()` gives none. Every run
records the operating system, its version — macOS's product version on a Mac,
`platform.release()` elsewhere, which on Linux is the kernel's — the machine
and, on macOS only, the chip. `convert litertlm` currently uses litert-torch's CPU
export path; the upstream command exposes no host-device flag, and litetune
hides CUDA and HIP devices so that path also works on a runner with no GPU.
`convert onnx` builds for onnxruntime-genai's CPU execution provider.
Set `LITETUNE_DEVICE=cpu` in the shell
you launch from to put `tune` and the reference on the CPU whatever the
machine has. Unset, or `auto`, is the order above; any other value is refused
before anything runs, and when the device came from the variable the report
says so among its limitations, beside what the probe found. The converted model's backend is chosen separately, by `verify
--backend` (`cpu` unless you say `gpu`; `npu` for an EmbeddingGemma 2 file compiled for
an Intel NPU, run on that Windows machine
([above](#on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu)), or for a
Qualcomm NPU, run on the phone `adb` reaches
([above](#on-a-qualcomm-phone-verify---backend-npu)), and for an LLM file compiled for a
Qualcomm NPU, on the same kind of phone
([above](#measuring-it-on-the-phone-verify---backend-npu)); an ONNX folder: `cpu` only), and
`LITETUNE_DEVICE` does not reach it. CPU alone is workable at 270M and the first thing you will want to change
above about 1B.

Before a training or reference run starts on `mps`, litetune sets torch's MPS
allocator limits from the memory the Mac has available at that moment. The
budget is the smaller of Metal's recommended working set
(`torch.mps.recommended_max_memory()`) and the larger of 1 GiB and the
available memory less 3 GiB, where available is the free and the pageable
external page counts (`vm.page_free_count`, `vm.page_pageable_external_count`) times `hw.pagesize`
— litetune's own measure, built from two of the counters XNU's jetsam path
sums (`VM_CHECK_MEMORYSTATUS` in osfmk/vm/vm_page.h), not a figure macOS
reports; it counts no app's anonymous memory and no page that would have to go
to swap, but its file-backed pages include those other apps have read, and it
does not predict which pages the kernel frees first;
`PYTORCH_MPS_HIGH_WATERMARK_RATIO` is the budget over the working set, rounded
down to six decimals, `PYTORCH_MPS_LOW_WATERMARK_RATIO` is 0.8 of that, and
`PYTORCH_ENABLE_MPS_FALLBACK=0` — torch's own default, written out — makes
an operation MPS does not implement raise instead of running on the CPU. A
value you set for any of the three is kept and recorded as yours, after a
check: the ratios must be plain decimals from 0 to 2.0, the low one no higher
than the high one, and the fallback a plain integer; anything else is refused
before the run starts. A high ratio you set is the limit, so the two memory
refusals below (a working set under 1 GiB, under 2 GiB available) do not
apply to it, though the report says when litetune would have refused; the
report records litetune's computed budget beside the limit in force, and says
so when your `0.0` removed the limit or your non-zero fallback let operations
run on the CPU. When litetune sets the limit, a Metal working set under 1 GiB
is refused. With a working set of at least 1 GiB and less than 4 GiB
available, the budget is the 1 GiB floor and everything else keeps less than
3 GiB: the run starts, and its report says how much was left. Neither this
margin nor the 3 GiB one has been measured on a run; the narrower one is
litetune's choice to start more runs, and the run may push other memory into
swap. Under 2 GiB available, which would leave everything else under 1 GiB,
the run is refused rather than started: quit what is holding memory, or set
`LITETUNE_DEVICE=cpu`. A Mac whose `kern.memorystatus_vm_pressure_level` is 4
(critical) is refused with the same two ways out, and one at a level litetune
does not know with `LITETUNE_DEVICE=cpu`, whoever set the ratios. The level is
read once, before the run, and not watched while it goes on. The report of
every run that starts on `mps` records it; at 2 (warn) the run starts, and its
limitations say so: no run under warn has been measured. On `mps`, `tune` trains in float32
unless you pass `--dtype`, pads each batch to a multiple of 32 tokens (never
past `--max-seq-length`), and defaults to one example per forward pass while
accumulating the gradients for the `--batch-size` optimiser batch. CPU and
CUDA keep the previous default of one forward per optimiser batch. Pass
`--micro-batch-size` to choose another split on any device; it cannot exceed
`--batch-size`. The report records both sizes and the number of accumulation
steps. On every device the logits and the loss are computed only at the
positions whose next token is supervised, and a model of 400 million
parameters or more trains with gradient checkpointing, which recomputes each
layer's activations in the backward pass instead of keeping them. Neither
changes the loss; checkpointing lowers the memory a step needs and makes it
slower. There is no flag for either, and the metrics record whether
checkpointing was on and the parameter count that decided it. litetune also records the largest MPS memory counters it sampled. An
MPS out-of-memory error is reported as the machine's, not the recipe's. When
`tune`'s run on `mps` ends in one, the run is started again from the beginning
on the CPU; the report's `device` is then `cpu`, and `device_probe` still
records `mps`. First, what the attempt wrote under `model/` and `adapter/` in
the output directory is removed: a new file, and also a file that was there
before and that the attempt changed, which is removed rather than restored.
Files the attempt did not touch stay. If `model/` or `adapter/` is a symlink or
holds one, or its files cannot be listed before the run or removed after it, there is no
retry, and the report says why. The CPU run keeps the attempt's dtype and
micro-batch — float32 and one example per forward unless you passed
`--dtype` or `--micro-batch-size` — rather than the CPU's defaults. It gets
its own `--timeout-s`, so the two attempts can take up to twice that. Its
progress line starts with `CPU retry:`, and the report says that MPS ran out
of memory among its limitations and in `mps_out_of_memory`, which
`metrics.json` carries too; `tune` says so before the CPU run starts and in
its summary. There is no switch to turn this off. `verify`'s float reference,
for rows with a picture as well, is generated again on the CPU the same way,
from the first prompt, and says so before it starts, in its summary and in
the manifest. A CUDA
out-of-memory error is not retried, and neither is an EmbeddingGemma 2 `tune`
on `mps`. An operation MPS does not implement, bfloat16 refused before macOS 14
and a watermark ratio torch rejected are the machine's too, each with
`LITETUNE_DEVICE=cpu` as the way forward. PR #63 records one guarded Qwen2.5-0.5B-Instruct training run on MPS
beside a separate CPU baseline with the same 2,400 examples and 300 optimiser
steps. That is not a general speed claim or a model-quality result: no score,
CUDA comparison or completed MPS `verify` run has been measured here.

### Training progress and `--resume`

While step 2 trains, `tune` prints a progress line on stderr, such as
`epoch 1/2  step 120/350  loss 0.2100  about 14 min of training left`. On a
terminal the line updates in place; in a log it is printed at most every two
minutes and at the end of each epoch. The time left is the pace since the most
recent record at least five steps or a minute back, whichever comes first
(step records are at least five seconds apart; each epoch end adds one more); until there is one, it is the mean
over every step so far, the first included. It appears from step 5 or a tenth
of the steps, whichever is later — after a `--resume`, five steps or a tenth of
the steps still to go after the resume, whichever is later — and covers the
training loop only, not the held-out pass, merge or save after it. The loss is
the epoch's mean so far. The same records are kept in
`<output-dir>/progress.jsonl`, and `--json` output on stdout does not include
them. An EmbeddingGemma 2 `tune` shows the same line; on a text split its loss
is the last step's.

If step 2 stops part way — a crash, a kill, the timeout — run the same command
again with `--resume`. While it trains, `tune`
keeps a checkpoint in `<output-dir>/checkpoint/` at every epoch end and every
200 optimiser steps; 200 is a choice, not a measurement, and a stop loses at
most that many steps. A checkpoint holds the trained weights (the adapter on a
LoRA run, every weight on a full one, so a full run's checkpoint is the size of
the model and its optimiser state), the optimiser's state, the random
generators and the position in the shuffled data, and only the latest is kept
— but while one is being written the previous one is still on disk, so a full
run needs room for two. A checkpoint that cannot be written, on a full disk for
instance, does not stop the run: it trains on without checkpoints and the
report says so. `--resume` continues from the checkpoint and says
`resuming from epoch 2 step 400 of 700`. `metrics.json` then records the steps
it resumed after in `resumed_at_steps`; of its figures, the per-epoch losses
(`epochs`) and `mps_memory_sampled_max` cover the whole run, the epochs before
the stop included, and the CUDA memory peaks cover only the resumed process.
The progress line continues from the saved step. `--resume` refuses a
checkpoint whose run differs in anything that decides training (model and what
it resolved to, revision, method, device, dtype, hyperparameters, prompt mode,
declarations or decision, split, litetune version, training script), and names
each difference; without `--resume`, a checkpoint in the output directory is
refused rather than overwritten. A finished run removes it. When a run on `mps`
runs out of memory and starts again on the CPU, the checkpoints the `mps`
attempt wrote go with the rest of what it wrote; a checkpoint the CPU run then
leaves is continued with `LITETUNE_DEVICE=cpu` and `--resume`, in the dtype and
micro-batch that run kept from `mps`. A `--resume` on `mps` that runs out of
memory is not started again on the CPU, which cannot continue a checkpoint
taken on `mps`, and its checkpoint is kept. On the CPU in
float32 a resumed LoRA run trains the same weights, bit for bit, as one that was
never stopped:
[`tests/test_tune_resume_torch.py`](tests/test_tune_resume_torch.py), an
opt-in test on a two-layer model with torch as `envs.TRAIN` pins it.
EmbeddingGemma 2 runs keep no checkpoint and refuse `--resume`.

### Which rows were wrong

The manifest carries scores, never your rows. Add `--dump-rows rows.jsonl` to
step 4 and `verify` also writes every scored held-out row to that file, one JSON
object per line: `index` (0-based, counting the non-blank lines of `--data`;
the split format has no row id), `prompt`, `target`,
each side's answer and verdict under `candidate` and `reference` (`text`,
`correct`, and for `tool-call` the `call` it was read as and `name_correct`; on
the tool path both sides also list `calls` -- what the runtime returned for the
candidate, what litetune read from the reference's text -- and the candidate
says why the runtime gave no reply), `same_answer`, `same_verdict` and
`candidate_wrong`. On the text and tool paths `correct` is the verdict the
scores were counted from. To see the converted model's misses:

```bash
jq -c 'select(.candidate_wrong)' rows.jsonl
```

The file stays local: the manifest records its path, sha256 and counts, and the
summary prints one line pointing at it. Before anything runs, `verify` refuses
a path that already exists (a dangling link included) or whose directory does
not. Whether the directory can be written is found out only at the end, when
the file is written there under a temporary name; it is then published by a
hard link, so it appears whole or not at all and never over another file. A
filesystem without hard links refuses that, and the run's verdict stands either
way, with the reason in the manifest and the summary.

A decision checkpoint writes every held-out row with `in_scope` and each side's
`top_option`, `top_probability`, `answer` (null where it abstains),
`top_correct` and `correct`. `top_correct` is what `accuracy` counts: the top
option is the target. `correct` is what the application does, which is not the
same counter: on an in-scope row the answer is the target, so an abstention is
not correct; on an out-of-scope row the answer is an abstention or the none
option, the rows the manifest counts as `out_of_scope_rejected` (with a fitted
abstain rule) or `out_of_scope_sent_to_none` (without one). `candidate` is null
on rows the runtime did not score (`--engine-rows`). An EmbeddingGemma 2
checkpoint refuses the flag: its deciders return whether each row was answered
correctly, not the option it was answered with.

### Exit codes

The verdict is the exit code; the printed summary renders it. A run that
completed and a run that could not be judged must never be confused, which is
why there are five and not two.

| | `verify` | `prepare` / `tune` / `convert` | `bundle` |
|---|---|---|---|
| **0** | passed | passed | passed |
| **1** | scored below the threshold you set | failed | failed |
| **2** | inconclusive: the measurement cannot tell | — | **the default** |
| **3** | nothing established: no labelled data, or a difference that cannot be attributed | — | carried in |
| **4** | could not check — a harness fault, a bad command line, or a refused request | same | same |

**4 is not a failure of the model.** It means no answer could be obtained: a
missing shared library, a malformed input, a killed process — or a command line
litetune would not run. That last one is why a usage error exits 4 and not
argparse's usual 2: here 2 means *inconclusive*, which is a claim about a
measurement, and a typo should not produce one.

`bundle` carries a verdict rather than producing one, so it returns whatever
`--status` or `--verify-manifest` gave it, or 4 when it could not assemble the
bundle. With neither it returns 2: bundling re-measures nothing.

`towers` measures nothing either: it exits 0 when it wrote the new bundle and 4
when it refused or could not, or when it wrote the bundle but could not deliver
the `--json` report.

Wiring `|| exit 1` on anything non-zero throws all of this away.

---

## Contributing

Issues and pull requests welcome, particularly measurements on models other
than the twelve language models above — that is the gap this alpha most needs closed.

Run the checks with `pytest`, `ruff check`, `ruff format --check` and a bare
`mypy`, as CI runs it: it checks `tests/` too.

`scripts/ci-local.sh` runs what CI runs on Linux, on the platform CI runs it
on: the three interpreters in Linux containers, then the wheel job. CI's macOS
job needs a Mac with uv 0.10.6; the script's header gives its commands. It needs podman or
`ENGINE=docker`, and writes nothing to your working tree. Worth the minute
before sending anything that touches processes, signals or paths — a green
suite on macOS and a red CI run happened on the same commit twice, because
`os.waitid` is absent from CPython there before 3.13 and the same test took a
different branch on each.

## License

Apache 2.0.
