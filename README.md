# litetune

[litetune.dev](https://litetune.dev) · [Measurements](https://litetune.dev/measurements) · [Models](https://litetune.dev/models)

**litetune is an open-source command-line tool that fine-tunes a small model on your data,
converts it for on-device runtimes, and checks the converted file against the model it came
from, on CPU, GPU and NPU.**

Converting and quantizing a model for a phone, a laptop, a board or a robot can quietly cost
accuracy. litetune runs the exact file you ship on held-out data and reports what the
conversion cost, with an interval, before you ship it.

| | |
|---|---|
| **In** | your rows as JSONL (`prompt` and `target`), or a LeRobot dataset for a robot policy, and a Hugging Face checkpoint |
| **Out** | a `.litertlm` for LiteRT-LM (a whole model, or a LoRA file on a shared base) or a folder for ONNX Runtime GenAI; a robot policy to LiteRT or ONNX; the tuned Hugging Face checkpoint stays in `tuned/model` |
| **Checked on** | CPU, GPU and NPU, against the float model it came from |
| **Tasks** | text answers, JSON by a schema, tool calls through the runtime, decisions among options, pictures and audio (Gemma 4 E2B), robot actions |
| **Models** | Gemma 3 and 4, FunctionGemma, EmbeddingGemma 2, Qwen 2.5, 3 and 3.5, LFM2 and LFM2.5, MiniCPM5, Granite 4.1, Nemotron 3.5 Bolt; robot policies SmolVLA and GR00T N1.7 ([full list][models]) |
| **Install** | `pip install litetune` or `brew install DenisovAV/tap/litetune` ([platforms](#install)) |
| **License** | Apache-2.0 |

```bash
litetune prepare --data rows.jsonl --output-dir data --tokenizer google/gemma-3-270m-it --context-length 512
litetune tune --model google/gemma-3-270m-it --data data/train.jsonl --output-dir tuned --method lora
litetune convert litertlm --model tuned/model --output-dir artifacts --recipe int8
litetune verify --model artifacts/int8/model.litertlm --reference tuned/model --data data/heldout.jsonl
```

**Use it when** you need a small model that runs locally on your task, and a measured answer to
"does the converted file still answer like the original?". **It is not for** training a large
model from scratch, serving a model on a server, or runtimes other than LiteRT, LiteRT-LM and
ONNX Runtime GenAI (no GGUF, no Core ML).

![Terminal recording: litetune prepare, tune, convert and verify on google/gemma-3-270m-it, ending with the converted model checked against the float model](https://raw.githubusercontent.com/DenisovAV/litetune/main/website/web/images/litetune-0.9.1-demo.gif)

*A real run of litetune 0.9.1 on an Apple M5 Pro: google/gemma-3-270m-it, LoRA, 2,800 banking77 rows to train on and 200 held out. The commands ran for nine and a half minutes; the recording cuts every pause to 1.5 s. Since 0.11.0, `convert` is `convert litertlm`.*

## Install

```bash
pip install litetune
```

Or through Homebrew, which brings its own Python 3.12:

```bash
brew install DenisovAV/tap/litetune
```

Each of `tune`, `convert`, `verify` and `towers`, `bundle` for a decision model or a
LoRA file, and `prepare` of a robot policy's dataset, installs what it needs into a cached environment of its own the first time it
runs ([sizes][reference/stage-environments]). Each environment is built from the
interpreter you run litetune with, so pick a Python every stage you need accepts: a language
model's stages run on 3.10–3.12 (ONNX on 3.11–3.12), a robot policy's on 3.12–3.13; the
table below has the exceptions.
Where each stage runs:

| stage | Linux | macOS on Apple Silicon | Windows x64 | Python |
|---|---|---|---|---|
| `prepare`, `bundle` | yes | yes | yes | 3.10–3.13; `prepare --tokenizer` or `--base-model` as `tune` |
| `tune` | yes | yes | yes, on the CPU unless [you ask for CUDA][reference/windows] | 3.10–3.12; 3.13 on Linux x86_64 only |
| `convert litertlm` of a language model | x86_64 only | yes | no: [why, and two ways round it][reference/windows] | 3.10–3.12 |
| `convert litertlm` of EmbeddingGemma 2 | yes | yes | yes; only `--npu PTL\|LNL` of a text checkpoint has been run there, and that compile needs Python 3.12 | 3.10–3.12 |
| `verify` of a `.litertlm` | yes | yes | yes | 3.10–3.12 |
| `convert onnx` | yes | yes | yes | 3.11–3.14 |
| `verify` of an ONNX folder | yes | yes; `cuda-*` folders refused | yes for `cpu-*`; GPU folders not run | 3.11–3.12; 3.13 on Linux x86_64 only |
| a robot policy (SmolVLA): `convert litertlm` | x86_64 only | yes | no | 3.12–3.13; run on 3.12 |
| a robot policy (GR00T N1.7): `convert litertlm`, `verify` offline | x86_64 only | yes | no | 3.12–3.13; run on 3.12 |
| a robot policy: `prepare`, `tune`, `convert onnx`, `verify` offline | x86_64; ARM not run (GR00T's `tune`: x86_64 only) | yes; `tune` not run there | not run (GR00T's `tune`: no) | 3.12–3.13; run on 3.12 |
| a robot policy: `verify` in LIBERO's simulator | x86_64 only | no | no | 3.12–3.13; run on 3.12 |

No stage that builds an environment runs on an Intel Mac, a 32-bit Python, an
ARM64 Python on Windows or musl Linux (Alpine). Why, the glibc and macOS minimums,
Windows and the Python ceilings: [Install in detail][reference/install-in-detail].

On Linux some stages need system packages pip cannot install (Debian/Ubuntu names):

| what you run | packages |
|---|---|
| `convert litertlm` or `verify` of a language model's `.litertlm` | `libvulkan1`: `litert-lm` `dlopen()`s a Vulkan-linked library even for the CPU backend, and without it every `litert-lm` invocation, `--help` included, dies in under a second |
| `convert litertlm --npu` for a Qualcomm SoC | `libc++1`, `libatomic1`, and `libvulkan1` for a language model |
| a robot policy: `prepare`, `tune`, `convert onnx`, `verify` offline, and GR00T's `convert litertlm` | `ffmpeg` |
| a robot policy: `verify` in LIBERO's simulator | `libegl1`, `libgl1`, `libosmesa6`, `libglib2.0-0`, `ffmpeg` |

```bash
sudo apt-get install -y libvulkan1     # e.g. for a language model's .litertlm
```

`tune` and `convert onnx` of a language model need none of these; `verify` of an ONNX folder
for WebGPU needs a Vulkan driver that lists a GPU ([ONNX folders][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]).
macOS needs nothing extra; Colab works out of the box.

## From your data to a shippable bundle

Five commands, in order: the classifier below needs four of them, the tool-calling
model all five. Each is separate because each fails differently, and a single
`run` would hide which one you are in.

- **prepare** — validate the data and make a reproducible train/held-out split
- **tune** — LoRA or full fine-tuning, with the wiring the export needs; a language model's
  merged Hugging Face checkpoint lands in `<output-dir>/model`
  ([what tune writes][verify/what-it-knows-that-a-shell-script-does-not])
- **convert** — checkpoint to `.litertlm` (`convert litertlm`) or to an onnxruntime-genai
  folder (`convert onnx`), across quantization recipes; a robot policy to LiteRT or ONNX
  files
- **verify** — compare the converted model with its float reference before you ship
- **bundle** — package the artifact with what was measured about it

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
                --reference tuned/model --data data/heldout.jsonl
```

The same checkpoint as ONNX folders for onnxruntime-genai, one per execution
provider (CPU, CUDA, WebGPU) each recipe runs on. The whole path needs Python 3.11 or 3.12
(3.13 on Linux x86_64): `tune`, `convert onnx` and `verify` all build their environments
from the interpreter you run litetune with. On
Windows, where `convert litertlm` of a language model does not run, this is the path:

```bash
litetune convert onnx --model tuned/model --train-metrics tuned/metrics.json \
                 --recipe fp32 --recipe int8 --output-dir onnx
litetune verify --model onnx/cpu-int8 --reference tuned/model \
                --data data/heldout.jsonl
```

The families it takes and what `verify` checks for a folder:
[An ONNX folder for onnxruntime-genai][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx].

`convert litertlm` prints each recipe's artifact on a line of its summary,
`<recipe>: <size> bytes … — <path>`. `verify` prints what the conversion cost on
the held-out rows and exits with its verdict ([Exit codes][reference/exit-codes]). The
`.litertlm` is what this classifier ships, and what an app loads
([Load it in your app][apps/load-it-in-your-app]).
The fifth step, `bundle`, needs `--declarations` for every model but a decision or a structured-output one, or a LoRA file (`--lora-file`): [A tool-calling model, and the bundle step][formats/a-tool-calling-model-and-the-bundle-step].

While step 2 trains, `tune` prints a progress line with the time left, and a run
that stops part way continues with the same command and `--resume`:
[how both work][reference/training-progress-and---resume].

**Step 3 already gives you something shippable** — one `.litertlm` per recipe,
under `artifacts/<recipe>/`; what is in it, and what each recipe costs, is under
[A `.litertlm` bundle][formats/a-litertlm-bundle-for-litert-lm-convert-litertlm].
What steps 1–3 do beyond calling the exporter yourself:
[What it knows][verify/what-it-knows-that-a-shell-script-does-not].

Bring your own checkpoint and skip the first two steps, or bring a `.litertlm`
and its float checkpoint and run only `verify`.

## Language models

What each path accepts, as the code stands; the columns and the conditions are explained in [docs/models.md][models/language-models].

| model | measured end to end | `convert litertlm` | `convert onnx` | LoRA files | NPU (Qualcomm) | pictures | audio |
|---|---|---|---|---|---|---|---|
| FunctionGemma 270M | [yes][measurements/the-headline-numbers] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention, MLP | refused ([why][limitations/not-built-yet]) | no | no |
| Gemma 3 270M | [yes][measurements/a-second-family-and-the-second-scorer] | yes | yes | attention, MLP | yes | no | no |
| Gemma 3 1B | [yes][measurements/the-same-family-four-times-the-size] | yes | yes | attention, MLP | no | no | no |
| Gemma 4 E2B | [yes][measurements/a-third-family-and-the-marker-the-vocabulary-did-not-know] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention only | no ([why][limitations/known-to-be-broken]) | `google/gemma-4-E2B-it` only | `google/gemma-4-E2B-it` only |
| Gemma 4 E4B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | refused ([why][formats/lora-files-on-one-base]) | no ([why][limitations/known-to-be-broken]) | no | no |
| Nemotron 3.5 Bolt E2B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention only | no | no | no |
| Nemotron 3.5 Bolt E4B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | refused ([why][formats/lora-files-on-one-base]) | no | no | no |
| Qwen3 0.6B | [yes][measurements/a-fourth-family-and-the-first-that-is-not-gemma] | yes | yes | attention, MLP | yes | no | no |
| Qwen3 1.7B | [yes][measurements/the-two-qwen-families-one-size-up] | yes | yes | attention, MLP | no | no | no |
| Qwen2.5 0.5B Instruct | [yes][measurements/a-fifth-family-and-the-first-where-channelwise-four-bits-answered] | yes | yes | attention, MLP | yes | no | no |
| Qwen2.5 1.5B Instruct | [yes][measurements/the-two-qwen-families-one-size-up] | yes | yes | attention, MLP | no | no | no |
| Qwen 3.5 | [0.8B and 2B][measurements/three-more-families-granite-41-minicpm5-and-qwen-35] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention, MLP | no | no | no |
| MiniCPM5 1B | [yes][measurements/three-more-families-granite-41-minicpm5-and-qwen-35] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention, MLP | yes | no | no |
| Granite 4.1 3B | [yes][measurements/three-more-families-granite-41-minicpm5-and-qwen-35] | yes | refused ([why][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | refused ([why][formats/lora-files-on-one-base]) | no | no | no |
| LFM2.5 230M | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no |
| LFM2.5 350M | [yes][measurements/liquidai-lfm25] | yes | yes | attention only | no | no | no |
| LFM2.5 1.2B Instruct | no | yes | yes | attention only | no | no | no |
| LFM2.5 1.2B Thinking | no | yes | yes | attention only | no | no | no |
| LFM2.5 1.2B JP | no | yes | yes | attention only | no | no | no |
| LFM2.5 1.2B JP-202606 | no | yes | yes | attention only | no | no | no |
| LFM2.5 2.6B | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no |
| LFM2 700M | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no |
| LFM2 2.6B | no | yes | yes | attention only | no | no | no |
| LFM2 2.6B Exp | no | yes | yes | attention only | no | no | no |

Tool calls through the runtime (`--declarations`): FunctionGemma, Gemma 4 E2B and E4B,
Nemotron 3.5 Bolt E2B and E4B, Qwen3, Qwen2.5, Qwen 3.5 0.8B and 2B, LFM2.5 350M, 1.2B
Instruct and 1.2B Thinking, and LFM2 700M, 2.6B and 2.6B Exp. The other rows record no call
format: [Tool calling through the runtime][tasks/tool-calling-through-the-runtime].

A robot policy is not a language model: what each path takes is under
[Robot policies: SmolVLA][models/robot-policies-smolvla] and
[Robot policies: GR00T N1.7][models/robot-policies-gr00t-n17].

## Docs

- [Your data][data]: the row format, what `prepare` checks, and the held-out split
- [What you start from: models and inputs][models]: language models and what each path accepts, EmbeddingGemma 2, SmolVLA, GR00T N1.7, pictures, audio clips
- [What the model does][tasks]: text, structured output (JSON by a schema), tool calling, decisions, robot actions
- [What you ship: formats, delivery, NPU targets][formats]: `.litertlm` and its recipes, the `bundle` step, ONNX folders, LoRA files, NPU files, Gemma 4 towers, a robot policy's LiteRT and ONNX files
- [Load it in your app][apps]: which runtime to choose, a Flutter loading example, Google's LiteRT-LM APIs and the Flutter packages, what the app has to do itself, holding a reply to a schema, serving a tool-calling model
- [What verify checks, and what litetune checks for you][verify]: the float twin, which rows were wrong, and what litetune knows that a shell script does not
- [Limitations][limitations]: what is broken, the limits on the numbers, the conditions on int4 by GPTQ, Qwen 3.5, Gemma 4, Nemotron 3.5 Bolt, LFM2, LFM2.5, SmolVLA and GR00T N1.7, what is not built yet
- [Reference][reference]: install in detail, runtime versions, device selection, `--resume`, flags, exit codes

## Status

> Measured end to end on nineteen language models and on EmbeddingGemma 2; two robot policies, SmolVLA and GR00T N1.7, converted and measured in LIBERO's simulator; all in [MEASUREMENTS.md][measurements];
> which ones, and the conditions Qwen 3.5, Gemma 4, Nemotron 3.5 Bolt, LFM2 and LFM2.5 carry: [Limitations][limitations/limits-on-the-numbers].

## Contributing

Issues and pull requests welcome, particularly measurements on models other
than the nineteen language models measured so far — that is the gap most worth closing.
How to run the checks, and what CI runs: [CONTRIBUTING.md][contributing].

## License

Apache 2.0.

## Moved

<details>
<summary>Where each section of the 0.10.4 README is now</summary>

These sections were in this file up to 0.10.4. GitHub cannot redirect a link to an
anchor, so here is where each one is now:

| section in 0.10.4 | now in |
|---|---|
| Which runtime each version measures on | [docs/reference.md][reference/which-runtime-each-version-measures-on] |
| Which device each stage uses | [docs/reference.md][reference/which-device-each-stage-uses] |
| Your data | [docs/data.md][data/your-data] |
| Which rows were wrong | [docs/verify.md][verify/which-rows-were-wrong] |
| Recipes | [docs/formats.md][formats/recipes] |
| Other flags that decide something | [docs/reference.md][reference/other-flags-that-decide-something] |
| Tool calling through the runtime | [docs/tasks.md][tasks/tool-calling-through-the-runtime] |
| Decisions: a model that chooses among options | [docs/tasks.md][tasks/decisions-a-model-that-chooses-among-options] |
| Decisions as LoRA files on one base (experimental) (0.10.4 title) — LoRA files now carry every language-model task | [docs/formats.md][formats/lora-files-on-one-base] |
| Decisions on EmbeddingGemma 2: an embedding model fine-tuned for your options | [docs/tasks.md][tasks/decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options] |
| On a Qualcomm NPU: `convert --npu` | [docs/formats.md][formats/on-a-qualcomm-npu-convert-litertlm---npu] |
| On an Intel NPU: `convert --npu PTL\|LNL` and `verify --backend npu` | [docs/formats.md][formats/on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu] |
| On a Qualcomm phone: `verify --backend npu` | [docs/formats.md][formats/on-a-qualcomm-phone-verify---backend-npu] |
| EmbeddingGemma 2 on images | [docs/models.md][models/embeddinggemma-2-on-images] |
| A generation bundle for a Qualcomm NPU: `convert --npu` | [docs/formats.md][formats/a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu] |
| Measuring it on the phone: `verify --backend npu` | [docs/formats.md][formats/measuring-it-on-the-phone-verify---backend-npu] |
| Gemma 4 towers: drop them, or take them from another bundle | [docs/formats.md][formats/gemma-4-towers-drop-them-or-take-them-from-another-bundle] |
| Gemma 4 E2B tuned on pictures | [docs/models.md][models/gemma-4-e2b-tuned-on-pictures] |
| What it knows that a shell script does not | [docs/verify.md][verify/what-it-knows-that-a-shell-script-does-not] |
| Results | [MEASUREMENTS.md][measurements/the-headline-numbers] |
| Limitations | [docs/limitations.md][limitations/limitations] |
| Exit codes | [docs/reference.md][reference/exit-codes] |

</details>

[apps]: https://github.com/DenisovAV/litetune/blob/main/docs/apps.md
[apps/load-it-in-your-app]: https://github.com/DenisovAV/litetune/blob/main/docs/apps.md#load-it-in-your-app
[contributing]: https://github.com/DenisovAV/litetune/blob/main/CONTRIBUTING.md
[data]: https://github.com/DenisovAV/litetune/blob/main/docs/data.md
[data/your-data]: https://github.com/DenisovAV/litetune/blob/main/docs/data.md#your-data
[formats]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md
[formats/a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu
[formats/a-litertlm-bundle-for-litert-lm-convert-litertlm]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#a-litertlm-bundle-for-litert-lm-convert-litertlm
[formats/a-tool-calling-model-and-the-bundle-step]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#a-tool-calling-model-and-the-bundle-step
[formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx
[formats/lora-files-on-one-base]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#lora-files-on-one-base
[formats/gemma-4-towers-drop-them-or-take-them-from-another-bundle]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#gemma-4-towers-drop-them-or-take-them-from-another-bundle
[formats/measuring-it-on-the-phone-verify---backend-npu]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#measuring-it-on-the-phone-verify---backend-npu
[formats/on-a-qualcomm-npu-convert-litertlm---npu]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#on-a-qualcomm-npu-convert-litertlm---npu
[formats/on-a-qualcomm-phone-verify---backend-npu]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#on-a-qualcomm-phone-verify---backend-npu
[formats/on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu
[formats/recipes]: https://github.com/DenisovAV/litetune/blob/main/docs/formats.md#recipes
[limitations]: https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md
[limitations/known-to-be-broken]: https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md#known-to-be-broken
[limitations/limitations]: https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md#limitations
[limitations/limits-on-the-numbers]: https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md#limits-on-the-numbers
[limitations/not-built-yet]: https://github.com/DenisovAV/litetune/blob/main/docs/limitations.md#not-built-yet
[measurements]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md
[measurements/a-fifth-family-and-the-first-where-channelwise-four-bits-answered]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-fifth-family-and-the-first-where-channelwise-four-bits-answered
[measurements/a-fourth-family-and-the-first-that-is-not-gemma]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma
[measurements/a-second-family-and-the-second-scorer]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-second-family-and-the-second-scorer
[measurements/a-third-family-and-the-marker-the-vocabulary-did-not-know]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-third-family-and-the-marker-the-vocabulary-did-not-know
[measurements/the-headline-numbers]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-headline-numbers
[measurements/the-same-family-four-times-the-size]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-same-family-four-times-the-size
[measurements/the-two-qwen-families-one-size-up]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-two-qwen-families-one-size-up
[measurements/three-more-families-granite-41-minicpm5-and-qwen-35]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35
[measurements/liquidai-lfm25]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#liquidai-lfm25
[measurements/nvidia-nemotron-35-bolt-e2b-and-e4b]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b
[measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b
[models]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md
[models/embeddinggemma-2-on-images]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md#embeddinggemma-2-on-images
[models/gemma-4-e2b-tuned-on-pictures]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md#gemma-4-e2b-tuned-on-pictures
[models/language-models]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md#language-models
[models/robot-policies-smolvla]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md#robot-policies-smolvla
[models/robot-policies-gr00t-n17]: https://github.com/DenisovAV/litetune/blob/main/docs/models.md#robot-policies-gr00t-n17
[reference]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md
[reference/exit-codes]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#exit-codes
[reference/install-in-detail]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#install-in-detail
[reference/other-flags-that-decide-something]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#other-flags-that-decide-something
[reference/stage-environments]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#stage-environments
[reference/training-progress-and---resume]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#training-progress-and---resume
[reference/which-device-each-stage-uses]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#which-device-each-stage-uses
[reference/which-runtime-each-version-measures-on]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#which-runtime-each-version-measures-on
[reference/windows]: https://github.com/DenisovAV/litetune/blob/main/docs/reference.md#windows
[tasks]: https://github.com/DenisovAV/litetune/blob/main/docs/tasks.md
[tasks/decisions-a-model-that-chooses-among-options]: https://github.com/DenisovAV/litetune/blob/main/docs/tasks.md#decisions-a-model-that-chooses-among-options
[tasks/decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options]: https://github.com/DenisovAV/litetune/blob/main/docs/tasks.md#decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options
[tasks/tool-calling-through-the-runtime]: https://github.com/DenisovAV/litetune/blob/main/docs/tasks.md#tool-calling-through-the-runtime
[verify]: https://github.com/DenisovAV/litetune/blob/main/docs/verify.md
[verify/what-it-knows-that-a-shell-script-does-not]: https://github.com/DenisovAV/litetune/blob/main/docs/verify.md#what-it-knows-that-a-shell-script-does-not
[verify/which-rows-were-wrong]: https://github.com/DenisovAV/litetune/blob/main/docs/verify.md#which-rows-were-wrong
