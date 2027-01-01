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
| **In** | your rows as JSONL (`prompt` and `target`; a WAV clip and its transcript for speech to text), or a LeRobot dataset for a robot policy, and a Hugging Face checkpoint |
| **Out** | a `.litertlm` for LiteRT-LM (a whole model, or a LoRA file on a shared base) or a folder for ONNX Runtime GenAI; a Whisper to a `.litertlm`, a bare `.tflite` or ONNX; a robot policy to LiteRT or ONNX; the tuned Hugging Face checkpoint stays in `tuned/model` |
| **Checked on** | CPU, GPU and NPU, against the float model it came from |
| **Tasks** | text answers, JSON by a schema, tool calls through the runtime, decisions among options, images (Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, LFM2.5-VL-450M, SmolVLM2-500M, InternVL3-1B) audio (Gemma 4 E2B and E4B, Nemotron 3.5 Bolt E2B and E4B) and video (SmolVLM2-500M), speech to text (Whisper), robot actions |
| **Models** | Gemma 3 and 4, FunctionGemma, EmbeddingGemma 2, bge-small-en-v1.5, Qwen 2.5, 3 and 3.5, LFM2 and LFM2.5, MiniCPM5, Granite 4.1, Nemotron 3.5 Bolt, SmolVLM2, InternVL3; Whisper tiny, base and small; robot policies SmolVLA, GR00T N1.7 and π0.5 ([full list][models]) |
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
interpreter you run litetune with, and every stage runs on Python 3.12; the table below says
which run on newer ones.
Where each stage runs:

| stage | Linux | macOS on Apple Silicon | Windows x64 | Python |
|---|---|---|---|---|
| `prepare`, `bundle` | yes | yes | yes | 3.12–3.14 |
| `tune` | yes | yes | yes, on the CPU unless [you ask for CUDA][reference/windows] | 3.12–3.14 |
| `convert litertlm` of a language model or bge-small-en-v1.5 | x86_64 only | yes | no: [why, and two ways round it][reference/windows] | 3.12–3.14 |
| `convert litertlm` of EmbeddingGemma 2 | yes | yes | yes; only `--npu PTL\|LNL` of a text checkpoint has been run there | 3.12–3.14 |
| `verify` of a `.litertlm` | yes | yes | yes | 3.12–3.14 |
| `convert onnx` | yes | yes | yes | 3.12–3.14 |
| `verify` of an ONNX folder | yes | yes; `cuda-*` folders refused | yes for `cpu-*` | 3.12–3.14 |
| a Whisper: `convert litertlm`, `convert tflite` | x86_64 only | yes | no | 3.12–3.14; run on 3.12 and 3.13 |
| a robot policy (SmolVLA): `convert litertlm` | x86_64 only | yes; `--npu QCS8275` compiles in a Linux x86-64 container where Docker runs | no | 3.12–3.14 (`--npu QCS8275`: 3.12–3.13); run on 3.12 |
| a robot policy (GR00T N1.7): `convert litertlm`, `verify` offline | x86_64 only | yes | no | 3.12–3.14; run on 3.12 |
| a robot policy (π0.5): `tune`, `convert litertlm`, `convert onnx`, `verify` offline | x86_64 (`tune` on CUDA) | `convert`, `verify` | — | 3.12–3.14; run on 3.12 |
| a robot policy: `prepare`, `tune`, `convert onnx`, `verify` offline | x86_64; ARM not run (GR00T's `tune`: x86_64 only) | yes; `tune` not run there | not run (GR00T's `tune`: no) | 3.12–3.14; run on 3.12 |
| a robot policy: `verify` in LIBERO's simulator | x86_64 only | SmolVLA on a Mac where Docker runs: a smoke run of one episode per suite and side in a Linux container | no | 3.12–3.13; run on 3.12 |

No stage that builds an environment runs on an Intel Mac, a 32-bit Python or musl
Linux (Alpine), and on an ARM64 Python on Windows only `towers`, which needs the runtime
alone, installs. Why, the glibc and macOS minimums,
Windows and the Python ceilings: [Install in detail][reference/install-in-detail].

On Linux some stages need system packages pip cannot install (Debian/Ubuntu names):

| what you run | packages |
|---|---|
| `convert litertlm` or `verify` of a language model's `.litertlm` | `libvulkan1`: `litert-lm` `dlopen()`s a Vulkan-linked library even for the CPU backend, and without it every `litert-lm` invocation, `--help` included, dies in under a second |
| `convert litertlm --npu` for a Qualcomm SoC | `libc++1`, `libatomic1`, and `libvulkan1` for a language model |
| `prepare` of rows with a video | `ffmpeg` |
| a robot policy: `prepare`, `tune`, `convert onnx`, `verify` offline, and GR00T's and π0.5's `convert litertlm` | `ffmpeg` |
| a robot policy: `verify` in LIBERO's simulator | `libegl1`, `libgl1`, `libosmesa6`, `libglib2.0-0`, `ffmpeg` |

```bash
sudo apt-get install -y libvulkan1     # e.g. for a language model's .litertlm
```

`tune` and `convert onnx` of a language model need none of these; `verify` of an ONNX folder
for WebGPU needs a Vulkan driver that lists a GPU ([ONNX folders][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]).
macOS needs nothing extra but Homebrew's `ffmpeg` for rows with a video ([why][reference/install-in-detail]); Colab works out of the box.

## From your data to a shippable bundle

Five commands, in order: the classifier below needs four of them, and a tool-calling
model all five ([A tool-calling model, and the bundle step][formats/a-tool-calling-model-and-the-bundle-step]). Each is separate because each fails differently, and a single
`run` would hide which one you are in.

- **prepare** — validate the data and make a reproducible train/held-out split
- **tune** — a full fine-tune (the default) on text rows, LoRA (the one method for rows
  with images or audio), LoRA on a 4-bit base (QLoRA) or a LoRA file for a shared base
  ([how to choose][tasks/how-to-tune-full-lora-qlora-or-a-lora-file]),
  with the wiring the export needs; a language model's merged Hugging Face checkpoint lands
  in `<output-dir>/model` ([what tune writes][verify/what-it-knows-that-a-shell-script-does-not])
- **convert** — checkpoint to `.litertlm` (`convert litertlm`) or to an onnxruntime-genai
  folder (`convert onnx`), across quantization recipes; a Whisper to a `.litertlm`, a bare
  `.tflite` (`convert tflite`) or onnxruntime-genai folders, a robot policy to LiteRT or ONNX files
- **verify** — compare the converted model with its float reference before you ship
- **bundle** — package the artifact with what was measured about it

### A classifier: text in, one label out

The task is banking77's: a customer's message in, one of 77 intent labels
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

# 3. Convert at two precisions: int8, and int4 by GPTQ on the training rows.
litetune convert litertlm --model tuned/model --output-dir artifacts \
                 --recipe int8 --recipe int4

# 4. Compare a converted model with the float model it came from.
#    Take <name> from the path step 3 prints for that precision.
litetune verify --model artifacts/int8/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl
```

The same checkpoint as ONNX folders for onnxruntime-genai, one per execution
provider (CPU, CUDA, WebGPU) each recipe runs on. The whole path runs on Python 3.12
to 3.14: `tune`, `convert onnx` and `verify` all build their environments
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

| model | measured end to end | `convert litertlm` | `convert onnx` | LoRA files | NPU (Qualcomm) | images | audio | video |
|---|---|---|---|---|---|---|---|---|
| FunctionGemma 270M | [yes][measurements/the-headline-numbers] | yes | yes | attention, MLP | refused ([why][limitations/not-built-yet]) | no | no | no |
| Gemma 3 270M | [yes][measurements/a-second-family-and-the-second-scorer] | yes | yes | attention, MLP | yes | no | no | no |
| Gemma 3 1B | [yes][measurements/the-same-family-four-times-the-size] | yes | yes | attention, MLP | no | no | no | no |
| Gemma 4 E2B | [yes][measurements/a-third-family-and-the-marker-the-vocabulary-did-not-know] | yes | yes | attention only | refused ([why][limitations/known-to-be-broken]) | `google/gemma-4-E2B-it` only | `google/gemma-4-E2B-it` only | no |
| Gemma 4 E4B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | refused ([why][limitations/known-to-be-broken]) | `google/gemma-4-E4B-it` only | `google/gemma-4-E4B-it` only | no |
| Gemma 4 31B | [yes][measurements/a-lora-on-a-4-bit-base-qlora] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | `google/gemma-4-31B-it` only | no | no |
| Nemotron 3.5 Bolt E2B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | yes | attention only | no | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` only | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` only | no |
| Nemotron 3.5 Bolt E4B | [yes][measurements/nvidia-nemotron-35-bolt-e2b-and-e4b] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` only | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` only | no |
| Qwen3 0.6B | [yes][measurements/a-fourth-family-and-the-first-that-is-not-gemma] | yes | yes | attention, MLP | yes | no | no | no |
| Qwen3 1.7B | [yes][measurements/the-two-qwen-families-one-size-up] | yes | yes | attention, MLP | no | no | no | no |
| Qwen3 8B | [yes][measurements/a-lora-on-a-4-bit-base-qlora] | yes | no ([sizes][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention, MLP | no | no | no | no |
| Qwen2.5 0.5B Instruct | [yes][measurements/a-fifth-family-and-the-first-where-channelwise-four-bits-answered] | yes | yes | attention, MLP | yes | no | no | no |
| Qwen2.5 1.5B Instruct | [yes][measurements/the-two-qwen-families-one-size-up] | yes | yes | attention, MLP | no | no | no | no |
| Qwen 3.5 | [0.8B and 2B][measurements/three-more-families-granite-41-minicpm5-and-qwen-35], [4B][measurements/qwen35-4b-with-thinking-off] | yes | 0.8B, 2B and 4B ([sizes][formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]) | attention, MLP | refused ([why][limitations/known-to-be-broken]) | no | no | no |
| MiniCPM5 1B | [yes][measurements/three-more-families-granite-41-minicpm5-and-qwen-35] | yes | yes | attention, MLP | yes | no | no | no |
| Granite 4.1 3B | [yes][measurements/three-more-families-granite-41-minicpm5-and-qwen-35] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | no | no | no |
| LFM2.5 230M | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no | no |
| LFM2.5 350M | [yes][measurements/liquidai-lfm25] | yes | yes | attention only | no | no | no | no |
| LFM2.5 1.2B Instruct | no | yes | yes | attention only | no | no | no | no |
| LFM2.5 1.2B Thinking | no | yes | yes | attention only | no | no | no | no |
| LFM2.5 1.2B JP | no | yes | yes | attention only | no | no | no | no |
| LFM2.5 1.2B JP-202606 | no | yes | yes | attention only | no | no | no | no |
| LFM2.5 2.6B | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no | no |
| LFM2 700M | [yes][measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b] | yes | yes | attention only | no | no | no | no |
| LFM2 2.6B | no | yes | yes | attention only | no | no | no | no |
| LFM2 2.6B Exp | no | yes | yes | attention only | no | no | no | no |
| LFM2.5 VL 450M | [yes][measurements/lfm25-vl-450m-on-beans-pictures] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | `LiquidAI/LFM2.5-VL-450M` only | no | no |
| SmolVLM2 500M | [yes][measurements/smolvlm2-500m-on-beans-pictures] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` only | no | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` only |
| InternVL3 1B | [yes][measurements/internvl3-1b-on-beans-pictures] | yes | yes | refused ([why][formats/lora-files-on-one-base]) | no | `OpenGVLab/InternVL3-1B-hf` only | no | no |

Tool calls through the runtime (`--declarations`): FunctionGemma, Gemma 4 E2B, E4B and 31B,
Nemotron 3.5 Bolt E2B and E4B, Qwen3, Qwen2.5, Qwen 3.5 0.8B, 2B, 4B, 9B, 27B and 35B-A3B, LFM2.5 350M, 1.2B
Instruct and 1.2B Thinking, LFM2 700M, 2.6B and 2.6B Exp, and LFM2.5 VL 450M on text rows. The other rows record no call
format: [Tool calling through the runtime][tasks/tool-calling-through-the-runtime].

A Whisper writes down speech: what each path takes is under
[Speech to text: Whisper][models/speech-to-text-whisper]. A robot policy is not a language
model: what each path takes is under
[Robot policies: SmolVLA][models/robot-policies-smolvla],
[Robot policies: GR00T N1.7][models/robot-policies-gr00t-n17] and
[Robot policies: π0.5][models/robot-policies-π05].

## Docs

- [Your data][data]: the row format, what `prepare` checks, and the held-out split
- [What you start from: models and inputs][models]: language models and what each path accepts, EmbeddingGemma 2, bge-small-en-v1.5, Whisper, SmolVLA, GR00T N1.7, π0.5, pictures, audio clips, video
- [What the model does][tasks]: how to tune (full, LoRA, QLoRA, a LoRA file), text, structured output (JSON by a schema), tool calling, decisions, speech to text, robot actions
- [What you ship: formats, delivery, NPU targets][formats]: `.litertlm` and its recipes, the `bundle` step, ONNX folders, LoRA files, NPU files, a SmolVLA policy for a robot board's NPU, Gemma 4 towers, a Whisper's `.litertlm`, bare `.tflite` and ONNX folders, a robot policy's LiteRT and ONNX files
- [Load it in your app][apps]: your file in Python, Dart, Swift, Kotlin, TypeScript and C++, which runtime to choose, Google's LiteRT-LM APIs and the Flutter packages, what the app has to do itself, holding a reply to a schema, decision models, serving a tool-calling model
- [What verify checks, and what litetune checks for you][verify]: the float model it compares with, which rows were wrong, and what litetune knows that a shell script does not
- [Limitations][limitations]: what is broken, the limits on the numbers, the conditions on a LoRA on a 4-bit base, int4 by GPTQ, Qwen 3.5, Gemma 4, Nemotron 3.5 Bolt, LFM2, LFM2.5, Whisper, SmolVLA, GR00T N1.7 and π0.5, what is not built yet
- [Reference][reference]: install in detail, stage environments, where litetune keeps things, runtime versions, device selection, a base held in 4 bits (QLoRA), `--resume`, flags, exit codes

## Status

> Measured end to end on twenty-five language models and on two embedding models, EmbeddingGemma 2 and bge-small-en-v1.5; three Whispers, tiny, base and small, tuned on FLEURS Swahili and measured by word error rate; three robot policies, SmolVLA, GR00T N1.7 and π0.5, converted and measured in LIBERO's simulator; all in [MEASUREMENTS.md][measurements];
> which ones, and the conditions Qwen 3.5, Gemma 4, Nemotron 3.5 Bolt, LFM2 and LFM2.5 carry: [Limitations][limitations/limits-on-the-numbers].

## Contributing

Issues and pull requests welcome, particularly measurements on models other
than the twenty-five language models measured so far — that is the gap most worth closing.
How to run the checks, and what CI runs: [CONTRIBUTING.md][contributing].

## License

Apache 2.0.

[apps]: https://litetune.dev/docs/apps
[apps/load-it-in-your-app]: https://litetune.dev/docs/apps#load-it-in-your-app
[contributing]: https://github.com/DenisovAV/litetune/blob/main/CONTRIBUTING.md
[data]: https://litetune.dev/docs/data
[formats]: https://litetune.dev/docs/formats
[formats/a-litertlm-bundle-for-litert-lm-convert-litertlm]: https://litetune.dev/docs/formats#a-litertlm-bundle-for-litert-lm-convert-litertlm
[formats/a-tool-calling-model-and-the-bundle-step]: https://litetune.dev/docs/formats#a-tool-calling-model-and-the-bundle-step
[formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]: https://litetune.dev/docs/formats#an-onnx-folder-for-onnxruntime-genai-convert-onnx
[formats/lora-files-on-one-base]: https://litetune.dev/docs/formats#lora-files-on-one-base
[limitations]: https://litetune.dev/docs/limitations
[limitations/known-to-be-broken]: https://litetune.dev/docs/limitations#known-to-be-broken
[limitations/limits-on-the-numbers]: https://litetune.dev/docs/limitations#limits-on-the-numbers
[limitations/not-built-yet]: https://litetune.dev/docs/limitations#not-built-yet
[measurements]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md
[measurements/a-fifth-family-and-the-first-where-channelwise-four-bits-answered]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-fifth-family-and-the-first-where-channelwise-four-bits-answered
[measurements/a-fourth-family-and-the-first-that-is-not-gemma]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma
[measurements/a-second-family-and-the-second-scorer]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-second-family-and-the-second-scorer
[measurements/a-third-family-and-the-marker-the-vocabulary-did-not-know]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-third-family-and-the-marker-the-vocabulary-did-not-know
[measurements/the-headline-numbers]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-headline-numbers
[measurements/the-same-family-four-times-the-size]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-same-family-four-times-the-size
[measurements/the-two-qwen-families-one-size-up]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#the-two-qwen-families-one-size-up
[measurements/a-lora-on-a-4-bit-base-qlora]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#a-lora-on-a-4-bit-base-qlora
[measurements/three-more-families-granite-41-minicpm5-and-qwen-35]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35
[measurements/qwen35-4b-with-thinking-off]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#qwen35-4b-with-thinking-off
[measurements/liquidai-lfm25]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#liquidai-lfm25
[measurements/nvidia-nemotron-35-bolt-e2b-and-e4b]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b
[measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b
[measurements/lfm25-vl-450m-on-beans-pictures]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#lfm25-vl-450m-on-beans-pictures
[measurements/smolvlm2-500m-on-beans-pictures]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#smolvlm2-500m-on-beans-pictures
[measurements/internvl3-1b-on-beans-pictures]: https://github.com/DenisovAV/litetune/blob/main/MEASUREMENTS.md#internvl3-1b-on-beans-pictures
[models]: https://litetune.dev/docs/models
[models/language-models]: https://litetune.dev/docs/models#language-models
[models/robot-policies-smolvla]: https://litetune.dev/docs/models#robot-policies-smolvla
[models/speech-to-text-whisper]: https://litetune.dev/docs/models#speech-to-text-whisper
[models/robot-policies-gr00t-n17]: https://litetune.dev/docs/models#robot-policies-gr00t-n17
[models/robot-policies-π05]: https://litetune.dev/docs/models#robot-policies-π05
[reference]: https://litetune.dev/docs/reference
[reference/exit-codes]: https://litetune.dev/docs/reference#exit-codes
[reference/install-in-detail]: https://litetune.dev/docs/reference#install-in-detail
[reference/stage-environments]: https://litetune.dev/docs/reference#stage-environments
[reference/training-progress-and---resume]: https://litetune.dev/docs/reference#training-progress-and---resume
[reference/windows]: https://litetune.dev/docs/reference#windows
[tasks]: https://litetune.dev/docs/tasks
[tasks/how-to-tune-full-lora-qlora-or-a-lora-file]: https://litetune.dev/docs/tasks#how-to-tune-full-lora-qlora-or-a-lora-file
[tasks/tool-calling-through-the-runtime]: https://litetune.dev/docs/tasks#tool-calling-through-the-runtime
[verify]: https://litetune.dev/docs/verify
[verify/what-it-knows-that-a-shell-script-does-not]: https://litetune.dev/docs/verify#what-it-knows-that-a-shell-script-does-not
