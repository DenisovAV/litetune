# What you start from: models and inputs

The README's classifier ([From your data to a shippable bundle](../README.md#from-your-data-to-a-shippable-bundle))
starts from text and a language model. Below: which models
litetune takes, then the three kinds of rows that carry more than text — a picture,
for Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, LFM2.5-VL-450M, SmolVLM2-500M,
InternVL3-1B and EmbeddingGemma 2, an audio clip, for Gemma 4 E2B and E4B and Nemotron 3.5
Bolt E2B and E4B, and a video, for SmolVLM2-500M. Six of the
models are not language models: a [speech-to-text model](#speech-to-text-whisper), Whisper, two embedding models,
[EmbeddingGemma 2](#embeddinggemma-2-an-embedding-model) and
[bge-small-en-v1.5](#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint), and three
robot policies, [SmolVLA](#robot-policies-smolvla),
[GR00T N1.7](#robot-policies-gr00t-n17) and [π0.5](#robot-policies-π05). The
conditions some families carry are under [Qwen 3.5 and Gemma 4](limitations.md#qwen-35-and-gemma-4)
and [LiquidAI LFM2 and LFM2.5](limitations.md#liquidai-lfm2-and-lfm25), Whisper's under
[Whisper](limitations.md#whisper), the robot policies' under
[SmolVLA](limitations.md#smolvla), [GR00T N1.7](limitations.md#gr00t-n17) and
[π0.5](limitations.md#π05);
what was measured is in [MEASUREMENTS.md](../MEASUREMENTS.md) and on
[litetune.dev/models](https://litetune.dev/models).

## Model families

### Language models

One row per family and size litetune has rules for, and what each path accepts
as the code stands. "Measured end to end" links the section of MEASUREMENTS.md
with that checkpoint's conversion cost; the twenty-five are listed under
[Limits on the numbers](limitations.md#limits-on-the-numbers).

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

- **`convert litertlm`**: the export flags each family needs are in the table
  under [What it knows](verify.md#what-it-knows-that-a-shell-script-does-not). The Gemma 3,
  Qwen3, Qwen2.5, MiniCPM5, Granite, LFM2, LFM2.5, SmolVLM2 and InternVL3 rules name their
  sizes, and another size of
  those families matches no rule and exports under the unknown-family note; the
  FunctionGemma and Qwen 3.5 rules take any size; a bare `gemma-4` is refused
  until you name `E2B`, `E4B` or `31B`. `--recipe int4` is `dynamic_wi4b32_emb8_afp32`, its
  block-32 weights computed by GPTQ and the embedding table and output projection at int8
  ([int4 by GPTQ](formats.md#int4-by-gptq)). `--recipe int4-tuned` writes the same file with its scales,
  norms and biases tuned on a GPU after GPTQ ([int4-tuned](formats.md#int4-tuned-gptqs-int4-tuned-on-a-gpu)). LFM2.5-2.6B's int4 bundle is written and does
  not load ([LiquidAI LFM2 and LFM2.5](limitations.md#liquidai-lfm2-and-lfm25)).
- **`convert onnx`** reads a local checkpoint directory only, not a Hub id, and refuses
  a checkpoint trained on `prerendered` prompts (train with bare prompts, `runtime_rendered`,
  for this path), a decision checkpoint and a LoRA adapter, whatever its family, and one trained
  on tool declarations where litetune records no tool path for the model
  ([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).
- **Tool calls through the runtime** (`--declarations` in `runtime_rendered`):
  FunctionGemma, Gemma 4 E2B, Gemma 4 E4B, whose chat template is E2B's byte
  for byte, and Gemma 4 31B, Nemotron 3.5 Bolt E2B and E4B, whose E4B template is Bolt E2B's byte for
  byte, LFM2.5-350M, -1.2B-Instruct and -1.2B-Thinking, and LFM2-700M, -2.6B and
  -2.6B-Exp, whose chat templates are LFM2.5-350M's and LFM2-700M's byte for byte,
  LFM2.5-VL-450M's text rows, through the template its bundles carry,
  Qwen3 0.6B, 1.7B and 8B and Qwen2.5 0.5B and 1.5B Instruct, whose larger sizes ship the
  smaller ones' chat templates byte for byte, and Qwen3.5-0.8B and -2B, whose chat template
  is the 0.8B's byte for byte, and -4B, -9B, -27B and -35B-A3B, whose template renders as the
  0.8B's with thinking off, as they are trained; FunctionGemma, E2B, Bolt E2B and E4B, LFM2.5-350M,
  LFM2-700M, LFM2.5-VL-450M, Qwen3 0.6B, Qwen2.5 0.5B, Qwen3.5-0.8B and Qwen3.5-4B are measured. Every other model records no call format
  ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).
- **LoRA files** is session-level LoRA on a `.litertlm` base, not how `tune --method lora`
  adapts a model: with the default merged delivery, LFM2 and LFM2.5 train all eight of their
  projections. LoRA files carry a task on one shared base: text, structured output and
  decisions for the families marked, tool calls through the runtime for
  FunctionGemma (Gemma 4's, Bolt's, LFM's, Qwen's and Qwen 3.5's ship merged), and rows with a picture or an audio clip for Gemma 4 E2B. Slots
  for the seven projections by default, the MLP's under attention names, which rests
  on undocumented runtime behaviour; `--lora-slot-targets attention` gives q, k, v
  and o only, and Gemma 4 E2B, Nemotron 3.5 Bolt E2B, LFM2 and LFM2.5 take those only ([the LoRA section](formats.md#lora-files-on-one-base)).
- **NPU (Qualcomm)**: `convert litertlm --npu` takes the four checkpoints marked
  ([NPU targets](formats.md#npu-targets)).
- **Images and audio**: rows with a picture are trained for `google/gemma-4-E2B-it`,
  `google/gemma-4-E4B-it`, `google/gemma-4-31B-it`,
  `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`,
  `LiquidAI/LFM2.5-VL-450M`, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` and
  `OpenGVLab/InternVL3-1B-hf` and checkpoints tuned from them, rows with an audio clip
  for the four of them whose `config.json` has an `audio_config` (Gemma 4 E2B and E4B,
  Nemotron 3.5 Bolt E2B and E4B); another id of those families is refused
  ([Pictures](#pictures), [Audio clips](#audio-clips)).
- **Video**: rows with a video are trained for `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`.
  Qwen 3.5, Gemma 4, Nemotron 3.5 Bolt and InternVL3-1B take video too and are not built for
  it yet; LFM2.5-VL-450M's checkpoint takes none ([Video](#video)).

### EmbeddingGemma 2: an embedding model

EmbeddingGemma 2 is one of the two embedding models litetune fine-tunes (the other is
[bge-small-en-v1.5](#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint)),
and what it fine-tunes either for is a decision
([Decisions on an embedding model](tasks.md#decisions-on-an-embedding-model-embeddinggemma-2-and-bge-small-en-v15)).
litetune's path is for Google's EmbeddingGemma 2
text tower, a 270M-parameter `.litertlm` (for a checkpoint tuned on pictures,
Google's 440m text-vision file): it fine-tunes that model on a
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
[Decisions](tasks.md#decisions-a-model-that-chooses-among-options), for a
`choice` question without a `none_option`; `noul`, `score` and a
`none_option` are refused, since the embedding decider does not define them.

- **prepare** measures every row's length behind the decider's prefix
  (`task: sentence similarity | query: `) when given the tokenizer, and writes
  no split when one is longer than `--context-length` or the recipe's 128
  tokens, whichever is smaller. It names any option with fewer than ten
  training rows, and says `verify` will refuse that split: its gated decider
  is fitted on ten per option.
- **tune** fine-tunes the whole text tower with a throwaway classification
  head, in float32, with the recipe that was measured. `--epochs` (whole
  epochs), `--learning-rate`, `--batch-size`, `--seed` and `--max-seq-length`
  set its values, and the other LLM flags are refused. `prepare` measures
  rows against 128 tokens, so a split it measured trains the same at a larger
  `--max-seq-length`, and a smaller one cuts its longer rows; `tune` says which. It runs in an environment of
  its own: `tune`'s torch and transformers with sentence-transformers 6.3.0.
- **convert litertlm** checks Google's file and the base checkpoint by their sha256,
  maps every weight and norm of the fine-tune onto Google's graph, writes them
  as int4 (the default, 164,626,432 bytes, Google's size) or int8
  (300,089,344), repacks with the LiteRT-LM builder, and reads the result back
  against Google's file byte for byte outside what it wrote. It refuses a
  weight it cannot place rather than leave Google's in the file.
- **verify** embeds every training and held-out row with the float32
  fine-tune (sentence-transformers) and with the file (LiteRT-LM's
  `EmbeddingEngine`, on the CPU unless `--backend gpu`, or `--backend npu` for a
  file compiled for one), and with `--with-base` with Google's file too. It
  fits the centroid decider on ten examples per option, five draws, and gates
  on the paired accuracy difference between the fine-tune and the file: it
  passes when every draw's upper 95 % bound is within `--max-conversion-cost`
  (0.01), fails when any draw's lower bound is above it, and is inconclusive
  otherwise. With no row in disagreement the bound is z²/(n + z²), about
  3.84/n, so the default gate passes a file that costs nothing only on at least
  381 held-out rows; `prepare` says so when its held-out split is smaller. With the `convert.json` that `convert litertlm` wrote beside the file, it
  refuses a file grafted from another checkpoint; without it, it says the
  file is not tied to the reference.
- **bundle** does not apply: the path ends at `verify`, and the app loads
  `model.litertlm`.

### bge-small-en-v1.5: an embedding model exported from the checkpoint

`BAAI/bge-small-en-v1.5` (a 33M-parameter BERT encoder, 384-wide vectors, MIT) takes text, and
litetune fine-tunes it for a decision with the same recipe, head and gate as EmbeddingGemma 2.
There is no published file to graft into, so `convert` exports the fine-tuned checkpoint itself:
a `.litertlm` that LiteRT-LM loads as a generic embedding model, or an ONNX graph, each in
fp32, fp16, int8 and int4. litetune pins the family at revision `5c38ec7c` (BERT, CLS pooling,
normalised 384-wide vectors) and `tune` refuses a checkpoint whose `config.json` or
sentence-transformers `modules.json` says otherwise.

```bash
litetune prepare --data rows.jsonl --questions questions.json --output-dir data \
                 --context-length 128 --base-model BAAI/bge-small-en-v1.5 \
                 --tokenizer BAAI/bge-small-en-v1.5 \
                 --tokenizer-revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a

litetune tune --model BAAI/bge-small-en-v1.5 --data data/train.jsonl \
              --decision data/decision.json --output-dir tuned

litetune convert litertlm --model tuned/model --output-dir artifacts   # fp32, fp16, int8, int4
litetune convert onnx --model tuned/model --output-dir onnx             # the same four

litetune verify --model artifacts/int8/model.litertlm --reference tuned/model \
                --data data/heldout.jsonl --json > manifest.json
litetune verify --model onnx/int8/model.onnx --reference tuned/model \
                --data data/heldout.jsonl --json > manifest-onnx.json
```

- **prepare** and **tune** behave as for EmbeddingGemma 2 above, with the checkpoint's own
  tokenizer and no prompt of its own: every text is embedded behind the decider's prefix alone.
  Training reads 128 tokens of a text; the checkpoint `tune` writes takes the model's 512, its
  tokenizer saved with no truncation.
- **The input limit is 512 tokens everywhere**, the prefix and the special tokens included: the
  tokenizer shipped with each file cuts nothing, a text of up to 512 tokens is embedded whole,
  and a longer one is refused rather than cut: LiteRT-LM's engine and the ONNX graph each
  refuse it with their own error, which `convert` checks by type and message, and `verify`
  refuses an ONNX text past the `max_input_tokens` its `convert.json` records before the
  session runs.
- **convert litertlm** writes `<output-dir>/<precision>/model.litertlm`: a token table and a
  text encoder with one signature per input length, 16 to 512, and the checkpoint's tokenizer.
  The recipes are the language models' fp16, int8 and int4 ([Recipes](formats.md#recipes)); int4's encoder weights are computed by
  GPTQ on up to 256 training rows, and the file is refused unless every one of them reads back as GPTQ
  wrote it.
- **convert onnx** writes `<output-dir>/<precision>/model.onnx` with its tokenizer files: one
  graph from token ids and attention mask to `sentence_embedding`, the pooling and the
  normalisation inside it, the output name flutter_edge_ai's ONNX embedding backend reads. int8 and
  int4 are `MatMulNBits` in blocks of 32.
- Each precision is compared with sentence-transformers' vectors of the float checkpoint on up
  to 256 held-out texts before it is written, and kept only when every vector is finite and
  unit length as the file gives it (within 0.001 of 1) and the least cosine clears its floor (0.9999 for fp32, 0.999 for fp16, 0.99 for
  int8, 0.9 for int4). Each file must also embed a long input of 284 to 300 tokens whole, to
  the same floor, refuse one of 600 or more with its runtime's error for a text past its
  positions (any other error fails the file), and hold every one of its 72 encoder weights in its
  precision's type. Both inputs are decoded from the held-out texts' token ids, cut to length.
  `convert.json` beside the file records the comparison, the versions and the sha256 of every
  file in the folder.
- **verify** takes the `.litertlm` on LiteRT-LM's CPU or, with `--backend gpu`, the GPU, and
  the `.onnx` on onnxruntime's CPU or, with `--backend gpu`, its WebGPU provider; a GPU run
  passes only when onnxruntime's profiler shows every MatMul and MatMulNBits `convert.json`'s
  audit counts in the graph on WebGPU, none elsewhere, with onnxruntime's CPU fallback off and
  the providers read again after the last text. The ONNX graph's own vectors must be unit
  length (within 0.001 of 1) before verify normalises them; the `.litertlm` runs as
  flutter_edge_ai runs it, with the engine asked to normalise, and `convert` checked the
  graph's own norms. The gate is EmbeddingGemma 2's. With the
  `convert.json` beside the file it refuses a folder whose tokenizer files are not the ones
  convert wrote, and an ONNX folder whose tokenizer gives other ids than the checkpoint's.
  `--with-base`, `--base-litertlm` and `--backend npu` are refused: there is no Google file of
  this model to compare with, and no NPU file is written.

Measured on banking77 on a Mac: every precision passed in both formats on the CPU and on the
GPU ([MEASUREMENTS.md](../MEASUREMENTS.md#bge-small-en-v15-a-decider-fine-tuned-and-exported)).
### Speech to text: Whisper

OpenAI's Whisper tiny, base and small (`openai/whisper-tiny`, `openai/whisper-base`,
`openai/whisper-small`, each at a pinned commit), or a folder holding a Whisper checkpoint,
recognised by the `whisper` type in its `config.json`. It reads a clip of up to 30 seconds
and writes what it says. Its data is speech rows, a WAV clip and its transcript
([Speech to text](tasks.md#speech-to-text-a-whisper)).

- **prepare** checks every clip and splits the rows, a `group` kept on one side.
- **tune** trains LoRA on the encoder and the decoder, merged into a plain Whisper checkpoint in
  `<output-dir>/model/`, beside `litetune.json` and `tune.json`; `convert` and `verify` take
  `<output-dir>` itself.
- **convert litertlm** writes the `.litertlm` the app is given, a two-signature LiteRT graph with
  its tokenizer, per precision, fp32, fp16, int8 and int4; **convert tflite** that graph as a
  bare `model.tflite` per precision, the same four; **convert onnx** an onnxruntime-genai folder per provider (CPU, CUDA, WebGPU)
  and precision, the same four ([A Whisper](formats.md#a-whisper-convert-litertlm-convert-tflite-and-convert-onnx)).
- **verify** scores word error rate on the held-out clips against the tuned checkpoint.
- **bundle** does not apply, and neither do LoRA files on a shared base.

A checkpoint that takes other than 80 mel bins, the app's Whisper profile, such as large-v3 or
large-v3-turbo with 128, is refused by `tune` and `convert litertlm`. Measured: tiny, base and small tuned on FLEURS Swahili and
converted to both formats in all four precisions
([MEASUREMENTS.md](../MEASUREMENTS.md#speech-to-text-whisper-on-fleurs-swahili), [Whisper](limitations.md#whisper)).

### Robot policies: SmolVLA

LeRobot's SmolVLA: `lerobot/smolvla_base`, or a policy
fine-tuned from it, such as `lerobot/smolvla_libero`, recognised by the `smolvla` type in its
`config.json`. It reads up to three camera images, the robot's state and an instruction, and
writes a chunk of actions. Its data is a LeRobot dataset rather than rows
([Your data](data.md)).

- **prepare** splits a LeRobot dataset by episode.
- **tune** runs LeRobot's `lerobot-train`, full (LeRobot's default for the policy) or LoRA,
  merged into a plain LeRobot policy in `<output-dir>/policy/` (it loads with
  `SmolVLAPolicy.from_pretrained`), beside `litetune.json` and `tune.json`; `convert` and
  `verify` take `<output-dir>` itself. It has run from `lerobot/smolvla_libero` and from
  `lerobot/smolvla_base`
  ([A SmolVLA tuned by litetune](../MEASUREMENTS.md#a-smolvla-tuned-by-litetune-from-lerobotsmolvla_base)).
- **convert litertlm** writes a LiteRT file per recipe, fp32, fp16, int8 and int4;
  **convert onnx** an ONNX graph per recipe, the same four
  ([A VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx));
  with `--npu QCS8275`, one float16 file compiled for that robot board's NPU
  ([A robot board's NPU](formats.md#a-smolvla-policy-on-a-robot-boards-npu-convert-litertlm---npu-qcs8275)).
- **verify** compares the actions offline and, on LIBERO, the tasks completed
  in its simulator ([Robot actions](tasks.md#robot-actions-a-vla-policy)).
- **bundle** does not apply, and neither do LoRA files on a shared base.

Measured: `lerobot/smolvla_libero` converted and verified, fp32, fp16, int8 and int4 with
no resolved cost in LIBERO
([MEASUREMENTS.md](../MEASUREMENTS.md#a-robot-policy-smolvla-in-libero),
[SmolVLA](limitations.md#smolvla)).

### Robot policies: GR00T N1.7

LeRobot's GR00T N1.7 policy (`groot` in its `config.json`), such as
`nvidia/gr00t17-lerobot-libero_spatial-640`, given as a local directory. It reads camera
images, the robot's state and an instruction, and writes a chunk of actions for the embodiment
its action head was trained on.

- **prepare** splits a LeRobot dataset by episode, as for SmolVLA.
- **tune** runs LeRobot's `lerobot-train` with GR00T's own defaults, full or LoRA on the action
  head's attention; a LoRA run has been made on one A100 (40 GB).
- **convert litertlm** writes four LiteRT graphs per recipe, fp32, fp16, int8 and int4: the
  token embedding, the vision tower, the language model and the action head, each compared with
  LeRobot's own module and the four chained against the policy
  ([A VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx)).
  **convert onnx** writes five ONNX graphs per recipe, the same four recipes: the three before
  the action head, then the head split into a part run once per observation and a part run once
  per denoising step, the host running the steps
  ([A VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx)).
- **verify** runs the graphs in place of the policy's action call, offline
  and, on LIBERO, in its simulator ([Robot actions](tasks.md#robot-actions-a-vla-policy)).
- **bundle** does not apply, and neither do LoRA files on a shared base or the NPU compile.

Measured: `nvidia/gr00t17-lerobot-libero_spatial-640` converted and verified, fp32, fp16, int8 and
int4 with no resolved cost on 100 LIBERO-Spatial episodes, as LiteRT graphs and as ONNX graphs,
and the four LiteRT recipes offline on a Mac's CPU and Metal GPU
([MEASUREMENTS.md](../MEASUREMENTS.md#a-robot-policy-gr00t-n17-in-libero),
[GR00T N1.7](limitations.md#gr00t-n17)).

### Robot policies: π0.5

LeRobot's π0.5 policy (`pi05` in its `config.json`), such as
`lerobot/pi05_libero_finetuned_v044`, given as a local directory. It reads camera images, the
robot's state (written into the prompt as discretized bins) and an instruction, and writes a
chunk of 50 actions by ten flow-matching steps of its action expert.

- **prepare** splits a LeRobot dataset by episode, as for SmolVLA.
- **tune** runs LeRobot's `lerobot-train` with LeRobot's π0.5 LIBERO recipe (batch 64, 30,000
  steps) and PI05Config's learning rate and schedule (2.5e-5 after 1,000 warmup steps, to
  2.5e-6), full (`--method full`, the default) or LoRA with LeRobot's own targets for π0.5: the
  action expert's query and value projections and the action and time projections. LeRobot
  sizes that recipe for a single 80 GB GPU (its `pi05.mdx`); on a 40 GB A100 the LoRA run was made at
  `--batch-size 16`, where LeRobot reported 14.08 GB of GPU memory. A LoRA run on CUDA trained
  `lerobot/pi05_libero_finetuned_v044`, and its output converted to LiteRT and ONNX and was
  verified offline against the tuned policy
  ([A π0.5 tuned by litetune](../MEASUREMENTS.md#a-π05-tuned-by-litetune-from-lerobotpi05_libero_finetuned_v044)).
- **convert litertlm** writes four LiteRT graphs per recipe, fp32, fp16, int8 and int4: the
  token embedding, the vision tower (one call per camera), the prefix (the language model over
  the cameras and the prompt, to its keys and values) and the action head (the ten steps through
  the action expert), each compared with LeRobot's own module and the four chained against the
  policy. **convert onnx** writes four ONNX graphs per recipe, the same four recipes: the three
  before the head, then one denoising step, the host running the ten
  ([A VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx)).
- **verify** runs the graphs in place of the policy's action call, offline and, on LIBERO, in
  its simulator ([Robot actions](tasks.md#robot-actions-a-vla-policy)).

Measured: `lerobot/pi05_libero_finetuned_v044` converted on a Mac's CPU in all four recipes, each
compared with the float policy offline on that Mac's CPU, its Metal GPU (LiteRT) and WebGPU (ONNX),
and on an NVIDIA L4, through LiteRT's GPU accelerator and ONNX Runtime's CUDA provider, on Linux,
and its LiteRT and ONNX int8 run in LIBERO's four suites on a Linux CPU ([MEASUREMENTS.md](../MEASUREMENTS.md#a-robot-policy-π05-in-libero),
[π0.5](limitations.md#π05)).

## Pictures

A photo that carries an EXIF Orientation is read upright. LiteRT-LM turns it before it
resizes it, and `tune`, an int4 `convert` and `verify` turn it the same way. onnxruntime-genai
opens a picture as it is stored, so an app that runs a `convert onnx` folder turns such a
photo upright before `og.Images.open`, as `verify` does.

### Gemma 4 and Nemotron 3.5 Bolt tuned on pictures

`google/gemma-4-E2B-it`, `google/gemma-4-E4B-it` and `google/gemma-4-31B-it`, and
`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `-E4B-BF16`, which NVIDIA post-trained from
the first two, can be tuned on rows that carry a picture and still take pictures after
`convert litertlm` and `convert onnx`. Each row is a prompt, the answer, and a picture beside
it, PNG or JPEG:

```json
{"prompt": "Which of these does this bean leaf show: angular_leaf_spot, bean_rust or healthy? Answer with the label only.", "target": "bean_rust", "image": "leaves/0412.jpg"}
```

```bash
litetune prepare --data rows.jsonl --output-dir split --base-model google/gemma-4-E2B-it
litetune tune --model google/gemma-4-E2B-it --data split/train.jsonl --output-dir run
litetune convert litertlm --model run/model --recipe dynamic_wi8_afp32 --output-dir conv
litetune verify --model conv/dynamic_wi8_afp32/model.litertlm --reference run/model \
                --data split/heldout.jsonl
```

- **prepare** copies each picture byte for byte as `images/<sha256>.<ext>` and keeps rows
  that share a picture in the same half of the split. It refuses a picture it cannot
  decode, a format other than PNG or JPEG, more than one picture in a row, rows with
  and without pictures in one file, and rows with pictures when `--base-model` is not
  given: pictures are used for the five checkpoints above, `LiquidAI/LFM2.5-VL-450M`
  ([below](#lfm25-vl-450m-tuned-on-pictures)),
  `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
  ([below](#smolvlm2-500m-tuned-on-pictures)), `OpenGVLab/InternVL3-1B-hf`
  ([below](#internvl3-1b-tuned-on-pictures)) and EmbeddingGemma 2 only.
  For any other model `prepare` and `tune` refuse rows with an `image`.
- **tune** trains LoRA on the text tower (the seven projections), with the vision and
  audio towers and the token embeddings frozen and checked unchanged after the merge.
  The prompt is rendered with the template the converted bundle will carry --
  `litert-community/gemma-4-E2B-it-litert-lm` at `b3ca0d2f` for E2B and Bolt E2B,
  `litert-community/gemma-4-E4B-it-litert-lm` at `f254b5ba` for E4B and Bolt E4B (both
  sha256 `02b3091a...`), and the packaged LiteRT-LM template for 31B, refused if it
  differs -- with the picture before the text, as flutter_edge_ai sends
  it, at up to 280 soft tokens per picture. That template puts blank lines around the
  picture where the checkpoint's own template does not, so a model tuned on the
  checkpoint's template would be trained on a prompt the app never sends. It runs in
  the `train-vision` environment (`train` plus `torchvision==0.29.2` and
  `pillow==13.0.0`; the Gemma 4 image processor does not load without torchvision).
- **convert litertlm** exports the tuned checkpoint with its vision encoder (litert-torch's
  `image_text_to_text` task, 280 soft tokens, `max_num_patches` 2520; for a checkpoint whose
  `config.json` has an `audio_config`, the `multimodal_lm` task with the audio encoder too) in the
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
  ([MEASUREMENTS.md](../MEASUREMENTS.md#two-more-seeds-int4-and-the-gpu)). GPU vision
  has been measured for Gemma 4 on an A100 and M5 Pro, and for EmbeddingGemma 2
  on an M5 Pro; an outside harness also measured EmbeddingGemma 2 on Intel GPUs.
  It has not been measured on phones, on Windows GPUs for Gemma 4, or on Linux
  GPUs for EmbeddingGemma 2.

The bundle keeps the sampler the exporter writes, TOP_P with top_k 64 and
temperature 1.0, as litetune's text bundles get the Gemma 4 family default from
flutter_edge_ai: an app that passes no sampler samples. `verify` sends top_k 1 in
its place, so its number is for an app that passes top_k 1 itself; for a label like
the one above, pass it. What has been measured is in
[MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b-tuned-on-pictures-beans) for E2B, and for E2B,
E4B and Bolt E2B and E4B as `.litertlm` files and ONNX folders in
[MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-and-nemotron-35-bolt-tuned-on-pictures-and-audio-clips).

### LFM2.5-VL-450M tuned on pictures

`LiquidAI/LFM2.5-VL-450M` takes the same rows and the same four commands, with its
id as `--base-model` and `--model`. What differs is the model's:

- **tune** renders each row with the template every LFM2.5-VL-450M bundle carries,
  LiteRT-LM's LFM2 template with litetune's edits (sha256 `fbb9ec40...`), which renders a
  row with a picture as the checkpoint's own template at `fc6221ca` does. It resizes every picture straight to 512 x 512
  and turns off the processor's tiling, which is what LiteRT-LM does to a picture for
  this bundle, so each picture is 256 soft tokens. LoRA covers the text decoder's
  eight LFM2 projections. The vision tower, the projector and the token embeddings
  are frozen and checked unchanged after the merge.
- **convert litertlm** exports the vision tower through litetune's own litert-torch
  extension. It moves the projector's 2 x 2 unshuffle into the encoder, so the
  encoder gives the adapter all 256 rows of a picture
  ([LiteRT-LM#3246](https://github.com/google-ai-edge/LiteRT-LM/issues/3246)).
  The bundle is read back for its `lfm2` image fields and for the rows of its two
  vision graphs, and refused when either differs.
- **convert onnx** builds the folder with onnxruntime-genai's builder, which writes a
  vision model, an embeddings model and the decoder, and sets its processor to resize
  every picture straight to 512 x 512 ([the note](notes/vlm-pictures.md#onnx)). Turn a photo
  upright by its EXIF Orientation before `og.Images.open` ([Pictures](#pictures)).
- **`--recipe int4`** runs GPTQ on the training rows with their pictures, and
  `--recipe int4-tuned` tunes on the same rows ([the note](notes/vlm-pictures.md#int4-tuned));
  the vision graphs are quantized by the exporter ([the note](notes/vlm-pictures.md#int4-on-litert)).
- Rows with a picture and a tool call, declarations or a decision are refused, as
  for Gemma 4 E2B. The model's text rows train and convert as an LFM2
  checkpoint's, tool calls through the runtime included, trained and served through
  the same packaged template ([the note](notes/vlm-pictures.md#text-rows)); a decision
  on text rows is scored on the CPU, as for every LFM2 family
  ([Every family on emotion](../MEASUREMENTS.md#every-family-on-emotion)).

Its model card gives its licence as the LFM Open License v1.0 (`lfm1.0`).
What has been measured is in [MEASUREMENTS.md](../MEASUREMENTS.md#lfm25-vl-450m-on-beans-pictures).

### SmolVLM2-500M tuned on pictures

`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` takes the same rows and the same four
commands, with its id as `--base-model` and `--model`. What differs is the model's:

- **tune** renders each row with the checkpoint's own chat template, pinned at
  `4cde9d20`, with its image part written as LiteRT-LM's FastVLM processor reads
  it. It resizes every picture straight to 512 x 512 and turns off the
  processor's tiling, so each picture is 64 soft tokens. LoRA covers the text
  decoder's seven projections. The vision tower, the connector and the token
  embeddings are frozen and checked unchanged after the merge.
- **convert litertlm** exports the vision tower through litetune's own litert-torch
  extension into a `fast_vlm` bundle at 512 x 512, with the processor's
  normalisation and the connector's pixel shuffle in the encoder, so the encoder
  gives the adapter all 64 rows of a picture. The bundle is read back for its type,
  its image fields and the rows of its two vision graphs, and refused when any
  differs.
- **convert onnx** builds a folder in litetune's own layout, typed `lfm2_vl`: a
  vision model, an embeddings model and the builder's decoder, with a processor
  that resizes every picture to 512 x 512 ([the note](notes/vlm-pictures.md#onnx-litetunes-own-layout)).
  Turn a photo upright by its EXIF Orientation before `og.Images.open` ([Pictures](#pictures)).
  The vision model's attention is onnxruntime's MultiHeadAttention; a folder whose attention
  came out as Softmax is refused, and a folder converted before 0.13.3 has to be converted again
  for it.
- **`--recipe int4`** runs GPTQ on the training rows with their pictures, and
  `--recipe int4-tuned` tunes on the same rows, as for LFM2.5-VL-450M; the vision graphs
  are quantized by the exporter.
- Rows with a picture and a tool call, declarations or a decision are refused, as
  for Gemma 4 E2B. The model's text rows train and convert with no tool calls: its
  templates do not read declarations. A decision on text rows is measured
  ([Every family on emotion](../MEASUREMENTS.md#every-family-on-emotion)).

Its model card gives its licence as Apache 2.0.
What has been measured is in [MEASUREMENTS.md](../MEASUREMENTS.md#smolvlm2-500m-on-beans-pictures).

### InternVL3-1B tuned on pictures

`OpenGVLab/InternVL3-1B-hf` takes the same rows and the same four commands, with its
id as `--base-model` and `--model`. What differs is the model's:

- **tune** renders each row with the checkpoint's own chat template, pinned at
  `014c0583`, with its image part written as LiteRT-LM's FastVLM processor reads
  it. It resizes every picture straight to 448 x 448 and turns off the
  processor's tiling, so each picture is 256 soft tokens between `<img>` and
  `</img>`. LoRA covers the Qwen2 text decoder's seven projections. The vision
  tower, the projector and the token embeddings are frozen and checked unchanged
  after the merge.
- **convert litertlm** exports the vision tower through litetune's own litert-torch
  extension into a `fast_vlm` bundle at 448 x 448, with the processor's
  normalisation and the projector's pixel shuffle in the encoder, so the encoder
  gives the adapter all 256 rows of a picture. The bundle is read back for its type,
  its image fields and the rows of its two vision graphs, and refused when any
  differs.
- **convert onnx** builds a folder in litetune's own layout, typed `lfm2_vl`, with a
  processor that resizes every picture to 448 x 448
  ([the note](notes/vlm-pictures.md#onnx-the-same-layout-at-448-x-448)). Its vision
  model's attention is onnxruntime's MultiHeadAttention, as for SmolVLM2-500M. Turn a photo
  upright by its EXIF Orientation before `og.Images.open` ([Pictures](#pictures)).
- **`--recipe int4`** runs GPTQ on the training rows with their pictures, and
  `--recipe int4-tuned` tunes on the same rows, as for LFM2.5-VL-450M; the vision graphs
  are quantized by the exporter.
- Rows with a picture and a tool call, declarations or a decision are refused, as
  for Gemma 4 E2B. The model's text rows train and convert with no tool calls: its
  templates do not read declarations. A decision on text rows is measured
  ([Every family on emotion](../MEASUREMENTS.md#every-family-on-emotion)).

Its model card names its licence as `other` (`qwen`) in its metadata and MIT in its text.
What has been measured is in [MEASUREMENTS.md](../MEASUREMENTS.md#internvl3-1b-on-beans-pictures).

### EmbeddingGemma 2 on images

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
([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-on-images-several-questions)).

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
  [On a Qualcomm NPU](formats.md#on-a-qualcomm-npu-convert-litertlm---npu)
  and writes `artifacts/int8-npu-<SoC>/model.litertlm`: Google's
  `embeddinggemma-2-text-vision-440m_Qualcomm_<SoC>.litertlm` (same revision,
  checked by its sha256) with only its compiled text encoder replaced. The vision
  encoder there is Google's own NPU build, and the embedder Google's int4 one.
  `verify --backend npu` runs it on a phone with that SoC
  ([On a Qualcomm phone](formats.md#on-a-qualcomm-phone-verify---backend-npu)); one such file has run, by hand, on a Galaxy S25
  Ultra's NPU (SM8750), measured in [MEASUREMENTS.md](../MEASUREMENTS.md).
  With `--npu PTL|LNL` the Intel files are written as described in
  [On an Intel NPU](formats.md#on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu), and `verify --backend npu` measures them.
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
  CPU ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-int8-file-on-a-macs-cpu-and-gpu-and-on-windows)); it has not
  been run with the vision encoder on a Windows or Linux GPU. It refuses a picture
  in both splits, a reference whose soft tokens for a picture differ from the
  count `tune` recorded (the engine reports none, so the file's count is not
  compared), and a `convert.json` that records another budget. Nothing litetune
  reads shows which device the vision encoder itself ran on; the manifest records
  the backend it gave the engine. On the CPU, LiteRT-LM 0.18.0 to 0.21.0 set no thread count for the vision encoder, so the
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
([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-on-images-beans)):

- One run, on beans (three options, 1,295 leaf photos, 300 held out), at 70
  vision tokens. On the 10-shot centroid decider the float32 fine-tune scored
  0.9287, the int8 file 0.9347, the int4 file 0.9413 and Google's 440m file
  0.8233. Both files' gate was inconclusive: the conversion cost per draw was
  -0.0100 to -0.0033 (int8) and -0.0167 to -0.0067 (int4), with intervals of
  ±0.016 to ±0.023 at 300 held-out rows under the interval litetune used before
  Tango's, wider than the 0.01 threshold. Their
  gain over Google's file, +0.1113 (int8) and +0.1180 (int4), was resolved in
  every draw. This was litetune's first int4 image file.
- The same int8 file was measured first with its text tower given a Mac's GPU
  and vision encoder given the CPU, and later through verify with both given the
  Mac's GPU. It was also measured on the Mac's and Windows' CPUs, and its SM8750
  file on a Galaxy S25 Ultra's NPU.
- Not measured here: 140 vision tokens, mirrored copies (one several-question
  run used them, in [MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-on-images-several-questions)),
  and flutter_edge_ai on the NPU file. Through flutter_edge_ai on a Galaxy S25
  Ultra's and a Pixel 8a's CPU the int8 file's vectors matched the host's to
  within 1.5e-7 per value, and the k=10 decider gave the host's answer on every
  held-out picture in all five draws ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-int8-file-through-flutter_edge_ai-on-two-phones)).

## Audio clips

### Gemma 4 and Nemotron 3.5 Bolt tuned on audio clips

`google/gemma-4-E2B-it` and `google/gemma-4-E4B-it`, and Nemotron 3.5 Bolt E2B and E4B, can
also be tuned on rows that carry an audio clip, and take audio after `convert litertlm` and
`convert onnx`. Gemma 4 31B's `config.json` has no `audio_config`, and it takes none. Each row is a prompt, the answer, and a clip: a WAV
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
                --data split/heldout.jsonl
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
    with clips when `--base-model` is not given or names another id of those
    families.
  - For any other model, the embedding models among them, `prepare` and `tune` refuse rows
    with an `audio`.
- **tune** trains as for pictures: LoRA on the text tower, the towers and token
  embeddings frozen and checked unchanged after the merge, the bundle's template.
  - The turn is the text and then the clip, the order flutter_edge_ai gives Gemma 4.
  - It trains one clip per forward.
  - It runs in the `train-audio` environment, whose pins are `train-vision`'s.
- **convert litertlm** exports the audio encoder and the vision encoder (litert-torch's
  `multimodal_lm` task), so that the bundle takes everything the checkpoint takes, in the
  `export-vision` environment. It reads the bundle back for its audio sections, audio markers
  and template.
- **verify** gives the reference each clip's samples through the checkpoint's
  processor. It gives the candidate the clip's bytes in the message shape the app
  sends, with LiteRT-LM's CPU audio backend; `--backend gpu` and `--backend npu`
  are refused for audio clips, since only the CPU audio backend has been measured.

**The audio tower's attention mask is checked in every run.** transformers up to 5.19.0
inverted it when Gemma 4 was loaded with `attn_implementation="eager"`, as litetune loads
it. In a spike outside litetune, the inverted mask cut an untuned E2B's
exact-match accuracy on held-out Speech Commands clips by more than half
([MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b-tuned-on-audio-clips-speech-commands)).

- transformers 5.20.0 corrected it (huggingface/transformers#49404), and litetune pins a later one.
- Before the first row, `tune` and `verify`'s reference each check that padding a clip does
  not move the tower's output at the clip's frames. If it does, the run stops.

What has been measured is in
[MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b-tuned-on-audio-clips-speech-commands):
a reference of 0.9284 on 656 held-out clips, an int8 bundle 0.0168 below it and a
float32 bundle 0.0183 below it. E4B and Bolt E2B and E4B, as `.litertlm` files and ONNX
folders, are in
[MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-and-nemotron-35-bolt-tuned-on-pictures-and-audio-clips).

## Video

Which checkpoints take video is read from their own files at the revisions litetune pins
(`inputs.video_evidence`: a `video_token_id` in `config.json`, a video section in the
processor's files, or a chat template that renders a video item), and only where the checkpoint
has a vision tower:

- **SmolVLM2-500M** (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) takes video, and litetune
  tunes, converts and verifies it on video ([below](#smolvlm2-500m-tuned-on-video)).
- **Qwen 3.5** (0.8B, 2B and 4B) takes video and is not built for it: its video processor fuses
  each two consecutive frames into one patch (`temporal_patch_size` 2; transformers 5.27.1
  `models/qwen3_vl/video_processing_qwen3_vl.py:237-243`), so frames given as pictures are not
  the checkpoint's video, and litetune has no picture path for it either.
- **Gemma 4** E2B, E4B and 31B, **Nemotron 3.5 Bolt** E2B and E4B and **InternVL3-1B** take
  video and are not built for it yet; `prepare` and `tune` refuse their rows with a video.
- **EmbeddingGemma 2**'s files say it takes video; litetune tunes it on text and pictures, and
  not on video.
- **LFM2.5-VL-450M**'s checkpoint takes no video: neither its `config.json`, its processor's
  files nor its chat template names one.

### SmolVLM2-500M tuned on video

A video is the frames the checkpoint's own video processor samples, each a picture of
[SmolVLM2-500M tuned on pictures](#smolvlm2-500m-tuned-on-pictures), with the text its
processor writes between them. The row and what `prepare` does with it are under
[Your data](data.md); the commands are the picture ones, with `split/train.jsonl` holding rows
with a video:

```json
{"prompt": "What color is the cube?", "completion": "red", "video": "clips/0001.mp4"}
```

- **prepare** decodes each clip once, with torchcodec and the machine's FFmpeg, at the frames
  the checkpoint samples (one a second, at most 64), writes them as PNG files with the text
  between them, and proves per clip that they give the input ids of the checkpoint's own video
  path. The clips are decoded 32 to a process, each batch given an hour; a batch that runs out
  names its rows. A clip torchcodec gives no length is refused naming its row, as the
  checkpoint's own sampler cannot sample it. Every later stage holds a manifest to the
  checkpoint, revision, recipe and sampling of its spec.
- **tune** trains as for pictures, one turn of every frame of the row with its text between
  them, LoRA on the text decoder only. A split of rows with a video trains up to 8192 tokens
  where no `--max-seq-length` is given, the bundle's cache, which `prepare` holds every row to.
  The run's record says which recipe its frames came from; `verify`, the GPTQ of
  `--recipe int4` and `bundle` hold the checkpoint to it.
- **convert litertlm** builds every SmolVLM2 bundle, text-only ones too, with a cache of 8192
  tokens, refuses a `--cache_length`, `--cache_lengths` or `--llm_metadata_max_num_tokens_override`
  of the caller's own, and reads it back from the metadata and the graphs' KV cache ([A `.litertlm` bundle](formats.md#a-litertlm-bundle-for-litert-lm-convert-litertlm)).
  An application that passes `max_num_tokens` must pass at least 8192, since it replaces the
  bundle's on every backend, and on the GPU outside Apple platforms it must pass 8192.
- **convert onnx** exports `vision.onnx` for up to 64 pictures in one run, its attention as
  onnxruntime's MultiHeadAttention, which onnxruntime's CPU provider runs in fp32 without a
  score matrix for the pictures of a run where the CPU reports the size of its L2 cache and
  `ORT_DISABLE_FLASH_ATTENTION` is not set, and
  checks it on 64, recording the script's peak RSS around that run
  ([An ONNX folder](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)). The
  GPTQ of `--recipe int4` refuses rows with a video for a checkpoint
  trained on none, and so do `verify` and an embedding model's `tune` and `verify`.
- **verify** gives both sides the frames as pictures of one turn with the text between them
  ([Rows with a video](verify.md#rows-with-a-video)). flutter_edge_ai cannot send such a turn
  today: it puts no text between a message's pictures.
- **bundle** writes a `video` block into the contract of a checkpoint trained on video: the
  recipe, the sampling, the text around the frames, and what the runtime needs, read from the
  bundled file itself (a `.litertlm`'s `max_num_tokens`, an ONNX folder's recorded bound), and
  refuses one that does not hold a video of the recipe.

Each frame is resized as a picture is, straight to 512 x 512, in `tune` and in the runtime,
where the checkpoint's own video path first resizes the longest edge to 512 and then stretches
the frame to 512 x 512 (transformers 5.27.1 `models/smolvlm/video_processing_smolvlm.py:158-178`),
as its picture path already differs from `tune`'s. The input ids are the checkpoint's: `prepare`
proves them per clip.

Measured on CLEVRER's descriptive questions, 307 held-out rows on clips the training never saw,
at every precision on LiteRT-LM (the Mac's CPU and GPU) and on onnxruntime-genai (CPU and
WebGPU) ([MEASUREMENTS.md](../MEASUREMENTS.md#smolvlm2-500m-on-video-clevrer)).

[formats/an-onnx-folder-for-onnxruntime-genai-convert-onnx]: formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx
[formats/lora-files-on-one-base]: formats.md#lora-files-on-one-base
[limitations/known-to-be-broken]: limitations.md#known-to-be-broken
[limitations/not-built-yet]: limitations.md#not-built-yet
[measurements/a-fifth-family-and-the-first-where-channelwise-four-bits-answered]: ../MEASUREMENTS.md#a-fifth-family-and-the-first-where-channelwise-four-bits-answered
[measurements/a-fourth-family-and-the-first-that-is-not-gemma]: ../MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma
[measurements/a-second-family-and-the-second-scorer]: ../MEASUREMENTS.md#a-second-family-and-the-second-scorer
[measurements/a-third-family-and-the-marker-the-vocabulary-did-not-know]: ../MEASUREMENTS.md#a-third-family-and-the-marker-the-vocabulary-did-not-know
[measurements/the-headline-numbers]: ../MEASUREMENTS.md#the-headline-numbers
[measurements/the-same-family-four-times-the-size]: ../MEASUREMENTS.md#the-same-family-four-times-the-size
[measurements/the-two-qwen-families-one-size-up]: ../MEASUREMENTS.md#the-two-qwen-families-one-size-up
[measurements/a-lora-on-a-4-bit-base-qlora]: ../MEASUREMENTS.md#a-lora-on-a-4-bit-base-qlora
[measurements/three-more-families-granite-41-minicpm5-and-qwen-35]: ../MEASUREMENTS.md#three-more-families-granite-41-minicpm5-and-qwen-35
[measurements/qwen35-4b-with-thinking-off]: ../MEASUREMENTS.md#qwen35-4b-with-thinking-off
[measurements/liquidai-lfm25]: ../MEASUREMENTS.md#liquidai-lfm25
[measurements/nvidia-nemotron-35-bolt-e2b-and-e4b]: ../MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b
[measurements/more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b]: ../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b
[measurements/lfm25-vl-450m-on-beans-pictures]: ../MEASUREMENTS.md#lfm25-vl-450m-on-beans-pictures
[measurements/smolvlm2-500m-on-beans-pictures]: ../MEASUREMENTS.md#smolvlm2-500m-on-beans-pictures
[measurements/internvl3-1b-on-beans-pictures]: ../MEASUREMENTS.md#internvl3-1b-on-beans-pictures
