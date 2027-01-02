# What you ship: formats, delivery, NPU targets

In reading order:

- a `.litertlm` for LiteRT-LM, one per recipe: the primary output;
- ONNX folders for onnxruntime-genai, one per execution provider (CPU, CUDA,
  WebGPU): the other format;
- a language model's task — text, structured output, a decision, FunctionGemma's
  tool calls, Gemma 4 E2B's pictures and audio clips — delivered as a LoRA file on one shared `.litertlm`
  base;
- a file compiled for an NPU: a language model's generation bundle for a Qualcomm
  NPU, for four checkpoints, an EmbeddingGemma 2 file for a Qualcomm or an
  Intel NPU, and a SmolVLA policy for a robot board's Qualcomm NPU;
- an embedding model's file: EmbeddingGemma 2 written into Google's own `.litertlm`, for
  LiteRT-LM's CPU and GPU ([EmbeddingGemma 2](models.md#embeddinggemma-2-an-embedding-model)),
  and bge-small-en-v1.5 exported from its checkpoint as a `.litertlm` or an ONNX graph;
- `towers`, which drops Gemma 4's vision and audio towers from a bundle or adds
  them;
- a speech-to-text model: a Whisper as one `.litertlm` per precision, holding a two-signature
  LiteRT graph, as that graph alone, a bare `.tflite` per precision, or as one
  onnxruntime-genai folder per provider and precision;
- a robot policy: SmolVLA as one LiteRT file per recipe for LiteRT's CompiledModel, or as
  one ONNX graph per recipe; GR00T N1.7 as four LiteRT graphs, or five ONNX graphs, per recipe;
  π0.5 as four LiteRT graphs, or four ONNX graphs, per recipe.

## A `.litertlm` bundle for LiteRT-LM: `convert litertlm`

The primary output, and the one both the README's classifier and the tool-calling
example ([below](#a-tool-calling-model-and-the-bundle-step)) make: one `.litertlm` per
recipe, under `<output-dir>/<recipe>/`, its path printed in `convert litertlm`'s
summary. The exporter writes into a staging folder; its files are moved into
`<output-dir>/<recipe>/` only where nothing is, or where `.litetune-convert-run` records the
file there as convert's own with those bytes, so re-running convert in place works and a file of
yours, a folder or a link at one of those names refuses that recipe and is kept. Beside the `.litertlm`, `source.json` names the file's sha256, the checkpoint it was
converted from and the `--base-model` it was given, which `verify` reads before it calls a difference a conversion cost
([What verify checks](verify.md)), and how the checkpoint's json-schema completions were spelled
([Structured output](tasks.md#structured-output-json-by-a-schema)); `bundle` does not ship it. An `--output-dir` inside a
local checkpoint, or a recipe folder in it that is a link, is refused: what convert writes there
would change the checkpoint it records. A `source.json` already there that is not convert's record
of the file of that name is kept, and the report says so. A checkpoint whose `tokenizer_config.json`
names a `vocab_file` that is not on this machine is not edited: the exporter is given a copy of
the checkpoint's entries, linked, with that file pointing at the `tokenizer.model` beside it. LiteRT-LM loads it natively on Android, iOS, macOS, Linux and Windows, on
the CPU or the GPU; which APIs and apps load it is under
[Load it in your app](apps.md#load-it-in-your-app). A file compiled for an NPU is a
different one: [NPU targets](#npu-targets).

**What litetune puts into it** beside the weights the recipe quantised, each
explained under [What it knows](verify.md#what-it-knows-that-a-shell-script-does-not):

- the export flags its family needs, among them the model type that gives
  FunctionGemma its tool-call channel and a chat template the runtime can
  execute; every bundle's template is checked after export to hold a LiteRT-LM
  conversation past its first message, and a bundle that does not, or could not
  be checked, says so in `convert litertlm`'s report;
- for a checkpoint `tune` trained with tool declarations, on a family with the
  runtime's tool path, the chat template that renders the declarations as training
  did, in place of the family's usual one: LiteRT-LM's own Gemma 4 template with its
  edits (Gemma 4 E2B and E4B; Gemma 4 31B carries its own, edited, with or without
  declarations; for Nemotron 3.5 Bolt E2B and E4B, edited further to
  render as Bolt's own), its Qwen 3 template, its Qwen 2.5 template with one edit,
  its Qwen 3.5 template with litetune's edits, or the LFM rule's own template
  ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime));
- for every LFM2 or LFM2.5 checkpoint, the model type `lfm2`, checked in the bundle's
  metadata after the export, because LiteRT-LM reads LFM calls only in a bundle typed `lfm2`; a Qwen 3 or Qwen 2.5 bundle
  keeps the type the exporter writes, `qwen3` or `qwen2p5`, which LiteRT-LM reads their
  calls by, and `verify` measures the tool path on no bundle typed otherwise;
- for a Qwen 3.5 checkpoint, LiteRT-LM's own `tool_call_config`,
  written into the bundle's metadata after the export, without which LiteRT-LM hands
  its calls back as text; LiteRT-LM reads it from 0.19.0 on; and
  `<|im_end|>` added to its stop tokens, which the exporter leaves out, so that a turn
  ends where the checkpoint's template ends it; `convert litertlm` refuses a bundle that
  does not carry any of these;
- for a checkpoint with a SentencePiece `tokenizer.model`, a SentencePiece
  tokenizer section rather than an HF one, with which LiteRT-LM through 0.20.0
  lost FST-constrained decoding: `tune` copies the file back beside the checkpoint and records in
  `metrics.json` whether it managed to;
- `prefer_activation_type = fp32`, which `convert litertlm` writes into every
  bundle that does not already declare one: without it the GPU text executor
  computes in F16, which in the runs measured gave `<pad>` floods and other
  invalid replies while the engine reported success. A bundle that could not be repacked
  is named in the limitations
  ([Limits on the numbers](limitations.md#limits-on-the-numbers));
- for a checkpoint tuned on pictures (Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and
  E4B, LFM2.5-VL-450M, SmolVLM2-500M, InternVL3-1B), its vision encoder, and for a Gemma 4 or
  Bolt checkpoint whose `config.json` has an `audio_config`, its audio encoder too, whichever of
  the two it was tuned on; a SmolVLM2 or InternVL3 bundle is typed `fast_vlm`, through litetune's own
  litert-torch extension ([Pictures](models.md#pictures), [Audio clips](models.md#audio-clips));
- for every SmolVLM2-500M checkpoint, text-only ones too, a cache of 8192 tokens
  (`--cache_length=8192`) where litetune's export otherwise gives 4096, read back from the bundle's
  metadata (`max_num_tokens`) and from every signature's KV cache in its graph, and refused when
  either differs; a `--cache_length`, `--cache_lengths` or
  `--llm_metadata_max_num_tokens_override` of the caller's own is refused before the export,
  since the graphs are built for `--cache_lengths` where it is set and the metadata says
  `--cache_length` or the override. The checkpoint takes video, an
  application can send a bundle anything its checkpoint takes, and its own recipe gives up to
  64 frames of 64 soft tokens and three markers each, 4,288 tokens before any text; 8192 is
  its `text_config.max_position_embeddings`. The KV cache doubles with it: 2 × 32 layers × 5
  key-value heads × 64 dimensions is 20,480 values a token (`config.json`), 167,772,160 at 8192
  tokens against 83,886,080 at 4096; how many bytes a value takes is the bundle's own KV type,
  which litetune does not read. An application that runs such a bundle on a GPU that is not
  Apple's must pass `max_num_tokens` (8192) itself: without it LiteRT-LM 0.21.0 takes a
  bundle's `max_num_tokens` there only up to 4096, and above that sizes the session from the
  prompt the engine was created with, 4096 for none (`runtime/engine/engine_settings.cc:477-495`
  at v0.21.0). `verify` passes it for rows with a video
  ([Video](models.md#video)).

**What travels beside it.** A bundle is model, contract and report, and for a
tool-calling model its declarations, because none of them can be recovered from
the file: `bundle`
([the tool-calling example](#a-tool-calling-model-and-the-bundle-step))
writes the tool declarations as `declarations.json` (it asks for `--declarations` for
every model but a decision or a structured-output model, and refuses them for
those), and a `contract.json` with
the prompt mode the model must be called in, its stop tokens, the base model and
its revision. The wrong prompt mode produces a fluent wrong answer, not an error.
For a decision model `bundle` writes the question, the options and the
calibration into the `.litertlm` itself, and only after a `verify` that passed or
was inconclusive ([Decisions](tasks.md#decisions-a-model-that-chooses-among-options)).
For a structured-output model the contract carries the schema, its digest and
what `verify` measured with the reply constrained to it
([Structured output](tasks.md#structured-output-json-by-a-schema)).
For a model trained on rows with a video, given its `--train-metrics`, the contract's `video`
says how to send it one: the recipe and the checkpoint revision it is of, the sampling, the most
frames and where the question goes, the text the recipe writes around the frames, each frame
as an image part (the bundle's `fast_vlm` processor has no video type), and for a `.litertlm`
its tokens and the `max_num_tokens` an application must pass at least, read
from the file's own LlmMetadata; for an ONNX folder, the most pictures its `convert.json` records
`vision.onnx` taking in one run. A record of another recipe than the checkpoint's video spec is
refused, and so is a `.litertlm` not built for 8192 tokens and a folder not recorded taking 64
pictures in one run ([Video](models.md#video)).

**What `verify` checks.** It runs the file on LiteRT-LM, on this machine's CPU or,
with `--backend gpu`, its GPU, against the float model on the held-out rows. In
`runtime_rendered` it first checks that the runtime renders every held-out prompt
to the reference's token ids; then it reports the conversion cost with its interval and
gives the verdict as the exit code ([Exit codes](reference.md#exit-codes)). With tool
declarations, for a family whose runtime renders them, it asks the runtime for
structured calls, with constrained decoding off, and on where the runtime applies a
grammar to the bundle: of the families on the tool path, the Gemma readers' (FunctionGemma,
and from LiteRT-LM 0.21.0 Gemma 4 and Bolt, whatever tokenizer the bundle carries). For
the others (no grammar in the runtime's reader for LFM2, Qwen 3, Qwen 2.5 and Qwen 3.5)
the grammar-on mode is reported as not measured, with why ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).
The float reference stops at the stop tokens `convert litertlm` adds to a family's
bundle (Qwen 3.5's `<|im_end|>`), as the bundle does.
A complete float reference run of an LLM is kept and reused by a later `verify` of
the same reference, rows and settings on the same host
([Where litetune keeps things](reference.md#where-litetune-keeps-things)).
For rows that give a schema it measures the candidate a second time with every
reply constrained to that schema ([Structured output](tasks.md#structured-output-json-by-a-schema)).
The conditions are under [Limits on the numbers](limitations.md#limits-on-the-numbers).

### Recipes

The recipes are
[LiteRT Quantizer](https://pypi.org/project/litert-quantizer/)'s,
applied by `litert-torch export_hf` during `convert litertlm`, and `--recipe` passes a
name litetune does not know straight through to it. litetune defines two of its
own, shipped as quantizer recipe files inside the package; what it adds
to the rest is a measurement of what each costs on your task. The costs below
were taken on litert-lm 0.16.1, the runtime 0.1.x pins, and the four-bit rows
give 0.17.1's beside them, the runtime litetune 0.2.0 – 0.3.0 pin; the `none`
and `weight_only_wf16_afp32` rows are a later run, said in the row. The two runs
differ in runtime, transport and possibly CPU; see
[MEASUREMENTS.md](../MEASUREMENTS.md#four-bits-on-litert-lm-0171) for both.

| recipe | |
|---|---|
| `none` | no quantization: float32 weights, the vision and audio encoders' too. Cost 0.0000 ±0.0050 on the CPU and on the GPU (agreement 1.000) on a gemma-3-270m-it tuned on banking77, 600 held-out rows, litetune 0.11.0 on a Mac M5 Pro; a bundle of 1,750,881,556 bytes |
| `weight_only_wf16_afp32` | litetune's own: fully connected and embedding weights cast to 16-bit float, the vision and audio encoders' too, float activations. Cost 0.0017 ±0.0050 on the CPU and on the GPU (agreement 0.998) on the same checkpoint and run; a bundle of 879,416,800 bytes. On the GPU the bundle's `prefer_activation_type=fp32` keeps activations in fp32 |
| `dynamic_wi8_afp32` | the toolchain's default; its own docstring warns quality "may suffer" |
| `weight_only_wi8_afp32` | dequantizes before compute, so slower by an unmeasured amount |
| `dynamic_wi4_afp32` | 4-bit channelwise. On 0.16.1 refused on three of the four models measured — a leaked `<bos>` on gemma-3-270m, degenerate repetition on Qwen3 and, past the gate, on 65 of 600 rows on gemma-3-1b — and on Qwen2.5-0.5B it ran all 600 and cost +0.2567, a third of the model's accuracy. On 0.17.1 the same three refused, all for repetition, and Qwen2.5-0.5B cost +0.2683 |
| `weight_only_wi4_afp32` | 4-bit channelwise, dequantised before compute. On 0.16.1 refused on all four, and always the same way: prompts that never finished; on Qwen2.5-0.5B the gate opened and one generation of 600 still hit litetune's 300 s per-prompt limit. On 0.17.1 the other three refused again, and Qwen2.5-0.5B cost +0.2500 against its float 0.7700, the transport no longer cutting a single prompt at 300 s but giving the split 300 s per prompt as one budget |
| `dynamic_wi4b32_afp32` | 4-bit in blocks of 32, the embedding table too; `int4` up to 0.13.3. Under `convert litertlm` its integers now come from GPTQ ([below](#int4-by-gptq)), and the costs in this row are round-to-nearest. Reached a score on all four; cost +0.0350 on a tuned Qwen3-0.6B, +0.0767 on a tuned Qwen2.5-0.5B, +0.0883 on a tuned gemma-3-1b and +0.3483 on a tuned gemma-3-270m on 0.16.1, and +0.0283, +0.0767, +0.0833 and +0.3650 on 0.17.1 |
| `dynamic_wi4b32_emb8_afp32` | litetune's own: those weights with an int8 embedding table and, under `convert litertlm`, an int8 output projection; `int4` and `int4-tuned`. GPTQ under `convert litertlm`, round-to-nearest in this row. +0.0550, +0.0917, +0.0883 and +0.3200 on the same four on 0.16.1, and +0.0500, +0.0833, +0.0783 and +0.4067 on 0.17.1 |

Four precision names stand for a recipe: `fp32` for `none`, `fp16` for
`weight_only_wf16_afp32`, `int8` for `dynamic_wi8_afp32` and `int4` for
`dynamic_wi4b32_emb8_afp32`: every fully connected weight int4 in blocks of 32, the embedding
table and the output projection int8 per channel (from 0.12 to 0.13.3 `int4` was
`dynamic_wi4b32_afp32`, the table and the projection int4 too;
[int4 embeddings](../MEASUREMENTS.md#int4-embeddings) measures the two tables). `int4-tuned` is
`dynamic_wi4b32_emb8_afp32` too, its weights tuned on a GPU after GPTQ
([below](#int4-tuned-gptqs-int4-tuned-on-a-gpu)). The output directory carries the name given, and
the report records it beside the recipe it stood for (`exports[].recipe` and
`exports[].toolchain_recipe`). Two names for one recipe in one sweep, `fp32`
and `none` say, export it once, under the name given first, and the report
says so (`request.merged_recipes`). A base with LoRA slots (`--lora-slots`)
takes recipe names only, from its own list; the precision names are not among them.

The vision and audio encoders of a bundle are float32 under `none`, 16-bit float under
`weight_only_wf16_afp32`, and the exporter's own int8 (`dynamic_wi8_afp32`) under every other
recipe, the int4 ones included. To give one another recipe, pass the exporter's option through
`--flag`, as in `--flag=--vision_encoder_quantization_recipe=dynamic_wi8_afp32` (or
`--audio_encoder_quantization_recipe`). `convert` reads the stored types back from the bundle:
`exports[].weight_types` counts each section's weights by operator and type, and a `none` or
`weight_only_wf16_afp32` bundle whose encoders hold another type is failed and set aside. An encoder
whose recipe you gave through `--flag` holds what you asked for: its types are counted and not
checked, the other encoder's still are, and `exports[].weight_types.detail` says which is which.

#### int4 by GPTQ

The figures in the table above for `dynamic_wi4b32_afp32` and
`dynamic_wi4b32_emb8_afp32` are round-to-nearest: every weight rounded to the
nearest of sixteen levels in its block of 32. `convert litertlm` computes the integers
of both recipes, and of `int4`, with GPTQ instead, and
exports the same layout: int4 fully connected weights in blocks of 32 with fp16
scales, the embedding table as the recipe asks, and for `dynamic_wi4b32_emb8_afp32` the output
projection int8 per channel. The runtime, the ops and the file
size do not change. How:

- **Calibration rows.** `--calibration-data`, when given; otherwise the training
  split `tune` recorded beside the checkpoint (`<output>/train_config.json` or
  `<output>/tune.json`; a relative path is read beside that file only), when it is on
  this machine. 256 rows are drawn at random (seed 0) and become the sequences
  training built from them, by training's own code: the prompt rendered with the
  chat template and the tool declarations `tune` was given, the completion tokenized
  on its own and closed with the turn's terminator. An LFM2.5-VL-450M, SmolVLM2-500M or
  InternVL3-1B row with a picture is rendered with its picture, as `tune` trained on it, and
  the language model is calibrated on that input, the picture spliced in by the
  checkpoint's own vision tower; so is a Gemma 4 or Nemotron 3.5 Bolt row with a picture, and
  one with an audio clip with its clip, by the checkpoint's own audio tower, and a SmolVLM2-500M
  row with a video with its frames, read with the recipe `tune` trained with. A checkpoint
  with neither file beside it (a base model, a checkpoint `tune` did not write) calibrates on
  general text: 2,000 paragraphs of wikitext-2's training split and 2,000 documents of the first
  shard of C4's English validation set (`en/c4-validation.00000-of-00008.json.gz`), at pinned
  revisions of `Salesforce/wikitext` and `allenai/c4`, shuffled with seed 0 and drawn from as
  above, each row the first 300 words of a paragraph or document of at least 40. An evaluation on that shard
  can hold documents the calibration read; the file named below lists them. A checkpoint whose
  prompts the runtime renders through its chat template (the prompt mode its record names; with
  no record, whether it has a chat template) takes each row through it, the first half as the
  user's turn and the rest as the reply, as the runtime renders what it is given; any other takes
  the paragraph whole, as raw text, its two halves joined again and tokenized once.
  The file is built once, in an environment of its own
  (`calibration-text`), checked against its sha256 and kept in litetune's cache under
  `calibration/`. The text is downloaded from the Hugging Face Hub on the first such convert and
  is not in the package; to calibrate on text of your own instead, or with no network, pass
  `convert litertlm` `--calibration-data FILE` (JSONL, a `prompt` and a `completion` a row). A
  file that cannot be had exports nothing for the int4 recipes and the other recipes of the run
  as before, and the reason says to pass `--calibration-data` (`convert onnx`: to run again with
  network, or where to copy the file from a machine that built it); no rows the model writes itself are used in its
  place. What the dataset cards at those revisions state: `Salesforce/wikitext` lists
  `cc-by-sa-3.0` and `gfdl` in its metadata, and its Licensing Information section names
  CC BY-SA 4.0; `allenai/c4` lists `odc-by` and adds that use is also bound by the Common Crawl
  terms of use. With a record whose split is not on this machine, or with fewer than 16 usable
  rows, the model writes up to 256 rows itself, as a LoRA base does (below), and
  `exports[].int4.generated` says so (`instead_of` names a file it had too few rows in).
  Not for a Gemma 4, Bolt, LFM2.5-VL-450M, SmolVLM2-500M or InternVL3-1B checkpoint trained on
  pictures or audio clips, whose rows the model would write as text: with no rows with their
  pictures or clips its int4 recipes export nothing (GPTQ did not finish), and with fewer than
  16 they fail (below).
- **GPTQ.** In torch, inside the export environment, layer by layer: each layer's
  input statistics are taken with the layers before it already quantised, and within a
  layer each group of weights that read one input (q, k and v; gate and up) with the
  groups before it already quantised; each weight's rounding error is spread over the columns not yet quantised, and each
  block's scale is the clip ratio (1.0 to 0.7) of least error, rounded as the
  quantizer stores it. The output projection is quantised the same way under
  `dynamic_wi4b32_afp32`; under `dynamic_wi4b32_emb8_afp32` GPTQ leaves it in float and the
  export rounds it to int8 per channel, and the check requires it stored so. When it
  shares its weights with the embedding table, it gets its own copy, because the
  embedding is exported as a section of its own and holds the table already. Under
  `dynamic_wi4b32_afp32` with `--no-externalize-embedder`, and only there, the embedding stays
  inside the language model and the lookup and the projection read one table: GPTQ leaves it tied, rounds it to nearest
  (min-max scales; in a block the readback below could not otherwise read, the
  smallest integer is set to ±1, as for every GPTQ weight) and quantises the rest, and the check below also requires the lookup to read the
  projection's integers and scales. GPTQ'd as the projection, that one table cost a tuned
  gemma-3-270m-it 0.0333 exact match more than the int8 table
  ([One table](../MEASUREMENTS.md#one-table-for-the-embedding-and-the-head)).
- **Export.** The checkpoint GPTQ wrote is exported with rules that read its
  integers back (litert-quantizer's `dequantized_weight_recovery`) instead of
  rounding them.
- **Check.** `convert` reads every fully connected weight out of the `.litertlm` and
  requires them to be the weights GPTQ wrote, one to one, value for value: each int4
  in blocks of 32, each equal to a different weight GPTQ wrote, and none GPTQ wrote
  missing. A bundle that fails, or that cannot be compared within `--timeout-s` when one
  is given, is failed and set aside.

The GPTQ step and the check have no time limit unless `--timeout-s` is given; the
exports keep theirs. While the step runs, `convert` reports each decoder layer it
finishes and the time the remaining layers would take at that pace.

GPTQ takes the fully connected weights of the module that holds the decoder layers, and
the output projection. Encoders beside it (Gemma 4's audio and vision towers, the vision
towers and projectors of LFM2.5-VL, SmolVLM2 and InternVL3) are left as
they are and counted in `exports[].int4.linears_outside_it`: a text bundle does not hold
them, and a bundle that does -- a checkpoint trained on pictures or audio, a LoRA base that
keeps its encoders -- holds them as the exporter quantizes them itself (int8 fully
connected weights in Gemma 4 E2B's vision encoder). The check then reads the encoders'
sections too, and fails an int4 weight in blocks of 32 there, which GPTQ did not write.
Layers the calibration rows never reach are rounded to
nearest on the same grid and named in `exports[].int4.layers_rounded`. Where the checkpoint's
config declares a constant the converter folds into some weights -- Granite's
`residual_multiplier`, into o_proj and down_proj -- those weights pass holding GPTQ's
integers at scales that constant times GPTQ's, and are counted in the check's `scaled`; every
other weight, and every other constant, is held to GPTQ's values exactly.

Where GPTQ cannot apply, the recipe fails, and nothing rounded to nearest is exported in its
place: a checkpoint that does not load as a causal language model; a fully connected weight
whose input width 32 does not divide; an export the readback rules are refused by; no stack of
decoder layers found; rows the model could not write, or fewer than 16 usable ones it wrote.
The check's detail and `exports[].int4.reason` say which. Rounded to nearest, block-32 int4
cost a tuned gemma-3-270m-it 0.430 exact match ([int4 by GPTQ](../MEASUREMENTS.md#int4-by-gptq)).

A GPTQ step that does not finish -- it runs out of the `--timeout-s` given, is killed,
crashes, runs out of memory or disk, cannot reach the network or a package it needs, or
leaves no readable report -- exports nothing for the recipe, rather than a rounded bundle in
its place; so does an export of GPTQ's weights that is killed or runs out of memory or disk,
which is not a refusal. The recipe's check is `could_not_check`, so is the run (exit code
4) unless another recipe failed (exit code 1), and `exports[].int4.method` is `gptq_unfinished`, with the reason. The other recipes are
exported as usual.

A block-32 weight's scales are stored as float16, so a block of very small values can be
stored with a scale of 0. LiteRT-LM 0.20.0's CPU refuses to prepare such a weight, and the
bundle does not open. After the export `convert litertlm` gives each such block whose codes
are all 0 its weight's least positive scale, or float16's least normal where the weight has
none, in the file: on the symmetric grid the quantizer writes, the block is still 0, so the
bundle computes the same weights. A block stored with a scale of 0 and a code that is not 0
fails its recipe, as does a weight laid out that way whose bytes cannot be read; a weight laid
out otherwise is not read and is named in the report.
Where it changed a scale or could not read a weight, `exports[].int4.zero_scales` names the
weights and counts their rows and blocks. Qwen3.5-0.8B has 448 such blocks, every code 0,
in its first layer's `linear_attn.in_proj_qkv`, and with them given a scale its bundle opens
on LiteRT-LM 0.20.0's CPU
([measured](../MEASUREMENTS.md#qwen-35-int4-blocks-stored-with-a-scale-of-0)). LiteRT-LM
0.21.0's CPU opens such a bundle without the change
([On LiteRT-LM 0.21.0](../MEASUREMENTS.md#on-litert-lm-0210)); the change keeps it opening
on 0.20.0.

`exports[].int4` also records the calibration source (path and sha256), how the rows
were rendered, the rows and tokens, the GPTQ step's seconds, where they went
(`phase_seconds`), its peak memory, and the bundle check. The measurements are in
[MEASUREMENTS.md](../MEASUREMENTS.md#int4-by-gptq).

A base with LoRA slots (`--lora-slots`, recipe `dynamic_wi4b32_afp32`) and its merged twin
(`--lora-slots 0`) get GPTQ's integers the same way. A base is shared by adapters of tasks it
may not know, so without `--calibration-data` it calibrates on up to 256 rows the model writes
itself (a user turn sampled where its chat template opens one, then its reply; empty ones are
dropped). With fewer than 16, or where GPTQ cannot compute its weights or the exporter refuses
them, no base is exported: none is rounded to nearest in GPTQ's place, as `convert` exports none. Given `--calibration-data`, the union of the
training splits of the tasks its adapters are for had the lowest cost of the sources measured or
was within noise of it; the merged twin of a tuned checkpoint calibrates by default on the split
`tune` recorded. On Gemma 3 and FunctionGemma, exported through litert-torch's
builder, the embedding lookup and the output projection share one table, which stays rounded
to nearest so it is stored once; GPTQ computes every other fully connected weight, and the
bundle check matches q, k and v, which the builder stores as one weight, row by row, and
requires every embedding lookup to read the shared table as the output projection does: the
same int4 integers and scales, blocks of 32, no zero points, which the symmetric grid has none
of. A Gemma 4
E2B base, which carries its encoders, gets GPTQ on its language model, as a checkpoint
trained on pictures does. `int4` in the base's
JSON records how its weights were made. The measurements are in
[MEASUREMENTS.md](../MEASUREMENTS.md#int4-bases-by-gptq).

#### int4-tuned: GPTQ's int4, tuned on a GPU

`--recipe int4-tuned` makes `int4`'s file: the same recipe (`dynamic_wi4b32_emb8_afp32`), the same
layout, the same runtime. What it changes are the scales, the norms and the biases, trained
toward the float model's answers:

- **GPTQ first.** The integers are GPTQ's, from the same calibration rows as `int4` (above),
  and they are kept.
- **Then the tuning.** On a GPU, the parts that are not integers are trained: one gain on
  every block's scale, the norms' weights, and the bias of a layer that has one. The teacher
  is the float checkpoint itself, on rows of the same split, drawn apart from GPTQ's: up to
  768 to fit and 96 held back (an eighth of the rows, for a smaller split; fewer than 64 and 8
  is no tuning). The rows are held back from the tuning, not from GPTQ. The loss is
  KL(float || int4) of the next-token distribution over the whole vocabulary, at every token of
  a row but the last, so no label is read. A checkpoint whose GPTQ calibrates on pictures
  (LFM2.5-VL-450M, SmolVLM2-500M, InternVL3-1B) is tuned on its rows with the picture: the
  language model gets the row's embeddings with the picture spliced in by the float model's own
  vision tower and projector, for teacher and student alike, and the KL is taken from the
  picture's last soft token on. The schedule is 160 steps at 2e-4, then 240 at
  1e-4, batch 8. The step kept is the one whose held-back KL is least, and the 10% below and
  the KL the record reports are measured on those same rows: they are the kept step's own, not
  a measurement on rows the choice did not see. The student computes as
  LiteRT-LM's CPU does: its inputs dynamic int8 a row, as XNNPACK makes them, its scales in the
  format the bundle stores. It reads the token table and the output projection as the file
  stores them: int8 per channel in a `.litertlm`, and on ONNX the exporter's 8 bits in blocks
  of 32 with zero points (k_quant, for the builder and mobius alike) for the projection and for a table
  that shares it, which the write step then requires the CPU folder's projection to hold, code
  for code (`student_table`, `student_head`). Gemma 4's and Nemotron 3.5 Bolt's token table,
  which mobius' embedding graph stores at 8 bits in blocks of 32 apart from the projection, is
  read rounded the same way; their per-layer table is computed in float. A table the folder
  keeps in float (a decoder's own, or the embeddings graph of LFM2.5-VL, SmolVLM2 and
  InternVL3) is computed in float too, and the record names what is (`student_in_float`). A
  norm that takes more than its input (Qwen 3.5's gated norm) is
  left as it is, and the record lists it.
- **Kept only if it helps.** If the held-back KL does not fall by at least 10%, nothing is
  exported for the recipe, and the report says why: `int4` is that file already. The recipe's
  check is then unchecked, and the run exits as for any recipe that made no file.
- **Check.** The tuned weights are still on the grid -- the same integers at other scales --
  so the export reads them back, and the bundle check holds the bundle's fully connected
  weights to the tuned checkpoint value for value, as it holds `int4` to GPTQ's. The norms and
  biases are written into the checkpoint the exporter reads, each under the key whose values
  and name are its own; one that no key is its own of stops the recipe, before the tuning
  starts. The bundle check does not read them.

It needs a GPU, CUDA or a Mac's through MPS, with free memory for the float language model,
and memory on the machine for the whole float model besides, which loads on the CPU first.
Without a GPU, `int4-tuned` is refused with the reason before anything runs, and so is every
recipe of that run; `--recipe int4` makes the GPTQ file without one. It is for a language
model's checkpoint. A LoRA base, `--npu`, an embedding checkpoint and a VLA policy are refused
(a SmolVLA policy's `int4` is tuned already where there is a GPU), and so is
`--no-externalize-embedder`, whose output projection shares the table every lookup reads. Like
GPTQ, the tuning has no time limit unless `--timeout-s` is given, and `convert` reports its
progress. `exports[].int4.tuning` records the device, the steps, the step kept, the KL before
and after, and what was trained, whether or not the tuning was kept. The measurements are in
[MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-language-models), and those of checkpoints
tuned on pictures under
[Three picture models](../MEASUREMENTS.md#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b).

A `convert litertlm` or `convert onnx` with `int4` or `int4-tuned` that is stopped part way
(a machine that goes away) and run again with the same command and the same `--output-dir`
does not redo what it finished. GPTQ's result is reused where the earlier attempt finished it
for the same inputs: the checkpoint's files, the calibration rows and the pictures or clips
they name, the step's settings, litetune's version and the environment it runs in. A changed
input runs GPTQ again. The tuning saves its state at each check
of the held-back rows and continues from the last one, to the result an uninterrupted run
gives. Both are kept under `_litetune-int4-gptq/resume/` in the output directory. The check's
text says when either was used, and so does the record: `exports[].int4.resume` for GPTQ under
`convert litertlm`, and the tuning's `resumed_from_step`.
A convert whose `int4` and `int4-tuned` recipes all pass (or whose tuning ran and gained too
little) removes the checkpoints and the state kept there, its own and any an earlier run left for
other inputs; any other ending, whatever stopped it, and a convert with neither recipe, leaves
them for the rerun, and removing
`_litetune-int4-gptq/resume/` frees that space.
GPTQ itself is not resumed part way through its layers. One output directory serves one
convert at a time.

With `--npu` (an LLM checkpoint) the default is `dynamic_wi8_afp32`, then
A16W8 static quantization; `--recipe int8` or `--recipe dynamic_wi8_afp32` says
the same. `--recipe int4` asks for w4a16: stage 1 exports int4 channelwise
weights on the fully connected layers and int8 elsewhere, under int16 activations.
That the compiled bundle's fully connected weights are 4-bit is not checked; the
one built for SM8750 on 2026-12-08 was 325,994,287 bytes against 460,113,711 for
the int8 bundle of the same checkpoint. Its report carries,
as a limitation, what one run of it showed: on 2026-12-08 a gemma-3-270m-it
tuned on banking77 compiled for SM8750, and on a Galaxy S25 Ultra 431 of its 600
held-out generations were degenerate, at about 1 s a row against 70 ms for
int8; verify stopped at its smoke check, so no accuracy cost was scored, and
`verify --backend npu` measures each bundle built this way. Block-wise int4 is not built: a block-wise
stage 1 stopped litert-torch-nightly 0.10.0.dev20260926 with a reshape error, and it is not
expressible without patching it. One precision per run. `fp32` and `fp16` are
refused: the path is litert-torch's Qualcomm A16W8 one, whose vendor config sets
`allow_float_operations: False`, and a float stage 1 has not been tried through
it. Any other recipe is refused too.

`--recipe` has no default. A sweep of one is not a comparison. **At four bits
rounded to nearest, on litert-lm 0.16.1, every model measured here lost accuracy the
sample resolves, and how much does not follow from its family or its parameter count:
3.50 points on Qwen3-0.6B, 7.67 on Qwen2.5-0.5B, 8.83 on Gemma 3 1B and 34.83 on
the 270M** — see [MEASUREMENTS.md](../MEASUREMENTS.md) for the intervals, the
refusals and what those numbers do not establish. With GPTQ's integers, on
LiteRT-LM 0.20.0, five tuned models lost from 0.0017 to 0.0217, none resolved, where the
same checkpoints rounded lost from 0.0283 to 0.4700, every one resolved
([int4 by GPTQ](../MEASUREMENTS.md#int4-by-gptq)).

## A tool-calling model, and the bundle step

FunctionGemma 270M, called with tools your application renders into every prompt
— the first row under [Your data](data.md#your-data) has that shape. When the runtime
renders the tools instead, see
[Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime).

```bash
# 1. Validate and split the data. Seconds.
#    Without --tokenizer (or --base-model) it cannot measure token lengths, so it
#    splits the file and exits 4 — "could not check" — rather than implying the rows all fit.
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

# 4. Compare the converted model with the float model it came from.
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
  runtime](tasks.md#tool-calling-through-the-runtime) says what the file may hold.
- `<commit-sha>` is a Hugging Face Hub commit of `google/functiongemma-270m-it`:
  step 2 trains from it and step 5 records it, so the bundle names the weights it
  started from. `main` and the other branch names litetune knows (`master`,
  `develop` and the like, or `refs/heads/…`) are refused, and a revision that is
  not a full commit sha is recorded as a weaker pin; see `--base-model-revision`
  under [Other flags](reference.md#other-flags-that-decide-something).
- `bundle` records every file it writes, with its sha256, in `.litetune-bundle-run` in
  `--output-dir`. A rebuild there replaces or removes only files that record names with those
  bytes; a link, a folder, an edited file, or anything else at a name it writes is refused before
  anything is written, naming the paths. Files beside the bundle that it does not write are left
  alone. A folder from a bundle made before the record existed is refused at the names it holds:
  rebuild into a new folder. A run stopped part way records what it was putting in place, so it
  can be run again in the same folder. A `--model`, `--adapter` or `--declarations` inside
  `--output-dir` is refused: bundle into another folder.

## An ONNX folder for onnxruntime-genai: `convert onnx`

```
litetune convert onnx --model ./tuned/model --train-metrics ./tuned/metrics.json \
                 --recipe fp16 --recipe int8 --output-dir ./onnx
litetune verify --model ./onnx/cpu-int8 --reference ./tuned/model --data ./data/heldout.jsonl
litetune verify --model ./onnx/webgpu-fp16 --reference ./tuned/model \
                --data ./data/heldout.jsonl --backend gpu
```

- **Writes** one folder per recipe and execution provider, `onnx/<provider>-<recipe>/`
  (`cpu-int8`, `cuda-fp16`, `webgpu-int8`, ...), laid out the way onnxruntime-genai's model
  builder lays it out: `genai_config.json`, `model.onnx`,
  `model.onnx.data`, the tokenizer files and the chat template (and, for a picture model,
  `vision.onnx`, `embeddings.onnx` and the processor's config), plus a `convert.json` with
  every file's sha256. That folder is what `og.Model(folder)` loads, and the layout
  flutter_edge_ai's ONNX package reads; no folder has been run in flutter_edge_ai. A folder
  that already exists is not written over.
- **A `webgpu-fp16` or `webgpu-int8` folder adds up in float32.** Its `genai_config.json`
  sets the WebGPU provider's `enableMatmulFp32Accumulation` to `"1"` in every session, which
  the builder does not write. Without it, MatMul, Gemm and MatMulNBits add up float16 inputs in
  float16. Measured on an Apple Silicon Mac's GPU against the float32 model on 1,000 rows,
  on Qwen2.5-0.5B-Instruct, LFM2.5-350M, LFM2.5-230M, LFM2-700M and Gemma 3 270M: with it,
  fp16 and int8 folders answered differently from the float model on fewer rows on all five
  (Qwen2.5-0.5B-Instruct's fp16, 17 rows without it and 2 with it). An fp32 folder adds up in
  float32 already, and an int4 folder is left without it: with it, int4 folders answered
  differently from the float model on 177, 55, 147, 46 and 283 rows where they had on 175, 58,
  158, 49 and 284, a change small against how far int4 is from the float model, with no
  interval measured. On Qwen2.5-0.5B-Instruct the key cost prefill 3,694 → 3,452 tokens/s at
  int4 and 4,348 → 3,875 at fp16 (−10.9 %); int8's speed was not measured.
- **Built by** onnxruntime-genai 0.20.0's model builder, in an environment of its own
  (`onnx-export`: torch 2.16.0, transformers 5.27.1, onnxruntime 1.32.0); Python 3.12–3.14.
  For SmolVLM2-500M and InternVL3-1B, which the builder has no model for, it builds the
  decoder and litetune writes the rest in its own layout (*Families*, below). Gemma 4 and
  Nemotron 3.5 Bolt are built by Microsoft's mobius exporter (v0.2.0, commit `fe7043a1`) in an
  environment of its own (`onnx-mobius`: torch 2.15.0, transformers 5.27.1, onnxruntime 1.32.0),
  into the folder onnxruntime-genai loads as `gemma4`: `decoder/`, `embedding/`,
  `vision_encoder/` and, for a checkpoint whose `config.json` has an `audio_config`,
  `audio_encoder/`, with the processors the runtime reads a picture and a clip with. Its
  `int8` and `int4` quantize the decoder layers after the float export (onnxruntime's
  MatMulNBitsQuantizer, blocks of 32), with the output projection and the token and
  per-layer embedding tables at 8 bits; the vision and audio towers stay float.
  Building needs no GPU.
- **One folder per provider.** The builder names the execution provider in `genai_config.json`,
  which opens the session there, and builds a different graph for each. Two cross-provider runs
  were tried, both gemma-3-270m-it on a Mac (2026-12-08): a folder built for the CPU failed to
  load on WebGPU, and one built for WebGPU failed at its first token on the CPU. No other pair
  was tried. The providers are onnxruntime's CPU, CUDA and
  WebGPU. DirectML, TensorRT-RTX, QNN and OpenVINO are not built: the builder has no QNN or
  OpenVINO target, and litetune has not run the other two.
- **Recipes:** `fp32`, `fp16`, `int8`, `int4` and `int4-tuned`, and no default; every recipe is built for
  every provider it works on, and no flag builds fewer: `--recipe fp32` writes `cpu-fp32` and
  `webgpu-fp32` (LFM2.5-2.6B's `cpu-fp32` alone is 10,840,506,669 bytes). `int4` is the builder's k_quant, not GPTQ: every
  `MatMul` 4 bits in blocks of 32 with a zero point each, and the lm_head, which the embedding
  lookup reads too, 8 bits in blocks of 32 with a zero point each
  (`--extra_options algo_config=k_quant_last`). In a research run outside litetune it cost
  gemma-3-270m-it less than the builder's default int4, resolved, on the CPU, CUDA and WebGPU, and
  Qwen2.5-0.5B-Instruct no difference that 600 rows resolve. `int4-tuned` is the same graph
  with its integers by GPTQ on the builder's grid (4 bits, blocks of 32, a zero point each),
  tuned on a GPU as for a `.litertlm` ([above](#int4-tuned-gptqs-int4-tuned-on-a-gpu)), the
  student's inputs int8 in blocks of 32 as onnxruntime's CPU provider computes MatMulNBits.
  A weight the builder keeps in float at every precision (Qwen 3.5's linear-attention gates,
  `in_proj_a` and `in_proj_b`) is left out of GPTQ and the tuning, as the folder computes it.
  The CUDA and WebGPU folders hold the same tuned values; the tuning does not model their
  arithmetic, and their checks say so. The
  builder builds `int4`'s graph, and convert writes the tuned codes, scales, zero points, norms
  and biases into it. Each tuned weight goes to the 4-bit node whose weights it is, found by
  value, and each norm and bias to the initializer holding its float value; convert then loads
  the folder again and reads every one back exactly. A tensor it cannot place, or a decoder
  layer's 4-bit node with no tuned weight, stops the folder. The lm_head and the embedding
  table stay as the exporter stores them; the student reads the lm_head as its 8 bits
  (onnxruntime's own quantizer, run on that one weight), and a CPU folder whose lm_head codes
  differ from the student's is failed. The CUDA and WebGPU folders store their lm_head in
  float16 scales of their own, and their lm_head codes are not compared. One GPTQ run and one tuning serve every
  provider. Two pairs are not built, each with its reason in the report:
  `cuda-fp32`, because the builder's CUDA fp32 graph does not load (it declares KV-cache
  outputs nothing produces), and `cpu-fp16`, because onnxruntime's CPU provider fails while it
  decodes. What a recipe costs is verify's to say; none is refused for it.
- **Families:** gemma-3-270m and gemma-3-1b (Gemma 3 text), FunctionGemma 270M, Qwen3-0.6B
  and Qwen3-1.7B, Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, LFM2.5-230M, -350M,
  -1.2B-Instruct, -1.2B-Thinking, -1.2B-JP, -1.2B-JP-202606 and -2.6B, LFM2-700M, -2.6B and
  -2.6B-Exp, Qwen3.5-0.8B, -2B and -4B, MiniCPM5-1B, Granite 4.1 3B, LFM2.5-VL-450M,
  SmolVLM2-500M and InternVL3-1B, Gemma 4 E2B, E4B and 31B and Nemotron 3.5 Bolt E2B and E4B
  (text, pictures and, where the checkpoint takes them, audio clips), from a local directory,
  each checked against its own `config.json`. An LFM2.5-VL-450M folder also holds the vision and embedding
  models and a processor that resizes every picture to 512 x 512, as `tune` trained on it
  ([the note](notes/vlm-pictures.md#onnx)). A SmolVLM2-500M folder holds the same, built in
  litetune's own layout and typed `lfm2_vl`, since the builder has no SmolVLM2 model
  ([the note](notes/vlm-pictures.md#onnx-litetunes-own-layout)), and an InternVL3-1B
  folder likewise, with a processor at 448 x 448. A SmolVLM2-500M folder's `vision.onnx` is
  exported for up to 64 pictures in one run, where InternVL3-1B's takes 16, since
  onnxruntime-genai runs every picture of a prompt through it at once and a video of the
  checkpoint's recipe gives up to 64 frames. Its attention is onnxruntime's
  `com.microsoft.MultiHeadAttention`, one node a layer, which the WebGPU plugin runs on the GPU
  and onnxruntime 1.32.0's CPU provider in fp32, as a CPU folder's is, in blocks, without a
  score matrix for each picture, where the CPU reports the size of its L2 cache and
  `ORT_DISABLE_FLASH_ATTENTION` is not set (`multihead_attention.cc:206-221`); otherwise it
  holds one, pictures × 12 heads × 1024 × 1024 in fp32 for SmolVLM2, for each layer as it runs
  (`attention_cpu_base.h:144-145`). A graph whose
  attention came out as Softmax is refused, since it holds every layer's scores for all the
  pictures of a run. `convert onnx` checks two different pictures in one batch against each
  alone, runs it once on 64, and records the rows and the script's peak memory in its report
  ([Video](models.md#video)); InternVL3-1B's parts run the batch check too. Refused with the reason: a checkpoint trained
  with tool declarations of a model litetune records no tool path for ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime) lists those it does),
  Qwen3-8B and Qwen3.5-9B, -27B and -35B-A3B (not built at those sizes), Gemma 4 26B-A4B and 12B
  (not built through mobius here), EmbeddingGemma 2 (a bge-small-en-v1.5 fine-tune is exported as
  an embedding graph instead, [below](#an-embedding-model-exported-bge-small-en-v15)), decision
  checkpoints, LoRA adapters and a checkpoint trained on pre-rendered prompts.
  `convert litertlm`'s own flags are not `convert onnx`'s: its parser rejects them.
- **MiniCPM5's tokenizer.** onnxruntime-extensions matches a pre-tokenizer pattern's
  alternatives against the ones it knows and hands the rest to `std::regex`, which has no
  `\p{N}`, so MiniCPM5's `\p{N}+` does not compile (`bpe_utils.hpp`, ff54fe1): the folder would
  not load. convert writes that one pattern as
  `\p{N}{1,3}` in the folder's `tokenizer.json`, which makes the pre-tokenizer the Llama 3 one
  onnxruntime-extensions knows, and refuses a MiniCPM5 whose pre-tokenizer is not the one
  measured. The rewrite gives the checkpoint's own ids under transformers on all 172,784 texts
  tried (every vocabulary entry, banking77's 13,069 texts, every numeric code point alone and in
  runs, 20,000 random strings), and onnxruntime-genai gives them on all but 53, a NUL and digits
  of scripts such as Tangsa and Kaktovik, as it does on an unchanged Qwen2.5 tokenizer (323 of
  193,889).
- **The folder's template.** onnxruntime-genai renders a chat template with
  onnxruntime-extensions' minja, which is not Jinja2: it has no `upper` or `replace` filter,
  writes a float through `string` as `2.500000`, answers `'text' in a_string` false whatever
  the string holds, and rewrites the tools it hands a template unless the template names them
  raw. convert writes the folder's template so that minja renders it as transformers renders
  the checkpoint's: the filters as macros of the same name, each `'text' in name` test as a
  `split` test, and for FunctionGemma a comment that makes the tools reach it unchanged and each
  `dictsort` loop over keys sorted as Jinja2 sorts ASCII keys (minja's own is case-sensitive). It
  writes nothing into a template it cannot write whole, and fails the folder instead. One
  difference stays: a float of magnitude from 1e15 up to 1e16 in a call's arguments, which minja writes in
  exponent form (`1e+15`) where Python writes `1000000000000000.0`. Every
  folder's probe then renders a set of conversations both ways (several turns, think blocks,
  long numbers, and for a family with a tool path, declarations, calls and their results) and
  publishes the folder only when every one gives the same text and ids. Those are rendered with
  the generation prompt added; the folder's side is given no template variables, and the
  transformers side the thinking setting the checkpoint trained with. A MiniCPM5 or Granite folder is given no declarations: litetune records no tool path
  for either, and an app that passes tools to one gets a template nothing here rendered.
- **FunctionGemma.** Its `config.json` says `gemma3_text`, as Gemma 3's does, so convert reads
  which it is from the checkpoint's `litetune.json` (`tune` writes it) or from `--base-model`.
- **Tool calls.** A checkpoint `tune` trained with tool declarations converts where litetune
  records a tool path for the checkpoint: FunctionGemma, Qwen2.5, Qwen3, Qwen 3.5 and the LFM2
  and LFM2.5 sizes [Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)
  names, LFM2.5-VL included. verify then measures the folder on the tool path, each prompt rendered
  with the declarations by the folder's template and each reply read by the family's call
  format. onnxruntime-genai parses no calls and builds no grammar from declarations, so the
  app reads the calls out of the text, and verify measures one mode, with the grammar off.
  It reads a reply decoded with its special tokens kept; an app gets that text by setting the
  tokenizer option `skip_special_tokens` to `false`. With the default, `true`, LFM2-700M's
  and LFM2.5-VL-450M's call markers are dropped from the text.
- **Qwen 3.5.** A checkpoint `tune` wrote names its class `Qwen3_5ForCausalLM`, and
  onnxruntime-genai 0.20.0's builder takes Qwen 3.5 only as `Qwen3_5ForConditionalGeneration`,
  so convert starts the builder with the class renamed in the config it loads, in memory; the
  checkpoint's files are not changed. Every Qwen 3.5 folder is built without the
  multi-token-prediction head (`exclude_mtp=true`), which a tuned checkpoint does not carry.
  A folder carries no template variables: onnxruntime-genai 0.20.0 takes them from the app alone,
  as the tokenizer option `chat_template_kwargs`, so an app that does not set it renders the
  4B's template with thinking on. For a 4B that `tune` trained with thinking off, where the
  builder copied the 4B's published template byte for byte, convert writes the 0.8B's template
  into the folder: it differs from the 4B's only in the generation prompt, which it ends with a
  closed think block, and it renders the 4B's prompts as they were trained. `convert.json`
  records that as a check. Any other template, and a 4B with thinking left on, keeps the
  template the builder wrote, and the probe then says whether it renders as training did.
  verify stops the reference at `<|im_end|>`, where the folder stops. The template renders an
  earlier assistant reply without the think block its generation prompt began that reply with
  (an empty one when thinking is off), so an app that appends each new turn to the ids it has
  already fed feeds a history that rendering the whole conversation does not produce;
  `convert.json` says so, and verify measures single-turn prompts. A home folder of one name,
  `/root` on Linux, counts as named in a folder only where a path below it follows: Qwen 3.5's
  vocabulary has the token `/root`.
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
  onnxruntime-genai on the provider the folder names, as the candidate, against the same
  float reference as a `.litertlm`. A `cpu-*` folder takes `--backend cpu`, a `cuda-*` or
  `webgpu-*` folder `--backend gpu`; the other way round is refused, and so is a `cuda-*` folder
  on macOS, where onnxruntime-genai-cuda publishes no wheel. CUDA runs in an environment of
  its own (onnxruntime-genai-cuda 0.20.0, onnxruntime-gpu 1.32.0 and the CUDA 13 libraries
  from PyPI), WebGPU in one of its own, the CPU's pins plus the `onnxruntime-ep-webgpu` 0.6.0
  plugin. Where the
  work ran is read as for a `.litertlm` on the GPU: the kernel's GPU time for the process on
  macOS, `nvidia-smi` listing it on Linux. onnxruntime names no adapter, so on Linux a WebGPU
  run first asks Vulkan for its devices and is refused when it lists none but a software one
  (Mesa's llvmpipe; on Ubuntu with an NVIDIA GPU, install `libnvidia-gl-<driver version>` and
  libegl1), and nvidia-smi counts for WebGPU only when Vulkan lists exactly one GPU and it is
  NVIDIA's. On Windows litetune does not read where an onnxruntime run worked, so a CUDA or
  WebGPU folder verified there is never recorded as observed on the GPU. The convert probe loads
  each folder on the CPU with its providers cleared; it does not load a GPU folder on its
  provider, which is verify's to do. Decoding is greedy, every search setting of the folder pinned to its greedy value,
  the prompt rendered by the folder's own template and tokenizer and checked token for token
  against transformers', and the generated ids decoded by the reference's own call, because
  onnxruntime-genai's decoder drops special tokens. A row with a picture goes through the folder's
  own processor, for a folder that has a vision model. `--backend npu`, decision and embedding
  checks are refused for a folder, and so are pictures for a folder without a vision model and
  declarations for a family litetune reads no calls of. Rows that give a schema are scored
  `json-schema` with no constrained run, which is LiteRT-LM's only; no structured-output
  folder has been measured.
- **Measured:** banking77 fine-tunes of gemma-3-270m-it and Qwen2.5-0.5B-Instruct, 600
  held-out rows: fp32 gave the reference's text on every row, int8's cost did not resolve
  on either ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)).
  Banking77 fine-tunes of LFM2.5-350M, LFM2.5-230M, LFM2-700M and LFM2.5-2.6B on the CPU:
  fp32 gave the reference's answer on every row; int4 cost LFM2.5-230M +0.0367 and
  LFM2.5-2.6B +0.0183, both resolved, and every other int8 and int4 cost did not resolve
  ([MEASUREMENTS.md](../MEASUREMENTS.md#liquidai-lfm25),
  [More LiquidAI checkpoints](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)).
  SmolVLM2-500M and InternVL3-1B tuned on beans pictures, `cpu-int8` on 300 held-out
  pictures: neither cost resolved
  ([MEASUREMENTS.md](../MEASUREMENTS.md#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b)).
  Per provider, two other
  fine-tunes of gemma-3-270m-it and Qwen2.5-0.5B-Instruct, on WebGPU on a Mac and on CUDA and WebGPU on an NVIDIA T4 under
  Linux: fp32 on WebGPU gave the reference's text on every row, fp16 and int8 cost nothing
  resolved, and int4 cost gemma-3-270m-it 0.35 to 0.36 everywhere and Qwen2.5-0.5B-Instruct
  0.02 to 0.03
  ([MEASUREMENTS.md](../MEASUREMENTS.md#onnx-folders-per-execution-provider)).
  Banking77 fine-tunes of Qwen3.5-0.8B, -2B and -4B, 300 held-out rows, on a Mac's CPU and
  WebGPU and, tuned again, on CUDA on an NVIDIA A100: fp32 on the Mac and fp16 on CUDA gave the
  reference's text on every row, and the one cost that resolved is int4's on the A100's 0.8B,
  +0.0267 ([MEASUREMENTS.md](../MEASUREMENTS.md#qwen-35-as-onnx-folders)).
  Banking77 fine-tunes of MiniCPM5-1B and granite-4.1-3b, 600 held-out rows: fp32 gave the
  reference's answer on every row; MiniCPM5's int4 cost 0.027 to 0.033 and its CPU int8
  0.0083, resolved, and its `int4-tuned` folders a cost that does not resolve; none of
  granite's costs resolved. On the tool path, 640 held-out rows of `google/mobile-actions`: a
  FunctionGemma tool-call fine-tune scored as the float model at fp32 and int8 on a Mac's CPU and
  WebGPU and at fp16 on CUDA, int4 cost it 0.17 and 0.18 and `int4-tuned` 0.0156, all three
  resolved; tool-call fine-tunes of Qwen2.5-0.5B-Instruct, Qwen3-0.6B, LFM2.5-350M and
  LFM2-700M on the CPU cost nothing that resolves
  ([MEASUREMENTS.md](../MEASUREMENTS.md#minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders)).
  `int4-tuned`, on banking77 fine-tunes of
  gemma-3-270m-it and Qwen2.5-0.5B-Instruct on a Mac's CPU, cost neither anything that 600
  rows resolve, where `int4` cost them 0.0817 and 0.0283, both resolved; on Qwen3.5-0.8B
  both cost 0.0100, neither resolved on 300 rows
  ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-language-models)); nor did LFM2.5-VL-450M's
  `cpu-int4-tuned` folder, tuned on beans pictures, on 300 held-out pictures
  ([MEASUREMENTS.md](../MEASUREMENTS.md#lfm25-vl-450m-on-beans-pictures)).
- **Windows:** `convert onnx` and `verify` of its CPU folders run on Windows x64, unlike
  `convert litertlm`: every pin of their environments installs there. CUDA and WebGPU folders
  are not refused on Windows, and none has been run there. On a Panther Lake
  laptop under Windows 11 with Python 3.12, a tuned gemma-3-270m-it converted at fp32 and
  int8 and both folders verified on 20 held-out rows
  ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-checkpoints-as-onnx-folders)). The folder is
  not byte-identical to one built on a Mac: the rotary tables the builder computes differ
  by at most one float32 step, and 146 of an int8 folder's 435,814,400 quantized weight
  bytes by one quantization step. On those 20 rows the Windows int8 folder answered one
  row differently from the Mac's.

## An embedding model exported: bge-small-en-v1.5

A `BAAI/bge-small-en-v1.5` fine-tune ([the model](models.md#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint))
has no published file to graft into, so both `convert` formats export the checkpoint itself,
in fp32, fp16, int8 and int4 unless `--recipe` names fewer. Every precision lands in
`<output-dir>/<precision>/` beside a `convert.json` (the checkpoint's and the file's sha256, the
versions, the parity below), and a folder that already exists is not written over.

```
litetune convert litertlm --model ./tuned/model --output-dir ./artifacts
litetune convert onnx --model ./tuned/model --recipe int8 --output-dir ./onnx
litetune verify --model ./onnx/int8/model.onnx --reference ./tuned/model \
                --data ./data/heldout.jsonl --backend gpu
```

- **`.litertlm`**: LiteRT-LM's generic embedding model, read by its `EmbeddingEngine`: a token
  table, a text encoder with a signature for each input length 16, 32, 64, 128, 256 and 512, and
  the checkpoint's `tokenizer.json` with no truncation; the bundle's input limit is 512 tokens,
  and the engine refuses a longer text. Exported by litert-torch and packed by the LiteRT-LM
  builder in the `export` environment. The recipes are the language models' own:
  `weight_only_wf16_afp32` (fp16), `dynamic_wi8_afp32` (int8) and `dynamic_wi4b32_afp32`
  (int4), the token table included. int4's encoder weights are GPTQ's, computed
  on up to 256 seeded training rows (all of them when there are fewer), and the file is refused unless every one of its 72 int4 weights
  reads back equal to GPTQ's.
- **ONNX**: one `model.onnx` with no external data and the tokenizer files, from `input_ids` and
  `attention_mask` to `sentence_embedding` with the CLS pooling and the normalisation in the
  graph, exported by `torch.onnx` at opset 18. fp16 stores the larger initializers in float16
  read through a Cast, so every operator still computes in float32; int8 and int4 write each
  weight's MatMul as `MatMulNBits` in blocks of 32 (int4 rounded to nearest). The tokenizer files
  carry no truncation and a `model_max_length` of 512, and `convert.json` records
  `max_input_tokens` 512: a runner refuses a longer text before the session, as `verify` does,
  and the graph itself fails one with onnxruntime's `InvalidArgument` at an `Expand` ("invalid
  expand shape"), the error `convert` requires of it. The token table
  stays float32 in int8, so that file is larger than fp16's. It is not an onnxruntime-genai
  folder: there is no `genai_config.json`, and it runs on onnxruntime alone.
- **Parity, before writing**: each precision embeds up to 256 held-out texts (the first 256,
  or all of them when there are fewer) against sentence-transformers' vectors of the float
  checkpoint and is kept only when every vector is finite, unit length as the file gives it
  (within 0.001 of 1, since the model's modules end in Normalize), and the least cosine clears
  0.9999 (fp32), 0.999 (fp16), 0.99 (int8) or 0.9 (int4). The `.litertlm` is run with the
  engine asked not to normalise, so the norms are the graph's own. Each file also embeds a long input of 284 to 300 tokens, decoded from
  the held-out texts' token ids, held to the same floor against sentence-transformers' vector
  of the whole text, and must refuse one of 600 or more with its runtime's error for a text
  past its positions (LiteRT-LM's `LiteRtLmError` "exceeds maximum supported signature length",
  onnxruntime's `InvalidArgument` "invalid expand shape"); any other error fails the file. The
  ONNX graph is also run on a right-padded batch of up to eight of those texts, the first of
  each token length before the rest, so it holds padding (a split whose texts are all one
  length is refused), and must give one unit-length vector per text, each held to the same
  floor against the text alone. A file is refused unless all 72 encoder
  weights are in its precision's type (float32, float16, 8-bit or 4-bit).
- **Refused**: `--npu`, `--calibration-data`, EmbeddingGemma 2's `--weights`, `--base-litertlm`
  and `--base-litertlm-440m`, and the language-model flags of each format, with the reason.

On banking77 the files are 135,987,200, 70,200,461, 40,419,328 and 21,807,104 bytes as
`.litertlm` and 132,988,974, 66,657,801, 71,953,175 and 36,145,202 as ONNX, fp32 to int4
([MEASUREMENTS.md](../MEASUREMENTS.md#bge-small-en-v15-a-decider-fine-tuned-and-exported)).

## LoRA files on one base

Instead of one `.litertlm` per task, a task can ship as a small LoRA file — a
`.lora.tflite`, the adapter `tune --delivery adapter` trained, written by
`convert litertlm --for-base` — that LiteRT-LM 0.20.0 and 0.21.0 attach per session to one
shared base: a decision, text in and
text out, structured output, FunctionGemma's tool calls through the runtime, and on Gemma 4 E2B rows
with a picture or an audio clip. On Gemma 3 270M
at rank 16 the int8 base is 285 MB and each task's file 15.3 MB (6.0 MB with
`--adapter-targets attention`). A task merged
through litetune's usual exporter (`export_hf`) is 456 MB; the same weights
merged through the slotted base's converter (`--lora-slots 0`) are 284.3 MB, so
the smaller size of one task is the exporter's doing. What LoRA delivery saves
is every further task's copy of about 285 MB. Accepted for FunctionGemma 270M
and Gemma 3 270M and 1B, exported through litert-torch's Gemma 3 builder, and
for Qwen 3, Qwen 2.5, MiniCPM5, Qwen 3.5, and the LFM2 and LFM2.5 text checkpoints, exported through `export_hf` as
`convert litertlm` exports them (measured on Qwen3-0.6B, Qwen2.5-0.5B-Instruct and
MiniCPM5-1B on Linux: float32 parity within 2.7e-4 nats, where Gemma 3 1B's was
2.8e-4; Qwen3.5-0.8B's, within 5.7e-5 nats, was measured with the spike's own slots
script and file writer). Qwen 3.5's attention slots sit on its full-attention layers only, six of
Qwen3.5-0.8B's 24: the other 18 are linear-attention layers without q, k, v and o.
LFM2 and LFM2.5 are exported through `export_hf` with attention slots only, on
their attention layers (6 of LFM2.5-350M's 16, 8 of the 2.6B models' 30), the
`out_proj` of each in the `o` slot; the short-convolution layers and the MLP get
none, and `--adapter-targets all` is refused for them. LFM2-700M's `config.json`
names its attention layers in `full_attn_idxs` rather than `layer_types`, and the
slots are placed as transformers builds the layers from it.
`export_hf` has no LoRA inputs in the litert-torch litetune pins,
so litetune adds them in the exporter's process, as
google-ai-edge/litert-torch#1321 (not yet merged) does, but on the prefill and
decode signatures themselves: #1321 adds signatures of its own, and LiteRT-LM
0.20.0 then applies a file in prefill and drops it in decode (MEASUREMENTS.md,
"A file dropped in decode"). litetune refuses to add them when the installed
litert-torch is not the one that was written against. Gemma 4 E2B
(`google/gemma-4-E2B-it`) exports through `export_hf` too, with two differences.
Its slots are sized layer by layer: the full-attention layers have a head size of
512 against 256, and its last 20 of 35 layers reuse earlier layers' keys and
values and have no k or v projection, so they get q and o slots only (200 slots
at any rank). And its base carries the vision and audio encoders
(`--task=multimodal_lm`, both checked after the export); pictures and audio clips
through such a base are measured by `verify --lora-file` on the CPU, and in no
app ([Pictures](models.md#pictures)). NVIDIA's Nemotron 3.5 Bolt E2B
(`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`), post-trained from it, exports the same way and
was measured with a text adapter ([MEASUREMENTS.md](../MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b)).
Other families are refused by name: Gemma 4 E4B, Nemotron 3.5 Bolt E4B and the
larger variants, Granite 4.1, and the picture models LFM2.5-VL-450M, SmolVLM2-500M and
InternVL3-1B, have not been exported with slots; those train merged, `tune`'s default.

```bash
# Once per base model, recipe and rank: a base with LoRA inputs. Its revision
# is the Hub commit it was exported from, `base_model_revision` in
# bases/dynamic_wi8_afp32/<base>.json. To export at a revision of your choosing,
# pass its Hugging Face cache snapshot directory as --model
# (~/.cache/huggingface/hub/models--google--gemma-3-270m-it/snapshots/<revision>).
# The --recipe none export is the float twin verify needs for a base with MLP slots.
litetune convert litertlm --model google/gemma-3-270m-it --lora-slots 16 \
                 --recipe dynamic_wi8_afp32 --recipe none --output-dir bases

# Per task: train an adapter on that revision, write it for that base, verify, bundle.
litetune tune --model google/gemma-3-270m-it --revision <revision> \
              --data data/train.jsonl --decision data/decision.json \
              --method lora --delivery adapter --output-dir tuned
litetune convert litertlm --model tuned/adapter --for-base bases/dynamic_wi8_afp32/<base>.litertlm \
                 --output-dir adapters
litetune verify --model bases/dynamic_wi8_afp32/<base>.litertlm \
                --lora-file adapters/<task>.<8hex>.lora.tflite --reference tuned/model \
                --float-twin bases/none/<base>.litertlm \
                --data data/heldout.jsonl --calibration data/calibration.jsonl --json > manifest.json
litetune bundle --output-dir bundle --model bases/dynamic_wi8_afp32/<base>.litertlm \
                --lora-file adapters/<task>.<8hex>.lora.tflite --verify-manifest manifest.json \
                --base-model google/gemma-3-270m-it --base-model-revision <revision>
```

A task without a decision goes the same way without `--decision` and
`--calibration`: `verify --lora-file` then generates the answers through the file,
as it measures a merged model's (tool calls with `--declarations`, pictures and
audio clips from the split's rows, a schema from the rows with its constrained
run), and `bundle --lora-file` takes that manifest; for a schema it writes the
section into the file's `generation.structured_output`.

Each adapter file is named `<task>.<8hex>.lora.tflite`: `<task>` is the name of
the tune run's output directory (`tuned` above, so name it after the task) and
the hex the start of the file's sha256. `bundle` writes its copy under a name of
the same form.

- **Training targets.** `--delivery adapter` trains the seven projections, as
  the merged path does, and `convert litertlm --lora-slots` gives the base slots
  for all of them: LiteRT-LM names LoRA inputs for attention only, so the MLP's
  gate, up and down get attention names with indices past the last layer.
  Measured on real checkpoints for FunctionGemma 270M, Gemma 3 270M and 1B,
  Qwen3-0.6B, Qwen2.5-0.5B-Instruct, MiniCPM5-1B, Qwen3.5-0.8B and Qwen3.5-4B.
  LiteRT-LM 0.20.0 binds those by name and size, but that is undocumented
  behaviour: the comment on the runtime's name check gives layer indices from
  0 to the layer count (`runtime/util/lora_util.cc`, v0.20.0 and v0.21.0), and whether the larger
  ones are supported is asked as google-ai-edge/LiteRT-LM#4827. So `verify`
  requires `--float-twin` for such a base, and is worth running again on each
  LiteRT-LM an app ships. A runtime that stopped binding them would leave the
  attention half of every file in use; the way back is a base exported with
  `--lora-slot-targets attention` and every adapter trained again with
  `--adapter-targets attention`. On an int8
  base, the runtime's answers with a seven-projection file met `verify`'s
  agreement gate on all 12 emotion runs measured, against 10 of 12 with q, k, v
  and o, and on banking77 for 2 of 5 models against none, at a file 2.2 to 4.4
  times the size ([MEASUREMENTS.md](../MEASUREMENTS.md#lora-files-on-one-base),
  "Seven projections by default"). `--adapter-targets attention` and
  `--lora-slot-targets attention` give the q, k, v and o of earlier releases.
  An attention adapter binds on either base; a seven-projection adapter on a
  base with attention slots only is refused by `convert litertlm --for-base`.
  On Qwen 3.5 an attention adapter reaches q, k, v and o of the full-attention
  layers alone, six of the 0.8B's 24 and eight of the 4B's 32. Gemma 4 E2B and Nemotron 3.5 Bolt E2B take attention adapters only: their
  KV-shared layers have an MLP twice as wide as the others, and no base with MLP
  slots has been exported for either, so their default is attention, and
  `--adapter-targets all` and `--lora-slot-targets all` are refused for them.
  LFM2 and LFM2.5 take attention adapters only too: q, k, v and `out_proj` on
  their attention layers (6 of LFM2.5-350M's 16), the adapter scoped to `self_attn`
  because their short convolutions have an `out_proj` as well; their MLP sits under
  other names, so their default is attention and `all` is refused.
- **Pictures and audio.** `tune --delivery adapter` takes rows with a picture or
  an audio clip for Gemma 4 E2B, whose base `convert litertlm --lora-slots`
  exports with its vision and audio encoders (`--task=multimodal_lm`), and
  refuses them for a family whose base keeps neither. A Gemma 4 E2B base exported
  by an earlier litetune carries the vision encoder only: export it again for
  audio clips, and convert each adapter for the new base.
- **Matching.** The base carries a `litetune.lora_base` section and the adapter
  a `litetune.adapter` entry. `convert litertlm --for-base` refuses an adapter whose
  base model, revision, rank, targets or layers do not fit the base, exit 4. The
  revision, the delivery and the adapter's digest are read from the record
  `tune` writes into the adapter directory (`litetune-adapter.json`), or for a run
  of an earlier litetune from its `model/litetune.json` beside the adapter; an
  adapter with neither, or whose run recorded no revision, is refused. `tune`
  records the revision it loaded: the commit a Hub id resolved to, or the one a
  Hugging Face cache snapshot directory names. A directory of your own names
  none, and `tune --delivery adapter` refuses it. Given the tune run's directory
  or its `model/`, `--for-base` refuses and names the `adapter/` to pass; a
  revision that differs from the base's names the snapshot directory to export
  the base from. `verify`
  and `bundle` refuse a file whose lineage, slots, rank or source run differ
  (the source run: the PEFT adapter the reference merged), or whose
  calibration was measured on another build of the base. The runtime checks
  only each tensor's byte size and the rank, and fills an input the file has
  no tensor for with zeros.
- **What verify measured travels in the adapter.** The base is shared, so `bundle
  --lora-file` writes into a copy of the adapter what verify measured through it:
  for a decision the question, the options and the calibration, and only when
  `verify` passed or was inconclusive; for any other task the prompt mode, the
  tool declarations' digest and the scorer (`generation`), which an app has to
  send the prompts by to get what was measured; for rows that give a schema also
  `generation.structured_output`: the schema, its digest and what the constrained
  run measured.
- **How verify shows the file was used.** The runtime binds zeros to an input
  the session names no file for, and answers as the base. So `verify --lora-file`
  prefills one token and scores the rest of a fixed text with the file, without it
  and without it again, on the engine that answers, and refuses a file that moves
  the scores by no more than the repeat does: everything after the first token is
  computed by decode, so a runtime that applied the file in prefill and dropped it
  in decode is refused (measured on a base of that shape, MEASUREMENTS.md, "A file
  dropped in decode"). On a family whose session puts a start token first, that
  token is prefilled with the file too; so for any task but a decision `verify`
  also requires `--float-twin`, and compares the float32 base with the file to
  the float32 reference token by token on the first four held-out rows' expected
  completions (a row's `completion`, else its target as `prepare` writes it: a
  call in the family's spelling, a schema row's JSON), each cut to 240 characters,
  within 1e-3 nats (2e-3 on
  FunctionGemma's tool path, where the float32 export of a merged checkpoint is
  itself 1.07e-3 from PyTorch). Prompts are sent the way the runtime renders them
  (`runtime_rendered`), and only on the CPU.
- **What is measured and what is not.** Measured on LiteRT-LM 0.20.0's PyPI wheel
  on a CPU, rank 16, one seed and one dataset per task (MEASUREMENTS.md, "Every
  task through a file"): text on banking77 for FunctionGemma 270M, Gemma 3 270M and
  1B, Qwen3-0.6B, Qwen2.5-0.5B-Instruct, MiniCPM5-1B, Qwen3.5-0.8B and Gemma 4 E2B;
  FunctionGemma 270M's tool calls on mobile-actions; decisions on emotion for the
  same models; text on banking77 for Qwen3.5-4B, 300 held-out rows, on LiteRT-LM
  0.20.0's PyPI wheel ([MEASUREMENTS.md](../MEASUREMENTS.md#qwen35-4b-with-thinking-off)); Gemma 4 E2B's pictures on beans and audio clips on Speech Commands;
  structured output on MASSIVE for Gemma 3 270M and Qwen2.5-0.5B-Instruct
  ([MEASUREMENTS.md](../MEASUREMENTS.md#structured-output-json-by-a-schema)); text on
  banking77 for LFM2.5-350M and LFM2-700M, attention only
  ([MEASUREMENTS.md](../MEASUREMENTS.md#liquidai-lfm25),
  [More LiquidAI checkpoints](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)),
  and for Nemotron 3.5 Bolt E2B, attention only
  ([MEASUREMENTS.md](../MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b)).
  Not measured: the larger sizes the rules accept (Qwen3 1.7B and 8B, Qwen2.5 1.5B) as
  files; files on the seven projections on a GPU, an NPU or in an app; tool
  calls, pictures and audio clips through a file anywhere but the wheel on a CPU;
  ranks other than 16. The MLP slots rest on undocumented runtime behaviour
  (google-ai-edge/LiteRT-LM#4827). Tool calls through a file are FunctionGemma's
  only: for every other family on the runtime's tool path `tune --delivery adapter`
  refuses `--declarations`, because no such file of theirs has been measured, and a
  Gemma 4 E2B, Bolt E2B or Qwen 2.5 base carries the family's usual template, which
  renders the declarations otherwise than the tool path is trained. Train them
  `--delivery merged`.
- **Same function in float32, not in int8.** In float32, base plus adapter
  scored as the merged model (9.5e-5 nats for a q, k, v, o file on Gemma 3
  270M; 3.5e-5 to 9.0e-4 nats for seven-projection files on six models). On an
  int8 base the merged model quantises W + BA, while the adapter adds a float32
  BA to a quantised W. On Gemma 3 270M, over four int8 comparisons, the
  adapter's accuracy was within 2 points of the merged model's; the largest gap
  on any family was Gemma 4 E2B's on banking77, 3.0 points on 100 rows.
- **Runtime.** The LoRA works in Google's prebuilt builds, the 0.20.0 and 0.21.0 PyPI wheels
  ([the 0.21.0 probe](../MEASUREMENTS.md#on-litert-lm-0210)) and
  the C API library in LiteRT-LM's v0.20.1 release, and in litertlm_dart
  0.20.1, whose native libraries carry a backport that loads a text LoRA
  (`ConversationConfig.loraConfig`, `EngineConfig.loraRank`). The release's
  macOS C API library, on a Mac's CPU and GPU, gave the scores and answers the
  wheel's library gives through the same calls, with the file and without. Through
  litertlm_dart, with Gemma 3 270M, in a plain Dart program on a Mac's CPU and in a Flutter
  app on a Galaxy S25 Ultra's CPU and GPU, base plus adapter scored as the merged model
  in float32 (within 7.1e-5 nats), and in float32 on the CPU gave the same
  answers on every row. On that phone's GPU litertlm_dart 0.20.1 wrote its
  weight cache beside the model, so a model in a directory the app cannot write
  needed `EngineConfig.cacheDir`. An app
  whose LiteRT-LM is built from the public v0.20.0, v0.20.1 or v0.21.0 source does
  not get the adapter applied: each answers a text LoRA with "Lora is not
  supported." (`resource_manager.cc`). How an app or plugin on such a build
  surfaces that error has not been checked. `verify --lora-file` runs on the
  CPU only and refuses the GPU, and a base with slots is not compiled for an
  NPU. The app, phone, C API and GPU runs above used q, k, v, o files on bases with
  attention slots only; in MEASUREMENTS.md, files on the seven projections
  have run on the PyPI wheel's CPU only.

Measured in [MEASUREMENTS.md](../MEASUREMENTS.md#lora-files-on-one-base):
parity, accuracy on three tasks, sizes, switching between adapters, the same
files through litertlm_dart on a Mac and a phone, a file through the C API
library in LiteRT-LM's v0.20.1 release on a Mac's CPU and GPU, and every task through a file
on eight models of seven families: text, FunctionGemma's tool calls, decisions, and Gemma 4
E2B's pictures and audio clips, each against the merged model and the float32
reference; and structured output on MASSIVE through a file for Gemma 3 270M and
Qwen2.5-0.5B-Instruct
([Structured output](../MEASUREMENTS.md#structured-output-json-by-a-schema)). In float32 a generated answer through the file was the merged
model's token for token (Gemma 3 270M, 200 rows and 8 long answers). With
4 CPU threads, a session that prefills one short prompt and scores one target
took 51 ms once its q, k, v, o adapter had been used (Gemma 3 270M, Mac).

## NPU targets

`convert litertlm --npu <SoC>` writes one file per SoC, and `--npu` repeats to
compile for several SoCs of one vendor in one run (Qualcomm and Intel compile on
different hosts, so a mix is refused): a generation bundle for a Qualcomm NPU, for the four
language-model checkpoints it accepts (below), an EmbeddingGemma 2 file for a
Qualcomm or an Intel NPU, and a [SmolVLA policy](#a-smolvla-policy-on-a-robot-boards-npu-convert-litertlm---npu-qcs8275)
for the Qualcomm QCS8275. A Qualcomm compile runs on Linux x86-64, an Intel one on
Windows x64. `verify --backend npu` measures a language model's or an EmbeddingGemma 2 file on
the device.

### A generation bundle for a Qualcomm NPU: `convert litertlm --npu`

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
  them, FunctionGemma because tool prompts have not been measured on this toolchain, and so
  is a checkpoint of any family that `tune` trained with tool declarations: a tool-calling
  bundle has not been measured on this path, and its calibration would not render them. A
  language model whose checkpoint takes pictures or audio as well as text is refused too:
  every bundle this path has compiled is of a text model, with no vision or audio tower.
  **Generation only:** a decision checkpoint is refused —
  option scoring rewinds the session to the prompt once per option, and LiteRT-LM's NPU
  executor rolls back one token only.
- **How:** litert-torch's `npu_export` stages — export with a split KV cache, prefill
  128 and `--cache-length` (default 1024), the family's own exporter flags; static-range
  calibration; A16W8 quantization; the Qualcomm compile per SoC.
- **Calibration decides the longest prompt it serves.** The calibration prompts are 32 of
  the data's own (every row, when it has fewer) and up to 32 packed from its examples up to
  `--cache-length` minus 128 tokens for the reply; each is rendered once with the template the bundle carries, its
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
  ([MEASUREMENTS.md](../MEASUREMENTS.md#llms-on-a-qualcomm-npu)).
- **A fix of the exporter's output:** the prefill graph never reads the last layer's KV
  cache, so the quantizer leaves those two inputs FLOAT32 where every other graph has
  INT16, and the bundle does not load (Qwen and MiniCPM; Gemma 3 loads anyway, for a
  reason not traced). litetune gives the two unused inputs their decode twins' type before
  packing, and refuses a compiled bundle whose KV inputs are not all INT16.
- **Linux x86-64 only**, with `libc++1`, `libatomic1` and `libvulkan1`; the first run builds two
  environments: `export`, which stages 1–3 run in, and `npu-llm`, which holds the compiler and
  Qualcomm's SDK (it downloads QAIRT 2.53.0.261127). On 64 vCPUs stages 1–3 took 7–20 min for the
  four families' fine-tunes, whose calibration replies stop early, and each compile about a
  minute. A model that thinks through all 128 calibration steps takes several times longer. The
  run is stopped after 6 hours; `--timeout-s` sets another limit.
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
  ([MEASUREMENTS.md](../MEASUREMENTS.md#llms-on-a-qualcomm-npu)). For SM8550, SM8650 and
  SM8850 the compiled files were only compared, in structure, with Google's gemma-3-270m-it
  NPU files; none has run, and each of those bundles says so in its report.

#### Measuring it on the phone: `verify --backend npu`

```
litetune verify --model ./out/npu-SM8750/model.litertlm --reference ./tuned/model \
  --data ./data/heldout.jsonl --backend npu
```

The phone, the runner build and the clean-up are those of
[the EmbeddingGemma 2 phone path](#on-a-qualcomm-phone-verify---backend-npu): a phone with
the file's SoC that `adb` reaches, the runner APK built from `runners/android`, a directory
of the run's own on the phone and nothing left there afterwards (what could not be removed
is a limitation of the run). The runner drives LiteRT-LM 0.21.0's Engine and Conversation C
API from the same `native-v0.21.0` archive; the float reference runs here, as it does for
`--backend cpu`, and both are scored the same way, with the same paired interval.

- **Every prompt, twice on the phone:** first rendered through the bundle's template and
  tokenized as prefill tokenizes it, for the rendering check, which compares those ids and
  the prefill count the runtime reports with the reference's on every prompt (every prefill turn
  of the prompt's conversation, but for a reply with channel content the last: the runtime
  prefills that reply again without its thought, as Qwen3-0.6B's did on every row); then sent on
  a conversation of its own with `top_k` 1 and the decoding cap. With declarations the tool
  path runs constrained decoding off, and on where the runtime applies a grammar, as on the CPU.
- **Proof it ran on the NPU:** the runner's logcat must show `prefill_128`, `decode` and
  both mask signatures each initialised with a QNN context, with the dispatch, QNN and the
  HTP Skel from the runner's own APK; otherwise the run is not scored.
- **Per row:** the manifest records milliseconds per prompt on the phone, from creating
  its conversation to closing it.
- **Refused before the phone is used:** a decision checkpoint (option scoring rewinds to
  the prompt, and the NPU executor rolls back one token only), rows with pictures, audio
  clips or videos (the NPU file has no vision or audio encoder), pre-rendered prompts and `--lora-file`. Rows that give a schema run unconstrained and
  are scored `json-schema`, the constrained run recorded as not applicable; none has been
  measured on an NPU. A prompt longer than the bundle's longest
  calibration prompt is a limitation of the run.
- **Measured:** banking77 fine-tunes of gemma-3-270m-it, Qwen3-0.6B, Qwen2.5-0.5B-Instruct
  and MiniCPM5-1B on one Galaxy S25 Ultra (SM8750), 600 held-out rows each
  ([MEASUREMENTS.md](../MEASUREMENTS.md#verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05)).
  The tool path's two modes ran on that phone's NPU; no tool-calling model was measured
  there.

### EmbeddingGemma 2 on NPUs

#### On a Qualcomm NPU: `convert litertlm --npu`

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
  2.53.0.261127 while it installs ai-edge-litert-sdk-qualcomm 2.5.0. A compile took
  276–563 s per SoC (`compile_s` in each SoC's `convert.json`, 2026-12-22).
- **What it checks:** every signature (128, 256, 512 and 1024 tokens, Google's four)
  compiled to one `DISPATCH_OP`, all of them over one QNN context no larger than twice
  the encoder's weight bytes, stamped for the SoC, its inputs and outputs unchanged; the
  file read back section by section. The size bound is evidence of weight sharing, not
  proof: the int8 graft's context was 1.24x its weights compiled with weight sharing and
  4.29x without.
- **What it cannot check here:** LiteRT-LM's CPU and GPU cannot run a `DISPATCH_OP`,
  so `verify` on this machine refuses such a file; `verify --backend npu` runs it on a
  phone with that SoC ([below](#on-a-qualcomm-phone-verify---backend-npu)),
  with flutter_edge_ai's LiteRT-LM 0.21.0 build and the QAIRT 2.53 runtime; an older runtime
  was not tried.
- **Measured once:** an SM8750 file of the banking77 fine-tune ran on a Galaxy S25
  Ultra's NPU at a median of 9.6–10.3 ms per text over two runs, and its 10-shot centroid decider scored 0.9316
  against 0.9312 for the float32 reference ([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-on-a-qualcomm-npu)).
  No other SoC's file has run on a device.

#### On an Intel NPU: `convert litertlm --npu PTL|LNL` and `verify --backend npu`

`--npu` takes Intel's Panther Lake (`PTL`) and Lunar Lake (`LNL`) beside the Qualcomm
SoCs above. Both run on the Windows x86-64 machine you run litetune on: the compile on any
such machine, no NPU needed; the measurement on one with the NPU the file was compiled for:

```
litetune convert litertlm --model ./tuned/model --output-dir ./out --weights int8 --npu PTL
litetune verify --model ./out/int8-npu-PTL/model.litertlm --reference ./tuned/model \
  --data ./split/heldout.jsonl --backend npu --with-base
```

- **The machine:** Windows x86-64; Python 3.12 to 3.14 for `convert litertlm`: its compile and
  pack environments pin numpy 2.5.5, which has no wheel below 3.12 (the measured runs used
  3.12); network access to PyPI, OpenVINO's archive and LiteRT's prebuilt archive
  (`convert litertlm`) and to GitHub and Hugging Face (`verify`). Elsewhere both are refused. The run
  needs the NPU generation the file was compiled for, read from the NPU's PCI id, and
  refuses another. litetune started from a session over `ssh` reached the NPU on
  a Panther Lake and a Lunar Lake laptop
  ([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags)).
- **convert litertlm** writes `out/int8-npu-<SOC>/model.litertlm` with its own `convert.json`. It
  cuts the int8 graft's text encoder, rewrites every RMSNorm to scale its input by 1/16
  before squaring (the square overflowed float16 inside OpenVINO), compiles it with
  ai-edge-litert 2.5.0 and ai-edge-litert-sdk-intel 2.5.0 (OpenVINO 2026.5.0; weight
  sharing, `NPUW_ONLINE_PIPELINE=NONE`) in a stage environment of its own (`npu-intel`),
  and packs and reads back the file. The SDK's source distribution is pinned by sha256,
  every other package by version (checked again before the compile), the two NPU compiler
  DLLs the SDK fetches by sha256; the SDK checks the compiler plugin it fetches against its
  own sha256. Checked: every signature one `DISPATCH_OP`, stamped
  `IntelOpenVINO/<SOC>`, inputs and outputs unchanged. int8 only. The local half (the
  cut, the RMSNorm rewrite, the pack) is tested on a synthetic file by
  `tests/test_npu_intel_export_env.py`, which CI runs in the environment the pack runs in.
  For a checkpoint tuned on images, `PTL` splices the compiled text encoder into Google's
  `embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm`; Google publishes no Lunar Lake
  file, so `LNL` compiles the vision encoder too and packs both with the CPU file's other
  sections.
- **verify --backend npu** downloads flutter_edge_ai's `native-v0.21.0` Windows
  libraries (LiteRT-LM 0.21.0, OpenVINO 2026.5.0, the OpenVINO the compile uses) once into
  `~/.cache/litetune/intel-native` (under `XDG_CACHE_HOME` when set), each file held to a
  pinned sha256 on every run, and embeds every input through LiteRT-LM's C API
  (`LiteRtLm.dll`) on the NPU, in a process of its own; the decider, the gate and the report
  are the CPU path's. It fails the run unless the runtime's log shows every signature of the
  file handed to the NPU dispatch and every signature the run used imported on the NPU, the
  libraries were loaded from that directory with their pinned bytes, and the first input
  embedded twice gave the same vector. With `--with-base`, Google's Intel file for the SoC is downloaded and run the
  same way (PTL only).
- The runs in this section and in MEASUREMENTS.md used ai-edge-litert 2.3.0, OpenVINO
  2026.3.1 and `native-v0.18.0-h`.
- **Measured once**, by an earlier version of these commands that reached the machine over
  `ssh`, on a Core Ultra X7 358H: the beans image
  checkpoint's PTL file scored 0.9347 on the 10-shot decider against 0.9287 for the float32
  reference and 0.8273 for Google's PTL file, 52.3 ms per picture; at 300 held-out pictures
  the gate was inconclusive. No LNL image file has been converted or run by litetune.

#### On a Qualcomm phone: `verify --backend npu`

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
  `native-v0.21.0` Android archive (LiteRT-LM 0.21.0: `libLiteRtLm.so`,
  `libLiteRtDispatch_Qualcomm.so`) through a JNI shim, and Qualcomm's QNN runtime 2.53.0
  from Maven Central, the two flutter_edge_ai's app ships. The archive, its two libraries,
  the QNN runtime and Gradle are each held to a pinned sha256 before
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

### A SmolVLA policy on a robot board's NPU: `convert litertlm --npu QCS8275`

```
litetune convert litertlm --model policy --output-dir conv --npu QCS8275
```

- **Writes** `conv/npu-QCS8275/`: `model.tflite`, the whole action sampler in float16 as one
  graph for the NPU, with the inputs and outputs of the [LiteRT folder](#a-vla-policy-convert-litertlm-and-convert-onnx);
  the policy's pre- and post-processor files; and `convert.json`, which names the SoC, the
  compiler's versions and what was changed for float16. QCS8275 is the chip of the Arduino
  VENTUNO Q.
- **Runs on** Linux x86-64 with `libc++1` and `libatomic1`, and on a Mac where Docker runs: the
  graph is exported and rewritten on the Mac and compiled in a Linux x86-64 container (emulated on
  Apple silicon), which `convert.json` records with any workaround the emulator needed. On Apple
  silicon that container's image is built with docker's buildx plugin (Homebrew:
  `brew install docker-buildx`). The first run builds the `npu-vla` environment, which downloads
  Qualcomm's QAIRT.
- **How:** the policy is exported in float32, and three things in that graph that float16 on
  this NPU cannot hold or compile are rewritten: a norm whose squares pass 16384 on seeded random
  inputs is computed on the input scaled by a power of two, the attention mask's fill becomes
  −30000, and a square key projection becomes the matrix product it is. The rewritten graph must
  give the float32 graph's actions within 0.001 on the CPU and compute nothing past half of
  float16's range there, and the compile must put all of it on
  the NPU, or nothing is published.
- **Takes** SmolVLA, in float16. Measure the policy's `fp16` folder on the CPU.
- **On the board:** `pip install ai-edge-litert==2.4.1`, and from QAIRT 2.52
  `libQnnSystem.so`, `libQnnHtp.so` and `libQnnHtpV75Stub.so` (`lib/aarch64-oe-linux-gcc11.2`) and
  `libQnnHtpV75Skel.so` (`lib/hexagon-v75/unsigned`) in one directory `lib`, on
  `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH`. Pass it to LiteRT's CompiledModel with the
  directory that holds the wheel's `libLiteRtDispatch_Qualcomm.so`:

```python
from pathlib import Path

import ai_edge_litert
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.environment import Environment, EnvironmentOptions
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import Options, QualcommOptions

lib = "/home/me/lib"  # the QAIRT files
dispatch_dir = str(Path(ai_edge_litert.__file__).parent / "vendors/qualcomm/dispatch")
model = CompiledModel.from_file(
    "npu-QCS8275/model.tflite",
    environment=Environment.create(EnvironmentOptions(dispatch_library_path=dispatch_dir)),
    options=Options(
        HardwareAccelerator.NPU | HardwareAccelerator.CPU,
        qualcomm_options=QualcommOptions(qnn_lib_dir=lib, dsp_skel_dir=lib),
    ),
)
```

## Gemma 4 towers: drop them, or take them from another bundle

Google's Gemma 4 E2B CPU/GPU bundle carries its vision and audio towers as six
sections of their own. An application that only sends text can ship without
them:

```bash
litetune towers --model gemma-4-E2B-it.litertlm --drop vision --drop audio \
                --output gemma-4-E2B-it-text.litertlm
```

A section belongs to a tower by its `section_type` (a TFLite graph or its
weights) together with a `model_type` litetune assigns to that tower, from the
names litert-lm-builder 0.21.0's `get_all_tflite_model_types()` lists; every other section is kept. The new file is read back before it
is written to `--output`: every section, the metadata included, byte for byte
against the section it came from. The one change let through: in a bundle that keeps
TFLiteWeights sections, litert-lm-builder raises the metadata's `min_runtime_version` to
0.19.0, and the result says so. A file its own header does not fit -- cut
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
([MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b-without-its-towers)). What your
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
measured on one SM8850 phone, through flutter_gemma's (now flutter_edge_ai's) LiteRT-LM 0.18.0 C API and
Qualcomm dispatch with QNN 2.51.0 (not the `litertlm-android` AAR's `Backend.NPU`,
which was not tried), where what this command wrote answered an image and an
audio turn and its text answers did not change; a turn carrying both was
answered for the image alone, as Google's own bundles answer it through the same
runtime ([MEASUREMENTS.md](../MEASUREMENTS.md#towers-grafted-into-an-sm8850-npu-bundle)).

## A Whisper: `convert litertlm`, `convert tflite` and `convert onnx`

A Whisper ([Speech to text](tasks.md#speech-to-text-a-whisper)) converts with all three
subcommands; `--model` being a Whisper (a folder `tune` wrote, a Whisper checkpoint folder, or
`openai/whisper-tiny`, `-base` or `-small`) is what selects this path.

```bash
litetune convert litertlm --model tuned --output-dir conv     # fp32, fp16, int8, int4
litetune convert tflite --model tuned --output-dir bare       # the same four, bare .tflite
litetune convert onnx --model tuned --output-dir onnx         # cpu, cuda, webgpu × the same four
```

**LiteRT.** Each precision becomes `conv/<precision>/`: `model.litertlm` beside the checkpoint's
tokenizer and processor files, the folder
[`flutter_edge_ai_speech`](https://pub.dev/packages/flutter_edge_ai_speech) is given. The
container holds three sections: the graph (`TFLiteModel`, type `tf_lite_encoder_decoder`, its
weights in it) and its speech-to-text metadata (`asr_model_type` Whisper and
`decode_stop_token_id`, the tokenizer's `<|endoftext|>`), the two the app's Whisper container
check reads, and the checkpoint's `tokenizer.json`. The language is the app's to choose and is not written in the
file. `convert` reads each container back and requires exactly what it wrote, within what the app
accepts: the `LITERTLM` preamble at version 1, those sections and fields and no others, every
section inside the file, a graph with no NPU stamp that is the graph it exported byte for byte,
and the tokenizer to be the checkpoint's
(`stt litertlm container <precision>` in `convert.json`); `verify` copies the graph out of the
container, as the app does, and runs it.

**A bare `.tflite`.** `convert tflite` runs the same export and writes each precision as
`bare/<precision>/model.tflite` beside the same tokenizer and processor files: the graph
`convert litertlm` packs into its container, made by the same export from the same trained int4
weights, for an app that loads a `.tflite` with LiteRT's CompiledModel. `convert` reads each file
back and requires it to be the file the export wrote byte for byte, as it requires of the
container's graph section, with no NPU stamp (`stt tflite graph <precision>` in `convert.json`,
whose `format` is `tflite`); `verify --model bare/<precision>` (or its `model.tflite`) runs it as it is, with
the same checks and the same report, which names the format. Everything below holds for both
LiteRT formats.

The graph has the layout of Google's
`litert-community/whisper-*` files, which the app's Whisper profile runs: one stateless graph
with two signatures,
`encode(args_0 f32[1, 80, 3000]) -> output_0 f32[1, 1500, d]` and
`decode(args_0 f32[1, 1500, d], args_1 i32[1, 128], args_2 f32[1, 1, 128, 128]) -> output_0 f32[1, 128, vocab]`,
the decoder taking the caller's additive mask. Before export the encoder and decoder are checked
against transformers; after it each file's prompt logits are compared with the float graph's,
and only the fp32 file fails `convert` when they differ (the other files record the difference). What
each precision stores (`convert.json` names it under `storage`):

| Precision | Weights | Why |
|---|---|---|
| `fp32` | float32 | the export as it is |
| `fp16` | fp16 weights, float32 embedding table; int8 where a float32 one makes the file larger than the fp32 file | LiteRT's Metal GPU delegate does not accept a float16 embedding table |
| `int8` | int8 weights, activations quantized at run time (`dynamic_wi8_afp32`) | the weight-only int8 file is refused by the Metal GPU delegate |
| `int4` | the fully connected weights int4 in blocks of 32; the embedding table int8 with one scale per row, one tensor with the output projection; the convolutions, position tables, norms and biases float32 | trained on its grid (QAT), then tuned, checked value for value in the file; one int8 copy of the table serves the lookup and the projection |

int4 is trained on its grid (quantization-aware training) on the training clips of the split
`tune` recorded, or `--calibration-data`: 96 clips choose the step, whole sentence groups, so
no sentence read in them is trained on, and up to 3,000 of the rest train. Every fully
connected weight, the encoder's and the decoder's, the output projection, which is the embedding
table, among them, and their biases train as float weights seen through the grid the file holds
them on (int4 in blocks of 32, each block's scale its largest value over 7 as the file stores
it; int8 with one scale per row, its largest value over 127, for the output projection) and with
each of their inputs rounded to int8 as the runtime's dynamic kernels round it, toward the float model's
next-token distributions (KL, plus 0.2 times the transcript's cross-entropy), Adam at 1e-5 for the
decoder and three times that for the encoder, 8 clips a step. The encoder's int4 weights start
from GPTQ's integers on the inputs the float encoder gives them on 128 training clips, the rest
from the nearest ones. The float model's encoder states are computed once per clip; the trained
encoder runs on every step. Every 100 steps the KL on the 96 clips is measured, and once more
after the last step; the weights kept are those of the lowest, the untrained ones included, and
training stops after five measurements without a lower one, after 2000 steps, or after 14 passes
over the clips. Each
LayerNorm's scale and shift is moved into the weights it feeds first, so the converter cannot
take the trained weights off the grid. Then the tuning trains one gain on every block's or
output projection row's scale and those layers' biases, on up to 768 of the training clips: its
steps run on the float32 products of scale and gain, and each check measures the KL on the same
96 with the scales stored as the file stores them, moving one integer of a block to ±1 where that
rounding leaves the block one the file would not give back exactly. It is kept only where it
brings that KL at least 10% nearer. The KL `convert.json` records for the weights kept is that
of the grid the LiteRT file holds; an ONNX folder whose output projection keeps its row scales at
float16 rounds them once more, and its int4 check says how far that moves the projection. Both run on a
CUDA GPU or the Mac's GPU when there is one, on the CPU otherwise, as `tune` chooses:
`LITETUNE_DEVICE=cpu` puts them on the CPU, and on a Mac they run with `tune`'s MPS memory
limits ([Which device each stage uses](reference.md#which-device-each-stage-uses)). `convert.json` records them
under `int4.qat` and `int4.tuning`, and the int4 check names each one's KL and carries a caveat
with the reason for one that left the weights as they were (too few clips, no lower KL, too
small a gain). Without calibration clips the weights are rounded to nearest on the same grid, and
the check says so. A local checkpoint is trained once for every format: the trained integers,
scales and biases go to `stt-int4/` under `LITETUNE_CACHE_DIR`, keyed by the checkpoint, the
clips and the settings, and a later `convert litertlm`, `convert tflite` or `convert onnx` of it
with the same key reads them, trains nothing, and its int4 check says so
([Where litetune keeps things](reference.md#where-litetune-keeps-things) names both folders a key keeps). The export runs in
the `export` environment (litert-torch 0.11.1 with torch 2.14.1, litert-quantizer 0.12.0,
ai-edge-litert 2.4.1). It reads `--recipe`, `--output-dir`, `--calibration-data`, `--timeout-s`
and `--no-provision`; every other `convert litertlm` or `convert tflite` flag is refused by name.

**ONNX.** Each provider and precision becomes `onnx/<provider>-<precision>/`, onnxruntime-genai
0.20.0's own Whisper build: `encoder.onnx`, a decoder with its key-value cache,
`genai_config.json`, the audio front end's `audio_processor_config.json` and the tokenizer. An
app hands the folder to `og.Model`, gives the runtime's processor the clip and the prompt, and
decodes with the app's policy. The builder writes the token table twice, for the embedding
lookup and for the output projection (`lm_head`); `convert` checks that the two are one matrix,
makes the lookup read the projection's weight (a float `MatMul`'s through a `Gather`, a quantized
one's blocks through a `GatherBlockQuantized` at the projection's bits) and removes the table.
An int4 folder holds every fully connected weight of its encoder and decoder at int4, over the
builder's own int4 build (`k_quant`, which puts every `MatMul` at 4 bits, the output projection
included): as 4-bit `MatMulNBits` in blocks of 32, and the encoder's packed query, key and value
weight, which the builder writes at float, as an INT4 `DequantizeLinear` in blocks of 32 along
its input axis. The output projection, which is the embedding table, is an 8-bit `MatMulNBits`
with one block and one scale per row, and the lookup reads those bytes, so the table is one int8
tensor. The two convolutions, the position tables, the norms and the biases stay float. With a split recorded
by `tune`, these are the weights QAT and the tuning made (above), the LiteRT int4 file's when
a LiteRT convert ran first on the same checkpoint and clips, with their biases, and the LayerNorms
moved into them are set to identity; the int4 check reads every written weight back from the
saved graph and requires it to be what was written. A graph whose scales are float16 stores the
output projection's row scales rounded to float16, so there it differs from the trained int8 grid
the LiteRT file holds; `convert.json` records by how much (`head_storage_max_abs`), and the
check's caveat names it. Without a split, the `MatMulNBits` are the
builder's own rounding, the attention weights are rounded to nearest, each block's scale its
largest value over 7, and the output projection is the embedding table rounded to nearest on its
int8 grid, each row's scale its largest value over 127; the record says so. `convert.json`
records each folder's rewrite under `graphs`, what every weight of an int4 folder's saved
graphs is under `int4_weights`, and the tuning under `int4`; a folder whose record shows a
weight held otherwise than this is not kept. In every int8 folder the encoder's packed attention weight
is stored int8 in blocks of 32 behind a `DequantizeLinear` (`encoder_attention`); in a CPU int8
or int4 folder, which the builder computes at float32, every other float tensor of at least
1,024 values that no quantized op reads is stored at float16 behind a `Cast` back to float32
(`float16_storage`). Every CPU
folder decodes one training clip in onnxruntime-genai during `convert` (one second of silence
when `tune` recorded no split), and the fp32 one must
give the checkpoint's own tokens; a CUDA or WebGPU folder is run by `verify` where that provider
is.

## A VLA policy: `convert litertlm` and `convert onnx`

A SmolVLA policy ([Robot actions](tasks.md#robot-actions-a-vla-policy)) converts with the same
two subcommands; `--model` being a policy directory is what selects this path. That is a
directory `tune` wrote, or a LeRobot policy directory: litetune refuses a policy file that is a
symbolic link, except in a snapshot in this machine's Hugging Face cache (the folder
huggingface_hub uses, from `HF_HUB_CACHE` or `HF_HOME`:
`<cache>/models--<org>--<name>/snapshots/<commit>`), whose files are links into that repo's
`blobs/`, and from there into the cache's shared `blobs/` store; any other link is refused there
too. `convert.json` names the
policy and, for a `tune` output, its base by a Hub id, a cache snapshot's repo id and revision,
or a folder's last name, never by its path.

```bash
litetune convert litertlm --model policy --output-dir conv \
                 --recipe fp32 --recipe fp16 --recipe int8 --recipe int4
```

Each recipe becomes `<output-dir>/<recipe>/`: `model.tflite`, SmolVLA's whole action sampler
(`sample_actions`: the prefix pass, its key/value cache and every flow-matching step) as one
graph with the signature `serving_default`; the policy's pre- and post-processor files; and
`convert.json`. That record gives the graph's `interface` — each input with its role, the camera
order and image size, the language width and tokenizer, the state and action sizes, the noise
the sampler starts from — and, per recipe, the rules applied, the parity against the torch
policy on four seeded inputs with the same noise, a dtype audit read from the flatbuffer, and
the sha256 of every file. The export runs in its own environment, `vla-litert-export`
(litert-torch 0.11.1 with torch 2.14.1, litert-quantizer 0.12.0, ai-edge-litert 2.4.1), on
macOS on Apple Silicon or Linux x86-64 with Python 3.12 to 3.14 (run on 3.12). Before export it rewrites
parts of the policy in its own process only — each rewrite is in `convert.json` with its reason
and its measured effect on the torch policy's actions — so that LiteRT lowers the graph and its
Metal GPU delegate runs all of it. It reads `--recipe`, `--output-dir`, `--calibration-data`,
`--npu` ([a robot board's NPU](#a-smolvla-policy-on-a-robot-boards-npu-convert-litertlm---npu-qcs8275)),
`--timeout-s` and `--no-provision`; every other `convert litertlm` flag is refused by name.

The precision names stand for the VLA path's own recipes, each one file for every backend:

| `--recipe` | recipe | what it does | where it has run |
|---|---|---|---|
| `fp32` | `none` | no quantization | CPU; Metal GPU, fully |
| `fp16` | `weight_only_wf16_fc_afp32` | float16 weights for the fully connected ops; the embedding table stays float32, which the Metal GPU delegate needs | CPU; Metal GPU, fully |
| `int8` | `dynamic_wi8_flat16_afp32` | dynamic int8, except float16 for the weights of the fully connected ops that take a 3-D input to a 2-D output, which the Metal GPU delegate refuses as dynamic int8 | CPU; Metal GPU, fully |
| `int4` | `dynamic_wi4b32_fc4_emb8_afp32` | every fully connected weight int4: in blocks of 32 where 32 divides its input dimension and it is wider than one block, otherwise with one scale per output channel (SmolVLA's 720-wide action expert, and a weight whose input is a single block of 32, which the Metal GPU delegate refuses in blocks); embeddings int8 per channel; convolutions, position tables, norms and biases float32. Both lists are read off the float graph and recorded, and the dtype audit fails a file holding an int8 or float linear weight, or an embedding table without one scale a row. In a SmolVLA policy every linear weight's integers are computed by GPTQ, the channelwise ones on one bf16 scale a row, and, where there is a GPU, their scales are tuned ([below](#int4-by-gptq-for-a-vla-policy)) | CPU; Metal GPU, fully, with constant tensor sharing. In LIBERO, the earlier int4 that kept the action expert at int8 cost `lerobot/smolvla_libero` nothing that resolves ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-a-gpu)) |

A recipe name the LLM path takes (`dynamic_wi8_afp32`, say) is taken here too. `verify --model
<output-dir>/<recipe>` runs the file on `--backend cpu`, `gpu` or `npu` through CompiledModel, with
no CPU in the accelerator set: a file the accelerator cannot compile whole is refused with the
runtime's error, not measured on a mixture. On the GPU it asks for float32 activations, and turns
on constant tensor sharing for a file whose embedding table is int8 (`int8`, `int4`): the Metal
delegate builds blockwise int4 weights correctly only with it, and stops on a float32 embedding
table with it, so `fp32` and `fp16` run without it. The manifest records which.

A GR00T N1.7 policy (`groot` in its `config.json`) takes the same command and the same recipes,
in its own environment, `vla-groot` (lerobot 0.7.1 with its `groot` extra, torch 2.14.1,
diffusers 0.39.0, litert-torch 0.11.1, litert-quantizer 0.12.0, ai-edge-litert 2.4.1). Each
recipe becomes four graphs, each with the signature `serving_default`: `embed.tflite` (the
language model's token embedding), `vision.tflite` (the vision tower, to the image features and
the three deepstack features), `llm.tflite` (the language model's layers the action head reads,
on the prompt right-padded to 256 tokens) and `head.tflite` (the action head: every
flow-matching step through the DiT and the action decoder, for the one embodiment the policy
was trained on). `convert.json` gives each graph's inputs and outputs by role and the host's
part between them — the prompt template, the pad and image token ids, where the image tokens
sit, the position rows past the prompt and the key mask; per recipe, each graph's dtype audit
and parity against LeRobot's own module, and the four chained against the policy's
`predict_action_chunk` on four seeded observations with the same noise. A prompt longer than
256 tokens is refused, not cut. GR00T's `int4` also writes with one scale per output channel
every fully connected weight with a block of 32 whose int4 scale would be 0 in float16, which
XNNPACK refuses in blocks (one weight of `nvidia/gr00t17-lerobot-libero_spatial-640`'s vision
tower), and the audit checks each such weight. Its int4 weights are computed by GPTQ
([below](#gptq-over-the-graphs-of-π05-and-gr00t)). On the GPU, `verify` turns constant tensor sharing on for every
graph that holds no float embedding table: `vision`, `llm` and `head` always (they hold no table,
and in `int4` they hold the blockwise weights the Metal delegate builds correctly only with it),
`embed` in `int8` and `int4`.

`convert onnx` of a GR00T policy writes five ONNX graphs per recipe, split by how often a runtime
calls them, as NVIDIA's own N1.7 export splits the policy: `embed.onnx`, `vision.onnx` and
`llm.onnx` (the same three as the LiteRT folder, ids int64), then `head_prefix.onnx`, once per
observation (the vlln, the VL self-attention, the state encoder, and every cross-attention
block's keys and values over the VL features, computed once), and `head_step.onnx`, once per
denoising step (the action encoder at the step's timestep bucket, the DiT reading those keys and
values, the action decoder: the chunk's velocity). The host runs LeRobot's Euler loop over
`head_step`, so the step count is the host's: `convert.json`'s `interface.host.denoising` writes
the loop, and `num_inference_timesteps` (4) is the one the policy was trained with. Each graph
keeps its weights in `<graph>.onnx.data` beside it. It runs in `vla-groot`, which carries onnx,
onnxscript and ONNX Runtime at the `vla` environment's versions. The recipes, each made per graph
from the float32 export, `fp16` and `int8` by ONNX Runtime's tools, `int4` by litetune's own
`MatMulNBits` writer:

| `--recipe` | what it does |
|---|---|
| `fp32` | the float32 export |
| `fp16` | float16 weights for every MatMul and Gemm and the embedding table, read through a Cast to float32; float32 compute |
| `int8` | `MatMulNBits` with 8-bit weights, symmetric in blocks of 32, for every MatMul and Gemm weight, at `accuracy_level` 4: ONNX Runtime may quantize each one's float32 input to int8 to compute it; the graphs' inputs, outputs and other operators stay float32; the embedding table 8-bit |
| `int4` | the same at 4 bits, with `accuracy_level` unset: computed in float32; each weight's integers by GPTQ over the graphs ([below](#gptq-over-the-graphs-of-π05-and-gr00t)), a weight whose input 32 does not divide padded with zero columns to whole blocks; the table 8-bit |

Before `int8` and `int4` quantize, each graph's Transposes of initializers are folded into constant
weights and its constant Gemms (the timestep and AdaLN linears of `head_step`) are made MatMuls,
since ONNX Runtime's weight quantizer takes a MatMul whose weight is an initializer; the folded graph
is checked against the float graph first. The audit fails a recipe in which a MatMul or Gemm still
reads a constant weight in float, directly or through a Transpose.

`convert.json` records each graph's audit (which weights each recipe wrote, and none left float
where the recipe covers it, or the recipe is not published), each graph against LeRobot's module
or its torch rewrite, the head with the host's loop against `get_action`, and the five chained
against `predict_action_chunk` with the same noise, by max and mean |Δ| and by cosine. `verify`
runs such a folder on ONNX Runtime's CPU execution provider, offline and in LIBERO, as it runs the
LiteRT folder. The numbers for `nvidia/gr00t17-lerobot-libero_spatial-640` are in
MEASUREMENTS.md, *GR00T N1.7 as ONNX*.

A π0.5 policy (`pi05` in its `config.json`) takes the same two commands and the same four
recipes, in its own environment, `vla-pi05` (lerobot 0.7.1 with its `pi`, `peft` and `dataset`
extras, `vla-litert-export`'s pins, and the ONNX exporter and runtime). `convert litertlm` writes four graphs per recipe, each
with the signature `serving_default`: `embed.tflite` (the token embedding), `vision.tflite`
(SigLIP and the projector on one camera's 224×224 image, run once per camera), `prefix.tflite`
(Gemma 2B on every camera's image tokens and the prompt, to each layer's keys and values) and
`head.tflite` (the action expert on those keys and values, the ten Euler steps unrolled, to the
chunk of 50 actions). `convert onnx` writes the same first three and `step.onnx` in place of the
head, one denoising step, the host running LeRobot's Euler loop as `convert.json`'s
`interface.host.denoising` writes it. The host's part, recorded in the interface, is LeRobot's:
the preprocessor, which writes the robot's state into the prompt as 256 bins and tokenizes with
`google/paligemma-3b-pt-224` (a gated repository whose licence your Hugging Face account must
have accepted), the prompt padded to the policy's `tokenizer_max_length` (200), the prefix's pad
mask and positions, and the postprocessor. A folder converted from a `tune` output carries the
tokenizer LeRobot saved into the tuned policy, as `tokenizer/` with the processor files, and its
interface names that folder (`tokenizer_source` `folder`) instead of the Hub id; either way the
interface records `tokenizer_fingerprint`, a sha256 of what the tokenizer computes, which a
tuned policy's copy shares with the Hub tokenizer it was saved from and which keys `verify`'s
closed-loop reference. `verify` holds the tokenizer the policy loads to that fingerprint, offline
and in the closed loop. A camera the checkpoint declares empty is masked out of every attention,
so the host feeds it zeros and skips the vision graph for it. Takes prompts up to
`tokenizer_max_length`, and PaliGemma 2B with the Gemma 300M expert on square images with one
normalization across preprocessor, postprocessor and config (the interface records all three).
The interface's `n_action_steps` is the checkpoint's own; `closed_loop_n_action_steps` is the 10
that `verify`'s LIBERO closed loop runs of each chunk. Each graph is compared with LeRobot's
module and the four chained against `predict_action_chunk` with the same noise, as for GR00T; an
fp32 whose chain is off by more than a thousandth of the mean |action|, or, for ONNX, whose
cosine with the policy is under 0.9999, fails. Its LiteRT `int4` is GR00T's: computed
by GPTQ ([below](#gptq-over-the-graphs-of-π05-and-gr00t)), every linear weight int4, with one scale per output channel for every fully
connected weight whose input a block of 32 does not divide (SigLIP's MLP down projections, 4,304
wide), every one with a block whose int4 scale would be 0 in float16 and every one a single block
wide, and the weights each rule chose recorded in `convert.json`;
its ONNX `int8` and `int4` are GR00T's `MatMulNBits`, an input a block does not divide padded to
whole blocks, `int4` by GPTQ over the graphs as GR00T's, but for the embedding table: it is 8-bit with one scale per hidden column, read through a
DequantizeLinear after the Gather, where GR00T's has one scale for the whole table, which moved
π0.5's int8 actions far from the policy's ([notes/vla.md, *π0.5*](notes/vla.md#π05)).
Its ONNX `fp16` is GR00T's too: the fp16 folder halves the download.
`verify` runs either folder on the CPU or, with `--backend gpu`, on the GPU: the LiteRT graphs
through CompiledModel's GPU accelerator in float32, on a Mac each graph without a float
embedding table sharing its constants, all four fully accelerated; the ONNX graphs on
onnxruntime's CUDA provider on Linux and its WebGPU provider elsewhere, the CPU fallback off and
the run's profile read for where each operator ran, every operator on the GPU provider. The
numbers for
`lerobot/pi05_libero_finetuned_v044` are in MEASUREMENTS.md, *A robot policy: π0.5 in LIBERO*.

#### int4 by GPTQ for a VLA policy

A SmolVLA policy's `int4` is computed by GPTQ, as on the LLM path ([int4 by GPTQ](#int4-by-gptq)),
with the policy's own data, and so is a π0.5 and a GR00T N1.7 policy's in `convert litertlm`
([below](#gptq-over-the-graphs-of-π05-and-gr00t)). What is done next for SmolVLA depends on the
machine, with no flag to set:

- **With a GPU, the file is tuned and no layer is kept at int8 for accuracy.** `convert litertlm` and
  `convert onnx` put every linear layer on the four-bit grid of their format (in LiteRT the 720-wide
  action expert has one scale per output channel, for blocks of 32 cannot hold it) and tune what is not an integer (the
  scales, one bias per output, the norms) until the actions are close to the float policy's: 400
  steps of 8 frames, against the float policy on the same frames and noise. It takes CUDA or a
  Mac's GPU with 14 GB of memory free. On an M5 Pro the whole conversion took 55 minutes in ONNX
  and 59 in LiteRT; where tuning would take more than half of `--timeout-s`, it is given up and the
  file is made as without a GPU. It draws up to 800 frames of twelve episodes a task, and holds out
  a sixth of those episodes to choose the best step by. The integers stay GPTQ's.
- **Without one, GPTQ's file is kept as it is.** Every linear layer is still four bits, in both
  formats. So it is for a policy that cannot be tuned: too few
  episodes, or a tuning that brings the actions less than 10% nearer. `int4_weights.tuning` in
  `convert.json` says which was done and why, and so does the int4 check's line.
  `LITETUNE_DEVICE=cpu` asks for this file on a machine with a GPU.
- **A tuned file the check does not keep is not replaced.** Where the tuned policy does not
  export, or its file fails the script's own check, int4 is not written, in both formats: GPTQ
  without tuning is not run after it, since that pass is on the CPU, and no other int4 file is
  built in its place. The reason is in the int4 check and on the script's stderr as it happens;
  `LITETUNE_DEVICE=cpu` asks for the untuned file.

The untuned file is made so:

- **Calibration frames.** 256 frames drawn (seed 0) evenly over the tasks of the training
  episodes of a split `prepare` wrote, two episodes a task and at least 32 in all: `--calibration-data split.json`, when given; otherwise the split
  `tune` recorded in its `litetune.json`, when it is on this machine and hashes as recorded;
  otherwise, for a policy that is not a `tune` output (a Hub policy downloaded as it is), the
  split `prepare` writes with its defaults (seed 0, its held-out share per task) for the dataset
  the policy's `train_config.json` names in `dataset.repo_id`, an owner/name Hub id: LeRobot's
  local copy of it (under `$HF_LEROBOT_HOME`, by default `$HF_HOME/lerobot`), else the Hub. A
  dataset folder of your own is given with `--calibration-data`, as a split `prepare` wrote. `verify` on that same default split scores the held-out
  episodes, which GPTQ never reads.
  The dataset is held to the split's digests, as `tune` and `verify` hold it. Each frame goes
  through the policy's own preprocessor and `predict_action_chunk`, so every linear layer sees
  its input as the exported graph computes it, the action expert at each flow-matching step.
- **GPTQ.** Every linear layer is computed by GPTQ from its input's Hessian over those frames,
  in the order the policy runs them, each reading the output of the layers already quantized, on
  the grid its rule writes: blocks of 32, or, in LiteRT, for a weight whose input 32 does not
  divide (the 720-wide action expert) or that is one block wide, one scale per output channel,
  rounded to a bf16 mantissa, with integers in [-7, 7], which litert-quantizer's channelwise
  min-max int4 reads back to the same integers and scale. In ONNX every weight is in blocks of
  32, the 720-wide ones padded with zero columns to whole blocks, as `MatMulNBits` stores an
  input its block does not divide. Frames run in batches of 16 where that leaves the
  actions as they are. A LayerNorm whose output linear layers read directly is folded
  into them first, and kept only when the policy's actions on the trace inputs move by at most
  1e-4: the converter otherwise folds it into those weights itself and takes them off the grid.
  The policy with those weights is exported again and quantized with rules that read the
  weights back instead of rounding them, plus the channelwise int4 rules for the weights 32 does
  not divide and the ones a single block wide. A weight the converter
  multiplies by a constant keeps GPTQ's integers, its scales multiplied by the constant's size,
  the integers negated for a negative one (SmolVLA's Euler step folded into its action
  projection); a block weight holding -8 under a negative constant cannot be written so.
- **The check.** Each int4 block-32 weight of the written file must equal a different weight
  GPTQ wrote, or hold several of them row after row, each whole (an exporter that fuses
  weights), and each channelwise int4 weight must hold a GPTQ weight's integers, or their
  negation, its row scales that weight's times one factor: 1, or the constant the converter
  folded into that same tensor of the float file. A GPTQ weight the file does not hold must be
  one the graph never reads. A file that fails this is not published, and neither is one
  holding a weight the int4 rule rounded to nearest, a constant multiple of a GPTQ weight
  included.

Where there is no split to calibrate on -- a policy that names no dataset in its
`train_config.json`, a `tune` output whose recorded split is gone or changed, a named dataset
`prepare` cannot split (the Hub not answering, the dataset not readable or not one a policy trains
on) -- `int4` is not written and the run's other recipes are: the calibration check says why,
failed where `prepare` failed and could not check otherwise, and what to do: run `litetune
prepare` on your own LeRobot dataset, tune on its split and convert the tune output, or, for
`convert litertlm`, give a split `prepare` wrote with `--calibration-data`; for a `tune` output
whose split is no longer where its `litetune.json` records it, put the split back there. A split
given with `--calibration-data` that cannot be read is an error: the run stops before it
converts anything. A GPTQ step that
stops part way, too few frames, a layer no frame reached, or the quantizer refusing GPTQ's
weights leave `int4` unpublished the same way: its check could not check, and `convert.json`'s
`int4_weights` says why. A block-32 int4 recipe asked for by its own name is rounded to nearest
by the quantizer, and its build check reads `!` with that said. `int4_weights` records the
calibration split by name and digest, the frames and episodes, the layers GPTQ computed, the
norms folded, the weights off the grid, and how the file compared.

#### GPTQ over the graphs of π0.5 and GR00T

`convert litertlm --recipe int4` of a π0.5 or a GR00T N1.7 policy computes every linear layer its
graphs read by GPTQ, on the calibration frames above (the same three sources, the same 256
frames). Each frame goes through the policy's own preprocessor and `predict_action_chunk`,
which records what each graph is fed; a frame of another prompt width, camera set, image grid or
embodiment than the graphs were cut for is left out and counted. GPTQ then runs graph by graph,
in the order the chain runs them: π0.5's vision graph on each camera's image, its prefix graph on
the prefix built from the quantized vision graph's tokens, its action head on the quantized
prefix's keys and values with the frame's noise; GR00T's vision graph, its language model on the
quantized vision graph's features, its action head on the quantized language model's output.
Within a graph the layers are quantized group by group, each group reading the output of the
groups already on the grid, the per-layer blocks replayed one by one; a layer an action head
calls at every flow-matching step is measured up to its last call of the frame. GPTQ and the
calibration frames run torch on as many threads as the machine has logical CPUs (`os.cpu_count()`),
whatever count the LiteRT parity runs keep. GR00T's frames are read before its action head is cut
to the policy's embodiment, and GR00T's embodiment-specific weights of its action head and its
vision patch projection are computed as linear layers too; the state encoder's, which run on
one row, are written as FULLY_CONNECTED in int4's head graph so that int4's rules take them
(the other recipes keep them as LeRobot's batch matmul). π0.5 leaves out a frame
whose prompt its tokenizer would cut, as its export refuses one. A weight is put on the grid its
rule writes: blocks of 32, or one scale a row where 32 does not divide its input, or where a
block of 32 would have a float16 scale of zero. The three graphs are exported again from those
weights and quantized with the readback rules, the embed graph from its float file, and the
check above holds the four files together. The run's other recipes are built before GPTQ
starts, and its answer is written after each: a run that ends during one of them, during GPTQ
or during int4's build after it, at `--timeout-s` or by a crash, writes the recipes it
finished, and the recipe it was building, those after it and `int4` are not written, each check
saying why. To build the rest, run the same command again asking with `--recipe` for those
recipes only, into the same `--output-dir` or a new one: a run that asks for a recipe whose
folder is already there is refused before anything is built, so the recipes written are kept as
they are. A run that ends so after its whole answer is written is checked and written as one
that exits normally.

`convert onnx --recipe int4` runs the same GPTQ over its own graphs, on the split `tune`
recorded or, for a Hub policy, prepare's default split of the dataset its `train_config.json`
names (`convert onnx` takes no `--calibration-data`): π0.5's vision, prefix and step graphs,
GR00T's vision, llm, head_prefix and head_step. The prefix (π0.5) and the language model (GR00T)
are fed the rows of the recipe's own 8-bit embed graph. The step graph is calibrated at
every step of the host's Euler loop, on the quantized prefix's keys and values (π0.5) or the
quantized head_prefix's outputs (GR00T), each step's input the chunk the step graph computed
before it was quantized. The grid is the ONNX one: symmetric blocks of 32, a weight whose input
32 does not divide padded with zero columns to whole blocks. Each weight of a folded graph is
matched to the layer it equals by value, GR00T's embodiment weights and its vision patch
embedding included, and written as `MatMulNBits` holding GPTQ's integers; a weight no single
layer equals, or whose layer no frame reached, would be rounded to nearest, and leaves `int4`
unpublished with the weights named in its check.
Every written graph is read back and must hold each packed weight as written, or nothing is
published. Without GPTQ, `int4` is not written, as above. GPTQ runs before every recipe, and
the answer is written after each: a run that ends during a recipe, at `--timeout-s` or by a
crash, writes the recipes it finished, and the recipe it was building and those after it are
not written, each check saying why. To build the rest, run the same command again asking with
`--recipe` for those recipes only, into the same `--output-dir` or a new one: a run that asks
for a recipe whose folder is already there is refused before anything is built, so the recipes
written are kept as they are.

```bash
litetune convert onnx --model tuned --output-dir onnx \
                 --recipe fp32 --recipe fp16 --recipe int8 --recipe int4
```

`convert onnx` exports the same sampler as one ONNX graph per recipe into `<output-dir>/<recipe>/`
(`model.onnx` and its `model.onnx.data`, the processor files and `convert.json`). Every recipe is
made from the fp32 export:

| `--recipe` | what the graph holds | an engine that runs it needs |
|---|---|---|
| `fp32` | the export as it is | standard ONNX operators (opset 18) |
| `fp16` | every float32 initializer of at least 1024 values stored as float16 and read through a `Cast` to float32: float16 weights, float32 activations, the meaning `fp16` has in `convert litertlm`. It halves the file; ONNX Runtime 1.32.0's CPU provider folds each such `Cast` when it loads the graph, so the session holds those weights in float32 | `Cast` from float16 |
| `int8` | every `MatMul` that reads a weight as `com.microsoft::MatMulNBits`: 8-bit weights, symmetric, blocks of 32, `accuracy_level` 4 (ONNX Runtime may quantize the operator's float32 input to int8 to compute it), after each `Transpose` of a weight is folded into the weight; the weights other operators read (a `Gemm`, a `Gather`, a `Conv`) stay float32 and the report names them | ONNX Runtime's `MatMulNBits` contrib operator |
| `int4` | every MatMul and Gemm that reads a constant weight as `com.microsoft::MatMulNBits`: 4 bits, one float32 scale per row and block of input columns, `accuracy_level` unset, each weight packed once for every flow-matching step that reads it, and the token table int8 with one scale a row. Tuned on a GPU: every weight in blocks of 16 with a 4-bit zero point each. Without a GPU: symmetric blocks of 32, SmolVLA's 720-wide action expert padded with zero columns to whole blocks. The other float32 initializers as `fp16` writes them | ONNX Runtime's `MatMulNBits` contrib operator |

The `int4` integers are computed by GPTQ with the frames `convert litertlm` uses
([above](#int4-by-gptq-for-a-vla-policy)), of the training episodes of the split a
`tune` output records in its `litetune.json`. The graph's weights are the policy's own linear
layers, each found by its value, so GPTQ's integers go into the file as they are; the
written file is read back and must hold every packed weight as written, or nothing is published.
`convert onnx` takes no `--calibration-data`: a policy that is not a `tune` output (a Hub
policy downloaded as it is) is calibrated on the default split of the dataset its
`train_config.json` names, as on the LiteRT path; for one with no such dataset `int4` is not
written, and the other recipes are. In LIBERO, on `lerobot/smolvla_libero`, `fp16`, and `int4` by
GPTQ tuned on a GPU as litetune 0.13.0 to 0.13.3 wrote it, cost nothing that resolves
([MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-a-gpu)). It runs in the `vla` environment (Python
3.12 to 3.14, run on 3.12), and `verify` runs such a folder on ONNX Runtime's CPU execution
provider only.

For `int8`, the exporter reads most linear weights through a `Transpose`,
which ONNX Runtime's quantizers skip, so `int8` first folds each `Transpose` of a weight into the
weight, and publishes nothing unless the folded graph gives the fp32 graph's actions on the
parity inputs within 1e-4. ONNX Runtime's `MatMulNBitsQuantizer` then writes every `MatMul` that
reads a weight as a com.microsoft `MatMulNBits`: 8-bit weights, symmetric, blocks of 32, at
`accuracy_level` 4, which lets ONNX Runtime quantize the operator's float32 input to int8 in the
same blocks to compute it; the graph's inputs, outputs and other operators stay float32. A folder
where any such `MatMul` is not an 8-bit `MatMulNBits` at that level is not published, and an
engine that runs the int8 graph needs that operator. The check counts the `MatMul`s of the main
graph only, so int8 of a graph that holds subgraphs (an `If`, `Loop` or `Scan` body) or local
functions ends `could_not_check` and is not published; SmolVLA's export holds none. The quantizer
takes `MatMul` only, so the weight initializers other operators read are left unquantized in
float32, and the report names them by operator: on
`lerobot/smolvla_libero`, the state projection's `Gemm`, the token and position embedding tables
a `Gather` reads, and the vision patch embedding's `Conv`.

What int8 buys is size; on a CPU it is close to fp32's speed, not faster. On a LoRA tune of
`lerobot/smolvla_libero` its weights file is 0.64 GB against fp32's 1.63 GB. In LIBERO on the CPU
it succeeded in 0.7825 of 400 episodes, with the float policy at 0.7850, a cost that does not
resolve. On ONNX Runtime's CPU provider with 4 threads one action chunk took 2.972 s against
fp32's 2.563 s on an x86 CPU; for `lerobot/smolvla_libero` itself on an M5 Pro Mac, 1.005 s against
0.803 s. The int8 of 0.12.3 had `accuracy_level` unset, which turns the weights back into float32
inside every call: 4.009 s on the same x86 CPU, 1.142 s on the Mac. Converting such a file again
makes it faster.

An app that runs `model.tflite`, or the ONNX folder's `model.onnx`, whose `convert.json` carries
the same `interface` block, does what LeRobot's processors do around it, as `convert.json`'s
`interface` spells out: images as float32 in [-1, 1] resized with padding, the instruction
tokenized and padded to the language width, the state normalised and zero-padded, standard
normal noise in, and the actions out normalised and padded, before the post-processor turns
them into robot units.
