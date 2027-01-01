# What was measured, and what it established

Numbers for `litetune`. The first sections are `functiongemma-270m-it`
LoRA-tuned on `google/mobile-actions`, scored on 640 held-out single-call
examples; exact match means the tool name **and** every argument value. Each
section after them is another family: `gemma-3-270m-it` with the second scorer,
`gemma-4-E2B-it`, converted from its base weights and then fine-tuned on text, pictures and sound clips,
`Qwen3-0.6B`, the first that is not a Gemma, `gemma-3-1b-it`, the other size one export rule claims, and
`Qwen2.5-0.5B-Instruct`, the first checkpoint here on which channelwise four bits
produced a score, then the larger Qwen sizes, Granite 4.1, MiniCPM5, Qwen 3.5,
LiquidAI's LFM2 and LFM2.5 checkpoints, and NVIDIA's Nemotron 3.5 Bolt E2B and E4B beside
Gemma 4 E2B and E4B. Then what four bits cost: rounded to nearest, by GPTQ, with the
embedding table at int4, with one table for the embedding and the head, and with GPTQ's
int4 tuned on a GPU toward the float model (`int4-tuned`). Then
`functiongemma-270m-it` again, measured through the runtime's tool path the way an
application calls it, and the same way Gemma 4 E2B, Nemotron 3.5 Bolt E2B and E4B,
LFM2.5-350M and LFM2-700M, Qwen3-0.6B and Qwen2.5-0.5B-Instruct, and Qwen3.5-0.8B; then
`gemma-3-270m-it` and
`Qwen2.5-0.5B-Instruct` trained to answer with JSON a schema describes, and
`gemma-3-270m-it` trained to choose one of an application's options rather
than to write an answer; the sections after those cover EmbeddingGemma 2 and bge-small-en-v1.5,
NPUs, GPUs, LoRA files, ONNX folders, MiniCPM5, Granite 4.1, FunctionGemma and the tool path as
ONNX folders, `.litertlm` files with float32 and float16
weights, a LoRA trained on a 4-bit base, on Qwen3-1.7B, Qwen3-8B and Gemma 4 31B, and fine-tunes made on torch 2.15.0, transformers 5.27.1 and peft 0.22.0 against the stack before; then three language models that read pictures, LFM2.5-VL-450M, SmolVLM2-500M and InternVL3-1B, tuned on pictures and converted with their vision encoders; then SmolVLM2-500M tuned on videos, and Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips; then three Whispers, tiny, base and small, converted untuned and
measured in eight languages, and tuned to transcribe Swahili speech. The last three are not language models: SmolVLA and GR00T N1.7, robot policies,
converted to LiteRT and to ONNX and measured by the tasks they complete in LIBERO's simulator,
and π0.5, converted, compared with its float policy offline and its LiteRT and ONNX int8
measured in LIBERO's simulator.

This file exists so the README and docs/ can be a usage guide. It is the longer story:
what reproduced, what did not, and which published claims were withdrawn.

Commands recorded before litetune 0.11.0 omit the format, which `convert` did not take
then. From 0.11.0 on, write `litetune convert litertlm ...` to reproduce them.

Every paired interval here follows litetune 0.12.3's rule, recomputed from its n and its
discordant count: McNemar's, never narrower than the rule of three, 3/n, so a difference with
two discordant rows or fewer reads ±3/n, not ±0.0000 ([docs/verify.md](docs/verify.md)). The
averages over seeds in "Training on torch 2.15.0 and transformers 5.27.1" and "A LoRA on a 4-bit
base (QLoRA)" have intervals of their own, named there, and so do "SmolVLM2-500M on video:
CLEVRER" (Tango's) and "Speech to text: Whisper on FLEURS Swahili" (a paired bootstrap). litetune 0.13.3 and later reports Tango's
score interval instead ([docs/verify.md](docs/verify.md)); the intervals here are not
recomputed, and whether each one resolves is the same under both.

## Which runtime a number was taken on

Every litetune from 0.1.0a1 to 0.1.9 pins the same toolchain:
`litert-lm==0.16.1` for the candidate, `litert-torch-nightly==0.10.0.dev20260826`
for conversion (with `litert-lm-builder==0.16.1` from 0.1.4), and `torch==2.5.1`,
`transformers==5.16.1`, `peft==0.20.0` for training and the float reference. The
sections below name the runtime they ran on where they record one; the phone
sections ran a runtime of their own.

litetune 0.2.0 – 0.3.0 pin `litert-lm==0.17.1`, and that runtime does not give
0.16.1's answers. Nor does one CPU give another's. Measured 2026-09-27 on
Linux x86-64, CPU backend, through litetune's own driver scripts, each version
in its own environment and each run on its own copy of the bundles, with no
weight cache from another run beside it. The bundles were litert-community's
`gemma3-270m-it-q8` and `gemma3-1b-it-int4` and a FunctionGemma bundle this
project converted and keyed `fp32`; each of twelve prompts was prefilled and
one fixed sentence scored after it with `run_text_scoring`, which no sampler or
detokenizer touches -- the model's arithmetic and nothing else.

| Per-token scores identical, of 36 prompt-bundle scorings | same runtime | 0.16.1 against 0.17.1 |
|---|---|---|
| same CPU model, another run or machine | **36** | **1** |
| Intel Xeon @ 2.20GHz against AMD EPYC 7B12 | **0** | 0 |

Six builds took part, each on a machine drawn from a pool of 32-vCPU ones: four
landed on the Intel model and two on the AMD one. The two that recorded their
CPU features showed AVX2 and FMA and none of AVX-512 or AMX. Two builds did not
record their CPU and are placed with a model because their scores equal that
model's recorded builds' to the bit -- an inference, not a record. Within a CPU
model every run reproduced every
score to the bit, across machines and, on 0.17.1 on the Intel model, with 1, 4,
8, 16 or 32 threads alike; across the two models not one scoring did, by as much
as 1.52 nats on a single token, and across the two runtimes one did, by as much
as 1.33.
So a litert-lm number belongs to a runtime version *and* a CPU, and two compare
only when both match. The model name is not enough to say two CPUs match: the
machine FunctionGemma's tool-path section's 0.17.1 runs used reports the same
`Intel(R) Xeon(R) CPU @ 2.20GHz` as the Intel builds above but has AVX-512,
which the one Intel build that recorded its features did not, so a CPU is its
name and its features together. From 0.2.0 a `verify` manifest records
the CPU its candidate ran on beside the runtime, wherever the driver could read
it. The sections below
name their runtime and, apart from the 0.17.1 runs, not
their CPU, and those taken on machines drawn from a pool may have landed on
different CPU models.

The same holds for what litetune scores. litetune's driver scripts on one
machine -- twelve prompts in both prompt modes on the three bundles,
and forty held-out tool-path rows with the grammar off and on -- gave the same
output on 152 of 152 when 0.16.1 ran twice, and on 47 of 152 between 0.16.1 and
0.17.1. That pair was taken on the AMD model, by the same inference; a second
0.17.1 run, whose scores place it with the Intel model, matched the first on 43 of 152, which is the CPU
and not nondeterminism. What in the runtime changed the arithmetic is not
isolated. Between the tags LiteRT-LM moves its LiteRT dependency three times, across two
XNNPACK updates and changes to int8 and dynamically quantised fully-connected
kernels; its own call parser, prompt rendering and the binding calls litetune
makes read the same, apart from integers the parser now returns as integers.

Neither version is shown to be the more accurate: that needs both scored
against the float model on one CPU, and it is not done here -- the banking77
re-measurement below scores eight bundles against it on both, but not on a CPU
the two runs are shown to share. The FunctionGemma bundle in
these runs is an early conversion that answers most tool-path rows with several
calls, so its exact match says nothing about quality and is not quoted. On the
Intel model a scoring process, three bundles in turn, peaked at 1.07 to 1.14 GiB
resident, whatever the thread count.

One behaviour changed that a number can hide. Where a bundle carries no
SentencePiece tokenizer, v0.16.1 refused to create a conversation with the
grammar on; v0.17.1 logs a warning and decodes without the grammar
(`gemma3_data_processor.cc`, `function_gemma_data_processor.cc`). litetune reads
the bundle's tokenizer sections first and refuses that mode itself, so a
grammar-on number is never unconstrained output.

So two numbers compare only when they name the same runtime. The sections below
keep their 0.16.1 numbers; one taken on 0.17.1 goes beside them and never in
place of them.

Re-measured on 0.17.1 so far: the four banking77 eight-bit pairs, below; the
four-bit recipes on the same four checkpoints, in *Four bits on litert-lm
0.17.1*; the tuned Gemma 4 E2B's two eight-bit bundles, in *Gemma 4 E2B on
litert-lm 0.17.1*; and FunctionGemma's tool path, in *The same checkpoint on
litert-lm 0.17.1*. Each of those was taken again on litert-lm 0.18.0, the runtime
0.4.0 – 0.7.2 pin, in *The 0.17.1 re-measurements again on litert-lm 0.18.0*, after the
banking77 sections. The rest has not been; among it the headline FunctionGemma
runs, the conversions of Gemma 4's base weights and the runs on untuned bases
are `verify` numbers taken on 0.16.1, and the phone runs ran on the device.

### Which runtime each release pins

| litetune | candidate runtime | conversion | training and float reference |
|---|---|---|---|
| 0.1.0 – 0.1.9 | `litert-lm==0.16.1` | `litert-torch-nightly==0.10.0.dev20260826`; `litert-lm-builder==0.16.1` from 0.1.4 | `torch==2.5.1`, `transformers==5.16.1`, `peft==0.20.0` |
| 0.2.0 – 0.3.0 | `litert-lm==0.17.1` | `litert-torch-nightly==0.10.0.dev20260926`, `litert-lm-builder==0.17.1`, and the LiteRT, quantizer and converter packages it requires pinned | unchanged |
| 0.4.0 – 0.4.1 | `litert-lm==0.18.0` | `litert-lm==0.18.0` and `litert-lm-builder==0.18.0`; `litert-torch-nightly` and the LiteRT, quantizer and converter pins unchanged | unchanged |
| 0.4.2 – 0.6.0 | `litert-lm==0.18.0` | unchanged | unchanged on Python 3.10 – 3.12; `sentencepiece==0.2.1` in place of 0.2.0 on Python 3.13 |
| 0.7.0 – 0.7.2 | `litert-lm==0.18.0` | unchanged | unchanged; EmbeddingGemma 2 trains in an environment of its own: `torch==2.9.1`, `torchvision==0.24.1`, `transformers==5.19.0`, `sentence-transformers==6.1.0`, `pillow==12.3.0`, `tokenizers==0.23.3`, `huggingface-hub==1.33.0`, `safetensors==0.8.0` |
| 0.7.3 | `litert-lm==0.18.0` | unchanged; `convert --npu` (`convert litertlm --npu` from 0.11.0) compiles in environments of its own: an EmbeddingGemma 2 encoder with `ai-edge-litert==2.3.0`, `ai-edge-litert-sdk-qualcomm==2.3.0` (its sdist, sha256-pinned), `litert-lm-builder==0.18.0` and `flatbuffers==25.12.19`; an LLM bundle with the conversion pins plus the same SDK and `flatbuffers` | unchanged |
| 0.8.0 – 0.8.2 | `litert-lm==0.18.0` | unchanged; a Gemma 4 checkpoint tuned on pictures exports with the conversion pins plus `torchvision==0.29.2` | unchanged; a Gemma 4 checkpoint tuned on pictures trains with the training pins plus `torchvision==0.20.1` and `pillow==12.3.0` |
| 0.9.0 – 0.9.1 | `litert-lm==0.19.1` | unchanged | unchanged |
| 0.10.0 – 0.10.2 | `litert-lm==0.20.0` | unchanged | unchanged |
| 0.10.3 – 0.10.4 | `litert-lm==0.20.0` | unchanged for an LLM; an EmbeddingGemma 2 checkpoint converts in an environment of its own, without `litert-torch`: `litert-lm-builder==0.18.0`, `numpy==2.0.2`, `huggingface-hub==1.33.0`, `protobuf==7.36.2`, `flatbuffers==25.12.19` and `ai-edge-litert==2.3.0`; `convert --npu PTL|LNL` (`convert litertlm --npu PTL|LNL` from 0.11.0) compiles with `ai-edge-litert==2.3.0`, `ai-edge-litert-sdk-intel==2.3.0`, `openvino==2026.3.1` and the versions `envs.NPU_INTEL` pins beside them | unchanged |
| 0.11.0 | `litert-lm==0.20.0`; an ONNX folder runs on `onnxruntime-genai==0.20.0`, `onnxruntime==1.32.0` and `numpy==2.4.6` | unchanged for `convert litertlm`; `convert onnx` builds in an environment of its own with those three plus `torch==2.15.0`, `transformers==5.26.0`, `onnx==1.23.2`, `onnx-ir==1.1.0` and `onnxscript==0.7.2`; a Gemma 4 checkpoint tuned on audio clips exports with the picture pins of 0.8.0 | unchanged; a Gemma 4 checkpoint tuned on audio clips trains in an environment of its own: the training pins with `torch==2.9.1` in place of 2.5.1, plus `torchvision==0.24.1` and `pillow==12.3.0` |
| 0.11.1 – 0.11.2 | `litert-lm==0.20.0`; a `cpu-*` ONNX folder runs on the 0.11.0 pins, a `webgpu-*` folder on those plus `onnxruntime-ep-webgpu==0.6.0`, and a `cuda-*` folder on `onnxruntime-genai-cuda==0.20.0`, `onnxruntime-gpu==1.32.0`, `numpy==2.4.6` and the CUDA 13 libraries from PyPI at the versions `envs.ONNX_RUNTIME_CUDA` pins | unchanged | unchanged |
| 0.12.0 – 0.12.2 | `litert-lm==0.20.0`; ONNX folders as in 0.11.1 | unchanged for a language model; a robot policy converts in environments of its own (`envs.VLA_LITERT_EXPORT`, `envs.VLA_GROOT`): `lerobot==0.7.0`, `torch==2.14.1`, `litert-torch==0.10.0`, `ai-edge-litert==2.3.0` | unchanged for a language model; a robot policy trains in `envs.VLA` (`lerobot[smolvla]==0.7.0`, `torch==2.15.0`) or `envs.VLA_GROOT`, and LIBERO runs in `envs.VLA_SIM` / `envs.VLA_GROOT_SIM` |
| 0.12.3 – 0.12.4 | `litert-lm==0.20.0`; ONNX folders as in 0.11.1; a GR00T ONNX folder is checked offline in `envs.VLA_GROOT`, on `onnxruntime==1.32.0` | unchanged, except that `envs.VLA_GROOT` adds `onnx==1.23.2`, `onnx-ir==1.2.0`, `onnxscript==0.7.2` and `onnxruntime==1.32.0`, for `convert onnx` of a GR00T policy | unchanged |
| 0.13.0 | `litert-lm==0.21.0`; ONNX folders on `onnxruntime-genai==0.20.0` (`-cuda` for a `cuda-*` folder), `onnxruntime==1.32.0` (`onnxruntime-gpu==1.32.0` for CUDA, plus `onnxruntime-ep-webgpu==0.6.0` for WebGPU) and `numpy==2.5.5`; a phone's NPU on LiteRT-LM 0.21.0 with QNN 2.53.0, an Intel NPU on `native-v0.21.0` | `litert-torch==0.11.1`, `litert-lm-builder==0.21.0`, `ai-edge-litert==2.4.1`, `litert-quantizer==0.12.0`, `litert-converter==0.6.0`, `transformers==5.27.1`, `numpy==2.5.5`; `convert onnx` on `torch==2.16.0`, `onnx==1.24.0`, `onnx-ir==1.2.0`; `--npu` on QAIRT 2.53.0.261127 for a phone (SDK 2.5.0 for an EmbeddingGemma 2 encoder, `litert-torch-nightly==0.12.0.dev20261221` with SDK nightly 2.6.0.dev20261221 for a language model), QAIRT 2.52 for QCS8275 (SDK 2.4.1), `ai-edge-litert==2.5.0` with `openvino==2026.5.0` for Intel; robot policies on `lerobot==0.7.1` and `transformers==5.22.2`, with `torch==2.15.0` for a SmolVLA policy's ONNX export and `torch==2.14.1` for its LiteRT export and a GR00T N1.7 policy's | `torch==2.15.0`, `transformers==5.27.1`, `peft==0.22.0`, plus `bitsandbytes==0.51.0` for a base held in 4 bits; robot policies on `lerobot==0.7.1` and `transformers==5.22.2`, with `torch==2.15.0` for SmolVLA and `torch==2.14.1` for GR00T N1.7, LIBERO on `hf-libero==0.1.6` and `mujoco==3.3.7`; Python 3.12 or newer |
| 0.13.1 – 0.13.2 | unchanged | unchanged, except that `envs.EXPORT_VISION`, which exports a checkpoint tuned on pictures or sound clips, adds `num2words==0.5.14` | unchanged, except that `envs.TRAIN_VISION` and `envs.TRAIN_AUDIO` add `num2words==0.5.14` |
| 0.13.3 | unchanged | unchanged, except that `convert onnx` of Gemma 4 and Nemotron 3.5 Bolt runs in `envs.ONNX_MOBIUS` (`mobius-onnx==0.2.0` with `torch==2.15.0`, `transformers==5.27.1`, `onnx==1.24.0` and the versions it pins beside them), and a video's frames are read in `envs.VIDEO_FRAMES` (`torchcodec==0.17.0` and the system's `ffmpeg`) | unchanged, except that a picture model held in 4 bits trains in `envs.TRAIN_VISION_QLORA`, which adds `bitsandbytes==0.51.0` and `accelerate==1.16.0` |

To reproduce a published number, install the release that took it: every section
of this file that `verify` produced on litert-lm 0.16.1 was taken with
0.1.x, so `pip install litetune==0.1.9`. The ones taken on 0.17.1 ran `main`
before 0.2.0, at a commit each names, on the runtime 0.2.0 pins, and say whether
their bundle was converted by 0.1.x or by that commit. The section taken on 0.18.0
ran the code of pull request #67 before it was merged, on the runtime 0.4.0 pins,
and says which bundles it converted again. The phone sections ran on the
device.
Up to 0.1.9 the conversion environment pinned `litert-torch-nightly` but not the
quantizer and converter packages it requires, so it took whichever were newest
the day it was built; `convert` recorded what it got in its report's
`toolchain.resolved`.

### The banking77 sections on litert-lm 0.17.1

The four banking77 eight-bit pairs were verified again on 2026-09-28 with
litetune at commit 0744a1e (unreleased; it reports itself as 0.1.9) on
litert-lm 0.17.1. Nothing was retrained or re-converted: each bundle's SHA-256
equals the one `convert` recorded when 0.1.6, 0.1.7 or 0.1.8 built it, and the
reference checkpoint, the 600 held-out rows of split `0c7505b2b6f69ab1`, the
scorer, the prompt mode and the declared decoding are each section's. `main`'s
`convert` pins a newer conversion stack, and a bundle it builds is not measured
here. The candidate's CPU is recorded, `Intel(R) Xeon(R) CPU @ 2.20GHz` with
AVX-512 and 12 vCPU, and the reference ran on cuda.

Three things changed between each section's two runs, not one: the runtime; the
transport, which is now litert-lm's Python API in one process per split rather
than `litert-lm run` per prompt (#50), and which gave byte-identical text in 36
of 36 comparisons on 0.16.1; and possibly the CPU, which the 0.16.1 runs did
not record. So a difference between the two runs is not attributed to the
runtime.

Cost of conversion, float minus candidate, with its discordant rows:

| | `dynamic_wi8_afp32`, 0.16.1 | `dynamic_wi8_afp32`, 0.17.1 | `weight_only_wi8_afp32`, 0.16.1 | `weight_only_wi8_afp32`, 0.17.1 |
|---|---|---|---|---|
| gemma-3-270m | +0.0000 (34) | −0.0067 (30) | +0.0033 (16) | −0.0033 (12) |
| Qwen3-0.6B | +0.0067 (20) | +0.0000 (10) | **+0.0167** (12, resolved) | +0.0050 (5) |
| gemma-3-1b | +0.0083 (23) | +0.0100 (12) | **+0.0167** (14, resolved) | +0.0000 (4) |
| Qwen2.5-0.5B | +0.0100 (16) | +0.0000 (8) | +0.0100 (10) | −0.0017 (3) |

Two costs resolved on 0.16.1 and none does on 0.17.1. That is two runs'
verdicts, not a measured change in a cost, and neither run is withdrawn:
litetune computes no interval between two runs, and the manifests keep scores,
not rows, so the paired test between the two candidates cannot be computed.
Every candidate is discordant with its reference on fewer rows on 0.17.1, eight
of eight; that too is an observation without an interval, and the reference
was re-run as well. Each section has its pair in full. The tuned Gemma 4 E2B's
pair, on the same split, was re-measured separately, in *Gemma 4 E2B on
litert-lm 0.17.1*.

### The 0.17.1 re-measurements again on litert-lm 0.18.0

Verified again from 2026-10-08 to 2026-10-09 on litert-lm 0.18.0 with the code of pull
request #67 before it was merged: commit c7ee2da (the runs recorded 5ddb043, the same
tree before a rebase), and for the Qwen bundles converted again and verified, 02844df,
which includes the packaged Qwen templates (both report 0.3.0). They ran on the machine
type the 0.17.1 runs used: every manifest that measured a candidate records it on
`Intel(R) Xeon(R) CPU @ 2.20GHz` with AVX-512 and 12 vCPU, and the reference on cuda.
Nothing was retrained.

Two kinds of bundle were run. The bundles the 0.17.1 runs measured, unchanged -- each
that has a manifest on both runtimes carries the SHA-256 the 0.17.1 manifest records --
so the runtime is the one thing that moved. And, for FunctionGemma and the two Qwen
sections, bundles converted again from the same checkpoints by that code (c7ee2da, and
02844df for the Qwen bundles), with
`litert-torch-nightly` 0.10.0.dev20260926, `ai-edge-quantizer-nightly`
0.10.0.dev20260926 and litert-lm-builder 0.18.0, where the bundles they are compared
with were converted in September with 0.10.0.dev20260826, 0.10.0.dev20260914 and 0.16.1:
for those the conversion stack moved as well as the runtime, and for Qwen the template.

**Every number that reached the quality tier is the 0.17.1 number again**: the same
candidate and reference exact match and the same cost with the same count of
discordant rows, to four places. The manifests keep scores, not rows, so the rows
themselves are not shown to be the same; equal totals and equal discordant counts on
600 or 640 rows are what is claimed.

| model, recipe | reference | 0.17.1 | 0.18.0, the same bundle | 0.18.0, converted again |
|---|---|---|---|---|
| gemma-3-270m, `weight_only_wi8_afp32` | 0.6717 | 0.6750, −0.0033 (12) | 0.6750, −0.0033 (12) |  |
| gemma-3-270m, `dynamic_wi8_afp32` | 0.6717 | 0.6783, −0.0067 (30) | 0.6783, −0.0067 (30) |  |
| gemma-3-1b, `weight_only_wi8_afp32` | 0.7533 | 0.7533, 0.0000 (4) | 0.7533, 0.0000 (4) |  |
| gemma-3-1b, `dynamic_wi8_afp32` | 0.7533 | 0.7433, +0.0100 (12) | 0.7433, +0.0100 (12) |  |
| qwen2.5-0.5b, `weight_only_wi8_afp32` | 0.7700 | 0.7717, −0.0017 (3) | not verified: the first send raised | 0.7717, −0.0017 (3) |
| qwen2.5-0.5b, `dynamic_wi8_afp32` | 0.7700 | 0.7700, 0.0000 (8) | not verified: the first send raised | 0.7700, 0.0000 (8) |
| qwen3-0.6b, `weight_only_wi8_afp32` | 0.6983 | 0.6933, +0.0050 (5) | refused: the render check failed | 0.6933, +0.0050 (5) |
| qwen3-0.6b, `dynamic_wi8_afp32` | 0.6983 | 0.6983, 0.0000 (10) | refused: the render check failed | 0.6983, 0.0000 (10) |
| gemma-3-270m, `dynamic_wi4b32_emb8_afp32` | 0.6717 | 0.2650, +0.4067 (262, resolved) | 0.2650, +0.4067 (262, resolved) |  |
| gemma-3-270m, `dynamic_wi4b32_afp32` | 0.6717 | 0.3067, +0.3650 (251, resolved) | 0.3067, +0.3650 (251, resolved) |  |
| gemma-3-1b, `dynamic_wi4b32_emb8_afp32` | 0.7533 | 0.6750, +0.0783 (75, resolved) | 0.6750, +0.0783 (75, resolved) |  |
| gemma-3-1b, `dynamic_wi4b32_afp32` | 0.7533 | 0.6700, +0.0833 (82, resolved) | 0.6700, +0.0833 (82, resolved) |  |
| qwen2.5-0.5b, `dynamic_wi4b32_emb8_afp32` | 0.7700 | 0.6867, +0.0833 (62, resolved) | not verified: the first send raised | 0.6867, +0.0833 (62, resolved) |
| qwen2.5-0.5b, `dynamic_wi4b32_afp32` | 0.7700 | 0.6933, +0.0767 (60, resolved) | not verified: the first send raised | 0.6933, +0.0767 (60, resolved) |
| qwen2.5-0.5b, `weight_only_wi4_afp32` | 0.7700 | 0.5200, +0.2500 (174, resolved) | not verified: the first send raised | 0.5200, +0.2500 (174, resolved) |
| qwen2.5-0.5b, `dynamic_wi4_afp32` | 0.7700 | 0.5017, +0.2683 (191, resolved) | not verified: the first send raised | 0.5017, +0.2683 (191, resolved) |
| qwen3-0.6b, `dynamic_wi4b32_emb8_afp32` | 0.6983 | 0.6483, +0.0500 (56, resolved) | refused: the render check failed | 0.6483, +0.0500 (56, resolved) |
| qwen3-0.6b, `dynamic_wi4b32_afp32` | 0.6983 | 0.6700, +0.0283 (55, resolved) | refused: the render check failed | 0.6700, +0.0283 (55, resolved) |
| gemma-4-e2b, `weight_only_wi8_afp32` | 0.7883 | 0.7833, +0.0050 (3) | 0.7833, +0.0050 (3) | |
| gemma-4-e2b, `dynamic_wi8_afp32` | 0.7883 | 0.7800, +0.0083 (11) | 0.7800, +0.0083 (11) | |

Each cell is the candidate's exact match on banking77's 600 test rows and the
conversion cost, with the count of discordant rows. The four-bit recipes refused on
0.17.1 were refused on 0.18.0 for the same reason and with the same counts. At the
five-prompt gate: gemma-3-270m `dynamic_wi4_afp32` (repeated itself on 5 of 5), Qwen3
`dynamic_wi4_afp32`, converted again (2 of 5), and `weight_only_wi4_afp32` on
gemma-3-270m, gemma-3-1b and Qwen3, converted again (five prompts not done in 900 s).
Past the gate: gemma-3-1b `dynamic_wi4_afp32` (repeated itself on 65 of 600).

**The old Qwen bundles do not survive 0.18.0**, and the two fail differently. From
v0.18.0 the runtime hands a bundle's template every message's content as a list of parts
(LiteRT-LM #3544); both Qwen checkpoints' templates read it as a string. `verify`
refused every Qwen3 bundle -- converted in September by litetune a few unreleased
commits after 0.1.6, with litert-lm-builder 0.16.1 -- at its rendering check, the
eight-bit ones on all 600 prompts (*600 of 600 prompts differ; prompt 0: the runtime
renders 8 tokens and the reference 43*) and the four-bit ones on all five prompts of
their gate. The runtime's rendering it recorded ends
`<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n` -- the user's text gone, and no
error -- where on 0.17.1 the same bundles rendered the reference's ids for all 600
prompts. Through each Qwen2.5 bundle, eight-bit and four-bit, `verify` stopped at the
same check: the runtime's first send raised `litert_lm_conversation_send_message
failed`. The bundles converted again carry the checkpoint's own template behind a
block that turns a list of text parts back into the string: `templates/qwen3-0.6b.jinja`
and `qwen2.5-0.5b-instruct.jinja` as 02844df packaged them, which differ from the two
files litetune 0.4.0 packaged in Jinja comments only. Every one of those
verified in full rendered the same token ids as the reference for all 600 prompts and
scored what the 0.17.1 bundle scored. Up to 0.3.0 neither Qwen rule adds a template
(`models.py` at v0.3.0), so a bundle litetune 0.3.0 or earlier converted without a
template passed by the caller carries the checkpoint's template alone, as these did. **A
Qwen3 0.6B or Qwen2.5 0.5B Instruct bundle converted by litetune 0.3.0 or earlier
without a template of the caller's has to be converted again for an application on
LiteRT-LM 0.18.0**, as do some litetune 0.4.0 converted (*From LiteRT-LM 0.18.0 a template is handed a list of parts* in
[docs/verify.md](docs/verify.md#what-it-knows-that-a-shell-script-does-not) says which); what was measured is the
checkpoints at the revisions the templates name. litetune after 0.4.0 no longer
packages those two files: at export it puts the same block in front of whatever chat
template the converted checkpoint's own tokenizer carries. On 2026-10-11 the four
eight-bit bundles converted from the two tuned checkpoints by the litetune that does
this -- its code before it was rebased onto the stage-environment change (#70) --
each carried that composed file as their `jinja_prompt_template`, read back from the
bundle by `convert` itself, and the template `convert` read from each checkpoint had
the sha256 of the checkpoint template inside 02844df's file for it (a55ee1b1… for
Qwen3, cd8e9439… for Qwen2.5). Against 02844df's bundles their template differs only
in Jinja comments, and the rest of their metadata only in the order of the stop
tokens, which the exporter builds from a Python set (`litert_lm_builder.py:216-254`)
and which already differed between two bundles 02844df converted. Verified on
litert-lm 0.18.0, each rendered the reference's token ids for all 600 prompts and
scored what 02844df's bundle of the same recipe scored: Qwen2.5 0.7700, 0.0000 (8)
and 0.7717, −0.0017 (3), Qwen3 0.6983, 0.0000 (10) and 0.6933, +0.0050 (5), for
`dynamic_wi8_afp32` and `weight_only_wi8_afp32`; the same four results came back at
each of the branch's five commits.
Which checkpoints get the block is the qwen-3 and qwen-2.5 patterns' to say
(`models.py`); one they do not claim gets none, and whether its template reads a list
is what verify's rendering check shows. From 0.4.3 the qwen-3 pattern hands a checkpoint
LiteRT-LM's own Qwen 3 template instead, where it is offered (below).

**Every Qwen3 bundle up to 0.4.2 answers one message of a LiteRT-LM conversation.** LiteRT-LM
renders the whole history on every message and requires the new rendering to start with the
previous one (`Conversation::GetSingleTurnTextFromFullHistory`; LiteRT-LM #3443). Qwen3's own
template renders the last assistant turn with an empty `<think>` pair and drops the pair once
the next user message arrives, so the second message fails with `INTERNAL: The new rendered
template string does not start with the previous rendered template string`. Up to 0.3.0 a Qwen3
bundle carries that template alone (`models.py` at v0.3.0), and from 0.4.0 behind the block.
Measured on 2026-10-13 on Linux x86_64 on litert-lm 0.18.0's CPU backend, `dynamic_wi8_afp32`:
the tuned Qwen3 checkpoint converted by litetune 0.4.2 answered the first message and failed the
second, in both conversations tried; `Qwen/Qwen3-0.6B` as published, converted by the main branch
after #77, did the same with a reply cut at 64 tokens and with one of 512. Converted by #78's code,
both carry LiteRT-LM v0.18.0's `models/qwen3/chat_template.jinja` and answered every message sent
(three in one conversation; "Paris", then "Berlin" for the base model at 512 tokens, its reasoning
in the `thought` channel). The tuned bundle verified at 0.6983 for candidate and reference, cost
0.0000 (10), as before, with the reference's token ids for all 600 prompts. The Qwen2.5 and
Gemma 3 bundles of the same run held a three-message conversation. litetune 0.4.3 checks each
bundle's template for this after export and says in the report when one answers one message.

FunctionGemma's tool path, both grammar modes, 640 rows: the bundle converted on
2026-09-19 and the same checkpoint converted again at c7ee2da -- litert-lm-builder
0.18.0, the GPU activation key written, a relative `--output-dir` on Python 3.11 --
both score 0.9109 ±0.0221 against 0.9250 for the float reference, cost **+0.0141**
±0.0092 *(resolved, 9 discordant)*, as on 0.17.1.

**litert-lm-builder 0.18.0 reads and writes back a bundle the 0.17.1 runs measured.**
The gemma-3-270m `dynamic_wi8_afp32` bundle converted on 2026-09-15, unpacked and
packed again by builder 0.18.0, came out at the same 455,759,152 bytes. `litert-lm-peek`
lists every section of it at the same offsets with the same metadata; what differs is
the uuid and creation timestamp, which `pack` writes new, and the file's LiteRT-LM
version, 1.6.0 before and 1.7.0 after. Verified on 0.18.0, the repacked bundle scores
0.6783, −0.0067 (30), the original's numbers.

**On a phone the GPU key is still needed.** The September probe again on a Galaxy S24
(`SC-51E`) through Firebase Test Lab with `litertlm-android` 0.18.0, the same 20
native-tool-path FunctionGemma prompts and the same two bundles:

| bundle, backend | runtime | `<pad>` in the text | no text and no call | right tool | first call exact |
|---|---|---|---|---|---|
| without the key, GPU | 0.16.1 (2026-09-05) | 14 of 20 | 0 | 3 | 2 |
| without the key, GPU | **0.18.0** | 0 | **8 of 20** | **9** | **6** |
| `fp32` key, GPU | 0.16.1 | 0 | 0 | 20 | 15 |
| `fp32` key, GPU | **0.18.0** | 0 | 0 | **20** | **15** |
| `fp32` key, CPU | 0.16.1 | 0 | 0 | 20 | 14 |
| `fp32` key, CPU | **0.18.0** | 0 | 0 | **20** | **14** |

Without the key the F16 failure no longer prints `<pad>`: eight rows come back with no
text and no call after 6.4 to 7.2 s each, where 13 of September's 14 flood rows took
14.5 to 19.1 s. Why the rows now come back empty is not established. Both runs without
the key also end two rows in a send error, where the runtime could not parse the call
the model wrote; no column of the table counts them. With the key the totals are
September's on both backends, though 4 of 20 GPU rows and 5 of 20 CPU rows return
different calls. *First call exact* compares a reply's first call only; comparing every
call, the `fp32` GPU rows are 13 of 20 exact on 0.18.0 and 14 in September.

### On LiteRT-LM 0.21.0

Measured 2026-12-22 on a Mac mini's CPU (Apple M5 Pro, on which `verify` scores on
one thread because the CPU has SME2), with the data and flags of *On LiteRT-LM 0.20.0* below: one checkpoint
per row, tuned once by the change that moves `verify` to litert-lm 0.21.0, then converted
and verified twice -- by `main` at 290ad40 (`verify` on litert-lm 0.20.0) and by that change
(`verify` on 0.21.0). Both convert with litert-torch 0.11.1 and litert-lm-builder 0.21.0;
the change moves the conversion environment's numpy from 2.2.6 to 2.5.5. Every bundle is
`dynamic_wi8_afp32`, and each pair of bundles has the same size.

| model | 0.20.0 (`main` 290ad40) | 0.21.0 |
|---|---|---|
| gemma-3-270m-it | 0.7233 vs 0.7350, +0.0117 | the same |
| Qwen2.5-0.5B-Instruct | 0.7633 vs 0.7633, 0.0000 | the same |
| Qwen3-0.6B | 0.7017 vs 0.7017, 0.0000 | 0.7067 vs 0.7017, −0.0050 |
| Qwen3.5-0.8B | 0.7767 vs 0.7717, −0.0050 | the same |
| MiniCPM5-1B | 0.7133 vs 0.7150, +0.0017 | 0.7083 vs 0.7150, +0.0067 |
| functiongemma-270m-it, tool path | 0.9187 vs 0.9234 | 0.9219 vs 0.9234 |
| gemma-3-270m-it, decision | mode `plain`: agreement 0.9933, mean KL 7.64e-04, twin 3.62e-05 nats | mode `plain`: agreement 0.9900, mean KL 8.51e-04, twin 2.96e-05 nats |
| Qwen3-0.6B, decision | mode `plain`: agreement 0.9867, mean KL 6.59e-03, twin 1.74e-04 nats | mode `plain`: agreement 0.9767, mean KL 5.58e-03, twin 1.74e-04 nats |

A text cell is candidate vs reference exact match on 600 held-out rows and the cost
between them; *agreement* is the share of 300 engine rows on which the runtime's top
option is the reference's. Every run passed on both runtimes, and on both the decision
self-check said `not dropped` and picked mode `plain`. The gemma-3-270m-it text row is a
checkpoint of its own, tuned separately from the others. Where a cell differs, the
difference is inside the interval `verify` printed for it. LiteRT-LM 0.21.0 turns on its
YNNPACK kernels on the CPU for models other than Gemma by default; these runs left that
default as it was, and whether it ran in them is not recorded. Text generation, the tool
path and decisions were re-measured, on the CPU; the GPU, Gemma 4 E2B's pictures, sound and
session LoRA were not. The three picture models of *Three picture models* were measured on
0.21.0 alone, on the CPU and the GPU. The binding probe `verify --lora-file` runs, on 0.21.0's PyPI wheel on this
Mac's CPU, moved the scores of gemma-3-270m-it's attention-slot base by up to 3.317 nats with
a q, k, v, o file and by 0.0 between two sessions without it: the wheel applies the file.

A `dynamic_wi4b32_afp32` bundle of Qwen3.5-0.8B as published, which LiteRT-LM 0.20.0's CPU
refuses ("unsupported scale value (0.000000) ...
for INT4 tensor ... in XNNPACK delegate"), opens on 0.21.0's CPU and answered one prompt
on this Mac; its log names the YNNPACK accelerator. One prompt is not a measurement of
the bundle; `convert litertlm` now gives such blocks a positive scale, and Qwen3.5-4B's
block-32 int4 is measured in *Qwen3.5-4B, with thinking off*.

**On a phone's NPU.** litetune's environments for a phone's Qualcomm NPU now bring QAIRT
2.53.0.261127 -- the Qualcomm SDK 2.5.0 for an EmbeddingGemma encoder, its nightly
2.6.0.dev20261221 for a language model's compile -- and the phone runner is built on LiteRT-LM 0.21.0 with
QNN 2.53.0 -- the pair `flutter_edge_ai_litertlm` 1.25.0 ships. An EmbeddingGemma int8
file compiled with it for SM8750 (310,853,632 bytes) and SM8850 (316,391,424 bytes) put
the text encoder on the NPU as one dispatch op per signature, as the SDK 2.3.0 build of
the same checkpoint did (311.7 and 316.7 MB). On a Galaxy S25 Ultra's SM8750 NPU its 10-shot
decider scored a mean 0.9533 over five draws against 0.954 for the reference on 1,350
vectors; `verify` called it inconclusive, one draw's interval straddling the 0.0100 gate.
A Gemma 3 270M file compiled for SM8750 (459,163,439 bytes) ran on the same phone: the
prompt token ids were identical to the reference's on all 30 prompts, every generation
exited zero with text and no special tokens, and `verify` passed. Its exact match, 0.0000
against 0.0667 for the reference on 30 rows, is too small a sample to read as a cost.

### On LiteRT-LM 0.20.0

Measured 2026-11-26 on Linux x86-64 as *On LiteRT-LM 0.19.1* below was, with the same data
and flags (`Intel(R) Xeon(R) CPU @ 2.20GHz`, every reference on an NVIDIA
A100-SXM4-40GB): one checkpoint per row, tuned once by the change that moves `verify` to
litert-lm 0.20.0, then converted and verified twice -- by litetune 0.9.1 (`verify` on
litert-lm 0.19.1) and by that change (`verify` on 0.20.0). Both export with the same set,
`litert-torch-nightly` 0.10.0.dev20260926 and litert-lm-builder 0.18.0.

| model | 0.19.1 (litetune 0.9.1) | 0.20.0 |
|---|---|---|
| gemma-3-270m-it | 0.6567 vs 0.6733, +0.0167 (30) | the same |
| Qwen2.5-0.5B-Instruct | 0.7683 vs 0.7717, +0.0033 (14) | the same |
| Qwen3-0.6B | 0.7000 vs 0.7000, 0.0000 (20) | the same |
| Qwen3.5-0.8B | 0.7867 vs 0.7833, −0.0033 (10) | the same |
| granite-4.1-3b | 0.7933 vs 0.7917, −0.0017 (9) | the same |
| MiniCPM5-1B | 0.7183 vs 0.7233, +0.0050 (17) | the same |
| functiongemma-270m-it, tool path | 0.9125 vs 0.9250, +0.0125 (10) | the same |
| gemma-3-270m-it, decision | mode `plain`: mean KL 4.48e-04, twin 4.20e-05 nats | mode `plain`: the same |
| Qwen3-0.6B, decision | mode `plain`: mean KL 1.17e-03, twin 1.49e-04 nats | mode `plain`: the same |

The cells read as in the 0.19.1 table. Every run passed on both runtimes, and every value
the two manifests of a row report under `quality`, `cost`, `gates`, `decision` and
`liveness` was equal -- 101 to 105 per row. On 0.20.0 the decision self-check says `not
dropped` and picks mode `plain`, as on 0.19.1. The rows are the same numbers as on 0.19.1
for each model; that the 0.18.0 and 0.17.1 rows above them hold for these checkpoints too
is an inference from that, not a run. Text generation, the tool path and decisions were
re-measured, on the CPU; Gemma 4 pictures and the GPU were not.

**EmbeddingGemma 2 pictures differ.** One int8 file of the three-question fine-tune of
*EmbeddingGemma 2 on images: several questions*, verified on the steer question's 3,386
held-out pictures on a Mac mini's CPU (Apple M5 Pro, `--threads 4`): the 10-shot decider
scored 0.8682 on 0.19.1 and 0.8621 on 0.20.0, against 0.8719 for the float32 fine-tune
(cost +0.0037 and +0.0098, both inconclusive against the 0.0100 gate). On 0.20.0 every
one of the five draws resolved a cost above zero (+0.0077 to +0.0133, each ±0.0069 to
±0.0076); on 0.19.1 none did. On
200 of those pictures and 20 texts the same file's text vectors were bit-identical on the
two runtimes and its picture vectors were not (mean cosine 0.978, lowest 0.652). The
difference is the runtime's resize: both runtimes resize a 600×180 picture to 720×192 (540
patches, their own log line), and pictures given already at 768×192, which neither resizes,
came out bit-identical on 60 of 60. LiteRT-LM 0.20.0 calls the same `stbir_resize` of the
same stb commit with the same filter, but from a private copy (`stb_resize.cc`,
`STB_IMAGE_RESIZE_STATIC`, LiteRT-LM commit 72695230), so that it "neither exports nor clashes with
the stbir_* symbols of other stb_image_resize (v1 or v2) implementations linked into the
same binary"; 0.19.1's macOS library carries a stb_image_resize v1 symbol,
`_stbir__resize_arbitrary`. Which copy ran in 0.19.1 is not established, nor which resize
is the closer to the processor the fine-tune trained with. Picture vectors from 0.19.1 and
0.20.0 are not interchangeable.

The direction is not the same on every CPU. The same file on the same 3,386 pictures on Linux
x86-64 (`Intel(R) Xeon(R) CPU @ 2.20GHz`, `--threads 4`, reference on an NVIDIA A100) scored
0.8652 on 0.19.1 and 0.8667 on 0.20.0 against the same 0.8719 (cost +0.0067 and +0.0051,
inconclusive both times). On that machine, a fine-tune with the same recipe on pictures
resized once to 768×192, which neither the processor nor the runtime resizes again, lowered
the cost on one question and not the other, each against its own float32 fine-tune: on
steer 0.8538 against 0.8647 (+0.0109, inconclusive), on near's 7,687 held-out pictures
0.9611 against 0.9627 (+0.0016, passed), where the file trained on the raw pictures scored
0.9563 against 0.9626 (+0.0063, inconclusive).

### On LiteRT-LM 0.19.1

Measured 2026-11-08 and 2026-11-09 on Linux x86-64: one checkpoint per row, tuned once by the
change that moves `verify` to litert-lm 0.19.1, then converted and verified twice -- by
litetune 0.8.1 (export on `litert-torch-nightly` 0.10.0.dev20260926 with litert-lm-builder
0.18.0, `verify` on litert-lm 0.18.0) and by that change (the same export set, `verify` on
0.19.1). Every candidate but the picture row's GPU cell ran on the CPU backend; the
banking77, tool-path and decision candidates on an `Intel(R) Xeon(R) CPU @ 2.20GHz`, every
reference on cuda. Banking77: the 600 held-out rows of split `0c7505b2b6f69ab1`, LoRA
rank 16, alpha 32, one epoch at learning rate 2e-4, batch 8, sequences of 256, `--scorer
exact-text`. The tool path: FunctionGemma's 640 mobile-actions rows. The decisions: the
emotion decision of *Every family on emotion* (two epochs for Gemma 3, one for Qwen3, 300
engine rows, `dynamic_wi8_afp32` with a `none` float twin). Every bundle is
`dynamic_wi8_afp32`.

| model | 0.18.0 (litetune 0.8.1) | 0.19.1 |
|---|---|---|
| gemma-3-270m-it | 0.6567 vs 0.6733, +0.0167 (30) | the same |
| Qwen2.5-0.5B-Instruct | 0.7683 vs 0.7717, +0.0033 (14) | the same |
| Qwen3-0.6B | 0.7000 vs 0.7000, 0.0000 (20) | the same |
| Qwen3.5-0.8B | 0.7867 vs 0.7833, −0.0033 (10) | the same |
| granite-4.1-3b | 0.7933 vs 0.7917, −0.0017 (9) | the same |
| MiniCPM5-1B | 0.7183 vs 0.7233, +0.0050 (17) | the same |
| functiongemma-270m-it, tool path | 0.9125 vs 0.9250, +0.0125 (10); both grammar modes alike on 640 of 640 | the same |
| gemma-3-270m-it, decision | mode `once`: top option 0.9933, answer 0.9800, mean KL 4.48e-04, twin 4.20e-05 nats | mode `plain`: the same four numbers |
| Qwen3-0.6B, decision | mode `once`: 0.9933, 0.9867, 1.17e-03, twin 1.49e-04 nats | mode `plain`: the same four numbers |
| gemma-4-E2B-it tuned on pictures, 300 beans pictures | 0.8867 vs 0.8800, −0.0067 (4) | the same; on the GPU, text and vision, 0.8800, 0.0000 (4) |

Each banking77, tool-path and picture cell is the candidate's exact match against the
reference's, then the conversion cost with the count of discordant rows. Every run passed, and
every one rendered the reference's prompt token ids for all its prompts on both runtimes.
The picture row is the seed-0 checkpoint of *Gemma 4 E2B tuned on pictures: beans*, converted
by each side on another host, with an NVIDIA A100-SXM4-40GB; its 0.18.0 side was verified
by 0.8.1 with the header probe's script renamed (#123), since 0.8.1's own CPU picture verify
stops on that probe. On 0.19.1's GPU the runtime named the A100 (Vulkan) as its adapter, and
the vision encoder was given the GPU.

- On 0.19.1 the decision self-check says `not dropped` and picks mode `plain`, which scores
  right after the prefill (LiteRT-LM #3561 is fixed there); on 0.18.0 it picks `once`. The
  0.18.0 decision bundles carry `--prefill_lengths=8,128` and the 0.19.1 ones
  `--prefill_lengths=128` only: the same scores, to the digits shown. The decision verify
  took 137 s against 167 s for Gemma 3 and 415 s against 583 s for Qwen3; every banking77 and
  tool-path verify took between 0.6 % and 7.3 % less time on 0.19.1, one run each.
- A first pass exported with `litert-torch-nightly` 0.11.0.dev20261107 and litert-lm-builder
  0.19.1 instead. Its Qwen3.5 bundle did not load on 0.19.1 (`Failed to allocate tensors`
  when the engine was created). On an Apple M5 Pro, 2026-11-08 to 2026-11-10, `Qwen/Qwen3.5-0.8B`
  as published, `dynamic_wi8_afp32`, one prompt on the CPU: exported by `litert-torch-nightly`
  0.11.0.dev20261101 and 0.11.0.dev20261103 with `--externalize_embedder`, and by
  0.11.0.dev20261107 three ways (`--externalize_embedder` with and without
  `--litert_lm_llm_metadata_override=none`, and no flags), every bundle failed the same way on
  0.19.1; on `litert-lm-nightly` 0.20.0.dev20261107 each loaded, the three exported without
  the exporter's own metadata override answered "Paris" and the two with it returned empty
  text. Exported by 0.10.0.dev20260926 with builder 0.18.0, it answered "Paris" on both. That version also gives the Qwen and MiniCPM5 families a metadata
  override fetched from LiteRT-LM's `main` branch at export time, which put another
  template into a Qwen2.5 bundle than the one handed over. So the export set stays where it
  was and only the runtime moved.

## The headline numbers

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Base model | 0.7266 ±0.0345 | — | — |
| Fine-tuned | **0.9172** ±0.0214 | 0.9016 ±0.0231 | 0.9047 ±0.0228 |
| Cost of conversion | — | +0.0156 ±0.0162 *(unresolved)* | **+0.0125** ±0.0123 |

Fine-tuning gained **+0.1906 ±0.0357**, measured paired: only the examples where
the two models disagree carry signal, and 136 of 640 did.

Pairing is not a refinement for its own sake. `weight_only_wi8_afp32` costs
**+0.0125**, and the estimate is the same either way — what changes is what can
be said about it. Paired, the interval is **±0.0123**, just clear of zero, so
the effect is resolved. Unpaired it is **±0.0312**, which straddles zero and
would be reported as noise. Both sides answered the same 640 prompts; treating
them as independent samples throws away exactly the information that settles the
question.

### The base figure is measured under a rendering the base did not learn

**Read the base column with this in mind.** The declaration properties in every
prompt above are rendered in *declaration order*, which is what the reference
consumer (`flutter_gemma`, now flutter_edge_ai) emitted when this was measured. The jinja template inside the `.litertlm` we
ship renders them with `dictsort` — measured, eight occurrences, including on
declaration properties. On this dataset the two orders disagree for **100% of
rows**, so one bundle presents two different prompts depending on which path a
consumer takes.

**Which path this applies to.** Everything in this section is about prompts an
application renders itself — `prerendered`, the path these runs took. Through
the runtime's tool path the runtime renders the declarations from JSON in the
order it is handed, and litetune hands it the file sorted the way the template's
`dictsort` sorts — the `dictsort` column below. There the rendering check found
the training prompt and the runtime's identical by token ids on all 640 prompts
of the run in [The same model through the runtime's tool path](#the-same-model-through-the-runtimes-tool-path).

Which order the weights prefer was argued rather than measured until it was
measured. Same greedy decode, same parser, one variable:

| | n | declaration order | `dictsort` | paired difference | discordant pairs |
|---|---|---|---|---|---|
| Base, held-out | 640 | 0.7266 | **0.7625** | −0.0359 ±0.0219 | 51 |
| Base, disjoint sample | 1280 | 0.7602 | **0.7789** | −0.0187 ±0.0099 | 42 |
| **Fine-tuned**, held-out | 640 | 0.9109 | 0.9141 | −0.0031 ±0.0087 *(unresolved)* | **8** |

**The base cares and the fine-tuned model does not.** For the base both runs
resolve, both favour `dictsort`, the intervals overlap at [−0.0286, −0.0140],
and the discordant pairs run three to one. After fine-tuning the same comparison
collapses: 51 discordant pairs become 8, and the difference is 0.0031 against an
interval of ±0.0087 — unresolved not for want of data but for want of an effect.

The mechanism is visible in the failures. It is not a parsing artifact — argument
dicts compare without regard to key order, so a reordered call scores the same.
What moves is *which argument the model extracts*: given a declaration in the
order it did not learn, the base returns `email` where the target wanted
`phone_number`. It had learned "the Nth property is X". Fine-tuning teaches it to
read the name instead, and the position stops mattering.

Two consequences for the headline table:

- **The base column is understated**, because it was measured in declaration
  order. Under the order the weights prefer it is 0.7625.
- **The fine-tuning gain depends on which base you compare against**, and both
  are now measured rather than inferred: **+0.1843** entirely in declaration
  order, **+0.1516** entirely in `dictsort`. The published +0.19 sits above both
  because it pairs a tuned model measured at its best against a base measured at
  its worst.

`contract.json` records which convention a bundle was built under, so a consumer
is not guessing. On the evidence above that matters for a base or lightly-tuned
checkpoint and is close to free for a fully fine-tuned one — but "close to free"
is a measurement on one model and one dataset, not a property of the method.

### What three runs of the same thing disagree about

The same recipe sweep, run three times on the same data with the same code. B
and C are the identical shipping configuration; A differs only in the bundle's
declared model type, which the text-parsing measurement cannot observe:

| | run A | run B | run C |
|---|---|---|---|
| Base, float | 0.7266 | 0.7266 | 0.7266 |
| Fine-tuned, float | 0.9094 | 0.9172 | 0.9062 |
| `dynamic_wi8_afp32` | 0.8906 — **resolved** | 0.9016 — *unresolved* | 0.8969 — *unresolved* |
| `weight_only_wi8_afp32` | 0.9141 — *unresolved* | 0.9047 — **resolved** | 0.9000 — *unresolved* |
| Gap between recipes | 0.0235 | 0.0031 | 0.0031 |

**On a phone.** The run-A `dynamic_wi8_afp32` bundle, repacked with
`prefer_activation_type = fp32` (see [docs/limitations.md](docs/limitations.md#limits-on-the-numbers)), on one Snapdragon
Galaxy S24 (`SC-51E`, Android 16), native tool path, greedy, 640 rows:

| | device CPU | reference (run A) |
|---|---|---|
| exact match | **0.8703 ±0.0260** | 0.8906 |
| tool name | 0.9812 | — |
| produced a call | 634/640 | — |
| per prompt, median | 3.3 s (2.3 s cold, 3.2 s warm: the phone throttles) | — |

Difference −0.020 against run A, inside the device interval; −0.031 and −0.027
against runs B and C, just outside it. The same bundle on the device's GPU,
20 rows: 20/20 tool names and 15/20 exact with the key, 3/20 and 2/20 without
it (`<pad>` floods; the engine reports success either way). GPU per prompt
1.4 s with the key against 2.5 s on the device CPU for the same file.

**The recipes swap places, and which cost resolves moves with them.** An earlier
draft of this file read "the two recipes differ by 0.0234 on the same weights at
the same bit width" and drew a conclusion from it. Two further runs put that gap
at 0.0031 and 0.0031. The gap was noise, and a single run had presented it as a
finding.

Across all three, the conversion cost resolves in **2 of 6** recipe-runs -- and
B and C, which are the same configuration end to end, still disagree about
`weight_only`.

So what is actually established is narrower than one run suggests, and worth
separating:

- **The base figure is 0.7266**, identical to four decimal places in all three,
  and reproduced across a rebuilt container image, a `transformers` major version
  change, new batching code and a rewritten parser.
- **Fine-tuning gains about +0.18**, resolved in every run, on 132-136 discordant
  pairs. The spread across runs is 0.0109 — an order below the effect.
- **Conversion costs something small** — 0.0063 to 0.0187 across runs — and
  whether 640 examples *resolve* it is close to a coin flip. At this effect size
  the method is at its limit, and one run's verdict should not be quoted as the
  answer.

That last line is the tool working, not failing. A single accuracy number would
have shown none of this; three points and a paired interval show exactly where
the evidence stops. If you need to separate two recipes this close, you need
more held-out examples than 640 — and `verify` will keep saying "unresolved"
until you have them, rather than picking a winner.

Nothing in the file size, the exit code, or the logs separates those two
artifacts: they are 455,759,152 and 455,939,600 bytes, 0.04% apart. Running both
against held-out data is the only thing that does.

**Which CPU each run's candidate ran on was not recorded**, and "the same
configuration end to end" did not include it. On litert-lm the CPU model changes
the arithmetic about as much as the runtime version does (see *Which runtime a
number was taken on*). The fine-tuned float scores differ between the three runs
as well, so the spread above is not the CPU's alone; how much of the converted
numbers' spread is the CPU's cannot be separated after the fact.

Three points rather than two, because only the differences mean anything. A
single accuracy figure for a converted model cannot distinguish a good
conversion of a bad model from a bad conversion of a good one.

**One `verify` run measures two of them, not three.** It compares the converted
model against one reference, and which reference you name decides which
difference you get:

| `--reference-role` | reference is | you get | you do not get |
|---|---|---|---|
| `float_twin` (default) | the checkpoint the artifact was converted from | conversion cost | training gain |
| `untuned_base` | the model before you trained it | *neither* — the difference confounds them | both |

The headline table therefore comes from two runs, not one. `verify` reports the
missing figure as `unavailable` with the reason, rather than deriving it from
the two points it has — deriving it is the mistake the third point exists to
prevent. No single `verify` run of a language model composes the three.

### The same model on an NPU

`functiongemma-270m-it` with its *base* weights (the fine-tuned checkpoint has
not been through this yet), through litert-torch's `npu_export` stages — the
`dynamic_wi8_afp32` export, calibration on 64 tool prompts disjoint from the
20 scored, static int8, Qualcomm compile with `ai-edge-litert-sdk-qualcomm`
2.2.0 (QAIRT 2.47), litert-torch-nightly 0.10.0.dev20260826 — for `SM8750`,
run on a Galaxy S25 (Android 16) through the LiteRT-LM C API of the
`native-v0.16.0` runtime tarball (a LiteRT-LM v0.16.1 tree) on the NPU,
greedy, 20 rows per set, 2026-09-08. Each median is the upper of the two
middle values at n=20.

| prompt set | tokens | prefill chunks | `cache_length` 1024 (earlier builds, similar sets) | `cache_length` 896 |
|---|---|---|---|---|
| plain question | 17–73 | 1 | coherent | 20/20 coherent, median 389 ms |
| filler, question last | 208–250 | 2 | garbage | 20/20 address it, median 465 ms |
| tools + request | 579–635 | 5 | 0/20 parsed | parsed 13/20, tool name 12/20, exact 3/20, median 441 ms |

Same 20 tool prompts, CPU interpreter: the `dynamic_wi8_afp32` stage-1 graph
20/20 parsed, 19/20 name, 12/20 exact; the static-int8 stage-3 graph 20/20,
18/20, 12/20. So at 20 rows quantization shows no cost beyond one tool-name
row, and the nine exact rows the NPU loses are its own decode: one to syntax
the runtime's parser rejects (a stray `}`), one to a prose reply instead of a
call, one to the wrong tool named first of two calls, six to a wrong or
missing argument in an otherwise well-formed call. On
SM8750 the 1024→896 difference tracks the compiled prefill graph's attention
mask crossing ~1.0 MiB (litert-torch#1184; the rule is stated under Known to
be broken in [docs/limitations.md](docs/limitations.md#known-to-be-broken)); LiteRT-LM#3508 has the full table across two SoCs,
Google's bundles included, and one published bundle that works above the
line. One SoC, base weights, 20 rows: a status, not a figure.

## A second family, and the second scorer

The FunctionGemma runs under [The headline numbers](#the-headline-numbers) are one model and one scorer. This section is the first run of
anything else: `google/gemma-3-270m-it` @ `ac82b4e8`, LoRA r16/α32, lr 2e-4,
one epoch over 2,400 rows of `mteb/banking77` — 77-way intent classification,
target is `label_text` — scored on 600 held-out rows (split
`0c7505b2b6f69ab1`) with `--scorer exact-text` and a 256-token limit, prompt
mode `runtime_rendered`, litert-lm 0.16.1's CPU backend against a float twin on
one A100-SXM4-40GB. Training ran in bfloat16 on that GPU. Everything not named
here was left at its default.

**The prompt mode is what changed.** An earlier version of this section measured
the same checkpoint `prerendered` — the runtime told not to apply the model's
chat template, to prompts that are bare user text — and reported 0.6933, 0.6767
and 0.6917. Those numbers are withdrawn, not adjusted: they describe a model
answering a prompt no caller sends. Here `tune` was given no `--prompt-mode`,
inferred `runtime_rendered` because 0% of the 2,400 training prompts carry a
control token, and recorded that beside the checkpoint; `verify` read the mode
back from that record rather than inferring it again. Before generating
anything it rendered all 600 held-out prompts through the runtime's own
conversation path and through the reference's chat template: identical token
ids on all 600, and the runtime's prefill count equal to the reference's on the
eight it also sent.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Base model | *refused* | — | — |
| Fine-tuned | **0.6717** ±0.0376 | 0.6717 ±0.0376 | 0.6683 ±0.0377 |
| Cost of conversion | — | +0.0000 ±0.0190 *(unresolved, 34 discordant)* | +0.0033 ±0.0131 *(unresolved, 16 discordant)* |

On litert-lm 0.16.1. The same bundles on 0.17.1 are [at the end of this
section](#gemma-3-270m-on-litert-lm-0171).

**Both costs are unresolved, and that is the finding.** At n=600 each interval
contains zero, so this run establishes only that neither quantisation moved
accuracy far — the dynamic estimate's own interval reaches +0.0190, so "far"
here is up to about two points, not that either recipe is free. That recipe
also shows why a score is not an answer: it lands on the same 0.6717 as the
float twin and still disagrees with it on 34 of 600 prompts, in both
directions. What resolves a paired difference is neither the row count nor the
number of disagreements but the imbalance between the two directions of
disagreement, set against the square root of how many there are: more
disagreement widens the interval as well as feeding the estimate. The
FunctionGemma conversion cost under [The headline numbers](#the-headline-numbers) clears its own interval at n=640 on 16
discordant pairs, and by a hair — +0.0125 against ±0.0123. Here there are 34
and 16, and neither imbalance is large enough for the interval it has to buy.

### What the run established that the table does not show

**The family rule was tested on the case it exists for.** `gemma-3-270m-it` and
`functiongemma-270m-it` both declare `model_type: gemma3_text`; the export
needs different overrides for each. `convert` resolved this checkpoint to
`gemma-3-text` and added `--litert_lm_model_type_override=gemma3` — the first
time that disambiguation ran on a real export rather than in a unit test.

**The exact-text scorer was wrong before this pair was first measured, and this
pair is what found it.** The transformers reference backend decodes with
`skip_special_tokens=False` so the liveness tier can see leakage, and every
generation it returns ends in a terminator. Under `exact-text` — whitespace
forgiven, nothing else — that scored the fine-tuned float reference at
**0.0000** on all 600 rows while the runtime side scored 0.6767, and `verify`
reported a *resolved* "conversion cost" of −0.6767 across 406 discordant
pairs — the imbalance [A second family, and the second scorer](#a-second-family-and-the-second-scorer) describes, at its limit. It did flag
the reference-at-zero as not being evidence; the number was still wrong, and
`tool-call` had hidden the asymmetry on every earlier run because its parser
ignores trailing markers. Fixed in 0.1.5, though not the way the first attempt
tried: trimming both sides scored a model that dropped a closing tag on every
row at 1.0000, so the rule became "the generation must still contain every
terminator the target ends with, counting repeats and in that order, and any
terminator beyond that is ignored". That 0.6767 belongs to the withdrawn
`prerendered` run; the table above is from the re-measurement under the fixed
scorer, and the rule that replaced it changes neither — these targets are bare
labels carrying no marker, the case in which the two rules are the same
function.

**What the terminator actually is, measured rather than assumed.** Two different
markers are in play here, and an earlier draft of this branch confused them.

The **base** checkpoint stops on its chat template's own close: run on 20 of
these held-out prompts at `max_new_tokens=64`, all 20 closed their turn and all
20 ended in `<end_of_turn>` alone, for an unterminated share of 0.000.
`generation_config.eos_token_id` is `[1, 106]` — `<eos>` and `<end_of_turn>` —
so generation halts at the close and never reaches the tokenizer's eos.
`functiongemma-270m-it` has the same shape, with `<start_function_response>`
added to the set.

The **tuned** model ends on whichever marker the mode it trained under put
there, and that is the second thing the re-measurement changed. In
`runtime_rendered`, `tune` renders the chat template around every prompt and
takes the terminator from that template: `metrics.json` records
`turn_terminator: {ids: [106, 107], source: "chat_template", text:
"<end_of_turn>\n"}`, training appended exactly that to every completion, and
`contract.json` carries it into `stop_tokens`. The earlier `prerendered` run of
the same checkpoint took the tokenizer's eos instead — `{ids: [1], source:
"tokenizer_eos", text: "<eos>"}` — because a prerendered prompt is not
templated, so there is no template close to read. Both markers are in the
scorer's vocabulary, recorded verbatim at `harness.terminators` in every verify
manifest, which is why neither run was mis-scored — but they are not the same
marker, and which one a given artifact emits depends on how it was trained, not
on its family.

An earlier draft asserted instead that Gemma emits `<end_of_turn>\n<eos>` — two
markers, newline between — in its docstrings, its tests and its commit message.
It does not, for either Gemma family measured here. The stacked shape belongs to a family whose
eos set excludes its own template close, which is why the trimmer strips
whitespace between removals; that case is constructed in the tests and labelled
as such.

**What it did not establish.** No untuned-base score, and not for want of
running it: the base was converted and measured in this same mode, and refused
at the liveness tier — asked for one intent label it returned nothing at all on
53 of 600 prompts, so `verify` stopped before scoring either side, as *The base
model could not be scored at all* below describes. Training gain is therefore
unattributed, and `prepare` could not identify slices where the base already
scores at ceiling. The candidate ran on CPU only in this run; GPU and NPU figures for this model came
later. Training ran in bfloat16 on the A100; the single-core bfloat16 behaviour
that made an earlier run of this pair train in float32 is a property of that
Mac's CPU and says nothing about this one.

### Limitations carried by these manifests

Four, paraphrased:

- The candidate ran on litert-lm's CPU backend. The wording these manifests carry is the
  corrected one: litert-lm's GPU backend is a different executor and this number
  does not predict it, pointing at the README's limitations section (now docs/limitations.md) rather than
  quoting figures. The earlier wording, which this run predates, said published
  reports put the GPU backend materially below CPU on identical artifacts. That
  was true of bundles without the GPU activation key and not of bundles with it:
  on the one device measured, a repacked bundle at `prefer_activation_type =
  fp32` scored 15/20 against the CPU's 14/20 at 1.8× the speed, which at n=20 is
  not a resolved difference — see the table in `export.py`. `convert litertlm` attempts
  that repack on every bundle, and names the ones where it could not, or where a
  different value was already declared; one already declaring `fp32` needs no
  warning and gets none. Figures belong in the documents, where the conditions
  that make them readable sit beside them, and not in a per-run limitation that
  would carry another run's numbers into every manifest.
- The candidate ran on CPU and the reference on CUDA, so the difference carries
  a hardware difference as well as a conversion one. Training ran in bfloat16 on
  that same A100; export passes no dtype and the float reference loads at
  float32, so the dtype mismatches neither side — the device does, and this is
  the limitation that records it.
- Decoding parameters were passed to transformers but not to litert-lm, which
  used the pinned runtime's defaults; both are greedy, and the token limit is
  unverified on the runtime side. In the withdrawn `prerendered` run that limit
  is what the base model ran into; in the re-measurement it returned nothing at
  all instead — see the subsection after this one.
- The sample does not resolve the difference: +0.0000 lies inside ±0.0190 at
  n=600, on 34 of 600 discordant examples.

### The base model could not be scored at all

The untuned `gemma-3-270m-it` was converted and run over the same 600 prompts in
both prompt modes, and `verify` refused to score it both times — for different
reasons, which is itself worth recording. `prerendered`: 571 of 600 generations
repeat themselves above the 0.50 threshold, the worst at 0.9995, running on
until the token limit. `runtime_rendered`, the re-measurement: 53 of 600
generations are empty after decoding, a share of 0.0883 against a threshold of
0.0000. Either way the run ends at `failed_smoke`, before the quality tier:
asked to answer with one intent label, the base does not emit a label and
stop.

That refusal is the point. An exact-match score against those generations would
have been a number — near zero — and it would have read as "the base is bad at
this task". What actually happened is that the base never answered the question
in the shape the task requires, which is a different claim, and the one that
explains why fine-tuning moved so much. A liveness tier that scored it anyway
would have turned "this model does not do the task" into "this model does the
task badly".

It also means the training gain here is unattributable in principle, not just
unmeasured: there is no base figure to subtract, and manufacturing one from a
degenerate run would be the mistake `attribution` exists to refuse.

### gemma-3-270m on litert-lm 0.17.1

The same bundles and rows, verified again as [The banking77 sections on
litert-lm 0.17.1](#the-banking77-sections-on-litert-lm-0171) describes. The two
runs differ in runtime, transport and possibly CPU, so a difference between the
rows is not attributed to the runtime.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| 0.16.1 run | **0.6717** ±0.0376 | 0.6717 ±0.0376 | 0.6683 ±0.0377 |
| 0.17.1 run | **0.6717** ±0.0376 | 0.6783 ±0.0374 | 0.6750 ±0.0375 |
| Cost of conversion, 0.17.1 run | — | −0.0067 ±0.0179 *(unresolved, 30 discordant)* | −0.0033 ±0.0113 *(unresolved, 12 discordant)* |

Neither cost resolves in either run. The float reference is the same to four
places; the discordant rows are 30 and 12, against 34 and 16.

## A third family, and the marker the vocabulary did not know

[The headline numbers](#the-headline-numbers) and [A second family](#a-second-family-and-the-second-scorer) measure models this project fine-tuned. This one opens
with neither: it compares two *conversions of the same base weights* --
`google/gemma-4-E2B-it`, untouched -- because `models.py` records that a Google
engineer recommends two recipes "to remain the model quality" and, in the same
sentence, that litetune had measured neither. The two subsections after it do
fine-tune that checkpoint, and the second converts and verifies one of those
runs.

600 held-out rows of `mteb/banking77` with all 77 labels listed in the prompt,
`--scorer exact-text`, 256-token limit, prompt mode `runtime_rendered`,
reference role `float_twin`. The labels are in the prompt because these are base
weights that never saw this task and cannot guess a snake_case label out of 77;
without them the reference sits on the floor and nothing can be attributed. The
reference is `google/gemma-4-E2B-it` at float32 on one A100-SXM4-40GB, greedy;
both candidates run on litert-lm 0.16.1's CPU backend in the same container, 12
vCPU. Export environment `transformers==5.17.0`, `numpy==2.0.2`.

| | exact match | cost of conversion | discordant |
|---|---|---|---|
| float reference | **0.5983** | — | — |
| Google's published `gemma-4-E2B-it.litertlm` | 0.5717 | +0.0267 ±0.0277 *(unresolved)* | 72 of 600 |
| `dynamic_wi4b32_afp32`, exported here | 0.5483 | **+0.0500** ±0.0244 *(resolved)* | 56 of 600 |

**What it establishes.** An export made here cost something measurable on this
task. Google's published artifact's cost did not resolve at this sample size.

**What it does not.** That either is worse than the other. Each was measured
against the float reference and not against the other, and the intervals
overlap: [-0.001, 0.054] against [0.026, 0.074]. Nor are the two the same kind
of object -- Google's comes from a quantized-safetensors path litert-torch does
not support, so `float_twin` is exact for the export here and looser for
theirs. One run.

**The resolved difference rests on fewer disagreements than the unresolved
one** -- 56 against 72 -- which is the arithmetic the second family's section
describes, seen from the other side.

### What this run established that the table does not show

**One of the two recommended recipes does not build at all.**
`dynamic_wi4c_hr_afp32`, the first one named, fails inside the quantizer:
`hadamard_rotation.py` calls `ndarray.reshape(..., copy=False)`, a keyword that
arrives in NumPy 2.1, while the export environment pins `numpy==2.0.2` because
the toolchain requires it. `convert` exits 1 and reports `export: failed`. The
recipe is unreachable on this pin -- not measured and found wanting.

**The static terminator vocabulary refused this family, exactly as README said
it would.** Gemma 4 closes a turn with `<turn|>`; the vocabulary knew
`<end_of_turn>`. All 600 reference generations ended in a marker scoring did not
recognise, so `verify` stopped before scoring either side. That is the safe
direction and it is also useless until the vocabulary learns the marker. It has
since: `terminators_trimmed` then read 600 of 600, one marker each. The table
above is from the re-run.

### What the projection set is worth, on this family

Scoping says *where* a LoRA run may adapt. It does not say *which* projections,
and there `models.py` made a choice it could not defend with a number: litetune
names seven, while peft 0.20.0's own mapping for `gemma4` is
`.*language_model\..*\.(q_proj|v_proj)` -- two -- and Google's fine-tuning guide
passes no `target_modules` at all so that default applies. So both were run.

`google/gemma-4-E2B-it` fine-tuned on 2,400 rows of `mteb/banking77`, scored on
the 600 held-out rows of split `0c7505b2b6f69ab1` with `--scorer exact-text`,
prompt mode `runtime_rendered`, greedy, on one A100-SXM4-40GB. One base, one
split, one set of hyper-parameters; the projection set is the only difference,
and everything not named here was left at litetune's default.

The run passed no `--revision`, so it took whatever `main` pointed at that day:
`3e22461f65e89153144f8adb70e3b8c2cc9845a7`, read back afterwards from the
snapshot directory and `refs/main` in the cache rather than recorded by the run
itself. Both arms downloaded once into the same cache, so they share it; a
later run on this family should pin it.

Both arms ran on the branch that added `lora_container`, not on a release. No
released litetune could have produced arm A: up to 0.1.8 `tune` hands peft the
bare projection list, and on this checkpoint that stops in `get_peft_model` --
the vision and audio projections are `Gemma4ClippableLinear` wrappers and peft
0.20.0 dispatches on a bare `nn.Linear`. Arm B reproduces peft's own `gemma4`
default, which is a container regex for the same reason.

| | exact match | trainable parameters |
|---|---|---|
| seven projections, as shipped | **0.7883** ±0.0327 | 24,158,208 |
| `q_proj` and `v_proj`, peft's own default | 0.5483 ±0.0398 | 2,678,784 |

Paired, the difference is **+0.2400 ±0.0457, resolved**, on 196 of 600
discordant. The interval would have to be more than five times wider to contain zero.

**What it establishes.** On this task the projection set matters more than the
model does. The seven checkpoints measured on this split by then span 0.6717 to 0.7883 --
11.7 points between the smallest checkpoint and the largest -- and changing
which projections a LoRA run adapts moved one checkpoint 24. Taking peft's
default would have left 5.1 billion parameters scoring 0.5483, below every
family measured by then.

**What it does not.** That seven is the right number, that a third set would not
do better, or that any of this holds on another task or another family. It is
two points on one task.

**Not the kind of number the table above carries.** Those are converted
artifacts against a float twin. These are two float checkpoints against each
other with no conversion between them, so the difference is training and
nothing else. Arm A's checkpoint was then converted and verified, which is the
section below.

### End to end, on the seven-projection checkpoint

Arm A is `google/gemma-4-E2B-it` at `3e22461f65e89153144f8adb70e3b8c2cc9845a7`
-- the commit read back from the cache after the run rather than pinned by it,
as [What the projection set is worth, on this family](#what-the-projection-set-is-worth-on-this-family) records. Its tuned weights through `convert` and `verify`:
two eight-bit recipes, the same 600 held-out rows of split `0c7505b2b6f69ab1`, `--scorer exact-text`,
prompt mode `runtime_rendered`, greedy. Candidate on litert-lm's CPU backend in
the same container as the tuning run, 12 vCPU; reference on the A100 through
transformers.
litetune 0.1.8; runtime `litert-lm==0.16.1`, `numpy==2.0.2`; reference
`torch==2.5.1`, `transformers==5.16.1`, `peft==0.20.0`,
`sentencepiece==0.2.0`.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Fine-tuned, seven projections | **0.7883** ±0.0327 | 0.7667 ±0.0338 | 0.7700 ±0.0337 |
| Cost of conversion | — | **+0.0217** ±0.0142 *(resolved, 19 discordant)* | **+0.0183** ±0.0108 *(resolved, 11 discordant)* |

On litert-lm 0.16.1. The same bundles on 0.17.1 are [at the end of this
section](#gemma-4-e2b-on-litert-lm-0171). Sizes are 5,071,853,520 and
5,072,115,888 bytes.

**On 0.16.1 both eight-bit costs resolve, which no earlier section here has had
happen together.** Each recipe has resolved before on its own:
`dynamic_wi8_afp32` in run A of the FunctionGemma triple, on both phone backends
for Qwen3-0.6B, and on FunctionGemma's tool path; `weight_only_wi8_afp32` in FunctionGemma's
run B, on Qwen3-0.6B and on gemma-3-1b (on 0.16.1; on 0.17.1 neither does). What
has not happened before is both in one run -- the closest is the FunctionGemma
triple, where run A resolved one recipe and run B the other.

**What that does not establish.** This checkpoint is roughly five times the
largest measured before it, and it is tempting to read the resolution off the
size. Nothing here separates size from the rest: one run, a different family,
a different litetune version. `dynamic_wi8_afp32` resolved on a 0.6B bundle on
a phone, so resolution is not gated on size -- and what buys an interval is
the imbalance among the discordant pairs, which this file says three times
over.

**Limitations carried by these two numbers.** The candidate ran on
litert-lm's CPU backend and the reference on cuda, so each cost carries a
hardware difference as well as a conversion one; `verify` reports that rather
than refusing it. Decoding was passed explicitly to transformers and not to
litert-lm, which used the pinned runtime's defaults; both are greedy. And
`weight_only_wi8_afp32` shipped with no `prefer_activation_type` -- its repack
did not finish inside the repack ceiling (`REPACK_TIMEOUT_S`, 300 s, or less if
the recipe's export timeout had less left), and the original was kept. That
ceiling is documented as a bound on a stalled tool rather than a budget,
chosen when a real repack of a 455 MB bundle finished in seconds; a 5 GB
bundle is the case it was not sized against. That does not
touch the number above, whose candidate ran on CPU, but the bundle as shipped
is not the one to hand a GPU.

### Gemma 4 E2B on litert-lm 0.17.1

The two bundles above, each SHA-256 equal to the one `convert` recorded on
2026-09-22, verified again on 2026-09-29 with litetune 0.2.0 (commit dfb4544) on
litert-lm 0.17.1, against the same checkpoint on the same 600 rows, and
otherwise as [The banking77 sections on litert-lm
0.17.1](#the-banking77-sections-on-litert-lm-0171) describes. Both manifests
record the candidate on `Intel(R) Xeon(R) CPU @ 2.20GHz` with AVX-512 and 12
vCPU, and the reference on cuda. The two runs differ in runtime, transport and
possibly CPU, so a difference between them is not attributed to the runtime.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| 0.16.1 run | **0.7883** ±0.0327 | 0.7667 ±0.0338 | 0.7700 ±0.0337 |
| 0.17.1 run | **0.7883** ±0.0327 | 0.7800 ±0.0331 | 0.7833 ±0.0330 |
| Cost of conversion, 0.17.1 run | — | +0.0083 ±0.0108 *(unresolved, 11 discordant)* | +0.0050 ±0.0057 *(unresolved, 3 discordant)* |

Both costs resolved on 0.16.1 and neither does here: +0.0217 on 19 discordant
rows, sixteen one way, and +0.0183 on 11, all eleven one way, there; +0.0083 on
11, eight one way, and +0.0050 on 3, all three one way, here. That is two runs'
verdicts, not a measured change in a cost, and neither run is withdrawn. The
float reference is the same to four places. The conversions of the base weights
in this family's first table were not re-measured.

### Gemma 4 E2B without its towers

Google's `gemma-4-E2B-it.litertlm` (`litert-community/gemma-4-E2B-it-litert-lm`
at `b3ca0d2f`, sha256 `181938105e0eefd1…`), measured with litert-lm 0.18.0's
Python API on the CPU backend, on an AMD EPYC 7B12. Nothing here is
a tuned model or a litetune export; it is the bundle Google ships, and the
question is only what dropping its towers changes.

Its six tower sections -- `audio_encoder_hw`, `audio_adapter`, `end_of_audio`,
`vision_encoder`, `vision_adapter`, `end_of_vision` -- are 332,387,932 of its
2,588,147,712 bytes, 12.8 %. `litetune towers --drop vision --drop audio`, with pull
request #68's code at its commit *Answer the full review of `litetune towers`*
(2026-10-10; f14542a before a rebase that left `towers.py` unchanged), wrote
2,255,690,576 bytes with every kept section byte for byte, LlmMetadata included, in
22.5 s; `litert-lm describe` lists text as its only input modality, on CPU and GPU,
and still reports the metadata's `Max Vision Token Budget: 280`. A first measurement
on 2026-10-09 used a script of its own that compared the metadata in the text form
`unpack` writes, which had lost 2 bytes of it (`gemma4` field 13, which 0.18.0's
proto reserves); its file had the same length and gave the same answers.

Eight prompts, greedy, at most 128 output tokens, a fresh conversation each, each
bundle in its own process:

| | answers equal to the full bundle's | engine load | peak RSS |
|---|---|---|---|
| full bundle | — | 3.88 s | 1,620.5 MB |
| what `towers --drop` wrote | **8 of 8** | 3.89 s | 1,620.8 MB |

On this CPU backend the saving is download and storage, not memory.

An image (a red 256×256 PNG, "What colour is this image? Answer in one word.")
and an audio clip (one second of a 440 Hz tone, "Describe this sound in one
sentence."), engine opened without and with the matching backend:

| bundle | input | backend | result |
|---|---|---|---|
| full (2026-10-09) | image | — | the send raises `litert_lm_conversation_send_message failed` |
| full (2026-10-09) | image | vision | "Red" |
| full (2026-10-09) | audio | — | the send raises the same error |
| full (2026-10-09) | audio | audio | "The sound is a high-pitched, sustained tone with a slightly wavering quality." |
| `towers --drop` output | image | — | the send raises the same error |
| `towers --drop` output | image | vision | the engine is not created: `Failed to create LiteRT-LM engine` |
| `towers --drop` output | audio | — | the send raises the same error |
| `towers --drop` output | audio | audio | the engine is created, the conversation is not: `Failed to create conversation` |

The full bundle answering both is the control. Without its towers every media
input raised an error and none produced text; where it raised depends on the
modality and on how the engine was opened -- an application that opens the engine
with a vision backend cannot load the bundle at all, even for text. Only the
Python binding on one x86-64 CPU was observed -- not the Kotlin, Swift or C
bindings, and not a phone.

### Towers grafted into an SM8850 NPU bundle

A text-only Gemma 4 E2B build compiled for the SM8850 NPU, not published in
`litert-community/gemma-4-E2B-it-litert-lm`, carries an `aux` section, the
embedders, an NPU `prefill_decode`, a tokenizer, and LlmMetadata that names no
model type and no media token. Its tokenizer gives every text, image and audio
token the same id as the CPU/GPU bundle's, and differs from id 258,884 on, where
the CPU/GPU one has `<|video|>`.

`litetune towers --add vision --add audio --metadata-from-donor`, with pull request
#68's code at its commit *Answer the full review of `litetune towers`* (2026-10-10;
f14542a before a rebase that left `towers.py` unchanged), with the CPU/GPU bundle
above as the donor, wrote the build's own sections, the donor's LlmMetadata (all
12,192 bytes) and its six tower sections, each byte for byte, in 24.7 s. Each added
adapter writes 1,536 values per token, as the build's embedder does; the 8 token
strings and ids the donor's metadata names as tokens are the same pieces at the same
ids in both tokenizers; and the report lists the fields the donor's metadata changes
as the builder's text form shows them, 21 of them: the channels, the Jinja prompt
template and the older `prompt_templates`, the `gemma4` model type and its fields,
the stop tokens. Without `--metadata-from-donor` it refused, because the build's own
metadata names no model type.

Run on 2026-10-10 on a Galaxy S26 (`Build.SOC_MODEL` SM8850) through Firebase Test
Lab, through LiteRT-LM v0.18.0's C API (the `libLiteRtLm.so` of flutter_gemma's
`native-v0.18.0-a` release), its `prefill_decode` graph on the NPU and the
embedders, the `aux` graphs and the towers on the CPU, greedy. The route is
flutter_gemma's: its `libLiteRtLm.so` and Qualcomm dispatch library, with QNN
2.51.0; the Maven `litertlm-android` AAR's `Backend.NPU` was not tried. The harness
on the phone records the model file's length, not its hash. Engine load below is
timed to the end of the first prompt's reply, as the harness times it:

| input | result | engine load and first reply |
|---|---|---|
| eight text prompts, engine opened without media backends | **8 of 8 identical** to the build's own, as received (2026-10-09) | 1.33 s |
| the red PNG, "What colour is this image? Answer in one word." | **"Red"** | 8.25 s, the first reply being this one, one engine with both media backends |
| the 440 Hz tone, "Describe this sound in one sentence." | **"The sound is a high-pitched, sustained tone that fades slowly."** | |
| "What is the capital of Portugal? Answer in one sentence." | "The capital of Portugal is Lisbon." | |
| the red PNG and the tone in one turn, "What colour is the image, and what does the sound sound like? Answer in one sentence." | "The image is red, and the sound is not audible." | 8.36 s |

The turn with both inputs is answered for the image and not the tone, as Google's
own bundles answer it through the same runtime and harness: Google's unmodified
CPU/GPU bundle on the same phone model, text and towers on the CPU, answered it word
for word the same, from the same 314 prefill tokens, and Google's own SM8750 NPU
bundle on a Galaxy S25 answered "The image is red, and there is no sound in the
image."

In each run's logcat the Qualcomm dispatch library is loaded, the QNN backend is
`Htp(2)`, `libQnnHtpV81Skel.so` is opened over FastRPC, four `Found qnn graph` lines
name the compiled graphs, and LiteRT-LM logs `Detected NPU prefill size` and runs
`LiteRT NPU Compiled Model`; the towers' XNNPACK caches appear only in the media
runs. LiteRT-LM logs no error. Every run also logs 292 error-priority lines that
stop nothing: QNN logs 280, memory handles it could not deregister, while the engine
is deleted after the last reply -- as Google's own SM8750 bundle does on its phone
-- and FastRPC logs 12 while it opens the DSP session, before the skel loads. The
same composition built on 2026-10-09 with litert-lm-builder 0.18.0 directly, and one
with the towers of Google's own SM8750 NPU bundle instead, gave the same three media
answers word for word. One image, one tone and eight text prompts on one phone: this
shows the grafted bundle loads and answers both modalities on the device it was
built for, and that its text answers did not change. It is not a measurement of
image or audio quality. It ran with Qualcomm's QNN runtime 2.51.0
(`com.qualcomm.qti:qnn-runtime` on Maven Central), with a logcat warning, `Qnn
backend library version 5.51.0 is used. The version LiteRT using is 5.50.0.`; with
the QAIRT 2.47.0 libraries the engine was not created on the same phone, though the
bundle's context binary is 2.47.0.

### Gemma 4 E2B tuned on pictures: beans

Measured 2026-11-05 with litetune's own stages at the commit that added them
(unreleased): `tune` → `convert --recipe dynamic_wi8_afp32` → `verify --scorer
exact-text`, on one A100 40GB (tune and the reference) and the same machine's 12-vCPU
Intel Xeon @ 2.20GHz (the candidate, litert-lm 0.18.0, CPU text and vision backends).
`google/gemma-4-E2B-it` at `3e22461f`; rows from AI-Lab-Makerere/beans at `27aa014c`,
the 1,165 pictures of *EmbeddingGemma 2 on images: beans* (500×500 JPEG), one question
per picture asking for its label, the label as the answer. LoRA r16/α32 on the seven
projections, lr 2e-4, 2 epochs, batch 8; each picture took 256 soft tokens.

| split | float reference | `dynamic_wi8_afp32` bundle | cost of conversion (paired) |
|---|---|---|---|
| prepare's own split (865 / 300) | 0.8633 | 0.8667 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| the EmbeddingGemma 2 beans split (865 / 300) | 0.8800 | 0.8867 | −0.0067 ±0.0131, 4 of 300 discordant, unresolved |

- On the second split, before tuning, the checkpoint answered 0.4833 of the held-out
  pictures exactly through transformers and Google's own
  `gemma-4-E2B-it.litertlm` (at `b3ca0d2f`) 0.4967 through litert-lm 0.18.0, measured
  by scripts outside litetune, as are the three runs in the next point.
- The same rows tuned by a script outside litetune scored 0.9367 in float32; that
  script with another seed and shuffle order, 0.9167; with litetune's token-weighted
  loss, 0.9067. Its inputs were byte for byte litetune's (the rendered prompt,
  `input_ids`, pixel values, image positions and completion ids of 20 rows compared).
  Each run's weakest label was one of the two diseases: bean_rust in the three runs
  outside litetune (88, 77 and 81 of 99 right), angular_leaf_spot in an earlier tune by
  litetune on the same split, before the review fixes, which scored the same 0.8800 (71
  of 99, 26 of its 36 errors answered as bean_rust). One run per setting does not separate
  the loss weighting from the seed.
- On the second split tune took 1,393 s and peaked at 11.44 GB of CUDA memory, and
  convert took 853 s.
  Every tensor of the vision and audio towers and the token embeddings hashed the
  same after the merge.
- The bundle declares TOP_P, top_k 64, temperature 1.0; verify sent top_k 1 in its
  place, so these numbers are for an app that passes top_k 1. Its vision encoder and
  adapter are constrained to the CPU (as convert wrote them up to 0.8.0).
- Seeds, int4, the GPU and a phone through flutter_edge_ai follow.

#### Two more seeds, int4, and the GPU

Measured 2026-11-07 on the same A100 machine and the second split (the
EmbeddingGemma 2 beans split, 865 / 300). The two seeds ran litetune 0.8.0 from
PyPI, `tune --seed 1` and `--seed 2` with the recipe above, then `convert --recipe
dynamic_wi8_afp32` and `verify --scorer exact-text`, the candidate on the CPU. The
seed 0 row is the run above (at the commit that added the stages).

| run | float reference | bundle | cost of conversion (paired) |
|---|---|---|---|
| seed 0, `dynamic_wi8_afp32` (above) | 0.8800 | 0.8867 | −0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| seed 1, `dynamic_wi8_afp32` | 0.9600 | 0.9533 | +0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| seed 2, `dynamic_wi8_afp32` | 0.9500 | 0.9433 | +0.0067 ±0.0100, 2 of 300 discordant, unresolved |
| seed 0, `dynamic_wi4b32_emb8_afp32` | 0.8800 | 0.7900 | +0.0900 ±0.0364, 31 of 300 discordant, resolved |

- Three runs gave references of 0.8800, 0.9600 and 0.9500 on the same 300
  pictures: seed 0 at the earlier implementation commit, and seeds 1 and 2 with
  litetune 0.8.0 from PyPI. With n=3 they show that these runs differed; they do
  not establish a distribution or attribute the difference to the recipe. The
  scripts outside litetune scored 0.9067 to 0.9367,
  as listed in the earlier bullet of this section beginning “The same rows tuned by a
  script outside litetune”.
- Four bits (int4 weights in blocks of 32, int8 embeddings) cost 0.0900 on seed 0's
  checkpoint, resolved.
- Seed 1 tuned in 1,575 s and seed 2 in 1,324 s (wall clock of the stage).

On the GPU, seed 0's bundle on its 300 pictures, greedy as verify sends it, through
litert-lm 0.18.0 from PyPI; the copy with the vision sections unconstrained is the
bundle with its two `backend_constraint = "cpu"` lines removed and nothing else
changed. A script outside litetune sent each picture as verify does
(`evaluate.picture_message`); `verify --backend gpu` at `e0bbf41` (a wheel built from
that commit; its sha256 is with the run) ran the unconstrained copy.

| host | text / vision | bundle | replies unlike the same host's CPU |
|---|---|---|---|
| NVIDIA A100, Linux (Vulkan) | CPU / CPU | 0.8867 | |
| NVIDIA A100 | GPU / CPU | 0.8800 | 6 |
| NVIDIA A100 | GPU / GPU (unconstrained copy) | 0.8800 | 6 |
| NVIDIA A100, `verify --backend gpu` at `e0bbf41` (a wheel built from that commit; its sha256 is with the run) | GPU / GPU (unconstrained copy) | 0.8800, reference 0.8800, 0.0000 ±0.0131, 4 discordant | |
| NVIDIA A100, `verify --backend gpu` at `e633e3c` (a wheel built from that commit; its sha256 is with the run), the bundle as convert wrote it | GPU / CPU (the bundle's constraint, recorded) | 0.8800, reference 0.8800, 0.0000 ±0.0131, 4 discordant | |
| Apple M5 Pro (Metal) | CPU / CPU, 8 threads (unconstrained copy) | 0.8833 | |
| Apple M5 Pro | GPU / GPU (unconstrained copy) | 0.8733 | 4 |

- On the bundle as convert wrote it, `verify --backend gpu` gave the vision encoder and
  adapter the CPU, recorded both sections' `cpu` constraint and the reason, and passed.
  These are the backends litetune gave the engine; nothing it reads shows which
  device the vision encoder itself ran on.
  An earlier attempt of that run read a GPU weight cache an llvmpipe run had left beside
  the file and answered every picture with one repeated word; the numbers here are from
  after those cache files were deleted (*A GPU cache built on a software adapter*, which
  litetune's GPU runs now avoid).
- No reply on any GPU fell outside the three labels. Of the A100's six GPU/GPU replies
  unlike its CPU's, the CPU was right on three and the GPU on one; on the Mac the CPU
  was right on three of four, the GPU on none.
- The Mac's CPU and the Xeon's gave 8 different replies of 300 (0.8833 against 0.8867).
  The Mac's CPU ran at 8 threads; on a CPU with SME2 LiteRT-LM's results depend on
  the thread count, which is why `verify` holds it to one there ([docs/reference.md](docs/reference.md#which-runtime-each-version-measures-on)).
- On the Mac the GPU took a median 493 ms per picture and the CPU 1,287 ms, one run
  after the other. The A100's times are not given: a tune ran on the same GPU.

#### On a phone, through flutter_edge_ai

Measured 2026-12-04 on a Galaxy S25 Ultra (`SM-S938U1`, SM8750, Android 15, build
`AP3A.240905.015.A2`), seed 0's `dynamic_wi8_afp32` bundle above (sha256 `82ba403a…`,
also computed on the phone) on the same 300 held-out rows. The app was flutter_edge_ai's example
app at flutter_edge_ai `e07498352`, with flutter_edge_ai_litertlm 1.22.2 and its
LiteRT-LM native release `native-v0.20.0-a`, and an integration test that calls what an
app calls: `installModel(modelType: ModelType.gemma4, fileType:
ModelFileType.litertlm).fromFile(…).install()`, `getActiveModel(maxTokens: 4096,
preferredBackend: PreferredBackend.cpu` or `.gpu`, `supportImage: true)`, then per
picture a new `openChat(modelType: ModelType.gemma4, supportImage: true, topK: 1,
topP: 1.0, temperature: 1.0, randomSeed: 0, maxOutputTokens: 16)` and one
`Message.withImages` turn, the picture before the text (the package's order for
Gemma 4). The phone recorded each reply; the host scored them with `verify`'s
`exact-text` scorer and paired interval. The host rows are the CPU of the
GPU table's Linux machine, `Intel(R) Xeon(R) CPU @ 2.20GHz`, at 8 threads, through the
script of that table: on litert-lm 0.18.0 from that run,
and on litert-lm 0.20.0, the phone's runtime version, added on the same machine.

| where | runtime | text / vision | exact match | same reply as the Xeon on 0.18.0 | on 0.20.0 | median per picture |
|---|---|---|---|---|---|---|
| Xeon CPU | litert-lm 0.18.0 | CPU / CPU | 0.8867 | | 294 of 300 | |
| Xeon CPU | litert-lm 0.20.0 | CPU / CPU | 0.8767 | 294 of 300 | | 3,060 ms |
| phone, flutter_edge_ai | `native-v0.20.0-a` | CPU / CPU | 0.8833 | 292 of 300 | 292 of 300 | 5,621 ms |
| phone, flutter_edge_ai | `native-v0.20.0-a` | GPU / CPU | 0.8767 | 291 of 300 | 293 of 300 | 4,738 ms |

- No paired difference resolves. The phone minus the Xeon on 0.20.0 is +0.0067 ±0.0185
  on the CPU (8 discordant) and 0.0000 ±0.0160 on the GPU (6); minus the Xeon on
  0.18.0, −0.0033 ±0.0173 (7) and −0.0100 ±0.0173 (7). The phone's GPU minus its own
  CPU is −0.0067 ±0.0131: 5 different replies, the CPU right on three, the GPU on one. The A100's
  GPU/CPU run and the phone's GPU gave 297 of 300 equal replies.
- No reply fell outside the three labels, and no turn returned an error.
- The backends are what the engine reported after it started
  (`activeBackend`, `activeVisionBackend`): the vision encoder ran on the CPU in both
  runs, where the bundle constrains it (above); the test asked for no vision backend.
  The GPU run did not fall back. For Gemma 4 at `maxTokens` 4096 flutter_edge_ai_litertlm chose float32
  activations on the GPU and logged why.
- Latency is the wall clock of one turn, `openChat` to `close`, with the picture's bytes
  already read; the Xeon's is a conversation's creation to its close. On the phone's CPU
  the first 50 pictures took a median 4,756 ms, and pictures 51–100, 101–200 and 201–300
  5,777, 5,629 and 5,493 ms; what changed is not measured. The Xeon's 0.18.0 run is not timed here, for the
  reason the A100's times are not given above.
- On the Xeon the int4 bundle (`dynamic_wi4b32_emb8_afp32`) scored 0.7900 on both
  runtimes, with 295 of 300 equal replies (0.0000 ±0.0131, 4 discordant). Not measured:
  int4 on the phone, any other phone, the NPU.

### Gemma 4 E2B tuned on audio clips: Speech Commands

Measured 2026-12-07 with litetune's own stages, from a wheel built at the commit
that answered the branch's first review round (`3f123ef`, before the branch was
rebased onto `convert litertlm`, so `convert` was run without the format). The
commands were `prepare` → `tune` → `convert --recipe dynamic_wi8_afp32` and
`--recipe none` → `verify --scorer exact-text`, on one A100 40GB (tune and the
reference) and the same machine's 12-vCPU Intel Xeon @ 2.20GHz (the candidate,
litert-lm 0.20.0, CPU text and audio backends). The checkpoint was
`google/gemma-4-E2B-it` at `3e22461f`.

**The rows.** Google Speech Commands v0.02 (CC BY 4.0), archive sha256 `af14739e…`.
The 4,200 rows are the clips the 2026-12-06 audio spike outside litetune chose
(4,198 distinct after `prepare` named them by content; two training clips appear twice):
100 per label from its training speakers and 20 per label from its held-out
speakers, 35 labels. Every clip is 16 kHz mono 16-bit WAV of at most one second.

- Each row is the question listing the 35 words, the clip, and its word as `target`.
- Each row's speaker is its `group`, so `prepare --heldout-size 700 --seed 0` split
  whole speakers: 3,544 training and 656 held-out rows, 1,455 and 263 speakers,
  none on both sides, 12 to 26 held-out rows per label.
- The turn is the text and then the clip, flutter_edge_ai's order for Gemma 4. The
  spike trained and measured the clip before the text, on its own split, so its
  numbers are not paired with these.

**The audio mask under eager attention.** In the 2026-12-06 audio spike outside
litetune (standalone scripts; transformers 5.16.1, `google/gemma-4-E2B-it` at
`3e22461f`), the untuned checkpoint scored 0.1771 exact match on its 700 held-out
Speech Commands clips with the audio attention mask transformers builds under eager
attention, and 0.4171 with that mask made bool: −0.2400 ±0.0406, resolved. The bool
mask is what `tune` and `verify`'s reference gave the audio tower in the runs below ([docs/models.md](docs/models.md#gemma-4-and-nemotron-35-bolt-tuned-on-audio-clips)).

**Tune.** LoRA r16/α32 on the seven projections of the text tower (205 modules,
24,158,208 trainable parameters), lr 2e-4, 2 epochs, batch 8 as micro-batches of
one clip, bfloat16, the audio tower's attention mask fixed for transformers 5.16.1
([docs/models.md](docs/models.md#gemma-4-and-nemotron-35-bolt-tuned-on-audio-clips)).

- Each clip became 8 to 25 soft tokens.
- The padding check on the first clip moved the audio tower's output by 3.5e-6 in
  the training load and by 6.8e-7 in the reference's float32 load. The limit is 1e-4.
- All 1,413 tensors of the vision and audio towers, their embedders and the token
  embeddings hashed the same after the merge.
- The stage took 1 h 30 min of wall clock, provisioning `train-audio` included.
  Peak CUDA memory allocated was 10.73 GB.
- Each convert took about 20 min and peaked at 62.8 GB resident.

| bundle | float reference | bundle | cost of conversion (paired) |
|---|---|---|---|
| `dynamic_wi8_afp32` | 0.9284 (609/656) | 0.9116 (598) | +0.0168 ±0.0108, 13 of 656 discordant, resolved |
| `none` (float32) | 0.9284 (609/656) | 0.9101 (597) | +0.0183 ±0.0103, 12 of 656 discordant, resolved |

- Removing the quantisation did not remove the gap. The two bundles gave the same
  answer on 654 of 656 clips and were wrong on the same 58, the float32 bundle on one
  more: `dynamic_wi8_afp32` against float32 is +0.0015 ±0.0046, unresolved.
- The reference gave the same 656 replies in both runs.
- What separates bundle and reference is the rest of the path: the export of the
  text model and of the audio encoder and adapter, and LiteRT-LM running them, with
  its own decoding of the WAV and its own mel features in place of transformers'.
  This run cannot say how much of the gap each part makes.
- The 12 clips the `dynamic_wi8_afp32` bundle got wrong and the reference right, as
  word → bundle's answer: three → tree (twice), four → forward, nine → no, two → zero,
  zero → visual, bird → bed, cat → bed, happy → cat, right → happy, up → happy,
  visual → happy. On one clip only the bundle was right.
- Three of the reference's answers fell outside the 35 words: "fellow", "back" and
  "so". The bundles answered "back" and "so" there too; on the third the float32
  bundle answered "fellow" and the `dynamic_wi8_afp32` bundle the right word,
  "follow".
- `verify` rendered every prompt to the same token ids on both sides (656 of 656).
- By the two sides' source, no held-out clip has a length at which LiteRT-LM gives
  one soft token more than the reference's processor.
- The bundles declare TOP_P, top_k 64, temperature 1.0, as the picture bundles do.
  `verify` sent top_k 1 in their place.
- Bundle sha256: `a6a423fc…` (`dynamic_wi8_afp32`) and `c068f8ed…` (`none`). The
  files went with the machine.

## A fourth family, and the first that is not Gemma

[The headline numbers](#the-headline-numbers) and the [second](#a-second-family-and-the-second-scorer) and
[third](#a-third-family-and-the-marker-the-vocabulary-did-not-know) families measure a Gemma: FunctionGemma and Gemma 3 fine-tuned
here, Gemma 4 converted from its base weights and fine-tuned here. This one is `Qwen/Qwen3-0.6B`
@ `c1899de2`, the first model measured here that litetune had no per-model
rule for — `convert` said "no per-model rules for this checkpoint" on the
tuned checkpoint and on the base.

The task, the rows and the scorer are the second family's: LoRA r16/α32, lr
2e-4, one epoch, batch 8, over the same 2,400 rows of `mteb/banking77`, scored
on the same 600 held-out rows — both runs' verify manifests record split
`0c7505b2b6f69ab1`, and their prepare reports the same `heldout.content_sha256`
— with `--scorer exact-text`, a 256-token limit and prompt mode
`runtime_rendered`. `tune` was given no `--prompt-mode` and inferred it: 0% of
the 2,400 training prompts carry a control token, so they are bare text and
training renders the model's own chat template around them the way the runtime
will. `verify` read that record back from beside the checkpoint, and before
generating anything it found the runtime and the reference rendering identical
token ids on all 600 prompts. What differs from the second family is recorded:
`max_seq_length` 256 rather than 160. Training and the float reference ran on
one A100-SXM4-40GB in bfloat16, and both candidates on litert-lm 0.16.1's CPU
backend in the same container, 12 vCPU. litetune 0.1.6; training environment `torch==2.5.1`,
`transformers==5.16.1`, `peft==0.20.0`; export environment
`litert-torch-nightly==0.10.0.dev20260826`, `litert-lm==0.16.1`,
`litert-lm-builder==0.16.1`, `numpy==2.0.2`.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Base model | *not scored* | — | — |
| Fine-tuned | **0.6983** ±0.0367 | 0.6917 ±0.0370 | 0.6817 ±0.0373 |
| Cost of conversion | — | +0.0067 ±0.0146 *(unresolved, 20 discordant)* | **+0.0167** ±0.0113 *(resolved, 12 discordant)* |

On litert-lm 0.16.1. The same bundles on 0.17.1 are [at the end of this
section](#qwen3-06b-on-litert-lm-0171).

**On 0.16.1 one cost is resolved and one is not**, where both of the second
family's were unresolved — and the resolved one rests on fewer disagreements,
not more. `weight_only_wi8_afp32` costs +0.0167 with an interval of ±0.0113 on
12 disagreements out of 600, eleven of which fall the same way;
`dynamic_wi8_afp32` costs +0.0067 inside ±0.0146 on 20, split twelve against
eight. That is the arithmetic the headline section describes, seen once more:
what buys an interval is the imbalance between the two directions, not the
count.

Across the two families the manifests support one observation and no ranking.
The fine-tuned Qwen3 scores higher on these rows than the fine-tuned Gemma 3
did, 0.6983 against 0.6717, and its conversions disagree with their float model
on 20 and 12 rows against Gemma 3's 34 and 16. litetune computes no interval for
a difference between two models, so that is not a resolved difference, and the
conversion costs are not ranked across families: both runs' references ran on a
different device from their candidates, so both carry that difference.

### What this run established that the table does not show

**The exporter needs no flag for the family.** Both recipes exported with no flag
from litetune, and the tuned checkpoint's `config.json` names `model_type: qwen3`.
That is the model-type trap `models.py` describes, seen from the other side: `qwen3`
is on the exporter's own list, so the config's `model_type` selects the right type
with no override. `models.py` records it as `qwen-3`, scoped then to 0.6B, the one size
run (it has also claimed 1.7B since its template was found to be 0.6B's byte for byte); from LiteRT-LM 0.18.0 that rule put a block in front of the checkpoint's own
template, for the runtime rather than the exporter, and from litetune 0.4.3 it hands the checkpoint
LiteRT-LM's own Qwen 3 template where that renders single turns as the checkpoint's own does
(*The 0.17.1 re-measurements again on litert-lm 0.18.0*).

**The terminator is the template's close, and it is also the tokenizer's
eos.** `generation_config.eos_token_id` is `[151645, 151643]` — `<|im_end|>`
and `<|endoftext|>` — and `<|im_end|>` closes a turn in the chat template.
Training in `runtime_rendered` takes the terminator from that template, so
`tune` recorded `turn_terminator: {ids: [151645, 198], source: "chat_template",
text: "<|im_end|>\n"}` — the marker and the newline the template writes after
it — and `contract.json` carries that into `stop_tokens`. On the reference,
`terminators_trimmed` read 600 of 600, one marker each. The second family's
section describes Gemma 3, where the tokenizer's eos and the template's close
are two different markers; here they are the same one.

**The runtime side returns no terminator.** On litert-lm `terminators_trimmed`
read 0 of 600 and the manifest records "600 of 600 litert-lm generations end
without a terminator", for both recipes, while liveness found no empty,
leaking or degenerate generation among the 600 and every one exited zero. The
generations stopped; the runtime hands back the text without its stop token.
The unterminated-share check reads only the transformers reference, whose
decoder is asked to keep special tokens.

**Measuring the second recipe took several times as long.** Timed in the
earlier run of these same bundles and not re-timed here: the first time each
bundle ran, litert-lm wrote an XNNPACK cache beside it, 601,946,856 bytes
for `dynamic_wi8_afp32` and 2,385,932,008 for `weight_only_wi8_afp32`, three
times that bundle's 771,404,928. On the same machine the 600-prompt verify,
float reference included and a five-prompt verify run before it, took 27
minutes for `dynamic_wi8_afp32` and 2 hours 10 minutes for
`weight_only_wi8_afp32`. Nothing measured whether the cache is the reason.

**What it did not establish.** No untuned-base score. This run never reached
the base step: the guard ahead of it stopped the container and recorded
"untuned Qwen3-0.6B reasons without a token limit on the CLI candidate". The
earlier run met the same thing from the other side: a five-prompt `verify`
given 900 seconds that did not finish. So training gain is unattributed here
too. One run.
The converted candidates ran on CPU in this run. The same artifacts were later run on a
phone, on both its CPU and its GPU — see *What four bits cost*. A Qwen3-0.6B fine-tune on a phone's NPU came
later, in *`verify --backend npu` on SM8750*.

### Limitations carried by these manifests

Four on `dynamic_wi8_afp32`, three on `weight_only_wi8_afp32`: the last is
absent there because that cost resolves on 0.16.1.

- The candidate ran on litert-lm's CPU backend; its GPU backend is a different executor
  and this number does not predict it.
- The candidate ran on CPU and the reference on CUDA, so the difference carries
  a hardware difference as well as a conversion one. Reported rather than
  refused: litetune cannot pin the runtime side to a device, and a refusal
  would leave such a machine unable to verify at all.
- Decoding was passed to transformers (`max_tokens` 256, greedy) but not to
  litert-lm, which uses the pinned runtime's defaults; both are greedy, and the
  token limit is unverified on the runtime side. 600 of 600 runtime generations
  end without a terminator, which [What this run established that the table does not show](#what-this-run-established-that-the-table-does-not-show-1)
  accounts for.
- On `dynamic_wi8_afp32` only: the sample does not resolve that difference.
  `weight_only_wi8_afp32` carries no such line, and its table entry above says
  why — +0.0167 ±0.0113, resolved on 12 discordant.

### Qwen3-0.6B on litert-lm 0.17.1

The same bundles and rows, verified again as [The banking77 sections on
litert-lm 0.17.1](#the-banking77-sections-on-litert-lm-0171) describes. The two
runs differ in runtime, transport and possibly CPU, so a difference between the
rows is not attributed to the runtime.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| 0.16.1 run | **0.6983** ±0.0367 | 0.6917 ±0.0370 | 0.6817 ±0.0373 |
| 0.17.1 run | **0.6983** ±0.0367 | 0.6983 ±0.0367 | 0.6933 ±0.0369 |
| Cost of conversion, 0.17.1 run | — | +0.0000 ±0.0103 *(unresolved, 10 discordant)* | +0.0050 ±0.0073 *(unresolved, 5 discordant)* |

The `weight_only_wi8_afp32` cost resolved on 0.16.1 and does not here: +0.0167
on 12 discordant rows, eleven one way, there; +0.0050 on 5, four one way, here.
That is two runs' verdicts, not a measured change in the cost, and neither run
is withdrawn. `dynamic_wi8_afp32` is unresolved in both, on 10 discordant rows
against 20.

## The same family, four times the size

`google/gemma-3-1b-it` @ `dcc83ea8`, the other size `models.py` scopes the
`gemma-3-text` family to, and until this run the one of the two that had never
been measured. The rule already required
`--litert_lm_model_type_override=gemma3` for it, on the strength of the 270M;
this run is the first time the flag was exercised on the 1B, and `convert`
added it for the same reason — `config.json` declares `model_type:
gemma3_text`, which the exporter does not recognise.

The task, the rows and the scorer are the second family's, and so is
`max_seq_length` 160: LoRA α32, lr 2e-4, one epoch, batch 8, bfloat16 over the
same 2,400 rows of `mteb/banking77`, scored on the same 600 held-out rows of
split `0c7505b2b6f69ab1`, `--scorer exact-text`, a 256-token decode limit,
prompt mode `runtime_rendered`. `tune` was given no `--prompt-mode` and
inferred it: 0% of the 2,400 training prompts carry a control token. `verify`
read that record back from beside the checkpoint and, before generating
anything, found the runtime and the reference rendering identical token ids on
all 600 prompts, with the runtime's prefill count equal to the reference's on
the 8 it was sent. 13,045,760 of 999,885,952 parameters trained, final loss
0.3985, the loss computed on 0.1605 of tokens. The model is gated, so it ran
offline from a local copy of that revision. Training and the float reference
ran on one A100-SXM4-40GB, both candidates on litert-lm 0.16.1's CPU backend
in the same container, 12 vCPU. litetune 0.1.7; training environment
`torch==2.5.1`, `transformers==5.16.1`, `peft==0.20.0`,
`sentencepiece==0.2.0`; runtime `litert-lm==0.16.1`, `numpy==2.0.2`.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Base model | **0.0000** | 0.0000 | — |
| Fine-tuned | **0.7533** ±0.0345 | 0.7450 ±0.0349 | 0.7367 ±0.0352 |
| Cost of conversion | — | +0.0083 ±0.0157 *(unresolved, 23 discordant)* | **+0.0167** ±0.0122 *(resolved, 14 discordant)* |

On litert-lm 0.16.1. The same bundles on 0.17.1 are [at the end of this
section](#gemma-3-1b-on-litert-lm-0171).

The two costs fall the same way as the fourth family's and for the same
arithmetic: on 0.16.1 `weight_only_wi8_afp32` resolves on 14 disagreements while
`dynamic_wi8_afp32` does not on 23. Sizes are 1,331,074,352 and 1,331,336,720
bytes.

### What this run established that the table does not show

**The untuned base answers nothing, and this time it was scored rather than
refused.** Both sides of the base comparison — the converted base and the
untuned float it came from — score **0.0000 on all 600 rows**. `verify` reports
`unmeasured` and exits 3, and the reason its manifest gives is not the zero: the
comparison names the untuned base as its reference, so conversion and training
are confounded in it and both attribution fields are unavailable. The zero is
what is left when that is said — two scores of nothing to subtract from each
other. The second family reached the same dead end from the other
side, where the base never reached the quality tier — refused for empty output
in the run of record, and for repetition in the withdrawn `prerendered` one. Two
sizes of one family, two ways of establishing nothing about training gain.

**The terminator is the template's close, as it is for the 270M.**
`tune` recorded `turn_terminator: {ids: [106, 107], source: "chat_template",
text: "<end_of_turn>\n"}`, and on the reference `terminators_trimmed` read 600
of 600, one marker each. On litert-lm it read 0 of 600, which is what the
fourth family's section describes: the runtime hands back the text without its
stop token.

**It scores higher than either model measured before it on these rows** —
0.7533 against Qwen3-0.6B's 0.6983 and gemma-3-270m's 0.6717 — and that is an
observation, not a resolved difference: litetune computes no interval for a
difference between two models, and all three references ran on a different
device from their candidates.

### gemma-3-1b on litert-lm 0.17.1

The same bundles and rows, verified again as [The banking77 sections on
litert-lm 0.17.1](#the-banking77-sections-on-litert-lm-0171) describes. The two
runs differ in runtime, transport and possibly CPU, so a difference between the
rows is not attributed to the runtime.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| 0.16.1 run | **0.7533** ±0.0345 | 0.7450 ±0.0349 | 0.7367 ±0.0352 |
| 0.17.1 run | **0.7533** ±0.0345 | 0.7433 ±0.0350 | 0.7533 ±0.0345 |
| Cost of conversion, 0.17.1 run | — | +0.0100 ±0.0113 *(unresolved, 12 discordant)* | +0.0000 ±0.0065 *(unresolved, 4 discordant)* |

The `weight_only_wi8_afp32` cost resolved on 0.16.1 and does not here: +0.0167
on 14 discordant rows, twelve one way, there; +0.0000 on 4, two each way, here.
That is two runs' verdicts, not a measured change in the cost, and neither run
is withdrawn. `dynamic_wi8_afp32` is unresolved in both, on 12 discordant rows
against 23.

## A fifth family, and the first where channelwise four bits answered

`Qwen/Qwen2.5-0.5B-Instruct` @ `7ae55760`, 494,032,768 parameters, and a
checkpoint litetune held no rule for when it ran — as Qwen3-0.6B was when *it*
ran. `models.identify` returned None for it, so every `convert` in this run
printed the unknown-family note — that litetune's rules were paid for one
family at a time and a family it has not met is one whose required flags are
simply unknown. The bundle is typed correctly regardless, and not by
litetune: `config.json` says `model_type: "qwen2"`, and the switch in
`litert_lm_builder.py` — which lives in the export environment rather than in
this repository, read at `litert_torch/generative/export_hf/core/` in
litert-torch 0.10.0.dev20260826 — has `case 'qwen2' | 'qwen2p5'`. It did not
run offline: this run logged `HF_HUB_OFFLINE=unset` where both Gemma 3 runs
logged `HF_HUB_OFFLINE=1`. Whether the weights then came over the network or
off a cache already on the instance is not something these manifests record,
for this run or for those.

The task, the rows and the scorer are the second family's, and `max_seq_length`
256 is the fourth family's: LoRA α32, lr 2e-4, one epoch, bfloat16 over the same
2,400 rows of `mteb/banking77`, scored on the same 600 held-out rows of split
`0c7505b2b6f69ab1`, `--scorer exact-text`, a 256-token decode limit, prompt mode
`runtime_rendered`. `tune` was given no `--prompt-mode` and inferred it: 0% of
the 2,400 training prompts carry a control token. `verify` read that record back
from beside the checkpoint and, before generating anything, found the runtime
and the reference rendering identical token ids on all 600 prompts, with the
runtime's prefill count equal to the reference's on the 8 it was sent — on all
seven verifies this run produced, the untuned base included. 8,798,208 of 494,032,768 parameters trained, final
loss 0.4472, the loss computed on 0.0946 of tokens. Training and the float
reference ran on one A100-SXM4-40GB, every candidate on litert-lm 0.16.1's CPU
backend in the same container, 12 vCPU. litetune 0.1.8; training environment
`torch==2.5.1`, `transformers==5.16.1`, `peft==0.20.0`,
`sentencepiece==0.2.0`; runtime `litert-lm==0.16.1`, `numpy==2.0.2`.

The float reference in every Qwen2.5 run here, this section's and the
re-measurements on 0.17.1 and 0.18.0, decoded with `repetition_penalty` 1.1:
litetune up to 0.4.1 left the checkpoint's `generation_config` in force, and
transformers merges it into a greedy `generate` call. litetune 0.4.2
decodes the reference greedily without it. On 2026-10-12, on litert-lm 0.18.0,
the `dynamic_wi8_afp32` bundle verified against the same tuned checkpoint with
the reference of 0.4.1 and with that of 0.4.2 gave the same figures both
times: candidate 0.7700, reference 0.7700, cost 0.0000 on 8 discordant rows,
which are the 0.18.0 figures published in [The 0.17.1 re-measurements again on litert-lm 0.18.0](#the-0171-re-measurements-again-on-litert-lm-0180). The candidate never decoded with a
penalty: LiteRT-LM applies none unless asked, and litetune does not ask.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Base model | **0.0000** | 0.0000 | — |
| Fine-tuned | **0.7700** ±0.0337 | 0.7600 ±0.0342 | 0.7600 ±0.0342 |
| Cost of conversion | — | +0.0100 ±0.0131 *(unresolved, 16 discordant)* | +0.0100 ±0.0103 *(unresolved, 10 discordant)* |

On litert-lm 0.16.1. The same bundles on 0.17.1 are [at the end of this
section](#qwen25-05b-on-litert-lm-0171).

Sizes are 647,312,304 and 647,492,736 bytes.

### What this run established that the table does not show

**Neither eight-bit cost resolves here, and on the same runtime one did on each
of the two models before it.** On litert-lm 0.16.1 Qwen3-0.6B and gemma-3-1b
both had `weight_only_wi8_afp32` resolve at +0.0167 while `dynamic_wi8_afp32`
did not; re-measured on 0.17.1, neither resolves. This model puts both inside
their intervals. The reason is in the discordant column rather than in the
accuracy: the candidate was discordant with the reference on 16 rows under one
recipe and 10 under the other, and a paired test on 600 examples cannot separate
a difference that small from none. That is a statement about this sample, not a
finding that the conversion is free.

**It scores higher than any model measured before it on these rows** — 0.7700
against gemma-3-1b's 0.7533, Qwen3-0.6B's 0.6983 and gemma-3-270m's 0.6717,
from the second smallest of the four. As with the 1B, this is an
observation and not a resolved difference: litetune computes no interval for a
difference between two models, and every reference here ran on a different
device from its candidate.

**The untuned base establishes nothing, as on the 1B.** Both
sides score **0.0000 on all 600 rows**, `verify` reports `unmeasured` and exits
3, and its manifest gives the same reason as the 1B's: the reference is the
untuned base, so training and conversion are confounded and both attribution
fields are unavailable. Of the five models fine-tuned and measured on banking77 up to
this run, not one has a recorded training gain — two scored zero on both sides, one was refused for
empty output, one was never scored, and Gemma 4's tuned run records no base figure at
all. FunctionGemma, at the top of this file, was then the only model
here with one at all — on another task, with another scorer, and with three
readings of the figure that section sets against each other.

**The terminator is the template's close, as in the three banking77 runs of
record before it.** `tune`
recorded `turn_terminator: {ids: [151645, 198], source: "chat_template", text:
"<|im_end|>\n"}`, and on the reference `terminators_trimmed` read 600 of 600,
one marker each. On litert-lm it read 0 of 600 — the runtime hands back the text
without its stop token, which the fourth family's section describes.

### Qwen2.5-0.5B on litert-lm 0.17.1

The same bundles and rows, verified again as [The banking77 sections on
litert-lm 0.17.1](#the-banking77-sections-on-litert-lm-0171) describes. The two
runs differ in runtime, transport and possibly CPU, so a difference between the
rows is not attributed to the runtime.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| 0.16.1 run | **0.7700** ±0.0337 | 0.7600 ±0.0342 | 0.7600 ±0.0342 |
| 0.17.1 run | **0.7700** ±0.0337 | 0.7700 ±0.0337 | 0.7717 ±0.0336 |
| Cost of conversion, 0.17.1 run | — | +0.0000 ±0.0092 *(unresolved, 8 discordant)* | −0.0017 ±0.0057 *(unresolved, 3 discordant)* |

Neither cost resolves in either run; the discordant rows are 8 and 3, against
16 and 10.

## The two Qwen families, one size up

`Qwen/Qwen3-1.7B` @ `70d244cc`, 1,720,574,976 parameters, and
`Qwen/Qwen2.5-1.5B-Instruct` @ `989aa798`, 1,543,714,304 parameters, run on
2026-10-19 with the code that first claims them in the `qwen-3` and `qwen-2.5`
rules, before it was merged: commit 1e42ebb, which reports 0.5.1. Each ships its smaller size's chat template
byte for byte -- `a55ee1b1…` and `cd8e9439…`, the digests `convert` read back from
the checkpoints -- and declares the same `model_type` and architecture, which is
what the rules were widened on. This run is what they then did.

The task, the rows and the scorer are the fifth family's: LoRA α32, rank 16, lr
2e-4, one epoch, batch 8, bfloat16, `max_seq_length` 256, the same 2,400 rows of
`mteb/banking77` and the same 600 held-out rows of split `0c7505b2b6f69ab1`,
`--scorer exact-text`, prompt mode `runtime_rendered`, which `tune` inferred and
`verify` read back from beside the checkpoint. On all four verifies the runtime and
the reference rendered identical token ids on all 600 prompts, with the runtime's
prefill count equal to the reference's on the 8 it was sent. Trained parameters
17,432,576 (Qwen3) and 18,464,768 (Qwen2.5), final loss 0.6226 and 0.3756.
Training and the float reference ran on one A100-SXM4-40GB, every candidate on
litert-lm 0.18.0's CPU backend on `Intel(R) Xeon(R) CPU @ 2.20GHz`, 12 vCPU.
Training environment `torch==2.5.1`, `transformers==5.16.1`, `peft==0.20.0`;
export environment `litert-torch-nightly` 0.10.0.dev20260926,
`ai-edge-quantizer-nightly` 0.10.0.dev20260926, litert-lm-builder 0.18.0.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| Qwen3-1.7B, fine-tuned | **0.7400** ±0.0351 | 0.7383 ±0.0352 | 0.7383 ±0.0352 |
| Cost of conversion | — | +0.0017 ±0.0098 *(unresolved, 9 discordant)* | +0.0017 ±0.0086 *(unresolved, 7 discordant)* |
| Qwen2.5-1.5B-Instruct, fine-tuned | **0.7683** ±0.0338 | 0.7717 ±0.0336 | 0.7733 ±0.0335 |
| Cost of conversion | — | −0.0033 ±0.0113 *(unresolved, 12 discordant)* | −0.0050 ±0.0073 *(unresolved, 5 discordant)* |

On litert-lm 0.18.0. Sizes are 2,056,778,672 and 2,057,090,176 bytes for Qwen3,
1,802,859,440 and 1,803,072,640 for Qwen2.5. The untuned base was not scored.

**The template each rule chose is the one it chooses for the smaller size.** For
Qwen3-1.7B `convert` packed LiteRT-LM v0.18.0's canonical Qwen 3 template
(`chat_template.source` `canonical`), offered because `tune`'s record says the
checkpoint was trained `runtime_rendered` without declarations, and chosen after
its 96 single-turn renderings matched the checkpoint's own. For
Qwen2.5-1.5B-Instruct it composed the checkpoint's own template behind the
text-parts block (`composed`). Every bundle passed the conversation check after
export (72 cases, each a prefix of the next), and the bundles read back as
`llm_model_type` `qwen3` and `qwen2p5`, with no type override.

**Both hold a LiteRT-LM conversation.** On litert-lm-api 0.18.0's CPU backend each
`dynamic_wi8_afp32` bundle answered three messages in one `Conversation` and two
held-out prompts in another, every send returning a reply -- the second message is
where a Qwen3 bundle failed before #78.

**Neither model is shown to be better or worse than its smaller size.** Qwen3-1.7B's
float 0.7400 and Qwen2.5-1.5B-Instruct's 0.7683 sit beside Qwen3-0.6B's 0.6983 and
Qwen2.5-0.5B-Instruct's 0.7700 on these rows, and litetune computes no interval for a
difference between two models. Neither run scored its untuned base, so neither records
a training gain, as none of the five banking77 models before them does. No conversion cost resolves, as for the smaller sizes
on 0.17.1 and 0.18.0.

## Three more families: Granite 4.1, MiniCPM5 and Qwen 3.5

`ibm-granite/granite-4.1-3b` @ `c0650403`, 3,402,836,480 parameters,
`openbmb/MiniCPM5-1B` @ `87179e5c`, 1,080,632,832, `Qwen/Qwen3.5-0.8B` @
`2fc06364`, 752,393,024, and `Qwen/Qwen3.5-2B` @ `15852e8c`, 1,881,825,088, run
on 2026-10-20 with the code that first claims them in the `granite-4.1`,
`minicpm5` and `qwen-3.5` rules, before it was merged. Qwen3.5-0.8B and granite
ran every stage at 382925e; MiniCPM5 and Qwen3.5-2B at 1d6dee8, which adds the
start-token check below. Both report 0.5.1. From 1d6dee8 to the branch's head
only the decision path changed, and `rendering.py`'s runtime-ids script moved
into a shared function with the same body.

The task, the rows, the recipe and the environments are those of [The two Qwen families, one size up](#the-two-qwen-families-one-size-up):
the same 2,400 training and 600 held-out rows of split `0c7505b2b6f69ab1`,
`--scorer exact-text`, prompt mode `runtime_rendered`. On all eight verifies the
runtime and the reference rendered identical token ids on all 600 prompts.
Trained parameters 31,129,600 (granite), 11,206,656 (MiniCPM5), 6,389,760 and
10,911,744 (Qwen3.5); final loss 0.3506, 0.4297, 0.4143 and 0.3502.

| | float | `dynamic_wi8_afp32` | `weight_only_wi8_afp32` |
|---|---|---|---|
| granite-4.1-3b, fine-tuned | **0.7800** ±0.0331 | 0.7883 ±0.0327 | 0.7783 ±0.0332 |
| Cost of conversion | — | −0.0083 ±0.0135 *(unresolved, 17 discordant)* | +0.0017 ±0.0057 *(unresolved, 3 discordant)* |
| MiniCPM5-1B, fine-tuned | **0.7167** ±0.0361 | 0.7067 ±0.0364 | 0.7167 ±0.0361 |
| Cost of conversion | — | +0.0100 ±0.0122 *(unresolved, 14 discordant)* | +0.0000 ±0.0092 *(unresolved, 8 discordant)* |
| Qwen3.5-0.8B, fine-tuned | **0.7800** ±0.0331 | 0.7767 ±0.0333 | 0.7917 ±0.0325 |
| Cost of conversion | — | +0.0033 ±0.0113 *(unresolved, 12 discordant)* | **−0.0117** ±0.0098 *(resolved, 9 discordant)* |
| Qwen3.5-2B, fine-tuned | **0.8000** ±0.0320 | 0.7833 ±0.0330 | 0.7967 ±0.0322 |
| Cost of conversion | — | **+0.0167** ±0.0122 *(resolved, 14 discordant)* | +0.0033 ±0.0050 *(unresolved, 2 discordant)* |

On litert-lm 0.18.0. Sizes are 3,693,186,992 and 3,693,645,952 bytes for
granite, 1,098,211,248 and 1,098,440,832 for MiniCPM5, 1,036,844,976 and
1,037,303,936 for Qwen3.5-0.8B, 2,424,750,064 and 2,425,209,040 for Qwen3.5-2B.
The untuned bases were not scored.

**Two costs resolve, in opposite directions.** Qwen3.5-0.8B's `weight_only`
file scored above its float reference, on 9 discordant rows; Qwen3.5-2B's
`dynamic` file scored below its own, on 14. Each is one run's paired interval,
and neither says which way the next checkpoint will go.

**Each rule's template holds a conversation.** granite composes the checkpoint's
own template behind the text-parts block (`composed`). MiniCPM5 and both Qwen 3.5
sizes pack LiteRT-LM v0.18.0's canonical template with litetune's edits
(`litert-lm-v0.18.0-minicpm5-litetune.jinja`,
`litert-lm-v0.18.0-qwen3_5-litetune.jinja`), each chosen after its single-turn
renderings matched the checkpoint's. Every bundle passed the conversation check
after export, and on litert-lm-api 0.18.0's CPU backend each `dynamic_wi8_afp32`
bundle answered three messages in one `Conversation` and two held-out prompts in
another.

**MiniCPM5's first convert refused, and was right to.** The checkpoint's
template prints `<s>`; the runtime hands a template an empty `bos_token` and
puts the bundle's start token in front of what it renders. At 382925e `convert`
compared single turns without that start token and could not check them. The
litetune template now prints `{{- bos_token -}}`, and the single-turn check
predicts the start token the exporter will write, renders with it in front, and
reads it back from the bundle afterwards (`<s>` for MiniCPM5).

**A shared Engine carries Qwen 3.5's state from one prompt into the next**
(LiteRT-LM#3165). The first 50 held-out prompts through `verify`'s own driver
script on the `dynamic` Qwen3.5-0.8B file, against a process per prompt, which
shares nothing:

| | Qwen3.5-0.8B, prompts answered otherwise | Qwen3-0.6B, the control |
|---|---|---|
| one Engine for every prompt | 22 of 50 (2,342 s) | 0 of 50 (69 s) |
| the same, prompts in reverse order | 29 of 50 (2,881 s) | 0 of 50 (52 s) |
| an Engine per prompt | **0 of 50** (88 s) | 0 of 50 (81 s) |

The `qwen-3.5` rule therefore has `verify` build an Engine for every prompt
(0.79-0.92 s each on this CPU), and the eight Qwen 3.5 numbers above were taken
that way, which is also the faster of the two here. This measures `verify`'s
driver, not an app.

**LoRA reaches a quarter of Qwen 3.5's attention.** Six of its 24 layers are
`full_attention` and carry `self_attn.{q,k,v,o}_proj`; the other 18 are
`linear_attention`, whose projections are not among the seven names `tune`
targets. The adapter covers every layer's MLP and those six layers' attention:
96 modules on both sizes.

## LiquidAI LFM2.5

`LiquidAI/LFM2.5-350M`, 354,483,968 parameters, run on 2026-12-10 with the code
that first claims it in the `lfm2.5` rule: the banking77 table with the tree that
became commit d7f1409, the ONNX, LoRA-file and decision runs with the trees that
became e056a2b and 93f58b9. The banking77 run named no revision and its record
says none; it read the only snapshot in its cache, `9921cd4d`, which the LoRA-file
and decision runs pinned. On an Apple M5 Pro Mac mini: training on its GPU (MPS,
`--dtype float32` given on the command line), every conversion and every candidate
on its CPU, the banking77 references on its CPU (`LITETUNE_DEVICE=cpu`). Training environment `torch==2.5.1`,
`transformers==5.16.1`, `peft==0.20.0`; export environment `litert-torch-nightly`
0.10.0.dev20260926, litert-lm-builder 0.18.0; candidates on litert-lm 0.20.0.

The task, the rows and the scorer are the banking77 runs': the same 2,400
training and 600 held-out rows of split `0c7505b2b6f69ab1` (`prepare` with this
model's tokenizer wrote the same two files, content `c556354c…` and `11d96ea6…`),
LoRA α32, rank 16, lr 2e-4, one epoch, batch 8 as microbatches of 1,
`max_seq_length` 256, `--scorer exact-text`, prompt mode `runtime_rendered`. 92
modules adapted, 5,996,544 trained parameters, final loss 0.3652, 393 s. On all
four verifies the runtime and the reference rendered identical token ids on all
600 prompts.

| | float | fp32 (`none`) | fp16 (`weight_only_wf16_afp32`) | int8 (`dynamic_wi8_afp32`) | int4 (`dynamic_wi4b32_emb8_afp32`) |
|---|---|---|---|---|---|
| LFM2.5-350M, fine-tuned | **0.7383** ±0.0352 | 0.7383 ±0.0352 | 0.7383 ±0.0352 | 0.7450 ±0.0349 | 0.7000 ±0.0367 |
| Cost of conversion | — | 0.0000 *(0 discordant)* | 0.0000 *(0 discordant)* | −0.0067 ±0.0122 *(unresolved, 14 discordant)* | **+0.0383** ±0.0242 *(resolved, 55 discordant)* |
| Same answer as the float model | — | 600 of 600 | 600 of 600 | 578 of 600 | 510 of 600 |

Sizes 1,688,784,772, 845,844,576, 431,804,336 and 270,831,536 bytes, each exported
in 41-57 s; each verify took 10 to 12 minutes. The untuned base was not scored. The int4
column is `--recipe int4` as it was then, before [int4 by GPTQ](#int4-by-gptq): rounded to
nearest, the embedding table at int8. That section measures GPTQ on another LFM2.5-350M
fine-tune.

**LoRA adapts LFM2's own names.** Of the seven projections `tune` adapts on the
other families, LFM2 has only `q_proj`, `k_proj` and `v_proj`, and only in its 6
attention layers; its 10 short-convolution layers project through `in_proj` and
`out_proj`, its attention through `out_proj`, every MLP through `w1`, `w2` and
`w3`. The rule names those eight, which is what peft's `all-linear` -- Liquid
AI's own recipe -- resolves to: 92 modules on the 350M. The convolution itself
is not adapted.

**The template is LiteRT-LM's.** The checkpoint's own chat template calls
`.get()` on a message, which LiteRT-LM's MiniJinja does not take, so behind the
text-parts block it fails every single-turn case. LiteRT-LM v0.20.0's
`models/lfm2/chat_template.jinja` rendered all 96 single-turn cases as the
checkpoint's own (`chat_template.source` `canonical`; `ba551d58…` is the digest of
the checkpoint's template, and every bundle carries the packaged one, `7f0e82ec…`
with its comment), and every bundle passed the conversation check after export.
The bundle's side of both checks is rendered by the export environment's Jinja2
configured as LiteRT-LM's MiniJinja, not by LiteRT-LM; on every verify the runtime's
own prompt ids were the reference's. Past the first turn the two templates part:
an earlier reply keeps its `<think>` block in LiteRT-LM's and loses it in the
checkpoint's, and a reply with tool calls puts the calls before its text, writes the
arguments as JSON sorted by name and brackets a tool response, where the
checkpoint's puts the text first and writes Python-style arguments in their order.
The packed template now writes the tool history as the checkpoint's own does, and the
think block still parts (`tests/test_lfm.py`;
[More LiquidAI checkpoints](#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)).
Single-message prompts, which is
what litetune trains and measures, render alike. There is one BOS: training and
the reference render the turn with `<|startoftext|>` and tokenise it without adding
another (the first held-out prompt, 45 ids, one of them id 1), the runtime renders
with an empty `bos_token` and puts the start token in front, and it prefilled 45
tokens for that prompt. The exporter has no `lfm2` case and types the bundles
`generic_model`; their start token is `<|startoftext|>`.

**One Engine for every prompt answers as an Engine per prompt does.** LFM2's
short convolutions carry state from token to token, as Qwen 3.5's
linear-attention layers do ([Three more families](#three-more-families-granite-41-minicpm5-and-qwen-35)). The int8 file through `verify`'s driver on one
Engine for all 600 held-out prompts, and again with an Engine per prompt (a
private copy of the rule with `engine_per_prompt_reason` set), gave the same
text on all 600, on litert-lm 0.20.0, which carries LiteRT-LM's fix for #3165
(e1f86b05). The rule therefore gives `verify` no Engine per prompt. An Engine
took 0.048 s to load, median.

**The same checkpoint as ONNX folders.** `convert onnx` (onnxruntime-genai 0.20.0's
builder, `onnx-export` environment) built all ten folders it builds -- fp32, fp16,
int8 and int4 for the CPU, CUDA and WebGPU, less `cuda-fp32` and `cpu-fp16` --
and its probe rendered one message through each folder's
template as transformers does, text and ids. `verify` of the CPU folders on
onnxruntime-genai 0.20.0, against the same float reference and rows:

| | fp32 | int8 | int4 |
|---|---|---|---|
| LFM2.5-350M, `cpu-*` | 0.7383 ±0.0352 | 0.7417 ±0.0350 | 0.7533 ±0.0345 |
| Cost of conversion | 0.0000 *(0 discordant)* | −0.0033 ±0.0065 *(unresolved, 4 discordant)* | −0.0150 ±0.0188 *(unresolved, 33 discordant)* |
| Same answer as the float model | 600 of 600 | 595 of 600 | 549 of 600 |

Folders of 1,455,587,713, 512,155,703 and 299,605,673 bytes. On every verify the
runtime and the reference rendered identical token ids on all 600 prompts. The CUDA
and WebGPU folders were built, not run.

**A LoRA file on one base, attention only.** LiteRT-LM 0.20.0 names LoRA inputs
for attention q, k, v and o only, and 10 of LFM2.5-350M's 16 layers are short
convolutions, so `convert litertlm --lora-slots 16` gave the base slots on the 6
attention layers (`out_proj` in the `o` slot) and none elsewhere, and `tune
--delivery adapter` trained those 24 modules alone, 688,128 parameters, on the same
2,400 rows (300 s on the Mac's GPU). The int8 base is 431,735,598 bytes, the file
2,818,048. The slot check passed; the file moved the runtime's probe by 11.79 nats
against 0.0 without it; with it the float32 base was within 7.91e-05 nats of the
float32 merged reference on its own completions, on 4 held-out rows (verify scores
those on an Engine per completion for this family: `rewind_refused_reason`, below,
which its manifest records).

| | float (merged in float32) | int8 base + LoRA file |
|---|---|---|
| LFM2.5-350M, attention-only adapter | **0.5867** ±0.0394 | 0.5817 ±0.0395 |
| Cost of conversion | — | +0.0050 ±0.0157 *(unresolved, 23 discordant)* |

552 of 600 answers were the float model's. The adapter trains 24 of the merged run's
92 modules, 688,128 of its 5,996,544 parameters, and scored 0.5867 against the merged
run's 0.7383 on the same rows;
that is two trainings, not a conversion cost, and no interval is computed between them.

**A decision: scored on an Engine per option, not by rewinding.** E5's emotion
question with six options, from the "Every family on emotion" rows and flags (16,000
training, 2,000 calibration and 2,000 held-out rows; `tune --decision`, LoRA, two
epochs; int8 candidate on 300 rows on one thread, which `verify` chose on this
SME2 CPU where four were asked; `fp32` bundle as the float twin),
trained on the Mac's GPU in two legs (stopped at step 2,000 of 4,000 and resumed
from its checkpoint with the same training script), 5,996,544 trained parameters.

| scored by | verify | reference accuracy, 2,000 rows | runtime accuracy, 300 rows | top option the reference's | answer the reference's | mean KL | ms per decision, median | float twin, largest per-token difference |
|---|---|---|---|---|---|---|---|---|
| rewinding one session | **failed_harness** | 0.9295 | 0.9500 | 0.9867 | 0.9800 | 1.07e-02 | 249.0 | 6.67e+00 |
| an Engine per option | passed | 0.9295 | 0.9567 | 0.9967 | 0.9933 | 6.18e-04 | 9257.3 | 9.97e-05 |

The first reference ran on the CPU, the second on the Mac's GPU; both gave 0.9295.
Rewinding failed on the float twin, every option of its four rows: LiteRT-LM v0.20.0
zeroes the short-convolution state for a new sequence and a rewind to step 0
(e1f86b05) and, as that commit says, not for a rewind to a later step, which option
scoring is. The `lfm2.5` rule therefore sets `rewind_refused_reason`, and verify
scores each option, and a LoRA file's twin, on an Engine of its own (1,813 Engine loads
here), while generation keeps one Engine. The abstain threshold was certified on both
runs (0.6240). `bundle` wrote the section into the passing file.

**The 1.2B Instruct exports; nothing more was run on it.** `LiquidAI/LFM2.5-1.2B-Instruct`
@ `b9d816ab`, untuned, through `convert litertlm --recipe int8` with no training record:
LiteRT-LM's template was offered on the checkpoint's template digest (the 350M's bytes)
and chosen, the conversation check held, and the bundle is 1,319,423,920 bytes (162 s).
It was not tuned or verified.

## More LiquidAI checkpoints: LFM2.5-230M, LFM2-700M and LFM2.5-2.6B

Three more LFM checkpoints through the banking77 run of [LiquidAI LFM2.5](#liquidai-lfm25), one from
each rule: `LiquidAI/LFM2.5-230M` @ `40cb2ad3` (`lfm2.5`), `LiquidAI/LFM2-700M` @
`86f49fc9` (`lfm2`) and `LiquidAI/LFM2.5-2.6B` @ `7141b56c` (`lfm2.5-2.6b`), each
pinned with `--revision` and `--tokenizer-revision`, run on 2026-12-13: the 230M and
the 700M with the tree that became commit b7f0da1, the 2.6B with db54819, which writes
its template's think marker in two pieces (below). The same 2,400 training and 600 held-out rows (content
`c556354c…` and `11d96ea6…`, as `prepare` wrote them with each tokenizer), LoRA α32,
rank 16, lr 2e-4, one epoch, batch 8 as microbatches of 1, `max_seq_length` 256,
`--dtype float32`, `--scorer exact-text`, prompt mode `runtime_rendered`, merged. The
230M and the 700M trained on the CPU of a Linux x86-64 cloud VM (64 vCPUs, three
trainings at once), the 2.6B on an NVIDIA T4 under Linux; every conversion and every
candidate ran on a Linux x86-64 VM's CPU, the references on that CPU too. Export
environment `litert-torch-nightly` 0.10.0.dev20260926; candidates on litert-lm 0.20.0;
int4 by GPTQ, calibrated on the training split the tune record names. The int4 column
below was built by `--recipe int4` before [int4 embeddings](#int4-embeddings), when it
meant `dynamic_wi4b32_emb8_afp32`, the embedding table at int8; what `int4` builds now
is in the next table.

| | float | fp32 (`none`) | fp16 (`weight_only_wf16_afp32`) | int8 (`dynamic_wi8_afp32`) | int4 before #179 (GPTQ, `dynamic_wi4b32_emb8_afp32`) |
|---|---|---|---|---|---|
| LFM2.5-230M, fine-tuned | **0.7250** ±0.0357 | 0.7250 | 0.7250 | 0.7250 | 0.7100 |
| Cost of conversion | — | 0.0000 *(0 discordant)* | 0.0000 *(0 discordant)* | 0.0000 ±0.0139 *(unresolved, 18 discordant)* | +0.0150 ±0.0193 *(unresolved, 35 discordant)* |
| LFM2-700M, fine-tuned | **0.7767** ±0.0333 | 0.7767 | 0.7767 | 0.7783 | 0.7633 |
| Cost of conversion | — | 0.0000 *(0 discordant)* | 0.0000 *(0 discordant)* | −0.0017 ±0.0086 *(unresolved, 7 discordant)* | +0.0133 ±0.0153 *(unresolved, 22 discordant)* |
| LFM2.5-2.6B, fine-tuned | **0.7950** ±0.0323 | 0.7950 | 0.7950 | 0.7900 | *refused at Engine creation* |
| Cost of conversion | — | 0.0000 *(0 discordant)* | 0.0000 *(0 discordant)* | +0.0050 ±0.0098 *(unresolved, 9 discordant)* | — |

Bundles of 1,189,482,372, 596,103,264, 304,828,336 and 200,462,256 bytes for the 230M;
3,375,091,588, 1,689,079,904, 856,068,016 and 522,817,456 for the 700M;
11,842,785,156, 5,924,819,040, 2,992,222,128 and 1,788,899,248 for the 2.6B. LoRA
adapted 82 modules on the 230M (3,883,008 parameters, final loss 0.4432), 92 on the 700M
(8,945,664, 0.3473), 166 on the 2.6B (24,461,312, 0.3487, 827 s on the T4): the eight
projections, on the 6, 6 and 8 attention layers and the 8, 10 and 22 short-convolution
layers. int4 is GPTQ, calibrated on the 256 rows the tune
record names, on every layer of the 230M and the 700M. The 700M's `config.json` names its attention layers in
`full_attn_idxs` and has no `layer_types`; transformers builds them from it, and so does
litetune's LoRA geometry.

**The current int4.** `convert litertlm --recipe int4` at commit 2e623b2, which builds
`dynamic_wi4b32_afp32` (GPTQ, the embedding table at int4), on the same fine-tuned
checkpoints, then `verify` against the same float references and rows on the same kind
of VM, one verify at a time, on 2026-12-13:

| | float | int4 (GPTQ, `dynamic_wi4b32_afp32`) | Cost of conversion | Bundle |
|---|---|---|---|---|
| LFM2.5-230M, fine-tuned | 0.7250 | 0.7250 | 0.0000 ±0.0185 *(unresolved, 32 discordant)* | 169,529,472 bytes |
| LFM2-700M, fine-tuned | 0.7767 | 0.7700 | +0.0067 ±0.0139 *(unresolved, 18 discordant)* | 477,204,608 bytes |
| LFM2.5-2.6B, fine-tuned | 0.7950 | *refused at Engine creation* | — | 1,671,139,456 bytes |

GPTQ computed every fully connected weight (83, 93 and 167 layers, none rounded to
nearest) on the 256 rows the tune record names, and each bundle check found the weights
GPTQ wrote. The GPTQ steps took 152 s, 460 s and 2,294 s. On both verifies that ran,
the runtime and the reference rendered the same token ids on all 600 prompts. The 2.6B's
bundle was refused as its int8-table one was: litert-lm 0.20.0's CPU backend stopped at
Engine creation with "Failed to allocate tensors"
(`llm_litert_compiled_model_executor.cc:2834`, `litert_compiled_model.h:578`), and
`verify` ended `failed_harness`.

**Which template each bundle carries.** The 230M's own template differs from the
350M's in its bytes and renders every single-turn case as LiteRT-LM's does, so its
bundles measured here carried LiteRT-LM's unchanged. LFM2-700M's and LFM2.5-2.6B's own templates do
not render as LiteRT-LM's: LFM2's encloses the list of tools in
`<|tool_list_start|>` and `<|tool_list_end|>`, which LiteRT-LM's leaves out, on every
case with a tool, and LFM2.5-2.6B's ends every generation prompt with `<think>`. Each
rule packs LiteRT-LM's template with the one edit that closes that gap
(`models.CANONICAL_EDITS`); with it every single-turn case renders alike, and every
bundle passed the conversation check after export. Past the first turn they part: an
earlier reply keeps its think block in the bundle's template and loses it in the
checkpoints' own, and these bundles wrote a reply's tool calls before its text, as JSON
sorted by name, where the checkpoints' own write them after it, Python-style in the
order given. The current packed templates write tool history as LFM2.5-350M's, LFM2-700M's
and LFM2.5-2.6B's own do; their single-turn renderings, the ones measured here, are
byte for byte those of the bundles measured. On every verify the runtime and the reference
rendered the same token ids on all 600 prompts.

**LFM2.5-2.6B answers inside an opened think block.** Its prompt ends in `<think>`,
so the fine-tune learned to write the label after it, and on every verify no
generation on either side held a `</think>`: nothing was removed, and each was scored
as written. The verify that ran counted none of them as unclosed reasoning; it now
counts every such generation of this rule as unclosed, the block its prompt opened
never closed, and scores it the same way. The packaged template writes that `<think>`
in two pieces, `'<' + 'think>'`: the exporter declares a `thought` channel for a template
whose text holds the marker, and LFM2.5-350M exported with the marker written whole,
given LFM2.5-2.6B's prompt, answered on litert-lm 0.20.0 (an Apple M5 Pro's CPU) with
its reply in that channel and its text empty, after prefilling one token more than the
prompt holds on all 8 prompts sent; with the two pieces it declared no channel and
prefilled what the reference holds. The 2.6B's bundles declare none.

**LFM2.5-2.6B at four bits does not load.** Its `dynamic_wi4b32_emb8_afp32` bundle,
built before #179, rounded to nearest (1,788,899,248 bytes) and again with GPTQ
(1,788,899,248 bytes, its GPTQ step given 4 h on a VM of its own; convert's default
1,800 s ran out beside the other exports, a limit #190 removed), and its current `dynamic_wi4b32_afp32` bundle
(above) were each refused by litert-lm 0.20.0's CPU backend at Engine creation, "Failed
to allocate tensors", so none was scored. Its fp32, fp16 and int8 bundles loaded and were.

**The same checkpoints as ONNX folders.** `convert onnx` (onnxruntime-genai 0.20.0's
builder) built all ten folders for each, and `verify` ran the CPU folders on
onnxruntime-genai 0.20.0 against the same float references and rows:

| | `cpu-fp32` | `cpu-int8` | `cpu-int4` |
|---|---|---|---|
| LFM2.5-230M | 0.7250 | 0.7200 | 0.6883 |
| Cost of conversion | 0.0000 *(0 discordant)* | +0.0050 ±0.0098 *(unresolved, 9)* | **+0.0367** ±0.0207 *(resolved, 40)* |
| LFM2-700M | 0.7767 | 0.7717 | 0.7633 |
| Cost of conversion | 0.0000 *(0 discordant)* | +0.0050 ±0.0057 *(unresolved, 3)* | +0.0133 ±0.0167 *(unresolved, 26)* |
| LFM2.5-2.6B | 0.7950 | 0.7933 | 0.7767 |
| Cost of conversion | 0.0000 *(0 discordant)* | +0.0017 ±0.0050 *(unresolved, 1)* | **+0.0183** ±0.0150 *(resolved, 21)* |

Folders of 956,407,382, 371,716,408 and 219,605,076 bytes (230M) and 3,007,602,989,
986,496,987 and 565,575,470 (700M) and 10,840,506,669, 3,381,768,658 and
1,915,725,824 (2.6B). The CUDA and WebGPU folders were
built, not run. On every verify the runtime and the reference rendered the same token
ids on all 600 prompts.

**A LoRA file on LFM2-700M.** `convert litertlm --lora-slots 16` gave LFM2-700M's
base slots on its 6 attention layers, read from `full_attn_idxs`, and `tune --delivery
adapter` trained those 24 modules alone (983,040 parameters, 291 s on the CPU), on the
same rows. The int8 base is 855,999,249 bytes, the file 3,997,696. The slot check
passed; the file moved the runtime's probe by 5.84 nats against 0.0 without it, and the
float32 base with the file was within 4.20e-04 nats of the float32 merged reference on
its own completions, on 4 held-out rows.

| | float (merged in float32) | int8 base + LoRA file |
|---|---|---|
| LFM2-700M, attention-only adapter | **0.5983** ±0.0392 | 0.6050 |
| Cost of conversion | — | −0.0067 ±0.0167 *(unresolved, 26 discordant)* |

**LoRA files on int8 and int4 bases, the current code.** At commit 2e623b2, on
LFM2-700M and LFM2.5-230M: `prepare` and `tune --delivery adapter` again on the same rows
and flags (296 s and 94 s on the CPU), one `convert litertlm --lora-slots 16` with
`dynamic_wi8_afp32`, `dynamic_wi4b32_afp32` and `none`, the int4 base by GPTQ on
`--calibration-data` the adapter's training split (93 and 83 layers, none rounded to
nearest, 449 s and 144 s; the bundle check passed), the file written for each base,
`verify --lora-file` against the merged float32 adapter with the `none` base as the float
twin, 600 held-out rows, one at a time, and `bundle --lora-file` on each manifest, which
passed on all four. On every verify the runtime and the reference rendered the same
token ids on all 600 prompts, and the float32 base with the file was within 4.21e-04
(700M) and 6.10e-05 (230M) nats of the merged reference on 4 rows.

| | float (merged in float32) | int8 base + file | int4 base (GPTQ) + file |
|---|---|---|---|
| LFM2-700M, attention-only adapter | 0.5983 | 0.5900 | 0.5517 |
| Cost of conversion | — | +0.0083 ±0.0142 *(unresolved, 19 discordant)* | **+0.0467** ±0.0273 *(resolved, 70 discordant)* |
| LFM2.5-230M, attention-only adapter | 0.5033 | 0.5217 | 0.4467 |
| Cost of conversion | — | **−0.0183** ±0.0150 *(resolved, 21 discordant)* | **+0.0567** ±0.0296 *(resolved, 82 discordant)* |

Bases of 855,999,249 and 477,102,871 bytes (700M) and 304,775,981 and 169,444,147
(230M); files of 3,997,696 and 2,818,048 bytes. The 700M's adapter scored what the
earlier one did as a float model (0.5983); its file is not byte-identical to the earlier
file (sha256 `53a00ef6…` against `3bbe785d…`), and on the int8 base it scored 0.5900
where the earlier one scored 0.6050.

**A full fine-tune.** `tune --method full` on LFM2.5-230M, the same rows and flags
(229,693,184 parameters, final loss 0.3556, 186 s on the CPU), scored 0.7533 as a float
model and 0.7533 as an int8 bundle (304,828,336 bytes): 0.0000 ±0.0103 *(unresolved, 10
discordant)*.

**A decision on LFM2.5-1.2B-Thinking.** E5's emotion question with six options, on the
first 3,000 of the "Every family on emotion" rows: 2,000 training, 500 calibration and
500 held-out (`tune --decision`, LoRA, two epochs, runtime_rendered, `--dtype float32`;
11,108,352 parameters, 1,257 s on the CPU), an int8 candidate scored on 100 held-out rows
on four threads, the fp32 bundle as the float twin. Scored, as the rule says, on an
Engine per option: the runtime's top option was the reference's on 100 of 100 rows, mean
KL 9.47e-04, the float twin within 3.66e-04 nats on its four rows, 18,975 ms a decision,
median. The reference scored 0.9060 on the 500 held-out rows; on the 100 rows the
runtime scored 0.9300, as the reference did. No abstain threshold was certified on the
500 calibration rows, so `verify` ended `failed_gate` and `bundle` wrote nothing; the
350M's run, on 2,000 calibration rows, certified one.

**On a GPU.** A second LFM2.5-230M fine-tune, on the same rows with the same flags,
trained on a T4 (59 s), converted on that VM's CPU and verified with `--backend gpu`
(LiteRT-LM's GPU through Vulkan on the T4, observed on the GPU in every run) against
its own float reference on the T4 (CUDA):

| | fp32 | fp16 | int8 | int4 |
|---|---|---|---|---|
| LFM2.5-230M on a T4 | 0.7300 | 0.7317 | 0.7317 | 0.7117 |
| Cost of conversion | 0.0000 *(0 discordant)* | −0.0017 ±0.0050 *(unresolved, 1)* | −0.0017 ±0.0073 *(unresolved, 5)* | **+0.0183** ±0.0150 *(resolved, 21)* |

The float reference scored 0.7300. The same int8 file on that VM's CPU scored 0.7283,
+0.0017 ±0.0135 *(unresolved, 17 discordant)*. Each run used the exporter's default
LFM2 export: with its short-convolution composite (`--use_short_conv_composite`)
LiteRT-LM 0.20.0's GPU refused LFM2.5-350M at Engine creation, the composite's state
being channels-first, and with its GPU composites (`--apply_gpu_composites`) the Engine
was created and the first message failed, both on an Apple M5 Pro's GPU. LFM2.5-350M as
published, exported without them at fp32, fp16, int8 and int4 (GPTQ), answered one
prompt on that GPU at every precision; litert-lm 0.20.0 sets its hint that the graph be
fully delegated to the GPU and refuses an Engine whose graph is not, so each of those
ran whole on the
GPU. The int8 bundles of the fine-tuned 230M, 700M and 2.6B and of
LFM2.5-1.2B-Thinking, -1.2B-JP, -1.2B-JP-202606, LFM2-2.6B and -2.6B-Exp as published
each answered one prompt through litert-lm 0.20.0 on an NVIDIA T4 under Linux (Vulkan),
an Engine created under the same hint; LFM2.5-1.2B-Instruct was not run on a GPU.

## NVIDIA Nemotron 3.5 Bolt E2B and E4B

NVIDIA's post-trains of Gemma 4, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` @ `a72c56a6` and
`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` @ `45cdd367`, through the banking77 run [the second family](#a-second-family-and-the-second-scorer)
sets out, each beside the Gemma 4 checkpoint it was post-trained from, `google/gemma-4-E2B-it` @
`4adf1574` and `google/gemma-4-E4B-it` @ `4ecc2ba6`, tuned and converted on 2026-12-14 by two builds of litetune with the same rules
for these checkpoints, one on the GPU machine and one on the CPU machines. Every tune
pinned with `--revision` and `--tokenizer-revision`; the same 2,400
training and 600 held-out rows (content
`c556354c…` and `11d96ea6…`), LoRA α32, rank 16, lr 2e-4, one epoch, batch 8, `max_seq_length`
256, `--dtype float32`, `--scorer exact-text`, prompt mode `runtime_rendered`, merged. Training
on an NVIDIA A100 40GB under Linux; candidates on litert-lm 0.20.0's CPU backend. The fp32 and
rounded int4 conversions of both E2B checkpoints and of Bolt E4B ran on a 24-vCPU Intel Xeon @
2.20GHz, and the fp32 and rounded int4 rows of E2B ran their candidates on that Xeon and their
references on the A100; every other conversion and row ran on a 64-vCPU Intel Xeon @ 2.80GHz,
candidate and reference both. On the 600 rows compared for the two E2B checkpoints, the
reference on the A100 and the one on the 64-vCPU Xeon wrote the same text.

Each Bolt checkpoint has its Gemma 4 variant's `config.json` (E4B's differs in
`max_position_embeddings`, 65,536 against 131,072), and LoRA reached the same modules: 205 on E2B
(24,158,208 parameters), 258 on E4B (34,881,536), all under `language_model`. Final losses
0.3241 (Gemma 4 E2B), 0.2998 (Bolt E2B), 0.2551 (Gemma 4 E4B), 0.2646 (Bolt E4B). The two chat
templates rendered every one of the 600 prompts to the same token ids as the bundle's template,
in `verify`'s rendering check.

| | float | fp32 (`none`) | int4, rounded to nearest | int4, GPTQ |
|---|---|---|---|---|
| Gemma 4 E2B, fine-tuned | **0.7700** ±0.0337 | 0.7700 | 0.7117 | 0.7500 |
| Cost of conversion | — | 0.0000 *(0 discordant)* | **+0.0583** ±0.0255 *(resolved, 61 discordant)* | **+0.0200** ±0.0160 *(resolved, 24 discordant)* |
| Nemotron 3.5 Bolt E2B, fine-tuned | **0.7900** ±0.0326 | 0.7900 | 0.7417 | 0.7733 |
| Cost of conversion | — | 0.0000 *(0 discordant)* | **+0.0483** ±0.0229 *(resolved, 49 discordant)* | **+0.0167** ±0.0153 *(resolved, 22 discordant)* |
| Gemma 4 E4B, fine-tuned | **0.8050** ±0.0317 | 0.8050 | 0.7683 | not converted |
| Cost of conversion | — | 0.0000 *(0 discordant)* | **+0.0367** ±0.0196 *(resolved, 36 discordant)* | — |
| Nemotron 3.5 Bolt E4B, fine-tuned | **0.8233** ±0.0305 | 0.8233 | 0.7967 | not converted |
| Cost of conversion | — | 0.0000 *(0 discordant)* | **+0.0267** ±0.0185 *(resolved, 32 discordant)* | — |

Bundles of 20,134,074,464 (fp32) and 2,840,467,600 bytes (int4) for both E2B checkpoints, and
32,547,133,536 and 4,588,411,024 for both E4B checkpoints. The E4B checkpoints' int4 by GPTQ
was measured later, beside their int4-tuned, in
[int4-tuned on language models](#int4-tuned-on-language-models).

**int4 was rounded to nearest by default, before #190.** `convert litertlm --recipe int4`, with no other
flag, wrote every int4 bundle in the table's rounded column: the GPTQ step did not finish inside
`convert`'s default `--timeout-s` of 1,800 s, on the 24-vCPU machine and, for Gemma 4 E4B, on the
64-vCPU one, and `convert` exported the
rounded weights, its check passing, with the note "int4 weights rounded to nearest, GPTQ skipped:
the GPTQ step did not finish within --timeout-s (1800 s)". On the 64-vCPU machine, with
`--timeout-s 14400`, the GPTQ step took 2,176 s on Bolt E2B and 2,118 s on Gemma 4 E2B, at a peak
of 68.7 GB, and the 277 weights each bundle carries equal the step's; `convert` then refused both
bundles, because the step had also computed 249 weights of the audio and vision towers and their
two embedding projections, which a bundle of a checkpoint tuned on text does not carry. The GPTQ
column is each checkpoint's refused bundle, verified as it was written: its 277 weights are the GPTQ
step's. Against the rounded bundle on the same 600 rows it is ahead by **+0.0383** ±0.0229 on
Gemma 4 E2B *(resolved; 36 rows only GPTQ right, 13 only rounded)* and **+0.0317** ±0.0219 on
Bolt E2B *(resolved; 32 and 13)*. Since #190 the GPTQ step has no time limit unless `--timeout-s`
is given, a step that does not finish exports nothing for the recipe and ends the run
`could_not_check` (exit 4) rather than rounding in its place, and the step leaves the towers out:
[Gemma 4 E2B](#gemma-4-e2b) under *int4 by GPTQ* is the same command with the towers left out,
its bundle check passed.

**A LoRA file on Bolt E2B.** An attention-only adapter (q, k, v and o; `tune --delivery
adapter`), a base with rank-16 slots exported from the Hub's checkpoint, named without a
revision (its main was `a72c56a6`), at `dynamic_wi8_afp32`
(5,538,120,593 bytes) and in float32 as its twin, and the file `convert litertlm --for-base`
wrote for the int8 base (200 tensors, 21,495,808 bytes). `verify --lora-file` against the
adapter run's merged checkpoint: 0.6550 against 0.6717, a cost of +0.0167 ±0.0179 *(unresolved,
30 discordant)*; the float twin matched to at most 3.97e-06 nats per token on its four rows, and
the file moved the probe by 21.6 nats.

Not measured: merged fp16 and int8 `.litertlm` files, a GPU candidate and a
phone, a LoRA file on E4B (no base with slots is exported for it), and more than one seed. Tool
calls through the runtime are measured in [Nemotron 3.5 Bolt E2B through the runtime's tool path](#nemotron-35-bolt-e2b-through-the-runtimes-tool-path).

## What four bits cost

In the sections before the LiquidAI ones every converted row is eight-bit but three:
the first Gemma 4 table's `dynamic_wi4b32_afp32` row, a block-wise four-bit export of base
weights rather than a tuned checkpoint, the four-bit row of the Gemma 4 beans pictures, and
the float32 bundle of the Gemma 4 audio clips; the 0.18.0 table near the top re-measures
this section's four-bit bundles. The LiquidAI and Nemotron 3.5 Bolt sections
have four-bit columns of their own. This section converts four tuned checkpoints four more
ways: the `gemma-3-270m-it` run of the second family, `Qwen/Qwen3-0.6B` @
`c1899de2`, the `gemma-3-1b-it` run, and the `Qwen2.5-0.5B-Instruct` run above,
each trained the same way — LoRA α32, lr 2e-4, one epoch, bfloat16, over the
same 2,400 banking77 rows. All are
scored on the same 600 held-out rows of split `0c7505b2b6f69ab1`, `--scorer exact-text`, 256-token limit, prompt
mode `runtime_rendered`, litert-lm 0.16.1's CPU backend against each model's own
float twin. Sizes are the `.litertlm` the export wrote.

| Qwen3-0.6B | bytes | exact match | cost of conversion | discordant |
|---|---|---|---|---|
| float twin | — | **0.6983** ±0.0367 | — | — |
| `dynamic_wi4_afp32` | 395,310,000 | *refused at the gate* | — | — |
| `weight_only_wi4_afp32` | 395,621,504 | *refused at the gate* | — | — |
| `dynamic_wi4b32_afp32` | 428,978,304 | 0.6633 ±0.0378 | **+0.0350** ±0.0247 *(resolved)* | 57 of 600 |
| `dynamic_wi4b32_emb8_afp32` | 500,691,888 | 0.6433 ±0.0383 | **+0.0550** ±0.0267 *(resolved)* | 67 of 600 |

| gemma-3-270m-it | bytes | exact match | cost of conversion | discordant |
|---|---|---|---|---|
| float twin | — | **0.6717** ±0.0376 | — | — |
| `dynamic_wi4_afp32` | 237,851,952 | *refused at the gate* | — | — |
| `weight_only_wi4_afp32` | 238,032,400 | *refused at the gate* | — | — |
| `dynamic_wi4b32_afp32` | 252,925,440 | 0.3233 ±0.0374 | **+0.3483** ±0.0503 *(resolved)* | 237 of 600 |
| `dynamic_wi4b32_emb8_afp32` | 332,617,008 | 0.3517 ±0.0382 | **+0.3200** ±0.0482 *(resolved)* | 218 of 600 |

| gemma-3-1b-it | bytes | exact match | cost of conversion | discordant |
|---|---|---|---|---|
| float twin | — | **0.7533** ±0.0345 | — | — |
| `dynamic_wi4_afp32` | 680,203,568 | *refused past the gate* | — | — |
| `weight_only_wi4_afp32` | 680,465,936 | *refused at the gate* | — | — |
| `dynamic_wi4b32_afp32` | 741,578,240 | 0.6650 ±0.0378 | **+0.0883** ±0.0287 *(resolved)* | 77 of 600 |
| `dynamic_wi4b32_emb8_afp32` | 879,990,064 | 0.6650 ±0.0378 | **+0.0883** ±0.0290 *(resolved)* | 79 of 600 |

| Qwen2.5-0.5B-Instruct | bytes | exact match | cost of conversion | discordant |
|---|---|---|---|---|
| float twin | — | **0.7700** ±0.0337 | — | — |
| `dynamic_wi4_afp32` | 332,256,176 | 0.5133 ±0.0400 | **+0.2567** ±0.0436 *(resolved)* | 178 of 600 |
| `weight_only_wi4_afp32` | 332,436,608 | *one generation of 600 never finished* | — | — |
| `dynamic_wi4b32_afp32` | 359,203,968 | 0.6933 ±0.0369 | **+0.0767** ±0.0257 *(resolved)* | 62 of 600 |
| `dynamic_wi4b32_emb8_afp32` | 422,409,136 | 0.6783 ±0.0374 | **+0.0917** ±0.0271 *(resolved)* | 69 of 600 |

The tables and the paragraphs below, down to *On a phone*, are litert-lm
0.16.1's. The same bundles on 0.17.1 are [at the end of this
section](#four-bits-on-litert-lm-0171).

**Channelwise four bits reached a score on one model of four.** On the other
three the harness never got that far. It gates a bundle on five prompts before
spending an hour on 600 — litetune has no gate of its own — and both channelwise
recipes failed that gate on gemma-3-270m and on Qwen3-0.6B: under
`dynamic_wi4_afp32` Qwen3 repeated itself on one of five prompts at a ratio of
0.9937 and gemma leaked `<bos>`; under `weight_only_wi4_afp32` Qwen3 did not
finish one prompt within 300 s, and gemma hit litetune's own 300 s per-prompt
limit on each of the first two, after which the gate's 900 s budget expired. No
manifest was written for that last one, so how many of the five it would have
finished is not known. The rendering check passed on all four
bundles, so neither refusal is a prompt the two sides disagreed about.

**On the 1B the gate opened and the run failed anyway**, which is the same
verdict arrived at one stage later. `dynamic_wi4_afp32` passed its five prompts
and then repeated itself on **65 of 600**, worst ratio 0.9978, so liveness
refused before any score was computed; `weight_only_wi4_afp32` did not finish
one of its five gate prompts within 300 s, as Qwen3's had not. So a five-prompt
gate is a cheap way to catch a bundle that is broken on every row, and no way
to catch one that is broken on one row in ten — a limitation of the harness's
gate, not of `verify`, which is what found it.

**On Qwen2.5-0.5B both channelwise recipes cleared the gate, and one of them
answered.** `dynamic_wi4_afp32` ran all 600 rows: 0.5133 against the float
twin's 0.7700, a cost of **+0.2567** that resolves on 178 discordant rows. That
is the first channelwise figure in this file, and it is a third of the model's
accuracy — the recipe is not rehabilitated by having finally produced a number.
`weight_only_wi4_afp32` got further here than on any earlier model and still
produced nothing: its gate opened, 599 of 600 generations ran, one exceeded the
300 s per-prompt limit, and `verify` returned `failed_harness` and exit 4 rather
than scoring the rows that did finish. On 0.16.1, across four models, the same
two recipes produced a refusal at the gate, a refusal past the gate, a run that
generated 599 of 600 and was refused for the one it did not, and one resolved
cost — which is four ways of learning that what these recipes do is a property
of the checkpoint they are given.

**On 0.16.1, dequantising before compute rescued nothing, on any of the four.**
`weight_only_wi4_afp32` does exactly that, and it is the one recipe in this file
that never produced a score on 0.16.1 (on 0.17.1 it did, on Qwen2.5-0.5B,
below): it failed the gate on gemma-3-270m, Qwen3-0.6B and gemma-3-1b, and on
Qwen2.5-0.5B it cleared the gate and then lost a single generation to the
timeout. `dynamic_wi4_afp32`, which keeps activations in integers, is the one
that eventually answered. So integer activations are not what separates a
working bundle from a broken one here — if anything the evidence runs the other
way, and on three of the four checkpoints neither recipe produced an answer at
all. A five-prompt diagnostic through both int8 and both channelwise bundles of
gemma-3-270m and Qwen3-0.6B — the two block-wise recipes were never in it — says
the same from the other side: at 8 bits both models emit the reference's label
and stop, the terminator scoring at or above −0.001 in log-probability; at 4
bits channelwise, Qwen3 matches one of five labels exactly and on another emits
the right label and then does not stop — its terminator scores −0.64 to −4.17 —
while gemma produces no label at all, scoring the reference answer at −32 to
−107 against −0.03 to −0.47 at 8 bits. Those last figures are the diagnostic's
`score_total` with the terminator token's own log-probability taken off, which
is why they are not the raw totals in `*__diag-int4.json`.

**Blocks of 32 fix the breakage and still cost accuracy.** A scale per 32 weights
instead of one per output channel passes the gate on all four models and scores
all 600 rows. That costs the tuned Qwen3-0.6B 3.50 points of exact match, the
tuned Qwen2.5-0.5B 7.67, the tuned gemma-3-1b 8.83, and the tuned gemma-3-270m
34.83. Every interval clears zero: these are differences this sample settles,
not noise.

**Whatever the 270M's collapse is, it is not a property of Gemma 3.** The 1B is
the same family, the same export rule, the same template and the same run recipe
as the 270M, and four bits cost it 8.83 points where they cost the 270M 34.83.
So the family does not predict the cost, which is the one thing this pair
settles. It does not settle that size does, and the fourth model argues against
it: at 0.49B Qwen2.5 pays 7.67 points where Qwen3 at 0.6B pays 3.50 and
gemma-3-1b at 1.00B pays 8.83, so the four costs do not order by parameter count
in either direction. Only the 270M's 34.83 stands apart, and it is the smallest.
Parameter count, the share of the model that is embeddings, the architecture and
the headroom a higher float score leaves all vary together across these four,
and nothing in this design separates them.

**int8 embeddings do not rescue gemma-3-270m.** gemma holds 168M of its 268M
parameters in embeddings — a 262,144-token vocabulary at a hidden size of 640,
against the `base_parameters` its own tune metrics record — and
`dynamic_wi4b32_afp32` rounds them to four bits with everything else: its
embedder section compresses 640.01 MiB to 90.01 MiB, a ratio of 0.14 computed
from the convert manifest, against the 0.26 the converter prints for the 8-bit
run. litetune's own
`dynamic_wi4b32_emb8_afp32` keeps embeddings at int8 with OCTAV clipping on the
4-bit linear weights, which is the layout Google's quantization guide gives a
decoder. gemma still loses 32.0 points.

On the 1B the two block-wise recipes reach **the same exact match**, 0.6650,
each paired against the float twin and neither against the other, and they reach
it from different rows — 77 discordant against 79 — for 138 MB more on disk. The
1B holds 302M of its 1.00B parameters in embeddings, the same 262,144-token
vocabulary at a hidden size of 1,152, a smaller share of the model than the
270M's. What that buys at four bits is not visible in these two scores.

**What this does not establish.** That either block-wise recipe is better than
the other. Each was paired against its float twin and never against the other,
and the intervals overlap on all four models — with int8 embeddings Qwen3 reads
worse (+0.0550 against +0.0350), Qwen2.5 worse as well (+0.0917 against
+0.0767), gemma-3-270m better (+0.3200 against +0.3483) and gemma-3-1b
identically (+0.0883 either way), all on 0.16.1, and none of those differences
is one this design can settle. Nor does it say anything about models larger than
these four, or about 4-bit weights produced some other way, such as by
quantization-aware training. One run each on 0.16.1; the 0.17.1 run below is not
paired with it.

**On a phone, the backend changes the answer.** The Qwen3-0.6B artifacts above
were run on a Galaxy S24 (`SC-51E`, SM8650, Android 36) through Firebase Test
Lab, 600 rows per cell. The phone scores nothing: it records generations, and the
host scores them with the same `exact-text` scorer and the same paired interval
`verify` uses.

| bundle | backend | exact match | cost against the float reference | discordant |
|---|---|---|---|---|
| `dynamic_wi8_afp32` | CPU | 0.6817 ±0.0373 | **+0.0167** ±0.0146 *(resolved)* | 20 of 600 |
| `dynamic_wi8_afp32` | GPU | 0.6500 ±0.0382 | **+0.0483** ±0.0259 *(resolved)* | 63 of 600 |
| `dynamic_wi4b32_emb8_afp32` | CPU | 0.6333 ±0.0386 | **+0.0650** ±0.0255 *(resolved)* | 61 of 600 |
| `dynamic_wi4b32_emb8_afp32` | GPU | 0.6550 ±0.0380 | **+0.0433** ±0.0249 *(resolved)* | 58 of 600 |

Paired over the same prompts, the GPU backend costs **+0.0317 ±0.0233** against
the CPU one on the 8-bit bundle and **−0.0217 ±0.0142** on the mixed int4 bundle.
Both resolve, and they point in opposite directions: which backend is better
depends on the recipe. The limitation in
[docs/limitations.md](docs/limitations.md#limits-on-the-numbers) — that the GPU and the CPU
do not agree row for row — has a size here.

What the phone run does not establish: the difference between it and the cloud
CPU number for the same file (0.6817 against 0.6917) is two numbers, not a paired
test, because the cloud candidate's per-row generations were never shipped. One
phone model, one run per cell, greedy decoding.

### Four bits on litert-lm 0.17.1

The same sixteen bundles, verified again from 2026-09-28 to 2026-09-29 with
litetune at commit 0744a1e on litert-lm 0.17.1, behind the same five-prompt gate
with its 900 s budget, and otherwise as [The banking77 sections on litert-lm
0.17.1](#the-banking77-sections-on-litert-lm-0171) describes for the eight-bit
pairs. Thirteen of the sixteen wrote a manifest, and each SHA-256 there equals
the one `convert` recorded when 0.1.6, 0.1.7 or 0.1.8 built the bundle; the
three whose gate ran out of time wrote none. Every manifest records the
candidate on `Intel(R) Xeon(R) CPU @ 2.20GHz` with AVX-512 and 12 vCPU, and
every one that reached the reference records it on cuda. The two runs differ in runtime, transport and possibly CPU,
so a difference between them is not attributed to the runtime. The transport
matters here in one more way: on 0.16.1 litetune cut each prompt at 300 s, and
since #50 a split shares 300 s per prompt, so one slow prompt no longer refuses
a run by itself; it can still use up the rest of the split's budget.

| | 0.16.1 | 0.17.1: exact match | 0.17.1: cost of conversion |
|---|---|---|---|
| Qwen3-0.6B, `dynamic_wi4_afp32` | refused at the gate | *refused at the gate*: repeated itself on 2 of 5 | — |
| Qwen3-0.6B, `weight_only_wi4_afp32` | refused at the gate | *refused at the gate*: five prompts not done in 900 s | — |
| Qwen3-0.6B, `dynamic_wi4b32_afp32` | **+0.0350** (57) | 0.6700 ±0.0376 | **+0.0283** ±0.0242 *(resolved, 55 discordant)* |
| Qwen3-0.6B, `dynamic_wi4b32_emb8_afp32` | **+0.0550** (67) | 0.6483 ±0.0382 | **+0.0500** ±0.0244 *(resolved, 56 discordant)* |
| gemma-3-270m, `dynamic_wi4_afp32` | refused at the gate | *refused at the gate*: repeated itself on 5 of 5 | — |
| gemma-3-270m, `weight_only_wi4_afp32` | refused at the gate | *refused at the gate*: five prompts not done in 900 s | — |
| gemma-3-270m, `dynamic_wi4b32_afp32` | **+0.3483** (237) | 0.3067 ±0.0369 | **+0.3650** ±0.0518 *(resolved, 251 discordant)* |
| gemma-3-270m, `dynamic_wi4b32_emb8_afp32` | **+0.3200** (218) | 0.2650 ±0.0353 | **+0.4067** ±0.0529 *(resolved, 262 discordant)* |
| gemma-3-1b, `dynamic_wi4_afp32` | refused past the gate | *refused past the gate*: repeated itself on 65 of 600 | — |
| gemma-3-1b, `weight_only_wi4_afp32` | refused at the gate | *refused at the gate*: five prompts not done in 900 s | — |
| gemma-3-1b, `dynamic_wi4b32_afp32` | **+0.0883** (77) | 0.6700 ±0.0376 | **+0.0833** ±0.0296 *(resolved, 82 discordant)* |
| gemma-3-1b, `dynamic_wi4b32_emb8_afp32` | **+0.0883** (79) | 0.6750 ±0.0375 | **+0.0783** ±0.0283 *(resolved, 75 discordant)* |
| Qwen2.5-0.5B, `dynamic_wi4_afp32` | **+0.2567** (178) | 0.5017 ±0.0400 | **+0.2683** ±0.0451 *(resolved, 191 discordant)* |
| Qwen2.5-0.5B, `weight_only_wi4_afp32` | one generation never finished | 0.5200 ±0.0400 | **+0.2500** ±0.0431 *(resolved, 174 discordant)* |
| Qwen2.5-0.5B, `dynamic_wi4b32_afp32` | **+0.0767** (62) | 0.6933 ±0.0369 | **+0.0767** ±0.0253 *(resolved, 60 discordant)* |
| Qwen2.5-0.5B, `dynamic_wi4b32_emb8_afp32` | **+0.0917** (69) | 0.6867 ±0.0371 | **+0.0833** ±0.0257 *(resolved, 62 discordant)* |

The 0.16.1 column is each cost with its discordant rows, from the tables above;
every one of them resolved. The float references are the same to four places as
there.

Every block-wise cost resolves again, and every recipe that refused on 0.16.1
refuses again but one: **`weight_only_wi4_afp32` on Qwen2.5-0.5B finished all
600 generations and costs +0.2500**, a third of the model's accuracy, beside
`dynamic_wi4_afp32`'s +0.2683, each paired against the float twin and not
against the other. On 0.16.1 it was refused because one prompt exceeded the 300
s per-prompt limit, which the 0.17.1 transport no longer enforces per prompt,
only across the split, so this is not the runtime finishing what 0.16.1 could
not; whether any of the 600 took longer than 300 s is not recorded.

The refusals otherwise read as follows. Qwen3's and gemma-3-1b's
`weight_only_wi4_afp32` gates, which on 0.16.1 ran four of five prompts and cut
one at 300 s, wrote nothing within the gate's 900 s budget, as gemma-3-270m's
did in both runs. gemma-3-270m's `dynamic_wi4_afp32` was refused for repetition
on all five gate prompts, worst ratio 0.9945, where on 0.16.1 it was refused for
a leaked `<bos>`; liveness stops at the first check that fails and the leak
check runs first, so whether it also repeated on 0.16.1 is not known. Qwen3's
repeated itself on two of five, worst 0.9829, against one on 0.16.1, and
gemma-3-1b's on 65 of 600 in both runs.

On gemma-3-270m the two block-wise costs reversed order: with int8 embeddings
+0.3200 against +0.3483 on 0.16.1, and +0.4067 against +0.3650 here. Within
each run both were paired against the float twin and never against each other,
so neither run orders them, and which recipe costs the 270M less is not
established. The int8-embeddings bundle scored 0.2650 here against 0.3517 on
0.16.1, 52 rows fewer against an unchanged float score; the rows were not kept,
so that is not a paired test, and it is not attributed.

## int4 by GPTQ

Every four-bit row above is round-to-nearest but the GPTQ columns of *More LiquidAI
checkpoints* and of the Nemotron 3.5 Bolt section: each weight rounded to the nearest of
sixteen levels in its block of 32, which is what the toolchain's recipes do and what
`convert litertlm` did up to 0.11.2. From the release after 0.11.2 `convert litertlm`
computes `int4`'s integers with GPTQ instead ([Recipes](docs/formats.md#int4-by-gptq)).
This section measures the two side by side on five models, on 2026-12-12 and 2026-12-13,
and then on Gemma 4 E2B tuned on text and on pictures, on 2026-12-14 and 2026-12-15.

Each model was tuned here with litetune, LoRA r16/α32, lr 2e-4, one epoch, float32,
256-token limit, on 2,400 banking77 rows, and scored on the same 600 held-out rows
(split `fb6afdbca3767b64`), `--scorer exact-text`, on LiteRT-LM 0.20.0's CPU backend,
against its float twin. The Qwen and LFM2.5 checkpoints are the Hub's revisions of
2026-12-12 (`tune` recorded none); the Gemma ones come from a local Hub cache.
Round-to-nearest is `convert litertlm --recipe int4` of litetune main 054ed74. GPTQ is the
same command of the branch at 37d4d52, with no other flag: it calibrated on the training
split `tune` recorded, rendered as `tune` rendered it. Both ran on one 64-vCPU Intel Xeon
@ 2.80GHz machine; which conversions shared it is said with their timings below.

| model | float twin | int4 rounded: exact match | cost of conversion | int4 GPTQ: exact match | cost of conversion | GPTQ against rounded, same rows | bytes, both |
|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | 0.6433 ±0.0383 | 0.1733 ±0.0303 | **+0.4700** ±0.0554 *(resolved, 288 discordant)* | 0.6217 ±0.0388 | +0.0217 ±0.0259 *(63 discordant)* | **+0.4483** ±0.0555 *(resolved; 279 rows only GPTQ right, 10 only rounded)* | 332,617,008 |
| gemma-3-1b-it | 0.7567 ±0.0343 | 0.6900 ±0.0370 | **+0.0667** ±0.0265 *(resolved, 66)* | 0.7483 ±0.0347 | +0.0083 ±0.0157 *(23)* | **+0.0583** ±0.0279 *(resolved; 54 and 19)* | 879,990,064 |
| Qwen3-0.6B | 0.7133 ±0.0362 | 0.6817 ±0.0373 | **+0.0317** ±0.0242 *(resolved, 55)* | 0.7117 ±0.0362 | +0.0017 ±0.0135 *(17)* | **+0.0300** ±0.0249 *(resolved; 38 and 20)* | 500,691,888 |
| Qwen2.5-0.5B-Instruct | 0.7750 ±0.0334 | 0.6967 ±0.0368 | **+0.0783** ±0.0267 *(resolved, 67)* | 0.7617 ±0.0341 | +0.0133 ±0.0153 *(22)* | **+0.0650** ±0.0255 *(resolved; 50 and 11)* | 422,491,056 |
| LFM2.5-350M | 0.7467 ±0.0348 | 0.7183 ±0.0360 | **+0.0283** ±0.0219 *(resolved, 45)* | 0.7433 ±0.0350 | +0.0033 ±0.0146 *(20)* | **+0.0250** ±0.0229 *(resolved; 32 and 17)* | 270,831,536 |

Costs without *resolved* are within their interval of zero. Each cost is litetune's
paired one against the float twin; the column "GPTQ against rounded" pairs the two
bundles on the same rows with the same arithmetic (`metrics.paired_difference`), from
the rows `verify --dump-rows` wrote. On every model the two files are the same size:
GPTQ changes the integers, not the layout. No GPTQ cost resolves; every rounded one does.

An earlier build of the same branch (3927f5a) measured the same five checkpoints before
two changes to how GPTQ is fed: its calibration rows were rendered by a copy of the chat
template call rather than by training's own code (no terminator, prompt and answer
tokenized together), and within a layer every weight's input was measured before any was
quantised. Its GPTQ costs, against the final build's on the same rows:

| model | GPTQ cost, 3927f5a | GPTQ cost, 37d4d52 | 37d4d52 against 3927f5a, same rows |
|---|---|---|---|
| gemma-3-270m-it | +0.0217 ±0.0242 | +0.0217 ±0.0259 | +0.0000 ±0.0253 *(30 rows each way)* |
| gemma-3-1b-it | **+0.0283** ±0.0170 *(resolved)* | +0.0083 ±0.0157 | **+0.0200** ±0.0179 *(resolved; 21 and 9)* |
| Qwen3-0.6B | +0.0050 ±0.0163 | +0.0017 ±0.0135 | +0.0033 ±0.0146 *(11 and 9)* |
| Qwen2.5-0.5B-Instruct | **+0.0167** ±0.0139 *(resolved)* | +0.0133 ±0.0153 | +0.0033 ±0.0160 *(13 and 11)* |
| LFM2.5-350M | +0.0100 ±0.0167 | +0.0033 ±0.0146 | +0.0067 ±0.0160 *(14 and 10)* |

Only gemma-3-1b-it's difference between the two builds resolves; which of the two changes
it comes from is not separated.

What the records also show:

- **The shipped integers are GPTQ's.** On every model `convert` read every fully
  connected weight back out of the `.litertlm` and found them to be the GPTQ step's, one
  to one and value for value, none missing: 127 on gemma-3-270m-it, 183 on gemma-3-1b-it,
  197 on Qwen3-0.6B, 169 on Qwen2.5-0.5B-Instruct, 93 on LFM2.5-350M
  (`exports[].int4.bundle_check`). To make that hold, the GPTQ step moves one level in
  blocks the quantizer's readback would otherwise read with a different scale: 7,461
  blocks on gemma-3-270m-it, almost all of them in the 262,144-row output projection, 26
  on gemma-3-1b-it, 13 on Qwen3-0.6B, 165 on Qwen2.5-0.5B-Instruct, 158 on LFM2.5-350M
  (`exports[].int4.repaired_blocks`).
- **No layer fell back.** Every fully connected weight of the five was computed by GPTQ
  (`layers_rounded` empty), the output projection included, untied from the embedding
  table on all five, which tie them.
- **On the GPU.** The gemma-3-270m-it GPTQ bundle of 37d4d52 (sha256 `f03a2adf…`) on an
  NVIDIA Tesla T4 through Vulkan (`verify --backend gpu`, LiteRT-LM 0.20.0, the adapter and
  the process on the GPU observed): 0.6233 ±0.0388 against 0.6433, +0.0200 ±0.0240, not
  resolved, 54 discordant, agreement 0.8517. The rounded bundle was not run on the GPU.

What the GPTQ step cost, from its own record (`exports[].int4.seconds`,
`peak_rss_bytes`) and from GNU time around the whole `convert`, each model alone on the
machine:

| model | GPTQ step | its peak memory | the whole convert, rounded | the whole convert, GPTQ |
|---|---|---|---|---|
| gemma-3-270m-it | 236 s | 8.5 GB | 308 s, 6.8 GB | 366 s, 9.0 GB |
| gemma-3-1b-it | 749 s | 17.7 GB | 343 s, 15.4 GB | 1,020 s, 20.8 GB |
| Qwen3-0.6B | 418 s | 10.6 GB | 351 s, 11.4 GB | 610 s, 12.5 GB |
| Qwen2.5-0.5B-Instruct | 348 s | 9.1 GB | 186 s, 8.1 GB | 493 s, 9.3 GB |
| LFM2.5-350M | 247 s | 6.3 GB | 143 s, 8.3 GB | 366 s, 8.7 GB |

The rounded converts ran on 2026-12-12, the two Qwen ones at the same time as each other
and the other three alone; the GPTQ ones on 2026-12-13, each alone.

#### Gemma 4 E2B

`google/gemma-4-E2B-it` fine-tuned on the same 3,000 banking77 rows (2,400 train / 600
held out), converted with `convert litertlm --recipe int4` and nothing else, on 2026-12-14.
The GPTQ step ran on a 64-vCPU machine (nothing else running) in 2,310 s at
68.6 GB peak memory; the whole convert took 49 min. It put 276 decoder weights and the
untied output projection on the grid by GPTQ and left out the 249 fully connected weights
of the audio and vision towers, which the text bundle does not hold; the bundle check found
the bundle's 277 int4 weights to be the 277 GPTQ wrote. The rounded bundle is the same
command run by an earlier build, whose GPTQ step ran out of its 1,800 s on a 24-vCPU
machine and which rounded in its place, as no build since #190 does.

| | float reference | int4 | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|
| rounded to nearest | 0.7700 | 0.7117 | +0.0583 ±0.0255, resolved, 61 of 600 discordant | 0.8600 |
| GPTQ | 0.7700 | 0.7500 | +0.0200 ±0.0160, resolved, 24 of 600 discordant | 0.9417 |

The two verifies ran the reference on different machines (the rounded one on an A100, the
GPTQ one on the 64-vCPU CPU); both references scored 0.7700. Both bundles are
2,840,467,600 bytes.

The same model fine-tuned on pictures (the second beans split of "Two more seeds, int4, and
the GPU": 865 rows to tune on, 300 held out; `tune --seed 1`, two epochs, on an A100), converted with
`convert litertlm --recipe int4` and nothing else, on 2026-12-15, and verified against the
tuned float checkpoint on the 300 held-out pictures, exact text, the bundle on the CPU. The
rounded bundle is an earlier build's, which rounded a checkpoint trained on pictures; the
GPTQ one calibrated the language model on the text of the 256 rows it drew (the prompt and
the label, without the picture), took 1,928 s at 68.4 GB on the 64-vCPU machine, left out the
249 tower weights, and its check found the bundle's 277 int4 weights to be the 277 GPTQ wrote
and no int4 weight in the vision encoder's section, whose fully connected weights are int8.

| | float reference | int4 | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|
| rounded to nearest | 0.9600 | 0.9033 | +0.0567 ±0.0313, resolved, 23 of 300 discordant | 0.9200 |
| GPTQ | 0.9600 | 0.9467 | +0.0133 ±0.0185, unresolved, 8 of 300 discordant | 0.9733 |

Both bundles are 3,013,053,776 bytes.

LFM2.5-VL-450M, SmolVLM2-500M and InternVL3-1B calibrate with their pictures: GPTQ gives
their language model the training rows it draws, each with its picture, spliced in by the checkpoint's own
vision tower and projector, where Gemma 4 E2B's calibration read the text alone before 0.13.3. Their int4,
and the int4-tuned of LFM2.5-VL-450M and InternVL3-1B, are measured in
[Three picture models](#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b).

### Limitations carried by these numbers

- One tuning run per model, one draw of calibration rows, one task. The calibration rows
  are the task's own training rows (never the held-out ones); a checkpoint converted
  with rows from another distribution is not measured.
- The rounded and GPTQ bundles share the float twin and the rows, so their paired
  difference is the comparison; the earlier rounded rows of this file used other
  checkpoints and other runtimes, and are not this run's baseline.
- CPU numbers of the five models on one machine type, the GPU number on one GPU for one
  model. Gemma 4 E2B's rounded text bundle was verified on another machine, a 24-vCPU Xeon @
  2.20GHz, with its reference on an A100 (*NVIDIA Nemotron 3.5 Bolt E2B and E4B*).
- Three more families were converted, not verified, by the earlier builds (3927f5a, and
  df9246a for Qwen3.5): the base checkpoints of FunctionGemma 270M, Qwen3.5-0.8B and
  MiniCPM5-1B from the Hub, with `--calibration-data` the gemma-3-270m-it run's training
  split. GPTQ computed every fully connected weight of each (127, 187 and 169),
  MiniCPM5-1B's untied output projection included, and the bundle check of those builds
  passed on each. The final build has not converted them, and Qwen 3.5's block-32 int4,
  which LiteRT-LM 0.20.0 did not open, is in *Qwen 3.5 int4 blocks stored with a scale of 0*.

## int4-tuned on language models

`--recipe int4-tuned` starts from GPTQ's integers and, on a GPU, trains what is not an
integer -- a gain on every block's scale, the norms' weights, the biases where a layer has
them -- toward its float checkpoint's answers
([Recipes](docs/formats.md#int4-tuned-gptqs-int4-tuned-on-a-gpu)). This section pairs it with
`int4` on the same checkpoints and rows, measured on 2026-12-23 and 2026-12-24.

Each checkpoint is scored with `--scorer exact-text` against its float checkpoint: the
banking77 fine-tunes on 600 held-out rows, Qwen3.5-0.8B's on 300, the beans checkpoint on 300
held-out pictures. As a `.litertlm`, `int4` and `int4-tuned` of one checkpoint come
from one GPTQ run, and the pair differs by the tuning alone. As an ONNX folder, `int4` is the
builder's k_quant and only `int4-tuned` is GPTQ's, so there the pair measures GPTQ and the
tuning together.
"Tuned against int4" pairs the two files on the same rows (`metrics.paired_difference` on the
rows `verify --dump-rows` wrote). "Held-back KL" is the tuning's own record: the KL to the
float model on the 96 rows it held back, at the start and at the step it kept; the same rows
chose that step.

### As a `.litertlm`

The Gemma 4 and Bolt checkpoints of *NVIDIA Nemotron 3.5 Bolt E2B and E4B*. GPTQ, the exports
and the verifies ran on 64-vCPU Intel Xeon machines; the tuning ran on an NVIDIA A100 40GB. The
verifies ran on LiteRT-LM 0.21.0's CPU backend.

| model | float | int4 | cost | int4-tuned | cost | tuned against int4 | held-back KL |
|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | 0.7700 | 0.7467 | **+0.0233** ±0.0131 *(resolved, 16 discordant)* | 0.7717 | −0.0017 ±0.0142 *(19)* | **+0.0250** ±0.0150 *(resolved, 21)* | 0.1099 → 0.0240 |
| Nemotron 3.5 Bolt E2B | 0.7900 | 0.7800 | +0.0100 ±0.0185 *(32)* | 0.7967 | −0.0067 ±0.0113 *(12)* | +0.0167 ±0.0179 *(30)* | 0.1559 → 0.0223 |
| Gemma 4 E4B | 0.8050 | 0.8000 | +0.0050 ±0.0127 *(15)* | 0.8017 | +0.0033 ±0.0113 *(12)* | +0.0017 ±0.0127 *(15)* | 0.0878 → 0.0202 |
| Nemotron 3.5 Bolt E4B | 0.8233 | 0.8167 | +0.0067 ±0.0122 *(14)* | 0.8133 | +0.0100 ±0.0103 *(10)* | −0.0033 ±0.0122 *(14)* | 0.1167 → 0.0192 |

Gemma 4 E2B tuned on pictures (the seed-1 checkpoint of
[Gemma 4 E2B tuned on pictures: beans](#gemma-4-e2b-tuned-on-pictures-beans), whose int4 by
GPTQ is under [int4 by GPTQ](#int4-by-gptq); 300 held-out pictures). Its GPTQ calibrated on the
text of its rows, and the tuning fit on the same text, without the pictures. Its int4 is a
GPTQ build of its own, 3,012,972,288 bytes against the 3,013,053,776 of the one under *int4 by
GPTQ*: both score 0.9467, here with 6 rows discordant, there with 8. From 0.13.3
its GPTQ calibrates on the pictures
([Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips](#gemma-4-and-nemotron-35-bolt-tuned-on-pictures-and-audio-clips)):

| model | float | int4 | cost | int4-tuned | cost | tuned against int4 | held-back KL |
|---|---|---|---|---|---|---|---|
| Gemma 4 E2B, beans | 0.9600 | 0.9467 | +0.0133 ±0.0160 *(6)* | 0.9500 | +0.0100 ±0.0173 *(7)* | +0.0033 ±0.0146 *(5)* | 0.1039 → 0.0108 |

Tuning helped where int4 cost something: on Gemma 4 E2B int4's cost resolved and
int4-tuned's did not, and the tuned file beat int4 on the same rows. Where int4 already cost
nothing that resolves (both Bolt checkpoints, Gemma 4 E4B, the beans checkpoint), neither did
int4-tuned, and tuning gained nothing that resolves against int4.

LFM2.5-VL-450M and InternVL3-1B are tuned on their rows with the pictures, spliced in by the
checkpoint's own vision tower and projector; their `int4-tuned`, as a `.litertlm` and, for
LFM2.5-VL-450M, as an ONNX `cpu-int4-tuned` folder, is measured in
[Three picture models](#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b).

The int4-tuned bundles are 2,840,501,168 bytes on the E2B checkpoints, 4,588,493,744 on the E4B
ones and 3,013,005,056 on the beans one, against int4's 2,840,468,400, 4,588,444,592 and
3,012,972,288; where the 32,768 and 49,152 bytes come from was not looked into.
Each bundle check found the bundle's int4 weights to be the ones the tuning wrote: 277 on the
E2B checkpoints and 344 on E4B. The tuning trained every such weight's block scales and 227
norms on E2B, 278 on E4B, in 400 steps. The step kept was 360 on Gemma 4 E2B and the beans
checkpoint and 400 on the others. The tuning step took 38 min on each E2B checkpoint and 54 to
55 min on each E4B one, on the A100.

Qwen2.5-0.5B-Instruct tuned on banking77 (the checkpoint of the ONNX table below, its 600 rows):
both bundles were built by one `convert litertlm --recipe int4 --recipe int4-tuned` on a Mac
(the tuning on its GPU through MPS) and verified on the Xeon machines above.

| model | float | int4 | cost | int4-tuned | cost | tuned against int4 | held-back KL |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.7633 | 0.7533 | +0.0100 ±0.0153 *(22)* | 0.7550 | +0.0083 ±0.0108 *(11)* | +0.0017 ±0.0127 *(15)* | 0.2259 → 0.0257 |

Its bundle check found its 169 int4 weights to be the ones the tuning wrote. The tuning also
trained 49 norms and 72 biases; the step kept was 400.

Qwen3.5-0.8B tuned on banking77 (the checkpoint of
[Qwen 3.5 as ONNX folders](#qwen-35-as-onnx-folders), its 300 held-out rows). One `convert
litertlm --recipe int4 --recipe int4-tuned` ran on a Mac (Apple M5 Pro, the tuning on its GPU
through MPS), and both bundles were verified there on LiteRT-LM 0.21.0's CPU backend, at one
thread, as `verify` runs it on that processor:

| model | float | int4 | cost | int4-tuned | cost | tuned against int4 | held-back KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0.8300 | 0.8133 | +0.0167 ±0.0196 *(9)* | 0.8100 | **+0.0200** ±0.0160 *(resolved, 6)* | −0.0033 ±0.0173 *(7)* | 0.0594 → 0.0120 |

Both bundles are 577,802,368 bytes. The bundle check found its 187 int4 weights to be the ones
the tuning wrote. The tuning also trained 61 norms; the step kept was 400.

### As an ONNX folder

`convert onnx` built neither Gemma 4 nor Bolt before 0.13.3, so its int4-tuned was measured on
gemma-3-270m-it, Qwen2.5-0.5B-Instruct and Qwen3.5-0.8B. The first two were tuned again here
on the same rows as *ONNX folders per execution provider* (LoRA, one epoch, float32). One
`convert onnx --recipe int4 --recipe int4-tuned` each ran on a Mac (Apple M-series, the tuning
on its GPU through MPS), and the `cpu-*` folders were verified there on onnxruntime's CPU
provider. Qwen3.5-0.8B is the checkpoint of
[Qwen 3.5 as ONNX folders](#qwen-35-as-onnx-folders): its `int4` row is that section's
`cpu-int4` folder on the same 300 rows, and its `int4-tuned` was built by `convert onnx
--recipe int4-tuned` on an Apple M5 Pro. Here `int4` is the builder's k_quant graph.

| model | float | int4 | cost | int4-tuned | cost | tuned against int4 | held-back KL |
|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | 0.6683 | 0.5867 | **+0.0817** ±0.0325 *(resolved, 99)* | 0.6667 | +0.0017 ±0.0150 *(21)* | **+0.0800** ±0.0330 *(resolved, 102)* | 0.0773 → 0.0167 |
| Qwen2.5-0.5B-Instruct | 0.7633 | 0.7350 | **+0.0283** ±0.0193 *(resolved, 35)* | 0.7683 | −0.0050 ±0.0098 *(9)* | **+0.0333** ±0.0185 *(resolved, 32)* | 0.0164 → 0.0059 |
| Qwen3.5-0.8B | 0.8300 | 0.8200 | +0.0100 ±0.0236 *(13)* | 0.8200 | +0.0100 ±0.0146 *(5)* | +0.0000 ±0.0226 *(12)* | 0.0645 → 0.0041 |

The tuned values were written into 72 of 72 4-bit nodes on gemma-3-270m-it (126 weights, 109
norms, no biases), 96 of 96 on Qwen2.5-0.5B-Instruct (168 weights, 49 norms, 72 biases) and 114
of 114 on Qwen3.5-0.8B (150 weights, 61 norms, no biases), and read back exactly. The builder
keeps Qwen 3.5's linear-attention gates (`in_proj_a`, `in_proj_b`) in float, so they were left
out of GPTQ and the tuning there, where the `.litertlm` above holds them at int4. Only the
`cpu-*` folders were verified; the tuning modelled the CPU provider's int8 inputs, which the
CUDA and WebGPU folders do not compute. The two folders
of gemma-3-270m-it and of Qwen2.5-0.5B-Instruct hold a `model.onnx` and a `model.onnx.data` of
the same sizes (325,554,688 and 395,313,152 bytes of weights). Qwen3.5-0.8B's two, built a day
apart, hold 684,322,048 and 684,310,528 bytes of weights; where the difference comes from was
not looked into.

### Limitations carried by these numbers

- One tuning run of each checkpoint in each format (ten on eight checkpoints), one draw of rows, one task. The tuning's rows are the
  task's training rows, never the held-out ones.
- The `.litertlm` numbers come from LiteRT-LM's CPU backend on Intel Xeon machines, and
  Qwen3.5-0.8B's on an Apple M5 Pro; the ONNX ones from onnxruntime's CPU provider on Apple
  M-series Macs, whose MatMulNBits kernels are Arm's. These are the arithmetic the tuning
  models.

## int4 embeddings

`int4` used to keep the embedding table at int8 (`dynamic_wi4b32_emb8_afp32`); from the release
after 0.11.2 it is int4 in blocks of 32 everywhere, the table too (`dynamic_wi4b32_afp32`), with
GPTQ's integers for the fully connected weights as in [int4 by GPTQ](#int4-by-gptq). The
embedding stays a section of its own, so a tied output projection keeps its own GPTQ'd copy and
the table in the embedder is rounded to nearest. Measured on 2026-12-13, five models, two tasks.

banking77: the five checkpoints of [int4 by GPTQ](#int4-by-gptq), the same split, and that
section's GPTQ bundles as "int8 table" (built by the build that section names; the weights its
`int4` computes are this release's). emotion (dair-ai/emotion, 3,000 rows, seed 0, 600 held out):
each model tuned here by the same command with two epochs, its "int8 table" bundle built by
`convert litertlm --recipe int4` of main df7a372. The "int4 table" bundles were built by an
earlier build of this change with `--recipe dynamic_wi4b32_afp32 --externalize-embedder`, which
is what `--recipe int4` now does. `verify --scorer exact-text`, LiteRT-LM 0.20.0 CPU backend, a
64-vCPU Intel Xeon @ 2.80GHz (one machine per task), each against its float twin. "Against int8 table" pairs
the two bundles on the same rows (`metrics.paired_difference`; rows only the int8-table bundle
got right / only the int4-table one).

| model | task | float twin | int8 table: cost | int4 table: cost | int4 table against int8 table | bytes, int8 table | bytes, int4 table |
|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | banking77 | 0.6433 | +0.0217 ±0.0259 | +0.0183 ±0.0259 | -0.0033 ±0.0240 *(26 and 28)* | 332,617,008 | 252,925,440 |
| gemma-3-270m-it | emotion | 0.9150 | +0.0050 ±0.0098 | +0.0117 ±0.0142 | +0.0067 ±0.0122 *(9 and 5)* | 332,617,008 | 252,925,440 |
| gemma-3-1b-it | banking77 | 0.7567 | +0.0083 ±0.0157 | +0.0033 ±0.0160 | -0.0050 ±0.0150 *(9 and 12)* | 879,990,064 | 741,578,240 |
| gemma-3-1b-it | emotion | 0.8717 | +0.0117 ±0.0127 | **+0.0150 ±0.0135** *(resolved)* | +0.0033 ±0.0103 *(6 and 4)* | 879,990,064 | 741,578,240 |
| Qwen3-0.6B | banking77 | 0.7133 | +0.0017 ±0.0135 | +0.0000 ±0.0113 | -0.0017 ±0.0086 *(3 and 4)* | 500,691,888 | 428,978,304 |
| Qwen3-0.6B | emotion | 0.9083 | -0.0017 ±0.0098 | -0.0050 ±0.0108 | -0.0033 ±0.0092 *(3 and 5)* | 500,691,888 | 428,978,304 |
| Qwen2.5-0.5B-Instruct | banking77 | 0.7750 | +0.0133 ±0.0153 | **+0.0233 ±0.0160** *(resolved)* | +0.0100 ±0.0153 *(14 and 8)* | 422,491,056 | 359,285,888 |
| Qwen2.5-0.5B-Instruct | emotion | 0.8800 | +0.0033 ±0.0092 | -0.0017 ±0.0108 | -0.0050 ±0.0098 *(3 and 6)* | 422,491,056 | 359,285,888 |
| LFM2.5-350M | banking77 | 0.7467 | +0.0033 ±0.0146 | +0.0033 ±0.0139 | +0.0000 ±0.0092 *(4 and 4)* | 270,831,536 | 239,898,752 |
| LFM2.5-350M | emotion | 0.9100 | +0.0017 ±0.0086 | +0.0000 ±0.0103 | -0.0017 ±0.0073 *(2 and 3)* | 270,831,536 | 239,898,752 |

Costs without *resolved* are within their interval of zero. On the CPU no difference between
the two resolves. Two costs against the float twin do resolve with the int4 table where the int8
table's do not: Qwen2.5-0.5B-Instruct on banking77, **+0.0233** ±0.0160 against +0.0133 ±0.0153,
the two bundles differing by +0.0100 ±0.0153 on the same rows; gemma-3-1b-it on emotion,
**+0.0150** ±0.0135 against +0.0117 ±0.0127, differing by +0.0033 ±0.0103. Neither difference
resolves, so the int4 table cannot be said to cost more there, nor ruled out.

On the same banking77 bundles, the gemma-3-270m-it pair elsewhere:

- **On a GPU.** NVIDIA Tesla T4, Vulkan, `verify --backend gpu`, the adapter and the process on
  the GPU observed: int8 table 0.6233, +0.0200 ±0.0240; int4 table 0.6517, −0.0083 ±0.0238; the
  int4 table ahead on the same rows by **0.0283** ±0.0204 *(resolved; 11 and 28)*;
  prefill 3,093 and 3,088 tokens/s, decode 146.4 and 145.1 (128 tokens each, median of three
  fresh processes).
- **On a phone.** Galaxy S25 Ultra (SM8750), through flutter_edge_ai (flutter_edge_ai_litertlm
  1.24.0), one chat per row, top-k 1: CPU 375 and 378 of 600 right, −0.0050 ±0.0219 (unresolved);
  GPU 374 and 391, **−0.0283** ±0.0204 (resolved, the int4 table ahead; 11 rows only the int8
  table got right, 28 only the int4 one); median per row 414 and 436 ms on the CPU, 689 and 672 on
  the GPU; peak RSS 1,067 and 1,056 MiB on the CPU.
- **Speed and memory on the CPU.** On the Xeon, 4 threads, 128 tokens of prefill and of decode,
  median of three fresh processes, every model: load, prefill and decode within 4% of each other
  for the two, peak RSS 4 to 12 MiB lower with the int4 table.

## int4 with an int8 table and head

`int4` is `dynamic_wi4b32_emb8_afp32` again from the release after 0.13.3: every fully connected
weight int4 in blocks of 32 by GPTQ, the embedding table and the output projection int8 per
channel, a base model calibrated on general text ([int4 by GPTQ](docs/formats.md#int4-by-gptq)).
LiquidAI/LFM2.5-350M as released, every file built and measured on one Linux host (4 vCPU Intel
Xeon @ 2.00GHz, a Tesla T4 for the tuning), 2027-01-01, LiteRT-LM 0.21.0 and onnxruntime on the
CPU. Emotion: 1,000 rows of `dair-ai/emotion`, `verify --scorer exact-text`, the share of rows a
file answers as the float model in Transformers does, the answers compared as `verify`'s rows
file compares them (`same_answer`), with its 95% interval; the float model answers `surprise` to
918 of the 1,000. Text: the second half of each of 300 wikitext-2-raw test paragraphs given the
first, nats per token against fp32 (6.4884). ARC-Easy: the first 500 test questions
(`allenai/ai2_arc`), the answer of highest log-likelihood per byte, against fp32 (57.2%); both
with their paired 95% interval.

| file | emotion: answered as the float model | text NLL, file − fp32 | ARC-Easy | file − fp32 |
|---|---|---|---|---|
| `.litertlm` int8 | 96.3% [94.9, 97.3] | **+0.0827** [+0.0675, +0.0980] | 56.2% | -1.0 [-2.8, +0.8] |
| `.litertlm` int4 | 93.5% [91.8, 94.9] | **+0.2337** [+0.1949, +0.2725] | 57.2% | +0.0 [-2.9, +2.9] |
| `.litertlm` int4-tuned | 92.6% [90.8, 94.1] | +0.0213 [-0.0114, +0.0540] | 59.2% | +2.0 [-0.9, +4.9] |
| ONNX `cpu-int4` | 90.3% [88.3, 92.0] | | | |
| ONNX `cpu-int4-tuned` | 93.8% [92.1, 95.1] | | | |

int8 answered as the float model on 96.3% of emotion rows and int4 on 93.5%, -2.8 points
[-4.44, -1.30] on the same rows, and int4-tuned on 92.6%, -0.9 points [-1.86, -0.10] from int4. Tuning took the text NLL from +0.234 to a cost that
does not resolve, and no file's ARC-Easy difference resolves.

## One table for the embedding and the head

All five models tie their output projection to the embedding table. With
`--externalize_embedder`, litetune's default, the table is stored twice: once in the embedder
section, once as the projection. Without it the language model holds one table that the lookup and
the projection both read, which is how Google's own gemma3-270m-it int8 and FunctionGemma 270M
bundles are built. Measured on the banking77 bundles above, 2026-12-13:

| model | int8, section | int8, one table | one table against section, same rows | fp32, section | fp32, one table |
|---|---|---|---|---|---|
| gemma-3-270m-it | +0.0050 ±0.0170, 455,759,152 B | +0.0050 ±0.0170, 284,692,656 B | +0.0000 ±0.0050 *(0 and 0)* | 1,750,881,556 B | +0.0000 ±0.0050, 1,079,640,568 B |
| gemma-3-1b-it | +0.0050 ±0.0170, 1,331,074,352 B | +0.0050 ±0.0170, 1,025,723,184 B | +0.0000 ±0.0050 *(0 and 0)* | 5,216,081,172 B | +0.0000 ±0.0050, 4,007,905,808 B |
| Qwen3-0.6B | -0.0050 ±0.0098, 771,093,424 B | -0.0050 ±0.0098, 613,477,520 B | +0.0000 ±0.0050 *(0 and 0)* | 3,012,218,756 B | +0.0000 ±0.0050, 2,389,680,208 B |
| Qwen2.5-0.5B-Instruct | +0.0017 ±0.0127, 647,394,224 B | +0.0017 ±0.0127, 509,294,608 B | +0.0000 ±0.0050 *(0 and 0)* | 2,525,089,668 B | +0.0000 ±0.0050, 1,980,401,008 B |
| LFM2.5-350M | +0.0000 ±0.0113, 431,804,336 B | +0.0000 ±0.0113, 363,825,584 B | +0.0000 ±0.0050 *(0 and 0)* | 1,688,784,772 B | +0.0000 ±0.0050, 1,420,268,232 B |

At int8 the two layouts gave the same reply on every row of every model checked here, and fp32
with one table cost 0.0000 on all of them. They differ in where they run fast: on the Xeon's CPU
(4 threads) prefill was within 2% for every model, load within 6% and decode within 8% (the widest,
gemma-3-1b-it at int8: 30.8 tokens/s with the section, 28.7 with one table); on the Galaxy S25 Ultra
(gemma-3-270m-it, int8) the same replies on 600 of 600 rows on the CPU and 571 of 600 on the GPU
(one table ahead by 0.0067 ±0.0139, unresolved), median per row 448 and 448 ms on the CPU, 652 and
643 on the GPU, peak RSS 1,301 and 1,279 MiB on the CPU; but on the NVIDIA Tesla T4 through Vulkan
prefill ran at 3,816 tokens/s with the section and 1,026 with one table, time to the first token
0.04 and 0.13 s, decode 139.8 and 148.1. So litetune keeps the embedder a section of its own by
default, and `--no-externalize-embedder` gives one table.

At int4 one table also costs exact match. GPTQ'd as the projection, the one table cost
gemma-3-270m-it banking77 **+0.0550** ±0.0279 against its float twin, 0.0333 more than the int8
table on the same rows (resolved); on the other four models that difference did not resolve.
Rounded to nearest, with GPTQ on the other weights:

| model | task | int4, one table rounded: cost | bytes |
|---|---|---|---|
| gemma-3-270m-it | banking77 | **+0.0400 ±0.0285** *(resolved)* | 158,388,992 |
| gemma-3-270m-it | emotion | **+0.0150 ±0.0142** *(resolved)* | 158,388,992 |
| gemma-3-1b-it | banking77 | **+0.0333 ±0.0190** *(resolved)* | 571,464,176 |
| gemma-3-1b-it | emotion | **+0.0317 ±0.0188** *(resolved)* | 571,464,176 |
| Qwen3-0.6B | banking77 | **+0.0150 ±0.0150** *(resolved)* | 341,233,184 |
| Qwen3-0.6B | emotion | -0.0033 ±0.0113 | 341,233,184 |
| Qwen2.5-0.5B-Instruct | banking77 | **+0.0183 ±0.0170** *(resolved)* | 282,559,552 |
| Qwen2.5-0.5B-Instruct | emotion | -0.0067 ±0.0092 | 282,559,552 |
| LFM2.5-350M | banking77 | **+0.0250 ±0.0188** *(resolved)* | 202,059,776 |
| LFM2.5-350M | emotion | +0.0033 ±0.0092 | 202,059,776 |

So under `--no-externalize-embedder` an int4 recipe GPTQs the rest and rounds the one table to
nearest, and `convert`'s bundle check requires that the lookup read the projection's integers and
scales. The rows above rounded with the clip of least squared error per block; the released code
uses min-max scales, the quantizer's own rule, which these rows do not measure.

## The same model through the runtime's tool path

`functiongemma-270m-it` LoRA-tuned on the 6434 single-call rows of
`google/mobile-actions` (5794 trained, 640 held out), in `runtime_rendered`
with the dataset's seven tool declarations, converted `dynamic_wi8_afp32`, and
measured the way an application calls it: `create_conversation(tools=...)`, the
runtime rendering the declarations and parsing the call itself. The candidate
on litert-lm's CPU backend, the float reference on cuda -- as every run of this
section's manifests records. One run, 2026-09-17; a second, every stage from `prepare` on with the code
that reads a reply the way the runtime does, gave the same number in every cell
on 2026-09-19.

| | exact match | tool name | arguments | refused by the runtime |
|---|---|---|---|---|
| Float reference | 0.9250 ±0.0204 | | | |
| Tool path, runtime grammar off | 0.9125 ±0.0219 | 1.0000 | 0.9125 | 0 |
| Tool path, runtime grammar on | 0.9125 ±0.0219 | 1.0000 | 0.9125 | 0 |
| Cost of conversion | **+0.0125** ±0.0087 *(resolved, 8 discordant)* | | | |
| Effect of the grammar | 0.0000 *(no discordant row)* | | | |

The rendering check compared all 640 prompts, declarations included, and found
identical token ids on both sides. Every loss is in the arguments: the model
picked the right tool on all 640.

### The same checkpoint on litert-lm 0.17.1

The runtime flutter_gemma (now flutter_edge_ai) shipped from `flutter_gemma_litertlm` 1.8.0, measured
2026-09-27 by litetune at commit 9af0a90 (unreleased; it reports itself as
0.1.9) with the checkpoint, the held-out split and the bundle the
2026-09-19 run produced, so nothing was retrained: one A100-SXM4-40GB with 12
vCPU as then, reference on cuda as then. The 0.16.1 column is that run's. The
CPU the 0.17.1 runs computed on is recorded -- `Intel(R) Xeon(R) CPU @ 2.20GHz`,
with AVX-512 -- and the 0.16.1 run's is not, so the two columns are not shown
to share a CPU and, by the rule above, compare only loosely.

| | 0.16.1 | 0.17.1, the same bundle | 0.17.1, re-converted |
|---|---|---|---|
| Float reference | 0.9250 | 0.9250 | 0.9250 |
| Tool path, grammar off | 0.9125 ±0.0219 | 0.9109 ±0.0221 | 0.9109 ±0.0221 |
| Tool path, grammar on | 0.9125 ±0.0219 | 0.9109 ±0.0221 | 0.9109 ±0.0221 |
| Cost of conversion | **+0.0125** ±0.0087 *(8 discordant)* | **+0.0141** ±0.0092 *(9 discordant)* | **+0.0141** ±0.0092 *(9 discordant)* |
| Effect of the grammar | 0.0000 | 0.0000 | 0.0000 |

583 of 640 right against 584, and the conversion cost still resolves. How much
of that one-row net difference is the runtime and how much the CPU is not
established, since the 0.16.1 run did not record its CPU. The
re-converted bundle -- `litert-torch-nightly==0.10.0.dev20260926` with its
quantizer, LiteRT and converter pinned -- is the same size as the old one with a
different SHA-256, and gave the same score in both modes, with the same number
of rows discordant against the reference; the manifests keep scores, not rows,
so whether they are the same rows is not recorded. The tool name was right on
all 640 in every run; the rendering check matched all 640.

### What it took to get there

The first two runs of this pipeline failed in ways no unit test and no earlier
measurement could see, because the text scorer finds `call:` anywhere:

- **No call at all.** Trained completions lacked the `<start_function_call>`
  and `<end_function_call>` markers the runtime's parser looks for, and ended
  with the text turn's `<end_of_turn>`. Through the tool path the model
  returned no call on 5 of 5 prompts and nothing was refused.
- **A grammar that cost 0.1750.** With the markers in place, the same pipeline
  scored 0.9172 ±0.0214 with the runtime's grammar off and 0.7422 ±0.0339 with
  it on, against a reference of 0.9234. All 112 rows that differed had lost an
  argument — `send_email.body` on every row that carried one — and no row was
  helped by the grammar. The grammar enforces the declared property order, the
  declarations were sorted, and the model had been trained in the dataset's own
  argument order: an argument out of place is illegal, so the call closed
  without it. A 20-row probe confirmed it: `body` kept on 20 of 20 with the
  properties declared in the order the model writes them, on 0 of 20 with them
  sorted, and on 1 of 20 with four times the token budget. With arguments
  trained in the declared order, the grammar's effect is the zero above.

### Limitations carried by these numbers

- One run, one recipe, one dataset. The dataset's arguments are all strings, so
  no number went through the runtime here. Its parser returns every number as a
  double (`fc_parser.rs`, v0.16.1), and litetune compares numbers by value
  since — this run could not have shown the difference.
- The prompt is one user turn with the developer turn's date lines moved into
  it: litetune trains no system message. The 3220 rows with two or three calls
  were left out; every target here is one call.
- An application that enables constrained decoding with declarations whose
  properties are in another order than litetune trained against meets the
  grammar problem above; with it off, the runtime's default, the order changes
  only the prompt. A `runtime_rendered` bundle ships its declarations in the
  order the model learned; an application that builds its own list has to keep
  that order.
- Flutter Edge AI passes FunctionGemma `.litertlm` declarations to LiteRT-LM
  as structured data and reads the runtime's parsed tool calls, so this is the
  same native tool path it uses for this model.
- No row was refused by the runtime in either mode, in either run. A row the
  runtime gives no reply to is scored as a wrong answer when its parser refused
  it or the prompt reached the token limit, and leaves the mode unmeasured for
  any other reason. The second run read every reply whole: none carried two
  calls, in either mode or in the reference.
- The first run read the reference with the text path's parser, which takes the
  first call anywhere in the text. It is now read as the runtime reads a reply,
  only between the call markers and one call to a pair. The second run kept the
  reference's texts and read them both ways: 0.9250 either way, and no row reads
  differently.
- The untuned base could not be measured through the tool path: converted
  from its Hub id it carries no SentencePiece tokenizer, and litert-lm 0.16.1
  refuses constrained decoding without one. So there is no training gain here.
- Without declarations in the prompt the text path measures nothing useful for
  this model: the reference itself degenerated on 50 of 640 generations.

## Gemma 4 E2B through the runtime's tool path

`google/gemma-4-E2B-it` at `3e22461f`, LoRA-tuned on the same task and split as
[FunctionGemma above](#the-same-model-through-the-runtimes-tool-path): the 6434
single-call rows of `google/mobile-actions`, 5794 trained and 640 held out (split
`26e32222f3acc2f4`, the same rows), the dataset's seven declarations,
`runtime_rendered`, `tune --method lora --max-seq-length 1024 --dtype bfloat16` with
everything else default (the seven projections inside the text tower, one epoch,
725 steps, final loss 0.0065, on one A100). The call ending `tune` read off the
checkpoint's own template is `<|tool_response>`. Each bundle carries LiteRT-LM's
Gemma 4 E2B/E4B template with its one edit (`models.GEMMA4_TOOL_TEMPLATE`), a
Hugging Face tokenizer and the `gemma4` model type with the tool-call fences
`<|tool_call>`, `<tool_call|>` and the quote `<|"|>`, as `litert-lm-peek` reads
them. Every verify asked the runtime as an application does,
`create_conversation(tools=...)`, and scored the calls it returned; the
reference is the float checkpoint in transformers. One run per row, 2026-12-14,
LiteRT-LM 0.20.0.

| candidate | runtime | exact match | tool name | cost against its reference |
|---|---|---|---|---|
| Float reference, tuned | transformers, cuda | 0.9359 ±0.0190 | 1.0000 | |
| `dynamic_wi8_afp32` | CPU, 12 vCPU | 0.9375 ±0.0188 | 1.0000 | −0.0016 ±0.0047 *(unresolved, 1 discordant)* |
| `dynamic_wi8_afp32` | GPU (A100, Vulkan) | 0.9344 ±0.0192 | 1.0000 | +0.0016 ±0.0047 *(unresolved, 1 discordant)* |
| float32 `.litertlm` (`none`) | CPU, 64 vCPU | 0.9359 ±0.0190 | 1.0000 | 0.0000 *(no discordant row)* |
| `dynamic_wi4b32_afp32`, rounded to nearest | CPU, 64 vCPU | 0.9250 ±0.0204 | 1.0000 | **+0.0109** ±0.0102 *(resolved, 11 discordant)* |
| Float reference, untuned base | transformers, CPU | 0.9344 ±0.0192 | | |
| base `dynamic_wi8_afp32` | CPU, 64 vCPU | 0.9297 ±0.0198 | 1.0000 | +0.0047 ±0.0102 *(unresolved, 11 discordant)* |

The rendering check found identical token ids on all 640 prompts in every
run, declarations included, and the runtime's prefill count equal to the
reference's. The runtime refused no reply and read exactly one call from every
reply; every tool name was right, and every loss is in the arguments, `show_map`'s
`query` most often (27 of the tuned int8 bundle's 40 misses).

### What the run established

- **The untuned model already calls these tools.** The base scored 0.9344 in
  float and its int8 bundle 0.9297; tuning moved neither resolvably: tuned −
  base +0.0016 ±0.0201 in float (43 rows discordant), +0.0078 ±0.0210 for the
  int8 bundles. On this dataset the tune made the format the runtime parses
  explicit and gained nothing measurable.
- **Without the start token every prompt was one token short.** LiteRT-LM's own
  Gemma 4 template prints no `bos_token`, the exporter then writes no start
  token, and the runtime rendered 587 tokens where the reference rendered 588,
  differing at position 0, on 640 of 640 prompts; the rendering check refused
  all four comparisons. The packaged template prints it first, as the
  checkpoint's own does.
- **The grammar-on mode was not measured.** The bundle carries a Hugging Face
  tokenizer (Gemma 4's repository has no `tokenizer.model`), and the LiteRT-LM
  0.20.0 wheel builds its tool-call grammar from a SentencePiece one only, so
  `verify` reported the mode as not measured on every run.
- **The CPU and the GPU agree.** The int8 bundle on the A100 and on the CPU
  differ on 2 of 640 rows (+0.0031 ±0.0047, unresolved). The tuned float
  reference gave the same text on all 640 rows in all four runs, twice on cuda
  and twice on a CPU.
- **The float32 bundle is the model; four bits rounded to nearest cost a resolved 0.0109.** The
  float32 twin gave the reference's verdict on all 640 rows. Against it, the
  int8 bundle differs by −0.0016 ±0.0047 (1 row discordant) and the int4 one,
  rounded to nearest, by +0.0109 ±0.0102, resolved (11 rows), every loss again in
  the arguments. The float32 twin's verify took 4 h 23 min on a 64-vCPU CPU,
  reference included.

### Limitations carried by these numbers

- One run, one dataset, one seed; E2B only. E4B's chat template is E2B's byte
  for byte, and no E4B run was made.
- The int4 bundle is rounded to nearest: the GPTQ step `convert` runs for
  `dynamic_wi4b32_afp32` ran on the CPU and did not finish in 1800 s, nor in 85
  minutes when given four hours (an earlier build, which also put the towers on the grid;
  [Gemma 4 E2B](#gemma-4-e2b) has the step's time on a 64-vCPU machine). Since #190 a GPTQ
  step that does not finish exports nothing for the recipe rather than a rounded bundle. The
  tool path was not measured on a GPTQ bundle of Gemma 4 E2B; Bolt E2B's is below.
- The reference ran on cuda for the tuned int8 rows and on the CPU for the
  others; each manifest records its device.
- Every argument in the dataset is a string, so no number went through the
  runtime here, as in FunctionGemma's run.

## Nemotron 3.5 Bolt E2B through the runtime's tool path

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` at `a72c56a6`, NVIDIA's post-train of Gemma 4 E2B,
through [Gemma 4 E2B's run above](#gemma-4-e2b-through-the-runtimes-tool-path): the same 6434
rows of `google/mobile-actions`, 5794 trained and 640 held out (split `26e32222f3acc2f4`, the same
rows), the same seven declarations and the same `tune` settings (205 modules inside the text
tower, one epoch, final loss 0.0070, 20 minutes on one A100). The call ending `tune` read off Bolt's
own template is `<|tool_response>`, as on Gemma 4. Bolt's own template writes an assistant's text
before its tool calls and nothing between a system message and the declarations, where
LiteRT-LM's Gemma 4 template does otherwise, so each bundle carries that template with those two
turns edited to render as Bolt's (`models.BOLT_TOOL_TEMPLATE`; `convert` chose it from the
training record). Every candidate ran on LiteRT-LM 0.20.0's CPU backend on a 64-vCPU Intel Xeon @
2.80GHz, and its reference, the float checkpoint in transformers, on the same machine's CPU; the
tuned rows ran on three such machines, whose references wrote the same text on all 640 rows. One
run per row, 2026-12-15.

| candidate | bytes | exact match | tool name | cost against its reference |
|---|---|---|---|---|
| Float reference, tuned | | 0.9391 ±0.0185 | | |
| `dynamic_wi8_afp32` | 5,071,853,520 | 0.9375 ±0.0188 | 1.0000 | +0.0016 ±0.0047 *(unresolved, 1 discordant)* |
| `weight_only_wf16_afp32` | 10,072,430,720 | *not measured: no result inside the CPU budget* | | |
| float32 `.litertlm` (`none`) | 20,134,074,464 | 0.9391 ±0.0185 | 1.0000 | 0.0000 *(no discordant row)* |
| `dynamic_wi4b32_afp32`, GPTQ | 2,840,467,600 | 0.9297 ±0.0198 | 1.0000 | **+0.0094** ±0.0075 *(resolved, 6 discordant)* |
| Float reference, untuned base | | 0.9266 ±0.0202 | | |
| base `dynamic_wi8_afp32` | 5,071,853,520 | 0.9187 ±0.0212 | 1.0000 | +0.0078 ±0.0081 *(unresolved, 7 discordant)* |

The rendering check found identical token ids on all 640 prompts in every run, declarations
included. Every reply held exactly one call and every tool name was right; every loss is in the
arguments, `show_map`'s `query` most often (27 of the tuned int8 bundle's 40 misses). The base
bundle was converted with the same packaged template, so it is asked the same prompt. As on Gemma
4, the bundle carries a Hugging Face tokenizer, and `verify` reported the grammar-on mode as not
measured on every run. The int4 bundle is `convert --recipe int4` with GPTQ as #190 left it: 276
of its 277 weights computed by GPTQ on 256 rows of the training split, Gemma 4's
`per_layer_model_projection` rounded to nearest; it was verified on a second 64-vCPU machine of
the same type, whose float reference wrote the same text as the first's on all 640 rows. Against
the float32 bundle it differs by the same +0.0094 ±0.0075 *(resolved, 6 discordant)*, and against
the int8 one by +0.0078 ±0.0068 *(resolved, 5 discordant)*.

The fp16 bundle was converted and passed the rendering check, but its tool path on the CPU gave no
result inside `verify`'s budget there, an hour and 30 seconds a prompt (22,800 s for 640 prompts):
the run used about 3.7 of the 64 vCPU throughout (user time 84,076 s over 6 h 22 min), where the
int8 bundle's whole verify, reference included, took 2 h 06 min on the same machine. `verify`
reported it as a harness failure, not a score.

Tuning moved neither the float model nor the int8 bundle resolvably: tuned − base +0.0125 ±0.0233
in float *(58 discordant)* and +0.0187 ±0.0237 for the int8 bundles *(60 discordant)*. Against Gemma
4 E2B's tool-path run on the same rows, Bolt's tuned int8 bundle differs by +0.0000 ±0.0061 and its
float reference by +0.0031 ±0.0061 *(4 discordant each; Gemma 4's reference ran on cuda)*.

**Bolt E4B**, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` at `45cdd367`, the same way (258 modules,
34,881,536 parameters, final loss 0.0067, 31 minutes on one A100; the same call ending), at int8
only: a bundle of 8,187,140,048 bytes scored 0.9391 ±0.0185 against its float reference's 0.9375
±0.0188, a cost of −0.0016 ±0.0047 *(unresolved, 1 discordant)*, with identical token ids on all
640 prompts, one call in every reply and every tool name right.

## LFM2 and LFM2.5 through the runtime's tool path

`LiquidAI/LFM2.5-350M` (at 9921cd4) and `LiquidAI/LFM2-700M` (at 86f49fc), each
LoRA-tuned on the same rows and split as the FunctionGemma run above (6434 single-call
rows of `google/mobile-actions`, 5794 trained, 640 held out, split `26e32222f3acc2f4`),
in `runtime_rendered` with the dataset's seven declarations (rank 16, the eight LFM
projections, 1 epoch, bfloat16, max sequence 1024, on an A100). Converted at fp32, fp16,
int8 and int4 (`dynamic_wi4b32_afp32`, by GPTQ on 256 rows of the training split), each
bundle typed `lfm2`, and measured through `create_conversation(tools=...)` on litert-lm
0.20.0's CPU backend against the tuned checkpoint in float32 on the same machine's CPU,
2026-12-14. Exact match is the whole call right; the rendering check found identical
token ids on all 640 prompts in every run.

| | LFM2.5-350M | cost | LFM2-700M | cost |
|---|---|---|---|---|
| Float reference | 0.9125 ±0.0219 | | 0.9297 ±0.0198 | |
| fp32 | 0.9125 | 0.0000 *(no discordant row)* | 0.9297 | 0.0000 *(no discordant row)* |
| fp16 | 0.9125 | 0.0000 *(no discordant row)* | 0.9297 | 0.0000 *(no discordant row)* |
| int8 | 0.9109 | +0.0016 ±0.0081 *(7 discordant)* | 0.9313 | −0.0016 ±0.0047 *(1 discordant)* |
| int4 (GPTQ) | 0.8469 | **+0.0656** ±0.0225 *(resolved, 54 discordant)* | 0.9234 | +0.0063 ±0.0087 *(8 discordant)* |

The tool name was right on 0.9906 to 0.9938 of the 350M's rows and on every row of
LFM2-700M's. The runtime gave no reply to 2 to 4 of the 350M's 640 prompts in each
run, each refused by its call parser, and to none of LFM2-700M's.

**No grammar.** LiteRT-LM 0.20.0 refuses a conversation on a bundle typed `lfm2` with
constrained decoding on (`FAILED_PRECONDITION: Constrained decoding is not supported for
Lfm2DataProcessor.`, asked directly of LFM2.5-350M's int8 bundle), so `verify` reports the
grammar-on mode as not measured; with it off the same bundle answered.

**The type changes nothing on the text path.** The same weights typed `lfm2` and
`generic_model`, one bundle each, the second made from the first by setting the type
back and nothing else, verified `exact-text` on banking77 (600 held out): LFM2.5-230M
fully fine-tuned as in [More LiquidAI checkpoints](#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b),
at int8, gave the same text on all 600 rows either way, and the same text as that
section's run on all 600 (0.7533 against 0.7533); LFM2-700M untuned, at int8, the same
text on all 600 rows either way.

**LFM2.5-VL-450M's text rows.** `LiquidAI/LFM2.5-VL-450M` (at fc6221ca), LoRA-tuned on the
same rows, split and seven declarations in `runtime_rendered` (rank 16, 1 epoch, float32, max
sequence 1024, 725 steps, on an Apple M5 Pro's GPU through MPS), trained and converted through
the template every LFM2.5-VL-450M bundle carries
(`litert-lm-v0.20.0-lfm2-vl-litetune.jinja`: LFM2.5-350M's packaged template with one more edit,
a message's content read as a string as well as a list of parts). Converted at fp32, int8 and
int4 (`dynamic_wi4b32_afp32`, by GPTQ on 256 rows of the training split, no layer rounded to
nearest), each a text-only bundle typed `lfm2`, and measured through
`create_conversation(tools=...)` on LiteRT-LM 0.21.0 on the same Mac, its CPU and, for int8, its
GPU, against the tuned checkpoint in float32 in transformers on MPS, 2026-12-24. The rendering
check found identical token ids on all 640 prompts in every run, and the runtime replied to
every prompt.

| | exact match | tool name | cost |
|---|---|---|---|
| Float reference | 0.9266 ±0.0202 | 0.9984 | |
| fp32, CPU | 0.9266 | 0.9984 | 0.0000 *(no discordant row)* |
| int8, CPU | 0.9250 | 0.9984 | +0.0016 ±0.0053 *(3 discordant)* |
| int8, GPU | 0.9266 | 0.9984 | 0.0000 ±0.0047 *(2 discordant)* |
| int4 (GPTQ), CPU | 0.9156 | 0.9891 | +0.0109 ±0.0110 *(13 discordant)* |

None of these costs is resolved. With constrained decoding on, LiteRT-LM 0.21.0's LFM2 reader
logs a warning and decodes without a grammar, so `verify` measures the grammar-off mode only.
The same template renders a picture row as the checkpoint's own does: the beans run of
[LFM2.5-VL-450M on beans pictures](#lfm25-vl-450m-on-beans-pictures) trained again through it
ended on the same loss to every printed digit (0.05577095433492965), and its int8 bundle
answered the first 20 held-out pictures as transformers did (0.7000 both, no discordant row).

## Qwen3 and Qwen2.5 through the runtime's tool path

`Qwen/Qwen3-0.6B` at `c1899de` and `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576`,
LoRA-tuned on the task and split of
[Gemma 4 above](#gemma-4-e2b-through-the-runtimes-tool-path): the 6434
single-call rows of `google/mobile-actions`, 5794 trained and 640 held out (the
same rows), the dataset's seven declarations as written, `runtime_rendered`,
`tune --method lora --max-seq-length 1024 --dtype bfloat16` with everything else
default (one epoch, 725 steps, final loss 0.034 for both, on one A100). Each call
was trained as `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`
ended by `<|im_end|>`, where the checkpoint's own template ends a call turn. The
bundles carry LiteRT-LM's Qwen 3 template (`models.QWEN3_CANONICAL_TEMPLATE`) and
LiteRT-LM's Qwen 2.5 template with its one edit (`models.QWEN25_TOOL_TEMPLATE`).
`int4` is `dynamic_wi4b32_afp32` by GPTQ on 256 rows of the training split, no
layer rounded to nearest. Every verify asked the runtime as an application does,
`create_conversation(tools=...)`, and scored the calls it returned, on a 64-vCPU
CPU; the reference is the float checkpoint in transformers on the same CPU. One
run per row, 2026-12-14, LiteRT-LM 0.20.0.

| candidate | exact match | tool name | cost against its reference |
|---|---|---|---|
| Qwen3-0.6B float reference, tuned | 0.9234 ±0.0206 | 0.9984 | |
| `dynamic_wi8_afp32` | 0.9203 ±0.0210 | 1.0000 | +0.0031 ±0.0061 *(unresolved, 4 discordant)* |
| `dynamic_wi4b32_afp32` (GPTQ) | 0.9094 ±0.0222 | 0.9984 | **+0.0141** ±0.0133 *(resolved, 19 discordant)* |
| `weight_only_wf16_afp32` | 0.9234 ±0.0206 | 0.9984 | 0.0000 *(no discordant row)* |
| float32 `.litertlm` (`none`) | 0.9234 ±0.0206 | 0.9984 | 0.0000 *(no discordant row)* |
| Qwen2.5-0.5B-Instruct float reference, tuned | 0.9281 ±0.0200 | 0.9984 | |
| `dynamic_wi8_afp32` | 0.9297 ±0.0198 | 0.9984 | −0.0016 ±0.0047 *(unresolved, 1 discordant)* |
| `dynamic_wi4b32_afp32` (GPTQ) | 0.9141 ±0.0217 | 0.9953 | **+0.0141** ±0.0140 *(resolved, 21 discordant)* |
| `weight_only_wf16_afp32` | 0.9281 ±0.0200 | 0.9984 | 0.0000 *(no discordant row)* |
| float32 `.litertlm` (`none`) | 0.9281 ±0.0200 | 0.9984 | 0.0000 *(no discordant row)* |
| Qwen2.5-0.5B-Instruct float reference, untuned base | 0.4734 ±0.0387 | 0.9547 | |
| base `dynamic_wi8_afp32` | 0.4359 ±0.0384 | 0.9906 | **+0.0375** ±0.0221 *(resolved, 52 discordant)* |

The rendering check found identical token ids on all 640 prompts in every run
above, declarations included, and the runtime's prefill count equal to the
reference's. The runtime refused one reply, of the Qwen2.5 int4 bundle (a call
whose JSON lost a closing brace), scored as a wrong answer; it read one call from
every other tuned reply.

### What the run established

- **fp16 and float32 are the model; four bits cost 0.0141.**
  Both families' fp16 and float32 bundles gave the reference's verdict on all 640
  rows. int8 is within noise on both; int4 by GPTQ costs a resolved +0.0141 on
  both.
- **Tuning is what makes Qwen2.5 call these tools.** The untuned Qwen2.5 scored
  0.4734 in float and its int8 bundle 0.4359, almost every tool name right and
  the arguments wrong; tuned, 0.9281 and 0.9297.
- **There is no grammar to measure.** LiteRT-LM's Qwen data processor builds no
  constraint (it does not override `CreateConstraint`, v0.20.0 to v0.20.2), and a
  conversation with constrained decoding enabled decodes without one. Measured on
  each family's int8 bundle, 40 held-out prompts: the replies with constrained
  decoding off and on were identical on 40 of 40. `verify` reports the grammar-on
  mode of a bundle typed `qwen3` or `qwen2p5` as not measured, and says why.
- **A tool response renders as the checkpoint's own template renders one.** One
  round trip per family on the int8 bundle: the call came back parsed, and the tool
  response was rendered as a user turn `<tool_response>\n{"status": "done"}\n</tool_response>`.

### Limitations carried by these numbers

- One run, one dataset, one seed; Qwen3 0.6B and Qwen2.5 0.5B only. Qwen3 1.7B and
  Qwen2.5 1.5B ship the smaller sizes' chat templates byte for byte, and no run of
  them was made.
- Every argument in the dataset is a string, so no number went through the
  runtime here.
- The untuned Qwen3-0.6B has no row. Its first verify ended at the rendering check: the
  prompts rendered identically on both sides, but the runtime reported 2 prefilled tokens
  where the prompt is 728. The untuned model's first token opens its thought channel, and
  LiteRT-LM 0.20.0 then prefills again to take the channel text out of its cache; with that
  filter off the same prompt read 728. `verify` now sends its prefill sample with the
  filter off. The run with that fix did not finish within four hours on 64 vCPUs (the
  untuned model reasons through its 256-token budget on both sides) and was stopped.

## Qwen3.5 through the runtime's tool path

`Qwen/Qwen3.5-0.8B` at `2fc0636`, LoRA-tuned on the task and split of
[Gemma 4 above](#gemma-4-e2b-through-the-runtimes-tool-path): the 6434 single-call rows
of `google/mobile-actions`, 5794 trained and 640 held out (the same rows), the
dataset's seven declarations, `runtime_rendered`, `tune --method lora --dtype bfloat16
--max-seq-length 1280` with everything else default (one epoch, 725 steps, final loss
0.0067, on one A100). Each call was trained as `<tool_call>`, `<function=NAME>`, one
`<parameter=KEY>` per argument, `</function>`, `</tool_call>`, a line each, ended by
`<|im_end|>`. The bundles are typed `generic_model` and carry LiteRT-LM's own Qwen 3.5
`tool_call_config`, which `convert litertlm` writes into the metadata, `<|im_end|>`
among their stop tokens, and LiteRT-LM's Qwen 3.5 template with litetune's edits. Every
verify asked the runtime as an application does, `create_conversation(tools=...)`, and
scored the calls it returned, on a 64-vCPU CPU, against the float checkpoint in
transformers on the same CPU; the held-out rows were split into shards run at once and
merged. One run per row, 2026-12-15, LiteRT-LM 0.20.0. The declarations reached both
sides with every mapping sorted by key, as this reader then handed them; it now keeps
them in the order written, which these runs did not measure.

| candidate | exact match | tool name | cost against its reference |
|---|---|---|---|
| Float reference, tuned | 0.9219 ±0.0208 | 0.9969 | |
| `dynamic_wi8_afp32` | 0.9203 ±0.0210 | 0.9969 | +0.0016 ±0.0068 *(unresolved, 5 discordant)* |
| `weight_only_wf16_afp32` | 0.9219 ±0.0208 | 0.9969 | 0.0000 *(no discordant row)* |
| float32 `.litertlm` (`none`) | 0.9219 ±0.0208 | 0.9969 | 0.0000 *(no discordant row)* |
| Float reference, untuned base | 0.7406 ±0.0340 | 0.9484 | |
| base `dynamic_wi8_afp32` | 0.7906 ±0.0315 | 0.9922 | **−0.0500** ±0.0194 *(resolved, 40 discordant)* |

The rendering check found identical token ids on all 640 prompts in every run above,
declarations included, and the runtime's prefill count equal to the reference's on
every prompt it sampled. The runtime refused no reply, and read one call from every
tuned reply.

### What the run established

- **fp16 and float32 are the model.** The fp16 and float32 bundles gave the reference's
  verdict on all 640 rows, and int8 is within noise.
- **The reference has to stop where the bundle stops.** Qwen3.5-0.8B's checkpoint ends
  at `<|endoftext|>`, while its template ends every turn at `<|im_end|>`, where the bundle
  stops. As first run, the float reference generated on past `<|im_end|>` into further
  turns on 40 of 640 rows, was scored on the last of them, and read 0.8641, under its own
  bundles. `verify`'s reference now also stops at the stop tokens the family's bundle
  carries. The reference rows above are the same generations ended at their first
  `<|im_end|>`, which is what a greedy reference stopping there generates; scored again by
  `verify`'s rule, the texts as run give back the verdicts the runs recorded on 640 of 640
  rows.
- **No grammar.** A `generic_model` bundle's reader builds no constraint, and `verify`
  reports the grammar-on mode as not measured, with why. On the tuned int8 bundle, 40
  held-out prompts, the calls with constrained decoding off and on were identical on 40
  of 40.
- **The untuned model's int8 bundle scored above its float reference**, by a resolved
  0.05; the bundle was right on 36 of the 40 rows where the two differed. Tuning took the
  float model from 0.7406 to 0.9219.
- **The block-32 int4 bundle does not open on the CPU.** LiteRT-LM 0.20.0 refuses it at
  engine creation ("Failed to allocate tensors"): XNNPACK reports a quantization scale of
  0 in two int4 weights and does not prepare the node. The same holds rounded to nearest
  rather than by GPTQ, and with the embedding table at int8; the channelwise
  `dynamic_wi4_afp32` opens and answers. `convert litertlm` refused both block-32 int4
  recipes for Qwen 3.5 with this reason, until the weights were found
  ([below](#qwen-35-int4-blocks-stored-with-a-scale-of-0)).

### Limitations carried by these numbers

- One run, one dataset, one seed; Qwen3.5-0.8B only. Qwen3.5-2B ships the 0.8B's chat
  template byte for byte, and no run of it was made.
- Every argument in the dataset is a string, so no number went through the runtime here.
- The declarations were sorted by key on both sides (above).

## Structured output: JSON by a schema

Amazon MASSIVE 1.1, en-US (CC BY 4.0): each utterance becomes a row whose
target is `{"intent": ..., "<slot type>": [values]}`, under one schema — the 60
intents as an `enum`, the 55 slot types as optional arrays of strings,
`additionalProperties: false`. 11,514 rows from MASSIVE's train partition;
`prepare --heldout-size 640 --seed 0` held out 640 and left 10,874 to train on,
the same rows for both models (split `01ddc4e2bacba16b`). That split, made before
litetune 0.12.3 kept repeated prompts on one side, held out 4 prompts that are also
training rows, so the tables score the other 636 held-out rows.
Each model LoRA-tuned one epoch in float32 on a T4, `runtime_rendered`, then
converted and measured against its own tuned float reference (transformers on
cuda) by `verify` with the `json-schema` scorer; every candidate on LiteRT-LM
0.20.0's CPU backend, an `Intel(R) Xeon(R) CPU @ 2.30GHz` with 8 vCPU. One run per row of
the tables, 2026-12-09.

`google/gemma-3-270m-it`:

| candidate | exact match | schema-valid | fields | cost against the reference | constrained: exact match | constrained: cost |
|---|---|---|---|---|---|---|
| Float reference | 0.5975 | 0.9953 | 0.7740 | | | |
| float32 `.litertlm` | 0.5975 | 0.9953 | 0.7740 | 0.0000 *(no discordant row)* | 0.5975 | 0.0000 *(no discordant row)* |
| `dynamic_wi8_afp32` | 0.5975 | 0.9921 | 0.7788 | 0.0000 ±0.0185 *(unresolved, 36 discordant)* | 0.5943 | +0.0031 ±0.0174 *(unresolved, 32)* |
| int8 base + LoRA file | 0.5928 | 0.9969 | 0.7748 | +0.0047 ±0.0172 *(unresolved, 31)* | 0.5896 | +0.0079 ±0.0166 *(unresolved, 29)* |

`Qwen/Qwen2.5-0.5B-Instruct`:

| candidate | exact match | schema-valid | fields | cost against the reference | constrained: exact match | constrained: cost |
|---|---|---|---|---|---|---|
| Float reference | 0.6164 | 0.9953 | 0.7819 | | | |
| float32 `.litertlm` | 0.6164 | 0.9953 | 0.7819 | 0.0000 *(no discordant row)* | 0.6053 | +0.0110 ±0.0134 *(unresolved, 19)* |
| `dynamic_wi8_afp32` | 0.6258 | 0.9969 | 0.7835 | −0.0094 ±0.0115 *(unresolved, 14)* | 0.6164 | 0.0000 ±0.0151 *(unresolved, 24)* |
| int8 base + LoRA file | 0.6148 | 0.9953 | 0.7827 | +0.0016 ±0.0119 *(unresolved, 15)* | 0.6148 | +0.0016 ±0.0154 *(unresolved, 25)* |

Exact match is the same JSON value as the target once keys are sorted; the
95 % intervals of the exact-match proportions are ±0.038. "Fields" is the share
of the targets' top-level fields given back with the same value. Every verify
passed; no `--max-conversion-cost` was set, so the cost gate was not applied.

### What the run established that the tables do not show

- **Constrained, every reply conforms; no change in exact match resolved.** With the reply
  held to the schema by LiteRT-LM's llguidance provider, schema-valid was
  1.0000 in all six runs, and no change in exact match against the same
  candidate unconstrained resolved. Unconstrained, the 270M float32 model wrote
  three replies the schema rejects — an intent or a slot type that does not
  exist (`play_crime`, `time_of_day`); constrained it picked existing ones, and
  all three were still wrong.
- **On Qwen2.5 the constraint takes away the spaces.** Unconstrained, every
  reply of both models carries the `", "` and `": "` it was trained on.
  Constrained, Gemma 3 270M's float32 replies were byte-identical to its
  unconstrained ones on 631 of 636 rows, spacing kept on all 636; Qwen2.5's kept
  it on none of 636 in any of its three runs — `{"intent":"play_music"}` — while
  spaces inside string values stayed. The values still parse.
- **The bundles carry the schema as trained.** Both `contract.json` files and
  both LoRA files' `generation.structured_output` give the schema in the rows'
  property order, hashing to the digest `tune` recorded beside the checkpoint
  (`sha256:e333b81a…`).
- **Where the misses are.** Of the 256 rows the 270M float32 model got wrong,
  111 had the wrong intent and 145 the right intent with a wrong slot.

### Limitations carried by these numbers

- One dataset, two models, one seed each; CPU only. No constrained run was taken
  on a GPU or an NPU.
- The reference runs on cuda and the candidates on a CPU, as every manifest
  records; the float32 candidates give the reference's verdict on all 636 rows
  regardless (no discordant row). Two Qwen2.5 float32 rows, the same text on both
  sides, are not one JSON value on either: one closes a string with a brace, the
  other gives a key twice. These runs used commit 041cacf, whose
  `agreement_with_reference` compared text; later code compares JSON values,
  which would give those two rows as disagreeing.
- The untuned bases were not measured, so no training gain is reported.

## Decisions: a model that chooses among options

`google/gemma-3-270m-it` at `ac82b4e8`, trained to answer a question about a
text with one of a fixed list of options and scored the way flutter_edge_ai's
`createDecider` scores it: every option's log-probability through
the runtime, with no generation ([docs/tasks.md](docs/tasks.md#decisions-a-model-that-chooses-among-options)). Four
tasks, each one question over its own options. Every row of each dataset was
used, split by `prepare` (seed 0) into the sizes of the dataset's own splits:

| task | question | dataset | train / calibration / held-out |
|---|---|---|---|
| emotion | `choice`, six options | `dair-ai/emotion`, config `split`, at `cab853a1` | 16,000 / 2,000 / 2,000 |
| irony | `noul` | `cardiffnlp/tweet_eval`, config `irony`, at `b3a375ba` | 2,862 / 955 / 784 |
| SST-2 | `noul` | `SetFit/sst5` at `e51bdcd8`, without its neutral rows | 6,920 / 872 / 1,821 |
| SST-5 | `score`, five levels | `SetFit/sst5` at `e51bdcd8` | 8,544 / 1,101 / 2,210 |

SST-2 is SST-5 without its 2,242 neutral rows: `very negative` and `negative`
answer `no`, `positive` and `very positive` answer `yes`, and the question is
"Is the text positive?".

Each ran `tune --method lora --epochs 2 --prompt-mode runtime_rendered
--max-seq-length 2048 --micro-batch-size 4` (LoRA rank 16 on the seven
projections, bfloat16), `convert --recipe dynamic_wi8_afp32 --recipe none`,
which added `--prefill_lengths=8,128`, `verify --engine-rows 300 --threads 4`
with the `none` file as `--float-twin`, and `bundle`. Emotion was prepared,
tuned and its eight-bit file converted on #82's branch at `d0833f1`; its float
twin was converted, and it was verified and bundled, at `b49aaab`, the commit
that merged #82. Irony and SST-5 ran every stage at `b49aaab`. SST-2 ran every
stage at `46199f4`, litetune 0.5.0, which also converted, verified and bundled
SST-5's checkpoint again: every score `verify` took, on all three sides,
equalled `b49aaab`'s bit for bit.

The candidate is the eight-bit file on litert-lm 0.18.0's CPU backend, on four
threads of an Intel Xeon @ 2.20GHz, scoring 300 held-out rows spread through
the split. The reference is the float checkpoint in PyTorch on an NVIDIA A100,
scoring every held-out row. Agreement below is therefore between a runtime on a
CPU and a reference on a GPU.

| | emotion | irony | SST-2 | SST-5 |
|---|---|---|---|---|
| verify | passed | **failed_gate** | passed | passed |
| reference accuracy, every held-out row | 0.9335 | 0.6901 | 0.9055 | 0.5330 |
| runtime's top option is the reference's, of 300 rows | **1.0000** | **0.9367** | **0.9767** | **0.9567** |
| runtime's answer is the reference's, abstentions included | 0.9933 | 0.9367 | 0.9767 | 0.9567 |
| runtime accuracy on its 300 rows (reference on the same rows) | 0.9533 (0.9533) | 0.6767 (0.7000) | 0.8867 (0.8700) | 0.5267 (0.5167) |
| ms per decision, median | 370.1 | 234.8 | 235.4 | 394.9 |
| float twin against the reference, largest per-token difference on 4 rows | 2.96e-05 nats | 3.30e-04 nats | 6.25e-05 nats | 2.97e-05 nats |

- `verify` refused irony's eight-bit bundle: 0.9367 is under its 0.95 floor.
  The 19 rows where the runtime chose otherwise were near-ties for the
  reference: its best option led its second by at most 0.637 nats on them
  (median 0.162), against a median of 1.426 on the 281 rows where the two
  agreed. On those 300 rows the runtime's accuracy differed from the
  reference's by −0.0233 ± 0.0285, which does not resolve a difference.
  Trained for longer, irony passed (below).
- SST-2, the other `noul` task, passed, and its reference was further from ties:
  its best option led its second by less than 0.5 nats on 7 of the 300 rows,
  where irony's did on 60, and by a median of 4.911 nats on the 293 rows where
  the two agreed. Six of the 7 rows where the runtime chose otherwise had
  margins of 0.011 to 0.866 nats. The seventh did not: the reference led by
  2.248 nats, and the runtime moved one option's score by 1.674. On the 300 rows
  the runtime's accuracy differed from the reference's by +0.0167 ± 0.0173,
  which does not resolve a difference either.
- Emotion's threshold abstains: the reference answered 0.9805 of the held-out
  rows, and was wrong on 0.0571 of those it answered. A `noul` or `score`
  question never abstains.
- The held-out splits share prompts with their training rows, as `prepare` split
  rows one by one before 0.12.3: emotion 4 of 2,000, each labelled otherwise in
  training; SST-2 3 of 1,821 and SST-5 4 of 2,210, each with the same label; irony
  none. Dropping them moves the reference accuracy on every held-out row by at most
  0.0019: emotion 0.9334 to 0.9354, SST-2 0.9054 to 0.9070, SST-5 0.5322 to 0.5340.
  One of emotion's is among its 300 runtime rows, and the reference and the runtime
  both gave it its training label: without it both read 0.9565 on 299 rows, and
  their top-option agreement stays 1.0000. SST-2's and SST-5's are not among their
  300. No verdict changes.
- `bundle` wrote emotion's `litetune.decision` section. For irony, `b49aaab`
  bundled the file without one, as it should, but reported `failed_harness`
  rather than verify's `failed_gate`; #83 carries verify's status.

### Irony trained for longer

Irony was trained again for four and for six epochs, from the same split and
with every other flag as above, and each checkpoint was converted, verified
and bundled at `46199f4`. `tune.py` and `decision_scripts.py` are the same at
`b49aaab` and `46199f4`, and both runs' first two epochs had the two-epoch
run's mean training losses, bit for bit. Both bundles passed, on the same 300
rows:

| irony as `noul` | 2 epochs | 4 epochs | 6 epochs |
|---|---|---|---|
| verify | **failed_gate** | passed | passed |
| runtime's top option is the reference's, of 300 rows | 0.9367 | 0.9667 | 0.9500 |
| reference's best option led its second by under 0.5 nats, of the 300 rows | 60 | 17 | 19 |
| reference accuracy, 784 held-out rows | 0.6901 | 0.6671 | 0.7117 |
| reference answered `yes`, of the 784 rows (the labels: 0.4949) | 0.2334 | 0.7666 | 0.4592 |

- The six-epoch bundle passed on the floor: the runtime agreed with the
  reference on 285 of the 300 rows, and one row fewer would have failed the
  gate.
- Neither longer run's reference accuracy differed from the two-epoch
  reference's by a resolved amount: −0.0230 ± 0.0511 at four epochs and
  +0.0217 ± 0.0365 at six, paired on the same 784 rows. The answers moved more
  than the accuracy did: the four-epoch reference answered otherwise than the
  two-epoch one on 418 of the rows, and was right on 200 of them.

### Every family on emotion

The emotion task again, from the same split, on one or two models of every
family litetune had a rule for then (the LiquidAI checkpoints, added later, are measured on
it in their own sections, the three picture models below the table; Nemotron 3.5 Bolt was not), each from its Hub revision through the same
five stages with the flags above: prepare, tune, convert, verify with the
`none` file as `--float-twin`, bundle. Every family but Gemma 3 text needs that
twin to be verified. Each model ran at `d686851` but Gemma 4, whose reference
this run showed to be wrong and which ran again at `eab4cf0` (below); the two
commits differ in nothing else a decision executes. The candidate and the
reference are as above: the eight-bit file on four threads of the same CPU
model, the float checkpoint on an A100.

| model @ revision | verify | reference accuracy, 2,000 rows | runtime accuracy, 300 rows | runtime's top option is the reference's | runtime's answer is the reference's | mean KL | ms per decision, median | float twin, largest per-token difference |
|---|---|---|---|---|---|---|---|---|
| gemma-3-270m-it @ ac82b4e8 | passed | 0.9335 | 0.9533 | 1.0000 | 0.9933 | 0.0007 | 415.8 | 2.96e-05 |
| gemma-3-1b-it @ dcc83ea8 | **failed_gate** | 0.9305 | 0.9467 | 0.9933 | 0.9900 | 0.0005 | 935.6 | 7.63e-05 |
| functiongemma-270m-it @ 39eccb09 | passed | 0.9305 | 0.9567 | 0.9933 | 0.9833 | 0.0014 | 371.8 | 1.79e-04 |
| gemma-4-E2B-it @ 3e22461f | passed | 0.9405 | 0.9600 | 0.9967 | 0.9933 | 0.0005 | 1069.8 | 5.50e-05 |
| Qwen3-0.6B @ c1899de2 | passed | 0.9380 | 0.9467 | 0.9900 | 0.9833 | 0.0013 | 1497.8 | 3.80e-04 |
| Qwen3-1.7B @ 70d244cc | passed | 0.9395 | 0.9567 | 0.9967 | 0.9900 | 0.0006 | 2084.6 | 1.05e-04 |
| Qwen2.5-0.5B-Instruct @ 7ae55760 | passed | 0.9330 | 0.9467 | 1.0000 | 0.9933 | 0.0004 | 550.5 | 5.96e-05 |
| Qwen2.5-1.5B-Instruct @ 989aa798 | passed | 0.9335 | 0.9533 | 0.9900 | 0.9867 | 0.0007 | 1332.8 | 2.43e-04 |
| MiniCPM5-1B @ 87179e5c | passed | 0.9355 | 0.9600 | 1.0000 | 0.9867 | 0.0006 | 921.5 | 1.23e-04 |
| granite-4.1-3b @ c0650403 | passed | 0.9325 | 0.9567 | 0.9967 | 0.9933 | 0.0003 | 2836.4 | 7.35e-05 |
| Qwen3.5-0.8B @ 2fc06364 | passed | 0.9295 | 0.9433 | 0.9967 | 0.9867 | 0.0005 | 39766.0 | 2.65e-02 |

- Every family but Qwen 3.5 had its options scored by rewinding one session,
  the method measured on Gemma 3, and every one of their twins was within
  3.80e-04 nats of the reference, under the 1e-3 the check allows.
- The split's 4 held-out prompts that are also training prompts (see the
  decisions above) move each 2,000-row reference accuracy by at most 0.0019 and,
  with the one among the 300 runtime rows, each runtime accuracy by at most
  0.0032. The abstain rule's lower bound moves by at most 0.0019: gemma-3-1b's
  stays at 0.0524 or above, over the 0.05, and every passing model's at 0.0488 or
  below. No verdict changes.
- gemma-3-1b was refused by the abstain rule, not by the runtime: the
  reference was wrong on 0.0629 of the 1,971 held-out rows it answered, a 95 %
  lower bound of 0.0541 against the 0.05 the threshold was fitted to keep. The
  runtime agreed with it as closely as every other model's did.
- Gemma 4's forward soft-caps lm_head's output at 30, with the
  `final_logit_softcapping` of its text config; its exported bundle does not.
  A reference that applied the cap differed from the float twin by up to
  3.13e+01 nats per token and was refused; without it, by 5.50e-05. The
  reference follows the bundle. Greedy text is the same either way, since the
  cap keeps the order of the logits; sampled text is not.
- The seven other models a first run measured at an earlier commit, `e59d7bc`,
  gave the same status, accuracies, agreements, mean KL and twin difference
  again at `d686851`, field for field. ms per decision moved by up to 15 %
  (gemma-3-1b: 816.5, then 935.6).
- Qwen3.5-0.8B's row is its verify at `39ba2c2`, which holds this family's
  twin to 5e-02 nats per token and says so in the manifest. At `d686851`,
  under the 1e-3 every other family is held to, the same checkpoint was
  refused by the twin alone, with the same accuracies, agreements and mean KL. On
  the twin's rows PyTorch in float32 was within 2.7e-05 of a float64
  reference and the bundle 2.65e-02 from it, so the difference is the exported
  bundle's own arithmetic. Each option is scored on an
  Engine of its own (`fresh_engine`, LiteRT-LM#3165): this verify loaded an
  Engine 1,813 times, and a decision took a median of 39,766.0 ms.

On 2026-12-24 the three picture models, `LiquidAI/LFM2.5-VL-450M` at `fc6221ca`,
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d20` and `OpenGVLab/InternVL3-1B-hf` at
`014c0583`, were trained on the same rows and options with the tune flags above, on text rows,
on an Apple M5 Pro Mac mini: `tune` on its GPU (MPS) in float32 and the reference on MPS, an int8 and
an fp32 bundle each, verified on LiteRT-LM 0.21.0 on the Mac's CPU (one thread where four were
asked, verify's rule on an SME2 CPU) and its GPU, the fp32 bundle as `--float-twin`, with no
`bundle` stage. Their `prepare` keeps a repeated prompt on one side, which the one above did not:
16,000 rows to train on, 2,000 to calibrate and 2,000 held out, the same split for all three,
208 of whose held-out prompts are the ones above. Every bundle passed but LFM2.5-VL's on the
GPU, which `verify` refuses before scoring anything: every LFM2 family scores each option on an
Engine of its own (`fresh_engine`), and option scoring on the GPU is measured only with one
Engine that rewinds. SmolVLM2 and InternVL3 rewind one session.

| model @ revision, int8 bundle | verify | reference accuracy, 2,000 rows | runtime accuracy (reference), 300 rows | runtime's top option is the reference's | runtime's answer is the reference's | mean KL | ms per decision, median | float twin, largest per-token difference |
|---|---|---|---|---|---|---|---|---|
| SmolVLM2-500M @ 4cde9d20, CPU | passed | 0.9405 | 0.9367 (0.9333) | 0.9967 | 0.9733 | 2.65e-03 | 403.1 | 1.73e-04 |
| SmolVLM2-500M @ 4cde9d20, GPU | passed | 0.9405 | 0.9367 (0.9333) | 0.9967 | 0.9733 | 2.28e-03 | 117.7 | 1.73e-04 |
| InternVL3-1B @ 014c0583, CPU | passed | 0.9300 | 0.9233 (0.9267) | 0.9900 | 0.9867 | 7.49e-04 | 354.6 | 4.00e-04 |
| InternVL3-1B @ 014c0583, GPU | passed | 0.9300 | 0.9233 (0.9267) | 0.9967 | 0.9933 | 1.63e-04 | 199.0 | 4.00e-04 |
| LFM2.5-VL-450M @ fc6221ca, CPU | passed | 0.9355 | 0.9233 (0.9233) | 0.9933 | 1.0000 | 3.38e-04 | 1425.5 | 1.03e-04 |

Every fp32 bundle of the three agreed with its reference on every one of the 300 rows, on
each backend it ran on. The int8 bundles' runtime accuracy minus the reference's, on the same
300 rows (verify's `accuracy_difference`, so a minus is a loss here): SmolVLM2 +0.0033 ±0.0100
on the CPU and on the GPU (1 discordant each), InternVL3 −0.0033 ±0.0113 on the CPU (3) and
−0.0033 ±0.0100 on the GPU (1), LFM2.5-VL +0.0000 ±0.0100 (2), none resolved. Every abstain threshold was certified.

### The three passing bundles on a phone

The bundles verify passed for emotion, SST-2 and SST-5 above, the same files,
scored on a Galaxy S24 (`SC-51E`, SM8650, Android 16) through Firebase Test
Lab, on its CPU (four threads) and on its GPU. The phone ran verify's runtime
scoring, ported step for step to LiteRT-LM 0.18.0's C API (`libLiteRtLm.so`
from flutter_gemma's native-v0.18.0-a build), on the same 300 held-out rows
and the same prompt ids, and its scores were compared with the server
runtime's and the reference's with litetune 0.5.1's own functions. The port is
not part of litetune, and a decider in an app may score otherwise. The server
column is the verify that bundled each file; SST-5's is litetune 0.5.0's, whose
median of 390.9 ms differs from the 394.9 of `b49aaab`'s run above with the
same scores.

| | emotion | SST-2 | SST-5 |
|---|---|---|---|
| runtime's top option is the reference's: server / phone CPU / phone GPU | 1.0000 / 1.0000 / 0.9967 | 0.9767 / 0.9867 / 0.9967 | 0.9567 / **0.9433** / **0.9433** |
| phone's top option is the server's, of 300: CPU / GPU | 300 / 299 | 295 / 294 | 286 / 284 |
| ms per decision, median: server / CPU / GPU | 370.1 / 437.3 / 697.2 | 235.4 / 291.0 / 405.3 | 390.9 / 499.7 / 356.4 |
| engine init: CPU / GPU | 0.831 s / 5.171 s | 0.957 s / 4.451 s | 1.024 s / 4.117 s |
| peak RSS of the test process: CPU / GPU | 1,135,532 / 680,180 kB | 1,146,528 / 676,756 kB | 1,141,700 / 681,624 kB |

- No phone option score equalled the server's but one, and none of the
  paired accuracy differences, phone against server or against the reference,
  resolved: every 95 % interval contains 0. The self-check picked `once` on
  both backends for every bundle, as on the server, and a repeat session gave
  bit-identical scores on all 300 rows.
- SST-5 is under verify's 0.95 floor on both backends, and its disagreements
  are near-ties. Its reference's best level led its second by under 0.2 nats
  on 54 of the 300 rows, where emotion's did on 2 and SST-2's on 5. Every row
  on which the server or the phone's CPU chose otherwise than the reference
  was among those 54 (13 and 17 rows), and 14 of the GPU's 17; its other three
  had margins of 0.2813, 0.3059 and 0.6728 nats. On the 246 rows with a margin
  of at least 0.2 nats the server and the phone's CPU agreed with the
  reference on all, the GPU on 0.9878.
- The GPU was faster than the CPU on SST-5 and slower on emotion and SST-2.
  A repeat of the GPU emotion session took a median of 435.8 ms, with the same
  scores; why the first was slower was not measured. Engine init includes
  writing a weight cache: every session was a fresh install.
- Not measured: thermal state and clock frequencies, GPU memory, another phone
  model, the NPU, and reading the section out of the file on the phone.
- One of emotion's 300 rows repeats a training prompt with another label (see
  *Decisions*); the server, both phone backends and the reference all gave it
  the training label. Without it every agreement share above reads the same, and the
  phone's accuracy is 0.9565 on its CPU (0.9533 on 300 rows) and 0.9532 on its
  GPU (0.9500). SST-2's and SST-5's 300 rows hold none of their splits' repeats.

### The reference, sixteen rows at a time

`verify`'s float reference used to score a decision one row at a time: one
forward over the prompt, one over its options. It now scores up to sixteen
rows of a similar length together (`decision_scripts`). The most padded batch
goes first and every row of it is checked against the row scored alone with
no cache; if it differs or raises, the reference falls back to one row at a
time. The rows the float twin is compared on are recorded as scored alone.

The emotion decision of "Every family on emotion" was retrained with litetune
0.7.1 (gemma-3-270m-it, the same splits and flags) and verified on a Mac with an
M5 Pro, on the CPU, with `--calibration --float-twin --engine-rows 300
--threads 4` and 4,000 reference rows. The Mac was running other work, so CPU
time is the comparable figure; the wall times are given with the load average.

| | one row at a time | sixteen at a time |
|---|---|---|
| CPU time of the whole `verify`, user + system | 2,623 s | 1,175 s |
| reference stage, wall | 1,044 s | 1,257 s at load 30 to 50 (156 s for the first version at load 4) |
| whole `verify`, wall | 18 min 27 s | 25 min 21 s at load 30 to 50 (3 min 23 s for the first version at load 4) |
| runtime's top option / answer is the reference's | 0.9967 / 0.9933 | 0.9967 / 0.9933 |
| temperature, abstain below | 1.2838772, 0.5074026 | 1.2838769, 0.5074019 |
| mean KL | 3.9384e-04 | 3.9383e-04 |
| float twin, largest per-token difference | 5.15e-05 | 4.58e-05 |

The same script before and after batching, on the first 100 held-out rows of
the same task for other families' base checkpoints, measured on the first
batched version, which chunked a fixed 96 pairs; over these prompts the
committed version chunks about as many. The times are approximately
milliseconds per row: the rows the script checked against uncached scoring are
left out, and a batched row carries a share of its batch's checks. "Largest
difference" is the largest per-token difference between the old scores and the
new.

| checkpoint | one at a time | sixteen at a time | largest difference | top option changed |
|---|---|---|---|---|
| gemma-3-270m-it, tuned (300 rows) | 184.1 | 59.0 at load 45 | 4.2e-05 | 0 rows |
| Qwen2.5-0.5B-Instruct | 466.8 | 272.4 | 9.0e-05 | 0 rows |
| Qwen3-0.6B | 606.4 | 358.7 | 1.4e-04 | 0 rows |
| MiniCPM5-1B | 716.0 | 368.0 | 7.4e-05 | 0 rows |
| granite-4.1-3b | 3,582.8 | 818.1 | 4.9e-04 | 0 rows |
| Qwen3.5-0.8B | 2,969.5 | 4,941.2 | 0 | 0 rows |

- The gemma row is the committed version; the others are the first version.
- On Qwen3.5-0.8B no way of passing the cache matched uncached scoring on the
  first row, so it is scored one row at a time, uncached, before and after,
  and the scores were bit-identical. Its two times are the same code path
  under different load.
- No first batch fell back to one row at a time.
- On small random Gemma 3 (a sliding window shorter than the prompts), Granite
  and Qwen3 models, batched scores were within 4e-06 of one row at a time.
- gemma-4-E2B was not run here. In its verify for "Every family on emotion"
  (on CUDA) every way of passing the cache missed uncached scoring by 34.8
  nats, because its forward soft-caps the logits and its bundle does not, so
  it was scored with no cache. The script does not batch without a cache, so
  by the code it scores one row at a time as before; that is not measured.
- On MPS, an experiment script scored the 300 gemma rows at 29.5 ms a row in
  batches of 16, 16.3 in batches of 64 and 14.7 in batches of 128, within
  8.3e-05 of the CPU. The next section is the reference wired onto MPS.
- Not measured: FunctionGemma and gemma-4-E2B, whose checkpoints are gated, and CUDA.
- The M5 Pro's CPU has SME2, and the runtime's scores above were taken on it at
  four threads. On such a CPU Google's litert-lm 0.18.0 wheel gives results that
  depend on the thread count (XNNPACK #11789). Checked 2026-11-01 on the same Mac
  with this decision's `dynamic_wi8_afp32` bundle and 50 of its held-out rows:
  at four threads the scores repeated run to run and differed from one thread's
  by up to 0.481 nats a token on 12 of the 50 rows, and no top option changed;
  one thread gave, bit for bit, the scores of a run with SME hidden from the
  process. A float32 twin of an emotion decision, scored as the twin check
  scores it, varied at four threads by up to 2.5e-05 nats run to run, under the
  1e-03 twin tolerance. The 300-row agreement and mean KL above were not
  measured again at one thread. `verify` now runs LiteRT-LM on one thread on
  such a CPU.

### The decision reference on MPS

On a Mac whose training environment's torch reaches MPS, `verify` runs a
decision's float reference there, 64 rows a batch, under the memory policy
`evaluate` uses; a reference that runs out of MPS memory, or stops on an
operation MPS does not implement, is scored again on the CPU. Measured
2026-10-31 on an M5 Pro with 64 GB, on the emotion decision above
(gemma-3-270m-it, LoRA, the `dynamic_wi8_afp32` bundle): the same verify,
`--calibration --engine-rows 300 --threads 4`, no float twin, one run after
another. The first pair ran the first version of the change; the second ran
it as committed, with a third run whose MPS limit was set too low on purpose
(`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.01`, 531 MB).

| run | reference on | rows a batch | batches | reference | verify wall | user CPU |
|---|---|---|---|---|---|---|
| first pair | CPU | 16 | 250 | 104.0 s | 145 s | 607 s |
| first pair | MPS | 64 | 63 | 73.3 s | 118 s | 128 s |
| second | CPU | 16 | 250 | 160.3 s | 204 s | 860 s |
| second | MPS | 64 | 63 | 69.4 s | 115 s | 133 s |
| second, 531 MB limit | MPS, then CPU | 16 | 250 | 157.4 s on the CPU | 204 s | 883 s |

- Every run passed with the same agreement (0.9967 top option, 0.9933
  answer) and the same accuracies. MPS against the CPU moved the fit by
  2.0e-07 in temperature (1.2838769 against 1.2838767) and 1.9e-06 in the
  abstain threshold; mean KL to the runtime 3.938340e-04 against 3.938337e-04.
- The run under 531 MB stopped on MPS when the model was moved there
  (`MPS backend out of memory ... max allowed: 530.84 MB`), was scored again on
  the CPU, and gave the CPU run's fit to the last digit.
- The CPU reference took 104.0 s in one run and 160.3 s in the other, with
  load averages of 2 to 8 from other work on the Mac; the MPS reference took
  73.3 s and 69.4 s.
- Under litetune's budget (27.5 GB here), torch's MPS counters read at most
  2.57 GB allocated to tensors and 9.3 GB held by the driver, cached blocks
  included, over 368 readings: after loading the model, after each batch's
  prompt forward, at each chunk's log-probabilities and after each batch.
  Between readings they were not read, so these are not peaks.
- Not measured: other families, a Mac with less memory, a float twin on MPS.
- The runtime's scores in these runs, and so the agreement and KL, are the M5
  Pro's SME2 CPU at four threads; the last bullet of [The reference, sixteen rows at a time](#the-reference-sixteen-rows-at-a-time) says
  what that changed on 50 rows. The reference's MPS-against-CPU figures are
  torch's and are not affected.

### Limitations carried by the decision numbers

- One training run per task and epoch count, on one model, one recipe and the
  CPU backend of one CPU model; on the other families, one task, emotion. One
  phone, for three of the tasks, above.
- The temperature, and for emotion the threshold, were fitted on the
  reference's calibration scores and are applied to the runtime's.
- The runtime scored 300 of each task's held-out rows. The reference scored
  every one of them: 2,000, 784, 1,821 and 2,210.

### The abstain threshold, certified

Without out-of-scope calibration rows, verify used to set the threshold at the
lowest top probability whose answered calibration rows erred at most 5 %, and
then failed it when the held-out rows' 95 % lower bound on that error was above
5 %. Now the threshold is certified (Learn then Test, arXiv 2110.01052): the
temperature is fitted on 30 % of the in-scope calibration rows, and on the
other 70 % a fixed-sequence test starts at the threshold that answers half of
the rows that can answer and moves down while the exact binomial 95 % bound on
the error stays within 5 %. Learn then Test proves its 95 % for a grid of
thresholds fixed in advance; here the grid is the certification rows' own top
probabilities, chosen without reading their labels, and the rate the table
gives under "above budget" is measured, not derived. A share with no row whose target loses or wins
narrowly gives no temperature (its NLL is lowest at the bottom of the grid)
and takes temperature 1, the scores' own scale. With nothing certified, verify
fails with "no certifiable threshold". Since 0.12.4, when the least confident
row that can answer is certified too, the threshold is 0 and no in-scope answer
abstains on its probability; the table below was simulated before that change.

Both rules, measured by resampling the reference option scores of the
2026-10-15 option-scoring run (emotion 4,000 rows, ABCD 2,007, CLINC150 7,500,
all in scope; the scores are not in this repository) with
`scripts/abstain_gate_sim.py`, which calls litetune's own `calibration.fit`:
2,000 draws of calibration and held-out rows, seed 0, the pool rows outside
calibration standing in for the population. "Above budget" is the share of
draws whose threshold errs on more than 5 % of those rows, with a 95 % Monte
Carlo interval; a draw with no threshold cannot be above it. "Held-out
answered" is the mean over the draws that found a threshold; every other column
is a share of all 2,000 draws.

| pool, calibration / held-out | rule | no threshold | held-out answered (draws with a threshold) | held-out check fails | above budget |
|---|---|---|---|---|---|
| emotion, 500 / 1,000 | before | 0 | 0.947 | 0.163 | 0.489 [0.468, 0.511] |
| | certified | 0 | 0.891 | 0.005 | 0.030 [0.023, 0.038] |
| ABCD, 500 / 1,000 | before | 0 | 0.900 | 0.163 | 0.468 [0.446, 0.489] |
| | certified | 0.074 | 0.800 | 0.005 | 0.038 [0.031, 0.048] |
| CLINC150, 500 / 1,000 | before | 0 | 0.894 | 0.173 | 0.516 [0.495, 0.538] |
| | certified | 0.263 | 0.768 | 0.009 | 0.033 [0.026, 0.041] |
| ABCD, 240 / 600 | before | 0 | 0.898 | 0.180 | 0.463 [0.441, 0.485] |
| | certified | 0.551 | 0.714 | 0.002 | 0.015 [0.011, 0.021] |

- The rule before put the threshold on the budget's edge: it was above budget
  in about half the draws, and the held-out check failed 16–18 % of them, so a
  model passed or failed by the luck of its split.
- Where it found one, the certified threshold answered 5.6 to 12.6 points fewer
  held-out rows at 500 calibration rows; it found none in 7.4 % of the ABCD and
  26.3 % of the CLINC150 draws.
- With 240 calibration rows, the size of banking77's split, 55 % of the ABCD
  draws certified nothing.
- The 24 emotion runs of *Seven projections by default* (below), whose
  reference error on answered held-out rows was 0.046–0.077, all used the same
  calibration and held-out split, so whether that split was unlucky cannot be
  told from them.

## EmbeddingGemma 2: a decider fine-tuned and grafted into Google's file

`tune --model google/embeddinggemma-2` fine-tunes the text tower for one
decision, and `convert litertlm` writes the result into Google's own
`embeddinggemma-2-text-270m.litertlm`
(litert-community/embeddinggemma-2-text-270m-litert-lm, revision `9be6e8b9`,
164,626,432 bytes) in place of Google's weights: we found no published path
from a PyTorch checkpoint to an EmbeddingGemma 2 `.litertlm` as of October 2026
(litert-torch's `embedding_gemma` example converts the first EmbeddingGemma to
a bare `.tflite`, and its Hugging Face export has no embedding task). The
application uses
the file through flutter_edge_ai's `EmbeddingModel.createDecider`, which
embeds every input behind `task: sentence similarity | query: ` and answers
with the option whose centroid of examples is nearest. Every number below was
taken on a 32-vCPU Linux machine, Intel Xeon @ 2.20GHz, with LiteRT-LM 0.18.0's
`EmbeddingEngine` on the CPU backend against sentence-transformers 6.1.0 in
float32 (torch 2.9.1, transformers 5.19.0). The measurements were driven by
scripts outside this repository (`graft_s2.py`, `train_s5.py`, `emb_s5.py`,
`eval_s5.py`); litetune's own code is what the last subsection measures.

### The graft

Everything in this subsection was embedded behind
`task: classification | query: `, the prefix the first experiments used, not
the decider's; the next subsection uses the decider's.

- Google's file holds the text tower as two TFLite sections, an embedder (a
  262,144×512 table) and a text encoder with six signatures, one per input
  length. Its 219 two-dimensional weights are int4, one scale per output row,
  symmetric, and map one to one by name onto the Hugging Face checkpoint
  (`google/embeddinggemma-2` at `914f7f89`). One of them carries a folded
  constant of 1/512. The RMSNorm weights are inline float32 constants, each
  shared by the six signatures and placed by tracing it back through the
  graph: 170 of them take the checkpoint's norms, and two belong to a value
  norm that has no weight in the checkpoint and are left as Google wrote them.
- Google's weights read out and written back by the graft reproduce Google's
  file to a mean cosine of 0.9993 (all int4) and 0.9987 (an int8 encoder with
  the embedder in int4) on 200 texts, so the writer loses nothing beyond
  re-rounding.
- The base checkpoint grafted in int8 is 0.9975 (mean cosine) from
  sentence-transformers; Google's own file is 0.9690. Grafted in int4 without
  quantization-aware training it is 0.9451 (that run kept Google's norms;
  with the checkpoint's own, 0.9382): four bits cost the base model's vectors
  more than Google's file does.
- Fine-tuned on emotion (six labels, 16,000 rows; a Linear-GELU-Linear head on
  the sentence embedding, cross-entropy + Brier, the head discarded) the
  centroid and linear accuracies on 2,000 test rows were:

  | embeddings | centroid | linear |
  |---|---|---|
  | Google's file | 0.6035 | 0.7435 |
  | fine-tuned, float32 | 0.9325 | 0.9295 |
  | fine-tuned, int8 graft (300,089,344 bytes) | 0.9330 | 0.9300 |
  | fine-tuned, int4 graft, no QAT (164,626,432 bytes) | 0.9330 | 0.9340 |
  | QAT, int4 graft | 0.9335 | 0.9325 |

  Quantization-aware training added nothing measurable there. int4 still moves
  the vectors: mean cosine 0.960, minimum 0.687, to the float32 fine-tune.
- A soft-margin triplet loss tried first collapsed: its loss settled at ln 2
  and its linear probe answered the largest label.
- Of the 173 inline float32 constants of a norm's length in the text encoder's
  1,458 subgraphs, 172 are those norms; the remaining one is read by a
  multiplication inside the composites' decompositions and runs geometrically
  from 1.06e-6 to 1.0, a table of inverse frequencies, not a norm.
- Four engine processes sharing one model file failed with XNNPack's "could not
  verify buffer list mapping": the runtime writes its weight cache beside the
  model unless given a directory. `verify` gives each run a directory of its
  own.

### Many labels

The same recipe with the decider's prefix on every text, on banking77 (77
labels, 10,003 training and 3,080 test rows) and CLINC150's in-scope intents
(150 labels, 15,000 and 4,500), accuracy on the test rows; the k-shot centroid
is fitted on k rows per label, five seeded draws, the same rows for every
embedding:

| banking77 | all rows | k=5 mean | k=10 mean | linear | cosine to float32, mean / min |
|---|---|---|---|---|---|
| Google's file | 0.9110 | 0.8801 | 0.8951 | 0.9364 | |
| fine-tuned, float32 | 0.9341 | 0.9322 | 0.9345 | 0.9367 | |
| int8 | 0.9341 | 0.9311 | 0.9343 | 0.9377 | 0.9993 / 0.9923 |
| int4 | 0.9321 | 0.9294 | 0.9318 | 0.9344 | 0.9693 / 0.8612 |

| CLINC150 | all rows | k=5 mean | k=10 mean | linear | cosine to float32, mean / min |
|---|---|---|---|---|---|
| Google's file | 0.9487 | 0.9138 | 0.9372 | 0.9660 | |
| fine-tuned, float32 | 0.9680 | 0.9682 | 0.9676 | 0.9693 | |
| int8 | 0.9684 | 0.9679 | 0.9674 | 0.9696 | 0.9994 / 0.9957 |
| int4 | 0.9662 | 0.9666 | 0.9659 | 0.9693 | 0.9754 / 0.8876 |

- int4 cost 0.0027 (banking77) and 0.0017 (CLINC150) of the 10-shot centroid's
  accuracy, int8 0.0002 on both; no interval was computed for these (litetune's
  `verify` computes a paired one). So `convert litertlm` writes int4 by default.
- An int4 encoder with an int8 embedder (231,735,296 bytes) scored within
  0.0007 of int4 on the 10-shot centroid on both (within 0.0013 on every
  decider), and is not offered.
- The fine-tune gains most where the decider has few examples: +0.0521 and
  +0.0544 at k=5, +0.0394 and +0.0304 at k=10. With a linear layer on every
  training row the gain is 0.0003 and 0.0033.
- int4 moves the vectors (minimum cosine 0.86 to 0.89), so a decider
  threshold set on one file may not carry over to another. Carrying one over
  was not measured (the next subsections fit each file's own), nor were tasks
  that read distances directly, retrieval among them.
- Training took 2,880 s (banking77) and 3,189 s (CLINC150) on the 32 vCPUs,
  in float32. Nothing was trained on a GPU.
- These are the datasets' own test rows, not a `prepare` split: 7 of
  banking77's 3,080 and 2 of CLINC150's 4,500 repeat a training text, each with
  the same label. Dropping them moves each accuracy above by at most 0.0021
  (banking77) and 0.0005 (CLINC150), and a difference between two of them by at
  most 0.0023 and 0.0005. Per-row results were not kept. The conclusions above
  rest on larger differences, except the int4-with-int8-embedder comparison
  (within 0.0007 and 0.0013), which could read up to that much wider.

### litetune end to end

litetune's own stages, `prepare` → `tune` → `convert` (int8 and int4) →
`verify --with-base`, on banking77 through `prepare`'s split: 9,158 training
and 2,617 held-out rows (so not the official split the previous subsection
used, and not the same numbers).
All six stages exited 0. `tune` took 2,347 s.

| embeddings | all rows | k=5 mean | k=10 mean | linear | cosine to float32, mean / min |
|---|---|---|---|---|---|
| Google's file | 0.9270 | 0.8936 | 0.9137 | 0.9534 | |
| fine-tuned, float32 | 0.9316 | 0.9300 | 0.9312 | 0.9389 | |
| int8 file | 0.9308 | 0.9299 | 0.9314 | 0.9392 | 0.9993 / 0.9869 |
| int4 file | 0.9289 | 0.9260 | 0.9276 | 0.9400 | 0.9688 / 0.7768 |

- Both files passed `verify`'s gate. The conversion cost on the 10-shot centroid
  decider was -0.0002 for int8 (per draw 0 to -0.0011, intervals up to
  ±0.0021) and +0.0037 for int4 (per draw +0.0019 to +0.0050, intervals about
  ±0.004). Three of the five int4 draws resolve the cost as above zero; every
  draw's upper bound is under 0.01.
- The held-out split shares 3 of its 2,617 prompts with the training rows, as
  `prepare` split rows one by one before 0.12.3 (each differs from its training
  copy only in whitespace, and has the same label). Both files were verified
  again without them (2,614 rows) under this run's litetune 0.6.0 and under
  0.12.3: in every draw of both files the reference and the file answered all
  three right, so no draw's discordant count, net difference or resolved flag
  changes, and each accuracy moves by at most 0.0001. That re-run, on a 64-vCPU
  Intel Xeon @ 2.80GHz, did not reproduce this run's files' answers on the same
  2,617 rows, though it reproduced the reference's draw for draw: the int4 cost
  there was +0.0031 ±0.0041, +0.0053 ±0.0040, +0.0038 ±0.0040, +0.0046 ±0.0035 and
  +0.0019 ±0.0039, so two of the five draws resolve, not three, and the int8
  cost 0 to -0.0011, none resolved. litetune 0.6.0 (LiteRT-LM 0.18.0) and 0.12.3
  (0.20.0) gave the same numbers there, draw for draw; which property of the
  machine moves the files' answers was not isolated. Every draw's upper bound
  stayed under 0.01, so both gates pass on both machines. The sections below
  that use these 2,617 rows carry the same 3.
- The files' gain over Google's at k=10 was +0.0177 (int8) and +0.0138
  (int4), the float32 fine-tune's +0.0175. With a linear layer on every training row Google's file scored
  higher than the fine-tune, 0.9534 against 0.9389.
- `verify` embedded the file and Google's side by side, each at 4 threads, on
  11,775 texts: 47 minutes for int8 and 35 for int4 from start to exit, where
  the previous run, one side after another, took 76 and 62. Per text the
  int4 file took a median 135.8 ms and Google's 134.2 ms; the int8 file 196.3
  ms beside Google's 134.3 ms.
- The int4 file's 10-shot draws equal the previous run's, draw for draw. The
  int8 file's 10-shot mean moved from 0.9318 to 0.9314; between the two runs
  int8 codes changed to stop at -127, as TFLite's quantization specification
  has them, instead of -128, and nothing else in the int8 path changed that
  the int4 path did not share.

### CLINC150, from the published package

The same stages run from litetune 0.7.0 as installed from PyPI, on CLINC150's
in-scope intents (150 options) through `prepare`'s split: 13,650 training and
3,900 held-out rows. All six stages exited 0; `tune` took 3,241 s.

| embeddings | all rows | k=5 mean | k=10 mean | linear | cosine to float32, mean / min |
|---|---|---|---|---|---|
| Google's file | 0.9592 | 0.9298 | 0.9493 | 0.9787 | |
| fine-tuned, float32 | 0.9792 | 0.9796 | 0.9791 | 0.9803 | |
| int8 file | 0.9790 | 0.9796 | 0.9792 | 0.9808 | 0.9994 / 0.9913 |
| int4 file | 0.9764 | 0.9770 | 0.9765 | 0.9787 | 0.9749 / 0.8574 |

- Both files passed: a conversion cost of -0.0001 (int8) and +0.0026 (int4)
  on the 10-shot centroid decider, every draw's upper bound under 0.01. The
  files' gain over Google's at k=10 was +0.0299 (int8) and +0.0272 (int4).

### Abstention, as the app calibrates it

The app's `createDecider` abstains by default: `EmbeddingDeciderCalibration.crossFit`
(keep 0.95) fits a threshold on the options' own examples and refuses a request
whose best cosine is below it. `verify` now fits it the same way on each draw's
k examples. Measured again on the files of the two runs above (the same rows,
five draws), at k=10; every held-out row is in scope:

| banking77 | answered | right when answered | answered and right | right, answering every row |
|---|---|---|---|---|
| Google's file | 0.9558 | 0.9268 | 0.8857 | 0.9137 |
| fine-tuned, float32 | 0.9068 | 0.9702 | 0.8798 | 0.9312 |
| int8 file | 0.9086 | 0.9698 | 0.8812 | 0.9314 |
| int4 file | 0.9094 | 0.9660 | 0.8784 | 0.9276 |

| CLINC150 | answered | right when answered | answered and right | right, answering every row |
|---|---|---|---|---|
| Google's file | 0.9581 | 0.9594 | 0.9192 | 0.9493 |
| fine-tuned, float32 | 0.9082 | 0.9948 | 0.9035 | 0.9791 |
| int8 file | 0.9081 | 0.9948 | 0.9034 | 0.9792 |
| int4 file | 0.9061 | 0.9942 | 0.9008 | 0.9765 |

- With the fine-tune the decider answers fewer requests and is right on more
  of those it answers: 0.97 against 0.93 on banking77, 0.99 against 0.96 on
  CLINC150. Of all requests, the share answered and right is about the same
  on banking77 (0.878–0.886) and lower with the fine-tune on CLINC150
  (0.901–0.904 against 0.919).
- Google's file answers 0.956 and 0.958 of the held-out requests, close to the
  0.95 the calibration keeps; the fine-tune answers about 0.91 on both. The
  examples the threshold is fitted on are training rows, which the fine-tune
  was trained on, and the threshold sits high against the scores of the
  held-out requests; that is consistent with the examples scoring higher
  against their centroids than requests the fine-tune has not seen, which the
  next section tests. In absolute terms the fine-tune's thresholds were lower than
  Google's on banking77 (about 0.82 against 0.89) and about the same on
  CLINC150 (0.88–0.89 against 0.88).
- At k=5 the pattern is the same on both tasks.
- Out-of-scope requests were not in the rows, so how many of those the
  threshold refuses is not measured here; the next section measures it on
  CLINC150. No option had a description, which the app would add as one more
  input and which changes the folds. `verify` reports these numbers and does
  not gate on them.

### Which calibration, with a fine-tuned file

Besides `none`, the app offers three calibrations: `crossFit` with a chosen keep,
`fromLabelled` (a threshold fitted on labelled requests to an error budget),
and `minSimilarity` (a fixed threshold; the app documents 0.875 for Google's
int4 file). Measured on the int8 files and Google's file of the two runs
above, embedded again, at k=10 examples from the training rows, five draws.
`fromLabelled` was fitted on the run's calibration split (rows never trained
on, all in scope: the app accepts only labels that are options) with a 0.05
budget. On CLINC150, out-of-scope requests are its 1,000 test `oos` rows.
This embedding run's numbers for the default `crossFit` differ from
[Abstention, as the app calibrates it](#abstention-as-the-app-calibrates-it) by up to 0.002.

| banking77 | calibration | answered | right when answered | answered and right |
|---|---|---|---|---|
| fine-tuned | crossFit 0.95 | 0.9067 | 0.9701 | 0.8796 |
| fine-tuned | crossFit 0.98 | 0.9541 | 0.9557 | 0.9118 |
| fine-tuned | crossFit 0.99 | 0.9744 | 0.9471 | 0.9228 |
| fine-tuned | minSimilarity 0.875 | 0.8389 | 0.9802 | 0.8223 |
| fine-tuned | fromLabelled 0.05 | 0.9695 | 0.9499 | 0.9209 |
| Google's file | crossFit 0.95 | 0.9570 | 0.9263 | 0.8864 |
| Google's file | crossFit 0.98 | 0.9814 | 0.9194 | 0.9023 |
| Google's file | minSimilarity 0.875 | 0.9880 | 0.9175 | 0.9065 |
| Google's file | fromLabelled 0.05 | 0.8029 | 0.9545 | 0.7663 |

| CLINC150 | calibration | answered | right when answered | answered and right | out of scope refused |
|---|---|---|---|---|---|
| fine-tuned | crossFit 0.95 | 0.9083 | 0.9949 | 0.9036 | 0.9714 |
| fine-tuned | crossFit 0.98 | 0.9470 | 0.9918 | 0.9392 | 0.9500 |
| fine-tuned | crossFit 0.99 | 0.9644 | 0.9894 | 0.9542 | 0.9210 |
| fine-tuned | minSimilarity 0.875 | 0.9274 | 0.9934 | 0.9213 | 0.9668 |
| fine-tuned | fromLabelled 0.05 | 1.0000 | 0.9791 | 0.9791 | 0.0988 |
| Google's file | crossFit 0.95 | 0.9579 | 0.9588 | 0.9185 | 0.9062 |
| Google's file | crossFit 0.98 | 0.9841 | 0.9542 | 0.9390 | 0.8250 |
| Google's file | minSimilarity 0.875 | 0.9754 | 0.9560 | 0.9325 | 0.8676 |
| Google's file | fromLabelled 0.05 | 0.9939 | 0.9512 | 0.9454 | 0.5140 |

- With examples the fine-tune was not trained on (six per option from the
  calibration split, the most its smallest option has), the default
  `crossFit` 0.95 answered 0.9505 of banking77 and 0.9433 of CLINC150, against
  0.9067 and 0.9083 with training examples; Google's file answered 0.9537 and
  0.9649. The examples differ in k as well as in source, but the result is
  what the training-row explanation above predicts.
- The fine-tuned file at `crossFit` 0.98 against Google's file at the default:
  on CLINC150, answered and right 0.9392 against 0.9185, out of scope refused
  0.9500 against 0.9062; on banking77, answered and right 0.9118 against
  0.8864. Raising keep on Google's file to 0.98 refused 0.8250 of out-of-scope
  requests.
- `fromLabelled` on in-scope requests alone refused 0.0988 (fine-tuned) and
  0.5140 (Google's file) of out-of-scope requests: when the decider errs less
  than the budget on in-scope requests, the threshold it fits can be as low as
  answering everything.
- `minSimilarity` 0.875 answered 0.8389 of banking77 with the fine-tuned file:
  a threshold set for Google's file does not carry over.
- Out-of-scope requests were measured on CLINC150 only, at k=10 only, without
  option descriptions.

## bge-small-en-v1.5: a decider fine-tuned and exported

`tune --model BAAI/bge-small-en-v1.5` (revision `5c38ec7c`, a 33M-parameter BERT encoder with
384-wide vectors, CLS pooling and normalisation as its `modules.json` declares) with
EmbeddingGemma 2's recipe and decider prefix, then `convert litertlm` and `convert onnx` in fp32,
fp16, int8 and int4, and `verify` of every file on a Mac's CPU and GPU. Measured 2026-12-25 on
an Apple M5 Pro (18 cores, 64 GB), on the same
banking77 split as *litetune end to end* above: 9,158 training and 2,617 held-out rows, 77
labels, the decider's prefix on every text. `tune` and `verify`'s reference ran in float32 on the
Mac's GPU (MPS), `convert`'s reference in float32 on the CPU, with torch 2.15.0, transformers
5.27.1 and sentence-transformers 6.3.0; the `.litertlm` files were built with litert-torch
0.11.1, litert-lm-builder 0.21.0 and litert-quantizer 0.12.0 and run on LiteRT-LM 0.21.0's
`EmbeddingEngine`; the ONNX files were exported with torch 2.16.0 (opset 18) and run on
onnxruntime 1.32.0, with the `onnxruntime-ep-webgpu` 0.6.0 plugin for the GPU. Every `tune`,
`convert` and `verify` below exited 0.

- `tune` took 369.0 s, two epochs (354.7 s of training); the throwaway head scored 0.9075 on the
  held-out rows. It trains at 128 tokens and writes the checkpoint's tokenizer with no
  truncation and a `model_max_length` of 512, the model's own limit.
- `convert litertlm` of the four precisions took 476.3 s, 398.2 s of it the int4 recipe, which
  is GPTQ's arithmetic (302.5 s), the GPTQ encoder's export (71.3 s), quantizing, packing and
  parity; `convert onnx` took 32.6 s. The Mac ran other jobs at the same time (a load average
  of 29 at one reading after `convert litertlm`), so these and the times below are not a
  benchmark; the previous run of the same converts took 276.5 s and 32.4 s.
  Before writing, each file embedded 256 held-out texts against
  sentence-transformers' vectors of the checkpoint (least / mean cosine):

  | precision | `.litertlm` bytes | cosine | ONNX bytes | cosine |
  |---|---:|---|---:|---|
  | fp32 | 135,987,200 | 0.99999999999895 / 0.99999999999959 | 132,988,974 | 0.99999999999897 / 0.99999999999962 |
  | fp16 | 70,200,461 | 0.99999988 / 0.99999994 | 66,657,801 | 0.99999988 / 0.99999994 |
  | int8 | 40,419,328 | 0.997679 / 0.999343 | 71,953,175 | 0.999666 / 0.999869 |
  | int4 | 21,807,104 | 0.976959 / 0.996052 | 36,145,202 | 0.969162 / 0.986531 |

  The ONNX int8 file is larger than fp16 because its token table, which a Gather reads, stays
  float32; LiteRT's int8 and int4 quantize the table too. Every file held all 72 encoder
  weights in its precision's type (float32, float16, 8-bit, 4-bit; counted once per buffer in
  the `.litertlm`, whose six signatures share them). Every vector each file gave, before
  anything normalised it again, was within 6.0e-7 of unit length (the gate allows 0.001); the
  `.litertlm` ran with the engine asked not to normalise. The ONNX graph run on a right-padded
  batch of 8 texts of 8 token lengths, 17 to 24 (28 padding tokens), gave one vector per text,
  at a cosine of at least 0.99986 to each text alone, at every precision.
- The input limit: each file embedded a long input of 300 tokens, prefix and special tokens
  included, decoded from the held-out texts' token ids, at a cosine to sentence-transformers'
  vector of the whole text of 1.000000 (fp32 and fp16), 0.999377 (`.litertlm` int8), 0.999917
  (ONNX int8), 0.994940 (`.litertlm` int4) and 0.984652 (ONNX int4). An input of 600 tokens,
  past the 512 positions, every file refused with the error `convert` requires of its runtime:
  LiteRT-LM's `LiteRtLmError` "Input sequence length (600) exceeds maximum supported signature
  length (512)", onnxruntime's `InvalidArgument` "invalid expand shape" at an `Expand` of a
  [1, 512] constant to the input's shape. The checkpoint the first run of this section trained
  had kept the
  training's 128-token truncation in its `tokenizer.json`, which a runtime reading that file
  would have applied without a word; no held-out or training text of this split is longer than
  105 tokens (`verify`'s reference counts them), so it cut no text measured in this section.
- The `.litertlm` int4 encoder weights are GPTQ's: 72 weights, 256 training rows (5,937
  tokens), a weighted error of 52.9 against rounding's 238.1, and all 72 read back from the file
  equal to GPTQ's. Its LayerNorms' scale and shift are folded into the next weight first (the
  converter folds them, and GPTQ's values would otherwise be re-rounded off its grid); the
  folded float model was within a cosine of 0.99999999999908 of sentence-transformers.
- The ONNX int4 is rounded to nearest. Two exports of the same checkpoint gave the same four
  ONNX files byte for byte; the `.litertlm` files differ in bytes between two builds, as every
  builder pack does.

`verify` of each file against the float fine-tune, the 10-shot centroid decider over five
seeded draws; the reference scored 0.8929 (k=10 mean), 0.8945 (every training row's centroid)
and 0.9209 (a linear layer on every training row):

| file | precision | backend | status | k=10 mean | cost per draw | largest upper bound | draws resolved | all rows | linear | cosine to float, mean / min | ms per text | wall s |
|---|---|---|---|---:|---|---:|---|---:|---:|---|---:|---:|
| `.litertlm` | fp32 | CPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 11.1 | 187 |
| `.litertlm` | fp32 | GPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 7.46 | 162 |
| `.litertlm` | fp16 | CPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 13.01 | 228 |
| `.litertlm` | fp16 | GPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 5.47 | 132 |
| `.litertlm` | int8 | CPU | passed | 0.8917 | 0.0000 to +0.0031 | 0.0052 | 1 of 5 | 0.8938 | 0.9201 | 0.999366 / 0.996182 | 6.63 | 124 |
| `.litertlm` | int8 | GPU | passed | 0.8932 | -0.0008 to +0.0004 | 0.0018 | 0 of 5 | 0.8945 | 0.9201 | 0.999851 / 0.999542 | 7.25 | 161 |
| `.litertlm` | int4 | CPU | passed | 0.8893 | +0.0004 to +0.0057 | 0.0096 | 3 of 5 | 0.8934 | 0.9194 | 0.996145 / 0.976959 | 13.86 | 286 |
| `.litertlm` | int4 | GPU | passed | 0.8896 | 0.0000 to +0.0061 | 0.0099 | 3 of 5 | 0.8945 | 0.9171 | 0.996464 / 0.978444 | 6.39 | 145 |
| ONNX | fp32 | CPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 19.95 | 364 |
| ONNX | fp32 | WebGPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 11.58 | 205 |
| ONNX | fp16 | CPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 15.18 | 285 |
| ONNX | fp16 | WebGPU | passed | 0.8929 | 0 | 0.0011 | 0 of 5 | 0.8945 | 0.9209 | 1.000000 / 1.000000 | 9.91 | 187 |
| ONNX | int8 | CPU | passed | 0.8932 | -0.0008 to +0.0004 | 0.0021 | 0 of 5 | 0.8949 | 0.9198 | 0.999870 / 0.999566 | 6.49 | 155 |
| ONNX | int8 | WebGPU | passed | 0.8927 | -0.0004 to +0.0008 | 0.0019 | 0 of 5 | 0.8945 | 0.9201 | 0.999945 / 0.999817 | 8.54 | 181 |
| ONNX | int4 | CPU | passed | 0.8906 | -0.0011 to +0.0046 | 0.0091 | 1 of 5 | 0.8953 | 0.9198 | 0.986191 / 0.960307 | 11.72 | 246 |
| ONNX | int4 | WebGPU | passed | 0.8906 | -0.0011 to +0.0046 | 0.0091 | 1 of 5 | 0.8953 | 0.9198 | 0.986191 / 0.960307 | 8.38 | 153 |

The conversion cost is the reference's accuracy less the file's on the same rows; the gate
passes when
every draw's upper 95 % bound is within 0.01. "ms per text" is the candidate's median, one text
at a time; "wall s" is the whole `verify`, the reference included. LiteRT-LM's CPU ran on one
thread (this CPU has SME2, and `verify` takes one thread there; `convert`'s parity ran on the
same), onnxruntime's CPU provider on four. On the GPU rows the kernel showed the candidate's
process at work on the GPU.

- fp32 and fp16 had no discordant row in any draw, in both formats and on both backends.
- int8 passed everywhere. On LiteRT-LM's CPU one draw resolves a cost, +0.0031 ±0.0021, under
  the gate; on its GPU none does: -0.0008 to +0.0004, intervals up to ±0.0018. The ONNX int8's
  draws were -0.0008 to +0.0004 on the CPU and -0.0004 to +0.0008 on WebGPU, intervals up to
  ±0.0018 and ±0.0013, none resolved.
- int4 costs the most, and passed in both formats on both backends. The `.litertlm` int4's
  draws were +0.0057 ±0.0039, +0.0019 ±0.0029, +0.0046 ±0.0038, +0.0057 ±0.0037 and +0.0004
  ±0.0029 on the CPU, largest upper bound 0.0096, and +0.0061 ±0.0038, +0.0019 ±0.0025, +0.0034
  ±0.0033, +0.0050 ±0.0037 and 0.0000 ±0.0028 on the GPU, largest 0.0099: both within the gate,
  the GPU by 0.0001. On the first fine-tune of this section, the same recipe trained again
  before the tokenizer fix, the GPTQ `.litertlm` int4 was inconclusive on the CPU (largest upper
  bound 0.0102) and passed on the GPU (0.0099); rounded to nearest, before GPTQ was added, it
  was 22,855,680 bytes and inconclusive on both backends (k=10 mean 0.8876 on the CPU and 0.8873
  on the GPU, largest upper bound 0.0126 on both). The ONNX int4's draws were +0.0042 ±0.0043,
  +0.0027 ±0.0042, +0.0011 ±0.0044, +0.0046 ±0.0045 and -0.0011 ±0.0034, with the same
  accuracies and cosines to six places on the CPU and on WebGPU; int8's differ between the two.
- `verify` ran each WebGPU session with onnxruntime's CPU fallback off, and the session still
  listed the WebGPU provider after the last text; every ONNX vector, on both backends, was
  within 0.001 of unit length before `verify` normalised it.
- On WebGPU onnxruntime's profiler, on one text, saw each MatMul and MatMulNBits `convert.json`'s
  audit counts in the graph run on the WebGPU provider, as the gate requires: 96 MatMuls in
  fp32 and fp16, 72 MatMulNBits and 24 MatMuls in int8 and int4;
  onnxruntime put 28 other nodes on the CPU (`Unsqueeze` 7, `Concat` 5, `Shape` 3, `Expand` 3
  and eight more kinds).
- `verify` made the ONNX graph's ids from the folder's `tokenizer.json`, the same ids as the
  checkpoint's tokenizer for all 11,775 texts, and checked every file of the folder against the
  sha256 `convert.json` records.

The untuned checkpoint against the fine-tune, both embedded by `verify`'s own reference script
at 512 tokens and scored by its own evaluation (a script outside this repository, since
`--with-base` runs Google's EmbeddingGemma 2 file and is refused for this model), float32 on
MPS:

| embeddings | all rows | k=5 mean | k=10 mean | linear |
|---|---:|---:|---:|---:|
| `BAAI/bge-small-en-v1.5`, untuned | 0.8487 | 0.7720 | 0.8102 | 0.9133 |
| fine-tuned, float32 | 0.8945 | 0.8877 | 0.8929 | 0.9209 |

The fine-tune gained, per draw, +0.1013 ±0.0149, +0.1158 ±0.0148, +0.1257 ±0.0155, +0.1238
±0.0155 and +0.1120 ±0.0146 at k=5; +0.0978 ±0.0139, +0.0929 ±0.0138, +0.0795 ±0.0132, +0.0726
±0.0132 and +0.0707 ±0.0132 at k=10; and +0.0459 ±0.0117 on every training row's centroid,
every one resolved. On the same split EmbeddingGemma 2's float32 fine-tune scored 0.9312 at k=10
and Google's file 0.9137 (*litetune end to end* above), against 0.8929 here.

Not measured here: the files in flutter_edge_ai or on a phone, the application's own tokenizer,
an NPU, CoreML, a Linux or Windows host, and ONNX int4 by GPTQ.

## EmbeddingGemma 2 on a Qualcomm NPU

Measured 2026-10-31. The banking77 fine-tune of *litetune end to end* above, its int8 graft
(300,089,344 bytes), with the text encoder compiled ahead of time for SM8750, run on a
Galaxy S25 Ultra (SM-S938U1, SM8750, Hexagon V79, Android 15).

**How the file was made** (what `convert litertlm --npu` does): the graft's text encoder with its
external weights inline and only Google's four NPU signatures (128, 256, 512 and 1024
tokens), compiled by LiteRT's `apply_plugin_main` with the Qualcomm plugin
(ai-edge-litert 2.3.0, ai-edge-litert-sdk-qualcomm 2.3.0, QAIRT 2.50.0.260828) and
`--qualcomm_enable_weight_sharing=true`, on a 32-vCPU x86-64 Linux machine; packed with the
graft's metadata, tokenizer and embedder byte for byte, in the section order of Google's
Qualcomm file.

| compiled encoder | partitions per signature | QNN context | file | compile |
|---|---|---|---|---|
| int4 graft | 194 (218 int4 FULLY_CONNECTED left on the CPU) | — | 332,988,416 B | 319 s |
| int8 graft, no weight sharing | 1 | 586,875,872 B | 729,006,080 B | 215 s |
| **int8 graft, weight sharing** | **1** | **169,586,688 B** | **311,705,600 B** | **233 s** |
| Google's SM8750 file (base model) | 1 | 112,578,560 B (QAIRT 2.49) | 187,596,800 B | — |

Both int8 compiles leave one QNN context that the four signatures' `DISPATCH_OP`s share; what
tells them apart is its size against the encoder's 136,708,096 weight bytes, 1.24x with
weight sharing and 4.29x without. `convert litertlm --npu` refuses a context larger than 2x, which is
evidence of sharing, not a proof of it. The int4 file's QNN context did not load on the phone
(`Failed to create QNN context: 1002`). SM8650 compiles the same way (224–293 s); its file has not run on a device.

**On the phone**, through LiteRT-LM 0.18.0's EmbeddingEngine C API with the Qualcomm
dispatch built against QAIRT 2.50.0 and Qualcomm's QNN runtime 2.50.0 (the runtime
flutter_edge_ai's `native-v0.18.0-h` release ships), on the 2617 held-out rows and the
4247 training rows the k-shot draws use, behind the decider's prefix. Accuracy is verify's
k-shot centroid decider (five draws); the cost is against the float32 reference, paired.

| side | k=10 mean (min) | k=5 mean | cost, k=10 | cosine to float32, mean / min | ms per text |
|---|---|---|---|---|---|
| float32 reference | 0.9312 (0.9301) | 0.9300 | — | 1 | — |
| **NPU, the int8 file compiled for SM8750** | **0.9316 (0.9308)** | 0.9299 | −0.0004, unresolved in 5 of 5 draws | **0.99961 / 0.99696** | 9.86 |
| NPU, the same graft compiled again by `convert --npu` | 0.9316 (0.9308) | 0.9299 | −0.0004 | 0.99961 / 0.99696 | 9.62 |
| the phone's CPU, the int8 graft, 4 threads | 0.9314 (0.9305) | 0.9302 | −0.0002 | 0.99928 / 0.98907 | 57.6 |
| an x86 CPU, the int8 graft, 4 threads | 0.9312 (0.9301) | 0.9298 | 0.0000 | 0.99927 / 0.98694 | 174 |
| NPU, Google's SM8750 file (base model) | 0.9169 (0.9113) | 0.8974 | +0.0144, resolved in 5 of 5 | — | 6.73 |

The two compiles of the same graft differ in size by 4,096 bytes of QNN context and gave
byte-identical vectors on every one of the 6,864 texts. Google's NPU file against Google's
CPU file on the same texts: cosine 0.787 (mean). Loading took 0.67 s on the NPU and
1.0 s on the phone's CPU; the peak resident memory was 421–423 MiB on the NPU and 511 MiB on
the CPU. No text was longer than 105 tokens, so only the 128-token signature ran.

## EmbeddingGemma 2: `convert --npu` and `verify --backend npu` with no device flags

Measured 2026-12-04, once each, to show that the commands run where they are documented to:
litetune itself on the Windows machine with the Intel NPU, and on a Mac with a Qualcomm phone
that `adb` reaches. The task is small on purpose: six banking77 intents (1,018 rows; 712
training, 204 held out), on which every side scores 0.9902, so the table shows that each
file ran whole on its NPU, not how well a decider does.

- **Panther Lake** (Core Ultra X7 358H, Windows 11, Python 3.12): `prepare`, `tune` (on the
  CPU), `convert --weights int8 --npu PTL` and `verify --backend npu --with-base`, all in one
  litetune install on that laptop, started from a session over `ssh`. The compile took 249 s
  and wrote a 697,597,952-byte file.
- **Lunar Lake** (Core Ultra 7 258V, Windows 11, Python 3.12): `convert --weights int8 --npu
  LNL` and `verify --backend npu` of a checkpoint tuned on a Mac, likewise over `ssh`. The
  compile took 342 s; the file is 693,714,944 bytes. Google publishes no LNL file to compare.
- **SM8750**: the same Mac checkpoint, `convert --weights int8 --npu SM8750` on a Linux x86-64
  machine (one DISPATCH_OP per signature over one QNN context 1.241x the encoder's weights;
  311,721,984 bytes), then `verify --backend npu --with-base` on a Mac with a Galaxy S25
  Ultra (SM-S938U1, Android 15) attached through `adb` beside another phone, picked by
  `ANDROID_SERIAL`. The phone was left with neither runner package nor the run's directory.

| NPU | candidate, k=10 | cost | cosine to float32, mean / min | ms per text | Google's NPU file, k=10 |
|---|---|---|---|---|---|
| Panther Lake | 0.9902 | 0.0000 | 0.99919 / 0.98739 | 12.1 | 0.9951 |
| Lunar Lake | 0.9902 | 0.0000 | 0.99918 / 0.98635 | 14.07 | — |
| SM8750 | 0.9902 | 0.0000 | 0.99967 / 0.99757 | 9.54 | 0.9951 |

On every NPU the runtime showed all four encoder signatures on the NPU and the first text
embedded twice gave the same vector. On Panther Lake the same int8 file on that laptop's CPU
(`verify` without `--backend npu`) took 78.73 ms per text.

## EmbeddingGemma 2 on images: beans

Measured 2026-11-04, once: litetune's own stages, `prepare` → `tune` → `convert`
(int8 and int4) → `verify --with-base`, at litetune commit `c9904df` (unreleased), on
image rows. The decider's inputs are pictures, and the file is Google's
`embeddinggemma-2-text-vision-440m.litertlm`
(litert-community/embeddinggemma-2-text-vision-440m-litert-lm, revision `e301f74d`) with
its text tower replaced by the fine-tune's. It is the first int4 image file litetune has
measured.

**The rows.** AI-Lab-Makerere/beans at revision `27aa014c` (MIT): its train, validation
and test archives pooled, 1,295 JPEG leaf photos, every one 500×500, in three options —
`bean_rust` 436, `angular_leaf_spot` 432, `healthy` 427 — no two the same bytes.
`prepare --heldout-size 300` split them into 865 training, 130 calibration (which the
embedding path does not read) and 300 held-out rows (99, 99 and 102 per option).

**tune** `--vision-tokens 70`, without mirrored copies, on one CUDA device: 110 steps (two
epochs) in 19.8 s, after 49.5 s computing the 1,165 pictures' inputs; 106 s for the stage.
Every picture took 64 soft tokens. The discarded head scored 0.92 on the held-out rows;
that is the head's, not the decider's. **convert** passed both times: int8 523,173,888 bytes,
int4 387,710,976 (the size of Google's file), the four text-tower sections from the graft
and the other seven Google's, every frozen tensor the base's.

**verify** ran on the CPU of the same machine, an Intel Xeon @ 2.20GHz with 12 CPUs, at 8
threads: the reference in float32 through transformers 5.19.0 (torch 2.9.1), the files
through LiteRT-LM 0.18.0's `EmbeddingEngine` from PyPI at 70 vision tokens per image. The
vision encoder takes no thread count in 0.18.0 and was given the CPU backend with its default
thread setting, and the
file and Google's were embedded one after the other. The reference made 64 soft tokens of
every picture, the count `tune` recorded. Nothing litetune reads shows which device the
vision encoder itself ran on.

| embeddings | all rows | k=5 mean | k=10 mean | linear | cosine to float32, mean / min |
|---|---|---|---|---|---|
| Google's 440m file | 0.8467 | 0.8013 | 0.8233 | 0.9300 | |
| fine-tuned, float32 | 0.9300 | 0.9287 | 0.9287 | 0.9400 | |
| int8 file | 0.9300 | 0.9307 | 0.9347 | 0.9367 | 0.9601 / 0.6824 |
| int4 file | 0.9400 | 0.9333 | 0.9413 | 0.9400 | 0.9164 / 0.6438 |

The 10-shot draws, the same five for every side, and the paired differences on them
(conversion cost: reference minus file; gain: file minus Google's):

| side | k=10, per draw | cost per draw | gain over Google's per draw |
|---|---|---|---|
| fine-tuned, float32 | 0.9300, 0.9300, 0.9300, 0.9233, 0.9300 | | |
| int8 file | 0.9400, 0.9333, 0.9367, 0.9300, 0.9333 | -0.0100 ±0.0196, -0.0033 ±0.0173, -0.0067 ±0.0226, -0.0067 ±0.0160, -0.0033 ±0.0173 | +0.1533 ±0.0480, +0.0867 ±0.0453, +0.0967 ±0.0418, +0.0900 ±0.0448, +0.1300 ±0.0485 |
| int4 file | 0.9433, 0.9400, 0.9367, 0.9400, 0.9467 | -0.0133 ±0.0160, -0.0100 ±0.0196, -0.0067 ±0.0207, -0.0167 ±0.0196, -0.0167 ±0.0173 | +0.1567 ±0.0485, +0.0933 ±0.0453, +0.0967 ±0.0428, +0.1000 ±0.0453, +0.1433 ±0.0476 |
| Google's 440m file | 0.7867, 0.8467, 0.8400, 0.8400, 0.8033 | | |

- Both gates were inconclusive. No draw's cost is resolved, and at 300 held-out rows the
  intervals (±0.016 to ±0.023) are wider than the 0.01 threshold: an upper bound above it
  in three of five draws for int8 and one of five for int4. The mean cost was -0.0060
  (int8) and -0.0127 (int4), the files scoring above the float32 fine-tune; the sample
  does not tell that apart from zero.
- The gain over Google's file is resolved in every draw of both: +0.1113 (int8) and
  +0.1180 (int4) on average at k=10. With a linear layer on every training row the files
  scored 0.9367 (int8) and 0.9400 (int4) against Google's 0.9300; no interval was computed
  for the linear decider.
- Four bits moved the vectors further than eight: mean cosine 0.9164 against 0.9601 to the
  float32 fine-tune, minimum 0.6438 against 0.6824.
- Per picture the int8 file took a median 481.9 ms and Google's 495.8 ms; the int4 file
  481.7 ms and Google's 486.7 ms. The reference took 922.5 s (int8 run) and 941.8 s (int4
  run) for the 1,165 pictures. The reference's and Google's accuracies were the same in both
  verify runs, draw for draw.
- Not measured here: 140 vision tokens and mirrored copies. The spliced file through
  flutter_edge_ai on two phones is below (*The same int8 file through flutter_edge_ai on two
  phones*).

### The same int8 file on a Mac's CPU and GPU, and on Windows

Measured 2026-11-04 on one Mac (Apple M5 Pro, 18 cores), the same checkpoint, int8 file
and split as above, with `verify --with-base` at litetune commit `79e2fba` (unreleased),
once on the CPU and once with `--backend gpu`. The checkpoint was tuned before `tune`
recorded the processor files' digests; their digests were added to its `litetune.json`
from the files `tune` saved (the original record is kept beside the run's reports).

On the CPU the text tower was given one thread, as on every Mac with SME2, and the vision
encoder was given the CPU backend with its default thread setting. With `--backend gpu` the
text tower was given the GPU backend (the kernel reported process-wide GPU work) and the
vision encoder was given the CPU backend, where
flutter_edge_ai_litertlm 1.19.0 puts it when the text tower is on the GPU. On this CPU,
which has SME2, both runs embedded the file twice and got the same vectors both times.
Those are the backends given; nothing litetune reads shows which device the vision encoder
itself ran on.

| | k=10 mean | Google's file, k=10 mean | cosine to float32, mean / min | ms per picture, median |
|---|---|---|---|---|
| CPU, Intel Xeon (above) | 0.9347 | 0.8233 | 0.9601 / 0.6824 | 481.9 |
| CPU, Apple M5 Pro | 0.9333 | 0.8287 | 0.9602 / 0.6787 | 172.5 |
| GPU, Apple M5 Pro | 0.9353 | 0.8313 | 0.9586 / 0.6856 | 154.5 |
| CPU, Windows 11 x64, Intel Core Ultra (16 logical CPUs, 8 threads) | 0.9327 | 0.8313 | 0.9608 / 0.7583 | 363.5 |

The float32 reference scored 0.9287 in every run. Every gate was inconclusive for the same
reason as above: at 300 held-out rows no draw's interval (±0.015 to ±0.020) fits under the
0.01 threshold. The GPU computes in the precision LiteRT-LM picks for the file, F16 unless
the file declares otherwise.

The Windows run used litetune at `c493291` installed from a wheel, with Google's file given
as `--base-litertlm`: `--with-base` could not fetch it there, because `verify` provisions the
`export` environment to download it and that environment needs `litert-converter`, which
publishes no Windows wheel. Since #114 `verify` downloads it in the `embed-train` environment; on the same machine
`--with-base` then fetched Google's file itself and gave the same accuracies, draw for draw.

On 2026-11-07 the same Mac ran `verify --with-base --backend gpu` on the same checkpoint
and file at `e0bbf41` (a wheel built from that commit; its sha256 is with the run), which
gave the GPU backend to the vision encoder as well:

| | k=10 mean | Google's file, k=10 mean | cosine to float32, mean / min | ms per picture, median |
|---|---|---|---|---|
| GPU, Apple M5 Pro, text and vision both on the GPU | 0.9467 | 0.8227 | 0.9567 / 0.6563 | 55.8 |

- `verify` passed: the conversion cost was −0.0167 ±0.0196, −0.0167 ±0.0217, −0.0200
  ±0.0226, −0.0200 ±0.0207 and −0.0167 ±0.0196 in the five draws, every upper bound
  under the 0.01 threshold. The file scored above the float32 fine-tune (0.9287) in
  every draw (0.9433 to 0.9500); the cost is negative, not resolved as a gain.
- The kernel reported the process's GPU work, as for the run above.
- The backend recorded for the vision encoder is the one litetune gave the engine; the
  process-wide reading does not show which device ran that encoder itself.
- On the Intel GPUs, through an outside harness, the same file scored 0.9473 and 0.9493
  with the vision encoder given the GPU and 0.9467 with it given the CPU (*The same fine-tune
  on Intel Panther Lake and Lunar Lake*). Why the Mac's score moved from 0.9353 to
  0.9467 was not measured.

### The same fine-tune on a phone's NPU

Measured 2026-11-05 on one Galaxy S25 Ultra (SM-S938U1, SM8750, Android 15): the beans
fine-tune above, its file from `convert --npu SM8750` with the image support that came with
this measurement (unreleased), 503,611,392 bytes. That file is Google's `embeddinggemma-2-text-vision-440m_Qualcomm_SM8750.litertlm` (revision `e301f74d`) with its
text encoder replaced by the int8 graft's, compiled in 278 s (QAIRT 2.50.0, ai-edge-litert
2.3.0, weight sharing; one `DISPATCH_OP` per signature, a 169,582,592-byte QNN context). Its
vision encoder, vision adapter and embedder are Google's, the embedder in four bits where the
CPU file's is the graft's eight.

The phone ran LiteRT-LM 0.18.0's EmbeddingEngine through the C API, with the same libraries
as *EmbeddingGemma 2 on a Qualcomm NPU* above (`native-v0.18.0-h`, QNN runtime 2.50.0), each
picture given as its JPEG bytes at 70 vision tokens, on the 1,165 pictures of the split above.
On the NPU the engine's log shows both encoders dispatched to it: the vision encoder
(`vision_70`, Google's 257 MB QNN context) and the text encoder (`encoder_1x128`, the compiled
one); the vision adapter ran on the CPU (XNNPACK). The CPU file ran on four CPU threads, its
vision encoder given the CPU backend with its default thread setting. Accuracy is verify's
k=10 centroid decider on the
same five draws, computed from the vectors the phone wrote, and paired differences are
`metrics.paired_difference`; there is no float32 reference on this side, so no conversion
cost.

| on the phone | k=10 mean | k=10, per draw | ms per picture, median | peak RSS |
|---|---|---|---|---|
| NPU, the fine-tune's SM8750 file | 0.9367 | 0.9333, 0.9333, 0.9367, 0.9433, 0.9367 | 70.7 | 661 MiB |
| CPU, the fine-tune's int8 file | 0.9300 | 0.9233, 0.9300, 0.9267, 0.9300, 0.9400 | 844.8 | 862 MiB |
| NPU, Google's SM8750 file | 0.8120 | 0.7867, 0.8067, 0.8233, 0.8367, 0.8067 | 68.7 | 609 MiB |

- On the 300 held-out pictures the NPU file's vectors had mean cosine 0.9746 (minimum
  0.8596) to the CPU file's, on the same phone.
- NPU file minus CPU file on the phone, paired per draw: +0.0100 ±0.0173, +0.0033 ±0.0146,
  +0.0100 ±0.0173, +0.0133 ±0.0131, -0.0033 ±0.0173. The fourth is resolved, by 0.0002;
  the other four are not. On the CPU files elsewhere the fine-tune scored 0.9327 to 0.9353
  (above), no paired difference computed against the phone.
- The fine-tune's NPU file minus Google's, paired per draw: +0.1467 ±0.0506, +0.1267
  ±0.0471, +0.1133 ±0.0443, +0.1067 ±0.0423, +0.1300 ±0.0467, resolved in every draw.
  Google's NPU file scored 0.8120, its CPU file 0.8233 on the Xeon and 0.8287 on the Mac.
- Every picture was embedded on all three sides, none refused; each side embedded its first
  picture twice and got the same vector. Loading took 1.14 s (fine-tune, NPU), 1.19 s
  (Google's, NPU) and 1.59 s (CPU).
- Not measured: the other three SoCs `convert litertlm --npu` writes a file for (SM8550, SM8650,
  SM8850), 140 vision tokens on the NPU, and this file through flutter_edge_ai.

### The same fine-tune on Intel Panther Lake and Lunar Lake

Measured 2026-11-05 on two Windows 11 machines, a Panther Lake (Core Ultra X7 358H, Arc B390)
and a Lunar Lake (Core Ultra 7 258V, Arc 140V), with the beans int8 file above and its 1,165
pictures. Nothing here is a litetune stage: `convert --npu` then compiled for Qualcomm only (Intel
PTL and LNL came in 0.10.3), and
these files were built by hand with scripts outside this repository: the text or vision
encoder cut out of the int8 file with its weights inline, every RMSNorm composite inlined
with x scaled by 1/16 before it is squared so the square stays inside float16's range, 776
composites in the text encoder
and 224 in the vision encoder, and compiled by ai-edge-litert 2.3.0's Intel plugin (OpenVINO
2026.3.1) on the machine itself, with weight sharing and `NPUW_ONLINE_PIPELINE=NONE`.

- **Panther Lake:** Google's `embeddinggemma-2-text-vision-440m_Intel_PTL.litertlm` (revision
  `e301f74d`) with its text encoder replaced by the compiled one, the splice litetune does for
  Qualcomm (its splice script, the other six sections Google's byte for byte). Its vision
  encoder is Google's NPU build.
- **Lunar Lake:** Google's repository at `e301f74d` has no Lunar Lake file, so both encoders were compiled for it and
  packed with the int8 file's other sections. LiteRT-LM 0.18.0 refused every picture
  ("No signature found with prefix vision_ and length greater than or equal to 144") until the
  cut vision encoder kept its signatures in the order the int8 file has them, `vision_140`
  first.

The runs went through LiteRT-LM 0.18.0's EmbeddingEngine C API from Python (ctypes), with
flutter_edge_ai's `native-v0.18.0-h` Windows libraries for the CPU and NPU and
`native-v0.18.0-g` for the GPU (the two sets differ only in `LiteRtWebGpuAccelerator.dll`),
each picture given as its bytes at 70 vision tokens, the CPU at four threads. Accuracy is
verify's k=10 centroid decider on the same five draws, from the vectors each run wrote;
paired differences are against the CPU on the same machine (`metrics.paired_difference`).

| | k=10 mean | cosine to the CPU on the 300 held-out pictures, mean / min | resolved against the CPU | ms per picture, median |
|---|---|---|---|---|
| PTL NPU, Google's vision + our text encoder | 0.9347 | 0.9801 / 0.8801 | 0 of 5 draws | 52.7 |
| PTL NPU, both encoders ours | 0.9407 | 0.9779 / 0.7993 | 0 of 5 | 259.8 |
| PTL NPU, Google's file (base model) | 0.8273 | | | 51.1 |
| PTL GPU, vision on the CPU | 0.9467 | 0.9947 / 0.9755 | 1 of 5 (+0.0133 ±0.0131) | 380.9 |
| PTL GPU, vision on the GPU | 0.9473 | 0.9738 / 0.7330 | 0 of 5 | 65.2 |
| PTL CPU | 0.9380 | | | 402.8 |
| LNL NPU, both encoders ours | 0.9347 | 0.9773 / 0.8414 | 0 of 5 | 298.6 |
| LNL NPU, the same without the vision rewrite | 0.9287 | 0.9629 / 0.8184 | 0 of 5 | 297.5 |
| LNL GPU, vision on the CPU | 0.9467 | 0.9947 / 0.9755 | 1 of 5 (+0.0133 ±0.0131) | 332.1 |
| LNL GPU, vision on the GPU | 0.9493 | 0.9730 / 0.7901 | 1 of 5 (+0.0233 ±0.0173) | 94.4 |
| LNL CPU | 0.9380 | | | 369.2 |

- Every picture was embedded on every side, none refused, each side's first picture twice to
  the same vector. The two CPUs gave the same accuracy draw for draw.
- The fine-tune's PTL NPU file scored above Google's in every draw (+0.0767 to +0.1533,
  each resolved).
- Our vision encoder on an NPU took 4.9 times Google's: 259.8 ms against 52.7 on the same
  PTL, with the same text encoder. It was neither weight sharing nor the pipeline setting: 50
  pictures took 259.8 ms per picture compiled without weight sharing and 268.4 ms without
  `NPUW_ONLINE_PIPELINE=NONE`. What differs is the graph. Google's compiled vision encoder is
  two partitions whose bytecode names no float type, only `I8`/`U8`/`I4`/`U4`; ours, cut
  from the int8 file, is 226 partitions
  (the 224 RMSNorm decompositions compiled beside the two signatures), and its bytecode names
  `f32` 911 times and `NPU_USE_NPUW` 226 times.
- On Lunar Lake the GPU with the vision encoder on it was the fastest, 94.4 ms per picture
  against 298.6 on the NPU.
- Not measured: Google's PTL file on Lunar Lake, peak memory, and any of these files through
  flutter_edge_ai.

### The same int8 file through flutter_edge_ai on two phones

Measured 2026-12-04, once per side, on a Galaxy S25 Ultra (SM-S938U1, SM8750, Android 15)
and a Pixel 8a (Tensor G3, Android 15): the beans int8 file above (sha256 `36e54790…` on the
host, 523,173,888 bytes; on each phone only its size was checked, and it matched), unchanged,
in a release-built app on the published flutter_edge_ai 2.8.0, flutter_edge_ai_litertlm 1.22.2
and litertlm_dart 0.20.0+4 (LiteRT-LM 0.20.0, `native-v0.20.0-a`). Each picture went in as
its JPEG bytes at 70 vision tokens, as `verify` gives it. The pictures were the 300 held-out
ones and the 134 training pictures that verify's five k=10 draws pick, 434 in all, so the
10-shot decider below is verify's, draw for draw; the other decider columns above need every
training picture and were not computed.

Two ways in on each phone, and a third on the S25 Ultra only:

- **flutter_edge_ai, CPU:** the public embedding path. `LiteRtEmbeddingBackend(visionTokensPerImage: 70)`,
  the file installed with `installEmbedder().modelFromFile`, `getActiveEmbedder(preferredBackend:
  cpu, supportImage: true)`, `embed(EmbeddingInput.image(bytes))`. The engine's default thread
  count.
- **flutter_edge_ai, `gpu` asked for** (S25 Ultra, first 20 pictures): the same with
  `preferredBackend: gpu`. flutter_edge_ai_litertlm 1.22.2 runs EmbeddingGemma 2 on the GPU on
  Linux x64, Windows x64 and macOS arm64 only (`liteRtLmEmbeddingGpuAbis`); on Android the
  embedder reported `activeBackend` cpu, and its 20 vectors were byte-identical to the CPU
  run's.
- **litertlm_dart, GPU, below flutter_edge_ai's guard:** the internal `LiteRtLmEmbeddingConfig`
  with `gpu: true, visionTowerOnCpu: true`, the configuration flutter_edge_ai_litertlm builds on
  its GPU hosts, which its public path does not build on Android. The engine's log shows all
  1,011 nodes of each text-encoder signature (`encoder_1x128` … `encoder_1x1024`) on the
  OpenCL delegate (`LITERT_CL`) and the vision encoder and adapter on XNNPACK, on both phones.

The host side is `litetune verify` on the same checkpoint, file and split at litetune 0.10.2,
on the Mac above (Apple M5 Pro): the float32 reference on MPS, the file through LiteRT-LM
0.20.0's Python `EmbeddingEngine` on the CPU at one thread (its SME2 rule), embedded twice to
byte-identical vectors. Its work directory was kept to read the vectors; nothing else was
changed. "Agrees with the host" counts held-out pictures where the phone's 10-shot decider
picked the option the host's picked, per draw.

| | k=10 mean | agrees with the host file, per draw (of 300) | agrees with the float32 reference, per draw | cosine to the host file, mean / min | cosine to float32, mean / min | ms per picture, median (p10–p90) | peak RSS |
|---|---|---|---|---|---|---|---|
| host: float32 reference | 0.9287 | | | | | | |
| host: the file, CPU | 0.9247 | | 294, 292, 291, 292, 291 | | 0.9613 / 0.6055 | | |
| S25 Ultra, flutter_edge_ai, CPU | 0.9247 | 300, 300, 300, 300, 300 | 294, 292, 291, 292, 291 | 1.0000 / 1.0000 | 0.9613 / 0.6055 | 657.7 (485.7–665.6) | 1,312 MiB |
| S25 Ultra, litertlm_dart, text on the GPU | 0.9253 | 299, 300, 300, 300, 300 | 295, 292, 291, 292, 291 | 0.9994 / 0.9981 | 0.9617 / 0.6145 | 689.6 (554.7–751.9) | 1,067 MiB |
| Pixel 8a, flutter_edge_ai, CPU | 0.9247 | 300, 300, 300, 300, 300 | 294, 292, 291, 292, 291 | 1.0000 / 1.0000 | 0.9613 / 0.6055 | 807.8 (762.9–828.0) | 995 MiB |
| Pixel 8a, litertlm_dart, text on the GPU | 0.9253 | 299, 300, 300, 300, 300 | 295, 292, 291, 292, 291 | 0.9994 / 0.9980 | 0.9617 / 0.6161 | 994.9 (920.6–1,094.2) | 2,545 MiB |

The cosines are on the 300 held-out pictures; 60 of them are under 0.95 to float32 on every
side, the host file's included.

- On the CPU the phones gave the host file's vectors. The S25 Ultra's and the Pixel's were
  byte-identical to each other, and differed from the host's by at most 1.5e-7 per value as
  each side stored them (the runtime normalizes in float32, `verify` in float64), 3.1e-8 once
  both are normalized in float64; the decider agreed on all 300 rows in
  every draw. Per draw the k=10 accuracy was 0.9233, 0.9233, 0.92, 0.93 and 0.9267 on all three.
- With the text encoder on the GPU the vectors moved by little (cosine 0.9979 or more to the
  host file on both phones; S25 against Pixel, mean 0.99996) and one row's answer changed in
  the first draw. The GPU was not faster: the vision encoder stays on the CPU, and the run took
  5 % longer per picture on the S25 Ultra and 23 % longer on the Pixel, whose peak memory went
  from 995 to 2,545 MiB. Nothing crashed on either GPU.
- On the S25 Ultra's CPU the time per picture rose during the run, from about 440 ms on the
  first pictures to about 660 ms on the last; the Pixel went from about 710 to 830 ms. Why was
  not measured. The November C-API harness on the same phone model took a median 844.8 ms at
  four threads.
- `getActiveEmbedder` returned after 577 ms (S25 Ultra) and 958 ms (Pixel),
  the internal GPU engine after 2,586 and 5,454 ms. Each side embedded its first picture twice
  to the same vector.
- The file's own accuracy moved between the two Mac runs. `verify` scored the file 0.9333 at
  `79e2fba` on LiteRT-LM 0.18.0 (above) and 0.9247 at 0.10.2 on 0.20.0 today, with the float32
  reference at 0.9287 both times; November's S25 Ultra C-API vectors (0.18.0) and the host's 0.20.0
  vectors, which today's phones match, have mean cosine 0.9823, minimum 0.7577, over the 1,165
  pictures. What moved them
  is the runtime's resize of each picture (next section).
- Not measured: the NPU file through flutter_edge_ai, 140 vision tokens, the vision encoder on
  a phone GPU, and an Adreno or Mali phone other than these two.

#### What moved the file's accuracy: the runtime's resize

Measured 2026-12-04 on the same Mac (Apple M5 Pro), with the same file (sha256 `36e54790…`) and
the same 1,165 pictures, one variable at a time. Each run took `verify`'s image engine script, at
`79e2fba` and at 0.10.2, and ran it unchanged under litetune's own runtime environments for
litert-lm 0.18.0, 0.19.1 and 0.20.0, as `verify` runs it (one thread for the text tower).

- litetune's side changed nothing. The two scripts give the engine the same bytes (each
  picture's JPEG, checked against its sha256), the same settings and the same backends. On
  each runtime they gave byte-identical vectors on 1,165 of 1,165 pictures. The 0.10.2 script on
  0.20.0 reproduced today's `verify` vectors byte for byte. The `79e2fba` script on 0.18.0
  reproduced November's five paired differences to the float32 reference digit for digit.
- 0.18.0 and 0.19.1 gave byte-identical picture vectors; 0.20.0 did not (mean cosine 0.9807,
  minimum 0.7691, to 0.19.1's). Thirty texts embedded with the same file were byte-identical
  on all three runtimes.
- The difference is the resize. Every beans picture is 500×500, and each runtime logs that it
  resizes it to 384×384 (576 patches). Sixty held-out pictures resized beforehand to 384×384
  and given as PNG, which no runtime resizes again, came out byte-identical on 0.18.0, 0.19.1
  and 0.20.0. The same sixty as JPEG differ between 0.18.0 and 0.20.0 (mean cosine 0.9778,
  minimum 0.7691). This is the mechanism of the picture finding in *On LiteRT-LM 0.20.0*, here
  on another file and another resize.
- Neither runtime is closer to float32. Per held-out picture, the cosine to the float32
  reference on 0.20.0 minus the cosine on 0.19.1 is +0.0011 ±0.0028, and 0.20.0 is closer on 160
  of 300; over all 1,165 pictures the difference is +0.00003 ±0.0014. The k=10 decider's paired
  difference, 0.19.1 minus 0.20.0 on the same draws, is +0.0100 ±0.0146, +0.0067 ±0.0131,
  +0.0133 ±0.0160, +0.0067 ±0.0131 and +0.0067 ±0.0131 (4 to 6 of 300 rows discordant); no draw
  resolves. 0.9333 and 0.9247 are the same file read through two resizes, and at 300 rows that
  difference cannot be told from noise. Neither is a regression against the other.
- On 0.18.0 the phone and the Mac did not agree either: November's S25 Ultra C-API vectors and
  this Mac's 0.18.0 vectors have mean cosine 0.9799, minimum 0.7171, and scored 0.9300 and
  0.9333. On 0.20.0 the Mac, the S25 Ultra and the Pixel 8a agree to within 1.5e-7 per value
  (above). Which resize
  each 0.18.0 build linked was not established.
- The reference ran on MPS today and on the CPU in November. On the 300 held-out pictures, the
  0.18.0 vectors' mean cosine to today's MPS reference is 0.96018, the same figure November's
  report gives against its CPU reference.
- Not measured here: which resize is closer to the processor the fine-tune trained with
  (on 60 pictures resized with PIL's bicubic filter, the mean cosine to float32 was 0.9569,
  against 0.9585 through 0.18.0's resize and 0.9549 through 0.20.0's: too few rows to rank).

## Qwen3.5-4B, with thinking off

`Qwen/Qwen3.5-4B` at `851bf6e8`, 4,205,751,296 parameters, run on 2026-12-22 with the code
that trains it with thinking off. Its chat template differs from the 0.8B's in one line:
with `enable_thinking` undefined it ends the generation prompt by opening a think block,
where the 0.8B's closes an empty one. A first tune on that prompt learned to write its
answer inside the open block and never close it, and LiteRT-LM 0.20.0 returned an empty
reply with the answer as reasoning. litetune now renders the 4B's prompts with
`enable_thinking` false in training, in the reference and in GPTQ's calibration rows,
records that in the checkpoint's `litetune.json`, and the bundle carries LiteRT-LM's Qwen 3.5
template with litetune's edits, which closes the block by default; every result below is
from that code. LoRA on the seven projections, 21,233,664 trained parameters.

**banking77.** The task and recipe of [Three more families](#three-more-families-granite-41-minicpm5-and-qwen-35),
prepared with the 4B's tokenizer: 2,400 training and 600 held-out rows of split
`fb6afdbca3767b64`, the first 300 held-out rows scored, `--scorer exact-text`,
`runtime_rendered`, LiteRT-LM 0.20.0's CPU backend against the float checkpoint. Tuned in
float32 on an Apple M5 Pro's GPU, final loss 0.3026. The runtime and the reference
rendered identical token ids on all 300 prompts in every run.

| | exact match | cost of conversion | size |
|---|---|---|---|
| float, fine-tuned | **0.8533** ±0.0400 | — | |
| `dynamic_wi8_afp32` | 0.8600 ±0.0393 | −0.0067 ±0.0100 *(unresolved, 2 discordant)* | 4,891,279,344 |
| `dynamic_wi4b32_afp32` (int4 by GPTQ) | 0.8500 ±0.0404 | +0.0033 ±0.0146 *(unresolved, 5 discordant)* | 2,738,426,048 |
| `dynamic_wi4_afp32` (channelwise int4) | 0.8400 ±0.0415 | +0.0133 ±0.0306 *(unresolved, 22 discordant)* | 2,471,034,864 |

The int4 conversion took 91 minutes on the M5 Pro's CPU at a peak of 46.9 GB resident, 84 of
them GPTQ's step at a peak of 39.9 GB; GPTQ computed all 249 weights and rounded none to
nearest, and the 4B's bundle holds no block stored with a scale of 0. Verified again on
LiteRT-LM 0.21.0's CPU against the same reference, the int8 bundle scored 0.8600, −0.0067
±0.0131 *(unresolved, 4 discordant)*, and the int4 one 0.8533, 0.0000 ±0.0160 *(unresolved,
6 discordant)*; both passed, with identical token ids on all 300 prompts.

**A LoRA file on one base.** The same 2,400 rows trained as an adapter (`--delivery
adapter`, rank 16, on one A100), written for an int8 base exported with slots of rank 16 on
the seven projections, and verified through the file against the adapter's merged model, on
the same 300 rows:

| | exact match | cost |
|---|---|---|
| merged adapter, float | **0.8700** ±0.0381 | — |
| int8 base with slots + LoRA file | 0.8733 ±0.0376 | −0.0033 ±0.0100 *(unresolved)* |

The file is 85,000,192 bytes, the base 4,891,476,925.

**Tool calls through the runtime.** The task, split and settings of
[Qwen3.5 through the runtime's tool path](#qwen35-through-the-runtimes-tool-path): 5,794 rows of
`google/mobile-actions` trained, 640 held out (split `26e32222f3acc2f4`), the seven
declarations, `tune --method lora --dtype bfloat16 --max-seq-length 1280` (one epoch, 725
steps, final loss 0.0055, on one A100, 56 minutes). Verified as the 0.8B was, on a 64-vCPU
CPU in six shards, LiteRT-LM 0.20.0, against the float checkpoint in transformers.

| candidate | exact match | tool name | cost against its reference |
|---|---|---|---|
| Float reference, tuned | 0.9266 ±0.0202 | 1.0000 | |
| `dynamic_wi8_afp32` | 0.9266 ±0.0202 | 1.0000 | 0.0000 ±0.0047 *(unresolved, 2 discordant)* |
| `dynamic_wi4b32_afp32` (int4 by GPTQ) | 0.9250 ±0.0204 | 1.0000 | +0.0016 ±0.0053 *(unresolved, 3 discordant)* |
| Float reference, untuned base | 0.9234 ±0.0206 | 1.0000 | |
| base `dynamic_wi8_afp32` | 0.9188 ±0.0212 | 1.0000 | +0.0047 ±0.0053 *(unresolved, 3 discordant)* |

The int4 bundle is 2,738,426,048 bytes; GPTQ calibrated on the task's training split and
computed all 249 weights, in 7,006 s at a peak of 66.9 GB on that CPU. The runtime read one
call from every reply. On the tuned int8 bundle, 40 held-out prompts,
the calls with constrained decoding off and on were identical on 40 of 40; the round trip
on prompt 0 parsed the call, rendered the tool response as a user turn, and the model
answered it with a second call. Unlike the 0.8B, the untuned 4B already scores within noise
of the tuned model on this task; the two references are separate models and are not paired.

## Qwen 3.5 int4 blocks stored with a scale of 0

Qwen3.5-0.8B (revision 2fc0636), `convert litertlm --recipe dynamic_wi4b32_afp32`, GPTQ on
256 rows of banking77's training split, the refusal of block-32 int4 for Qwen 3.5 removed.

- **The weight.** The first layer's `linear_attn.in_proj_qkv` (6144×1024) has 14 rows
  whose every value is 1.1754943508222875e-37. Block-32 int4 stores a block's scale as
  float16, so each of those 14 × 32 = 448 blocks is stored with a scale of 0 and every
  code 0. The first of them is at scale index 12704, the channel XNNPACK names.
- **The runtimes.** LiteRT-LM 0.20.0's CPU refuses the bundle at engine creation:
  "unsupported scale value (0.000000) in channel 12704 for INT4 tensor 249", and the same
  for tensor 255. LiteRT-LM 0.21.0 opens it and answers "What is the capital of France?
  Answer in one word." with "Paris".
- **The edit.** Each of the 448 scales set to the weight's least positive scale, in the
  file, changes 896 bytes. The blocks still dequantize to 0, so the weights the bundle
  computes with are the same. LiteRT-LM 0.20.0 then opens the bundle and answers "Paris".
- **In `convert`.** `convert litertlm` now makes this edit after every block-32 int4 export,
  and records it in `exports[].int4.zero_scales` where it changed a scale or could not read
  a weight. On a copy of the unedited bundle it read 188 weights, none left unread, gave
  the 448 blocks the scale 0.00115966796875, and wrote a file byte for byte the edited one
  above; run again on its own output, it finds nothing.
- Qwen3.5-4B's weights (revision 851bf6e) have no such block.

## Qwen 3.5 as ONNX folders

`convert onnx` and `verify` at commit 57cc3efb of the branch that takes Qwen 3.5 (merged as #222), on 2026-12-23,
on an Apple M5 Pro: onnxruntime-genai 0.20.0, onnxruntime 1.32.0, and for WebGPU the
`onnxruntime-ep-webgpu` 0.6.0 plugin. Every number is `litetune verify --scorer exact-text
--dump-rows` on the same 300 held-out rows, the first 300 of the banking77 split
`fb6afdbca3767b64` (the 4B's [section](#qwen35-4b-with-thinking-off) uses the same rows).

Three checkpoints, each a LoRA (rank 16, α 32, lr 2e-4, one epoch, batch 8, float32, seed 0) on
the split's 2,400 training rows, trained on the Mac's GPU (MPS), merged:

| | base | trained parameters | final loss | training |
|---|---|---|---|---|
| 0.8B | `Qwen/Qwen3.5-0.8B` at `2fc06364` | 6,389,760 | 0.4150 | 999 s |
| 2B | `Qwen/Qwen3.5-2B` at `15852e8c` | 10,911,744 | 0.3461 | 657 s |
| 4B | `Qwen/Qwen3.5-4B` at `851bf6e8`, thinking off | 21,233,664 | 0.3026 | 2,117 s |

The 4B is the checkpoint of [Qwen3.5-4B, with thinking off](#qwen35-4b-with-thinking-off). `convert onnx --recipe fp32 --recipe fp16
--recipe int8 --recipe int4` wrote the ten folders per checkpoint it writes for every family;
int4 is k_quant with the lm_head at int8. The CPU folders ran with `--backend cpu`, the WebGPU
folders with `--backend gpu`; in both the reference ran on the Mac's GPU (MPS), which verify chose
and records as a hardware difference beside the conversion. Every WebGPU run reports
`backend_observed`. Every run's rendering check passed: the folder's own template and tokenizer
gave transformers' token ids on all 300 prompts, the 4B's with thinking off.

| | float reference | cpu-fp32 | cpu-int8 | cpu-int4 | webgpu-fp32 | webgpu-fp16 | webgpu-int8 | webgpu-int4 |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | **0.8300** | 0.8300, 0.0000 ±0.0100 | 0.8300, 0.0000 ±0.0100 | 0.8200, +0.0100 ±0.0236 | 0.8300, 0.0000 ±0.0100 | 0.8267, +0.0033 ±0.0113 | 0.8200, +0.0100 ±0.0146 | 0.8333, −0.0033 ±0.0217 |
| same text as the reference | — | 300/300 | 300/300 | 283/300 | 300/300 | 296/300 | 294/300 | 285/300 |
| folder bytes | — | 3,097,430,781 | 1,223,537,944 | 704,702,466 | 3,097,382,503 | 1,592,384,623 | 1,158,252,350 | 655,309,342 |
| Qwen3.5-2B | **0.8167** | 0.8167, 0.0000 ±0.0100 | 0.8200, −0.0033 ±0.0100 | 0.8100, +0.0067 ±0.0131 | 0.8167, 0.0000 ±0.0100 | 0.8200, −0.0033 ±0.0100 | 0.8200, −0.0033 ±0.0100 | 0.8133, +0.0033 ±0.0146 |
| same text as the reference | — | 300/300 | 298/300 | 288/300 | 300/300 | 299/300 | 298/300 | 290/300 |
| folder bytes | — | 7,615,159,256 | 2,782,054,122 | 1,561,508,165 | 7,615,110,978 | 3,851,248,975 | 2,629,046,452 | 1,440,285,444 |
| Qwen3.5-4B | **0.8533** | 0.8533, 0.0000 ±0.0100 | 0.8533, 0.0000 ±0.0100 | 0.8533, 0.0000 ±0.0207 | 0.8533, 0.0000 ±0.0100 | 0.8567, −0.0033 ±0.0146 | 0.8567, −0.0033 ±0.0146 | 0.8533, 0.0000 ±0.0207 |
| same text as the reference | — | 300/300 | 300/300 | 287/300 | 300/300 | 294/300 | 295/300 | 288/300 |
| folder bytes | — | 16,911,309,846 | 5,549,064,276 | 3,126,934,105 | 16,911,245,382 | 8,499,363,543 | 5,236,548,511 | 2,854,149,500 |

Cells are exact match, then the cost of conversion with its paired interval.
The `webgpu-fp16` and `webgpu-int8` folders here were built before 0.13.3, which sets
`enableMatmulFp32Accumulation` in such folders (#253); a folder converted since adds up its
MatMuls in float32 and has not been measured here.

**fp32 gives the float model's text on both providers**: the reference's text on all 300 rows, for each
size. **No cost resolves**, at any precision, size or provider: the largest is +0.0100, the 0.8B's
`cpu-int4` (±0.0236) and `webgpu-int8` (±0.0146). int4 changes the text of 10 to 17 rows in 300.

### CUDA on an NVIDIA A100

The same three sizes, tuned again, converted and verified on one Linux x86-64 host with an NVIDIA
A100-SXM4-40GB. `prepare` of the same data and seed gave the same 300 held-out rows, and `tune`
trained in bfloat16 on CUDA, the default there, with the Mac's other settings and its effective
batch (8 rows by 1 step there, 1 by 8 on the Mac), by an earlier build of this branch (from 57cc3efb
to 1f5918ee only convert, verify and the family text change). At 1f5918ee, `convert onnx --recipe
<precision>` built each folder, and the `cuda-*` folders ran with `--backend gpu` in
`onnx-runtime-cuda` (onnxruntime-genai-cuda 0.20.0, onnxruntime-gpu 1.32.0), the reference on the
same GPU. Every run reports `backend_observed`, and every rendering check passed.

| | trained parameters | final loss | training |
|---|---|---|---|
| 0.8B | 6,389,760 | 0.4115 | 182 s |
| 2B | 10,911,744 | 0.3502 | 221 s |
| 4B | 21,233,664 | 0.3066 | 334 s |

| | float reference | cuda-fp16 | cuda-int8 | cuda-int4 |
|---|---|---|---|---|
| Qwen3.5-0.8B | **0.8300** | 0.8300, 0.0000 ±0.0100 | 0.8267, +0.0033 ±0.0100 | 0.8033, +0.0267 ±0.0244 *(resolved)* |
| same text as the reference | — | 300/300 | 299/300 | 278/300 |
| folder bytes | — | 1,592,384,594 | 1,158,249,676 | 655,306,668 |
| Qwen3.5-2B | **0.8400** | 0.8400, 0.0000 ±0.0100 | 0.8400, 0.0000 ±0.0100 | 0.8333, +0.0067 ±0.0185 |
| same text as the reference | — | 300/300 | 300/300 | 289/300 |
| folder bytes | — | 3,851,248,946 | 2,629,043,778 | 1,440,282,770 |
| Qwen3.5-4B, thinking off | **0.8700** | 0.8700, 0.0000 ±0.0100 | 0.8700, 0.0000 ±0.0100 | 0.8567, +0.0133 ±0.0160 |
| same text as the reference | — | 300/300 | 300/300 | 288/300 |
| folder bytes | — | 8,499,363,514 | 5,236,544,963 | 2,854,145,952 |

Every 4B folder's template was rewritten to the 0.8B's, as on the Mac. The 4B's int4 build took 1 h 54 min
on this host.

**fp16 on CUDA gives the float model's text**: the reference's text on all 300 rows for each size, and the
2B's and 4B's int8 too.

**int4 costs the 0.8B, resolved**: +0.0267 ±0.0244 on this checkpoint, where the Mac's 0.8B,
another checkpoint, lost nothing that resolves on the CPU or on WebGPU. Every other cost does not
resolve.

**What the 4B needed.** Its folder's template is the 0.8B's (sha256 273d8e0e683b), written by
convert because onnxruntime-genai cannot pass `enable_thinking`; with the builder's own template
the folder would open a think block the checkpoint was not trained to close. The reference stops
at `<|im_end|>` as the folder does: the first verify of the 4B's `cpu-fp32`, before that, failed
its harness check because the folder stopped on ids 248044 and 248046 and the reference on 248044
only.

## EmbeddingGemma 2 on images: several questions

Measured 2026-11-11, once: three questions about one game's frames trained into one
fine-tune with `tune --tasks`, on revisions of this release before it was merged (their
commits are not public), at three epochs and at two. The frames are screenshots of the Dash sample game and are not
published, so this run cannot be repeated from the repository; it is here because the
three-epoch recipe for `--tasks` rests on it.

**The rows.** Three questions, each prepared on its own with `--heldout-fraction 0.5` and
seed 0, each row carrying the `group` of the run it was recorded in, so no run is in two
splits:

| Question | Options | Rows | Groups | Train | Calibration | Held-out |
|---|---|---|---|---|---|---|
| zones | trail, grass, rock, jump | 28,722 | 277 | 13,235 | 2,302 | 13,185 |
| near | jump, run | 15,383 | 222 | 6,655 | 1,041 | 7,687 |
| steer | left, right, straight | 6,243 | 348 | 2,157 | 700 | 3,386 |

steer was mirrored with left and right exchanged: 2,157 training pictures and 2,157
mirrored copies. That run gave the mirror as `mirror` and `mirror_swap` keys of steer's
`tasks.json` entry, which this release replaced with `"mirror": [["left", "right"]]` in the
question; on these three splits both give byte-identical training items. No picture is in
two questions.

**tune** `--tasks` at `--vision-tokens 70` on one NVIDIA A100-SXM4-40GB, torch 2.9.1,
transformers 5.19.0: every picture took 56 to 60 soft tokens. Two epochs: 3,026 steps in
524 s. Three epochs: 4,539 steps in 830 s through `tune` (the inputs cached by an earlier run
were computed again), and the same 4,539 steps in 1,306 s run as the training script alone
from the same spec at three epochs; the two three-epoch checkpoints are byte-identical
(`model.safetensors` sha256 `4a712194…b203`). The discarded heads on the held-out rows
(the heads', not a decider's): zones 0.8865 / 0.9224, near 0.9351 / 0.9573, steer 0.7877 /
0.8193 at two / three epochs.

**The probes.** Each question's pictures through the float32 checkpoint (transformers, on
CUDA, the mean over every token, L2-normalised), then linear probes fitted on the
embeddings, against the base model and against the hand-made fine-tune the recipe was
taken from (three heads trained outside litetune, three epochs, continuing an earlier
fine-tune of the same frames, its split drawn from another hash of the same groups).
Because the two fine-tunes split the frames differently, a probe was fitted only on frames
both trained on and scored only on frames neither trained on: zones 6,124 fitted / 8,195
scored, near 3,187 / 4,791, steer 989 / 1,871 (of them 104 left, 190 right):

| | base | hand-made | litetune, 2 epochs | litetune, 3 epochs |
|---|---|---|---|---|
| zones, softmax regression accuracy | 0.708 | 0.926 | 0.909 | 0.931 |
| zones, 10-shot centroid accuracy | 0.546 | 0.926 | 0.899 | 0.926 |
| zones, recall of `trail` | 0.093 | 0.840 | 0.716 | 0.789 |
| near, `jump` recall at 2% of `run` frames called `jump` | 0.466 | 0.830 | 0.765 | 0.838 |
| near, 10-shot centroid accuracy | 0.715 | 0.958 | 0.943 | 0.961 |
| steer, left against right, class-balanced regression | 0.446 | 0.816 | 0.820 | 0.827 |
| steer, 10-shot centroid accuracy | 0.549 | 0.893 | 0.872 | 0.900 |

At two epochs litetune's checkpoint probed below the hand-made one on zones and near; at
three it matched or passed it on every row but `trail`'s recall. That is why `--tasks`
trains three epochs and one question keeps two. One run, one game, one seed; `verify` of
the converted files is not part of this section.

## LLMs on a Qualcomm NPU

Measured 2026-11-01 on one Galaxy S25 Ultra (SM-S938U1, SM8750, Hexagon V79), through the
LiteRT-LM 0.18.0 C API with the Qualcomm dispatch built from the same tree and Qualcomm's
QNN runtime 2.51.0. Every bundle was built by litert-torch-nightly 0.10.0.dev20260926's
`npu_export` stages (ai-edge-litert-nightly 2.3.0.dev20260925, ai-edge-quantizer-nightly
0.10.0.dev20260926, ai-edge-litert-sdk-qualcomm 2.3.0 = QAIRT 2.50.0.260828,
transformers 5.16.1) on a 32-vCPU x86-64 Linux machine: prefill 128, `cache_length` 1024,
stage 1 `dynamic_wi8_afp32`, 64 calibration prompts with 32 decode steps each, A16W8,
compiled for SM8750. Greedy decoding; base weights unless a row says otherwise.

**Needle prompts.** "The access code for vault X is NNNN." and filler sentences, 12 rows
per set, each with its own code; correct means the reply contains the code. `fq`: the fact
first, the question last; `fm`: the fact after a third to a half of the filler; `s1`: one
prefill chunk. Two chunks are 191–210 rendered tokens, five 600–617, seven 853–861.

**The last layer's KV inputs.** In the stage-1 graph, the prefill signature's
`kv_cache_k_<last>` and `kv_cache_v_<last>` have no consuming op — prefill outputs only the
KV slices, so the last layer's attention over the cache is gone. The quantizer leaves them
FLOAT32 while the decode signature's and the cache-update graphs' are INT16, and the
runtime, which re-creates a host-memory KV buffer from the decode signature, rejects the
FLOAT32 prefill tensor (`Custom allocation is too small for tensor idx: 54` on Qwen3-0.6B,
index 54 being `kv_cache_k_27`). Retyping the two unused inputs to their decode twins (what
`convert litertlm --npu` does) changes no computation and no byte count of the compiled file
(781,881,235 B for Qwen3-0.6B either way).

| model | unfixed | with the two inputs retyped, two chunks (s1 / fq / ff) | float32 |
|---|---|---|---|
| Qwen3-0.6B | does not load | 12/12 / 12/12 / 12/12 | 36/36 |
| Qwen2.5-0.5B-Instruct | does not load (layer 23) | 12/12 / 12/12 / 10–11/12 † | 32/36 |
| MiniCPM5-1B, thinking off ‡ | does not load (layer 23) | 12/12 / 12/12 / 12/12 | 36/36 |
| gemma-3-270m-it | loads (same FLOAT32 pair at layer 17; why it loads was not traced) | 12/12 / 12/12 / 11/12 | 34/36 |

† Qwen2.5-0.5B's rows ask "Complete the sentence with the four digits from the text above:
The access code for vault X is"; to "What is the access code…? Reply with the four digits
only." even its float32 model answered 14 of 36. ‡ A template that sets `enable_thinking`
false; with thinking on its float32 model needs about 128 output tokens to reach the code.

**Calibration length decides how long a prompt the bundle serves.** The same bundles,
differing only in their calibration prompts (rendered tokens):

| bundle | calibration prompts | two chunks (fq) | five chunks (fq5 / fm5) | seven chunks (fq7 / fm7) |
|---|---|---|---|---|
| Qwen3-0.6B | 64 × ~200–230 | 12/12 | 0/12 / 0/12 | — |
| Qwen3-0.6B | 64 × 332–388 | 12/12 | 0/12 / 0/12 | 0/12 / 0/12 |
| Qwen3-0.6B | 64 × 605–859 | 12/12 | **12/12 / 12/12** | **12/12 / 12/12** |
| Qwen3-0.6B | 32 × ~200–230 + 32 × 605–859 | — | **12/12 / 12/12** | **12/12 / 12/12** |
| Qwen3-0.6B, float32 | — | 12/12 | 12/12 / 12/12 | 12/12 / 12/12 |
| gemma-3-270m-it | 64 × ~200–230 | 12/12 | 0/12 / 0/12 | — |
| gemma-3-270m-it | 64 × 613–848 | 10/12 | 11/12 / **12/12** | 3/12 / **1/12** |
| gemma-3-270m-it, float32 | — | 11/12 | 0/12 / 12/12 | 3/12 / 12/12 |
| Qwen2.5-0.5B-Instruct | 64 × ~200–230 | (above) | 0/12 / 0/12, 1/12 / 0/12 with HW cache update off (float32 11/12 / 7/12) | — |

The failures are not lost chunks but fluent-looking repetition ("The main. The main.", a
looping `<|im_start|>`) on rows the float32 model answers. Calibrated on prompts reaching
the test prompts' length, they are answered; three-chunk calibration does not help five or
seven chunks; Gemma calibrated up to 848 tokens answers 600-token prompts and fails
857–861-token ones. Half the set long was enough for Qwen3. So `convert litertlm --npu` packs half its
calibration prompts up to `cache_length` minus 128 and reports the longest; gemma-3's
`fq` sets are uninformative past two chunks because its float32 model does not carry the
code that far.

**End to end through `litetune convert --npu`.** A banking77 LoRA fine-tune of
Qwen2.5-0.5B-Instruct (the September recipe and split of *A fifth family* above, trained
again in float32 where that run used bfloat16), converted with
`litetune convert --model … --npu SM8750 --calibration-data train.jsonl`: calibration 32
training prompts of 49–76 tokens and 32 packed prompts of 448–884, stages 1–3 in 288 s and
the SM8750 compile in 53 s, 655,363,795 B, all 48 KV inputs of both signatures INT16. On the
first 100 held-out rows, exact text:

| side | exact | replies identical to float32's |
|---|---|---|
| float32 (transformers, the merged checkpoint) | 83/100 | — |
| **NPU, `convert --npu`'s bundle, HW cache update on** | **81/100** | 94/100 |
| NPU, the same bundle, HW cache update off | 81/100 | 94/100 |
| NPU, a bundle built by hand the same way, calibrated on two-chunk prompts | 82/100 | 94/100 |

Four rows are discordant with float32 (three the NPU gets wrong, one it gets right); 100
rows cannot resolve a two-row difference. The prompts are single-chunk (at most 135
tokens), well inside the calibrated range. Medians over the 100 rows: prefill ~1,860 tokens/s,
decode ~47 tokens/s, time to first token 52 ms.

**What the bundles above differ in from the `convert litertlm --npu` of the sections below.** Only the fine-tune
above went through `convert --npu`, and through an earlier revision: its calibration
prompts were wrapped in a chat template a second time by litert-torch's `calibrate`
(which formats by default), and every bundle above was calibrated with 32 decode steps.
The gemma-3, Qwen3 and MiniCPM5 bundles above were built by hand: calibrated on needle
sets rather than the packed training prompts, without `--externalize_embedder`, gemma-3
without the retype, MiniCPM5 with a template that turns thinking off. The sections below
are bundles that path built.

### Bundles `convert --npu` built, on SM8750 (2026-11-02)

The same phone, runtime and harness as above, at the runtime's default NPU settings and
`max_num_tokens` 1024, replies capped at 128 tokens. Each bundle built by
`litetune convert --model … --npu SM8750 --calibration-data train.jsonl` (banking77's 2,400
training rows; for the three base models a `litetune.json` that records
`runtime_rendered`), cache_length 1024, on a 32-vCPU x86-64 Linux machine; every check in
*What it checks* passed. The float32 references are transformers 5.16.1, greedy,
`repetition_penalty` 1.0, 128 new tokens, rendered with the checkpoint's own template.
LiteRT-LM returns a `<think>` block in a channel of its own; it is put back in front of the
reply before comparing.

| bundle | bytes | longest calibration prompt | calibration replies, decode steps (median / max) | stages 1–3 | compile |
|---|---|---|---|---|---|
| gemma-3-270m-it | 460,113,711 | 891 | 2.5 / 128 | 3.7 min | 63 s |
| Qwen2.5-0.5B-Instruct banking77 fine-tune | 655,363,795 | 896 | 4 / 9 | 7.8 min | 99 s |
| Qwen3-0.6B | 781,897,619 | 890 | 128 / 128 | 68.5 min | 194 s |
| MiniCPM5-1B (thinking on: the path sets nothing) | 1,107,858,841 | 896 | 128 / 128 | 28.1 min | 164 s |

**Needle prompts** (as above, 12 rows per set; `x2` two prefill chunks, `nlq`/`nlm` fact
first or after ~45% of the filler, grown to within 40 tokens below the bundle's longest
calibration prompt). Correct = the code appears in the reply (for MiniCPM5 within its
128-token thinking, for both sides); identical = the same text as float32.

| model | x2: NPU / float32 / identical | nlq | nlm | prompt tokens, nlq/nlm |
|---|---|---|---|---|
| gemma-3-270m-it | 11/12 / 12/12 / 11/12 | 12/12 / 4/12 / 1/12 | 12/12 / 11/12 / 0/12 | 857–863 |
| Qwen3-0.6B | 12/12 / 12/12 / 8/12 | 12/12 / 12/12 / 11/12 | 12/12 / 12/12 / 11/12 | 853–857 |
| MiniCPM5-1B | 12/12 / 12/12 / 0/12 | 12/12 / 12/12 / 0/12 | 12/12 / 12/12 / 0/12 | 856–874 |

Gemma's NPU answers the long rows with a sentence holding the code where its float32
answers "1234" on seven `nlq` rows: the NPU does not reproduce float32 there, in either
direction.

**How long a reply holds.** Prompts grown as `nlq` (or to ~190 tokens for gemma's second
set), then "Count from 1 to 100, …" (6 rows) or "Repeat the text above word for word, …"
(6 rows). Leading tokens shared with float32's reply, per row:

| model | prompt | count: shared leading tokens (float32's reply) | copy: shared leading tokens | replies that turned into repetition |
|---|---|---|---|---|
| gemma-3-270m-it | 854–861 | 0 ×6 (128) | 0–47 (128) | 8 of 12 |
| gemma-3-270m-it | 182–192 | 2 ×5, 128 ×1 (128): five NPU replies stop after "1" | 0–19 (15–128) | 0 of 12 |
| Qwen3-0.6B | 853–867 | 33–34 (34) | 7–82 (128) | 0 of 12 |
| MiniCPM5-1B | 857–872 | 28–127 (128) | 2–43 (128) | 0 of 12 (1 of the 36 needle rows looped) |

Repetition = more than 30% of a reply's word 4-grams repeated (gemma's long-prompt replies
0.00–0.97, float32's 0.00; Qwen3's 0.00; MiniCPM5's needle row 0.56, the rest ≤ 0.16).
So: **gemma-3-270m-it holds classification-length answers only**; Qwen3-0.6B's replies
stay fluent for 128 tokens but leave float32's text early on a copy; MiniCPM5-1B's
thinking finds what float32's finds but in other words; the Qwen2.5 fine-tune below was
measured on its labels only. Every bundle's report carries its family's line.

**The banking77 fine-tune** (first 100 held-out rows, exact text): NPU 81/100, float32 83/100,
94/100 identical — the same as the earlier revision's bundle above.

Medians over each run: prefill 15.8k tokens/s (gemma), 1.9k (Qwen2.5), 2.1k (Qwen3), 2.6k
(MiniCPM5); decode 178, —, 45 and 60 tokens/s (replies of 20 tokens or more); time to first
token 60, 52, 429 and 347 ms. LiteRT logged one `DispatchDelegate` partition for each of
`prefill_128`, `decode`, `prefill_mask_128` and `decode_mask` in every run.

**SM8550, SM8650, SM8850: compiled, compared, not run.** The gemma-3-270m-it build also
compiled for these three. Against Google's `gemma3-270m-it-q8.qualcomm.sm8650/8750/8850`
files (SM8550's is gated and was not read), section by section:

| | Google's | `convert --npu`'s |
|---|---|---|
| sections | metadata, SentencePiece, embedder, aux, prefill/decode | the same five |
| prefill/decode graph | `prefill_128`, `decode`: one `DISPATCH_OP` each, 43 inputs | the same |
| aux graph | masks one `DISPATCH_OP` each (2 inputs); cache updates and RoPE on the CPU | the same layout; masks take a third input, `valid_mask`; the cache updates are other ops |
| LiteRtStamp | Qualcomm + the SoC, 250 bytes | the same |
| QAIRT build | 2.40.0.251030114326 | 2.50.0.260828221209 |
| KV cache | 4,096 positions (`max_num_tokens` 4096) | 1,024 |
| LlmMetadata | 337 bytes: template by prompt prefixes, stop `<end_of_turn>` and id 1 | 2,561 bytes: a Jinja template, 14 stop strings and ids 1 and 106 |

The structure matches; whether these files run on those SoCs was not measured.

**Not measured:** any SoC but SM8750 on a device; Gemma 3 1B, Qwen3-1.7B, Qwen2.5-1.5B and FunctionGemma
through this toolchain (FunctionGemma ran on SM8750 on the earlier one, see *Limitations*);
`cache_length` other than 1024; decisions, which the NPU executor cannot score (it rolls
back one token only).

### `verify --backend npu` on SM8750: a banking77 fine-tune of each family (2026-12-05)

Each family's model fine-tuned by litetune and measured by litetune end to end: `tune`,
`convert --npu SM8750`, then `verify --backend npu` against the same fine-tune in float32.
One Galaxy S25 Ultra (SM-S938U1, SM8750, Android 15), reached through adb.

- **Data:** `mteb/banking77`, the 3,000-row file of the earlier banking77 sections split by
  `litetune prepare --heldout-size 600 --context-length 512` into 2,400 training and 600
  held-out rows; the same split for every family.
- **Fine-tune:** `litetune tune --method lora --max-seq-length 256 --dtype float32` from
  each Hugging Face checkpoint (gemma-3-270m-it `ac82b4e`, Qwen3-0.6B `c1899de`,
  Qwen2.5-0.5B-Instruct `7ae5576`, MiniCPM5-1B `87179e5`) with litetune's defaults: LoRA rank
  16, alpha 32, on the seven projections, learning rate 2e-4, one epoch, batch 8 (300 steps),
  seed 0, `runtime_rendered` (inferred: the prompts are bare text). On the CPU of a 32-vCPU
  x86-64 Linux machine: 6, 20, 14 and 20 minutes.
- **Convert:** `litetune convert --npu SM8750 --calibration-data train.jsonl` on the same
  machine, `cache_length` 1024; every check of *What it checks* passed, and on all four the
  last layer's two prefill KV inputs were retyped from FLOAT32 to INT16. tune and convert
  ran litetune at 9e016b9.
- **Verify:** `litetune verify --model npu-SM8750/model.litertlm --reference tuned/model
  --data heldout.jsonl --scorer exact-text --backend npu`, all 600 held-out rows, greedy, 256
  output tokens at most, from the branch that adds the LLM path. The candidate ran in
  litetune's Android runner (LiteRT-LM 0.18.0's C API from flutter_edge_ai's
  `native-v0.18.0-h`, QNN runtime 2.50.0); the float32 reference in transformers on a Mac's
  GPU (MPS), so each conversion cost also carries that hardware difference, as every manifest
  says.

| fine-tune | bundle bytes | longest calibration prompt | NPU exact match | float32 | conversion cost, paired (95%) | discordant | ms per row, median / mean |
|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | 460,113,711 | 891 | 0.6317 ±0.0386 | 0.6433 ±0.0383 | +0.0117 ±0.0238, not resolved | 53 | 69.8 / 74.0 |
| Qwen3-0.6B | 781,897,619 | 890 | 0.6900 ±0.0370 | 0.7083 ±0.0364 | +0.0183 ±0.0163, resolved | 25 | 321.2 / 327.8 |
| Qwen2.5-0.5B-Instruct | 655,380,179 | 896 | 0.7567 ±0.0343 | 0.7800 ±0.0331 | +0.0233 ±0.0173, resolved | 28 | 155.3 / 156.3 |
| MiniCPM5-1B | 1,107,809,689 | 896 | 0.6800 ±0.0373 | 0.6867 ±0.0371 | +0.0067 ±0.0146, not resolved | 20 | 234.6 / 237.0 |

A positive cost means the NPU file scores below its float32 model. ms per row is measured on
the phone, from creating the prompt's conversation to closing it; loading the bundle took
858, 447, 408 and 389 ms on top.

- **Rendering:** on all four, the phone's runtime rendered every one of the 600 prompts to
  the same token ids as the reference, and the prefill count it reported when the prompt
  was sent equalled the reference's id count on all 600.
- **On the NPU:** in every run the runner's logcat showed `prefill_128`, `decode`,
  `prefill_mask_128` and `decode_mask` each initialised with a QNN context, the Qualcomm
  dispatch, QNN and the HTP V79 Skel loaded from the runner's own APK, and a DSP session.
  600 of 600 prompts answered on each.
- **Calibration length:** no held-out prompt was longer than its bundle's longest
  calibration prompt (verify would have said so).
- **Tool path, mechanics only:** the Qwen3-0.6B bundle above, given one declared function,
  ran five prompts with constrained decoding off and on, both on the NPU; this fine-tune
  answered with intent labels and no calls in both. No tool-calling model was measured on
  the NPU.

### The same fine-tunes, exported by litert-torch 0.11.1 (2026-12-21)

The four checkpoints and the 600 held-out rows of [`verify --backend npu` on SM8750](#verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05), converted again after
stages 1–3 of `convert litertlm --npu` moved to the `export` environment: litert-torch 0.11.1,
litert-quantizer 0.12.0, ai-edge-litert 2.4.1 and litert-lm-builder 0.21.0. Stage 4 is
unchanged (litert-torch-nightly 0.10.0.dev20260926, QAIRT 2.50.0.260828). Same calibration
prompts (one sha256 per family, equal to 2026-12-05's), a 64-vCPU x86-64 Linux machine, one
Galaxy S25 Ultra (SM8750, Android 15), the reference on a Mac's GPU; its 600 answers equalled
2026-12-05's on every family.

| fine-tune | bundle bytes | NPU exact match | NPU, 2026-12-05 | float32 | conversion cost, paired (95%) | discordant | same NPU answer as 2026-12-05, of 600 | newly right / newly wrong | ms per row, median / mean |
|---|---|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | 460,097,327 | 0.6183 ±0.0389 | 0.6317 | 0.6433 ±0.0383 | +0.0250 ±0.0251, not resolved | 59 | 550 | 12 / 20 | 70.1 / 74.4 |
| Qwen3-0.6B | 781,864,851 | 0.7033 ±0.0365 | 0.6900 | 0.7083 ±0.0364 | +0.0050 ±0.0193, not resolved | 35 | 533 | 21 / 13 | 319.7 / 328.0 |
| Qwen2.5-0.5B-Instruct | 655,380,179 | 0.7533 ±0.0345 | 0.7567 | 0.7800 ±0.0331 | +0.0267 ±0.0185, resolved | 32 | 585 | 4 / 6 | 158.8 / 160.1 |
| MiniCPM5-1B | 1,107,809,689 | 0.6833 ±0.0372 | 0.6800 | 0.6867 ±0.0371 | +0.0033 ±0.0139, not resolved | 18 | 558 | 11 / 9 | 239.9 / 241.7 |

- **The graph is the same.** Stages 1–3 of gemma-3-270m-it, run by both exporters on one Mac with
  the same 64 prompts, gave prefill/decode graphs with the same operations, types, shapes and
  scales and byte-identical constants; only the order of the prefill graph's operations differs.
- **The calibrated ranges moved.** Between the two gemma-3-270m-it bundles above, 72 of the 313
  compiled input and output tensors kept their scale and the rest moved by up to 2.8%, on the
  same prompts and different machines.
- **Calibration is slower.** One profiled prefill step on the Mac's CPU took 309–317 ms with
  ai-edge-litert 2.4.1 and 125–128 ms with 2.3.0.dev20260925; the same step without the
  profiler took 82–83 and 73–77 ms.
- **Stage 4 has moved since.** `convert litertlm --npu` now compiles a language model with
  litert-torch-nightly 0.12.0.dev20261221 and the Qualcomm SDK nightly 2.6.0.dev20261221, which
  brings QAIRT 2.53.0.261127; a Gemma 3 270M file compiled on that QAIRT is in *On LiteRT-LM 0.21.0*.

## The CPU and the GPU on a Mac

Each path was run through the script `verify` runs for it, unchanged except for
the backend, on an Apple M5 Pro with litert-lm 0.18.0 from PyPI: once or twice on
the CPU and three times on the GPU, four for option scoring. The kernel showed
the GPU working for every GPU run it was read on: a reading at the engine's end
in the runs of the table, and in the verify runs below a reading before and
after that grew. The text and option-scoring runs used the
emotion bundle from *The three passing bundles on a phone* and its 300 rows.
The tool runs used `google/functiongemma-270m-it` converted by litetune 0.7.1
(`dynamic_wi8_afp32`) and 20 single-turn requests, each with its own
declarations: constrained decoding off, 128 tokens at most. The EmbeddingGemma 2
runs used the banking77 int8 file from *litetune end to end*.

| path | the CPU against the GPU | the GPU, run against run |
|---|---|---|
| text, one-word answers (300) | the same text on 300 | identical |
| text, longer answers (20, median 225 characters) | the same text on 3 | identical |
| the same 20 through litert-lm's own CLI | the same text on 3 | identical |
| tools (20) | the same reply on 15 | identical |
| option scoring (300) | the same top option on 299 or 300 | 1 to 3 rows per run with wrong scores, up to 13.8 nats away |
| EmbeddingGemma 2 vectors (300) | cosine median 0.990460, minimum 0.975487 | identical |

- On every backend, the CLI and `verify`'s text script gave the same text as
  each other on all 20 longer answers. The difference between the CPU and the
  GPU is litert-lm's, not litetune's. The longer GPU answers usually part from
  the CPU's within the first sentence and then read as different text.
- On the five tool requests where the CPU and the GPU differed, the GPU:
  - dropped a "." from an e-mail address and a "," from a place;
  - added a word to a message body;
  - lengthened a map query;
  - on one request, called the tool where the CPU asked for the date.

  Where both called a tool, it was the same function.
- The CPU repeated its option scores bit for bit; the GPU did not. Its bad rows
  fell at different places in each of four runs, and the top option changed on
  1 of 1,200 decisions. Scoring each option on an Engine of its own, with no
  rewind, gave six rows more than 5 nats from the CPU's scores. The rewind is
  therefore not the cause. Over the 300 decisions, the GPU took a median of 69.55 ms
  per decision and the CPU 179.8 ms.
- flutter_edge_ai's `createDecider`, on its own build of the runtime, on the
  same Mac's GPU repeated its scores bit for bit. It ran four times on the same
  emotion file and 300 rows, and four times each on three other decision
  bundles (300, 60 and 60 rows). So the bad rows are not the GPU's whatever runs
  on it; the next bullet finds them with one accelerator.
- The package links LiteRT's GPU accelerator statically, and on macOS it is the
  WebGPU one, which loading `libLiteRtMetalAccelerator.dylib` from disk does not
  replace (litert-lm 0.18.0 and 0.19.0). flutter_edge_ai's own build of the
  runtime, a v0.18.0 libLiteRtLm that loads its accelerator from a file, ran
  the same option-scoring script, four runs of the same 300 rows with each
  accelerator from LiteRT-LM's v0.18.0 `prebuilt/macos_arm64`. With the WebGPU
  accelerator 298 rows were identical in all four runs; with the Metal
  accelerator all 300 were. litert-lm 0.18.1 and 0.19.0, no fp32 override and
  another `cache_dir` left the bad rows in place.
- `verify --backend gpu` therefore scores a decision bundle on macOS twice, the
  second time in reverse order. The rows the two runs differ on are scored in a
  third run, five times each in a shuffled order, and `verify` keeps the scores
  most of a row's seven readings gave, when no other did as often; a tie, or no
  two alike, fails the harness. In every run measured a row's right scores
  repeated bit for bit and its wrong ones were never the same twice; whether two
  wrong readings can coincide is not measured. A family that scores each option
  on an Engine of its own (Qwen 3.5) is refused on the GPU: its GPU work is on
  Engines that close, the kernel's reading does not show it, and the rule was
  measured with one Engine that rewinds. The scores are the WebGPU
  accelerator's; flutter_edge_ai's Metal scores were not compared with them, and
  the float twin is checked on the CPU. On an emotion checkpoint trained and
  converted with F1's flags and splits (litetune 0.7.1), `verify` on this Mac,
  with three copies in the third run then:

  | | CPU | GPU |
  |---|---|---|
  | status | passed | passed |
  | top option equal to the reference's (300 rows) | 0.9967 | 1.0000 |
  | answer equal to the reference's, abstentions included | 0.9933 | 0.9900 |
  | mean KL, reference to runtime | 3.94e-04 | 1.38e-04 |
  | rows the two GPU runs differed on | | 0 |

  An earlier GPU run of the same files, with tests running beside it, differed
  on 9 of the 300 rows between its first two runs, and a third run of one row
  each did not settle row 253. That row, scored 36 times in three processes, gave
  the same scores 33 times and other scores once in each process: a process got
  a wrong reading however few rows it scored. So the third run scores each row
  several times, five now, which spreads a process's few wrong readings over
  more of them.
- `verify --backend gpu` on the EmbeddingGemma 2 file passed the same gate as on
  the CPU, both on this Mac:

  | | CPU | GPU |
  |---|---|---|
  | candidate, 10-shot | 0.9317 | 0.9311 |
  | reference | 0.9312 | 0.9312 |
  | per-draw conversion cost | -0.0011 to +0.0004 | -0.0011 to +0.0023 |
  | cosine to the reference, mean / minimum | 0.99928 / 0.98909 | 0.9969 / 0.944174 |
  | median per text | 43.43 ms | 11.71 ms |
  | verify, wall time | 12 min 33 s | 6 min 21 s |

  The Python EmbeddingEngine takes no activation data type, so the GPU computes
  in the precision litert-lm picks: the file's own `prefer_activation_type` if
  it declares one, F16 otherwise.
- One Mac and one runtime version. The phone in *The three passing bundles on a
  phone* gave the same GPU option scores on a repeat of the emotion session.
- The M5 Pro's CPU has SME2. The CPU's option scores and its column of the
  verify table were taken at four threads, the text and tool runs at the
  runtime's default thread count. On such a CPU Google's litert-lm 0.18.0 wheel
  gives results that depend on the thread count (XNNPACK #11789). Checked
  2026-11-01 on the same Mac with the int8 bundle of *The decision reference on
  MPS*: on 50 rows four threads moved per-token scores from one thread's by up
  to 0.481 nats on 12 rows and changed no top option, and at the runtime's
  default count 1 of 60 of its texts differed from the text with SME hidden.
  The 300-row figures, the tool replies and the EmbeddingGemma 2 CPU figures
  were not measured again. `verify` now runs LiteRT-LM on one thread on such a
  CPU.

## The GPU on Windows and Linux

Measured 2026-11-06 with litert-lm 0.18.0 from PyPI on two machines: Windows 11 on
an Intel Core Ultra (Panther Lake, 16 logical CPUs) with its integrated Intel Arc
B390, and Ubuntu 22.04 on an 8-vCPU Intel Xeon @ 2.20GHz with an NVIDIA L4, driver
580.178.04. On both the package's GPU path is LiteRT's WebGPU accelerator, linked
into the package, and the runtime names on stderr the adapter it selected:

| | adapter line |
|---|---|
| Windows | `Intel(R) Arc(TM) B390 GPU, arch=xe-3lpg, vendor=intel, backend=Direct3D 12, adapterType=Integrated GPU` |
| Ubuntu, with `libnvidia-gl-580-server` and `libegl1` | `NVIDIA L4, arch=lovelace, vendor=nvidia, backend=Vulkan, adapterType=Discrete GPU` |
| Ubuntu, with `libnvidia-gl-580-server`, without `libegl1` | `llvmpipe (LLVM 15.0.7, 256 bits), arch=software, vendor=mesa, backend=Vulkan, adapterType=CPU / Software` |

- Without `libegl1` NVIDIA's Vulkan driver could not load `libEGL.so.1`, Vulkan
  offered only Mesa's llvmpipe, and the runtime used it without an error. An
  EmbeddingGemma 2 picture with the text tower "on the GPU" took 11,443 ms there,
  against 585 ms with both towers on the CPU backend; Gemma 4 E2B failed to build
  its engine (a 384 MiB buffer binding against llvmpipe's 128 MiB limit). With
  `libegl1` installed the same picture took 527 ms and one text 15 ms, and Gemma 4
  E2B answered one prompt in 1.6 s against 2.7 s on the CPU backend, with "colours"
  where the CPU wrote "colors" and otherwise the same reply; `nvidia-smi` listed the
  process with 3,151 MiB.
- On Windows the per-process GPU engine counters
  (`Win32_PerfRawData_GPUPerformanceCounters_GPUEngine`) had no instance for the
  process before its engine was built, had instances once a GPU engine existed, and
  their running time grew with work: from 60,343 to 30,493,406 (100 ns units) over
  40 embeddings, all of it on one adapter's engines.
  A CPU engine's process had none at either reading.

`verify --backend gpu` reads those signals. On Windows: the counters at the two
points macOS reads its kernel, counted only on the adapter the runtime named, whose
LUID the driver script gets from DXGI's adapter list, and only on counters present
at both readings. On Linux: the adapter line, and the run counts as measured on the
GPU only when that adapter is NVIDIA's and `nvidia-smi` also lists the process after
the work on a host with one NVIDIA GPU; otherwise it is said as "selected", and a
finished run with no line fails the harness.
On every platform a software adapter fails the harness. Run on Windows with
litetune at `cc4bdbe` and on the L4 at `792ba63` (both unreleased; each run
directory's `wheel.txt` has its wheel's sha256, `14cd2c7b…` and `f469d534…`, and
its file-for-file match to the commit), on the beans int8 file and checkpoint
of *EmbeddingGemma 2 on images: beans* and the emotion decision bundle of *The CPU
and the GPU on a Mac*:

| | Windows, Arc B390 | Linux, NVIDIA L4 |
|---|---|---|
| beans, status | inconclusive | inconclusive |
| beans, candidate / reference, k=10 mean | 0.9347 / 0.9287 | 0.9400 / 0.9287 |
| beans, cosine to float32, mean / min | 0.9589 / 0.7431 | 0.9578 / 0.7038 |
| beans, ms per picture, median (text tower on the GPU, vision on the CPU) | 291.0 | 446.4 |
| beans, what established the GPU | the Arc's counters grew from 382,400 to 2,247,383,261 | the L4's adapter line, and `nvidia-smi` listed the process at 450 MiB on the host's only NVIDIA GPU: a context held there, not a reading of each operation |
| decision, status | failed the harness | passed |
| decision, top option / answer equal to the reference's (300 rows) | | 1.0000 / 0.9933 |
| decision, mean KL, reference to runtime | | 2.23e-04 |
| decision, rows the first two GPU-backend runs differed on | 111 | 0 |
| decision, ms per decision, median | | 105.3 |

- On Windows the decision bundle's first GPU-backend run was observed on the Arc
  (its counters grew from 1,727,474 to 233,204,940), and its second, in reverse
  order, scored 111 of the 300 rows differently. Five more readings of each in a
  third run settled none of the 111. The record keeps only the first run's
  reading: at `cc4bdbe` a refused repeat dropped the others' (kept since), so
  whether the second and third ran on the Arc is not recorded. No score came up
  twice and more often than any other. `verify` failed the harness, as the repeat
  rule is written to; there are no Windows GPU decision numbers. On macOS the same rule settled a few rows of 300
  (*The CPU and the GPU on a Mac*); on the L4 the two runs agreed on all 300.
  Why: *Why the decision failed on Intel Arc*, below.
- DXGI listed two adapters on the Windows machine: the Arc B390 and the Microsoft
  Basic Render Driver, DXGI's software adapter. The process held counters on both; all its engine time was on the
  Arc's, and the Basic Render Driver's stayed at 0. The first Windows records,
  taken before the reading was restricted to the selected
  adapter, summed both and named an instance on the software adapter; the totals agree
  only because the other adapter's time was 0.
- The beans gates were inconclusive for the reason in *EmbeddingGemma 2 on images:
  beans*: at 300 held-out rows no draw's interval fits under the 0.01 threshold.
  The same file on the same Windows machine's CPU scored 0.9327 at 363.5 ms per
  picture (*The same int8 file on a Mac's CPU and GPU, and on Windows*). On
  Windows Google's file ran on the GPU too and scored 0.8333.
- Both machines ran the same checkpoint (`65bca52c`) and int8 file (`36e54790`).
  The beans record as shipped predates `tune` recording the processor files'
  digests, and `verify` refused it; both runs used the record with the digests
  added, as on the Mac and on Windows before, whose four files' digests matched.
- An earlier decision run on Linux, at `770b825` (from a wheel whose digest was
  not kept; the manifest records version 0.7.3), passed with the same numbers and
  was recorded as asked for, not as observed: the scoring script set the runtime's
  log to ERROR before building its engine, so the adapter line, logged at INFO,
  was never written, although `nvidia-smi` listed the process with 876 MiB. Since
  `679fac9` the script quiets the log once the engine exists.
- With `VK_ICD_FILENAMES` pointing at Mesa's llvmpipe ICD on the same Linux host,
  `verify --backend gpu` on beans failed the harness: the candidate's script read
  the llvmpipe line from its stderr once its engine existed and stopped, and the
  candidate check named the adapter and the variable that chose it.
- The L4 records name the adapter's vendor as `nvidia`,
  and nvidia-smi's reading in each lists one GPU on the host, the L4, with the process's row on it. The same two runs at `cc4bdbe`,
  before the reading carried the GPU count, gave the
  same accuracies, cosines and agreements; the Windows rule changed since
  `cc4bdbe` only for two adapters of one name, and the Windows records list one
  hardware adapter of that name, so they read the same under `792ba63`.
- The forced llvmpipe run above was taken at `cc4bdbe`.
- Not run on these machines: the text and tool paths on the GPU. Their reading is
  the same code and is held by tests, not by a run.

### Why the decision failed on Intel Arc

Measured 2026-11-07 with scripts outside this repository, on the emotion decision
bundle above and its first 40 held-out prompts, on two Windows 11 machines with
integrated Intel GPUs under Direct3D 12: the Panther Lake (Core Ultra X7 358H, Arc
B390, driver 32.0.101.8864) and a Lunar Lake (Core Ultra 7 258V, Arc 140V, driver
32.0.101.8826), each GPU named by the runtime's adapter line. The repeat rule read the
failure as unsettled scores. There is run-to-run variation (below), but not only that:
on these GPUs LiteRT-LM's GPU path gave other answers than its CPU path, pass after pass,
in option scoring and in plain generation:

| | answers that differ from the same machine's CPU, 40 prompts |
|---|---|
| Panther Lake, greedy replies through a Conversation, litert-lm 0.18.0 | 10 in each of two passes, the same 10 |
| Panther Lake, the same, litert-lm 0.19.0 | 9 in each of two passes, the same 9 |
| Lunar Lake, the same, litert-lm 0.18.0 | 12 and 11 in two passes |
| Panther Lake, top option of verify's scoring sequence, 0.18.0 | 10, 11 and 11 in three passes |
| Lunar Lake, the same | 9 and 10 in two passes |
| Apple M5 Pro (Metal), the same, against the Panther Lake's CPU | 0 in each of two passes |

- The two Intel CPUs gave the same scores, 0.0 apart.
- Within one engine the scores depend on what ran before: the same 40 prompts in
  reverse order scored 15 differently. A new engine for every prompt removed most of
  that, not all: two of 20 prompts were still 10.8 and 12.9 nats from the CPU's
  scores (their top option the CPU's).
- Not the scoring sequence: scoring each option in a session of its own (no
  checkpoint), no second prefill of the last prompt token, and float16 activations
  each left 9 or 10 top options of 40 unlike the CPU's. Neither host-side change tried
  removed the divergence: a 0.3 s pause after every prefill and every scoring call
  (not after the checkpoint and the rewind) left 11 top options of 40 unlike the CPU's
  in both passes, and `LITERT_LM_SYNC_EXECUTION=1`, tried on generation only, left 10
  (0.18.0) and 9 (0.19.0) replies of 40 unlike the CPU's. Whether host-side
  synchronisation around the checkpoint and rewind plays a part was not tested.
- Shorter prompts were hit more often: on the Panther Lake the 37 of 60 prompts more than
  0.5 nats from the CPU had 52 to 82 tokens, the 23 within it 63 to 97.
- The beans EmbeddingGemma 2 file scored 0.9347 on the same GPU and 0.9327 on that
  machine's CPU (above); its vectors were not compared row by row.
- Not run: litert-lm 0.19.0 on the Lunar Lake, Dawn's Vulkan backend on these GPUs (the
  package offers no switch), discrete Arc GPUs, other drivers, other models, and
  flutter_edge_ai's Windows GPU library.

A trigger, found 2026-11-08 on the Panther Lake: the 8-token prefill signature `convert`
added to every decision bundle. google/gemma-3-270m-it, untuned, exported
by litert-torch-nightly 0.10.0.dev20260926 (`dynamic_wi8_afp32`) in ways that differ only in
`--prefill_lengths`; 40 short prompts, the first "What is the capital of France? Answer in one
word.", each in a new Conversation, greedy, 32 tokens at most, then the same 40 in reverse
order on the same GPU engine. The command kept for the no-flag row ran litert-lm 0.19.1 with
the GPU at fp32 activations; the commands for the three `--prefill_lengths` rows were not
kept:

| export | GPU | replies unlike the CPU's, of 40 | empty GPU replies | forward vs reverse order |
|---|---|---|---|---|
| `--prefill_lengths=8` | Arc B390 | 30 | 34 | 1 differs |
| `--prefill_lengths=8,128` (what decisions used) | Arc B390 | 30 | 33 | 3 differ |
| `--prefill_lengths=128` | Arc B390 | 17 | 4 | 0 |
| no flag (the exporter's default, 128) | Arc B390 | 17 | 4 | 0 |
| `--prefill_lengths=8`, `8,128`, or no flag | Apple M5 Pro (Metal) | 14 each | 4 each | 0 |

- 17 and 14 are this model's ordinary GPU-against-CPU wording differences; with a `prefill_8`
  signature the Arc answered the first prompt ("Paris") and left most later ones empty. The
  emotion decision bundle above (`8,128`), run with the same prompts (its activation type
  not recorded), gave 27 replies of 40 unlike the CPU's on 0.19.1 and 35 on
  `litert-lm-nightly` 0.20.0.dev20261106. Reported as google-ai-edge/LiteRT-LM#4460.
- So decision bundles are exported with the 128-token signature only from the change that
  adds this paragraph on; a decision bundle converted by litetune 0.8.2 or earlier carries
  `prefill_8`, and converting it again drops it. Whether a fine-tuned decision without it
  agrees with the CPU on an Arc GPU was not measured, nor `prefill_8` on the Arc 140V.

### A GPU cache built on a software adapter

Measured 2026-11-07 on Ubuntu 22.04 with an NVIDIA A100 40GB (driver 580.178.04), litert-lm
0.18.0 from PyPI, with the beans picture bundle of *Gemma 4 E2B tuned on pictures: beans*
(`dynamic_wi8_afp32`, seed 0), a fresh copy of the file for each experiment, two held-out
pictures, greedy, text and vision on the GPU, through a script outside this repository.
LiteRT-LM given its default cache (`cache_dir=""`, what the CLI passes and what litetune's
text driver passed) writes its GPU caches beside the model, named after the file:
`<model>_<mtime>_<size>_mldrift_weight_cache.bin` and `…_mldrift_program_cache.bin`, and
`<model>.vision_encoder_<mtime>_<size>_mldrift_…` for the vision encoder.

| run, in order, on one fresh copy | replies to the two pictures |
|---|---|
| `VK_ICD_FILENAMES` set to Mesa's llvmpipe ICD, default cache | none (the engine did not finish), but the two `…_mldrift_…cache.bin` files were written |
| the NVIDIA GPU, the same default cache | ` இரண்டாம் இரண்டாம் இரண்டாம் …` for both (the first 60 characters printed) |
| the NVIDIA GPU, no cache (`:nocache`) | `angular_leaf_spot` for both, the label |

- On another fresh copy, a cache written by an F16 run (the GPU default) and read by an
  fp32 run gave the label for both pictures, as did both runs without a cache: a cache
  written under another activation type did no harm here. One run cannot tell whether
  what spoiled the llvmpipe cache was the software adapter or that its engine never
  finished building.
- Found because `verify --backend gpu` of that bundle generated the same repeated word for
  every picture: beside it lay a weight cache written in the same second as an earlier
  GPU run on that host whose runtime named llvmpipe, before `libegl1` was installed. The same
  verify driver given no cache answered with the labels.
- So a `verify --backend gpu` that refuses llvmpipe (*The GPU on Windows and Linux*) leaves
  such a cache behind, and up to 0.8.0 the next text or picture GPU run of that file,
  whose driver passed the default cache, read it. The tool path passed no cache
  directory at all; what LiteRT-LM does then was not measured. The change that adds this
  section gives litetune's text, picture and tool-path GPU engines a cache directory of
  their own (EmbeddingGemma 2 already had one per run, decisions use none).
- Given a directory of its own, LiteRT-LM 0.18.0 wrote every cache there and nothing beside
  the model: on an Apple M5 Pro's GPU, the unconstrained copy of this bundle with text and
  vision given the GPU (the label for both pictures) left `…_mldrift_{weight,program}_cache.bin`,
  `….vision_encoder_…_mldrift_{weight,program}_cache.bin` and `…vision_adapter.xnnpack_cache`
  in that directory, and the beans EmbeddingGemma 2 file likewise, its `.text_encoder_` and
  `.vision_encoder_` caches included. That was this measurement's script, not a litetune run.
- Not run: a cache built on one hardware GPU read on another, Windows and macOS caches,
  litert-lm 0.19.0.

## LoRA files on one base

Measured 2026-11-25 to 2026-11-26 on a Mac mini's CPU (Apple M5 Pro), LiteRT-LM 0.20.0 from
PyPI, with `google/gemma-3-270m-it` (FunctionGemma 270M's architecture). Every adapter is
rank 16 (alpha 32), trained two epochs on emotion and one on banking77 and CLINC150. The base is exported once by `convert --lora-slots 16`
through litert-torch's converter, and each adapter is written for it by `convert --for-base`.
"Merged" in the parity rows is the same tuned weights merged and exported by the same
converter without slots (`convert --lora-slots 0`), so the two differ only in how the adapter
reaches the runtime.

**Parity: base plus adapter against the merged model**, per-token scores of every option on
the held-out decision rows:

| task, recipe | rows | max per token | top option agrees | accuracy merged / adapter |
|---|---|---|---|---|
| emotion, float32 | 500 | 9.5e-5 nats | 1.000 | 0.864 / 0.864 |
| emotion, `dynamic_wi8_afp32` | 500 | 2.57 nats | 0.966 | 0.860 / 0.842 |
| emotion, `dynamic_wi8_afp32`, second run | 1,000 | 3.69 nats | 0.981 | 0.904 / 0.906 |
| banking77 (77 options), `dynamic_wi8_afp32` | 600 | 16.8 nats | 0.818 | 0.548 / 0.567 |
| CLINC150 (151 options), `dynamic_wi8_afp32` | 1,500 | 21.1 nats | 0.845 | 0.509 / 0.506 |

In float32 the two are the same function. On an int8 base they are not, by construction: the
merged model quantises W + BA, the adapter adds a float32 BA to a quantised W. Across the four
int8 rows the adapter's accuracy is 1.8 points below the merged model's once and within 2 points
either way otherwise; no difference was tested for significance.

**What the training targets cost.** The runtime names LoRA inputs for attention only
(`lora_atten_(q|k|v|o)_…`), so in these runs an adapter trained q, k, v and o, where
litetune's merged path trains all seven projections (since #164 an adapter trains all seven
by default: *Seven projections by default*, below). The float32 reference of each, one seed per arm:

| | emotion | banking77 | CLINC150 |
|---|---|---|---|
| reference: merged, seven projections / adapter, q, k, v, o | 0.913 / 0.908 | 0.608 / 0.565 | 0.663 / 0.634 |
| `verify` on the runtime, int8, 200 rows: merged (litetune 0.9.1, LiteRT-LM 0.19.1) / adapter | 0.890 / 0.895 | 0.565 / 0.500 | 0.615 / 0.622 |
| `verify` status: merged / adapter | passed / failed_gate | failed_gate / failed_gate | failed_gate / failed_harness |

The failures are the decision gates of *Decisions: a model that chooses among options*. On
banking77 and CLINC150 both paths fail, and emotion's merged run passed. On banking77 and
CLINC150 the runtime's top option is the reference's on fewer than 95 % of the 200 rows either
way (merged 0.930 and 0.935, adapter 0.865 and 0.860). Emotion's adapter run failed the abstain
budget: 7.4 % wrong among 954 answered rows, a 95 % lower bound of 0.0609 against the 0.05
budget (the merged run, 5.76 % wrong, passed with a lower bound of 0.0456).
CLINC150's adapter run also failed the harness: its float twin differed from the reference by
1.18e-3 nats on 4 rows, against a 1e-3 limit. That difference is not diagnosed.

**Size and switching.** The int8 base is 285.3 MB and each adapter 5.96 MB, against 455.8 MB for
each task's int8 `.litertlm` from litetune's merged path (`export_hf`): three tasks are 303 MB
one way and 1.37 GB the other. The same tuned weights merged through the slotted base's
converter (`convert --lora-slots 0`) are 284.3 MB, so the smaller size of one task is the
exporter's; what the adapter path saves is every further task's copy of about 285 MB. One base
and the three adapters on the CPU, `scripts/lora_switch.py` with 4 threads, four rounds, each
session one short prefill and one target scored: the Engine loaded in 367 ms; a session with an
adapter used for the first time took 70 ms (median), with one already used 51 ms, the same as a
session without one. Peak resident memory (`ru_maxrss`, a high-water mark) rose by 2.6, 5.6 and
6.9 MiB as each adapter was first used, and did not grow over rounds 1 to 3 (about +0.05 MiB).

**Adapters on the MLP too.** LiteRT-LM 0.20.0 binds a LoRA input by name and
byte size only and never checks the layer number in its name, so `convert litertlm
--lora-slot-targets all` adds gate, up and down slots named `lora_atten_q_{a,b}_prime_weight_<1000|2000|3000 +
layer>`, and the PyPI wheel binds them. This is undocumented behaviour (asked upstream as
google-ai-edge/LiteRT-LM#4827). On emotion, 1,000 rows, a seven-projection adapter against the
seven-projection merged model: float32 max 5.1e-5 nats, top option identical on every row, accuracy
0.913 both; int8 top option agrees on 0.990, accuracy 0.915 merged and 0.913 adapter. On float32
bases, 40 prompts × 6 options, 520 tokens: a q, k, v, o adapter on the MLP-slotted base equals the
same adapter on an attention-only base (3.2e-5 nats), and the base with no adapter equals a plain
export (1.7e-4 nats).

What it buys, float32 reference accuracy on 600 held-out rows, rank 16, one epoch, three seeds.
CLINC150's accuracy is over the 493 in-scope rows of the 600. These quality runs use a 600-row
CLINC150 held-out split, not the 1,500-row one above, so seed 0's numbers differ from those
above:

| task | q, k, v, o | all seven projections | difference per seed |
|---|---|---|---|
| banking77 | 0.572 (0.565 / 0.550 / 0.600) | 0.619 (0.608 / 0.628 / 0.622) | +4.3 / +7.8 / +2.2 points |
| CLINC150 | 0.605 (0.615 / 0.619 / 0.582) | 0.657 (0.649 / 0.657 / 0.663) | +3.4 / +3.9 / +8.1 points |

All six pairs favour seven projections; no interval was computed.

**Gemma 3 1B and FunctionGemma 270M, on Linux.** Measured 2026-11-30 to 2026-12-01 with the same
protocol on Linux x86-64: LiteRT-LM 0.20.0 from PyPI on its CPU (`Intel(R) Xeon(R) CPU @
2.30GHz`), training and the float32 reference on an NVIDIA T4 in float32. Rank 16, emotion two
epochs and banking77 one, the splits of the tables above. These are the first runs of the
adapter path on the Linux wheel; on every row the file changed the scores by 8.5 to 36 nats and
a second run without it changed nothing (0 nats), so the file was bound.

| model, task | float32: max per token, top option agrees, accuracy merged / adapter | int8: top option agrees, accuracy merged / adapter | `verify` of the adapter |
|---|---|---|---|
| Gemma 3 1B, emotion (500 rows) | 5.9e-5 nats, 1.000, 0.916 / 0.916 | 0.986, 0.912 / 0.910 | passed (reference 0.906, runtime 0.885) |
| Gemma 3 1B, banking77 | 2.8e-4 nats, 1.000, 0.667 / 0.667 (60 rows) | 0.865, 0.585 / 0.570 (200 rows) | failed_gate: top option the reference's on 0.880 of 200 rows |
| FunctionGemma 270M, emotion (500 rows) | 8.1e-5 nats, 1.000, 0.922 / 0.922 | 0.978, 0.912 / 0.926 | failed_gate: 7.4 % wrong among 959 answered rows, lower bound 0.0606 against 0.05 |
| FunctionGemma 270M, banking77 | 1.6e-4 nats, 1.000, 0.500 / 0.500 (60 rows) | 0.790, 0.460 / 0.475 (200 rows) | failed_gate: top option the reference's on 0.815 of 200 rows |

The float32 banking77 rows are 60 because a 200-row run of the 1B model through the runtime did
not finish within the script's two hours. As on Gemma 3 270M, the failed gates are the decision
gates, and each float twin matched its reference (4.0e-5 to 7.1e-4 nats on the 1B, 6.2e-5 on
FunctionGemma emotion). Files: the 1B int8 base is 1,026.3 MB and each adapter 12.0 MB, against
1,025.1 MB for the same weights merged through the same converter; FunctionGemma's int8 base is
285.3 MB and each adapter 5.96 MB. Switching on that machine, 4 threads: Gemma 3 1B loaded in
2.95 s and a session took 998 ms with an adapter already used, 997 ms without one; FunctionGemma
746 ms and 253 ms against 251 ms. Peak resident memory rose by 10.9 and 11.5 MiB (1B) and 5.9 and
5.8 MiB (FunctionGemma) as each adapter was first used.

**Qwen 3, Qwen 2.5 and MiniCPM5, through `export_hf`.** Measured 2026-12-05 to 2026-12-06 with the
protocol of the Linux paragraph above, on the same kind of machine (LiteRT-LM 0.20.0 from PyPI on an
`Intel(R) Xeon(R) CPU @ 2.30GHz`, training and the float32 reference on an NVIDIA T4 in float32), from a
wheel of the branch's first commit; the commits after it change refusals, reports and the JSON
record beside a base, not the exporter's command line or the slots script's code. Rank 16, emotion two epochs and banking77 one. These bases are
exported through `export_hf` with the slots added in its process, and the merged twin is the same
tuned weights through the same exporter without them (`convert --lora-slots 0`). On every row the file
changed the scores by 2.3 to 34.5 nats, and a second run without it changed nothing (0 nats), so the
file was bound.

| model, task | float32: max per token, top option agrees, accuracy merged / adapter | int8: max per token, top option agrees, accuracy merged / adapter | `verify` of the adapter |
|---|---|---|---|
| Qwen3-0.6B, emotion (500 rows) | 9.0e-5 nats, 1.000, 0.898 / 0.898 | 2.47 nats, 0.976, 0.906 / 0.908 | failed_gate: answers, abstentions included, the reference's on 0.935 of 200 rows |
| Qwen3-0.6B, banking77 | 1.1e-4 nats, 1.000, 0.700 / 0.700 (60 rows) | 4.24 nats, 0.905, 0.690 / 0.680 (200 rows) | failed_gate: answers the reference's on 0.945 of 200 rows |
| Qwen2.5-0.5B-Instruct, emotion (500 rows) | 1.5e-4 nats, 1.000, 0.906 / 0.906 | 2.07 nats, 0.988, 0.904 / 0.902 | failed_gate: 7.2 % wrong among 915 answered rows, lower bound 0.0586 against 0.05 |
| Qwen2.5-0.5B-Instruct, banking77 | 2.7e-4 nats, 1.000, 0.667 / 0.667 (60 rows) | 4.62 nats, 0.900, 0.695 / 0.680 (200 rows) | failed_gate: top option the reference's on 0.920 of 200 rows |
| MiniCPM5-1B, emotion (500 rows) | 8.3e-5 nats, 1.000, 0.916 / 0.916 | 1.56 nats, 0.986, 0.918 / 0.920 | failed_gate: 6.6 % wrong among 893 answered rows, lower bound 0.0529 against 0.05 |

As before, the failed gates are the decision gates; each float twin matched its reference (7.7e-5 to
5.3e-4 nats). MiniCPM5 ran on emotion only, at the Hub revision its base was exported from
(ac83f81): a first adapter, trained on the revision the run had pinned (87179e5), was refused by
`convert --for-base` because the base had been exported from a newer `main`.
Files, int8: Qwen3-0.6B's base is 771.0 MB and each adapter 18.4 MB, against 771.1 MB for
the same weights merged; Qwen2.5-0.5B-Instruct's 647.6 MB and 8.7 MB, against 647.4 MB. MiniCPM5-1B's
1,098.3 MB and 16.6 MB, against 1,098.2 MB. Switching on that machine, 4 threads, `scripts/lora_switch.py`
(its fixed prompt, four rounds): Qwen3-0.6B loaded in 4.34 s and a session took 1,061 ms with an adapter
already used, 1,063 ms without one; Qwen2.5-0.5B-Instruct 3.45 s and 589 ms against 592 ms; MiniCPM5-1B
(one adapter) 2.00 s and 1,121 ms against 1,117 ms. Peak resident memory rose by 17.9 and 17.6 MiB
(Qwen3), 8.6 and 8.4 MiB (Qwen2.5) and 14.5 MiB (MiniCPM5) as each adapter was first used, and not at
all over the later rounds.

Not measured for these families: a size other than the one in the table, GPU, NPU, and MLP slots
on Qwen 2.5 and MiniCPM5 checkpoints (below: Qwen3-0.6B, and tiny random models of all three; all
three later in "Seven projections by default").

**Qwen 3.5, through `export_hf`.** Qwen/Qwen3.5-0.8B @ `2fc06364` has 24 layers: 6 `full_attention`
layers with q, k, v and o (q twice the heads' width, for its output gate) and 18 `linear_attention`
layers, a gated delta net that projects through `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`
and `out_proj`. Its exporter traces a static copy of the checkpoint, so the slots script hooks that
copy. Measured 2026-12-07 on Linux (LiteRT-LM 0.20.0 from PyPI on an `Intel(R) Xeon(R) CPU @ 2.20GHz`, 4 threads; training and the
float32 reference on an NVIDIA L4 in float32), rank 16, emotion two epochs, banking77 one, prompt
mode `runtime_rendered`.

Which projections an adapter should reach was measured first, in PyTorch, with litetune's own
training and reference scoring and only the projection list changed (one run each, seed 0): q, k, v
and o (on the six full-attention layers), litetune's seven names (its merged Qwen 3.5 run), and the
seven plus the linear-attention layers' five.

| projections | emotion, 1,000 rows | banking77, 600 rows |
|---|---|---|
| q, k, v, o | 0.873 | 0.758 |
| the seven | 0.883 | 0.748 |
| the seven and the linear-attention five | 0.899 | 0.742 |

Paired on the same rows, only one difference resolves: on emotion the twelve projections score
0.026 ±0.018 above q, k, v and o (88 discordant rows); on banking77 they score 0.017 ±0.032 below
(98). The others are within ±0.033 and unresolved. Neither direction holds across the two tasks, so
the linear-attention projections get no slots: the merged delivery and `--adapter-targets all`
train the seven names, neither adapter target set includes the five, and the merged model an
adapter is held to would not carry them. Slots on them do bind: on a tiny
random Qwen 3.5 a file with only those filled moved the scores by 1.16 nats.

Then litetune's own commands from this branch (`convert litertlm --lora-slots 16`, `tune --delivery
adapter`, `convert litertlm --for-base`, `verify --lora-file --float-twin`, `bundle`), emotion:

| adapter | `verify` on the int8 base | reference / runtime accuracy, top option and answer agree | file |
|---|---|---|---|
| `--adapter-targets attention` | failed_gate: answers, abstentions included, the reference's on 0.940 of 200 rows (0.95 needed) | 0.873 / 0.855, 0.970, 0.940 | 4.4 MB |
| `--adapter-targets all` | passed | 0.883 / 0.855, 0.995, 0.990 | 25.6 MB |

Every option was scored on an Engine of its own (`fresh_engine`, LiteRT-LM#3165), the binding probe
too: the file changed the probe's scores by 3.44 and 7.09 nats, and a second run without it by 0;
the float twins were 6.7e-5 and 1.46e-4 nats from the reference. A decision took a median of 20.4 s
and 18.7 s. The reference accuracies are the PyTorch run's above to the third decimal: the same
training, delivered as an adapter.

Base plus file against the merged twin through the same exporter, from the PyTorch runs above
(the spike's own slots script and file writer; emotion). Each file changed the probe's scores by
3.5 to 7.2 nats, and a second run without it by 0:

| adapter | float32, 60 rows: max per token, top option agrees, accuracy merged / adapter | int8, 200 rows: max per token, top option agrees, accuracy merged / adapter |
|---|---|---|
| q, k, v, o | 5.7e-5 nats, 1.000, 0.800 / 0.800 | 1.40 nats, 0.975, 0.895 / 0.900 |
| the seven | 4.2e-5 nats, 1.000, 0.767 / 0.767 | 1.00 nats, 0.995, 0.880 / 0.875 |
| the seven and the linear-attention five | 4.2e-5 nats, 1.000, 0.817 / 0.817 | 1.32 nats, 0.990, 0.875 / 0.865 |

Files, int8: the base is 1,036.5 MB with attention slots and 1,037.0 MB with MLP slots too;
the same tuned weights merged through the same exporter are 1,036.8 MB. Each
adapter file is 4.4 MB (q, k, v, o) or 25.6 MB (the seven). Switching on that machine, 4 threads, `scripts/lora_switch.py` (one adapter, four
rounds): the Engine loaded in 2.48 s and 2.45 s; a session took 710 ms with the attention adapter
and 746 ms with the seven-projection one, against 710 ms and 733 ms without. The first prefill
raised peak resident memory by 365 and 391 MiB; the adapters' first use by 0.5 and 15.4 MiB more.

MLP slots through `export_hf` on the other families: Qwen3-0.6B, emotion, `--adapter-targets all`
on a base with `--lora-slot-targets all`, float32, 60 rows: 6.1e-5 nats, top option agrees on every
row, 0.817 / 0.817; the file changed the probe by 19.8 nats. Tiny random Qwen 3, Qwen 2 and Llama
(MiniCPM5's architecture) models, three layers, on a Mac's CPU: 9.5e-7 nats against the merged
model on each.

Traps on the way, each refused or failing loudly: a LoRA file's tensor names carry the `lora_`
prefix the signature inputs do, and without it `run_prefill` fails with no message; and rank 4 slots
made `run_prefill` fail with no message on the same wheel and model, where rank 16 worked.

Not measured: GPU, NPU (a base with slots is not compiled for one), Gemma 3 1B and FunctionGemma
on a Mac, ranks other than 16, and a runtime built from the public LiteRT-LM source, which at
v0.20.0 answers a text LoRA with "Lora is not supported." (`resource_manager.cc`).

**Gemma 4 E2B, through `export_hf`.** google/gemma-4-E2B-it has 35 layers. Its full-attention
layers (every fifth) have a head size of 512 against 256 on the others, and its last 20 layers
reuse the keys and values of earlier layers and have no k or v projection (transformers 5.16.1,
`Gemma4TextAttention`). So the base gets q and o slots on all 35 layers and k and v slots on layers
0–14: 200 slots, each sized by its own layer, under the layer's own index. LiteRT-LM 0.20.0 fills
each of the model's LoRA inputs from the file by name, so the missing k and v slots need nothing at
runtime. The base also carries the vision encoder, exported as for a checkpoint trained on
pictures. Measured 2026-12-07 on Linux with litetune's own commands from this branch (`convert
litertlm --lora-slots 16`, `tune --delivery adapter`, `convert litertlm --for-base`, `verify
--lora-file --float-twin`, `bundle`), Hub revision `4adf1574`, LiteRT-LM 0.20.0 from PyPI on an
`Intel(R) Xeon(R) CPU @ 2.20GHz` (4 threads for `verify`, 6 for parity); training and the float32
reference on an NVIDIA A100 in float32. Rank 16 (alpha 32) on q, k, v and o of the text tower,
emotion two epochs, banking77 one, prompt mode `runtime_rendered`.

| task | `verify` on the int8 base | reference / runtime accuracy, top option and answer agree | float twin |
|---|---|---|---|
| emotion | passed | 0.907 / 0.900, 0.995, 0.985 | 1.49e-4 nats |
| banking77 (77 options) | failed_gate: 16.9 % wrong among 89 answered rows, lower bound 10.7 % against the 5 % budget | 0.773 / 0.765, 0.955, 0.970 | 3.64e-4 nats |

banking77 fails on the abstain rule; every banking77 adapter in this section failed a gate, and
every check of the file itself passed here. `bundle` wrote the emotion decision into its file; banking77's file it wrote with the measured
tensors and no decision, which it adds only after a passed or inconclusive `verify`.

Base plus file against the merged twin through the same exporter (`--lora-slots 0`):

| task | float32: rows, max per token, top option agrees, accuracy merged / adapter | int8: rows, max per token, top option agrees, accuracy merged / adapter |
|---|---|---|
| emotion | 100, 2.6e-4 nats, 1.000, 0.930 / 0.930 | 500, 7.80 nats, 0.984, 0.920 / 0.916 |
| banking77 | 20, 1.96e-3 nats, 1.000, 0.800 / 0.800 | 100, 10.4 nats, 0.950, 0.790 / 0.820 |

The file changed the probe's scores by 18.3 and 8.2 nats (float32), and a second run without it by
0. The banking77 float32 maximum is above every other float32 maximum in this section (4.2e-5 to
2.8e-4); the mean is
1.3e-5 and the median of each row's maximum 3.1e-4. Where it comes from, on the same 20 rows: the
base with slots and no file against a base exported without slots, 0.0 nats on every token, so
neither the exporter nor the empty slots add anything; and in PyTorch on the CPU in float32, the
tuned weights merged against the base with the adapter unmerged, 2.5e-4 nats at most (5.4e-5 on
20 emotion rows). The rest is
the runtime's float32 arithmetic on two different sets of weights, which this does not take apart.

Files: the int8 base is 5,237.9 MB with the vision encoder and its slots; the merged text-only
twin 5,071.8 MB. Each adapter file is 21.5 MB. Switching on that machine, 8 threads,
`scripts/lora_switch.py` (the two adapters, four rounds): the Engine loaded in 5.31 s; a session
took 602 ms on an adapter's first use, 580 ms on a switch between them and 581 ms without one. The
first prefill raised peak resident memory by 320 MiB and the two adapters by 15.8 MiB each.

Pictures were first measured outside litetune, which then refused an adapter on picture rows because
`verify` measured a file on decision rows only (it measures pictures through a file since; "Every task
through a file", below): an adapter on the same four projections, trained on beans
pictures (865 rows, two epochs) at revision `3e22461f` and written as a file for a base exported
with the same slots by a standalone script, gave, on 300 held-out
pictures on the CPU, the merged twin's text on 293 rows in int8 (exact answers 0.917 merged, 0.933
with the file) and on all 100 rows tried in float32; the base without the file answered 0.480 in int8. Exported
with the audio encoder too, the vision and audio sections of a base with slots were byte for byte
those of the same export without.

**Seven projections by default.** Measured 2026-12-07 to 2026-12-08, from a wheel of main at
`0b55908` (0.11.0), on the machine kind of the Linux paragraphs above (LiteRT-LM 0.20.0 from PyPI on
an `Intel(R) Xeon(R) CPU @ 2.30GHz`, 4 threads; training and the float32 reference on an NVIDIA T4 in
float32). Rank 16, emotion two epochs and banking77 one, `runtime_rendered`, the splits and Hub revisions
of the rows above, seed 0. Each model ran two arms on bases of their own: q, k, v and o
(`--lora-slot-targets attention`, `--adapter-targets attention`) and the seven projections (`all` for
both). The q, k, v, o arm reproduced the earlier Linux rows to the digit (Gemma 3 270M's earlier rows
are the Mac's, above, and differ). Each adapter was also verified
on the float32 base (`--model` and `--float-twin` the `--recipe none` export).

`verify --lora-file` on the int8 base, 200 rows. Agreement is the runtime's top option and its answer,
abstentions included, against the reference's (0.95 needed); "abstain" is the gate on the reference's
own held-out rows (the 95 % lower bound of its error on answered rows, 0.05 allowed):

| model, task | q, k, v, o | seven projections |
|---|---|---|
| Gemma 3 270M, emotion | passed (0.980 / 0.950) | failed_gate: abstain, lower bound 0.0505 (0.990 / 0.990) |
| Gemma 3 270M, banking77 | failed_gate: agreement 0.800 / 0.960 | failed_gate: agreement 0.935 / 0.990 |
| FunctionGemma 270M, emotion | failed_gate: abstain 0.0606 (0.995 / 0.965) | passed (1.000 / 0.990) |
| FunctionGemma 270M, banking77 | failed_gate: agreement 0.815 / 0.960 | failed_gate: agreement 0.895 / 0.945 |
| Gemma 3 1B, emotion | passed (0.990 / 0.990) | failed_gate: abstain 0.0584 (0.985 / 0.975) |
| Gemma 3 1B, banking77 | failed_gate: agreement 0.880 / 0.885 | failed_gate: agreement 0.895 / 0.955 |
| Qwen3-0.6B, emotion | failed_gate: agreement 0.990 / 0.935 | failed_gate: abstain 0.0543 (0.985 / 0.990) |
| Qwen3-0.6B, banking77 | failed_gate: agreement 0.940 / 0.945 | passed (0.955 / 0.965) |
| Qwen2.5-0.5B-Instruct, emotion | failed_gate: abstain 0.0586 (0.985 / 0.975) | passed (1.000 / 0.995) |
| Qwen2.5-0.5B-Instruct, banking77 | failed_gate: agreement 0.920 / 0.965 | passed (0.955 / 0.960) |
| MiniCPM5-1B, emotion | failed_gate: abstain 0.0529 (0.995 / 0.975) | passed (0.985 / 0.980) |

Every agreement failure in either arm passed on the float32 base, with agreement 1.000: the int8 base
is the cause (the merged model quantises W + BA, the adapter adds a float32 BA to a quantised W). On
banking77 the seven projections' top-option agreement is the higher on every model (0.895–0.955
against 0.800–0.940). The abstain gate is computed from the reference alone, so it fails identically on
both bases and says nothing about how the adapter reaches the runtime; it failed for three models in
each arm, a different three.

Over training seeds (`tune --seed`, emotion, int8 base), Gemma 3 270M seeds 0–4 and Qwen3-0.6B seeds 0–2:

| | seven projections | q, k, v, o |
|---|---|---|
| passed | 5 of 8 | 3 of 8 |
| agreement failures (lowest answer agreement) | 0 (0.965) | 2 (0.930, 0.935) |
| abstain failures | 3 | 3 |

Qwen3-0.6B's seed 1 was trained and its reference scored on the CPU, the others on the T4.
Run through litetune's own threshold fit and check on synthetic calibrated rows (500 calibration, 1,000
held-out, 2,000 trials), the abstain gate fails 14 % to 17 % of trials; the trained models' held-out
error on answered emotion rows was 0.046–0.077, above every simulated mean (0.050 to 0.051) on 21 of
24 runs.

Cost of the seven projections, same machine: files 15.3 MB against 6.0 MB (Gemma 3 270M, FunctionGemma),
52.3 against 12.0 (Gemma 3 1B), 40.4 against 18.4 (Qwen3-0.6B), 35.3 against 8.7 (Qwen2.5-0.5B-Instruct),
44.9 against 16.6 (MiniCPM5-1B); int8 bases 0.1 to 0.4 MB larger. `verify`'s median decision took 0 to
13 % longer on 10 of the 11 model and task pairs and 41 % longer on Qwen2.5 emotion, one run per arm. With
`scripts/lora_switch.py` (4 threads, four rounds) a session with an adapter already used took as long as
one without in both arms. A session with an adapter used for the first time took longer with the
seven projections (Gemma 3 1B 1,365 against 1,108 ms, MiniCPM5-1B 1,700 against 1,437 ms, Qwen2.5 800
against 716 ms), and peak resident memory rose by 14.8 to 49.9 MiB at that first use, against 5.8 to
17.8 MiB. Base plus file against the merged twin in float32, 60 rows, ten model and task
pairs: 3.5e-5 to 9.0e-4 nats per token, top option identical on every row (Gemma 3 1B banking77 was
stopped after two hours). On this evidence `--delivery adapter` trains the seven projections and
`--lora-slots` exports MLP slots by default, except on Gemma 4 E2B.

Not measured here: a GPU or NPU, a seven-projection file through litertlm_dart or on a phone, ranks
other than 16, CLINC150, and the spread over seeds on banking77 or on the other four models.

**Every task through a file: generation.** Measured 2026-12-08 from wheels of branch
`feat/lora-all-tasks` (each run's wheel by commit in the record), on the machine kind of the Linux
paragraphs above (LiteRT-LM 0.20.0 from PyPI on an `Intel(R) Xeon(R) CPU @ 2.30GHz`, 4 threads;
training and the float32 reference on an NVIDIA T4 in float32). Rank 16, seven projections, seed 0,
`runtime_rendered`, the banking77 split of the rows above trained as text without `--decision` (one
epoch), scored `exact-text` on the 600 held-out rows.

First, with LiteRT-LM's Python API directly (greedy, one conversation per prompt, up to 128 tokens),
Gemma 3 270M @ `ac82b4e8`, 200 held-out rows and 8 prompts outside the task whose answers run long:

| | float32 | int8 |
|---|---|---|
| base + file, answer text identical to the merged model's | 200 of 200 rows, 8 of 8 long answers | 175 of 200 rows, 1 of 8 long answers |
| base without the file, answer text identical to the merged model's | 0 of 200 | 0 of 200 |
| exact match: merged / base + file / base alone | 0.600 / 0.600 / 0.010 | 0.575 / 0.575 / 0.005 |

In float32 the long answers were 67 to 206 characters, identical character for character; without the
file they left the merged model's at character 0 to 92. Every generated text of base + file was the
merged model's, so on this base the file reached every decode step and not prefill alone. In int8 the
two differ by construction, as for decisions: the merged model quantises W + BA, the base adds a
float32 BA to a quantised W.

**A file dropped in decode.** A random tiny Qwen3 (2 layers, hidden 64) exported by
google-ai-edge/litert-torch#1321 puts its LoRA inputs on the prefill signatures only; LiteRT-LM 0.20.0
then applies a file in prefill and runs a decode signature without it. With a random rank-16 file, on
the CPU: prefilling a prompt with the file and without it and scoring three tokens after it moved the
scores by 0.247 nats on that base, and by 0.203 on the same model exported with LoRA inputs on prefill
and decode, so such a probe cannot tell the two apart. Prefilling one token and scoring the 13 after it
moved them by 0.0 on the #1321 base and by 0.299 on the other: the token after the first is computed by
decode. Greedy text from that one-token prefill was the same with the file and without it on the #1321
base, and differed on the other. `verify`'s binding probe now prefills one token and scores the rest
(`evaluate.lora_probe`, and the decision path's probe likewise); `evaluate.lora_probe` refuses the #1321
base with this file and passes the other (0.0 and 0.299 nats). On a family whose session puts a start token first, that token is prefilled with the file too,
which is why `verify` requires `--float-twin` for a generative `--lora-file`: the twin's target tokens
are scored by decode on every family.

**The twin's tolerance on tool calls.** `verify --lora-file` compares the float32 base with the file to
the PyTorch reference token by token on the first four held-out rows' expected completions, each cut to
240 characters. On FunctionGemma 270M's tool calls (mobile-actions, `--declarations`) that difference
was 1.02e-3 nats, over the 1e-3 the decision path holds its twin to. The same four rows and targets,
scored by the same scripts on the float32 export of the merged checkpoint, with no file, were 1.07e-3
from PyTorch, and 1.06e-3 with the targets cut to 64 characters: the largest difference on the fourth
token of every call both times. The difference is the runtime's arithmetic on this text, not the
file's, so `verify` holds FunctionGemma's twin to 2e-3 on a tool-path run; its text runs and its
decisions keep 1e-3.

**Every task through a file: the matrix.** The same machines, from wheels of the branch at the
commits each run's record names. Per family and task: `tune --delivery adapter` (the seven
projections; q, k, v and o on Gemma 4 E2B), `convert litertlm --for-base` for the int8
(`dynamic_wi8_afp32`) and the float32 base of the family, the merged path (`convert litertlm` of the
same tune run's model), `verify` of each against the float32 reference, and `bundle --lora-file`.
Text: the banking77 rows above, one epoch in float32, 600 held out (200 on Gemma 4 E2B). Tool calls:
FunctionGemma 270M on google/mobile-actions through the tool path (`--declarations`), one epoch in
float32, micro-batch 2, 640 held out. Pictures: beans, 300 held out; audio clips: Speech Commands, 300
of 700 held out; both two epochs, batch 8, one picture or clip per forward, in bfloat16, `tune`'s
default. Decisions: emotion, two epochs in float32. Gemma 4 E2B trained on an A100 40GB, the rest on
the T4; every runtime number on the 4-thread CPU. Exact match, call accuracy for tool calls; in
brackets the conversion cost against the reference, * where the paired interval resolves it; "file =
merged" counts the rows where the int8 base with the file gave the merged int8 bundle's answer (its
text, or on the tool path its parsed calls):

| model | task | reference | merged int8 | base int8 + file | base fp32 + file | file = merged (int8) | statuses |
|---|---|---|---|---|---|---|---|
| FunctionGemma 270M | text | 0.593 | 0.602 (-0.008) | 0.605 (-0.012) | 0.593 (+0.000) | 522/600 | passed/passed/passed |
| FunctionGemma 270M | tool calls | 0.919 | 0.906 (+0.013*) | 0.911 (+0.008) | 0.919 (+0.000) | 626/640 | passed/passed/passed |
| Gemma 3 270M | text | 0.623 | 0.603 (+0.020*) | 0.622 (+0.002) | 0.623 (+0.000) | 525/600 | passed/passed/passed |
| Gemma 3 1B | text | 0.665 | 0.677 (-0.012) | 0.670 (-0.005) | 0.665 (+0.000) | 545/600 | passed/passed/passed |
| Qwen3-0.6B | text | 0.723 | 0.717 (+0.007) | 0.718 (+0.005) | 0.723 (+0.000) | 562/600 | passed/passed/passed |
| Qwen2.5-0.5B-Instruct | text | 0.697 | 0.702 (-0.005) | 0.703 (-0.007) | 0.697 (+0.000) | 571/600 | passed/passed/passed |
| MiniCPM5-1B | text | 0.702 | 0.703 (-0.002) | 0.710 (-0.008) | 0.702 (+0.000) | 579/600 | passed/passed/passed |
| Qwen3.5-0.8B | text | 0.762 | 0.758 (+0.003) | 0.762 (+0.000) | 0.762 (+0.000) | 578/600 | passed/passed/passed |
| Gemma 4 E2B | text | 0.850 | 0.845 (+0.005) | 0.850 (+0.000) | 0.850 (+0.000) | 196/200 | passed/passed/passed |
| Gemma 4 E2B | pictures | 0.960 | 0.963 (-0.003) | 0.960 (+0.000) | 0.963 (-0.003) | 297/300 | passed/passed/passed |
| Gemma 4 E2B | audio clips | 0.937 | 0.927 (+0.010) | 0.923 (+0.013*) | 0.927 (+0.010) | 297/300 | passed/passed/passed |

Every file was shown bound by the probe of these runs' wheels, which prefilled a prompt and so did not
yet isolate decode (above): with the file against without it, 2.5 to 32.3 nats against 0.0 between two
runs without it, and 1.7 to 12.7 nats on the runs whose wheel also probed the engine that
generated. The float32 base with the file was within 6.2e-5 to 6.1e-4 nats per token of the reference
on text, pictures and audio clips, and 1.02e-3 on tool calls (above). It gave the reference's answer on
every text row of every family and scored as the reference on tool calls (0.919 both); its answer was
the reference's on 0.997 of the beans rows and 0.980 of the Speech Commands rows. The merged float32
export of the beans checkpoint was not made: the disk ran out, and the file's float32 run does not
need it.

Decisions (emotion, the split above) as LoRA files, by the abstain rule of #163 (a wheel of main at
`ff57717`), each verify on the file's tune run, merged and as a file on both bases:

| model | merged int8 | base int8 + file | base fp32 + file |
|---|---|---|---|
| FunctionGemma 270M | failed_gate: the abstain threshold is certified | failed_gate: the abstain threshold is certified | failed_gate: the abstain threshold is certified |
| Gemma 3 270M | passed | failed_gate: runtime answers agree with the reference | passed |
| Gemma 3 1B | passed | passed | passed |
| Qwen3-0.6B | passed | passed | passed |
| Qwen2.5-0.5B-Instruct | passed | passed | passed |
| MiniCPM5-1B | passed | passed | passed |
| Qwen3.5-0.8B | passed | passed | passed |
| Gemma 4 E2B | passed | passed | passed |

FunctionGemma 270M's failure is the reference's own: no abstain threshold on its calibration rows could
be certified, so all three fail together. Gemma 3 270M's int8 file gave the reference's top option on
0.990 of 200 rows and its answer, abstentions included, on 0.945, under the 0.95 the gate asks.

**In an app, through litertlm_dart 0.20.1.** Measured 2026-12-05. litertlm_dart 0.20.1 from
pub.dev fetches the native build `native-v0.20.1`: LiteRT-LM v0.20.1 with that package's
patches, among them a backport of LiteRT-LM PR #2508 that loads a text LoRA. litetune 0.10.3
built the files, Gemma 3 270M on emotion as above: slotted bases at rank 16 in float32 and
`dynamic_wi8_afp32`, one adapter (q, k, v, o, two epochs) written by `convert --for-base` for the
int8 base and used on both, and the merged twins (`convert --lora-slots 0`, both recipes). Each
run went two ways on the package's native library:

- scores, the protocol of the parity table above: litetune's runtime scoring sequence (the prompt
  rendered by a conversation, prefilled in a session without a prompt template, a checkpoint,
  each option and the end of turn scored, a rewind) through the package's raw C API bindings,
  the file on every session and the rank on the engine;
- answers, as an app gets them through the public API: `EngineConfig(loraRank: 16)`, per row a
  new `Conversation` with `ConversationConfig(loraConfig: LoraConfig(loraPath: …))` and a greedy
  sampler, `sendMessage`, at most 16 output tokens.

The desktop is a plain Dart program (`dart run`) on a Mac mini's CPU (Apple M5 Pro, 4 threads),
500 held-out rows. The phone is the same code as a Flutter app's integration test on a Galaxy S25
Ultra (SM-S938U1), 200 rows. Both row sets are spread through the 1,000 held-out rows as
`scripts/lora_parity.py` spreads them.

**The file is bound.** On the first row a session with the file scored up to 17.95 nats (float32
base) and 20.65 nats (int8 base) away from a session without it on the same engine, on the Mac and
on the phone's CPU alike, and a second session without it was 0 nats from the first. Without the
file the base answered in sentences ("The answer is **sadness**.", "The emotion expressed is
**sadness**."): none of 500 answers on the Mac was an option's id, on either base. With it, all
500 were. On the CPU no call refused the file and none raised an error.

| where, recipe | rows | scores: max per token, top option agrees, accuracy merged / adapter | answers: identical, accuracy merged / adapter |
|---|---|---|---|
| Mac CPU, float32 | 500 | 7.1e-5 nats, 1.000, 0.924 / 0.924 | 1.000, 0.924 / 0.924 |
| Mac CPU, int8 | 500 | 2.38 nats, 0.982, 0.910 / 0.912 | 0.982, 0.910 / 0.912 |
| Galaxy S25 Ultra CPU, float32 | 200 | 6.9e-5 nats, 1.000, 0.895 / 0.895 | 1.000, 0.895 / 0.895 |
| Galaxy S25 Ultra CPU, int8 | 200 | 2.00 nats, 0.975, 0.890 / 0.885 | 0.975, 0.890 / 0.885 |
| Galaxy S25 Ultra GPU, float32 | 200 | 5.9e-5 nats, 1.000, 0.895 / 0.895 | not run |
| Galaxy S25 Ultra GPU, int8 | 200 | 1.84 nats, 0.975, 0.905 / 0.890 | 0.975, 0.905 / 0.890 |

The same files through Google's LiteRT-LM 0.20.0 wheel on another machine, whose CPU the run did
not record (`scripts/lora_parity.py`, the same 500 rows): float32 6.2e-5 nats, top option agrees
on every row, 0.924 both; int8 2.76 nats, 0.982, 0.906 merged and 0.912 adapter. Each option's
total score on the Mac through litertlm_dart against the wheel: in float32 within 1.0e-4 nats,
top option the same on all 500 rows, merged and adapter; in int8 up to 2.16 nats apart, top
option the same on 0.992 (merged) and 0.980 (adapter) of rows. This run does not separate the
machine from the runtime version (0.20.1 against 0.20.0) in that int8 difference.

On the phone's GPU (OpenCL, Adreno) the scores ran with float32 activations and no weight cache,
as litetune's runtime script asks; the file moved the first row by 17.95 nats (float32 base) and
20.00 nats (int8 base), and a second session without it by 0. GPU float32 scores were within
1.1e-4 nats per token of the phone's CPU, top option the same on all 200 rows. The answers'
engine on the GPU first failed to start ("Failed to modify graph with delegate"), with and
without the adapter: by default the GPU writes its weight cache beside the model, and the app
could not write in the directory the test had put the models in (`Permission denied` on the
`…mldrift_weight_cache.bin` file). With `EngineConfig.cacheDir` set to the app's own temporary
directory, int8 answers ran, identical with the runtime's default activations and with float32.

Per row on the phone, int8, answers took 188 ms (adapter) and 185 ms (merged) on the CPU, and
232 ms and 251 ms with the adapter on the GPU (float32 and default activations).

This run adds a phone's GPU to the list above that begins "Not measured: GPU, NPU". Still not
measured: the NPU and a runtime built from the public source (both as that list says;
litertlm_dart 0.20.1 also refuses an adapter on an NPU engine before any native call), iOS,
litertlm_dart on Windows or Linux, a Mac's GPU through litertlm_dart, Gemma 3 1B and FunctionGemma
on a Mac or through litertlm_dart, float32 answers on a phone's GPU, and ranks other than 16.

**Through the C API in LiteRT-LM's release.** Measured 2026-12-09. Google's LiteRT-LM v0.20.1
release on GitHub carries `litert_lm_c_api-1.1.0.zip`, prebuilt C API libraries for Android, Linux,
macOS and Windows. Its macOS arm64 library, driven through the C API (rank 16 on the engine, the
file on each session's config), took a float32 Gemma 3 270M base with rank-16 slots on the
attention projections (sha256 `b9ee3006…`) and a rank-16 q, k, v, o adapter tuned on emotion for
two epochs (`f128d059…`). They are not the files of the litertlm_dart run above. On four held-out
emotion rows a session with the file scored the six options up to 13.5 nats away from a session
without it, a second session without it scored as the first did, and the greedy answers with the
file began with an option's id where those without it were prose or blank. On an Apple M5 Pro Mac
mini's CPU (one thread) and its GPU (WebGPU on Metal, fp32 activations; the process's GPU time
grew), every score and answer, with the file and without, was the one the library inside Google's
litert-lm-api 0.20.0 wheel from PyPI gave through the same calls on that backend, bit for bit; CPU
and GPU were within 3.5e-5 nats of each other. The archive's other libraries were not run, and a
build from the public v0.20.1 source answers a text LoRA as v0.20.0's does, "Lora is not
supported." (`resource_manager.cc`).

### int4 bases by GPTQ

Measured 2026-12-13. The int4 base (`convert litertlm --lora-slots 16 --recipe
dynamic_wi4b32_afp32`) and its merged twin (`--lora-slots 0`) were rounded to nearest until the
release after 0.11.2; they now get GPTQ's integers, as `convert` of a whole checkpoint does
([int4 by GPTQ](#int4-by-gptq)). A base serves adapters of several tasks, so four sources of
calibration rows were compared: rows the model writes itself (what a base gets with no
`--calibration-data`), the union of both tasks' training splits, the task's own split, and the
other task's split. Four models, rank 16, the family's default slots, one adapter per task
(`tune --delivery adapter`, one epoch, float32, `runtime_rendered`), 600 held-out rows each,
`--scorer exact-text`, LiteRT-LM 0.20.0 on a 64-vCPU Intel Xeon's CPU; banking77 is the split
above, emotion the published one. Each row is `verify --lora-file`'s conversion cost against
the tuned model (*R*: the paired interval resolves it):

| model, task | reference | int8 base + file | int4 rounded base + file | GPTQ, own rows | GPTQ, union of splits | GPTQ, task's split | GPTQ, other task's split | merged twin rounded | merged twin GPTQ |
|---|---|---|---|---|---|---|---|---|---|
| gemma-3-270m-it, banking77 | 0.6433 | −0.0017 ±0.0188 | +0.3333 ±0.0498 *R* | +0.0967 ±0.0339 *R* | +0.0767 ±0.0313 *R* | +0.0633 ±0.0313 *R* | +0.1300 ±0.0352 *R* | +0.4367 ±0.0549 *R* | +0.0433 ±0.0299 *R* |
| gemma-3-270m-it, emotion | 0.9033 | +0.0033 ±0.0103 | failed_smoke | +0.0367 ±0.0201 *R* | +0.0300 ±0.0179 *R* | +0.0467 ±0.0212 *R* | +0.0233 ±0.0179 *R* | failed_smoke | +0.0300 ±0.0167 *R* |
| gemma-3-1b-it, banking77 | 0.7567 | +0.0083 ±0.0142 | +0.0917 ±0.0298 *R* | +0.0467 ±0.0257 *R* | +0.0300 ±0.0231 *R* | +0.0500 ±0.0249 *R* | +0.0650 ±0.0275 *R* | +0.0883 ±0.0290 *R* | +0.0333 ±0.0217 *R* |
| gemma-3-1b-it, emotion | 0.8833 | +0.0000 ±0.0092 | −0.0150 ±0.0182 | +0.0133 ±0.0146 | +0.0050 ±0.0127 | +0.0000 ±0.0131 | +0.0050 ±0.0157 | −0.0100 ±0.0153 | +0.0150 ±0.0127 *R* |
| Qwen3-0.6B, banking77 | 0.7133 | −0.0050 ±0.0098 | +0.0433 ±0.0265 *R* | +0.0250 ±0.0193 *R* | +0.0033 ±0.0212 | +0.0350 ±0.0209 *R* | +0.0683 ±0.0267 *R* | +0.0350 ±0.0283 *R* | +0.0000 ±0.0113 |
| Qwen3-0.6B, emotion | 0.8950 | +0.0033 ±0.0113 | +0.0217 ±0.0224 | +0.0217 ±0.0157 *R* | +0.0150 ±0.0163 | +0.0133 ±0.0139 | +0.0250 ±0.0219 *R* | +0.0100 ±0.0196 | +0.0000 ±0.0122 |
| LFM2.5-350M, banking77 | 0.5833 | −0.0017 ±0.0157 | +0.1667 ±0.0378 *R* | +0.1333 ±0.0336 *R* | +0.0950 ±0.0318 *R* | +0.0883 ±0.0305 *R* | +0.1383 ±0.0356 *R* | +0.1967 ±0.0416 *R* | +0.0467 ±0.0236 *R* |
| LFM2.5-350M, emotion | 0.8483 | +0.0117 ±0.0118 | +0.0367 ±0.0226 *R* | +0.0083 ±0.0193 | +0.0083 ±0.0199 | +0.0083 ±0.0204 | +0.0467 ±0.0261 *R* | +0.0250 ±0.0233 *R* | +0.0017 ±0.0150 |

*failed_smoke*: `verify` stopped before scoring, because 113 of the 600 answers through the
rounded gemma-3-270m-it base (436 of the rounded merged twin's) repeated themselves past its
threshold. Paired on the same rows, the GPTQ base + file against the rounded one, own rows and
union of splits: gemma-3-270m-it banking77 +0.2367 ±0.0469 and +0.2567 ±0.0457, gemma-3-1b-it
banking77 +0.0450 ±0.0283 and +0.0617 ±0.0275, Qwen3-0.6B banking77 +0.0183 ±0.0271 and
+0.0400 ±0.0269, LFM2.5-350M banking77 +0.0333 ±0.0361 and +0.0717 ±0.0356, Qwen3-0.6B
emotion +0.0000 ±0.0249 and +0.0067 ±0.0231, LFM2.5-350M emotion +0.0283 ±0.0247 and
+0.0283 ±0.0263; gemma-3-1b-it emotion −0.0283 ±0.0209 and −0.0200 ±0.0190, where the
rounded base scored above the reference and every GPTQ base sat within its interval of it.

- **GPTQ beats rounding on the base.** Against the rounded base on the same rows, the base
  calibrated on the union of the splits is better with the interval resolving it on five of the
  eight pairs, and the one calibrated on rows the model writes itself on three (gemma-3-270m-it
  and gemma-3-1b-it banking77, LFM2.5-350M emotion); on gemma-3-270m-it emotion the rounded base
  did not pass verify's smoke check. Both are worse on one pair, gemma-3-1b-it emotion, by the
  margin above.
- **Which rows.** Paired on the same rows, no source scored below the union of the two training
  splits with the interval resolving it on any pair, and the union's cost was the lowest of the
  four or within 0.02 of it everywhere. The other task's split scored below the union on five
  pairs (gemma-3-270m-it, gemma-3-1b-it, Qwen3-0.6B and LFM2.5-350M banking77, LFM2.5-350M
  emotion; −0.0350 to −0.0650), resolved, and above the task's own split on one
  (gemma-3-270m-it emotion, +0.0233 ±0.0212). Rows the model writes itself scored below the
  union on LFM2.5-350M banking77 (−0.0383 ±0.0344), resolved, and below or level with it,
  unresolved, on the other seven. The task's own split scored below the union on Qwen3-0.6B
  banking77 (−0.0317 ±0.0219).
- **A file on an int4 base still costs more than on int8.** The int8 base + file is within its
  interval of the reference on all eight pairs. On banking77 the GPTQ base + file keeps a
  resolved cost on gemma-3-270m-it, gemma-3-1b-it and LFM2.5-350M, on gemma-3-270m-it and
  LFM2.5-350M larger than the GPTQ merged twin's whatever the rows (on gemma-3-1b-it the union's,
  +0.0300, is level with the twin's +0.0333); why was not measured.
- **Same files, same sizes.** Every int4 base of a model is one size, rounded or GPTQ:
  158,958,454 bytes (gemma-3-270m-it), 572,015,477 (gemma-3-1b-it), 429,212,548 (Qwen3-0.6B),
  239,813,428 (LFM2.5-350M), against 285,361,003, 1,026,425,706, 771,408,766 and 431,735,598
  for int8. The bundle check passed on all 16 GPTQ bases and 8 GPTQ twins: on Gemma 3 every
  fully connected weight of the 126 (270M) or 182 (1B) GPTQ wrote, q, k and v fused into one
  weight per layer by the builder, and the table the embedding lookup and the output
  projection share, rounded to nearest as the quantizer rounds it.
- **What the GPTQ step took.** With rows the model writes itself / with a union file:
  gemma-3-270m-it 659 / 135 s at 5.5 / 4.9 GB peak, gemma-3-1b-it 1,322 / 561 s at 20.0 /
  13.4 GB, Qwen3-0.6B 999 / 435 s at 16.5 / 10.6 GB, LFM2.5-350M 490 / 225 s at 9.4 / 6.4 GB.
  The step's record keeps only its total time: writing the rows and calibrating on 2.3 to 3.5
  times as many tokens (36,203 against 15,858 on gemma-3-270m-it) are not separated.

Not measured: more than one seed or one draw of calibration rows, ranks other than 16, the GPU
or a phone, and bases of FunctionGemma, Qwen 3.5, MiniCPM5 and Gemma 4 E2B at int4.

## The same checkpoints as ONNX folders

`convert onnx` and `verify` of the folders it wrote, on 2026-12-06, at commit 08f9506 of the
branch that adds them, where the command was still spelled `convert --format onnx` (it
reports 0.10.4; the commits after it change the command's spelling, how a folder is published
and how a folder's `convert.json` is read, not what is built or measured).

Two checkpoints were trained for this, with that same code: `google/gemma-3-270m-it` @
`ac82b4e8` and `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae55760`, LoRA α32, rank 16, lr 2e-4, one
epoch, batch 8 as microbatches of 1, float32, `max_seq_length` 256, on the 2,400 training
rows of the banking77 split `0c7505b2b6f69ab1` [The two Qwen families, one size up](#the-two-qwen-families-one-size-up) uses, on an Apple M5 Pro's
GPU (MPS). Trained parameters 3,796,992 and 8,798,208, final loss 0.5281 and 0.4533. Prompt
mode `runtime_rendered`, which `tune` inferred and `verify` read back. These are new
checkpoints, so their float scores are not the earlier sections' (0.6717 and 0.7700 there).

Each was converted with `--recipe fp32 --recipe int8` and each folder verified on the 600
held-out rows with `--scorer exact-text --dump-rows`, the candidate on onnxruntime-genai
0.20.0 / onnxruntime 1.32.0 on the Mac's CPU, the float reference on the same CPU
(`LITETUNE_DEVICE=cpu`). Builder environment: torch 2.15.0, transformers 5.26.0, onnx 1.23.2.

| | float reference | fp32 folder | int8 folder |
|---|---|---|---|
| gemma-3-270m-it, fine-tuned | **0.6750** ±0.0375 | 0.6750, 0.0000 (0 discordant) | 0.6783, −0.0033 ±0.0146 *(unresolved, 20 discordant)* |
| same text as the reference | — | 600/600 | 573/600 |
| folder bytes | — | 1,173,069,156 | 591,218,460 |
| Qwen2.5-0.5B-Instruct, fine-tuned | **0.7700** ±0.0337 | 0.7700, 0.0000 (0 discordant) | 0.7717, −0.0017 ±0.0057 *(unresolved, 3 discordant)* |
| same text as the reference | — | 600/600 | 596/600 |
| folder bytes | — | 1,996,093,782 | 729,142,816 |

Cells are exact match, then the cost of conversion with its paired interval. On all four
verifies the folder's own template and tokenizer rendered the reference's token ids on all
600 prompts, and every generation stopped on one of the folder's eos ids, none at the
256-token cap.

**fp32 is the float model.** Both fp32 folders gave the reference's text on every row, so the
builder's graph run through onnxruntime-genai is a float twin the way LiteRT-LM's float export
is. **int8 costs nothing this sample resolves** on either model, at 50 % of the fp32 folder's
bytes for gemma-3-270m-it and 37 % for Qwen2.5-0.5B-Instruct.

**int4 is from a research run, before `convert onnx` existed.** On 2026-12-06 onnxruntime-genai's
builder built its default int4 (RTN, block 32, the tied embedding and head in int4 too) from
another gemma-3-270m-it, tuned with litetune 0.9.1 on the CPU on 2,400 banking77 rows, and a
script that re-implemented verify's float reference scored it on onnxruntime-genai 0.20.0's CPU
against 600 held-out rows: 0.4167 against the reference's 0.6750, a cost of 0.2583 ±0.0427,
resolved, 171 rows discordant. That run is why `convert onnx` refused int4 until #165,
which builds int4 as k_quant with the lm_head at int8 and leaves its cost to verify.

**What a folder does in an app is not this measurement.** Both folders' `genai_config.json`
sample (do_sample true; top_k 64 for gemma, 20 for Qwen), which verify overrides to greedy and
each `convert.json` names; the builder wrote Qwen2.5's `repetition_penalty` as 1.0 where the
checkpoint's `generation_config.json` says 1.1. onnxruntime-genai's own decoder drops special
tokens (`[236812, 106]` decodes to `4` there and to `4<end_of_turn>` through transformers), so
verify decodes the generated ids with the reference's transformers call.

**On Windows.** A wheel of the branch at commit cf8dd63 (and earlier at 988ee1e and
8c86cbc, with the same scores) installed on a Panther Lake laptop under Windows 11 with
Python 3.12. `convert onnx` converted the tuned gemma-3-270m-it above at fp32 and int8,
publishing each folder with `os.rename`, and a second run into the same folder was refused;
`convert litertlm` refused there before installing anything, as before. Both folders were
verified on the first 20 held-out rows, the reference on the same CPU:

| 20 rows | float reference | candidate | same text | cost |
|---|---|---|---|---|
| fp32, Windows | 0.80 | 0.80 | 20/20 | 0.0000 |
| int8, Windows | 0.80 | 0.75 | 18/20 | +0.0500 ±0.1500 *(unresolved, 1 discordant)* |
| int8, Mac | 0.80 | 0.80 | 18/20 | 0.0000 ±0.1500 *(unresolved)* |

The int8 folder answered one row differently on Windows than on the Mac; 20 rows resolve
nothing either way, and neither recipe was run over 600 rows there. The two machines'
folders are not byte-identical, though the checkpoint was (its `model.safetensors` has the
same sha256 on both):

- `model.onnx` is identical in both recipes, and so is every fp32 weight.
- The four rotary tables the builder computes itself (`cos_cache_*`, `sin_cache_*`) differ in
  21–31 % of their entries, by at most one float32 step (1.19e-7).
- The int8 folder's quantized weights (the 74 `*_Q8` tensors, 435,814,400 bytes) differ in
  146 bytes, each by one quantization step; their scales are identical. A value on a rounding
  boundary rounds one way on one machine and the other way on the other, which is a likely
  source of the one row, not a shown one.
- The text files carry CRLF line endings on Windows.

**Why the other families are refused (2026-12-06).** Observed with onnxruntime-genai
0.20.0 in the research run before `convert onnx` existed, and carried into its refusals
(`onnx_convert.py`). Superseded for three of the four: `convert onnx` now takes Qwen 3.5
([Qwen 3.5 as ONNX folders](#qwen-35-as-onnx-folders)), and MiniCPM5 and FunctionGemma,
FunctionGemma on the tool path too
([MiniCPM5, Granite 4.1, FunctionGemma and the tool path as ONNX folders](#minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders));
Gemma 4 was refused until 0.13.3, and converts since #240. As observed then:

- MiniCPM5 built and generated, but onnxruntime-genai's tokenizer refuses its tokenizer
  (`Invalid regex: \p{N}+`), and an app tokenizes with it.
- FunctionGemma built and generated, but onnxruntime-genai's template engine fails on its
  template given tools (`Trying to access property 'name' on null!`), so the tool path
  cannot be served from a folder.
- Qwen 3.5 was built and generated on one smoke prompt only, and its template renders a
  later turn with an empty `<think>` block the first turn's rendering lacks.
- Gemma 4: the builder routes it to a class written for gemma-4-26B-A4B, text only (read
  in the builder's source); no Gemma 4 checkpoint was built.

Not measured in this section: gemma-3-1b-it, Qwen 3 and Qwen2.5-1.5B through this path, either recipe on
Windows over 600 rows, a folder in flutter_edge_ai itself, any execution provider but the
CPU, and a second turn of a conversation. Later sections measure CUDA and WebGPU
([ONNX folders per execution provider](#onnx-folders-per-execution-provider)) and a Qwen3-0.6B
fine-tune on the CPU ([The tool path: Qwen and LFM](#the-tool-path-qwen-and-lfm)).

## ONNX folders per execution provider

`convert onnx` of the branch that builds a folder per execution provider (merged as #165), and `verify` of those
folders, on 2026-12-08. On the Mac the run spans commits 7cf727a to 4b67c6f of that branch, an
editable install (the commits between them change how a run is reported, not what is built or
generated); on Linux, commit 4b67c6f. Every number here is `litetune verify` on the 600 held-out
rows of the banking77 split `0c7505b2b6f69ab1`, `--scorer exact-text --dump-rows`.

Two checkpoints, trained for this with litetune 0.11.0 on an NVIDIA L4 (CUDA):
`google/gemma-3-270m-it` and `Qwen/Qwen2.5-0.5B-Instruct`, LoRA α32, rank 16, lr 2e-4, one epoch,
batch 8, float32, `max_seq_length` 256, on the split's 2,400 training rows. Trained parameters
3,796,992 and 8,798,208, final loss 0.5262 and 0.4557. These are new checkpoints, so their float
scores are not those of [The same checkpoints as ONNX folders](#the-same-checkpoints-as-onnx-folders).

`convert onnx --recipe fp32 --recipe fp16 --recipe int8 --recipe int4` wrote ten folders per
checkpoint: `cpu-fp32`, `cpu-int8`, `cpu-int4`, `cuda-fp16`, `cuda-int8`, `cuda-int4`,
`webgpu-fp32`, `webgpu-fp16`, `webgpu-int8`, `webgpu-int4`. int4 is k_quant with the lm_head at
int8. `cuda-fp32` and `cpu-fp16` were not built, each with its reason in the run's report.

### WebGPU on a Mac

The `webgpu-*` folders with `--backend gpu` on an Apple M5 Pro: onnxruntime-genai 0.20.0,
onnxruntime 1.32.0 and the `onnxruntime-ep-webgpu` 0.6.0 plugin, the reference on the Mac's GPU
(MPS), which verify chose and records as a hardware difference beside the conversion. Every run
reports `backend_observed`: the kernel showed the candidate's process doing work on the GPU while
it generated.

| | float reference | webgpu-fp32 | webgpu-fp16 | webgpu-int8 | webgpu-int4 |
|---|---|---|---|---|---|
| gemma-3-270m-it, fine-tuned | **0.6700** | 0.6700, 0.0000 ±0.0050 | 0.6700, 0.0000 ±0.0092 | 0.6750, −0.0050 ±0.0118 | 0.3233, 0.3467 ±0.0489 *(resolved)* |
| same text as the reference | — | 600/600 | 589/600 | 582/600 | 241/600 |
| folder bytes | — | 1,173,032,289 | 603,401,800 | 530,397,195 | 308,831,576 |
| Qwen2.5-0.5B-Instruct, fine-tuned | **0.7333** | 0.7333, 0.0000 ±0.0050 | 0.7350, −0.0017 ±0.0086 | 0.7333, 0.0000 ±0.0080 | 0.7083, 0.0250 ±0.0209 *(resolved)* |
| same text as the reference | — | 600/600 | 590/600 | 593/600 | 536/600 |
| folder bytes | — | 1,996,093,848 | 1,003,833,913 | 685,424,398 | 371,737,041 |

Cells are exact match, then the cost of conversion with its paired interval.
The `webgpu-fp16` and `webgpu-int8` folders here were built before 0.13.3, which sets
`enableMatmulFp32Accumulation` in such folders (#253); a folder converted since adds up its
MatMuls in float32 and has not been measured here.

**fp32 on WebGPU is the float model**: the reference's text on every row, for both. **fp16 and
int8 cost nothing this sample resolves.** **int4 costs, resolved, on both**: 0.3467 on
gemma-3-270m-it (the CPU's builder-default int4 cost a different checkpoint 0.2583 in the previous
section) and 0.0250 on Qwen2.5-0.5B-Instruct.

### CUDA and WebGPU on Linux, and the CPU's int4

The same two checkpoints, converted again by `convert onnx` at commit 4b67c6f and verified there,
on a Linux x86-64 host with one NVIDIA Tesla T4 (driver 580.196.07, Ubuntu 22.04): `cuda-*` and `webgpu-*` with `--backend gpu`, `cpu-int4` with `--backend cpu`.
CUDA ran in `onnx-runtime-cuda` (onnxruntime-genai-cuda 0.20.0, onnxruntime-gpu 1.32.0, the CUDA
13 libraries from PyPI), WebGPU in `onnx-runtime-webgpu` through Vulkan, with
`libnvidia-gl-580-server` and `libegl1` installed so that Vulkan lists the T4. The reference ran on
the T4 (CUDA), which verify chose. Every CUDA and WebGPU run reports `backend_observed`: nvidia-smi
listed the candidate's process on the host's only NVIDIA GPU after the work, holding 734 to 2,828
MiB.

| | float reference | cuda-fp16 | cuda-int8 | cuda-int4 | webgpu-fp32 | webgpu-fp16 | webgpu-int8 | webgpu-int4 | cpu-int4 |
|---|---|---|---|---|---|---|---|---|---|
| gemma-3-270m-it | **0.6700** | 0.6683, 0.0017 ±0.0050 | 0.6717, −0.0017 ±0.0108 | 0.3217, 0.3483 ±0.0490 *(resolved)* | 0.6700, 0.0000 ±0.0050 | 0.6650, 0.0050 ±0.0073 | 0.6717, −0.0017 ±0.0108 | 0.3167, 0.3533 ±0.0493 *(resolved)* | 0.3067, 0.3633 ±0.0489 *(resolved)* |
| same text | — | 599/600 | 586/600 | 240/600 | 600/600 | 595/600 | 586/600 | 239/600 | 237/600 |
| Qwen2.5-0.5B-Instruct | **0.7333** | 0.7350, −0.0017 ±0.0050 | 0.7333, 0.0000 ±0.0080 | 0.7117, 0.0217 ±0.0199 *(resolved)* | 0.7333, 0.0000 ±0.0050 | 0.7333, 0.0000 ±0.0080 | 0.7317, 0.0017 ±0.0086 | 0.7133, 0.0200 ±0.0207 *(unresolved)* | 0.7033, 0.0300 ±0.0207 *(resolved)* |
| same text | — | 599/600 | 592/600 | 537/600 | 600/600 | 592/600 | 592/600 | 537/600 | 539/600 |

The `webgpu-fp16` and `webgpu-int8` folders here were built before 0.13.3, which sets
`enableMatmulFp32Accumulation` in such folders (#253); a folder converted since adds up its
MatMuls in float32 and has not been measured here.

Folder bytes as on the Mac, for the folders both built: gemma-3-270m-it cuda-fp16 603,402,428,
cuda-int8 530,396,144, cuda-int4 308,830,525, cpu-int4 359,167,199; Qwen2.5-0.5B-Instruct
1,003,833,884, 685,422,138, 371,734,781 and 406,947,072.

The CPU's fp32 and int8 folders of these two checkpoints were verified earlier the same day, built
by `convert onnx` of litetune 0.11.0 (the same builder arguments as `cpu-fp32` and `cpu-int8` here)
and verified with the reference on the CPU (`LITETUNE_DEVICE=cpu`) on Linux x86-64:

| | float reference | cpu-fp32 | cpu-int8 |
|---|---|---|---|
| gemma-3-270m-it | **0.6700** | 0.6700, 0.0000 ±0.0050 (600/600 same text) | 0.6683, 0.0017 ±0.0142 (576/600) |
| Qwen2.5-0.5B-Instruct | **0.7333** | 0.7333, 0.0000 ±0.0050 (600/600) | 0.7383, −0.0050 ±0.0098 (591/600) |

**Across these runs.** fp32 gave the reference's text on every row wherever it was verified: the
CPU on Linux, and WebGPU on the Mac and on the T4. fp16 and int8 cost nothing this sample resolves on any
provider measured. int4 cost gemma-3-270m-it 0.35 to 0.36 on every provider, and
Qwen2.5-0.5B-Instruct 0.02 to 0.03, resolved on three of the four (the T4's WebGPU is 0.0007 short).
These are two checkpoints of two small models on one task.

**Not measured:** CUDA or WebGPU on Windows (litetune does not read where an onnxruntime run worked
there); GPUs other than the one T4 and the one M5 Pro; WebGPU on Linux with a GPU that is not
NVIDIA's; gemma-3-1b, Qwen 3 and Qwen2.5-1.5B on this path; any of these folders in
flutter_edge_ai.

**A WebGPU run on a software Vulkan device is refused.** The `webgpu-fp16` folder of
gemma-3-270m-it verified on 20 rows with the Vulkan loader pointed at Mesa's llvmpipe alone
(`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`): no generation ran, every row
says "Vulkan lists no GPU on this host, only: llvmpipe (LLVM 15.0.7, 256 bits) (cpu)" with the
packages to install, and verify finished `failed_harness`.

## MiniCPM5, Granite 4.1, FunctionGemma and the tool path as ONNX folders

`convert onnx` and `verify` of the branch that takes MiniCPM5, Granite 4.1 and FunctionGemma and
measures an ONNX folder on the tool path (merged as #231), on 2026-12-25: onnxruntime-genai 0.20.0, onnxruntime
1.32.0, for WebGPU the `onnxruntime-ep-webgpu` 0.6.0 plugin, for CUDA onnxruntime-genai-cuda
0.20.0 and onnxruntime-gpu 1.32.0. The runs on the Mac (an Apple M5 Pro) used an editable install
of the branch as it stood when they ran; the Linux runs used a wheel of it, built at the commit
named with each. Why each family was refused before, and what convert now writes into its
folder, is in [the ONNX section of docs/formats.md](docs/formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx):
MiniCPM5's pre-tokenizer pattern, and a template the runtime's template engine renders as
transformers does.

### banking77: MiniCPM5-1B and granite-4.1-3b

The 600 held-out rows of split `0c7505b2b6f69ab1`, `--scorer exact-text`. MiniCPM5-1B is the
checkpoint of [the 2026-12-05 NPU section](#verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05)
(`openbmb/MiniCPM5-1B` at `87179e5`, trained in float32 on a CPU). granite-4.1-3b was trained for
this on an NVIDIA A100-SXM4-40GB: `ibm-granite/granite-4.1-3b` at `c0650403`, LoRA rank 16, α 32,
lr 2e-4, one epoch, batch 8, bfloat16, the split's 2,400 training rows, 31,129,600 trained
parameters, final loss 0.3469, 287 s. MiniCPM5 ran on the Mac; granite's CPU folders on a 32-vCPU
x86-64 Linux host (Intel Xeon at 2.80 GHz), at the branch's first commit. Every run's rendering
check passed: the folder's own template and tokenizer gave transformers' token ids on all 600
prompts.

| | float reference | cpu-fp32 | cpu-int8 | cpu-int4 | webgpu-fp32 | webgpu-int8 | webgpu-int4 |
|---|---|---|---|---|---|---|---|
| MiniCPM5-1B | **0.6867** | 0.6867, 0.0000 ±0.0050 | 0.6783, **+0.0083** ±0.0073 | 0.6600, **+0.0267** ±0.0222 | 0.6867, 0.0000 ±0.0050 | 0.6833, +0.0033 ±0.0080 | 0.6533, **+0.0333** ±0.0226 |
| same answer as the reference | — | 600/600 | 587/600 | 499/600 | 600/600 | 583/600 | 497/600 |
| granite-4.1-3b | **0.8117** | 0.8117, 0.0000 ±0.0050 | 0.8133, −0.0017 ±0.0057 | 0.8033, +0.0083 ±0.0127 | — | — | — |
| same answer as the reference | — | 600/600 | 597/600 | 574/600 | | | |

Cells are exact match, then the cost of conversion with its paired interval; a cost in bold
resolves. **fp32 gives the float model's answer on every row**, on both providers for MiniCPM5.
MiniCPM5's int4 changes about one answer in six and costs 0.027 to 0.033; its CPU int8 costs
0.0083, on 5 discordant rows. granite's costs do not resolve.

The same checkpoints' `cuda-fp16` and `int4-tuned` folders, built and verified on an NVIDIA
A100-SXM4-40GB host (12 vCPUs, Intel Xeon at 2.20 GHz) at the branch's fourth commit; the
`cpu-int4-tuned` folder was verified on that host's CPU. `int4-tuned` is GPTQ's int4 with its
block scales and norms tuned on the GPU toward the float model, calibrated on training rows.

| | float reference | cuda-fp16 | cuda-int4-tuned | cpu-int4-tuned |
|---|---|---|---|---|
| MiniCPM5-1B | **0.6867** | 0.6867, 0.0000 ±0.0050 | 0.6900, −0.0033 ±0.0131 | 0.6883, −0.0017 ±0.0135 |
| discordant rows | — | 2 | 16 | 17 |
| granite-4.1-3b | **0.8117** | 0.8117, 0.0000 ±0.0050 | 0.8117, 0.0000 ±0.0065 | 0.8117, 0.0000 ±0.0080 |
| discordant rows | — | 0 | 4 | 6 |

No cost resolves, and granite's int4-tuned folders score as the float model with 4 and 6 rows
changing their verdict either way. On MiniCPM5, int4-tuned takes plain int4's 0.027 to 0.033, which resolve on the
Mac, to a cost that does not, on the CUDA and the CPU folder alike.

### The tool path: FunctionGemma 270M on mobile-actions

`google/functiongemma-270m-it` at `39eccb0`, trained on the Mac's GPU (MPS) with its declarations:
LoRA rank 16, α 32, lr 2e-4, one epoch, batch 8, float32, `max_seq_length` 1024, on 5,794
training rows of `google/mobile-actions` (640 held out, verify's data id `15d22b8fc6ffa36f`, the
same rows for every checkpoint of this section); 3,796,992 trained parameters, final loss 0.0161, 1,029 s. `verify
--declarations` measured each folder on the tool path: every prompt rendered with the
declarations by the folder's template, every reply read by FunctionGemma's call format, scored
on the call's name and every argument value. The rendering check passed on all 640 prompts with
the declarations.

| | float reference | fp32 | int8 | int4 | fp16 | int4-tuned |
|---|---|---|---|---|---|---|
| CPU (Mac) | **0.9234** | 0.9234, 0.0000 ±0.0047 | 0.9234, 0.0000 ±0.0047 | 0.7531, **+0.1703** ±0.0331 | — | — |
| WebGPU (Mac) | **0.9234** | 0.9234, 0.0000 ±0.0047 | 0.9234, 0.0000 ±0.0047 | 0.7438, **+0.1797** ±0.0342 | | |
| CUDA (A100) | **0.9234** | — | | | 0.9234, 0.0000 ±0.0047 | 0.9078, **+0.0156** ±0.0130 |
| CPU (Linux, the A100 host) | **0.9234** | — | — | — | — | 0.9078, **+0.0156** ±0.0130 |

fp32 and int8 score as the float model on every row, on both providers, as CUDA's fp16 does:
0.0000 ±0.0047, no discordant row. int4 costs 0.17 and
0.18, on 117 and 125 discordant rows, with 11 and 7 replies the call format reads as no reply.
**int4-tuned takes that cost to 0.0156**, on 18 discordant rows: GPTQ's int4 with its scales
and norms tuned on the GPU toward the float model, calibrated on the training rows with their
declarations. The CPU folder of the same recipe, verified on the A100 host's CPU, scored 0.9078
as well.

The Mac's manifests carry a limitation that does not apply to them: that every generation ends
in a terminator the runtime did not consume. An ONNX folder's text is its generated ids decoded
with special tokens kept, so a terminator there is the one it generated; the branch's later
commits no longer add that sentence on the ONNX tool path.

### The tool path: Qwen and LFM

The checkpoints of [Qwen3 and Qwen2.5 through the runtime's tool path](#qwen3-and-qwen25-through-the-runtimes-tool-path) and
[LFM2 and LFM2.5 through the runtime's tool path](#lfm2-and-lfm25-through-the-runtimes-tool-path),
each trained on mobile-actions with its declarations, converted to `cpu-*` folders and verified
on the CPU of a 16-vCPU x86-64 Linux host, at the branch's third commit, on the 640 held-out rows
`prepare` gives on the same file and declarations. The rendering check passed on every prompt.

| | float reference | cpu-fp32 | cpu-int8 | cpu-int4 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | **0.9281** | 0.9281, 0.0000 ±0.0047 | 0.9297, −0.0016 ±0.0047 | 0.9219, +0.0063 ±0.0123 |
| Qwen3-0.6B | **0.9234** | 0.9234, 0.0000 ±0.0047 | 0.9203, +0.0031 ±0.0047 | 0.9219, +0.0016 ±0.0092 |
| LFM2.5-350M | **0.9125** | 0.9125, 0.0000 ±0.0047 | 0.9125, 0.0000 ±0.0047 | 0.9031, +0.0094 ±0.0123 |
| LFM2-700M | **0.9297** | 0.9297, 0.0000 ±0.0047 | 0.9281, +0.0016 ±0.0047 | 0.9313, −0.0016 ±0.0081 |

No cost resolves. fp32 gives the float model's result on every row for each checkpoint. The
rows whose verdict changed: Qwen2.5 int8 1, int4 16; Qwen3 int8 2, int4 9; LFM2.5-350M int8 0,
int4 16; LFM2-700M int8 1, int4 7. Replies the call format reads as no reply: LFM2.5-350M's
3 at fp32, 4 at int8 and int4, Qwen2.5's int4 1, none elsewhere.

### The folder's template over conversations, every family

Each family's folder template, as convert writes it, rendered through onnxruntime-genai 0.20.0
and the checkpoint's own template through transformers 5.27.1, over the conversations
convert's probe renders: five plain ones, and for a family with a tool path sixteen more with
declarations (property names in both cases, an object property among them), calls with an
object argument, and their responses. Thinking left unset;
text and token ids compared.

| checkpoint | conversations | same text and ids |
|---|---|---|
| google/gemma-3-270m-it | 5 | 5 |
| google/functiongemma-270m-it | 21 | 21 |
| Qwen/Qwen2.5-0.5B-Instruct | 21 | 21 |
| Qwen/Qwen2.5-1.5B-Instruct | 21 | 21 |
| Qwen/Qwen3-0.6B | 21 | 21 |
| Qwen/Qwen3-1.7B | 21 | 21 |
| Qwen/Qwen3.5-0.8B | 21 | 21 |
| Qwen/Qwen3.5-2B | 21 | 21 |
| Qwen/Qwen3.5-4B | 21 | 21 |
| LiquidAI/LFM2-700M | 21 | 21 |
| LiquidAI/LFM2-2.6B | 21 | 21 |
| LiquidAI/LFM2-2.6B-Exp | 21 | 21 |
| LiquidAI/LFM2.5-230M | 21 | 21 |
| LiquidAI/LFM2.5-350M | 21 | 21 |
| LiquidAI/LFM2.5-1.2B-Instruct | 21 | 21 |
| LiquidAI/LFM2.5-1.2B-Thinking | 21 | 21 |
| LiquidAI/LFM2.5-1.2B-JP | 21 | 21 |
| LiquidAI/LFM2.5-1.2B-JP-202606 | 21 | 21 |
| LiquidAI/LFM2.5-VL-450M (litetune's template) | 21 | 21 |
| LiquidAI/LFM2.5-2.6B | 5 | 5 |
| openbmb/MiniCPM5-1B | 5 | 5 |
| ibm-granite/granite-4.1-3b | 5 | 5 |
| OpenGVLab/InternVL3-1B-hf | 5 | 5 |

Without the rewrite of the templates' substring tests, which the runtime's engine evaluates as
false on a string, LFM2.5-350M, -1.2B-Instruct, -1.2B-Thinking and -1.2B-JP gave the same
render on 18 of 21, LFM2.5-2.6B on 3 of 5, and LFM2.5-230M, Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-0.8B,
-2B and -4B on 15 of 21: every difference is an earlier assistant turn whose think block the
folder kept and transformers drops. LFM2-700M, LFM2-2.6B, LFM2-2.6B-Exp, LFM2.5-1.2B-JP-202606
and Qwen2.5 render the same either way. FunctionGemma's template without the rewrite of its `dictsort` loops, which the runtime's
engine orders case-sensitively, gave the same render on 5 of 21: every case with declarations
differs, their property names in both cases (`Zone` beside `label`) coming out in another order.
With that rewrite reading each value inside its loop, as a first version of it did, a declared
object property and an object argument failed under onnxruntime-genai, the engine giving a
macro call no scope of its own, so the template's recursive call replaced the mapping; the
rewrite builds its pairs before the loop.
The declarations of the FunctionGemma run above have lower-case property names only, which both
orders agree on.

Decoding a reply that holds one call in the family's format with onnxruntime-genai's default
options, which skip special tokens, drops LFM2-700M's and LFM2.5-VL-450M's call markers, and no
call is found; with `skip_special_tokens` false every family's reply decodes as written. The
other families keep their markers either way.

## `.litertlm` with float32 and float16 weights

`convert litertlm` of litetune 0.11.0 on the gemma-3-270m-it fine-tune of [ONNX folders per execution provider](#onnx-folders-per-execution-provider), with
`--recipe none` (no quantization: fp32 weights) and with the recipe file
`weight_only_wf16_afp32.json` (ai-edge-quantizer's `float_casting`, 16-bit float weights for the
fully connected and embedding ops, passed through to the toolchain as a file; #165 ships it as
`weight_only_wf16_afp32`, and as `fp16`), and `dynamic_wi8_afp32` beside them, then `litetune
verify` of each on the 600 held-out rows on an Apple M5 Pro, the reference on the Mac's GPU (MPS).
The GPU runs report `backend_observed`; litetune stamps `prefer_activation_type=fp32` into every
bundle, so on the GPU the fp16 weights are computed with fp32 activations.

| | bytes | CPU | GPU |
|---|---|---|---|
| float reference | — | **0.6700** | **0.6700** |
| `none` (fp32) | 1,750,881,556 | 0.6700, 0.0000 ±0.0050 (600/600 same text) | 0.6700, 0.0000 ±0.0050 (600/600) |
| `weight_only_wf16_afp32` (fp16) | 879,416,800 | 0.6683, 0.0017 ±0.0050 (599/600) | 0.6683, 0.0017 ±0.0050 (599/600) |
| `dynamic_wi8_afp32` (int8) | 455,759,152 | not run | 0.6683, 0.0017 ±0.0150 (571/600) |

fp32 is the float model on both backends; fp16 costs nothing this sample resolves, at half the
bytes. One checkpoint of one model here; fp16 of other families is in the LiquidAI sections and
the Qwen tool-path sections, and fp16 is not measured on a phone.

## A LoRA on a 4-bit base (QLoRA)

`tune --method lora` holds its base in 4 bits when the base's bfloat16 weights do not fit the GPU
([docs/reference.md](docs/reference.md#a-base-too-large-for-the-gpu-4-bits-qlora)): NF4 with
double quantization and bfloat16 compute (these runs used bitsandbytes 0.47.0; litetune pins
0.51.0 since), the adapter merged into those
weights, dequantized. What that costs where the base fits either way, what it saves, and the base it
was built for. Runs of 2026-12-18 and 19 on mteb/banking77: the same 3,000 rows split by `prepare`
into 2,400 to train on and 600 held out (held-out file sha256 `11d96ea6…`), every `tune` default
(rank 16, alpha 32, the seven projections, lr 2e-4, one epoch, batch 8), `exact-text`, prompt mode
`runtime_rendered`; training on one A100-SXM4-40GB, conversion and `verify` on litert-lm 0.20.0's CPU
backend on Intel Xeon machines.

### What 4 bits cost where the base fits: Qwen3-1.7B, five seeds

Exact match of the float checkpoint, and each seed's difference on the same 600 rows:

| seed | LoRA | 4 bits, merged into the checkpoint's own weights | 4 bits, merged into the dequantized ones |
|---|---|---|---|
| 0 | 0.7400 | 0.7150 | 0.7367 |
| 1 | 0.7650 | 0.7283 | 0.7400 |
| 2 | 0.7633 | 0.7050 | 0.7133 |
| 3 | 0.6950 | 0.6717 | 0.6733 |
| 4 | 0.7517 | 0.7000 | 0.7350 |
| mean | 0.7430 | 0.7040 | 0.7197 |

| mean difference over the seeds | float | int8 | int4 by GPTQ |
|---|---|---|---|
| 4 bits as `tune` ships it − LoRA | −0.0233 [−0.037, −0.011] | −0.0223 [−0.036, −0.009] | −0.0490 [−0.064, −0.036] |
| the merge `tune` uses − the other merge | +0.0157 [+0.005, +0.026] | +0.0167 [+0.006, +0.027] | +0.0043 [−0.009, +0.016] |

Intervals are a 95 % bootstrap over the rows, the same rows drawn for every seed: they say how much
these five runs' average depends on the rows, not how much another seed would differ, and LoRA alone
ranged over 0.0700. Taken over the seeds instead (Student's t on the five differences, float), the
cost is −0.0233 ±0.0212, still resolved, and the merge's advantage +0.0157 ±0.0161, just short of
it. `tune` merges into the dequantized weights because that is the function it trained; the scores
agree with it without proving it. 4 bits are for a base that does not fit, and `tune` takes them
only then.

These runs trained with a development build. The shipped code reproduced its seed 0 byte for byte:
all 392 adapter tensors and all 310 tensors of the merged model. LoRA on the bfloat16 base, seed 0,
is unchanged by the same comparison, and a 4-bit run killed after step 200 of 300 and continued with
`--resume` ended in the uninterrupted run's adapter and model.

### Qwen3-8B, seed 0

`Qwen/Qwen3-8B` @ `b968826d`, 8,190,735,360 parameters, through `tune`, `convert litertlm` and
`verify`, all 600 rows:

| | float | int8 | cost of conversion |
|---|---|---|---|
| LoRA | 0.7917 | 0.7833 | +0.0083 ±0.0142 *(unresolved, 19 discordant)* |
| 4 bits, as `tune` ships it | 0.8100 | 0.8067 | +0.0033 ±0.0146 *(unresolved, 20)* |
| difference | +0.0183 ±0.0238 *(unresolved, 53)* | +0.0233 ±0.0261 *(unresolved, 64)* | |

One seed, so no more than that the cost seen at 1.7B did not show here. An earlier 4-bit run with
the same seed and the same training loss to the last digit, merged into the checkpoint's own
weights, scored 0.7833, 0.0267 ±0.0153 below the merge `tune` uses. The int8 bundle is
8,236,970,992 bytes. int4 by GPTQ, measured on the LoRA checkpoint: 4,615,393,472 bytes, 0.7750, a
cost of +0.0167 ±0.0131.

### Memory and time

Peak memory torch allocated over a run, rows of about 44 tokens on Qwen3 and 54 on Gemma 4:

| base | bfloat16 | 4 bits | training loop |
|---|---|---|---|
| Qwen3-1.7B | 4.3–4.5 GiB | 2.9–3.1 GiB | 142–156 s against 160–163 s |
| Qwen3-8B | 17.0 GiB | 9.8 GiB | 197 s against 212 s |
| Gemma 4 31B | does not fit: 58.3 GiB of weights | 24.4 GiB | |

### Gemma 4 31B

`google/gemma-4-31B-it` @ `842da379`, 31,273,086,512 parameters, with no flag at any stage. `tune`
read 58.3 GiB of bfloat16 weights against the GPU's 39.5 GiB and took 4 bits; it trained
122,429,440 parameters of the language model in 14.5 minutes, the base already downloaded and
the merge included, and the merge
held 60.6 GiB of main memory. `convert litertlm --recipe dynamic_wi8_afp32` packed LiteRT-LM
v0.20.0's template for this size (`GEMMA4_31B_TEMPLATE`), ran for 91 minutes, held 368 GiB at its
peak and wrote 32,237,966,720 bytes. In `verify` the runtime and the reference rendered identical
token ids.

| rows | model | exact match |
|---|---|---|
| 600 | the 4-bit base with its adapter attached, not merged, on the A100 | 0.7900 ±0.0326 |
| first 50 | the merged checkpoint, `verify`'s float reference on the CPU | 0.7200 |
| first 50 | the int8 bundle, LiteRT-LM on the CPU | 0.7600 |

`verify` ran on 50 rows, 31 minutes and 175 GiB of memory on 96 vCPU: the cost of conversion is
−0.0400 ±0.0600 *(unresolved, 2 discordant)*, which bounds it only loosely. Unmerged, the model was
right on the same 36 of those 50 rows and wrong on the same 14, so the merge changed no verdict
there. Fifty rows are few: an earlier 4-bit run on this base, merged into the checkpoint's own
weights, scored 0.8200 on them, float and int8, and 0.7850 unmerged on all 600, where the two runs
do not differ (+0.0050 ±0.0271).

### On a Mac's GPU: Qwen2.5-0.5B

`Qwen/Qwen2.5-0.5B-Instruct` @ `7ae55760` on banking77 (2,400 rows to train on, 600 held out),
2026-12-26, a Mac mini (Apple M5 Pro, 64 GiB) on `mps`, torch 2.15.0, transformers 5.27.1,
bitsandbytes 0.51.0 on its PyTorch path (macOS 27.0.1); `verify` on litert-lm 0.21.0's CPU
backend. MPS peak: the largest `torch.mps.current_allocated_memory()` sampled while training.

| | `--quantized-base nf4` | LoRA, `--dtype bfloat16` |
|---|---|---|
| final loss | 0.4544 | 0.4536 |
| float reference, exact match | 0.7700 ±0.0337 | 0.7667 ±0.0338 |
| int8 `.litertlm`, exact match | 0.7700 ±0.0337 | 0.7600 ±0.0342 |
| cost of conversion | 0.0000 ±0.0080 | +0.0067 ±0.0131 |
| MPS peak allocated | 1.34 GiB | 1.63 GiB |

nf4 − bfloat16 on the float references: +0.0033 ±0.0236, unresolved.

### Refused: a mixture of experts in one tensor

`google/gemma-4-26B-A4B-it` keeps 23.6 of its 25.8 billion parameters outside linear layers, its
experts in shared tensors that bitsandbytes does not quantize. Loading it in 4 bits ran out of
memory on one A100 40GB and on two. `tune` now refuses it from its config, before downloading a
weight. Counted the same way, `Qwen/Qwen3-30B-A3B` is refused too: 29.6 of its 30.5 billion.

### Limitations carried by these numbers

- One task, intent classification with short rows. Tool declarations, decisions and structured
  output on a 4-bit base have not been measured.
- The cost was measured over seeds at 1.7B only.
- One GPU model. The tool path of Qwen3-8B and Gemma 4 31B, which the rules accept on their chat
  templates, has not been measured.
- On a smaller GPU, whether a base that fits leaves room for your rows is not
  predicted: `tune` compares the weights, and at least 1 GiB, with the GPU's total memory, or on
  a Mac with the working set Metal recommends.

## Training on torch 2.15.0 and transformers 5.27.1

The fine-tunes `tune` makes on torch 2.15.0, transformers 5.27.1 and peft 0.22.0 against those made
on torch 2.5.1, transformers 5.16.1 and peft 0.20.0 (2026-12-21, one A100 40 GB, LoRA, the same
data and seeds). Text rows are the 600 held-out banking77 rows, 2,400 training rows, one epoch;
both stacks' merged checkpoints were scored in one environment, bfloat16, greedy. Intervals are
a bootstrap over the held-out rows of the mean over seeds.

| base | exact match by seed 0 / 1 / 2, before | now | now − before (95%) |
|---|---|---|---|
| gemma-3-270m-it | 0.6683 / 0.6483 / 0.6650 | 0.6900 / 0.6533 / 0.6483 | +0.0033 [−0.0083, +0.0144] |
| LFM2.5-350M | 0.7517 / 0.7667 / 0.6967 | 0.7683 / 0.7400 / 0.7133 | +0.0022 [−0.0106, +0.0156] |
| Qwen3.5-0.8B | 0.7817 / 0.7683 / 0.7050 | 0.7833 / 0.7600 / 0.7150 | +0.0011 [−0.0106, +0.0128] |

Gemma 4 E2B on sound clips, seed 0: 618 of 656 held-out clips right, 619 before: −0.0015
±0.0090, 9 discordant, unresolved. On the 300 beans pictures, seed 1: 0.9467, where the stack before gave 0.9600.

**transformers' Hub kernels are off.** From 5.26.0 transformers downloads replacement layers from
the Hub when it loads a model on an NVIDIA GPU, unless `USE_HUB_KERNELS=NO`. litetune sets that for
every stage: those layers are outside the pinned environment. With them, the LFM2.5-350M tunes
took 82 s; without them 59 s, against 60 s on the stack before under the same load.

## Three picture models: LFM2.5-VL-450M, SmolVLM2-500M and InternVL3-1B

Measured 2026-12-23 with litetune's own stages on a Mac mini (Apple M5 Pro): `tune` on MPS in
float32, `convert litertlm --recipe dynamic_wi8_afp32` and `convert onnx`, then `verify --scorer
exact-text` on LiteRT-LM 0.21.0 (CPU text and CPU vision, or the Mac's GPU for text and the CPU for
vision) and on onnxruntime-genai on the CPU. The rows are the second beans split of *Gemma 4 E2B
tuned on pictures: beans*, 865 training and 300 held-out pictures, one question per picture asking
for its label. Each reference is the tuned checkpoint in transformers, float32. LoRA on the text
decoder only, lr 2e-4, 2 epochs, batch 8.

The same checkpoints converted with `--recipe int4` (all three) and `--recipe int4-tuned`
(LFM2.5-VL-450M and InternVL3-1B), on 2026-12-23 and 2026-12-24, are under each model below. GPTQ
calibrates each on training rows with their pictures, and `int4-tuned` tunes on such rows, each
picture spliced in by the checkpoint's own vision tower and projector; only the language model's
weights go on the four-bit grid, and the vision encoder is the exporter's. The three
were also trained to choose among options, under *Every family on emotion*.

### LFM2.5-VL-450M on beans pictures

`LiquidAI/LFM2.5-VL-450M` at `fc6221ca`, LoRA r16/α32 on the eight LFM2 projections, 256 soft tokens per
picture. Tune took 11 m 55 s (218 steps); convert 80 s, a 531,155,136-byte bundle.

| verify, 300 held-out pictures | float reference | `dynamic_wi8_afp32` bundle | cost of conversion (paired) |
|---|---|---|---|
| CPU text, CPU vision | 0.8267 | 0.8433 | −0.0167 ±0.0173, 7 discordant, unresolved |
| Mac GPU text, CPU vision | 0.8267 | 0.8300 | −0.0033 ±0.0196, 9 discordant, unresolved |

All 300 prompts rendered to the same token ids on both sides.

These runs trained through the checkpoint's own chat template (sha256 309e586e…). Its picture rows now train
through the template every LFM2.5-VL-450M bundle carries, which renders them the same: the tune above,
run again through it, ended on the same loss to every printed digit, 0.05577095433492965
([text rows](#lfm2-and-lfm25-through-the-runtimes-tool-path)).

`--recipe int4` ran GPTQ on 256 of the training rows (76,528 tokens) in 1,161 s on the Mac's CPU
and rounded no layer to nearest; the bundle check found its 93 int4 weights to be the 93 GPTQ
wrote. `--recipe int4-tuned`, on 2026-12-24, tuned on MPS for 400 steps on 768 rows with 96 held
back. On LiteRT it tuned 93 weights' block scales and 45 norms, the held-back KL went from 0.04904
to 0.00861, and the bundle check found its 93 int4 weights to be the 93 the tuning wrote. On ONNX
it tuned 92 weights and 45 norms, KL 0.01315 to 0.00152, written into 64 of 64 4-bit nodes of each
folder and read back exactly. The ONNX rows are the held-out pictures re-encoded as PNG.

| file, 300 held-out pictures | bytes | backend | score (float 0.8267) | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|---|
| `int4` | 340,084,928 | CPU | 0.8233 | +0.0033 ±0.0196, 9 discordant, unresolved | 0.9700 |
| `int4` | 340,084,928 | Mac GPU text, CPU vision | 0.8100 | +0.0167 ±0.0173, 7 discordant, unresolved | 0.9767 |
| `int4-tuned` | 340,084,928 | CPU | 0.8333 | −0.0067 ±0.0226, 12 discordant, unresolved | 0.9600 |
| `int4-tuned` | 340,084,928 | Mac GPU text, CPU vision | 0.8267 | 0.0000 ±0.0185, 8 discordant, unresolved | 0.9733 |
| ONNX `cpu-int4-tuned` | 945,096,837 | onnxruntime-genai CPU | 0.8333 | −0.0067 ±0.0131, 4 discordant, unresolved | 0.9867 |

### SmolVLM2-500M on beans pictures

`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d20`, LoRA on the text model, 64 soft tokens
per picture. Tune took 32 minutes.

| verify, 300 held-out pictures | float reference | candidate | cost of conversion (paired) |
|---|---|---|---|
| LiteRT-LM `dynamic_wi8_afp32` (523,563,360 bytes), CPU text, CPU vision | 0.8267 | 0.8167 | +0.0100 ±0.0196, unresolved |
| the same bundle, Mac GPU text, CPU vision | 0.8267 | 0.8300 | −0.0033 ±0.0113, unresolved |
| ONNX `cpu-int8` folder (948 MB), onnxruntime-genai on the CPU | 0.8267 | 0.8233 | +0.0033 ±0.0146, unresolved |

Every verify rendered the same prompt token ids on all 300 rows. The ONNX folder decodes the
held-out JPEGs with onnxruntime-genai's own decoder, so its row includes any difference in decoding.

`--recipe int4` on the same checkpoint, on 2026-12-24, GPTQ on the training rows with their
pictures:

| file, 300 held-out pictures | bytes | backend | score (float 0.8267) | cost of conversion (paired) |
|---|---|---|---|---|
| `int4` | 337,195,360 | CPU | 0.8367 | −0.0100 ±0.0236, unresolved |
| `int4` | 337,195,360 | Mac GPU text, CPU vision | 0.8433 | −0.0167 ±0.0146, resolved, above the reference |

### InternVL3-1B on beans pictures

`OpenGVLab/InternVL3-1B-hf` at `014c0583`, LoRA on the language model, 256 soft tokens per picture.
Tune took 2,466 s.

| verify, 300 held-out pictures | float reference | candidate | cost of conversion (paired) |
|---|---|---|---|
| LiteRT-LM `dynamic_wi8_afp32` (961,662,784 bytes), CPU text, CPU vision | 0.8600 | 0.8600 | 0.0000 ±0.0207, unresolved |
| the same bundle, Mac GPU text, CPU vision | 0.8600 | 0.8633 | −0.0033 ±0.0196, unresolved |
| ONNX `cpu-int8` folder (2.2 GB), onnxruntime-genai on the CPU | 0.8600 | 0.8633 | −0.0033 ±0.0173, unresolved |

Every verify rendered the same prompt token ids on all 300 rows.

`--recipe int4` on the same checkpoint, on 2026-12-24, GPTQ on the training rows with their
pictures. `--recipe int4-tuned`, also on 2026-12-24, tuned 169 weights' block scales, 49 norms
and the 72 q/k/v biases on MPS; the held-back KL went from 0.10559 to 0.01893, and the bundle
check found its 169 int4 weights to be the 169 the tuning wrote. Each tuned norm and bias went
under its own key: no two of the checkpoint's 121 language-model norms and biases hold equal
values.

| file, 300 held-out pictures | bytes | backend | score (float 0.8600) | cost of conversion (paired) |
|---|---|---|---|---|
| `int4` | 675,630,912 | CPU | 0.8400 | +0.0200 ±0.0226, unresolved |
| `int4` | 675,630,912 | Mac GPU text, CPU vision | 0.8267 | +0.0333 ±0.0244, resolved |
| `int4-tuned` | 675,630,912 | CPU | 0.8533 | +0.0067 ±0.0185, 8 discordant, unresolved |
| `int4-tuned` | 675,630,912 | Mac GPU text, CPU vision | 0.8467 | +0.0133 ±0.0207, 10 discordant, unresolved |

## SmolVLM2-500M on video: CLEVRER

Measured 2026-12-27 and 2026-12-28 with litetune's own stages on a Mac mini (Apple M5 Pro). The
rows are 1,104 of CLEVRER's descriptive questions (`ghomasHudson/clevrer`, config `descriptive`)
on 101 clips of 5.12 s, each asked "Answer with one word." `prepare` decoded every clip once into
the frames the checkpoint's own processor samples, 5 per clip at 1 fps, and split the rows by
clip: 797 training rows on 73 clips and 307 held-out rows on 28 others. Every stage reads those
frames, each one a picture in its turn with the checkpoint's own text around it.

`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d20`, LoRA on the text model, lr 2e-4,
2 epochs, batch 8, seed 0, `tune` on MPS in float32 with a sequence length of 8192: 200 steps in
2,532 s, final loss 0.2895, the 199 frozen tensors unchanged. `convert litertlm` built all four
recipes with an 8192-token cache, `int4` by GPTQ on 256 training rows; the vision encoder is int8
in all four, `fp32` and `fp16` included. `convert onnx` built the
CPU and WebGPU folders; their vision graph, its attention onnxruntime's MultiHeadAttention, takes
up to 64 frames of a video (`max_frames`) in one run, 4,096 rows for 64, and two pictures in one batch give
each one's rows alone to 2.1e-06.

`verify --scorer exact-text` on all 307 held-out rows, on LiteRT-LM 0.21.0 and onnxruntime-genai
0.20.0. The reference is the tuned checkpoint in transformers, float32: 0.4984 ±0.0559. Every
verify rendered the same prompt token ids as the reference on all 307 rows. The interval is
Tango's 95 % interval for the paired difference; a positive cost means the converted model
scores below the reference.

| file, 307 held-out rows | bytes | backend | score | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|---|
| `fp32` | 1,743,450,464 | CPU text, CPU vision | 0.5016 | −0.0033 [−0.0245, +0.0170], 7 discordant, unresolved | 0.9739 |
| `fp32` | 1,743,450,464 | Mac GPU text, Mac GPU vision | 0.5016 | −0.0033 [−0.0245, +0.0170], 7 discordant, unresolved | 0.9772 |
| `fp16` | 925,397,344 | CPU text, CPU vision | 0.5016 | −0.0033 [−0.0245, +0.0170], 7 discordant, unresolved | 0.9739 |
| `fp16` | 925,397,344 | Mac GPU text, Mac GPU vision | 0.5016 | −0.0033 [−0.0245, +0.0170], 7 discordant, unresolved | 0.9772 |
| `int8` | 523,563,360 | CPU text, CPU vision | 0.5244 | −0.0261 [−0.0625, +0.0082], 28 discordant, unresolved | 0.9023 |
| `int8` | 523,563,360 | Mac GPU text, Mac GPU vision | 0.5081 | −0.0098 [−0.0405, +0.0197], 19 discordant, unresolved | 0.9381 |
| `int4` | 337,195,360 | CPU text, CPU vision | 0.4919 | +0.0065 [−0.0310, +0.0445], 32 discordant, unresolved | 0.8730 |
| `int4` | 337,195,360 | Mac GPU text, Mac GPU vision | 0.4984 | 0.0000 [−0.0377, +0.0377], 32 discordant, unresolved | 0.8860 |
| ONNX `cpu-fp32` | 2,034,054,151 | onnxruntime-genai CPU | 0.4984 | 0.0000 [−0.0124, +0.0124], 0 discordant, unresolved | 1.0000 |
| ONNX `cpu-int8` | 993,691,741 | onnxruntime-genai CPU | 0.4984 | 0.0000 [−0.0235, +0.0235], 10 discordant, unresolved | 0.9642 |
| ONNX `cpu-int4` | 842,830,687 | onnxruntime-genai CPU | 0.4886 | +0.0098 [−0.0440, +0.0637], 69 discordant, unresolved | 0.7427 |
| ONNX `webgpu-fp32` | 2,034,054,847 | onnxruntime-genai WebGPU, Mac GPU | 0.4984 | 0.0000 [−0.0124, +0.0124], 0 discordant, unresolved | 1.0000 |
| ONNX `webgpu-fp16` | 1,214,500,573 | onnxruntime-genai WebGPU, Mac GPU | 0.4853 | +0.0130 [−0.0139, +0.0420], 16 discordant, unresolved | 0.9479 |
| ONNX `webgpu-int8` | 875,283,784 | onnxruntime-genai WebGPU, Mac GPU | 0.4788 | +0.0195 [−0.0008, +0.0449], 10 discordant, unresolved | 0.9674 |
| ONNX `webgpu-int4` | 724,422,691 | onnxruntime-genai WebGPU, Mac GPU | 0.5016 | −0.0033 [−0.0578, +0.0513], 71 discordant, unresolved | 0.7329 |

The `webgpu-fp16` and `webgpu-int8` folders here were built before 0.13.3, which sets
`enableMatmulFp32Accumulation` in such folders (#253); a folder converted since adds up its
MatMuls in float32 and has not been measured here.

No loss in the table is resolved: every interval includes zero. Every bundle
read back holds a session to `max_num_tokens` 8192, and on the CPU and the Mac's GPU verify sent
8192 and the runtime reported it. The ONNX vision graph's run over 64 frames raised the export
script's peak RSS from 5,998.3 MiB to 11,134.5 MiB.

## Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips

Measured 2026-12-24 to 2026-12-26: Gemma 4 E2B and E4B and Nemotron 3.5 Bolt E2B and E4B, each
tuned once on pictures and once on audio clips, each tuned checkpoint converted to every
`.litertlm` and ONNX precision below and verified on its held-out rows. The commands were
`prepare` → `tune` → `convert litertlm` at fp32, fp16, int8 and int4 → `convert onnx` at fp32,
int8 and int4 for the CPU and fp16 for CUDA → `verify --scorer exact-text`, from wheels built on this branch (version
string 0.13.0).

- **Machines.** `tune`, int4 by GPTQ, the fp16 ONNX folders and their rows ran on one NVIDIA
  A100-SXM4-40GB beside a 12-vCPU Intel Xeon @ 2.20GHz. The other converts and every CPU row
  ran on a 32-vCPU Intel Xeon @ 2.80GHz with 251 GB of memory, and so did int4 by GPTQ for
  E4B and Bolt E4B on pictures, with `convert --timeout-s 36000`. The `.litertlm` rows are
  LiteRT-LM 0.21.0 on the CPU (text, vision and audio backends), the ONNX rows onnxruntime-genai
  0.20.0 on the CPU or with CUDA on the A100 (`onnxruntime-genai-cuda` 0.20.0,
  `onnxruntime-gpu` 1.32.0). The float reference is the tuned checkpoint in transformers
  5.27.1 and torch 2.15.0, on the CPU for a CPU row and on the A100 for a CUDA row; where both
  ran for one tuned checkpoint, they scored the same.
- **Pictures.** The beans rows of [Gemma 4 E2B tuned on pictures](#gemma-4-e2b-tuned-on-pictures-beans):
  865 to tune on and 300 held out (`heldout.jsonl` sha256 `2fdc1372…`), the question naming
  the three labels, up to 280 soft tokens per picture.
- **Audio clips.** The 4,200 Speech Commands rows of
  [Gemma 4 E2B tuned on audio clips](#gemma-4-e2b-tuned-on-audio-clips-speech-commands)
  (sha256 `217c1877…`), split by speaker with `prepare --heldout-size 700 --seed 0` into
  3,544 training and 656 held-out rows; `verify --limit 300` scored the first 300 held-out
  clips.
- **Tune.** LoRA r16/α32 on the seven projections of the text tower, lr 2e-4, 2 epochs, batch 8
  as micro-batches of one row, bfloat16, seed 0, the towers and token embeddings frozen.
- **Converts.** `.litertlm` fp32 is `none`, fp16 `weight_only_wf16_afp32`, int8
  `dynamic_wi8_afp32`; int4 is GPTQ on 256 training rows with their pictures or clips, exported
  at `dynamic_wi4b32_afp32`. The vision and audio encoders are int8 in every `.litertlm`, fp32 and
  fp16 included. ONNX folders are built by mobius; fp16 is the CUDA folder.
- **The cost.** Positive means the converted file scored below the float reference on the same
  300 rows; the interval is McNemar's at 95%.

On each of the five inputs where it was scored, the fp16 `.litertlm` cost more than the int8
one and its cost resolved; no fp16 ONNX folder's cost resolved. This run does not say which part
of the fp16 `.litertlm` path the loss comes from.

### Gemma 4 E2B on beans and Speech Commands

`google/gemma-4-E2B-it`, named without `--revision`. Its rows ran on LiteRT-LM 0.21.0 on
the CPU and on onnxruntime-genai (ONNX Runtime GenAI) 0.20.0 on the CPU and with CUDA on an
NVIDIA A100 under Linux.

**Pictures (beans).** `tune` took 218 steps on 865 rows in 1,370 s, final loss 0.0890, peak CUDA memory allocated 11.42 GB; 24,158,208 trainable parameters in 205 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 20,606,668,752 | 0.9167 | 0.9100 | +0.0067 ±0.0160, 6 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 10,545,008,352 | 0.9167 | 0.5800 | +0.3367 ±0.0701, 115 of 300 discordant, resolved |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 5,538,139,776 | 0.9167 | 0.9100 | +0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 3,313,045,248 | 0.9167 | 0.9033 | +0.0133 ±0.0185, 8 of 300 discordant, unresolved |
| fp32 ONNX folder, CPU | 22,508,339,334 | 0.9167 | 0.9233 | −0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 11,271,873,046 | 0.9167 | 0.9233 | −0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 8,044,385,767 | 0.9167 | 0.9200 | −0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 7,154,602,455 | 0.9167 | 0.8933 | +0.0233 ±0.0196, 9 of 300 discordant, resolved |

**Audio clips (Speech Commands).** `tune` took 886 steps on 3,544 rows in 5,464 s, final loss 0.0568, peak CUDA memory allocated 10.71 GB; 24,158,208 trainable parameters in 205 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 20,606,668,752 | 0.9333 | 0.9300 | +0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 10,545,008,352 | — | — | not scored: `failed_smoke`, 3 of 300 answers empty after decoding |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 5,538,139,776 | 0.9333 | 0.9300 | +0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 3,313,045,248 | 0.9333 | 0.9200 | +0.0133 ±0.0160, 6 of 300 discordant, unresolved |
| fp32 ONNX folder, CPU | 22,508,339,334 | 0.9333 | 0.9367 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 11,271,873,046 | 0.9333 | 0.9367 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 8,044,385,767 | 0.9333 | 0.9367 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 7,154,602,455 | 0.9333 | 0.9333 | 0.0000 ±0.0100, 2 of 300 discordant, unresolved |

The fp16 `.litertlm` stopped at `verify`'s liveness checks on audio clips and was not scored:
3 of 300 answers were empty after decoding.

### Gemma 4 E4B on beans and Speech Commands

`google/gemma-4-E4B-it`, named without `--revision`. Its rows ran on LiteRT-LM 0.21.0 on
the CPU and on onnxruntime-genai (ONNX Runtime GenAI) 0.20.0 on the CPU and with CUDA on an
NVIDIA A100 under Linux.

**Pictures (beans).** `tune` took 218 steps on 865 rows in 1,711 s, final loss 0.0351, peak CUDA memory allocated 17.27 GB; 34,881,536 trainable parameters in 258 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 33,022,152,656 | 0.9333 | 0.9400 | −0.0067 ±0.0100, 2 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 16,755,379,936 | 0.9333 | 0.8767 | +0.0567 ±0.0269, 17 of 300 discordant, resolved |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 8,655,851,136 | 0.9333 | 0.9367 | −0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 5,063,413,504 | 0.9333 | 0.9467 | −0.0133 ±0.0131, 4 of 300 discordant, resolved |
| fp32 ONNX folder, CPU | 34,929,502,935 | 0.9333 | 0.9333 | 0.0000 ±0.0131, 4 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 17,482,562,158 | 0.9333 | 0.9300 | +0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 11,545,556,178 | 0.9333 | 0.9333 | 0.0000 ±0.0131, 4 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 9,655,604,188 | 0.9333 | 0.9400 | −0.0067 ±0.0160, 6 of 300 discordant, unresolved |

**Audio clips (Speech Commands).** `tune` took 886 steps on 3,544 rows in 6,392 s, final loss 0.0646, peak CUDA memory allocated 16.60 GB; 34,881,536 trainable parameters in 258 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 33,022,152,656 | 0.9333 | 0.9167 | +0.0167 ±0.0173, 7 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 16,755,379,936 | 0.9333 | 0.9100 | +0.0233 ±0.0196, 9 of 300 discordant, resolved |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 8,655,851,136 | 0.9333 | 0.9133 | +0.0200 ±0.0185, 8 of 300 discordant, resolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 5,063,413,504 | 0.9333 | 0.9133 | +0.0200 ±0.0185, 8 of 300 discordant, resolved |
| fp32 ONNX folder, CPU | 34,929,502,935 | 0.9333 | 0.9300 | +0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 17,482,562,158 | 0.9333 | 0.9300 | +0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 11,545,556,178 | 0.9333 | 0.9300 | +0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 9,655,604,188 | 0.9333 | 0.9400 | −0.0067 ±0.0100, 2 of 300 discordant, unresolved |

### Nemotron 3.5 Bolt E2B on beans and Speech Commands

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`, named without `--revision`. Its rows ran on LiteRT-LM 0.21.0 on
the CPU and on onnxruntime-genai (ONNX Runtime GenAI) 0.20.0 on the CPU and with CUDA on an
NVIDIA A100 under Linux.

**Pictures (beans).** `tune` took 218 steps on 865 rows in 1,358 s, final loss 0.0416, peak CUDA memory allocated 11.42 GB; 24,158,208 trainable parameters in 205 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 20,606,668,752 | 0.9367 | 0.9333 | +0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 10,545,008,352 | — | — | not scored: `failed_smoke`, 1 of 300 answers carried `</s>` (index 226) |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 5,538,139,776 | 0.9367 | 0.9200 | +0.0167 ±0.0146, 5 of 300 discordant, resolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 3,313,045,248 | 0.9367 | 0.9567 | −0.0200 ±0.0185, 8 of 300 discordant, resolved |
| fp32 ONNX folder, CPU | 22,508,354,262 | 0.9367 | 0.9400 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 11,271,887,974 | 0.9367 | 0.9400 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 8,044,400,695 | 0.9367 | 0.9400 | −0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 7,154,617,383 | 0.9367 | 0.9200 | +0.0167 ±0.0173, 7 of 300 discordant, unresolved |

**Audio clips (Speech Commands).** `tune` took 886 steps on 3,544 rows in 5,104 s, final loss 0.0547, peak CUDA memory allocated 10.71 GB; 24,158,208 trainable parameters in 205 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 20,606,668,752 | 0.9400 | 0.9433 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 10,545,008,352 | — | — | not scored: `failed_smoke`, 2 of 300 answers empty after decoding |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 5,538,139,776 | 0.9400 | 0.9433 | −0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 3,313,045,248 | 0.9400 | 0.9367 | +0.0033 ±0.0100, 1 of 300 discordant, unresolved |
| fp32 ONNX folder, CPU | 22,508,354,262 | 0.9400 | 0.9400 | 0.0000 ±0.0100, no discordant row |
| fp16 ONNX folder, CUDA on an A100 | 11,271,887,974 | 0.9400 | 0.9400 | 0.0000 ±0.0100, no discordant row |
| int8 ONNX folder, CPU | 8,044,400,695 | 0.9400 | 0.9400 | 0.0000 ±0.0100, no discordant row |
| int4 ONNX folder, CPU | 7,154,617,383 | 0.9400 | 0.9400 | 0.0000 ±0.0100, 2 of 300 discordant, unresolved |

The fp16 `.litertlm` stopped at `verify`'s liveness checks on both inputs and was not scored:
on pictures one answer of 300 carried `</s>` (at index 226), on audio clips 2 of 300 answers were
empty after decoding.

### Nemotron 3.5 Bolt E4B on beans and Speech Commands

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, named without `--revision`. Its rows ran on LiteRT-LM 0.21.0 on
the CPU and on onnxruntime-genai (ONNX Runtime GenAI) 0.20.0 on the CPU and with CUDA on an
NVIDIA A100 under Linux.

**Pictures (beans).** `tune` took 218 steps on 865 rows in 1,781 s, final loss 0.0457, peak CUDA memory allocated 17.27 GB; 34,881,536 trainable parameters in 258 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 33,022,152,656 | 0.8600 | 0.8567 | +0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 16,755,379,936 | 0.8600 | 0.7700 | +0.0900 ±0.0364, 31 of 300 discordant, resolved |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 8,655,851,136 | 0.8600 | 0.8533 | +0.0067 ±0.0160, 6 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 5,063,413,504 | 0.8600 | 0.8833 | −0.0233 ±0.0173, 7 of 300 discordant, resolved |
| fp32 ONNX folder, CPU | 34,728,191,550 | 0.8600 | 0.8533 | +0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 17,381,914,077 | 0.8600 | 0.8533 | +0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 11,344,244,766 | 0.8600 | 0.8533 | +0.0067 ±0.0131, 4 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 9,454,292,716 | 0.8600 | 0.8867 | −0.0267 ±0.0207, 10 of 300 discordant, resolved |

**Audio clips (Speech Commands).** `tune` took 886 steps on 3,544 rows in 6,364 s, final loss 0.0601, peak CUDA memory allocated 16.60 GB; 34,881,536 trainable parameters in 258 modules.

| file | bytes | float reference | file | cost of conversion (paired) |
|---|---|---|---|---|
| fp32 `.litertlm` (`none`) | 33,022,152,656 | 0.9267 | 0.9067 | +0.0200 ±0.0207, 10 of 300 discordant, unresolved |
| fp16 `.litertlm` (`weight_only_wf16_afp32`) | 16,755,379,936 | 0.9267 | 0.8233 | +0.1033 ±0.0375, 33 of 300 discordant, resolved |
| int8 `.litertlm` (`dynamic_wi8_afp32`) | 8,655,851,136 | 0.9267 | 0.9100 | +0.0167 ±0.0196, 9 of 300 discordant, unresolved |
| int4 `.litertlm` by GPTQ (`dynamic_wi4b32_afp32`) | 5,063,413,504 | 0.9267 | 0.9067 | +0.0200 ±0.0207, 10 of 300 discordant, unresolved |
| fp32 ONNX folder, CPU | 34,728,191,550 | 0.9267 | 0.9333 | −0.0067 ±0.0100, 2 of 300 discordant, unresolved |
| fp16 ONNX folder, CUDA on an A100 | 17,381,914,077 | 0.9267 | 0.9300 | −0.0033 ±0.0113, 3 of 300 discordant, unresolved |
| int8 ONNX folder, CPU | 11,344,244,766 | 0.9267 | 0.9333 | −0.0067 ±0.0100, 2 of 300 discordant, unresolved |
| int4 ONNX folder, CPU | 9,454,292,716 | 0.9267 | 0.9233 | +0.0033 ±0.0113, 3 of 300 discordant, unresolved |

## Whisper tiny, base and small on FLEURS in eight languages

Measured 2026-12-31 on the CPU of an Apple M5 Pro Mac: the untuned `openai/whisper-tiny` at
`169d4a43`, `openai/whisper-base` at `e37978b9` and `openai/whisper-small` at `973afd24`, converted
by `convert litertlm` and `convert onnx` and verified by `verify` of the change that adds this
section (LiteRT on
ai-edge-litert 2.4.1 through `CompiledModel`, ONNX on onnxruntime-genai 0.20.0's CPU provider),
each against its checkpoint in transformers at float32. The clips are 400 of FLEURS's test split
(`google/fleurs`), 50 each in English, Spanish, German, French, Italian, Russian, Chinese
(`cmn_hans_cn`) and Japanese, every clip decoded greedily in its own language with the app's
prompt, window and 128-token budget. Word error rate is over the 300 clips of the six languages
that separate words with spaces, character error rate over all 400; the conversion cost is the
file's rate minus the original's, with `verify`'s paired bootstrap interval.

| model | file | WER, original → file | WER cost [95 %] | CER, original → file | CER cost [95 %] |
|---|---|---|---|---|---|
| whisper-tiny | .litertlm fp32 | 0.3058 → 0.3058 | +0.0000 [+0.0000, +0.0000] | 0.1404 → 0.1404 | +0.0000 [+0.0000, +0.0000] |
| whisper-tiny | .litertlm fp16 | 0.3058 → 0.3048 | −0.0010 [−0.0029, +0.0000] | 0.1404 → 0.1387 | −0.0017 [−0.0048, +0.0001] |
| whisper-tiny | .litertlm int8 | 0.3058 → 0.3089 | +0.0031 [−0.0044, +0.0111] | 0.1404 → 0.1432 | +0.0027 [−0.0024, +0.0085] |
| whisper-tiny | ONNX cpu fp32 | 0.3058 → 0.3045 | −0.0013 [−0.0036, +0.0004] | 0.1404 → 0.1385 | −0.0019 [−0.0050, +0.0000] |
| whisper-tiny | ONNX cpu fp16 | 0.3058 → 0.3053 | −0.0004 [−0.0032, +0.0023] | 0.1404 → 0.1388 | −0.0016 [−0.0048, +0.0005] |
| whisper-tiny | ONNX cpu int8 | 0.3058 → 0.3008 | −0.0050 [−0.0094, −0.0006] | 0.1404 → 0.1371 | −0.0034 [−0.0077, −0.0001] |
| whisper-base | .litertlm fp32 | 0.2030 → 0.2033 | +0.0003 [+0.0000, +0.0009] | 0.0929 → 0.0930 | +0.0001 [+0.0000, +0.0004] |
| whisper-base | .litertlm fp16 | 0.2030 → 0.2033 | +0.0003 [+0.0000, +0.0009] | 0.0929 → 0.0929 | +0.0000 [−0.0002, +0.0003] |
| whisper-base | .litertlm int8 | 0.2030 → 0.2006 | −0.0024 [−0.0073, +0.0025] | 0.0929 → 0.0922 | −0.0008 [−0.0029, +0.0012] |
| whisper-base | ONNX cpu fp32 | 0.2030 → 0.2025 | −0.0006 [−0.0024, +0.0010] | 0.0929 → 0.0925 | −0.0004 [−0.0012, +0.0003] |
| whisper-base | ONNX cpu fp16 | 0.2030 → 0.2025 | −0.0006 [−0.0027, +0.0013] | 0.0929 → 0.0925 | −0.0004 [−0.0013, +0.0002] |
| whisper-base | ONNX cpu int8 | 0.2030 → 0.1969 | −0.0061 [−0.0181, +0.0017] | 0.0929 → 0.0910 | −0.0019 [−0.0055, +0.0006] |
| whisper-small | .litertlm fp32 | 0.1040 → 0.1040 | +0.0000 [+0.0000, +0.0000] | 0.0500 → 0.0500 | +0.0000 [+0.0000, +0.0000] |
| whisper-small | .litertlm fp16 | 0.1040 → 0.1040 | +0.0000 [+0.0000, +0.0000] | 0.0500 → 0.0500 | +0.0000 [+0.0000, +0.0000] |
| whisper-small | .litertlm int8 | 0.1040 → 0.1044 | +0.0004 [−0.0027, +0.0043] | 0.0500 → 0.0507 | +0.0008 [−0.0017, +0.0049] |
| whisper-small | ONNX cpu fp32 | 0.1040 → 0.1039 | −0.0001 [−0.0008, +0.0007] | 0.0500 → 0.0499 | −0.0000 [−0.0004, +0.0003] |
| whisper-small | ONNX cpu fp16 | 0.1040 → 0.1041 | +0.0001 [−0.0006, +0.0010] | 0.0500 → 0.0498 | −0.0001 [−0.0007, +0.0004] |
| whisper-small | ONNX cpu int8 | 0.1040 → 0.1029 | −0.0011 [−0.0031, +0.0008] | 0.0500 → 0.0500 | +0.0001 [−0.0008, +0.0011] |

Over the eight languages together no file's word or character error rate resolved above the
original's, and tiny's ONNX cpu int8 folder's resolved below it; that is not so for every
language: on 293 further Russian clips of FLEURS's test split, whose sentences are not among
the 400, tiny's `.litertlm` int8 file lost WER +0.0171 [+0.0050, +0.0320] and CER +0.0060
[+0.0024, +0.0101].

## Speech to text: Whisper on FLEURS Swahili

Measured 2026-12-26 with litetune's own stages at commit `b5bd5e75` of the change that adds
them (the CUDA rows at `c6641a9a`, which differs in `verify` passing the CUDA libraries to the
runtime and recording which checkpoint a file came from). Three multilingual Whispers, each at
its pinned revision: `openai/whisper-tiny` at `169d4a43`, `openai/whisper-base` at `e37978b9`
and `openai/whisper-small` at `973afd24`. The rows are FLEURS Swahili (`google/fleurs`, `sw_ke`,
downloaded 2026-12-24), each clip resampled to 16 kHz mono WAV with its transcription and
grouped by its FLEURS sentence id. Of the 2,998 training clips, one whose transcription is 139
tokens was left out, since `tune` refuses a row past the 128-token budget; `prepare` held 66 of
the other 2,997 out, and `tune` trained on 2,931 (44,759 s of audio). `verify` reads 485 clips of
FLEURS's own test split, which `prepare` split 485 held out and 2 aside, none of them trained on.

`tune` ran litetune's defaults on one NVIDIA L4 (24 GB): LoRA r32/α64 on q/k/v/out_proj, fc1 and
fc2, 5 epochs, lr 1e-3, batch 16 (8 for small), torch
2.15.0, transformers 5.27.1, peft 0.22.0. `convert litertlm` and `convert onnx` ran on a 64-vCPU
x86-64 Linux machine (`Intel(R) Xeon(R) CPU @ 2.80GHz`), and the CPU verifies there; LiteRT on
ai-edge-litert 2.4.1 through `CompiledModel`, ONNX on onnxruntime-genai 0.20.0. Each reference is
the tuned checkpoint in transformers at float32, decoded with the app's policy: the prompt
`<|startoftranscript|><|sw|><|transcribe|><|notimestamps|>`, a 30 s window, 128 tokens in all,
greedy. The score is word error rate after `verify`'s normalization (NFKC, casefold, punctuation
and symbols to spaces); the conversion cost is the candidate's WER minus the reference's, with a
95 % interval from a paired bootstrap over the clips (10,000 resamples, seed 0). A cost whose
interval leaves out zero is resolved: above zero it is a loss larger than this sample's noise.

| tune | steps | seconds | loss, first → last | base WER | tuned WER | tuning gain [95 %] |
|---|---|---|---|---|---|---|
| whisper-tiny | 916 | 423 | 2.621 → 0.066 | 1.0973 | 0.3720 | −0.7253 [−0.7769, −0.6772] |
| whisper-base | 916 | 867 | 2.216 → 0.038 | 1.1454 | 0.3099 | −0.8355 [−0.8988, −0.7758] |
| whisper-small | 1,832 | 2,737 | 1.692 → 0.020 | 0.8066 | 0.2298 | −0.5768 [−0.6152, −0.5415] |

A word error rate counts inserted words too, so it can pass 1, as tiny's and base's untuned
ones did. The base column is `verify --with-base` in each CUDA fp32 folder's run; the tuning gain
is the tuned WER minus the base's, with the same paired interval.

### The Whisper files

At `b5bd5e75`, with the recipes litetune 0.13.3 shipped, `convert litertlm` wrote one bare two-signature `model.tflite`
per precision, `encode` and `decode` as flutter_edge_ai_speech's Whisper profile calls them, the
graph `convert tflite` writes now and the `.litertlm` holds; `convert onnx` wrote onnxruntime-genai
folders for the CPU, CUDA and WebGPU in each precision.

| model | LiteRT fp32 | fp16 | int8 | int4 | convert seconds |
|---|---|---|---|---|---|
| whisper-tiny | 150,666,848 | 98,353,360 | 40,803,728 | 46,161,376 | 131 |
| whisper-base | 289,868,128 | 175,871,072 | 76,796,480 | 74,548,304 | 354 |
| whisper-small | 966,164,816 | 530,625,072 | 249,329,744 | 188,566,432 | 722 |

fp16 was fp16 weights with an int8 embedding table (`weight_only_wf16_emb8_afp32`): the Metal GPU
delegate refused a float16 embedding table. int8 was `dynamic_wi8_afp32`, int8 weights with activations quantized at
run time. int4 was GPTQ on 128 training clips, int4 weights in blocks of 32 with an int8 embedding
table; the convert check found every int4 weight in each file (65 in tiny, 97 in base, 193 in
small) to be the one GPTQ wrote. In tiny the int4 file was larger than the int8 one. These are
0.13.3's recipes: litetune now keeps the fp16 file's embedding table float32 and trains int4 on
its grid ([A Whisper](docs/formats.md#a-whisper-convert-litertlm-convert-tflite-and-convert-onnx)).

| model | ONNX cpu fp32 | cpu fp16 | cpu int8 | cpu int4 | cuda / webgpu int8 | cuda / webgpu int4 |
|---|---|---|---|---|---|---|
| whisper-tiny | 234,751,656 | 119,398,904 | 135,118,080 | 128,610,680 | 86,917,269 | 80,409,828 |
| whisper-base | 400,683,686 | 202,384,286 | 211,317,216 | 193,119,640 | 140,647,180 | 122,449,542 |
| whisper-small | 1,130,496,105 | 567,346,206 | 507,311,574 | 422,885,513 | 364,165,175 | 279,738,903 |

### Whisper conversion cost on the CPU

485 held-out clips on the 64-vCPU Linux machine above, each file against the checkpoint it was
converted from: LiteRT on ai-edge-litert 2.4.1 through `CompiledModel` on the CPU, ONNX on
onnxruntime-genai 0.20.0's CPU provider. The LiteRT files were litetune 0.13.3's: fp32, fp16
weights with an int8 embedding table, int8 (`dynamic_wi8_afp32`) and int4 by GPTQ; the ONNX folders were the builder's
`cpu-fp32`, `cpu-fp16`, `cpu-int8` and `cpu-int4`.

| model | file | clips | reference WER | file WER | conversion cost [95 %] | clips transcribed differently | CER cost [95 %] | verdict |
|---|---|---|---|---|---|---|---|---|
| whisper-tiny | LiteRT fp32 | 485 clips | 0.3720 | 0.3720 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 485/485 clips |
| whisper-tiny | LiteRT fp16 (int8 embedding table) | 485 clips | 0.3720 | 0.3701 | −0.0019 [−0.0088, +0.0026] | 74 | −0.0013 [−0.0043, +0.0006] | within noise |
| whisper-tiny | LiteRT int8 | 485 clips | 0.3720 | 0.3771 | +0.0051 [−0.0046, +0.0140] | 343 | +0.0042 [−0.0017, +0.0111] | within noise |
| whisper-tiny | LiteRT int4 | 485 clips | 0.3720 | 0.4477 | +0.0757 [+0.0607, +0.0908] | 479 | +0.0413 [+0.0329, +0.0510] | resolved: a loss above noise |
| whisper-tiny | ONNX fp32 | 485 clips | 0.3720 | 0.3728 | +0.0008 [−0.0016, +0.0034] | 65 | +0.0007 [−0.0007, +0.0025] | within noise |
| whisper-tiny | ONNX fp16 | 485 clips | 0.3720 | 0.3728 | +0.0008 [−0.0018, +0.0035] | 69 | +0.0007 [−0.0007, +0.0025] | within noise |
| whisper-tiny | ONNX int8 | 485 clips | 0.3720 | 0.3689 | −0.0031 [−0.0115, +0.0056] | 196 | +0.0021 [−0.0043, +0.0120] | within noise |
| whisper-tiny | ONNX int4 | 485 clips | 0.3720 | 0.4142 | +0.0422 [+0.0300, +0.0548] | 469 | +0.0212 [+0.0145, +0.0290] | resolved: a loss above noise |
| whisper-base | LiteRT fp32 | 485 clips | 0.3099 | 0.3099 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 485/485 clips |
| whisper-base | LiteRT fp16 (int8 embedding table) | 485 clips | 0.3099 | 0.3120 | +0.0021 [+0.0001, +0.0042] | 47 | +0.0004 [−0.0002, +0.0011] | resolved: a loss above noise |
| whisper-base | LiteRT int8 | 485 clips | 0.3099 | 0.3140 | +0.0041 [−0.0049, +0.0130] | 276 | −0.0006 [−0.0080, +0.0057] | within noise |
| whisper-base | LiteRT int4 | 485 clips | 0.3099 | 0.3475 | +0.0376 [+0.0215, +0.0562] | 437 | +0.0209 [+0.0103, +0.0325] | resolved: a loss above noise |
| whisper-base | ONNX fp32 | 485 clips | 0.3099 | 0.3084 | −0.0015 [−0.0081, +0.0025] | 54 | −0.0015 [−0.0066, +0.0016] | within noise |
| whisper-base | ONNX fp16 | 485 clips | 0.3099 | 0.3092 | −0.0007 [−0.0073, +0.0036] | 63 | −0.0012 [−0.0063, +0.0018] | within noise |
| whisper-base | ONNX int8 | 485 clips | 0.3099 | 0.3110 | +0.0011 [−0.0017, +0.0038] | 148 | +0.0004 [−0.0010, +0.0017] | within noise |
| whisper-base | ONNX int4 | 485 clips | 0.3099 | 0.3342 | +0.0244 [+0.0077, +0.0461] | 418 | +0.0079 [−0.0014, +0.0177] | resolved: a loss above noise |
| whisper-small | LiteRT fp32 | 485 clips | 0.2298 | 0.2298 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 485/485 clips |
| whisper-small | LiteRT fp16 (int8 embedding table) | 485 clips | 0.2298 | 0.2301 | +0.0003 [+0.0000, +0.0007] | 15 | +0.0004 [−0.0000, +0.0008] | within noise |
| whisper-small | LiteRT int8 | 485 clips | 0.2298 | 0.2329 | +0.0031 [+0.0000, +0.0067] | 166 | +0.0019 [+0.0001, +0.0045] | within noise |
| whisper-small | LiteRT int4 | 485 clips | 0.2298 | 0.2371 | +0.0073 [+0.0022, +0.0125] | 351 | +0.0036 [+0.0015, +0.0057] | resolved: a loss above noise |
| whisper-small | ONNX fp32 | 485 clips | 0.2298 | 0.2283 | −0.0015 [−0.0031, +0.0000] | 34 | −0.0004 [−0.0009, −0.0000] | within noise |
| whisper-small | ONNX fp16 | 485 clips | 0.2298 | 0.2282 | −0.0016 [−0.0032, −0.0002] | 34 | −0.0004 [−0.0008, +0.0000] | resolved: below the reference |
| whisper-small | ONNX int8 | 485 clips | 0.2298 | 0.2288 | −0.0010 [−0.0030, +0.0010] | 91 | −0.0003 [−0.0012, +0.0005] | within noise |
| whisper-small | ONNX int4 | 485 clips | 0.2298 | 0.2385 | +0.0087 [+0.0041, +0.0136] | 329 | +0.0053 [+0.0024, +0.0086] | resolved: a loss above noise |

The fp32 LiteRT files wrote the reference's tokens on every clip, all three sizes. int4
lost more than this sample's noise in every file, in both formats: tiny lost the most (+0.0757
WER as LiteRT, +0.0422 as ONNX), small the least (+0.0073 and +0.0087). base's LiteRT fp16 file,
fp16 weights with an int8 embedding table, lost +0.0021 [+0.0001, +0.0042]: a loss above noise,
transcribing 47 clips of 485 differently. small's ONNX fp16 folder scored below its reference, −0.0016 [−0.0032,
−0.0002]. Every other file's cost is within noise. The character error rate agrees with the word
error rate on which int4 files lose, except base's ONNX folder, whose CER interval holds zero,
and it resolves a loss in small's LiteRT int8 file, +0.0019 [+0.0001, +0.0045], that WER does
not.

### Whisper ONNX folders on CUDA

The `cuda-*` folders, verified on the NVIDIA L4 under Linux at `c6641a9a`: onnxruntime-genai-cuda
0.20.0 with onnxruntime-gpu 1.32.0 and the CUDA 13 libraries from PyPI that `envs` pins, `verify
--backend gpu`. The folders were built again on that machine by `convert onnx` at the same commit,
with the recipes litetune 0.13.3 shipped, so each run checked that its folder came from the reference it was scored against ("reference
is the file's source", passed in all twelve). The reference is decoded on the CPU at float32 here
as on the CPU machine, and its word error rate is the CPU table's to every digit printed. The
`cuda-int8` and `cuda-int4` folders are the builder's GPU quantizations, smaller than the `cpu-`
ones (the file table above), so their costs are their own.

| model | file | clips | reference WER | file WER | conversion cost [95 %] | clips transcribed differently | CER cost [95 %] | verdict |
|---|---|---|---|---|---|---|---|---|
| whisper-tiny | ONNX fp32 | 485 clips | 0.3720 | 0.3730 | +0.0010 [−0.0015, +0.0037] | 70 | +0.0007 [−0.0007, +0.0025] | within noise |
| whisper-tiny | ONNX fp16 | 485 clips | 0.3720 | 0.3719 | −0.0001 [−0.0027, +0.0026] | 73 | +0.0003 [−0.0012, +0.0021] | within noise |
| whisper-tiny | ONNX int8 | 485 clips | 0.3720 | 0.3700 | −0.0020 [−0.0106, +0.0067] | 172 | +0.0021 [−0.0045, +0.0120] | within noise |
| whisper-tiny | ONNX int4 | 485 clips | 0.3720 | 0.4282 | +0.0561 [+0.0374, +0.0786] | 468 | +0.0292 [+0.0188, +0.0417] | resolved: a loss above noise |
| whisper-base | ONNX fp32 | 485 clips | 0.3099 | 0.3087 | −0.0012 [−0.0078, +0.0028] | 56 | −0.0013 [−0.0064, +0.0018] | within noise |
| whisper-base | ONNX fp16 | 485 clips | 0.3099 | 0.3083 | −0.0016 [−0.0082, +0.0026] | 65 | −0.0014 [−0.0065, +0.0017] | within noise |
| whisper-base | ONNX int8 | 485 clips | 0.3099 | 0.3117 | +0.0018 [−0.0063, +0.0097] | 111 | +0.0004 [−0.0057, +0.0058] | within noise |
| whisper-base | ONNX int4 | 485 clips | 0.3099 | 0.3373 | +0.0275 [+0.0084, +0.0512] | 424 | +0.0101 [+0.0003, +0.0210] | resolved: a loss above noise |
| whisper-small | ONNX fp32 | 485 clips | 0.2298 | 0.2285 | −0.0013 [−0.0029, +0.0002] | 33 | −0.0004 [−0.0009, −0.0000] | within noise |
| whisper-small | ONNX fp16 | 485 clips | 0.2298 | 0.2282 | −0.0016 [−0.0032, −0.0002] | 37 | −0.0003 [−0.0008, +0.0002] | resolved: below the reference |
| whisper-small | ONNX int8 | 485 clips | 0.2298 | 0.2285 | −0.0013 [−0.0030, +0.0003] | 57 | −0.0000 [−0.0006, +0.0005] | within noise |
| whisper-small | ONNX int4 | 485 clips | 0.2298 | 0.2381 | +0.0083 [+0.0036, +0.0132] | 333 | +0.0053 [+0.0025, +0.0085] | resolved: a loss above noise |

What the CPU table found, the CUDA folders found again: int4 lost more than noise at every size,
the most on tiny (+0.0561), the least on small (+0.0083), and every fp32, fp16 and int8 folder's
cost is within noise except small's fp16 folder, again below its reference, −0.0016 [−0.0032,
−0.0002]. tiny's `cuda-int4` folder lost more than its `cpu-int4` one, +0.0561 against +0.0422,
with overlapping intervals.

### The same Whisper files on a Mac Metal GPU

The files the CPU machine converted, verified with `--backend gpu` on a Mac mini (Apple M5 Pro),
the WebGPU runs at `b60d8181`, which registers the WebGPU provider, and base's and small's
runs with the review fixes after it, whose decoding scripts and scoring are `b60d8181`'s byte
for byte: the LiteRT files on ai-edge-litert 2.4.1's GPU accelerator (Metal, `CompiledModel`,
float32 GPU precision, fully accelerated), the `webgpu-*` ONNX folders on onnxruntime-genai 0.20.0
with `onnxruntime-ep-webgpu` 0.6.0, its fp16 and int8 folders built before 0.13.3 set
`enableMatmulFp32Accumulation` in them (#253). The reference is decoded on the Mac's CPU at float32, as on
the other machines; on tiny's 485 clips its word error rate is theirs, 0.3720. tiny ran all 485 clips; base and small
ran the first 100 of them (`--limit 100`), since each run decodes its reference again on the
CPU and a LiteRT file without a key-value cache took about 44 to 76 minutes per tiny run here. The
LiteRT files were the CPU table's: fp32, fp16 weights with an int8 embedding table, int8
(`dynamic_wi8_afp32`) and int4 by GPTQ. Each file without a float embedding table ran with the
GPU delegate's constant tensor sharing on.

| model | file | clips | reference WER | file WER | conversion cost [95 %] | clips transcribed differently | CER cost [95 %] | verdict |
|---|---|---|---|---|---|---|---|---|
| whisper-tiny | LiteRT fp32 | 485 clips | 0.3720 | 0.3720 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 485/485 clips |
| whisper-tiny | LiteRT fp16 (int8 embedding table) | 485 clips | 0.3720 | 0.3701 | −0.0019 [−0.0088, +0.0026] | 74 | −0.0013 [−0.0043, +0.0006] | within noise |
| whisper-tiny | LiteRT int8 | 485 clips | 0.3720 | 0.3748 | +0.0028 [−0.0061, +0.0108] | 304 | +0.0027 [−0.0030, +0.0100] | within noise |
| whisper-tiny | LiteRT int4 | 485 clips | 0.3720 | 0.4465 | +0.0745 [+0.0612, +0.0877] | 477 | +0.0402 [+0.0325, +0.0492] | resolved: a loss above noise |
| whisper-tiny | ONNX fp32 | 485 clips | 0.3720 | 0.3732 | +0.0012 [−0.0013, +0.0039] | 66 | +0.0007 [−0.0007, +0.0025] | within noise |
| whisper-tiny | ONNX fp16 | 485 clips | 0.3720 | 0.3680 | −0.0040 [−0.0114, +0.0018] | 242 | −0.0015 [−0.0050, +0.0013] | within noise |
| whisper-tiny | ONNX int8 | 485 clips | 0.3720 | 0.3738 | +0.0018 [−0.0082, +0.0123] | 252 | +0.0039 [−0.0029, +0.0141] | within noise |
| whisper-tiny | ONNX int4 | 485 clips | 0.3720 | 0.4144 | +0.0424 [+0.0305, +0.0540] | 466 | +0.0226 [+0.0159, +0.0302] | resolved: a loss above noise |
| whisper-base | LiteRT fp32 | 100 clips | 0.3226 | 0.3226 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 100/100 clips |
| whisper-base | LiteRT fp16 (int8 embedding table) | 100 clips | 0.3226 | 0.3256 | +0.0030 [+0.0005, +0.0060] | 8 | +0.0011 [+0.0001, +0.0025] | resolved: a loss above noise |
| whisper-base | LiteRT int8 | 100 clips | 0.3226 | 0.3266 | +0.0040 [−0.0062, +0.0149] | 43 | +0.0023 [−0.0018, +0.0070] | within noise |
| whisper-base | LiteRT int4 | 100 clips | 0.3226 | 0.3402 | +0.0176 [−0.0260, +0.0476] | 90 | +0.0066 [−0.0294, +0.0285] | within noise |
| whisper-base | ONNX fp32 | 100 clips | 0.3226 | 0.3116 | −0.0110 [−0.0417, +0.0063] | 16 | −0.0097 [−0.0333, +0.0024] | within noise |
| whisper-base | ONNX fp16 | 100 clips | 0.3226 | 0.3086 | −0.0140 [−0.0541, +0.0083] | 36 | −0.0118 [−0.0435, +0.0054] | within noise |
| whisper-base | ONNX int8 | 100 clips | 0.3226 | 0.3066 | −0.0161 [−0.0551, +0.0060] | 34 | −0.0124 [−0.0436, +0.0040] | within noise |
| whisper-base | ONNX int4 | 100 clips | 0.3226 | 0.3241 | +0.0015 [−0.0393, +0.0294] | 86 | −0.0057 [−0.0403, +0.0142] | within noise |
| whisper-small | LiteRT fp32 | 100 clips | 0.2323 | 0.2323 | +0.0000 [+0.0000, +0.0000] | 0 | +0.0000 [+0.0000, +0.0000] | the reference's transcription on 100/100 clips |
| whisper-small | LiteRT fp16 (int8 embedding table) | 100 clips | 0.2323 | 0.2323 | +0.0000 [+0.0000, +0.0000] | 3 | +0.0002 [−0.0006, +0.0009] | within noise |
| whisper-small | LiteRT int8 | 100 clips | 0.2323 | 0.2303 | −0.0020 [−0.0068, +0.0027] | 23 | −0.0027 [−0.0060, −0.0002] | within noise |
| whisper-small | LiteRT int4 | 100 clips | 0.2323 | 0.2418 | +0.0095 [−0.0025, +0.0217] | 68 | +0.0033 [−0.0028, +0.0095] | within noise |
| whisper-small | ONNX fp32 | 100 clips | 0.2323 | 0.2288 | −0.0035 [−0.0088, +0.0010] | 10 | −0.0008 [−0.0026, +0.0007] | within noise |
| whisper-small | ONNX fp16 | 100 clips | 0.2323 | 0.2308 | −0.0015 [−0.0083, +0.0046] | 26 | −0.0006 [−0.0039, +0.0021] | within noise |
| whisper-small | ONNX int8 | 100 clips | 0.2323 | 0.2283 | −0.0040 [−0.0108, +0.0023] | 22 | −0.0003 [−0.0039, +0.0030] | within noise |
| whisper-small | ONNX int4 | 100 clips | 0.2323 | 0.2418 | +0.0095 [+0.0010, +0.0184] | 59 | +0.0037 [−0.0011, +0.0083] | resolved: a loss above noise |

The fp32 LiteRT files wrote the reference's tokens on every clip on the Metal GPU too, all
three sizes. tiny's int4 files lost more than noise on both GPU runtimes, its LiteRT file
+0.0745 [+0.0612, +0.0877] on Metal (+0.0757 on the CPU) and its WebGPU folder +0.0424
[+0.0305, +0.0540]; its fp16 and int8 files are within noise. base's LiteRT fp16 file, fp16
weights with an int8 embedding table, lost +0.0030 [+0.0005, +0.0060] on 100 clips, a loss above
noise, as on the CPU over 485 clips (+0.0021). small's WebGPU int4 folder lost +0.0095 [+0.0010,
+0.0184]. base's and small's LiteRT int4 files and base's WebGPU int4 folder are within noise
here, with intervals of 100 clips that hold the losses the CPU and CUDA tables resolve on 485
(base's LiteRT int4 file +0.0176 [−0.0260, +0.0476] here, +0.0376 on the CPU). Every other file
is within noise.

### Limitations carried by these numbers

- One language and one kind of speech: FLEURS's read Swahili sentences. The untuned checkpoints
  are not a baseline for other languages.
- Each reference is the tuned checkpoint decoded on the CPU at float32 with the app's policy; a
  cost says how far a file is from that decode, not from the transcriptions.
- No file here was run inside flutter_edge_ai_speech. `convert litertlm` checked each file's
  `encode` and `decode` signatures against what the app's Whisper profile calls, and the LiteRT runs
  decoded through those signatures with the profile's prompt, window, mask and token budget.
- The seconds in the tables are not speed measurements: the CPU verifies ran side by side on one
  machine, and the Mac was running other work.
- The files the CPU machine and the Mac verified were converted at `b5bd5e75`, before `convert`
  recorded the checkpoint's digests, so those runs did not check that a file came from its
  reference; the Mac runs say so in a note. The CUDA runs, on folders built at `c6641a9a`, did.
- On the Mac, base and small were verified on 100 clips, not 485; their intervals are wider
  for it. The 485-clip numbers for those two are the CPU and CUDA tables'.
- The tunes ran at `b5bd5e75`, whose step plan counted five passes as one run of rows rather
  than five passes each ending on its own partial batch: 916 steps for tiny and base and 1,832
  for small, where five full passes over 2,931 clips take 920 at batch 16 and 1,835 at batch 8.
  The last pass stopped that many batches short of its end. `tune` now plans the full passes.

## A robot policy: SmolVLA in LIBERO

`lerobot/smolvla_libero` at `1611e7bf`, LeRobot's SmolVLA fine-tuned on `lerobot/libero`,
converted by `convert litertlm` into one LiteRT file per recipe and measured by `verify --scorer
action` against the float policy it came from. The split is `prepare --data lerobot/libero
--seed 0` at the dataset's commit `a1aaacb7`: 40 tasks, 1,340 training episodes, 353 held out.
The policy was trained by LeRobot on all of `lerobot/libero`, held-out episodes included, so this
measures conversion, not a fine-tune litetune ran. Conversion in the `vla-litert-export`
environment: litert-torch 0.10.0, torch 2.14.1, ai-edge-quantizer 0.10.1, ai-edge-litert 2.3.0;
verify with lerobot 0.7.0, torch 2.15.0, ai-edge-litert 2.3.0. The files' `model.tflite`
sha256: fp32 `820bd29b`, fp16 `38f34e55`, int8 `5fd7c245`, int4 `c9dbde96` (rounded to nearest,
with the single-block rule); fp32, fp16 and int8 are byte for byte the files verified on
the Mac below.

int4 made from the policy's training split showed no loss of task success that this protocol
resolves, in LiteRT and in ONNX, in both of the forms `convert` wrote in litetune 0.13.0 to 0.13.3 (the files LIBERO ran came
from the development scripts these forms come from; how near `convert`'s own are, in
[int4 tuned on a GPU](#int4-tuned-on-a-gpu)): every linear layer int4 by
GPTQ where the format's blocks hold it, with the scales, biases and norms tuned on a GPU; and some
layers kept at int8 on a machine without one. `convert litertlm` reads the split from
`--calibration-data`, and both commands from the `litetune.json` a `tune` output carries; for the
ONNX files of this Hub policy, which carries none, the policy was given one naming the split. Those
two forms come first, against a float reference run on 2026-12-20 with lerobot 0.7.1, hf-libero
0.1.6 and mujoco 3.3.7; fp32, fp16 and int8 against an earlier one follow, in
[Task success in LIBERO](#task-success-in-libero).

### int4 tuned on a GPU

`convert`'s `int4` for a SmolVLA policy on a machine with a GPU, as litetune 0.13.0 to 0.13.3
wrote it: every linear layer int4 by GPTQ
(in LiteRT all but the 720-wide ones, which blocks of 32 cannot hold and which are int8), then the scales, the biases and the norms tuned to the float policy's actions
([how](docs/formats.md#int4-by-gptq-for-a-vla-policy)). `lerobot/smolvla_libero`, 400 episodes a
side, against the float reference of [int4 with int8 layers](#int4-with-int8-layers), run on the
same host and versions:

| candidate | file | task success | cost against the reference |
|---|---|---|---|
| Float reference, torch on the CPU | | 0.8350 ±0.0364 | |
| int4, LiteRT | 283 MB | 0.8425 ±0.0357 | −0.0075 ±0.0357 *(unresolved)* |
| int4, ONNX | 349 MB | 0.8400 ±0.0359 | −0.0050 ±0.0353 *(unresolved)* |

- **It costs nothing this protocol resolves, in either format**, in a file 72 MB
  (LiteRT) and 75 MB (ONNX) smaller than with int8 layers.
- **By suite**, the ONNX file against the reference, successes out of 100: `libero_spatial` 86 / 85,
  `libero_object` 89 / 92, `libero_goal` 87 / 85, `libero_10` 74 / 72.
- **By task:** the ONNX file completed no task 3 or more times of 10 fewer than the reference; the
  LiteRT file one, `libero_goal` 9, 5 against 8.
- **Which files.** The development scripts the recipe comes from made both: the ONNX one with the
  400 steps `convert` takes, the LiteRT one with 120 steps at 2e-4.
- **`convert`'s own files against those**, made on an Apple M5 Pro's GPU in 55 (ONNX) and 59 (LiteRT)
  minutes, 349 and 283 MB: mean distance to the float policy's actions over the first 10 steps of a
  chunk, on 127 frames of 84 held-out episodes no file was fitted on, 39 tasks, 50 of the frames
  from two of them ("pick up the black bowl on the stove…" and "turn on the stove"):

  | format | `convert`'s file | the file LIBERO ran | difference, 95% over episodes |
  |---|---|---|---|
  | ONNX | 0.0319 | 0.0314 | +0.0006 ±0.0023 *(unresolved)* |
  | LiteRT | 0.0462 | 0.0519 | −0.0057 ±0.0035 |

- **On the Mac's GPU** `convert`'s LiteRT file runs fully accelerated, with constant tensor sharing:
  offline `verify`, 2 held-out episodes and 10 chunks, mean / max |Δ| 0.045 / 0.55 there and
  0.046 / 0.39 on the CPU, normalised units.

### int4 with int8 layers

`convert`'s `int4` for a SmolVLA policy on a machine without a GPU, in LiteRT and in ONNX, as
litetune 0.13.0 to 0.13.3 wrote it: the vision encoder, the first eight
text layers and the projections `state_proj`, `action_in_proj` and `action_time_mlp_in` at int8 (131
linear layers), the rest int4 by GPTQ (in LiteRT the 720-wide layers int8, as in every int4).
`lerobot/smolvla_libero`, the LIBERO protocol of
[Task success in LIBERO](#task-success-in-libero), 400 episodes a side, on the CPU of a 128-vCPU x86-64 host, 2026-12-20 and 2026-12-21, with lerobot
0.7.1, hf-libero 0.1.6, mujoco 3.3.7, ai-edge-litert 2.4.1 and ONNX Runtime 1.32.0, converted by the
development build this recipe comes from. The float reference was run anew there, once, and reused:
it is not the 0.8200 of [Task success in LIBERO](#task-success-in-libero), which ran with
lerobot 0.7.0, hf-libero 0.1.5 and mujoco 3.8.1.

| candidate | file | task success | cost against the reference |
|---|---|---|---|
| Float reference, torch on the CPU | | 0.8350 ±0.0364 | |
| int4, LiteRT (`9bea76df`) | 355 MB | 0.8450 ±0.0355 | −0.0100 ±0.0346 *(unresolved, 50)* |
| int4, ONNX | 424 MB | 0.8400 ±0.0359 | −0.0050 ±0.0318 *(unresolved, 42)* |

Per suite, successes out of 100 (reference / LiteRT / ONNX): `libero_spatial` 85 / 89 / 86,
`libero_object` 92 / 89 / 92, `libero_goal` 85 / 84 / 87, `libero_10` 72 / 76 / 71.

- **int4 costs nothing this protocol resolves, in either format.** The recipe was chosen on two of
  the 40 tasks, `libero_spatial` 7 and `libero_goal` 7; on the other 38 the costs are −0.0079
  ±0.0361 and −0.0053 ±0.0326.
- **By task:** the LiteRT file completed no task 3 or more times of 10 fewer than the reference; the
  ONNX file one, `libero_10` 4, 2 against 6.
- **How the weights were made.** GPTQ on 256 frames of 80 of the split's training episodes, drawn
  evenly over its 40 tasks, layer after layer, each reading the output of the layers already
  quantized. It needs no GPU: the ONNX convert took 5253 s on an Apple Silicon Mac mini's CPU, 4798 s
  of it GPTQ. In the ONNX file GPTQ computed 166 of the 297 weights and the other 131 are 8-bit; the
  Hessian-weighted error of the rounded weights fell from 1685 to 262.

### Task success in LIBERO

LeRobot's LIBERO protocol, as `verify` runs it: four suites × 10 tasks × 10 episodes, 400 per
side, from LIBERO's initial states with a hard reset, batch 1, episode *i* of each task seeded
`0 + i`, each episode's flow-matching noise drawn from a generator seeded by its suite, task and
seed, the same on both sides; the two cameras rendered at 256 × 256, the size the checkpoint's
`config.json` declares. Episodes are paired by suite, task, episode and seed, and the difference
is the paired (McNemar) one with its 95 % interval. Both sides ran on one 128-vCPU x86-64 host
(2026-12-12, litetune at `054ed74`, the manifests say 0.11.2): the reference is the float policy
in torch on the CPU in float32, in forty processes of three threads, run once and reused from
litetune's reference cache by the other three recipes; the candidate serves `sample_actions`
through ai-edge-litert's CompiledModel on the CPU accelerator alone, also in forty processes of
three threads. Everything else in the loop is LeRobot's on both sides (hf-libero 0.1.5, mujoco
3.8.1), and both rendered with OSMesa (llvmpipe).

| candidate | file | task success | cost against the reference |
|---|---|---|---|
| Float reference, torch on the CPU | | 0.8200 ±0.0377 | |
| fp32 | 1,579 MB | 0.8175 ±0.0379 | +0.0025 ±0.0273 *(unresolved, 31 of 400 episodes discordant)* |
| fp16 (`weight_only_wf16_fc_afp32`) | 890 MB | 0.8375 ±0.0362 | −0.0175 ±0.0273 *(unresolved, 31)* |
| int8 (`dynamic_wi8_flat16_afp32`) | 437 MB | 0.8025 ±0.0390 | +0.0175 ±0.0298 *(unresolved, 37)* |

Per suite, successes out of 100, and in brackets the episodes only the reference / only the
candidate completed:

| suite | reference | fp32 | fp16 | int8 |
|---|---|---|---|---|
| `libero_spatial` | 79 | 78 (3 / 2) | 81 (2 / 4) | 78 (5 / 4) |
| `libero_object` | 92 | 92 (2 / 2) | 91 (3 / 2) | 89 (6 / 3) |
| `libero_goal` | 86 | 87 (1 / 2) | 88 (1 / 3) | 82 (4 / 0) |
| `libero_10` | 71 | 70 (10 / 9) | 75 (6 / 10) | 72 (7 / 8) |

- **fp32, fp16 and int8: no conversion cost this protocol resolves.**
- **verify said `passed` for all three.** No `--max-conversion-cost` was set, so the gate could
  not be checked; a manifest carries a resolved cost among its warnings, which `verify` prints
  under the status.

The same candidates against a float reference on CUDA, one NVIDIA A100 40 GB in four processes of
three threads (2026-12-12, litetune from a development build of #175 with the same closed-loop
rules, the candidates on another 128-vCPU host): every candidate episode came out the
same as above, and the reference succeeded in 0.8500 ±0.0350 of its episodes (per suite 82, 94,
88, 76). Against it fp32 cost +0.0325 ±0.0225 and int8 +0.0475 ±0.0306, both resolved, fp16
+0.0125 ±0.0235, unresolved. The 0.03 the float policy gained on CUDA
is the device's, not the conversion's; its cause was not isolated (TF32 was off; `lerobot-eval`
turns cuDNN's benchmark mode on, lerobot 0.7.0 scripts/lerobot_eval.py:829). `verify` now runs the reference on the candidate's device class: a candidate
on the CPU is compared with a reference on the CPU.

Offline, in the same runs, on the first 2 held-out episodes (11 action chunks, the same frames
and noise on both sides, LiteRT on the 128-vCPU host's CPU), mean / max |Δ| of the actions in
normalised units: fp32 6.9e-7 / 9.1e-6, fp16 9.4e-5 / 1.2e-3, int8 0.0162 / 2.03. Offline |Δ| has no threshold; the closed loop is the measurement `verify` gates on. The same
int8 file's largest difference depends on the CPU that ran it: 0.18 on the Mac's CPU on one
thread (below), 2.02 and 2.03 on two x86-64 hosts (16 and 128 vCPUs).

### ONNX: fp16

`convert onnx --recipe fp16` of the same policy, 2026-12-17, verified in ONNX
Runtime 1.32.0 on the CPU of a 128-vCPU x86-64 host, as above, against a float
reference run there once and reused for every candidate (0.8200, the same value as above).

| candidate | file | task success | cost against the reference |
|---|---|---|---|
| Float reference, torch on the CPU | | 0.8200 ±0.0377 | |
| fp16 | 815 MB | 0.8150 ±0.0381 | +0.0050 ±0.0277 *(unresolved, 32)* |

Per suite, successes out of 100 (reference / fp16): `libero_spatial` 79 / 76, `libero_object`
92 / 90, `libero_goal` 86 / 88, `libero_10` 71 / 72.

- **fp16 costs nothing that resolves.**
- **Offline**, the first 2 held-out episodes (11 chunks), mean / max |Δ|: fp16 0.000068 /
  0.00072.

### ONNX int8 at `accuracy_level` 4

`int8` is 8-bit `MatMulNBits` at `accuracy_level` 4, which lets ONNX Runtime quantize each
operator's float32 input to int8 to compute it; 0.12.3 left the level unset, which computes in
float32. Measured on a LoRA tune of `lerobot/smolvla_libero` made by litetune, not the policy
above, converted by 0.12.3's code with only the level changed, in ONNX Runtime 1.32.0 on an x86
CPU, with the same LIBERO protocol against that policy's float reference, 400 episodes a side:
the float policy succeeded in 0.7850 ±0.0403 and the level-4 file in 0.7825 ±0.0404, a cost of
+0.0025 ±0.0264 *(unresolved, 29)*.

The same policy's other files against the same float reference (0.7850 ±0.0403), with the same
protocol, verified by litetune 0.12.0:

| candidate | task success | cost | discordant | resolved |
|---|---|---|---|---|
| ONNX `fp32` | 0.7900 ±0.0399 | −0.0050 ±0.0219 | 20 | no |
| ONNX `int8` as 0.12.3 writes it (`MatMulNBits`, level unset) | 0.7875 ±0.0401 | −0.0025 ±0.0264 | 29 | no |
| ONNX `int8` as 0.12.2 and earlier wrote it (`quantize_dynamic`) | 0.6150 ±0.0477 | +0.1700 ±0.0523 | 114 | yes |
| LiteRT `int8` | 0.7875 ±0.0401 | −0.0025 ±0.0290 | 35 | no |

One `sample_actions` call, median of 20, at 4 threads on that x86 CPU: 2.972 s at level 4, 4.009 s
with the level unset, 2.563 s for fp32. On an Apple M5 Pro at 4 threads, for
`lerobot/smolvla_libero` itself with int8 made by the same fold and quantizer, the median of 40
rounds timed in turn: 1.005 s at level 4, 1.142 s unset, 0.803 s for fp32.

### The same files on a Mac: CPU and Metal GPU

Offline `verify` of `lerobot/smolvla_libero`'s files on an Apple M5 Pro against the float policy
in torch on the CPU, the same 2 held-out episodes and 11 chunks, with the files converted again
on 2026-12-12 by this release's code (fp32, fp16 and int8 byte for byte the earlier ones). The
CPU runs LiteRT on one thread (this CPU has SME2, see
[Which runtime each version measures on](docs/reference.md#which-runtime-each-version-measures-on)),
the GPU in float32. verify asks for float32 because on the fp32 file, with three random inputs,
the GPU's float16 default differed from LiteRT on one CPU thread by up to 1.88 (mean 0.24) over
the action columns; and for a file whose embedding table is int8 (int8, int4) it turns on the
GPU's constant tensor sharing, which the manifest records. Mean / max |Δ|, normalised units:

| recipe | file | CPU | Metal GPU |
|---|---|---|---|
| fp32 | 1,579 MB | 6.8e-7 / 7.7e-6 | 7.1e-7 / 6.8e-6, fully accelerated |
| fp16 (`weight_only_wf16_fc_afp32`) | 890 MB | 9.0e-5 / 9.0e-4 | 9.0e-5 / 9.0e-4, fully accelerated |
| int8 (`dynamic_wi8_flat16_afp32`) | 437 MB | 0.014 / 0.18 | 0.0065 / 0.10, fully accelerated, sharing on |

The fp16 and int8 recipes are the VLA path's own, one file for every backend: the GPU delegate
refuses the LLM path's fp16 for its float16 embedding table and the LLM path's int8
(`dynamic_wi8_afp32`) for its dynamic-int8 fully connected ops that take a 3-D input to a 2-D
output, so the VLA fp16 keeps the embedding float32 and the VLA int8 gives those weights float16.
With sharing on, the LLM path's int8 also compiles fully, but its CPU parity at conversion is
worse (max 0.187, mean 0.019 against 0.137 and 0.016 on four random inputs), so the VLA int8
keeps the float16 weights. int4 runs on this GPU only with sharing: building its blockwise int4
weights without it, ai-edge-litert 2.3.0's Metal delegate writes past a heap buffer, and with it
a weight one block wide (input 32) is refused, which is why the int4 recipe writes those two
weights int4 channelwise (the cause and a repro are in docs/notes/vla.md, "Quantized files on
the Metal GPU").
`--backend npu` on this Mac was refused with the runtime's own error ("Some ops are not
accelerated"), on an int8 file of the LLM path's recipe (`dynamic_wi8_afp32`); the VLA recipes'
files were not tried there. No phone, Jetson or NPU has run a VLA file.

### A SmolVLA tuned by litetune from `lerobot/smolvla_base`

`tune --model lerobot/smolvla_base --method lora` at the base's commit `5e8d12a6`, with
nothing else set, so litetune's defaults for the policy: 20,000 steps at batch 64, learning rate
0.001, rank 64 and alpha 64, seed 0; the base's `config.json` trains the action expert only and
freezes the vision encoder. It trained on CUDA (one A100) in 9,626.7 s. The split is `prepare
--data lerobot/libero --seed 0 --heldout-fraction 0.1` at the dataset's commit `a1aaacb7`: 40
tasks, 1,506 training episodes, 187 held out. Unlike the policy above, this one never saw its
held-out episodes, so the float score is a fine-tune's that litetune ran.

litetune 0.12.3 converted it with `convert onnx`, one command per recipe: `int8` (8-bit
`MatMulNBits`, `accuracy_level` unset, as 0.12.3 writes it; 641,313,281 bytes), `fp16`
(818,201,000 bytes) and `int4` by GPTQ on 256 frames of 32 training episodes (345,382,534 bytes).
`verify --scorer action --backend cpu` measured each against the tuned policy with the protocol
of *Task success in LIBERO* above, both sides on the CPU of a 128-vCPU x86-64 host, the
candidate in ONNX Runtime 1.32.0; the float reference ran once, in int8's verify, and was reused
by the other two. All three verifies passed.

| candidate | task success | cost against the reference | offline, normalised mean / max \|Δ\|, 187 episodes |
|---|---|---|---|
| Float reference, torch on the CPU | 0.4850 ±0.0490 | | |
| int8 | 0.4800 ±0.0490 | +0.0050 ±0.0367 *(unresolved, 56)* | 0.0119 / 1.91 |
| fp16 | 0.4675 ±0.0489 | +0.0175 ±0.0363 *(unresolved, 55)* | 0.00017 / 0.277 |
| int4, GPTQ | 0.4225 ±0.0484 | +0.0625 ±0.0507 *(resolved, 107)* | 0.0967 / 2.57 |

Per suite, successes out of 100 (reference / int8 / fp16 / int4): `libero_spatial` 56 / 57 / 58 /
53, `libero_object` 55 / 53 / 53 / 48, `libero_goal` 56 / 56 / 54 / 47, `libero_10` 27 / 26 /
22 / 21.

- **int4 by GPTQ costs +0.0625, resolved; int8 and fp16 cost nothing that resolves.**
- **For scale, litetune 0.12.0's int8**, `quantize_dynamic` with run-time activation
  quantization, against the same tuned policy: 0.0900, a cost of +0.3950 ±0.0661 *(resolved,
  182)*. Its float reference gave the same outcome as 0.12.3's in all 400 episodes, so the
  pairs are the same.
- The float policy succeeded in 0.4850, against 0.8200 for `lerobot/smolvla_libero` above; it is
  one LoRA run from the base at litetune's defaults.

### Earlier runs

Up to litetune 0.12.4, `convert`'s int4 of this policy kept no linear layer at int8 beyond
those the format's blocks cannot hold (LiteRT's 720-wide layers), and tuned nothing. Rounded to nearest it
cost +0.3725 ±0.0648 in LiteRT (0.4475 against the 0.8200 reference) and +0.3075 ±0.0582 in ONNX;
by GPTQ on the split, from 0.12.0 in LiteRT and 0.12.3 in ONNX, +0.0700 ±0.0433 and +0.0475
±0.0424. All four resolved; that is why int4 now keeps some layers at int8 where there is no GPU to
tune on.

Until 2026-12-11 the closed loop rendered LIBERO at LeRobot's default, 360 × 360, not the
256 × 256 the checkpoint declares; `lerobot-eval` compares a channels-first camera by its channels
only, so nothing refused it. Those runs, and one at 256 × 256 the day after with the reference on
an A100 (0.8275; fp32 0.8200, int8 0.8500, the earlier int4 0.4450), also drew the noise once per
process rather than per episode, and the int4 file was the earlier recipe (`2d18a697`). At
360 × 360, the reference on one NVIDIA T4, the candidate on 16 vCPUs, both rendered by llvmpipe:

| candidate | task success | cost against the reference |
|---|---|---|
| Float reference | 0.8375 | |
| fp32 | 0.8225 | +0.0150 ±0.0268 *(unresolved, 30)* |
| int8 | 0.8225 | +0.0150 ±0.0339 *(unresolved, 48)* |
| int4 | 0.4425 | +0.3950 ±0.0668 *(resolved, 186)* |

The float reference on CUDA ran once per recipe there, three times, and gave the same 400
outcomes each time.

### Limitations carried by these numbers

- One policy, one benchmark, one seed per episode; LIBERO's own task set, not held-out
  episodes of the training data.
- Both sides ran on the CPU, the reference in torch and the candidate in LiteRT, so each cost
  holds the two runtimes' arithmetic as well as the conversion; on CUDA the same reference
  succeeded in 0.03 more of its episodes. A paired episode diverges after the first differing
  action, so the pairing is on the start state, not on the trajectory.
- The reference ran once and was reused for the other recipes: a float policy can give
  different episodes from one run to the next.

## A robot policy: GR00T N1.7 in LIBERO

`nvidia/gr00t17-lerobot-libero_spatial-640` at `32a6ec78` (`model.safetensors` sha256
`8a6e55ca…`), NVIDIA's GR00T N1.7 fine-tuned on LIBERO-Spatial, converted by `convert litertlm`
into four LiteRT graphs per recipe and measured by `verify --scorer action` against the float
policy it came from. The data is IPEC-COMMUNITY's `libero_spatial_no_noops_1.0.0_lerobot` (commit
`bf14d625`), the set the checkpoint was trained on, converted from LeRobot dataset v2.1 to v3.0
with LeRobot's own `convert_dataset_v21_to_v30` and split by `prepare --seed 0` (split sha256
`c0a005c3…`): 10 tasks, 342 training episodes, 90 held out. NVIDIA trained the checkpoint on
every episode, so this measures conversion, not a fine-tune litetune ran. The processor model,
`nvidia/Cosmos-Reason2-2B`, was pinned at `9ce19a19` on both sides. Environments `vla-groot` and
`vla-groot-sim`: lerobot 0.7.0, torch 2.14.1, transformers 5.22.2, diffusers 0.39.0, litert-torch
0.10.0, ai-edge-quantizer 0.10.1, ai-edge-litert 2.3.0, hf-libero 0.1.5, mujoco 3.8.1. The four
recipes were converted on 2026-12-12 and 13 on a Linux x86-64 machine by an earlier development
build of this change (the manifests say 0.11.2); per graph, `embed` and the int8, int4 and fp16 `llm`
are byte for byte the Mac's conversion below, the other graphs differ in their bytes.

### Task success in LIBERO

LeRobot's LIBERO protocol on the suite the split's tasks come from, `libero_spatial`: 10 tasks ×
10 episodes, 100 per side, from LIBERO's initial states with a hard reset, batch 1, episode *i*
of each task seeded `0 + i`, each episode's noise drawn from a generator seeded by its suite, task
and seed, the same on both sides; the cameras rendered at 256 × 256 as the checkpoint's
`config.json` declares them, LIBERO's wrist camera mapped onto the policy's `wrist_image`.
Episodes are paired by task, episode and seed, and the difference is the paired (McNemar) one
with its 95 % interval. Both sides ran on one 64-vCPU x86-64 host with 512 GB (2026-12-13,
litetune from a development build of this change): the reference is the float policy in
torch on the CPU in float32 (bfloat16 autocast, AMP and TF32 off), in ten processes of six
threads, run once and reused from litetune's reference cache by the other three recipes; the
candidates chain their four graphs through ai-edge-litert's CompiledModel on the CPU accelerator
alone, in ten processes of six threads. Both sides rendered with OSMesa (llvmpipe).

| candidate | task success | cost against the reference |
|---|---|---|
| Float reference, torch on the CPU | 0.93 ±0.0500 | |
| fp32 | 0.94 ±0.0465 | −0.0100 ±0.0438 *(unresolved, 5 of 100 episodes discordant)* |
| fp16 (`weight_only_wf16_fc_afp32`) | 0.94 ±0.0465 | −0.0100 ±0.0438 *(unresolved, 5)* |
| int8 (`dynamic_wi8_flat16_afp32`) | 0.94 ±0.0465 | −0.0100 ±0.0588 *(unresolved, 9)* |
| int4 (`dynamic_wi4b32_fb8_emb8_afp32`) | 0.94 ±0.0465 | −0.0100 ±0.0519 *(unresolved, 7)* |

No recipe has a conversion cost this protocol resolves; with 100 episodes a side, the interval
is about ±0.05. The four candidates succeeded in the same number of episodes, not in the same
episodes: fp16 differs from fp32 on 4, int8 and int4 on 6. The reference ran to the step limit in
7 % of its episodes, every candidate in 6 %. `verify` said `passed` for all four: no
`--max-conversion-cost` was set. The reference side took 1,148 s on this host.

The same fp32, int8 and int4 candidates against a float reference on CUDA, one NVIDIA A100 40 GB
in two processes of six threads (2026-12-13, litetune from the earlier development build of this
change that converted them, the candidates on a 32-vCPU host): every candidate episode came out the same as above, and the reference succeeded in 0.95
±0.0427 of its episodes, 4 of 100 episodes differing from the CPU reference's. Against it each of
the three cost +0.0100, unresolved (7 discordant). The fp16 candidate did not run there: its
side stopped when one of its eight child processes was killed (exit −9, SIGKILL) while loading
the policy, before any episode. litetune planned the eight on that 256 GB host from its
per-child memory estimate (the float32 policy and the fp16 graphs); no kernel log was collected,
so what killed the process is not shown.

### The graphs, offline

Offline `verify` of each recipe in the same runs, on the first 2 held-out episodes (18 action
chunks, the same frames and noise on both sides), LiteRT on the CPU in one process of 64 threads,
mean / max |Δ| of the actions, and one call's vision + llm + head:

| recipe | normalised | robot units | one call, vision + llm + head |
|---|---|---|---|
| fp32 | 1.5e-6 / 4.8e-4 | 7.6e-7 / 5.2e-5 | 0.37 + 0.38 + 0.55 s |
| fp16 | 3.1e-5 / 3.0e-3 | 1.6e-5 / 3.3e-4 | 0.38 + 0.37 + 0.55 s |
| int8 | 9.1e-3 / 0.374 | 5.1e-3 / 0.129 | 0.31 + 0.20 + 0.62 s |
| int4 | 0.032 / 2.0 | 0.023 / 2.0 | 0.33 + 0.22 + 0.40 s |

A robot-units max of 2.0 is LIBERO's gripper action flipping sign on a step. Offline |Δ| has
no threshold.

At conversion, on an Apple M5 Pro (LiteRT on one CPU thread), each graph against LeRobot's own
module on four seeded observations, and the four chained against `predict_action_chunk` with
the same noise (mean |action| 0.208, normalised), max / mean |Δ|:

| recipe | files | embed | vision | llm | head | chained |
|---|---|---|---|---|---|---|
| fp32 | 10.67 GB | 0 / 0 | 3.0e-4 / 2.0e-6 | 7.8e-3 / 8.1e-6 | 5.3e-6 / 7.4e-8 | 8.8e-5 / 9.1e-7 |
| fp16 | 5.97 GB | 0 / 0 | 5.4e-4 / 2.0e-6 | 5.8e-4 / 8.2e-6 | 2.6e-3 / 2.2e-5 | 2.5e-3 / 4.5e-5 |
| int8 | 3.17 GB | 5.4e-4 / 1.9e-4 | 3.26 / 0.024 | 170 / 0.31 | 0.28 / 1.9e-3 | 1.36 / 0.019 |
| int4 | 1.66 GB | 5.4e-4 / 1.9e-4 | 8.62 / 0.12 | 821 / 0.83 | 1.41 / 0.014 | 1.74 / 0.035 |

The llm graph's large maxima are on a hidden state whose mean magnitude is 2.35, not on
actions. `int4` writes one vision weight int8 channelwise: it has blocks whose largest |w| is
down to 1.9e-12, whose int4 scale is 0 in float16, which XNNPACK refuses.

### The same graphs on a Mac: CPU and Metal GPU

`nvidia/gr00t17-lerobot-libero_spatial-640`'s four recipes converted again on 2026-12-12 with this
release's code on an Apple M5 Pro
(fp32 10,674,451,599 bytes, fp16 5,970,384,347, int8 3,165,032,011, int4 1,659,668,059; the
int8 and int4 `llm` and `embed` graphs have the sha256 of the files the closed loop above ran),
then offline `verify` of each on the CPU (LiteRT on one thread, this CPU having SME2) and on the
Metal GPU (float32), the first 2 held-out episodes and 18 chunks, against the float policy in
torch on the CPU, mean / max |Δ| in normalised units, and one call's vision + llm + head:

| recipe | CPU | Metal GPU | CPU call | GPU call |
|---|---|---|---|---|
| fp32 | 7.3e-7 / 8.2e-5 | 1.5e-6 / 1.5e-4, fully accelerated | 0.36 + 0.38 + 0.56 s | 0.09 + 0.10 + 0.26 s |
| fp16 | 3.9e-5 / 5.9e-3 | 3.8e-5 / 5.4e-3, fully accelerated | 0.30 + 0.28 + 0.35 s | 0.09 + 0.11 + 0.26 s |
| int8 | 0.013 / 1.86 | 0.0083 / 1.87, fully accelerated | 0.25 + 0.19 + 0.26 s | 0.08 + 0.07 + 0.19 s |
| int4 | 0.028 / 1.99 | 0.026 / 2.00, fully accelerated | 1.30 + 1.53 + 1.67 s | 0.08 + 0.08 + 0.17 s |

On the GPU every graph without a float embedding table runs with constant tensor sharing:
`vision`, `llm` and `head` in every recipe, `embed` in int8 and int4. That is what makes int4
run there. Without sharing, int4's `vision`, `llm` and `head` stopped the process while the
Metal delegate built them (SIGSEGV, and once a compile that spun for ten minutes); under Guard
Malloc the `vision` graph stops on a write past an allocation in the delegate's int4 weight
rearrangement (`RearrangeWeightsInt8AsUint4`, from `FullyConnectedInt4`), the heap overflow the
SmolVLA int4 file hit, and with sharing it compiles clean and fully accelerated. With sharing,
fp32 and fp16's `vision`, `llm` and `head` give the same outputs as without it, on seeded random
inputs; a float32 `embed` stops the process with it, so it runs without. Closed-loop task
success has not been measured on the GPU.

### GR00T N1.7 as ONNX

The same checkpoint converted by `convert onnx` into five graphs per recipe (embed, vision, llm,
head_prefix once per observation, head_step once per denoising step, the host running the four
Euler steps), on 2026-12-17 on a 64-vCPU x86-64 host with 512 GB, by a development build of 0.12.3; the whole
command took 659 s for the four recipes (float export 115 s). Each graph in ONNX Runtime 1.32.0
on the CPU execution provider (64 threads) against what it replaces on four seeded observations,
and the five chained against LeRobot's `predict_action_chunk` with the same noise, max / mean |Δ|
(`head_prefix` and `head_step` against their torch modules, the head with the host's loop against
LeRobot's `get_action`; the chained numbers over the normalised chunk, mean |action| 0.208):

| recipe | files | vision | llm | head_step | head | chained | chained cosine |
|---|---|---|---|---|---|---|---|
| fp32 | 11.31 GB | 2.1e-4 / 1.0e-6 | 2.9e-3 / 3.5e-6 | 2.5e-5 / 8.5e-8 | 6.4e-6 / 5.7e-8 | 3.9e-5 / 5.1e-7 | 1.0000000 |
| fp16 | 5.66 GB | 4.3e-4 / 1.2e-6 | 3.9e-3 / 3.6e-6 | 2.0e-3 / 2.3e-5 | 3.1e-3 / 2.3e-5 | 3.1e-3 / 5.3e-5 | 0.9999998 |
| int8 | 3.15 GB | 1.41 / 9.4e-3 | 8.56 / 0.082 | 0.043 / 8.1e-4 | 0.094 / 8.4e-4 | 0.664 / 6.4e-3 | 0.995 |
| int4 | 1.89 GB | 6.29 / 0.105 | 178 / 0.744 | 0.85 / 0.014 | 0.59 / 0.013 | 1.63 / 0.037 | 0.950 |

`int8` and `int4` here are weight-only `MatMulNBits` (8 and 4 bits, blocks of 32, `accuracy_level`
unset, so activations float32), converted again on the same host by a later build. The first build's `int8` was
`quantize_dynamic`, which quantizes the activations at run time: vision 9.67 / 0.128, llm 189 /
1.18, chained 1.91 / 0.043, cosine 0.934. Counted in the written graphs, both builds quantized every
weight-reading MatMul (vision 105, llm 112, head_prefix 58, head_step 166 and its 35 Gemms); the
export reads none through a Transpose, so the activations, not skipped weights, carried that
error. `embed` is exact in fp32 and within 3.0e-8 in fp16, 1.2e-3 with its 8-bit table. In robot
units the fp32 chain moved the actions by at most 1.9e-6. The weight-only int8 chain is closer to
the float policy than the LiteRT int8 graphs are (chained 1.36 / 0.019 above); int4 is about as
far as LiteRT's int4 (1.74 / 0.035), its error in the vision tower and the language model. Per
call on the CPU (median, 64 threads): fp32 vision 0.39 s, llm 0.32 s, head_prefix 0.18 s,
head_step 0.10 s a step; weight-only int8 vision 0.77 s, llm 0.56 s, head_prefix 1.16 s, head_step
1.17 s a step, slower than fp32 on this CPU.

litetune now writes `int8` at `accuracy_level` 4, which lets ONNX Runtime quantize each
`MatMulNBits`' float32 input to int8 to compute it. Converted that way by 0.12.3's code with only
the level changed, and timed graph by graph on an x86 CPU at 4 threads, one observation (vision,
llm, head_prefix, four head_step calls) took 3.10 s against fp32's 2.95 s and the unset level's
10.17 s. In LIBERO, as below, it succeeded in 0.94, as the unset level did; neither cost
resolves. `int4` at level 4 was neither faster nor closer, so it stays unset. The `int8`
rows of the tables in this section are the unset level's file, 0.12.3's.

The four folders were then measured by `verify --scorer action --limit 2 --backend cpu` on the
same host, with the protocol of *Task success in LIBERO* above (libero_spatial, 100 episodes a
side, the float reference in torch on the CPU in float32, run by fp32's verify and reused from the
cache by the other three, ten processes of six threads a side, OSMesa), the candidates' five graphs
in ONNX Runtime's CPU execution provider. Offline, the first 2 held-out episodes (18 chunks),
mean / max |Δ| normalised:

| candidate | task success | cost against the reference | offline |
|---|---|---|---|
| Float reference, torch on the CPU | 0.93 ±0.0500 | | |
| fp32 | 0.96 ±0.0384 | −0.0300 ±0.0438 *(unresolved, 5 of 100 episodes discordant)* | 8.2e-7 / 2.8e-4 |
| fp16 | 0.92 ±0.0532 | +0.0100 ±0.0438 *(unresolved, 5)* | 3.1e-5 / 2.6e-3 |
| int8 | 0.94 ±0.0465 | −0.0100 ±0.0438 *(unresolved, 5)* | 6.6e-3 / 1.87 |
| int4 | 0.93 ±0.0500 | 0.0000 ±0.0620 *(unresolved, 10)* | 0.024 / 2.03 |

The reference succeeded in 0.93 of its episodes, as the LiteRT run's CPU reference did; int8 and
int4 reused it from the cache. No recipe has a cost this protocol resolves. The first build's
`quantize_dynamic` int8 succeeded in 0.87 (+0.0600 ±0.0679, unresolved, 12 discordant), and its
int4 in 0.94 (−0.0100 ±0.0588, 9). `verify` said `passed` for every candidate: no
`--max-conversion-cost` was set. The fp32 verify, the reference included, took 2,491 s; fp16
1,320 s; the weight-only int8 2,250 s and int4 1,080 s.

### A GR00T N1.7 tuned by litetune

`litetune tune --method lora` (litetune 0.12.2) from the same checkpoint on the same split, one
NVIDIA A100 40 GB, litetune's defaults otherwise: 10,000 steps at batch 32, LoRA r 64 / α 64 on
the attention projections of the DiT and the VL self-attention (30.4M trainable parameters of
3.17B), 19.4 GB of GPU memory by LeRobot's count, 6,661 s of training. With the LoRA learning rate
of that release, 1e-3, the loss rose from 0.013 at step 200 to 1.24 by step 800 and was nan from
about step 2,200, and every adapter tensor was non-finite; `tune` stopped at its merge check and
wrote no policy. At `--learning-rate 1e-4` (GrootConfig's rate, which 0.12.3 made GR00T's LoRA default) the
loss ended at 0.009 and the merge changed 144 of the policy's 1,031 tensors. The checkpoint was
already trained on every episode of this data, so this measures that the path runs, not what
tuning adds.

The tuned policy converted by `convert litertlm` (fp32 and int8, chained against
`predict_action_chunk` max / mean |Δ| 7.3e-5 / 1.4e-6 and 1.43 / 0.019) and measured as above, on a
64-vCPU x86-64 host with 512 GB, against the tuned float policy on the CPU:

| candidate | task success | cost against the reference | offline, normalised |
|---|---|---|---|
| Tuned float reference, torch on the CPU | 0.92 ±0.0532 | | |
| fp32 | 0.94 ±0.0465 | −0.0200 ±0.0392 *(unresolved, 4 of 100 episodes discordant)* | 5.8e-7 / 4.4e-6 |
| int8 (`dynamic_wi8_flat16_afp32`) | 0.94 ±0.0465 | −0.0200 ±0.0300 *(unresolved, 2)* | 8.1e-3 / 0.128 |

The tuned float policy succeeded in 0.92 of its episodes, the untuned one in 0.93 under the same
protocol above: the tune left task success where it was, within the interval.

### Limitations carried by these numbers

- One policy, one suite, 100 episodes a side, one seed per episode; LIBERO's own task set, not
  held-out episodes of the training data.
- Both sides ran on the CPU, the reference in torch and the candidates in LiteRT, so each cost
  holds the two runtimes' arithmetic as well as the conversion; on CUDA the same reference
  succeeded in 0.02 more of its episodes. A paired episode diverges after the first differing
  action, so the pairing is on the start state, not on the trajectory.
- The reference ran once and was reused for the other recipes.
- The closed loop ran its candidates on a CPU only; the Metal GPU was measured offline, and no
  NPU has run a GR00T graph.

### An earlier run

On 2026-12-11 an earlier build (the manifests say 0.11.1) drew the noise once per process rather
than per episode and compared the CPU candidates with a reference on an A100: reference 0.93,
fp32 0.95, int8 0.97, int4 0.91, no cost resolved.

## A robot policy: π0.5 in LIBERO

`lerobot/pi05_libero_finetuned_v044` at `7152f13e` (`model.safetensors` sha256 `877b3ec1…`),
LeRobot's π0.5 fine-tuned on LIBERO, converted in all four recipes on an Apple M5 Pro Mac from
2026-12-24 (each section gives its folders' dates), its LiteRT and ONNX int8 also on Linux x86-64
for LIBERO's closed loop on 2026-12-25.
Environment `vla-pi05` (lerobot 0.7.1, torch 2.14.1, transformers 5.22.2, litert-torch 0.11.1,
ai-edge-litert 2.4.1, ONNX Runtime 1.32.0), the tokenizer `google/paligemma-3b-pt-224` at
`35e4f464`.

### Task success in LIBERO

LeRobot's LIBERO protocol on `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`:
40 tasks × 10 episodes, 400 per side, hard reset, episode *i* of each task seeded `0 + i`, the
same noise on both sides, 10 of each chunk's 50 actions run, cameras at 256 × 256; episodes
paired by task and seed, the difference McNemar's with its 95 % interval. The reference is the
float policy in torch on the CPU in float32 (AMP and TF32 off); the candidates ran on the CPU,
LiteRT int8 `dynamic_wi8_flat16_afp32` and ONNX int8 `matmul_nbits_int8_b32`, the folders converted
on Linux on 2026-12-25 at litetune `868f2753`.

| | task success | libero_spatial | libero_object | libero_goal | libero_10 | cost against the reference |
|---|---|---|---|---|---|---|
| Float reference, torch on the CPU | 0.9600 ±0.0192 | 0.97 | 0.99 | 0.96 | 0.92 | |
| LiteRT int8 | 0.9725 ±0.0160 | 0.98 | 0.98 | 0.98 | 0.95 | −0.0125 ±0.0177 *(unresolved, 13 of 400 episodes discordant)* |
| ONNX int8 | 0.9650 ±0.0180 | 0.96 | 1.00 | 0.96 | 0.94 | −0.0050 ±0.0170 *(unresolved, 12)* |

Both int8 conversion costs are inside the interval; `verify` passed.

### What convert measured

`convert` compares each graph with what LeRobot computed on the same four seeded observations
(the ONNX step at every Euler step of the torch loop) and chains the four against
`predict_action_chunk` with the same noise. max / mean |Δ|, each graph's reference mean |output|
in brackets; the chained rows over the normalised chunk (mean |action| 0.413), then in robot
units (mean 0.208). LiteRT and ONNX fp16 and int4 converted on 2026-12-24, ONNX fp32 and int8 on
2026-12-29 in one run; LiteRT's folders converted again on 2026-12-27 are in *π0.5 on a Mac*:

| graph | LiteRT fp32 | LiteRT int8 | ONNX fp32 | ONNX int8 |
|---|---|---|---|---|
| embed (6.71) | 0 / 0 | 2.07 / 0.153 | 0 / 0 | 1.95 / 0.058 |
| vision (1.66) | 4.7e-4 / 2.4e-6 | 8.37 / 0.079 | 3.5e-4 / 2.6e-6 | 1.71 / 0.017 |
| prefix (1.21) | 5.3e-4 / 2.7e-6 | 16.95 / 0.090 | 6.1e-4 / 2.8e-6 | 3.78 / 0.026 |
| head; ONNX: the step with the host's loop (0.165) | 1.4e-6 / 1.1e-7 | 0.065 / 1.7e-3 | 4.3e-6 / 1.1e-7 | 0.028 / 1.5e-3 |
| chained, normalised | 2.5e-5 / 9.8e-7 | 1.01 / 0.079 | 3.1e-5 / 1.2e-6 | 0.155 / 0.013 |
| chained, robot units | 9.5e-6 / 3.1e-7 | 0.281 / 0.020 | 1.2e-5 / 3.6e-7 | 0.058 / 3.4e-3 |
| `convert` wall time | 390 s | 294 s | 1,159 s, with int8 | with fp32 |
| peak RSS of the export | 35.37 GB | 34.72 GB | 21.17 GB, with int8 | with fp32 |
| files | 15.23 GB | 3.98 GB | 12.98 GB | 3.59 GB |

| graph | LiteRT fp16 | LiteRT int4 | ONNX fp16 | ONNX int4 |
|---|---|---|---|---|
| embed (6.71) | 0 / 0 | 2.07 / 0.153 | 1.4e-6 / 9.1e-12 | 1.95 / 0.058 |
| vision (1.66) | 0.025 / 2.8e-4 | 18.7 / 0.249 | 4.7e-4 / 2.6e-6 | 15.6 / 0.145 |
| prefix (1.21) | 5.9e-4 / 2.7e-6 | 38.1 / 0.262 | 7.0e-4 / 2.8e-6 | 34.5 / 0.226 |
| head; ONNX: the step with the host's loop (0.165) | 3.0e-4 / 3.3e-5 | 0.282 / 0.015 | 4.0e-4 / 3.2e-5 | 0.506 / 0.015 |
| chained, normalised | 1.6e-3 / 1.1e-4 | 2.58 / 0.197 | 4.2e-4 / 3.7e-5 | 2.42 / 0.145 |
| chained, robot units | 4.7e-4 / 3.1e-5 | 1.96 / 0.089 | 1.4e-4 / 1.3e-5 | 1.96 / 0.039 |
| `convert` wall time | 415 s | 668 s | 454 s | 506 s |
| peak RSS of the export | 34.74 GB | 34.77 GB | 39.06 GB | 46.53 GB |
| files | 8.67 GB | 2.46 GB | 6.49 GB | 2.23 GB |

Both int4 builds are rounded to nearest and move the chain by 35% (ONNX) and 48%
(LiteRT) of the mean |action|, against 3.2% and 19% at int8.

### The fp32 gate

fp32 passes its convert when the chain is within 1e-3 of the mean |action| and, for ONNX, its
cosine with the policy is at least 0.9999. Two changes to the action expert's step, each built
from a copy of the source and converted at fp32:

| change | LiteRT fp32 chain, mean / max | ONNX fp32 chain, mean / max, cosine | both |
|---|---|---|---|
| the prefix mask inverted: the expert reads the prompt's padding and none of the prefix | 0.440 / 3.02 (1.07 of the mean) | 0.440 / 3.02, 0.042 | caught |
| the action tokens masked from each other | 0.355 / 2.88 (0.86 of the mean) | 0.355 / 2.88, 0.186 | caught |

The gate catches both.

### Offline verify

`verify --scorer action` on the first 2 held-out episodes of `prepare --data lerobot/libero --seed
0` (one task, a 54-token prompt), one chunk every 50 frames, against the float policy in torch on
the CPU in float32 with the same noise. The checkpoint was trained on `HuggingFaceVLA/libero`.
mean / max |Δ|:

| candidate | chunks | normalised | robot units | verify wall, peak RSS of its largest process |
|---|---|---|---|---|
| LiteRT fp32 | 10 | 3.2e-7 / 3.9e-6 | 8.2e-8 / 1.3e-6 | 958 s, 35.11 GB |
| LiteRT int8 | 10 | 0.0118 / 0.127 | 2.6e-3 / 0.029 | 128 s, 27.92 GB |
| ONNX fp32 | 10 | 3.1e-7 / 3.6e-6 | 8.3e-8 / 1.2e-6 | 284 s, 25.71 GB |
| ONNX int8 | 10 | 3.8e-3 / 0.028 | 1.3e-3 / 0.021 | 323 s, 25.71 GB |

Offline `verify` reports |Δ|.

### π0.5 on a Mac: CPU, Metal GPU and WebGPU

`lerobot/pi05_libero_finetuned_v044`'s four recipes, offline `verify` on an Apple M5 Pro Mac on the protocol of *Offline verify*:
LiteRT through CompiledModel on the CPU and on the Metal GPU alone with float32 activations,
converted on 2026-12-27, int4 the folder converted again that day with a rank-2 input for the
quantized fully connected ops (LiteRT#12496) and verified on 2026-12-28; ONNX through ONNX Runtime 1.32.0's CPU provider and
onnxruntime-ep-webgpu 0.6.0's WebGPU provider, fp16 and int4 converted on 2026-12-26, fp32 and
int8 on 2026-12-29. Every LiteRT graph was fully accelerated on the Metal GPU and WebGPU's profile put every
operator on the GPU. mean / max |Δ|, normalised, and the size of `head.tflite`:

| recipe | LiteRT, CPU | LiteRT, Metal GPU | ONNX, CPU | ONNX, WebGPU | `head.tflite` |
|---|---|---|---|---|---|
| fp32 | 2.9e-7 / 3.6e-6 | 2.7e-7 / 2.9e-6 | 3.1e-7 / 3.6e-6 | 3.0e-7 / 3.8e-6 | 1.25 GB |
| fp16 | 3.8e-5 / 3.2e-4 | 3.8e-5 / 3.2e-4 | 3.4e-5 / 3.6e-4 | 3.4e-5 / 3.6e-4 | 0.63 GB |
| int8 | 0.0118 / 0.128 | 4.5e-3 / 0.087 | 3.8e-3 / 0.028 | 1.6e-3 / 0.016 | 0.32 GB |
| int4 | 0.0366 / 0.424 | 0.0345 / 0.510 | 0.0284 / 0.544 | 0.0284 / 0.544 | 0.18 GB |

On the GPU each recipe moves the actions about as much as on the CPU, int8 less.

### π0.5 on Linux: ONNX Runtime's CUDA provider

`lerobot/pi05_libero_finetuned_v044`'s four ONNX recipes converted on 2026-12-27 at litetune `cb2b3812`, offline `verify
--backend gpu` of each on one NVIDIA L4 on the protocol above, through onnxruntime-gpu 1.32.0's
CUDAExecutionProvider with `use_tf32` `0`; its profile put every operator on that provider.
mean / max |Δ|, normalised, and per call, median, `vision`, `prefix` and one `step`:

| recipe | normalised | vision, prefix, step |
|---|---|---|
| fp32 | 1.7e-7 / 1.9e-6 | 0.027, 0.433, 0.028 s |
| fp16 | 3.4e-5 / 3.6e-4 | 0.027, 0.433, 0.028 s |
| int8 | 1.6e-3 / 0.016 | 0.034, 0.540, 0.026 s |
| int4 | 0.0283 / 0.530 | 0.040, 0.558, 0.032 s |

Each recipe moves the actions as little as in the Mac's ONNX columns.

### π0.5 on Linux: LiteRT's GPU accelerator

`lerobot/pi05_libero_finetuned_v044`'s four LiteRT recipes of *π0.5 on a Mac*, int4 converted
again on 2026-12-27 at litetune `f5b86b57` with a rank-2 input for the quantized fully connected ops (LiteRT#12496), offline
`verify --backend gpu` of each on one NVIDIA L4 on a 64 GB machine (WebGPU over Vulkan,
ai-edge-litert 2.4.1) on
2026-12-28, on the protocol of *Offline verify*: constant tensor sharing off, every reference
computed and the policy freed before the graphs compile, one graph at a time. Every graph was
fully accelerated. mean / max |Δ|, normalised, per call, median, and the peak RSS of verify's
largest process:

| recipe | normalised | vision, prefix, head | peak RSS |
|---|---|---|---|
| fp32 | 4.3e-7 / 7.9e-6 | 0.039, 0.614, 0.254 s | 40.5 GB |
| fp16 | 3.8e-5 / 3.1e-4 | 0.039, 0.614, 0.253 s | 39.9 GB |
| int8 | 4.6e-3 / 0.085 | 0.041, 0.669, 0.258 s | 30.2 GB |
| int4 | 0.0346 / 0.525 | 0.042, 0.639, 0.266 s | 26.2 GB |

Each recipe moves the actions about as much as on the Mac's Metal GPU. Without sharing each graph
compiles its own weights; each compiled alone on a machine of the same kind on 2026-12-27 peaked
at (GB, GNU time's maximum resident set size; int4's embed is int8's file):

| recipe | embed | vision | prefix | head | the four |
|---|---|---|---|---|---|
| fp32 | 10.68 | 6.95 | 30.32 | 39.18 | 87.13 |
| int8 | 2.79 | 4.93 | 19.11 | 28.87 | 55.70 |
| int4 | 2.79 | 2.51 | 5.84 | 8.05 | 19.18 |

### The LoRA plan

`tune --method lora` of this checkpoint on the same split, as `lerobot-train` builds it:

| steps, batch | learning rate | rank, alpha | parameters trained |
|---|---|---|---|
| 30,000 at 64 (7.9 epochs of 243,079 frames) | 2.5e-5, 1,000 warmup, cosine to 2.5e-6 over the run | 16, 8, LeRobot's π0.5 targets | 1,352,704 of 4,144,757,520 in 80 tensors |

The run below trained the same set.

### A π0.5 tuned by litetune from `lerobot/pi05_libero_finetuned_v044`

`tune --method lora --batch-size 16 --epochs 0.026329` (401 steps, against the default 30,000 at
batch 64) on one NVIDIA A100-SXM4-40GB, 2026-12-25, with torch.compile off. Its adapter merged
into the policy in float32 by `tune`'s merge (40 of 40 adapted tensors changed, none lost; the
policy's `model.safetensors` 7.56 GB), then converted at int8 and verified offline against the
tuned policy on the protocol above, on an Apple M5 Pro Mac on 2026-12-29.

| | |
|---|---|
| LeRobot's loss at step 200, 400 | 0.052, 0.045 |
| training | 401 steps in 13 min 49 s, `tune` 993 s |
| GPU memory, LeRobot's mem_gb | 14.08 |

| | LiteRT int8 | ONNX int8 |
|---|---|---|
| chained at convert, normalised, max / mean (mean \|action\| 0.404) | 1.00 / 0.0762 | 0.139 / 0.0115, cosine 0.999310 |
| offline verify, normalised, mean / max | 0.0117 / 0.118 | 0.0039 / 0.032 |
| error against the recorded actions, robot units: tuned policy / candidate | 0.0163 / 0.0166 | 0.0163 / 0.0164 |

The loss moved, and the tuned policy's int8 files match it offline as the table shows.
