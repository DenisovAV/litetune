# Limitations

## Known to be broken

- **FunctionGemma does not always stop on the device.** 8 of 640 responses ran to
  the token limit — two carried 350 and 351 identical calls — and 13.4% carried
  more than one call, against 5% on the host's CPU. The bundle names
  `<end_of_turn>` and `<start_function_response>` as stop tokens, so whatever
  stops the float path is not stopping this one. Not diagnosed.
- **Peak memory is not bounded.** A training run on 8,693 examples was
  OOM-killed at 32 GiB more than once. The one preflight check is for a base held in
  4 bits, whose merge needs the whole base in memory; a death with no Python traceback
  is probably this. Converting a large base takes far more than its file: Gemma 4 31B
  held 368 GiB in `convert litertlm` and 175 GiB in `verify`.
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
  On the next one (QAIRT 2.50, a LiteRT-LM 0.18 runtime),
  exported with litert-torch-nightly 0.10.0.dev20260926, a Gemma 3 270M bundle at
  `cache_length` 1024 kept two-chunk prompts on an SM8750 phone, and five-chunk prompts
  once it was calibrated on prompts that long ([MEASUREMENTS.md](../MEASUREMENTS.md#llms-on-a-qualcomm-npu)).
  The prompt lengths have not been measured again on the toolchain `convert litertlm --npu`
  uses now (QAIRT 2.53, a LiteRT-LM 0.21.0 runtime).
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
  `convert litertlm --npu` now compiles a phone's file on QAIRT 2.53.0.261127, the release of
  the QNN runtime 2.53.0 flutter_edge_ai's app ships, and a SmolVLA file for QCS8275 on
  QAIRT 2.52, the runtime that board then needs ([NPU targets](formats.md#npu-targets)).
- **An Intel NPU keeps only the first prefill chunk, and not for the Qualcomm
  reason.** The `dynamic_wi8_afp32` graph of the same export (the OpenVINO
  compiler rejects the static-int8 stage that follows it), compiled for Lunar
  Lake with `ai-edge-litert-sdk-intel` 2.2.0 and run on a Core Ultra 7 258V
  through the LiteRT-LM C API, answers single-chunk prompts 20/20 and loses
  every multi-chunk prompt regardless of `cache_length` — byte-identical
  output at 896 and 1024. So the mask-size rule is Qualcomm's alone; Intel's
  cause is not found. As of 2026-09-08 there was no Google Gemma 3 Intel
  bundle to compare against.
- **Gemma 4 cannot be built for an NPU with the public exporter.** On
  transformers 5.16.1, then litetune's pin (≥ 5.14 removes `global_head_dim`), the
  split-cache NPU export in litert-torch-nightly 0.10.0.dev20260826 failed
  before the graph, and a bundle built on transformers 5.13.1 loaded on the
  Snapdragon 8 Elite and returned garbage: Google's published Qualcomm Gemma 4
  bundle carries a per-layer-embedder layout the public exporter does not
  produce, and the runtime's NPU path expects that layout. `convert litertlm --npu`
  refuses Gemma 4 E2B and E4B for that reason. The regular
  CPU/GPU export of Gemma 4 completes, and a CPU one has a
  conversion-cost figure — see [MEASUREMENTS.md](../MEASUREMENTS.md).
- **Qwen 3.5 cannot be built for an NPU with the public exporter.** litert-torch
  0.11.1's split-cache export raises `AttributeError: 'LiteRTLMSplitCacheLayer'
  object has no attribute 'conv_states'`, so `convert litertlm --npu` refuses
  Qwen 3.5.

## Limits on the numbers

- **Some of them are litert-lm 0.16.1's.** The four banking77 eight-bit pairs,
  the four-bit recipes on the same four checkpoints, the tuned Gemma 4 E2B's
  eight-bit pair and FunctionGemma's tool path were re-measured on 0.17.1,
  which 0.2.0 – 0.3.0 pin, and again on 0.18.0; among what was not are the
  headline FunctionGemma runs,
  the conversions of Gemma 4's base weights, the runs on untuned bases and the
  phone runs.
  [MEASUREMENTS.md](../MEASUREMENTS.md#which-runtime-a-number-was-taken-on) says
  which is which. The first results tables, FunctionGemma on
  `google/mobile-actions` and Gemma 3 270M and Qwen3-0.6B on banking77, are
  0.16.1 numbers, with their intervals, in
  [The headline numbers](../MEASUREMENTS.md#the-headline-numbers),
  [A second family](../MEASUREMENTS.md#a-second-family-and-the-second-scorer) and
  [A fourth family](../MEASUREMENTS.md#a-fourth-family-and-the-first-that-is-not-gemma).
- **Measured on twenty-five language models, all twenty-five fine-tuned here.**
  `google/functiongemma-270m-it` with the tool-call scorer, and
  `google/gemma-3-270m-it`, `google/gemma-3-1b-it`, `Qwen/Qwen3-0.6B`,
  `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B`, `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`,
  `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `openbmb/MiniCPM5-1B`,
  `ibm-granite/granite-4.1-3b`, `LiquidAI/LFM2.5-230M`, `LiquidAI/LFM2.5-350M`,
  `LiquidAI/LFM2-700M`, `LiquidAI/LFM2.5-2.6B`, `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`,
  `google/gemma-4-31B-it` (its conversion cost on 50 rows),
  `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `-E4B-BF16` with `exact-text`, and
  `LiquidAI/LFM2.5-VL-450M`, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` and
  `OpenGVLab/InternVL3-1B-hf` with `exact-text` on pictures, one dataset (beans), each with a
  conversion cost against its own float model, and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
  on video, one dataset (CLEVRER). The tool-call scorer through the runtime's tool path is
  measured on ten of them besides FunctionGemma, each on one task, `google/mobile-actions`:
  `google/gemma-4-E2B-it`, `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `-E4B-BF16`, `Qwen/Qwen3-0.6B`,
  `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `LiquidAI/LFM2.5-350M`,
  `LiquidAI/LFM2-700M` and `LiquidAI/LFM2.5-VL-450M` on text rows; the other checkpoints the tool path is recorded for were not run on it. All
  of them but Gemma 4 31B share a measured one's chat template byte for byte
  ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).
  As ONNX folders on the CPU, the tool path is measured on FunctionGemma, `Qwen/Qwen3-0.6B`,
  `Qwen/Qwen2.5-0.5B-Instruct`, `LiquidAI/LFM2.5-350M` and `LiquidAI/LFM2-700M`, FunctionGemma's
  also on WebGPU and CUDA
  ([MEASUREMENTS.md](../MEASUREMENTS.md#minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders)).
  Beside them, three robot policies, `lerobot/smolvla_libero`,
  `nvidia/gr00t17-lerobot-libero_spatial-640` and `lerobot/pi05_libero_finetuned_v044`, converted
  as published and measured by the tasks they complete in LIBERO ([SmolVLA](#smolvla),
  [GR00T N1.7](#gr00t-n17), [π0.5](#π05)); a SmolVLA tuned here was measured there too, and a
  π0.5 tuned here was verified offline. Beside those, three Whispers, `openai/whisper-tiny`, `-base`
  and `-small`, tuned on FLEURS Swahili and measured by word error rate ([Whisper](#whisper)).
  `json-schema`, structured output, is measured on
  `google/gemma-3-270m-it` and `Qwen/Qwen2.5-0.5B-Instruct` alone, on one dataset
  ([Structured output](../MEASUREMENTS.md#structured-output-json-by-a-schema)). On banking77 only FunctionGemma has a training gain:
  no other banking77 run has an untuned base figure to subtract — Gemma 3 270M's base
  was run and refused to score, the 1B's and Qwen2.5 0.5B's scored 0.0000 on
  both sides, Qwen3 0.6B's never reached the base step at all, the Qwen3 1.7B
  and Qwen2.5 1.5B runs did not score one, nor did the Qwen3.5, MiniCPM5,
  granite, LFM2 and LFM2.5 runs, and the tuned Gemma 4 and Nemotron 3.5 Bolt runs
  record no base figure either — and every one of those manifests
  records the gain as unavailable. On the runtime's tool path the untuned bases of
  Gemma 4 E2B, Nemotron 3.5 Bolt E2B, Qwen2.5-0.5B-Instruct and Qwen3.5-0.8B were scored
  in runs of their own, beside the fine-tunes, in MEASUREMENTS.md. `gemma-4-E2B-it` carries a second,
  earlier run as well: two conversions of its untouched base weights against
  the float reference, on prompts that list all 77 labels rather than the
  prompts the tuned runs use, so that figure is not comparable with the twenty-four
  above it. Every headline `.litertlm` candidate was evaluated on LiteRT-LM's CPU backend,
  and two Qwen3 artifacts also on a phone's CPU and GPU; every ONNX number is from
  onnxruntime-genai's CPU provider unless the ONNX section says otherwise. EmbeddingGemma 2 and
  bge-small-en-v1.5, embedding models, are measured in sections of their own.
  A Gemma 4 without its variant
  is still refused unless you supply the template override yourself.
- **The turn-terminator vocabulary is a static list.** `exact-text` and
  `json-schema` scoring and the liveness checks all trim against a fixed set of strings, recorded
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
  conversion cost. On the tuned exports this check has run on, all 600 banking77
  prompts matched (MEASUREMENTS.md, per family), and on the `gemma-3-270m-it` base export too; a rendering that adds
  an empty `<think></think>` is refused on every prompt, which is constructed
  in the tests rather than seen in a run. Reasoning is removed from both sides before scoring,
  through the last `[/thought]` or `</think>`, and counted per side at
  `measurements.<side>.reasoning_removed`, including generations that never
  closed it.
- **The candidate runs on CPU unless you pass `--backend gpu`, or `--backend npu`
  for a file `convert litertlm --npu` compiled (an ONNX folder takes its provider's
  backend: a `cpu-*` folder the CPU, a `cuda-*` or `webgpu-*` one `--backend gpu`, and
  bge-small-en-v1.5's `model.onnx` either); the reference resolves its own device, and your users run on a
  phone.** On one Snapdragon
  Galaxy S24 (`SC-51E`), the `dynamic_wi8_afp32` bundle on the device's CPU
  scored 0.8703 ±0.026 on the 640 held-out rows against 0.8906 for the host
  CPU run that produced it (run A in [MEASUREMENTS.md](../MEASUREMENTS.md); runs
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
- **The phone GPU number is 20 rows.** Same device, same bundle, GPU backend: 20/20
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
  tool or decision bundle (an embedding model's engine takes none), so a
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
  decision bundle and an embedding model's file. On Linux the kernel is not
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
  refuses. litetune's text, picture and tool-path GPU runs use a cache directory of their own, and its CPU runs one folder per `verify` under `LITETUNE_CACHE_DIR`, removed when the run ends. If you ran
  `verify --backend gpu` on Linux before installing `libegl1`, that refused run
  may have written `…_mldrift_weight_cache.bin` and
  `…_mldrift_program_cache.bin` beside the model; a later app or CLI run that
  opens the same file with its default cache can read them and give wrong text.
  Delete those `…mldrift…cache.bin` files. The measured llvmpipe-to-NVIDIA case
  is recorded in [MEASUREMENTS.md](../MEASUREMENTS.md#a-gpu-cache-built-on-a-software-adapter).
  A run nothing
  established is recorded as asked for, not measured; on other platforms a
  decision bundle and an embedding model's file are refused on the GPU. On a host
  without a usable GPU, a GPU engine has been measured to produce nothing, so
  a GPU split on the text path first runs one prompt within one prompt's
  budget and stops there if it gets no answer or names a software adapter.
  The tool path has no such
  check yet: there each decoding mode waits out its own budget, an hour on a GPU
  (on the CPU an hour and 30 seconds a prompt).
- **The tool-calling NPU number is 20 rows on one SoC, on a bundle built by hand.**
  `verify --backend npu` has since measured generation bundles of four families on
  600 rows each ([the NPU section](formats.md#measuring-it-on-the-phone-verify---backend-npu)).
  The tool-calling one: the same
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
  full table across prompt sets is in [MEASUREMENTS.md](../MEASUREMENTS.md).
- **Two prompt renderings of FunctionGemma's declarations are in the field** for the
  same model, and they disagree for every declaration with more than one property. Costly on a base
  checkpoint, near-free after fine-tuning; `contract.json` records which you
  used. See [MEASUREMENTS.md](../MEASUREMENTS.md).

## A LoRA on a 4-bit base

- **It scores lower where the base also fits in bfloat16**: 0.0233 on Qwen3-1.7B, on average
  over five seeds, more after int4. `tune` takes it only for a base that does not fit.
- **Measured on one task with short rows**, on Qwen3 1.7B and 8B and Gemma 4 31B, and on
  Qwen2.5-0.5B-Instruct on a Mac's GPU. Tool
  declarations, decisions and structured output on a 4-bit base have not been.
- **CUDA or a Mac's GPU, the merged delivery only**, through bitsandbytes 0.51.0, which
  publishes Linux and Windows wheels and a macOS 14 wheel for Apple silicon. Text rows on
  both, rows with a picture on CUDA only, rows with an audio clip on neither.
- **A mixture of experts held in one tensor is not shrunk**, so Gemma 4 26B-A4B is refused on a
  GPU its bfloat16 weights do not fit
  ([A LoRA on a 4-bit base](../MEASUREMENTS.md#a-lora-on-a-4-bit-base-qlora)).

## int4 by GPTQ

- **Measured on five tuned models, one task, one draw of calibration rows** each
  ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-by-gptq)), and on Qwen3.5-4B on 300 of the same
  held-out rows ([Qwen3.5-4B](../MEASUREMENTS.md#qwen35-4b-with-thinking-off)), and on LFM2.5-VL-450M,
  SmolVLM2-500M and InternVL3-1B on 300 held-out pictures each
  ([Three picture models](../MEASUREMENTS.md#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b)). The rows GPTQ calibrates on are
  the task's own training rows; a whole checkpoint calibrated on rows from elsewhere is not
  measured. LoRA bases, which are models litetune did not tune, were measured with four sources
  of rows (below).
- **Without calibration rows a base model calibrates on general text.** A checkpoint with no
  `tune` record beside it and no `--calibration-data` calibrates on wikitext-2 and C4 text
  ([int4 by GPTQ](formats.md#int4-by-gptq)). One whose recorded
  training split is not on the converting machine, or with fewer than 16 usable rows: the model
  writes up to 256 rows, as a LoRA base does. For LoRA bases that cost more than the tasks' own rows
  on seven of eight pairs (below). A Gemma 4 or Nemotron 3.5 Bolt checkpoint trained on pictures or audio clips
  calibrates on its rows with their pictures or clips
  ([MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-and-nemotron-35-bolt-tuned-on-pictures-and-audio-clips)), and an
  LFM2.5-VL, SmolVLM2 or InternVL3 checkpoint trained on pictures calibrates on its rows with
  their pictures ([notes](notes/vlm-pictures.md#int4-on-litert); measured on one checkpoint of each on
  300 held-out pictures), a SmolVLM2 checkpoint trained on videos on its rows with their
  frames, and never on rows it writes itself: with no rows with their pictures
  its int4 recipes export nothing, and with fewer than 16 they fail. Where GPTQ cannot
  apply (a model that does not load as a causal language model, an input width 32 does not
  divide, a readback the exporter refuses, no stack of decoder layers, rows the model could not
  write), the int4 recipes fail, and nothing rounded to nearest is exported in their place.
- **The GPTQ step takes time and memory the rounded export does not.** On a 64-vCPU
  machine with nothing else running it took from 236 s (gemma-3-270m-it) to 749 s
  (gemma-3-1b-it), at up to 17.7 GB of peak memory (20.8 GB for the whole convert), and
  2,310 s at 68.6 GB for a fine-tuned Gemma 4 E2B, whose int4 cost 0.0200 exact match
  against 0.0583 rounded to nearest
  ([MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b)). It has
  no time limit unless `--timeout-s` is given; a step that runs out of it, or does not finish
  for any other reason, exports nothing for the recipe and the run ends `could_not_check`
  (`failed` when another recipe failed), where it used to round to nearest. It runs on the CPU only.
- **A LoRA file on an int4 base still costs more than on int8.** GPTQ lowered the cost of the
  int4 base on most pairs measured, but on banking77 a file on it kept a resolved cost on
  gemma-3-270m-it, gemma-3-1b-it and LFM2.5-350M (0.03 to 0.14 exact match), where on the int8
  base no cost resolved; on gemma-3-1b-it emotion the rounded base scored above GPTQ's
  ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-bases-by-gptq)). A base calibrated on rows the
  model writes itself, the default, cost more than one calibrated on the union of the tasks'
  training splits on seven of eight pairs (resolved on one, LFM2.5-350M banking77, by 0.038)
  and the same on one; its GPTQ
  step takes longer (1,322 s and 20.0 GB on gemma-3-1b-it, against 561 s and 13.4 GB).
- **GPTQ covers the language model only.** It computes the fully connected weights of the
  decoder layers and the output projection. Encoders beside them, Gemma 4's vision and audio
  towers and the vision encoders and projectors of LFM2.5-VL, SmolVLM2 and InternVL3, keep the
  exporter's own quantization (int8 fully connected weights in Gemma 4 E2B's
  vision encoder), and the bundle check fails an int4 block-32 weight there. Where a
  checkpoint's config declares a constant the converter folds into some weights, Granite's
  `residual_multiplier` into o_proj and down_proj, those weights hold GPTQ's integers at
  scales that constant times GPTQ's, and the check counts them as `scaled`
  ([int4 by GPTQ](formats.md#int4-by-gptq)).
- **The NPU path is unchanged.** `--npu --recipe int4` is channelwise w4a16, built by the
  NPU exporter, and gets no GPTQ.
- **`int4-tuned` removed `int4`'s resolved accuracy cost on three checkpoints, and gained nothing
  where `int4` cost nothing.** On nine checkpoints, one task and one tuning run per checkpoint and
  format, eleven in all, it removed `int4`'s resolved cost on Gemma 4 E2B (as a `.litertlm`) and on
  gemma-3-270m-it and Qwen2.5-0.5B-Instruct (as ONNX folders). On LFM2.5-350M, measured by how
  often a file answers as the float model on emotion rows, as a `.litertlm` `int4-tuned` did so
  on 92.6% and `int4` on 93.5%, a difference of -0.9 points [-1.86, -0.10] on the same rows,
  though the tuning removed `int4`'s resolved cost on held-out text; as an ONNX CPU folder
  `int4-tuned` did so on 93.8% and `int4` on 90.3%, +3.5 points [+2.13, +5.07]
  ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-with-an-int8-table-and-head)).
  Where `int4` already cost nothing that resolves (Nemotron 3.5 Bolt E2B and E4B, Gemma 4 E4B, a
  Gemma 4 E2B tuned on pictures, Qwen2.5-0.5B-Instruct and Qwen3.5-0.8B as `.litertlm` files,
  Qwen3.5-0.8B as an ONNX folder) it gained nothing that resolves. On Qwen3.5-0.8B's
  `.litertlm` its own cost resolved, by 0.0200 on 300 rows, though on the same rows it did not
  separate from `int4`'s
  ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-language-models)). On an InternVL3-1B tuned
  on pictures `int4`'s cost resolved on the Mac's GPU, by 0.0333, and `int4-tuned`'s did not;
  each was compared with the float reference only, not with the other on the same rows. On
  an LFM2.5-VL-450M tuned on pictures neither resolved, as a `.litertlm` or as an ONNX folder
  ([Three picture models](../MEASUREMENTS.md#three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b)). An
  LFM2.5-VL-450M, SmolVLM2-500M or InternVL3-1B checkpoint trained on pictures is tuned on its
  rows with the picture, as GPTQ calibrates it ([the note](notes/vlm-pictures.md#int4-tuned)).
  It needs a GPU: it refuses a machine without CUDA or a Mac's GPU, before GPTQ runs. The
  tuning models the CPU's arithmetic (LiteRT-LM's XNNPACK, onnxruntime's CPU provider), and the
  files were verified there; the ONNX CUDA and WebGPU folders compute their inputs otherwise.
- **`int4` keeps its embedding table and output projection at int8.** From 0.12 to 0.13.3 the
  table was int4 too; on some pairs that table's cost against the float twin resolved where the
  int8 table's did not (Qwen2.5-0.5B-Instruct on banking77, +0.0233; gemma-3-1b-it on emotion,
  +0.0150) ([int4 embeddings](../MEASUREMENTS.md#int4-embeddings)). Files built then keep their
  int4 table until converted again. `--recipe dynamic_wi4b32_afp32` still builds that layout.
- **One table for the embedding and the head is opt-in.** `--no-externalize-embedder` stores a
  tied table once, which is smaller and measured the same on CPUs and a phone, but slowed prefill
  on an NVIDIA T4 through Vulkan to about a quarter; at int4 it cost exact match on most
  models measured, with a rounding that differs from the released one ([One table](../MEASUREMENTS.md#one-table-for-the-embedding-and-the-head)).

## Qwen 3.5 and Gemma 4

Qwen3.5's rule hands the exporter LiteRT-LM's Qwen 3.5 chat template, edited
so that it renders a single turn as the checkpoint's own does, needs a
`transformers` floor, and gives every prompt `verify` scores an Engine of its
own (google-ai-edge/LiteRT-LM#3165).
Gemma 4 exports once you name the variant
— `E2B`, `E4B` or `31B` — because the chat template override is per-variant; a bare
`gemma-4` is refused rather than guessed at, and the refusal names the flag
to pass if you want to choose the template yourself. It carries two numbers
the others do not: an earlier conversion cost measured on its untouched base
weights, which used prompts listing all 77 labels and so does not sit beside
the other twenty-four models' runs, and a comparison of two LoRA runs that differ only in
which projections they adapt — the seven litetune names against the two peft
would have chosen, which is 24 points apart. On a multimodal checkpoint
litetune keeps a LoRA run inside the text tower; `tune` says so in its own
output. A Gemma 4 checkpoint trained with tool declarations is converted with
LiteRT-LM's own Gemma 4 template rather than litert-community's, ships merged
rather than as a LoRA file, and its bundle carries a Hugging Face tokenizer
(Gemma 4's repository has no `tokenizer.model`), so LiteRT-LM 0.20.0 decoded
it without its tool-call grammar even where an app turned constrained decoding
on; from 0.21.0 the runtime builds a grammar for such a bundle
([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).

**Qwen 3.5's tool calls through the runtime** need LiteRT-LM 0.19.0 or later: its
bundle is typed `generic_model`, whose reader returns calls only from the
`tool_call_config` `convert litertlm` writes into the bundle's metadata, and an older
runtime does not read that field and hands every call back as text. The reader has no
grammar, so an app that turns constrained decoding on gets unconstrained decoding. A
value comes back as the text the model wrote, trimmed of whitespace at both ends,
where its property is declared `string`, and read as JSON otherwise. A checkpoint trained with tool declarations ships merged. The tool path is
recorded for Qwen3.5-0.8B and -4B, which were measured, -2B, whose chat template is the
0.8B's byte for byte, and -9B, -27B and -35B-A3B, whose template is the 4B's byte for byte;
the 4B's differs from the 0.8B's in one line and renders as it does with thinking off; the other sizes record no call format. The base Qwen3.5-0.8B's
block-32 int4 bundle, which LiteRT-LM 0.20.0's CPU refused, opens there once `convert
litertlm` gives the 448 blocks of its first layer that are stored with a scale of 0, every
code 0, a positive one ([int4 by GPTQ](formats.md#int4-by-gptq)).

**Qwen3.5-4B, -9B, -27B and -35B-A3B think by default**: with `enable_thinking` undefined
their chat template ends the prompt by opening a think block, where the 0.8B's and 2B's close
an empty one. litetune trains, converts and verifies them with thinking off, records that in
the checkpoint's `litetune.json`, and their bundles carry a template that closes the block
by default. An app that renders the prompt itself, llama.cpp's chat endpoint among them, has
to pass `enable_thinking: false`; with it unset, a model tuned here answers inside the open
block, and the reply comes back empty with the answer as reasoning.

## NVIDIA Nemotron 3.5 Bolt

Two rules claim `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `-E4B-BF16`, NVIDIA's
post-trains of Gemma 4 E2B and E4B, and give each the rules of its Gemma 4 variant: the same
export flags, the template override of that variant, the LoRA run kept inside the text tower,
and for E2B a base with attention slots. NVIDIA's other Bolt repositories (GGUF files, and a
DFlash draft model) match neither rule, nor does a repack named after either (GGUF, FP8, NVFP4,
AWQ and the like). The bundle carries a LiteRT-LM template of the Gemma 4 variant, not the
checkpoint's own chat template, which adds a `conversational_mode` switch that adds a system
instruction; no bundle template has it. Against Google's chat template for that variant, the
checkpoint's own also writes an assistant's text before its tool calls rather than after. A
checkpoint trained with `--declarations` takes the runtime's tool path, and its bundle carries
LiteRT-LM's Gemma 4 template edited to write that text before the calls too, and nothing between
a system message and the declarations, as Bolt's own template does
([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)); every other
bundle carries the litert-community template, which writes the text after. `verify`'s rendering
check compares the bundle's template with the checkpoint's own on your rows' prompts, a user turn
and the declarations, not the turns after a call; on the banking77 rows
and the tool-call rows measured they gave the same token ids for every prompt
([MEASUREMENTS.md](../MEASUREMENTS.md#nvidia-nemotron-35-bolt-e2b-and-e4b)). Bolt E2B and E4B
are trained on pictures and audio clips as the Gemma 4 sizes they were post-trained from are
([Pictures](models.md#pictures), [Audio clips](models.md#audio-clips)).

## LiquidAI LFM2 and LFM2.5

Three rules claim ten checkpoints by name, one rule per chat template they ship:
`lfm2.5` takes `LiquidAI/LFM2.5-230M`, `-350M`, `-1.2B-Instruct`, `-1.2B-Thinking`
and `-1.2B-JP`; `lfm2` takes `LiquidAI/LFM2-700M`, `LFM2-2.6B`, `LFM2-2.6B-Exp` and
`LFM2.5-1.2B-JP-202606`; `lfm2.5-2.6b` takes `LiquidAI/LFM2.5-2.6B`. LFM2.5-230M,
-350M, LFM2-700M and LFM2.5-2.6B are measured on banking77
([MEASUREMENTS.md](../MEASUREMENTS.md#liquidai-lfm25),
[More LiquidAI checkpoints](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b));
the other six were converted as published and not scored. A fourth rule, `lfm2.5-vl`, takes
`LiquidAI/LFM2.5-VL-450M`, on pictures and on text
([Pictures](models.md#lfm25-vl-450m-tuned-on-pictures)). Another LFM checkpoint (a
-Base build, LFM2-350M or -1.2B, another VL model, an Audio or embedding model, LFM3) matches no
rule.

LoRA runs adapt the eight linear projections Liquid AI's own recipe reaches
(`q_proj`, `k_proj`, `v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`), not the
seven names the other families are adapted under, which LFM2 mostly does not have;
the short convolutions themselves are not adapted. LoRA files on one base reach
less: LiteRT-LM names LoRA inputs for attention only, so a base gets slots on its
attention layers alone (6 of the 230M's 14 layers, 6 of 16 on the 350M, the 1.2B
models and LFM2-700M, 8 of 30 on the 2.6B models), with `out_proj` in the `o` slot,
and an adapter trains those. On banking77 such an adapter scored 0.5867 on the 350M
where the merged eight-projection run scored 0.7383, and on LFM2-700M 0.5983 where the
merged run scored 0.7767. On an int8 base the file cost nothing that resolves on the
350M or LFM2-700M, and on LFM2.5-230M's it scored 0.0183 above its float reference,
resolved. On an int4 base by GPTQ it cost 0.0467 on LFM2-700M and 0.0567 on
LFM2.5-230M, both resolved, where those two models' merged eight-projection int4
bundles cost nothing that resolves
([MEASUREMENTS.md](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)).

**ONNX.** `convert onnx` takes all ten checkpoints. Banking77 fine-tunes of LFM2.5-230M,
-350M, LFM2-700M and LFM2.5-2.6B were verified on their `cpu-*` folders only: fp32 gave the
reference's answer on every row; int4 cost LFM2.5-230M +0.0367 and LFM2.5-2.6B +0.0183, both
resolved; every other int8 and int4 cost did not resolve. Tool-call fine-tunes of LFM2.5-350M and
LFM2-700M were verified on their `cpu-*` folders through the tool path, and no cost resolved.
Their CUDA and WebGPU folders were built, not run, and the other six checkpoints were not run on
this path; the folder template of all ten rendered the conversations `convert`'s probe renders as
the checkpoint's own template does
([ONNX folders](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx),
[MEASUREMENTS.md](../MEASUREMENTS.md#minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders)).

A decision scores its options on an Engine of its own each, because a rewound
LiteRT-LM session keeps LFM2's short-convolution state: 9.3 s a decision on one
thread of an Apple M5 Pro's CPU for the 350M, where rewinding took 0.25 s and missed
its float twin by 6.67 nats. An app has to score them the same way: the decision
section `bundle` writes says so (`method` `fresh_engine`), and `verify` refuses such a
decision on the GPU (`--backend cpu`). LFM2.5-VL-450M's text rows are scored the same way,
measured on emotion on the CPU ([Every family on emotion](../MEASUREMENTS.md#every-family-on-emotion)).
A decision fine-tune of
LFM2.5-1.2B-Thinking, a checkpoint that thinks before it answers, scored its options
this way too: the runtime's top option was the reference's on all 100 rows scored, at
19 s a decision on four threads of a CPU; with 500 calibration rows no
abstain threshold was certified, so `verify` stopped at that gate and `bundle` wrote
nothing ([MEASUREMENTS.md](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)).

flutter_edge_ai 2.9.6's `createDecider` reads `rewind` sections. For a `fresh_engine` one
`bundle` prints a call that sends the same prompt and has the model write the option's id;
its reply carries no probability, so the abstain threshold is not applied.

**Templates.** Each bundle carries LiteRT-LM's LFM2 template, which renders every
single-turn case checked as the checkpoint's own does, LFM2.5-VL-450M's every one without
tools (with tools its own opens the system turn with the day's date, and the bundle's
writes none); the `lfm2` rule's encloses
the list of tools in `<|tool_list_start|>` and `<|tool_list_end|>`, as LFM2's own
templates do, and the `lfm2.5-2.6b` rule's ends the generation prompt with
`<think>`, as LFM2.5-2.6B's does, and each writes a conversation's tool history as
LFM2.5-350M's, LFM2-700M's and LFM2.5-2.6B's own do: a reply's calls after its text,
their arguments Python-style in the order given, arguments given as a JSON string
refused, a tool's response as given; a float argument is printed in LiteRT-LM's
MiniJinja's digits, which differ from Python's for one written with an exponent. Past the
first turn they still part: an earlier reply keeps its reasoning in the bundle's
template and loses it in every LFM2.5 checkpoint's own, which is what keeps each
rendering of a conversation a prefix of the next; LFM2.5-230M's own writes a string
argument unescaped and a list argument Python-style; LFM2.5-1.2B-JP's and
-1.2B-JP-202606's write no tool calls at all.

**Tool calls through the runtime.** Every LFM bundle is typed `lfm2`, which
`convert litertlm` checks after the export; LiteRT-LM reads an LFM model's calls only in a bundle
typed `lfm2`. That type has no grammar: with constrained decoding on, LiteRT-LM
0.21.0 logs a warning and decodes without one, where 0.20 refused the conversation. The tool path is recorded for LFM2.5-350M and LFM2-700M, which were
measured, the four checkpoints that ship one of their chat templates byte for
byte, and LFM2.5-VL-450M's text rows, measured, through the packaged template every
LFM2.5-VL-450M bundle carries in place of the checkpoint's own, which writes nothing
after a call alone; LFM2.5-230M, -1.2B-JP, -1.2B-JP-202606 and -2.6B record no call format
([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).

**LFM2.5-2.6B at four bits does not load.** Its `dynamic_wi4b32_afp32` bundle, what
`--recipe int4` built from 0.12 to 0.13.3, and its `dynamic_wi4b32_emb8_afp32` bundle, rounded
to nearest and with GPTQ, were each
refused by litert-lm 0.20.0's CPU backend at Engine creation ("Failed to allocate
tensors"); its fp32, fp16 and int8 bundles load and were measured. The current int4 of
the fine-tuned LFM2.5-230M and LFM2-700M loaded and cost nothing that resolves on
banking77 ([MEASUREMENTS.md](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)).
The int4 bundles of the converted-only checkpoints were exported and not loaded.

**Thinking.** Neither LFM2.5-1.2B-Thinking's template nor LFM2.5-2.6B's has a
switch for thinking, and neither has the bundle's. LFM2.5-2.6B's prompt opens a
think block, so a fine-tune on it learns its answers after that `<think>`;
`verify` scores what follows the last `</think>` on both sides and counts the
generations that carried one; an answer that itself contains a literal `</think>` is
scored from after its last occurrence. For LFM2.5-2.6B a generation with no `</think>`
is counted as unclosed reasoning, its prompt having opened the block, and scored as
written. No LFM bundle declares a thought channel, so a reply's
reasoning arrives in its text: LiteRT-LM's template holds no `<think>`, and the
`lfm2.5-2.6b` rule's writes the marker in two pieces, because the exporter declares
the channel for a template whose text holds it, and with the channel litert-lm 0.20.0
put the reply after the prompt's `<think>` in the channel, its text empty, and
prefilled one token more than the prompt holds (LFM2.5-350M with that template, CPU).

**The GPU.** The bundles run on LiteRT-LM 0.20.0's GPU as exported: a tuned
LFM2.5-230M at fp32, fp16, int8 and int4 through `verify --backend gpu` on an NVIDIA
T4 (Vulkan), 600 held-out rows each, observed on the GPU, and LFM2.5-350M as
published at all four precisions on an Apple M5 Pro's GPU, one prompt each. The int8
bundles of the fine-tuned 230M, 700M and 2.6B and of
LFM2.5-1.2B-Thinking, -1.2B-JP, -1.2B-JP-202606, LFM2-2.6B and -2.6B-Exp as published
each answered one prompt through litert-lm 0.20.0 on an NVIDIA T4 under Linux (Vulkan),
on the GPU; LFM2.5-1.2B-Instruct was not run on a GPU.
`convert litertlm` refuses one of the exporter's flags for these families,
`--use_short_conv_composite`: LiteRT-LM 0.20.0's and 0.21.0's GPU do not open a bundle exported
with it alone. `--apply_gpu_composites=True` turns it on with the exporter's other GPU
flags, and that bundle runs.

## Whisper

- **The measured language.** The numbers are FLEURS Swahili's: untuned, the word error rate on
  the 485 held-out clips was 1.0973 (tiny), 1.1454 (base) and 0.8066 (small), tuned 0.3720,
  0.3099 and 0.2298 ([MEASUREMENTS.md](../MEASUREMENTS.md#speech-to-text-whisper-on-fleurs-swahili)).
  `verify --with-base` reports what tuning gains on your own held-out clips.
- **int4.** The int4 files litetune 0.13.3 wrote, by GPTQ, lost more than noise in every file
  measured on the CPU, LiteRT and ONNX, all three sizes, and in every ONNX folder measured on
  CUDA ([MEASUREMENTS.md](../MEASUREMENTS.md#whisper-conversion-cost-on-the-cpu)). `verify` prints a
  resolved cost under the status and, without `--max-conversion-cost`, still says `passed`.
- **The LiteRT file decodes without a key-value cache.** It is the app's layout: each step runs
  the decoder over all 128 positions with the app's mask, where the ONNX folders keep a
  key-value cache.
- **128 tokens.** The app decodes at most 128 tokens, prompt included; `tune` refuses a
  training transcript that does not fit, and `verify --dump-rows` marks each held-out clip
  whose decode ran to the cap.
- **ONNX in a Flutter app.** `flutter_edge_ai_onnx` does not take audio today; the ONNX folders
  run in onnxruntime-genai itself, which is what `verify` measures.
- **Not taken.** A Whisper that takes 128 mel bins (large-v3, large-v3-turbo), and speech models
  other than Whisper.

## SmolVLA

- **int4 needs the policy's training split.** With it, the int4 files measured in LIBERO cost
  `lerobot/smolvla_libero` no task success that resolves, in LiteRT (whose action expert was then
  int8) and ONNX ([MEASUREMENTS.md](../MEASUREMENTS.md#int4-tuned-on-a-gpu)); nor do fp32, fp16
  and int8. GPTQ calibrates on frames of the split's training episodes: `--calibration-data`, or
  the split `tune` recorded, or, for a Hub policy, the default split of the dataset its
  `train_config.json` names. With none of these, or a named dataset that cannot be split, int4
  is not written, the run's other recipes are, and the report says why and what to do. In
  litetune 0.12, which kept no layer at
  int8 for accuracy, rounded int4 took task success from 0.8200 to 0.4475. `convert onnx` takes no
  `--calibration-data`; it calibrates on the split `tune` recorded or the training dataset's
  default split. The tuned int4
  needs a GPU with 14 GB free besides; without it the ONNX and LiteRT files are GPTQ's, untuned,
  every linear layer four bits
  ([int4 by GPTQ for a VLA policy](formats.md#int4-by-gptq-for-a-vla-policy)). GR00T's and
  π0.5's int4 in `convert litertlm` and `convert onnx` is computed by GPTQ the same way, graph by
  graph. `verify`
  prints a resolved cost under the status and, without `--max-conversion-cost`, still says
  `passed`.
- **Task success is measured in LIBERO only, on Linux x86-64.** The closed loop runs LeRobot's
  LIBERO environment, which is Linux-only; on another host, or for a dataset that is not
  LIBERO, `verify` reports the offline action difference and ends `unmeasured` (exit 3).
  Offline |Δ| has no threshold, so on your own LeRobot dataset that is always the outcome. On a
  Mac where Docker runs, a SmolVLA policy's closed loop runs as a smoke run in a Linux container:
  task 0 of each suite the run covers, one episode per side, which shows the policy runs in the
  simulator; it also ends `unmeasured`, and with `--max-conversion-cost` `failed_harness`. When
  Docker cannot run the closed loop's containers before its first episode, the closed loop is
  `not_run` and `verify` ends `unmeasured` with the offline result, with or without
  `--max-conversion-cost`.
- **A container sees the folders Docker shares.** On a Mac, litetune mounts what a step reads
  (the model and the reference policy for the closed loop; a policy in the Hugging Face cache as
  its whole repository folder there, `models--<org>--<name>`) read-only and what it writes (a
  folder of its own under litetune's cache, or under `~/Library/Caches/litetune` where Docker
  sees that one and not the cache; the output folder for `--npu`) at its own path, from where a
  link points, and checks that a container sees them before the long half of the run. Colima
  shares the home folder by default; litetune names any other folder a step needs, which is
  then shared in Docker's settings (Colima: `mounts` in its `colima.yaml`). litetune's own
  package reaches a container as a read-only copy in that work folder, `package/<key>/litetune`,
  one per package content; a copy stays for the next run, and litetune does not remove an older
  one.
- **One policy measured, converted rather than tuned here.** The numbers are
  `lerobot/smolvla_libero`'s, which LeRobot trained on all of `lerobot/libero`, the held-out
  episodes included. `tune` has run once, LoRA and merged, as a check of the pipeline, from
  `lerobot/smolvla_libero`. A policy `tune` wrote from it has closed-loop numbers for its ONNX
  folders, on the CPU only (below).
- **10 episodes per task, and what that resolves.** The closed loop runs 10 episodes per task,
  as LeRobot's LIBERO protocol does: 400 per side when the dataset covers all four suites of 10
  tasks, fewer when it covers fewer. The LIBERO evaluation scripts of openpi
  (`examples/libero/main.py`) and OpenVLA (`experiments/robot/libero/run_libero_eval.py`)
  default to 50 per task (`num_trials_per_task`, read on their `main` branches 2026-12-17). The
  interval on the success drop is paired, ±1.96·√(discordant)/n over n episodes a side: its
  width depends on how many episodes the two sides disagree on, not on the success rate. At 20
  discordant episodes of 400 it is ±0.0219, so a measured drop smaller than 0.0219 either way
  does not resolve; at 50 per task and the same share of discordant episodes (100 of 2,000) it
  would be ±0.0098.
- **Compare success rates from one simulator version only.** `verify` runs MuJoCo 3.3.7, the version
  hf-libero 0.1.6 takes. The LIBERO success rates here were measured on MuJoCo 3.8.1 unless
  [MEASUREMENTS.md](../MEASUREMENTS.md) names another version. From 3.4.0 on, some start states of
  three `libero_spatial` and four `libero_10` tasks settle differently
  ([huggingface/lerobot#4390](https://github.com/huggingface/lerobot/issues/4390)), so a policy's
  own success rate can differ between the two. `verify` runs both sides in the same simulator and
  does not reuse a reference cached on another version.
- **The reference runs on the candidate's device class.** A candidate on the CPU (or an NPU) is
  compared with the float policy on the CPU, one on the GPU with the float policy on CUDA, and a
  cached reference from the other class is not reused. On SmolVLA the float policy succeeded in
  0.8500 of its LIBERO episodes on an A100 and 0.8200 on the CPU, against the same CPU candidates.
- **Where each file runs.** fp32, fp16 and int8 run fully on a Mac's Metal GPU and on the CPU;
  so does int4, on the GPU with constant tensor sharing, which `verify` turns on itself on a Mac
  for a file whose embedding table is int8; the int4 files have run in LIBERO on the CPU, and `convert`'s
  tuned one offline on a Mac's GPU. `--backend npu` on a Mac was
  refused by the runtime for an int8 file of the LLM path's recipe; the VLA recipes' files were
  not tried there. An ONNX folder runs on ONNX Runtime's CPU execution provider
  only. In LIBERO, each against a float reference on the same CPU, the ONNX `fp16` file cost nothing that
  resolves (+0.0050 ±0.0277, [MEASUREMENTS.md](../MEASUREMENTS.md#onnx-fp16)), nor did
  the ONNX `int4` with int8 layers (−0.0050 ±0.0318,
  [MEASUREMENTS.md](../MEASUREMENTS.md#int4-with-int8-layers)).
- **ONNX int8 is smaller, not faster.** On a LoRA tune of `lerobot/smolvla_libero`, the closed loop
  ran on the CPU against the float policy, which succeeded in 0.7850 (±0.0403) of its LIBERO
  episodes, 400 per side:
  - ONNX fp32 succeeded in 0.7900 (a paired difference of −0.0050 ±0.0219, which does not resolve);
  - ONNX int8 succeeded in 0.7825 (a paired difference of +0.0025 ±0.0264, which does not
    resolve);
  - the int8 `quantize_dynamic` wrote in 0.12.2 and earlier succeeded in 0.6150 (+0.1700 ±0.0523,
    which resolves). Convert those again
    ([MEASUREMENTS.md](../MEASUREMENTS.md#onnx-int8-at-accuracy_level-4)).

  int8's weights are 0.64 GB against fp32's 1.63 GB. On ONNX Runtime's CPU provider with 4
  threads, one action chunk takes a little longer than fp32: 2.972 s against 2.563 s on an x86 CPU,
  and, for `lerobot/smolvla_libero` itself, 1.005 s against 0.803 s on an M5 Pro Mac. 0.12.3's int8,
  with `MatMulNBits`' `accuracy_level` unset, took 4.009 s and 1.142 s; converted again, it is
  faster.

## GR00T N1.7

- **One policy, one suite.** `nvidia/gr00t17-lerobot-libero_spatial-640`'s fp32, fp16, int8 and
  int4 graphs cost nothing that resolves on 100 LIBERO-Spatial episodes per side against a float
  reference on the CPU ([MEASUREMENTS.md](../MEASUREMENTS.md#a-robot-policy-gr00t-n17-in-libero));
  the interval at that size is about ±0.05. On an A100 the same reference succeeded in 0.95 of
  its episodes, on the CPU in 0.93, against the same CPU candidates. NVIDIA trained the
  checkpoint on every episode of the data the split was cut from, so the held-out frames are not
  unseen.
- **GPU offline only; no NPU.** All four recipes run fully on a Mac's Metal GPU offline, int4
  only with the constant tensor sharing `verify` turns on itself on a Mac
  ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-graphs-on-a-mac-cpu-and-metal-gpu)); the closed
  loop has run its candidates on the CPU only, and `--backend npu` has not run a GR00T folder.
- **One embodiment per file.** The action head is cut to the embodiment the policy was trained
  for (`libero_sim` on the LIBERO checkpoint); another robot needs a policy trained for it.
- **GR00T's `tune` has run once, LoRA, on the LIBERO checkpoint's own data.** `full` has not
  run, and no run has trained a new embodiment. A LoRA run leaves the embodiment tables as they
  are, so it suits an embodiment the policy already has.
- **GR00T's ONNX folder runs on ONNX Runtime's CPU execution provider only.** Rounded to nearest,
  its `int4` moved the chained actions as far as LiteRT's rounded int4 (cosine 0.95 against the
  float policy on the parity inputs). Its `int8` ran close to `fp32`'s speed on the one CPU measured (an x86 CPU, 4 threads:
  3.10 s an observation against 2.95 s); 0.12.3's `int8`, with `accuracy_level` unset, took
  10.17 s. In LIBERO no
  recipe's cost resolved at 100 episodes a side (MEASUREMENTS.md *GR00T N1.7 as ONNX*). The policy's tokenizer,
  `nvidia/Cosmos-Reason2-2B`, is fetched from the Hub rather than shipped in the folder. The closed loop resolves it to one
  commit, builds both sides from that commit and keys the cached reference on it; the offline
  run and `convert` take whatever the Hub's `main` is at the time.

## π0.5

- **Two recipes measured in LIBERO.** `lerobot/pi05_libero_finetuned_v044` has been converted in
  all four recipes, LiteRT and ONNX, and every recipe's graphs compared with the float policy
  offline on a Mac's CPU, on its Metal GPU (LiteRT) and on WebGPU (ONNX); LiteRT int8 and ONNX int8 ran LeRobot's four LIBERO suites, 400
  episodes a side, on a Linux CPU: 0.9725 and 0.9650 against the float reference's 0.9600, costs
  of −0.0125 ±0.0177 and −0.0050 ±0.0170, inside the interval
  ([MEASUREMENTS.md](../MEASUREMENTS.md#a-robot-policy-π05-in-libero)). Offline on the CPU, LiteRT's int8 moved the normalised
  actions by 0.0118 on average and ONNX's by 0.0038, about three times as far; in robot units
  2.6e-3 against 1.3e-3, twice as far. Rounded to nearest, int4's chain at
  convert moved by 35% (ONNX) and 48% (LiteRT) of the mean action, against 3.2% and 19% at int8.
  The closed loop asks LeRobot for 10 of each chunk's 50 actions, as LeRobot's LIBERO evaluation
  of this checkpoint does.
- **The closed loop holds the float policy in each process.** Each process holds the float32
  policy, 16.6 GB of weights (4,143,404,816 parameters as LeRobot builds the policy, four bytes
  each); litetune plans the processes from the machine's memory.
- **CPU and GPU.** `verify --backend gpu` runs a π0.5 folder's
  LiteRT graphs on the GPU and its ONNX graphs on onnxruntime's WebGPU provider, or its CUDA
  provider on Linux; every recipe of both formats ran so offline on a Mac's Metal GPU and WebGPU,
  and on an NVIDIA L4, the LiteRT ones on LiteRT's GPU accelerator and the ONNX ones on the CUDA
  provider, wholly on the GPU
  ([MEASUREMENTS.md](../MEASUREMENTS.md#π05-on-a-mac-cpu-metal-gpu-and-webgpu),
  [on Linux](../MEASUREMENTS.md#π05-on-linux-literts-gpu-accelerator),
  [CUDA](../MEASUREMENTS.md#π05-on-linux-onnx-runtimes-cuda-provider)), the CUDA provider
  with its TF32 off. On Linux each graph compiles its own weights: the closed loop on the GPU
  needs 19.2 GB for int4's graphs, 55.7 for int8's and 87.1 for fp32's, beside the policy's
  23.2 GB ([the measured peaks](../MEASUREMENTS.md#π05-on-linux-literts-gpu-accelerator)).
- **One model shape.** Takes PaliGemma 2B with the Gemma 300M action expert on square images.
- **Prompts up to `tokenizer_max_length`**, state bins included; `verify` reports the longest it
  saw.
- **The tokenizer is gated.** `google/paligemma-3b-pt-224` needs a Hugging Face account that has
  accepted its licence, at convert and at verify.
- **π0.5's `tune` trains with torch.compile off**, PI05Config's default; the LoRA run took
  14.08 GB at batch 16
  ([MEASUREMENTS.md](../MEASUREMENTS.md#a-π05-tuned-by-litetune-from-lerobotpi05_libero_finetuned_v044)).

## Not built yet

- **Nothing here configures the app that loads the bundle**: see
  [Load it in your app](apps.md#load-it-in-your-app).
- **Decoding parameters reach only one side.** litetune passes none to the
  device, so the reference is held to an explicit token limit while the device
  runs to the runtime's own. The manifest says so and counts unterminated
  generations.
- **The runtime's tool path for every family.** It is recorded for FunctionGemma,
  Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, Qwen3 0.6B, 1.7B and 8B, Qwen2.5 0.5B
  and 1.5B Instruct, Qwen3.5 0.8B, 2B, 4B, 9B, 27B and 35B-A3B, LFM2.5-350M, -1.2B-Instruct and -1.2B-Thinking,
  LFM2-700M, -2.6B and -2.6B-Exp, and LFM2.5-VL-450M's text rows. Gemma 3 270M and 1B have none, because their chat
  template has no call format, and a call target on them is refused with FunctionGemma
  and the families above named instead; Granite 4.1, MiniCPM5, the other Qwen 3.5
  sizes, LFM2.5-230M, -1.2B-JP, -1.2B-JP-202606 and -2.6B, SmolVLM2-500M and
  InternVL3-1B, and every checkpoint no rule claims record no call format
  ([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).
- **Tool calls through a LoRA file on any family but FunctionGemma.** `tune --delivery
  adapter` refuses `--declarations` for the other families on the tool path; they ship
  merged ([LoRA files on one base](formats.md#lora-files-on-one-base)).
- **`convert litertlm --npu` does not compile a tool-calling model.** It compiles an
  EmbeddingGemma 2 encoder, a generation bundle for `gemma-3-text`, `qwen-3`,
  `qwen-2.5` and `minicpm5` and a SmolVLA policy for QCS8275
  ([NPU targets](formats.md#npu-targets)), and
  refuses FunctionGemma, any checkpoint `tune` trained with tool declarations, and a language
  model whose checkpoint takes pictures or audio as well as text. The tool-calling NPU bundle described under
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
- **Video on every checkpoint that takes it.** litetune tunes, converts and verifies
  SmolVLM2-500M on video; Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B and
  InternVL3-1B take video and are not built for it yet, Qwen 3.5 is not built for it for the
  reason under [Video](models.md#video), and EmbeddingGemma 2 is tuned on text and pictures
  only. For SmolVLM2, a row is one clip, never several; each
  frame is resized as a picture is, not as the checkpoint's video path resizes it; and
  flutter_edge_ai cannot send the turn `verify` measures, since it puts no text between a
  message's pictures ([Rows with a video](verify.md#rows-with-a-video)).
- **No library API**, and no single `run` command.
- **Robot policies other than SmolVLA, GR00T N1.7 and π0.5**, and robot hardware. `prepare`
  splits any LeRobot dataset, but `tune`, `convert` and `verify` take SmolVLA, GR00T N1.7 and π0.5
  only (a policy whose `config.json` says `smolvla`, `groot` or `pi05`). `verify`
  runs a VLA file on the machine it is started on, not on a phone or a robot board, and an ONNX
  one on the CPU, π0.5's also on WebGPU and CUDA; litetune writes no TensorRT file. A file `convert
  litertlm --npu QCS8275` wrote is not measured by any stage.
- **ONNX on other execution providers, and two provider–recipe pairs.** `convert onnx` builds a
  language model's folders for onnxruntime's CPU, CUDA and WebGPU providers, and
  bge-small-en-v1.5's graph runs on the CPU and WebGPU. DirectML, TensorRT-RTX, QNN
  and OpenVINO are not built: the builder has no QNN or OpenVINO target, and
  litetune has not run the other two. `cuda-fp32` and `cpu-fp16` are not built
  either, each with its reason in the report
  ([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).
