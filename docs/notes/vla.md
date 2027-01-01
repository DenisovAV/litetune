# VLA support: SmolVLA, GR00T N1.7 and π0.5

The research behind litetune's SmolVLA path, which the code cites: sections 1-4 are what was
read, "Runs" and "LiteRT" what was measured while building it. What litetune does is in
[docs/tasks.md](../tasks.md#robot-actions-a-vla-policy) and
[docs/formats.md](../formats.md#a-vla-policy-convert-litertlm-and-convert-onnx); what it
measured is in [MEASUREMENTS.md](../../MEASUREMENTS.md#a-robot-policy-smolvla-in-libero). Every
external fact carries the source it was read from and the date it was read; facts measured here
carry the script. "Not read" and "not measured" mean exactly that.

Sources pinned for this note:

- LeRobot `huggingface/lerobot` at `6a0137d2ef9c015466a0330c4df25464b7576a36` (2026-12-07),
  package version 0.7.1. Paths below are relative to that tree. Read 2026-12-08.
- `lerobot/smolvla_base` at `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`, licence apache-2.0
  (Hub API, read 2026-12-08).

## 1. Fine-tuning SmolVLA in LeRobot

The model. SmolVLA is SmolVLM2-500M cut to its first 16 layers plus an action expert, about
450M parameters (`docs/source/smolvla.mdx`; `configuration_smolvla.py:130`, `num_vlm_layers =
16`). It predicts a chunk of 50 actions (`chunk_size = 50`, padded to `max_action_dim = 32`) by
flow matching with 10 Euler steps (`num_steps = 10`), from up to three camera images, the robot
state and a language instruction (`configuration_smolvla.py:29-78`).

The script. `lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=<repo> ...`
(`docs/source/smolvla.mdx`). The dataset's camera keys must be renamed to `camera1..3` with
`--rename_map`, or training stops on a feature mismatch (same page).

Dependencies. `pip install -e ".[smolvla]"`: transformers `>=5.22.0,<5.23.0`, `num2words`,
accelerate (`pyproject.toml:69,143`). LeRobot requires Python `>=3.12` (`pyproject.toml:32`).
LoRA needs the `peft` extra (`docs/source/peft_training.mdx`).

Full or LoRA. Both exist:

- Default ("full" in LeRobot's sense) trains the action expert and the state projection, with
  the VLM and the vision encoder frozen: `freeze_vision_encoder = True`, `train_expert_only =
  True`, `train_state_proj = True` (`configuration_smolvla.py:83-86`). The SmolVLA paper says
  the same: "We train only the action expert module, keeping the VLM frozen"
  (https://arxiv.org/html/2506.01844, read 2026-12-08). The published `lerobot/smolvla_libero`
  was trained with both switched off (`train_expert_only: false`, `freeze_vision_encoder:
  false`, its `train_config.json`, read 2026-12-08), so "full" is not one thing; litetune must
  record which.
- LoRA: `--peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64`, lr 1e-3 (ten times the
  full lr 1e-4), example on LIBERO spatial with batch 32 and 100k steps
  (`docs/source/peft_training.mdx`). Default targets are the expert's `q_proj`/`v_proj` plus
  `state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_in/out`
  (`modeling_smolvla.py:473-482`).

GPU. "Training the model for 20k steps will roughly take ~4 hrs on a single A100 GPU", batch
64 (`docs/source/smolvla.mdx`). The paper fine-tunes simulation benchmarks for 100,000 steps at
batch 64 (arXiv 2506.01844, read 2026-12-08). Not measured here.

Held-out split. LeRobot has one: `--dataset.eval_split` holds out the last
`ceil(n * fraction)` episodes of each task (`datasets/factory.py:228-264`). It is by episode,
not by frame, but it is positional (the last ones), not seeded. `LeRobotDataset(episodes=[...])`
and `--dataset.episodes` take an explicit list (`datasets/lerobot_dataset.py:58`,
`configs/default.py:44`), which is what a seeded litetune split can hand to LeRobot.

Open datasets and checkpoints (Hub API and cards, read 2026-12-08):

| Repo | What | Licence |
|---|---|---|
| `lerobot/smolvla_base` | pretrained base, SmolVLM2-500M-Video-Instruct backbone | apache-2.0 |
| `lerobot/smolvla_libero` | fine-tuned on `lerobot/libero`, 25k steps, batch 32 | apache-2.0 |
| `HuggingFaceVLA/smolvla_libero` | fine-tuned on LIBERO, card says "datasets: unknown" | apache-2.0 |
| `lerobot/libero` | LIBERO in LeRobot format, MP4, 1.9 GB, 1,693 episodes, 273,465 frames, 2 cameras 256², state 8, action 7 | apache-2.0 on the Hub; derived from `physical-intelligence/libero`, CC-BY-4.0 |
| `HuggingFaceVLA/libero` | same episodes as PNG, 69.9 GB | apache-2.0 |
| `lerobot/metaworld_mt50` | Meta-World MT50 | apache-2.0 |
| `lerobot/svla_so100_pickplace` | 50 real SO-100 episodes used in the SmolVLA paper | not checked |

The licence chain matters for anything published: `lerobot/libero` is marked apache-2.0 but
is derived from a CC-BY-4.0 dataset, so attribution to LIBERO and Physical Intelligence is
owed.

## 2. Exporting SmolVLA to ONNX

What has to be exported. Inference is one prefix pass over images + language + state that
fills a KV cache, then 10 expert passes that read it (`modeling_smolvla.py:776-863`). The cache
is a `transformers.DynamicCache` updated in place and cropped back to the prefix after every
step (`modeling_smolvla.py:855-858`, `smolvlm_with_expert.py:277-296`). The noise is an argument
(`sample_actions(..., noise=...)`, `modeling_smolvla.py:783-794`), so a float model and an
export can be fed the same noise and compared deterministically.

LeRobot ships no ONNX path for SmolVLA (no `onnx` in `src/lerobot/policies/`, 2026-12-08).
Public exports exist (read 2026-12-08):

- Arm learning path, "Export and quantize SmolVLA for ONNX Runtime on Arm"
  (https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/): one
  `model.onnx` traced around `sample_actions` with noise as an input, so the 10 steps are
  unrolled in the graph; LeRobot's pre/post-processors stay outside; language fixed at 48
  tokens; "PASS: ONNX Runtime matches PyTorch within atol=0.001 and rtol=0.001" on CPU. Its
  quantization is INT4 weight-only (TorchAO → `MatMulNBits`, group 32): 3.33 s → 2.06 s median
  on a Radxa Orion O6, normalized-output MAE 0.153. No task-success evaluation.
- `christianengel/smolvla-jetson-onnx` (Apache-2.0): three graphs (vision, prefix → KV,
  one expert step), FP32/FP16/INT8 weight-only. TensorRT on Jetson "`--dry-run` only".
- `eetmie/smolvla-base-onnx` + github.com/eetmie/jetson-orin-nano-vla (Apache-2.0): nine graphs,
  split so TensorRT fits an 8 GB Orin Nano; on JetPack 7.2.1 p50 107.55 ms, cosine to PyTorch
  ≥ 0.99934.

Measured here (2026-12-08, Apple M5 Pro, CPU; torch 2.15.0,
transformers 5.22.2, onnx 1.23.2, onnxruntime 1.32.0, lerobot at the pinned commit;
`lora_project/measurements/2026-12-08-vla-smolvla/probe_export.py`):

- `torch.onnx.export(..., dynamo=True, opset_version=18, external_data=True)` of a wrapper
  around `VLAFlowMatching.sample_actions` for `lerobot/smolvla_base`, three cameras at 512²,
  language at 48 tokens, state 32, noise 50×32. The Python loop and the `DynamicCache` trace
  through; export took 243 s.
- ONNX Runtime CPU against PyTorch fp32, same random inputs and same noise: max |Δ| 5.7e-6,
  mean |Δ| 2.3e-7, against a mean |action| of 0.131 (normalized units). One input, so this
  says the graph is the same function, not how a fine-tuned policy behaves.

So step 4 is feasible as one graph. The flow-matching loop is not an obstacle (it unrolls), and
neither is the KV cache (it never crosses the graph boundary). A two-graph split (prefix, step)
is what TensorRT on an 8 GB board needed in the eetmie export; it is not needed for ONNX
Runtime.

The trap that matters is the interface, not the arithmetic. In arXiv 2609.14146 (below) a
16-token export went from 56.7% to 33.0% on LIBERO-Spatial; the authors name the language width
as an important contributor, not the whole difference.
Checked here on the float model (`probe_padding.py`, same machine): a 20-token LIBERO
instruction padded to 48 instead of to its own length changes actions by at most 1.7e-6;
truncated to 16 it changes them by up to 1.30 (mean 0.076). The exported width must be
LeRobot's `tokenizer_max_length` (48, `configuration_smolvla.py:69`), and verify must refuse an
instruction that the export would truncate.

FP16 / INT8. ONNX Runtime dynamic INT8 quantization of MatMul is the realistic CPU variant; its
parity was measured (see Runs), its task success was not. 2609.14146 found that its tool's "fp16"
and "int8" flags produced byte-identical FP32 graphs, so convert audits the dtypes it actually
wrote.

## 3. Measuring quality

(a) Offline. Feed the float policy and the export the same held-out frames and the same noise
tensor; report mean and max |Δ| per action dimension over each chunk, in normalized and in
robot units. Chunks within an episode are correlated, so the interval is over episodes (mean
per episode, then mean ± 1.96·sd/√episodes). The float policy's error against the recorded
actions is reported beside it, as context, not as the verdict: SmolVLA samples, so its own
error against ground truth is dominated by the policy, not by conversion.

(b) Closed loop. LeRobot supports LIBERO (`--env.type=libero`, Linux only; its docs render with
`MUJOCO_GL=egl`, and litetune falls back to OSMesa where EGL cannot open a display) and
Meta-World (`--env.type=metaworld`) (`docs/source/libero.mdx`, `envs/configs.py:331-411`).
LIBERO has four standard suites of 10 tasks; the published protocol is 10 episodes per task
(400) with fixed initial states (`init_states=True`) and hard resets
(`docs/source/libero.mdx`). `eval_policy(env, policy, n_episodes, start_seed=...)` takes any
`PreTrainedPolicy` (`scripts/lerobot_eval.py:463-493`), so an ONNX-backed policy object can be
driven by the same loop. Float and export run the same suites, initial states and seeds; per
episode success is paired, so the difference is litetune's paired form
(`metrics.paired_difference`) with its resolved/unresolved verdict.

Two limits to state in every report: the sim's initial states are not held-out episodes of the
training data, and a paired episode diverges after the first differing action, so the pairing
is on the start state, not on the trajectory.

The reference paper. arXiv 2609.14146, "When Faster VLA Deployment Changes Closed-Loop
Behavior: Task Success-Latency Analysis of SmolVLA Across PyTorch and ONNX Variants"
(https://arxiv.org/html/2609.14146, v2 16 Sep 2026, read 2026-12-08). It exists and says what
was cited, with a narrower cause than the citation suggests:

- `HuggingFaceVLA/smolvla_libero`, LIBERO Spatial and Object only, seed 42, RTX 2060, ONNX
  Runtime CUDA EP (not TensorRT), LeRobot 0.6.1.
- Paired 300 episodes per suite: Spatial 56.7% → 33.0% (McNemar p 2.2×10⁻⁹), Object 73.3% →
  74.0% (p 0.90).
- The export traced language at 16 tokens; re-exported at 24 tokens Spatial was 75.0% against
  PyTorch+AMP 70.0%, intervals overlapping. "Context width is an important contributor in this
  stack; it does not account for every PyTorch-vs-ONNX difference."
- "Faster VLA inference is not automatically behavior-preserving."
- It quotes the SmolVLA paper as 96%/92% on Spatial/Object; the SmolVLA paper's Table 2 says
  90/96 for 0.45B. Do not repeat its baseline.

## 4. Jetson

Current JetPack 7.2.2: Jetson Linux 39.2.2, CUDA 13.2.2, TensorRT 11.4.1, for AGX Thor and the
Orin family (https://developer.nvidia.com/embedded/jetpack/downloads, read 2026-12-08). JetPack
6.2 (Orin): CUDA 12.6, TensorRT 10.3. "Jetson Orin on NVIDIA JetPack 6.x is not supported in
TensorRT 11.x" (TensorRT 10→11 Jetson migration page, read 2026-12-08). Whether Orin Nano is
covered by 11.4.1: not read.

Engines are not portable: "TensorRT engines are compatible only with the version of TensorRT
used to build them" and "only compatible with the type of device where they were built", and
"hardware compatibility is not supported on NVIDIA DriveOS or NVIDIA JetPack"
(https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html,
read 2026-12-08). So a TensorRT engine is built on the board; litetune's portable artifact is
the ONNX file.

Without a board, what can be checked: the ONNX → TensorRT conversion on an x86 NVIDIA GPU with
the same TensorRT version, against the float policy, offline and in LIBERO. That tests the
graph conversion and FP16/INT8 numerics; it does not test the board's kernel selection or its
speed. That is an inference, not an NVIDIA statement. No Jetson is available to this project.

## Runs (2026-12-08)

All on Linux x86-64 with one NVIDIA T4, Python 3.12, torch 2.15.0+cu132, ONNX Runtime 1.32.0 (CPU
execution provider). Raw records: `measurements/2026-12-08-vla-smolvla/`, kept beside this
repository rather than in it.

Through litetune's first VLA build (lerobot 0.7.0 in the `vla` environment):

- prepare `lerobot/libero` (commit a1aaacb7, the `v3.0` ref), seed 0, held-out fraction 0.1: 40 tasks,
  1,506 training episodes (243,079 frames), 187 held out (30,386 frames). Tasks came from `data/` +
  `meta/tasks.parquet`; the episode table has no `tasks` column.
- tune: LoRA (r 64, alpha 64, LeRobot's default targets) from `lerobot/smolvla_libero`, batch 8,
  304 steps (0.01 epochs), 734 s on the T4, last logged loss 0.13; merged, reloaded identical in all 500
  tensors. This is a pipeline check, not a useful fine-tune: the base was already trained on all of
  `lerobot/libero`, held-out episodes included, so the offline "against ground truth" numbers are
  not held-out in the usual sense. `full` from that base would train every parameter (its saved config
  sets `train_expert_only` and `freeze_vision_encoder` false); no full run is reported here.
- convert onnx, fp32 and int8: parity against PyTorch fp32 on 4 seeded inputs with the same noise, over
  the 7 action columns — fp32 max |Δ| 6.1e-6 (mean 3.9e-7, mean |action| 0.47, normalised); int8 max
  |Δ| 2.0, mean 0.069. int8 is ONNX Runtime's dynamic quantization: 108 MatMulInteger nodes; 1,560
  MatMul/Gemm nodes stayed float. fp32 folder 1.6 GB, int8 1.19 GB.
- verify, offline (from each run's progress line, kept as `e2e/verify-*-progress.log`; the manifest is
  written only when the closed loop ends): 693 chunks over the 187 held-out episodes, same frames and
  same noise on both sides — fp32 mean |Δ| 3.15e-7, max 5.6e-4; int8 mean |Δ| 0.0757, max 2.94
  (normalised action units). No interval is quoted here because it is in the manifest, not the line.
- verify, closed loop (400 episodes per side), fp32 and int8: neither finished; both ended
  `failed_harness` when the reference side got no result within the 86,400 s budget. No ONNX
  task-success number has been measured through litetune.

Outside litetune, as a cross-check of the harness (lerobot git 6a0137d): the published
`lerobot/smolvla_libero` on LIBERO-Object, 10 tasks × 10 episodes, seed 1000 — float (torch CUDA) 89/100,
ONNX fp32 (ORT CPU) 88/100; paired difference +0.010 ± 0.052, 7 of 100 episodes discordant, not
resolved. The export equals PyTorch to ~1e-6, yet 7 episodes went the other way: the loop amplifies
tiny differences (here also CUDA against CPU). No float-against-float control was run, so how much of
that is conversion is not separated.

Speed, as recorded in those two runs' `eval_info.json` (not a benchmark): a LIBERO-Object episode took
42.3 s on average with the policy on CUDA and 82.7 s with the ONNX export on the CPU, so the fixed
400-episode protocol is roughly 4.7 h + 9.2 h per recipe there.

Traps found by running (each now handled in code):
- `import libero.libero` asks for a dataset path on stdin when its config is missing; under a stage
  environment that is an EOFError. verify writes LIBERO's config itself.
- robosuite 1.4.0 initialises only EGL device `MUJOCO_EGL_DEVICE_ID` (default 0); there device 0
  failed and device 1 worked. verify probes the devices and falls back to OSMesa.
- A policy trained on camera names other than LIBERO's needs a rename map; verify derives it.
- LeRobot 0.7.0 refuses a processor whose declared artifacts (the tokenizer directory) were not copied.
- A Hugging Face cache snapshot is a folder of symlinks; litetune refuses symlinked policy files, so
  copy a Hub policy out first (`snapshot_download(local_dir=...)`).

## LiteRT

The VLA path's main format; ONNX is the second. `litetune convert litertlm
--model <SmolVLA policy> --recipe ... --output-dir C` takes the LiteRT path by what `--model` is and
refuses the LLM and embedding flags by name. It runs in its own environment, `vla-litert-export`
(torch 2.14.1, because litert-torch 0.11.1's `ai-edge-litert[model-utils]` needs
`typing-extensions<4.13` and torch 2.15.0 needs `>=4.13`; litert-torch 0.11.1, litert-quantizer
0.12.0, ai-edge-litert 2.4.1, jax/jaxlib 0.12.1), exports `sample_actions` as one
graph with nine rewrites (`vla_litert.PATCHES`, each with its reason), quantizes it per recipe with
litert-quantizer as `export_hf` quantizes a `.litertlm` (`fp32` = none; `fp16`, `int8` and
`int4` are the LLM recipes with one change each, see below and "Quantized files on the Metal GPU";
or any quantizer recipe by name), runs each file in CompiledModel on the CPU against the patched torch model, audits the
flatbuffer's constant tensors against the recipe, and writes `C/<recipe>/` with `model.tflite`,
the processor files and `convert.json` (`"format": "litert"`). The `vla` and `vla-sim`
environments carry ai-edge-litert 2.4.1 for verify, the version the export checks parity with. The runs below
are from before 2026-12-20, on lerobot 0.7.0, litert-torch 0.10.0, ai-edge-quantizer 0.10.1 and
ai-edge-litert 2.3.0, and in LIBERO on hf-libero 0.1.5 and MuJoCo 3.8.1.

Run 2026-12-10, `lerobot/smolvla_base` (3 cameras, 48 language tokens, 6 action columns), an
Apple M5 Pro, CPU only, through the CLI, with the first five rewrites. Conversion 111 s, whole script
314 s. The rewrites changed the
torch policy's actions by max |Δ| 3.1e-6 (mean 2.2e-7). Parity against the patched torch model on 4
seeded random inputs with the same noise, over the action columns, in normalised units (mean
|action| 0.646), on one CPU thread (litetune uses one where the CPU has SME2 or that is unknown):

| recipe | file | max \|Δ\| | mean \|Δ\| | constants |
|---|---|---|---|---|
| fp32 | 1.58 GB | 1.3e-5 | 9.0e-7 | FLOAT32 433, no quantized |
| fp16 (weight_only_wf16_afp32) | 793 MB | 1.1e-3 | 2.5e-4 | FLOAT16 299, FLOAT32 134 |
| int8 (dynamic_wi8_afp32) | 403 MB | 0.188 | 0.055 | INT8 300 quantized |
| int4 (dynamic_wi4b32_fb8_emb8_afp32) | 278 MB | 2.32 | 0.253 | INT4 231 blockwise, INT8 68 |
| dynamic_wi4b32_emb8_afp32 (the LLM's int4) | not built | | | |
| dynamic_wi4_afp32 | 206 MB | 3.65 | 0.43 | INT4 300 quantized |

The LLM's int4 stops in the quantizer: "Quantized dimension 720 in tensor shape (720, 720) is not
divisible by block size 32". ai-edge-quantizer 0.10.1 has no block below 32, nor has
litert-quantizer 0.12.0 (32, 64, 128 or 256), and XNNPACK takes
multiples of 32; 720 is a multiple of none of 32, 64, 128 or 256. So the VLA path's `int4` is
dynamic_wi4b32_fb8_emb8_afp32: the LLM's rules, then int8 channelwise for every fully connected
weight whose input dimension 32 does not divide, a list read off the float graph's shapes. On
smolvla_base that is 66 weights (2048x720 32, 960x720 16, 320x720 16, 720x720 1, 32x720 1): the
action expert's attention projections and MLP, action_out_proj and action_time_mlp_out, each used
by the ten Euler steps (660 ops). Channelwise 4-bit everywhere (`dynamic_wi4_afp32`) builds too,
and is further off.

Since 2026-12-30 the VLA path's `int4` is dynamic_wi4b32_fc4_emb8_afp32: the same lists, read off
the same shapes, are int4 with one scale per output channel instead of int8, so every linear
weight of the file is int4 and only the embedding table is int8; the dtype audit fails a file
holding an int8 or float linear weight. The rows above are the files of the earlier recipe.

`verify --scorer action` takes a `convert litertlm` folder and serves `sample_actions` through
CompiledModel on the accelerator `--backend` names, with no CPU in the accelerator set. Offline on
this Mac, `lerobot/smolvla_libero` converted the same way (2 cameras, 7 action columns; fp32
parity on random inputs 8.1e-6, int8 2.01 / 0.027, int4 2.0 / 0.148), against the torch policy on
the first 2 held-out episodes of `lerobot/libero` (11 chunks, the same frames and noise on both
sides, CPU, one LiteRT thread), normalised units:

| recipe | mean \|Δ\| | max \|Δ\| | raw units mean / max |
|---|---|---|---|
| fp32 | 6.8e-7 | 7.7e-6 | 1.5e-7 / 2.7e-6 |
| int8 | 0.0163 | 0.438 | 0.0036 / 0.037 |
| int4 | 0.125 | 2.05 | 0.031 / 2.05 |

That policy was trained on all of `lerobot/libero`, held-out episodes included (see "Runs"), so
these frames are real, not unseen. `--backend npu` on this Mac is refused with the runtime's own
error ("Some ops are not accelerated. Add kLiteRtHwAcceleratorCpu ...").

### The Metal GPU

The graph above was refused by
the GPU delegate with no CPU in the accelerator set: 1,342 of 12,010 ops took the GPU, and the
rest stopped on 412 5-D RESHAPEs (the 5-D repeat of the key/value heads), 219 BROADCAST_TO (that
repeat, the image masks, the timestep embedding, the prefix pad mask), one CUMSUM over the
boolean pad mask and one SUM of two constants (the vision tower's all-ones patch mask). Four more
rewrites remove them (`vla_litert.PATCHES`, the last four): the full patch grid's position ids as
a host constant, grouped-query attention with each key/value head's query group stacked along the
sequence, expand by a matmul with ones, and cumsum in float32. Together the nine moved the torch
policy's actions by max 9.5e-7 (mean 1.3e-7) on smolvla_libero, and the CPU parity of the fp32
file is unchanged (8.05e-6 on random inputs, as before).

`lerobot/smolvla_libero` with the nine (2026-12-10, conversion 281 s):

| recipe | file on the GPU, no CPU in the set | CPU parity, random inputs, max / mean |
|---|---|---|
| fp32 | fully accelerated | 8.05e-6 / 6.1e-7 |
| int8 (dynamic_wi8_afp32) | refused: "Failed to modify graph with delegate" (ml_drift: "Unable to parse bc coord for BATCH axis") | 0.187 / 0.019 |
| int4 (dynamic_wi4b32_fb8_emb8_afp32) | not run on the Metal GPU | 2.02 / 0.156 |

Off the record of a recipe, on the same fp32 file: weight_only_wf16_afp32 is refused (DEQUANTIZE,
and EMBEDDING_LOOKUP "Empty quantization params"); weight_only_wi8_afp32 did not run.

The fp32 file on the GPU, 3 random inputs, against LiteRT on one CPU thread: with the GPU's
default float16 activations max |Δ| 1.88, mean 0.24; with `GpuOptions(enforce_f32=True)` max
1.4e-4, mean 1.0e-6. verify asks for float32 and records it (`gpu_precision`). One call took
0.15 s on the GPU in float16 and 0.18 s in float32, after a 64 s and a 126 s compile, against
4.0 to 16 s on one CPU thread and 5.4 to 7.4 s on four, on a CPU other work shared.
Offline verify `--backend gpu`, the same 2 held-out episodes and 11 chunks as above, against the
torch policy: mean |Δ| 7.1e-7, max 6.8e-6 (raw 1.6e-7 / 1.8e-6), where the CPU gives 6.8e-7 /
7.7e-6.

### Quantized files on the Metal GPU

The LLM recipes do not run on the Metal GPU, each for its own reason, found by quantizing subsets
of the fully accelerated fp32 file of smolvla_libero (2026-12-10, ai-edge-litert 2.3.0):

- fp16 (weight_only_wf16_afp32): the float16 embedding table is refused ("EMBEDDING_LOOKUP: Empty
  quantization params", with its DEQUANTIZE). float16 on the fully connected weights alone runs.
- int8 (dynamic_wi8_afp32): only the fully connected ops are refused, and of them only the 52
  (22 weights) that take a 3-D input and give a 2-D output (the vision fc2, action_out_proj,
  action_time_mlp_out, 8 attention projections). Quantizing the other 1,225 runs; a one-op model
  (input [1, 64, 96], output [64, 32]) reproduces "Unable to parse bc coord for BATCH axis", and
  neither `allow_src_quantized_fc_conv_ops` nor `enforce_f32` helps. CONV_2D and EMBEDDING_LOOKUP
  in int8 run.
- int4 (blockwise 32), read on 2026-12-12 (repro, logs and a draft upstream report, not filed:
  `measurements/2026-12-12-vla-int4-metal/`): building a blockwise int4 fully connected weight,
  ai-edge-litert 2.3.0's Metal delegate writes past the end of a heap buffer
  (`RearrangeWeightsInt8AsUint4`, through an XNNPACK transpose). Under macOS Guard Malloc it does
  so on every blockwise shape tried; channelwise int4 and int8 weights are clean. Without the
  guard the same file compiles in some processes and not in others. With
  `GpuOptions(constant_tensor_sharing=True)` the delegate builds those weights through its
  external-weights path, which is clean under the guard, and it compiles the 3-D -> 2-D fully
  connected ops as well. Two limits with sharing: a blockwise weight that is a single block (input
  dimension 32) is refused ("Linear layout can not have more than one non-linear dimension"), and a
  float32 embedding table stops the process ("EMBEDDING_LOOKUP: Unsupported external weights
  type: 1"); an int8 table compiles.

So `fp16` is now weight_only_wf16_fc_afp32 (the embedding table stays float32) and `int8`
dynamic_wi8_flat16_afp32 (those 22 weights float16), one file for every backend; the LLM recipes
stay reachable by their names. `int4` gives a single-block weight int4 channelwise (the same
granularity, which the delegate takes), and `verify --backend gpu` turns sharing on for a file
whose embedding tables are int8 (int8 and int4), never for fp32 or fp16. With sharing the int8
recipe still compiles fully, and LLM int8 (`dynamic_wi8_afp32`) does too, but its CPU parity on
random inputs is worse (max 0.187, mean 0.019, against 0.137 and 0.016), so int8 keeps the float16
weights.

smolvla_libero, the nine rewrites, conversion 216 s:

| recipe | file | GPU, no CPU in the set | CPU parity, random inputs, max / mean |
|---|---|---|---|
| fp16 (weight_only_wf16_fc_afp32) | 890 MB | fully accelerated, 3 of 3 compiles | 9.5e-4 / 1.0e-4 |
| int8 (dynamic_wi8_flat16_afp32) | 437 MB | fully accelerated, 3 of 3 compiles | 0.137 / 0.016 |

(The int8 of the LLM recipe on the same graph: 403 MB, 0.187 / 0.019.) On random inputs, GPU in
float32 against LiteRT on one CPU thread on the same file: fp16 max 5.5e-5, mean 6.4e-7; int8 max
1.88, mean 0.023. The int8 GPU output is the closer one to the fp32 file (max 0.13, mean 0.010,
where the CPU's int8 is max 1.75, mean 0.020): the CPU quantizes the activations of a dynamic
int8 op, and the GPU result behaves as if it did not; why is not established here. One call:
0.175 s on the GPU for both (after a 21–22 s compile), 1.0–1.8 s on one CPU thread.

Offline verify, the same 2 held-out episodes and 11 chunks, against the torch policy, normalised
(raw):

| recipe | `--backend gpu` mean / max | `--backend cpu` mean / max |
|---|---|---|
| fp16 | 9.0e-5 / 9.0e-4 (2.1e-5 / 2.2e-4) | 9.0e-5 / 9.0e-4 (2.1e-5 / 2.3e-4) |
| int8 | 0.0065 / 0.101 (0.0015 / 0.016) | 0.0138 / 0.178 (0.0031 / 0.037) |

The closed-loop LIBERO runs of these LiteRT files, fp32, int8 and int4 on the CPU, are in
MEASUREMENTS.md, *A robot policy: SmolVLA in LIBERO*.

### int4 by GPTQ (2026-12-13)

`convert litertlm --recipe int4` computes the block-32 weights with GPTQ (the LLM path's
arithmetic, `gptq_core`), calibrated on 256 frames of the split's training episodes, and checks
the written file holds them. What the converter does to the weights, read off the files of
`lerobot/smolvla_libero` (records: `measurements/2026-12-13-vla-int4-gptq/`):

- litert-torch folds a LayerNorm's scale and shift into the linear layers that read its output:
  SmolVLM's vision q, k, v and fc1 came out of the converter as W·diag(γ), off the grid GPTQ put
  W on. The export now folds those 24 norms into their 48 layers in torch before GPTQ (the actions
  on the trace inputs moved by 1.4e-6) and the converter has nothing left to fold.
- It also folds constant factors: the attention scale head_dim^-0.5 of the vision tower's SDPA as
  1/√8 into both q and k, and SmolVLA's √960 on the image embeddings
  (`modeling_smolvla.py:637`) into the connector's projection. Those 25 weights are rounded by
  the int4 rule. Making the vision attention eager in the GPTQ export removes the q/k folding
  (all of them GPTQ's then), and did not change task success measurably (0.74 against 0.75).
- The language model's head, and the last text layer's q, o and MLP, are not in the graph: the
  action expert reads only that layer's keys and values.

In LIBERO, against the float policy on the same CPU: rounded int4 0.4475 (+0.3725, resolved),
GPTQ 0.7500 (+0.0700 ±0.0433, resolved), the reference 0.8200 (MEASUREMENTS.md, *Earlier runs*
under the SmolVLA section). Variants over GPTQ, run only as an experiment (not a recipe):
the vision tower's linear layers int8 0.7675 (+0.0525 ±0.0430, resolved, 320 MB), float16
0.7850 (+0.0350 ±0.0392, unresolved, 404 MB); the text model's linear layers int8 0.7650
(+0.0550 ±0.0410, resolved, 353 MB). Their intervals overlap GPTQ's and each other's: no single
part of the policy carries the remaining cost.

### int4 with int8 layers (2026-12-21)

What removed the remaining cost was several changes together
(`measurements/2026-12-20-vla-int4-four-fixes/`, `measurements/2026-12-20-vla-int4-full/`,
`measurements/2026-12-21-vla-int4-onnx-dig/`). On the two tasks int4 lost most, `libero_spatial` 7
and `libero_goal` 7, 80 episodes, where the float policy completed 72:

| int4 | LiteRT | ONNX |
|---|---|---|
| GPTQ, frames drawn over episodes without regard to the task | 24 | 25 |
| frames drawn evenly over the tasks | 37 | 53 |
| and layer after layer (sequential), scaled weights kept on GPTQ's grid | 45 | 61 |
| and the vision encoder, text layers 0-7 and three projections at int8 | 70 | |

The first draw had frames of 21 of LIBERO's 40 tasks. Over all 40 tasks and 400 episodes the last
row completed 0.8450 in LiteRT and 0.8400 in ONNX, against 0.8350 for the float policy
(MEASUREMENTS.md, *int4 with int8 layers*).

The converter's scaled weights (1/√8 on the vision q and k, √960 on the connector) are now written
back as GPTQ's integers with the block scales multiplied (`rescale_off_grid`). The int8 layers are
found in the float file by value: equal, a constant times the torch weight, or each input column
scaled, which is how the vision layers come out when their norms were not folded in torch first.
Since 2026-12-30 neither `int4` keeps any of these layers at 8 bits: in LiteRT
(dynamic_wi4b32_fc4_emb8_afp32, above) GPTQ also computes the channelwise weights, on one bf16
scale a row with integers in [-7, 7], the grid litert-quantizer's min-max channelwise int4 reads
back unchanged (`gptq_core.gptq_rows`); in ONNX every MatMul is a 4-bit `MatMulNBits`, the 720-wide
weights padded with zero columns to whole blocks of 32, and the token table int8 by rows. The
rows above are the files of the earlier layout.

### int4 tuned on a GPU (2026-12-21)

What GPTQ leaves in a four-bit SmolVLA is not integers in the wrong place but gains and offsets:
tuning the scales, a bias per output and the norms against the float policy's own actions, with
every integer fixed, brings the actions nearer than sequential GPTQ does. Mean |action − float| over
the first 10 steps of a chunk, 100 frames of episodes neither GPTQ nor the tuning fitted on (they
chose the step the tuned rows stop at), ONNX's grids:

| weights | distance |
|---|---|
| blocks of 32, symmetric, GPTQ | 0.0570 |
| blocks of 32, zero points | 0.0491 |
| blocks of 16, zero points | 0.0410 |
| blocks of 32, symmetric, tuned | 0.0444 |
| blocks of 16, zero points, tuned 160 steps | 0.0353 |
| and 240 more at half the rate | 0.0316 |

A learning rate of 4e-4 diverged (0.0609 at step 60). The symmetric tuned file completed 0.8075 of
400 LIBERO episodes in ONNX, the last row 0.8400, the float policy 0.8350. LiteRT holds no zero
points and no blocks of 16; its symmetric tuned file, in training with its int8 activations, completed
0.8425 (`measurements/2026-12-20-vla-int4-full/`, `measurements/2026-12-21-vla-int4-onnx-b16/`).

`vla_int4_tune.TUNE_SOURCE` is that tuning, in both export scripts. The tuned policy is exported
again, so its new biases are the exporter's own, and in LiteRT a maximum no value reaches follows
each norm that feeds a linear layer, or the converter folds the norm into the weight and takes it
off its grid. A micro-batch of 4 frames peaked at 25.5 GB on a Mac's GPU, of 2 at 16.4 and of 1 at
13.0; the gradients are the same sum.

## GR00T N1.7

`litetune convert litertlm --model <GR00T N1.7 policy> --recipe ... --output-dir C` takes the GR00T
path when `--model` is a LeRobot policy directory of type `groot` (or a tune output naming it), with
no flag of its own (`vla_groot`). It runs in the `vla-groot` environment: lerobot 0.7.1 with its
`groot` extra, torch 2.14.1, transformers 5.22.2, diffusers 0.39.0, litert-torch 0.11.1,
litert-quantizer 0.12.0, ai-edge-litert 2.4.1 (huggingface-hub 1.33.0: diffusers 0.39 needs
`<2.0`, which is why this is not the `vla-litert-export` environment). The policy is three models in
a row, so the export is four graphs per recipe, each audited, each compared with LeRobot's own
module, and the four chained against `predict_action_chunk`:

- `embed.tflite`: the token embedding, ids (1, 256) int32 to (1, 256, 2048), one EMBEDDING_LOOKUP.
- `vision.tflite`: the Qwen3-VL vision tower on one observation's patches (1, 512, 1536 for two
  256x256 cameras) to the merged image features and the three deepstack features, (1, 128, 2048) each.
- `llm.tflite`: the language model's 16 layers on the prompt right-padded to 256 tokens, the image
  features and deepstack put in at the image tokens' positions, to the 16th layer's output before
  the final norm, which is what the action head reads.
- `head.tflite`: vlln, VL self-attention, the embodiment's state encoder, the four Euler steps
  through the 32-layer DiT and the action decoder, to (1, 40, 132).

The host does LeRobot's preprocessing (`policy_preprocessor.json` and its state file sit beside the
graphs), pads the ids with the pad token (151643), continues the three M-RoPE position rows past the
prompt and gives the head a key mask; `convert.json`'s `interface` writes each graph's inputs by
role, the width, the prompt template, the image token positions ([4, 68) and [70, 134)) and the
embodiment the head was cut to (`libero_sim`, id 2). The width is 256, a choice: LeRobot pads
nothing for one observation, and the probe's LIBERO-Spatial prompts were 152 to 156 tokens. Padding is exact
because the causal mask hides the pads from the prompt and the head gets a key mask (the probe:
padding to 256 moved actions by 1.8e-7 with it, up to 0.073 without). The preprocessor's tokenizer
is `nvidia/Cosmos-Reason2-2B` on the Hub, fetched by LeRobot, not copied into the folder.

Loading: a fine-tuned GR00T policy's `base_model_path` names an absolute cache path on its
training machine (as the LIBERO checkpoint's does), and GrootPolicy reads that base first. Every
GR00T script builds the model from LeRobot's own N1.7 defaults instead and loads every weight from
the policy's `model.safetensors` with `strict=True`; bfloat16 autocast is off for the reference.

Fourteen rewrites (`vla_groot.PATCHES`) are the probe's (2026-12-10), in the form the Metal GPU
needed, one file for every backend. Run 2026-12-11 on an Apple M5 Pro (one LiteRT CPU thread, litetune's
choice on a CPU with SME2), `nvidia/gr00t17-lerobot-libero_spatial-640`, through the CLI, 4 seeded observations (random
images and state, instructions of seeded words through the policy's own preprocessor, prompts 141 to
150 tokens), the same noise. What the rewrites changed in torch, against LeRobot's modules: embed 0,
vision max 1.1e-3 (mean 2.2e-6, mean |output| 0.31), llm max 3.1e-4 (mean 7.9e-6, mean |output|
2.35), head max 7.9e-6 (mean 5.5e-8). Float conversion: embed 3 s, vision 37 s, llm 72 s, head 172 s;
the whole script with four recipes 569 s at 35 GB peak memory.

Each graph in LiteRT on the CPU against LeRobot's module on the same inputs, max / mean |Δ|:

| recipe | files | embed | vision | llm | head |
|---|---|---|---|---|---|
| fp32 | 10.67 GB | 0 / 0 | 3.0e-4 / 2.0e-6 | 7.8e-3 / 8.1e-6 | 5.3e-6 / 7.4e-8 |
| fp16 (weight_only_wf16_fc_afp32) | 5.97 GB | 0 / 0 | 5.4e-4 / 2.0e-6 | 5.8e-4 / 8.2e-6 | 2.6e-3 / 2.2e-5 |
| int8 (dynamic_wi8_flat16_afp32) | 3.17 GB | 5.4e-4 / 1.9e-4 | 3.26 / 0.024 | 170 / 0.31 | 0.28 / 1.9e-3 |
| int4 (dynamic_wi4b32_fb8_emb8_afp32) | 1.66 GB | 5.4e-4 / 1.9e-4 | 8.62 / 0.12 | 821 / 0.83 | 1.41 / 0.014 |

The four chained (host glue as convert.json says) against LeRobot's `predict_action_chunk`, over the
chunk it returns (16 x 7, normalised; mean |action| 0.208), and in robot units after the
postprocessor:

| recipe | max \|Δ\| | mean \|Δ\| | robot units max / mean | one call on the CPU, vision + llm + head (embed under 2 ms) |
|---|---|---|---|---|
| fp32 | 8.8e-5 | 9.1e-7 | 4.0e-6 / 3.2e-7 | 0.30 + 0.31 + 0.57 s |
| fp16 | 2.5e-3 | 4.5e-5 | 1.6e-4 / 1.8e-5 | 0.29 + 0.30 + 0.58 s |
| int8 | 1.36 | 0.019 | 2.0 / 0.016 | 0.25 + 0.19 + 0.30 s |
| int4 | 1.74 | 0.035 | 2.0 / 0.025 | 1.36 + 1.60 + 1.82 s |

A robot-units max of 2.0 is the LIBERO gripper decode (`-sign(2g - 1)`) flipping on a step. The
fp16 embed table stays float32 (the VLA fp16 recipe has no rule for the lookup, as on SmolVLA); the
audit checks each graph against the rule that covers its ops, so int4's table is int8 (emb8).

int4 needed one more generated rule. The VLA int4 stopped in the CPU compile of the vision graph:
"unsupported scale value (0.000000) in channel 50880 for INT4 tensor" (XNNPACK). One vision MLP
weight (4096x1024) has 32 blocks whose largest |w| is down to 1.9e-12, and ai-edge-quantizer writes
block scales in float16, where they become 0. GR00T's int4 therefore also writes int8 channelwise
every fully connected weight with a block whose scale would round to 0 in float16 (read off the
float graph's weights): one weight in the vision tower, none elsewhere. SmolVLA's int4 is unchanged.
Since 2026-12-30 that weight is int4 with one scale per output channel, stored as float32, and
so is every weight whose input a block of 32 does not divide (dynamic_wi4b32_fc4_emb8_afp32).

`convert onnx` of a GR00T policy (`vla_groot_onnx`, 2026-12-17) follows NVIDIA's own N1.7 export
(Isaac-GR00T `scripts/deployment/trt/export_onnx_n1d7.py`) in where it cuts, taking LeRobot's policy
instead of an Isaac-GR00T checkpoint: five graphs split by call frequency. `embed`, `vision` and
`llm` are the LiteRT path's modules (the same rewrites, exported with `torch.onnx.export(dynamo=True,
opset_version=18)`); the action head is split into `head_prefix` (vlln, the VL self-attention with
the key mask, the state encoder, and each of the 16 cross-attention blocks' keys and values over
the VL features with its additive key bias, text or image tokens as AlternateVLDiT alternates
them) and `head_step` (the action encoder, the DiT, the action decoder: one step's velocity). Where
it departs from NVIDIA: the timestep embedding and AdaLN modulations stay in `head_step` (NVIDIA
precomputes them for four steps), so the host chooses the step count; `embed` is a graph (NVIDIA
keeps `embed_tokens` in PyTorch); everything is exported in float32 and quantized by ONNX Runtime's
tools, fp32, fp16 (weights only), int8 and int4 (weight-only `MatMulNBits`, 8 and 4 bits, block 32,
on each graph with its constant Transposes folded and its constant Gemms made MatMuls), where
NVIDIA's are bf16, fp8 and nvfp4 TensorRT engines. The first int8 was `quantize_dynamic`, whose
run-time activation quantization moved the chained actions to a cosine of 0.934 (every weight was
quantized: GR00T's export reads none through a Transpose, the defect found on SmolVLA's); weight-
only 8-bit brought it to 0.995. Every graph
keeps its weights in `<graph>.onnx.data`. The head split against LeRobot's `get_action` on a random
N1.7 head (4 DiT blocks) agrees to float rounding (`test_the_head_split_is_lerobots_action_head`);
on `nvidia/gr00t17-lerobot-libero_spatial-640` the head with the host's loop moved the actions by
2.0e-6 at most in torch, and the five graphs in ONNX Runtime matched `predict_action_chunk` within
3.9e-5 (cosine 1.0000000; NVIDIA's bf16 TensorRT pipeline reports 0.999972). The rest is in
MEASUREMENTS.md, *GR00T N1.7 as ONNX*. Two things the first runs found: `quantize_dynamic` writes a
Gather's table uint8 behind a DequantizeLinear, not int8 behind a MatMulInteger, so the embed graph
has its own audit rule; and onnx refuses to read external data with more than one hard link, so a
published fp32 folder holds copies of the float files, not links.

### Verify

`prepare` reads LeRobot dataset v3.0 only, and the dataset the LIBERO checkpoint was trained on,
`IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot` (commit bf14d625), is v2.1 on the Hub. It was
converted locally with LeRobot's own `python -m lerobot.scripts.convert_dataset_v21_to_v30
--repo-id=... --root=<copy> --push-to-hub=false` (6 s), then `litetune prepare --data <copy>`: 342
train and 90 held-out episodes over 10 tasks. The checkpoint was trained on every episode, so the
held-out frames are not unseen. verify reads this dataset as LIBERO by its features (state 8,
action 7, cameras `image` and `wrist_image`), checks the split's tasks against LIBERO's, and runs
the suites they come from (libero_spatial here); a LIBERO Hub dataset still runs all four.

`litetune verify --model C/<recipe> --reference <policy> --data split.json --scorer action
--limit 2` recognises the folder by its graphs and runs `vla_groot.OFFLINE_SCRIPT` in `vla-groot`:
LeRobot's `predict_action_chunk` on each held-out frame, once with `GR00TN17.get_action` LeRobot's and
once answered by the four graphs, same noise. On the Apple M5 Pro, fp32, CPU, 2 episodes, 18
chunks: mean |Δ| 7.3e-7, max 8.2e-5 normalised (robot units 4.3e-7 / 1.6e-5); per call vision
0.28 s, llm 0.27 s, head 0.37 s on one thread; 41.6 GB peak (the torch reference and the graphs at
once). The four recipes offline on a 64-vCPU x86-64 host (LiteRT on 64 CPU threads) are in
MEASUREMENTS.md, *A robot policy: GR00T N1.7 in LIBERO*.

What the GPU did on the probe's own files (2026-12-10,
the same rewrites, a width of 192, ten real LIBERO-Spatial frames, `enforce_f32`): all three graphs
fully accelerated, end to end against LeRobot max |Δ| 8.7e-6 in float32 (vision 0.064 s, llm
0.054 s, head 0.148 s per call), and float16 weights 1.4e-4; plain dynamic int8 of the vision and
the head was refused by the delegate ("Failed to modify graph with delegate"), which is what the VLA
int8's float16 rule is for.

`verify --backend gpu` on the Mac (2026-12-12, the four recipes converted again with this code):
every graph of every recipe fully accelerated, offline |Δ| beside the CPU's (MEASUREMENTS.md, *The
same graphs on a Mac*). Sharing is on for every graph with no float embedding table
(`no_float_embedding_table`): vision, llm and head always, embed in int8 and int4. A first rule,
sharing only where every table is int8 (so never on a graph with no table), left int4's vision,
llm and head without it, and the Metal delegate died building them: SIGSEGV for each, one compile
of the head spinning in an absl hash table for ten minutes, and under Guard Malloc
(`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib MALLOC_STRICT_SIZE=1`) the vision graph stops on
a write past an allocation in `RearrangeWeightsInt8AsUint4` under
`GpuModelBuilder::FullyConnected(FullyConnectedInt4Attributes)`, the same overflow SmolVLA's
blockwise int4 hit (section "Quantized files on the Metal GPU"). With sharing each compiles clean
and runs. fp32, fp16 and int8's vision, llm and head give the same outputs with and without
sharing on seeded random inputs; fp32's float32 embed aborts with it (SIGABRT), as SmolVLA's float
table did.

The closed loop serves GR00TN17.get_action from the graphs on the candidate side, loads both sides
with the defaults loader, runs the reference without bfloat16 autocast, maps LIBERO's wrist camera
(`image2`) onto the policy's `wrist_image`, renders at the 256 x 256 the checkpoint's config.json
declares ([256, 256, 3]; lerobot-eval is shown the cameras channels first), and counts a task's
prompt by running the preprocessor on a blank observation with its instruction; it runs in
`vla-groot-sim` (Linux x86-64). Each episode's noise is drawn per episode as SmolVLA's is
(`seed_groot_noise`: GR00T draws it through `flow_matching.sample_noise` as `groot_n1_7` imports
it, which the script replaces; the candidate's get_action draws through the same name), and the
reference key digests `GROOT_CLOSED_LOOP_SCRIPT`, so GR00T's reference never answers for
SmolVLA's. A GR00T child holds the whole float32 policy, so each side runs at most as many children
as its memory holds (`memory_children`: 1.3x the weights file on the GPU and in RAM, plus 2.4x the
graphs for the candidate, from the 41.6 GB peak above), and the task listing plans the reference's
threads with the same bound, for each number of tasks the loop can run, since the suites are
narrowed to those the split covers after the listing. The memory is the host's or a container's
cgroup limit, whichever is lower. GR00T's processor model (`nvidia/Cosmos-Reason2-2B`, which
LeRobot fetches from the Hub by name) is resolved to one commit by the listing, built from that
commit on both sides (`groot_pin_processor`) and recorded in the reference key. Each side reports
how many noise draws went through the per-episode sampler, and a side that reports none fails the
closed loop. The reference runs on the candidate's device class (`reference_device_for`): the
CPU for a CPU candidate, CUDA for a GPU one, and a cached reference from the other class is not
reused. On SmolVLA the same CPU candidates met a float reference that succeeded in 0.8500 of
400 episodes on an A100 and 0.8200 on the CPU, which turned fp32's and int8's costs from resolved
to unresolved; the cause was not isolated (TF32 off, cuDNN benchmark mode on).

On 2026-12-13, with the per-episode noise, the pinned processor and the reference on the
candidates' device class (a development build of this change, one 64-vCPU host with 512 GB, ten processes of six threads a
side): reference on the CPU 0.93, fp32, fp16, int8 and int4 0.94 each, no cost resolved; the
reference side took 1,148 s. The same fp32, int8 and int4 candidates (an earlier development build, a 32-vCPU host)
against an A100 reference: 0.95, every candidate episode the same. fp16 did not run there: one of
the side's eight child processes was killed (exit -9) while loading the policy, before any
episode; no kernel log was collected.

The closed loop first ran on 2026-12-11, libero_spatial, 100 episodes per side, the reference on an A100
and the candidates on a 32-vCPU host: fp32, int8 and int4 cost nothing that resolves
(MEASUREMENTS.md). That build drew the noise once per process and keyed the reference cache with
the first key version; its int4 had no single-block rule, which selects no weight of this policy
(the per-weight audit of the old int4 graphs counts none), and the per-weight audit, run since on
those files, passes all sixteen graphs.

### Tune

`litetune tune --model <local GR00T policy dir> --data D/split.json` runs `lerobot-train` in
`vla-groot` through GR00T's loader, with GrootConfig's defaults: batch 32, learning rate 1e-4 (for
`--method lora` too), cosine to zero after a 5% warmup (`--policy.max_steps` is the run's steps), 10,000 steps
(`GrootConfig.max_steps`). `full` trains what the policy's config sets (projector, DiT, vlln; language
model and vision tower frozen). `--method lora` is LeRobot's PEFT with explicit targets, GrootPolicy
having none: the attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) of the DiT's 32 blocks
and the VL self-attention's 4. The embodiment tables (state encoder, action encoder and decoder) are
`CategorySpecificLinear` parameters, not `nn.Linear`, so LoRA leaves them as they are: it suits an
embodiment the policy already has, and a new robot needs `full`. A Hub id is refused for GR00T; the
policy is trained from a local directory. NVIDIA trained this checkpoint at batch 640 for 20,000
steps (its train_config.json).

First run (2026-12-17, one A100 40 GB, `--method lora` from `nvidia/gr00t17-lerobot-libero_spatial-640`
on its own LIBERO-Spatial split, 342 training episodes): 30.4M trainable parameters of 3.17B,
19.4 GB of GPU memory at batch 32 by LeRobot's count, 1.5 steps a second, 10,000 steps in 6,661 s.
The LoRA learning rate was then SmolVLA's, 1e-3: the loss went from 0.013 at step 200 to 1.24 by
step 800 and to nan from about step 2,200, every adapter tensor non-finite, and `tune` reported a
merge that changed nothing (a nan delta compared as no change). At 1e-4 the same run ended at a
loss of 0.009 and merged into 144 of the policy's 1,031 tensors. So GR00T's LoRA rate is now
GrootConfig's 1e-4, a nan last loss fails the training check, and a merge holding non-finite values
fails the policy check.

What the GPU machine needs, in order: the `vla-groot` environment on Linux x86-64 with CUDA (torch
2.14.1's wheels), Hugging Face access to `nvidia/Cosmos-Reason2-2B` (gated) for the preprocessor's
tokenizer, the policy as a local directory, the dataset converted to v3.0 as above; then `tune`,
`convert litertlm` of the tuned policy and `verify` (offline and the LIBERO closed loop, which also
needs `vla-groot-sim` and EGL or OSMesa as `vla-sim` does).

## π0.5

`litetune convert litertlm --model <π0.5 policy>` and `convert onnx --model <π0.5 policy>` take the
π0.5 path when `--model` is a LeRobot policy directory of type `pi05` (or a tune output naming it),
with no flag of their own (`vla_pi05`, `vla_pi05_onnx`). Both run in the `vla-pi05` environment:
lerobot 0.7.1 with its `pi`, `peft` and `dataset` extras and the litert-torch export pins of
`vla-litert-export` (torch 2.14.1, transformers 5.22.2, litert-torch 0.11.1, litert-quantizer
0.12.0, ai-edge-litert 2.4.1), with onnx 1.24.0, onnxscript 0.7.2 and ONNX Runtime 1.32.0. The
policy is PaliGemma (SigLIP, 27 layers, and Gemma 2B, 18 layers) and a Gemma 300M action expert
that reads the prefix's cached keys and values (lerobot 0.7.1 `policies/pi05/modeling_pi05.py`,
`sample_actions`), so the graphs cut it where LeRobot's inference does:

- `embed`: the token embedding, ids (1, 200) to (1, 200, 2048), times Gemma's embed scale.
- `vision`: SigLIP and the projector on one camera's (1, 3, 224, 224) image in [-1, 1], to its 256
  image tokens; called once per present camera.
- `prefix`: Gemma 2B on the prefix (3 × 256 image tokens and 200 prompt tokens, 968), its pad mask
  and positions, to every layer's keys and values after the rotary embedding, (18, 968, 256) each.
- `head` (LiteRT): the action expert on those keys and values, the ten Euler steps unrolled, to the
  (1, 50, 32) chunk; `step` (ONNX): one denoising step, the host running the ten.

The rewrites (`vla_pi05.PATCHES`, in the export process only): a strict load (litetune
converts the checkpoint's keys with LeRobot's own function and loads them with `strict=True` under
transformers' `no_init_weights`, so every weight is the checkpoint's), the cache as tensors, the 4-D masks from the
pad mask, attention without a 5-D expand, the time embedding's frequencies as constants (LeRobot
computes them in float64), the Euler loop unrolled, and the empty camera not encoded. LeRobot runs
the vision tower on a -1 image for each empty camera and then masks its tokens out of every
attention; the host feeds zeros and skips the call, and convert measures what that changes (0 on
the four probes). The prompt is LeRobot's: the task, then the state's 256 bins, then
`Action: `. LeRobot's tokenizer step cuts a prompt at `tokenizer_max_length` without saying so;
every litetune script that preprocesses takes prompts up to that length whole.

LiteRT's int4 is GR00T's selection (`vla_groot.generated`), its weights computed by GPTQ over the
graphs (2026-12-30, below), with int8
channelwise for a fully connected weight whose input a block of 32 does not divide (SigLIP's MLP
down projections, 4,304 wide) and for one with a block whose int4 scale would be 0 in float16, and
int4 with one scale per channel for a weight one block wide. ONNX's int8 and int4 are GR00T's
`MatMulNBits` recipes; ONNX Runtime 1.32.0's quantizer pads the 4,304 input to whole blocks of 32
(`matmul_nbits_quantizer.py`). The embedding table is int8 with one scale per hidden column
(`vla_pi05_onnx.table_int8`), where GR00T's `quantize_dynamic` of the Gather gives the whole table
one scale (the chained results in MEASUREMENTS.md, *A robot policy: π0.5 in LIBERO*).

`verify --backend gpu` runs the LiteRT graphs as GR00T's run (`vla_pi05_verify.Pi05Candidate`):
CompiledModel's GPU accelerator alone, float32 activations (`enforce_f32`), on a Mac constant
tensor sharing for every graph but an fp32 or fp16 `embed` (`no_float_embedding_table`), every
graph fully accelerated. On Linux sharing is off (`vla_litert.gpu_sharing`,
google-ai-edge/LiteRT#13533), and every graph compiles fully accelerated, int4's with its
quantized fully connected ops given a rank-2 input: `vla_pi05.RANK2_FC_SOURCE` puts a RESHAPE
before each FULLY_CONNECTED with quantized weights, a rank-3 input and a rank-2 output, the
weights byte for byte and the CPU's outputs bit for bit (google-ai-edge/LiteRT#12496). `verify`
on Linux's GPU reads each graph's int4 ops before it opens one (`pi05_rank3_int4_fc`). Without
sharing each graph compiles its own weights, so the offline comparison computes every reference
first, frees the policy, and runs the graphs one at a time, every sample through each
(`Pi05Candidate.run_all`, the same chunks bit for bit as the four run together, on a Mac's Metal
GPU too); every recipe verified so on the L4 (MEASUREMENTS.md *π0.5 on Linux: LiteRT's GPU
accelerator*). The closed loop holds all four graphs at every step beside the policy, so on
Linux's GPU it plans them from each graph's peak compiled alone on the L4
(`vla_pi05_verify.LINUX_LITERT_GPU_PEAKS`) plus the float policy, against the machine's memory,
and records the plan (`linux_litert_gpu_plan`).

`vla_pi05_script.ExpertStep` extends the pad mask with ones before the arithmetic and keeps the
attention output and its gate two-dimensional, the same values element by element, held to
LeRobot's bias by a torch test; the ONNX step shares the code. With the ten steps unrolled each
step's gate is a constant, and the converter's FuseFullyConnectedAndMul (TensorFlow's
`optimize_pass.cc`) would fold a constant multiply of the same rank into the fully connected
weight before it, one copy per step; `_gated` clamps the projection to ±3e38 first (`GATE_CLAMP`), which changes
only a value beyond 3e38, so the multiply stays apart. The ONNX
graphs run on onnxruntime's WebGPU plugin provider (onnxruntime-ep-webgpu 0.6.0, in `vla-pi05`)
off Linux, and on its CUDA provider on Linux (`vla-pi05-cuda`, which swaps onnxruntime for
onnxruntime-gpu 1.32.0) with its TF32 off (`PI05_PROVIDER_OPTIONS`, read back from each session and
held in the run's record: onnxruntime defaults it on, `cuda_execution_provider_info.h:90-91` at
v1.32.0), the CPU fallback off and each graph's first run profiled: on WebGPU and on CUDA every
operator runs on the GPU provider. The device lookup and the profile reading are
`ort_gpu.ORT_GPU_SOURCE`, which bge-small-en-v1.5's ONNX engine includes too.

### Measured

What was measured on `lerobot/pi05_libero_finetuned_v044` is in MEASUREMENTS.md, *A robot policy:
π0.5 in LIBERO*: each graph against what LeRobot computed on the same seeded observations and the
four chained against `predict_action_chunk` with the same noise, for every recipe of both
formats; offline `verify` of every recipe on held-out LIBERO episodes; two changes to the expert
step that the fp32 gate catches; the LoRA plan built as `lerobot-train` builds it; and LiteRT and
ONNX int8 in LIBERO's closed loop, both sides taking 10 of each chunk's 50 actions (LeRobot's
LIBERO setting for π0.5).

A closed-loop process runs one lerobot-eval per suite it holds (lerobot 0.7.1
`scripts/lerobot_eval.py`, `eval_main`); a π0.5 process builds the policy once for all its suites
(`pi05_policy_once`). `tune` runs with torch.compile off, and has trained v044 with LoRA on one
GPU; the tuned policy converted to both formats and verified offline (MEASUREMENTS.md, *A π0.5
tuned by litetune from `lerobot/pi05_libero_finetuned_v044`*).

The LoRA schedule is PI05Config's, 1,000 warmup steps and the cosine decay over the whole run, not
the checkpoint's own `scheduler_decay_steps` 6,000: LeRobot's
`CosineDecayWithWarmupSchedulerConfig.build`, given each for 30,000 steps, holds the rate at its
floor of 2.5e-6 for none of the run's steps with litetune's and for 24,000 with the checkpoint's.
The rate, 2.5e-5 to 2.5e-6, is openpi's for its LoRA config `pi0_libero_low_mem_finetune` (openpi
`215abfb2`, `src/openpi/training/config.py` and `optimizer.py`, `CosineDecaySchedule`).

`tune` merges a π0.5 adapter into a float32 build of the base and writes the policy in the base's
own file layout (`vla_tune.write_in_base_layout`), each of the base file's names matched to the
policy's as LeRobot loads it (`pi05_state_name`): every tensor the adapter left alone is the
base's `model.safetensors` tensor byte for byte, each adapted one float32. LeRobot builds v044 in
bfloat16 and PEFT adds the update in the weight's dtype (peft 0.22.0 `tuners/lora/layer.py`,
`merge`); in float32 the 401-step adapter's 40 updates are kept within float32's rounding
(`merge_change`). For v044 that file is 7.56 GB. The written config.json asks for float32: LeRobot's `from_pretrained` builds the policy in its
config's dtype, and in v044's bfloat16 it would round the update away again on load.

### GPTQ over π0.5's and GR00T's graphs (2026-12-30)

`convert litertlm --recipe int4` of π0.5 and GR00T N1.7 computes the linear weights by GPTQ
stage by stage over the graph modules the export writes (`vla_litert.GRAPHS_GPTQ_SOURCE`):
the calibration frames are recorded once through `predict_action_chunk`, then each graph's
layers are measured on the inputs the chain feeds that graph, computed by the graphs before it
with their weights already on the grid. π0.5's prefix layers and GR00T's vision and language
blocks are modules of their own (`prefix_graph`'s `Layer`, `vision_graph`'s and `llm_graph`'s
`Block`), so `sequential_gptq` replays them one by one; the action heads run whole for each
group, every Euler step reading the group. A weight whose block of 32 would get a float16 scale
of zero after GPTQ is computed again on one scale a row, the grid GR00T's generated rule writes
for it. The policy's weights are not copied for a restore: the float graphs are written first,
and a GPTQ step that fails is `gptq_unfinished`, with its reason: int4 is not published.

A policy that is not a `tune` output calibrates on the training episodes of the split `prepare`
writes by default for the Hub dataset its `train_config.json` names (`with_training_split`; its
`dataset.root` is not followed); the
split's file is removed once read, and the report records it by name and digest. When the
dataset is named and no split comes of it, int4 is not written (`int4_refusal`, with prepare's
outcome) and the run's other recipes are; a policy that names none gets no int4 either.

### GPTQ over π0.5's and GR00T's ONNX graphs (2026-12-31)

`convert onnx --recipe int4` of π0.5 and GR00T runs the same stage-by-stage GPTQ
(`graphs_gptq`) with the ONNX grid as its quantise step (`vla_groot_onnx.ONNX_INT4_SOURCE`,
`onnx_group`): symmetric blocks of 32, the Hessian padded to whole blocks with the real
columns' mean on the padded diagonal (SmolVLA's `padded_hessian`), one inverse a group. The
stages are the ONNX graphs: π0.5's vision, prefix and step (`pi05_onnx_stages`), GR00T's
vision, llm, head_prefix and head_step (`groot_onnx_stages`). The prefix and the language model
read the rows of the recipe's own 8-bit embed graph through ONNX Runtime (`quantized_embed`),
as the chain feeds them. The step graph's items are every Euler step of every frame (10 a frame
for π0.5, 4 for GR00T, over up to 256 frames), each step's x computed by the float step graph on the quantized
keys and values, which are kept on disk (`ArrayStore`) and read back once a frame. GR00T's
head_split and vision patch embedding hold their weights as `matmul_layer`s (x @ kn + b, the
ops the graphs had), so the embodiment's slice of `W` and the patch weights are GPTQ targets
(`kn_linear`, `graph_linears`). The keys of the float weights are taken before GPTQ; each folded
graph's weight finds its layer by value (`each_layer`) and is packed from GPTQ's integers
(`int4_graph`), then the file is read back (`int4_held`).

ONNX Runtime 1.32's own `matmul_nbits_quantizer` GPTQ (`GPTQWeightOnlyQuantConfig`, through
neural_compressor's `gptq_quantize`) was read first: it takes every MatMul's input of one graph
from the float graph's activations, so a graph is not calibrated on the quantized graphs before
it and every input is held at once; the torch path shared with `convert litertlm` was kept.

