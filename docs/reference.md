# Reference

## Install in detail

**Linux, macOS on Apple Silicon or Windows on x64**, Python 3.12 — with
an LLM's `convert litertlm` needing Linux x86_64 or an Apple Silicon Mac, for the reason below,
and a robot policy's stages on Linux, and `prepare` of rows with a video on Linux and macOS, `ffmpeg`; which stages take a newer Python is below
([Python versions](#python-versions)).
The pinned wheels set the minimums. On Linux: glibc 2.27 for `convert litertlm`
and `towers` (`litert-lm-api` and `litert-converter` are `manylinux_2_27`), and 2.28 for
`tune` and `verify`, which runs the float reference (`torch` is `manylinux_2_28`), and for
`convert onnx` (`onnxruntime` and `onnxruntime-genai` are `manylinux_2_28`). On macOS: 12 for
`convert litertlm` and `towers` (`litert-lm-api` is `macosx_12_0_arm64`), 14 for `tune` and
`verify` (`torch` is `macosx_14_0_arm64`) and for `convert onnx` (`onnxruntime` is
`macosx_14_0_arm64`). musl Linux, Alpine's, has none of them. Each stage checks, before pip runs, that
every pin it installs publishes a wheel on PyPI that this interpreter accepts —
the whole tag, matched as pip matches it — and refuses by naming the one that
does not: `torch==2.15.0` publishes none for Intel Macs, 32-bit Python or an ARM64
Python on Windows, and the runtime's native library `litert-lm-api` none for the first
two, so no stage that builds an environment runs there, but for `towers` on an ARM64
Python on Windows, which installs the runtime alone. The tag is the interpreter's, not
the machine's: an x64 Python on Windows 11 on Arm, which runs x64 programs under
emulation, is checked as x64 and pip installs `win_amd64` wheels into it, as for
any x64 install; litetune has not been run there. Installing from another index
or a wheelhouse that has a wheel PyPI lacks, set
`LITETUNE_ALLOW_MISSING_WHEELS=1`: the refusal becomes a note, and pip is asked.

### Windows

**The stages that need `litert-torch`'s converter run on Linux x86-64 and macOS arm64: `convert
litertlm` of a language model, of bge-small-en-v1.5, of a Whisper and of SmolVLA, and GR00T N1.7's and π0.5's
`tune`, `convert` and `verify`. Every other stage runs on Windows x64 as well.** `prepare`, `tune`, `verify`
and `bundle` install and run on Windows x64, and so does `convert onnx`
([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)): every pin in those environments has a
wheel that installs there — `win_amd64` for the ones with native code,
`litert-lm-api` included, and `py3-none-any` for the rest. So does `convert litertlm` for an
EmbeddingGemma 2 checkpoint, `--npu PTL|LNL` included (Python 3.12 to 3.14 there),
because its environment does not install `litert-torch`: on a Panther Lake and a
Lunar Lake laptop under Windows 11 with Python 3.12, `convert litertlm --weights int8 --npu`
wrote a text checkpoint's file
([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags));
a run without `--npu`, or of an image checkpoint, has not been made there.
Those stages cannot: their environments (`export`, which the `convert litertlm` of bge-small-en-v1.5 and of a Whisper use too,
`vla-litert-export`, `vla-groot` and `vla-pi05`) install `litert-torch`'s converter,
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
`torch==2.15.0` is marked `platform_system == "Linux"`, so the wheel PyPI serves
Windows is the CPU build. `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu132`
reaches the stage install and gets you the CUDA one — after `litetune env
--clean`, because an environment's identity is a hash of the interpreter and
the pins, which an index does not change, so a cached CPU environment would be
reused in silence. Either way the run records what it got: `device` and
`cuda_build` are in the training metrics.

### Python versions

litetune needs Python 3.12 or newer, and every stage runs on 3.12. Each stage builds its
environment from the interpreter you launched, and every stage's environment installs on 3.13
as well. On 3.14 all of them install but four: LIBERO's simulator (`vla-sim`,
`vla-groot-sim` and `vla-pi05-sim`), whose `mujoco==3.3.7` publishes no wheel past 3.13, and `npu-vla`
(`convert litertlm --npu QCS8275` of a SmolVLA policy), whose `numpy==2.2.6` publishes none
either. Past a ceiling the command refuses and names the pin that set it. `convert onnx`
installs on Python 3.12 to 3.14, by the wheels `onnxruntime==1.32.0`, `onnxruntime-genai==0.20.0`
and `numpy==2.5.5` publish. `verify` of its folder needs that runtime and `tune`'s environment
for the float reference, and runs on 3.12 to 3.14 too.

A robot policy's environments (`vla`, `vla-litert-export`, `vla-sim`, GR00T N1.7's
`vla-groot` and `vla-groot-sim`, and π0.5's `vla-pi05` and `vla-pi05-sim`) need Python 3.12 or newer, as LeRobot 0.7.1 does; the two
simulator ones stop at 3.13, for `mujoco`. They have
been built and run on Python 3.12, on macOS on Apple Silicon and on Linux x86-64;
`vla-groot-sim` and `vla-pi05-sim`, LIBERO's simulator, are built on Linux x86-64; `vla-sim` on
Linux x86-64 and, inside a Linux container litetune starts on a Mac, on arm64.

On Linux they also need system packages pip cannot install: `ffmpeg` for `vla`, `vla-groot` and
`vla-pi05` (LeRobot decodes the dataset's video through torchcodec, which loads the system
FFmpeg), and `libegl1`, `libgl1`, `libosmesa6`, `libglib2.0-0` and `ffmpeg` for `vla-sim`,
`vla-groot-sim` and `vla-pi05-sim`.

`prepare` of rows with a video decodes them in `video-frames` (`train-vision` plus
`torchcodec==0.17.0`), which needs an FFmpeg torchcodec can load: on Linux the `ffmpeg`
package, on macOS Homebrew's `ffmpeg`, where torchcodec's wheel looks for it
(`/opt/homebrew/opt/ffmpeg/lib`). Without one, `prepare` stops and says so; it decodes with no
other decoder, since the checkpoint's own video path, which each clip's frames are proved
against, decodes with torchcodec.

### Stage environments

Each of `tune`, `convert litertlm`, `convert onnx`, `verify` and `towers`, and `prepare` of a
LeRobot dataset, builds its environment on first use and caches it, and so does `bundle` for a decision model or a LoRA file, which writes its
section in the export environment. Measured on macOS:

| stage | pulls | size |
|---|---|---|
| `verify` of a `.litertlm` | the runtime (`litert-lm`, `numpy`) for the candidate, and `tune`'s environment for the float reference | **~740 MB** for the two |
| `tune` | `torch`, `transformers`, `peft` | 588 MB |
| `convert litertlm` | the `litert-torch` export toolchain | **1.6 GB** |
| `prepare` with `--tokenizer`, or with `--base-model` of a language model, whose tokenizer it then counts with | `tune`'s environment | as for `tune` |
| `prepare` of rows with a video | `video-frames`: `train-vision` plus `torchcodec` | 1.0 GB |
| `prepare` without either, and `bundle` of any other model | nothing | — |
| `bundle` of a decision model or a LoRA file | the export environment | as for `convert litertlm` |
| `towers` | the runtime environment alone, the candidate's half of `verify`'s | part of `verify`'s |
| `convert onnx` | onnxruntime-genai and the builder's toolchain (`torch`, `transformers`, `onnx`) | not measured |
| `verify` of a `cpu-*` folder | onnxruntime-genai's runtime, plus `tune`'s environment for the reference | not measured |
| `verify` of a `webgpu-*` folder | an environment of its own: the `cpu-*` one's pins plus the `onnxruntime-ep-webgpu` plugin | not measured |
| `verify` of a `cuda-*` folder | an environment of its own: onnxruntime-genai-cuda, onnxruntime-gpu and the CUDA 13 libraries from PyPI, plus `tune`'s for the reference | not measured |

On Linux the training environment is larger: the `torch` wheel pulls its CUDA
dependencies, several hundred megabytes each.

The table lists the main ones. The others: `train-qlora`
(`tune`'s with bitsandbytes, for a base held in 4 bits), `train-vision`,
`train-audio` and `export-vision` (pictures and audio clips), `video-frames` (`prepare` of
rows with a video), `embed-train` (EmbeddingGemma 2 and
bge-small-en-v1.5, and the sentence-transformers reference of a bge-small-en-v1.5 convert) and
`embed-export` (EmbeddingGemma 2; bge-small-en-v1.5 converts in `export` and `onnx-export`), `npu-qualcomm`, `npu-llm`, `npu-vla` and `npu-intel` (`convert litertlm --npu`), and a
robot policy's: `vla` (LeRobot with SmolVLA, ONNX Runtime and ai-edge-litert; `prepare` of a
LeRobot dataset, `tune`, `convert onnx` and the offline half of `verify`), `vla-litert-export`
(`convert litertlm` of a policy) and `vla-sim` (`vla`'s pins with LIBERO and MuJoCo, the closed
loop of `verify`); for GR00T N1.7, `vla-groot` (LeRobot with its `groot` extra, diffusers,
ai-edge-litert and ONNX Runtime: `tune`, `convert litertlm`, `convert onnx` and the offline half of
`verify`) and `vla-groot-sim`
(`vla-groot`'s pins with LIBERO and MuJoCo); for π0.5, `vla-pi05` (LeRobot with its `pi`, `peft`
and `dataset` extras, ai-edge-litert and ONNX Runtime: the same four uses) and `vla-pi05-sim`
(`vla-pi05`'s pins with LIBERO and MuJoCo). A Whisper builds none of its own: `tune` and `verify`'s
reference use `tune`'s environment, `convert litertlm`, `convert tflite` and `verify` of its
LiteRT file the export environment, and its ONNX folders the ONNX ones above; `prepare` of speech rows pulls
nothing.

`litetune env` shows what is on disk and `litetune env --clean` removes it; the
next stage that needs one rebuilds it. Worth knowing because a provision that
died halfway leaves a directory that looks like a working one from the outside,
and because the cache key includes the Python version — running litetune under
two Python versions builds two sets, while two interpreters of the same version
share one.

### Where litetune keeps things

- `LITETUNE_ENV_DIR`: the stage environments. Default `~/.cache/litetune/envs` (under
  `XDG_CACHE_HOME` when set).
- `LITETUNE_CACHE_DIR`: what litetune measured and may reuse. Default `~/.cache/litetune` (under
  `XDG_CACHE_HOME` when set). Inside it:
  `engine-cache/` holds one folder per running `verify`, the cache of every LiteRT-LM engine
  it opens on the CPU, removed when that `verify` ends (a run killed outright can leave its
  folder; delete it). `llm-reference/` holds the float reference's
  generations of an LLM `verify`, one JSON file per key: a complete reference run is written
  there, and a later `verify` with the same key (the digest of every file of the reference
  folder and its subfolders, linked files by what they point at and names starting with a dot
  left out; the prompts and everything else the generation script is given; the script itself;
  the stage environment's pins and the distributions installed in it; the device; the host's
  operating system, CPU, GPUs and name; the variables that set torch's threads, instruction
  sets, CUDA's devices or the MPS watermarks; litetune's version) takes the generations instead
  of running the reference again. Only a local reference folder is cached, and only on a host
  whose CPU, Mac chip or CUDA GPUs could be read. The reference's `engine.reference_cache` in
  the manifest says whether it ran or was reused, under which key and from which file. To run
  a cached reference again, delete its file or point `LITETUNE_CACHE_DIR` elsewhere. An entry
  of its own that cannot be used is replaced by the next complete run; any other file at an
  entry's name is left as it is, and that run is not cached.
  `vla-reference/` holds the float policy's
  side of a VLA closed-loop `verify` in LIBERO, one JSON file per key. A complete reference side
  is written there before the candidate side starts, and a later `verify` with the same key
  (the policy's and processors' digests, the LIBERO protocol and tasks, the rule the policy's
  noise is drawn by, the simulation environment's pins, a digest of LIBERO's asset files, the
  rendering backend and the GL renderer this host reports, the reference's device and, on a CPU,
  the threads each of its processes gets, the closed-loop code) runs the candidate side only. The manifest's `closed_loop.reference_run` says whether the reference
  ran or was reused, from which file, made when and where. litetune never deletes an entry,
  and a link or any other file at an entry's name is left as it is, that run not cached and
  saying so; remove the folder to measure the reference again.
  `onnx-generations/` holds the ids an ONNX `verify` generated, one folder per key, from the end
  of generation until they are decoded into text; decoding them removes the folder. Each folder
  carries `kept.json`: when and on which host the ids were made, by which litetune, and the
  generation's exit status and stderr, which a reuse reports as its own. When the decode does not
  finish, the folder stays and `verify` says where; the next `verify` with the same key (the
  prompts and everything else the generation script is given, every file of the ONNX folder
  except dotfiles -- by content up to 16 MiB, by size and modification time above that -- the
  script itself, the stage environment's pins, and the host) decodes those ids instead of
  generating again, notes it, and records it as `generations_reused` in the backend's manifest.
  Delete the folder to generate again. The decode gets 1800 s plus 2 s a row.
  `stt-int4/` holds a Whisper checkpoint's trained int4 weights, two folders per key: `<key>`,
  the weights a convert exports, and `<key>-qat`, those QAT left before the tuning. The key is
  the checkpoint's weights and `config.json`, its feature extractor's and tokenizer's files,
  the training clips' contents, transcripts and languages, the clips that choose the step and
  fit the tuning, the settings, the language, the training script with the clip code and
  `gptq_core.py` it runs and the constants filled into it, and litetune's version. A
  `convert litertlm`, `convert tflite` or `convert onnx` at int4 that finds `<key>` reads it and
  trains nothing; one that finds only `<key>-qat` runs the tuning on its weights; one that finds
  neither trains both. An entry that cannot be read is trained again and replaced. Its
  `int4.cache` in `convert.json` says which was read, and names a folder it could not write;
  the next convert then does again what that folder would have spared it. A Hub id is not cached. Delete both folders of a key
  (or `stt-int4/`) to train from the start; deleting `<key>` alone keeps QAT's weights.

The reference cache is how a closed loop is split across machines: run `verify` on one machine
until `reference cached at ...` is printed, copy `vla-reference/` to the machine that runs the
candidate, and point `LITETUNE_CACHE_DIR` at its parent there. The reference runs on the
candidate's device class, the CPU for `--backend cpu` and CUDA for `--backend gpu`, and a
reference made on the other class is never reused: a CPU candidate's reference is made on a
CPU, whether or not that machine has a GPU. Both machines must choose the same rendering backend, or
the key differs and the reference runs again: set `MUJOCO_GL=osmesa` on both, and each renders
with OSMesa, the software renderer, without trying EGL. A key that matches no file says so
before the reference side starts ("no cached reference for this key"), so a machine meant to
reuse a reference can be stopped before it runs one.

### What a stage writes into `--output-dir`

Every stage writes only into the folder its `--output-dir` names. That folder may itself be a
link, to keep outputs on another disk: the link is resolved once, when the stage starts, and
the stage works under the folder it points at, which its report names. Anything below that
folder that is a link, or a file where a folder goes, is refused and left as it is; nothing is
written, replaced or removed through it. A stage replaces or removes a file there only when its
record in that folder (`.litetune-prepare-run`, `.litetune-tune-run`, `.litetune-convert-run`,
`.litetune-bundle-run`) lists the file with the bytes it wrote, or, for a report of its own,
when the file names the stage's schema; any other file, folder or link at a name the stage
writes is kept, and the stage says so. A folder a stage works in -- GPTQ's checkpoint and
reports under `_litetune-int4-gptq`, an adapter being written -- is a new one of the run's own,
so an earlier run's is never reused or removed.

## Which runtime each version measures on

A number from `verify` belongs to the runtime *and* the CPU that produced it --
its model name and its instruction-set features together. On one CPU model litert-lm 0.17.1 and 0.16.1 gave the same per-token scores on
1 of 36 prompt-bundle scorings, and one runtime on an Intel and an AMD server CPU
on none, while
each runtime on one CPU model reproduced every score to the bit -- 0.17.1 on the
Intel model with 1, 4, 8, 16 or 32 threads alike ([MEASUREMENTS.md](../MEASUREMENTS.md#which-runtime-a-number-was-taken-on)).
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
twin, an embedding model's engines, text and tool generation, and the rendering
check. The manifest records the threads used, the threads asked for and why,
and says so in its limitations; what one thread changes in generated text was
not measured. Off such a CPU nothing changes.

A robot policy's `verify` uses the CPU in two ways. Its offline comparison is one process that
runs torch's float policy and then the export on each chunk, and without `--threads` each of
them gets four threads (fewer on a machine with fewer CPUs): given every CPU, the export's
runtime ran that part slower, not faster. The closed loop shares every CPU of the machine among
its simulator processes. `--threads` sets both counts. The manifest's `threads` records what
each half was given, and `offline.threads` what each side of the offline comparison ran with.

Which runtime and toolchain every release pinned, from 0.1.0 on, and which release
to install to reproduce a published number, are in MEASUREMENTS.md under
[Which runtime each release pins](../MEASUREMENTS.md#which-runtime-each-release-pins).

## Which device each stage uses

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
A Whisper's int4 training is the exception: `convert` resolves its device as
`tune` does, in the same order and by the same `LITETUNE_DEVICE`, and runs it on
`mps` under `tune`'s memory policy. Where that policy is refused, a convert that
finds the trained weights cached exports them; one that would have to train
stops before the export. Where the device probe gives no answer, the training
runs on CUDA or the CPU, never on `mps`.
`convert onnx` builds a language model's folders, one per execution provider, CPU, CUDA and
WebGPU, and bge-small-en-v1.5's graph, one per precision for both its providers, and needs no
GPU to build any of them. The exception on both is `--recipe int4-tuned`, whose
tuning step runs on CUDA or a Mac's GPU, with free memory for the float language model (and
memory on the machine for the whole float model); without one the recipe is refused before
anything runs
([int4-tuned](formats.md#int4-tuned-gptqs-int4-tuned-on-a-gpu)).
Set `LITETUNE_DEVICE=cpu` in the shell
you launch from to put `tune` and the reference on the CPU whatever the
machine has; `int4-tuned` is then refused. Unset, or `auto`, is the order above; any other value is refused
before anything runs, and when the device came from the variable the report
says so among its limitations, beside what the probe found. The converted model's backend is chosen separately, by `verify
--backend` (`cpu` unless you say `gpu`; `npu` for an EmbeddingGemma 2 file compiled for
an Intel NPU, run on that Windows machine
([On an Intel NPU](formats.md#on-an-intel-npu-convert-litertlm---npu-ptllnl-and-verify---backend-npu)), or for a
Qualcomm NPU, run on the phone `adb` reaches
([On a Qualcomm phone](formats.md#on-a-qualcomm-phone-verify---backend-npu)), and for an LLM file compiled for a
Qualcomm NPU, on the same kind of phone
([Measuring it on the phone](formats.md#measuring-it-on-the-phone-verify---backend-npu)); an ONNX folder: `cpu` for a `cpu-*` folder, `gpu` for a `cuda-*` or `webgpu-*` one;
bge-small-en-v1.5's `model.litertlm` and `model.onnx`: `cpu`, or `gpu` for LiteRT-LM's GPU and
onnxruntime's WebGPU provider), and
`LITETUNE_DEVICE` does not reach it. A robot policy's `tune` resolves its device in the order
above; `verify`'s offline half runs the float policy on the CPU in float32, and its closed loop
runs it on the candidate's device class, CUDA for `--backend gpu` and the CPU otherwise, in
float32 with AMP and TF32 off; the
converted policy runs where `--backend` says, a LiteRT file through CompiledModel on `cpu`,
`gpu` or `npu`, an ONNX folder on the CPU; a π0.5 policy's LiteRT graphs run on `cpu` or `gpu`,
its ONNX graphs on `cpu` or, for `gpu`, on onnxruntime's CUDA provider on Linux and its WebGPU
provider elsewhere, with no operator left to the CPU on either and CUDA's TF32 off.
CPU alone is workable at 270M and the first thing you will want to change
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
unless you pass `--dtype`, or the base is held in 4 bits or fits only in bfloat16, pads each batch to a multiple of 32 tokens (never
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
micro-batch — the dtype `--dtype` or the rule for `mps` above chose, and one example per
forward unless you passed `--micro-batch-size` — rather than the CPU's defaults. It gets
its own `--timeout-s`, so the two attempts can take up to twice that. Its
progress line starts with `CPU retry:`, and the report says that MPS ran out
of memory among its limitations and in `mps_out_of_memory`, which
`metrics.json` carries too; `tune` says so before the CPU run starts and in
its summary. There is no switch to turn this off. `verify`'s float reference,
for rows with a picture as well, is generated again on the CPU the same way,
from the first prompt, and says so before it starts, in its summary and in
the manifest. A CUDA
out-of-memory error is not retried, and neither is an embedding model's `tune`
on `mps`. An operation MPS does not implement and a watermark ratio torch rejected are
the machine's too, each with
`LITETUNE_DEVICE=cpu` as the way forward. PR #63 records one guarded Qwen2.5-0.5B-Instruct training run on MPS
beside a separate CPU baseline with the same 2,400 examples and 300 optimiser
steps. That is not a general speed claim or a model-quality result.

### A base too large for the GPU: 4 bits (QLoRA)

`tune --method lora` loads its base in bfloat16 on CUDA, two bytes a parameter, and
in float32 on a Mac's GPU (`mps`) unless you pass `--dtype bfloat16`. On CUDA it
first builds the base from its config alone, without downloading a weight, and
counts its parameters. When their bytes do not fit the GPU's memory it holds the
frozen base in 4 bits while the adapter trains: NF4 with double quantization and
bfloat16 compute, through bitsandbytes, as QLoRA does. There is nothing to pass.
A base that fits trains in bfloat16, because 4 bits scored lower where both fit:
on Qwen3-1.7B, 0.0233 lower on average over five seeds
([MEASUREMENTS.md](../MEASUREMENTS.md#a-lora-on-a-4-bit-base-qlora)).

On a Mac's GPU `--quantized-base nf4` holds the base in 4 bits, in bfloat16 as on
CUDA, in the `train-qlora` environment, which installs on macOS 14 or later on
Apple silicon. bitsandbytes runs its PyTorch code there on every macOS, not the
kernels it would otherwise fetch from the Hugging Face Hub on macOS 26 and later. `auto` applies the same rule there against the working set Metal
recommends for the GPU (`torch.mps.recommended_max_memory()`; 51.8 GiB on one
64 GiB Mac mini with an M5 Pro, macOS 27.0.1, torch 2.15.0), the ceiling litetune
puts on a run's MPS allocations unless you set `PYTORCH_MPS_HIGH_WATERMARK_RATIO`
yourself: float32 when the base fits in it, else bfloat16 when that fits, else 4
bits. Rows with a picture are not held in 4 bits there: `nf4` is refused with them,
and `auto` loads their base as it always did. A 4-bit run that runs out of MPS
memory is not run again on the CPU.

`tune.json` records the choice under `quantized_base_decision`, with the sizes it
was made on, and the summary says so. A base whose size cannot be read, offline
with no cached config for example, is loaded in the run's dtype, bfloat16 on CUDA
and float32 on `mps` unless declared, and the report says that the question was
not answered.

Fitting is judged on the weights and the GPU's total memory, or Metal's
recommended working set, not on your rows or on what else is using the GPU, so a
base that fits can still run out of memory on long ones. `tune` then says so and
stops rather than switching. `--quantized-base nf4` asks for 4 bits, and
`--quantized-base none` rules them out. A run continued with `--resume` keeps the
base its checkpoint was trained on, whatever GPU it resumes on.

- **What is shipped.** The adapter is merged into the weights it was trained
  against, the 4-bit ones dequantized, and saved in bfloat16 like any other
  checkpoint, so `convert` and `verify` are unchanged. `verify`'s conversion cost
  starts from that checkpoint and does not include what training in 4 bits cost;
  its report says so.
- **The merge runs in main memory**, and holds the whole base there in bfloat16:
  60.6 GiB for Gemma 4 31B. A machine with less is told before training starts.
- **A base 4 bits do not shrink is refused before the download.** bitsandbytes
  quantizes linear layers, and a mixture-of-experts model holds its experts in
  shared tensors: Gemma 4 26B-A4B needs 45 GiB only to load.
- **Text rows, and rows with a picture on CUDA, with the merged delivery only.**
  `--quantized-base nf4` is refused with audio, with pictures on a Mac's GPU,
  `--delivery adapter`, `--method full`, another `--dtype`, a checkpoint that is
  quantized already, and on the CPU. Without the flag those runs load their base as
  they always did, whether or not it fits.

## Training progress and `--resume`

While `tune` trains, it prints a progress line on stderr, such as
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
them. An embedding model's `tune` shows the same line; on a text split its loss
is the last step's.

If `tune` stops part way — a crash, a kill, the timeout — run the same command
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
refused rather than overwritten. A run again into the same output directory
replaces what the earlier run recorded there (below) -- its `model/`,
`adapter/` and `metrics.json` -- and so does a `--resume`. A `--resume` after
the parent process itself was killed also accepts the checkpoint snapshots of
the same run that the record does not list yet: complete, no links, and naming
the run in their manifest. A finished run removes its own snapshots from the
checkpoint directory, and the directory if that empties it.

`tune` writes only into an `--output-dir` that is new or empty, or one an earlier
`tune` wrote into, which it marks with a `.litetune-tune-run` file naming a run
id and listing every directory and file it wrote, each file with its sha256.
Anything else is refused before anything runs, exit 4, naming what is there: a
file or directory the list does not hold, a file changed since, or a symlink. A
`--resume` needs the mark and a checkpoint of the same run id. It writes
and removes nothing through a symlink under the output directory: a link under a
name it writes is refused, and every file it writes is a new one renamed into
place. This holds on every `tune` path: the LLM one, the embedding models, the
robot policies and a Whisper, whose run keeps its record under a mark of its own,
`.litetune-tune-stt-run`, and takes no `--resume`. It guards against mistakes and unrelated files -- the wrong
`--output-dir`, a reused directory, a file or link put beside a run's outputs.
It does not guard against another process writing into the directory while a
run goes, nor against a record edited by hand: each write and removal is
checked again right before it is made, and nothing closes the gap between the
two. When a run on `mps`
runs out of memory and starts again on the CPU, the checkpoints the `mps`
attempt wrote go with the rest of what it wrote; a checkpoint the CPU run then
leaves is continued with `LITETUNE_DEVICE=cpu` and `--resume`, in the dtype and
micro-batch that run kept from `mps`. A `--resume` on `mps` that runs out of
memory is not started again on the CPU, which cannot continue a checkpoint
taken on `mps`, and its checkpoint is kept. On the CPU in
float32 a resumed LoRA run trains the same weights, bit for bit, as one that was
never stopped:
[`tests/test_tune_resume_torch.py`](../tests/test_tune_resume_torch.py), an
opt-in test on a two-layer model with torch as `envs.TRAIN` pins it.
An embedding model's runs keep no checkpoint and refuse `--resume`.

## Other flags that decide something

| Flag | Why it matters |
|---|---|
| `--prompt-mode` | Optional, never defaulted. `prerendered` means the prompt already carries its control tokens — your app renders the tool declarations into it — and the runtime must not template it again; `runtime_rendered` means the prompt is bare text and the runtime applies the model's chat template. Without the flag `tune` reads the mode off the training prompts (a turn opened as the model's chat template writes it — the marker at the start of the prompt or of a line, then a role and the template's separator, such as `<|im_start|>user` and a newline — in every prompt: `prerendered`; in none: `runtime_rendered`) and refuses a split with both, naming a row of each. A declared mode that any prompt contradicts is refused unless you add `--force-prompt-mode`. `verify`, which measures rather than trains, still reads a split by its share: at least 90% `prerendered`, at most 10% `runtime_rendered`. `tune` records the mode beside the checkpoint; `verify` reads it through `--reference` and `bundle` through `--train-metrics`, and each refuses a different value — the wrong mode produces a fluent wrong answer, not an error. |
| `--adapter` | For a LoRA run, pass `<tune output>/adapter`, from outside `--output-dir`. Without it the bundle carries only the merged weights. |
| `--dtype` | Training precision for `tune`. Default `bfloat16`, except on `mps`, where it is `float32`, the dtype the float reference loads at, unless the base is held in 4 bits or does not fit in float32 and does in bfloat16, which train in `bfloat16` there too; pass `--dtype bfloat16` to train in it there. A bfloat16 LoRA and a 4-bit one on `mps` are measured in [MEASUREMENTS.md](../MEASUREMENTS.md#on-a-macs-gpu-qwen25-05b). The report's `request` records what you passed (`dtype_declared`), what the run trained in (`dtype`) and why (`dtype_source`); a run that stopped before its device was known, or was refused on `mps`, records `dtype: null` and an `undecided` source. On the one CPU measured, bfloat16 matmuls ran single-threaded, and `--dtype float32` trains on every core instead of one. It is not a mismatch with the rest of the pipeline — export passes no dtype at all, and the float reference always loads at float32 whatever this flag says. What it changes is comparability with a particular published run: [MEASUREMENTS.md](../MEASUREMENTS.md) records the banking77 runs' dtype — bfloat16, trained on a GPU where this flag's reason does not apply — and says nothing about the headline table's, so the report records yours. On a VLA policy it is taken by GR00T and π0.5 only, as `bfloat16` or `float32`, and passed to LeRobot as `--policy.dtype`; SmolVLA refuses it. A Whisper trains in `float32` and takes only `--dtype float32`. |
| `--micro-batch-size` | Examples in one training forward. `--batch-size` remains the optimiser batch: losses are weighted by their number of supervised tokens, gradients accumulate across its microbatches, and the optimiser still steps once per effective batch. For a language model the default is 1 on MPS to bound unified-memory use and the full `--batch-size` on CPU and CUDA, preserving their previous path; a VLA policy and a Whisper default to the whole batch on every device. On a VLA policy it must divide `--batch-size`: LeRobot runs `--batch-size` divided by it gradient-accumulation steps of that many examples. On a Whisper it may not exceed `--batch-size`, and each pass's loss is weighted by its share of the batch's labelled tokens. |
| `--quantized-base` | Whether a LoRA run holds its base in 4 bits. `auto`, the default, does so on CUDA only when the base's bfloat16 weights do not fit the GPU, and on a Mac's GPU applies the same rule against Metal's recommended working set; `nf4` always, on rows with a picture on CUDA only; `none` never ([A base too large for the GPU](#a-base-too-large-for-the-gpu-4-bits-qlora)). |
| `--base-model-revision` | Takes a commit sha. `main` and other moving refs are refused: they resolve to different weights on different days while the bundle reads identically. |
| `--scorer` | What counts as correct, on `verify`. Without it, the rows choose: targets that are calls are scored `tool-call`, strings `exact-text`, rows that give a `schema` `json-schema`, a robot policy's export `action` ([Robot actions](tasks.md#robot-actions-a-vla-policy)), and a Whisper's file or folder `wer` ([Speech to text](tasks.md#speech-to-text-a-whisper)). Given, it has to agree with the rows, or `verify` refuses before anything runs; a file that mixes calls and strings is refused either way ([Structured output](tasks.md#structured-output-json-by-a-schema)). The manifest records which one ran and how it was chosen, because two manifests scored differently are not comparable. |
| `--wire-convention` | Which property order your tool declarations were rendered in. Optional; unset is recorded as unknown rather than guessed. It applies to prompts your application renders. When the runtime renders the declarations, litetune settles the order itself — see [Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime). See [MEASUREMENTS.md](../MEASUREMENTS.md). |

## Exit codes

The verdict is the exit code; the printed summary renders it. A run that
completed and a run that could not be judged must never be confused, which is
why there are five and not two.

| | `verify` | `prepare` / `tune` / `convert` | `bundle` |
|---|---|---|---|
| **0** | passed | passed | passed |
| **1** | failed: the converted model failed its smoke check, cost more than the threshold you set, or failed a gate (a decision's agreement, abstain rule or certifiable abstain threshold; an embedding file's gate) | failed | failed |
| **2** | inconclusive: the measurement cannot tell | — | **the default** |
| **3** | nothing established: no labelled data, a difference that cannot be attributed, or for a robot policy no task-success result (no closed loop on this host or dataset, or a reference at the floor) | — | carried in |
| **4** | could not check — a harness fault (a float twin that disagrees with the reference among them), a bad command line, or a refused request | same | same |

**A failure outranks a check that could not run.** Every stage that reports
checks (`prepare`, `tune`, `convert`, `bundle --lora-file`) exits 1 when one check
failed and another could not run: what was measured is the answer.

`tune` reads a training run that exited non-zero as failed only when its
training script named a fault of the run's data or settings (a row over
`--max-seq-length`, an empty split, a schedule with no steps); any other ending
is 4, unless another check measured a failure (a loss that was not masked, say).

**4 is not a failure of the model.** It means no answer could be obtained: a
missing shared library, a malformed input, a killed process, an int4 GPTQ step
`convert litertlm` could not finish (that recipe exports nothing; the others export
as usual) — or a command line litetune would not run. That last one is why a usage error exits 4 and not
argparse's usual 2: here 2 means *inconclusive*, which is a claim about a
measurement, and a typo should not produce one.

`bundle` carries a verdict rather than producing one, so it returns whatever
`--status` or `--verify-manifest` gave it, or 4 when it could not assemble the
bundle. With neither it returns 2: bundling re-measures nothing. Beside a manifest,
`--status` may repeat verify's status or record a worse one, never a better one, and
`bundle` refuses, with 4 and before writing anything, a `--model` that is not the file
(or ONNX folder) the manifest measured, a manifest that records no digest of it, or an
`--output-dir` holding, at a name it writes, anything its own record does not name with those
bytes.

`towers` measures nothing either: it exits 0 when it wrote the new bundle and 4
when it refused or could not, or when it wrote the bundle but could not deliver
the `--json` report.

Wiring `|| exit 1` on anything non-zero throws all of this away.
