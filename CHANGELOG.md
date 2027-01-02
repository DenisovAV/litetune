# Changelog

Newest first. Full notes for each release are on
[GitHub](https://github.com/DenisovAV/litetune/releases).

## Unreleased
- Prepare and tune again a json-schema model made with 0.13.3 or earlier if your app constrains replies: `prepare` now writes schema completions as compact JSON, `tune` refuses a split with the old spelling, and `verify` ends `failed_gate` when the constraint costs exact match and an exact McNemar test puts the loss below p=0.05 (#236).
- Convert a picture or audio model again for its fp32 or fp16 `.litertlm` (`none`, `weight_only_wf16_afp32`): its vision and audio encoders now hold that precision, where they were int8 (#274).
- Convert a language model's `int4` and `int4-tuned` `.litertlm` again: they keep the embedding table and the output projection at int8 per channel, with every fully connected weight int4 by GPTQ (#269).
- `convert` calibrates GPTQ for a base model on general text (wikitext-2 and C4, built once and kept in the cache) where it had the model write its own rows (#269).
- A language model's block-32 int4 recipe that GPTQ cannot compute fails, where it was exported rounded to nearest (#269).
- `convert litertlm` refuses `int4` or `int4-tuned` together with `dynamic_wi4b32_afp32` in one run, before GPTQ; convert them separately (#269).
- `int4-tuned` trains against the int8 table and output projection the file stores, on ONNX against the exporter's 8-bit lm_head, which the CPU folder is then checked to hold, and the token table as the folder stores it (#269).
- `convert litertlm` of a π0.5 or GR00T policy reports an export answer of JSON null as invalid, where it recorded no export check (#275).
- `convert litertlm` and `convert onnx` of a π0.5 or GR00T policy write each recipe they finished when the run ends while a later one is built, where they kept none (#275).
- The int4 check of a robot policy also fails a file in which an op that read a weight as GPTQ wrote it reads a copy with a constant folded in (#275).
- The int4 check of a robot policy fails a file in which two fully connected ops of one graph share an output name the check would hold to a folded constant or the int4 rule's rounding, and compares an op of another graph that carries a rounded op's name, where it matched or skipped them (#275).
- The dtype audit of a robot policy's int4 reads a convolution kernel back to its constants through any number of ops and through every output of an op, where a long chain stopped it and a second output passed as an activation (#275).
- Convert a SmolVLA int4 again, from `convert litertlm` or `convert onnx`, if its `convert.json` records `int4_weights.method` `gptq` with `tuning.tuned` false: GPTQ now calibrates its vision encoder on every camera, where it took the first camera's rows only (#272).
- The GPTQ of an untuned SmolVLA int4 reads each frame's own cameras, not as many as frame 0 holds, and a π0.5 or GR00T int4 stops when a frame calls a layer, or runs a layer list, more or fewer times than frame 0 (#272).
- The int4 check of a robot policy fails a file in which an op that read a weight with a constant folded in, such as SmolVLA's Euler step, reads it without that constant (#272).
- The dtype audit of a robot policy's int4 fails a file whose convolution kernel is quantized or is computed from constants it cannot read back to one float32 constant (#272).
- Convert a SmolVLA, π0.5 or GR00T N1.7 int4 again for the layout vendors ship: every linear weight is int4 (one scale a row where 32 does not divide its input), the embedding table int8, convolutions and position tables float, and the dtype audit fails a file with an int8 or float linear weight (#268).
- `convert litertlm --recipe int4` of a SmolVLA computes its channelwise int4 weights by GPTQ too, and `convert onnx` writes every MatMul of a SmolVLA int4 as 4-bit, by GPTQ (#268).
- `convert litertlm` and `convert onnx --recipe int4` of a π0.5 or GR00T policy compute every linear weight by GPTQ, graph by graph in the order the chain runs them (#268).
- A robot policy that is not a `tune` output calibrates its int4 on the default split of the dataset its `train_config.json` names, LeRobot's local copy or the Hub (#268).
- `prepare --data org/name` reads the Hub dataset also beside a folder `org` in the working directory, such as a LeRobot home at `./lerobot`, says so before the download and in `prepare.json`, and names that folder when the Hub has no such dataset (#268).
- A robot int4 with no split to calibrate on (a policy that names no dataset, a `tune` output whose split is gone or changed, a dataset `prepare` cannot split) is not written, the run's other recipes are, and the report says what to do (#268).
- A robot int4 that GPTQ did not finish, whose tuned file fails its check, or that would hold a weight rounded to nearest, is not published, in `convert litertlm` and `convert onnx` (#268).
- `convert litertlm` of a π0.5 or GR00T policy builds the other recipes before int4's GPTQ and writes them when the run ends during it, and every recipe when it ends after its answer is whole (#268).
- GR00T's LiteRT int4 writes its state encoder as FULLY_CONNECTED; its fp32, fp16 and int8 keep it as before (#268).
- The dtype audit of a robot LiteRT file reads a constant weight a BATCH_MATMUL holds on either side, also through a transpose or reshape, holds a weight two kinds of op read to both rules, and fails an embedding table without one scale a row (#268).
- A block-32 int4 asked for by its own name on a robot policy passes saying it is rounded to nearest (#268).
- `convert litertlm --help` says where each robot policy's int4 takes its split from (#268).
- A robot `convert` report on Windows leaves out a whole local path also where a reason joins it with `/` or writes it JSON-escaped, where it kept the part below the home folder (#268).
- Run `tune`, an int4 `convert` whose calibration rows carry pictures, and `verify` again on a split whose pictures carry an EXIF Orientation other than 1: all three now turn such a picture upright as LiteRT-LM does, where they read it as stored, and `verify` hands an ONNX folder an upright copy, as an onnxruntime-genai app should before `og.Images.open` (#265).
- Convert a Whisper again for its `.litertlm`: `convert litertlm` now writes `<precision>/model.litertlm`, the two-signature LiteRT graph with its speech-to-text metadata and tokenizer, where it wrote a bare `model.tflite` (#264).
- `convert tflite` writes a Whisper's graph as a bare `<precision>/model.tflite`, and `verify` measures that folder or file (#264).
- Convert a Whisper's int4 again: every linear layer is int4 in blocks of 32, the embedding table and output projection one int8 per-channel tensor, the convolutions, position tables, norms and biases float, in `.litertlm`, `.tflite` and ONNX alike (#264).
- A Whisper's int4 is trained through the grid the file stores, the encoder starting from GPTQ, then its scales tuned, on the device `tune` would take, `LITETUNE_DEVICE` included; a later convert of a local checkpoint with the same clips, settings and litetune version reads the trained weights from `LITETUNE_CACHE_DIR` (#264).
- A Whisper's fp16 file keeps its embedding table float32, one buffer with the output projection, unless that makes it larger than the fp32 file (#264).
- A Whisper's ONNX folders hold the token table once, read by the lookup and the output projection; their int8 encoders hold the attention weight at int8, and CPU int8 folders their other large float tensors at float16 (#264).
- Convert a Whisper's ONNX folders again to gate them with `--max-conversion-cost`: `verify` checks every file of one against the sha256 `convert onnx` now records, and measures a Whisper folder litetune 0.13.3 wrote from its `model.tflite` (#264).
- `verify` of an untuned Whisper such as `openai/whisper-small` decodes each row in its own language, where it decoded every row in English (#264).
- Container steps and their image builds go to the Docker endpoint litetune checked as a local socket and its own builder, whatever DOCKER_CONTEXT, DOCKER_HOST or BUILDX_BUILDER say later (#266).
- On a Mac, `verify` ends `unmeasured` with its offline result when Docker cannot run the closed loop's containers before the first episode (#266).
- litetune installed from Homebrew runs its container steps from a copy of its package in the work folder Docker shares (#266).
- A policy in the Hugging Face cache is mounted into a container as its own repository folder (#266).
- A container step writes nothing into a folder it only reads (#266).
- Where the docker command has no buildx plugin or DOCKER_BUILDKIT turns it off, a container image for another machine than Docker's (the NPU compile's linux/amd64 on an arm64 Mac) is refused before its build, naming the fix (#266).
- `--no-provision` uses a container environment already built and builds no image (#266).
- Credentials are masked in what a failed install and Docker print (#266).
- Rewrite a decision state, question or option that holds a model family's control text (listed in `tests/fixtures/decision-control-text-v1.json`), then `prepare` and `tune` again: for every family, `prepare`, `tune`, `verify`, `convert` and `bundle` now refuse a decision that holds it, and each refuses a state that holds it among the rows that stage reads (#262).
- An environment whose install leaves out a file it needs, as QAIRT when its download fails, names what the build printed, also from a container (#256).
- On a Mac, container steps keep their work under `~/Library/Caches/litetune` where Docker sees that folder and not litetune's cache, as a cache moved to another disk (#256).
- On a Mac where Docker runs, `convert litertlm --npu QCS8275` of a SmolVLA policy compiles in a Linux container, and `verify` runs its LIBERO closed loop there as a smoke run of one episode per suite and side, which adds that run's time to `verify` (#256).
- `tune` takes `--epochs`, `--learning-rate`, `--batch-size`, `--seed` and `--max-seq-length` for an embedding model, and `--lora-dropout` for a Whisper, where it refused them; without them a run trains exactly as before (#259).
- `tune` takes `--micro-batch-size` for a VLA policy and a Whisper, `--dtype` for GR00T and π0.5 (and `--dtype float32` for a Whisper), where it refused them, and says why it refuses `--max-seq-length` and `--lora-dropout` on a VLA split and `--max-seq-length` on a speech split (#259).
- `tune` on an embedding model, a VLA split or a speech split refuses a flag it does not read when it is given as 0, such as `--lora-rank 0`, where it took the run without it (#259).
- A structured-output contract, and a LoRA file's `generation`, gives `app_schema`, the form of its schema flutter_edge_ai's `ResponseFormat.jsonSchema` takes, where that differs (#271).
- `bundle` prints a decision's Dart call as flutter_edge_ai 2.9.6 takes it, and for one scored on an Engine per option a call that has the model write the option's id; `contract.json` holds it as `decision.dart`, with `create_decider` only where the call is `createDecider` (#270).
- A decision whose question, option id, description or `none_option` starts or ends with U+FEFF is refused, as Dart trims it off (#270).
- `prepare` of speech rows refuses a `--heldout-size` below 1 and a `--heldout-fraction` outside 0 to 1, NaN included, in the words text and robot `prepare` use, where it held out one clip or stopped with a traceback (#273).
- `prepare` and `tune` of a Whisper and `prepare` of a robot dataset say in their printed result when their report could not be written, and exit "could not check", where they exited 0 without one (#273).
- `tune` of a robot policy or an embedding model still prints its result when `tune.json` could not be written and names the loss; it exits "could not check", or 1 when training measured a failure, where it printed nothing (#273).
- `verify` of a Whisper names `--engine-rows` among the flags that do not apply to it (#273).
- A LoRA adapter's `convert` and `bundle` with `--json` exit with an error when writing their result to stdout fails, as every other command does; a reader that closes the pipe is not an error (#273).
- `litetune env` names the folder of the NPU robot host environment by its stage (#273).
- `towers` says why in one line when its environment could not be provisioned, or when its script's report does not read, lacks a field it reads, holds one of the wrong type or names a file outside the run's folder, and publishes nothing then, where it printed a traceback, sometimes after publishing (#273).
- A LoRA adapter's `convert` and `bundle` exit "could not check" when the adapter script's report does not read, lacks a field they need, or names a size, sha256 or tensors' digest the written file does not have, where they printed a traceback or installed the file first (#273).
- A Whisper `tune` that stops part-way writes `tune.json` as "could not check", with the reason, where it kept the checks that had passed (#273).
- The reason a language model's `tune`, the LiteRT export, `verify` of a decision, an embedding model or a robot policy, a Whisper's `tune` and `convert`, `towers`, a LoRA adapter's write, the Qualcomm NPU steps, the int4 GPTQ and tuning steps, the general-text build, the read of an encoder's weight types and the GR00T and π0.5 export scripts quote from a child process has its credentials masked before it is cut, also when the report gives it as a list or a dict: after a credential's name or flag with a value, the rest of its line, the value under a dict key that names one, an authorization header, `Bearer` and `hf_` tokens, and passwords in URLs; a count or a constant after a token name, such as `max_tokens=512`, and a line that names a token without a value, such as "token id 262144 is out of range", are quoted whole; a report nested deeper than 64 levels is read as one that does not read, in one line (#273).
- A report written but not recorded as the stage's is named as written, and a report or file that could not be written is named with the error alone, without a temporary path or a traceback (#273).
- `tune`, `prepare` and a Whisper's `convert` hold their output directory while they run: another litetune process is refused it until the first ends, and where the folder cannot be locked (a cache folder litetune cannot write in, or a disk that cannot lock), a folder an earlier run marked is refused with the way out, a resume included, and a run without the lock marks its record until it ends, so every other run refuses that folder until then, or for good when it was stopped; a run that held its folder and was stopped can be resumed into it where the folder can be locked, with `LITETUNE_CACHE_DIR` set to a folder litetune can write in when the cache folder is read-only (#273).
- A Whisper int4 `convert` reads its trained weights from `LITETUNE_CACHE_DIR` also when a block of zeros is stored with a scale of 0, as GPTQ stores it, where it trained them again (#273).
- A module in the folder litetune was started in, such as a `torch.py`, is no longer imported in the library's place by a stage environment's Python that litetune starts with `-c` or `-m`, the robot tune's training module, the Whisper ONNX builder or the NPU robot's GPU-library probe (#273).
## 0.13.3 — 2026-12-29
- π0.5 policies such as `lerobot/pi05_libero_finetuned_v044`: `tune` with LoRA; `convert litertlm` and `convert onnx` in fp32, fp16, int8 and int4; `verify` offline on the CPU and the GPU, and in LIBERO (#255).
- Convert a `webgpu-fp16` or `webgpu-int8` folder again: `convert onnx` now has WebGPU add up their MatMuls in float32 (`enableMatmulFp32Accumulation`) (#253).
- `prepare`, `tune`, `convert litertlm`, `convert onnx`, `verify` and `bundle` take rows with a video for SmolVLM2-500M, its frames as pictures with the checkpoint's own text between them; every SmolVLM2 bundle is now built for 8192 tokens, so convert an earlier one again to send it a video (#252).
- `convert onnx` writes the vision graph of SmolVLM2 and InternVL3 folders with onnxruntime's MultiHeadAttention, which onnxruntime's CPU provider runs in fp32 without a score matrix where the CPU reports the size of its L2 cache and `ORT_DISABLE_FLASH_ATTENTION` is not set, and refuses one whose attention came out as Softmax; convert an earlier folder again for it (#252).
- `tune --quantized-base auto` on pictures counts the towers it keeps out of the 4 bits as held in float32 when it decides whether the base fits the GPU, where it counted them as 4-bit (#251).
- `convert litertlm --npu` refuses an LLM checkpoint that takes pictures or audio, since every bundle on that path is of a text model (#250).
- The model matrix says refused for an NPU build of Gemma 4 E2B, E4B and Qwen 3.5, which `convert litertlm --npu` turns away as known to be broken, and no for an ONNX folder of Qwen3 8B, a size not built yet (#249).
- `verify`'s float reference gets 30 s a prompt on top of its hour on a Mac's GPU and on CUDA too, as on the CPU, where a split of a few hundred prompts or more could run out of time (#248).
- An ONNX `verify` whose decode of the generated ids runs out of time keeps the ids, and the next `verify` decodes them without generating again; the decode gets 1800 s plus 2 s a row, where it had one prompt's 300 s (#242).
- `verify --backend npu` no longer fails the rendering check on every row of a thinking model such as Qwen3: the turn the runtime prefills after a reply's thought channel is not counted as the prompt's (#243).
- Verify again a model that passed with `--max-conversion-cost` above 0: when the two sides rarely disagreed, the gate's interval was too narrow and could pass a model whose cost sat at the threshold; it now reads Tango's score interval, and an embedding model passes the default gate on 381 held-out rows, not 300 (#244).
- Verify again a tool-call checkpoint on the tool path whose targets give a list or an object as an argument: a reply giving the list or object as a string, such as `"[1, 2]"`, was scored right; it is now scored wrong, and the text path, which reads no list, still compares it with the string `str()` writes (#241).
- Verify again an embedding model whose text splits share a state between training and held-out, which neither `tune` nor `verify` caught: both now refuse such splits, and `tune` refuses `--data` naming the held-out split itself (#241).
- A tool-call target whose `args` is `[]`, `0`, `false` or `""` is refused, where it read as a call with no arguments; a missing or null `args` still means none (#241).
- `verify` of an embedding model refuses a label whose training vectors cancel out, where its centroid answered every held-out row, and takes a `--max-conversion-cost` below about 1e-308 without an OverflowError (#241).
- Verify again an ONNX folder you measured with 0.13.2 or earlier against a `--reference` of its family at another size than it was built from: that cost compared two models, and `verify` now refuses the pair (#238).
- `convert litertlm` keeps `int4.zero_scales` in the report of an int4 recipe whose GPTQ was skipped or fell back to rounding; the check's detail named the blocks all along (#238).
- `convert litertlm --npu --timeout-s` bounds the chat template step too, which ran under its own 1800 s, and reads a calibration row holding U+2028, U+2029 or U+0085 whole, where it failed it as not JSON (#238).
- `convert onnx` publishes a folder when `--output-dir`, the model or a local `--base-model` is a root folder named `cpu`, `cuda` or `webgpu`, which it refused as naming a local path (#238).
- `verify` takes `--declarations` for a FunctionGemma ONNX folder converted with `--base-model` from a checkpoint whose config.json names only `gemma3_text`, which 0.13.2 refused (#238).
- `prepare`, `tune`, `convert litertlm` and `verify` take pictures for Gemma 4 E4B and 31B and Nemotron 3.5 Bolt E2B and E4B, and audio clips for Gemma 4 E4B and Bolt E2B and E4B, as they do for Gemma 4 E2B (#239).
- `convert onnx` takes Gemma 4 E2B, E4B and 31B and Nemotron 3.5 Bolt E2B and E4B, with their vision towers and, but for 31B, which has none, their audio towers, and `verify` checks their folders (#240).
- int4 by GPTQ calibrates a Gemma 4 or Bolt checkpoint trained on pictures or audio clips on its rows with them (#239).
- A Gemma 4 E2B checkpoint trained on audio clips converts to a `.litertlm` that carries the vision encoder too and takes pictures as well; one made with 0.13.2 or earlier takes clips alone (#239).
- A `convert litertlm` or `convert onnx` with `int4` or `int4-tuned` run again with the same command and `--output-dir` reuses GPTQ's finished result and continues the tuning from its last check (#239).
- `verify --dump-rows` writes the rows it ran when the run ends at the liveness check (#239).
- `prepare`, `tune` and `verify` refuse a row with an audio clip for a model that takes none, and a row with a picture for one litetune reads none for; 0.13.2 used them as their text (#245).
- Whisper tiny, base and small tune on speech rows and convert to LiteRT files in the two-signature layout flutter_edge_ai_speech's Whisper profile runs and to onnxruntime-genai folders, and `verify` scores their word error rate (#247).
- `tune --method lora --quantized-base nf4` holds the base in 4 bits (QLoRA) on a Mac's GPU, on text rows (#246).

## 0.13.2 — 2026-12-26
- Convert again any recipe that a `convert litertlm` of 0.12.3 to 0.13.1 reported as failed or not checked: when its export failed, timed out or wrote more than one `.litertlm`, what it wrote was moved into the recipe folder all the same, over the bundle an earlier run had left there or under the bundle's usual name, and recorded as convert's own (#237).
- Convert again an ONNX folder of LFM2 or LFM2.5 (not LFM2.5-2.6B) made with 0.13.1 or earlier if your app constrains replies through onnxruntime-genai's guidance: it refused the folder's tokenizer, and `convert onnx` now writes its decoder as llguidance reads it (#235).
- Convert again an ONNX folder of Qwen3, Qwen3.5, LFM2.5-230M, LFM2.5-350M, LFM2.5-1.2B-Instruct, LFM2.5-1.2B-Thinking, LFM2.5-1.2B-JP or LFM2.5-2.6B made with 0.13.1 if your app sends earlier replies with their think blocks: its template kept those blocks, where transformers drops them (#231).
- `tune` fine-tunes BAAI/bge-small-en-v1.5 for a decision, `convert litertlm` and `convert onnx` export it in fp32, fp16, int8 and int4, and `verify` checks both formats on CPU and GPU (#234).
- `convert onnx` takes MiniCPM5 1B, Granite 4.1 3B and FunctionGemma, and `verify` checks their folders (#231).
- `convert onnx` takes a checkpoint trained with declarations of every FunctionGemma, Qwen and LFM model whose tool path litetune records, writing a template that renders them as transformers does, and `verify` scores its folders on their tool calls (#231).
- `convert onnx` renders five more conversations through the folder's template and through transformers, sixteen more with declarations for a family with a tool path, and fails a folder whose two renders differ (#231).
- Each model on the site has a page of its own: a type badge from what its checkpoint takes, its logo, one capability block that follows the README's matrix, and the MEASUREMENTS sections about it, newest first (#226, #227, #228, #229, #230, #232).
- Docs, summaries, the PyPI description and the CLI's help name every embedding model and ONNX Runtime where they named EmbeddingGemma 2 alone, and each model's page lists where `verify` ran it (#237).

## 0.13.1 — 2026-12-24
- Tune again a Qwen3.5-4B, -9B, -27B or -35B-A3B checkpoint made with 0.13.0: their template opens a think block when thinking is not set, and a 4B tuned on that prompt wrote its answer inside the block and never closed it; litetune now trains, converts and verifies these sizes with thinking off (#221).
- Prepare and tune again rows with pictures for LFM2.5-VL-450M, SmolVLM2-500M or InternVL3-1B: 0.13.0 left the pictures out and trained each row as its text (#224).
- LFM2.5-VL-450M, SmolVLM2-500M and InternVL3-1B tune on pictures and convert to LiteRT-LM and ONNX, GPTQ calibrates their `int4` on training rows with their pictures, and LFM2.5-VL-450M calls tools through the runtime (#224).
- `convert litertlm` and `convert onnx` take `--recipe int4-tuned` for a language model: GPTQ's int4 with its block scales, norms and biases tuned on a GPU toward the float model, refused without a GPU (#223).
- `convert litertlm --recipe int4` takes every Qwen 3.5 size, by GPTQ, and gives a block stored with a scale of 0 and every code 0 a positive scale (#221).
- `convert onnx` takes Qwen3.5-0.8B, -2B and -4B, and `verify` checks their folders on the CPU, WebGPU and CUDA; it refuses Qwen3.5-9B, -27B and -35B-A3B (#222).
- `convert litertlm` refuses `--litert_lm_llm_metadata_override` for a checkpoint trained with tool declarations, whose trained template the override would replace in the bundle (#224).
- `convert litertlm` counts a recipe given by its short name, such as `int4`, as the recipe it stands for when it says whether a family's recommended recipe was asked for (#223).

## 0.13.0 — 2026-12-22
- Install litetune on Python 3.12 or newer: 0.13.0 needs 3.12 at least, as litert-torch 0.11.1 does (#211).
- Convert again a Gemma 4 checkpoint tuned on pictures: the exporter 0.12.4 used let the vision encoder attend to the patch slots a picture leaves empty, and litert-torch 0.11.1 with litetune's settings masks them (#211).
- Convert again a SmolVLA policy's `int4`: where a GPU can tune it, it is tuned to the float policy's actions after GPTQ, and otherwise it keeps the vision layers, text layers 0 to 7 and three projections at int8 (#215).
- A merged LoRA on text rows on CUDA holds its base in 4 bits (QLoRA) when the base's bfloat16 weights do not fit the GPU, `--quantized-base` overrides the choice, and Gemma 4 31B and Qwen3-8B are claimed (#210).
- `convert litertlm` gives a local checkpoint 300 s a GB of weights to export, never under 1,800 s, and a Hub id 21,600 s (#210).
- `verify` runs on LiteRT-LM 0.21.0, and the language-model stages on the newest versions that install together: litert-torch 0.11.1, transformers 5.27.1, numpy 2.5.5, torch 2.15.0 for `tune` and 2.16.0 with onnx 1.24.0 for `convert onnx` (#211, #212, #213, #219).
- Robot policies train, convert and run in LIBERO on LeRobot 0.7.1 and hf-libero 0.1.6 (#214).
- `convert litertlm --npu` compiles for a phone's Qualcomm NPU on QAIRT 2.53 and moves the Intel compile to OpenVINO 2026.5.0, the versions `flutter_edge_ai_litertlm` 1.25.0 ships, and `verify` on a phone runs LiteRT-LM 0.21.0 (#219).
- `convert litertlm --npu QCS8275` compiles a SmolVLA policy in float16 for the Qualcomm QCS8275's NPU (#217).
- `convert litertlm --npu` gives a language model's first half no more than `--timeout-s` (#216).
- `verify` measures tool calls with the grammar on only for Gemma 3, Gemma 3n, FunctionGemma and Gemma 4 bundles, which LiteRT-LM 0.21.0 constrains, and refuses the others with the reason (#219).

## 0.12.4 — 2026-12-18
- Train again any adapter `tune --delivery adapter` recorded without a revision: `tune` now records the revision it loaded (the commit a Hub id resolved to, or the one a Hugging Face cache snapshot directory names), refuses adapter delivery from a directory that names none, and writes `litetune-adapter.json` into the adapter directory (#206).
- Run `verify` again on a decision whose error-budget threshold sat just under 1: when the certification passes every row that can answer, the threshold is 0 and no in-scope answer abstains on its probability (#206).
- Run `verify` again for a SmolVLA policy whose camera keys are IPEC-COMMUNITY's (`wrist_image` before `image`): its closed loop fed the wrist camera as the agent view; LIBERO's cameras now go to the policy's by name, and names that say neither are could not check (#206).
- Convert again a SmolVLA or GR00T N1.7 ONNX `int8` made by 0.12.3 to make it faster: `convert onnx` int8 now writes `MatMulNBits` at `accuracy_level` 4, which lets ONNX Runtime compute it in int8 (#206).
- `prepare` keeps a prompt given two different answers, each prompt's rows on one side, and lists the conflicts in the report and the summary with a limitation, where it used to fail the stage (#206).
- Every stage takes an `--output-dir` that is a link by resolving it once and working under the folder it points at, and refuses a link below it, where `prepare` refused a linked root and `convert onnx` followed links unchecked (#206).
- `convert` of an EmbeddingGemma 2 checkpoint refuses, before writing anything, an `--output-dir` whose `convert.json` is not an earlier one of its own or is a link (#206).
- `convert litertlm --lora-slots`, `convert --for-base` and `bundle --lora-file` replace a base, an adapter or its `.json` only where the output folder's record lists it as theirs, and keep anything else at those names; GPTQ's work and reports go to a new folder of each run's own under `_litetune-int4-gptq` (#206).
- `convert litertlm` refuses a `--base-model` whose family a checkpoint's own `config.json` cannot be (a `gemma3_text` checkpoint is Gemma 3 or FunctionGemma, at its size; a local base is compared by its own `config.json` or record, never its folder's name), and `verify` takes convert's recorded identity only on the same terms (#206).
- `verify` says in a limitation why the identity convert was given could not identify a `gemma3_text` reference (#206).
- `verify` no longer renames or removes a file at a reference-cache entry's name that is not one of the cache's own entries, and the robot-policy reference cache no longer writes over a link there; the run is not cached and says why (#206).
- `verify` identifies a local `gemma3_text` reference by the identity `convert` was given (an ONNX folder's `convert.json`, the `--base-model` now recorded in `source.json`), where it refused a checkpoint `convert onnx --base-model` accepted (#206).
- `prepare` fails a decision split whose calibration rows `verify` cannot fit on, and a grouped split gives calibration a group whenever there are three (#206).
- `convert litertlm --lora-slots` takes a Hugging Face cache snapshot directory as `--model` and exports its Hub id at that revision (#206).
- `convert litertlm --for-base` reads the record the adapter carries, refuses an adapter with no record of its tune run, and names the snapshot directory to export the base from when the revisions differ (#206).
- `convert litertlm --for-base` given a tune run's directory, its `model/`, a merged delivery's adapter or an adapter that does not fit the base, and `--lora-slots` given a tuned checkpoint, are refused before anything runs (exit 4), naming the input to pass (#206).
- A base export that is killed, runs out of memory or crashes without refusing the checkpoint is could not check (exit 4), not failed (#206).
- `verify` of rows that give a schema keeps the unconstrained measurement's status when the constrained run fails: the constrained check is reported beside it, and a reply the schema rejects under the constraint, unterminated JSON included, is recorded as observed and scored as wrong (#206).
- `verify --lora-file` probes a held-out row without a `completion` with its target written as `prepare` writes it: a call in the family's spelling, a schema row's JSON (#206).
- `verify` caches its LiteRT-LM CPU engines in one folder of its own under `LITETUNE_CACHE_DIR`, removed when the run ends, so nothing is written beside `--model` (#206).
- `verify` caps the constrained run of rows that give a schema at an output-token limit taken from the data, so a reply that runs on inside a value stops there and is counted as not accepted (#206).
- Scoring no longer trims a tool call's name: a Qwen or JSON call whose name carries surrounding whitespace is wrong, as it matches no declaration (#206).
- `bundle --lora-file` names its check by the task, and the check follows the manifest's status rather than passing whenever the copy is written; a manifest that is not a JSON object is refused (exit 4) (#206).
- `verify` of a decision whose calibration NLL is lowest at the bottom of the temperature grid takes temperature 1 under the rejection target and for `noul` and `score` too, rather than ending could not check (#206).
- `verify` of a decision refuses calibration rows the checkpoint was trained on, compared by content with the training file its `tune.json` names, counts held-out rows it was trained on among the limitations, and says so when that file cannot be read or has changed since `tune` (#206).
- `verify` of a decision names any option the reference never answered rightly on the held-out rows, abstentions counted as not answered (#206).
- `verify` and its summary print a decision's threshold with the digits that tell it from 1 (#206).
- `prepare` for EmbeddingGemma 2 says when its held-out split is too small for `verify`'s default conversion-cost gate to pass a file that costs nothing, and that gate, inconclusive, names the rows it needs (#206).
- A bundle without tools, a decision or structured-output one among them, explains its prompt mode in `contract.json` without tool declarations (#206).
- `convert onnx` and `convert litertlm` publish a robot policy tuned from a local base, every GR00T tune output among them: `convert.json` names the base by its Hub id, cache snapshot repo id and revision, or folder name, never its path (#206).
- `convert` takes a robot policy in a snapshot of this machine's Hugging Face cache, as `tune` does, and a refused request no longer reads "not a VLA policy" (#206).
- `convert onnx` int4 of a robot policy is rounded to nearest with the reason, marked `!`, when its GPTQ calibration cannot run or raises, as `convert litertlm` does, and a stopped phase's reason keeps the error itself (#206).
- `prepare` of a robot dataset with no `action` feature or no camera fails with the reason, saying when a `split.json` left from an earlier run is still in the folder, and `tune` fails before training on a state or action wider than the base policy takes (#206).
- `prepare` of a robot dataset writes only into a new or empty `--output-dir` or one it recorded in `.litetune-prepare-run`, never through a link, and `split.json` takes the folder's normal file mode; a folder an earlier version prepared is refused, so name a new one (#206).
- `tune` of a robot policy from a Hub id reads the base from the cached snapshot with `HF_HUB_OFFLINE` set or when asking the Hub fails, trains from that snapshot folder without asking the Hub for the base again, and records its commit (#206).
- `tune` of a robot policy records no `scheduler_decay_lr` for GR00T, which is not given one, and says "training completed" only on a run that trained (#206).

## 0.12.3 — 2026-12-17
- Convert again any SmolVLA ONNX `int8` made by 0.12.2 or earlier: `convert onnx` int8 now quantizes every weight-reading MatMul (weight-only 8-bit `MatMulNBits` after folding the exporter's transposes), where it used to quantize only the language model's layers (#204).
- Run `verify` again where a gate passed with no, one or two discordant rows: the paired interval is now at least 3/n and at most 1 (#204).
- Run `verify` again for a manifest `bundle` now refuses: it must record the digest of the `--model` it measured, for every kind of model (#204).
- Splits an earlier `prepare` wrote from a file that repeats a prompt can hold that prompt on both sides: prepare the file again and verify on the new held-out split (#204).
- `prepare`, `tune`, `convert` and `bundle --lora-file` exit 1 (failed), not 4 (could not check), when one check failed and another could not run, across `--lora-slots` recipes too (#204).
- `tune` of a language model reads a training run that exited non-zero as failed (exit 1) only when the training script named a fault of the run's data or settings, and any other as could not check (exit 4) unless another check measured a failure; when training did not finish, the merge check is left out without an adapter and is could not check with one, and the masking check is left out of a run the training script ended without an adapter, resumable checkpoint or supervised-token fraction (a killed run and an accelerator failure still record it as could not check); the embedding and robot-policy paths still read any non-zero exit as failed (#204).
- `verify --reference-role untuned_base --max-conversion-cost` is refused before either model runs (exit 4): against an untuned base no conversion cost is attributed (#204).
- `prepare` of a robot dataset that cannot be split into training and held-out episodes fails (exit 1) as text `prepare` does, rather than exiting 4 (#204).
- `tune` stops at a training loss that is not finite before saving a model, on the embedding path too, an LLM run so stopped ending failed (exit 1), refuses a NaN or infinite `--learning-rate` or `--epochs` before provisioning, and writes a NaN or infinite number into `tune.json` as a string; a VLA run whose last logged loss is not finite fails and its policy is not moved into place (#204).
- `tune` refuses a split in which any prompt is rendered differently from the rest, or from `--prompt-mode`, naming the first row of each kind, and such a refusal exits 4 (#204).
- Granite's `<|start_of_role|>` marks a prompt as rendered, so `tune` and `verify` no longer wrap a rendered Granite prompt in the template a second time; a turn marker counts only where it opens a turn as the template writes it, with a role and the separator, so prose or code that mentions one stays bare text (#204).
- `tune`, on the LLM, EmbeddingGemma 2 and robot-policy paths alike, writes only into a new or empty `--output-dir`, or one an earlier `tune` marked with `.litetune-tune-run`, which lists each file it wrote with its sha256, and refuses an entry the list does not vouch for; it writes and removes nothing through a symlink there, replaces files by renaming new ones into place, and removes from its checkpoint directory only the complete snapshots of its own run (#204).
- `tune`, `verify` of a decision and GPTQ calibration read JSONL rows ending at a line feed only, so a row holding U+2028, U+2029 or U+0085 is read whole and a bare carriage return is not a row end (#204).
- `tune --epochs` rounds a part of an epoch up to whole optimiser steps, at least one, and records the steps it trained (#204).
- `tune`'s masking check compares the masked positions with the prompt's tokens, so a long-generation split that masked its prompt passes (#204).
- `tune` refuses an `--output-dir` holding a `model/`, `adapter/` or `metrics.json` it did not record, or a local base inside its `model/`, and leaves that directory's `tune.json` as it was; a run again in its own directory replaces what it recorded there, and a `--resume` after the parent was killed accepts that run's own snapshots (#204).
- `tune` from a local base whose family `convert` cannot name says so and how to fix it (#204).
- `tune --method full` refuses `--lora-rank`, `--lora-alpha`, `--lora-dropout` and `--adapter-targets` (#204).
- `tune` says "training completed" only on a run that trained, and refuses a prompt that is not a string, naming its line (#204).
- `prepare` keeps rows that repeat a prompt, whitespace collapsed, on one side under any `group`, counts them in the report's `duplicates`, and fails a prompt given two different answers (#204).
- `prepare` refuses a completion that disagrees with its row's target, an empty string target, and with `--declarations` a call in a completion to a tool not declared (#204).
- `prepare` refuses a prompt that is empty or not text, a call `name` that is not a string, and a key given twice in any row, naming the line (#204).
- `prepare` measures each text row as the sequence `tune` trains, through the chat template and with its ending, and fails a bare-prompt split whose tokenizer has no template; rows with a picture or clip are still their text plus the most the picture or clip becomes (#204).
- `prepare` refuses a file mixing rendered and bare prompts, and with `--base-model` runs `tune`'s call and tool-channel checks, in `tune`'s words (#204).
- `prepare` and `verify` read a string holding U+2028, U+2029 or U+0085: rows end at a line feed (#204).
- `prepare` reports arguments that look invented rather than quoted as a limitation, not a failure, and counts a value as quoted only as whole words (#204).
- `prepare --base-model` counts lengths with the base's tokenizer when no `--tokenizer` is given, and refuses a `--tokenizer` of another model (#204).
- `prepare` refuses `--heldout-size 0` without a traceback, says when `--heldout-fraction` is rounded, and notes a training split smaller than one batch (#204).
- `prepare` replaces or removes only files it recorded in `--output-dir` with their sha256 and that are unchanged, refuses anything else in the way and a folder holding `--data`, and moves its files into place from a staging folder, recording each first so a run stopped part way can run again, its report naming which are its own (#204).
- `prepare` refuses a lone UTF-16 surrogate, naming the line, before any split is written (#204).
- `prepare` names a single group as the reason a split failed, and says it assumed FunctionGemma's call format only when it rendered a call (#204).
- `prepare` of a text or JSON-schema split no longer ends `could_not_check` (exit 4) for want of call arguments: the argument profile is listed as skipped there, calls with no arguments pass it, a partly labelled split still ends `could_not_check`, and a file that mixes calls and strings is refused, as `verify` refuses it (#204).
- `bundle --status` beside a verify manifest may repeat its status, replace `passed` with any other, or record `failed_harness` or `error` where that ranks worse; anything else is refused, `inconclusive` or `unmeasured` to `failed_gate` or `failed_smoke` included (#204).
- `bundle` refuses a `verify --lora-file` manifest without `--lora-file` (#204).
- `convert litertlm` writes `source.json` beside each `.litertlm`; `verify` of a language model's answers leaves the cost unattributed against a reference that record does not show is its source (#204).
- `verify --max-conversion-cost` refuses a value that is not a finite number (#204).
- `convert litertlm` refuses an `--output-dir` inside the checkpoint it converts, or a recipe folder that is a link (#204).
- A decision `verify`, and an embedding `verify` beside a `source.json`, refuse a candidate whose record shows another source (#204).
- `bundle` replaces or removes only files its own `.litetune-bundle-run` records with those bytes, and refuses anything else at a name it writes (#204).
- `convert litertlm` exports each recipe into a staging folder and moves its files in only over its own recorded ones (#204).
- `bundle` refuses a `--model`, `--adapter` or `--declarations` inside `--output-dir`, and a rebuild stopped part way can run again in place (#204).
- `bundle` whose writing fails part way replaces the previous `report.json` with one that says so (`failed_harness`, exit 4) and records what is on disk, so it can run again (#204).
- `tune` prints its outcome when `tune.json` cannot be written, and exits 4 for that unless training failed (#204).
- `convert litertlm` never edits the checkpoint: a stale `vocab_file` is repaired in a linked copy (#204).
- `convert litertlm` keeps a file it did not write at a composed template's or refused bundle's name (#204).
- `convert onnx` writes `fp16` and `int4` for a SmolVLA policy, int4 by GPTQ on the frames of a `tune` output's training split and rounded to nearest, saying so, without one (#204).
- `convert onnx` exports a GR00T N1.7 policy as five graphs, the action head split into a part run once per observation and a part run once per denoising step, in fp32, fp16, int8 and int4, and `verify` runs the folder offline and in LIBERO (#204).
- GR00T's `tune` has run for the first time: LoRA on the LIBERO checkpoint's own data, then `convert litertlm` and `verify` of the tuned policy in LIBERO (#204).
- `tune --method lora` of a GR00T policy defaults to a learning rate of 1e-4, GrootConfig's; SmolVLA's 1e-3 made the first run diverge (#204).
- `tune` of a VLA policy fails a merge that leaves non-finite values in the policy, instead of reporting a merge that changed nothing (#204).
- `verify` of a robot policy runs its offline comparison on four threads unless `--threads` says otherwise, not on every CPU; the closed loop is unchanged (#204).

## 0.12.2 — 2026-12-17
- A decision or embedding `verify` keeps `scorer.chosen_by` in its report, saying the reference's kind fixes the scorer, and names a refused `--scorer` as `asked` (#201).

## 0.12.1 — 2026-12-16
- `verify` chooses its scorer from what it is given when `--scorer` is omitted: `tool-call` for call targets, `exact-text` for string targets, `json-schema` for rows with a schema, `action` for a robot policy; a file that mixes calls and strings, or a `--scorer` the rows contradict, is refused before anything is generated, and the report says how the scorer was chosen (#199).

## 0.12.0 — 2026-12-16
- Convert again a Qwen 3.5 bundle made by 0.11.2 or earlier: it does not stop at `<|im_end|>`, and its int4 does not open on LiteRT-LM's CPU; `convert litertlm` now adds the stop token and refuses the block-32 int4 recipes for Qwen 3.5 (#194).
- Convert again an earlier int4 bundle whose report says its weights were rounded to nearest for any reason but a load or input-width refusal or a refused readback: `convert litertlm` int4 no longer rounds to nearest when GPTQ does not finish; the GPTQ step has no time limit unless `--timeout-s` is given, one that runs out or crashes exports nothing for the recipe and ends the run `could_not_check`, it reports each decoder layer as it goes, leaves out the encoders beside the language model, covers checkpoints trained on pictures or audio, and calibrates on rows the model writes itself where none or too few are given; where GPTQ still cannot apply the export reads `!`, not ✓ (#190).
- Gemma 3 270M and 1B record why they have no tool path (their template has no call format), and a call target on them is refused with FunctionGemma and the families on the runtime's tool path named instead (#195).
- Qwen3.5-0.8B and -2B take the runtime's tool path: with `--declarations`, `prepare` and `tune` train calls in Qwen 3.5's format, `convert litertlm` writes LiteRT-LM's own `tool_call_config` into the bundle, which LiteRT-LM reads from 0.19.0 on, and `<|im_end|>` into its stop tokens, and `verify` measures the calls the runtime returns against a float reference that also stops at `<|im_end|>` (#194).
- `convert litertlm` of a Gemma 4 E2B or E4B checkpoint trained with `--declarations` packs a template that writes nothing between a system message and the declarations, as the checkpoint's own chat template does, so an app that sends a system message with its tools is served the prompt the model was trained on (#193).
- NVIDIA's Nemotron 3.5 Bolt E2B and E4B take the runtime's tool path: with `--declarations` they train calls in Gemma 4's format, and `convert litertlm` packs LiteRT-LM's Gemma 4 template edited to render as Bolt's own chat template does, an assistant's text before its calls included (#192).
- Qwen3 0.6B and 1.7B and Qwen2.5 0.5B and 1.5B Instruct take the runtime's tool path: `prepare`, `tune`, `verify` and `bundle` with `--declarations` train and measure calls as JSON between `<tool_call>` markers, keep the declarations in the order written, and `convert litertlm` packs LiteRT-LM's Qwen 3 or Qwen 2.5 template for a checkpoint trained with them (#191).
- LFM2.5-350M, -1.2B-Instruct and -1.2B-Thinking and LFM2-700M, -2.6B and -2.6B-Exp take the runtime's tool path: with `--declarations`, `prepare` and `tune` train calls in LFM2's Python-list format and `verify` measures the calls the runtime returns; `convert litertlm` types every LFM bundle `lfm2`, the only type LiteRT-LM reads LFM calls from (#189).
- NVIDIA's Nemotron 3.5 Bolt E2B and E4B (`-BF16`) through `tune` and `convert litertlm`, and E2B's LoRA files (attention only), with the rules of the Gemma 4 variant they were post-trained from; the bundle carries that variant's LiteRT-LM template rather than their own chat template (#188).
- Gemma 4 E2B and E4B take the runtime's tool path: with `--declarations`, `prepare` and `tune` train calls in Gemma 4's format, `convert litertlm` packs LiteRT-LM's Gemma 4 template, which renders the declarations as training did, and `verify` measures the calls the runtime returns (#187).
- `verify` on the CPU gives the tool path and the float reference 30 seconds a prompt beyond their hour, so a large model's split is not cut off (#187).
- LLM `verify` keeps a complete float reference run under `LITETUNE_CACHE_DIR` and reuses it when the reference folder, prompts, settings, environment, device and host are the same (#185).
- LiquidAI's LFM2.5-230M, -1.2B-Thinking, -1.2B-JP, -1.2B-JP-202606 and -2.6B and LFM2-700M, -2.6B and -2.6B-Exp through `tune`, `convert litertlm`, `convert onnx`, LoRA files (attention only) and decisions (#181).
- `convert litertlm` refuses the exporter's `--use_short_conv_composite` and `--apply_gpu_composites` for LFM2 and LFM2.5 checkpoints, whose bundles LiteRT-LM 0.20.0's GPU does not run with them (#181).
- The bundle check of an int4 LoRA base whose output projection shares the embedding table requires every embedding lookup to read that table as the projection does, and refuses block zero points on any int4 weight (#182).
- `convert litertlm --recipe int4` of a SmolVLA policy computes the block-32 int4 weights with GPTQ, calibrated on frames of the split's training episodes (the split `tune` recorded, or `--calibration-data`), and checks the file holds them (#180).
- `int4` now stands for `dynamic_wi4b32_afp32`, the embedding table at int4 too; `dynamic_wi4b32_emb8_afp32` still builds the int8-table layout (#179).
- `convert litertlm --no-externalize-embedder --recipe int4` stores a tied embedding table once, rounded to nearest, with GPTQ on the other weights (#179).
- `convert litertlm --lora-slots` computes an int4 base's weights with GPTQ, on `--calibration-data`, the training split `tune` recorded or rows the model writes itself, and checks the bundle holds them (#178).
- NVIDIA's GR00T N1.7 robot policy (LeRobot's `groot`) through `convert litertlm` (four LiteRT graphs per recipe, fp32, fp16, int8 and int4) and `verify --scorer action` (actions offline, task success in LIBERO's simulator on Linux x86-64); `tune` takes it with GR00T's defaults and has not been run on it yet (#177).
- `verify --scorer action` runs the LIBERO closed loop's float reference on the candidate's device class, the CPU for a CPU candidate and CUDA for a GPU one, and reuses a cached reference only from that class (#177).
- `verify --scorer action` sizes the closed loop's processes by a container's memory limit where one is set, not the host's memory (#177).
- `verify --scorer action` reads a LIBERO dataset whose cameras are `image` and `wrist_image` as LIBERO and runs the LIBERO suites its tasks come from (#177).
- `convert litertlm --recipe int4` (and `dynamic_wi4b32_afp32`) now computes the int4 weights with GPTQ, calibrated on the training split `tune` recorded or on `--calibration-data`, and checks the bundle holds them; without calibration rows it rounds to nearest as before and says why (#176).
- LiquidAI's LFM2.5-350M and LFM2.5-1.2B-Instruct through `tune`, `convert litertlm`, `convert onnx`, LoRA files (attention only) and decisions (#174).
- LeRobot's SmolVLA robot policy through `prepare` (a LeRobot dataset split by episode), `tune` (LeRobot's training, full or LoRA), `convert litertlm` (one LiteRT file per recipe, fp32, fp16, int8 and int4), `convert onnx` (fp32 and int8) and `verify --scorer action` (actions offline, task success in LIBERO's simulator on Linux x86-64) (#175).
- `verify` keeps the float side of a LIBERO closed loop in `LITETUNE_CACHE_DIR` and reuses it for every recipe, also on another machine (#175).
- `verify` prints a resolved conversion cost on the line under the status on every path, without changing the status or the exit code (#175).

## 0.11.2 — 2026-12-10
- Rename a `schema` field in your rows that is not a JSON Schema: rows that give one are now structured output, prepared, scored by `json-schema` and measured with the reply constrained to the schema, and the bundle carries the schema (#171).
- LoRA files on one base are no longer marked experimental (#168).
- The site's Where to run it and docs/apps.md name each runtime that loads a `.litertlm`, a LoRA file on its base or an ONNX folder, LiteRT-LM first (#170).

## 0.11.1 — 2026-12-09
- Export a Gemma 4 E2B base again with `convert litertlm --lora-slots`, and convert its adapters for it, to send it audio clips: the base now carries the audio encoder beside the vision one; `verify --lora-file` and `bundle --lora-file` now take text, tool calls, pictures and audio clips as well as decisions, and `tune --delivery adapter` takes rows with a picture or a clip on Gemma 4 E2B (#166).
- Point `verify --model` at `<output-dir>/cpu-int8` where it was `<output-dir>/int8`: `convert onnx` now builds fp32, fp16, int8 and int4 into a folder per execution provider each works on (`cpu-`, `cuda-`, `webgpu-`), `verify --backend gpu` measures the CUDA and WebGPU ones, and `convert litertlm --recipe` takes fp32, fp16, int8 and int4, `--npu` int8 and int4 (#165).
- Pass `--adapter-targets attention` to `tune --delivery adapter` for a base exported with attention slots only, the default before this release, or export the base again and convert each adapter for it again; `tune --delivery adapter` now trains the seven projections and `convert litertlm --lora-slots` adds MLP slots by default, except on Gemma 4 E2B, and `verify --lora-file` needs `--float-twin` for such a base (#164).
- Verify and bundle again a `choice` decision calibrated without out-of-scope rows: its abstain threshold is now certified to keep the error on answered rows within 5 % with 95 % confidence, and `verify` fails with "no certifiable threshold" where the calibration rows cannot show that (#163).

## 0.11.0 — 2026-12-07
- Use `litetune convert litertlm` where you ran `litetune convert`: the format is now a subcommand, and a bare `convert` stops with a usage error (#155).
- `litetune convert onnx` writes an fp32 or int8 folder onnxruntime-genai loads on the CPU for Gemma 3 270M/1B, Qwen3 0.6B/1.7B and Qwen2.5 0.5B/1.5B Instruct, and `verify` runs such a folder on the CPU and measures it against the float reference (#155).
- `convert litertlm --lora-slots` and `tune --delivery adapter` take Gemma 4 E2B, with slots sized per layer, none for k and v on its KV-shared layers, attention only, and a base that carries the vision encoder (#160).
- `convert litertlm --lora-slots` and `tune --delivery adapter` take Qwen 3.5, with attention slots on its full-attention layers, and `--lora-slot-targets all` / `--adapter-targets all` add MLP slots for Qwen 3, Qwen 2.5, MiniCPM5 and Qwen 3.5 (#159).
- `convert litertlm --lora-slots` and `tune --delivery adapter` take Qwen 3, Qwen 2.5 and MiniCPM5: their bases export through `export_hf` with LoRA slots litetune adds in the exporter's process (#154).
- `google/gemma-4-E2B-it` trains, converts and verifies on rows that carry a 16 kHz mono 16-bit WAV clip (`audio`), in a new `train-audio` environment; rows with an `audio` field and no `--base-model`, or for another id of the gemma-4-e2b family, are now refused at `prepare` (#158).
- Each site page has its own title, description and heading, unknown addresses get a 404 page, sitemap dates are each page's last commit, and the README and PyPI open with a one-sentence summary of litetune (#156).
- The README is a short entry page; the rest moved to `docs/*.md`, one question per page, rendered on the site at `/docs` with an overview page (#162).

## 0.10.4 — 2026-12-05
- `verify --backend npu` runs an LLM bundle `convert --npu` compiled for a Qualcomm SoC on a phone found through adb, scored against the float reference; a decision checkpoint is refused there (#151).

## 0.10.3 — 2026-12-05
- `convert --npu PTL|LNL` and `verify --backend npu` run on an Intel NPU on the Windows machine litetune runs on, and `verify --backend npu` on a Qualcomm phone found through adb (`ANDROID_SERIAL` when several are attached); EmbeddingGemma 2's convert now runs in an environment of its own, `embed-export` (#148).

## 0.10.2 — 2026-12-03
- `tune` shows its epoch, step, loss and an estimate of the training time left while it trains, on stderr, for LLM and EmbeddingGemma 2 runs (#141).
- `verify --dump-rows PATH` writes every scored held-out row, with each side's answer and verdict, to a local JSONL file; the manifest records its path and sha256 (#142).
- An LLM `tune` that runs out of MPS memory starts again on the CPU after removing what it wrote under `model/` and `adapter/`, and `verify`'s float reference is generated again on the CPU; both say so (#143).
- `tune --resume` continues a stopped LLM run from the checkpoint it keeps at every epoch end and every 200 steps, and a checkpoint left in the output directory is refused without it (#144).

## 0.10.1 — 2026-12-03
- Decisions can ship as LoRA files on one shared base (experimental): `convert --lora-slots` exports the base, `tune --delivery adapter` trains q, k, v and o, `convert --for-base` writes the file, `verify --lora-file` and `bundle --lora-file` measure it and carry its decision; FunctionGemma and Gemma 3 270M and 1B only, LiteRT-LM 0.20.0's PyPI wheel (#139).
- `--adapter-targets all` with `convert --lora-slot-targets all` adds the MLP's projections under attention slot names, which relies on undocumented LiteRT-LM 0.20.0 behaviour; `verify` then needs `--float-twin` (#139).

## 0.10.0 — 2026-11-28
- Re-verify EmbeddingGemma 2 picture fine-tunes and re-embed stored picture vectors: `verify` runs on LiteRT-LM 0.20.0, as flutter_edge_ai_litertlm 1.22.0 does, whose picture vectors differ from 0.19.1's; text, tool-call and decision results on the CPU are unchanged (#136).
- `towers` says why it refuses a bundle that keeps a TFLiteWeights section with no min_runtime_version of 0.19.0 or later: litert-lm-builder 0.20.0 rewrites its metadata (#136).

## 0.9.1 — 2026-11-11
- `convert` of an EmbeddingGemma 2 checkpoint failed in 0.9.0; it converts again (#127).
- `tune --tasks` trains several image questions into one EmbeddingGemma 2 fine-tune, and `prepare` rows take a `group` (#128).
- Mirrored training copies are the question's: `"mirror"` in questions.json; the 0.9.0 `--mirror` and `--mirror-swap` flags are gone (#128).
- Embedding `verify` runs its float reference on CUDA or MPS when there is one, as `tune` does (#128).

## 0.9.0 — 2026-11-10
- Running a decision bundle on an Intel Arc GPU? Convert it again: up to 0.8.2 decision bundles carry a `prefill_8` signature on which an Arc B390 answered wrong (#125).
- `verify` runs on LiteRT-LM 0.19.1; conversion keeps 0.8.2's export set, and every family measured gave 0.18.0's numbers (#125).
- Decisions score right after the prefill on 0.19.1 (mode `plain`), and `convert` names `--prefill_lengths=128` only (#125).

## 0.8.2 — 2026-11-08
- `verify` of a Gemma 4 picture bundle on the CPU, the default backend, ended `failed_harness` in 0.8.1; it runs again (#123).

## 0.8.1 — 2026-11-08
- Ran `verify --backend gpu` on Linux where it refused a software adapter (llvmpipe, e.g. before installing `libegl1`)? Delete the `…_mldrift_*cache.bin` files beside that model and run its text, picture or tool-path GPU verify again (#119).
- GPU verify runs of text, pictures and the tool path use a cache directory of their own, so one built on a software adapter is not read (#119).
- A picture model's vision encoder can be given the GPU in `convert` and `verify --backend gpu` (#120).
- MEASUREMENTS has why the decision failed on two integrated Intel Arc GPUs (#121).

## 0.8.0 — 2026-11-07
- `prepare`, `tune`, `convert` and `verify` fine-tune EmbeddingGemma 2 on images and write the encoder into Google's text-vision file (#110).
- `prepare`, `tune`, `convert` and `verify` fine-tune Gemma 4 E2B on rows that carry a picture; the bundle keeps its vision encoder (#115).
- `convert --npu` compiles an EmbeddingGemma 2 image checkpoint for Qualcomm NPUs (#113).
- `verify --backend gpu` runs an EmbeddingGemma 2 image file on a Mac's GPU (#112).
- `verify --backend gpu` runs on Windows and Linux, and a run on a software adapter fails the harness (#117).
- `verify --with-base` fetches Google's file in the reference's environment, so it runs on Windows (#114).
- MEASUREMENTS has the beans image file on Intel Panther Lake and Lunar Lake (#116).
- Both Models tabs on the site use the same card, with no scores on it (#111).

## 0.7.3 — 2026-11-02
- Ran `verify` on an M4/M5 Mac's CPU at more than one thread? Run it again (#105).
- `verify` uses one CPU thread on Apple M4/M5, where results depended on the thread count (#105).
- A decision's float reference runs on a Mac's GPU (MPS) (#101).
- `convert --npu` compiles an EmbeddingGemma 2 encoder for Qualcomm NPUs (#103).
- `convert --npu` compiles LLM generation bundles for Qualcomm NPUs (#107).
- Windows, Python 3.10: an interrupt during a stage takes effect at once (#100, #102).

## 0.7.2 — 2026-10-30
- `verify --backend gpu` runs on macOS for an EmbeddingGemma 2 file and for a decision bundle, whose option scoring is repeated until the scores settle; refused elsewhere (#98).
- `verify` scores a decision's float reference sixteen rows at a time, the most padded batch first, checked row by row, falling back to one row at a time if it differs (#97).

## 0.7.1 — 2026-10-29
- `tune` computes the logits and the loss only where a token is supervised, and trains a model of 400 million parameters or more with gradient checkpointing, so gemma-4-E2B-it fits a 40 GB GPU on long rows; no flag, the loss is unchanged (#95).
- `tune` and `verify` comments and reports no longer say the training attention reaches evaluation or export; a CUDA out-of-memory ending names the run's micro-batch and length (#95).
- `verify` reports the app's default abstention for an EmbeddingGemma 2 decider, and MEASUREMENTS.md which calibration suits a fine-tuned file (#94).

## 0.7.0 — 2026-10-27
- `tune`, `convert` and `verify` fine-tune EmbeddingGemma 2 for one decision and write it into Google's own `.litertlm`, for flutter_edge_ai's `EmbeddingModel.createDecider`; measured on banking77 end to end (#92).
- An MPS run on a Mac starts at warn memory pressure and on 2 GiB available, and says so in its report (#91).
- MEASUREMENTS.md reports the three passing decision bundles on a Galaxy S24, CPU and GPU (#90).

## 0.6.0 — 2026-10-22
- `tune`, `convert` and `verify` take Qwen3-1.7B and Qwen2.5-1.5B-Instruct, measured on banking77 (#88).
- Three new families: Granite 4.1, MiniCPM5 and Qwen 3.5, each measured on banking77; `verify` gives a Qwen 3.5 bundle an Engine per prompt, since a shared one leaks state between prompts (#88).
- A template's single turns are checked with the start token the runtime prepends, so a template that prints its own BOS is converted rather than refused (#88).
- Decisions are accepted for every family with a rule, and measured on emotion on one or two models of each; `verify` needs `--float-twin` for every family but Gemma 3 text (#88).
- A decision's states and options are refused when they hold any supported family's control text, or one of the tokenizer's own special tokens when `prepare` has it (#88).
- The `litetune.decision` section records how the runtime scored the options, `rewind` or `fresh_engine` (#88).

## 0.5.1 — 2026-10-19
- `prepare` and `verify` say a `noul` question has been measured on two tasks, not one, and MEASUREMENTS.md adds SST-2 as `noul` and irony trained for four and six epochs, which verify passed where two epochs were refused (#85).
- `bundle` no longer says it records nothing that was measured beside the measurements `--verify-manifest` put in `report.json`: the limitation is now about the synthesised `manifest.json`, which lists no stages, and the bundle no longer claims a run's record it was not given (#86).

## 0.5.0 — 2026-10-18
- `prepare --questions`, `tune --decision`, `verify` and `bundle` train, measure and package a model that answers with one of the options an app passes, for flutter_edge_ai's proposed `InferenceModel.createDecider`: one `.litertlm` that carries the question, the options and the calibration in a `litetune.decision` section, measured on `google/gemma-3-270m-it` only (#82).
- `convert` exports a checkpoint that records a decision with `--prefill_lengths=8,128` unless the caller sets it (#82).
- `bundle` writes a decision's section only when verify passed or was inconclusive; with any other status it ships the file without one, taking out a section an earlier bundle left, and exits with verify's status (#82, #83).
- `convert` reports a `litetune.json` beside the checkpoint that is there but cannot be read -- a directory, a dangling link, a FIFO or a device -- as a limitation, where it took it for absent (#80).

## 0.4.3 — 2026-10-14
- Convert a Qwen3 bundle again if an application holds a conversation with it: every Qwen3 bundle earlier litetune converted without a template of the caller's carries Qwen's own chat template, which LiteRT-LM's conversation cannot render past the first message, so the second message fails (#78).
- `convert` checks that each bundle's chat template renders single turns as the checkpoint was trained and holds a LiteRT-LM conversation, says in its report when one does not, and gives Qwen3 LiteRT-LM's own Qwen 3 template (#78).
- On Windows each stage runs in a job object: a timeout, Ctrl-C, Ctrl-Break or a forced kill of litetune stops everything the stage started, and Ctrl-Break exits 4 (#77).
- On Windows a stage that closes its pipes and then hangs keeps its output, and on Python 3.10 a usage error with stderr closed exits 4 rather than 120 (#77).

## 0.4.2 — 2026-10-12
- A stage whose pinned packages publish no wheel for this platform and Python is refused before pip, naming the package: `convert` on Windows, a 32-bit or ARM64 Python on Windows, Intel macOS, macOS before 12 and older glibc; `LITETUNE_ALLOW_MISSING_WHEELS=1` lets pip try anyway, and litetune now depends on `packaging` (#74).
- `tune` runs on Python 3.13 on Linux x86_64, with `sentencepiece` 0.2.1 there and 0.2.0 on 3.10 – 3.12 as before (#74).
- On Windows, JSON written by PowerShell is read, console output and help no longer raise on characters the code page lacks, `convert` touches no checkpoint before its environment stands, and the test suite runs in CI (#74).
- `verify`'s float reference decodes greedily without the checkpoint's own `generation_config` penalties, and names any it left out; the Qwen2.5 references measured here applied `repetition_penalty` 1.1, and re-measured without it their figures are unchanged (#73).

## 0.4.1 — 2026-10-12
- A Qwen3 0.6B or Qwen2.5 0.5B Instruct bundle litetune 0.4.0 converted from a checkpoint it did not recognise -- another organisation's copy, or a fine-tune under its own name -- has no block that reads LiteRT-LM 0.18.0's parts: convert it again; one converted from Qwen's own repositories at their current revisions, or what `tune` made from them, is unaffected (#71).
- `convert` puts the text-parts block in front of the checkpoint's own chat template instead of a packaged copy, and reads the template back from every bundle it writes (#71).
- Exporter flags passed with `--flag=` are read as the exporter reads them and forms it would read differently are refused; Gemma 4 refuses any model-type override and an embedder opt-out (#71).
- Stage environments link the interpreter instead of copying it, so a Python that loads libpython relative to itself, such as uv 0.10.6's CPython on macOS, can provision them (#70).

## 0.4.0 — 2026-10-11
- Convert a Qwen3 0.6B or Qwen2.5 0.5B Instruct bundle again for an app on LiteRT-LM 0.18.0, as flutter_edge_ai_litertlm 1.10.0 ships: 0.18.0 hands the template a list of parts, which their checkpoint templates do not read, and the user's text is lost or every send fails (#67).
- Convert again any bundle `convert` wrote to a relative `--output-dir` on Python 3.10 or 3.11: it has no GPU activation key, which its report named, and on a GPU backend it answers wrong (#67).
- `verify` runs the candidate on litert-lm 0.18.0 and `convert` packs with litert-lm-builder 0.18.0; every published number re-measured on it equals its 0.17.1 number, Qwen's on bundles converted again (#67).
- The Qwen3 0.6B and Qwen2.5 0.5B Instruct rules pack the checkpoint's own chat template behind a block that reads 0.18.0's parts, and `verify` names a rendering that came back empty or without the prompt (#67).
- `litetune towers` drops a Gemma 4 bundle's vision and audio towers, or adds them from another bundle (#68).
- The site and README say which device, backend and runtime each number was measured on (#65), and FunctionGemma's measurement notes describe Flutter Edge AI's native tool path (#66).

## 0.3.0 — 2026-10-03
- Re-run a timed-out `verify` only if you rely on its reference-backend provenance: 0.1.5 through 0.2.1 could record `unknown` after the float-reference model had already reached a device; generated answers and scores are unaffected (#63).
- `tune` and `verify`'s float reference can use Apple GPUs through Metal/MPS with unified-memory safeguards; `tune --micro-batch-size` exposes gradient accumulation, and `LITETUNE_DEVICE=cpu` forces CPU execution (#63).

## 0.2.1 — 2026-09-29
- The four-bit recipes on the four banking77 checkpoints are re-measured on litert-lm 0.17.1, beside their 0.16.1 numbers (#60).
- The tuned Gemma 4 E2B's eight-bit pair is re-measured on litert-lm 0.17.1, beside its 0.16.1 numbers (#61).
- The site's Qwen2.5-0.5B card no longer calls its channelwise four-bit scores usable (#60).

## 0.2.0 — 2026-09-28
- Re-run `verify` for any model you ship on litert-lm 0.17.1, as flutter_gemma_litertlm 1.8.0 does — 0.1.x measured on 0.16.1, and the two runtimes do not give the same answers (#55).
- `verify` runs the candidate on litert-lm 0.17.1, and `convert` pins litert-torch-nightly 0.10.0.dev20260926 with litert-lm-builder 0.17.1 and the quantizer, LiteRT and converter packages it requires (#55).
- Every `verify` manifest records the litert-lm version its candidate ran on and the host's CPU (only on the CPU backend is that what computed the answers), and says so when it could not read either (#55).
- `bundle` records in `established_against` the runtime and CPU its verify manifest recorded, with the CPU's features where the manifest has them (#55, #56).
- The tool path refuses grammar-on decoding for a bundle without a SentencePiece tokenizer, which litert-lm 0.17.1 would decode without the grammar (#55).
- `tune` accepts a tool call whose integer argument fits in 64 bits but not in a double, as litert-lm 0.17.1 returns it exact (#55).
- FunctionGemma's tool path and the four banking77 eight-bit pairs are re-measured on litert-lm 0.17.1, beside their 0.16.1 numbers (#56, #57).
- The published numbers say which runtime they were taken on; the four-bit recipes and Gemma 4 are not yet re-measured (#55, #58).

## 0.1.9 — 2026-09-26
- `verify --backend gpu` measures the converted model on litert-lm's GPU backend, passing fp32 activations itself and naming it when the bundle alone would get something else (#53).
- On macOS a GPU run is recorded as measured on the GPU only when the kernel shows its process doing GPU work; elsewhere, and when the reading is not conclusive, the manifest says the GPU was asked for (#53).
- Every manifest says whether the candidate's backend was observed or only asked for (#52).
- `verify` generates a whole split in one litert-lm process through the runtime's Python API rather than one `litert-lm run` per prompt; the split's budget is still the per-prompt timeout times its prompts, so one hung prompt can use the rest's share (#50).
- A LoRA run on Gemma 4 adapts the text tower only, where before it stopped in peft on the vision and audio projections, and `metrics.json` records what peft matched (#48).
- Gemma 4 E2B is measured end to end on banking77, and litetune's seven LoRA projections against peft's default two (#48).
- Qwen2.5-0.5B-Instruct is a checked family and is measured on banking77 (#47).
- The site renders MEASUREMENTS.md, and each measured model's card links to the section that measured it (#49).
- Each measured model's card says what the model is and what it is for (#49, #51).

## 0.1.8 — 2026-09-20
- Re-run any `verify` whose host does not default to UTF-8 — Windows always, POSIX with a locale like `en_US.ISO8859-1` — the runtime's generations were decoded in the host's encoding, so a non-ASCII answer scored as a wrong one (#44).
- Re-make any bundle or split written on Windows — text writes turned LF into CRLF, so a bundle's declarations did not hash to its own contract and a split's `content_sha256` differed from the same rows elsewhere (#44).
- Re-run any stage that crashed on Windows and was reported as a failed model — an exit code carrying a terminating NTSTATUS is now read as a kill, which is `could not check` (#44).
- A generation whose bytes did not decode is a harness error, not a scored answer; U+FFFD from the model still scores (#44).
- Stage subprocesses are given UTF-8 on both sides of the pipe, and a host value that would decide it is replaced and said (#44).
- `prepare`, `tune`, `verify` and `bundle` run on Windows; `convert` cannot, and the refusal now names `litert-converter` and what to do instead (#45).
- A failed install names the distribution pip could not find rather than printing its trace (#45).
- `gemma-3-1b-it` on banking77, measured: four bits cost it 8.83 points against the 270M's 34.83 (#43).

## 0.1.7 — 2026-09-19
- Re-prepare and re-train any FunctionGemma tool-call split made with 0.1.6 or earlier — its calls carry no call markers, so the runtime's tool path returns no call (#41).
- Re-run any `runtime_rendered` `verify` against a reference whose chat template writes `<bos>` itself, such as Gemma 3 and FunctionGemma — the reference was prompted with two (#40).
- Re-train `runtime_rendered` any checkpoint trained `prerendered` on bare prompts that an app serves through its chat template — neither training nor `verify` saw that template (#40).
- Breaking: `tune` refuses a `--prompt-mode` its training prompts contradict; `--force-prompt-mode` overrides and records it (#40).
- `--prompt-mode` is optional: `tune` reads it off the prompts, `verify` and `bundle` from the training record, and each refuses a value that disagrees (#40).
- `verify` in `runtime_rendered` checks that both sides get the same token ids before it generates (#40).
- Reasoning blocks are removed from both sides before scoring (#40).
- Qwen3-0.6B is a checked family, `dynamic_wi4b32_emb8_afp32` is litetune's own recipe, and both are measured on banking77 (#40).
- Tool declarations are an input to `prepare`, `tune`, `verify` and `bundle`; shapes the runtime and the chat template render differently are refused (#41).
- `verify` measures a model whose runtime renders its declarations through the runtime's tool path, grammar off and on; a reply the runtime cannot parse is a wrong answer (#41).
- `tune` refuses a completion the runtime would not read back as its call, and a call to a tool the split does not declare (#41).
- `bundle` ships declarations in the order the model learned, and refuses a set the training run did not record (#41).
- Scoring ends a Gemma 4 turn at `<turn|>` and `<|tool_response>`, so the comparisons 0.1.6 refused now run, and bundles list both as stop tokens (#37).
- The README's NPU mask boundary is per model, not a formula to carry to another (#38).

## 0.1.6 — 2026-09-13
- Re-run any `tune`, `convert` or `verify` done with `PYTHONPATH` set — it outranked the stage's pinned packages while the manifest named the pin (#33).
- Run `litetune env --clean` if `PIP_TARGET`, `PIP_PREFIX` or `PIP_ROOT` was set when a stage first provisioned — pip installed elsewhere and the environment was marked ready (#33).
- A timeout, Ctrl-C, `kill` or a dropped connection stops everything the stage spawned (#33, #34).
- A stage's last output is no longer cut off at one pipe buffer (#34).
- `pip install` during provisioning runs under the same guard (#34).
- Ready means the marker is a file and the interpreter exists (#33, #34).

## 0.1.5 — 2026-09-08
- Re-run anything scored with `--scorer exact-text` on 0.1.4 or earlier — the reference ended in a turn marker and scored 0.0000 (#18).
- Re-run any `tune` done on a CUDA machine — it trained on the CPU (#19).
- An accelerator failure is recorded as a fact about the machine, not a failed fine-tune (#19).
- `gemma-3-270m-it` on banking77, measured (#22).

## 0.1.4 — 2026-09-05
- `convert` writes `prefer_activation_type = fp32`; without it the GPU floods `<pad>`.
- `convert --json` records each bundle's `exports[].gpu_activation`.

## 0.1.3 — 2026-09-04
- The native tool path works; 0.1.2 bundles carried a template LiteRT-LM cannot execute.
- `tune` writes `litetune.json`, so `convert` applies that family's export flags.
- An unidentified `gemma3_text` checkpoint is refused, not guessed.
- `--base-model` and `--train-metrics` identify a checkpoint trained elsewhere.

## 0.1.2 — 2026-09-04
- `litetune env` lists the cached stage environments; `--clean` removes them.
- The README's disk figures are measured rather than guessed.

## 0.1.1 — 2026-09-04
- `verify --scorer` chooses what correct means: `tool-call` or `exact-text`.

## 0.1.0 — 2026-09-04
- First release: `prepare`, `tune`, `convert`, `verify`, `bundle`; every check passed, failed or could-not-check, and the exit code is the verdict.
- Measured on `functiongemma-270m-it` with `google/mobile-actions`.
