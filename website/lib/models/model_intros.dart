import 'measured_cards.dart';

/// A model page's opening paragraph, and the one figure its share image
/// carries.
///
/// Written for the page, not copied from `MEASUREMENTS.md`: what the model
/// is, what it was fine-tuned on and how the float model scored, what int8
/// and, where measured, int4 cost, and what litetune converts it to and where
/// it has run. The section it sits above is the source, shown verbatim under
/// it. Every number here is one of the [sources]' own, as they print it --
/// `test/model_intros_test.dart` refuses a number that occurs in none of them
/// -- or the card's (its name, checkpoint and `what`).
///
/// [sources] are heading ids of `MEASUREMENTS.md`: each section runs to the
/// next heading of its level or higher, subsections included, and must name
/// the card's checkpoint. [headline] is one conversion cost with its interval,
/// as a source prints it, named by its recipe.
typedef ModelIntro = ({String text, List<String> sources, String headline});

/// Each model page's intro, by the card's slug.
const Map<String, ModelIntro> kModelIntros = {
  "functiongemma-270m": (
    text:
        "FunctionGemma 270M (`google/functiongemma-270m-it`) has Gemma 3 270M's architecture and declares the same `gemma3_text` model type. Fine-tuned with LoRA on the single-call rows of google/mobile-actions (5794 trained, 640 held out), the float model scored 0.9250 ±0.0204 exact match in transformers. Converted with `dynamic_wi8_afp32` and run through the runtime's tool path, the bundle cost +0.0141 ±0.0092, resolved on 9 discordant rows, on LiteRT-LM 0.18.0 as on 0.17.1, with the runtime's grammar on or off. litetune converts it to LiteRT-LM and refuses an ONNX folder, because onnxruntime-genai's template engine fails on its template given tools. Tuned int8 bundles have run on an Intel Xeon CPU and on a Galaxy S24's CPU and GPU, the published checkpoint on a Mac's GPU, and its base weights, through an earlier toolchain, on a Qualcomm SM8750 NPU in a Galaxy S25.",
    sources: [
      "what-the-run-established-that-the-table-does-not-show",
      "the-same-model-through-the-runtimes-tool-path",
      "the-0171-re-measurements-again-on-litert-lm-0180",
      "the-same-checkpoints-as-onnx-folders",
      "the-headline-numbers",
      "the-cpu-and-the-gpu-on-a-mac",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0141 ±0.0092",
  ),
  "gemma-3-270m": (
    text:
        "Gemma 3 270M is a Gemma 3 text model of 268M parameters, 168M of them in embeddings for a 262,144-token vocabulary. Fine-tuned with LoRA on 2,400 rows of banking77 intent classification (77 labels), it scored 0.6717 ±0.0376 exact match in float on 600 held-out rows. On LiteRT-LM 0.17.1 int8 cost −0.0067 ±0.0179 with `dynamic_wi8_afp32` and −0.0033 ±0.0113 with `weight_only_wi8_afp32`, neither resolved, and LiteRT-LM 0.18.0 gave the same costs on the same bundles. Four bits rounded to nearest in blocks of 32 cost it +0.3650 ±0.0518 (`dynamic_wi4b32_afp32`) on 0.17.1; on another banking77 fine-tune measured on LiteRT-LM 0.20.0, int4 cost +0.4700 ±0.0554 rounded to nearest and +0.0217 ±0.0259 by GPTQ; as an ONNX folder of a third fine-tune, on a Mac's CPU, int4 cost +0.0817 ±0.0325, resolved, and int4-tuned +0.0017 ±0.0150. litetune converts it to LiteRT-LM and to ONNX, and fine-tunes of this revision have run on a CPU through LiteRT-LM, as an int8 ONNX folder on a Mac's CPU, and on a Galaxy S25 Ultra's Qualcomm SM8750 NPU, where the converted file cost +0.0117 ±0.0238 against its float32 model, not resolved.",
    sources: [
      "what-four-bits-cost",
      "a-second-family-and-the-second-scorer",
      "gemma-3-270m-on-litert-lm-0171",
      "the-0171-re-measurements-again-on-litert-lm-0180",
      "four-bits-on-litert-lm-0171",
      "int4-by-gptq",
      "int4-tuned-on-language-models",
      "the-same-checkpoints-as-onnx-folders",
      "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
    ],
    headline: "int8 (dynamic_wi8_afp32): −0.0067 ±0.0179",
  ),
  "gemma-3-1b": (
    text:
        "Gemma 3 1B is the larger of the two Gemma 3 text sizes litetune's `gemma-3-text` rule covers: 999,885,952 parameters, 302M of them in embeddings for the same 262,144-token vocabulary as the 270M. Fine-tuned with LoRA on 2,400 rows of banking77 intent classification (77 labels), it scored 0.7533 ±0.0345 exact match in float on 600 held-out rows, where the untuned base scored 0.0000. On LiteRT-LM 0.17.1 int8 cost +0.0100 ±0.0113 with `dynamic_wi8_afp32` and +0.0000 ±0.0065 with `weight_only_wi8_afp32`, neither resolved, and LiteRT-LM 0.18.0 gave the same costs on the same bundles. Four bits rounded to nearest in blocks of 32 cost it +0.0833 ±0.0296 (`dynamic_wi4b32_afp32`) on 0.17.1; on another banking77 fine-tune measured on LiteRT-LM 0.20.0, int4 cost +0.0667 ±0.0265 rounded to nearest and +0.0083 ±0.0157 by GPTQ. litetune converts it to LiteRT-LM and to ONNX, and it has run on a CPU through LiteRT-LM.",
    sources: [
      "the-same-family-four-times-the-size",
      "what-four-bits-cost",
      "gemma-3-1b-on-litert-lm-0171",
      "the-0171-re-measurements-again-on-litert-lm-0180",
      "four-bits-on-litert-lm-0171",
      "int4-by-gptq",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0100 ±0.0113",
  ),
  "qwen3-0-6b": (
    text:
        "Qwen3 0.6B is a text-only model from the Qwen 3 family. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.6983 exact match on 600 held-out rows. On LiteRT-LM 0.17.1, int8 cost +0.0000 ±0.0103 with `dynamic_wi8_afp32` and +0.0050 ±0.0073 with `weight_only_wi8_afp32`, neither resolved, and bundles converted again gave the same costs on LiteRT-LM 0.18.0. On a second banking77 fine-tune on LiteRT-LM 0.20.0, int4 rounded to nearest cost +0.0317 ±0.0242 and int4 by GPTQ +0.0017 ±0.0135. litetune converts it to LiteRT-LM and ONNX; its LiteRT-LM bundles have run on an Intel Xeon CPU, on a Galaxy S24's CPU and GPU (Qualcomm SM8650) and on a Galaxy S25 Ultra's NPU (Qualcomm SM8750).",
    sources: [
      "a-fourth-family-and-the-first-that-is-not-gemma",
      "qwen3-06b-on-litert-lm-0171",
      "the-banking77-sections-on-litert-lm-0171",
      "the-0171-re-measurements-again-on-litert-lm-0180",
      "int4-by-gptq",
      "what-four-bits-cost",
      "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0000 ±0.0103",
  ),
  "qwen3-1-7b": (
    text:
        "Qwen3 1.7B is the next size up in the Qwen 3 family, 1,720,574,976 parameters, text only, and it ships the 0.6B's chat template byte for byte. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.7400 exact match on 600 held-out rows. On LiteRT-LM 0.18.0, int8 cost +0.0017 ±0.0098 with `dynamic_wi8_afp32` and +0.0017 ±0.0086 with `weight_only_wi8_afp32`, neither resolved. litetune converts it to LiteRT-LM and ONNX, and its bundles have run on an Intel Xeon CPU.",
    sources: ["the-two-qwen-families-one-size-up"],
    headline: "int8 (dynamic_wi8_afp32): +0.0017 ±0.0098",
  ),
  "qwen3-8b": (
    text:
        "Qwen3 8B is the largest Qwen 3 size litetune has measured, 8,190,735,360 parameters, text only, with the 0.6B's chat template byte for byte. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.7917 exact match on 600 held-out rows, and 0.8100 with the base held in 4 bits while the adapter trained, a difference that is not resolved. On LiteRT-LM 0.20.0, int8 (`dynamic_wi8_afp32`) cost +0.0083 ±0.0142 on the first and +0.0033 ±0.0146 on the second, neither resolved, and int4 by GPTQ +0.0167 ±0.0131 on the first. litetune converts it to LiteRT-LM, and its bundles have run on an Intel Xeon CPU.",
    sources: ["a-lora-on-a-4-bit-base-qlora"],
    headline: "int8 (dynamic_wi8_afp32): +0.0083 ±0.0142",
  ),
  "qwen2-5-0-5b-instruct": (
    text:
        "Qwen2.5 0.5B Instruct is the instruction-tuned 0.5B model of the Qwen 2.5 family, 494,032,768 parameters, text only. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.7700 exact match on 600 held-out rows. On LiteRT-LM 0.17.1, int8 cost +0.0000 ±0.0092 with `dynamic_wi8_afp32` and −0.0017 ±0.0057 with `weight_only_wi8_afp32`, neither resolved, and bundles converted again gave the same costs on LiteRT-LM 0.18.0. On a second banking77 fine-tune on LiteRT-LM 0.20.0, int4 rounded to nearest cost +0.0783 ±0.0267 and int4 by GPTQ +0.0133 ±0.0153; as an ONNX folder of another fine-tune, on a Mac's CPU, int4 cost +0.0283 ±0.0193, resolved, and int4-tuned −0.0050 ±0.0098. litetune converts it to LiteRT-LM and ONNX: its LiteRT-LM bundles have run on an Intel Xeon CPU and on a Galaxy S25 Ultra's NPU (Qualcomm SM8750), and ONNX folders of separate fine-tunes on CPUs, with CUDA and WebGPU on an NVIDIA Tesla T4, and with WebGPU on an Apple M5 Pro.",
    sources: [
      "a-fifth-family-and-the-first-where-channelwise-four-bits-answered",
      "qwen25-05b-on-litert-lm-0171",
      "the-banking77-sections-on-litert-lm-0171",
      "the-0171-re-measurements-again-on-litert-lm-0180",
      "int4-by-gptq",
      "int4-tuned-on-language-models",
      "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
      "the-same-checkpoints-as-onnx-folders",
      "webgpu-on-a-mac",
      "cuda-and-webgpu-on-linux-and-the-cpus-int4",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0000 ±0.0092",
  ),
  "qwen2-5-1-5b-instruct": (
    text:
        "Qwen2.5 1.5B Instruct is the next size up in the Qwen 2.5 family, 1,543,714,304 parameters, text only, and it ships the 0.5B Instruct's chat template byte for byte. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.7683 exact match on 600 held-out rows. On LiteRT-LM 0.18.0, int8 cost −0.0033 ±0.0113 with `dynamic_wi8_afp32` and −0.0050 ±0.0073 with `weight_only_wi8_afp32`, neither resolved. litetune converts it to LiteRT-LM and ONNX, and its bundles have run on an Intel Xeon CPU.",
    sources: ["the-two-qwen-families-one-size-up"],
    headline: "int8 (dynamic_wi8_afp32): −0.0033 ±0.0113",
  ),
  "qwen3-5-0-8b": (
    text:
        "Qwen3.5 0.8B is the smallest of the three Qwen 3.5 sizes litetune measures, 752,393,024 parameters, measured here on text; 18 of its 24 layers use linear attention instead of full attention. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.7800 exact match on 600 held-out rows. On LiteRT-LM 0.18.0, int8 cost +0.0033 ±0.0113 with `dynamic_wi8_afp32`, unresolved, and −0.0117 ±0.0098 with `weight_only_wi8_afp32`, resolved: that file scored above its float model. Its block-32 int4 bundle, which LiteRT-LM 0.20.0's CPU refused, opens there once litetune gives the 448 blocks stored with a scale of 0 a positive one. Further banking77 tunes, converted to ONNX Runtime GenAI folders, gave their float model's text on all 300 held-out rows at fp32 on a Mac and at fp16 on an NVIDIA A100, where int4 cost +0.0267 ±0.0244, resolved.",
    sources: [
      "three-more-families-granite-41-minicpm5-and-qwen-35",
      "qwen35-through-the-runtimes-tool-path",
      "qwen-35-int4-blocks-stored-with-a-scale-of-0",
      "qwen-35-as-onnx-folders",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0033 ±0.0113",
  ),
  "qwen3-5-2b": (
    text:
        "Qwen3.5 2B is the middle one of the three Qwen 3.5 sizes litetune measures, 1,881,825,088 parameters, measured here on text, and it ships the 0.8B's chat template byte for byte. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.8000 exact match on 600 held-out rows. On LiteRT-LM 0.18.0, int8 cost +0.0167 ±0.0122 with `dynamic_wi8_afp32`, resolved, and +0.0033 ±0.0050 with `weight_only_wi8_afp32`, unresolved. Further banking77 tunes, converted to ONNX Runtime GenAI folders, gave their float model's text on all 300 held-out rows at fp32 on a Mac and at fp16 on an NVIDIA A100, and no lower precision's cost resolved.",
    sources: [
      "three-more-families-granite-41-minicpm5-and-qwen-35",
      "qwen35-through-the-runtimes-tool-path",
      "qwen-35-as-onnx-folders",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0167 ±0.0122",
  ),
  "qwen3-5-4b": (
    text:
        "Qwen3.5 4B is the largest of the three Qwen 3.5 sizes litetune measures, 4,205,751,296 parameters; its own chat template opens a think block by default, so litetune trains, converts and verifies it with thinking off. LoRA-tuned on 2,400 rows of banking77 intent classification, its float model scored 0.8533 exact match on 300 held-out rows. On LiteRT-LM 0.20.0's CPU, int8 cost −0.0067 ±0.0100 with `dynamic_wi8_afp32` and int4 by GPTQ cost +0.0033 ±0.0146 with `dynamic_wi4b32_afp32`, neither resolved. Tuned on google/mobile-actions, it scored 0.9266 exact match through the runtime's tool path, where int8 cost 0.0000 ±0.0047, and an adapter trained on its own runs as a LoRA file on an int8 base. As ONNX Runtime GenAI folders it gave its float model's text on all 300 rows at fp32 on a Mac's CPU and WebGPU, and a second tune did at fp16 on an NVIDIA A100; no lower precision's cost resolved.",
    sources: ["qwen35-4b-with-thinking-off", "qwen-35-as-onnx-folders"],
    headline: "int4 (dynamic_wi4b32_afp32): +0.0033 ±0.0146",
  ),
  "minicpm5-1b": (
    text:
        "MiniCPM5-1B is OpenBMB's text-only model, with 1,080,632,832 parameters. It was fine-tuned with LoRA on banking77 intent classification over 2,400 training rows, and the float model scored 0.7167 ±0.0361 by exact text match on 600 held-out rows. On litert-lm 0.18.0, dynamic int8 (`dynamic_wi8_afp32`) cost +0.0100 ±0.0122 and weight-only int8 cost +0.0000 ±0.0092; neither cost is resolved. litetune converts it to a LiteRT-LM bundle, which ran on the CPU backend. A separate banking77 fine-tune, converted for the NPU of a Qualcomm SM8750, ran on a Galaxy S25 Ultra through LiteRT-LM 0.18.0 at a cost of +0.0067 ±0.0146 against its float32 model.",
    sources: [
      "three-more-families-granite-41-minicpm5-and-qwen-35",
      "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0100 ±0.0122",
  ),
  "granite-4-1-3b": (
    text:
        "Granite 4.1 3B is IBM's text-only checkpoint `ibm-granite/granite-4.1-3b`, with 3,402,836,480 parameters. It was fine-tuned with LoRA on banking77 intent classification over 2,400 training rows, and the float model scored 0.7800 ±0.0331 by exact text match on 600 held-out rows. On litert-lm 0.18.0, dynamic int8 (`dynamic_wi8_afp32`) cost −0.0083 ±0.0135 and weight-only int8 cost +0.0017 ±0.0057; neither cost is resolved. litetune converts it to a LiteRT-LM bundle, which ran on the runtime's CPU backend.",
    sources: ["three-more-families-granite-41-minicpm5-and-qwen-35"],
    headline: "int8 (dynamic_wi8_afp32): −0.0083 ±0.0135",
  ),
  "lfm2-5-350m": (
    text:
        "LFM2.5-350M is a text-only Liquid AI checkpoint with 354,483,968 parameters: 6 attention layers and 10 short-convolution layers. It was fine-tuned with LoRA on banking77 intent classification over 2,400 training rows, and the float model scored 0.7383 ±0.0352 by exact text match on 600 held-out rows. On litert-lm 0.20.0, int8 (`dynamic_wi8_afp32`) cost −0.0067 ±0.0122, which is unresolved. int4 rounded to nearest, with the embedding table at int8, cost +0.0383 ±0.0242, which is resolved; int4 by GPTQ, on another LFM2.5-350M fine-tune on LiteRT-LM 0.20.0, cost +0.0033 ±0.0146, which is not. litetune converts it to LiteRT-LM bundles, which ran on an Apple M5 Pro's CPU, and to ONNX folders: on onnxruntime-genai 0.20.0 the CPU int8 and int4 folders cost −0.0033 ±0.0065 and −0.0150 ±0.0188.",
    sources: ["liquidai-lfm25", "int4-by-gptq"],
    headline: "int8 (dynamic_wi8_afp32): −0.0067 ±0.0122",
  ),
  "lfm2-5-230m": (
    text:
        "LFM2.5-230M is a smaller text-only Liquid AI LFM2.5 checkpoint, with 6 attention layers and 8 short-convolution layers. It was fine-tuned with LoRA on banking77 intent classification over 2,400 training rows, and the float model scored 0.7250 ±0.0357 by exact text match on 600 held-out rows. On litert-lm 0.20.0, int8 (`dynamic_wi8_afp32`) cost 0.0000 ±0.0139 and int4 by GPTQ, with the embedding table also at int4, cost 0.0000 ±0.0185; neither cost is resolved. litetune converts it to LiteRT-LM bundles and ONNX folders, both run on a Linux x86-64 CPU, where on onnxruntime-genai 0.20.0 the ONNX int8 folder cost +0.0050 ±0.0098 and the int4 folder +0.0367 ±0.0207, which is resolved. A second fine-tune ran on an NVIDIA T4 GPU through Vulkan, where int8 cost −0.0017 ±0.0073.",
    sources: ["more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b"],
    headline: "int8 (dynamic_wi8_afp32): 0.0000 ±0.0139",
  ),
  "lfm2-700m": (
    text:
        "LFM2-700M is a text-only checkpoint from Liquid AI's LFM2 line, with 6 attention layers and 10 short-convolution layers. It was fine-tuned with LoRA on banking77 intent classification over 2,400 training rows, and the float model scored 0.7767 ±0.0333 by exact text match on 600 held-out rows. On litert-lm 0.20.0, int8 (`dynamic_wi8_afp32`) cost −0.0017 ±0.0086 and int4 by GPTQ, with the embedding table also at int4, cost +0.0067 ±0.0139; neither cost is resolved. litetune converts it to LiteRT-LM bundles and ONNX folders, and both ran on a Linux x86-64 CPU. On onnxruntime-genai 0.20.0 the ONNX int8 and int4 folders cost +0.0050 ±0.0057 and +0.0133 ±0.0167.",
    sources: ["more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b"],
    headline: "int8 (dynamic_wi8_afp32): −0.0017 ±0.0086",
  ),
  "lfm2-5-2-6b": (
    text:
        "LFM2.5-2.6B is a text-only Liquid AI checkpoint with 8 attention layers and 22 short-convolution layers, and its prompt ends in an opened `<think>` block. It was fine-tuned with LoRA on an NVIDIA T4 on banking77 intent classification over 2,400 training rows, and the float model scored 0.7950 ±0.0323 by exact text match on 600 held-out rows. On litert-lm 0.20.0, int8 (`dynamic_wi8_afp32`) cost +0.0050 ±0.0098, which is unresolved. Its four-bit bundles, rounded to nearest and by GPTQ, were refused at Engine creation by that runtime's CPU backend, so none was scored. litetune converts it to LiteRT-LM bundles and ONNX folders, and both ran on a Linux x86-64 CPU; on onnxruntime-genai 0.20.0 the ONNX int8 folder cost +0.0017 ±0.0050 and the int4 folder +0.0183 ±0.0150, which is resolved.",
    sources: ["more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b"],
    headline: "int8 (dynamic_wi8_afp32): +0.0050 ±0.0098",
  ),
  "gemma-4-e2b": (
    text:
        "Gemma 4 E2B is Google's Gemma 4 model of 5.1 billion parameters, a language model with audio and vision towers beside it. Fine-tuned with LoRA on 205 modules of its language model over 2,400 rows of banking77 intent classification, it scored 0.7700 ±0.0337 exact match in float on 600 held-out rows. On another Gemma 4 E2B banking77 fine-tune (revision 3e22461f), on LiteRT-LM 0.17.1, int8 cost +0.0083 ±0.0108 with `dynamic_wi8_afp32` and +0.0050 ±0.0057 with `weight_only_wi8_afp32`, neither resolved, and the same on 0.18.0. On LiteRT-LM 0.20.0 this checkpoint's float32 `.litertlm` scored as the float model did (0.0000, 0 discordant rows), and int4 cost +0.0583 ±0.0255 rounded to nearest and +0.0200 ±0.0160 by GPTQ, both resolved; on LiteRT-LM 0.21.0, from one more GPTQ run, int4 cost +0.0233 ±0.0131, resolved, and int4-tuned −0.0017 ±0.0142. litetune converts it to LiteRT-LM, and this checkpoint has run on a Linux Intel Xeon CPU.",
    sources: [
      "what-the-projection-set-is-worth-on-this-family",
      "nvidia-nemotron-35-bolt-e2b-and-e4b",
      "gemma-4-e2b",
      "int4-tuned-on-language-models",
      "gemma-4-e2b-on-litert-lm-0171",
      "the-0171-re-measurements-again-on-litert-lm-0180",
    ],
    headline: "int4 (GPTQ): +0.0200 ±0.0160",
  ),
  "gemma-4-e4b": (
    text:
        "Gemma 4 E4B is the larger of the two Gemma 4 E sizes litetune measures: LoRA on its language model reaches 258 modules (34,881,536 parameters) where E2B's reaches 205, and its float32 `.litertlm` is 32,547,133,536 bytes against E2B's 20,134,074,464. Fine-tuned with LoRA on 2,400 rows of banking77 intent classification, it scored 0.8050 ±0.0317 exact match in float on 600 held-out rows. On LiteRT-LM 0.20.0 its float32 `.litertlm` scored as the float model did (0.0000, 0 discordant rows), and int4 rounded to nearest cost +0.0367 ±0.0196, resolved; on LiteRT-LM 0.21.0 int4 by GPTQ cost +0.0050 ±0.0127 and int4-tuned +0.0033 ±0.0113, neither resolved. litetune converts it to LiteRT-LM, and this checkpoint has run on a Linux Intel Xeon CPU.",
    sources: [
      "nvidia-nemotron-35-bolt-e2b-and-e4b",
      "int4-tuned-on-language-models",
    ],
    headline: "int4 (rounded to nearest): +0.0367 ±0.0196",
  ),
  "gemma-4-31b": (
    text:
        "Gemma 4 31B is the largest model litetune has measured, 31,273,086,512 parameters. Its weights take 58.3 GiB in bfloat16, so on a 40 GB A100 `tune` holds the base in 4 bits while the adapter trains, with nothing passed to ask for it. Tuned on 2,400 rows of banking77 intent classification, it scored 0.7900 ±0.0326 exact match on 600 held-out rows. On LiteRT-LM 0.20.0, int8 (`dynamic_wi8_afp32`) cost −0.0400 ±0.0600 on 50 of those rows, not resolved. litetune converts it to LiteRT-LM, a 32,237,966,720-byte bundle that took 368 GiB of memory to make, and it has run on an Intel Xeon CPU.",
    sources: ["a-lora-on-a-4-bit-base-qlora"],
    headline: "int8 (dynamic_wi8_afp32): −0.0400 ±0.0600",
  ),
  "nemotron-3-5-bolt-e2b": (
    text:
        "Nemotron 3.5 Bolt E2B is NVIDIA's post-train of Gemma 4 E2B: a text model with audio and vision towers beside it. It was fine-tuned with LoRA on its text tower, on an NVIDIA A100, on banking77 intent classification over 2,400 training rows, and the float model scored 0.7900 ±0.0326 by exact text match on 600 held-out rows. On litert-lm 0.20.0 its fp32 bundle cost 0.0000, int4 rounded to nearest +0.0483 ±0.0229 and int4 by GPTQ +0.0167 ±0.0153, both resolved; the GPTQ figure is from a bundle `convert` refused at the time and verified as written. On litert-lm 0.21.0 a new GPTQ run's int4 cost +0.0100 ±0.0185 and int4-tuned −0.0067 ±0.0113, neither resolved; litetune converts it to a LiteRT-LM bundle, which ran on litert-lm 0.20.0's CPU backend on Intel Xeon machines.",
    sources: [
      "nvidia-nemotron-35-bolt-e2b-and-e4b",
      "int4-tuned-on-language-models",
    ],
    headline: "int4 (GPTQ): +0.0167 ±0.0153",
  ),
  "nemotron-3-5-bolt-e4b": (
    text:
        "Nemotron 3.5 Bolt E4B is NVIDIA's post-train of Gemma 4 E4B, the larger size beside Bolt E2B. It was fine-tuned with LoRA on its text tower, on an NVIDIA A100, on banking77 intent classification over 2,400 training rows, and the float model scored 0.8233 ±0.0305 by exact text match on 600 held-out rows. On litert-lm 0.20.0 its fp32 bundle cost 0.0000, and int4 rounded to nearest cost +0.0267 ±0.0185, which is resolved; on litert-lm 0.21.0 int4 by GPTQ cost +0.0067 ±0.0122 and int4-tuned +0.0100 ±0.0103, neither resolved. litetune converts it to a LiteRT-LM bundle, which ran on litert-lm 0.20.0's CPU backend on Intel Xeon machines.",
    sources: [
      "nvidia-nemotron-35-bolt-e2b-and-e4b",
      "int4-tuned-on-language-models",
    ],
    headline: "int4 (rounded to nearest): +0.0267 ±0.0185",
  ),
  "lfm2-5-vl-450m": (
    text:
        "LFM2.5 VL 450M is Liquid AI's vision-language model: a SigLIP2 vision tower and a projector in front of an LFM2 text decoder, here at revision `fc6221ca`. Fine-tuned with LoRA on its text decoder on 865 pictures of bean leaves, each with its label, the float model answered 0.8267 of 300 held-out pictures exactly in transformers. Converted with `dynamic_wi8_afp32` to a 531,155,136-byte bundle, it cost −0.0167 ±0.0173 on LiteRT-LM 0.21.0 with text and vision on the CPU and −0.0033 ±0.0196 with text on the Mac's GPU, neither resolved. Fine-tuned on text rows of `google/mobile-actions` with seven tool declarations, it takes tool calls through LiteRT-LM's tool path: the float model made 0.9266 of 640 held-out calls exactly, and its int8 bundle cost +0.0016 ±0.0053 on the CPU, unresolved. litetune converts it to LiteRT-LM and to ONNX, and the bundle has run on an Apple M5 Pro's CPU and GPU.",
    sources: [
      "lfm25-vl-450m-on-beans-pictures",
      "lfm2-and-lfm25-through-the-runtimes-tool-path",
      "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): −0.0167 ±0.0173",
  ),
  "smolvlm2-500m": (
    text:
        "SmolVLM2 500M is Hugging Face's vision-language model: a SigLIP vision tower and a connector in front of a Llama text decoder, here at revision `4cde9d20`. Fine-tuned with LoRA on its text decoder on 865 pictures of bean leaves, each with its label, the float model answered 0.8267 of 300 held-out pictures exactly in transformers. Converted with `dynamic_wi8_afp32`, the bundle cost +0.0100 ±0.0196 on LiteRT-LM 0.21.0 with text and vision on the CPU and −0.0033 ±0.0113 with text on the Mac's GPU, and the ONNX `cpu-int8` folder +0.0033 ±0.0146 on onnxruntime-genai's CPU, none of them resolved. litetune converts it to LiteRT-LM and to ONNX, and both have run on an Apple M5 Pro.",
    sources: [
      "smolvlm2-500m-on-beans-pictures",
      "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): +0.0100 ±0.0196",
  ),
  "internvl3-1b": (
    text:
        "InternVL3 1B is OpenGVLab's vision-language model: an InternViT vision tower and a projector in front of a Qwen2 text decoder, here at revision `014c0583`. Fine-tuned with LoRA on its language model on 865 pictures of bean leaves, each with its label, the float model answered 0.8600 of 300 held-out pictures exactly in transformers. Converted with `dynamic_wi8_afp32`, the bundle cost 0.0000 ±0.0207 on LiteRT-LM 0.21.0 with text and vision on the CPU and −0.0033 ±0.0196 with text on the Mac's GPU, and the ONNX `cpu-int8` folder −0.0033 ±0.0173 on onnxruntime-genai's CPU, none of them resolved. litetune converts it to LiteRT-LM and to ONNX, and both have run on an Apple M5 Pro.",
    sources: [
      "internvl3-1b-on-beans-pictures",
      "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): 0.0000 ±0.0207",
  ),
  "embeddinggemma-2": (
    text:
        "EmbeddingGemma 2 is Google's embedding model; litetune fine-tunes its text tower and writes the weights into Google's own `embeddinggemma-2-text-270m.litertlm`, which an app uses through flutter_edge_ai's `EmbeddingModel.createDecider` to answer with the option whose centroid of examples is nearest. Fine-tuned on banking77 intent classification (77 labels) over 9,158 training rows, the float32 fine-tune's 10-shot centroid decider scored 0.9312 on 2,617 held-out rows. In that run, on LiteRT-LM 0.18.0, the int8 file cost −0.0002 (per draw 0 to −0.0011, intervals up to ±0.0021) and the int4 file, which `convert litertlm` writes by default, cost +0.0037 (per draw +0.0019 to +0.0050, intervals about ±0.004), three of its five draws resolved. litetune converts it to LiteRT-LM, and the int8 file has run on an x86 CPU, an Apple M5 Pro's CPU and GPU, and a Galaxy S25 Ultra's CPU and, compiled ahead of time, its Qualcomm SM8750 NPU, where it cost −0.0004, unresolved in 5 of 5 draws.",
    sources: [
      "embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file",
      "the-cpu-and-the-gpu-on-a-mac",
      "embeddinggemma-2-on-a-qualcomm-npu",
    ],
    headline: "int8 (10-shot decider): −0.0002, intervals up to ±0.0021",
  ),
  "smolvla": (
    text:
        "SmolVLA is LeRobot's vision-language-action policy of about 450M parameters: it takes two camera images, the robot's state and an instruction, and returns a chunk of actions. LeRobot fine-tuned this checkpoint on lerobot/libero; made from its training split, litetune's int4 of it showed no loss of task success that LIBERO resolves, 400 episodes a side against a float policy, run in torch on the CPU, that succeeded in 0.8350 (±0.0364): tuned on a GPU it cost −0.0075 ±0.0357 as a 283 MB LiteRT file and −0.0050 ±0.0353 as a 349 MB ONNX graph, and with some layers kept at int8, as it is made without a GPU, −0.0100 ±0.0346 and −0.0050 ±0.0318. Against an earlier float run that succeeded in 0.8200 (±0.0377), the LiteRT files on ai-edge-litert 2.3.0's CPU accelerator cost +0.0025 ±0.0273 at fp32, −0.0175 ±0.0273 at fp16 and +0.0175 ±0.0298 at int8, and the fp16 ONNX graph in ONNX Runtime 1.32.0 +0.0050 ±0.0277, none of them resolved. litetune writes it as one LiteRT file or one ONNX graph per recipe, fp32, fp16, int8 and int4; the LiteRT files have run on an x86-64 CPU in LIBERO and offline on an Apple M5 Pro's CPU and Metal GPU, and the ONNX graphs on an x86-64 CPU.",
    sources: ["a-robot-policy-smolvla-in-libero"],
    headline: "int4 tuned (LiteRT): −0.0075 ±0.0357",
  ),
  "gr00t-n1-7": (
    text:
        "GR00T N1.7 is NVIDIA's vision-language-action policy of about 3B parameters: it takes two camera images, the robot's state and an instruction, and returns a chunk of actions. NVIDIA fine-tuned this checkpoint on LIBERO-Spatial, and the float policy, run in torch on the CPU, succeeded in 0.93 (±0.0500) of its episodes in the libero_spatial suite, 100 per side. As LiteRT graphs on ai-edge-litert 2.3.0's CPU accelerator, fp32 and fp16 each cost −0.0100 ±0.0438, int8 −0.0100 ±0.0588 and int4, rounded to nearest, −0.0100 ±0.0519, none of them resolved. As ONNX graphs in ONNX Runtime 1.32.0 on the CPU, fp32 cost −0.0300 ±0.0438, fp16 +0.0100 ±0.0438, int8 (the file 0.12.3 wrote) −0.0100 ±0.0438 and int4 0.0000 ±0.0620, none of them resolved either. litetune writes it as four LiteRT graphs or five ONNX graphs per recipe, fp32, fp16, int8 and int4; the LiteRT graphs have run on an x86-64 CPU in LIBERO and offline on an Apple M5 Pro's CPU and Metal GPU, and the ONNX graphs on an x86-64 CPU.",
    sources: ["a-robot-policy-gr00t-n17-in-libero"],
    headline: "int4 (LiteRT, rounded to nearest): −0.0100 ±0.0519",
  ),
};

/// The intro of [run]'s page. Refused when it has none, so a new card cannot
/// ship a page without one.
ModelIntro introOf(MeasuredRun run) =>
    kModelIntros[run.slug] ??
    (throw StateError('${run.slug} has no intro in model_intros.dart'));
