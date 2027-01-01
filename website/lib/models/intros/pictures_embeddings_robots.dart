import '../model_intros.dart';

/// The picture, embedding and robot cards' intros, by card slug; see
/// [ModelIntro].
const Map<String, ModelIntro> kPictureEmbeddingRobotIntros = {
  "lfm2-5-vl-450m": (
    about:
        "LFM2.5-VL-450M is Liquid AI's refreshed version of LFM2-VL-450M, built on the LFM2.5-350M backbone; it takes text and images. Its vision encoder is SigLIP2 NaFlex, 86M parameters; it handles images up to 512×512 pixels without upscaling and splits larger ones into 512×512 tiles with a thumbnail for global context. Its context length is 32,768 tokens, its languages are English, Arabic, Chinese, French, German, Japanese, Korean, Portuguese and Spanish, and it supports function calling for text-only input.",
    licence: (
      name: "LFM Open License v1.0",
      link: "https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on its text decoder on the beans pictures of bean leaves, 865 for training and 300 held out, each asked for its label: the float model answered 0.8267 of the 300 held-out pictures exactly in transformers.",
        sources: [
          "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8267",
            cost: "−0.0167 ±0.0173",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4 by GPTQ",
            float: "0.8267",
            cost: "+0.0033 ±0.0196",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4-tuned",
            float: "0.8267",
            cost: "−0.0067 ±0.0226",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8267",
            cost: "−0.0033 ±0.0196",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int4 by GPTQ",
            float: "0.8267",
            cost: "+0.0167 ±0.0173",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int4-tuned",
            float: "0.8267",
            cost: "0.0000 ±0.0185",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "ONNX Runtime GenAI, Apple M5 Pro CPU",
            precision: "int4-tuned",
            float: "0.8267",
            cost: "−0.0067 ±0.0131",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned with LoRA on the single-call rows of google/mobile-actions with the dataset's seven tool declarations, converted as text-only bundles and asked through LiteRT-LM's tool path, the float model scored 0.9266 exact match on 640 held-out calls.",
        sources: ["lfm2-and-lfm25-through-the-runtimes-tool-path"],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "fp32",
            float: "0.9266",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.9266",
            cost: "+0.0016 ±0.0053",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4 by GPTQ",
            float: "0.9266",
            cost: "+0.0109 ±0.0110",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU",
            precision: "int8",
            float: "0.9266",
            cost: "0.0000 ±0.0047",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): −0.0167 ±0.0173",
  ),
  "smolvlm2-500m": (
    about:
        "SmolVLM2-500M-Video is a multimodal model developed by Hugging Face that takes videos, images and text and generates text, for tasks such as answering questions about media, comparing visual content or transcribing text from images. It is based on Idefics3, with SigLIP as its image encoder and SmolLM2 as its text decoder. Its config gives the text model a context of 8,192 tokens, and the card lists English as its language.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on its text decoder on the beans pictures of bean leaves, 865 for training and 300 held out, each asked for its label: the float model answered 0.8267 of the 300 held-out pictures exactly in transformers.",
        sources: [
          "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8267",
            cost: "+0.0100 ±0.0196",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4 by GPTQ",
            float: "0.8267",
            cost: "−0.0100 ±0.0236",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8267",
            cost: "−0.0033 ±0.0113",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int4 by GPTQ",
            float: "0.8267",
            cost: "−0.0167 ±0.0146",
            verdict: CostVerdict.gain,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "ONNX Runtime GenAI, Apple M5 Pro CPU",
            precision: "int8, `cpu-int8` folder",
            float: "0.8267",
            cost: "+0.0033 ±0.0146",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned with LoRA on its text decoder on CLEVRER's descriptive questions about 101 clips, split by clip, 797 rows for training and 307 held out, each asked to answer in one word: the float model answered 0.4984 of the 307 held-out rows exactly in transformers.",
        sources: ["smolvlm2-500m-on-video-clevrer"],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.4984",
            cost: "−0.0261 [−0.0625, +0.0082]",
            verdict: CostVerdict.noise,
            source: "smolvlm2-500m-on-video-clevrer",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4 by GPTQ",
            float: "0.4984",
            cost: "+0.0065 [−0.0310, +0.0445]",
            verdict: CostVerdict.noise,
            source: "smolvlm2-500m-on-video-clevrer",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU",
            precision: "int8",
            float: "0.4984",
            cost: "−0.0098 [−0.0405, +0.0197]",
            verdict: CostVerdict.noise,
            source: "smolvlm2-500m-on-video-clevrer",
          ),
          (
            runtime: "ONNX Runtime GenAI, Apple M5 Pro CPU",
            precision: "int8, `cpu-int8` folder",
            float: "0.4984",
            cost: "0.0000 [−0.0235, +0.0235]",
            verdict: CostVerdict.noise,
            source: "smolvlm2-500m-on-video-clevrer",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): +0.0100 ±0.0196",
  ),
  "internvl3-1b": (
    about:
        "InternVL3-1B-hf is the Hugging Face Transformers implementation of OpenGVLab's InternVL3-1B, a multimodal large language model of the InternVL3 series, which takes images and text. Its language component is initialised from a pre-trained Qwen2.5 base model: its config pairs an `internvl_vision` encoder with a `qwen2` text model of 24 layers and a context of 32,768 tokens. The card tags it multilingual. The project is released under the MIT License, and its pre-trained Qwen2.5 component is licensed under the Qwen License.",
    licence: (
      name: "Qwen License Agreement",
      link:
          "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on its language model on the beans pictures of bean leaves, 865 for training and 300 held out, each asked for its label: the float model answered 0.8600 of the 300 held-out pictures exactly in transformers.",
        sources: [
          "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8600",
            cost: "0.0000 ±0.0207",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4 by GPTQ",
            float: "0.8600",
            cost: "+0.0200 ±0.0226",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4-tuned",
            float: "0.8600",
            cost: "+0.0067 ±0.0185",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.8600",
            cost: "−0.0033 ±0.0196",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int4 by GPTQ",
            float: "0.8600",
            cost: "+0.0333 ±0.0244",
            verdict: CostVerdict.loss,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU (text), CPU (vision)",
            precision: "int4-tuned",
            float: "0.8600",
            cost: "+0.0133 ±0.0207",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
          (
            runtime: "ONNX Runtime GenAI, Apple M5 Pro CPU",
            precision: "int8, `cpu-int8` folder",
            float: "0.8600",
            cost: "−0.0033 ±0.0173",
            verdict: CostVerdict.noise,
            source:
                "three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32, CPU): 0.0000 ±0.0207",
  ),
  "embeddinggemma-2": (
    about:
        "EmbeddingGemma 2 is an open multimodal embedding model built by Google DeepMind that maps text (code included), images and audio, and combinations of them, into one 768-dimensional vector space. It has 740M parameters in all: a 270M text model (a 130M transformer plus a 140M embedder), with vision (170M) and audio (300M) encoders that can be loaded only when needed. Its context window is 8,192 tokens, and it understands 100+ languages.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "Fine-tuned on banking77 intent classification (77 labels) over 9,158 training rows and written into Google's own text file, the float32 fine-tune's 10-shot centroid decider scored 0.9312 on 2,617 held-out rows. Each cost is over five draws of the decider's examples: their mean where the source prints one, else the range of the draws.",
        sources: [
          "embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file",
          "the-cpu-and-the-gpu-on-a-mac",
          "embeddinggemma-2-on-a-qualcomm-npu",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.18.0, Intel Xeon CPU",
            precision: "int8",
            float: "0.9312",
            cost: "−0.0002",
            verdict: CostVerdict.noise,
            source:
                "embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Intel Xeon CPU",
            precision: "int4",
            float: "0.9312",
            cost: "+0.0037",
            verdict: CostVerdict.loss,
            source:
                "embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.9312",
            cost: "−0.0011 to +0.0004",
            verdict: CostVerdict.noise,
            source: "the-cpu-and-the-gpu-on-a-mac",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, x86 CPU",
            precision: "int8",
            float: "0.9312",
            cost: "0.0000",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-a-qualcomm-npu",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Galaxy S25 Ultra CPU",
            precision: "int8",
            float: "0.9312",
            cost: "−0.0002",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-a-qualcomm-npu",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Apple M5 Pro GPU",
            precision: "int8",
            float: "0.9312",
            cost: "−0.0011 to +0.0023",
            verdict: CostVerdict.noise,
            source: "the-cpu-and-the-gpu-on-a-mac",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Galaxy S25 Ultra NPU (Qualcomm SM8750)",
            precision: "int8, compiled for SM8750",
            float: "0.9312",
            cost: "−0.0004",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-a-qualcomm-npu",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Galaxy S25 Ultra NPU (Qualcomm SM8750)",
            precision: "int8, compiled for SM8750 by `convert litertlm --npu`",
            float: "0.9312",
            cost: "−0.0004",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-a-qualcomm-npu",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned on the beans pictures of bean leaves, 865 for training and 300 held out, and written into Google's text-vision file, the float32 fine-tune's 10-shot centroid decider scored 0.9287 on the 300 held-out pictures. Each cost is the mean over five draws.",
        sources: ["embeddinggemma-2-on-images-beans"],
        rows: [
          (
            runtime: "LiteRT-LM 0.18.0, Intel Xeon CPU",
            precision: "int8",
            float: "0.9287",
            cost: "−0.0060",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-images-beans",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Intel Xeon CPU",
            precision: "int4",
            float: "0.9287",
            cost: "−0.0127",
            verdict: CostVerdict.noise,
            source: "embeddinggemma-2-on-images-beans",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned on pictures for three questions at once, the float32 fine-tune's 10-shot centroid decider scored 0.8719 on the steer question's 3,386 held-out pictures. Each cost is over five draws.",
        sources: ["on-litert-lm-0200"],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.8719",
            cost: "+0.0098",
            verdict: CostVerdict.loss,
            source: "on-litert-lm-0200",
          ),
          (
            runtime: "LiteRT-LM 0.19.1, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.8719",
            cost: "+0.0037",
            verdict: CostVerdict.noise,
            source: "on-litert-lm-0200",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned on six banking77 intents, 712 training rows and 204 held out, to show that the NPU commands run where they are documented to: the float model and every file litetune converted scored 0.9902 on the held-out rows.",
        sources: [
          "embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags",
        ],
        rows: [
          (
            runtime: "Intel Panther Lake NPU (Core Ultra X7 358H)",
            precision: "int8",
            float: "0.9902",
            cost: "0.0000",
            verdict: CostVerdict.noise,
            source:
                "embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags",
          ),
          (
            runtime: "Intel Lunar Lake NPU (Core Ultra 7 258V)",
            precision: "int8",
            float: "0.9902",
            cost: "0.0000",
            verdict: CostVerdict.noise,
            source:
                "embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags",
          ),
          (
            runtime: "Galaxy S25 Ultra NPU (SM8750)",
            precision: "int8",
            float: "0.9902",
            cost: "0.0000",
            verdict: CostVerdict.noise,
            source:
                "embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags",
          ),
        ],
      ),
    ],
    headline: "int8 (10-shot decider): −0.0002, intervals up to ±0.0021",
  ),
  "bge-small-en-v1-5": (
    about:
        "bge-small-en-v1.5 is the small English model of BGE, short for BAAI General Embedding, at version 1.5, which its card describes as having a more reasonable similarity distribution. It maps a text of up to 512 tokens to a 384-dimensional vector. It is a BERT encoder, BertModel, with 12 layers and a hidden size of 384.",
    licence: (
      name: "MIT License",
      link: "https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned on banking77 intent classification (77 labels) over 9,158 training rows and exported from the checkpoint itself, the float32 fine-tune's 10-shot centroid decider scored 0.8929 on 2,617 held-out rows. Each cost is the range of five draws of the decider's examples.",
        sources: ["bge-small-en-v15-a-decider-fine-tuned-and-exported"],
        rows: [
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.8929",
            cost: "0.0000 to +0.0031",
            verdict: CostVerdict.loss,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU",
            precision: "int8",
            float: "0.8929",
            cost: "−0.0008 to +0.0004",
            verdict: CostVerdict.noise,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro CPU",
            precision: "int4, GPTQ",
            float: "0.8929",
            cost: "+0.0004 to +0.0057",
            verdict: CostVerdict.loss,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "LiteRT-LM 0.21.0, Apple M5 Pro GPU",
            precision: "int4, GPTQ",
            float: "0.8929",
            cost: "0.0000 to +0.0061",
            verdict: CostVerdict.loss,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.8929",
            cost: "−0.0008 to +0.0004",
            verdict: CostVerdict.noise,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, WebGPU on the Apple M5 Pro GPU",
            precision: "int8",
            float: "0.8929",
            cost: "−0.0004 to +0.0008",
            verdict: CostVerdict.noise,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, Apple M5 Pro CPU",
            precision: "int4, rounded to nearest",
            float: "0.8929",
            cost: "−0.0011 to +0.0046",
            verdict: CostVerdict.loss,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, WebGPU on the Apple M5 Pro GPU",
            precision: "int4, rounded to nearest",
            float: "0.8929",
            cost: "−0.0011 to +0.0046",
            verdict: CostVerdict.loss,
            source: "bge-small-en-v15-a-decider-fine-tuned-and-exported",
          ),
        ],
      ),
    ],
    headline:
        "int8 (10-shot decider): −0.0008 to +0.0004, intervals up to ±0.0018",
  ),
  "smolvla": (
    about:
        "SmolVLA is a compact, efficient vision-language-action model, and this checkpoint is a policy trained with LeRobot from lerobot/smolvla_base on the lerobot/libero dataset. It takes two camera images of 256×256 pixels, a robot state of 8 values and a language instruction, and returns a chunk of 50 actions of 7 values each. Its config builds it on HuggingFaceTB/SmolVLM2-500M-Video-Instruct, of which it keeps 16 layers.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "LeRobot's own fine-tune, converted and measured by task success in LIBERO, 400 episodes a side; LeRobot trained it on all of lerobot/libero, so this measures conversion. The float policy ran three times, in torch on the CPU: it succeeded in 0.8350 of its episodes in the run the int4 files were measured against, and in 0.8200 in each of the two runs the fp32, fp16 and int8 files were (one for the LiteRT files, one for the ONNX file), and every cost below is against the float run of its own row.",
        sources: ["a-robot-policy-smolvla-in-libero"],
        rows: [
          (
            runtime: "ai-edge-litert 2.4.1, x86-64 CPU",
            precision: "int4 as litetune 0.13.0–0.13.3 wrote it on a GPU",
            float: "0.8350",
            cost: "−0.0075 ±0.0357",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.4.1, x86-64 CPU",
            precision:
                "int4 as litetune 0.13.0–0.13.3 wrote it without a GPU, some layers at int8",
            float: "0.8350",
            cost: "−0.0100 ±0.0346",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "fp32",
            float: "0.8200",
            cost: "+0.0025 ±0.0273",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "fp16, `weight_only_wf16_fc_afp32`",
            float: "0.8200",
            cost: "−0.0175 ±0.0273",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "int8, `dynamic_wi8_flat16_afp32`",
            float: "0.8200",
            cost: "+0.0175 ±0.0298",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "fp16",
            float: "0.8200",
            cost: "+0.0050 ±0.0277",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "int4 as litetune 0.13.0–0.13.3 wrote it on a GPU",
            float: "0.8350",
            cost: "−0.0050 ±0.0353",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision:
                "int4 as litetune 0.13.0–0.13.3 wrote it without a GPU, some layers at int8",
            float: "0.8350",
            cost: "−0.0050 ±0.0318",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-smolvla-in-libero",
          ),
        ],
      ),
    ],
    headline: "int4 tuned (LiteRT): −0.0075 ±0.0357",
  ),
  "gr00t-n1-7": (
    about:
        "GR00T N1.7 is an open, cross-embodiment foundation model from NVIDIA for generalized humanoid robot reasoning and skills, and this checkpoint is a policy trained with LeRobot on IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot. It uses a Cosmos-Reason2/Qwen3-VL backbone and a flow-matching action transformer to predict actions conditioned on vision, language and proprioception. It takes two camera images of 256×256 pixels (`wrist_image` and `image`) and a robot state of 8 values, and predicts chunks of 16 actions of 7 values each; the base model its config loads is GR00T-N1.7-3B.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "NVIDIA's own fine-tune, converted and measured by task success in LIBERO's libero_spatial suite, 100 episodes a side; NVIDIA trained it on every episode of this data, so this measures conversion. The float policy, in torch on the CPU, succeeded in 0.93 of its episodes.",
        sources: ["a-robot-policy-gr00t-n17-in-libero"],
        rows: [
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "fp32",
            float: "0.93",
            cost: "−0.0100 ±0.0438",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "fp16, `weight_only_wf16_fc_afp32`",
            float: "0.93",
            cost: "−0.0100 ±0.0438",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision: "int8, `dynamic_wi8_flat16_afp32`",
            float: "0.93",
            cost: "−0.0100 ±0.0588",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ai-edge-litert 2.3.0, x86-64 CPU",
            precision:
                "int4 as a litetune 0.11.2 development build wrote it, `dynamic_wi4b32_fb8_emb8_afp32`",
            float: "0.93",
            cost: "−0.0100 ±0.0519",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "fp32",
            float: "0.93",
            cost: "−0.0300 ±0.0438",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "fp16",
            float: "0.93",
            cost: "+0.0100 ±0.0438",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "int8, weight-only `MatMulNBits`",
            float: "0.93",
            cost: "−0.0100 ±0.0438",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "int4, weight-only `MatMulNBits`",
            float: "0.93",
            cost: "0.0000 ±0.0620",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-gr00t-n17-in-libero",
          ),
        ],
      ),
    ],
    headline: "int4 (LiteRT): −0.0100 ±0.0519",
  ),
  "pi05": (
    about:
        "π0.5 is a Vision-Language-Action (VLA) model with open-world generalization from Physical Intelligence, co-trained on robot demonstrations and large-scale multimodal data, and this checkpoint, trained and evaluated on LIBERO tasks, is a LeRobot fine-tune of lerobot/pi05_libero_base on HuggingFaceVLA/libero. It takes camera images of 256×256 pixels, a robot state of 8 values and a language instruction, and returns a chunk of 50 actions of 7 values each by flow matching; its config builds it on PaliGemma's gemma_2b with a gemma_300m action expert.",
    licence: (
      name: "Gemma Terms of Use",
      link: "https://ai.google.dev/gemma/terms",
    ),
    tasks: [
      (
        text:
            "LeRobot's own fine-tune, converted in four recipes and measured by task success in LIBERO's four suites, 400 episodes a side, its LiteRT and ONNX int8 on an x86-64 CPU. The float policy, in torch on the CPU, succeeded in 0.9600 of its episodes.",
        sources: ["a-robot-policy-π05-in-libero"],
        rows: [
          (
            runtime: "ai-edge-litert 2.4.1, x86-64 CPU",
            precision: "int8, `dynamic_wi8_flat16_afp32`",
            float: "0.9600",
            cost: "−0.0125 ±0.0177",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-π05-in-libero",
          ),
          (
            runtime: "ONNX Runtime 1.32.0, x86-64 CPU",
            precision: "int8, `matmul_nbits_int8_b32`",
            float: "0.9600",
            cost: "−0.0050 ±0.0170",
            verdict: CostVerdict.noise,
            source: "a-robot-policy-π05-in-libero",
          ),
        ],
      ),
    ],
    headline: "int8 (LiteRT): −0.0125 ±0.0177",
  ),
};
