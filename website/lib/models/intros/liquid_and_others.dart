import '../model_intros.dart';

/// The Liquid AI, OpenBMB and IBM cards' intros, by card slug; see [ModelIntro].
const Map<String, ModelIntro> kLiquidAndOtherIntros = {
  "minicpm5-1b": (
    about:
        "MiniCPM5-1B is a model of OpenBMB's MiniCPM5 series: a dense 1B Transformer built for on-device and local deployment, which takes text. It uses the standard `LlamaForCausalLM` architecture, with 1,080,632,832 parameters in 24 layers and grouped-query attention, 16 heads for Q and 2 for KV. Its context length is 131,072 tokens, one checkpoint serves both its Think and No Think chat modes, switched by `enable_thinking`, and its card lists English and Chinese.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification, twice. The float model scored 0.7167 on 600 held-out rows in one run; a second fine-tune, compiled for the NPU of a Qualcomm SM8750 and converted to ONNX folders, is measured against its own float32 model, which scored 0.6867 on 600 held-out rows; every cost below is against the float model of its own run.",
        sources: [
          "three-more-families-granite-41-minicpm5-and-qwen-35",
          "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
          "the-same-fine-tunes-exported-by-litert-torch-0111-2026-12-21",
          "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.18.0, CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7167",
            cost: "+0.0100 ±0.0122",
            verdict: CostVerdict.noise,
            source: "three-more-families-granite-41-minicpm5-and-qwen-35",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, CPU",
            precision: "int8, `weight_only_wi8_afp32`",
            float: "0.7167",
            cost: "+0.0000 ±0.0092",
            verdict: CostVerdict.noise,
            source: "three-more-families-granite-41-minicpm5-and-qwen-35",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, Galaxy S25 Ultra NPU (Qualcomm SM8750)",
            precision: "`convert litertlm --npu SM8750`",
            float: "0.6867",
            cost: "+0.0067 ±0.0146",
            verdict: CostVerdict.noise,
            source:
                "verify---backend-npu-on-sm8750-a-banking77-fine-tune-of-each-family-2026-12-05",
          ),
          (
            runtime: "LiteRT-LM, Galaxy S25 Ultra NPU (Qualcomm SM8750)",
            precision:
                "`convert litertlm --npu SM8750`, exported by litert-torch 0.11.1",
            float: "0.6867",
            cost: "+0.0033 ±0.0139",
            verdict: CostVerdict.noise,
            source:
                "the-same-fine-tunes-exported-by-litert-torch-0111-2026-12-21",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "fp32",
            float: "0.6867",
            cost: "0.0000 ±0.0050",
            verdict: CostVerdict.same,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.6867",
            cost: "+0.0083 ±0.0073",
            verdict: CostVerdict.loss,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "int4",
            float: "0.6867",
            cost: "+0.0267 ±0.0222",
            verdict: CostVerdict.loss,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, WebGPU on an Apple M5 Pro",
            precision: "fp32",
            float: "0.6867",
            cost: "0.0000 ±0.0050",
            verdict: CostVerdict.same,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, WebGPU on an Apple M5 Pro",
            precision: "int8",
            float: "0.6867",
            cost: "+0.0033 ±0.0080",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, WebGPU on an Apple M5 Pro",
            precision: "int4",
            float: "0.6867",
            cost: "+0.0333 ±0.0226",
            verdict: CostVerdict.loss,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, CUDA on an NVIDIA A100",
            precision: "fp16",
            float: "0.6867",
            cost: "0.0000 ±0.0050",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, CUDA on an NVIDIA A100",
            precision: "int4-tuned",
            float: "0.6867",
            cost: "−0.0033 ±0.0131",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4-tuned",
            float: "0.6867",
            cost: "−0.0017 ±0.0135",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0100 ±0.0122",
  ),
  "granite-4-1-3b": (
    about:
        "Granite-4.1-3B is a 3B parameter long-context instruct model from the Granite Team at IBM, fine-tuned from Granite-4.1-3B-Base by supervised finetuning and reinforcement learning alignment; it takes text. It is built on a decoder-only dense transformer architecture with GQA, RoPE, an MLP with SwiGLU, RMSNorm and shared input/output embeddings, in 40 layers. Its sequence length is 131,072 tokens, and it supports English, German, Spanish, French, Japanese, Portuguese, Arabic, Czech, Italian, Korean, Dutch and Chinese.",
    licence: (
      name: "Apache License 2.0",
      link: "https://www.apache.org/licenses/LICENSE-2.0",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification, twice. The float model scored 0.7800 on 600 held-out rows in one run; a second fine-tune, trained on an NVIDIA A100 and converted to ONNX folders, scored 0.8117 on 600 held-out rows; every cost below is against the float model of its own run.",
        sources: [
          "three-more-families-granite-41-minicpm5-and-qwen-35",
          "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.18.0, CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7800",
            cost: "−0.0083 ±0.0135",
            verdict: CostVerdict.noise,
            source: "three-more-families-granite-41-minicpm5-and-qwen-35",
          ),
          (
            runtime: "LiteRT-LM 0.18.0, CPU",
            precision: "int8, `weight_only_wi8_afp32`",
            float: "0.7800",
            cost: "+0.0017 ±0.0057",
            verdict: CostVerdict.noise,
            source: "three-more-families-granite-41-minicpm5-and-qwen-35",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.8117",
            cost: "0.0000 ±0.0050",
            verdict: CostVerdict.same,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.8117",
            cost: "−0.0017 ±0.0057",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.8117",
            cost: "+0.0083 ±0.0127",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, CUDA on an NVIDIA A100",
            precision: "fp16",
            float: "0.8117",
            cost: "0.0000 ±0.0050",
            verdict: CostVerdict.same,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, CUDA on an NVIDIA A100",
            precision: "int4-tuned",
            float: "0.8117",
            cost: "0.0000 ±0.0065",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4-tuned",
            float: "0.8117",
            cost: "0.0000 ±0.0080",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): −0.0083 ±0.0135",
  ),
  "lfm2-5-350m": (
    about:
        "LFM2.5-350M is a general-purpose, text-only instruction-tuned model of LFM2.5, Liquid AI's family of hybrid models designed for on-device deployment; LFM2.5 builds on the LFM2 architecture. It has 350M parameters in 16 layers, 10 double-gated convolution blocks and 6 GQA blocks, and a vocabulary of 65,536. Its context length is 32,768 tokens, and it covers English, Arabic, Chinese, French, German, Japanese, Korean, Portuguese and Spanish.",
    licence: (
      name: "LFM Open License v1.0",
      link: "https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification, twice, each on 600 held-out rows of its own split. The float model scored 0.7383 in one run and 0.7467 in the other; every cost below is against the float model of its own run.",
        sources: ["liquidai-lfm25", "int4-by-gptq", "int4-embeddings"],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Apple M5 Pro CPU",
            precision: "fp32, `none`",
            float: "0.7383",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Apple M5 Pro CPU",
            precision: "fp16, `weight_only_wf16_afp32`",
            float: "0.7383",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Apple M5 Pro CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7383",
            cost: "−0.0067 ±0.0122",
            verdict: CostVerdict.noise,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Apple M5 Pro CPU",
            precision: "int4, rounded to nearest, `dynamic_wi4b32_emb8_afp32`",
            float: "0.7383",
            cost: "+0.0383 ±0.0242",
            verdict: CostVerdict.loss,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Intel Xeon CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_emb8_afp32`",
            float: "0.7467",
            cost: "+0.0033 ±0.0146",
            verdict: CostVerdict.noise,
            source: "int4-embeddings",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Intel Xeon CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.7467",
            cost: "+0.0033 ±0.0139",
            verdict: CostVerdict.noise,
            source: "int4-embeddings",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Intel Xeon CPU",
            precision: "int4, rounded to nearest",
            float: "0.7467",
            cost: "+0.0283 ±0.0219",
            verdict: CostVerdict.loss,
            source: "int4-by-gptq",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "fp32",
            float: "0.7383",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "int8",
            float: "0.7383",
            cost: "−0.0033 ±0.0065",
            verdict: CostVerdict.noise,
            source: "liquidai-lfm25",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Apple M5 Pro CPU",
            precision: "int4",
            float: "0.7383",
            cost: "−0.0150 ±0.0188",
            verdict: CostVerdict.noise,
            source: "liquidai-lfm25",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned with LoRA on the single-call rows of google/mobile-actions and asked through LiteRT-LM's tool path, the float model scored 0.9125 exact match on 640 held-out calls.",
        sources: [
          "lfm2-and-lfm25-through-the-runtimes-tool-path",
          "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "fp32",
            float: "0.9125",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "fp16",
            float: "0.9125",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "int8",
            float: "0.9125",
            cost: "+0.0016 ±0.0081",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.9125",
            cost: "+0.0656 ±0.0225",
            verdict: CostVerdict.loss,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.9125",
            cost: "0.0000 ±0.0047",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.9125",
            cost: "0.0000 ±0.0047",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.9125",
            cost: "+0.0094 ±0.0123",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned with LoRA on dair-ai/emotion for two epochs, the float model scored 0.9100 on 600 held-out rows.",
        sources: ["int4-embeddings"],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Intel Xeon CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_emb8_afp32`",
            float: "0.9100",
            cost: "+0.0017 ±0.0086",
            verdict: CostVerdict.noise,
            source: "int4-embeddings",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Intel Xeon CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.9100",
            cost: "+0.0000 ±0.0103",
            verdict: CostVerdict.noise,
            source: "int4-embeddings",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): −0.0067 ±0.0122",
  ),
  "lfm2-5-230m": (
    about:
        "LFM2.5-230M is a general-purpose, text-only instruction-tuned model of LFM2.5, Liquid AI's family of hybrid models designed for on-device deployment. It was distilled from LFM2.5-350M and refined with multi-stage reinforcement learning, and has 230M parameters in 14 layers, 8 double-gated convolution blocks and 6 GQA blocks, and a vocabulary of 65,536. Its context length is 32,768 tokens, and it covers English, Arabic, Chinese, French, German, Italian, Japanese, Korean, Portuguese and Spanish.",
    licence: (
      name: "LFM Open License v1.0",
      link: "https://huggingface.co/LiquidAI/LFM2.5-230M/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification, twice. The float model scored 0.7250 on 600 held-out rows in a run trained on a CPU, and 0.7300 in a second run trained on an NVIDIA T4; every cost below is against the float model of its own run.",
        sources: [
          "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp32, `none`",
            float: "0.7250",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp16, `weight_only_wf16_afp32`",
            float: "0.7250",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7250",
            cost: "0.0000 ±0.0139",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.7300",
            cost: "+0.0017 ±0.0135",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_emb8_afp32`",
            float: "0.7250",
            cost: "+0.0150 ±0.0193",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.7250",
            cost: "0.0000 ±0.0185",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, NVIDIA T4 GPU (Vulkan)",
            precision: "fp32",
            float: "0.7300",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, NVIDIA T4 GPU (Vulkan)",
            precision: "fp16",
            float: "0.7300",
            cost: "−0.0017 ±0.0050",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, NVIDIA T4 GPU (Vulkan)",
            precision: "int8",
            float: "0.7300",
            cost: "−0.0017 ±0.0073",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, NVIDIA T4 GPU (Vulkan)",
            precision: "int4",
            float: "0.7300",
            cost: "+0.0183 ±0.0150",
            verdict: CostVerdict.loss,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.7250",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.7250",
            cost: "+0.0050 ±0.0098",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.7250",
            cost: "+0.0367 ±0.0207",
            verdict: CostVerdict.loss,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): 0.0000 ±0.0139",
  ),
  "lfm2-700m": (
    about:
        "LFM2-700M is one of four post-trained checkpoints of LFM2, Liquid AI's hybrid models for edge AI and on-device deployment, with multiplicative gates and short convolutions; it takes text. It has 742,489,344 parameters in 16 layers, 10 convolution and 6 attention, a vocabulary of 65,536 and bfloat16 weights. Its context length is 32,768 tokens, and it supports English, Arabic, Chinese, French, German, Japanese, Korean and Spanish.",
    licence: (
      name: "LFM Open License v1.0",
      link: "https://huggingface.co/LiquidAI/LFM2-700M/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification. The float model scored 0.7767 on 600 held-out rows.",
        sources: [
          "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp32, `none`",
            float: "0.7767",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp16, `weight_only_wf16_afp32`",
            float: "0.7767",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7767",
            cost: "−0.0017 ±0.0086",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_emb8_afp32`",
            float: "0.7767",
            cost: "+0.0133 ±0.0153",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.7767",
            cost: "+0.0067 ±0.0139",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.7767",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.7767",
            cost: "+0.0050 ±0.0057",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.7767",
            cost: "+0.0133 ±0.0167",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
        ],
      ),
      (
        text:
            "Fine-tuned with LoRA on the single-call rows of google/mobile-actions and asked through LiteRT-LM's tool path, the float model scored 0.9297 exact match on 640 held-out calls.",
        sources: [
          "lfm2-and-lfm25-through-the-runtimes-tool-path",
          "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "fp32",
            float: "0.9297",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "fp16",
            float: "0.9297",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "int8",
            float: "0.9297",
            cost: "−0.0016 ±0.0047",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, CPU",
            precision: "int4 by GPTQ, `dynamic_wi4b32_afp32`",
            float: "0.9297",
            cost: "+0.0063 ±0.0087",
            verdict: CostVerdict.noise,
            source: "lfm2-and-lfm25-through-the-runtimes-tool-path",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.9297",
            cost: "0.0000 ±0.0047",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.9297",
            cost: "+0.0016 ±0.0047",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.9297",
            cost: "−0.0016 ±0.0081",
            verdict: CostVerdict.noise,
            source:
                "minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): −0.0017 ±0.0086",
  ),
  "lfm2-5-2-6b": (
    about:
        "LFM2.5-2.6B is part of LFM2.5, Liquid AI's family of hybrid models designed for on-device deployment, built on the LFM2 architecture and post-trained for agentic workloads. It is a text-only reasoning model that always thinks before it answers: its chat template adds a `<think>` tag when starting an assistant answer. It has 2.69B parameters in 30 layers, 22 double-gated short convolution blocks and 8 GQA blocks, and a vocabulary of 128,000. Its context length is 131,072 tokens, and it covers English, Arabic, Chinese, French, German, Italian, Japanese, Korean, Portuguese, Spanish, Vietnamese, Thai, Indonesian, Hindi, Russian and Polish.",
    licence: (
      name: "LFM Open License v1.0",
      link: "https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/LICENSE",
    ),
    tasks: [
      (
        text:
            "Fine-tuned with LoRA on banking77 intent classification. The float model scored 0.7950 on 600 held-out rows.",
        sources: [
          "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
        ],
        rows: [
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp32, `none`",
            float: "0.7950",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "fp16, `weight_only_wf16_afp32`",
            float: "0.7950",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "LiteRT-LM 0.20.0, Linux x86-64 CPU",
            precision: "int8, `dynamic_wi8_afp32`",
            float: "0.7950",
            cost: "+0.0050 ±0.0098",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "fp32",
            float: "0.7950",
            cost: "0.0000",
            verdict: CostVerdict.same,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int8",
            float: "0.7950",
            cost: "+0.0017 ±0.0050",
            verdict: CostVerdict.noise,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
          (
            runtime: "ONNX Runtime GenAI 0.20.0, Linux x86-64 CPU",
            precision: "int4",
            float: "0.7950",
            cost: "+0.0183 ±0.0150",
            verdict: CostVerdict.loss,
            source:
                "more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b",
          ),
        ],
      ),
    ],
    headline: "int8 (dynamic_wi8_afp32): +0.0050 ±0.0098",
  ),
};
