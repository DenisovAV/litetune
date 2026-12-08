# Load it in your app

## Runtimes and apps

The output of `convert litertlm` is a `.litertlm` bundle: what [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) loads — natively on
Android, iOS, macOS, Linux and Windows, with GPU acceleration on each (what litetune
has measured on a GPU is under [Limits on the numbers](limitations.md#limits-on-the-numbers)). The
`flutter_gemma` plugin runs it through the LiteRT-LM C API on all five;
Google's [AI Edge Gallery](https://github.com/google-ai-edge/gallery) loads
the file directly if you only want to try it on a device. Web exists as a
text-only preview that supports neither function calling nor LoRA, so a
tuned tool-calling model is native-only for now. `convert litertlm --npu` also compiles a
generation bundle for a Qualcomm NPU, for the families that have run on one
([NPU targets](formats.md#a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu)), and `verify --backend
npu` measures it on a phone with that SoC; an Intel Lunar
Lake NPU ran single-chunk prompts of a hand-compiled one. The conditions are under
[Limitations](limitations.md#limitations).

A folder from `convert onnx` is what onnxruntime-genai's `og.Model(folder)`
loads, on the CPU, the one execution provider litetune builds for and verifies on.
It is the layout flutter_edge_ai's ONNX package reads; no folder has been run in
flutter_edge_ai ([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).

## What the app has to do itself

Nothing here configures the app. An app targeting
API 31+ must declare `<uses-native-library android:name="libOpenCL.so"
android:required="false"/>` (plus the `-pixel`/`-car` names the loader also
tries) or the runtime reports "Can not find OpenCL library on this device":
in that case it is the missing declaration, not the device — though the
same string covers devices with no public OpenCL at all. Set an output cap
and a `maxNumTokens`: the bundle's KV cache is 4096 and a run that does not
stop fills it (13 of 20 GPU rows ran to 3,500 `<pad>` tokens and 53 s each
before the fp32 fix; capping at 1024 cut that to 6 s by cutting the garbage,
not by fixing it). And give `EngineConfig.cacheDir` a writable directory.

## Decision models and prompt modes

A decision model is made for flutter_edge_ai's `InferenceModel.createDecider`, which
is a proposal ([Decisions](tasks.md#decisions-a-model-that-chooses-among-options)); an
EmbeddingGemma 2 file for its `EmbeddingModel.createDecider`
([Decisions on EmbeddingGemma 2](tasks.md#decisions-on-embeddinggemma-2-an-embedding-model-fine-tuned-for-your-options)).

A model trained on prompts the app renders (`prerendered`) has to be called that way, and a tool-calling model
measured through the runtime's tool path has to be served the way it was measured:
[who serves it this way](tasks.md#tool-calling-through-the-runtime).
