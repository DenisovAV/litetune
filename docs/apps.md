# Load it in your app

Every page under [Models](https://litetune.dev/models) with a program for its model has a
section *Run it in your app*: choose the format, then the language, for the setup and one
short program that loads the file, asks it one thing and prints the answer. A link can name
both, as [LFM2.5 350M's ONNX folder in Dart](https://litetune.dev/models/lfm2-5-350m?lang=dart&format=onnx#run-it)
does: `?lang=` is `python`, `dart`, `swift`, `kotlin`, `typescript` or `cpp`, and `&format=`
is `litertlm`, `tflite` or `onnx`.

Each kind of program ran on an Apple M5 Pro Mac, TypeScript's in Chrome:

| what you ship | languages |
|---|---|
| `.litertlm`: a prompt, a picture, a tool call, a sentence to a vector | Python, Dart, Swift, Kotlin, TypeScript, C++ |
| ONNX folder: a prompt | Python, Dart, Swift, Kotlin, C++ |
| ONNX folder: a tool call, a picture, a recording | Python, Swift, Kotlin, C++ |
| bge-small-en-v1.5's ONNX graph | Python, Dart, Kotlin, TypeScript |
| a Whisper's `.tflite` | Python, Dart, TypeScript |
| SmolVLA's and π0.5's `.tflite` and ONNX graphs | Python |

In Dart, a `.litertlm` runs with [`litertlm_dart`](https://pub.dev/packages/litertlm_dart)
alone, in a Dart program or a Flutter app, and an ONNX folder in a Flutter app, for text, with
[`flutter_edge_ai`](https://pub.dev/packages/flutter_edge_ai) and its ONNX engine.

## Choose a runtime

| what you ship | runtime | in Dart and Flutter | backends |
|---|---|---|---|
| `.litertlm` ([`convert litertlm`](formats.md#a-litertlm-bundle-for-litert-lm-convert-litertlm)) | [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | [`litertlm_dart`](https://pub.dev/packages/litertlm_dart), in a Dart program or a Flutter app; or the [`flutter_edge_ai`](https://pub.dev/packages/flutter_edge_ai) plugin (formerly flutter_gemma) with [`flutter_edge_ai_litertlm`](https://pub.dev/packages/flutter_edge_ai_litertlm) | CPU, GPU; an NPU for a file compiled for one ([NPU targets](formats.md#npu-targets)) |
| ONNX folder ([`convert onnx`](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)) | [onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai) | `flutter_edge_ai` with [`flutter_edge_ai_onnx`](https://pub.dev/packages/flutter_edge_ai_onnx), text from a `cpu-*` folder | CPU, CUDA, WebGPU: the providers litetune builds a folder for |
| bge-small-en-v1.5's `.litertlm` or ONNX graph (`model.onnx`) ([bge-small-en-v1.5](models.md#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint)) | LiteRT-LM's `EmbeddingEngine` for the `.litertlm`; ONNX Runtime for `model.onnx`, one graph rather than an onnxruntime-genai folder | the `.litertlm` with `litertlm_dart`'s `EmbeddingEngine`; `model.onnx` with `flutter_edge_ai_onnx`'s embedding backend. A decider is trained for `flutter_edge_ai`'s `EmbeddingModel.createDecider` | `.litertlm`: CPU, GPU, and the CPU in a browser (`backend: Backend.CPU`); `model.onnx`: CPU, WebGPU |
| `.lora.tflite` on a base `convert litertlm --lora-slots` exported ([LoRA files](formats.md#lora-files-on-one-base)) | Google's prebuilt builds apply the file: LiteRT-LM 0.20.0's and 0.21.0's PyPI wheels and the C API library in LiteRT-LM's v0.20.1 release; so do litertlm_dart 0.20.1's native libraries (LiteRT-LM 0.20.1 with a LoRA backport). A build from the public v0.20.0, v0.20.1 or v0.21.0 source refuses it ("Lora is not supported.", `resource_manager.cc`) | through litertlm_dart 0.20.1, in a Flutter app on a phone, with q, k, v, o files on bases with attention slots | CPU, and that phone's GPU, for those files; a Mac's CPU and GPU through the v0.20.1 C API library; `verify --lora-file` measures on the CPU |
| a Whisper's `.litertlm` (`<precision>/model.litertlm`, the graph, its speech-to-text metadata and the tokenizer, with the tokenizer and processor files beside it), that graph as a bare `<precision>/model.tflite` (`convert tflite`), or ONNX folder ([a Whisper](formats.md#a-whisper-convert-litertlm-convert-tflite-and-convert-onnx)) | [LiteRT](https://github.com/google-ai-edge/LiteRT)'s CompiledModel for the graph the app copies out of the `.litertlm`, or for the bare `model.tflite`; onnxruntime-genai for the ONNX folder | [`flutter_edge_ai_speech`](https://pub.dev/packages/flutter_edge_ai_speech) loads `model.tflite` with `tokenizer.json`; its Whisper profile calls the graph's two signatures, `encode` and `decode` | `.litertlm`: CPU; the same graph as a bare `model.tflite`: CPU and a Mac's Metal GPU, all four precisions ([MEASUREMENTS.md](../MEASUREMENTS.md#the-same-whisper-files-on-a-mac-metal-gpu)); ONNX: CPU, CUDA, WebGPU |
| a robot policy's LiteRT files (`model.tflite`; GR00T N1.7's and π0.5's four graphs) or ONNX graphs (`model.onnx`; GR00T N1.7's five, π0.5's four) ([a VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx)) | [LiteRT](https://github.com/google-ai-edge/LiteRT)'s CompiledModel for `model.tflite`; ONNX Runtime for `model.onnx`. The app does what LeRobot's processors do around the graph, as the folder's `convert.json` says | in Python, ai-edge-litert and ONNX Runtime run the files: SmolVLA's and π0.5's pages show the whole program | `model.tflite`: CPU, and a Mac's Metal GPU, int8 and int4 with constant tensor sharing on; `model.onnx`: CPU; π0.5's, all four recipes: LiteRT on the CPU, a Mac's Metal GPU and an NVIDIA L4, ONNX on the CPU, WebGPU on a Mac and CUDA |

To try a `.litertlm` on a phone without writing an app, Google's
[AI Edge Gallery](https://github.com/google-ai-edge/gallery) loads the file.

Loading a `.litertlm` in Dart, with `litertlm_dart: ^0.21.0` in `pubspec.yaml`:

```dart
import 'package:litertlm_dart/litertlm_dart.dart';

Future<void> main() async {
  final engine = await Engine.create(EngineConfig(modelPath: '/path/to/model.litertlm'));
  final conversation = await engine.createConversation();
  final reply = await conversation.sendMessage(Message.user('Write one sentence about the sea.'));
  print(reply.text);
  await engine.close();
}
```

Loading an ONNX folder in a Flutter app, with `flutter_edge_ai: ^2.9.6` and
`flutter_edge_ai_onnx: ^0.11.2`; the path is the folder's `genai_config.json`:

```dart
import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_onnx/flutter_edge_ai_onnx.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(inferenceEngines: const [OnnxEngine()]);
  await FlutterEdgeAi.installModel(
    modelType: ModelType.general,
    fileType: ModelFileType.onnx,
  ).fromFile('/path/to/model-folder/genai_config.json').install();

  final model = await FlutterEdgeAi.getActiveModel(preferredBackend: PreferredBackend.cpu);
  final chat = await model.openChat();
  await chat.addQueryChunk(Message.text(text: 'Write one sentence about the sea.', isUser: true));
  final reply = await chat.generateChatResponse();
  if (reply is TextResponse) print(reply.token);
  await model.close();
}
```

A Flutter app that already uses `flutter_edge_ai` for its models, sessions or RAG loads a
`.litertlm` through it too, with `flutter_edge_ai_litertlm: ^1.25.2` (initialise, install your
own file, open a chat); the `modelType` for your family and the rest of the API are in
[its README](https://pub.dev/packages/flutter_edge_ai), here 2.9.6's:

```dart
import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(inferenceEngines: const [LiteRtLmEngine()]);

  // Your own file: say which engine runs it.
  await FlutterEdgeAi.installModel(
    modelType: ModelType.gemmaIt,
    fileType: ModelFileType.litertlm, // selects the engine — declare it
  ).fromFile('/path/to/model.litertlm').install();

  final model = await FlutterEdgeAi.getActiveModel(maxTokens: 2048);
  final chat = await model.openChat();
  await chat.addQueryChunk(Message.text(text: 'I am still waiting on my card?', isUser: true));
  final reply = StringBuffer();
  await for (final response in chat.generateChatResponseAsync()) {
    if (response is TextResponse) reply.write(response.token);
  }
  print(reply);
  await model.close();
}
```

## Runtimes and apps

The output of `convert litertlm` is a `.litertlm` bundle: what [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) loads — natively on
Android, iOS, macOS, Linux and Windows, with GPU acceleration on each (what litetune
has measured on a GPU is under [Limits on the numbers](limitations.md#limits-on-the-numbers)). The
`flutter_edge_ai` plugin (formerly flutter_gemma) runs it through the LiteRT-LM C API
on all five through its `.litertlm` engine, `flutter_edge_ai_litertlm`. In
flutter_edge_ai, web runs a `.litertlm` as a preview on Google's `@litert-lm/core`
(its README: text, function calling and thinking, and pictures and audio with
Gemma 4 E2B's GPU export); LoRA for a `.litertlm` runs natively. In a page of your own,
`@litert-lm/core` 0.21.0 runs litetune's files in Chrome: a prompt, a picture, a tool call and
an embedding. `convert litertlm --npu` also compiles a
generation bundle for a Qualcomm NPU, for the families that have run on one
([NPU targets](formats.md#a-generation-bundle-for-a-qualcomm-npu-convert-litertlm---npu)), and `verify --backend
npu` measures it on a phone with that SoC; an Intel Lunar
Lake NPU ran single-chunk prompts of a hand-compiled one. For EmbeddingGemma 2 it
compiles the encoder for the four Qualcomm SoCs and for Intel's Panther Lake and Lunar
Lake NPUs, which `verify --backend npu` measures on the phone or the Windows machine with
that NPU ([EmbeddingGemma 2 on NPUs](formats.md#embeddinggemma-2-on-npus)). A SmolVLA robot
policy compiles for the QCS8275's NPU, to load on the board with LiteRT's CompiledModel
([A robot board's NPU](formats.md#a-smolvla-policy-on-a-robot-boards-npu-convert-litertlm---npu-qcs8275)). The conditions are under
[Limitations](limitations.md#limitations).

Google's own LiteRT-LM APIs load a `.litertlm` too
([API overview](https://developers.google.com/edge/litert-lm/api_overview)); the status
of each is Google's, from the
[LiteRT-LM overview](https://developers.google.com/edge/litert-lm/overview):

- **Python** ([guide](https://developers.google.com/edge/litert-lm/python)), the
  `litert-lm-api` package, for Linux, macOS, Windows and Android, stable: the runtime
  `verify` runs, for a `.litertlm` on the CPU or the GPU, a LoRA file on its base and an
  embedding model's file (EmbeddingGemma 2, bge-small-en-v1.5); the `litert-lm` package
  installs it with the CLI below;
- **C API**, prebuilt libraries and C headers (`engine.h`, `conversation.h`,
  `embedding_engine.h` and others) in `litert_lm_c_api-1.2.0.zip` in
  [LiteRT-LM's v0.21.0 release](https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.21.0),
  for Android, Linux, macOS and Windows. The C++ programs on the model pages call it, with no
  build of LiteRT-LM. On macOS, link `liblitert-lm.so` to `liblitert-lm.dylib` beside it: the
  library names itself that way. Open the conversation with a configuration, an empty one is
  enough, when a message carries a picture (`c/conversation.cc` at v0.21.0). The macOS library of the v0.20.1 release applied a LoRA
  file to its base on a Mac's CPU and GPU as the Python package does
  ([MEASUREMENTS.md](../MEASUREMENTS.md#lora-files-on-one-base), *Through the C API in
  LiteRT-LM's release*);
- **C++** ([guide](https://developers.google.com/edge/litert-lm/cpp)), built from
  LiteRT-LM's source, stable;
- **Kotlin** ([guide](https://developers.google.com/edge/litert-lm/android)), on Maven:
  `litertlm-android` for Android apps, `litertlm-jvm` for the JVM on Linux, macOS and
  Windows, stable ([Serving a tool-calling model](#serving-a-tool-calling-model) says how
  to serve one through it);
- **Swift** ([guide](https://developers.google.com/edge/litert-lm/swift)), for iOS and
  macOS apps, a Swift package in LiteRT-LM's repository, an early preview;
- **JavaScript** ([guide](https://developers.google.com/edge/litert-lm/js)), the
  `@litert-lm/core` package, which carries its TypeScript types and loads a `.litertlm` in the
  browser, an early preview. Its `EmbeddingEngine` asks a graph for 1024 tokens unless
  `maxInputLength` says otherwise: pass 512 for bge-small-en-v1.5, and
  `backend: Backend.CPU`, on which its vectors are the other languages'.

Google's [LiteRT-LM CLI](https://developers.google.com/edge/litert-lm/cli) runs a
`.litertlm` from a terminal without code (`litert-lm run ./model.litertlm`); it comes with
the `litert-lm` package that `verify`'s runtime installs.

[litertlm_dart](https://pub.dev/packages/litertlm_dart) is the Dart binding to the C API
that flutter_edge_ai runs on, usable on its own in a Flutter app or a Dart program: chat,
pictures, tool calls and embeddings, with the native library bundled by its build hook. Its
native libraries carry a LoRA backport ([LoRA files](formats.md#lora-files-on-one-base),
*Runtime*).

A folder from `convert onnx` is what onnxruntime-genai's `og.Model(folder)`
loads, on the execution provider it was built for: litetune builds and verifies
`cpu-*`, `cuda-*` and `webgpu-*` folders, one per provider.
In a Flutter app, flutter_edge_ai's ONNX package,
[`flutter_edge_ai_onnx`](https://pub.dev/packages/flutter_edge_ai_onnx), runs a `cpu-*`
folder as a chat
([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).
[onnxruntime-genai's v0.20.0 release](https://github.com/microsoft/onnxruntime-genai/releases/tag/v0.20.0)
has the libraries and headers for C and C++, which Swift calls through the C header, and the
jar Kotlin loads; each takes `onnxruntime` 1.32.0 beside it.

A folder of a model trained with tool declarations takes them as onnxruntime-genai's
`apply_chat_template(messages, tools=...)` hands them over, the same JSON `tune` was given,
passed as a JSON string (`tools=json.dumps(declarations)`, as `messages` is);
its template renders them as training did. onnxruntime-genai returns text and parses no
calls: the app reads them out of the reply by the family's call format, as verify does
([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx),
*Tool calls*). Set the tokenizer option `skip_special_tokens` to `false` before decoding:
with the default, an LFM2-700M or LFM2.5-VL-450M reply loses its call markers.
Template variables reach the template only as the tokenizer option `chat_template_kwargs`, a
JSON object written as a string (`'{"enable_thinking": false}'`); a folder carries none
([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx), *Qwen 3.5*).

## What the app has to do itself

Nothing here configures the app. An app targeting
API 31+ must declare `<uses-native-library android:name="libOpenCL.so"
android:required="false"/>` (plus the `-pixel`/`-car` names the loader also
tries) or the runtime reports "Can not find OpenCL library on this device":
in that case it is the missing declaration, not the device — though the
same string covers devices with no public OpenCL at all. Set an output cap
and a `maxNumTokens`: a bundle's KV cache is 4096 (a SmolVLM2-500M bundle's 8192, which the
`maxNumTokens` the app passes replaces on every backend, so pass at least 8192 for a video,
and which the GPU outside Apple platforms does not take from the bundle when the app passes
none; flutter_edge_ai passes its `maxTokens` as it, 1024 unless set; a base with
LoRA slots 2048 by default, an LLM bundle compiled for an NPU 1024 by default) and a run that does not stop fills it (13 of 20 GPU rows ran to 3,500 `<pad>` tokens and 53 s each
before the fp32 fix; capping at 1024 cut that to 6 s by cutting the garbage,
not by fixing it). And give `EngineConfig.cacheDir` a writable directory.

## Structured output

A model trained on rows that give a schema
([Structured output](tasks.md#structured-output-json-by-a-schema)) ships with
that schema in its contract (`structured_output.schema`, digest beside it). The
model was trained to write the keys in the schema's `properties` order with
`json.dumps`'s spacing; compare a reply by value, not as text.

To hold every reply to the schema, LiteRT-LM needs the conversation opened with
its llguidance constraint provider and the schema sent with each message. With
litert-lm 0.20.0's macOS wheel on a Mac's CPU and a Gemma 3 270M bundle:

- set the provider only: constrained decoding *enabled* as well
  (`ConstrainedDecodingConfig(enable=True, ...)`) builds the model's tool-call
  grammar, which is not what holds a reply to the schema. On 0.20.0 opening the
  conversation with it failed with "Failed to create GemmaModelConstraintProvider";
  from 0.21.0 the Gemma readers build that grammar through LLGuidance instead
  (`gemma3_data_processor.cc:115-128` at v0.21.0), and refuse the conversation
  with "Failed to create the LLGuidance tool call constraint provider" where they
  cannot;
- the Python binding refuses `response_format` unless the conversation's config
  says `enable=True`, a check on the Python object only: open it with
  `enable=False` and the provider, then set the object's config to `enable=True`
  before sending — what `verify`'s constrained run does;
- without the provider the runtime drops the schema and the reply is
  unconstrained (`conversation.cc:683` at 20a7fbbf, `:711` at v0.21.0).

The spacing is not kept on every family. In the MASSIVE runs, on an x86-64 Linux
CPU with litert-lm 0.20.0, every constrained reply of a Qwen2.5-0.5B bundle came
back without the spaces the model was trained to write between keys and values
(`{"intent":"play_music"}`), 0 of 640 replies keeping them in each of three
runs, where a Gemma 3 270M bundle kept them in all 640
([MEASUREMENTS.md](../MEASUREMENTS.md#structured-output-json-by-a-schema)). The
values still parse; compare by value.

`verify` runs the constrained run on the backend it measures the `.litertlm` on, the CPU
or, with `--backend gpu`, the GPU.

## Decision models and prompt modes

A decision model carries its question, options and calibration inside the `.litertlm`
([Decisions](tasks.md#decisions-a-model-that-chooses-among-options)); an
embedding model's file, EmbeddingGemma 2's or bge-small-en-v1.5's, is for flutter_edge_ai's
`EmbeddingModel.createDecider`
([Decisions on an embedding model](tasks.md#decisions-on-an-embedding-model-embeddinggemma-2-and-bge-small-en-v15)).
The section's `method` says how its options were scored: `rewind`, one session
rewound to the prompt after each option, or `fresh_engine`, each option on an Engine
and session of its own, never rewound. Qwen 3.5's, LFM2's and LFM2.5's sections say
`fresh_engine`, because a rewound session keeps their recurrent and short-convolution state
([LiquidAI LFM2 and LFM2.5](limitations.md#liquidai-lfm2-and-lfm25)).

- **`rewind`**: flutter_edge_ai's `InferenceModel.createDecider` (2.9.6, experimental)
  scores the options from the section and applies its calibration.
- **`fresh_engine`**: use the call `bundle` prints, in `contract.json` as `decision.dart`.
  It sends the same prompt and the model writes the option's id, without a probability, so
  the abstain threshold is not applied.

A model trained on prompts the app renders (`prerendered`) has to be called that way, and a tool-calling model
measured through the runtime's tool path has to be served the way it was measured:
[Serving a tool-calling model](#serving-a-tool-calling-model).

## Serving a tool-calling model

A model trained with tools the runtime renders
([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime))
— FunctionGemma, Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, seven LFM2 and
LFM2.5 checkpoints (LFM2.5-VL-450M on text rows), Qwen3 0.6B, 1.7B and 8B, Qwen2.5 0.5B and 1.5B Instruct, and
Qwen3.5-0.8B, -2B, -4B, -9B, -27B and -35B-A3B — needs four things of the app, whatever the API:

- **The declarations are the bundle's `declarations.json`, in its order.** It is the
  file the model was trained on, as `tune` read it: for Qwen3, Qwen2.5 and Qwen 3.5 the
  file as written, for the other families with every mapping sorted, as
  FunctionGemma's and Gemma 4's templates sort them. Send that file, not a list
  rebuilt from your own types: the runtime renders what it is given.
- **The runtime renders the declarations and reads the calls itself**, natively:
  `create_conversation(tools=...)` in Python, tools on the conversation in Kotlin. Its
  reader is the one the bundle's metadata names: `function_gemma`, `gemma4` (Gemma 4
  and Bolt), `lfm2` (which `convert litertlm` writes into every LFM bundle), `qwen3`
  or `qwen2p5`, and for Qwen 3.5 the generic reader with the `tool_call_config`
  `convert litertlm` writes. LiteRT-LM reads that config from 0.19.0 on; an older
  runtime hands every Qwen 3.5 call back as text.
- **A reply ends at the contract's `stop_tokens`** (`contract.json`): FunctionGemma's
  include `<start_function_response>`, Gemma 4's and Bolt's `<turn|>` and
  `<|tool_response>`, the second the token their templates write after a call. A Qwen 3.5 bundle
  names `<|im_end|>` among its own stop tokens, which `convert litertlm` adds; without
  it the runtime runs on past the end of a turn and reads calls from the turns after.
- **Constrained decoding**: `verify` measures it on the Gemma readers (FunctionGemma,
  Gemma 4 and Bolt), which from LiteRT-LM 0.21.0 build their grammar through
  LLGuidance from whichever tokenizer the bundle carries; through 0.20.0 Gemma 4's
  and Bolt's Hugging Face tokenizer got none. LFM's, Qwen's and Qwen 3.5's readers
  have no grammar: with it on, use LiteRT-LM 0.21.0 or later for an LFM bundle, which it
  decodes without one after a warning; Qwen's and Qwen 3.5's decode as with it off.

It is served as it was measured by:

LiteRT-LM's Python API, as
`create_conversation(tools=...)` handed one `litert_lm.Tool` for each entry of the bundle's
`declarations.json`, whose `get_tool_description` returns the entry whole,
`{"type": "function", ...}` — which is how `verify` asks. A Python function handed as a tool gets a schema the binding writes
itself, and does not render what was trained. Constrained decoding is off
unless you pass a `ConstrainedDecodingConfig` that enables it. Automatic tool
calling is on unless you turn it off: with it on, the binding runs the tools
itself and loops until the model answers in prose, so you are never handed the
call; `verify` measures with it off.

On Kotlin, an `OpenApiTool` returning each entry's `function` object from the
bundle's `declarations.json` — not the whole `{"type": "function", ...}` entry,
which it refuses — registered in the file's order. Parse the file into a JSON
object that keeps its keys' order and hand it on; a data class serialised back
out can reorder the keys. The reflection-based `@Tool` path writes its own keys,
order and `nullable`, so it renders what was trained only for a tool declared
with no `parameters` at all. Constrained decoding there is
`ExperimentalFlags.enableConversationConstrainedDecoding`, off by default and
global to the process, read when a conversation is created. Automatic tool
calling is on by default in Kotlin too; turn it off to be handed the call. Up
to LiteRT-LM 0.16.1 the runtime reads every number in a call as a double, so an
integer argument arrives as `7.0`; from 0.17.1 an integer that fits in 64 bits
arrives as one (`fc_parser.rs`). Read it as a number either way.

In Dart, `litertlm_dart` takes the declarations as `Tool`s on the conversation, name,
description and parameters, and returns the calls in the reply's `toolCalls`. It creates the
conversation with constrained decoding on whenever tools are set
(`lib/src/ffi/litert_lm_client.dart`, read in 0.20.1+1 and 0.21.0+2), so the grammar-on number
is its path. flutter_edge_ai_litertlm uses it for FunctionGemma and Gemma 4 on a `.litertlm`:
it hands the runtime the declarations (`_nativeTools` in
`lib/src/adapter/ffi_inference_model.dart`, read in 1.25.2), and for the other families
flutter_edge_ai writes the tools prompt in Dart. `flutter_edge_ai_litertlm` 1.25.2 runs
LiteRT-LM 0.21.0 through litertlm_dart ^0.21.0, the runtime this litetune verifies on. Under
its former name it took this path from flutter_gemma core 1.8.4 with
`flutter_gemma_litertlm` 1.7.1; releases before core 1.8.4 rendered FunctionGemma's
declarations in Dart, so serve it from a later one. On a bundle typed `lfm2` use LiteRT-LM
0.21.0 or later with tools: it decodes the reply without a grammar after a warning
(`lfm2_data_processor.cc:52-55`).

On Swift, an `OpenApiTool` whose `getToolDescriptionJsonString` returns each entry's
`function` object, in the file's order, as on Kotlin; `automaticToolCalling: false` in the
`ConversationConfig` hands you the call.
