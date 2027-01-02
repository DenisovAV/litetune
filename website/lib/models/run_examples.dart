/// The code under *Run it in your app* on a model page: one template per
/// format, kind of input and language, filled with the model's own values
/// ([exampleOf]).
///
/// A language is here for a format and an input only when the program below
/// was run, as it is printed apart from its file paths, on a real model file:
/// [kRunLanguages] is that list, and a language missing from it has no tab.
/// The versions are the ones the programs ran with ([kRunPackages]); a change
/// to either, or to a template, needs the program run again.
library;

import 'measured_cards.dart';
import 'robot_run_examples.dart';

/// The languages an example is written in, in the tabs' order. [name] is
/// what `?lang=` in the page's address says and what the page remembers.
enum RunLanguage {
  python('Python'),
  dart('Dart'),
  swift('Swift'),
  kotlin('Kotlin'),
  typescript('TypeScript'),
  cpp('C++');

  const RunLanguage(this.label);

  /// The tab's text.
  final String label;
}

/// What an example sends the model.
enum RunInput { text, picture, toolCall, clip, sentence, observation }

/// Every package an example installs, at the version it ran with.
const Map<String, String> kRunPackages = {
  'litert-lm': '0.21.0',
  'ai-edge-litert': '2.5.1',
  'onnxruntime-genai': '0.20.0',
  'onnxruntime': '1.32.0',
  'flutter_edge_ai': '2.9.6',
  'litertlm_dart': '0.21.0',
  'flutter_edge_ai_onnx': '0.11.2',
  'flutter_edge_ai_speech': '0.8.1',
  'flutter_edge_ai_embeddings': '2.3.3',
  'LiteRT-LM': '0.21.0',
  'litert_lm_c_api': '1.2.0',
  'litertlm-jvm': '0.21.0',
  'litertlm-android': '0.21.0',
  'ai.djl.huggingface:tokenizers': '0.42.0',
  '@litert-lm/core': '0.21.0',
  '@litertjs/core': '2.6.0',
  '@huggingface/transformers': '4.4.0',
  'onnxruntime-web': '1.31.1',
};

/// The languages whose program ran, by format and input.
const Map<(ModelFormat, RunInput), List<RunLanguage>> kRunLanguages = {
  (ModelFormat.litertLm, RunInput.text): RunLanguage.values,
  (ModelFormat.litertLm, RunInput.picture): RunLanguage.values,
  (ModelFormat.litertLm, RunInput.toolCall): RunLanguage.values,
  (ModelFormat.litertLm, RunInput.sentence): RunLanguage.values,
  (ModelFormat.litert, RunInput.clip): [
    RunLanguage.python,
    RunLanguage.dart,
    RunLanguage.typescript,
  ],
  (ModelFormat.litert, RunInput.observation): [RunLanguage.python],
  (ModelFormat.onnx, RunInput.text): [
    RunLanguage.python,
    RunLanguage.dart,
    RunLanguage.swift,
    RunLanguage.kotlin,
    RunLanguage.cpp,
  ],
  (ModelFormat.onnx, RunInput.picture): [
    RunLanguage.python,
    RunLanguage.swift,
    RunLanguage.kotlin,
    RunLanguage.cpp,
  ],
  // No Dart: flutter_edge_ai_onnx 0.11.2 hands the chat template no tools
  // (`_render` in gen_ai_client.dart), and the declaration reaches
  // FunctionGemma inside the user's turn.
  (ModelFormat.onnx, RunInput.toolCall): [
    RunLanguage.python,
    RunLanguage.swift,
    RunLanguage.kotlin,
    RunLanguage.cpp,
  ],
  (ModelFormat.onnx, RunInput.clip): [
    RunLanguage.python,
    RunLanguage.swift,
    RunLanguage.kotlin,
    RunLanguage.cpp,
  ],
  (ModelFormat.onnx, RunInput.sentence): [
    RunLanguage.python,
    RunLanguage.dart,
    RunLanguage.kotlin,
    RunLanguage.typescript,
  ],
  (ModelFormat.onnx, RunInput.observation): [RunLanguage.python],
};

/// A model's converted files on Hugging Face: the repository under
/// `litetune/` and the folder an example loads: the one its program ran on,
/// where the model's own was run.
typedef PublishedFiles = ({String repo, String folder});

/// The repositories, by card slug and format. A model with none here is run
/// from the file `convert` wrote.
const Map<(String, ModelFormat), PublishedFiles> kPublishedFiles = {
  ('functiongemma-270m', ModelFormat.litertLm): (
    repo: 'functiongemma-270m-it-litert-lm',
    folder: 'int8',
  ),
  ('gemma-3-270m', ModelFormat.litertLm): (
    repo: 'gemma-3-270m-it-litert-lm',
    folder: 'fp16',
  ),
  ('gemma-3-270m', ModelFormat.onnx): (
    repo: 'gemma-3-270m-it-onnx-genai',
    folder: 'cpu-int8',
  ),
  ('qwen3-0-6b', ModelFormat.litertLm): (
    repo: 'qwen3-0.6b-litert-lm',
    folder: 'int8',
  ),
  ('qwen2-5-0-5b-instruct', ModelFormat.litertLm): (
    repo: 'qwen2.5-0.5b-instruct-litert-lm',
    folder: 'int4',
  ),
  ('qwen2-5-0-5b-instruct', ModelFormat.onnx): (
    repo: 'qwen2.5-0.5b-instruct-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('qwen2-5-1-5b-instruct', ModelFormat.litertLm): (
    repo: 'qwen2.5-1.5b-instruct-litert-lm',
    folder: 'int8',
  ),
  ('qwen2-5-1-5b-instruct', ModelFormat.onnx): (
    repo: 'qwen2.5-1.5b-instruct-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('lfm2-5-350m', ModelFormat.litertLm): (
    repo: 'lfm2.5-350m-litert-lm',
    folder: 'int4',
  ),
  ('lfm2-5-350m', ModelFormat.onnx): (
    repo: 'lfm2.5-350m-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('lfm2-5-230m', ModelFormat.litertLm): (
    repo: 'lfm2.5-230m-litert-lm',
    folder: 'int4',
  ),
  ('lfm2-5-230m', ModelFormat.onnx): (
    repo: 'lfm2.5-230m-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('lfm2-700m', ModelFormat.litertLm): (
    repo: 'lfm2-700m-litert-lm',
    folder: 'int4',
  ),
  ('lfm2-700m', ModelFormat.onnx): (
    repo: 'lfm2-700m-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('smolvlm2-500m', ModelFormat.litertLm): (
    repo: 'smolvlm2-500m-video-instruct-litert-lm',
    folder: 'int4',
  ),
  ('smolvlm2-500m', ModelFormat.onnx): (
    repo: 'smolvlm2-500m-video-instruct-onnx-genai',
    folder: 'cpu-int4',
  ),
  ('internvl3-1b', ModelFormat.litertLm): (
    repo: 'internvl3-1b-litert-lm',
    folder: 'int8',
  ),
  ('internvl3-1b', ModelFormat.onnx): (
    repo: 'internvl3-1b-onnx-genai',
    folder: 'cpu-int8',
  ),
  ('whisper-tiny', ModelFormat.litert): (
    repo: 'whisper-tiny-litert-lm',
    folder: 'fp16',
  ),
  ('whisper-tiny', ModelFormat.onnx): (
    repo: 'whisper-tiny-onnx-genai',
    folder: 'cpu-int8',
  ),
  ('whisper-base', ModelFormat.litert): (
    repo: 'whisper-base-litert-lm',
    folder: 'int8',
  ),
  ('whisper-base', ModelFormat.onnx): (
    repo: 'whisper-base-onnx-genai',
    folder: 'cpu-int8',
  ),
  ('whisper-small', ModelFormat.litert): (
    repo: 'whisper-small-litert-lm',
    folder: 'int8',
  ),
  ('whisper-small', ModelFormat.onnx): (
    repo: 'whisper-small-onnx-genai',
    folder: 'cpu-int8',
  ),
  ('smolvla', ModelFormat.litert): (
    repo: 'smolvla-libero-litert',
    folder: 'int8',
  ),
  ('smolvla', ModelFormat.onnx): (repo: 'smolvla-libero-onnx', folder: 'int4'),
  ('pi05', ModelFormat.litert): (repo: 'pi05-libero-litert', folder: 'int8'),
  ('pi05', ModelFormat.onnx): (repo: 'pi05-libero-onnx', folder: 'int8'),
};

/// The cards with no example, so no section: a program is shown once it has
/// run, and none has for GR00T N1.7.
const Set<String> kNoRunExample = {'gr00t-n1-7'};

/// What an example asks a language model.
const kRunPrompt = 'Write one sentence about the sea.';

/// What it asks about a picture.
const kRunPicturePrompt = 'What is in this photo? Answer in a few words.';

/// What it asks a model that calls functions.
const kRunToolPrompt = 'Wake me up at 7:30 tomorrow';

/// What it embeds.
const kRunSentence = 'The library opens at nine.';

/// One block of a language's setup or its program: [syntax] is the language
/// it is written in, for the class on its `<code>`.
typedef RunBlock = ({String syntax, String code});

/// One tab: the setup, then the program.
typedef RunExample = ({RunLanguage language, RunBlock install, RunBlock code});

/// One choice of format on a page: [label] on its tab, [says] what the
/// examples run, [get] the command that downloads the file where it is
/// published, and the languages.
typedef RunFormat = ({
  ModelFormat format,
  String label,
  String says,
  String? get,
  List<RunExample> examples,
});

/// What an example sends [run].
RunInput runInputOf(MeasuredRun run) => switch (run.output) {
  ModelOutput.vector => RunInput.sentence,
  ModelOutput.actions => RunInput.observation,
  _ when run.inputs.first == ModelInput.audio => RunInput.clip,
  _ when run.slug == 'functiongemma-270m' => RunInput.toolCall,
  _ when kPictureSlugs.contains(run.slug) => RunInput.picture,
  _ => RunInput.text,
};

/// The language models whose converted file takes a picture, as README.md's
/// *Language models* table says under *images*
/// (`test/run_examples_test.dart` reads it).
const Set<String> kPictureSlugs = {
  'gemma-4-e2b',
  'gemma-4-e4b',
  'gemma-4-31b',
  'nemotron-3-5-bolt-e2b',
  'nemotron-3-5-bolt-e4b',
  'lfm2-5-vl-450m',
  'smolvlm2-500m',
  'internvl3-1b',
};

/// The formats the examples of [run] load: the card's, but for a Whisper the
/// bare `.tflite` in place of the `.litertlm`. LiteRT's CompiledModel runs the
/// graph, and `model.tflite` is the graph the `.litertlm` holds, in the same
/// published folder (docs/formats.md, *A Whisper*).
List<ModelFormat> exampleFormatsOf(MeasuredRun run) => [
  for (final format in run.formats)
    format == ModelFormat.litertLm && runInputOf(run) == RunInput.clip
        ? ModelFormat.litert
        : format,
];

/// Everything *Run it in your app* shows for [run], one entry per format;
/// empty for a card in [kNoRunExample].
List<RunFormat> runFormatsOf(MeasuredRun run) {
  if (kNoRunExample.contains(run.slug)) return const [];
  final input = runInputOf(run);
  return [
    for (final format in exampleFormatsOf(run))
      (
        format: format,
        label: _formatLabel(format, input, graphs: graphsOf(run)),
        says: _says(format, input, graphs: graphsOf(run)),
        get: switch (kPublishedFiles[(run.slug, format)]) {
          final files? =>
            'pip install huggingface_hub\n'
                'hf download litetune/${files.repo} \\\n'
                '    --include "${files.folder}/*" --local-dir ${files.repo}',
          null => null,
        },
        examples: [
          for (final language in kRunLanguages[(format, input)]!)
            exampleOf(run, format, language),
        ],
      ),
  ];
}

/// How many files a recipe of [run] is, in either format: π0.5's four graphs
/// run one after another (docs/formats.md, *A VLA policy*).
int graphsOf(MeasuredRun run) => run.slug == 'pi05' ? 4 : 1;

String _formatLabel(
  ModelFormat format,
  RunInput input, {
  required int graphs,
}) => switch (format) {
  ModelFormat.litertLm => '.litertlm',
  ModelFormat.litert => '.tflite',
  ModelFormat.onnx => switch (input) {
    RunInput.sentence ||
    RunInput.observation => graphs == 1 ? 'ONNX graph' : 'ONNX graphs',
    _ => 'ONNX folder',
  },
};

String _says(ModelFormat format, RunInput input, {required int graphs}) {
  final runtime = switch ((format, input)) {
    (ModelFormat.litertLm, _) => 'LiteRT-LM loads the `.litertlm` file',
    (ModelFormat.litert, RunInput.clip) =>
      'LiteRT loads the `.tflite` file, the graph the `.litertlm` holds,',
    (ModelFormat.litert, _) =>
      graphs == 1
          ? 'LiteRT loads the `.tflite` file'
          : 'LiteRT loads the four `.tflite` files',
    (ModelFormat.onnx, RunInput.sentence || RunInput.observation) =>
      graphs == 1
          ? 'ONNX Runtime loads the graph'
          : 'ONNX Runtime loads the four graphs',
    (ModelFormat.onnx, _) => 'ONNX Runtime GenAI loads the folder',
  };
  final does = switch (input) {
    RunInput.text => 'answers one prompt',
    RunInput.picture => 'answers a question about a photo',
    RunInput.toolCall =>
      'picks the function to call and fills in its arguments',
    RunInput.clip => 'writes down what a recording says',
    RunInput.sentence => 'turns a sentence into a vector',
    RunInput.observation =>
      'plans the next 50 actions from two camera frames, the robot\'s state '
          'and an instruction',
  };
  return '$runtime and $does.';
}

/// Where an example loads [run]'s file from.
String modelPathOf(MeasuredRun run, ModelFormat format) {
  final files = kPublishedFiles[(run.slug, format)];
  final folder = files == null
      ? '/path/to'
      : '/path/to/${files.repo}/${files.folder}';
  return switch ((format, runInputOf(run))) {
    (ModelFormat.litertLm, _) => '$folder/model.litertlm',
    (ModelFormat.litert, RunInput.clip) => '$folder/model.tflite',
    (ModelFormat.onnx, RunInput.sentence) => '$folder/model.onnx',
    // The whole folder is the model.
    _ => files == null ? '/path/to/model-folder' : folder,
  };
}

/// [language]'s example of [run] in [format]. Refused for a combination that
/// is not in [kRunLanguages].
RunExample exampleOf(
  MeasuredRun run,
  ModelFormat format,
  RunLanguage language,
) {
  final input = runInputOf(run);
  if (!(kRunLanguages[(format, input)] ?? const []).contains(language)) {
    throw StateError('no $language program for $format, $input ran');
  }
  final path = modelPathOf(run, format);
  final (install, code) = switch ((format, language)) {
    (ModelFormat.litertLm, RunLanguage.python) => _lmPython(input, path),
    (ModelFormat.litertLm, RunLanguage.dart) => _lmDart(input, path),
    (ModelFormat.litertLm, RunLanguage.swift) => _lmSwift(input, path),
    (ModelFormat.litertLm, RunLanguage.kotlin) => _lmKotlin(input, path),
    (ModelFormat.litertLm, RunLanguage.typescript) => _lmTypeScript(
      input,
      bge: run.slug == 'bge-small-en-v1-5',
    ),
    (ModelFormat.litertLm, RunLanguage.cpp) => _lmCpp(input, path),
    (ModelFormat.litert, RunLanguage.python)
        when input == RunInput.observation =>
      robotPython(run.slug, format, path),
    (ModelFormat.litert, RunLanguage.python) => _whisperPython(path),
    (ModelFormat.litert, RunLanguage.dart) => _whisperDart(path),
    (ModelFormat.litert, _) => _whisperTypeScript(run.hubId),
    (ModelFormat.onnx, RunLanguage.python) when input == RunInput.observation =>
      robotPython(run.slug, format, path),
    (ModelFormat.onnx, _) when input == RunInput.sentence => _onnxSentence(
      language,
      path,
      run.hubId,
    ),
    (ModelFormat.onnx, RunLanguage.python) => _genaiPython(input, path),
    (ModelFormat.onnx, RunLanguage.dart) => _genaiDart(path),
    (ModelFormat.onnx, RunLanguage.swift) => _genaiSwift(input, path),
    (ModelFormat.onnx, RunLanguage.cpp) => _genaiCpp(input, path),
    (ModelFormat.onnx, _) => _genaiKotlin(input, path),
  };
  return (language: language, install: install, code: code);
}

String _v(String package) => kRunPackages[package]!;

RunBlock _pip(List<String> packages) => (
  syntax: 'bash',
  code:
      'pip install ${[for (final p in packages) kRunPackages.containsKey(p) ? '$p==${_v(p)}' : p].join(' ')}',
);

RunBlock _pub(List<String> packages) => (
  syntax: 'yaml',
  code: [
    'dependencies:',
    for (final p in packages) '  $p: ^${_v(p)}',
  ].join('\n'),
);

/// A page loads [file] by URL, from the site that serves the page.
RunBlock _npm(List<String> packages, String file) => (
  syntax: 'bash',
  code:
      'npm install ${[for (final p in packages) '$p@${_v(p)}'].join(' ')}\n'
      '# $file goes in the folder your site serves',
);

RunBlock _code(String syntax, String code) =>
    (syntax: syntax, code: code.trim());

/// The function the examples declare, as `declarations.json` gives one: the
/// `function` object, its lines indented by [pad] after the first.
String _toolFunction(String pad) =>
    r'''
{
  "name": "set_alarm",
  "description": "Sets an alarm.",
  "parameters": {
    "type": "object",
    "properties": {
      "time": {"type": "string", "description": "The alarm time, for example \"07:30\"."},
      "label": {"type": "string", "description": "An optional name for the alarm."}
    },
    "required": ["time"]
  }
}'''
        .replaceAll('\n', '\n$pad');

/// The parameters of the function the examples declare, as a Dart or TypeScript literal, indented by [pad].
String _toolLiteral(String pad, {String key = ''}) =>
    """
{
$pad  ${key}type$key: 'object',
$pad  ${key}properties$key: {
$pad    ${key}time$key: {${key}type$key: 'string', ${key}description$key: 'The alarm time, for example "07:30".'},
$pad    ${key}label$key: {${key}type$key: 'string', ${key}description$key: 'An optional name for the alarm.'},
$pad  },
$pad  ${key}required$key: ['time'],
$pad}""";

// ---------------------------------------------------------------- LiteRT-LM

(RunBlock, RunBlock) _lmPython(RunInput input, String path) => (
  _pip(['litert-lm']),
  _code('python', switch (input) {
    RunInput.picture =>
      '''
import base64
import litert_lm

with open("/path/to/photo.jpg", "rb") as f:
    photo = base64.b64encode(f.read()).decode("ascii")

model = "$path"
with litert_lm.Engine(model, vision_backend=litert_lm.Backend.CPU()) as engine:
    with engine.create_conversation() as conversation:
        reply = conversation.send_message({"role": "user", "content": [
            {"type": "image", "blob": photo},
            {"type": "text", "text": "$kRunPicturePrompt"},
        ]})
        print(reply)
''',
    RunInput.toolCall =>
      '''
import litert_lm

class SetAlarm(litert_lm.Tool):
    def get_tool_description(self):
        return {"type": "function", "function": ${_toolFunction('        ')}}

    def execute(self, param):
        return {"status": "set"}

with litert_lm.Engine("$path") as engine:
    with engine.create_conversation(
            tools=[SetAlarm()], automatic_tool_calling=False) as conversation:
        reply = conversation.send_message("$kRunToolPrompt")
        for call in reply.tool_calls:
            print(call.name, call.arguments)
''',
    RunInput.sentence =>
      '''
import litert_lm

with litert_lm.EmbeddingEngine("$path") as engine:
    vector = engine.compute_embedding("$kRunSentence").embedding
    print(len(vector), vector[:3])
''',
    _ =>
      '''
import litert_lm

with litert_lm.Engine("$path") as engine:
    with engine.create_conversation() as conversation:
        reply = conversation.send_message("$kRunPrompt")
        print(reply)
''',
  }),
);

(RunBlock, RunBlock) _lmDart(RunInput input, String path) => (
  _pub(['litertlm_dart']),
  _code('dart', switch (input) {
    RunInput.sentence =>
      '''
import 'dart:io';

import 'package:litertlm_dart/litertlm_dart.dart';

Future<void> main() async {
  final engine = await EmbeddingEngine.create(EmbeddingEngineConfig(
    modelPath: '$path',
    cacheDir: Directory.systemTemp.path,
  ));
  final vector = await engine.computeEmbedding([Content.text('$kRunSentence')]);
  print('\${vector.length} \${vector.take(3)}');
  await engine.close();
}
''',
    RunInput.picture =>
      '''
import 'package:litertlm_dart/litertlm_dart.dart';

Future<void> main() async {
  final engine = await Engine.create(EngineConfig(
    modelPath: '$path',
    visionBackend: const Backend.cpu(),
  ));
  final conversation = await engine.createConversation();
  final reply = await conversation.sendMessage(Message(role: Role.user, contents: [
    Content.imageFile('/path/to/photo.jpg'),
    Content.text('$kRunPicturePrompt'),
  ]));
  print(reply.text);
  await engine.close();
}
''',
    RunInput.toolCall =>
      '''
import 'package:litertlm_dart/litertlm_dart.dart';

Future<void> main() async {
  final engine = await Engine.create(EngineConfig(modelPath: '$path'));
  final conversation = await engine.createConversation(ConversationConfig(tools: [
    Tool(
      name: 'set_alarm',
      description: 'Sets an alarm.',
      parameters: ${_toolLiteral('      ', key: "'")},
    ),
  ]));
  final reply = await conversation.sendMessage(Message.user('$kRunToolPrompt'));
  for (final call in reply.toolCalls) {
    print('\${call.name} \${call.arguments}');
  }
  await engine.close();
}
''',
    _ =>
      '''
import 'package:litertlm_dart/litertlm_dart.dart';

Future<void> main() async {
  final engine = await Engine.create(EngineConfig(modelPath: '$path'));
  final conversation = await engine.createConversation();
  final reply = await conversation.sendMessage(Message.user('$kRunPrompt'));
  print(reply.text);
  await engine.close();
}
''',
  }),
);

(RunBlock, RunBlock) _lmSwift(RunInput input, String path) => (
  (
    syntax: 'swift',
    code:
        '// In Xcode: File > Add Package Dependencies, or in Package.swift:\n'
        '.package(url: "https://github.com/google-ai-edge/LiteRT-LM.git", '
        'exact: "${_v('LiteRT-LM')}")',
  ),
  _code('swift', switch (input) {
    RunInput.picture =>
      '''
import LiteRTLM

let engine = try Engine(engineConfig: EngineConfig(
  modelPath: "$path",
  visionBackend: .cpu()))
try await engine.initialize()

let conversation = try await engine.createConversation()
let reply = try await conversation.sendMessage(Message(of:
  .imageFile("/path/to/photo.jpg"),
  .text("$kRunPicturePrompt")))
print(reply.toString)
''',
    RunInput.toolCall =>
      '''
import LiteRTLM

struct SetAlarm: OpenApiTool {
  func getToolDescriptionJsonString() -> String {
    #"""
    ${_toolFunction('    ')}
    """#
  }

  func execute(paramsJsonString: String) async throws -> String { #"{"status": "set"}"# }
}

let engine = try Engine(engineConfig: EngineConfig(
  modelPath: "$path"))
try await engine.initialize()

let conversation = try await engine.createConversation(
  with: ConversationConfig(tools: [SetAlarm()], automaticToolCalling: false))
let reply = try await conversation.sendMessage(Message("$kRunToolPrompt"))
for call in reply.toolCalls {
  print(call.name, call.arguments)
}
''',
    RunInput.sentence =>
      '''
import LiteRTLM

let engine = EmbeddingEngine(config: EmbeddingEngineConfig(
  modelPath: "$path"))
try await engine.initialize()

let vector = try await engine.computeEmbedding(contents: [.text("$kRunSentence")]).embedding
print(vector.count, vector.prefix(3))
''',
    _ =>
      '''
import LiteRTLM

let engine = try Engine(engineConfig: EngineConfig(
  modelPath: "$path"))
try await engine.initialize()

let conversation = try await engine.createConversation()
let reply = try await conversation.sendMessage(Message("$kRunPrompt"))
print(reply.toString)
''',
  }),
);

(RunBlock, RunBlock) _lmKotlin(RunInput input, String path) => (
  (
    syntax: 'kotlin',
    code:
        '// build.gradle.kts, from google()\n'
        'implementation("com.google.ai.edge.litertlm:litertlm-android:'
        '${_v('litertlm-android')}")  // Android\n'
        'implementation("com.google.ai.edge.litertlm:litertlm-jvm:'
        '${_v('litertlm-jvm')}")  // or a desktop JVM',
  ),
  _code('kotlin', switch (input) {
    RunInput.picture =>
      '''
import com.google.ai.edge.litertlm.*

fun main() {
  val config = EngineConfig(
    modelPath = "$path",
    visionBackend = Backend.CPU(),
  )
  Engine(config).use { engine ->
    engine.initialize()
    engine.createConversation().use { conversation ->
      val reply = conversation.sendMessage(Contents.of(
        Content.ImageFile("/path/to/photo.jpg"),
        Content.Text("$kRunPicturePrompt"),
      ))
      println(reply)
    }
  }
}
''',
    RunInput.toolCall =>
      '''
import com.google.ai.edge.litertlm.*

class SetAlarm : OpenApiTool {
  override fun getToolDescriptionJsonString() = """
    ${_toolFunction('    ')}
  """

  override fun execute(paramsJsonString: String) = """{"status": "set"}"""
}

fun main() {
  val config = EngineConfig(modelPath = "$path")
  Engine(config).use { engine ->
    engine.initialize()
    val withTools = ConversationConfig(
      tools = listOf(tool(SetAlarm())),
      automaticToolCalling = false,
    )
    engine.createConversation(withTools).use { conversation ->
      val reply = conversation.sendMessage("$kRunToolPrompt")
      for (call in reply.toolCalls) println("\${call.name} \${call.arguments}")
    }
  }
}
''',
    RunInput.sentence =>
      '''
import com.google.ai.edge.litertlm.*

fun main() {
  val config = EmbeddingEngineConfig(modelPath = "$path")
  EmbeddingEngine(config).use { engine ->
    engine.initialize()
    val vector = engine.computeEmbedding(listOf(InputData.Text("$kRunSentence"))).embedding
    println("\${vector.size} \${vector.take(3)}")
  }
}
''',
    _ =>
      '''
import com.google.ai.edge.litertlm.*

fun main() {
  val config = EngineConfig(modelPath = "$path")
  Engine(config).use { engine ->
    engine.initialize()
    engine.createConversation().use { conversation ->
      println(conversation.sendMessage("$kRunPrompt"))
    }
  }
}
''',
  }),
);

/// [bge] is bge-small-en-v1.5: its graph ends at 512 tokens where the engine
/// asks for 1024, and its vector is the other languages' on the CPU, where on
/// WebGPU, the default, it is another one (cosine 0.54, @litert-lm/core
/// 0.21.0 on a Mac).
(RunBlock, RunBlock) _lmTypeScript(RunInput input, {required bool bge}) => (
  _npm(['@litert-lm/core'], 'model.litertlm'),
  _code('typescript', switch (input) {
    RunInput.picture =>
      '''
import { Backend, Engine } from '@litert-lm/core';

const engine = await Engine.create({
  model: '/model.litertlm',
  visionBackend: Backend.GPU,
});
const conversation = await engine.createConversation();
const photo = await (await fetch('/photo.jpg')).blob();
const reply = await conversation.sendMessage({
  role: 'user',
  content: [
    { type: 'image', data: photo },
    { type: 'text', text: '$kRunPicturePrompt' },
  ],
});
console.log(reply.content);
await engine.close();
''',
    RunInput.toolCall =>
      '''
import { Engine } from '@litert-lm/core';

const engine = await Engine.create({ model: '/model.litertlm' });
const conversation = await engine.createConversation({
  tools: [{
    name: 'set_alarm',
    description: 'Sets an alarm.',
    parameters: ${_toolLiteral('    ')},
  }],
  automaticToolCalling: false,
});
const reply = await conversation.sendMessage('$kRunToolPrompt');
console.log(reply.tool_calls);
await engine.close();
''',
    RunInput.sentence =>
      '''
import { ${bge ? 'Backend, ' : ''}EmbeddingEngine } from '@litert-lm/core';

const engine = await EmbeddingEngine.create({${bge ? '''

  model: '/model.litertlm',
  backend: Backend.CPU,
  maxInputLength: 512,
''' : " model: '/model.litertlm' "}});
const { embedding } = await engine.computeEmbedding('$kRunSentence');
console.log(embedding.length, embedding.slice(0, 3));
await engine.close();
''',
    _ =>
      '''
import { Engine } from '@litert-lm/core';

const engine = await Engine.create({ model: '/model.litertlm' });
const conversation = await engine.createConversation();
const reply = await conversation.sendMessage('$kRunPrompt');
console.log(reply.content);
await engine.close();
''',
  }),
);

/// C++ over the C library LiteRT-LM's release carries built, with its headers.
(RunBlock, RunBlock) _lmCpp(RunInput input, String path) {
  final zip = 'litert_lm_c_api-${_v('litert_lm_c_api')}.zip';
  final install = (
    syntax: 'bash',
    code:
        '# macOS; the zip has Linux, Windows and Android too, each in lib/\n'
        'curl -LO https://github.com/google-ai-edge/LiteRT-LM/releases/download/v${_v('LiteRT-LM')}/$zip\n'
        'unzip $zip -d litert-lm\n'
        '# The macOS library names itself liblitert-lm.so.\n'
        'ln -s liblitert-lm.dylib litert-lm/lib/macos_arm64/liblitert-lm.so\n'
        'clang++ -std=c++17 main.cpp -o main -I litert-lm/include \\\n'
        '    -L litert-lm/lib/macos_arm64 -llitert-lm -Wl,-rpath,litert-lm/lib/macos_arm64\n'
        './main',
  );
  const check = '''
void check(LiteRtLmStatusCode status) {
  if (status == kLiteRtLmStatusOk) return;
  std::cerr << litert_lm_get_last_error_message() << std::endl;
  std::exit(1);
}''';
  if (input == RunInput.sentence) {
    return (
      install,
      _code('cpp', '''
#include <cstdlib>
#include <iostream>
#include <string>

#include "embedding_engine.h"

$check

int main() {
  LiteRtLmEmbeddingEngineSettings* settings;
  check(litert_lm_embedding_engine_settings_create(
      "$path", nullptr, nullptr, nullptr, &settings));
  LiteRtLmEmbeddingEngine* engine;
  check(litert_lm_embedding_engine_create(settings, &engine));

  const std::string text = "$kRunSentence";
  LiteRtLmInputData* input;
  check(litert_lm_input_data_create(
      kLiteRtLmInputDataTypeText, text.data(), text.size(), &input));
  LiteRtLmEmbeddingResponse* response;
  check(litert_lm_embedding_engine_compute_embedding(engine, &input, 1, nullptr, &response));

  size_t size;
  const float* vector;
  check(litert_lm_embedding_response_get_size(response, &size));
  check(litert_lm_embedding_response_get_values(response, &vector));
  std::cout << size << " " << vector[0] << " " << vector[1] << " " << vector[2] << std::endl;

  litert_lm_embedding_response_delete(response);
  litert_lm_input_data_delete(input);
  litert_lm_embedding_engine_delete(engine);
  litert_lm_embedding_engine_settings_delete(settings);
}
'''),
    );
  }
  final tool = input == RunInput.toolCall;
  // Without a configuration the C API leaves the pictures off, whatever the
  // engine's vision backend (LiteRT-LM v0.21.0, c/conversation.cc).
  final configured = tool || input == RunInput.picture;
  const create = '''
  LiteRtLmConversationConfig* config;
  check(litert_lm_conversation_config_create(&config));
''';
  final config = tool
      ? '''
$create  check(litert_lm_conversation_config_set_tools(config, R"([{"type": "function", "function": ${_toolFunction('  ')}}])"));
'''
      : configured
      ? create
      : '';
  final message = switch (input) {
    RunInput.picture =>
      '''
{"role": "user", "content": [
    {"type": "image", "path": "/path/to/photo.jpg"},
    {"type": "text", "text": "$kRunPicturePrompt"}
  ]}''',
    RunInput.toolCall => '{"role": "user", "content": "$kRunToolPrompt"}',
    _ => '{"role": "user", "content": "$kRunPrompt"}',
  };
  return (
    install,
    _code('cpp', '''
#include <cstdlib>
#include <iostream>

#include "conversation.h"
#include "engine.h"

$check

int main() {
  LiteRtLmEngineSettings* settings;
  check(litert_lm_engine_settings_create(
      "$path", nullptr, ${input == RunInput.picture ? '"cpu"' : 'nullptr'}, nullptr, &settings));
  LiteRtLmEngine* engine;
  check(litert_lm_engine_create(settings, &engine));
$config  LiteRtLmConversation* conversation;
  check(litert_lm_conversation_create(engine, ${configured ? 'config' : 'nullptr'}, &conversation));

  LiteRtLmJsonResponse* reply;
  check(litert_lm_conversation_send_message(
      conversation, R"($message)", nullptr, nullptr, &reply));
  const char* json;
  check(litert_lm_json_response_get_string(reply, &json));
  std::cout << json << std::endl;

  litert_lm_json_response_delete(reply);
  litert_lm_conversation_delete(conversation);
${configured ? '  litert_lm_conversation_config_delete(config);\n' : ''}  litert_lm_engine_delete(engine);
  litert_lm_engine_settings_delete(settings);
}
'''),
  );
}

// ------------------------------------------------------- ONNX Runtime GenAI

/// Whisper's prompt: English, transcribed, no timestamps.
const _whisperPrompt =
    '<|startoftranscript|><|en|><|transcribe|><|notimestamps|>';

const _pictureMessages =
    '[{"role": "user", "content": [{"type": "image"}, '
    '{"type": "text", "text": "$kRunPicturePrompt"}]}]';
const _textMessages = '[{"role": "user", "content": "$kRunPrompt"}]';
const _toolMessages = '[{"role": "user", "content": "$kRunToolPrompt"}]';

/// The function an ONNX example declares, as the JSON a chat template takes.
/// The template in a folder `convert onnx` wrote reads it as it is
/// (src/litetune/onnx_templates.py, `RAW_TOOLS`).
const _toolJson = r'''
[{"type": "function", "function": {"name": "set_alarm", "description": "Sets an alarm.",
  "parameters": {"type": "object", "required": ["time"], "properties": {
    "time": {"type": "string", "description": "The alarm time, for example \"07:30\"."},
    "label": {"type": "string", "description": "An optional name for the alarm."}}}}}]''';

/// The same function and question as FunctionGemma's own chat template renders
/// them, for Kotlin: `tokenizerApplyChatTemplate` in ONNX Runtime GenAI
/// 0.20.0's Java binding releases the `tools` string before it reads it
/// (src/java/src/main/native/ai_onnxruntime_genai_Tokenizer.cpp).
const _toolPrompt =
    '<bos><start_of_turn>developer\n'
    '<start_function_declaration>declaration:set_alarm{'
    'description:<escape>Sets an alarm.<escape>,parameters:{properties:{'
    'label:{description:<escape>An optional name for the alarm.<escape>,type:<escape>STRING<escape>},'
    'time:{description:<escape>The alarm time, for example "07:30".<escape>,type:<escape>STRING<escape>}},'
    'required:[<escape>time<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration><end_of_turn>\n'
    '<start_of_turn>user\n$kRunToolPrompt<end_of_turn>\n'
    '<start_of_turn>model\n';

/// The messages as the JSON a chat template takes.
String _messages(RunInput input) => switch (input) {
  RunInput.picture => _pictureMessages,
  RunInput.toolCall => _toolMessages,
  _ => _textMessages,
};

/// How long a reply may grow, the prompt included.
int _maxLength(RunInput input) => switch (input) {
  RunInput.picture => 4096,
  RunInput.clip => 128,
  _ => 1024,
};

(RunBlock, RunBlock) _genaiPython(RunInput input, String path) {
  final prompt = switch (input) {
    RunInput.clip => 'prompt = "$_whisperPrompt"',
    RunInput.toolCall =>
      "messages = '${_messages(input)}'\n"
          "tools = r'''$_toolJson'''\n"
          'prompt = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True)',
    _ =>
      "messages = '${_messages(input)}'\n"
          'prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)',
  };
  final feed = switch (input) {
    RunInput.picture =>
      'images = og.Images.open("/path/to/photo.jpg")\n'
          'generator.set_inputs(model.create_multimodal_processor()(prompt, images=images))',
    RunInput.clip =>
      'audios = og.Audios.open("/path/to/clip.wav")  # up to 30 seconds\n'
          'generator.set_inputs(model.create_multimodal_processor()(prompt, audios=audios))',
    _ => 'generator.append_tokens(tokenizer.encode(prompt))',
  };
  return (
    _pip(['onnxruntime-genai']),
    _code('python', '''
import onnxruntime_genai as og

model = og.Model("$path")
tokenizer = og.Tokenizer(model)
$prompt

params = og.GeneratorParams(model)
params.set_search_options(max_length=${_maxLength(input)})
generator = og.Generator(model, params)
$feed

stream = tokenizer.create_stream()
while not generator.is_done():
    generator.generate_next_token()
    print(stream.decode(generator.get_next_tokens()[0]), end="", flush=True)
print()
'''),
  );
}

(RunBlock, RunBlock) _genaiDart(String path) {
  return (
    _pub(['flutter_edge_ai', 'flutter_edge_ai_onnx']),
    _code('dart', '''
import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_onnx/flutter_edge_ai_onnx.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(inferenceEngines: const [OnnxEngine()]);
  await FlutterEdgeAi.installModel(
    modelType: ModelType.general,
    fileType: ModelFileType.onnx,
  ).fromFile('$path/genai_config.json').install();

  final model = await FlutterEdgeAi.getActiveModel(preferredBackend: PreferredBackend.cpu);
  final chat = await model.openChat();
  await chat.addQueryChunk(Message.text(text: '$kRunPrompt', isUser: true));
  final reply = await chat.generateChatResponse();
  if (reply is TextResponse) print(reply.token);
  await model.close();
}
'''),
  );
}

/// Kotlin that opens [media], runs it through the processor with the prompt and
/// hands the result to the generator.
String _kotlinMedia(String media, String name, {String note = ''}) {
  final process = 'process${name[0].toUpperCase()}${name.substring(1)}';
  return '''
MultiModalProcessor(model).use { processor ->
            $media.use { $name ->$note
              processor.$process(prompt, $name).use { generator.setInputs(it) }
            }
          }''';
}

(RunBlock, RunBlock) _genaiKotlin(RunInput input, String path) {
  final prompt = switch (input) {
    RunInput.clip => 'val prompt = "$_whisperPrompt"',
    RunInput.toolCall =>
      '// The function and the question, as the model\'s chat template writes them.\n'
          '      val prompt = """$_toolPrompt"""',
    _ =>
      'val messages = """${_messages(input)}"""\n'
          '      val template = File("$path/chat_template.jinja").readText()\n'
          '      val prompt = tokenizer.applyChatTemplate(template, messages, null, true)',
  };
  final feed = switch (input) {
    RunInput.picture => _kotlinMedia('Images("/path/to/photo.jpg")', 'images'),
    RunInput.clip => _kotlinMedia(
      'Audios("/path/to/clip.wav")',
      'audios',
      note: '  // up to 30 seconds',
    ),
    _ => 'tokenizer.encode(prompt).use { generator.appendTokenSequences(it) }',
  };
  return (
    (
      syntax: 'kotlin',
      code:
          '// build.gradle.kts, with the jar from\n'
          '// github.com/microsoft/onnxruntime-genai/releases/tag/v${_v('onnxruntime-genai')} in libs/\n'
          'implementation(files("libs/onnxruntime-genai-${_v('onnxruntime-genai')}.jar"))\n'
          'implementation("com.microsoft.onnxruntime:onnxruntime:${_v('onnxruntime')}")',
    ),
    _code('kotlin', '''
import ai.onnxruntime.genai.*
${input == RunInput.text || input == RunInput.picture ? 'import java.io.File\n' : ''}
fun main() {
  Model("$path").use { model ->
    Tokenizer(model).use { tokenizer ->
      $prompt
      GeneratorParams(model).use { params ->
        params.setSearchOption("max_length", ${_maxLength(input)}.0)
        Generator(model, params).use { generator ->
          $feed
          tokenizer.createStream().use { stream ->
            var count = generator.tokenCount()
            while (!generator.isDone) {
              generator.generateNextToken()
              // The end token is not added to the sequence.
              if (generator.tokenCount() > count) {
                print(stream.decode(generator.getLastTokenInSequence(0)))
              }
              count = generator.tokenCount()
            }
          }
          println()
        }
      }
    }
  }
}
'''),
  );
}

(RunBlock, RunBlock) _genaiSwift(RunInput input, String path) {
  final tool = input == RunInput.toolCall;
  final prompt = switch (input) {
    RunInput.clip => 'let prompt = "$_whisperPrompt"',
    _ =>
      'let messages = #"${_messages(input)}"#\n'
          '${tool ? '  let tools = #"""\n${_toolJson.split('\n').map((l) => '  $l').join('\n')}\n  """#\n' : ''}'
          '  let prompt = try make {\n'
          '    OgaTokenizerApplyChatTemplate(tokenizer, nil, messages, ${tool ? 'tools' : 'nil'}, true, &\$0)\n'
          '  }\n'
          '  defer { OgaDestroyString(prompt) }',
  };
  const processor =
      'let processor = try make { OgaCreateMultiModalProcessor(model, &\$0) }\n'
      '  defer { OgaDestroyMultiModalProcessor(processor) }\n';
  const setInputs =
      '  defer { OgaDestroyNamedTensors(inputs) }\n'
      '  try check(OgaGenerator_SetInputs(generator, inputs))';
  final feed = switch (input) {
    RunInput.picture =>
      '$processor'
          '  let images = try make { OgaLoadImage("/path/to/photo.jpg", &\$0) }\n'
          '  defer { OgaDestroyImages(images) }\n'
          '  let inputs = try make { OgaProcessorProcessImages(processor, prompt, images, &\$0) }\n'
          '$setInputs',
    RunInput.clip =>
      '$processor'
          '  let audios = try make { OgaLoadAudio("/path/to/clip.wav", &\$0) }  // up to 30 seconds\n'
          '  defer { OgaDestroyAudios(audios) }\n'
          '  let inputs = try make { OgaProcessorProcessAudios(processor, prompt, audios, &\$0) }\n'
          '$setInputs',
    _ =>
      'let tokens = try make { OgaCreateSequences(&\$0) }\n'
          '  defer { OgaDestroySequences(tokens) }\n'
          '  try check(OgaTokenizerEncode(tokenizer, prompt, tokens))\n'
          '  try check(OgaGenerator_AppendTokenSequences(generator, tokens))',
  };
  return (
    (
      syntax: 'bash',
      code: _genaiMac(
        'main.swift',
        'swiftc main.swift -import-objc-header \$G/include/ort_genai_c.h \\\n'
            '    -L \$G/lib -lonnxruntime-genai -L \$O/lib -lonnxruntime \\\n'
            '    -Xlinker -rpath -Xlinker \$G/lib -Xlinker -rpath -Xlinker \$O/lib',
      ),
    ),
    _code('swift', '''
import Foundation

struct GenAIError: Error { let message: String }

func check(_ result: OpaquePointer?) throws {
  guard let result else { return }
  defer { OgaDestroyResult(result) }
  throw GenAIError(message: String(cString: OgaResultGetError(result)))
}

func make<T>(_ create: (inout T?) -> OpaquePointer?) throws -> T {
  var value: T?
  try check(create(&value))
  return value!
}

func run() throws {
  let model = try make { OgaCreateModel("$path", &\$0) }
  defer { OgaDestroyModel(model) }
  let tokenizer = try make { OgaCreateTokenizer(model, &\$0) }
  defer { OgaDestroyTokenizer(tokenizer) }
  $prompt

  let params = try make { OgaCreateGeneratorParams(model, &\$0) }
  defer { OgaDestroyGeneratorParams(params) }
  try check(OgaGeneratorParamsSetSearchNumber(params, "max_length", ${_maxLength(input)}))
  let generator = try make { OgaCreateGenerator(model, params, &\$0) }
  defer { OgaDestroyGenerator(generator) }
  $feed

  let stream = try make { OgaCreateTokenizerStream(tokenizer, &\$0) }
  defer { OgaDestroyTokenizerStream(stream) }
  while !OgaGenerator_IsDone(generator) {
    try check(OgaGenerator_GenerateNextToken(generator))
    var next: UnsafePointer<Int32>?
    var count = 0
    try check(OgaGenerator_GetNextTokens(generator, &next, &count))
    print(String(cString: try make { OgaTokenizerStreamDecode(stream, next![0], &\$0) }), terminator: "")
  }
  print()
}

try run()
OgaShutdown()
'''),
  );
}

/// The commands that fetch both libraries on a Mac, then [build].
String _genaiMac(String source, String build) {
  final genai = _v('onnxruntime-genai');
  final ort = _v('onnxruntime');
  return '# On a Mac with Apple silicon, the program below as $source\n'
      'G=onnxruntime-genai-$genai-osx-arm64 O=onnxruntime-osx-arm64-$ort\n'
      'curl -L https://github.com/microsoft/onnxruntime-genai/releases/download/v$genai/\$G.tar.gz | tar xz\n'
      'curl -L https://github.com/microsoft/onnxruntime/releases/download/v$ort/\$O.tgz | tar xz\n'
      '$build\n'
      './main';
}

(RunBlock, RunBlock) _genaiCpp(RunInput input, String path) {
  final tool = input == RunInput.toolCall;
  final prompt = switch (input) {
    RunInput.clip => 'const char* prompt = "$_whisperPrompt";',
    _ =>
      'const char* messages = R"(${_messages(input)})";\n'
          '${tool ? '  const char* tools = R"($_toolJson)";\n' : ''}'
          '  auto prompt = tokenizer->ApplyChatTemplate(nullptr, messages, ${tool ? 'tools' : 'nullptr'}, true);',
  };
  final feed = switch (input) {
    RunInput.picture =>
      'auto processor = OgaMultiModalProcessor::Create(*model);\n'
          '  auto images = OgaImages::Load({"/path/to/photo.jpg"});\n'
          '  auto inputs = processor->ProcessImages(prompt, images.get());\n'
          '  generator->SetInputs(*inputs);',
    RunInput.clip =>
      'auto processor = OgaMultiModalProcessor::Create(*model);\n'
          '  auto audios = OgaAudios::Load({"/path/to/clip.wav"});  // up to 30 seconds\n'
          '  auto inputs = processor->ProcessAudios(prompt, audios.get());\n'
          '  generator->SetInputs(*inputs);',
    _ =>
      'auto tokens = OgaSequences::Create();\n'
          '  tokenizer->Encode(prompt, *tokens);\n'
          '  generator->AppendTokenSequences(*tokens);',
  };
  return (
    (
      syntax: 'bash',
      code: _genaiMac(
        'main.cpp',
        'clang++ -std=c++20 main.cpp -o main -I \$G/include \\\n'
            '    -L \$G/lib -lonnxruntime-genai -L \$O/lib -lonnxruntime \\\n'
            '    -Wl,-rpath,\$G/lib -Wl,-rpath,\$O/lib',
      ),
    ),
    _code('cpp', '''
#include <iostream>

#include "ort_genai.h"

int main() {
  auto model = OgaModel::Create("$path");
  auto tokenizer = OgaTokenizer::Create(*model);
  $prompt

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", ${_maxLength(input)});
  auto generator = OgaGenerator::Create(*model, *params);
  $feed

  auto stream = OgaTokenizerStream::Create(*tokenizer);
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
    std::cout << stream->Decode(generator->GetNextTokens()[0]) << std::flush;
  }
  std::cout << std::endl;
}
'''),
  );
}

// ------------------------------------------------------------- ONNX Runtime

(RunBlock, RunBlock) _onnxSentence(
  RunLanguage language,
  String path,
  String hubId,
) => switch (language) {
  RunLanguage.python => (
    _pip(['onnxruntime', 'tokenizers']),
    _code('python', '''
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

session = ort.InferenceSession("$path")
tokenizer = Tokenizer.from_file("${path.replaceFirst('model.onnx', 'tokenizer.json')}")

tokens = tokenizer.encode("$kRunSentence")
feeds = {
    "input_ids": np.array([tokens.ids], np.int64),
    "attention_mask": np.array([tokens.attention_mask], np.int64),
}
vector = session.run(["sentence_embedding"], feeds)[0][0]
print(len(vector), vector[:3])
'''),
  ),
  RunLanguage.dart => (
    _pub([
      'flutter_edge_ai',
      'flutter_edge_ai_embeddings',
      'flutter_edge_ai_onnx',
    ]),
    _code('dart', '''
import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_embeddings/flutter_edge_ai_embeddings.dart';
import 'package:flutter_edge_ai_onnx/flutter_edge_ai_onnx.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(
    embeddingBackends: [OnnxEmbeddingBackend()],
    embeddingTokenizers: [GemmaEmbeddingTokenizers()],
  );
  await FlutterEdgeAi.installEmbedder()
      .modelFromFile('$path')
      .tokenizerFromFile('${path.replaceFirst('model.onnx', 'tokenizer.json')}')
      .install();

  final embedder = await FlutterEdgeAi.getActiveEmbedder();
  final vector = await embedder.embed(
    EmbeddingInput.text('$kRunSentence'),
    taskType: TaskType.none,
  );
  print('\${vector.length} \${vector.take(3).toList()}');
  await embedder.close();
}
'''),
  ),
  RunLanguage.typescript => (
    _npm(['onnxruntime-web', '@huggingface/transformers'], 'model.onnx'),
    _code('typescript', '''
import { AutoTokenizer } from '@huggingface/transformers';
import * as ort from 'onnxruntime-web';

const session = await ort.InferenceSession.create('/model.onnx');
const tokenizer = await AutoTokenizer.from_pretrained('$hubId');

const { input_ids, attention_mask } = tokenizer('$kRunSentence');
const { sentence_embedding } = await session.run({
  input_ids: new ort.Tensor('int64', input_ids.data as BigInt64Array, input_ids.dims),
  attention_mask: new ort.Tensor('int64', attention_mask.data as BigInt64Array, attention_mask.dims),
});
const vector = sentence_embedding.data as Float32Array;
console.log(vector.length, vector.slice(0, 3));
'''),
  ),
  _ => (
    (
      syntax: 'kotlin',
      code:
          '// build.gradle.kts, from mavenCentral()\n'
          'implementation("com.microsoft.onnxruntime:onnxruntime:${_v('onnxruntime')}")\n'
          'implementation("ai.djl.huggingface:tokenizers:${_v('ai.djl.huggingface:tokenizers')}")',
    ),
    _code('kotlin', '''
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import java.nio.file.Path

fun main() {
  val env = OrtEnvironment.getEnvironment()
  val session = env.createSession("$path")
  val tokenizer = HuggingFaceTokenizer.newInstance(Path.of("${path.replaceFirst('model.onnx', 'tokenizer.json')}"))

  val tokens = tokenizer.encode("$kRunSentence")
  val feeds = mapOf(
    "input_ids" to OnnxTensor.createTensor(env, arrayOf(tokens.ids)),
    "attention_mask" to OnnxTensor.createTensor(env, arrayOf(tokens.attentionMask)),
  )
  val vector = (session.run(feeds)["sentence_embedding"].get().value as Array<FloatArray>)[0]
  println("\${vector.size} \${vector.take(3)}")
}
'''),
  ),
};

// ------------------------------------------------------------------ Whisper

(RunBlock, RunBlock) _whisperPython(String path) {
  final folder = path.substring(0, path.lastIndexOf('/'));
  return (
    _pip(['ai-edge-litert', 'transformers', 'soundfile']),
    _code('python', '''
import numpy as np
import soundfile as sf
from ai_edge_litert.compiled_model import CompiledModel
from transformers import WhisperFeatureExtractor, WhisperTokenizer

folder = "$folder"
model = CompiledModel.from_file(f"{folder}/model.tflite")
features = WhisperFeatureExtractor.from_pretrained(folder)
tokenizer = WhisperTokenizer.from_pretrained(folder)


def run(signature, feeds):
    inputs = {}
    for name, value in feeds.items():
        inputs[name] = model.create_input_buffer_by_name(signature, name)
        inputs[name].write(np.ascontiguousarray(value))
    output = model.create_output_buffer_by_name(signature, "output_0")
    model.run_by_name(signature, inputs, {"output_0": output})
    shape = [int(n) for n in model.get_output_tensor_details(signature)["output_0"]["shape"]]
    return output.read(int(np.prod(shape)), np.float32).reshape(shape)


audio, rate = sf.read("/path/to/clip.wav", dtype="float32")  # mono, 16 kHz, up to 30 seconds
mel = features(audio, sampling_rate=rate, return_tensors="np").input_features.astype(np.float32)
hidden = run("encode", {"args_0": mel})

prompt = tokenizer.convert_tokens_to_ids(
    ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
end = tokenizer.convert_tokens_to_ids("<|endoftext|>")
tokens = list(prompt)
while len(tokens) < 128:
    n = len(tokens)
    ids = np.zeros((1, 128), np.int32)
    ids[0, :n] = tokens
    mask = np.triu(np.full((128, 128), -1e9, np.float32), 1)
    mask[:, n:] = -1e9
    logits = run("decode", {"args_0": hidden, "args_1": ids, "args_2": mask[None, None]})[0, n - 1]
    token = int(np.argmax(logits[: end + 1]))  # words and the end, no timestamps
    if token == end:
        break
    tokens.append(token)
print(tokenizer.decode(tokens[len(prompt):]))
'''),
  );
}

(RunBlock, RunBlock) _whisperDart(String path) => (
  _pub(['flutter_edge_ai', 'flutter_edge_ai_speech']),
  _code('dart', '''
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_speech/flutter_edge_ai_speech.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(sttBackends: [LiteRtSttBackend()]);
  await FlutterEdgeAi.installStt()
      .modelFromFile('$path')
      .tokenizerFromFile('${path.replaceFirst('model.tflite', 'tokenizer.json')}')
      .ofType(SttModelType.whisper)
      .install();

  final recognizer = await FlutterEdgeAi.getActiveStt(
    preferredBackend: PreferredBackend.cpu,
    language: 'en',
  );
  final wav = await File('/path/to/clip.wav').readAsBytes(); // mono, 16 kHz, 16 bit, up to 30 seconds
  // The samples are the "data" chunk; each chunk is a name, a size and its bytes.
  final sizes = ByteData.sublistView(wav);
  var at = 12;
  while (String.fromCharCodes(wav, at, at + 4) != 'data') {
    at += 8 + (sizes.getUint32(at + 4, Endian.little) + 1) ~/ 2 * 2;
  }
  final size = sizes.getUint32(at + 4, Endian.little);
  var end = at + 8 + size;
  // A recording written to a pipe has 0 or 0xFFFFFFFF for its size.
  if (size == 0 || end > wav.length) end = wav.length;
  final samples = wav.sublist(at + 8, end);
  print(await recognizer.transcribe(samples));
  await recognizer.close();
}
'''),
);

(RunBlock, RunBlock) _whisperTypeScript(String hubId) => (
  _npm(['@litertjs/core', '@huggingface/transformers'], 'model.tflite'),
  _code('typescript', '''
import { AutoFeatureExtractor, AutoTokenizer, read_audio } from '@huggingface/transformers';
import { loadAndCompile, loadLiteRt, Tensor } from '@litertjs/core';

await loadLiteRt('https://cdn.jsdelivr.net/npm/@litertjs/core@${_v('@litertjs/core')}/wasm/');
const model = await loadAndCompile('/model.tflite', { accelerator: 'wasm' });
const features = await AutoFeatureExtractor.from_pretrained('$hubId');
const tokenizer = await AutoTokenizer.from_pretrained('$hubId');

const audio = await read_audio('/clip.wav', 16000); // up to 30 seconds
const { input_features } = await features(audio);
const mel = new Tensor(input_features.data as Float32Array, input_features.dims);
const [hidden] = await model.run('encode', [mel]);

const prompt = tokenizer.encode('$_whisperPrompt', {
  add_special_tokens: false,
});
const [end] = tokenizer.encode('<|endoftext|>', { add_special_tokens: false });
const tokens = [...prompt];
while (tokens.length < 128) {
  const n = tokens.length;
  const ids = new Int32Array(128);
  ids.set(tokens);
  const mask = new Float32Array(128 * 128).map((_, i) => {
    const column = i % 128;
    return column > Math.floor(i / 128) || column >= n ? -1e9 : 0;
  });
  const [output] = await model.run('decode', [
    hidden, new Tensor(ids, [1, 128]), new Tensor(mask, [1, 1, 128, 128]),
  ]);
  const vocabulary = output.shape[2];
  const logits = ((await output.data()) as Float32Array)
    .subarray((n - 1) * vocabulary, (n - 1) * vocabulary + end + 1); // words and the end, no timestamps
  const token = logits.indexOf(logits.reduce((a, b) => Math.max(a, b)));
  output.delete();
  if (token === end) break;
  tokens.push(token);
}
console.log(tokenizer.decode(tokens.slice(prompt.length)));
'''),
);
