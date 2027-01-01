// What every card and model page says a model takes and gives -- the model,
// not what litetune trains it on today -- so that neither the page's
// "takes → gives" line nor the same words on its card ([ModelType.takesAndGives])
// can say what the checkpoint does not take or leave out what it does.
//
// - A language model or an embedding model: Text always; Images where the
//   checkpoint's `config.json` sets `vision_config`; Audio where it sets
//   `audio_config`; Video where it has a vision tower and its processor's
//   files or chat template say it takes video (`inputs.video_evidence`). The
//   fields, read from the Hub at each card's revision, are pinned in
//   `test/fixtures/model_configs.json` with the evidence for each video, so
//   this runs offline; a card added without an entry there fails.
// - A robot policy: read from the converted graph's inputs -- Text for the
//   instruction's token ids, Images for camera images, Robot state for the
//   robot's state.
//
// As a cross-check against litetune's own code, a model litetune trains on
// pictures (`llm_images.PICTURE_SPECS`), sound (`llm_audio.AUDIO_MODEL`) or
// video (`llm_video.VIDEO_SPECS`),
// and what each embedding family is tuned on (its `modalities` in
// `embedding_models.py`), must be among what the card says the model takes.
//
// Gives: for a robot policy, actions, read from the outputs its converter
// declares apart from its inputs. For a language model (text) and an embedding
// model (a vector) the output is not read from the code: it is fixed by the tab
// the card sits on, which is the one thing a card's tab already says.
//
// - A Whisper (the speech tab): read from the converted file's signatures as
//   `stt_litert.py` declares them -- `encode` takes the clip's mel
//   spectrogram, `stt_dataset.MEL_BINS` bins of it, so Audio and nothing
//   else; `decode` gives logits over the vocabulary, so Text -- and the
//   checkpoint has to be one `stt_dataset.MODELS` pins, at the card's
//   revision. It has a tab of its own because the language-model branch adds
//   Text to every card on its tab, which would make a Whisper Multimodal
//   (Audio and Text) rather than STT.
//
// A text-to-speech card needs a tab and a branch of its own the same way.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:litetune_website/project.dart';
import 'package:test/test.dart';

/// What the reading below needs, refused by name: it runs before any test,
/// where `expect` cannot.
void _require(bool holds, String reason) {
  if (!holds) throw StateError(reason);
}

Directory _root() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    if (File('${candidate.path}/src/litetune/models.py').existsSync()) {
      return candidate;
    }
  }
  throw StateError('cannot find src/litetune from ${Directory.current.path}');
}

String _source(String name) =>
    File('${_root().path}/src/litetune/$name').readAsStringSync();

/// The text of [source] from [start] up to [end], both required.
String _between(String source, String start, String end) {
  final from = source.indexOf(start);
  _require(from != -1, 'no "$start" in the source');
  final to = source.indexOf(end, from + start.length);
  _require(to != -1, 'no "$end" after "$start" in the source');
  return source.substring(from, to);
}

/// A module-level `NAME = "value"` of [source], or `null`.
String? _constant(String source, String name) => RegExp(
  '^${RegExp.escape(name)} = "([^"]+)"',
  multiLine: true,
).firstMatch(source)?.group(1);

/// The spec names of a tuple constant of [images] (`PICTURE_SPECS`), a
/// `*NAME` in it read as the names of the tuple `NAME` holds (`GEMMA4_SPECS`).
List<String> _specNames(String images, String tuple) {
  final listed = RegExp(
    '^${RegExp.escape(tuple)} = \\(([^)]*)\\)',
    multiLine: true,
  ).firstMatch(images);
  _require(listed != null, 'llm_images.py has no $tuple');
  return [
    for (final name in listed!.group(1)!.split(','))
      if (name.trim().startsWith('*'))
        ..._specNames(images, name.trim().substring(1))
      else if (name.trim().isNotEmpty)
        name.trim(),
  ];
}

/// `llm_images.PICTURE_SPECS` as {spec name: the model id it holds}.
Map<String, String> _pictureSpecs(String images) => {
  for (final name in _specNames(images, 'PICTURE_SPECS'))
    name: _specModel(images, name),
};

/// The arguments of `_gemma4_spec(...)` that [name] is, one per line, or
/// `null` where [name] is a `PictureSpec(...)` of its own.
List<String>? _gemma4Arguments(String images, String name) {
  if (!images.contains('\n$name = _gemma4_spec(')) return null;
  final block = _between(images, '\n$name = _gemma4_spec(', '\n)');
  return [
    for (final line in block.split('\n').skip(2))
      if (line.trim().isNotEmpty && !line.trim().startsWith('#'))
        line.trim().replaceFirst(RegExp(r',$'), ''),
  ];
}

/// The `model=` of the `PictureSpec` named [name]: a string, or a constant of
/// the module that holds one; for a `_gemma4_spec`, its second argument.
String _specModel(String images, String name) {
  final arguments = _gemma4Arguments(images, name);
  if (arguments != null) {
    // `_gemma4_spec(family, model, name, template_revision, takes_audio, ...)`,
    // the first two on one line or on two.
    final strings = [
      for (final m in RegExp(r'"([^"]+)"').allMatches(arguments.join('\n')))
        m.group(1)!,
    ];
    _require(strings.length >= 2, '$name names no model');
    return strings[1];
  }
  final block = _between(images, '\n$name = PictureSpec(', '\n)');
  final model = RegExp(
    r'^\s+model=([^,\n]+),',
    multiLine: true,
  ).firstMatch(block)?.group(1)?.trim();
  _require(model != null, '$name names no model');
  if (model!.startsWith('"')) return model.substring(1, model.length - 1);
  final value = _constant(images, model);
  _require(value != null, '$name names $model, which is no string');
  return value!;
}

/// Whether the `PictureSpec` named [name] takes audio clips too
/// (`takes_audio`): a `takes_audio=True` of its own, or a `_gemma4_spec`'s
/// fifth argument.
bool _specTakesAudio(String images, String name) {
  final arguments = _gemma4Arguments(images, name);
  if (arguments != null) {
    final positional = arguments.join(', ').split(RegExp(r',\s*'));
    // The first five: family, model, name, revision, takes_audio. A revision
    // may be a constant, so the fifth is read as the first True or False.
    final flag = positional
        .take(5)
        .lastWhere((a) => a == 'True' || a == 'False', orElse: () => '');
    _require(flag.isNotEmpty, '$name gives no takes_audio');
    return flag == 'True';
  }
  final block = _between(images, '\n$name = PictureSpec(', '\n)');
  return RegExp(r'^\s+takes_audio=True,', multiLine: true).hasMatch(block);
}

/// The models of `llm_video.VIDEO_SPECS`: each `VideoSpec`'s `picture=` is a
/// `PictureSpec` of `llm_images.py` ([specs]), whose model the video's is.
Set<String> _videoModels(String video, Map<String, String> specs) {
  final listed = RegExp(
    r'^VIDEO_SPECS: Final\[[^\]]*\]\] = \(([^)]*)\)',
    multiLine: true,
  ).firstMatch(video);
  _require(listed != null, 'llm_video.py has no VIDEO_SPECS');
  final models = <String>{};
  for (final name in listed!.group(1)!.split(',')) {
    if (name.trim().isEmpty) continue;
    final block = _between(video, '\n${name.trim()} = VideoSpec(', '\n)');
    final picture = RegExp(
      r'^\s+picture=llm_images\.(\w+),',
      multiLine: true,
    ).firstMatch(block)?.group(1);
    _require(
      picture != null && specs.containsKey(picture),
      '${name.trim()} names no PictureSpec of llm_images.py',
    );
    models.add(specs[picture]!.toLowerCase());
  }
  return models;
}

/// Each embedding family's `modalities` in `embedding_models.py`, by its
/// `model`: what litetune tunes that family on.
Map<String, List<String>> _embeddingModalities() {
  final families = RegExp(
    r'= EmbeddingFamily\(([\s\S]*?)\n\)',
  ).allMatches(_source('embedding_models.py'));
  final out = <String, List<String>>{};
  for (final family in families) {
    final body = family.group(1)!;
    final model = RegExp(
      r'^\s*model="([^"]+)",',
      multiLine: true,
    ).firstMatch(body)?.group(1);
    final modalities = RegExp(
      r'^\s*modalities=\(([^)]*)\)',
      multiLine: true,
    ).firstMatch(body)?.group(1);
    _require(
      model != null && modalities != null,
      'an EmbeddingFamily in embedding_models.py names no model or modalities',
    );
    out[model!] = [
      for (final m in RegExp(r'"([^"]+)"').allMatches(modalities!)) m.group(1)!,
    ];
  }
  _require(out.isNotEmpty, 'embedding_models.py has no EmbeddingFamily');
  return out;
}

/// The input and output names of a robot policy's converted graph, read
/// where each converter declares them.
/// The tensors [run]'s converted policy takes, as its converter declares them.
Set<String> _policyInputs(MeasuredRun run) => switch (run) {
  _ when identical(run, RobotModels.smolVla) => {
    // `vla_convert.interface_block`: the inputs `sample_actions` is exported
    // with, which the block lists before its `return`.
    for (final m in RegExp(r'"name": f?"([a-z_]+)').allMatches(
      _between(
        _source('vla_convert.py'),
        'def interface_block(',
        '\n    return {',
      ),
    ))
      m.group(1)!,
  },
  _ when identical(run, RobotModels.groot) => {
    // `vla_groot._ROLES`: the graphs that take the policy's own inputs (the
    // prompt's ids, the pictures, the robot's state). The graphs between them
    // pass features along.
    for (final role in ['embed', 'vision', 'head'])
      ..._roleNames(_source('vla_groot.py'), '_ROLES: Final', role),
  },
  _ when identical(run, RobotModels.pi05) => {
    // `vla_pi05.ROLES`: the prompt's ids and the camera images. The robot's
    // state reaches the policy inside the prompt, as bins LeRobot's
    // preprocessor writes after "State: " (`pi05_prompt_tokens` rebuilds that
    // template in `vla_pi05_script.py`), so it is read from there.
    for (final role in ['embed', 'vision'])
      ..._roleNames(_source('vla_pi05.py'), 'ROLES: Final', role),
    if (_source('vla_pi05_script.py').contains(r'State: {')) 'state',
  },
  _ => throw StateError(
    '${run.name} is a robot card this test does not read the tensors of: '
    'teach _policyInputs and _policyOutputs where its converter declares them',
  ),
};

/// The tensors [run]'s converted policy gives, read apart from what it takes
/// ([_policyInputs]), so an input named `action_*` cannot pass for an output.
Set<String> _policyOutputs(MeasuredRun run) => switch (run) {
  _ when identical(run, RobotModels.smolVla) => {
    // `vla_convert.interface_block`'s `"outputs"`: its one output.
    for (final m in RegExp(r'"name": "([a-z_]+)"').allMatches(
      _between(
        _between(_source('vla_convert.py'), 'def interface_block(', '\ndef '),
        '"outputs": [',
        '],',
      ),
    ))
      m.group(1)!,
  },
  _ when identical(run, RobotModels.groot) => {
    // `vla_groot._OUT_ROLES`: the one graph that gives the actions.
    ..._roleNames(_source('vla_groot.py'), '_OUT_ROLES: Final', 'head'),
  },
  _ when identical(run, RobotModels.pi05) => {
    // `vla_pi05.OUT_ROLES`: the head gives the chunk of actions.
    ..._roleNames(_source('vla_pi05.py'), 'OUT_ROLES: Final', 'head'),
  },
  _ => throw StateError(
    '${run.name} is a robot card this test does not read the tensors of: '
    'teach _policyInputs and _policyOutputs where its converter declares them',
  ),
};

/// The names `role` lists in the mapping `vla_groot.py` opens with [table].
List<String> _roleNames(String source, String table, String role) {
  final block = _between(source, table, '\n}');
  final match = RegExp(
    '"${RegExp.escape(role)}": \\(([^)]*)\\)',
  ).firstMatch(block);
  _require(match != null, 'vla_groot.py $table has no "$role" role');
  return [
    for (final m in RegExp(r'"([a-z_0-9]+)"').allMatches(match!.group(1)!))
      m.group(1)!,
  ];
}

/// `stt_dataset.MEL_BINS`, and the `encode` and `decode` signatures of
/// `stt_litert.py`'s docstring, the file the app's Whisper profile runs.
({int melBins, String encode, String decode}) _whisperSignatures() {
  final dataset = _source('stt_dataset.py');
  final bins = RegExp(
    r'^MEL_BINS: Final = (\d+)$',
    multiLine: true,
  ).firstMatch(dataset)?.group(1);
  _require(bins != null, 'stt_dataset.py has no MEL_BINS');
  final litert = _source('stt_litert.py');
  final encode = RegExp(r'`encode\([^`]*`').firstMatch(litert)?.group(0);
  final decode = RegExp(r'`decode\([^`]*`').firstMatch(litert)?.group(0);
  _require(encode != null, 'stt_litert.py declares no encode signature');
  _require(decode != null, 'stt_litert.py declares no decode signature');
  return (melBins: int.parse(bins!), encode: encode!, decode: decode!);
}

/// `stt_dataset.MODELS`: the Whisper checkpoints litetune takes, by Hub id,
/// each with the commit it pins.
Map<String, String> _whisperModels() {
  final block = _between(_source('stt_dataset.py'), 'MODELS: Final', '\n}');
  return {
    for (final m in RegExp(r'"([\w./-]+)": "([0-9a-f]{40})"').allMatches(block))
      m.group(1)!: m.group(2)!,
  };
}

/// The pinned `config.json` fields of every language and embedding card's
/// checkpoint, by Hub id.
Map<String, Map<String, Object?>> _configs() {
  final doc =
      jsonDecode(File('test/fixtures/model_configs.json').readAsStringSync())
          as Map<String, Object?>;
  return {
    for (final MapEntry(:key, :value)
        in (doc['models'] as Map<String, Object?>).entries)
      key: value as Map<String, Object?>,
  };
}

/// What [run]'s model takes, in [ModelInput] order: from its pinned config
/// for a language or embedding model, from its graph for a robot policy.
List<ModelInput> _fromModel(
  MeasuredRun run, {
  required ModelsTab tab,
  required Map<String, Map<String, Object?>> configs,
}) {
  final found = <ModelInput>{};
  switch (tab) {
    case ModelsTab.llm || ModelsTab.embeddings:
      final config = configs[run.hubId];
      _require(
        config != null,
        '${run.hubId} has no entry in test/fixtures/model_configs.json: '
        "read its config.json's vision_config and audio_config, and its "
        'video evidence, and pin them',
      );
      found.add(ModelInput.text);
      if (config!['vision_config'] == true) found.add(ModelInput.images);
      if (config['audio_config'] == true) found.add(ModelInput.audio);
      final evidence = config['video_evidence'];
      _require(
        config['video'] is bool && evidence is List,
        '${run.hubId} pins no video and video_evidence',
      );
      // Video counts only with a vision tower, and only on evidence.
      _require(
        config['video'] ==
            (config['vision_config'] == true && (evidence as List).isNotEmpty),
        '${run.hubId} pins video ${config['video']} against its evidence',
      );
      if (config['video'] == true) found.add(ModelInput.video);
    case ModelsTab.robots:
      final tensors = _policyInputs(run);
      if (tensors.contains('lang_tokens') || tensors.contains('input_ids')) {
        found.add(ModelInput.text);
      }
      if (tensors.any((t) => t.startsWith('image')) ||
          tensors.contains('pixel_values')) {
        found.add(ModelInput.images);
      }
      if (tensors.contains('state')) found.add(ModelInput.robotState);
    case ModelsTab.speech:
      final pinned = _whisperModels()[run.hubId];
      _require(
        pinned != null,
        '${run.hubId} is not a Whisper stt_dataset.MODELS pins',
      );
      _require(
        pinned!.startsWith(run.revision ?? '-'),
        '${run.name} names ${run.revision}, stt_dataset.MODELS pins $pinned',
      );
      final signatures = _whisperSignatures();
      // One input, the mel spectrogram of the clip: sound, and nothing else.
      if (RegExp(
        '^`encode\\(args_0 f32\\[1, ${signatures.melBins}, \\d+\\]\\)',
      ).hasMatch(signatures.encode)) {
        found.add(ModelInput.audio);
      }
  }
  return [
    for (final input in ModelInput.values)
      if (found.contains(input)) input,
  ];
}

/// What [run] gives: read from the code for a robot policy; for a language
/// model and an embedding model, fixed by [tab] (see the file's header).
ModelOutput? _outputFromCode(MeasuredRun run, ModelsTab tab) => switch (tab) {
  ModelsTab.llm => ModelOutput.text,
  ModelsTab.embeddings => ModelOutput.vector,
  ModelsTab.robots =>
    _policyOutputs(run).any((t) => t.startsWith('action'))
        ? ModelOutput.actions
        : null,
  // Logits over the vocabulary: tokens, decoded to text.
  ModelsTab.speech =>
    RegExp(
          r'-> output_0 f32\[1, \d+, vocab\]`$',
        ).hasMatch(_whisperSignatures().decode)
        ? ModelOutput.text
        : null,
};

Future<String> _render(Component page) async {
  final response = await renderComponent(page, standalone: true);
  return utf8.decode(response.body);
}

void main() {
  final images = _source('llm_images.py');
  final specs = _pictureSpecs(images);
  final pictureModels = {for (final m in specs.values) m.toLowerCase()};
  // `llm_audio.AUDIO_SPECS`: the picture specs that take audio clips too.
  final audioModels = {
    for (final MapEntry(key: name, value: model) in specs.entries)
      if (_specTakesAudio(images, name)) model.toLowerCase(),
  };
  // `llm_audio.AUDIO_MODEL` is `llm_images.IMAGE_MODEL`, or a string.
  final audioName = RegExp(
    r'^AUDIO_MODEL = (\S+)',
    multiLine: true,
  ).firstMatch(_source('llm_audio.py'))?.group(1);
  final audioModel = audioName == null
      ? null
      : audioName.startsWith('"')
      ? audioName.substring(1, audioName.length - 1)
      : _constant(images, audioName);
  final modalities = _embeddingModalities();
  final configs = _configs();
  final videoModels = _videoModels(_source('llm_video.py'), specs);

  final tabs = {
    ModelsTab.llm: LlmModels.measured,
    ModelsTab.embeddings: EmbeddingModels.measured,
    ModelsTab.robots: RobotModels.measured,
    ModelsTab.speech: SpeechModels.measured,
  };

  test('the code is read', () {
    expect(specs, isNotEmpty);
    expect(specs.values, contains('google/gemma-4-E2B-it'));
    expect(videoModels, contains('huggingfacetb/smolvlm2-500m-video-instruct'));
    expect(audioModels, contains(audioModel!.toLowerCase()));
    expect(audioModel, isNotNull, reason: 'llm_audio.py has no AUDIO_MODEL');
    for (final run in EmbeddingModels.measured) {
      expect(modalities[run.hubId], contains('text'), reason: run.hubId);
    }
    for (final run in RobotModels.measured) {
      expect(_policyInputs(run), isNotEmpty, reason: run.name);
      expect(_policyOutputs(run), isNotEmpty, reason: run.name);
    }
  });

  test('what a Whisper takes is read from the signatures its file has', () {
    final signatures = _whisperSignatures();
    expect(signatures.melBins, 80);
    expect(signatures.encode, startsWith('`encode(args_0 f32[1, 80, 3000])'));
    expect(signatures.decode, endsWith('-> output_0 f32[1, 128, vocab]`'));
    expect(_whisperModels().keys, [
      for (final run in SpeechModels.measured) run.hubId,
    ]);
  });

  test('what GR00T takes is read from the tensors its policy takes', () {
    final tensors = _policyInputs(RobotModels.groot);
    // Images from the vision graph's pixel_values, not from the features the
    // graphs pass between them.
    expect(tensors, containsAll(['input_ids', 'pixel_values', 'state']));
    expect(_policyOutputs(RobotModels.groot), {'action_pred'});
    expect(_policyOutputs(RobotModels.smolVla), {'actions'});
    expect(tensors.where((t) => t.startsWith('action')), isEmpty);
    expect(tensors, isNot(contains('image_features')));
    expect(tensors.where((t) => t.startsWith('image')), isEmpty);
  });

  test('every card says what its model takes', () {
    for (final MapEntry(key: tab, value: runs) in tabs.entries) {
      for (final run in runs) {
        expect(
          run.inputs,
          _fromModel(run, tab: tab, configs: configs),
          reason: '${run.name} (${run.hubId})',
        );
        expect(
          run.output,
          _outputFromCode(run, tab),
          reason: '${run.name} (${run.hubId})',
        );
      }
    }
  });

  test(
    'the pinned configs are the cards\' checkpoints, at their revisions',
    () {
      final cards = [...LlmModels.measured, ...EmbeddingModels.measured];
      expect(configs.keys.toSet(), {for (final run in cards) run.hubId});
      for (final run in cards) {
        final pinned = configs[run.hubId]!['revision'] as String;
        if (run.revision case final revision?) {
          expect(pinned, revision, reason: run.name);
        }
      }
    },
  );

  test('what litetune trains a model on, the model takes', () {
    for (final run in LlmModels.measured) {
      final id = run.hubId.toLowerCase();
      if (pictureModels.contains(id)) {
        expect(run.inputs, contains(ModelInput.images), reason: run.name);
      }
      if (audioModels.contains(id)) {
        expect(run.inputs, contains(ModelInput.audio), reason: run.name);
      }
      if (videoModels.contains(id)) {
        expect(run.inputs, contains(ModelInput.video), reason: run.name);
      }
    }
    for (final run in EmbeddingModels.measured) {
      final tuned = modalities[run.hubId] ?? const <String>[];
      if (tuned.contains('image')) {
        expect(run.inputs, contains(ModelInput.images), reason: run.name);
      }
      if (tuned.contains('audio')) {
        expect(run.inputs, contains(ModelInput.audio), reason: run.name);
      }
    }
  });

  test('each card\'s kind is the one the owner named for it', () {
    final kinds = {
      for (final run in tabs.values.expand((runs) => runs))
        run.name: ModelType.ofRun(run),
    };
    final notText = {
      for (final MapEntry(:key, :value) in kinds.entries)
        if (value != ModelType.llm) key: value,
    };
    expect(notText, {
      'Gemma 4 E2B': ModelType.multimodal,
      'Gemma 4 E4B': ModelType.multimodal,
      'Nemotron 3.5 Bolt E2B': ModelType.multimodal,
      'Nemotron 3.5 Bolt E4B': ModelType.multimodal,
      'Gemma 4 31B': ModelType.vlm,
      'Qwen3.5 0.8B': ModelType.vlm,
      'Qwen3.5 2B': ModelType.vlm,
      'Qwen3.5 4B': ModelType.vlm,
      'LFM2.5 VL 450M': ModelType.vlm,
      'SmolVLM2 500M': ModelType.vlm,
      'InternVL3 1B': ModelType.vlm,
      'EmbeddingGemma 2': ModelType.multimodalEmbedding,
      'bge-small-en-v1.5': ModelType.embedding,
      'SmolVLA': ModelType.vla,
      'GR00T N1.7': ModelType.vla,
      'Whisper tiny': ModelType.stt,
      'Whisper base': ModelType.stt,
      'Whisper small': ModelType.stt,
      'π0.5': ModelType.vla,
    });
    // Every other card is a language model of text alone.
    for (final MapEntry(:key, :value) in kinds.entries) {
      if (!notText.containsKey(key)) {
        expect(value, ModelType.llm, reason: key);
      }
    }
  });

  test('a kind is read off what a model takes and gives', () {
    const t = ModelInput.text;
    const i = ModelInput.images;
    const a = ModelInput.audio;
    const s = ModelInput.robotState;
    const v = ModelInput.video;
    expect(ModelType.of([t], ModelOutput.text), ModelType.llm);
    expect(ModelType.of([t, i], ModelOutput.text), ModelType.vlm);
    // A video is taken through the vision tower: pictures, for the kind.
    expect(ModelType.of([t, i, v], ModelOutput.text), ModelType.vlm);
    expect(ModelType.of([t, v], ModelOutput.text), ModelType.vlm);
    expect(ModelType.of([t, i, a, v], ModelOutput.text), ModelType.multimodal);
    expect(
      ModelType.of([t, i, a, v], ModelOutput.vector),
      ModelType.multimodalEmbedding,
    );
    expect(ModelType.of([t, a], ModelOutput.text), ModelType.multimodal);
    expect(ModelType.of([t, i, a], ModelOutput.text), ModelType.multimodal);
    expect(ModelType.of([a], ModelOutput.text), ModelType.stt);
    expect(ModelType.of([t], ModelOutput.vector), ModelType.embedding);
    expect(
      ModelType.of([t, i], ModelOutput.vector),
      ModelType.multimodalEmbedding,
    );
    expect(
      ModelType.of([t, i, a], ModelOutput.vector),
      ModelType.multimodalEmbedding,
    );
    expect(ModelType.of([t, i, s], ModelOutput.actions), ModelType.vla);
    expect(ModelType.of([t], ModelOutput.speech), ModelType.tts);
    // Pairings no kind names are refused, not given the nearest kind.
    for (final (inputs, output) in [
      ([t], ModelOutput.actions),
      ([i, s], ModelOutput.actions),
      ([i], ModelOutput.actions),
      ([t, s], ModelOutput.vector),
      ([t, s], ModelOutput.text),
      ([t, i], ModelOutput.speech),
      ([t, v], ModelOutput.speech),
      (<ModelInput>[], ModelOutput.text),
    ]) {
      expect(
        () => ModelType.of(inputs, output),
        throwsStateError,
        reason: '$inputs → $output',
      );
    }
  });

  test('each card\'s words are the ones its page and its card show', () {
    final words = {
      for (final run in tabs.values.expand((runs) => runs))
        run.name: ModelType.takesAndGives(run),
    };
    final other = {...words}..removeWhere((_, said) => said == 'Text → text');
    const video = 'Text, images, video → text';
    const all = 'Text, images, audio, video → text';
    const robot = 'Text, images, robot state → actions';
    expect(other, {
      'Gemma 4 E2B': all,
      'Gemma 4 E4B': all,
      'Nemotron 3.5 Bolt E2B': all,
      'Nemotron 3.5 Bolt E4B': all,
      'Gemma 4 31B': video,
      'Qwen3.5 0.8B': video,
      'Qwen3.5 2B': video,
      'Qwen3.5 4B': video,
      'LFM2.5 VL 450M': 'Text, images → text',
      'SmolVLM2 500M': video,
      'InternVL3 1B': video,
      'EmbeddingGemma 2': 'Text, images, audio, video → vector',
      'bge-small-en-v1.5': 'Text → vector',
      'SmolVLA': robot,
      'GR00T N1.7': robot,
      'π0.5': robot,
      'Whisper tiny': 'Audio → text',
      'Whisper base': 'Audio → text',
      'Whisper small': 'Audio → text',
    });
  });

  test('a card whose inputs and output no kind has says nothing', () {
    final run = tabs.values.first.first;
    expect(
      () => ModelType.takesAndGives((
        name: run.name,
        slug: run.slug,
        formats: run.formats,
        inputs: const [ModelInput.text, ModelInput.robotState],
        output: run.output,
        what: run.what,
        how: run.how,
        hubId: run.hubId,
        revision: run.revision,
        anchor: run.anchor,
        runtimes: run.runtimes,
      )),
      throwsStateError,
    );
  });

  test('the words a reader may look for are in the listing of LLMs', () {
    expect(ModelsPage.multimodal, contains('multimodal models'));
    expect(ModelsPage.multimodal, contains('vision-language model (VLM)'));
  });

  test('a card lists each input once, in the order the enum gives', () {
    for (final run in tabs.values.expand((runs) => runs)) {
      expect(run.inputs, isNotEmpty, reason: run.name);
      final order = [for (final input in run.inputs) input.index];
      expect(order, orderedEquals([...order]..sort()), reason: run.name);
      expect(order.toSet(), hasLength(order.length), reason: run.name);
    }
  });

  test('the inputs are Text, Images, Audio and Robot state', () {
    expect(
      [for (final input in ModelInput.values) input.label],
      ['Text', 'Images', 'Audio', 'Video', 'Robot state'],
    );
  });

  group('rendered', () {
    setUpAll(Jaspr.initializeApp);

    test('on a card, what it takes and gives, in its link\'s name', () async {
      for (final MapEntry(key: tab, value: runs) in tabs.entries) {
        final html = await _render(ModelsPage(version: '0.0.0', tab: tab));
        final flat = html.replaceAll(RegExp(r'\s*\n\s*'), '');
        final cards = RegExp(
          r'<article class="measured-card"[^>]*>(.*?)</article>',
        ).allMatches(flat).toList();
        expect(cards, hasLength(runs.length));
        expect(flat, isNot(contains('popovertarget')), reason: tab.label);
        expect(flat, isNot(contains('<button')), reason: tab.label);
        expect(
          flat.contains(ModelsPage.multimodal),
          tab == ModelsTab.llm,
          reason: tab.label,
        );
        for (final (i, card) in cards.indexed) {
          final run = runs[i];
          final body = card.group(1)!;
          final [inputs, output] = ModelType.takesAndGives(run).split(' → ');
          expect(
            'class="measured-card-takes">$inputs'
                    '<span aria-hidden="true"> → </span>'
                    '<span class="visually-hidden"> to </span>$output</span>'
                .allMatches(body),
            hasLength(1),
            reason: run.name,
          );
          // The card's one link, to its page, named: the model, what it takes
          // and gives, what was measured.
          final links = RegExp(
            r'<a class="measured-card-link" href="([^"]+)">(.*?)</a>',
          ).allMatches(body).toList();
          expect(links, hasLength(1), reason: run.name);
          expect(
            links.single.group(1),
            MeasuredCards.pagePath(tab.path, run),
            reason: run.name,
          );
          final name = links.single
              .group(2)!
              .replaceAll('<span aria-hidden="true"> → </span>', '')
              .replaceAll(RegExp('<[^>]+>'), ' ')
              .replaceAll(RegExp(r'\s+'), ' ')
              .trim();
          expect(
            name,
            '${run.name} , $inputs to $output ${run.how} '
            'what it is, and what was measured',
            reason: run.name,
          );
        }
      }
    });

    test('on a page, what it takes and gives, once', () async {
      final measurements = File(
        '${_root().path}/MEASUREMENTS.md',
      ).readAsStringSync();
      for (final entry in kModelPages) {
        final html = await _render(
          ModelPage(
            version: '0.0.0',
            entry: entry,
            heading: entry.run.name,
            measurements: measurements,
            readme: readmeMarkdown,
          ),
        );
        final flat = html.replaceAll(RegExp(r'\s*\n\s*'), '');
        expect(flat, isNot(contains('popovertarget')), reason: entry.run.name);
        final line =
            RegExp(r'<dt>((?:(?!</dt>).)*)</dt><dd[^>]*>((?:(?!</dd>).)*)</dd>')
                .allMatches(flat)
                .where((m) => m.group(1)!.startsWith('The model takes'));
        expect(line, hasLength(1), reason: entry.run.name);
        // Each arrow drawn but hidden, a word said in its place.
        const arrow = '<span aria-hidden="true"> → </span>';
        expect(
          line.single.group(1),
          'The model takes$arrow<span class="visually-hidden"> and </span>gives',
          reason: entry.run.name,
        );
        final [inputs, output] = ModelType.takesAndGives(
          entry.run,
        ).split(' → ');
        expect(
          line.single.group(2),
          '$inputs$arrow<span class="visually-hidden"> to </span>$output',
          reason: entry.run.name,
        );
        // What a screen reader is told, the hidden arrows dropped.
        expect(
          line.single
              .group(2)!
              .replaceAll(arrow, '')
              .replaceAll(RegExp('<[^>]+>'), ''),
          ModelType.takesAndGives(entry.run).replaceAll(' → ', ' to '),
          reason: entry.run.name,
        );
      }
    });
  });
}
