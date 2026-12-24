// The input badges on every card and model page, read from the code they
// describe, so that a badge cannot say what litetune does not do for a model
// or leave out what it does.
//
// - Text: every language model; EmbeddingGemma 2 where
//   `embedding_tune.MODALITIES` names "text"; a robot policy whose converted
//   graph takes the instruction as token ids.
// - Images: a language model whose Hub id a `PictureSpec` in
//   `llm_images.PICTURE_SPECS` names (the ids `tune` trains on pictures and
//   `convert` exports with a vision encoder); EmbeddingGemma 2 where
//   `embedding_tune.MODALITIES` names "image"; a robot policy whose graph takes
//   camera images.
// - Audio: the language model `llm_audio.AUDIO_MODEL` names.
// - Actions: a robot policy whose graph takes the robot's state and gives
//   actions.
//
// A card added for a model `PICTURE_SPECS` names fails here until it carries
// Images.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/robot_models.dart';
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

/// `llm_images.PICTURE_SPECS` as {spec name: the model id it holds}.
Map<String, String> _pictureSpecs(String images) {
  final listed = RegExp(
    r'^PICTURE_SPECS = \(([^)]*)\)',
    multiLine: true,
  ).firstMatch(images);
  _require(listed != null, 'llm_images.py has no PICTURE_SPECS');
  final names = [
    for (final name in listed!.group(1)!.split(','))
      if (name.trim().isNotEmpty) name.trim(),
  ];
  return {for (final name in names) name: _specModel(images, name)};
}

/// The `model=` of the `PictureSpec` named [name]: a string, or a constant of
/// the module that holds one.
String _specModel(String images, String name) {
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

/// `MODALITIES` of `embedding_tune.py`.
List<String> _embeddingModalities() {
  final match = RegExp(
    r'^MODALITIES: tuple\[str, \.\.\.\] = \(([^)]*)\)',
    multiLine: true,
  ).firstMatch(_source('embedding_tune.py'));
  _require(match != null, 'embedding_tune.py has no MODALITIES');
  return [
    for (final m in RegExp(r'"([^"]+)"').allMatches(match!.group(1)!))
      m.group(1)!,
  ];
}

/// The input and output names of a robot policy's converted graph, read
/// where each converter declares them.
Set<String> _policyTensors(MeasuredRun run) => switch (run) {
  _ when identical(run, RobotModels.smolVla) => {
    // `vla_convert.interface_block`: the inputs `sample_actions` is exported
    // with, and its one output.
    for (final m in RegExp(r'"name": f?"([a-z_]+)').allMatches(
      _between(
        _source('vla_convert.py'),
        'def interface_block(',
        '\n    return {',
      ),
    ))
      m.group(1)!,
    for (final m in RegExp(
      r'"name": "([a-z_]+)"',
    ).allMatches(_between(_source('vla_convert.py'), '"outputs": [', '],')))
      m.group(1)!,
  },
  _ when identical(run, RobotModels.groot) => {
    // `vla_groot._ROLES` and `_OUT_ROLES`: the graphs that take the policy's
    // own inputs (the prompt's ids, the pictures, the robot's state) and the
    // one that gives its actions. The graphs between them pass features along.
    for (final role in ['embed', 'vision', 'head'])
      ..._roleNames(_source('vla_groot.py'), '_ROLES: Final', role),
    ..._roleNames(_source('vla_groot.py'), '_OUT_ROLES: Final', 'head'),
  },
  _ => throw StateError(
    '${run.name} is a robot card this test does not read the tensors of: '
    'teach _policyTensors where its converter declares them',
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

/// What the code says [run]'s badges are, in [ModelInput] order.
List<ModelInput> _fromCode(
  MeasuredRun run, {
  required ModelsTab tab,
  required Set<String> pictureModels,
  required String audioModel,
  required List<String> embeddingModalities,
}) {
  final found = <ModelInput>{};
  switch (tab) {
    case ModelsTab.llm:
      found.add(ModelInput.text);
      final id = run.hubId.toLowerCase();
      if (pictureModels.contains(id)) found.add(ModelInput.images);
      if (id == audioModel.toLowerCase()) found.add(ModelInput.audio);
    case ModelsTab.embeddings:
      if (embeddingModalities.contains('text')) found.add(ModelInput.text);
      if (embeddingModalities.contains('image')) found.add(ModelInput.images);
    case ModelsTab.robots:
      final tensors = _policyTensors(run);
      if (tensors.contains('lang_tokens') || tensors.contains('input_ids')) {
        found.add(ModelInput.text);
      }
      if (tensors.any((t) => t.startsWith('image')) ||
          tensors.contains('pixel_values')) {
        found.add(ModelInput.images);
      }
      if (tensors.contains('state') &&
          tensors.any((t) => t.startsWith('action'))) {
        found.add(ModelInput.actions);
      }
  }
  return [
    for (final input in ModelInput.values)
      if (found.contains(input)) input,
  ];
}

Future<String> _render(Component page) async {
  final response = await renderComponent(page, standalone: true);
  return utf8.decode(response.body);
}

void main() {
  final images = _source('llm_images.py');
  final specs = _pictureSpecs(images);
  final pictureModels = {for (final m in specs.values) m.toLowerCase()};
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

  final tabs = {
    ModelsTab.llm: LlmModels.measured,
    ModelsTab.embeddings: EmbeddingModels.measured,
    ModelsTab.robots: RobotModels.measured,
  };

  test('the code is read', () {
    expect(specs, isNotEmpty);
    expect(specs.values, contains('google/gemma-4-E2B-it'));
    expect(audioModel, isNotNull, reason: 'llm_audio.py has no AUDIO_MODEL');
    expect(modalities, contains('text'));
    for (final run in RobotModels.measured) {
      expect(_policyTensors(run), isNotEmpty, reason: run.name);
    }
  });

  test('GR00T\'s badges are read from the tensors its policy takes', () {
    final tensors = _policyTensors(RobotModels.groot);
    // Images from the vision graph's pixel_values, not from the features the
    // graphs pass between them.
    expect(tensors, containsAll(['input_ids', 'pixel_values', 'state']));
    expect(tensors, contains('action_pred'));
    expect(tensors, isNot(contains('image_features')));
    expect(tensors.where((t) => t.startsWith('image')), isEmpty);
  });

  test('every card carries the badges the code gives its model', () {
    for (final MapEntry(key: tab, value: runs) in tabs.entries) {
      for (final run in runs) {
        expect(
          run.inputs,
          _fromCode(
            run,
            tab: tab,
            pictureModels: pictureModels,
            audioModel: audioModel!,
            embeddingModalities: modalities,
          ),
          reason: '${run.name} (${run.hubId})',
        );
      }
    }
  });

  test('a card lists each badge once, in the order the enum gives', () {
    for (final run in tabs.values.expand((runs) => runs)) {
      expect(run.inputs, isNotEmpty, reason: run.name);
      final order = [for (final input in run.inputs) input.index];
      expect(order, orderedEquals([...order]..sort()), reason: run.name);
      expect(order.toSet(), hasLength(order.length), reason: run.name);
    }
  });

  test('the badges are Text, Images, Audio and Actions', () {
    expect(
      [for (final input in ModelInput.values) input.label],
      ['Text', 'Images', 'Audio', 'Actions'],
    );
  });

  group('rendered', () {
    setUpAll(Jaspr.initializeApp);

    test('on a card, kept out of the link\'s accessible name', () async {
      for (final MapEntry(key: tab, value: runs) in tabs.entries) {
        final html = await _render(ModelsPage(version: '0.0.0', tab: tab));
        final cards = RegExp(
          r'<a class="measured-card"[^>]*>(.*?)</a>',
          dotAll: true,
        ).allMatches(html).toList();
        expect(cards, hasLength(runs.length));
        for (final (i, card) in cards.indexed) {
          final badges = RegExp(
            r'<span class="inputs" aria-hidden="true">((?:<span class="input">[^<]+</span>)*)</span>',
            dotAll: true,
          ).firstMatch(card.group(1)!);
          expect(badges, isNotNull, reason: runs[i].name);
          expect(
            [
              for (final m in RegExp(
                r'<span class="input">([^<]+)</span>',
              ).allMatches(badges!.group(1)!))
                m.group(1),
            ],
            [for (final input in runs[i].inputs) input.label],
            reason: runs[i].name,
          );
          // Hidden from the link's name, so the card says them in words.
          expect(
            card.group(1),
            contains(
              '<span class="visually-hidden">, '
              '${ModelInput.spoken(runs[i].inputs)}</span>',
            ),
            reason: runs[i].name,
          );
        }
      }
    });

    test('in words, as a list is said', () {
      expect(ModelInput.spoken([ModelInput.text]), 'works with Text');
      expect(
        ModelInput.spoken([ModelInput.text, ModelInput.images]),
        'works with Text and Images',
      );
      expect(
        ModelInput.spoken([
          ModelInput.text,
          ModelInput.images,
          ModelInput.actions,
        ]),
        'works with Text, Images and Actions',
      );
    });

    test('on a page, as a named list', () async {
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
          ),
        );
        final list = RegExp(
          r'<ul class="inputs" aria-label="Works with">(.*?)</ul>',
          dotAll: true,
        ).firstMatch(html);
        expect(list, isNotNull, reason: entry.run.name);
        expect(
          [
            for (final m in RegExp(
              r'<li class="input">([^<]+)</li>',
            ).allMatches(list!.group(1)!))
              m.group(1),
          ],
          [for (final input in entry.run.inputs) input.label],
          reason: entry.run.name,
        );
      }
    });
  });
}
