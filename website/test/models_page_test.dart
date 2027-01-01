// The embeddings half of `/models`: the same card as the language-model half,
// and a note under it. What numerals it still has -- a sample size, a SoC, a
// precision -- have to be ones a reader can find in the files the page says
// they come from, so this checks every one against the sections of
// MEASUREMENTS.md and docs/ that name an embedding model -- scoped to those sections,
// because "somewhere in a 2,500-line file" is a bar any plausible number
// clears.
import 'dart:io';

import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:test/test.dart';

Directory _root() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    if (File('${candidate.path}/MEASUREMENTS.md').existsSync()) {
      return candidate;
    }
  }
  throw StateError(
    'cannot find MEASUREMENTS.md from ${Directory.current.path}',
  );
}

/// The text from the line [from] starts to the line [to] starts, exclusive.
///
/// A section that is the last in its file runs to the end of it, so a missing
/// [to] is that; a missing [from] is a renamed section and fails.
String _between(String text, String from, String to) {
  final start = text.indexOf(from);
  if (start < 0) throw StateError('no "$from" in the file');
  var end = text.indexOf(to, start + from.length);
  if (end < 0) end = text.length;
  return text.substring(start, end);
}

/// Every section of [text] whose heading names [name], each from its heading
/// to the next heading of the same level or higher, joined. Subsections are
/// part of their section.
String _sectionsNaming(String text, String name) {
  final heading = RegExp(r'^(#{2,6}) (.*)$', multiLine: true);
  // Not a `## ` line inside a fenced block: those are shell comments.
  final fences = [
    for (final m in RegExp(r'^```', multiLine: true).allMatches(text)) m.start,
  ];
  bool fenced(int at) => fences.where((f) => f < at).length.isOdd;
  final all = [
    for (final m in heading.allMatches(text))
      if (!fenced(m.start)) m,
  ];
  final out = StringBuffer();
  for (var i = 0; i < all.length; i++) {
    final level = all[i].group(1)!.length;
    if (!all[i].group(2)!.contains(name)) continue;
    var end = text.length;
    for (var j = i + 1; j < all.length; j++) {
      if (all[j].group(1)!.length <= level) {
        end = all[j].start;
        break;
      }
    }
    out.writeln(text.substring(all[i].start, end));
  }
  return out.toString();
}

/// Every string the embeddings half renders, card and panel included.
List<String> _embeddingsCopy() => [
  for (final run in EmbeddingModels.measured) ...[
    run.name,
    run.how,
    run.what,
    for (final ran in run.runtimes) ran.target.label,
  ],
];

String _normalise(String text) =>
    text.replaceAll('−', '-').replaceAll(' ', ' ');

void main() {
  final root = _root();
  final measurements = File('${root.path}/MEASUREMENTS.md').readAsStringSync();
  final readme = File('${root.path}/README.md').readAsStringSync();
  // Where the README's long sections went: the model, its decider and its
  // pictures, its NPU files.
  final docs = [
    for (final name in ['models', 'tasks', 'formats'])
      File('${root.path}/docs/$name.md').readAsStringSync(),
  ];

  // The sections the page draws on: the one that introduces the text path and
  // holds the end-to-end runs, the text NPU run, the Mac section (whose last
  // rows are the text file's GPU run), the picture run and its host
  // subsections, and the Windows and Linux GPU run.
  final measurementsSource = _between(
    measurements,
    "## EmbeddingGemma 2: a decider fine-tuned and grafted into Google's file",
    '\n## ',
  );
  final npu = _between(
    measurements,
    '## EmbeddingGemma 2 on a Qualcomm NPU',
    '\n## ',
  );
  final mac = _between(
    measurements,
    '## The CPU and the GPU on a Mac',
    '\n## ',
  );
  final pictures = _between(
    measurements,
    '## EmbeddingGemma 2 on images: beans',
    '\n## ',
  );
  final gpu = _between(
    measurements,
    '## The GPU on Windows and Linux',
    '\n## ',
  );
  // The docs split EmbeddingGemma 2 by axis -- the model and its pictures in
  // docs/models.md, its decider in docs/tasks.md, its NPU files in
  // docs/formats.md -- so every section whose heading names it, each up to
  // the next heading of its own level or higher.
  final docsSource = [
    for (final doc in docs) _sectionsNaming(doc, 'EmbeddingGemma 2'),
  ].join('\n');
  // bge-small-en-v1.5's sections: its own in MEASUREMENTS.md and those of
  // docs/ whose heading names it.
  final bgeSource = [
    for (final text in [measurements, ...docs])
      _sectionsNaming(text, 'bge-small-en-v1.5'),
  ].join('\n');
  if (!bgeSource.contains('## bge-small-en-v1.5: a decider fine-tuned')) {
    throw StateError('MEASUREMENTS.md has no bge-small-en-v1.5 section');
  }
  if (!docsSource.contains(
    '### Decisions on an embedding model: EmbeddingGemma 2',
  )) {
    throw StateError('docs/tasks.md has no EmbeddingGemma 2 decider section');
  }
  final source = _normalise(
    [
      measurementsSource,
      npu,
      mac,
      pictures,
      gpu,
      docsSource,
      bgeSource,
    ].join('\n'),
  );

  test('the picture card names every measured host and backend', () {
    final targets = EmbeddingModels.embeddingGemma2.runtimes.map(
      (run) => run.target,
    );
    expect(
      targets,
      containsAll([
        RunTarget.windowsCpu,
        RunTarget.macGpu,
        RunTarget.windowsGpu,
        RunTarget.linuxGpu,
        RunTarget.qualcommNpu,
        RunTarget.intelNpu,
      ]),
    );
  });

  test('every numeral on the embeddings page is in its source sections', () {
    final numeral = RegExp(r'[+\-]?\d[\d,]*(?:\.\d+)?');
    for (final text in _embeddingsCopy()) {
      for (final match in numeral.allMatches(_normalise(text))) {
        var token = match.group(0)!;
        if (token.endsWith(',')) token = token.substring(0, token.length - 1);
        expect(
          source,
          contains(token),
          reason:
              '"$token" in "$text" is in none of the embedding models\' '
              'sections of MEASUREMENTS.md and docs/',
        );
      }
    }
  });

  test('the embedding card links to an id the measurements page emits', () {
    final ids = MeasurementsPage.idsIn(measurements);
    for (final run in EmbeddingModels.measured) {
      expect(ids, contains(run.anchor));
      expect([readme, ...docs].join('\n'), contains(run.hubId));
      expect(run.what, matches(RegExp(r'^\d+(\.\d+)?[MB]\b')));
      final revision = run.revision;
      if (revision != null) {
        expect([measurementsSource, bgeSource].join('\n'), contains(revision));
      }
    }
  });

  test('no tab puts a paragraph under its cards', () {
    // The owner's call: what each run covered is on its model page, and the
    // scope paragraphs under the cards repeated it at length on a phone.
    for (final tab in ['llm', 'embedding', 'robot', 'speech']) {
      final source = File(
        '${root.path}/website/lib/models/${tab}_models.dart',
      ).readAsStringSync();
      expect(source, isNot(contains('note:')), reason: tab);
    }
    final cards = File(
      '${root.path}/website/lib/models/measured_cards.dart',
    ).readAsStringSync();
    expect(cards, isNot(contains('measured-note')));
  });

  test('no two cards on /models share a panel id', () {
    final slugs = [
      for (final run in [
        ...LlmModels.measured,
        ...EmbeddingModels.measured,
        ...RobotModels.measured,
        ...SpeechModels.measured,
      ])
        MeasuredCards.slugFor(run),
    ];
    expect(slugs.toSet(), hasLength(slugs.length));
    expect(slugs, isNot(contains(MeasuredCards.closeTarget)));
  });

  test('the switch links the two routes main.server.dart registers', () {
    expect(ModelsTab.llm.path, '/models');
    expect(ModelsTab.embeddings.path, '/models/embeddings');
    expect(ModelsTab.robots.path, '/models/robots');
    expect(ModelsTab.speech.path, '/models/speech');
    expect(ModelsTab.speech.label, 'Speech');
    final server = File(
      '${root.path}/website/lib/main.server.dart',
    ).readAsStringSync();
    for (final tab in ModelsTab.values) {
      expect(server, contains('ModelsTab.${tab.name}'));
    }
  });
}
