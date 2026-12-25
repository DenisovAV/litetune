// Each model page's intro. "About the model" says only what the checkpoint's
// own model card and config.json print (pinned in
// `test/fixtures/model_cards/`), and nothing litetune measured. "What
// litetune measured" says only what `MEASUREMENTS.md` prints: every number
// of a task's sentence is one of its sources', and every cell of a row is
// one of that row's own section, its cost as the section writes it and its
// verdict the one the cost and interval give.
import 'dart:convert';
import 'dart:io';

import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_intros.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:test/test.dart';

File _measurements() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    final file = File('${candidate.path}/MEASUREMENTS.md');
    if (file.existsSync()) return file;
  }
  throw StateError('cannot find MEASUREMENTS.md');
}

/// The models of every file in `test/fixtures/model_cards/`, by checkpoint.
Map<String, dynamic> _cards() {
  for (final candidate in [Directory.current, Directory('website')]) {
    final dir = Directory('${candidate.path}/test/fixtures/model_cards');
    if (!dir.existsSync()) continue;
    final models = <String, dynamic>{};
    for (final file in dir.listSync().whereType<File>()) {
      if (!file.path.endsWith('.json')) continue;
      final json = jsonDecode(file.readAsStringSync()) as Map;
      for (final MapEntry(:key, :value)
          in (json['models'] as Map<String, dynamic>).entries) {
        if (models.containsKey(key)) throw StateError('$key pinned twice');
        models[key] = value;
      }
    }
    return models;
  }
  throw StateError('cannot find test/fixtures/model_cards/');
}

/// Every number in [text] as written, sign included: `+0.0050`, `−0.0017`,
/// `2,400`, `0.20.0`. A digit run inside a word (`banking77`, `Qwen3`,
/// `SM8750`, `E2B`) is part of a name, not a number, and is left to the
/// name check below.
Iterable<String> numbersIn(String text) => RegExp(
  r'(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)*(?![\w])',
).allMatches(text).map((m) => m.group(0)!.replaceFirst(RegExp(r'[.,]$'), ''));

/// Every word carrying a digit, `SM8750`, `M5`, `x86-64`, `fp32`: a name the
/// text may only use where its source uses it.
Iterable<String> namesIn(String text) => RegExp(
  r'[A-Za-z_][\w.\-]*\d[\w.\-]*|\d+[A-Za-z][\w.\-]*',
).allMatches(text).map((m) => m.group(0)!.replaceFirst(RegExp(r'[.,\-]$'), ''));

/// Words with a digit that name a number format, not a claim: any text may
/// use them.
const _generic = {'int8', 'int4', 'fp32', 'fp16', 'float32', 'float16'};

/// The held-out split of the banking77 runs.
const _banking77Split = '0c7505b2b6f69ab1';

/// A minus is a minus: the file writes some as `-`, some as `−`, and the
/// site shows them all as `−`. Bold sits between a figure and its interval
/// (`**−0.0117** ±0.0098`).
String _normal(String text) =>
    text.replaceAll('**', '').replaceAll(RegExp(r'(?<![\w.])-(?=\d)'), '−');

/// The numbers and digit-carrying names of [text] that [allowed] does not
/// print.
List<String> unsourced(String text, String allowed) => [
  for (final number in numbersIn(text))
    if (!allowed.contains(number)) number,
  for (final name in namesIn(text))
    if (!_generic.contains(name) &&
        !allowed.contains(name) &&
        // banking77 by name, or by the split every banking77 section of the
        // file records (a section that defers to another for its task names
        // the split rather than the dataset).
        !(name == 'banking77' && allowed.contains(_banking77Split)))
      name,
];

/// The verdict [cost] gives: resolved where the interval leaves out zero,
/// a loss when the converted model scored lower. `null` where the cost has
/// no single interval to read, or sits on its interval's edge.
Set<CostVerdict>? verdictsOf(String cost) {
  final m = RegExp(
    r'^([+−]?)(\d+\.\d+)(?: ±(\d+\.\d+))?$',
  ).firstMatch(cost.trim());
  if (m == null) return null;
  final value = double.parse(m.group(2)!);
  final interval = m.group(3) == null ? null : double.parse(m.group(3)!);
  if (value == 0) return {CostVerdict.same, CostVerdict.noise};
  if (interval == null) return null;
  // A cost equal to its interval is the section's call either way.
  if (value == interval) return null;
  if (value < interval) return {CostVerdict.noise};
  return {m.group(1) == '−' ? CostVerdict.gain : CostVerdict.loss};
}

String _family(MeasuredRun run) => run.name.split(' ').first.toLowerCase();

bool _onlyOfItsFamily(MeasuredRun run) =>
    kModelPages.where((e) => _family(e.run) == _family(run)).length == 1;

/// How a section says a converted model answered every row as the float
/// model did: `300/300` of the same text, no discordant row.
final _noRowChanged = RegExp(
  r"\b(\d+)/\1\b|no discordant|0 discordant|float model's text",
);

/// Words that mean the paragraph is about something other than the model.
final _notAbout = RegExp(
  r'banking77|litetune|LiteRT|ONNX|±|%|benchmark|MMLU|outperform|'
  r'state-of-the-art|best-in-class|leading',
  caseSensitive: false,
);

/// What the paragraph must and must not say the model takes.
const _inputWords = {
  ModelInput.images: r'image|picture|vision|visual|camera',
  ModelInput.audio: r'audio|speech|sound',
};

void main() {
  final measurements = _measurements().readAsStringSync();
  final cards = _cards();

  /// The text of each source: the section from its heading to the next
  /// heading of its level or higher, as `MEASUREMENTS.md` writes it.
  String source(String anchor) {
    final lines = measurements.split('\n');
    final ids = MeasurementsPage.idsIn(measurements);
    final headings = <(int, int)>[]; // (line, level)
    var fenced = false;
    for (final (i, line) in lines.indexed) {
      if (line.startsWith('```')) fenced = !fenced;
      final m = fenced ? null : RegExp(r'^(#{1,6}) ').firstMatch(line);
      if (m != null) headings.add((i, m.group(1)!.length));
    }
    final at = ids.indexOf(anchor);
    if (at < 0) throw StateError('no heading $anchor');
    // The file's own title would make the whole file one source.
    if (at == 0) throw StateError('$anchor is the whole file, not a section');
    final (start, level) = headings[at];
    final end = headings
        .skip(at + 1)
        .firstWhere((h) => h.$2 <= level, orElse: () => (lines.length, 0))
        .$1;
    // A cell is one line; the file wraps a figure and its interval apart.
    return _normal(
      lines.sublist(start, end).join('\n'),
    ).replaceAll(RegExp(r'\s+'), ' ');
  }

  test('every model page has an intro, and no intro lacks a page', () {
    expect(kModelIntros.keys.toSet(), {
      for (final entry in kModelPages) entry.run.slug,
    });
  });

  test('every checkpoint in the fixture has a page', () {
    expect(cards.keys.toSet(), {for (final e in kModelPages) e.run.hubId});
  });

  for (final entry in kModelPages) {
    final run = entry.run;
    // A page without an intro fails the first test above, by name.
    final intro = kModelIntros[run.slug];
    if (intro == null) continue;
    group(run.slug, () {
      final card = '${run.name} ${run.hubId} ${run.revision ?? ''} ${run.what}';

      /// Whether [anchor]'s section is about this checkpoint: it names it,
      /// or the name without the variant suffix the file often drops
      /// (`gemma-3-270m`, `Qwen2.5-0.5B`, `Bolt-E2B`).
      void aboutThisCheckpoint(String anchor) {
        final text = source(anchor).toLowerCase();
        final checkpoint = run.hubId.split('/').last.toLowerCase();
        final short = checkpoint.replaceFirst(
          RegExp(r'-(it|instruct|bf16|hf)$'),
          '',
        );
        expect(
          text,
          anyOf([
            contains(checkpoint),
            contains(short),
            contains(run.name.toLowerCase()),
            // A family with one card in it is named by the family alone
            // (`FunctionGemma`), which can mean only that checkpoint.
            if (_onlyOfItsFamily(run)) contains(_family(run)),
          ]),
          reason: '$anchor does not name ${run.hubId}',
        );
      }

      group('about the model', () {
        final pinned = cards[run.hubId] as Map<String, dynamic>?;

        test('says only what its card and config print', () {
          expect(pinned, isNotNull, reason: 'no fixture for ${run.hubId}');
          final allowed = [
            ...(pinned!['card'] as List).cast<String>(),
            ...(pinned['config'] as List).cast<String>(),
            pinned['license'] as String,
            pinned['licence'] as String,
            card,
          ].join('\n');
          expect(unsourced(intro.about, allowed), isEmpty);
        });

        test('names its licence', () {
          expect(intro.about, contains(pinned!['licence'] as String));
        });

        test('measures nothing and ranks nothing', () {
          expect(intro.about, isNot(contains(_notAbout)));
        });

        test('says what the model takes, as the badge does', () {
          for (final MapEntry(key: input, value: words)
              in _inputWords.entries) {
            final says = RegExp(words, caseSensitive: false);
            if (run.inputs.contains(input)) {
              expect(intro.about, contains(says), reason: input.label);
            } else {
              expect(intro.about, isNot(contains(says)), reason: input.label);
            }
          }
        });

        test('two to five sentences', () {
          final sentences = intro.about.split(
            RegExp(r'(?<=\.)\s+(?=[A-Za-z`])'),
          );
          expect(
            sentences.length,
            inInclusiveRange(2, 5),
            reason: '$sentences',
          );
        });
      });

      test('it measured something', () {
        expect(intro.tasks, isNotEmpty);
        for (final task in intro.tasks) {
          expect(task.rows, isNotEmpty, reason: task.text);
          expect(task.sources, isNotEmpty, reason: task.text);
        }
      });

      for (final (t, task) in intro.tasks.indexed) {
        group('task $t', () {
          test('its sources are about this checkpoint', () {
            for (final anchor in task.sources) {
              aboutThisCheckpoint(anchor);
            }
          });

          test('every number is one its sources or its card print', () {
            final allowed = [
              for (final anchor in task.sources) source(anchor),
              _normal(card),
            ].join('\n');
            expect(unsourced(task.text, allowed), isEmpty);
          });

          for (final (r, row) in task.rows.indexed) {
            final label = '${row.runtime} | ${row.precision}';
            group('row $r ($label)', () {
              test('its source is about this checkpoint', () {
                aboutThisCheckpoint(row.source);
              });

              test('every cell is its source\'s', () {
                final text = source(row.source);
                for (final cell in [row.runtime, row.precision]) {
                  expect(unsourced(cell, text), isEmpty, reason: cell);
                }
                expect(text, contains(row.float), reason: 'float');
                expect(text, contains(row.cost), reason: 'cost');
              });

              test('the verdict is the one its cost gives', () {
                final verdicts = verdictsOf(row.cost);
                if (verdicts != null) {
                  expect(verdicts, contains(row.verdict), reason: row.cost);
                }
                if (row.verdict == CostVerdict.same) {
                  // Same score is not same answers: the section has to say
                  // no row changed.
                  expect(verdicts, isNotNull, reason: row.cost);
                  expect(
                    source(row.source),
                    contains(_noRowChanged),
                    reason: '${row.source} says no row was the same',
                  );
                }
              });
            });
          }
        });
      }

      test('the headline is a row\'s cost, with an interval', () {
        expect(intro.headline, contains('±'));
        final allowed = [
          for (final task in intro.tasks)
            for (final row in task.rows) source(row.source),
          _normal(card),
        ].join('\n');
        expect(unsourced(intro.headline, allowed), isEmpty);
        final figure = RegExp(
          r'[+−]?\d+\.\d+(?: ±\d+\.\d+)?',
        ).allMatches(intro.headline).map((m) => m.group(0)!).first;
        expect(
          [
            for (final task in intro.tasks)
              for (final row in task.rows) row.cost,
          ].any((cost) => cost.startsWith(figure)),
          isTrue,
          reason: intro.headline,
        );
      });
    });
  }

  test('an invented number fails', () {
    final run = kModelPages.first.run;
    final allowed = [
      for (final task in introOf(run).tasks)
        for (final row in task.rows) source(row.source),
    ].join('\n');
    expect(unsourced('cost +0.0123 ±0.0456', allowed), isNotEmpty);
    expect(numbersIn('cost +0.0123 ±0.0456 on 2,400 rows, 0.20.0.'), [
      '+0.0123',
      '0.0456',
      '2,400',
      '0.20.0',
    ]);
  });

  test('a cost gives its verdict', () {
    expect(verdictsOf('+0.0200 ±0.0160'), {CostVerdict.loss});
    expect(verdictsOf('−0.0117 ±0.0098'), {CostVerdict.gain});
    expect(verdictsOf('+0.0100 ±0.0236'), {CostVerdict.noise});
    expect(verdictsOf('0.0000 ±0.0100'), {CostVerdict.same, CostVerdict.noise});
    expect(verdictsOf('−0.0002, intervals up to ±0.0021'), isNull);
    expect(verdictsOf('+0.0150 ±0.0150'), isNull);
  });
}
