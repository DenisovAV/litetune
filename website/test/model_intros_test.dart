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

/// A number as it is compared: without a plus sign or thousands commas, so
/// `+0.0033` is `0.0033` and `131,072` is `131072`, and a minus kept.
String _bare(String number) =>
    number.replaceFirst('+', '').replaceAll(RegExp(r'(?<=\d),(?=\d{3})'), '');

/// The numbers and digit-carrying names of [text] that [allowed] does not
/// print. A number is matched whole (`24` is not in `2024`); a name as a
/// substring, since names carry suffixes (`Gemma-4-E2B` in `Gemma-4-E2B-it`).
List<String> unsourced(String text, String allowed) {
  final printed = {for (final n in numbersIn(allowed)) _bare(n)};
  return [
    for (final number in numbersIn(text))
      if (!printed.contains(_bare(number))) number,
    for (final name in namesIn(text))
      if (!_generic.contains(name) &&
          !allowed.contains(name) &&
          // banking77 by name, or by the split every banking77 section of the
          // file records (a section that defers to another for its task names
          // the split rather than the dataset).
          !(name == 'banking77' && allowed.contains(_banking77Split)))
        name,
  ];
}

/// Words of a runtime or precision cell that name a device, a backend or a
/// way of quantizing; each must be its row's section's own.
final _cellWords = RegExp(
  r'\b(CPU|GPU|NPU|WebGPU|CUDA|Vulkan|Metal|GPTQ|rounded to nearest|'
  r'int4-tuned|channelwise|weight-only|A16W8|Xeon|Galaxy|Tesla|A100|T4|'
  r'Intel|Apple|NVIDIA|Qualcomm|Linux|Windows|x86-64|phone)\b',
);

/// [text] holds [number] as a whole number, not as part of a longer one.
bool _holdsNumber(String text, String number) =>
    RegExp('(?<![\\d.])${RegExp.escape(number)}(?![\\d])').hasMatch(text);

/// The verdict [cost] gives: resolved where the interval leaves out zero,
/// a loss when the converted model scored lower. `null` where the cost has
/// no single interval to read, or sits on its interval's edge.
Set<CostVerdict>? verdictsOf(String cost) {
  // A percentile interval, as the speech-to-text sections print it:
  // `+0.0757 [+0.0607, +0.0908]`, its two ends not equally far from the cost.
  final b = RegExp(
    r'^([+−]?)(\d+\.\d+) \[([+−]?\d+\.\d+), ([+−]?\d+\.\d+)\]$',
  ).firstMatch(cost.trim());
  if (b != null) {
    double signed(String n) =>
        n.startsWith('−') ? -double.parse(n.substring(1)) : double.parse(n);
    final value = signed('${b.group(1)}${b.group(2)}');
    final low = signed(b.group(3)!), high = signed(b.group(4)!);
    if (value == 0 && low == 0 && high == 0) {
      return {CostVerdict.same, CostVerdict.noise};
    }
    // An end on zero is the section's call either way.
    if (low == 0 || high == 0) return null;
    if (low > 0) return {CostVerdict.loss};
    if (high < 0) return {CostVerdict.gain};
    return {CostVerdict.noise};
  }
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

/// The lines of [anchor]'s section of a file of [lines] whose headings have
/// [ids]: from its heading to the next heading of its level or higher.
List<String> _sourceLines(String anchor, List<String> lines, List<String> ids) {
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
  return [for (final line in lines.sublist(start, end)) _normal(line)];
}

/// A runtime cell's engine and version: `LiteRT-LM 0.21.0, CPU`.
final _engine = RegExp(
  r'^(LiteRT-LM|ONNX Runtime GenAI|ONNX Runtime|ai-edge-litert)(?: (\d+(?:\.\d+)*))?',
);

int _compare(List<int> a, List<int> b) {
  for (var i = 0; i < a.length && i < b.length; i++) {
    if (a[i] != b[i]) return a[i].compareTo(b[i]);
  }
  return a.length.compareTo(b.length);
}

void main() {
  final measurements = _measurements().readAsStringSync();
  final cards = _cards();

  /// The lines of each source, as `MEASUREMENTS.md` writes them, cut once.
  final lines = measurements.split('\n');
  final ids = MeasurementsPage.idsIn(measurements);
  final cut = <String, List<String>>{};
  List<String> sourceLines(String anchor) =>
      cut[anchor] ??= _sourceLines(anchor, lines, ids);

  /// A source as one line: the file wraps a figure and its interval apart.
  String source(String anchor) =>
      sourceLines(anchor).join(' ').replaceAll(RegExp(r'\s+'), ' ');

  /// How the file names each page's checkpoint, lower case: its id, the id
  /// without the variant suffix the file often drops (`gemma-3-270m`,
  /// `Qwen2.5-0.5B`, `Bolt-E2B`), and the card's name.
  List<String> namesOf(MeasuredRun run) {
    final checkpoint = run.hubId.split('/').last.toLowerCase();
    return {
      checkpoint,
      checkpoint.replaceFirst(RegExp(r'-(it|instruct|bf16|hf)$'), ''),
      run.name.toLowerCase(),
    }.toList();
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
        expect(
          text,
          anyOf([
            for (final name in namesOf(run)) contains(name),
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
            // The card's name and id, not its prose: that is the site's.
            run.name,
            run.hubId,
          ].join('\n');
          expect(unsourced(intro.about, allowed), isEmpty);
        });

        test('its quotes were read at the card\'s revision', () {
          final read = (pinned!['revision'] as String).split(' ').first;
          expect(read, run.revision ?? 'main');
        });

        test('says video only where its badge does', () {
          // The name `SmolVLM2-500M-Video` is a name.
          if (run.inputs.contains(ModelInput.video)) return;
          expect(
            intro.about,
            isNot(
              matches(RegExp(r'(?<![-\w])videos?\b', caseSensitive: false)),
            ),
          );
        });

        test('names its licence as the fixture pins it, and links it', () {
          // tool/check_model_cards.py reads the name in the linked text.
          expect(intro.licence.name, pinned!['licence']);
          expect(intro.licence.link, pinned['licence_link']);
          expect(intro.about, isNot(contains('Licence:')));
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

          test('its rows go from the newest runtime to the oldest', () {
            // Within each runtime, a version is never newer than the one
            // above it, and a row naming no version comes after those that
            // do.
            final last = <String, List<int>?>{};
            for (final row in task.rows) {
              final m = _engine.firstMatch(row.runtime);
              if (m == null) continue;
              final version = m.group(2)?.split('.').map(int.parse).toList();
              final engine = m.group(1)!;
              if (last.containsKey(engine)) {
                final above = last[engine];
                expect(
                  above == null
                      ? version == null
                      : version == null || _compare(version, above) <= 0,
                  isTrue,
                  reason: '${row.runtime} under ${above?.join('.')}',
                );
              }
              last[engine] = version;
            }
          });

          test('its sentence names the float models in the rows\' order', () {
            // Each float model once, where its first row is.
            final floats = <String>[];
            for (final row in task.rows) {
              final float = _normal(row.float);
              if (!floats.contains(float)) floats.add(float);
            }
            final text = _normal(task.text);
            final named = [
              for (final float in floats)
                if (_holdsNumber(text, float)) float,
            ];
            final at = [
              for (final float in named)
                RegExp(
                  '(?<![\\d.])${RegExp.escape(float)}(?![\\d])',
                ).firstMatch(text)!.start,
            ];
            final sorted = [...at]..sort();
            expect(at, sorted, reason: 'rows give $named');
          });

          test('its sources name every section its rows link', () {
            // The sentence above a table is about every row in it.
            expect(
              {
                for (final row in task.rows) row.source,
              }.difference(task.sources.toSet()),
              isEmpty,
            );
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
                  for (final word in _cellWords.allMatches(cell)) {
                    expect(text, contains(word.group(0)), reason: cell);
                  }
                }
              });

              test('its cost is a row of this checkpoint, under its float', () {
                // Where the section names several pages' checkpoints, the
                // cost has to sit under the last one named before it, and
                // the float between that name and the cost; where it names
                // only this one, the float within the 20 lines above.
                final lines = sourceLines(row.source);
                final own = namesOf(run);
                String two(int i) => [
                  lines[i],
                  if (i + 1 < lines.length) lines[i + 1],
                ].join(' ').replaceAll(RegExp(r'\s+'), ' ');
                // A link's target is not a mention (`[above](#gemma-4-e2b)`).
                bool names(String line, MeasuredRun page) => namesOf(page).any(
                  line
                      .replaceAll(RegExp(r'\]\([^)]*\)'), ']')
                      .toLowerCase()
                      .contains,
                );
                // A section whose heading names this checkpoint alone is its
                // own, whatever datasets or files named after another model
                // its text mentions (`the EmbeddingGemma 2 beans split`).
                bool others(String line) => kModelPages.any(
                  (other) =>
                      other.run.slug != run.slug &&
                      !namesOf(
                        other.run,
                      ).any((name) => own.any((mine) => mine.contains(name))) &&
                      names(line, other.run),
                );
                final ownHeading =
                    names(lines.first, run) && !others(lines.first);
                final shared = !ownHeading && lines.any(others);
                bool anyName(String line) =>
                    kModelPages.any((p) => names(line, p.run));
                final opener = RegExp(r'^\s*([-*|#]|\d+\.)');

                // The line naming the checkpoint that line [k] is about: a
                // line from [self] to [k] that names one, or else the first
                // line naming one in the nearest paragraph, list item, table
                // row or heading above that names any. A paragraph is about
                // the checkpoint it names first, so a passing mention later
                // in it (`LFM2.5-350M's packaged template`) does not take
                // over the table under it.
                int named(int k, {int? self}) {
                  final from = self ?? k;
                  for (var i = k; i >= from; i--) {
                    if (anyName(lines[i])) return i;
                  }
                  var end = from - 1;
                  for (var i = from - 1; i >= 0; i--) {
                    final opens =
                        i == 0 ||
                        lines[i - 1].trim().isEmpty ||
                        opener.hasMatch(lines[i]);
                    if (!opens) continue;
                    for (var m = i; m <= end; m++) {
                      if (anyName(lines[m])) return m;
                    }
                    end = i - 1;
                  }
                  return -1;
                }

                bool mine(int k) {
                  final i = named(k);
                  return i >= 0 && names(lines[i], run);
                }

                final hits = <String>[];
                for (var j = 0; j < lines.length; j++) {
                  if (!_holdsNumber(two(j), row.cost)) continue;
                  var from = j - 20 < 0 ? 0 : j - 20;
                  if (shared) {
                    final last = j + 1 < lines.length ? j + 1 : j;
                    final at = named(last, self: j);
                    if (at < 0 || !names(lines[at], run)) continue;
                    from = at;
                  }
                  final span = [
                    for (var k = from; k <= j + 1 && k < lines.length; k++)
                      lines[k],
                  ].join(' ');
                  // Or the float stands earlier, under this checkpoint's own
                  // name: a float table above a later table of its costs.
                  final above =
                      shared &&
                      [
                        for (var k = 0; k < from; k++)
                          if (_holdsNumber(lines[k], row.float) && mine(k)) k,
                      ].isNotEmpty;
                  if (_holdsNumber(span, row.float) || above) hits.add(span);
                }
                expect(
                  hits,
                  isNotEmpty,
                  reason:
                      'no ${row.cost} of ${row.source} sits under '
                      '${row.float}${shared ? ' and ${run.hubId}' : ''}',
                );
                if (row.verdict == CostVerdict.same) {
                  // Same score is not same answers: the row has to say no
                  // answer changed.
                  expect(
                    hits.any(_noRowChanged.hasMatch),
                    isTrue,
                    reason: '${row.source} does not say no row changed',
                  );
                }
              });

              test('the verdict is the one its cost gives', () {
                final verdicts = verdictsOf(row.cost);
                if (verdicts != null) {
                  expect(verdicts, contains(row.verdict), reason: row.cost);
                }
                if (row.verdict == CostVerdict.same) {
                  expect(verdicts, isNotNull, reason: row.cost);
                }
                // Where the cost alone gives no verdict, a resolved one is
                // the section's word, not the page's.
                if (verdicts == null &&
                    (row.verdict == CostVerdict.loss ||
                        row.verdict == CostVerdict.gain)) {
                  expect(
                    source(row.source),
                    matches(RegExp(r'(?<!un)resolved', caseSensitive: false)),
                    reason: row.source,
                  );
                }
              });
            });
          }
        });
      }

      test('the headline is a row\'s cost, with an interval', () {
        expect(
          intro.headline,
          anyOf(
            contains('±'),
            matches(RegExp(r'\[[+−]?\d+\.\d+, [+−]?\d+\.\d+\]')),
          ),
        );
        final allowed = [
          for (final task in intro.tasks)
            for (final row in task.rows) source(row.source),
          _normal(card),
        ].join('\n');
        expect(unsourced(intro.headline, allowed), isEmpty);
        final figure = RegExp(
          r'[+−]?\d+\.\d+(?: ±\d+\.\d+)?',
        ).allMatches(intro.headline).map((m) => m.group(0)!).first;
        // The row it names: the same cost, at the precision it says.
        final precision = intro.headline.split(RegExp(r'[ (:]')).first;
        expect(
          [
            for (final task in intro.tasks)
              for (final row in task.rows)
                if (row.precision.startsWith(precision)) row.cost,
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
