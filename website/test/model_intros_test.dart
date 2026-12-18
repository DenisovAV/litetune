// Each model page's intro: its numbers are its sources' own, each source is
// about the card's checkpoint, and the paragraph is not the section it sits
// above.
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

/// Every number in [text] as written, sign included: `+0.0050`, `−0.0017`,
/// `2,400`, `0.20.0`. A digit run inside a word (`banking77`, `Qwen3`,
/// `SM8750`, `E2B`) is part of a name, not a number, and is left to the
/// name check below.
Iterable<String> numbersIn(String text) => RegExp(
  r'(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)*(?![\w])',
).allMatches(text).map((m) => m.group(0)!.replaceFirst(RegExp(r'[.,]$'), ''));

/// Every word carrying a digit, `SM8750`, `M5`, `x86-64`, `fp32`: a name the
/// intro may only use where a source or the card uses it.
Iterable<String> namesIn(String text) => RegExp(
  r'[A-Za-z_][\w.\-]*\d[\w.\-]*|\d+[A-Za-z][\w.\-]*',
).allMatches(text).map((m) => m.group(0)!.replaceFirst(RegExp(r'[.,\-]$'), ''));

/// Words with a digit that name a number format or a machine class, not a
/// claim: any intro may use them.
const _generic = {'int8', 'int4', 'fp32', 'fp16', 'float32', 'float16'};

/// The held-out split of the banking77 runs.
const _banking77Split = '0c7505b2b6f69ab1';

String _family(MeasuredRun run) => run.name.split(' ').first.toLowerCase();

bool _onlyOfItsFamily(MeasuredRun run) =>
    kModelPages.where((e) => _family(e.run) == _family(run)).length == 1;

void main() {
  final measurements = _measurements().readAsStringSync();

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
    // Bold sits between a figure and its interval (`**−0.0117** ±0.0098`).
    return lines.sublist(start, end).join('\n').replaceAll('**', '');
  }

  test('every model page has an intro, and no intro lacks a page', () {
    expect(kModelIntros.keys.toSet(), {
      for (final entry in kModelPages) entry.run.slug,
    });
  });

  for (final entry in kModelPages) {
    final run = entry.run;
    group(run.slug, () {
      final intro = introOf(run);
      final sources = [for (final anchor in intro.sources) source(anchor)];
      final card = '${run.name} ${run.hubId} ${run.revision ?? ''} ${run.what}';

      test('its sources are about this checkpoint', () {
        expect(intro.sources, isNotEmpty);
        // The checkpoint's name, or that name without the variant suffix the
        // file often drops (`gemma-3-270m`, `Qwen2.5-0.5B`, `Bolt-E2B`).
        final checkpoint = run.hubId.split('/').last.toLowerCase();
        final short = checkpoint.replaceFirst(
          RegExp(r'-(it|instruct|bf16)$'),
          '',
        );
        for (final (i, text) in sources.indexed) {
          expect(
            text.toLowerCase(),
            anyOf([
              contains(checkpoint),
              contains(short),
              contains(run.name.toLowerCase()),
              // A family with one card in it is named by the family alone
              // (`FunctionGemma`), which can mean only that checkpoint.
              if (_onlyOfItsFamily(run)) contains(_family(run)),
            ]),
            reason: '${intro.sources[i]} does not name ${run.hubId}',
          );
        }
      });

      test('every number is one its sources or its card print', () {
        // A minus is a minus: the file writes some as `-`, some as `−`, and
        // an intro shows them all as `−`.
        final allowed = [
          ...sources,
          card,
        ].join('\n').replaceAll(RegExp(r'(?<![\w.])-(?=\d)'), '−');
        for (final text in [intro.text, intro.headline]) {
          for (final number in numbersIn(text)) {
            expect(
              allowed.contains(number),
              isTrue,
              reason: '"$number" occurs in no source of ${run.slug}',
            );
          }
          for (final name in namesIn(text)) {
            if (_generic.contains(name)) continue;
            // banking77 by name, or by the split every banking77 section of
            // the file records (a section that defers to another for its task
            // names the split rather than the dataset).
            if (name == 'banking77' && allowed.contains(_banking77Split)) {
              continue;
            }
            expect(
              allowed.contains(name),
              isTrue,
              reason: '"$name" occurs in no source of ${run.slug}',
            );
          }
        }
      });

      test(
        'the headline is a cost with an interval, and the intro says it',
        () {
          expect(intro.headline, contains('±'));
          for (final number in numbersIn(intro.headline)) {
            expect(intro.text, contains(number), reason: intro.headline);
          }
          final figure = RegExp(
            r'[+−-]?\d+\.\d+ ±\d+\.\d+$',
          ).firstMatch(intro.headline)?.group(0);
          if (figure != null) {
            expect(sources.join('\n'), contains(figure));
            expect(intro.text, contains(figure));
          }
        },
      );

      test('three to five sentences, none of them the section\'s', () {
        final sentences = intro.text
            .split(RegExp(r'(?<=[.;:!?])\s+(?=[A-Z`])'))
            .where((s) => s.trim().isNotEmpty)
            .toList();
        // A sentence here may open with `litetune` or `int8`, lower case.
        final full = intro.text.split(RegExp(r'(?<=\.)\s+(?=[A-Za-z`])'));
        expect(full.length, inInclusiveRange(3, 5), reason: '$full');
        final section = sources.first.replaceAll(RegExp(r'\s+'), ' ');
        for (final sentence in sentences) {
          final words = sentence.trim().split(' ');
          // No run of twelve words is copied from the section.
          for (var i = 0; i + 12 <= words.length; i++) {
            final run = words.sublist(i, i + 12).join(' ');
            expect(section.contains(run), isFalse, reason: run);
          }
        }
      });
    });
  }

  test('an invented number fails', () {
    final run = kModelPages.first.run;
    final allowed = [
      for (final anchor in introOf(run).sources) source(anchor),
    ].join('\n');
    expect(allowed.contains('+0.0123 ±0.0456'), isFalse);
    expect(numbersIn('cost +0.0123 ±0.0456 on 2,400 rows, 0.20.0.'), [
      '+0.0123',
      '0.0456',
      '2,400',
      '0.20.0',
    ]);
  });
}
