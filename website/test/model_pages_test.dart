// A page per card: /models/<slug>, /models/embeddings/<slug>,
// /models/robots/<slug>. Each has a title, a description and a canonical of
// its own, names only the formats litetune converts its model to, and shows
// the section of MEASUREMENTS.md that measured it, cut from the file rather
// than copied.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/measurements/homes.dart';
import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:litetune_website/seo.dart';
import 'package:litetune_website/project.dart';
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

Future<String> _render(Component page) async {
  final response = await renderComponent(page, standalone: true);
  return utf8.decode(response.body);
}

/// The text of [html] with its tags dropped and its entities read back, so a
/// value is compared as a reader sees it.
String _text(String html) => html
    .replaceAll(RegExp(r'<[^>]*>'), '')
    .replaceAll('&lt;', '<')
    .replaceAll('&gt;', '>')
    .replaceAll('&quot;', '"')
    .replaceAll('&#39;', "'")
    .replaceAll('&amp;', '&');

/// The held-out split of the banking77 runs, as the second family's section
/// names it beside `mteb/banking77`.
const _banking77Split = '0c7505b2b6f69ab1';

void main() {
  final root = _root();
  final measurements = File('${root.path}/MEASUREMENTS.md').readAsStringSync();

  setUpAll(Jaspr.initializeApp);

  late final Map<String, String> pages;
  late final Map<ModelsTab, String> tabs;
  setUpAll(() async {
    pages = {
      for (final entry in kModelPages)
        entry.path: await _render(
          ModelPage(
            version: '0.0.0',
            entry: entry,
            heading: modelPageHeading(entry),
            measurements: measurements,
            readme: readmeMarkdown,
          ),
        ),
    };
    tabs = {
      for (final tab in ModelsTab.values)
        tab: await _render(ModelsPage(version: '0.0.0', tab: tab)),
    };
  });

  group('addresses', () {
    test('one page per card, under its tab', () {
      expect(
        kModelPages,
        hasLength(
          LlmModels.measured.length +
              EmbeddingModels.measured.length +
              RobotModels.measured.length +
              SpeechModels.measured.length,
        ),
      );
      for (final entry in kModelPages) {
        expect(entry.path, '${entry.tab.path}/${entry.run.slug}');
      }
      final paths = [for (final entry in kModelPages) entry.path];
      expect(paths.toSet(), hasLength(paths.length));
    });

    test('a slug is lower case, hyphenated, and has no dot', () {
      // jaspr refuses or writes as a file a route whose last segment has a
      // suffix (`MeasuredRun`'s `slug`).
      for (final entry in kModelPages) {
        expect(entry.run.slug, matches(RegExp(r'^[a-z0-9]+(-[a-z0-9]+)*$')));
      }
    });

    test('no language model takes the address of a tab', () {
      final tabSegments = {
        for (final tab in ModelsTab.values) tab.path.split('/').last,
      };
      for (final run in LlmModels.measured) {
        expect(tabSegments, isNot(contains(run.slug)));
      }
    });

    // The owner named the first two addresses; π0.5's follows them, its card's slug under
    // /models/robots.
    test('the robot policies keep their addresses', () {
      expect(
        [
          for (final run in RobotModels.measured)
            MeasuredCards.pagePath(ModelsTab.robots.path, run),
        ],
        [
          '/models/robots/smolvla',
          '/models/robots/gr00t-n1-7',
          '/models/robots/pi05',
        ],
      );
    });

    test('the Whisper cards are on the speech tab', () {
      expect(
        [
          for (final run in SpeechModels.measured)
            MeasuredCards.pagePath(ModelsTab.speech.path, run),
        ],
        [
          '/models/speech/whisper-tiny',
          '/models/speech/whisper-base',
          '/models/speech/whisper-small',
        ],
      );
    });
  });

  group('the cards', () {
    test('each card on /models links its page', () {
      for (final entry in kModelPages) {
        expect(
          tabs[entry.tab],
          contains('class="measured-card-link" href="${entry.path}"'),
          reason: entry.run.name,
        );
      }
    });

    test('the old #measured-<id> anchors still open on their tab', () {
      for (final entry in kModelPages) {
        final id = MeasuredCards.slugFor(entry.run);
        expect(tabs[entry.tab], contains('id="$id"'), reason: entry.run.name);
        // ... and the panel there links the page.
        final panel = tabs[entry.tab]!.substring(
          tabs[entry.tab]!.indexOf('id="$id"'),
        );
        expect(panel, contains('href="${entry.path}"'));
      }
    });

    test('carry no score: the numbers are on the pages', () {
      final score = RegExp(r'\d\.\d{4}|±');
      for (final html in tabs.values) {
        final cards = RegExp(
          r'<article class="measured-card"[^>]*>.*?</article>',
          dotAll: true,
        ).allMatches(html);
        for (final card in cards) {
          expect(card.group(0), isNot(matches(score)));
        }
      }
    });
  });

  group('formats', () {
    // `onnx_convert.SIZES` and `size_of`: the name lower-cased, every run of
    // other characters a hyphen, searched for each size's pattern.
    final source = File(
      '${root.path}/src/litetune/onnx_convert.py',
    ).readAsStringSync();
    final table = source.substring(
      source.indexOf('SIZES: Final'),
      source.indexOf('ACCEPTED: Final'),
    );
    final patterns = [
      for (final m in RegExp(
        r'Size\(\s*"[^"]+",\s*"[^"]+",\s*r"([^"]+)"',
      ).allMatches(table))
        RegExp(m.group(1)!),
    ];

    test('the ONNX path is read from onnx_convert.py', () {
      expect(patterns, hasLength(greaterThanOrEqualTo(16)));
    });

    test('a language model names ONNX where convert onnx takes it', () {
      for (final run in LlmModels.measured) {
        final normalised = run.hubId.toLowerCase().replaceAll(
          RegExp(r'[^a-z0-9]+'),
          '-',
        );
        final takes = patterns.any((p) => p.hasMatch(normalised));
        expect(
          run.formats,
          takes
              ? [ModelFormat.litertLm, ModelFormat.onnx]
              : [ModelFormat.litertLm],
          reason: run.hubId,
        );
      }
    });

    test('EmbeddingGemma 2 is a .litertlm, bge-small-en-v1.5, a robot '
        'policy and a Whisper also ONNX', () {
      // `embedding_models.py`: a GRAFT family converts to a .litertlm only, an
      // EXPORT family (`embedding_encoder.FORMATS`) to a .litertlm and ONNX.
      final source = File(
        '${root.path}/src/litetune/embedding_models.py',
      ).readAsStringSync();
      final kinds = {
        for (final family in RegExp(
          r'= EmbeddingFamily\(([\s\S]*?)\n\)',
        ).allMatches(source))
          RegExp(r'model="([^"]+)",').firstMatch(family.group(1)!)!.group(1)!:
              RegExp(r'convert=(\w+),').firstMatch(family.group(1)!)!.group(1)!,
      };
      for (final run in EmbeddingModels.measured) {
        expect(run.formats, switch (kinds[run.hubId]) {
          'GRAFT' => [ModelFormat.litertLm],
          'EXPORT' => [ModelFormat.litertLm, ModelFormat.onnx],
          final kind => throw StateError('${run.hubId}: convert=$kind'),
        }, reason: run.hubId);
      }
      for (final run in RobotModels.measured) {
        expect(run.formats, [ModelFormat.litert, ModelFormat.onnx]);
      }
      for (final run in SpeechModels.measured) {
        expect(run.formats, [ModelFormat.litertLm, ModelFormat.onnx]);
      }
    });

    test('a Whisper page names its held-out clips and its formats', () {
      for (final entry in kModelPages.where((e) => e.tab == ModelsTab.speech)) {
        final description = modelPageDescription(entry);
        expect(description, contains('485 held-out clips'));
        expect(description, contains('word error rate'));
        expect(description, contains('LiteRT-LM and ONNX'));
        expect(
          modelPageHeading(entry),
          '${entry.run.name} fine-tuned for LiteRT-LM and ONNX: conversion cost',
        );
      }
    });

    test('the title names exactly those formats', () {
      for (final entry in kModelPages) {
        final title = modelPageTitle(entry);
        for (final format in ModelFormat.values) {
          final named = RegExp(
            '(^|[ ,])${RegExp.escape(format.label)}([ ,:]|\$)',
          ).hasMatch(title);
          expect(
            named,
            entry.run.formats.contains(format),
            reason: '$title / ${format.label}',
          );
        }
      }
    });
  });

  group('titles and descriptions', () {
    test('follow the owner\'s shape', () {
      final qwen = kModelPages.singleWhere((e) => e.run.slug == 'qwen3-0-6b');
      expect(
        modelPageTitle(qwen),
        'Qwen3 0.6B fine-tuned for LiteRT-LM and ONNX: conversion cost '
        '— litetune',
      );
    });

    test('the banking77 split is the one the second family names', () {
      final text = _text(
        ModelPage.sections(LlmModels.measured[1], measurements).body,
      );
      expect(LlmModels.measured[1].name, 'Gemma 3 270M');
      expect(text, allOf(contains('banking77'), contains(_banking77Split)));
    });

    test('a description names the task its section measured', () {
      for (final entry in kModelPages.where((e) => e.tab == ModelsTab.llm)) {
        final text = _text(ModelPage.sections(entry.run, measurements).body);
        final description = modelPageDescription(entry);
        if (modelTask(entry.run).contains('Speech Commands')) {
          // Text, pictures and clips: each task on the page, and no count in
          // the description, which three counts would not fit.
          for (final task in ['banking77', 'beans', 'Speech Commands']) {
            expect(text, contains(task), reason: entry.run.name);
          }
          expect(description, isNot(contains('held-out')));
          continue;
        } else if (modelTask(entry.run).contains('bean leaves')) {
          expect(text, contains('beans'), reason: entry.run.name);
        } else if (modelTask(entry.run).contains('banking77')) {
          // By name, or by the split the second family's banking77 run made.
          expect(
            text,
            anyOf(contains('banking77'), contains(_banking77Split)),
            reason: entry.run.name,
          );
        } else {
          expect(text, contains('tool'), reason: entry.run.name);
        }
        final rows = RegExp(
          r'([\d,]+) held-out rows',
        ).firstMatch(description)!.group(1)!;
        expect(text, contains(rows), reason: entry.run.name);
        for (final format in entry.run.formats) {
          expect(description, contains(format.label));
        }
      }
    });

    test('each page has its own, the description within 155', () {
      final titles = [for (final e in kModelPages) modelPageTitle(e)];
      final descriptions = [
        for (final e in kModelPages) modelPageDescription(e),
      ];
      expect(titles.toSet(), hasLength(titles.length));
      expect(descriptions.toSet(), hasLength(descriptions.length));
      for (final d in descriptions) {
        expect(d.length, lessThanOrEqualTo(155), reason: d);
      }
      for (final text in [...titles, ...descriptions]) {
        expect(text, isNot(matches(RegExp(r'\d\.\d{2}|\d+(\.\d+)?\s?%'))));
      }
    });

    test('the page\'s h1 is its title without the site name', () {
      for (final entry in kModelPages) {
        final html = pages[entry.path]!;
        expect(RegExp(r'<h1[\s>]').allMatches(html), hasLength(1));
        expect(
          html,
          contains(
            '>${const HtmlEscape(HtmlEscapeMode.element).convert(modelPageHeading(entry))}</h1>',
          ),
        );
        expect(modelPageTitle(entry), '${modelPageHeading(entry)} — litetune');
      }
    });

    test('the head carries them, with the page as canonical', () async {
      final entry = kModelPages.first;
      final html = await _render(
        Component.fragment(
          seoHead(
            title: modelPageTitle(entry),
            description: modelPageDescription(entry),
            path: entry.path,
          ),
        ),
      );
      expect(
        html,
        contains('rel="canonical" href="$kSiteOrigin${entry.path}"'),
      );
      expect(
        html,
        contains('property="og:url" content="$kSiteOrigin${entry.path}"'),
      );
    });
  });

  group('the numbers', () {
    test('are the section the card links, cut from MEASUREMENTS.md', () {
      final ids = MeasurementsPage.idsIn(measurements);
      for (final entry in kModelPages) {
        final section = ModelPage.sections(entry.run, measurements);
        expect(ids, containsAll(section.ids));
        // Gemma 4 E4B's only section is Bolt's, which its page names as the
        // source of its rows and does not show (`homes.dart`).
        final shown = !kSourcePageOverrides.containsKey(entry.run.slug);
        expect(
          pages[entry.path],
          shown
              ? contains('id="${entry.run.anchor}"')
              : isNot(contains('id="${entry.run.anchor}"')),
          reason: entry.run.name,
        );
        // An interval is what the page is for: `±0.0123`, or a percentile
        // interval's two ends, `[−0.0046, +0.0140]`, as the speech-to-text
        // section prints them.
        expect(
          _text(section.body),
          anyOf(
            contains('±'),
            matches(RegExp(r'\[[+−]\d+\.\d+, [+−]\d+\.\d+\]')),
          ),
          reason: entry.run.name,
        );
      }
    });

    test('read on the page exactly as on /measurements', () async {
      final whole = _text(MeasurementsPage.renderBody(measurements));
      for (final entry in kModelPages) {
        final text = _text(ModelPage.sections(entry.run, measurements).body);
        for (final value in RegExp(
          r'[+-]?\d+\.\d+ ±\d+\.\d+',
        ).allMatches(text)) {
          expect(whole, contains(value.group(0)), reason: entry.run.name);
        }
      }
    });

    test('name their checkpoint', () {
      for (final entry in kModelPages) {
        final text = _text(
          ModelPage.sections(entry.run, measurements).body,
        ).toLowerCase();
        final name = entry.run.hubId.split('/').last.toLowerCase();
        expect(
          text,
          anyOf(contains(name), contains(entry.run.name.toLowerCase())),
          reason: entry.run.name,
        );
      }
    });

    test('point at no section the page does not show', () {
      // A cut section reads on its own: a sentence naming another section
      // links it by name, not by where it sits in MEASUREMENTS.md.
      final positional = RegExp(
        r'(section|sections|subsection) above|previous section|'
        r'Everything above|Every section above',
        caseSensitive: false,
      );
      for (final entry in kModelPages) {
        final section = ModelPage.sections(entry.run, measurements);
        final text = _text(section.body);
        expect(text, isNot(matches(positional)), reason: entry.run.name);
        for (final m in RegExp(
          r'<a href="/measurements#([^"]+)">(above|below)</a>',
        ).allMatches(section.body)) {
          expect(section.ids, contains(m.group(1)), reason: entry.run.name);
        }
      }
    });

    test('are introduced by what the card says was measured', () {
      for (final entry in kModelPages) {
        final how = ModelPage.measuredHow(entry.run);
        expect(how, isNot(contains('the same')));
        expect(pages[entry.path], contains('checkpoint ($how)'));
      }
    });

    test('the intro and the measured tables show code as code', () {
      for (final entry in kModelPages) {
        final html = pages[entry.path]!;
        final what = RegExp(
          r'<p class="model-page-what">(.*?)</p>',
          dotAll: true,
        ).firstMatch(html)!.group(1)!;
        expect(what, isNot(contains('`')), reason: entry.run.slug);
        final measured = RegExp(
          r'<div class="model-page-measured">(.*?)</div>\s*<p class="model-page-source"',
          dotAll: true,
        ).firstMatch(html);
        expect(measured, isNotNull, reason: entry.run.slug);
        expect(
          measured!.group(1),
          isNot(contains('`')),
          reason: entry.run.slug,
        );
      }
      expect(
        pages['/models/gemma-3-270m'],
        contains('<code>dynamic_wi8_afp32</code>'),
      );
    });

    test('link where each section is read, never /measurements, and leave '
        'no bare #fragment', () {
      for (final entry in kModelPages) {
        final html = pages[entry.path]!;
        expect(html, isNot(contains('href="/measurements')));
        expect(html, isNot(contains('href="#')));
      }
    });
  });
}
