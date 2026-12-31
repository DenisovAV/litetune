// "Run it in your app" on the model pages: every program shown is one that
// ran. test/fixtures/run_examples_ran.json is the record of the runs -- the
// setup and the program of each, as the page prints it, for one model per
// template or more -- so a version, a template or a language that moves
// without a run fails here.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/capabilities.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/models/run_examples.dart';
import 'package:litetune_website/models/run_it.dart';
import 'package:litetune_website/project.dart';
import 'package:litetune_website/seo.dart';
import 'package:test/test.dart';

String _text(String html) => html
    .replaceAll(RegExp(r'<[^>]*>'), '')
    .replaceAll('&lt;', '<')
    .replaceAll('&gt;', '>')
    .replaceAll('&quot;', '"')
    .replaceAll('&#39;', "'")
    .replaceAll('&amp;', '&');

void main() {
  final ran =
      (jsonDecode(
                File('test/fixtures/run_examples_ran.json').readAsStringSync(),
              )
              as List)
          .cast<Map<String, dynamic>>();
  final runs = [for (final entry in kModelPages) entry.run];
  final bySlug = {for (final run in runs) run.slug: run};

  setUpAll(Jaspr.initializeApp);

  group('what ran', () {
    test('each recorded run is what the page prints', () {
      for (final run in ran) {
        final where = '${run['slug']}, ${run['format']}, ${run['language']}';
        final example = exampleOf(
          bySlug[run['slug']]!,
          ModelFormat.values.byName(run['format'] as String),
          RunLanguage.values.byName(run['language'] as String),
        );
        expect(example.install.code, run['install'], reason: where);
        expect(example.code.code, run['code'], reason: where);
      }
    });

    test('a language has a tab exactly where a program of it ran', () {
      expect(
        {
          for (final MapEntry(key: (format, input), value: languages)
              in kRunLanguages.entries)
            for (final language in languages)
              '${format.name} ${input.name} ${language.name}',
        },
        {
          for (final run in ran)
            '${run['format']} ${runInputOf(bySlug[run['slug']]!).name} '
                '${run['language']}',
        },
      );
    });
  });

  group('the values', () {
    test('every package an example installs is at its version', () {
      final version = RegExp(r'\d+\.\d+\.\d+');
      // What stands between a package's name and its version.
      final between = RegExp(
        r'^(==|@|:|: \^|-|-osx-arm64-|/releases/(download|tag)/v|\.git", exact: ")$',
      );
      for (final run in runs) {
        for (final format in runFormatsOf(run)) {
          for (final example in format.examples) {
            final where = '${run.slug}, ${format.label}, ${example.language}';
            var versions = 0;
            for (final line in example.install.code.split('\n')) {
              for (final match in version.allMatches(line)) {
                versions++;
                final before = line.substring(0, match.start);
                final named = [
                  for (final MapEntry(key: name, value: at)
                      in kRunPackages.entries)
                    if (before.lastIndexOf(name) case final start
                        when start >= 0 &&
                            between.hasMatch(
                              before.substring(start + name.length),
                            ))
                      (name, at),
                ];
                expect(named, isNotEmpty, reason: '$where: $line');
                for (final (name, at) in named) {
                  expect(match[0], at, reason: '$where: $name');
                }
              }
            }
            expect(versions, greaterThan(0), reason: '$where: no version');
          }
        }
      }
    });

    test('the file is the published one, or the one convert wrote', () {
      for (final run in runs) {
        for (final format in runFormatsOf(run)) {
          final files = kPublishedFiles[(run.slug, format.format)];
          final path = modelPathOf(run, format.format);
          final where = '${run.slug}, ${format.label}';
          if (files != null) {
            expect(path, contains('/${files.repo}/${files.folder}'));
            expect(format.get, contains('litetune/${files.repo} '));
            expect(format.get, contains('"${files.folder}/*"'));
            // `cpu-int4` for a GenAI folder, a precision for the others.
            expect(
              files.folder,
              matches(
                files.repo.endsWith('-onnx-genai')
                    ? RegExp(r'^cpu-(fp32|fp16|int8|int4)$')
                    : RegExp(r'^(fp32|fp16|int8|int4)$'),
              ),
              reason: where,
            );
            expect(
              files.repo,
              endsWith(switch ((format.format, runInputOf(run))) {
                (ModelFormat.litert, RunInput.observation) => '-litert',
                (ModelFormat.onnx, RunInput.observation) => '-onnx',
                (ModelFormat.onnx, _) => '-onnx-genai',
                _ => '-litert-lm',
              }),
              reason: where,
            );
          } else {
            expect(format.get, isNull, reason: where);
          }
          final file = path.split('/').last;
          if (format.format == ModelFormat.litertLm) {
            expect(file, 'model.litertlm', reason: where);
          }
          for (final example in format.examples) {
            final shown = example.language == RunLanguage.typescript
                ? "'/$file'"
                : path.substring(0, path.lastIndexOf('/'));
            expect(example.code.code, contains(shown), reason: where);
            if (example.language == RunLanguage.typescript) {
              expect(example.install.code, contains(file), reason: where);
            }
          }
        }
      }
    });

    test('every published repository belongs to a card and its format', () {
      for (final (slug, format) in kPublishedFiles.keys) {
        expect(exampleFormatsOf(bySlug[slug]!), contains(format), reason: slug);
      }
    });

    test('a photo goes to exactly the models README.md says take one', () {
      final matrix = readmeMatrix(readmeMarkdown);
      for (final MapEntry(key: slug, value: row) in kReadmeRowOf.entries) {
        final cell = matrix[row]!['images']!;
        expect(
          kPictureSlugs.contains(slug),
          !RegExp(r'^(no|refused)\b').hasMatch(cell.trim()),
          reason: '$slug: images = $cell',
        );
      }
    });
  });

  group('the section', () {
    late final Map<String, String> pages;
    setUpAll(() async {
      final root = File('../MEASUREMENTS.md').existsSync() ? '..' : '.';
      final measurements = File('$root/MEASUREMENTS.md').readAsStringSync();
      pages = {
        for (final entry in kModelPages)
          entry.run.slug: utf8.decode(
            (await renderComponent(
              ModelPage(
                version: '0.0.0',
                entry: entry,
                heading: modelPageHeading(entry),
                measurements: measurements,
                readme: readmeMarkdown,
              ),
              standalone: true,
            )).body,
          ),
      };
    });

    test('is on every page with an example, and in its contents', () {
      for (final entry in kModelPages) {
        final slug = entry.run.slug;
        final has = !kNoRunExample.contains(slug);
        final html = pages[slug]!;
        expect(html.contains('id="run-it"'), has, reason: slug);
        expect(html.contains('href="${entry.path}#run-it"'), has, reason: slug);
        expect(html.contains('src="/run-tabs.js"'), has, reason: slug);
        expect(runFormatsOf(entry.run).isNotEmpty, has, reason: slug);
      }
      expect(ModelPage.ownIds, contains('run-it'));
    });

    test('prints every program whole, with nothing hidden', () {
      for (final run in runs) {
        final html = pages[run.slug]!;
        final text = _text(html);
        final shown = runFormatsOf(run);
        expect(
          [
            for (final m in RegExp(
              r'class="run-format" data-tab="(\w+)"',
            ).allMatches(html))
              m[1],
          ],
          [for (final f in shown) RunIt.formatParameter(f.format)],
          reason: run.slug,
        );
        expect(
          [
            for (final m in RegExp(
              r'class="run-language" data-tab="(\w+)" data-label="([^"]+)"',
            ).allMatches(html))
              '${m[1]} ${m[2]}',
          ],
          [
            for (final f in shown)
              for (final e in f.examples)
                '${e.language.name} ${e.language.label}',
          ],
          reason: run.slug,
        );
        for (final format in shown) {
          for (final example in format.examples) {
            expect(text, contains(example.install.code), reason: run.slug);
            expect(text, contains(example.code.code), reason: run.slug);
          }
        }
        if (shown.isEmpty) continue;
        final section = html.substring(
          html.indexOf('id="run-it"'),
          html.indexOf('id="measured"'),
        );
        expect(
          section,
          isNot(contains(RegExp(r'<[^>]*\shidden\b'))),
          reason: run.slug,
        );
        expect(section, isNot(contains('JavaScript')), reason: run.slug);
      }
    });
  });
}
