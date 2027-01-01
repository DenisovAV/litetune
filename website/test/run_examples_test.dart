// "Run it in your app" on the model pages: every program shown is one that
// ran. test/fixtures/run_examples_ran.json is the record of the runs -- the
// setup and the program of each, as the page prints it, for one model per
// template or more -- so a version, a template or a language that moves
// without a run fails here.
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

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

    test('every program loads what Hugging Face has', () {
      // What huggingface.co/litetune published, from its API (2027-01-01).
      final live =
          jsonDecode(
                File('test/fixtures/published_files.json').readAsStringSync(),
              )
              as Map<String, dynamic>;
      for (final MapEntry(key: (slug, format), value: published)
          in kPublishedFiles.entries) {
        final where = '$slug, ${format.name}';
        final run = bySlug[slug]!;
        final repo = live['litetune/${published.repo}'] as Map<String, dynamic>;
        expect(repo['base_model'], run.hubId, reason: where);
        final files = {
          for (final file in (repo['files'] as List).cast<String>())
            '/path/to/${published.repo}/$file',
        };
        // What the folder needs for the runtime that loads it whole.
        final needed = switch ((format, runInputOf(run))) {
          (ModelFormat.onnx, RunInput.observation) => [
            if (graphsOf(run) == 1) 'model.onnx',
          ],
          (ModelFormat.onnx, RunInput.clip) => [
            'genai_config.json',
            'encoder.onnx',
            'decoder.onnx',
          ],
          (ModelFormat.onnx, _) => ['genai_config.json', 'model.onnx'],
          (ModelFormat.litert, RunInput.clip) => [
            'model.tflite',
            'tokenizer.json',
            'preprocessor_config.json',
          ],
          (ModelFormat.litert, _) => [if (graphsOf(run) == 1) 'model.tflite'],
          (ModelFormat.litertLm, _) => ['model.litertlm'],
        };
        final folder = '/path/to/${published.repo}/${published.folder}';
        final extension = format == ModelFormat.onnx ? '.onnx' : '.tflite';
        for (final name in needed) {
          expect(files, contains('$folder/$name'), reason: where);
        }
        if (graphsOf(run) > 1) {
          expect(
            files.where(
              (f) => f.startsWith('$folder/') && f.endsWith(extension),
            ),
            hasLength(graphsOf(run)),
            reason: where,
          );
        }
        for (final language in kRunLanguages[(format, runInputOf(run))]!) {
          final code = exampleOf(run, format, language).code.code;
          for (final match in RegExp(
            '/path/to/${RegExp.escape(published.repo)}[^"\')]*',
          ).allMatches(code)) {
            expect(
              files.any((f) => f == match[0] || f.startsWith('${match[0]}/')),
              isTrue,
              reason: '$where, ${language.name}: ${match[0]}',
            );
          }
        }
      }
    });

    test('every repository on Hugging Face has its page and its format', () {
      final live =
          jsonDecode(
                File('test/fixtures/published_files.json').readAsStringSync(),
              )
              as Map<String, dynamic>;
      expect(
        {for (final files in kPublishedFiles.values) 'litetune/${files.repo}'},
        {
          for (final MapEntry(key: repo, value: entry) in live.entries)
            if (!kNoRunExample.contains(
              runs
                  .where((r) => r.hubId == (entry as Map)['base_model'])
                  .single
                  .slug,
            ))
              repo,
        },
      );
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

  test(
    "Whisper's Dart finds the samples of a recording, as it is shown",
    () async {
      final code = exampleOf(
        bySlug['whisper-tiny']!,
        ModelFormat.litert,
        RunLanguage.dart,
      ).code.code;
      final from = code.indexOf('  final sizes =');
      final to = code.indexOf('\n', code.indexOf('  final samples ='));
      expect(from, isNonNegative);
      final program = Uri.dataFromString(
        "import 'dart:typed_data';\n"
        "import 'dart:isolate';\n"
        'void main(List<String> _, Object? message) {\n'
        '  final [SendPort port, Uint8List wav] = message! as List;\n'
        '${code.substring(from, to)}\n'
        '  port.send(samples);\n'
        '}\n',
        mimeType: 'application/dart',
        encoding: utf8,
      );
      Future<Object?> samplesOf(List<int> wav) async {
        final port = ReceivePort();
        await Isolate.spawnUri(program, const [], [
          port.sendPort,
          Uint8List.fromList(wav),
        ], onError: port.sendPort);
        final answer = await port.first;
        return answer is Uint8List ? answer.toList() : answer;
      }

      List<int> chunk(String name, List<int> bytes, {int? size}) => [
        ...ascii.encode(name),
        ...(ByteData(4)..setUint32(0, size ?? bytes.length, Endian.little))
            .buffer
            .asUint8List(),
        ...bytes,
        if (bytes.length.isOdd) 0,
      ];
      const samples = [1, 2, 3, 4, 5, 6];
      final head = [
        ...chunk('RIFF', const []),
        ...ascii.encode('WAVE'),
        ...chunk('fmt ', List.filled(16, 0)),
      ];
      for (final (what, wav) in [
        ('plain', [...head, ...chunk('data', samples)]),
        (
          'an odd LIST before, another after',
          [
            ...head,
            ...chunk('LIST', const [9, 9, 9]),
            ...chunk('data', samples),
            ...chunk('LIST', const [8, 8]),
          ],
        ),
        (
          'a pipe, 0xFFFFFFFF',
          [...head, ...chunk('data', samples, size: 0xFFFFFFFF)],
        ),
        ('a pipe, 0', [...head, ...chunk('data', samples, size: 0)]),
        ('cut short', [...head, ...chunk('data', samples, size: 100)]),
      ]) {
        expect(await samplesOf(wav), samples, reason: what);
      }
    },
  );

  group('docs/apps.md', () {
    final apps = docsMarkdown['apps']!;

    test('lists the languages the pages have', () {
      const inputs = {
        'a prompt': RunInput.text,
        'a picture': RunInput.picture,
        'a tool call': RunInput.toolCall,
        'a recording': RunInput.clip,
        'a sentence to a vector': RunInput.sentence,
      };
      const rows = {
        "bge-small-en-v1.5's ONNX graph": [
          (ModelFormat.onnx, RunInput.sentence),
        ],
        "a Whisper's `.tflite`": [(ModelFormat.litert, RunInput.clip)],
        "SmolVLA's and π0.5's `.tflite` and ONNX graphs": [
          (ModelFormat.litert, RunInput.observation),
          (ModelFormat.onnx, RunInput.observation),
        ],
      };
      final table = apps
          .split('| what you ship | languages |\n|---|---|\n')[1]
          .split('\n\n')
          .first;
      final listed = <(ModelFormat, RunInput), List<String>>{};
      for (final line in table.split('\n')) {
        final [_, what, languages, _] = line.split('|');
        final name = what.trim();
        final kinds =
            rows[name] ??
            [
              for (final input in name.split(': ')[1].split(', '))
                (
                  name.startsWith('`.litertlm`')
                      ? ModelFormat.litertLm
                      : ModelFormat.onnx,
                  inputs[input]!,
                ),
            ];
        for (final kind in kinds) {
          expect(listed, isNot(contains(kind)), reason: line);
          listed[kind] = languages.trim().split(', ');
        }
      }
      expect(listed, {
        for (final MapEntry(:key, :value) in kRunLanguages.entries)
          key: [for (final language in value) language.label],
      });
    });

    test('names what the address takes', () {
      final text = apps.replaceAll('\n', ' ');
      final languages = [for (final l in RunLanguage.values) '`${l.name}`'];
      expect(
        text,
        contains(
          '`?lang=` is ${languages.take(languages.length - 1).join(', ')} '
          'or ${languages.last}',
        ),
      );
      expect(
        {
          for (final m in RegExp(
            r'`&format=` is (.*?)\.(?: |$)',
          ).firstMatch(text)![1]!.split(RegExp(', | or ')))
            m,
        },
        {for (final f in ModelFormat.values) '`${RunIt.formatParameter(f)}`'},
      );
    });

    test('shows the pages\' Dart, at the versions they install', () {
      final blocks = [
        for (final m in RegExp(
          r'```dart\n(.*?)\n```',
          dotAll: true,
        ).allMatches(apps))
          m[1],
      ];
      // A card with no published file has the paths of the docs.
      final run = bySlug['gemma-3-1b']!;
      for (final format in [ModelFormat.litertLm, ModelFormat.onnx]) {
        final example = exampleOf(run, format, RunLanguage.dart);
        expect(blocks, contains(example.code.code), reason: format.name);
      }
      final versions = RegExp(r'`(\w+): \^(\d+\.\d+\.\d+)`');
      final named = {for (final m in versions.allMatches(apps)) (m[1]!, m[2]!)};
      for (final package in [
        'litertlm_dart',
        'flutter_edge_ai',
        'flutter_edge_ai_onnx',
      ]) {
        expect(named.where((n) => n.$1 == package), {
          (package, kRunPackages[package]!),
        });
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
