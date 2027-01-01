// What search engines and language models read: the social card, the titles
// and descriptions, the headings, the JSON-LD and `/llms.txt`.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:jaspr/server.dart';
import 'package:litetune_website/changelog/changelog_page.dart';
import 'package:litetune_website/docs/docs_index.dart';
import 'package:litetune_website/docs/docs_page.dart';
import 'package:litetune_website/landing/landing_page.dart';
import 'package:litetune_website/landing/sections/formats.dart';
import 'package:litetune_website/landing/sections/quick_start.dart';
import 'package:litetune_website/landing/sections/what_it_does.dart';
import 'package:litetune_website/landing/sections/where_to_run.dart';
import 'package:litetune_website/llms_txt.dart';
import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/not_found/not_found_page.dart';
import 'package:litetune_website/project.dart';
import 'package:litetune_website/seo.dart';
import 'package:test/test.dart';

Directory _root() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    if (File('${candidate.path}/README.md').existsSync()) return candidate;
  }
  throw StateError('cannot find README.md from ${Directory.current.path}');
}

/// The `<tag` openings in [html], `<h1` matching `<h1>` and `<h1 class=...>`
/// but not `<h10`.
int _count(String html, String tag) =>
    RegExp('<$tag[\\s>]').allMatches(html).length;

Future<String> _render(Component page) async {
  final response = await renderComponent(page, standalone: true);
  return utf8.decode(response.body);
}

/// Every pre-rendered route, as `main.server.dart` registers them.
final _routes = {
  '/',
  ModelsTab.llm.path,
  ModelsTab.embeddings.path,
  ModelsTab.robots.path,
  ModelsTab.speech.path,
  for (final entry in kModelPages) entry.path,
  '/changelog',
  '/measurements',
  '/docs',
  Quickstart.path,
  for (final entry in kDocs) entry.path,
  kLlmsTxtPath,
  kLlmsFullTxtPath,
  '/404.html',
};

/// The routes `sitemap.xml` lists: every page but the two text files and the
/// not-found page, which keep themselves out of it.
final _sitemapRoutes = _routes.difference({
  kLlmsTxtPath,
  kLlmsFullTxtPath,
  '/404.html',
});

/// The model pages, which `test/model_pages_test.dart` checks in full.
final _modelPaths = {for (final entry in kModelPages) entry.path};

/// Every page's (title, description), as `main.server.dart` pairs them.
final _pages = {
  for (final entry in kModelPages)
    entry.path: (modelPageTitle(entry), modelPageDescription(entry)),
  '/': (kLandingTitle, kLandingDescription),
  ModelsTab.llm.path: (kModelsTitle, kModelsDescription),
  ModelsTab.embeddings.path: (kEmbeddingsTitle, kEmbeddingsDescription),
  ModelsTab.robots.path: (kRobotsTitle, kRobotsDescription),
  ModelsTab.speech.path: (kSpeechTitle, kSpeechDescription),
  '/changelog': (kChangelogTitle, kChangelogDescription),
  '/measurements': (kMeasurementsTitle, kMeasurementsDescription),
  '/docs': (kDocsOverviewTitle, kDocsOverviewDescription),
  Quickstart.path: (kQuickstartTitle, kQuickstartDescription),
  for (final entry in kDocs)
    entry.path: (kDocsTitles[entry.name]!, kDocsDescriptions[entry.name]!),
};

void main() {
  final root = _root();
  final readme = File('${root.path}/README.md').readAsStringSync();
  final measurements = File('${root.path}/MEASUREMENTS.md').readAsStringSync();
  final changelog = File('${root.path}/CHANGELOG.md').readAsStringSync();

  setUpAll(Jaspr.initializeApp);

  group('the social card', () {
    // `test` runs from website/, which is where `web/` is.
    final file = File('web$kOgImagePath');

    test('is a PNG of the size the head declares', () {
      expect(file.existsSync(), isTrue, reason: '${file.path} is missing');
      final bytes = file.readAsBytesSync();
      expect(bytes.sublist(0, 8), [
        0x89,
        0x50,
        0x4E,
        0x47,
        0x0D,
        0x0A,
        0x1A,
        0x0A,
      ], reason: 'not a PNG signature');
      // IHDR is the first chunk: width and height are big-endian at 16 and 20.
      final header = ByteData.sublistView(bytes, 16, 24);
      expect(header.getUint32(0), kOgImageWidth);
      expect(header.getUint32(4), kOgImageHeight);
      expect((kOgImageWidth, kOgImageHeight), (1200, 630));
    });

    test('is named in the head with its size and alt text', () async {
      final html = await _render(
        Component.fragment(seoHead(title: 't', description: 'd')),
      );
      expect(html, contains('content="$kSiteOrigin$kOgImagePath"'));
      for (final property in [
        'og:image:width" content="1200"',
        'og:image:height" content="630"',
        'og:image:alt"',
        'twitter:image:alt"',
      ]) {
        expect(html, contains(property));
      }
    });
  });

  group('titles and descriptions', () {
    test('the landing page names what people search for', () {
      for (final word in ['Fine-tune', 'small language models', 'on-device']) {
        expect(kLandingTitle, contains(word));
      }
      // The keyword first: nobody searches the name yet.
      expect(kLandingTitle, startsWith('Fine-tune'));
      // What it does to which models, and every runtime `convert` writes for.
      for (final word in [
        'Fine-tune',
        'small language models',
        'robot policies',
        'LiteRT-LM',
        'ONNX Runtime GenAI',
        'LiteRT,',
        'against the original',
      ]) {
        expect(kLandingDescription, contains(word));
      }
      // `tune` defaults to a full fine-tune; LoRA is never the only method.
      expect(kLandingDescription, isNot(contains('with LoRA')));
    });

    // `Document.meta` writes the description; these two are the previews'.
    test('a page states its description in both preview tags', () async {
      final html = await _render(
        Component.fragment(
          seoHead(title: kLandingTitle, description: kLandingDescription),
        ),
      );
      for (final tag in [
        'property="og:description"',
        'name="twitter:description"',
      ]) {
        expect(html, contains('$tag content="$kLandingDescription"'));
      }
    });

    // What a results page shows before it cuts: about 60 characters of a
    // title and about 155 of a description. Over that, the end is lost. A
    // model page's title takes the owner's longer shape (`modelPageTitle`),
    // its description the same limit (`model_pages_test.dart`).
    for (final MapEntry(key: path, value: (title, description))
        in _pages.entries) {
      if (_modelPaths.contains(path)) continue;
      test('$path fits a results page', () {
        expect(title.length, lessThanOrEqualTo(60), reason: title);
        expect(description.length, lessThanOrEqualTo(155), reason: description);
      });
    }

    test('no two pages share a title or a description', () {
      final titles = [for (final (t, _) in _pages.values) t];
      final descriptions = [for (final (_, d) in _pages.values) d];
      expect(titles.toSet(), hasLength(titles.length));
      expect(descriptions.toSet(), hasLength(descriptions.length));
      expect(_pages.keys.toSet(), _sitemapRoutes);
    });

    test('no title or description carries a score', () {
      // Numbers live on /measurements alone; a version or a size in a model
      // name ("Gemma 3", "Granite 4.1") is not a score.
      for (final (title, description) in _pages.values) {
        for (final text in [title, description]) {
          expect(text, isNot(matches(RegExp(r'\d\.\d{2}|\d+(\.\d+)?\s?%'))));
        }
      }
    });

    test('the models pages name every family on their cards', () {
      for (final run in LlmModels.measured) {
        expect(kModelsDescription, contains(run.name.split(' ').first));
      }
      for (final run in EmbeddingModels.measured) {
        expect(kEmbeddingsDescription, contains(run.name));
      }
      expect(kModelsDescription, contains('Gemma 3 and 4,'));
      expect(kModelsDescription, isNot(contains('270M')));
    });
  });

  group('headings', () {
    test('the landing page has one h1 and its sections are h2s', () async {
      final html = await _render(const LandingPage(version: '0.0.0'));
      expect(_count(html, 'h1'), 1);
      expect(_count(html, 'h2'), greaterThanOrEqualTo(6));
      expect(_count(html, 'div class="label"'), 0);
      for (final heading in [
        'Supported runtimes',
        'Why it exists',
        Formats.heading,
        'Where to run it',
        WhatItDoes.heading,
        QuickStart.heading,
      ]) {
        expect(html, contains('<h2 class="label">$heading</h2>'));
      }
    });

    for (final tab in ModelsTab.values) {
      test('${tab.path} has one h1 and an h2', () async {
        final html = await _render(ModelsPage(version: '0.0.0', tab: tab));
        expect(_count(html, 'h1'), 1);
        expect(html, contains('>${tab.heading}</h1>'));
        expect(_count(html, 'h2'), greaterThanOrEqualTo(1));
      });
    }

    test('no two pages share an h1', () async {
      final pages = [
        const LandingPage(version: '0.0.0'),
        for (final tab in ModelsTab.values)
          ModelsPage(version: '0.0.0', tab: tab),
        ChangelogPage(version: '0.0.0', markdown: changelog),
        MeasurementsPage(version: '0.0.0', markdown: measurements),
        for (final entry in kDocs)
          DocsPage(
            version: '0.0.0',
            entry: entry,
            markdown: docsMarkdown[entry.name]!,
            titles: docsTitles,
            measurements: measurementsMarkdown,
          ),
        DocsPage.quickstart(
          version: '0.0.0',
          readme: readme,
          titles: docsTitles,
          measurements: measurementsMarkdown,
        ),
        for (final entry in kModelPages)
          ModelPage(
            version: '0.0.0',
            entry: entry,
            heading: modelPageHeading(entry),
            measurements: measurements,
            readme: readmeMarkdown,
          ),
        const NotFoundPage(version: '0.0.0'),
      ];
      final h1s = [
        for (final page in pages)
          RegExp(
            r'<h1[^>]*>(.*?)</h1>',
            dotAll: true,
          ).firstMatch(await _render(page))!.group(1)!,
      ];
      expect(h1s.toSet(), hasLength(pages.length), reason: '$h1s');
    });

    test('/changelog and /measurements have one h1 each', () async {
      final pages = [
        ChangelogPage(version: '0.0.0', markdown: changelog),
        MeasurementsPage(version: '0.0.0', markdown: measurements),
      ];
      for (final page in pages) {
        expect(_count(await _render(page), 'h1'), 1);
      }
    });
  });

  group('the quick start', () {
    test('quotes the README rather than paraphrasing it', () {
      final lines = readme.split('\n');
      for (final line in QuickStart.commands) {
        if (line.isEmpty) continue;
        if (line.startsWith('#')) {
          expect(
            lines.any((l) => l.startsWith(line)),
            isTrue,
            reason: 'no README line begins "$line"',
          );
        } else {
          expect(lines, contains(line), reason: 'not a README line: "$line"');
        }
      }
    });

    test('runs prepare, tune, convert and verify in that order', () {
      final order = [
        for (final line in QuickStart.commands)
          if (line.startsWith('litetune ')) line.split(' ')[1],
      ];
      expect(order, ['prepare', 'tune', 'convert', 'verify']);
    });

    test('links a README section that exists', () {
      final anchor = QuickStart.readmeUrl.split('#').last;
      expect(readme, contains('\n## From your data to a shippable bundle\n'));
      expect(anchor, 'from-your-data-to-a-shippable-bundle');
    });

    test('links the bundle step on a docs page that renders its id', () {
      final [path, fragment] = QuickStart.bundleStepPath.split('#');
      final entry = kDocs.singleWhere((entry) => entry.path == path);
      final ids = DocsPage.render(
        entry,
        docsMarkdown[entry.name]!,
        measurementsMarkdown,
      ).ids;
      expect(ids, contains(fragment));
    });
  });

  group('JSON-LD', () {
    test(
      'describes the application with the one summary on every page',
      () async {
        final html = await _render(
          Component.fragment(seoHead(title: 't', description: 'page')),
        );
        final body = RegExp(
          r'<script type="application/ld\+json">(.*?)</script>',
          dotAll: true,
        ).firstMatch(html)!.group(1)!;
        expect((jsonDecode(body) as Map)['description'], kSummary);
        expect(html, contains('name="twitter:description" content="page"'));
        expect(html, contains('property="og:description" content="page"'));
      },
    );

    test('names the version, the source and the package', () {
      final json = applicationJsonLd(description: 'd', version: '1.2.3');
      expect(json['@type'], ['SoftwareApplication', 'SoftwareSourceCode']);
      expect(json['softwareVersion'], '1.2.3');
      expect(json['codeRepository'], 'https://github.com/DenisovAV/litetune');
      expect(json['downloadUrl'], 'https://pypi.org/project/litetune/');
      expect(json['sameAs'], [kRepositoryUrl, kPypiUrl]);
      expect(json['programmingLanguage'], 'Python');
      expect(json['name'], 'litetune');
      expect(json['applicationCategory'], 'DeveloperApplication');
      expect(json['operatingSystem'], 'Linux, macOS, Windows');
      // schema.org's `license` is a URL or a CreativeWork, not a bare SPDX id.
      expect(json['license'], 'https://spdx.org/licenses/Apache-2.0.html');
      expect(json['keywords'], allOf(contains('LoRA'), contains('LiteRT-LM')));
      expect(
        applicationJsonLd(description: 'd').containsKey('softwareVersion'),
        isFalse,
      );
    });

    test('is in the head, with the version passed', () async {
      final html = await _render(
        Component.fragment(
          seoHead(title: 't', description: 'd', version: '1.2.3'),
        ),
      );
      final body = RegExp(
        r'<script type="application/ld\+json">(.*?)</script>',
        dotAll: true,
      ).firstMatch(html)!.group(1)!;
      expect((jsonDecode(body) as Map)['softwareVersion'], '1.2.3');
    });
  });

  test('flutter_edge_ai is linked where it lives, not through a redirect', () {
    expect(WhereToRun.flutterEdgeAiUrl, 'https://flutteredge.ai');
  });

  group('/llms.txt', () {
    final text = llmsTxt(version: '1.2.3', docsTitles: docsTitles);

    test('opens with one H1 and a one-line summary', () {
      final lines = text.split('\n');
      expect(lines[0], '# litetune');
      expect(lines[1], '');
      expect(lines[2], '> $kSummary');
      // The sentence answer engines lift: "X is a Y that Z".
      expect(
        kSummary,
        startsWith('litetune is an open-source command-line tool that'),
      );
      // Outside the fenced blocks, where `#` is a shell comment.
      var fenced = false;
      final headings = <String>[];
      for (final line in lines) {
        if (line.startsWith('```')) {
          fenced = !fenced;
        } else if (!fenced && line.startsWith('# ')) {
          headings.add(line);
        }
      }
      expect(headings, ['# litetune']);
    });

    test('lists every measured model and the version', () {
      expect(text, contains('Version 1.2.3'));
      expect(text, contains('`convert onnx` writes ${Formats.onnx}'));
      for (final run in [...LlmModels.measured, ...EmbeddingModels.measured]) {
        expect(text, contains('`${run.hubId}`'));
      }
    });

    test('links only pages the build renders and known addresses', () {
      final links = RegExp(
        r'\]\(([^)]+)\)',
      ).allMatches(text).map((m) => m.group(1)!).toList();
      expect(links, isNotEmpty);
      for (final link in links) {
        if (link.startsWith(kSiteOrigin)) {
          final path = link.substring(kSiteOrigin.length);
          expect(_routes, contains(path), reason: '$link is not a route');
        } else {
          expect(
            [
              kReadmeUrl,
              kRepositoryUrl,
              kPypiUrl,
              for (final place in WhereToRun.all)
                for (final (_, href) in place.links) href,
            ],
            contains(link),
            reason: '$link is not a known address',
          );
        }
      }
      for (final page in [
        '/measurements',
        ModelsTab.llm.path,
        '/changelog',
        for (final entry in kDocs) entry.path,
        kLlmsFullTxtPath,
      ]) {
        expect(links, contains('$kSiteOrigin$page'));
      }
      expect(links, contains(kReadmeUrl));
    });

    test('lists every place to run it, grouped as the cards are', () {
      expect(text, contains('## Where to run it'));
      var at = -1;
      for (final group in WhereToRun.groups) {
        final heading = text.indexOf('### ${group.heading}\n');
        expect(heading, greaterThan(at), reason: group.heading);
        at = heading;
        for (final place in group.places) {
          expect(text, contains('- ${place.name}: ${place.note} '));
          for (final (label, href) in place.links) {
            expect(text, contains('[$label]($href)'));
          }
        }
      }
    });

    test('is served as plain text and kept out of the sitemap', () async {
      final response = await renderComponent(
        const TextFile('plain'),
        standalone: true,
      );
      expect(utf8.decode(response.body), 'plain');
      expect(response.headers['jaspr-sitemap-data'], ['false']);
      expect(response.headers['Content-Type'], ['text/plain; charset=utf-8']);
    });

    test('lists every docs page with its title and description', () {
      for (final entry in kDocs) {
        expect(
          text,
          contains(
            '- [${docsTitles[entry.name]}]($kSiteOrigin${entry.path}): '
            '${kDocsDescriptions[entry.name]}',
          ),
        );
      }
    });

    test(
      '/llms-full.txt is the README, the docs in order, the measurements',
      () {
        final docs = [for (final entry in kDocs) docsMarkdown[entry.name]!];
        final full = llmsFullTxt(
          readme: readme,
          docs: docs,
          measurements: measurements,
        );
        expect(full, startsWith(readme));
        expect(full, endsWith(measurements));
        var at = readme.length;
        for (final doc in docs) {
          final found = full.indexOf(doc, at);
          expect(
            found,
            greaterThanOrEqualTo(at),
            reason: 'a docs page is out of order',
          );
          at = found + doc.length;
        }
      },
    );
  });

  group('the not-found page', () {
    // But the model pages: each tab it links links its cards' pages.
    test('links every page the sitemap lists, and only those', () {
      final page = NotFoundPage(version: '0.0.0', docsTitles: docsTitles);
      final paths = [for (final (path, _) in page.allLinks) path];
      final listed = _sitemapRoutes.difference(_modelPaths);
      expect(paths.toSet(), listed);
      expect(paths, hasLength(listed.length));
    });

    test('has one h1 and the site around it', () async {
      final page = NotFoundPage(version: '0.0.0', docsTitles: docsTitles);
      final html = await _render(page);
      expect(_count(html, 'h1'), 1);
      expect(html, contains('>${NotFoundPage.heading}</h1>'));
      expect(html, contains('class="foot"'));
      for (final (path, _) in page.allLinks) {
        expect(html, contains('href="$path"'));
      }
    });
  });

  group('sitemap lastmod', () {
    String git(List<String> args) =>
        (Process.runSync('git', args, workingDirectory: root.path).stdout
                as String)
            .trim();

    test('every page names its own markdown and the file of its title', () {
      for (final paths in pageSources.values) {
        expect(paths, contains('website/lib/seo.dart'));
      }
      expect(pageSources['/changelog'], contains('CHANGELOG.md'));
      expect(pageSources['/measurements'], contains('MEASUREMENTS.md'));
      for (final entry in kDocs) {
        expect(pageSources[entry.path], contains(entry.source));
        expect(pageSources[entry.path], contains('website/lib/docs'));
      }
      expect(pageSources[Quickstart.path], contains('README.md'));
      for (final path in _modelPaths) {
        expect(pageSources[path], contains('MEASUREMENTS.md'));
        expect(pageSources[path], contains('website/lib/models'));
      }
      // The landing teaser counts the cards.
      expect(pageSources['/'], contains('website/lib/models'));
    });

    test('every page in the sitemap names sources that exist', () {
      expect(pageSources.keys.toSet(), _sitemapRoutes);
      for (final MapEntry(key: page, value: paths) in pageSources.entries) {
        for (final path in paths) {
          expect(
            FileSystemEntity.typeSync('${root.path}/$path'),
            isNot(FileSystemEntityType.notFound),
            reason: '$page names $path, which does not exist',
          );
        }
      }
    });

    test('is the newest commit of the sources, not the build time', () {
      // A file and a directory, so both kinds of path are read.
      final paths = ['CHANGELOG.md', 'website/lib/changelog'];
      final date = lastCommitDate(paths, root: root.path)!;
      expect(date, git(['log', '-1', '--format=%cI', '--', ...paths]));
      expect(DateTime.parse(date).isBefore(DateTime.now()), isTrue);
      // Newer of the two: neither path alone may be later.
      for (final path in paths) {
        final one = DateTime.parse(lastCommitDate([path], root: root.path)!);
        expect(one.isAfter(DateTime.parse(date)), isFalse);
      }
    });

    test('is null for a source never committed', () {
      expect(
        lastCommitDate(['no/such/file-ever-committed'], root: root.path),
        isNull,
      );
    });

    test('fails when git cannot answer, rather than dating the build', () {
      expect(
        () => lastCommitDate(['x'], root: Directory.systemTemp.path),
        throwsStateError,
      );
    });
  });
}
