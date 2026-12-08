// The docs pages: each file in docs/ rendered at /docs/<name>, with GitHub's
// ids on its headings and its links rewritten to where they lead on this site.
// The links are checked against what the pages render, not against the
// markdown: the id a link names must be one the target page puts out.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/docs/docs_index.dart';
import 'package:litetune_website/docs/docs_page.dart';
import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:litetune_website/project.dart';
import 'package:litetune_website/repo_markdown.dart';
import 'package:litetune_website/seo.dart';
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

/// The anchors `tests/test_docs_links.py` computes for [text], in file order:
/// the raw heading line, lower case, punctuation but `-` and `_` dropped,
/// spaces to hyphens, a repeat suffixed `-1`, `-2`; lines inside ``` fences
/// are not headings. Restated here rather than run, so the site's suite does
/// not need Python, and held to the rule's own example below.
List<String> _pythonSlugs(String text) {
  final heading = RegExp(r'^(#{1,6}) (.+?)\s*$');
  final out = <String>[];
  final seen = <String, int>{};
  var fenced = false;
  for (final line in text.split('\n')) {
    if (line.startsWith('```')) {
      fenced = !fenced;
      continue;
    }
    final match = fenced ? null : heading.firstMatch(line);
    if (match == null) continue;
    final slug = match
        .group(2)!
        .trim()
        .toLowerCase()
        .replaceAll(RegExp(r'[^\p{L}\p{N}_\- ]', unicode: true), '')
        .replaceAll(' ', '-');
    final count = seen[slug] ?? 0;
    seen[slug] = count + 1;
    out.add(count == 0 ? slug : '$slug-$count');
  }
  return out;
}

/// Every `id="..."` in [html].
Set<String> _ids(String html) => {
  for (final m in RegExp(r'\sid="([^"]*)"').allMatches(html)) m.group(1)!,
};

/// Every `<a ...>` opening tag in [html], attributes in whatever order.
List<String> _anchors(String html) => [
  for (final m in RegExp(r'<a\s[^>]*>').allMatches(html)) m.group(0)!,
];

/// Every `href="..."` in [html].
List<String> _hrefs(String html) => [
  for (final m in RegExp(r'\shref="([^"]*)"').allMatches(html)) m.group(1)!,
];

void main() {
  final root = _root();
  final measurements = File('${root.path}/MEASUREMENTS.md').readAsStringSync();
  final readme = File('${root.path}/README.md').readAsStringSync();

  setUpAll(Jaspr.initializeApp);

  /// Each docs page and /measurements, rendered whole, by path.
  late final Map<String, String> pages;
  setUpAll(() async {
    pages = {
      for (final entry in kDocs)
        entry.path: await _render(
          DocsPage(
            version: '0.0.0',
            entry: entry,
            markdown: docsMarkdown[entry.name]!,
            titles: docsTitles,
          ),
        ),
      '/measurements': await _render(
        MeasurementsPage(version: '0.0.0', markdown: measurements),
      ),
    };
  });

  group('the slug', () {
    test('restates the Python rule, on its own example', () {
      expect(
        _pythonSlugs(
          '# A `.litertlm` bundle: `convert litertlm`\n'
          '```\n# not a heading\n```\n'
          '## Pictures\n## Pictures\n',
        ),
        ['a-litertlm-bundle-convert-litertlm', 'pictures', 'pictures-1'],
      );
    });

    test('drops backticks, pipes and dots, keeps -- and _', () {
      expect(
        githubSlug('On an Intel NPU: `convert litertlm --npu PTL|LNL` and x'),
        'on-an-intel-npu-convert-litertlm---npu-ptllnl-and-x',
      );
      expect(githubSlug('Granite 4.1, MiniCPM5'), 'granite-41-minicpm5');
      expect(githubSlug('snake_case & <tags>'), 'snake_case--tags');
      expect(MeasurementsPage.headingId('Qwen2.5 0.5B'), 'qwen25-05b');
    });

    test('every docs page and /measurements renders the ids GitHub gives', () {
      final files = {
        for (final entry in kDocs) entry.source: docsMarkdown[entry.name]!,
        'MEASUREMENTS.md': measurements,
      };
      for (final MapEntry(key: source, value: text) in files.entries) {
        final rendered = RepoMarkdown.render(text, source: source, page: '/');
        expect(rendered.ids, _pythonSlugs(text), reason: source);
      }
    });
  });

  group('each docs page', () {
    for (final entry in kDocs) {
      test('${entry.path} has one h1, its file title, with its id', () {
        final html = pages[entry.path]!;
        final h1s = RegExp(r'<h1[\s>]').allMatches(html).length;
        expect(h1s, 1);
        final rendered = DocsPage.render(entry, docsMarkdown[entry.name]!);
        expect(rendered.title, docsTitles[entry.name]);
        expect(
          docsMarkdown[entry.name]!.trimLeft(),
          startsWith('# ${rendered.title}'),
        );
        expect(html, contains('<h1 id="${rendered.titleId}"'));
        expect(rendered.titleId, githubSlug(rendered.title));
      });

      test('${entry.path} puts an id on every heading', () {
        final html = pages[entry.path]!;
        final headings = RegExp(r'<h([1-6])([^>]*)>').allMatches(html).toList();
        expect(headings, isNotEmpty);
        for (final h in headings) {
          expect(h.group(2), contains('id="'), reason: h.group(0));
        }
        final rendered = DocsPage.render(entry, docsMarkdown[entry.name]!);
        expect(_ids(html), containsAll(rendered.ids));
      });

      test('${entry.path} has a title and a description of its own', () {
        expect(kDocsTitles[entry.name], isNotNull);
        expect(kDocsDescriptions[entry.name], isNotNull);
      });
    }
  });

  group('links', () {
    test('every /docs and /measurements link names a page and an id on it', () {
      final broken = <String>[];
      for (final MapEntry(key: from, value: html) in pages.entries) {
        for (final href in _hrefs(html)) {
          if (!href.startsWith('/docs/') && !href.startsWith('/measurements')) {
            continue;
          }
          final [path, ...rest] = href.split('#');
          final target = pages[path];
          if (target == null) {
            broken.add('$from: $href (no such page)');
          } else if (rest.isNotEmpty &&
              !_ids(target).contains(Uri.decodeComponent(rest.join('#')))) {
            broken.add('$from: $href (no such id)');
          }
        }
      }
      expect(broken, isEmpty, reason: broken.join('\n'));
    });

    test(
      'no page links a bare #fragment, which <base href="/"> sends to /',
      () {
        for (final MapEntry(key: from, value: html) in pages.entries) {
          expect(
            _hrefs(html).where((href) => href.startsWith('#')),
            isEmpty,
            reason: from,
          );
        }
      },
    );

    test('no page links a markdown file by a relative path', () {
      for (final MapEntry(key: from, value: html) in pages.entries) {
        for (final href in _hrefs(html)) {
          if (href.startsWith('/') || href.contains('://')) continue;
          if (href.startsWith('mailto:')) continue;
          fail('$from links $href, which is relative to a file, not a page');
        }
      }
    });

    test('are rewritten to where they lead on this site or on GitHub', () {
      String from(String source, String href) =>
          repoHref(href, source: source, page: '/docs/tasks');
      expect(
        from('docs/tasks.md', 'formats.md#recipes'),
        '/docs/formats#recipes',
      );
      expect(from('docs/tasks.md', 'data.md'), '/docs/data');
      expect(from('MEASUREMENTS.md', 'docs/verify.md#x'), '/docs/verify#x');
      expect(from('docs/tasks.md', '../MEASUREMENTS.md#a'), '/measurements#a');
      expect(from('docs/tasks.md', '../MEASUREMENTS.md'), '/measurements');
      expect(from('README.md', 'MEASUREMENTS.md#a'), '/measurements#a');
      expect(from('docs/tasks.md', '../CHANGELOG.md'), '/changelog');
      expect(
        from('docs/tasks.md', '../README.md#from-your-data'),
        '$kRepositoryUrl#from-your-data',
      );
      expect(
        from('docs/reference.md', '../tests/test_tune_resume_torch.py'),
        '$kRepositoryUrl/blob/main/tests/test_tune_resume_torch.py',
      );
      expect(
        from('docs/tasks.md', 'notes.md#a'),
        '$kRepositoryUrl/blob/main/docs/notes.md#a',
      );
      expect(from('docs/tasks.md', '#which'), '/docs/tasks#which');
      expect(
        from('docs/tasks.md', 'https://example.com/#x'),
        'https://example.com/#x',
      );
      expect(from('docs/tasks.md', 'mailto:a@b.c'), 'mailto:a@b.c');
      expect(() => from('docs/tasks.md', '../../x.md'), throwsStateError);
    });
  });

  group('the docs nav', () {
    test(
      'lists exactly the files in docs/, in the README\'s reading order',
      () {
        final onDisk = {
          for (final file in Directory('${root.path}/docs').listSync())
            if (file is File && file.path.endsWith('.md'))
              file.uri.pathSegments.last.replaceAll('.md', ''),
        };
        expect({for (final entry in kDocs) entry.name}, onDisk);
        // README's *Docs* list is the reading order: the docs/ links in it,
        // as relative or as GitHub links, in the order they come.
        final start = readme.indexOf('\n## Docs\n');
        expect(start, greaterThanOrEqualTo(0), reason: 'README has no ## Docs');
        final end = readme.indexOf('\n## ', start + 1);
        final section = readme.substring(start, end < 0 ? readme.length : end);
        final order = <String>[];
        for (final m in RegExp(r'docs/([a-z_-]+)\.md').allMatches(section)) {
          if (!order.contains(m.group(1))) order.add(m.group(1)!);
        }
        expect([for (final entry in kDocs) entry.name], order);
      },
    );

    for (final entry in kDocs) {
      test('${entry.path} lists every page, in order, itself current', () {
        final html = pages[entry.path]!;
        final nav = RegExp(
          r'<nav class="docs-nav"[^>]*>(.*?)</nav>',
          dotAll: true,
        ).firstMatch(html)!.group(1)!;
        expect(_hrefs(nav), [for (final other in kDocs) other.path]);
        final current = [
          for (final tag in _anchors(nav))
            if (tag.contains('aria-current="page"')) _hrefs(tag).single,
        ];
        expect(current, [entry.path]);
        for (final other in kDocs) {
          expect(nav, contains(docsTitles[other.name]));
        }
      });
    }

    test('the pager steps to the page before and the page after', () {
      final first = pages[kDocs.first.path]!;
      final last = pages[kDocs.last.path]!;
      List<String> linked(String html, String cls) => [
        for (final tag in _anchors(html))
          if (tag.contains('class="$cls"')) _hrefs(tag).single,
      ];
      expect(linked(first, 'docs-prev'), isEmpty);
      expect(linked(first, 'docs-next'), [kDocs[1].path]);
      expect(linked(last, 'docs-next'), isEmpty);
      expect(linked(last, 'docs-prev'), [kDocs[kDocs.length - 2].path]);
    });
  });
}
