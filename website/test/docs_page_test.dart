// The docs pages: each file in docs/ rendered at /docs/<name>, with GitHub's
// ids on its headings and its links rewritten to where they lead on this site.
// The links are checked against what the pages render, not against the
// markdown: the id a link names must be one the target page puts out.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/changelog/changelog_page.dart';
import 'package:litetune_website/docs/docs_index.dart';
import 'package:litetune_website/docs/docs_overview.dart';
import 'package:litetune_website/docs/docs_page.dart';
import 'package:litetune_website/landing/sections/nav_bar.dart';
import 'package:litetune_website/landing/sections/quick_start.dart';
import 'package:litetune_website/landing/sections/site_footer.dart';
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
/// spaces to hyphens, a repeat given the next free `-1`, `-2` the way
/// github-slugger does (`A`, `A-1`, `A` is `a`, `a-1`, `a-2`); lines inside
/// ``` fences are not headings. Restated here rather than run, so the site's
/// suite does not need Python, and held to the rule's own example below.
List<String> _pythonSlugs(String text) {
  final heading = RegExp(r'^(#{1,6}) (.+?)\s*$');
  final out = <String>[];
  final taken = <String>{};
  final occurrences = <String, int>{};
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
    var id = slug;
    while (taken.contains(id)) {
      occurrences[slug] = (occurrences[slug] ?? 0) + 1;
      id = '$slug-${occurrences[slug]}';
    }
    taken.add(id);
    out.add(id);
  }
  return out;
}

/// Every `id="..."` in [html], in order, repeats kept.
List<String> _idList(String html) => [
  for (final m in RegExp(r'\sid="([^"]*)"').allMatches(html)) m.group(1)!,
];

/// The same, as a set.
Set<String> _ids(String html) => _idList(html).toSet();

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

  /// Each docs page and /measurements, rendered whole, by path, with the
  /// package's own version: the nav links that release's changelog entry,
  /// and the link check below follows it there.
  late final Map<String, String> pages;

  /// What a link may land on: [pages] and `/changelog`.
  late final Map<String, String> targets;
  setUpAll(() async {
    pages = {
      for (final entry in kDocs)
        entry.path: await _render(
          DocsPage(
            version: packageVersion,
            entry: entry,
            markdown: docsMarkdown[entry.name]!,
            titles: docsTitles,
            measurements: measurementsMarkdown,
          ),
        ),
      Quickstart.path: await _render(
        DocsPage.quickstart(
          version: packageVersion,
          readme: readme,
          titles: docsTitles,
          measurements: measurementsMarkdown,
        ),
      ),
      '/measurements': await _render(
        MeasurementsPage(version: packageVersion, markdown: measurements),
      ),
      DocsOverview.path: await _render(
        DocsOverview(
          version: packageVersion,
          titles: docsTitles,
          summaries: docsSummaries,
        ),
      ),
    };
    targets = {
      ...pages,
      '/changelog': await _render(
        ChangelogPage(
          version: packageVersion,
          markdown: File('${root.path}/CHANGELOG.md').readAsStringSync(),
        ),
      ),
    };
  });

  group('the slug', () {
    test('restates the Python rule, on its own example', () {
      expect(
        _pythonSlugs(
          '# A `.litertlm` bundle: `convert litertlm`\n'
          '```\n# not a heading\n```\n'
          '## Pictures\n## Pictures-1\n## Pictures\n',
        ),
        [
          'a-litertlm-bundle-convert-litertlm',
          'pictures',
          'pictures-1',
          'pictures-2',
        ],
      );
    });

    test('skips an id a heading already took, as github-slugger does', () {
      final rendered = RepoMarkdown.render(
        '# T\n## A\n## A-1\n## A\n## A\n',
        source: 'docs/x.md',
        page: '/docs/x',
      );
      expect(rendered.ids, ['t', 'a', 'a-1', 'a-2', 'a-3']);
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
        final rendered = DocsPage.render(
          entry,
          docsMarkdown[entry.name]!,
          measurementsMarkdown,
        );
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
        final rendered = DocsPage.render(
          entry,
          docsMarkdown[entry.name]!,
          measurementsMarkdown,
        );
        expect(_ids(html), containsAll(rendered.ids));
      });

      test('${entry.path} has a title and a description of its own', () {
        expect(kDocsTitles[entry.name], isNotNull);
        expect(kDocsDescriptions[entry.name], isNotNull);
      });
    }

    test('no page, /measurements included, has an id twice', () {
      for (final MapEntry(key: path, value: html) in pages.entries) {
        final ids = _idList(html);
        expect(ids.toSet(), hasLength(ids.length), reason: path);
      }
    });

    test('no two docs pages share a title or a description', () {
      final titles = [for (final e in kDocs) kDocsTitles[e.name]];
      final descriptions = [for (final e in kDocs) kDocsDescriptions[e.name]];
      expect(titles.toSet(), hasLength(kDocs.length));
      expect(descriptions.toSet(), hasLength(kDocs.length));
      expect(kDocsTitles.keys.toSet(), {for (final e in kDocs) e.name});
      expect(kDocsDescriptions.keys.toSet(), {for (final e in kDocs) e.name});
    });

    test('a file that writes its own heading id is refused', () {
      expect(
        () => RepoMarkdown.render(
          '# T\n\n<h4 id="mine">x</h4>\n',
          source: 'docs/x.md',
          page: '/docs/x',
        ),
        throwsStateError,
      );
    });

    test('any image is refused, markdown or raw HTML', () {
      // Neither form could render: the site does not serve repository paths,
      // and the allowlist and `img-src 'self'` drop a remote one.
      for (final body in [
        '![a](../website/web/images/x.png)',
        '![a](/images/x.png)',
        '![a](https://example.com/x.png)',
        '<img src="/images/x.png">',
      ]) {
        expect(
          () => RepoMarkdown.render(
            '# T\n\n$body\n',
            source: 'docs/x.md',
            page: '/docs/x',
          ),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('renders no image'),
            ),
          ),
          reason: body,
        );
      }
    });
  });

  group('links', () {
    test('every /docs, /measurements and /changelog link names a page and an '
        'id on it', () {
      final broken = <String>[];
      for (final MapEntry(key: from, value: html) in pages.entries) {
        for (final href in _hrefs(html)) {
          if (!href.startsWith('/docs/') &&
              !href.startsWith('/measurements') &&
              !href.startsWith('/changelog')) {
            continue;
          }
          final [path, ...rest] = href.split('#');
          final target = targets[path];
          if (target == null) {
            broken.add('$from: $href (no such page)');
          } else if (rest.isNotEmpty &&
              // Parsed first: an id may be written raw, as π0.5's are
              // (`#robot-policies-π05`), which decodeComponent alone refuses.
              !_ids(target).contains(
                Uri.decodeComponent(Uri.parse('#${rest.join('#')}').fragment),
              )) {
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
      expect(from('docs/tasks.md', 'formats.md?plain=1#a'), '/docs/formats#a');
      expect(
        from('docs/tasks.md', '../src/x.py?plain=1#L3'),
        '$kRepositoryUrl/blob/main/src/x.py#L3',
      );
      expect(from('docs/tasks.md', '?x#a'), '/docs/tasks#a');
      expect(
        from('README.md', '$kRepositoryUrl/blob/main/docs/data.md#your-data'),
        '/docs/data#your-data',
      );
      expect(
        from('README.md', '$kRepositoryUrl/blob/main/MEASUREMENTS.md'),
        '/measurements',
      );
      expect(
        from('README.md', '$kSiteOrigin/docs/models#language-models'),
        '/docs/models#language-models',
      );
      expect(
        from('README.md', '$kRepositoryUrl/blob/main/CONTRIBUTING.md'),
        '$kRepositoryUrl/blob/main/CONTRIBUTING.md',
      );
    });
  });

  group('a section of a file', () {
    const file =
        '# T\n\n## A\n\n### Notes\n\nx [r][ref]\n\n## B\n\n'
        '### Notes\n\ny [here](#a)\n\n#### Deep\n\n## C\n\nz\n\n'
        '[ref]: docs/data.md\n';

    RepoMarkdown cut(String anchor, int level) => RepoMarkdown.section(
      file,
      source: 'MEASUREMENTS.md',
      page: '/measurements',
      anchor: anchor,
      level: level,
    );

    test('runs to the next heading of its level, subsections included', () {
      final b = cut('b', 2);
      expect(b.ids, ['b', 'notes-1', 'deep']);
      expect(b.body, contains('y '));
      expect(b.body, isNot(contains('z')));
      expect(b.body, isNot(contains('x ')));
    });

    test("keeps the whole file's ids, links and reference definitions", () {
      // `Notes` under B is the file's second, so its id is suffixed.
      expect(cut('b', 2).body, contains('<h3 id="notes-1">'));
      expect(cut('b', 2).body, contains('href="/measurements#a"'));
      expect(cut('a', 2).body, contains('href="/docs/data"'));
    });

    test('shifts its headings so its own is the level asked for', () {
      final one = cut('b', 1);
      expect(one.title, 'B');
      expect(one.titleId, 'b');
      expect(one.body, contains('<h2 id="notes-1">'));
      expect(one.body, contains('<h3 id="deep">'));
      final three = cut('notes-1', 3);
      expect(three.body, startsWith('<h3 id="notes-1">'));
      expect(three.body, contains('<h4 id="deep">'));
    });

    test('sends a fragment outside it to the whole file, when told where', () {
      final b = RepoMarkdown.section(
        file,
        source: 'README.md',
        page: '/docs/x',
        anchor: 'b',
        level: 1,
        elsewhere: kRepositoryUrl,
      );
      expect(b.body, contains('href="$kRepositoryUrl#a"'));
      expect(cut('b', 1).body, contains('href="/measurements#a"'));
    });

    test('is refused for an id no heading has', () {
      expect(() => cut('nope', 2), throwsStateError);
    });
  });

  group('the quickstart at /docs/quickstart', () {
    final rendered = DocsPage.renderQuickstart(readme, measurementsMarkdown);

    test("is the README's section, its heading the h1 with GitHub's id", () {
      final html = pages[Quickstart.path]!;
      expect(RegExp('<h1[\\s>]').allMatches(html), hasLength(1));
      expect(rendered.title, 'From your data to a shippable bundle');
      expect(rendered.titleId, Quickstart.anchor);
      expect(html, contains('<h1 id="${Quickstart.anchor}"'));
      // Every id the README gives a heading of the section, and no other.
      final readmeIds = _pythonSlugs(readme);
      expect(rendered.ids.first, Quickstart.anchor);
      expect(readmeIds, containsAll(rendered.ids));
      expect(rendered.ids, contains('a-classifier-text-in-one-label-out'));
      // Its subsections are a level up, under the page's h1.
      expect(html, contains('<h2 id="a-classifier-text-in-one-label-out"'));
    });

    test('opens with how to install it, and only the quickstart does', () {
      final html = pages[Quickstart.path]!;
      expect(html, contains('<code>pip install litetune</code>'));
      expect(html, contains('href="${DocsPage.installDetails}"'));
      for (final entry in kDocs) {
        expect(pages[entry.path], isNot(contains('class="docs-install"')));
      }
    });

    test('points at nothing the page does not show', () {
      final text = rendered.body.replaceAll(RegExp(r'<[^>]*>'), '');
      expect(text, isNot(matches(RegExp(r'\b(above|previous)\b'))));
      expect(text, isNot(contains('recording')));
    });

    test('stops where the next section of the README starts', () {
      expect(rendered.body, contains('litetune convert onnx'));
      expect(rendered.body, isNot(contains('id="language-models"')));
      expect(rendered.body, isNot(contains('id="install"')));
    });

    test('a docs link to the section lands on the page', () {
      expect(
        repoHref(
          '../README.md#${Quickstart.anchor}',
          source: 'docs/tasks.md',
          page: '/docs/tasks',
        ),
        Quickstart.path,
      );
    });
  });

  group('the overview at /docs', () {
    test('lists the quickstart, then the docs pages in order, with the README '
        'lines', () {
      final html = pages[DocsOverview.path]!;
      final list = RegExp(
        r'<ol class="docs-overview-list">(.*?)</ol>',
        dotAll: true,
      ).firstMatch(html)!.group(1)!;
      expect(_hrefs(list), [
        Quickstart.path,
        for (final entry in kDocs) entry.path,
      ]);
      final summaries = DocsOverview.summariesIn(readme);
      for (final entry in kDocs) {
        expect(list, contains(docsTitles[entry.name]));
        expect(
          list,
          contains(DocsOverview.renderSummary(summaries[entry.name]!)),
        );
      }
      expect(docsSummaries, summaries);
    });

    test(
      'points to the quickstart, here then in the README, and the first page',
      () {
        final html = pages[DocsOverview.path]!;
        final start = RegExp(
          r'<p class="docs-start">(.*?)</p>',
          dotAll: true,
        ).firstMatch(html)!.group(1)!;
        expect(_hrefs(start), [
          Quickstart.path,
          QuickStart.readmeUrl,
          kDocs.first.path,
        ]);
      },
    );

    test('refuses a README whose Docs list leaves a page out', () {
      final cut = readme.replaceAll(
        RegExp(
          '^- \\[${RegExp.escape(docsTitles['limitations']!)}\\].*\$',
          multiLine: true,
        ),
        '',
      );
      expect(cut, isNot(equals(readme)));
      expect(() => DocsOverview.summariesIn(cut), throwsStateError);
      expect(() => DocsOverview.summariesIn('# x\n'), throwsStateError);
    });

    test('reads inline and reference-style bullets alike', () {
      final names = [for (final entry in kDocs) entry.name];
      final lines = [
        for (final (i, name) in names.indexed)
          i.isEven
              ? '- [T$i](docs/$name.md): line $i'
              : '- [T$i][$name]: line $i with `code` and [a link][$name]',
      ];
      final defs = [
        for (final name in names)
          '[$name]: https://github.com/DenisovAV/litetune/blob/main/docs/$name.md',
      ];
      final fake =
          '# x\n\n## Docs\n\n${lines.join('\n')}\n\n## Next\n\n'
          '${defs.join('\n')}\n';
      final summaries = DocsOverview.summariesIn(fake);
      expect(summaries.keys, names);
      // README.md links the site's pages, by absolute URL.
      final onSite = fake.replaceAllMapped(
        RegExp(
          r'https://github\.com/DenisovAV/litetune/blob/main/docs/(\w+)\.md',
        ),
        (m) => '$kSiteOrigin/docs/${m.group(1)}',
      );
      expect(onSite, isNot(fake));
      expect(DocsOverview.summariesIn(onSite).keys, names);
      expect(DocsOverview.renderSummary(summaries[names[0]]!), 'line 0');
      expect(
        DocsOverview.renderSummary(summaries[names[1]]!),
        'line 1 with <code>code</code> and '
        '<a href="/docs/${names[1]}">a link</a>',
      );
    });

    test('is not in the pager, which starts at the quickstart', () {
      final first = pages[Quickstart.path]!;
      final pager = RegExp(
        r'<nav class="docs-pager"[^>]*>(.*?)</nav>',
        dotAll: true,
      ).firstMatch(first)!.group(1)!;
      expect(_hrefs(pager), [kDocs.first.path]);
    });

    test('is what the site nav and footer link as Docs', () async {
      for (final component in [
        const NavBar(version: '0.0.0'),
        const SiteFooter(),
      ]) {
        final html = await _render(component);
        expect(html, contains('href="/docs">Docs</a>'));
      }
      expect(
        File('firebase.json').readAsStringSync(),
        isNot(contains('redirects')),
      );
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
        // README's *Docs* list is the reading order: its bullets, inline or
        // reference-style, in the order they come.
        final order = DocsOverview.summariesIn(readme).keys.toList();
        expect([for (final entry in kDocs) entry.name], order);
      },
    );

    for (final path in [Quickstart.path, for (final e in kDocs) e.path]) {
      test('$path lists every page, in order, itself current', () {
        final html = pages[path]!;
        final nav = RegExp(
          r'<nav class="docs-nav"[^>]*>(.*?)</nav>',
          dotAll: true,
        ).firstMatch(html)!.group(1)!;
        expect(_hrefs(nav), [
          DocsOverview.path,
          Quickstart.path,
          for (final other in kDocs) other.path,
        ]);
        final current = [
          for (final tag in _anchors(nav))
            if (tag.contains('aria-current="page"')) _hrefs(tag).single,
        ];
        expect(current, [path]);
        for (final other in kDocs) {
          expect(nav, contains(docsTitles[other.name]));
        }
      });
    }

    test('the pager steps to the page before and the page after', () {
      final first = pages[Quickstart.path]!;
      final second = pages[kDocs.first.path]!;
      final last = pages[kDocs.last.path]!;
      List<String> linked(String html, String cls) => [
        for (final tag in _anchors(html))
          if (tag.contains('class="$cls"')) _hrefs(tag).single,
      ];
      expect(linked(first, 'docs-prev'), isEmpty);
      expect(linked(first, 'docs-next'), [kDocs.first.path]);
      expect(linked(second, 'docs-prev'), [Quickstart.path]);
      expect(linked(second, 'docs-next'), [kDocs[1].path]);
      expect(linked(last, 'docs-next'), isEmpty);
      expect(linked(last, 'docs-prev'), [kDocs[kDocs.length - 2].path]);
    });
  });
}
