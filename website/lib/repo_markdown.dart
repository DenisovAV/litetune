/// A markdown file of this repository rendered as a page of this site:
/// `MEASUREMENTS.md` at `/measurements`, and each `docs/<name>.md` at
/// `/docs/<name>`.
///
/// The files are written for GitHub, which is where most readers of them
/// are, so the page follows GitHub's rules rather than the other way round:
/// every heading gets the id GitHub gives it, and every link written relative
/// to the file is rewritten to where the same thing is on this site, or on
/// GitHub when the site does not have it ([repoHref]).
library;

import 'dart:math' as math;

import 'package:jaspr/dom.dart';
import 'package:markdown/markdown.dart' as md;

import 'changelog/changelog_page.dart';
import 'docs/docs_index.dart';
import 'seo.dart' show kRepositoryUrl;
import 'theme/brand.dart';

/// GitHub's anchor for a heading: lower case, punctuation other than `-` and
/// `_` dropped, spaces to hyphens. A repeat is told apart by [RepoMarkdown],
/// which sees the whole file.
///
/// The rule `tests/test_docs_links.py` checks the repository's links with:
/// Python's `\w` is Unicode-aware, so letters and digits of any script stay,
/// which an ASCII `\w` would drop. [heading] is a heading's text as markdown
/// parsed it, where `<`, `>`, `&` and quotes are already HTML references --
/// read back as the characters they stand for, which are then dropped as
/// punctuation, rather than kept as `lt` or `amp`.
String githubSlug(String heading) => _unescaped(heading)
    .trim()
    .toLowerCase()
    .replaceAll(RegExp(r'[^\p{L}\p{N}_\- ]', unicode: true), '')
    .replaceAll(' ', '-');

String _unescaped(String text) => text
    .replaceAll('&lt;', '<')
    .replaceAll('&gt;', '>')
    .replaceAll('&quot;', '"')
    .replaceAll('&#39;', "'")
    .replaceAll('&amp;', '&');

/// Where a link written in the repository file [source] (a path relative to
/// the repository root, such as `docs/tasks.md`) goes when the file is shown
/// at [page] (`/docs/tasks`).
///
/// - a link with a scheme, or to another host, is left as written;
/// - `#a` alone is `[page]#a`: every page carries `<base href="/">`, so a
///   bare fragment would resolve against `/` and leave the page;
/// - a file in `docs/` that has a page is that page, `MEASUREMENTS.md` is
///   `/measurements` and `CHANGELOG.md` is `/changelog`, fragment kept;
/// - `README.md` is the repository's front page on GitHub, which renders it
///   and gives its headings the same anchors;
/// - anything else in the repository is that path on GitHub's `main`.
///
/// A path that climbs out of the repository is refused: no file here can
/// mean one, so it is a mistake in the file.
String repoHref(String href, {required String source, required String page}) {
  if (RegExp(r'^[A-Za-z][A-Za-z0-9+.-]*:').hasMatch(href) ||
      href.startsWith('//')) {
    return href;
  }
  final hash = href.indexOf('#');
  final path = hash < 0 ? href : href.substring(0, hash);
  final fragment = hash < 0 ? '' : href.substring(hash);
  if (path.isEmpty) return '$page$fragment';

  // GitHub reads a leading `/` as the repository root, not the host's.
  final base = path.startsWith('/')
      ? <String>[]
      : (source.split('/')..removeLast());
  final segments = [...base];
  for (final segment in path.split('/')) {
    if (segment.isEmpty || segment == '.') continue;
    if (segment == '..') {
      if (segments.isEmpty) {
        throw StateError(
          '$source links $href, which is outside the repository',
        );
      }
      segments.removeLast();
    } else {
      segments.add(segment);
    }
  }
  final resolved = segments.join('/');
  final docs = RegExp(r'^docs/([^/]+)\.md$').firstMatch(resolved);
  final entry = docs == null ? null : docsEntryNamed(docs.group(1)!);
  if (entry != null) return '${entry.path}$fragment';
  switch (resolved) {
    case 'MEASUREMENTS.md':
      return '/measurements$fragment';
    case 'CHANGELOG.md':
      return '/changelog$fragment';
    case 'README.md':
    case '':
      return '$kRepositoryUrl$fragment';
  }
  final kind = path.endsWith('/') ? 'tree' : 'blob';
  return '$kRepositoryUrl/$kind/main/$resolved$fragment';
}

/// One file, parsed once: its `# ` title, the rest as HTML, and the id of
/// every heading it renders.
class RepoMarkdown {
  RepoMarkdown._(this.title, this.titleHtml, this.titleId, this.body, this.ids);

  /// Renders [markdown], the file at [source] in the repository, as the page
  /// at [page].
  ///
  /// Every heading, the `# ` title included, gets its GitHub id; a repeat is
  /// suffixed `-1`, `-2` in file order, as GitHub suffixes it. Links go
  /// through [repoHref]. The body is held to the changelog's allowlist and
  /// refused the same way (`ChangelogPage.keepOnlyTheTagsThisPageWrites`):
  /// markdown passes raw HTML in its input straight through, and these are
  /// files a pull request edits. That includes a second `# ` heading, which
  /// would be a second `<h1>` on a page that has one.
  factory RepoMarkdown.render(
    String markdown, {
    required String source,
    required String page,
  }) {
    final nodes = md.Document(
      extensionSet: md.ExtensionSet.gitHubFlavored,
    ).parse(markdown);

    final seen = <String, int>{};
    final ids = <String>[];
    void visit(md.Node node) {
      if (node is! md.Element) return;
      if (RegExp(r'^h[1-6]$').hasMatch(node.tag)) {
        final slug = githubSlug(node.textContent);
        final count = seen[slug] ?? 0;
        seen[slug] = count + 1;
        final id = count == 0 ? slug : '$slug-$count';
        node.attributes['id'] = id;
        ids.add(id);
      }
      if (node.tag == 'a' && node.attributes['href'] != null) {
        node.attributes['href'] = repoHref(
          node.attributes['href']!,
          source: source,
          page: page,
        );
      }
      for (final child in node.children ?? const <md.Node>[]) {
        visit(child);
      }
    }

    nodes.forEach(visit);

    var title = '';
    var titleHtml = '';
    var titleId = '';
    final first = nodes.isEmpty ? null : nodes.first;
    if (first is md.Element && first.tag == 'h1') {
      nodes.removeAt(0);
      title = _unescaped(first.textContent);
      titleId = first.attributes['id']!;
      titleHtml = _sanitized(
        md.renderToHtml(first.children ?? const []),
        source,
      );
    }
    return RepoMarkdown._(
      title,
      titleHtml,
      titleId,
      _sanitized(md.renderToHtml(nodes), source),
      ids,
    );
  }

  /// The file's `# ` heading as text, or empty when it opens with none.
  final String title;

  /// The same heading's content as HTML, inline code included.
  final String titleHtml;

  /// The heading's GitHub id.
  final String titleId;

  /// Everything after the title, as HTML.
  final String body;

  /// Every id the file's headings get, the title's first.
  final List<String> ids;

  static String _sanitized(String html, String source) {
    final kept = ChangelogPage.keepOnlyTheTagsThisPageWrites(html);
    if (kept != html) {
      final at = _firstDifference(html, kept);
      throw StateError(
        '$source renders HTML this page does not write, at: '
        '${html.substring(at, math.min(at + 80, html.length))} '
        '-- write it in backticks if it should read as text',
      );
    }
    return html;
  }

  static int _firstDifference(String a, String b) {
    for (var i = 0; i < math.min(a.length, b.length); i++) {
      if (a[i] != b[i]) return i;
    }
    return math.min(a.length, b.length);
  }
}

/// How a rendered file reads, under the element with class [body]: tables
/// that scroll rather than wrap, code blocks that scroll rather than wrap, and
/// headings in the site's type. `/measurements` and every docs page use it,
/// so the two read alike.
List<StyleRule> repoMarkdownStyles(String body) => [
  // Wider than the 62ch prose column the landing page uses: these are
  // tables, and that measure wraps every one of them into unreadability.
  css(body).styles(
    color: Brand.body,
    fontSize: 1.rem,
    lineHeight: 1.65.em,
    raw: const {'max-width': '80ch', 'min-width': '0'},
  ),
  css('$body h2').styles(
    fontFamily: Brand.fontMono,
    fontSize: 1.2.rem,
    fontWeight: FontWeight.w500,
    color: Brand.ink,
    border: Border.only(
      top: BorderSide(color: Brand.line, width: 1.px, style: BorderStyle.solid),
    ),
    padding: Padding.only(top: 1.6.rem),
    margin: Margin.only(top: 2.4.rem, bottom: 0.6.rem),
  ),
  css('$body h3').styles(
    fontSize: 1.05.rem,
    fontWeight: FontWeight.w600,
    color: Brand.ink,
    margin: Margin.only(top: 1.8.rem, bottom: 0.5.rem),
  ),
  css('$body h4, $body h5, $body h6').styles(
    fontSize: 1.rem,
    fontWeight: FontWeight.w500,
    color: Brand.ink,
    margin: Margin.only(top: 1.5.rem, bottom: 0.4.rem),
  ),
  css('$body strong').styles(color: Brand.ink, fontWeight: FontWeight.w500),
  css('$body code').styles(
    fontFamily: Brand.fontMono,
    fontSize: 0.85.em,
    color: Brand.ink,
    backgroundColor: Brand.surface,
    padding: Padding.symmetric(horizontal: 0.3.rem, vertical: 0.1.rem),
  ),
  // A fenced block is a command a reader copies: it scrolls on its own
  // rather than wrapping, because a wrapped shell line is a different line.
  css('$body pre').styles(
    fontSize: 0.85.rem,
    lineHeight: 1.6.em,
    padding: Padding.all(1.rem),
    margin: Margin.symmetric(vertical: 1.rem),
    backgroundColor: Brand.surface,
    border: Border.all(color: Brand.line, width: 1.px),
    radius: BorderRadius.circular(0.6.rem),
    overflow: Overflow.auto,
  ),
  css('$body pre code').styles(
    fontSize: 1.em,
    padding: Padding.zero,
    raw: const {'background': 'none'},
  ),
  css(
    '$body a',
  ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
  // A table here is the artifact, not decoration: it scrolls on its own
  // rather than shrinking the type, because a cell reading `+0.0217 ±0.0142`
  // is unreadable wrapped and meaningless truncated.
  css('$body table').styles(
    fontSize: 0.85.rem,
    margin: Margin.symmetric(vertical: 1.rem),
    raw: const {
      'border-collapse': 'collapse',
      'display': 'block',
      'overflow-x': 'auto',
      'max-width': '100%',
    },
  ),
  css('$body th').styles(
    color: Brand.ink,
    fontWeight: FontWeight.w500,
    padding: Padding.symmetric(horizontal: 0.6.rem, vertical: 0.4.rem),
    raw: const {
      'border': '1px solid var(--lt-line)',
      'text-align': 'left',
      'white-space': 'nowrap',
    },
  ),
  css('$body td').styles(
    padding: Padding.symmetric(horizontal: 0.6.rem, vertical: 0.4.rem),
    raw: const {
      'border': '1px solid var(--lt-line)',
      'text-align': 'left',
      'white-space': 'nowrap',
    },
  ),
  css('$body blockquote').styles(
    color: Brand.muted,
    border: Border.only(
      left: BorderSide(
        color: Brand.line,
        width: 2.px,
        style: BorderStyle.solid,
      ),
    ),
    padding: Padding.only(left: 1.rem),
    margin: Margin.symmetric(vertical: 1.rem),
  ),
];
