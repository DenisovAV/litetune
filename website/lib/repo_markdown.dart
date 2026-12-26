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
import 'package:jaspr/jaspr.dart';
import 'package:markdown/markdown.dart' as md;

import 'changelog/changelog_page.dart';
import 'docs/docs_index.dart';
import 'seo.dart' show kRepositoryUrl, kSiteOrigin;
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
///   and gives its headings the same anchors -- but for its quickstart
///   section's own heading, which is a page here ([Quickstart]); a link to a
///   heading inside that section still goes to GitHub, which has it too;
/// - anything else in the repository is that path on GitHub's `main`;
/// - a URL to a file of this repository on GitHub's `main`
///   (`https://github.com/DenisovAV/litetune/blob/main/docs/data.md`) is read
///   as that file's path, so it lands on its page here as a relative link does;
/// - a URL on this site (`https://litetune.dev/docs/data#your-data`), which
///   README.md writes for its docs pages, is that page's path.
///
/// A `?query` on a repository path is dropped: GitHub ignores one on a file
/// link (`?plain=1` aside, which shows the same file), and no page here reads
/// one. A path that climbs out of the repository is refused: no file here can
/// mean one, so it is a mistake in the file.
String repoHref(String href, {required String source, required String page}) {
  // This repository's own files on GitHub, written as URLs because PyPI
  // shows README.md and cannot follow a relative link: the same file, read as
  // a path from the repository root, so a page here links the page here.
  const ownFiles = '$kRepositoryUrl/blob/main/';
  if (href.startsWith(ownFiles)) {
    return repoHref(
      '/${href.substring(ownFiles.length)}',
      source: source,
      page: page,
    );
  }
  // This site's own pages, written as URLs for the same reason: the path,
  // so a link between two pages here stays one and the link checks see it.
  if (href.startsWith('$kSiteOrigin/')) {
    return href.substring(kSiteOrigin.length);
  }
  if (_hasScheme(href)) return href;
  final hash = href.indexOf('#');
  final beforeHash = hash < 0 ? href : href.substring(0, hash);
  final fragment = hash < 0 ? '' : href.substring(hash);
  final query = beforeHash.indexOf('?');
  final path = query < 0 ? beforeHash : beforeHash.substring(0, query);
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
    case 'README.md' when fragment == '#${Quickstart.anchor}':
      return Quickstart.path;
    case 'README.md':
    case '':
      return '$kRepositoryUrl$fragment';
  }
  final kind = path.endsWith('/') ? 'tree' : 'blob';
  return '$kRepositoryUrl/$kind/main/$resolved$fragment';
}

/// A link with a scheme (`https:`, `mailto:`) or to another host (`//host`).
bool _hasScheme(String href) =>
    RegExp(r'^[A-Za-z][A-Za-z0-9+.-]*:').hasMatch(href) ||
    href.startsWith('//');

/// One file, parsed once: its `# ` title, the rest as HTML, and the id of
/// every heading it renders.
class RepoMarkdown {
  RepoMarkdown._(
    this.title,
    this.titleHtml,
    this.titleId,
    this.body,
    this.ids,
    this.headings,
  );

  /// Renders [markdown], the file at [source] in the repository, as the page
  /// at [page].
  ///
  /// Every heading, the `# ` title included, gets its GitHub id; a repeat is
  /// suffixed `-1`, `-2` in file order, and a suffixed id that another
  /// heading already took is passed over for the next number, as GitHub's
  /// github-slugger does: `A`, `A-1`, `A` are `a`, `a-1`, `a-2`. Links go
  /// through [repoHref].
  ///
  /// Refused besides the allowlist: an `id` the file writes itself -- a raw
  /// `<h4 id="x">` passes the allowlist, which keeps `id` on headings, and
  /// would put an author-picked id beside the ones this page spells -- and an
  /// image with a path relative to the file, which would load from this site,
  /// where the repository's files are not. The body is held to the changelog's allowlist and
  /// refused the same way (`ChangelogPage.keepOnlyTheTagsThisPageWrites`):
  /// markdown passes raw HTML in its input straight through, and these are
  /// files a pull request edits. That includes a second `# ` heading, which
  /// would be a second `<h1>` on a page that has one.
  ///
  /// [relink], when given, rewrites every link once [repoHref] has: how a
  /// page sends a link into `MEASUREMENTS.md` to where that section is read
  /// (`measurements/homes.dart`).
  factory RepoMarkdown.render(
    String markdown, {
    required String source,
    required String page,
    String Function(String href)? relink,
  }) {
    final (nodes, ids) = _parsed(
      markdown,
      source: source,
      page: page,
      relink: relink,
    );
    return RepoMarkdown._fromNodes(nodes, ids, source);
  }

  /// Several sections of [markdown] on one page, in the order of [anchors]:
  /// each as [RepoMarkdown.section] cuts it, its heading an `h[level]`.
  /// [anchors] may name the file's `# ` title, which then stands for the
  /// text between the title and the first heading after it, under the
  /// title's heading. Links go through [repoHref] for [page] and then
  /// [relink]. [idPrefix] goes before every heading id the sections carry,
  /// for a page whose own headings could take the same ids.
  factory RepoMarkdown.sections(
    String markdown, {
    required String source,
    required String page,
    required List<String> anchors,
    required int level,
    String Function(String href)? relink,
    String idPrefix = '',
    bool fold = false,
  }) {
    final (nodes, _) = _parsed(
      markdown,
      source: source,
      page: page,
      relink: relink,
    );
    final cut = <md.Node>[];
    for (final anchor in anchors) {
      cut.addAll(_cut(nodes, anchor, level, source, preambleOnly: true));
    }
    if (idPrefix.isNotEmpty) {
      for (final node in cut) {
        if (_level(node) != null && node is md.Element) {
          node.attributes['id'] = '$idPrefix${node.attributes['id']}';
        }
      }
    }
    final folded0 = RepoMarkdown._fromNodes(cut, _idsIn(cut), source);
    if (!fold) return folded0;
    return RepoMarkdown._(
      folded0.title,
      folded0.titleHtml,
      folded0.titleId,
      _folded(folded0.body, level),
      folded0.ids,
      folded0.headings,
    );
  }

  /// [body] with each `h[level]` section closed in a `<details>` whose
  /// `<summary>` is the heading, so a page of many sections reads as their
  /// headings until one is opened. The heading keeps its id inside the
  /// summary, so a link to the section lands on it; a link to a heading
  /// inside one is opened by `/open-target.js`, the browser's own reveal
  /// where it has none.
  static String _folded(String body, int level) {
    final start = RegExp('<h$level id="');
    final close = '</h$level>';
    final at = [for (final m in start.allMatches(body)) m.start];
    if (at.isEmpty) return body;
    final out = StringBuffer(body.substring(0, at.first));
    for (var i = 0; i < at.length; i++) {
      final section = body.substring(
        at[i],
        i + 1 < at.length ? at[i + 1] : body.length,
      );
      final end = section.indexOf(close) + close.length;
      out
        ..write('<details class="measured-fold"><summary>')
        ..write(section.substring(0, end))
        ..write('</summary>')
        ..write(section.substring(end))
        ..write('</details>');
    }
    return out.toString();
  }

  /// The heading [anchor] of [nodes] and what follows it up to the next
  /// heading of its level or higher, shifted so the heading is an
  /// `h[level]`. With [preambleOnly], a `# ` title stops at the first heading
  /// of any level, so it stands for the file's opening text.
  static List<md.Node> _cut(
    List<md.Node> nodes,
    String anchor,
    int level,
    String source, {
    bool preambleOnly = false,
  }) {
    final start = nodes.indexWhere(
      (node) => _level(node) != null && _id(node) == anchor,
    );
    if (start < 0) {
      throw StateError('$source has no heading with the id "$anchor"');
    }
    final own = _level(nodes[start])!;
    var end = start + 1;
    while (end < nodes.length &&
        (_level(nodes[end]) ?? 7) > own &&
        !(preambleOnly && own == 1 && _level(nodes[end]) != null)) {
      end++;
    }
    final shift = level - own;
    return [
      for (final node in nodes.sublist(start, end))
        if (_level(node) case final at? when node is md.Element)
          md.Element('h${(at + shift).clamp(1, 6)}', node.children)
            ..attributes.addAll(node.attributes)
        else
          node,
    ];
  }

  static List<String> _idsIn(List<md.Node> nodes) {
    final ids = <String>[];
    void collect(md.Node node) {
      if (node is! md.Element) return;
      if (_level(node) != null) ids.add(_id(node)!);
      (node.children ?? const <md.Node>[]).forEach(collect);
    }

    nodes.forEach(collect);
    return ids;
  }

  /// One section of [markdown], the file at [source]: the heading whose id is
  /// [anchor] and everything after it up to the next heading of its level or
  /// higher, so a `##` section carries its `###` subsections.
  ///
  /// The file is parsed whole and then cut, not cut and then parsed: every
  /// heading keeps the id it has on the file's own page -- a repeated heading
  /// is suffixed by its place in the file, which the section alone cannot
  /// know -- and a reference link resolves against a definition anywhere in
  /// the file. Links go through [repoHref] as they do for the whole file at
  /// [page], so a bare `#x` names the file's own page.
  ///
  /// Headings are shifted so the section's own becomes an `h[level]`: at 1 it
  /// is the [title], as a file's `# ` heading is, and at 2 it opens the
  /// [body] under a page's own `<h1>`. A heading the shift would take past
  /// `h6` stays an `h6`. Refused when no heading has the id.
  ///
  /// [elsewhere], when given, is where the file's own page is, for a section
  /// shown at [page] without the rest of its file: a bare `#x` naming a
  /// heading outside the section goes to `[elsewhere]#x` rather than to
  /// `[page]#x`, which would name nothing.
  factory RepoMarkdown.section(
    String markdown, {
    required String source,
    required String page,
    required String anchor,
    required int level,
    String? elsewhere,
    String Function(String href)? relink,
  }) {
    final (nodes, _) = _parsed(
      markdown,
      source: source,
      page: page,
      relink: relink,
    );
    final section = _cut(nodes, anchor, level, source);
    final ids = _idsIn(section);
    if (elsewhere != null) {
      void redirect(md.Node node) {
        if (node is! md.Element) return;
        final href = node.attributes['href'];
        if (node.tag == 'a' && href != null && href.startsWith('$page#')) {
          final fragment = href.substring(page.length + 1);
          if (!ids.contains(fragment)) {
            node.attributes['href'] = '$elsewhere#$fragment';
          }
        }
        (node.children ?? const <md.Node>[]).forEach(redirect);
      }

      section.forEach(redirect);
    }
    return RepoMarkdown._fromNodes(section, ids, source);
  }

  /// A heading's level, 1 to 6, or null for anything else.
  static int? _level(md.Node node) =>
      node is md.Element && RegExp(r'^h[1-6]$').hasMatch(node.tag)
      ? int.parse(node.tag.substring(1))
      : null;

  static String? _id(md.Node node) =>
      node is md.Element ? node.attributes['id'] : null;

  /// [markdown] parsed, every heading given its GitHub id and every link
  /// rewritten for [page]; with the ids, in file order.
  static (List<md.Node>, List<String>) _parsed(
    String markdown, {
    required String source,
    required String page,
    String Function(String href)? relink,
  }) {
    final nodes = md.Document(
      extensionSet: md.ExtensionSet.gitHubFlavored,
    ).parse(markdown);

    // github-slugger's `occurrences`: how many times each slug was asked
    // for, and every id handed out, suffixed ones included.
    final taken = <String, int>{};
    final ids = <String>[];
    void visit(md.Node node) {
      if (node is! md.Element) return;
      if (RegExp(r'^h[1-6]$').hasMatch(node.tag)) {
        final slug = githubSlug(node.textContent);
        var id = slug;
        while (taken.containsKey(id)) {
          taken[slug] = taken[slug]! + 1;
          id = '$slug-${taken[slug]}';
        }
        taken[id] = 0;
        node.attributes['id'] = id;
        ids.add(id);
      }
      if (node.tag == 'a' && node.attributes['href'] != null) {
        final href = repoHref(
          node.attributes['href']!,
          source: source,
          page: page,
        );
        node.attributes['href'] = relink == null ? href : relink(href);
      }
      for (final child in node.children ?? const <md.Node>[]) {
        visit(child);
      }
    }

    nodes.forEach(visit);
    return (nodes, ids);
  }

  /// [nodes] as a page: a leading `h1` is the title, the rest the body, held
  /// to the allowlist; [ids] are the ids of the headings among them.
  factory RepoMarkdown._fromNodes(
    List<md.Node> nodes,
    List<String> ids,
    String source,
  ) {
    nodes = [...nodes];
    var title = '';
    var titleId = '';
    var rawTitle = '';
    final first = nodes.isEmpty ? null : nodes.first;
    if (first is md.Element && first.tag == 'h1') {
      nodes.removeAt(0);
      title = _unescaped(first.textContent);
      titleId = first.attributes['id']!;
      rawTitle = md.renderToHtml(first.children ?? const []);
    }
    final rawBody = md.renderToHtml(nodes);
    // Repository markdown shows no image here. A path relative to the file
    // names a repository path the site does not serve, a remote one is blocked
    // by `img-src 'self'`, and which rooted paths happen to exist is not
    // something a docs file should depend on. Checked on the HTML before the
    // allowlist, so an image written as raw HTML is refused as well as one in
    // markdown syntax, each with this reason.
    if (RegExp(
      r'<img[\s>/]',
      caseSensitive: false,
    ).hasMatch('$rawTitle$rawBody')) {
      throw StateError(
        '$source shows an image, and the site renders no image in repository '
        'markdown -- link to it instead',
      );
    }
    final titleHtml = rawTitle.isEmpty ? '' : _sanitized(rawTitle, source);
    final body = _sanitized(rawBody, source);
    final written = _idAttribute.allMatches('$titleHtml$body').length;
    final spelled = ids.length - (titleId.isEmpty ? 0 : 1);
    if (written != spelled) {
      throw StateError(
        '$source renders ${written - spelled} id(s) of its own; the page '
        'spells every heading id itself, so write the heading in markdown',
      );
    }
    final headings = <PageHeading>[];
    for (final node in nodes) {
      final at = _level(node);
      if (at == 2 || at == 3) {
        headings.add((
          level: at!,
          id: _id(node)!,
          text: _unescaped(node.textContent),
        ));
      }
    }
    return RepoMarkdown._(title, titleHtml, titleId, body, ids, headings);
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

  /// The body's `h2` and `h3` headings, in order: what a page's "On this
  /// page" lists ([onThisPage]).
  final List<PageHeading> headings;

  /// An `id` attribute inside a tag. Text cannot match: the allowlist has
  /// escaped every `<` that does not open a tag it keeps.
  static final _idAttribute = RegExp(r'<[A-Za-z][^>]*\sid="');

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

/// A heading a page's table of contents lists: its level, id and text.
typedef PageHeading = ({int level, String id, String text});

/// "On this page": a page's `h2` headings, each with its `h3`s under it, as
/// links, in a `<details>` that is open by default -- a long page's reader
/// sees where things are, and one who knows can fold it away. No script.
/// Empty for a page with fewer than three headings, which needs none.
Component onThisPage(String page, List<PageHeading> headings) {
  if (headings.length < 3) return const Component.empty();
  final items = <Component>[];
  for (var i = 0; i < headings.length; i++) {
    final heading = headings[i];
    if (heading.level != 2 && items.isNotEmpty) continue;
    final children = <PageHeading>[];
    for (var j = i + 1; j < headings.length && headings[j].level > 2; j++) {
      children.add(headings[j]);
    }
    items.add(
      li([
        a(href: '$page#${heading.id}', [Component.text(heading.text)]),
        if (heading.level == 2 && children.isNotEmpty)
          ol([
            for (final child in children)
              li([
                a(href: '$page#${child.id}', [Component.text(child.text)]),
              ]),
          ]),
      ]),
    );
  }
  return details(classes: 'toc', open: true, [
    summary([Component.text('On this page')]),
    nav(attributes: const {'aria-label': 'On this page'}, [ol(items)]),
  ]);
}

/// The table of contents' rules ([onThisPage]), shared by every page that
/// has one.
List<StyleRule> get tocStyles => [
  css('.toc').styles(
    padding: Padding.symmetric(horizontal: 1.rem, vertical: 0.75.rem),
    border: Border.all(color: Brand.line, width: 1.px),
    radius: BorderRadius.circular(0.6.rem),
    fontSize: 0.9.rem,
    raw: const {'max-width': '80ch'},
  ),
  css('.toc summary').styles(
    color: Brand.muted,
    fontFamily: Brand.fontMono,
    fontSize: 0.8.rem,
    cursor: Cursor.pointer,
    raw: const {'letter-spacing': '0.08em', 'text-transform': 'uppercase'},
  ),
  css('.toc ol').styles(
    margin: Margin.only(top: 0.5.rem),
    padding: Padding.only(left: 1.1.rem),
    raw: const {'line-height': '1.55'},
  ),
  css('.toc ol ol').styles(
    margin: Margin.zero,
    fontSize: 0.85.rem,
    raw: const {'list-style': 'circle'},
  ),
  css(
    '.toc a',
  ).styles(color: Brand.body, raw: const {'text-underline-offset': '3px'}),
  // A folded measurement section (`RepoMarkdown._folded`): its heading is
  // the line to tap, marked as one that opens.
  css('.measured-fold').styles(
    margin: Margin.only(top: 0.75.rem),
    border: Border.only(
      bottom: BorderSide(color: Brand.line, width: 1.px),
    ),
  ),
  css('.measured-fold > summary').styles(
    cursor: Cursor.pointer,
    raw: const {'list-style-position': 'outside'},
  ),
  css(
    '.measured-fold > summary > :is(h2, h3)',
  ).styles(display: Display.inline, raw: const {'font-size': '1.05rem'}),
  css(
    '.measured-fold[open] > summary',
  ).styles(margin: Margin.only(bottom: 0.75.rem)),
];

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
  // Inline code in prose, `<|im_start|>user\n<|im_end|>…` or a class name,
  // has no space to break at; it breaks anywhere rather than widen the page
  // on a phone. In a table it stays whole: the table scrolls.
  css(
    '$body p code, $body li code',
  ).styles(raw: const {'overflow-wrap': 'anywhere'}),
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
