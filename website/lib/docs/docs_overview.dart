import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../landing/sections/nav_bar.dart';
import '../landing/sections/quick_start.dart';
import '../landing/sections/site_footer.dart';
import '../repo_markdown.dart';
import '../seo.dart' show kQuickstartDescription, kQuickstartName;
import '../theme/brand.dart';
import 'docs_index.dart';

/// `/docs`: the quickstart, then every docs page in reading order, each with
/// the line README.md's *Docs* list gives it.
///
/// The lines are the README's, read at build time ([summariesIn]), not
/// written here: the README is where a reader on GitHub or PyPI meets the
/// same list, and a second copy is the one that goes stale. The titles are
/// the files' own `# ` headings, as on every docs page.
class DocsOverview extends StatelessComponent {
  const DocsOverview({
    required this.version,
    required this.titles,
    required this.summaries,
    super.key,
  });

  static const path = '/docs';

  static const heading = 'Docs';

  /// The package version, shown in the nav bar.
  final String version;

  /// Each docs page's title by name (`project.dart`'s `docsTitles`).
  final Map<String, String> titles;

  /// Each docs page's line from README.md's *Docs* list, by name, as written
  /// there ([summariesIn]).
  final Map<String, String> summaries;

  /// README.md's *Docs* list: for every bullet that links a file in `docs/`
  /// -- `- [Title](<…>docs/<name>.md): line`, or `- [Title][label]: line`
  /// with `[label]: <…>docs/<name>.md` defined anywhere in the README -- the
  /// line by `<name>`.
  ///
  /// Each line comes back with the README's link reference definitions after
  /// it, so a `[text][label]` inside the line still resolves when the line is
  /// rendered on its own ([renderSummary]); the definitions render as nothing.
  ///
  /// Refused when the section is missing, or a page in [kDocs] has no line
  /// there: the overview would list a page with nothing to say about it, and
  /// the README would be missing a page the site has.
  static Map<String, String> summariesIn(String readme) {
    final start = readme.indexOf('\n## Docs\n');
    if (start < 0) throw StateError('README.md has no `## Docs` section');
    final end = readme.indexOf('\n## ', start + 1);
    final section = readme.substring(start, end < 0 ? readme.length : end);
    final definition = RegExp(
      r'^ {0,3}\[([^\]]+)\]:\s*<?([^\s>]+)>?.*$',
      multiLine: true,
    );
    // Markdown matches labels without regard to case or runs of spaces.
    String label(String text) =>
        text.trim().toLowerCase().replaceAll(RegExp(r'\s+'), ' ');
    final definitions = {
      for (final m in definition.allMatches(readme))
        label(m.group(1)!): m.group(2)!,
    };
    final definitionLines = [
      for (final m in definition.allMatches(readme)) m.group(0)!,
    ].join('\n');
    final bullet = RegExp(
      r'^- \[([^\]]+)\](?:\(([^)\s]+)\)|\[([^\]]*)\])?:\s*(.+?)\s*$',
      multiLine: true,
    );
    // A file in docs/, by path or GitHub URL, or its page on this site.
    final docsFile = RegExp(
      r'(?:(?:^|/)docs/([^/#?]+)\.md|^https://litetune\.dev/docs/([^/#?]+))'
      r'(?:[#?].*)?$',
    );
    final summaries = <String, String>{};
    for (final m in bullet.allMatches(section)) {
      final reference = m.group(3);
      final url =
          m.group(2) ??
          definitions[label(
            reference == null || reference.isEmpty ? m.group(1)! : reference,
          )];
      final match = url == null ? null : docsFile.firstMatch(url);
      final name = match?.group(1) ?? match?.group(2);
      if (name != null) summaries[name] = '${m.group(4)!}\n\n$definitionLines';
    }
    final missing = [
      for (final entry in kDocs)
        if (!summaries.containsKey(entry.name)) entry.source,
    ];
    if (missing.isNotEmpty) {
      throw StateError(
        "README.md's `## Docs` list has no `- [Title](…docs/<name>.md): line` "
        'bullet for ${missing.join(', ')}; /docs lists every page with its line',
      );
    }
    return summaries;
  }

  /// [summary] as inline HTML: rendered as README.md's markdown is, links
  /// rewritten for this site and held to the same allowlist.
  static String renderSummary(String summary) {
    final body = RepoMarkdown.render(
      summary,
      source: 'README.md',
      page: path,
    ).body.trim();
    return body.startsWith('<p>') && body.endsWith('</p>')
        ? body.substring(3, body.length - 4)
        : body;
  }

  @override
  Component build(BuildContext context) {
    final first = kDocs.first;
    return div(classes: 'page', [
      NavBar(version: version),
      main_(classes: 'content', [
        section(classes: 'docs-overview', [
          h1(classes: 'docs-title', [Component.text(heading)]),
          // Pointers only: the quickstart, here and then in the README, then
          // the first page and on down the list.
          p(classes: 'docs-start', [
            Component.text('Where to start: '),
            a(href: Quickstart.path, [Component.text('the quickstart')]),
            Component.text(' (the same section '),
            a(
              href: QuickStart.readmeUrl,
              attributes: const {'target': '_blank', 'rel': 'noopener'},
              [Component.text('in the README')],
            ),
            Component.text('), then '),
            a(href: first.path, [Component.text(titles[first.name]!)]),
            Component.text(' and on down this list.'),
          ]),
          // The quickstart first: it is where the list starts, as it is in
          // the docs nav and the pager.
          ol(classes: 'docs-overview-list', [
            li([
              a(href: Quickstart.path, [Component.text(kQuickstartName)]),
              span(classes: 'docs-overview-summary', [
                Component.text(kQuickstartDescription),
              ]),
            ]),
            for (final entry in kDocs)
              li([
                a(href: entry.path, [Component.text(titles[entry.name]!)]),
                span(classes: 'docs-overview-summary', [
                  Component.text('\n'),
                  RawText(renderSummary(summaries[entry.name]!)),
                ]),
              ]),
          ]),
        ]),
      ]),
      div(classes: 'content', [const SiteFooter()]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.docs-overview').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.5.rem),
      padding: Padding.symmetric(vertical: 3.rem),
      raw: const {'max-width': '80ch'},
    ),
    css(
      '.docs-start',
    ).styles(color: Brand.body, lineHeight: 1.65.em, margin: Margin.zero),
    css(
      '.docs-start a, .docs-overview-list a',
    ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
    css('.docs-overview-list').styles(
      margin: Margin.zero,
      padding: Padding.only(left: 1.5.rem),
      color: Brand.body,
      raw: const {'line-height': '1.65'},
    ),
    css('.docs-overview-list li').styles(margin: Margin.only(bottom: 1.rem)),
    css(
      '.docs-overview-list li > a',
    ).styles(fontWeight: FontWeight.w500, raw: const {'display': 'block'}),
    css('.docs-overview-summary code').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.85.em,
      color: Brand.ink,
      backgroundColor: Brand.surface,
      padding: Padding.symmetric(horizontal: 0.3.rem, vertical: 0.1.rem),
    ),
  ];
}
