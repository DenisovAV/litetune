import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../landing/sections/nav_bar.dart';
import '../landing/sections/site_footer.dart';
import '../repo_markdown.dart';
import '../theme/brand.dart';
import 'docs_index.dart';

/// `/docs/<name>`: `docs/<name>.md`, rendered once at build time.
///
/// The file is the page, as `MEASUREMENTS.md` is `/measurements`: its `# `
/// heading is the `<h1>`, every heading carries the id GitHub gives it, and a
/// link between two docs files is a link between two pages here
/// ([RepoMarkdown], [repoHref]). Beside it, every docs page in reading order,
/// and at its foot the one before and the one after.
class DocsPage extends StatelessComponent {
  const DocsPage({
    required this.version,
    required this.entry,
    required this.markdown,
    required this.titles,
    super.key,
  });

  /// The package version, shown in the nav bar.
  final String version;

  /// Which page this is.
  final DocsEntry entry;

  /// The contents of `docs/<name>.md`.
  final String markdown;

  /// Every docs page's title by name: each file's `# ` heading
  /// (`project.dart`'s `docsTitles`).
  final Map<String, String> titles;

  /// The page rendered from [markdown].
  static RepoMarkdown render(DocsEntry entry, String markdown) =>
      RepoMarkdown.render(markdown, source: entry.source, page: entry.path);

  String _title(DocsEntry other) => titles[other.name] ?? other.name;

  @override
  Component build(BuildContext context) {
    final rendered = render(entry, markdown);
    if (rendered.title.isEmpty) {
      throw StateError('${entry.source} does not open with a `# ` title');
    }
    final at = kDocs.indexWhere((other) => other.name == entry.name);
    final previous = at > 0 ? kDocs[at - 1] : null;
    final next = at + 1 < kDocs.length ? kDocs[at + 1] : null;
    return div(classes: 'page', [
      NavBar(version: version),
      main_(classes: 'content', [
        div(classes: 'docs', [
          nav(
            classes: 'docs-nav',
            attributes: const {'aria-label': 'Docs'},
            [
              p(classes: 'docs-nav-label', [
                a(href: '/docs', [Component.text('Docs')]),
              ]),
              ol([
                for (final other in kDocs)
                  li([
                    a(
                      href: other.path,
                      attributes: other.name == entry.name
                          ? const {'aria-current': 'page'}
                          : null,
                      [Component.text(_title(other))],
                    ),
                  ]),
              ]),
            ],
          ),
          article(classes: 'docs-article', [
            h1(id: rendered.titleId, classes: 'docs-title', [
              RawText(rendered.titleHtml),
            ]),
            // See `ChangelogPage.build`: a first child that is whitespace with
            // a newline is how jaspr recognises parsed HTML and stops
            // indenting it, which otherwise rewrites every newline inside a
            // `<pre>`.
            div(classes: 'docs-body', [
              Component.text('\n'),
              RawText(rendered.body),
            ]),
            nav(
              classes: 'docs-pager',
              attributes: const {'aria-label': 'Previous and next'},
              [
                if (previous != null)
                  a(href: previous.path, classes: 'docs-prev', [
                    span(
                      attributes: const {'aria-hidden': 'true'},
                      [Component.text('← ')],
                    ),
                    Component.text(_title(previous)),
                  ]),
                if (next != null)
                  a(href: next.path, classes: 'docs-next', [
                    Component.text(_title(next)),
                    span(
                      attributes: const {'aria-hidden': 'true'},
                      [Component.text(' →')],
                    ),
                  ]),
              ],
            ),
          ]),
        ]),
      ]),
      div(classes: 'content', [const SiteFooter()]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    // The nav is a column beside the text on a wide screen, and above it on a
    // narrow one; the text keeps the 80ch measure `/measurements` has.
    css('.docs').styles(
      display: Display.flex,
      gap: Gap.all(3.5.rem),
      alignItems: AlignItems.start,
      padding: Padding.symmetric(vertical: 3.rem),
    ),
    css('.docs-nav').styles(
      width: 14.rem,
      flex: const Flex(shrink: 0),
      fontFamily: Brand.fontMono,
      fontSize: 0.8.rem,
      raw: const {'position': 'sticky', 'top': '1.5rem'},
    ),
    css('.docs-nav-label').styles(
      fontSize: 0.72.rem,
      letterSpacing: 0.12.em,
      textTransform: TextTransform.upperCase,
      color: Brand.muted,
      margin: Margin.only(top: Unit.zero, bottom: 0.8.rem),
    ),
    css('.docs-nav ol').styles(
      margin: Margin.zero,
      padding: Padding.zero,
      raw: const {'list-style': 'none', 'line-height': '1.5'},
    ),
    css('.docs-nav li').styles(margin: Margin.only(bottom: 0.6.rem)),
    css(
      '.docs-nav a',
    ).styles(color: Brand.muted, textDecoration: TextDecoration.none),
    css('.docs-nav a:hover').styles(color: Brand.ink),
    css(
      '.docs-nav a[aria-current="page"]',
    ).styles(color: Brand.ink, fontWeight: FontWeight.w600),
    css('.docs-article').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.5.rem),
      raw: const {'min-width': '0', 'flex': '1'},
    ),
    css('.docs-title').styles(
      fontSize: 1.9.rem,
      fontWeight: FontWeight.w600,
      color: Brand.ink,
      margin: Margin.zero,
      raw: const {'line-height': '1.2'},
    ),
    css('.docs-title code').styles(fontFamily: Brand.fontMono),
    ...repoMarkdownStyles('.docs-body'),
    css('.docs-pager').styles(
      display: Display.flex,
      justifyContent: JustifyContent.spaceBetween,
      gap: Gap.all(1.5.rem),
      padding: Padding.only(top: 1.5.rem),
      fontFamily: Brand.fontMono,
      fontSize: 0.85.rem,
      border: Border.only(
        top: BorderSide(
          color: Brand.line,
          width: 1.px,
          style: BorderStyle.solid,
        ),
      ),
      raw: const {'max-width': '80ch'},
    ),
    css(
      '.docs-pager a',
    ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
    css('.docs-next').styles(margin: Margin.only(left: Unit.auto)),
    css.media(MediaQuery.screen(maxWidth: 900.px), [
      css('.docs').styles(
        flexDirection: FlexDirection.column,
        alignItems: AlignItems.stretch,
        gap: Gap.all(1.5.rem),
        padding: Padding.only(top: 1.5.rem),
      ),
      css('.docs-nav').styles(
        width: Unit.auto,
        padding: Padding.only(bottom: 1.rem),
        border: Border.only(
          bottom: BorderSide(
            color: Brand.line,
            width: 1.px,
            style: BorderStyle.solid,
          ),
        ),
        raw: const {'position': 'static'},
      ),
      css('.docs-title').styles(fontSize: 1.5.rem),
    ]),
  ];
}
