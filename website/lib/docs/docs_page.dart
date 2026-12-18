import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../landing/sections/hero.dart';
import '../landing/sections/nav_bar.dart';
import '../landing/sections/site_footer.dart';
import '../repo_markdown.dart';
import '../seo.dart' show kRepositoryUrl;
import '../theme/brand.dart';
import 'docs_index.dart';

/// `/docs/<name>`: `docs/<name>.md`, rendered once at build time; and
/// `/docs/quickstart`, the README's quickstart section ([Quickstart]).
///
/// The file is the page, as `MEASUREMENTS.md` is `/measurements`: its `# `
/// heading is the `<h1>`, every heading carries the id GitHub gives it, and a
/// link between two docs files is a link between two pages here
/// ([RepoMarkdown], [repoHref]). Beside it, every docs page in reading order
/// -- the quickstart first, then [kDocs] -- and at its foot the one before
/// and the one after.
class DocsPage extends StatelessComponent {
  /// The page for [entry], rendered from [markdown], its file.
  DocsPage({
    required this.version,
    required DocsEntry entry,
    required String markdown,
    required this.titles,
    super.key,
  }) : path = entry.path,
       source = entry.source,
       rendered = render(entry, markdown),
       installs = false;

  /// The quickstart, rendered from [readme], README.md as written.
  DocsPage.quickstart({
    required this.version,
    required String readme,
    required this.titles,
    super.key,
  }) : path = Quickstart.path,
       source = Quickstart.source,
       rendered = renderQuickstart(readme),
       installs = true;

  /// The package version, shown in the nav bar.
  final String version;

  /// Where this page is.
  final String path;

  /// The file it renders, for a refusal to name.
  final String source;

  /// The page's text.
  final RepoMarkdown rendered;

  /// Whether a line on installing litetune leads the text: the quickstart
  /// does, because README.md puts its `## Install` section before it and the
  /// page shows the one section. The commands are the hero's
  /// ([Hero.installCommands]); the details are on the reference page.
  final bool installs;

  /// The anchor of *Install in detail* in docs/reference.md.
  static const installDetails = '/docs/reference#install-in-detail';

  /// Every docs page's title by name: each file's `# ` heading
  /// (`project.dart`'s `docsTitles`).
  final Map<String, String> titles;

  /// The page rendered from [markdown].
  static RepoMarkdown render(DocsEntry entry, String markdown) =>
      RepoMarkdown.render(markdown, source: entry.source, page: entry.path);

  /// README.md's quickstart section, its heading as the title.
  static RepoMarkdown renderQuickstart(String readme) => RepoMarkdown.section(
    readme,
    source: Quickstart.source,
    page: Quickstart.path,
    anchor: Quickstart.anchor,
    level: 1,
    elsewhere: kRepositoryUrl,
  );

  /// Every page the nav lists and the pager steps through, as (path, label):
  /// the quickstart, then each file in [kDocs] by its title.
  static List<(String, String)> readingOrder(Map<String, String> titles) => [
    (Quickstart.path, Quickstart.label),
    for (final entry in kDocs) (entry.path, titles[entry.name] ?? entry.name),
  ];

  @override
  Component build(BuildContext context) {
    if (rendered.title.isEmpty) {
      throw StateError('$source does not open with a `# ` title');
    }
    final order = readingOrder(titles);
    final at = order.indexWhere((page) => page.$1 == path);
    final previous = at > 0 ? order[at - 1] : null;
    final next = at + 1 < order.length ? order[at + 1] : null;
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
                for (final (otherPath, label) in order)
                  li([
                    a(
                      href: otherPath,
                      attributes: otherPath == path
                          ? const {'aria-current': 'page'}
                          : null,
                      [Component.text(label)],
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
            if (installs)
              p(classes: 'docs-install', [
                Component.text('First install it: '),
                for (final (i, command) in Hero.installCommands.indexed) ...[
                  if (i > 0) Component.text(' or '),
                  code([Component.text(command)]),
                ],
                Component.text('. Which Python each stage needs: '),
                a(href: installDetails, [Component.text('Install in detail')]),
                Component.text('.'),
              ]),
            div(classes: 'docs-body', [
              Component.text('\n'),
              RawText(rendered.body),
            ]),
            nav(
              classes: 'docs-pager',
              attributes: const {'aria-label': 'Previous and next'},
              [
                if (previous case (final previousPath, final label))
                  a(href: previousPath, classes: 'docs-prev', [
                    span(
                      attributes: const {'aria-hidden': 'true'},
                      [Component.text('← ')],
                    ),
                    Component.text(label),
                  ]),
                if (next case (final nextPath, final label))
                  a(href: nextPath, classes: 'docs-next', [
                    Component.text(label),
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
    css('.docs-install').styles(
      color: Brand.body,
      lineHeight: 1.65.em,
      margin: Margin.zero,
      raw: const {'max-width': '80ch'},
    ),
    css('.docs-install code').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.85.em,
      color: Brand.ink,
      backgroundColor: Brand.surface,
      padding: Padding.symmetric(horizontal: 0.3.rem, vertical: 0.1.rem),
    ),
    css(
      '.docs-install a',
    ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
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
