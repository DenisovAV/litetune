import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../landing/sections/nav_bar.dart';
import '../landing/sections/site_footer.dart';
import '../repo_markdown.dart';
import '../theme/brand.dart';

/// `/measurements`: `MEASUREMENTS.md`, rendered once at build time.
///
/// Rendered here rather than linked to on GitHub for the reason the cards
/// exist at all: a card carries no score, so the reader who wants one is sent
/// to the table with its interval, its sample size and its refusals beside it,
/// and sending them off the site to read it made the numbers feel like
/// somebody else's.
///
/// It also closes a drift this site used to be exposed to. A card named the
/// section it opened as a hand-written anchor, and nothing but a test could
/// tell whether a heading in another file still spelled it that way. The page
/// and the link now come out of one parse of one file: [headingId] spells an
/// id, [renderBody] puts it on the heading, and the card's href is the same
/// string. A section that is renamed takes its link with it.
class MeasurementsPage extends StatelessComponent {
  const MeasurementsPage({
    required this.version,
    required this.markdown,
    super.key,
  });

  /// The package version, shown in the nav bar.
  final String version;

  /// The contents of `MEASUREMENTS.md`.
  final String markdown;

  /// GitHub's own anchor for a heading: lowercased, punctuation dropped,
  /// spaces hyphenated ([githubSlug]).
  ///
  /// Spelled GitHub's way rather than this site's own way because the file is
  /// read in both places -- it is `MEASUREMENTS.md` in the repository as well
  /// as a page here -- and a reader who follows a link from a README to
  /// GitHub and a reader who follows a card to this page should land on the
  /// same section.
  static String headingId(String heading) => githubSlug(heading);

  static RepoMarkdown _rendered(String markdown) => RepoMarkdown.render(
    markdown,
    source: 'MEASUREMENTS.md',
    page: '/measurements',
  );

  /// Every id this page puts on a heading, in order, the title's first.
  ///
  /// What a card's link is checked against: the ids that exist are the ids the
  /// page emits, not the ones a heading in a file might spell.
  static List<String> idsIn(String markdown) => _rendered(markdown).ids;

  /// `MEASUREMENTS.md` without its leading `# ` title, as HTML
  /// ([RepoMarkdown.render]).
  ///
  /// Every heading gets its GitHub id, so a card can open the section that
  /// measured its model, and every link the file writes for GitHub --
  /// `docs/limitations.md#…`, a bare `#…` -- goes where it means on this
  /// site ([repoHref]). Held to the same allowlist the changelog is held to,
  /// and refused the same way: markdown passes raw HTML in its input straight
  /// through, and this file is one a pull request edits.
  static String renderBody(String markdown) => _rendered(markdown).body;

  @override
  Component build(BuildContext context) {
    final rendered = _rendered(markdown);
    return div(classes: 'page', [
      NavBar(version: version),
      main_(classes: 'content', [
        section(classes: 'measurements', [
          // The file's own title has an id on GitHub, and a link may name it.
          h1(id: rendered.titleId, classes: 'measurements-title', [
            Component.text('What was measured, and what it established'),
          ]),
          // The whole file, kept at this address for the links into it from
          // outside the site; on the site each section is read on its
          // model's page or its topic's docs page (`homes.dart`).
          onThisPage('/measurements', [
            for (final heading in rendered.headings)
              if (heading.level == 2) heading,
          ]),
          // See `ChangelogPage.build`: a first child that is whitespace with a
          // newline is how jaspr recognises parsed HTML and stops indenting
          // it, which otherwise rewrites every newline inside a `<pre>`.
          div(classes: 'measurements-body', [
            Component.text('\n'),
            RawText(rendered.body),
          ]),
        ]),
      ]),
      div(classes: 'content', [const SiteFooter()]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.measurements').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.5.rem),
      padding: Padding.symmetric(vertical: 3.rem),
    ),
    css('.measurements-title').styles(
      fontSize: 1.9.rem,
      fontWeight: FontWeight.w600,
      color: Brand.ink,
      raw: const {'line-height': '1.2'},
    ),
    ...repoMarkdownStyles('.measurements-body'),
    ...tocStyles,
    css.media(MediaQuery.screen(maxWidth: 640.px), [
      css('.measurements').styles(padding: Padding.only(top: 1.5.rem)),
      css('.measurements-title').styles(fontSize: 1.5.rem),
    ]),
  ];
}
