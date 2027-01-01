import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../docs/docs_index.dart';
import '../landing/sections/nav_bar.dart';
import '../landing/sections/site_footer.dart';
import '../models/models_page.dart';
import '../theme/brand.dart';

/// `/404.html`: what Firebase Hosting serves, with status 404, for an address
/// the site does not have. Without it Hosting serves its own stock page, which
/// links to firebase.google.com and nowhere on this site.
///
/// The page is rendered like the others so it carries the nav and footer, and
/// it links every page the sitemap lists.
class NotFoundPage extends StatelessComponent {
  const NotFoundPage({
    required this.version,
    this.docsTitles = const {},
    super.key,
  });

  /// The package version, shown in the nav bar.
  final String version;

  /// Each docs page's title by name (`project.dart`'s `docsTitles`), the
  /// label of its link here. A page missing from it is labelled by its name.
  final Map<String, String> docsTitles;

  static const title = 'Page not found — litetune';

  static const heading = 'Page not found';

  /// The pages offered instead, as (path, label). The test holds this to the
  /// routes `main.server.dart` renders.
  static final links = [
    ('/', 'litetune: what it does and how to run it'),
    (ModelsTab.llm.path, 'Language models'),
    (ModelsTab.embeddings.path, 'Embedding models'),
    (ModelsTab.robots.path, 'Robot policies'),
    (ModelsTab.speech.path, 'Speech-to-text models'),
    ('/measurements', 'Measurements'),
    ('/changelog', 'Changelog'),
  ];

  /// [links], then every docs page in reading order.
  List<(String, String)> get allLinks => [
    ...links,
    ('/docs', 'Docs: every page, in reading order'),
    (Quickstart.path, 'Docs: ${Quickstart.label}'),
    for (final entry in kDocs)
      (entry.path, 'Docs: ${docsTitles[entry.name] ?? entry.name}'),
  ];

  @override
  Component build(BuildContext context) {
    return div(classes: 'page', [
      NavBar(version: version),
      main_(classes: 'content', [
        section(classes: 'not-found', [
          h1(classes: 'not-found-title', [Component.text(heading)]),
          p(classes: 'not-found-text', [
            Component.text(
              'Nothing is published at this address. Try one of these:',
            ),
          ]),
          ul(classes: 'not-found-links', [
            for (final (path, label) in allLinks)
              li([
                a(href: path, [Component.text(label)]),
              ]),
          ]),
        ]),
      ]),
      div(classes: 'content', [const SiteFooter()]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.not-found').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.25.rem),
      padding: Padding.symmetric(vertical: 4.rem),
    ),
    css('.not-found-title').styles(
      fontSize: 1.9.rem,
      fontWeight: FontWeight.w600,
      color: Brand.ink,
      margin: Margin.zero,
    ),
    css(
      '.not-found-text',
    ).styles(color: Brand.body, fontSize: 1.05.rem, margin: Margin.zero),
    css('.not-found-links').styles(
      margin: Margin.zero,
      padding: Padding.only(left: 1.25.rem),
      color: Brand.body,
      raw: const {'line-height': '1.9'},
    ),
    css('.not-found-links a').styles(color: Brand.ink),
  ];
}
