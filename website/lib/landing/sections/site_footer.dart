import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../docs/docs_index.dart';
import '../../docs/docs_overview.dart';
import '../../seo.dart';
import '../../theme/brand.dart';

class SiteFooter extends StatelessComponent {
  const SiteFooter({super.key});

  @override
  Component build(BuildContext context) {
    return footer(classes: 'foot', [
      // On its own row above the links, on every page that has this footer.
      div(classes: 'foot-star', [
        span([Component.text('Like litetune?')]),
        a(
          href: kRepositoryUrl,
          classes: 'foot-star-link',
          attributes: const {'target': '_blank', 'rel': 'noopener'},
          [
            span(
              attributes: const {'aria-hidden': 'true'},
              [Component.text('★ ')],
            ),
            Component.text('Star it on GitHub'),
          ],
        ),
      ]),
      div(classes: 'foot-left', [
        div(classes: 'wordmark foot-wordmark', [
          span(classes: 'wordmark-lite', [Component.text('lite')]),
          span(classes: 'wordmark-tune', [Component.text('tune')]),
        ]),
        div(classes: 'foot-credit', [
          a(
            href: 'https://sashadenisov.dev',
            attributes: const {'target': '_blank', 'rel': 'noopener'},
            [Component.text('Sasha Denisov')],
          ),
          Component.text(' · Apache-2.0'),
        ]),
      ]),
      nav(classes: 'nav-links foot-links', [
        a(href: Quickstart.path, [Component.text(Quickstart.label)]),
        a(href: DocsOverview.path, [Component.text('Docs')]),
        a(href: '/models', [Component.text('Models')]),
        a(href: '/changelog', [Component.text('Changelog')]),
        _link('https://github.com/DenisovAV/litetune', 'GitHub'),
        _link('https://pypi.org/project/litetune/', 'PyPI'),
      ]),
    ]);
  }

  static Component _link(String href, String label) => a(
    href: href,
    attributes: const {'target': '_blank', 'rel': 'noopener'},
    [Component.text(label)],
  );

  @css
  static List<StyleRule> get styles => [
    css('.foot').styles(
      display: Display.flex,
      alignItems: AlignItems.end,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(2.rem),
      padding: Padding.only(top: 2.25.rem, bottom: 3.5.rem),
      border: Border.only(
        top: BorderSide(
          color: Brand.line,
          width: 1.px,
          style: BorderStyle.solid,
        ),
      ),
    ),
    css('.foot-star').styles(
      display: Display.flex,
      alignItems: AlignItems.center,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(1.rem),
      width: 100.percent,
      fontSize: 1.05.rem,
    ),
    css('.foot-star-link').styles(
      display: Display.inlineBlock,
      padding: Padding.symmetric(horizontal: 1.rem, vertical: 0.55.rem),
      border: Border.all(
        color: Brand.ink,
        width: 1.px,
        style: BorderStyle.solid,
      ),
      radius: BorderRadius.circular(6.px),
      color: Brand.ink,
      textDecoration: TextDecoration.none,
      fontSize: 0.95.rem,
    ),
    css(
      '.foot-star-link:hover',
    ).styles(backgroundColor: Brand.ink, color: Brand.bg),
    css('.foot-left').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.6.rem),
    ),
    css('.foot-wordmark').styles(fontSize: 1.15.rem),
    css('.foot-credit').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.78.rem,
      color: Brand.muted,
    ),
    // The name is the only link in the footer that is not a project resource,
    // so it is underlined rather than left to look like plain text.
    css('.foot-credit a').styles(
      color: Brand.muted,
      raw: const {
        'text-decoration': 'underline',
        'text-underline-offset': '2px',
      },
    ),
    css('.foot-credit a:hover').styles(color: Brand.ink),
    css('.foot-links').styles(margin: Margin.only(left: Unit.auto)),
  ];
}
