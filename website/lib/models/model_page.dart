import 'dart:convert';

import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../landing/sections/nav_bar.dart';
import '../measurements/homes.dart';
import '../measurements/section_homes.dart';
import '../landing/sections/site_footer.dart';
import '../repo_markdown.dart';
import '../theme/brand.dart';
import 'capabilities.dart';
import 'embedding_models.dart';
import 'llm_models.dart';
import 'measured_cards.dart';
import 'model_intros.dart';
import 'model_logos.dart';
import 'models_page.dart';
import 'robot_models.dart';
import 'run_examples.dart';
import 'run_it.dart';
import 'speech_models.dart';

/// One card of `/models` as a page of its own, under its tab:
/// `/models/<slug>`, `/models/embeddings/<slug>`, `/models/robots/<slug>`,
/// `/models/speech/<slug>`.
class ModelPageEntry {
  const ModelPageEntry(this.tab, this.run);

  /// The tab whose card this is.
  final ModelsTab tab;

  /// The run the card and the page describe.
  final MeasuredRun run;

  /// Where the page is ([MeasuredCards.pagePath]).
  String get path => MeasuredCards.pagePath(tab.path, run);

  /// The share image's second line: the formats litetune converts the model
  /// to, as its title names them.
  String get ogFormats =>
      '→ ${[for (final format in run.formats) format.label].join(' / ')}';

  /// What the share image shows, one line each: the name, the formats, the
  /// headline cost, the family label and the note under the rule.
  /// `tool/og_models.py` draws exactly this, nothing else.
  List<String> get ogLines => [
    run.name,
    ogFormats,
    introOf(run).headline,
    ModelFamily.of(run).label,
    'conversion cost against the float $reference',
  ];

  /// What a cost is measured against: the float model, or on the robots tab
  /// the float policy.
  String get reference => tab == ModelsTab.robots ? 'policy' : 'model';

  /// The label's hue on the share image ([Brand.familyColors]).
  String get ogHue => Brand.familyColors[ModelFamily.of(run).name]!;

  /// The share image, `web/images/og/<slug>-<hash>.png`. The hash is of
  /// everything the image is drawn from -- [ogLines], [ogHue] and the drawing
  /// itself ([kOgDrawingSource]) -- so any change names a new file:
  /// `firebase.json` caches images for a year, and a redrawn image under the
  /// old name would not reach anyone who had it. `test/og_images_test.dart`
  /// requires the file.
  String get ogImagePath {
    final input = [...ogLines, ogHue, kOgDrawingSource].join('\n');
    return '/images/og/${run.slug}-${fnv1a(utf8.encode(input))}.png';
  }

  /// The image's alt text: what it says, in a sentence.
  String get ogImageAlt =>
      '${run.name} ${ogFormats.replaceFirst('→', 'to')}: '
      '${introOf(run).headline}, against the float $reference. litetune.';
}

/// The drawing every share image comes out of: FNV-1a of `tool/og_models.py`,
/// `tool/og_fonts.py` and the fonts in `tool/fonts/`, in that order
/// (`ogDrawingFiles`). `test/og_images_test.dart` recomputes it, so a change to
/// the drawing fails until this is updated -- which renames every image.
const String kOgDrawingSource = '0ac85f49';

/// The files [kOgDrawingSource] is the hash of, relative to `website/`.
const List<String> ogDrawingFiles = [
  'tool/og_models.py',
  'tool/og_fonts.py',
  'tool/fonts/IBMPlexMono-Light.ttf',
  'tool/fonts/IBMPlexMono-SemiBold.ttf',
  'tool/fonts/IBMPlexSans[wdth,wght].ttf',
];

/// 32-bit FNV-1a of [bytes], as eight hex digits.
String fnv1a(List<int> bytes) {
  var hash = 0x811c9dc5;
  for (final byte in bytes) {
    hash = ((hash ^ byte) * 0x01000193) & 0xffffffff;
  }
  return hash.toRadixString(16).padLeft(8, '0');
}

/// Every model page, in the tabs' order and each tab's card order.
final List<ModelPageEntry> kModelPages = [
  for (final run in LlmModels.measured) ModelPageEntry(ModelsTab.llm, run),
  for (final run in EmbeddingModels.measured)
    ModelPageEntry(ModelsTab.embeddings, run),
  for (final run in RobotModels.measured) ModelPageEntry(ModelsTab.robots, run),
  for (final run in SpeechModels.measured)
    ModelPageEntry(ModelsTab.speech, run),
];

/// `/models/<slug>`: what the card's panel says about a model, and under it
/// the section of `MEASUREMENTS.md` that measured it.
///
/// The card carries no score, and its panel none either (`llm_models.dart`
/// says why); this page is where a reader who followed the card finds the
/// numbers. It opens with what the checkpoint's own card and `config.json`
/// say about the model, then a table of what litetune measured, one row per
/// measurement ([kModelIntros]). Those rows are copied, so
/// `test/model_intros_test.dart` checks every cell against the section of
/// `MEASUREMENTS.md` the row links to. Under them the measuring sections
/// themselves are cut out of `MEASUREMENTS.md` at build time
/// ([RepoMarkdown.section]) with every value, interval and refusal as written
/// there, their headings carrying the ids they have on `/measurements`. A
/// section that measured several checkpoints shows them all, as
/// `/measurements` does: a table cut down to one row would be a second copy
/// with its context gone.
class ModelPage extends StatelessComponent {
  const ModelPage({
    required this.version,
    required this.entry,
    required this.heading,
    required this.measurements,
    required this.readme,
    super.key,
  });

  /// The package version, shown in the nav bar.
  final String version;

  /// Which model.
  final ModelPageEntry entry;

  /// The page's `<h1>`: its title without the site name (`seo.dart`'s
  /// `modelPageHeading`).
  final String heading;

  /// `MEASUREMENTS.md`, as written.
  final String measurements;

  /// README.md, as written: its *Language models* table is where the page's
  /// capability block comes from ([capabilitiesOf]).
  final String readme;

  /// Every section of `MEASUREMENTS.md` that measured [run], newest first
  /// ([sectionsForModel]), each heading an `<h2>` under the page's `<h1>`,
  /// with the id it has on `/measurements`. A link into the file goes to
  /// this page where the page shows its section, and else to the page that
  /// does ([MeasurementsHomes.hrefFrom]).
  static RepoMarkdown sections(MeasuredRun run, String measurements) {
    final homes = MeasurementsHomes.of(measurements);
    return RepoMarkdown.sections(
      measurements,
      source: 'MEASUREMENTS.md',
      page: '/measurements',
      anchors: sectionsForModel(run.slug),
      level: 2,
      fold: true,
      relink: (href) =>
          homes.relink(href, (id) => homes.hrefFrom(run.slug, id)),
    );
  }

  /// The ids of the page's own headings, which no section of
  /// `MEASUREMENTS.md` may take.
  static const ownIds = [
    'about-the-model',
    'with-litetune',
    'run-it',
    'measured',
  ];

  /// The card's scorer and sample, for a page alone: a card's "the same 600
  /// held-out rows" means the rows the cards share, which a page does not
  /// show beside another.
  static String measuredHow(MeasuredRun run) =>
      run.how.replaceFirst('the same ', '');

  /// An intro's text with each `` `x` `` as code, the way the measurements
  /// below it show a recipe or a file name.
  static List<Component> introComponents(String text) => [
    for (final (i, part) in text.split('`').indexed)
      if (part.isNotEmpty)
        i.isOdd ? code([Component.text(part)]) : Component.text(part),
  ];

  static const _newTab = {'target': '_blank', 'rel': 'noopener'};

  /// The cost table's column headings.
  static List<String> costColumns(String reference) => [
    'Runtime, device',
    'Precision',
    'Float $reference',
    'Cost against float',
    'In plain words',
  ];

  /// [task]'s rows as a table, each row's runtime linking the section of
  /// `/measurements` its numbers come from.
  /// It scrolls inside its own box where the page is too narrow for it, as
  /// the section's tables do.
  static Component costTable(
    MeasuredTask task, {
    required String reference,
    required String Function(String anchor) hrefOf,
  }) => div(classes: 'model-page-costs-scroll', [
    table(classes: 'model-page-costs', [
      thead([
        tr([
          for (final heading in costColumns(reference))
            th(attributes: const {'scope': 'col'}, [Component.text(heading)]),
        ]),
      ]),
      tbody([
        for (final row in task.rows)
          tr([
            for (final (i, cell) in [
              [
                a(href: hrefOf(row.source), [Component.text(row.runtime)]),
              ],
              introComponents(row.precision),
              [Component.text(row.float)],
              [Component.text(row.cost)],
              [Component.text(row.verdict.label)],
            ].indexed)
              // On a phone each row is a block of its own, every cell
              // labelled by its column (`data-label`, read by the CSS).
              td(attributes: {'data-label': costColumns(reference)[i]}, cell),
          ]),
      ]),
    ]),
  ]);

  @override
  Component build(BuildContext context) {
    final run = entry.run;
    final intro = introOf(run);
    final homes = MeasurementsHomes.of(measurements);
    String hrefOf(String anchor) => homes.hrefFrom(run.slug, anchor);
    final rendered = sections(run, measurements);
    final capabilities = capabilitiesOf(run, readme);
    final shown = sectionsForModel(run.slug).toSet();
    // A row whose section this page does not show (Gemma 4 E4B's, measured
    // in the Bolt section): the page names where it was measured.
    final elsewhere = <String>{
      for (final task in intro.tasks)
        for (final row in task.rows)
          if (!shown.contains(homes.section(row.source)))
            homes.section(row.source),
    };
    final hasExamples = !kNoRunExample.contains(run.slug);
    final toc = <PageHeading>[
      (level: 2, id: 'with-litetune', text: 'What litetune does with it'),
      if (hasExamples) (level: 2, id: 'run-it', text: RunIt.title),
      (level: 2, id: 'measured', text: 'What litetune measured'),
      // The sections only: each is folded, and what is inside it shows
      // when it is opened.
      for (final heading in rendered.headings)
        if (heading.level == 2) heading,
    ];
    return div(classes: 'page', [
      NavBar(version: version),
      main_(classes: 'content', [
        article(classes: 'model-page', [
          p(classes: 'model-page-up', [
            a(href: entry.tab.path, [
              span(
                attributes: const {'aria-hidden': 'true'},
                [Component.text('← ')],
              ),
              Component.text('Models: ${entry.tab.label}'),
            ]),
          ]),
          ModelFamily.of(run).tag(),
          h1(classes: 'model-page-title', [Component.text(heading)]),
          // On a wide screen the logo and the facts are a column beside the
          // description, as Hugging Face's sidebar is; on a phone they come
          // first, under the title.
          div(classes: 'model-page-intro', [
            aside(classes: 'model-page-aside', [
              div(classes: 'model-page-maker', [
                ModelLogo.of(run).image(classes: 'model-page-logo'),
                // The image's alt text says the same to a screen reader, and
                // a wordmark already spells the name. The family's name is
                // the label above the title; the maker's is not, and is
                // shown where it differs.
                if (!ModelLogo.of(run).isWordmark &&
                    ModelLogo.of(run).name != ModelFamily.of(run).label)
                  span(
                    attributes: const {'aria-hidden': 'true'},
                    [Component.text(ModelLogo.of(run).name)],
                  ),
              ]),
              dl(classes: 'model-page-facts', [
                dt([
                  Component.text('The model takes'),
                  ...ModelType.arrow('and'),
                  Component.text('gives'),
                ]),
                dd(ModelType.takesAndGivesComponents(run)),
                dt([Component.text('Checkpoint')]),
                dd(classes: 'model-page-id', [Component.text(run.hubId)]),
                if (run.revision case final revision?) ...[
                  dt([Component.text('Revision')]),
                  dd(classes: 'model-page-id', [Component.text(revision)]),
                ],
                dt([Component.text('litetune converts it to')]),
                dd([
                  Component.text(
                    [for (final format in run.formats) format.label].join(', '),
                  ),
                ]),
                if (run.runtimes.isNotEmpty) ...[
                  dt([Component.text('Where it has run')]),
                  dd(classes: 'model-page-runs', whereItHasRun(run, hrefOf)),
                ],
              ]),
            ]),
            div(classes: 'model-page-about', [
              h2(id: 'about-the-model', classes: 'model-page-heading', [
                Component.text('About the model'),
              ]),
              p(classes: 'model-page-what', [
                ...introComponents(intro.about),
                Component.text(' Licence: '),
                a(href: intro.licence.link, attributes: _newTab, [
                  Component.text(intro.licence.name),
                ]),
                Component.text('. Model card: '),
                a(
                  href: 'https://huggingface.co/${run.hubId}',
                  attributes: _newTab,
                  [Component.text(run.hubId)],
                ),
                Component.text('.'),
              ]),
            ]),
          ]),
          onThisPage(entry.path, toc),
          h2(id: 'with-litetune', classes: 'model-page-heading', [
            Component.text('What litetune does with it'),
          ]),
          dl(classes: 'model-page-facts model-page-can', [
            for (final row in capabilities.rows) ...[
              dt([Component.text(row.label)]),
              dd([
                ...introComponents(row.value),
                if (row.link case final link?) ...[
                  Component.text(' '),
                  a(href: link, classes: 'model-page-more', [
                    Component.text('docs'),
                  ]),
                ],
              ]),
            ],
          ]),
          p(
            classes: 'model-page-task',
            introComponents(capabilities.commandsNote),
          ),
          div(classes: 'model-page-commands', [
            pre([
              code([Component.text(capabilities.commands)]),
            ]),
          ]),
          // `/models/<slug>#run-it` is the address other sites link.
          if (hasExamples) ...[
            h2(id: 'run-it', classes: 'model-page-heading', [
              Component.text(RunIt.title),
            ]),
            RunIt(run: run),
          ],
          h2(id: 'measured', classes: 'model-page-heading', [
            Component.text('What litetune measured'),
          ]),
          div(classes: 'model-page-measured', [
            for (final task in intro.tasks) ...[
              p(classes: 'model-page-task', introComponents(task.text)),
              costTable(task, reference: entry.reference, hrefOf: hrefOf),
            ],
          ]),
          for (final section in elsewhere)
            p(classes: 'model-page-source', [
              Component.text('Rows above that link '),
              a(href: hrefOf(section), [
                Component.text(homes.titleOf(section)),
              ]),
              Component.text(
                ' were measured there, beside the checkpoint that section is '
                'about; it is read on that model\'s page.',
              ),
            ]),
          p(classes: 'model-page-source', [
            Component.text(
              'Below, every section of the measurements that measured this '
              'checkpoint (${measuredHow(run)}), newest first, as it is '
              'written there.',
            ),
          ]),
          // See `ChangelogPage.build`: a first child that is whitespace with a
          // newline is how jaspr recognises parsed HTML and stops indenting
          // it, which otherwise rewrites every newline inside a `<pre>`.
          div(classes: 'model-page-body', [
            Component.text('\n'),
            RawText(rendered.body),
          ]),
          // Opens a folded section a link points into (`RepoMarkdown._folded`).
          const script(src: '/open-target.js', defer: true),
          p(classes: 'model-page-source', [
            a(href: entry.tab.path, [
              Component.text('Every card under ${entry.tab.label}'),
            ]),
          ]),
        ]),
      ]),
      div(classes: 'content', [const SiteFooter()]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.model-page').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.25.rem),
      padding: Padding.symmetric(vertical: 3.rem),
      raw: const {'min-width': '0'},
    ),
    css('.model-page-up').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.85.rem,
      margin: Margin.zero,
    ),
    css(
      '.model-page-up a, .model-page-source a, .model-page-facts a',
    ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
    css('.model-page-title').styles(
      fontSize: 1.9.rem,
      fontWeight: FontWeight.w600,
      color: Brand.ink,
      margin: Margin.zero,
      raw: const {'line-height': '1.2'},
    ),
    css('.model-page-what').styles(
      color: Brand.body,
      fontSize: 1.05.rem,
      margin: Margin.zero,
      // A checkpoint id such as `nvidia/gr00t17-lerobot-libero_spatial-640`
      // has no space to break at; it breaks anywhere rather than widen the
      // page on a phone.
      raw: const {
        'line-height': '1.65',
        'max-width': '62ch',
        'overflow-wrap': 'anywhere',
      },
    ),
    css('.model-page-what code').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.85.em,
      color: Brand.ink,
      backgroundColor: Brand.surface,
      padding: Padding.symmetric(horizontal: 0.3.rem, vertical: 0.1.rem),
    ),
    css('.model-page-heading').styles(
      fontSize: 1.25.rem,
      fontWeight: FontWeight.w600,
      color: Brand.ink,
      raw: const {'margin': '0.75rem 0 0'},
    ),
    css('.model-page-task').styles(
      color: Brand.body,
      margin: Margin.zero,
      raw: const {'line-height': '1.65', 'max-width': '62ch'},
    ),
    css(
      '.model-page-task code, .model-page-costs code',
    ).styles(fontFamily: Brand.fontMono, fontSize: 0.85.em, color: Brand.ink),
    css('.model-page-facts').styles(
      display: Display.grid,
      gap: Gap(row: 0.4.rem, column: 1.5.rem),
      margin: Margin.zero,
      fontSize: 0.95.rem,
      raw: const {'grid-template-columns': 'max-content 1fr'},
    ),
    css('.model-page-intro').styles(
      display: Display.grid,
      gap: Gap(row: 1.25.rem, column: 3.rem),
      raw: const {
        'grid-template-columns': 'minmax(0, 1fr) 17rem',
        'align-items': 'start',
      },
    ),
    css('.model-page-about').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.25.rem),
      raw: const {'grid-column': '1', 'grid-row': '1', 'min-width': '0'},
    ),
    // The column beside the description: the logo, then the facts, one under
    // the other, as on a Hugging Face model card's sidebar.
    css('.model-page-aside').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.rem),
      padding: Padding.all(1.1.rem),
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.6.rem),
      raw: const {'grid-column': '2', 'grid-row': '1', 'min-width': '0'},
    ),
    css('.model-page-maker').styles(
      display: Display.flex,
      alignItems: AlignItems.center,
      gap: Gap.all(0.7.rem),
      color: Brand.ink,
      fontWeight: FontWeight.w500,
    ),
    css('.model-page-logo').styles(
      raw: const {
        'height': '2rem',
        'width': 'auto',
        'max-width': '100%',
        'align-self': 'flex-start',
        'border-radius': '0.4rem',
      },
    ),
    css(
      '.model-page-aside .model-page-facts',
    ).styles(raw: const {'grid-template-columns': '1fr', 'row-gap': '0.15rem'}),
    css(
      '.model-page-aside .model-page-facts dd',
    ).styles(margin: Margin.only(bottom: 0.55.rem)),
    css('.model-page-facts dt').styles(color: Brand.muted),
    css('.model-page-facts dd').styles(color: Brand.body, margin: Margin.zero),
    css('.model-page-id').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.9.rem,
      raw: const {'overflow-wrap': 'anywhere'},
    ),
    css('.model-page-source').styles(
      color: Brand.muted,
      fontSize: 0.9.rem,
      margin: Margin.zero,
      raw: const {'line-height': '1.55'},
    ),
    ...repoMarkdownStyles('.model-page-body'),
    ...repoMarkdownStyles('.model-page-commands'),
    ...tocStyles,
    css('.model-page-can').styles(
      raw: const {'grid-template-columns': 'max-content minmax(0, 1fr)'},
    ),
    css(
      '.model-page-can code',
    ).styles(fontFamily: Brand.fontMono, fontSize: 0.85.em, color: Brand.ink),
    css('.model-page-more').styles(
      color: Brand.muted,
      fontSize: 0.85.rem,
      raw: const {'text-underline-offset': '3px'},
    ),
    css('.model-page-runs').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.2.rem),
    ),
    css('.model-page-runs .ran-on-runtime').styles(color: Brand.muted),
    // The measured costs are tables of the same kind as the section's, so
    // they scroll and read the same way.
    ...repoMarkdownStyles('.model-page-measured'),
    css('.model-page-measured').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.75.rem),
      raw: const {'max-width': '100%'},
    ),
    css('.model-page-measured table').styles(
      margin: Margin.only(bottom: 0.75.rem),
      raw: const {'width': '100%', 'display': 'table'},
    ),
    css(
      '.model-page-costs-scroll',
    ).styles(raw: const {'overflow-x': 'auto', 'max-width': '100%'}),
    // The runtime and the precision are the long cells; they wrap so the
    // cost and its verdict stay on screen beside them.
    css(
      '.model-page-costs td:first-child',
    ).styles(raw: const {'white-space': 'normal', 'min-width': '12rem'}),
    css(
      '.model-page-costs td:nth-child(2)',
    ).styles(raw: const {'white-space': 'normal', 'min-width': '10rem'}),
    css(
      '.model-page-costs td code',
    ).styles(raw: const {'overflow-wrap': 'anywhere'}),
    // Too narrow for two columns: the column comes first, under the title.
    css.media(MediaQuery.screen(maxWidth: 860.px), [
      css(
        '.model-page-intro',
      ).styles(raw: const {'grid-template-columns': 'minmax(0, 1fr)'}),
      css(
        '.model-page-aside, .model-page-about',
      ).styles(raw: const {'grid-column': 'auto', 'grid-row': 'auto'}),
    ]),
    css.media(MediaQuery.screen(maxWidth: 640.px), [
      css('.model-page-costs thead').styles(display: Display.none),
      css(
        '.model-page-costs, .model-page-costs tbody, .model-page-costs tr, '
        '.model-page-costs td',
      ).styles(raw: const {'display': 'block', 'width': '100%'}),
      css('.model-page-costs tr').styles(
        margin: Margin.only(bottom: 0.75.rem),
        raw: const {'border': '1px solid var(--lt-line)'},
      ),
      css('.model-page-costs td').styles(
        raw: const {
          'border': 'none',
          'white-space': 'normal',
          'min-width': '0',
          'padding': '0.05rem 0.6rem',
          'line-height': '1.4',
        },
      ),
      css('.model-page-costs tr').styles(raw: const {'padding': '0.4rem 0'}),
      // The runtime heads its block; it needs no label.
      css(
        '.model-page-costs td:first-child::before',
      ).styles(raw: const {'content': 'none'}),
      css('.model-page-costs td::before').styles(
        color: Brand.muted,
        raw: const {'content': 'attr(data-label) ": "'},
      ),
      css('.model-page').styles(padding: Padding.only(top: 1.5.rem)),
      css('.model-page-title').styles(fontSize: 1.5.rem),
      css(
        '.model-page-facts',
      ).styles(raw: const {'grid-template-columns': '1fr'}),
      css('.model-page-facts dd').styles(margin: Margin.only(bottom: 0.4.rem)),
    ]),
  ];
}
