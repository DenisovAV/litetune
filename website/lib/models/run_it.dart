import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../repo_markdown.dart';
import '../theme/brand.dart';
import 'measured_cards.dart';
import 'run_examples.dart';

/// *Run it in your app* on a model page: the programs of [runFormatsOf],
/// under their format and language.
///
/// The HTML has every program, one under another with a heading each, and
/// reads whole without JavaScript. `web/run-tabs.js` turns the formats and the
/// languages into tabs, and gives each block a copy button. `?lang=<name>` in
/// the page's address opens a language ([RunLanguage.name]), `?format=<name>`
/// a format ([formatParameter]).
class RunIt extends StatelessComponent {
  const RunIt({required this.run, super.key});

  /// The model.
  final MeasuredRun run;

  /// The section's heading and its line in *On this page*.
  static const title = 'Run it in your app';

  /// What `?format=` calls [format].
  static String formatParameter(ModelFormat format) => switch (format) {
    ModelFormat.litertLm => 'litertlm',
    ModelFormat.litert => 'tflite',
    ModelFormat.onnx => 'onnx',
  };

  /// [text] with each `` `x` `` as code.
  static List<Component> _prose(String text) => [
    for (final (i, part) in text.split('`').indexed)
      if (part.isNotEmpty)
        i.isOdd ? code([Component.text(part)]) : Component.text(part),
  ];

  static Component _block(RunBlock block, String label) => pre(
    attributes: {'data-copy': label},
    [
      code(classes: 'language-${block.syntax}', [Component.text(block.code)]),
    ],
  );

  @override
  Component build(BuildContext context) {
    final formats = runFormatsOf(run);
    return div(classes: 'run-it', [
      for (final entry in formats)
        div(
          classes: 'run-format',
          attributes: {
            'data-tab': formatParameter(entry.format),
            'data-label': entry.label,
          },
          [
            h3([Component.text(entry.label)]),
            p(classes: 'model-page-task', _prose(entry.says)),
            if (entry.get case final get?)
              _block((syntax: 'bash', code: get), 'the download command')
            else
              p(
                classes: 'model-page-task',
                _prose(
                  'The path is the one '
                  '`convert ${entry.format == ModelFormat.onnx ? 'onnx' : 'litertlm'}` '
                  'printed.',
                ),
              ),
            div(classes: 'run-languages', [
              for (final example in entry.examples)
                div(
                  classes: 'run-language',
                  attributes: {
                    'data-tab': example.language.name,
                    'data-label': example.language.label,
                  },
                  [
                    h4([Component.text(example.language.label)]),
                    _block(example.install, 'the setup'),
                    _block(example.code, 'the code'),
                  ],
                ),
            ]),
          ],
        ),
      // Not deferred: it runs as soon as the section is parsed, so the page
      // does not show every program first and then fold them.
      const script(src: '/run-tabs.js'),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    ...repoMarkdownStyles('.run-it'),
    css('#run-it').styles(raw: const {'scroll-margin-top': '1rem'}),
    css('.run-it').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.rem),
      raw: const {'min-width': '0', 'max-width': '100%'},
    ),
    css('.run-it pre').styles(
      margin: Margin.only(top: 0.75.rem, bottom: 0.px),
    ),
    css('.run-it h3, .run-it h4').styles(margin: Margin.only(top: 0.75.rem)),
    css('.run-it [hidden]').styles(display: Display.none),
    css(
      '.run-format .model-page-task',
    ).styles(raw: const {'margin': '0.75rem 0 0'}),
    css('.run-languages').styles(margin: Margin.only(top: 1.rem)),
    // The tabs `run-tabs.js` makes, in the shape of the `/models` switch.
    css('.run-tabs').styles(
      display: Display.flex,
      fontFamily: Brand.fontMono,
      fontSize: 0.85.rem,
      raw: const {'flex-wrap': 'wrap', 'gap': '0.25rem'},
    ),
    css('.run-tab').styles(
      padding: Padding.symmetric(horizontal: 0.85.rem, vertical: 0.4.rem),
      color: Brand.muted,
      cursor: Cursor.pointer,
      raw: const {
        'font': 'inherit',
        'background': 'none',
        'border': '1px solid transparent',
        'border-radius': '999px',
      },
    ),
    css('.run-tab:hover').styles(color: Brand.ink),
    css('.run-tab[aria-selected="true"]').styles(
      backgroundColor: Brand.surface,
      color: Brand.ink,
      raw: const {'border-color': 'var(--lt-muted)'},
    ),
    css('.run-tab:focus-visible, .run-copy:focus-visible').styles(
      raw: const {
        'outline': '2px solid var(--lt-ink)',
        'outline-offset': '2px',
      },
    ),
    css(
      '.run-block',
    ).styles(position: Position.relative(), raw: const {'min-width': '0'}),
    css('.run-copy').styles(
      position: Position.absolute(top: 0.5.rem, right: 0.5.rem),
      padding: Padding.symmetric(horizontal: 0.6.rem, vertical: 0.25.rem),
      color: Brand.body,
      backgroundColor: Brand.bg,
      cursor: Cursor.pointer,
      fontFamily: Brand.fontMono,
      fontSize: 0.75.rem,
      raw: const {
        'border': '1px solid var(--lt-line)',
        'border-radius': '0.4rem',
      },
    ),
    // What the button did, for a screen reader.
    css('.run-said').styles(
      raw: const {
        'position': 'absolute',
        'width': '1px',
        'height': '1px',
        'overflow': 'hidden',
        'clip-path': 'inset(50%)',
      },
    ),
    css('.run-copy:hover').styles(color: Brand.ink),
    // Room for the button over the first line.
    css('.run-block pre').styles(padding: Padding.only(top: 2.4.rem)),
  ];
}
