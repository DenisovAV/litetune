import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';
import 'runtimes.dart';

/// The first screen: one descriptive sentence, the runtimes, how to install it.
///
/// The headline names no file format on purpose — that is a proper noun a
/// reader either knows or does not, and a sentence that opens with one loses
/// everybody in the second group. It names the two runtimes, LiteRT-LM and
/// onnxruntime-genai, as README's opening and `kSummary` do, but not first.
/// The details follow immediately, in blocks that are labelled and skimmable.
///
/// It names form factors rather than operating systems for the same reason,
/// and it names four rather than one because "a phone", which is what this
/// line used to say, contradicted the Platforms row two screens down: the
/// runtime is native on Android, iOS, macOS, Linux and Windows, and a robot
/// or an embedded board is a Linux box. This is a claim about where the file
/// can run, not about where anything was measured -- the Platforms row and
/// the Measured row carry that, each with its own qualifier.
///
/// The browser is deliberately not in the list. Web is a text-only preview
/// with no function calling and no LoRA, so the model a reader has just been
/// told how to fine-tune is the one case it cannot run. Naming it up here
/// beside four that work would be the overclaim the qualifier below exists to
/// prevent. It moves up when it works.
class Hero extends StatelessComponent {
  const Hero({super.key});

  static const description =
      'litetune fine-tunes a small language model, converts it into a file '
      'that runs through LiteRT-LM on supported native devices — phone, '
      'desktop, embedded board, robot — or into a folder onnxruntime-genai '
      'loads, and checks that the converted model still does the job.';

  /// README, *Install*: Python 3.10–3.12; `convert onnx` and `verify` of its
  /// folders need 3.11 or newer, and 3.11–3.12 is where both run (convert
  /// goes to 3.14, verify to 3.12 or 3.13 on Linux x86_64 -- the README has
  /// the ceilings); an LLM's `convert litertlm` needs Linux x86_64 or an Apple
  /// Silicon Mac, and is the one stage Windows does not run.
  static const compatibility =
      'Apache-2.0 · Python 3.10–3.12 (ONNX: 3.11–3.12) · Linux x86_64 and '
      'Apple Silicon macOS · Windows except an LLM\'s convert litertlm · '
      'alpha';

  /// A recorded run of litetune 0.9.1, the same file the README shows. The
  /// name carries the version because `firebase.json` caches images as
  /// immutable for a year: a new recording needs a new name.
  static const demoPath = '/images/litetune-0.9.1-demo.gif';
  static const demoWidth = 1028;
  static const demoHeight = 686;
  static const demoAlt =
      'Terminal recording: litetune prepare, tune, convert and verify on '
      'google/gemma-3-270m-it, ending with the converted model checked '
      'against the float model.';
  static const demoCaption =
      'A real run of litetune 0.9.1 on an Apple M5 Pro: google/gemma-3-270m-it, '
      'LoRA, 2,800 banking77 rows to train on and 200 held out. The commands '
      'ran for nine and a half minutes; the recording cuts every pause to 1.5 s.';

  /// The two ways to install it. `/llms.txt` lists the same commands.
  static const installCommands = [
    'pip install litetune',
    'brew install DenisovAV/tap/litetune',
  ];

  @override
  Component build(BuildContext context) {
    return section(classes: 'hero', [
      h1(classes: 'hero-h1', [Component.text(description)]),
      const RuntimesStrip(),
      div(classes: 'hero-install-row', [
        for (final command in installCommands)
          div(classes: 'install', [
            span(classes: 'install-prompt', [Component.text(r'$')]),
            span(classes: 'install-cmd', [Component.text(command)]),
          ]),
      ]),
      p(classes: 'hero-meta', [Component.text(compatibility)]),
      figure(classes: 'hero-demo', [
        img(src: demoPath, alt: demoAlt, width: demoWidth, height: demoHeight),
        figcaption([Component.text(demoCaption)]),
      ]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.hero').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(2.25.rem),
      padding: Padding.only(top: 4.rem, bottom: 1.rem),
    ),
    // Light weight at a large size: the sentence is long, and at 400 it would
    // read as a wall rather than as an opening line.
    css('.hero-h1').styles(
      fontFamily: Brand.fontSans,
      fontSize: 2.5.rem,
      fontWeight: FontWeight.w300,
      letterSpacing: (-0.022).em,
      lineHeight: 1.4.em,
      color: Brand.ink,
      raw: const {'max-width': '60ch'},
      margin: Margin.zero,
    ),
    css('.hero-install-row').styles(
      display: Display.flex,
      alignItems: AlignItems.center,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(1.75.rem),
    ),
    // Both install methods get the same box. An earlier revision boxed pip and
    // left Homebrew as plain text beside it, meaning it as primary-vs-secondary;
    // it read as two unrelated elements instead. Neither is more correct than
    // the other, so neither is styled as if it were.
    css('.install').styles(
      display: Display.inlineFlex,
      alignItems: AlignItems.center,
      fontFamily: Brand.fontMono,
      fontSize: 0.95.rem,
      color: Brand.ink,
      padding: Padding.symmetric(vertical: 0.9.rem, horizontal: 1.35.rem),
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.5.rem),
    ),
    // The prompt is decoration, not part of the command: excluding it from
    // selection means a drag across the box copies something runnable.
    // A leading space inside the command span collapses under HTML whitespace
    // rules and rendered as `\$pip`. The gap is a margin so it cannot be
    // swallowed, and the prompt stays out of a selection so that dragging
    // across the box copies something runnable.
    css('.install-prompt').styles(
      color: Brand.muted,
      userSelect: UserSelect.none,
      margin: Margin.only(right: 0.5.rem),
    ),
    css('.hero-meta').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.8.rem,
      color: Brand.muted,
      margin: Margin.zero,
    ),
    css('.hero-demo').styles(margin: Margin.zero),
    // width and height stay on the element so the browser reserves the box
    // before the GIF arrives; CSS scales it down on narrow screens.
    css('.hero-demo img').styles(
      display: Display.block,
      width: 100.percent,
      height: Unit.auto,
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.5.rem),
      raw: const {'max-width': '1028px'},
    ),
    css('.hero-demo figcaption').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.8.rem,
      color: Brand.muted,
      margin: Margin.only(top: 0.6.rem),
    ),
    StyleRule.media(
      query: MediaQuery.screen(maxWidth: 768.px),
      styles: [
        css('.hero').styles(
          padding: Padding.only(top: 2.5.rem, bottom: 0.5.rem),
        ),
        css('.hero-h1').styles(fontSize: 1.65.rem, lineHeight: 1.42.em),
      ],
    ),
  ];
}
