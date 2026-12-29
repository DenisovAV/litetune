import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';
import 'runtimes.dart';

/// The first screen: one descriptive sentence, where to start, the runtimes,
/// how to install it.
///
/// The headline is the owner's wording (2026-12-09). It names no file format
/// and no runtime -- the runtimes strip right under it names both, LiteRT-LM
/// and onnxruntime-genai -- because a proper noun is one a reader either knows
/// or does not, and a sentence that opens with one loses everybody in the
/// second group. It names form factors rather than operating systems for the
/// same reason.
///
/// "phones, laptops, boards and robots" says where the converted file can
/// run, not what it does: LiteRT-LM is native on Android, iOS, macOS, Linux
/// and Windows, and a robot or an embedded board is a Linux box. It is not
/// the robot-action task (a robot policy, docs/tasks.md, *Robot actions*),
/// and not where anything was measured -- the Platforms row and the models
/// page carry that, each with its own qualifier. "a whole model or
/// a small LoRA file on a shared base" is `convert litertlm` and `convert
/// litertlm --for-base`; "on CPU, GPU and NPU" is what `verify --backend`
/// takes, the NPU for a file `convert litertlm --npu` compiled.
///
/// The browser is deliberately not in the list. In flutter_edge_ai web is a
/// preview that applies no LoRA file to a .litertlm, Google's JavaScript API
/// is an early preview, and litetune has run a file in neither. Naming it up here
/// beside four that work would be the overclaim the qualifier below exists to
/// prevent. It moves up when it works.
class Hero extends StatelessComponent {
  const Hero({super.key});

  static const description =
      'litetune fine-tunes small language models on your data, converts them '
      'to run on phones, laptops, boards and robots — a whole model or a '
      'small LoRA file on a shared base — and checks the converted model '
      'against the one it came from, on CPU, GPU and NPU.';

  /// README, *Install*, its stage table: every stage runs on Python 3.12 to
  /// 3.14 but two, which stop at 3.13 -- `verify` in LIBERO's simulator
  /// (`mujoco==3.3.7`) and SmolVLA's `convert litertlm --npu QCS8275`
  /// (`npu-vla`, `numpy==2.2.6`). `convert litertlm` of an LLM, of
  /// bge-small-en-v1.5 or of a Whisper needs Linux x86_64 or an Apple Silicon
  /// Mac and does not run on Windows, since litert-converter 0.6.0 has no
  /// Windows wheel. Nor does a robot policy's `convert litertlm`, any GR00T N1.7
  /// or π0.5 stage but `prepare`, or `verify` in LIBERO, and SmolVLA's other stages have
  /// not been run there (README, *Install*; docs/reference.md, *Windows*).
  static const compatibility =
      'Apache-2.0 · Python 3.12–3.14 (LIBERO and --npu QCS8275: 3.12–3.13) · '
      'Linux '
      'x86_64 and Apple Silicon macOS · Windows except convert litertlm of '
      'an LLM, bge-small-en-v1.5 or a Whisper, and robot policies';

  /// The two calls to action under the headline: where to start, and which
  /// models it takes. The quickstart is README.md's own section
  /// (`docs_index.dart`, `Quickstart`), the models the cards of `/models`.
  static const actions = [
    ('Quickstart', '/docs/quickstart'),
    ('Supported models', '/models'),
  ];

  /// The two ways to install it. `/llms.txt` lists the same commands.
  static const installCommands = [
    'pip install litetune',
    'brew install DenisovAV/tap/litetune',
  ];

  /// The LoRA-file picture: one base model installed once, a small LoRA file
  /// tuned on the user's data and swapped on the device. The owner's own
  /// artwork (2400×1350).
  static const loraPicturePath = '/images/lora-one-base.png';
  static const loraPictureAlt =
      'A base model is installed on the phone once; your data is fine-tuned '
      'into a small LoRA file that the app swaps at any time, and new data '
      'from the device goes back into the next fine-tune.';

  /// The robot-policy picture: recorded robot demonstrations fine-tune a
  /// policy, convert turns it into LiteRT or ONNX files, verify runs each in a
  /// simulator paired with the float policy, and the file runs on the robot's
  /// CPU or GPU, drawn as a humanoid, a robot dog and a robot arm. The owner's
  /// own artwork (2400×1350), saved as RGB like the LoRA picture. The alt text
  /// says what the picture shows and what litetune does, nothing more.
  static const vlaPicturePath = '/images/vla-flow-2.png';
  static const vlaPictureAlt =
      'Robot demonstrations fine-tune a policy; litetune converts it to LiteRT '
      'and ONNX and verifies each file in simulation, paired with the float '
      'model; the file runs on the robot, drawn as a humanoid, a robot dog and '
      'a robot arm.';

  @override
  Component build(BuildContext context) {
    return section(classes: 'hero', [
      h1(classes: 'hero-h1', [Component.text(description)]),
      div(classes: 'hero-actions', [
        for (final (i, (label, href)) in actions.indexed)
          a(
            classes: i == 0 ? 'hero-action hero-action-primary' : 'hero-action',
            href: href,
            [Component.text(label)],
          ),
      ]),
      const RuntimesStrip(),
      div(classes: 'hero-install-row', [
        for (final command in installCommands)
          div(classes: 'install', [
            span(classes: 'install-prompt', [Component.text(r'$')]),
            span(classes: 'install-cmd', [Component.text(command)]),
          ]),
      ]),
      p(classes: 'hero-meta', [Component.text(compatibility)]),
    ]);
  }

  /// The two pictures, the LoRA file on a shared base and the robot policy's
  /// path, shown under the quick start rather than on the first screen: the
  /// first screen says what it is and where to start.
  static Component pictures() => section(classes: 'hero-pictures', [
    figure(classes: 'hero-demo', [
      img(src: loraPicturePath, alt: loraPictureAlt, width: 2400, height: 1350),
    ]),
    figure(classes: 'hero-demo', [
      img(src: vlaPicturePath, alt: vlaPictureAlt, width: 2400, height: 1350),
    ]),
  ]);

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
    css('.hero-actions').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(0.9.rem),
    ),
    css('.hero-action').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.95.rem,
      color: Brand.ink,
      padding: Padding.symmetric(vertical: 0.7.rem, horizontal: 1.2.rem),
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.5.rem),
      raw: const {'text-decoration': 'none'},
    ),
    css('.hero-action:hover').styles(
      border: Border.all(color: Brand.muted, width: 1.px),
    ),
    css('.hero-action-primary').styles(
      color: Brand.bg,
      backgroundColor: Brand.ink,
      border: Border.all(color: Brand.ink, width: 1.px),
    ),
    css('.hero-pictures').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(2.25.rem),
      padding: Padding.only(top: 4.5.rem),
    ),
    css('.hero-demo').styles(margin: Margin.zero),
    // width and height stay on the element so the browser reserves the box
    // before the picture arrives; CSS scales it down on narrow screens.
    css('.hero-demo img').styles(
      display: Display.block,
      width: 100.percent,
      height: Unit.auto,
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.5.rem),
      raw: const {'max-width': '1028px'},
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
