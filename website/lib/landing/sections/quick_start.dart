import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// The README's classifier example, as text a reader can copy and a search
/// engine can read.
///
/// Copied, not paraphrased: `test/seo_test.dart` requires every command line
/// of [commands] to be a line of README.md, and every comment to begin one, so
/// a flag renamed there fails the site's tests instead of leaving this block
/// quietly wrong. The example is four of the five commands; `bundle`, the
/// fifth, packages a model with the tools it is called with, and the docs show
/// it on a tool-calling model (`docs/formats.md`, *A tool-calling model, and the
/// bundle step*), which is where [bundleStepPath] sends the reader.
class QuickStart extends StatelessComponent {
  const QuickStart({super.key});

  static const heading = 'How to fine-tune a model for LiteRT-LM';

  /// The example in the README, under the heading it has there.
  static const readmeUrl =
      'https://github.com/DenisovAV/litetune#from-your-data-to-a-shippable-bundle';

  /// The fifth command, `bundle`, on the docs page that walks through it.
  static const bundleStepPath =
      '/docs/formats#a-tool-calling-model-and-the-bundle-step';

  /// README, *A classifier: text in, one label out*, and the caption of its
  /// recording ("google/gemma-3-270m-it, LoRA, 2,800 banking77 rows"). Leaving
  /// out `--method` is a full fine-tune: `full` is `tune`'s default
  /// (`tune.METHODS`). `int8` and `int4` are precision names `--recipe` takes
  /// (`recipes.ALIASES`); under `convert litertlm` an `int4` is GPTQ's,
  /// calibrated by default on the training split `tune` recorded (`convert
  /// litertlm --calibration-data`'s help).
  static const intro =
      'The README\'s example, prepare → tune → convert → verify: a classifier '
      'that takes a customer\'s message and answers one of 77 intent labels, '
      'as in banking77. google/gemma-3-270m-it is fine-tuned with LoRA (leave '
      'out --method for a full fine-tune, the default), converted to a '
      '.litertlm file at int8 and at int4, and compared with the float model '
      'on the held-out split, scored exact-text because its targets are '
      'strings.';

  static const commands = [
    '# 1. Validate and split the data: a fifth is held out and never trained on.',
    r'litetune prepare --data raw.jsonl --output-dir data --context-length 512 \',
    '                 --tokenizer google/gemma-3-270m-it',
    '',
    '# 2. Fine-tune with LoRA. Chooses CUDA, then MPS on a Mac, then CPU.',
    '#    On a CPU add --dtype float32: on the one CPU measured, bfloat16 ran single-threaded.',
    "#    The prompts are bare text, so the runtime applies the model's chat template.",
    r'litetune tune --model google/gemma-3-270m-it --data data/train.jsonl \',
    '              --output-dir tuned --method lora --prompt-mode runtime_rendered',
    '',
    '# 3. Convert at two precisions: int8, and int4 by GPTQ on the training rows.',
    r'litetune convert litertlm --model tuned/model --output-dir artifacts \',
    '                 --recipe int8 --recipe int4',
    '',
    '# 4. Compare a converted model with the float model it came from.',
    '#    Take <name> from the path step 3 prints for that precision.',
    r'litetune verify --model artifacts/int8/<name>.litertlm \',
    '                --reference tuned/model --data data/heldout.jsonl',
  ];

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text(heading)]),
      div(classes: 'quick', [
        p(classes: 'quick-intro', [Component.text(intro)]),
        pre(classes: 'quick-code', [
          code([Component.text(commands.join('\n'))]),
        ]),
        p(classes: 'quick-more', [
          a(
            href: readmeUrl,
            attributes: const {'target': '_blank', 'rel': 'noopener'},
            [Component.text('The example in the README')],
          ),
          Component.text(' · '),
          a(href: bundleStepPath, [
            Component.text('The fifth step, bundle, on a tool-calling model'),
          ]),
        ]),
      ]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.quick').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.rem),
      // `min-width: 0` so the code block scrolls inside the column instead of
      // widening it: a flex item's minimum width is its content's by default.
      raw: const {'max-width': '62ch', 'min-width': '0'},
    ),
    css('.quick-intro').styles(
      color: Brand.body,
      fontSize: 1.rem,
      lineHeight: 1.6.em,
      margin: Margin.zero,
    ),
    css('.quick-code').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.8.rem,
      lineHeight: 1.6.em,
      color: Brand.ink,
      padding: Padding.all(1.rem),
      margin: Margin.zero,
      backgroundColor: Brand.surface,
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.6.rem),
      overflow: Overflow.auto,
    ),
    css('.quick-code code').styles(fontFamily: Brand.fontMono),
    css('.quick-more').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.85.rem,
      margin: Margin.zero,
    ),
    css(
      '.quick-more a',
    ).styles(color: Brand.ink, raw: const {'text-underline-offset': '3px'}),
  ];
}
