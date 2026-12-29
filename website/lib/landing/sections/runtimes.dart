import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// The runtimes that can load what litetune produces.
///
/// Rendered inside the hero rather than as a section of its own: for the
/// audience this page is written for, "which runtime" is part of deciding
/// whether the tool is relevant at all, so it sits above the install line.
///
/// Four entries. A language model's two, one per `convert` subcommand:
/// LiteRT-LM loads the `.litertlm` that `convert litertlm` writes, ONNX
/// Runtime GenAI (the `onnxruntime-genai` package) the folder `convert onnx`
/// writes. A robot policy's two: LiteRT's CompiledModel loads the
/// `model.tflite` `convert litertlm` writes for it, ONNX Runtime the
/// `model.onnx` of `convert onnx` (docs/formats.md, *A VLA policy*), as it
/// does bge-small-en-v1.5's `model.onnx` (docs/models.md, *bge-small-en-v1.5*). LiteRT
/// also runs a Whisper's `model.tflite` files (docs/formats.md, *A Whisper*). Each note
/// is one short line of the same shape; which sizes, providers and recipes
/// each takes is under *Output formats* and on /docs/formats. The `flutter_edge_ai` plugin is
/// deliberately NOT listed here: it embeds LiteRT-LM rather than being a
/// runtime, and it appears under *Where to run it* instead.
class RuntimesStrip extends StatelessComponent {
  const RuntimesStrip({super.key});

  /// Each runtime and the line under its name, in the order they show.
  static const runtimes = [
    ('LiteRT-LM', "Google's on-device LLM runtime"),
    ('ONNX Runtime GenAI', "Microsoft's on-device LLM runtime"),
    ('LiteRT', "Google's on-device runtime, for a Whisper or a robot policy"),
    (
      'ONNX Runtime',
      "Microsoft's runtime, for a robot policy or an embedding graph",
    ),
  ];

  @override
  Component build(BuildContext context) {
    return div(classes: 'runtimes', [
      h2(classes: 'label', [Component.text('Supported runtimes')]),
      div(classes: 'runtimes-list', [
        for (final (name, note) in runtimes)
          div(classes: 'runtime', [
            div(classes: 'runtime-name', [Component.text(name)]),
            div(classes: 'runtime-note', [Component.text(note)]),
          ]),
      ]),
    ]);
  }

  @css
  static List<StyleRule> get styles => [
    css('.runtimes').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(1.25.rem),
      padding: Padding.symmetric(vertical: 1.75.rem),
      border: Border.symmetric(
        vertical: BorderSide(
          color: Brand.line,
          width: 1.px,
          style: BorderStyle.solid,
        ),
      ),
    ),
    css('.runtimes-list').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(4.5.rem),
    ),
    css('.runtime').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.55.rem),
    ),
    css('.runtime-name').styles(
      fontFamily: Brand.fontMono,
      fontSize: 1.9.rem,
      fontWeight: FontWeight.w400,
      letterSpacing: (-0.035).em,
      lineHeight: 1.em,
      color: Brand.ink,
    ),
    // Capped so a longer note wraps under its name instead of pushing the
    // strip into one wide row.
    css('.runtime-note').styles(
      fontSize: 0.9.rem,
      color: Brand.muted,
      lineHeight: 1.5.em,
      raw: const {'max-width': '36ch'},
    ),
    StyleRule.media(
      query: MediaQuery.screen(maxWidth: 640.px),
      styles: [css('.runtime-name').styles(fontSize: 1.5.rem)],
    ),
  ];
}
