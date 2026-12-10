import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// The runtimes that can load what litetune produces.
///
/// Rendered inside the hero rather than as a section of its own: for the
/// audience this page is written for, "which runtime" is part of deciding
/// whether the tool is relevant at all, so it sits above the install line.
///
/// Two entries, one per `convert` subcommand: LiteRT-LM loads the `.litertlm`
/// that `convert litertlm` writes, onnxruntime-genai the folder `convert onnx`
/// writes. The second note names the CPU, CUDA and WebGPU because `convert
/// onnx` writes one folder per execution provider
/// (`onnx_convert.EXECUTION_PROVIDERS`), and `verify` runs a `cpu-*` folder
/// with `--backend cpu` and a `cuda-*` or `webgpu-*` one with `--backend gpu`;
/// it names the eight sizes `onnx_convert.SIZES` accepts (docs/formats.md, *An
/// ONNX folder for onnxruntime-genai*). The `flutter_edge_ai` plugin is
/// deliberately NOT listed here: it embeds LiteRT-LM rather than being a
/// runtime, and it appears under *Where to run it* instead.
class RuntimesStrip extends StatelessComponent {
  const RuntimesStrip({super.key});

  /// Each runtime and the line under its name, in the order they show.
  static const runtimes = [
    ('LiteRT-LM', "Google's on-device LLM runtime"),
    (
      'onnxruntime-genai',
      'Loads, on the CPU, CUDA or WebGPU, the folders convert onnx writes for '
          'Gemma 3 270M/1B, '
          'Qwen3 0.6B/1.7B, Qwen2.5 0.5B/1.5B Instruct, LFM2.5 350M/1.2B Instruct',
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
    // Capped so the onnxruntime-genai note, with its sizes, wraps under its
    // name instead of pushing the strip into one wide row.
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
