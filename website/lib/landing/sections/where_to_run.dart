import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// Places a reader can take the artifact once litetune has produced it.
///
/// This exists because the pipeline's output is a file, and a file is not a
/// demo: without somewhere to load it, "runs on a phone" stays an assertion.
///
/// LiteRT-LM first, onnxruntime-genai after: the `.litertlm` is the primary
/// output (owner, 2026-12-09). Each card says only what a source shows, and
/// none carries a number (the cards rule; numbers are on /measurements):
/// - flutter_edge_ai, litertlm_dart: docs/apps.md and docs/formats.md, *LoRA
///   files on one base* (the backport, the Dart program and the phone);
///   flutter_edge_ai's README (2.8.0) for its `.litertlm` engine,
///   flutter_edge_ai_litertlm, and web as a preview;
/// - the Python package: Google's Python guide (`litert-lm-api`, the four
///   operating systems) and `envs.RUNTIME`, the wheel verify runs;
/// - the C API: the v0.20.1 release's `litert_lm_c_api-1.1.0.zip` (libraries
///   for Android, Linux, macOS and Windows, and the headers, `engine.h` among
///   them) and MEASUREMENTS.md, *Through the C API in LiteRT-LM's release*.
///   The link is the v0.20.1 tag: v0.20.2 carries no C API archive, and its
///   notes say the archives remain on v0.20.1;
/// - C++, Kotlin, Swift and the web: Google's guides, and the status each has
///   in the "Supported Language APIs" table of LiteRT-LM's README (v0.20.1)
///   and in the LiteRT-LM overview: C++ and Kotlin stable, Swift and
///   JavaScript (web) an early preview. The JavaScript guide loads a
///   `.litertlm` through `@litert-lm/core`; the build guide runs one through
///   the C++ engine's `litert_lm_main`. No LoRA claim on any of the four, and
///   none was run;
/// - the CLI: Google's CLI guide (Linux, macOS, Windows, Android, Raspberry
///   Pi) and the `litert-lm` package `envs.RUNTIME` installs, whose `litert-lm
///   run --help` gives `litert-lm run ./model.litertlm`;
/// - Gallery: its README (Google Play, App Store, a macOS download; "load your
///   own custom models");
/// - onnxruntime-genai and flutter_edge_ai_onnx: docs/formats.md, *An ONNX
///   folder for onnxruntime-genai*, and flutter_edge_ai_onnx's README (a model
///   is a directory; its bundled ORT-GenAI runtime is CPU-only).
class WhereToRun extends StatelessComponent {
  const WhereToRun({super.key});

  /// flutter_edge_ai's site (the plugin was flutter_gemma). fluttergemma.dev,
  /// which this used to link, answers with a 301 to this address.
  static const flutterEdgeAiUrl = 'https://flutteredge.ai';

  static const galleryNote =
      "Google's Android, iOS and macOS app for running local models on the "
      'device. Import the file to try it without writing an app first.';

  /// Where a `.litertlm`, or a LoRA file with its base, runs.
  static const liteRt = <({String name, String href, String note})>[
    (
      name: 'flutter_edge_ai',
      href: flutterEdgeAiUrl,
      note:
          'Formerly flutter_gemma. A Flutter plugin whose .litertlm engine, '
          'flutter_edge_ai_litertlm, runs the file through the LiteRT-LM C '
          'API on five native platforms, and on the web as a preview. The '
          'same package also does embeddings and RAG.',
    ),
    (
      name: 'litertlm_dart',
      href: 'https://pub.dev/packages/litertlm_dart',
      note:
          'Dart bindings to the LiteRT-LM C API, the layer flutter_edge_ai '
          'runs on, for a Flutter app or a plain Dart program. Its native '
          'libraries carry a backport that applies a LoRA file to its base; '
          'litetune has run that in a Dart program on a Mac and in a Flutter '
          'app on a phone.',
    ),
    (
      name: 'LiteRT-LM for Python',
      href: 'https://developers.google.com/edge/litert-lm/python',
      note:
          "Google's package, litert-lm-api, for Linux, macOS, Windows and "
          'Android, and the runtime litetune verify runs: a .litertlm on the '
          'CPU or the GPU, a LoRA file attached to its base, and '
          'EmbeddingGemma 2 files through its embedding engine.',
    ),
    (
      name: 'LiteRT-LM C API',
      href: 'https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.20.1',
      note:
          "Prebuilt libraries and C headers in LiteRT-LM's v0.20.1 release, "
          "for Android, Linux, macOS and Windows, to link into a native app. "
          "On a Mac's CPU and GPU the release library applied a LoRA file to "
          'its base as the Python package does; litetune has not run the '
          "other platforms' libraries.",
    ),
    (
      name: 'LiteRT-LM for C++',
      href: 'https://developers.google.com/edge/litert-lm/cpp',
      note:
          "Google's cross-platform C++ API, built from LiteRT-LM's source, "
          "stable by Google's own label. Not yet run with a file litetune "
          'wrote.',
    ),
    (
      name: 'LiteRT-LM for Kotlin',
      href: 'https://developers.google.com/edge/litert-lm/android',
      note:
          "Google's Kotlin API on Maven: litertlm-android for Android apps, "
          'litertlm-jvm for the JVM on Linux, macOS and Windows. '
          "litetune's docs say how to serve a tool-calling model through it "
          'the way it was measured.',
    ),
    (
      name: 'LiteRT-LM for Swift',
      href: 'https://developers.google.com/edge/litert-lm/swift',
      note:
          "Google's Swift API for iOS and macOS apps, an early preview by "
          "Google's own label. Not yet run with a file litetune wrote.",
    ),
    (
      name: 'LiteRT-LM for the web',
      href: 'https://developers.google.com/edge/litert-lm/js',
      note:
          "Google's JavaScript API, @litert-lm/core, which loads a .litertlm "
          "in the browser; an early preview by Google's own label. Not yet "
          'run with a file litetune wrote.',
    ),
    (
      name: 'LiteRT-LM CLI',
      href: 'https://developers.google.com/edge/litert-lm/cli',
      note:
          "Google's litert-lm command, which runs a .litertlm from a terminal "
          'without writing code: litert-lm run and the file. It comes with '
          'the litert-lm package litetune verify installs.',
    ),
    (
      name: 'Google AI Edge Gallery',
      href: 'https://github.com/google-ai-edge/gallery',
      note: galleryNote,
    ),
  ];

  /// Where a folder `convert onnx` wrote runs.
  static const onnx = <({String name, String href, String note})>[
    (
      name: 'ONNX Runtime GenAI',
      href: 'https://github.com/microsoft/onnxruntime-genai',
      note:
          "Microsoft's runtime for generative ONNX models. It opens a folder "
          'convert onnx wrote on the execution provider the folder was built '
          'for, the CPU, CUDA or WebGPU, and its Python packages are what '
          'litetune verify runs.',
    ),
    (
      name: 'flutter_edge_ai_onnx',
      href: 'https://pub.dev/packages/flutter_edge_ai_onnx',
      note:
          "flutter_edge_ai's ONNX engine, which loads an ONNX Runtime GenAI "
          'folder. Its bundled runtime is CPU-only, so a cpu-* folder is the '
          'one to give it. No folder litetune wrote has been run in it yet.',
    ),
  ];

  static const liteRtHeading =
      'A .litertlm, or a LoRA file on its base: LiteRT-LM';
  static const onnxHeading = 'An ONNX folder: ONNX Runtime GenAI';

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text('Where to run it')]),
      // One column beside the label, as the other rows have: `.row` is a
      // flex row, so the groups go in one child.
      div(classes: 'where-groups', [
        for (final (heading, places) in [
          (liteRtHeading, liteRt),
          (onnxHeading, onnx),
        ]) ...[
          h3(classes: 'cards-heading', [Component.text(heading)]),
          div(classes: 'cards', [
            for (final place in places)
              _card(href: place.href, name: place.name, note: place.note),
          ]),
        ],
      ]),
    ]);
  }

  static Component _card({
    required String href,
    required String name,
    required String note,
  }) => a(
    href: href,
    classes: 'card',
    attributes: const {'target': '_blank', 'rel': 'noopener'},
    [
      div(classes: 'card-name', [Component.text(name)]),
      div(classes: 'card-note', [Component.text(note)]),
    ],
  );

  @css
  static List<StyleRule> get styles => [
    css('.where-groups').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      raw: const {'width': '100%', 'max-width': '62ch', 'min-width': '0'},
    ),
    css(
      '.cards-heading:first-child',
    ).styles(margin: Margin.only(top: Unit.zero)),
    css('.cards-heading').styles(
      fontSize: 0.95.rem,
      color: Brand.body,
      margin: Margin.only(top: 1.5.rem, bottom: 0.9.rem),
      raw: const {'font-weight': '400'},
    ),
    css('.cards').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(1.25.rem),
      raw: const {'max-width': '62ch'},
    ),
    css('.card').styles(
      // Grows to share the row, but never narrower than a readable card — so
      // the cards reflow to one column on a phone without a media query.
      flex: const Flex(grow: 1, shrink: 1, basis: Unit.pixels(240)),
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.6.rem),
      padding: Padding.all(1.4.rem),
      backgroundColor: Brand.surface,
      border: Border.all(color: Brand.line, width: 1.px),
      radius: BorderRadius.circular(0.6.rem),
      textDecoration: TextDecoration.none,
    ),
    css('.card:hover').styles(
      border: Border.all(color: Brand.muted, width: 1.px),
    ),
    css('.card-name').styles(
      fontFamily: Brand.fontMono,
      fontSize: 1.05.rem,
      letterSpacing: (-0.02).em,
      color: Brand.ink,
    ),
    css(
      '.card-note',
    ).styles(fontSize: 0.9.rem, lineHeight: 1.55.em, color: Brand.muted),
  ];
}
