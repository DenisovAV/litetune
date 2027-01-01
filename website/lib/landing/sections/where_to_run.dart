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
///   flutter_edge_ai_litertlm, and web as a preview; docs/formats.md, *A
///   Whisper*, for flutter_edge_ai_speech, whose Whisper profile calls the
///   two signatures of a Whisper's LiteRT graph;
/// - the Python package: Google's Python guide (`litert-lm-api`, the four
///   operating systems) and `envs.RUNTIME`, the wheel verify runs;
/// - the C API: the v0.21.0 release's `litert_lm_c_api-1.2.0.zip` (libraries
///   for Android, Linux, macOS and Windows, and the headers, `engine.h` among
///   them), which the model pages' C++ programs ran on. Its LoRA call is
///   `litert_lm_session_config_set_lora_path` in `engine.h`, and the run is
///   MEASUREMENTS.md, *Through the C API in LiteRT-LM's release*;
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
/// One card: what it is, and a link to each runtime's own page.
typedef Place = ({String name, String note, List<(String, String)> links});

class WhereToRun extends StatelessComponent {
  const WhereToRun({super.key});

  /// flutter_edge_ai's site (the plugin was flutter_gemma). fluttergemma.dev,
  /// which this used to link, answers with a 301 to this address.
  static const flutterEdgeAiUrl = 'https://flutteredge.ai';

  static const galleryNote =
      "Google's Android, iOS and macOS app for running local models on the "
      'device. Import the file to try it without writing an app first.';

  static const _ortGenAi = 'https://github.com/microsoft/onnxruntime-genai';

  /// The places, grouped by how a reader reaches them: Flutter and Dart,
  /// a language API, or no code at all. A card names every runtime it covers
  /// and links each, LiteRT-LM first. ONNX Runtime GenAI's APIs are its
  /// README's table: Python, C#, C/C++ and Java on Linux, Windows, Mac and
  /// Android, Objective-C on iOS. The libraries, the headers and the Java
  /// jar are in its v0.20.0 release, which the model pages' programs ran on.
  static const groups = <({String heading, List<Place> places})>[
    (
      heading: 'Flutter and Dart',
      places: [
        (
          name: 'flutter_edge_ai',
          note:
              'Formerly flutter_gemma. A Flutter plugin that runs a .litertlm '
              'through LiteRT-LM on five native platforms, and an ONNX folder '
              'through ONNX Runtime GenAI on the CPU. Its speech package\'s '
              "Whisper profile calls the two signatures a Whisper's LiteRT "
              'graph has.',
          links: [
            ('flutter_edge_ai', flutterEdgeAiUrl),
            ('ONNX engine', 'https://pub.dev/packages/flutter_edge_ai_onnx'),
            (
              'Speech engine',
              'https://pub.dev/packages/flutter_edge_ai_speech',
            ),
          ],
        ),
        (
          name: 'litertlm_dart',
          note:
              'Dart bindings to the LiteRT-LM C API, for a Flutter app or a '
              'plain Dart program. Its libraries apply a LoRA file to its base.',
          links: [('pub.dev', 'https://pub.dev/packages/litertlm_dart')],
        ),
      ],
    ),
    (
      heading: 'Language APIs',
      places: [
        (
          name: 'Python',
          note:
              'litert-lm-api and onnxruntime-genai, the two runtimes litetune '
              'verify runs a language model on, a LoRA file on its base '
              'included.',
          links: [
            (
              'LiteRT-LM',
              'https://developers.google.com/edge/litert-lm/python',
            ),
            ('ONNX Runtime GenAI', _ortGenAi),
          ],
        ),
        (
          name: 'C and C++',
          note:
              "LiteRT-LM's C API, prebuilt in its v0.21.0 release, which "
              "takes a LoRA file, and its C++ API; ONNX Runtime GenAI's "
              'C/C++ API, prebuilt in its v0.20.0 release.',
          links: [
            (
              'LiteRT-LM C',
              'https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.21.0',
            ),
            (
              'LiteRT-LM C++',
              'https://developers.google.com/edge/litert-lm/cpp',
            ),
            ('ONNX Runtime GenAI', _ortGenAi),
          ],
        ),
        (
          name: 'Kotlin and Java',
          note:
              "LiteRT-LM's Kotlin API on Maven for Android and the JVM; ONNX "
              "Runtime GenAI's Java API, a jar in its v0.20.0 release.",
          links: [
            (
              'LiteRT-LM',
              'https://developers.google.com/edge/litert-lm/android',
            ),
            ('ONNX Runtime GenAI', _ortGenAi),
          ],
        ),
        (
          name: 'Swift and Objective-C',
          note:
              "LiteRT-LM's Swift API for iOS and macOS, an early preview; ONNX "
              "Runtime GenAI's Objective-C API for iOS.",
          links: [
            ('LiteRT-LM', 'https://developers.google.com/edge/litert-lm/swift'),
            ('ONNX Runtime GenAI', _ortGenAi),
          ],
        ),
        (
          name: 'C#',
          note: "ONNX Runtime GenAI's C# API, on NuGet, for .NET apps.",
          links: [('ONNX Runtime GenAI', _ortGenAi)],
        ),
        (
          name: 'JavaScript',
          note:
              "LiteRT-LM's @litert-lm/core, which loads a .litertlm in the "
              'browser, an early preview.',
          links: [
            ('LiteRT-LM', 'https://developers.google.com/edge/litert-lm/js'),
          ],
        ),
      ],
    ),
    (
      heading: 'Without writing code',
      places: [
        (
          name: 'LiteRT-LM CLI',
          note:
              'litert-lm run and the file, from a terminal. It comes with the '
              'package litetune verify installs.',
          links: [
            ('LiteRT-LM', 'https://developers.google.com/edge/litert-lm/cli'),
          ],
        ),
        (
          name: 'Google AI Edge Gallery',
          note: galleryNote,
          links: [('GitHub', 'https://github.com/google-ai-edge/gallery')],
        ),
      ],
    ),
  ];

  /// Every place, in the order the page shows them.
  static List<Place> get all => [for (final g in groups) ...g.places];

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text('Where to run it')]),
      // One column beside the label, as the other rows have: `.row` is a
      // flex row, so the groups go in one child.
      div(classes: 'where-groups', [
        for (final group in groups) ...[
          h3(classes: 'cards-heading', [Component.text(group.heading)]),
          div(classes: 'cards', [
            for (final place in group.places) _card(place),
          ]),
        ],
      ]),
    ]);
  }

  static Component _card(Place place) => div(classes: 'card', [
    div(classes: 'card-name', [Component.text(place.name)]),
    div(classes: 'card-note', [Component.text(place.note)]),
    div(classes: 'card-links', [
      for (final (label, href) in place.links)
        a(
          href: href,
          classes: 'card-link',
          attributes: const {'target': '_blank', 'rel': 'noopener'},
          [Component.text('$label ↗')],
        ),
    ]),
  ]);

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
    css('.card-links').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      gap: Gap(row: 0.35.rem, column: 1.1.rem),
      margin: Margin.only(top: Unit.auto),
    ),
    css('.card-link').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.8.rem,
      color: Brand.body,
      textDecoration: TextDecoration.none,
    ),
    css('.card-link:hover').styles(color: Brand.ink),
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
