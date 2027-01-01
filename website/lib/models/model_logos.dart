import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import 'measured_cards.dart';

/// The logo a model's card and page carry: its family's own where the family
/// has one, else its maker's, as the Hugging Face organization shows it.
///
/// The files are copies under `web/images/orgs/`, a PNG 64 px high (shown at
/// most 32 px, so sharp at 2x) or an SVG, never links to the publisher's
/// server; [source] is where
/// each copy was taken from, and `test/model_logos_test.dart` checks that
/// every measured run has one and that its file exists at [width] × [height].
enum ModelLogo {
  gemma(
    name: 'Gemma',
    file: 'gemma.png',
    width: 64,
    height: 64,
    source: 'https://gemma.ai/assets/icon.png, the icon of gemma.ai',
  ),
  qwen(
    name: 'Qwen',
    file: 'qwen.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the Qwen organization on Hugging Face, '
        'https://huggingface.co/Qwen',
  ),
  liquidAi(
    name: 'Liquid AI',
    file: 'liquid-ai.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the LiquidAI organization on Hugging Face, '
        'https://huggingface.co/LiquidAI',
  ),
  nvidia(
    name: 'NVIDIA',
    file: 'nvidia.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the nvidia organization on Hugging Face, '
        'https://huggingface.co/nvidia',
  ),
  gr00t(
    name: 'Isaac GR00T',
    file: 'gr00t.png',
    width: 277,
    height: 64,
    source:
        'media/header_compress.png of https://github.com/NVIDIA/Isaac-GR00T, '
        'the logo its README opens with',
  ),
  smol(
    name: 'Hugging Face Smol Models',
    file: 'smol.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the HuggingFaceTB (Smol Models Research) organization '
        'on Hugging Face, https://huggingface.co/HuggingFaceTB',
  ),
  physicalIntelligence(
    name: 'Physical Intelligence',
    file: 'physical-intelligence.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the Physical-Intelligence organization on GitHub, '
        'https://github.com/Physical-Intelligence, which publishes π0.5 in '
        'openpi',
  ),
  lerobot(
    name: 'LeRobot',
    file: 'lerobot.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the lerobot organization on Hugging Face, '
        'https://huggingface.co/lerobot',
  ),
  internVl(
    name: 'InternVL',
    file: 'internvl.png',
    width: 287,
    height: 64,
    source:
        'the logo the README of https://github.com/OpenGVLab/InternVL '
        'opens with',
  ),
  granite(
    name: 'IBM Granite',
    file: 'granite.svg',
    width: 32,
    height: 32,
    source:
        'https://www.ibm.com/granite/docs/images/granite-pictogram.svg, the '
        'icon of IBM\'s Granite documentation',
    // Black lines on nothing: shown on a light tile, as the docs show it.
    lightTile: true,
  ),
  miniCpm(
    name: 'MiniCPM',
    file: 'minicpm.png',
    width: 121,
    height: 64,
    source:
        'assets/minicpm_logo.png of https://github.com/OpenBMB/MiniCPM, '
        'the logo its README opens with',
  ),
  baai(
    name: 'BAAI',
    file: 'baai.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the BAAI organization on Hugging Face, '
        'https://huggingface.co/BAAI',
  ),
  openAi(
    name: 'OpenAI',
    file: 'openai.png',
    width: 64,
    height: 64,
    source:
        'the avatar of the openai organization on Hugging Face, '
        'https://huggingface.co/openai, scaled from 200 px',
    // A black knot on nothing: shown on a light tile.
    lightTile: true,
  );

  const ModelLogo({
    required this.name,
    required this.file,
    required this.width,
    required this.height,
    required this.source,
    this.lightTile = false,
  });

  /// The logo's owner, as the image's alternative text.
  final String name;

  /// The file under `web/images/orgs/`.
  final String file;

  /// The file's size in pixels, so the page reserves its box before it loads.
  final int width;
  final int height;

  /// Where the copy was taken from.
  final String source;

  /// Whether the logo needs a light ground to be seen on the dark site.
  final bool lightTile;

  /// Where the site serves it.
  String get path => '/images/orgs/$file';

  /// Whether the file is a wordmark that already spells [name], as the wider
  /// logos of InternVL, MiniCPM and Isaac GR00T do.
  bool get isWordmark => width > height;

  /// [run]'s logo, by its checkpoint's organization and name.
  static ModelLogo of(MeasuredRun run) {
    final id = run.hubId.toLowerCase();
    final (org, name) = (id.split('/').first, id.split('/').last);
    return switch (org) {
      'google' when name.contains('gemma') => gemma,
      'qwen' => qwen,
      'liquidai' => liquidAi,
      'nvidia' when name.contains('gr00t') => gr00t,
      'nvidia' => nvidia,
      'huggingfacetb' => smol,
      'lerobot' when name.startsWith('pi05') => physicalIntelligence,
      'lerobot' => lerobot,
      'opengvlab' => internVl,
      'ibm-granite' => granite,
      'openbmb' => miniCpm,
      'baai' => baai,
      'openai' => openAi,
      _ => throw StateError('no logo for ${run.hubId}'),
    };
  }

  /// The logo as an image; [classes] give its shown size.
  Component image({required String classes}) => img(
    classes: lightTile ? '$classes model-logo-tile' : classes,
    src: path,
    alt: name,
    width: width,
    height: height,
    attributes: const {'loading': 'lazy', 'decoding': 'async'},
  );
}
