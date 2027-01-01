// The family label on each card and model page: text, one hue per family,
// readable against the page and the card in WCAG AA terms.
import 'dart:convert';
import 'dart:math' as math;

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:litetune_website/theme/brand.dart';
import 'package:test/test.dart';

/// WCAG 2.x relative luminance of `#RRGGBB`.
double luminance(String hex) {
  double channel(int i) {
    final c = int.parse(hex.substring(1 + 2 * i, 3 + 2 * i), radix: 16) / 255;
    return c <= 0.03928
        ? c / 12.92
        : math.pow((c + 0.055) / 1.055, 2.4).toDouble();
  }

  return 0.2126 * channel(0) + 0.7152 * channel(1) + 0.0722 * channel(2);
}

double contrast(String a, String b) {
  final (x, y) = (luminance(a), luminance(b));
  return (math.max(x, y) + 0.05) / (math.min(x, y) + 0.05);
}

const _all = [
  ...LlmModels.measured,
  ...EmbeddingModels.measured,
  ...RobotModels.measured,
  ...SpeechModels.measured,
];

void main() {
  setUpAll(Jaspr.initializeApp);

  test(
    'every card has a family, the owner\'s eight, SmolVLM, InternVL, BGE and '
    'Whisper, and no other',
    () {
      final families = {for (final run in _all) ModelFamily.of(run)};
      expect(families, ModelFamily.values.toSet());
      expect(
        ModelFamily.of(EmbeddingModels.embeddingGemma2),
        ModelFamily.gemma,
      );
      expect(ModelFamily.of(LlmModels.measured.first), ModelFamily.gemma);
      expect(
        [for (final f in ModelFamily.values) f.label],
        [
          'Gemma',
          'Qwen',
          'LFM',
          'Nemotron',
          'Granite',
          'MiniCPM',
          'SmolVLM',
          'InternVL',
          'SmolVLA',
          'GR00T',
          'π0.5',
          'BGE',
          'Whisper',
        ],
      );
    },
  );

  test('each family has its own hue, AA against the page and the card', () {
    expect(Brand.familyColors.keys.toSet(), {
      for (final f in ModelFamily.values) f.name,
    });
    expect(
      Brand.familyColors.values.toSet(),
      hasLength(Brand.familyColors.length),
    );
    for (final MapEntry(key: name, value: hex) in Brand.familyColors.entries) {
      for (final background in [Brand.darkBackgroundHex, Brand.surfaceHex]) {
        expect(
          contrast(hex, background),
          greaterThanOrEqualTo(4.5),
          reason: '$name $hex on $background',
        );
      }
    }
  });

  test('a card carries its label as text', () async {
    for (final tab in ModelsTab.values) {
      final response = await renderComponent(
        ModelsPage(version: '0.0.0', tab: tab),
        standalone: true,
      );
      final html = utf8.decode(response.body);
      final cards = RegExp(
        r'<article class="measured-card"[^>]*>(.*?)</article>',
        dotAll: true,
      ).allMatches(html).toList();
      expect(cards, isNotEmpty);
      for (final card in cards) {
        expect(
          card.group(1),
          matches(
            RegExp(
              r'<span class="family family-[a-z0-9]+" aria-hidden="true">[A-Za-z0-9.π]+</span>',
            ),
          ),
        );
      }
    }
  });
}
