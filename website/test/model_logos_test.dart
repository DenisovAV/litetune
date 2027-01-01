import 'dart:io';
import 'dart:typed_data';

import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/model_logos.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:test/test.dart';

/// A PNG's size, from its IHDR chunk.
(int, int) _pngSize(Uint8List bytes) {
  const signature = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
  expect(bytes.sublist(0, 8), signature, reason: 'not a PNG');
  final data = ByteData.sublistView(bytes);
  return (data.getUint32(16), data.getUint32(20));
}

void main() {
  final runs = [
    ...LlmModels.measured,
    ...EmbeddingModels.measured,
    ...RobotModels.measured,
    ...SpeechModels.measured,
  ];

  test('every card has a logo', () {
    for (final run in runs) {
      expect(() => ModelLogo.of(run), returnsNormally, reason: run.hubId);
    }
  });

  group('every logo', () {
    for (final logo in ModelLogo.values) {
      test('${logo.name}: its file exists, at its size, small', () {
        final file = File('web${logo.path}');
        expect(file.existsSync(), isTrue, reason: file.path);
        expect(file.lengthSync(), lessThan(32 * 1024));
        if (logo.file.endsWith('.svg')) {
          final svg = file.readAsStringSync();
          expect(svg, contains('viewBox="0 0 ${logo.width} ${logo.height}"'));
          expect(svg, isNot(contains('<script')));
          return;
        }
        final (width, height) = _pngSize(file.readAsBytesSync());
        expect((width, height), (logo.width, logo.height));
        // Shown 32 px high at most: 64 px is sharp at 2x.
        expect(height, lessThanOrEqualTo(64));
      });

      test('${logo.name}: says where it was taken from', () {
        expect(logo.source, contains('https://'));
        expect(logo.name, isNotEmpty);
      });
    }

    test('is used by a card', () {
      expect({
        for (final run in runs) ModelLogo.of(run),
      }, ModelLogo.values.toSet());
    });
  });

  test('a family keeps its own logo', () {
    String nameOf(String hubId) =>
        ModelLogo.of(runs.firstWhere((run) => run.hubId == hubId)).name;
    expect(nameOf('google/gemma-3-270m-it'), 'Gemma');
    expect(nameOf('google/embeddinggemma-2'), 'Gemma');
    expect(nameOf('nvidia/gr00t17-lerobot-libero_spatial-640'), 'Isaac GR00T');
    for (final size in ['tiny', 'base', 'small']) {
      expect(nameOf('openai/whisper-$size'), 'OpenAI');
    }
    expect(
      nameOf('lerobot/pi05_libero_finetuned_v044'),
      'Physical Intelligence',
    );
  });
}
