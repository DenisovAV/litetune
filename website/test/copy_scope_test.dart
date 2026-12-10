import 'package:litetune_website/landing/sections/formats.dart';
import 'package:litetune_website/landing/sections/hero.dart';
import 'package:litetune_website/landing/sections/runtimes.dart';
import 'package:litetune_website/landing/sections/what_it_does.dart';
import 'package:litetune_website/landing/sections/where_to_run.dart';
import 'package:litetune_website/landing/sections/why_it_exists.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/seo.dart';
import 'package:test/test.dart';

void main() {
  test('the models-page note says where the numbers are, not how they came '
      'out', () {
    // The owner's rule: no score and no verdict on /models. A sentence that
    // sums up the runs ("the gap was small", "larger", "can change the
    // answer") is a verdict, so the note only says what the cards are.
    expect(LlmModels.measurementSummary, contains('measurements page'));
    expect(
      LlmModels.measurementSummary,
      isNot(
        matches(
          RegExp(
            r'\d|\b(small|large|larger|gap|cost|resolved|unresolved|'
            r'better|worse|answer)\b',
            caseSensitive: false,
          ),
        ),
      ),
    );
  });

  test('both runtimes are named wherever the output is described', () {
    final names = [for (final (name, _) in RuntimesStrip.runtimes) name];
    expect(names, ['LiteRT-LM', 'ONNX Runtime GenAI']);
    // The two notes are one short line of the same shape; the providers and
    // sizes are under *Output formats*.
    final notes = [for (final (_, note) in RuntimesStrip.runtimes) note];
    expect(notes, everyElement(endsWith('on-device LLM runtime')));
    // A folder per execution provider (`onnx_convert.EXECUTION_PROVIDERS`),
    // named as one list.
    expect(Formats.onnx, contains('(CPU, CUDA, WebGPU)'));
    // The headline names neither (the owner's wording); the strip under it
    // names both.
    for (final text in [kLandingDescription, kSummary]) {
      expect(text, contains('LiteRT-LM'));
      expect(text, contains('ONNX Runtime GenAI'));
    }
  });

  test('the pipeline names convert by its subcommands', () {
    // A bare `convert` is refused (`cli.CONVERT_FORMAT_REQUIRED`).
    expect(WhatItDoes.convertDescription, contains('convert litertlm'));
    expect(WhatItDoes.convertDescription, contains('convert onnx'));
    expect(WhatItDoes.verifyDescription, contains('file or folder'));
  });

  test('the LoRA file output is scoped as docs/formats.md scopes it', () {
    expect(Formats.heading, contains('.lora.tflite'));
    // Each task with the families it was measured on, and no longer marked
    // experimental.
    expect(Formats.loraFile, isNot(contains('experimental')));
    expect(
      Formats.loraFile,
      contains('tool calls through the runtime for FunctionGemma'),
    );
    expect(
      Formats.loraFile,
      contains('pictures and audio clips for Gemma 4 E2B'),
    );
  });

  test('the demo recording carries no score', () {
    expect(Hero.demoAlt, isNot(matches(RegExp(r'\d\.\d'))));
  });

  test('format copy separates runtime support from litetune execution', () {
    expect(Formats.acceleration, contains('LiteRT-LM'));
    expect(Formats.acceleration, contains('platform-specific NPU support'));
    expect(Formats.accelerationQualifier, contains('training'));
    expect(Formats.accelerationQualifier, contains('float reference'));
    expect(Formats.accelerationQualifier, contains('CPU export path'));
    expect(Formats.accelerationQualifier, contains('CPU or GPU'));
    expect(Formats.accelerationQualifier, contains('NPU file'));
    expect(Formats.onnx, contains('measured on Gemma 3 270M'));
  });

  test('measured-model copy covers every card', () {
    expect(LlmModels.measured, hasLength(12));
    expect(
      LlmModels.measured.map((model) => model.name),
      contains('Qwen2.5 0.5B Instruct'),
    );
  });

  test('stage and platform summaries do not overstate their scope', () {
    expect(WhatItDoes.prepareDescription, isNot(contains('drops')));
    expect(WhatItDoes.convertDescription, contains('LiteRT-LM'));
    expect(Hero.description, contains('phones, laptops, boards and robots'));
    // The browser is a preview in flutter_edge_ai with no LoRA for a
    // .litertlm; the headline names none and promises no device in general.
    expect(
      Hero.description,
      isNot(
        matches(
          RegExp(
            r'\b(web|browser|any device|every device)\b',
            caseSensitive: false,
          ),
        ),
      ),
    );
    expect(
      Hero.compatibility,
      contains("Windows except an LLM's convert litertlm"),
    );
    expect(kOperatingSystems, contains('Windows'));
    expect(WhereToRun.galleryNote, contains('Android, iOS and macOS'));
  });

  test(
    'the landing page counts the cards on /models rather than listing them',
    () {
      expect(WhyItExists.teaser, contains('12 language models'));
      expect(WhyItExists.teaser, contains('1 embedding model,'));
      for (final model in LlmModels.measured) {
        expect(WhyItExists.teaser, isNot(contains(model.name)));
      }
      expect(Formats.measuredQualifier, isNot(contains('Gemma 4 E2B')));
    },
  );

  test('where to run it: LiteRT-LM first, official pages, no numbers', () {
    final names = [
      for (final place in [...WhereToRun.liteRt, ...WhereToRun.onnx])
        place.name,
    ];
    expect(names.toSet(), hasLength(names.length));
    // The .litertlm is the primary output, so its group comes first.
    expect(WhereToRun.liteRtHeading, contains('LiteRT-LM'));
    expect(WhereToRun.onnxHeading, contains('ONNX Runtime GenAI'));
    expect(WhereToRun.liteRt.first.name, 'flutter_edge_ai');
    for (final place in WhereToRun.liteRt) {
      expect(place.name, isNot(contains('onnx')), reason: place.name);
    }
    // Google's APIs that load a .litertlm, each with its own card.
    expect(
      names,
      containsAll([
        'LiteRT-LM for Python',
        'LiteRT-LM C API',
        'LiteRT-LM for C++',
        'LiteRT-LM for Kotlin',
        'LiteRT-LM for Swift',
        'LiteRT-LM for the web',
      ]),
    );
    // The C API archive is on the v0.20.1 release; v0.20.2 has none.
    final cApi = WhereToRun.liteRt.firstWhere(
      (place) => place.name == 'LiteRT-LM C API',
    );
    expect(cApi.href, endsWith('/releases/tag/v0.20.1'));
    expect(cApi.note, contains('v0.20.1 release'));
    // Links go to the projects' own pages only. Google's LiteRT-LM guides
    // live on developers.google.com; ai.google.dev answers them with a 301.
    const official = {
      'flutteredge.ai',
      'pub.dev',
      'developers.google.com',
      'github.com',
    };
    for (final place in [...WhereToRun.liteRt, ...WhereToRun.onnx]) {
      final uri = Uri.parse(place.href);
      expect(uri.scheme, 'https', reason: place.href);
      expect(official, contains(uri.host), reason: place.href);
      if (uri.host == 'github.com') {
        expect(
          uri.pathSegments.first,
          anyOf('google-ai-edge', 'microsoft'),
          reason: place.href,
        );
      }
      if (uri.host == 'pub.dev') {
        expect(
          uri.pathSegments.last,
          anyOf('litertlm_dart', 'flutter_edge_ai_onnx'),
          reason: place.href,
        );
      }
      if (uri.host == 'developers.google.com') {
        expect(uri.path, startsWith('/edge/litert-lm/'), reason: place.href);
      }
      // The owner's rule for cards: no score anywhere. A release tag such as
      // v0.20.1 names a version, not a score, so it is taken out first.
      expect(
        place.note.replaceAll(RegExp(r'\bv\d+(\.\d+)+'), ''),
        isNot(matches(RegExp(r'\d\.\d|%'))),
        reason: place.name,
      );
    }
    // LoRA only where it was run: litertlm_dart, the Python package, the C API.
    final withLora = {
      for (final place in WhereToRun.liteRt)
        if (place.note.contains('LoRA')) place.name,
    };
    expect(withLora, {
      'litertlm_dart',
      'LiteRT-LM for Python',
      'LiteRT-LM C API',
    });
  });

  test('model cards avoid recommendations not established by one run', () {
    for (final model in LlmModels.measured) {
      expect(model.what, isNot(contains('the one to try first')));
      expect(model.what, isNot(contains('the size to move to')));
    }
  });
}
