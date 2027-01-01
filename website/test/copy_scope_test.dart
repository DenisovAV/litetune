import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';

import 'package:litetune_website/landing/sections/formats.dart';
import 'package:litetune_website/landing/sections/hero.dart';
import 'package:litetune_website/landing/sections/runtimes.dart';
import 'package:litetune_website/landing/sections/what_it_does.dart';
import 'package:litetune_website/landing/sections/where_to_run.dart';
import 'package:litetune_website/landing/sections/why_it_exists.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/run_examples.dart';
import 'package:litetune_website/seo.dart';
import 'package:test/test.dart';

void main() {
  test(
    'the ONNX Runtime row names every embedding model with an ONNX graph',
    () async {
      // An exported embedding model's `convert onnx` writes a `model.onnx` for
      // ONNX Runtime, as a robot policy's does (docs/formats.md, *An embedding
      // model exported*), not an ONNX Runtime GenAI folder.
      Jaspr.initializeApp();
      final html = utf8
          .decode(
            (await renderComponent(const Formats(), standalone: true)).body,
          )
          .replaceAll(RegExp('<[^>]+>'), ' ')
          .replaceAll(RegExp(r'\s+'), ' ');
      final row = RegExp(
        r'ONNX Runtime model\.onnx (.*?) ONNX Runtime GenAI',
      ).firstMatch(html);
      expect(row, isNotNull, reason: 'no ONNX Runtime row on the home page');
      for (final run in EmbeddingModels.measured) {
        if (!run.formats.contains(ModelFormat.onnx)) continue;
        expect(row![1], contains(run.name), reason: run.name);
      }
    },
  );

  test('both runtimes are named wherever the output is described', () {
    final names = [for (final (name, _) in RuntimesStrip.runtimes) name];
    expect(names, [
      'LiteRT-LM',
      'ONNX Runtime GenAI',
      'LiteRT',
      'ONNX Runtime',
    ]);
    // A language model's two notes are one short line of the same shape, and
    // a robot policy's say so (ONNX Runtime's names an embedding graph too); the providers and sizes are under *Output
    // formats*.
    final notes = [for (final (_, note) in RuntimesStrip.runtimes) note];
    expect(notes.take(2), everyElement(endsWith('on-device LLM runtime')));
    expect(notes.skip(2), everyElement(contains('a robot policy')));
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
    expect(Formats.heading, 'Output formats');
    // Each task with the families it was measured on, and no longer marked
    // experimental.
    expect(Formats.loraFile, isNot(contains('experimental')));
    expect(
      Formats.loraFile,
      contains('tool calls through the runtime for FunctionGemma'),
    );
    expect(
      Formats.loraFile,
      contains('images and audio clips for Gemma 4 E2B'),
    );
  });

  test('the hero pictures are on disk at the size the page reserves', () {
    for (final path in [Hero.loraPicturePath, Hero.vlaPicturePath]) {
      final file = File('web$path');
      expect(file.existsSync(), isTrue, reason: path);
      // PNG IHDR: width and height, big-endian, at bytes 16..23.
      final bytes = file.readAsBytesSync();
      int at(int i) =>
          (bytes[i] << 24) |
          (bytes[i + 1] << 16) |
          (bytes[i + 2] << 8) |
          bytes[i + 3];
      expect([at(16), at(20)], [2400, 1350], reason: path);
    }
    for (final word in [
      'LiteRT',
      'ONNX',
      'simulation',
      'float model',
      'humanoid',
      'robot dog',
      'robot arm',
    ]) {
      expect(Hero.vlaPictureAlt, contains(word));
    }
    expect(Hero.vlaPictureAlt, isNot(matches(RegExp(r'\d\.\d|%'))));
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
    expect(LlmModels.measured, hasLength(25));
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
      contains(
        'Windows except convert litertlm of an LLM, bge-small-en-v1.5 or a '
        'Whisper, and robot policies',
      ),
    );
    expect(kOperatingSystems, contains('Windows'));
    expect(WhereToRun.galleryNote, contains('Android, iOS and macOS'));
  });

  test(
    'the landing page counts the cards on /models rather than listing them',
    () {
      expect(WhyItExists.teaser, contains('25 language models'));
      expect(WhyItExists.teaser, contains('2 embedding models,'));
      expect(WhyItExists.teaser, contains('3 speech-to-text models and'));
      expect(WhyItExists.teaser, contains('3 robot policies,'));
      for (final model in LlmModels.measured) {
        expect(WhyItExists.teaser, isNot(contains(model.name)));
      }
      expect(Formats.measuredQualifier, isNot(contains('Gemma 4 E2B')));
    },
  );

  test('where to run it: grouped by SDK, LiteRT-LM first, official pages, '
      'no numbers', () {
    final names = [for (final place in WhereToRun.all) place.name];
    expect(names.toSet(), hasLength(names.length));
    expect(
      [for (final group in WhereToRun.groups) group.heading],
      ['Flutter and Dart', 'Language APIs', 'Without writing code'],
    );
    expect(names.first, 'flutter_edge_ai');
    // Every card that covers both runtimes links LiteRT-LM first.
    for (final place in WhereToRun.all) {
      final labels = [for (final (label, _) in place.links) label];
      final lite = labels.indexWhere((l) => l.startsWith('LiteRT-LM'));
      final ort = labels.indexOf('ONNX Runtime GenAI');
      if (lite >= 0 && ort >= 0) {
        expect(lite, lessThan(ort), reason: place.name);
      }
    }
    // ONNX Runtime GenAI is linked wherever its README lists the language.
    for (final name in [
      'Python',
      'C and C++',
      'Kotlin and Java',
      'Swift and Objective-C',
      'C#',
    ]) {
      final place = WhereToRun.all.firstWhere((p) => p.name == name);
      expect(
        [for (final (label, _) in place.links) label],
        contains('ONNX Runtime GenAI'),
        reason: name,
      );
    }
    // The C API archive of the release the C++ examples use.
    final c = WhereToRun.all.firstWhere((p) => p.name == 'C and C++');
    expect([
      for (final (_, href) in c.links) href,
    ], contains(endsWith('/releases/tag/v${kRunPackages['LiteRT-LM']}')));
    // Links go to the projects' own pages only.
    const official = {
      'flutteredge.ai',
      'pub.dev',
      'developers.google.com',
      'github.com',
    };
    for (final place in WhereToRun.all) {
      expect(place.links, isNotEmpty, reason: place.name);
      for (final (_, href) in place.links) {
        final uri = Uri.parse(href);
        expect(uri.scheme, 'https', reason: href);
        expect(official, contains(uri.host), reason: href);
        if (uri.host == 'github.com') {
          expect(
            uri.pathSegments.first,
            anyOf('google-ai-edge', 'microsoft'),
            reason: href,
          );
        }
        if (uri.host == 'pub.dev') {
          expect(
            uri.pathSegments.last,
            anyOf(
              'litertlm_dart',
              'flutter_edge_ai_onnx',
              'flutter_edge_ai_speech',
            ),
            reason: href,
          );
        }
        if (uri.host == 'developers.google.com') {
          expect(uri.path, startsWith('/edge/litert-lm/'), reason: href);
        }
      }
      // The owner's rule for cards: no score anywhere. A release tag such as
      // v0.20.1 names a version, not a score, so it is taken out first.
      expect(
        place.note.replaceAll(RegExp(r'\bv\d+(\.\d+)+'), ''),
        isNot(matches(RegExp(r'\d\.\d|%'))),
        reason: place.name,
      );
    }
    // LoRA only where the version a card names ran one: litertlm_dart, the
    // Python package. The C API's run was v0.20.1's library, not v0.21.0's.
    final withLora = {
      for (final place in WhereToRun.all)
        if (place.note.contains('LoRA')) place.name,
    };
    expect(withLora, {'litertlm_dart', 'Python'});
  });

  test('model cards avoid recommendations not established by one run', () {
    for (final model in LlmModels.measured) {
      expect(model.what, isNot(contains('the one to try first')));
      expect(model.what, isNot(contains('the size to move to')));
    }
  });
}
