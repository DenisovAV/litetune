/// Every section of `MEASUREMENTS.md` has a page on the site besides
/// `/measurements`, and every page that shows one says what it measured.
library;

import 'dart:convert';

import 'package:jaspr/server.dart';
import 'package:litetune_website/docs/docs_index.dart';
import 'package:litetune_website/measurements/homes.dart';
import 'package:litetune_website/measurements/section_homes.dart';
import 'package:litetune_website/models/capabilities.dart';
import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_intros.dart';
import 'package:litetune_website/models/models_page.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/project.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:litetune_website/repo_markdown.dart';
import 'package:test/test.dart';

/// The `##` headings of [markdown] outside code fences, as GitHub ids.
List<String> _sections(String markdown) {
  final ids = <String>[];
  var fence = false;
  for (final line in markdown.split('\n')) {
    if (line.startsWith('```')) fence = !fence;
    if (!fence && line.startsWith('## ')) {
      ids.add(githubSlug(line.substring(3)));
    }
  }
  return ids;
}

/// The text of section [id] of [markdown], its `###` subsections included.
String _sectionText(String markdown, String id) => RepoMarkdown.section(
  markdown,
  source: 'MEASUREMENTS.md',
  page: '/measurements',
  anchor: id,
  level: 2,
).body.replaceAll(RegExp('<[^>]+>'), ' ').toLowerCase();

/// The names a section may call a card's checkpoint by: its Hub id's last
/// segment, that without a suffix the card's name leaves off, and the card's
/// name, spaced or hyphenated.
Set<String> _names(ModelPageEntry entry) {
  final last = entry.run.hubId.split('/').last.toLowerCase();
  final name = entry.run.name.toLowerCase();
  return {
    last,
    for (final suffix in ['-it', '-instruct', '-bf16', '-hf'])
      if (last.endsWith(suffix)) last.substring(0, last.length - suffix.length),
    name,
    name.replaceAll(' instruct', ''),
    name.replaceAll(' ', '-'),
    name.replaceAll(' ', ''),
  };
}

void main() {
  setUpAll(Jaspr.initializeApp);
  final markdown = measurementsMarkdown;
  final homes = MeasurementsHomes.of(markdown);
  final slugs = {for (final entry in kModelPages) entry.run.slug: entry};

  test('every ## section has a home, in file order, and no home is stale', () {
    expect(kSectionHomes.keys.toList(), _sections(markdown));
  });

  test('every section is read on a model page or a docs page', () {
    for (final MapEntry(key: id, value: home) in kSectionHomes.entries) {
      expect(
        home.models.isNotEmpty || home.docs != null,
        isTrue,
        reason: '$id is on no page but /measurements',
      );
      if (home.docs case final docs?) {
        expect(docsEntryNamed(docs), isNotNull, reason: '$id: docs/$docs.md');
      }
      expect(home.date, matches(RegExp(r'^2026-\d\d-\d\d$')), reason: id);
      expect(home.models.toSet(), hasLength(home.models.length), reason: id);
    }
    expect(docsEntryNamed(kPreambleDocs), isNotNull);
  });

  test('a section is on the page of every model it is said to measure, and '
      'names that model', () {
    for (final MapEntry(key: id, value: home) in kSectionHomes.entries) {
      final text = _sectionText(markdown, id);
      for (final slug in home.models) {
        final entry = slugs[slug];
        expect(entry, isNotNull, reason: '$id names no card "$slug"');
        expect(
          _names(entry!).any(text.contains),
          isTrue,
          reason: '$id never names ${entry.run.hubId}',
        );
      }
    }
  });

  test("a card's own section and every runtime it lists are on its page, "
      'or a page it is sent to on purpose', () {
    for (final entry in kModelPages) {
      final run = entry.run;
      final mine = sectionsForModel(run.slug).toSet();
      for (final anchor in [
        run.anchor,
        for (final r in run.runtimes) r.anchor,
      ]) {
        final section = homes.section(anchor);
        final elsewhere = kSourcePageOverrides[run.slug]?[section];
        expect(
          mine.contains(section) || elsewhere != null,
          isTrue,
          reason: '${run.name} links #$anchor, in $section, not on its page',
        );
      }
    }
  });

  test('a model page lists its sections newest first', () {
    for (final entry in kModelPages) {
      final dates = [
        for (final id in sectionsForModel(entry.run.slug))
          kSectionHomes[id]!.date,
      ];
      expect(dates, orderedEquals([...dates]..sort((a, b) => b.compareTo(a))));
      expect(dates, isNotEmpty, reason: entry.run.name);
    }
  });

  test('every intro row names a section the file has', () {
    for (final entry in kModelPages) {
      for (final task in introOf(entry.run).tasks) {
        for (final row in task.rows) {
          expect(() => homes.section(row.source), returnsNormally);
        }
      }
    }
  });

  test("Gemma 4's pages neither show nor link the Bolt section", () {
    const bolt = 'nvidia-nemotron-35-bolt-e2b-and-e4b';
    for (final slug in ['gemma-4-e2b', 'gemma-4-e4b']) {
      expect(sectionsForModel(slug), isNot(contains(bolt)));
    }
    final e2b = slugs['gemma-4-e2b']!.run;
    expect([
      e2b.anchor,
      for (final r in e2b.runtimes) r.anchor,
    ], isNot(contains(bolt)));
    for (final task in introOf(e2b).tasks) {
      expect(task.sources, isNot(contains(bolt)));
      for (final row in task.rows) {
        expect(row.source, isNot(bolt));
      }
    }
    // E4B's rows are Bolt's; its page sends them to Bolt E4B's page.
    expect(
      homes.hrefFrom('gemma-4-e4b', bolt),
      '/models/nemotron-3-5-bolt-e4b#$bolt',
    );
  });

  test('a link into the file goes to the page that shows it', () {
    expect(
      homes.href('the-headline-numbers'),
      '/models/functiongemma-270m#the-headline-numbers',
    );
    expect(
      homes.href('structured-output-json-by-a-schema'),
      '/docs/tasks#${kDocsIdPrefix}structured-output-json-by-a-schema',
    );
    expect(
      homes.hrefFrom('gemma-3-270m', 'structured-output-json-by-a-schema'),
      '/models/gemma-3-270m#structured-output-json-by-a-schema',
    );
    expect(homes.href(kPreambleId), '/docs/verify#$kDocsIdPrefix$kPreambleId');
    expect(() => homes.section('no-such-heading'), throwsStateError);
  });

  group('capabilities', () {
    final rows = readmeMatrix(readmeMarkdown);

    test('every language model card has a row in the README table', () {
      for (final run in LlmModels.measured) {
        expect(
          rows.containsKey(kReadmeRowOf[run.slug] ?? run.name),
          isTrue,
          reason: run.name,
        );
      }
    });

    test('tool calls are the README sentence\'s families', () {
      final sentence = RegExp(
        r'Tool calls through the runtime \(`--declarations`\): ([^:]+):',
      ).firstMatch(readmeMarkdown.replaceAll('\n', ' '))!.group(1)!;
      for (final run in LlmModels.measured) {
        final family = switch (run.slug) {
          final s when s.startsWith('qwen3-5') => run.name.split(' ').last,
          final s when s.startsWith('qwen3-') => 'Qwen3',
          final s when s.startsWith('qwen2-5') => 'Qwen2.5',
          final s when s.startsWith('gemma-4') =>
            'Gemma 4 ${run.name.split(' ').last}',
          'nemotron-3-5-bolt-e2b' => 'Nemotron 3.5 Bolt E2B',
          'nemotron-3-5-bolt-e4b' => 'E4B',
          'lfm2-5-vl-450m' => 'LFM2.5 VL 450M',
          'lfm2-5-350m' => 'LFM2.5 350M',
          'lfm2-700m' => 'LFM2 700M',
          'functiongemma-270m' => 'FunctionGemma',
          _ => run.name,
        };
        final named =
            sentence.contains(family) ||
            (run.slug.startsWith('gemma-4') &&
                sentence.contains(run.name.split(' ').last));
        expect(
          kToolCallSlugs.contains(run.slug),
          named,
          reason: '${run.name}: "$family" in "$sentence"',
        );
      }
    });

    test(
      'every page shows the block and a tune command for its checkpoint',
      () async {
        for (final entry in kModelPages) {
          final html = utf8.decode(
            (await renderComponent(
              ModelPage(
                version: '0.0.0',
                entry: entry,
                heading: entry.run.name,
                measurements: markdown,
                readme: readmeMarkdown,
              ),
              standalone: true,
            )).body,
          );
          expect(html, contains('id="with-litetune"'), reason: entry.run.name);
          expect(
            html,
            contains('litetune tune --model'),
            reason: entry.run.name,
          );
          // A Whisper's .litertlm is speech to text, which tune takes with
          // LoRA alone (`stt_tune.OTHER_FLAGS` refuses --quantized-base).
          if (entry.run.output == ModelOutput.text &&
              entry.tab != ModelsTab.speech &&
              entry.run.formats.contains(ModelFormat.litertLm)) {
            expect(html, contains(entry.run.hubId), reason: entry.run.name);
            expect(html, contains('QLoRA'), reason: entry.run.name);
          }
          final ids = RegExp(
            r' id="([^"]+)"',
          ).allMatches(html).map((m) => m[1]);
          expect(ids.toSet(), hasLength(ids.length), reason: entry.run.name);
        }
      },
    );
  });

  test('each measured section is folded, its heading the summary that '
      'carries the id', () {
    final markdown = measurementsMarkdown;
    final run = kModelPages.firstWhere((e) => e.run.slug == 'gemma-3-270m').run;
    final body = ModelPage.sections(run, markdown).body;
    final sections = sectionsForModel(run.slug);
    expect(
      '<details class="measured-fold"><summary><h2 id="'.allMatches(body),
      hasLength(sections.length),
    );
    for (final id in sections) {
      expect(
        body,
        contains('<summary><h2 id="$id">'),
        reason: '$id is a folded section of its own',
      );
    }
    expect(
      '<details'.allMatches(body).length,
      '</details>'.allMatches(body).length,
    );
  });

  test('a model that takes images or audio tunes them with LoRA only', () {
    String tunes(String slug) => capabilitiesOf(
      kModelPages.firstWhere((e) => e.run.slug == slug).run,
      readmeMarkdown,
    ).rows.firstWhere((row) => row.label == 'How it tunes').value;
    // `tune` refuses a picture or a clip under any --method but lora.
    expect(
      tunes('gemma-4-e2b'),
      contains('rows with images or audio train with LoRA only'),
    );
    expect(tunes('gemma-4-e2b'), startsWith('on text rows a full fine-tune'));
    expect(tunes('gemma-3-270m'), isNot(contains('LoRA only')));
  });
  test('a model litetune tunes on video says so, from the README column', () {
    Map<String, String> rows(String slug) => {
      for (final row in capabilitiesOf(
        kModelPages.firstWhere((e) => e.run.slug == slug).run,
        readmeMarkdown,
      ).rows)
        row.label: row.value,
    };
    // SmolVLM2's README row tunes video; Gemma 4 E2B's takes video and is
    // not tuned on it, so its page does not say it is.
    final smolvlm2 = rows('smolvlm2-500m');
    expect(smolvlm2['Tunes on'], 'Text, Images, Video');
    expect(
      smolvlm2['How it tunes'],
      contains('rows with images or video train with LoRA only'),
    );
    expect(rows('gemma-4-e2b')['Tunes on'], 'Text, Images, Audio');
  });
  test('each embedding model has a block of its own', () {
    Map<String, String> rows(MeasuredRun run) => {
      for (final row in capabilitiesOf(run, readmeMarkdown).rows)
        row.label: row.value,
    };
    // docs/models.md: EmbeddingGemma 2 is grafted into Google's .litertlm,
    // int4 or int8, tunes on text and images, and has NPU files;
    // bge-small-en-v1.5 is exported as a .litertlm and an ONNX graph in four
    // precisions, tunes on text, and has no NPU file.
    final gemma = rows(EmbeddingModels.embeddingGemma2);
    expect(gemma['Converts to'], contains('`convert onnx` refuses it'));
    expect(gemma['Precisions'], startsWith('int4'));
    expect(gemma['Qualcomm NPU'], startsWith('yes'));
    expect(gemma['Tunes on'], 'Text, Images');
    final bge = rows(EmbeddingModels.bgeSmallEnV15);
    expect(bge['Converts to'], contains('ONNX graph'));
    expect(bge['Converts to'], isNot(contains('refuses')));
    expect(bge['Precisions'], startsWith('fp32 · fp16 · int8 · int4'));
    expect(bge['Qualcomm NPU'], 'not for this model');
    expect(bge.containsKey('Intel NPU'), isFalse);
    expect(bge['Tunes on'], 'Text');
    expect(
      capabilitiesOf(EmbeddingModels.bgeSmallEnV15, readmeMarkdown).commands,
      contains('litetune convert onnx --model tuned/model'),
    );
    final other = (
      name: 'other',
      slug: 'other-embedding',
      formats: EmbeddingModels.bgeSmallEnV15.formats,
      inputs: EmbeddingModels.bgeSmallEnV15.inputs,
      output: EmbeddingModels.bgeSmallEnV15.output,
      what: '',
      how: '',
      hubId: 'x/other',
      revision: null,
      anchor: '',
      runtimes: <RanOn>[],
    );
    expect(() => capabilitiesOf(other, readmeMarkdown), throwsStateError);
  });

  test("an embedding model's ONNX graph runs on ONNX Runtime, a language "
      "model's folder on ONNX Runtime GenAI", () {
    // bge-small-en-v1.5's `verify` runs its graph on onnxruntime itself; its
    // .litertlm on LiteRT-LM, as every .litertlm.
    expect(
      RunRuntime.onnx.labelFor(EmbeddingModels.bgeSmallEnV15),
      'ONNX Runtime',
    );
    expect(
      RunRuntime.litert.labelFor(EmbeddingModels.bgeSmallEnV15),
      'LiteRT-LM',
    );
    expect(
      RunRuntime.onnx.labelFor(LlmModels.measured.first),
      'ONNX Runtime GenAI',
    );
    // A Whisper's files: plain LiteRT models, and onnxruntime-genai folders.
    expect(RunRuntime.litert.labelFor(SpeechModels.whisperTiny), 'LiteRT');
    expect(
      RunRuntime.onnx.labelFor(SpeechModels.whisperTiny),
      'ONNX Runtime GenAI',
    );
  });

  test('each robot policy says where it runs and what it is given', () {
    String row(String slug, String label) => capabilitiesOf(
      kModelPages.firstWhere((e) => e.run.slug == slug).run,
      readmeMarkdown,
    ).rows.firstWhere((row) => row.label == label).value;
    String note(String slug) => capabilitiesOf(
      kModelPages.firstWhere((e) => e.run.slug == slug).run,
      readmeMarkdown,
    ).commandsNote;
    // π0.5's LiteRT graphs ran on a Mac's Metal GPU and its ONNX graphs on
    // WebGPU there and on CUDA on Linux; SmolVLA alone compiles for a robot
    // board's NPU.
    expect(row('pi05', 'Runs on'), contains('Metal GPU'));
    expect(row('pi05', 'Runs on'), contains('WebGPU'));
    expect(row('pi05', 'Runs on'), contains('CUDA'));
    expect(row('pi05', 'Runs on'), isNot(contains('NPU')));
    expect(row('smolvla', 'Runs on'), contains('--npu QCS8275'));
    expect(row('gr00t-n1-7', 'Runs on'), isNot(contains('NPU')));
    for (final slug in ['smolvla', 'gr00t-n1-7', 'pi05']) {
      expect(row(slug, 'Tunes on'), 'Text, Images, Robot state');
      expect(row(slug, 'How it tunes'), isNot(contains('QLoRA')));
    }
    expect(note('pi05'), contains('lerobot/pi05_libero_finetuned_v044'));
    expect(note('pi05'), isNot(contains('smolvla')));
  });

  test('a link to a section whose id is not ASCII reaches its home', () {
    // `repoHref` writes `#π05` as `#%CF%8005`; the table holds it as written.
    const id = 'a-π05-tuned-by-litetune-from-lerobotpi05_libero_finetuned_v044';
    final encoded = '/measurements#${Uri.encodeComponent(id)}';
    expect(
      siteHomes.relink(encoded, siteHomes.href),
      '/models/robots/pi05#$id',
    );
  });
}
