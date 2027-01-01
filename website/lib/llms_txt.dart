/// `/llms.txt` and `/llms-full.txt`: the site as plain text for language
/// models, in the shape llmstxt.org describes -- an H1, a one-line blockquote,
/// then sections of links.
///
/// Built from what the pages themselves render, not written out a second time:
/// the stages from `WhatItDoes`, the families from `Formats`, the measured runs
/// from the cards on `/models`, the runtimes and apps from the cards of
/// `WhereToRun`, the install commands from the hero. A model or a runtime
/// added to the cards is a line added here, by the same build.
library;

import 'package:jaspr/server.dart';

import 'docs/docs_index.dart';
import 'landing/sections/formats.dart';
import 'landing/sections/hero.dart';
import 'landing/sections/quick_start.dart';
import 'landing/sections/tasks.dart';
import 'landing/sections/what_it_does.dart';
import 'landing/sections/where_to_run.dart';
import 'models/measured_cards.dart';
import 'models/model_page.dart';
import 'models/models_page.dart';
import 'seo.dart';

const String kLlmsTxtPath = '/llms.txt';
const String kLlmsFullTxtPath = '/llms-full.txt';

/// The README on GitHub, which is also what PyPI shows as the description.
const String kReadmeUrl = '$kRepositoryUrl/blob/main/README.md';

/// `/llms.txt` for the package at [version].
///
/// [docsTitles] is each docs page's title by name (`project.dart`'s
/// `docsTitles`), the text of its link.
String llmsTxt({
  required String version,
  required Map<String, String> docsTitles,
}) {
  String run(ModelPageEntry entry) =>
      '- [${entry.run.name}]($kSiteOrigin${entry.path}) '
      '(`${entry.run.hubId}`): ${ModelType.takesAndGives(entry.run)}';

  return [
    '# litetune',
    '',
    '> $kSummary',
    '',
    'Version $version, written in Python: ${Hero.compatibility}. '
        "`convert litertlm` writes a .litertlm file, the format LiteRT-LM, "
        "Google's on-device runtime, loads; `convert onnx` writes "
        '${Formats.onnx}; `convert litertlm --for-base` writes '
        '${Formats.loraFile}. For a SmolVLA robot policy, `convert litertlm` '
        "writes a LiteRT file for LiteRT's CompiledModel and `convert onnx` "
        'an ONNX graph, one per recipe; for a GR00T N1.7 policy, `convert '
        'litertlm` writes four LiteRT graphs per recipe and `convert onnx` '
        'five ONNX graphs per recipe; for a π0.5 policy, four of each per '
        'recipe. For a Whisper (tiny, base or small), '
        '`convert litertlm` writes a `.litertlm` per precision, its LiteRT '
        'graph with the speech-to-text metadata and the tokenizer, `convert '
        'tflite` that graph as a bare `model.tflite` per precision, the two '
        "signatures flutter_edge_ai_speech's Whisper profile calls, and "
        '`convert onnx` an onnxruntime-genai folder per execution provider and '
        'precision.',
    '',
    '## Pipeline',
    '',
    for (final (command, gloss) in WhatItDoes.steps) '- `$command`: $gloss',
    '',
    '## Supported models',
    '',
    '- Families `convert litertlm` exports: ${Formats.models}.',
    '- Tasks: ${Tasks.tasks}.',
    '- Inputs: ${Tasks.inputs}.',
    // `tune.METHODS`, `tune.DELIVERIES`, `--quantized-base`; the embedding
    // recipe refuses `--method` and takes `cli._EMBEDDING_RECIPE_FLAGS`.
    '- Fine-tuning: a language model takes ${Tasks.tuning} '
        '($kSiteOrigin${Tasks.tuningPath}); EmbeddingGemma 2 and bge-small-en-v1.5 are '
        'full fine-tunes with a measured recipe whose epochs, learning rate, batch, seed and '
        '(on text rows) token limit `tune`\'s flags set; a SmolVLA, GR00T N1.7 or π0.5 policy trains '
        'through LeRobot, `--method full` (the default) or `--method lora`, merged; a '
        'Whisper trains LoRA on its encoder and decoder, merged.',
    '- Precisions (`--recipe`): ${Formats.precisions}.',
    '',
    'Converted and compared with their float references end to end, each '
        'with a page of its own and the section that measured it:',
    '',
    for (final entry in kModelPages) run(entry),
    '',
    '## Where to run it',
    '',
    for (final group in WhereToRun.groups) ...[
      '### ${group.heading}',
      '',
      for (final place in group.places)
        '- ${place.name}: ${place.note} '
            '${[for (final (label, href) in place.links) '[$label]($href)'].join(', ')}',
      '',
    ],
    '## Install',
    '',
    '```',
    ...Hero.installCommands,
    '```',
    '',
    '## ${QuickStart.heading}',
    '',
    '```',
    ...QuickStart.commands,
    '```',
    '',
    '## Docs',
    '',
    '- [README]($kReadmeUrl): what litetune is, install, a four-command '
        'classifier example, the language-model matrix and the list of docs',
    '- [Docs]($kSiteOrigin/docs): $kDocsOverviewDescription',
    '- [$kQuickstartName]($kSiteOrigin${Quickstart.path}): '
        '$kQuickstartDescription',
    for (final entry in kDocs)
      '- [${docsTitles[entry.name] ?? entry.name}]'
          '($kSiteOrigin${entry.path}): ${kDocsDescriptions[entry.name]}',
    '- [Measurements]($kSiteOrigin/measurements): $kMeasurementsDescription',
    '- [Language models]($kSiteOrigin${ModelsTab.llm.path}): '
        '$kModelsDescription',
    '- [Embedding models]($kSiteOrigin${ModelsTab.embeddings.path}): '
        '$kEmbeddingsDescription',
    '- [Robot policies]($kSiteOrigin${ModelsTab.robots.path}): '
        '$kRobotsDescription',
    '- [Speech-to-text models]($kSiteOrigin${ModelsTab.speech.path}): '
        '$kSpeechDescription',
    '- [Changelog]($kSiteOrigin/changelog): $kChangelogDescription',
    '',
    '## Optional',
    '',
    '- [Full text]($kSiteOrigin$kLlmsFullTxtPath): README.md, the docs '
        'pages in reading order and MEASUREMENTS.md in one file',
    '- [Source]($kRepositoryUrl): the GitHub repository',
    '- [PyPI]($kPypiUrl): the published package',
    '',
  ].join('\n');
}

/// `/llms-full.txt`: the README, then [docs] -- each `docs/<name>.md` in
/// reading order -- then the measurements, as written.
String llmsFullTxt({
  required String readme,
  required List<String> docs,
  required String measurements,
}) => [readme, ...docs, measurements].join('\n\n');

/// A route's whole response as plain text instead of a rendered page.
///
/// `jaspr build` writes a route whose path has an extension to that file name
/// rather than to `index.html` (jaspr_cli 0.23.1 `build_command.dart:320-325`), so
/// a route at `/llms.txt` comes out as `build/jaspr/llms.txt`.
/// `jaspr-sitemap-data: false` keeps it out of `sitemap.xml`, which lists
/// pages (`build_command.dart:331-333`).
class TextFile extends StatelessComponent {
  const TextFile(this.text, {super.key});

  final String text;

  @override
  Component build(BuildContext context) {
    context.setHeader('Content-Type', 'text/plain; charset=utf-8');
    context.setHeader('jaspr-sitemap-data', 'false');
    context.setStatusCode(200, responseBody: text);
    return const Component.empty();
  }
}
