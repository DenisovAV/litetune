import 'dart:convert';

import 'package:jaspr/dom.dart' show RawText;
import 'package:jaspr/jaspr.dart';

import 'models/embedding_models.dart';
import 'models/llm_models.dart';
import 'models/measured_cards.dart';
import 'models/model_page.dart';
import 'models/models_page.dart';
import 'theme/brand.dart';

/// Canonical production origin. Every SEO tag points here rather than at a
/// hosting-provider URL, so indexing settles on the custom domain.
const String kSiteOrigin = 'https://litetune.dev';

/// Platforms on which at least one litetune stage is supported. The landing
/// page separately names where the complete five-stage pipeline runs.
const String kOperatingSystems = 'Linux, macOS, Windows';

/// The licence, as SPDX publishes it. schema.org's `license` takes a URL or a
/// CreativeWork, not a bare identifier, so the JSON-LD gives the URL of
/// `Apache-2.0` on spdx.org.
const String kLicenseUrl = 'https://spdx.org/licenses/Apache-2.0.html';

/// Where the source lives and where the package is published. The JSON-LD
/// names both, and `/llms.txt` links them.
const String kRepositoryUrl = 'https://github.com/DenisovAV/litetune';
const String kPypiUrl = 'https://pypi.org/project/litetune/';

/// The terms the package is filed under, in the JSON-LD. The same subjects as
/// `keywords` in pyproject.toml, which is what PyPI shows.
const List<String> kKeywords = [
  'fine-tuning',
  'LoRA',
  'QLoRA',
  'LiteRT-LM',
  '.litertlm',
  'LiteRT',
  'Gemma',
  'FunctionGemma',
  'EmbeddingGemma',
  'Qwen',
  'LFM2',
  'Nemotron',
  'Granite',
  'MiniCPM',
  'bge-small-en-v1.5',
  'embeddings',
  'quantization',
  'GPTQ',
  'on-device',
  'edge AI',
  'NPU',
  'small language models',
  'ONNX',
  'onnxruntime-genai',
  'tool calling',
  'multimodal',
  'vision-language model',
  'SmolVLM2',
  'InternVL3',
  'Android',
  'Flutter',
  'robotics',
  'VLA',
  'SmolVLA',
  'GR00T',
  'π0.5',
  'LeRobot',
  'Whisper',
  'speech to text',
];

/// The one sentence that says what litetune is, in the "X is a Y that Z"
/// shape answer engines quote. `/llms.txt` opens with it and every indexed
/// page's JSON-LD gives it as the application's description, so the two cannot say
/// different things. The README's first line and `description` in
/// pyproject.toml, which PyPI shows, say the same in their own words.
const String kSummary =
    'litetune is an open-source command-line tool that fine-tunes a small '
    'language or embedding model on your data, converts it for on-device '
    'runtimes — LiteRT-LM, as a whole model or a small LoRA file on a shared '
    'base, ONNX Runtime GenAI, or ONNX Runtime for an embedding model — '
    'and checks the converted file against the model it came from, on CPU, GPU '
    'and NPU. A SmolVLA, GR00T N1.7 or π0.5 robot policy goes the same way, to '
    'LiteRT '
    'or ONNX, checked on its actions and on the tasks it completes in a '
    'simulator, and so does a Whisper speech-to-text model, checked on word '
    'error rate.';

/// Each page's `<title>` and meta description. Public because `/llms.txt`
/// describes the pages with the same words.
///
/// Titles stay within the ~60 characters a results page shows and lead with
/// what people search for, since nobody searches the name yet; descriptions
/// stay within ~155. `test/seo_test.dart` holds both limits. None carries a
/// score: numbers live on `/measurements` alone.
///
/// The landing description is the owner's sentence (2026-12-18), with the
/// embedding models added and "convert them to" made "for" to keep it within
/// 155. It names
/// the three runtimes `convert` writes for: LiteRT-LM and ONNX Runtime GenAI
/// for a language model (`convert litertlm`, `convert onnx`), LiteRT for a
/// robot policy (`convert litertlm` of SmolVLA, GR00T N1.7 or π0.5). It is the
/// page's `og:description` and `twitter:description` too ([seoHead] passes
/// one string to all three), so a link preview and a results page say the
/// same thing. It is not [kSummary]: that sentence describes the application
/// in the JSON-LD and opens `/llms.txt`, and has room for what this one leaves
/// out -- a whole model or a LoRA file, the NPU, the simulator.
const String kLandingTitle =
    'Fine-tune small language models for on-device use — litetune';

const String kLandingDescription =
    'Fine-tune small language models, embedding models and robot policies '
    'for LiteRT-LM, ONNX Runtime GenAI or LiteRT, and check them against the '
    'original.';

const String kChangelogTitle = 'litetune changelog — releases and fixes';

const String kChangelogDescription =
    'Every litetune release, newest first. A release that makes an earlier '
    'result wrong says so first, and says what to do about it.';

const String kMeasurementsTitle =
    'What quantization costs fine-tuned small models — litetune';

/// Names no recipe and no backend: int4 is measured on CPUs and a GPU
/// ("What four bits cost") but the NPU files are int8, so a recipe beside a
/// backend would claim a run that was not made. The robot policies are named
/// by what was measured on them, task success in LIBERO. Granite 4.1, LFM2,
/// LFM2.5, the three picture models (LFM2.5-VL, SmolVLM2, InternVL3) and
/// bge-small-en-v1.5 are measured too and left out: naming them as well takes
/// the description past 155 characters.
const String kMeasurementsDescription =
    'Accuracy of fine-tuned Gemma, Qwen, MiniCPM5, EmbeddingGemma 2 and '
    'Whisper after conversion for LiteRT-LM and ONNX, and VLA task success, '
    'with intervals.';

const String kModelsTitle =
    'Gemma, Qwen and other LLMs for LiteRT-LM and ONNX — litetune';

const String kEmbeddingsTitle =
    'EmbeddingGemma 2 and bge-small-en-v1.5 fine-tunes — litetune';

const String kRobotsTitle =
    'Robot policies (VLA) for LiteRT and ONNX — litetune';

const String kSpeechTitle =
    'Whisper speech to text for LiteRT and ONNX — litetune';

/// The families on the cards, in card order: each card's name without its
/// size and variant -- `Gemma 3 270M` and `Gemma 3 1B` are `Gemma 3`.
///
/// Shortened so that the list of `/models` fits a results page: two versions
/// of one family are one entry (`Gemma 3 and 4`), a version between two words
/// is left out (`Nemotron Bolt`), and a name whose first word is already an
/// entry is one entry with it (`LFM2.5 VL` is under `LFM2.5`).
List<String> _families(List<MeasuredRun> runs) {
  final size = RegExp(r'^(\d+(\.\d+)?[BM]|E\dB|Instruct)$');
  final version = RegExp(r'^\d+(\.\d+)?$');
  final names = <String>[];
  final seen = <String>{};
  for (final run in runs) {
    final words = [
      for (final word in run.name.split(' '))
        if (!size.hasMatch(word)) word,
    ];
    if (words.length > 2 && version.hasMatch(words[1])) words.removeAt(1);
    final name = words.join(' ');
    if (!seen.add(name) || names.contains(words.first)) continue;
    final same = names.indexWhere(
      (n) =>
          words.length == 2 &&
          version.hasMatch(words[1]) &&
          n.startsWith('${words.first} ') &&
          version.hasMatch(n.split(' ')[1]),
    );
    if (same >= 0) {
      names[same] = '${names[same]} and ${words[1]}';
    } else {
      names.add(name);
    }
  }
  return names;
}

String _list(List<String> items) => items.length < 2
    ? items.join()
    : '${items.sublist(0, items.length - 1).join(', ')} and ${items.last}';

/// Read from the cards, so a card added to `/models` is named here too. The
/// formats are left to the title: with Nemotron 3.5 Bolt's card, naming them
/// here as well takes the description past 155 characters, and with the three
/// picture models' cards "tuned and" went too.
final String kModelsDescription =
    '${_list(_families(LlmModels.measured))}, checked against float.';

/// What the cards say: a decider fine-tuned, as a .litertlm (EmbeddingGemma
/// 2 written into Google's, bge-small-en-v1.5 exported) or an ONNX graph
/// (bge-small-en-v1.5), run on a CPU and a GPU, and EmbeddingGemma 2 on a
/// Qualcomm NPU (MEASUREMENTS.md, the sections of the two models). The
/// description names only what both have run on, CPU and GPU, to fit 155.
final String kEmbeddingsDescription =
    '${_list(_families(EmbeddingModels.measured))} fine-tuned as on-device '
    'deciders, as a .litertlm or an ONNX graph, and checked against float on '
    'CPU and GPU.';

/// SmolVLA, GR00T N1.7 and π0.5 converted to LiteRT and to ONNX and checked
/// against the float policy offline and by task success in LIBERO
/// (MEASUREMENTS.md: both formats on SmolVLA and GR00T in LIBERO; π0.5's
/// four recipes against the float policy in `convert` and through offline
/// `verify`, and its LiteRT and ONNX int8 in LIBERO).
const String kRobotsDescription =
    'SmolVLA, GR00T N1.7 and π0.5 robot policies, converted to LiteRT and ONNX, '
    'checked against the float policy offline and by task success in LIBERO.';

/// Whisper tiny, base and small tuned with LoRA, converted to LiteRT and to
/// ONNX and checked against the tuned checkpoint on word error rate
/// (docs/tasks.md, *Speech to text: a Whisper*; `SpeechModels`).
const String kSpeechDescription =
    'Whisper tiny, base and small fine-tuned on speech with LoRA, converted '
    'to LiteRT and ONNX, and checked against the tuned model on word error '
    'rate.';

/// A model page's `<h1>`, and its title before the site's name: the model,
/// what litetune does to it, the formats it converts it to ([ModelFormat],
/// none it does not) and what the page measures.
///
/// The shape is the owner's (2026-12-18): "Qwen3 0.6B fine-tuned for
/// LiteRT-LM and ONNX: conversion cost". Every language-model and embedding
/// run behind a card is a fine-tune, so the word is the run's; a robot
/// policy's card is a checkpoint its publisher fine-tuned and litetune
/// converted, so its page says "converted", and it measures task success in
/// LIBERO's simulator rather than a cost on held-out rows. A Whisper's card is
/// a run litetune tuned, so it takes the fine-tune shape.
String modelPageHeading(ModelPageEntry entry) {
  final run = entry.run;
  final formats = _list([for (final format in run.formats) format.label]);
  return entry.tab == ModelsTab.robots
      ? '${run.name} converted for $formats: task success'
      : '${run.name} fine-tuned for $formats: conversion cost';
}

/// A model page's `<title>`. Longer than the 60 characters the other titles
/// keep to, by the shape above: a results page cuts the site's name first.
String modelPageTitle(ModelPageEntry entry) =>
    '${modelPageHeading(entry)} — litetune';

/// A model page's description: the task its run measured, the formats
/// litetune converts it to, the held-out count, and no score.
///
/// The task is read off the card's scorer: every exact-text card of pictures
/// is a beans fine-tune, every other exact-text card a banking77 one and
/// FunctionGemma's tool-call card a tool-call one (`model_pages_test.dart`
/// holds each page's section to the word); the
/// count is the card's own (`how`), held-out rows or, for a Whisper, held-out
/// clips.
String modelPageDescription(ModelPageEntry entry) {
  final run = entry.run;
  final formats = _list([for (final format in run.formats) format.label]);
  final rows = RegExp(r'([\d,]+) held-out rows').firstMatch(run.how)?.group(1);
  final measured = rows == null ? '' : ' on $rows held-out rows';
  final heldOutClips = RegExp(
    r'([\d,]+) held-out [A-Za-z ]*clips',
  ).firstMatch(run.how)?.group(1);
  final clips = heldOutClips == null ? '' : ' on $heldOutClips held-out clips';
  return switch (entry.tab) {
    ModelsTab.llm =>
      // A run tuned on text, pictures and clips has three held-out counts,
      // which the card's own line names; the description names none.
      '${run.name} fine-tuned ${modelTask(run)}, converted to $formats: '
          'conversion cost'
          '${run.how.contains('pictures and clips') ? '' : measured}, '
          'with intervals.',
    // An embedding model with an ONNX file is one litetune exports from the
    // checkpoint itself; one without is grafted into Google's own .litertlm
    // (`embedding_models.py`: `EXPORT` writes both, `GRAFT` refuses ONNX).
    ModelsTab.embeddings when run.formats.contains(ModelFormat.onnx) =>
      '${run.name} fine-tuned as an on-device decider and exported to '
          '$formats: what conversion cost$measured, with intervals.',
    ModelsTab.embeddings =>
      '${run.name} fine-tuned as an on-device decider, written into '
          "Google's $formats file: what conversion cost$measured, with "
          'intervals.',
    ModelsTab.robots =>
      '${run.name} converted by litetune to $formats: task success in LIBERO '
          'against the float policy, with intervals.',
    ModelsTab.speech =>
      '${run.name} fine-tuned with LoRA on Swahili speech (FLEURS), '
          'converted to $formats: word error '
          'rate$clips against the tuned model.',
  };
}

/// What a language model's measured run was fine-tuned for, from its scorer.
String modelTask(MeasuredRun run) => run.how.startsWith('tool-call')
    ? 'for tool calls'
    : run.how.startsWith('exact-text scoring of pictures') &&
          run.how.contains('video clips')
    ? 'on bean leaves and on video questions'
    : run.how.startsWith('exact-text scoring of pictures')
    ? 'to label images of bean leaves'
    : run.how.startsWith('exact-text') && run.how.contains('pictures and clips')
    ? 'on banking77, beans and Speech Commands'
    : run.how.startsWith('exact-text')
    ? 'as a banking77 intent classifier'
    : throw StateError('${run.name}: no task for the scorer "${run.how}"');

/// `/docs`, the overview: the eight pages in reading order, named by what
/// README.md's *Docs* list names them for.
const String kDocsOverviewTitle =
    'litetune docs: data, models, tasks, formats, apps, verify';

const String kDocsOverviewDescription =
    'The litetune docs in reading order: your data, models and inputs, tasks, '
    'what you ship, loading it in an app, verify, limitations and reference.';

/// `/docs/quickstart`, README.md's *From your data to a shippable bundle*:
/// the five commands it names, the classifier it walks through and the ONNX
/// path beside it.
const String kQuickstartName =
    'Quickstart: from your data to a shippable bundle';

const String kQuickstartTitle = '$kQuickstartName — litetune';

const String kQuickstartDescription =
    'The five commands from JSONL rows to a model you ship: prepare, tune, '
    'convert, verify and bundle; a classifier walked through, and the ONNX '
    'path.';

/// Each docs page's `<title>` and description, by the file's name in
/// `docs/` (`lib/docs/docs_index.dart`). Each says what question its page
/// answers, in the words of README.md's *Docs* list and the file's own
/// headings; none carries a number, since the pages' numbers are the files'
/// own and `/measurements` is where a score is read.
const Map<String, String> kDocsTitles = {
  'data': 'Training data for litetune: JSONL rows, LeRobot episodes',
  'models': 'Models: LLMs, embeddings, Whisper, VLAs, image, audio, video',
  'tasks': 'Tuning, JSON, tool calls, decisions, speech, robot actions',
  'formats': 'What litetune ships: .litertlm, ONNX, LoRA, NPU, LiteRT',
  'apps': 'Load a litetune model in your app: runtimes and setup',
  'verify': 'What litetune verify checks against the float model',
  'limitations': 'litetune limitations: what is broken, what is not built',
  'reference': 'litetune reference: install, devices, flags, exit codes',
};

const Map<String, String> kDocsDescriptions = {
  'data':
      'The JSONL rows litetune reads, how a row\'s shape declares the task, '
      'what prepare checks, the held-out split, and LeRobot datasets split by '
      'episode.',
  'models':
      'Which language models each litetune path accepts, the embedding '
      'models, Whisper, SmolVLA, GR00T N1.7 and π0.5, and rows with images, '
      'audio or video.',
  'tasks':
      'How to tune (full, LoRA, QLoRA, a LoRA file) and what a model does: '
      'completion, JSON by a schema, tool calls, decisions, speech to text, '
      'robot actions.',
  'formats':
      'The .litertlm file and its precisions, the bundle step, ONNX folders, '
      'LoRA files, NPU targets, Gemma 4 towers, and LiteRT and ONNX for '
      'Whisper and VLAs.',
  'apps':
      'Which runtimes and apps load what litetune converts, what the app sets '
      'up, holding a reply to a schema, and serving a tool-calling model.',
  'verify':
      'How verify compares a converted model with the float model, how to see '
      'which held-out rows were wrong, and what litetune checks for you.',
  'limitations':
      'What is broken, the limits on the numbers, the conditions on a 4-bit '
      'base, int4 by GPTQ, Qwen 3.5, Gemma 4, Bolt, LFM, Whisper and VLAs, '
      'what is not built.',
  'reference':
      'Install in detail, the runtime each litetune version measures on, the '
      'device each stage uses, LoRA on a 4-bit base (QLoRA), --resume, flags and exit '
      'codes.',
};

/// The social card, `web/images/og-image-2.png`, drawn by `tool/og_image.py`.
///
/// The file name carries a number because `firebase.json` caches images as
/// immutable for a year: a redrawn card needs a new name. The previous
/// `og-image.png` stays in `web/images/`, so previews that cached its URL
/// still resolve.
const String kOgImagePath = '/images/og-image-2.png';
const int kOgImageWidth = 1200;
const int kOgImageHeight = 630;
const String kOgImageAlt =
    'litetune: fine-tune small models, convert for LiteRT-LM or ONNX, verify '
    'against the float model on CPU, GPU and NPU.';

/// Google Fonts for the two Plex faces the page uses.
///
/// Preconnect first: the stylesheet at fonts.googleapis.com immediately pulls
/// font files from fonts.gstatic.com, and without the second hint that
/// connection is only opened after the CSS parses.
List<Component> fontLinks() => [
  Component.element(
    tag: 'link',
    attributes: const {
      'rel': 'preconnect',
      'href': 'https://fonts.googleapis.com',
    },
  ),
  Component.element(
    tag: 'link',
    attributes: const {
      'rel': 'preconnect',
      'href': 'https://fonts.gstatic.com',
      'crossorigin': '',
    },
  ),
  Component.element(
    tag: 'link',
    attributes: const {
      'rel': 'stylesheet',
      'href':
          'https://fonts.googleapis.com/css2'
          '?family=IBM+Plex+Mono:wght@300;400;500;600'
          '&family=IBM+Plex+Sans:wght@200;300;400;500'
          '&display=swap',
    },
  ),
];

/// The site's icons, every page's head: the SVG, a 48x48 PNG for search
/// results, Apple's 180x180 touch icon, and the manifest that lists them.
/// The PNGs are drawn from the SVG by `tool/icons.py`; the manifest's colours
/// are `Brand`'s dark background, as `theme-color` is.
List<Component> iconLinks() => [
  for (final attributes in kIconLinks)
    Component.element(tag: 'link', attributes: attributes),
];

/// The attributes of each icon link, in the order the head carries them.
const List<Map<String, String>> kIconLinks = [
  {'rel': 'icon', 'type': 'image/svg+xml', 'href': '/favicon.svg'},
  {
    'rel': 'icon',
    'type': 'image/png',
    'sizes': '48x48',
    'href': '/favicon-48x48.png',
  },
  {
    'rel': 'apple-touch-icon',
    'sizes': '180x180',
    'href': '/apple-touch-icon.png',
  },
  {'rel': 'manifest', 'href': '/site.webmanifest'},
];

/// Builds the `<head>` tags for a page: canonical, robots, Open Graph,
/// Twitter Card and JSON-LD.
///
/// [description] describes the page. The JSON-LD block describes the
/// application instead, with [kSummary] on every page.
///
/// [image] is the page's share image, 1200x630 like the site's own card
/// ([kOgImageWidth], [kOgImageHeight]), and [imageAlt] what it says; a model
/// page passes its own (`ModelPageEntry.ogImagePath`).
///
/// [version] is the package version the page was built from; the JSON-LD
/// gives it as `softwareVersion` when it is passed.
List<Component> seoHead({
  required String title,
  required String description,
  String? version,
  String path = '/',
  String image = kOgImagePath,
  String imageAlt = kOgImageAlt,
}) {
  final url = '$kSiteOrigin$path';
  final imageUrl = '$kSiteOrigin$image';

  Component meta(String key, String value, {bool property = false}) {
    return Component.element(
      tag: 'meta',
      attributes: {property ? 'property' : 'name': key, 'content': value},
    );
  }

  return [
    Component.element(
      tag: 'link',
      attributes: {'rel': 'canonical', 'href': url},
    ),
    ...iconLinks(),
    meta('robots', 'index, follow'),
    // Matches the dark default in brand.dart, so the browser chrome does not
    // flash white before the stylesheet lands.
    meta('theme-color', Brand.darkBackgroundHex),
    meta('og:type', 'website', property: true),
    meta('og:site_name', 'litetune', property: true),
    meta('og:locale', 'en_US', property: true),
    meta('og:title', title, property: true),
    meta('og:description', description, property: true),
    meta('og:url', url, property: true),
    meta('og:image', imageUrl, property: true),
    meta('og:image:type', 'image/png', property: true),
    meta('og:image:width', '$kOgImageWidth', property: true),
    meta('og:image:height', '$kOgImageHeight', property: true),
    meta('og:image:alt', imageAlt, property: true),
    meta('twitter:card', 'summary_large_image'),
    meta('twitter:title', title),
    meta('twitter:description', description),
    meta('twitter:image', imageUrl),
    meta('twitter:image:alt', imageAlt),
    Component.element(
      tag: 'script',
      attributes: const {'type': 'application/ld+json'},
      children: [
        RawText(
          jsonEncode(
            applicationJsonLd(description: kSummary, version: version),
          ),
        ),
      ],
    ),
  ];
}

/// The JSON-LD object every page carries: the application, not the page.
///
/// Typed as both `SoftwareApplication` and `SoftwareSourceCode`, because
/// `codeRepository` and `programmingLanguage` are properties of the second
/// and `softwareVersion`, `downloadUrl` and `operatingSystem` of the first.
Map<String, Object> applicationJsonLd({
  required String description,
  String? version,
}) => {
  '@context': 'https://schema.org',
  '@type': ['SoftwareApplication', 'SoftwareSourceCode'],
  'name': 'litetune',
  'applicationCategory': 'DeveloperApplication',
  'operatingSystem': kOperatingSystems,
  'description': description,
  'url': kSiteOrigin,
  'image': '$kSiteOrigin$kOgImagePath',
  if (version != null) 'softwareVersion': version,
  'codeRepository': kRepositoryUrl,
  'programmingLanguage': 'Python',
  'downloadUrl': kPypiUrl,
  'sameAs': [kRepositoryUrl, kPypiUrl],
  'keywords': kKeywords.join(', '),
  'license': kLicenseUrl,
  'author': {'@type': 'Person', 'name': 'Sasha Denisov'},
  'offers': {'@type': 'Offer', 'price': '0', 'priceCurrency': 'USD'},
};
