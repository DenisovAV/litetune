/// Where each `##` section of `MEASUREMENTS.md` is read on this site.
///
/// `/measurements` still renders the whole file, every heading at the id it
/// has always had, because README.md, `llms.txt` and published model cards
/// link into it. But it is no longer a page the site sends anyone to: a
/// section about a model is read on that model's page, and a section about
/// a method, a precision or a runtime on the docs page of that topic. This
/// table says which, for every `##` heading in the file, so a section cannot
/// be left on `/measurements` alone: `measurements_homes_test.dart` refuses
/// a heading the table does not name, a name the file has no heading for,
/// and a model a section never names.
library;

/// One section's places: the model pages that show it, by card slug
/// (`MeasuredRun.slug`), the docs page that shows it, by file name
/// (`DocsEntry.name`), and the day it was written.
///
/// [models] are the checkpoints the section measures in a table or a
/// heading of its own, not every one its prose mentions as a comparison:
/// "the task of the two Qwen families" does not put the section on Qwen3's
/// page. [date] is the author date `git blame` gives the section's heading
/// line (2026-12-26), the day the section was written or last retitled; a
/// model page lists its sections newest first by it.
typedef SectionHome = ({List<String> models, String? docs, String date});

/// The id `/measurements` gives the file's text before its first `##`: its
/// title's. That text says how every number in the file is taken, so it has
/// a docs home as a section does ([kPreambleDocs]).
const String kPreambleId = 'what-was-measured-and-what-it-established';

/// The docs page that shows the file's opening text.
const String kPreambleDocs = 'verify';

/// What goes before a heading id of `MEASUREMENTS.md` on a docs page: the
/// docs files have headings of their own with the same text ("Structured
/// output: JSON by a schema" is both a docs section and a measured one), and
/// a page holds an id once.
const String kDocsIdPrefix = 'measured-';

/// Every `##` section of `MEASUREMENTS.md`, by its GitHub id, in file order.
const Map<String, SectionHome> kSectionHomes = {
  'which-runtime-a-number-was-taken-on': (
    models: [],
    docs: 'verify',
    date: '2026-09-27',
  ),
  'the-headline-numbers': (
    models: ['functiongemma-270m'],
    docs: null,
    date: '2026-09-04',
  ),
  'a-second-family-and-the-second-scorer': (
    models: ['gemma-3-270m'],
    docs: null,
    date: '2026-09-06',
  ),
  'a-third-family-and-the-marker-the-vocabulary-did-not-know': (
    models: ['gemma-4-e2b'],
    docs: null,
    date: '2026-09-14',
  ),
  'a-fourth-family-and-the-first-that-is-not-gemma': (
    models: ['qwen3-0-6b'],
    docs: null,
    date: '2026-09-17',
  ),
  'the-same-family-four-times-the-size': (
    models: ['gemma-3-1b'],
    docs: null,
    date: '2026-09-20',
  ),
  'a-fifth-family-and-the-first-where-channelwise-four-bits-answered': (
    models: ['qwen2-5-0-5b-instruct'],
    docs: null,
    date: '2026-09-21',
  ),
  'the-two-qwen-families-one-size-up': (
    models: ['qwen3-1-7b', 'qwen2-5-1-5b-instruct'],
    docs: null,
    date: '2026-10-22',
  ),
  'three-more-families-granite-41-minicpm5-and-qwen-35': (
    models: ['granite-4-1-3b', 'minicpm5-1b', 'qwen3-5-0-8b', 'qwen3-5-2b'],
    docs: null,
    date: '2026-10-22',
  ),
  'liquidai-lfm25': (models: ['lfm2-5-350m'], docs: null, date: '2026-12-10'),
  'more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b': (
    models: ['lfm2-5-230m', 'lfm2-700m', 'lfm2-5-2-6b'],
    docs: null,
    date: '2026-12-14',
  ),
  // Gemma 4 E2B and E4B are measured here too, as the checkpoints Bolt was
  // post-trained from, but the section is about Bolt: their pages show
  // their own rows and name this section as the source (owner, 2026-12-26).
  'nvidia-nemotron-35-bolt-e2b-and-e4b': (
    models: ['nemotron-3-5-bolt-e2b', 'nemotron-3-5-bolt-e4b'],
    docs: null,
    date: '2026-12-15',
  ),
  'what-four-bits-cost': (
    models: [
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
    ],
    docs: 'formats',
    date: '2026-09-17',
  ),
  'int4-by-gptq': (
    models: [
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
      'lfm2-5-350m',
      'gemma-4-e2b',
    ],
    docs: 'formats',
    date: '2026-12-13',
  ),
  'int4-tuned-on-language-models': (
    models: [
      'gemma-3-270m',
      'qwen2-5-0-5b-instruct',
      'qwen3-5-0-8b',
      'gemma-4-e2b',
      'gemma-4-e4b',
      'nemotron-3-5-bolt-e2b',
      'nemotron-3-5-bolt-e4b',
    ],
    docs: 'formats',
    date: '2026-12-24',
  ),
  'int4-embeddings': (
    models: [
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
      'lfm2-5-350m',
    ],
    docs: 'formats',
    date: '2026-12-13',
  ),
  'int4-with-an-int8-table-and-head': (
    models: ['lfm2-5-350m'],
    docs: 'formats',
    date: '2026-12-31',
  ),
  'one-table-for-the-embedding-and-the-head': (
    models: [
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
      'lfm2-5-350m',
    ],
    docs: 'formats',
    date: '2026-12-13',
  ),
  'the-same-model-through-the-runtimes-tool-path': (
    models: ['functiongemma-270m'],
    docs: 'tasks',
    date: '2026-09-19',
  ),
  'gemma-4-e2b-through-the-runtimes-tool-path': (
    models: ['gemma-4-e2b'],
    docs: null,
    date: '2026-12-15',
  ),
  'nemotron-35-bolt-e2b-through-the-runtimes-tool-path': (
    models: ['nemotron-3-5-bolt-e2b', 'nemotron-3-5-bolt-e4b'],
    docs: null,
    date: '2026-12-15',
  ),
  'lfm2-and-lfm25-through-the-runtimes-tool-path': (
    models: ['lfm2-5-350m', 'lfm2-700m'],
    docs: null,
    date: '2026-12-15',
  ),
  'qwen3-and-qwen25-through-the-runtimes-tool-path': (
    models: ['qwen3-0-6b', 'qwen2-5-0-5b-instruct'],
    docs: null,
    date: '2026-12-15',
  ),
  'qwen35-through-the-runtimes-tool-path': (
    models: ['qwen3-5-0-8b', 'qwen3-5-2b'],
    docs: null,
    date: '2026-12-16',
  ),
  'structured-output-json-by-a-schema': (
    models: ['gemma-3-270m', 'qwen2-5-0-5b-instruct'],
    docs: 'tasks',
    date: '2026-12-09',
  ),
  'decisions-a-model-that-chooses-among-options': (
    models: [
      'functiongemma-270m',
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen3-1-7b',
      'qwen2-5-0-5b-instruct',
      'qwen2-5-1-5b-instruct',
      'qwen3-5-0-8b',
      'minicpm5-1b',
      'granite-4-1-3b',
      'gemma-4-e2b',
      'lfm2-5-vl-450m',
      'smolvlm2-500m',
      'internvl3-1b',
    ],
    docs: 'tasks',
    date: '2026-10-18',
  ),
  'embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file': (
    models: ['embeddinggemma-2'],
    docs: null,
    date: '2026-10-27',
  ),
  'bge-small-en-v15-a-decider-fine-tuned-and-exported': (
    models: ['bge-small-en-v1-5'],
    docs: null,
    date: '2026-12-25',
  ),
  'embeddinggemma-2-on-a-qualcomm-npu': (
    models: ['embeddinggemma-2'],
    docs: null,
    date: '2026-11-01',
  ),
  'embeddinggemma-2-convert---npu-and-verify---backend-npu-with-no-device-flags':
      (models: ['embeddinggemma-2'], docs: 'verify', date: '2026-12-05'),
  'embeddinggemma-2-on-images-beans': (
    models: ['embeddinggemma-2'],
    docs: null,
    date: '2026-11-04',
  ),
  'qwen35-4b-with-thinking-off': (
    models: ['qwen3-5-4b'],
    docs: null,
    date: '2026-12-23',
  ),
  'qwen-35-int4-blocks-stored-with-a-scale-of-0': (
    models: ['qwen3-5-0-8b'],
    docs: null,
    date: '2026-12-23',
  ),
  'qwen-35-as-onnx-folders': (
    models: ['qwen3-5-0-8b', 'qwen3-5-2b', 'qwen3-5-4b'],
    docs: null,
    date: '2026-12-23',
  ),
  'embeddinggemma-2-on-images-several-questions': (
    models: ['embeddinggemma-2'],
    docs: null,
    date: '2026-11-11',
  ),
  'llms-on-a-qualcomm-npu': (
    models: [
      'gemma-3-270m',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
      'minicpm5-1b',
    ],
    docs: 'verify',
    date: '2026-11-02',
  ),
  'the-cpu-and-the-gpu-on-a-mac': (
    models: ['functiongemma-270m', 'embeddinggemma-2'],
    docs: 'verify',
    date: '2026-10-30',
  ),
  'the-gpu-on-windows-and-linux': (
    models: ['gemma-3-270m', 'embeddinggemma-2'],
    docs: 'verify',
    date: '2026-11-06',
  ),
  'lora-files-on-one-base': (
    models: [
      'functiongemma-270m',
      'gemma-3-270m',
      'gemma-3-1b',
      'qwen3-0-6b',
      'qwen2-5-0-5b-instruct',
      'qwen3-5-0-8b',
      'minicpm5-1b',
      'lfm2-5-350m',
      'gemma-4-e2b',
    ],
    docs: 'formats',
    date: '2026-12-09',
  ),
  'the-same-checkpoints-as-onnx-folders': (
    models: ['gemma-3-270m', 'qwen2-5-0-5b-instruct'],
    docs: 'formats',
    date: '2026-12-07',
  ),
  'onnx-folders-per-execution-provider': (
    models: ['gemma-3-270m', 'qwen2-5-0-5b-instruct'],
    docs: 'formats',
    date: '2026-12-08',
  ),
  'minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders': (
    models: [
      'functiongemma-270m',
      'gemma-3-270m',
      'qwen3-0-6b',
      'qwen3-1-7b',
      'qwen2-5-0-5b-instruct',
      'qwen2-5-1-5b-instruct',
      'qwen3-5-0-8b',
      'qwen3-5-2b',
      'qwen3-5-4b',
      'minicpm5-1b',
      'granite-4-1-3b',
      'lfm2-5-350m',
      'lfm2-5-230m',
      'lfm2-700m',
      'lfm2-5-2-6b',
      'lfm2-5-vl-450m',
      'internvl3-1b',
    ],
    docs: 'formats',
    date: '2026-12-25',
  ),
  'litertlm-with-float32-and-float16-weights': (
    models: ['gemma-3-270m'],
    docs: 'formats',
    date: '2026-12-08',
  ),
  'a-lora-on-a-4-bit-base-qlora': (
    models: ['qwen3-1-7b', 'qwen3-8b', 'gemma-4-31b'],
    docs: 'reference',
    date: '2026-12-20',
  ),
  'training-on-torch-2150-and-transformers-5271': (
    models: ['gemma-3-270m', 'qwen3-5-0-8b', 'lfm2-5-350m'],
    docs: 'reference',
    date: '2026-12-21',
  ),
  'three-picture-models-lfm25-vl-450m-smolvlm2-500m-and-internvl3-1b': (
    models: ['lfm2-5-vl-450m', 'smolvlm2-500m', 'internvl3-1b'],
    docs: null,
    date: '2026-12-24',
  ),
  'smolvlm2-500m-on-video-clevrer': (
    models: ['smolvlm2-500m'],
    docs: null,
    date: '2026-12-28',
  ),
  'gemma-4-and-nemotron-35-bolt-tuned-on-pictures-and-audio-clips': (
    models: [
      'gemma-4-e2b',
      'gemma-4-e4b',
      'nemotron-3-5-bolt-e2b',
      'nemotron-3-5-bolt-e4b',
    ],
    docs: null,
    date: '2026-12-26',
  ),
  'whisper-tiny-base-and-small-on-fleurs-in-eight-languages': (
    models: ['whisper-tiny', 'whisper-base', 'whisper-small'],
    docs: null,
    date: '2026-12-31',
  ),
  'speech-to-text-whisper-on-fleurs-swahili': (
    models: ['whisper-tiny', 'whisper-base', 'whisper-small'],
    docs: null,
    date: '2026-12-27',
  ),
  'a-robot-policy-smolvla-in-libero': (
    models: ['smolvla'],
    docs: null,
    date: '2026-12-12',
  ),
  'a-robot-policy-gr00t-n17-in-libero': (
    models: ['gr00t-n1-7'],
    docs: null,
    date: '2026-12-13',
  ),
  'a-robot-policy-π05-in-libero': (
    models: ['pi05'],
    docs: null,
    date: '2026-12-25',
  ),
};

/// The sections [slug]'s page shows, newest first; two of one day in file
/// order.
List<String> sectionsForModel(String slug) {
  final ids = kSectionHomes.keys.toList();
  final mine = [
    for (final id in ids)
      if (kSectionHomes[id]!.models.contains(slug)) id,
  ];
  mine.sort((x, y) {
    final byDate = kSectionHomes[y]!.date.compareTo(kSectionHomes[x]!.date);
    return byDate != 0 ? byDate : ids.indexOf(x).compareTo(ids.indexOf(y));
  });
  return mine;
}

/// The sections docs page [name] shows, in file order.
List<String> sectionsForDocs(String name) => [
  for (final MapEntry(key: id, value: home) in kSectionHomes.entries)
    if (home.docs == name) id,
];
