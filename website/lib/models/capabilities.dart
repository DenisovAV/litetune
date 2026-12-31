/// What litetune does with a model, the same block on every model page:
/// how it tunes, what it converts to, at which precisions, on which
/// accelerators, on which inputs, which tasks, and the commands for that
/// checkpoint.
///
/// A language model's rows are read from README.md's *Language models*
/// table at build time ([readmeMatrix]), the one place the repository says
/// what each path accepts, so a page cannot drift from it; its tool-call row
/// from the README's sentence under that table ([kToolCallSlugs], which
/// `capabilities_test.dart` checks against the sentence). The embedding
/// models and the robot policies have no row there: theirs are what
/// `docs/models.md` and `docs/formats.md` say of them, under the headings
/// they link.
library;

import 'measured_cards.dart';

/// One line of the block: what it is about, what it says, and where the
/// docs say more. [value] may hold `` `code` ``.
typedef CapabilityRow = ({String label, String value, String? link});

/// A model's block: its rows, then the commands that tune and convert it,
/// with a line saying what they assume.
typedef Capabilities = ({
  List<CapabilityRow> rows,
  String commands,
  String commandsNote,
});

/// README.md's *Language models* table: each row's cells by column heading,
/// keyed by the row's model name. Refused when the table is missing, so a
/// renamed section fails the build rather than emptying every page.
Map<String, Map<String, String>> readmeMatrix(String readme) {
  final lines = readme.split('\n');
  final start = lines.indexWhere(
    (line) => line.startsWith('| model | measured end to end |'),
  );
  if (start < 0) {
    throw StateError(
      "README.md has no '| model | measured end to end |' table; the model "
      'pages read their capabilities from it',
    );
  }
  List<String> cells(String line) {
    final row = line.trim();
    return [
      for (final cell in row.substring(1, row.length - 1).split(' | '))
        cell.trim(),
    ];
  }

  final headings = cells(lines[start]);
  final rows = <String, Map<String, String>>{};
  for (final line in lines.skip(start + 2)) {
    if (!line.startsWith('|')) break;
    final row = cells(line);
    if (row.length != headings.length) {
      throw StateError(
        "README.md's '| model | measured end to end |' table has a row of "
        '${row.length} cells under ${headings.length} headings: $line',
      );
    }
    rows[row.first] = {
      for (final (i, heading) in headings.indexed) heading: row[i],
    };
  }
  return rows;
}

/// The README row a card's model is in, where its name is not the card's:
/// Qwen 3.5's sizes share one row.
const Map<String, String> kReadmeRowOf = {
  'qwen3-5-0-8b': 'Qwen 3.5',
  'qwen3-5-2b': 'Qwen 3.5',
  'qwen3-5-4b': 'Qwen 3.5',
};

/// The cards whose model takes tool calls through the runtime
/// (`--declarations`), as README.md's sentence under the table names them.
const Set<String> kToolCallSlugs = {
  'functiongemma-270m',
  'gemma-4-e2b',
  'gemma-4-e4b',
  'gemma-4-31b',
  'nemotron-3-5-bolt-e2b',
  'nemotron-3-5-bolt-e4b',
  'qwen3-0-6b',
  'qwen3-1-7b',
  'qwen3-8b',
  'qwen2-5-0-5b-instruct',
  'qwen2-5-1-5b-instruct',
  'qwen3-5-0-8b',
  'qwen3-5-2b',
  'qwen3-5-4b',
  'lfm2-5-350m',
  'lfm2-700m',
  'lfm2-5-vl-450m',
};

const _howToTune = '/docs/tasks#how-to-tune-full-lora-qlora-or-a-lora-file';
const _loraFiles = '/docs/formats#lora-files-on-one-base';
const _onnx = '/docs/formats#an-onnx-folder-for-onnxruntime-genai-convert-onnx';
const _litertlm =
    '/docs/formats#a-litertlm-bundle-for-litert-lm-convert-litertlm';
const _toolCalls = '/docs/tasks#tool-calling-through-the-runtime';
const _json = '/docs/tasks#structured-output-json-by-a-schema';
const _decisions = '/docs/tasks#decisions-a-model-that-chooses-among-options';
const _models = '/docs/models#language-models';

/// A README cell as a yes or a no: "refused (why)", "no (why)" and "no" are
/// a no, anything else a yes.
bool _yes(String cell) => !RegExp(r'^(no|refused)\b').hasMatch(cell);

/// [run]'s block. [readme] is README.md as written.
Capabilities capabilitiesOf(MeasuredRun run, String readme) {
  if (run.inputs case [ModelInput.audio]) return _speech(run);
  if (run.formats.contains(ModelFormat.litert)) return _policy(run);
  if (run.output == ModelOutput.vector) return _embedding(run);
  final name = kReadmeRowOf[run.slug] ?? run.name;
  final row = readmeMatrix(readme)[name];
  if (row == null) {
    throw StateError(
      "README.md's Language models table has no row '$name' for ${run.slug}; "
      'add one, or name its row in kReadmeRowOf',
    );
  }
  final lora = row['LoRA files']!;
  final onnx = row['`convert onnx`']!;
  final npu = row['NPU (Qualcomm)']!;
  final images = _yes(row['images']!);
  final audio = _yes(row['audio']!);
  final video = _yes(row['video']!);
  // `prepare` refuses a row with a picture, a clip or a video that carries
  // declarations or reads as a decision (`prepare.py`, the `llm_images`,
  // `llm_audio` and `llm_video` refusals), so on such a model they work on
  // text rows.
  final onText = images || audio || video ? ', on text rows' : '';
  // `tune` refuses a picture, a clip or a video under any `--method` but
  // lora (`tune.py`, the picture and audio checks; a video's frames train
  // as pictures).
  final media = [
    if (images) 'images',
    if (audio) 'audio',
    if (video) 'video',
  ].join(' or ');
  return (
    rows: [
      (
        label: 'How it tunes',
        value:
            '${media.isEmpty ? 'a full fine-tune (the default)' : 'on text rows a full fine-tune (the default)'}'
            ', LoRA (`--method lora`), and a LoRA on a 4-bit base (QLoRA, '
            '`--quantized-base`) on text rows'
            '${images ? ' and rows with images' : ''} on CUDA, and on text rows on a '
            'Mac GPU, chosen for you when the bfloat16 base does not fit the GPU'
            '${media.isEmpty ? '' : '; rows with $media train with LoRA only (`--method lora`, merged)'}',
        link: _howToTune,
      ),
      (
        label: 'LoRA file on a shared base',
        value: !_yes(lora)
            ? 'not for this model'
            : lora.startsWith('attention only')
            ? 'yes, on the attention projections (`--delivery adapter`)'
            : 'yes, on the attention and MLP projections '
                  '(`--delivery adapter`)',
        link: _loraFiles,
      ),
      (
        label: 'Converts to',
        value: _yes(onnx)
            ? 'a `.litertlm` file for LiteRT-LM, and an ONNX folder for '
                  'ONNX Runtime GenAI'
            : 'a `.litertlm` file for LiteRT-LM; `convert onnx` refuses it',
        link: _yes(onnx) ? _litertlm : _onnx,
      ),
      (
        label: 'Precisions',
        value: 'fp32 · fp16 · int8 · int4 · int4-tuned (tuned on a GPU)',
        link: _litertlm,
      ),
      (
        label: 'Qualcomm NPU',
        value: _yes(npu)
            ? 'yes, `convert litertlm --npu`'
            : 'not for this model',
        link: _models,
      ),
      (
        label: 'Tunes on',
        value: [
          'Text',
          if (images) 'Images',
          if (audio) 'Audio',
          if (video) 'Video',
        ].join(', '),
        link: _models,
      ),
      (
        label: 'Tool calls through the runtime',
        value: kToolCallSlugs.contains(run.slug)
            ? 'yes, `--declarations`$onText'
            : 'no call format recorded for this model',
        link: _toolCalls,
      ),
      (label: 'JSON by a schema', value: 'yes, on text rows', link: _json),
      (
        label: 'Decisions among options',
        value: 'yes, `--questions`$onText',
        link: _decisions,
      ),
    ],
    commands:
        'litetune prepare --data rows.jsonl --output-dir data \\\n'
        '    --tokenizer ${run.hubId} --context-length 512\n'
        'litetune tune --model ${run.hubId} --data data/train.jsonl \\\n'
        '    --output-dir tuned --method lora\n'
        'litetune convert litertlm --model tuned/model --output-dir artifacts \\\n'
        '    --recipe int8 --recipe int4\n'
        'litetune verify --model artifacts/int8/<name>.litertlm \\\n'
        '    --reference tuned/model --data data/heldout.jsonl',
    commandsNote:
        'On your own rows of text (`prompt` and `target`), LoRA merged into '
        'the checkpoint; leave out `--method` for a full fine-tune. Take '
        '`<name>` from the path `convert` prints for that precision.',
  );
}

/// An embedding model's block, from `docs/models.md`'s section on it and
/// `docs/formats.md`'s on its files. Refused for a card with no block here,
/// so a third embedding model cannot inherit another's.
Capabilities _embedding(MeasuredRun run) => switch (run.slug) {
  'embeddinggemma-2' => _embeddingGemma2(run),
  'bge-small-en-v1-5' => _bgeSmall(run),
  _ => throw StateError(
    'capabilities.dart has no block for the embedding model ${run.slug}',
  ),
};

const _embeddingTunes =
    '/docs/tasks#decisions-on-an-embedding-model-embeddinggemma-2-and-bge-small-en-v15';

/// EmbeddingGemma 2: grafted into Google's file, int4 or int8
/// (`docs/models.md`, *convert litertlm*), refused by `convert onnx`
/// (`docs/formats.md`), and compiled for a Qualcomm or an Intel NPU from the
/// int8 graft (`docs/formats.md`, *EmbeddingGemma 2 on NPUs*).
Capabilities _embeddingGemma2(MeasuredRun run) => (
  rows: [
    (
      label: 'How it tunes',
      value:
          'a measured recipe of its own, for decisions among your options; '
          '`--epochs`, `--learning-rate`, `--batch-size`, `--seed` and, on '
          'text rows, `--max-seq-length` set its values, `--method` is refused',
      link: _embeddingTunes,
    ),
    (
      label: 'Converts to',
      value:
          "a `.litertlm` file for LiteRT-LM, written into Google's own; "
          '`convert onnx` refuses it',
      link: '/docs/models#embeddinggemma-2-an-embedding-model',
    ),
    (
      label: 'Precisions',
      value: "int4 (the default, Google's size) · int8 (`--weights int8`)",
      link: '/docs/models#embeddinggemma-2-an-embedding-model',
    ),
    (
      label: 'Qualcomm NPU',
      value: 'yes, `convert litertlm --npu`, from the int8 file',
      link: '/docs/formats#embeddinggemma-2-on-npus',
    ),
    (
      label: 'Intel NPU',
      value: 'yes, `convert litertlm --npu PTL` or `LNL`, from the int8 file',
      link: '/docs/formats#embeddinggemma-2-on-npus',
    ),
    (
      label: 'Tunes on',
      value: 'Text, Images',
      link: '/docs/models#embeddinggemma-2-on-images',
    ),
  ],
  commands:
      'litetune prepare --data rows.jsonl --questions questions.json \\\n'
      '    --output-dir data --context-length 128 \\\n'
      '    --base-model ${run.hubId} --tokenizer ${run.hubId}\n'
      'litetune tune --model ${run.hubId} --data data/train.jsonl \\\n'
      '    --decision data/decision.json --output-dir tuned\n'
      'litetune convert litertlm --model tuned/model --output-dir artifacts',
  commandsNote:
      'On your own rows and the options they choose among, as '
      '`docs/models.md` writes it.',
);

/// bge-small-en-v1.5: EmbeddingGemma 2's recipe, then the checkpoint itself
/// exported as a `.litertlm` and an ONNX graph in four precisions, no NPU
/// file (`docs/models.md`, *bge-small-en-v1.5*).
Capabilities _bgeSmall(MeasuredRun run) => (
  rows: [
    (
      label: 'How it tunes',
      value:
          "EmbeddingGemma 2's measured recipe, for decisions among your "
          'options; `--epochs`, `--learning-rate`, `--batch-size`, `--seed` and '
          '`--max-seq-length` set its values, `--method` is refused',
      link: _embeddingTunes,
    ),
    (
      label: 'Converts to',
      value:
          'a `.litertlm` file for LiteRT-LM, and an ONNX graph for ONNX '
          'Runtime',
      link: '/docs/formats#an-embedding-model-exported-bge-small-en-v15',
    ),
    (
      label: 'Precisions',
      value:
          'fp32 · fp16 · int8 · int4 (by GPTQ in the `.litertlm`, rounded '
          'to nearest in ONNX)',
      link: '/docs/formats#an-embedding-model-exported-bge-small-en-v15',
    ),
    (
      label: 'Qualcomm NPU',
      value: 'not for this model',
      link:
          '/docs/models#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint',
    ),
    (
      label: 'Tunes on',
      value: 'Text',
      link:
          '/docs/models#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint',
    ),
  ],
  commands:
      'litetune prepare --data rows.jsonl --questions questions.json \\\n'
      '    --output-dir data --context-length 128 \\\n'
      '    --base-model ${run.hubId} --tokenizer ${run.hubId}\n'
      'litetune tune --model ${run.hubId} --data data/train.jsonl \\\n'
      '    --decision data/decision.json --output-dir tuned\n'
      'litetune convert litertlm --model tuned/model --output-dir artifacts\n'
      'litetune convert onnx --model tuned/model --output-dir onnx',
  commandsNote:
      'On your own rows and the options they choose among, as '
      '`docs/models.md` writes it; each `convert` writes all four '
      'precisions.',
);

const _speechTask = '/docs/tasks#speech-to-text-a-whisper';
const _speechFiles =
    '/docs/formats#a-whisper-convert-litertlm-convert-tflite-and-convert-onnx';

/// A Whisper's block, from `docs/tasks.md`'s *Speech to text: a Whisper*
/// and `docs/formats.md`'s *A Whisper*. `tune` refuses `--quantized-base`
/// and `--delivery` on a Whisper (`stt_tune.OTHER_FLAGS`), so there is no
/// QLoRA and no LoRA file here; `docs/verify.md` says an NPU does not apply.
Capabilities _speech(MeasuredRun run) => (
  rows: [
    (
      label: 'How it tunes',
      value:
          'LoRA on the encoder and the decoder, merged (the default), or a '
          'full fine-tune (`--method full`)',
      link: _speechTask,
    ),
    (
      label: 'LoRA file on a shared base',
      value: 'not for this model',
      link: _speechTask,
    ),
    (
      label: 'Converts to',
      value:
          "a .litertlm holding a two-signature LiteRT graph (`encode`, "
          '`decode`) with its speech-to-text metadata and tokenizer, that '
          'graph as a bare model.tflite, and '
          'onnxruntime-genai folders for the CPU, CUDA and WebGPU',
      link: _speechFiles,
    ),
    (
      label: 'Precisions',
      value: 'fp32 · fp16 · int8 · int4',
      link: _speechFiles,
    ),
    (label: 'Qualcomm NPU', value: 'not for this model', link: _speechTask),
    (label: 'Tunes on', value: 'Audio', link: _speechTask),
    (
      label: 'Checked',
      value:
          'word error rate against the tuned checkpoint on held-out clips; '
          'a LiteRT file on the CPU or the GPU, an ONNX folder on the '
          'provider it was built for',
      link: _speechTask,
    ),
  ],
  commands:
      'litetune prepare --data rows.jsonl --base-model ${run.hubId} \\\n'
      '    --output-dir split\n'
      'litetune tune --model ${run.hubId} --data split/split.json \\\n'
      '    --output-dir tuned\n'
      'litetune convert litertlm --model tuned --output-dir conv\n'
      'litetune convert onnx --model tuned --output-dir onnx\n'
      'litetune verify --model conv/int8 --reference tuned \\\n'
      '    --data split/split.json',
  commandsNote:
      'On your own clips (16 kHz mono WAV, at most 30 s) and their '
      'transcripts, as `docs/tasks.md` writes it; each `convert` writes all '
      'four precisions.',
);

/// Where `verify` runs each robot policy's files, by card slug: a LiteRT
/// folder on the accelerators `vla_verify.ACCELERATORS` names, π0.5's on the
/// CPU and the GPU (`vla_pi05.pi05_graphs`); an ONNX folder on ONNX
/// Runtime's CPU, π0.5's also on a GPU provider (`vla_verify.run_vla_verify`,
/// `groot_onnx_graphs`, `pi05_onnx_graphs`). A Mac's Metal GPU is where the
/// LiteRT files were measured on a GPU, and WebGPU on a Mac where π0.5's ONNX
/// graphs were, and CUDA on Linux (MEASUREMENTS.md, each one's *in LIBERO*
/// section and π0.5's GPU sections); SmolVLA
/// alone compiles for a robot board's NPU (`docs/models.md`, *Robot policies:
/// SmolVLA*).
const Map<String, String> kPolicyRunsOn = {
  'smolvla':
      "LiteRT's CPU and GPU (measured on a Mac's Metal GPU), ONNX Runtime's "
      'CPU; `convert litertlm --npu QCS8275` compiles one fp16 file for that '
      "robot board's NPU",
  'gr00t-n1-7':
      "LiteRT's CPU and GPU (measured on a Mac's Metal GPU), ONNX Runtime's "
      'CPU',
  'pi05':
      "LiteRT's CPU and GPU (measured on a Mac's Metal GPU and an NVIDIA L4), "
      "ONNX Runtime's CPU, WebGPU (measured on a Mac) and CUDA (measured on "
      'Linux)',
};

/// What `<policy>` is in each robot policy's commands, as `docs/models.md`
/// writes it: SmolVLA a LeRobot checkpoint, GR00T N1.7 and π0.5 a local
/// directory.
const Map<String, String> kPolicyGiven = {
  'smolvla':
      '`<policy>` is a LeRobot checkpoint such as `lerobot/smolvla_base`.',
  'gr00t-n1-7':
      '`<policy>` is a local directory, such as a download of '
      '`nvidia/gr00t17-lerobot-libero_spatial-640`.',
  'pi05':
      '`<policy>` is a local directory, such as a download of '
      '`lerobot/pi05_libero_finetuned_v044`.',
};

/// A robot policy's block, from `docs/models.md`'s section on it and
/// `docs/tasks.md`'s *Robot actions*.
Capabilities _policy(MeasuredRun run) => (
  rows: [
    (
      label: 'How it tunes',
      value:
          "LeRobot's own `lerobot-train`: a full fine-tune (the default) or "
          'LoRA (`--method lora`), merged into a plain policy',
      link: '/docs/tasks#robot-actions-a-vla-policy',
    ),
    (
      label: 'Converts to',
      value:
          'LiteRT files (`convert litertlm`) and ONNX graphs '
          '(`convert onnx`)',
      link: '/docs/formats#a-vla-policy-convert-litertlm-and-convert-onnx',
    ),
    (
      label: 'Precisions',
      value: 'fp32 · fp16 · int8 · int4',
      link: '/docs/formats#a-vla-policy-convert-litertlm-and-convert-onnx',
    ),
    (
      label: 'Runs on',
      value: kPolicyRunsOn[run.slug] ?? _noPolicy(run),
      link: '/docs/formats#a-vla-policy-convert-litertlm-and-convert-onnx',
    ),
    (
      label: 'Tunes on',
      value: [for (final input in run.inputs) input.label].join(', '),
      link: '/docs/tasks#robot-actions-a-vla-policy',
    ),
    (
      label: 'Checked',
      value:
          "offline against the float policy, then by the tasks it completes "
          "in LIBERO's simulator",
      link: '/docs/tasks#robot-actions-a-vla-policy',
    ),
  ],
  commands:
      'litetune prepare --data lerobot/libero --output-dir split\n'
      'litetune tune --model <policy> --data split/split.json \\\n'
      '    --output-dir tuned --method lora\n'
      'litetune convert litertlm --model tuned --output-dir conv \\\n'
      '    --recipe fp32 --recipe int8\n'
      'litetune convert onnx --model tuned --output-dir onnx \\\n'
      '    --recipe fp32 --recipe int8',
  commandsNote:
      'On a LeRobot dataset, as `docs/tasks.md` writes it. '
      '${kPolicyGiven[run.slug] ?? _noPolicy(run)}',
);

Never _noPolicy(MeasuredRun run) => throw StateError(
  'no accelerators or checkpoint recorded for the robot policy ${run.slug}; '
  'add it to kPolicyRunsOn and kPolicyGiven',
);
