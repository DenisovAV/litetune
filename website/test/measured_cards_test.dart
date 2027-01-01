// The panel's links, checked against the files they point into.
//
// Each card links to a section of the `/measurements` page by its heading id.
// That page is `MEASUREMENTS.md` rendered, so a renamed heading takes its own
// id with it -- but the card still names the section it wants, and a card
// pointing at an id the page does not emit is a link that lands on the top of
// a 1000-line page instead of the run it promised, silently, on the live site.
// So the ids are taken from the page's own spelling rather than from a second
// copy of it here.
//
// Every check runs over both halves of `/models`: the two tabs draw the same
// card, so they are held to the same rules.
//
// The same check covers the Hub links by their shape only: whether
// huggingface.co still serves a repository is not something a unit test can
// answer, and a test that pretends to would be worse than none.
import 'dart:io';

import 'package:litetune_website/models/embedding_models.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/llm_models.dart';
import 'package:litetune_website/models/robot_models.dart';
import 'package:litetune_website/models/speech_models.dart';
import 'package:litetune_website/measurements/measurements_page.dart';
import 'package:test/test.dart';

/// Every card on `/models`, both tabs.
const allCards = [
  ...LlmModels.measured,
  ...EmbeddingModels.measured,
  ...RobotModels.measured,
  ...SpeechModels.measured,
];

/// The page's own spelling, not a second copy of it. There used to be one
/// here, which meant a test could agree with itself and disagree with the
/// site.
String anchorFor(String heading) => MeasurementsPage.headingId(heading);

File _measurements() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    final file = File('${candidate.path}/MEASUREMENTS.md');
    if (file.existsSync()) return file;
  }
  throw StateError(
    'cannot find MEASUREMENTS.md from ${Directory.current.path}',
  );
}

/// The file by heading anchor, each entry running to the next heading of the
/// same level or higher.
///
/// So a `##` entry carries its `###` subsections -- which is what a reader
/// following the link sees, and where most of the detail lives: the
/// FunctionGemma run names its checkpoint in a subsection of "The headline
/// numbers", not under the heading itself -- while a `###` entry exists in
/// its own right, so a card linked to a subsection is looked up rather than
/// reported as a heading that does not exist.
Map<String, String> _sectionsByAnchor(List<String> lines) {
  final sections = <String, StringBuffer>{};
  final open = <int, StringBuffer>{};
  for (final line in lines) {
    final heading = RegExp(r'^(#{2,3}) (.+)$').firstMatch(line);
    if (heading != null) {
      final level = heading.group(1)!.length;
      open.removeWhere((depth, _) => depth >= level);
      open[level] = sections[anchorFor(heading.group(2)!.trim())] =
          StringBuffer();
    }
    for (final buffer in open.values) {
      buffer.writeln(line);
    }
  }
  return {for (final e in sections.entries) e.key: e.value.toString()};
}

/// README.md and every file in docs/, as one text: the README names models
/// in its matrix, and the docs pages name each checkpoint where they describe
/// it.
String _readmeAndDocs() {
  final root = _measurements().parent;
  final readme = File('${root.path}/README.md');
  if (!readme.existsSync()) {
    throw StateError('cannot find README.md beside MEASUREMENTS.md');
  }
  final docs =
      Directory('${root.path}/docs')
          .listSync()
          .whereType<File>()
          .where((file) => file.path.endsWith('.md'))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));
  return [readme, ...docs].map((file) => file.readAsStringSync()).join('\n');
}

/// Whether [section] names [model]'s checkpoint: the Hub id's last segment,
/// case and the space-or-hyphen spelling aside. MEASUREMENTS.md writes
/// `Qwen3-0.6B` and `functiongemma-270m-it` as the Hub does, and
/// `EmbeddingGemma 2` in prose for `google/embeddinggemma-2`.
bool _namesCheckpoint(String section, MeasuredRun model) {
  String fold(String text) => text.toLowerCase().replaceAll(' ', '-');
  return fold(section).contains(fold(model.hubId.split('/').last));
}

/// What a section has to say for a runtime link to it to be honest. A word
/// with a `|` in it is said by any one of its spellings.
const _runtimeWords = {
  RunTarget.cpu: ['CPU'],
  // A language model's folders run on onnxruntime-genai, bge-small-en-v1.5's
  // graph on onnxruntime itself, a robot policy's graphs in what its sections
  // call ONNX Runtime; all are ONNX Runtime on the CPU.
  RunTarget.onnxCpu: ['ONNX', 'CPU', 'onnxruntime|ONNX Runtime'],
  RunTarget.onnxWindowsCpu: ['ONNX', 'Windows', 'CPU', 'onnxruntime'],
  RunTarget.windowsCpu: ['Windows', 'CPU'],
  RunTarget.macGpu: ['Mac', 'GPU'],
  RunTarget.windowsGpu: ['Windows', 'GPU'],
  RunTarget.linuxGpu: ['Linux', 'GPU'],
  RunTarget.qualcommNpu: ['NPU', 'SM8750'],
  RunTarget.intelNpu: ['Intel', 'NPU'],
  RunTarget.onnxMacGpu: ['ONNX', 'WebGPU', 'Mac'],
  RunTarget.onnxLinuxGpu: ['ONNX', 'CUDA'],
};

void main() {
  _slugs();
  final sections = _sectionsByAnchor(_measurements().readAsLinesSync());
  final readme = _readmeAndDocs();
  final ids = MeasurementsPage.idsIn(_measurements().readAsStringSync());

  test('the measurements page emits the ids the cards link to', () {
    // Against the ids the page renders, not the headings a file happens to
    // have: the card's href and this list now come out of one function, so a
    // heading that is renamed fails here rather than on the live site.
    expect(ids, isNotEmpty, reason: 'the page emitted no heading ids at all');
    for (final model in allCards) {
      expect(
        ids,
        contains(model.anchor),
        reason:
            '${model.name} links to /measurements#${model.anchor}, which is '
            'not an id that page emits',
      );
    }
  });

  test('every panel says what its model is and what it is for', () {
    // What a reader opens a card for. It is not on the card face -- that
    // carries the model and how it was scored -- so an empty one renders as a
    // blank paragraph above the checkpoint row rather than as an absence
    // anyone would notice. A record field cannot be omitted in Dart; it can be
    // left empty.
    for (final model in allCards) {
      expect(
        model.what.trim(),
        isNotEmpty,
        reason: '${model.name} carries no description',
      );
      // Size first, because it is what a reader is choosing between. The
      // punctuation after it is not pinned -- this caught the move from a
      // one-line card face to a paragraph in the panel, which is a change of
      // shape and not of rule.
      expect(
        model.what,
        matches(RegExp(r'^(About )?\d+(\.\d+)?[MB]\b')),
        reason: '${model.name} does not open with its size: ${model.what}',
      );
      // It reads in the panel now, not on the card face, and it is meant to
      // say enough to choose on. A one-liner that drifted back here would
      // render as a lonely sentence above the checkpoint row.
      expect(
        model.what.length,
        greaterThan(140),
        reason: '${model.name} says too little to be worth opening',
      );
    }
  });

  test('card copy carries no score and no verdict', () {
    // The owner's rule: scores and verdicts appear on /measurements only,
    // never on a card or its panel, on either tab. What is allowed is what a
    // claim needs rather than a claim -- a size (270M, 1.7B), a sample size
    // (640, 2,617), a version (0.4.3). What is not: a fraction written to
    // three or more places (0.7700, 0.9314), a signed figure (+0.2683,
    // −0.0002, ±0.0123), a percentage or points, and the words a verdict is
    // stated in.
    final score = RegExp(
      r'\d\.\d{3,}|[+±−]\s?\d|\d\s?%|\d\s?pp\b|'
      r'\b(un)?resolved\b|\bpassed\b|\bfailed\b|\brefused\b',
      caseSensitive: false,
    );
    for (final model in allCards) {
      for (final text in [model.name, model.how, model.what]) {
        expect(
          score.hasMatch(text),
          isFalse,
          reason:
              '${model.name} carries "${score.firstMatch(text)?.group(0)}" '
              'in "$text" -- scores and verdicts belong on /measurements',
        );
      }
    }
  });

  test('each card links to a section that measured a conversion', () {
    // Naming the checkpoint is not enough: a model can appear in more than one
    // section, and only some of them convert anything. The Gemma 4 card was
    // filed against a section comparing two float checkpoints -- which says so
    // itself, "no conversion between them" -- while sitting under the label
    // "Measured end to end so far". A conversion-cost row is what every
    // section behind these cards has and a training comparison does not; the
    // language-model sections call it "cost of conversion", the EmbeddingGemma
    // 2 one "conversion cost".
    for (final model in allCards) {
      final section = sections[model.anchor]?.toLowerCase() ?? '';
      expect(
        section.contains('cost of conversion') ||
            section.contains('conversion cost'),
        isTrue,
        reason:
            '${model.name} links to #${model.anchor}, which has no '
            'conversion-cost row -- the card promises a conversion the '
            'section it opens did not measure',
      );
    }
  });

  test('each card links to a section that names its own checkpoint', () {
    // What pins a card to a run when it carries no revision: FunctionGemma's
    // does not, so without this its anchor could point at any section that
    // exists. The section has to name the repository the panel shows.
    for (final model in allCards) {
      expect(
        _namesCheckpoint(sections[model.anchor] ?? '', model),
        isTrue,
        reason:
            '${model.name} links to #${model.anchor}, which never mentions '
            '${model.hubId} -- the panel would send a reader to another run',
      );
    }
  });

  test('every card says where it has run, CPU first', () {
    // Every card's own run was on LiteRT-LM's CPU, so a card without a CPU
    // entry has lost one rather than never had it.
    for (final model in allCards) {
      expect(
        model.runtimes.map((run) => run.target),
        contains(RunTarget.cpu),
        reason: '${model.name} does not say it has run on the CPU',
      );
    }
  });

  test('runtimes are written in the order the panel shows them', () {
    // The panel sorts them anyway; written out of order they would read one
    // way in the source and another on the page, and a duplicate would be two
    // links with one label.
    for (final model in allCards) {
      final order = [for (final run in model.runtimes) run.target.index];
      expect(
        order,
        orderedEquals([...order]..sort()),
        reason: '${model.name} lists its runtimes out of order',
      );
      expect(
        order.toSet(),
        hasLength(order.length),
        reason: '${model.name} names a runtime twice',
      );
    }
  });

  test('Windows and Linux GPU runs stay scoped to the embedding picture run, '
      'Gemma 3 270M, LFM2.5 230M, Gemma 4 E2B and the Qwen 3.5 ONNX folders', () {
    // *More LiquidAI checkpoints* ran LFM2.5-230M through `verify --backend
    // gpu` on an NVIDIA T4 under Linux, and *Qwen 3.5 as ONNX folders* the
    // three Qwen 3.5 sizes' CUDA folders on an NVIDIA A100 under Linux, and
    // *Gemma 4 E2B tuned on pictures: beans* the beans bundle through
    // `verify --backend gpu` on an NVIDIA A100 under Linux, and *MiniCPM5,
    // Granite 4.1, FunctionGemma and the tool path as ONNX folders*
    // those three checkpoints' CUDA folders on an NVIDIA A100 under Linux, and
    // *The GPU on Windows and Linux* a gemma-3-270m-it decision bundle through
    // `verify --backend gpu` on an NVIDIA L4 under Linux; no other
    // language model card has a checkpoint-named Windows or Linux GPU run.
    for (final model in LlmModels.measured) {
      expect(
        model.runtimes.map((run) => run.target),
        isNot(
          contains(
            const {
                  'google/gemma-3-270m-it',
                  'LiquidAI/LFM2.5-230M',
                  'google/gemma-4-E2B-it',
                  'Qwen/Qwen3.5-0.8B',
                  'Qwen/Qwen3.5-2B',
                  'Qwen/Qwen3.5-4B',
                  'google/functiongemma-270m-it',
                  'openbmb/MiniCPM5-1B',
                  'ibm-granite/granite-4.1-3b',
                }.contains(model.hubId)
                ? RunTarget.windowsGpu
                : anyOf(RunTarget.windowsGpu, RunTarget.linuxGpu),
          ),
        ),
        reason:
            '${model.name} has no checkpoint-named Windows or Linux GPU run',
      );
    }
    for (final hubId in const [
      'Qwen/Qwen3.5-0.8B',
      'Qwen/Qwen3.5-2B',
      'Qwen/Qwen3.5-4B',
    ]) {
      final model = LlmModels.measured.singleWhere((m) => m.hubId == hubId);
      expect(
        model.runtimes.map((run) => run.target),
        contains(RunTarget.onnxLinuxGpu),
        reason: '${model.name} ran its CUDA folders on an NVIDIA A100',
      );
    }
  });

  test('ONNX runs stay scoped to the checkpoints run as folders', () {
    // *The same checkpoints as ONNX folders* trained and converted two
    // checkpoints, *LiquidAI LFM2.5* a third, *More LiquidAI checkpoints*
    // three more, *Qwen 3.5 as ONNX folders* three Qwen 3.5 sizes and *Three
    // picture models* LFM2.5-VL (its int4-tuned folder), SmolVLM2 and
    // InternVL3, each in its own subsection, and *MiniCPM5, Granite 4.1,
    // FunctionGemma and the tool path as ONNX folders* those three and Qwen3-0.6B,
    // and *bge-small-en-v1.5: a decider fine-tuned and exported* its ONNX graph,
    // each robot policy's own section its ONNX graphs in ONNX Runtime, and
    // *Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips* four
    // Gemma 4 and Bolt checkpoints, each in its own subsection, and *Speech
    // to text: Whisper on FLEURS Swahili* three Whispers; docs/formats.md
    // says the other sizes `convert onnx` takes were not
    // measured on that path, so no other card may claim it. The robot
    // policies' ONNX graphs ran in ONNX Runtime on a CPU in their own
    // sections, which the cards link (SmolVLA's *ONNX: fp16*, *GR00T N1.7 as
    // ONNX*, π0.5's LIBERO run of its ONNX int8).
    final withOnnx = [
      for (final model in allCards)
        if (model.runtimes.any((run) => run.target == RunTarget.onnxCpu))
          model.hubId,
    ];
    expect(withOnnx, [
      'google/functiongemma-270m-it',
      'google/gemma-3-270m-it',
      'Qwen/Qwen3-0.6B',
      'Qwen/Qwen2.5-0.5B-Instruct',
      'Qwen/Qwen3.5-0.8B',
      'Qwen/Qwen3.5-2B',
      'Qwen/Qwen3.5-4B',
      'openbmb/MiniCPM5-1B',
      'ibm-granite/granite-4.1-3b',
      'LiquidAI/LFM2.5-350M',
      'LiquidAI/LFM2.5-230M',
      'LiquidAI/LFM2-700M',
      'LiquidAI/LFM2.5-2.6B',
      'google/gemma-4-E2B-it',
      'google/gemma-4-E4B-it',
      'nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16',
      'nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16',
      'LiquidAI/LFM2.5-VL-450M',
      'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
      'OpenGVLab/InternVL3-1B-hf',
      'BAAI/bge-small-en-v1.5',
      'lerobot/smolvla_libero',
      'nvidia/gr00t17-lerobot-libero_spatial-640',
      'lerobot/pi05_libero_finetuned_v044',
      'openai/whisper-tiny',
      'openai/whisper-base',
      'openai/whisper-small',
    ]);
    expect(
      LlmModels.onnxFolders,
      anchorFor('The same checkpoints as ONNX folders'),
    );
    for (final model in allCards) {
      for (final run in model.runtimes) {
        if (run.target == RunTarget.onnxCpu) {
          expect(run.anchor, switch (model.hubId) {
            'Qwen/Qwen3.5-0.8B' ||
            'Qwen/Qwen3.5-2B' ||
            'Qwen/Qwen3.5-4B' => anchorFor('Qwen 3.5 as ONNX folders'),
            'google/functiongemma-270m-it' ||
            'Qwen/Qwen3-0.6B' ||
            'openbmb/MiniCPM5-1B' ||
            'ibm-granite/granite-4.1-3b' => anchorFor(
              'MiniCPM5, Granite 4.1, FunctionGemma and the tool path as ONNX '
              'folders',
            ),
            'LiquidAI/LFM2.5-350M' => anchorFor('LiquidAI LFM2.5'),
            'LiquidAI/LFM2.5-230M' ||
            'LiquidAI/LFM2-700M' ||
            'LiquidAI/LFM2.5-2.6B' => anchorFor(
              'More LiquidAI checkpoints: LFM2.5-230M, LFM2-700M and '
              'LFM2.5-2.6B',
            ),
            'LiquidAI/LFM2.5-VL-450M' => anchorFor(
              'LFM2.5-VL-450M on beans pictures',
            ),
            'HuggingFaceTB/SmolVLM2-500M-Video-Instruct' => anchorFor(
              'SmolVLM2-500M on beans pictures',
            ),
            'OpenGVLab/InternVL3-1B-hf' => anchorFor(
              'InternVL3-1B on beans pictures',
            ),
            'lerobot/smolvla_libero' => anchorFor(
              'A robot policy: SmolVLA in LIBERO',
            ),
            'nvidia/gr00t17-lerobot-libero_spatial-640' => anchorFor(
              'A robot policy: GR00T N1.7 in LIBERO',
            ),
            'openai/whisper-tiny' ||
            'openai/whisper-base' ||
            'openai/whisper-small' => anchorFor(
              'Whisper conversion cost on the CPU',
            ),
            'lerobot/pi05_libero_finetuned_v044' => anchorFor(
              'A robot policy: π0.5 in LIBERO',
            ),
            'BAAI/bge-small-en-v1.5' => anchorFor(
              'bge-small-en-v1.5: a decider fine-tuned and exported',
            ),
            'google/gemma-4-E2B-it' => anchorFor(
              'Gemma 4 E2B on beans and Speech Commands',
            ),
            'google/gemma-4-E4B-it' => anchorFor(
              'Gemma 4 E4B on beans and Speech Commands',
            ),
            'nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16' => anchorFor(
              'Nemotron 3.5 Bolt E2B on beans and Speech Commands',
            ),
            'nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16' => anchorFor(
              'Nemotron 3.5 Bolt E4B on beans and Speech Commands',
            ),
            _ => LlmModels.onnxFolders,
          });
        }
      }
    }
  });

  test('each runtime links to a section that names the checkpoint and the '
      'runtime', () {
    // A runtime on a card is only as good as the section it opens: the id has
    // to exist, the section has to name this checkpoint -- not a sibling size
    // -- and it has to name the runtime, so a CPU link cannot land on a
    // section about a phone.
    for (final model in allCards) {
      for (final run in model.runtimes) {
        expect(
          ids,
          contains(run.anchor),
          reason:
              '${model.name}: ${run.target.label} links to '
              '/measurements#${run.anchor}, which is not an id that page emits',
        );
        final section = sections[run.anchor] ?? '';
        expect(
          _namesCheckpoint(section, model),
          isTrue,
          reason:
              '${model.name}: ${run.target.label} links to #${run.anchor}, '
              'which never names ${model.hubId}',
        );
        // A robot policy's ONNX graphs run in ONNX Runtime itself, not GenAI.
        // Whisper has a LiteRT format too, and its ONNX runs in GenAI.
        final policy = RobotModels.measured.contains(model);
        final words = policy && run.target == RunTarget.onnxCpu
            ? const ['ONNX Runtime', 'CPU']
            : _runtimeWords[run.target]!;
        for (final word in words) {
          expect(
            word.split('|').any(section.contains),
            isTrue,
            reason:
                '${model.name}: ${run.target.label} links to #${run.anchor}, '
                'which never says "$word"',
          );
        }
      }
    }
  });

  test('a card names a checkpoint the repository knows, owner included', () {
    // The section names the repository but not always its owner --
    // MEASUREMENTS.md writes `functiongemma-270m-it` bare -- so the test
    // above would accept `another-owner/Qwen3-0.6B`, a re-upload nobody ran,
    // and the panel's Hub link would go to it. README and docs/ name all of
    // them in full.
    for (final model in allCards) {
      expect(
        readme,
        contains(model.hubId),
        reason:
            '${model.name} links to huggingface.co/${model.hubId}, which this '
            'repository never names -- the card would point at a checkpoint '
            'no run here used',
      );
    }
  });

  test('every card names a Hub repository as owner/name', () {
    for (final model in allCards) {
      expect(
        model.hubId,
        matches(RegExp(r'^[\w.-]+/[\w.-]+$')),
        reason: '${model.name} would build a broken huggingface.co URL',
      );
    }
  });

  test('a revision belongs to the section its own card links to', () {
    // Not "appears somewhere in the file": every revision in MEASUREMENTS.md
    // would satisfy that, so two cards with their revisions swapped would
    // pass while the panel told a reader the wrong commit.
    for (final model in allCards) {
      final revision = model.revision;
      if (revision == null) continue;
      expect(
        revision,
        matches(RegExp(r'^[0-9a-f]{8}$')),
        reason: '${model.name} carries a revision that is not a short sha',
      );
      expect(
        sections[model.anchor],
        contains(revision),
        reason:
            '${model.name} pins $revision, which the section it links to '
            '(#${model.anchor}) does not mention -- the card would name a '
            'commit that run did not record',
      );
    }
  });
}

// The card is a link to its own panel, so the panel's id is what makes the
// two meet. Nothing in a Dart build notices two elements sharing an id: the
// browser opens the first, and the second card silently shows the first
// card's checkpoint. The id is derived from the Hub id's last segment, which
// is unique across today's cards and is not guaranteed to stay that way --
// `google/gemma-3-1b-it` and `someone-else/gemma-3-1b-it` would collide.
void _slugs() {
  test('closing a panel lands somewhere, and not on another panel', () {
    // Both close links point at `#${MeasuredCards.closeTarget}`, and `:target`
    // stops matching when the fragment names nothing -- so a container id that
    // drifts from the close links leaves a panel that cannot be closed, with
    // every test green. The second half matters too: if the close target were
    // also a panel id, closing one panel would open another.
    expect(MeasuredCards.closeTarget, isNotEmpty);
    expect(
      [for (final model in allCards) MeasuredCards.slugFor(model)],
      isNot(contains(MeasuredCards.closeTarget)),
      reason: 'closing a panel would open another one',
    );
  });

  test('each card opens its own panel and no one else\'s', () {
    final slugs = [for (final model in allCards) MeasuredCards.slugFor(model)];
    expect(
      slugs.toSet().length,
      slugs.length,
      reason: 'two cards share a panel id: $slugs',
    );
  });

  test('a panel id is usable as a URL fragment', () {
    for (final model in allCards) {
      final slug = MeasuredCards.slugFor(model);
      expect(
        slug,
        matches(RegExp(r'^[a-z][a-z0-9._-]*$')),
        reason: '${model.name} produces a fragment a browser cannot target',
      );
    }
  });
}
