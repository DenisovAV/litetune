import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../docs/docs_index.dart';

/// What a model can be tuned for, and from what rows: the task and input axes
/// of the docs, beside `Formats` (what ships) and `WhereToRun` (where it
/// runs).
///
/// Each row names only what litetune does and links the docs page that says
/// how: `/docs/tasks`, *What the model does* (structured output, tool calling, decisions,
/// EmbeddingGemma 2's and bge-small-en-v1.5's decider, speech to text on a Whisper, robot actions
/// from a SmolVLA, GR00T or π0.5 policy), and
/// `/docs/models`, *What you start from: models and inputs* (images for
/// Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, the three picture
/// models and EmbeddingGemma 2, 16 kHz WAV clips for the Gemma 4 and Bolt
/// checkpoints that take audio and for a Whisper, a
/// LeRobot dataset for the robot policies). No scores, as on every card: those
/// are on
/// each model's page. The decisions qualifier is docs/tasks.md's own
/// (*Decisions*: flutter_edge_ai's `createDecider` for a `.litertlm` "is
/// experimental in flutter_edge_ai 2.9.6"). `test/tasks_test.dart` checks both pages are docs pages
/// and what their files say.
class Tasks extends StatelessComponent {
  const Tasks({super.key});

  static const heading = 'What you can tune it for: tasks and inputs';

  static const tasks =
      'any prompt → completion; JSON a schema describes, such as fields '
      'extracted from text; tool calling through the runtime, on '
      'FunctionGemma, Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt, and the LFM '
      'and Qwen checkpoints the docs list; decisions, '
      'one of a fixed list of options, on a language model (abstention '
      "included: flutter_edge_ai's createDecider, experimental, runs a "
      '.litertlm whose section was scored by rewind, such as '
      "Gemma 3 270M's) or on EmbeddingGemma 2 and bge-small-en-v1.5; speech to text, "
      'a clip of up to 30 seconds written down, on Whisper tiny, base and small; '
      'robot actions from camera images, '
      "the robot's state and an instruction, on a SmolVLA, GR00T or π0.5 "
      'policy';

  static const inputs =
      'text; images, for Gemma 4 E2B, E4B and 31B, Nemotron 3.5 Bolt E2B and E4B, '
      'LFM2.5 VL 450M, SmolVLM2 500M, InternVL3 1B and EmbeddingGemma 2; video '
      'clips, as the checkpoint samples their frames, for SmolVLM2 500M; 16 kHz '
      'WAV audio clips, for Gemma 4 E2B and E4B, Nemotron 3.5 Bolt E2B and E4B '
      'and Whisper; a LeRobot dataset of robot episodes, for '
      'SmolVLA, GR00T and π0.5';

  /// How `tune` trains a language model (`tune.METHODS`, `tune.DELIVERIES`,
  /// `cli` `--quantized-base`), as docs/tasks.md, *How to tune*, sets out.
  /// `/llms.txt` says the same. Rows with images, audio or video train with
  /// LoRA only: `tune` refuses them under any other `--method` (`tune.py`).
  static const tuning =
      'a full fine-tune, the default, on text rows; LoRA (--method lora), '
      'the one method for rows with images, audio or video; LoRA on a 4-bit '
      'base (QLoRA, --quantized-base), which tune picks for text rows on CUDA '
      "or a Mac GPU when the base's bfloat16 weights do not fit the GPU; or a LoRA file "
      '(.lora.tflite) for one shared base (--delivery adapter)';

  /// docs/tasks.md, *How to tune: full, LoRA, QLoRA or a LoRA file*.
  static final String tuningPath =
      '${docsEntryNamed('tasks')!.path}#how-to-tune-full-lora-qlora-or-a-lora-file';

  static final String tasksPath = docsEntryNamed('tasks')!.path;
  static final String inputsPath = docsEntryNamed('models')!.path;

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text(heading)]),
      div(classes: 'defs', [
        _row('How it tunes', tuning, tuningPath, 'choosing one'),
        _row('Task', tasks, tasksPath, 'tasks in the docs'),
        _row('Input', inputs, inputsPath, 'inputs in the docs'),
      ]),
    ]);
  }

  /// The `.defs`/`.def*`/`.qualifier` rules are `Formats`'s `@css`, which the
  /// static build collects for every page; `test/tasks_test.dart` checks they
  /// are still defined there.
  static Component _row(
    String term,
    String text,
    String path,
    String linkText,
  ) => div(classes: 'def', [
    div(classes: 'def-term', [Component.text(term)]),
    div(classes: 'def-value', [
      Component.text(text),
      span(classes: 'qualifier', [
        Component.text(' — '),
        a(href: path, [Component.text(linkText)]),
      ]),
    ]),
  ]);
}
