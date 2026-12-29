import 'package:jaspr/jaspr.dart';

import 'measured_cards.dart';

/// `/models/speech`: OpenAI's Whisper tiny, base and small, the speech-to-text
/// models litetune tunes, converts and verifies.
///
/// The same card and panel as the other halves and nothing else: no score on
/// the card. Each card is a run litetune made end to end: tuned with LoRA on
/// FLEURS Swahili (`google/fleurs`, `sw_ke`), converted to the two-signature
/// LiteRT file `flutter_edge_ai_speech`'s Whisper profile runs and to
/// onnxruntime-genai folders, and scored on word error rate against the
/// tuned checkpoint (docs/tasks.md, *Speech to text: a Whisper*;
/// docs/formats.md, *A Whisper*). The revisions are the ones
/// `stt_dataset.MODELS` pins. "About 39M / 74M / 244M parameters" is the
/// size table of OpenAI's Whisper model card (`test/fixtures/model_cards/`).
class SpeechModels extends StatelessComponent {
  const SpeechModels({super.key});

  static const MeasuredRun whisperTiny = (
    name: 'Whisper tiny',
    slug: 'whisper-tiny',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.audio],
    output: ModelOutput.text,
    how: _how,
    what: "About 39M parameters: OpenAI's Whisper tiny, $_what",
    hubId: 'openai/whisper-tiny',
    revision: '169d4a43',
    anchor: _section,
    runtimes: _runtimes,
  );

  static const MeasuredRun whisperBase = (
    name: 'Whisper base',
    slug: 'whisper-base',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.audio],
    output: ModelOutput.text,
    how: _how,
    what: "About 74M parameters: OpenAI's Whisper base, $_what",
    hubId: 'openai/whisper-base',
    revision: 'e37978b9',
    anchor: _section,
    runtimes: _runtimes,
  );

  static const MeasuredRun whisperSmall = (
    name: 'Whisper small',
    slug: 'whisper-small',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.audio],
    output: ModelOutput.text,
    how: _how,
    what: "About 244M parameters: OpenAI's Whisper small, $_what",
    hubId: 'openai/whisper-small',
    revision: '973afd24',
    anchor: _section,
    runtimes: _runtimes,
  );

  static const _how = 'word error rate on 485 held-out FLEURS Swahili clips';

  /// The paragraph every card shares after the checkpoint's size.
  static const _what =
      'a speech-to-text model: it reads a clip of up to 30 seconds and writes '
      'what it says. litetune converts it into LiteRT files in the '
      "two-signature layout flutter_edge_ai_speech's Whisper profile runs, at "
      'fp32, fp16 (fp16 weights, int8 embedding table), int8 and int4, and '
      'into onnxruntime-genai folders for the CPU, CUDA and WebGPU. To measure '
      'what conversion costs, litetune tuned it with LoRA on the Swahili clips '
      "of FLEURS (google/fleurs, sw_ke), Google's set of read speech in 102 "
      'languages, and compares each file with the tuned checkpoint on word '
      'error rate.';

  static const _section = 'speech-to-text-whisper-on-fleurs-swahili';
  static const _cpu = 'whisper-conversion-cost-on-the-cpu';
  static const _macGpu = 'the-same-whisper-files-on-a-mac-metal-gpu';

  static const List<RanOn> _runtimes = [
    (target: RunTarget.cpu, anchor: _cpu),
    (target: RunTarget.macGpu, anchor: _macGpu),
    (target: RunTarget.onnxCpu, anchor: _cpu),
    (target: RunTarget.onnxMacGpu, anchor: _macGpu),
    (target: RunTarget.onnxLinuxGpu, anchor: 'whisper-onnx-folders-on-cuda'),
  ];

  /// The cards, in order.
  static const measured = <MeasuredRun>[whisperTiny, whisperBase, whisperSmall];

  @override
  Component build(BuildContext context) {
    return MeasuredCards(
      page: '/models/speech',
      label: 'Speech-to-text models measured end to end so far',
      runs: measured,
    );
  }
}
