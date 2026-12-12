import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import 'llm_models.dart';
import 'measured_cards.dart';

/// `/models/robots`: SmolVLA, the one robot policy litetune converts and
/// verifies.
///
/// The same card, panel and note as the other two halves and nothing else: no
/// score on the card, the link under it goes to the section with the tables.
/// The card's facts come from MEASUREMENTS.md, *A robot policy: SmolVLA in
/// LIBERO*: the checkpoint and its revision, the 400 episodes per side, and the
/// CPU and Mac GPU the same files ran on. "About 450M parameters" is the
/// SmolVLA paper's and LeRobot's figure, as docs/notes/vla.md section 1 cites it.
class RobotModels extends StatelessComponent {
  const RobotModels({super.key});

  static const MeasuredRun smolVla = (
    name: 'SmolVLA LIBERO',
    how: 'task success in LIBERO, 400 episodes per side',
    what:
        "About 450M parameters: LeRobot's SmolVLA, a vision-language-action "
        'policy, as LeRobot fine-tuned it on lerobot/libero. It reads two '
        "camera images, the robot's state and an instruction and writes a "
        'chunk of actions. litetune converts it into one LiteRT file per '
        "recipe for LiteRT's CompiledModel, and compares each with the float "
        "policy on recorded frames and in LIBERO's simulator.",
    hubId: 'lerobot/smolvla_libero',
    revision: '1611e7bf',
    anchor: _section,
    runtimes: [
      (target: RunTarget.cpu, anchor: _section),
      (target: RunTarget.macGpu, anchor: _mac),
    ],
  );

  static const _section = 'a-robot-policy-smolvla-in-libero';

  static const _mac = 'the-same-files-on-a-mac-cpu-and-metal-gpu';

  /// The cards, in order. One today.
  static const measured = <MeasuredRun>[smolVla];

  /// What the runs behind the card covered: the sides and the runtimes, no
  /// score.
  static const summary =
      "SmolVLA's fp32, int8 and int4 LiteRT files were compared with the "
      'float policy in LIBERO, the float policy on a CUDA GPU and the files on '
      "an x86 host's CPU, and offline on recorded frames on a Mac's CPU and "
      'GPU, with an fp16 file there too. ';

  @override
  Component build(BuildContext context) {
    return MeasuredCards(
      page: '/models/robots',
      label: 'Robot policies measured end to end so far',
      runs: measured,
      note: [
        Component.text(summary),
        a(href: '/measurements#${smolVla.anchor}', [
          Component.text(LlmModels.numbersLink),
        ]),
      ],
    );
  }
}
