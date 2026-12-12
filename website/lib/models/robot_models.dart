import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import 'llm_models.dart';
import 'measured_cards.dart';

/// `/models/robots`: SmolVLA and GR00T N1.7, the robot policies litetune
/// converts and verifies.
///
/// The same card, panel and note as the other two halves and nothing else: no
/// score on the card, the link under it goes to the section with the tables.
/// The card's facts come from MEASUREMENTS.md, *A robot policy: SmolVLA in
/// LIBERO*: the checkpoint and its revision, the 400 episodes per side, and the
/// CPU and Mac GPU the same files ran on. "About 450M parameters" is the
/// SmolVLA paper's and LeRobot's figure, as docs/notes/vla.md section 1 cites it.
/// GR00T's card comes from *A robot policy: GR00T N1.7 in LIBERO*: the
/// checkpoint, the 100 LIBERO-Spatial episodes per side, and the CPU and Mac
/// GPU its graphs ran on; "about 3B parameters" is the size its base names (GR00T-N1.7-3B,
/// the checkpoint's `base_model_path`).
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

  static const MeasuredRun groot = (
    name: 'GR00T N1.7 LIBERO-Spatial',
    how: 'task success in LIBERO, 100 episodes per side',
    what:
        "About 3B parameters: NVIDIA's GR00T N1.7, a vision-language-action "
        'policy, as NVIDIA fine-tuned it on LIBERO-Spatial. It reads two '
        "camera images, the robot's state and an instruction and writes a "
        'chunk of actions. litetune converts it into four LiteRT graphs per '
        "recipe for LiteRT's CompiledModel, and compares them with the float "
        "policy on recorded frames and in LIBERO's simulator.",
    hubId: 'nvidia/gr00t17-lerobot-libero_spatial-640',
    revision: null,
    anchor: _grootSection,
    runtimes: [
      (target: RunTarget.cpu, anchor: _grootSection),
      (target: RunTarget.macGpu, anchor: _grootMac),
    ],
  );

  static const _section = 'a-robot-policy-smolvla-in-libero';

  static const _grootSection = 'a-robot-policy-gr00t-n17-in-libero';

  static const _grootMac = 'the-same-graphs-on-a-mac-cpu-and-metal-gpu';

  static const _mac = 'the-same-files-on-a-mac-cpu-and-metal-gpu';

  /// The cards, in order.
  static const measured = <MeasuredRun>[smolVla, groot];

  /// What the runs behind the card covered: the sides and the runtimes, no
  /// score.
  static const summary =
      "SmolVLA's fp32, int8 and int4 LiteRT files were compared with the "
      'float policy in LIBERO, the float policy on a CUDA GPU and the files on '
      "an x86 host's CPU, and offline on recorded frames on a Mac's CPU and "
      "GPU, with an fp16 file there too. GR00T N1.7's fp32, int8 and int4 "
      'graphs were compared the same way in LIBERO on one suite with the graphs '
      "on a CPU, and all four recipes offline on a Mac's CPU and GPU. ";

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
