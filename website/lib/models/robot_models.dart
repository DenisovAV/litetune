import 'package:jaspr/jaspr.dart';

import 'measured_cards.dart';

/// `/models/robots`: SmolVLA, GR00T N1.7 and π0.5, the robot policies litetune
/// converts and verifies.
///
/// The same card and panel as the other two halves and nothing else: no score
/// on the card.
/// The card's facts come from MEASUREMENTS.md, *A robot policy: SmolVLA in
/// LIBERO*: the checkpoint and its revision, the 400 episodes per side, and the
/// CPU and Mac GPU the same files ran on, and ONNX Runtime's CPU, on which its
/// ONNX graphs ran (*ONNX: fp16*). "About 450M parameters" is the
/// SmolVLA paper's and LeRobot's figure, as docs/notes/vla.md section 1 cites it.
/// GR00T's card comes from *A robot policy: GR00T N1.7 in LIBERO*: the
/// checkpoint, the 100 LIBERO-Spatial episodes per side, and the CPU and Mac
/// GPU its graphs ran on, and ONNX Runtime's CPU (*GR00T N1.7 as ONNX*); "about 3B parameters" is the size its base names (GR00T-N1.7-3B,
/// the checkpoint's `base_model_path`).
/// Each card's ONNX Runtime CPU entry links the family's section, whose
/// subsections ran its ONNX graphs on a CPU: SmolVLA's *ONNX: fp16* and
/// *ONNX int8*, *GR00T N1.7 as ONNX*, and π0.5's LIBERO run of its ONNX int8.
/// π0.5's card comes from *A robot policy: π0.5 in LIBERO*: the checkpoint at
/// its revision, the 400 episodes per side of its LiteRT and ONNX int8 in LIBERO on an
/// x86-64 CPU, and the Mac CPU all four recipes were converted on (all four
/// compared offline). Its architecture, PaliGemma (gemma_2b) with a Gemma 300M action
/// expert, is the checkpoint's `config.json` (`paligemma_variant`,
/// `action_expert_variant`).
/// That it tunes with LoRA (the method that has run on it, on CUDA), the
/// four recipes and the CPU are the README's π0.5 row and docs/models.md, *Robot policies: π0.5*; `tune`
/// refuses `--quantized-base` on a VLA split (`vla_tune.LLM_ONLY_FLAGS`).
/// "About 3.6B parameters" is the sum of the tensor shapes in its
/// `model.safetensors` header at that revision, 3,616,757,520.
class RobotModels extends StatelessComponent {
  const RobotModels({super.key});

  static const MeasuredRun smolVla = (
    name: 'SmolVLA LIBERO',
    slug: 'smolvla',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.text, ModelInput.images, ModelInput.robotState],
    output: ModelOutput.actions,
    how: 'task success in LIBERO, 400 episodes per side',
    what:
        "About 450M parameters: LeRobot's SmolVLA, a vision-language-action "
        'policy, as LeRobot fine-tuned it on lerobot/libero. It reads two '
        "camera images, the robot's state and an instruction and writes a "
        'chunk of actions. litetune converts it into one LiteRT file per '
        "recipe for LiteRT's CompiledModel, or one ONNX graph per recipe for "
        'ONNX Runtime, and compares each with the float '
        "policy on recorded frames and in LIBERO's simulator.",
    hubId: 'lerobot/smolvla_libero',
    revision: '1611e7bf',
    anchor: _section,
    runtimes: [
      (target: RunTarget.cpu, anchor: _section),
      (target: RunTarget.macGpu, anchor: _mac),
      (target: RunTarget.onnxCpu, anchor: _section),
    ],
  );

  static const MeasuredRun groot = (
    name: 'GR00T N1.7 LIBERO-Spatial',
    slug: 'gr00t-n1-7',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.text, ModelInput.images, ModelInput.robotState],
    output: ModelOutput.actions,
    how: 'task success in LIBERO, 100 episodes per side',
    what:
        "About 3B parameters: NVIDIA's GR00T N1.7, a vision-language-action "
        'policy, as NVIDIA fine-tuned it on LIBERO-Spatial. It reads two '
        "camera images, the robot's state and an instruction and writes a "
        'chunk of actions. litetune converts it into four LiteRT graphs per '
        "recipe for LiteRT's CompiledModel, or five ONNX graphs per recipe for "
        'ONNX Runtime, and compares them with the float '
        "policy on recorded frames and in LIBERO's simulator.",
    hubId: 'nvidia/gr00t17-lerobot-libero_spatial-640',
    revision: null,
    anchor: _grootSection,
    runtimes: [
      (target: RunTarget.cpu, anchor: _grootSection),
      (target: RunTarget.macGpu, anchor: _grootMac),
      (target: RunTarget.onnxCpu, anchor: _grootSection),
    ],
  );

  static const MeasuredRun pi05 = (
    name: 'π0.5 LIBERO',
    slug: 'pi05',
    formats: [ModelFormat.litert, ModelFormat.onnx],
    inputs: [ModelInput.text, ModelInput.images, ModelInput.robotState],
    output: ModelOutput.actions,
    how: 'task success in LIBERO, 400 episodes per side',
    what:
        "About 3.6B parameters: Physical Intelligence's π0.5, a "
        'vision-language-action policy, as '
        'LeRobot fine-tuned it on LIBERO: PaliGemma with a Gemma action '
        "expert. It reads camera images, the robot's state and an "
        'instruction and writes a chunk of actions. litetune tunes it '
        'through LeRobot with LoRA, converts it into four '
        "LiteRT graphs per recipe for LiteRT's CompiledModel, or four ONNX "
        'graphs per recipe for ONNX Runtime, in fp32, fp16, int8 and int4, '
        'and compares them with the float policy on recorded frames and in '
        "LIBERO's simulator.",
    hubId: 'lerobot/pi05_libero_finetuned_v044',
    revision: '7152f13e',
    anchor: _pi05Section,
    runtimes: [
      (target: RunTarget.cpu, anchor: _pi05Section),
      (target: RunTarget.macGpu, anchor: _pi05Mac),
      (target: RunTarget.linuxGpu, anchor: _pi05LinuxLitert),
      (target: RunTarget.onnxCpu, anchor: _pi05Section),
      (target: RunTarget.onnxMacGpu, anchor: _pi05Mac),
      (target: RunTarget.onnxLinuxGpu, anchor: _pi05Cuda),
    ],
  );

  static const _section = 'a-robot-policy-smolvla-in-libero';

  static const _pi05Section = 'a-robot-policy-π05-in-libero';

  static const _pi05Mac = 'π05-on-a-mac-cpu-metal-gpu-and-webgpu';

  static const _pi05Cuda = 'π05-on-linux-onnx-runtimes-cuda-provider';

  static const _pi05LinuxLitert = 'π05-on-linux-literts-gpu-accelerator';

  static const _grootSection = 'a-robot-policy-gr00t-n17-in-libero';

  static const _grootMac = 'the-same-graphs-on-a-mac-cpu-and-metal-gpu';

  static const _mac = 'the-same-files-on-a-mac-cpu-and-metal-gpu';

  /// The cards, in order.
  static const measured = <MeasuredRun>[smolVla, groot, pi05];

  @override
  Component build(BuildContext context) {
    return MeasuredCards(
      page: '/models/robots',
      label: 'Robot policies measured end to end so far',
      runs: measured,
    );
  }
}
