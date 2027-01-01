import 'package:jaspr/jaspr.dart';

import 'measured_cards.dart';

/// The language models measured end to end: the default half of `/models`.
///
/// They used to sit under the paragraph on the landing page that explains why
/// the tool exists; one card per family made that page grow with every
/// release, so they live here and the landing page links to them.
///
/// The cards hold to the rule that paragraph holds to: it carries no numbers,
/// because the measured figures live in MEASUREMENTS.md, where a reader can
/// see the intervals and the sample sizes next to them. The only quantity on them is a
/// sample size, which is the thing a claim needs rather than a claim itself,
/// and no card carries a score or a verdict -- not on its face and not in its
/// panel, where `what` says what the model is and what it is for and nothing
/// about how its run came out. That is not squeamishness:
/// `MEASUREMENTS.md` records the FunctionGemma conversion cost resolving in
/// 2 of 6 recipe-runs across three runs of the same configuration, calls
/// whether 640 examples resolve it "close to a coin flip", and says in terms
/// that one run's verdict should not be quoted as the answer. A card is the
/// shortest place there is to quote a verdict, so it quotes none.
///
/// A card carries the model, the scorer and the sample size, and stops there,
/// besides its family label and what it takes and gives
/// ([ModelType.takesAndGives]).
/// It used to carry a third line apiece -- a phone run, a refused base, an
/// export that needed no flag -- and four cards' worth of those read as
/// footnotes rather than as one fact each, with nothing shared to compare
/// across. What is worth saying about a single run is worth a sentence in
/// `MEASUREMENTS.md`, which the link below the cards goes to.
///
/// Where a checkpoint has run is in the panel, one link per runtime, and only
/// where a section of `MEASUREMENTS.md` names that checkpoint and that
/// runtime, and only for a run of litetune's own `verify`: the CPU for every
/// card (its own section), a Mac's GPU for FunctionGemma (*The CPU and the GPU
/// on a Mac* names `google/functiongemma-270m-it`), and SM8750 for the four
/// checkpoints *Bundles `convert --npu` built, on SM8750 (2026-11-02)* names.
/// FunctionGemma's NPU run (*The same model on an NPU*) was its base weights
/// through litert-torch's own stages, not `verify`, and the phone runs of
/// bundles through Firebase Test Lab or flutter_edge_ai are not `verify`
/// either, so neither is listed. Gemma 3 270M also links a Mac's GPU
/// (*`.litertlm` with float32 and float16 weights*) and an NVIDIA L4 under
/// Linux (*The GPU on Windows and Linux*). The runs
/// those links name were not banking77 or tool-call scores of the card's
/// checkpoint (a later section scores fresh banking77 fine-tunes of four of
/// these bases on SM8750); the panel says "has run" and no more. Gemma 3 270M and Qwen2.5 0.5B Instruct also link *The same
/// checkpoints as ONNX folders*, which ran a fine-tune of each as an ONNX
/// folder on onnxruntime-genai's CPU, Gemma 3 270M's on Windows too, and
/// *ONNX folders per execution provider*, which ran them through WebGPU on a
/// Mac and through CUDA on an NVIDIA T4 under Linux. LFM2.5 350M links its own section for
/// both, *LiquidAI LFM2.5*, which ran its fine-tune as a `.litertlm` and as ONNX
/// folders on a Mac's CPU. The three picture models link their own subsections
/// of *Three picture models*: the CPU and a Mac's GPU for each, and ONNX on the
/// CPU for each (LFM2.5 VL's from its int4-tuned folder). FunctionGemma,
/// MiniCPM5 1B and Granite 4.1 3B link *MiniCPM5, Granite 4.1, FunctionGemma
/// and the tool path as ONNX folders* for their ONNX folders: the CPU for
/// each, a Mac's GPU through WebGPU for MiniCPM5, and an NVIDIA A100 under
/// Linux for all three. Qwen3 0.6B links the same section for the CPU, where
/// its tool-call fine-tune ran as ONNX folders. Gemma 4 E2B and E4B and
/// Nemotron 3.5 Bolt E2B and E4B link their subsections of *Gemma 4 and
/// Nemotron 3.5 Bolt tuned on pictures and audio clips* for their ONNX folders,
/// on the CPU and with CUDA on an NVIDIA A100 under Linux, and Gemma 4 E4B for
/// its `.litertlm` files on the CPU too.
///
/// Nothing follows the cards: what each run covered is on its model page,
/// and the numbers are on `/measurements`.
///
/// The size is in the card name because `models.py` scopes the `gemma-3-text`
/// family to the 270M and the 1B, and both are now measured -- two cards that
/// differ in nothing but size. Qwen3's cards carry their sizes because its rule
/// is scoped to the sizes that were run, and Qwen2.5's for the same reason,
/// where the rule is scoped to the sizes *and* variant.
class LlmModels extends StatelessComponent {
  const LlmModels({super.key});

  @override
  Component build(BuildContext context) {
    return MeasuredCards(
      page: '/models',
      label: 'Language models measured end to end so far',
      runs: measured,
    );
  }

  /// *The CPU and the GPU on a Mac*: its tool runs used
  /// `google/functiongemma-270m-it`.
  static const _mac = 'the-cpu-and-the-gpu-on-a-mac';

  /// *Bundles `convert --npu` built, on SM8750 (2026-11-02)*: gemma-3-270m-it,
  /// the Qwen2.5-0.5B-Instruct banking77 fine-tune, Qwen3-0.6B and
  /// MiniCPM5-1B, on a Galaxy S25 Ultra.
  static const _npuBundles = 'bundles-convert---npu-built-on-sm8750-2026-11-02';

  /// *More LiquidAI checkpoints*, which ran LFM2.5-230M, LFM2-700M and
  /// LFM2.5-2.6B on banking77 as `.litertlm` files and ONNX folders on a
  /// Linux CPU, and LFM2.5-230M also on an NVIDIA T4 under Linux.
  static const _lfm =
      'more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b';

  /// *NVIDIA Nemotron 3.5 Bolt E2B and E4B*, which ran both on banking77 as
  /// `.litertlm` files on a Linux CPU, beside the Gemma 4 checkpoints they were
  /// post-trained from. Gemma 4 E4B names it as the source of its banking77
  /// rows; its page does not show it (`homes.dart`).
  static const _bolt = 'nvidia-nemotron-35-bolt-e2b-and-e4b';

  /// Gemma 4 E2B's own section, *A third family, and the marker the
  /// vocabulary did not know*, whose subsections tune it and run it on
  /// LiteRT-LM's CPU backend.
  static const _gemma4 =
      'a-third-family-and-the-marker-the-vocabulary-did-not-know';

  /// *Gemma 4 E2B tuned on pictures: beans*, which ran the beans bundle on
  /// an NVIDIA A100's GPU under Linux and on an Apple M5 Pro's GPU.
  static const _gemma4Beans = 'gemma-4-e2b-tuned-on-pictures-beans';

  /// *Gemma 4 and Nemotron 3.5 Bolt tuned on pictures and audio clips*, whose
  /// subsections run each of the four checkpoints, tuned on beans pictures and
  /// on Speech Commands clips, as `.litertlm` files on LiteRT-LM's CPU and as
  /// ONNX folders on onnxruntime-genai's CPU and with CUDA on an NVIDIA A100
  /// under Linux.
  static const _e2bMedia = 'gemma-4-e2b-on-beans-and-speech-commands';
  static const _e4bMedia = 'gemma-4-e4b-on-beans-and-speech-commands';
  static const _boltE2bMedia =
      'nemotron-35-bolt-e2b-on-beans-and-speech-commands';
  static const _boltE4bMedia =
      'nemotron-35-bolt-e4b-on-beans-and-speech-commands';

  /// Where Qwen3 8B and Gemma 4 31B were measured.
  static const _qlora = 'a-lora-on-a-4-bit-base-qlora';

  /// *The same checkpoints as ONNX folders*: fine-tunes of
  /// `google/gemma-3-270m-it` and `Qwen/Qwen2.5-0.5B-Instruct`, each converted
  /// by `convert onnx` and verified on onnxruntime-genai on a Mac's CPU.
  static const onnxFolders = 'the-same-checkpoints-as-onnx-folders';

  /// *ONNX folders per execution provider*: fine-tunes of
  /// `google/gemma-3-270m-it` and `Qwen/Qwen2.5-0.5B-Instruct`, their
  /// `webgpu-*` folders verified on an Apple M5 Pro's GPU and their `cuda-*`
  /// folders on an NVIDIA T4 under Linux.
  static const _onnxPerProvider = 'onnx-folders-per-execution-provider';

  /// *`.litertlm` with float32 and float16 weights*: a gemma-3-270m-it
  /// fine-tune's bundles verified on an Apple M5 Pro's CPU and GPU.
  static const _floatWeights = 'litertlm-with-float32-and-float16-weights';

  /// *The GPU on Windows and Linux*: `verify --backend gpu` of the emotion
  /// decision bundle, a gemma-3-270m-it fine-tune (*Decisions: a model that
  /// chooses among options*), passed on an NVIDIA L4 under Linux. Its Windows
  /// run on an Intel Arc failed the harness, so no Windows GPU is listed.
  static const _gpuWindowsLinux = 'the-gpu-on-windows-and-linux';

  /// MEASUREMENTS.md's section on Qwen3.5 0.8B, 2B and 4B as ONNX folders.
  static const _qwen35Onnx = 'qwen-35-as-onnx-folders';

  /// *MiniCPM5, Granite 4.1, FunctionGemma and the tool path as ONNX
  /// folders*: the ONNX folders of those three checkpoints, on the CPU, on a
  /// Mac's GPU through WebGPU and on an NVIDIA A100 under Linux.
  static const _newOnnx =
      'minicpm5-granite-41-functiongemma-and-the-tool-path-as-onnx-folders';

  /// The runs, in the order the cards show them.
  static const measured = <MeasuredRun>[
    (
      name: 'FunctionGemma 270M',
      slug: 'functiongemma-270m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'tool-call scoring, 640 held-out rows',
      what:
          '270M parameters, text only. Google built it for tool calls: '
          'given a list of functions it picks one and fills in its '
          'arguments, which is the job an app needs done on the phone '
          'rather than in a round trip to a server. Small enough that '
          'the whole model ships inside the app.',
      hubId: 'google/functiongemma-270m-it',
      revision: null,
      anchor: 'the-headline-numbers',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'the-headline-numbers'),
        (target: RunTarget.macGpu, anchor: _mac),
        (target: RunTarget.onnxCpu, anchor: _newOnnx),
        (target: RunTarget.onnxMacGpu, anchor: _newOnnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _newOnnx),
      ],
    ),
    (
      name: 'Gemma 3 270M',
      slug: 'gemma-3-270m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, 600 held-out rows',
      what:
          '270M parameters, text only. In the banking77 run it was '
          'fine-tuned on 2,400 '
          'examples and evaluated as a 77-way intent classifier, rather than '
          'as a conversational model.',
      hubId: 'google/gemma-3-270m-it',
      revision: 'ac82b4e8',
      anchor: 'a-second-family-and-the-second-scorer',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'a-second-family-and-the-second-scorer',
        ),
        (target: RunTarget.macGpu, anchor: _floatWeights),
        (target: RunTarget.linuxGpu, anchor: _gpuWindowsLinux),
        (target: RunTarget.qualcommNpu, anchor: _npuBundles),
        (target: RunTarget.onnxCpu, anchor: onnxFolders),
        (target: RunTarget.onnxWindowsCpu, anchor: onnxFolders),
        (target: RunTarget.onnxMacGpu, anchor: _onnxPerProvider),
        (target: RunTarget.onnxLinuxGpu, anchor: _onnxPerProvider),
      ],
    ),
    (
      name: 'Gemma 3 1B',
      slug: 'gemma-3-1b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '1B parameters, text only. It was measured on the same banking77 '
          'split and through the same export rule as the 270M, providing a '
          'second size in one family without assuming that size predicts the '
          'conversion cost.',
      hubId: 'google/gemma-3-1b-it',
      revision: 'dcc83ea8',
      anchor: 'the-same-family-four-times-the-size',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'the-same-family-four-times-the-size'),
      ],
    ),
    (
      name: 'Qwen3 0.6B',
      slug: 'qwen3-0-6b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '0.6B parameters, text only. It was measured before litetune had a '
          'rule for its family, and exported with no flag from litetune; '
          'since 0.4.3 its rule hands the base '
          'model, and a checkpoint litetune trained on rendered prompts, '
          "LiteRT-LM's own Qwen 3 template.",
      hubId: 'Qwen/Qwen3-0.6B',
      revision: 'c1899de2',
      anchor: 'a-fourth-family-and-the-first-that-is-not-gemma',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'a-fourth-family-and-the-first-that-is-not-gemma',
        ),
        (target: RunTarget.qualcommNpu, anchor: _npuBundles),
        (target: RunTarget.onnxCpu, anchor: _newOnnx),
      ],
    ),
    (
      name: 'Qwen3 1.7B',
      slug: 'qwen3-1-7b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '1.7B parameters, text only, and the same chat template as the '
          "0.6B byte for byte, so its rule hands it LiteRT-LM's own Qwen 3 "
          'template on the same terms.',
      hubId: 'Qwen/Qwen3-1.7B',
      revision: '70d244cc',
      anchor: 'the-two-qwen-families-one-size-up',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'the-two-qwen-families-one-size-up'),
      ],
    ),
    (
      name: 'Qwen3 8B',
      slug: 'qwen3-8b',
      formats: [ModelFormat.litertLm],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '8.2B parameters, text only, with the same chat template as the '
          '0.6B byte for byte, and the largest text-only model measured here. '
          'Its LoRA was trained on the bfloat16 base and on a 4-bit one.',
      hubId: 'Qwen/Qwen3-8B',
      revision: 'b968826d',
      anchor: _qlora,
      runtimes: [(target: RunTarget.cpu, anchor: _qlora)],
    ),
    (
      name: 'Qwen2.5 0.5B Instruct',
      slug: 'qwen2-5-0-5b-instruct',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '0.5B parameters, text only: the smallest Qwen checkpoint measured '
          "here, and the Instruct variant, which is the one litetune's rule "
          'for the family covers. It renders with its own chat template, '
          "composed behind litetune's text-parts block.",
      hubId: 'Qwen/Qwen2.5-0.5B-Instruct',
      revision: '7ae55760',
      anchor:
          'a-fifth-family-and-the-first-where-channelwise-four-bits-answered',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor:
              'a-fifth-family-and-the-first-where-channelwise-four-bits-answered',
        ),
        (target: RunTarget.qualcommNpu, anchor: _npuBundles),
        (target: RunTarget.onnxCpu, anchor: onnxFolders),
        (target: RunTarget.onnxMacGpu, anchor: _onnxPerProvider),
        (target: RunTarget.onnxLinuxGpu, anchor: _onnxPerProvider),
      ],
    ),
    (
      name: 'Qwen2.5 1.5B Instruct',
      slug: 'qwen2-5-1-5b-instruct',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '1.5B parameters, text only, and the same chat template as the '
          '0.5B Instruct byte for byte, composed behind the same text-parts '
          "block, and the larger of the two sizes litetune's rule for the "
          'family covers.',
      hubId: 'Qwen/Qwen2.5-1.5B-Instruct',
      revision: '989aa798',
      anchor: 'the-two-qwen-families-one-size-up',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'the-two-qwen-families-one-size-up'),
      ],
    ),
    (
      name: 'Qwen3.5 0.8B',
      slug: 'qwen3-5-0-8b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how:
          'exact-text scoring, 600 held-out rows on LiteRT-LM, 300 as ONNX folders',
      what:
          '0.8B parameters, and litetune tunes it on text. Most of its layers '
          'are not attention: 18 of its 24 are linear attention. It takes '
          "LiteRT-LM's own Qwen 3.5 template, edited to render a single "
          'turn as the checkpoint does, and verify gives every prompt an '
          'Engine of its own.',
      hubId: 'Qwen/Qwen3.5-0.8B',
      revision: '2fc06364',
      anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
        ),
        (target: RunTarget.onnxCpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxMacGpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _qwen35Onnx),
      ],
    ),
    (
      name: 'Qwen3.5 2B',
      slug: 'qwen3-5-2b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how:
          'exact-text scoring, 600 held-out rows on LiteRT-LM, 300 as ONNX folders',
      what:
          '2B parameters, tuned on text under the same rule as the 0.8B: its '
          'bundle carries the same edited template, byte for byte, and verify '
          'gives every prompt an Engine of its own.',
      hubId: 'Qwen/Qwen3.5-2B',
      revision: '15852e8c',
      anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
        ),
        (target: RunTarget.onnxCpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxMacGpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _qwen35Onnx),
      ],
    ),
    (
      name: 'Qwen3.5 4B',
      slug: 'qwen3-5-4b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how: 'exact-text scoring, 300 held-out rows',
      what:
          '4B parameters, and litetune tunes it on text. Its own chat template opens a think '
          'block by default, so litetune trains, converts and verifies it '
          'with thinking off, and its bundle carries the edited Qwen 3.5 '
          'template that closes the block.',
      hubId: 'Qwen/Qwen3.5-4B',
      revision: '851bf6e8',
      anchor: 'qwen35-4b-with-thinking-off',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'qwen35-4b-with-thinking-off'),
        (target: RunTarget.onnxCpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxMacGpu, anchor: _qwen35Onnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _qwen35Onnx),
      ],
    ),
    (
      name: 'MiniCPM5 1B',
      slug: 'minicpm5-1b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          "1B parameters, text only. It takes LiteRT-LM's own MiniCPM5 "
          'template, edited for the start token its checkpoint template '
          'prints itself: the runtime puts that token in front of what it '
          'renders, and the first export of it could not check that.',
      hubId: 'openbmb/MiniCPM5-1B',
      revision: '87179e5c',
      anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
        ),
        (target: RunTarget.qualcommNpu, anchor: _npuBundles),
        (target: RunTarget.onnxCpu, anchor: _newOnnx),
        (target: RunTarget.onnxMacGpu, anchor: _newOnnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _newOnnx),
      ],
    ),
    (
      name: 'Granite 4.1 3B',
      slug: 'granite-4-1-3b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '3.4B parameters, text only, and the one IBM model measured here. '
          "Its own chat template, composed behind litetune's text-parts "
          'block, as both Qwen2.5 sizes are.',
      hubId: 'ibm-granite/granite-4.1-3b',
      revision: 'c0650403',
      anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
      runtimes: [
        (
          target: RunTarget.cpu,
          anchor: 'three-more-families-granite-41-minicpm5-and-qwen-35',
        ),
        (target: RunTarget.onnxCpu, anchor: _newOnnx),
        (target: RunTarget.onnxLinuxGpu, anchor: _newOnnx),
      ],
    ),
    (
      name: 'LFM2.5 350M',
      slug: 'lfm2-5-350m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '350M parameters, text only, from Liquid AI: 6 attention layers '
          'between 10 short convolutions. It takes LiteRT-LM\'s LFM2 template, '
          'edited to write a conversation as the checkpoint\'s own does, LoRA '
          'reaches its eight linear projections, and a LoRA '
          'file on a shared base its attention only.',
      hubId: 'LiquidAI/LFM2.5-350M',
      revision: '9921cd4d',
      anchor: 'liquidai-lfm25',
      runtimes: [
        (target: RunTarget.cpu, anchor: 'liquidai-lfm25'),
        (target: RunTarget.onnxCpu, anchor: 'liquidai-lfm25'),
      ],
    ),
    (
      name: 'LFM2.5 230M',
      slug: 'lfm2-5-230m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '230M parameters, text only, from Liquid AI: 6 attention layers '
          'between 8 short convolutions. It takes the template and the LoRA '
          'names the 350M takes.',
      hubId: 'LiquidAI/LFM2.5-230M',
      revision: '40cb2ad3',
      anchor: _lfm,
      runtimes: [
        (target: RunTarget.cpu, anchor: _lfm),
        (target: RunTarget.linuxGpu, anchor: _lfm),
        (target: RunTarget.onnxCpu, anchor: _lfm),
      ],
    ),
    (
      name: 'LFM2 700M',
      slug: 'lfm2-700m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '742M parameters, text only, from Liquid AI\'s LFM2 line: 6 '
          'attention layers between 10 short convolutions. Its bundle carries '
          'LiteRT-LM\'s LFM2 template, edited to write a conversation as the '
          'checkpoint\'s own does.',
      hubId: 'LiquidAI/LFM2-700M',
      revision: '86f49fc9',
      anchor: _lfm,
      runtimes: [
        (target: RunTarget.cpu, anchor: _lfm),
        (target: RunTarget.onnxCpu, anchor: _lfm),
      ],
    ),
    (
      name: 'LFM2.5 2.6B',
      slug: 'lfm2-5-2-6b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text],
      output: ModelOutput.text,
      how: 'exact-text scoring, the same 600 held-out rows',
      what:
          '2.6B parameters, text only, 8 attention layers between 22 short '
          'convolutions. Its own template opens a think block in every '
          'prompt, and so does the template its bundle carries.',
      hubId: 'LiquidAI/LFM2.5-2.6B',
      revision: '7141b56c',
      anchor: _lfm,
      runtimes: [
        (target: RunTarget.cpu, anchor: _lfm),
        (target: RunTarget.onnxCpu, anchor: _lfm),
      ],
    ),
    (
      name: 'Gemma 4 E2B',
      slug: 'gemma-4-e2b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [
        ModelInput.text,
        ModelInput.images,
        ModelInput.audio,
        ModelInput.video,
      ],
      output: ModelOutput.text,
      how:
          'exact-text scoring, the same 600 held-out rows of text and 300 '
          'each of pictures and clips',
      what:
          'About 5B parameters, and multimodal — a text tower with '
          'vision and audio towers beside it. For an assistant that has '
          'to see or hear as well as read. It can also be fine-tuned on rows '
          'with a picture or a 16 kHz WAV clip, with the towers kept and LoRA '
          'on the text tower. The LoRA run is scoped to the text tower '
          'because all three use the same projection names and a run scoped '
          'by name alone reaches every one of them.',
      hubId: 'google/gemma-4-E2B-it',
      // Its own section, whose subsections tune it on banking77, pictures
      // and sound clips at this revision. The Bolt section measures it too,
      // as the checkpoint Bolt was post-trained from, but is about Bolt, and
      // a Gemma 4 page does not open on it (owner, 2026-12-26).
      revision: '3e22461f',
      anchor: _gemma4,
      runtimes: [
        (target: RunTarget.cpu, anchor: _gemma4),
        (target: RunTarget.macGpu, anchor: _gemma4Beans),
        (target: RunTarget.linuxGpu, anchor: _gemma4Beans),
        (target: RunTarget.onnxCpu, anchor: _e2bMedia),
        (target: RunTarget.onnxLinuxGpu, anchor: _e2bMedia),
      ],
    ),
    (
      name: 'Gemma 4 E4B',
      slug: 'gemma-4-e4b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [
        ModelInput.text,
        ModelInput.images,
        ModelInput.audio,
        ModelInput.video,
      ],
      output: ModelOutput.text,
      how:
          'exact-text scoring, 600 held-out rows of text and 300 each of '
          'pictures and clips',
      what:
          "About 8B parameters, the larger size of Gemma 4 E2B's family. It "
          'takes the same export flags with its own LiteRT-LM template, and '
          'its LoRA run is scoped to the text tower as on E2B; no base with '
          'LoRA slots is exported for it.',
      hubId: 'google/gemma-4-E4B-it',
      revision: '4ecc2ba6',
      anchor: _bolt,
      runtimes: [
        (target: RunTarget.cpu, anchor: _e4bMedia),
        (target: RunTarget.onnxCpu, anchor: _e4bMedia),
        (target: RunTarget.onnxLinuxGpu, anchor: _e4bMedia),
      ],
    ),
    (
      name: 'Gemma 4 31B',
      slug: 'gemma-4-31b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how: 'exact-text scoring, 50 held-out rows',
      what:
          'About 31B parameters, the largest base measured here. tune holds '
          'it in 4 bits on a 40 GB GPU without being told, and its bundle '
          "carries LiteRT-LM's own template for this size.",
      hubId: 'google/gemma-4-31B-it',
      revision: '842da379',
      anchor: _qlora,
      runtimes: [(target: RunTarget.cpu, anchor: _qlora)],
    ),
    (
      name: 'Nemotron 3.5 Bolt E2B',
      slug: 'nemotron-3-5-bolt-e2b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [
        ModelInput.text,
        ModelInput.images,
        ModelInput.audio,
        ModelInput.video,
      ],
      output: ModelOutput.text,
      how:
          'exact-text scoring, the same 600 held-out rows of text and 300 '
          'each of pictures and clips',
      what:
          "About 5B parameters: NVIDIA's post-train of Gemma 4 E2B, with the "
          'same architecture, a text tower with vision and audio towers beside '
          "it. It takes Gemma 4 E2B's export flags and template (for a "
          "checkpoint trained with tools, edited to render as Bolt's own "
          'does), LoRA on the text tower, and a LoRA file on a shared base, '
          'attention only.',
      hubId: 'nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16',
      revision: 'a72c56a6',
      anchor: _bolt,
      runtimes: [
        (target: RunTarget.cpu, anchor: _bolt),
        (target: RunTarget.onnxCpu, anchor: _boltE2bMedia),
        (target: RunTarget.onnxLinuxGpu, anchor: _boltE2bMedia),
      ],
    ),
    (
      name: 'Nemotron 3.5 Bolt E4B',
      slug: 'nemotron-3-5-bolt-e4b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [
        ModelInput.text,
        ModelInput.images,
        ModelInput.audio,
        ModelInput.video,
      ],
      output: ModelOutput.text,
      how:
          'exact-text scoring, the same 600 held-out rows of text and 300 '
          'each of pictures and clips',
      what:
          "About 8B parameters: NVIDIA's post-train of Gemma 4 E4B, with the "
          "same architecture. It takes Gemma 4 E4B's export flags and template "
          "(for a checkpoint trained with tools, edited to render as Bolt's own "
          'does), and LoRA on the text tower.',
      hubId: 'nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16',
      revision: '45cdd367',
      anchor: _bolt,
      runtimes: [
        (target: RunTarget.cpu, anchor: _bolt),
        (target: RunTarget.onnxCpu, anchor: _boltE4bMedia),
        (target: RunTarget.onnxLinuxGpu, anchor: _boltE4bMedia),
      ],
    ),
    (
      name: 'LFM2.5 VL 450M',
      slug: 'lfm2-5-vl-450m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images],
      output: ModelOutput.text,
      how: 'exact-text scoring of pictures, 300 held-out rows',
      what:
          '450M parameters, from Liquid AI: a SigLIP2 vision tower and a '
          'projector in front of an LFM2 text decoder. litetune fine-tunes it '
          'on rows with a picture, LoRA on the text decoder and the vision '
          'tower frozen, and converts it with its vision encoder to an lfm2 '
          'bundle and to an ONNX folder; every picture is resized to 512 x 512 '
          'and read as 256 soft tokens. Tuned on text rows, it takes tool calls '
          'through LiteRT-LM.',
      hubId: 'LiquidAI/LFM2.5-VL-450M',
      revision: 'fc6221ca',
      anchor: _lfmVl,
      runtimes: [
        (target: RunTarget.cpu, anchor: _lfmVl),
        (target: RunTarget.macGpu, anchor: _lfmVl),
        (target: RunTarget.onnxCpu, anchor: _lfmVl),
      ],
    ),
    (
      name: 'SmolVLM2 500M',
      slug: 'smolvlm2-500m',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how:
          'exact-text scoring of pictures (300 held-out rows) and of video '
          'clips (307 held-out rows)',
      what:
          '500M parameters, from Hugging Face: a SigLIP vision tower and a '
          'connector in front of a Llama text decoder. litetune fine-tunes it '
          'on rows with a picture or a video clip, LoRA on the text decoder, '
          'and converts it to a fast_vlm bundle and to an ONNX folder in its '
          'own layout; every picture, and every frame a clip is sampled to at '
          '1 fps (up to 64), is resized to 512 x 512 and read as 64 soft '
          'tokens.',
      hubId: 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
      revision: '4cde9d20',
      anchor: _smolVlm,
      runtimes: [
        (target: RunTarget.cpu, anchor: _smolVlm),
        (target: RunTarget.macGpu, anchor: _smolVlm),
        (target: RunTarget.onnxCpu, anchor: _smolVlm),
        (target: RunTarget.onnxMacGpu, anchor: _smolVideo),
      ],
    ),
    (
      name: 'InternVL3 1B',
      slug: 'internvl3-1b',
      formats: [ModelFormat.litertLm, ModelFormat.onnx],
      inputs: [ModelInput.text, ModelInput.images, ModelInput.video],
      output: ModelOutput.text,
      how: 'exact-text scoring of pictures, 300 held-out rows',
      what:
          'About 1B parameters, from OpenGVLab: an InternViT vision tower and '
          'a projector in front of a Qwen2 text decoder. litetune fine-tunes it '
          'on rows with a picture, LoRA on the text decoder, and converts it to '
          'a fast_vlm bundle and to an ONNX folder in its own layout; every '
          'picture is resized to 448 x 448 and read as 256 soft tokens.',
      hubId: 'OpenGVLab/InternVL3-1B-hf',
      revision: '014c0583',
      anchor: _internVl,
      runtimes: [
        (target: RunTarget.cpu, anchor: _internVl),
        (target: RunTarget.macGpu, anchor: _internVl),
        (target: RunTarget.onnxCpu, anchor: _internVl),
      ],
    ),
  ];

  /// The three picture models' own sections, under *Three picture models:
  /// LFM2.5-VL-450M, SmolVLM2-500M and InternVL3-1B*: each tuned on the beans
  /// pictures and run on a Mac's CPU and GPU, SmolVLM2 and InternVL3 also as
  /// ONNX folders on its CPU.
  static const _lfmVl = 'lfm25-vl-450m-on-beans-pictures';
  static const _smolVlm = 'smolvlm2-500m-on-beans-pictures';

  /// SmolVLM2's video run, under *SmolVLM2-500M on video: CLEVRER*: every
  /// precision on a Mac's CPU and GPU and as ONNX folders on its CPU and WebGPU.
  static const _smolVideo = 'smolvlm2-500m-on-video-clevrer';
  static const _internVl = 'internvl3-1b-on-beans-pictures';
}
