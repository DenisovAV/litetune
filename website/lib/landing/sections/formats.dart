import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// What comes out of the pipeline, and what it is compatible with.
///
/// .litertlm is the primary output and comes first; the Output row's qualifier
/// names the other two, `convert onnx`'s folder (the other format) and then
/// `convert litertlm --for-base`'s adapter file, and says the rows
/// under it are about .litertlm. Three more rows
/// carry a qualifier in muted text rather than a claim: the platforms row says
/// that in flutter_edge_ai web is a preview with no LoRA for a .litertlm
/// (its README, 2.8.0: "⚠️ preview", and LoRA for a .litertlm "natively"),
/// with Google's JavaScript API a separate early preview, the acceleration row keeps
/// LiteRT-LM's runtime capabilities separate from the backends litetune can
/// measure, and the models row says what has been measured end to end, which
/// is less than what exports. The last two are on the docs page
/// `/docs/limitations` and the first on `/docs/apps`; a compatibility table that quietly
/// drops any of them would be the exact failure the tool was built to catch.
///
/// The LiteRT-LM row is also a Whisper's output (docs/formats.md, *A Whisper*):
/// one `model.litertlm` per precision holding a graph with two signatures,
/// `encode` and `decode`, with its speech-to-text metadata and tokenizer;
/// `convert tflite` writes that graph as a bare `model.tflite`. Its `convert onnx` writes onnxruntime-genai folders, so a
/// Whisper sits in the ONNX Runtime GenAI row rather than the ONNX Runtime one.
///
/// The LiteRT and ONNX Runtime rows are a robot policy's output
/// (docs/formats.md, *A VLA policy*): `model.tflite` for LiteRT's
/// CompiledModel, not a .litertlm, and `model.onnx` for ONNX Runtime, not an
/// ONNX Runtime GenAI folder, so each has a row of its own rather than a place
/// in the language-model rows. The graph counts are the code's:
/// `vla_groot.GRAPHS` is four (embed, vision, llm, head) and
/// `vla_groot_onnx.GRAPHS` five (the head split into head_prefix and
/// head_step); `vla_pi05.GRAPHS` four (embed, vision, prefix, head) and
/// `vla_pi05_onnx.GRAPHS` four (embed, vision, prefix, step). A
/// bge-small-en-v1.5 fine-tune is a `model.onnx` for ONNX Runtime too
/// (docs/formats.md, *An embedding model exported*), so the ONNX Runtime row
/// names it.
///
/// The models row is cut to what was actually run, where cutting is what it
/// takes. The
/// qualifier names the two sizes and not "Gemma 3" because `models.py` scopes
/// `gemma-3-text` to the 270M and the 1B, and both are now measured, and
/// the list says "Gemma 3 (text)" for the same reason one level up: that
/// family rule covers those two sizes and no others. 4B and larger match no
/// rule at all. They are `Gemma3ForConditionalGeneration` with a vision
/// tower and a `model_type` of plain `gemma3`, which the exporter already
/// recognises — so the override the rule would add is unnecessary for them,
/// and it would assert a reason ("config.json says gemma3_text, which the
/// exporter does not recognise") that is untrue of them and would ship in the
/// manifest saying so. A family rule is a claim to have checked, and nobody
/// here has. They export
/// under the unknown-family note instead, so the row must not promise them.
///
/// Gemma 4 carries its variants for the same reason: `plan_export` returns an
/// unusable plan for a bare `gemma-4`, because the chat template override it
/// needs is per-variant and guessing one would ship a wrong template. E2B and
/// E4B pass, and so does a bare `gemma-4` whose caller supplies the override
/// itself — the refusal names that flag.
///
/// FunctionGemma is written bare because one size is all this repository has
/// ever named — `functiongemma-270m-it`, everywhere it appears. That is not
/// something `models.py` encodes: its rule matches the family generically,
/// unlike the Gemma 3 one, which enumerates. So if a second size ships, no
/// check here will notice, and this line needs a size too.
///
/// Qwen3 carries its sizes for the Gemma 3 reason: `models.py` claims `qwen-3`
/// by size, and 0.6B, 1.7B and 8B are the ones run. Its other sizes, and the Qwen 3
/// models built on other architectures, match no rule and export under the
/// unknown-family note. Qwen2.5 likewise: 0.5B and 1.5B Instruct.
///
/// The acceleration row's runtime sentence names NPU only as a
/// platform-specific LiteRT-LM capability; its qualifier says where `verify
/// --backend npu` measures an NPU file. `convert litertlm --npu` compiles for
/// four Qualcomm SoCs (SM8550, SM8650, SM8750, SM8850) on Linux x86-64: an
/// EmbeddingGemma 2 graft's encoder, and a generation bundle for four
/// language-model families at the sizes that have run on an SM8750 NPU
/// (`gemma-3-text` 270M, `qwen-3` 0.6B, `qwen-2.5` 0.5B, `minicpm5` 1B; docs/formats.md,
/// *A generation bundle for a Qualcomm NPU*). It also compiles for two Intel
/// NPUs (`PTL`, `LNL`) on Windows x86-64: an EmbeddingGemma 2 graft's encoder.
/// A SmolVLA policy compiles for QCS8275 on Linux x86-64, and on a Mac in a Linux x86-64
/// container where Docker runs.
/// Any other family or size is refused. `verify --backend npu` runs a Qualcomm
/// file on the phone adb reaches and an Intel one on a Windows machine with the
/// NPU it was compiled for; LiteRT-LM's CPU and GPU cannot run either. Keeping
/// that out of the runtime sentence stops a reader taking it as a promise about
/// every bundle `convert litertlm` hands them.
///
/// "Conversion currently uses the CPU export path" holds with `--npu` too: a
/// Qualcomm compile runs on a Linux x86-64 host and an Intel one on a Windows
/// x86-64 host, not on CUDA or MPS.
class Formats extends StatelessComponent {
  const Formats({super.key});

  static const acceleration =
      'LiteRT-LM runs compatible .litertlm files on CPU and GPU, with '
      'platform-specific NPU support';

  static const accelerationQualifier =
      ' — litetune can use CUDA or Apple GPU (MPS) for training and the float '
      'reference, and for a Whisper\'s int4 training inside convert. '
      'Conversion currently '
      'uses the CPU export path; verify '
      'measures the converted model on CPU or GPU, and an NPU file on a '
      'Qualcomm phone or an Intel NPU';

  /// Followed by a link to `/models`, which lists the measured runs one card
  /// apiece. The list used to be spelled out here and grew with every family.
  static const measuredQualifier =
      ' — fewer have been measured end to end than export; which, and how, is '
      'on ';

  static const heading = 'Output formats';

  /// The precision names `--recipe` takes on both paths
  /// (`recipes.ALIASES`, `onnx_convert.RECIPES`), each a recipe the report
  /// records beside it. `int4` is GPTQ's under `convert litertlm`
  /// (`int4_gptq`); `int4-tuned` is that file with its scales, norms and
  /// biases tuned on a GPU, refused without one (`convert --recipe`'s help;
  /// docs/formats.md, *int4-tuned*). `/llms.txt` says the same.
  static const precisions =
      'fp32 · fp16 · int8 · int4 (by GPTQ, for a .litertlm; trained on its '
      'grid, for a Whisper) · int4-tuned '
      "(GPTQ's int4 with its scales, norms and biases tuned on a GPU)";

  /// The families `convert onnx` takes, for its own row: the families part
  /// of [onnx] (README matrix, `convert onnx` column), which refuses Qwen3 8B
  /// alone of the rows `convert litertlm` takes.
  static const onnxModels =
      'Gemma 3 270M/1B, FunctionGemma, Qwen3 0.6B/1.7B, Qwen2.5 0.5B/1.5B '
      'Instruct, Qwen3.5 0.8B/2B/4B, MiniCPM5 1B, Granite 4.1 3B, ten LFM2 and '
      'LFM2.5 checkpoints, LFM2.5 VL 450M, SmolVLM2 500M, InternVL3 1B, '
      'Gemma 4 E2B, E4B and 31B and Nemotron 3.5 Bolt E2B and E4B';

  /// What `convert litertlm --for-base` writes (docs/formats.md, *LoRA files on
  /// one base*): an adapter trained with `tune --delivery adapter`, which
  /// LiteRT-LM attaches per session to a base `convert litertlm --lora-slots`
  /// exported, for the tasks each family takes as that section lists them.
  /// `/llms.txt` says the same.
  static const loraFile =
      'a .lora.tflite adapter, which LiteRT-LM attaches per '
      'session to one shared .litertlm base: text, JSON by a schema and '
      'decisions for '
      'FunctionGemma 270M, Gemma 3 270M/1B, Qwen3, Qwen2.5, MiniCPM5, Qwen3.5, '
      'LFM2 and LFM2.5 (attention only), Gemma 4 E2B and Nemotron 3.5 Bolt E2B '
      '(attention only), '
      'tool calls through the runtime '
      'for FunctionGemma, '
      'images and audio clips for Gemma 4 E2B';

  /// What `convert onnx` writes, for which families and where it runs
  /// (docs/formats.md, *An ONNX folder for onnxruntime-genai*): the builder's folder,
  /// one per execution provider (`onnx_convert.EXECUTION_PROVIDERS`) and recipe,
  /// fp32, fp16, int8 or int4, every recipe built for each provider it works
  /// on (`cuda-fp32` and `cpu-fp16` are not); the thirty sizes
  /// `onnx_convert.SIZES` takes, every other size and family refused, so every
  /// size is named (the ten LFM ones by count, the others by name); tool calls for the families `models.wire_format_for` names a wire
  /// format for; the twenty models MEASUREMENTS.md reports this path on, by
  /// name only. A bge-small-en-v1.5 fine-tune is exported as an embedding
  /// graph instead (docs/formats.md, *An embedding model exported*).
  /// `/llms.txt` says the same.
  static const onnx =
      'an ONNX Runtime GenAI folder per execution provider (CPU, CUDA, '
      'WebGPU), fp32 to int4 where that provider runs it, for Gemma 3 '
      '270M/1B, FunctionGemma, Qwen3 0.6B/1.7B, Qwen2.5 0.5B/1.5B Instruct, '
      'Qwen3.5 0.8B/2B/4B, MiniCPM5 1B, Granite 4.1 3B, ten LFM2 and LFM2.5 '
      'checkpoints, LFM2.5 VL 450M and InternVL3 1B with their images, '
      'SmolVLM2 500M with its images and videos, and Gemma 4 E2B/E4B/31B and '
      'Nemotron 3.5 Bolt E2B/E4B with their images and audio (31B has no '
      'audio), with tool calls for FunctionGemma, Qwen and LFM, '
      'measured on Gemma 3 270M, FunctionGemma, Qwen3 0.6B, Qwen2.5 0.5B '
      'Instruct, Qwen3.5 0.8B/2B/4B, MiniCPM5 1B, Granite 4.1 3B, LFM2.5 230M/350M/2.6B, LFM2 '
      '700M, LFM2.5 VL 450M, SmolVLM2 500M, InternVL3 1B, Gemma 4 E2B/E4B '
      'and Nemotron 3.5 Bolt E2B/E4B; and one '
      'ONNX graph per precision, fp32 to int4, for a bge-small-en-v1.5 '
      'fine-tune, measured on it';

  /// The families `convert litertlm` exports. `/llms.txt` lists the same line.
  static const models =
      'Gemma 3 (text), Gemma 4 E2B/E4B/31B, Nemotron 3.5 Bolt E2B/E4B, '
      'Qwen3 0.6B/1.7B/8B, '
      'Qwen2.5 0.5B/1.5B Instruct, Qwen3.5, MiniCPM5 1B, Granite 4.1 3B, '
      'LFM2.5 230M/350M/1.2B Instruct/1.2B Thinking/1.2B JP/1.2B '
      'JP-202606/2.6B, LFM2 700M/2.6B/2.6B Exp, LFM2.5 VL 450M, SmolVLM2 '
      '500M, InternVL3 1B, FunctionGemma, '
      'EmbeddingGemma 2 and bge-small-en-v1.5 as a '
      "decider, Whisper tiny, base and small as a .litertlm and as its bare "
      "LiteRT graph, SmolVLA as a LiteRT file for LiteRT's "
      'CompiledModel, and GR00T N1.7 and π0.5 as four LiteRT graphs each';

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text(heading)]),
      div(classes: 'defs', [
        _row('LiteRT-LM', [
          span(classes: 'mono', [Component.text('.litertlm')]),
          Component.text(
            ' file — a whole model, or a LoRA file (.lora.tflite, an adapter) '
            "on one shared .litertlm base; a Whisper, one file per precision, "
            'holding its LiteRT graph, speech-to-text metadata and tokenizer',
          ),
        ]),
        _row('LiteRT', [
          span(classes: 'mono', [Component.text('model.tflite')]),
          Component.text(
            " — a robot policy for LiteRT's "
            'CompiledModel: SmolVLA, one file per recipe; GR00T N1.7 and π0.5, four '
            'graphs per recipe; a Whisper, one file per precision (convert '
            'tflite), the graph its .litertlm holds',
          ),
        ]),
        _row('ONNX Runtime', [
          span(classes: 'mono', [Component.text('model.onnx')]),
          Component.text(
            ' — a robot policy for ONNX Runtime: SmolVLA, one graph per '
            'recipe; GR00T N1.7, five graphs per recipe; π0.5, four; and a '
            'bge-small-en-v1.5 fine-tune, one graph per precision',
          ),
        ]),
        _row('ONNX Runtime GenAI', [
          Component.text(
            'An ONNX folder per execution provider: CPU, CUDA or WebGPU, for '
            '$onnxModels, and for Whisper tiny, base and small',
          ),
          span(classes: 'qualifier', [
            Component.text(
              ' — Qwen3 8B is refused; the rows below the precisions are '
              'about .litertlm',
            ),
          ]),
        ]),
        _row('Precisions', [Component.text(precisions)]),
        _row('Platforms', [
          Component.text('Android, iOS, macOS, Linux and Windows natively'),
          span(classes: 'qualifier', [
            Component.text(
              " — in a browser, Google's JavaScript API, an early preview, runs "
              'a .litertlm: a prompt, a picture, a tool call or a sentence to a '
              'vector; flutter_edge_ai runs one on the web as a preview. A LoRA '
              "file is applied natively, by litertlm_dart and Google's Python "
              'package',
            ),
          ]),
        ]),
        _row('Acceleration', [
          Component.text(acceleration),
          span(classes: 'qualifier', [Component.text(accelerationQualifier)]),
        ]),
        _row('Models (.litertlm)', [
          Component.text(models),
          span(classes: 'qualifier', [
            Component.text(measuredQualifier),
            a(href: '/models', [Component.text('the models page')]),
          ]),
        ]),
      ]),
    ]);
  }

  /// `Tasks` renders its rows with these classes too; their rules are below.
  static Component _row(String term, List<Component> definition) =>
      div(classes: 'def', [
        div(classes: 'def-term', [Component.text(term)]),
        div(classes: 'def-value', definition),
      ]);

  @css
  static List<StyleRule> get styles => [
    css('.defs').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      raw: const {'max-width': '62ch'},
      // A trailing rule under the last row closes the block; without it the
      // list reads as if it were cut off.
      border: Border.only(
        bottom: BorderSide(
          color: Brand.line,
          width: 1.px,
          style: BorderStyle.solid,
        ),
      ),
    ),
    css('.def').styles(
      display: Display.flex,
      gap: Gap.all(1.75.rem),
      padding: Padding.symmetric(vertical: 0.95.rem),
      border: Border.only(
        top: BorderSide(
          color: Brand.line,
          width: 1.px,
          style: BorderStyle.solid,
        ),
      ),
    ),
    css('.def-term').styles(
      color: Brand.muted,
      fontSize: 1.rem,
      width: 8.rem,
      flex: const Flex(shrink: 0),
    ),
    css(
      '.def-value',
    ).styles(color: Brand.ink, fontSize: 1.rem, lineHeight: 1.55.em),
    css('.qualifier').styles(color: Brand.muted),
    css('.qualifier a').styles(color: Brand.body),
    css('.mono').styles(fontFamily: Brand.fontMono, fontSize: 0.95.rem),
    StyleRule.media(
      query: MediaQuery.screen(maxWidth: 640.px),
      styles: [
        css(
          '.def',
        ).styles(flexDirection: FlexDirection.column, gap: Gap.all(0.3.rem)),
        css('.def-term').styles(width: Unit.auto, fontSize: 0.9.rem),
      ],
    ),
  ];
}
