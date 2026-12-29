import 'package:jaspr/jaspr.dart';

import 'measured_cards.dart';

/// `/models/embeddings`: EmbeddingGemma 2 and bge-small-en-v1.5, the embedding
/// models litetune fine-tunes, converts and verifies.
///
/// The same card and panel as the language-model half and nothing
/// else. It used to carry three sections of its own under the card -- what
/// each command does, four tables of scores and a list of what was not
/// measured -- which put numbers on `/models` that the other half keeps on
/// `/measurements`, and repeated what the docs and MEASUREMENTS.md already
/// say in full. A card carries no score on either half; the link under it
/// goes to the section with the tables.
///
/// The card's facts come from MEASUREMENTS.md: the checkpoint and revision
/// from *The graft*, the held-out count from *litetune end to end*, and the
/// runtimes from the sections that name EmbeddingGemma 2 and that
/// runtime; bge-small-en-v1.5's from its own section, *bge-small-en-v1.5: a
/// decider fine-tuned and exported*. `models_page_test.dart` checks every
/// numeral on this half against the sections of MEASUREMENTS.md and of
/// docs/models.md, docs/tasks.md and docs/formats.md that name either model.
class EmbeddingModels extends StatelessComponent {
  const EmbeddingModels({super.key});

  /// EmbeddingGemma 2 as a card, in the shape the language models use.
  ///
  /// The revision is the checkpoint's, as MEASUREMENTS.md pins it in *The
  /// graft* (`google/embeddinggemma-2` at `914f7f89`). The anchor is the
  /// section that introduces the path and holds the end-to-end runs.
  ///
  /// The CPU link is that section too, not its *litetune end to end*
  /// subsection: the subsection names neither the checkpoint nor the CPU,
  /// while the section names both -- LiteRT-LM 0.18.0's `EmbeddingEngine` on
  /// the CPU backend of an x86-64 Linux machine.
  static const MeasuredRun embeddingGemma2 = (
    name: 'EmbeddingGemma 2',
    slug: 'embeddinggemma-2',
    formats: [ModelFormat.litertLm],
    inputs: [
      ModelInput.text,
      ModelInput.images,
      ModelInput.audio,
      ModelInput.video,
    ],
    output: ModelOutput.vector,
    how: 'centroid decider, 2,617 held-out rows',
    what:
        "270M parameters: the text tower of Google's EmbeddingGemma 2. An app "
        "uses it through flutter_edge_ai's EmbeddingModel.createDecider, which "
        'embeds the input and answers with the option whose examples have the '
        'nearest centroid. litetune fine-tunes the tower on a decision and '
        "writes the result into Google's own .litertlm file, so the app loads "
        'one file and nothing ships beside it. It can also be fine-tuned on '
        'pictures, several decisions in one tune, and written into '
        "Google's text-vision file.",
    hubId: 'google/embeddinggemma-2',
    revision: '914f7f89',
    anchor: _section,
    runtimes: [
      (target: RunTarget.cpu, anchor: _section),
      (target: RunTarget.windowsCpu, anchor: _picturesSection),
      (target: RunTarget.macGpu, anchor: 'the-cpu-and-the-gpu-on-a-mac'),
      (target: RunTarget.windowsGpu, anchor: _windowsAndLinuxGpu),
      (target: RunTarget.linuxGpu, anchor: _windowsAndLinuxGpu),
      (
        target: RunTarget.qualcommNpu,
        anchor: 'embeddinggemma-2-on-a-qualcomm-npu',
      ),
      (
        target: RunTarget.intelNpu,
        anchor: 'the-same-fine-tune-on-intel-panther-lake-and-lunar-lake',
      ),
    ],
  );

  /// bge-small-en-v1.5 as a card: text in, a vector out, exported by
  /// litetune itself as a .litertlm and as ONNX.
  ///
  /// The revision, the size and the vector width are its section's
  /// (`BAAI/bge-small-en-v1.5` at `5c38ec7c`, 33M parameters, 384-wide
  /// vectors). Both runtimes link that section: it ran every file on the
  /// Mac's CPU and, with `--backend gpu`, on its GPU.
  static const MeasuredRun bgeSmallEnV15 = (
    name: 'bge-small-en-v1.5',
    slug: 'bge-small-en-v1-5',
    formats: [ModelFormat.litertLm, ModelFormat.onnx],
    inputs: [ModelInput.text],
    output: ModelOutput.vector,
    how: 'centroid decider, 2,617 held-out rows',
    what:
        "33M parameters: BAAI's English text embedding model, a BERT encoder "
        'with 384-wide vectors. litetune fine-tunes it on a decision for the '
        "centroid decider of flutter_edge_ai's EmbeddingModel.createDecider, "
        'then exports the fine-tuned checkpoint itself, as a .litertlm that '
        "LiteRT-LM's EmbeddingEngine loads or as one ONNX graph that gives the "
        'normalised sentence embedding, each in fp32, fp16, int8 and int4.',
    hubId: 'BAAI/bge-small-en-v1.5',
    revision: '5c38ec7c',
    anchor: _bgeSection,
    runtimes: [
      (target: RunTarget.cpu, anchor: _bgeSection),
      (target: RunTarget.macGpu, anchor: _bgeSection),
      (target: RunTarget.onnxCpu, anchor: _bgeSection),
      (target: RunTarget.onnxMacGpu, anchor: _bgeSection),
    ],
  );

  static const _section =
      'embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file';

  static const _bgeSection =
      'bge-small-en-v15-a-decider-fine-tuned-and-exported';

  static const _picturesSection = 'embeddinggemma-2-on-images-beans';

  static const _windowsAndLinuxGpu = 'the-gpu-on-windows-and-linux';

  /// The cards, in order.
  static const measured = <MeasuredRun>[embeddingGemma2, bgeSmallEnV15];

  @override
  Component build(BuildContext context) {
    return MeasuredCards(
      page: '/models/embeddings',
      label: 'Embedding models measured end to end so far',
      runs: measured,
    );
  }
}
