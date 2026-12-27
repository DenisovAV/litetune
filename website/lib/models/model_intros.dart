import 'intros/gemma.dart';
import 'intros/liquid_and_others.dart';
import 'intros/pictures_embeddings_robots.dart';
import 'intros/qwen.dart';
import 'intros/speech.dart';
import 'measured_cards.dart';

/// What a model page says before the verbatim section of `MEASUREMENTS.md`:
/// what the model is, then what litetune measured on it, as a table.
///
/// [about] is the model as its publisher describes it -- who made it, its
/// size and architecture, what it takes, its native context, languages where
/// the card states them -- and nothing litetune measured. Every
/// number and every name with a digit in it occurs in that checkpoint's
/// entry of `test/fixtures/model_cards/`, quotes read from its model card
/// and `config.json` at the card's revision (`test/model_intros_test.dart`).
/// No vendor benchmark scores. [licence] is the checkpoint's licence by the
/// name its owner gives it, and a link to its text.
///
/// [tasks] are what litetune fine-tuned it on and what converting it cost:
/// one sentence each on the task and the float model's score, then a row per
/// measured conversion. [headline] is one of those rows' cost, named by its
/// precision; the share image carries it.
typedef ModelIntro = ({
  String about,
  ({String name, String link}) licence,
  List<MeasuredTask> tasks,
  String headline,
});

/// One task a model was fine-tuned on, and what conversion cost on it.
///
/// [text] names the task and the float model's score, its numbers the
/// [sources]' own (heading ids of `MEASUREMENTS.md`). Each row has a source
/// of its own, and its cells are checked against that section alone.
typedef MeasuredTask = ({
  String text,
  List<String> sources,
  List<CostRow> rows,
});

/// One measured conversion: where it ran, what it was, the float model's
/// score it is measured against, what it cost against that score, and what
/// the cost means.
///
/// Rows of one task may come from separate fine-tunes on it, so each carries
/// its own [float]. [float] and [cost] are as their [source] prints them, the
/// cost's interval included where the source gives one; [verdict] must agree
/// with it (`test/model_intros_test.dart`).
typedef CostRow = ({
  String runtime,
  String precision,
  String float,
  String cost,
  CostVerdict verdict,
  String source,
});

/// What a cost means, in plain words.
enum CostVerdict {
  /// The converted model gave the float model's answer on every row.
  same('same answers as float'),

  /// The interval holds zero: no difference the sample resolves.
  noise('within noise'),

  /// Resolved, and the converted model scored lower.
  loss('measurable loss'),

  /// Resolved, and the converted model scored higher.
  gain('above float');

  const CostVerdict(this.label);

  /// The table's wording.
  final String label;
}

/// Each model page's intro, by the card's slug.
final Map<String, ModelIntro> kModelIntros = {
  ...kGemmaIntros,
  ...kQwenIntros,
  ...kLiquidAndOtherIntros,
  ...kPictureEmbeddingRobotIntros,
  ...kSpeechIntros,
};

/// The intro of [run]'s page. Refused when it has none, so a new card cannot
/// ship a page without one.
ModelIntro introOf(MeasuredRun run) =>
    kModelIntros[run.slug] ??
    (throw StateError('${run.slug} has no intro in model_intros.dart'));
