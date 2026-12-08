import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../seo.dart' show kRepositoryUrl;

/// What a model can be tuned for, and from what rows: the task and input axes
/// of the README, beside `Formats` (what ships) and `WhereToRun` (where it
/// runs).
///
/// Each row names only what 0.11.0 does and links the README section that
/// says how: *What the model does* (tool calling, decisions, EmbeddingGemma 2's
/// decider) and *What you start from: models and inputs* (pictures for Gemma 4
/// E2B and EmbeddingGemma 2, 16 kHz WAV clips for Gemma 4 E2B). No scores, as
/// on every card: those are on /measurements. `test/tasks_test.dart` checks
/// both anchors against README.md's headings.
class Tasks extends StatelessComponent {
  const Tasks({super.key});

  static const heading = 'What you can tune it for: tasks and inputs';

  static const tasks =
      'any prompt → completion; tool calling through the runtime; decisions, '
      'one of a fixed list of options, on a language model (abstention '
      'included) or on EmbeddingGemma 2';

  static const inputs =
      'text; pictures, for Gemma 4 E2B and EmbeddingGemma 2; 16 kHz WAV audio '
      'clips, for Gemma 4 E2B';

  static const tasksAnchor = 'what-the-model-does';
  static const inputsAnchor = 'what-you-start-from-models-and-inputs';

  static String readmeLink(String anchor) => '$kRepositoryUrl#$anchor';

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text(heading)]),
      div(classes: 'defs', [
        _row('Task', tasks, tasksAnchor, 'tasks in the README'),
        _row('Input', inputs, inputsAnchor, 'inputs in the README'),
      ]),
    ]);
  }

  /// The `.defs`/`.def*`/`.qualifier` rules are `Formats`'s `@css`, which the
  /// static build collects for every page; `test/tasks_test.dart` checks they
  /// are still defined there.
  static Component _row(
    String term,
    String text,
    String anchor,
    String linkText,
  ) => div(classes: 'def', [
    div(classes: 'def-term', [Component.text(term)]),
    div(classes: 'def-value', [
      Component.text(text),
      span(classes: 'qualifier', [
        Component.text(' — '),
        a(
          href: readmeLink(anchor),
          attributes: const {'target': '_blank', 'rel': 'noopener'},
          [Component.text(linkText)],
        ),
      ]),
    ]),
  ]);
}
