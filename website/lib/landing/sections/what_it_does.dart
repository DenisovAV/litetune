import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../../theme/brand.dart';

/// The five commands, in the order they are run.
///
/// They are listed rather than shown as a terminal transcript: a transcript
/// implies a copy-pasteable happy path, and each of these takes flags that
/// depend on the model and the task. The README and the docs pages are where
/// the full invocations belong; `QuickStart` below quotes the README's four,
/// flags and all.
class WhatItDoes extends StatelessComponent {
  const WhatItDoes({super.key});

  static const prepareDescription =
      'validates your data and makes a reproducible train/held-out split';

  /// `convert` takes its format as a subcommand and refuses to run without
  /// one (`cli.CONVERT_FORMAT_REQUIRED`), so the gloss names both.
  static const convertDescription =
      'convert litertlm turns the result into a file LiteRT-LM loads, '
      'convert onnx into folders ONNX Runtime GenAI loads, one per execution '
      'provider; a Whisper into a .litertlm, a bare .tflite or ONNX folders, '
      'a robot policy into LiteRT or ONNX files';

  static const verifyDescription =
      'compares that file or folder with the model it came from';

  /// The five stages and what each does, in order. `/llms.txt` lists the
  /// same pairs.
  static const steps = [
    ('prepare', prepareDescription),
    ('tune', 'fine-tunes it, with the settings the export step will need'),
    ('convert', convertDescription),
    ('verify', verifyDescription),
    ('bundle', 'packages it together with what the comparison found'),
  ];

  static const heading = 'Fine-tune, convert, verify: what litetune does';

  @override
  Component build(BuildContext context) {
    return section(classes: 'row', [
      h2(classes: 'label', [Component.text(heading)]),
      div(classes: 'defs', [
        for (final (command, gloss) in steps) _step(command, gloss),
      ]),
    ]);
  }

  static Component _step(String command, String gloss) => div(classes: 'def', [
    div(classes: 'def-term def-command', [Component.text(command)]),
    div(classes: 'def-value def-gloss', [Component.text(gloss)]),
  ]);

  @css
  static List<StyleRule> get styles => [
    // The command name is the emphasised half here, inverting the formats
    // table where the term is the quiet one — these are things you type.
    css(
      '.def-command',
    ).styles(fontFamily: Brand.fontMono, color: Brand.ink, fontSize: 1.rem),
    css('.def-gloss').styles(color: Brand.muted),
  ];
}
