// Prints, as JSON, what each model page's share image says and where it goes:
// the input of `tool/og_models.py`. Run from `website/`:
//
//     dart run tool/og_specs.dart > "$TMPDIR/og-specs.json"
import 'dart:convert';

import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/theme/brand.dart';

void main() {
  print(
    const JsonEncoder.withIndent('  ').convert([
      for (final entry in kModelPages)
        {
          'path': entry.ogImagePath,
          'lines': entry.ogLines,
          'hue': Brand.familyColors[ModelFamily.of(entry.run).name],
        },
    ]),
  );
}
