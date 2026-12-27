// A share image per model page: drawn by tool/og_models.py from the data the
// page renders, named by a hash of that data, 1200x630.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/measured_cards.dart';
import 'package:litetune_website/models/model_intros.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/seo.dart';
import 'package:test/test.dart';

import 'icons_test.dart' show pngSize;

void main() {
  setUpAll(Jaspr.initializeApp);

  test('each page\'s image is on disk at 1200x630, and no other is', () {
    final named = {for (final e in kModelPages) 'web${e.ogImagePath}'};
    for (final path in named) {
      expect(
        File(path).existsSync(),
        isTrue,
        reason: '$path is missing: run tool/og_models.py',
      );
      expect(pngSize(File(path)), (kOgImageWidth, kOgImageHeight));
    }
    final onDisk = {
      for (final f in Directory('web/images/og').listSync())
        if (f is File) f.path,
    };
    expect(
      onDisk,
      named,
      reason: 'an image no page names, or a page with none',
    );
  });

  test('says the name, only the formats the model takes, and the headline', () {
    for (final entry in kModelPages) {
      final [name, formats, headline, family, note] = entry.ogLines;
      expect(name, entry.run.name);
      expect(
        formats,
        '→ ${[for (final f in entry.run.formats) f.label].join(' / ')}',
      );
      expect(
        formats,
        entry.tab.name == 'robots' || entry.tab.name == 'speech'
            ? '→ LiteRT / ONNX'
            : startsWith('→ LiteRT-LM'),
      );
      expect(headline, introOf(entry.run).headline);
      expect(family, ModelFamily.of(entry.run).label);
      expect(note, startsWith('conversion cost against the float'));
    }
  });

  test('the drawing hash is the drawing\'s: update kOgDrawingSource', () {
    final bytes = [
      for (final path in ogDrawingFiles) ...File(path).readAsBytesSync(),
    ];
    expect(
      kOgDrawingSource,
      fnv1a(bytes),
      reason:
          'tool/og_models.py, og_fonts.py or a font changed: set '
          'kOgDrawingSource to the new hash and redraw the images',
    );
    // Every face og_fonts.py names is one of the hashed files.
    final fonts = File('tool/og_fonts.py').readAsStringSync();
    for (final m in RegExp(r'FONTS / "([^"]+)"').allMatches(fonts)) {
      expect(ogDrawingFiles, contains('tool/fonts/${m.group(1)}'));
    }
    expect(File('tool/fonts/OFL.txt').readAsStringSync(), contains('IBM'));
  });

  test('a changed figure names a new file', () {
    final paths = [for (final e in kModelPages) e.ogImagePath];
    expect(paths.toSet(), hasLength(paths.length));
    for (final p in paths) {
      expect(p, matches(RegExp(r'^/images/og/[a-z0-9-]+-[0-9a-f]{8}\.png$')));
    }
  });

  test('each head names its own image and alt text', () async {
    final alts = <String>{};
    for (final entry in kModelPages) {
      final response = await renderComponent(
        Component.fragment(
          seoHead(
            title: 't',
            description: 'd',
            path: entry.path,
            image: entry.ogImagePath,
            imageAlt: entry.ogImageAlt,
          ),
        ),
        standalone: true,
      );
      final html = utf8.decode(response.body);
      final escaped = const HtmlEscape(HtmlEscapeMode.attribute);
      for (final tag in ['property="og:image"', 'name="twitter:image"']) {
        expect(
          html,
          contains('$tag content="$kSiteOrigin${entry.ogImagePath}"'),
        );
      }
      for (final tag in [
        'property="og:image:alt"',
        'name="twitter:image:alt"',
      ]) {
        expect(
          html,
          contains('$tag content="${escaped.convert(entry.ogImageAlt)}"'),
        );
      }
      expect(alts.add(entry.ogImageAlt), isTrue, reason: entry.ogImageAlt);
    }
  });
}
