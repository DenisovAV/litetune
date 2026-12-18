// The site's icons: the PNGs `tool/icons.py` draws from favicon.svg, the
// manifest that lists them, and the links every page's head carries.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:jaspr/server.dart';
import 'package:litetune_website/seo.dart';
import 'package:litetune_website/theme/brand.dart';
import 'package:test/test.dart';

/// A PNG's width and height from its IHDR chunk, or null for another file.
(int, int)? pngSize(File file) {
  final bytes = file.readAsBytesSync();
  if (bytes.length < 24 ||
      !const [
        0x89,
        0x50,
        0x4E,
        0x47,
      ].indexed.every((e) => bytes[e.$1] == e.$2)) {
    return null;
  }
  final header = ByteData.sublistView(bytes, 16, 24);
  return (header.getUint32(0), header.getUint32(4));
}

void main() {
  setUpAll(Jaspr.initializeApp);

  test('the PNG icons are on disk at the sizes their links name', () {
    for (final link in kIconLinks) {
      final file = File('web${link['href']}');
      expect(file.existsSync(), isTrue, reason: file.path);
      if (link['type'] != 'image/png' && link['rel'] != 'apple-touch-icon') {
        continue;
      }
      final [w, h] = link['sizes']!.split('x').map(int.parse).toList();
      expect(pngSize(file), (w, h), reason: file.path);
    }
    expect(pngSize(File('web/apple-touch-icon.png')), (180, 180));
    expect(pngSize(File('web/favicon-48x48.png')), (48, 48));
    expect(pngSize(File('web/icon-192.png')), (192, 192));
    expect(pngSize(File('web/icon-512.png')), (512, 512));
  });

  test('the manifest names the site, its icons and its colours', () {
    final manifest =
        jsonDecode(File('web/site.webmanifest').readAsStringSync()) as Map;
    expect(manifest['name'], 'litetune');
    expect(manifest['short_name'], 'litetune');
    expect([
      for (final icon in manifest['icons'] as List) (icon as Map)['sizes'],
    ], containsAll(['192x192', '512x512']));
    for (final icon in manifest['icons'] as List) {
      final src = (icon as Map)['src'] as String;
      expect(File('web$src').existsSync(), isTrue, reason: src);
      if (icon['type'] == 'image/png') {
        final [w, h] = (icon['sizes'] as String)
            .split('x')
            .map(int.parse)
            .toList();
        expect(pngSize(File('web$src')), (w, h), reason: src);
      }
    }
    // Brand's dark background, which `theme-color` in every head also is.
    expect(Brand.darkBackgroundHex, '#0B0B0A');
    expect(manifest['theme_color'], Brand.darkBackgroundHex);
    expect(manifest['background_color'], Brand.darkBackgroundHex);
  });

  test('every page head links them', () async {
    final response = await renderComponent(
      Component.fragment(seoHead(title: 't', description: 'd')),
      standalone: true,
    );
    final html = utf8.decode(response.body);
    for (final href in [
      '/favicon.svg',
      '/favicon-48x48.png',
      '/apple-touch-icon.png',
      '/site.webmanifest',
    ]) {
      expect(html, contains('href="$href"'));
    }
    expect(html, contains('rel="apple-touch-icon"'));
    expect(html, contains('rel="manifest"'));
  });

  test('firebase.json caches the fixed-name icons for a day, not a year', () {
    final hosting =
        (jsonDecode(File('firebase.json').readAsStringSync()) as Map)['hosting']
            as Map;
    final rules = (hosting['headers'] as List).cast<Map>();
    final immutable = rules.indexWhere(
      (r) => (r['source'] as String).startsWith('**/*.@(css'),
    );
    final icons = rules.indexWhere(
      (r) => (r['source'] as String).contains('apple-touch-icon.png'),
    );
    expect(icons, greaterThan(immutable));
    expect((rules[icons]['headers'] as List).single, {
      'key': 'Cache-Control',
      'value': 'public, max-age=86400',
    });
  });
}
