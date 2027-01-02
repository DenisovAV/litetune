// Renders model pages for `run_tabs_browser_test.dart`, which runs in Chrome,
// and hands it the script under test.
import 'dart:convert';
import 'dart:io';

import 'package:jaspr/server.dart';
import 'package:litetune_website/models/model_page.dart';
import 'package:litetune_website/project.dart';
import 'package:litetune_website/seo.dart';
import 'package:stream_channel/stream_channel.dart';

/// Called by `spawnHybridUri`. The pages are rendered in a process of their
/// own: jaspr reads the running script's path, and a hybrid isolate has none.
Future<void> hybridMain(StreamChannel<Object?> channel, Object? slugs) async {
  final rendered = await Process.run(
    Platform.resolvedExecutable,
    ['run', 'test/run_tabs_pages.dart', ...(slugs! as List).cast<String>()],
    stdoutEncoding: utf8,
    stderrEncoding: utf8,
  );
  if (rendered.exitCode != 0) throw StateError('${rendered.stderr}');
  channel.sink.add({
    'script': File('web/run-tabs.js').readAsStringSync(),
    ...jsonDecode((rendered.stdout as String).split('\n@@').last) as Map,
  });
}

Future<void> main(List<String> slugs) async {
  Jaspr.initializeApp();
  final measurements = File('../MEASUREMENTS.md').readAsStringSync();
  final pages = {
    for (final entry in kModelPages)
      if (slugs.contains(entry.run.slug))
        entry.run.slug: utf8.decode(
          (await renderComponent(
            ModelPage(
              version: '0.0.0',
              entry: entry,
              heading: modelPageHeading(entry),
              measurements: measurements,
              readme: readmeMarkdown,
            ),
            standalone: true,
          )).body,
        ),
  };
  // Marked, as `dart run` may print lines of its own before it.
  stdout.add(utf8.encode('\n@@${jsonEncode(pages)}'));
}
