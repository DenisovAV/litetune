// The landing page's tasks-and-inputs rows: what 0.11.0 tunes for, linked to
// the README sections that say how. The links go to GitHub's rendering of
// README.md, so each anchor must be the slug of one of its headings.
import 'dart:io';

import 'package:litetune_website/landing/sections/tasks.dart';
import 'package:test/test.dart';

/// GitHub's slug for a heading: lower case, punctuation other than `-` and
/// `_` dropped, spaces to hyphens.
String _slug(String heading) => heading
    .trim()
    .toLowerCase()
    .replaceAll(RegExp(r'[^\w\- ]'), '')
    .replaceAll(' ', '-');

void main() {
  final readme = File(
    '${Directory.current.parent.path}/README.md',
  ).readAsStringSync();
  final slugs = {
    for (final m in RegExp(
      r'^#{1,6} (.+)$',
      multiLine: true,
    ).allMatches(readme))
      _slug(m.group(1)!),
  };

  test('links README sections that exist', () {
    for (final anchor in [Tasks.tasksAnchor, Tasks.inputsAnchor]) {
      expect(slugs, contains(anchor));
    }
  });

  test('the classes its rows use are styled', () {
    // `Formats`'s @css holds the rules; the static build collects it for every
    // page, so the rows are styled wherever `Tasks` renders.
    final source = File('lib/landing/sections/formats.dart').readAsStringSync();
    for (final cls in [
      '.defs',
      '.def',
      '.def-term',
      '.def-value',
      '.qualifier',
    ]) {
      expect(
        source,
        matches(RegExp("css\\(\\s*'${RegExp.escape(cls)}'")),
        reason: cls,
      );
    }
  });

  test('carries no score', () {
    for (final text in [Tasks.heading, Tasks.tasks, Tasks.inputs]) {
      expect(text, isNot(matches(RegExp(r'\d\.\d|%'))), reason: text);
    }
  });
}
