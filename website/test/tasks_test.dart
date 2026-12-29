// The landing page's tasks-and-inputs rows: what litetune tunes for, linked to
// the docs pages that say how. Each link must be a docs page, and the file
// behind it must still be about what the row says.
import 'dart:io';

import 'package:litetune_website/docs/docs_index.dart';
import 'package:litetune_website/landing/sections/tasks.dart';
import 'package:litetune_website/project.dart';
import 'package:test/test.dart';

/// The headings of [markdown], outside fenced blocks.
List<String> _headings(String markdown) {
  final heading = RegExp(r'^#{1,6} ');
  final out = <String>[];
  var fenced = false;
  for (final line in markdown.split('\n')) {
    if (line.startsWith('```')) {
      fenced = !fenced;
    } else if (!fenced && heading.hasMatch(line)) {
      out.add(line.replaceFirst(heading, '').trim());
    }
  }
  return out;
}

void main() {
  test('links docs pages the site renders', () {
    final paths = [for (final entry in kDocs) entry.path];
    expect(paths, contains(Tasks.tasksPath));
    expect(paths, contains(Tasks.inputsPath));
  });

  test('the tasks page is about tasks, the models page about inputs', () {
    final tasks = _headings(docsMarkdown['tasks']!);
    expect(tasks.first, 'What the model does');
    // The tasks the row names, each a section of the file.
    expect(tasks, contains('Text in, text out'));
    expect(tasks, contains('Robot actions: a VLA policy'));
    expect(tasks, contains('Speech to text: a Whisper'));
    expect(tasks, contains('Tool calling through the runtime'));
    expect(tasks, contains('Structured output: JSON by a schema'));
    expect(
      tasks.any((h) => h.startsWith('Decisions on an embedding model')),
      isTrue,
    );
    expect(
      tasks.any((h) => h.startsWith('Decisions: a model that chooses')),
      isTrue,
    );
    final models = _headings(docsMarkdown['models']!);
    expect(models.first, 'What you start from: models and inputs');
    expect(
      models,
      containsAll([
        'Pictures',
        'Audio clips',
        'Robot policies: SmolVLA',
        'Robot policies: GR00T N1.7',
        'Speech to text: Whisper',
      ]),
    );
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
    // A version inside a model's name (`LFM2.5`, `π0.5`, `Nemotron 3.5`) is a
    // name, not a score.
    final name = RegExp(r'\p{L}+\d+\.\d+|Nemotron \d+\.\d+', unicode: true);
    for (final text in [Tasks.heading, Tasks.tasks, Tasks.inputs]) {
      expect(
        text.replaceAll(name, ''),
        isNot(matches(RegExp(r'\d\.\d|%'))),
        reason: text,
      );
    }
  });
}
