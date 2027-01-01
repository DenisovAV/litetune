/// What the site says about the package, read from the repository at build time.
///
/// The site is pre-rendered: `jaspr build` runs the server entrypoint once, on
/// the machine doing the build, and writes HTML. So a version number or a
/// changelog written into a Dart constant would be a second copy of something
/// the package already states, and the copy that goes stale is the one visitors
/// read. These are the package's own files instead.
///
/// Server-only. `dart:io` is not available to the client build, which is why
/// the components that show these values take them as constructor arguments
/// rather than importing this file.
library;

import 'dart:io';

import 'docs/docs_index.dart';
import 'docs/docs_overview.dart';
import 'models/model_page.dart';
import 'repo_markdown.dart';

/// The repository root, found from the working directory `jaspr build` runs in.
///
/// Both callers -- `deploy.sh` and the CI build -- run it from `website/`, so
/// the root is one level up. Found by looking for the file rather than assumed,
/// so a build started somewhere else fails naming what it looked for instead of
/// rendering a page with no version on it.
Directory _repositoryRoot() {
  for (final candidate in [Directory.current.parent, Directory.current]) {
    if (File('${candidate.path}/src/litetune/_version.py').existsSync()) {
      return candidate;
    }
  }
  throw StateError(
    'cannot find src/litetune/_version.py from ${Directory.current.path}; '
    'the site is built from website/ inside the litetune repository',
  );
}

final Directory _root = _repositoryRoot();

/// `__version__` from `src/litetune/_version.py`, the number PyPI publishes.
///
/// Matched as a whole line, not as the first quoted string in the file: the
/// module docstring above the assignment contains quoted text of its own, and
/// `publish.yml` records a guard that once read a docstring as the version.
///
/// Exactly one such line, as `check-build.sh` and the deploy job require.
/// With two, this would render the first while Python imports the last, and
/// the page and the package would name different versions.
final String packageVersion = () {
  final source = File(
    '${_root.path}/src/litetune/_version.py',
  ).readAsStringSync();
  final matches = RegExp(
    r'^__version__ = "([^"]+)"$',
    multiLine: true,
  ).allMatches(source).toList();
  final assignments = RegExp(
    r'^__version__ = ',
    multiLine: true,
  ).allMatches(source).length;
  if (matches.length != 1 || assignments != 1) {
    throw StateError(
      'src/litetune/_version.py must have exactly one `__version__ = "..."` line; '
      'found $assignments assignment(s), ${matches.length} readable',
    );
  }
  return matches.single.group(1)!;
}();

/// `CHANGELOG.md` at the repository root, as written.
final String changelogMarkdown = File(
  '${_root.path}/CHANGELOG.md',
).readAsStringSync();

/// `MEASUREMENTS.md` at the repository root, as written.
///
/// Read here rather than copied into the site, so that the page and the
/// measured-run cards that link into it come out of one file: a section that
/// is renamed takes its own anchors with it.
final String measurementsMarkdown = File(
  '${_root.path}/MEASUREMENTS.md',
).readAsStringSync();

/// `README.md` at the repository root, as written. `/llms-full.txt` is this
/// file and [measurementsMarkdown], so the text an assistant reads there is
/// the text GitHub and PyPI show.
final String readmeMarkdown = File(
  '${_root.path}/README.md',
).readAsStringSync();

/// `docs/<name>.md` for every page in [kDocs], as written, keyed by name in
/// reading order.
///
/// `docs/` and [kDocs] must name the same files: a file added there with no
/// page here would be a page missing from the site, and one named here with no
/// file a route with nothing to render. Refused rather than skipped.
final Map<String, String> docsMarkdown = () {
  final onDisk = {
    for (final file in Directory('${_root.path}/docs').listSync())
      if (file is File && file.path.endsWith('.md'))
        file.uri.pathSegments.last.replaceAll(RegExp(r'\.md$'), ''),
  };
  final named = {for (final entry in kDocs) entry.name};
  if (onDisk.length != named.length || !onDisk.containsAll(named)) {
    throw StateError(
      'docs/ holds ${onDisk.toList()..sort()} but lib/docs/docs_index.dart '
      'names ${named.toList()..sort()}; add or remove the page there',
    );
  }
  return {
    for (final entry in kDocs)
      entry.name: File('${_root.path}/${entry.source}').readAsStringSync(),
  };
}();

/// Each docs page's title: its file's `# ` heading, as text. Refuses a file
/// that opens with none, since the page would have no `<h1>`.
final Map<String, String> docsTitles = {
  for (final MapEntry(key: name, value: markdown) in docsMarkdown.entries)
    name: () {
      final title = RepoMarkdown.render(
        markdown,
        source: 'docs/$name.md',
        page: '/docs/$name',
      ).title;
      if (title.isEmpty) {
        throw StateError('docs/$name.md does not open with a `# ` title');
      }
      return title;
    }(),
};

/// Each docs page's line from README.md's *Docs* list, by name: what `/docs`
/// says about it. Refuses a README that lists no line for a page.
final Map<String, String> docsSummaries = DocsOverview.summariesIn(
  readmeMarkdown,
);

/// What each page in `sitemap.xml` is rendered from, as paths relative to the
/// repository root: the page's own code, the markdown it renders if any, and
/// `seo.dart`, which holds every page's title and description. `/` also takes
/// `website/lib/models`, because its teaser counts the cards there; the docs
/// pages and `/measurements` take `website/lib/repo_markdown.dart`, which
/// renders both. A docs page does not take the other files in `docs/`, though
/// its nav shows their titles: a retitle would otherwise re-date all eight.
///
/// Left out on purpose, because they change every page at once and a crawler
/// shown every page as changed learns to ignore the date: the theme, and
/// `_version.py`, whose number the nav and the JSON-LD show and which changes
/// with every release, the only time the site deploys. The nav and the footer
/// live under `website/lib/landing`, so a change to them re-dates `/` alone.
final Map<String, List<String>> pageSources = {
  '/': ['website/lib/landing', 'website/lib/models', 'website/lib/seo.dart'],
  '/models': ['website/lib/models', 'website/lib/seo.dart'],
  '/models/embeddings': ['website/lib/models', 'website/lib/seo.dart'],
  '/models/robots': ['website/lib/models', 'website/lib/seo.dart'],
  '/models/speech': ['website/lib/models', 'website/lib/seo.dart'],
  // A model's page renders sections of MEASUREMENTS.md: the whole file dates
  // it, since which part of the file is a section is the file's to say, and
  // so does README.md, whose table its capability block reads.
  for (final entry in kModelPages)
    entry.path: [
      'MEASUREMENTS.md',
      'README.md',
      'website/lib/measurements',
      'website/lib/models',
      'website/lib/repo_markdown.dart',
      'website/lib/seo.dart',
    ],
  '/changelog': [
    'CHANGELOG.md',
    'website/lib/changelog',
    'website/lib/seo.dart',
  ],
  '/measurements': [
    'MEASUREMENTS.md',
    'website/lib/measurements',
    'website/lib/repo_markdown.dart',
    'website/lib/seo.dart',
  ],
  // The overview: its lines are README.md's and its titles the files' own,
  // and the list of titles is the page, so every docs file dates it. A docs
  // page, whose nav only repeats those titles, leaves the other files out.
  DocsOverview.path: [
    'README.md',
    for (final entry in kDocs) entry.source,
    'website/lib/docs',
    'website/lib/repo_markdown.dart',
    'website/lib/seo.dart',
  ],
  // README.md's quickstart section: the README dates it, as a docs file
  // dates its page.
  Quickstart.path: [
    Quickstart.source,
    'website/lib/docs',
    'website/lib/repo_markdown.dart',
    'website/lib/seo.dart',
  ],
  // A docs page ends with the sections of MEASUREMENTS.md on its topic, and
  // sends its links into the file to where each section is read.
  for (final entry in kDocs)
    entry.path: [
      entry.source,
      'MEASUREMENTS.md',
      'website/lib/docs',
      'website/lib/measurements',
      'website/lib/repo_markdown.dart',
      'website/lib/seo.dart',
    ],
};

/// The committer date of the newest commit that touched any of [paths], as
/// git prints it (ISO 8601 with an offset), or null when none of them has
/// been committed yet.
///
/// This is the page's `<lastmod>` in `sitemap.xml`. Without it jaspr writes
/// the time of the build on every page, so every deploy announced every page
/// as changed, and a crawler that sees that learns to ignore the field.
///
/// Fails rather than falling back to the build time when git cannot answer:
/// a sitemap that quietly reverts to the build time is the thing this
/// replaces. Both builds run from a full clone (`site.yml` checks out with
/// `fetch-depth: 0`, `deploy.sh` runs in the working tree); a shallow clone
/// would date every page to its one commit.
String? lastCommitDate(List<String> paths, {String? root}) {
  final result = Process.runSync('git', [
    'log',
    '-1',
    '--format=%cI',
    '--',
    ...paths,
  ], workingDirectory: root ?? _root.path);
  if (result.exitCode != 0) {
    throw StateError(
      'git log for $paths failed (${result.exitCode}): ${result.stderr}',
    );
  }
  final date = (result.stdout as String).trim();
  return date.isEmpty ? null : date;
}
