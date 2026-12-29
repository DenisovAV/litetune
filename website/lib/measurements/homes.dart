/// Where a heading of `MEASUREMENTS.md` is read on this site: the model page
/// or the docs page that shows its `##` section ([kSectionHomes]).
///
/// Every link the site writes into a heading of the file goes through here,
/// so it opens the section where it is now read rather than on
/// `/measurements`. That page still renders the whole file, every id in
/// place, for the links from outside the site (README.md, `llms.txt`,
/// published model cards); on the site only a docs link to the file as a
/// whole, with no heading named, still opens it.
library;

import '../docs/docs_index.dart';
import '../models/model_page.dart';
import '../project.dart' show measurementsMarkdown;
import '../repo_markdown.dart';
import 'section_homes.dart';

/// [MeasurementsHomes] for the repository's own `MEASUREMENTS.md`.
final MeasurementsHomes siteHomes = MeasurementsHomes.of(measurementsMarkdown);

/// Where a model page sends a link to a section it does not show, when that
/// is not the section's first model: by the page's slug, then the section's
/// id, the slug of the page that does show it.
///
/// Gemma 4 E4B's only measured rows are in the Bolt section, beside the
/// checkpoint NVIDIA post-trained from it. Its page names that section as
/// their source and opens it on Bolt E4B's page (owner, 2026-12-26).
const Map<String, Map<String, String>> kSourcePageOverrides = {
  'gemma-4-e4b': {
    'nvidia-nemotron-35-bolt-e2b-and-e4b': 'nemotron-3-5-bolt-e4b',
  },
};

/// The `##` section every heading of one `MEASUREMENTS.md` belongs to, and
/// the page that section is read on.
class MeasurementsHomes {
  MeasurementsHomes._(this.sectionOf, this.levels, this._titles);

  /// The homes of [markdown], parsed once per text.
  factory MeasurementsHomes.of(String markdown) =>
      _cache[markdown] ??= MeasurementsHomes._parse(markdown);

  static final Map<String, MeasurementsHomes> _cache = {};

  factory MeasurementsHomes._parse(String markdown) {
    final rendered = RepoMarkdown.render(
      markdown,
      source: 'MEASUREMENTS.md',
      page: '/measurements',
    );
    final sectionOf = <String, String>{kPreambleId: kPreambleId};
    final levels = <String, int>{kPreambleId: 1};
    final titles = <String, String>{kPreambleId: rendered.title};
    var current = kPreambleId;
    for (final match in RegExp(
      r'<h([2-6]) id="([^"]+)">(.*?)</h[2-6]>',
    ).allMatches(rendered.body)) {
      final level = int.parse(match.group(1)!);
      final id = match.group(2)!;
      titles[id] = match
          .group(3)!
          .replaceAll(RegExp('<[^>]+>'), '')
          .replaceAll('&amp;', '&')
          .replaceAll('&lt;', '<')
          .replaceAll('&gt;', '>')
          .replaceAll('&quot;', '"')
          .replaceAll('&#39;', "'");
      if (level == 2) current = id;
      sectionOf[id] = current;
      levels[id] = level;
    }
    return MeasurementsHomes._(sectionOf, levels, titles);
  }

  /// Every heading id of the file, the title's included, to the id of the
  /// `##` section it is in: its own for a `##`, [kPreambleId] for the title.
  final Map<String, String> sectionOf;

  /// Every heading id to its level in the file, the title 1.
  final Map<String, int> levels;

  final Map<String, String> _titles;

  /// The heading [id]'s text, as the page shows it.
  String titleOf(String id) {
    section(id);
    return _titles[id]!;
  }

  /// The `##` section [id] is in. Refused for an id the file has no heading
  /// for: a link to it would open nothing.
  String section(String id) {
    final section = sectionOf[id];
    if (section == null) {
      throw StateError('MEASUREMENTS.md has no heading with the id "$id"');
    }
    return section;
  }

  /// The path of the page [id] is read on: the docs page that shows its
  /// section, or else the first model page that does.
  String pageOf(String id) {
    final section = this.section(id);
    if (section == kPreambleId) return '/docs/$kPreambleDocs';
    final home = kSectionHomes[section];
    if (home == null) {
      throw StateError(
        'MEASUREMENTS.md section "$section" has no home in '
        'lib/measurements/section_homes.dart',
      );
    }
    if (home.docs != null) return docsEntryNamed(home.docs!)!.path;
    return modelPagePath(home.models.first);
  }

  /// Where a link to [id] goes from a page that does not show it: on a
  /// docs page, its id carries [kDocsIdPrefix].
  String href(String id) {
    final page = pageOf(id);
    return page.startsWith('/docs/') ? '$page#$kDocsIdPrefix$id' : '$page#$id';
  }

  /// Where a link to [id] goes from model [slug]'s page, or from its card's
  /// panel: that page itself where it shows the section, else the page an
  /// override names ([kSourcePageOverrides]), else [href].
  String hrefFrom(String slug, String id) {
    final section = this.section(id);
    if (kSectionHomes[section]?.models.contains(slug) ?? false) {
      return '${modelPagePath(slug)}#$id';
    }
    final other = kSourcePageOverrides[slug]?[section];
    if (other != null) return '${modelPagePath(other)}#$id';
    return href(id);
  }

  /// Where a link to [id] goes from docs page [name]: that page where it
  /// shows the section, else [href].
  String hrefFromDocs(String name, String id) {
    final section = this.section(id);
    final shown = section == kPreambleId
        ? name == kPreambleDocs
        : kSectionHomes[section]?.docs == name;
    return shown ? '/docs/$name#$kDocsIdPrefix$id' : href(id);
  }

  /// [link], an href as `repoHref` wrote it, with a link into
  /// `/measurements` sent through [resolve]; anything else as it is. A link
  /// to `/measurements` with no fragment, or to an id the file does not
  /// have, is left for the link checks to report.
  String relink(String link, String Function(String id) resolve) {
    const prefix = '/measurements#';
    if (!link.startsWith(prefix)) return link;
    // `repoHref` percent-encodes a fragment: π0.5's ids arrive as `%CF%80…`.
    final id = Uri.decodeComponent(link.substring(prefix.length));
    if (!sectionOf.containsKey(id)) return link;
    return resolve(id);
  }
}

/// The path of the model page whose card has [slug].
String modelPagePath(String slug) {
  for (final entry in kModelPages) {
    if (entry.run.slug == slug) return entry.path;
  }
  throw StateError('no model page has the slug "$slug"');
}
