/// The pages under `/docs`, one per file in the repository's `docs/`, in the
/// order README.md's *Docs* list gives them.
///
/// Names only. A page's title is its file's `# ` heading, read at build time
/// (`lib/project.dart`, `docsTitles`), so a retitled file retitles its page,
/// its nav entry and its line in `/llms.txt` with no second copy here.
/// `project.dart` refuses to build when `docs/` holds a file this list does
/// not name, or this list names a file `docs/` does not hold.
library;

/// One file in `docs/` and the page it becomes.
class DocsEntry {
  const DocsEntry(this.name);

  /// The file's name without `.md`, and the last segment of the page's path.
  final String name;

  /// Where the page is: `/docs/<name>`.
  String get path => '/docs/$name';

  /// Where the file is, relative to the repository root.
  String get source => 'docs/$name.md';
}

/// Every docs page, in reading order.
const List<DocsEntry> kDocs = [
  DocsEntry('data'),
  DocsEntry('models'),
  DocsEntry('tasks'),
  DocsEntry('formats'),
  DocsEntry('apps'),
  DocsEntry('verify'),
  DocsEntry('limitations'),
  DocsEntry('reference'),
];

/// The docs page for [name], or null when `docs/` has no such file.
DocsEntry? docsEntryNamed(String name) {
  for (final entry in kDocs) {
    if (entry.name == name) return entry;
  }
  return null;
}
