"""Every link between the repository's markdown files resolves, anchor included.

README.md is short and points into docs/*.md; MEASUREMENTS.md and the docs
point at each other by section. GitHub turns a heading into an anchor by its own
rule and cannot redirect one, so a renamed heading or a moved section breaks a
link silently there. This reads the files the way GitHub slugs them and fails on
a link to a file that does not exist or an anchor that no heading in it makes.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "README.md", ROOT / "MEASUREMENTS.md", ROOT / "CHANGELOG.md"] + sorted(
    (ROOT / "docs").glob("*.md")
)
_HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$")
_LINK = re.compile(r"\]\(([^)\s]+)\)|^\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
_BLOB = "https://github.com/DenisovAV/litetune/blob/main/"
# A docs page on the site: `docs/<name>.md` rendered, its headings given GitHub's ids
# (website/lib/repo_markdown.dart, `githubSlug`).
_SITE_DOCS = re.compile(r"https://litetune\.dev/docs/([a-z0-9-]+)(#.*)?$")


def _slugs(text: str) -> set[str]:
    """GitHub's anchors for the headings of `text`: lower case, punctuation but
    `-` and `_` dropped, spaces to hyphens, a repeat given the next free `-1`, `-2`...
    Lines inside fenced code blocks are not headings."""
    out: set[str] = set()
    occurrences: dict[str, int] = {}
    fenced = False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
            continue
        match = None if fenced else _HEADING.match(line)
        if match is None:
            continue
        slug = re.sub(r"[^\w\- ]", "", match.group(2).strip().lower()).replace(" ", "-")
        anchor = slug
        while anchor in out:
            occurrences[slug] = occurrences.get(slug, 0) + 1
            anchor = f"{slug}-{occurrences[slug]}"
        out.add(anchor)
    return out


def test_slugs_follow_githubs_rule() -> None:
    text = (
        "# A `.litertlm` bundle: `convert litertlm`\n"
        "```\n# not a heading\n```\n"
        "## Pictures\n## Pictures-1\n## Pictures\n"
    )
    assert _slugs(text) == {
        "a-litertlm-bundle-convert-litertlm",
        "pictures",
        "pictures-1",
        "pictures-2",
    }


def test_every_link_between_the_markdown_files_resolves() -> None:
    broken = []
    for source in FILES:
        for match in _LINK.finditer(source.read_text(encoding="utf-8")):
            # An inline link, or a reference definition `[label]: url`.
            url = match.group(1) or match.group(2)
            site = _SITE_DOCS.match(url)
            if site:
                # The README's links to the docs: the site's page, whose source is a file here.
                url = os.path.relpath(ROOT / "docs" / f"{site.group(1)}.md", source.parent) + (
                    site.group(2) or ""
                )
            elif url.startswith(_BLOB):
                # The README's links: absolute, because PyPI renders it and cannot
                # resolve a relative one. They name files in this repository.
                url = os.path.relpath(ROOT / url[len(_BLOB) :], source.parent)
            elif re.match(r"[a-z]+:", url):
                continue
            path, _, fragment = url.partition("#")
            target = (source.parent / path).resolve() if path else source
            if not target.exists():
                broken.append(f"{source.relative_to(ROOT)}: {url} (no such file)")
            elif fragment and target.suffix == ".md":
                if fragment not in _slugs(target.read_text(encoding="utf-8")):
                    broken.append(f"{source.relative_to(ROOT)}: {url} (no such heading)")
    assert not broken, "\n".join(broken)


def _matrix(text: str) -> list[str]:
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("| model |"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return lines[start:end]


def test_the_readme_matrix_is_the_models_page_matrix() -> None:
    """The language-model matrix is printed twice, in the README and on the models
    page, with the same reference labels; each file defines them for itself."""
    readme = _matrix((ROOT / "README.md").read_text(encoding="utf-8"))
    page = _matrix((ROOT / "docs" / "models.md").read_text(encoding="utf-8"))
    assert readme == page


def test_every_reference_label_is_defined() -> None:
    """A `[text][label]` with no `[label]: url` renders as literal brackets."""
    missing = []
    for source in FILES:
        text = source.read_text(encoding="utf-8")
        # Code is not markdown: drop fenced blocks and inline code spans.
        text = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
        text = re.sub(r"`[^`\n]*`", "", text)
        defined = {m.group(1).lower() for m in re.finditer(r"^\[([^\]]+)\]:", text, re.M)}
        for m in re.finditer(r"\]\[([^\]]+)\]", text):
            if m.group(1).lower() not in defined:
                missing.append(f"{source.relative_to(ROOT)}: [{m.group(1)}]")
    assert not missing, "\n".join(missing)


def test_the_readme_links_the_sites_docs_pages() -> None:
    """Every file in docs/ is a page on litetune.dev (website/lib/docs/docs_index.dart), and
    the README links that page, absolute because PyPI renders the README too, rather than
    GitHub's copy of the file."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    on_github = re.findall(re.escape(_BLOB) + r"docs/[^/)\s#]+\.md\S*", readme)
    assert not on_github, on_github
    assert "https://litetune.dev/docs/models" in readme
