#!/usr/bin/env bash
# Refuse a build that would publish an empty page over a working site.
#
# `jaspr build` exits zero on a render that produced nothing, and Firebase
# Hosting will happily serve the result. This has a known trigger: a reused
# incremental cache snapshots the page before the route table registers, which
# is why both `deploy.sh` and the CI build clear `build/jaspr` and
# `.dart_tool/build` first. This script is the check that runs after, in case
# something else produces the same shape.
#
#   ./check-build.sh [build-dir]      # default: build/jaspr
#
# One script rather than the same three lines in the workflow and in
# deploy.sh: the marker below is the kind of thing that gets updated in one
# copy, and the copy that then never fails is the one guarding the deploy.
set -euo pipefail

BUILD_DIR="${1:-$(cd "$(dirname "$0")" && pwd)/build/jaspr}"

fail() { echo "check-build: $*" >&2; exit 1; }

[ -s "$BUILD_DIR/index.html" ] || fail "index.html is missing or empty"

# A marker from the page body, not just "litetune" anywhere in the file. The
# word appears 14 times in <head> alone -- title, canonical link, JSON-LD --
# so a `grep litetune` passes on a head-only render, which is precisely the
# build this script exists to reject. `pip install litetune` is in the hero
# (lib/landing/sections/hero.dart:45) and nowhere in the head.
#
# Scoped to the body rather than grepped over the whole file, because
# "somewhere in index.html" is what made the previous check useless. A
# document consisting only of `<head>pip install litetune</head>` passes a
# plain grep for the marker while having no body at all.
#
# This is a text range and not a parse, and the difference is worth naming
# rather than glossing: a `<body` occurring inside a script string or an
# attribute in the head would open the range early, and the marker after it
# would then pass. Neither can come out of jaspr, which emits one lowercase
# `<body` on the boundary line -- the character class is only so that a
# hand-written uppercase `<BODY>` is not rejected for nothing.
#
# What it proves is that the body is not empty, not that the page is whole:
# a render that produced the hero and stopped passes. That is the failure mode
# on record -- the route table not yet registered, so nothing renders -- and a
# check that tried to assert every section would go stale on the next edit.
#
# `grep -c`, not `grep -q`, in every pipeline here: `-q` exits at the first
# match, the `sed` feeding it is then writing into a closed pipe, and under
# `pipefail` its SIGPIPE fails the pipeline -- a false "no body" on a good build.
# Reproduced with a 1.4 MB page: five runs of `sed | grep -q` all returned
# status 141, `sed | grep -c` none. `-c` reads to the end.
sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$BUILD_DIR/index.html" \
  | grep -c "pip install litetune" >/dev/null \
  || fail "index.html rendered a head with no page body"

# The other files a deploy publishes. index.html references the first two from
# its head, and an index pointing at an asset the build did not write goes out
# as a page with no icon or no client bundle.
# The models pages: the nav, the footer and the landing teaser link to both.
for page in models models/embeddings models/robots; do
  sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$BUILD_DIR/$page/index.html" 2>/dev/null \
    | grep -c 'class="models-switch' >/dev/null \
    || fail "$page/index.html is missing or rendered no page body"
  # Every page has <base href="/">, so a bare href="#x" resolves to /#x and
  # leaves the page: the cards' fragments must name their page.
  if grep -o 'href="#[^"]*"' "$BUILD_DIR/$page/index.html" | grep -q .; then
    fail "$page/index.html links a bare #fragment, which <base href=\"/\"> sends to /"
  fi
done

# Each card's own page (lib/models/model_page.dart): every card on a tab
# links one, and it must exist with the section of MEASUREMENTS.md under its
# heading -- an interval (`±`) is the marker, since the page exists to show
# one. The tabs keep a panel per card at its old `#measured-<id>`, so the
# links shared before the pages existed still open something.
for page in models models/embeddings models/robots; do
  cards=$(grep -o 'class="measured-card-link" href="/models/[^"#]*"' "$BUILD_DIR/$page/index.html" \
    | sed 's/.*href="//; s/"$//' || true)
  [ -n "$cards" ] || fail "$page/index.html has no card linking a model page"
  panels=$(grep -o 'class="measured-modal" id="measured-[^"]*"' "$BUILD_DIR/$page/index.html" | grep -c . || true)
  [ "$panels" = "$(printf '%s\n' "$cards" | grep -c .)" ] \
    || fail "$page/index.html has $panels #measured- panels for $(printf '%s\n' "$cards" | grep -c .) cards"
  for href in $cards; do
    html="$BUILD_DIR$href/index.html"
    sed -n '/class="model-page-body"/,$p' "$html" 2>/dev/null | grep -c '±' >/dev/null \
      || fail "${href#/}/index.html is missing or rendered no measurements"
    if grep -q 'href="#' "$html"; then
      fail "${href#/}/index.html links a bare #fragment, which <base href=\"/\"> sends to /"
    fi
    # Its own share image (tool/og_models.py), which the head names and a
    # link preview fetches: nothing on the page shows it missing.
    image=$(grep -o 'property="og:image" content="https://litetune.dev/images/og/[^"]*"' "$html" \
      | sed 's|.*content="https://litetune.dev||; s/"$//' || true)
    [ -n "$image" ] && [ -s "$BUILD_DIR$image" ] \
      || fail "${href#/}/index.html names no share image of its own, or one the build lacks: ${image:-none}"
    twitter=$(grep -o 'name="twitter:image" content="https://litetune.dev/[^"]*"' "$html" \
      | sed 's|.*content="https://litetune.dev||; s/"$//' || true)
    [ -n "$twitter" ] && [ -s "$BUILD_DIR$twitter" ] \
      || fail "${href#/}/index.html names a twitter:image the build lacks: ${twitter:-none}"
  done
done

# The docs pages, one per file in docs/ (lib/docs/docs_index.dart, which
# project.dart holds to that directory): each must exist with its body, and
# /measurements beside them -- both render repository markdown, whose bare
# `#x` links lib/repo_markdown.dart rewrites to name their page. A docs file
# the build has no page for fails here, by its file name.
DOCS_DIR="$(cd "$(dirname "$0")/.." && pwd)/docs"
# The marker is a paragraph between the body's wrapper and the pager after
# it: the wrapper and the pager are the component's own and render with an
# empty file too, a `<p>` there only comes out of the markdown.
for md in "$DOCS_DIR"/*.md; do
  page="docs/$(basename "$md" .md)"
  sed -n '/class="docs-body"/,/class="docs-pager"/p' "$BUILD_DIR/$page/index.html" 2>/dev/null \
    | grep -c '<p>' >/dev/null \
    || fail "$page/index.html is missing or rendered no markdown into its body"
  # A link the rewriter missed: a path relative to the file, `x.md` or
  # `../x.md`, which from /docs/<name> resolves to nothing on this site.
  if grep -Eq 'href="[^"/:#][^":]*\.md([#?][^"]*)?"' "$BUILD_DIR/$page/index.html"; then
    fail "$page/index.html links a .md file by a relative path"
  fi
done
# The quickstart, README.md's section rendered as the first docs page
# (lib/docs/docs_index.dart, Quickstart): no file in docs/ names it, so the
# loop above does not.
sed -n '/class="docs-body"/,/class="docs-pager"/p' "$BUILD_DIR/docs/quickstart/index.html" 2>/dev/null \
  | grep -c 'litetune prepare' >/dev/null \
  || fail "docs/quickstart/index.html is missing or rendered no README section"
# The overview at /docs (lib/docs/docs_overview.dart): it must list every
# docs page, since a file in docs/ is a page and the overview is where the
# nav's "Docs" goes, and send a reader to the quickstart first.
OVERVIEW="$BUILD_DIR/docs/index.html"
sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$OVERVIEW" 2>/dev/null \
  | grep -c 'class="docs-overview-list"' >/dev/null \
  || fail "docs/index.html is missing or rendered no overview"
grep -q 'href="/docs/quickstart"' "$OVERVIEW" \
  || fail "docs/index.html does not link the quickstart"
for md in "$DOCS_DIR"/*.md; do
  grep -q "href=\"/docs/$(basename "$md" .md)\"" "$OVERVIEW" \
    || fail "docs/index.html does not list docs/$(basename "$md")"
done
for html in "$OVERVIEW" "$BUILD_DIR"/docs/*/index.html "$BUILD_DIR/measurements/index.html"; do
  [ -s "$html" ] || fail "${html#"$BUILD_DIR"/} is missing or empty"
  # One grep on the file, no pipe: see the `grep -c` note above.
  if grep -q 'href="#' "$html"; then
    fail "${html#"$BUILD_DIR"/} links a bare #fragment, which <base href=\"/\"> sends to /"
  fi
done

# Then the social card, which every page's head names, and the two text files
# for language models (lib/llms_txt.dart): nothing on a page shows any of the
# three missing.
for artefact in main.client.dart.js favicon.svg favicon-48x48.png apple-touch-icon.png icon-192.png icon-512.png site.webmanifest images/og-image-2.png llms.txt llms-full.txt; do
  [ -s "$BUILD_DIR/$artefact" ] || fail "$artefact is missing or empty"
done

# The not-found page Firebase Hosting serves for an address the site does not
# have. Without it Hosting serves its stock page, which links nowhere here.
# Kept out of the index: it stands in for addresses that are not pages.
sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$BUILD_DIR/404.html" 2>/dev/null \
  | grep -c 'class="not-found"' >/dev/null \
  || fail "404.html is missing or rendered no page body"
grep -c '<meta name="robots" content="noindex"' "$BUILD_DIR/404.html" >/dev/null \
  || fail "404.html does not ask to stay out of the index"

# The IndexNow key (web/<key>.txt, holding its own name): Bing reads it back
# from the site before it accepts a submission signed with that key, so a
# build without it makes every submission fail.
keys=$(ls "$BUILD_DIR" | grep -E '^[0-9a-f]{32}\.txt$' | sed "s|^|${BUILD_DIR}/|" || true)
[ "$(printf '%s\n' "$keys" | grep -c .)" -eq 1 ] || fail "expected one IndexNow key file, found: ${keys:-none}"
[ "$(cat "$keys")" = "$(basename "$keys" .txt)" ] || fail "$keys does not hold its own name"

# The sitemap is the one output nothing on the page would reveal missing, and
# it is conditional: `build_command.dart:366` writes it only when
# --sitemap-domain was passed. Both callers pass it, so its absence means the
# build was made some other way and is not the one that should be deployed --
# but say that, because the cause is a missing flag and not a broken render.
[ -s "$BUILD_DIR/sitemap.xml" ] \
  || fail "sitemap.xml is missing or empty -- was this built without --sitemap-domain?"
# Every <lastmod> is the committer date of a commit (the last one to touch
# the page's sources, lib/project.dart), so each must be the date of some
# commit in this history. A page dated to the build time instead -- a route
# that lost its date, a renamed header -- matches none, and that is the thing
# the dates exist to stop: every deploy marking every page as changed. Compared
# as instants, since jaspr rewrites git's offset as UTC; and every <url> must
# carry one.
# A shallow clone dates every page to its boundary commit, which is in its own
# history and would pass: refuse it outright (site.yml checks out with
# fetch-depth: 0). Python reads the dates from git itself -- the whole history
# as one argument would outgrow the kernel's per-argument limit.
[ "$(git -C "$(dirname "$0")" rev-parse --is-shallow-repository)" = false ] \
  || fail "the repository is a shallow clone: the sitemap's lastmod dates need the full history"
python3 - "$BUILD_DIR/sitemap.xml" "$(dirname "$0")" <<'PY' \
  || fail "sitemap.xml has a page whose lastmod is no commit's date (the build time?) or no lastmod at all"
import datetime, re, subprocess, sys
parse = lambda s: datetime.datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
sitemap = open(sys.argv[1]).read()
log = subprocess.run(["git", "-C", sys.argv[2], "log", "--format=%cI"],
                     check=True, capture_output=True, text=True).stdout
commits = {parse(line) for line in log.splitlines() if line.strip()}
urls = re.findall(r"<url>.*?</url>", sitemap, re.S)
dates = [re.search(r"<lastmod>([^<]+)</lastmod>", u) for u in urls]
ok = urls and all(d and parse(d.group(1)) in commits for d in dates)
sys.exit(0 if ok else 1)
PY

# Pages only: the not-found page and the two text files keep themselves out.
if grep -E -c '<loc>[^<]*(404\.html|\.txt)</loc>' "$BUILD_DIR/sitemap.xml" >/dev/null; then
  fail "sitemap.xml lists the not-found page or a text file"
fi

# The second page, and the one fact both pages state. The version is read from
# the package the way `lib/project.dart` reads it -- the whole
# `__version__ = "..."` line, since the module docstring above it holds quoted
# text of its own -- and must appear in the nav bar and as a release heading in
# the changelog.
#
# The heading is the check that has a cause behind it: the nav's version links
# to `/changelog#v<version>`, so a version bumped without a changelog entry
# builds cleanly and ships a link to nothing. That is also the release that
# most needs its entry, because a release that makes an earlier result wrong
# says so there.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ "$(grep -c '^__version__ = ' "$REPO_ROOT/src/litetune/_version.py" || true)" = 1 ] \
  || fail "$REPO_ROOT/src/litetune/_version.py does not have exactly one __version__ line"
VERSION="$(sed -n 's/^__version__ = "\([^"]*\)"$/\1/p' "$REPO_ROOT/src/litetune/_version.py")"
[ -n "$VERSION" ] || fail "cannot read __version__ from $REPO_ROOT/src/litetune/_version.py"

CHANGELOG_HTML="$BUILD_DIR/changelog/index.html"
[ -s "$CHANGELOG_HTML" ] || fail "changelog/index.html is missing or empty"
sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$CHANGELOG_HTML" | grep -c 'class="changelog-body"' >/dev/null \
  || fail "changelog/index.html rendered a head with no page body"
# The newest release heading in the rendered changelog body, id and text both:
# the page renders the id from the text, so a match on both is a heading this
# page produced, not the same characters somewhere else in the file. The newest
# rather than any, as `tests/test_changelog.py` requires -- an entry for the
# new version written under the old heading would otherwise pass.
NEWEST="$(sed -n '/class="changelog-body"/,$p' "$CHANGELOG_HTML" | grep -o '<h2 id="v[^"]*">[^<]*' | awk 'NR == 1' || true)"
case "$NEWEST" in
  "<h2 id=\"v$VERSION\">$VERSION"*) ;;
  *) fail "CHANGELOG.md does not open with an entry for $VERSION, and the nav links to one (newest: ${NEWEST:-none})" ;;
esac
sed -n '/<[Bb][Oo][Dd][Yy]/,$p' "$BUILD_DIR/index.html" | grep -cF ">v$VERSION<" >/dev/null \
  || fail "index.html does not show version $VERSION"

echo "check-build: $BUILD_DIR looks like a full render of $VERSION"
