"""Which machines a stage environment's pins can be installed on, as PyPI lists them.

`StageEnv.provision` builds an environment with pip, from the interpreter
running litetune. Where a pin publishes no wheel that interpreter can install,
pip finds nothing to install, or falls back to a source build and fails minutes
later without naming the version -- so the environments are checked before pip
is asked, against the files each pin actually publishes.

**The facts are data, with their source.** Each `Release` below is what PyPI's
JSON API returned for one pinned release, read on 2026-10-12 or, for a release
added since, when it was added, which git records (the litert-lm 0.19.1 line from
the package-index records cached on 2026-11-08): its file names
(`urls[].filename`) copied verbatim, the URL they were read from, and the `==`
requirements its metadata names without a marker (`info.requires_dist`), which
pip can only satisfy with exactly that version. Nothing here is inferred from a
project's other releases: a wheel is in the list or it is not.

**A wheel is matched the way pip matches it.** Its file name's tags are read
with `packaging.utils.parse_wheel_filename` and compared with the
interpreter's compatible tags, `packaging.tags.sys_tags()` -- the same
`cpython_tags` and `compatible_tags` pip's own `get_supported` joins
(`pip/_internal/utils/compatibility_tags.py`, pip 26.2.1). So the minimum
macOS in `macosx_12_0_arm64`, the glibc in `manylinux_2_27_x86_64`, musl,
free-threaded builds and `abi3` all count, as they do for pip. Reducing a tag
to its architecture admitted macOS 11 and glibc 2.26, where pip has no wheel.

**Keyed by the pinned release, which is what makes a table tolerable.** #45 read
the converter's absence off pip's output rather than the platform, so that the
day `litert-converter` publishes a Windows wheel nothing would go on refusing.
A table keyed by project would. This one is keyed by the exact release an
environment pins: a wheel published under a later version changes nothing
until a pin moves to it, and moving a pin fails
`test_every_pin_has_its_wheels_on_record` until the new release is read in
here. What it cannot see is a file uploaded to a pinned release after it was
read here, and for that #45's reading of pip's output still stands behind it.

**What is not read, so that nothing is refused on a guess.** Requirements the
pins leave open or put behind a marker, which pip resolves itself and whose
failures reach the reader through pip's own output; and any index but PyPI.
This is PyPI's file list: `envs` refuses by it and says so, and
`LITETUNE_ALLOW_MISSING_WHEELS=1` is how someone installing from an index or a
wheelhouse that has the wheel turns the refusal into a note.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.tags import Tag, compatible_tags, cpython_tags, platform_tags, sys_tags
from packaging.utils import parse_wheel_filename


def canonical(name: str) -> str:
    """A distribution name in the one spelling that compares equal.

    `litert_converter`, `litert.converter` and `LiteRT-Converter` are the same
    project: PyPA's name specification normalises runs of `-`, `_` and `.` to a
    single `-` and lowercases. pip prints whichever spelling the requirement
    used, and a wheel's file name spells it with `_`, so a comparison against a
    literal has to normalise or it silently misses.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Host:
    """An interpreter as pip sees it: the tags of every wheel it would install."""

    python: tuple[int, int]
    # Most specific first, in pip's order: `platforms[0]` is what a refusal calls
    # this machine -- `win_amd64`, `macosx_15_0_arm64`, `manylinux_2_39_x86_64`.
    platforms: tuple[str, ...]
    tags: frozenset[Tag]

    @property
    def platform(self) -> str:
        return self.platforms[0]

    @classmethod
    def of(cls, platforms: Sequence[str], python: tuple[int, int]) -> Host:
        """A regular CPython build of `python` that accepts `platforms`: a machine nobody has here.

        The tags `get_supported` would compute for it -- `cpython_tags` with the
        build's own ABI, then `compatible_tags` -- which is how a POSIX runner
        asks what Windows, an older macOS or the next Python would be told.
        """
        interpreter = f"cp{python[0]}{python[1]}"
        tags = frozenset(cpython_tags(python, [interpreter], platforms)) | frozenset(
            compatible_tags(python, interpreter, platforms)
        )
        return cls(python, tuple(platforms), tags)


def current_host() -> Host:
    """The interpreter running this, which is the one a stage environment is built from."""
    return Host(
        (sys.version_info[0], sys.version_info[1]),
        tuple(platform_tags()),
        frozenset(sys_tags()),
    )


@dataclass(frozen=True)
class Release:
    """One pinned release, as PyPI's JSON API listed it."""

    requirement: str
    # Where the files below were read: `https://pypi.org/pypi/<name>/<version>/json`.
    source: str
    files: tuple[str, ...]
    # The `==` requirements without a marker in this release's own metadata.
    requires: tuple[str, ...] = ()
    # Why this release is meant to be built from its source distribution, for a
    # pin that publishes no wheel at all; empty for every other. This table reads
    # PyPI's file lists and calls a pin with no wheel for a host a gap; pip itself
    # would build an sdist unless told not to. A release with a reason here is not a
    # gap on the hosts `source_build_on` accepts, and is one everywhere else.
    source_build: str = ""
    # Whether `host` is one this release's source build is meant for.
    source_build_on: Callable[[Host], bool] | None = None

    def built_from_source_on(self, host: Host) -> bool:
        return bool(
            self.source_build and self.sdist and self.source_build_on and self.source_build_on(host)
        )

    @property
    def sdist(self) -> bool:
        """Whether a source distribution was published, which pip would try to build."""
        return any(not name.endswith(".whl") for name in self.files)

    def wheels(self) -> list[frozenset[Tag]]:
        """Each wheel's tags, as `parse_wheel_filename` reads its file name."""
        return [parse_wheel_filename(name)[3] for name in self.files if name.endswith(".whl")]

    def platforms(self) -> list[str]:
        """Every platform tag some wheel of this release names, sorted."""
        return sorted({tag.platform for tags in self.wheels() for tag in tags})

    def installs_on(self, host: Host) -> bool:
        return any(tags & host.tags for tags in self.wheels())

    def minors_on(self, host: Host) -> frozenset[int]:
        """The Python 3 minors a regular build on `host`'s platforms has a wheel for.

        Asked the way the match itself is: for each minor some wheel names, the
        tags `Host.of` gives that minor on these platforms.
        """
        named = {
            int(m.group(1))
            for tags in self.wheels()
            for tag in tags
            if (m := re.fullmatch(r"(?:cp|py)3(\d+)", tag.interpreter))
        }
        return frozenset(
            minor
            for minor in named
            if any(tags & Host.of(host.platforms, (3, minor)).tags for tags in self.wheels())
        )


@dataclass(frozen=True)
class Gap:
    """A pin with no wheel for a host: for its platform at all, or for its Python."""

    release: Release
    host: Host
    # The Python 3 minors `release` has wheels for on `host`'s platforms. Empty
    # when it has none there for any Python, which is a different sentence.
    minors: frozenset[int]
    # The pin that brought this one in, when it is not one of the environment's own.
    required_by: str | None = None

    @property
    def platform_missing(self) -> bool:
        return not self.minors

    def describe(self) -> str:
        """The gap as a clause naming the pin, what is missing, and where that was read."""
        name = self.release.requirement
        if self.required_by:
            name = f"{name} (required by {self.required_by})"
        if self.platform_missing:
            builds = (
                "only a source distribution, which pip would try to build"
                if self.release.sdist
                else "no source distribution either, so pip has nothing to install"
            )
            return (
                f"{name} publishes no wheel for {self.host.platform} and {builds} -- its wheels "
                f"are for {', '.join(self.release.platforms())} ({self.release.source})"
            )
        return (
            f"{name}, which publishes wheels for {self.host.platform} for {_span(self.minors)} "
            f"only ({self.release.source})"
        )


def _span(minors: frozenset[int]) -> str:
    ordered = sorted(minors)
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"python3.{ordered[0]} to python3.{ordered[-1]}"
    return ", ".join(f"python3.{m}" for m in ordered)


def marker_environment(host: Host | None = None) -> dict[str, str]:
    """What a requirement's marker is evaluated against, for `host` or this interpreter.

    `packaging.markers.default_environment()`, the values pip evaluates a
    marker with, with the Python version replaced by `host`'s when it asks
    about another one. Only the version follows a machine nobody has here: the
    pins' markers name nothing else.
    """
    environment = {key: str(value) for key, value in default_environment().items()}
    if host is not None and environment["python_version"] != f"{host.python[0]}.{host.python[1]}":
        environment["python_version"] = f"{host.python[0]}.{host.python[1]}"
        environment["python_full_version"] = f"{host.python[0]}.{host.python[1]}.0"
    return environment


def pin(requirement: str) -> tuple[str, str] | None:
    """`(name, version)` for a requirement that fixes one exact version, else None.

    Read as pip reads it (`packaging.requirements.Requirement`), so a marker is
    not part of the version and an `==` inside a marker is not a pin:
    `torch>=2.0; python_version == "3.12"` floats. A URL is not a version and
    answers None here; whether it counts as pinned is the caller's rule.
    """
    try:
        parsed = Requirement(requirement)
    except InvalidRequirement:
        return None
    specifiers = list(parsed.specifier)
    if parsed.url or len(specifiers) != 1:
        return None
    (only,) = specifiers
    if only.operator not in ("==", "===") or only.version.endswith(".*"):
        return None
    return parsed.name, only.version


def applies(requirement: str, environment: Mapping[str, str]) -> bool:
    """Whether pip would install `requirement` under `environment`: no marker, or a true one."""
    try:
        marker = Requirement(requirement).marker
    except InvalidRequirement:
        return True
    return marker is None or marker.evaluate(environment)


def without_marker(requirement: str) -> str:
    """The requirement without its marker, read as pip reads it.

    Unchanged when it has no marker -- so an identity over unmarked pins hashes
    the very strings it always did -- and when it is a direct URL, or not a
    requirement packaging can read: a `;` inside a URL's query is part of the
    URL, and splitting there made two different URLs one identity.
    """
    try:
        parsed = Requirement(requirement)
    except InvalidRequirement:
        return requirement
    if parsed.marker is None or parsed.url:
        return requirement
    parsed.marker = None
    return str(parsed)


def canonical_pin(requirement: str) -> str | None:
    """`name==version` in canonical spelling, the key of `PUBLISHED`, or None."""
    return _key(requirement)


def _key(requirement: str) -> str | None:
    """`name==version` in canonical spelling, or None for a requirement that is not one."""
    pinned = pin(requirement)
    if pinned is None:
        return None
    return f"{canonical(pinned[0])}=={pinned[1]}"


def named_minors(published: Mapping[str, Release] | None = None) -> list[int]:
    """Every CPython 3 minor some wheel on record is built for, in order."""
    table = PUBLISHED if published is None else published
    return sorted(
        {
            int(m.group(1))
            for release in table.values()
            for tags in release.wheels()
            for tag in tags
            if (m := re.fullmatch(r"cp3(\d+)", tag.interpreter))
        }
    )


def gaps(
    requirements: Iterable[str],
    host: Host,
    published: Mapping[str, Release] | None = None,
) -> list[Gap]:
    """Every pin that applies to `host` with no wheel `host` installs.

    Follows each release's own exact requirements, so a pin whose wheel exists
    but whose `==` dependency's does not is caught and named as that
    dependency. A requirement with no release on record is not judged at all:
    this says what PyPI's lists establish and nothing past them.
    """
    table = PUBLISHED if published is None else published
    found: list[Gap] = []
    seen: set[str] = set()
    # Only what pip would install there: a pin whose marker is false for
    # `host`'s Python is not asked for, so its wheels are not this host's
    # business -- `sentencepiece==0.2.1; python_version >= "3.13"` on 3.12.
    environment = marker_environment(host)
    pending: list[tuple[str, str | None]] = [
        (r, None) for r in requirements if applies(r, environment)
    ]
    while pending:
        requirement, parent = pending.pop(0)
        key = _key(requirement)
        if key is None or key in seen or key not in table:
            continue
        seen.add(key)
        release = table[key]
        pending.extend((r, release.requirement) for r in release.requires)
        if release.installs_on(host) or release.built_from_source_on(host):
            continue
        found.append(Gap(release, host, release.minors_on(host), required_by=parent))
    return found


# ---------------------------------------------------------------------------
# What PyPI lists for every pin in `envs.RUNTIME`, `envs.EXPORT`, `envs.TRAIN`
# and `envs.EMBED_TRAIN`, and for every `==` requirement behind one. Read from
# the URL in each entry on 2026-10-12, and `envs.EMBED_TRAIN`'s on 2026-10-25
# and 2026-10-26.
# To read a new pin in: its `urls[].filename`, sorted,
# and the entries of `info.requires_dist` that are `name==version` with no `;`.
# ---------------------------------------------------------------------------


def windows_x86_64(host: Host) -> bool:
    """Whether `host` accepts a Windows x86-64 wheel (`win_amd64`)."""
    return any(tag.platform == "win_amd64" for tag in host.tags)


def linux_x86_64(host: Host) -> bool:
    """Whether `host` accepts a Linux x86-64 wheel (a manylinux or plain linux tag)."""
    return any("linux" in tag.platform and tag.platform.endswith("x86_64") for tag in host.tags)


def linux_x86_64_or_aarch64(host: Host) -> bool:
    """Whether `host` accepts a Linux x86-64 or a Linux aarch64 wheel."""
    return linux_x86_64(host) or any(
        "linux" in tag.platform and tag.platform.endswith("aarch64") for tag in host.tags
    )


_RELEASES = (
    # `envs.EXPORT`'s, read 2026-12-20.
    Release(
        "litert-torch==0.11.1",
        "https://pypi.org/pypi/litert-torch/0.11.1/json",
        files=("litert_torch-0.11.1-py3-none-any.whl",),
    ),
    Release(
        "litert-lm==0.21.0",
        "https://pypi.org/pypi/litert-lm/0.21.0/json",
        requires=("litert-lm-api==0.21.0", "litert-lm-builder==0.21.0"),
        files=("litert_lm-0.21.0-py3-none-any.whl",),
    ),
    Release(
        "litert-lm-api==0.21.0",
        "https://pypi.org/pypi/litert-lm-api/0.21.0/json",
        files=(
            "litert_lm_api-0.21.0-py3-none-android_23_arm64_v8a.whl",
            "litert_lm_api-0.21.0-py3-none-android_23_x86_64.whl",
            "litert_lm_api-0.21.0-py3-none-macosx_12_0_arm64.whl",
            "litert_lm_api-0.21.0-py3-none-manylinux_2_27_aarch64.whl",
            "litert_lm_api-0.21.0-py3-none-manylinux_2_27_x86_64.whl",
            "litert_lm_api-0.21.0-py3-none-win_amd64.whl",
            "litert_lm_api-0.21.0-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "litert-lm-builder==0.21.0",
        "https://pypi.org/pypi/litert-lm-builder/0.21.0/json",
        files=("litert_lm_builder-0.21.0-py3-none-any.whl",),
    ),
    Release(
        "ai-edge-litert==2.4.1",
        "https://pypi.org/pypi/ai-edge-litert/2.4.1/json",
        files=(
            "ai_edge_litert-2.4.1-cp310-cp310-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.4.1-cp310-cp310-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.4.1-cp310-cp310-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.4.1-cp310-cp310-win_amd64.whl",
            "ai_edge_litert-2.4.1-cp311-cp311-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.4.1-cp311-cp311-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.4.1-cp311-cp311-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.4.1-cp311-cp311-win_amd64.whl",
            "ai_edge_litert-2.4.1-cp311-cp311-win_arm64.whl",
            "ai_edge_litert-2.4.1-cp312-cp312-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.4.1-cp312-cp312-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.4.1-cp312-cp312-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.4.1-cp312-cp312-win_amd64.whl",
            "ai_edge_litert-2.4.1-cp312-cp312-win_arm64.whl",
            "ai_edge_litert-2.4.1-cp313-cp313-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.4.1-cp313-cp313-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.4.1-cp313-cp313-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.4.1-cp313-cp313-win_amd64.whl",
            "ai_edge_litert-2.4.1-cp313-cp313-win_arm64.whl",
            "ai_edge_litert-2.4.1-cp314-cp314-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.4.1-cp314-cp314-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.4.1-cp314-cp314-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.4.1-cp314-cp314-win_amd64.whl",
            "ai_edge_litert-2.4.1-cp314-cp314-win_arm64.whl",
        ),
    ),
    Release(
        "litert-quantizer==0.12.0",
        "https://pypi.org/pypi/litert-quantizer/0.12.0/json",
        requires=("ai-edge-litert==2.4.1",),
        files=("litert_quantizer-0.12.0-py3-none-any.whl", "litert_quantizer-0.12.0.tar.gz"),
    ),
    Release(
        "litert-converter==0.6.0",
        "https://pypi.org/pypi/litert-converter/0.6.0/json",
        requires=("xdsl==0.28.0",),
        files=(
            "litert_converter-0.6.0-cp310-cp310-macosx_12_0_arm64.whl",
            "litert_converter-0.6.0-cp310-cp310-manylinux_2_27_x86_64.whl",
            "litert_converter-0.6.0-cp311-cp311-macosx_12_0_arm64.whl",
            "litert_converter-0.6.0-cp311-cp311-manylinux_2_27_x86_64.whl",
            "litert_converter-0.6.0-cp312-cp312-macosx_12_0_arm64.whl",
            "litert_converter-0.6.0-cp312-cp312-manylinux_2_27_x86_64.whl",
            "litert_converter-0.6.0-cp313-cp313-macosx_12_0_arm64.whl",
            "litert_converter-0.6.0-cp313-cp313-manylinux_2_27_x86_64.whl",
            "litert_converter-0.6.0-cp314-cp314-macosx_12_0_arm64.whl",
            "litert_converter-0.6.0-cp314-cp314-manylinux_2_27_x86_64.whl",
        ),
    ),
    # The 0.20.0 line, read 2026-11-26.
    Release(
        "litert-lm==0.20.0",
        "https://pypi.org/pypi/litert-lm/0.20.0/json",
        requires=("litert-lm-api==0.20.0", "litert-lm-builder==0.20.0"),
        files=("litert_lm-0.20.0-py3-none-any.whl",),
    ),
    Release(
        "litert-lm-api==0.20.0",
        "https://pypi.org/pypi/litert-lm-api/0.20.0/json",
        files=(
            "litert_lm_api-0.20.0-py3-none-android_23_arm64_v8a.whl",
            "litert_lm_api-0.20.0-py3-none-android_23_x86_64.whl",
            "litert_lm_api-0.20.0-py3-none-macosx_12_0_arm64.whl",
            "litert_lm_api-0.20.0-py3-none-manylinux_2_27_aarch64.whl",
            "litert_lm_api-0.20.0-py3-none-manylinux_2_27_x86_64.whl",
            "litert_lm_api-0.20.0-py3-none-win_amd64.whl",
        ),
    ),
    Release(
        "litert-lm-builder==0.20.0",
        "https://pypi.org/pypi/litert-lm-builder/0.20.0/json",
        files=("litert_lm_builder-0.20.0-py3-none-any.whl",),
    ),
    Release(
        "litert-lm==0.19.1",
        "https://pypi.org/pypi/litert-lm/0.19.1/json",
        requires=("litert-lm-api==0.19.1", "litert-lm-builder==0.19.1"),
        files=("litert_lm-0.19.1-py3-none-any.whl",),
    ),
    Release(
        "litert-lm-api==0.19.1",
        "https://pypi.org/pypi/litert-lm-api/0.19.1/json",
        files=(
            "litert_lm_api-0.19.1-py3-none-android_23_arm64_v8a.whl",
            "litert_lm_api-0.19.1-py3-none-android_23_x86_64.whl",
            "litert_lm_api-0.19.1-py3-none-macosx_12_0_arm64.whl",
            "litert_lm_api-0.19.1-py3-none-manylinux_2_27_aarch64.whl",
            "litert_lm_api-0.19.1-py3-none-manylinux_2_27_x86_64.whl",
            "litert_lm_api-0.19.1-py3-none-win_amd64.whl",
        ),
    ),
    Release(
        "litert-lm==0.18.0",
        "https://pypi.org/pypi/litert-lm/0.18.0/json",
        requires=("litert-lm-api==0.18.0", "litert-lm-builder==0.18.0"),
        files=("litert_lm-0.18.0-py3-none-any.whl",),
    ),
    Release(
        "litert-lm-api==0.18.0",
        "https://pypi.org/pypi/litert-lm-api/0.18.0/json",
        files=(
            "litert_lm_api-0.18.0-py3-none-android_23_arm64_v8a.whl",
            "litert_lm_api-0.18.0-py3-none-android_23_x86_64.whl",
            "litert_lm_api-0.18.0-py3-none-macosx_12_0_arm64.whl",
            "litert_lm_api-0.18.0-py3-none-manylinux_2_27_aarch64.whl",
            "litert_lm_api-0.18.0-py3-none-manylinux_2_27_x86_64.whl",
            "litert_lm_api-0.18.0-py3-none-win_amd64.whl",
        ),
    ),
    # envs.NPU_QUALCOMM's, read 2026-10-31.
    Release(
        "ai-edge-litert==2.3.0",
        "https://pypi.org/pypi/ai-edge-litert/2.3.0/json",
        files=(
            "ai_edge_litert-2.3.0-cp310-cp310-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.3.0-cp310-cp310-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.3.0-cp310-cp310-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.3.0-cp310-cp310-win_amd64.whl",
            "ai_edge_litert-2.3.0-cp311-cp311-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.3.0-cp311-cp311-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.3.0-cp311-cp311-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.3.0-cp311-cp311-win_amd64.whl",
            "ai_edge_litert-2.3.0-cp312-cp312-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.3.0-cp312-cp312-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.3.0-cp312-cp312-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.3.0-cp312-cp312-win_amd64.whl",
            "ai_edge_litert-2.3.0-cp313-cp313-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.3.0-cp313-cp313-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.3.0-cp313-cp313-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.3.0-cp313-cp313-win_amd64.whl",
            "ai_edge_litert-2.3.0-cp314-cp314-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.3.0-cp314-cp314-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.3.0-cp314-cp314-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.3.0-cp314-cp314-win_amd64.whl",
        ),
    ),
    Release(
        "ai-edge-litert-sdk-qualcomm==2.3.0",
        "https://pypi.org/pypi/ai-edge-litert-sdk-qualcomm/2.3.0/json",
        files=("ai_edge_litert_sdk_qualcomm-2.3.0.tar.gz",),
        source_build_on=linux_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads QAIRT "
            "2.50.0.260828 from Qualcomm's software center while it builds"
        ),
    ),
    # envs.NPU_VLA's, read 2026-12-21.
    Release(
        "ai-edge-litert-sdk-qualcomm==2.4.1",
        "https://pypi.org/pypi/ai-edge-litert-sdk-qualcomm/2.4.1/json",
        files=("ai_edge_litert_sdk_qualcomm-2.4.1.tar.gz",),
        source_build_on=linux_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads QAIRT "
            "2.52.0.261104 from Qualcomm's software center while it builds"
        ),
    ),
    Release(
        "flatbuffers==25.12.19",
        "https://pypi.org/pypi/flatbuffers/25.12.19/json",
        files=("flatbuffers-25.12.19-py2.py3-none-any.whl",),
    ),
    Release(
        "litert-lm-builder==0.18.0",
        "https://pypi.org/pypi/litert-lm-builder/0.18.0/json",
        files=("litert_lm_builder-0.18.0-py3-none-any.whl",),
    ),
    Release(
        "litert-lm-builder==0.19.1",
        "https://pypi.org/pypi/litert-lm-builder/0.19.1/json",
        files=("litert_lm_builder-0.19.1-py3-none-any.whl",),
    ),
    Release(
        "numpy==2.0.2",
        "https://pypi.org/pypi/numpy/2.0.2/json",
        files=(
            "numpy-2.0.2-cp310-cp310-macosx_10_9_x86_64.whl",
            "numpy-2.0.2-cp310-cp310-macosx_11_0_arm64.whl",
            "numpy-2.0.2-cp310-cp310-macosx_14_0_arm64.whl",
            "numpy-2.0.2-cp310-cp310-macosx_14_0_x86_64.whl",
            "numpy-2.0.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.0.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.0.2-cp310-cp310-musllinux_1_1_x86_64.whl",
            "numpy-2.0.2-cp310-cp310-musllinux_1_2_aarch64.whl",
            "numpy-2.0.2-cp310-cp310-win32.whl",
            "numpy-2.0.2-cp310-cp310-win_amd64.whl",
            "numpy-2.0.2-cp311-cp311-macosx_10_9_x86_64.whl",
            "numpy-2.0.2-cp311-cp311-macosx_11_0_arm64.whl",
            "numpy-2.0.2-cp311-cp311-macosx_14_0_arm64.whl",
            "numpy-2.0.2-cp311-cp311-macosx_14_0_x86_64.whl",
            "numpy-2.0.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.0.2-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.0.2-cp311-cp311-musllinux_1_1_x86_64.whl",
            "numpy-2.0.2-cp311-cp311-musllinux_1_2_aarch64.whl",
            "numpy-2.0.2-cp311-cp311-win32.whl",
            "numpy-2.0.2-cp311-cp311-win_amd64.whl",
            "numpy-2.0.2-cp312-cp312-macosx_10_9_x86_64.whl",
            "numpy-2.0.2-cp312-cp312-macosx_11_0_arm64.whl",
            "numpy-2.0.2-cp312-cp312-macosx_14_0_arm64.whl",
            "numpy-2.0.2-cp312-cp312-macosx_14_0_x86_64.whl",
            "numpy-2.0.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.0.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.0.2-cp312-cp312-musllinux_1_1_x86_64.whl",
            "numpy-2.0.2-cp312-cp312-musllinux_1_2_aarch64.whl",
            "numpy-2.0.2-cp312-cp312-win32.whl",
            "numpy-2.0.2-cp312-cp312-win_amd64.whl",
            "numpy-2.0.2-cp39-cp39-macosx_10_9_x86_64.whl",
            "numpy-2.0.2-cp39-cp39-macosx_11_0_arm64.whl",
            "numpy-2.0.2-cp39-cp39-macosx_14_0_arm64.whl",
            "numpy-2.0.2-cp39-cp39-macosx_14_0_x86_64.whl",
            "numpy-2.0.2-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.0.2-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.0.2-cp39-cp39-musllinux_1_1_x86_64.whl",
            "numpy-2.0.2-cp39-cp39-musllinux_1_2_aarch64.whl",
            "numpy-2.0.2-cp39-cp39-win32.whl",
            "numpy-2.0.2-cp39-cp39-win_amd64.whl",
            "numpy-2.0.2-pp39-pypy39_pp73-macosx_10_9_x86_64.whl",
            "numpy-2.0.2-pp39-pypy39_pp73-macosx_14_0_x86_64.whl",
            "numpy-2.0.2-pp39-pypy39_pp73-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.0.2-pp39-pypy39_pp73-win_amd64.whl",
            "numpy-2.0.2.tar.gz",
        ),
    ),
    Release(
        "litert-torch-nightly==0.10.0.dev20260926",
        "https://pypi.org/pypi/litert-torch-nightly/0.10.0.dev20260926/json",
        files=("litert_torch_nightly-0.10.0.dev20260926-py3-none-any.whl",),
    ),
    Release(
        "ai-edge-litert-nightly==2.3.0.dev20260925",
        "https://pypi.org/pypi/ai-edge-litert-nightly/2.3.0.dev20260925/json",
        files=(
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp310-cp310-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp310-cp310-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp310-cp310-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp310-cp310-win_amd64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp311-cp311-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp311-cp311-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp311-cp311-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp311-cp311-win_amd64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp312-cp312-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp312-cp312-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp312-cp312-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp312-cp312-win_amd64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp313-cp313-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp313-cp313-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp313-cp313-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp313-cp313-win_amd64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp314-cp314-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp314-cp314-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp314-cp314-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.3.0.dev20260925-cp314-cp314-win_amd64.whl",
        ),
    ),
    Release(
        "ai-edge-quantizer-nightly==0.10.0.dev20260926",
        "https://pypi.org/pypi/ai-edge-quantizer-nightly/0.10.0.dev20260926/json",
        files=(
            "ai_edge_quantizer_nightly-0.10.0.dev20260926-py3-none-any.whl",
            "ai_edge_quantizer_nightly-0.10.0.dev20260926.tar.gz",
        ),
    ),
    Release(
        "litert-converter==0.4.0",
        "https://pypi.org/pypi/litert-converter/0.4.0/json",
        requires=("xdsl==0.28.0",),
        files=(
            "litert_converter-0.4.0-cp310-cp310-macosx_12_0_arm64.whl",
            "litert_converter-0.4.0-cp310-cp310-manylinux_2_27_x86_64.whl",
            "litert_converter-0.4.0-cp311-cp311-macosx_12_0_arm64.whl",
            "litert_converter-0.4.0-cp311-cp311-manylinux_2_27_x86_64.whl",
            "litert_converter-0.4.0-cp312-cp312-macosx_12_0_arm64.whl",
            "litert_converter-0.4.0-cp312-cp312-manylinux_2_27_x86_64.whl",
            "litert_converter-0.4.0-cp313-cp313-macosx_12_0_arm64.whl",
            "litert_converter-0.4.0-cp313-cp313-manylinux_2_27_x86_64.whl",
            "litert_converter-0.4.0-cp314-cp314-macosx_12_0_arm64.whl",
            "litert_converter-0.4.0-cp314-cp314-manylinux_2_27_x86_64.whl",
        ),
    ),
    Release(
        "xdsl==0.28.0",
        "https://pypi.org/pypi/xdsl/0.28.0/json",
        requires=("ordered-set==4.1.0",),
        files=(
            "xdsl-0.28.0-py3-none-any.whl",
            "xdsl-0.28.0.tar.gz",
        ),
    ),
    Release(
        "ordered-set==4.1.0",
        "https://pypi.org/pypi/ordered-set/4.1.0/json",
        files=(
            "ordered-set-4.1.0.tar.gz",
            "ordered_set-4.1.0-py3-none-any.whl",
        ),
    ),
    Release(
        "transformers==5.16.1",
        "https://pypi.org/pypi/transformers/5.16.1/json",
        files=(
            "transformers-5.16.1-py3-none-any.whl",
            "transformers-5.16.1.tar.gz",
        ),
    ),
    Release(
        "torch==2.5.1",
        "https://pypi.org/pypi/torch/2.5.1/json",
        files=(
            "torch-2.5.1-cp310-cp310-manylinux1_x86_64.whl",
            "torch-2.5.1-cp310-cp310-manylinux2014_aarch64.whl",
            "torch-2.5.1-cp310-cp310-win_amd64.whl",
            "torch-2.5.1-cp310-none-macosx_11_0_arm64.whl",
            "torch-2.5.1-cp311-cp311-manylinux1_x86_64.whl",
            "torch-2.5.1-cp311-cp311-manylinux2014_aarch64.whl",
            "torch-2.5.1-cp311-cp311-win_amd64.whl",
            "torch-2.5.1-cp311-none-macosx_11_0_arm64.whl",
            "torch-2.5.1-cp312-cp312-manylinux1_x86_64.whl",
            "torch-2.5.1-cp312-cp312-manylinux2014_aarch64.whl",
            "torch-2.5.1-cp312-cp312-win_amd64.whl",
            "torch-2.5.1-cp312-none-macosx_11_0_arm64.whl",
            "torch-2.5.1-cp313-cp313-manylinux1_x86_64.whl",
            "torch-2.5.1-cp39-cp39-manylinux1_x86_64.whl",
            "torch-2.5.1-cp39-cp39-manylinux2014_aarch64.whl",
            "torch-2.5.1-cp39-cp39-win_amd64.whl",
            "torch-2.5.1-cp39-none-macosx_11_0_arm64.whl",
        ),
    ),
    Release(
        "sentencepiece==0.2.0",
        "https://pypi.org/pypi/sentencepiece/0.2.0/json",
        files=(
            "sentencepiece-0.2.0-cp310-cp310-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.0-cp310-cp310-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp310-cp310-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp310-cp310-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp310-cp310-win32.whl",
            "sentencepiece-0.2.0-cp310-cp310-win_amd64.whl",
            "sentencepiece-0.2.0-cp311-cp311-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.0-cp311-cp311-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp311-cp311-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp311-cp311-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp311-cp311-win32.whl",
            "sentencepiece-0.2.0-cp311-cp311-win_amd64.whl",
            "sentencepiece-0.2.0-cp312-cp312-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.0-cp312-cp312-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp312-cp312-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp312-cp312-win32.whl",
            "sentencepiece-0.2.0-cp312-cp312-win_amd64.whl",
            "sentencepiece-0.2.0-cp36-cp36m-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp36-cp36m-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp36-cp36m-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp36-cp36m-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp36-cp36m-win32.whl",
            "sentencepiece-0.2.0-cp36-cp36m-win_amd64.whl",
            "sentencepiece-0.2.0-cp37-cp37m-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp37-cp37m-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp37-cp37m-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp37-cp37m-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp37-cp37m-win32.whl",
            "sentencepiece-0.2.0-cp37-cp37m-win_amd64.whl",
            "sentencepiece-0.2.0-cp38-cp38-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.0-cp38-cp38-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp38-cp38-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.0-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp38-cp38-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp38-cp38-win32.whl",
            "sentencepiece-0.2.0-cp38-cp38-win_amd64.whl",
            "sentencepiece-0.2.0-cp39-cp39-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.0-cp39-cp39-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.0-cp39-cp39-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.0-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "sentencepiece-0.2.0-cp39-cp39-manylinux_2_17_i686.manylinux2014_i686.whl",
            "sentencepiece-0.2.0-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "sentencepiece-0.2.0-cp39-cp39-win32.whl",
            "sentencepiece-0.2.0-cp39-cp39-win_amd64.whl",
            "sentencepiece-0.2.0.tar.gz",
        ),
    ),
    Release(
        "sentencepiece==0.2.1",
        "https://pypi.org/pypi/sentencepiece/0.2.1/json",
        files=(
            "sentencepiece-0.2.1-cp310-cp310-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.1-cp310-cp310-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.1-cp310-cp310-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp310-cp310-win32.whl",
            "sentencepiece-0.2.1-cp310-cp310-win_amd64.whl",
            "sentencepiece-0.2.1-cp310-cp310-win_arm64.whl",
            "sentencepiece-0.2.1-cp311-cp311-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.1-cp311-cp311-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.1-cp311-cp311-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp311-cp311-win32.whl",
            "sentencepiece-0.2.1-cp311-cp311-win_amd64.whl",
            "sentencepiece-0.2.1-cp311-cp311-win_arm64.whl",
            "sentencepiece-0.2.1-cp312-cp312-macosx_10_13_universal2.whl",
            "sentencepiece-0.2.1-cp312-cp312-macosx_10_13_x86_64.whl",
            "sentencepiece-0.2.1-cp312-cp312-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp312-cp312-win32.whl",
            "sentencepiece-0.2.1-cp312-cp312-win_amd64.whl",
            "sentencepiece-0.2.1-cp312-cp312-win_arm64.whl",
            "sentencepiece-0.2.1-cp313-cp313-macosx_10_13_universal2.whl",
            "sentencepiece-0.2.1-cp313-cp313-macosx_10_13_x86_64.whl",
            "sentencepiece-0.2.1-cp313-cp313-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp313-cp313-win32.whl",
            "sentencepiece-0.2.1-cp313-cp313-win_amd64.whl",
            "sentencepiece-0.2.1-cp313-cp313-win_arm64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-macosx_10_13_universal2.whl",
            "sentencepiece-0.2.1-cp313-cp313t-macosx_10_13_x86_64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-win32.whl",
            "sentencepiece-0.2.1-cp313-cp313t-win_amd64.whl",
            "sentencepiece-0.2.1-cp313-cp313t-win_arm64.whl",
            "sentencepiece-0.2.1-cp314-cp314-macosx_10_13_universal2.whl",
            "sentencepiece-0.2.1-cp314-cp314-macosx_10_13_x86_64.whl",
            "sentencepiece-0.2.1-cp314-cp314-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp314-cp314-win32.whl",
            "sentencepiece-0.2.1-cp314-cp314-win_amd64.whl",
            "sentencepiece-0.2.1-cp314-cp314-win_arm64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-macosx_10_13_universal2.whl",
            "sentencepiece-0.2.1-cp314-cp314t-macosx_10_13_x86_64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-win32.whl",
            "sentencepiece-0.2.1-cp314-cp314t-win_amd64.whl",
            "sentencepiece-0.2.1-cp314-cp314t-win_arm64.whl",
            "sentencepiece-0.2.1-cp39-cp39-macosx_10_9_universal2.whl",
            "sentencepiece-0.2.1-cp39-cp39-macosx_10_9_x86_64.whl",
            "sentencepiece-0.2.1-cp39-cp39-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.1-cp39-cp39-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.1-cp39-cp39-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.1-cp39-cp39-win32.whl",
            "sentencepiece-0.2.1-cp39-cp39-win_amd64.whl",
            "sentencepiece-0.2.1-cp39-cp39-win_arm64.whl",
            "sentencepiece-0.2.1.tar.gz",
        ),
    ),
    # `envs.EMBED_TRAIN`'s pins, read from the URL in each entry on 2026-10-25.
    # `envs.TRAIN_VISION` and `envs.EXPORT_VISION`, read on 2026-11-05.
    Release(
        "torchvision==0.29.2",
        "https://pypi.org/pypi/torchvision/0.29.2/json",
        files=(
            "torchvision-0.29.2-py3-none-macosx_14_0_arm64.whl",
            "torchvision-0.29.2-py3-none-manylinux_2_28_aarch64.whl",
            "torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl",
            "torchvision-0.29.2-py3-none-win_amd64.whl",
        ),
    ),
    Release(
        "pillow==12.3.0",
        "https://pypi.org/pypi/pillow/12.3.0/json",
        files=(
            "pillow-12.3.0-cp310-cp310-macosx_10_10_x86_64.whl",
            "pillow-12.3.0-cp310-cp310-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp310-cp310-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp310-cp310-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp310-cp310-win32.whl",
            "pillow-12.3.0-cp310-cp310-win_amd64.whl",
            "pillow-12.3.0-cp310-cp310-win_arm64.whl",
            "pillow-12.3.0-cp311-cp311-macosx_10_10_x86_64.whl",
            "pillow-12.3.0-cp311-cp311-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp311-cp311-win32.whl",
            "pillow-12.3.0-cp311-cp311-win_amd64.whl",
            "pillow-12.3.0-cp311-cp311-win_arm64.whl",
            "pillow-12.3.0-cp312-cp312-macosx_10_13_x86_64.whl",
            "pillow-12.3.0-cp312-cp312-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp312-cp312-win32.whl",
            "pillow-12.3.0-cp312-cp312-win_amd64.whl",
            "pillow-12.3.0-cp312-cp312-win_arm64.whl",
            "pillow-12.3.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl",
            "pillow-12.3.0-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-12.3.0-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-12.3.0-cp313-cp313-macosx_10_13_x86_64.whl",
            "pillow-12.3.0-cp313-cp313-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp313-cp313-win32.whl",
            "pillow-12.3.0-cp313-cp313-win_amd64.whl",
            "pillow-12.3.0-cp313-cp313-win_arm64.whl",
            "pillow-12.3.0-cp314-cp314-ios_13_0_arm64_iphoneos.whl",
            "pillow-12.3.0-cp314-cp314-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-12.3.0-cp314-cp314-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-12.3.0-cp314-cp314-macosx_10_15_x86_64.whl",
            "pillow-12.3.0-cp314-cp314-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp314-cp314-win32.whl",
            "pillow-12.3.0-cp314-cp314-win_amd64.whl",
            "pillow-12.3.0-cp314-cp314-win_arm64.whl",
            "pillow-12.3.0-cp314-cp314t-macosx_10_15_x86_64.whl",
            "pillow-12.3.0-cp314-cp314t-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp314-cp314t-win32.whl",
            "pillow-12.3.0-cp314-cp314t-win_amd64.whl",
            "pillow-12.3.0-cp314-cp314t-win_arm64.whl",
            "pillow-12.3.0-cp315-cp315-ios_13_0_arm64_iphoneos.whl",
            "pillow-12.3.0-cp315-cp315-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-12.3.0-cp315-cp315-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-12.3.0-cp315-cp315-macosx_10_15_x86_64.whl",
            "pillow-12.3.0-cp315-cp315-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp315-cp315-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp315-cp315-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp315-cp315-win32.whl",
            "pillow-12.3.0-cp315-cp315-win_amd64.whl",
            "pillow-12.3.0-cp315-cp315-win_arm64.whl",
            "pillow-12.3.0-cp315-cp315t-macosx_10_15_x86_64.whl",
            "pillow-12.3.0-cp315-cp315t-macosx_11_0_arm64.whl",
            "pillow-12.3.0-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "pillow-12.3.0-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "pillow-12.3.0-cp315-cp315t-win32.whl",
            "pillow-12.3.0-cp315-cp315t-win_amd64.whl",
            "pillow-12.3.0-cp315-cp315t-win_arm64.whl",
            "pillow-12.3.0-pp311-pypy311_pp73-macosx_10_15_x86_64.whl",
            "pillow-12.3.0-pp311-pypy311_pp73-macosx_11_0_arm64.whl",
            "pillow-12.3.0-pp311-pypy311_pp73-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-12.3.0-pp311-pypy311_pp73-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-12.3.0-pp311-pypy311_pp73-win_amd64.whl",
            "pillow-12.3.0.tar.gz",
        ),
    ),
    # The rest of the closure the graft was measured with
    # (MEASUREMENTS.md, "EmbeddingGemma 2: the graft"), read from the URL in each
    # entry on 2026-10-26.
    Release(
        "tokenizers==0.23.3",
        "https://pypi.org/pypi/tokenizers/0.23.3/json",
        files=(
            "tokenizers-0.23.3-cp310-abi3-macosx_10_12_x86_64.whl",
            "tokenizers-0.23.3-cp310-abi3-macosx_11_0_arm64.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_armv7l.manylinux2014_armv7l.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_i686.manylinux2014_i686.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_ppc64le.manylinux2014_ppc64le.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_s390x.manylinux2014_s390x.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "tokenizers-0.23.3-cp310-abi3-manylinux_2_31_riscv64.whl",
            "tokenizers-0.23.3-cp310-abi3-musllinux_1_2_aarch64.whl",
            "tokenizers-0.23.3-cp310-abi3-musllinux_1_2_armv7l.whl",
            "tokenizers-0.23.3-cp310-abi3-musllinux_1_2_i686.whl",
            "tokenizers-0.23.3-cp310-abi3-musllinux_1_2_x86_64.whl",
            "tokenizers-0.23.3-cp310-abi3-win32.whl",
            "tokenizers-0.23.3-cp310-abi3-win_amd64.whl",
            "tokenizers-0.23.3-cp310-abi3-win_arm64.whl",
            "tokenizers-0.23.3-cp314-cp314t-macosx_10_12_x86_64.whl",
            "tokenizers-0.23.3-cp314-cp314t-macosx_11_0_arm64.whl",
            "tokenizers-0.23.3-cp314-cp314t-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "tokenizers-0.23.3-cp314-cp314t-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "tokenizers-0.23.3-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "tokenizers-0.23.3-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "tokenizers-0.23.3-cp314-cp314t-win_amd64.whl",
            "tokenizers-0.23.3.tar.gz",
        ),
    ),
    Release(
        "huggingface-hub==1.33.0",
        "https://pypi.org/pypi/huggingface-hub/1.33.0/json",
        files=(
            "huggingface_hub-1.33.0-py3-none-any.whl",
            "huggingface_hub-1.33.0.tar.gz",
        ),
    ),
    Release(
        "safetensors==0.8.0",
        "https://pypi.org/pypi/safetensors/0.8.0/json",
        files=(
            "safetensors-0.8.0-cp310-abi3-macosx_10_12_x86_64.whl",
            "safetensors-0.8.0-cp310-abi3-macosx_11_0_arm64.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_17_armv7l.manylinux2014_armv7l.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_17_ppc64le.manylinux2014_ppc64le.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_17_s390x.manylinux2014_s390x.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_31_riscv64.whl",
            "safetensors-0.8.0-cp310-abi3-manylinux_2_5_i686.manylinux1_i686.whl",
            "safetensors-0.8.0-cp310-abi3-musllinux_1_2_aarch64.whl",
            "safetensors-0.8.0-cp310-abi3-musllinux_1_2_armv7l.whl",
            "safetensors-0.8.0-cp310-abi3-musllinux_1_2_i686.whl",
            "safetensors-0.8.0-cp310-abi3-musllinux_1_2_x86_64.whl",
            "safetensors-0.8.0-cp310-abi3-win32.whl",
            "safetensors-0.8.0-cp310-abi3-win_amd64.whl",
            "safetensors-0.8.0-cp310-abi3-win_arm64.whl",
            "safetensors-0.8.0.tar.gz",
        ),
    ),
    # litert-lm-builder's absl-py (unbounded there), `envs.EMBED_EXPORT`'s pin, read 2026-12-20.
    Release(
        "absl-py==2.5.1",
        "https://pypi.org/pypi/absl-py/2.5.1/json",
        files=("absl_py-2.5.1-py3-none-any.whl", "absl_py-2.5.1.tar.gz"),
    ),
    # `envs.EMBED_EXPORT`'s protobuf, and `envs.NPU_INTEL`'s pins, read 2026-12-04.
    Release(
        "protobuf==7.36.2",
        "https://pypi.org/pypi/protobuf/7.36.2/json",
        files=(
            "protobuf-7.36.2-cp310-abi3-macosx_10_9_universal2.whl",
            "protobuf-7.36.2-cp310-abi3-manylinux2014_aarch64.whl",
            "protobuf-7.36.2-cp310-abi3-manylinux2014_s390x.whl",
            "protobuf-7.36.2-cp310-abi3-manylinux2014_x86_64.whl",
            "protobuf-7.36.2-cp310-abi3-win32.whl",
            "protobuf-7.36.2-cp310-abi3-win_amd64.whl",
            "protobuf-7.36.2-py3-none-any.whl",
            "protobuf-7.36.2.tar.gz",
        ),
    ),
    Release(
        "ai-edge-litert-sdk-intel==2.3.0",
        "https://pypi.org/pypi/ai-edge-litert-sdk-intel/2.3.0/json",
        requires=("openvino==2026.3.1",),
        files=("ai_edge_litert_sdk_intel-2.3.0.tar.gz",),
        source_build_on=windows_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads "
            "OpenVINO 2026.3.1's Windows archive for the NPU compiler DLLs while it builds"
        ),
    ),
    Release(
        "openvino==2026.3.1",
        "https://pypi.org/pypi/openvino/2026.3.1/json",
        files=(
            "openvino-2026.3.1-22476-cp310-cp310-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp310-cp310-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp310-cp310-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp310-cp310-win_amd64.whl",
            "openvino-2026.3.1-22476-cp311-cp311-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp311-cp311-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp311-cp311-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp311-cp311-win_amd64.whl",
            "openvino-2026.3.1-22476-cp312-cp312-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp312-cp312-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp312-cp312-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp312-cp312-win_amd64.whl",
            "openvino-2026.3.1-22476-cp313-cp313-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp313-cp313-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp313-cp313-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp313-cp313-win_amd64.whl",
            "openvino-2026.3.1-22476-cp314-cp314-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp314-cp314-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp314-cp314-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp314-cp314-win_amd64.whl",
            "openvino-2026.3.1-22476-cp314-cp314t-macosx_11_0_arm64.whl",
            "openvino-2026.3.1-22476-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "openvino-2026.3.1-22476-cp314-cp314t-manylinux_2_35_aarch64.whl",
            "openvino-2026.3.1-22476-cp314-cp314t-win_amd64.whl",
        ),
    ),
    Release(
        "openvino-telemetry==2025.2.0",
        "https://pypi.org/pypi/openvino-telemetry/2025.2.0/json",
        files=(
            "openvino_telemetry-2025.2.0-py3-none-any.whl",
            "openvino_telemetry-2025.2.0.tar.gz",
        ),
    ),
    Release(
        "numpy==2.5.4",
        "https://pypi.org/pypi/numpy/2.5.4/json",
        files=(
            "numpy-2.5.4-cp312-cp312-macosx_10_13_x86_64.whl",
            "numpy-2.5.4-cp312-cp312-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp312-cp312-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp312-cp312-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp312-cp312-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp312-cp312-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp312-cp312-win32.whl",
            "numpy-2.5.4-cp312-cp312-win_amd64.whl",
            "numpy-2.5.4-cp312-cp312-win_arm64.whl",
            "numpy-2.5.4-cp313-cp313-macosx_10_13_x86_64.whl",
            "numpy-2.5.4-cp313-cp313-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp313-cp313-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp313-cp313-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp313-cp313-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp313-cp313-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp313-cp313-win32.whl",
            "numpy-2.5.4-cp313-cp313-win_amd64.whl",
            "numpy-2.5.4-cp313-cp313-win_arm64.whl",
            "numpy-2.5.4-cp314-cp314-macosx_10_15_x86_64.whl",
            "numpy-2.5.4-cp314-cp314-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp314-cp314-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp314-cp314-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp314-cp314-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp314-cp314-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp314-cp314-win32.whl",
            "numpy-2.5.4-cp314-cp314-win_amd64.whl",
            "numpy-2.5.4-cp314-cp314-win_arm64.whl",
            "numpy-2.5.4-cp314-cp314t-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp314-cp314t-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp314-cp314t-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp314-cp314t-win32.whl",
            "numpy-2.5.4-cp314-cp314t-win_amd64.whl",
            "numpy-2.5.4-cp314-cp314t-win_arm64.whl",
            "numpy-2.5.4-cp315-cp315-macosx_10_15_x86_64.whl",
            "numpy-2.5.4-cp315-cp315-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp315-cp315-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp315-cp315-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp315-cp315-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp315-cp315-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp315-cp315-win32.whl",
            "numpy-2.5.4-cp315-cp315-win_amd64.whl",
            "numpy-2.5.4-cp315-cp315-win_arm64.whl",
            "numpy-2.5.4-cp315-cp315t-macosx_10_15_x86_64.whl",
            "numpy-2.5.4-cp315-cp315t-macosx_11_0_arm64.whl",
            "numpy-2.5.4-cp315-cp315t-macosx_14_0_arm64.whl",
            "numpy-2.5.4-cp315-cp315t-macosx_14_0_x86_64.whl",
            "numpy-2.5.4-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.4-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.4-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "numpy-2.5.4-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "numpy-2.5.4-cp315-cp315t-win32.whl",
            "numpy-2.5.4-cp315-cp315t-win_amd64.whl",
            "numpy-2.5.4-cp315-cp315t-win_arm64.whl",
            "numpy-2.5.4.tar.gz",
        ),
    ),
    Release(
        "ml-dtypes==0.6.0",
        "https://pypi.org/pypi/ml-dtypes/0.6.0/json",
        files=(
            "ml_dtypes-0.6.0-cp310-cp310-macosx_10_9_universal2.whl",
            "ml_dtypes-0.6.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp310-cp310-win_amd64.whl",
            "ml_dtypes-0.6.0-cp311-cp311-macosx_10_9_universal2.whl",
            "ml_dtypes-0.6.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp311-cp311-win_amd64.whl",
            "ml_dtypes-0.6.0-cp311-cp311-win_arm64.whl",
            "ml_dtypes-0.6.0-cp312-cp312-macosx_10_13_universal2.whl",
            "ml_dtypes-0.6.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp312-cp312-win_amd64.whl",
            "ml_dtypes-0.6.0-cp312-cp312-win_arm64.whl",
            "ml_dtypes-0.6.0-cp313-cp313-macosx_10_13_universal2.whl",
            "ml_dtypes-0.6.0-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp313-cp313-win_amd64.whl",
            "ml_dtypes-0.6.0-cp313-cp313-win_arm64.whl",
            "ml_dtypes-0.6.0-cp314-cp314-macosx_10_15_universal2.whl",
            "ml_dtypes-0.6.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp314-cp314-win_amd64.whl",
            "ml_dtypes-0.6.0-cp314-cp314-win_arm64.whl",
            "ml_dtypes-0.6.0-cp314-cp314t-macosx_10_15_universal2.whl",
            "ml_dtypes-0.6.0-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp314-cp314t-win_amd64.whl",
            "ml_dtypes-0.6.0-cp314-cp314t-win_arm64.whl",
            "ml_dtypes-0.6.0-cp315-cp315-macosx_10_15_universal2.whl",
            "ml_dtypes-0.6.0-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp315-cp315-win_amd64.whl",
            "ml_dtypes-0.6.0-cp315-cp315-win_arm64.whl",
            "ml_dtypes-0.6.0-cp315-cp315t-macosx_10_15_universal2.whl",
            "ml_dtypes-0.6.0-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.6.0-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.6.0-cp315-cp315t-win_amd64.whl",
            "ml_dtypes-0.6.0-cp315-cp315t-win_arm64.whl",
            "ml_dtypes-0.6.0.tar.gz",
        ),
    ),
    Release(
        "backports-strenum==1.2.8",
        "https://pypi.org/pypi/backports-strenum/1.2.8/json",
        files=(
            "backports_strenum-1.2.8-py3-none-any.whl",
            "backports_strenum-1.2.8.tar.gz",
        ),
    ),
    Release(
        "tqdm==4.70.1",
        "https://pypi.org/pypi/tqdm/4.70.1/json",
        files=(
            "tqdm-4.70.1-py3-none-any.whl",
            "tqdm-4.70.1.tar.gz",
        ),
    ),
    Release(
        "typing-extensions==4.16.0",
        "https://pypi.org/pypi/typing-extensions/4.16.0/json",
        files=(
            "typing_extensions-4.16.0-py3-none-any.whl",
            "typing_extensions-4.16.0.tar.gz",
        ),
    ),
    # envs.ONNX_RUNTIME_CUDA's and envs.ONNX_RUNTIME_WEBGPU's, read 2026-12-08.
    Release(
        "onnxruntime-genai-cuda==0.20.0",
        "https://pypi.org/pypi/onnxruntime-genai-cuda/0.20.0/json",
        files=(
            "onnxruntime_genai_cuda-0.20.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp311-cp311-manylinux_2_34_aarch64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp311-cp311-win_amd64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp311-cp311-win_arm64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp312-cp312-manylinux_2_34_aarch64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp312-cp312-win_amd64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp312-cp312-win_arm64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp313-cp313-manylinux_2_34_aarch64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp313-cp313-win_amd64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp313-cp313-win_arm64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp314-cp314-manylinux_2_34_aarch64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp314-cp314-win_amd64.whl",
            "onnxruntime_genai_cuda-0.20.0-cp314-cp314-win_arm64.whl",
        ),
    ),
    Release(
        "onnxruntime-gpu==1.32.0",
        "https://pypi.org/pypi/onnxruntime-gpu/1.32.0/json",
        files=(
            "onnxruntime_gpu-1.32.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp311-cp311-manylinux_2_34_aarch64.whl",
            "onnxruntime_gpu-1.32.0-cp311-cp311-win_amd64.whl",
            "onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_34_aarch64.whl",
            "onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl",
            "onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_34_aarch64.whl",
            "onnxruntime_gpu-1.32.0-cp313-cp313-win_amd64.whl",
            "onnxruntime_gpu-1.32.0-cp313-cp313t-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp313-cp313t-manylinux_2_34_aarch64.whl",
            "onnxruntime_gpu-1.32.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp314-cp314-manylinux_2_34_aarch64.whl",
            "onnxruntime_gpu-1.32.0-cp314-cp314-win_amd64.whl",
            "onnxruntime_gpu-1.32.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "onnxruntime_gpu-1.32.0-cp314-cp314t-manylinux_2_34_aarch64.whl",
        ),
    ),
    Release(
        "onnxruntime-ep-webgpu==0.6.0",
        "https://pypi.org/pypi/onnxruntime-ep-webgpu/0.6.0/json",
        files=(
            "onnxruntime_ep_webgpu-0.6.0-py3-none-macosx_14_0_universal2.whl",
            "onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_aarch64.whl",
            "onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_x86_64.whl",
            "onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64.whl",
            "onnxruntime_ep_webgpu-0.6.0-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-cublas==13.11.0.59",
        "https://pypi.org/pypi/nvidia-cublas/13.11.0.59/json",
        files=(
            "nvidia_cublas-13.11.0.59-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
            "nvidia_cublas-13.11.0.59-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
            "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
            "nvidia_cublas-13.11.0.59-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-cuda-nvrtc==13.5.79",
        "https://pypi.org/pypi/nvidia-cuda-nvrtc/13.5.79/json",
        files=(
            "nvidia_cuda_nvrtc-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
            "nvidia_cuda_nvrtc-13.5.79-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
            "nvidia_cuda_nvrtc-13.5.79-py3-none-win_amd64.whl",
            "nvidia_cuda_nvrtc-13.5.79-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-cuda-runtime==13.5.76",
        "https://pypi.org/pypi/nvidia-cuda-runtime/13.5.76/json",
        files=(
            "nvidia_cuda_runtime-13.5.76-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
            "nvidia_cuda_runtime-13.5.76-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
            "nvidia_cuda_runtime-13.5.76-py3-none-win_amd64.whl",
            "nvidia_cuda_runtime-13.5.76-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-cudnn-cu13==9.29.0.40",
        "https://pypi.org/pypi/nvidia-cudnn-cu13/9.29.0.40/json",
        files=(
            "nvidia_cudnn_cu13-9.29.0.40-py3-none-manylinux_2_27_aarch64.whl",
            "nvidia_cudnn_cu13-9.29.0.40-py3-none-manylinux_2_27_x86_64.whl",
            "nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
            "nvidia_cudnn_cu13-9.29.0.40-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-cufft==12.5.0.65",
        "https://pypi.org/pypi/nvidia-cufft/12.5.0.65/json",
        files=(
            "nvidia_cufft-12.5.0.65-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
            "nvidia_cufft-12.5.0.65-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
            "nvidia_cufft-12.5.0.65-py3-none-win_amd64.whl",
            "nvidia_cufft-12.5.0.65-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-curand==10.4.5.76",
        "https://pypi.org/pypi/nvidia-curand/10.4.5.76/json",
        files=(
            "nvidia_curand-10.4.5.76-py3-none-manylinux_2_27_aarch64.whl",
            "nvidia_curand-10.4.5.76-py3-none-manylinux_2_27_x86_64.whl",
            "nvidia_curand-10.4.5.76-py3-none-win_amd64.whl",
            "nvidia_curand-10.4.5.76-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "nvidia-nvjitlink==13.5.79",
        "https://pypi.org/pypi/nvidia-nvjitlink/13.5.79/json",
        files=(
            "nvidia_nvjitlink-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
            "nvidia_nvjitlink-13.5.79-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl",
            "nvidia_nvjitlink-13.5.79-py3-none-win_amd64.whl",
            "nvidia_nvjitlink-13.5.79-py3-none-win_arm64.whl",
        ),
    ),
    # envs.ONNX_RUNTIME's and envs.ONNX_EXPORT's, read 2026-12-06.
    Release(
        "onnxruntime-genai==0.20.0",
        "https://pypi.org/pypi/onnxruntime-genai/0.20.0/json",
        files=(
            "onnxruntime_genai-0.20.0-cp311-cp311-macosx_12_0_arm64.whl",
            "onnxruntime_genai-0.20.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "onnxruntime_genai-0.20.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai-0.20.0-cp311-cp311-win_amd64.whl",
            "onnxruntime_genai-0.20.0-cp311-cp311-win_arm64.whl",
            "onnxruntime_genai-0.20.0-cp312-cp312-macosx_12_0_arm64.whl",
            "onnxruntime_genai-0.20.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "onnxruntime_genai-0.20.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai-0.20.0-cp312-cp312-win_amd64.whl",
            "onnxruntime_genai-0.20.0-cp312-cp312-win_arm64.whl",
            "onnxruntime_genai-0.20.0-cp313-cp313-macosx_12_0_arm64.whl",
            "onnxruntime_genai-0.20.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "onnxruntime_genai-0.20.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai-0.20.0-cp313-cp313-win_amd64.whl",
            "onnxruntime_genai-0.20.0-cp313-cp313-win_arm64.whl",
            "onnxruntime_genai-0.20.0-cp314-cp314-macosx_12_0_arm64.whl",
            "onnxruntime_genai-0.20.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "onnxruntime_genai-0.20.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "onnxruntime_genai-0.20.0-cp314-cp314-win_amd64.whl",
            "onnxruntime_genai-0.20.0-cp314-cp314-win_arm64.whl",
        ),
    ),
    Release(
        "onnxruntime==1.32.0",
        "https://pypi.org/pypi/onnxruntime/1.32.0/json",
        files=(
            "onnxruntime-1.32.0-cp311-cp311-macosx_14_0_arm64.whl",
            "onnxruntime-1.32.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "onnxruntime-1.32.0-cp311-cp311-win_amd64.whl",
            "onnxruntime-1.32.0-cp311-cp311-win_arm64.whl",
            "onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl",
            "onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "onnxruntime-1.32.0-cp312-cp312-win_amd64.whl",
            "onnxruntime-1.32.0-cp312-cp312-win_arm64.whl",
            "onnxruntime-1.32.0-cp313-cp313-macosx_14_0_arm64.whl",
            "onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "onnxruntime-1.32.0-cp313-cp313-win_amd64.whl",
            "onnxruntime-1.32.0-cp313-cp313-win_arm64.whl",
            "onnxruntime-1.32.0-cp313-cp313t-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp313-cp313t-manylinux_2_28_x86_64.whl",
            "onnxruntime-1.32.0-cp314-cp314-macosx_14_0_arm64.whl",
            "onnxruntime-1.32.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "onnxruntime-1.32.0-cp314-cp314-win_amd64.whl",
            "onnxruntime-1.32.0-cp314-cp314-win_arm64.whl",
            "onnxruntime-1.32.0-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "onnxruntime-1.32.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
        ),
    ),
    Release(
        "numpy==2.4.6",
        "https://pypi.org/pypi/numpy/2.4.6/json",
        files=(
            "numpy-2.4.6-cp311-cp311-macosx_10_9_x86_64.whl",
            "numpy-2.4.6-cp311-cp311-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp311-cp311-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp311-cp311-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp311-cp311-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp311-cp311-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp311-cp311-win32.whl",
            "numpy-2.4.6-cp311-cp311-win_amd64.whl",
            "numpy-2.4.6-cp311-cp311-win_arm64.whl",
            "numpy-2.4.6-cp312-cp312-macosx_10_13_x86_64.whl",
            "numpy-2.4.6-cp312-cp312-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp312-cp312-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp312-cp312-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp312-cp312-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp312-cp312-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp312-cp312-win32.whl",
            "numpy-2.4.6-cp312-cp312-win_amd64.whl",
            "numpy-2.4.6-cp312-cp312-win_arm64.whl",
            "numpy-2.4.6-cp313-cp313-macosx_10_13_x86_64.whl",
            "numpy-2.4.6-cp313-cp313-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp313-cp313-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp313-cp313-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp313-cp313-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp313-cp313-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp313-cp313-win32.whl",
            "numpy-2.4.6-cp313-cp313-win_amd64.whl",
            "numpy-2.4.6-cp313-cp313-win_arm64.whl",
            "numpy-2.4.6-cp313-cp313t-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp313-cp313t-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp313-cp313t-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp313-cp313t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp313-cp313t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp313-cp313t-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp313-cp313t-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp313-cp313t-win32.whl",
            "numpy-2.4.6-cp313-cp313t-win_amd64.whl",
            "numpy-2.4.6-cp313-cp313t-win_arm64.whl",
            "numpy-2.4.6-cp314-cp314-macosx_10_15_x86_64.whl",
            "numpy-2.4.6-cp314-cp314-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp314-cp314-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp314-cp314-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp314-cp314-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp314-cp314-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp314-cp314-win32.whl",
            "numpy-2.4.6-cp314-cp314-win_amd64.whl",
            "numpy-2.4.6-cp314-cp314-win_arm64.whl",
            "numpy-2.4.6-cp314-cp314t-macosx_11_0_arm64.whl",
            "numpy-2.4.6-cp314-cp314t-macosx_14_0_arm64.whl",
            "numpy-2.4.6-cp314-cp314t-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "numpy-2.4.6-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "numpy-2.4.6-cp314-cp314t-win32.whl",
            "numpy-2.4.6-cp314-cp314t-win_amd64.whl",
            "numpy-2.4.6-cp314-cp314t-win_arm64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-macosx_10_15_x86_64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-macosx_11_0_arm64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-macosx_14_0_arm64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-macosx_14_0_x86_64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.4.6-pp311-pypy311_pp73-win_amd64.whl",
            "numpy-2.4.6.tar.gz",
        ),
    ),
    Release(
        "torch==2.15.0",
        "https://pypi.org/pypi/torch/2.15.0/json",
        files=(
            "torch-2.15.0-cp311-cp311-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp311-cp311-win_amd64.whl",
            "torch-2.15.0-cp312-cp312-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp312-cp312-win_amd64.whl",
            "torch-2.15.0-cp313-cp313-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp313-cp313-win_amd64.whl",
            "torch-2.15.0-cp314-cp314-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp314-cp314-win_amd64.whl",
            "torch-2.15.0-cp314-cp314t-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp314-cp314t-win_amd64.whl",
            "torch-2.15.0-cp315-cp315-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp315-cp315-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp315-cp315-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp315-cp315-win_amd64.whl",
            "torch-2.15.0-cp315-cp315t-macosx_14_0_arm64.whl",
            "torch-2.15.0-cp315-cp315t-manylinux_2_28_aarch64.whl",
            "torch-2.15.0-cp315-cp315t-manylinux_2_28_x86_64.whl",
            "torch-2.15.0-cp315-cp315t-win_amd64.whl",
        ),
    ),
    Release(
        "transformers==5.26.0",
        "https://pypi.org/pypi/transformers/5.26.0/json",
        files=(
            "transformers-5.26.0-py3-none-any.whl",
            "transformers-5.26.0.tar.gz",
        ),
    ),
    Release(
        "onnx==1.23.2",
        "https://pypi.org/pypi/onnx/1.23.2/json",
        files=(
            "onnx-1.23.2-cp310-cp310-macosx_13_0_universal2.whl",
            "onnx-1.23.2-cp310-cp310-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.23.2-cp310-cp310-win32.whl",
            "onnx-1.23.2-cp310-cp310-win_amd64.whl",
            "onnx-1.23.2-cp311-cp311-macosx_13_0_universal2.whl",
            "onnx-1.23.2-cp311-cp311-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.23.2-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.23.2-cp311-cp311-win32.whl",
            "onnx-1.23.2-cp311-cp311-win_amd64.whl",
            "onnx-1.23.2-cp311-cp311-win_arm64.whl",
            "onnx-1.23.2-cp312-abi3-macosx_13_0_universal2.whl",
            "onnx-1.23.2-cp312-abi3-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.23.2-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.23.2-cp312-abi3-pyemscripten_2026_0_wasm32.whl",
            "onnx-1.23.2-cp312-abi3-win32.whl",
            "onnx-1.23.2-cp312-abi3-win_amd64.whl",
            "onnx-1.23.2-cp312-abi3-win_arm64.whl",
            "onnx-1.23.2-cp314-cp314t-macosx_13_0_universal2.whl",
            "onnx-1.23.2-cp314-cp314t-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.23.2-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.23.2-cp314-cp314t-win_amd64.whl",
            "onnx-1.23.2-cp314-cp314t-win_arm64.whl",
            "onnx-1.23.2.tar.gz",
        ),
    ),
    Release(
        "onnx-ir==1.1.0",
        "https://pypi.org/pypi/onnx-ir/1.1.0/json",
        files=(
            "onnx_ir-1.1.0-py3-none-any.whl",
            "onnx_ir-1.1.0.tar.gz",
        ),
    ),
    Release(
        "onnxscript==0.7.2",
        "https://pypi.org/pypi/onnxscript/0.7.2/json",
        files=(
            "onnxscript-0.7.2-py3-none-any.whl",
            "onnxscript-0.7.2.tar.gz",
        ),
    ),
    # envs.VLA_LITERT_EXPORT's (those not already above), read 2026-12-09.
    Release(
        "torch==2.14.1",
        "https://pypi.org/pypi/torch/2.14.1/json",
        files=(
            "torch-2.14.1-cp310-cp310-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp310-cp310-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp310-cp310-win_amd64.whl",
            "torch-2.14.1-cp311-cp311-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp311-cp311-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp311-cp311-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp311-cp311-win_amd64.whl",
            "torch-2.14.1-cp312-cp312-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp312-cp312-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp312-cp312-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp312-cp312-win_amd64.whl",
            "torch-2.14.1-cp313-cp313-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp313-cp313-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp313-cp313-win_amd64.whl",
            "torch-2.14.1-cp314-cp314-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp314-cp314-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp314-cp314-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp314-cp314-win_amd64.whl",
            "torch-2.14.1-cp314-cp314t-macosx_14_0_arm64.whl",
            "torch-2.14.1-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "torch-2.14.1-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "torch-2.14.1-cp314-cp314t-win_amd64.whl",
        ),
    ),
    Release(
        "jax==0.12.1",
        "https://pypi.org/pypi/jax/0.12.1/json",
        files=(
            "jax-0.12.1-py3-none-any.whl",
            "jax-0.12.1.tar.gz",
        ),
    ),
    Release(
        "jaxlib==0.12.1",
        "https://pypi.org/pypi/jaxlib/0.12.1/json",
        files=(
            "jaxlib-0.12.1-cp312-cp312-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp312-cp312-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp312-cp312-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.1-cp312-cp312-win_amd64.whl",
            "jaxlib-0.12.1-cp313-cp313-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp313-cp313-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp313-cp313-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.1-cp313-cp313-win_amd64.whl",
            "jaxlib-0.12.1-cp314-cp314-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp314-cp314-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp314-cp314-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.1-cp314-cp314-win_amd64.whl",
            "jaxlib-0.12.1-cp314-cp314t-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp314-cp314t-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp314-cp314t-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.1-cp315-cp315-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp315-cp315-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp315-cp315-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.1-cp315-cp315-win_amd64.whl",
            "jaxlib-0.12.1-cp315-cp315t-macosx_11_0_arm64.whl",
            "jaxlib-0.12.1-cp315-cp315t-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.1-cp315-cp315t-manylinux_2_27_x86_64.whl",
        ),
    ),
    # envs.VLA's and envs.VLA_SIM's (those not already above), read 2026-12-08.
    Release(
        "lerobot==0.7.1",
        "https://pypi.org/pypi/lerobot/0.7.1/json",
        files=(
            "lerobot-0.7.1-py3-none-any.whl",
            "lerobot-0.7.1.tar.gz",
        ),
    ),
    Release(
        "torchvision==0.29.2",
        "https://pypi.org/pypi/torchvision/0.29.2/json",
        files=(
            "torchvision-0.29.2-py3-none-macosx_14_0_arm64.whl",
            "torchvision-0.29.2-py3-none-manylinux_2_28_aarch64.whl",
            "torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl",
            "torchvision-0.29.2-py3-none-win_amd64.whl",
        ),
    ),
    Release(
        "torchcodec==0.17.0",
        "https://pypi.org/pypi/torchcodec/0.17.0/json",
        files=(
            "torchcodec-0.17.0-cp310-cp310-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "torchcodec-0.17.0-cp311-cp311-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "torchcodec-0.17.0-cp311-cp311-win_amd64.whl",
            "torchcodec-0.17.0-cp312-cp312-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "torchcodec-0.17.0-cp312-cp312-win_amd64.whl",
            "torchcodec-0.17.0-cp313-cp313-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "torchcodec-0.17.0-cp313-cp313-win_amd64.whl",
            "torchcodec-0.17.0-cp314-cp314-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "torchcodec-0.17.0-cp314-cp314-win_amd64.whl",
            "torchcodec-0.17.0-cp314-cp314t-macosx_14_0_arm64.whl",
            "torchcodec-0.17.0-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "torchcodec-0.17.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        ),
    ),
    Release(
        "av==15.1.0",
        "https://pypi.org/pypi/av/15.1.0/json",
        files=(
            "av-15.1.0-cp310-cp310-macosx_13_0_arm64.whl",
            "av-15.1.0-cp310-cp310-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp310-cp310-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp310-cp310-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp310-cp310-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp310-cp310-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp310-cp310-win_amd64.whl",
            "av-15.1.0-cp311-cp311-macosx_13_0_arm64.whl",
            "av-15.1.0-cp311-cp311-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp311-cp311-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp311-cp311-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp311-cp311-win_amd64.whl",
            "av-15.1.0-cp312-cp312-macosx_13_0_arm64.whl",
            "av-15.1.0-cp312-cp312-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp312-cp312-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp312-cp312-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp312-cp312-win_amd64.whl",
            "av-15.1.0-cp313-cp313-macosx_13_0_arm64.whl",
            "av-15.1.0-cp313-cp313-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp313-cp313-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp313-cp313-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp313-cp313-win_amd64.whl",
            "av-15.1.0-cp314-cp314-macosx_13_0_arm64.whl",
            "av-15.1.0-cp314-cp314-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp314-cp314-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp314-cp314-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp314-cp314-win_amd64.whl",
            "av-15.1.0-cp314-cp314t-macosx_13_0_arm64.whl",
            "av-15.1.0-cp314-cp314t-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp314-cp314t-win_amd64.whl",
            "av-15.1.0-cp39-cp39-macosx_13_0_arm64.whl",
            "av-15.1.0-cp39-cp39-macosx_13_0_x86_64.whl",
            "av-15.1.0-cp39-cp39-manylinux_2_28_aarch64.whl",
            "av-15.1.0-cp39-cp39-manylinux_2_28_x86_64.whl",
            "av-15.1.0-cp39-cp39-musllinux_1_2_aarch64.whl",
            "av-15.1.0-cp39-cp39-musllinux_1_2_x86_64.whl",
            "av-15.1.0-cp39-cp39-win_amd64.whl",
            "av-15.1.0.tar.gz",
        ),
    ),
    Release(
        "transformers==5.22.2",
        "https://pypi.org/pypi/transformers/5.22.2/json",
        files=(
            "transformers-5.22.2-py3-none-any.whl",
            "transformers-5.22.2.tar.gz",
        ),
    ),
    Release(
        "peft==0.22.0",
        "https://pypi.org/pypi/peft/0.22.0/json",
        files=(
            "peft-0.22.0-py3-none-any.whl",
            "peft-0.22.0.tar.gz",
        ),
    ),
    Release(
        "sentence-transformers==6.3.0",
        "https://pypi.org/pypi/sentence-transformers/6.3.0/json",
        files=("sentence_transformers-6.3.0-py3-none-any.whl",),
    ),
    Release(
        "huggingface-hub==2.8.0",
        "https://pypi.org/pypi/huggingface-hub/2.8.0/json",
        files=("huggingface_hub-2.8.0-py3-none-any.whl",),
    ),
    Release(
        "transformers==5.27.1",
        "https://pypi.org/pypi/transformers/5.27.1/json",
        files=("transformers-5.27.1-py3-none-any.whl",),
    ),
    Release(
        "sentencepiece==0.2.3",
        "https://pypi.org/pypi/sentencepiece/0.2.3/json",
        files=(
            "sentencepiece-0.2.3-cp310-cp310-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp310-cp310-win_amd64.whl",
            "sentencepiece-0.2.3-cp310-cp310-win_arm64.whl",
            "sentencepiece-0.2.3-cp311-cp311-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp311-cp311-win_amd64.whl",
            "sentencepiece-0.2.3-cp311-cp311-win_arm64.whl",
            "sentencepiece-0.2.3-cp312-cp312-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp312-cp312-win_amd64.whl",
            "sentencepiece-0.2.3-cp312-cp312-win_arm64.whl",
            "sentencepiece-0.2.3-cp313-cp313-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp313-cp313-win_amd64.whl",
            "sentencepiece-0.2.3-cp313-cp313-win_arm64.whl",
            "sentencepiece-0.2.3-cp314-cp314-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp314-cp314-win_amd64.whl",
            "sentencepiece-0.2.3-cp314-cp314-win_arm64.whl",
            "sentencepiece-0.2.3-cp314-cp314t-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp314-cp314t-win_amd64.whl",
            "sentencepiece-0.2.3-cp314-cp314t-win_arm64.whl",
            "sentencepiece-0.2.3-cp315-cp315-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp315-cp315-win_amd64.whl",
            "sentencepiece-0.2.3-cp315-cp315-win_arm64.whl",
            "sentencepiece-0.2.3-cp315-cp315t-macosx_11_0_arm64.whl",
            "sentencepiece-0.2.3-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "sentencepiece-0.2.3-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "sentencepiece-0.2.3-cp315-cp315t-win_amd64.whl",
            "sentencepiece-0.2.3-cp315-cp315t-win_arm64.whl",
        ),
    ),
    Release(
        "bitsandbytes==0.51.0",
        "https://pypi.org/pypi/bitsandbytes/0.51.0/json",
        files=(
            "bitsandbytes-0.51.0-py3-none-macosx_14_0_arm64.whl",
            "bitsandbytes-0.51.0-py3-none-manylinux_2_24_aarch64.whl",
            "bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl",
            "bitsandbytes-0.51.0-py3-none-win_amd64.whl",
            "bitsandbytes-0.51.0-py3-none-win_arm64.whl",
        ),
    ),
    Release(
        "accelerate==1.16.0",
        "https://pypi.org/pypi/accelerate/1.16.0/json",
        files=(
            "accelerate-1.16.0-py3-none-any.whl",
            "accelerate-1.16.0.tar.gz",
        ),
    ),
    Release(
        "num2words==0.5.14",
        "https://pypi.org/pypi/num2words/0.5.14/json",
        files=(
            "num2words-0.5.14-py3-none-any.whl",
            "num2words-0.5.14.tar.gz",
        ),
    ),
    Release(
        "huggingface-hub==2.6.0",
        "https://pypi.org/pypi/huggingface-hub/2.6.0/json",
        files=(
            "huggingface_hub-2.6.0-py3-none-any.whl",
            "huggingface_hub-2.6.0.tar.gz",
        ),
    ),
    Release(
        "datasets==5.2.0",
        "https://pypi.org/pypi/datasets/5.2.0/json",
        files=(
            "datasets-5.2.0-py3-none-any.whl",
            "datasets-5.2.0.tar.gz",
        ),
    ),
    Release(
        "pyarrow==26.0.1",
        "https://pypi.org/pypi/pyarrow/26.0.1/json",
        files=(
            "pyarrow-26.0.1-cp311-cp311-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp311-cp311-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp311-cp311-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp311-cp311-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp311-cp311-win_amd64.whl",
            "pyarrow-26.0.1-cp312-cp312-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp312-cp312-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp312-cp312-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp312-cp312-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp312-cp312-win_amd64.whl",
            "pyarrow-26.0.1-cp313-cp313-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp313-cp313-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp313-cp313-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp313-cp313-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp313-cp313-win_amd64.whl",
            "pyarrow-26.0.1-cp314-cp314-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp314-cp314-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp314-cp314-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314-win_amd64.whl",
            "pyarrow-26.0.1-cp314-cp314t-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp314-cp314t-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp314-cp314t-win_amd64.whl",
            "pyarrow-26.0.1-cp315-cp315-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp315-cp315-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp315-cp315-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp315-cp315-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315-win_amd64.whl",
            "pyarrow-26.0.1-cp315-cp315t-macosx_12_0_arm64.whl",
            "pyarrow-26.0.1-cp315-cp315t-macosx_12_0_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315t-manylinux_2_28_aarch64.whl",
            "pyarrow-26.0.1-cp315-cp315t-manylinux_2_28_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "pyarrow-26.0.1-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "pyarrow-26.0.1-cp315-cp315t-win_amd64.whl",
            "pyarrow-26.0.1.tar.gz",
        ),
    ),
    Release(
        "pandas==2.3.3",
        "https://pypi.org/pypi/pandas/2.3.3/json",
        files=(
            "pandas-2.3.3-cp310-cp310-macosx_10_9_x86_64.whl",
            "pandas-2.3.3-cp310-cp310-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp310-cp310-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp310-cp310-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp310-cp310-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp310-cp310-win_amd64.whl",
            "pandas-2.3.3-cp311-cp311-macosx_10_9_x86_64.whl",
            "pandas-2.3.3-cp311-cp311-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp311-cp311-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp311-cp311-win_amd64.whl",
            "pandas-2.3.3-cp312-cp312-macosx_10_13_x86_64.whl",
            "pandas-2.3.3-cp312-cp312-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp312-cp312-win_amd64.whl",
            "pandas-2.3.3-cp313-cp313-macosx_10_13_x86_64.whl",
            "pandas-2.3.3-cp313-cp313-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp313-cp313-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp313-cp313-win_amd64.whl",
            "pandas-2.3.3-cp313-cp313t-macosx_10_13_x86_64.whl",
            "pandas-2.3.3-cp313-cp313t-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp313-cp313t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp313-cp313t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp313-cp313t-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp313-cp313t-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp314-cp314-macosx_10_13_x86_64.whl",
            "pandas-2.3.3-cp314-cp314-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp314-cp314-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp314-cp314-win_amd64.whl",
            "pandas-2.3.3-cp314-cp314t-macosx_10_13_x86_64.whl",
            "pandas-2.3.3-cp314-cp314t-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp314-cp314t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp314-cp314t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp39-cp39-macosx_10_9_x86_64.whl",
            "pandas-2.3.3-cp39-cp39-macosx_11_0_arm64.whl",
            "pandas-2.3.3-cp39-cp39-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-2.3.3-cp39-cp39-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-2.3.3-cp39-cp39-musllinux_1_2_aarch64.whl",
            "pandas-2.3.3-cp39-cp39-musllinux_1_2_x86_64.whl",
            "pandas-2.3.3-cp39-cp39-win_amd64.whl",
            "pandas-2.3.3.tar.gz",
        ),
    ),
    Release(
        "numpy==2.2.6",
        "https://pypi.org/pypi/numpy/2.2.6/json",
        files=(
            "numpy-2.2.6-cp310-cp310-macosx_10_9_x86_64.whl",
            "numpy-2.2.6-cp310-cp310-macosx_11_0_arm64.whl",
            "numpy-2.2.6-cp310-cp310-macosx_14_0_arm64.whl",
            "numpy-2.2.6-cp310-cp310-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-cp310-cp310-musllinux_1_2_aarch64.whl",
            "numpy-2.2.6-cp310-cp310-musllinux_1_2_x86_64.whl",
            "numpy-2.2.6-cp310-cp310-win32.whl",
            "numpy-2.2.6-cp310-cp310-win_amd64.whl",
            "numpy-2.2.6-cp311-cp311-macosx_10_9_x86_64.whl",
            "numpy-2.2.6-cp311-cp311-macosx_11_0_arm64.whl",
            "numpy-2.2.6-cp311-cp311-macosx_14_0_arm64.whl",
            "numpy-2.2.6-cp311-cp311-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.2.6-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-cp311-cp311-musllinux_1_2_aarch64.whl",
            "numpy-2.2.6-cp311-cp311-musllinux_1_2_x86_64.whl",
            "numpy-2.2.6-cp311-cp311-win32.whl",
            "numpy-2.2.6-cp311-cp311-win_amd64.whl",
            "numpy-2.2.6-cp312-cp312-macosx_10_13_x86_64.whl",
            "numpy-2.2.6-cp312-cp312-macosx_11_0_arm64.whl",
            "numpy-2.2.6-cp312-cp312-macosx_14_0_arm64.whl",
            "numpy-2.2.6-cp312-cp312-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-cp312-cp312-musllinux_1_2_aarch64.whl",
            "numpy-2.2.6-cp312-cp312-musllinux_1_2_x86_64.whl",
            "numpy-2.2.6-cp312-cp312-win32.whl",
            "numpy-2.2.6-cp312-cp312-win_amd64.whl",
            "numpy-2.2.6-cp313-cp313-macosx_10_13_x86_64.whl",
            "numpy-2.2.6-cp313-cp313-macosx_11_0_arm64.whl",
            "numpy-2.2.6-cp313-cp313-macosx_14_0_arm64.whl",
            "numpy-2.2.6-cp313-cp313-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-cp313-cp313-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.2.6-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-cp313-cp313-musllinux_1_2_aarch64.whl",
            "numpy-2.2.6-cp313-cp313-musllinux_1_2_x86_64.whl",
            "numpy-2.2.6-cp313-cp313-win32.whl",
            "numpy-2.2.6-cp313-cp313-win_amd64.whl",
            "numpy-2.2.6-cp313-cp313t-macosx_10_13_x86_64.whl",
            "numpy-2.2.6-cp313-cp313t-macosx_11_0_arm64.whl",
            "numpy-2.2.6-cp313-cp313t-macosx_14_0_arm64.whl",
            "numpy-2.2.6-cp313-cp313t-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-cp313-cp313t-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
            "numpy-2.2.6-cp313-cp313t-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-cp313-cp313t-musllinux_1_2_aarch64.whl",
            "numpy-2.2.6-cp313-cp313t-musllinux_1_2_x86_64.whl",
            "numpy-2.2.6-cp313-cp313t-win32.whl",
            "numpy-2.2.6-cp313-cp313t-win_amd64.whl",
            "numpy-2.2.6-pp310-pypy310_pp73-macosx_10_15_x86_64.whl",
            "numpy-2.2.6-pp310-pypy310_pp73-macosx_14_0_x86_64.whl",
            "numpy-2.2.6-pp310-pypy310_pp73-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "numpy-2.2.6-pp310-pypy310_pp73-win_amd64.whl",
            "numpy-2.2.6.tar.gz",
        ),
    ),
    Release(
        "draccus==0.11.6",
        "https://pypi.org/pypi/draccus/0.11.6/json",
        files=(
            "draccus-0.11.6-py3-none-any.whl",
            "draccus-0.11.6.tar.gz",
        ),
    ),
    Release(
        "pillow==13.0.0",
        "https://pypi.org/pypi/pillow/13.0.0/json",
        files=(
            "pillow-13.0.0-cp311-cp311-macosx_10_10_x86_64.whl",
            "pillow-13.0.0-cp311-cp311-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp311-cp311-win32.whl",
            "pillow-13.0.0-cp311-cp311-win_amd64.whl",
            "pillow-13.0.0-cp311-cp311-win_arm64.whl",
            "pillow-13.0.0-cp312-cp312-macosx_10_13_x86_64.whl",
            "pillow-13.0.0-cp312-cp312-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp312-cp312-win32.whl",
            "pillow-13.0.0-cp312-cp312-win_amd64.whl",
            "pillow-13.0.0-cp312-cp312-win_arm64.whl",
            "pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl",
            "pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-13.0.0-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-13.0.0-cp313-cp313-macosx_10_13_x86_64.whl",
            "pillow-13.0.0-cp313-cp313-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp313-cp313-win32.whl",
            "pillow-13.0.0-cp313-cp313-win_amd64.whl",
            "pillow-13.0.0-cp313-cp313-win_arm64.whl",
            "pillow-13.0.0-cp314-cp314-ios_13_0_arm64_iphoneos.whl",
            "pillow-13.0.0-cp314-cp314-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-13.0.0-cp314-cp314-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-13.0.0-cp314-cp314-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-cp314-cp314-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp314-cp314-win32.whl",
            "pillow-13.0.0-cp314-cp314-win_amd64.whl",
            "pillow-13.0.0-cp314-cp314-win_arm64.whl",
            "pillow-13.0.0-cp314-cp314t-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-cp314-cp314t-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp314-cp314t-win32.whl",
            "pillow-13.0.0-cp314-cp314t-win_amd64.whl",
            "pillow-13.0.0-cp314-cp314t-win_arm64.whl",
            "pillow-13.0.0-cp315-cp315-ios_13_0_arm64_iphoneos.whl",
            "pillow-13.0.0-cp315-cp315-ios_13_0_arm64_iphonesimulator.whl",
            "pillow-13.0.0-cp315-cp315-ios_13_0_x86_64_iphonesimulator.whl",
            "pillow-13.0.0-cp315-cp315-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-cp315-cp315-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp315-cp315-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp315-cp315-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp315-cp315-win32.whl",
            "pillow-13.0.0-cp315-cp315-win_amd64.whl",
            "pillow-13.0.0-cp315-cp315-win_arm64.whl",
            "pillow-13.0.0-cp315-cp315t-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-cp315-cp315t-macosx_11_0_arm64.whl",
            "pillow-13.0.0-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "pillow-13.0.0-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "pillow-13.0.0-cp315-cp315t-win32.whl",
            "pillow-13.0.0-cp315-cp315t-win_amd64.whl",
            "pillow-13.0.0-cp315-cp315t-win_arm64.whl",
            "pillow-13.0.0-pp311-pypy311_pp80-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-pp311-pypy311_pp80-macosx_11_0_arm64.whl",
            "pillow-13.0.0-pp311-pypy311_pp80-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-pp311-pypy311_pp80-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-pp311-pypy311_pp80-win_amd64.whl",
            "pillow-13.0.0-pp312-pypy312_pp80-macosx_10_15_x86_64.whl",
            "pillow-13.0.0-pp312-pypy312_pp80-macosx_11_0_arm64.whl",
            "pillow-13.0.0-pp312-pypy312_pp80-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "pillow-13.0.0-pp312-pypy312_pp80-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "pillow-13.0.0-pp312-pypy312_pp80-win_amd64.whl",
            "pillow-13.0.0.tar.gz",
        ),
    ),
    Release(
        "onnx-ir==1.2.0",
        "https://pypi.org/pypi/onnx-ir/1.2.0/json",
        files=(
            "onnx_ir-1.2.0-py3-none-any.whl",
            "onnx_ir-1.2.0.tar.gz",
        ),
    ),
    Release(
        "hf-libero==0.1.6",
        "https://pypi.org/pypi/hf-libero/0.1.6/json",
        requires=(
            "robosuite==1.4.0",
            "bddl==1.0.1",
        ),
        files=(
            "hf_libero-0.1.6-py3-none-any.whl",
            "hf_libero-0.1.6.tar.gz",
        ),
    ),
    Release(
        "mujoco==3.3.7",
        "https://pypi.org/pypi/mujoco/3.3.7/json",
        files=(
            "mujoco-3.3.7-cp310-cp310-macosx_10_16_x86_64.whl",
            "mujoco-3.3.7-cp310-cp310-macosx_11_0_arm64.whl",
            "mujoco-3.3.7-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "mujoco-3.3.7-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "mujoco-3.3.7-cp310-cp310-win_amd64.whl",
            "mujoco-3.3.7-cp311-cp311-macosx_10_16_x86_64.whl",
            "mujoco-3.3.7-cp311-cp311-macosx_11_0_arm64.whl",
            "mujoco-3.3.7-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "mujoco-3.3.7-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "mujoco-3.3.7-cp311-cp311-win_amd64.whl",
            "mujoco-3.3.7-cp312-cp312-macosx_10_16_x86_64.whl",
            "mujoco-3.3.7-cp312-cp312-macosx_11_0_arm64.whl",
            "mujoco-3.3.7-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "mujoco-3.3.7-cp312-cp312-win_amd64.whl",
            "mujoco-3.3.7-cp313-cp313-macosx_10_16_x86_64.whl",
            "mujoco-3.3.7-cp313-cp313-macosx_11_0_arm64.whl",
            "mujoco-3.3.7-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "mujoco-3.3.7-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "mujoco-3.3.7-cp313-cp313-win_amd64.whl",
            "mujoco-3.3.7-cp39-cp39-macosx_10_16_x86_64.whl",
            "mujoco-3.3.7-cp39-cp39-macosx_11_0_arm64.whl",
            "mujoco-3.3.7-cp39-cp39-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "mujoco-3.3.7-cp39-cp39-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "mujoco-3.3.7-cp39-cp39-win_amd64.whl",
            "mujoco-3.3.7.tar.gz",
        ),
    ),
    Release(
        "robosuite==1.4.0",
        "https://pypi.org/pypi/robosuite/1.4.0/json",
        files=(
            "robosuite-1.4.0-py3-none-any.whl",
            "robosuite-1.4.0.tar.gz",
        ),
    ),
    Release(
        "scipy==1.18.1",
        "https://pypi.org/pypi/scipy/1.18.1/json",
        files=(
            "scipy-1.18.1-cp312-cp312-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp312-cp312-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp312-cp312-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp312-cp312-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp312-cp312-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp312-cp312-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp312-cp312-win_amd64.whl",
            "scipy-1.18.1-cp312-cp312-win_arm64.whl",
            "scipy-1.18.1-cp313-cp313-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp313-cp313-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp313-cp313-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp313-cp313-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp313-cp313-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp313-cp313-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp313-cp313-win_amd64.whl",
            "scipy-1.18.1-cp313-cp313-win_arm64.whl",
            "scipy-1.18.1-cp314-cp314-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp314-cp314-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp314-cp314-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp314-cp314-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp314-cp314-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp314-cp314-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp314-cp314-win_amd64.whl",
            "scipy-1.18.1-cp314-cp314-win_arm64.whl",
            "scipy-1.18.1-cp314-cp314t-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp314-cp314t-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp314-cp314t-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp314-cp314t-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp314-cp314t-win_amd64.whl",
            "scipy-1.18.1-cp314-cp314t-win_arm64.whl",
            "scipy-1.18.1-cp315-cp315-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp315-cp315-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp315-cp315-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp315-cp315-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp315-cp315-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp315-cp315-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp315-cp315-win_amd64.whl",
            "scipy-1.18.1-cp315-cp315-win_arm64.whl",
            "scipy-1.18.1-cp315-cp315t-macosx_10_15_x86_64.whl",
            "scipy-1.18.1-cp315-cp315t-macosx_12_0_arm64.whl",
            "scipy-1.18.1-cp315-cp315t-macosx_14_0_arm64.whl",
            "scipy-1.18.1-cp315-cp315t-macosx_14_0_x86_64.whl",
            "scipy-1.18.1-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "scipy-1.18.1-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "scipy-1.18.1-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "scipy-1.18.1-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "scipy-1.18.1-cp315-cp315t-win_amd64.whl",
            "scipy-1.18.1-cp315-cp315t-win_arm64.whl",
            "scipy-1.18.1.tar.gz",
        ),
    ),
    # envs.VLA_GROOT's (those not already above), read 2026-12-11.
    Release(
        "diffusers==0.39.0",
        "https://pypi.org/pypi/diffusers/0.39.0/json",
        files=("diffusers-0.39.0-py3-none-any.whl", "diffusers-0.39.0.tar.gz"),
    ),
    Release(
        "dm-tree==0.1.10",
        "https://pypi.org/pypi/dm-tree/0.1.10/json",
        files=(
            "dm_tree-0.1.10-cp310-cp310-macosx_10_9_universal2.whl",
            "dm_tree-0.1.10-cp310-cp310-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp310-cp310-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp310-cp310-win_amd64.whl",
            "dm_tree-0.1.10-cp311-cp311-macosx_10_9_universal2.whl",
            "dm_tree-0.1.10-cp311-cp311-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp311-cp311-win_amd64.whl",
            "dm_tree-0.1.10-cp312-cp312-macosx_10_13_universal2.whl",
            "dm_tree-0.1.10-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp312-cp312-win_amd64.whl",
            "dm_tree-0.1.10-cp313-cp313-macosx_10_13_universal2.whl",
            "dm_tree-0.1.10-cp313-cp313-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp313-cp313t-macosx_10_13_universal2.whl",
            "dm_tree-0.1.10-cp313-cp313t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp313-cp313t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp313-cp313-win_amd64.whl",
            "dm_tree-0.1.10-cp314-cp314-macosx_10_15_universal2.whl",
            "dm_tree-0.1.10-cp314-cp314-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp314-cp314t-macosx_10_15_universal2.whl",
            "dm_tree-0.1.10-cp314-cp314t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "dm_tree-0.1.10-cp314-cp314t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "dm_tree-0.1.10-cp314-cp314-win_amd64.whl",
            "dm_tree-0.1.10.tar.gz",
        ),
    ),
    Release(
        "bddl==1.0.1",
        "https://pypi.org/pypi/bddl/1.0.1/json",
        files=("bddl-1.0.1.tar.gz",),
        source_build_on=linux_x86_64_or_aarch64,
        source_build=(
            "it is published as a source distribution only, and hf-libero 0.1.6 requires "
            "exactly this version"
        ),
    ),
    # Read 2026-12-22, for the environments moved that day.
    Release(
        "onnx==1.24.0",
        "https://pypi.org/pypi/onnx/1.24.0/json",
        files=(
            "onnx-1.24.0-cp311-cp311-macosx_13_0_universal2.whl",
            "onnx-1.24.0-cp311-cp311-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.24.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.24.0-cp311-cp311-win32.whl",
            "onnx-1.24.0-cp311-cp311-win_amd64.whl",
            "onnx-1.24.0-cp311-cp311-win_arm64.whl",
            "onnx-1.24.0-cp312-abi3-macosx_13_0_universal2.whl",
            "onnx-1.24.0-cp312-abi3-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.24.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.24.0-cp312-abi3-pyemscripten_2026_0_wasm32.whl",
            "onnx-1.24.0-cp312-abi3-win32.whl",
            "onnx-1.24.0-cp312-abi3-win_amd64.whl",
            "onnx-1.24.0-cp312-abi3-win_arm64.whl",
            "onnx-1.24.0-cp314-cp314t-macosx_13_0_universal2.whl",
            "onnx-1.24.0-cp314-cp314t-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.24.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.24.0-cp314-cp314t-win_amd64.whl",
            "onnx-1.24.0-cp314-cp314t-win_arm64.whl",
            "onnx-1.24.0-cp315-cp315t-macosx_13_0_universal2.whl",
            "onnx-1.24.0-cp315-cp315t-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl",
            "onnx-1.24.0-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "onnx-1.24.0-cp315-cp315t-win_amd64.whl",
            "onnx-1.24.0-cp315-cp315t-win_arm64.whl",
        ),
    ),
    Release(
        "jaxlib==0.12.2",
        "https://pypi.org/pypi/jaxlib/0.12.2/json",
        files=(
            "jaxlib-0.12.2-cp312-cp312-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp312-cp312-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp312-cp312-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.2-cp312-cp312-win_amd64.whl",
            "jaxlib-0.12.2-cp313-cp313-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp313-cp313-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp313-cp313-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.2-cp313-cp313-win_amd64.whl",
            "jaxlib-0.12.2-cp314-cp314-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp314-cp314-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp314-cp314-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.2-cp314-cp314-win_amd64.whl",
            "jaxlib-0.12.2-cp314-cp314t-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp314-cp314t-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp314-cp314t-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.2-cp315-cp315-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp315-cp315-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp315-cp315-manylinux_2_27_x86_64.whl",
            "jaxlib-0.12.2-cp315-cp315-win_amd64.whl",
            "jaxlib-0.12.2-cp315-cp315t-macosx_11_0_arm64.whl",
            "jaxlib-0.12.2-cp315-cp315t-manylinux_2_27_aarch64.whl",
            "jaxlib-0.12.2-cp315-cp315t-manylinux_2_27_x86_64.whl",
        ),
    ),
    Release(
        "jax==0.12.2",
        "https://pypi.org/pypi/jax/0.12.2/json",
        files=("jax-0.12.2-py3-none-any.whl",),
    ),
    Release(
        "numpy==2.5.5",
        "https://pypi.org/pypi/numpy/2.5.5/json",
        files=(
            "numpy-2.5.5-cp312-cp312-macosx_10_13_x86_64.whl",
            "numpy-2.5.5-cp312-cp312-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp312-cp312-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp312-cp312-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp312-cp312-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp312-cp312-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp312-cp312-win32.whl",
            "numpy-2.5.5-cp312-cp312-win_amd64.whl",
            "numpy-2.5.5-cp312-cp312-win_arm64.whl",
            "numpy-2.5.5-cp313-cp313-macosx_10_13_x86_64.whl",
            "numpy-2.5.5-cp313-cp313-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp313-cp313-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp313-cp313-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp313-cp313-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp313-cp313-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp313-cp313-win32.whl",
            "numpy-2.5.5-cp313-cp313-win_amd64.whl",
            "numpy-2.5.5-cp313-cp313-win_arm64.whl",
            "numpy-2.5.5-cp314-cp314-macosx_10_15_x86_64.whl",
            "numpy-2.5.5-cp314-cp314-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp314-cp314-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp314-cp314-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp314-cp314-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp314-cp314-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp314-cp314-win32.whl",
            "numpy-2.5.5-cp314-cp314-win_amd64.whl",
            "numpy-2.5.5-cp314-cp314-win_arm64.whl",
            "numpy-2.5.5-cp314-cp314t-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp314-cp314t-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp314-cp314t-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp314-cp314t-win32.whl",
            "numpy-2.5.5-cp314-cp314t-win_amd64.whl",
            "numpy-2.5.5-cp314-cp314t-win_arm64.whl",
            "numpy-2.5.5-cp315-cp315-macosx_10_15_x86_64.whl",
            "numpy-2.5.5-cp315-cp315-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp315-cp315-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp315-cp315-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp315-cp315-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp315-cp315-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp315-cp315-win32.whl",
            "numpy-2.5.5-cp315-cp315-win_amd64.whl",
            "numpy-2.5.5-cp315-cp315-win_arm64.whl",
            "numpy-2.5.5-cp315-cp315t-macosx_10_15_x86_64.whl",
            "numpy-2.5.5-cp315-cp315t-macosx_11_0_arm64.whl",
            "numpy-2.5.5-cp315-cp315t-macosx_14_0_arm64.whl",
            "numpy-2.5.5-cp315-cp315t-macosx_14_0_x86_64.whl",
            "numpy-2.5.5-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "numpy-2.5.5-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "numpy-2.5.5-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "numpy-2.5.5-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "numpy-2.5.5-cp315-cp315t-win32.whl",
            "numpy-2.5.5-cp315-cp315t-win_amd64.whl",
            "numpy-2.5.5-cp315-cp315t-win_arm64.whl",
        ),
    ),
    Release(
        "pandas==3.1.2",
        "https://pypi.org/pypi/pandas/3.1.2/json",
        files=(
            "pandas-3.1.2-cp311-cp311-macosx_10_9_x86_64.whl",
            "pandas-3.1.2-cp311-cp311-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp311-cp311-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp311-cp311-win_amd64.whl",
            "pandas-3.1.2-cp311-cp311-win_arm64.whl",
            "pandas-3.1.2-cp312-cp312-macosx_10_13_x86_64.whl",
            "pandas-3.1.2-cp312-cp312-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp312-cp312-pyemscripten_2024_0_wasm32.whl",
            "pandas-3.1.2-cp312-cp312-win_amd64.whl",
            "pandas-3.1.2-cp312-cp312-win_arm64.whl",
            "pandas-3.1.2-cp313-cp313-macosx_10_13_x86_64.whl",
            "pandas-3.1.2-cp313-cp313-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp313-cp313-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp313-cp313-win_amd64.whl",
            "pandas-3.1.2-cp313-cp313-win_arm64.whl",
            "pandas-3.1.2-cp314-cp314-macosx_10_15_x86_64.whl",
            "pandas-3.1.2-cp314-cp314-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp314-cp314-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp314-cp314-win_amd64.whl",
            "pandas-3.1.2-cp314-cp314-win_arm64.whl",
            "pandas-3.1.2-cp314-cp314t-macosx_10_15_x86_64.whl",
            "pandas-3.1.2-cp314-cp314t-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp314-cp314t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp314-cp314t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp314-cp314t-win_amd64.whl",
            "pandas-3.1.2-cp314-cp314t-win_arm64.whl",
            "pandas-3.1.2-cp315-cp315-macosx_10_15_x86_64.whl",
            "pandas-3.1.2-cp315-cp315-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp315-cp315-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp315-cp315-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp315-cp315-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp315-cp315-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp315-cp315-win_amd64.whl",
            "pandas-3.1.2-cp315-cp315-win_arm64.whl",
            "pandas-3.1.2-cp315-cp315t-macosx_10_15_x86_64.whl",
            "pandas-3.1.2-cp315-cp315t-macosx_11_0_arm64.whl",
            "pandas-3.1.2-cp315-cp315t-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl",
            "pandas-3.1.2-cp315-cp315t-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
            "pandas-3.1.2-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "pandas-3.1.2-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "pandas-3.1.2-cp315-cp315t-win_amd64.whl",
            "pandas-3.1.2-cp315-cp315t-win_arm64.whl",
        ),
    ),
    Release(
        "pyarrow==27.0.0",
        "https://pypi.org/pypi/pyarrow/27.0.0/json",
        files=(
            "pyarrow-27.0.0-cp311-cp311-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp311-cp311-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp311-cp311-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp311-cp311-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp311-cp311-win_amd64.whl",
            "pyarrow-27.0.0-cp312-cp312-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp312-cp312-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp312-cp312-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp312-cp312-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp312-cp312-win_amd64.whl",
            "pyarrow-27.0.0-cp313-cp313-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp313-cp313-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp313-cp313-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp313-cp313-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp313-cp313-win_amd64.whl",
            "pyarrow-27.0.0-cp314-cp314-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp314-cp314-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp314-cp314-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314-win_amd64.whl",
            "pyarrow-27.0.0-cp314-cp314t-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp314-cp314t-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314t-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp314-cp314t-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp314-cp314t-win_amd64.whl",
            "pyarrow-27.0.0-cp315-cp315-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp315-cp315-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp315-cp315-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp315-cp315-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315-win_amd64.whl",
            "pyarrow-27.0.0-cp315-cp315t-macosx_12_0_arm64.whl",
            "pyarrow-27.0.0-cp315-cp315t-macosx_12_0_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315t-manylinux_2_28_aarch64.whl",
            "pyarrow-27.0.0-cp315-cp315t-manylinux_2_28_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315t-musllinux_1_2_aarch64.whl",
            "pyarrow-27.0.0-cp315-cp315t-musllinux_1_2_x86_64.whl",
            "pyarrow-27.0.0-cp315-cp315t-win_amd64.whl",
        ),
    ),
    Release(
        "torch==2.16.0",
        "https://pypi.org/pypi/torch/2.16.0/json",
        files=(
            "torch-2.16.0-cp311-cp311-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp311-cp311-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp311-cp311-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp311-cp311-win_amd64.whl",
            "torch-2.16.0-cp312-cp312-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp312-cp312-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp312-cp312-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp312-cp312-win_amd64.whl",
            "torch-2.16.0-cp313-cp313-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp313-cp313-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp313-cp313-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp313-cp313-win_amd64.whl",
            "torch-2.16.0-cp314-cp314-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp314-cp314-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp314-cp314-win_amd64.whl",
            "torch-2.16.0-cp314-cp314t-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp314-cp314t-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp314-cp314t-win_amd64.whl",
            "torch-2.16.0-cp315-cp315-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp315-cp315-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp315-cp315-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp315-cp315-win_amd64.whl",
            "torch-2.16.0-cp315-cp315t-macosx_14_0_arm64.whl",
            "torch-2.16.0-cp315-cp315t-manylinux_2_28_aarch64.whl",
            "torch-2.16.0-cp315-cp315t-manylinux_2_28_x86_64.whl",
            "torch-2.16.0-cp315-cp315t-win_amd64.whl",
        ),
    ),
    Release(
        "flatbuffers==26.12.11",
        "https://pypi.org/pypi/flatbuffers/26.12.11/json",
        files=("flatbuffers-26.12.11-py3-none-any.whl",),
    ),
    Release(
        "protobuf==7.37.1",
        "https://pypi.org/pypi/protobuf/7.37.1/json",
        files=(
            "protobuf-7.37.1-cp310-abi3-macosx_10_9_universal2.whl",
            "protobuf-7.37.1-cp310-abi3-manylinux2014_aarch64.whl",
            "protobuf-7.37.1-cp310-abi3-manylinux2014_s390x.whl",
            "protobuf-7.37.1-cp310-abi3-manylinux2014_x86_64.whl",
            "protobuf-7.37.1-cp310-abi3-win32.whl",
            "protobuf-7.37.1-cp310-abi3-win_amd64.whl",
            "protobuf-7.37.1-py3-none-any.whl",
        ),
    ),
    Release(
        "ai-edge-litert-sdk-qualcomm-nightly==2.6.0.dev20261221",
        "https://pypi.org/pypi/ai-edge-litert-sdk-qualcomm-nightly/2.6.0.dev20261221/json",
        files=("ai_edge_litert_sdk_qualcomm_nightly-2.6.0.dev20261221.tar.gz",),
        source_build_on=linux_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads QAIRT "
            "2.53.0.261127 from Qualcomm's software center and LiteRT's 2026-12-21 nightly "
            "compiler plugin while it builds"
        ),
    ),
    Release(
        "litert-converter==0.7.0",
        "https://pypi.org/pypi/litert-converter/0.7.0/json",
        files=(
            "litert_converter-0.7.0-cp311-cp311-macosx_12_0_arm64.whl",
            "litert_converter-0.7.0-cp311-cp311-manylinux_2_27_x86_64.whl",
            "litert_converter-0.7.0-cp312-cp312-macosx_12_0_arm64.whl",
            "litert_converter-0.7.0-cp312-cp312-manylinux_2_27_x86_64.whl",
            "litert_converter-0.7.0-cp313-cp313-macosx_12_0_arm64.whl",
            "litert_converter-0.7.0-cp313-cp313-manylinux_2_27_x86_64.whl",
            "litert_converter-0.7.0-cp314-cp314-macosx_12_0_arm64.whl",
            "litert_converter-0.7.0-cp314-cp314-manylinux_2_27_x86_64.whl",
        ),
    ),
    Release(
        "litert-quantizer-nightly==0.14.0.dev20261222",
        "https://pypi.org/pypi/litert-quantizer-nightly/0.14.0.dev20261222/json",
        files=("litert_quantizer_nightly-0.14.0.dev20261222-py3-none-any.whl",),
    ),
    Release(
        "ai-edge-litert-nightly==2.6.0.dev20261221",
        "https://pypi.org/pypi/ai-edge-litert-nightly/2.6.0.dev20261221/json",
        files=(
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp311-cp311-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp311-cp311-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp311-cp311-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp311-cp311-win_amd64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp311-cp311-win_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp312-cp312-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp312-cp312-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp312-cp312-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp312-cp312-win_amd64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp312-cp312-win_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp313-cp313-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp313-cp313-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp313-cp313-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp313-cp313-win_amd64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp313-cp313-win_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp314-cp314-macosx_12_0_arm64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp314-cp314-manylinux_2_27_aarch64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp314-cp314-manylinux_2_27_x86_64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp314-cp314-win_amd64.whl",
            "ai_edge_litert_nightly-2.6.0.dev20261221-cp314-cp314-win_arm64.whl",
        ),
    ),
    Release(
        "litert-lm-builder-nightly==0.22.0.dev20261221",
        "https://pypi.org/pypi/litert-lm-builder-nightly/0.22.0.dev20261221/json",
        files=("litert_lm_builder_nightly-0.22.0.dev20261221-py3-none-any.whl",),
    ),
    Release(
        "litert-torch-nightly==0.12.0.dev20261221",
        "https://pypi.org/pypi/litert-torch-nightly/0.12.0.dev20261221/json",
        files=("litert_torch_nightly-0.12.0.dev20261221-py3-none-any.whl",),
    ),
    Release(
        "ai-edge-litert-sdk-qualcomm==2.5.0",
        "https://pypi.org/pypi/ai-edge-litert-sdk-qualcomm/2.5.0/json",
        files=("ai_edge_litert_sdk_qualcomm-2.5.0.tar.gz",),
        source_build_on=linux_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads QAIRT "
            "2.53.0.261127 from Qualcomm's software center and LiteRT's 2.5.0 compiler plugin "
            "while it builds"
        ),
    ),
    Release(
        "ai-edge-litert==2.5.0",
        "https://pypi.org/pypi/ai-edge-litert/2.5.0/json",
        files=(
            "ai_edge_litert-2.5.0-cp311-cp311-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.5.0-cp311-cp311-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.5.0-cp311-cp311-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.5.0-cp311-cp311-win_amd64.whl",
            "ai_edge_litert-2.5.0-cp311-cp311-win_arm64.whl",
            "ai_edge_litert-2.5.0-cp312-cp312-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.5.0-cp312-cp312-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.5.0-cp312-cp312-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.5.0-cp312-cp312-win_amd64.whl",
            "ai_edge_litert-2.5.0-cp312-cp312-win_arm64.whl",
            "ai_edge_litert-2.5.0-cp313-cp313-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.5.0-cp313-cp313-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.5.0-cp313-cp313-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.5.0-cp313-cp313-win_amd64.whl",
            "ai_edge_litert-2.5.0-cp313-cp313-win_arm64.whl",
            "ai_edge_litert-2.5.0-cp314-cp314-macosx_12_0_arm64.whl",
            "ai_edge_litert-2.5.0-cp314-cp314-manylinux_2_27_aarch64.whl",
            "ai_edge_litert-2.5.0-cp314-cp314-manylinux_2_27_x86_64.whl",
            "ai_edge_litert-2.5.0-cp314-cp314-win_amd64.whl",
            "ai_edge_litert-2.5.0-cp314-cp314-win_arm64.whl",
        ),
    ),
    Release(
        "ai-edge-litert-sdk-intel==2.5.0",
        "https://pypi.org/pypi/ai-edge-litert-sdk-intel/2.5.0/json",
        requires=("openvino==2026.5.0",),
        files=("ai_edge_litert_sdk_intel-2.5.0.tar.gz",),
        source_build_on=windows_x86_64,
        source_build=(
            "it is published as a source distribution only, and its setup.py downloads "
            "OpenVINO 2026.5.0's Windows archive for the NPU compiler DLLs and LiteRT's 2.5.0 "
            "Intel compiler plugin while it builds"
        ),
    ),
    Release(
        "openvino==2026.5.0",
        "https://pypi.org/pypi/openvino/2026.5.0/json",
        files=(
            "openvino-2026.5.0-23836-cp311-cp311-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp311-cp311-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp311-cp311-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp311-cp311-win_amd64.whl",
            "openvino-2026.5.0-23836-cp312-cp312-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp312-cp312-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp312-cp312-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp312-cp312-win_amd64.whl",
            "openvino-2026.5.0-23836-cp313-cp313-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp313-cp313-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp313-cp313-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp313-cp313-win_amd64.whl",
            "openvino-2026.5.0-23836-cp314-cp314-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp314-cp314-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp314-cp314-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp314-cp314-win_amd64.whl",
            "openvino-2026.5.0-23836-cp314-cp314t-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp314-cp314t-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp314-cp314t-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp314-cp314t-win_amd64.whl",
            "openvino-2026.5.0-23836-cp315-cp315-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp315-cp315-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp315-cp315-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp315-cp315-win_amd64.whl",
            "openvino-2026.5.0-23836-cp315-cp315t-macosx_11_0_arm64.whl",
            "openvino-2026.5.0-23836-cp315-cp315t-manylinux_2_28_x86_64.whl",
            "openvino-2026.5.0-23836-cp315-cp315t-manylinux_2_35_aarch64.whl",
            "openvino-2026.5.0-23836-cp315-cp315t-win_amd64.whl",
        ),
    ),
    Release(
        "openvino-telemetry==2026.5.1",
        "https://pypi.org/pypi/openvino-telemetry/2026.5.1/json",
        files=(
            "openvino_telemetry-2026.5.1-py3-none-any.whl",
            "openvino_telemetry-2026.5.1.tar.gz",
        ),
    ),
    Release(
        "ml-dtypes==0.7.0",
        "https://pypi.org/pypi/ml-dtypes/0.7.0/json",
        files=(
            "ml_dtypes-0.7.0-cp310-cp310-macosx_10_9_universal2.whl",
            "ml_dtypes-0.7.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp310-cp310-win_amd64.whl",
            "ml_dtypes-0.7.0-cp311-cp311-macosx_10_9_universal2.whl",
            "ml_dtypes-0.7.0-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp311-cp311-win_amd64.whl",
            "ml_dtypes-0.7.0-cp311-cp311-win_arm64.whl",
            "ml_dtypes-0.7.0-cp312-cp312-macosx_10_13_universal2.whl",
            "ml_dtypes-0.7.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp312-cp312-win_amd64.whl",
            "ml_dtypes-0.7.0-cp312-cp312-win_arm64.whl",
            "ml_dtypes-0.7.0-cp313-cp313-macosx_10_13_universal2.whl",
            "ml_dtypes-0.7.0-cp313-cp313-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp313-cp313-win_amd64.whl",
            "ml_dtypes-0.7.0-cp313-cp313-win_arm64.whl",
            "ml_dtypes-0.7.0-cp314-cp314-macosx_10_15_universal2.whl",
            "ml_dtypes-0.7.0-cp314-cp314-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp314-cp314-win_amd64.whl",
            "ml_dtypes-0.7.0-cp314-cp314-win_arm64.whl",
            "ml_dtypes-0.7.0-cp314-cp314t-macosx_10_15_universal2.whl",
            "ml_dtypes-0.7.0-cp314-cp314t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp314-cp314t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp314-cp314t-win_amd64.whl",
            "ml_dtypes-0.7.0-cp314-cp314t-win_arm64.whl",
            "ml_dtypes-0.7.0-cp315-cp315-macosx_10_15_universal2.whl",
            "ml_dtypes-0.7.0-cp315-cp315-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp315-cp315-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp315-cp315-win_amd64.whl",
            "ml_dtypes-0.7.0-cp315-cp315-win_arm64.whl",
            "ml_dtypes-0.7.0-cp315-cp315t-macosx_10_15_universal2.whl",
            "ml_dtypes-0.7.0-cp315-cp315t-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
            "ml_dtypes-0.7.0-cp315-cp315t-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "ml_dtypes-0.7.0-cp315-cp315t-win_amd64.whl",
            "ml_dtypes-0.7.0-cp315-cp315t-win_arm64.whl",
            "ml_dtypes-0.7.0.tar.gz",
        ),
    ),
    Release(
        "tqdm==4.70.2",
        "https://pypi.org/pypi/tqdm/4.70.2/json",
        files=(
            "tqdm-4.70.2-py3-none-any.whl",
            "tqdm-4.70.2.tar.gz",
        ),
    ),
    Release(
        "colorama==0.4.6",
        "https://pypi.org/pypi/colorama/0.4.6/json",
        files=(
            "colorama-0.4.6-py2.py3-none-any.whl",
            "colorama-0.4.6.tar.gz",
        ),
    ),
    # `envs.ONNX_MOBIUS`'s, read 2026-12-24; neither names an `==` requirement.
    Release(
        "onnx-shape-inference==0.4.6",
        "https://pypi.org/pypi/onnx-shape-inference/0.4.6/json",
        files=(
            "onnx_shape_inference-0.4.6-py3-none-any.whl",
            "onnx_shape_inference-0.4.6.tar.gz",
        ),
    ),
    Release(
        "rfc8785==0.1.4",
        "https://pypi.org/pypi/rfc8785/0.1.4/json",
        files=(
            "rfc8785-0.1.4-py3-none-any.whl",
            "rfc8785-0.1.4.tar.gz",
        ),
    ),
)

# Pins installed from an archive that is not on PyPI (`envs.StageEnv.install_as`), so this table
# has no file list to read for them, and why. `gaps` does not judge them, as it does not judge
# any requirement without a release on record; pip checks the archive's sha256.
OFF_PYPI: Mapping[str, str] = {
    "mobius-onnx==0.2.0": (
        "mobius v0.2.0 is a git tag (commit fe7043a1); PyPI's mobius-onnx releases stop at 0.1.0 "
        "(https://pypi.org/pypi/mobius-onnx/json, read 2026-12-24). It is pure Python, built from "
        "its commit archive (`envs.MOBIUS_ARCHIVE_URL`)"
    ),
}


def _index(releases: Iterable[Release]) -> dict[str, Release]:
    table: dict[str, Release] = {}
    for release in releases:
        key = _key(release.requirement)
        if key is None:
            raise ValueError(f"{release.requirement} is not a name==version pin")
        table[key] = release
    return table


PUBLISHED: Mapping[str, Release] = _index(_RELEASES)
