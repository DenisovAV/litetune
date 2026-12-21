"""List the exact pins PyPI has a newer release of. Run before a release; changes nothing.

    python scripts/outdated_pins.py [--all]

Reads every stage environment's pins (`litetune.envs`) and asks PyPI's JSON API for each project's
releases. Newer means a higher stable version, or for a pinned pre-release a higher version at all;
yanked releases do not count. A project whose newest release is the pinned one but is older than
`QUIET_DAYS` is listed too: ai-edge-quantizer stopped at 0.10.1 because it goes on as
litert-quantizer, which a version comparison cannot see. `--all` also lists pins that are current.
Exit 0 whatever is found, 1 when a project could not be read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

from litetune import envs

QUIET_DAYS = 60


def pins() -> dict[tuple[str, str], list[str]]:
    """(project, version) -> the environments that pin it."""
    found: dict[tuple[str, str], list[str]] = {}
    for env in vars(envs).values():
        if not isinstance(env, envs.StageEnv):
            continue
        for text in env.requirements:
            req = Requirement(text)
            exact = [s.version for s in req.specifier if s.operator == "=="]
            if exact:
                names = found.setdefault((req.name, exact[0]), [])
                if env.name not in names:
                    names.append(env.name)
    return found


def releases(project: str) -> dict[Version, str]:
    """Each release that was not yanked, with the day its first file was uploaded."""
    url = f"https://pypi.org/pypi/{project}/json"
    with urllib.request.urlopen(url, timeout=30) as reply:
        listed = json.load(reply)["releases"]
    out: dict[Version, str] = {}
    for text, files in listed.items():
        days = [f["upload_time"][:10] for f in files if not f["yanked"]]
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if days:
            out[version] = min(days)
    return out


def verdict(pinned: str, out: dict[Version, str], today: dt.date) -> tuple[str, str]:
    """("newer" | "quiet" | "current", the sentence for it)."""
    have = Version(pinned)
    usable = [v for v in out if have.is_prerelease or not v.is_prerelease]
    newest = max(usable, default=have)
    if newest > have:
        return "newer", f"{newest} ({out[newest]}); pinned one is from {out.get(have, 'unknown')}"
    day = out.get(have)
    if day and (today - dt.date.fromisoformat(day)).days > QUIET_DAYS:
        return "quiet", f"no release since {day}: check that the project was not renamed"
    return "current", day or "unknown"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="List the exact pins PyPI has a newer release of.")
    parser.add_argument("--all", action="store_true", help="also list pins that are current")
    show_all = parser.parse_args(argv).all
    wanted = pins()
    projects = sorted({name for name, _ in wanted})

    def read(name: str) -> dict[Version, str] | str:
        try:
            return releases(name)
        except (OSError, ValueError, KeyError) as exc:
            return f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(12) as pool:
        listed = dict(zip(projects, pool.map(read, projects), strict=True))
    today, failed = dt.date.today(), False
    rows: dict[str, list[str]] = {"newer": [], "quiet": [], "current": []}
    for (name, version), where in sorted(wanted.items()):
        out = listed[name]
        if isinstance(out, str):
            print(f"could not read {name}: {out}", file=sys.stderr)
            failed = True
            continue
        kind, text = verdict(version, out, today)
        rows[kind].append(f"  {name} {version} -> {text}  [{', '.join(where)}]")
    for kind in ("newer", "quiet") + (("current",) if show_all else ()):
        print(f"{kind} ({len(rows[kind])})", *rows[kind], sep="\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
