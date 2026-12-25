"""Re-read every quote of `test/fixtures/model_cards/*.json` from the Hugging Face Hub.

Each model page's "About the model" paragraph may use only numbers and names
that these quotes print (`test/model_intros_test.dart`); this script is what
says the quotes are the cards' own. For every checkpoint it downloads
`README.md` and `config.json` at the fixture's revision and fails on a quote
that is not in the file, compared with runs of whitespace collapsed, and on a
`license` that is not the card's `license:` field. Run from anywhere; a gated
checkpoint needs a token in `HF_TOKEN` or `~/.cache/huggingface/token`:

    python3 tool/check_model_cards.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent.parent / "test" / "fixtures" / "model_cards"


def _token() -> str | None:
    if token := os.environ.get("HF_TOKEN"):
        return token
    stored = Path.home() / ".cache" / "huggingface" / "token"
    return stored.read_text().strip() if stored.exists() else None


def _fetch(hub_id: str, revision: str, name: str, token: str | None) -> str:
    url = f"https://huggingface.co/{hub_id}/resolve/{revision}/{name}"
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def main() -> int:
    models = {}
    for path in sorted(FIXTURES.glob("*.json")):
        models.update(json.loads(path.read_text())["models"])
    if not models:
        print(f"no fixtures under {FIXTURES}", file=sys.stderr)
        return 1
    token = _token()
    failures = []
    for hub_id, entry in models.items():
        # The revision field may carry a note after the hash.
        revision = entry["revision"].split()[0]
        try:
            files = {
                "card": _fetch(hub_id, revision, "README.md", token),
                "config": _fetch(hub_id, revision, "config.json", token),
            }
        except OSError as error:  # urllib's HTTPError and URLError included
            failures.append(f"{hub_id}@{revision}: not read ({error})")
            continue
        for kind, text in files.items():
            for quote in entry.get(kind, []):
                if _flat(quote) not in _flat(text):
                    failures.append(f"{hub_id} {kind}: {quote!r}")
        card = files["card"].replace("\r\n", "\n")
        front = re.match(r"---\n(.*?)\n---", card, re.S)
        field = front and re.search(
            r"^license:\s*[\"']?([^\s\"']+)", front.group(1), re.M
        )
        if not field or field.group(1) != entry["license"]:
            failures.append(f"{hub_id}: license is not {entry['license']!r}")
        print(f"{hub_id}@{revision}: read")
    for failure in failures:
        print(f"MISSING {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
