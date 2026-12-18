"""Draw the PNG icons from `web/favicon.svg`: `web/apple-touch-icon.png` (180x180, the
size iOS asks for), `web/favicon-48x48.png`, the size search results show beside
a page, and `web/icon-192.png` and `web/icon-512.png`, the two sizes a web app
manifest is expected to list.

Run from `website/` whenever favicon.svg changes, and commit the PNGs:

    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib \\
        uv run --with cairosvg==2.8.2 python tool/icons.py

cairosvg needs the cairo library (Homebrew's on a Mac, hence the path). The SVG's
font stack starts with `ui-monospace`, a name only a browser resolves; cairo's
font lookup falls back from it to a proportional face, so the drawing names
Menlo, the face that stack lands on in a Mac browser, and nothing else changes.
`test/icons_test.dart` checks that each file exists at its size.
"""

from __future__ import annotations

from pathlib import Path

import cairosvg

WEB = Path(__file__).resolve().parent.parent / "web"
STACK = "ui-monospace, 'SF Mono', Menlo, monospace"
SIZES = {
    "apple-touch-icon.png": 180,
    "favicon-48x48.png": 48,
    "icon-192.png": 192,
    "icon-512.png": 512,
}


def main() -> None:
    svg = (WEB / "favicon.svg").read_text(encoding="utf-8")
    if STACK not in svg:
        raise SystemExit(f"favicon.svg no longer names the font stack {STACK!r}")
    svg = svg.replace(STACK, "Menlo")
    for name, size in SIZES.items():
        cairosvg.svg2png(
            bytestring=svg.encode(), write_to=str(WEB / name), output_width=size, output_height=size
        )


if __name__ == "__main__":
    main()
