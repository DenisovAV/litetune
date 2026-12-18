"""Draw one 1200x630 share image per model page, `web/images/og/<slug>-<hash>.png`.

The words come from the site's own data, printed by `tool/og_specs.dart`; this
script only lays them out. Run from `website/` after an intro's headline, a
card's name or its formats change, and commit the PNGs (and delete the ones no
spec names any more -- `test/og_images_test.dart` refuses both a missing and an
orphaned file):

    dart run tool/og_specs.dart > "$TMPDIR/og-specs.json"
    uv run --with pillow==12.3.0 python tool/og_models.py "$TMPDIR/og-specs.json" <font-dir>

<font-dir> holds the three Plex faces `tool/og_image.py` names. The colours
are `lib/theme/brand.dart`'s; the family hue is the card label's.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 630
BG = "#0B0B0A"
INK = "#F5F5F3"
BODY = "#C9C6BF"
MUTED = "#9A968E"
LINE = "#2A2A27"
MARGIN = 96


def fit(font_path: Path, text: str, size: int, width: float) -> ImageFont.FreeTypeFont:
    """The largest size up to `size` at which `text` fits in `width`."""
    while size > 24:
        font = ImageFont.truetype(str(font_path), size)
        if font.getlength(text) <= width:
            return font
        size -= 2
    return ImageFont.truetype(str(font_path), size)


def draw(spec: dict, font_dir: Path, web: Path) -> None:
    name, formats, headline, family, note = spec["lines"]
    hue = spec["hue"]
    mono = font_dir / "IBMPlexMono-Light.ttf"
    mono_bold = font_dir / "IBMPlexMono-SemiBold.ttf"
    sans = font_dir / "IBMPlexSans-Light.ttf"

    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    pen = ImageDraw.Draw(image)
    usable = WIDTH - 2 * MARGIN

    # The family label, as the card draws it: the name in its hue, outlined.
    label = ImageFont.truetype(str(mono), 30)
    text = family
    w = label.getlength(text)
    pen.rounded_rectangle([(MARGIN, 84), (MARGIN + w + 36, 84 + 50)], radius=25, outline=hue, width=2)
    pen.text((MARGIN + 18, 90), text, font=label, fill=hue)

    pen.text((MARGIN, 168), name, font=fit(mono_bold, name, 92, usable), fill=INK)
    sans_font = fit(sans, formats, 52, usable)
    sans_font.set_variation_by_name("Light")
    pen.text((MARGIN, 300), formats, font=sans_font, fill=BODY)
    pen.text((MARGIN, 392), headline, font=fit(mono, headline, 44, usable), fill=INK)

    pen.line([(MARGIN, 500), (WIDTH - MARGIN, 500)], fill=LINE, width=2)
    footer = ImageFont.truetype(str(mono), 30)
    pen.text((MARGIN, 528), "litetune.dev", font=footer, fill=MUTED)
    pen.text((WIDTH - MARGIN - footer.getlength(note), 528), note, font=footer, fill=MUTED)

    out = web / spec["path"].lstrip("/")
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, optimize=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    specs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    web = Path(__file__).resolve().parent.parent / "web"
    for spec in specs:
        draw(spec, Path(sys.argv[2]), web)
