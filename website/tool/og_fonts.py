"""The faces the share images are drawn in: the IBM Plex the pages load from Google
Fonts, committed under `tool/fonts/` with their licence (`OFL.txt`, the SIL Open Font
License 1.1 the fonts ship under).

`IBMPlexSans[wdth,wght].ttf` is the variable Sans from github.com/google/fonts
(`ofl/ibmplexsans/`), set to its Light instance where it is used; the two Mono faces
are the static Light and SemiBold. `og_image.py` and `og_models.py` both read them
from here, so neither needs a font directory on the command line.
"""

from __future__ import annotations

from pathlib import Path

from PIL import ImageFont

FONTS = Path(__file__).resolve().parent / "fonts"
MONO_LIGHT = FONTS / "IBMPlexMono-Light.ttf"
MONO_SEMIBOLD = FONTS / "IBMPlexMono-SemiBold.ttf"
SANS = FONTS / "IBMPlexSans[wdth,wght].ttf"


def sans_light(size: int) -> ImageFont.FreeTypeFont:
    """Plex Sans at its Light instance."""
    font = ImageFont.truetype(str(SANS), size)
    font.set_variation_by_name("Light")
    return font
