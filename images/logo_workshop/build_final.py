"""Write the final CatLLM logo files: V5 treatment C, in Berkeley Blue and California Gold.

Sizes and placement match the files they replace, so the apps need no layout changes.
"""
import io
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from build_berkeley import BLUE, FUR, GOLD, WHITE, crest, wordmark
from build_versions import cat_color, cat_width, svg

HERE = Path(__file__).parent
IMAGES = HERE.parent
ROOT = IMAGES.parent
SITE = Path.home() / "Documents/Important_Docs/catllm-site/assets"


def logo(dark=False):
    color = WHITE if dark else BLUE
    body = crest("gold", dark) + wordmark(500, 1026, 200, GOLD, color, stroke=color, stroke_width=9)
    return svg(1100, 1100, f'<g transform="translate(50 15)">{body}</g>')


def mark(dark=False, w=216, h=155, height=139, top=15):
    """The cat alone. The defaults place it where the old logo_mark.png had it."""
    pal = dict(FUR["gold"], ink=BLUE, shield=WHITE if dark else BLUE)
    return svg(w, h, cat_color(w / 2 - cat_width(height) / 2, top, height, pal))


def png(source, out, width):
    """Render at 4x and shrink, so stacked layers can't leak color through a shared edge pixel."""
    raw = subprocess.run(["rsvg-convert", "-w", str(width * 4), str(source)], capture_output=True, check=True).stdout
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    im.resize((width, round(im.height * width / im.width)), Image.LANCZOS).save(out)


if __name__ == "__main__":
    (IMAGES / "logo.svg").write_text(logo())
    (IMAGES / "logo_dark.svg").write_text(logo(dark=True))
    (IMAGES / "logo_mark.svg").write_text(mark())
    (IMAGES / "logo_mark_dark.svg").write_text(mark(dark=True))

    png(IMAGES / "logo.svg", IMAGES / "logo.png", 216)
    png(IMAGES / "logo.svg", IMAGES / "logo_large.png", 1024)
    png(IMAGES / "logo_dark.svg", IMAGES / "logo_dark.png", 216)

    for folder in ("app/assets", "hf_space"):
        shutil.copy(IMAGES / "logo.png", ROOT / folder / "logo.png")

    # both apps paint a dark page, where a blue shield disappears, so their sidebars get the
    # white-panel mark; the summarizer follows the viewer's theme, and this mark reads on either
    png(IMAGES / "logo_mark_dark.svg", ROOT / "app/assets/logo_mark.png", 216)
    shutil.copy(ROOT / "app/assets/logo_mark.png", ROOT / "hf_space/logo_mark.png")
    shutil.copy(ROOT / "app/assets/logo_mark.png", ROOT / "hf_summarizer/logo.png")

    # catllm.com is always dark and a browser tab can be either, so both get the white-panel mark
    (HERE / "site_mark.svg").write_text(mark(dark=True, w=343, h=256, height=231, top=23))
    (HERE / "site_favicon.svg").write_text(mark(dark=True, w=64, h=64, height=60, top=2))
    png(HERE / "site_mark.svg", SITE / "catllm-mark.png", 343)
    png(HERE / "site_favicon.svg", SITE / "favicon.png", 64)
