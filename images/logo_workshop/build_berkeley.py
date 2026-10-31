"""V5 in UC Berkeley's colors, testing how to make a gold "Cat" hold up.

Colors are the current ones from brand.berkeley.edu/visual-identity/colors/.
"""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from build_versions import cat_color, cat_width, layout, svg, text

HERE = Path(__file__).parent

BLUE = "#002676"
GOLD = "#FDB515"
GOLD_DARK = "#FC9313"
GOLD_LIGHT = "#FFE88D"
HERITAGE = "#C09748"
WHITE = "#FFFFFF"

CAT_RUN = ("Cat", "charter-bolditalic", "")
LLM_RUN = ("LLM", "charter-bold", "")

FUR = {
    "gold": dict(base=GOLD, stripe=GOLD_DARK, muzzle=GOLD_LIGHT, ear="#F4B98F", glint=WHITE),
    "orange": dict(base="#E8962F", stripe="#BC681C", muzzle="#F6D6A0", ear="#E9AE8A", glint="#FFF9EC"),
}


def contrast(a, b):
    """WCAG contrast ratio between two hex colors."""
    def lum(c):
        vals = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b_ = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def wordmark(x, y, size, cat_fill, llm_fill, **edge):
    w_cat = layout([CAT_RUN], size)[1]
    w_llm = layout([LLM_RUN], size)[1]
    x0 = x - (w_cat + w_llm) / 2
    return text(CAT_RUN, x0, y, size, cat_fill, **edge) + text(LLM_RUN, x0 + w_cat, y, size, llm_fill)


def crest(fur="gold", dark=False, height=790, top=40):
    pal = dict(FUR[fur], ink=BLUE, shield=WHITE if dark else BLUE)
    return cat_color(500 - cat_width(height) / 2, top, height, pal)


def plain(cat_fill, dark=False, fur="gold"):
    """The literal request: a gold word set straight on the page."""
    llm = WHITE if dark else BLUE
    return svg(1000, 1100, crest(fur, dark) + wordmark(500, 1026, 200, cat_fill, llm))


def outlined(dark=False, fur="gold"):
    """Gold letters with a blue edge, so the page color stops mattering."""
    llm = WHITE if dark else BLUE
    word = wordmark(500, 1026, 200, GOLD, llm, stroke=WHITE if dark else BLUE, stroke_width=9)
    return svg(1000, 1100, crest(fur, dark) + word)


def plate(dark=False, fur="gold"):
    """The word on a blue nameplate, which reads the same on light and dark pages."""
    w, h = 1000, 1120
    band = f'<rect x="120" y="850" width="760" height="240" rx="14" fill="{BLUE}"/>'
    return svg(w, h, crest(fur, dark) + band + wordmark(500, 1036, 196, GOLD, WHITE))


TREATMENTS = {
    "a_california_gold": ("A  California Gold, as asked", lambda d, f: plain(GOLD, d, f)),
    "b_heritage_gold": ("B  Heritage Gold", lambda d, f: plain(HERITAGE, d, f)),
    "c_blue_edge": ("C  Gold with a blue edge", outlined),
    "d_nameplate": ("D  Blue nameplate", plate),
}


def render(name, content):
    path = HERE / f"{name}.svg"
    path.write_text(content)
    subprocess.run(["rsvg-convert", "-w", "1200", str(path), "-o", str(path.with_suffix(".png"))], check=True)
    return Image.open(path.with_suffix(".png")).convert("RGBA")


def fit(im, box):
    im = im.copy()
    im.thumbnail(box, Image.LANCZOS)
    return im


def main():
    font = ImageFont.truetype(str(Path.home() / "Library/Fonts/PublicSans-Medium.otf"), 26)
    W, col, m = 2400, 570, 30
    sheet = Image.new("RGB", (W, 2500), "white")
    draw = ImageDraw.Draw(sheet)
    y = 40
    rows = {}
    for key, (label, build) in TREATMENTS.items():
        rows[key] = {
            "light": render(f"v5b_{key}", build(False, "gold")),
            "dark": render(f"v5b_{key}_dark", build(True, "gold")),
            "orange": render(f"v5b_{key}_orange", build(False, "orange")),
        }

    def paste_row(which, height, bg=None):
        nonlocal y
        if bg:
            draw.rectangle((0, y, W, y + height), fill=bg)
        for i, key in enumerate(TREATMENTS):
            im = fit(rows[key][which], (col - 40, height - 40))
            x = m + i * (col + 20) + (col - im.width) // 2
            sheet.paste(im, (x, y + (height - im.height) // 2), im)
        y += height

    for i, (key, (label, _)) in enumerate(TREATMENTS.items()):
        draw.text((m + i * (col + 20) + 20, y), label, font=font, fill=(110, 110, 110))
    y += 50
    paste_row("light", 640)
    y += 20
    draw.text((m + 20, y), "On a dark page", font=font, fill=(110, 110, 110))
    y += 44
    paste_row("dark", 560, (13, 17, 23))
    y += 20
    draw.text((m + 20, y), "Same treatments with the original orange fur", font=font, fill=(110, 110, 110))
    y += 44
    paste_row("orange", 480)
    y += 20
    draw.text((m + 20, y), "At the README's 216px", font=font, fill=(110, 110, 110))
    y += 44
    paste_row("light", 280)
    sheet.crop((0, 0, W, y + 30)).save(HERE / "v5b_sheet.png")

    print("contrast on white   :", {n: round(contrast(c, WHITE), 2) for n, c in
                                     [("California Gold", GOLD), ("Heritage Gold", HERITAGE), ("Berkeley Blue", BLUE)]})
    print("gold on Berkeley Blue:", round(contrast(GOLD, BLUE), 2))
    print("gold on GitHub dark :", round(contrast(GOLD, "#0D1117"), 2))
    print("blue on GitHub dark :", round(contrast(BLUE, "#0D1117"), 2))


if __name__ == "__main__":
    main()
