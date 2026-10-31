"""Build the five academic logo versions from the traced cat and real fonts.

Text is shaped by HarfBuzz (so kerning and small caps come from the font itself)
and written as outlines, so the SVGs look the same with or without the fonts
installed. Run trace_cat.py first.
"""
import json
import math
import subprocess
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTCollection, TTFont

HERE = Path(__file__).parent
CAT = json.loads((HERE / "cat_paths.json").read_text())
X0, Y0, X1, Y1 = CAT["box"]

SYS = "/System/Library/Fonts/Supplemental/"
TEX = str(Path.home() / "Library/TinyTeX/texmf-dist/fonts/opentype/public/lm/")
FONTS = {
    "caslon": (SYS + "BigCaslon.ttf", 0),
    "palatino": (SYS + "Palatino.ttc", 0),
    "palatino-bold": (SYS + "Palatino.ttc", 2),
    "iowan": (SYS + "Iowan Old Style.ttc", 0),
    "iowan-italic": (SYS + "Iowan Old Style.ttc", 2),
    "charter-bold": (SYS + "Charter.ttc", 3),
    "charter-bolditalic": (SYS + "Charter.ttc", 2),
    "charter": (SYS + "Charter.ttc", 0),
    "lm": (TEX + "/lmroman17-regular.otf", 0),
    "lm-italic": (TEX + "/lmroman12-italic.otf", 0),
}
_loaded = {}

TAGLINE = "A Reproducible LLM Pipeline for Classifying Open-Ended Text"


def load(key):
    if key not in _loaded:
        path, index = FONTS[key]
        if not Path(path).exists():
            path = "/System/Library/Fonts/" + Path(path).name
            FONTS[key] = (path, index)
        font = TTCollection(path).fonts[index] if path.endswith(".ttc") else TTFont(path)
        _loaded[key] = (font, font.getGlyphSet(), font["head"].unitsPerEm)
    return _loaded[key]


def shape(text, key, features=""):
    load(key)
    path, index = FONTS[key]
    out = subprocess.run(
        ["hb-shape", f"--font-file={path}", f"--face-index={index}", f"--features={features}",
         "--output-format=json", "--no-glyph-names", f"--text={text}"],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def layout(runs, size, tracking=0.0):
    """Shape [(text, font key, features), ...] into positioned glyphs at this size."""
    placed, x = [], 0.0
    for text, key, features in runs:
        font, _, upm = load(key)
        s = size / upm
        for g in shape(text, key, features):
            adv = g["ax"] * s
            placed.append((key, font.getGlyphName(g["g"]), x + g["dx"] * s, g["dy"] * s, adv, s))
            x += adv + tracking
    return placed, x - tracking


def outline(key, name, matrix):
    _, glyphset, _ = load(key)
    pen = SVGPathPen(glyphset, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    glyphset[name].draw(TransformPen(pen, matrix))
    return pen.getCommands()


def text(runs, x, y, size, fill, tracking=0.0, anchor="start", stroke=None, stroke_width=0):
    if isinstance(runs, tuple):
        runs = [runs]
    placed, width = layout(runs, size, tracking)
    x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
    d = "".join(outline(k, n, (s, 0, 0, -s, x + gx, y - gy)) for k, n, gx, gy, _, s in placed)
    edge = (f' stroke="{stroke}" stroke-width="{stroke_width}" stroke-linejoin="round" paint-order="stroke"'
            if stroke else "")
    return f'<path fill="{fill}"{edge} d="{d}"/>'


def arc_text(runs, cx, cy, r, size, fill, tracking=0.0, bottom=False):
    """Set text centered on the top or bottom of a circle of baseline radius r."""
    if isinstance(runs, tuple):
        runs = [runs]
    placed, width = layout(runs, size, tracking)
    parts = []
    for k, n, gx, _, adv, s in placed:
        t = (gx + adv / 2 - width / 2) / r
        if bottom:
            px, py, th = cx + r * math.sin(t), cy + r * math.cos(t), -t
        else:
            px, py, th = cx + r * math.sin(t), cy - r * math.cos(t), t
        c, si = math.cos(th), math.sin(th)
        parts.append(outline(k, n, (s * c, s * si, s * si, -s * c, px - adv / 2 * c, py - adv / 2 * si)))
    return f'<path fill="{fill}" d="{"".join(parts)}"/>'


def cat_color(x, y, height, pal):
    k = height / (Y1 - Y0)
    c = CAT["color"]
    fills = "".join(f'<path fill="{pal[n]}" d="{c[n]}"/>' for n in ["shield", "stripe", "muzzle", "ear", "glint"])
    return (f'<g transform="translate({x - X0 * k:.2f} {y - Y0 * k:.2f}) scale({k:.4f})">'
            f'<path fill="{pal["base"]}" d="{c["silhouette"]}"/>{fills}'
            f'<path fill="{pal["ink"]}" fill-rule="evenodd" d="{c["ink"]}"/></g>')


def cat_line(x, y, height, ink, paper=None):
    k = height / (Y1 - Y0)
    under = f'<path fill="{paper}" d="{CAT["color"]["silhouette"]}"/>' if paper else ""
    return (f'<g transform="translate({x - X0 * k:.2f} {y - Y0 * k:.2f}) scale({k:.4f})">{under}'
            f'<path fill="{ink}" fill-rule="evenodd" d="{CAT["line"]}"/></g>')


def cat_width(height):
    return height * (X1 - X0) / (Y1 - Y0)


def rule(x1, x2, y, weight, fill):
    return f'<rect x="{x1}" y="{y - weight / 2}" width="{x2 - x1}" height="{weight}" fill="{fill}"/>'


def ring(cx, cy, r, weight, stroke):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{stroke}" stroke-width="{weight}"/>'


def svg(w, h, body, bg=None):
    back = f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<title>CatLLM</title>{back}{body}</svg>')


# 1. Masthead: a journal's nameplate. Full color, muted, old-style serif.
def masthead(dark=False):
    ink = "#EFE6D2" if dark else "#1C2333"
    pal = dict(base="#D98A2C", stripe="#AE5F1B", shield="#EFE5CF", muzzle="#F1CE98", ear="#DFA27F",
               glint="#FBF6E9", ink="#1C2333")
    w, h = 1500, 520
    b = cat_color(70, 50, 420, pal)
    b += f'<rect x="490" y="86" width="1.5" height="348" fill="{ink}"/>'
    b += text(("CatLLM", "caslon", ""), 538, 268, 218, ink)
    b += rule(542, 1400, 312, 2.5, ink)
    b += text(("A Reproducible LLM Pipeline", "iowan", "smcp"), 542, 366, 42, ink, tracking=2.4)
    b += text(("for Classifying Open-Ended Text", "iowan-italic", ""), 542, 420, 42, ink, tracking=0.6)
    return svg(w, h, b)


# 2. Seal: a one-color university-style seal, with type set around the ring.
def seal(dark=False):
    ink = "#EFE6D2" if dark else "#6E1F24"
    cx, cy = 500, 500
    b = ring(cx, cy, 486, 9, ink) + ring(cx, cy, 448, 2.5, ink) + ring(cx, cy, 332, 2.5, ink)
    for i in range(132):
        a = 2 * math.pi * i / 132
        b += f'<circle cx="{cx + 467 * math.cos(a):.2f}" cy="{cy + 467 * math.sin(a):.2f}" r="3.4" fill="{ink}"/>'
    size, tracking = 54, 6
    top = ("CLASSIFYING OPEN-ENDED TEXT", "palatino-bold", "")
    low = ("ACROSS DOMAINS", "palatino-bold", "")
    r_top, r_low = 368, 406
    b += arc_text(top, cx, cy, r_top, size, ink, tracking=tracking)
    b += arc_text(low, cx, cy, r_low, size, ink, tracking=tracking, bottom=True)
    # dots sit halfway across the gaps between the two arcs of text
    span_top = layout([top], size, tracking)[1] / (2 * r_top)
    span_low = layout([low], size, tracking)[1] / (2 * r_low)
    a = (span_top + math.pi - span_low) / 2
    for side in (-1, 1):
        b += f'<circle cx="{cx + side * 387 * math.sin(a):.1f}" cy="{cy - 387 * math.cos(a):.1f}" r="9" fill="{ink}"/>'
    height = 360
    b += cat_line(cx - cat_width(height) / 2, 214, height, "#1B1416" if dark else ink,
                  paper="#EFE6D2" if dark else None)
    b += text(("CatLLM", "palatino-bold", ""), cx, 688, 100, ink, anchor="middle")
    b += text(("MMXXV", "palatino", ""), cx, 748, 34, ink, tracking=7, anchor="middle")
    return svg(1000, 1000, b)


# 3. Bookplate: an ex libris for a Python library, in engraved line art and small caps.
def bookplate(dark=False):
    paper, ink = ("#2A211A", "#EADFC8") if dark else ("#F3ECDC", "#3A2A1C")
    w, h = 900, 1200
    b = f'<rect x="30" y="30" width="840" height="1140" fill="none" stroke="{ink}" stroke-width="7"/>'
    b += f'<rect x="48" y="48" width="804" height="1104" fill="none" stroke="{ink}" stroke-width="1.8"/>'
    b += text(("Ex Libris", "iowan-italic", ""), 450, 142, 58, ink, anchor="middle")
    height = 640
    b += cat_line(450 - cat_width(height) / 2, 186, height, "#3A2A1C", paper="#EADFC8" if dark else None)
    b += text(("CatLLM", "iowan", "smcp"), 450, 960, 136, ink, tracking=5, anchor="middle")
    b += rule(350, 550, 1000, 2.5, ink)
    b += text(("A Reproducible LLM Pipeline", "iowan-italic", ""), 450, 1056, 38, ink, anchor="middle")
    b += text(("for Classifying Open-Ended Text", "iowan-italic", ""), 450, 1104, 38, ink, anchor="middle")
    return svg(w, h, b, bg=paper)


# 4. Preprint: Latin Modern, the LaTeX typeface, between booktabs-style table rules.
def preprint(dark=False):
    ink = "#F4F2EC" if dark else "#000000"
    w, h = 1500, 560
    b = rule(60, 1440, 60, 6, ink) + rule(60, 1440, 500, 6, ink)
    height = 380
    b += cat_line(90, 90, height, "#000000", paper="#F4F2EC" if dark else None)
    x = 90 + cat_width(height) + 66
    b += text(("CatLLM", "lm", ""), x, 280, 206, ink)
    b += rule(x, 1410, 332, 2, ink)
    b += text(("A Reproducible LLM Pipeline", "lm-italic", ""), x, 396, 52, ink)
    b += text(("for Classifying Open-Ended Text", "lm-italic", ""), x, 456, 52, ink)
    return svg(w, h, b)


# 5. Press: a stacked two-color crest that fits where the current logo goes.
def press(dark=False):
    navy = "#14284D"
    word = "#EFE6D2" if dark else navy
    pal = dict(base="#E8962F", stripe="#BC681C", shield=navy if not dark else "#EFE6D2", muzzle="#F6D6A0",
               ear="#E9AE8A", glint="#FFF9EC", ink=navy)
    w, h = 1000, 1100
    height = 790
    b = cat_color(500 - cat_width(height) / 2, 40, height, pal)
    b += text([("Cat", "charter-bolditalic", ""), ("LLM", "charter-bold", "")], 500, 1026, 200, word, anchor="middle")
    return svg(w, h, b)


VERSIONS = {
    "v1_masthead": masthead,
    "v2_seal": seal,
    "v3_bookplate": bookplate,
    "v4_preprint": preprint,
    "v5_press": press,
}

if __name__ == "__main__":
    for name, build in VERSIONS.items():
        for suffix, dark in (("", False), ("_dark", True)):
            path = HERE / f"{name}{suffix}.svg"
            path.write_text(build(dark))
            subprocess.run(["rsvg-convert", "-w", "1600", str(path), "-o", str(path.with_suffix(".png"))], check=True)
        print(name, (HERE / f"{name}.svg").stat().st_size // 1024, "KB")
