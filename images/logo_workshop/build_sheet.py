"""Compare the five versions on one sheet: large, on dark, and at README size."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONT = str(Path.home() / "Library/Fonts/PublicSans-Medium.otf")
LABEL = ImageFont.truetype(FONT, 30)
SMALL = ImageFont.truetype(FONT, 24)
GREY = (120, 120, 120)
DARK_BG = (13, 17, 23)     # GitHub dark mode's page color

NAMES = [("v1_masthead", "V1  Masthead"), ("v2_seal", "V2  Seal"), ("v3_bookplate", "V3  Bookplate"),
         ("v4_preprint", "V4  Preprint"), ("v5_press", "V5  Press")]
W = 2400
M = 60


def art(name, box):
    im = Image.open(HERE / f"{name}.png").convert("RGBA")
    im.thumbnail(box, Image.LANCZOS)
    return im


def place(sheet, im, box_x, box_y, box_w, box_h):
    sheet.paste(im, (box_x + (box_w - im.width) // 2, box_y + (box_h - im.height) // 2), im)


def main():
    sheet = Image.new("RGB", (W, 3000), "white")
    draw = ImageDraw.Draw(sheet)
    y = M

    half = (W - 3 * M) // 2
    for i, (key, label) in enumerate([NAMES[0], NAMES[3]]):
        x = M + i * (half + M)
        draw.text((x, y), label, font=LABEL, fill=GREY)
        place(sheet, art(key, (half, 440)), x, y + 50, half, 440)
    y += 540

    third = (W - 4 * M) // 3
    for i, (key, label) in enumerate([NAMES[1], NAMES[2], NAMES[4]]):
        x = M + i * (third + M)
        draw.text((x, y), label, font=LABEL, fill=GREY)
        place(sheet, art(key, (third, 840)), x, y + 50, third, 840)
    y += 930

    draw.text((M, y), "On a dark page (GitHub dark mode color)", font=LABEL, fill=GREY)
    y += 50
    strip = 400
    draw.rectangle((0, y, W, y + strip), fill=DARK_BG)
    col = (W - 2 * M) // 5
    for i, (key, _) in enumerate(NAMES):
        place(sheet, art(key + "_dark", (col - 40, strip - 50)), M + i * col, y, col, strip)
    y += strip + 50

    draw.text((M, y), "At the README's current 216px width", font=LABEL, fill=GREY)
    y += 50
    for i, (key, label) in enumerate(NAMES):
        im = Image.open(HERE / f"{key}.png").convert("RGBA")
        im = im.resize((216, round(im.height * 216 / im.width)), Image.LANCZOS)
        place(sheet, im, M + i * col, y, col, 300)
    y += 320

    draw.text((M, y), "At 64px, favicon and app-icon scale", font=LABEL, fill=GREY)
    y += 50
    for i, (key, label) in enumerate(NAMES):
        im = Image.open(HERE / f"{key}.png").convert("RGBA")
        im = im.resize((64, round(im.height * 64 / im.width)), Image.LANCZOS)
        place(sheet, im, M + i * col, y, col, 100)
    y += 100 + M

    sheet.crop((0, 0, W, y)).save(HERE / "sheet.png")


if __name__ == "__main__":
    main()
