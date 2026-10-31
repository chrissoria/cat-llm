"""Trace the cat mark to vector paths, dropping the image-generated wordmark.

Reads images/black_n_white.png and source_logo_large.png (the original orange logo,
kept here because images/logo_large.png is now the final logo), writes cat_paths.json
with one compound path for the line art and one path per color layer. Paths are
in the source image's 1024-unit space, so both versions stay aligned.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).parent
IMAGES = HERE.parent
UP = 4               # trace at 4x so antialiasing becomes sub-pixel edge position
MARK_BOTTOM = 765    # the mark ends at y=757 and the wordmark starts at y=774

SWATCHES = {
    "orange": (250, 169, 45),
    "stripe": (211, 116, 24),
    "shield": (226, 210, 176),
    "muzzle": (252, 209, 133),
    "ear": (247, 170, 118),
    "eye": (253, 230, 65),
    "glint": (253, 250, 222),
}


def upscale(arr):
    h, w = arr.shape[:2]
    return cv2.resize(arr, (w * UP, h * UP), interpolation=cv2.INTER_CUBIC)


def smooth_closed(pts, sigma):
    return ndi.gaussian_filter1d(pts, sigma, axis=0, mode="wrap")


def find_corners(pts, span=14, min_turn=52):
    """Indices where the outline turns sharply, so smoothing leaves them crisp."""
    n = len(pts)
    if n < span * 3:
        return []
    a = pts - np.roll(pts, span, axis=0)
    b = np.roll(pts, -span, axis=0) - pts
    ang = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    peaks = ang >= ndi.maximum_filter1d(ang, span * 2 + 1, mode="wrap")
    return [int(i) for i in np.where(peaks & (ang > min_turn))[0]]


def simplify(pts, eps):
    """Douglas-Peucker on an open polyline, returning kept indices."""
    keep = [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = pts[j] - pts[i]
        norm = np.hypot(*seg) or 1.0
        d = np.abs(seg[0] * (pts[i + 1:j, 1] - pts[i, 1]) - seg[1] * (pts[i + 1:j, 0] - pts[i, 0])) / norm
        k = int(np.argmax(d))
        if d[k] > eps:
            m = i + 1 + k
            keep.append(m)
            stack += [(i, m), (m, j)]
    return sorted(set(keep))


def fit_span(pts, tan, i, j, out, tol=0.8):
    """Emit a cubic for pts[i..j], splitting it wherever it strays from the dense curve."""
    h = np.hypot(*(pts[j] - pts[i])) / 3
    c1, c2 = pts[i] + tan[i] * h, pts[j] - tan[j] * h
    t = np.linspace(0, 1, 49)[:, None]
    curve = (1 - t) ** 3 * pts[i] + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * pts[j]
    probe = pts[i:j + 1][:: max(1, (j - i) // 24)]
    gap = np.sqrt(((probe[:, None, :] - curve[None, :, :]) ** 2).sum(-1)).min(1).max()
    if gap > tol and j - i > 6:
        m = (i + j) // 2
        fit_span(pts, tan, i, m, out, tol)
        fit_span(pts, tan, m, j, out, tol)
    else:
        out.append("C{:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}".format(*c1, *c2, *pts[j]))


def fit_section(pts, eps):
    """Hermite cubics through simplified points, with tangents from the dense curve."""
    idx = simplify(pts, eps)
    tan = np.gradient(ndi.gaussian_filter1d(pts, 2, axis=0, mode="nearest"), axis=0)
    tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-6)[:, None]
    out = []
    for i, j in zip(idx[:-1], idx[1:]):
        fit_span(pts, tan, i, j, out)
    return out


def contour_to_path(cnt, eps=0.9):
    pts = cnt[:, 0, :].astype(float)
    if len(pts) < 24:
        return ""
    pts = smooth_closed(pts, 1.5)
    corners = find_corners(pts)
    if not corners:
        pts = smooth_closed(pts, 2.5)
        corners = [0]
    pts = np.roll(pts, -corners[0], axis=0)
    corners = [c - corners[0] for c in corners] + [len(pts)]
    closed = np.vstack([pts, pts[:1]])
    d = ["M{:.2f} {:.2f}".format(*pts[0])]
    for a, b in zip(corners[:-1], corners[1:]):
        sec = closed[a:b + 1].copy()
        if len(sec) > 8:
            s = ndi.gaussian_filter1d(sec, 2.5, axis=0, mode="nearest")
            w = np.minimum(np.arange(len(sec)), np.arange(len(sec))[::-1])
            w = np.clip(w / 6, 0, 1)[:, None]    # pin the ends to the corner
            sec = sec * (1 - w) + s * w
        d += fit_section(sec, eps)
    return "".join(d) + "Z"


def mask_to_path(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    parts = [contour_to_path(c) for c in contours]
    return _scale_path("".join(p for p in parts if p))


def _scale_path(d):
    """Back to 1024 units, with cv2's pixel-center offset removed."""
    import re

    def repl(m):
        return f"{(float(m.group()) + 0.5) / UP:.2f}"

    return re.sub(r"-?\d+\.\d+", repl, d)


def trace_line_art():
    gray = np.array(Image.open(IMAGES / "black_n_white.png").convert("L")).astype(np.float32)
    up = cv2.GaussianBlur(upscale(gray), (0, 0), 1.2)
    mask = up < 128
    mask[(MARK_BOTTOM * UP):] = False
    return mask_to_path(mask)


def trace_color():
    rgba = np.array(Image.open(HERE / "source_logo_large.png").convert("RGBA")).astype(np.float32)
    alpha = rgba[..., 3:] / 255
    rgb = upscale(rgba[..., :3] * alpha + 255 * (1 - alpha))
    rgb[(MARK_BOTTOM * UP):] = 255
    lum = cv2.GaussianBlur(rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32), (0, 0), 1.0)

    ink = lum < 95
    # the shield's outline is a closed loop, so filling its outer contour gives the silhouette
    contours, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    silhouette = np.zeros(ink.shape, np.uint8)
    cv2.drawContours(silhouette, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    silhouette = silhouette.astype(bool)
    ink &= silhouette

    names = list(SWATCHES)
    colors = np.array([SWATCHES[n] for n in names], np.float32)
    labels = ((rgb[:, :, None, :] - colors) ** 2).sum(-1).argmin(-1)

    # pixels near a line are blends of ink and fill, so only trust ones well clear of the
    # ink and give the rest the label of their nearest trusted pixel
    clear = ndi.distance_transform_edt(~ink) > 2.5 * UP
    trusted = silhouette & ~ink & clear
    # a sliver too thin to hold a trusted pixel is only line blur, and its nearest trusted
    # pixel may be across the line, so it joins the ink
    n, regions = cv2.connectedComponents((silhouette & ~ink).astype(np.uint8))
    has_trusted = np.zeros(n, bool)
    has_trusted[np.unique(regions[trusted])] = True
    ink |= (regions > 0) & ~has_trusted[regions]
    idx = ndi.distance_transform_edt(~trusted, return_distances=False, return_indices=True)
    labels = labels[idx[0], idx[1]]
    labels = cv2.medianBlur(labels.astype(np.uint8), 15)

    # blends misread a few patches: ink-enclosed shield panels are all shield, and only
    # the two ears and the nose are ear-pink, so stray pink on the muzzle goes to muzzle
    shield, ear, muzzle = names.index("shield"), names.index("ear"), names.index("muzzle")
    n, regions = cv2.connectedComponents((silhouette & ~ink).astype(np.uint8))
    panels = np.zeros(labels.shape, bool)
    for r in range(1, n):
        region = regions == r
        if (labels[region] == shield).mean() > 0.5:
            panels |= region
    labels[(labels == shield) & ~panels] = muzzle
    labels[panels] = shield
    n, cc, stats, _ = cv2.connectedComponentsWithStats((labels == ear).astype(np.uint8))
    largest = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:3] + 1
    labels[(labels == ear) & ~np.isin(cc, largest)] = muzzle

    # stop the base short of the outer edge, or it fringes the ink where their edges share a pixel
    inset = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    layers = {"silhouette": mask_to_path(cv2.erode(silhouette.astype(np.uint8), inset).astype(bool))}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i, name in enumerate(names):
        if name == "orange":
            continue            # orange is the base fill under every other layer
        mask = (labels == i) & silhouette & ~ink
        if name != "shield":    # the shield panels taper to thin corners that opening would eat
            # drop specks, then grow under the ink so no seam shows at any zoom
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
            mask = np.isin(cc, [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] > (3 * UP) ** 2])
        grown = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2).astype(bool) & silhouette
        if name == "shield":
            # when the shield is the ink's color, a shallow overlap shows as a ghost line at
            # small sizes; the outline around the panels is thick enough to tuck well under
            tuck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (73, 73))
            grown |= cv2.dilate(mask.astype(np.uint8), tuck).astype(bool) & ink
        layers[name] = mask_to_path(grown)
    layers["ink"] = mask_to_path(ink)
    return layers


if __name__ == "__main__":
    out = {"line": trace_line_art(), "color": trace_color(), "box": [218, 75, 806, 757]}
    (HERE / "cat_paths.json").write_text(json.dumps(out))
    sizes = {k: len(v) // 1024 for k, v in out["color"].items()}
    print("line KB", len(out["line"]) // 1024, "color KB", sizes)
