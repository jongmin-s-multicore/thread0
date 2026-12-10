"""Measurements on 360 x 360 Pour Water frames, the same for the original ACWM frames and ours (Coder0 2026-12-09; CPU, no model value).
water_mask: (B - R > 40) and (B - G > 5) (design 20261209_water_acwm_match 2). probe(frame): the water block (largest connected component of the mask), its bbox, the cup's wire lines (gray pixels,
150 < gray < 225, channel spread < 8): the top line, the left and right outer columns in the band between the top line and the water; cup_w, cup_h (top line to water bottom + 6, as cup_probe.py)
and the share of water pixels outside the cup's box (droplets). band_px: water pixels in the catching box's band (the 224 screen x 87-193, y 140-187 scaled to 360)."""
import numpy as np

W = 360
BAND = (int(round(87 / 224 * W)), int(round(193 / 224 * W)), int(round(140 / 224 * W)), int(round(187 / 224 * W)))   # x0, x1, y0, y1 (360 screen)


def water_mask(img):
    a = np.asarray(img).astype(np.int16)
    return (a[..., 2] - a[..., 0] > 40) & (a[..., 2] - a[..., 1] > 5)


def hsv_mask(img):
    """the October tool's water mask (OpenCV HSV: hue 98-110, saturation > 70, value > 100); design 17 compares its pixel counts with the colour rule's"""
    import cv2
    h = cv2.cvtColor(np.ascontiguousarray(np.asarray(img, np.uint8)), cv2.COLOR_RGB2HSV)
    return (h[..., 0] >= 98) & (h[..., 0] <= 110) & (h[..., 1] > 70) & (h[..., 2] > 100)


def band_px(mask):
    x0, x1, y0, y1 = BAND
    return int(mask[y0:y1, x0:x1].sum())


def probe(frame):
    """dict of the frame-0 measures, or None when no water block / no cup wire is found"""
    from scipy import ndimage
    f = np.asarray(frame).astype(np.int16)
    w = water_mask(f)
    if int(w.sum()) < 300:
        return None
    lab, n = ndimage.label(w)
    sizes = ndimage.sum(w, lab, range(1, n + 1))
    big = lab == (1 + int(np.argmax(sizes)))
    by, bx = np.nonzero(big)
    x0, x1, y0, y1 = int(bx.min()), int(bx.max()), int(by.min()), int(by.max())
    g = f.mean(-1)
    spread = f.max(-1) - f.min(-1)
    gray = (g > 150) & (g < 225) & (spread < 8)
    c0, c1 = max(x0 - 20, 0), min(x1 + 21, W)
    rows = np.nonzero(gray[20:y0, c0:c1].any(1))[0]
    if len(rows) == 0:
        return None
    top = int(rows.min()) + 20
    band = gray[top + 6:max(y0 - 6, top + 7), c0:c1]
    cs = np.nonzero(band.any(0))[0]
    if len(cs) < 2:
        return None
    left, right = int(cs.min()) + c0, int(cs.max()) + c0
    inside = np.zeros_like(w)
    inside[top:min(y1 + 7, W), left:right + 1] = True
    return {"water_px": int(w.sum()), "block_px": int(big.sum()), "x0": x0, "x1": x1, "y0": y0, "y1": y1, "top": top, "left": left, "right": right, "cup_w": right - left,
            "cup_h": y1 + 6 - top, "water_w": x1 - x0, "water_h": y1 - y0, "fill": (y1 - y0) / (y1 + 6 - top), "centre_col": (left + right) / 2.0,
            "outside_share": float((w & ~inside).sum() / max(int(w.sum()), 1))}
