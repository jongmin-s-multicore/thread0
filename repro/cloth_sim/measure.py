"""Cloth size measurement, the same HSV rule as `measure` in repro/eval/eval_acwm_phys_quant.py (acwm_cloth_move):
cloth = orange (hue 8-16, saturation > 120, value > 80) or pink (hue 158-170, saturation > 60, value > 80); the size is the pixel count.
Kept here without the torch/hydra imports of the evaluation module (the generator runs in a plain numpy environment)."""
import cv2
import numpy as np


def _hue(hsv, lo, hi, s, v=80):
    h = hsv[..., 0]
    m = (h >= lo) & (h <= hi) if lo <= hi else ((h >= lo) | (h <= hi))
    return m & (hsv[..., 1] > s) & (hsv[..., 2] > v)


def cloth_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return _hue(hsv, 8, 16, 120) | _hue(hsv, 158, 170, 60)


def cloth_pixels(rgb):
    """number of cloth pixels in an RGB uint8 frame (any resolution; the ACWM numbers quoted in the README are for 512x512 frames)"""
    return int(cloth_mask(rgb).sum())
