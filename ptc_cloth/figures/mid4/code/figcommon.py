"""Shared look and helpers of the cloth mid4 paper figures (Lab and Paper 2026-12-08; Coder2). Paper style: Computer Modern (matplotlib's cmr10 and
mathtext cm, no LaTeX install), muted colors, framed axes with inward ticks, small labels, no title. cmr10 has no en dash or arrow glyphs: ranges use a
hyphen or a math minus."""
import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DINO_WORK") or HERE.parents[2])

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.top": True, "ytick.right": True,
                     "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})

# one fixed encoding for every figure: Real black, DINO-WM grey, M muted orange, PT-C teal
ROWS = {"Real": {"color": "#111111", "ls": "-", "marker": None},
        "B": {"name": "DINO-WM", "color": "#7a7a7a", "ls": "-", "marker": "s"},
        "M": {"name": "M (DINO-WM + PT-C recipe)", "color": "#b8722c", "ls": "-", "marker": "^"},
        "C": {"name": "PT-C", "color": "#1f6f78", "ls": "-", "marker": "o"}}
EXTRA_COLORS = ["#7b3f61", "#4b5d2a", "#3d4f7c"]
BAND_GREY = "#e6e6e6"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten (give a new --out)")
    return p


def save(fig, out_stem, record):
    """<stem>.png, <stem>.pdf and <stem>.json (the plotted values and their sources); none is overwritten"""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf, js = (fresh(out_stem.with_suffix(x)) for x in (".png", ".pdf", ".json"))
    fig.savefig(png, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    record = dict(record, made_utc=utc(), png=str(png), pdf=str(pdf))
    js.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {png}, {pdf}, {js}", flush=True)
