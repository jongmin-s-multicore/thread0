"""V-decode again by design 34 (results/lab/design/20261209_multi_amount: a pixel tolerance in place of the bit equality of 5, because the float32 round
trip of the standardization changed a pixel), with the size of every difference written. Coder1 2026-12-09. ma_eval.py, encdec.npz and vdecode.json are read, never changed; no row file depends on this.

For every amount, the first two episodes, with each cell's token statistics: the cached tokens standardized and turned back (exactly ma_eval.cmd_encdec's
lines), drawn and counted (A), against px/encdec of encdec.npz (B). A cell (statistics, amount, episode) passes when every frame has |A - B| <= 10 px and
|sum A - sum B| / sum B <= 1e-3 (a cell with sum B = 0 passes only when sum A = 0); passed = every such cell passes. Also written, outside the rule: the
cached tokens drawn once more without the round trip (path "redraw").
-> <MA_RUNS>/decoder/vdecode_v2.json (never overwritten). Same machine, card, env and cwd as the encdec stage:
python ma_vdecode_v2.py [--device cuda]      (exit 0 passed, 1 not passed)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ma_eval as M  # noqa: E402


MAX_FRAME_PX, MAX_REL_SUM = 10, 1e-3  # design 34


def cell_of(ref, got):
    """ref = B (Enc-Dec), got = A; both (frames,) sand pixel counts"""
    d = np.abs(got - ref)
    sa, sb = float(got.sum()), float(ref.sum())
    rel = abs(sa - sb) / sb if sb > 0 else (0.0 if sa == sb else None)
    return {"max_diff_px": int(d.max()), "frames_differing": int((d > 0).sum()), "sum_A_px": int(sa), "sum_B_px": int(sb), "rel_sum_diff": rel,
            "passes": bool(d.max() <= MAX_FRAME_PX and rel is not None and rel <= MAX_REL_SUM)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    import torch
    P, G, E = M.lab_env()
    import lc6p_decoder as D
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = M.fresh(M.RUNS / "decoder" / "vdecode_v2.json")
    prep, pmeta = M.load_prep()
    ed = dict(np.load(M.RUNS / "prep" / "encdec.npz", allow_pickle=False))
    emeta = json.loads(str(ed.pop("meta")))
    if M.sha256(M.DEC) != emeta["decoder"]["sha256"] or M.sha256(M.RUNS / "prep" / "prep.npz") != emeta["prep_sha256"]:
        raise SystemExit("the decoder or the prep is not the one of encdec.npz")
    v1 = json.load(open(M.RUNS / "decoder" / "vdecode.json"))
    dec = D.load_decoder(str(M.DEC), dev)
    stats = {}
    for cell in ("single", "multi"):
        s = np.load(M.STORE / cell / "token_stats.npz")
        stats[cell] = (torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev), torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev))
    per = {}
    for x in pmeta["amounts"]:
        tok = np.load(M.RUNS / "prep" / f"tok_{x}.npy", mmap_mode="r")
        for i in range(min(2, len(tok))):
            ref = ed[f"px/encdec/{x}"][i]
            per.setdefault(x, []).append({"episode": i, "path": "redraw", **cell_of(ref, M.count_u8(G, M.draw(dec, np.array(tok[i]), dev)))})
            for cell, (mu, sd) in stats.items():
                t = torch.from_numpy(np.array(tok[i])).to(dev).float()
                back = ((t - mu) / sd) * sd + mu
                per[x].append({"episode": i, "path": cell, **cell_of(ref, M.count_u8(G, M.draw(dec, back.cpu().numpy(), dev)))})
        print(f"vdecode {x}", flush=True)
    cells = [c for v in per.values() for c in v]
    trips = [c for c in cells if c["path"] != "redraw"]
    rels = [c["rel_sum_diff"] for c in trips]
    res = {"passed": all(c["passes"] for c in trips), "rule": {"design": 34, "max_frame_diff_px": MAX_FRAME_PX, "max_rel_sum_diff": MAX_REL_SUM},
           "cells": len(trips), "cells_passing": sum(c["passes"] for c in trips),
           "found": {"max_frame_diff_px": max(c["max_diff_px"] for c in trips), "max_rel_sum_diff": None if None in rels else max(rels),
                     "redraw_max_diff_px": max(c["max_diff_px"] for c in cells if c["path"] == "redraw")},
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "per_amount": per, "episodes_per_amount": 2,
           "decoder_sha256": emeta["decoder"]["sha256"], "prep_sha256": emeta["prep_sha256"], "encdec_sha256": M.sha256(M.RUNS / "prep" / "encdec.npz"),
           "vdecode_v1": {"passed": v1["passed"], "utc": v1["utc"]}, "utc": M.utc(),
           "code_sha256": {"ma_vdecode_v2.py": M.sha256(__file__), "ma_eval.py": M.sha256(M.__file__)}}
    out.write_text(json.dumps(res, indent=1))
    print(f"passed {res['passed']} ({res['cells_passing']}/{res['cells']} cells) found {res['found']} -> {out}", flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
