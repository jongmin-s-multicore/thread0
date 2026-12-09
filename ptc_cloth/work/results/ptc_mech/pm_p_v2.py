"""PT-C mechanism, candidate P v2: V-rerun as design 52 says, and M1-M3 on the rows that pass it (design results/lab/design/20261208_ptc_mechanism/design.md 29,
51, 52; Engineer, Designer, Lab 2026-12-08; Coder). pm_p_roll.py and pm_p.py (passed, SHA256SUMS_pm_p da0dbe30) are used unchanged.

vrerun2 (52): per row and set, against the stored evaluation of the same checkpoint (pm_p_roll.STORED; rows 0-19, steps 4-12):
  1 token: the stored token cells that exist, roll_mean (episodes, 13, 384: the mean over the 196 de-standardized rollout tokens) and video_tokens row 0
    ((13, 196, 384) float16, de-standardized) where stored, against the same cells of the rerun (de-standardized with the condition's statistics);
    token_rel_max = max |rerun - stored| / max |stored| over the cells; passed1 = token_rel_max <= 1e-2; when no cell is stored, token_skipped = true and
    passed1 = null.
  2 pixel: per (episode, step) r = |px - px_stored| / max(px_stored, 1); px_over_5e2 = count(r > 5e-2), passed2 = px_over_5e2 == 0; also px_over_1e3 (count),
    px_over_1e3_ratio, px_rel_max (recorded, not a pass condition).
  3 the read quantities: g(k) = sigma_g ln(px(k) / px_pair(k)) per episode (51.7; sigma_g = +1 on the small side a010, -1 otherwise), its episode mean per
    step for the rerun and the stored px; g_mean_absdiff_max = max over the nine steps of |difference|; on a420 also u = -ln(sum px / sum px_pair) / d (51.8,
    d the 100-episode set constant) for both, u_absdiff; passed3 = g_mean_absdiff_max <= 0.01 and (u_absdiff <= 0.01 on a420).
  Per row: readable = every set passes 2 and 3; passed1 = all sets with tokens pass 1 (null when none has tokens); card_stored (the stored file's device
  record); the row is used when readable (52: 1 alone failing is written, the row is used).
  -> p/v_rerun_v2.json {rows: {row: {set: {...}}}, row_summary: {row: {readable, passed1, passed2, passed3, token_rel_max, px_over_1e3, px_cells,
     card_stored, stored_file}}, readable_rows, unreadable_rows, passed (= every row readable), thresholds}
m1, m2, m3 (v2): pm_p's commands on the readable rows only (pm_p_roll.ROWS and pm_p.SEEDS filtered). The json gains "seeds" (the readable seeds per row),
  "seeds_design" (29.1's), "unreadable" {row: "읽지 못함 (check: V-rerun)"}; a row whose every seed is unreadable has rows[row] = {"unreadable": ...}.
oracles: prints the readable rows among B_s1..3, M_s0..2, C_s0..2 (for the runner's M3 loop).
usage: CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_p_v2.py vrerun2
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pm_p as P  # noqa: E402
import pm_p_roll as PR  # noqa: E402

OUT = P.OUT
TOK_TOL, PX_BIG, PX_SMALL, Q_TOL = 1e-2, 5e-2, 1e-3, 0.01
UNREAD = "읽지 못함 (check: V-rerun)"
LABEL = {"B": "mid4_s{k}_e15", "all9lr": "all9lr_s{k}_e30"}
SIGMA_G = {"a010": 1.0}


def stored_file(row):
    fam, k = PR.family(row), PR.seed_of(row)
    f, tmpl = PR.STORED[fam]
    return PR.STORED_RTF0 if (fam == "RTF" and k == 0) else Path(str(f).format(k=k)), tmpl


def card_of(f, z):
    try:
        if "meta" in z.files:
            m = json.loads(str(z["meta"]))
            return str(m.get("device", m.get("card", "unknown")))
    except (ValueError, TypeError):
        pass
    j = f.with_suffix(".json")
    if j.exists():
        return str(json.load(open(j)).get("device", "unknown"))
    return "unknown"


def stats(cond):
    return P.stats(cond)


def token_cells(row, cond, lab, key, z, st):
    """[(source, rerun array, stored array)] for the stored token cells of this row and set"""
    fam, k = PR.family(row), PR.seed_of(row)
    pre = f"{LABEL[fam].format(k=k)}/" if fam in LABEL else ""
    tok = np.load(OUT / "tokens" / row / f"{lab}.npy").astype(np.float64)                   # (n, 13, 196, 384) standardized
    mu, sd = st
    raw = tok * sd + mu
    n = tok.shape[0]
    out = []
    rk = f"roll_mean/{pre}{key}"
    if rk in z.files:
        out.append((rk, raw[:, 4:].mean(2), np.asarray(z[rk], np.float64)[:n, 4:]))
    vk = f"video_tokens/{pre}{key}/0"
    if vk in z.files:
        out.append((vk, raw[0, 4:], np.asarray(z[vk], np.float64)[4:]))
    return out


def g_of(px, pair, sign):
    with np.errstate(all="ignore"):
        return sign * np.log(px / pair)


def cmd_vrerun2(a):
    fj = P.fresh(OUT / "v_rerun_v2.json")
    vr = np.load(P.VREAD)
    res = {"check": "V-rerun (design 52): 1 token cells <= 1e-2 (skipped when none is stored), 2 no pixel cell above 5e-2, 3 g(k) episode means and u (4.2x) "
                    "within 0.01 absolute; a row is readable when every set passes 2 and 3",
           "thresholds": {"token": TOK_TOL, "pixel_big": PX_BIG, "pixel_recorded": PX_SMALL, "g_u_abs": Q_TOL}, "rows": {}, "row_summary": {}, "utc": P.utc(),
           "code_sha256": {"pm_p_v2.py": P.sha256(__file__), "pm_p_roll.py": P.sha256(PR.__file__), "pm_p.py": P.sha256(P.__file__)}}
    d420 = P.d_of("pr420/a420")
    for cond, rows in PR.ROWS.items():
        st = stats(cond)
        for row in rows:
            if not (OUT / f"roll_{row}.json").exists():
                res["row_summary"][row] = {"readable": False, "missing": True}
                continue
            f, tmpl = stored_file(row)
            z = np.load(f)
            res["rows"][row] = {}
            tot = {"p1": [], "p2": [], "p3": [], "tok": [], "o1": 0, "cells": 0}
            for lab, key in PR.SETS[cond].items():
                px = np.load(OUT / "px" / row / f"{lab}.npy")[:, 4:]
                n = px.shape[0]
                old = np.asarray(z[tmpl.format(k=PR.seed_of(row), key=key)], np.float64)[:n, 4:]
                r = np.abs(px - old) / np.maximum(old, 1.0)
                cells = token_cells(row, cond, lab, key, z, st)
                if cells:
                    tr = max(float(np.abs(a_ - b_).max() / max(np.abs(b_).max(), 1e-300)) for _, a_, b_ in cells)
                    p1 = tr <= TOK_TOL
                else:
                    tr, p1 = None, None
                pair = np.asarray(vr[f"px_pair/{key}"], np.float64)[:n, 4:]
                sg = SIGMA_G.get(lab, -1.0)
                gd = float(np.max(np.abs(np.nanmean(g_of(px, pair, sg), 0) - np.nanmean(g_of(old, pair, sg), 0))))
                rec = {"token_rel_max": tr, "token_source": [c[0] for c in cells], "token_skipped": not cells, "passed1": p1,
                       "px_rel_max": float(np.nanmax(r)), "px_over_1e3": int((r > PX_SMALL).sum()), "px_over_1e3_ratio": float((r > PX_SMALL).mean()),
                       "px_over_5e2": int((r > PX_BIG).sum()), "px_cells": int(r.size), "g_mean_absdiff_max": gd}
                rec["passed2"] = bool(np.isfinite(r).all() and rec["px_over_5e2"] == 0)
                p3 = gd <= Q_TOL
                if lab == "a420":
                    u = lambda x: float(-np.log(x.sum() / pair.sum()) / d420)
                    rec["u_absdiff"] = abs(u(px) - u(old))
                    p3 = p3 and rec["u_absdiff"] <= Q_TOL
                else:
                    rec["u_absdiff"] = None
                rec["passed3"] = bool(p3)
                res["rows"][row][lab] = rec
                tot["p2"].append(rec["passed2"])
                tot["p3"].append(rec["passed3"])
                if p1 is not None:
                    tot["p1"].append(p1)
                    tot["tok"].append(tr)
                tot["o1"] += rec["px_over_1e3"]
                tot["cells"] += rec["px_cells"]
            res["row_summary"][row] = {"readable": bool(all(tot["p2"]) and all(tot["p3"])), "passed1": (all(tot["p1"]) if tot["p1"] else None),
                                       "passed2": all(tot["p2"]), "passed3": all(tot["p3"]), "token_rel_max": max(tot["tok"]) if tot["tok"] else None,
                                       "px_over_1e3": tot["o1"], "px_cells": tot["cells"], "card_stored": card_of(f, z), "stored_file": str(f),
                                       "stored_sha256": P.sha256(f)}
            print(f"V-rerun v2 {row}", flush=True)
    res["readable_rows"] = [r for r, v in res["row_summary"].items() if v["readable"]]
    res["unreadable_rows"] = [r for r, v in res["row_summary"].items() if not v["readable"]]
    res["passed"] = not res["unreadable_rows"]
    P.PR.write_json(fj, res)
    print(f"V-rerun v2: written ({len(res['readable_rows'])} readable rows)", flush=True)
    return 0


def readable():
    j = json.load(open(OUT / "v_rerun_v2.json"))
    return set(j["readable_rows"])


def filtered():
    ok = readable()
    design = {k: list(v) for k, v in P.SEEDS.items()}
    PR.ROWS = {c: [r for r in rows if r in ok] for c, rows in PR.ROWS.items()}
    P.SEEDS = {f: [s for s in ss if f"{f}_s{s}" in ok] for f, ss in design.items()}
    P.SEEDS = {f: ss for f, ss in P.SEEDS.items() if ss}
    unread = {f"{f}_s{s}": UNREAD for f, ss in design.items() for s in ss if f"{f}_s{s}" not in ok}
    return design, unread


def patch_json(name, design, unread, fams):
    f = OUT / name
    j = json.load(open(f))
    j["seeds_design"] = {k: design.get(k, []) for k in fams}
    j["seeds"] = {k: P.SEEDS.get(k, []) for k in fams}
    j["unreadable"] = {r: v for r, v in unread.items() if PR.family(r) in fams}
    for fam in fams:
        if not P.SEEDS.get(fam):
            j.setdefault("rows", {})[fam] = {"unreadable": UNREAD}
    j["v_rerun"] = {"file": str(OUT / "v_rerun_v2.json"), "sha256": P.sha256(OUT / "v_rerun_v2.json")}
    j["code_sha256"] = dict(j.get("code_sha256", {}), **{"pm_p_v2.py": P.sha256(__file__)})
    PR.write_json(f, j)


def cmd_m(which):
    design, unread = filtered()
    fams = list(design) if which != "m3" else ["B", "M", "C"]
    if which == "m3":
        P.SEEDS = {f: ss for f, ss in P.SEEDS.items() if f in fams}
    rc = {"m1": P.cmd_m1, "m2": P.cmd_m2, "m3": P.cmd_m3}[which](None)
    patch_json(f"{which}.json", design, unread, fams)
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else ""
    if cmd == "vrerun2":
        return cmd_vrerun2(None)
    if cmd in ("m1", "m2", "m3"):
        return cmd_m(cmd)
    if cmd == "oracles":
        ok = readable()
        print(" ".join(r for r in PR.ROWS["mid4"] if r in ok))
        return 0
    raise SystemExit("commands: vrerun2, m1, m2, m3, oracles")


if __name__ == "__main__":
    sys.exit(main())
