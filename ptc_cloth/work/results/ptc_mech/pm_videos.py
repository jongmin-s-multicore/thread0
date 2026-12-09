"""PT-C mechanism videos (design results/lab/design/20261208_ptc_mechanism/design.md 8; Lab 2026-12-08; Coder). dino_wm env, cwd thread0-clothsize with
repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=). Pictures only; no verdict uses them.

No model is run. Every model panel draws the rollout tokens that the row's evaluation already stored (video_tokens/<set>/<row>, rows 0 and 50 of
nine/ind, ln1/a010 and pr420/a420), with the shared decoder pair D_(n mod 2) (lc6p_vread.draw), as results/video_tools/vt_cloth.py draws its panels.
vt_cloth (strip), onestep_videos (label boxes, mp4 writer, cloth px), lc6p_videos (score412, rel_max) and vt_png (save_png) are imported unchanged; the loop
below is vt_cloth.make's loop for the rollout version only (vt_cloth.make always makes the one-step version too, and the stored files have no one-step tokens).

board "rows" (8): GT | DINO-WM mid4 (B) | M | PT-C mid4 (C) | E3 | E6 | E4 | E5
  B   runs/cloth_mid4/eval/dino_mid4.npz label mid4_s<b>_e15, b = the seed of the earlier videos (results/cloth_mid4/videos_followup/videos.json seeds.B)
  M   runs/cloth_mid4/eval/M_s<k>_e30.npz, C  PTC_s<k>_e30.npz, k = seeds.M / seeds.C of the same file (design 8: stored rows keep the earlier seed)
  E3, E6  runs/ptc_mech/eval/<ROW>_s0_e30.npz (new rows: seed 0, the last checkpoint)
  E4, E5  runs/ptc_mech/eval/dino_pm.npz labels E4_s0_e15, E5_s0_e15 (E5 = the chosen version, eval/e5_choice.json)
  episodes: pr420/a420 rows 0 and 50 (4.2x), nine/ind row 0 (1.0x). nine/a248 (2.48x) has no stored tokens: not drawn (recorded in videos.json "not_drawn").
  A row whose stored file or label is missing is left out of the board and recorded in videos.json "missing" (the runner can make the board again in a new
  folder once that evaluation is there).
board "e2" (design 8): GT | PT-C mid4 (C) | C, p swapped (E2 a) | C, p shuffled (E2 b): C seed 1 e30, pr420/a420 row 0, from
  runs/cloth_mid4/eval/PTC_s1_e30.npz and runs/ptc_mech/e2/C_s1_<swap|shuffle>_e30.npz; each E2 file's meta pair_sha256 must equal the sha256 of the C file.
Checks per panel and episode (written, nothing stops on them): px_steps_differ (steps 4-12 whose drawn cloth px differs from the stored px/roll (PT) or
  px/roll_shared (DINO-WM) of that row), roll_mean_rel_max (the mean token of steps 4-12 against the stored roll_mean, relative; the stored tokens are float16),
  frames_0_3_equal_eval_tokens (whether the panel's frames 0-3 equal the evaluation tokens of the real frames; false for the DINO-WM panels, whose
  frames 0-3 are their own encode_obs of the real frames, as in the earlier videos).
Outputs (never overwritten): <out>/<board>/<stem>.mp4, half_speed/, grid.mp4 (row 0 of each set), png/<stem>_step<04|08|12>.png; <out>/videos.json, README.md.
  File stems carry the seeds: <set>_<episode>_Bs<b>_MCs<k>_Xs0 (rows board), <set>_<episode>_Cs1 (e2 board).
usage (cwd thread0-clothsize, env sourced):
  CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_mech/pm_videos.py --out runs/ptc_mech/videos [--threads 6]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
MID4_EVAL = Path(os.environ.get("PM_MID4_EVAL") or ROOT / "runs" / "cloth_mid4" / "eval")
PM_RUNS = Path(os.environ.get("PM_RUNS") or ROOT / "runs" / "ptc_mech")
OLD_VIDEOS = Path(os.environ.get("PM_OLD_VIDEOS") or ROOT / "results" / "cloth_mid4" / "videos_followup" / "videos.json")
ROWS_SETS = (("pr420/a420", "OoD", "4.2x", (0, 50)), ("nine/ind", "InD (not trained)", "1.0x", (0,)))
E2_SETS = (("pr420/a420", "OoD", "4.2x", (0,)),)
NOT_DRAWN = {"nine/a248": "2.48 배: 평가 file 에 저장된 rollout token 이 없다 (video_tokens 는 nine/ind, ln1/a010, pr420/a420 의 row 0, 50 뿐)"}
E2_SEED, CK, TF_CK = 1, 30, 15


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Stored:
    """a panel that draws the rollout tokens stored by the row's evaluation"""

    def __init__(self, name, path, lab=None):
        self.name, self.path, self.lab = name, Path(path), lab
        self.z = np.load(self.path, allow_pickle=False)
        self.pre = f"{lab}/" if lab else ""
        self.pxk = "px/roll_shared/" if lab else "px/roll/"
        self.sha = sha256(self.path)

    def has(self, key, row):
        return f"video_tokens/{self.pre}{key}/{row}" in self.z.files

    def roll(self, c):
        return np.asarray(self.z[f"video_tokens/{self.pre}{c.key}/{c.row}"], np.float32)

    def check(self, LV, c, toks, px):
        rm = self.z[f"roll_mean/{self.pre}{c.key}"][c.row, 4:]
        st = np.asarray(self.z[f"{self.pxk}{self.pre}{c.key}"][c.row, 4:])
        return {"roll_mean_rel_max": float(LV.rel_max(toks[4:].mean(1), rm)), "px_steps_differ": int(np.sum(np.asarray(px[4:]) != st)),
                "frames_0_3_equal_eval_tokens": bool(np.array_equal(toks[:4].astype(np.float16), np.asarray(c.tok13[:4], np.float16)))}

    def record(self):
        r = {"file": str(self.path), "sha256": self.sha}
        if self.lab:
            r["label"] = self.lab
        if "meta" in self.z.files:
            m = json.loads(str(self.z["meta"]))
            r.update({k: m.get(k) for k in ("run", "step", "seed", "weights_sha256", "e2_variant", "pair_sha256") if k in m})
        return r


def seeds_of(old_videos):
    s = json.load(open(old_videos))["seeds"]
    return int(s["B"]), int(s["M"]), int(s["C"])


def row_panels(mid4_eval, pm_runs, b, km, kc):
    """the panels of the rows board, in the order of design 8, and the missing ones"""
    want = [("DINO-WM mid4 (B)", Path(mid4_eval) / "dino_mid4.npz", f"mid4_s{b}_e{TF_CK}"),
            ("M", Path(mid4_eval) / f"M_s{km}_e{CK}.npz", None),
            ("PT-C mid4 (C)", Path(mid4_eval) / f"PTC_s{kc}_e{CK}.npz", None),
            ("E3 (C without p)", Path(pm_runs) / "eval" / f"E3_s0_e{CK}.npz", None),
            ("E6 (M, delta out)", Path(pm_runs) / "eval" / f"E6_s0_e{CK}.npz", None),
            ("E4 (local conv)", Path(pm_runs) / "eval" / "dino_pm.npz", f"E4_s0_e{TF_CK}"),
            ("E5 (history 4)", Path(pm_runs) / "eval" / "dino_pm.npz", f"E5_s0_e{TF_CK}")]
    arms, missing = [], {}
    for name, p, lab in want:
        if not p.exists():
            missing[name] = f"파일 없음: {p}"
            continue
        a = Stored(name, p, lab)
        lack = [f"{k}/{r}" for k, _, _, rows in ROWS_SETS for r in rows if not a.has(k, r)]
        if lack:
            missing[name] = f"{p.name}{':' + lab if lab else ''} 에 video_tokens 없음 ({', '.join(lack)})"
            continue
        arms.append(a)
    return arms, missing


def e2_panels(mid4_eval, pm_runs):
    c = Stored("PT-C mid4 (C)", Path(mid4_eval) / f"PTC_s{E2_SEED}_e{CK}.npz")
    arms, missing = [c], {}
    for v, name in (("swap", "C, p swapped (E2 a)"), ("shuffle", "C, p shuffled (E2 b)")):
        p = Path(pm_runs) / "e2" / f"C_s{E2_SEED}_{v}_e{CK}.npz"
        if not p.exists():
            missing[name] = f"파일 없음: {p}"
            continue
        a = Stored(name, p)
        pair = json.loads(str(a.z["meta"])).get("pair_sha256")
        if pair != c.sha:
            raise SystemExit(f"{p}: meta pair_sha256 differs from the sha256 of {c.path}")
        arms.append(a)
    return arms, missing


def board(arms, out, sets, suffix, gt_size_label, threads):
    """vt_cloth.make's loop, rollout version only, over stored tokens"""
    sys.path.insert(0, str(ROOT / "results" / "video_tools"))
    import vt_cloth as VT
    OV, LV, P, MC, MV, torch, vt_png = VT.OV, VT.LV, VT.P, VT.MC, VT.MV, VT.torch, VT.vt_png
    L = MC.L
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    P.dino_env()
    import h5py
    import lc6p_decoder as D
    import lc6p_vread as VR
    from cloth_size_eval2 import objects
    MV.FPS, MV.HOLD = MC.FPS, MC.HOLD
    dec_dir = Path(P.DEC)
    decs = {q: D.load_decoder(dec_dir / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    panels = [a.name for a in arms]
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(MC.COUNTS, allow_pickle=False)
    out = Path(out)
    (out / "half_speed").mkdir(parents=True, exist_ok=True)
    vids, grid, pngs = [], [], {}
    t0 = time.time()
    with h5py.File(MC.EVAL_H5, "r") as eh:
        for key, rng_txt, size, rows in sets:
            names = [x.decode() for x in eh[key + "/names"][:]]
            if ev["sets"][key]["names"] != names[: len(ev["sets"][key]["names"])]:
                raise SystemExit(f"{key}: the token index names differ from eval_sets.h5")
            tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            for r in rows:
                num = int(ev["sets"][key]["numbers"][r])
                q = num % 2
                gt = eh[key + "/pixels"][r * L.T_RAW: (r + 1) * L.T_RAW][L.RAW5]
                c = VT.Ctx(key=key, row=r, name=names[r], number=num, tok13=np.asarray(tokf[r][P.L.RAW5]))
                px_real = MC.cloth_px(gt, objects)
                stem = f"{key.split('/')[1]}_{os.path.splitext(names[r])[0]}{suffix}"
                toks = {a.name: a.roll(c) for a in arms}
                imgs = {p: VR.draw(decs[q], toks[p], dev) for p in panels}
                px = {p: MC.cloth_px(imgs[p], objects) for p in panels}
                sc = {p: float(LV.score412(px[p], px_real)) for p in panels}
                bp = min(panels, key=lambda p: (sc[p], panels.index(p)))
                frames = VT.strip(gt, imgs, panels, ["GT", f"{rng_txt} {size}"], bp, "rollout")
                MV.write_mp4(frames, str(out / f"{stem}.mp4"))
                MV.write_mp4(frames, str(out / "half_speed" / f"{stem}.mp4"), repeat=2)
                for k in vt_png.STEPS:
                    pf = out / "png" / f"{stem}_step{k:02d}.png"
                    eq = vt_png.save_png(frames[k], pf)
                    pngs[str(pf.relative_to(out.parent))] = {"sha256": vt_png.sha256(pf), "equal": eq, "step": k, "video": f"{out.name}/{stem}.mp4"}
                if r == rows[0]:
                    grid.append(frames)
                vids.append({"set": key, "range": rng_txt, "size": size, "row": r, "episode": names[r], "episode_number": num, "decoder_parity": q,
                             "video": f"{out.name}/{stem}.mp4", "gt_px_equal_counts": bool(np.array_equal(px_real, np.asarray(counts[f"px/{key}"][r], float))),
                             "border": bp, "score_mean_abs_ln_px_ratio_steps_4_12": sc,
                             "checks": {a.name: a.check(LV, c, toks[a.name], px[a.name]) for a in arms}})
                print(f"[{out.name} {key}/{r}] {stem} {time.time() - t0:.0f}s", flush=True)
    gframes = [np.concatenate([g[t] for g in grid], 0) for t in range(13)]
    MV.write_mp4(gframes, str(out / "grid.mp4"))
    MV.write_mp4(gframes, str(out / "half_speed" / "grid.mp4"), repeat=2)
    code = {"vt_cloth.py": sha256(VT.__file__), "vt_png.py": sha256(vt_png.__file__), "onestep_videos.py": sha256(OV.__file__), "lc6p_videos.py": sha256(LV.__file__)}
    return {"panels": ["GT"] + panels, "videos": vids, "pngs": pngs, "fps": MC.FPS, "hold_frames": MC.HOLD,
            "decoders": {f"D{q}": sha256(dec_dir / f"D{q}" / "decoder.pt") for q in (0, 1)}, "code_sha256": code}


def readme(V):
    L_ = ["# PT-C 기전 영상 (설계 8절)", "",
          "모델을 다시 돌리지 않았다. 각 행의 평가가 저장한 rollout token (row 0, 50) 을 LC6-patch 의 함께 쓰는 decoder 쌍으로 그렸다 (episode 번호 n 은 D_(n mod 2)). "
          "frame 0–3 은 실제, 4–12 는 model 이 자기 출력을 이어 쓴 rollout 이다. 판정에 쓰지 않는 그림이다.", "",
          f"- 13 frame 을 {V['fps']} fps 로 보이고 끝 frame 은 1 초 둔다. 판마다 `half_speed/`, `grid.mp4` (set 마다 row 0), `png/` (step 4, 8, 12, 압축 없음) 가 있다.",
          "- 테두리: step 4–12 의 |ln(model 천 px ÷ 실제 천 px)| 평균이 가장 작은 칸.",
          f"- seed: B {V['seeds']['B']} (epoch 15), M {V['seeds']['M']}, C {V['seeds']['C']} (epoch 30), 새 행 E3, E6 은 seed 0 epoch 30, E4, E5 는 seed 0 epoch 15. "
          f"E2 판은 C seed {E2_SEED} epoch 30 이다.", ""]
    for b, nm in (("rows", "행의 판"), ("e2", "E2 판")):
        if b not in V["boards"]:
            continue
        B = V["boards"][b]
        pn = B["panels"][1:]
        L_ += [f"## {nm}", "", f"칸: {' | '.join(B['panels'])}", ""]
        if B.get("missing"):
            L_ += ["빠진 칸: " + "; ".join(f"{k} ({v})" for k, v in B["missing"].items()), ""]
        L_ += ["| video | set | " + " | ".join(pn) + " | 테두리 |", "|---|---|" + "---|" * len(pn) + "---|"]
        for v in B["videos"]:
            sc = v["score_mean_abs_ln_px_ratio_steps_4_12"]
            L_.append(f"| `{v['video']}` | {v['range']} {v['size']} | " + " | ".join(f"{sc[p]:.3f}" for p in pn) + f" | {v['border']} |")
        L_ += ["", "| video | " + " | ".join(f"{p}: px 다른 step" for p in pn) + " |", "|---|" + "---|" * len(pn)]
        for v in B["videos"]:
            L_.append(f"| `{v['video']}` | " + " | ".join(str(v["checks"][p]["px_steps_differ"]) for p in pn) + " |")
        L_ += [""]
    L_ += ["## 그리지 않은 것", ""] + [f"- {k}: {v}" for k, v in V["not_drawn"].items()] + [""]
    L_ += ["px 다른 step: 이 머신의 CPU 로 그린 천 px 가 평가 때 GPU 로 그린 px 와 다른 step 수 (9 step 가운데). 숫자 칸은 step 4–12 의 |ln(model 천 px ÷ 실제 천 px)| "
           "평균이다 (1 보다 작은 수는 1 로 둠).", ""]
    return "\n".join(L_) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mid4_eval", default=str(MID4_EVAL))
    ap.add_argument("--pm_runs", default=str(PM_RUNS))
    ap.add_argument("--old_videos", default=str(OLD_VIDEOS))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--boards", default="rows,e2")
    ap.add_argument("--max_eps", type=int, default=0, help="tests only: the first n episodes of each board")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: never overwritten")
    b, km, kc = seeds_of(a.old_videos)
    t0 = time.time()
    V = {"title": "PT-C mechanism videos (design 8)", "seeds": {"B": b, "M": km, "C": kc, "new_rows": 0, "e2_C": E2_SEED}, "boards": {}, "not_drawn": dict(NOT_DRAWN),
         "device": "cpu", "threads": a.threads}
    e5c = Path(a.pm_runs) / "eval" / "e5_choice.json"
    V["e5_choice"] = json.load(open(e5c)) if e5c.exists() else None

    def cut(sets):
        if not a.max_eps:
            return sets
        left, res = a.max_eps, []
        for k, rt, s, rows in sets:
            if left > 0:
                res.append((k, rt, s, rows[:left]))
                left -= len(rows[:left])
        return tuple(res)
    for bd in a.boards.split(","):
        if bd == "rows":
            arms, missing = row_panels(a.mid4_eval, a.pm_runs, b, km, kc)
            res = board(arms, out / "rows", cut(ROWS_SETS), f"_Bs{b}_MCs{kc}_Xs0", "", a.threads)
        elif bd == "e2":
            arms, missing = e2_panels(a.mid4_eval, a.pm_runs)
            res = board(arms, out / "e2", cut(E2_SETS), f"_Cs{E2_SEED}", "", a.threads)
        else:
            raise SystemExit(f"unknown board {bd}")
        res["missing"] = missing
        res["checkpoints"] = {x.name: x.record() for x in arms}
        V["boards"][bd] = res
    V["fps"], V["hold_frames"] = next(iter(V["boards"].values()))["fps"], next(iter(V["boards"].values()))["hold_frames"]
    V["pngs_all_equal"] = all(p["equal"] for B in V["boards"].values() for p in B["pngs"].values())
    V["gt_px_equal_counts_all"] = all(v["gt_px_equal_counts"] for B in V["boards"].values() for v in B["videos"])
    V["code_sha256_pm_videos"] = sha256(__file__)
    V["seconds"] = round(time.time() - t0, 1)
    V["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "videos.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    (out / "README.md").write_text(readme(V))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
