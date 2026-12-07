"""One-step cloth videos: GT | DINO-WM all9-lr | PT-C, the one step of size-as-dynamics (sd_run.py) drawn, with a change row below (LeHami's
request for the user, 2026-12-05: "영상으로 보내줘. 예측 자체의 품질을 다시 확인하고 싶어."; panels cut to DINO-WM and PT-C the same day by
LeHami after the user: PT-A, PT-B left out; Coder 2026-12-05). Pictures only; no verdict uses them.
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=). The passed files (results/lc6_patch/lc6p_videos.py, lc6p_eval.py,
lc6p_vread.py, results/size_dynamics/sd_run.py, sd_core.py, the LC video code) are imported unchanged.

Models (lc6p_videos' classes, checkpoints sha256 checked as there): DINO-WM all9-lr seed 1 e30; LC6-patch PT-C seed 0 e30 (step 61170).
Frames k = 0..3 are real: PT the stored evaluation tokens (lc6p_evaltok, float16), DINO-WM its encode_obs of the real frames (as lc6p_videos).
Frames k = 4..12 are one steps from real context (sd_run.py's lines):
  DINO-WM  cloth_size_eval.ahead(model, frames, actions, 1, 1, cpu): the real frame k - 1 and the action of step k - 1 (history 1)
  PT       lc_eval.forward("lehami", model, Z[:, k - 4:k], A, k - 1, 1)[:, -1]: the real (standardized evaluation) tokens of frames k - 4 .. k - 1; turned back with
           x token_std + token_mean for drawing
Every model panel is drawn by LC6-patch's shared decoder pair, episode number n by D_(n mod 2) (lc6p_decoder.load_decoder, lc6p_vread.draw), as lc6p_videos.
Change row (second row of every frame): |drawn frame k - drawn real frame k - 1| per pixel and channel (uint8, no gain), the real frame k - 1 being the stored
  evaluation token y_(k-1) drawn by the same decoder (the y of sd_run). Frames 1..3 of a model panel: |draw(y_k) - draw(y_(k-1))| (the decoder's real change).
  GT panel: |GT_k - GT_(k-1)| of the real frames. Frame 0: black.
Episodes: the LC video rule (make_cloth_videos SETS, ROWS: nine/ind, ln1/a010, pr420/a420 rows 0 and 50) plus row 0 of the in-range ends nine/a026 (0.26x) and
  nine/a248 (2.48x). grid.mp4 stacks row 0 of every set from small to large size. 13 frames at 3 fps, the last held 1 s, half_speed/ (repeat 2); a border on the
  model panel with the smallest mean over steps 4..12 of |ln(one-step cloth px / real cloth px)| (lc6p_videos.score412 on the one-step drawing).
Checks (videos.json, README):
  V-sd  per episode and model, the one step against the stored size-as-dynamics run files (runs/size_dynamics/run, 50 episodes, and run_eps100_aside, 100
        episodes; DINO_s1_e30, PTC_s0_e30): per sum key z1_cpu, dh, hh (sd_core.step_sums with y = the evaluation tokens) |sum_k mine - sum_k sd| / sum_k sd
        over the 9 steps, the largest of the keys and files <= 1e-3 (the V-device form); a row outside a file's episodes is not compared there.
  V3    the GT panel's cloth px = counts.npz; V5 the sha256 of every checkpoint, decoder and sd file;
        px_one_steps_differ: steps whose drawn one-step cloth px differs from the stored evaluation's (PT px/one/<set>, DINO-WM px/one_shared/all9lr_s1_e30/<set>).
Outputs (never overwritten: an existing videos.json stops the run): <out>/*.mp4, half_speed/, grid.mp4, videos.json, README.md.
usage (cwd thread0-clothsize, env sourced): CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/size_dynamics/videos_onestep/onestep_videos.py
       [--out results/size_dynamics/videos_onestep/videos] [--threads 6]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_videos as LV  # noqa: E402  (lc6p_eval, make_cloth_videos, make_videos)
import sd_core as S  # noqa: E402
import sd_run as SR  # noqa: E402

EV, P, MC, MV, torch = LV.EV, LV.P, LV.MC, LV.MV, LV.torch
L = MC.L
PANELS = ("DINO-WM all9-lr", "PT-C")
PT_ARMS = "C"
SETS = (("ln1/a010", "OoD", "0.10x", (0, 50)), ("nine/a026", "InD", "0.26x", (0,)), ("nine/ind", "InD", "1.0x", (0, 50)),
        ("nine/a248", "InD", "2.48x", (0,)), ("pr420/a420", "OoD", "4.2x", (0, 50)))
SD_DIRS = (ROOT / "runs" / "size_dynamics" / "run", ROOT / "runs" / "size_dynamics" / "run_eps100_aside")
SD_FILE = {"DINO-WM all9-lr": "DINO_s1_e30", "PT-C": "PTC_s0_e30"}
SD_KEYS = ("z1_cpu", "dh", "hh")
TOL = 1e-3


class OnePT(LV.PTArm):
    @torch.no_grad()
    def onestep(self, tok13, raw_act):
        """tok13 float16 (13, 196, 384), raw_act (65, 6) -> raw float32 tokens (13, ...) (real 0-3, one steps 4-12), z1 (9,), standardized y (1, 13, D), one (1, 9, D)"""
        Z = self.st(torch.from_numpy(np.ascontiguousarray(tok13))[None].to(self.dev)).reshape(1, 13, -1)
        A = self.model.action_encoder(EV.fs_actions(raw_act[None], self.mean, self.std).to(self.dev))
        one = torch.stack([EV.LE.forward("lehami", self.model, Z[:, k - EV.C4:k], A, k - 1, 1)[:, -1] for k in range(EV.C4, EV.T13)], 1)
        z1 = ((one - Z[:, 4:]) ** 2).mean(-1).double().cpu().numpy()[0]
        back = (one.reshape(9, P.N_PATCH, P.VIS) * self.st.sd + self.st.mu).float().cpu().numpy()
        return np.concatenate([np.asarray(tok13[:4], np.float32), back]), z1, Z.cpu(), one.cpu()


class OneDino(LV.DinoArm):
    @torch.no_grad()
    def onestep(self, key, name, tok13, com):
        """-> raw float32 tokens (13, ...) (encode_obs 0-3, one steps 4-12), z1 (9,) on raw tokens, standardized y (1, 13, D) and one (1, 9, D)"""
        from cloth_size_eval import ahead
        from eval_acwm_phys import Episode, OBS_HW
        if key not in self.ds:
            root, split = P.L.SETS[key]
            self.ds[key] = self.DS(root, split, transform=self.tf, action_stats=(self.train.action_mean, self.train.action_std), **self.kw)
        d = self.ds[key]
        epi = Episode(d, d.video_names.index(name), self.tf, OBS_HW["cloth_sim"])
        fo, fa = epi.vis[:61:5], epi.act[:60].reshape(12, -1)
        zr = self.model.encode_obs({"visual": fo[None].to(self.dev), "proprio": torch.zeros(1, 13, 1, device=self.dev)})["visual"][0]
        st, zk = ahead(self.model, fo, fa, 1, 1, str(self.dev))
        assert st == 1
        one = zk["visual"][3:, 0]
        z1 = ((one - zr[4:]) ** 2).mean((1, 2)).double().cpu().numpy()
        y = com.std(torch.from_numpy(np.asarray(tok13, np.float32)))[None]
        return torch.cat([zr[:4], one]).float().cpu().numpy(), z1, y, com.std(one.cpu())[None]


def change(a, b):
    """uint8 frames -> |a - b| per pixel and channel, uint8"""
    return np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).astype(np.uint8)


def change_rows(gt, imgs, real_drawn):
    """gt (13, H, W, 3), imgs {panel: (13, ...)} drawn panels, real_drawn (13, ...) the evaluation tokens y drawn by the same decoder -> {panel or "GT": (13, ...)}"""
    out = {"GT": np.stack([np.zeros_like(gt[0])] + [change(gt[k], gt[k - 1]) for k in range(1, 13)])}
    for p, im in imgs.items():
        fr = [np.zeros_like(im[0])]
        for k in range(1, 13):
            fr.append(change(im[k] if k >= 4 else real_drawn[k], real_drawn[k - 1]))
        out[p] = np.stack(fr)
    return out


def strip(gt, imgs, ch, gt_label, best_panel):
    rows = []
    for t in range(13):
        top = [MV.label_box(gt[t], gt_label)]
        bot = [MV.label_box(ch["GT"][t], [["GT", "change"]])]
        for p in PANELS:
            img = imgs[p][t]
            if p == best_panel:
                img = MV.border(img)
            top.append(MV.label_box(img, [p, "real" if t < 4 else "one step"]))
            bot.append(MV.label_box(ch[p][t], [[p, "change"]]))
        rows.append(np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0))
    return rows


def sd_compare(mine, sd_files, key, row, panel):
    """mine {z1_cpu, dh, hh: (9,)} -> per sd file the relative differences of the 9-step sums, or None when the row is outside the file"""
    out = {}
    for tag, z in sd_files.items():
        f = z.get(panel)
        if f is None or f"{key}/dh" not in f.files or row >= f[f"{key}/dh"].shape[0]:
            out[tag] = None
            continue
        rel = {}
        for k in SD_KEYS:
            ref = float(np.sum(np.asarray(f[f"{key}/{k}"][row], np.float64)))
            got = float(np.sum(np.asarray(mine[k], np.float64)))
            rel[k] = abs(got - ref) / ref if ref > 0 and np.isfinite(ref) and np.isfinite(got) else None
        out[tag] = rel
    vals = [v for r in out.values() if r for v in r.values()]
    worst = None if not vals or any(v is None for v in vals) else max(vals)
    return {"files": out, "rel_max": worst, "passed": None if not vals else bool(worst is not None and worst <= TOL)}


def main(argv=None, objects=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", default=str(HERE / "videos"))
    ap.add_argument("--runs", default=str(P.ROOT / "train_runs" / "lc6_patch"))
    ap.add_argument("--dec_dir", default=str(P.DEC))
    ap.add_argument("--sd_dirs", default=",".join(str(d) for d in SD_DIRS))
    ap.add_argument("--eval_h5", default=MC.EVAL_H5)
    ap.add_argument("--counts", default=MC.COUNTS)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: the videos are never overwritten (choose another --out)")
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    P.dino_env()
    import h5py
    import lc6p_decoder as D
    import lc6p_vread as VR
    if objects is None:
        from cloth_size_eval2 import objects
    MV.FPS, MV.HOLD = MC.FPS, MC.HOLD
    t0 = time.time()
    decs = {q: D.load_decoder(Path(a.dec_dir) / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    pts = {f"PT-{arm}": OnePT(arm, a.runs, dev) for arm in PT_ARMS}
    dino = OneDino(dev)
    com = SR.Common()
    sd_files, sd_sha = {}, {}
    for d in [Path(x) for x in a.sd_dirs.split(",") if x]:
        sd_files[d.name] = {}
        for p, f in SD_FILE.items():
            if (d / f"{f}.npz").exists():
                sd_files[d.name][p] = np.load(d / f"{f}.npz", allow_pickle=False)
                sd_sha[f"{d.name}/{f}.npz"] = P.sha256(d / f"{f}.npz")
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(a.counts, allow_pickle=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "half_speed").mkdir(exist_ok=True)
    vids, grid = [], []
    with h5py.File(a.eval_h5, "r") as eh:
        for key, rng_txt, size, rows in SETS:
            names = [x.decode() for x in eh[key + "/names"][:]]
            if ev["sets"][key]["names"] != names[: len(ev["sets"][key]["names"])]:
                raise SystemExit(f"{key}: the token index names differ from eval_sets.h5")
            tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            for r in rows:
                num = int(ev["sets"][key]["numbers"][r])
                q = num % 2
                gt = eh[key + "/pixels"][r * L.T_RAW: (r + 1) * L.T_RAW][L.RAW5]
                raw_act = eh[key + "/action"][r * L.T_RAW: (r + 1) * L.T_RAW]
                tok13 = np.asarray(tokf[r][P.L.RAW5])
                toks, mine = {}, {}
                for p, arm in pts.items():
                    toks[p], z1, y, one = arm.onestep(tok13, raw_act)
                    sums, _ = S.step_sums(y, one, one)
                    mine[p] = {"z1_cpu": z1, "dh": sums["dh"][0], "hh": sums["hh"][0]}
                toks["DINO-WM all9-lr"], z1, y, one = dino.onestep(key, names[r], tok13, com)
                sums, _ = S.step_sums(y, one, one)
                mine["DINO-WM all9-lr"] = {"z1_cpu": z1, "dh": sums["dh"][0], "hh": sums["hh"][0]}
                imgs = {p: VR.draw(decs[q], toks[p], dev) for p in PANELS}
                real_drawn = VR.draw(decs[q], np.asarray(tok13, np.float32), dev)
                ch = change_rows(gt, imgs, real_drawn)
                px_real = MC.cloth_px(gt, objects)
                px = {p: MC.cloth_px(imgs[p], objects) for p in PANELS}
                sc = {p: LV.score412(px[p], px_real) for p in PANELS}
                bp = min(PANELS, key=lambda p: (sc[p], PANELS.index(p)))
                vsd = {p: sd_compare(mine[p], sd_files, key, r, p) for p in PANELS}
                pxd = {}
                for p in PANELS:
                    if p.startswith("PT"):
                        st, sk = pts[p].stored, f"px/one/{key}"
                    else:
                        st, sk = dino.stored, f"px/one_shared/{LV.DINO_LABEL}/{key}"
                    pxd[p] = int(np.sum(np.asarray(px[p][4:]) != np.asarray(st[sk][r])[-9:])) if sk in st.files else None
                frames = strip(gt, imgs, ch, ["GT", f"{rng_txt} {size}"], bp)
                stem = f"{key.split('/')[1]}_{os.path.splitext(names[r])[0]}"
                MV.write_mp4(frames, str(out / f"{stem}.mp4"))
                MV.write_mp4(frames, str(out / "half_speed" / f"{stem}.mp4"), repeat=2)
                if r == rows[0]:
                    grid.append(frames)
                vids.append({"video": f"{stem}.mp4", "set": key, "range": rng_txt, "size": size, "row": r, "episode": names[r], "episode_number": num,
                             "decoder_parity": q, "border": bp, "score_mean_abs_ln_px_ratio_steps_4_12": sc, "px_real": px_real.tolist(),
                             "gt_px_equal_counts": bool(np.array_equal(px_real, np.asarray(counts[f"px/{key}"][r], float))),
                             "px": {p: v.tolist() for p, v in px.items()}, "V-sd": vsd, "px_one_steps_differ": pxd})
                print(f"[{key}/{r}] {stem} {time.time() - t0:.0f}s", flush=True)
    g = [np.concatenate([grid[i][t] for i in range(len(grid))], 0) for t in range(13)]
    MV.write_mp4(g, str(out / "grid.mp4"))
    MV.write_mp4(g, str(out / "half_speed" / "grid.mp4"), repeat=2)
    checked = [v["V-sd"][p] for v in vids for p in PANELS if v["V-sd"][p]["passed"] is not None]
    res = {"videos": vids, "panels": ["GT"] + list(PANELS), "fps": MC.FPS, "hold_frames": MC.HOLD, "device": "cpu", "threads": a.threads,
           "V-sd_rule": f"per sd file and key ({', '.join(SD_KEYS)}): |sum_k mine - sum_k sd| / sum_k sd over steps 4..12 <= {TOL}",
           "V-sd_passed": bool(checked) and all(c["passed"] for c in checked), "V-sd_compared": len(checked),
           "V-sd_not_compared": [f"{v['video']} {p}" for v in vids for p in PANELS if v["V-sd"][p]["passed"] is None],
           "gt_px_equal_counts_all": all(v["gt_px_equal_counts"] for v in vids),
           "checkpoints": {**{p: {"label": arm.label, "path": str(arm.w), "sha256": P.sha256(arm.w)} for p, arm in pts.items()},
                           "DINO-WM all9-lr": {"label": LV.DINO_LABEL, "note": "all9-lr seed 1 e30", "path": dino.path, "sha256": dino.sha}},
           "decoders": {f"D{q}": P.sha256(Path(a.dec_dir) / f"D{q}" / "decoder.pt") for q in (0, 1)}, "sd_files_sha256": sd_sha,
           "code_sha256": {"onestep_videos.py": P.sha256(__file__), "lc6p_videos.py": P.sha256(LV.__file__), "lc6p_eval.py": P.sha256(EV.__file__),
                           "sd_run.py": P.sha256(SR.__file__), "sd_core.py": P.sha256(S.__file__), "make_cloth_videos.py": P.sha256(MC.__file__),
                           "make_videos.py": P.sha256(MV.__file__), "lc6p_vread.py": P.sha256(VR.__file__)},
           "seconds": round(time.time() - t0, 1)}
    (out / "videos.json").write_text(json.dumps(res, indent=1))
    (out / "README.md").write_text(readme(res))
    print(f"wrote {out}", flush=True)
    return 0


def readme(V_):
    L_ = ["# One step 영상 (천, seed 0 e30)", "",
          "칸: GT | DINO-WM all9-lr | PT-C, 224 px 씩. `onestep_videos.py` 로 만들었다. 판정에 쓰지 않는 그림이다. PT-A, PT-B 는 넣지 않았다 (2026-12-05 LeHami).", "",
          "- frame 0–3 은 실제다. frame 4–12 는 rollout 이 아니라 one step 이다. 실제 context 에서 낸 예측이고, size-as-dynamics (`sd_run.py`) 의 one step 과 같은 길이다.",
          "  - DINO-WM all9-lr (seed 1 e30): 실제 frame k−1 과 step k−1 의 action 으로 frame k 를 낸다 (history 1).",
          "  - PT-C (LC6-patch seed 0 e30): 실제 frame k−4 … k−1 의 token 으로 frame k 를 낸다.",
          "- 모든 model 칸은 LC6-patch 의 함께 쓰는 decoder 쌍으로 그린다. episode 번호 n 은 D_(n mod 2) 가 그린다.",
          "- 둘째 줄은 변화 그림이다. model 칸은 |그린 frame k − 실제 frame k−1 의 token 을 같은 decoder 로 그린 것| 이다 (pixel, channel 마다, 키우지 않음). "
          "GT 칸은 실제 frame 의 |frame k − frame k−1| 이다. frame 1–3 의 model 칸은 실제 token 을 그린 것끼리의 변화다. frame 0 은 검다.",
          "  예측이 덜 반응하면 (G < 1) frame 4–12 에서 model 칸의 변화가 GT 칸보다 옅다.",
          f"- 13 frame 을 {V_['fps']} fps 로 보이고, 끝 frame 은 1 초 둔다. `half_speed/` 는 반 속도, `grid.mp4` 는 set 마다 row 0 영상을 작은 크기부터 쌓은 것이다.",
          "- 테두리: step 4–12 에서 |ln(one step 천 px ÷ 실제 천 px)| 평균이 가장 작은 model 칸.", "",
          "| video | set | " + " | ".join(V_["panels"][1:]) + " | 테두리 |", "|---|---|" + "---|" * (len(V_["panels"]) - 1) + "---|"]
    for v in V_["videos"]:
        L_.append(f"| `{v['video']}` | {v['range']} {v['size']} | " + " | ".join(f"{v['score_mean_abs_ln_px_ratio_steps_4_12'][p]:.3f}" for p in V_["panels"][1:])
                  + f" | {v['border']} |")
    L_ += ["", "숫자: step 4–12 의 |ln(one step 천 px ÷ 실제 천 px)| 평균 (1 보다 작은 수는 1 로 둠).", "",
           "## 확인: one step token 이 size-as-dynamics 의 값과 같은가", "",
           f"episode 와 model 마다 이 영상의 one step 으로 z1, ‖Δ̂‖², ‖Δ̂̃‖² 의 9 step 합을 내고, 저장된 size-as-dynamics run file (`runs/size_dynamics/run`, 50 episode, "
           f"`runs/size_dynamics/run_eps100_aside`, 100 episode) 의 같은 합과 견준다. 상대 차 |합 − 저장 합| ÷ 저장 합이 {V_['V-sd_rule'].split('<= ')[1]} 안이면 통과다 "
           "(V-device 와 같은 꼴). file 의 episode 수 밖의 row 는 그 file 과 견주지 않는다.", "",
           "| video | " + " | ".join(V_["panels"][1:]) + " |", "|---|" + "---|" * (len(V_["panels"]) - 1)]
    for v in V_["videos"]:
        cells = []
        for p in V_["panels"][1:]:
            c = v["V-sd"][p]
            cells.append("견줄 값 없음" if c["passed"] is None else f"{'통과' if c['passed'] else '넘지 못함'} ({c['rel_max']:.1e})")
        L_.append(f"| `{v['video']}` | " + " | ".join(cells) + " |")
    L_ += ["", f"모두 통과: {'예' if V_['V-sd_passed'] else '아니오'} ({V_['V-sd_compared']} 칸을 견줌). GT 칸의 천 px 가 counts.npz 와 같음: "
           f"{'예' if V_['gt_px_equal_counts_all'] else '아니오'}.", ""]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    sys.exit(main())
