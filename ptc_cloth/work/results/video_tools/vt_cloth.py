"""Experiment videos on cloth: GT | DINO-WM all9-lr s1 e30 | PT-C s0 e30 | the experiment's arms, a rollout version and a one-step version, with PNG frames of
steps 4, 8, 12 (the user's rule via Lab, 2026-12-05: every closed experiment gets these videos; Engineer checks the values, Analyst reads the frames). Coder 2026-12-05.
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced, CPU (CUDA_VISIBLE_DEVICES=). Pictures only; no verdict uses them.

Imported unchanged: results/size_dynamics/videos_onestep/onestep_videos.py (OnePT, OneDino, change_rows, sd_compare, SETS, SD_DIRS, SD_FILE),
results/lc6_patch/lc6p_videos.py (score412, rel_max, the LC video helpers), results/video_tools/vt_png.py (save_png).
Episodes: onestep_videos.SETS (ln1/a010 rows 0, 50; nine/a026 0; nine/ind 0, 50; nine/a248 0; pr420/a420 0, 50).
Every model panel is drawn by LC6-patch's shared decoder pair D_(n mod 2) (lc6p_vread.draw); frames 0-3 of a model panel are the real evaluation tokens (DINO-WM:
  its encode_obs of the real frames, as the earlier videos).
  rollout/  frames 4-12 the model's own outputs
  onestep/  frames 4-12 one steps from real context; second row = |drawn frame k - drawn real frame k-1| (GT: |GT_k - GT_(k-1)|) (onestep_videos.change_rows)
  <version>/png/<stem>_step<04|08|12>.png  the frame arrays given to the mp4 writer, lossless, read back equal (vt_png.save_png); sha256 in videos.json
An arm object gives: name (panel label), roll(c) and one(c) -> raw tokens (13, 196, 384) float32 (frames 0-3 real) and a dict of check values, record() -> its
  checkpoint record. c = the episode context (key, row, name, number, tok13 float16 (13, 196, 384), raw_act (65, 6), com). Arms here:
  DinoRef  DINO-WM all9-lr s1 e30 (OneDino): rollout = lc6p_videos' rollout; checks: the mean token of steps 4-12 against dino_c4.npz roll_mean (relative,
           lc6p_videos' V6) and the steps whose drawn px differs from px/roll_shared; one step: sd_compare (z1_cpu, dh, hh against size-as-dynamics, <= 1e-3)
  PTRef    PT-C s0 e30 (OnePT) or another LC6-patch-form PT run (a model builder given): the same checks against its stored evaluation file (roll_mean, px/roll;
           one step: z1/<set> relative over steps 4-12 <= 1e-3 when no size-as-dynamics file is given, and px/one)
Outputs (never overwritten: an existing videos.json stops the run): <out>/rollout/, <out>/onestep/, videos.json, README.md.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "size_dynamics" / "videos_onestep"))
sys.path.insert(0, str(HERE))
import onestep_videos as OV  # noqa: E402
import vt_png  # noqa: E402

LV, EV, P, MC, MV, torch = OV.LV, OV.EV, OV.P, OV.MC, OV.MV, OV.torch
L = MC.L
STEP = 61170
TOL = 1e-3
VERSIONS = ("rollout", "onestep")


def rel_sum(mine, ref):
    a, b = float(np.sum(np.asarray(mine, np.float64))), float(np.sum(np.asarray(ref, np.float64)))
    return abs(a - b) / b if b > 0 and np.isfinite(a) and np.isfinite(b) else None


class Ctx:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class DinoRef:
    name = "DINO-WM all9-lr"

    def __init__(self, dev, sd_files):
        self.a, self.sd = OV.OneDino(dev), sd_files

    def roll(self, c):
        return self.a.tokens(c.key, c.name), {}

    def one(self, c):
        t, z1, y, o = self.a.onestep(c.key, c.name, c.tok13, c.com)
        s_, _ = OV.S.step_sums(y, o, o)
        return t, {"mine": {"z1_cpu": z1, "dh": s_["dh"][0], "hh": s_["hh"][0]}}

    def check(self, ver, c, toks, px, extra):
        st, lab = self.a.stored, LV.DINO_LABEL
        if ver == "rollout":
            return {"roll_mean_rel_max": LV.rel_max(toks[4:].mean(1), st[f"roll_mean/{lab}/{c.key}"][c.row, 4:]),
                    "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/roll_shared/{lab}/{c.key}"][c.row, 4:])))}
        out = OV.sd_compare(extra["mine"], self.sd, c.key, c.row, "DINO-WM all9-lr")
        k = f"px/one_shared/{lab}/{c.key}"
        out["px_steps_differ"] = int(np.sum(np.asarray(px[4:]) != np.asarray(st[k][c.row])[-9:])) if k in st.files else None
        return out

    def record(self):
        return {"note": "all9-lr seed 1 e30", "path": self.a.path, "sha256": self.a.sha}


class PTRef:
    """an LC6-patch-form PT run (lc6p_eval's rollout and one step); name, run dir, stored evaluation file, model builder (default lc6p_models.build)"""

    def __init__(self, name, arm, dev, runs=None, run=None, stored=None, builder=None, sd_files=None, sd_panel=None):
        self.name, self.sd, self.sd_panel = name, sd_files, sd_panel
        if builder is None:
            self.a = OV.OnePT(arm, runs or str(P.ROOT / "train_runs" / "lc6_patch"), dev)
        else:
            self.a = _BuiltPT(arm, run, dev, builder)
        if stored is not None:
            self.a.stored = np.load(stored, allow_pickle=False)
        self.stored_path = stored or str(P.RUNS / "eval" / f"{self.a.label}.npz")

    def roll(self, c):
        return self.a.tokens(c.tok13, c.raw_act), {}

    def one(self, c):
        t, z1, y, o = self.a.onestep(c.tok13, c.raw_act)
        s_, _ = OV.S.step_sums(y, o, o)
        return t, {"mine": {"z1_cpu": z1, "dh": s_["dh"][0], "hh": s_["hh"][0]}, "z1": z1}

    def check(self, ver, c, toks, px, extra):
        st = self.a.stored
        if ver == "rollout":
            return {"roll_mean_rel_max": LV.rel_max(toks[4:].mean(1), st[f"roll_mean/{c.key}"][c.row, 4:]),
                    "px_steps_differ": int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/roll/{c.key}"][c.row, 4:])))}
        if self.sd and self.sd_panel:
            out = OV.sd_compare(extra["mine"], self.sd, c.key, c.row, self.sd_panel)
        else:
            r = rel_sum(extra["z1"], st[f"z1/{c.key}"][c.row, 4:])
            out = {"z1_rel": r, "passed": bool(r is not None and r <= TOL)}
        out["px_steps_differ"] = int(np.sum(np.asarray(px[4:]) != np.asarray(st[f"px/one/{c.key}"][c.row, 4:])))
        return out

    def record(self):
        return {"label": self.a.label, "path": str(self.a.w), "sha256": P.sha256(self.a.w), "stored": str(self.stored_path),
                "stored_sha256": P.sha256(self.stored_path)}


class _BuiltPT(OV.OnePT):
    """lc6p_videos.PTArm's lines with a given model builder (e.g. vf_models.build)"""

    def __init__(self, arm, run, dev, builder):
        run = Path(run)
        cfg = json.load(open(run / "config.json"))
        assert cfg["kind"] == "PT" and cfg["arm"] == arm
        self.label = EV.label_of(cfg, STEP)
        self.w = run / f"weights_step{STEP}.pt"
        self.model = builder("PT", arm, None)
        self.model.load_state_dict(torch.load(self.w, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.to(dev).eval()
        _, _, rec = EV.TR.action_table()
        if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
            raise SystemExit("the action statistics differ from the run's config.json record")
        self.mean, self.std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
        self.st = EV.TR.Standardize("PT", dev)
        self.dev = dev


def sd_files_of(dirs=None):
    out = {}
    for d in [Path(x) for x in (dirs if dirs is not None else [str(x) for x in OV.SD_DIRS])]:
        out[d.name] = {p: np.load(d / f"{f}.npz", allow_pickle=False) for p, f in OV.SD_FILE.items() if (d / f"{f}.npz").exists()}
    return out


def strip(gt, imgs, panels, gt_label, best, ver, ch=None):
    rows = []
    for t in range(13):
        top = [MV.label_box(gt[t], gt_label)]
        for p in panels:
            img = MV.border(imgs[p][t]) if p == best else imgs[p][t]
            top.append(MV.label_box(img, [p, "real" if t < 4 else ("rollout" if ver == "rollout" else "one step")]))
        top = np.concatenate(top, 1)
        if ch is None:
            rows.append(top)
            continue
        bot = [MV.label_box(ch["GT"][t], [["GT", "change"]])] + [MV.label_box(ch[p][t], [[p, "change"]]) for p in panels]
        rows.append(np.concatenate([top, np.concatenate(bot, 1)], 0))
    return rows


def make(arms, out, title, dec_dir=None, objects=None, threads=6, sets=None, code=None):
    """arms: list of arm objects (panel order after GT) -> writes the videos, PNGs, videos.json, README.md"""
    out = Path(out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}/videos.json exists: the videos are never overwritten (choose another --out)")
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    P.dino_env()
    import h5py
    import lc6p_decoder as D
    import lc6p_vread as VR
    if objects is None:
        from cloth_size_eval2 import objects
    MV.FPS, MV.HOLD = MC.FPS, MC.HOLD
    dec_dir = Path(dec_dir or P.DEC)
    t0 = time.time()
    decs = {q: D.load_decoder(dec_dir / f"D{q}" / "decoder.pt", dev) for q in (0, 1)}
    panels = [a.name for a in arms]
    com = OV.SR.Common()
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(MC.COUNTS, allow_pickle=False)
    for v in VERSIONS:
        (out / v / "half_speed").mkdir(parents=True, exist_ok=True)
    vids, grids, pngs = [], {v: [] for v in VERSIONS}, {}
    with h5py.File(MC.EVAL_H5, "r") as eh:
        for key, rng_txt, size, rows in (sets or OV.SETS):
            names = [x.decode() for x in eh[key + "/names"][:]]
            if ev["sets"][key]["names"] != names[: len(ev["sets"][key]["names"])]:
                raise SystemExit(f"{key}: the token index names differ from eval_sets.h5")
            tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
            for r in rows:
                num = int(ev["sets"][key]["numbers"][r])
                q = num % 2
                gt = eh[key + "/pixels"][r * L.T_RAW: (r + 1) * L.T_RAW][L.RAW5]
                c = Ctx(key=key, row=r, name=names[r], number=num, tok13=np.asarray(tokf[r][P.L.RAW5]), raw_act=eh[key + "/action"][r * L.T_RAW: (r + 1) * L.T_RAW],
                        com=com)
                px_real = MC.cloth_px(gt, objects)
                real_drawn = VR.draw(decs[q], np.asarray(c.tok13, np.float32), dev)
                stem = f"{key.split('/')[1]}_{os.path.splitext(names[r])[0]}"
                rec = {"set": key, "range": rng_txt, "size": size, "row": r, "episode": names[r], "episode_number": num, "decoder_parity": q, "video": f"{stem}.mp4",
                       "gt_px_equal_counts": bool(np.array_equal(px_real, np.asarray(counts[f"px/{key}"][r], float))), "px_real": px_real.tolist()}
                for ver in VERSIONS:
                    toks, extra = {}, {}
                    for a in arms:
                        toks[a.name], extra[a.name] = (a.roll if ver == "rollout" else a.one)(c)
                    imgs = {p: VR.draw(decs[q], toks[p], dev) for p in panels}
                    px = {p: MC.cloth_px(imgs[p], objects) for p in panels}
                    sc = {p: LV.score412(px[p], px_real) for p in panels}
                    bp = min(panels, key=lambda p: (sc[p], panels.index(p)))
                    ch = OV.change_rows(gt, imgs, real_drawn) if ver == "onestep" else None
                    frames = strip(gt, imgs, panels, ["GT", f"{rng_txt} {size}"], bp, ver, ch)
                    chk = {a.name: a.check(ver, c, toks[a.name], px[a.name], extra[a.name]) for a in arms}
                    MV.write_mp4(frames, str(out / ver / f"{stem}.mp4"))
                    MV.write_mp4(frames, str(out / ver / "half_speed" / f"{stem}.mp4"), repeat=2)
                    for k in vt_png.STEPS:
                        pf = out / ver / "png" / f"{stem}_step{k:02d}.png"
                        eq = vt_png.save_png(frames[k], pf)
                        pngs[str(pf.relative_to(out))] = {"sha256": vt_png.sha256(pf), "equal": eq, "step": k, "video": f"{ver}/{stem}.mp4"}
                    if r == rows[0]:
                        grids[ver].append(frames)
                    rec[ver] = {"border": bp, "score_mean_abs_ln_px_ratio_steps_4_12": sc, "px": {p: v.tolist() for p, v in px.items()}, "checks": chk}
                vids.append(rec)
                print(f"[{key}/{r}] {stem} {time.time() - t0:.0f}s", flush=True)
    for ver, g in grids.items():
        frames = [np.concatenate([g[i][t] for i in range(len(g))], 0) for t in range(13)]
        MV.write_mp4(frames, str(out / ver / "grid.mp4"))
        MV.write_mp4(frames, str(out / ver / "half_speed" / "grid.mp4"), repeat=2)
    passed = {}
    for a in arms:
        one = [v["onestep"]["checks"][a.name].get("passed") for v in vids]
        rm = [v["rollout"]["checks"][a.name].get("roll_mean_rel_max") for v in vids]
        passed[a.name] = {"onestep_passed": all(x for x in one if x is not None) and any(x is not None for x in one),
                          "rollout_roll_mean_rel_max": None if any(x is None for x in rm) else max(rm)}
    res = {"title": title, "videos": vids, "panels": ["GT"] + panels, "fps": MC.FPS, "hold_frames": MC.HOLD, "device": "cpu", "threads": threads,
           "checks_summary": passed, "gt_px_equal_counts_all": all(v["gt_px_equal_counts"] for v in vids),
           "pngs": pngs, "pngs_all_equal": bool(pngs) and all(v["equal"] for v in pngs.values()),
           "checkpoints": {a.name: a.record() for a in arms}, "decoders": {f"D{q}": P.sha256(dec_dir / f"D{q}" / "decoder.pt") for q in (0, 1)},
           "code_sha256": {"vt_cloth.py": P.sha256(__file__), "vt_png.py": P.sha256(vt_png.__file__), "onestep_videos.py": P.sha256(OV.__file__),
                           "lc6p_videos.py": P.sha256(LV.__file__), **(code or {})},
           "seconds": round(time.time() - t0, 1)}
    (out / "videos.json").write_text(json.dumps(res, indent=1))
    (out / "README.md").write_text(readme(res))
    print(f"wrote {out}", flush=True)
    return res


def readme(V_):
    fm = lambda x: "–" if x is None else (f"{x:.1e}" if isinstance(x, float) else str(x))
    pn = V_["panels"][1:]
    L_ = [f"# {V_['title']}", "",
          f"칸: {' | '.join(V_['panels'])}, 224 px 씩. `results/video_tools/vt_cloth.py` 로 만들었다. 판정에 쓰지 않는 그림이다.", "",
          "- `rollout/`: frame 0–3 은 실제, frame 4–12 는 model 이 자기 출력을 이어 쓴 rollout 이다.",
          "- `onestep/`: frame 4–12 는 실제 context 에서 낸 one step 이다. 둘째 줄은 변화 그림이다: |그린 frame k − 실제 frame k−1 을 같은 decoder 로 그린 것|. GT 칸은 실제 변화다.",
          "- 모든 model 칸은 LC6-patch 의 함께 쓰는 decoder 쌍으로 그린다 (episode 번호 n 은 D_(n mod 2)). model 칸의 frame 0–3 은 실제 token 을 그린 것이다 (DINO-WM 은 실제 frame 의 encode_obs).",
          f"- 13 frame 을 {V_['fps']} fps 로 보이고 끝 frame 은 1 초 둔다. 판마다 `half_speed/`, `grid.mp4` (set 마다 row 0, 작은 크기부터), `png/` (step 4, 8, 12 의 frame, 압축 없음) 가 있다.",
          "- 테두리: step 4–12 의 |ln(model 천 px ÷ 실제 천 px)| 평균이 가장 작은 model 칸.", ""]
    for ver, nm in (("rollout", "rollout 판"), ("onestep", "one step 판")):
        L_ += [f"## {nm}", "", "| video | set | " + " | ".join(pn) + " | 테두리 |", "|---|---|" + "---|" * len(pn) + "---|"]
        for v in V_["videos"]:
            sc = v[ver]["score_mean_abs_ln_px_ratio_steps_4_12"]
            L_.append(f"| `{ver}/{v['video']}` | {v['range']} {v['size']} | " + " | ".join(f"{sc[p]:.3f}" for p in pn) + f" | {v[ver]['border']} |")
        L_ += ["", "숫자: step 4–12 의 |ln(model 천 px ÷ 실제 천 px)| 평균 (1 보다 작은 수는 1 로 둠).", ""]
    L_ += ["## 확인", "", "mp4 는 손실 압축이라 영상의 byte 로는 견주지 않는다. 그린 token 이 저장된 평가와 같은지를 아래 값으로 본다. PNG 는 mp4 에 넣기 전의 배열과 pixel 이 같다.", "",
           "| 칸 | rollout: 평균 token 상대 차 (가장 큰 값) | one step: 저장 값과 1e-3 안 |", "|---|---|---|"]
    for p, s in V_["checks_summary"].items():
        L_.append(f"| {p} | {fm(s['rollout_roll_mean_rel_max'])} | {'모두 통과' if s['onestep_passed'] else '넘지 못한 것 있음'} |")
    L_ += ["", f"GT 칸의 천 px 가 counts.npz 와 같음: {'예' if V_['gt_px_equal_counts_all'] else '아니오'}. PNG {len(V_['pngs'])} 장이 배열과 같음: "
           f"{'예' if V_['pngs_all_equal'] else '아니오'}.", "",
           "| video | 판 | " + " | ".join(f"{p} px 다른 step" for p in pn) + " |", "|---|---|" + "---|" * len(pn)]
    for v in V_["videos"]:
        for ver in VERSIONS:
            L_.append(f"| `{v['video']}` | {ver} | " + " | ".join(fm(v[ver]["checks"][p].get("px_steps_differ")) for p in pn) + " |")
    L_ += ["", "px 다른 step: 그린 천 px 가 저장된 평가 (GPU 에서 그림) 의 px 와 다른 step 수 (9 step 가운데).", ""]
    return "\n".join(L_) + "\n"
