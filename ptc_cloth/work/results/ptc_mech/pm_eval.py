"""PT-C mechanism: evaluation of the self-fed rows and the V-frame check (design results/lab/design/20261208_ptc_mechanism/design.md 4.1, 6.1, 14.3, 16.1 V-frame,
16.6, e9d4740e and later; Lab 2026-12-08; Coder). dino_wm env, cwd = thread0-clothsize, GPU (RTX 3090 Ti for the verdict, design 6.1, V-card).

eval  one run-checkpoint of a self-fed row with results/lc6_patch/lc6p_eval.py (passed, unchanged), after the row's setup:
        E3       pm_e3.setup()   (m4_train.swap: mid4 statistics and actions; arm E3 = rs_models.QModel; lc6p_eval's lehami forward)
        F2a/F2b  pm_f2.setup()   (arm F2a / F2b = PT-B with the F2 force; lc6p_eval's lehami forward)
        E6       pm_e6.setup()   (arm E6 = EModel) and lc6p_eval.run_batch -> m4_mmodel_v2.run_batch (M's rollout and one step, as m4_meval.py)
        T1q1/T1q8/T1p8  pm_t1.setup() (the T1 rows' code; the same contract: lc6p_train.M builds the run's arm)
      lc6p_eval binds M = lc6p_train.M at import, so the setup runs first. The file has the keys of the mid4 PT-C files (px/roll/<set>, px/one/<set>,
      z1/<set>, z1/copy/<set>, roll_mean, one_mean, video_tokens, meta); --out is runs/ptc_mech/eval/<ROW>_s<seed>_e<26..30>.npz.
vframe  V-frame (16.1, 23) of one run-checkpoint: the rollout of rows 0-9 of nine/ind, nine/a060, nine/a160 (lc6p_eval's frames, actions, standardization and
      run_batch, the same model setup), drawn by the shared decoder D_(n mod 2) (lc6p_vread.draw) at steps 6, 9, 12; the real tokens of the same frames drawn
      by the same decoder (Enc-Dec). Cloth masks from cloth_size_eval2.objects (the size test's measure, orange and pink). Before counting only, a closing with
      a 3 x 3 square (two dilations, then two erosions; design 23) on the model and the Enc-Dec mask alike. Components: scipy.ndimage.label with 8-connectivity;
      only components of at least 5 % of that frame's (closed) cloth pixels count. A frame fails when the model frame has more components than the Enc-Dec
      frame; the run-checkpoint fails V-frame when more than 30 % of its 90 frames fail.
      Output: <out_dir>/<label>.npz (n/<size> and n_real/<size>, (10, 3): rows 0-9 x steps 6, 9, 12) and <label>.json (the share, passed, the rule).
      --png <dir>: the model frames of row 0 of each size at steps 6, 9, 12 as <size>_row0_step06.png ... (the Analyst looks at them before the numbers;
      the runner writes them to a folder apart from the numbers, for the last checkpoint only).
vsample the frames of the V-frame code check as plain PNGs (no mask, no count; design 23-24): sample A, Enc-Dec of nine/ind rows 0-9 at steps 6 and 12;
      sample B, the rollout of LC6-patch PT-B seed 0 e30 (regenerated from its checkpoint with the LC6-patch inputs; the stored file keeps rows 0 and 50 only)
      at steps 9 and 12. <out>/A, <out>/B, vsample.json (source and sha256 of every PNG). The Engineer counts the cloth pieces by eye from these.
vsample_c  sample C (design 26): the rollout frames of LC6-patch PT-B and PT-A (seeds 0, 1, e30), the nine sizes' sets, rows 0-19, steps 6-12, as plain PNGs
      (one frame each under <out>/C, and sheets of steps 6-12 under <out>/C_sheets for looking); vsample_c.json (source and sha256). The Engineer picks the
      broken frames by eye in the order of design 26 and counts their pieces.
vcheck  the code's counts of the vsample PNGs (with the closing) against the Engineer's eye counts of A, B (--human_a, --human_b) and C (--human_c: the picked
      frames); passed when all agree; without C it does not pass (design 26; --need_c false only for a partial look).
collect the vframe files of a folder into components.npz (n/<label>/<size>, n_real/<size>) and components.json (share and passed per label, auto_used:
      false when design 24 drops the automatic part).
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_eval.py eval --row E3 --run train_runs/ptc_mech/E3_s0 --step 61170 --out runs/ptc_mech/eval/E3_s0_e30.npz
  python results/ptc_mech/pm_eval.py vframe --row F2b --run train_runs/ptc_mech/F2b_s0 --step 61170 --out_dir runs/ptc_mech/vframe [--png runs/ptc_mech/vframe_png/F2b_s0_e30]
  python results/ptc_mech/pm_eval.py vsample --out runs/ptc_mech/vcheck_frames
  python results/ptc_mech/pm_eval.py vcheck --sample_dir runs/ptc_mech/vcheck_frames --human_a <eye counts A> --human_b <eye counts B> --out runs/ptc_mech/vframe/v_check.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_eval.py collect --dir runs/ptc_mech/vframe
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(HERE))
ROWS = {"E3": "pm_e3", "F2a": "pm_f2", "F2b": "pm_f2", "E6": "pm_e6", "T1q1": "pm_t1", "T1q8": "pm_t1", "T1p8": "pm_t1"}
VF_SETS = {"ind": "nine/ind", "a060": "nine/a060", "a160": "nine/a160"}
VF_STEPS = (6, 9, 12)
VF_ROWS = 10
MIN_SHARE, FAIL_SHARE = 0.05, 0.30
CLOSE_ITERS = 2                      # design 23: 3 x 3 square, two dilations then two erosions, before counting only
KS = {26: 53014, 27: 55053, 28: 57092, 29: 59131, 30: 61170}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def setup(row):
    """the row's setup, then lc6p_eval (imported after it); E6 gets M's run_batch"""
    if row not in ROWS:
        raise SystemExit(f"unknown row {row}")
    mod = importlib.import_module(ROWS[row])
    res = mod.setup()
    import lc6p_eval as E
    if row == "E6":
        E.run_batch = res[2].run_batch
    return E


def cmd_eval(a):
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: never overwritten")
    E = setup(a.row)
    argv = ["--run", a.run, "--step", str(a.step), "--out", a.out, "--device", a.device] + (["--max_eps", str(a.max_eps)] if a.max_eps else [])
    return E.main(argv)


def components(mask, min_share=MIN_SHARE, close=CLOSE_ITERS):
    """number of 8-connected components of a boolean mask with at least min_share of the mask's pixels; before counting, a closing with a 3 x 3 square
    (close dilations, then close erosions; design 23) fills the gap at the border of the two cloth colours. The share is taken after the closing."""
    import numpy as np
    from scipy import ndimage
    sq = np.ones((3, 3), bool)
    if close:
        mask = ndimage.binary_erosion(ndimage.binary_dilation(mask, structure=sq, iterations=close), structure=sq, iterations=close)
    total = int(mask.sum())
    if total == 0:
        return 0
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return 0
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= min_share * total).sum())


def masks(u8):
    """cloth masks (n, h, w) of uint8 frames (cloth_size_eval2.objects, the size test's measure)"""
    ev = str(ROOT / "thread0-clothsize" / "repro" / "eval")
    if ev not in sys.path:
        sys.path.insert(0, ev)
    from cloth_size_eval2 import objects
    return objects(u8)[1]


def load_frames(E, key, n_rows, dev, st, model, mean, std):
    """lc6p_eval's frames and actions of the first n_rows episodes of a set: tok (b, 13, 196, 384) float16 on dev, Z, A, numbers"""
    import h5py
    import numpy as np
    P, torch = E.P, E.torch
    ev = json.load(open(P.EVTOK / "index.json"))
    counts = np.load(P.COUNTS, allow_pickle=False)
    names = [str(x) for x in counts[f"names/{key}"]]
    with h5py.File(P.EVAL_H5, "r") as f:
        g = f[key]
        h5n = [x.decode() if isinstance(x, bytes) else str(x) for x in g["names"][:]]
        if ev["sets"][key]["names"] != names or h5n[: len(names)] != names:
            raise SystemExit(f"{key}: the episode names differ between counts.npz, the token index and eval_sets.h5")
        raw_act = g["action"][: n_rows * P.T_RAW].reshape(n_rows, P.T_RAW, -1)
    num = np.array(ev["sets"][key]["numbers"][:n_rows])
    tokf = np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")
    tok = torch.from_numpy(np.ascontiguousarray(tokf[:n_rows][:, P.L.RAW5])).to(dev)
    x = st(tok)
    Z = x.reshape(x.shape[0], E.T13, -1)
    A = model.action_encoder(E.fs_actions(raw_act, mean, std).to(dev))
    return tok, Z, A, num


def cmd_vframe(a):
    import numpy as np
    E = setup(a.row)
    P, M, TR, torch = E.P, E.M, E.TR, E.torch
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    label = f"{a.row}_s{cfg['seed']}_e{ {v: k for k, v in KS.items()}[a.step]}"
    out_dir = Path(a.out_dir)
    if (out_dir / f"{label}.npz").exists():
        raise SystemExit(f"{out_dir / label}.npz exists: never overwritten")
    dev = torch.device(a.device)
    model = M.build(cfg["kind"], cfg["arm"], None)
    model.load_state_dict(torch.load(run / f"weights_step{a.step}.pt", map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    _, _, rec = TR.action_table()
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
        raise SystemExit("the action statistics differ from the run's config.json record")
    st = TR.Standardize(cfg["kind"], dev)
    P.dino_env()
    import lc6p_decoder as D
    import lc6p_vread as VR
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    idx = [s - E.C4 for s in VF_STEPS]
    arr, fails, total = {}, 0, 0
    pngs = []
    for size, key in VF_SETS.items():
        n_rows = min(VF_ROWS, a.max_eps) if a.max_eps else VF_ROWS
        tok, Z, A, num = load_frames(E, key, n_rows, dev, st, model, mean, std)
        with torch.no_grad():
            roll, _ = E.run_batch(model, Z, A)
        b = Z.shape[0]
        rb = (roll.reshape(b, -1, P.N_PATCH, M.VIS) * st.sd + st.mu).float().cpu().numpy()
        real = tok[:, E.C4:].float().cpu().numpy()
        n_m, n_r = np.zeros((b, len(VF_STEPS)), int), np.zeros((b, len(VF_STEPS)), int)
        for i in range(b):
            dec = decs[int(num[i]) % 2]
            um = VR.draw(dec, rb[i][idx], dev)
            ur = VR.draw(dec, real[i][idx], dev)
            mm, mr = masks(um), masks(ur)
            for j in range(len(VF_STEPS)):
                n_m[i, j], n_r[i, j] = components(mm[j]), components(mr[j])
            if i == 0 and a.png:
                pngs.append((size, um))
        arr[f"n/{size}"], arr[f"n_real/{size}"] = n_m, n_r
        fails += int((n_m > n_r).sum())
        total += n_m.size
    share = fails / total if total else float("nan")
    rec_out = {"label": label, "row": a.row, "run": str(run.resolve()), "step": a.step, "frames": total, "frames_more_components_than_real": fails,
               "share": share, "passed": share <= FAIL_SHARE, "closing": f"3 x 3 square, {CLOSE_ITERS} dilations then {CLOSE_ITERS} erosions (design 23)",
               "rule": f"8-connected components of at least {MIN_SHARE:.0%} of the frame's cloth (after the closing); "
               f"a frame fails when the model has more than Enc-Dec; the run-checkpoint fails when more than {FAIL_SHARE:.0%} of the frames fail (design 16.1)",
               "sizes": VF_SETS, "steps": list(VF_STEPS), "rows": VF_ROWS if not a.max_eps else min(VF_ROWS, a.max_eps),
               "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "device": P.FC.device_record(a.device),
               "code_sha256": {"pm_eval.py": P.sha256(__file__)}, "utc": utc()}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{label}.tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, out_dir / f"{label}.npz")
    (out_dir / f"{label}.json").write_text(json.dumps(rec_out, indent=1))
    if a.png:
        from PIL import Image
        pd = Path(a.png)
        if pd.resolve() == out_dir.resolve() or pd.resolve() in out_dir.resolve().parents or out_dir.resolve() in pd.resolve().parents:
            raise SystemExit("--png must be a folder apart from --out_dir (the Analyst looks at the frames before the numbers)")
        pd.mkdir(parents=True, exist_ok=True)
        for size, um in pngs:
            for j, s in enumerate(VF_STEPS):
                Image.fromarray(um[j]).save(pd / f"{size}_row0_step{s:02d}.png")
    print(f"V-frame {label}: written", flush=True)
    return 0


VC_ROWS = 10
SAMPLES = {"A": (6, 12), "B": (9, 12)}         # design 23-24: A = Enc-Dec of the real frames, B = LC6-patch PT-B seed 0 e30 rollout (broken cloth)
PTB_RUN = ROOT / "train_runs" / "lc6_patch" / "PTB_s0"
PTB_STEP = 61170


def cmd_vsample(a):
    """the frames of the V-frame code check as plain PNGs (no mask, no count): <out>/A/row<i>_step<ss>.png and <out>/B/..., vsample.json (source, sha256)"""
    import hashlib
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_train as TR                        # no mid4 swap: the LC6-patch inputs (nine-size statistics and actions), as PT-B was trained and evaluated
    import lc6p_eval as E
    P, torch = TR.P, TR.torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    P.dino_env()
    import lc6p_decoder as D
    import lc6p_vread as VR
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    cfg = json.load(open(PTB_RUN / "config.json"))
    model = TR.M.build(cfg["kind"], cfg["arm"], None)
    wpath = PTB_RUN / f"weights_step{PTB_STEP}.pt"
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    _, _, rec = TR.action_table()
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
        raise SystemExit("the action statistics differ from PT-B's config.json record")
    st = TR.Standardize(cfg["kind"], dev)
    tok, Z, A, num = load_frames(E, "nine/ind", VC_ROWS, dev, st, model, mean, std)
    with torch.no_grad():
        roll, _ = E.run_batch(model, Z, A)
    b = Z.shape[0]
    rb = (roll.reshape(b, -1, P.N_PATCH, M_VIS) * st.sd + st.mu).float().cpu().numpy()
    real = tok.float().cpu().numpy()
    files = {}
    for smp, steps in SAMPLES.items():
        (out / smp).mkdir(parents=True)
        for i in range(b):
            dec = decs[int(num[i]) % 2]
            src = real[i][list(steps)] if smp == "A" else rb[i][[s - E.C4 for s in steps]]
            u = VR.draw(dec, src, dev)
            for j, s in enumerate(steps):
                f = out / smp / f"row{i}_step{s:02d}.png"
                Image.fromarray(u[j]).save(f)
                files[f"{smp}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    rec = {"what": "frames of the V-frame code check (design 23-24), plain: no mask, no count", "set": "nine/ind", "rows": list(range(b)),
           "A": {"steps": list(SAMPLES["A"]), "source": "the real evaluation tokens (lc6p_evaltok) drawn by the shared decoder D_(n mod 2) (Enc-Dec)"},
           "B": {"steps": list(SAMPLES["B"]), "source": f"rollout regenerated from {PTB_RUN.name}/weights_step{PTB_STEP}.pt with lc6p_eval's frames, actions, "
                 "standardization and run_batch (LC6-patch nine-size inputs; the stored evaluation file keeps rollout tokens of rows 0 and 50 only), drawn by "
                 "the shared decoder D_(n mod 2)", "weights_sha256": P.sha256(wpath), "config_sha256": P.sha256(PTB_RUN / "config.json")},
           "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "png_sha256": files,
           "device": P.FC.device_record(a.device), "code_sha256": {"pm_eval.py": P.sha256(__file__)}, "utc": utc()}
    (out / "vsample.json").write_text(json.dumps(rec, indent=1))
    print(f"vsample: {len(files)} PNGs in {out}", flush=True)
    return 0


M_VIS = 384
C_RUNS = ("PTB_s0", "PTB_s1", "PTA_s0", "PTA_s1")            # design 26: the order the Engineer looks in
C_SETS = ("nine/ind", "nine/a080", "nine/a125", "nine/a060", "nine/a160", "nine/a040", "nine/a200", "nine/a026", "nine/a248")
C_STEPS = tuple(range(6, 13))
C_ROWS = 20


def cmd_vsample_c(a):
    """sample C (design 26): the rollout frames of LC6-patch PT-B and PT-A, seeds 0 and 1, e30, nine-size sets, rows 0-19, steps 6-12, drawn by the shared
    decoder pair; plain PNGs (no mask, no count): <out>/C/<run>/<set>/row<i>_step<ss>.png (one frame each, read back by vcheck) and <out>/C_sheets/<run>/<set>/
    row<i>.png (steps 6-12 side by side, for looking); vsample_c.json (source and sha256 of every frame PNG)"""
    import hashlib
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
    import lc6p_train as TR                        # no mid4 swap: the LC6-patch inputs
    import lc6p_eval as E
    P, torch = TR.P, TR.torch
    out = Path(a.out)
    if (out / "vsample_c.json").exists():
        raise SystemExit(f"{out}/vsample_c.json exists: never overwritten")
    dev = torch.device(a.device)
    P.dino_env()
    import lc6p_decoder as D
    import lc6p_vread as VR
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    _, _, rec = TR.action_table()
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    files, runs = {}, {}
    rows = min(C_ROWS, a.max_eps) if a.max_eps else C_ROWS
    for rn in (C_RUNS[: a.max_runs] if a.max_runs else C_RUNS):
        run = ROOT / "train_runs" / "lc6_patch" / rn
        cfg = json.load(open(run / "config.json"))
        if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
            raise SystemExit(f"{rn}: the action statistics differ from its config.json record")
        model = TR.M.build(cfg["kind"], cfg["arm"], None)
        wpath = run / f"weights_step{PTB_STEP}.pt"
        model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
        model = model.to(dev).eval()
        st = TR.Standardize(cfg["kind"], dev)
        runs[rn] = {"weights_sha256": P.sha256(wpath), "config_sha256": P.sha256(run / "config.json")}
        for key in (C_SETS[: a.max_sets] if a.max_sets else C_SETS):
            tok, Z, A, num = load_frames(E, key, rows, dev, st, model, mean, std)
            with torch.no_grad():
                roll, _ = E.run_batch(model, Z, A)
            b = Z.shape[0]
            rb = (roll.reshape(b, -1, P.N_PATCH, M_VIS) * st.sd + st.mu).float().cpu().numpy()
            sk = key.replace("/", "_")
            fd, sd_ = out / "C" / rn / sk, out / "C_sheets" / rn / sk
            fd.mkdir(parents=True, exist_ok=True)
            sd_.mkdir(parents=True, exist_ok=True)
            for i in range(b):
                u = VR.draw(decs[int(num[i]) % 2], rb[i][[t - E.C4 for t in C_STEPS]], dev)
                for j, t in enumerate(C_STEPS):
                    f = fd / f"row{i}_step{t:02d}.png"
                    Image.fromarray(u[j]).save(f)
                    files[f"C/{rn}/{sk}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
                Image.fromarray(np.concatenate(list(u), 1)).save(sd_ / f"row{i}.png")
            print(f"vsample C: {rn} {key}", flush=True)
    rec_out = {"what": "sample C of the V-frame code check (design 26): plain frames, no mask, no count", "runs": runs, "sets": list(C_SETS), "steps": list(C_STEPS),
               "rows": rows, "order": "runs PTB_s0, PTB_s1, PTA_s0, PTA_s1; sets as listed; rows from 0 (design 26)",
               "sets_in_range": "all nine sets are within the nine training sizes of LC6-patch (0.26x .. 2.48x); listed from the base size outward "
                                "(1.00, 0.80, 1.25, 0.60, 1.60, 0.40, 2.00, 0.26, 2.48)",
               "source": f"rollouts regenerated from train_runs/lc6_patch/<run>/weights_step{PTB_STEP}.pt with lc6p_eval's frames, actions, standardization and "
                         "run_batch (LC6-patch nine-size inputs; the stored evaluation files keep rollout tokens of rows 0 and 50 of nine/ind only), drawn by the "
                         "shared decoder D_(n mod 2)", "sheets": "C_sheets/<run>/<set>/row<i>.png: steps 6-12 left to right (for looking; vcheck reads C/)",
               "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "png_sha256": files,
               "device": P.FC.device_record(a.device), "code_sha256": {"pm_eval.py": P.sha256(__file__)}, "utc": utc()}
    (out / "vsample_c.json").write_text(json.dumps(rec_out, indent=1))
    print(f"vsample C: {len(files)} frame PNGs in {out}/C", flush=True)
    return 0


def human_counts(path):
    """{(row, step): pieces} from the Engineer's file: counts = [{"row", "step", "pieces_by_eye"}, ...] or {"row<i>_step<ss>": n}"""
    h = json.load(open(path))
    c = h["counts"]
    if isinstance(c, dict):
        return {(int(k.split("_")[0][3:]), int(k.split("_")[1][4:])): int(v) for k, v in c.items()}
    return {(int(x["row"]), int(x["step"])): int(x["pieces_by_eye"]) for x in c}


def cmd_vcheck(a):
    """design 16.6, 22-24: the code's counts (closing as in vframe) of samples A and B, read from the PNGs of vsample, against the Engineer's counts by eye;
    passed when all 40 are equal. Needs both eye-count files (the Engineer counts before any code count is made)."""
    import hashlib
    import numpy as np
    from PIL import Image
    sd = Path(a.sample_dir)
    vs = json.load(open(sd / "vsample.json"))
    bad = [f for f, h in vs["png_sha256"].items() if hashlib.sha256((sd / f).read_bytes()).hexdigest() != h]
    if bad:
        raise SystemExit(f"PNG sha256 differs from vsample.json: {bad[:3]}")
    sys.path.insert(0, str(ROOT / "thread0-clothsize" / "repro" / "eval"))
    hum = {"A": human_counts(a.human_a), "B": human_counts(a.human_b)}
    if a.human_c:
        vc = json.load(open(sd / "vsample_c.json"))
        badc = [f for f, h in vc["png_sha256"].items() if hashlib.sha256((sd / f).read_bytes()).hexdigest() != h]
        if badc:
            raise SystemExit(f"sample C PNG sha256 differs from vsample_c.json: {badc[:3]}")
    rec = {"check": "V-frame code check (design 16.6, 22-24)", "closing": f"3 x 3 square, {a.close} dilations then {a.close} erosions", "samples": {}}
    ok = True
    for smp, steps in SAMPLES.items():
        rows = []
        for i in vs["rows"]:
            for s in steps:
                u = np.asarray(Image.open(sd / smp / f"row{i}_step{s:02d}.png").convert("RGB"))
                n = components(masks(u[None])[0], close=a.close)
                e = hum[smp].get((i, s))
                rows.append({"row": i, "step": s, "code": n, "eye": e, "equal": e is not None and n == e})
        eq = all(r["equal"] for r in rows)
        rec["samples"][smp] = {"frames": rows, "all_equal": eq, "code_more_than_eye": sum(1 for r in rows if r["eye"] is not None and r["code"] > r["eye"]),
                               "code_less_than_eye": sum(1 for r in rows if r["eye"] is not None and r["code"] < r["eye"]),
                               "human_file": str(a.human_a if smp == "A" else a.human_b)}
        ok = ok and eq
    if a.human_c:
        hc = json.load(open(a.human_c))["counts"]
        rows = []
        for x in hc:
            sk = x["set"].replace("/", "_")
            u = np.asarray(Image.open(sd / "C" / x["run"] / sk / f"row{int(x['row'])}_step{int(x['step']):02d}.png").convert("RGB"))
            n = components(masks(u[None])[0], close=a.close)
            rows.append({"run": x["run"], "set": x["set"], "row": int(x["row"]), "step": int(x["step"]), "code": n, "eye": int(x["pieces_by_eye"]),
                         "equal": n == int(x["pieces_by_eye"])})
        eq = bool(rows) and all(r["equal"] for r in rows)
        rec["samples"]["C"] = {"frames": rows, "all_equal": eq, "code_more_than_eye": sum(1 for r in rows if r["code"] > r["eye"]),
                               "code_less_than_eye": sum(1 for r in rows if r["code"] < r["eye"]), "human_file": str(a.human_c)}
        ok = ok and eq
    else:
        rec["samples"]["C"] = None
        ok = False if a.need_c else ok
    rec["passed"] = ok
    rec["reading"] = "A code > eye: the closing is too small; B or C code < eye: the closing is too large (design 24, 26)"
    rec["utc"] = utc()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"V-frame check: passed {ok}", flush=True)
    return 0 if ok else 3


def cmd_collect(a):
    import numpy as np
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    arr, summary = {}, {}
    for js in sorted(d.glob("*_e*.json")):
        r = json.load(open(js))
        z = np.load(d / f"{r['label']}.npz")
        for k in z.files:
            kind, size = k.split("/")
            if kind == "n":
                arr[f"n/{r['label']}/{size}"] = z[k]
            elif f"n_real/{size}" not in arr:
                arr[f"n_real/{size}"] = z[k]
        summary[r["label"]] = {"share": r["share"], "passed": r["passed"], "frames": r["frames"]}
    tmp = d / "components.tmp.npz"
    np.savez(tmp, **arr)
    os.replace(tmp, d / "components.npz")
    (d / "components.json").write_text(json.dumps({"labels": summary, "auto_used": a.auto_used == "true", "utc": utc()}, indent=1))
    print(f"collect: {len(summary)} labels", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("eval")
    v = sub.add_parser("vframe")
    for p in (e, v):
        p.add_argument("--row", required=True, choices=sorted(ROWS))
        p.add_argument("--run", required=True)
        p.add_argument("--step", type=int, required=True, choices=sorted(KS.values()))
        p.add_argument("--device", default="cuda")
        p.add_argument("--max_eps", type=int, default=0)
    e.add_argument("--out", required=True)
    v.add_argument("--out_dir", required=True)
    v.add_argument("--png", default="")
    v.add_argument("--dec_dir", default=str(ROOT / "train_runs" / "lc6_patch" / "decoders"))
    vs = sub.add_parser("vsample")
    vs.add_argument("--out", required=True)
    vs.add_argument("--device", default="cuda")
    vs.add_argument("--dec_dir", default=str(ROOT / "train_runs" / "lc6_patch" / "decoders"))
    c = sub.add_parser("vcheck")
    c.add_argument("--sample_dir", required=True)
    c.add_argument("--human_a", required=True)
    c.add_argument("--human_b", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--close", type=int, default=CLOSE_ITERS)
    c.add_argument("--human_c", default="", help="the eye counts of sample C: counts = [{run, set, row, step, pieces_by_eye}] (design 26)")
    c.add_argument("--need_c", default="true", choices=("true", "false"), help="design 26: the check passes only with sample C as well")
    vc = sub.add_parser("vsample_c")
    vc.add_argument("--out", required=True)
    vc.add_argument("--device", default="cuda")
    vc.add_argument("--dec_dir", default=str(ROOT / "train_runs" / "lc6_patch" / "decoders"))
    vc.add_argument("--max_eps", type=int, default=0)
    vc.add_argument("--max_runs", type=int, default=0)
    vc.add_argument("--max_sets", type=int, default=0)
    k = sub.add_parser("collect")
    k.add_argument("--dir", required=True)
    k.add_argument("--auto_used", default="true", choices=("true", "false"), help="false when design 24 drops the automatic part (eye check only)")
    a = ap.parse_args(argv)
    return {"eval": cmd_eval, "vframe": cmd_vframe, "vsample": cmd_vsample, "vsample_c": cmd_vsample_c, "vcheck": cmd_vcheck,
            "collect": cmd_collect}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
