"""PT-C mechanism: evaluation, version 3: the frames of the eye check of V-frame and the reading of two eye records (design
results/lab/design/20261208_ptc_mechanism/design.md 32, 33; Engineer and Lab 2026-12-08; Coder). dino_wm env, cwd = thread0-clothsize.

Version 2 (pm_eval_v2.py, which runs version 1 pm_eval.py with the rows R1, R1b) is imported unchanged; every command of it stays. Added:
  vframe_eye     (GPU) one run-checkpoint: the rollout of row 0 of nine/ind, nine/a060, nine/a160 (1.00, 0.60, 1.60; lc6p_eval's frames, actions,
                 standardization and run_batch after the row's setup, as vframe) and the real tokens of the same frames (Enc-Dec), both drawn by the shared
                 decoder D_(n mod 2) at steps 6, 9, 12 -> <out>/<label>/<size>_row0_step<ss>_{model,encdec}.png (18 PNGs) and <out>/<label>/frames.json
                 (the sha256 of every PNG, the run, checkpoint, decoders, device). No mask, no count, no metric (design 32: by eye only). --out must not be inside
                 the folders of the numbers (eval/, vframe/).
  eye_template   (CPU) an empty eye record in the list form for one row and seed and one person, for whoever wants one: the 45 frames (checkpoints 26-30 x
                 1.00, 0.60, 1.60 x steps 6, 9, 12), each {"ckpt", "size", "step", "mark": null, "real_two_pieces": null}; marks are "조각남", "번짐",
                 "꼴을 지킴". The person fills it, writes "locked_utc" and tells Lab the file and its sha256.
  eye_read       (CPU) the two records of a row and seed, each in the list form or the row form (the Analyst's file results/lab/analysis/ptc_mechanism/
                 vframe_eye.json: {"<ROW>": {"locked_utc", "checkpoints": {"<ROW>_s<S>_eNN": {"pass", "frames": {"<size>_step<ss>": {...}}}}}}; the
                 Engineer's results/lab/shared/engineer/vframe_eye2_<ROW>_s<S>.json in either form) -> the checkpoint passes (design 32: a checkpoint fails when 2 or more of the three step-12 frames are
                 "조각남" or "번짐"; a "조각남" whose Enc-Dec frame is two pieces (real_two_pieces true) is not counted), per person; agreement (design 33):
                 the five checkpoint passes equal in both records -> those values; any difference -> "읽지 못함 (두 눈 셈이 다름)"; the share of frames
                 with the same mark is written as narrative; a stated "pass" of the row form that differs from the rule is listed. The row's gate also needs G1-G3 (not here).
usage (cwd thread0-clothsize, env sourced):
  python results/ptc_mech/pm_eval_v3.py vframe_eye --row F2b --run train_runs/ptc_mech/F2b_s0 --step 61170 --out runs/ptc_mech/vframe_eye
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_eval_v3.py eye_template --row F2b --seed 0 --by Engineer --out runs/ptc_mech/vframe_eye/records/F2b_s0_engineer.json
  CUDA_VISIBLE_DEVICES= python results/ptc_mech/pm_eval_v3.py eye_read --row F2b --seed 0 --a <Engineer's record> --b <Analyst's record> --out runs/ptc_mech/vframe_eye/F2b_s0_eye.json
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pm_eval_v2 as V2  # noqa: E402

V1 = V2.V1
EYE_SIZES = ("ind", "a060", "a160")
MARKS = ("조각남", "번짐", "꼴을 지킴")
BAD = ("조각남", "번짐")
NUMBER_DIRS = ("eval", "vframe")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_vframe_eye(a):
    import numpy as np
    from PIL import Image
    out_root = Path(a.out).resolve()
    for d in NUMBER_DIRS:
        nd = (V1.ROOT / "runs" / "ptc_mech" / d).resolve()
        if out_root == nd or nd in out_root.parents:
            raise SystemExit(f"--out must be apart from the numbers ({nd})")
    E = V1.setup(a.row)
    P, M, TR, torch = E.P, E.M, E.TR, E.torch
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))
    label = f"{a.row}_s{cfg['seed']}_e{ {v: k for k, v in V1.KS.items()}[a.step]}"
    od = out_root / label
    if (od / "frames.json").exists():
        raise SystemExit(f"{od}/frames.json exists: never overwritten")
    dev = torch.device(a.device)
    model = M.build(cfg["kind"], cfg["arm"], None)
    model.load_state_dict(torch.load(run / f"weights_step{a.step}.pt", map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    _, _, rec = TR.action_table()
    if not (rec["mean"] == cfg["action"]["mean"] and rec["std"] == cfg["action"]["std"]):
        raise SystemExit("the action statistics differ from the run's config.json record")
    mean, std = torch.tensor(rec["mean"]), torch.tensor(rec["std"])
    st = TR.Standardize(cfg["kind"], dev)
    P.dino_env()
    import lc6p_decoder as D
    import lc6p_vread as VR
    decs = {p: D.load_decoder(Path(a.dec_dir) / f"D{p}" / "decoder.pt", dev) for p in (0, 1)}
    idx = [s - E.C4 for s in V1.VF_STEPS]
    od.mkdir(parents=True, exist_ok=True)
    files, episodes = {}, {}
    for size in EYE_SIZES:
        tok, Z, A, num = V1.load_frames(E, V1.VF_SETS[size], 1, dev, st, model, mean, std)
        with torch.no_grad():
            roll, _ = E.run_batch(model, Z, A)
        rb = (roll.reshape(1, -1, P.N_PATCH, M.VIS) * st.sd + st.mu).float().cpu().numpy()
        real = tok[:, E.C4:].float().cpu().numpy()
        dec = decs[int(num[0]) % 2]
        frames = {"model": VR.draw(dec, rb[0][idx], dev), "encdec": VR.draw(dec, real[0][idx], dev)}
        episodes[size] = {"set": V1.VF_SETS[size], "row": 0, "episode_number": int(num[0]), "decoder": f"D{int(num[0]) % 2}"}
        for kind, u8 in frames.items():
            for j, s in enumerate(V1.VF_STEPS):
                f = od / f"{size}_row0_step{s:02d}_{kind}.png"
                Image.fromarray(np.asarray(u8[j])).save(f)
                files[f.name] = sha(f)
    rec_out = {"what": "V-frame eye-check frames (design 32): row 0 of 1.00, 0.60, 1.60 at steps 6, 9, 12, model rollout and Enc-Dec; no count, no metric",
               "label": label, "row": a.row, "run": str(run.resolve()), "config_sha256": sha(run / "config.json"), "step": a.step,
               "weights_sha256": sha(run / f"weights_step{a.step}.pt"), "episodes": episodes, "png_sha256": files,
               "decoders_sha256": {p: P.sha256(Path(a.dec_dir) / f"D{p}" / "decoder.pt") for p in (0, 1)}, "device": P.FC.device_record(a.device),
               "code_sha256": {"pm_eval_v3.py": sha(__file__), "pm_eval.py": sha(V1.__file__)}, "utc": V1.utc()}
    (od / "frames.json.tmp").write_text(json.dumps(rec_out, indent=1, ensure_ascii=False))
    os.replace(od / "frames.json.tmp", od / "frames.json")
    print(f"V-frame eye frames {label}: {len(files)} PNGs", flush=True)
    return 0


def frame_keys():
    return [(k, size, s) for k in sorted(V1.KS) for size in EYE_SIZES for s in V1.VF_STEPS]


def cmd_eye_template(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    rec = {"row": a.row, "seed": a.seed, "by": a.by, "rule": "design 32-33: mark each frame 조각남 / 번짐 / 꼴을 지킴 before opening the row's numbers; "
           "real_two_pieces true when the Enc-Dec frame of the same image is two pieces (folded); write locked_utc and tell Lab the file and its sha256",
           "frames_folder": f"runs/ptc_mech/vframe_eye/{a.row}_s{a.seed}_e<26..30>/", "locked_utc": None,
           "frames": [{"ckpt": k, "size": size, "step": s, "mark": None, "real_two_pieces": None} for k, size, s in frame_keys()]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


def passes(rec):
    """{ckpt: passed} by design 32 from one record; raises when a step-12 mark is missing or unknown"""
    by = {(f["ckpt"], f["size"], f["step"]): f for f in rec["frames"]}
    out, why = {}, {}
    for k in sorted(V1.KS):
        bad = []
        for size in EYE_SIZES:
            f = by.get((k, size, 12))
            if f is None or f.get("mark") not in MARKS:
                raise SystemExit(f"{rec.get('by')}: checkpoint {k} {size} step 12 has no mark of {MARKS}")
            counted = f["mark"] in BAD and not (f["mark"] == "조각남" and f.get("real_two_pieces") is True)
            if counted:
                bad.append(size)
        out[k], why[k] = len(bad) < 2, bad
    return out, why


def normalize(path, row, seed):
    """a record in either form -> {"by", "row", "seed", "locked_utc", "frames": [...], "stated_pass": {ckpt: bool} or None}
    list form (eye_template): {"row", "seed", "by", "locked_utc", "frames": [{"ckpt", "size", "step", "mark", "real_two_pieces"}]}
    row form (the Analyst's results/lab/analysis/ptc_mechanism/vframe_eye.json): {"<ROW>": {"locked_utc", "checkpoints": {"<ROW>_s<S>_eNN": {"pass",
        "frames": {"<size>_step<ss>": {"mark", "real_two_pieces"}}}}}}"""
    j = json.load(open(path))
    if isinstance(j.get("frames"), list):
        if j.get("row") != row or int(j.get("seed", -1)) != seed:
            raise SystemExit(f"the record {path} is for {j.get('row')} seed {j.get('seed')}, not {row} seed {seed}")
        return dict(j, stated_pass=None)
    if row not in j or "checkpoints" not in j[row]:
        raise SystemExit(f"the record {path} has no {row} (list form or row form expected), not {row} seed {seed}")
    r, frames, stated = j[row], [], {}
    for k in sorted(V1.KS):
        c = r["checkpoints"].get(f"{row}_s{seed}_e{k}")
        if c is None:
            raise SystemExit(f"the record {path}: {row}_s{seed}_e{k} is missing")
        stated[k] = c.get("pass")
        for key, f in c.get("frames", {}).items():
            size, st = key.rsplit("_step", 1)
            frames.append({"ckpt": k, "size": size, "step": int(st), "mark": f.get("mark"), "real_two_pieces": f.get("real_two_pieces")})
    return {"by": r.get("by", str(path)), "row": row, "seed": seed, "locked_utc": r.get("locked_utc"), "frames": frames, "stated_pass": stated}


def cmd_eye_read(a):
    ra, rb = normalize(a.a, a.row, a.seed), normalize(a.b, a.row, a.seed)
    for r in (ra, rb):
        if not r.get("locked_utc"):
            raise SystemExit(f"the record of {r.get('by')} is not locked (locked_utc)")
    pa, wa = passes(ra)
    pb, wb = passes(rb)
    same = all(pa[k] == pb[k] for k in pa)
    ka = {(f["ckpt"], f["size"], f["step"]): f.get("mark") for f in ra["frames"]}
    kb = {(f["ckpt"], f["size"], f["step"]): f.get("mark") for f in rb["frames"]}
    keys = frame_keys()
    agree = sum(1 for k in keys if ka.get(k) is not None and ka.get(k) == kb.get(k)) / len(keys)
    rec = {"row": a.row, "seed": a.seed, "records": {"a": {"by": ra.get("by"), "file": str(a.a), "sha256": sha(a.a), "locked_utc": ra["locked_utc"]},
                                                     "b": {"by": rb.get("by"), "file": str(a.b), "sha256": sha(a.b), "locked_utc": rb["locked_utc"]}},
           "checkpoint_passed": {"a": {str(k): v for k, v in pa.items()}, "b": {str(k): v for k, v in pb.items()}},
           "counted_step12": {"a": {str(k): v for k, v in wa.items()}, "b": {str(k): v for k, v in wb.items()}},
           "stated_pass_differs": {w: [k for k in sorted(V1.KS) if r["stated_pass"] is not None and r["stated_pass"].get(k) is not None
                                       and r["stated_pass"][k] != p[k]] for w, r, p in (("a", ra, pa), ("b", rb, pb))},
           "same_checkpoint_passes": same, "frame_mark_agreement": agree,
           "result": {str(k): pa[k] for k in pa} if same else "읽지 못함 (두 눈 셈이 다름)",
           "rule": "design 32: a checkpoint fails when 2 or more of the three step-12 frames are 조각남 or 번짐 (조각남 with a two-piece Enc-Dec not counted); "
                   "design 33: the five checkpoint passes must agree between the two records, else 읽지 못함; the row also needs G1-G3",
           "code_sha256": sha(__file__), "utc": V1.utc()}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}: same checkpoint passes {same}", flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("vframe_eye", "eye_template", "eye_read"):
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        sub = ap.add_subparsers(dest="command", required=True)
        v = sub.add_parser("vframe_eye")
        v.add_argument("--row", required=True, choices=sorted(V1.ROWS))
        v.add_argument("--run", required=True)
        v.add_argument("--step", type=int, required=True, choices=sorted(V1.KS.values()))
        v.add_argument("--out", required=True)
        v.add_argument("--device", default="cuda")
        v.add_argument("--dec_dir", default=str(V1.ROOT / "train_runs" / "lc6_patch" / "decoders"))
        t = sub.add_parser("eye_template")
        t.add_argument("--row", required=True)
        t.add_argument("--seed", type=int, required=True)
        t.add_argument("--by", required=True)
        t.add_argument("--out", required=True)
        r = sub.add_parser("eye_read")
        r.add_argument("--row", required=True)
        r.add_argument("--seed", type=int, required=True)
        r.add_argument("--a", required=True)
        r.add_argument("--b", required=True)
        r.add_argument("--out", required=True)
        a = ap.parse_args(argv)
        return {"vframe_eye": cmd_vframe_eye, "eye_template": cmd_eye_template, "eye_read": cmd_eye_read}[a.command](a)
    return V2.main(argv)


if __name__ == "__main__":
    sys.exit(main())
