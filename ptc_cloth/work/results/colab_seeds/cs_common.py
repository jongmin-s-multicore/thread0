"""Colab second seeds: shared helpers for the two-seed reports (Engineer criteria results/lab/shared/engineer/20261203_colab_second_seeds.md K4; design addenda:
predictor compare 26, PT-C split 13, damping/force 13, VF 13 and 15; Coder 2026-12-03). numpy only.

The passed reports read every row from fixed folders (runs/lc6_patch/eval, runs/<exp>/eval, .../stage1/run_status_seed<S>.json). For the Colab seed the same
arms come from another folder (the VM's runs, fetched to this machine). merge() builds a folder of the passed report's layout in which every file is a symbolic
link to its source, chosen per (arm, seed), and the run-status files are rewritten per seed from the chosen sources (only the entries of the arms taken from that
source). The passed report then runs unchanged on the merged folder. sources.json in the merged folder lists every link with its source path and sha256.
card_of() reads the device record and torch version from an evaluation file's meta (the card and torch of a seed, written next to the marks).
"""
import glob
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def link(src, dst, rec):
    src, dst = Path(src).resolve(), Path(dst)
    if not src.exists():
        raise SystemExit(f"missing input {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        same = dst.is_symlink() and Path(os.readlink(dst)).resolve() == src
        if not same:
            raise SystemExit(f"{dst} exists with another source")
        return
    os.symlink(src, dst)
    rec[str(dst)] = {"source": str(src), "sha256": sha256(src)}


def eval_files(eval_dir, arm, seed, suffixes=(".npz",)):
    """the files <arm>_s<seed>_e<k><suffix> of a folder"""
    out = []
    for f in sorted(glob.glob(os.path.join(eval_dir, f"{arm}_s{seed}_e*"))):
        name = os.path.basename(f)
        if re.match(rf"^{arm}_s{seed}_e\d+", name) and any(name.endswith(s) for s in suffixes):
            out.append(f)
    return out


def status_entries(stage1_dir, seed, arm_names):
    """the diverged entries of <stage1>/run_status_seed<seed>.json for the given arm names (as written there, e.g. 'PT-C')"""
    p = Path(stage1_dir) / f"run_status_seed{seed}.json"
    if not p.exists():
        return [], None
    j = json.load(open(p))
    return [d for d in j.get("diverged", []) if d.get("arm") in arm_names], str(p)


def merge(out, rows, links=(), suffixes=(".npz",)):
    """out: the merged folder (made new; must not exist).
    rows: [(sub, arm, status_arm_name, seed, src_root)]: sub is the merged folder's sub-root ('lc6' or 'runs'); the files src_root/eval/<arm>_s<seed>_e* are
          linked to out/sub/eval/, and the diverged entries of src_root/stage1/run_status_seed<seed>.json for status_arm_name go to out/sub/stage1/run_status_seed<seed>.json.
    links: [(src, dst relative to out)] linked as they are (Stage 0 files, counts, checks).
    Returns the sources record (also written to out/sources.json)."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists: the merged folder is made new for every report")
    rec, status = {}, {}
    for sub, arm, sname, seed, src in rows:
        fs = eval_files(Path(src) / "eval", arm, seed, suffixes)
        for f in fs:
            link(f, out / sub / "eval" / os.path.basename(f), rec)
        ent, path = status_entries(Path(src) / "stage1", seed, (sname,))
        key = (sub, seed)
        status.setdefault(key, {"diverged": [], "sources": []})
        status[key]["diverged"] += ent
        status[key]["sources"].append({"arm": sname, "file": path, "sha256": sha256(path) if path else None})
    for (sub, seed), v in status.items():
        p = out / sub / "stage1" / f"run_status_seed{seed}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"diverged": v["diverged"], "merged_from": v["sources"]}, indent=1))
    for src, dst in links:
        link(src, out / dst, rec)
    j = {"links": rec, "rows": [{"sub": s, "arm": a, "status_arm": n, "seed": sd, "source_root": str(r)} for s, a, n, sd, r in rows]}
    (out / "sources.json").write_text(json.dumps(j, indent=1))
    return j


def card_of(npz):
    """(gpu name, torch) from an evaluation file's meta (keys device.gpu / torch; None when absent)"""
    with np.load(npz, allow_pickle=False) as z:
        if "meta" not in z.files:
            return None, None
        m = json.loads(str(z["meta"]))
    dev = m.get("device") or {}
    return (dev.get("gpu") if isinstance(dev, dict) else None), (m.get("torch") or (dev.get("torch") if isinstance(dev, dict) else None))


def cards(out, sub, arms, seeds):
    """{arm: {seed: [(gpu, torch), ...distinct]}} over the merged eval files"""
    res = {}
    for arm in arms:
        for s in seeds:
            vals = sorted({card_of(f) for f in eval_files(Path(out) / sub / "eval", arm, s)}, key=str)
            res.setdefault(arm, {})[str(s)] = [list(v) for v in vals]
    return res


def seed_card_line(card_map, seed):
    """one 'seed S: <gpu>, torch <v>' text from the arms' cards of the seed (all arms of a seed should agree: K1)"""
    vals = {tuple(v) for arm in card_map.values() for v in arm.get(str(seed), [])}
    if not vals:
        return f"seed {seed}: card 기록 없음"
    if len(vals) > 1:
        return f"seed {seed}: card 가 arm 사이에 다름 ({'; '.join(f'{g}, torch {t}' for g, t in sorted(vals, key=str))})"
    g, t = next(iter(vals))
    return f"seed {seed}: {g}, torch {t}"


def append_md(path, lines):
    with open(path, "a") as f:
        f.write("\n" + "\n".join(lines) + "\n")
