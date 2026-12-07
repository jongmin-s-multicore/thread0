"""Test of the cloth mid2 training code: m2_prep.py, m2_checks.py, run_m2_c.sh, run_m2_b.sh (design 20261207_cloth_mid4_followup 17.1-17.3, 17.6, 1c9ccd2f; Lab
2026-12-07; Coder). CPU, small: no training, no token encoded, the 37 GB mid4 token file only linked and 64 frames read. No value is printed.
  1 the passed files are unchanged (cloth_mid4 SHA256SUMS_m4_c_seed, m4_stage1; lc6_patch stage0, stage1); bash -n; SHA256SUMS_m2_train
  2 m2_prep list, actions, cache, vlist on the real mid4 inputs into a temporary M2_DATA: V-list-2 passes (950 + 950, the mid4 split file's names, mod 40 in 0..18);
    the actions are the mid4 rows of those episodes in order, the json's mean / std are the mid2 rows' (not mid4's); the index keeps the mid4 offsets of exactly
    those episodes; the token and action files are links to the mid4 cache; lc6p_train.Clips on the mid2 inputs (the m4_train swap with M4_DATA) sees 1,900
    episodes and its clip 0 tokens equal the mid4 cache rows; outputs never overwritten
  3 m2_prep stats = lc6p_stats.stats (passed) bit for bit: on a made-up cache, the whole cache; a contiguous subset against lc6p_stats on a cache holding only
    those rows; a non-contiguous subset the same; several chunk sizes
  4 m2_checks: bcmd on B's real log: only the out folder, --extra_split, --tag differ, --seeds 0, out absolute; the trainer record; blist passes on the mid4
    split file's a080 / a125 part and fails with one name changed or a third split; vseed2 passes with the list / stats / action / time / card keys changed and
    fails on lr, on a changed initial-weight sha, on another m4_train sha
  5 run_m2_c.sh with a fake interpreter: a card other than the RTX 3090 refused; prep, bench --kind PT --arm C, train --seed 0 with M4_DATA / M4_ACTIONS /
    M4_TRAIN_ROOT of mid2; V-seed-C2 passes -> STAGE1_DONE; a failed V-seed-C2 stops the training; two non-finite runs -> status.json diverged PTC_s0
  6 run_m2_b.sh with a fake trainer: the command of cmd.json run with --list_only and then without; V-cmd-B2 part 2 failing (wrong list) stops before training;
    BTRAIN_DONE with epochs 14 and 15; a card other than the RTX 3090 refused
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_train.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
M4D = ROOT / "data_ssd" / "cloth_mid4"
SPLIT4 = ROOT / "runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json"
REF0 = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"
TD = Path(tempfile.mkdtemp(prefix="m2t_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090}"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
if [ "$1" = "-I" ]; then
  case "$2" in *m2_checks.py) [ -n "${FAKE_CHECKS_REAL:-}" ] && exec "$REAL" "$@" ;; esac
fi
exec "$REAL" -c '
import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps({"argv": a, "env": {k: os.environ.get(k) for k in ("M4_DATA", "M4_ACTIONS", "M4_TRAIN_ROOT")}}) + "\n")
if a[0] == "-I":
    script, cmd = Path(a[1]).name, a[2]
    o = Path(a[a.index("--out") + 1]) if "--out" in a else None
    if script == "m2_prep.py":
        sys.exit(0)
    if script == "m4_train_v2.py" and cmd == "bench":
        o.parent.mkdir(parents=True, exist_ok=True); o.write_text("{}")
    elif script == "m4_train_v2.py" and cmd == "train":
        run = Path(os.environ["M4_TRAIN_ROOT"]) / "PTC_s0"; run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text("{}")
        if os.environ.get("FAKE_BAD"):
            time.sleep(60)
        if os.environ.get("FAKE_NONFINITE"):
            (run / "NONFINITE").write_text("x"); sys.exit(1)
        (run / "TRAIN_DONE").write_text("x")
    elif script == "m2_checks.py" and cmd == "vseed2":
        o.parent.mkdir(parents=True, exist_ok=True); bad = bool(os.environ.get("FAKE_BAD"))
        o.write_text(json.dumps({"passed": not bad})); sys.exit(3 if bad else 0)
    sys.exit(0)
if a[0].endswith("predictor_multi.py"):
    out = Path(a[3]); out.mkdir(parents=True, exist_ok=True)
    s4 = json.load(open(os.environ["FAKE_SPLIT4"]))
    keep = {k: v for k, v in s4["splits"].items() if k in ("a080_train", "a125_train")}
    if os.environ.get("FAKE_BADLIST"):
        keep["a080_train"] = {"train": keep["a080_train"]["train"][:-1], "held_out": {}}
    body = {"extra_split": "a080_train,a125_train", "splits": keep, "base_train": dict(s4["base_train"])}
    json.dump(body, open(out / "train_cloth_sim_h1f5_mid2_split.json", "w"))
    if "--list_only" not in a:
        for e in (5, 10, 14, 15):
            (out / f"train_cloth_sim_h1f5_mid2_s0_ep{e}.pt").write_bytes(b"w")
    sys.exit(0)
sys.exit(5)
' "$@"
'''


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def env_sourced():
    src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
    e = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)
    e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    return e


def py(args, env, cwd=None):
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, cwd=cwd or ROOT / "thread0-clothsize", timeout=1800)


CLIPS = r'''
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import m4_train as MT
P, LT = MT.swap()
ds = LT.Clips(13)
idx4 = json.load(open(sys.argv[2] + "/cache/index.json"))
at4 = {(e["split"], e["name"]): e for e in idx4["sets"]["train"]["episodes"]}
e0 = ds.eps[ds.clips[0][0]]
t4 = np.load(sys.argv[2] + "/cache/train_tokens.npy", mmap_mode="r")
rows = at4[(e0["split"], e0["name"])]["offset"] + ds.clips[0][1] + 5 * np.arange(13)
same = bool(np.array_equal(ds[0]["tok"].numpy(), np.asarray(t4[rows])))
print("RESULT " + json.dumps({"eps": len(ds.eps), "same": same, "h5": str(P.TRAIN_H5), "splits": sorted({e["split"] for e in ds.eps})}))
'''


def result(r):
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return None


def fake_cache(d, n_eps, n_obs):
    """a made-up cache: episodes of n_obs frames, float16 tokens, the index fields m2_prep reads"""
    rng = np.random.default_rng(3)
    d.mkdir(parents=True)
    n = n_eps * n_obs
    tok = np.lib.format.open_memmap(d / "train_tokens.npy", mode="w+", dtype=np.float16, shape=(n, 196, 384))
    for s in range(0, n, 64):
        tok[s:s + 64] = rng.normal(0.5, 2.0, size=tok[s:s + 64].shape).astype(np.float16)
    tok.flush()
    eps = [{"split": "a080_train" if i % 2 else "a060_train", "name": f"episode_{i:05d}.mp4", "offset": i * n_obs, "n_obs": n_obs, "a_offset": i * (n_obs - 1),
            "n_act": n_obs - 1} for i in range(n_eps)]
    json.dump({"sets": {"train": {"episodes": eps, "frames": n}}}, open(d / "index.json", "w"))
    return eps


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m2_train"], cwd=CODE, capture_output=True, text=True)
        q = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_c_seed", "SHA256SUMS_m4_stage1"], cwd=ROOT / "results" / "cloth_mid4", capture_output=True, text=True)
        r_ = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_stage0", "SHA256SUMS_stage1"], cwd=ROOT / "results" / "lc6_patch", capture_output=True, text=True)
        bn = [subprocess.run(["bash", "-n", str(CODE / f)], capture_output=True).returncode for f in ("run_m2_c.sh", "run_m2_b.sh")]
        sums = (CODE / "SHA256SUMS_m2_train").read_text()
        check("1 passed files unchanged, bash -n, sums", p.returncode == q.returncode == r_.returncode == 0 and bn == [0, 0]
              and all(f in sums for f in ("m2_prep.py", "m2_checks.py", "run_m2_c.sh", "run_m2_b.sh", "tests/test_m2_train.py", "README_m2_train.md")))

        env = env_sourced()
        M2 = TD / "m2data"
        e2 = dict(env, M2_DATA=str(M2))
        rs = [py([CODE / "m2_prep.py", c], e2) for c in ("list", "actions", "cache", "vlist")]
        ok = [r.returncode for r in rs] == [0, 0, 0, 0]
        if ok:
            import h5py
            L = json.load(open(M2 / "mid2_list.json"))
            V = json.load(open(M2 / "v_list2.json"))
            ok &= L["V-list-2 (list)"]["passed"] and V["passed"] and V["cells_differ"] == 0 and V["frames_checked"] == 64 and len(L["episodes"]) == 1900
            idx2, idx4 = json.load(open(M2 / "cache" / "index.json")), json.load(open(M4D / "cache" / "index.json"))
            want = [e for e in idx4["sets"]["train"]["episodes"] if e["split"] in ("a080_train", "a125_train")]
            ok &= idx2["sets"]["train"]["episodes"] == want and idx2["sets"]["train"]["frames"] == sum(e["n_obs"] for e in want)
            ok &= all((M2 / "cache" / f).is_symlink() and (M2 / "cache" / f).resolve() == (M4D / "cache" / f).resolve() for f in ("train_tokens.npy", "train_actions.npy"))
            j4, j2 = json.load(open(M4D / "mid4_actions.json")), json.load(open(M2 / "mid2_actions.json"))
            pos = {(e["split"], e["name"]): i for i, e in enumerate(j4["episodes"])}
            with h5py.File(M4D / "mid4_actions.h5") as f4, h5py.File(M2 / "mid2_actions.h5") as f2:
                a4, o4, l4 = f4["action"][:], f4["ep_offset"][:], f4["ep_len"][:]
                a2, o2, l2 = f2["action"][:], f2["ep_offset"][:], f2["ep_len"][:]
            ok &= all(np.array_equal(a2[o2[k]: o2[k] + l2[k]], a4[o4[pos[(e['split'], e['name'])]]: o4[pos[(e['split'], e['name'])]] + l4[pos[(e['split'], e['name'])]]], equal_nan=True)
                      for k, e in enumerate(j2["episodes"]))
            ok2 = a2[~np.isnan(a2).any(1)]
            ok &= np.allclose(j2["action_mean"], ok2.mean(0)) and j2["action_mean"] != j4["action_mean"]
            # Clips through the m4_train swap: stats must exist for swap(); a placeholder copy of mid4's file is used for this check only
            shutil.copy2(M4D / "token_stats.npz", M2 / "token_stats.npz")
            rc = py(["-c", CLIPS, ROOT / "results" / "cloth_mid4", M4D], dict(e2, M4_DATA=str(M2), M4_ACTIONS=str(M2 / "mid2_actions.h5")))
            res = result(rc) or {}
            ok &= res.get("eps") == 1900 and res.get("same") is True and res.get("splits") == ["a080_train", "a125_train"] and res.get("h5", "").endswith("mid2_actions.h5")
            (M2 / "token_stats.npz").unlink()
            again = py([CODE / "m2_prep.py", "list"], e2)
            ok &= again.returncode != 0 and "never overwritten" in again.stderr
            if not ok:
                print(rc.stderr[-500:])
        check("2 prep on the real mid4 inputs: V-list-2, actions, index, links, Clips sees the mid2 episodes, no overwrite", bool(ok),
              " | ".join(r.stderr[-200:] for r in rs if r.returncode))

        sys.path.insert(0, str(CODE))
        import m2_prep as MP
        fc = TD / "fake4" / "cache"
        fake_cache(fc, 12, 20)
        sub = TD / "sub" / "cache"
        sub.mkdir(parents=True)
        tok = np.load(fc / "train_tokens.npy", mmap_mode="r")
        ok = True
        details = []
        for chunk in (2048, 37, 64):
            out = TD / f"lc_full_{chunk}.npz"
            r = py([ROOT / "results" / "lc6_patch" / "lc6p_stats.py", "stats", "--chunk", chunk, "--out", out], dict(env, LC6P_CACHE=str(fc)))
            z = np.load(out)
            mu, sd, mmu, msd, n = MP.stats_of(tok, np.arange(tok.shape[0]), chunk)
            same = r.returncode == 0 and all(np.array_equal(z[k], v) for k, v in (("token_mean", mu), ("token_std", sd), ("mean_mean", mmu), ("mean_std", msd)))
            ok &= same
            details.append(f"full {chunk} {same}")
            for name, rows in (("contig", np.arange(60, 180)), ("gaps", np.concatenate([np.arange(0, 40), np.arange(100, 140), np.arange(200, 220)]))):
                d = TD / f"sub_{name}_{chunk}" / "cache"
                d.mkdir(parents=True)
                np.save(d / "train_tokens.npy", np.asarray(tok[rows]))
                (d / "index.json").write_text("{}")
                o2 = TD / f"lc_{name}_{chunk}.npz"
                r2 = py([ROOT / "results" / "lc6_patch" / "lc6p_stats.py", "stats", "--chunk", chunk, "--out", o2], dict(env, LC6P_CACHE=str(d)))
                z2 = np.load(o2)
                m = MP.stats_of(tok, rows, chunk)
                same = r2.returncode == 0 and all(np.array_equal(z2[k], v) for k, v in zip(("token_mean", "token_std", "mean_mean", "mean_std"), m[:4]))
                ok &= same
                details.append(f"{name} {chunk} {same}")
        check("3 stats = lc6p_stats.stats bit for bit (whole, contiguous, gaps; chunks 2048, 37, 64)", bool(ok), "; ".join(details))

        import m2_checks as MC
        r = py([CODE / "m2_checks.py", "bcmd", "--out", TD / "b"], env, cwd=TD)
        ok = r.returncode == 0
        if ok:
            c = json.load(open(TD / "b" / "cmd.json"))
            ref = MC.ref_argv()
            ok &= c["argv"][:2] == ref[:2] and c["argv"][4] == str((TD / "b").resolve() / "out") and os.path.isabs(c["argv"][4])
            ok &= c["options_differing"] == ["--extra_split", "--tag"] and c["positionals_differing"] == [2] and c["seeds"] == ["0", "0"]
            ok &= c["argv"][c["argv"].index("--extra_split") + 1] == "a080_train,a125_train" and c["argv"][c["argv"].index("--tag") + 1] == "mid2"
            ok &= set(c["trainer"]["files"]) == {"predictor_multi.py", "predictor_long.py"} and c["trainer"]["B_started_utc"] == "2026-11-12T18:27:35Z"
        s4 = json.load(open(SPLIT4))
        good = {"splits": {k: v for k, v in s4["splits"].items() if k in ("a080_train", "a125_train")}, "base_train": s4["base_train"]}
        bad1 = json.loads(json.dumps(good))
        bad1["splits"]["a125_train"]["train"][3] = "episode_99999.mp4"
        bad2 = json.loads(json.dumps(good))
        bad2["splits"]["a060_train"] = s4["splits"]["a060_train"]
        rcs = []
        for nm, body in (("good", good), ("bad1", bad1), ("bad2", bad2)):
            json.dump(body, open(TD / f"{nm}.json", "w"))
            rcs.append(py([CODE / "m2_checks.py", "blist", "--split", TD / f"{nm}.json", "--out", TD / f"bl_{nm}.json"], env).returncode)
        ok &= rcs == [0, 3, 3]
        ref = TD / "c4"
        ref.mkdir()
        for f in ("config.json", "mid4_inputs.json"):
            shutil.copy2(REF0 / f, ref / f)
        c0, i0 = json.load(open(ref / "config.json")), json.load(open(ref / "mid4_inputs.json"))

        def mk(name, cu, iu):
            d = TD / name
            d.mkdir()
            json.dump(dict(c0, **cu), open(d / "config.json", "w"))
            json.dump(dict(i0, **iu), open(d / "mid4_inputs.json", "w"))
            return d
        ch = {"cache_index_sha256": "x", "stats_sha256": "y", "clips": 1, "train_clips": 1, "val_clips": 1, "started_utc": "t", "device": {"gpu": "NVIDIA GeForce RTX 3090"}}
        ih = {"cache": "c", "cache_index_sha256": "x", "stats_sha256": "y", "actions_h5_sha256": "z", "utc": "t"}
        runs = [mk("g", ch, ih), mk("lr", dict(ch, lr=1.0), ih), mk("init", dict(ch, shared_tensors_sha256="other"), ih), mk("code", ch, dict(ih, m4_train_sha256="o"))]
        vr = [py([CODE / "m2_checks.py", "vseed2", "--run", d, "--ref", ref, "--out", TD / f"vs_{d.name}.json"], env).returncode for d in runs]
        ok &= vr == [0, 3, 3, 3]
        check("4 m2_checks: bcmd on B's log, trainer record; blist pass / name changed / third split; vseed2 pass / lr / init / code", bool(ok),
              f"blist {rcs} vseed2 {vr} {r.stderr[-200:]}")

        W = TD / "w"
        for sub_ in ("results/cloth_mid2", "results/cloth_mid4", "results/lc6_patch"):
            (W / sub_).mkdir(parents=True)
        for src, dst, sums_ in ((CODE, W / "results/cloth_mid2", ("SHA256SUMS_m2_train",)), (ROOT / "results/cloth_mid4", W / "results/cloth_mid4",
                                ("SHA256SUMS_m4_c_seed", "SHA256SUMS_m4_stage1")), (ROOT / "results/lc6_patch", W / "results/lc6_patch", ("SHA256SUMS_stage0", "SHA256SUMS_stage1"))):
            for s in sums_:
                shutil.copy2(src / s, dst / s)
                for line in (src / s).read_text().splitlines():
                    f = line.split(None, 1)[1].strip()
                    (dst / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / f, dst / f)
        (W / "thread0-clothsize/repro").mkdir(parents=True)
        (W / "thread0-clothsize/repro/env.sh").write_text("true\n")
        (W / "train_runs/cloth_mid4/PTC_s0").mkdir(parents=True)
        shutil.copy2(REF0 / "config.json", W / "train_runs/cloth_mid4/PTC_s0/config.json")
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        fake.write_text(FAKE.replace("__REAL__", str(REAL_PY)))
        fake.chmod(0o755)
        log = TD / "fake.jsonl"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "M2_", "FAKE_"))}
        base.update(DINO_WORK=str(W), M2_PY=str(fake), FAKE_LOG=str(log), FAKE_SPLIT4=str(SPLIT4), CUDA_VISIBLE_DEVICES="")
        shc = lambda **kw: subprocess.run(["bash", str(W / "results/cloth_mid2/run_m2_c.sh")], capture_output=True, text=True, env=dict(base, **kw), timeout=600)  # noqa: E731
        st = W / "runs/cloth_mid2/stage1"
        r1 = shc(FAKE_GPU="NVIDIA GeForce RTX 3090 Ti")
        ok = r1.returncode != 0 and "card" in (st / "STAGE1_FAILED").read_text() and not log.exists()
        (st / "STAGE1_FAILED").unlink()
        r2 = shc()
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        names = [(Path(c["argv"][1]).name, c["argv"][2]) for c in calls]
        ok &= r2.returncode == 0 and (st / "STAGE1_DONE").exists() and names == [("m2_prep.py", "all"), ("m4_train_v2.py", "bench"), ("m4_train_v2.py", "train"),
                                                                                 ("m2_checks.py", "vseed2")]
        b = calls[1]["argv"]
        ok &= b[b.index("--arm") + 1] == "C" and b[b.index("--kind") + 1] == "PT" and calls[2]["argv"][3:] == ["--seed", "0"]
        ok &= calls[2]["env"] == {"M4_DATA": str(W / "data_ssd/cloth_mid2"), "M4_ACTIONS": str(W / "data_ssd/cloth_mid2/mid2_actions.h5"),
                                  "M4_TRAIN_ROOT": str(W / "train_runs/cloth_mid2")}
        shutil.rmtree(W / "runs/cloth_mid2")
        shutil.rmtree(W / "train_runs/cloth_mid2")
        t0 = time.time()
        r3 = shc(FAKE_BAD="1")
        ok &= r3.returncode != 0 and "V-seed-C2" in (st / "STAGE1_FAILED").read_text() and time.time() - t0 < 50
        shutil.rmtree(W / "runs/cloth_mid2")
        shutil.rmtree(W / "train_runs/cloth_mid2")
        r4 = shc(FAKE_NONFINITE="1")
        ok &= r4.returncode == 2 and json.load(open(st / "status.json"))["diverged"] == ["PTC_s0"] and (W / "train_runs/cloth_mid2/PTC_s0_try1").exists()
        check("5 run_m2_c.sh: card, order, arm C, mid2 environment, V-seed-C2 stop, divergence", bool(ok), r1.stdout[-150:] + r2.stdout[-300:] + r3.stdout[-150:])

        shb = lambda **kw: subprocess.run(["bash", str(W / "results/cloth_mid2/run_m2_b.sh")], capture_output=True, text=True,   # noqa: E731
                                          env=dict(base, FAKE_CHECKS_REAL="1", M2_B_LOG=str(ROOT / "runs/lab/cloth_mid4_seeds03/train.log"),
                                                   M2_MID4_SPLIT=str(SPLIT4), M2_REPO=str(ROOT / "thread0-clothsize"), **kw), timeout=600)
        bt = W / "runs/cloth_mid2/b_train"
        log.unlink()
        r5 = shb(FAKE_GPU="NVIDIA GeForce RTX 3090 Ti")
        ok = r5.returncode != 0 and "card" in (bt / "BTRAIN_FAILED").read_text()
        (bt / "BTRAIN_FAILED").unlink()
        r6 = shb(FAKE_BADLIST="1")
        calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        trains = [c for c in calls if c["argv"][0].endswith("predictor_multi.py")]
        ok &= r6.returncode != 0 and "part 2" in (bt / "BTRAIN_FAILED").read_text() and len(trains) == 1 and trains[0]["argv"][-1] == "--list_only"
        shutil.rmtree(bt)
        log.unlink()
        r7 = shb()
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        trains = [c["argv"] for c in calls if c["argv"][0].endswith("predictor_multi.py")]
        cmdj = json.load(open(bt / "cmd.json"))
        ok &= r7.returncode == 0 and (bt / "BTRAIN_DONE").exists() and json.load(open(bt / "v_cmd_b2.json"))["passed"]
        ok &= len(trains) == 2 and trains[0] == cmdj["argv"][1:] + ["--list_only"] and trains[1] == cmdj["argv"][1:]
        ok &= cmdj["argv"][4] == str(bt / "out")
        check("6 run_m2_b.sh: card, list-only then training with cmd.json's argv, V-cmd-B2 part 2 stop, BTRAIN_DONE", bool(ok),
              r5.stdout[-150:] + r6.stdout[-200:] + r7.stdout[-300:] + r7.stderr[-300:])
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f"raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
