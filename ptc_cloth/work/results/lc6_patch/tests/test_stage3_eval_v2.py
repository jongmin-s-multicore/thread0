"""Tests of lc6p_eval.py, v2 (Coder 2026-12-03; v1 tests/test_stage3_eval.py is frozen). The only change: in item 4 the recomputation's tokens are made with
np.ascontiguousarray as lc6p_eval.main does (v1 used numpy fancy indexing alone, which gives a frame-first memory layout; on the Colab L4 VM CPU (2026-12-03) the
recomputation then differed by about 1e-7), plus one check that the recomputation's tok and Z are contiguous. Bit equality is kept, no tolerance.
v1 (Coder 2026-11-30): dino_wm env, CPU; made-up tokens, statistics, decoders and weights (no result value is printed or kept).
  1. the checkpoint labels: steps 53,014 .. 61,170 -> e26 .. e30 (lc_analyze's KS)
  2. fs_actions on all9_train.h5 episodes = the training clips' actions (lc6p_train.action_table rows joined "(n f) d"), bit for bit, steps 0-11
  3. run_batch = a hand loop with the training's anchor (lh_common.sg_momentum's p_anchor, q = frame 3) and model.predictor, bit for bit (rollout and one step), PT-B
     on two tokens' worth of made-up latents and PV-A
  4. the whole script on a made-up Stage 0 (17 sets, 2 episodes, random decoders) for PT-A and PV-B: every key, shape, NaN at steps 0-3 / finite at 4-12; z1 and the
     mean tokens of nine/ind equal a recomputation from run_batch (the same batch of two); px counts are >= 0; the video tokens of row 0 start with the real tokens;
     meta checks; an existing output is not overwritten
  5. run_stage3.sh eval 0 (PT arms marked diverged, so only the PV arms run on the CPU): e26 .. e30, the skips, EVAL_DONE, nothing again on a restart; report
     without both EVAL_DONE files stops
  (cwd thread0-clothsize, source repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/lc6_patch/tests/test_stage3_eval_v2.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[2])
TD = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR") or str(ROOT / "runs")))
for k, d in (("LC6P_EVTOK", "evtok"), ("LC6P_DEC", "dec"), ("LC6P_RUNS", "runs"), ("LC6P_CACHE", "cache")):
    os.environ[k] = str(TD / d)
os.environ["LC6P_STATS"] = str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import lc6p_eval as EV  # noqa: E402

TR, P, M, C, torch = EV.TR, EV.P, EV.M, EV.C, EV.torch
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def made_up_stage0(n_eps=2):
    rng = np.random.default_rng(1)
    np.savez(TD / "stats.npz", token_mean=rng.normal(size=384) * 0.1, token_std=1 + rng.random(384), mean_mean=rng.normal(size=384) * 0.1,
             mean_std=0.2 + rng.random(384), frames=np.array(1))
    counts = np.load(P.COUNTS, allow_pickle=False)
    (TD / "evtok").mkdir()
    idx = {"sets": {}}
    for key in P.L.SETS:
        names = [str(x) for x in counts[f"names/{key}"]]
        f = f"{key.replace('/', '__')}_tokens.npy"
        np.save(TD / "evtok" / f, rng.normal(size=(n_eps, P.T_RAW, P.N_PATCH, P.VIS)).astype(np.float16))
        idx["sets"][key] = {"file": f, "names": names, "numbers": [int(P.L.ep_number(x)) for x in names]}
    json.dump(idx, open(TD / "evtok" / "index.json", "w"))
    P.dino_env()
    import lc6p_decoder as D
    for p in (0, 1):
        dec, _ = D.build_decoder("cpu")
        torch.manual_seed(10 + p)
        for prm in dec.parameters():
            prm.data.normal_(0, 0.02)
        (TD / "dec" / f"D{p}").mkdir(parents=True)
        torch.save({"state": dec.state_dict()}, TD / "dec" / f"D{p}" / "decoder.pt")


def made_up_run(kind, arm, seed):
    run = TD / "train" / f"{kind}{arm}_s{seed}"
    run.mkdir(parents=True)
    _, _, rec = TR.action_table()
    json.dump({"kind": kind, "arm": arm, "seed": seed, "action": rec}, open(run / "config.json", "w"))
    m = M.build(kind, arm, seed)
    with torch.no_grad():
        for prm in m.parameters():
            prm.add_(0.01 * torch.randn_like(prm))
    torch.save(m.state_dict(), run / "weights_step61170.pt")
    return run, m


def hand_rollout(model, Z, A, steps=9):
    Zp = torch.cat([Z[:, :4], torch.zeros(Z.shape[0], 9, Z.shape[-1])], 1)       # 13 frames: sg_momentum's anchor reads frames 0-3 only
    p_ref, p = C.sg_momentum(Zp)
    q = Z[:, 3].float()
    d = Z.shape[-1]
    out = []
    for j in range(steps):
        o = model.predictor(torch.cat([q, p], -1).unsqueeze(1), A[:, 3 + j: 4 + j], None)[:, 0]
        q, p = o[:, :d], o[:, d:]
        out.append(q)
    return torch.stack(out, 1)


def run():
    check("labels: steps 53,014 .. 61,170 -> e26 .. e30", [EV.label_of({"kind": "PT", "arm": "A", "seed": 0}, s) for s in TR.CKPTS] == [f"PTA_s0_e{k}" for k in range(26, 31)])
    import h5py
    act, off, rec = TR.action_table()
    with h5py.File(P.TRAIN_H5, "r") as f:
        raw = np.stack([f["action"][int(off[e]): int(off[e]) + 65] for e in (0, 7, 100)])
    u = EV.fs_actions(raw, torch.tensor(rec["mean"]), torch.tensor(rec["std"]))
    want = np.stack([act[int(off[e]): int(off[e]) + 60].reshape(12, 30) for e in (0, 7, 100)])
    check("fs_actions = the training clips' actions (action_table rows, '(n f) d'), bit for bit, steps 0-11", np.array_equal(u[:, :12].numpy(), want))
    torch.manual_seed(3)
    for kind, arm, n in (("PT", "B", 2), ("PV", "A", 1)):
        m = M.TokenModel(n, arm, 5).eval()
        Z = torch.randn(3, 13, n * 384)
        A = m.action_encoder(torch.randn(3, 13, 30))
        with torch.no_grad():
            roll, one = EV.run_batch(m, Z, A)
            hr = hand_rollout(m, Z, A)
            ho = torch.stack([hand_rollout(m, Z[:, k - 4:], A[:, k - 4:], 1)[:, 0] for k in range(4, 13)], 1)
        check(f"run_batch = a hand loop with the training's anchor (sg_momentum p_anchor, q frame 3), rollout and one step bit for bit ({kind}-{arm}, {n} token)",
              torch.equal(roll, hr) and torch.equal(one, ho))
    made_up_stage0()
    for kind, arm in (("PT", "A"), ("PV", "B")):
        run_dir, m = made_up_run(kind, arm, 0)
        out = TD / f"{kind}{arm}.npz"
        rc = EV.main(["--run", str(run_dir), "--step", "61170", "--out", str(out), "--device", "cpu", "--workers", "0", "--bs", "2", "--max_eps", "2"])
        E = dict(np.load(out, allow_pickle=False))
        meta = json.loads(str(E["meta"]))
        keys = ["z1", "z1/copy", "roll_mean", "one_mean"] + (["px/roll", "px/one"] if kind == "PT" else [])
        ok = rc == 0 and all(f"{q}/{k}" in E for q in keys for k in P.L.SETS)
        for k in P.L.SETS:
            ok &= E[f"z1/{k}"].shape == (2, 13) and np.isnan(E[f"z1/{k}"][:, :4]).all() and np.isfinite(E[f"z1/{k}"][:, 4:]).all()
            ok &= np.isnan(E[f"z1/copy/{k}"][:, 0]).all() and np.isfinite(E[f"z1/copy/{k}"][:, 1:]).all()
            ok &= E[f"roll_mean/{k}"].shape == (2, 13, 384) and np.isfinite(E[f"roll_mean/{k}"]).all() and np.isfinite(E[f"one_mean/{k}"][:, 4:]).all()
            if kind == "PT":
                ok &= all(np.isnan(E[f"px/{q}/{k}"][:, :4]).all() and np.isfinite(E[f"px/{q}/{k}"][:, 4:]).all() and (E[f"px/{q}/{k}"][:, 4:] >= 0).all() for q in ("roll", "one"))
        check(f"eval {kind}-{arm} on a made-up Stage 0: every key and shape; NaN at steps 0-3, finite at 4-12; px >= 0", bool(ok), f"rc {rc}")
        # recompute episode 0 of nine/ind
        key = "nine/ind"
        ev = json.load(open(TD / "evtok" / "index.json"))
        tok = torch.from_numpy(np.ascontiguousarray(np.load(TD / "evtok" / ev["sets"][key]["file"])[:2][:, P.L.RAW5]))     # the same batch of two as the run (--bs 2), the eval's layout (v2)
        st = TR.Standardize(kind, torch.device("cpu"))
        x = st(tok)
        Z = x.reshape(2, 13, -1)
        check(f"eval {kind}-{arm}: the recomputation's tok and Z are contiguous, as the eval's (v2)", bool(tok.is_contiguous() and Z.is_contiguous()))
        with h5py.File(P.EVAL_H5, "r") as f:
            ra = f[key]["action"][:130].reshape(2, 65, -1)
        mm = M.build(kind, arm, None)
        mm.load_state_dict(torch.load(run_dir / "weights_step61170.pt", weights_only=True))
        mm.eval()
        A = mm.action_encoder(EV.fs_actions(ra, torch.tensor(rec["mean"]), torch.tensor(rec["std"])))
        roll, one = EV.run_batch(mm, Z, A)
        z1 = ((one - Z[:, 4:]) ** 2).mean(-1).numpy()
        nt = 196 if kind == "PT" else 1
        rmean = (roll.reshape(2, 9, nt, 384) * st.sd + st.mu).mean(2).numpy()
        parts = [np.array_equal(E[f"z1/{key}"][:, 4:], z1.astype(np.float64)), np.array_equal(E[f"roll_mean/{key}"][:, 4:], rmean),
                 np.array_equal(E[f"roll_mean/{key}"][:, :4], P.mean_token(tok[:, :4]).numpy())]
        same = all(parts)
        check(f"eval {kind}-{arm}: z1 and the rollout mean tokens of nine/ind = a recomputation (same batch); steps 0-3 = the real mean tokens", bool(same), f"{parts}")
        if kind == "PT":
            v = E["video_tokens/nine/ind/0"]
            check("video tokens of row 0: (13, 196, 384) float16, steps 0-3 = the real tokens", v.shape == (13, 196, 384) and v.dtype == np.float16
                  and np.array_equal(v[:4], tok[0, :4].numpy()))
        check(f"meta ({kind}-{arm}): label, the action statistics equal the config, the names equal in all 17 sets",
              meta["label"] == f"{kind}{arm}_s0_e30" and meta["action_stats_equal_config"] and all(meta["names_equal"].values()) and len(meta["names_equal"]) == 17)
    try:
        EV.main(["--run", str(TD / "train" / "PTA_s0"), "--step", "61170", "--out", str(TD / "PTA.npz"), "--device", "cpu", "--max_eps", "2"])
        again = False
    except SystemExit as e:
        again = "never overwritten" in str(e)
    check("an existing output is not overwritten", again)
    shell_check()
    import models.vit as vit
    check("the DINO-WM models package is thread0-clothsize's after importing lc_eval", "thread0-clothsize" in vit.__file__, vit.__file__)


def shell_check():
    """run_stage3.sh eval 0 with the PT arms marked diverged (so only the cheap PV arms run): five files per PV arm named e26 .. e30, the PT arms skipped,
    EVAL_DONE_seed0; started again, nothing is evaluated again"""
    import subprocess
    runs, trr = TD / "runs", TD / "train"
    (runs / "stage1").mkdir(parents=True, exist_ok=True)
    (runs / "stage1" / "ARMS_DONE_seed0").write_text("x\n")
    json.dump({"diverged": [{"arm": a, "kind": "PT", "seed": 0, "step": 1, "first_run_step": 1} for a in ("PT-A", "PT-B", "PT-C")], "first_run_stopped": []},
              open(runs / "stage1" / "run_status_seed0.json", "w"))
    for arm in ("A", "B", "C"):
        d = trr / f"PV{arm}_s0"
        if not d.exists():
            made_up_run("PV", arm, 0)
        for st in TR.CKPTS:
            if not (d / f"weights_step{st}.pt").exists():
                shutil.copy(d / "weights_step61170.pt", d / f"weights_step{st}.pt")
    env = dict(os.environ, LC6P_RUNS=str(runs), LC6P_TRAIN_RUNS=str(trr), LC6P_EVAL_ARGS="--device cpu --max_eps 2", LC6P_WORKERS="0", CUDA_VISIBLE_DEVICES="",
               LP_ROOT=str(ROOT))
    sh = str(HERE.parent / "run_stage3.sh")
    r = subprocess.run(["bash", sh, "eval", "0"], env=env, capture_output=True, text=True, timeout=3600)
    files = sorted(p.name for p in (runs / "eval").glob("*.npz"))
    want = sorted(f"PV{a}_s0_e{k}.npz" for a in "ABC" for k in range(26, 31))
    skipped = all(f"skip PT-{a} seed 0" in r.stdout for a in "ABC")
    check("run_stage3.sh eval 0: the PV arms' five checkpoints as e26 .. e30, the diverged PT arms skipped, EVAL_DONE_seed0", r.returncode == 0 and files == want
          and skipped and (runs / "stage3" / "EVAL_DONE_seed0").exists(), f"rc {r.returncode}, {len(files)} files" + ("" if r.returncode == 0 else r.stdout[-800:] + r.stderr[-800:]))
    before = {p.name: p.stat().st_mtime_ns for p in (runs / "eval").glob("*.npz")}
    r2 = subprocess.run(["bash", sh, "eval", "0"], env=env, capture_output=True, text=True, timeout=600)
    check("run_stage3.sh started again: nothing evaluated again", r2.returncode == 0 and before == {p.name: p.stat().st_mtime_ns for p in (runs / "eval").glob("*.npz")})
    r3 = subprocess.run(["bash", sh, "report"], env=env, capture_output=True, text=True, timeout=600)
    check("run_stage3.sh report without both EVAL_DONE files: exit 2, no report", r3.returncode == 2 and not (runs / "stage3" / "REPORT_DONE").exists())


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
