"""Test of the PushT planning training code (pp_common.py, pp_models.py, pp_stats.py, pp_train.py, pp_check_train.py, run_pp_train.sh; Coder 2026-12-06).
dino_wm env, CPU. Outputs go under a temporary folder (run_test_clean.py). No model result is printed: only flags, counts and differences.
  1. lists on the real lengths: 18,382 used trajectories, 250,480 PT-C clips, the D-eq windows; starts multiples of 5; every clip / window inside its trajectory
  2. Items: tokens = cache rows of raw s, s+5, ...; proprio and actions = the dataset's normalized values; PT-C step 12 action NaN, D-eq none NaN
  3. pp_stats on 30 trajectories = a direct float64 numpy computation; never overwritten
  4. models: PT-C interface (B, 1, 2 x 196 x 394) and Std.back(q) inverts Std.q on the tokens; same seed same weights, other seed other weights; D-eq mask = vit.py's
     3-frame block-causal mask; deq_loss = VWorldModel.forward's z_loss on the same tensors (a stub encoder that returns the tokens)
  5. pp_check_train vcache and deqloss on the CPU pass
  6. training both rows (CPU, workers 0): 4 steps straight = 2 steps + --resume to 4 (weights bit equal); config fields; never overwritten; NONFINITE path on a
     forced non-finite loss
  7. run_pp_train.sh: bash -n, steps, sums file names the code
  (cwd anywhere, source thread0-pusht-lh/repro/env.sh) CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- $DINO_WORK/envs/dino_wm/bin/python -I $DINO_WORK/results/pusht_planning_ptc/tests/test_pp_train.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PP = HERE.parent
sys.path.insert(0, str(PP))
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def run(args, env):
    r = subprocess.run([sys.executable, "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, timeout=3600)
    return r.returncode, r.stdout[-3000:], r.stderr[-3000:]


def main():
    td = Path(tempfile.mkdtemp())
    stats = td / "stats.npz"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", PP_STATS=str(stats))
    os.environ["PP_STATS"] = str(stats)
    import torch
    import pp_common as P
    torch.set_num_threads(8)

    tr, cache = P.Traj("train"), P.Cache("train")
    used = P.used_trajectories(tr.seq_len)
    clips, wins = P.ptc_clips(tr.seq_len, used), P.deq_windows(tr.seq_len, used)
    L = tr.seq_len
    ok = len(used) == 18382 and len(clips) == 250480 and (cache.seq_len == L).all()
    ok &= bool((clips[:, 1] % 5 == 0).all() and (clips[:, 1] + 60 <= L[clips[:, 0]] - 1).all())
    ok &= bool((wins[:, 1] % 5 == 0).all() and (wins[:, 1] + 20 <= L[wins[:, 0]]).all() and set(np.unique(wins[:, 0])) == set(used))
    want_w = sum((int(l) - 20) // 5 + 1 for l in L[used])
    check("1. lists: 18,382 trajectories, 250,480 clips, windows, starts and ends", bool(ok and len(wins) == want_w), f"{len(used)} {len(clips)} {len(wins)}")

    import pp_train as T
    ok = True
    for row in ("ptc", "deq"):
        ds = T.Items(row, "train", max_traj=40)
        for k in (0, len(ds) // 2, len(ds) - 1):
            b = ds[k]
            i, s = (int(x) for x in ds.items[k])
            raw = s + 5 * np.arange(ds.T)
            ok &= np.array_equal(b["tok"].numpy(), np.asarray(cache.tok[cache.start[i] + raw // 5]))
            ok &= np.array_equal(b["prop"].numpy(), tr.proprios[i, raw])
            na = ds.n_act
            ok &= np.array_equal(b["action"][:na].numpy(), np.stack([tr.actions[i, r:r + 5].reshape(-1) for r in raw[:na]]))
            ok &= bool(torch.isnan(b["action"][na:]).all()) and not bool(torch.isnan(b["action"][:na]).any())
            ok &= (na == 12) if row == "ptc" else (na == 4)
    check("2. Items: tokens, proprio, actions, NaN only at PT-C step 12", bool(ok))

    rc, o, e = run([PP / "pp_stats.py", "--out", stats, "--max_traj", "30"], env)
    ok = rc == 0
    if ok:
        z = np.load(stats)
        u = used[:30]
        rows = np.concatenate([np.arange(cache.start[i], cache.start[i] + cache.n_frames[i]) for i in u])
        x = np.asarray(cache.tok[rows], np.float64).reshape(-1, 384)
        ok &= np.allclose(z["token_mean"], x.mean(0), rtol=0, atol=1e-9) and np.allclose(z["token_std"], x.std(0), rtol=0, atol=1e-7)
        enc = P.fixed_proprio_encoder("cpu")
        pr = np.concatenate([tr.proprios[i, 0:int(L[i]):5] for i in u])
        with torch.no_grad():
            pe = enc(torch.from_numpy(pr)[:, None])[:, 0].numpy().astype(np.float64)
        ok &= np.allclose(z["prop_mean"], pe.mean(0), atol=1e-9) and np.allclose(z["prop_std"], pe.std(0), atol=1e-9) and int(z["frames"]) == len(rows)
        rc2, _, e2 = run([PP / "pp_stats.py", "--out", stats, "--max_traj", "30"], env)
        ok &= rc2 != 0 and "never overwritten" in e2
    check("3. pp_stats = direct computation; never overwritten", bool(ok), e[-300:] if rc else "")

    import pp_models as M
    import models.vit as V
    ok = True
    a, b, c = M.PTC(0), M.PTC(0), M.PTC(1)
    sa, sb, sc = (P.tensor_sha(m.state_dict()) for m in (a, b, c))
    ok &= sa == sb and sa != sc
    x = torch.randn(2, 1, 2 * 196 * P.QDIM)
    ok &= a.predictor(x, torch.randn(2, 1, 10), None).shape == x.shape
    std = T.Std("cpu")
    tok = torch.from_numpy(np.asarray(cache.tok[:6], np.float32)).reshape(2, 3, 196, 384)
    pe = torch.randn(2, 3, 10)
    q = std.q(tok, pe)
    v2, p2 = std.back(q)
    ok &= q.shape == (2, 3, 196, 394) and torch.allclose(v2, tok, atol=1e-4) and torch.allclose(p2, pe, atol=1e-5)
    d0, d0b = M.DEq(0), M.DEq(0)
    ok &= P.tensor_sha(d0.state_dict()) == P.tensor_sha(d0b.state_dict())
    masks = [m.bias for m in d0.modules() if isinstance(m, V.Attention)]
    ok &= len(masks) == 6 and all(torch.equal(m, V.generate_mask_matrix(196, 3)) for m in masks)
    d0.eval()
    prop_enc = P.fixed_proprio_encoder("cpu")
    vis, prop, act = torch.randn(2, 4, 196, 384), torch.randn(2, 4, 4), torch.randn(2, 4, 10)

    class Stub(torch.nn.Module):
        name, emb_dim, patch_size, latent_ndim = "stub", 384, 14, 2

        def forward(self, v):
            return v

    import hydra
    cfg = P.public_cfg()
    with torch.no_grad():
        mine = M.deq_loss(d0, prop_enc, vis, prop, act)[0].item()
        vwm = hydra.utils.instantiate(cfg.model, encoder=Stub(), proprio_encoder=prop_enc, action_encoder=d0.action_encoder, predictor=d0.predictor, decoder=None,
                                      proprio_dim=10, action_dim=10, concat_dim=1, num_action_repeat=1, num_proprio_repeat=1)
        vwm.eval()
        ref = vwm({"visual": vis, "proprio": prop}, act)[4]["z_loss"].item()
    ok &= abs(mine - ref) <= 1e-6 * abs(ref)
    check("4. models: PT-C interface, Std inverse, seeds, D-eq mask, deq_loss = VWorldModel z_loss", bool(ok), f"deq rel {abs(mine - ref) / abs(ref):.1e}")

    ok = True
    det = []
    for c_ in ("vcache", "deqloss"):
        rc, o, e = run([PP / "pp_check_train.py", c_, "--device", "cpu", "--out", td / f"{c_}.json"], env)
        ok &= rc == 0 and json.load(open(td / f"{c_}.json"))["passed"]
        det.append(o.strip().splitlines()[-1] if o.strip() else e[-200:])
    check("5. pp_check_train vcache, deqloss pass on the CPU", bool(ok), " | ".join(det))

    ok = True
    for row in ("ptc", "deq"):
        base = ["train", "--row", row, "--device", "cpu", "--workers", "0", "--batch", "2", "--max_traj", "20", "--log_every", "1", "--val_every", "0",
                "--val_batches", "1", "--steps", "4", "--ckpt_steps", "2,4"]
        r1 = run([PP / "pp_train.py"] + base + ["--out", td / f"{row}_a", "--save_every", "0"], env)
        r2 = run([PP / "pp_train.py"] + base + ["--out", td / f"{row}_b", "--save_every", "2"], env)
        import shutil
        shutil.rmtree(td / f"{row}_c", ignore_errors=True)
        (td / f"{row}_c").mkdir()
        # a stopped run: _c gets _b's config, log and last.pt (step 2), then --resume to 4
        wa = torch.load(td / f"{row}_a" / "weights_step4.pt", weights_only=True)
        wb = torch.load(td / f"{row}_b" / "weights_step4.pt", weights_only=True)
        same_ab = all(torch.equal(wa[k], wb[k]) for k in wa)
        last = torch.load(td / f"{row}_b" / "last.pt", weights_only=False)
        for f in ("config.json", "log.jsonl"):
            shutil.copy(td / f"{row}_b" / f, td / f"{row}_c" / f)
        torch.save(last, td / f"{row}_c" / "last.pt")
        r4 = run([PP / "pp_train.py"] + base + ["--out", td / f"{row}_c", "--save_every", "0", "--resume"], env)
        wc = torch.load(td / f"{row}_c" / "weights_step4.pt", weights_only=True)
        same_ac = all(torch.equal(wa[k], wc[k]) for k in wa)
        cfg_ = json.load(open(td / f"{row}_a" / "config.json"))
        ok &= r1[0] == 0 and r2[0] == 0 and r4[0] == 0 and same_ab and same_ac and int(last["step"]) == 2
        ok &= cfg_["row"] == row and cfg_["frames_per_item"] == (13 if row == "ptc" else 4) and cfg_["steps"] == 4
        r5 = run([PP / "pp_train.py"] + base + ["--out", td / f"{row}_a"], env)
        ok &= r5[0] != 0 and ("is done" in r5[2])
        det.append(f"{row}: straight=saved {same_ab}, resumed {same_ac}")
    lr = run(["-c", f"import sys; sys.path.insert(0, '{PP}'); import pp_train as T, torch; "
              "T.step_fn = (lambda f: (lambda *a, **k: f(*a, **k) * float('nan')))(T.step_fn); "
              f"sys.exit(T.main(['train', '--row', 'deq', '--device', 'cpu', '--workers', '0', '--batch', '2', '--max_traj', '5', '--steps', '3', '--log_every', '1', '--val_every', '0', '--out', '{td / 'nan'}']))"], env)
    ok &= lr[0] == 2 and (td / "nan" / "NONFINITE").exists()
    check("6. training both rows: straight = with saves = resumed (bit equal), config, never overwritten, NONFINITE exit 2", bool(ok), "; ".join(det[-2:]))

    sh = PP / "run_pp_train.sh"
    r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    sums = (PP / "SHA256SUMS_pp_train").read_text() if (PP / "SHA256SUMS_pp_train").exists() else ""
    txt = sh.read_text()
    ok = r.returncode == 0 and all(f in sums for f in ("pp_common.py", "pp_models.py", "pp_stats.py", "pp_train.py", "pp_check_train.py"))
    ok &= all(f in txt for f in ("pp_stats.py", "pp_check_train.py\" vcache", "pp_check_train.py\" deqloss", "pp_train.py\" bench", "pp_train.py\" train"))
    check("7. run_pp_train.sh: bash -n, steps, sums", bool(ok), r.stderr[-200:])
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
