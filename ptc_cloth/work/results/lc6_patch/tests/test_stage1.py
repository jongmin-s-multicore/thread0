"""Tests of the LC6-patch arms and runner (Coder 2026-11-30; Engineer A1-A5, A8, A10; design 13 (7), (8)). dino_wm env, CPU; made-up tokens (no result value).
  1. lehami_loss with the zero sigreg = the original call with SIGReg (lh_common.build_sigreg) at weight 0, on one token (PV) and on two tokens (13 (7)).
  2. the Hamiltonian step = LeHami's SeparableHamiltonianFlow with the token H: equal to a hand-written leapfrog (p_half, q', p') with the same K, V (one token and
     two tokens, bit for bit); dH/dq_i, dH/dp_i = central finite differences (float64, 1e-6); k has no cross-token term: d2K/dp_i dp_j = 0 for i != j (A2).
  3. the shared weights (action embedding, core) are equal across A, B, C of a seed (PT and PV) and differ between seeds; the arm parts differ (A3).
  4. Clips on a made-up cache: five starts per episode, tokens = the cache rows s + 5k, actions = the z-scored h5 rows s + 5t .. s + 5t + 4 in "(n f) d" order, the last
     step NaN; clips of 10 give 4 self-fed steps (tier 4).
  5. Standardize: PT per dimension, PV on the mean token (lc6p_common.mean_token) with the mean statistics.
  6. the batch order of a seed is the same for every arm (StepBatchSampler).
  7. a tiny train run (PV-A, 4 steps, checkpoints 2, 4), --resume continues, a finished run is not run again; bench writes the three speeds and the projection.
  8. design 14: clips of 10 start at raw 0-19; the cache-h5 action pairing (the cache's actions back to raw = the h5 raw actions); the NaN count of the loss steps is 0 and
     logged; the core with the mask buffer = thread0's ViTPredictor: bit for bit on the CPU, within 1e-5 x max(1, |out|) on a GPU with TF32 off (skipped without
     CUDA); the plan check (lc6p_check_plan.py) on the made-up cache. The leapfrog is compared in float32 bit for bit: the flow casts q, p, u to float32 itself.
  CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_stage1.py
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
os.environ["LC6P_CACHE"], os.environ["LC6P_STATS"] = str(TD / "cache"), str(TD / "stats.npz")
sys.path.insert(0, str(HERE.parent))
import torch  # noqa: E402

import lc6p_common as P  # noqa: E402
import lc6p_models as M  # noqa: E402
import lc6p_train as TR  # noqa: E402

C = TR.C
FAILS, N = [], [0]


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def run():
    torch.manual_seed(0)
    for n, kind in ((1, "PV"), (2, "PT2")):
        m = M.TokenModel(n, "A", 0)
        x, act = torch.randn(2, 13, n, 384), torch.randn(2, 13, 30)
        a = C.lehami_loss(m, TR.zero_sigreg, x, act, encode=lambda f: f)
        b = C.lehami_loss(m, C.build_sigreg(), x, act, encode=lambda f: f, sigreg_weight=0.0)
        check(f"lehami_loss with the zero sigreg = the original call at SIGReg weight 0 ({kind})", torch.equal(a["loss"], b["loss"]) and torch.equal(a["pos_loss"], b["pos_loss"]))
    for n in (1, 2):
        for arm in ("A", "B"):
            m = M.TokenModel(n, arm, 1)                  # the flow computes in float32 (it casts q, p, u), so the hand-written step is float32 too
            H = m.predictor.flow.H_net
            q, p, u = torch.randn(3, n * 384), torch.randn(3, n * 384), torch.randn(3, 10)
            q2, p2 = m.predictor.flow(q, p, u)
            qq = q.clone().requires_grad_(True)
            (g1,) = torch.autograd.grad(H.V(qq, u).sum(), qq)
            ph = (p - 0.5 * g1).requires_grad_(True)
            (gk,) = torch.autograd.grad(H.K(ph).sum(), ph)
            qn = (q + gk).requires_grad_(True)
            (g2,) = torch.autograd.grad(H.V(qn, u).sum(), qn)
            pn = ph - 0.5 * g2
            check(f"flow step = hand-written leapfrog (n {n}, arm {arm}, float32, bit for bit)", torch.equal(q2, qn) and torch.equal(p2, pn),
                  f"{float((q2 - qn).abs().max()):.1e}")
            m = m.double()                               # the finite differences in float64
            H = m.predictor.flow.H_net
            q, p, u = q.double(), p.double(), u.double()
            eps, i = 1e-6, 5
            e = torch.zeros_like(q)
            e[0, i] = eps
            fdq = (H(q + e, p, u) - H(q - e, p, u))[0] / (2 * eps)
            fdp = (H(q, p + e, u) - H(q, p - e, u))[0] / (2 * eps)
            qg, pg = q.clone().requires_grad_(True), p.clone().requires_grad_(True)
            gq, gp = torch.autograd.grad(H(qg, pg, u).sum(), [qg, pg])
            fd_ok = abs(float(fdq - gq[0, i])) < 1e-6 and abs(float(fdp - gp[0, i])) < 1e-6
            cross = True
            if n == 2:                                 # dk/dp_0 does not change when the other token's momentum changes (bit for bit), and the Hessian block is 0
                pa = p[:1].clone().requires_grad_(True)
                pb = p[:1].clone()
                pb[0, 384:] += 1.7
                pb.requires_grad_(True)
                (ga,) = torch.autograd.grad(H.K(pa).sum(), pa)
                (gb,) = torch.autograd.grad(H.K(pb).sum(), pb)
                cross = torch.equal(ga[0, :384], gb[0, :384])
                pg2 = p[:1].clone().requires_grad_(True)
                (gk2,) = torch.autograd.grad(H.K(pg2).sum(), pg2, create_graph=True)
                hrow = torch.autograd.grad(gk2[0, 3], pg2)[0][0]          # d2K / dp_0[3] dp_*
                cross = cross and bool(hrow[384:].abs().max() == 0)
            check(f"dH/dq, dH/dp = finite differences; no cross-token term in k (n {n}, arm {arm})", fd_ok and cross)
    for kind in ("PT", "PV"):
        ms = {a: M.build(kind, a, 7) for a in M.ARMS}
        s = {a: ms[a].shared_state() for a in M.ARMS}
        other = M.build(kind, "A", 8).shared_state()
        same = all(torch.equal(s["A"][k], s[b][k]) for b in "BC" for k in s["A"])
        differ_seed = any(not torch.equal(s["A"][k], other[k]) for k in s["A"])
        check(f"shared weights equal across A, B, C of a seed and differ between seeds ({kind})", same and differ_seed)
    # made-up cache: three training episodes (real names for the h5 actions)
    j = json.load(open(P.TRAIN_JSON))
    eps, off = [], 0
    import h5py
    h5i = P.train_h5_index()
    acts, aoffs = [], 0
    with h5py.File(P.TRAIN_H5, "r") as f:
        h5off = f["ep_offset"][:]
        allact = f["action"][:]
        amean, astd = np.nanmean(allact, 0), np.nanstd(allact, 0)            # the h5's own scale, as the real cache's index (an arbitrary larger std made the
        del allact                                                             # one-frame shift look smaller than 100 x the bound)
        for e in j["episodes"][:3]:
            hi = h5i[(e["split"], e["name"])]
            raw = f["action"][int(h5off[hi]): int(h5off[hi]) + 64]               # the cache's 64 actions of a 65-frame episode, DINO-WM-normalized
            acts.append((raw - amean) / astd)
            eps.append({"split": e["split"], "size": e["split"].split("_")[0], "name": e["name"], "offset": off, "n_obs": 65, "a_offset": aoffs, "n_act": 64})
            off += 65
            aoffs += 64
    (TD / "cache").mkdir(parents=True)
    json.dump({"sets": {"train": {"episodes": eps}}, "action_mean": amean.tolist(), "action_std": astd.tolist()}, open(TD / "cache" / "index.json", "w"))
    np.save(TD / "cache" / "train_actions.npy", np.concatenate(acts).astype(np.float32))
    rng = np.random.default_rng(0)
    tok = rng.normal(size=(off, 196, 384)).astype(np.float16)
    np.save(TD / "cache" / "train_tokens.npy", tok)
    import lc6p_stats as ST
    ST.main(["stats", "--chunk", "50"])
    ds = TR.Clips(13)
    it = ds[7]
    e, st = ds.clips[7]
    act_all, aoff, rec = TR.action_table()
    h5e = P.train_h5_index()[(eps[e]["split"], eps[e]["name"])]
    raw = act_all[int(aoff[h5e]) + st: int(aoff[h5e]) + st + 60]
    ok = (len(ds) == 15 and ds.clips[:5] == [(0, s) for s in range(5)] and torch.equal(it["tok"], torch.from_numpy(tok[eps[e]["offset"] + st + 5 * np.arange(13)]))
          and np.allclose(it["action"][:12].numpy(), raw.reshape(12, 30)) and torch.isnan(it["action"][12]).all()
          and np.allclose(it["action"][2, 6:12].numpy(), act_all[int(aoff[h5e]) + st + 11]))
    check("Clips: five starts per episode, tokens at s + 5k, actions (n f) d of the z-scored h5 rows, last step NaN", ok)
    d10 = TR.Clips(10)
    x10 = d10[0]
    check("Clips of 10 (tier 4, design 14): starts raw 0-19 (20 per episode), 10 frames, 9 action steps, lehami_loss unrolls 4", len(d10) == 60
          and d10.clips[:20] == [(0, s) for s in range(20)] and x10["tok"].shape[0] == 10 and not torch.isnan(x10["action"][8]).any()
          and torch.isnan(x10["action"][9]).all() and 10 - 1 - 2 - 3 == 4)
    pc = TR.check_action_pairing(ds)
    check("cache-h5 action pairing (Engineer's tolerance): within 1e-4 std per dimension, the one-frame shift >= 100 x that, every episode (made-up cache from the h5)",
          pc["passed"] and pc["rows"] == 3 * 64, f"rows {pc['rows']}, max/bound {max(np.array(pc['max_abs_per_dim']) / np.array(pc['bound_per_dim'])):.1e}, shifted/bound min {min(np.array(pc['shifted_min_over_episodes_per_dim']) / np.array(pc['bound_per_dim'])):.1f}")
    bad = np.load(TD / "cache" / "train_actions.npy")
    np.save(TD / "cache" / "train_actions.npy", np.roll(bad, 1, axis=0))
    check("a cache whose actions are shifted by one row fails the pairing", not TR.check_action_pairing(ds)["passed"])
    np.save(TD / "cache" / "train_actions.npy", bad)
    import lc6p_check_plan as CP
    pr = CP.main(["--batch", "2", "--clip", "13", "--first", "3", "--last", "2", "--steps", "20", "--out", str(TD / "plan.json")])
    pj = json.load(open(TD / "plan.json"))
    check("plan check: both seeds' first and last batches have finite actions in the loss steps, the cache tokens are finite, pairing passed",
          pr == 0 and pj["passed"] and all(p["batches_checked"] == 5 for p in pj["plans"]))
    nan_acc = torch.zeros((), dtype=torch.long)
    bt = {"tok": torch.stack([ds[i]["tok"] for i in range(4)]), "action": torch.stack([ds[i]["action"] for i in range(4)])}
    _, a_ = TR.prepare(bt, torch.device("cpu"), TR.Standardize("PT", torch.device("cpu")), nan_acc)
    bt["action"][0, 5, 0] = float("nan")
    TR.prepare(bt, torch.device("cpu"), TR.Standardize("PT", torch.device("cpu")), nan_acc)
    check("prepare: no NaN in the loss steps of real clips (count 0); a NaN put into step 5 is counted; NaN -> 0 in the output", int(nan_acc) == 1
          and not torch.isnan(a_).any())
    stt = P.load_stats()
    tk = torch.from_numpy(tok[:26]).reshape(2, 13, 196, 384)
    sp, sv = TR.Standardize("PT", torch.device("cpu")), TR.Standardize("PV", torch.device("cpu"))
    want_pt = (tk.float() - torch.as_tensor(stt["token_mean"], dtype=torch.float32)) / torch.as_tensor(stt["token_std"], dtype=torch.float32)
    want_pv = ((P.mean_token(tk) - torch.as_tensor(stt["mean_mean"], dtype=torch.float32)) / torch.as_tensor(stt["mean_std"], dtype=torch.float32))[..., None, :]
    check("Standardize: PT per dimension, PV on the mean token with the mean statistics", torch.equal(sp(tk), want_pt) and torch.equal(sv(tk), want_pv))
    tr, _ = C.split_clips(len(ds), 0)
    order = [list(b) for b in C.StepBatchSampler(tr, 2, 0, 0, 6)]
    again = [list(b) for b in C.StepBatchSampler(tr, 2, 0, 0, 6)]
    check("the batch order of a seed does not depend on the arm (one sampler per seed)", order == again and len(order) == 6)
    out = TD / "run"
    args = ["train", "--kind", "PV", "--arm", "A", "--seed", "0", "--batch", "2", "--clip", "13", "--steps", "4", "--ckpt_steps", "2,4", "--out", str(out),
            "--device", "cpu", "--workers", "0", "--log_every", "2", "--val_every", "0", "--val_batches", "1", "--save_every", "2"]
    TR.main(args[:-1] + ["2"])
    cfg = json.load(open(out / "config.json"))
    ok = (out / "weights_step2.pt").exists() and (out / "weights_step4.pt").exists() and (out / "TRAIN_DONE").exists() and cfg["self_fed"] == 7
    try:
        TR.main(args)
        again = False
    except SystemExit as e:
        again = "is done" in str(e)
    (out / "TRAIN_DONE").unlink()
    (out / "weights_step4.pt").unlink()
    w2 = torch.load(out / "weights_step2.pt", weights_only=False)
    TR.main(args + ["--resume"])
    check("train: checkpoints 2 and 4, TRAIN_DONE, config self-fed 7; a finished run is not run again; --resume from last.pt (step 2) finishes again",
          ok and again and (out / "TRAIN_DONE").exists() and (out / "weights_step4.pt").exists() and set(w2) == set(M.build("PV", "A", 0).state_dict()))
    lg = [json.loads(l) for l in open(out / "log.jsonl") if '"train"' in l]
    check("train log: action_nan_in_loss_steps 0 in every record; host memory and RssShmem in every record (A9); config records the action pairing",
          all(r["action_nan_in_loss_steps"] == 0 and r["mem_available_gib"] > 0 and "rss_shmem_gib" in r for r in lg)
          and json.load(open(out / "config.json"))["action_pairing"]["passed"])
    import models.vit as vit                       # Engineer: on the CPU (float32) the core with the mask buffer = thread0's ViTPredictor bit for bit, mask values bit equal
    mine = M.make_core(196).eval()
    orig = vit.generate_mask_matrix
    vit.generate_mask_matrix = lambda npatch, nwindow: M._CPUMask(orig(npatch, nwindow))
    try:
        ref = vit.ViTPredictor(num_patches=196, num_frames=1, dim=M.DIM, **M.CORE_KW).eval()     # thread0's module, its mask kept as its own attribute (CPU)
    finally:
        vit.generate_mask_matrix = orig
    ref.load_state_dict(mine.state_dict(), strict=True)
    xx = torch.randn(2, 196, M.DIM)
    with torch.no_grad():
        same = torch.equal(mine(xx), ref(xx))
    masks = all(torch.equal(a_.bias, b_.bias) for a_, b_ in zip([m for m in mine.modules() if isinstance(m, vit.Attention)], [m for m in ref.modules() if isinstance(m, vit.Attention)]))
    check("CPU float32: the core with the mask buffer = thread0 ViTPredictor bit for bit; the mask values bit equal", same and masks)
    if torch.cuda.is_available():                   # design 14, 6: the core with the mask buffer = thread0's ViTPredictor with the same weights (GPU)
        import models.vit as vit
        mine = M.make_core(196).cuda().eval()
        ref = vit.ViTPredictor(num_patches=196, num_frames=1, dim=M.DIM, **M.CORE_KW).cuda().eval()
        ref.load_state_dict(mine.state_dict(), strict=True)
        xx = torch.randn(2, 196, M.DIM, device="cuda")
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, False
        with torch.no_grad():
            o1, o2 = mine(xx), ref(xx)
            d = float((o1 - o2).abs().max())
        gm = all(torch.equal(a_.bias, b_.bias.to(a_.bias.device)) and a_.bias.is_cuda
                 for a_, b_ in zip([m for m in mine.modules() if isinstance(m, vit.Attention)], [m for m in ref.modules() if isinstance(m, vit.Attention)]))
        check("GPU (TF32 off): the core with the mask buffer = thread0 ViTPredictor within 1e-5 x max(1, max |output|); the mask buffer moved to the GPU, values bit equal",
              d <= 1e-5 * max(1.0, float(o2.abs().max())) and gm, f"max |diff| {d:.1e}")
    else:
        print("skip GPU: the core vs thread0 ViTPredictor needs CUDA (design 14, 6; run on a GPU)", flush=True)
    b = TR.bench(1, 13, 1, torch.device("cpu"), 0, kind="PV")
    check("bench: the three speeds, the projection, finite", all(k in b for k in ("real_step_s", "cached_step_s", "loader_batch_s", "projected_hours")) and b["finite"])


def main():
    try:
        run()
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
