"""FT5: evaluation of a PhyWorld arm (P0-P3) of the fixed context token design (design 9.1, 9.2; Engineer's criteria FT5; Coder 2026-11-27).

The measurement of thread0-phyworld/repro/phyworld/eval_parabola.py (sha256 62524680438ae155...): every video of parabola_eval.hdf5 (1,056), the frames decoded by
the measurement decoder (train_runs/outputs/phyworld_parabola_h3f1/decoder_measure/decoder.pt) and reduced to the red-mask statistics (common.ball_stats); the
output keys are eval_parabola.py's, so results/phyworld/make_report.py analyse() reads them (velocity, radius, groups, retention):
  real, recon   the 224 px frames and encoder -> decoder of the real frames
  rollout       frames 3..31 predicted from the real frame 2 and the token (the window is one frame)
  onestep       frame t predicted from the real frame t-1 and the token, t = 3..31
The token of a video is the context encoder's output on its frames 0, 1, 2 (zero actions and proprio), computed once (first pass) and used for every prediction
of that video; the no-token arms use their constant.
Added keys (design 9.1, 9.2):
  tok_eval (N, 64)                          the token of every video (the constant for the no-token arms)
  id_idx (176,), swapv_idx, swapr_idx       the ID-cell videos (radius and velocity both in the ID groups), indexed by the radius value i (11) and velocity value j (16);
                                            the partner of (r_i, v_j) for velocity is (r_i, v_(j+8) mod 16), for radius (r_(i+5) mod 11, v_j)
  stats_{onestep,rollout}_swapv, _swapr     (176, 32, 8): the ID-cell videos predicted with the partner's token instead of their own
  fast_idx, oorv_idx, stats_{onestep,rollout}_oorv    the fast videos with an ID radius, predicted with the token of the ID-cell video of velocity 4.0 (the
                                            largest ID velocity) and the nearest radius (out-of-range swap, narrative)
  pg (N, 2, 4, 10), pg_scales               perturbation gain: the visual tokens of the real frame 2 plus an isotropic Gaussian delta with ||delta|| = s ||z|| (s 0.02, 0.10),
                                            four draws per video (torch.Generator seeded with 7919 * video + 104729 * scale index + draw: the same deltas for every arm);
                                            A_K = ||z_pert(K) - z(K)|| / ||delta|| of the visual channels of the two rollouts, K = 1..10
  tok_train (n, 64), params_train (n, 2), train_idx   tokens of --train_tokens training videos (every k-th of the existing split's 29,000) for the token read-out
Batches: the swap and out-of-range predictions are computed with the same batch shapes as the own ones (the whole loader batch, the partner's token in the
rows that have one), so in a no-token arm they are the same numbers bit for bit.
usage: python eval_phyworld.py <run dir> <weights step<N>.pt> <out dir> [--tag step40000] [--train_tokens 2000] [--batch 8] [--device cuda] [--max_videos N]
Output <out>/eval_<tag>.npz and eval_<tag>.json (device record, code sha256, checkpoint sha256, decoder sha256, data sha256, seconds).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft_common as FC  # noqa: E402

FC.use_repo(FC.REPO_PHY)
import common as C  # noqa: E402
import eval_parabola as EP  # noqa: E402  (examples, groups, KINDS)
import ft_model as M  # noqa: E402

CTX, START, K_PG = (0, 1, 2), 2, 10
PG_SCALES = (0.02, 0.10)
PG_DRAWS = 4


def id_grid(params):
    """the ID-cell videos and their swap partners: (id_idx, swapv_idx, swapr_idx) in the order (radius value, velocity value)"""
    rc, vc = EP.groups(params)
    ids = np.flatnonzero((rc == "id") & (vc == "id"))
    r, v = params[ids, 0].round(4), params[ids, 1].round(4)
    rs, vs = np.unique(r), np.unique(v)
    pos = {(a, b): k for k, (a, b) in enumerate(zip(np.searchsorted(rs, r), np.searchsorted(vs, v)))}
    assert len(pos) == len(ids) == len(rs) * len(vs), f"the ID cell is not a full grid: {len(ids)} videos, {len(rs)} radii x {len(vs)} velocities"
    order = [pos[(i, j)] for i in range(len(rs)) for j in range(len(vs))]
    id_idx = ids[order]
    nr, nv = len(rs), len(vs)
    swapv = np.array([id_idx[i * nv + (j + nv // 2) % nv] for i in range(nr) for j in range(nv)])
    swapr = np.array([id_idx[((i + 5) % nr) * nv + j] for i in range(nr) for j in range(nv)])
    return id_idx, swapv, swapr, rs, vs


def oor_partners(params, id_idx):
    """fast videos with an ID radius -> the ID-cell video with the largest velocity and the nearest radius"""
    rc, vc = EP.groups(params)
    fast = np.flatnonzero((rc == "id") & (vc == "fast"))
    vmax = params[id_idx, 1].max()
    top = id_idx[np.isclose(params[id_idx, 1], vmax)]
    part = np.array([top[np.argmin(np.abs(params[top, 0] - params[f, 0]))] for f in fast], dtype=np.int64)
    return fast, part


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("weights"); ap.add_argument("out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--data", default=FC.PHY_EVAL_H5)
    ap.add_argument("--train_data", default=FC.PHY_TRAIN_H5)
    ap.add_argument("--decoder", default=FC.PHY_DECODER)
    ap.add_argument("--train_tokens", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_videos", type=int, default=0)
    ap.add_argument("--no_pg", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("FT_THREADS", "8")))
    import hydra
    from ft_model import sha256_of
    dev = torch.device(a.device)
    t0 = C.Timer()
    S = torch.load(a.weights, map_location="cpu", weights_only=False)
    cfg = C.make_cfg(num_hist=1)
    use_token = bool(S["weights"]["use_token"])
    torch.manual_seed(0)
    m = M.build(cfg.predictor, 1, use_token, dev)
    m.load_weights(S["weights"])
    m.eval()
    D = torch.load(a.decoder, map_location="cpu", weights_only=False)
    decoder = hydra.utils.instantiate(cfg.decoder, emb_dim=384).to(dev)
    decoder.load_state_dict(D["decoder"])
    decoder.eval()
    encoder = C.build_encoder(cfg, dev)
    frames = C.Frames(cfg, encoder.patch_size)
    tag = a.tag or f"step{S['step']}"
    os.makedirs(a.out, exist_ok=True)
    videos = C.PhyWorldVideos(a.data)
    n = a.max_videos or len(videos)
    P = videos.params[:n]
    T = C.N_FRAMES
    zeros = lambda b, t: torch.zeros(b, t, 1, device=dev)

    def decode(z):
        return torch.cat([decoder(z[s : s + 32, None])[0] for s in range(0, len(z), 32)])

    def tokens_of(vid_set, idx):
        """the token of each video of idx from its frames 0-2"""
        out = []
        for s in range(0, len(idx), 64):
            u8 = torch.from_numpy(np.stack([vid_set.video_u8(int(i), list(CTX)) for i in idx[s : s + 64]])).to(dev)
            tk = C.encode(encoder, frames, u8.flatten(0, 1)).view(u8.shape[0], len(CTX), -1, encoder.emb_dim)
            out.append(m.token(len(tk), tk, zeros(len(tk), len(CTX))) if use_token else m.token(len(tk)))
        return torch.cat(out) if out else torch.zeros(0, M.TOK, device=dev)

    # pass 1: the token of every video
    tok_eval = tokens_of(videos, np.arange(n))
    full = n == len(videos)
    if full:
        id_idx, swapv, swapr, rs, vs = id_grid(P)
        fast_idx, oorv = oor_partners(P, id_idx)
    else:  # a small test: the first videos and their neighbours as partners
        id_idx = np.arange(min(n, 4)); swapv = np.roll(id_idx, 1); swapr = np.roll(id_idx, 2)
        fast_idx, oorv = np.arange(min(n, 2)), np.roll(np.arange(min(n, 2)), 1)
    partner = {"swapv": dict(zip(id_idx.tolist(), swapv.tolist())), "swapr": dict(zip(id_idx.tolist(), swapr.tolist())), "oorv": dict(zip(fast_idx.tolist(), oorv.tolist()))}
    rows_of = {"swapv": {v: k for k, v in enumerate(id_idx.tolist())}, "swapr": {v: k for k, v in enumerate(id_idx.tolist())}, "oorv": {v: k for k, v in enumerate(fast_idx.tolist())}}

    kinds = EP.KINDS
    stats = {k: np.full((n, T, len(C.STATS)), np.nan, np.float32) for k in kinds}
    lat = {k: np.full((n, T), np.nan, np.float32) for k in ("rollout", "onestep", "copy")}
    extra = {f"{k}_{sw}": np.full((len(rows_of[sw]), T, len(C.STATS)), np.nan, np.float32) for sw in partner for k in ("onestep", "rollout")}
    ex = EP.examples(P) if full else list(range(min(n, 2)))
    ex_frames = {k: np.zeros((len(ex), T, cfg.img_size, cfg.img_size, 3), np.uint8) for k in kinds}
    pg = np.full((n, len(PG_SCALES), PG_DRAWS, K_PG), np.nan, np.float32)
    u8f = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def predict(tok_vis, tk):
        """rollout (b, T-3, 196, 384) from frame 2 and one-step (b, T-3, 196, 384) for frames 3..31 with the tokens tk (b, 64)"""
        b = len(tok_vis)
        roll = m.rollout(tok_vis[:, START], zeros(b, T - 1 - START), tk)[..., : M.VIS]
        zw = tok_vis[:, START : T - 1].flatten(0, 1)
        tkw = tk.repeat_interleave(T - 1 - START, 0)
        one = torch.cat([m.one_step(zw[s : s + 64], torch.zeros(len(zw[s : s + 64]), 1, device=dev), tkw[s : s + 64]) for s in range(0, len(zw), 64)])
        return roll, one.view(b, T - 1 - START, *tok_vis.shape[2:])

    done = 0
    for raw in C.video_loader(videos, range(n), a.workers, batch=a.batch):
        b = raw.shape[0]
        sl = slice(done, done + b)
        x = frames(raw.to(dev).flatten(0, 1))
        tok = torch.cat([encoder(frames.enc(x[s : s + 256])) for s in range(0, len(x), 256)]).view(b, T, -1, encoder.emb_dim)
        tk = tok_eval[sl]
        roll, one = predict(tok, tk)
        tgt = tok[:, START + 1 :]
        lat["rollout"][sl, START + 1 :] = F.mse_loss(roll, tgt, reduction="none").mean((2, 3)).cpu().numpy()
        lat["onestep"][sl, START + 1 :] = F.mse_loss(one, tgt, reduction="none").mean((2, 3)).cpu().numpy()
        lat["copy"][sl, START + 1 :] = F.mse_loss(tok[:, START:-1], tgt, reduction="none").mean((2, 3)).cpu().numpy()
        imgs = {"real": x.view(b, T, *x.shape[1:]), "recon": decode(tok.flatten(0, 1)).view(b, T, *x.shape[1:]),
                "rollout": decode(roll.flatten(0, 1)).view(b, T - 1 - START, *x.shape[1:]), "onestep": decode(one.flatten(0, 1)).view(b, T - 1 - START, *x.shape[1:])}
        for k, im in imgs.items():
            s0 = 0 if k in ("real", "recon") else START + 1
            stats[k][sl, s0:] = C.ball_stats(im.flatten(0, 1)).view(b, -1, len(C.STATS)).cpu().numpy()
            for j, e in enumerate(ex):
                if done <= e < done + b:
                    ex_frames[k][j, s0:] = u8f(im[e - done])
        vids = list(range(done, done + b))
        for sw, pmap in partner.items():
            rows = [i for i, v in enumerate(vids) if v in pmap]
            if not rows:
                continue
            tk2 = tk.clone()
            for i in rows:
                tk2[i] = tok_eval[pmap[vids[i]]]
            r2, o2 = predict(tok, tk2)   # the same batch shapes as the own prediction
            sel = torch.tensor(rows, device=dev)
            for k, z in (("rollout", r2[sel]), ("onestep", o2[sel])):
                st = C.ball_stats(decode(z.flatten(0, 1))).view(len(rows), -1, len(C.STATS)).cpu().numpy()
                for jj, i in enumerate(rows):
                    extra[f"{k}_{sw}"][rows_of[sw][vids[i]], START + 1 :] = st[jj]
        if not a.no_pg:
            z0 = tok[:, START]
            base = m.rollout(z0, zeros(b, K_PG), tk)[..., : M.VIS]
            for si, sc in enumerate(PG_SCALES):
                for d in range(PG_DRAWS):
                    dl = torch.stack([torch.randn(z0.shape[1:], generator=torch.Generator().manual_seed(7919 * v + 104729 * si + d)) for v in vids]).to(dev)
                    dl = dl * (sc * z0.flatten(1).norm(dim=1) / dl.flatten(1).norm(dim=1))[:, None, None]
                    pr = m.rollout(z0 + dl, zeros(b, K_PG), tk)[..., : M.VIS]
                    pg[sl, si, d] = ((pr - base).flatten(2).norm(dim=2) / dl.flatten(1).norm(dim=1)[:, None]).cpu().numpy()
        done += b
        if done % (a.batch * 10) == 0 or done == n:
            print(f"  {done}/{n} videos {t0():.0f}s", flush=True)

    # token read-out: tokens of training videos (every k-th of the existing split)
    tr_videos = C.PhyWorldVideos(a.train_data) if a.train_tokens else None
    if a.train_tokens:
        tr_idx, _ = C.split_videos(len(tr_videos), 1000, 0)
        tr_sel = tr_idx[np.linspace(0, len(tr_idx) - 1, a.train_tokens).round().astype(int)]
        tok_train = tokens_of(tr_videos, tr_sel).cpu().numpy()
        params_train = tr_videos.params[tr_sel]
    else:
        tr_sel, tok_train, params_train = np.zeros(0, int), np.zeros((0, M.TOK), np.float32), np.zeros((0, 2))
    out = dict(params=P, positions=videos.positions[:n], example_idx=np.array(ex), **{f"stats_{k}": v for k, v in stats.items()}, **{f"lat_{k}": v for k, v in lat.items()},
               **{f"frames_{k}": v for k, v in ex_frames.items()}, **{f"stats_{k}": v for k, v in extra.items()},
               tok_eval=tok_eval.cpu().numpy(), id_idx=id_idx, swapv_idx=swapv, swapr_idx=swapr, fast_idx=fast_idx, oorv_idx=oorv,
               pg=pg, pg_scales=np.array(PG_SCALES), tok_train=tok_train, params_train=params_train, train_idx=tr_sel)
    tmp = os.path.join(a.out, f"eval_{tag}.tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, os.path.join(a.out, f"eval_{tag}.npz"))
    here = os.path.dirname(os.path.abspath(__file__))
    meta = {"run": os.path.abspath(a.run), "weights": os.path.abspath(a.weights), "weights_sha256": sha256_of(a.weights), "step": S["step"], "arm": S["arm"], "seed": S["seed"],
            "use_token": use_token, "decoder": os.path.abspath(a.decoder), "decoder_sha256": sha256_of(a.decoder), "data": os.path.abspath(a.data), "data_sha256": sha256_of(a.data),
            "videos": n, "train_tokens": int(a.train_tokens), "seconds": round(t0()), "device_record": FC.device_record(dev),
            "code_sha256": {**M.code_record(FC.REPO_PHY), "eval_phyworld.py": sha256_of(os.path.join(here, "eval_phyworld.py")), "ft_common.py": sha256_of(os.path.join(here, "ft_common.py")),
                            "repro/phyworld/common.py": sha256_of(os.path.join(FC.REPO_PHY, "repro", "phyworld", "common.py")),
                            "repro/phyworld/eval_parabola.py": sha256_of(os.path.join(FC.REPO_PHY, "repro", "phyworld", "eval_parabola.py"))}}
    FC.write_json_atomic(meta, os.path.join(a.out, f"eval_{tag}.json"))
    print("done", json.dumps({k: v for k, v in meta.items() if k != "code_sha256"}), flush=True)


if __name__ == "__main__":
    main()
