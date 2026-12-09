"""PushT planning with history: MPC-CEM on the goal files of pp_targets.py (design 5, 6, 8, 15.3, 16; Coder 2026-12-06). dino_wm env, GPU.

The loop is plan.py's (planning/mpc.py MPCPlanner + planning/cem.py CEMPlanner + planning/evaluator.py PlanEvaluator, plan_pusht.yaml settings) written again here
so that a model can get several real frames (plan.py, cem.py and mpc.py are not changed; design 15.3). In the same order as there:
  utils.seed(99) right before planning (design 15.3; the V-pub reference wraps plan.py the same way, pp_vpub.py)
  MPC iteration: CEM (below) from the current observation; the first n_taken = horizon actions are taken; episodes already solved get the raw action 0 (mpc.py
    _apply_success_mask); the remaining actions (none when n_taken = horizon) start the next CEM; all actions so far are replayed in the env from the start state
    (evaluator.eval_actions with action_len); successes add to is_success, action_len of the new ones = (iteration + 1) x n_taken; the last env frame becomes the
    current observation and the last env state the evaluator's start for the CEM checks.
  CEM: mu = previous remainder padded with zeros, sigma = var_scale (1); 30 opt steps; per opt step and per episode still unsolved (DINO_WM_SKIP_SOLVED's active
    mask): torch.randn(300, horizon, 10) on the CPU moved to the device, x sigma + mu, sample 0 = mu; the model's rollout; objective_fn (last step, visual MSE +
    alpha 1 x proprio MSE); mu, sigma = mean, std of the 30 best. After every opt step (eval_every 1) mu is replayed in the env from the current state; the CEM stops
    when every unsolved episode succeeds there.
  success: env.eval_state (agent and block within 20 px, angle within 20 degrees) as plan.py (design 16.2: once successful, an episode stays successful and is
    skipped). End state: the state at the success step, or the last state.
Rows (design 3, 5.1):
  deq   D-eq with its training history: 3 real frames (current - 10, - 5, 0 env steps) and the 2 actions between them in front of the planned ones
  ptc   PT-C: 4 real frames (current - 15, - 10, - 5, 0), anchor = frame 3; its prediction turned back to token values (visual) and the mean of the 196 tokens'
        proprio channels (design 15.4 a)
  deq1  D-eq with one frame (the published way, design 6.5 control)
  pub   the public checkpoint with one frame (V-pub; --exact uses cem.py's own call wm.rollout on the observation repeated 300 times; otherwise the history rows'
        path: the frames encoded once per CEM call and the predictor run from the embeddings, numerically not bit equal to plan.py's)
  History frames before the episode start come from the goal file (validation states rendered by the env, dataset proprio and actions); later frames are the env
  frames of the executed actions. Every row encodes observations with the public model's DINOv2 and fixed proprio encoder (V-obj).
Outputs (never overwritten): <out>/plan.npz (per episode: success, action_len, end_state, block_ok, block_px_err, block_angle_err_deg, agent_px_err, actions
  normalized (n, T, 10), iteration success counts) and <out>/plan.json (config, counts, V-hist log of episode 0, V-obj, timings, device, sha256 of the inputs).
usage (cwd anywhere): python results/pusht_planning_ptc/pp_plan.py --row ptc --targets runs/pusht_planning_ptc/targets/targets_A.pkl --max_iter 10
         --out runs/pusht_planning_ptc/plan/A_ptc [--run train_runs/pusht_planning_ptc/PTC_s0] [--n N (tests)] [--opt_steps K (tests)] [--exact (pub only)]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402


def repo_modules():
    """thread0-pusht-lh's utils, env, plan, preprocessor imported first: lh_common (imported by pp_train) puts le-wm-phyworld, which also has a utils.py, in
    front of sys.path; once these modules are loaded the later imports find them in sys.modules"""
    if sys.path[0] != str(P.REPO):
        sys.path.insert(0, str(P.REPO))
    import utils
    if Path(utils.__file__).resolve().parent != P.REPO.resolve():
        raise SystemExit(f"utils is {utils.__file__}, not thread0-pusht-lh's: import pp_plan before lh_common")
    import env.venv  # noqa: F401
    import plan  # noqa: F401
    import preprocessor  # noqa: F401


repo_modules()

NUM_SAMPLES, TOPK, OPT_STEPS, VAR_SCALE, ALPHA = 300, 30, 30, 1.0, 1.0
HIST = {"deq": 3, "ptc": 4, "deq1": 1, "pub": 1}
STEP_OF = {"ptc": P.PTC_STEPS, "deq": P.DEQ_STEPS, "deq1": P.DEQ_STEPS}


class Models:
    """the encoder shared by every row and the row's rollout from encoded history"""

    def __init__(self, row, run, dev):
        import hydra
        import torch
        from plan import load_model
        self.row, self.dev = row, dev
        cfg = P.public_cfg()
        self.pub = load_model(P.PUB / "checkpoints" / "model_latest.pth", cfg, cfg.num_action_repeat, dev)
        self.pub.eval()
        self.wm = self.pub
        self.weights = None
        if row in ("deq", "deq1"):
            import pp_models as M
            deq = M.DEq(None)
            self.weights = Path(run) / f"weights_step{STEP_OF[row]}.pt"
            deq.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True), strict=True)
            deq = deq.to(dev)
            self.wm = hydra.utils.instantiate(cfg.model, encoder=self.pub.encoder, proprio_encoder=self.pub.proprio_encoder, action_encoder=deq.action_encoder,
                                              predictor=deq.predictor, decoder=None, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
                                              concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat,
                                              num_proprio_repeat=cfg.num_proprio_repeat).to(dev)
            self.wm.eval()
        if row == "ptc":
            import pp_models as M
            import pp_train as T
            sys.path.insert(0, str(P.ROOT / "results" / "lehami_cloth"))
            import lc_eval as LE
            self.LE = LE
            self.ptc = M.PTC(None)
            self.weights = Path(run) / f"weights_step{STEP_OF[row]}.pt"
            self.ptc.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True), strict=True)
            self.ptc = self.ptc.to(dev).eval()
            self.std = T.Std(dev)
        self.chunk = int(os.environ.get("DINO_WM_ROLLOUT_CHUNK", "0")) or NUM_SAMPLES

    def encode(self, trans_obs):
        """the public encode_obs (DINOv2 + fixed proprio encoder): {visual (b, t, 196, 384), proprio (b, t, 10)}"""
        return self.pub.encode_obs(trans_obs)

    def rollout_from(self, z_hist, act_hist, act):
        """z_hist {visual (1, T, P, D), proprio (1, T, 10)} of one episode, act_hist (1, T-1, 10) normalized actions between the history frames (or None),
        act (S, H, 10) planned actions -> {visual (S, H', ...), proprio (S, H', 10)} predicted (the objective reads the last step)"""
        import torch
        outs = []
        for i in range(0, act.shape[0], self.chunk):
            a = act[i: i + self.chunk]
            s = a.shape[0]
            if self.row == "ptc":
                q = self.std.q(z_hist["visual"], z_hist["proprio"])                        # (1, 4, 196, 394)
                Z = q.reshape(1, q.shape[1], -1).expand(s, -1, -1)
                A = self.ptc.action_encoder(a)                                             # (s, H, 10)
                A = torch.cat([torch.zeros(s, q.shape[1] - 1, A.shape[-1], device=A.device, dtype=A.dtype), A], 1)
                pred = self.LE.forward("lehami", self.ptc, Z, A, q.shape[1] - 1, a.shape[1])  # (s, H, 196 x 394)
                vis, pe = self.std.back(pred.reshape(s, a.shape[1], P.N_PATCH, P.QDIM))
                outs.append({"visual": vis, "proprio": pe})
                continue
            wm = self.wm
            T = z_hist["visual"].shape[1]
            full = a if act_hist is None else torch.cat([act_hist.expand(s, -1, -1), a], 1)
            act_0, action = full[:, :T], full[:, T:]
            vis = z_hist["visual"].expand(s, -1, -1, -1)
            pro = z_hist["proprio"].expand(s, -1, -1)
            # VWorldModel.encode (concat_dim 1) with the encoded observation, then VWorldModel._rollout's loop
            from einops import repeat
            ae = wm.encode_act(act_0)
            pt = repeat(pro.unsqueeze(2), "b t 1 a -> b t f a", f=vis.shape[2]).repeat(1, 1, 1, wm.num_proprio_repeat)
            at = repeat(ae.unsqueeze(2), "b t 1 a -> b t f a", f=vis.shape[2]).repeat(1, 1, 1, wm.num_action_repeat)
            z = torch.cat([vis, pt, at], dim=3)
            t = 0
            while t < action.shape[1]:
                z_new = wm.predict(z[:, -wm.num_hist:])[:, -1:]
                z_new = wm.replace_actions_from_z(z_new, action[:, t: t + 1, :])
                z = torch.cat([z, z_new], dim=1)
                t += 1
            z = torch.cat([z, wm.predict(z[:, -wm.num_hist:])[:, -1:]], dim=1)
            z_obs, _ = wm.separate_emb(z)
            outs.append(z_obs)
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def last_index(length):
    return np.where(length == np.inf, -1, length - 1).astype(int)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--row", required=True, choices=sorted(HIST))
    ap.add_argument("--targets", required=True)
    ap.add_argument("--max_iter", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--opt_steps", type=int, default=OPT_STEPS)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES, help="tests only")
    ap.add_argument("--topk", type=int, default=TOPK, help="tests only")
    a = ap.parse_args(argv)
    if (a.samples, a.topk) != (NUM_SAMPLES, TOPK):
        print(f"TEST SETTINGS: samples {a.samples}, topk {a.topk}", flush=True)
    out = Path(a.out)
    if (out / "plan.json").exists():
        raise SystemExit(f"{out}/plan.json exists: never overwritten")
    if a.exact and a.row != "pub":
        raise SystemExit("--exact is for the pub row (V-pub)")
    if a.row in STEP_OF and not a.run:
        a.run = str(P.TRAIN / {"ptc": "PTC_s0", "deq": "DEQ_s0", "deq1": "DEQ_s0"}[a.row])
    import gym
    import torch
    from einops import rearrange, repeat
    import env  # noqa: F401
    from env.venv import SubprocVectorEnv
    from planning.objectives import create_objective_fn
    from preprocessor import Preprocessor
    from datasets.img_transforms import default_transform
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, STATE_MEAN, STATE_STD, PROPRIO_MEAN, PROPRIO_STD
    from utils import move_to_device, seed as seed_all
    t_start = time.time()
    dev = torch.device(a.device)
    tg = pickle.load(open(a.targets, "rb"))
    n = a.n or len(tg["state_0"])
    sl = lambda d: {k: v[:n] for k, v in d.items()}
    obs_0, obs_g, state_0, state_g = sl(tg["obs_0"]), sl(tg["obs_g"]), tg["state_0"][:n], tg["state_g"][:n]
    H = int(tg["goal_H"])
    n_taken = H
    fs = P.FS
    seeds = [99 * k + 1 for k in range(n)]
    assert list(tg["eval_seed"][:n]) == seeds, "the goal file's seeds are not plan.py's eval seeds"
    pre = Preprocessor(action_mean=ACTION_MEAN, action_std=ACTION_STD, state_mean=STATE_MEAN, state_std=STATE_STD, proprio_mean=PROPRIO_MEAN,
                       proprio_std=PROPRIO_STD, transform=default_transform(224))
    objective = create_objective_fn(alpha=ALPHA, base=2, mode="last")
    M_ = Models(a.row, a.run, dev)
    venv = SubprocVectorEnv([lambda: gym.make("pusht", with_velocity=True, with_target=True) for _ in range(n)])
    adim = 2 * fs
    Th = HIST[a.row]
    hist_v, hist_p, hist_a = tg["hist_obs"]["visual"][:n], tg["hist_obs"]["proprio"][:n], tg["hist_actions"][:n]   # (n, 3, ...), (n, 15, 2)

    def history(k, e_obses, executed):
        """frames (Th, ...) uint8, proprio (Th, 4) raw and the normalized actions (Th - 1, 10) between them for episode k at the current time; and a log"""
        tc = 0 if e_obses is None else e_obses["visual"].shape[1] - 1
        times = [tc - fs * (Th - 1 - j) for j in range(Th)]
        vis, pro, src = [], [], []
        for t in times:
            if t < 0:
                j = {-15: 0, -10: 1, -5: 2}[t]
                vis.append(hist_v[k, j]); pro.append(hist_p[k, j]); src.append("goal file (validation state rendered)")
            elif e_obses is None:
                vis.append(obs_0["visual"][k, 0]); pro.append(obs_0["proprio"][k, 0]); src.append("goal file obs_0")
            else:
                vis.append(e_obses["visual"][k, t]); pro.append(e_obses["proprio"][k, t]); src.append("env")
        acts = []
        for t in times[:-1]:
            raw = []
            for r in range(t, t + fs):
                raw.append(hist_a[k, r + 15] if r < 0 else executed[k, r])
            acts.append(np.concatenate(raw))
        return np.stack(vis), np.stack(pro).astype(np.float32), (np.stack(acts).astype(np.float32) if acts else None), {"times": times, "sources": src}

    def env_eval(actions_norm, start_state, length):
        """evaluator.eval_actions' env part: replay normalized model-step actions (B, t, 10) from start_state -> successes, e_obses, e_states, final states"""
        exec_actions = rearrange(actions_norm.cpu(), "b t (f d) -> b (t f) d", f=fs)
        exec_actions = pre.denormalize_actions(exec_actions).numpy()
        e_obses, e_states = venv.rollout(seeds, start_state, exec_actions)
        idx = last_index(length * fs + 1)
        final = e_states[np.arange(n), idx]
        res = venv.eval_state(state_g, final)
        return res["success"], e_obses, e_states, final

    vlog = []
    is_success = np.zeros(n, dtype=bool)
    action_len = np.full(n, np.inf)
    cur_state = state_0.copy()
    e_obses_full, executed = None, np.zeros((n, 0, 2), np.float32)
    planned, memo, iter_counts, timings = [], None, [], []
    trans_g = move_to_device(pre.transform_obs(obs_g), dev)
    with torch.no_grad():
        z_g = M_.encode(trans_g)
    seed_all(99)
    it = 0
    while not np.all(is_success) and it < a.max_iter:
        t_it = time.time()
        # ---- CEM (cem.py)
        if a.exact:
            cur_obs = obs_0 if e_obses_full is None else {k: v[:, -1:] for k, v in e_obses_full.items()}
            trans_0 = move_to_device(pre.transform_obs(cur_obs), dev)
        hz, ha = [], []
        for k in range(n):
            v, p_, acts, lg = history(k, e_obses_full, executed)
            if k == 0:
                vlog.append({"iteration": it, **lg})
            if not a.exact:
                with torch.no_grad():
                    hz.append(M_.encode(move_to_device(pre.transform_obs({"visual": v[None], "proprio": p_[None]}), dev)))
                ha.append(None if (acts is None or a.row not in ("deq",)) else torch.from_numpy(acts)[None].to(dev))
        sigma = VAR_SCALE * torch.ones([n, H, adim])
        mu = torch.zeros(n, 0, adim) if memo is None else memo
        if H - mu.shape[1] > 0:
            mu = torch.cat([mu, torch.zeros(n, H - mu.shape[1], adim).to(mu.device)], dim=1)
        mu, sigma = mu.to(dev), sigma.to(dev)
        active = ~is_success
        for i in range(a.opt_steps):
            for k in range(n):
                if not active[k]:
                    continue
                cur_g = {key: repeat(arr[k].unsqueeze(0), "1 ... -> n ...", n=a.samples) for key, arr in z_g.items()}
                action = torch.randn(a.samples, H, adim).to(dev) * sigma[k] + mu[k]
                action[0] = mu[k]
                with torch.no_grad():
                    if a.exact:
                        cur_0 = {key: repeat(arr[k].unsqueeze(0), "1 ... -> n ...", n=a.samples) for key, arr in trans_0.items()}
                        z_pred, _ = M_.wm.rollout(obs_0=cur_0, act=action)
                    else:
                        z_pred = M_.rollout_from(hz[k], ha[k], action)
                loss = objective(z_pred, cur_g)
                top = torch.argsort(loss)[:a.topk]
                mu[k] = action[top].mean(dim=0)
                sigma[k] = action[top].std(dim=0)
            succ, _, _, _ = env_eval(mu, cur_state, np.full(n, np.inf))
            if np.all(succ[active]):
                break
        actions = mu
        # ---- MPC step (mpc.py)
        taken = actions.detach()[:, :n_taken].clone()
        mask = torch.tensor(is_success).bool()
        taken[mask] = 0
        mk = rearrange(taken[mask], "... (f d) -> ... f d", f=fs)
        mk = pre.normalize_actions(mk.cpu())
        taken[mask] = rearrange(mk, "... f d -> ... (f d)").to(taken.device)
        memo = actions.detach()[:, n_taken:]
        planned.append(taken)
        so_far = torch.cat(planned, dim=1)
        succ, e_obses, e_states, final = env_eval(so_far, state_0, action_len)
        new = succ & ~is_success
        is_success = is_success | succ
        action_len[new] = (it + 1) * n_taken
        e_obses_full = e_obses
        executed = rearrange(so_far.cpu(), "b t (f d) -> b (t f) d", f=fs).numpy()
        cur_state = e_states[:, -1]
        iter_counts.append(int(is_success.sum()))
        timings.append(round(time.time() - t_it, 1))
        print(f"[{a.row}] MPC iteration {it}: {int(is_success.sum())}/{n} solved ({timings[-1]} s)", flush=True)
        it += 1
    so_far = torch.cat(planned, dim=1)
    _, _, e_states, end = env_eval(so_far, state_0, action_len)
    bpx = np.linalg.norm(end[:, 2:4] - state_g[:, 2:4], axis=1)
    apx = np.linalg.norm(end[:, 0:2] - state_g[:, 0:2], axis=1)
    ang = np.abs(end[:, 4] - state_g[:, 4])
    ang = np.minimum(ang, 2 * np.pi - ang)
    block_ok = (bpx < 20) & (ang < np.pi / 9)
    # V-obj: the goal latents of episode 0 by this row's encoder path and by the public model (the same function here) -> exact equality recorded
    with torch.no_grad():
        g_pub = M_.pub.encode_obs({k: v[:1] for k, v in trans_g.items()})
        g_row = M_.encode({k: v[:1] for k, v in trans_g.items()})
    vobj = {k: float((g_row[k] - g_pub[k]).abs().max()) for k in g_row}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "plan.npz", success=is_success, action_len=action_len, end_state=end, state_g=state_g, block_ok=block_ok, block_px_err=bpx,
             block_angle_err_deg=np.degrees(ang), agent_px_err=apx, actions=so_far.cpu().numpy(), iteration_success_counts=np.array(iter_counts))
    rec = {"row": a.row, "cell": tg.get("cell"), "d": tg.get("d"), "horizon": H, "n_taken": n_taken, "max_iter": a.max_iter, "iterations_run": it, "n": n,
           "history_frames": Th, "exact_plan_py_rollout": a.exact, "planner": {"num_samples": a.samples, "topk": a.topk, "opt_steps": a.opt_steps,
                                                                                "var_scale": VAR_SCALE, "alpha": ALPHA, "eval_every": 1, "seed": 99},
           "successes": int(is_success.sum()), "iteration_success_counts": iter_counts, "V-hist_episode0": vlog, "V-obj_max_abs": vobj,
           "rollout_chunk": M_.chunk, "timings_s": timings, "seconds": round(time.time() - t_start, 1), "device": P.device_record(a.device),
           "weights": str(M_.weights) if M_.weights else str(P.PUB / "checkpoints" / "model_latest.pth"),
           "weights_sha256": P.sha256(M_.weights) if M_.weights else P.sha256(P.PUB / "checkpoints" / "model_latest.pth"),
           "targets": str(a.targets), "targets_sha256": P.sha256(a.targets), "stats_sha256": P.sha256(P.STATS) if a.row == "ptc" else None,
           "env": {k: os.environ.get(k) for k in ("DINO_WM_ROLLOUT_CHUNK", "DINO_WM_SDPA", "DINO_WM_SKIP_SOLVED")},
           "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_plan.py", "pp_common.py", "pp_models.py", "pp_train.py")}}
    P.write_json(out / "plan.json", rec)
    venv.close()
    print(f"wrote {out}: {int(is_success.sum())}/{n} successes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
