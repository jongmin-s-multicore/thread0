"""PushT planning: V-pub (design 8, 15.3; Coder 2026-12-06). dino_wm env, GPU for ref.

ref      plan.py (thread0-pusht-lh, not changed) run through runpy as repro/eval/plan_dump_actions.py does, on a goal file of the first 10 episodes of cell A
         (pp_targets.py --cell A --n 10), with plan_pusht.yaml, the public checkpoint, n_evals 10, goal_H 5, planner.max_iter 10. One change of the run, not of the
         file: MPCPlanner.plan is wrapped so that utils.seed(99) is called when planning starts (design 15.3: both sides re-seed right before planning), and the
         executed actions, is_success and action_len are dumped to <out>/vpub_ref.pkl.
compare  that dump against pp_plan.py --row pub --exact on the same goal file: per episode the success and action_len must be equal, and the end state (the env
         replay of each side's actions from the start state up to its action_len, the evaluator's rule) must be equal; the largest |difference| of the actions and
         of the end states are written. Passed when every episode is equal (design 8: "성공 여부, 끝 상태").
usage (cwd anywhere, source thread0-pusht-lh/repro/env.sh; the same DINO_WM_* environment for both sides):
  python results/pusht_planning_ptc/pp_vpub.py ref --targets runs/pusht_planning_ptc/targets/targets_A10.pkl --out runs/pusht_planning_ptc/vpub/ref
  python results/pusht_planning_ptc/pp_vpub.py compare --ref runs/pusht_planning_ptc/vpub/ref --mine runs/pusht_planning_ptc/vpub/mine --out runs/pusht_planning_ptc/vpub/v_pub.json
"""
import argparse
import json
import os
import pickle
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402


def cmd_ref(a):
    out = Path(a.out).resolve()
    if (out / "vpub_ref.pkl").exists():
        raise SystemExit(f"{out}/vpub_ref.pkl exists: never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    tg = pickle.load(open(a.targets, "rb"))
    n = len(tg["state_0"])
    os.chdir(P.REPO)
    from planning.mpc import MPCPlanner
    from utils import seed as seed_all
    orig = MPCPlanner.plan

    def plan(self, obs_0, obs_g, actions=None):
        seed_all(99)
        res = orig(self, obs_0, obs_g, actions)
        pickle.dump({"actions": res[0].detach().cpu().numpy(), "action_len": np.asarray(res[1]), "is_success": np.asarray(self.is_success).copy(),
                     "planned_actions": [x.detach().cpu().numpy() for x in self.planned_actions]}, open(out / "vpub_ref.pkl", "wb"))
        return res
    MPCPlanner.plan = plan
    sys.argv = ["plan.py", "--config-name", "plan_pusht.yaml", "model_name=pusht", f"ckpt_base_path={P.PUB.parents[1]}", "goal_source=file",
                f"+goal_file_path={Path(a.targets).resolve()}", f"n_evals={n}", f"goal_H={int(tg['goal_H'])}", f"planner.max_iter={a.max_iter}",
                f"hydra.run.dir={out}"]
    if a.test_planner:   # tests only: smaller CEM settings (the same on the pp_plan.py side: --samples, --topk, --opt_steps)
        sys.argv += [f"planner.sub_planner.{kv}" for kv in a.test_planner.split(",")]
    P.write_json(out / "vpub_ref.json", {"argv": sys.argv, "targets_sha256": P.sha256(a.targets), "plan_py_sha256": P.sha256(P.REPO / "plan.py"),
                                          "mpc_py_sha256": P.sha256(P.REPO / "planning" / "mpc.py"), "cem_py_sha256": P.sha256(P.REPO / "planning" / "cem.py"),
                                          "env": {k: os.environ.get(k) for k in ("DINO_WM_ROLLOUT_CHUNK", "DINO_WM_SDPA", "DINO_WM_SKIP_SOLVED")},
                                          "device": P.device_record("cuda"), "code_sha256": P.sha256(__file__)})
    runpy.run_path(str(P.REPO / "plan.py"), run_name="__main__")
    return 0


def replay(tg, actions, action_len):
    """the env replay of normalized model-step actions (n, t, 10) from state_0; the state at action_len x 5 (inf: the last) -> (n, 7)"""
    import gym
    import env  # noqa: F401
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    e = gym.make("pusht", with_velocity=True, with_target=True).unwrapped
    out = []
    for k in range(len(actions)):
        raw = actions[k].reshape(-1, P.FS, 2).reshape(-1, 2) * ACTION_STD.numpy() + ACTION_MEAN.numpy()
        _, states = e.rollout(99 * k + 1, tg["state_0"][k], raw)
        idx = -1 if not np.isfinite(action_len[k]) else int(action_len[k]) * P.FS
        out.append(states[idx])
    return np.stack(out)


def cmd_compare(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    ref = pickle.load(open(Path(a.ref) / "vpub_ref.pkl", "rb"))
    mine = np.load(Path(a.mine) / "plan.npz")
    mj = json.load(open(Path(a.mine) / "plan.json"))
    tg = pickle.load(open(mj["targets"], "rb"))
    rj = json.load(open(Path(a.ref) / "vpub_ref.json"))
    same_targets = rj["targets_sha256"] == mj["targets_sha256"]
    ra, ma = ref["actions"], mine["actions"]
    end_r, end_m = replay(tg, ra, ref["action_len"]), replay(tg, ma, mine["action_len"])
    rows = []
    for k in range(len(ma)):
        rows.append({"episode": k, "success_equal": bool(ref["is_success"][k] == mine["success"][k]),
                     "action_len_equal": bool(np.array_equal(ref["action_len"][k], mine["action_len"][k])),
                     "end_state_max_abs": float(np.abs(end_r[k] - end_m[k]).max()), "actions_max_abs": float(np.abs(ra[k] - ma[k]).max()) if ra[k].shape == ma[k].shape else None})
    passed = same_targets and mj["exact_plan_py_rollout"] and all(r["success_equal"] and r["action_len_equal"] and r["end_state_max_abs"] == 0.0 for r in rows)
    rec = {"check": "V-pub", "episodes": len(rows), "rows": rows, "passed": bool(passed), "same_targets": same_targets,
           "end_state_from_my_replay_equals_plan_npz": float(np.abs(end_m - mine["end_state"]).max()), "ref": str(a.ref), "mine": str(a.mine),
           "code_sha256": P.sha256(__file__)}
    P.write_json(out, rec)
    print(f"V-pub: {sum(r['success_equal'] and r['action_len_equal'] and r['end_state_max_abs'] == 0.0 for r in rows)}/{len(rows)} episodes equal, passed {passed}", flush=True)
    return 0 if passed else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--targets", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max_iter", type=int, default=10)
    r.add_argument("--test_planner", default="", help="tests only: e.g. num_samples=8,topk=3,opt_steps=2")
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--mine", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"ref": cmd_ref, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
