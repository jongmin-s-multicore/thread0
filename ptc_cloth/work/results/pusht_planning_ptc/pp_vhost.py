"""PushT planning on the RTX 3060 of the remote hosts: host record and V-host (design 18.1, 18.4; Coder 2026-12-07). dino_wm env (numpy; torch for `versions` only); CPU.

versions  the host's record: host name, card, driver, torch, torch's CUDA and cuDNN, python, DINO_WM_* variables. Written to --out (json).
compare   V-host (1): the V-pub runs of several hosts (pp_plan.py --row pub --exact on targets_A10, 10 episodes, one folder per host) against each other.
          Every folder must use the same goal file and weights (plan.json targets_sha256, weights_sha256), the planner settings, the rollout chunk and the code (plan.json) and the same number of episodes. Written: per episode whether the success is the same on every host, whether action_len is the same, and the largest |difference| of the end states over all
          host pairs. Exit 0 when the success is the same on every episode (design 18.4: rows may then run on different hosts), 3 when it differs on any
          episode (rows of a cell stay on one host), 2 when the folders cannot be compared. Prints flags only, no success count.
cgate     design 7's rule for cell C, read from the RUNS folder given (--plan RUNS/plan): prints 1 when a row of cell B (B_deq, B_ptc) has >= 3
          successes, else 0; exit 2 when a B row is missing. Prints nothing else.
cards     design 18.1: every plan/<cell>_<row> of the RUNS folder has a host.json whose card name contains --card, with the --chunk rollout chunk and
          the --torch version. Exit 0 when so, 3 when not (the report is not made). Prints the problems, no value.
usage (run_pp_eval_v2.sh calls these):
  python results/pusht_planning_ptc/pp_vhost.py versions --out runs/pusht_planning_ptc_3060/vhost/<host>/versions.json
  python results/pusht_planning_ptc/pp_vhost.py compare --dirs runs/pusht_planning_ptc_3060/vhost/host2/pub runs/pusht_planning_ptc_3060/vhost/host4/pub
         --out runs/pusht_planning_ptc_3060/vhost/v_host.json
  python results/pusht_planning_ptc/pp_vhost.py cgate --plan runs/pusht_planning_ptc_3060/plan
  python results/pusht_planning_ptc/pp_vhost.py cards --plan runs/pusht_planning_ptc_3060/plan --card "RTX 3060" --chunk 150 --torch 2.3.0+cu121
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

ENV_KEYS = ("DINO_WM_ROLLOUT_CHUNK", "DINO_WM_SDPA", "DINO_WM_SKIP_SOLVED", "CUDA_VISIBLE_DEVICES")


def cmd_versions(a):
    import torch
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    rec = {"host": socket.gethostname().split(".")[0], "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(), "env": {k: os.environ.get(k) for k in ENV_KEYS}}
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_memory_mib"] = torch.cuda.get_device_properties(0).total_memory // 2 ** 20
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        rec["nvidia_smi"] = [ln.strip() for ln in q.stdout.splitlines() if ln.strip()]
        rec["driver"] = rec["nvidia_smi"][0].split(",")[-1].strip() if rec["nvidia_smi"] else None
    except (OSError, subprocess.SubprocessError) as e:
        rec["nvidia_smi"], rec["driver"] = f"failed: {type(e).__name__}", None
    P.write_json(out, rec)
    print(f"wrote {out}", flush=True)
    return 0


def cmd_compare(a):
    import numpy as np
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dirs = [Path(d) for d in a.dirs]
    if len(dirs) < 2:
        print("V-host: needs two folders or more", file=sys.stderr)
        return 2
    plans, js = [], []
    for d in dirs:
        if not ((d / "plan.npz").exists() and (d / "plan.json").exists()):
            print(f"V-host: {d} has no plan.npz / plan.json", file=sys.stderr)
            return 2
        plans.append(np.load(d / "plan.npz"))
        js.append(json.load(open(d / "plan.json")))
    keys = ("targets_sha256", "weights_sha256", "n", "row", "exact_plan_py_rollout", "max_iter", "planner", "rollout_chunk", "code_sha256")
    same_inputs = {k: len({json.dumps(j.get(k)) for j in js}) == 1 for k in keys}
    if not all(same_inputs.values()):
        print(f"V-host: the folders differ in {[k for k, v in same_inputs.items() if not v]}", file=sys.stderr)
        return 2
    s = np.stack([p["success"].astype(bool) for p in plans])                 # (hosts, n)
    al = np.stack([p["action_len"] for p in plans])
    es = np.stack([p["end_state"] for p in plans])
    same_s = (s == s[0]).all(0)
    same_al = (al == al[0]).all(0)
    worst = 0.0
    for i in range(len(dirs)):
        for k in range(i + 1, len(dirs)):
            worst = max(worst, float(np.abs(es[i] - es[k]).max()))
    hj = [json.load(open(d / "host.json")) if (d / "host.json").exists() else None for d in dirs]   # written by run_pp_eval_v2.sh next to each run
    rec = {"check": "V-host (1)", "design": "18.4", "folders": [str(d) for d in dirs], "hosts": [h.get("host") if h else None for h in hj],
           "cards": [(j.get("device") or {}).get("gpu") for j in js], "host_json": hj,
           "n": int(s.shape[1]), "same_inputs": same_inputs, "success_same_per_episode": [bool(x) for x in same_s],
           "success_same_every_episode": bool(same_s.all()), "action_len_same_every_episode": bool(same_al.all()), "end_state_max_abs_diff": worst,
           "rows_may_split": bool(same_s.all())}
    P.write_json(out, rec)
    print(f"V-host: success the same on every episode: {rec['success_same_every_episode']}; action_len the same: {rec['action_len_same_every_episode']}",
          flush=True)
    return 0 if rec["success_same_every_episode"] else 3


def cmd_cgate(a):
    """design 7: cell C runs only when a row of cell B has >= 3 successes; read from this RUNS folder's plan/B_deq and plan/B_ptc"""
    import numpy as np
    pl = Path(a.plan)
    need = [pl / f"B_{r}" / "plan.npz" for r in ("deq", "ptc")]
    miss = [str(f) for f in need if not (f.exists() and f.with_name("plan.json").exists())]
    if miss:
        print(f"C gate: missing {miss}", file=sys.stderr)
        return 2
    print(int(max(int(np.load(f)["success"].sum()) for f in need) >= 3), flush=True)
    return 0


def cmd_cards(a):
    """design 18.1: every row of this RUNS folder planned on one card kind with one rollout chunk (host.json next to each plan)"""
    pl = Path(a.plan)
    rows = sorted(d for d in pl.iterdir() if (d / "plan.json").exists()) if pl.is_dir() else []
    bad, seen = [], {}
    for d in rows:
        h = d / "host.json"
        if not h.exists():
            bad.append(f"{d.name}: no host.json")
            continue
        j = json.load(open(h))
        gpu, chunk = j.get("gpu") or "", (j.get("env") or {}).get("DINO_WM_ROLLOUT_CHUNK")
        seen[d.name] = {"host": j.get("host"), "gpu": gpu, "chunk": chunk, "torch": j.get("torch")}
        if a.card not in gpu:
            bad.append(f"{d.name}: card {gpu!r}")
        if str(chunk) != str(a.chunk):
            bad.append(f"{d.name}: chunk {chunk}")
        if j.get("torch") != a.torch:
            bad.append(f"{d.name}: torch {j.get('torch')}")
    if not rows:
        bad.append("no plan folder")
    if a.out:
        P.write_json(Path(a.out), {"check": "card kind (design 18.1)", "card": a.card, "chunk": a.chunk, "torch": a.torch, "rows": seen, "problems": bad,
                                   "passed": not bad})
    for b in bad:
        print(f"cards: {b}", file=sys.stderr)
    print(f"cards: {len(rows)} rows, one card kind and chunk: {not bad}", flush=True)
    return 0 if not bad else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("versions")
    v.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--dirs", nargs="+", required=True)
    c.add_argument("--out", required=True)
    g = sub.add_parser("cgate")
    g.add_argument("--plan", required=True)
    k = sub.add_parser("cards")
    k.add_argument("--plan", required=True)
    k.add_argument("--card", required=True)
    k.add_argument("--chunk", required=True)
    k.add_argument("--torch", required=True)
    k.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return {"versions": cmd_versions, "compare": cmd_compare, "cgate": cmd_cgate, "cards": cmd_cards}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
