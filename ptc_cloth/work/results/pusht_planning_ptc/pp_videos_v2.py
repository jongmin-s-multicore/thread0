"""PushT planning: the videos, version 2 (pp_videos.py, passed in SHA256SUMS_pp_eval, is used unchanged; Hardware's stop of 2026-12-08 12:02Z; Lab; Coder).
pp_videos.py opens the goal file at the path written in each plan.json ("targets"), which is the planning host's path (host0: $HOST_WORK/...). Here
the module name `open` of pp_videos is bound to a function that, for those paths only, opens the file of the same name in --targets_dir (default
<RUNS of --plan>/targets) after checking that its sha256 equals the plan.json's "targets_sha256"; a missing file or another sha256 stops. Every other open
is the builtin. The mapping (written path -> local file, sha256) is written to <out>/videos_v2.json. Arguments are pp_videos.py's plus --targets_dir.
usage: CUDA_VISIBLE_DEVICES= python results/pusht_planning_ptc/pp_videos_v2.py --out <dir> --plan <RUNS>/plan [--targets_dir <RUNS>/targets]
"""
import builtins
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pp_videos as V1  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with builtins.open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def mapping(plan_dir, targets_dir):
    """{written path: (local path, sha256)} from every plan.json under plan_dir"""
    out = {}
    for pj in sorted(Path(plan_dir).glob("*/plan.json")):
        j = json.load(builtins.open(pj))
        w, want = j.get("targets"), j.get("targets_sha256")
        if not w or w in out:
            continue
        if Path(w).exists() and sha256(w) == want:
            out[w] = (w, want)
            continue
        local = Path(targets_dir) / Path(w).name
        if not local.exists():
            raise SystemExit(f"{w}: no {local} on this machine")
        got = sha256(local)
        if got != want:
            raise SystemExit(f"{local}: sha256 {got[:8]} differs from the plan.json's {str(want)[:8]}")
        out[w] = (str(local), want)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    td = None
    if "--targets_dir" in argv:
        i = argv.index("--targets_dir")
        td = argv[i + 1]
        del argv[i: i + 2]
    plan = argv[argv.index("--plan") + 1] if "--plan" in argv else str(V1.P.RUNS / "plan")
    out = Path(argv[argv.index("--out") + 1])
    td = td or str(Path(plan).parent / "targets")
    m = mapping(plan, td)

    def sha_open(path, *a, **k):
        p = str(path)
        return builtins.open(m[p][0] if p in m else path, *a, **k)
    V1.open = sha_open
    rc = V1.main(argv)
    rec = {"what": "pp_videos_v2: the goal files opened here instead of the planning host's paths (sha256 checked)", "targets_dir": td,
           "mapping": {w: {"local": l, "sha256": s} for w, (l, s) in m.items()}, "code_sha256": {"pp_videos_v2.py": sha256(__file__), "pp_videos.py": sha256(V1.__file__)}}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "videos_v2.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out / "videos_v2.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
