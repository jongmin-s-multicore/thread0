"""CPU test of precheck_long.py on made episodes (no FleX, no GPU; Coder1 2026-12-09).
usage: PYTHONPATH=<gen_v5>:<pybullet dep> python test_precheck_long.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "gen_v5"))
import precheck_long as P  # noqa: E402
import water_env as W  # noqa: E402

FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-400:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def positions(floor):
    """4 frames; one particle stays in the box, the others go to the given floor points at the last frame"""
    pos = np.zeros((4, 1 + len(floor), 3), np.float32)
    pos[:] = (0.4, 1.4, 0.0)
    for j, p in enumerate(floor):
        pos[2:, 1 + j] = p
    return pos


def make(root, amount, i, floor, attempts=1):
    d = root / f"{amount}_test"
    (d / ".meta").mkdir(parents=True, exist_ok=True)
    (d / "particles").mkdir(exist_ok=True)
    last = lambda v: [0, v]  # noqa: E731
    (d / ".meta" / f"episode_{i:05d}.json").write_text(json.dumps(dict(seed=i, n_attempts=attempts, length=276, n_pour=1014, poured=last(998), spilled=last(len(floor)),
                                                                      water_px=last(120), box_px=last(100), cup_px=last(5))))
    np.savez_compressed(d / "particles" / f"episode_{i:05d}.npz", positions=positions(floor).astype(np.float16))


check("fallen: none", P.fallen(positions([])) == (0, 0, 0.0))
n, on, away = P.fallen(positions([(20.0, 0.01, -11.0), (3.0, 0.01, 0.0)]))
want_on = int(sum(np.all((uv >= 0) & (uv < 512)) for uv in W.project(np.array([[20.0, 0.01, -11.0], [3.0, 0.01, 0.0]]))))
check("fallen: two on the floor, farthest 20, screen count by the camera", n == 2 and on == want_on and abs(away - 20.0) < 0.01, (n, on, want_on, away))
check("fallen: a particle behind the camera is not on the screen", P.fallen(positions([(0.0, 0.01, 9.0)]))[1] == 0)
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as td:
    T = Path(td)
    for a in W.AMOUNT_LAYERS:
        for i in range(2):
            make(T / "data", a, i, [(5.0, 0.01, 1.0)] if i else [])
    log = T / "data" / "gen_log_0.jsonl"
    log.write_text("".join(json.dumps({"split": f"{a}_test", "i": i, "failed": False}) + "\n" for a in W.AMOUNT_LAYERS for i in range(2)))
    rc = P.main([str(T / "data"), str(T / "p.json"), "--n", "2"])
    r = json.load(open(T / "p.json"))
    e = r["per_amount"]["a300"]["episodes"]
    check("all valid -> passed, rc 0; fallen water is only written", rc == 0 and r["passed"] and [x["fallen"] for x in e] == [0, 1] and e[1]["px_outside_last"] == 15
          and e[1]["spilled_last"] == 1 and set(r["per_amount"]) == set(W.AMOUNT_LAYERS), (rc, e))
    rc = P.main([str(T / "data"), str(T / "p.json"), "--n", "3"])
    check("fewer episodes than N -> rc 1", rc == 1 and not json.load(open(T / "p.json"))["passed"])
    with open(log, "a") as f:
        f.write(json.dumps({"split": "a100_test", "i": 0, "failed": True, "reason": "unstable at frame 7"}) + "\n")
    rc = P.main([str(T / "data"), str(T / "p.json"), "--n", "2"])
    r = json.load(open(T / "p.json"))
    check("one invalid attempt -> rc 1 with its reason", rc == 1 and r["per_amount"]["a100"]["invalid_attempts"] == 1 and r["per_amount"]["a100"]["reasons"] == ["unstable at frame 7"])
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
