"""Test of ldr_l0.py (design 3.4, 13.1-13.3; Coder0 2026-12-08, run after the user's approval). CPU, LDR env; four clips (two in range, two out of range) of the
public checkpoint and evaluation file. No value of the rollouts is printed (keys, shapes and pass flags only).
  1 SHA256SUMS_ldr_l0 holds the three files
  2 units: kept_frames (frames >= 3 with the ball in view), velocities (v_k = (x[3+k] - x[2+k]) / 0.1, NaN where bad), report's class thresholds on made-up data
    (fast side following the truth -> follows; fast side pulled to 4 -> pulled)
  3 eval --max_clips 2 on the real files: the three outputs, keys and shapes, commit, sha256 fields, 4 clips, no skipped clip; the LDR repository unchanged;
    report writes l0_report.json with sides, V-read-L0 and V-L0-sha; a second eval stops
usage: CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 \
         results/lab/shared/coder/run_test_clean.py -- LDR/.venv/bin/python results/ldr_dinov2/tests/test_ldr_l0.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LD = HERE.parent
ROOT = LD.parents[1]
PY = ROOT / "LDR" / ".venv" / "bin" / "python"
DATA = Path("$DATA/data/ldr")
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="ldr_l0_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", DINO_WORK=str(ROOT), OMP_NUM_THREADS="8")
sys.path.insert(0, str(LD))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-600:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def git_state():
    return subprocess.run(["git", "-C", str(ROOT / "LDR"), "status", "--porcelain", "--ignored"], capture_output=True, text=True).stdout


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_ldr_l0"], cwd=LD, capture_output=True, text=True)
    check("1 SHA256SUMS_ldr_l0", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(LD / "SHA256SUMS_ldr_l0") if l.strip()}
    check("1 files", names == {"ldr_l0.py", "tests/test_ldr_l0.py", "README_ldr_l0.md"}, names)


def t2():
    import ldr_l0 as L
    gt = np.zeros((6, 2)) + 5.0
    gt[4, 0] = 9.9
    check("2 kept_frames: frames 3.. in view", L.kept_frames(gt, 0.5, 10.0) == [3, 5], L.kept_frames(gt, 0.5, 10.0))
    x = np.arange(14, dtype=float) * 0.2
    v = L.velocities(x, None)
    bad = np.zeros(14, bool)
    bad[5] = True
    vb = L.velocities(x, bad)
    check("2 velocities: 2.0 everywhere; NaN next to a bad frame", np.allclose(v, 2.0) and np.isnan(vb[1]) and np.isnan(vb[2]) and np.isfinite(vb[0]) and len(v) == 10,
          (v, vb))
    n = 40
    vgt = np.concatenate([np.linspace(4.5, 6.0, 20), np.linspace(1.5, 3.5, 20)])
    z = {"v_gt_x": vgt, "is_id": np.arange(n) >= 20, "empty_pred": np.zeros((n, 32), bool),
         "v_gt_read_x": np.tile(vgt[:, None], (1, 10)), "v_gt_sim_x": np.tile(vgt[:, None], (1, 10))}
    meta = {"eval_summary": {"ood_pos": 0.04}, "ckpt_sha256": "a", "eval_data_sha256": "b"}
    follow = dict(z, v_pred_x=np.tile(vgt[:, None], (1, 10)))
    pulled = dict(z, v_pred_x=np.full((n, 10), 4.0))
    a0 = {"a0_raw_eval": np.zeros((n, 48)), "a0_raw_train": np.zeros((0, 48))}
    r1, r2 = L.report(follow, meta, a0), L.report(pulled, meta, a0)
    check("2 report: follows / pulled classes; V-read-L0 passes on exact reads", r1["sides"]["fast"]["class"] == "follows" and r2["sides"]["fast"]["class"] == "pulled"
          and r1["V-read-L0"]["passed"] is True, (r1["sides"]["fast"].get("class"), r2["sides"]["fast"].get("class")))


def t3():
    out = TD / "l0"
    before = git_state()
    args = [str(PY), str(LD / "ldr_l0.py"), "eval", "--ckpt", str(DATA / "256x256/single_task/parabola.pt"), "--eval_data", str(DATA / "eval/parabola.hdf5"),
            "--split", str(DATA / "splits/parabola.json"), "--out_dir", str(out), "--device", "cpu", "--max_clips", "2"]
    p = subprocess.run(args, capture_output=True, text=True, env=ENV, cwd=str(TD))
    check("3 eval exits 0 with the three outputs", p.returncode == 0 and all((out / f).exists() for f in ("l0_clips.npz", "l0_a0.npz", "l0_meta.json")), p.stderr[-800:])
    if (out / "l0_meta.json").exists():
        m = json.load(open(out / "l0_meta.json"))
        z = np.load(out / "l0_clips.npz")
        a0 = np.load(out / "l0_a0.npz")
        need = {"clip_group", "clip_index", "is_id", "init", "v_gt_x", "x_pred", "x_gt_read", "x_gt_sim", "v_pred_x", "v_gt_read_x", "v_gt_sim_x", "empty_pred",
                "eval_abs_pos", "eval_rad", "eval_x_vel"}
        check("3 clip keys and shapes", need <= set(z.files) and z["x_pred"].shape == (4, 32) and z["v_pred_x"].shape == (4, 10) and z["eval_x_vel"].shape == (4, 31)
              and int(z["is_id"].sum()) == 2, sorted(z.files))
        check("3 meta: commit, sha fields, 4 clips, none skipped", m["commit"].startswith("ccf4bda8") and m["clips"] == 4 and m["skipped"] == [] and len(m["ckpt_sha256"]) == 64
              and len(m["eval_data_sha256"]) == 64 and set(m["code_sha256"]) == {"eval.py", "ldr/metrics.py", "ldr/model.py", "ldr_l0.py"}, sorted(m))
        check("3 a0 shape and kappa", a0["a0_raw_eval"].shape == (4, 48) and a0["kappa"].shape == (), a0.files)
        print(f"     seconds for 4 clips on CPU: {m['seconds']}", flush=True)
    check("3 the LDR repository is unchanged", git_state() == before)
    r = subprocess.run([str(PY), str(LD / "ldr_l0.py"), "report", "--out_dir", str(out)], capture_output=True, text=True, env=ENV, cwd=str(TD))
    rp = out / "l0_report.json"
    ok = r.returncode == 0 and rp.exists()
    if ok:
        j = json.load(open(rp))
        ok = {"sides", "V-read-L0", "V-L0-sha"} <= set(j) and "passed" in j["V-read-L0"]
    check("3 report: l0_report.json with sides, V-read-L0, V-L0-sha", ok, r.stderr[-500:])
    p2 = subprocess.run(args, capture_output=True, text=True, env=ENV, cwd=str(TD))
    check("3 a second eval stops", p2.returncode != 0 and "never overwritten" in p2.stderr, p2.stderr[-200:])


try:
    for t in (t1, t2, t3):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
