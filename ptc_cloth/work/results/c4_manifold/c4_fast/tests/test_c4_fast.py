"""CPU test suite for C4 Option A (VramExactBank, batched rollout, 200-step diagnostic hook, stop rules,
V-exact-bank, V-hook, pilot_rel, profile, vrecipe, pack; design 20261209_c4_manifold 1, 6, 8, 11; Coder2 2026-12-09).

Runs in ROOT/c4-pilot/.venv (Python 3.12, torch 2.7.1+cpu) with CUDA_VISIBLE_DEVICES='' and OMP_NUM_THREADS=4,
under MemoryMax=8G. No GPU is used and no experiment result values are printed.

Tests:
  1 SHA256SUMS_c4_fast matches; bash -n run_c4_fast.sh; pinned thread0-c4-pilot worktree is clean and untouched.
  2 V-exact-bank on a synthetic native-layout mid4 cache with exact ties, near-ties, and 64+ queries (including 2.5x
    scaled out-of-range queries): 100% neighbor index & order match (0 mismatches, cand_m=48 < bank rows) and 4-step
    loss + parameter gradient parity within 1e-5 against unmodified _NativeCacheBank; also tests the CUDA-style fp16
    scaled dot-product branch directly on CPU to verify candidate recall with fp16 matmul rounding.
  3 V-exact-bank on a small subset of REAL mid4 cacheclips (--max_clips 32, ~380 bank rows) and 64 REAL mid4 evaluation
    queries across 0.60x, 1.00x, 1.60x, and 4.2x: 0 neighbor mismatches vs unmodified _NativeCacheBank, and 4-step
    loss/grad parity <= 1e-5 (reduced ViT core for fast CPU execution).
  4 V-hook: 6 steps with log_every=2, diag_every=2 — hook ON vs hook OFF give bit-identical training losses and final
    model weights, and c4_diag.jsonl records all design 8 quantities (Gamma 3 metrics, relative RK4 step-halving,
    max_metric_condition, min_metric_eigenvalue, geodesic/transport errors, chart_fit_relative_reconstruction_rms,
    max_coordinate_radius_ratio).
  5 Stop rules (design 1.3):
      (a) 2 good steps after 2 high-condition records resets streak (does NOT stop), while 3 consecutive records with
          dt_halving_rel_max > 1e-2 or max_metric_condition > 1e4 writes NUMERICAL_STOP + status.json and exits 2.
      (b) Non-finite parameter writes NONFINITE + status.json and exits 2.
  6 pilot_rel on the saved 128-update CPU pilot (c4-pilot/work/runs/cloth_mid4/c4-pilot/C4.pt), profile subcommand,
    vrecipe check, and pack path sanitization.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FAST = HERE.parent
ROOT = FAST.parents[2]
PY_CPU = ROOT / "c4-pilot" / ".venv" / "bin" / "python"
PILOT_WORK = ROOT / "c4-pilot" / "work"
PILOT_REPO = ROOT / "thread0-c4-pilot"

base_tmp = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="c4_fast_test_", dir=base_tmp))
FAILS, N = [], [0]

ENV = dict(
    os.environ,
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    PYTHONDONTWRITEBYTECODE="1",
)


def check(name: str, ok: bool, info="") -> None:
    N[0] += 1
    msg = f"{'ok  ' if ok else 'FAIL'} {name}"
    if not ok and info:
        msg += f"  ({str(info)[-600:]})"
    print(msg, flush=True)
    if not ok:
        FAILS.append(name)


def run_py(args: list, env: dict | None = None, timeout: int = 1200) -> subprocess.CompletedProcess:
    cmd = [str(PY_CPU), "-I", *[str(x) for x in args]]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env or ENV, timeout=timeout)


def make_synthetic_work(wroot: Path, n_eps: int = 12) -> Path:
    """Create a synthetic C4 work_root with exact duplicate/tie rows and valid native mid4 layout."""
    wroot.mkdir(parents=True)
    for name in ("results", "thread0-clothsize", "lehami"):
        (wroot / name).symlink_to((PILOT_WORK / name).resolve(), target_is_directory=True)
    data = wroot / "data_ssd" / "cloth_mid4"
    cache = data / "cache"
    cache.mkdir(parents=True)
    rng = np.random.default_rng(20261209)
    frames, patches, channels = 65, 196, 384
    splits = ("a060_train", "a080_train", "a125_train", "a160_train")
    episodes = [
        {
            "split": splits[i % 4],
            "name": f"episode_{i:05d}.mp4",
            "size": splits[i % 4].split("_")[0],
            "offset": i * frames,
            "n_obs": frames,
            "a_offset": i * (frames - 1),
            "n_act": frames - 1,
        }
        for i in range(n_eps)
    ]
    mm = np.lib.format.open_memmap(
        cache / "train_tokens.npy", mode="w+", dtype="float16", shape=(n_eps * frames, patches, channels)
    )
    dirs = rng.normal(0, 0.15, (10, patches * channels)).astype(np.float32)
    for i in range(n_eps):
        c = rng.normal(0, 0.2, (frames, 10)).astype(np.float32)
        mm[i * frames : (i + 1) * frames] = (c @ dirs).reshape(frames, patches, channels).astype(np.float16)
    # Plant exact duplicate frames across two training episodes to test ascending global cache row tie-breaking!
    mm[frames + 5] = mm[5]
    mm[2 * frames + 10] = mm[5]
    del mm

    actions = rng.normal(0, 0.03, (n_eps, frames, 6)).astype(np.float32)
    actions[:, -1] = np.nan
    valid = actions[:, :-1].reshape(-1, 6)
    mu, sd = valid.mean(0), valid.std(0)
    np.save(cache / "train_actions.npy", (valid - mu) / sd)
    (cache / "index.json").write_text(
        json.dumps({"sets": {"train": {"episodes": episodes}}, "action_mean": mu.tolist(), "action_std": sd.tolist()})
    )
    (cache / "CACHE_DONE").touch()
    np.savez(
        data / "token_stats.npz",
        token_mean=np.linspace(-0.03, 0.03, channels, dtype=np.float32),
        token_std=np.linspace(0.75, 1.25, channels, dtype=np.float32),
    )
    with h5py.File(data / "mid4_actions.h5", "w") as f:
        f["action"] = actions.reshape(-1, 6)
        f["ep_offset"] = np.arange(n_eps) * frames
    (data / "mid4_actions.json").write_text(json.dumps({"episodes": episodes}))
    # Dummy split file for MT.inputs_record()
    sp_dir = wroot / "runs/lab/cloth_mid4_seeds03/train/out"
    sp_dir.mkdir(parents=True)
    (sp_dir / "train_cloth_sim_h1f5_mid4_split.json").write_text("{}")
    return wroot


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_c4_fast"], cwd=FAST, capture_output=True, text=True)
    check("1 SHA256SUMS_c4_fast matches", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in (FAST / "SHA256SUMS_c4_fast").read_text().splitlines() if l.strip()}
    want = {"c4_vram_bank.py", "c4_fast_run.py", "run_c4_fast.sh", "tests/test_c4_fast.py", "README_c4_fast.md"}
    check("1 SHA256SUMS_c4_fast file set", names == want, names)
    b = subprocess.run(["bash", "-n", str(FAST / "run_c4_fast.sh")], capture_output=True, text=True)
    check("1 bash -n run_c4_fast.sh", b.returncode == 0, b.stderr)
    g = subprocess.run(["git", "-C", str(PILOT_REPO), "status", "--porcelain"], capture_output=True, text=True)
    h = subprocess.run(["git", "-C", str(PILOT_REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    check(
        "1 pinned thread0-c4-pilot worktree clean at fc3fca0b",
        g.returncode == 0 and g.stdout.strip() == "" and h.stdout.strip().startswith("fc3fca0b"),
        (g.stdout, h.stdout),
    )


def t2_synthetic_vexact():
    syn = make_synthetic_work(TD / "syn_work", n_eps=12)
    out = TD / "vexact_syn.json"
    p = run_py([
        FAST / "c4_fast_run.py", "vexact",
        "--work_root", syn, "--out", out, "--device", "cpu",
        "--cand_m", "48", "--num_queries", "64", "--steps", "4", "--batch", "2",
        "--reduced_core", "--synthetic_queries",
    ])
    ok = p.returncode == 0 and out.is_file()
    check("2 synthetic V-exact-bank command succeeded", ok, p.stdout + p.stderr)
    if ok:
        r = json.loads(out.read_text())
        check(
            "2 synthetic V-exact-bank: 0 neighbor mismatches & 4-step loss/grad <= 1e-5",
            r["passed"] is True and r["neighbor_check"]["mismatches"] == 0 and r["bank_rows"] > 48,
            r,
        )

    # Also test exact tie-breaking + fp16 scaled dot-product coarse filter directly
    code = f"""
import json, sys, numpy as np, torch
sys.path.insert(0, {str(FAST)!r})
import c4_fast_run as R, c4_vram_bank as VB
root, MT, P, LT, lc6p_c4 = R.setup_c4_env({str(syn)!r})
import lc6p_c4_bank as B
ds = LT.Clips(13)
tr, va = LT.C.split_clips(len(ds), 0)
ref = B.open_bank(LT, ds, tr, va)
vb = VB.VramExactBank(ref, bank_device="cpu", cand_m=48)
vb.ensure_loaded(torch.device("cpu"))
# Query exactly equal to normalized row 0 of bank (which has exact duplicates planted!)
q0 = ref._normalized(ref._rows[:2])
r_ref = [ref._nearest_rows(q0[i]) for i in range(2)]
r_fast = vb.nearest_rows_batch(q0)
# Simulate CUDA fp16 scaled dot product on CPU to verify fp16 rounding still keeps top-24 inside cand_m=48
w = q0 * vb._inv_sd_flat.unsqueeze(0)
sc = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
dots16 = ((w / sc).to(torch.float16).float() @ vb._x_fp16.float().T).double() * sc.double()
d2 = vb._x_norm_sq.unsqueeze(0) + q0.double().square().sum(1, keepdim=True) + 2.0 * (q0.double() @ vb._mu_over_sd_flat).unsqueeze(1) - 2.0 * dots16
_, cpos = torch.topk(d2, k=48, dim=1, largest=False, sorted=False)
cpos, _ = torch.sort(cpos, dim=1)
in_cand = all(set(r_ref[i].tolist()).issubset(set(ref._rows[cpos[i].numpy()].tolist())) for i in range(2))
print("RES " + json.dumps({{"tie_match": all(np.array_equal(a, b) for a, b in zip(r_ref, r_fast)), "fp16_recall": in_cand}}))
"""
    q = subprocess.run([str(PY_CPU), "-I", "-c", code], capture_output=True, text=True, env=ENV)
    line = [l for l in q.stdout.splitlines() if l.startswith("RES ")]
    res = json.loads(line[-1][4:]) if line else {}
    check("2 exact tie-breaking & fp16 scaled dot-product candidate recall", res.get("tie_match") is True and res.get("fp16_recall") is True, (res, q.stderr[-400:]))


def t3_real_mid4_subset_vexact():
    """Run V-exact-bank on 64 REAL mid4 evaluation queries (0.60, 1.00, 1.60, 4.2x) against a real mid4 bank subset."""
    if not (PILOT_WORK / "data_ssd/cloth_mid4/cache/CACHE_DONE").exists():
        check("3 real mid4 cache present", False, "missing c4-pilot/work/data_ssd/cloth_mid4")
        return
    out = TD / "vexact_real_sub.json"
    p = run_py([
        FAST / "c4_fast_run.py", "vexact",
        "--work_root", PILOT_WORK, "--out", out, "--device", "cpu",
        "--cand_m", "128", "--num_queries", "64", "--steps", "4", "--batch", "2",
        "--max_clips", "64", "--reduced_core",
    ])
    ok = p.returncode == 0 and out.is_file()
    check("3 real mid4 subset (64 real queries across 0.60/1.00/1.60/4.2x + 4 steps) V-exact-bank", ok, p.stdout + p.stderr)
    if ok:
        r = json.loads(out.read_text())
        nc = r["neighbor_check"]
        check(
            "3 real queries source & 0 neighbor mismatches & grad parity <= 1e-5",
            r["passed"] is True
            and nc["query_source"] == "real_mid4_eval_sets_060_100_160_420"
            and nc["num_queries"] == 64
            and nc["mismatches"] == 0
            and set(nc["per_set_counts"]) == {"nine/a060", "nine/ind", "nine/a160", "pr420/a420"},
            {k: r[k] for k in ("passed", "neighbor_check")},
        )


def t4_vhook_and_stops():
    syn = TD / "syn_work"
    out = TD / "vhook.json"
    p = run_py([
        FAST / "c4_fast_run.py", "vhook",
        "--work_root", syn, "--out", out, "--scratch_dir", TD / "vh_scratch",
        "--device", "cpu", "--cand_m", "48", "--steps", "6", "--log_every", "2",
        "--diag_every", "2", "--batch", "2", "--reduced_core", "--keep_scratch",
    ])
    ok = p.returncode == 0 and out.is_file()
    check("4 V-hook (hook ON vs OFF bit-identical loss and weights)", ok, p.stdout + p.stderr)
    if ok:
        r = json.loads(out.read_text())
        check("4 V-hook flags all true & 3 diagnostic records written", r["passed"] is True and r["diag_records_written"] == 3, r)
        diag_file = TD / "vh_scratch" / "on_s0" / "c4_diag.jsonl"
        recs = [json.loads(l) for l in diag_file.read_text().splitlines() if l.strip()]
        req_keys = {
            "gamma_coord_l2", "gamma_ambient_l2", "gamma_over_eta_sq",
            "dt_halving_rel_max", "max_metric_condition", "min_metric_eigenvalue",
            "geodesic_speed_relative_error", "metric_norm_relative_error",
            "chart_fit_relative_reconstruction_rms", "max_coordinate_radius_ratio",
        }
        check("4 c4_diag.jsonl contains all design 1.2 / 8 quantities", len(recs) == 3 and all(req_keys <= set(x) for x in recs), list(recs[0]) if recs else [])

    # Test 5a: 3-consecutive numerical stop rule vs non-consecutive reset
    code_stop = f"""
import json, sys, shutil
from pathlib import Path
sys.path.insert(0, {str(FAST)!r})
import c4_fast_run as R, c4_vram_bank as VB
R.disable_tf32()
root, MT, P, LT, lc6p_c4 = R.setup_c4_env({str(syn)!r})
LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
holder = VB.install_fast_c4(bank_device="cpu", cand_m=48)

# Case A: 2 bad, 1 good, 2 bad -> streak resets, 5 diag records complete without stopping!
seq_a = iter([2e4, 2e4, 10.0, 2e4, 2e4])
orig_run_diag = R.run_diag_batch
def fake_diag_a(model, bank, fx, fa):
    s = orig_run_diag(model, bank, fx, fa)
    s["max_metric_condition"] = {{"median": 5.0, "max": next(seq_a)}}
    return s
R.run_diag_batch = fake_diag_a
d_a = Path({str(TD / "stop_a_s0")!r})
R.install_step_hook(LT, d_a, 1, holder, enable_eval_sets=False)
(d_a).mkdir(parents=True, exist_ok=True)
rc_a = LT.main(["train", "--kind", "PT", "--arm", "C", "--c4", "--seed", "0", "--batch", "1", "--clip", "13",
                "--steps", "10", "--stop_after", "5", "--log_every", "5", "--val_every", "0", "--save_every", "5",
                "--workers", "0", "--device", "cpu", "--out", str(d_a)])

# Case B: 3 consecutive dt_halving_rel_max > 1e-2 -> NumericalStop at step 3!
LT.step_fn = LT.__dict__["step_fn"].__closure__[0].cell_contents if False else None
"""
    # Run Case A and Case B in clean subprocesses
    def run_stop_case(name: str, conds: list[float], halvings: list[float], inject_nan: bool = False):
        rdir = TD / f"{name}_s0"
        rec_dir = TD / f"{name}_rec"
        script = f"""
import sys
sys.path.insert(0, {str(FAST)!r})
import torch, c4_fast_run as R
orig_run_diag = R.run_diag_batch
orig_setup = R.setup_c4_env
conds = iter({conds!r})
halvs = iter({halvings!r})
def patched_setup(work_root):
    root, MT, P, LT, lc6p_c4 = orig_setup(work_root)
    if {inject_nan!r}:
        orig_sf = LT.step_fn
        def nan_sf(model, opt, x, act, bank=None):
            v = orig_sf(model, opt, x, act, bank)
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
            return v
        LT.step_fn = nan_sf
    return root, MT, P, LT, lc6p_c4
R.setup_c4_env = patched_setup
def patched_diag(model, bank, fx, fa):
    s = orig_run_diag(model, bank, fx, fa)
    s["max_metric_condition"] = {{"median": 5.0, "max": next(conds)}}
    s["dt_halving_rel_max"] = {{"median": 1e-4, "max": next(halvs)}}
    return s
R.run_diag_batch = patched_diag
sys.exit(R.main(["train", "--work_root", {str(syn)!r}, "--out", {str(rdir)!r}, "--records_dir", {str(rec_dir)!r},
                 "--seed", "0", "--batch", "1", "--steps", "10", "--stop_after", "5", "--log_every", "5",
                 "--diag_every", "1", "--val_every", "0", "--save_every", "5", "--workers", "0",
                 "--device", "cpu", "--cand_m", "48", "--reduced_core", "--no_eval_sets"]))
"""
        return subprocess.run([str(PY_CPU), "-I", "-c", script], capture_output=True, text=True, env=ENV), rdir, rec_dir

    pa, ra, _ = run_stop_case("streak_reset", [2e4, 2e4, 10.0, 2e4, 2e4], [1e-4] * 5)
    check("5a 2 high condition + 1 normal + 2 high resets streak and does NOT stop", pa.returncode == 0 and not (ra / "NUMERICAL_STOP").exists(), pa.stdout + pa.stderr)

    pb, rb, recb = run_stop_case("halving_3x", [10.0] * 5, [2e-2, 3e-2, 4e-2, 1e-4, 1e-4])
    st_b = json.loads((recb / "status.json").read_text()) if (recb / "status.json").exists() else {}
    check(
        "5a 3 consecutive RK4 halving > 1e-2 stops at step 3 with status.json (rc 2)",
        pb.returncode == 2 and (rb / "NUMERICAL_STOP").exists() and st_b.get("step") == 3 and st_b.get("status") == "unstable",
        (pb.returncode, st_b, pb.stderr[-300:]),
    )

    pc, rc_dir, recc = run_stop_case("nan_param", [10.0] * 5, [1e-4] * 5, inject_nan=True)
    st_c = json.loads((recc / "status.json").read_text()) if (recc / "status.json").exists() else {}
    check(
        "5b non-finite parameter stops immediately with NONFINITE + status.json (rc 2)",
        pc.returncode == 2 and (rc_dir / "NONFINITE").exists() and st_c.get("status") == "diverged",
        (pc.returncode, st_c, pc.stderr[-300:]),
    )


def t6_pilot_profile_vrecipe_pack():
    syn = TD / "syn_work"
    # pilot_rel on saved 128-update CPU pilot if present
    pilot_dir = PILOT_WORK / "runs/cloth_mid4/c4-pilot"
    if (pilot_dir / "C4.pt").is_file():
        p_out = TD / "pilot_rel.json"
        p = run_py([FAST / "c4_fast_run.py", "pilot_rel", "--work_root", PILOT_WORK, "--pilot_dir", pilot_dir, "--out", p_out])
        ok = p.returncode == 0 and p_out.is_file()
        check("6 pilot_rel recomputes relative RK4 halving on saved C4.pt", ok, p.stdout + p.stderr)
        if ok:
            pr = json.loads(p_out.read_text())
            check("6 pilot_rel summary finite and within stop thresholds", pr["within_stop_thresholds"] is True and pr["summary"]["nonfinite_count"] == 0)

    # profile subcommand
    prof_out = TD / "prof.json"
    p = run_py([
        FAST / "c4_fast_run.py", "profile", "--work_root", syn, "--out", prof_out,
        "--device", "cpu", "--cand_m", "48", "--steps", "2", "--batch", "1", "--workers", "0", "--reduced_core",
    ])
    check("6 profile subcommand writes profile.json", p.returncode == 0 and prof_out.is_file(), p.stdout + p.stderr)

    # vrecipe & pack: run a tiny 2-step full completion (--steps 2 --ckpt_steps 1,2) and compare against a synthetic native PTC_s0
    c4_dir = TD / "tiny_c4_s0"
    rec_dir = TD / "tiny_rec"
    p_tr = run_py([
        FAST / "c4_fast_run.py", "train", "--work_root", syn, "--out", c4_dir, "--records_dir", rec_dir,
        "--seed", "0", "--batch", "1", "--steps", "2", "--ckpt_steps", "1,2", "--log_every", "1",
        "--diag_every", "1", "--val_every", "0", "--save_every", "1", "--workers", "0",
        "--device", "cpu", "--cand_m", "48", "--reduced_core", "--no_eval_sets",
    ])
    check("6 tiny 2-step train completes with TRAIN_DONE", p_tr.returncode == 0 and (c4_dir / "TRAIN_DONE").exists(), p_tr.stdout + p_tr.stderr)

    # Create matching native C config & mid4_inputs for vrecipe test
    ref_dir = TD / "ref_PTC_s0"
    ref_dir.mkdir()
    c4_cfg = json.loads((c4_dir / "config.json").read_text())
    ref_cfg = {k: v for k, v in c4_cfg.items() if k not in ("c4", "c4_source", "c4_bank", "loop", "train_action_mapping_sha256")}
    (ref_dir / "config.json").write_text(json.dumps(ref_cfg))
    shutil.copy2(c4_dir / "mid4_inputs.json", ref_dir / "mid4_inputs.json")
    vr_out = TD / "vrecipe.json"
    p_vr = run_py([FAST / "c4_fast_run.py", "vrecipe", "--run", c4_dir, "--ref", ref_dir, "--out", vr_out])
    check("6 vrecipe passes on matched config & shared_tensors_sha256", p_vr.returncode == 0 and json.loads(vr_out.read_text())["passed"] is True, p_vr.stdout + p_vr.stderr)

    # Test vrecipe catches tampered batch size
    bad_ref = TD / "bad_ref_s0"
    shutil.copytree(ref_dir, bad_ref)
    bad_cfg = dict(ref_cfg, batch=4)
    (bad_ref / "config.json").write_text(json.dumps(bad_cfg))
    p_vr_bad = run_py([FAST / "c4_fast_run.py", "vrecipe", "--run", c4_dir, "--ref", bad_ref, "--out", TD / "vrecipe_bad.json"])
    check("6 vrecipe rejects mismatched batch", p_vr_bad.returncode == 3)

    # Test pack on a stopped run (doesn't require 53014..61170 weights) + path sanitization
    pack_out = TD / "packed_stop"
    env_pack = dict(ENV, DINO_WORK=str(syn), HOME=str(Path.home()))
    p_pk = run_py([
        FAST / "c4_fast_run.py", "pack", "--run", TD / "halving_3x_s0", "--records_dir", TD / "halving_3x_rec", "--out", pack_out,
    ], env=env_pack)
    ok_pk = p_pk.returncode == 0 and (pack_out / "SHA256SUMS").is_file()
    leaked = str(syn) in (pack_out / "config.json").read_text() if ok_pk else True
    check("6 pack writes SHA256SUMS and sanitizes local DINO_WORK path", ok_pk and not leaked, p_pk.stdout + p_pk.stderr)


try:
    for fn in (t1, t2_synthetic_vexact, t3_real_mid4_subset_vexact, t4_vhook_and_stops, t6_pilot_profile_vrecipe_pack):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            check(f"{fn.__name__} raised", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-400:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)

print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
sys.exit(1 if FAILS else 0)
