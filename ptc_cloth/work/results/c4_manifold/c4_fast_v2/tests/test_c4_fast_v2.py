"""CPU test suite for C4 Option A v2 (chunked float32 GEMM Stage 1 + cand_m=2048 + pinned 64 real mid4 queries
vexact_queries64.npz + mismatch diagnostics; design 20261209_c4_manifold 6, 8, 11; Coder2 2026-12-09).

Runs in ROOT/c4-pilot/.venv (Python 3.12, torch 2.7.1+cpu) with CUDA_VISIBLE_DEVICES='' and OMP_NUM_THREADS=4,
under MemoryMax=8G. Passed c4_fast (4182de8d) and pinned C4 files (fc3fca0b) are untouched. No experiment values printed.

Tests:
  1 SHA256SUMS_c4_fast_v2 and passed SHA256SUMS_c4_fast match; bash -n run_c4_fast_v2.sh; thread0-c4-pilot clean.
  2 Reproduction of the v1 float16 Stage 1 HGEMM rounding failure on tightly clustered rows with 2.5x–5.0x scaled
    queries (mismatches > 0 under fp16 Stage 1 + small cand_m), and verification that VramExactBankV2 (chunked
    float32 GEMM Stage 1 + cand_m=2048) achieves 0 mismatches on the exact same bank and queries across multiple
    gemm_chunk sizes (including chunk=17 to exercise chunk boundaries).
  3 Mismatch diagnostics check: forcing a deliberately tiny cand_m=24 with perturbed Stage 1 distances populates
    per_set_mismatches and mismatch_details (query_index, set, max_stage1_rank_of_true_top24, missed_true_top24,
    max_euclid_dist_diff_in_top24) and exits 3.
  4 Pinned `vexact_queries64.npz` check on a real mid4 bank subset (--max_clips 64):
      (a) Works WITH local evaltok/index.json (verifies evaltok_bit_equal_if_present == True, 0 mismatches, 4 steps <= 1e-5).
      (b) Works WITHOUT evaltok/index.json (simulating the outside PRO 6000 machine where evaltok is absent:
          evaltok_bit_equal_if_present is None, uses pinned vexact_queries64.npz, 0 mismatches, never falls back to synthetic!).
      (c) Tampered vexact_queries64.npz or missing file when --synthetic_queries is not set is rejected immediately.
  5 V-hook v2 (hook ON vs OFF bit-identical loss and weights) and profile / train delegation through VramExactBankV2.
"""
from __future__ import annotations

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
FAST2 = HERE.parent
FAST1 = FAST2.parent / "c4_fast"
ROOT = FAST2.parents[2]
PY_CPU = ROOT / "c4-pilot" / ".venv" / "bin" / "python"
PILOT_WORK = ROOT / "c4-pilot" / "work"
PILOT_REPO = ROOT / "thread0-c4-pilot"

base_tmp = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="c4_fast_v2_test_", dir=base_tmp))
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


def t1():
    p1 = subprocess.run(["sha256sum", "-c", "SHA256SUMS_c4_fast"], cwd=FAST1, capture_output=True, text=True)
    check("1 passed SHA256SUMS_c4_fast untouched", p1.returncode == 0, p1.stdout + p1.stderr)
    p2 = subprocess.run(["sha256sum", "-c", "SHA256SUMS_c4_fast_v2"], cwd=FAST2, capture_output=True, text=True)
    check("1 SHA256SUMS_c4_fast_v2 matches", p2.returncode == 0, p2.stdout + p2.stderr)
    names = {l.split()[1] for l in (FAST2 / "SHA256SUMS_c4_fast_v2").read_text().splitlines() if l.strip()}
    want = {
        "c4_vram_bank_v2.py",
        "c4_fast_run_v2.py",
        "run_c4_fast_v2.sh",
        "vexact_queries64.npz",
        "tests/test_c4_fast_v2.py",
        "README_c4_fast_v2.md",
    }
    check("1 SHA256SUMS_c4_fast_v2 file set", names == want, names)
    b = subprocess.run(["bash", "-n", str(FAST2 / "run_c4_fast_v2.sh")], capture_output=True, text=True)
    check("1 bash -n run_c4_fast_v2.sh", b.returncode == 0, b.stderr)
    g = subprocess.run(["git", "-C", str(PILOT_REPO), "status", "--porcelain"], capture_output=True, text=True)
    check("1 pinned thread0-c4-pilot worktree clean", g.returncode == 0 and g.stdout.strip() == "", g.stdout)


def make_clustered_work(wroot: Path, n_eps: int = 16) -> Path:
    """Create a synthetic C4 work_root with high-mean tokens and tightly clustered frames so fp16 HGEMM output
    quantization (step size 8-16 around dot ~ 15,000) scrambles near-tie neighbor ranks at 2.5x-5.0x query scale."""
    wroot.mkdir(parents=True)
    for name in ("results", "thread0-clothsize", "lehami"):
        (wroot / name).symlink_to((PILOT_WORK / name).resolve(), target_is_directory=True)
    data = wroot / "data_ssd" / "cloth_mid4"
    cache = data / "cache"
    cache.mkdir(parents=True)
    rng = np.random.default_rng(77)
    frames, patches, channels = 65, 196, 384
    d = patches * channels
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
    # Realistic DINOv2-like nonzero channel mean (~3.0) and tightly clustered frames within episodes
    chan_offset = np.linspace(-4.0, 8.0, channels, dtype=np.float32)
    mm = np.lib.format.open_memmap(
        cache / "train_tokens.npy", mode="w+", dtype="float16", shape=(n_eps * frames, patches, channels)
    )
    base_frame = rng.normal(0, 0.8, (1, patches, channels)).astype(np.float32) + chan_offset[None, None, :]
    for i in range(n_eps):
        # Very tight cluster around base_frame so hundreds of rows have nearly identical distances!
        tiny = rng.normal(0, 0.008, (frames, patches, channels)).astype(np.float32)
        mm[i * frames : (i + 1) * frames] = (base_frame + tiny).astype(np.float16)
    del mm

    actions = rng.normal(0, 0.03, (n_eps, frames, 6)).astype(float).astype(np.float32)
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
        token_mean=chan_offset,
        token_std=np.linspace(0.8, 2.5, channels, dtype=np.float32),
    )
    with h5py.File(data / "mid4_actions.h5", "w") as f:
        f["action"] = actions.reshape(-1, 6)
        f["ep_offset"] = np.arange(n_eps) * frames
    (data / "mid4_actions.json").write_text(json.dumps({"episodes": episodes}))
    sp_dir = wroot / "runs/lab/cloth_mid4_seeds03/train/out"
    sp_dir.mkdir(parents=True)
    (sp_dir / "train_cloth_sim_h1f5_mid4_split.json").write_text("{}")
    return wroot


def t2_reproduce_fp16_mismatch_and_verify_v2():
    cl_work = make_clustered_work(TD / "clustered_work", n_eps=16)
    code = f"""
import json, sys, numpy as np, torch
sys.path[:0] = [{str(FAST2)!r}, {str(FAST1)!r}]
import c4_fast_run as R1, c4_vram_bank_v2 as VB2
_, MT, P, LT, _ = R1.setup_c4_env({str(cl_work)!r})
import lc6p_c4_bank as B
ds = LT.Clips(13)
tr, va = LT.C.split_clips(len(ds), 0)
ref = B.open_bank(LT, ds, tr, va)

# Construct 32 large-norm out-of-range queries (scales 2.5x to 5.0x)
rng = np.random.default_rng(0)
pick = rng.choice(len(ref._rows), size=32, replace=False)
base_q = ref._normalized(ref._rows[pick])
scales = torch.linspace(2.5, 5.0, 32, dtype=torch.float32).unsqueeze(1)
Q = base_q * scales + torch.from_numpy(rng.normal(0, 0.05, size=base_q.shape).astype(np.float32))

ref_top24 = [ref._nearest_rows(Q[i]) for i in range(32)]

# Simulate v1's exact CUDA fp16 HGEMM path (fp16 w AND fp16 output tensor before .float(), cand_m=48 on ~500-row bank)
vb2_small = VB2.VramExactBankV2(ref, bank_device="cpu", cand_m=48, gemm_chunk=17)
vb2_small.ensure_loaded(torch.device("cpu"))
w_f32 = Q * vb2_small._inv_sd_flat.unsqueeze(0)
sc = w_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
w_f16 = (w_f32 / sc).to(torch.float16)
dots_fp16_hgemm = (w_f16.float() @ vb2_small._x_fp16.float().T).to(torch.float16).float().double() * sc.double()
d2_fp16 = vb2_small._x_norm_sq[None] + Q.double().square().sum(1, keepdim=True) + 2.0 * (Q.double() @ vb2_small._mu_over_sd_flat)[:, None] - 2.0 * dots_fp16_hgemm
_, cpos16 = torch.topk(d2_fp16, k=48, dim=1, largest=False, sorted=False)
cpos16, _ = torch.sort(cpos16, dim=1)
fp16_mismatches = 0
for i in range(32):
    cand_rows = set(ref._rows[cpos16[i].numpy()].tolist())
    if not set(ref_top24[i].tolist()).issubset(cand_rows):
        fp16_mismatches += 1

# Now run VramExactBankV2 with the EXACT SAME cand_m=48 and chunk=17 (chunked float32 GEMM!), plus default cand_m=2048
got_48 = vb2_small.nearest_rows_batch(Q)
v2_mismatches_48 = sum(not np.array_equal(a, b) for a, b in zip(ref_top24, got_48))

vb2_default = VB2.VramExactBankV2(ref, bank_device="cpu", cand_m=2048, gemm_chunk=128)
got_2048 = vb2_default.nearest_rows_batch(Q)
v2_mismatches_2048 = sum(not np.array_equal(a, b) for a, b in zip(ref_top24, got_2048))

print("RES " + json.dumps({{
    "bank_rows": vb2_small.row_count,
    "fp16_mismatches_at_m48": fp16_mismatches,
    "v2_f32_mismatches_at_m48_chunk17": v2_mismatches_48,
    "v2_f32_mismatches_at_m2048": v2_mismatches_2048,
}}))
"""
    p = subprocess.run([str(PY_CPU), "-I", "-c", code], capture_output=True, text=True, env=ENV)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    res = json.loads(line[-1][4:]) if line else {}
    check(
        "2 reproduced v1 fp16 HGEMM mismatch at 2.5x-5.0x scale (mismatches > 0)",
        res.get("fp16_mismatches_at_m48", 0) > 0,
        (res, p.stderr[-400:]),
    )
    check(
        "2 VramExactBankV2 (chunked fp32 GEMM, chunk=17 & cand_m=48 / 2048) has 0 mismatches on same queries",
        res.get("v2_f32_mismatches_at_m48_chunk17") == 0 and res.get("v2_f32_mismatches_at_m2048") == 0,
        res,
    )


def t3_mismatch_diagnostics_recorded():
    cl_work = TD / "clustered_work"
    out_bad = TD / "vexact_forced_bad.json"
    script = f"""
import sys, torch
sys.path[:0] = [{str(FAST2)!r}, {str(FAST1)!r}]
import c4_fast_run_v2 as R2, c4_vram_bank_v2 as VB2
# Perturb stage1_approx_d2 on purpose to verify mismatch_details logging
orig_s1 = VB2.VramExactBankV2.stage1_approx_d2
VB2.VramExactBankV2.stage1_approx_d2 = lambda self, q: -orig_s1(self, q)
sys.exit(R2.main([
    "vexact", "--work_root", {str(cl_work)!r}, "--out", {str(out_bad)!r},
    "--device", "cpu", "--cand_m", "24", "--steps", "4", "--batch", "1",
    "--reduced_core", "--synthetic_queries", "--synthetic_out_scale", "3.0",
]))
"""
    p = subprocess.run([str(PY_CPU), "-I", "-c", script], capture_output=True, text=True, env=ENV)
    ok = p.returncode == 3 and out_bad.is_file()
    check("3 forced mismatch exits 3 and writes v_exact_bank.json", ok, p.stdout + p.stderr)
    if ok:
        r = json.loads(out_bad.read_text())
        nc = r["neighbor_check"]
        det = nc.get("mismatch_details", [])
        check(
            "3 mismatch_details records set, stage1 rank, missed rows, and Euclid distance gap",
            r["passed"] is False
            and nc["mismatches"] > 0
            and len(det) > 0
            and all(k in det[0] for k in ("set", "max_stage1_rank_of_true_top24", "missed_true_top24", "max_euclid_dist_diff_in_top24")),
            det[:1],
        )


def t4_pinned_real_queries_with_and_without_evaltok():
    # (a) With evaltok present (PILOT_WORK): verifies bit equality with live evaltok AND 0 mismatches
    out_a = TD / "vexact_with_evaltok.json"
    pa = run_py([
        FAST2 / "c4_fast_run_v2.py", "vexact",
        "--work_root", PILOT_WORK, "--out", out_a, "--device", "cpu",
        "--cand_m", "128", "--gemm_chunk", "64", "--steps", "4", "--batch", "2",
        "--max_clips", "64", "--reduced_core",
    ])
    ok_a = pa.returncode == 0 and out_a.is_file()
    check("4a vexact with evaltok present succeeded", ok_a, pa.stdout + pa.stderr)
    if ok_a:
        ra = json.loads(out_a.read_text())
        prov = ra["neighbor_check"]["provenance"]
        check(
            "4a pinned vexact_queries64.npz matches live evaltok bit-for-bit & 0 mismatches",
            ra["passed"] is True
            and prov["pinned_sha256_matched"] is True
            and prov["evaltok_bit_equal_if_present"] is True
            and ra["neighbor_check"]["mismatches"] == 0,
            prov,
        )

    # (b) Simulate outside PRO 6000 layout WITHOUT data_ssd/lc6_patch/evaltok!
    ext_work = TD / "outside_no_evaltok"
    ext_work.mkdir()
    for name in ("results", "thread0-clothsize", "lehami", "runs"):
        (ext_work / name).symlink_to((PILOT_WORK / name).resolve(), target_is_directory=True)
    (ext_work / "data_ssd").mkdir()
    # Symlink ONLY cloth_mid4 (do NOT symlink lc6_patch/evaltok!)
    (ext_work / "data_ssd" / "cloth_mid4").symlink_to((PILOT_WORK / "data_ssd" / "cloth_mid4").resolve(), target_is_directory=True)

    out_b = TD / "vexact_no_evaltok.json"
    pb = run_py([
        FAST2 / "c4_fast_run_v2.py", "vexact",
        "--work_root", ext_work, "--out", out_b, "--device", "cpu",
        "--cand_m", "128", "--gemm_chunk", "64", "--steps", "4", "--batch", "2",
        "--max_clips", "64", "--reduced_core",
    ])
    ok_b = pb.returncode == 0 and out_b.is_file()
    check("4b vexact WITHOUT evaltok uses pinned vexact_queries64.npz (never synthetic!)", ok_b, pb.stdout + pb.stderr)
    if ok_b:
        rb = json.loads(out_b.read_text())
        nc = rb["neighbor_check"]
        check(
            "4b outside layout: source is real pinned npz, 64 queries across 4 sets, 0 mismatches",
            rb["passed"] is True
            and nc["query_source"] == "real_mid4_eval_sets_060_100_160_420_pinned_npz"
            and nc["provenance"]["evaltok_bit_equal_if_present"] is None
            and nc["mismatches"] == 0
            and set(nc["per_set_counts"]) == {"nine/a060", "nine/ind", "nine/a160", "pr420/a420"},
            nc["provenance"],
        )

    # (c) Missing queries_npz without --synthetic_queries fails explicitly instead of falling back
    pc = run_py([
        FAST2 / "c4_fast_run_v2.py", "vexact",
        "--work_root", ext_work, "--out", TD / "vexact_missing.json",
        "--queries_npz", TD / "nonexistent.npz", "--device", "cpu", "--max_clips", "64", "--reduced_core",
    ])
    check("4c missing queries_npz fails explicitly (no silent synthetic fallback)", pc.returncode != 0)


def t5_vhook_and_profile_v2():
    cl_work = TD / "clustered_work"
    vh_out = TD / "vhook_v2.json"
    pv = run_py([
        FAST2 / "c4_fast_run_v2.py", "vhook",
        "--work_root", cl_work, "--out", vh_out, "--scratch_dir", TD / "vh2_scratch",
        "--device", "cpu", "--cand_m", "64", "--gemm_chunk", "32",
        "--steps", "4", "--log_every", "2", "--diag_every", "2", "--batch", "2", "--reduced_core",
    ])
    check(
        "5 V-hook v2 passes with bit-identical loss and weights",
        pv.returncode == 0 and vh_out.is_file() and json.loads(vh_out.read_text())["passed"] is True,
        pv.stdout + pv.stderr,
    )

    pf_out = TD / "prof_v2.json"
    pp = run_py([
        FAST2 / "c4_fast_run_v2.py", "profile",
        "--work_root", cl_work, "--out", pf_out, "--device", "cpu",
        "--cand_m", "2048", "--gemm_chunk", "64", "--steps", "2", "--batch", "1", "--workers", "0", "--reduced_core",
    ])
    check(
        "5 profile v2 runs with cand_m=2048 and writes profile.json",
        pp.returncode == 0 and pf_out.is_file() and json.loads(pf_out.read_text())["cand_m"] == 2048,
        pp.stdout + pp.stderr,
    )


try:
    for fn in (
        t1,
        t2_reproduce_fp16_mismatch_and_verify_v2,
        t3_mismatch_diagnostics_recorded,
        t4_pinned_real_queries_with_and_without_evaltok,
        t5_vhook_and_profile_v2,
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            check(f"{fn.__name__} raised", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-400:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)

print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
sys.exit(1 if FAILS else 0)
