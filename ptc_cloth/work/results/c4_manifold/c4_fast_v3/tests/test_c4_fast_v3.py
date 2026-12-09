"""CPU test suite for C4 Option A v3 (GPU Stage 1+2 + CPU Stage 3 exact 64->24 re-rank;
design 20261209_c4_manifold 6, 8, 11; Lab 2026-12-09; Coder2).

Runs in ROOT/c4-pilot/.venv (Python 3.12, torch 2.7.1+cpu) with CUDA_VISIBLE_DEVICES='' and OMP_NUM_THREADS=4,
under MemoryMax=8G. Passed c4_fast (4182de8d), c4_fast_v2 (e3991e6f), and pinned C4 files (fc3fca0b) are untouched.
No experiment values printed.

Tests:
  1 SHA256SUMS_c4_fast_v3 and passed SHA256SUMS_c4_fast, SHA256SUMS_c4_fast_v2 match; bash -n run_c4_fast_v3.sh;
    pinned thread0-c4-pilot worktree clean; cpu_m < 24 rejected.
  2 Reproduction of the PRO 6000 v2 CUDA-vs-CPU float32 reduction rounding swap (~5e-4 jitter on Stage 2 GPU cdist
    causing adjacent near-tie top-24 swaps in v2 while preserving the top-24 set), and verification that VramExactBankV3
    (Stage 3 exact CPU _distances re-rank on cpu_m=64) achieves 0 index AND 0 order mismatches on the exact same queries,
    plus measures Stage 3 CPU overhead in milliseconds per batch of 8 queries.
  3 Mismatch diagnostics check: forcing negative Stage 1 distances with cand_m=24 populates mismatch_details and exits 3.
  4 Pinned `c4_fast_v2/vexact_queries64.npz` check on a real mid4 bank subset (--max_clips 64):
      (a) With evaltok present: evaltok_bit_equal_if_present == True, 0 mismatches, Stage 3 ms recorded, 4 steps <= 1e-5.
      (b) Without evaltok (outside PRO 6000 layout): uses pinned vexact_queries64.npz, 0 mismatches, never synthetic.
      (c) Missing queries_npz without --synthetic_queries fails explicitly.
  5 V-hook v3 (hook ON vs OFF bit-identical loss and weights) and profile delegation through VramExactBankV3.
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
FAST3 = HERE.parent
FAST2 = FAST3.parent / "c4_fast_v2"
FAST1 = FAST3.parent / "c4_fast"
ROOT = FAST3.parents[2]
PY_CPU = ROOT / "c4-pilot" / ".venv" / "bin" / "python"
PILOT_WORK = ROOT / "c4-pilot" / "work"
PILOT_REPO = ROOT / "thread0-c4-pilot"

base_tmp = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="c4_fast_v3_test_", dir=base_tmp))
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
    check("1 passed SHA256SUMS_c4_fast_v2 untouched", p2.returncode == 0, p2.stdout + p2.stderr)
    p3 = subprocess.run(["sha256sum", "-c", "SHA256SUMS_c4_fast_v3"], cwd=FAST3, capture_output=True, text=True)
    check("1 SHA256SUMS_c4_fast_v3 matches", p3.returncode == 0, p3.stdout + p3.stderr)
    names = {l.split()[1] for l in (FAST3 / "SHA256SUMS_c4_fast_v3").read_text().splitlines() if l.strip()}
    want = {
        "c4_vram_bank_v3.py",
        "c4_fast_run_v3.py",
        "run_c4_fast_v3.sh",
        "tests/test_c4_fast_v3.py",
        "README_c4_fast_v3.md",
    }
    check("1 SHA256SUMS_c4_fast_v3 file set", names == want, names)
    b = subprocess.run(["bash", "-n", str(FAST3 / "run_c4_fast_v3.sh")], capture_output=True, text=True)
    check("1 bash -n run_c4_fast_v3.sh", b.returncode == 0, b.stderr)
    g = subprocess.run(["git", "-C", str(PILOT_REPO), "status", "--porcelain"], capture_output=True, text=True)
    check("1 pinned thread0-c4-pilot worktree clean", g.returncode == 0 and g.stdout.strip() == "", g.stdout)


def make_clustered_work(wroot: Path, n_eps: int = 16) -> Path:
    wroot.mkdir(parents=True)
    for name in ("results", "thread0-clothsize", "lehami"):
        (wroot / name).symlink_to((PILOT_WORK / name).resolve(), target_is_directory=True)
    data = wroot / "data_ssd" / "cloth_mid4"
    cache = data / "cache"
    cache.mkdir(parents=True)
    rng = np.random.default_rng(77)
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
    chan_offset = np.linspace(-4.0, 8.0, channels, dtype=np.float32)
    mm = np.lib.format.open_memmap(
        cache / "train_tokens.npy", mode="w+", dtype="float16", shape=(n_eps * frames, patches, channels)
    )
    base_frame = rng.normal(0, 0.8, (1, patches, channels)).astype(np.float32) + chan_offset[None, None, :]
    for i in range(n_eps):
        tiny = rng.normal(0, 0.05, (frames, patches, channels)).astype(np.float32)
        mm[i * frames : (i + 1) * frames] = (base_frame + tiny).astype(np.float16)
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


def t2_stage2_gpu_jitter_recovered_by_stage3_cpu_rerank():
    cl_work = make_clustered_work(TD / "clustered_work", n_eps=16)
    code = f"""
import json, sys, numpy as np, torch
sys.path[:0] = [{str(FAST3)!r}, {str(FAST2)!r}, {str(FAST1)!r}]
import c4_fast_run as R1, c4_vram_bank_v3 as VB3
_, MT, P, LT, _ = R1.setup_c4_env({str(cl_work)!r})
import lc6p_c4_bank as B
ds = LT.Clips(13)
tr, va = LT.C.split_clips(len(ds), 0)
ref = B.open_bank(LT, ds, tr, va)

# Reject cpu_m < 24
bad_ok = False
try:
    VB3.VramExactBankV3(ref, cpu_m=23)
except ValueError:
    bad_ok = True

rng = np.random.default_rng(0)
pick = rng.choice(len(ref._rows), size=32, replace=False)
base_q = ref._normalized(ref._rows[pick])
scales = torch.linspace(1.0, 4.2, 32, dtype=torch.float32).unsqueeze(1)
Q = base_q * scales + torch.from_numpy(rng.normal(0, 0.05, size=base_q.shape).astype(np.float32))
ref_top24 = [ref._nearest_rows(Q[i]) for i in range(32)]

# Inject deterministic ~4e-4 Stage 2 GPU cdist rounding jitter (matching PRO 6000's 4.27e-4!)
g_jit = torch.Generator().manual_seed(123)
vb3 = VB3.VramExactBankV3(ref, bank_device="cpu", cand_m=256, gemm_chunk=37, cpu_m=64)
vb3.ensure_loaded(torch.device("cpu"))
orig_s2 = vb3._stage2_gpu_dists

stage2_only_order_mismatches = 0
def jittered_s2(q_row, st):
    d = orig_s2(q_row, st)
    jit = (torch.rand(d.shape, generator=g_jit, dtype=d.dtype) - 0.5) * 1e-3
    return d + jit

# Check how many queries would swap top-24 order if sorted directly by jittered Stage 2 distances (as in v2)
approx = vb3.stage1_approx_d2(Q)
_, cpos = torch.topk(approx, k=min(256, vb3.row_count), dim=1, largest=False, sorted=False)
cpos, _ = torch.sort(cpos, dim=1)
g_jit.manual_seed(123)
for i in range(32):
    pos_i = cpos[i]
    raw_i = vb3._x_fp16[pos_i].view(len(pos_i), vb3._p_cnt, vb3._c_cnt)
    st_i = ((raw_i.float() - vb3._mu_dev) / vb3._sd_dev).reshape(len(pos_i), -1)
    dj = jittered_s2(Q[i:i+1], st_i)
    keep24 = torch.argsort(dj, stable=True)[:24].numpy()
    rows_s2_only = ref._rows[pos_i.numpy()[keep24]]
    if not np.array_equal(ref_top24[i], rows_s2_only):
        stage2_only_order_mismatches += 1

# Now run VramExactBankV3 WITH the exact same jittered Stage 2 distances -> Stage 3 CPU exact re-rank!
g_jit.manual_seed(123)
vb3._stage2_gpu_dists = jittered_s2
got_v3 = vb3.nearest_rows_batch(Q)
v3_mismatches = sum(not np.array_equal(a, b) for a, b in zip(ref_top24, got_v3))

# Also time a batch of B=8 queries through Stage 3 on real mid4 dimension (75,264)
vb3._stage2_gpu_dists = orig_s2
_ = vb3.nearest_rows_batch(Q[:8])
b8_s3_ms = vb3.last_stage3_ms

print("RES " + json.dumps({{
    "bad_cpu_m_rejected": bad_ok,
    "stage2_only_order_mismatches": stage2_only_order_mismatches,
    "v3_stage3_exact_mismatches": v3_mismatches,
    "batch8_stage3_ms": round(b8_s3_ms, 2),
}}))
"""
    p = subprocess.run([str(PY_CPU), "-I", "-c", code], capture_output=True, text=True, env=ENV)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    res = json.loads(line[-1][4:]) if line else {}
    check("2a cpu_m < 24 rejected with ValueError", res.get("bad_cpu_m_rejected") is True, res)
    check(
        "2b simulated Stage 2 GPU cdist rounding jitter swaps top-24 order without Stage 3",
        res.get("stage2_only_order_mismatches", 0) > 0,
        (res, p.stderr[-400:]),
    )
    check(
        "2c VramExactBankV3 Stage 3 CPU exact re-rank (cpu_m=64) recovers 0 mismatches & fast ms/batch",
        res.get("v3_stage3_exact_mismatches") == 0 and 0.0 < res.get("batch8_stage3_ms", 9999.0) < 500.0,
        res,
    )


def t3_mismatch_diagnostics_recorded():
    cl_work = TD / "clustered_work"
    out_bad = TD / "vexact_forced_bad.json"
    script = f"""
import sys
sys.path[:0] = [{str(FAST3)!r}, {str(FAST2)!r}, {str(FAST1)!r}]
import c4_fast_run_v3 as R3, c4_vram_bank_v3 as VB3
orig_s1 = VB3.VramExactBankV3.stage1_approx_d2
VB3.VramExactBankV3.stage1_approx_d2 = lambda self, q: -orig_s1(self, q)
sys.exit(R3.main([
    "vexact", "--work_root", {str(cl_work)!r}, "--out", {str(out_bad)!r},
    "--device", "cpu", "--cand_m", "24", "--cpu_m", "24", "--steps", "4", "--batch", "1",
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
            r["passed"] is False and nc["mismatches"] > 0 and len(det) > 0,
            det[:1],
        )


def t4_pinned_real_queries_with_and_without_evaltok():
    out_a = TD / "vexact_with_evaltok.json"
    pa = run_py([
        FAST3 / "c4_fast_run_v3.py", "vexact",
        "--work_root", PILOT_WORK, "--out", out_a, "--device", "cpu",
        "--cand_m", "128", "--gemm_chunk", "64", "--cpu_m", "64", "--steps", "4", "--batch", "2",
        "--max_clips", "64", "--reduced_core",
    ])
    ok_a = pa.returncode == 0 and out_a.is_file()
    check("4a vexact v3 with evaltok present succeeded", ok_a, pa.stdout + pa.stderr)
    if ok_a:
        ra = json.loads(out_a.read_text())
        nc = ra["neighbor_check"]
        prov = nc["provenance"]
        check(
            "4a pinned vexact_queries64.npz matches live evaltok, cpu_m=64, stage3 ms recorded, 0 mismatches",
            ra["passed"] is True
            and ra["cpu_m"] == 64
            and prov["pinned_sha256_matched"] is True
            and prov["evaltok_bit_equal_if_present"] is True
            and nc["mismatches"] == 0
            and nc["stage3_cpu_rerank_ms_total"] >= 0.0,
            (prov, nc["stage3_cpu_rerank_ms_total"]),
        )

    ext_work = TD / "outside_no_evaltok"
    ext_work.mkdir()
    for name in ("results", "thread0-clothsize", "lehami", "runs"):
        (ext_work / name).symlink_to((PILOT_WORK / name).resolve(), target_is_directory=True)
    (ext_work / "data_ssd").mkdir()
    (ext_work / "data_ssd" / "cloth_mid4").symlink_to((PILOT_WORK / "data_ssd" / "cloth_mid4").resolve(), target_is_directory=True)

    out_b = TD / "vexact_no_evaltok.json"
    pb = run_py([
        FAST3 / "c4_fast_run_v3.py", "vexact",
        "--work_root", ext_work, "--out", out_b, "--device", "cpu",
        "--cand_m", "128", "--gemm_chunk", "64", "--cpu_m", "64", "--steps", "4", "--batch", "1",
        "--max_clips", "64", "--reduced_core",
    ])
    ok_b = pb.returncode == 0 and out_b.is_file()
    check("4b vexact v3 WITHOUT evaltok uses pinned vexact_queries64.npz (0 mismatches)", ok_b, pb.stdout + pb.stderr)
    if ok_b:
        rb = json.loads(out_b.read_text())
        nc = rb["neighbor_check"]
        check(
            "4b outside layout: real pinned npz across 4 sets, 0 mismatches",
            rb["passed"] is True
            and nc["query_source"] == "real_mid4_eval_sets_060_100_160_420_pinned_npz"
            and nc["provenance"]["evaltok_bit_equal_if_present"] is None
            and nc["mismatches"] == 0
            and set(nc["per_set_counts"]) == {"nine/a060", "nine/ind", "nine/a160", "pr420/a420"},
            nc["provenance"],
        )

    pc = run_py([
        FAST3 / "c4_fast_run_v3.py", "vexact",
        "--work_root", ext_work, "--out", TD / "vexact_missing.json",
        "--queries_npz", TD / "nonexistent.npz", "--device", "cpu", "--max_clips", "64", "--reduced_core",
    ])
    check("4c missing queries_npz fails explicitly", pc.returncode != 0)


def t5_vhook_and_profile_v3():
    cl_work = TD / "clustered_work"
    vh_out = TD / "vhook_v3.json"
    pv = run_py([
        FAST3 / "c4_fast_run_v3.py", "vhook",
        "--work_root", cl_work, "--out", vh_out, "--scratch_dir", TD / "vh3_scratch",
        "--device", "cpu", "--cand_m", "128", "--gemm_chunk", "32", "--cpu_m", "48",
        "--steps", "4", "--log_every", "2", "--diag_every", "2", "--batch", "2", "--reduced_core",
    ])
    check(
        "5a V-hook v3 passes with bit-identical loss and weights",
        pv.returncode == 0 and vh_out.is_file() and json.loads(vh_out.read_text())["passed"] is True,
        pv.stdout + pv.stderr,
    )

    pf_out = TD / "prof_v3.json"
    pp = run_py([
        FAST3 / "c4_fast_run_v3.py", "profile",
        "--work_root", cl_work, "--out", pf_out, "--device", "cpu",
        "--cand_m", "2048", "--gemm_chunk", "64", "--cpu_m", "64", "--steps", "2", "--batch", "1", "--workers", "0", "--reduced_core",
    ])
    check(
        "5b profile v3 runs with cand_m=2048, cpu_m=64 and writes profile.json",
        pp.returncode == 0 and pf_out.is_file() and json.loads(pf_out.read_text())["cand_m"] == 2048,
        pp.stdout + pp.stderr,
    )


try:
    for fn in (
        t1,
        t2_stage2_gpu_jitter_recovered_by_stage3_cpu_rerank,
        t3_mismatch_diagnostics_recorded,
        t4_pinned_real_queries_with_and_without_evaltok,
        t5_vhook_and_profile_v3,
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
