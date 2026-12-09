"""C4 fast v3 runner: GPU Stage 1 (fp32 GEMM, cand_m=2048) -> GPU Stage 2 (cdist, cpu_m=64) -> CPU Stage 3 exact re-rank
(design results/lab/design/20261209_c4_manifold/design.md 1, 6, 8, 11; Lab 2026-12-09; Coder2).

Passed files in results/c4_manifold/c4_fast/ (4182de8d), results/c4_manifold/c4_fast_v2/ (e3991e6f), and pinned C4 files
(fc3fca0b) are untouched. Reads pinned `c4_fast_v2/vexact_queries64.npz` (sha256 `8b0df53f...`) directly without copying.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FAST_V2 = HERE.parent / "c4_fast_v2"
FAST_V1 = HERE.parent / "c4_fast"
for _p in (str(HERE), str(FAST_V2), str(FAST_V1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c4_vram_bank_v3 as VB3  # noqa: E402
import c4_fast_run_v2 as R2  # noqa: E402  (passed, unchanged)
import c4_fast_run as R1  # noqa: E402  (passed, unchanged)


PINNED_QUERIES_NPZ = R2.PINNED_QUERIES_NPZ
PINNED_QUERIES_SHA256 = R2.PINNED_QUERIES_SHA256


def cmd_vexact_v3(a) -> int:
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    tf32_rec = R1.disable_tf32()
    root, MT, P, LT, lc6p_c4 = R1.setup_c4_env(a.work_root)
    import lc6p_c4_bank as orig_bank_mod
    dev = torch.device(a.device)
    bank_dev = torch.device(a.bank_device) if a.bank_device else dev

    if a.reduced_core:
        LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)

    cfg = {"kind": "PT", "arm": "C", "seed": 0, "batch": a.batch, "clip": 13, "max_clips": a.max_clips}
    ds, tr, va, full_va = LT.training_data(cfg)
    ref_bank = orig_bank_mod.open_bank(LT, ds, tr, full_va)
    fast_bank = VB3.VramExactBankV3(
        ref_bank, bank_device=bank_dev, cand_m=a.cand_m, gemm_chunk=a.gemm_chunk, cpu_m=a.cpu_m
    )
    fast_bank.ensure_loaded(dev)

    if a.synthetic_queries:
        rng = np.random.default_rng(0)
        n_q = max(64, a.num_queries)
        pick = rng.choice(len(ref_bank._rows), size=n_q, replace=True)
        base_q = ref_bank._normalized(ref_bank._rows[pick])
        noise = torch.from_numpy(rng.normal(0, 0.05, size=base_q.shape).astype(np.float32))
        scales = torch.ones((n_q, 1), dtype=torch.float32)
        scales[n_q // 2:] = a.synthetic_out_scale
        queries = base_q * scales + noise
        q_meta = [
            {"query_index": i, "set": "in" if i < n_q // 2 else f"out_scaled_{a.synthetic_out_scale}x"}
            for i in range(n_q)
        ]
        query_source = f"synthetic_in_and_out_scaled_{a.synthetic_out_scale}x"
        provenance = {"synthetic": True, "out_scale": a.synthetic_out_scale}
    else:
        qpath = Path(a.queries_npz) if a.queries_npz else PINNED_QUERIES_NPZ
        queries, q_meta, provenance = R2.load_pinned_real_queries(P, LT, qpath)
        query_source = "real_mid4_eval_sets_060_100_160_420_pinned_npz"

    q_dev = queries.to(dev)
    approx_d2_all = fast_bank.stage1_approx_d2(q_dev)
    fast_rows = fast_bank.nearest_rows_batch(q_dev)
    stage3_ms_64q = fast_bank.last_stage3_ms

    mismatches = 0
    per_set_counts = {}
    per_set_mismatches = {}
    mismatch_details = []
    max_s1_rank_overall = 0

    base_rows_list = ref_bank._rows.tolist()
    row_to_pos = {int(r): idx for idx, r in enumerate(base_rows_list)}

    for i, m_info in enumerate(q_meta):
        s_key = m_info["set"]
        per_set_counts[s_key] = per_set_counts.get(s_key, 0) + 1
        per_set_mismatches.setdefault(s_key, 0)
        q_cpu_i = queries[i].cpu()
        r_ref = ref_bank._nearest_rows(q_cpu_i)
        r_fast = fast_rows[i]

        order_s1 = torch.argsort(approx_d2_all[i].cpu(), stable=True)
        ranks_s1 = torch.empty_like(order_s1)
        ranks_s1[order_s1] = torch.arange(len(base_rows_list))
        max_rk_i = max(int(ranks_s1[row_to_pos[int(r)]].item()) for r in r_ref)
        max_s1_rank_overall = max(max_s1_rank_overall, max_rk_i)

        if not np.array_equal(r_ref, r_fast):
            mismatches += 1
            per_set_mismatches[s_key] += 1
            if len(mismatch_details) < 16:
                mismatch_details.append({
                    **m_info,
                    **R2.diagnose_query_mismatch(ref_bank, fast_bank, q_cpu_i, r_ref, r_fast, approx_d2_all[i]),
                })

    steps = max(4, a.steps)
    std_cpu = LT.Standardize("PT", torch.device("cpu"))
    loader = LT.make_loader(ds, tr, a.batch, 0, 0, steps, 0, torch.device("cpu"))
    batches = [LT.prepare(b, torch.device("cpu"), std_cpu) for b in loader]
    assert len(batches) == steps

    def run_steps(use_fast: bool):
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(0)
        m = lc6p_c4.build(LT, 0).to(dev)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=LT.LR, weight_decay=LT.WD)
        losses = []
        b_obj = fast_bank if use_fast else ref_bank
        for s_idx, (bx, bact) in enumerate(batches):
            for g in opt.param_groups:
                g["lr"] = LT.C.lr_at("step", s_idx, 61170, LT.LR)
            bx_d, bact_d = bx.to(dev), bact.to(dev)
            out_d = lc6p_c4.loss(LT, m, bx_d, bact_d, b_obj)
            opt.zero_grad(set_to_none=True)
            out_d["loss"].backward()
            grads = {k: p.grad.detach().cpu().clone() for k, p in m.named_parameters() if p.grad is not None}
            torch.nn.utils.clip_grad_norm_(m.parameters(), LT.CLIP_NORM)
            opt.step()
            losses.append((float(out_d["loss"].detach().cpu().item()), grads))
        return losses

    ref_trace = run_steps(use_fast=False)
    VB3.install_fast_c4_v3(
        bank_device=bank_dev, cand_m=a.cand_m, gemm_chunk=a.gemm_chunk, cpu_m=a.cpu_m
    )
    fast_trace = run_steps(use_fast=True)

    max_loss_rel = 0.0
    max_grad_rel = 0.0
    for (l_ref, g_ref), (l_fast, g_fast) in zip(ref_trace, fast_trace, strict=True):
        l_rel = abs(l_fast - l_ref) / max(abs(l_ref), 1e-12)
        max_loss_rel = max(max_loss_rel, l_rel)
        num_sq = sum((g_fast[k] - g_ref[k]).double().square().sum().item() for k in g_ref)
        den_sq = sum(g_ref[k].double().square().sum().item() for k in g_ref)
        g_rel = math.sqrt(num_sq) / max(math.sqrt(den_sq), 1e-12)
        max_grad_rel = max(max_grad_rel, g_rel)

    passed = (
        len(q_meta) >= 64
        and mismatches == 0
        and steps >= 4
        and max_loss_rel <= 1e-5
        and max_grad_rel <= 1e-5
    )
    rec = {
        "check": "V-exact-bank v3 (design 11.1, GPU Stage 1+2 + CPU Stage 3 exact re-rank)",
        "passed": bool(passed),
        "cand_m": a.cand_m,
        "gemm_chunk": a.gemm_chunk,
        "cpu_m": a.cpu_m,
        "device": str(dev),
        "bank_device": str(bank_dev),
        "bank_rows": fast_bank.row_count,
        "bank_load_seconds": round(fast_bank.load_seconds, 3),
        "bank_vram_gib": round(fast_bank.bank_vram_gib, 3),
        "precision": tf32_rec,
        "neighbor_check": {
            "query_source": query_source,
            "provenance": provenance,
            "num_queries": len(q_meta),
            "per_set_counts": per_set_counts,
            "per_set_mismatches": per_set_mismatches,
            "mismatches": mismatches,
            "max_stage1_rank_of_true_top24": max_s1_rank_overall,
            "stage3_cpu_rerank_ms_total": round(stage3_ms_64q, 3),
            "stage3_cpu_rerank_ms_per_query": round(stage3_ms_64q / max(len(q_meta), 1), 3),
            "mismatch_details": mismatch_details,
            "neighbor_count": 24,
            "passed": len(q_meta) >= 64 and mismatches == 0,
        },
        "training_check": {
            "steps": steps,
            "batch": a.batch,
            "max_clips": a.max_clips,
            "reduced_core": bool(a.reduced_core),
            "max_loss_rel_diff": max_loss_rel,
            "max_grad_l2_rel_diff": max_grad_rel,
            "tolerance": 1e-5,
            "passed": steps >= 4 and max_loss_rel <= 1e-5 and max_grad_rel <= 1e-5,
        },
        "code_sha256": {
            "c4_vram_bank_v3.py": R1.sha256_file(HERE / "c4_vram_bank_v3.py"),
            "c4_fast_run_v3.py": R1.sha256_file(Path(__file__)),
            "c4_vram_bank_v2.py": R1.sha256_file(FAST_V2 / "c4_vram_bank_v2.py"),
            "c4_fast_run_v2.py": R1.sha256_file(FAST_V2 / "c4_fast_run_v2.py"),
            "c4_vram_bank.py": R1.sha256_file(FAST_V1 / "c4_vram_bank.py"),
            "c4_fast_run.py": R1.sha256_file(FAST_V1 / "c4_fast_run.py"),
        },
        "utc": R1.utc(),
    }
    R1.write_json(out, rec)
    print(
        f"V-exact-bank v3: passed={rec['passed']} source={query_source} queries={len(q_meta)} "
        f"mismatches={mismatches} max_s1_rank={max_s1_rank_overall}/{fast_bank.row_count} "
        f"stage3_ms={stage3_ms_64q:.2f} steps={steps}",
        flush=True,
    )
    return 0 if rec["passed"] else 3


def cmd_vhook_v3(a) -> int:
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    R1.disable_tf32()
    work_dir = Path(a.scratch_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    def run_arm(name: str, with_hook: bool) -> Path:
        rdir = work_dir / f"{name}_s0"
        code = f"""
import os, sys
sys.path[:0] = [{str(HERE)!r}, {str(FAST_V2)!r}, {str(FAST_V1)!r}]
import c4_fast_run as R1, c4_vram_bank_v3 as VB3
R1.disable_tf32()
root, MT, P, LT, lc6p_c4 = R1.setup_c4_env({str(a.work_root)!r})
if {bool(a.reduced_core)!r}:
    LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
holder = VB3.install_fast_c4_v3(bank_device={a.device!r}, cand_m={a.cand_m}, gemm_chunk={a.gemm_chunk}, cpu_m={a.cpu_m})
if {with_hook!r}:
    R1.install_step_hook(LT, R1.Path({str(rdir)!r}), {a.diag_every}, holder, enable_eval_sets=False)
argv = ["train", "--kind", "PT", "--arm", "C", "--c4", "--seed", "0", "--batch", "{a.batch}", "--clip", "13",
        "--steps", "61170", "--stop_after", "{a.steps}", "--log_every", "{a.log_every}", "--val_every", "0",
        "--save_every", "{a.steps}", "--workers", "0", "--device", {a.device!r}, "--max_clips", "{a.max_clips}",
        "--out", {str(rdir)!r}]
sys.exit(LT.main(argv))
"""
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"vhook_v3 {name} failed rc={p.returncode}: {p.stderr[-600:]}")
        return rdir

    try:
        off_dir = run_arm("off", False)
        on_dir = run_arm("on", True)
        off_logs = [json.loads(l) for l in (off_dir / "log.jsonl").read_text().splitlines() if l.strip()]
        on_logs = [json.loads(l) for l in (on_dir / "log.jsonl").read_text().splitlines() if l.strip()]
        keys = ("step", "lr", "loss", "pred_loss", "pos_loss", "mom_loss", "sigreg_loss", "std_p", "std_q", "grad_norm", "action_nan_in_loss_steps")
        logs_bit_equal = len(off_logs) == len(on_logs) and len(off_logs) > 0 and all(
            [r1[k] for k in keys] == [r2[k] for k in keys] for r1, r2 in zip(off_logs, on_logs)
        )
        ck_off = torch.load(off_dir / "last.pt", map_location="cpu", weights_only=False)["model"]
        ck_on = torch.load(on_dir / "last.pt", map_location="cpu", weights_only=False)["model"]
        weights_bit_equal = ck_off.keys() == ck_on.keys() and all(torch.equal(ck_off[k], ck_on[k]) for k in ck_off)
        diag_records = [json.loads(l) for l in (on_dir / "c4_diag.jsonl").read_text().splitlines() if l.strip()]
        expected_diag = a.steps // a.diag_every
        diag_ok = len(diag_records) == expected_diag and all(
            r["gamma_coord_l2"]["max"] is not None and r["dt_halving_rel_max"]["max"] is not None
            for r in diag_records
        )
    finally:
        if not a.keep_scratch:
            shutil.rmtree(work_dir, ignore_errors=True)

    passed = bool(logs_bit_equal and weights_bit_equal and diag_ok)
    rec = {
        "check": "V-hook v3 (design 8)",
        "passed": passed,
        "cand_m": a.cand_m,
        "gemm_chunk": a.gemm_chunk,
        "cpu_m": a.cpu_m,
        "steps": a.steps,
        "log_every": a.log_every,
        "diag_every": a.diag_every,
        "batch": a.batch,
        "max_clips": a.max_clips,
        "reduced_core": bool(a.reduced_core),
        "logs_bit_equal": logs_bit_equal,
        "weights_bit_equal": weights_bit_equal,
        "diag_records_written": len(diag_records),
        "diag_records_expected": expected_diag,
        "utc": R1.utc(),
    }
    R1.write_json(out, rec)
    print(f"V-hook v3: passed={passed} logs_bit_equal={logs_bit_equal} weights_bit_equal={weights_bit_equal} diag_records={len(diag_records)}", flush=True)
    return 0 if passed else 3


def delegate_with_v3_bank(fn, a):
    """Redirect R1.VB.install_fast_c4 to VB3.install_fast_c4_v3 in memory so profile and train use VramExactBankV3."""
    orig_install = R1.VB.install_fast_c4
    R1.VB.install_fast_c4 = lambda bank_device=None, cand_m=VB3.DEFAULT_CAND_M: VB3.install_fast_c4_v3(
        bank_device=bank_device,
        cand_m=cand_m,
        gemm_chunk=getattr(a, "gemm_chunk", VB3.DEFAULT_GEMM_CHUNK),
        cpu_m=getattr(a, "cpu_m", VB3.DEFAULT_CPU_M),
    )
    try:
        return fn(a)
    finally:
        R1.VB.install_fast_c4 = orig_install


def build_parser_v3() -> argparse.ArgumentParser:
    ap = R2.build_parser_v2()
    for sub_action in ap._actions:
        if isinstance(sub_action, argparse._SubParsersAction):
            for name, subp in sub_action.choices.items():
                if name in ("vexact", "vhook", "profile", "train"):
                    subp.add_argument("--cpu_m", type=int, default=VB3.DEFAULT_CPU_M)
    return ap


def main(argv=None) -> int:
    args = build_parser_v3().parse_args(argv)
    if args.cmd == "vexact":
        return cmd_vexact_v3(args)
    if args.cmd == "vhook":
        return cmd_vhook_v3(args)
    if args.cmd == "profile":
        return delegate_with_v3_bank(R1.cmd_profile, args)
    if args.cmd == "train":
        return delegate_with_v3_bank(R1.cmd_train, args)
    dispatch = {
        "pilot_rel": R1.cmd_pilot_rel,
        "vrecipe": R1.cmd_vrecipe,
        "pack": R1.cmd_pack,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
