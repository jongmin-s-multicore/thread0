"""C4 fast v2 runner: chunked float32 GEMM Stage 1 + cand_m=2048 + pinned 64 real mid4 queries vexact_queries64.npz
(design results/lab/design/20261209_c4_manifold/design.md 1, 6, 8, 11; Lab & Designer 2026-12-09; Coder2).

Passed files in results/c4_manifold/c4_fast/ (SHA256SUMS_c4_fast 4182de8d) and pinned C4 files (fc3fca0b) are untouched.

Changes over c4_fast_run.py (v1):
  1. Uses VramExactBankV2 (chunked float32 GEMM Stage 1 with TF32 disabled, default `cand_m = 2048`, `gemm_chunk = 8192`).
  2. `vexact` requires real mid4 evaluation queries by default (never silently falls back to synthetic queries unless
     explicitly passed `--synthetic_queries` for unit tests):
       - Reads `vexact_queries64.npz` (pinned sha256 `8b0df53f...`, 64 real mid4 patch-token queries: 16 each from
         nine/a060, nine/ind, nine/a160, pr420/a420; 9.64 MB, shipped alongside the code so outside machines do not
         need the multi-GB `evaltok` directory), verifies its sha256 AND verifies its `stats_sha256` against the active
         `token_stats.npz`, then standardizes with `LT.Standardize("PT", "cpu")` identically to `evaltok`.
       - If `evaltok/index.json` is ALSO present on the machine, verifies that `vexact_queries64.npz` matches the live
         `evaltok` tensors bit-for-bit.
  3. Detailed mismatch diagnostics in `v_exact_bank.json`: if any query's 24 neighbors ever differ from
     `_NativeCacheBank._nearest_rows`, records the query index, set name, episode, which reference top-24 rows were
     missed or misordered, their Stage 1 `approx_d2` rank, and the exact Euclidean distance gap.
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
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FAST_V1 = HERE.parent / "c4_fast"
for _p in (str(HERE), str(FAST_V1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c4_vram_bank_v2 as VB2  # noqa: E402
import c4_fast_run as R1  # noqa: E402  (passed, unchanged)


PINNED_QUERIES_NPZ = HERE / "vexact_queries64.npz"
PINNED_QUERIES_SHA256 = "8b0df53fde888a5b10b76f08cc1f9fb8590d36353ac819accd6c22ec64489277"


def load_pinned_real_queries(P, LT, queries_npz: Path) -> tuple[torch.Tensor, list[dict], dict]:
    """Load and authenticate the 64 real mid4 queries from vexact_queries64.npz (and cross-check evaltok if present)."""
    qpath = Path(queries_npz)
    if not qpath.is_file():
        raise SystemExit(f"V-exact-bank requires real mid4 queries file {qpath} (missing)")
    got_sha = R1.sha256_file(qpath)
    if qpath.resolve() == PINNED_QUERIES_NPZ.resolve() and got_sha != PINNED_QUERIES_SHA256:
        raise SystemExit(f"{qpath}: sha256 {got_sha} != pinned {PINNED_QUERIES_SHA256}")

    with np.load(qpath, allow_pickle=False) as z:
        raw_tokens = z["raw_tokens"]
        sets = z["sets"].tolist()
        episodes = z["episodes"].tolist()
        raw_frames = z["raw_frames"].tolist()
        ep_names = z["episode_names"].tolist()
        qmeta_hdr = json.loads(str(z["meta"]))

    if raw_tokens.shape != (64, 196, 384) or raw_tokens.dtype != np.float16:
        raise SystemExit(f"{qpath}: invalid raw_tokens shape/dtype {raw_tokens.shape} {raw_tokens.dtype}")

    active_stats_sha = R1.sha256_file(P.STATS)
    stats_match = (qmeta_hdr.get("stats_sha256") == active_stats_sha)
    if not stats_match:
        raise SystemExit(
            f"{qpath}: stats_sha256 {qmeta_hdr.get('stats_sha256')} != active token_stats.npz {active_stats_sha}"
        )

    std = LT.Standardize("PT", "cpu")
    qs = []
    meta = []
    for i in range(len(sets)):
        raw_t = torch.from_numpy(raw_tokens[i].copy())
        q = std(raw_t[None]).reshape(-1)
        qs.append(q)
        meta.append({
            "query_index": i,
            "set": str(sets[i]),
            "episode": int(episodes[i]),
            "episode_name": str(ep_names[i]),
            "raw_frame": int(raw_frames[i]),
        })
    queries = torch.stack(qs, dim=0)

    evaltok_bit_equal = None
    ev_idx = Path(P.EVTOK) / "index.json"
    if ev_idx.is_file():
        q_live, _ = R1.collect_mid4_eval_queries(P, LT, per_set=16)
        evaltok_bit_equal = bool(torch.equal(queries, q_live))
        if not evaltok_bit_equal:
            raise SystemExit("vexact_queries64.npz differs from local evaltok tensors!")

    provenance = {
        "file": str(qpath.name),
        "sha256": got_sha,
        "pinned_sha256_matched": got_sha == PINNED_QUERIES_SHA256,
        "stats_sha256_matched": stats_match,
        "evaltok_bit_equal_if_present": evaltok_bit_equal,
    }
    return queries, meta, provenance


def diagnose_query_mismatch(ref_bank, fast_bank: VB2.VramExactBankV2, q_cpu: torch.Tensor,
                            r_ref: np.ndarray, r_fast: np.ndarray, approx_d2_row: torch.Tensor) -> dict:
    """Detailed Stage 1 rank & Euclidean distance diagnostics when r_ref != r_fast."""
    base_rows = ref_bank._rows
    row_to_pos = {int(r): idx for idx, r in enumerate(base_rows.tolist())}
    order_s1 = torch.argsort(approx_d2_row.cpu(), stable=True)
    ranks_s1 = torch.empty_like(order_s1)
    ranks_s1[order_s1] = torch.arange(len(base_rows))

    ref_pos = [row_to_pos[int(r)] for r in r_ref]
    ref_s1_ranks = [int(ranks_s1[p].item()) for p in ref_pos]
    missed_from_cand = [
        {"top24_slot": k, "global_row": int(r_ref[k]), "stage1_rank": ref_s1_ranks[k]}
        for k in range(len(r_ref)) if int(r_ref[k]) not in set(r_fast.tolist())
    ]
    d_ref = ref_bank._distances(q_cpu, r_ref).tolist()
    d_fast = ref_bank._distances(q_cpu, r_fast).tolist()
    max_dist_gap = max(abs(a - b) for a, b in zip(d_ref, d_fast))
    return {
        "max_stage1_rank_of_true_top24": max(ref_s1_ranks),
        "cand_m": fast_bank._cand_m,
        "missed_true_top24_count": len(missed_from_cand),
        "missed_true_top24": missed_from_cand[:8],
        "first_differing_slot": next(k for k in range(len(r_ref)) if int(r_ref[k]) != int(r_fast[k])),
        "max_euclid_dist_diff_in_top24": float(max_dist_gap),
        "true_dist_24th_minus_1st": float(d_ref[-1] - d_ref[0]),
    }


def cmd_vexact_v2(a) -> int:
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
    fast_bank = VB2.VramExactBankV2(
        ref_bank, bank_device=bank_dev, cand_m=a.cand_m, gemm_chunk=a.gemm_chunk
    )
    fast_bank.ensure_loaded(dev)

    # Part 1: Neighbor parity across 64 real mid4 queries (or explicit synthetic_queries in unit tests)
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
        queries, q_meta, provenance = load_pinned_real_queries(P, LT, qpath)
        query_source = "real_mid4_eval_sets_060_100_160_420_pinned_npz"

    q_dev = queries.to(dev)
    approx_d2_all = fast_bank.stage1_approx_d2(q_dev)
    fast_rows = fast_bank.nearest_rows_batch(q_dev)

    mismatches = 0
    per_set_counts = {}
    per_set_mismatches = {}
    mismatch_details = []
    max_s1_rank_overall = 0

    # Compute Stage 1 rank of true top-24 for every query, and full diagnostics on any mismatch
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
                    **diagnose_query_mismatch(ref_bank, fast_bank, q_cpu_i, r_ref, r_fast, approx_d2_all[i]),
                })

    # Part 2: >= 4 training steps loss & parameter gradient parity (seed 0, same batch order)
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
    VB2.install_fast_c4_v2(bank_device=bank_dev, cand_m=a.cand_m, gemm_chunk=a.gemm_chunk)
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
        "check": "V-exact-bank v2 (design 11.1, chunked float32 GEMM Stage 1)",
        "passed": bool(passed),
        "cand_m": a.cand_m,
        "gemm_chunk": a.gemm_chunk,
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
            "c4_vram_bank_v2.py": R1.sha256_file(HERE / "c4_vram_bank_v2.py"),
            "c4_fast_run_v2.py": R1.sha256_file(Path(__file__)),
            "c4_vram_bank.py": R1.sha256_file(FAST_V1 / "c4_vram_bank.py"),
            "c4_fast_run.py": R1.sha256_file(FAST_V1 / "c4_fast_run.py"),
        },
        "utc": R1.utc(),
    }
    R1.write_json(out, rec)
    print(
        f"V-exact-bank v2: passed={rec['passed']} source={query_source} queries={len(q_meta)} "
        f"mismatches={mismatches} max_s1_rank={max_s1_rank_overall}/{fast_bank.row_count} steps={steps}",
        flush=True,
    )
    return 0 if rec["passed"] else 3


def cmd_vhook_v2(a) -> int:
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
sys.path[:0] = [{str(HERE)!r}, {str(FAST_V1)!r}]
import c4_fast_run as R1, c4_vram_bank_v2 as VB2
R1.disable_tf32()
root, MT, P, LT, lc6p_c4 = R1.setup_c4_env({str(a.work_root)!r})
if {bool(a.reduced_core)!r}:
    LT.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
holder = VB2.install_fast_c4_v2(bank_device={a.device!r}, cand_m={a.cand_m}, gemm_chunk={a.gemm_chunk})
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
            raise RuntimeError(f"vhook_v2 {name} failed rc={p.returncode}: {p.stderr[-600:]}")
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
        "check": "V-hook v2 (design 8)",
        "passed": passed,
        "cand_m": a.cand_m,
        "gemm_chunk": a.gemm_chunk,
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
    print(f"V-hook v2: passed={passed} logs_bit_equal={logs_bit_equal} weights_bit_equal={weights_bit_equal} diag_records={len(diag_records)}", flush=True)
    return 0 if passed else 3


def delegate_with_v2_bank(fn, a):
    """Redirect R1.VB.install_fast_c4 to VB2.install_fast_c4_v2 in memory so profile and train use VramExactBankV2."""
    orig_install = R1.VB.install_fast_c4
    R1.VB.install_fast_c4 = lambda bank_device=None, cand_m=VB2.DEFAULT_CAND_M: VB2.install_fast_c4_v2(
        bank_device=bank_device, cand_m=cand_m, gemm_chunk=getattr(a, "gemm_chunk", VB2.DEFAULT_GEMM_CHUNK)
    )
    try:
        return fn(a)
    finally:
        R1.VB.install_fast_c4 = orig_install


def build_parser_v2() -> argparse.ArgumentParser:
    ap = R1.build_parser()
    # Add v2 options (--queries_npz, --synthetic_out_scale, --gemm_chunk) and update default --cand_m to 2048
    for sub_action in ap._actions:
        if isinstance(sub_action, argparse._SubParsersAction):
            for name, subp in sub_action.choices.items():
                for act in subp._actions:
                    if act.dest == "cand_m":
                        act.default = VB2.DEFAULT_CAND_M
                if name in ("vexact", "vhook", "profile", "train"):
                    subp.add_argument("--gemm_chunk", type=int, default=VB2.DEFAULT_GEMM_CHUNK)
                if name == "vexact":
                    subp.add_argument("--queries_npz", default="")
                    subp.add_argument("--synthetic_out_scale", type=float, default=2.5)
    return ap


def main(argv=None) -> int:
    args = build_parser_v2().parse_args(argv)
    if args.cmd == "vexact":
        return cmd_vexact_v2(args)
    if args.cmd == "vhook":
        return cmd_vhook_v2(args)
    if args.cmd == "profile":
        return delegate_with_v2_bank(R1.cmd_profile, args)
    if args.cmd == "train":
        return delegate_with_v2_bank(R1.cmd_train, args)
    dispatch = {
        "pilot_rel": R1.cmd_pilot_rel,
        "vrecipe": R1.cmd_vrecipe,
        "pack": R1.cmd_pack,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
