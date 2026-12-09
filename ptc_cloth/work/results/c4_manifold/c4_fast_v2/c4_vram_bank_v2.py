"""Exact GPU VRAM bank v2 for C4 (Option A; design results/lab/design/20261209_c4_manifold/design.md 11, Lab & Designer 2026-12-09; Coder2).

Passed files in results/c4_manifold/c4_fast/ (SHA256SUMS_c4_fast 4182de8d) and pinned C4 files (thread0-c4-pilot fc3fca0b)
are untouched.

Why v2 over c4_vram_bank.py (v1):
  In v1, Stage 1 evaluated (w_f16 @ _x_fp16.T) in float16, whose float16 output tensor quantizes dot products around
  ~10,000 in steps of 8.0 (~50-150 error in squared distance d^2 on 2.5x out-of-range queries), pushing boundary top-24
  neighbors past cand_m=512 on the full 145,275-row bank (2/64 mismatches on PRO 6000 synthetic out_scaled check).

Fix in v2:
  1. Stage 1 computes exact float32 GEMM (TF32 disabled) in bounded row chunks (`chunk_rows = 8192` default, ~2.3 GiB
     temporary float32 buffer on GPU, ~15-20 ms across 145,275 rows on PRO 6000 / G4):
       dots[:, s:e] = (w_f32 @ self._x_fp16[s:e].float().T).double()
     eliminating BOTH float16 query quantization AND float16 output tensor rounding/overflow (~1000x smaller d^2 error).
  2. Default candidate pool raised 4x from 512 to `DEFAULT_CAND_M = 2048` (85x the 24 neighbors).
  3. Exposes `stage1_approx_d2(queries)` for mismatch diagnostics (recording exact Stage 1 rank and d^2 gap if any
     mismatch ever occurs).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import torch

FAST_V1 = Path(__file__).resolve().parents[1] / "c4_fast"
if str(FAST_V1) not in sys.path:
    sys.path.insert(0, str(FAST_V1))
import c4_vram_bank as V1  # noqa: E402  (passed, unchanged)

_ORIG_V1_INSTALL = V1.install_fast_c4


DEFAULT_CAND_M = 2048
DEFAULT_GEMM_CHUNK = 8192


class VramExactBankV2(V1.VramExactBank):
    """Subclasses V1.VramExactBank: keeps resident float16 storage (~20.37 GiB) and exact Stage 2 verification,
    replacing Stage 1 with chunked float32 GEMM (TF32 off) and cand_m = 2048."""

    def __init__(self, base_bank, *, bank_device=None, cand_m: int = DEFAULT_CAND_M,
                 gemm_chunk: int = DEFAULT_GEMM_CHUNK):
        super().__init__(base_bank, bank_device=bank_device, cand_m=cand_m)
        if isinstance(gemm_chunk, bool) or not isinstance(gemm_chunk, int) or gemm_chunk < 1:
            raise ValueError("gemm_chunk must be a positive integer")
        self._gemm_chunk = gemm_chunk

    @torch.no_grad()
    def stage1_approx_d2(self, queries: torch.Tensor) -> torch.Tensor:
        """Compute Stage 1 squared Euclidean distances [B, N] in float64 via chunked float32 GEMM on resident fp16 bank."""
        d = self._base._dimension
        if (not isinstance(queries, torch.Tensor) or queries.ndim != 2 or queries.shape[1] != d
                or queries.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(queries).all())):
            raise ValueError("queries must be finite float32/float64 [B, D]")
        self._base._assert_unchanged()
        self.ensure_loaded(queries.device)
        dev = self._resident_dev
        b = queries.shape[0]
        n = len(self._base._rows)

        q_dev = queries.detach().to(device=dev)
        q_f64 = q_dev.double()
        q_sq = q_f64.square().sum(dim=1, keepdim=True)                           # [B, 1]
        bias_term = 2.0 * (q_f64 @ self._mu_over_sd_flat).unsqueeze(1)           # [B, 1]
        w_f32 = q_dev.float() * self._inv_sd_flat.unsqueeze(0)                   # [B, D] float32

        dots = torch.empty((b, n), dtype=torch.float64, device=dev)
        step = self._gemm_chunk
        for s in range(0, n, step):
            e = min(s + step, n)
            # Exact float32 cast of chunk [chunk, D] (~2.3 GiB at 8192 x 75264) -> float32 GEMM (TF32 disabled)
            x_chunk_f32 = self._x_fp16[s:e].float()
            dots[:, s:e] = torch.matmul(w_f32, x_chunk_f32.T).double()
            del x_chunk_f32

        return self._x_norm_sq.unsqueeze(0) + q_sq + bias_term - 2.0 * dots      # [B, N] float64

    @torch.no_grad()
    def nearest_rows_batch(self, queries: torch.Tensor):
        """queries [B, D] float32/float64 -> list of B numpy int64 arrays of shape (24,) matching _NativeCacheBank._nearest_rows."""
        approx_d2 = self.stage1_approx_d2(queries)
        dev = self._resident_dev
        d = self._base._dimension
        b = queries.shape[0]
        n = len(self._base._rows)
        k_keep = 24
        m = min(self._cand_m, n)
        q_dev = queries.detach().to(device=dev)

        if m == n:
            cand_pos = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(0).expand(b, n)
        else:
            _, cand_pos = torch.topk(approx_d2, k=m, dim=1, largest=False, sorted=False)
            # Sort candidate positions ascending so global cache rows are strictly ascending (exact tie-break rule!)
            cand_pos, _ = torch.sort(cand_pos, dim=1)

        # Stage 2: exact normalization + direct Euclidean cdist (donot_use_mm_for_euclid_dist) + stable tie-break
        p_cnt, c_cnt = self._p_cnt, self._c_cnt
        out_rows = []
        base_rows = self._base._rows
        for i in range(b):
            pos_i = cand_pos[i]
            raw_i = self._x_fp16[pos_i].view(m, p_cnt, c_cnt)
            states_i = ((raw_i.float() - self._mu_dev) / self._sd_dev).reshape(m, d).to(dtype=q_dev.dtype)
            dists_i = torch.cdist(q_dev[i:i + 1], states_i, compute_mode="donot_use_mm_for_euclid_dist")[0]
            if not bool(torch.isfinite(dists_i).all()):
                raise ValueError("C4 selected TRAIN rows have nonfinite direct distances")
            keep = torch.argsort(dists_i, stable=True)[:k_keep].cpu().numpy()
            pos_cpu = pos_i.cpu().numpy()
            out_rows.append(base_rows[pos_cpu[keep]])
        self._base._assert_unchanged()
        return out_rows


def install_fast_c4_v2(bank_device=None, cand_m: int = DEFAULT_CAND_M, gemm_chunk: int = DEFAULT_GEMM_CHUNK):
    """Install VramExactBankV2 and batched rollout into loaded lc6p_c4 / scene_physics modules in memory.
    Because VramExactBankV2 subclasses V1.VramExactBank, V1's batched_rollout isinstance check works seamlessly."""
    import lc6p_c4
    import lc6p_c4_bank as orig_bank_mod

    state = _ORIG_V1_INSTALL(bank_device=bank_device, cand_m=cand_m)
    state["cand_m"] = cand_m
    state["gemm_chunk"] = gemm_chunk

    def fast_open_bank_v2(native, ds, train_indices, all_val_indices):
        base = orig_bank_mod.open_bank(native, ds, train_indices, all_val_indices)
        vb = VramExactBankV2(base, bank_device=bank_device, cand_m=cand_m, gemm_chunk=gemm_chunk)
        state["active_bank"] = vb
        return vb

    lc6p_c4.open_bank = fast_open_bank_v2
    return state
