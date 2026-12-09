"""Exact GPU VRAM bank v3 for C4 (Option A; design results/lab/design/20261209_c4_manifold/design.md 11; Lab 2026-12-09; Coder2).

Passed files in results/c4_manifold/c4_fast/ (SHA256SUMS_c4_fast 4182de8d), results/c4_manifold/c4_fast_v2/
(SHA256SUMS_c4_fast_v2 e3991e6f), and pinned C4 files (thread0-c4-pilot fc3fca0b) are untouched.

Why v3 over c4_vram_bank_v2.py (issue #13 comment 7548221443):
  On RTX PRO 6000 Blackwell, VramExactBankV2 recovered 100% of the true top-24 neighbor SET on all 64 real mid4 queries
  (`max_stage1_rank_of_true_top24 = 23`, `missed_true_top24_count = 0`, 4-step training loss/grad diff `0.0`), but on
  3 of 64 queries two neighbors inside the top-24 whose true Euclidean distances differed by ~2e-4–4e-4 (~1e-6 relative
  across D = 75,264 dims) swapped adjacent ranks (#19<->#20, #10<->#11) because CUDA warp-shuffle float32 sum and CPU
  AVX2 float32 pairwise sum round in different orders.

Fix in v3 (satisfies design 11.1 "24 neighbor indices AND order 100% identical" with zero design relaxation):
  - Stage 1 (GPU): chunked float32 GEMM (`gemm_chunk = 8192`, TF32 off) -> top `cand_m = 2048` ascending positions.
  - Stage 2 (GPU): direct Euclidean `cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` on the 2,048 candidates
    -> narrow to top `cpu_m = 64` (>= 24) candidates and sort their global cache row indices strictly ascending.
  - Stage 3 (CPU exact re-rank): evaluate `self._base._distances(q_cpu, cand_rows_64)` + `torch.argsort(..., stable=True)[:24]`
    on CPU for ONLY those 64 rows per query (~0.3–0.8 ms/query, ~3–6 ms per batch of 8), reproducing `_NativeCacheBank`'s
    exact CPU AVX2 float32 arithmetic and ascending global-row tie-break bit-for-bit (`mismatches = 0`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import torch

FAST_V2 = Path(__file__).resolve().parents[1] / "c4_fast_v2"
FAST_V1 = Path(__file__).resolve().parents[1] / "c4_fast"
for _p in (str(FAST_V2), str(FAST_V1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c4_vram_bank as V1  # noqa: E402  (passed, unchanged)
import c4_vram_bank_v2 as V2  # noqa: E402  (passed, unchanged)

_ORIG_V1_INSTALL = V2._ORIG_V1_INSTALL

DEFAULT_CAND_M = V2.DEFAULT_CAND_M
DEFAULT_GEMM_CHUNK = V2.DEFAULT_GEMM_CHUNK
DEFAULT_CPU_M = 64


class VramExactBankV3(V2.VramExactBankV2):
    """Three-stage exact bank: GPU fp32 GEMM (2048) -> GPU cdist (64) -> CPU _NativeCacheBank._distances (24)."""

    def __init__(self, base_bank, *, bank_device=None, cand_m: int = DEFAULT_CAND_M,
                 gemm_chunk: int = DEFAULT_GEMM_CHUNK, cpu_m: int = DEFAULT_CPU_M):
        super().__init__(base_bank, bank_device=bank_device, cand_m=cand_m, gemm_chunk=gemm_chunk)
        if isinstance(cpu_m, bool) or not isinstance(cpu_m, int) or cpu_m < 24:
            raise ValueError("cpu_m must be an integer >= 24")
        self._cpu_m = cpu_m
        self.last_stage3_ms = 0.0
        self.total_stage3_ms = 0.0
        self.total_stage3_queries = 0

    def _stage2_gpu_dists(self, q_dev_row: torch.Tensor, states_i: torch.Tensor) -> torch.Tensor:
        return torch.cdist(q_dev_row, states_i, compute_mode="donot_use_mm_for_euclid_dist")[0]

    @torch.no_grad()
    def nearest_rows_batch(self, queries: torch.Tensor):
        """queries [B, D] float32/float64 -> list of B numpy int64 arrays of shape (24,) bit-identical to _NativeCacheBank."""
        approx_d2 = self.stage1_approx_d2(queries)
        dev = self._resident_dev
        d = self._base._dimension
        b = queries.shape[0]
        n = len(self._base._rows)
        k_keep = 24
        m = min(self._cand_m, n)
        m_cpu = min(self._cpu_m, m)

        q_dev = queries.detach().to(device=dev)
        q_cpu_all = queries.detach().to(device="cpu")

        if m == n:
            cand_pos = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(0).expand(b, n)
        else:
            _, cand_pos = torch.topk(approx_d2, k=m, dim=1, largest=False, sorted=False)
            cand_pos, _ = torch.sort(cand_pos, dim=1)

        # Stage 2 (GPU): narrow m (2048) -> m_cpu (64) and preserve strictly ascending global row order
        p_cnt, c_cnt = self._p_cnt, self._c_cnt
        base_rows = self._base._rows
        cand_rows_cpu_list = []
        for i in range(b):
            pos_i = cand_pos[i]
            if m_cpu == m:
                pos_64 = pos_i.cpu().numpy()
            else:
                raw_i = self._x_fp16[pos_i].view(m, p_cnt, c_cnt)
                states_i = ((raw_i.float() - self._mu_dev) / self._sd_dev).reshape(m, d).to(dtype=q_dev.dtype)
                dists_gpu = self._stage2_gpu_dists(q_dev[i:i + 1], states_i)
                if not bool(torch.isfinite(dists_gpu).all()):
                    raise ValueError("C4 selected TRAIN rows have nonfinite direct distances")
                _, sub_idx = torch.topk(dists_gpu, k=m_cpu, largest=False, sorted=False)
                sub_idx, _ = torch.sort(sub_idx)
                pos_64 = pos_i[sub_idx].cpu().numpy()
            cand_rows_cpu_list.append(base_rows[pos_64])

        # Stage 3 (CPU exact re-rank): identical normalization, cdist, and ascending global-row tie-break as _NativeCacheBank
        t_s3 = time.perf_counter()
        out_rows = []
        for i in range(b):
            cand_rows_64 = cand_rows_cpu_list[i]
            dists_cpu = self._base._distances(q_cpu_all[i], cand_rows_64)
            if not bool(torch.isfinite(dists_cpu).all()):
                raise ValueError("C4 selected TRAIN rows have nonfinite direct distances")
            keep = torch.argsort(dists_cpu, stable=True)[:k_keep].numpy()
            out_rows.append(cand_rows_64[keep])
        dt_ms = (time.perf_counter() - t_s3) * 1000.0
        self.last_stage3_ms = dt_ms
        self.total_stage3_ms += dt_ms
        self.total_stage3_queries += b

        self._base._assert_unchanged()
        return out_rows


def install_fast_c4_v3(bank_device=None, cand_m: int = DEFAULT_CAND_M,
                       gemm_chunk: int = DEFAULT_GEMM_CHUNK, cpu_m: int = DEFAULT_CPU_M):
    """Install VramExactBankV3 and batched rollout into loaded lc6p_c4 / scene_physics modules in memory."""
    import lc6p_c4
    import lc6p_c4_bank as orig_bank_mod

    state = _ORIG_V1_INSTALL(bank_device=bank_device, cand_m=cand_m)
    state["cand_m"] = cand_m
    state["gemm_chunk"] = gemm_chunk
    state["cpu_m"] = cpu_m

    def fast_open_bank_v3(native, ds, train_indices, all_val_indices):
        base = orig_bank_mod.open_bank(native, ds, train_indices, all_val_indices)
        vb = VramExactBankV3(
            base, bank_device=bank_device, cand_m=cand_m, gemm_chunk=gemm_chunk, cpu_m=cpu_m
        )
        state["active_bank"] = vb
        return vb

    lc6p_c4.open_bank = fast_open_bank_v3
    return state
