# C4 안 A 둘째 판: 청크 float32 GEMM 1단계 + 실제 mid4 64 쿼리 고정 (`c4_fast_v2`, Coder2, 2026-12-09)

통과한 첫 판 `results/c4_manifold/c4_fast/` (`SHA256SUMS_c4_fast` `4182de8d`) 과 원래 C4 파일 (`thread0-c4-pilot` `fc3fca0b`) 은 한 줄도 고치지 않고 새 폴더에 세 가지를 보강한다.

| 파일 | 하는 일 |
|---|---|
| `c4_vram_bank_v2.py` | `VramExactBankV2`: 상주 bank 는 `float16` (20.37 GiB) 그대로 유지하되, 1단계를 청크 (`gemm_chunk=8192`) `float32` GEMM (`TF32 끔`) + `cand_m=2048` 로 수행 |
| `c4_fast_run_v2.py` | `vexact` 에서 고정된 실제 mid4 64 쿼리 (`vexact_queries64.npz`, sha 검증) 사용 강제 및 불일치 시 상세 진단 기록 |
| `vexact_queries64.npz` | 설계 11.1절의 실제 mid4 평가 쿼리 64 개 (`nine/a060`, `nine/ind`, `nine/a160`, `pr420/a420` 각 16 개, 원본 `float16` `[64, 196, 384]`, 9.64 MB, sha `8b0df53f...`) |
| `run_c4_fast_v2.sh` | 96 GB GPU (바깥 RTX PRO 6000 또는 Colab G4) 용 사슬 (`profile`, `train`) |
| `tests/test_c4_fast_v2.py` | CPU 시험 (`c4-pilot/.venv`, MemoryMax 8G) |

## 바뀐 세 가지 (issue #13 `7546740115` 대응)

1. **1단계 GPU 행렬곱을 청크 `float32` GEMM + `cand_m = 2048` 로 격상:**
   - **원인:** 첫 판은 1단계 내적 `w_f16 @ _x_fp16.T` 의 출력 텐서까지 `float16` 이라, 내적 크기 `~12,000` 부근에서 `float16` 양자화 간격이 `8.0` 에 달해 `d^2` 오차가 `50~150` 발생했고, 2.5배 키운 합성 쿼리에서 경계 이웃이 `cand_m=512` 밖으로 밀렸다 (`mismatches: 2`).
   - **해결:** 상주 VRAM 은 원본 `float16` (20.37 GiB) 그대로 두어 메모리를 아끼고, 1단계 계산 시에만 `8,192` 행씩 (`~2.3 GiB` 임시 버퍼) `.float()` 로 올려 `float32` 행렬곱 (`TF32 끔`) 을 수행하며 후보 수도 `cand_m = 2048` 로 4배 넓혔다. 145,275 행 전체에 약 15–20 ms 면 끝나며 1단계 반올림 오차가 사라진다.
2. **외부 머신용 실제 mid4 64 쿼리 파일 동봉 (`vexact_queries64.npz`, 9.64 MB):**
   - 외부 PRO 6000 작업 폴더에는 수 GB 짜리 `data_ssd/lc6_patch/evaltok` 이 없어 첫 판이 합성 쿼리로 넘어갔다.
   - `vexact_queries64.npz` (9.64 MB, sha256 `8b0df53fde888a5b10b76f08cc1f9fb8590d36353ac819accd6c22ec64489277`) 에 실제 mid4 평가 토큰 64 개 (0.60, 1.00, 1.60, 4.2 배 각 16 개) 를 담아 코드와 함께 배포한다. `vexact` 는 이 파일의 sha256 과 `token_stats.npz` 의 sha256 일치를 검증한 뒤 표준화해 11.1절의 실제 쿼리 검사를 수행한다 (합성 쿼리로 자동 대체하지 않으며, 학습 loop 와 bank 는 이 파일을 절대 읽지 않는다).
3. **불일치 상세 진단 기록:**
   - 만약 1 개라도 이웃 불일치가 나면 `v_exact_bank.json` 의 `mismatch_details` 에 어느 set 의 몇 번 쿼리인지, 실제 상위 24 이웃의 1단계 순위 (`max_stage1_rank_of_true_top24`), 누락된 행 번호, 유클리드 거리 차이를 남긴다.

## 실행 명령 (바깥 PRO 6000 / Colab G4)

`results/c4_manifold/c4_fast` 폴더 옆에 `results/c4_manifold/c4_fast_v2` 를 함께 두고 실행한다:

```bash
# 1) 짧은 GPU profile (실제 64 쿼리 V-exact-bank v2 -> 400-step V-hook v2 -> 10-step profile -> profile.json)
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast_v2/run_c4_fast_v2.sh profile

# 2) profile.json 의 within_48_hours 가 true 일 때 전체 61,170 step 학습 및 pack
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast_v2/run_c4_fast_v2.sh train
```

## CPU 시험 (이 머신)

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  python3 results/lab/shared/coder/run_test_clean.py -- \
  c4-pilot/.venv/bin/python results/c4_manifold/c4_fast_v2/tests/test_c4_fast_v2.py
```
