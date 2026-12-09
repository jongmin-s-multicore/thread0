# C4 안 A 셋째 판: 3단계 CPU 정확 재정렬로 번호·순서 100% 일치 (`c4_fast_v3`, Coder2, 2026-12-09)

통과한 `results/c4_manifold/c4_fast/` (`SHA256SUMS_c4_fast` `4182de8d`), `results/c4_manifold/c4_fast_v2/` (`SHA256SUMS_c4_fast_v2` `e3991e6f`), 원래 C4 파일 (`thread0-c4-pilot` `fc3fca0b`) 은 한 줄도 고치지 않고 새 폴더에 Stage 3 CPU 정확 재정렬을 더한다.

| 파일 | 하는 일 |
|---|---|
| `c4_vram_bank_v3.py` | `VramExactBankV3`: GPU Stage 1 (`gemm_chunk=8192` fp32 GEMM, `cand_m=2048`) -> GPU Stage 2 (`cdist`, `cpu_m=64`) -> CPU Stage 3 (`_NativeCacheBank._distances` + `argsort(stable=True)[:24]`) |
| `c4_fast_run_v3.py` | `c4_fast_v2/vexact_queries64.npz` (sha 검증) 를 읽어 `vexact`, `vhook`, `profile`, `train`, `vrecipe`, `pack` 실행 |
| `run_c4_fast_v3.sh` | 96 GB GPU (바깥 RTX PRO 6000 또는 Colab G4) 용 사슬 (`profile`, `train`) |
| `tests/test_c4_fast_v3.py` | CPU 시험 (`c4-pilot/.venv`, MemoryMax 8G, Stage 2 반올림 교란 복원 및 Stage 3 지연 ms 확인) |

## 바뀐 이유와 동작 (issue #13 `7548221443` 대응)

- **원인:** PRO 6000 에서 실행한 `c4_fast_v2` 는 실제 mid4 64 쿼리 전체에서 참 상위 24 개 이웃 **집합**을 100 % 빠짐없이 찾았고(`max_stage1_rank_of_true_top24 = 23`, `missed_true_top24_count = 0`, 4-step 학습 상대 오차 `0.0`), 다만 3 개 쿼리에서 거리가 `2e-4 ~ 4e-4` (상대 약 `1e-6`) 차이인 인접 이웃 쌍(`#19<->#20`, `#10<->#11`)의 순서가 CUDA `float32` 합산과 CPU AVX2 `float32` 합산의 반올림 순서 차이로 뒤바뀌었다.
- **해결:** 설계 11.1절("24 개 이웃의 번호와 순서가 100 % 일치")을 완화 없이 충족하도록 3단계로 나눈다.
  1. **GPU 1단계:** 상주 `float16` bank 위에서 `8,192`행 청크 `float32` GEMM(`TF32 끔`)으로 상위 `cand_m = 2048` 후보를 추린다.
  2. **GPU 2단계:** 2,048 개 후보에 GPU `cdist(donot_use_mm_for_euclid_dist)` 를 계산해 상위 `cpu_m = 64` 개를 추리고 전역 캐시 행 번호 오름차순으로 정렬한다 (`23 << 64` 이므로 참 상위 24 개가 여유 있게 포함된다).
  3. **CPU 3단계:** 추려진 `64` 행만 CPU 로 넘겨 기준 `_NativeCacheBank._distances` 와 똑같은 CPU `float32` 정규화·`cdist`·`argsort(stable=True)[:24]` 를 실행한다. 계산량이 전체 145,275 행의 `0.044 %` (`64 / 145275`) 라 쿼리당 수백 마이크로초 수준에 끝나면서 CPU 기준과 번호·순서가 비트 단위로 일치한다.

## 실행 명령 (바깥 PRO 6000 / Colab G4)

`c4_fast`, `c4_fast_v2` 옆에 `c4_fast_v3` 폴더를 함께 두고 실행한다:

```bash
# 1) 짧은 GPU profile (실제 64 쿼리 V-exact-bank v3 -> 400-step V-hook v3 -> 10-step profile -> profile.json)
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast_v3/run_c4_fast_v3.sh profile

# 2) profile.json 의 within_48_hours 가 true 일 때 전체 61,170 step 학습 및 pack
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast_v3/run_c4_fast_v3.sh train
```

## CPU 시험 (이 머신)

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  python3 results/lab/shared/coder/run_test_clean.py -- \
  c4-pilot/.venv/bin/python results/c4_manifold/c4_fast_v3/tests/test_c4_fast_v3.py
```
