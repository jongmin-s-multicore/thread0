# C4 안 A: GPU VRAM 상주 bank 와 200 step 진단 runner (`c4_fast`, Coder2, 2026-12-09)

설계 `results/lab/design/20261209_c4_manifold/design.md` 의 1, 6, 8, 11절 (`deeae281`) 구현이다. 원래 C4 파일 (`thread0-c4-pilot`, 커밋 `fc3fca0b`) 은 한 줄도 고치지 않고 새 파일에서 불러 감싼다.

| 파일 | 하는 일 |
|---|---|
| `c4_vram_bank.py` | `VramExactBank` (2단계 정확한 24 이웃 탐색), 배치 묶음 `rollout` 래퍼, 8절 Γ 가속 및 상대 RK4 반감 차 진단 확장 |
| `c4_fast_run.py` | `vexact`, `vhook`, `pilot_rel`, `profile`, `train`, `vrecipe`, `pack` 명령 (TF32 끔, fp32 고정) |
| `run_c4_fast.sh` | 96 GB GPU (바깥 RTX PRO 6000 또는 Colab G4) 용 사슬 (`profile`, `train`) |
| `tests/test_c4_fast.py` | CPU 시험 (`c4-pilot/.venv`, MemoryMax 8G) |

## 병목 해소와 동등성 (설계 11절, 값 전 확정 칸)

- **병목 원인:** 원래 `_NativeCacheBank` 는 매 쿼리마다 CPU mmap 에서 10 행씩 끊어 fp32 로 다시 정규화하고 `cdist` 를 돌렸다 (batch 8 × 7 step = step 당 56 번 순회, 182.6 초/step).
- **메모리 배치:** 검증 episode 를 제외한 실제 mid4 학습 bank 행은 **145,275 행**이다. 원본 `float16` 행렬 `[145275, 75264]` 는 **20.37 GiB** 이고, 사전 계산한 정규화 제곱노름 `||X_norm||^2` (`float64`, `[145275]`) 는 **1.1 MiB** 다. 96 GB GPU (PRO 6000 / Colab G4) VRAM 에 모델 (~6.5 GiB) 과 함께 넉넉히 상주한다 (~28 GiB).
- **2단계 정확한 탐색 (`cand_m = 512`):**
  1. **1단계 (GPU 행렬곱 후보 추리기):** 원본 `float16` 값을 재양자화하지 않고 항등식
     `||X_norm - q||^2 = ||X_norm||^2 + ||q||^2 + 2 * sum_d (q_d * mu_d / sd_d) - 2 * ((q / sd) @ X_raw^T)`
     로 배치 `Q [B, D]` 전체의 거리를 한 번의 GPU 행렬곱으로 계산해 상위 `M = 512` 후보를 뽑고, 원래 동점 규칙을 위해 global cache 행 오름차순으로 정렬한다.
  2. **2단계 (정확한 24 이웃 확정):** 뽑힌 512 행만 원래 식 `((raw.float() - mu) / sd)` 과 `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` 및 `argsort(..., stable=True)[:24]` 로 확정해 `QuadraticChart._fit_at_point` 에 넘긴다.
  3. **배치 묶음:** `rollout` 한 step 의 `B = 8` 개 쿼리를 `charts_at_points(q)` 로 묶어 step 당 bank 탐색 행렬곱을 8 번에서 1 번으로 줄였다.
- **`V-exact-bank` (11.1):** 실제 mid4 평가 쿼리 64 개 (범위 안 0.60, 1.00, 1.60 배 + 범위 밖 4.2 배 각 16 개) 에서 원래 `_NativeCacheBank` 와 24 이웃 번호·순서 불일치 0, 같은 seed 0·배치 4 step 학습의 loss 및 parameter gradient 상대 차 `1e-5` 이하를 확인한 뒤에야 profile 과 학습으로 넘어간다.

## 200 step 진단 hook 과 멈춤 규칙 (설계 1.2, 1.3, 8절)

- 학습 process 안에서 200 step 마다 Python / NumPy / CPU·CUDA torch 난수 상태와 `model.training` 모드를 저장·복원하고 파라미터 버전(`_version`) 불변을 확인한 채, 고정 진단 배치 (`default_rng(0)` 으로 뽑은 학습 clip 8 개) 에 `no_grad` `rollout(..., diagnose=True)` 를 돌려 `c4_diag.jsonl` 에 기록한다.
- **`V-hook`:** hook 을 켠 학습과 끈 학습의 처음 400 step loss 와 모델 가중치가 bit 단위까지 일치하는지 확인한다 (`v_hook.json`).
- **멈춤 규칙 (1.3):**
  - 파라미터나 진단 값에 비유한 값이 나오면 `NONFINITE` 와 `status.json` (`"학습 발산 (step)"`) 을 쓰고 종료 코드 2 로 멈춘다.
  - `dt_halving_rel_max > 1e-2` 또는 `max_metric_condition > 1e4` 인 기록이 3 번 연속 (600 step) 나오면 `NUMERICAL_STOP` 과 `status.json` (`"수치 불안정 (step, 양)"`) 을 쓰고 종료 코드 2 로 멈춘다.

## 환경과 Colab G4 에서 mid4 token cache 바로 만들기

1. **환경 pin (`README_c4_pilot.md` 동일):** Python 3.12, `torch==2.7.1` (GPU 는 CUDA wheel `cu126` 또는 Blackwell `cu128`), `c4_pilot_requirements.txt` (`numpy`, `scipy`, `h5py`, `einops`, `pytest`). 작업 폴더 `$DINO_WORK` 에 `thread0` (`study/c4-mid4-diagnostics` `fc3fca0b`) 의 `ptc_cloth/work/.`, `thread0-clothsize` (`11ba4885`), `lehami` (`f90a3b1c`) 를 둔다.
2. **Colab G4 에서 37 GB 업로드 없이 mid4 token cache 만드는 법 (확인 완료):**
   - 이 머신의 느린 uplink 로 34.6 GiB `train_tokens.npy` 를 올릴 필요가 없다.
   - 공개 HF 데이터셋 `hanbin5/cloth-sim` (~2 GB) 을 VM 로컬 디스크 `/content/data/cloth_sim` 에 받고, 브랜치 `hanbin5/ptc-cloth` 의 `ptc_cloth/work/outside_refs` (~수십 MB: `index.json`, `train_actions.npy`, `mid4_actions.h5/.json`, `token_stats.npz`) 를 `$DINO_WORK/outside_refs` 에 둔다.
   - `run_c4_fast.sh` 가 `$M4_DATA/cache/CACHE_DONE` 이 없으면 자동으로 `results/ptc_mech/pm_outside.py prep --refdir $DINO_WORK/outside_refs` 를 불러 G4 GPU 에서 DINOv2 (`dinov2_vits14`) 로 3,800 episode 를 몇 분 안에 직접 인코딩하고 `token_actions` bit 일치와 `token_sample.npz` (`V-out-token` 대조용) 까지 남긴다 (`torchvision`, `omegaconf`, `hydra-core`, `decord` 가 있는 `PREP_PY` 지정 가능).

## 실행 명령

```bash
# 1) 짧은 GPU profile (V-exact-bank -> V-hook -> 10-step profile -> profile.json)
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast/run_c4_fast.sh profile

# 2) profile.json 의 within_48_hours 가 true 일 때 전체 61,170 step 학습 및 pack
DINO_WORK=$DINO_WORK C4_PY=$C4_VENV/bin/python RUN_ID=pro6000 CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/c4_manifold/c4_fast/run_c4_fast.sh train
```

## CPU 시험 (이 머신)

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
  python3 results/lab/shared/coder/run_test_clean.py -- \
  c4-pilot/.venv/bin/python results/c4_manifold/c4_fast/tests/test_c4_fast.py
```
