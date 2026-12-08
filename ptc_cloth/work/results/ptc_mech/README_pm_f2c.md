# PT-C mechanism: 행 F2c, Γ 항의 크기를 묶은 F2b (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 37, 39, 40절이다. 통과한 `pm_f2.py` (F2b 의 model 과 step) 는 고치지 않고 부른다.

| file | 하는 일 |
|---|---|
| `pm_f2c.py` | F2c 의 model, 학습, bench, c.json, info, V-reduce-F2c, V-ramp, V-c, V-cap, V-pair-F2c, 제한의 기록 (gstats) |
| `run_pm_f2c.sh` | 사슬 (GPU 0, RTX 3090 Ti) |
| `tests/test_pm_f2c.py` | 시험 |

## 꼴

- F2b 와 같다: PT-B 의 두 kick 에 f = g − Γ. 둘째 kick 은 (q′, p_half) 에서 낸다.
- F2c 는 f = g − λ(t) · D1(Γ_raw), Γ_raw = C(h) · (W ṽ)² 이다.
- 장치 (`PM_F2C_DEVICES`, 기본 "1,2"; 장치 3 은 Lab 이 37.2 의 진단 규칙으로 정하므로 인자로만 받는다):
  1. D1(x) = c · tanh(x / c), 성분마다. c 는 c.json 의 값이다.
  2. λ(t) = clip((t − 611) / (12,234 − 611), 0, 1). t 는 끝난 optimizer step 의 수이고, model 의 buffer `predictor.f2c_t` 에 둔다. lc6p_train 의 step_fn 을 감싸 센다. weight 와 함께 저장되어 `--resume` 때 이어진다. checkpoint 다섯 (53,014 이후) 에서는 λ = 1 이다.
  3. ṽ = v / σ_v (σ_v 는 c.json 의 성분마다 표준편차). W 와 C 에 weight / max(σ, 1) 을 쓴다 (`SNCap`, 39절).
     - σ 는 학습 forward 마다 power iteration 한 번으로 낸다. u, v 는 무작위로 뽑은 buffer 이고, W 의 것을 C 의 것보다 먼저 뽑는다.
     - torch 의 spectral_norm 을 쓰지 않는 까닭: σ 를 1 로 맞춰 W 의 처음 크기를 바꾸고, C 의 처음 0 을 0 으로 나눈다.
     - 40절: \|Wᵀu\| 나 \|Wv\| 가 1e-12 이하이면 그 forward 에서 u, v 를 갱신하지 않고 앞의 값을 쓴다. σ 는 0 으로 놓아 출력은 weight 그대로다.
- 처음 weight: `pm_f2.build("PT", "F2b", seed)` 그대로다 (PT-B → g, C 는 0 → W 는 기본 초기화). 장치 3 이 없으면 더 뽑는 것이 없어 F2b 와 bit 같다. 장치 3 은 u, v (W 먼저, 그다음 C) 를 더 뽑을 뿐이고 학습하는 parameter 는 없다.
- parameter 수 (seed 0): F2b 와 같은 29,502,693 (장치와 상관없음). 더해지는 buffer 는 f2c_sigma_v (384), f2c_t, 장치 3 의 u, v 넷이다.
- `PM_F2C_LAMBDA1=1` 은 λ 를 1 로 둔다 (V-bench-F2c).

## c.json (37.1 장치 1, V-c)

- mid4 cache 의 학습 clip (`lh_common.split_clips(len(Clips(13)), 0)` 의 학습 쪽) 에서 `default_rng(0)` 으로 2,000 개를 고른다. clip 목록과 그 sha256 을 적는다.
- 표준화 token 의 실제 p (`lh_common.sg_momentum` 의 p_interp_series) 를 낸다.
- c = \|p_{t+1} − p_t\| 의 99.9 번째 분위수 (모든 성분, token, t). log 간격 400,000 칸의 histogram (1e-7 – 1e3) 에서 그 칸의 위 끝을 쓴다. 칸의 상대 폭 (5.8e-5) 을 적는다.
- σ_v 는 같은 p 의 성분마다 표준편차 (float64 합) 다.
- V-c: 고른 clip 이 모두 학습 split (`<크기>_train`) 의 것이고, 목록 sha 가 맞고, 2,000 개다. 평가 set 은 다른 split 이라 읽지 않는다.

## 사슬 (`run_pm_f2c.sh 0 1,2`)

1. c.json 과 V-c (CPU).
2. info, V-reduce-F2c, V-ramp, V-cap (CPU) → `runs/ptc_mech/f2c/`. 모두 통과해야 한다.
3. V-bench-F2c (37.2): 인자의 장치로 λ = 1 의 500 step bench 를 한다.
   - 유한하면 그 장치를 쓴다.
   - 유한하지 않고 장치 3 이 없었으면, 장치 3 을 더해 한 번 더 한다. 유한하면 1, 2, 3 을 쓴다.
   - 그것도 유한하지 않으면 `F2C_SKIPPED` 이다 ("하지 않음 (bench 발산)", Lab 에 알림).
   - 고른 장치와 까닭은 `devices.json` 에 적는다.
4. 학습 → `train_runs/ptc_mech/F2c_s0`.
   - config.json 이 생기면 곧 V-pair-F2c (F2b seed 0 의 config 와) 를 보고, 실패하면 멈춘다.
   - loss 가 유한하지 않으면 다시 하지 않는다 (`status.json`, `F2C_DIVERGED`).
5. checkpoint 다섯의 제한 기록 (37.3) → `runs/ptc_mech/f2c_s0/gamma_e26..e30.json`.

끝 표시는 `runs/ptc_mech/f2c_s0/F2C_DONE` 이다.

## 제한의 기록 (37.3, `gstats`)

- lc6p_eval 의 run_batch (rollout 과 one step) 를 쓴다. 대상은 범위 안 (nine/ind, nine/a060, nine/a160) 과 4.2 배 (pr420/a420) 이고, set 마다 앞 10 episode 다.
- 모든 kick 의 Γ_raw, g, ∂V/∂q 를 histogram 으로 모은다.
  - \|Γ_raw\| / c 의 중앙값과 q99 (log10 3,200 칸, 1e-12 – 1e4).
  - s = \|Γ_raw\| > 2c 인 성분의 비율.
  - 힘에서 Γ 항의 비 \|λ D1\| / (\|∂V/∂q\| + \|g\| + \|λ D1\|) 의 중앙값 (1,000 칸).
- G1–G3 와 V-frame 의 평가는 평가의 새 판 (LG 와 함께) 에서 한다.

## 확인

- **V-reduce-F2c** (37.5):
  - (가) C = 0 이거나 λ = 0 이면 F2c 의 한 step 이 같은 weight 의 F2b (C = 0) 와 bit 같다.
  - (나) 장치 3 이 없고 c = 10⁶ 이면 F2b 와 상대 1e-6 안이다 (CPU 에서 4.7e-8).
- **V-ramp**: λ(0, 611, 6,422, 12,234, 61,170) = 0, 0, 0.5, 1, 1 이다.
- **V-cap** (39–41절). 시험 행렬 M = U diag(3, 1, 0.5, 0.25, …) Vᵀ (64 × 48, U, V 는 default_rng(0) 의 Gaussian 을 QR 로 낸 직교 행렬, 41절):
  - (가) W = 0 에서 출력이 유한하고 0 이다. 다섯 forward 동안 u, v 가 바뀌지 않는다.
  - (나) W = M 이면 열 forward 뒤 출력의 spectral norm 이 1 과 1e-3 안이다.
  - (라) W = 0 으로 다섯 forward 뒤 M 으로 바꾸면, u norm 이 1 이고 열 forward 안에 1 과 1e-2 안이다.
  - (다) σ = 0.5 인 행렬이면 출력이 입력과 bit 같다.
  - F2b 의 실제 꼴 (C 24,576 × 394, W 64 × 384) 의 무작위 Gaussian 행렬은 열 forward 뒤 값을 문턱 없이 적기만 한다 (41절).
- **V-pair-F2c**: config 가 F2b seed 0 의 것과 장치 칸 (devices, lambda, c_file, device3), row, head, code 와 시각, card 만 다르다. 처음 weight 가 bit 같다 (장치 3 의 u, v 를 빼고).

## 시험 (`tests/test_pm_f2c.py`, CPU)

- 통과 file 의 sha, info, V-reduce-F2c, V-ramp, V-cap.
- 16 clip 의 c (통과), 그 file 의 V-c (목록과 학습 clip 은 맞고 2,000 이 아니라 통과하지 않음).
- 2 step 학습: config 의 칸, step 수 buffer 가 2, 이어서 3 step 이면 3. V-pair-F2c 가 진짜 F2b seed 0 config 와 시험 인자만 다르고 처음 weight 가 같다. 장치 1, 2, 3 의 2 step 이 유한하다.
- 2 step run 의 gstats 의 key.
- runner (가짜 python):
  - 유한한 bench → 인자의 장치. 1, 2 가 발산하고 1, 2, 3 이 유한 → 장치 셋. 둘 다 발산 → SKIPPED.
  - V-pair 실패면 멈춤. 유한하지 않으면 DIVERGED. 다른 card 는 멈춤.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_f2c.py
```
