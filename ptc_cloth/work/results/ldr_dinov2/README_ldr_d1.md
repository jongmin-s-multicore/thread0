# LDR on frozen DINOv2: D1 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 의 3.2, 3.5, 9, 15.4, 15.5 절이 D1 을 정한다. D1 은 LDR 의 구조화된 latent (keypoint 16 개) 를 DINOv2 token 에서 읽고, LDR 의 적분과 token decoder 를 붙인 행이다. 설계의 식으로 쓴 code 이고 LDR 의 code 는 복사하지 않았다 (12.3).

| file | 하는 일 |
|---|---|
| `ldr_d1.py` | model, loss, PW-patch trainer 의 view (train), dbench, 확인 vinit, vgauss, vsa. vcode 는 승인 전에는 돌지 않는다 |
| `run_ldr_d1.sh` | host1 의 사슬: sha → 확인 셋 → bench → 학습 (발산 규칙은 PW-patch 3.5) |
| `tests/test_ldr_d1.py` | 시험 (값을 찍지 않음) |

`ldr_d2.py` (통과, 80d015c2) 는 고치지 않고 불러 view, gate, start_state 를 쓴다.

## model (3.2, 15.4, 15.5)

- head: token 마다 Linear(384, 16) 를 걸어 14 × 14 map 16 개를 만든다. map 마다 다음을 한다.
  - 행 평균과 열 평균에 softmax 를 건다. 온도는 없다.
  - 격자 linspace(−1, 1, 14) 에서 μx, μy 를 읽는다.
  - σ = √(0.5(var_x + var_y) + 1e-6) 이다.
  - state 는 48 차원 (keypoint 마다 [μx, μy, σ]) 이다.
- 적분: v ← v + a0 + 0.5 tanh(f([s, v])), s ← s + v 다.
  - a0 는 조건 frame 셋의 state 이차 차분에 gate (κ, scalar, 처음 0.15) 를 건 값이다.
  - f 는 MLP 96 → 256 → 256 → 48 (SiLU) 이고, 마지막 층의 처음 값은 0 이다.
  - action 은 넣지 않는다.
- decoder:
  - keypoint 마다 Gaussian 을 56 × 56 격자에 σ ≥ 0.04 로 그리고 4 × 4 평균으로 14 × 14 로 줄인다. 격자는 patch 마다 네 점으로 patch 중심에 맞춘다.
  - 목표 map 에서 조건 map 을 뺀 16 channel 을 q_ref 에 붙인다 (400).
  - 그 뒤 Linear(400, 394) → PT-C 꼴 ViT core (깊이 2, head 8) → Linear(394, 384) 를 지나 q̂ = q_ref + Δ 가 된다.
- loss: L_roll + 1.0 L_ae + 0.5 L_lat 이다. 기준 frame 은 3 이고, rollout 은 frame 1–3 에서 시작해 8 step 이다 (frame 4–11).
  - L_lat 은 target 쪽만 gradient 를 멈춘다.

## 값 전에 Coder 가 정한 것 (설계에 없는 칸)

1. decoder 의 출력 Linear 처음 값은 0 이다. 그래서 처음 decoder 는 q_ref 를 그대로 낸다.
2. L_ae 의 frame 은 4–11 로, L_roll 과 같은 목표 frame 이다.
3. 56 격자의 자리: patch c 의 네 점은 (c + (u + 0.5)/4 − 0.5) · 2/13 − 1 (u = 0..3) 이다. 네 점의 평균이 patch 중심 linspace(−1, 1, 14) 와 같다.
4. 처음 weight 의 차례: torch.manual_seed(seed) 뒤 head, f, decoder (Linear, core, Linear), log_κ 순서다.
5. token 의 격자 차례: token i 는 행 i // 14 (y), 열 i % 14 (x) 이다.

## 확인

- V-init-D1: 처음 weight 에서 rollout 이 s + v k + a0 k(k+1)/2 와 상대 1e-6 안이다. decoder 는 q_ref 와 bit 같다.
- V-gauss: 56 → 14 map 이 patch 마다 직접 더한 값과 같다. 56 격자의 patch 중심은 linspace(−1, 1, 14) 다.
- V-sa (9절):
  - softmax 합이 1, μ 가 [−1, 1] 안, σ > 0 이다.
  - 뾰족한 map 은 그 격자점에서, 같은 높이의 두 봉우리는 평균에서 읽힌다.
  - 반지름 1.5 patch 의 공 16 개가 중심에서 patch 하나 (2/13) 안에서 읽힌다.
- V-code (15.6): LDR 공개 code 의 `_residual` 을 f 의 weight 로 놓고 견준다. 공개 code 를 부르므로 사용자가 Coder 세션에서 승인하기 전에는 돌리지 않는다 (`vcode` 는 거절한다).

## 실행 (host1, 8절: Push Sand 와 L0 뒤)

```
tmux new -d -s ldr-d1 'PW_ROOT=.. LH_ROOT=.. PW_DATA=.. PW_STORE=.. PW_RUNS=.. PW_TRAIN_RUNS=.. PW_PY=.. CUDA_VISIBLE_DEVICES=0 \
  bash <code root>/results/ldr_dinov2/run_ldr_d1.sh 2 2>&1 | tee -a <log>'
```

- token 은 학습 중에 h5 frame 에서 낸다 (--tokens on-the-fly, 8절). LDR_D1_TOKENS=stored 로 바꿀 수 있다.
- 평가 (PW-patch measurement decoder, cross-fit probe, V-kp, V-dec) 는 다음 file 에서 한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_d1.py
```
