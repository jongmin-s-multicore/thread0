# PT-C mechanism: F1 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 의 14.2, 17.3, 17.5 절이 F1 을 정하고, 14.6 과 17.4 절이 확인 (V-sg, V-ridge, V-pca) 을 정한다. F1 은 실제 token 궤적의 가속 q̈ 를 위치와 action 으로 맞추고, 속도의 제곱 항을 더하면 얼마나 더 설명하는지 계산한다. CPU 만 쓰고 model 은 쓰지 않는다.

| file | 하는 일 |
|---|---|
| `pm_f1.py` | run (조건 하나의 맞춤과 값), vsg (V-sg), diff (cloth mid4 − parabola) |
| `run_pm_f1.sh` | V-sg → mid4 → nine → parabola → diff (tmux, 8G 상한, 하나씩) |
| `tests/test_pm_f1.py` | 시험 (값을 찍지 않음) |

## data (14.2, 17.5)

| 조건 | 맞춤 episode | 값을 내는 episode | 표준화 |
|---|---|---|---|
| mid4 | mid4 cache 의 학습 목록. a060, a080, a125, a160 마다 번호 차례 앞 100 개 (400) | LC6-patch 평가 token 의 nine/a060, a080, a125, a160 (test, 각 100). 서술로 pr420/a420 | mid4 통계 (29ad454f) |
| nine | LC6-patch cache (all9 학습 목록). 아홉 크기마다 앞 45 개 (405) | nine/* 아홉 (900). 서술로 pr420/a420 | LC6-patch 통계 (a7dd657f) |
| parabola | PW-patch 저장 train token, video 0–399 | eval token 의 group ID (반지름과 속도 모두 id, 176) | PW-patch 통계 |

- cloth 의 model frame 은 raw 0, 5, …, 60 (13 개) 이고, parabola 는 저장된 32 frame 을 모두 쓴다.
- parabola 의 train token 은 이 머신에 0–299 만 있다. 300–399 는 Hardware 에 host4 에서 옮겨 달라고 했다 (`f1_store/train_tokens_300_399.npy`). 그 file 이 오기 전에는 runner 가 nine 뒤에서 `F1_PARABOLA_WAIT` 를 쓰고 멈춘다.
- 평가 action 은 eval_sets.h5 의 raw action 을 그 조건 cache 의 action_mean, action_std 로 z-score 한다 (lc6p_eval.fs_actions 의 규칙, NaN → 0). 맞춤 action 은 cache 의 train_actions.npy (dataset 이 정규화한 값) 다.
- 맞춤 (`*_train`) 과 값 (`*_test`, `a420_pair_n1`) 이 겹치지 않는지 split/name 으로 확인해서 기록한다.
- 17.5 의 token 출처 확인을 위해 기록에 다음을 남긴다: mid4 cache index 의 token_path 와 code_sha256, 평가 token index 의 code_sha256, 통계 file 의 sha256.

## 방법 (14.2)

- q: token (384) 에서 맞춤 token 의 평균을 빼고 앞 16 주축에 투영한다.
  - 주축은 맞춤 episode 의 모든 model frame 의 token 으로 낸다 (384 × 384 공분산의 eigh).
  - 축마다 절댓값이 가장 큰 성분이 양수가 되게 부호를 정한다.
- q̇, q̈: Savitzky–Golay (창 5, 2 차, 가운데, 간격 1 model frame) 로 낸다. 계수는 d1 = (−2, −1, 0, 1, 2)/10, d2 = (2, −1, −2, −1, 2)/7 이다. frame 2 … T−3 만 쓴다.
- u (cloth): frame k 의 sample 에는 model step k 의 30 action (raw 5k … 5k+4, frame k 를 떠나는 step) 을 붙인다. 맞춤 episode 의 step 0–11 로 낸 앞 8 주축에 투영한다.
- feature: 한 frame 의 token 하나가 sample 하나다. token 자리는 넣지 않는다.

  | 판 | cloth | parabola |
  |---|---|---|
  | (a) q, u, q⊗q 위 삼각, q⊗u | 288 | 152 |
  | (a′) (a) + q̇ | 304 | 168 |
  | (b) (a′) + q̇⊗q̇ 위 삼각 | 440 | 304 |

  - 수는 상수 열을 뺀 것이다. 절편은 따로 둔다.
  - feature 와 목표 q̈ (16) 는 맞춤 sample 의 평균과 표준편차로 표준화한다.
- ridge: 표준화한 feature 에서 평균 제곱 오차 + λ|β|² 를 줄인다. 곧 (ZᵀZ/n + λI)β = ZᵀY/n 이고, 절편은 벌하지 않는다 (훈련 sample 에서 중심화).
  - λ 는 10⁻³ … 10³ 에서 5 겹 교차 검증으로 판마다 고른다. fold 는 맞춤 목록에서 episode 자리 mod 5 다.
  - 16 목표의 검증 제곱 오차 합이 가장 작은 λ 를 고르고, 맞춤 episode 전체로 다시 맞춘다.
  - 계산은 episode 마다 Gram 합을 쌓아서 한다. 시험 3 에서 행렬을 직접 쌓아 푼 값과 같다 (상대 1e-8).
- R²: 16 표준화 목표에서 1 − Σ_d SSE_d / Σ_d SST_d 이다 (차원마다 R² 의 분산 가중 평균). SST 는 값 set 자신의 평균 둘레로 잰다.
- bootstrap: 값 episode 만 다시 뽑는다 (default_rng(0), 10,000 번, 백분위 95 %). PCA, 표준화, λ, 계수는 고정이다. R²(a), R²(a′), R²(b), ΔR²_vel = R²(b) − R²(a′) 의 구간을 낸다.
- 17.3 의 몫: 16 주축이 맞춤 token 분산에서 설명하는 몫과, 맞춤 sample 의 q̈ (384 channel) 분산에서 설명하는 몫을 적는다. 문턱 (R²(b) ≥ 0.10, q̈ 몫 ≥ 0.50) 은 기록에 적기만 하고, 읽기는 Analyst 가 한다.

## 출력 (`runs/ptc_mech/f1/`, 덮어쓰지 않음)

- `<cond>.json`: 다음을 담는다.
  - 맞춤 기록: episode 목록, 통계 sha, token 출처
  - λ, CV 오차, feature 수
  - pca 의 몫, 겹침 확인
  - 값 set 마다: R²(a), R²(a′), R²(b), ΔR²_vel 과 구간, episode 와 sample 수
- `<cond>.npz`: 다음을 담는다.
  - PCA 축과 평균, action 축
  - feature 와 목표의 평균, 표준편차
  - 판마다의 β 와 절편
  - 값 set 마다 episode 별 합 (n, Σy, Σy², SSE) 과 ΔR²_vel 의 bootstrap 배열
- `v_sg.json`, `diff.json`: diff 는 cloth mid4 in_range 와 parabola ID 의 ΔR²_vel 차다. 서술용이고, 두 bootstrap 을 draw 번호로 짝짓는다.

## 값 전에 Coder 가 정한 것 (설계에 없는 칸)

1. u 의 step: frame k 의 sample 에 step k (frame k 를 떠나는 step) 의 action 을 붙인다.
2. λ 의 척도: 평균 제곱 오차 꼴이다. 합 꼴로 하면 sample 이 수십만이라 격자 10⁻³ … 10³ 이 거의 차이를 내지 못한다.
3. 주축을 내는 frame: token PCA 는 맞춤 episode 의 모든 model frame 으로, action PCA 는 step 0–11 로 낸다.
4. fold: 맞춤 목록의 자리 mod 5 로 정한다. 목록은 크기 차례, 크기 안에서는 번호 차례다.
5. R² 의 가중: 표준화한 목표 공간에서 가중한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f1.py
```

시험 7 은 실제 data 를 작게 (mid4 맞춤 10, 값 key 마다 2) 돌린다. key 와 꼴만 보고 값은 찍지 않는다.
