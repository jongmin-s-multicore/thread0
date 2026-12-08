# PT-C mechanism: 행 LG, token 마다의 Lagrangian (DeLaN 꼴) (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 34, 35절이다. dissipative 설계의 `dh_models.py` 와 `pm_f2.py` 를 고치지 않고 부른다. lc6p_models, ham_flow, lc6p_train, m4_train 도 그대로다.

| file | 하는 일 |
|---|---|
| `pm_lg.py` | LG 의 model, 학습, bench, info, V-reduce-LG, V-EL, V-spd, V-pair-LG |
| `run_pm_lg.sh` | 학습 사슬 (RTX 3090 Ti): 확인, r 정함, 학습, V-spd |
| `tests/test_pm_lg.py` | 시험 |

## 꼴 (34.1)

- state: q_i (C 의 표준화 token), q̇_i = p_i (C 와 같은 SG 속도).
- L = Σ_i ½ q̇_iᵀ M_i(q) q̇_i − V(q, u). V 와 h_i 는 PT-B 의 것이다 (`lc6p_models.build("PT", "B", seed)` 를 먼저 만들어 PT-B 의 parameter 와 bit 같음). PT-B 의 운동 에너지 parameter (log_s, L_kin) 는 만들어지지만 LG 는 쓰지 않는다.
- M_i(q) = diag(softplus(d_i)) + U_i U_iᵀ + 10⁻³ I. d_i = Linear(394, 384)(h_i), U_i = Linear(394, 384 × r)(h_i). r = 0 이면 U 가 없다.
- τ_i = g_i(h_i) − γ ⊙ q̇_i. g = Linear(394, 384), γ = softplus(θ) (모든 token 이 함께 씀). q̇ 의 자유 함수는 없다.
- 가속: M_i q̈_i = τ_i − ∂V/∂q_i − (Ṁ q̇)_i + ½ ∂/∂q_i Σ_j q̇_jᵀ M_j q̇_j (`el_accel`).
  - Ṁ q̇ 은 q ↦ M(q) q̇ (q̇ 고정) 을 q̇ 방향으로 미분한 값이다. JVP 를 두 번의 역방향 미분으로 낸다: Jᵀw 를 낸 뒤 그것을 w 로 q̇ 방향 미분한다. 모든 token 의 q 가 함께 움직인다.
  - 둘째 항은 scalar 의 역방향 기울기다. M⁻¹ 은 token 마다 Woodbury 식으로 낸다.
- 적분: velocity Verlet, frame 간격마다 1 step (dt 1). q̇_h = q̇ + ½ a(q, q̇), q′ = q + q̇_h, q̇′ = q̇_h + ½ a(q′, q̇_h). 가속이 속도에 의존해 F2 의 kick 과 같은 explicit 꼴이다.
- recipe 는 C 와 같다 (pm_f2.setup 의 mid4 목록, clip 13, 자기 출력 7 step, q 와 q̇ 의 loss, 61,170 step, batch 8, lr 5e-5, fp32, checkpoint 다섯).

## 처음 값과 Designer 에게 물은 것

- d 는 weight 0, bias ln(e − 1) (softplus 1). g 는 0. θ 는 softplus(θ) = 0.01.
- U: 설계는 "U 는 0" 이다. 그런데 U = 0 이면 U Uᵀ 의 U 에 대한 기울기가 0 이라 U 가 끝내 움직이지 못한다 (시험 6 이 이를 보인다). 그래서 bias 는 0, weight 는 torch 기본 초기화 × 0.01 (`U_INIT_SCALE`) 로 두었다. 처음 M_i 는 (1 + 10⁻³) I 에 작은 U Uᵀ 를 더한 것이다. F2b 의 W 와 같은 까닭이며, 값 전에 Designer 에게 알렸다.
- 더한 parameter 는 PT-B 의 parameter 다음에 d, U, g, θ 차례로 만든다.

## parameter 수 (seed 0)

| | parameter |
|---|---|
| PT-B | 19,618,917 |
| LG r = 16 | 22,349,541 |
| LG r = 4 | 20,529,381 |
| LG r = 0 | 19,922,661 |

## 확인 (34.5)

- **V-reduce-LG**: U = 0, d 상수 (softplus 1), γ = 0, g = 0 이면 LG 의 한 step 이 PT-B 의 leapfrog (L_kin = (1 + 10⁻³)^(−1/2) I, p = (1 + 10⁻³) q̇) 와 상대 1e-6 안에서 같다. CPU 에서 r = 16 은 q 9e-8, q̇ 1.4e-7 이었다.
- **V-EL**: 손으로 쓴 2 차원 Lagrangian 둘 (float64) 에서 `el_accel` 이 해석해와 상대 1e-6 안이다.
  - (a) M(q) = diag(1 + q0², 2 + sin q1) + u uᵀ, u = (0.3 q1, 0.2 q0), V 는 이차에 교차항, g(q), γ.
  - (b) M 상수, V 이차 (Lab 의 시험).
- **V-spd**: 표본 frame 100 (mid4 학습 clip 앞 100 개의 frame 3 과 그 action) 에서 모든 M_i 의 가장 작은 고윳값 (float64 eigvalsh) 이 10⁻³ 이상이다. 처음 model 과 checkpoint 다섯 모두에서 본다.
- **V-pair-LG**: mid4 목록에는 PT-B run 이 없어, F2 의 vone 처럼 C mid4 seed 0 의 config 와 견준다. arm, parameters, code_sha256, row, r, mass, tau, integration 과 시각, card 만 다를 수 있다. 공유 tensor (action embedding 과 core) 가 같고, C 의 code file 의 sha 가 같아야 한다.

## 사슬 (`run_pm_lg.sh 0`, RTX 3090 Ti)

1. info, V-reduce-LG, V-EL (CPU) → `runs/ptc_mech/lg/` 의 json 셋. 모두 통과해야 한다.
2. r (34.4): r = 16, 4, 0 의 차례로 500 step bench 를 하고, 61,170 step 이 48 시간 안인 첫 r 을 쓴다 → `runs/ptc_mech/lg_s0/r.json` {"r", "skipped": false, ...}.
   - bench 가 실패하면 (memory 넘침 등) 그 r 은 넘지 못한 것으로 본다.
   - 모두 넘으면 {"r": null, "skipped": true} 와 `LG_SKIPPED` 를 쓴다 (Lab 에 알림, 35절: 판정 없음).
   - 정한 r 의 처음 model 로 V-spd 를 본다.
3. 학습 (PM_LG_R = r) → `train_runs/ptc_mech/LG_s0`. config.json 이 생기면 곧 V-pair-LG 를 보고, 실패하면 학습을 멈춘다 (`LG_VPAIR_FAILED`). loss 가 유한하지 않으면 다시 하지 않는다 (`status.json` {"diverged": ["LG_s0"]}, `LG_DIVERGED`).
4. checkpoint 다섯의 V-spd → `lg_s0/v_spd_e26..e30.json`. 실패하면 `LG_VSPD_FAILED`.

끝 표시는 `runs/ptc_mech/lg_s0/LG_DONE` 이다. Analyst 가 읽는 자리 (`eval/LG_s0_eNN.npz`, `lg_s0/status.json`, `lg_s0/r.json`, `lg_s0/host_restart.json`) 와 같다. 평가 (eval, vframe_eye) 에 LG 를 넣는 것은 평가의 새 판에서 한다.

```bash
tmux new -d -s pm-lg-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_lg.sh 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/lg_s0/train.log'
```

## 시험 (`tests/test_pm_lg.py`, CPU)

- 통과 file 의 sha. info 의 parameter 차가 식과 맞음 (r = 0: d, g 의 Linear 둘과 θ; r = 16: U 의 Linear).
- V-EL, V-reduce-LG (r = 16, 0), V-spd (처음 model, 4 frame).
- U 의 작은 처음 값에서는 기울기가 U 에 닿고, 0 에서는 정확히 0 이다.
- r = 4 로 2 step 학습: config 에 r, mass, tau, integration, code sha. V-pair-LG 가 시험 인자만 다르다.
- runner (가짜 python 이 bench, train, vspd, vpair 를 대신함):
  - r 16 이 48 시간을 넘고 r 4 가 안이면 r 4. V-pair 가 학습 중에 돌고, V-spd 가 다섯 번 돌고, LG_DONE.
  - 모두 넘으면 skipped. V-pair 실패면 학습을 멈춤. 유한하지 않으면 LG_DIVERGED. 다른 card 는 멈춤.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_lg.py
```
