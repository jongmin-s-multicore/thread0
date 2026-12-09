# PT-C mechanism: CPU 행 E1, E7, T2 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 3.3, 4.2, 4.4, 13, 16.4, 17.2, 17.4 절이다. 저장 checkpoint 를 CPU 에서 읽는다. 새 학습은 없다. 통과한 file (cloth_mid4, lc6_patch, lehami) 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_cpu.py` | E1, E7 (기준 행 R 포함), T2, V-jac |
| `run_pm_cpu.sh` | 모든 job 을 하나씩, job 마다 MemoryMax (기본 8G) 와 swap 없음으로 돌림 |
| `tests/test_pm_cpu.py` | 시험 (값을 찍지 않고 key, 꼴, 길의 같음만 봄) |

## 행과 공간

- 행 (13.4, seed 마다 checkpoint 하나):
  - C = PT-C mid4 seed 0–2 (`train_runs/cloth_mid4/PTC_s<S>`, 61,170 step).
  - M = seed 0–2 (`M_s<S>`, 61,170).
  - B = DINO-WM mid4 seed 1–3 (`train_cloth_sim_h1f5_mid4_s<S>`, epoch 15).
- 공간 (13.3): 모두 C 의 표준화 공간 (mid4 token 통계) 이다. B 는 raw token 에서 돌므로 x_std → raw → B → raw′ → std 로 감싸 Jacobian 이 S⁻¹JS 가 되게 한다.
- frame: LC6-patch 의 평가 token (counts.npz 의 episode 차례, raw 0, 5, …, 60) 의 앞 row 를 쓴다. set 은 1.00 배 nine/ind, 2.48 배 nine/a248, 4.2 배 pr420/a420 이다.
- action:
  - C, M: lc6p_eval.fs_actions 와 mid4 의 action 통계 (그 평가와 같음) 로 낸 뒤 model 의 action_encoder 로 embed 한다.
  - B: dataset 의 정규화 action (B 의 ind_train 통계, 30 차원 step action, m4_dino_eval 과 같음) 을 B 의 encode_act 로 embed 한다.
- frame k 로 가는 one step 은 step k − 1 의 action 을 쓴다:
  - C: q = x_{k−1}, p = p_causal_last(x_{k−4..k−1}) (lc_eval.forward 와 같음).
  - M: MModel.step (proprio_encoder(0)).
  - B: VWorldModel rollout 의 첫 predict (history 1).
  - 시험 2 가 세 행의 one step 을 각 평가 길 (lc6p_eval.run_batch, m4_mmodel_v2.run_batch, B 의 rollout 의 줄) 과 상대 1e-5 안에서 견준다.

## 명령과 출력 (`runs/ptc_mech/cpu/`, 덮어쓰지 않음)

- `e1` (4.2, 13.3): frame 4 로 가는 one step 이다.
  - 출력은 7 × 7 부분 격자의 49 token 의 Δ 다 (C 는 Δq_i, B 와 M 은 다음 token − 입력 token).
  - 입력 196 token 마다 J_ij 를 vector-Jacobian 곱으로 낸다. 출력 token 마다 방향 넷 (표준 정규, default_rng(0), 모든 행에 같음) 을 쓰고, J_ij² ≈ 평균 \|rᵀ ∂Δ_i/∂x_j\|² 다.
  - LS = 3 × 3 이웃 (가장자리에서 잘림) 의 J² 합 ÷ 모든 j 의 합이다. C 는 q 와 p 를 합한다.
  - P (C) = Σ J(p)² ÷ (Σ J(q)² + Σ J(p)²) 다.
  - episode 는 set 마다 row 0–7 이다.
  - 출력: `e1/<row>_s<S>.npz` 의 J2q/<set>, J2p/<set> (episode, 49, 196), LS/<set>, P/<set> (episode). json 에 seed 값 (episode 평균) 을 적는다.
- `e7` (4.4, 17.2):
  - rollout 은 실제 frame 에서 시작한다 (C 는 0–3, B 와 M 은 3). frame 4–12 를 낸다.
  - C: cos(Δq_i, p_i) (p_i 는 그 step 에 들어가는 state 의 p) 와 \|Δq_i\| ÷ \|p_i\|, step 4–12.
  - 세 행: 이어짐 cos(Δz_k,i, Δz_k−1,i), step 5–12. Δz_4 = z_4 − 실제 z_3.
  - 기준 행 R: Δq = x_k − x_{k−1}, p = 실제 episode 의 p_interp_series (frame k − 1). 같은 함수를 쓴다.
  - episode 는 row 0–19 이다.
  - 출력 `e7/<row>_s<S>.npz`, `e7/R.npz`: set 마다 episode 의 중앙값 (cos_qp, ratio, cont). json 의 seed 값은 token, step, episode 에 걸친 중앙값 (13.2) 이다.
- `t2` (16.4): 시작 t = 3–10 이다.
  - 실제 맥락에서 t + 1 을 one step 으로 내고, 그 예측을 다시 넣어 t + 2 를 낸다 (C 는 자기 (q, p), B 와 M 은 자기 token).
  - e1 = \|ẑ_{t+1} − z_{t+1}\|² ÷ \|z_t − z_{t+1}\|², e2 = \|ẑ_{t+2} − z_{t+2}\|² ÷ \|z_t − z_{t+2}\|² (visual 196 × 384).
  - set 은 1.00 배, 4.2 배, 2.48 배, row 0–19 이다.
  - 출력 `t2/<row>_s<S>.npz` 의 e1/<set>, e2/<set> (episode, 8). json 에 ρ = 평균 e2 ÷ 평균 e1.
- `vjac` (7절 V-jac): 작은 float64 token model 에서 vector-Jacobian 곱이 중앙 유한 차분과 상대 1e-3 안이다. 같은 episode 의 E1 을 두 번 내면 bit 같음은 시험이 본다.

판정의 bootstrap, 세 seed 의 평균, 표시 (4.2, 13.2, 16.4, 17.2) 는 report 가 이 file 들로 낸다.

## RAM 과 시간

- 평가 token 은 memmap 에서 set 마다 그 episode 만 읽는다. job 하나의 RSS 는 B 가 가장 크다 (약 3.5 GiB, E1). json 에 peak RSS 와 초를 적는다.
- E1 은 episode 하나에 VJP 196 번이다. thread 넷에서 C 와 B 가 episode 하나에 1–2 분 안팎이라, row 하나 (episode 24) 는 30–60 분, 아홉 행은 5–9 시간으로 어림한다. E7 과 T2 는 row 하나에 몇 분이다.

## 실행 (Hardware, 이 머신, 학습 중이면 RAM 을 보며)

```bash
tmux new -d -s pm-cpu 'bash $DINO_WORK/results/ptc_mech/run_pm_cpu.sh all 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/cpu/run.log'
```

- 차례: vjac → e1 (C0 C1 C2 B1 B2 B3 M0 M1 M2) → e7 (R, 같은 아홉) → t2 (같은 아홉). 끝난 job 은 건너뛴다.
- `e1`, `e7`, `t2` 를 인자로 주면 그것만 돈다.
- env: PM_CPU_THREADS (기본 8), PM_CPU_MEM (기본 8G).
- job 하나가 실패하면 `cpu/CPU_FAILED` 를 쓰고 멈춘다. 끝 표시는 `cpu/CPU_<e1|e7|t2>_DONE` 이다.

## 시험 (`tests/test_pm_cpu.py`, CPU)

- 통과 file 의 sha.
- 세 행의 one step 과 C, M 의 rollout 이 평가 길과 같다.
- V-jac. E1 의 두 run 이 bit 같다 (chunk 49 와 25). 이웃 수 4, 6, 9.
- e1, e7, t2 의 key 와 꼴, 두 번째 run 은 거절.
- V-real (17.4): R 의 cos(Δq, p) 가 numpy (float64) 로 따로 낸 값과 1e-3 안이다 (pm_cpu 는 float32 로 셈).
- runner (가짜 python): job 차례, 다시 시작하면 모두 건너뜀, 실패하면 CPU_FAILED.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_cpu.py
```
