# PT-C 의 학습된 동역학 진단 (Coder1, 2026-12-08)

계획: `results/lab/design/20261208_ptc_dynamics/plan.md` (ebdc8fa8). 학습은 없고, 저장된 PT-C 로 CPU 에서 inference 만 한다. 통과한 `pm_p_roll.py` (data, Row, rollout, draw_px) 와 `pm_p.py` (d_of, VREAD) 를 고치지 않고 import 한다.

| file | 하는 일 |
|---|---|
| `pm_dyn.py` | roll (행 하나의 모든 set 과 조건), summary (계획의 양) |
| `run_pm_dyn.sh` | C_s0–2, B_s2, B_s3, M_s0–2 를 하나씩 roll 한 뒤 summary (각 8 GB 상한) |
| `tests/test_pm_dyn.py` | 시험 (값을 찍지 않음) |

## 사실 (계획 2절의 물음)

- p 는 따로 표준화하지 않는다. 학습 (`lh_common.sg_momentum`, FD_DT 1.0) 과 평가 (`lc_eval.forward`) 모두 표준화한 q 에 `p_causal_last` (fd_dt 1) 를 쓴 값을 그대로 model 에 넣는다. 그래서 p = 0 은 이 공간의 속도 0 이다.
- PT-C 의 한 step (`lc6p_models.FreePredictor`): [q_i, p_i, e(u)] → (dq, dp), q′ = q + dq, p′ = p + dp.

## 조건 (open-loop, step 앞의 hook)

| 조건 | step 에 넣는 p |
|---|---|
| orig | model 의 p (hook 없음) |
| init0 | 시작 p 만 0, 그 뒤 model 의 p |
| pers0 | 모든 step 에서 0 (model 의 dp 는 계산하지만 다음 입력으로 쓰지 않음) |
| ainit_m1, ainit_0p5, ainit_2 | 시작 p × α (α = 0 은 init0, 1 은 orig) |
| astep5_m1, astep5_0, astep5_0p5, astep5_2 | step 5 의 p 만 × α |
| sg | p_causal_last(z_{f−4 … f−1}), 관측 또는 예측한 q (창 안의 실제 frame: step 1–4 에서 4, 3, 2, 1, 그 뒤 0) |
| E5 | q̂(f) = q(frame 3), model 없음 |

teacher-forced one step 은 실제 frame 에서 낸 p (tf orig) 또는 0 (tf zero) 을 넣는다.

## 속도 (계획 3절)

- v_GT(f) = p_causal_last(x_{f−3 … f}).
- v_pred(f): open-loop 은 예측 열 z_{f−3 … f} (앞 step 에는 실제 frame 이 섞임), teacher-forced 는 [x_{f−3}, x_{f−2}, x_{f−1}, q̂(f)].
- p_int(f): frame f 를 내는 step 에 들어간 p 다. open-loop 은 hook 뒤의 p, teacher-forced 는 실제 p 입력이다.
  - 이 셋은 한 frame 차이가 있다. p_int 는 frame f−1 에서의 속도이고, v_pred 와 v_GT 는 frame f 에서의 속도다 (계획 3절의 정의 그대로).
- cos 에서 빼는 문턱: ID 세 set 의 실제 표본 (episode, step 1–9, token) 의 ‖v_GT‖ 의 10 번째 분위수 하나다. 뺀 비율을 적는다. 크기의 비는 합의 비이고 빼지 않는다.
- 비례 맞춤: ID open-loop orig 의 step 1–9 의 모든 token 과 차원에서 v_pred ≈ c · p_int (원점을 지나는 최소제곱) 를 맞춘다. R² = 1 − SSE ÷ Σ‖v − v̄‖² 이다. OOD 에는 같은 c 를 쓴다.

## 확인 (계획 9, 12절, roll 마다 json 에)

- V-hook: orig 의 q 와 p 가 `pm_p_roll.rollout` 과 bit 같다. 또 P 의 저장 token (`runs/ptc_mech/p/tokens`, `pmom`) 과도 bit 같다 (ind, a248, a420, episode 20 개로 돌릴 때만 통과 조건).
- V-orig: 저장 GPU 평가 (`runs/cloth_mid4/eval/PTC_s<k>_e30.npz`, M 도) 의 roll_mean 과 상대 1e-3 안.
- V-zero: pers0 의 p 입력이 모두 정확히 0.
- V-sg: 이 file 의 SG 가 `pm_p_roll.Row.p_ctx` 와 bit 같다.
- V-copy: copy1 (= (x_{f−1} − x_f)²) 이 저장 z1/copy 와 상대 1e-4 안.
- 확인 하나라도 실패하면 npz 를 쓰지 않고 멈춘다.

## 출력

- `runs/ptc_mech/dyn/<row>.npz`, `<row>.json`: key 는 `pm_dyn.py` 의 docstring 에 있다.
- `runs/ptc_mech/dyn/summary.json`: seed 마다의 값과 C 세 seed 의 평균과 범위. 4.2 배의 u 는 orig, pers0, sg 에서 낸다 (pm_p 의 u 식, frame 4–12).
- 끝 표시: `runs/ptc_mech/dyn/DYN_DONE`.

## 실행 (Hardware)

```bash
tmux new -d -s pm-dyn 'cd <root>/thread0-clothsize && source repro/env.sh && bash <root>/results/ptc_mech/run_pm_dyn.sh 2>&1 | tee -a <root>/runs/ptc_mech/dyn/run.log'
```

- 어림: episode 2 개, set 둘의 smoke 가 18 초였다 (thread 8). 행 하나 (episode 20, set 일곱) 는 C 가 10–15 분, B 와 M 은 더 짧을 것으로 본다.

## 시험

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -I results/ptc_mech/tests/test_pm_dyn.py
```

- 모든 key 와 꼴, frame 의 NaN 배치를 본다.
- pers0, sg, astep5_m1, init0, copy3, v_GT 의 크기, tf orig 를 시험 안에 따로 쓴 loop 로 다시 내어 bit 같은지 본다.
- 음성 대조: orig 의 p 입력은 0 이 아니어야 하고, q 를 한 칸 바꾼 rollout 은 bit 같지 않아야 한다.
- B_s2 의 key, summary 의 key 와 유한성, 그리고 가짜 python 으로 runner 의 차례와 멈춤을 본다.
