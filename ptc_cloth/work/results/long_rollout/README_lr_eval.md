# 긴 rollout: 평가 (Coder0, 2026-12-08)

설계 `results/lab/design/20261208_long_rollout/design.md` 의 3–7, 12, 14절이다. 생성은 `README_gen_long.md` 에 있다.

| file | 하는 일 |
|---|---|
| `lr_eval.py` | prep, eval, report, video |
| `run_lr_eval.sh` | 차례대로 돌림 (tmux, 표지 `<MODE>_DONE`) |
| `tests/test_lr_eval.py` | 시험 (가짜 file, CPU, 값을 찍지 않음) |

## frame 과 step

- model frame 은 raw 0, 5, …, 275 의 56 장이다. k = 1 … 50 은 model frame 3 + k 이고, rollout 은 frame 4–53 을 낸다.
- 창: W1 = k 1–9, W2 = 10–25, W3 = 26–50.

## prep (GPU)

- 생성 폴더의 `<size>_long/metadata.pt` 를 만든 episode 로 쓴다 (번호 차례). dataset class 가 이것을 읽는다.
- episode 마다 다음을 한다:
  - 56 frame 을 `ACWMPhysDataset.get_frames` 와 all9-lr transform 으로 읽는다. 평가 token 길 (lc6p_evaltok) 과 같다.
  - token 은 `lc6p_common.encode` 로 낸다 (float16).
  - Real 천 px 는 to_u8 + `lc6p_vread.count` 로 센다 (counts.npz 와 같은 measure).
  - Enc-Dec px 는 실제 token 을 D_(n mod 2) 로 그려 센다.
- 확인 (prep.json):
  - V-token: 이 길로 낸 nine/ind episode 0–1 의 token 이 저장 평가 token 과 상대 1e-2 안이고, uint8 frame 이 eval_sets.h5 와 같다.
  - V-gen (5, 13절):
    - 첫 13 frame 의 Real px 평균이 지금 평가 set (nine/<size>, ln1/a010, pr420/a420) 과 10 % 안이다.
    - 첫 64 step action 의 |a_t| 평균과 표준편차가 step 3–63 에서 지금 set 의 eval_sets.h5 action 과 비교된다. step 평균의 상대 차가 각각 10 % 안이면 통과다. step 마다의 가장 큰 차도 적는다.
  - clip (14절, Engineer 기록 4절):
    - float32 actions 와 commanded_actions 의 여섯 수 가운데 하나라도 1e-6 보다 다르면 그 step 은 clip 된 것이다.
    - 창의 raw step 은 W1 15–59, W2 60–139, W3 140–264 다.
    - 크기마다 episode 비율의 중앙값을 낸다. 전체를 다시 센 수가 json 의 clipped_steps 와 같은지도 적는다.
  - 생성 상태: gen_long.status (불안정 30 % 를 넘으면 읽지 않음).

## eval (GPU)

| 행 | checkpoint | rollout |
|---|---|---|
| C | train_runs/cloth_mid4/PTC_s0–2, step 61,170 | 실제 frame 0–3 의 (q, p) 에서 lehami 50 step (lc_eval.forward) |
| M | train_runs/cloth_mid4/M_s0–2, step 61,170 | 실제 frame 3 에서 model.step 50 번 (proprio_encoder(0)) |
| B | DINO-WM mid4 s1–3, epoch 15 | 실제 frame 3 에서 VWorldModel.rollout (lcfs_dino_eval.rollout_c4 의 부름) |

- action 은 step 3–52 의 것이다.
- 예측 token 을 D_(n mod 2) 로 그려 센다.
- V-repro: 같은 함수를 지금 pr420/a420 의 앞 5 episode 에 9 step 으로 돌린다. step 4–12 의 roll_mean 이 저장 평가 (runs/cloth_mid4/eval) 와 상대 1e-2 안이어야 한다. 넘지 못해도 멈추지 않고 file 의 meta 에 passed false 로 적는다.
- 출력: `runs/long_rollout/eval/<ROW>_s<k>.npz`.
  - px/roll/<size> (n, 56) 은 4–53 밖이 NaN 이다.
  - roll_mean/<size> 는 frame 0–3 이 실제다.
  - video_tokens/<size>/<row> 는 a420, ind, a010 의 row 0, 1 이다.
  - meta 를 함께 쓴다.

## report (CPU)

- P_roll(k) = Σ px_roll ÷ Σ px_EncDec, R_s(k) = Σ px_Real 이다.
- d(k) = |ln(R_s ÷ R_edge)| 이다. 끝 크기는 작은 쪽 a060, 큰 쪽 a160 이다.
- g(k) 는 작은 쪽 ln P, 큰 쪽 −ln P 다.
- u(W) = Σ g ÷ Σ d 이고, 곡선 u(k) 도 낸다.
- G-long: ind 의 e(W) ≤ 0.20 을 seed 마다 본다. C 와 B 는 둘 이상 남아야 읽는다 (12절).
- V-read-long, V-real 은 set 과 창마다 본다. 끝 크기가 넘지 못하면 그 창은 "읽지 않음 (끝 크기)" 다.
- bootstrap 은 m4_report.weights_pair 를 쓴다. 크기마다 default_rng(0) 이고, 범위 밖 set 을 먼저, 끝 set 을 다음에 뽑는다. 10,000 번이고 모든 행과 seed 에 같은 뽑기를 쓴다.
- D_W = u_B − u_C 와 6절의 표시를 낸다. 세 seed 조건은 12절대로 max u_C < min u_B 다.
- V-cont (5절): 새 data 의 W1 u_C, u_B 를 mid4 후속의 같은 양과 나란히 적는다 (runs/cloth_mid4/report_f/m4f_values.json: C 는 세 seed 의 C_u_roll 평균, B 는 base_u_roll). 차가 0.10 을 넘으면 "새 data 의 W1 이 지금 data 와 다르다" 를 붙인다. 판정을 막지 않는다.
- M 대 C 와 copy (frame 3 을 그대로 둠) 는 서술이다.
- 판정 문장은 Designer, 봉인 읽기는 Analyst 가 낸다.

## video (CPU)

- a420, ind, a010 의 row 0–1 에서 GT | B (seed 2) | C (seed 1) | M (seed 1) 이다. seed 는 mid4 후속 영상과 같다.
- frame 은 0–53 이고, k = 9, 25, 50 의 PNG 를 남긴다.

## 실행

```
tmux new -d -s lr-eval 'CUDA_VISIBLE_DEVICES=0 LR_DATA=$DATA/data/cloth_sim_long/gen bash $DINO_WORK/results/long_rollout/run_lr_eval.sh all 2>&1 | tee -a $DINO_WORK/runs/long_rollout/eval.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval.py
```
