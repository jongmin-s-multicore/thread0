# PT-C mechanism: 후보 P (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 의 29절이 후보 P 를 정한다. code 로 옮기며 정해지지 않았던 칸은 51절이 정했다. 모두 CPU 에서 저장 checkpoint 로 하고, 새 학습은 없다.

| file | 하는 일 |
|---|---|
| `pm_p_roll.py` | roll (행마다 rollout 을 다시 내어 token, p, 천 pixel 저장), vrerun (V-rerun), oracle (M3 의 바꿈 rollout), voracle (V-oracle) |
| `pm_p.py` | probe (크기 probe 와 V-probe), m1, m2, m3, vaccel (V-accel) |
| `run_pm_p.sh` | 전체 사슬 (tmux, CPU, 8G 상한, 하나씩) |
| `tests/test_pm_p.py` | 시험 (값을 찍지 않음) |

## 행과 set (29.1, 51.10, 51.11)

| 조건 | 행 label | checkpoint |
|---|---|---|
| mid4 | B_s1..3 | DINO-WM mid4 epoch 15 |
| mid4 | M_s0..2, C_s0..2 | train_runs/cloth_mid4 의 61,170 step |
| 아홉 크기 | all9lr_s1, s2 | DINO-WM all9-lr epoch 30 |
| 아홉 크기 | PTC9_s0, s1 | LC6-patch PT-C 61,170 step |
| 아홉 크기 | RTF_s0..2 | recipe split R-TF 61,170 step |
| 아홉 크기 | RTFq_s1 | recipe split R-TF-q 61,170 step |

- RTF_s0 의 weight 는 Colab fetch 사본이다. Lab 의 말대로 읽기만 하고, `runs/lab/hardware/hf_ptc/ptc_split_s0_weights.sha256` (59856cf7) 으로 config.json 과 weight 의 sha 를 확인한다.
- set label:
  - mid4: ind (nine/ind), a200, a248, a420 (pr420/a420)
  - 아홉 크기: ind, a420, a010 (ln1/a010)
  - episode 는 set 마다 row 0–19 다.
- 한 step:
  - mid4 의 세 행: 통과한 `pm_cpu.Row` 를 그대로 쓴다.
  - all9lr: 같은 B 의 줄을 LC6-patch 통계로 쓴다.
  - PTC9, RTF, RTFq: lc_eval.forward 의 step (predictor([q, p], a)) 을 쓴다.
  - mid4 는 m4_mtrain_v2 의 mid4 바꿈 안에서 돌고, 아홉 크기는 바꿈 없이 돈다. 그래서 process 하나에 조건 하나다.

## 출력 (`runs/ptc_mech/p/`, 덮어쓰지 않음)

- `tokens/<row>/<set>.npy` (20, 13, 196, 384) float32: 조건의 표준화 공간이다. frame 0–3 은 실제이고 4–12 는 rollout 이다.
  - float32 로 둔다. M1 이 이 값의 이차 차분을 내기 때문이다.
- `pmom/<row>/<set>.npy`: C 류 (C, PTC9, RTF) 만 있다. p_3 (실제 frame 0–3 의 causal p) 과 각 step 뒤의 p_4 … p_12 를 담고, frame 0–2 는 NaN 이다.
- `px/<row>/<set>.npy` (20, 13): rollout 의 천 pixel 이다. 표준화를 되돌린 token 을 공유 decoder D_(n mod 2) 로 그리고 세며 (lc6p_vread), frame 0–3 은 NaN 이다.
- `roll_<row>.json`, `v_rerun.json`, `v_oracle.json`, `v_accel.json`
- `probe_<cond>.json` 과 `probe_<cond>_w.npy`
- `m1.json` 과 `m1_<row>.npz`, `m2.json`, `m3/<row>.npz` 와 `m3/<row>.json`, `m3.json`
- json 의 key 는 Analyst 에게 보낸 꼴 그대로다. m1, m2, m3 에는 "seeds" 칸이 더 있다: B [1,2,3], M [0,1,2], C [0,1,2], all9lr [1,2], PTC9 [0,1], RTF [0,1,2], RTFq [1].

## 방법 (29.2–29.5, 51)

- probe:
  - 맞춤 frame 은 범위 안 학습 크기의 test row 20–59 의 13 model frame 이다. mid4 는 a060, a080, a125, a160 이고, 아홉 크기는 아홉 set 이다.
  - 목표는 ln(px_pair) 이다 (`runs/lc6_patch/stage0/vread.npz`). px ≤ 0 인 frame 은 빼고 그 수를 적는다.
  - PCA 64 는 중심화한 맞춤 frame 의 Gram 으로 낸다 (float64 block).
  - 64 score 와 목표를 표준화한 ridge 를 쓴다. 꼴은 (ZᵀZ/n + λI)β = Zᵀy/n 이고, λ 는 10⁻³ … 10³ 에서 episode 5 겹 교차 검증으로 고른다.
  - w 는 예측의 기울기를 표준화 token 공간에서 단위 길이로 만든 것이다. 큰 쪽을 가리킨다.
- V-probe:
  1. row 0–19 의 R² 가 0.80 이상이다.
  2. 1.00 배와 범위 밖 set 의 평균점으로 낸 OLS 기울기가 0.8–1.2 다. 평균점은 mid4 넷, 아홉 크기 셋이다.
  3. row 0–19 의 episode 마다 13 frame 의 Pearson 을 내고, 그 중앙값이 0.5 이상이다.
- 가속 (step k = 4..12):
  - C 류: p_k − p_{k−1}. 실제 쪽은 lehami p_interp_series (fd_dt 1) 의 차분이다.
  - 그 밖: z_k − 2z_{k−1} + z_{k−2}. frame 2, 3 은 실제다.
- M1:
  - φ = −σ(a_model,w − a_real,w) 이다. σ 는 a010 만 −1 이다.
  - φ̃ 는 episode × step 의 평균 비다.
  - bootstrap 은 set 마다 default_rng(0) 으로 10,000 번 한다. 행 값은 seed 평균이고, 구간은 draw 마다의 평균으로 낸다.
  - k_spring 은 a200, a248, a420 의 d 에 대한 원점 직선이다. d 는 100 episode 의 실제 pixel 로 낸 mid4 후속의 R, d 다.
- M2 (a420):
  - Φ 는 φ 의 누적이고, g = −ln(px_roll/px_pair) 다.
  - episode 마다 아홉 점의 ρ 와 β (절편 있는 OLS) 를 낸다. 그 중앙값을 쓰고, β 중앙값의 구간은 bootstrap 으로 낸다.
- M3 (B, M, C 의 아홉 run):
  - step 마다 가속의 w 성분을 실제의 값으로 바꾼다.
    - 이차 차분 행: z_k ← z_k − ⟨a_model − a_real, w⟩ w
    - C: p_k ← p_k − ⟨Δp_model − Δp_real, w⟩ w
  - 대조는 무작위 단위 방향 다섯이다. default_rng(0) 정규분포를 w 와 서로에 대해 Gram–Schmidt 했다.
  - u(4.2) = g/d 이다. g 는 20 episode 의 Sw 비이고, d 는 100 episode 의 set 상수다.
  - ind 의 e 와 E1 은 바꿈 전후 모두 적는다. E1 의 한 step 도 같은 바꿈을 쓴다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p.py
```

시험은 episode 한두 개로 다섯 행의 rollout, V-oracle, probe (row 4 개), oracle, m1–m3 를 돌린다. key 와 꼴만 본다.
