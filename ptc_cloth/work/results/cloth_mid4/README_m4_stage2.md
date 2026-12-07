# cloth mid4: 평가, DINO-WM mid4 의 재평가, report, 영상 (Coder, 2026-12-06)

설계는 `results/lab/design/20261206_cloth_mid4_ptc/design.md` 의 5–8, 13, 14절이다 (sha256 `e28e65c2`). 이 file 은 값이 나오기 전에 썼다. 학습 쪽은 `README_m4_stage1.md` 에 있다 (`SHA256SUMS_m4_stage1` bf51f619, Engineer 통과).

통과한 file 은 고치지 않고 불러 쓴다: `lc6p_eval.py`, `lc6p_dino_eval.py` (따라 씀), `lcfs_dino_eval.py`, `lc6p_vread.py`, `lc6p_decoder.py`, `results/video_tools/vt_cloth.py`, `onestep_videos.py`, `n3_stats.py` 의 E1 정의.

## file

| file | 하는 일 |
|---|---|
| `m4_eval.py` | PT-C-mid4 의 run-checkpoint 하나를 평가한다. `m4_train.swap()` 뒤에 `lc6p_eval.py` 를 그대로 부른다 |
| `m4_dino_eval.py` | DINO-WM mid4 의 run-checkpoint 일곱을 다시 읽는다 (`lc6p_dino_eval.py` 의 loop 를 따라 씀) |
| `m4_report.py` | gate, u, class, D_s, 표시, H-mid4, 서술의 양, 검사 |
| `m4_videos.py` | GT \| DINO-WM mid4 \| PT-C mid4 (`vt_cloth.make`) |
| `run_m4_stage2.sh` | Hardware 가 실행하는 차례 |
| `tests/test_m4_stage2.py` | 시험 |

## PT-C-mid4 의 평가 (`m4_eval.py`)

- `m4_train.swap()` 로 token 통계와 raw action file 을 mid4 의 것으로 바꾼 뒤 `lc6p_eval.main` 을 부른다.
  - 그래서 z1 과 copy 는 PT-C-mid4 의 표준화 공간에서 나온다 (설계 5절).
  - action 의 통계는 run 의 config.json 기록과 같아야 한다. 다르면 lc6p_eval 이 멈춘다.
- 나머지는 lc6p_eval 그대로다:
  - LC6-patch Stage 0 의 평가 token (lc_common 의 열일곱 set, 100 episode) 을 쓴다.
  - 함께 쓰는 decoder 쌍 D_(n mod 2) 로 그린다.
  - step 4–12 를 낸다: rollout 은 실제 frame 0–3 에서, one step 은 실제 k−4 … k−1 에서 낸다.
  - 저장하는 양: px/roll, px/one, z1, z1/copy, roll_mean, one_mean, 영상 token.
- `--out` 이 꼭 있어야 한다. 없으면 lc6p_eval 의 기본값이 LC6-patch 의 eval folder 다.

## DINO-WM mid4 의 재평가 (`m4_dino_eval.py`)

- run-checkpoint 일곱 (설계 14.1):

  | seed | checkpoint |
  |---|---|
  | s0 | epoch 14, 15 |
  | s1 | epoch 15 |
  | s2 | epoch 15, 그리고 epoch 14 는 mid4L s2 run 의 것 |
  | s3 | epoch 14, 15 |

  - s2 의 epoch 14 의 출처 확인 (V-list): mid4L s2 의 epoch 10, 15 가 mid4 s2 의 것과 같은 tensor 인지를 zip 목록 (tensor 마다 크기와 CRC32) 으로 본다. 같지 않으면 멈춘다.
- step 은 lc6p_dino_eval 과 같다:
  - rollout: 실제 frame 3 에서 step 3–11 의 action 으로 간다 (`lcfs_dino_eval.rollout_c4`).
  - one step: 실제 frame k−1 에서 낸다 (`cloth_size_eval.ahead`).
  - 그리기: 자기 decoder 와 함께 쓰는 decoder 쌍 둘 다로 그리고 천 pixel 을 센다.
- E1 의 공간 (설계 5절):
  - `z1_std = ((one − z_real) ÷ std)²` 의 token 과 차원 평균이다. std 는 mid4 token 통계의 차원별 값이다. `z1_std/copy` 도 같은 식이다.
  - lc6p_dino_eval 의 raw token z1 도 함께 저장한다 (V-pred 에 쓴다).
- V-pred (설계 7절):
  - one step 의 z1 (raw token, step 4–12) 을 앞 평가의 저장 값과 episode 마다 견준다. 앞 평가 file 은 seed 0, 3 이 `part_b03.npz`, seed 1, 2 의 epoch 15 가 `part_mid4.npz` 다. 아홉 크기 set 이다.
  - 앞 file 에는 token 평균이 없어서 같은 one step 예측의 z1 을 견준다.
  - 가장 큰 상대 차와 1e-3 이하인지를 적는다. 앞 file 은 RTX 3090 에서 나왔고 이번 평가는 RTX 3090 Ti 다. 설계대로 card 가 다르면 가장 큰 차를 적는다.
- 출력은 `runs/cloth_mid4/eval/dino_mid4.npz`, `.json` 이고 덮어쓰지 않는다.

## report (`m4_report.py`)

양은 모두 step 4–12 에서 낸다. 합은 episode 와 step 에 걸친다.

| 양 | 식 |
|---|---|
| P_roll, P_1 | 그린 천 pixel 의 합 ÷ Real 천 pixel 의 합 (함께 쓰는 decoder) |
| P_EncDec | 실제 token 을 같은 decoder 로 그린 값 (`runs/lc6_patch/stage0/vread.npz` 의 px_pair) 의 같은 비 |
| e | \|ln(P_roll ÷ P_EncDec)\| |
| E1 | episode 마다 nanmean(z1[4:13]) ÷ nanmean(copy[4:13]) 를 낸 뒤 episode 에 걸쳐 평균 (n3_stats 의 식, step 4–12) |
| R, d | R 은 episode 마다 Real 천 pixel 의 합의 평균이다. d = \|ln(R_s ÷ R_끝)\| 이고, 끝 set 은 작은 쪽 nine/a060, 큰 쪽 nine/a160 이다 |
| g, u, u_rel | g 는 작은 쪽 ln(P ÷ P_EncDec), 큰 쪽 −ln(P ÷ P_EncDec) 다. u = g ÷ d, u_rel = (g(s) − g(끝)) ÷ d 다 |

- bootstrap (설계 5, 14.2):
  - 범위 밖 크기마다 `default_rng(0)` 을 새로 연다. 범위 밖 set 의 10,000 번을 먼저 뽑고, 끝 set 의 10,000 번을 다음에 뽑는다 (multinomial 의 개수).
  - d 는 뽑을 때마다 다시 낸다.
  - 같은 뽑기를 run-checkpoint 열둘 (기준 일곱, PT-C 다섯) 에 쓴다. 구간은 95 % percentile 이다.
- 행의 값:
  - PT-C-mid4: checkpoint 다섯의 평균이다 (뽑기마다).
  - DINO-WM mid4: seed 값은 그 seed 의 checkpoint 평균이고, 기준 값은 쓰는 seed 의 seed 값 평균이다. seed 값의 가장 작은 값과 큰 값을 함께 적는다.
- gate (6.1): run-checkpoint 마다 범위 안 다섯 set 에서 본다.
  - G1: P_EncDec 가 다섯 모두 0.90–1.10.
  - G2: e 가 a080, ind, a125 에서 0.10 이하, a060, a160 에서 0.20 이하.
  - G3: E1 이 다섯 모두 0.80 이하.
  - PT-C 는 다섯 가운데 넷 이상이면 넘는다. DINO-WM 의 seed 는 checkpoint 가 모두 넘어야 쓴다. 쓰는 seed 가 둘보다 적으면 기준 행이 넘지 못한다.
- V-read-D: 범위 밖 set 의 P_EncDec 가 0.90–1.10 일 때만 읽는다. 아니면 "읽지 않음 (V-read-D)" 이다 (13.1).
- 표시 (6.2, rollout 의 u): D_s = u_s(기준) − u_s(PT-C) 다.

  | 표시 | 조건 |
  |---|---|
  | PT-C 가 덜 당긴다 | D_s ≥ 0.10, 아래 끝 > 0, PT-C 의 u 가 쓰는 seed 값 모두보다 작다 |
  | PT-C 가 더 당긴다 | D_s ≤ −0.10, 위 끝 < 0, PT-C 의 u 가 모든 seed 값보다 크다 |
  | 다르지 않다 | \|D_s\| < 0.05 이고 PT-C 의 u 가 seed 값의 가장 작은 값과 큰 값 사이 |
  | 가르지 못함 | 그 밖 |

  - one step 의 u 로도 같은 표를 낸다 (서술).
  - PT-C 나 기준 행이 gate 를 넘지 못하거나 PT-C 가 발산하면 표시와 class 를 내지 않고 값만 적는다 (13.2–13.4).
- class: run-checkpoint 의 점 u 로 낸다. 기준 쪽은 쓰는 seed 의 checkpoint 모두를 쓴다. 모두 1/3 이하면 kept, 모두 1/3 과 2/3 사이면 partial, 모두 2/3 이상이면 clamped, 그 밖은 가를 수 없음이다. 음수는 kept 쪽으로 센다.
- H-mid4 (6.3, 13):
  - 2.48 배와 0.26 배가 모두 "덜 당긴다" 면 참이다.
  - 둘 다 "다르지 않다" 나 "더 당긴다" 면 거짓이다.
  - 그 밖은 가르지 못함이다. 그때 붙이는 까닭: 하나만 "덜 당긴다" 면 "한쪽만 (크기)", 하나가 읽히지 않으면 "(V-read-D)", 그리고 gate 와 발산의 까닭.
  - "명확한 개선" 을 써도 되는지 (`clear_improvement_words_allowed`): H-mid4 가 참이고 다른 네 크기에 "더 당긴다" 가 없을 때다.
- 서술:
  - g_roll(k), g_one(k) 를 step 마다 적는다 (2.48, 0.26, 4.2, 0.10 배).
  - 범위 안 set 의 e 와 E1, 범위 밖 set 의 E1 을 적는다.
  - 범위 안의 ln(E1_PT-C ÷ E1_기준) 을 적는다. 기준이 gate 를 넘지 못하면 네 seed 모두로 내고 "gate 를 넘지 못한 seed 를 넣음" 을 붙인다.
  - 모든 크기의 u 와 u_rel 을 적는다.
  - 아홉 크기 model (LC6-patch 의 PT-C seed 0, DINO-WM all9-lr) 의 2.48, 0.26 배 g 와 같은 d 로 나눈 값을 적는다.
- 검사:
  - V-complete.
  - V-card: PT-C 의 학습, PT-C 의 평가, DINO-WM 의 평가가 한 card 종류다.
  - V-bridge-D: DINO-WM 의 자기 decoder 와 함께 쓰는 decoder 로 읽은 2.48, 0.26 배의 기준 u 차가 0.10 이하이고 class 가 같다. 넘지 못해도 빼지 않고 적는다.
  - dino_mid4.json 의 V-pred, V-list 를 옮겨 적는다.
  - 실행 동안 입력 file 이 바뀌지 않았는지 본다.
- 출력은 `runs/cloth_mid4/report/m4_values.json`, `m4_tables.md` 이고 덮어쓰지 않는다. 판정 문장은 Designer 가 쓴다.

## 영상 (`m4_videos.py`, 설계 8절)

- `m4_train.swap()` 뒤에 `vt_cloth.make` 를 그대로 부른다. rollout 판과 one step 판 (둘째 줄은 한 frame 앞과의 차) 이다.
  - 형식: 칸 224 px, 작은 label, 13 frame, 3 fps, `half_speed/`, `grid.mp4`.
  - step 4, 8, 12 의 PNG 를 무손실로 저장하고 sha256 을 적는다.
- DINO-WM mid4 의 seed: report 가 쓰는 seed 가운데, 2.48 배 rollout u 의 seed 값이 가운데인 seed 의 epoch 15 다. 짝수면 가운데 둘 가운데 작은 값의 seed 다. m4_values.json 에서 고르고, 고른 까닭을 videos.json 에 적는다.
- PT-C mid4 는 61,170 step 의 weight 다 (`vt_cloth.PTRef`, lc6p_models.build).
- episode: 범위 밖 여섯 set 의 row 0, 50 (열둘) 과 nine/a060, nine/ind, nine/a160 의 row 0 (셋) 이다.
- 확인:
  - DINO-WM: rollout 의 step 4–12 token 평균을 dino_mid4.npz 의 roll_mean 과 견준다. one step 의 z1 합은 dino_mid4.npz 의 z1 과 상대 1e-3 안이어야 한다. 그린 px 가 다른 step 의 수를 적는다.
  - PT-C: PTC_s0_e30.npz 와 같은 법으로 견준다.
- 그다음 Engineer 의 VV, Analyst 의 분석 (`results/lab/analysis/cloth_mid4_ptc/video_analysis.md`) 차례다.

## 실행 (`run_m4_stage2.sh`)

```bash
tmux new -d -s m4-stage2 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_stage2.sh 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/stage2.log'
```

1. sha256 을 확인한다: 이 판과 stage 1 의 sums, 불러 쓰는 통과한 file 의 sums.
2. `runs/cloth_mid4/stage1/STAGE1_DONE` 이나 `STAGE1_DIVERGED` 를 기다린다. 발산이면 PT-C 를 평가하지 않는다.
3. PT-C-mid4 의 checkpoint 다섯을 평가한다 (GPU): `runs/cloth_mid4/eval/PTC_s0_e26..e30.npz`. 학습한 card 종류가 아니면 멈춘다 (V-card).
4. DINO-WM mid4 를 다시 읽는다 (GPU, run-checkpoint 일곱).
5. report 를 낸다 (CPU).
6. 영상을 만든다 (CPU, 6 thread): `results/cloth_mid4/videos_seed0`.

- 끝난 단계는 건너뛴다. 표시 file 은 `runs/cloth_mid4/` 의 EVAL_DONE, REPORT_DONE, STAGE2_DONE, STAGE2_FAILED 다.
- 시간의 어림 (설계 11절): PT-C 평가 0.5–1 시간, DINO-WM 평가 0.5–1 시간, 영상 0.3 시간.

## 시험

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/cloth_mid4/tests/test_m4_stage2.py
```

| 시험 | 보는 것 |
|---|---|
| 1 | 작은 mid4 cache (split 마다 하나, CPU) 와 2 step 학습으로 m4_eval: lc6p_eval 의 key 와 꼴 (set 마다 episode 둘), meta 의 mid4 통계와 action, `--out` 필수 |
| 2 | m4_dino_eval (앞의 run-checkpoint 둘, set 마다 episode 둘): key, z1_std 가 std 의 범위 안, s2 의 V-list, V-pred 의 줄, 덮어쓰기 거절 |
| 3 | 답을 아는 가짜 평가 file 로 m4_report (실제 counts.npz pixel 과 실제 px_pair, 그린 값 = px_pair × 계수). 보는 것: u = g ÷ d (1e-9), 경우 A (H-mid4 참), B (거짓), C (PT-C 가 G3 를 넘지 못함), D (발산), E (기준 seed 하나), V-bridge-D, V-card, class, 덮어쓰기 거절 |
| 4 | m4_videos (`--seed 0`, nine/a248 row 0): videos.json, 확인 값, PNG |
| 5 | `run_m4_stage2.sh` 의 `bash -n`, 단계, sums |

시험은 실제 model 의 결과 값을 내지 않는다.

Sums: `SHA256SUMS_m4_stage2`.
