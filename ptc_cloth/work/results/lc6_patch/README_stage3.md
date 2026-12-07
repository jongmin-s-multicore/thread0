# LC6-patch Stage 3 code: 평가와 report (Coder, 2026-11-30)

설계는 `results/lab/design/20261130_lc6_patch/design.md` 의 5, 6절 (14:42:01Z 의 더함 포함) 이고, Engineer 의 기준은 `results/lab/shared/engineer/20261130_lc6_patch.md` 의 E1–E6 이다. 이 file 은 값이 나오기 전에 썼다. Stage 0 과 Stage 1–2 의 file (`SHA256SUMS_stage0`, `SHA256SUMS_stage1`) 은 고치지 않았다.

## file

| file | 하는 일 |
|---|---|
| `lc6p_eval.py` | run-checkpoint 하나의 평가 (GPU). 학습한 card 에서 돌린다 |
| `lc6p_report.py` | 열두 run 의 gate, 범위 밖 양, 가설 표시 (CPU) |
| `run_stage3.sh` | `eval <seed>` (card 하나의 여섯 arm × checkpoint 다섯), `report` |
| `tests/test_stage3_eval.py` | 평가의 시험 (가짜 Stage 0, CPU) |
| `tests/test_stage3_report.py` | report 의 시험 (결과를 아는 가짜 평가 file) |

## 평가 (`lc6p_eval.py`, 설계 5.1, 5.2)

- model: `lc6p_models.build(kind, arm)` 에 `weights_step<N>.pt` 를 strict 로 넣는다. label 은 `<kind><arm>_s<seed>_e<k>` 이고 k 는 26–30 이다 (step 53,014 … 61,170 = 61,170 의 26/30 … 30/30, lc_analyze 의 KS).
- frame: Stage 0 의 평가 token (열일곱 set, counts.npz 의 episode 차례, float16) 의 raw 5k (k = 0–12) 다. 학습과 같이 표준화한다 (PT 는 차원마다, PV 는 평균 token 을 평균 token 의 통계로).
- action: eval_sets.h5 의 그 set 의 raw 6 차원이다. 학습 통계 (`lc6p_train.action_table`) 로 z-score 하고 NaN 은 0 으로 바꾼다. raw 5t … 5t + 4 를 "(n f) d" 로 이어 model step t 의 30 차원으로 만든다. 통계가 run 의 config.json 기록과 다르면 멈춘다. set 마다 counts.npz, token index, eval_sets.h5 의 episode 이름이 같은지 본다.
- step: LC-fs 의 lehami_fs 와 같다. `lc_eval.forward("lehami", …)` 를 고치지 않고 부른다.
  - rollout: 실제 frame 0–3 에서 (q, p) 를 내고 (p 는 `p_causal_last`, float32) step 3–11 의 action 으로 아홉 step 을 가서 frame 4–12 를 낸다.
  - one step: 실제 frame k − 4 … k − 1 에서 frame k 를 낸다 (k = 4–12).
- 저장하는 것 (set 마다):
  - `z1/<set>`: 표준화한 latent 에서 one step 과 실제의 차의 제곱을 token 과 차원에 평균한 값 (k = 4–12). PT 는 token 196 개, PV 는 평균 token 이다.
  - `z1/copy/<set>`: 실제 frame k − 1 과 k 의 같은 값 (k = 1–12). E1 은 step 4–12 의 z1 ÷ copy 다 (lcfs_report 의 step 4–12 판 n3_stats).
  - `roll_mean/<set>`, `one_mean/<set>`: 예측을 token 값으로 되돌린 뒤의 평균 token (384). PT 는 196 개를 되돌려 평균하고, PV 는 평균 token 을 되돌린다. roll_mean 의 step 0–3 은 실제 평균 token 이다.
  - PT 만: `px/roll/<set>`, `px/one/<set>`. 예측 token 을 되돌려 (tok × std + mean, float32) 함께 쓰는 decoder D_(n mod 2) 로 그리고 크기 시험의 색 기준으로 천 pixel 을 센다 (`lc6p_vread.draw`, `count`).
  - PT 만: `video_tokens/<set>/<row>`. nine/ind, ln1/a010, pr420/a420 의 0, 50 번째 episode 의 rollout 이다 (13 frame, step 0–3 은 실제 token, float16).
- batch 는 20 으로 둔다 (`run_stage3.sh`). batch 크기가 다르면 값의 끝자리가 달라진다 (시험에서 확인. 같은 batch 면 bit 같다).

## report (`lc6p_report.py`, 설계 5.4, 5.5, 6)

- step 4–12: `results/lehami_lcfs/lcfs_report.py` 를 고치지 않고 import 한다. 그 안의 n3_stats 와 lc_analyze 의 step 4–12 판 (LC-fs 에서 Engineer 통과) 을 쓴다.
- decoder 읽기 (PT-A, PT-B, PT-C 의 판정):
  - Stage 0 의 `lc6p_stage0` "shared" 와 같은 parts 를 만든다. px/recon 은 vread 의 px_pair 이고, px/<label> 은 rollout, ahead1 은 one step, z1 은 평가의 값이다.
  - `in_range_gate` (G1 = P_EncDec, G2 e, G3 E1), `small_side`, `large_side`, `steps_table`, 범위 밖 set 의 E1 을 쓴다.
  - V-read-D (Stage 0 의 쌍 값이 0.90–1.10) 가 쓰는 set 을 정한다. 0.10 배 class 는 ln1/a010 이 필요하고, u_rel 로 갈 때는 bn1/a026 도 필요하다 (`lc_analyze.judge_small`, V-pos 는 probe 의 확인이라 여기서는 쓰지 않음). 4.2 배 class 는 pr420/a420 과 a248 이 필요하다.
- probe 읽기 (PV 의 값, PT 의 둘째 읽기):
  - `checkpoint_parts(dino=True)` 와 `arm_block` 에 LC 의 DINO-WM probe 쌍의 입력 (dino_all9lr.npz 의 zfit, zs, zv, z_real: 같은 고정 DINOv2 의 token 평균) 을 넣는다.
  - z_roll, z_one 은 평가의 되돌린 평균 token 이고, z1 은 평가의 값 (PV 는 표준화한 평균 token) 이다.
  - PV 의 판정은 G3 만 쓴다 (5.4). probe 의 G1, G2 는 서술이다.
  - probe 의 fit 은 LC 의 DINO-WM latent 와 counts.npz 에만 달려서 예순 run-checkpoint 에서 같다. `ProbeFitCache` 가 첫 fit 을 다시 쓴다 (lc_analyze.py, lc_common.py 는 고치지 않음). 시험에서 cache 안의 읽기가 cache 없는 읽기와 bit 같다. 쓴 fit 의 수를 meta 의 `probe_fits` 에 적는다. cache 가 없으면 run-checkpoint 마다 약 3 분이 걸렸다.
- 발산: `stage1/run_status_seed<S>.json` 의 diverged 에 있는 seed 는 읽지 않는다. 그 run-checkpoint 다섯은 G2, G3 를 넘지 못한 것으로 센다 (G1 은 null).
- 표시 (6절):
  - **H-gate**: PT-A 나 PT-B 가 gate 를 넘으면 참이다. 둘 다 n_G2 ≤ 5 이거나 n_G3 ≤ 5 이면 거짓이다.
  - **H-token**: 14:42:01Z 의 규칙을 쓴다. 발산한 seed 가 있는 꼴은 쓰지 않는다. 거짓이면 문장 둘을 붙인다.
  - **H-form**: PT-C 가 gate 를 넘는지와 PT-A, PT-B 가 실패하는지로 정한다.
  - **H-out**: X 와 PT-C 가 모두 gate 를 넘을 때만 읽는다. D = u(PT-C) − u(X) 를 seed 마다 낸다. seed 값은 checkpoint 다섯의 점 값의 평균이다. N 은 두 arm 의 seed 사이 차 가운데 큰 값이다.
    - D 가 두 seed 모두 max(0.15, 2N) 이상이면 참이고, 두 seed 모두 0.05 미만이면 거짓이다.
    - D 가 두 seed 모두 −max(0.15, 2N) 이하이면 "Hamiltonian arm 이 더 당긴다" 를 붙인다.
    - 그 set 이 V-read-D 에 실패하면 가를 수 없음이다.
  - **V-ref** (stage0.json): G1 이나 G2 가 실패하면 H-gate, H-form, H-out 은 가를 수 없음이다. G3 가 실패하면 H-token 도 가를 수 없음이다. V-ref 앞의 표시도 함께 적는다.
- 서술: gate 를 넘은 행의 0.10 배 u_edge 와 4.2 배 u_rel class 를 적는다. DINO-WM all9-lr 의 같은 도구 행, PT-C 대 PV-C 의 n_G3, PT 의 probe 둘째 읽기, PV 의 probe G1–G3, e 의 중앙값도 적는다.
- 확인: V-complete (arm 마다 run-checkpoint 다섯 × 발산하지 않은 seed 수, max_eps 0, step 4–12 의 z1 이 유한) 와 입력 file 이 실행 전후 같은지를 본다.
- report 는 값과 표시만 낸다. 판정 문장은 Designer 가 쓴다.
- 고침 (Engineer 7절, 2026-11-30):
  - PT-C 나 PV-C 에 발산한 seed 가 있으면 그 arm 의 서술 칸 (n_G3, probe 의 읽기, e 의 중앙값) 은 값 없이 "학습 발산" 이다.
  - V-complete 는 PT 의 px/roll, px/one 이 (episode 수, 13) 모양이고 step 4–12 에서 유한한지도 본다. 아닌 file 은 complete 의 `not_complete` 에 그 칸을 적는다.
  - (Engineer 8절) lc6p_tables.md 의 범위 밖 class 표에서 PT-C 에 발산한 seed 가 있으면 그 행은 값 없이 "학습 발산" 이다.

## 실행 (`run_stage3.sh`)

```bash
tmux new -d -s lc6p-s3-seed0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/lc6_patch/run_stage3.sh eval 0 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage3/eval_seed0.log'
```

```bash
tmux new -d -s lc6p-s3-seed1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lc6_patch/run_stage3.sh eval 1 2>&1 | tee -a $DINO_WORK/runs/lc6_patch/stage3/eval_seed1.log'
```

```bash
bash $DINO_WORK/results/lc6_patch/run_stage3.sh report
```

- `eval <S>` 는 `stage1/ARMS_DONE_seed<S>` 가 있어야 시작한다. 발산한 arm 은 건너뛴다. 이미 있는 평가 file 은 건너뛰므로 다시 시작할 수 있다. 끝나면 `stage3/EVAL_DONE_seed<S>` 를 쓴다.
- seed 0 은 GPU 1 (RTX 3090), seed 1 은 GPU 0 (RTX 3090 Ti) 이다. 학습한 card 와 같아야 한다 (Engineer A6).
- `report` 는 EVAL_DONE 둘이 있어야 돌고, 끝나면 `stage3/REPORT_DONE` 을 쓴다.

## 시험

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/lc6_patch/tests/test_stage3_eval.py
```

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_stage3_report.py
```

- 평가 시험은 decoder 를 만드는 code 가 DINO-WM 의 환경 변수를 쓰므로 `repro/env.sh` 를 읽은 셸에서 돌린다.
- 평가 시험이 보는 것:
  - checkpoint 이름.
  - action 이 학습 clip 의 것과 bit 같음.
  - `run_batch` 가 학습의 anchor (`sg_momentum` 의 p_anchor) 로 쓴 손 loop 와 bit 같음.
  - 가짜 Stage 0 에서 script 전체: key, 모양, step 0–3 의 NaN 과 4–12 의 유한, 다시 계산한 값과의 bit 같음, 영상 token, meta.
  - `run_stage3.sh` 의 건너뜀과 이름.
- report 시험은 실제 counts.npz 의 Real pixel 과 LC 의 DINO-WM token 평균으로, 결과를 아는 가짜 평가 file 을 만든다. 세 경우를 본다.
  - 경우 1: H-gate 참, H-token 참, H-form 거짓, H-out 거짓.
  - 경우 2: PV-B seed 1 이 발산해 H-token 이 가를 수 없음.
  - 손으로 만든 셈: 거짓, 참, V-ref 의 실패, h_out 의 문턱.
- 시험은 model 의 결과 값을 읽거나 내거나 남기지 않는다.
- 2026-11-30 에 CPU 에서 평가 시험 16/16, report 시험 21/21 (경우 4: 발산한 PT-C, PV-C 의 서술과 표, NaN pixel 수) 이었다.
