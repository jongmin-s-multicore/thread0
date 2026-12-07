# cloth mid2: 평가, report, 영상 (cloth mid4 후속 Part 3, Coder, 2026-12-07)

설계 `results/lab/design/20261207_cloth_mid4_followup/design.md` 17.2–17.7, 18.3절 (1c9ccd2f) 에 따라 만들었다. 이 file 은 mid2 의 값이 나오기 전에 썼다. 학습은 `README_m2_train.md` 다.

통과한 file 은 고치지 않는다: `results/cloth_mid4/m4_eval.py`, `m4_dino_eval.py`, `m4_report.py`, `m4_videos_f.py`, `m4_train.py`, lc6_patch 의 `lc6p_eval.py`, video_tools 의 `vt_cloth.py`, thread0-clothsize 의 `repro/colab/ckpt_tools.py`.

| file | 하는 일 |
|---|---|
| `m2_dino_eval.py` | B-mid2 의 merge 확인 (`merge_check`) 과 평가 (`eval`: 통과한 m4_dino_eval 에 mid2 의 model 목록) |
| `m2_report.py` | mid2 안의 표 (17.4) 와 9 → 4 → 2 의 Δg (17.5, 18.3) |
| `m2_videos.py` | GT \| DINO-WM mid2 \| PT-C mid2 |
| `run_m2_eval.sh` | Hardware 가 실행하는 차례: merge, eval, report, videos |
| `tests/test_m2_eval.py` | 시험 |

모든 단계에서 mid2 의 환경 변수를 준다: `M4_DATA=data_ssd/cloth_mid2`, `M4_ACTIONS=…/mid2_actions.h5`, `M4_TRAIN_ROOT=train_runs/cloth_mid2`.

## B-mid2 의 merge 와 평가

- merge:
  - `ckpt_tools.py merge` (통과, 그대로) 로 predictor_multi.py 의 state (epoch 14 = 57,750 step, 15 = 61,875 step) 를 `train_runs/outputs/train_cloth_sim_h1f5_mid2_s0/checkpoints/model_{14,15}.pth` 로 옮긴다.
  - decoder 는 base model 의 것이다. mid4 와 같은 길이다.
  - `merge_check` 는 predictor, action, proprio encoder 의 tensor 가 state 와 같은지, epoch, decoder 가 base 와 같은지 본다.
- 평가는 통과한 `m4_dino_eval.py` 를 그대로 부른다. 바꾸는 module 이름은 셋이다.
  - MODELS: mid2_s0_e14, mid2_s0_e15.
  - mid4L 의 V-list: mid2 에는 그런 run 이 없어 쓰지 않음으로 적는다.
  - V-pred: 저장된 평가에 mid2 가 없어 쓰지 않음으로 적는다.
- z1_std 는 M4_DATA 의 통계, 곧 C-mid2 의 통계 공간이다.
- 출력은 `runs/cloth_mid2/eval/dino_mid2.npz / .json` 이다. key 는 dino_mid4 와 같은 꼴이다.

## C-mid2 의 평가

- 통과한 `m4_eval.py` 를 mid2 의 환경으로 부른다. 출력은 `runs/cloth_mid2/eval/PTC_s0_e26..30.npz` 이고, key 는 PT-C 의 것이다.
- run 의 config 에 적힌 action 통계가 mid2 의 행에서 낸 값과 다르면 m4_eval 이 멈춘다 (시험 4).

## report (`runs/cloth_mid2/report/m2_values.json`, `m2_tables.md`)

- A. mid2 안 (17.4):
  - m4_report 의 표를 mid2 로 바꾸고 그 함수를 쓴다.
    - 범위 안: 0.80, 1.00, 1.25. G2 는 0.80 과 1.25 가 0.20 이하, 1.00 이 0.10 이하.
    - 끝 크기: 0.80, 1.25.
    - 범위 밖: 0.60, 0.40, 0.26, 0.10, 1.60, 2.00, 2.48, 4.2.
  - 행:
    - C-mid2 는 checkpoint 다섯의 평균이고, 넷 이상 gate 를 넘어야 한다.
    - B-mid2 는 둘의 평균이고, 둘 다 넘어야 한다.
  - bootstrap 은 m4_report.oor_draws 의 법 (13.1) 이다.
  - D2 = u(B-mid2) − u(C-mid2) 와 구간을 낸다. 표시는 6.2 의 이름만 빌리고, seed 범위 조건은 없다.
  - gate 를 넘지 못한 행이 있으면 값만 적는다.
- B. 9 → 4 → 2 (17.5, 18.3):
  - Δg = g(DINO-WM) − g(PT-C) 다.
  - 행:
    - 아홉: all9-lr seed 1, 2 의 e26–30 (seed 평균의 평균) 과 LC6-patch PT-C s0.
    - 넷: 기준 B seed 1–3 의 run-checkpoint 다섯과 C seed 0. C seed 1, 2 는 옆에 적는다.
    - 둘: B-mid2 와 C-mid2.
  - 크기:
    - 0.10 과 4.2 는 세 조건;
    - 0.40, 0.26, 2.00, 2.48 은 넷과 둘;
    - 0.60, 1.60 은 둘.
  - 구간은 18.3 의 법이다. 조건, 크기, 양 (rollout, one step) 마다 `default_rng(0)` 을 새로 열고 범위 밖 set 의 episode 만 10,000 번 뽑는다. 두 행에 같은 무게를 쓴다.
  - 문장 (17.5, 값 전에 정함):
    - 부호가 조건 사이에서 바뀌면 그것을 먼저 적는다.
    - "학습 크기를 좁힐수록 PT-C 와 DINO-WM 의 차가 크다 (서술, 조건마다 seed 하나, 세 점)".
    - "학습 크기를 좁힐수록 차가 작다 (…)".
    - 그 밖은 "차의 순서가 크기를 좁힌 차례와 같지 않다" 나 "구간이 겹친다".
  - 함께 적는 단서: 학습 길, 정밀도, step, card (all9-lr 은 predictor_multi_lr.py, 123,750 step, RTX 3090 Ti).
- 확인: V-complete, V-card (C-mid2 와 B-mid2 의 평가가 RTX 3090 Ti, 학습 card 를 적음), V-read-D, 입력 불변.

## 영상 (17.7, `results/cloth_mid2/videos_s0`)

- 칸은 GT \| DINO-WM mid2 (epoch 15) \| PT-C mid2 (step 61,170) 이고, label 은 영문이다.
- episode:
  - 범위 밖 여덟 크기 (0.60, 0.40, 0.26, 0.10, 1.60, 2.00, 2.48, 4.2) 의 row 0 과 50;
  - 범위 안 0.80, 1.00, 1.25 의 row 0.
- mp4 와 png 의 이름에 `_s0` 를 붙이고, videos.json 과 README 의 경로도 고친다 (`m4_videos_f.seed_names`).

## 실행

```
bash $DINO_WORK/results/cloth_mid2/run_m2_eval.sh merge
tmux new -d -s m2-eval 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid2/run_m2_eval.sh eval 2>&1 | tee -a $DINO_WORK/runs/cloth_mid2/eval.log'
bash $DINO_WORK/results/cloth_mid2/run_m2_eval.sh report
bash $DINO_WORK/results/cloth_mid2/run_m2_eval.sh videos
```

eval 은 RTX 3090 Ti 에서만 돈다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_eval.py
```

만든 run 을 쓴다. B-mid2 의 state 는 mid4 seed 0 의 epoch 14, 15 의 state 이고, C-mid2 는 C seed 0 의 weight 에 mid2 의 action 기록을 넣은 config 다.

1. 통과한 file 이 바뀌지 않았다. bash -n. sums.
2. merge 를 한다.
   - merge_check 가 통과하고, 통과한 mid4 s0 의 merge 된 checkpoint 와 tensor 가 같다.
   - tensor 하나를 바꾸면 실패한다.
3. m2_dino_eval (CPU, set 마다 1 episode):
   - dino_mid4 의 key 꼴이 mid2 의 label 로 있고, 통계는 M4_DATA 의 것이다.
   - M4_DATA 가 mid2 가 아니거나 출력이 이미 있으면 거절한다.
4. mid2 환경의 m4_eval: PT-C key 와 label 이 맞고, mid4 의 action 기록이 든 config 는 거절한다.
5. report:
   - 넷의 두 행의 g (점) 가 통과한 m4_values.json 과 같다.
   - 둘의 PT-C g 구간이 넷의 것과 같다 (조건마다 새 rng, 같은 set).
   - 4.2 배의 Δg 구간이 따로 짠 셈과 같다.
   - A 부분과 V-complete 를 보고, 문장 규칙을 본다.
6. 영상 하나: 칸, `_s0` 이름, json 의 경로.
7. 가짜 interpreter 로 run script 를 돌린다: merge 명령줄, card 규칙, eval 명령줄과 mid2 환경, report 와 videos, 발산.
