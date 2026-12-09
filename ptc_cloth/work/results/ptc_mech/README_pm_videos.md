# PT-C 기전 영상 (설계 8절, Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 의 8절이다. CPU 만 쓰고 모델은 다시 돌리지 않는다.

| file | 하는 일 |
|---|---|
| `pm_videos.py` | 평가가 저장한 rollout token 을 decoder 쌍으로 그려 영상, PNG, videos.json, README.md 를 쓴다 |
| `tests/test_pm_videos.py` | 시험 (값을 찍지 않음) |

## 판 둘

- rows: GT | DINO-WM mid4 (B) | M | PT-C mid4 (C) | E3 | E6 | E4 | E5
  - B 는 `dino_mid4.npz` 의 mid4_s2_e15 이다. M 과 C 는 seed 1 의 epoch 30 이다. seed 는 앞 영상 (`results/cloth_mid4/videos_followup/videos.json` 의 seeds) 과 같다.
  - E3, E6 은 seed 0 의 epoch 30 이다. E4, E5 는 `dino_pm.npz` 의 E4_s0_e15, E5_s0_e15 이다 (E5 는 e5_choice.json 이 고른 판).
  - episode 는 4.2 배 (pr420/a420) 의 row 0, 50 과 1.00 배 (nine/ind) 의 row 0 이다.
- e2: GT | C | C, p swapped (E2 가) | C, p shuffled (E2 나)
  - C seed 1 의 epoch 30, 4.2 배 row 0 이다.
  - E2 file 의 meta pair_sha256 이 C file 의 sha256 과 다르면 멈춘다.

## 그리는 법

- 평가 file 의 `video_tokens/<set>/<row>` (row 0, 50) 를 그린다. 그리는 법은 `results/video_tools/vt_cloth.py` 와 같다.
  - LC6-patch 의 decoder 쌍을 쓴다. episode 번호 n 이면 D_(n mod 2) 다.
  - 13 frame 을 3 fps 로 보인다.
  - step 4, 8, 12 의 PNG 를 남긴다.
  - label 은 영문이다.
- vt_cloth.make 는 one step 판도 늘 만든다. 저장 file 에는 one step token 이 없으므로 rollout 판만 만드는 같은 loop 를 이 file 에 썼다. vt_cloth, onestep_videos, lc6p_videos, vt_png 는 고치지 않고 부른다.
- 2.48 배 (nine/a248) 는 저장 token 이 없어 그리지 않는다. videos.json 의 not_drawn 에 적는다.
- 평가 file 이나 label 이 없는 행은 판에서 빼고 videos.json 의 missing 에 적는다. 예를 들어 E4 의 평가가 아직 없으면 그렇다. 평가가 나온 뒤 새 폴더로 다시 돌리면 된다.

## 확인 (적기만 하고 멈추지 않음)

- px_steps_differ: CPU 로 그린 천 px 가 저장된 px/roll (PT) 이나 px/roll_shared (DINO-WM) 와 다른 step 수 (step 4–12)
- roll_mean_rel_max: step 4–12 의 평균 token 과 저장 roll_mean 의 상대 차. 저장 token 은 float16 이다.
- frames_0_3_equal_eval_tokens: frame 0–3 이 평가 token 과 같은지. DINO-WM 칸은 자기 encode_obs 를 쓰므로 false 다 (앞 영상과 같음).

## 실행

```
cd $DINO_WORK/thread0-clothsize && source repro/env.sh
tmux new -d -s pm-videos 'CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_mech/pm_videos.py --out $DINO_WORK/runs/ptc_mech/videos --threads 6 2>&1 | tee $DINO_WORK/runs/ptc_mech/videos.log'
```

episode 는 rows 판 셋, e2 판 하나다. 몇 분이면 끝난다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_videos.py
```
