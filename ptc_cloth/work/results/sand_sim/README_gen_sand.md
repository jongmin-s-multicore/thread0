# sand_sim 생성기 (Coder0, 2026-12-08)

설계 `results/lab/design/20261209_multi_amount/design.md` 의 1, 3, 10.2, 11, 12, 14절 (6cabc610) 이다.

| file | 하는 일 |
|---|---|
| `gen_sand.py` | 생성, smoke 와 확인, status, merge, claim 정리 |
| `run_gen_sand.sh` | smoke 와 gen (worker, 표지) |
| `tests/test_gen_sand.py` | 시험 (가짜 PyFleX, CPU, 값을 찍지 않음) |

## 장면

- PyFleX 의 GranularManip (scene 18) 이다. 새 사본 `tools/pyflex_sand` 를 쓴다 (granularmanip.patch: 7 인자 Initialize 와 입자 격자). 기존 PyFleX 는 바꾸지 않았다.
- 모래 (설계 19.1, 20): 간격 radius 0.075 의 낮은 판 격자 (높이 ÷ 밑변 약 10/28) 의 알갱이마다 축마다 ±20 % radius 의 jitter 를 주고, 책상 면에서 radius 2 배 위에서 떨어뜨린다. settle step 을 돌린 뒤가 frame 0 이다. 중심은 원점이다.
- 양마다 dim (nx, ny, nz) 과 개수 (목표 = a × 7,840 에서 2 % 안):

| 양 | dim | 개수 |
|---|---|---|
| 0.50 | 22, 8, 22 | 3,872 |
| 0.75 | 26, 9, 25 | 5,850 |
| 1.00 | 28, 10, 28 | 7,840 |
| 1.25 | 30, 11, 30 | 9,900 |
| 1.50 | 33, 11, 32 | 11,616 |
| 2.00 | 35, 13, 35 | 15,925 |
| 3.00 | 41, 14, 41 | 23,534 |

- 판: half edge (0.4, 0.9, 0.05), 중심 높이 0.9 이다. yaw 는 움직이는 방향 atan2(vx, vz) 다 (ACWM 의 꼴).
- 판의 길:
  - 반지름 2.3 에서 원점을 향해 4 frame 멈춘다.
  - 그 뒤 목표점을 차례로 향한다: 한 번에 4.5° 이내로 돌고, frame 마다 0.117 로 민다 (clip 0.16 아래).
  - 65 frame 은 밀기 세 번, 276 frame 은 13 번이다.
- frame 하나는 pyflex.step 6 번이다 (ACWM 영상의 10 fps 에 맞춤). 영상은 512 px, 16 fps, h264 crf 23 이다. action 은 frame 마다 (dx, dz, dyaw) 다.
- mask: HSV hue 15–35, S ≥ 40, V > 60 (12.5).

## split 과 seed

- S 판: a100_train 900, a075_train 300, a150_train 300 (65 frame), 모든 양의 test 50 (276 frame), dec 150 (65 frame). `--full` 은 두 배다.
- 생성 차례는 학습 → 시험 → decoder 다. 한 종류 안에서는 번호 i 를 모든 split 에서 낸 뒤 i + 1 로 간다.
- seed = 100,000,000 + 1,000,000 × 양 번호 + (train 0, test 500,000, dec 700,000) + i + 10,000 × 시도.
- 불안정 (NaN 이나 |p| ≥ 20) episode 는 다음 시도로 다시 만든다 (10 번까지).

## 확인 (smoke 의 checks.json)

- V-amount: 개수가 목표의 2 % 안.
- V-settle: frame 3 의 평균 이동 < radius 의 10 %.
- V-collapse (episode 마다, 모든 episode 가 넘어야): (1) jitter 뒤 자리에서 frame 0 까지 이동의 중앙값 ≥ radius 의 0.5, (3) 칸 0.15 마다 알갱이 최고 높이 (빈 칸 0) 의 이웃 차 99 % 값 < 0.225 (알갱이가 있는 칸이 낀 짝만). (2) 는 a100, a300 의 sheet 를 Engineer 가 눈으로 본다.
- settle step 은 `sweep` 이 고른다: 120 부터 60 씩, 양마다 episode 셋이 (1), (3), V-settle 을 넘는 가장 작은 수. 3.0 배의 r99 가 2.2 를 넘으면 시작 반지름을 r99 + 0.3 으로 바꾼다.
- V-push: 판 옆 (radius 안) 에 알갱이 10 개 이상인 frame 의 비율 ≥ 0.5.
- V-view: 판의 시작 자리 (모서리 8 개) 가 화면 안.
- V-mask: frame 3 의 평균 mask pixel 이 양의 차례이고, 개수와의 상관 ≥ 0.9.
- episode 마다 더미의 반지름 (r50, r99, 최대) 과 높이, 시작 자리의 겹침, 닿은 알갱이 수를 json 에 적는다.

## 실행

```
# sweep (settle 수 고르기) → sweep/sweep.json
CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 SS_OUT=$DINO_WORK/runs/sand_sim/sweep1 bash $DINO_WORK/results/sand_sim/run_gen_sand.sh sweep
# smoke (양마다 20 episode; SS_SETTLE 로 sweep 의 수)
CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 SS_OUT=$DINO_WORK/runs/sand_sim/smoke20 bash $DINO_WORK/results/sand_sim/run_gen_sand.sh smoke
# 생성: worker 여럿, claim 으로 나눔
CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 SS_WORKERS=4 bash $DINO_WORK/results/sand_sim/run_gen_sand.sh gen
```

- 다른 host: SS_ROOT, SS_DATA, SS_OUT, SS_PY, SS_PYFLEX 를 그 host 의 경로로 둔다. ffmpeg 가 PATH 에 있어야 한다.
- 학습 split 을 먼저 쓰려면 SS_SPLITS=a100_train,a075_train,a150_train 으로 돌리고, 끝난 뒤 시험과 decoder split 을 돌린다. complete 이면 metadata.pt 를 쓴다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/tests/test_gen_sand.py
```
