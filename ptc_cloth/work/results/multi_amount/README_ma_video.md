# sand_sim 영상 (Coder2, 2026-12-09)

부탁은 Lab 이 했다 (사용자의 요청). 판은 GT | DINO-WM single | DINO-WM multi | PT-C single | PT-C multi (seed 0) 다.

| file | 하는 일 |
|---|---|
| `ma_video_frames.py` | 행 하나의 rollout 을 다시 내서 그린다 (GPU, 평가한 host) |
| `ma_video.py` | 네 행의 frame 으로 mp4 를 만든다 (CPU) |
| `run_ma_video.sh` | `frames`, `video` |
| `tests/test_ma_video.py` | 시험 (대역 model, CPU) |

- 저장 평가 file 에는 rollout token 이 없다. 평가 code `ma_eval.py` 를 고치지 않고 불러 같은 checkpoint 로 다시 낸다. checkpoint 는 판정에 쓴 것 가운데 마지막 것이다 (PT-C e30, DINO-WM e15). 평가와 같은 batch 4 로 돈다.
- 확인: checkpoint, decoder (e0be6c8f), token 통계, `ma_eval.py`, `sand_train.py` 의 sha256 이 저장 평가 file 의 기록과 같아야 한다. 다시 그린 pixel 수가 저장값 (`px/real`, `px/encdec`, `px/roll`) 과 설계 34절의 문턱 (frame 마다 10 pixel 이하, 합의 상대 차 1e-3 이하) 안이어야 한다. 넘으면 `check_failed_<행>.json` 을 쓰고 멈춘다.
- episode (값을 보기 전에 정함): `a100_test` 의 0, `a200_test` 의 0, 1, `a300_test` 의 0, 1.
- 길이: 실제 frame 0–3 뒤 rollout k = 1–50 (model frame 53 까지).
- 네 model 칸은 같은 측정 decoder 로 그린다. GT 는 decoder 를 거치지 않은 data 의 frame 이다.
- 모양: 224 pixel 판을 붙여 놓고, 왼쪽 위에 작은 영문 label. GT label 에 양, k, 창 (W1–W3) 을 적는다. 절반 속도 (3 fps, frame 두 번). 값과 판정은 넣지 않는다.

## 실행

```
# 평가한 host (cwd thread0-clothsize, repro/env.sh source)
CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_video.sh frames
# 같은 host 나, frames/ 를 옮긴 이 머신
bash $DINO_WORK/results/multi_amount/run_ma_video.sh video
```

환경 변수는 `run_ma_eval_v6.sh` 와 같다. 출력은 `<MA_RUNS>/videos/` 다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/multi_amount/tests/test_ma_video.py
```
