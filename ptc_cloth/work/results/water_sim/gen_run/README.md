# water_sim 본 생성 runner (2026-12-08, Coder1)

생성 code 는 통과한 `results/water_sim/gen_v4` (SHA256SUMS_water_gen 1098d48e) 그대로이고, 이 폴더의 `run_water_gen.sh` 가 split 의 차례와 나눔만 정한다.

## 무엇을 만드는가 (설계 1.4 의 S 판)

| split | episode | frame |
|---|---|---|
| a100_train 900, a075_train 300, a150_train 300 | 1,500 | 65 |
| 양 일곱의 test 50 | 350 | 276 |
| 양 일곱의 dec 150 | 1,050 | 65 |

출력 `<WS_DATA>/<split>/` (mp4, `.meta/*.json`, `metadata.pt`, 앞 20 episode 의 `particles/`). 형식은 sand_sim 과 같다.

## 비용 (host0 RTX 3060 의 calibration 에서 어림)

- 65 frame episode 1.34 초, 276 frame 은 약 5.7 초. worker 하나로 약 1.5 시간.
- disk 약 3 GB (runner 는 10 GB 가 비어야 시작한다).
- **GPU 를 쓴다.** FleX 의 계산과 렌더링이 GPU 에서 돈다 (CPU 만의 일이 아니다). worker 하나의 GPU memory 는 1–2 GB 로 어림하며 측정하지 않았다. 시작할 때 2.5 GB 가 비어야 하고, 실행 중 60 초마다 `<WS_OUT>/gpu_mem.log` 에 남긴다.

## 실행

```
tmux new -d -s water-gen 'WS_ROOT=<root> bash <root>/results/water_sim/gen_run/run_water_gen.sh'
```

host 는 Hardware 가 고른다. host3 는 쓰지 않는다.

## 학습이 도는 host 에서

- worker 는 하나 (`WS_WORKERS=1`, 기본).
- 시작 전 30 분의 학습 속도 (step/s) 를 적어 둔다. 시작 뒤 15 분마다 같은 길이로 견준다.
- **학습 속도가 5 % 넘게 떨어지면 멈춘다:** `touch <WS_OUT>/STOP`. runner 는 다음 process 앞에서 멈춘다 (65 frame 구간은 최대 약 3 분, 276 frame 구간은 약 5 분). 바로 멈춰야 하면 tmux 세션을 종료해도 된다. 끝난 episode 는 남고, 같은 명령으로 이어 만든다.
- 학습에 CUDA out of memory 가 나면 바로 종료한다.

## 확인

끝에 `check_water.py` 가 train, test, dec 마다 V-amount, V-pour, V-mask 를 `<WS_OUT>/check_<kind>/check.json` 에 쓴다. 넘지 못한 것이 있어도 runner 는 GEN_DONE 을 쓴다 (판단은 Engineer 와 Designer).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/water_sim/gen_run/tests/test_water_gen_run.py
```
