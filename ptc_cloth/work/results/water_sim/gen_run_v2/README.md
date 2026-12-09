# water_sim 본 생성 runner v2 (2026-12-09, Coder1)

생성 code 는 `../gen_v5` (episode 의 유효 검사만 v4 와 다르다). split 의 차례, 크기, 비용, 학습 중인 host 의 주의는 `../gen_run/README.md` 와 같다.

## `gen_run` 과 다른 것

1. **gen_v4 로 만든 data 를 이어 만든다.** `WS_DATA` 의 code 기록이 gen_v4 면 학습 split 은 그대로 두고, test·dec split 은 `WS_DATA/.aside_gen_v4/` 로 옮겨 (지우지 않음) 다시 만든다. 기록은 `WS_DATA/gen_code_history.txt`. 다른 code 의 data 는 거절한다.
2. **긴 run 전에 긴 episode 를 먼저 확인한다.** 양마다 test episode `WS_PRE_N` (3) 개를 `WS_OUT/precheck_data` 에 만들고 `precheck_long.py` 가 `WS_OUT/precheck.json` 을 쓴다.
   - 멈추는 조건: invalid 시도가 하나라도 있거나 episode 가 모자랄 때 (GEN_FAILED).
   - 기록만 하는 것: table 밖으로 떨어진 입자 수, 그중 화면 안에 투영되는 최대 수 (가림은 보지 않음), 가장 멀리 간 |x|·|z|, 마지막 frame 의 poured·spilled, 상자와 컵 밖의 물 pixel.
   - 통과하면 `PRECHECK_DONE` 을 쓰고 바로 본 생성으로 간다.
3. 출력 폴더의 기본값은 `runs/water_sim/gen_S_v2` 다. 앞의 `gen_S` (실패 log) 는 건드리지 않는다.

## 실행

host 에 `results/water_sim/{gen_v5,gen_run_v2}` 를 복사한다. 앞 run 의 `data_ssd/water_sim` 이 있는 host (host2) 에서는 학습 split 을 이어 쓴다.

```
tmux new -d -s water-gen 'WS_ROOT=<root> bash <root>/results/water_sim/gen_run_v2/run_water_gen_v2.sh'
```

## 시험

```
CUDA_VISIBLE_DEVICES= PYTHONPATH=runs/water_sim/pybullet_dep systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/water_sim/gen_run_v2/tests/test_water_gen_run_v2.py
```

`tests/test_precheck_long.py` 도 같은 방법이다.
