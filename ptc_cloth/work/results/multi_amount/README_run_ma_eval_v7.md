# ma_eval_v2 / run_ma_eval_v7: 학습 seed 와 water_sim (2026-12-09, Coder1)

부탁은 Lab 이 했다. 통과한 `ma_eval.py`, `run_ma_eval_v6.sh` 는 고치지 않았다. 계산은 `ma_eval.py` 와 같다.

```
CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval_v7.sh <prep|encdec|rows|tokens|report> [seed]
```

cwd 는 `thread0-clothsize` (repro/env.sh 를 source), host 의 stub wrapper 는 v6 와 같다. `MA_ENV=water` 면 water_sim 이다.

| 무엇 | seed 0 | seed k (k ≥ 1) |
|---|---|---|
| PT-C 폴더 | `train_runs/multi_amount/PTC_<env>_<cell>_s0` | `PTC_<env>_<cell>_s<k>` |
| DINO-WM 폴더 | `DINOWM_<env>_<cell>` | `DINOWM_<env>_<cell>_s<k>` |
| 평가 출력 | `runs/multi_amount/<env>/eval/` | `runs/multi_amount/<env>/seed<k>/eval/` |
| report (sand) | `<env>/report/` | `<env>/seed<k>/report/` |
| prep, decoder | `<env>/prep`, `<env>/decoder` | 위를 가리키는 상대 link |
| marker | `<stage>_DONE` / `_FAILED` | `<stage>_s<k>_DONE` / `_FAILED` |

- seed 0 의 prep 과 encdec 이 있는 host 에서 seed k 의 rows 를 돌린다. prep 과 encdec 은 seed 없이만 부른다.
- sand 의 seed 1: `rows 1` → `report 1`. seed 0 의 prep, encdec 을 다시 돌리지 않는다.
- 두 seed 를 함께 읽는 판정 (설계 36.2) 은 이 code 에 없다. report 는 seed 마다 `ma_report_v4.py` 하나다.

## water_sim

- 아직 없는 것: water 의 학습 code, 측정 decoder, report. 학습 module 은 `results/water_sim/water_train.py` (`swap(cell)`, `dino_model(cell, weights, device)`), run 이름은 sand 와 같은 꼴 (`PTC_water_...`) 로 가정했다. 달라지면 이 code 를 새 판으로 맞춘다.
- 기본 경로: 원본 `data_ssd/water_sim` (`MA_RAW`), store `data_ssd/water_sim_train` (`MA_STORE`), decoder `train_runs/multi_amount/water_decoder/decoder.pt`.
- pixel 은 `gen_v5/water_env.water_mask` 의 색 규칙이다.
- `clip/<a>` 는 model step 마다 붓는 컵의 회전축 x 가 범위 끝에 붙은 solver step 의 비다 (설계 26절). episode 의 seed 로 궤적을 다시 계산하고, 저장한 action 과 다르면 멈춘다. `gen_v5` 폴더가 host 에 있어야 한다.
- `encdec` 의 V-decode 는 설계 34절의 문턱이다 (`decoder/vdecode.json`).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/multi_amount/tests/test_ma_eval_v2.py
```

`tests/test_run_ma_eval_v7.py` 도 같은 방법이다.
