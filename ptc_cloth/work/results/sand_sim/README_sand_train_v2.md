# run_sand_train_v2: seed 를 받는 학습 runner (Coder0, 2026-12-09)

부탁은 Lab (sand 네 행의 seed 1) 이 했다. `run_sand_train.sh` (SHA256SUMS_sand_prep 5f2e9a10) 는 고치지 않았다. `sand_prep.py`, `sand_train.py` 도 그대로다.

```
run_sand_train_v2.sh <single|multi> <ptc|dino|prep|dec> [seed]
```

- seed 는 세 번째 인자, 없으면 `SS_SEED`, 둘 다 없으면 0 이다. 0 이나 0 으로 시작하지 않는 정수만 받는다.
- 환경 변수와 cwd 는 `run_sand_train.sh` 와 같다.

| 무엇 | seed 0 | seed k (k ≥ 1) |
|---|---|---|
| PT-C 폴더 | `train_runs/multi_amount/PTC_sand_<row>_s0` | `PTC_sand_<row>_s<k>` |
| DINO-WM 폴더 | `train_runs/multi_amount/DINOWM_sand_<row>` | `DINOWM_sand_<row>_s<k>` |
| DINO-WM weight | `train_sand_sim_h1f5_<row>_s0_ep14.pt`, `_ep15.pt` | `train_sand_sim_h1f5_<row>_s<k>_ep14.pt`, `_ep15.pt` |
| ptc, dino 의 marker | `runs/sand_sim/train/<row>_<what>_DONE` / `_FAILED` | `<row>_<what>_s<k>_DONE` / `_FAILED` |

- seed 0 의 명령, 폴더, marker 는 옛 runner 와 같다.
- DINO-WM 폴더에 seed 를 넣은 까닭: weight 와 log 이름에는 seed 가 있지만 `..._split.json` 에는 없어, 같은 폴더를 쓰면 덮어쓴다.
- prep 과 dec 는 seed 와 상관없다. seed 0 을 만든 host 의 `SAND_STORE` 를 그대로 쓰면 두 seed 의 학습 입력이 같다.
- PT-C 의 seed 는 처음 weight, 학습 / 검증 clip 나눔, batch 차례를 정한다 (`lc6p_train`). DINO-WM 의 seed 는 처음 weight, batch 차례, dropout 을 정한다 (`predictor_multi`).
- 평가 code 가 seed k 의 폴더를 읽는지는 이 판의 범위가 아니다.

## 시험

```
python3 results/lab/shared/coder/run_test_clean.py -- python3 results/sand_sim/tests/test_run_sand_train_v2.py
```

torch 를 쓰지 않는다. python 자리에 부른 인자를 적는 가짜 실행 file 을 넣는다.
