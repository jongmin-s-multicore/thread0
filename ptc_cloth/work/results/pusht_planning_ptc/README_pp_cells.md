# PushT planning: cells 단계 (Coder, 2026-12-08)

PushT 의 행을 여러 host 에 나눠 돌리면 `CELL_<X>_DONE` 이 쓰이지 않는다.

- `run_pp_eval_v3.sh` 는 행 하나를 끝낼 때마다, 그 host 의 `RUNS/plan` 에 그 칸의 모든 행이 있으면 marker 를 쓴다.
- 행이 host 에 나뉘면 어느 host 에도 모든 행이 모이지 않는다. 그래서 marker 가 쓰이지 않았다.
- report 단계는 `CELL_A_DONE` 이 없으면 멈춘다.

`pp_cells.py` 는 이 머신에 모은 RUNS 를 보고 marker 를 쓴다 (Lab, 2026-12-08). 통과한 `run_pp_eval_v3.sh` (`SHA256SUMS_pp_eval_v3` 6ca6c093) 와 그 밖의 통과한 file 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pp_cells.py` | 칸마다 행과 file 과 card 를 보고 `CELL_<X>_DONE` 을 쓴다 |
| `tests/test_pp_cells.py` | 시험 |

## 하는 일

```
python3 -I results/pusht_planning_ptc/pp_cells.py $DINO_WORK/runs/pusht_planning_ptc_3060
```

- 칸 A 는 deq, ptc, deq1, 칸 B 는 deq, ptc, 칸 C 는 deq, ptc 행이 있어야 한다.
- 행 folder `RUNS/plan/<칸>_<행>` 마다 다음을 본다.
  - `plan.json`, `plan.npz`, `host.json` 이 있고 비어 있지 않은지.
  - `host.json` 의 `gpu` 에 `RTX 3060` 이 들어 있는지. `--card` 로 바꿀 수 있다. `pp_vhost.py cards` 와 같은 검사다.
- 다 맞으면 `RUNS/CELL_<X>_DONE` 을 쓴다. 안에는 UTC 시각이 있다 (`run_pp_eval_v3.sh` 와 같은 형식).
- 하나라도 빠지면 marker 를 쓰지 않고, 빠진 행과 file 을 출력한다.
- 판정 값은 읽지 않는다. `plan.json` 과 `plan.npz` 는 있는지와 크기만 본다. 여는 file 은 `host.json` 뿐이다.
- 검사 내용 (행마다 host 와 card, 문제) 은 `RUNS/cells.json` 에 쓴다. `--dry` 를 주면 출력만 하고 아무것도 쓰지 않는다.

`run_pp_eval_v3.sh` 의 규칙은 그대로 따른다.

- `RUNS/stage1` 에 `STAGE1_DONE` 이나 `PTC_DIVERGED` 가 있어야 한다. 둘 다 없으면 멈춘다 (exit 2).
- `PTC_DIVERGED` 가 있으면 ptc 행은 없어도 되고 칸 B, C 는 돌리지 않는다 (설계 7절). 이때 쓸 수 있는 것은 `CELL_A_DONE` (deq, deq1) 뿐이다.
- `RUNS/C_SKIPPED` 가 있으면 칸 C 를 돌리지 않은 것이다 (설계 7절). `CELL_C_DONE` 을 쓰지 않고, 잘못으로 치지 않는다.
- 이미 있는 marker 는 다시 쓰지 않는다. 그 칸도 검사는 한다. 검사가 실패하면 marker 는 두고 실패를 출력한다 (Lab 에게 알린다).

exit code:

- 0: 모든 칸이 끝났거나, 위 규칙에 따라 돌리지 않은 칸이다.
- 1: 행, file 이 빠졌거나 다른 card 에서 돈 칸이 있다.
- 2: RUNS 나 stage1 marker 가 없다.

## 돌리는 순서 (Hardware)

칸 C 가 끝나면 (또는 `C_SKIPPED` 가 쓰이면) 모든 행을 이 머신의 RUNS 로 모은 뒤 차례로 돌린다.

```
python3 -I results/pusht_planning_ptc/pp_cells.py $RUNS 2>&1 | tee -a $RUNS/cells.log
bash results/pusht_planning_ptc/run_pp_eval_v3.sh $RUNS report 2>&1 | tee -a $RUNS/eval_report.log
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- python3 -I results/pusht_planning_ptc/tests/test_pp_cells.py
```

- TMPDIR 에 만든 RUNS 로 돈다. 표준 library 만 쓴다.
- 만든 행의 `plan.json` 과 `plan.npz` 는 json 도 npz 도 아닌 byte 이고 mode 000 이다. 그래서 값을 읽으려 하면 실패한다.
- 시험 항목:
  - 1: 통과한 file 이 그대로인지.
  - 2: 모든 행이 있을 때 세 marker 를 쓰는지.
  - 3–5: 빠진 행, 빠지거나 빈 file, 다른 card, 읽히지 않는 `host.json` 이 있으면 marker 를 쓰지 않는지.
  - 6: `C_SKIPPED` 를 지키는지.
  - 7: `PTC_DIVERGED` 를 지키는지.
  - 8: stage1 marker 가 없을 때 멈추는지.
  - 9: 이미 있는 marker 를 다시 쓰지 않는지.
  - 10: `--dry` 가 아무것도 쓰지 않는지.
