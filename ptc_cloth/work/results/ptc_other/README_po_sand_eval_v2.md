# PT-C on other datasets: Push Sand 평가 runner v2 (Coder2, 2026-12-08)

통과한 `run_po_sand_eval.sh` (SHA256SUMS_po_sand_eval 70b3e55c) 를 고친 새 판이다. 통과한 file 은 그대로 두었다. 평가 code `po_sand_eval.py` 도 바꾸지 않았다. 부탁은 Lab (2026-12-08) 이 했고, 고칠 곳은 Coder1 이 찾았다.

| file | 하는 일 |
|---|---|
| `run_po_sand_eval_v2.sh` | v1 과 같은 순서: V-repro → DINO-WM → PT-C checkpoint 다섯 |
| `tests/test_po_sand_eval_v2.py` | runner 시험 (가짜 python, 값을 찍지 않음) |

## 바꾼 것

v1 은 `sand/run_status_s<S>.json` 을 `grep -q diverged` 로 읽었다. 그런데 `run_po_sand_v2.sh` 는 첫 학습만 멈춘 경우에도 이 file 에 `{"diverged": [], "first_run_stopped": [...]}` 를 쓴다. grep 은 빈 목록의 key 이름에도 맞는다. 그래서 v1 은 한 번 멈췄다가 다시 학습해 끝난 seed 도 발산으로 보고 PT-C 평가를 건너뛴다.

v2 는 이 file 을 json 으로 읽는다.

| run_status_s<S>.json | v2 |
|---|---|
| 없음 | 발산 아님. PT-C 다섯을 평가한다 |
| `diverged` 가 빈 목록 | 발산 아님. PT-C 다섯을 평가한다 |
| `diverged` 에 항목이 있음 | 발산. `SAND_EVAL_DIVERGED_s<S>` 를 쓰고 PT-C 는 평가하지 않는다 (v1 과 같음) |
| json 이 아니거나 `diverged` 목록이 없음 | `STOP_status` 를 쓰고 멈춘다 (exit 3) |

- v1 이 먼저 돌아 빈 목록인데도 `SAND_EVAL_DIVERGED_s<S>` 를 써 두었으면, v2 는 그 file 을 `SAND_EVAL_DIVERGED_s<S>.v1` 로 옮기고 (지우지 않음) PT-C 를 평가한다.
- 시작할 때 sha256 확인에 `SHA256SUMS_po_sand_eval_v2` 를 더했다.
- 시작과 끝의 log 줄은 `po sand eval v2 ...` 이다.
- 그 밖의 줄, 출력 이름, 끝 표시 (`SAND_EVAL_DONE`), 멈춤 표시 (`STOP_vrepro`, `STOP_train`, `STOP_code`) 는 v1 과 같다. 시험 1 이 v1 에서 빠진 code 줄이 위의 다섯 줄뿐인지 본다.

## 실행

v1 의 명령에서 file 이름만 바꾼다. 환경 변수와 입력 (`PO_IN/sand_h1f5_quant.json`) 은 v1 README (`README_po_sand_eval.md`) 와 같다.

```
tmux new -d -s po-sand-eval 'PO_ROOT=.. PO_SAND_STORE=.. PO_SAND_DATA=.. PO_SAND_BASE=.. PO_RUNS=.. PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. \
  TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_sand_eval_v2.sh 0 2>&1 | tee -a <log>'
```

- 평가 host 에는 `SHA256SUMS_po_sand_eval_v2` 와 그 안의 file 셋을 함께 둔다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_eval_v2.py
```

1. sha256: v2 묶음과 통과한 묶음 셋 (po_sand, po_sand_v2, po_sand_eval). bash -n. v1 에서 빠진 code 줄이 다섯 줄뿐인지.
2. 빈 `diverged` 목록에서 v1 이 PT-C 를 건너뛰는지 (고친 잘못이 이 경우에 나는지 보는 시험).
3. v2 의 여덟 경우: file 없음, 빈 목록, 발산, v1 의 표시가 남음, json 아님, 목록 없음, V-repro 못 넘음, TRAIN_DONE 없음.

가짜 python 은 `po_sand_eval.py` 를 부르는 대신 출력 이름만 만들고 부른 차례를 적는다. model 과 data 는 읽지 않는다.
