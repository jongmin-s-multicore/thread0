# PT-C mechanism: T1 runner, second version (Coder, 2026-12-08)

`run_pm_t1.sh` (통과, `SHA256SUMS_pm_t1` 8f59122a) 의 둘째 판이다. Engineer 의 code V 기록 27절의 두 곳을 고쳤다. 학습 code (`pm_t1.py`) 와 첫 판 file 은 고치지 않았다.

| file | 하는 일 |
|---|---|
| `run_pm_t1_v2.sh` | T1q1, T1q8, T1p8 학습. 첫 판과 V-pair 의 때와 표시만 다르다 |
| `tests/test_pm_t1_v2.py` | 시험 (가짜 python 으로 차례와 표시만 본다) |

## 바뀐 것

1. V-pair 는 run 의 config.json 이 생기면 곧 돈다 (E6, R1 과 같은 법).
   - 짝 (T1q8 은 T1q1, T1p8 은 F2a) 의 config.json 이 있으면 학습이 도는 동안 `pm_t1.py vpair` 를 부른다.
   - 실패하면 학습을 멈추고 `T1_VPAIR_FAILED` 와 `T1_FAILED` 를 쓰고 exit 1 로 끝난다. `T1_DONE` 은 쓰지 않는다.
   - `T1_VPAIR_FAILED` 가 있으면 다시 시작해도 학습하지 않는다.
2. 짝의 config.json 이 없으면 말없이 건너뛰지 않는다.
   - log 에 "V-pair waits" 줄을 남기고 `T1_VPAIR_PENDING` (짝의 경로) 을 쓴다. 학습은 이어진다.
   - 학습이 끝난 뒤 한 번 더 본다. 그래도 없으면 `T1_VPAIR_PENDING` 을 둔 채 `T1_DONE` 을 쓴다.
   - 짝이 생긴 뒤 이 script 를 다시 시작하면 V-pair 만 돈다. 통과하면 `T1_VPAIR_PENDING` 을 지우고, 실패하면 `T1_VPAIR_FAILED` 를 쓰고 exit 1 이다.
3. `T1_DONE` 을 보는 곳이 sha 확인 뒤로 옮겨졌다 (다시 시작할 때 V-pair 를 돌리려고). card 확인 앞이라, 남은 V-pair 만 돌릴 때는 card 를 보지 않는다.
4. sha 확인에 `SHA256SUMS_pm_t1_v2` 를 더했다.

T1q1 은 짝이 없어 V-pair 를 돌리지 않는다.

## 실행

첫 판과 같다. script 이름만 바꾼다.

```bash
tmux new -d -s pm-t1q8-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_t1_v2.sh T1q8 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/t1q8_s0/train.log'
```

## 시험 (`tests/test_pm_t1_v2.py`, CPU)

가짜 python 이 card 이름, `pm_t1.py bench`, `train`, `vpair` 를 대신한다. 학습은 하지 않는다.

- 짝이 있고 통과: V-pair 가 학습 중 (TRAIN_DONE 전) 에 돌고, T1_DONE 이 생긴다.
- 짝이 있고 실패: 학습이 멈추고 (TRAIN_DONE 없음) T1_VPAIR_FAILED, T1_FAILED 가 생긴다. 다시 시작해도 학습하지 않는다.
- 짝이 없음 (T1p8, F2a 없음): T1_VPAIR_PENDING 과 T1_DONE. F2a 를 만든 뒤 다시 시작하면 V-pair 가 돌고 PENDING 이 지워진다. 실패하면 T1_VPAIR_FAILED, exit 1.
- T1q1: V-pair 없음.

이 host 에서 학습이 도는 동안의 실행 (Lab 2026-12-08):

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_t1_v2.py
```
