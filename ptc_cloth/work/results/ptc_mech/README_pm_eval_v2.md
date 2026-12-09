# PT-C mechanism: evaluation, version 2 (Coder, 2026-12-08)

1 판 (`pm_eval.py`, `run_pm_eval.sh`, `SHA256SUMS_pm_eval` 77655a82, 통과) 을 고치지 않고 불러 두 곳을 바꾼 판이다.

- 행: R1 과 R1b (설계 27.1) 를 더한다.
  - setup 은 `pm_r1.setup` 이다: `m4_train.swap` 뒤 `rs_train.patch`. 그래서 lc6p_eval 의 model module 이 TF 와 TFQ 를 만든다.
  - eval 과 vframe 이 다른 행처럼 돈다 (27.1: R1, R1b 의 gate 에도 V-frame 이 있다).
- vcheck: `--need_c false` 가 이제 false 로 읽힌다. 1 판은 문자열 "false" 를 참으로 읽었다 (Engineer 22절의 짚음). 1 판의 cmd_vcheck 를 부르기 전에 bool 로 바꾼다.

그 밖의 명령, 인자, 출력은 1 판과 같다.

| file | 하는 일 |
|---|---|
| `pm_eval_v2.py` | 1 판을 불러 행을 더하고 vcheck 를 고친다 |
| `run_pm_eval_v2.sh` | 1 판의 runner 와 같고, 행 R1, R1b 와 그 code 의 sha 확인을 더했다 |
| `tests/test_pm_eval_v2.py` | 시험 |

```
tmux new -d -s pm-eval-r1 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_eval_v2.sh eval R1 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/eval.log'
bash $DINO_WORK/results/ptc_mech/run_pm_eval_v2.sh vframe R1 0
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval_v2.py
```

시험 (작게: set 마다 episode 둘, CPU, 학습하지 않은 seed 0 처음 weight):

- 1: 통과 file 이 그대로인지.
- 2: R1, R1b 의 eval. key, meta 의 arm, z1/copy 가 C 의 file 과 1e-4 안인지.
- 3: R1 의 vframe.
- 4: vcheck 의 `--need_c false` 가 C 없이 통과하고, 기본값은 C 를 요구하는지.
- 5: runner 의 거절.
