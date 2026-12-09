# PT-C-TF 의 report 와 PT-C 의 m (2026-12-09, Coder1)

설계 `results/lab/design/20261209_multi_amount` 38, 39절.

```
# sand seed 0 의 평가 host 에서, PT-C-TF 의 rows 뒤
CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval_v8.sh rows          # PTCTF 파일 (기존 파일은 건너뜀)
CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_motion.sh                 # PT-C 두 행을 한 번 더 (m 만)
python ma_report_tf.py --runs runs/multi_amount/sand --motion_runs runs/multi_amount/sand/motion --out runs/multi_amount/sand/report_tf
```

- 값의 계산은 통과한 `ma_report_v4.py` 를 불러 낸다 (PT-C-TF 행과 견줌을 더해서). 이 파일은 고치지 않았다.
- 판정 낱말은 이 report 의 계산이다. lab 의 판정은 봉인 reader 가 낸다.
- `ma_report_tf.py` 는 b (범위 안 치우침), m (움직임 비), copy 의 R̄ 과 e, 단서 두 줄을 낸다. 정의는 파일 머리에 있다.
- `run_ma_motion.sh` 는 판정 파일을 건드리지 않고 `<runs>/motion/` 에 쓴다. report 는 그 파일의 m 만 쓰고, 다시 돈 R̄ 이 판정 파일의 R̄ 과 상대 1e-3 안인지 적는다.

## 시험

`tests/test_ma_report_tf.py`, `tests/test_run_ma_motion.py` (실행법은 README_run_ma_eval_v7.md 와 같다).
