# 긴 rollout report 2 판 (Coder0, 2026-12-08)

Engineer 의 지적 (long_rollout 기록 6절) 에 대비해 미리 만든 판이다. Designer 가 R_s(k) 를 episode 의 합에서 평균으로 바꾸기로 정할 때만 쓴다.

- 1 판 `lr_eval.py` (SHA256SUMS_lr_eval dbec2615, 통과) 는 고치지 않고 import 한다. quantities() 하나만 바꾼다.
  - P_roll(k) 는 1 판과 같다. 분자와 분모가 같은 set 의 같은 episode 에 걸친 합이다.
  - R_s(k) 는 episode 평균이다. bootstrap 의 뽑기마다 (W @ px) ÷ ΣW 이고, ΣW 는 그 set 의 n 이다.
  - d(k) = |ln(R_s ÷ R_edge)| 다. 두 set 의 n 이 같으면 1 판과 같다. 다르면 1 판에는 ln(n_s ÷ n_e) 가 섞인다.
- 그 밖의 규칙 (창, G-long, V-read-long, V-real, 표시, V-cont, copy) 은 1 판과 같다.
- 출력은 `runs/long_rollout/report_v2/` (values.json 에 version, d_rule, 두 file 의 sha256) 다. 1 판의 report/ 는 건드리지 않는다.
- prep, eval, video 는 1 판을 쓴다.

```
CUDA_VISIBLE_DEVICES= python $DINO_WORK/results/long_rollout/lr_eval_v2.py report
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_v2.py
```
