# 긴 rollout 평가: 더한 시험 (Coder2, 2026-12-08)

`tests/test_lr_eval_more.py` 는 `lr_eval.py report` (SHA256SUMS_lr_eval 묶음) 와 `lr_eval_v2.py report` (SHA256SUMS_lr_eval_v2 묶음, Coder0) 를 Coder0 의 `tests/test_lr_eval.py` 가 보지 않은 경우에서 시험한다. 두 file 은 바꾸지 않았다. 경우마다 두 판을 모두 돌린다. 1 판은 d(k) 를 Real px 합의 비로 내고 (설계 4절의 글자대로), 2 판은 episode 평균의 비로 낸다. 두 판은 두 set 의 episode 수가 다를 때만 다르다. 가짜 prep 과 eval file (episode 5–7) 을 경우마다 임시 폴더에 만든다. 출력은 pass / fail 만 찍는다.

1. sha256: 이 묶음, SHA256SUMS_lr_eval, SHA256SUMS_lr_eval_v2.
2. 작은 쪽 (a010 과 끝 크기 a060): g = +ln P_roll 이고, u(W) 와 D_B−C 가 따로 계산한 값과 같고, 표시가 "C 가 덜 옮긴다" 다.
3. 크기마다 episode 수가 다를 때 (a010 5, a060 7): episode 수의 기록, bootstrap (default_rng(0), 범위 밖 set 을 먼저) 의 구간, d(k) 가 1 판에서는 합의 log 비이고 2 판에서는 episode 평균의 log 비인지.
4. G-long 으로 B 의 seed 가 하나만 남을 때 W3 는 "읽지 않음 (범위 안 gate, W3)" 이고, M 은 seed 하나로 읽는다.
5. 표시 "다르지 않다", "C 가 더 옮긴다", 그리고 세 seed 조건 (설계 12.1 의 아홉 쌍) 이 깨질 때 "가르지 못함".
6. V-read-long 을 넘지 못할 때: 그 크기의 창은 "읽지 않음 (V-read 나 V-real)", 끝 크기가 넘지 못하면 "읽지 않음 (끝 크기)".
7. m4f_values.json 이 없을 때 V-cont 는 present false 다. 2 판은 `report_v2/values.json` 에 version `lr_eval_v2` 를 적는다.

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_more.py
```
