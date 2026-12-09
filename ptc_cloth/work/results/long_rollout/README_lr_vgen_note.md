# 긴 rollout: V-gen px 의 옆 칸 (설계 15절, Coder0, 2026-12-08)

`lr_eval.py prep` 뒤에 CPU 로 돈다. 1 판 prep 은 고치지 않는다.

- 크기마다 다음을 `runs/long_rollout/vgen_note.json` 에 적는다:
  - ratio: 새 set 과 지금 평가 set 의 frame 0–12 Real px 평균의 비. prep.json 의 값과 같은지 함께 적는다.
  - passed: |ratio − 1| ≤ 0.10 이면 true 다. 넘지 못하면 "생성 설정의 차" 를 붙이는 규칙은 그대로다.
  - cv_current: 지금 set 의 episode 마다 frame 0–12 평균의 표준편차 ÷ 평균.
  - cv_over_sqrtN: cv_current ÷ √N 이다. N 은 새 set 에서 만든 episode 수다.
- ffmpeg 판은 생성한 host 의 run 기록에 Hardware 가 적는다. mp4 의 meta 에는 없다.

```
cd $DINO_WORK/thread0-clothsize && source repro/env.sh
CUDA_VISIBLE_DEVICES= LR_DATA=$DATA/data/cloth_sim_long/gen python $DINO_WORK/results/long_rollout/lr_vgen_note.py
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_lr_vgen_note.py
```
