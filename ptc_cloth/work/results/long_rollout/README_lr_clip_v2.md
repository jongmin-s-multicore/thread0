# 긴 rollout: clip 을 생성 규칙으로 다시 세기 (Coder0, 2026-12-08)

Engineer 기록 `results/lab/shared/engineer/20261208_long_rollout.md` 12절의 일이다. 통과한 `lr_eval.py` 와 `runs/long_rollout/prep.json` 은 고치지 않는다.

- 규칙 (gen_long.clipped): 저장된 actions 와 commanded_actions 를 float64 로 읽는다. 여섯 수 (dim 0, 1, 2, 4, 5, 6) 가운데 하나라도 차가 1e-12 보다 크면 그 step 은 clip 이다. 저장 값은 float32 를 json 에 쓴 것이라 float64 로 읽으면 그대로다.
- 창의 raw step 은 lr_eval 과 같다: W1 15–59, W2 60–139, W3 140–264.
- episode 는 `prep_<size>.npz` 의 names 와 같다.
- 출력은 `runs/long_rollout/prep_clip_v2.json` 이다 (덮어쓰지 않음).
  - 위: utc, rule, raw_steps, data, sizes, prep_sha256, code_sha256.
  - sizes/<size>: episodes, names, numbers, clipped (episode × 275, 0/1), recount_equals_json (모든 episode 가 같을 때 true, prep.json 의 칸과 같은 뜻), recount_per_episode, raw_steps, tol (1e-12), dtype (float64), window_share/<W> (episode 마다), median_share/<W>.
- 어느 recount 가 json 의 clipped_steps 와 다르면 exit 1 이다. file 은 그래도 쓴다.

```
cd $DINO_WORK/thread0-clothsize && source repro/env.sh
CUDA_VISIBLE_DEVICES= LR_DATA=$DATA/data/cloth_sim_long/gen python $DINO_WORK/results/long_rollout/lr_clip_v2.py
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_lr_clip_v2.py
```
