# PushT planning: 평가 v4 (영상의 goal file, Coder, 2026-12-08)

report 의 videos 단계가 12:02Z 에 멈췄다 (Hardware). 까닭은 `pp_videos.py` 가 각 plan.json 에 적힌 goal file 의 경로를 그대로 여는 것이었다. 그 경로는 계획을 낸 host (host0) 의 경로라 이 머신에 없다.

통과한 `pp_videos.py` 와 `run_pp_eval_v3.sh` 는 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pp_videos_v2.py` | pp_videos 의 module 이름 `open` 을 바꿔 끼운다. plan.json 에 적힌 goal 경로가 이 머신에 없으면 `--targets_dir` (기본 `<RUNS>/targets`) 의 같은 이름의 file 을 연다. 그 sha256 이 plan.json 의 targets_sha256 과 같아야 하고, 다르거나 없으면 멈춘다. 다른 open 은 그대로다. 바꾼 표는 `<out>/videos_v2.json` 에 적는다 |
| `run_pp_eval_v4.sh` | v3 와 같다. report 단계의 영상만 pp_videos_v2 로 부르고, sha 확인에 _v4 를 더했다 |
| `tests/test_pp_eval_v4.py` | 시험 (값을 찍지 않음) |

```
bash results/pusht_planning_ptc/run_pp_eval_v4.sh $DINO_WORK/runs/pusht_planning_ptc_3060 report
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/pusht_planning_ptc/tests/test_pp_eval_v4.py
```
