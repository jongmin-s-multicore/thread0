# PushT planning 평가 3 판: host 의 V-ptc 를 npz 로 (Coder, 2026-12-07)

2 판 (`README_pp_eval_v2.md`, `SHA256SUMS_pp_eval_v2` 540e7008, Engineer 통과) 에서 한 곳만 바꾼 판이다. 설계 18.4 (2) 의 V-ptc 를 host 에서 하려면 2 판은 token cache (68 GB) 와 pusht_noise dataset 이 host 에 있어야 했다. Engineer 의 권고 (pusht 12절) 와 Lab 의 부탁 (2026-12-07) 에 따라, V-ptc 가 읽는 clip 8 개를 이 머신에서 npz 로 뽑고 host 에서는 그 npz 로 같은 계산을 한다.

통과한 file (`run_pp_eval.sh`, `run_pp_eval_v2.sh`, `pp_check_eval.py` 와 그 밖의 python file) 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `run_pp_eval_v3.sh` | 2 판과 같고, `vclips` 단계가 더해지며 `vhost` 의 V-ptc 가 npz 를 읽는다 |
| `pp_vptc_npz.py` | `extract`: V-ptc 의 clip 8 개를 npz 로 (이 머신, CPU). `vptc`: pp_check_eval 의 계산을 그 npz 로 |
| `tests/test_pp_eval_v3.py` | 시험 |

## 바뀐 곳

- `bash run_pp_eval_v3.sh RUNS vclips` (이 머신, CPU): `RUNS/vptc_clips/vptc_clips.npz` 와 `.json` 을 쓴다.
  - clip 은 pp_check_eval.py 가 고르는 것과 같다: `pp_train.Items("ptc", "train", max_traj=200)` 에서 `default_rng(0).choice(len, 8, replace=False)`.
  - npz 에는 clip 마다 Items 가 주는 그대로의 tok (float16), prop, action (NaN 포함) 과 item 번호, pick, Items 의 길이가 있다. 약 15 MB 다.
  - json 에는 npz 의 sha256, cache index 의 sha256, code 의 sha256 이 있다.
- host 로 `RUNS/vptc_clips` 를 RUNS 와 함께 옮긴다.
- `vhost` 는 npz 의 sha256 이 json 에 적힌 값과 같은지 본 뒤 `pp_vptc_npz.py vptc` 를 부른다.
  - 이 명령은 `pp_train.Items` 를 npz 의 clip 을 돌려주는 것으로 바꾸고 `pp_check_eval.cmd_vptc` 를 그대로 부른다.
  - 그래서 계산, 허용 (1e-4), 쓰는 json 은 pp_check_eval.py 의 것이다.
  - npz 에 없는 index 를 달라고 하면 멈춘다.
- 그 밖의 단계 (link, vcompare, A/B/C, report) 는 2 판과 같다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/pusht_planning_ptc/tests/test_pp_eval_v3.py
```

- 1–8 은 2 판의 시험을 3 판 script 에 돌린 것이다. 5 는 바뀌었다:
  - vclips 가 RUNS/vptc_clips 를 쓴다.
  - V-ptc 는 pp_vptc_npz.py 로 돌고 pp_check_eval.py 는 부르지 않는다.
  - sha 가 json 과 다른 npz 는 거절한다.
- 9 (새 시험) 은 이 머신의 CPU 에서 진짜 cache, dataset, PT-C weight 로 돈다.
  - pp_check_eval.py vptc (cache 길) 와 pp_vptc_npz.py extract + vptc (npz 길) 를 둘 다 돌린다.
  - 두 json 의 rows, max_rel, passed 가 bit 같은지 본다. 값은 출력하지 않는다.
  - 약 15 초 걸린다.
