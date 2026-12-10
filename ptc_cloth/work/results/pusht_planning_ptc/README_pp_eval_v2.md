# PushT planning 평가 2 판: remote host 의 RTX 3060 (Coder, 2026-12-07)

설계 `results/lab/design/20261206_pusht_planning_ptc/design.md` 18절 (647f8ce8) 과 Lab 의 부탁 (2026-12-07) 에 따라 만들었다. 이 file 은 값이 나오기 전에 썼다.

통과한 `run_pp_eval.sh` 와 python file (`SHA256SUMS_pp_eval` 1b98c5be, `SHA256SUMS_pp_train` d3f6b0b6) 은 고치지 않는다. 새 file 은 셋이다.

| file | 하는 일 |
|---|---|
| `run_pp_eval_v2.sh` | RUNS folder 와 행을 인자로 받는 실행 차례. 통과한 python file 을 지금 판과 같은 명령줄로 부른다 |
| `pp_vhost.py` | host 기록 (`versions`), V-host (1) 비교 (`compare`), 칸 C 의 규칙 (`cgate`), card 종류 검사 (`cards`) |
| `tests/test_pp_eval_v2.py` | 시험 |

## 지금 판과 다른 점

- 출력 folder 는 첫 인자 RUNS 다. 새 folder 는 `runs/pusht_planning_ptc_3060` 이다. 옛 folder (`runs/pusht_planning_ptc`) 를 주면 시작하지 않는다 (18.2).
- 행 하나만 돌린다: `A deq`, `A ptc`, `A deq1` (MPC 10 회까지), `B deq`, `B ptc` (3 회), `C deq`, `C ptc` (2 회). pp_plan.py 의 명령줄은 `--targets`, `--out` 의 경로 말고는 지금 판과 같다 (시험 2).
- 출력 꼴은 지금과 같다: `RUNS/plan/<칸>_<행>/plan.npz, plan.json`. `targets`, `stage1`, `openloop`, `vpub` 은 `link` 단계가 옛 folder 쪽으로 거는 link 다. Analyst 의 `pp_analyst_read_v2.py` 는 그대로 읽는다. 행마다 `host.json` (host, card, torch, rollout chunk) 이 더 생긴다.
- 칸 C 를 돌릴지 정하는 검사 (칸 B 의 한 행이 3 번 넘게 성공) 는 RUNS 의 `plan/B_deq`, `plan/B_ptc` 를 읽는다. 두 행이 RUNS 에 없으면 시작하지 않는다. 다른 host 에서 돌린 B 행은 먼저 RUNS 로 옮겨 온다.
- interpreter 는 `PP_PY` 다 (기본 `$DINO_WORK/envs/dino_wm/bin/python`). host 에서는 `$HOST_WORK/pusht/envs/dino_wm_pusht/bin/python` 을 준다. `PP_ENV_FILE` 을 주면 그 file 을 먼저 source 한다 (DINO_WORK, PP_PY, PP_REPO, DINO_CKPT, PP_TRAIN, PP_STATS, PP_CACHE 를 적어 둘 수 있다).
- planning 하는 단계 (vhost, A, B, C) 는 시작 전에 확인한다.
  - code 의 sha256 (세 SHA256SUMS);
  - 목표 file 8 개, D-eq weight (94c05620), PT-C weight (82e4c0eb), 공개 checkpoint, hydra.yaml, stats.npz 의 sha256 이 이 머신의 것과 같은지;
  - torch 가 `2.3.0+cu121` 인지 (다르면 시작하지 않는다, 18.1);
  - card 이름에 `PP_CARD` (기본 `RTX 3060`) 가 들어 있는지.
- rollout chunk 는 `PP_CHUNK` (기본 150, 지금 판의 값) 로 모든 행에 같게 준다.
- 끝나지 못한 행은 다시 부르면 처음부터 돈다. pp_plan.py 는 끝에서만 file 을 쓴다 (18.4).

## 단계

```
bash run_pp_eval_v2.sh RUNS link                 # CPU. 옛 folder 의 PREP_DONE 이 있어야 한다
bash run_pp_eval_v2.sh RUNS vhost                # GPU. RUNS/vhost/<host>/ : versions.json, v_ptc.json, pub/ (V-pub 의 처음 10 episode)
bash run_pp_eval_v2.sh RUNS vcompare DIR DIR ... # CPU. host 들의 pub/ 를 견준다 -> ROWS_MAY_SPLIT (0) 또는 ROWS_ONE_HOST (3)
bash run_pp_eval_v2.sh RUNS A deq                # GPU. 행 하나
bash run_pp_eval_v2.sh RUNS report               # CPU. card 검사 (RUNS/cards.json) 뒤 pp_report.py, pp_videos.py
```

- V-host 의 `pub/` 는 지금 판 prep 의 V-pub mine 과 같은 명령줄이다 (`--row pub --exact`, targets_A10, max_iter 10).
- `vcompare` 는 episode 마다 성공 여부가 모든 host 에서 같은지, action_len 이 같은지, 끝 상태의 가장 큰 차를 `RUNS/vhost/v_host.json` 에 적는다. 성공 수는 출력하지 않는다. 목표 file, weight, planner 설정, chunk, code 가 다른 folder 는 견주지 않는다.
- `report` 는 RUNS 의 모든 행의 `host.json` 이 같은 card 종류, chunk, torch 일 때만 돈다 (18.1). 영상은 `results/pusht_planning_ptc/videos_<RUNS 의 이름>` 에 쓴다.
- report 의 판정 문장 (pp_report.py, 통과한 판) 에는 18.5 의 "학습은 RTX 3090, planning 은 RTX 3060 (remote host)" 이 들어가지 않는다. 이 말은 Designer 의 result.md 와 Analyst 의 판독에 붙인다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/pusht_planning_ptc/tests/test_pp_eval_v2.py
```

model 도 planning 도 돌리지 않는다. 임시 folder 에 가짜 DINO_WORK 를 만들고 code 와 목표 file 을 복사한다. 진짜 weight 는 link 로 두고 sha256 만 읽는다. 가짜 interpreter 가 python 명령줄을 모두 적고 빈 출력을 만든다. 통과한 `run_pp_eval.sh` 를 같은 가짜 tree 에서 돌려 그 명령줄을 기준으로 삼는다.

1. 통과한 file 이 바뀌지 않았다. bash -n. 새 sums.
2. 일곱 행의 pp_plan.py 명령줄이 `--targets`, `--out` 을 빼면 지금 판과 같다. DINO_WM_* 도 같다. `--targets` 는 RUNS/targets 의 file (옛 file 로 가는 link), `--out` 은 RUNS/plan/<칸>_<행> 이다.
3. Analyst 가 읽는 꼴, host.json, CELL_A_DONE / CELL_B_DONE. 옛 folder 의 plan/ 은 그대로다.
4. 칸 C 는 RUNS 를 읽는다. 옛 B 가 3 을 넘어도 RUNS 의 B 가 못 넘으면 C_SKIPPED 다. B 행이 없으면 시작하지 않는다.
5. V-host: pub 명령줄이 지금 판의 V-pub 과 같다. V-ptc 를 돈다. vcompare 의 셋 (나눔, 한 host, 거절).
6. 거절: 옛 folder, 다른 torch, 다른 card, 칸에 없는 행, interpreter 없음. 아무 행도 planning 하지 않는다.
7. PP_ENV_FILE 의 PP_PY 를 쓴다.
8. report: card 검사, RUNS 의 folder. 다른 card 의 행이 있으면 report 를 만들지 않는다.
