# PT-C 를 다른 dataset 에: PhyWorld seed 2, 3 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_other_datasets/design.md` 의 2, 3, 5, 6절과 12.2.3 이다. PW-patch 의 PT-C 를 host2 에서 새 seed 2, 3 으로 학습하고 평가한다. token 은 host2 에서 PW-patch 의 code 로 다시 낸다 (host4 의 memmap 을 sshfs 로 읽지 않는다).

PW-patch 의 통과한 file (`results/pw_patch`) 은 고치지 않고 부른다. 새로 쓴 것은 확인과 사슬뿐이다.

| file | 하는 일 |
|---|---|
| `po_pw.py` | V-token 표본 뽑기와 견줌, PW-patch 의 통계로 바꿔 놓기, V-recipe, V-repro |
| `run_po_pw.sh` | host2 의 사슬: Stage 0 → 확인 넷 → seed 마다 학습과 평가 |
| `tests/test_po_pw.py` | 시험 |

## recipe (3절)

- PW-patch tier 2: batch 4, clip 14, 61,170 step, fp32, checkpoint 다섯 (53,014 … 61,170). `pw_train.py train --kind PT --arm C --seed S --batch 4 --clip 14 --tokens stored`.
- 학습 목록: PW-patch 와 같은 법이다. `lh_common.split_clips(n, seed)` 가 clip 570,000 개의 90 % 를 seed 로 고른다. 그래서 seed 0, 1 이 서로 다른 목록이었던 것처럼 seed 2, 3 도 각자의 목록을 쓴다. batch 차례도 seed 가 정한다 (`StepBatchSampler`).
- 표준화 통계: PW-patch 의 통계 (host4 의 `token_stats.npz`) 다. host2 가 낸 통계는 `token_stats_host.npz` 로 남긴다.
- token: host2 에서 `run_stage0.sh` (PW-patch 의 Stage 0, `pw_tokens.py --store-train`) 로 낸다. eval 과 train token 이 PW_STORE 에 약 150 GB 다.

## 사슬 (`run_po_pw.sh 2 3`)

| 차례 | 하는 일 | 나오는 것 (PW_RUNS) | 넘지 못하면 |
|---|---|---|---|
| 0 | code sha (pw_patch 의 stage0, stage0_v2, stage1_v2, stage1_v3, stage3_v3; ptc_other 의 SHA256SUMS_po_pw), PO_IN 의 file 넷 | | `other/STOP_code`, `STOP_inputs` |
| 1 | PW-patch Stage 0: token, real_recon, probe, DINO-WM step 40,000–60,000 을 이 card 에서 (`pw_dino.py`), `pw_stage0.py`, `pw_stage0_v2.py` | `stage0/` | stage0_v2.json 의 stop 이 true 이면 `STOP_stage0` |
| 2 | V-token: 이 host 의 표본 64 frame 을 host4 의 표본과 견줌 | `other/vtoken.json` | `STOP_vtoken` (token 을 다시 낸다. 다시도 넘지 못하면 Lab) |
| 3 | 통계: host4 의 token_stats.npz 를 넣음 (sha256 이 PT-C seed 0 config 의 것과 같아야 함) | `other/stats.json` | `STOP_stats` |
| 4 | V-repro: DINO-WM step 60,000 의 one step (ID, fast) 이 host4 의 값과 0.02 안 | `other/vrepro.json` | `STOP_vrepro` |
| 5 | bench: PT-A (가장 무거운 arm), batch 4, clip 14, 100 step 의 GPU 최댓값 ≤ 10.8 GiB | `other/bench.json` | `STOP_bench` |
| 6 | seed 마다: PT-C 학습. config.json 이 생기면 곧 V-recipe. 끝나면 `pw_eval_v2.py` | `other/vrecipe_s<S>.json`, `eval/PTC_s<S>_*`, `other/EVAL_DONE_s<S>` | V-recipe 실패: 학습을 멈추고 `STOP_vrecipe_s<S>` |

- 끝 표시는 `other/PO_PW_DONE` 이다. 출력이 있는 차례는 건너뛰므로 다시 시작할 수 있다. 멈춘 학습은 last.pt 에서 잇는다 (pw_train 의 `--resume`).
- loss 가 유한하지 않으면 run 을 `PTC_s<S>_try1` 로 옮기고 처음부터 한 번 더 한다. 두 번째도 멈추면 학습 발산이다 (`other/run_status_s<S>.json`). 그 seed 는 평가하지 않고 다음 seed 로 간다. 옮길 때 V-recipe file 도 `vrecipe_s<S>_try1.json` 으로 옮겨 새 run 을 다시 확인한다.
- seed 0, 1 은 받지 않는다 (PW-patch 의 run 이다).

## 확인의 규칙 (`po_pw.py`)

- **V-token** (6절, 12.2.3): ID 평가 video 앞 여덟과 fast 평가 video 앞 여덟 (`pw_common.sample_eval_videos`, 무리마다 8), frame 0, 8, 16, 24 의 64 frame 이다. frame 마다 상대 오차 ‖host − host4‖ / ‖host4‖ (float16 칸을 float32 로) 를 내고, 가장 큰 값이 1e-2 이하면 통과다. 가장 큰 칸의 차와 bit 같은 frame 수도 적는다.
  - host4 쪽 표본은 Hardware 가 host4 에서 `po_pw.py vtoken-pick --out host4_vtoken.npz` 로 내어 host2 의 PO_IN 에 둔다.
- **통계**: host4 의 file 의 sha256 이 PW-patch PT-C seed 0 config 의 `tokens.stats.sha256` 과 같아야 바꿔 놓는다. host 와 host4 의 token_mean, token_std 의 가장 큰 상대 차를 적는다 (서술).
- **V-recipe** (6절): 새 run 의 config 가 PT-C seed 0 의 config 와 seed, shared_tensors_sha256, start_checks, started_utc, tokens, device 만 다르다. 이 다섯은 PW-patch 의 seed 0 과 seed 1 의 config 가 서로 달랐던 key 이고, device 는 card 다. 더해 kind PT, arm C, 통계의 sha256 이 같고, 시작 확인이 통과해야 한다. code_sha256 은 같아야 한다 (다르면 not_allowed 에 나온다).
- **V-repro** (6절): 이 host 에서 다시 낸 DINO-WM step 60,000 의 one step 속도 (ID, fast) 가 host4 의 stage0_v2.json 의 값과 0.02 안이다. 10월의 저장 값 (`pw_stage0.STORED`: ID 2.4868, fast 4.0009) 과의 차도 적는다 (서술).

## 실행 (host2, Hardware)

먼저 할 것:
- disk: PW_STORE 에 약 150 GB (설계 5절, Hardware 가 확인).
- PO_IN (기본 `PW_RUNS/other/in`) 에 file 넷을 둔다:
  - `host4_vtoken.npz`: host4 에서 `PW_STORE=<host4 store> python results/ptc_other/po_pw.py vtoken-pick --out host4_vtoken.npz` (같은 이름의 .json 도 함께).
  - `host4_token_stats.npz`: host4 의 PW_STORE/token_stats.npz.
  - `PTC_s0_config.json`: 이 머신의 `runs/pw_patch/combined_train_runs/PTC_s0/config.json`.
  - `host4_stage0_v2.json`: 이 머신의 `runs/pw_patch/host4/stage0/stage0_v2.json`.

```bash
tmux new -d -s po-pw 'PW_ROOT=<root> LH_ROOT=<lhp> PW_DATA=<data> PW_STORE=<store> PW_RUNS=<runs> PW_TRAIN_RUNS=<train_runs> PW_PY=<root>/envs/dino_wm/bin/python \
  CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_pw.sh 2 3 2>&1 | tee -a <log>'
```

- env 는 PW-patch 와 같다 (pw_common.py 의 PW_*, LH_ROOT, TORCH_HOME, PW_PY). PW-patch 의 code 자리는 `PO_PW_CODE` (기본 `results/pw_patch`) 다.
- 어림 시간 (5절): token 1–2 시간, 학습 seed 마다 3–7 시간, 평가 seed 마다 0.5 시간.

## 값 전에 알릴 것 (11절)

- 학습 목록은 seed 가 고르는 90 % 다 (위). V-list 의 "PW-patch 와 같다" 는 같은 법 (split_clips) 으로 읽었다. seed 2, 3 의 목록이 seed 0 의 목록과 번호까지 같지는 않다.
- token 의 sha: host2 가 낸 train_tokens.npy 의 sha256 은 `stage0` 의 tokens.json 에 남는다. 학습이 쓰는 file 의 sha256 은 run 의 config.json (`tokens.file`) 에 남는다.
- bench: `other/bench.json`.

## 시험 (`tests/test_po_pw.py`, CPU)

이 머신의 parabola_eval.npz (무리 나눔) 를 쓰고, token file (빈 곳이 많은 전체 크기 eval_tokens.npy), 통계, config, stage0 file 은 만들어 쓴다. 사슬 시험에서는 가짜 python 이 PW-patch 의 GPU 차례 (pw_tokens, pw_vread, pw_dino, pw_stage0, pw_stage0_v2, pw_train bench / train, pw_eval_v2) 를 대신한다. po_pw.py 는 진짜 python 으로 돈다.

- vtoken-pick 의 64 frame 이 make_report.groups 의 ID, fast 앞 여덟의 frame 0, 8, 16, 24 이고 칸이 file 과 같다.
- vtoken: 같으면 통과, 0.5 % 잡음 통과, 2 % 잡음 실패, frame 이 다르면 실패.
- stats: 바꿔 놓음, 틀린 file 은 실패하고 store 는 그대로, 두 번째 부름은 확인만.
- vrecipe: 허용한 차는 통과, batch, 통계 sha, arm 이 다르면 실패. vrepro: 0.01 통과, 0.03 실패.
- 사슬: seed 2, 3 이 끝까지 돎. seed 0 거절. 입력이 없으면 멈춤. V-token 실패면 학습하지 않음. V-recipe 실패면 학습을 멈추고, 다시 시작해도 학습하지 않음. seed 2 가 두 번 발산하면 seed 3 은 이어 감.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_other/tests/test_po_pw.py
```
