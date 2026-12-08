# PT-C mechanism: E5 on an outside card (Coder, 2026-12-08)

사용자의 말 ("GPU VRAM 많이 먹는거 다른 사람들이 돌려준대. 어떻게 돌리면 되는지 정리해서 github issue로 올려", "다 public으로") 과 Lab 의 부탁, 설계 20절 (827daea4) 에 따라, 팀원이 24 GB 넘는 card 에서 E5 를 돌리는 묶음이다. 안내문은 `OUTSIDE_RUNS.md` 이고, branch `hanbin5/ptc-cloth` 의 `ptc_cloth/OUTSIDE_RUNS.md` 와 GitHub issue 로 옮긴다. 통과한 file 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_e5_out.py` | prep (template 에 바깥 경로를 넣음), train (B 의 trainer 를 그대로 돌리며 token 표본과 처음 weight 의 sha 를 기록), pack (돌려줄 file 과 SHA256SUMS), initref, tokref (이 머신의 기준) |
| `run_pm_e5_outside.sh` | 바깥 card 의 한 줄 명령 |
| `outside_e5/train.log.template`, `train_s0.log.template` | B 의 log 줄 둘. 이 머신의 작업 folder 와 data 자리를 `@DINO_WORK@`, `@DATASET_DIR@` 로 바꿨다 |
| `OUTSIDE_RUNS.md` | 팀원용 안내 (영문) |
| `tests/test_pm_e5_out.py` | 시험 |

## 짜임

- 바깥에서도 통과한 `pm_e5.py` 의 slim, cmd, windows, params, vlist 를 그대로 쓴다. 그 file 이 읽는 B 의 log 와 학습 목록의 자리는 환경 변수 (`PM_B_LOG`, `PM_B_TRAIN_LOG`, `PM_DATA`) 로 준다.
  - prep 가 template 에 바깥의 `DINO_WORK`, `DATASET_DIR` 를 넣어 그 log 를 만든다.
  - 그래서 바깥의 `cmd.json` 은 이 머신의 E5 명령과 위치 인자 셋만 다르다: slim, data root, out folder.
  - 80 GB card 에서는 `--token_devices cuda:0` 도 다르다. 이것은 pm_e5.py cmd 가 허락하는 칸이다.
- train 은 `predictor_multi.main` 을 그대로 부르고, 두 이름을 기록용으로 감싼다. 계산은 바뀌지 않는다.
  - `encode_split`: 원래 함수를 부른 뒤, token 표본을 `token_sample.npz` 에 둔다. 표본은 학습 목록의 0, 950, 1900, 2850 번째 episode (크기마다 첫 episode) 의 frame 0 과 32 다 (설계 20.2).
  - `VWorldModel`: parent 의 `__init__` 뒤에 predictor 와 두 encoder 의 state dict sha256 을 `init.json` 에 적는다. bench 의 버리는 model 이 먼저 만들어지므로 마지막 기록이 학습 model 이다 (20.3 V-out-init).
  - 끝나면 `run.json` 을 쓴다 (시간, GPU peak memory, card, torch, CUDA).
- pack 은 20.2 의 목록과 `env.txt`, `steps.json`, `SHA256SUMS` 를 upload folder 에 둔다.
  - text file (.json, .jsonl, .log, .txt) 안의 바깥 `DINO_WORK`, `DATASET_DIR`, `HOME` 은 `$DINO_WORK`, `$DATASET_DIR`, `$HOME` 으로 적는다. 공개 repo 에 바깥의 경로를 올리지 않기 위해서다.
  - checkpoint 와 npz 는 byte 그대로 둔다.
- 이 머신에서 쓰는 기준 도구:
  - `initref`: seed 0 의 처음 weight sha. `torch.manual_seed(0)` 뒤 predictor_multi 의 build 차례 (proprio, action, predictor) 로 `pm_e5.build_cpu` 를 부른다.
  - `tokref`: 이 머신의 E5 token (pm_e5_mm 의 memmap) 에서 같은 표본 frame.
- runner 가 거절하는 것:
  - RUN_ID 에 다른 글자가 있을 때
  - data 가 없을 때
  - card 가 둘 이상 보일 때. batch 24 를 한 card 에서 돌리는 것이 20.1 이다.

## 이 머신에만 있던 입력

공개 branch 에 넣는다 (Lab 에 알림).

- slim checkpoint `runs/cloth_size/slim/cloth_sim_slim.pt` (c57454ea, 57 KB).
  - cfg 안에 `ckpt_base_path: /home/hanbin5/Research/machine/train_runs` 한 줄이 있다. 바꾸면 sha 가 달라지므로 그대로 둔다.
  - 학습에는 쓰이지 않는다.
- mid4 학습 목록 `runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json`. episode 이름과 규칙만 있다.
- B 의 log 줄은 template 으로 바꿔 넣는다. 원래 log 는 넣지 않는다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e5_out.py
```

학습이 도는 동안 돌리므로 작게 만들었다. a060_train 의 실제 episode 둘, CPU DINOv2, thread 넷을 쓴다. 임시 folder 에 바깥 DINO_WORK 를 꾸민다.

- 1: 통과 file 이 그대로인지, template 에 이 머신의 경로가 없는지.
- 2: prep 와 pm_e5.py 가 바깥 folder 에서 V-hist 를 넘는지. 명령이 이 머신의 것과 slim, data root, out 만 다른지.
- 3: wrapper 가 token 을 바꾸지 않는지, 표본이 원래 행과 bit 같은지.
- 4: init 기록이 initref 와 같은지.
- 5: pack. 경로가 placeholder 로 바뀌는지, SHA256SUMS -c 가 통과하는지, 거절할 것을 거절하는지.
- 6: tokref.
- 7: runner 의 거절.
