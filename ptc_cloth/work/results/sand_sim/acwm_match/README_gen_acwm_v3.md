# gen_acwm v3: 가라앉힘 길이와 양마다의 알갱이 수 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 16절 (8c0f8409). 마찰 0.25, r 0.075, L 5 의 smoke 가 V-settle 과 V-amount 를 넘지 못했다 (넓이가 알갱이 수에 비례하지 않음, frame 0–3 변화가 최대 3.1 %). v1 (`SHA256SUMS_gen_acwm` 06ee3fd0) 과 v2 (`SHA256SUMS_gen_acwm_v2` bd0e078b) 는 통과한 file 이라 고치지 않았다. `gen_acwm_v3.py` 가 v2 를 import 해 더한다. 17절에 따라 Designer 가 먼저 마찰 0.5 를 현재 code (v2) 로 smoke 하고, 그것이 넘지 못하면 이 v3 를 쓴다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v3.py` | config 의 `settle`, `nx_by_amount`; `--sweep_settle`, `--tune_amounts`, `--c1`, `--smoke` (양 계수 반영) |
| `run_gen_acwm_v3.sh` | v2 runner 의 모드와 settle, tuneamt, c1 |
| `tests/test_gen_acwm_v3.py` | CPU 시험 (가짜 pyflex) |

## 순서 (Hardware)

```
R=<root>; export SA_ROOT=$R SA_PY=$R/envs/dino_wm/bin/python SA_OUT=$R/runs/sand_sim/acwm_match AM_ACWM=<ACWM ind_train> CUDA_VISIBLE_DEVICES=0 EGL_GPU=0 PATH=<ffmpeg>:$PATH
S=$R/results/sand_sim/acwm_match/run_gen_acwm_v3.sh
SA_CONFIG=<cfg_r0.075_L5_f<마찰>.json> bash $S settle      # -> $SA_OUT/settle/{settle.json, cfg_settle.json}
SA_CONFIG=$SA_OUT/settle/cfg_settle.json bash $S tuneamt   # -> $SA_OUT/tuneamt/{tune_amounts.json, cfg_amt.json}
SA_CONFIG=$SA_OUT/tuneamt/cfg_amt.json bash $S c1          # 1.0 배가 달라졌는지: C1 (rc 3 이면 생성하지 않고 Lab 과 Designer 에게)
SA_CONFIG=$SA_OUT/tuneamt/cfg_amt.json bash $S smoke       # V-amount, V-settle, V-count, V-mask, V-action 과 frame 0 그림
SA_CONFIG=$SA_OUT/tuneamt/cfg_amt.json bash $S gen
```

## 하는 일

- **settle**: 가라앉힘 길이 120, 180, 240, 300, 420, 600, 900 solver step 마다, 여덟 양마다 SA_PER (4) episode 를 판을 먼 곳에 둔 채 (frame 0 과 3 의 모래 pixel 변화) 와 실제 action 의 처음 4 frame 으로 (판이 닿는 효과를 함께) 돌려 변화와 넓이를 적는다. 모든 양의 모든 episode 에서 판이 먼 변화가 2 % 이하인 가장 짧은 길이를 고르고 (3.0 배가 가장 큰 더미), `cfg_settle.json` 에 `settle` 로 넣는다. 닿는 효과가 남는지는 `path_change_max_at_chosen` 에 적힌다. 어느 길이도 안 되면 종료 코드 3.
- **tuneamt**: 양마다 한 변 알갱이 수 nx 를 가라앉힌 뒤 frame 0 의 넓이에 맞춘다. 1.0 배를 먼저 3.3453 (원본 ind_train 중앙값) 의 3 % 안으로 맞추고 (가라앉힘이 길어져 넓이가 달라지므로), 다른 양은 그 1.0 배의 실측 넓이 × 양 (2.2 배 group 은 7.15 / 3.35 배) 의 3 % 안으로 맞춘다. 모두 5 % 안인지 본다 (smoke 의 V-amount 가 1.0 배의 넓이에 대한 비이므로). 한 변의 알갱이 수는 x 와 z 가 다를 수 있다 (nx x nz, 두 수의 차 2 이하, 한 칸이 약 7 %). 층 수는 같다. 표에 알갱이 수와 1.0 배에 대한 비가 있다.
- **c1**: v2 의 평가 (`evaluate`) 로 같은 20 episode 에서 C1, C2, C3 를 다시 낸다.
- **smoke**: v1 의 smoke 뒤에 V-amount 를 양 계수 (2.2 는 2.134) 로 다시 계산하고 settle 과 nx_by_amount 를 checks.json 에 적는다. 양마다 frame 0 그림 (`<양>_f0.png`, 처음 세 episode) 이 V-look 용으로 남는다.
- 생성 (`gen`) 은 config 의 settle 과 nx_by_amount 를 쓴다. 모든 episode 의 json 의 `settle_steps`, `nx` 가 그 값이다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v3.py
```
