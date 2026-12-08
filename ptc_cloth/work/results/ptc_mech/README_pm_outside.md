# PT-C mechanism: 바깥 card 의 행 (F2c, LG, T1q8, T1p8, E3 seed 1, E6 seed 1) (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 20, 44, 45 절이다. 팀원의 RTX PRO 6000 에서 44.2 의 행을 한 번에 하나씩 학습한다. 바깥의 설명은 branch 의 `ptc_cloth/OUTSIDE_RUNS_v2.md` 에 있다. 통과한 file (각 행의 code, E5 의 바깥 file) 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_outside.py` | refs (이 머신에서 보낼 file 모음), prep (바깥에서 mid4 입력 만들기), run (TF32 끄고 module 부르기), early (시작 때 V-recipe), vback (돌려받은 뒤 V-recipe), pack (upload 폴더), tokref (V-out-token 의 이 머신 쪽 표본) |
| `run_pm_outside.sh` | 행 하나의 사슬 (바깥) |
| `tests/test_pm_outside.py` | 시험 (값을 찍지 않음) |

## mid4 입력을 바깥에서 만드는 법 (20.1: data 와 학습 목록은 바뀌면 안 됨)

- 이 머신의 file 을 그대로 보낸다 (`refs`, sha256 을 `inputs.json` 에 적음):
  - cache 의 `index.json` (episode 목록, 차례, offset), `train_actions.npy`, `mid4_actions.h5` 와 `.json`, `token_stats.npz` 와 `.json`, F2c 의 `c.json` (Engineer 가 V 한 e4ac24ab).
  - 그래서 바깥 run 의 config.json 에 적히는 `cache_index_sha256`, `stats_sha256`, `action_pairing` 이 이 머신의 것과 같다.
- 바깥에서 만든다 (`prep`): `cache/train_tokens.npy`. 3,800 episode 의 모든 frame 을 index.json 의 차례와 offset 대로, cache 의 token 길 (slim cfg 의 dataset transform, lc6p_common.encoder_and_resize / encode: dinov2_vits14, Resize 196, float16, 256 frame 씩) 로 낸다.
  - dataset 의 정규화 action 이 보낸 `train_actions.npy` 와 bit 같은지 본다.
  - episode 넷 (크기마다 첫 episode) 의 frame 0, 32 를 `token_sample.npz` 로 남긴다. 돌아오면 이 머신의 같은 행 (`tokref`) 과 V-out-token 으로 견준다 (상대 1e-2, card 가 달라 bit 같지 않음).
- 시험 3 에서 CPU 로 낸 두 episode 의 token 이 이 머신의 cache (3090 Ti) 와 frame 마다 상대 1e-2 안이었다.

## 행마다의 사슬 (`run_pm_outside.sh <ROW> [F2c 장치]`)

0. code sha (pm_outside 와 행의 SHA256SUMS, cloth_mid4, lc6_patch, dh_models), data, card 하나, `$DINO_WORK/outside_refs/inputs.json` 을 확인한다.
1. prep 를 한 번 한다 (모든 행이 함께 씀).
2. 행의 CPU 확인을 이 머신과 같이 한다: F2c 는 info, V-reduce, V-ramp, V-cap. LG 는 info, V-reduce, V-EL. T1 은 info, V-substep. E3 는 info, V-nop. E6 은 info, V-delta.
3. bench 를 학습하는 card 에서 한다 (44.2):
   - LG: r = 16, 4, 0 의 48 시간 규칙 → `r.json`. 모두 넘으면 OUT_SKIPPED.
   - T1q8: m = 8, 4, 2 (memory 가 모자라면 checkpointing) → `runs/ptc_mech/t1q8_s0/m.json`. T1p8 은 그 m 을 쓴다.
   - F2c: V-bench-F2c (λ = 1). 인자의 장치로 유한하지 않으면 장치 3 을 더해 한 번 더 한다. 그것도면 OUT_SKIPPED → `devices.json`.
   - E3, E6: bench 는 기록만 한다.
4. 학습: `pm_outside.py run` 이 TF32 를 끄고 (matmul, cudnn; 44.1) 행의 train 명령을 부른다 → `precision.json`.
   - config.json 이 생기면 곧 `early` (V-recipe) 를 본다. 보낸 참조 config 와 행 module 의 허용 key 만 다른지 보고, 실패하면 학습을 멈춘다.
   - 참조는 F2c → F2b s0, LG → C mid4 s0, T1p8 → F2a s0, E3 s1 → C mid4 s1, E6 s1 → M s1 이다. T1q8 의 짝 T1q1 은 이 머신에서 학습해, 돌아온 뒤 `vback` 에서 본다.
   - loss 가 유한하지 않으면 다시 하지 않는다 (`status.json`, OUT_DIVERGED). 그래도 pack 은 한다.
5. LG 는 checkpoint 다섯의 V-spd 를 낸다. `run.json` (card, driver, torch, CUDA) 을 쓰고, pack 으로 `$DINO_WORK/upload/runs/<ROW>_s<S>_<card>_<RUN_ID>/` 를 만든다.

## 돌려받은 뒤 (이 머신, Hardware 와 Engineer)

- 받은 폴더의 SHA256SUMS 를 확인한다. weight, config.json, log.jsonl, mid4_inputs.json 을 `train_runs/ptc_mech/<ROW>_s<S>/` 에, `runs/` 아래 기록을 `runs/ptc_mech/<row 소문자>_s<S>/` 에 둔다. Analyst 가 읽는 자리 (eval, status.json, host_restart.json) 는 이 머신의 run 과 같다.
- `pm_outside.py vback --row <ROW> --seed <S> --run train_runs/ptc_mech/<ROW>_s<S> --out ...`: 이 머신의 참조와 행 module 의 허용 key 만 다른지 본다. mid4_inputs.json 은 바깥 경로 (cache, stats, actions_h5) 와 시각만 다를 수 있다. cache index 와 통계의 sha 는 같아야 한다.
- V-out-token: `pm_outside.py tokref --out ...` 와 받은 token_sample.npz 를 견준다 (상대 1e-2).
- F2c 의 제한 기록 (gstats) 과 모든 평가 (G1–G3, V-frame) 는 6.1 대로 이 머신의 RTX 3090 Ti 에서 한다.
- card 와 torch 는 run.json, env.txt 와 Engineer 의 기록에만 남기고 판정 문장에는 쓰지 않는다 (44.1, 45).

## 시험 (`tests/test_pm_outside.py`, CPU)

- refs 의 file 과 sha. prep (두 episode, CPU) 의 복사가 bit 같고, token 이 이 머신의 cache 와 상대 1e-2 안이다. 바뀐 file 은 멈춘다.
- run: TF32 를 끄고, 인자를 넘기고, exit code 를 돌려준다.
- early: 허용한 차는 통과, batch 가 다르면 실패, T1q8 은 건너뜀.
- vback: 바깥 경로만 다르면 통과, cache index 가 다르면 실패.
- pack: file 목록, text 에 DINO_WORK 경로 없음, SHA256SUMS.
- runner (가짜 python):
  - E3 끝까지. F2c 장치 3 더함. LG r 4. T1q8 m 4 와 m.json.
  - early 실패면 학습 멈춤. 유한하지 않으면 OUT_DIVERGED 이고 pack 은 함.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_outside.py
```
