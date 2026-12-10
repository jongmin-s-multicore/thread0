# 긴 rollout: 긴 천 episode 의 생성 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_long_rollout/design.md` 의 2절과 13절이다. 이 판은 생성만 한다. encode, 50 step 평가, 영상은 다음 code 다.

| file | 하는 일 |
|---|---|
| `gen_long.py` | 긴 episode 생성, seed 확인, 상태, claim 정리, action 확인 (--vact), bench |
| `run_gen_long.sh` | bench (a010, a420 다섯씩) 와 gen (seed 확인 → worker 셋 → status, 표지) |
| `tests/test_gen_long.py` | 시험 (가짜 FleX env, CPU, 값을 찍지 않음) |

## 바꾼 것은 길이뿐

- simulator, 천의 물성, camera, 해상도, 영상 꼴은 cloth_sim code 를 고치지 않고 부른다.
  - 부르는 것: `thread0-clothsim/repro/cloth_sim` 의 cloth_env, cloth_env_ladder, actions, gen_ladder, gen_dataset.write_video.
  - 영상 꼴: 512 × 512, 16 fps, h264 crf 23.
- 0.10 배와 4.2 배는 ln1/a010, pr420/a420 을 만든 s 를 쓴다 (`runs/lab/size_law/s0/ladder_scale_r0.json`, a010 0.3464, a420 1.8635).
- action 은 275 step 이다 (raw frame 276, frameskip 5 로 model frame 0–55). 50 step rollout 은 model frame 4–53 을 쓴다.
- action 을 내는 법 (13절 가):
  - actions_ood.sample_parts (noise 배율 1) 를 n step 으로 늘린 것이다.
  - 같은 난수를 같은 차례로 뽑는다.
  - 처음 세 step 만 멈춰 있다. 그 뒤로 AR(1) 의 상태 (속도) 와 쌓인 자리가 다음 64 step 으로 이어진다.
  - drift MU 는 actions.py 의 상수다. 뽑는 값이 아니어서 64 step 마다 같은 MU 를 쓴다.
  - 그래서 첫 64 step 은 지금 생성 code 의 같은 stream 과 bit 같다. `--vact` 가 이것을 확인한다 (300 seed, 세 공 시작 자리에서 같음).
- clip (13절 나): 문턱은 없다.
  - episode 마다 작업 공간이나 공 규칙이 바꾼 step 수를 적는다 (전체와 첫 64 step).
  - `--status` 가 크기마다 그 비율의 중앙값을 낸다.
- 불안정 episode (13절 다): 다시 뽑지 않는다.
  - 영상 없이 `.unstable/episode_<i>.json` 만 남긴다 (seed, 까닭, 실패한 step).
  - 한 크기에서 N 의 30 % 를 넘게 빠지면 status 의 unread_generation 이 true 다.

## seed

- reset seed 는 90,000,000 + 100,000 × s_idx + i 다.
  - s_idx 는 a010, a026, a040, a060, ind, a160, a200, a248, a420 의 차례 (0–8) 다.
- x0 는 default_rng(seed) 의 첫 uniform 이다.
- action 은 default_rng([seed, 17, 10]) 이다 (ladder, 4.2 배 짝과 같은 법).
- `--check_seeds` 는 cloth_sim, action_ood(_prime), ladder, pairs, pairs_42, pairs_42b 의 저장 seed 와 견준다. N = 100 까지 겹침이 0 임을 확인했다 (2026-12-08).

## 일의 차례

- claim 으로 나눌 때 번호 i 를 모든 크기에서 낸 뒤 i + 1 로 간다.
- 크기는 2절의 첫 무리 (1.00, 1.60, 4.2, 0.10 배) 를 먼저 하고, 그다음 0.60, 0.26, 0.40, 2.00, 2.48 배다.
- 마감에 멈추어도 모든 크기의 N 이 같고, 첫 무리가 뒤처지지 않는다.

## 출력

- `<LR_DATA>/<size>_long/episode_%05d.mp4`, `.meta/episode_%05d.json`, `.unstable/episode_%05d.json`. LR_DATA 의 기본은 `$DATA/data/cloth_sim_long/gen` 이다.
- json 의 key: video_path, actions (실행한 step, n × 8), commanded_actions, length, n_steps, seed, action_seed, x0, size, s_idx, number, scale_s, cloth_dimx, cloth_dimy, n_attempts, clipped_steps, clipped_steps_first64, clip_fraction, gen_worker, gen_host, gen_gpu_index, gen_gpu_name, gen_driver, gen_utc, t_sim_s, t_enc_s.
- `<LR_OUT>` (기본 `runs/long_rollout/gen`) 에는 다음을 둔다:
  - seeds_gpu<G>.json, status_gpu<G>.json, worker 별 log, GEN_DONE_gpu<G> ("0 <UTC> complete|partial") 이나 GEN_FAILED_gpu<G>.
  - bench 는 bench_gpu<G>/bench.json 이다.

## 실행 (Hardware)

```
# 1. bench: a010, a420 다섯씩 (2절의 N 규칙)
tmux new -d -s lr-bench 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/long_rollout/run_gen_long.sh bench 2>&1 | tee -a $DINO_WORK/runs/long_rollout/bench.log'
# 2. 생성: N 을 bench 로 고른 뒤. GPU 두 장이면 각각 시작한다 (claim 으로 나눔)
tmux new -d -s lr-gen0 'CUDA_VISIBLE_DEVICES=0 LR_N=<N> bash $DINO_WORK/results/long_rollout/run_gen_long.sh gen 2>&1 | tee -a $DINO_WORK/runs/long_rollout/gen0.log'
```

- 멈춘 뒤 다시 시작하려면 같은 명령을 쓴다. 끝난 episode 는 건너뛴다.
- 모든 worker 가 멈춘 때에만 LR_CLEAN_CLAIMS=1 을 붙여 끝나지 않은 claim 을 지운다.
- remote host 에서 돌릴 때는 LR_ROOT 와 LR_DATA 를 그 host 의 경로로 둔다. 같은 code 와 s file 이 있어야 한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/long_rollout/tests/test_gen_long.py
```
