# LC6-patch Stage 1 v2: tier 에 GPU free 조건을 더한 판 (Coder, 2026-12-01)

설계 15절 (design.md sha256 `24e0de738d4ba95c`, lab-snap `f4cf467b`) 을 따른다. 통과한 Stage 1 file (`SHA256SUMS_stage1`) 은 고치지 않았다. 바뀐 것은 tier 를 고르는 단계뿐이다.

## 바뀐 것

- `lc6p_tier_v2.py`: tier 규칙의 새 판이다. `lc6p_train.py` 의 `bench` 를 고치지 않고 부른다.
  - bench 가 도는 동안 thread 하나가 1 초마다 그 GPU 의 `nvidia-smi` memory.free 와 그 GPU 의 compute process (pid, 이름, 쓰는 MiB) 를 읽는다.
  - step 구간은 bench 의 첫 학습 step (`lc6p_train.step_fn` 의 첫 호출) 부터 bench 가 끝날 때까지다. 실제 학습 속도와 batch 하나 속도를 재는 두 구간이 들어간다.
  - 맞는 tier 의 조건: 오류 없음, peak 22 GiB 이하, PT-A 예상 시간 24 시간 이하 (9절), step 구간의 free 최솟값 2,048 MiB 이상 (15절).
  - Coder 가 더한 조건: step 구간에 표본이 하나 이상 있고 표본 사이 간격이 3 초를 넘지 않아야 한다. 빠진 초에 free 가 내려갔을 수 있기 때문이다. 간격이 넘으면 맞지 않는 것으로 적는다.
  - step 구간의 표본이 2,048 MiB 아래면 다음 step 에서 bench 를 멈춘다 (오류 "free below the floor", 맞지 않음). floor 아래에 있는 시간을 줄이려는 것이다. Hardware 의 guard 가 2 초마다 보므로 guard 가 먼저 멈출 수도 있다.
  - tier 마다 다른 process 와 그 최대 MiB 를 json 의 `gpu_free.other_processes` 와 log 한 줄에 적는다 (15절).
  - GPU 는 이 process 의 pid 를 `nvidia-smi --query-compute-apps` 에서 찾아 정한다. 못 찾으면 `CUDA_VISIBLE_DEVICES` 의 값 하나를 쓴다. 둘 다 안 되면 exit 2 로 멈춘다.
- `run_stage1_v2.sh`: `run_stage1.sh` 와 같고 (1) 단계만 `lc6p_tier_v2.py` 를 부른다. 머리 주석과 시작 줄이 다르다. combine, plan check, 학습은 v1 그대로 `lc6p_train.py` 와 `lc6p_check_plan.py` 를 부른다.

## guard 가 bench 를 멈췄을 때

- `lc6p_tier_v2.py` 는 bench 를 시작하기 전과 tier 마다 `<out>.partial.json` 을 쓴다.
- bench 안에서 process 가 끝나면 (guard 의 SIGTERM 이나 다른 까닭) 다시 시작할 때 exit 2 로 멈추고 그 tier 를 알린다.
- Hardware 가 `guard/STOPPED_gpu<g>` 에서 guard 가 그 bench 를 free 때문에 멈췄음을 확인하면 `LC6P_TIER_ARGS="--guard_stopped <tier> --guard_record <그 file>"` 로 다시 시작한다. 그 tier 는 `stopped_by_guard`, file 경로와 sha256 과 함께 맞지 않는 것으로 적히고 다음 tier 를 잰다.
- partial file 에 이미 결과가 있는 tier 는 다시 재지 않는다.
- seed 0 의 2026-12-01 05:48 UTC 멈춤은 v1 이 낸 것이라 partial file 이 없다. 그래서 v2 로 다시 시작하면 tier 1 부터 다시 잰다. 그 멈춤을 tier 1 의 결과로 칠지는 Lab 이 정한다 (Coder 는 정하지 않음).

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_tier_v2.py
```

- 만든 bench (실제 bench 처럼 `step_fn` 을 부르고 만든 속도를 냄) 와 만든 nvidia-smi 값으로 돈다. 실제 run 의 값은 읽지 않는다.
- 본 것: 표본 구간과 최솟값, floor 아래에서 bench 가 일찍 멈춤, fits 의 조건 다섯, partial file 과 guard 멈춤 뒤의 재시작, OOM, `run_stage1_v2.sh` 가 v1 과 다른 줄과 tier 호출.
- 7 번은 CUDA 가 있을 때만 돈다: `find_gpu` 가 pid 로 GPU 를 찾고 `smi_query` 가 그 GPU 를 읽는다. Hardware 의 card 시험에서 돈다.
- 2026-12-01 에 CPU 에서 7/7 이었다 (GPU 부분은 건너뜀).
