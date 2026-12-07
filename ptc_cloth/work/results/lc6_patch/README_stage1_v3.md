# LC6-patch Stage 1 v3: tier 하나에 process 하나, GPU free 조건 (Coder, 2026-12-01)

Lab 의 지시 (2026-12-01) 와 Engineer 의 기준 T1–T7 (`results/lab/shared/engineer/20261130_lc6_patch.md`, 05:54:40Z) 을 따른다. 설계는 15절이다. 통과한 Stage 1 file (`SHA256SUMS_stage1`) 은 고치지 않았다. v2 (`lc6p_tier_v2.py`, `run_stage1_v2.sh`) 는 이 판으로 바뀌어 쓰지 않는다.

## 하는 일

- `lc6p_tier_v3.py` (부모) 는 tier 마다 자식 process 하나를 띄운다. 자식은 `lc6p_tier_v3.py bench1` 로 `lc6p_train.bench` 를 고치지 않고 부른다. 부모는 CUDA 를 쓰지 않는다.
- 부모의 thread 가 자식이 시작하기 전부터 끝난 뒤까지 1 초마다 그 card 의 `nvidia-smi` memory.free 와 compute process 를 읽는다.
  - memory.free 는 total − used − reserved 다 (Engineer). total − used 로 셈하지 않는다.
  - 표본 (epoch 초, free MiB, used MiB) 을 모두 tier file 의 `gpu_free.samples` 에 둔다. 최솟값을 표본에서 다시 셀 수 있다 (T3).
- 자식은 첫 학습 step 의 시각과 bench 끝 시각을 json 에 적는다. 이 사이가 step 구간이다 (실제 속도 구간과 batch 하나 구간). 판정에는 이 구간의 표본만 쓴다.
- 맞는 tier (T4): 오류 없음, torch 최대 22 GiB 이하, PT-A 예상 24 시간 이하, step 구간의 memory.free 최솟값 2,048 MiB 이상이다.
  - Coder 가 더한 조건: step 구간에 표본이 있고 표본 사이 간격이 3 초 이하여야 한다.
  - tier 마다 맞지 않은 까닭을 `reasons` 에 적는다: oom, error, mem, hours, free, free_record.
- 자식이 OOM 을 내면 "oom" 이다. 밖에서 죽거나 json 없이 끝나면 "child ended" 와 return code 를 적는다. 둘 다 맞지 않음이고 다음 tier 를 잰다 (T2).
- 다른 process: 자식 말고 그 card 를 쓴 process 의 pid, 이름, 최대 MiB 와 처음·마지막 표본 때의 목록을 tier 마다 적는다 (T5).
- 판정하지 않음 (Lab 규칙, Hardware 가 전함): 맞지 않은 tier 동안 다른 process 가 card 에 있었으면 그 tier 는 "not judged" 다.
  - tier 를 고르지 않는다. 기록은 `<out>.not_judged_<UTC>.json` 에 남기고 exit 4 로 멈춘다.
  - 그 일이 끝난 뒤 tier step 을 다시 시작한다.
  - 다른 process 없이 자식만 죽은 경우는 맞지 않음이다.
- 고르는 규칙: 처음 맞는 tier 를 고르고 남은 tier 는 재지 않는다 (T2).
  - `--all_tiers` 를 주면 모든 tier 를 재고 번호가 가장 작은 맞는 tier 를 고른다. 고르는 tier 는 같다.
  - Lab 의 "맞는 tier 중 가장 위" 도 같은 tier 다. tier 1 부터 차례로 보기 때문이다.
- `--start_tier k` 는 tier k 부터 잰다 (W3). 이때 `--earlier <앞 tier file>` 이 있어야 하고, 그 경로와 sha256 을 적는다.
- card 확인: 부모는 `CUDA_VISIBLE_DEVICES` 의 값 하나를 `nvidia-smi -i` 에 준다. 자식이 pid 로 찾은 자기 uuid 가 그와 다르면 exit 2 로 멈추고 아무것도 쓰지 않는다.
- tier file 의 `chosen` 은 v1 과 꼴이 같다. 그래서 `lc6p_train.py combine` 과 `lc6p_check_plan.py` 가 그대로 읽는다 (T6).
- 부모가 SIGTERM 을 받으면 자식의 process group 을 끝내고 나간다.

## run_stage1_v3.sh

- `run_stage1.sh` 와 같고 (1) 단계만 `lc6p_tier_v3.py` 를 부른다.
- `LC6P_TIER_ONLY=1` 이면 (1) 뒤에 끝난다. Lab 의 결정대로 tier step 은 guard 없이 돌리고, 그 뒤 같은 script 를 guard 아래에서 다시 시작한다. tier file 이 있으면 (1) 은 건너뛴다.
- tier 의 exit 4 (판정하지 않음) 와 exit 2 는 chain 을 그 code 로 멈춘다. exit 3 은 v1 처럼 TIER_NONE 이다.

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/lc6_patch/tests/test_tier_v3.py
```

- 만든 자식 (만든 nvidia-smi 값을 바꾸고 json 이나 OOM json 을 쓰거나 스스로 죽음) 과 만든 nvidia-smi 로 돈다. run 의 값은 읽지 않는다.
- 2026-12-01 에 CPU 에서 10/10 이었다. 11 번째 (GPU 부분) 는 CUDA 가 있을 때만 돈다: card_uuid 와 자기 pid 의 uuid 가 같은지 본다. Hardware 의 card 시험에서 돈다.
