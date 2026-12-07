# cloth mid4 후속, Part 1: PT-C mid4 의 seed 인자판 (Coder, 2026-12-07)

설계 `results/lab/design/20261207_cloth_mid4_followup/design.md` 의 3, 7, 8, 13.2절과 Lab 의 부탁 (2026-12-07) 에 따라 만들었다. 이 file 은 새 run 의 값이 나오기 전에 썼다.

통과한 file 은 고치지 않는다: `m4_train.py`, `run_m4_stage1.sh` (`SHA256SUMS_m4_stage1` bf51f619), lc6_patch 의 `lc6p_train.py`.

| file | 하는 일 |
|---|---|
| `m4_train_v2.py` | `train` (seed 인자), `bench` (학습할 arm 과 kind), `vseed` (V-seed), `check200` (seed 0 을 다시 돌려 처음 200 step 을 견줌) |
| `run_m4_c_seed.sh` | Hardware 가 실행하는 차례: bench, 학습, V-seed |
| `tests/test_m4_c_seed.py` | 시험 |

## 학습

- 명령줄은 `run_m4_stage1.sh` 의 줄과 같고 seed 와 folder 만 바뀐다:
  `m4_train.py train --kind PT --arm C --seed S --batch 8 --clip 13 --out train_runs/cloth_mid4/PTC_s<S> [--resume]`.
- 학습 목록, token cache, 표준화 통계, action file 은 seed 0 과 같은 file 이다. stage 1 의 입력 (`runs/cloth_mid4/stage1/STAGE1_DONE`) 이 있어야 시작한다.
- seed 0 은 이 script 로 돌리지 않는다. 통과한 run 이 있기 때문이다.

## 출력 이름

| 것 | 자리 |
|---|---|
| 학습 run | `train_runs/cloth_mid4/PTC_s<S>` |
| bench | `runs/cloth_mid4/stage1_s<S>/bench.json` |
| V-seed | `runs/cloth_mid4/stage1_s<S>/v_seed.json` |
| 발산 기록 | `runs/cloth_mid4/stage1_s<S>/status.json` (`{"diverged": ["PTC_s<S>"]}`), `STAGE1_DIVERGED` |
| 끝 표시 | `runs/cloth_mid4/stage1_s<S>/STAGE1_DONE`, `STAGE1_FAILED` |

## bench

- 통과한 bench 명령에는 `--arm` 이 없어 arm A 로 돌았다 (Lab 의 알림).
- `m4_train_v2.py bench --kind PT --arm C ...` 는 통과한 `lc6p_train.bench` 함수에 kind 와 arm 을 넘긴다. 그 밖은 같다: 세 속도, peak memory, 버리는 weight (seed 12345).

## V-seed (8절, 13.2)

- 학습이 config.json 을 쓰자마자 run script 가 V-seed 를 돈다. 넘지 못하면 학습을 멈춘다.
- seed 0 의 config 와 다를 수 있는 칸은 seed, shared_tensors_sha256 (처음 weight), started_utc, device, host 뿐이다.
- `mid4_inputs.json` 은 utc 만 다를 수 있다.
- 다른 칸의 이름만 출력하고 값은 출력하지 않는다.

## seed 0 의 확인 (8절: config 와 처음 200 step 의 loss 가 같은 card 에서 같다)

```
CUDA_VISIBLE_DEVICES=0 python results/cloth_mid4/m4_train_v2.py check200 --out runs/cloth_mid4/check200_s0/run --report runs/cloth_mid4/check200_s0/check200.json
```

- seed 0 을 새 folder 에 61,170 step 의 schedule 그대로 시작하고, 첫 log 기록 (step 200) 이 나오면 멈춘다. 1 분 안팎 걸린다.
- 통과한 run (RTX 3090 Ti) 과 같은 card 종류인 GPU 0 에서 돌린다.
- config 는 started_utc 와 device 의 cuda_visible_devices, utc 말고 같아야 한다.
- step 200 의 기록은 시간과 memory 의 칸 (sec_per_step, mem_available_gib, shmem_gib, rss_shmem_gib, gpu_peak_gib) 말고 같아야 한다.
- 같은지만 출력한다. 다르면 다른 칸의 이름을 적는다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_c_seed.py
```

1. 통과한 file 이 바뀌지 않았다. bash -n. sums.
2. seed 0 의 train 명령줄은 run_m4_stage1.sh 의 줄과 같다. seed S 는 S 와 PTC_s<S> 만 다르다. 이름이 _s<S> 로 끝나지 않는 --out 은 거절한다.
3. bench 가 arm 과 kind 를 받는다. CPU 에서 진짜 bench 를 2 step 돌리면 arm C 로 적힌다.
4. vseed: 허용한 칸만 다르면 통과. lr 이나 mid4 입력이 다르거나, seed 가 기준과 같으면 실패.
5. check200 의 부분: 첫 기록 뒤에 process 를 멈춘다. 비교는 같으면 통과하고, loss 칸이나 config 칸이 다르면 실패한다.
6. 가짜 DINO_WORK 와 가짜 interpreter 로 run script 를 돌린다.
   - seed 1: bench 의 arm 이 C 이고, train 은 --seed 1 로 돈다. V-seed 가 통과하고 stage1_s1/STAGE1_DONE 이 생긴다.
   - 두 번의 non-finite: status.json 의 diverged 가 PTC_s2 이다.
   - V-seed 를 넘지 못하는 config: 학습을 바로 멈춘다.
   - seed 0: 거절한다.
