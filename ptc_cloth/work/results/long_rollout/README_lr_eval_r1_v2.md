# 긴 rollout: R1 seed 1, 2 (lr_eval_r1_v2.py)

Coder2, 2026-12-09 (Lab 요청). `lr_eval.py` 와 `lr_eval_r1.py` 는 고치지 않고 import 한다. 설계 3절의 R1 행은 서술용이다.

## 바뀐 것

- `--seed 0|1|2`. seed k 는 `train_runs/ptc_mech/R1_s<k>` step 61,170 을 읽고, V-repro 는 `runs/ptc_mech/eval/R1_s<k>_e30.npz` 와 비교하고, `runs/long_rollout/eval/R1_s<k>.npz` 를 쓴다. rollout 경로와 file 의 key 는 seed 0 판과 같다.
- checkpoint 확인: Hardware 목록 `runs/lab/hardware/pm/lists/R1_s<k>_train.sha256` 의 값과 비교한다 (seed 0 판과 같다). 목록이 없으면 멈춘다. seed 1, 2 의 목록은 Hardware 가 12-09 01:51Z 에 만들었다. 목록 경로와 sha256 은 meta 의 `checkpoint_record` 에 남는다.

## seed 0 대조

runner 가 먼저 seed 0 을 `runs/long_rollout/r1_v2_check/R1_s0.npz` 에 다시 쓰고, 저장된 `eval/R1_s0.npz` (e24c8c50) 와 비교해 `r1_v2_check/s0_check.json` 을 남긴다. 통과 조건은 key, episode 이름, NaN 위치, checkpoint, prep 이 같고, 두 V-repro 가 통과이고, `roll_mean` 상대 차 1e-4 이하, video token 1e-3 이하, set 별 px 합 상대 차 1e-3 이하다. 모든 배열이 bit 까지 같은지는 `exact_equal` 에 따로 적는다. 통과하지 못하면 seed 1, 2 를 실행하지 않는다.

CPU 시험에서는 v1 과 v2 를 같은 episode 로 실행해 배열이 bit 까지 같은지 확인한다.

## 실행

```bash
tmux new -d -s lr-r1v2 'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/long_rollout/run_lr_eval_r1_v2.sh 2>&1 | tee -a $DINO_WORK/runs/long_rollout/eval_r1_v2.log'
```

- GPU 0 (RTX 3090 Ti) 은 `R1_s0.npz` 를 만든 card 다. seed 0 판은 46초 걸렸으므로 세 seed 는 몇 분이면 끝난다.
- 끝 표시: `runs/long_rollout/R1V2_DONE` 또는 `R1V2_FAILED`.
- `lr_eval_v2.py` 의 report 는 R1 을 읽지 않는다. `lr_read_v3.py` 는 `R1_s0.npz` 만 읽으므로 seed 1, 2 를 읽으려면 Analyst 쪽 reader 가 새로 필요하다.

## 시험

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/long_rollout/tests/test_lr_eval_r1_v2.py
```
