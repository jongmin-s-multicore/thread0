# PT-C mechanism: R2 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 의 27.4, 27.5, 28 절과 recipe split 설계의 16.2, 16.3 절을 따른다. 아홉 크기에서 H-p (R-TF-q 대 R-TF) 의 seed 를 늘린다. 평가와 학습은 recipe split 의 통과한 code (`rs_eval.py`, `rs_train.py`) 를 고치지 않고 부른다.

| file | 하는 일 |
|---|---|
| `pm_r2.py` | vckpt (seed 0 weight 의 V-ckpt 와 V-load), venv (V-env: `venv_compare.py` 의 label 상수를 그 호출에만 바꿈) |
| `run_pm_r2.sh` | s0 (seed 0 의 열 checkpoint 를 이 머신에서 평가), s3 (seed 3 의 R-TF 와 R-TF-q 학습과 평가) |
| `tests/test_pm_r2.py` | 시험 (값을 찍지 않음) |

## seed 0 (28절)

- weight 출처: Colab A100 run 의 fetch 사본이다 (`runs/lab/hardware/colab/ss/out_ptc_s0_20261203T204218Z/tree/.../train_runs/ptc_split/PTTF_s0`, `PTTFQ_s0`). 읽기만 한다.
- V-ckpt: config.json 과 weights_step 다섯의 sha256 을 `runs/lab/hardware/hf_ptc/ptc_split_s0_weights.sha256` (59856cf7) 과 견준다. weight 는 weights_only 로 읽히고 모든 tensor 가 유한해야 한다.
- 평가: R-TF 다섯과 R-TF-q 다섯을 이 머신의 card 하나에서 rs_eval 로 낸다. 출력은 `runs/ptc_split/eval_s0_here/<ARM>_s0_e<k>.npz` 다.
- V-env (16.3): A100 평가 file 이 있는 일곱 (R-TF e26–e30, R-TF-q e26, e27) 을 이 머신의 평가와 견준다.
  - 아홉 크기의 e 와 E1 이 0.01 안, 0.10 배 u_edge 가 0.02 안이어야 한다.
  - 넘지 못하면 STOP_venv 로 멈춘다.
- 판정에는 이 머신의 평가만 쓴다.

## seed 3 (27.4)

- R-TF 다음에 R-TF-q 를 같은 card 에서 학습한다. 명령은 `rs_train.py train --kind PT --arm TF|TFQ --seed 3 --batch 8 --clip 13` 이다.
- 그 card 에서 checkpoint 다섯을 평가한다 (`runs/ptc_split/eval/<ARM>_s3_e<k>.npz`).
- loss 가 유한하지 않으면 _try1 로 옮겨 한 번 다시 한다. 두 번째도 멈추면 DIVERGED_<ARM>_s3 이고 다음 arm 으로 간다.

## 실행 (Hardware, tmux, card 하나)

```
tmux new -d -s pm-r2 'CUDA_VISIBLE_DEVICES=<card> bash $DINO_WORK/results/ptc_mech/run_pm_r2.sh s0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/r2/run.log'
```

- 인자는 s0, s3, all 가운데 하나다.
- 기록과 표시는 `runs/ptc_mech/r2/` 에 남는다: v_ckpt_s0.json, venv_*.json, card_<part>.txt, R2_S0_DONE, R2_S3_DONE, STOP_*, DIVERGED_*.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_r2.py
```
