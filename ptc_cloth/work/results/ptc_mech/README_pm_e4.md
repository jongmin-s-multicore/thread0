# PT-C mechanism: training of E4 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` (9e5a33c5) 3.2, 6.1, 7 의 E4 다. DINO-WM predictor 의 attention 을 3×3 local conv 로 바꾸고, B 의 trainer 와 명령으로 학습한다.

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `predictor_multi.py`, `predictor_long.py`: B 의 trainer.
- `m2_checks.py`: 명령을 읽는 도구.
- `pm_e5.py vlist`: 학습 목록 검사.
- `pm_e5_mm.make_disk_encode_split`: 디스크 token.

| file | 하는 일 |
|---|---|
| `pm_e4.py` | E4 의 slim (predictor target 만 바꿈), 명령, parameter 수, V-conv, 학습 |
| `predfno_pred_variants.py` | 10월 `thread0-predfno/models/pred_variants.py` 의 byte copy (sha256 dafeb3d5). 그 branch 에서 commit 되지 않은 file 이라 여기에 둔다 |
| `run_pm_e4.sh` | E4 학습 (GPU 1, RTX 3090) |
| `tests/test_pm_e4.py` | 시험 |

## Network

10월의 conv predictor (`OperatorPredictor`, op "conv") 다.

- ViT 의 block 짜임은 그대로 둔다: pre-LayerNorm residual block 6 개, MLP 2048, dropout 0.1, 마지막 LayerNorm, abs 출력.
- attention 자리에 down (404 → 96), 14×14 patch 격자의 3×3 circular convolution, up (96 → 404) 이 들어간다.
  - convolution 은 `LocalConv` 다. 이동한 사본 아홉을 matmul 하나로 처리하고, bias 는 없다.
- positional embedding 은 없고, frame 은 하나다 (num_hist 1).
- width 96 과 kernel 3 은 10월 run 의 값이다 (`--op_width 96`, `--conv_kernel 3`).
- 10월 run 과 다른 점: 10월은 Cloth Move 에서 fp32 로 학습했다. E4 는 B 의 TF32 와 bf16 을 쓴다 (설계 한계 4).

## B 의 trainer 에 넣는 법

- `predictor_multi.py` 는 slim 의 config 로 `hydra.utils.instantiate(cfg.predictor, num_patches, num_frames, dim)` 를 부른다.
- 그래서 E4 는 config 의 `predictor._target_` 만 `pm_e4.conv_predictor` 로 바꾼 slim 사본을 쓴다.
  - depth, mlp_dim, dropout 은 같은 block 에서 읽는다.
  - heads, emb_dropout, pool 은 conv network 가 쓰지 않는다.
- 명령은 B 의 seed 0 명령에서 세 곳만 다르다: slim (첫 위치 인자), out folder (셋째 위치 인자), `--tag mid4conv`.
- token 은 기본으로 디스크 file 에 둔다 (`PM_E4_TOKENS=disk`, `pm_e5_mm` 의 길, 시작마다 V-mm).
  - E5 v1 의 OOM 을 보면, B 의 자리 (GPU 에 17.3 GB) 는 24 GB 에서 여유가 적다.
  - `PM_E4_TOKENS=b` 를 주면 B 의 자리를 쓴다. token 의 값은 같고 자리만 다르다.

## 값 전에 알릴 것

- parameter 수: E4 는 10,920,322 (predictor 10,919,992, action encoder 310, proprio encoder 20) 다. B 는 19,964,562 다.
- receptive field: 한 층은 3×3 이웃만 읽는다 (V-conv). block 여섯을 쌓으면 출력 token 하나에 닿는 입력은 13×13 이다 (14×14 격자의 169 token). 설계 2절의 13×13 과 같다.
- bench 는 Hardware 가 script 의 학습 단계 앞에서 낸다 (`predictor_multi.py` 의 200 step bench, `train.log`).

```
tmux new -d -s pm-e4 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_e4.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e4_train/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e4.py
```

- 1: 통과 file 과 10월 file 의 byte copy 가 그대로인지.
- 2: slim 이 predictor target 만 다른지.
- 3: 명령이 세 곳만 다른지.
- 4: parameter 수, 그리고 E4 predictor 를 넣은 VWorldModel 의 CPU forward.
- 5: V-conv.
- 6: `--list_only` 와 목록 검사.
- 7: 검사를 넘지 못한 명령을 거절하는지.
- 8: runner 가 다른 card 와 다른 token 자리를 거절하는지.
