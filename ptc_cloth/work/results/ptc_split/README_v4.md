# PT-C recipe split: seed 2 를 GPU 1 에서 평가한 report (Coder, 2026-12-05)

설계 16절 (design.md sha256 `331b7f66468a0f7e`) 을 code 로 옮긴다. 통과한 `rs_report_v3.py` 는 고치지 않고 불러 쓴다 (`mark_seeds`, `readable`, `arm_seed`, `diverged_of`). 판정 규칙과 문턱은 v3 과 같다.

## 입력

| seed | 판정에 쓰는 file | 인자 |
|---|---|---|
| 0 | Colab A100 VM (v3 과 같음) | `--colab-lc6 0=DIR --colab-runs 0=DIR --vtoken 0=JSON --venv 0=JSON` |
| 1 | 이 machine (`runs/lc6_patch`, `runs/ptc_split`) | 기본값 |
| 2 | 이 machine 의 GPU 1 에서 낸 평가 file | `--gpu1-lc6 DIR` (PT-C), `--gpu1-runs DIR` (R-TF, R-TF-q) |

- seed 2 의 L4 평가 file 열 개 (PT-C s2, R-TF s2) 는 `--l4-lc6 DIR`, `--l4-runs DIR` 로 준다. 판정에는 쓰지 않고 V-env 와 서술 (16.3, 16.4) 에만 쓴다.
- 각 DIR 아래에 `eval/<arm>_s2_e<k>.npz` 가 있다. GPU 1 folder 는 Hardware 가 정한다.
- `--vtoken2 JSON` 은 seed 2 의 arm 을 학습한 L4 VM 마다 하나씩 준다. 모두 `passed` 가 true 여야 한다.
- `--checks2 JSON` 은 Engineer 가 쓰는 16.2 의 check 기록이다. 꼴은 다음과 같다.

```json
{"V-ckpt": {"PT-C": "sha", "R-TF": "sha", "R-TF-q": "other"}, "V-load": {"PT-C": true, "R-TF": true, "R-TF-q": true}}
```

- V-ckpt 의 값:
  - `"sha"`: VM 쪽 sha 기록과 견주어 같았다.
  - `"other"`: 16.2 의 마지막 항목의 길 (끝까지 읽힘, step, 유한, `shared_tensors_sha256`) 로 통과했다.
  - `false`: 다섯 가운데 하나라도 확인하지 못했다.
- GPU 1 folder 를 주면 `--l4-lc6`, `--l4-runs`, `--checks2` 도 함께 줘야 한다. GPU 1 folder 를 주지 않으면 seed 2 는 "끝나지 않음" 이다.

## seed 2 를 읽는 조건 (16.2, 16.3)

가설마다 본다. H-loss 는 R-TF 와 PT-C, H-p 는 R-TF-q 와 R-TF 다.

- 두 arm 이 GPU 1 의 다섯 run-checkpoint 에서 gate 를 넘는다.
- 두 arm 의 V-ckpt 와 V-load 가 통과다.
  - V-ckpt 가 false 인 arm 은 "읽지 않음 (checkpoint 를 확인하지 못함)" 이다. 그 arm 의 GPU 1 file 은 읽지 않는다. file 이 1–4 개여도 멈추지 않는다.
  - V-load 가 false 인 arm 은 "V-load 실패" 다.
- `--vtoken2` 의 json 이 모두 통과다.
- V-env (이 machine) 가 통과다. report 가 file 에서 직접 계산한다.
  - 열 짝 (PT-C s2, R-TF s2 의 e26–e30) 이 모두 있다.
  - 짝마다 두 meta 의 weights sha 가 같다.
  - 아홉 크기의 e, E1 의 차가 모두 0.01 이하다.
  - 0.10 배 u_edge 의 차가 0.02 이하다.

그 밖의 arm-seed 에서 file 이 1–4 개면 v3 처럼 멈춘다 (받아 오다 만 것).

## 16.4 의 서술과 표시

- **checkpoint 열 개의 표 (GPU 1 − L4):** 칸은 다음과 같다.
  - e 와 E1 의 차 가운데 가장 큰 절댓값
  - 0.10 배 u_edge 의 차 (부호 있음)
  - 4.2 배 u_rel 의 차 (부호 있음)
  - G1, G2, G3, gate 가 두 card 에서 같은지
  - weights sha 가 같은지
- **D_loss,2 의 두 값:**
  - GPU 1 의 값과 L4 file 로 낸 값을 나란히 적는다.
  - 칸은 14.2 의 칸 (≥ τ, < 0.05, 사이) 이다. τ 는 H-loss 0.10 배 판정의 문턱이다.
  - 두 칸이 다르고 seed 2 가 H-loss 에서 읽혔으면, H-loss 의 판정 문장에 "seed 2 의 D_loss 는 평가 card 에 따라 칸이 바뀐다" 를 붙인다.
  - 칸의 견줌과 이 문장은 0.10 배에만 쓴다. 4.2 배의 두 값은 서술로만 적는다.
- **c 와 문턱 표시:**
  - c 는 열 짝에서 본 0.10 배 u_edge 차의 가장 큰 절댓값이다.
  - GPU 1 의 D_loss,2 나 D_p,2 (0.10 배) 가 문턱 (τ, 0.05, −τ, −0.05) 에서 c 보다 가까우면 (|D − 문턱| < c) 그 값 옆에 "문턱 가까이 (card 의 차 안)" 를 적는다.
  - 판정은 바뀌지 않는다.
- **R-TF-q s2 의 확인 길:** V-ckpt 가 `"other"` 이고 seed 2 가 H-p 에서 읽혔으면, H-p 의 판정 문장에 "R-TF-q s2 의 checkpoint 는 VM 쪽 sha 와 견주지 못했다" 를 붙인다.

## 문장 (16.5)

- 14.2 의 고정 문장 대신 16.5 의 card 문장과 까닭의 문장을 붙인다.
- seed 마다 평가 meta 의 card 와 torch 를 적는다. seed 2 의 L4 평가 (PT-C, R-TF) 의 card 도 한 줄 더 적는다.
- 다음 경우에는 "맞지 않음" 을 적는다.
  - seed 0 의 card 가 A100 이 아니다.
  - seed 1 의 card 가 RTX 3090 Ti 가 아니다.
  - seed 2 의 GPU 1 file 의 card 가 RTX 3090 (Ti 아님) 이 아니다.
  - seed 2 의 GPU 1 file 이나 L4 file 의 torch 가 2.3.0 이 아니다.
  - L4 file 의 card 가 L4 가 아니다.
- **서술:**
  - v3 의 표에 seed 2 의 L4 arm 두 줄 ("2 (L4, 서술)") 을 더한다.
  - D 표에 seed 2 의 L4 줄을 더한다 (H-loss 만).
  - PT-C 의 seed 값에 seed 2 의 L4 값을 옆에 적는다.

## 출력

`<out>/rs_v4_values.json`, `rs_v4_tables.md` 이고 덮어쓰지 않는다. 입력은 symbolic link 로 모은다.

| folder | 담는 것 |
|---|---|
| `<out>/inputs/` | 판정에 쓰는 file |
| `<out>/inputs_l4/` | L4 열 개 |
| `<out>/inputs_gpu1_l4pairs/` | 짝을 이루는 GPU 1 file |

각 folder 의 `sources.json` 에 원래 경로와 sha256 이 있다.

```bash
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/ptc_split/rs_report_v4.py --colab-lc6 0=<VM0 lc6_patch> --colab-runs 0=<VM0 ptc_split> --vtoken 0=<vt0.json> --venv 0=<venv0.json> --gpu1-lc6 <GPU 1 lc6 folder> --gpu1-runs <GPU 1 ptc_split folder> --l4-lc6 runs/lab/hardware/colab/ss/out_ptc_s2_20261204T062620Z/tree/home/hanbin5/Research/machine/runs/lc6_patch --l4-runs runs/lab/hardware/colab/ss/out_ptc_s2_20261204T062620Z/tree/home/hanbin5/Research/machine/runs/ptc_split --vtoken2 <L4 VM 마다 vt json> --checks2 <Engineer 의 16.2 json> --out runs/ptc_split/report_v4
```

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs_v4.py
```

- 가짜 평가 file 만 쓴다 (test_rs_v3.py 와 같은 꼴).
- 시험 4 는 16.4 표의 차를 따로 계산한 값과 견준다.
  - e, E1, u_edge: `colab_seeds/venv_compare.values`
  - u_rel: 한 checkpoint 의 `dec_block` seed 값
- 2026-12-05 에 8/8 이 지났다 (thread0-clothsize 에서 `source repro/env.sh` 뒤).
