# PT-C recipe split: 세 seed 의 report (Coder, 2026-12-03)

설계 14.2 절과 15 절, Engineer 의 기준 C3-1 – C3-8 을 code 로 옮긴다. 통과한 `rs_report.py` (두 seed) 와 `rs_report_v2.py` (seed 하나) 는 고치지 않는다. 학습과 평가 code 도 그대로다.

## 입력

| seed | 어디서 | PT-C | R-TF, R-TF-q |
|---|---|---|---|
| 0 | Colab A100 VM | VM 에서 다시 학습한 PT-C (`--colab-lc6 0=DIR`) | `--colab-runs 0=DIR` |
| 1 | 이 machine | LC6-patch 의 평가 file (`runs/lc6_patch/eval`) | `runs/ptc_split/eval` |
| 2 | Colab L4 VM | `--colab-lc6 2=DIR` | `--colab-runs 2=DIR` |

- VM folder 는 받아 온 folder 의 뿌리다. 그 아래에 `eval/` 이 있고, 발산 기록이 있으면 `stage1/run_status_seed<S>.json` 이 있다.
- Colab seed 의 V-token 과 V-env 는 `results/colab_seeds` 의 `vt_compare.py`, `venv_compare.py` 가 쓴 json 이다 (`--vtoken S=JSON`, `--venv S=JSON`). json 의 `passed` 를 읽는다.
- 입력은 `cs_common.merge` (results/colab_seeds, 통과함) 로 `<out>/inputs` 에 symbolic link 로 모은다. `sources.json` 에 link 마다 원래 경로와 sha256 이 있다.
- folder 를 주지 않은 Colab seed 는 "끝나지 않음" 이다. 한 seed 의 평가 file 이 1–4 개면 받아 오다 만 것으로 보고 멈춘다.
- 발산 기록의 arm 이름은 chain 의 꼴 ("PT-TF", "PT-TFQ") 과 report 의 꼴 ("R-TF", "R-TF-q") 을 모두 받는다.

## 판정

- arm 과 seed 마다 다섯 run-checkpoint 로 `lc6p_report.dec_block` 을 낸다. 다섯 모두 G1–G3 를 넘으면 그 seed 에서 gate 를 넘는다. seed 값은 0.10 배 u_edge (a010) 와 4.2 배 u_rel (a420) 이다.
- 읽는 seed 는 가설마다 센다 (H-loss: R-TF 와 PT-C, H-p: R-TF-q 와 R-TF). 두 arm 이 그 seed 에서 gate 를 넘어야 하고, Colab seed (0, 2) 는 V-token 과 V-env 도 넘어야 한다. 읽지 않은 seed 는 까닭과 함께 적는다.
- D_s = u(앞 arm) − u(뒤 arm) 이고 부호를 둔다.
- `mark_seeds` 는 읽는 seed 의 수에 따라 길을 고른다 (설계 15: 끝나고 읽을 수 있는 seed 를 모두 쓴다). 길은 `PATHS` 한 곳에 있다.

| 읽는 seed | 길 | N | 참 | 거짓 |
|---|---|---|---|---|
| 셋 | 14.2 | arm 마다 짝 셋의 \|차\| 평균 (= (최대 − 최소) × 2/3), 두 arm 가운데 큰 쪽 | D_s ≥ τ 가 둘 이상이고 D_s < 0.05 가 없음 | D_s < 0.05 가 둘 이상이고 D_s ≥ τ 가 없음 |
| 둘 (어느 두 seed 든) | 5 절 | 두 seed 사이 차, 두 arm 가운데 큰 쪽 | 둘 다 D ≥ τ | 둘 다 D < 0.05 |
| 하나 | 11 절 | 빌린 N_u (`runs/predictor_compare/one_seed_constants.json`) | D ≥ τ | D < 0.05 |
| 없음 | – | – | 읽지 않음 | |

- τ = max(0.15, 2N) 이다. 그 밖은 가를 수 없음이다. seed 하나의 판정에는 "seed 하나 (예비)" 를 붙인다.
- 반대 방향의 문장은 D_s ≤ −τ 가 둘 이상이고 D_s > −0.05 가 없을 때 붙인다 (두 seed 면 둘 다 ≤ −τ, 하나면 D ≤ −τ).
- 4.2 배는 같은 식으로 내고 서술로 적는다. V-read-D 가 그 쪽의 set 에서 넘지 못하면 가를 수 없음이다. LC6-patch Stage 0 의 V-ref 가 G1 이나 G2 에서 넘지 못하면 모든 판정이 가를 수 없음이다 (v1 과 같다).

## 문장과 서술

- seed 마다 평가 meta 의 card 와 torch 판을 한 줄씩 적고, 14.2 의 고정 문장을 붙인다. meta 의 card 가 고정 문장 (A100, RTX 3090 Ti, L4) 과 맞지 않는 seed 가 있으면 그 seed 를 적는다.
- 서술 표: seed 와 arm 마다 gate, G1–G3 의 수, 0.10 배와 4.2 배의 seed 값과 class. LC6-patch 의 PT-C seed 0 (RTX 3090) 을 같은 표의 끝 줄에 둔다 (서술에만 쓴다). seed 마다 D_loss 와 D_p (0.10 배, 4.2 배) 는 읽지 않은 seed 도 값이 있으면 적는다.
- arm 마다 발산하지 않은 seed 모두로 낸 class 와 DINO-WM all9-lr (같은 도구) 의 class 를 적는다.
- 출력은 `rs_v3_values.json`, `rs_v3_tables.md` 이고 덮어쓰지 않는다.

```bash
CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/ptc_split/rs_report_v3.py --colab-lc6 0=<VM0 lc6_patch> --colab-runs 0=<VM0 ptc_split> --vtoken 0=<vt0.json> --venv 0=<venv0.json> --colab-lc6 2=<VM2 lc6_patch> --colab-runs 2=<VM2 ptc_split> --vtoken 2=<vt2.json> --venv 2=<venv2.json> --out runs/ptc_split/report_v3
```

## 시험

```bash
CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/tests/test_rs_v3.py
```

- 2026-12-03 에 10/10 이 지났다 (thread0-clothsize 에서 `source repro/env.sh` 뒤).
- 시험 2 는 설계의 글에서 따로 쓴 판정 함수와 `mark_seeds` 를 견준다. τ, 0.05, −τ, −0.05 둘레 (±1e-9) 와 무작위 값, 읽는 seed 0–3 개에서 4,800 경우가 모두 같았다.
- report 시험 (4) 은 test_rs.py 5b 와 같은 꼴의 가짜 평가 file 을 쓴다.
