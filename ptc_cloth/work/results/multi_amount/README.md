# sand_sim 여러 양 실험: 평가와 report (2026-12-08, Coder1)

설계 `results/lab/design/20261209_multi_amount/design.md` 의 3, 4, 12, 14.2, 18, 23절이다. 입력 이름은 Coder0 (학습), Coder2 (측정 decoder), Analyst (봉인 읽기) 와 맞췄다.

| file | 하는 일 |
|---|---|
| `ma_eval.py` | `prep` (시험 episode 의 token, Real pixel, 화면 끝; decoder 없음), `encdec` (decoder 의 pixel 과 V-decode), `eval` (행·checkpoint 마다 rollout, one step) |
| `ma_report.py` | 창 W1–W3, R, e, gate, G-long, V-read, 짝 bootstrap 표시, H-width·H-model, 23절의 token 서술 (numpy 만) |
| `run_ma_eval.sh` | prep → encdec → rows → report (decoder 가 없으면 tokens → report) |
| `tests/` | `test_ma_eval.py` (학습·decoder 쪽은 stand-in, 진짜 dataset class 와 mask), `test_ma_report.py` |

다시 쓴 code (고치지 않음): `results/sand_sim/{gen_sand, edge_touch, sand_train}`, `lc6_patch/{lc6p_common, lc6p_decoder, lc6p_vread}`, `lehami_cloth/lc_eval.forward`, DINO-WM 의 `VWorldModel.rollout`.

- model frame 은 raw 0, 5, …, 270 의 55 장이다. rollout 은 실제 0–3 (DINO-WM 은 실제 3) 뒤 4–54. W1 = 4–12 (판정), W2 = 13–28, W3 = 29–53.
- one step 은 step k 마다 PT-C 가 실제 k−4 … k−1, DINO-WM 이 실제 k−1 에서 낸다. 51 개 window 를 batch 로 묶어 계산한다.
- Real pixel 은 224 로 줄인 실제 frame, Enc-Dec 은 cache token 을 측정 decoder 로 그린 것이다. 화면 끝 (`edge`) 은 512 원본 frame 으로 본다. sand 생성기에는 작업 공간 clip 이 없어 `clip` 은 모두 False 다.
- 설계 14.2 의 "DINO-WM multi 의 decoder" 대안은 쓸 수 없다 (DINO-WM 학습에 decoder 가 없다). decoder 가 없으면 token 서술만 낸다.

## 실행

```
cd $DINO_WORK/thread0-clothsize && source repro/env.sh
export CUDA_VISIBLE_DEVICES=0
for s in prep encdec rows report; do bash $DINO_WORK/results/multi_amount/run_ma_eval.sh $s || break; done
```

필요한 것: `SAND_RAW` 의 `a*_test/` (276 frame, metadata.pt), `data_ssd/sand_sim_train/{single,multi}/{token_stats.npz, slim.pt}` 와 PT-C 의 swap 이 읽는 cache 정보, `train_runs/multi_amount/` 의 네 run, 측정 decoder.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -B results/multi_amount/tests/test_ma_eval.py      # 와 test_ma_report.py
```
