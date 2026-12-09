# PT-C on other datasets: Push Sand 평가 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_other_datasets/design.md` 의 4.1, 6, 12, 15 절이다. host1 의 card 하나에서 PT-C sand 와 기준 DINO-WM 을 평가한다. 두 행은 같은 card 에서 돈다.

| file | 하는 일 |
|---|---|
| `po_sand_eval.py` | eval (PTC 또는 DINOWM 한 행), vrepro (V-repro) |
| `run_po_sand_eval.sh` | V-repro → DINO-WM → PT-C checkpoint 다섯 (host1, tmux) |
| `tests/test_po_sand_eval.py` | 시험 (값을 찍지 않음) |

다시 쓴 code (고치지 않음):
- `po_sand.py`: 기준 run, data, encoder.
- `po_sand_train.swap()`: sand 통계, action, ACT_IN 20.
- `lc6p_train` 의 model.
- `lc_eval.forward("lehami")`: PT-C 의 rollout 과 one step.
- 기준 DINO-WM 의 `rollout`, `encode_obs`, `decode_obs`.
- 10월 도구 `eval_acwm_phys_quant.measure("acwm_push_sand")`: 모래 hue 90–102.

## 평가 (4.1)

- episode: 기준의 ind_test (group ind) 와 ood_test (group ood) 의 앞 100 이다.
  - 10월 quant 도구와 같은 길 (load_acwm_phys_split, 기준의 transform 과 칸, ind_train 의 action 통계) 로 연다.
  - model frame 은 raw 0, 5, …, 60 이다.
  - action 은 dataset 의 정규화 action 이고, raw 5t … 5t+4 를 이어 step 마다 20 이다.
- 그림과 셈: 모든 frame 을 기준 DINO-WM 의 decoder 로 그리고 10월의 measure 로 모래 pixel 을 센다.
  - real 은 실제 frame (224) 을 같은 measure 로 센다.
  - encdec 은 실제 frame 의 token (기준의 encode_obs) 을 decoder 로 그린 것이다.
- PT-C:
  - run 의 config 로 model 을 만들고, weight 를 strict 로 읽는다.
  - token 은 cache 길 (lc6p_common.encoder_and_resize / encode) 로 내고, sand 통계로 표준화한다.
  - rollout 은 실제 frame 0–3 에서 step 3–11 의 action 으로 frame 4–12 다. one step 은 실제 k−4 … k−1 에서 낸다.
  - 예측 token 은 표준화를 되돌려 기준 decoder 로 그린다.
- DINO-WM (train_sand_h1f5, model_18): history 1 이다. rollout 은 실제 frame 3 에서, one step 은 실제 frame k−1 에서 낸다.
- z1 은 두 행 모두 PT-C 의 표준화 공간 (sand 통계) 에서 낸다. z1/copy 는 (실제 k−1 − 실제 k)² 이다.
- 출력: `<PO_RUNS>/sand/eval/<label>.npz`.
  - label 은 PTC_sand_s<S>_e26..30, DINOWM_sand 다.
  - key: episodes/<g>, px/{real,encdec,roll,one}/<g> (n, 13; roll 과 one 은 step 0–3 이 NaN), z1/<g>, z1/copy/<g>, meta.

## V-repro (12.2.1)

- 기준을 10월의 법으로 따로 낸다: 실제 frame 0 에서 모든 action 으로 rollout (k = 1–12), recon 은 실제 frame 의 encoder–decoder 다.
- r(k) = (ood − ind 의 model px 평균) ÷ (같은 차의 recon px 평균) 이다.
- 이것을 `results/acwm_phys/sand_h1f5_quant.json` (PO_SAND_QUANT) 의 px_curve 와 견준다. 모든 k 에서 차가 0.01 안이면 통과다.
- 넘지 못하면 runner 가 STOP_vrepro 로 멈춘다 (설계 6: 고친다).

## 실행 (host1, PT-C sand 학습 뒤)

```
tmux new -d -s po-sand-eval 'PO_ROOT=.. PO_SAND_STORE=.. PO_SAND_DATA=.. PO_SAND_BASE=.. PO_RUNS=.. PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. \
  TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_sand_eval.sh 0 2>&1 | tee -a <log>'
```

- host1 에 이 머신의 `results/acwm_phys/sand_h1f5_quant.json` 을 PO_IN 에 sand_h1f5_quant.json 으로 둔다.
- 끝 표시는 `<PO_RUNS>/sand/SAND_EVAL_DONE`, 멈춤은 STOP_vrepro, STOP_train, STOP_code 다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_eval.py
```
