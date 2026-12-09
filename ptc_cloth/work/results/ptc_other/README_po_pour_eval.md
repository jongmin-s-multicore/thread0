# PT-C on other datasets: Pour Water 평가 (Coder 2, 2026-12-08)

설계 `results/lab/design/20261208_ptc_other_datasets/design.md` 의 16.3, 16.5, 17, 19절이다. 한 card 에서 PT-C pour 와 기준 DINO-WM `train_pw_h1f5` 를 평가한다. Push Sand 평가 (`po_sand_eval.py`, 통과) 를 따르고, 그 file 은 고치지 않았다.

| file | 하는 일 |
|---|---|
| `po_pour_eval.py` | eval (PTC 또는 DINOWM 한 행), vrepro (V-repro) |
| `run_po_pour_eval.sh` | V-repro → DINO-WM → PT-C checkpoint 다섯 (tmux) |
| `tests/test_po_pour_eval.py` | 시험 (값을 찍지 않음) |

다시 쓴 code (고치지 않음):
- 10월 `repro/eval/eval_pour_water.py` (hanbin5/water 의 blob e92fb6a9, thread0-clothsize 의 file 과 같다): water_mask, band_count, to_u8, water_px_frame0, W0_SPLIT, FILL_FROM.
- `po_pour.py` (data, encoder), `po_pour_train.swap()` (pour 통계, action, ACT_IN 10), `lc6p_train` 의 model, `lc_eval.forward("lehami")`.
- 기준 DINO-WM 의 `rollout`, `encode_obs`, `decode_obs`.

## 평가 (16.3, 17, 19)

- episode: ind_test 50 과 ood_test 50 이다. 10월 길 (load_acwm_pour_water_split, default_transform 224, ind_train 980 episode 의 action 통계) 로 연다.
- group: ind (ind_test), low 와 high (ood_test 를 frame 0 의 물 pixel W0 로 4,000 에서 나눔, 10월 26 / 24).
- model frame 은 raw 0, 5, …, 295 (60) 이다. action 은 dataset 의 정규화 action (차원 1, 3) 을 raw 5t … 5t+4 로 이어 step 마다 10 이다.
- rollout 은 실제 frame 0–3 뒤 model step 4–59 (56 step) 이다. one step 은 같은 step 4–59 에서 낸다.
  - PT-C: 실제 0–3 의 token (cache 길, pour 통계로 표준화) 에서 step 3–58 의 action 으로 낸다. one step k 는 실제 k−4 … k−1 에서 낸다.
  - DINO-WM (model_6, 10월 평가의 checkpoint, history 1): rollout 은 실제 frame 3 에서, one step 은 실제 frame k−1 에서 낸다.
- 그림과 셈: 모든 frame 을 기준 DINO-WM 의 decoder 로 그리고, 10월 mask 로 두 번 센다.
  - band: 상자 띠 (224 px 에서 x 87–193, y 140–187, 4,982 px). 판정은 이것으로 한다.
  - full: 화면 전체 (50,176 px). 서술이다.
  - real 은 실제 frame (224) 을 같은 법으로 센다. encdec 은 실제 frame 의 token (기준의 encode_obs) 을 decoder 로 그린 것이다.
- V-decode (6절): PT-C 행에서 실제 frame 의 cache 길 token 을 표준화했다가 같은 길로 되돌려 그린 값을 `px/<band|full>/vdecode/<g>` 에 둔다. 시험에서는 통계 0 / 1 일 때 이 값이 float16 encode_obs token 을 decoder 로 그린 값과 같음을 본다.
- z1 은 두 행 모두 PT-C 의 표준화 공간 (pour 통계) 에서 낸다. z1/copy 는 (실제 k−1 − 실제 k)² 이다.
- 출력: `<PO_RUNS>/pour/eval/<label>.npz`.
  - label 은 PTC_pour_s<S>_e26..30, DINOWM_pour 다.
  - key: episodes/<g>, w0/<g>, px/<band|full>/<real|encdec|roll|one>/<g> (n, 60; roll 과 one 은 step 0–3 이 NaN), px/<band|full>/vdecode/<g> (PTC 만), z1/<g>, z1/copy/<g>, meta.

## V-repro (16.5, 19)

- 기준을 10월 M3 의 법으로 따로 낸다: 실제 frame 0 에서 모든 action 으로 rollout 한다 (frame 0–59). episode 마다 model step 50–59 (raw ≥ 250) 의 상자 띠 pixel 을 평균하고, group 마다 평균한다.
- 이것을 `results/pour_water/h1f5_ep6.json` (PO_POUR_OCT) 의 m3_fill model_px 와 견준다. ind, low, high 모두 상대 차가 0.02 안이면 통과다. gt 와 recon 은 기록만 한다.
- 넘지 못하면 runner 가 STOP_vrepro 로 멈춘다.

## 실행 (PT-C pour 학습 host, 같은 card)

```
tmux new -d -s po-pour-eval 'cd <root>/thread0-clothsize && source repro/env.sh && PO_ROOT=.. PO_POUR_STORE=.. PO_POUR_DATA=.. PO_POUR_BASE=.. PO_RUNS=.. \
  PO_TRAIN_RUNS=.. PO_PY=.. FT_REPO_CLOTH=.. LP_ROOT=.. TORCH_HOME=.. CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ptc_other/run_po_pour_eval.sh 0 2>&1 | tee -a <log>'
```

- DINO-WM env 를 source 한 뒤 돌린다 (plan.py 와 eval_pour_water.py 가 import 할 때 필요하다). eval_pour_water.py 는 cv2, decord, skimage 와 repo 의 LPIPS module 을 import 한다.
- PO_IN 에 이 머신의 `results/pour_water/h1f5_ep6.json` 을 둔다. 기준 run 의 `checkpoints/model_6.pth` 도 host 에 있어야 한다.
- V-repro 와 DINO-WM 행은 PT-C run 이 필요 없다. 학습이 도는 동안 다른 card 에서 먼저 돌려도 된다. 다만 18절의 규칙대로 두 행은 같은 card 종류에서 평가한다.
- 끝 표시는 `<PO_RUNS>/pour/POUR_EVAL_DONE` 이다. 멈춤은 STOP_vrepro, STOP_train, STOP_code 다.
- 발산한 seed (run_status 의 "diverged" 가 비어 있지 않음) 는 평가하지 않고 `POUR_EVAL_DIVERGED_s<S>` 를 쓴다. 첫 run 이 멈췄다가 다시 학습한 seed 는 평가한다. (`run_po_sand_eval.sh` 는 `grep diverged` 로 보았는데, 이 key 는 빈 목록일 때도 있어서 다시 학습한 seed 도 발산으로 읽는다. 여기서는 json 으로 읽는다.)

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -I results/ptc_other/tests/test_po_pour_eval.py
```
