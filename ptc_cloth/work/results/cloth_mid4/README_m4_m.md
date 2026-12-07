# cloth mid4 후속, Part 2: 행 M (DINO-WM 의 predictor 를 PT-C 의 방식으로 학습) (Coder, 2026-12-07)

설계 `results/lab/design/20261207_cloth_mid4_followup/design.md` 의 5.1, 8, 13.2, 13.3절과 Lab 의 부탁 (2026-12-07) 에 따라 만들었다. 이 file 은 M 의 값이 나오기 전에 썼다.

통과한 file 은 고치지 않는다: `m4_train.py`, lc6_patch 의 `lc6p_train.py`, `lc6p_models.py`, lehami_phyworld 의 `lh_common.py`, thread0-clothsize 의 `models/vit.py`, `models/proprio.py`.

| file | 하는 일 |
|---|---|
| `m4_mmodel.py` | M 의 module (`MModel`), 학습 loss (`m_loss`), 평가의 한 batch (`run_batch`) |
| `m4_mtrain.py` | `train`, `bench`, `info`, `vway` (V-way-M, V-order), `vform` (V-form-M), `vloss` (V-loss-M) |
| `run_m4_m_seed.sh` | Hardware 가 실행하는 차례: `checks` 한 번, 그 뒤 seed 마다 bench 와 학습 |
| `tests/test_m4_m.py` | 시험 |

## M 의 꼴 (5.1)

- DINO-WM mid4 (B) 의 꼴과 같다: `VWorldModel`, concat_dim 1, num_hist 1.
- 만드는 차례는 train.py 와 같고, `torch.manual_seed(seed)` 뒤에 만든다:
  1. proprio encoder: `ProprioceptiveEmbedding` (in 1 → 10);
  2. action encoder: `ProprioceptiveEmbedding` (in 30 → 10);
  3. predictor: `ViTPredictor` (자리 196, frame 1, 폭 404, depth 6, head 16, mlp 2048, dim_head 64, pool mean, dropout 0, emb_dropout 0).
- frame 이 하나라 block-causal mask 는 모두 1 이다. vit.py 는 이 mask 를 만들 때 'cuda' 에 둔다. 여기서는 같은 값의 buffer 로 바꾼다 (lc6p_models.make_core 의 법).
- 한 step 의 꼴:
  - 입력은 [visual 384, proprio 10, action embedding 10] 이고, predictor 가 다음 frame 의 visual 과 proprio 칸을 낸다.
  - 실제 frame 에서 시작하는 step 의 proprio 는 proprio_encoder(0) 이다.
  - 뒤의 step 은 예측한 proprio 칸을 이어 쓰고 action 칸만 새로 넣는다 (VWorldModel._rollout).
- 입력과 출력은 PT-C-mid4 의 통계로 표준화한 token 이다.
- parameter 수는 19,964,562 이다: predictor 19,964,232, action encoder 310, proprio encoder 20. B 의 세 부분과 같다.

## B 가 학습 때 받은 proprio (설계자의 물음)

- 0 이다. `datasets/acwm_phys_dset.py` 의 `ACWMPhysDataset.get_frames` 는 proprio 로 `torch.zeros(len(frames), 1)` 을 준다 (proprio_dim 1).
- 평가 (lc6p_dino_eval, cloth_size_eval.ahead) 도 같은 0 을 준다.
- 그래서 한계 7 ("B 는 dataset 의 proprio 를 받았다") 의 몫은 없다. M 도 0 을 받는다.

## 학습 (5.1)

- `m4_train.swap` 으로 mid4 입력을 고른 뒤 이름 둘만 M 쪽으로 돌리고, 통과한 `lc6p_train.main` 을 그대로 부른다.
  - `lc6p_models.build`: arm M 이면 MModel, 다른 arm 은 통과한 함수 그대로.
  - `lh_common.lehami_loss`: MModel 이면 m_loss, 다른 model 은 통과한 함수 그대로.
- 그래서 C 와 같은 것: clip 목록과 split, sampler 와 seed (V-order), clip 13, batch 8, 61,170 step, AdamW lr 5e-5, wd 1e-3, warm-up 611 뒤 cosine, gradient norm 1, fp32, checkpoint step, log, non-finite 에서 멈춤.
- 명령은 C 와 같고 arm 만 M 이다: `train --kind PT --arm M --seed S --batch 8 --clip 13 --out train_runs/cloth_mid4/M_s<S>`.
- loss:
  - 실제 frame 3 에서 시작해 자기 출력으로 frame 4–10 (7 step) 을 낸다.
  - 각 step 의 visual 예측과 표준화한 실제 frame 의 `F.mse_loss` 를 7 개 평균한다.
  - proprio 칸과 momentum 항은 loss 에 없다.
  - log 의 mom_loss, sigreg_loss, std_p 는 0 이다.
- 학습 전에 `<run>/mid4_inputs.json` (m4_train 과 같은 기록) 과 `<run>/m_inputs.json` 을 쓴다. m_inputs.json 에는 code sha, parameter 수, 첫 세 batch 의 clip 번호가 있다.

## 확인

| 확인 | 명령 | 통과 |
|---|---|---|
| V-form-M (13.3) | `vform` (RTX 3090 Ti) | B (mid4 s1 epoch 15) 의 weight 를 넣고 표준화를 뺀 M 의 one step 과 B 의 길 (`cloth_size_eval.ahead`) 의 상대 차가 1e-5 안이고 parameter 수가 같다. nine/ind row 0–7, nine/a248 row 0–3, step 4 와 8 |
| V-loss-M | `vloss` (CPU) | m_loss 의 frame 4 항이 실제 frame 3 에서 낸 teacher forcing 과 bit 같고, frame 5 는 자기 출력에서 낸 값과 같다 |
| V-way-M, V-order | `vway` | config 가 같은 seed 의 C 와 arm, parameters, shared_tensors_sha256, started_utc, device, host 말고 같다. mid4_inputs.json 은 utc 말고 같다. 첫 세 batch 가 같다 |

## 출력 이름

| 것 | 자리 |
|---|---|
| 확인 | `runs/cloth_mid4/mtrain_checks/` (info.json, v_loss.json, v_form.json, CHECKS_DONE) |
| 학습 run | `train_runs/cloth_mid4/M_s<S>` |
| bench, V-way-M | `runs/cloth_mid4/mtrain_s<S>/bench.json`, `v_way.json` |
| 발산 기록 | `runs/cloth_mid4/mtrain_s<S>/status.json` (`{"diverged": ["M_s<S>"]}`), `MTRAIN_DIVERGED` |
| 끝 표시 | `runs/cloth_mid4/mtrain_s<S>/MTRAIN_DONE`, `MTRAIN_FAILED` |

## 실행

```
tmux new -d -s m4-m-checks 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed.sh checks 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_checks.log'
tmux new -d -s m4-m-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed.sh 0 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_s0/train.log'
```

- `checks` 는 GPU 0 (RTX 3090 Ti) 에서만 돈다. 다른 card 면 시작하지 않는다.
- seed 의 학습은 다음 셋이 있어야 시작한다: CHECKS_DONE, stage 1 의 입력, 같은 seed 의 C run 의 config.json (V-way-M 의 기준).
- card 는 같은 seed 의 C 와 같은 종류로 Hardware 가 고른다 (7.2). log 에 두 card 를 적는다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_m.py
```

1. 통과한 file 이 바뀌지 않았다. bash -n. sums.
2. V-form-M 을 CPU 에서 ind 와 a248 의 row 0 으로 돌린다. 통과하고 parameter 수가 같다.
3. V-loss-M 이 통과한다.
4. 한 process 에서 C 와 M 을 3 step 씩 학습한다 (CPU, clip 16 개, batch 2, 같은 seed).
   - sampler 가 둘에게 같은 첫 batch 를 준다.
   - 두 config 로 V-way-M 이 통과한다.
   - M 의 checkpoint 가 MModel 에 strict 로 들어간다.
   - lr 을 바꾼 config 는 V-way-M 을 넘지 못한다.
5. run_batch 는 lc6p_eval 이 부르는 꼴이다. 그 rollout 이 손으로 step 을 이어 간 값과 같고, one step 은 실제 frame k − 1 에서 낸 값과 같다.
6. 가짜 interpreter 로 run script 를 돌린다.
   - checks: RTX 3090 Ti 가 아니면 거절, 맞으면 끝난다.
   - C 의 config 가 없는 seed 는 거절한다.
   - seed 0: 이름이 맞고 MTRAIN_DONE 이 생긴다.
   - 두 번의 non-finite: status.json 의 diverged 가 M_s1 이다.
   - V-way-M 을 넘지 못하면 학습을 멈춘다.
   - checks 전의 학습은 거절한다.
