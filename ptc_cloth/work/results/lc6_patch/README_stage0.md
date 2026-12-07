# LC6-patch Stage 0 code: 도구와 참고 행 (Coder, 2026-11-30)

설계는 `results/lab/design/20261130_lc6_patch/design.md` (35f4c63fdf82998b) 이고, Engineer 의 기준은 `results/lab/shared/engineer/20261130_lc6_patch.md` 의 S1–S7 과 덧붙임 둘이다. Stage 0 은 arm 을 학습하지 않는다. 이 file 은 값이 나오기 전에 썼다. Stage 1 이후 (bench, PV, PT-C, PT-A·B, report) 의 code 는 따로 쓴다.

## 순서 (`run_stage0.sh`, GPU 한 장, dino_wm env, cwd thread0-clothsize)

1. token cache: 고정 token 실험의 `results/lab/fixed_token/train_cloth.py cache` 를 고치지 않고 부른다.
   - 그 실험의 cache 는 이 host 에 없어서 새로 만든다.
   - all9-lr 학습 목록 3,781 episode 의 모든 raw frame (65) 이고, `data_ssd/lc6_patch/cache/train_tokens.npy` 에 float16 으로 약 37 GB 를 쓴다.
   - 경로는 DINO-WM dataset 의 transform, Resize 196, config 의 DINOv2 다.
2. 표준화 통계 (`lc6p_stats.py stats`, CPU): cache 의 token 에서 차원마다 평균과 표준편차 (모집단, ddof 0) 를 낸다.
   - float16 값을 float64 로 더한다 (chunk 마다 합과 제곱합을 float64 로 냄).
   - 평균 token 의 통계도 같은 file 에 넣는다 (`data_ssd/lc6_patch/token_stats.npz`, 옆에 json 기록).
   - 평균 token 의 정의는 학습과 평가에 하나다: float16 token 을 float32 로 바꿔 196 자리에 대해 평균 (`lc6p_common.mean_token`, torch).
3. V-cache (`lc6p_stats.py vcache`, GPU): Engineer 의 표본이다. 아홉 크기마다 학습 목록에서 그 크기의 첫 episode 와 가운데 episode, raw frame 65 장으로 모두 1,170 frame 이다.
   - 평가의 길로 다시 encode 해 cache 와 견준다. 다른 칸 수와 최대 차, 표본 목록, 장치를 적는다.
4. 평가 set 의 token (`lc6p_evaltok.py`, GPU): `lc_common.SETS` 의 열일곱 set 이다. counts.npz 의 episode (LC 의 앞 100 개) 를 같은 차례로, raw frame 65 장 모두 cache 와 같은 길로 낸다 (`data_ssd/lc6_patch/evaltok`, 약 17 GB).
5. decoder 쌍 (`lc6p_decoder.py`, GPU, 40,000 step 씩).
6. V-read-D (`lc6p_vread.py`).
7. DINO-WM all9-lr 의 c = 4 평가 (`lc6p_dino_eval.py`).
8. Stage 0 report (`lc6p_stage0.py`, CPU).

## decoder 쌍 (설계 5.2, S3)

- 구조: DINO-WM 의 `conf/decoder/vqvae.yaml` 이다 (`models.vqvae.VQVAE`, channel 384, n_embed 2048, n_res_block 4, n_res_channel 128, quantize 없음).
  - train.py 처럼 `hydra.utils.instantiate(cfg.decoder, emb_dim=384)` 로 만든다. 처음부터 학습하고, `torch.manual_seed(0)` 다.
- loss 와 optimiser: [-1, 1] frame 에 대한 MSE (VWorldModel.decoder_criterion, quantize 가 없어 VQ 항은 0) 다.
  - Adam, lr 3e-4 고정 (train.py 의 decoder optimiser, scheduler 없음), fp32, 40,000 step, batch 64.
- 입력은 실제 frame 의 patch token 이다 (float16 → float32). 표준화하지 않는다. DINO-WM 의 decoder 가 encoder 의 token 을 그대로 읽기 때문이다.
  - PT 행의 예측 token 은 표준화한 q 를 통계로 되돌린 뒤 그린다 (Stage 1 이후).
- target: 같은 그림의 uint8 frame 이다. 범위 안은 all9_train.h5, 범위 밖은 eval_sets.h5 이고, 값은 u8 ÷ 127.5 − 1 이다.
  - 이 frame 은 dataset transform 의 [-1, 1] 값을 uint8 로 반올림한 것이다 (LC 의 frame, LC6 에서 bit 로 확인).
  - all9_train.h5 의 episode 는 all9_train.json 의 (split, 이름) 으로 찾는다. cache 의 목록 차례 (split file 의 dict 차례) 와 h5 의 차례 (extra_split 차례) 가 다를 수 있어서다.
- 학습 frame:
  - 범위 안은 학습 목록의 모든 episode, raw frame 65 장 모두다 (설계 5.2 의 "all9 학습 목록의 raw frame").
  - 범위 밖은 `lc_common.OOR_FIT` 일곱 set 이다 (0.10, 0.15, 0.20 배, 3.5 배와 4.2 배의 K set, 그 2.48 배 짝 둘). D_p 는 번호가 n mod 2 = 1 − p 인 episode 의 raw frame 65 장을 쓴다.
  - 짝 set 은 크기 a248 에 넣는다. test set (`nine/<size>`, `bn1/a026`) 은 넣지 않는다.
  - 배운 episode 목록은 `train_frames.json` 에 남긴다 (V-leak).
- batch: 크기 열넷 (범위 안 아홉, a010, a015, a020, a350, a420) 에서 크기를 고르게 뽑고, 그 크기의 frame 가운데 하나를 고르게 뽑는다. 64 번 따로 뽑는다 (numpy default_rng([0, p])).

## V-read-D (설계 5.3, S4)

- set 마다, decoder 마다 실제 token (평가 set 의 token, model frame raw 5k) 을 그린다. 그림은 `cloth_size_eval.to_u8` 로 uint8 로 바꾸고 `cloth_size_eval2.objects` (크기 시험의 측정, 그대로) 로 천 pixel 을 센다.
- decoder 가 그리는 episode:
  - 배운 적이 없는 set (test set 아홉과 bn1/a026) 은 두 decoder 모두 100 episode 를 그린다.
  - OOR_FIT set 은 그 decoder 가 배우지 않은 episode (n mod 2 = p) 만 그린다.
- P_EncDec = Σ (step 4–12) 그린 수 ÷ 센 수다. D_0, D_1, 그리고 짝 (episode n 을 D_(n mod 2) 로) 마다 낸다. 띠는 0.90–1.10 (경계 포함) 이다.
- G1 과 report 의 읽기는 짝의 값을 쓴다.
- 멈춤 규칙 (설계 8): 범위 안 아홉 set 가운데 하나라도 D_0, D_1, 짝 가운데 하나가 띠 밖이면 arm 을 학습하지 않고 값을 Lab 에 알린다.

## DINO-WM all9-lr 의 c = 4 평가 (S5)

- checkpoint: LC 의 `dino_all9lr.npz` meta 의 열 개 (seed 1, 2, epoch 26–30) 이고, sha256 이 그 meta 와 같은지 본다.
- frame 과 action 은 `cloth_size_tokmean_eval.py` 와 같다. rollout 은 실제 frame 3 하나에서 step 3–11 의 action 으로 step 4–12 를 낸다 (`lcfs_dino_eval.rollout_c4`). one step 은 `cloth_size_eval.ahead` (n = 1) 의 k = 4–12 다.
- 그리기:
  - 자기 decoder 는 recon (실제 token), rollout, one step 을 그린다.
  - 함께 쓰는 decoder D_(n mod 2) 는 rollout 과 one step 을 그린다. 실제 token 의 recon 은 V-read-D 의 짝 값이다.
- E1 의 부분은 크기 시험의 정의다: z1 = (one step − z_real)² 의 token 과 차원 평균 (k = 4–12), copy = (z_real(k−1) − z_real(k))² (k = 1–12).
- 확인:
  - z_real 의 token 평균이 LC 의 dino_all9lr.npz z_real 과 같은지 본다 (같은 card 종류면 0, 아니면 최대 차를 적음). LC 의 file 은 RTX 3090 Ti 에서 만들었다.
  - encode_obs 의 token 과 평가 token (`lc6p_evaltok`) 의 최대 차도 본다.
- 영상용으로 nine/ind, ln1/a010, pr420/a420 의 row 0, 50 rollout token 을 따로 저장한다.

## Stage 0 report (S6, S7)

- step 4–12 는 LC-fs 의 `lcfs_report.py` (Engineer 통과, 고치지 않음) 를 import 해 그것이 싣는 `n3_stats`, `lc_analyze` 복사본을 쓴다. d 도 step 4–12 의 Real 합이다 (설계 13 의 5).
- 읽기 둘: shared 는 짝 decoder 의 recon, rollout, one step 이고, own 은 자기 decoder 의 것이다. px/real, z1 은 같다.
- V-ref: shared 읽기의 `lc_analyze.in_range_gate` (G1 = P_EncDec, G2 e, G3 E1) 가 열 개 모두 통과해야 한다.
  - G1 이나 G2 가 실패하면 H-gate, H-form, H-out 은 가를 수 없음이다. G3 이 실패하면 H-token 도 가를 수 없음이다.
- V-bridge-D: 0.10 배 u_edge 와 4.2 배 u_rel 의 arm 값이 두 읽기에서 0.10 안이고 class 가 같아야 한다. 실패해도 멈추지 않고 문장을 붙인다.
- 멈춤: 범위 안 V-read-D 실패 또는 V-ref 실패다.

## 시험 (`tests/test_stage0.py`, 7/7, run_test_clean.py 로)

- Batches: 크기 셋 (frame 10, 1000, 1 개) 이 각각 약 1/3 씩 뽑힌다. 같은 seed 면 같은 계획이다.
- Frames (가짜 index): 학습 episode 를 모두 쓰고, 범위 밖은 1 − p 홀짝만 쓴다. test set 은 없고, 짝 set 은 a248 이며, 크기는 열넷이다.
- stats: float64 직접 계산과 1e-12 상대 안에서 같다 (평균 token 은 정의된 torch 식으로 냄).
- report (가짜 px):
  - rollout = real 이면 V-ref 와 V-bridge-D 가 통과한다.
  - 범위 안 set 의 읽기가 0.8 이면 V-read-D 실패와 멈춤이 나온다.
  - rollout 이 1.3 배면 G2 실패와 멈춤이 나온다.
  - 덮어쓰지 않는다.

## CPU smoke (2026-11-30)

`run_stage0.sh` 전체를 CPU 에서 작게 돌렸다. cache 는 split 마다 1 episode, 평가 set 은 set 마다 2 episode, decoder 는 2 step, all9-lr 은 checkpoint 하나다. 끝까지 돌았다.
- V-cache 표본 1,170 frame 이 bit 같았다 (둘 다 CPU).
- checkpoint sha256 이 LC 의 meta 와 같았다.
- encode_obs 의 token 이 평가 token 과 같았다 (최대 차 0).
- z_real 의 token 평균은 LC 의 file (RTX 3090 Ti) 과 최대 3.5e-5 달랐다 (CPU 와 GPU 의 차).
- report 는 checkpoint 하나와 2 step decoder 라 멈춤을 냈다 (smoke 라 값의 뜻은 없음).
- smoke 의 출력은 지웠다.
