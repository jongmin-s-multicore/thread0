# K6 code: 고정 DINOv2 (DINO-WM 의 encoder) 위의 LeHami predictor (Coder, 2026-11-29)

사양은 `notes/lehami.md` 의 '## K6' 절이다. 처음 판은 8451b6bee577af4e 다. H-K6b 의 덧붙임 (00:12:22Z) 이 들어간 판은 2489b408 이고, 재현의 덧붙임 (00:27:33Z) 까지 들어간 지금 판은 469110b7eee78854 다. 점검 기준은 `results/lab/shared/engineer/20261126_lehami_phyworld.md` 의 K6 고침 절 (file 3ff09a20 판) 이다. 요청은 Lab: LeHami 가 전한 사용자의 말이다 ("공 실험에서 DINO-WM에 lehami predictor도 붙여봐야 하는거 아니야?"). K6 의 값은 아직 없다. 시험은 만든 data 와, 몇 step 만 학습한 model 로만 했다.

## 입력 file 확인

`data_ssd/lewm_phyworld/dinov2_train.npz` 와 `dinov2_eval.npz` 에 `cls` 와 `patchmean` 이 둘 다 있다.
- 학습 file 은 key 마다 float16 (30000, 32, 384) 이다 (737,280,128 byte).
- 평가 file 은 key 마다 float16 (1056, 32, 384) 이다.
- video 순서는 `parabola_{train,eval}.h5` 와 같다 (frozen_dinov2.py 의 extract).

## file

| file | 하는 일 |
|---|---|
| `k6_common.py` | feature 읽기, 표준화 (frozen_dinov2.py 와 같음), model (projector 384 → 2048 → 96, A/B predictor, encoder 없음), clip 위치 |
| `train_k6.py` | 학습. run folder 는 `train_runs/lehami_phyworld/k6_<cls\|mean>_arm<A\|B>_s<seed>` |
| `eval_k6.py` | 평가. `eval_lehami.py` 의 main 을 복사하고 encoder 자리만 저장 feature 로 바꿨다. 출력 key 는 같다 |
| `k6_k0.py` | 실제 frame readout (K0 의 꼴): q 와 입력 feature. `--input-only` 는 학습 전에 입력 feature 만 읽는다 |
| `k6_report.py` | 표, gate, class, arm 결과, H-K6a, H-K6b, DINO-WM 행, frozen DINOv2 + LeWM 행, K0 서술 |
| `chain_k6.sh` | input, arm, seed 하나: 입력 readout → bench → 학습 → 평가 둘 → K0 |
| `test_k6.py` | 시험 40 개. 모두 ok |

고치지 않고 불러 쓰는 file:
- `lh_common.py` (lehami_loss, split_clips, StepBatchSampler, lr_at, make_predictor, build_sigreg)
- `eval_lehami.py` (onestep_lh, rollout_lh, real_momentum, cross_fit_p), `eval_phyworld.py`, `readout_cf.py`
- `k0_readout.py`, `k0_table.py`, `k2_report.py`, `report_lehami.py`, `make_report.py`

## 계획을 code 로 옮기며 정한 것

LeHami 에게도 알렸다. 다르게 하려면 학습 전에 말해 주면 고친다.

1. **K5 와 같은 것.**
   - loss: `lh_common.lehami_loss` 를 그대로 부른다 (Eq. 5, 8 step, SIGReg 0.25 는 q 에만).
   - 학습 설정: zero action, AdamW lr 5e-5 와 wd 1e-3, warmup 611 step 뒤 cosine, 61,170 step, batch 32 × clip 14, grad clip 1.0, bf16 autocast.
   - 기록과 checkpoint: 200 step 마다 log, 5,000 step 마다 검증 (검증 clip 앞 50 batch), checkpoint 는 30,000 과 61,170.
   - clip 의 고름: clip 목록, `split_clips(seed)` 와 `StepBatchSampler(seed)` 가 K5 와 같다. 그래서 같은 seed 면 step 마다 같은 clip 을 쓴다.
   - clip i 는 video i // 19 의 frame i % 19 부터 14 장이다. 학습을 시작할 때 dataset 의 clip 목록과 이것이 같은지 확인한다 (frame 은 읽지 않는다).
2. **encoder 자리.** 저장 feature 를 표준화한 것을 `lehami_loss` 의 frame 자리에 넣고, encode 는 그대로 넘긴다 (identity). 그래서 q = projector(feature) 다.
   - feature 는 학습 동안 GPU 에 둔다 (1.5 GB, float32).
   - 표준화는 frozen_dinov2.py 와 같다: 학습 feature 의 모든 frame 에서 차원마다 평균과 모표준편차. run folder 의 `stats.npz` 에 적는다.
3. **처음 가중치.** `lh_common.build_model` 과 같은 규칙으로 만든다 (Engineer 의 기준). seed 를 정하고 ViT-tiny 를 같은 자리에서 만들었다가 버린 뒤 (난수를 같은 차례로 쓰려는 것), projector (입력 384), action encoder, predictor 순서로 만든다.
   - 그래서 같은 seed 면 arm A 와 B, cls 와 patchmean 이 같은 처음 projector 를 받는다. config.json 의 `projector_init_sha256` 이 같다 (seed 0: 2bb458e1…, seed 1: 5ef3adef…).
   - action encoder 와 predictor 는 같은 seed 의 K5 와 다르다. projector 입력이 384 라서 난수를 더 쓰기 때문이다.
4. **평가.** `eval_lehami.py` 와 같다: one step 은 실제 frame t−4..t−1 에서, rollout 은 실제 frame 0–3 의 anchor 에서. probe, cross-fit, p probe 도 같고, 실제 q 만 저장 feature 에서 낸다. checkpoint 둘 (30,000, 61,170) 을 평가하고 판정은 61,170 이다.
5. **K0 readout.** feature 둘을 K0 의 길 그대로 읽는다: "proj" (q, 96) 와 "input" (projector 가 읽는 표준화한 feature, 384). `--input-only` 는 checkpoint 없이 입력 feature 만 읽는다 (계획의 "먼저 볼 것"). chain 이 입력마다 한 번 돌린다.
6. **비교 행.**
   - DINO-WM 행은 `report_lehami.py` 의 행 그대로다 (rollout 이 frame 2 에서 시작하므로 k = 10 은 frame 12).
   - frozen DINOv2 CLS + LeWM predictor 의 세 run (`results/lewm_phyworld/frozen_dinov2/eval/eval_s{0,1,2}.npz`) 은 context 1–3 으로 다시 평가한 file 이 없다. 그래서 `report_lehami.py` 가 저장 file 만 있는 LeWM 행을 만드는 식으로 만든다: one step 은 frame 4–12, rollout 은 저장된 것 (frame 0–2 에서 시작, k = 10 은 frame 12). 표의 이름에 그렇게 적힌다.
7. **재현 (K5 의 규칙 2).** `k0_table.compare_one` 으로 K0 가 다시 읽은 q 를 K6 자신의 평가 file 과 견준다 (GPU 종류, 배열, 실제 frame 값 넷과 held-out R2). 지금 판의 덧붙임에 따라 가설에 쓴다.
   - step 61,170 의 재현이 "pass" 가 아닌 run-seed 는 H-K6a 와 H-K6b 에서 gate 를 넘은 것으로도, 넘지 못한 것으로도 세지 않는다. 그 조건을 채우지 못한 것으로 센다.
   - H-K6a 는 arm 마다 본다 (LeHami 의 읽기, Analyst 의 봉인 읽기 `k6_analyst_read.py` 25258689 와 같음).
     - 세지 않는 seed 가 있는 arm 은 '두 seed 모두 넘음' 을 채울 수 없다.
     - 세는 seed 가운데 gate 를 넘지 못한 것이 있으면 그 arm 은 '넘지 못함' 이다.
     - 세지 않는 seed 의 다른 seed 가 넘었으면, 그 arm 은 어느 쪽에도 들지 않는다.
     - 반박은 네 arm 모두 '넘지 못함' 일 때 채운다.
   - 세지 않은 run 은 report 에 그 까닭과 함께 적힌다.
8. **판정.**
   - gate, class, arm 판정은 LH-P 의 함수 그대로다 (`report_lehami.gate`, `classify`, `k2_report.arm_result`).
   - H-K6b 는 gate 를 두 seed 모두 넘은 B arm 에서만 읽는다 (덧붙임). 한 seed 만 넘은 B arm 은 세지 않고, 그 seed 의 class 를 값으로 적는다.
9. **출력.** report 는 값을 화면에 내지 않고 md 와 json 에만 쓴다.

## Engineer 의 기준에 맞춘 것

- **학습 시작 확인.** 하나라도 실패하면 학습 전에 멈춘다. 결과는 config.json 의 `start_checks` 에 남는다.
  - dataset 의 clip 목록이 (i // 19, i % 19) 다.
  - 처음 3 batch 의 feature 가 그 clip 의 (video, frame) 을 npz 에서 바로 꺼내 표준화한 것과 bit 까지 같다.
  - cls 의 통계가 `results/lewm_phyworld/frozen_dinov2/run_s0/stats.npz` 와 bit 까지 같다. patchmean 은 자기 통계를 쓴다. 둘 다 학습 feature 에서만, float64 로 모아 ddof 0 으로 낸다.
- **recipe.** config.json 의 `recipe_vs_k5` 에 같은 arm 과 seed 의 K5 config 와 다른 칸을 적는다. `--config-only` 는 시작 확인과 config 만 쓰고 멈춘다.
  - 실제 default 로 CLS-A0, mean-B0, CLS-B1 을 돌려 보았다 (scratch, 지움). 시작 확인은 모두 지났다.
  - 다른 칸은 encoder 자리 (enc_dim, features, input, k6, init_encoder, freeze_encoder, parameters, projector_init_sha256) 와 기록 칸 (code_sha256, device, host, h5 의 경로, started_utc, start_checks, workers, gpu_normalize, max_clips, smoke_img_size) 뿐이다. h5 와 host 가 다른 것은 K5 B0 가 다른 host 에서 학습했기 때문이다.
  - steps, batch, lr, wd, sched, precision, sigreg, momentum, ham_flow, clip 수, split, checkpoint 는 같다.
- **평가 meta 에 host.** GPU 와 host 가 config 와 평가 json 에 남는다.
- **report 의 비교 행.**
  - DINO-WM 행은 `report_lehami.py` 와 같은 호출, 같은 file 이다. 시험에서 json 의 값이 같다.
  - LH-P report (`report_step61170_s01`) 에는 frozen DINOv2 + LeWM 행이 없다. 그래서 그 행은 LH-P report 가 저장 file 만 있는 LeWM 행을 만드는 규칙으로 만든다.
  - 기존 file 은 하나도 고치지 않았다.
- **300 step smoke** (CPU, 실제 feature, mean-B0, scratch, 지움): 끝까지 돌았다. 모든 loss 항이 유한했고, log 의 학습률이 `lr_at` 과 같았다. checkpoint 둘을 썼다.

## 시험 (`test_k6.py`, 40/40 ok)

- 만든 data 로 본 것:
  - 표준화.
  - clip 위치와 dataset 의 clip 목록 (실제 목록에서 570,000 clip, 30,000 video).
  - model 꼴. 같은 seed 면 같은 처음 가중치.
  - `lehami_loss` 의 z = projector(feature).
  - 학습 몇 step: file, stats, batch, 덮어쓰기 막음.
  - H-K6a 와 H-K6b 의 규칙 9 경우.
- 실제 저장 feature 로 본 것 (학습하지 않은 것과 같은 model, fit 20 video, eval 8 video, 임시 folder, 지움):
  - `eval_k6.py` 의 key 와 실제 q.
  - `k6_k0.py` 의 q·input 과 `--input-only`.
  - `k6_report.py` 의 표 꼴.
  - 이 값들은 결과가 아니다.

## 시간 어림

- CPU (thread 8) 에서 20 step bench 가 약 14 step/s 였다. 61,170 step 이면 run 당 약 1.2 시간이다. ViT 가 없어서 CPU 로도 돌릴 수 있다.
- GPU 에서는 더 빠를 것이다. chain 의 bench 가 잰다.
- 평가와 K0 는 GPU 에서 checkpoint 마다 몇 분이다 (probe 학습).
- 여덟 run 이 모두 2 시간 안일 것으로 본다. chain 은 bench 의 어림이 2 시간을 넘으면 멈춘다 (`LH_MAX_HOURS`).

## 명령

input, arm, seed 마다 (8 번), GPU 하나에서:

```bash
tmux new -d -s k6-clsA0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/lehami_phyworld/chain_k6.sh cls A 0 2>&1 | tee -a $DINO_WORK/runs/lehami_phyworld/chain_k6_cls_A0.log'
```

input 은 `cls` 와 `patchmean`, arm 은 `A` 와 `B`, seed 는 `0` 과 `1` 이다. 다 끝난 뒤 report (CPU):

```bash
CUDA_VISIBLE_DEVICES= $DINO_WORK/le-wm/.venv/bin/python -I $DINO_WORK/results/lehami_phyworld/k6_report.py --out $DINO_WORK/results/lehami_phyworld/k6_report
```
