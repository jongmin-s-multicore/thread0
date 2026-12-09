# LDR on frozen DINOv2: D2, D2-TF, D2-raw (PhyWorld) (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 3.1, 3.3, 3.5, 9, 13.4, 15절이다. 공개 LDR code 를 싣지도 부르지도 않고, 설계의 식에서 새로 썼다 (12.3). PW-patch 의 통과 file 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `ldr_d2.py` | D2 의 model, 손실, 단위 (units), 확인 (V-init-D2, V-fd, V-tf, V-recipe-D2), PT-C 의 trainer 로 학습, bench |
| `run_ldr_pw.sh` | host2 의 사슬 (PT-C seed 2, 3 다음) |
| `tests/test_ldr_d2.py` | 시험 |

## PT-C 의 trainer 를 그대로 씀

`pw_train.py` 를 고치지 않고, 부르기 전에 세 이름을 view 로 바꾼다 (pm_f2 가 lc6p_train 에 한 것과 같은 꼴):
- `pw_train.M`: pw_models 에 D2, D2TF, D2raw 를 만드는 build 를 더한다.
- `pw_train.C`: lh_common 의 `lehami_loss` 를 `d2_loss` 로 바꾼다 (학습 step 과 validation 이 모두 부름).
- `pw_train.P`: config.json 에 행의 칸 (`row`, `ldr`) 을 더한다.

그래서 data, split (`split_clips(570,000, seed)`), batch 차례 (`StepBatchSampler(seed)`), 표준화 (host4 의 token_stats), AdamW lr 5e-5 wd 1e-3, warmup 뒤 cosine, clip 1.0, fp32, 61,170 step, checkpoint 다섯이 PT-C 와 같다 (tier 2: batch 4, clip 14).

## model 과 step (3.1, 15)

- 차례: `torch.manual_seed(seed)` → action embedding → core (`lc6p_models.make_core(196)`) → f 의 입력 Linear(778, 394) (PT-C 의 첫 Linear 와 같은 뽑기) → f 의 출력 Linear(394, 384) (0, 처음 f = 0) → log_κ.
- f_i = out(core(inp([s_i, v_i, e(u)]))) (token 마다). log_κ 는 0 차원 parameter (15.5) 다.
- 상태: 조건 frame t−3, t−2, t−1 에서 s = q_{t−1}, v = q_{t−1} − q_{t−2}, a0_raw = q_{t−1} − 2q_{t−2} + q_{t−3}, a0 = a0_raw² / (a0_raw² + κ²) · a0_raw (성분마다, rollout 내내 고정).
- 한 step: v ← v + a0 + 폭 · tanh(f(s, v)), s ← s + v.
- 폭과 κ_0: D2 와 D2-TF 는 A 와 0.3A (units, 15.2), D2-raw 는 0.5 와 0.15 (15.3).
- 손실 (clip 14, frame 4–11):
  - D2, D2-raw: frame 1, 2, 3 에서 자기 출력 8 step, frame 4–11 의 token MSE 평균.
  - D2-TF: frame f = 4–11 마다 실제 frame f−3, f−2, f−1 로 상태를 다시 놓고 한 step, frame f 의 token MSE 평균.
  - p 의 항은 없다. 돌려주는 dict 는 lh_common 의 LOG_KEYS 를 가진다 (loss = pred_loss = pos_loss, mom_loss 와 sigreg_loss 0, std_q 와 std_p 는 s 와 v 의 표준편차).

## units (15.2)

- 학습 clip 가운데 2,000 개를 고른다: `split_clips(len, seed)` 의 학습 쪽에서 `default_rng(0)` 으로.
- 표준화 token 의 \|q_t − 2q_{t−1} + q_{t−2}\| 를 모든 성분, token, t 에 걸쳐 모은다.
- A 는 99 번째 분위수다 (log histogram 400,000 칸, 1e-7 – 1e3, 칸의 위 끝). κ_0 = 0.3A 다.
- 0.5 와 0.15 를 넘는 비율, 목록 sha 를 함께 적어 `runs/ldr/d2_units.json` 에 쓴다.

## 사슬 (`run_ldr_pw.sh 2 D2 D2TF`)

1. code sha 를 보고, 같은 host 의 PT-C seed 2 config (`PW_TRAIN_RUNS/PTC_s2/config.json`, V-recipe 의 기준) 가 있는지 본다.
2. units (CPU) → 통과해야 한다.
3. V-init-D2, V-fd, V-tf (CPU) → `LDR_RUNS/v_{init,fd,tf}.json`.
4. 첫 행의 bench (학습하는 arm, batch 4, clip 14, 500 step). 실패하면 `STOP_bench`.
5. 행마다 학습 (`PW_TRAIN_RUNS/<행>_s2`).
   - config.json 이 생기면 곧 V-recipe-D2 를 보고, 실패하면 멈춘다.
   - loss 가 유한하지 않으면 `_try1` 로 옮겨 한 번 더 한다. 두 번째면 학습 발산이다 (`run_status_<행>_s2.json`, `DIVERGED_<행>_s2`). 다음 행으로 간다.
- 끝 표시: 행마다 `TRAIN_DONE_<행>_s2`, 모두 끝나면 `LDR_PW_TRAIN_DONE`. 평가는 다음 file 에서 한다.
- D2-raw 는 마감 안에 card 가 남으면 `run_ldr_pw.sh 2 D2raw` 로 더한다.

## 확인 (9절)

- **V-init-D2**: 처음 weight 에서 rollout 이 f = 0 의 두 줄 (s ← s + (v ← v + a0)) 을 따로 낸 값과 상대 1e-6 안이다.
- **V-fd**: 시작마다 s, v, a0_raw 가 실제 frame 의 차분 (numpy) 과 bit 같다.
- **V-tf**: D2-TF 의 step 입력이 실제 차분이다. 같은 weight 에서 첫 손실 항이 D2 의 첫 항과 bit 같고, 뒤의 항은 다르다.
- **V-recipe-D2**: config 가 PT-C seed 2 의 것과 arm, parameters, code_sha256, row, ldr, 시각, card 만 다르다. 공유 tensor (action embedding, core) 와 f 의 입력 Linear 가 PT-C 와 bit 같다 (73 tensor).
- **V-code** (공개 LDR code 와 견줌) 는 LDR code 를 이 머신에서 돌려야 해서 사용자의 허락을 기다린다. 이 file 에는 없다.

## 시험 (`tests/test_ldr_d2.py`, CPU)

- 만든 PW store (video 4 개, 천천히 움직이는 float16 token, 단위 통계) 를 쓴다.
- units, V-init-D2, V-fd, V-tf. model 의 처음 값 (출력 0, κ, 폭).
- D2, D2-TF, D2-raw 와 PT-C (pw_train 그대로) 의 2 step 학습. V-recipe 통과 (73 tensor), batch 가 다르면 실패.
- 사슬 (가짜 python): 두 행이 끝까지 돎. PT-C config 가 없으면 멈춤. bench 실패면 멈춤. V-recipe 실패면 학습을 멈춤. D2 가 두 번 발산하면 D2-TF 는 이어 감.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ldr_dinov2/tests/test_ldr_d2.py
```
