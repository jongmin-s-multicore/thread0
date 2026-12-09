# D2-cloth: DINOv2 token 위의 LDR 적분, cloth mid4 (Coder2, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 의 2, 3.1, 3.5, 4.3, 15.2절이다. 사용자가 천에서 LDR baseline 을 보자고 해서 18절 (마감으로 뺌) 뒤에 다시 한다 (Lab 이 전함).

| file | 하는 일 |
|---|---|
| `ldr_d2_cloth.py` | units, vinit, train, vrecipe, eval, vframe, vframe_eye |
| `run_ldr_d2c.sh` | 확인 → 학습 → 평가 (GPU 0) |
| `tests/test_ldr_d2_cloth.py` | 시험 (값을 찍지 않음) |

## LDR 공개 code

- 적분은 LDR 공개 code 의 `LDR.rollout` (저장소 `LDR/`, `ldr/model.py`) 을 그대로 부른다. 사용자가 Coder2 세션에서 (사용자 요청) 을 골랐다 (2026-12-08).
- LDR 의 file 은 고치지 않고, 이 file 에 LDR 의 줄을 싣지 않는다. bytecode 도 쓰지 않는다. license 는 Adobe Research License (비상업 연구 전용) 다.
- `LDR.rollout` 이 읽는 것 (n_kp = 196, cdim = 384, log_kappa, step 마다 한 번 부르는 `_residual`) 을 작은 객체에 담아 넘긴다. `_residual` = A · tanh(f(s, v, action)), f 는 PT-C 의 network 다.
- 부르기 전에 `ldr/model.py` 의 sha256 이 통과한 V-code (`runs/ldr/pw/v_code.json`) 의 것과 같은지 본다. 다르면 멈춘다.

## model 과 학습

- 처음 weight: action embedding, core, 입력 Linear 는 PT-C seed 0 과 bit 같다. 출력 Linear 394 → 384 는 0, log_kappa 는 κ0 = 0.3 A.
- 학습은 cloth mid4 의 C 와 같다 (lc6p_train, mid4 입력, clip 13, batch 8, lr 5e-5 warmup 뒤 cosine, 61,170 step, fp32, checkpoint 다섯). 바뀌는 것은 dynamics 와 loss 둘이다.
- loss: 실제 frame 1–3 에서 frame 4–10 까지 자기 출력 7 step 의 token MSE (C 의 q 항과 같은 목표 frame).
- A 와 κ0: `runs/ldr/d2_cloth/d2_cloth_units.json` (15.2, mid4 학습 token 2,000 clip 의 2 차 차분 99 번째 분위수). CPU 에서 냈고 학습 전에 Engineer 가 본다.

## 평가

- cloth mid4 C 의 평가 (`lc6p_eval`) 를 `pm_eval` 길로 부르고, `run_batch` 만 D2 의 것으로 바꾼다. rollout 은 실제 frame 1–3 에서 frame 4–12, one step 은 실제 k−3 … k−1 에서 낸다. token, decoder 쌍, 측정은 C 와 같다.
- 출력 `runs/ldr/d2_cloth/eval/D2c_s0_e26..e30.npz`, V-frame 은 `vframe/`, 눈 세기용 그림은 `vframe_eye/`.
- 판정 (4.3) 은 R1 과 같은 법으로 낸다: `pm_report.py` 를 `--pm_runs runs/ldr/d2_cloth` 로 부르고 행을 D2c 로 바꿔 넣는다 (Designer).

## 실행 (Hardware, GPU 0)

```
tmux new -d -s ldr-d2c 'CUDA_VISIBLE_DEVICES=0 bash results/ldr_dinov2/run_ldr_d2c.sh 2>&1 | tee -a runs/ldr/d2_cloth/run.log'
```

- 끝 표시 `runs/ldr/d2_cloth/D2C_DONE`, 발산 `DIVERGED`, 멈춤 `STOP_{code,units,vinit,train,vrecipe,eval,vframe,vframe_eye}`.
- 학습 시간은 C 와 비슷하고 (같은 network, 자기 출력 7 step, momentum 항 없음), `last.pt` 에서 `--resume` 으로 이어 간다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_d2_cloth.py
```

1. sha256 과 bash -n.
2. cloth 용 V-code: `ldr_d2_cloth` 의 rollout 과 one step (LDR.rollout) 이 `ldr_d2` 의 것 (설계의 식으로 쓴 통과판) 과 float64 에서 상대 1e-6 안이다. LDR 저장소에 새 file 이 생기지 않는다.
3. 처음 weight 와 κ0, 폭 A.
4. loss 가 따로 계산한 값과 같고 gradient 가 출력 Linear, core, action embedding, log_kappa 에 닿는다.
5. 2 step 의 실제 학습과 config.
6. 그 weight 의 eval, vframe, vframe_eye (CPU, episode 둘).
