# LDR PhyWorld 평가: D2, D2-TF, D1 (Coder2, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 의 3.1–3.3, 4.1, 9절이다. LDR 공개 code 는 부르지 않는다 (D2, D1 은 통과한 다시 쓴 code 이고, 공개 code 와의 같음은 V-code 가 본다).

| file | 하는 일 |
|---|---|
| `ldr_pw_eval.py` | eval (한 run 의 checkpoint 다섯), vkp, vdec (D1) |
| `run_ldr_pw_eval.sh` | host1 에서 행 차례로 (D1 은 vkp → vdec → eval) |
| `tests/test_ldr_pw_eval.py` | 시험 (가짜 token, CPU, 값을 찍지 않음) |

## 평가

- PW-patch 의 통과한 평가 (`pw_eval_v2.py`) 를 그대로 부른다. decoder 읽기, probe, E1, video token, file 의 꼴이 PT-C 와 같다. 바꾸는 것은 model, 두 예측, file 이름뿐이다.
- one step: frame t = 4–13 을 실제 frame t−3, t−2, t−1 에서. rollout: 실제 frame 1, 2, 3 에서 frame 4–13 (k = 10 은 frame 13).
- D1 은 state 를 head 로 낸 뒤 state 에서 적분하고 decoder 로 token 을 그린다. rollout 의 q_ref 는 frame 3, one step 의 q_ref 는 frame t−1 이다.
- 이름: `<LDR_RUNS>/eval/D2_s2_e26..30_{dec,probe,e1,video}.npz`, `D2TF_s2_…`, `D1_s2_…` (Analyst 의 ldr_read_v5 가 찾는 이름).

## D1 의 확인 (4.1, step 61,170)

- V-kp: 실제 frame 의 head state 를 PW 의 cross-fit probe 로 읽는다. `report_lehami.gate` 의 G1 (fast 평균 ≥ 4.7, slope ≥ 0.7) 과 ID (2.30–2.70, slope ≥ 0.8) 를 둘 다 실제 frame 의 읽기에 쓴다. `D1_s2_vkp.json`.
- V-dec: 실제 frame 의 state 를 D1 의 decoder 로 그린 token (AE 의 길) 을 측정 decoder 로 읽고 G1 을 본다. `D1_s2_vdec.json`.

## 실행 (Hardware, host1)

```
PW_ROOT=$HOST_WORK/ldr LH_ROOT=.. PW_DATA=.. PW_STORE=$HOST_WORK/pw/store PW_RUNS=<host1 의 PW Stage 0 runs> PW_DEC=.. PW_DINO=.. TORCH_HOME=.. PW_PY=.. \
  LDR_D2_UNITS=<d2_units.json> LDR_RUNS=$HOST_WORK/ldr/runs/ldr/pw LDR_D1_RUN=$HOST_WORK/ldr/train_runs/D1_s2 LDR_D2_RUN=$HOST_WORK/ldr/train_runs/D2_s2 \
  CUDA_VISIBLE_DEVICES=0 bash <code root>/results/ldr_dinov2/run_ldr_pw_eval.sh D1 D2
```

- D2-TF 는 학습이 끝난 뒤 `LDR_D2TF_RUN=..` 을 주고 `... run_ldr_pw_eval.sh D2TF` 로 다시 부른다.
- 끝 표시 `EVAL_DONE_<ROW>`, 멈춤 `STOP_eval_<ROW>`.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_pw_eval.py
```

1. sha256 (이 묶음, ldr_d2, ldr_d1, PW-patch) 과 bash -n.
2. 두 행의 예측: rollout 첫 step = frame 4 의 one step, one step 이 설계의 식을 따로 계산한 값과 같음.
3. 가짜 store (평가 video 12, 학습 40) 에서 eval 의 file 과 `pw_report.judge` 가 읽는지.
4. vkp, vdec 의 json.
5. units sha 가 다르면 멈춤.
