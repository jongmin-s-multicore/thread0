# LDR V-code: 랩의 적분과 공개 code 의 적분이 같은지 (Coder0, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 의 9절과 15.6절이다. 사용자가 Coder 세션에서 승인한 뒤에 만들고 돌렸다.

- 공개 LDR code (저장소 `LDR/`, commit 은 v_code.json 에 적음) 는 고치지 않고 불러서만 쓴다. 이 file 에는 LDR code 의 줄을 싣지 않는다. LDR 의 license 는 Adobe Research License (비상업 연구 전용) 다. 실행 때 LDR 폴더에 bytecode 를 쓰지 않는다.
- D1: 랩의 f (모든 층을 무작위로, residual 이 0 이 아니게) 를 LDR 의 g 에 넣고 kappa 와 0.5 폭을 맞춘 뒤, 같은 s0, s1, s2 에서 29 step 의 rollout 을 견준다.
- D2: f = 0 의 rollout 과, 고정한 0 이 아닌 f 의 rollout 10 step 과 one step 을 (0.5, 0.15) 와 (1.7, 0.51) 두 단위에서 견준다. LDR 쪽은 instance 의 `_residual` 만 실행 중에 바꾼다.
- 통과: 모든 상대 차 max|랩 − LDR| ÷ max|LDR| 이 1e-6 안이다 (float64, CPU).
- 출력: `runs/ldr/pw/v_code.json` (덮어쓰지 않음).

```
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 envs/dino_wm/bin/python results/ldr_dinov2/ldr_vcode.py
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ldr_dinov2/tests/test_ldr_vcode.py
```
