# gen_wacwm v2: V-fill 과 V-settle (Coder0, 2026-12-09)

Engineer 의 gen_wacwm V (`water_sim.md` 18절) 와 Designer 의 설계 18절 (58341d58) 에 따라 smoke 에 확인 둘을 더한다. gen_wacwm 의 file (SHA256SUMS_gen_wacwm 3944734c) 은 V 를 요청한 file 이라 고치지 않았고, v2 가 그것을 import 해서 `smoke` 만 바꾼다. 생성, merge, scene, calibrate, bench 와 split 은 gen_wacwm 의 것이다.

| file | 하는 일 |
|---|---|
| `gen_wacwm_v2.py` | gen_wacwm.smoke 에 V-fill, V-settle 을 끼운 smoke |
| `run_gen_wacwm_v2.sh` | run_gen_wacwm.sh 와 같은 모드 (gen_wacwm_v2.py 를 부름) |
| `tests/test_gen_wacwm_v2.py` | 두 확인의 CPU 시험 (가짜 pyflex 가 frame 0 뒤에 물 pixel 을 줄일 수 있음) |

- **V-fill**: 우리 frame 0 의 채운 비 (물 bbox 높이 ÷ 컵 높이) 를 원본을 센 것과 같은 probe (`wacwm_measure.probe`) 로 낸다. 1.0 배 중앙값이 0.3999 의 5 % 안이면 통과. 0.5–2.25 배 (a050, a069, a075, a100, a125, a147, a200, a203, a225) 는 채운 비 ÷ (0.3999 a) 를 서술로 `checks.json` 의 `V-fill.ratio_to_target_0.5_to_2.25_described` 에 적고 2.5 배와 3.0 배는 뺀다. 알갱이 수의 2 % 확인 (V-amount) 은 그대로다.
- **V-settle**: 컵이 기울기 전 frame 0–3 의 화면 물 pixel 이 frame 0 에 대해 2 % 안으로만 변해야 한다. 양마다 `--per` 개 (위치를 다르게) 의 4 frame episode 를 돌려 가장 큰 변화를 `V-settle.change_max` 에 적는다. 모든 양이 2 % 안이어야 통과 (2.5 배, 3.0 배 포함. 먼 양만 넘지 못하면 Designer 가 정한다).
- smoke 의 `passed` 는 V-amount, V-fill, V-settle, V-mask, V-count, V-cup, V-cam, V-color, V-pos, V-action 모두다.
- 설계 18절이 그대로 받은 것: V-cam (상자 앞 선 298.5 / 285.0, 2 pixel), range 의 순열 되풀이, C2 1.68, 가라앉힘 60 step, 컵 판정 여유.
- `checks.json` 에 `gen_wacwm_sha256` 이 더해진다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v2.py
```
