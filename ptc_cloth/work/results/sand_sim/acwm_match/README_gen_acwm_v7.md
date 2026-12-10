# gen_acwm v7: 접촉 gate (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 30.2, 32절 (접촉 정의는 31절). gen_acwm_v6 (V 통과) 은 고치지 않았고 v7 이 그것을 import 해 모드 `--contact_gate` 를 더한다. 나머지 모드는 v6 와 같다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v7.py` | `--contact_gate`: 장면 config 의 접촉을 원본 대비로 확인 |
| `run_gen_acwm_v7.sh` | 러너: v6 와 같은 모드에 `contactgate` |
| `contact_ref_original.json` | 원본의 값 (같은 규칙, `contact_count.py`): 2.2 의 calibration 20 episode (action 에서 만든 poses (64, 3) 와 episode 마다 접촉), ind_train 200 과 ood_test 100 의 요약 |
| `tests/test_gen_acwm_v7.py` | CPU 시험 (가짜 pyflex) |

## 하는 일 (`SA_CONFIG=<장면 config> bash run_gen_acwm_v7.sh contactgate`, GPU)

1. 짝 20 episode (30.2 의 (가)): 원본 calibration 20 episode 의 판 자세 (poses) 를 그대로 다시 써서 1.0 배를 만든다.
2. 우리 action 법 (30.2 의 (나), 32절): 양마다 `SA_PER` (기본 100) episode (아홉 양 가운데 학습 양 a075 a100 a150 과 판정 양 a200 a220 은 `SA_PER`, 나머지 양은 그 절반 이상 10 개), seed 는 `<양>_test` split 의 것.
3. 각 episode 의 frame 을 생성이 쓰는 mp4 (`write_video`, crf 18) 로 인코딩하고 다시 읽은 것에서 `contact_count.near_sand` (δ 0.1, 넓이 ≥ 0.02, 접촉 episode = 접촉 frame ≥ 3) 로 센다. 데이터 file 이 주는 frame 과 같고 원본 (mp4) 과 같은 꼴이다.
4. 비교 (한 쪽이 통과하는 조건: 우리 − 원본 ≥ 0 이거나 |차| ≤ 2 × (두 쪽 표준 오차의 합)):
   - C1 짝: 우리 20 episode 의 E_c, F_c 대 원본 0.900, 0.591.
   - C1 학습 양 (a075, a100, a150): E_c, F_c 대 원본 1.0 배 (ind_train 200: 0.810, 0.488).
   - C1 판정 양 (a200, a220): 대 원본 2.2 배 (ood_test 100: 0.990, 0.799).
   - C2: a100 에서 a220 으로 E_c 의 증가가 원본의 +0.18 과 0.10 안.
5. 출력 `<SA_CG_OUT, 기본 $SA_OUT/contactgate>/contact_gate.json`: 양마다 summary (E_c, E_c_se, E_c1, F_c, F_c_se) 와 W1 (raw frame 20–60), C1 과 C2 의 비교, 규칙 (나) 의 입자 (`particles_on_board` ≥ 10) 와 규칙 (가) 의 frame 맞음 비 (0.8 아래면 `particle_rule_below_0.8` true: Lab 에 알림), `passed` (C1_paired20, C1_training, C1_judged, C2, all). 종료 코드는 모두 통과 0, 아니면 3. data 폴더에는 쓰지 않는다. 이미 있는 contact_gate.json 은 덮어쓰지 않는다.

열두 장면 (30.4: r {0.035, 0.05} × L {1, 2} × 마찰 {0.25, 0.5, 1.0}) 은 장면마다 config (settle, tuneamt 로 양마다 nx 를 맞춘 것) 를 만든 뒤 이 모드를 돌린다. 한 장면의 시간은 약 520 episode (짝 20 + 학습 양과 판정 양 5 × 100 + 나머지 네 양 × 50) 이고 알갱이 수에 따라 20 분–수 시간이다 (bench 로 확인).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v7.py
```
