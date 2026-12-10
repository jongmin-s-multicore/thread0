# water_acwm_match 생성기 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_water_acwm_match/design.md` 2–8절, 12–17절. ACWM Pour Water 의 frame 에 맞춘 PyFleX 물 data 를 만든다. 재빌드는 없다. `results/water_sim/gen_v5` 는 고치지 않고 `kuka_scene.py`, `transformations.py` 만 읽어 쓴다 (경로: `wacwm_env.py` 의 `sys.path`).

| file | 하는 일 |
|---|---|
| `wacwm_env.py` | scene, action 다시 쓰기, 알갱이 수, 카메라, 흰 배경, frame 마다 기록 |
| `wacwm_measure.py` | 360 × 360 frame 의 측정 (물 mask, HSV mask, 컵 선, 채운 비, 상자 띠) |
| `gen_wacwm.py` | split, 생성 (claim), smoke, 색, S calibration, bench, merge, chosen_scene.json |
| `run_gen_wacwm.sh` | 모드: stats, colors, smoke, calibrate, bench, scene, gen |
| `wacwm_fill98.json` | 원본 ind_train 98 episode 의 frame 0 채운 비 (`out/fill_fraction.json` f53c425c 에서) |
| `wacwm_acwm_c.json` | 원본의 값: 20 episode 의 C1–C3 와 action, 배경·탁자·물의 색 (`--acwm_stats`, 이 머신에서 만듦) |
| `tests/test_gen_wacwm.py` | CPU 시험 (가짜 pyflex 가 컵과 상자 선을 그림) |

## scene (예제 `test_FluidManip_wKuka.py` 와 survey 의 값)

- 컵: 가로 `lx·0.055 − 0.06` (lx = lz = 12), 높이 1.2, 중심 높이 2.5, 컵 중심을 축으로 돌림 (예제 196–210행). x, z 는 episode 마다 예제의 범위 (x −0.7~−0.6, z ±0.35) 에서 `default_rng([seed, 11])` 로 뽑고 episode 안에서는 고정. 물 덩이의 가로 두 변은 모든 양에 같다 (12 × 12).
- 상자: 비어 있다 (물 알갱이 없음). 상자와 탁자와 팔은 gen_v5 와 같은 기하다.
- 양: 1.0 배 = 채운 비 (물 높이 ÷ 컵 높이) 0.3999. 양 a 는 채운 비 0.3999·a 로 알갱이 줄 수 `round(a·0.3999·1.2/0.055·12)` (줄 하나 = 12 알갱이, 층 12 줄). 아래층은 첫 알갱이 block, 부분 층은 둘째 block (`(12, 1, kz)`) 이고 둘째 block 의 자리가 없으면 (0, 0, 0). 1.0 배 105 줄 = 1,260 알갱이.
- action: 원본 (300, 4) = (0, dy, 0, dθ). dθ (rad) 의 누적이 컵의 회전각 (음수 = +x 쪽으로 기울임), dy 의 누적이 컵 중심 높이의 변화. frame t 에서 t + 1 로 S solver step 에 같은 몫으로 나눠 옮긴다. 원본은 action x, z 가 0 이라 컵 자리는 고정이다.
- 카메라: 위치 (−0.003, 2.547, 4.572), pitch −5.47° (음수 = 아래를 봄), 세로 fov 45° (PyFleX 고정), 360 × 360. 값은 `geom_fit.json`.
- 배경: 흰색. 빌드가 `g_clearColor` 를 정하지 않아 검정이라, `render(render_depth=True)` 의 깊이가 100 보다 큰 pixel 을 255 로 바꾼다 (`cfg["bg"] = "depth"`). 물체 가장자리 한 pixel 은 검정과 섞여 있을 수 있다 (한계, V-look 에서 본다).
- 색: 물 (0.416, 0.659, 0.855), 탁자 (0.96, 0.94, 0.95), 상자와 컵 선 0.72 gray. `colors` 모드 (`WA_TUNE=1`) 가 렌더한 색의 중앙값을 원본 값 (물 106/168/218, 탁자 243/243/240, 배경 255) 에 맞춰 조정하고 `colors_cfg.json` 을 쓴다.
- frame 0 은 가라앉힌 뒤 (settle 60 solver step) 의 frame 이다.

## split

- `one_train` 900 (양 1.0), `range_train` 900 (양 = 98 값 ÷ 0.3999 를 `default_rng(0).permutation(98)` 의 순서로 돌려 넣음): 같은 900 개 ACWM ind_train action 열, 같은 컵 자리 (짝).
- `a<양×100 의 반올림 3자리>_test` 50 (원본 ind_test 50 열), `_dec` 80 (남은 ind_train 80 열). 양: a050 a069 a075 a100 a125 a147 a200 a203 a225 a250 a300 (a069, a203 은 원본 ood 적음, 많음의 채운 비 중앙값 ÷ 0.3999, a147 = 0.5867 ÷ 0.3999).
- 900 열: ind_train 의 성한 980 (60–79 는 깨짐) 에 `default_rng(0).permutation` 을 하고 앞 900 개는 학습, 뒤 80 개는 decoder.
- 한 episode: 300 frame, 360 × 360, 10 fps, h264 crf 18. 같은 종류 (train, test, dec) 의 같은 번호 episode 는 seed 가 같다 (양끼리 짝). 불안정하면 seed 의 attempt 를 올려 최대 5 번 다시 한다.
- `<split>/.meta/episode_%05d.json`: 원본 action (300, 4), amount, rows, n_particles, cup_x, cup_z, orig_split, orig_index, frame 마다 `particles_in_cup`, `particles_in_box`, `particles_outside`, `particles_lost` (합이 n_particles), `water_px`, `band_px`, `cup_angle_deg`, `overflow_frame0` = 1 − (frame 0 컵 안 알갱이) ÷ 알갱이 수, solver_steps_per_frame, code_sha256. `--merge` 가 `metadata.pt` 를 만든다.

## 실행 순서 (Hardware)

1. `stats` (이 머신에서 한 번 했고 결과 `wacwm_acwm_c.json` 은 묶음에 있음).
2. `colors` (`WA_TUNE=1`) → `calibrate` (S = 1, 2, 4; `cal/calibrate.json` 의 `chosen_S`, C1 이 원본과 10 frame 넘게 다르면 Lab 에 알림) → `smoke` → `bench` (고른 S 로 `WA_CONFIG` 의 json 에 `{"S": <chosen>}`).
3. `scene` (`WA_CAL`, `WA_SMOKE`) → chosen_scene.json (Analyst 가 읽음: S, viscosity, far_amount, C1 중앙값 둘, config sha256, smoke_overflow_median, range_bounds, range_gate_amounts, fill_fraction_1x) → `gen`.
- 먼 판정 양: `{a300, a250, a225}` 가운데 smoke 의 넘침 중앙값이 0.10 이하인 가장 큰 양 (설계 13절). 셋 모두 넘으면 `far_amount.chosen` 이 null 이고 2.0 배만 판정한다.

## 확인 (smoke 의 checks.json)

V-amount (알갱이 수가 양 × 1.0 배의 2 % 안), V-mask (물 mask pixel 과 알갱이 수의 상관 0.9 이상, 색 규칙과 10월 HSV mask 의 pixel 수의 상관 0.95 이상: 설계 17절), V-count (프레임마다 합), V-cup (1.0 배, 가운데 자리: 윗선 76, 폭 72 pixel 의 4 안), V-cam (상자 앞 오른쪽 세로 선의 열 298.5 와 앞 아래 가로 선의 행 285.0 의 2 pixel 안), V-color, V-pos (1.0 배 20 자리: 컵 중심 열 중앙값 110.0 의 5 안, 표준편차 7.99 의 0.5–2 배), V-action (컵 각이 누적 action 의 1° 안), 양마다 넘침과 물방울 비, 1.0 배와 2.25 배의 전체 episode (안정, 합, 마지막 frame 의 상자 pixel), PNG (frame 0 와 episode 의 frame 0, 60, 150, 299).

## 한계와 알려 둘 것

- 가짜 pyflex 시험은 렌더 배열의 깊이 channel (5 channel, 마지막이 깊이) 과 배경 깊이 기준 (100), pitch 의 부호, 컵이 물을 정말 담는지를 확인하지 못한다. GPU 의 smoke (V-cam, V-cup, V-color, V-pos) 가 확인한다.
- 원본의 컵 크기 변화는 양이 아니라 컵 자리 (깊이) 에서 온다 (컵 높이/폭 비 1.75–1.91, 폭과 높이의 상관 0.97). 컵 자리의 범위는 예제의 값이고, V-pos 가 원본 분포와 맞는지 본다.
- 원본의 C2 (끝 frame ÷ frame 0 의 물 pixel 비) 중앙값은 이 도구로 1.68, C1 중앙값 115.5 frame, C3 0.153 (`wacwm_acwm_c.json`). 설계 2.1절의 1.56 은 다른 도구의 값이다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm.py
```
