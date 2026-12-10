# gen_wacwm v3: 겉모습, 채운 비, 가라앉힘, V-cam, V-pos 의 고침 (Coder0, 2026-12-09)

Engineer 의 GPU smoke (host2, v2, `water_sim.md` 25절, checks.json 9161d96a) 와 Lab 의 부탁에 따른다. gen_wacwm_v2 (V 통과, 9f2898f9) 와 wacwm_env (V 통과) 는 고치지 않았다: `wacwm_env_v2.py` 가 import 때 두 함수를 바꿔 끼우고, `gen_wacwm_v3.py` 가 v2 의 smoke 에 고침을 넣고 모드를 더한다.

| file | 하는 일 |
|---|---|
| `wacwm_env_v2.py` | `render(draw_planes=cfg["draw_planes"], 기본 0)`, `rows_of` 에 `cfg["rows_scale"]` |
| `gen_wacwm_v3.py` | smoke 의 V-color, V-cam 고침, 모드 `--tune_fill`, `--sweep_settle`, `--look` |
| `run_gen_wacwm_v3.sh` | 러너: v2 와 같은 모드에 `tunefill`, `settle`, `look` |
| `run_wacwm_look.sh` | 빛 (방향, fov) 의 격자를 한 process 씩 `look` 으로 돌림 |
| `wacwm_cfg_v3.json` | 설정: `cup_x` [−0.81, −0.71], `draw_planes` 0 |
| `tests/test_gen_wacwm_v3.py` | CPU 시험 |

## Engineer 의 네 가지 (25절)

1. **바닥과 빛**: 빌드는 바닥 plane 을 그려서 탁자 뒤에 어두운 격자 띠가 보였다 (깊이 기준으로는 남음). `render(draw_planes=0)` 으로 plane 을 그리지 않는다 (`cfg["draw_planes"]`, 기본 0). 모서리 vignette 와 탁자의 밝은 타원은 빛의 원뿔이다: `cfg["light_dir"]`, `cfg["light_fov"]` (pyflex.init 전에 정함) 를 `run_wacwm_look.sh` 가 격자로 찾는다. V-color 는 이제 배경 띠 (행 150–185, 열 305–355) 와 탁자 세 곳 (행 320–356, 열 20–80 / 140–220 / 280–340) 도 본다. 원본의 값은 모두 같다 (배경 255, 255, 255, 탁자 243, 243, 240: 원본 ind_test 0–9 frame 0, episode 사이 차 0). 모두 채널마다 10 안이어야 통과.
2. **V-fill**: 1.0 배의 probe 채운 비가 0.246 (목표 0.3999 의 0.61 배): 물이 줄 간격 식보다 낮게 (더 조밀하게) 가라앉는다. `--tune_fill` 이 `rows_scale` 을 바꿔 가며 (frame 0, 위치 `--per` 개, 최대 `--rounds` 번) 1.0 배 probe 채운 비 중앙값이 0.3999 의 2 % 안이 되게 한다 → `tunefill/cfg_fill.json` (cfg + rows_scale). 양은 줄 수에 비례하므로 V-amount (알갱이 수가 양 × 1.0 배의 2 % 안) 은 그대로다.
3. **V-settle**: 큰 양에서 frame 0–3 의 변화가 크다 (a200 0.14, a300 0.23). `--sweep_settle` 이 가라앉힘 (60, 120, 180, 240, 300 solver step) 을 늘려 가며 모든 양이 2 % 안이 되는 가장 짧은 값을 찾는다 → `settle/cfg_settle.json`. 설계 18절이 받은 60 step 을 바꾸는 값이므로 Designer 가 새 절로 받아야 쓴다.
4. **V-cam, V-pos**: V-cam 은 상자 앞 오른쪽 세로 선의 열을 열 250–330 에서만 읽는다 (v2 는 오른쪽 끝 열 359 의 vignette 를 읽었다). V-pos: 컵 중심 열의 중앙값이 120.5 (원본 110.0) 라 `cup_x` 를 −0.11 옮겼다 ([−0.81, −0.71]; 열의 변화 한 열 = 0.0105 월드 단위 (f 434.6, 깊이 4.57)). 표준편차 5.0 은 0.5–2 배 (4.0–16.0) 안이라 범위의 폭은 그대로.

## 실행 순서 (Hardware, GPU)

```
CUDA_VISIBLE_DEVICES=0 WA_BASE_CONFIG=results/water_sim/acwm_match/wacwm_cfg_v3.json bash results/water_sim/acwm_match/run_wacwm_look.sh      # 빛: look.json 의 passed
WA_CONFIG=<빛을 넣은 cfg> bash results/water_sim/acwm_match/run_gen_wacwm_v3.sh tunefill                                              # rows_scale -> tunefill/cfg_fill.json
WA_CONFIG=$OUT/tunefill/cfg_fill.json bash results/water_sim/acwm_match/run_gen_wacwm_v3.sh settle                                      # 가라앉힘 -> settle/cfg_settle.json (Designer 의 새 절)
WA_CONFIG=$OUT/settle/cfg_settle.json bash results/water_sim/acwm_match/run_gen_wacwm_v3.sh colors                                      # 그다음 smoke, calibrate, ...
```
모드 `smoke`, `calibrate`, `bench`, `scene`, `gen` 은 v2 와 같고 v3 의 smoke 는 위 고침을 쓴다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/water_sim/acwm_match/tests/test_gen_wacwm_v3.py
```
