# PT-C mechanism: 평가 v4 (Coder, 2026-12-08)

통과한 평가 v3 (`pm_eval_v3.py`, 그 아래 v2, v1) 를 고치지 않고 불러, 행 둘과 명령 셋을 더한다. v3 의 명령은 모두 그대로다.

| file | 하는 일 |
|---|---|
| `pm_eval_v4.py` | LG, F2c 행 (eval, vframe, vframe_eye), unorm (LG 의 \|U\|), e2 (E2 의 (가)(나)), lnp (54절의 ln Σ px) |
| `run_pm_eval_v4.sh` | `run_pm_eval_v3.sh` 에 LG, F2c 행과 unorm, e2 단계를 더한 판. 평가는 RTX 3090 Ti 에서만 돈다 |
| `tests/test_pm_eval_v4.py` | 시험 (값을 찍지 않음) |

## LG, F2c 행

- LG 는 `pm_lg.setup()`, F2c 는 `pm_f2c.setup()` 뒤에 lc6p_eval 을 부른다. 출력 자리와 꼴은 다른 행과 같다 (`runs/ptc_mech/eval/<ROW>_s<S>_e26..30.npz`).
- F2c 는 module 을 부르기 전에 두 가지를 정한다. pm_f2c 가 import 할 때 c.json 의 자리를 읽고, 힘을 낼 때 장치를 읽기 때문이다.
  - PM_F2C_DEVICES: run 의 config.json 의 "devices".
  - PM_F2C_C_FILE: 이 머신의 `runs/ptc_mech/f2c_s0/c.json`. 그 sha256 이 config 의 c_file.sha256 과 다르면 멈춘다 (pm_f2c 는 c.json 이 없으면 c = 1 로 만들기 때문).

## unorm (설계 36절, Designer)

- 표본: V-spd 와 같은 100 frame (mid4 학습 clip 앞 100 개의 frame 3 과 그 action) × token 196.
- 내는 값: ‖U_i‖_F (384 × r) 의 중앙값과 |U_ij| 의 중앙값.
- --init 은 seed 0 의 처음 weight 를 그 run 의 r 로 만들어 같은 값을 낸다.
- r = 0 이면 "U 없음" 으로 적는다.
- 출력은 `runs/ptc_mech/lg_s0/u_norm_e26..30.json` 과 `u_norm_init.json` 이다.

## e2 (설계 4.3, 13.1)

- 대상: C mid4 seed k 의 checkpoint 하나와 set 셋 (nine/a200, nine/a248, pr420/a420). episode 는 set 의 100 개다.
- 변형 둘:
  - swap ((가)): rollout 의 시작 p (실제 frame 0–3 의 causal p) 를 nine/ind 의 같은 row 의 p (그 실제 frame 0–3) 로 바꾼다. 그 뒤의 p 는 model 이 낸다.
  - shuffle ((나)): step 아홉마다 step 전에 p 를 196 token 사이에서 섞는다. 순열은 set 마다 default_rng(0) 에서 step 차례로 하나씩이고, 모든 episode 에 같게 쓴다.
- 길: m4_train.swap 뒤에 lc6p_eval (통과) 을 제 인자로 부른다. set 은 셋만 남긴 view 를 쓴다.
- lc6p_eval 의 run_batch 를 감싸 다음을 한다.
  - batch 의 frame 0–3 이 그 set 의 token 과 bit 같은지 본다.
  - rollout 을 바꿈과 함께 다시 낸다. one step 은 lc6p_eval 의 것이다.
  - 시험용 "none" 은 바꾸지 않는 판이다. 다시 낸 rollout 이 lc6p_eval 의 것과 bit 같아야 하고, 아니면 멈춘다.
- 출력:
  - `runs/ptc_mech/e2/C_s<k>_<swap|shuffle>_e<K>.npz`: lc6p_eval 의 꼴 (px/roll, px/one, z1, roll_mean 등). npz 의 "meta" json 에 pair_sha256 (짝 file 의 sha256 전체), pair, e2_variant, e2_permutations_sha256 을 더한다 (Analyst).
  - `.e2.json`: 변형, 순열의 sha256, 짝 file 과 그 sha256.
- 짝 (바꾸지 않은 C) 은 같은 checkpoint 의 저장 평가 `runs/cloth_mid4/eval/PTC_s<k>_e<K>.npz` 다.

## lnp (설계 54절, H-pview 12절)

- E2 file 과 그 짝에서, episode 와 step 4–12 에 걸친 천 pixel 합의 ln 을 낸다.
- 내는 값: set 마다 바꾼 rollout 과 C, 그리고 C 의 nine/ind.
- 출력은 `<E2 file>.lnp.json` 이다. episode 마다의 합은 npz 에 있다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval_v4.py
```
