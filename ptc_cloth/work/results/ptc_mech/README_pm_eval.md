# PT-C mechanism: evaluation of the self-fed rows and V-frame (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 의 4.1, 6.1, 14.3, 16.1 (V-frame), 16.6 에 따른 평가 code 다. 자기 출력 행 E3, E6, F2a, F2b, T1 의 세 칸이 대상이다. teacher forcing 행 (E5, E4) 의 평가는 따로 낸다.

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `results/lc6_patch/lc6p_eval.py`, `lc6p_vread.py`, `lc6p_decoder.py`.
- 각 행의 setup: `pm_e3.py`, `pm_f2.py`, `pm_e6.py`. T1 은 뒤에 쓰는 `pm_t1.py`.
- `m4_mmodel_v2.run_batch`.
- `cloth_size_eval2.objects`.

| file | 하는 일 |
|---|---|
| `pm_eval.py` | eval, vframe, vcheck, collect |
| `run_pm_eval.sh` | Hardware 가 RTX 3090 Ti 에서 돌리는 script |
| `tests/test_pm_eval.py` | 시험 |

## eval

- 각 행의 setup 을 부른 뒤 `lc6p_eval.main` 을 그대로 부른다.
  - lc6p_eval 은 import 할 때 `M = lc6p_train.M` 을 잡는다. 그래서 setup 을 먼저 부른다.
  - E6 는 `lc6p_eval.run_batch` 를 `m4_mmodel_v2.run_batch` (M 의 rollout 과 one step) 로 바꾼다. mid4 후속의 `m4_meval.py` 와 같은 법이다.
- 출력은 `runs/ptc_mech/eval/<ROW>_s<seed>_e<26..30>.npz` 다. key 는 mid4 PT-C file (`PTC_s0_e26.npz`) 과 같다: `px/roll/<set>`, `px/one/<set>`, `z1/<set>`, `z1/copy/<set>`, `roll_mean`, `one_mean`, `video_tokens`, `meta`.
- e26..e30 은 step 53,014 … 61,170 이다.

## V-frame (16.1, 23)

- run-checkpoint 마다 nine/ind (1.00 배), nine/a060 (0.60 배), nine/a160 (1.60 배) 의 row 0–9 를 rollout 한다. frame, action, 표준화, run_batch 는 lc6p_eval 의 것이다.
- step 6, 9, 12 를 함께 쓰는 decoder D_(n mod 2) 로 그린다. 같은 frame 의 실제 token 도 같은 decoder 로 그린다 (Enc-Dec).
- 천 mask 는 `cloth_size_eval2.objects` 로 낸다 (size test 의 측정, 주황과 분홍).
- 성분을 세기 전에만 mask 에 closing 을 한다 (3×3 정사각, dilation 두 번 뒤 erosion 두 번, 설계 23절). model 의 mask 와 Enc-Dec 의 mask 에 같게 한다.
  - 두 색의 경계 pixel 이 mask 에 들지 않아 생기는 틈을 메우려는 것이다.
  - u 와 크기의 측정은 closing 전의 mask 로 하고 바뀌지 않는다 (lc6p_eval 의 px).
- 성분은 8-연결로 센다. closing 뒤의 천 pixel 의 5 % 이상인 성분만 센다.
- frame 의 실패: model frame 의 성분이 같은 frame 의 Enc-Dec 보다 많을 때.
- run-checkpoint 의 실패: 90 frame 가운데 실패가 30 % 를 넘을 때.
- 출력:
  - 지표: `runs/ptc_mech/vframe/<label>.npz` (`n/<size>`, `n_real/<size>`, (10, 3)) 와 `<label>.json` (몫, passed, 규칙).
  - PNG: 마지막 checkpoint 의 row 0 의 step 6, 9, 12 를 `runs/ptc_mech/vframe_png/<label>/` 에 둔다.
  - Analyst 가 PNG 를 먼저 보므로 둘은 다른 folder 다. PNG folder 를 지표 folder 안에 두면 거절한다.
- `collect` 는 지표 file 을 `components.npz` (`n/<label>/<size>`, `n_real/<size>`) 와 `components.json` 으로 모은다.
  - json 에는 `auto_used` 가 있다. 기본은 true 다.
  - 설계 24절대로 자동 부분을 쓰지 않으면 `--auto_used false` 로 false 를 쓴다 (Analyst 의 봉인 script 가 읽음).

### V-frame 의 code 확인 (16.6, 22–24절)

- `vsample` 은 두 표본의 frame 을 mask 도 수도 없는 PNG 로 쓴다: `runs/ptc_mech/vcheck_frames/{A,B}/row<i>_step<ss>.png`, `vsample.json` (출처와 PNG 마다의 sha256).
  - 표본 A: nine/ind row 0–9 의 실제 frame (Enc-Dec), step 6 과 12.
  - 표본 B: LC6-patch PT-B seed 0 e30 의 rollout, step 9 와 12. 저장된 평가 file 에는 rollout token 이 row 0 과 50 만 있다. 그래서 checkpoint 로 lc6p_eval 의 길 (LC6-patch 아홉 크기 입력, mid4 swap 없음) 을 다시 돌려 낸다.
- `vsample_c` 는 표본 C (26절) 의 frame 을 쓴다: LC6-patch PT-B 와 PT-A (seed 0, 1, e30) 의 rollout, 아홉 크기의 set (1.00 배에서 바깥으로: ind, a080, a125, a060, a160, a040, a200, a026, a248), row 0–19, step 6–12.
  - 한 frame 마다 `C/<run>/<set>/row<i>_step<ss>.png` 를 쓴다. vcheck 가 이것을 읽는다.
  - 보기 편하게 step 6–12 를 옆으로 붙인 `C_sheets/<run>/<set>/row<i>.png` 도 쓴다.
  - `vsample_c.json` 에 출처와 frame 마다의 sha256 을 적는다. 수는 없다.
  - Engineer 가 26절의 차례로 조각난 frame 을 골라 조각 수를 센다. 꼴은 `{"counts": [{"run", "set", "row", "step", "pieces_by_eye"}, ...]}` 다.
- Engineer 가 이 PNG 에서 천 (주황과 분홍) 의 조각 수를 눈으로 세어 file 로 남긴다. 꼴은 `{"counts": [{"row", "step", "pieces_by_eye"}, ...]}` 다.
- `vcheck` 는 A 와 B 의 눈 세기 file 이 있어야 돈다. C 의 file (`--human_c`) 이 없으면 통과하지 않는다 (26절).
  - PNG 의 sha 를 vsample.json 과 견준 뒤, closing 을 한 성분 수를 낸다.
  - A, B, C 의 모든 frame 이 눈 세기와 같으면 통과한다.
  - 넘지 못하면 json 에 표본마다 "code 가 많음" (A: closing 이 모자람) 과 "code 가 적음" (B: closing 이 지나침) 의 수를 적는다 (24절).

## 실행

```
tmux new -d -s pm-eval-e3 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh eval E3 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/eval.log'
bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh vframe F2b 0
bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh vsample
bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh vsample_c
bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh vcheck <눈 세기 A> <눈 세기 B> <눈 세기 C>
bash $DINO_WORK/results/ptc_mech/run_pm_eval.sh collect
```

- 평가는 RTX 3090 Ti 에서만 돈다. 다른 card 면 멈춘다.
- 발산한 run (`status.json`) 은 건너뛰고 `EVAL_<ROW>_s<seed>_DIVERGED` 를 쓴다.
- TRAIN_DONE 이 없으면 멈춘다.
- T1 의 행은 `SHA256SUMS_pm_t1` 을 확인한 뒤 돈다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_eval.py
```

학습한 run 의 값은 열지 않는다. 각 행의 seed 0 처음 weight 로 만든 run 을 쓴다. 학습 중이라 작게 만들었다 (set 마다 episode 둘, thread 넷).

- 1: 통과 file 이 그대로인지.
- 2: 성분 세기. 덩이 하나, 둘, 5 % 아래의 점, 대각선 접촉, 빈 mask. closing 이 2 px 틈을 메우고 8 px 틈은 두는지.
- 3: E3, F2a, E6 의 eval.
  - file 의 key 가 mid4 PT-C file 과 같은지.
  - meta 의 arm.
  - `z1/copy` (실제 frame 만) 가 C mid4 seed 0 file 의 같은 episode 와 같은지.
- 4: vframe 의 꼴, PNG, 거절.
- 5: vsample 이 수 없는 PNG 40 장과 json 을 쓰는지. vcheck 가 눈 세기 file 둘을 요구하는지. 같으면 통과하고, 하나가 다르면 실패하는지. 바뀐 PNG 를 거절하는지.
- 6: collect 와 auto_used.
- 7: runner 의 거절과 발산한 run 을 건너뛰는지.
