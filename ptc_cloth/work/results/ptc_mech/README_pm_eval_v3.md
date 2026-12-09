# PT-C mechanism: 평가 셋째 판, V-frame 의 눈 확인 frame (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` 32, 33절이다. Engineer 의 부탁과 Lab 의 차례를 따랐다. 통과한 `pm_eval.py`, `pm_eval_v2.py`, `run_pm_eval_v2.sh` 는 고치지 않았다.

| file | 하는 일 |
|---|---|
| `pm_eval_v3.py` | v2 를 import 하고 명령 셋을 더한다. v2 의 명령은 그대로 넘긴다 |
| `run_pm_eval_v3.sh` | run_pm_eval_v2.sh 에 pm_eval_v3.py 와 단계 `vframe_eye`, `eye_read` 를 더한 것 |
| `tests/test_pm_eval_v3.py` | 시험 |

## 더한 명령

- `vframe_eye` (GPU): run-checkpoint 하나의 눈 확인 frame 을 쓴다.
  - frame: 범위 안 1.00, 0.60, 1.60 배 (nine/ind, nine/a060, nine/a160) 의 row 0, step 6, 9, 12. model 의 rollout 과 같은 frame 의 Enc-Dec (실제 token 을 같은 decoder 로) 이다. checkpoint 하나에 PNG 18 장이다.
  - rollout 은 vframe 과 같은 길 (lc6p_eval 의 frame, action, 표준화, run_batch, 행의 setup) 이다. decoder 는 D_(번호 mod 2) 다.
  - mask, 성분 세기, 지표는 내지 않는다 (32절: 눈 확인만).
  - 출력: `runs/ptc_mech/vframe_eye/<ROW>_s<S>_e<NN>/<size>_row0_step<ss>_{model,encdec}.png` 와 `frames.json` (PNG 마다의 sha256, run 의 config 와 weight 의 sha256, decoder, card).
  - 지표 폴더 (`eval/`, `vframe/`) 안에는 쓰지 않는다.
- `eye_template` (CPU): 원하는 사람을 위한 빈 기록 (목록 꼴). 45 frame (checkpoint 26–30 × 세 크기 × step 6, 9, 12) 마다 `mark` (조각남 / 번짐 / 꼴을 지킴) 와 `real_two_pieces` (같은 frame 의 Enc-Dec 이 두 조각이면 true) 를 적는다. 다 적으면 `locked_utc` 를 쓰고 file 과 sha256 을 Lab 에 알린다.
- `eye_read` (CPU): 두 사람의 잠근 기록을 읽는다. 기록은 두 꼴을 받는다.
  - 목록 꼴 (eye_template 의 꼴).
  - 행 꼴: Analyst 의 `results/lab/analysis/ptc_mechanism/vframe_eye.json` 의 꼴 `{"<ROW>": {"locked_utc", "checkpoints": {"<ROW>_s<S>_eNN": {"pass", "frames": {"<size>_step<ss>": {"mark", "real_two_pieces"}}}}}}`. 기록에 적힌 "pass" 가 규칙으로 낸 값과 다르면 `stated_pass_differs` 에 적는다.
  - Engineer 의 기록은 `results/lab/shared/engineer/vframe_eye2_<ROW>_s<S>.json` 이다 (두 꼴 가운데 하나).
  - 32절: 세 episode 의 step 12 가운데 둘 이상이 조각남이나 번짐이면 그 checkpoint 는 넘지 못한다. Enc-Dec 이 두 조각인 frame 의 조각남은 세지 않는다.
  - 33절: 두 기록의 checkpoint 다섯의 통과가 모두 같으면 그 값을 쓰고, 하나라도 다르면 "읽지 못함 (두 눈 셈이 다름)" 이다. frame 마다 표시가 같은 몫은 서술로 적는다.
  - 행의 통과에는 G1–G3 도 있어야 한다 (여기서 보지 않음).

## 실행

```bash
# GPU (RTX 3090 Ti, 다른 card 는 멈춤): 다섯 checkpoint 의 frame 과 빈 기록 둘
tmux new -d -s pm-eye-f2a 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_eval_v3.sh vframe_eye F2a 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/eval.log'
# 두 기록이 잠긴 뒤 (CPU)
bash $DINO_WORK/results/ptc_mech/run_pm_eval_v3.sh eye_read F2a 0 <Engineer 의 기록> <Analyst 의 기록>
```

- 기록 자리 (33절, 두 사람은 서로의 file 을 열지 않는다): Engineer `results/lab/shared/engineer/vframe_eye2_<ROW>_s<S>.json`, Analyst `results/lab/analysis/ptc_mechanism/vframe_eye.json`.
- 끝 표시: `runs/ptc_mech/VFRAME_EYE_<ROW>_s<S>_DONE`. 결과: `runs/ptc_mech/vframe_eye/<ROW>_s<S>_eye.json`.
- 대상 행: F2a, F2b, T1q1, T1q8, T1p8, R1, R1b.

## 시험 (`tests/test_pm_eval_v3.py`, CPU)

- 통과 file 의 sha, v2 명령이 그대로 넘어감.
- 만든 R1 run (seed 0 의 처음 weight) 으로 vframe_eye: PNG 18 장, frames.json 의 sha 가 PNG 와 같음, model 과 Enc-Dec frame 이 다름, 두 번째는 거절, eval/ 안의 --out 은 거절.
- eye_template 45 frame. eye_read: 모두 꼴을 지킴, 행 꼴 (Analyst 의 file) 도 같게 읽음, 한 checkpoint 의 step 12 번짐 둘, 기록이 다름 (읽지 못함), Enc-Dec 이 두 조각인 조각남, 잠그지 않은 기록, 빠진 표시, 다른 행.
- runner: 모르는 행과 다른 card 는 멈춤, eye_read 가 결과 file 을 씀.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_eval_v3.py
```
