# Push Sand: rollout token 오차 (Coder2, 2026-12-08)

Lab 이 사용자의 물음 ((사용자 요청)) 에 답하려고 부탁했다. 판정 값을 본 뒤에 더한 서술 양이라 표시를 내지 않는다. 통과한 file 은 고치지 않았다.

| file | 하는 일 |
|---|---|
| `po_sand_zroll.py` | eval (한 행의 token 오차), report (표 json) |
| `run_po_sand_zroll.sh` | DINO-WM → PT-C checkpoint 다섯 → report |
| `tests/test_po_sand_zroll.py` | 시험 (값을 찍지 않음) |

## 양

PT-C 의 표준화 token 공간 (sand 통계) 에서 episode 와 step 마다 token 196, channel 384 의 평균 제곱 차를 낸다. 두 행의 단위가 같다.

- `zroll`: rollout 예측 − 실제, step 4–12 (PT-C 는 실제 frame 0–3 에서, DINO-WM 은 실제 frame 3 에서).
- `z1`: one step 예측 − 실제.
- `copy1`: 실제 k−1 − 실제 k. `copy3`: 실제 frame 3 − 실제 k (frame 3 을 그대로 두는 예측).

## 평가와 같은지의 확인

- rollout 호출과 episode, 정규화는 통과한 `po_sand_eval.py` 를 불러 그대로 쓴다. decoder 와 pixel 셈은 하지 않는다.
- 다시 낸 `z1` 과 `copy1` 이 저장 평가 npz (`sand/eval/<label>.npz`) 의 `z1`, `z1/copy` 와 모든 episode 와 step 에서 상대 1e-6 안이어야 한다. 아니면 아무것도 쓰지 않고 exit 3 이다. checkpoint, 통계 file, episode 이름도 같아야 한다.
- 이 때문에 평가와 같은 card, 같은 batch (10), 같은 thread (8) 로 돌린다.

## report (`zroll/values.json`)

- 행과 group (ind, ood) 마다 step 4–12 평균의 episode 평균: `zroll`, `z1`, `copy3`, `zroll / copy3`, step 별 `zroll`.
- PT-C 는 checkpoint 다섯의 episode 마다 평균이다.
- `PTC_minus_DINOWM_zroll`: episode 짝 bootstrap (`default_rng(0)`, 10,000 번, 95 %, ind 를 먼저 뽑는다).

## 실행 (Hardware, host0)

평가를 돌린 환경 변수를 그대로 쓴다 (`run_po_sand_eval_v2.sh` 와 같다. stub 을 썼으면 `PO_PY=py_with_stubs.sh`).

```
tmux new -d -s po-sand-zroll '<env> bash <code root>/results/ptc_other/run_po_sand_zroll.sh 0 2>&1 | tee -a <log>'
```

- host 에는 `SHA256SUMS_po_sand_zroll` 과 file 넷을 둔다. 저장 평가 npz 여섯이 `PO_RUNS/sand/eval/` 에 있어야 한다.
- 끝 표시 `sand/ZROLL_DONE`, 멈춤 `STOP_zroll_code`, `STOP_zroll_eval`, `STOP_zroll_check`, `STOP_zroll_report`.
- 3060 한 장에서 5 분 안팎이다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_other/tests/test_po_sand_zroll.py
```

1. sha256 과 bash -n.
2. 저장 평가를 episode 둘로 만든 뒤 두 행의 eval: 확인 통과, key 와 NaN 꼴, step 4 의 `zroll` = `z1` 과 `copy3` = `copy1` (rollout 첫 step 은 one step 이다).
3. 저장 `z1` 한 칸을 바꾸면 exit 3 이고 아무것도 쓰지 않는다. checkpoint sha 가 다르면 멈춘다.
4. report 가 따로 계산한 값 (평균, 비, step 별, 차와 bootstrap) 과 같다.
5. runner: 정상, 한 행 실패, 저장 npz 없음.
