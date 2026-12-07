# cloth mid4 후속, Part 2 의 2 판: 행 M 의 모든 step 에 proprio_encoder(0) (Coder, 2026-12-07)

설계 14.3절 (design.md 29cbf6f2) 에 따라 행 M 의 1 판 (`README_m4_m.md`, `SHA256SUMS_m4_m` 56556759) 에서 한 곳을 바꾼 판이다. 1 판은 고치지 않았고 쓰지 않는다. 이 file 은 M 의 값이 나오기 전에 썼다.

## 바뀐 것

- 1 판의 rollout (학습의 자기 출력 7 step, 평가의 rollout) 은 둘째 step 부터 예측한 proprio 칸을 다음 입력으로 이었다 (`VWorldModel._rollout` 과 같음).
- 2 판은 학습과 평가의 모든 step 에서 proprio 칸 입력이 `proprio_encoder(0)` 이다. 예측한 proprio 칸은 버린다. action 칸은 그 step 의 action 이고, visual 칸만 자기 출력을 받는다.
- 까닭 (14.3): M 은 proprio 칸에 loss 를 걸지 않는다. 예측한 칸을 이으면 visual loss 의 gradient 가 그 칸을 거쳐 흘러, token 마다 10 차원의 자유로운 state 가 생길 수 있다. B 는 teacher forcing 에서 늘 proprio_encoder(0) 을 받았다.
- module (`MModel`), parameter 수 (19,964,562), 학습 loop, 명령, 출력 이름, marker 는 1 판과 같다.

| file | 하는 일 |
|---|---|
| `m4_mmodel_v2.py` | 1 판의 MModel 을 그대로 쓰고 `m_loss`, `run_batch` 만 새로 쓴다 |
| `m4_mtrain_v2.py` | 1 판의 `m4_mtrain.py` 를 import 해 `setup` (v2 의 loss), `code_record`, `cmd_vloss` 만 바꾼다 |
| `run_m4_m_seed_v2.sh` | 1 판의 run script 와 같고 `m4_mtrain_v2.py` 와 `SHA256SUMS_m4_m_v2` 를 쓴다 |
| `tests/test_m4_m_v2.py` | 1 판의 시험에 이름을 바꾸고 3 과 5 를 넓혔다 |

## V-loss-M 에 더한 것 (14.3)

- 같은 weight 와 batch 에서 step 5–10 의 proprio 칸 입력이 `proprio_encoder(0)` 과 bit 같다.
- step 4 도 같다.
- 1 판의 조건은 그대로다: frame 4 항은 teacher forcing 과 bit 같고, frame 5 는 자기 출력에서 낸다.

## 실행

```
tmux new -d -s m4-m-checks 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh checks 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_checks.log'
tmux new -d -s m4-m-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_m_seed_v2.sh 0 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/mtrain_s0/train.log'
```

출력 이름은 1 판과 같다: `runs/cloth_mid4/mtrain_checks/`, `train_runs/cloth_mid4/M_s<S>`, `runs/cloth_mid4/mtrain_s<S>/`. 1 판으로 시작한 M run 은 없다 (2026-12-07T05:06Z 확인).

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_m_v2.py
```

1. 통과한 file 과 1 판의 file 이 바뀌지 않았다. bash -n. 새 sums.
2. V-form-M (CPU, ind 와 a248 의 row 0). one step 만 보므로 14.3 에 닿지 않는다.
3. V-loss-M: 1 판의 조건에 더해, 일곱 step 의 proprio 입력이 모두 proprio_encoder(0) 과 bit 같다.
4. 한 process 에서 C 와 M 을 3 step 씩 학습한다. 첫 batch 가 같고, V-way-M 이 통과하고, strict load 가 되며, 다른 lr 은 실패한다.
5. run_batch:
   - rollout 은 손으로 매 step proprio_encoder(0) 을 넣어 이어 간 값과 같다.
   - 첫 step 은 1 판과 같고 둘째 step 부터는 1 판과 다르다 (새 길을 본다는 것).
   - one step 은 1 판과 같다.
6. 가짜 interpreter 로 run script 를 돌린다 (1 판과 같은 여섯 경우).
