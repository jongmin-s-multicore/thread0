# sand_sim 의 PT-C-TF 행: teacher forcing 학습 (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_multi_amount/design.md` 38절 (afe88015). 행 둘: PT-C-TF multi (0.75, 1.0, 1.5), PT-C-TF single (1.0), seed 0.

| file | 하는 일 |
|---|---|
| `sand_train_tf.py` | train, bench, info, V-tf, V-pair |
| `run_sand_train_tf.sh` | 한 행: info, V-tf, bench, 학습, V-pair |
| `tests/test_sand_train_tf.py` | 시험 (CPU, 작은 가짜 data) |

## 방법

- cloth 의 R1 과 같은 길이다. 통과한 `results/ptc_split/rs_train.py` 와 `rs_models.py` 를 고치지 않고, `sand_train.swap(row)` (그 행의 cache, token 통계, action, action 폭 15) 뒤에 부른다.
- frame k = 4–10 마다 실제 frame k − 1 의 q 와 실제 frame k − 4 … k − 1 의 causal SG 인 p 를 넣어 frame k 의 (q, p) 를 맞춘다. 항과 무게는 PT-C 와 같다.
- network 는 PT-C 의 것 (`lc6p_models.build("PT", "C", seed)`) 이라 parameter 수, 처음 weight, batch 차례가 같은 seed 의 sand PT-C 와 같다.
- clip 13, 61,170 step, batch 8, lr, warmup, fp32, checkpoint 다섯은 sand PT-C 와 같다.
- `config.json` 은 arm "TF" 이고 행 이름과 code 의 sha256 이 더 적힌다.

## 확인

| 이름 | 무엇 | 언제 |
|---|---|---|
| info | 처음 weight 가 PT-C 의 같은 seed 와 모든 tensor 에서 같음 | 학습 전, CPU |
| V-tf | 실제 batch 에서 첫 predictor 입력이 PT-C 의 loss 와 같고, frame 5 부터 실제 frame 을 넣음. 앞 7 frame (frame 4 의 한 step) 의 q, p 항이 두 loss 에서 bit 같음 (38.2 의 V-pair-TF 둘째 줄) | 학습 전, CPU |
| V-pair | `config.json` 이 짝 PT-C 와 arm, split_arm, row, momentum_weight, code_sha256, 시각, card, host 만 다름. 처음 weight 의 sha 가 같음. `sand_inputs.json` 이 utc 와 code sha 만 다름 | config.json 이 생기자마자. 실패하면 학습을 멈춘다 |

- momentum_weight 는 두 run 에서 같은 값이다 (허용 목록에는 cloth R1 과 같게 두었다).

## 실행

```
run_sand_train_tf.sh <single|multi> [seed]
tmux new -d -s sand-ptctf-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train_tf.sh multi 0 2>&1 | tee -a <log>'
```

- 환경 변수와 cwd 는 `run_sand_train.sh` 와 같다.
- 입력: 짝 PT-C 를 학습한 `SAND_STORE` 의 `<row>/{cache, token_stats.npz, sand_actions.h5, sand_actions.json}` 를 그대로 쓴다. cache 를 다시 만들면 `index.json` 의 sha 가 달라져 V-pair 가 실패한다.
- 짝 PT-C 의 `config.json` 과 `sand_inputs.json` 이 `train_runs/multi_amount/PTC_sand_<row>_s<seed>/` 에 있어야 한다. 다른 곳의 사본이면 `SS_PTC_REF=<폴더>` 를 준다.
- `results/ptc_split/{rs_train.py, rs_models.py, SHA256SUMS}` 가 host 에 있어야 한다.
- 출력: `train_runs/multi_amount/PTCTF_sand_<row>_s<seed>/`, marker `runs/sand_sim/train/<row>_ptctf_{DONE,FAILED,DIVERGED}` (seed 0 이 아니면 `<row>_ptctf_s<seed>_*`), 확인 file `runs/sand_sim/train_tf/<row>_s<seed>/{info,v_tf,bench,v_pair}.json`.
- 평가는 PT-C 와 같은 rollout 이다. model 은 `rs_models.build("PT", "TF", None)` 로 만든다.
- V-frame 은 쓰지 않는다 (38.2).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/tests/test_sand_train_tf.py
```
