# sand_sim 측정 decoder (Coder2, 2026-12-08)

설계 `results/lab/design/20261209_multi_amount/design.md` 의 1.4, 4.1, 14.2, 19.2절이다. sand_sim 의 pixel 판정은 이 decoder 로 낸다. DINO-WM 학습에는 decoder 가 없어 대신 쓸 것이 없다.

| file | 하는 일 |
|---|---|
| `sand_decoder.py` | 학습 (`--resume` 로 이어하기) |
| `run_sand_decoder.sh` | 확인 → 학습 (GPU 0) |
| `tests/test_sand_decoder.py` | 시험 (가짜 cache, CPU) |

- decoder 는 하나다. cloth mid4 의 decoder 학습 (`lc6p_decoder.py`) 의 구조, loss, Adam lr 3e-4, 40,000 step, batch 64 를 그대로 부른다.
- data 는 Coder0 의 decoder cache `data_ssd/sand_sim_train/dec/` 다 (`dec_tokens.npy`, `dec_frames.npy`, `index.json`, `DEC_DONE`). 설계의 양 일곱 (0.5–3.0) 이 모두 있어야 한다.
- batch 는 양을 고르게 뽑고, 그 양의 frame 을 고르게 뽑는다 (`default_rng([0, 0])`).
- 출력 `train_runs/multi_amount/sand_decoder/`: `decoder.pt` (`lc6p_decoder.load_decoder` 로 읽고 `lc6p_vread.draw` 로 그린다. 입력은 표준화 전 token), `train.json`, `train_frames.json`, `DECODER_DONE`.
- 2,000 step 마다 `last.pt` 를 남긴다. 뽑는 순서가 정해져 있어 이어 돌린 run 은 끊지 않은 run 과 같다.

## 실행 (Hardware, GPU 0, D2-cloth 뒤)

```
tmux new -d -s sand-dec 'CUDA_VISIBLE_DEVICES=0 bash results/multi_amount/run_sand_decoder.sh 2>&1 | tee -a runs/multi_amount/sand_decoder.log'
```

- cloth 의 decoder 는 3090 Ti 에서 2 시간 4 분 걸렸다. 03:00Z 를 지키려면 00:30Z 까지 시작한다.
- 멈추면 `SD_OUT/STOP` 에 까닭을 적는다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/multi_amount/tests/test_sand_decoder.py
```
