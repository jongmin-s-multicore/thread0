# water_sim 측정 decoder (Coder2, 2026-12-09)

부탁은 Lab 이 했다. 설계 `results/lab/design/20261209_multi_amount/design.md` 의 1.4, 4.1, 19.2, 34–35절이다. sand 측정 decoder 와 같은 법이고, 통과한 `sand_sim/sand_prep.py` 의 dec 단계와 `sand_decoder.py` 를 고치지 않고 water 경로로 부른다.

| file | 하는 일 |
|---|---|
| `water_decoder.py` | `cache` (decoder split 의 token 과 frame), `train` |
| `run_water_decoder.sh` | 확인 → cache → 학습 (GPU 하나) |
| `tests/test_water_decoder.py` | 시험 (가짜 split, CPU) |

- data 는 water 의 `<a>_dec` split 일곱 (a050–a300, 양마다 150 episode) 만 쓴다. `sand_sim` 은 split 이름이 같으므로, record 에 `n_pour` 가 있는지와 cache 가 그 원본에서 만들어졌는지 (`metadata.pt` 의 sha256) 를 확인한다.
- 학습: cloth mid4 decoder 의 구조, loss, Adam lr 3e-4, 40,000 step, batch 64, 양을 고르게 뽑음. decoder 는 하나다.
- 경로는 `ma_eval_v2.py` 의 water 기본값이다: `MA_RAW` `data_ssd/water_sim`, `MA_STORE` `data_ssd/water_sim_train` (cache 는 그 아래 `dec/`), `MA_TRAIN` `train_runs/multi_amount`. `SAND_*` 는 읽지 않는다.
- 출력 `<MA_TRAIN>/water_decoder/`: `decoder.pt` (`lc6p_decoder.load_decoder` 로 읽는다), `train.json` (`env` water, `utc` 는 학습이 끝난 시각), `train_frames.json`, `DECODER_DONE`.
- V-decode 는 이 code 에 없다. `run_ma_eval_v7.sh encdec` (`MA_ENV=water`) 이 34절 문턱 (frame 마다 10 pixel 이하, 합의 상대 차 1e-3 이하) 으로 `runs/multi_amount/water/decoder/vdecode.json` 을 쓴다. 물 pixel 은 224 frame 의 (B−R > 40) & (B−G > 5) 다 (`gen_v5/water_env.water_mask` 와 같음, 시험 2).

## 실행 (Hardware)

water split 이 있는 host (host2, `$HOST_WORK/root/data_ssd/water_sim`) 에서, 생성이 끝난 뒤 (`runs/water_sim/gen_S_v2/GEN_DONE`, split 마다 `metadata.pt`) 돌린다.

```
CUDA_VISIBLE_DEVICES=<g> bash results/multi_amount/run_water_decoder.sh 2>&1 | tee -a runs/multi_amount/water_decoder.log
```

- sand decoder 는 host1 의 RTX 3060 에서 5 시간 27 분 걸렸다. 3090 Ti 의 cloth decoder 는 2 시간 4 분이었다.
- `repro/env.sh` 를 source 하지 않는 host 는 `WD_NO_ENV=1` 과 `WD_PY` 를 준다 (sand decoder 의 `SD_NO_ENV`, `SD_PY` 와 같다).
- 멈추면 `<MA_TRAIN>/water_decoder/STOP` 에 까닭을 적는다. cache 가 만들다 만 상태 (`DEC_DONE` 없이 `dec_tokens.npy` 가 있음) 면 옮긴 뒤 다시 돌린다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/multi_amount/tests/test_water_decoder.py
```
