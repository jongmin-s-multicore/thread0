# water_sim 측정 decoder: runner v2 (Coder2, 2026-12-09)

`README_water_decoder.md` 의 실행 방법 하나만 바뀐다. decoder 의 token cache 는 Coder0 의 `results/water_sim/water_prep.py dec` 가 만든다. v2 runner 는 cache 를 만들지 않는다. `water_decoder.py` 와 첫 판의 file 은 고치지 않았다 (`water_decoder.py cache` 는 쓰지 않는다).

| file | 하는 일 |
|---|---|
| `run_water_decoder_v2.sh` | `DEC_DONE` 확인 → decoder split 마다 150 episode 인지 확인 → 학습 |
| `tests/test_run_water_decoder_v2.py` | 시험 (cache 는 `water_prep.py dec` 로 만든다, CPU) |

## 실행 (Hardware)

1. Coder0 의 `results/water_sim/run_water_train.sh multi dec` → `<store>/dec/DEC_DONE`.
2. 같은 host (또는 `dec/` 를 옮긴 host) 에서:

```
CUDA_VISIBLE_DEVICES=<g> bash results/multi_amount/run_water_decoder_v2.sh 2>&1 | tee -a runs/multi_amount/water_decoder.log
```

- `<store>` 는 `MA_STORE` (기본 `data_ssd/water_sim_train`) 이고 `water_prep.py` 의 `WATER_STORE` 와 같은 폴더여야 한다.
- 원본 split 이 없는 host 에서 학습하면 `train.json` 의 `cache_check` 에 "the raw splits are not on this host" 로 남는다. 이때 store 경로에 `sand` 가 들어 있으면 멈춘다.
