# PT-C mechanism: E5 version 2, training tokens in a disk file (Coder, 2026-12-08)

E5 version 1 (`pm_e5.py`, `run_pm_e5.sh`, `SHA256SUMS_pm_train1` 470667ba, 통과) 는 2026-12-08T03:29Z 에 CUDA OOM 으로 멈췄다.

- B 의 명령은 학습 token 을 cuda:0 에 17.3 GB, pinned RAM 에 17.3 GB 둔다 (`--token_devices cuda:0,cpu`).
- E5 는 window 가 frame 다섯이라 step 이 GPU memory 를 더 쓴다. 그래서 token 17.3 GB 와 함께 들어가지 않았다.
- token 을 모두 RAM (34.1 GiB) 에 두는 것도 이 host 에 들어가지 않는다.

Lab 의 부탁 (2026-12-08) 으로 token 을 디스크의 float16 file 에 두고 page cache 로 읽는 판을 만들었다. 통과한 file 은 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_e5_mm.py` | `predictor_multi.encode_split` 하나를 디스크 판으로 바꿔 넣고 `predictor_multi.main` 을 그대로 부른다. V-mm |
| `run_pm_e5_mm.sh` | E5 학습 (GPU 1, RTX 3090) |
| `tests/test_pm_e5_mm.py` | 시험 |

## 바뀐 곳

- 학습은 `predictor_multi.py` 의 main 을 B 의 명령 그대로 쓴다. 명령은 version 1 의 `pm_e5.py cmd` 가 만든다.
  - batch, 정밀도 (TF32, bf16), window, seed, batch 차례는 바뀌지 않는다.
  - 바뀌는 함수는 `encode_split` 하나다.
- `disk_encode_split` 는 원래 함수와 같은 loop 를 돈다. 같은 DataLoader 와 Frames 를 쓰고, 학습 GPU 에서 256 개씩 `encoder(resize(...))` 를 부른 뒤 `.half()` 를 한다.
  - 결과를 `tokens/train_tokens.f16` (np.memmap, (frame, 196, 384) float16) 에 쓴다.
  - 그 file 을 읽기 전용 memmap 위의 CPU tensor 하나로 돌려준다.
- `predictor_multi.gather` 가 batch 마다 그 file 에서 frame 을 읽어 GPU 로 옮긴다. kernel 의 page cache 를 쓰고 pinned memory 는 쓰지 않는다.
  - 학습 token 은 GPU 에 두지 않는다.
  - `--token_devices` 는 쓰이지 않는다 (`tokens.json` 에 적힌다).
- validation token 은 전처럼 RAM 에 둔다 (3.6 GB).
- file 의 크기는 3,800 episode × 64 frame × 196 × 384 × 2 byte = 34.1 GiB 다. runner 는 file 이 다 되어 있지 않으면 40 GiB 의 빈 디스크를 요구한다.
- 다시 시작하면 file 을 다시 쓴다. 다만 `tokens.json` 이 같은 episode (이름, frame 수), 같은 slim, 같은 trainer sha 로 다 쓴 file 이라고 하면 그대로 쓴다.

## V-mm (값이 같은지)

- 학습을 시작할 때마다 학습 GPU 에서 확인한다. 원래의 `predictor_multi.encode_split` 를 처음 8 episode 에 돌린다 (장치 하나, 같은 encoder 와 같은 TF32 설정).
- 그 결과를 file 의 같은 episode 행과 견준다. 모든 frame 이 bit 같아야 한다.
- 그 episode 의 random frame 256 개를 두 저장에서 `predictor_multi.gather` 로 읽어도 bit 같아야 한다.
- 다르면 `tokens/V_MM_FAILED` 를 쓰고 멈춘다. 결과는 `tokens/v_mm.json` 이다.
- 같은 token 을 쓰므로 학습의 계산은 B 의 저장 방식일 때와 같다. token 이 놓인 자리만 다르다.

## 속도

- `predictor_multi.py` 의 bench (200 step) 는 file 에서 읽는 상태로 돈다. `train.log` 의 `{"bench_steps": ...}` 줄이 그 값이다.
- 견줄 값은 B 의 bench 다. B (history 1, token 이 GPU 와 RAM 에 있음) 는 31.45 step/s 였다 (`runs/lab/cloth_mid4_seeds03/train/out/train_s0.log`).
- E5 는 window 가 길어 file 이 아니어도 느려진다. 그래서 E5 의 bench 는 B 와 그대로 견주지 않고 함께 적는다.
- 학습 중에 page cache 가 file 을 다 담지 못하면 디스크에서 읽는다 (이 host 의 빈 RAM 은 34 GiB 남짓이다). 첫 epoch 와 뒤 epoch 의 `epoch_it_per_s` 를 log 에서 함께 본다.

```
tmux new -d -s pm-e5mm 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_e5_mm.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e5_mm/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_e5_mm.py
```

학습이 도는 동안 돌리므로 작게 만들었다. a060_train 의 실제 episode 둘 (128 frame) 과 B 의 slim config 의 DINOv2 encoder 를 CPU 에서 쓴다. torch thread 는 넷, DataLoader worker 는 없다.

- 1: 통과한 file 이 그대로인지.
- 2: 디스크 file 의 행이 `encode_split` 와 bit 같은지. tokens.json 과 V-mm.
- 3: gather 가 같은지.
- 4: 다시 부르면 file 을 다시 쓰지 않고 쓰는지.
- 5: episode 목록이 다르면 다시 쓰는지.
- 6: file 의 값 하나를 바꾸면 V-mm 이 멈추는지.
- 7: V-hist part 2 를 넘지 못한 cmd.json 을 거절하는지.
- 8: runner 가 다른 card 에서 멈추는지.
