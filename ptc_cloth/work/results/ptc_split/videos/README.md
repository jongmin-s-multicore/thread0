# PT-C recipe split 영상 (Coder, 2026-12-05)

실험 영상 규칙 (사용자의 지시, Lab 2026-12-05) 에 따른 PT-C split 의 천 영상이다. Lab 이 판정을 봉인한 뒤 부탁했다. 판정에 쓰지 않는 그림이다. 만드는 법은 `results/video_tools/README.md` 에 있다.

- 칸: GT | DINO-WM all9-lr s1 e30 | PT-C s1 e30 | R-TF s1 e30 | R-TF-q s1 e30.
- seed 1 을 쓴다. H-p 를 읽은 seed 이고, 세 arm 이 모두 GPU 0 (RTX 3090 Ti) 에서 평가됐다 (Lab 의 말).
- 세 PT 칸은 통과한 `vt_cloth.PTRef` 에 model builder 를 주어 세운다. rollout 과 one step 은 저장 평가와 같은 `lc_eval.forward("lehami")` 다.

| 칸 | run | builder | 견주는 저장 평가 |
|---|---|---|---|
| PT-C | `train_runs/lc6_patch/PTC_s1` | `lc6p_models.build` | `runs/lc6_patch/eval/PTC_s1_e30.npz` |
| R-TF | `train_runs/ptc_split/PTTF_s1` | `rs_models.build` (TF) | `runs/ptc_split/eval/PTTF_s1_e30.npz` |
| R-TF-q | `train_runs/ptc_split/PTTFQ_s1` | `rs_models.build` (TFQ, q 만) | `runs/ptc_split/eval/PTTFQ_s1_e30.npz` |

- run 의 config 에 적힌 seed 와 arm 이 맞지 않으면 멈춘다. 저장 평가 file 의 이름이 run 의 label 과 다를 때도 멈춘다.
- 확인 (vt_cloth 의 꼴):
  - rollout: roll_mean 의 상대 차, px/roll 과 다른 step 수.
  - one step: z1 의 step 4–12 합 (상대 1e-3), px/one 과 다른 step 수.
- episode 는 다른 영상과 같은 여덟이다. 판은 `rollout/` 과 `onestep/` 이고 (onestep 의 둘째 줄은 변화 그림), 각 `png/` 에 step 4, 8, 12 를 둔다.

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_split/videos/rs_videos.py --threads 8
```

## 시험

`tests/test_rs_videos.py` 는 실제 seed 1 checkpoint 와 저장 평가로 nine/ind 0번 episode 하나만 그린다 (CPU). 2026-12-05 에 2/2 가 지났다.

1. 세 PT 칸이 각자의 builder 로 선다.
   - record 에 arm, seed 1, epoch 30, weights sha 가 있다.
   - R-TF-q 의 predictor 는 q 만 받는 `QPredictor` 다.
   - 다른 seed 의 run 이나 다른 label 의 저장 file 을 주면 멈춘다.
2. 영상 하나를 만든다.
   - 칸의 차례가 맞다.
   - one step 은 네 칸 모두 통과한다.
   - rollout roll_mean 의 상대 차가 1e-4 보다 작다.
   - PT 칸의 frame 0–3 은 실제 token 이다.
   - PNG 6 장이 배열과 같다.
   - 덮어쓰지 않는다.

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python3 $DINO_WORK/results/lab/shared/coder/run_test_clean.py -- python -I $DINO_WORK/results/ptc_split/videos/tests/test_rs_videos.py
```

Sums: `SHA256SUMS`.
