# LC6-patch 영상 code (Coder, 2026-12-03)

LeHami 가 사용자의 요청 ("영상으로 뽑아줘") 으로 부탁했다. 판정에 쓰지 않는 그림이다. 통과한 LC6-patch file 과 LC 영상 code 는 고치지 않고 부른다. Engineer 의 확인 기준은 `results/lab/shared/engineer/20261203_lc6p_videos.md` (V1–V6) 이다.

- `lc6p_videos.py`: GT | DINO-WM all9-lr | PT-A | PT-B | PT-C, 224 px 씩.
  - episode 는 LC 영상의 규칙 (`make_cloth_videos.py` 의 SETS, ROWS) 을 따른다. nine/ind, ln1/a010, pr420/a420 의 row 0 과 50 으로, LC-long 영상과 같은 여섯이다.
  - PT-A, PT-B, PT-C 는 seed 0 의 e30 (step 61,170) 이다. rollout 은 `lc6p_eval` 과 같다. 실제 frame 0–3 을 쓰고 자기 출력으로 step 4–12 를 낸 뒤 tok × std + mean 으로 되돌린다.
  - DINO-WM 은 all9-lr seed 1 e30 이다 (all9-lr 은 seed 1, 2 만 있다). `lcfs_dino_eval.rollout_c4` 로 실제 frame 3 에서 step 4–12 를 내고, frame 0–3 은 encode_obs 다.
  - 모든 model 칸은 함께 쓰는 decoder 쌍으로 그린다. episode 번호 n 은 D_(n mod 2) 가 그린다.
  - 13 frame, 3 fps, 끝 frame 1 초, `half_speed/`, `grid.mp4`, 작은 label 이다. 테두리는 step 4–12 의 |ln 천 px 비| 평균이 가장 작은 칸이다. README 표에 그 값을 칸마다 적는다.
  - `videos.json` 에 확인 값을 적는다.
    - V3: GT 의 천 px 가 counts.npz 와 같은지.
    - V5: checkpoint 와 decoder 의 sha256.
    - V6: episode 와 model 마다 rollout 의 평균 token 이 저장된 평가 `roll_mean` 과 얼마나 다른지 (상대 최대) 와, 그린 px 가 저장된 px 와 다른 step 수. 이 실행의 device 도 적는다.
- `tests/test_videos.py`: 만든 weight 와 decoder 로 시험한다.

```bash
cd $DINO_WORK/thread0-clothsize && source repro/env.sh && CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/lc6_patch/lc6p_videos.py --threads 6
```

출력은 `results/lc6_patch/videos_seed0/` 이고, `videos.json` 이 있으면 멈춘다.

2026-12-03 시험 결과: 3/3 ok (`runs/solver_step_tests/test_lc6p_videos.log`).
