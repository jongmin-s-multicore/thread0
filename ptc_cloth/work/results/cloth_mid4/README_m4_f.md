# cloth mid4 후속: 평가, report, 영상 (Coder, 2026-12-07)

설계 `results/lab/design/20261207_cloth_mid4_followup/design.md` 의 3, 4, 5, 7.2, 8, 9, 13, 14절에 따라 만들었다. 이 file 은 새 run 의 값이 나오기 전에 썼다. M 은 2 판 (14.3, `SHA256SUMS_m4_m_v2`) 의 길을 쓴다.

통과한 file 은 고치지 않는다: `m4_eval.py`, `m4_report.py` (`SHA256SUMS_m4_stage2`), lc6_patch 의 `lc6p_eval.py`, video_tools 의 `vt_cloth.py`.

| file | 하는 일 |
|---|---|
| `m4_meval.py` | M 의 run-checkpoint 하나의 평가: 통과한 `lc6p_eval` 에 M 의 module 과 `m4_mmodel_v2.run_batch` |
| `m4_report_f.py` | C 와 M 의 seed 마다의 표시, D_way, D_form, H-big, H-mid4, H-share, 4절과 5.4 의 문장 |
| `m4_videos_f.py` | GT \| DINO-WM mid4 (B) \| M \| PT-C mid4 (C) |
| `run_m4_f_eval.sh` | Hardware 가 실행하는 차례: eval, report, videos |
| `tests/test_m4_f.py` | 시험 |

## 평가

- C seed 1, 2 는 통과한 `m4_eval.py` 로 돈다: `runs/cloth_mid4/eval/PTC_s<k>_e26..e30.npz`.
- M seed 0, 1, 2 는 `m4_meval.py` 로 돈다: `M_s<k>_e26..e30.npz`.
- key 는 PT-C file 과 같다: `px/roll/<set>`, `px/one/<set>`, `z1/<set>`, `z1/copy/<set>`, `roll_mean`, `one_mean`, video token. z1 은 PT-C-mid4 의 통계로 표준화한 공간이다 (14.4).
- 평가는 RTX 3090 Ti 에서만 돈다 (7.2). 다른 card 면 시작하지 않는다.
- C seed 0 과 기준 B 는 통과한 평가 file 을 다시 내지 않고 쓴다.
- 발산한 run (status.json) 은 건너뛴다. TRAIN_DONE 이 없는 run 이 있으면 멈춘다.

## report (`runs/cloth_mid4/report_f/m4f_values.json`, `m4f_tables.md`)

- 통과한 `m4_report.py` 의 양, gate, bootstrap, 표시를 그대로 import 해서 쓴다.
- bootstrap: 크기마다 `default_rng(0)` 의 뽑기 하나를 모든 행, 모든 seed 의 run-checkpoint 에 같게 쓴다 (13.1).
- 행은 seed 마다 C_s<k> 와 M_s<k> (checkpoint 다섯의 평균) 이다. 행을 읽는 조건은 넷이다:
  1. file 다섯이 있다;
  2. 발산하지 않았다;
  3. gate 를 넷 이상 넘는다;
  4. 기준 B 가 gate 를 넘는다.
  읽지 못하는 까닭은 "학습 발산", "끝나지 못함", "… 이 범위 안 gate 를 넘지 못함", "기준 행이 …" 중 하나로 적는다.
- 크기와 seed 마다 세 양과 표시를 낸다:
  - D_s = u(B) − u(C): 6.2 의 표시.
  - D_way = u(B) − u(M): 같은 규칙에 "M 이 덜 당긴다" 같은 말을 쓴다.
  - D_form = u(M) − u(C): 5.2 의 표시이고, seed 범위 조건이 없다.
  - rollout 이 판정의 양이다. one step 은 서술로 적는다.
- seed 마다 H-big (4.2), H-mid4 (앞 설계 6.3), H-share (5.3) 를 낸다. H-share 는 C 와 M 을 둘 다 읽을 때만 낸다.
- 문장:
  - 크기마다 C 의 세 seed 문장 (4.1, 읽지 않은 seed 를 빼면 4.3 의 꼴).
  - H-big 은 seed 1 과 2 로 4.2 의 표를 쓰고, seed 0 은 옆에 적는다.
  - H-mid4 와 H-share 의 세 seed 문장.
  - 5.4 의 말 (15절): H-share 문장이 "X (세 seed)", "X (세 seed 가운데 둘, seed k 는 가르지 못함)", "X (두 seed)" 이면 X 의 말이다. "seed 하나", "seed 사이에 다름", "가르지 못함" 이면 "PT-C 의 recipe 로 학습한 model" 이다.
- 서술: 반대쪽 표시 (5.3), 범위 안 다섯 크기의 ln(E1_M ÷ E1_B) 와 ln(E1_C ÷ E1_M).
- 확인:
  - V-complete.
  - V-card: C 와 M 의 모든 평가 file 이 RTX 3090 Ti 다. 학습 card 도 적는다.
  - V-seed 와 V-way-M 의 기록.
  - 13.1: C seed 0 의 D_s 구간과 표시가 통과한 report 의 값과 같다.
  - 입력이 바뀌지 않았다.

## 영상 (9절, `results/cloth_mid4/videos_followup`)

- 칸은 GT \| DINO-WM mid4 (B) \| M \| PT-C mid4 (C) 이고, label 은 영문이다.
- B 는 앞 영상과 같은 seed 다 (`videos_seed0/videos.json` 의 mid4_s2_e15).
- M 과 C 는 seed 1 의 61,170 step 이다. 둘 중 하나라도 seed 1 의 weight 나 평가 file 이 없으면 둘 다 seed 0 이다.
- episode 는 앞 설계 8절과 같다.
- file 이름에 seed 를 붙인다: 모든 mp4 와 png 가 `<stem>_Bs<b>_MCs<k>` 이고, videos.json 과 README.md 의 경로도 따라 바뀐다.

## 실행

```
tmux new -d -s m4f-eval 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh eval C1 M0 2>&1 | tee -a $DINO_WORK/runs/cloth_mid4/eval_f.log'
bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh report
bash $DINO_WORK/results/cloth_mid4/run_m4_f_eval.sh videos
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_f.py
```

1. 통과한 file 이 바뀌지 않았다. bash -n. sums.
2. m4_meval 을 CPU 에서 set 마다 2 episode 로 돌린다. M run 은 만든 것이다.
   - 17 set 모두 PT-C 의 key 가 있고 step 4–12 가 유한하다.
   - file 의 rollout 은 2 판의 길과 같고 1 판과 다르다.
3. 만든 eval folder 로 report 를 돌린다 (C seed 1 = seed 0 의 file, M seed 0 = C seed 0 의 file).
   - C seed 0 은 통과한 report 와 같다.
   - D_form 은 0 이라 "다르지 않다" 이고, D_way 의 표시는 D_s 의 것을 M 의 말로 바꾼 것이다.
   - H-share 는 5.3 의 규칙을 따른다.
   - 문장은 두 seed 꼴에 "뺀 seed: seed 2 (끝나지 못함)" 가 붙는다.
   - M seed 0 이 발산하면 "학습 발산" 이 된다.
4. 4.1, 4.3, 4.2, 5.3, 5.2, 5.4 의 규칙을 표의 모든 행으로 본다.
5. 영상 하나 (nine/ind row 0) 를 만든다. 칸, seed, 파일 이름, json 경로를 보고, seed 1 이 없을 때 seed 0 으로 가는지 본다.
6. 가짜 interpreter 로 run script 를 돌린다: card 규칙, 명령줄과 이름, 발산 건너뜀, TRAIN_DONE 필요, report 와 videos 명령.
