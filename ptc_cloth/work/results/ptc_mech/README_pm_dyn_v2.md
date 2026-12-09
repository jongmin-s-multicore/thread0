# PT-C 의 학습된 동역학 진단, 둘째 판 (Coder1, 2026-12-08)

`pm_dyn.py` (SHA256SUMS_pm_dyn 3833a3c3, Engineer V 통과, 고치지 않음) 의 둘째 판이다. Designer 의 고침 (2026-12-08 ~13:25Z) 을 따른다: 계획 3절의 뜻은 같은 frame 의 속도끼리 견주는 것이다.

| 새 file | 바뀐 것 |
|---|---|
| `pm_dyn_v2.py` | p_int 의 정의, p_in 의 기록, 출력 폴더 `runs/ptc_mech/dyn_v2` |
| `run_pm_dyn_v2.sh` | pm_dyn_v2.py 를 부르고, SHA256SUMS_pm_dyn_v2 를 확인 |
| `tests/test_pm_dyn_v2.py` | 첫 판의 시험에 아래 확인을 더함 |

- p_int(f): frame f 를 낸 step 의 출력 p′ = p + dp, 곧 f 에서의 model 의 p state 다. open-loop 과 teacher-forced 모두 같다. 이것을 f 의 v_pred, v_GT 와 견주고, 비례 맞춤 (v_pred ≈ c · p_int) 에도 쓴다.
- p_in(f): frame f 를 내는 step 에 들어간 p (f−1 의 속도, 첫 판의 p_int) 다. f−1 의 v_GT (= p_causal_last(x_{f−4 … f−1})) 와 견준 cos 와 크기의 비를 서술로 둔다 (summary 의 `p_in-v_GT_prev`, 같은 문턱).
- npz 에 `e1/<ol|tf>/<set>/{npin, nvgprev, dpinvgprev}` 가 더해지고, `vsum` 의 마지막 축이 넷 (|p_int|, |v_pred|, |v_GT|, |p_in|) 이 된다.
- pers0 의 p_int 는 0 을 넣은 step 이 낸 p′ (= dp) 다.
- 그 밖 (조건, 확인, E3, E4, E5, summary 의 다른 양) 은 첫 판과 같다. README_pm_dyn.md 를 본다.

## 실행 (Hardware)

```bash
tmux new -d -s pm-dyn 'cd <root>/thread0-clothsize && source repro/env.sh && bash <root>/results/ptc_mech/run_pm_dyn_v2.sh 2>&1 | tee -a <root>/runs/ptc_mech/dyn_v2/run.log'
```

## 시험

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python -I results/ptc_mech/tests/test_pm_dyn_v2.py
```

첫 판의 시험 모두에 더해, 시험 안의 따로 쓴 loop 로 다음이 bit 같은지 본다.

- open-loop 의 ‖p_int‖ 가 step 의 출력 p′ 이다.
- ‖p_in‖ 이 들어간 p 이다.
- teacher-forced 의 ‖p_int‖ 가 TF step 의 p′ 이다.
- ‖v_GT(f−1)‖ 가 위의 정의와 같다.
- 비례 맞춤의 합 (Σ v_pred·p′, Σ‖p′‖²) 이 상대 1e-9 안이다.
