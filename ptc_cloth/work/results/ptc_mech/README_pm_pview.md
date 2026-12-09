# H-pview: p 가 천 크기의 두 번째 관측인가 (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_pview/design.md` 의 2–4, 6, 12 절이다. CPU 만 쓰고 학습은 없다.

| file | 하는 일 |
|---|---|
| `pm_pview.py` | prep (옮긴 frame 의 token 과 px, V-token, V-pos frame), fit (probe 다섯과 양, 확인, Q4), roll (3.5), video (6) |
| `run_pm_pview.sh` | prep → fit → roll (P 가 끝난 뒤) → video (tmux, 8G 상한, 하나씩) |
| `tests/test_pm_pview.py` | 시험 (값을 찍지 않음) |

## data (2, 12)

- model frame 은 raw 0, 5, …, 60 이다. 표준화는 C 의 mid4 통계 (29ad454f) 로 한다.
- p 는 lehami p_causal_last 를 frame t−3 … t 에 건 값 (PT-C 의 p) 이고, t = 3 … 12 다. 모든 입력이 frame 3–12 를 쓴다.
- 읽는 set 열하나:
  - 범위 안: nine/a060, a080, ind, a125, a160
  - 작은 쪽: nine/a040, nine/a026, ln1/a010
  - 큰 쪽: nine/a200, nine/a248, pr420/a420
  - set 마다 100 episode 다. token 은 LC6-patch 평가 token, Real px 는 counts.npz 다.
- 맞추는 episode:
  - mid4 학습 목록에서 a060, a080, a125, a160 마다 번호 차례 앞 100 개 (400) 다.
  - 옮기지 않은 token 은 mid4 cache 의 것이다.
  - 옮긴 frame 넷 (0, −16), (0, 16), (−16, 0), (16, 0) 은 dataset frame 을 lc_common.shift 로 옮겨 이 머신의 CPU 에서 cache 와 같은 token 길로 낸다.
  - px 는 frame 마다 다시 센다 (to_u8, cloth_size_eval2.objects). px < 6 인 frame 은 뺀다.
- V-token (12): 맞추는 episode 앞 다섯의 옮기지 않은 frame 65 장을 CPU 로 다시 내어 cache 와 견준다.
  - max|CPU − cache| ÷ max|cache| 가 1e-2 이하면 통과다.
  - 넘지 못하면 옮긴 frame 을 맞춤에 쓰지 않고, V-pos 는 "읽지 않음 (V-token)" 이다.
- V-pos frame: ln1/a010 100 episode 를 옮기지 않은 것과 위로 8, 16 px 옮긴 것 모두 CPU 로 낸다.

## probe (3)

- 입력 다섯:
  - (a): q 의 196 token 평균 (384)
  - (a2): q 를 펼쳐 주축 64 에 투영한 값
  - (b): p 를 주축 64 에 투영한 값
  - (c): ‖p_i‖ (196)
  - (d): (a2) 와 (b) 를 붙인 값 (128)
- q 와 p 의 주축은 맞추는 frame (옮긴 것 포함) 에서 따로 낸다.
  - 중심화한 data 의 subspace iteration 이다 (vector 80, default_rng(0) 시작, pass 여섯, Rayleigh–Ritz).
  - 마지막 pass 의 Ritz 값 변화를 적는다.
- probe 는 lehami_cloth lc_common.Ridge(alpha=1) 를 그대로 쓴다 (LeHami cloth measure 와 같음). px̂ = exp(probe) 다.
- 양:
  - P_X(s) = Σpx̂ ÷ Σpx (px ≥ 6 인 칸) 를 낸다.
  - R² 는 범위 안 다섯 set 을 합쳐 낸다.
  - d(s) 는 끝 크기 a060 / a160 과의 |ln(R_s ÷ R_edge)| 이다. R 은 frame 3–12 의 Real px 이다.
  - g 는 작은 쪽 ln P, 큰 쪽 −ln P 이고, u = g ÷ d 다.
  - D_qp = u_a2 − u_b, D_qd = u_a2 − u_d 다.
- bootstrap: 범위 밖 set 마다 default_rng(0) 으로 그 set 다음 끝 set 의 뽑기를 낸다 (m4_report.weights_pair 와 같은 차례). 10,000 번이고, 모든 입력에 같은 뽑기를 쓴다.
- 확인:
  - V-read: 범위 안 다섯 set 의 P_X 가 0.90–1.10.
  - V-pos: a010 을 위로 8, 16 px 옮긴 frame 의 |ln Σpx̂ 비| ≤ 0.10. 다시 센 px 가 달라진 episode 는 뺀다.
  - V-leak: 맞춤 (*_train) 과 읽는 set (lc_common.SETS 의 split) 의 (split, name) 이 겹치지 않는다.
  - V-p: 이 file 의 p 가 PT-C 평가 길 (lc6p_train.Standardize 와 lc_eval.p_causal_last) 의 p 와 bit 같다.
- 표시 (3.4, 4 의 marks) 는 이 code 가 내지 않는다. Analyst 의 봉인 읽기가 낸다.

## Q4 (4)

- f_i: frame 의 천 mask (eval_acwm_phys_quant.measure 의 cloth) 를 14 × 14 patch 로 나눈 평균이다.
  - 안: f ≥ 0.9
  - 가장자리: 0.1 < f < 0.9
  - 바깥: f ≤ 0.1
- E_in 은 가장자리 ÷ 안, E_out 은 가장자리 ÷ 바깥의 ‖p_i‖ 평균이다.
  - episode 마다 frame 3–12 의 평균을 낸다.
  - 안이나 가장자리 patch 가 없는 frame 은 빼고 그 수를 적는다.
- τ 는 옮기지 않은 맞춤 frame 의 ‖p_i‖ 의 90 분위다. n_τ 는 frame 마다 τ 를 넘는 patch 의 수다.
- 기울기와 R² 는 아홉 크기 set 의 ln(mean n_τ) 를 ln(mean px) 에 맞춰 낸다. mean n_τ < 1 인 set 은 뺀다.

## 출력

- `runs/ptc_mech/pview/`:
  - probe.npz, probe.json, q4.npz, q4.json: fit 이 끝에서 함께 쓴다.
  - rollout.npz, rollout.json: 3.5. P 의 저장 token 을 읽기만 하고, V-rerun v2 가 읽는 seed 만 쓴다.
  - video/: 6 의 PNG 열둘과 frames.json.
- `data_ssd/ptc_pview/`: prep 의 token 과 px, prep.json, probes.npz (주축과 ridge 계수).
- key 는 Analyst 에게 보낸 꼴이다.
  - json 의 values, D, q4 의 E_in_mean 등은 값이다.
  - marks 칸은 없다 (Analyst 가 낸다).

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview.py
```
