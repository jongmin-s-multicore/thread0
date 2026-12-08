# PT-C mechanism: training of F2a and F2b (Coder, 2026-12-08)

설계 `results/lab/design/20261208_ptc_mechanism/design.md` (9e5a33c5) 14.3, 14.5, 14.6 의 두 GPU 행 F2a, F2b 의 학습 code 다.

- 두 행 모두 PT-B 에 속도에 의존하는 힘을 더한다. 학습 방식은 C 와 같다.
- 차례 (14.5): GPU 0 은 E3 → F2b → E6, GPU 1 은 E5 → F2a → E4 다.

통과한 file 은 고치지 않는다. 쓰는 통과 file 은 다음과 같다.

- `results/lehami_diss/dh_models.py`: `v_and_core` 와 leapfrog 줄의 바탕.
- `results/lc6_patch/lc6p_models.py`, `lc6p_train.py`.
- `results/cloth_mid4/m4_train.py`: mid4 입력.
- LeHami 의 `ham_flow.py`.

| file | 하는 일 |
|---|---|
| `pm_f2.py` | model, 학습, bench, info, V-reduce-F2, V-gamma, V-one-change |
| `run_pm_f2.sh` | F2a (GPU 1, RTX 3090) 나 F2b (GPU 0, RTX 3090 Ti) 의 학습 |
| `tests/test_pm_f2.py` | 시험 |

## Model

`lc6p_models.build("PT", "B", seed)` 를 먼저 부른다. 그래서 PT-B 의 모든 parameter 가 같은 seed 의 PT-B 와 bit 같다. 그 뒤에 head 를 만들고, predictor 의 class 를 `F2Predictor` 로 바꾼다.

PT-B 의 leapfrog 의 두 kick 에, 그 kick 자리의 (q, p) 로 낸 힘 f 를 더한다. 속도에 의존하는 힘이라 명시적 적분이고, symplectic 이 아니다.

```
p_half = p - ½ dt (∂V/∂q(q) - f(q, p))
q'     = q + dt ∂K/∂p(p_half)
p'     = p_half - ½ dt (∂V/∂q(q') - f(q', p_half))
```

f 는 token 마다 384 차원이다. h_i 는 그 q 에서 V 의 transformer 가 낸 출력 token i (394) 다.

- F2a: f_i = MLP([h_i, p_i]). 꼴은 Linear(778, 1024) → tanh → Linear(1024, 384) 다.
  - 마지막 Linear 의 weight 와 bias 는 처음에 0 이다.
  - 첫 Linear 는 torch 의 기본 초기화이고, PT-B 의 parameter 뒤에 뽑는다.
- F2b: f_i = g_i − Γ_i[v_i, v_i].
  - v_i = ∂K/∂p_i (PT-B 의 이차 T 의 속도) 이고, autograd 로 낸다.
  - g_i = Linear(394, 384)(h_i).
  - Γ_i[v, v] = C_i · (W v)². W = Linear(384, 64, bias 없음) 는 모든 token 이 함께 쓴다. (W v)² 는 성분마다의 제곱 (64) 이다. C_i = Linear(394, 384 × 64)(h_i) 를 384 × 64 행렬로 쓴다.
  - g 와 C 는 처음에 0 이다.
  - W 는 torch 의 기본 초기화다. W 가 0 이면 (W v)² 가 0 이라 C 에 gradient 가 가지 않는다. 설계에 W 의 처음 값이 적혀 있지 않아 이렇게 정했다 (Designer 에게 알림).
- head 가 0 이면 f = 0 이다. 그래서 step 이 PT-B 와 bit 같다 (V-reduce-F2).

parameter 수 (seed 0, 값 전에 알림):

| 행 | parameter | PT-B 에 더한 수 |
|---|---|---|
| PT-B | 19,618,917 | – |
| F2a | 20,810,213 | 1,191,296 |
| F2b | 29,502,693 | 9,883,776 |

### collision D-F 의 f 와 다른 곳 (14.3 의 부탁)

`results/phyworld_collision/cl_force.py` 의 D-F 와 견주면 다음과 같다.

- D-F 의 f 는 −∂V/∂q 를 대신한다 (D-F 에는 V 가 없다). F2a 의 f 는 −∂V/∂q 에 더해진다 (V 가 남는다).
- 입력이 다르다.
  - D-F 는 [q, p, u] 다. 벡터 하나 (latent 96) 의 전체 상태다.
  - F2a 는 token 마다 [h_i, p_i] 다. h_i 는 V 의 transformer 출력이라, attention 으로 다른 token 과 action embedding 을 이미 담는다. p_i 는 그 token 의 p 다.
- 폭과 깊이가 다르다.
  - D-F 는 hidden 1024 의 3 층 (tanh 둘) 이고, 출력 층에 bias 가 없다.
  - F2a 는 778 → 1024 → 384 의 2 층 (tanh 하나) 이고, 출력 층에 bias 가 있다.
- 처음 weight 가 다르다. D-F 의 f 는 기본 초기화 (0 이 아님) 다. F2a 는 마지막 층이 0 이라 처음 f 가 0 이다.
- kick 의 자리와 부호는 같다. 첫 kick 은 (q, p), 둘째 kick 은 (q', p_half) 에서 f 를 내고, p 를 f 쪽으로 민다.

## 학습

`lc6p_train` 을 C 와 같이 쓴다.

- 입력과 loss: `m4_train.swap` 의 mid4 목록, clip 13, 자기 출력 7 step, `lh_common.lehami_loss` 의 q 와 p 항.
- 학습 설정: 61,170 step, batch 8, AdamW lr 5e-5 wd 1e-3 (parameter group 하나), warm-up 뒤 cosine, clip 1.0, fp32.
- 저장과 멈춤: checkpoint 다섯, NONFINITE 에서 멈춤, `--resume`.
- `config.json` 에는 행, head, 그리고 `dh_models.py`, `m4_train.py`, `pm_f2.py` 의 sha256 이 더 적힌다.
- V-one-change: 학습이 config.json 을 쓰면 곧 C mid4 의 같은 seed 와 견준다.
  - 다를 수 있는 key 는 arm, parameters, code_sha256, row, head, 시각과 card 의 key 다.
  - shared tensor (action embedding 과 core) 는 같아야 한다. lc6p_models 는 seed 의 모든 arm 에서 이 둘을 먼저 만든다.
  - 통과하지 못하면 학습을 멈춘다.
- bench 가 24 시간을 넘으면 (설계 14.5) `F2_OVERTIME` 을 쓰고 학습을 시작하지 않는다. batch 는 바꾸지 않는다. Lab 이 정하기 전에는 다시 시작해도 기다린다.
- 발산은 다시 돌리지 않는다 (14.3: gate 를 넘지 못함). `status.json` 과 `F2_DIVERGED` 를 쓴다.

```
tmux new -d -s pm-f2b-s0 'CUDA_VISIBLE_DEVICES=0 bash $DINO_WORK/results/ptc_mech/run_pm_f2.sh F2b 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/f2b_s0/train.log'
tmux new -d -s pm-f2a-s0 'CUDA_VISIBLE_DEVICES=1 bash $DINO_WORK/results/ptc_mech/run_pm_f2.sh F2a 0 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/f2a_s0/train.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f2.py
```

- 1: 통과한 file 이 그대로인지.
- 2: info. PT-B 부분이 bit 같은지, head 가 0 인지, 더한 parameter 수.
- 3: V-reduce-F2. head 가 0 이면 PT-B 와 bit 같고 `dh_models.step` (힘 없음) 과도 같다. head 가 random 이면 다르다.
- 4: V-gamma. Γ[2v] = 4 Γ[v] 이고, f 의 p 의존은 Γ 를 거쳐서만 있다.
- 5: 행마다 CPU 에서 3 step 학습한다. config, 유한한 log, head 의 0 이던 tensor 가 움직이는지 (gradient 가 닿음), V-one-change 를 본다.
- 6: torch.no_grad 아래 (평가) 의 step 이 gradient 를 켠 step 과 같은지.
- 7: script 가 다른 card 에서 멈추는지 (F2a 는 3090 Ti 를, F2b 는 3090 을 거절), 24 시간 넘는 bench 에서 학습하지 않는지.
