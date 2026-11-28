# K0: projector 앞 encoder 출력의 readout

규칙은 `notes/lehami.md` 의 'K0' 절 (판정 규칙 1-5, 규칙 보충 둘, 가설을 읽는 방식) 이다. 값은 `k0_readout.py` 의 출력이고 이 표는 `k0_table.py` 가 만든다. G1 은 fast 평균 ≥ 4.7 이고 fast slope ≥ 0.7, S 는 ID slope ≥ 0.8 이다 (점 추정). 속도는 report_lehami.summarize 의 실제 frame 칸 (frame 4-12 의 평균, 단위 속도/초) 이다. ID, slow, fast 의 참값은 2.50, 0.40, 5.25 이다.

## 장치와 입력

| checkpoint | host | GPU | torch | fit video | eval video | protocol | weights sha256 | seconds |
|---|---|---|---|---|---|---|---|---|
| A0 | ubuntu | NVIDIA GeForce RTX 3090 | 2.14.1+cu130 | 3000 | 1056 | full | a1f483b6f920f7e7 | 461 |
| B0 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | 5fb44149ef242f5e | 458 |
| C0 | ubuntu | NVIDIA GeForce RTX 3090 | 2.14.1+cu130 | 3000 | 1056 | full | c63e36a5796dfc47 | 376 |
| A1 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | ce6d3259ee4e5779 | 349 |
| B1 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | 71c7c8aeb9709ffb | 209 |
| C1 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | 0217bfcfd7f5ebc4 | 141 |
| run1 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | de96404d0f0642f3 | 142 |
| run2 | ubuntu | NVIDIA GeForce RTX 3090 Ti | 2.14.1+cu130 | 3000 | 1056 | full | 29f89ed34f3f211a | 141 |
| run3 | ubuntu | NVIDIA GeForce RTX 3090 | 2.14.1+cu130 | 3000 | 1056 | full | 9c00f2a22c283024 | 207 |

## 값: checkpoint × feature

x R2, y R2 는 ID fit video 의 held-out video 에서 잰 xy_mlp 의 R2, r R2 는 r_ridge 의 R2 이다. q 는 LH-P 의 projector 출력 (96 차원), LeWM 은 embedding (projector 출력, 192 차원), CLS 는 projector 앞의 encoder 출력 (192 차원) 이다.

| checkpoint | feature | dim | x R2 | y R2 | r R2 | fast mean | fast slope | ID mean | ID slope | slow mean | G1 | S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | CLS | 192 | 0.773 | 0.695 | 1.000 | 4.145 | 0.031 | 2.173 | 0.781 | 0.719 | FAIL | FAIL |
| A0 | q | 96 | 0.576 | 0.474 | 0.999 | 3.175 | -0.162 | 2.045 | 0.700 | 0.754 | FAIL | FAIL |
| B0 | CLS | 192 | 0.861 | 0.986 | 1.000 | 4.916 | 0.957 | 2.448 | 0.378 | 1.588 | pass | FAIL |
| B0 | q | 96 | 0.843 | 0.975 | 0.998 | 4.624 | 1.066 | 2.499 | 0.410 | 1.362 | FAIL | FAIL |
| C0 | CLS | 192 | 0.856 | 0.998 | 1.000 | 5.038 | 1.251 | 2.362 | 0.353 | 1.524 | pass | FAIL |
| C0 | q | 96 | 0.808 | 0.997 | 0.999 | 4.901 | 1.425 | 2.453 | 0.275 | 1.258 | pass | FAIL |
| A1 | CLS | 192 | 0.888 | 0.899 | 1.000 | 4.786 | 0.422 | 2.364 | 0.703 | 0.955 | FAIL | FAIL |
| A1 | q | 96 | 0.759 | 0.797 | 0.998 | 4.624 | 0.319 | 2.662 | 0.732 | 1.096 | FAIL | FAIL |
| B1 | CLS | 192 | 0.874 | 0.985 | 1.000 | 4.036 | 0.342 | 2.408 | 0.542 | 1.576 | FAIL | FAIL |
| B1 | q | 96 | 0.862 | 0.983 | 0.999 | 4.261 | 0.528 | 2.559 | 0.523 | 1.311 | FAIL | FAIL |
| C1 | CLS | 192 | 0.872 | 0.998 | 1.000 | 5.078 | 1.244 | 2.431 | 0.352 | 1.526 | pass | FAIL |
| C1 | q | 96 | 0.822 | 0.997 | 0.999 | 4.795 | 1.701 | 2.493 | 0.320 | 1.658 | pass | FAIL |
| run1 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.238 | 0.957 | 2.494 | 0.990 | 0.508 | pass | pass |
| run1 | embedding | 192 | 1.000 | 1.000 | 0.991 | 5.240 | 0.899 | 2.490 | 0.994 | 0.520 | pass | pass |
| run2 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.239 | 0.976 | 2.490 | 0.987 | 0.436 | pass | pass |
| run2 | embedding | 192 | 1.000 | 1.000 | 0.996 | 5.210 | 0.927 | 2.503 | 1.002 | 0.533 | pass | pass |
| run3 | CLS | 192 | 1.000 | 1.000 | 0.999 | 5.245 | 0.933 | 2.490 | 0.996 | 0.471 | pass | pass |
| run3 | embedding | 192 | 1.000 | 1.000 | 0.993 | 5.193 | 0.847 | 2.517 | 0.996 | 0.433 | pass | pass |

## 규칙 1: 다시 읽은 q 와 LH-P 평가 file 의 저장값

같은 weights 에서 K0 가 다시 읽은 q (LeWM 은 embedding) 를 저장된 평가 file 과 견준다. 통과 조건은 셋이다. 실제 frame 의 feature array 가 저장된 float16 array 와 모든 칸에서 float16 한 칸 안이다. fast 평균, fast slope, ID 평균, ID slope, r_ridge 의 held-out R2, xy_mlp 의 held-out R2 (x, y) 가 저장값과 0.01 안이다. GPU 종류가 저장된 평가와 같다. 통과하지 못한 checkpoint 는 그 checkpoint 만 자리를 정하지 않고 값만 적는다. LeWM 에도 같게 건다. 저장된 emb_fit 과 다시 읽은 값의 차, slow 평균, xy_ridge 의 R2, xy_cf array 의 차는 한도 없이 적는다.

| checkpoint | rule 1 | feature array: largest difference (float16 steps) | entries beyond one step | fit array vs emb_fit: largest difference | xy_cf array: largest difference | GPU (K0 / stored) | weights | note |
|---|---|---|---|---|---|---|---|---|
| A0 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| B0 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| C0 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same sha256 |  |
| A1 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| B1 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| C1 | pass | 0.0 | 0 of 3244032 | 0.0e+00 | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same sha256 |  |
| run1 | pass | 0.0 | 0 of 6488064 | - | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same path |  |
| run2 | pass | 0.0 | 0 of 6488064 | - | 0.0e+00 | NVIDIA GeForce RTX 3090 Ti / NVIDIA GeForce RTX 3090 Ti | same path |  |
| run3 | pass | 0.0 | 0 of 6488064 | - | 0.0e+00 | NVIDIA GeForce RTX 3090 / NVIDIA GeForce RTX 3090 | same path |  |

Values: K0 minus stored. Limit 0.01 for the 'rule' items, none for the 'info' items.

| checkpoint | item | K0 | stored | difference | limit | status |
|---|---|---|---|---|---|---|
| A0 | velocity fast mean | 3.1746 | 3.1746 | +0.0e+00 | 0.01 | within |
| A0 | velocity fast slope | -0.1617 | -0.1617 | +0.0e+00 | 0.01 | within |
| A0 | velocity ID mean | 2.0448 | 2.0448 | +0.0e+00 | 0.01 | within |
| A0 | velocity ID slope | 0.7004 | 0.7004 | +0.0e+00 | 0.01 | within |
| A0 | r_ridge held-out R2 | 0.9990 | 0.9990 | +0.0e+00 | 0.01 | within |
| A0 | xy_mlp held-out R2 x | 0.5764 | 0.5764 | +0.0e+00 | 0.01 | within |
| A0 | xy_mlp held-out R2 y | 0.4740 | 0.4740 | +0.0e+00 | 0.01 | within |
| A0 | velocity slow mean | 0.7535 | 0.7535 | +0.0e+00 | - | info |
| A0 | xy_ridge held-out R2 x | 0.4546 | 0.4546 | +0.0e+00 | - | info |
| A0 | xy_ridge held-out R2 y | 0.3773 | 0.3773 | +0.0e+00 | - | info |
| A0 | r_cfridge, largest of the five groups (ID) | 1.0838 | 1.0838 | +0.0e+00 | - | info |
| B0 | velocity fast mean | 4.6238 | 4.6238 | +0.0e+00 | 0.01 | within |
| B0 | velocity fast slope | 1.0657 | 1.0657 | +0.0e+00 | 0.01 | within |
| B0 | velocity ID mean | 2.4986 | 2.4986 | +0.0e+00 | 0.01 | within |
| B0 | velocity ID slope | 0.4097 | 0.4097 | +0.0e+00 | 0.01 | within |
| B0 | r_ridge held-out R2 | 0.9984 | 0.9984 | +0.0e+00 | 0.01 | within |
| B0 | xy_mlp held-out R2 x | 0.8428 | 0.8428 | +0.0e+00 | 0.01 | within |
| B0 | xy_mlp held-out R2 y | 0.9752 | 0.9752 | +0.0e+00 | 0.01 | within |
| B0 | velocity slow mean | 1.3620 | 1.3620 | +0.0e+00 | - | info |
| B0 | xy_ridge held-out R2 x | 0.6876 | 0.6876 | +0.0e+00 | - | info |
| B0 | xy_ridge held-out R2 y | 0.8079 | 0.8079 | +0.0e+00 | - | info |
| B0 | r_cfridge, largest of the five groups (ID) | 1.0800 | 1.0800 | +0.0e+00 | - | info |
| C0 | velocity fast mean | 4.9011 | 4.9011 | +0.0e+00 | 0.01 | within |
| C0 | velocity fast slope | 1.4247 | 1.4247 | +0.0e+00 | 0.01 | within |
| C0 | velocity ID mean | 2.4526 | 2.4526 | +0.0e+00 | 0.01 | within |
| C0 | velocity ID slope | 0.2746 | 0.2746 | +0.0e+00 | 0.01 | within |
| C0 | r_ridge held-out R2 | 0.9992 | 0.9992 | +0.0e+00 | 0.01 | within |
| C0 | xy_mlp held-out R2 x | 0.8085 | 0.8085 | +0.0e+00 | 0.01 | within |
| C0 | xy_mlp held-out R2 y | 0.9969 | 0.9969 | +0.0e+00 | 0.01 | within |
| C0 | velocity slow mean | 1.2576 | 1.2576 | +0.0e+00 | - | info |
| C0 | xy_ridge held-out R2 x | 0.7727 | 0.7727 | +0.0e+00 | - | info |
| C0 | xy_ridge held-out R2 y | 0.9889 | 0.9889 | +0.0e+00 | - | info |
| C0 | r_cfridge, largest of the five groups (ID) | 1.0827 | 1.0827 | +0.0e+00 | - | info |
| A1 | velocity fast mean | 4.6242 | 4.6242 | +0.0e+00 | 0.01 | within |
| A1 | velocity fast slope | 0.3188 | 0.3188 | +0.0e+00 | 0.01 | within |
| A1 | velocity ID mean | 2.6620 | 2.6620 | +0.0e+00 | 0.01 | within |
| A1 | velocity ID slope | 0.7324 | 0.7324 | +0.0e+00 | 0.01 | within |
| A1 | r_ridge held-out R2 | 0.9977 | 0.9977 | +0.0e+00 | 0.01 | within |
| A1 | xy_mlp held-out R2 x | 0.7594 | 0.7594 | +0.0e+00 | 0.01 | within |
| A1 | xy_mlp held-out R2 y | 0.7973 | 0.7973 | +0.0e+00 | 0.01 | within |
| A1 | velocity slow mean | 1.0957 | 1.0957 | +0.0e+00 | - | info |
| A1 | xy_ridge held-out R2 x | 0.5845 | 0.5845 | +0.0e+00 | - | info |
| A1 | xy_ridge held-out R2 y | 0.5645 | 0.5645 | +0.0e+00 | - | info |
| A1 | r_cfridge, largest of the five groups (ID) | 1.0807 | 1.0807 | +0.0e+00 | - | info |
| B1 | velocity fast mean | 4.2613 | 4.2613 | +0.0e+00 | 0.01 | within |
| B1 | velocity fast slope | 0.5278 | 0.5278 | +0.0e+00 | 0.01 | within |
| B1 | velocity ID mean | 2.5589 | 2.5589 | +0.0e+00 | 0.01 | within |
| B1 | velocity ID slope | 0.5231 | 0.5231 | +0.0e+00 | 0.01 | within |
| B1 | r_ridge held-out R2 | 0.9990 | 0.9990 | +0.0e+00 | 0.01 | within |
| B1 | xy_mlp held-out R2 x | 0.8624 | 0.8624 | +0.0e+00 | 0.01 | within |
| B1 | xy_mlp held-out R2 y | 0.9833 | 0.9833 | +0.0e+00 | 0.01 | within |
| B1 | velocity slow mean | 1.3114 | 1.3114 | +0.0e+00 | - | info |
| B1 | xy_ridge held-out R2 x | 0.7385 | 0.7385 | +0.0e+00 | - | info |
| B1 | xy_ridge held-out R2 y | 0.8739 | 0.8739 | +0.0e+00 | - | info |
| B1 | r_cfridge, largest of the five groups (ID) | 1.0855 | 1.0855 | +0.0e+00 | - | info |
| C1 | velocity fast mean | 4.7947 | 4.7947 | +0.0e+00 | 0.01 | within |
| C1 | velocity fast slope | 1.7011 | 1.7011 | +0.0e+00 | 0.01 | within |
| C1 | velocity ID mean | 2.4930 | 2.4930 | +0.0e+00 | 0.01 | within |
| C1 | velocity ID slope | 0.3197 | 0.3197 | +0.0e+00 | 0.01 | within |
| C1 | r_ridge held-out R2 | 0.9993 | 0.9993 | +0.0e+00 | 0.01 | within |
| C1 | xy_mlp held-out R2 x | 0.8224 | 0.8224 | +0.0e+00 | 0.01 | within |
| C1 | xy_mlp held-out R2 y | 0.9969 | 0.9969 | +0.0e+00 | 0.01 | within |
| C1 | velocity slow mean | 1.6576 | 1.6576 | +0.0e+00 | - | info |
| C1 | xy_ridge held-out R2 x | 0.7536 | 0.7536 | +0.0e+00 | - | info |
| C1 | xy_ridge held-out R2 y | 0.9606 | 0.9606 | +0.0e+00 | - | info |
| C1 | r_cfridge, largest of the five groups (ID) | 1.0763 | 1.0763 | +0.0e+00 | - | info |
| run1 | velocity fast mean | 5.2401 | 5.2401 | +0.0e+00 | 0.01 | within |
| run1 | velocity fast slope | 0.8993 | 0.8993 | +0.0e+00 | 0.01 | within |
| run1 | velocity ID mean | 2.4899 | 2.4899 | +0.0e+00 | 0.01 | within |
| run1 | velocity ID slope | 0.9935 | 0.9935 | +0.0e+00 | 0.01 | within |
| run1 | r_ridge held-out R2 | 0.9909 | 0.9909 | +0.0e+00 | 0.01 | within |
| run1 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| run1 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| run1 | velocity slow mean | 0.5205 | 0.5205 | +0.0e+00 | - | info |
| run1 | xy_ridge held-out R2 x | 0.9720 | 0.9720 | +0.0e+00 | - | info |
| run1 | xy_ridge held-out R2 y | 0.9795 | 0.9795 | +0.0e+00 | - | info |
| run1 | r_cfridge, largest of the five groups (ID) | 1.0840 | 1.0840 | +0.0e+00 | - | info |
| run2 | velocity fast mean | 5.2099 | 5.2099 | +0.0e+00 | 0.01 | within |
| run2 | velocity fast slope | 0.9269 | 0.9269 | +0.0e+00 | 0.01 | within |
| run2 | velocity ID mean | 2.5025 | 2.5025 | +0.0e+00 | 0.01 | within |
| run2 | velocity ID slope | 1.0019 | 1.0019 | +0.0e+00 | 0.01 | within |
| run2 | r_ridge held-out R2 | 0.9963 | 0.9963 | +0.0e+00 | 0.01 | within |
| run2 | xy_mlp held-out R2 x | 0.9998 | 0.9998 | +0.0e+00 | 0.01 | within |
| run2 | xy_mlp held-out R2 y | 0.9997 | 0.9997 | +0.0e+00 | 0.01 | within |
| run2 | velocity slow mean | 0.5333 | 0.5333 | +0.0e+00 | - | info |
| run2 | xy_ridge held-out R2 x | 0.9761 | 0.9761 | +0.0e+00 | - | info |
| run2 | xy_ridge held-out R2 y | 0.9711 | 0.9711 | +0.0e+00 | - | info |
| run2 | r_cfridge, largest of the five groups (ID) | 1.0859 | 1.0859 | +0.0e+00 | - | info |
| run3 | velocity fast mean | 5.1927 | 5.1927 | +0.0e+00 | 0.01 | within |
| run3 | velocity fast slope | 0.8466 | 0.8466 | +0.0e+00 | 0.01 | within |
| run3 | velocity ID mean | 2.5169 | 2.5169 | +0.0e+00 | 0.01 | within |
| run3 | velocity ID slope | 0.9960 | 0.9960 | +0.0e+00 | 0.01 | within |
| run3 | r_ridge held-out R2 | 0.9934 | 0.9934 | +0.0e+00 | 0.01 | within |
| run3 | xy_mlp held-out R2 x | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| run3 | xy_mlp held-out R2 y | 0.9999 | 0.9999 | +0.0e+00 | 0.01 | within |
| run3 | velocity slow mean | 0.4330 | 0.4330 | +0.0e+00 | - | info |
| run3 | xy_ridge held-out R2 x | 0.9818 | 0.9818 | +0.0e+00 | - | info |
| run3 | xy_ridge held-out R2 y | 0.9820 | 0.9820 | +0.0e+00 | - | info |
| run3 | r_cfridge, largest of the five groups (ID) | 1.0848 | 1.0848 | +0.0e+00 | - | info |

## 규칙 2: LeWM 대조

| run | rule 1 | CLS fast mean | CLS fast slope | CLS ID slope | G1 | S |
|---|---|---|---|---|---|---|
| run1 | pass | 5.238 | 0.957 | 0.990 | pass | pass |
| run2 | pass | 5.239 | 0.976 | 0.987 | pass | pass |
| run3 | pass | 5.245 | 0.933 | 0.996 | pass | pass |

세 run 이 규칙 1 을 넘었고 CLS 가 모두 G1 과 S 를 넘었다. CLS readout 을 믿는다.

## 규칙 3-4: checkpoint 별 자리

q 는 K0 에서 다시 읽은 값이다. 항목마다 저장된 q 와 다시 읽은 q 의 통과가 같은지 적고, 다르면 그 항목은 자리를 정하지 않는다 (값만).

| checkpoint | G1: CLS | G1: q (다시 읽음) | G1: q (저장) | G1: 통과가 같음 | G1 의 자리 | S: CLS | S: q (다시 읽음) | S: q (저장) | S: 통과가 같음 | S 의 자리 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | FAIL | FAIL | FAIL | 예 | encoder 쪽 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |
| B0 | pass | FAIL | FAIL | 예 | projector 와 q 쪽 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |
| C0 | pass | pass | pass | 예 | 찾을 실패 없음 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |
| A1 | FAIL | FAIL | FAIL | 예 | encoder 쪽 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |
| B1 | FAIL | FAIL | FAIL | 예 | encoder 쪽 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |
| C1 | pass | pass | pass | 예 | 찾을 실패 없음 | FAIL | FAIL | FAIL | 예 | encoder 쪽 |

## 규칙 5: arm 별 자리

| arm | G1 | S |
|---|---|---|
| A | encoder 쪽 | encoder 쪽 |
| B | 두 seed 가 다름: 값만 | encoder 쪽 |
| C | 찾을 실패 없음 | encoder 쪽 |

## 가설 H-K0a, H-K0b: note 의 '가설을 읽는 방식'

A 의 두 seed (A0, A1) 에서 예측과 반박을 각각 본다. 두 seed 모두 예측 조건을 채우면 맞음, 두 seed 모두 반박 조건을 채우면 반박, 그 밖은 가르지 못함이다. x R2 는 CLS 의 ID-fit xy_mlp held-out R2 의 x 이다. 규칙 1 을 넘지 못한 checkpoint 의 조건과 규칙 4 의 보충으로 값만 적는 항목이 들어간 조건은 판정할 수 없고 채우지 못한 것으로 센다. 규칙 2 를 넘지 못하면 (확인할 수 없을 때와 대조가 끝나지 않았을 때 포함) 가설도 판정하지 않고 가르지 못함이다.

- H-K0a 예측: CLS 가 G1 을 넘지 못하고 CLS 의 x R2 < 0.9. 반박: CLS 의 x R2 ≥ 0.95 이고 CLS 가 G1 을 넘음.
- H-K0b 예측: CLS 의 x R2 ≥ 0.95, CLS 가 G1 과 S 를 넘고 q (다시 읽은 값) 는 G1 과 S 를 넘지 못함 (항목마다). 반박: CLS 가 G1 과 S 를 모두 넘지 못함.

| seed | checkpoint 의 규칙 1 | CLS 의 x R2 | CLS G1 | CLS S | q G1 | q S | 값만 적는 항목 |
|---|---|---|---|---|---|---|---|
| A0 | pass | 0.773 | FAIL | FAIL | FAIL | FAIL | - |
| A1 | pass | 0.888 | FAIL | FAIL | FAIL | FAIL | - |

규칙 2 의 결과: 통과.

| 가설 | 예측 (A0 / A1) | 반박 (A0 / A1) | 읽은 결과 | 비고 |
|---|---|---|---|---|
| H-K0a | 채움 / 채움 | 채우지 못함 / 채우지 못함 | 맞음 | 규칙 2: 통과 |
| H-K0b | 채우지 못함 / 채우지 못함 | 채움 / 채움 | 반박 | 규칙 2: 통과 |

## 설정

- 한도: 실제 frame 값 넷, r_ridge 와 xy_mlp 의 held-out R2 는 0.01, feature array 는 float16 1 칸.
- DINO-WM 의 실제 frame mask: `$DINO_WORK/results/phyworld/main/eval_step60000.npz`.
- 자리 (규칙 4): CLS 만 넘으면 projector 와 q 쪽, 둘 다 못 넘으면 encoder 쪽, 둘 다 넘으면 찾을 실패 없음, q 만 넘으면 정하지 않음. q 는 K0 에서 다시 읽은 값이다.
- 가설 H-K0a, H-K0b 는 위의 가설 절에서 note 의 '가설을 읽는 방식' 에 따라 읽는다.
- 입력 file 의 sha256 은 k0_report.json 에 있다.
