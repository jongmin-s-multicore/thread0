# ood_pull: Cloth Move 천 크기와 data 섞기 실험의 code

Cloth Move 에서 학습 때 보지 못한 천 크기를 predictor 가 학습 범위 쪽으로 당기는지, 여러 크기를 섞어 학습하면 줄어드는지 본 실험의 결과 이슈에 적은 숫자를 낸 code 를 모았다. 결과 (표, 점수, 분석 문서, json, npz), data, checkpoint, log 는 올리지 않았다. 그림은 이슈에 넣은 것만 `assets/` 에 있다. 다른 OoD 이슈의 code 는 이 branch 에 commit 을 더해 올린다.

이 branch 는 공개 branch `hanbin5/acwm-phys` 위에 cloth_sim 데이터 생성과 크기 실험의 commit 이 있고, 그 위에 이 branch 의 commit 이 있다.

## repo 안의 code

| 위치 | 내용 |
|---|---|
| `repro/cloth_sim/` | cloth_sim 데이터 생성: PyFleX 로 ACWM-Phys Cloth Move 장면을 다시 만들고, 크기 아홉 가지, size ladder, action noise 의 data 를 만든다. data 는 올리지 않았다 |
| `repro/colab/predictor_long.py`, `predictor_multi.py`, `predictor_multi_lr.py` | cloth_sim 에서 predictor 학습 (seed 여럿, learning rate 낮추기) |
| `repro/eval/cloth_size_eval*.py` | 크기별 평가 |

## ood_pull/ 의 script

경로는 작업 루트 `$DINO_WORK` 아래의 상대 경로와 같다 (쓰는 법은 아래).

| 내용 | 위치 |
|---|---|
| ACWM-Phys 에서 k 개 섞기 (`train_k.py`) 와 평가. #9 의 code 는 `hanbin5/acwm-phys` | `ood_pull/results/acwm_phys/ood_kshot/`, `ood_large/` |
| cloth_sim 크기 아홉 가지 | `ood_pull/results/cloth_sim_exp/` |
| mid4, 30 epoch, learning rate, seed, action noise, 크기 보존 법칙 시험 | `ood_pull/results/lab/cloth_multisize/`, `cloth_mid4_longer/`, `cloth_mid4_lr/`, `cloth_mid4_seeds03/`, `cloth_action_ood/`, `size_law/` |
| Colab 에서 학습을 실행한 도구 | `ood_pull/tools/colab/clothsize/` |

## 쓰는 법

1. 이 branch 를 clone 하고 repo 루트에서 `source repro/env.sh` 로 `DINO_WORK` 를 정한다. 작업 루트는 repo 밖에 둔다.
2. `ood_pull/results` 와 `ood_pull/tools` 를 `$DINO_WORK` 에 같은 상대 경로로 복사한다 (`cp -r ood_pull/results ood_pull/tools "$DINO_WORK"/`).
3. script 를 `$DINO_WORK` 에서 실행한다. 사용법은 각 파일 맨 위의 docstring 에 있다. data 와 checkpoint 는 `$DINO_WORK` 아래 (`data/`, `train_runs/`, `runs/`) 에 준비한다.

## 작업 머신의 script 에서 바꾼 것

- 작업 머신의 작업 루트 절대 경로를 `$DINO_WORK` 로 바꿨다 (Python 은 `os.environ["DINO_WORK"]`, shell 은 `${DINO_WORK:?set DINO_WORK}`). 그 때문에 `os` 를 쓰지 않던 일부 파일에 `import os` 줄이 더해졌다.
- 작업 머신의 data 폴더와 download 폴더의 절대 경로는 `$DATASET_DIR` 와 `$DINO_DOWNLOADS` 로 바꿨다 (Python 은 `os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data")` 꼴, shell 은 `${DATASET_DIR:-${DINO_WORK:?set DINO_WORK}/data}`). 두 변수는 `repro/env.sh` 가 정하고 기본값은 `$DINO_WORK/data`, `$DINO_WORK/downloads` 다.
- worktree 폴더 이름 (`thread0-phyworld` 등) 은 `thread0` 로 바꿨다. docstring 과 주석에 적힌 옛 branch 이름 (cloth_sim 크기 실험의 branch) 은 `hanbin5/ood-pull` 로 바꿨다.
- 비공개 Hugging Face repo 이름은 `<private-repo>` 자리표로 바꿨다. `tools/colab/clothsize/` 는 환경 변수 `HF_REPO` 로 repo 이름을 받는다. Colab 에 올린 data 는 비공개다. 이 머신의 사용자 이름과 임시 폴더는 `$HOME`, `/tmp` 로 바꿨다.
- 그 밖의 줄은 실행한 script 와 같다. 이 branch 에서 다시 실행해 보지 않았다. Python 문법 (`py_compile`) 과 shell 문법 (`bash -n`) 만 확인했다.

## 올리지 않은 것

- data, checkpoint, log, 결과 json 과 npz, 결과 문서 (README, report, tables).
- lab 의 GPU 작업 큐 (`results/lab/gpuq`) 와 Colab slot, 계정 도구 (`results/lab/colab_slot.sh`, `tools/colab/colab_*.sh`). 일부 script 의 주석과 선택 항목이 이 도구를 가리킨다. 도구 없이 각 script 를 실행해도 된다.
- 다른 팀의 실험 (#10, thread1 의 occlusion).
