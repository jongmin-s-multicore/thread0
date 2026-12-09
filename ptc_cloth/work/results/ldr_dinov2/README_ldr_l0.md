# LDR L0: 공개 checkpoint 의 clip 별 평가 (Coder0, 2026-12-08)

설계 `results/lab/design/20261208_ldr_dinov2/design.md` 의 3.4, 9, 13.1–13.3 절이다. 학습은 없다. 사용자가 L0 실행을 허락했다.

- LDR code (https://github.com/adobe-research/LDR, commit ccf4bda8) 는 `--ldr_repo` 의 checkout 에서 불러 쓴다. 고치거나 복사하지 않는다. license 는 Adobe Research License (비상업 연구 전용) 다.
- 입력: 받은 checkpoint `256x256/single_task/parabola.pt`, `eval/parabola.hdf5`, `splits/parabola.json` (haodongli/LDR). 이 머신에서는 `$DATA/data/ldr/` 에 있다.
- 환경: `LDR/.venv` (torch 2.4.0).
- 출력 (`--out_dir`, 덮어쓰지 않음): l0_clips.npz, l0_a0.npz, l0_meta.json, 그리고 report 의 l0_report.json.

```
LDR/.venv/bin/python results/ldr_dinov2/ldr_l0.py eval --ckpt <...>/256x256/single_task/parabola.pt --eval_data <...>/eval/parabola.hdf5 \
  --split <...>/splits/parabola.json --out_dir runs/ldr/l0 --device cuda
LDR/.venv/bin/python results/ldr_dinov2/ldr_l0.py report --out_dir runs/ldr/l0
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  LDR/.venv/bin/python results/ldr_dinov2/tests/test_ldr_l0.py
```
