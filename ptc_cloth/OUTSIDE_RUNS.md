# Running a PT-C mechanism row on a larger GPU

Some rows of the PT-C mechanism experiment need more GPU memory than our 24 GB cards. This page says how to train one of them on another card and send the result back. The rules are those of section 20 of the design, [docs/20261208_ptc_mechanism/design.md](docs/20261208_ptc_mechanism/design.md). If this page and that section differ, the section holds.

## Rows

| Row | What it is | GPU memory | Time (estimate) |
|---|---|---|---|
| E5 | DINO-WM's predictor with 4 frames of history, trained with the mid4 DINO-WM recipe (batch 24, 61,875 steps, TF32 and bf16) | over 24.5 GB (it did not fit on a 24 GB card) | 1.3–3 h on an A100 or L40S; about 2–4 h on a card as fast as an RTX 3090 with enough memory |

E4 and the T1 rows may be added later if their 200-step benchmark needs more than 24 GB.

Which card for E5:

- A 40–48 GB card (A100 40 GB, L40S, RTX A6000, RTX 6000 Ada) with the tokens split between the card and host RAM. This is the default (`PM_TOKEN_DEVICES=cuda:0,cpu`). It needs about 25–33 GB on the card and 32 GB or more of free host RAM.
- An 80 GB card with all tokens on the card: `PM_TOKEN_DEVICES=cuda:0`. It needs about 43–51 GB on the card.

The trainer encodes all training frames with DINOv2 at the start, which gives 34.6 GB of float16 tokens. `PM_TOKEN_DEVICES` only chooses where those tokens are kept.

## Setup

1. Clone the branch and make a working folder.
   ```
   git clone -b hanbin5/ptc-cloth https://github.com/jongmin-s-multicore/thread0.git
   export DINO_WORK=$PWD/work            # any folder outside the clone
   mkdir -p $DINO_WORK && cp -r thread0/ptc_cloth/work/results thread0/ptc_cloth/work/runs $DINO_WORK/
   git -C thread0 worktree add $DINO_WORK/thread0-clothsize main
   cp -r thread0/ptc_cloth/work/thread0-clothsize/. $DINO_WORK/thread0-clothsize/
   ```
   This is the same layout as the Setup section of `ptc_cloth/README.md`. Copy the files as they are. The script checks their sha256.
2. Make a Python environment: Python 3.9, torch 2.3.0 with CUDA 12.1 (`torch==2.3.0+cu121`, `torchvision==0.18.0+cu121`), `hydra-core==1.2.0`, `omegaconf==2.3.0`, `einops==0.4.1`, `numpy==1.26.4`, `decord==0.6.0`, `huggingface_hub`. The full environment of this repository is in `environment.yaml` and `repro/README.md`. Another torch or CUDA version is allowed. The run records the version.
3. Download the data, the public dataset `hanbin5/cloth-sim` (about 2 GB). `DATASET_DIR` is the folder that holds `cloth_sim/`.
   ```
   export DATASET_DIR=$PWD/data
   huggingface-cli download hanbin5/cloth-sim --repo-type dataset --local-dir $DATASET_DIR/cloth_sim
   ```
4. DINOv2 comes from torch.hub. `models/dino.py` pins `facebookresearch/dinov2` at commit `85a24602099d397264d5b30461ad7f3bfd726ca1` and loads `dinov2_vits14_pretrain.pth` (sha256 starts with `b938bf1b`). The first run downloads both into `$TORCH_HOME`, so it needs internet access. Set `TORCH_HOME` to a folder you can write to.

The slim checkpoint of the DINO-WM run (`work/runs/cloth_size/slim/cloth_sim_slim.pt`, sha256 starts with `c57454ea`) and the mid4 training list (`work/runs/lab/cloth_mid4_seeds03/train/out/train_cloth_sim_h1f5_mid4_split.json`) are in the branch. The script makes the history-4 copy of the slim checkpoint itself and checks that only `num_hist` changed.

## Command

One card, chosen with `CUDA_VISIBLE_DEVICES`:

```
DINO_WORK=$DINO_WORK DATASET_DIR=$DATASET_DIR PM_PY=$(which python) RUN_ID=<your short id> CUDA_VISIBLE_DEVICES=0 \
  bash $DINO_WORK/results/ptc_mech/run_pm_e5_outside.sh 2>&1 | tee -a $DINO_WORK/runs/ptc_mech/e5_out/train.log
```

On an 80 GB card, add `PM_TOKEN_DEVICES=cuda:0`. `RUN_ID` may hold letters, digits, `-` and `_` only. Do not use your e-mail address.

What the script does:

1. It checks the sha256 of the code, that the data is there, and that one card is visible.
2. It writes the reference files from `results/ptc_mech/outside_e5/*.template` with your folders.
3. It makes the history-4 slim copy and the command, and checks them: V-hist parts 1, 2 and 4 (`slim_h4.json`, `cmd.json`, `windows.json`).
4. It writes the training list with `--list_only` and checks that it equals the mid4 list (V-hist part 3, `v_list.json`).
5. It trains: a 200-step benchmark, then 61,875 steps.
6. It packs the files to send into `$DINO_WORK/upload/runs/E5_<card>_<RUN_ID>/`.

If the script stops, the reason is in `$DINO_WORK/runs/ptc_mech/e5_out/E5_FAILED`. Started again, it skips the steps that are done. A CUDA out-of-memory error means the card or the token place is too small (see Rows).

## What must not change

- seed 0
- batch 24 on one card
- precision: TF32 and bf16 autocast (`--tf32 --amp`)
- window: 5 frames (history 4 and the next frame), frameskip 5
- 61,875 steps (`--ref_epoch_steps 4125`), checkpoints at 57,750 and 61,875 steps (epochs 14 and 15)
- the training list: the 3,800 mid4 episodes, with the same episode numbers
- learning rate and its schedule, dropout
- the code: the files listed in `results/ptc_mech/SHA256SUMS_pm_train1`, `SHA256SUMS_pm_e5_out` and `results/cloth_mid2/SHA256SUMS_m2_train`

The script builds all of these from the branch. Do not edit the command or the files.

What may change: the card, torch and CUDA versions, where the tokens are kept (`PM_TOKEN_DEVICES`), and the number of data workers. The run records them.

The script uses one card. Splitting batch 24 over several cards gives the same step only if the gradients of the 24 samples are averaged exactly as on one card, including the dropout draws. The script does not support that. Ask in the issue before you try it.

## What to send back

`run_pm_e5_outside.sh` puts these files in the upload folder:

| File | Content |
|---|---|
| `train_cloth_sim_h1f5_mid4h4_s0_ep14.pt`, `..._ep15.pt` | checkpoints at 57,750 and 61,875 steps |
| `train_cloth_sim_h1f5_mid4h4_s0.jsonl` | the training log |
| `train.log` | the script's output |
| `cmd.json` | the full command |
| `train_cloth_sim_h1f5_mid4h4_split.json` | the training list |
| `slim_h4.json`, `windows.json`, `params.json`, `v_list.json` | the checks of steps 3 and 4 |
| `token_sample.npz`, `token_sample.json` | the DINOv2 tokens of 8 frames, made by the trainer before training: frames 0 and 32 of the first training episode of each size (positions 0, 950, 1900 and 2850 of the training list) |
| `init.json` | sha256 of the initial weights of the predictor and the two encoders |
| `run.json` | training time, peak GPU memory, card, torch and CUDA versions |
| `env.txt` | Python, torch, CUDA, cuDNN, card names and memory, driver (nvidia-smi) |
| `steps.json` | which checkpoint is which step |
| `SHA256SUMS` | sha256 of every file above |

In the text files the script writes your folders as `$DINO_WORK`, `$DATASET_DIR` and `$HOME`. Before you upload, open the text files and check that they hold no token, e-mail address or path of yours.

## How to send it

Upload the folder in one of two ways:

1. Open a pull request on the public model repository `hanbin5/ptc-mech-runs`, with your own Hugging Face login:
   ```
   python -c "from huggingface_hub import upload_folder; print(upload_folder(repo_id='hanbin5/ptc-mech-runs', repo_type='model', folder_path='$DINO_WORK/upload/runs/E5_<card>_<RUN_ID>', path_in_repo='runs/E5_<card>_<RUN_ID>', create_pr=True, commit_message='E5 on <card>'))"
   ```
2. Or upload it to a public repository of your own and post the link in the GitHub issue.

In the issue, write only where the files are and the sha256 of `SHA256SUMS`. Do not write account names, paths or addresses. We do not hand out our tokens. Use your own login.

## If the card is not ours

A different card, torch version or CUDA version can change the random numbers of the initial weights and dropout, and the rounding of TF32 and bf16. The trained weights will then not be bit-equal to a run on our card, although the recipe is the same.

## What we check when the files arrive

These are the checks of design 20.3:

- the command and the code match ours (V-out-recipe)
- the token sample is within 1e-2 (relative) of our tokens of the same frames (V-out-token)
- the checkpoints load into our evaluation and the log has no non-finite value (V-out-ckpt)
- the initial weights match ours for seed 0 (V-out-init)

If the initial weights differ, the row is still used, with a note. We evaluate the row on our RTX 3090 Ti.
