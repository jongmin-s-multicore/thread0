"""Upload a generated dataset to a private Hugging Face dataset repo, one commit per split (videos + metadata.pt), then the generator logs.
  python hf_upload.py <repo id> <dataset root> [split ...]
Splits that already have their metadata.pt in the repo are skipped (a rerun continues). A failed commit is retried; LFS objects that reached the
Hub on an earlier try are not sent again. Needs a logged-in huggingface_hub."""
import os
import sys
import time

from huggingface_hub import HfApi
from huggingface_hub.utils import disable_progress_bars

TRIES = 8


def retry(name, fn):
    for k in range(TRIES):
        try:
            return fn()
        except Exception as e:  # the Hub sometimes answers 502 on LFS verify
            print(name, f"try {k + 1} failed: {e!r}"[:300], flush=True)
            time.sleep(30 * (k + 1))
    raise RuntimeError(f"{name}: failed {TRIES} times")


disable_progress_bars()
repo, root = sys.argv[1], sys.argv[2]
splits = sys.argv[3:] or sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "metadata.pt")))
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
present = set(api.list_repo_files(repo, repo_type="dataset"))
for sp in splits:
    if f"{sp}/metadata.pt" in present:
        print(sp, "already uploaded", flush=True)
        continue
    t0 = time.time()
    retry(sp, lambda: api.upload_folder(folder_path=os.path.join(root, sp), path_in_repo=sp, repo_id=repo, repo_type="dataset",
                                        allow_patterns=["episode_*.mp4", "metadata.pt"], commit_message=f"{sp}"))
    print(sp, f"uploaded in {time.time() - t0:.0f} s", flush=True)
logs = sorted(f for f in os.listdir(root) if f.startswith("gen_log") and f.endswith(".jsonl"))
if logs:
    retry("logs", lambda: api.upload_folder(folder_path=root, path_in_repo="logs", repo_id=repo, repo_type="dataset", allow_patterns=logs,
                                            commit_message="generator logs"))
print("HF_UPLOAD_DONE", flush=True)
