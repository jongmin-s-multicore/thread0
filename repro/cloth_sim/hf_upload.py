"""Upload a generated dataset to a private Hugging Face dataset repo, one commit per split (videos + metadata.pt), then the generator logs.
  python hf_upload.py <repo id> <dataset root> [split ...]
Splits that already have their metadata.pt in the repo are skipped (a rerun continues). Needs a logged-in huggingface_hub."""
import os
import sys

from huggingface_hub import HfApi

repo, root = sys.argv[1], sys.argv[2]
splits = sys.argv[3:] or sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "metadata.pt")))
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
present = set(api.list_repo_files(repo, repo_type="dataset"))
for sp in splits:
    if f"{sp}/metadata.pt" in present:
        print(sp, "already uploaded", flush=True)
        continue
    api.upload_folder(folder_path=os.path.join(root, sp), path_in_repo=sp, repo_id=repo, repo_type="dataset",
                      allow_patterns=["episode_*.mp4", "metadata.pt"], commit_message=f"{sp}")
    print(sp, "uploaded", flush=True)
for f in sorted(os.listdir(root)):
    if f.startswith("gen_log") and f.endswith(".jsonl"):
        api.upload_file(path_or_fileobj=os.path.join(root, f), path_in_repo=f"logs/{f}", repo_id=repo, repo_type="dataset", commit_message="generator logs")
print("HF_UPLOAD_DONE", flush=True)
