"""Run on the Colab VM with the system Python (the huggingface_hub library is logged in by tools/colab/colab_hf.sh):
  python3 vm_hf_upload.py <dataset repo> <dataset root> [--final]
Uploads the videos (and, with --final, the metadata.pt files) to a private dataset repo. Without --final it is a checkpoint of the videos and the
generator logs, so a lost VM does not lose the finished episodes (their seeds are in the logs; the actions follow from the seed)."""
import os
import sys

from huggingface_hub import HfApi

repo, root = sys.argv[1], sys.argv[2]
final = "--final" in sys.argv
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
allow = ["*/episode_*.mp4", "*/metadata.pt"] if final else ["*/episode_*.mp4"]
api.upload_folder(folder_path=root, repo_id=repo, repo_type="dataset", allow_patterns=allow, ignore_patterns=["*.part.mp4", "*/.meta/*"],
                  commit_message="cloth-sim " + ("final" if final else "checkpoint"))
logs = [f for f in os.listdir(root) if f.startswith("gen_log")]
for f in logs:
    api.upload_file(path_or_fileobj=os.path.join(root, f), path_in_repo=f"logs/{f}", repo_id=repo, repo_type="dataset")
print("HF_UPLOAD_OK", "final" if final else "checkpoint", flush=True)
