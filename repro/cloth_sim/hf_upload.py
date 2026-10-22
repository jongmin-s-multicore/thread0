"""Upload a generated dataset to a private Hugging Face dataset repo, one commit per split (videos + metadata.pt), then the generator logs.
  python hf_upload.py <repo id> <dataset root> [split ...]          (HF_UPLOAD_THREADS=5 parallel LFS uploads)
Splits that already have their metadata.pt in the repo are skipped (a rerun continues). Every LFS file costs one verify request and the Hub
answers 429 (or 502) after roughly 1,000 requests in 5 minutes, so the LFS files go up in chunks of CHUNK files, at most one chunk per CHUNK_S
seconds. A failed chunk or commit is retried; LFS objects that reached the Hub on an earlier try are not sent again. Needs a logged-in
huggingface_hub."""
import os
import sys
import time

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import disable_progress_bars

TRIES = 10
THREADS = int(os.environ.get("HF_UPLOAD_THREADS", "5"))
CHUNK, CHUNK_S = 200, 75  # about 800 verify requests per 5 minutes


def root_cause(e):
    while e.__cause__ is not None:
        e = e.__cause__
    return e


def retry(name, fn):
    for k in range(TRIES):
        try:
            return fn()
        except Exception as e:
            cause = root_cause(e)
            print(name, f"try {k + 1} failed: {cause!r}"[:400], flush=True)
            time.sleep(300 if "429" in str(cause) else 30 * (k + 1))  # 429: wait for the 5-minute window to pass
    raise RuntimeError(f"{name}: failed {TRIES} times")


def upload(name, folder, names, path_in_repo, message):
    ops = [CommitOperationAdd(path_in_repo=f"{path_in_repo}/{n}", path_or_fileobj=os.path.join(folder, n)) for n in names]
    t0 = time.time()
    for i in range(0, len(ops), CHUNK):
        t = time.time()
        part = ops[i:i + CHUNK]
        retry(f"{name} files {i}-{i + len(part) - 1}", lambda: api.preupload_lfs_files(repo, additions=part, repo_type="dataset", num_threads=THREADS))
        time.sleep(max(0.0, CHUNK_S - (time.time() - t)))
    retry(name + " commit", lambda: api.create_commit(repo, operations=ops, commit_message=message, repo_type="dataset", num_threads=THREADS))
    print(name, f"uploaded ({len(ops)} files, {time.time() - t0:.0f} s)", flush=True)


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
    d = os.path.join(root, sp)
    upload(sp, d, sorted(f for f in os.listdir(d) if f.startswith("episode_") and f.endswith(".mp4")) + ["metadata.pt"], sp, sp)
logs = sorted(f for f in os.listdir(root) if f.startswith("gen_log") and f.endswith(".jsonl"))
if logs:
    upload("logs", root, logs, "logs", "generator logs")
print("HF_UPLOAD_DONE", flush=True)
