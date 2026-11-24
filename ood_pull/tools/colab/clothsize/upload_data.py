"""Pack cloth_sim splits as tar files (videos + metadata.pt, without .meta/ and .claim/) and upload them to the private
Hugging Face repo <private-repo> (data/<split>.tar). Colab VMs download one file per split instead of 2,001 small files.

usage: python tools/colab/clothsize/upload_data.py <tar dir> <split> [<split> ...]
"""
import os, sys, tarfile, hashlib, time
from huggingface_hub import HfApi

REPO, SRC = os.environ.get("HF_REPO", "<private-repo>"), os.environ.get("DATASET_DIR", os.environ["DINO_WORK"] + "/data") + "/cloth_sim"
out_dir, splits = sys.argv[1], sys.argv[2:]
os.makedirs(out_dir, exist_ok=True)
api = HfApi()
api.create_repo(REPO, private=True, exist_ok=True)
for sp in splits:
    tp = os.path.join(out_dir, f"{sp}.tar")
    names = sorted(n for n in os.listdir(os.path.join(SRC, sp)) if n.endswith(".mp4") or n == "metadata.pt")
    with tarfile.open(tp + ".tmp", "w") as t:
        for n in names:
            t.add(os.path.join(SRC, sp, n), arcname=f"{sp}/{n}")
    os.replace(tp + ".tmp", tp)
    h = hashlib.sha256(open(tp, "rb").read()).hexdigest()
    open(tp + ".sha256", "w").write(f"{h}  {sp}.tar\n")
    print(f"[{time.strftime('%T')}] {sp}: {len(names)} files, {os.path.getsize(tp) / 2**20:.0f} MiB, sha256 {h[:16]}", flush=True)
    for k in range(3):
        try:
            api.upload_file(path_or_fileobj=tp, path_in_repo=f"data/{sp}.tar", repo_id=REPO, commit_message=f"data/{sp}.tar")
            api.upload_file(path_or_fileobj=tp + ".sha256", path_in_repo=f"data/{sp}.tar.sha256", repo_id=REPO, commit_message=f"data/{sp}.tar.sha256")
            break
        except Exception as e:
            print("upload failed, retrying:", repr(e)[:300], flush=True)
            time.sleep(30)
    print(f"[{time.strftime('%T')}] uploaded {sp}", flush=True)
print("UPLOAD DONE", flush=True)
