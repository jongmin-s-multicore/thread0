# Colab VM: one training job of the cloth-size experiment (tools/colab/clothsize/jobs.json, sent as /content/up/job.json).
# Code: /content/up/code.tar.gz (git archive of branch hanbin5/ood-pull, commit in CODE_COMMIT). Data: data/<split>.tar of the
# private Hugging Face repo <private-repo> (the VM is logged in by colab_new.sh), checked with its sha256.
# The job writes /content/out/DONE and keeps the kernel busy, because the output stream of `colab exec` can stop while the job
# goes on and an idle kernel is reclaimed after about 20 minutes (AGENTS.md 3.5). Weights and logs also go to
# <private-repo> runs/<job>/ before DONE.
import os, json, glob, hashlib, subprocess, tarfile, time
t0 = time.time()
UP, OUT, DATA = "/content/up", "/content/out", "/content/data"
REPO = os.environ.get("HF_REPO", "<private-repo>")
J = json.load(open(f"{UP}/job.json"))
os.makedirs(OUT, exist_ok=True)


def say(*a):
    print(f"[{time.strftime('%T')} +{time.time() - t0:.0f}s]", *a, flush=True)


def sh(c, log=None, live=True):
    say("$", c[:300])
    p = subprocess.Popen(["bash", "-c", c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    f = open(log, "a") if log else None
    for line in p.stdout:
        if f:
            f.write(line); f.flush()
        if live and (not log or line.startswith(("{", "train:", "valid:", "a0", "a1", "a2", "ind_", "extra split", "encoding took", "split identical",
                                                   "Traceback", "Error", "done", "RuntimeError", "  File", "torch.", "CUDA"))):
            print(line.rstrip()[:700], flush=True)
    p.wait()
    say(f"-> exit {p.returncode}")
    return p.returncode


def finish(rc, why=""):
    open(f"{OUT}/DONE", "w").write(f"{rc} {why}".strip())
    say("JOB DONE", rc, why)
    while time.time() - t0 < 20 * 3600:  # keep the kernel busy until the local driver stops the session
        time.sleep(30)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2; df -h /content | tail -1")
sh("pip -q install einops omegaconf hydra-core decord 2>&1 | tail -1; "
   "python -c 'import einops, omegaconf, hydra, decord, torch, huggingface_hub as h; print(\"deps ok\", torch.__version__, torch.cuda.get_device_name(0), h.__version__)'")
sh(f"rm -rf /content/thread0 && mkdir -p /content/thread0 && tar -xzf {UP}/code.tar.gz -C /content/thread0 && echo code $(cat /content/thread0/CODE_COMMIT)")

from huggingface_hub import hf_hub_download, HfApi
for sp in J["splits"]:
    for k in range(5):
        try:
            p = hf_hub_download(REPO, f"data/{sp}.tar", local_dir="/content/dl")
            ref = open(hf_hub_download(REPO, f"data/{sp}.tar.sha256", local_dir="/content/dl")).read().split()[0]
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            assert h == ref, f"sha256 {h[:16]} != {ref[:16]}"
            with tarfile.open(p) as t:
                t.extractall(f"{DATA}/cloth_sim")
            os.remove(p)
            n = len(glob.glob(f"{DATA}/cloth_sim/{sp}/*.mp4"))
            say(f"data {sp}: {n} videos, sha256 ok")
            break
        except Exception as e:
            say(f"data {sp} failed (try {k + 1}): {repr(e)[:300]}")
            time.sleep(20 * (k + 1))
    else:
        finish(1, f"no data {sp}")

rc = sh(f"cd /content/thread0 && {J['env']} python {J['cmd']}", log=f"{OUT}/train.log")
api = HfApi()
files = [f for f in glob.glob(f"{OUT}/*") if not f.endswith(("_state.pt", "DONE")) and os.path.isfile(f)]
for k in range(3):
    try:
        for f in files:
            api.upload_file(path_or_fileobj=f, path_in_repo=f"runs/{J['name']}/{os.path.basename(f)}", repo_id=REPO,
                            commit_message=f"runs/{J['name']}/{os.path.basename(f)}")
        say(f"uploaded {len(files)} files to {REPO} runs/{J['name']}")
        break
    except Exception as e:
        say(f"upload failed (try {k + 1}): {repr(e)[:300]}")
        time.sleep(30)
finish(rc)
