"""Paths and records shared by the fixed-token scripts (results/lab/fixed_token/). Every path can be set by an environment variable, so the same files run on
this machine and on the super hosts (work root /home/inner/labmgr/root there, data at the same /data/dinowm/data):
  FT_ROOT        the work root (default: three folders above this file, i.e. the folder that holds results/)
  FT_REPO_CLOTH  the DINO-WM checkout of the cloth runs (default $FT_ROOT/thread0-clothsize: the checkout of all9-lr's predictor_multi_lr.py)
  FT_REPO_PHY    the DINO-WM checkout of the PhyWorld runs (default $FT_ROOT/thread0-phyworld: repro/phyworld/common.py, datasets/phyworld_dset.py)
  FT_DATA        the data root (default /data/dinowm/data)
  FT_TRAIN       the train_runs folder (default $FT_ROOT/train_runs)
"""
import json
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("FT_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
REPO_CLOTH = os.environ.get("FT_REPO_CLOTH", os.path.join(ROOT, "thread0-clothsize"))
REPO_PHY = os.environ.get("FT_REPO_PHY", os.path.join(ROOT, "thread0-phyworld"))
DATA = os.environ.get("FT_DATA", "/data/dinowm/data")
TRAIN = os.environ.get("FT_TRAIN", os.path.join(ROOT, "train_runs"))
SIZE_LAW = os.path.join(ROOT, "results", "lab", "size_law")

CLOTH_SLIM = os.path.join(ROOT, "runs", "cloth_size", "slim", "cloth_sim_slim.pt")
CLOTH_BASE = os.path.join(TRAIN, "outputs", "train_cloth_sim_h1f5")            # model_15.pth: the frozen encoder and the shared decoder of every cloth checkpoint
ALL9LR_SPLIT = os.path.join(ROOT, "runs", "lab", "size_law", "train", "out", "train_cloth_sim_h1f5_all9lr_split.json")
PHY_TRAIN_H5 = os.path.join(DATA, "phyworld", "parabola_30K.hdf5")
PHY_EVAL_H5 = os.path.join(DATA, "phyworld", "parabola_eval.hdf5")
PHY_DECODER = os.path.join(TRAIN, "outputs", "phyworld_parabola_h3f1", "decoder_measure", "decoder.pt")


def use_repo(repo):
    """put a DINO-WM checkout first on sys.path (models/, datasets/, repro/...)"""
    for p in (os.path.join(repo, "repro", "eval"), os.path.join(repo, "repro", "colab"), os.path.join(repo, "repro", "phyworld"), repo):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)


def device_record(dev):
    """the V-gpu fields of an output: GPU name, host, torch, python, CUDA_VISIBLE_DEVICES"""
    import torch
    d = torch.device(dev)
    rec = {"device": str(d), "host": socket.gethostname(), "torch": torch.__version__, "python": platform.python_version(),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if d.type == "cuda":
        i = d.index if d.index is not None else torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        rec.update(gpu=torch.cuda.get_device_name(i), gpu_memory_mib=int(p.total_memory // 2**20), cuda=torch.version.cuda)
    else:
        rec["gpu"] = "cpu"
    return rec


def code_sha(files):
    from ft_model import sha256_of
    return {os.path.basename(f) if os.path.dirname(os.path.abspath(f)) == HERE else f: sha256_of(f) for f in files}


def save_atomic(obj, path):
    import torch
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def write_json_atomic(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def rss_record():
    """RAM of this process (VmRSS, RssShmem in MiB) and MemAvailable of the host (AGENTS.md 3.4)"""
    out = {}
    try:
        for line in open("/proc/self/status"):
            k = line.split(":")[0]
            if k in ("VmRSS", "RssShmem", "VmHWM"):
                out[k + "_mib"] = int(line.split()[1]) // 1024
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                out["host_MemAvailable_mib"] = int(line.split()[1]) // 1024
    except OSError:
        pass
    return out
