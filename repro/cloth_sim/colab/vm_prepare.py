"""Run on the Colab VM with `colab exec`: unpack the uploaded code and the pyflex .so, then run vm_setup.sh (Python 3.9 venv, EGL vendor file).
Expects /content/code.tar.gz (the repro/cloth_sim folder), /content/pyflex.so and /content/vm_setup.sh."""
import os
import subprocess

for c in ["mkdir -p /content/clothsim /content/pyflex /content/logs",
          "tar xzf /content/code.tar.gz -C /content/clothsim && ls /content/clothsim",
          "cp /content/pyflex.so /content/pyflex/pyflex.cpython-39-x86_64-linux-gnu.so && ls -la /content/pyflex",
          "bash /content/vm_setup.sh",
          "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; nproc; free -g | sed -n 2p"]:
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print("$", c.split("&&")[0][:100], "->", r.returncode)
    print((r.stdout + r.stderr)[-1500:], flush=True)
    if r.returncode:
        raise SystemExit(f"PREPARE_FAILED: {c}")
print("PREPARE_OK")
