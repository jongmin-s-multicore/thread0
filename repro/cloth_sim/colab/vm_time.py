"""Run on the Colab VM with `colab exec -s NAME -f vm_time.py`: cost per episode for the settings in /content/job.json
{"configs": [{"substeps": 10, "solver_substeps": 8, "solver_iters": 50}, ...], "episodes": 2, "size": "mid"}"""
import json
import os
import subprocess

job = json.load(open("/content/job.json"))
env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia:" + os.environ.get("LD_LIBRARY_PATH", ""), EGL_GPU="0", PYTHONPATH="/content/pyflex", OMP_NUM_THREADS="1")
env.pop("DISPLAY", None)
r = subprocess.run(["/content/py39/bin/python", "/content/clothsim/time_configs.py", json.dumps(job["configs"]), str(job.get("episodes", 2)), job.get("size", "mid")], env=env, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:])
