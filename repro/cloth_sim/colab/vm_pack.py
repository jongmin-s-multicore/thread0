"""Run on the Colab VM: tar the generated dataset (videos, metadata, logs) into /content/out.tar (no compression: the mp4s are already compressed).
Reads /content/job.json {"out": ..., "pack_splits": "..."} (default: every split folder)."""
import json
import os
import subprocess

job = json.load(open("/content/job.json"))
out = job["out"]
items = [d for d in sorted(os.listdir(out)) if os.path.isdir(os.path.join(out, d))] + [f for f in sorted(os.listdir(out)) if f.startswith("gen_log")]
r = subprocess.run(["tar", "cf", "/content/out.tar", "-C", out] + items, capture_output=True, text=True)
print(r.stdout, r.stderr[-500:])
print(subprocess.run("ls -la /content/out.tar; du -sh " + out, shell=True, capture_output=True, text=True).stdout)
