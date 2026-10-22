#!/bin/bash
# Colab VM (Ubuntu 24.04, Python 3.13, NVIDIA driver with the graphics libraries in /usr/lib64-nvidia) -> what the pyflex .so needs:
#   - CPython 3.9 (the .so is built for it) with numpy, from uv's standalone Python
#   - an EGL vendor file for the NVIDIA EGL library (the VM only has Mesa's)
# Run on the VM (colab exec ... subprocess). Afterwards: /content/py39/bin/python, and workers need
#   LD_LIBRARY_PATH=/usr/lib64-nvidia EGL_GPU=0 PYTHONPATH=/content/pyflex
set -e
command -v uv >/dev/null || pip install -q uv
uv python install 3.9
[ -x /content/py39/bin/python ] || uv venv /content/py39 --python 3.9
uv pip install --python /content/py39/bin/python "numpy<2"
mkdir -p /usr/share/glvnd/egl_vendor.d
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
command -v ffmpeg >/dev/null && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264 && echo "ffmpeg with libx264: ok"
/content/py39/bin/python -c "import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)"
