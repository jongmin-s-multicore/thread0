#!/bin/bash
# Build the PyFleX used by repro/cloth_sim: a copy of the AdaptiGraph PyFleX ($PYFLEX_SRC, the tree repro/setup/install_pyflex.sh uses) with
# cloth_sim.patch applied, compiled in the xingyu/softgym docker image like the original build.
#   PYFLEX_SRC=<PyFleX dir> OUT=<new dir> PYENV=<conda env with python 3.9 + pybind11> bash build_patched.sh
# Result: $OUT/PyFleX/bindings/build/pyflex.cpython-39-x86_64-linux-gnu.so (put that folder first on PYTHONPATH).
# The patch: add_sphere takes a colour and a collide flag (the gripper balls are drawn but do not collide), shape colours and hide flags are
# reset by set_scene, DrawShapes checks the colour index, the cloth is drawn with the FleX cloth colours instead of a texture, and scene 29
# reads optional solver substeps / iterations / damping from scene_params[15:18].
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${PYFLEX_SRC:?}" "${OUT:?}" "${PYENV:?}"
mkdir -p "$OUT"
rsync -a --exclude 'bindings/build/' "$PYFLEX_SRC/" "$OUT/PyFleX/"
(cd "$OUT/PyFleX" && patch -p1 < "$HERE/cloth_sim.patch")
docker run --rm --user "$(id -u):$(id -g)" -v "$OUT/PyFleX:/workspace/PyFleX" -v "$PYENV:/workspace/anaconda" xingyu/softgym:latest bash -c '
set -e
export PATH=/workspace/anaconda/bin:$PATH PYFLEXROOT=/workspace/PyFleX
cd /workspace/PyFleX/bindings && mkdir -p build && cd build
/usr/bin/cmake .. -DPYTHON_EXECUTABLE=/workspace/anaconda/bin/python3 -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
make -j8'
ls -la "$OUT/PyFleX/bindings/build/"*.so
