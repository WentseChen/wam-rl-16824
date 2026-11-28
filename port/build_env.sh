#!/bin/bash
# Build the aarch64 Python environment and run directory for DeltaAI (run once, on a login node).
# PyPI has no aarch64 wheels of sapien, mplib or toppra:
#   sapien  -> the 3.0.3 aarch64 wheel from SAPIEN's GitHub release; its bundled librt/libstdc++/libgcc are replaced
#              by the system ones (the bundled glibc-2.28 librt fails to load, the old libstdc++ segfaults next to torch)
#   toppra  -> built from GitHub source
#   mplib   -> port/mplib_shim (pure Python; only TOPP is used by policy rollouts, see its docstring)
#   torch   -> 2.7.1+cu128 (no aarch64 build of the original 2.5.1+cu121)
set -e
REPO=$(cd $(dirname $0)/.. && pwd)
P=/work/hdd/bjtk/rsonker/wam; W=/work/nvme/bjtk/rsonker/wam
UV=${UV:-$HOME/.local/bin/uv}; export UV_CACHE_DIR=/work/nvme/bjtk/rsonker/.cache/uv
$UV venv -q --python 3.10 $W/venv
# torch is pinned in the same install: on its own, -r req_arm.txt replaces it with a CPU-only build from PyPI
$UV pip install -q --python $W/venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  torch==2.7.1+cu128 -r $REPO/port/req_arm.txt
mkdir -p $W/wheels; WHL=sapien-3.0.3-cp310-cp310-linux_aarch64.whl
[ -s $W/wheels/$WHL ] || curl -sL -o $W/wheels/$WHL https://github.com/haosulab/SAPIEN/releases/download/3.0.3/$WHL
$UV pip install -q --python $W/venv/bin/python $W/wheels/$WHL
L=$W/venv/lib/python3.10/site-packages/sapien.libs
for f in librt-2-4cc790af.28.so:/lib64/librt.so.1 libstdc++-bf6214da.so.6.0.25:/usr/lib64/libstdc++.so.6 libgcc_s-8-20210514-4d0aed74.so.1:/lib64/libgcc_s.so.1; do
  n=${f%%:*}; s=${f#*:}; [ -L $L/$n ] || { mv $L/$n $L/$n.orig; ln -s $s $L/$n; }
done
$UV pip install -q --python $W/venv/bin/python cython "toppra @ git+https://github.com/hungpham2511/toppra@8a2a9252e42089f1082d8d5d69b9852f32d0b338#subdirectory=python"
# run code base: Efficient-WAM's RoboTwin inference package at the pinned commit, with kv_grad.patch
cd $P; [ -d Efficient-WAM ] || git clone -q https://github.com/jiajun613/Efficient-WAM; git -C Efficient-WAM checkout -q 5851bae
rm -rf run_base; mkdir -p run_base; cp -r Efficient-WAM/inference/robotwin/EfficientWAM run_base/
patch -p1 -d run_base/EfficientWAM < $REPO/kv_grad.patch
[ -d RoboTwin ] || git clone -q -b RLinf_support https://github.com/RoboTwin-Platform/RoboTwin.git; git -C RoboTwin checkout -q dca9ec682688821c42944eacd7f5dd9bfb15396f
cd /tmp && PYTHONPATH=$REPO/port/mplib_shim $W/venv/bin/python -c "import sapien, torch, open3d, toppra, mplib; assert torch.version.cuda, 'CPU-only torch'; print('env ok', sapien.__version__, torch.__version__)"
echo "weights and assets: run fetch.sh (see port/README.md)"
