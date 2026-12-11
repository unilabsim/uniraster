#!/usr/bin/env bash
# Build a precompiled CUDA wheel inside quay.io/pypa/manylinux_2_28_x86_64.
set -euo pipefail

CUDA_VERSION="${CUDA_VERSION:-12-8}"
CUDA_HOME_DIR="/usr/local/cuda-${CUDA_VERSION//-/.}"
PYTHON_BIN="${PYTHON_BIN:-/opt/python/cp311-cp311/bin/python}"

REPO_BASE="https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64"
rpm --import "${REPO_BASE}/D42D0685.pub"
cat > /etc/yum.repos.d/nvidia-cuda.repo <<EOF
[nvidia-cuda]
name=NVIDIA CUDA Repository
baseurl=${REPO_BASE}
enabled=1
gpgcheck=1
gpgkey=${REPO_BASE}/D42D0685.pub
EOF
dnf install -y -q --setopt=install_weak_deps=False \
  "cuda-nvcc-${CUDA_VERSION}" "cuda-cudart-devel-${CUDA_VERSION}"
export PATH="${CUDA_HOME_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME_DIR}/lib64:${LD_LIBRARY_PATH:-}"

nvcc --version

"${PYTHON_BIN}" -m pip install -q "setuptools>=77" wheel build

mkdir -p src/uniraster/_bin
nvcc -O3 --use_fast_math --shared -cudart static -Xcompiler -fPIC -DUNIRASTER_EXPORTS=1 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_100,code=sm_100 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_90,code=compute_90 \
  src/uniraster/_csrc/splitspace_kernels.cu \
  -o src/uniraster/_bin/libuniraster_cuda.so

readelf -d src/uniraster/_bin/libuniraster_cuda.so | grep NEEDED

rm -rf dist_raw
"${PYTHON_BIN}" -m build --wheel --no-isolation --outdir dist_raw
auditwheel repair --plat manylinux_2_28_x86_64 dist_raw/*.whl --wheel-dir dist

wheel="$(ls dist/*.whl)"
case "$(basename "$wheel")" in
  uniraster-*-py3-none-*manylinux_2_28_x86_64*.whl) ;;
  *) echo "Expected a manylinux_2_28_x86_64 wheel, got: $wheel" >&2; exit 1 ;;
esac

"${PYTHON_BIN}" -m pip install -q --no-deps --force-reinstall "$wheel"
"${PYTHON_BIN}" - <<'EOF'
import ctypes
from importlib.metadata import version
from importlib.resources import files

import uniraster

so_path = files("uniraster").joinpath("_bin/libuniraster_cuda.so")
assert so_path.is_file(), f"missing prebuilt CUDA library in {uniraster.__file__}"
lib = ctypes.CDLL(str(so_path))
lib.uniraster_cuda_kernel_version.restype = ctypes.c_int
assert lib.uniraster_cuda_kernel_version() == 0x000100
print(f"Loaded prebuilt CUDA wheel {version('uniraster')}: {so_path}")
EOF

rm -rf dist_raw build
if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
  chown -R "${HOST_UID}:${HOST_GID}" dist src/uniraster/_bin src/uniraster.egg-info
fi
