#!/usr/bin/env bash
# Install Pixal3D into the folder $1, outside mini-mesh's own environment. Called by
# `create.py install pixal3d`, which shows the licences first.
#
# Needs an NVIDIA driver, git, curl and uv; the compiler and the CUDA toolkit go into the folder too.
# Finished steps are skipped, so an interrupted installation continues where it stopped. Weights go to
# the Hugging Face cache (HF_HOME) and the torch.hub cache (TORCH_HOME).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${1:?Usage: install.sh FOLDER}"
# A CUDA compiler process takes up to 3 GB, more than cores are the limit on most machines.
jobs=$(($(awk '/^MemAvailable/ {print $2}' /proc/meminfo) / 4000000))
[[ "$jobs" -le "$(nproc)" ]] || jobs="$(nproc)"
[[ "$jobs" -ge 1 ]] || jobs=1
jobs="${MAX_JOBS:-$jobs}"

PIXAL3D_REF=f7cf38429b0bd264f1995f0f8743a88b1c728b94
TRELLIS2_REF=75fbf0183001ed9876c8dbb35de6b68552ee08bd # for o-voxel
CUMESH_REF=12289e1062f0603f2f0d0771b02e1395d247f26f
FLEXGEMM_REF=6dd94a859c26ee8246888502eada3dd8ad85532e
NVDIFFRAST_REF=253ac4fcea7de5f396371124af597e6cc957bfae # as in scripts/build.sh
NATTEN_REF=506816a1b6b6bb9557466f0411dc4f0bc256cb3c     # v0.21.0
NAF_REF=37f2dfc180f2de53d98bd601109c0da0dd6b0f43
MICROMAMBA=https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
MICROMAMBA_SHA256=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d

step() { printf '\n[%s] %s\n' "$(date +%T)" "$1"; }

die() {
  echo "[ERROR]: $1" >&2
  exit 1
}

# checkout <url> <folder> <commit>: that commit alone, with its submodules
checkout() {
  local source="$target/src/$2"
  [[ -d "$source/.git" ]] || {
    git init -q "$source"
    git -C "$source" remote add origin "$1"
  }
  [[ "$(git -C "$source" rev-parse -q --verify HEAD || true)" != "$3" ]] || return 0
  git -C "$source" fetch -q --depth 1 origin "$3"
  git -C "$source" checkout -q --detach FETCH_HEAD
  git -C "$source" submodule update -q --init --recursive --depth 1
}

# extension <module> <folder>: build a CUDA extension unless it imports already
extension() {
  "$env/bin/python" -c "import torch, $1" 2>/dev/null && return
  echo "building $1"
  uv pip install -q --python "$env/bin/python" --no-build-isolation --no-deps "$target/src/$2"
}

for tool in git curl uv nvidia-smi; do
  command -v "$tool" >/dev/null || die "$tool is missing"
done
arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0)"
[[ "${arch%%.*}" -le 9 ]] || die "Compute capability $arch needs a newer CUDA than the 12.4 this installs (RTX 50 cards)"

mkdir -p "$target/bin" "$target/src"
target="$(cd "$target" && pwd)"
env="$target/env"

step "Compilers"
if [[ ! -x "$env/bin/nvcc" ]]; then
  curl -fsSL "$MICROMAMBA" -o "$target/bin/micromamba"
  echo "$MICROMAMBA_SHA256  $target/bin/micromamba" | sha256sum -c --quiet
  chmod +x "$target/bin/micromamba"
  MAMBA_ROOT_PREFIX="$target/mamba" "$target/bin/micromamba" create -y -q -p "$env" -c conda-forge \
    python=3.10 gcc=12 gxx=12 ninja cmake cuda-version=12.4 cuda-nvcc cuda-cudart-dev \
    cuda-driver-dev cuda-nvrtc-dev cuda-profiler-api libcublas-dev \
    libcufft-dev libcurand-dev libcusolver-dev libcusparse-dev
  rm -rf "$target/mamba"
fi
# What activating the environment would set. Its scripts are not written for errexit and nounset.
export CONDA_PREFIX="$env" PATH="$env/bin:$PATH"
set +eu
for script in "$env"/etc/conda/activate.d/*.sh; do
  # shellcheck source=/dev/null
  source "$script"
done
set -eu
export CUDA_HOME="$env"
export CPATH="$env/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$env/targets/x86_64-linux/lib:$env/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="$arch" MAX_JOBS="$jobs" CMAKE_BUILD_PARALLEL_LEVEL="$jobs"

step "Python packages"
uv pip install -q --python "$env/bin/python" --require-hashes --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match -r "$here/requirements.txt"

step "Sources"
checkout https://github.com/TencentARC/Pixal3D.git Pixal3D "$PIXAL3D_REF"
checkout https://github.com/microsoft/TRELLIS.2.git TRELLIS.2 "$TRELLIS2_REF"
checkout https://github.com/JeffreyXiang/CuMesh.git CuMesh "$CUMESH_REF"
checkout https://github.com/JeffreyXiang/FlexGEMM.git FlexGEMM "$FLEXGEMM_REF"
checkout https://github.com/NVlabs/nvdiffrast.git nvdiffrast "$NVDIFFRAST_REF"
checkout https://github.com/SHI-Labs/NATTEN.git NATTEN "$NATTEN_REF"
checkout https://github.com/valeoai/NAF.git NAF "$NAF_REF"

step "CUDA extensions for compute capability $arch, $jobs at a time"
extension nvdiffrast.torch nvdiffrast
extension cumesh CuMesh
extension flex_gemm FlexGEMM
extension o_voxel TRELLIS.2/o-voxel
# Hundreds of files, but small ones. The folder keeps them for the next try if this is cut off.
mkdir -p "$target/build-natten"
NATTEN_CUDA_ARCH="$arch" NATTEN_N_WORKERS="$((jobs * 3))" NATTEN_BUILD_DIR="$target/build-natten" \
  CMAKE_BUILD_PARALLEL_LEVEL="$((jobs * 3))" extension natten NATTEN
rm -rf "$target/build-natten"

step "Weights (27 GB, kept in the Hugging Face cache)"
"$env/bin/python" "$here/generate.py" --download

step "Pixal3D is installed in $target"
