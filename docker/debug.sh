#!/usr/bin/env bash
set -euo pipefail

# Debug helper to reproduce the builder + runtime stages from
# docker/Dockerfile inside an interactive container: builder dependencies,
# PoseLib/COLMAP/GLOMAP, CUDA extension wheels, runtime libraries, wheel
# installs, then Python dependencies.
#
# Usage (inside a container based on pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel
# or a close equivalent):
#   bash docker/debug.sh              # from the repo root if mounted
# or, if the repo is mounted at /app:
#   cd /app && bash docker/debug.sh
#
# Python packages come from the same files as the image's, exported from the locks by
# docker/requirements.sh, and uv installs them into ${WORKDIR}/venv (needs uv on PATH).
#
# You can override these environment variables (must roughly match
# docker/Dockerfile):
#   CMAKE_CUDA_ARCHITECTURES (default: 75;80;86;89;90)
#   TORCH_CUDA_ARCH_LIST     (default: 7.5;8.0;8.6;8.9;9.0+PTX)
#   MAX_JOBS             (default: 8)
#   WORKDIR              (default: current working directory)
#   REQUIREMENTS_DIR     (default: ${WORKDIR}/requirements, exported if missing)
#   PYTHON_VERSION       (default: 3.11.18)
#   INSTALL_OPTIONAL_DEPS (default: ON)
#   INSTALL_SYSTEM_DEPS   (default: ON)
#   INSTALL_PYTHON_DEPS   (default: ON)

DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-75;80;86;89;90}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0+PTX}"
CXXFLAGS="${CXXFLAGS:--O3 -DNDEBUG}"
MAX_JOBS="${MAX_JOBS:-8}"
WORKDIR="${WORKDIR:-$PWD}"
INSTALL_OPTIONAL_DEPS="${INSTALL_OPTIONAL_DEPS:-ON}"
INSTALL_SYSTEM_DEPS="${INSTALL_SYSTEM_DEPS:-ON}"
INSTALL_PYTHON_DEPS="${INSTALL_PYTHON_DEPS:-ON}"
REQUIREMENTS_DIR="${REQUIREMENTS_DIR:-${WORKDIR}/requirements}"
WITH_GUI="${WITH_GUI:-ON}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11.18}"
COMPILE_POSELIB="${COMPILE_POSELIB:-ON}"
COMPILE_COLMAP="${COMPILE_COLMAP:-ON}"
COMPILE_GLOMAP="${COMPILE_GLOMAP:-ON}"
COMPILE_TCNN="${COMPILE_TCNN:-ON}"
COMPILE_NVDIFFRAST="${COMPILE_NVDIFFRAST:-ON}"
COMPILE_GSPLAT="${COMPILE_GSPLAT:-${INSTALL_OPTIONAL_DEPS}}"

run_step() {
  local step_id="$1"; shift
  local label="$1"; shift
  echo "[step ${step_id}] BEGIN: ${label}" >&2
  if "$@"; then
    echo "[step ${step_id}] OK: ${label}" >&2
  else
    local code=$?
    echo "[step ${step_id}] FAILED (${code}): ${label}" >&2
    return "${code}"
  fi
}

echo "=== debug.sh: settings ==="
echo "WORKDIR               = ${WORKDIR}"
echo "CMAKE_CUDA_ARCHITECTURES = ${CMAKE_CUDA_ARCHITECTURES}"
echo "TORCH_CUDA_ARCH_LIST  = ${TORCH_CUDA_ARCH_LIST}"
echo "REQUIREMENTS_DIR      = ${REQUIREMENTS_DIR}"
echo "CXXFLAGS              = ${CXXFLAGS}"
echo "MAX_JOBS              = ${MAX_JOBS}"
echo "INSTALL_OPTIONAL_DEPS = ${INSTALL_OPTIONAL_DEPS}"
echo "INSTALL_SYSTEM_DEPS   = ${INSTALL_SYSTEM_DEPS}"
echo "INSTALL_PYTHON_DEPS   = ${INSTALL_PYTHON_DEPS}"
echo "COMPILE_POSELIB       = ${COMPILE_POSELIB}"
echo "COMPILE_COLMAP        = ${COMPILE_COLMAP}"
echo "COMPILE_GLOMAP        = ${COMPILE_GLOMAP}"
echo "COMPILE_TCNN          = ${COMPILE_TCNN}"
echo "COMPILE_NVDIFFRAST    = ${COMPILE_NVDIFFRAST}"
echo "COMPILE_GSPLAT        = ${COMPILE_GSPLAT}"
echo

# Library refs (tags or commits). Can be overridden via env vars.
: "${POSELIB_REF:=7e9f5f53372e43f89655040d4dfc4a00e5ace11c}"  # ~= PoseLib 2.0.2
: "${COLMAP_REF:=c5f9cefc87e5dd596b638e4cee0ff543c7d14755}"   # ~= COLMAP 3.12.6
: "${GLOMAP_REF:=0edb1b8435e0f9a594318908b81a31f078a51bf7}"   # ~= GLOMAP 1.2.0
: "${TCNN_REF:=32507f059d7abc8c13f5df81ea9597b70923ee44}"     # ~= tiny-cuda-nn 1.7
: "${NVDIFFRAST_REF:=253ac4fcea7de5f396371124af597e6cc957bfae}"
: "${GSPLAT_VERSION:=1.4.0}"
: "${IDARB_REF:=df26b90e6ea47b803e1281fd9eed63cf00bb11a4}"
: "${ROMAV2_REF:=95c9968145c8906b7b59383258e9f73b02853d89}"

if [ "${INSTALL_SYSTEM_DEPS}" = "ON" ]; then
  echo "=== Step 0: install build dependencies (Dockerfile builder stage) ==="
  if [ "$(id -u)" -ne 0 ]; then
	echo "WARNING: debug.sh is running as non-root (uid $(id -u))."
	echo "         Step 0 (apt-get) will likely fail. For full reproduction,"
	echo "         run this script as root inside the container."
	echo
  fi

  run_step 0 "apt-get build deps (core)" bash -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends --no-install-suggests \
      git cmake ninja-build build-essential ccache \
      libboost-program-options-dev libboost-graph-dev libboost-system-dev \
      libboost-filesystem-dev libeigen3-dev libflann-dev libfreeimage-dev \
      libmetis-dev libgoogle-glog-dev libsqlite3-dev libglew-dev \
      libcgal-dev libceres-dev libcurl4-openssl-dev
  '
  if [ "${WITH_GUI:-ON}" = "ON" ]; then
    run_step 0a "apt-get build deps (qt)" bash -c '
      export DEBIAN_FRONTEND=noninteractive
      apt-get update
      apt-get install -y --no-install-recommends --no-install-suggests \
        qtbase5-dev libqt5opengl5-dev
    '
  else
    echo "=== Step 0a: SKIPPED Qt build deps (WITH_GUI=${WITH_GUI}) ==="
  fi
else
  echo "=== Step 0: SKIPPED (INSTALL_SYSTEM_DEPS=${INSTALL_SYSTEM_DEPS}) ==="
fi
echo

echo "=== Toolchain versions ==="
python --version || true
cmake --version || true
ninja --version || true
git --version || true
nvidia-smi || true
echo

mkdir -p "${WORKDIR}/git" "${WORKDIR}/wheels"
cd "${WORKDIR}/git"

if [ "${COMPILE_POSELIB}" = "ON" ]; then
  echo "=== Step 1: build and install PoseLib (exact Dockerfile match, approx. PoseLib 2.0.2) ==="
  rm -rf PoseLib
  run_step 1a "clone PoseLib" git clone --recursive https://github.com/PoseLib/PoseLib.git
  cd PoseLib
  run_step 1b "checkout PoseLib ref" git checkout "${POSELIB_REF}"
  git submodule update --init --recursive
  echo "PoseLib HEAD: $(git rev-parse HEAD)" || true
  run_step 1c "cmake PoseLib" cmake . -B build -GNinja \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${WORKDIR}/poselib"
  run_step 1d "ninja PoseLib" ninja -C build install -j"${MAX_JOBS}"
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 1: SKIPPED (COMPILE_POSELIB=${COMPILE_POSELIB}) ==="
fi

if [ "${COMPILE_COLMAP}" = "ON" ]; then
  echo "=== Step 2: build and install COLMAP (exact Dockerfile match, approx. COLMAP 3.12.6) ==="
  rm -rf colmap
  run_step 2a "clone COLMAP" git clone https://github.com/colmap/colmap.git
  cd colmap
  run_step 2b "checkout COLMAP ref" git checkout "${COLMAP_REF}"
  echo "COLMAP HEAD: $(git rev-parse HEAD)" || true
  run_step 2c "cmake COLMAP" cmake . -B build -GNinja \
    -DCMAKE_PREFIX_PATH="${WORKDIR}/poselib;/usr/local" \
    -DFETCH_POSELIB=OFF \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" \
    -DGUI_ENABLED="${WITH_GUI}" \
    -DCMAKE_INSTALL_PREFIX="${WORKDIR}/colmap"
  run_step 2d "ninja COLMAP" ninja -C build install -j"${MAX_JOBS}"
  echo "COLMAP installed to: ${WORKDIR}/colmap"
  echo "COLMAP config files:"
  find "${WORKDIR}/colmap" -maxdepth 6 -name "colmap-config.cmake" || true
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 2: SKIPPED (COMPILE_COLMAP=${COMPILE_COLMAP}) ==="
fi

if [ "${COMPILE_GLOMAP}" = "ON" ]; then
  echo "=== Step 3: build and install GLOMAP (exact Dockerfile match, approx. GLOMAP 1.2.0) ==="
  rm -rf glomap
  run_step 3a "clone GLOMAP" git clone https://github.com/colmap/glomap.git
  cd glomap
  run_step 3b "checkout GLOMAP ref" git checkout "${GLOMAP_REF}"
  echo "GLOMAP HEAD: $(git rev-parse HEAD)" || true
  run_step 3c "cmake GLOMAP" cmake . -B build -GNinja \
    -DFETCH_POSELIB=OFF \
    -DFETCH_COLMAP=OFF \
    -DCMAKE_PREFIX_PATH="${WORKDIR}/poselib;${WORKDIR}/colmap;/usr/local" \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" \
    -DCMAKE_INSTALL_PREFIX="${WORKDIR}/glomap"
  echo "GLOMAP CMake configure completed; starting build/install..."
  run_step 3d "ninja GLOMAP" ninja -C build install -j"${MAX_JOBS}"
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 3: SKIPPED (COMPILE_GLOMAP=${COMPILE_GLOMAP}) ==="
fi

if [ "${COMPILE_TCNN}" = "ON" ]; then
  echo "=== Step 4: build tiny-cuda-nn wheel (exact Dockerfile match, approx. tiny-cuda-nn 1.7) ==="
  rm -rf tiny-cuda-nn
  run_step 4a "clone tiny-cuda-nn" git clone --recursive https://github.com/nvlabs/tiny-cuda-nn.git
  cd tiny-cuda-nn
  run_step 4b "checkout tiny-cuda-nn SHA" git checkout "${TCNN_REF}"
  git submodule update --init --recursive
  echo "tiny-cuda-nn HEAD: $(git rev-parse HEAD)" || true
  cd bindings/torch
  run_step 4c "build tiny-cuda-nn wheel" bash -c 'TCNN_CUDA_ARCHITECTURES="'"${CMAKE_CUDA_ARCHITECTURES}"'" MAX_JOBS="'"${MAX_JOBS}"'" pip wheel . --no-build-isolation --no-deps -w "'"${WORKDIR}/wheels"'"'
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 4: SKIPPED (COMPILE_TCNN=${COMPILE_TCNN}) ==="
fi

if [ "${COMPILE_NVDIFFRAST}" = "ON" ]; then
  echo "=== Step 4d: build nvdiffrast wheel (exact Dockerfile ref) ==="
  rm -rf nvdiffrast
  run_step 4d1 "clone nvdiffrast" git clone https://github.com/NVlabs/nvdiffrast.git
  cd nvdiffrast
  run_step 4d2 "checkout nvdiffrast ref" git checkout "${NVDIFFRAST_REF}"
  echo "nvdiffrast HEAD: $(git rev-parse HEAD)" || true
  run_step 4d3 "build nvdiffrast wheel" bash -c 'TORCH_CUDA_ARCH_LIST="'"${TORCH_CUDA_ARCH_LIST}"'" MAX_JOBS="'"${MAX_JOBS}"'" pip wheel . --no-build-isolation --no-deps -w "'"${WORKDIR}/wheels"'"'
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 4d: SKIPPED (COMPILE_NVDIFFRAST=${COMPILE_NVDIFFRAST}) ==="
fi

if [ "${COMPILE_GSPLAT}" = "ON" ]; then
  echo "=== Step 4e: build gsplat wheel (exact Dockerfile version) ==="
  rm -rf gsplat
  run_step 4e1 "clone gsplat" git clone https://github.com/nerfstudio-project/gsplat.git
  cd gsplat
  run_step 4e2 "checkout gsplat tag" git checkout "v${GSPLAT_VERSION}"
  run_step 4e2a "update gsplat submodules" git submodule update --init --recursive
  echo "gsplat HEAD: $(git rev-parse HEAD)" || true
  run_step 4e3 "build gsplat wheel" bash -c 'TORCH_CUDA_ARCH_LIST="'"${TORCH_CUDA_ARCH_LIST}"'" MAX_JOBS="'"${MAX_JOBS}"'" pip wheel . --no-build-isolation --no-deps -w "'"${WORKDIR}/wheels"'"'
  cd "${WORKDIR}/git"
  echo
else
  echo "=== Step 4e: SKIPPED (COMPILE_GSPLAT=${COMPILE_GSPLAT}) ==="
fi

if [ "${INSTALL_SYSTEM_DEPS}" = "ON" ]; then
  echo "=== Step 5: install runtime libraries (Dockerfile runtime stage) ==="
  run_step 5 "apt-get runtime libs (core)" bash -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends --no-install-suggests \
      ca-certificates ffmpeg git libatomic1 libboost-filesystem1.74.0 \
      libboost-program-options1.74.0 libboost-system1.74.0 libceres2 libcurl4 \
      libfreeimage3 libglew2.2 libgoogle-glog0v5 libopengl0 libsqlite3-0 libvulkan1
  '
  if [ "${WITH_GUI:-ON}" = "ON" ]; then
    run_step 5a "apt-get runtime libs (qt)" bash -c '
      export DEBIAN_FRONTEND=noninteractive
      apt-get update
      apt-get install -y --no-install-recommends --no-install-suggests \
        libqt5core5a libqt5gui5 libqt5opengl5 libqt5widgets5
    '
  else
    echo "=== Step 5a: SKIPPED Qt runtime libs (WITH_GUI=${WITH_GUI}) ==="
  fi
else
  echo "=== Step 5: SKIPPED (INSTALL_SYSTEM_DEPS=${INSTALL_SYSTEM_DEPS}) ==="
fi

echo
if [ "${INSTALL_PYTHON_DEPS}" = "ON" ]; then
  REQ="${REQUIREMENTS_DIR}"
  if [ ! -f "${REQ}/core.txt" ]; then
    run_step 6 "export requirements from the locks" "${DOCKER_DIR}/requirements.sh" "${REQ}"
  fi

  echo "=== Step 7: core Python deps (Dockerfile torch and core layers) ==="
  venv="${WORKDIR}/venv"
  run_step 7a "create the main venv" uv venv --clear --python "${PYTHON_VERSION}" "${venv}"
  run_step 7b "install torch and CUDA libraries" \
    uv pip install --python "${venv}" --no-deps -r "${REQ}/pylock.torch.toml"
  run_step 7c "install core" uv pip install --python "${venv}" --no-deps -r "${REQ}/pylock.core.toml"

  echo "=== Step 8: CUDA extension wheels from ${WORKDIR}/wheels ==="
  shopt -s nullglob
  core_wheels=("${WORKDIR}"/wheels/tinycudann-*.whl "${WORKDIR}"/wheels/nvdiffrast-*.whl)
  if [ "${#core_wheels[@]}" -gt 0 ]; then
    run_step 8 "install tiny-cuda-nn and nvdiffrast wheels" \
      uv pip install --python "${venv}" --no-deps "${core_wheels[@]}"
  else
    echo "WARNING: no tiny-cuda-nn or nvdiffrast wheel under ${WORKDIR}/wheels" >&2
  fi

  variant=core
  if [ "${INSTALL_OPTIONAL_DEPS}" = "ON" ]; then
    variant=full
    echo "=== Step 9: optional Python deps (Dockerfile optional layers) ==="
    run_step 9a "install full" uv pip install --python "${venv}" --no-deps -r "${REQ}/pylock.full.toml"
    run_step 9b "build the fpsample wheel" \
      pip wheel --no-deps --require-hashes -r "${REQ}/fpsample-hashed.txt" -w "${WORKDIR}/wheels"
    optional_wheels=("${WORKDIR}"/wheels/gsplat-*.whl "${WORKDIR}"/wheels/fpsample-*.whl)
    run_step 9c "install gsplat and fpsample wheels" \
      uv pip install --python "${venv}" --no-deps "${optional_wheels[@]}"

    hloc_ref="$(sed -n 's/^hloc @ git+.*@\([0-9a-f]\{40\}\) .*/\1/p' "${REQ}/sources.txt")"
    rm -rf Hierarchical-Localization
    run_step 9d "clone hloc" git clone --recursive https://github.com/cvg/Hierarchical-Localization.git
    cd Hierarchical-Localization
    run_step 9e "checkout hloc ${hloc_ref}" git checkout "${hloc_ref}"
    git submodule update --init --recursive
    run_step 9f "install hloc (editable)" \
      uv pip install --python "${venv}" --no-deps --no-build-isolation -e .
    cd "${WORKDIR}/git"

    echo "=== Step 10: IDArb venv ==="
    rm -rf "${WORKDIR}/idarb" IDArb
    run_step 10a "create IDArb venv" uv venv --python "${venv}/bin/python" "${WORKDIR}/idarb"
    run_step 10b "install IDArb deps" \
      uv pip install --python "${WORKDIR}/idarb" --no-deps -r "${REQ}/pylock.idarb.toml"
    run_step 10c "link the main environment's packages" "${venv}/bin/python" \
      "${DOCKER_DIR}/link_shared.py" "${REQ}/idarb-linked.txt" \
      "${WORKDIR}/idarb/lib/python3.11/site-packages"
    run_step 10d "check IDArb venv" uv pip check --python "${WORKDIR}/idarb"
    git init -q IDArb
    run_step 10e "fetch IDArb ${IDARB_REF}" git -C IDArb fetch -q --depth 1 https://github.com/Lizb6626/IDArb.git "${IDARB_REF}"
    git -C IDArb checkout -q FETCH_HEAD
    echo "IDArb: IDARB_PYTHON=${WORKDIR}/idarb/bin/python IDARB_ROOT=${WORKDIR}/git/IDArb"

    echo "=== Step 10f: priors venv ==="
    rm -rf "${WORKDIR}/priors"
    run_step 10f "create priors venv" uv venv --python "${venv}/bin/python" "${WORKDIR}/priors"
    run_step 10g "install priors deps" \
      uv pip install --python "${WORKDIR}/priors" --no-deps -r "${REQ}/pylock.priors.toml"
    run_step 10h "install priors VCS packages" \
      uv pip install --python "${WORKDIR}/priors" --no-deps -r "${REQ}/priors-vcs.txt"
    run_step 10i "link the main environment's packages" "${venv}/bin/python" \
      "${DOCKER_DIR}/link_shared.py" "${REQ}/priors-linked.txt" \
      "${WORKDIR}/priors/lib/python3.11/site-packages"
    run_step 10j "declare the left out packages" "${WORKDIR}/priors/bin/python" \
      "${DOCKER_DIR}/absent_packages.py" "${REQ}/priors-absent.txt"
    run_step 10k "check priors venv" uv pip check --python "${WORKDIR}/priors"
    echo "priors: MONO_PRIORS_PYTHON=${WORKDIR}/priors/bin/python"

    echo "=== Step 10l: RoMa v2 ==="
    rm -rf RoMaV2
    git init -q RoMaV2
    run_step 10l "fetch RoMa v2 ${ROMAV2_REF}" git -C RoMaV2 fetch -q --depth 1 https://github.com/Parskatt/RoMaV2.git "${ROMAV2_REF}"
    git -C RoMaV2 checkout -q FETCH_HEAD
    echo "RoMa v2: ROMAV2_ROOT=${WORKDIR}/git/RoMaV2"
  else
    echo "=== Step 9-10: SKIPPED (INSTALL_OPTIONAL_DEPS=${INSTALL_OPTIONAL_DEPS}) ==="
  fi

  echo "=== Step 11: VCS packages and final check (Dockerfile last Python layers) ==="
  run_step 11a "install VCS packages" \
    uv pip install --python "${venv}" --no-deps -r "${REQ}/${variant}-vcs.txt"
  run_step 11b "declare the left out packages" "${venv}/bin/python" \
    "${DOCKER_DIR}/absent_packages.py" "${REQ}/${variant}-absent.txt"
  run_step 11c "uv pip check" uv pip check --python "${venv}"
else
  echo "=== Step 6-11: SKIPPED (INSTALL_PYTHON_DEPS=${INSTALL_PYTHON_DEPS}) ==="
fi

echo
echo "=== debug.sh completed successfully ==="
echo "Artifacts:"
echo "  PoseLib  : ${WORKDIR}/poselib"
echo "  COLMAP   : ${WORKDIR}/colmap"
echo "  GLOMAP   : ${WORKDIR}/glomap"
echo "  wheels   : ${WORKDIR}/wheels"
echo "  requirements: ${REQUIREMENTS_DIR}"
