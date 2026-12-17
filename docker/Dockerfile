# syntax=docker/dockerfile:1.7

ARG BUILDER_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
ARG RUNTIME_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

############################
# Builder stage
############################
FROM ${BUILDER_IMAGE} AS builder

SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

LABEL org.opencontainers.image.title="hummat/colmap-glomap"
LABEL org.opencontainers.image.description="COLMAP, GLOMAP, tiny-cuda-nn base image"
LABEL org.opencontainers.image.source="https://github.com/hummat/mini-mesh"

ARG WORKDIR=/workspace
ARG CMAKE_CUDA_ARCHITECTURES=75;80;86;89;90
ARG TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0+PTX
ARG MAX_JOBS=8
ARG CXXFLAGS="-O3 -DNDEBUG"
ARG WITH_GUI=ON
ARG NVDIFFRAST_REF=253ac4fcea7de5f396371124af597e6cc957bfae

ENV QT_XCB_GL_INTEGRATION=xcb_egl
ENV CUDA_HOME=/usr/local/cuda
ENV CCACHE_DIR=/root/.cache/ccache

# Avoid conda Boost 1.87, force system Boost 1.74
RUN conda remove -y boost boost-cpp || true
ENV BOOST_ROOT=/usr \
    BOOST_INCLUDEDIR=/usr/include \
    BOOST_LIBRARYDIR=/usr/lib/x86_64-linux-gnu

RUN apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    git \
    cmake \
    ninja-build \
    build-essential \
    ccache \
    libboost-program-options-dev \
    libboost-graph-dev \
    libboost-system-dev \
    libboost-filesystem-dev \
    libeigen3-dev \
    libflann-dev \
    libfreeimage-dev \
    libmetis-dev \
    libgoogle-glog-dev \
    libsqlite3-dev \
    libglew-dev \
    libcgal-dev \
    libceres-dev \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Qt build deps only if we build the GUI
RUN if [ "$WITH_GUI" = "ON" ]; then \
    apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    qtbase5-dev \
    libqt5opengl5-dev \
    && rm -rf /var/lib/apt/lists/* ; \
    fi

RUN mkdir -p /workspace/git

# PoseLib 2.0.2
RUN --mount=type=cache,target=/root/.cache/ccache,sharing=locked \
    cd /workspace/git && git clone --recursive https://github.com/PoseLib/PoseLib.git PoseLib && cd PoseLib && \
    git checkout 7e9f5f53372e43f89655040d4dfc4a00e5ace11c && \
    git submodule update --init --recursive && \
    cmake . -B build -GNinja \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/workspace/poselib && \
    ninja -C build install -j ${MAX_JOBS} && \
    cd /workspace/git && rm -rf PoseLib

# COLMAP pinned post-3.12 commit; reports 3.13.0.dev0 at runtime.
RUN --mount=type=cache,target=/root/.cache/ccache,sharing=locked \
    cd /workspace/git && git clone https://github.com/colmap/colmap.git && cd colmap && \
    git checkout c5f9cefc87e5dd596b638e4cee0ff543c7d14755 && \
    cmake . -B build -GNinja \
    -DCMAKE_PREFIX_PATH="/workspace/poselib;/usr/local" \
    -DFETCH_POSELIB=OFF \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" \
    -DGUI_ENABLED=${WITH_GUI} \
    -DCMAKE_INSTALL_PREFIX=/workspace/colmap && \
    ninja -C build install -j ${MAX_JOBS} && \
    cd /workspace/git && rm -rf colmap

# GLOMAP 1.2.0
RUN --mount=type=cache,target=/root/.cache/ccache,sharing=locked \
    cd /workspace/git && git clone https://github.com/colmap/glomap.git && cd glomap && \
    git checkout 0edb1b8435e0f9a594318908b81a31f078a51bf7 && \
    cmake . -B build -GNinja \
    -DFETCH_POSELIB=OFF \
    -DFETCH_COLMAP=OFF \
    -DCMAKE_PREFIX_PATH="/workspace/poselib;/workspace/colmap;/usr/local" \
    -DCMAKE_CXX_FLAGS="${CXXFLAGS}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_INSTALL_DO_STRIP=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" \
    -DCMAKE_INSTALL_PREFIX=/workspace/glomap && \
    ninja -C build install -j ${MAX_JOBS} && \
    cd /workspace/git && rm -rf glomap

# tiny-cuda-nn wheel (for torch, approx. tiny-cuda-nn 1.7)
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    cd /workspace/git && git clone --recursive https://github.com/nvlabs/tiny-cuda-nn.git && cd tiny-cuda-nn && \
    git checkout 32507f059d7abc8c13f5df81ea9597b70923ee44 && \
    git submodule update --init --recursive && \
    cd bindings/torch && \
    TCNN_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /workspace && \
    cd /workspace/git && rm -rf tiny-cuda-nn

# nvdiffrast wheel for GPU-accelerated SDF texture baking
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    cd /workspace/git && git clone https://github.com/NVlabs/nvdiffrast.git && cd nvdiffrast && \
    git checkout "${NVDIFFRAST_REF}" && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /workspace && \
    cd /workspace/git && rm -rf nvdiffrast

# gsplat wheel for nerfstudio Gaussian splatting methods
ARG INSTALL_OPTIONAL_DEPS=ON
ARG GSPLAT_VERSION=1.4.0
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    mkdir -p /workspace/gsplat-wheels && \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    cd /workspace/git && git clone https://github.com/nerfstudio-project/gsplat.git && cd gsplat && \
    git checkout "v${GSPLAT_VERSION}" && \
    git submodule update --init --recursive && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /workspace/gsplat-wheels && \
    cd /workspace/git && rm -rf gsplat ; \
    fi


############################
# Runtime stage
############################
FROM ${RUNTIME_IMAGE} AS runtime

SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

LABEL org.opencontainers.image.title="hummat/mini-mesh"
LABEL org.opencontainers.image.description="Mini-mesh runtime with COLMAP, GLOMAP, tiny-cuda-nn and SDF/NeRF deps"
LABEL org.opencontainers.image.source="https://github.com/hummat/mini-mesh"

ARG MAX_JOBS=8
ARG WITH_GUI=ON
ARG PILLOW_VERSION=12.1.0

# Make PyTorch's vendored CUDA runtime visible to non-Python binaries (COLMAP, etc.)
ENV LD_LIBRARY_PATH=/opt/conda/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH

# Ensure temp files go to /tmp, not working directory
ENV TMPDIR=/tmp
ENV TEMP=/tmp
ENV TMP=/tmp

# Hardcoded to match mounts in docker/run.sh and docker/start.sh
WORKDIR /data

# Core COLMAP/GLOMAP runtime deps (headless)
RUN apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    git \
    libboost-program-options1.74.0 \
    libboost-filesystem1.74.0 \
    libboost-system1.74.0 \
    libceres2 \
    libfreeimage3 \
    libglew2.2 \
    libgoogle-glog0v5 \
    libcurl4 \
    ffmpeg \
    libopengl0 \
    libsqlite3-0 \
    && rm -rf /var/lib/apt/lists/*

# GUI runtime deps only if WITH_GUI=ON
RUN if [ "$WITH_GUI" = "ON" ]; then \
    apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    libqt5core5a \
    libqt5gui5 \
    libqt5widgets5 \
    libqt5opengl5 \
    && rm -rf /var/lib/apt/lists/* ; \
    fi

COPY --from=builder /workspace/colmap /usr/local
COPY --from=builder /workspace/glomap /usr/local

# Pin only the core PyTorch-related packages (from base image)
RUN pip list --format=json | python -c 'import sys, json; \
    keys = {"torch", "torchvision", "torch-tensorrt"}; \
    print("\n".join(["{}=={}".format(p["name"], p["version"]) for p in json.load(sys.stdin) if p["name"] in keys]))' \
    > /tmp/constraints.txt && \
    printf 'pillow==%s\n' "${PILLOW_VERSION}" >> /tmp/constraints.txt && \
    test -s /tmp/constraints.txt

COPY --from=builder /workspace/tinycudann*.whl /workspace/nvdiffrast*.whl /tmp/
RUN ls /tmp/tinycudann*.whl >/dev/null && \
    ls /tmp/nvdiffrast*.whl >/dev/null && \
    pip install --no-cache-dir --no-deps -c /tmp/constraints.txt /tmp/tinycudann*.whl /tmp/nvdiffrast*.whl && \
    rm /tmp/tinycudann*.whl /tmp/nvdiffrast*.whl

# Core Python deps that must not disturb the torch stack
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install -c /tmp/constraints.txt \
    scikit-build-core>=0.11 \
    pybind11>=2.6 \
    ninja==1.13.0 \
    "numpy<2" \
    "pillow==${PILLOW_VERSION}" \
    "sdfstudio[cuda,export] @ git+https://github.com/hummat/sdfstudio.git@v0.11.2"

# Build tools only if optional deps enabled (source installs below may compile extensions)
ARG INSTALL_OPTIONAL_DEPS=ON
ARG SPLATFACTOW_REF=119a3bfb3aa03669278e174ff11c4dfdcbcf97d7
RUN if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/* ; \
    fi

COPY --from=builder /workspace/gsplat-wheels /tmp/gsplat-wheels

RUN if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    ls /tmp/gsplat-wheels/gsplat*.whl >/dev/null && \
    pip install --no-cache-dir --no-deps -c /tmp/constraints.txt /tmp/gsplat-wheels/gsplat*.whl; \
    fi && \
    rm -rf /tmp/gsplat-wheels

# rembg for background removal
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install --no-build-isolation -c /tmp/constraints.txt \
    "rembg[gpu,cli]==2.0.69"; \
    fi

# nerfstudio for NeRF/Gaussian splatting methods
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install --no-build-isolation -c /tmp/constraints.txt \
    git+https://github.com/hummat/nerfstudio.git@55a1f83025bb28cbf792760c9b79f9eb22c3a2e4; \
    fi

# splatfacto-w plugin for splatfacto-w-light
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install --no-build-isolation --no-deps -c /tmp/constraints.txt \
    git+https://github.com/KevinXu02/splatfacto-w.git@${SPLATFACTOW_REF}; \
    fi

# transformers for SAM 3 text-prompted masking (scripts/sam3_masks.py)
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install -c /tmp/constraints.txt "transformers==5.17.0"; \
    fi

# IDArb material decomposition (export --delight idarb, scripts/idarb_delight.py). IDArb needs
# diffusers 0.31, which imports names transformers 5 removed, and no later diffusers keeps the
# internals IDArb imports; so it gets a venv on top of the system packages (torch, numpy, PIL)
# with its own transformers and huggingface-hub. The code has no package metadata and is
# imported from IDARB_ROOT; the weights (lizb6626/IDArb) come from the Hugging Face hub at run time.
ARG IDARB_REF=df26b90e6ea47b803e1281fd9eed63cf00bb11a4
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    python -m venv --system-site-packages /opt/idarb && \
    /opt/idarb/bin/pip install -c /tmp/constraints.txt \
    "transformers==4.46.3" \
    "diffusers==0.31.0" \
    "huggingface-hub==0.26.5" \
    "xformers==0.0.28.post3" \
    "einops==0.8.2" && \
    mkdir -p /opt/git && \
    git clone https://github.com/Lizb6626/IDArb.git /opt/git/IDArb && \
    git -C /opt/git/IDArb checkout ${IDARB_REF}; \
    fi
ENV IDARB_PYTHON=/opt/idarb/bin/python \
    IDARB_ROOT=/opt/git/IDArb

# hloc for hierarchical localization (advanced SfM)
# Note: Hierarchical-Localization requires local clone with --recursive for submodules
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    mkdir -p /opt/git && \
    cd /opt/git && \
    git clone --recursive https://github.com/cvg/Hierarchical-Localization.git && \
    cd Hierarchical-Localization && \
    git checkout 3bdf494c852f157db57a1cf2039a6c826d52e702 && \
    git submodule update --init --recursive && \
    pip install --no-build-isolation -c /tmp/constraints.txt -e . && \
    pip install --no-build-isolation -c /tmp/constraints.txt \
    git+https://github.com/hummat/hloc-cli.git@1b714e1183bbc3cb6f4031ddedcc4bd5190ece29; \
    fi

# vggsfm for visual-geometry-grounded SfM
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install --no-build-isolation -c /tmp/constraints.txt \
    git+https://github.com/hummat/vggsfm.git@d597df629a312a662544006ac3bdbc2782b82834; \
    fi

ENV MAX_JOBS=${MAX_JOBS}

COPY scripts /opt/mini-mesh/scripts
COPY config /opt/mini-mesh/config

CMD ["bash"]
