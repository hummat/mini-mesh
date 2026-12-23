# syntax=docker/dockerfile:1.7

# The builder compiles against torch, so its torch is the one the locks pin.
ARG BUILDER_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel
ARG RUNTIME_IMAGE=ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9
ARG NODE_IMAGE=node:26-slim@sha256:a74d637856659a6f5bb7e8e815a0c9c0be1901711ae0d0279c1e8a53e8d0c27e

FROM ${UV_IMAGE} AS uv

############################
# Web stage: the viewer's page, into which `process` embeds the data preview
############################
FROM ${NODE_IMAGE} AS web

WORKDIR /src/viewer/web
COPY viewer/web/package.json viewer/web/package-lock.json ./
RUN npm ci
COPY viewer/web ./
RUN npm run build

############################
# Requirements stage: the image's Python packages, exported from uv.lock,
# docker/idarb/uv.lock and docker/priors/uv.lock (docker/requirements.sh lists the files).
############################
FROM ${RUNTIME_IMAGE} AS requirements

SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /src/
COPY docker/requirements.sh /src/docker/
COPY docker/idarb/pyproject.toml docker/idarb/uv.lock /src/docker/idarb/
COPY docker/priors/pyproject.toml docker/priors/uv.lock /src/docker/priors/
RUN UV_NO_CACHE=1 /src/docker/requirements.sh /requirements

############################
# Instant Meshes (export --retopo instant): the author's Linux build, linked from its README.
# There are no releases; the last commit and this build are both from 2019-11-03.
############################
FROM ${BUILDER_IMAGE} AS instant-meshes

ADD --checksum=sha256:0ca8b7126f0e4cef89b02bf2febb9ca3f9a27c893445696bfc660868eccb7c0c \
    https://instant-meshes.s3.eu-central-1.amazonaws.com/instant-meshes-linux.zip /tmp/instant-meshes.zip
RUN python -m zipfile -e /tmp/instant-meshes.zip /tmp && \
    install -m 755 "/tmp/Instant Meshes" /usr/local/bin/instant-meshes

############################
# glTF Transform (the export's web copy) and splat-transform (its SOG file) with the Node they run on
############################
FROM ${NODE_IMAGE} AS gltf-transform

RUN apt-get update && apt-get install -y --no-install-recommends binutils && \
    strip --strip-unneeded /usr/local/bin/node
WORKDIR /opt/gltf-transform
COPY docker/gltf-transform/package.json docker/gltf-transform/package-lock.json ./
# webgpu ships its native library for every platform.
RUN npm ci && \
    cd node_modules/webgpu/dist && rm -r darwin-universal linux-arm64 win32-arm64 win32-x64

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

# The runtime stage copies the install trees; the static libraries (COLMAP's, FAISS)
# only served the GLOMAP link above.
RUN find /workspace/colmap /workspace/glomap -name '*.a' -delete

# tiny-cuda-nn wheel (for torch, approx. tiny-cuda-nn 1.7)
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    cd /workspace/git && git clone --recursive https://github.com/nvlabs/tiny-cuda-nn.git && cd tiny-cuda-nn && \
    git checkout 32507f059d7abc8c13f5df81ea9597b70923ee44 && \
    git submodule update --init --recursive && \
    cd bindings/torch && \
    TCNN_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /wheels/core && \
    cd /workspace/git && rm -rf tiny-cuda-nn

# nvdiffrast wheel for GPU-accelerated SDF texture baking
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    cd /workspace/git && git clone https://github.com/NVlabs/nvdiffrast.git && cd nvdiffrast && \
    git checkout "${NVDIFFRAST_REF}" && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /wheels/core && \
    cd /workspace/git && rm -rf nvdiffrast

# gsplat wheel for nerfstudio Gaussian splatting methods, at the lock's version
# (docker/test.sh checks it).
ARG INSTALL_OPTIONAL_DEPS=ON
ARG GSPLAT_VERSION=1.4.0
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    mkdir -p /wheels/optional && \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    cd /workspace/git && git clone https://github.com/nerfstudio-project/gsplat.git && cd gsplat && \
    git checkout "v${GSPLAT_VERSION}" && \
    git submodule update --init --recursive && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${MAX_JOBS} pip wheel . --no-build-isolation --no-deps -w /wheels/optional && \
    cd /workspace/git && rm -rf gsplat ; \
    fi

# fpsample (Nerfstudio) has no wheel; the runtime stage has no compiler.
RUN --mount=type=bind,from=requirements,source=/requirements/fpsample-hashed.txt,target=/tmp/req/fpsample.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip wheel --no-deps --require-hashes -r /tmp/req/fpsample.txt -w /wheels/optional ; \
    fi


############################
# Runtime stage
############################
FROM ${RUNTIME_IMAGE} AS runtime

SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

LABEL org.opencontainers.image.title="hummat/mini-mesh"
LABEL org.opencontainers.image.description="Mini-mesh runtime with COLMAP, GLOMAP, tiny-cuda-nn and SDF/NeRF deps"
LABEL org.opencontainers.image.source="https://github.com/hummat/mini-mesh"

ARG WITH_GUI=ON
ARG INSTALL_OPTIONAL_DEPS=ON

# Make the pip CUDA libraries visible to code that does not load them through torch: COLMAP
# needs the CUDA runtime, onnxruntime-gpu's CUDA provider (rembg) also cuBLAS, cuDNN, cuFFT,
# cuRAND and NVRTC. These are the same files torch loads.
ARG NVIDIA_LIBS=/opt/venv/lib/python3.11/site-packages/nvidia
ENV LD_LIBRARY_PATH=${NVIDIA_LIBS}/cuda_runtime/lib:${NVIDIA_LIBS}/cublas/lib:${NVIDIA_LIBS}/cudnn/lib:${NVIDIA_LIBS}/cufft/lib:${NVIDIA_LIBS}/curand/lib:${NVIDIA_LIBS}/cuda_nvrtc/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV PATH=/opt/venv/bin:/usr/local/nvidia/bin:$PATH

# splat-transform clusters on the GPU through Vulkan, which needs the driver's graphics part. Its CPU
# mode took over four minutes for 149,000 splats, the GPU two seconds.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# Temp files go to /tmp, not the working directory. torch.compile asks for the user's name at
# import, and `docker run -u` with a host user's ID has none.
ENV LOGNAME=mini-mesh \
    TMPDIR=/tmp \
    TEMP=/tmp \
    TMP=/tmp

# Hardcoded to match mounts in docker/run.sh and docker/start.sh
WORKDIR /data

# System libraries of COLMAP, GLOMAP and the Python wheels, and the tools the scripts call.
# Qt only if WITH_GUI=ON.
RUN apt-get update && \
    apt-get install -y --no-install-recommends --no-install-suggests \
    ca-certificates \
    ffmpeg \
    git \
    libatomic1 \
    libboost-filesystem1.74.0 \
    libboost-program-options1.74.0 \
    libboost-system1.74.0 \
    libceres2 \
    libcurl4 \
    libfreeimage3 \
    libglew2.2 \
    libgoogle-glog0v5 \
    libopengl0 \
    libsqlite3-0 \
    libvulkan1 && \
    if [ "$WITH_GUI" = "ON" ]; then \
    apt-get install -y --no-install-recommends --no-install-suggests \
    libqt5core5a \
    libqt5gui5 \
    libqt5opengl5 \
    libqt5widgets5 ; \
    fi && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /workspace/colmap /usr/local
COPY --from=builder /workspace/glomap /usr/local
COPY --from=instant-meshes /usr/local/bin/instant-meshes /usr/local/bin/instant-meshes
COPY --from=gltf-transform /usr/local/bin/node /usr/local/bin/node
COPY --from=gltf-transform /opt/gltf-transform /opt/gltf-transform
RUN ln -s /opt/gltf-transform/node_modules/.bin/gltf-transform /opt/gltf-transform/node_modules/.bin/splat-transform \
    /usr/local/bin/ && \
    gltf-transform --version && splat-transform --version

# Python packages come from the locks only (docs/agent/dependencies.md): uv installs the
# exported URLs with their hashes, VCS packages and locally built wheels with --no-deps, so
# nothing resolves at build time. /opt/mini-mesh/lock records what each environment holds;
# docker/test.sh checks the image against it.
COPY --from=uv /uv /usr/local/bin/uv
ARG PYTHON_VERSION=3.11.18
ARG UV_PYTHON_INSTALL_DIR=/opt/python
ARG UV_COMPILE_BYTECODE=1
ARG UV_LINK_MODE=copy
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv python install "${PYTHON_VERSION}" && \
    uv venv --python "${PYTHON_VERSION}" /opt/venv && \
    mkdir -p /opt/mini-mesh/lock

# torch and CUDA libraries: the layer that changes least (slim and full share it and the next two)
RUN --mount=type=bind,from=requirements,source=/requirements/pylock.torch.toml,target=/tmp/req/pylock.torch.toml \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python /opt/venv --no-deps -r /tmp/req/pylock.torch.toml

# Core Python deps
RUN --mount=type=bind,from=requirements,source=/requirements/pylock.core.toml,target=/tmp/req/pylock.core.toml \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python /opt/venv --no-deps -r /tmp/req/pylock.core.toml

# CUDA extension wheels built in the builder stage
RUN --mount=type=bind,from=builder,source=/wheels/core,target=/tmp/wheels \
    ls /tmp/wheels/tinycudann-*.whl /tmp/wheels/nvdiffrast-*.whl >/dev/null && \
    uv pip install --python /opt/venv --no-cache --no-deps /tmp/wheels/*.whl

# Optional deps: rembg, Nerfstudio, Splatfacto-W, SAM 3 (transformers), VGGSfM, HLoc.
# - triton's library carries 350 MB of symbols. It compiles its GPU driver with cc on first use, which
#   MoGe-3's import and splatfacto's torch.compile both trigger.
# - imageio-ffmpeg brings its own ffmpeg; IMAGEIO_FFMPEG_EXE points it at the system's.
# - rembg's first import compiles pymatting with numba, for half a minute. Do it here: numba
#   drops a cache whose source mtime has sub-second digits, which image layers do not keep, and
#   reads it only from a directory the user can write to. NUMBA_CPU_NAME makes the cache valid
#   on any CPU.
ENV IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    NUMBA_CPU_NAME=generic
RUN --mount=type=bind,from=requirements,source=/requirements/pylock.full.toml,target=/tmp/req/pylock.full.toml \
    --mount=type=bind,from=builder,source=/wheels/optional,target=/tmp/wheels \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    uv pip install --python /opt/venv --no-deps -r /tmp/req/pylock.full.toml && \
    ls /tmp/wheels/gsplat-*.whl /tmp/wheels/fpsample-*.whl >/dev/null && \
    uv pip install --python /opt/venv --no-cache --no-deps /tmp/wheels/*.whl && \
    site=/opt/venv/lib/python3.11/site-packages && \
    apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/* && \
    strip --strip-unneeded "$site"/triton/_C/*.so && \
    rm "$site"/imageio_ffmpeg/binaries/ffmpeg-* && \
    find "$site/pymatting" -name '*.py' -exec bash -c 'for f; do touch -m -d "@$(stat -c %Y "$f")" "$f"; done' _ {} + && \
    python -c 'import rembg' && \
    find "$site/pymatting" -type d -name __pycache__ -exec chmod 777 {} + ; \
    fi

# HLoc, editable from a recursive clone at the locked commit: it imports its
# third_party submodules from the source tree. The lock supplied its dependencies.
RUN --mount=type=bind,from=requirements,source=/requirements/sources.txt,target=/tmp/req/sources.txt \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    hloc_ref="$(sed -n 's/^hloc @ git+.*@\([0-9a-f]\{40\}\) .*/\1/p' /tmp/req/sources.txt)" && \
    test -n "$hloc_ref" && \
    git clone --recursive https://github.com/cvg/Hierarchical-Localization.git /opt/git/Hierarchical-Localization && \
    cd /opt/git/Hierarchical-Localization && \
    git checkout "$hloc_ref" && \
    git submodule update --init --recursive && \
    find . -name .git -prune -exec rm -rf {} + && \
    uv pip install --python /opt/venv --no-deps --no-build-isolation -e . ; \
    fi

# IDArb material decomposition (export --delight idarb, scripts/idarb_delight.py). IDArb needs
# diffusers 0.31, which imports names transformers 5 removed, so it gets its own venv locked
# by docker/idarb/uv.lock. The code has no package metadata and is imported from IDARB_ROOT;
# the weights (lizb6626/IDArb) come from the Hugging Face hub at run time.
# Both venvs install only what differs from the main environment; link_shared.py links the rest.
ARG IDARB_REF=df26b90e6ea47b803e1281fd9eed63cf00bb11a4
RUN --mount=type=bind,from=requirements,source=/requirements/pylock.idarb.toml,target=/tmp/req/pylock.idarb.toml \
    --mount=type=bind,from=requirements,source=/requirements/idarb.txt,target=/tmp/req/idarb.txt \
    --mount=type=bind,from=requirements,source=/requirements/idarb-linked.txt,target=/tmp/req/idarb-linked.txt \
    --mount=type=bind,source=docker/link_shared.py,target=/tmp/link_shared.py \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    uv venv --python /opt/venv/bin/python /opt/idarb && \
    uv pip install --python /opt/idarb --no-deps -r /tmp/req/pylock.idarb.toml && \
    python /tmp/link_shared.py /tmp/req/idarb-linked.txt /opt/idarb/lib/python3.11/site-packages && \
    uv pip check --python /opt/idarb && \
    cat /tmp/req/idarb.txt /tmp/req/idarb-linked.txt > /opt/mini-mesh/lock/idarb.txt && \
    git init -q /opt/git/IDArb && \
    git -C /opt/git/IDArb fetch -q --depth 1 https://github.com/Lizb6626/IDArb.git "${IDARB_REF}" && \
    git -C /opt/git/IDArb checkout -q FETCH_HEAD && \
    rm -rf /opt/git/IDArb/.git ; \
    fi
ENV IDARB_PYTHON=/opt/idarb/bin/python \
    IDARB_ROOT=/opt/git/IDArb

# Monocular normal priors (train --normal-prior, the sdfstudio fork's mono_priors.py) and the
# pair prior (sfm --pair-prior). MoGe-3 needs numpy 2, so they get their own venv locked by
# docker/priors/uv.lock. The weights come from the Hugging Face hub and torch.hub at run time.
RUN --mount=type=bind,from=requirements,source=/requirements/pylock.priors.toml,target=/tmp/req/pylock.priors.toml \
    --mount=type=bind,from=requirements,source=/requirements/priors.txt,target=/tmp/req/priors.txt \
    --mount=type=bind,from=requirements,source=/requirements/priors-linked.txt,target=/tmp/req/priors-linked.txt \
    --mount=type=bind,from=requirements,source=/requirements/priors-vcs.txt,target=/tmp/req/priors-vcs.txt \
    --mount=type=bind,from=requirements,source=/requirements/priors-absent.txt,target=/tmp/req/priors-absent.txt \
    --mount=type=bind,source=docker/link_shared.py,target=/tmp/link_shared.py \
    --mount=type=bind,source=docker/absent_packages.py,target=/tmp/absent_packages.py \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    uv venv --python /opt/venv/bin/python /opt/priors && \
    uv pip install --python /opt/priors --no-deps -r /tmp/req/pylock.priors.toml && \
    uv pip install --python /opt/priors --no-deps -r /tmp/req/priors-vcs.txt && \
    python /tmp/link_shared.py /tmp/req/priors-linked.txt /opt/priors/lib/python3.11/site-packages && \
    /opt/priors/bin/python /tmp/absent_packages.py /tmp/req/priors-absent.txt && \
    uv pip check --python /opt/priors && \
    cat /tmp/req/priors.txt /tmp/req/priors-linked.txt /tmp/req/priors-vcs.txt /tmp/req/priors-absent.txt \
    > /opt/mini-mesh/lock/priors.txt ; \
    fi
ENV MONO_PRIORS_PYTHON=/opt/priors/bin/python

# RoMa v2 (train --dense-points roma, the sdfstudio fork's dense_points.py), imported from
# ROMAV2_ROOT by the main environment's Python. Its package metadata asks for torchvision 0.23
# and a CUDA extension built for one torch version, but the code runs without either, and
# einops, rich and tqdm come with the full image's packages. Its weights and the DINOv3 code
# come from torch.hub at run time, so the image holds nothing under the DINOv3 licence.
ARG ROMAV2_REF=95c9968145c8906b7b59383258e9f73b02853d89
RUN if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    git init -q /opt/git/RoMaV2 && \
    git -C /opt/git/RoMaV2 fetch -q --depth 1 https://github.com/Parskatt/RoMaV2.git "${ROMAV2_REF}" && \
    git -C /opt/git/RoMaV2 checkout -q FETCH_HEAD && \
    rm -rf /opt/git/RoMaV2/.git ; \
    fi
ENV ROMAV2_ROOT=/opt/git/RoMaV2

# VCS packages, the forks among them, change most often and are small, so they come last.
RUN --mount=type=bind,from=requirements,source=/requirements/core-vcs.txt,target=/tmp/req/core-vcs.txt \
    --mount=type=bind,from=requirements,source=/requirements/full-vcs.txt,target=/tmp/req/full-vcs.txt \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    variant=core && if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then variant=full; fi && \
    uv pip install --python /opt/venv --no-deps -r "/tmp/req/$variant-vcs.txt"

# Record the main environment and check it: every dependency is installed or declared as left out.
RUN --mount=type=bind,from=requirements,source=/requirements,target=/tmp/req \
    --mount=type=bind,from=builder,source=/wheels/core,target=/tmp/wheels \
    --mount=type=bind,source=docker/absent_packages.py,target=/tmp/absent_packages.py \
    variant=core && groups=(torch core) && \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then variant=full && groups+=(full); fi && \
    python /tmp/absent_packages.py "/tmp/req/$variant-absent.txt" && \
    { for group in "${groups[@]}"; do cat "/tmp/req/$group.txt"; done && \
    cat "/tmp/req/$variant-vcs.txt" "/tmp/req/$variant-absent.txt" && \
    for wheel in /tmp/wheels/*.whl; do basename "$wheel" | awk -F- '{ print $1 "==" $2 }'; done && \
    if [ "$variant" = full ]; then \
    grep -v '^hloc ' /tmp/req/sources.txt && \
    python -c 'from importlib.metadata import version; print("hloc==" + version("hloc"))' ; \
    fi ; } > /opt/mini-mesh/lock/main.txt && \
    uv pip check --python /opt/venv

COPY scripts /opt/mini-mesh/scripts
# The scripts import the viewer's COLMAP and glTF readers.
COPY viewer/backend/mini_mesh_viewer /opt/mini-mesh/viewer/backend/mini_mesh_viewer
COPY --from=web /src/viewer/backend/mini_mesh_viewer/static /opt/mini-mesh/viewer/backend/mini_mesh_viewer/static
COPY config /opt/mini-mesh/config

# Down here, so another --jobs value or commit only changes the image metadata.
ARG MAX_JOBS=8
ENV MAX_JOBS=${MAX_JOBS}
ARG VARIANT=full
ARG REVISION=unknown
LABEL io.github.hummat.mini-mesh.variant="${VARIANT}" \
      org.opencontainers.image.revision="${REVISION}"

CMD ["bash"]
