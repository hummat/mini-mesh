# syntax=docker/dockerfile:1.7

ARG BUILDER_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
ARG RUNTIME_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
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
# Requirements stage: the image's Python packages, exported from uv.lock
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
FROM ${RUNTIME_IMAGE} AS instant-meshes

ADD --checksum=sha256:0ca8b7126f0e4cef89b02bf2febb9ca3f9a27c893445696bfc660868eccb7c0c \
    https://instant-meshes.s3.eu-central-1.amazonaws.com/instant-meshes-linux.zip /tmp/instant-meshes.zip
RUN python -m zipfile -e /tmp/instant-meshes.zip /tmp && \
    install -m 755 "/tmp/Instant Meshes" /usr/local/bin/instant-meshes

############################
# glTF Transform (the export's web copy) and splat-transform (its SOG file) with the Node they run on
############################
FROM ${NODE_IMAGE} AS gltf-transform

WORKDIR /opt/gltf-transform
COPY docker/gltf-transform/package.json docker/gltf-transform/package-lock.json ./
RUN npm ci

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

# gsplat wheel for nerfstudio Gaussian splatting methods; the runtime stage checks
# its version against the lock.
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

# Make the base image's pip CUDA libraries visible to code that does not load them through
# torch: COLMAP needs the CUDA runtime, onnxruntime-gpu's CUDA provider (rembg) also
# cuBLAS, cuDNN, cuFFT, cuRAND and NVRTC. These are the same files torch loads.
ARG NVIDIA_LIBS=/opt/conda/lib/python3.11/site-packages/nvidia
ENV LD_LIBRARY_PATH=${NVIDIA_LIBS}/cuda_runtime/lib:${NVIDIA_LIBS}/cublas/lib:${NVIDIA_LIBS}/cudnn/lib:${NVIDIA_LIBS}/cufft/lib:${NVIDIA_LIBS}/curand/lib:${NVIDIA_LIBS}/cuda_nvrtc/lib:$LD_LIBRARY_PATH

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
    libatomic1 \
    libvulkan1 \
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
COPY --from=instant-meshes /usr/local/bin/instant-meshes /usr/local/bin/instant-meshes
COPY --from=gltf-transform /usr/local/bin/node /usr/local/bin/node
COPY --from=gltf-transform /opt/gltf-transform /opt/gltf-transform
RUN ln -s /opt/gltf-transform/node_modules/.bin/gltf-transform /opt/gltf-transform/node_modules/.bin/splat-transform \
    /usr/local/bin/ && \
    gltf-transform --version && splat-transform --version

# splat-transform clusters on the GPU through Vulkan, which needs the driver's graphics part. Its CPU
# mode took over four minutes for 149,000 splats, the GPU two seconds.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# Python packages come from the locks only (docs/agent/dependencies.md). Registry
# packages install with hash checking, VCS packages and locally built wheels with
# --no-deps, so nothing resolves at build time. torch, torchvision, triton and
# the nvidia-* libraries stay the base image's: base-pins.txt holds the lock's
# versions of them, and `pip install --no-index` of it succeeds only while the
# installed versions are exactly those. /opt/mini-mesh/lock records what each
# environment got; docker/test.sh checks the image against it.
RUN mkdir -p /opt/mini-mesh/lock && \
    pip list --format=freeze > /opt/mini-mesh/lock/base.txt

# Core Python deps (slim and full share this layer)
RUN --mount=type=bind,from=requirements,source=/requirements/base-pins.txt,target=/tmp/req/base-pins.txt \
    --mount=type=bind,from=requirements,source=/requirements/core.txt,target=/tmp/req/core.txt \
    --mount=type=bind,from=requirements,source=/requirements/core-vcs.txt,target=/tmp/req/core-vcs.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-deps --no-index -r /tmp/req/base-pins.txt && \
    pip install --require-hashes --no-deps -r /tmp/req/core.txt && \
    pip install --no-deps -r /tmp/req/core-vcs.txt && \
    cat /tmp/req/core.txt /tmp/req/core-vcs.txt > /opt/mini-mesh/lock/system.txt

# CUDA extension wheels built in the builder stage
RUN --mount=type=bind,from=builder,source=/wheels/core,target=/tmp/wheels \
    ls /tmp/wheels/tinycudann-*.whl /tmp/wheels/nvdiffrast-*.whl >/dev/null && \
    pip install --no-cache-dir --no-deps /tmp/wheels/*.whl && \
    for wheel in /tmp/wheels/*.whl; do basename "$wheel" | awk -F- '{ print $1 "==" $2 }'; done \
    > /opt/mini-mesh/lock/local.txt

# Build tools only if optional deps enabled (source distributions below may compile extensions)
ARG INSTALL_OPTIONAL_DEPS=ON
RUN if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    apt-get update && apt-get install -y --no-install-recommends --no-install-suggests \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/* ; \
    fi

# Optional deps: rembg, Nerfstudio, Splatfacto-W, SAM 3 (transformers), VGGSfM, hloc-cli.
# The lock drops opencv-python, which would overwrite Nerfstudio's opencv-python-headless
# (one cv2), but viser, VGGSfM and LightGlue still declare it. A metadata-only
# opencv-python, which requires the headless build at the same version, tells pip so.
RUN --mount=type=bind,from=requirements,source=/requirements/full.txt,target=/tmp/req/full.txt \
    --mount=type=bind,from=requirements,source=/requirements/full-vcs.txt,target=/tmp/req/full-vcs.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    pip install --require-hashes --no-deps -r /tmp/req/full.txt && \
    pip install --no-deps -r /tmp/req/full-vcs.txt && \
    cat /tmp/req/full.txt /tmp/req/full-vcs.txt > /opt/mini-mesh/lock/system.txt && \
    cv_version="$(sed -n 's/^opencv-python-headless==\([^ ;]*\).*/\1/p' /tmp/req/full.txt)" && \
    test -n "$cv_version" && \
    cv_info="opencv_python-${cv_version}.dist-info" && \
    cv_dir="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/$cv_info" && \
    mkdir "$cv_dir" && \
    printf 'Metadata-Version: 2.1\nName: opencv-python\nVersion: %s\nSummary: Placeholder: cv2 comes from opencv-python-headless\nRequires-Dist: opencv-python-headless==%s\n' \
    "$cv_version" "$cv_version" > "$cv_dir/METADATA" && \
    printf 'mini-mesh\n' > "$cv_dir/INSTALLER" && \
    printf '%s/%s,,\n' "$cv_info" METADATA "$cv_info" INSTALLER "$cv_info" RECORD > "$cv_dir/RECORD" && \
    printf 'opencv-python==%s\n' "$cv_version" >> /opt/mini-mesh/lock/local.txt ; \
    fi

# gsplat wheel from the builder stage, at the lock's version
RUN --mount=type=bind,from=builder,source=/wheels/optional,target=/tmp/wheels \
    --mount=type=bind,from=requirements,source=/requirements/sources.txt,target=/tmp/req/sources.txt \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    ls /tmp/wheels/gsplat-*.whl >/dev/null && \
    pip install --no-cache-dir --no-deps /tmp/wheels/gsplat-*.whl && \
    gsplat_pin="$(awk '/^gsplat==/' /tmp/req/sources.txt)" && \
    test -n "$gsplat_pin" && \
    pip install --no-deps --no-index "$gsplat_pin" && \
    basename /tmp/wheels/gsplat-*.whl | awk -F- '{ print $1 "==" $2 }' >> /opt/mini-mesh/lock/local.txt ; \
    fi

# HLoc, editable from a recursive clone at the locked commit: it imports its
# third_party submodules from the source tree. The lock supplied its dependencies.
RUN --mount=type=bind,from=requirements,source=/requirements/sources.txt,target=/tmp/req/sources.txt \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    hloc_ref="$(sed -n 's/^hloc @ git+.*@\([0-9a-f]\{40\}\) .*/\1/p' /tmp/req/sources.txt)" && \
    test -n "$hloc_ref" && \
    git clone --recursive https://github.com/cvg/Hierarchical-Localization.git /opt/git/Hierarchical-Localization && \
    cd /opt/git/Hierarchical-Localization && \
    git checkout "$hloc_ref" && \
    git submodule update --init --recursive && \
    find . -name .git -prune -exec rm -rf {} + && \
    pip install --no-cache-dir --no-deps --no-build-isolation -e . && \
    python -c 'from importlib.metadata import version; print("hloc==" + version("hloc"))' \
    >> /opt/mini-mesh/lock/local.txt ; \
    fi

# IDArb material decomposition (export --delight idarb, scripts/idarb_delight.py). IDArb needs
# diffusers 0.31, which imports names transformers 5 removed, so it gets its own venv locked
# by docker/idarb/uv.lock. The venv does not see the system site-packages; link_base.py links
# in only the base image's torch stack. The code has no package metadata and is imported
# from IDARB_ROOT; the weights (lizb6626/IDArb) come from the Hugging Face hub at run time.
ARG IDARB_REF=df26b90e6ea47b803e1281fd9eed63cf00bb11a4
RUN --mount=type=bind,from=requirements,source=/requirements/idarb.txt,target=/tmp/req/idarb.txt \
    --mount=type=bind,from=requirements,source=/requirements/idarb-base-pins.txt,target=/tmp/req/idarb-base-pins.txt \
    --mount=type=bind,source=docker/idarb/link_base.py,target=/tmp/link_base.py \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    python -m venv /opt/idarb && \
    python /tmp/link_base.py /tmp/req/idarb-base-pins.txt /opt/idarb/lib/python3.11/site-packages && \
    /opt/idarb/bin/pip install --no-deps --no-index -r /tmp/req/idarb-base-pins.txt && \
    /opt/idarb/bin/pip install --require-hashes --no-deps -r /tmp/req/idarb.txt && \
    /opt/idarb/bin/pip check && \
    cp /tmp/req/idarb.txt /opt/mini-mesh/lock/idarb.txt && \
    git init -q /opt/git/IDArb && \
    git -C /opt/git/IDArb fetch -q --depth 1 https://github.com/Lizb6626/IDArb.git "${IDARB_REF}" && \
    git -C /opt/git/IDArb checkout -q FETCH_HEAD && \
    rm -rf /opt/git/IDArb/.git ; \
    fi
ENV IDARB_PYTHON=/opt/idarb/bin/python \
    IDARB_ROOT=/opt/git/IDArb

# Monocular normal priors (train --normal-prior, the sdfstudio fork's mono_priors.py). MoGe-3
# needs numpy 2 and, through its triton kernels, torch 2.6, so the priors get their own venv
# locked by docker/priors/uv.lock, with their own torch. link_base.py links in the base image's
# nvidia-* libraries the lock pins at the same version. The weights come from the Hugging Face
# hub and torch.hub at run time.
RUN --mount=type=bind,from=requirements,source=/requirements/priors.txt,target=/tmp/req/priors.txt \
    --mount=type=bind,from=requirements,source=/requirements/priors-vcs.txt,target=/tmp/req/priors-vcs.txt \
    --mount=type=bind,from=requirements,source=/requirements/priors-base-pins.txt,target=/tmp/req/priors-base-pins.txt \
    --mount=type=bind,source=docker/idarb/link_base.py,target=/tmp/link_base.py \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    python -m venv /opt/priors && \
    python /tmp/link_base.py /tmp/req/priors-base-pins.txt /opt/priors/lib/python3.11/site-packages && \
    /opt/priors/bin/pip install --no-deps --no-index -r /tmp/req/priors-base-pins.txt && \
    /opt/priors/bin/pip install --require-hashes --no-deps -r /tmp/req/priors.txt && \
    /opt/priors/bin/pip install --no-deps -r /tmp/req/priors-vcs.txt && \
    /opt/priors/bin/pip check && \
    cat /tmp/req/priors.txt /tmp/req/priors-vcs.txt > /opt/mini-mesh/lock/priors.txt ; \
    fi
ENV MONO_PRIORS_PYTHON=/opt/priors/bin/python

# RoMa v2 (train --dense-points roma, the sdfstudio fork's dense_points.py), imported from
# ROMAV2_ROOT by the system Python. Its package metadata asks for torchvision 0.23 and a CUDA
# extension built for one torch version, but the code runs without either, and einops, rich and
# tqdm come with the full image's packages. Its weights and the DINOv3 code come from torch.hub
# at run time, so the image holds nothing under the DINOv3 licence.
ARG ROMAV2_REF=95c9968145c8906b7b59383258e9f73b02853d89
RUN if [ "$INSTALL_OPTIONAL_DEPS" = "ON" ]; then \
    git init -q /opt/git/RoMaV2 && \
    git -C /opt/git/RoMaV2 fetch -q --depth 1 https://github.com/Parskatt/RoMaV2.git "${ROMAV2_REF}" && \
    git -C /opt/git/RoMaV2 checkout -q FETCH_HEAD && \
    rm -rf /opt/git/RoMaV2/.git ; \
    fi
ENV ROMAV2_ROOT=/opt/git/RoMaV2

# Nothing above moved the base image's torch stack, and the environment is consistent.
RUN --mount=type=bind,from=requirements,source=/requirements/base-pins.txt,target=/tmp/req/base-pins.txt \
    pip install --no-deps --no-index -r /tmp/req/base-pins.txt && \
    pip check

ENV MAX_JOBS=${MAX_JOBS}

COPY scripts /opt/mini-mesh/scripts
# The scripts import the viewer's COLMAP and glTF readers.
COPY viewer/backend/mini_mesh_viewer /opt/mini-mesh/viewer/backend/mini_mesh_viewer
COPY --from=web /src/viewer/backend/mini_mesh_viewer/static /opt/mini-mesh/viewer/backend/mini_mesh_viewer/static
COPY config /opt/mini-mesh/config

# Last, so a new commit only changes the image metadata.
ARG VARIANT=full
ARG REVISION=unknown
LABEL io.github.hummat.mini-mesh.variant="${VARIANT}" \
      org.opencontainers.image.revision="${REVISION}"

CMD ["bash"]
