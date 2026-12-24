#!/usr/bin/env bash
set -euo pipefail

mini_mesh_docker_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mini_mesh_repo_root="$(dirname "$mini_mesh_docker_dir")"
mini_mesh_input_path=""
mini_mesh_input_mount=""
mini_mesh_container_input=""
mini_mesh_app_entrypoint=""
mini_mesh_xhost_user=""

mini_mesh_die() {
  echo "ERROR: $*" >&2
  exit 1
}

mini_mesh_shell_join() {
  local quoted_args=()
  local quoted_arg
  local arg
  for arg in "$@"; do
    printf -v quoted_arg "%q" "$arg"
    quoted_args+=("$quoted_arg")
  done
  local IFS=" "
  printf "%s" "${quoted_args[*]}"
}

mini_mesh_cleanup_xhost() {
  if [[ -n "$mini_mesh_xhost_user" ]] && command -v xhost >/dev/null 2>&1; then
    xhost -SI:localuser:"$mini_mesh_xhost_user" >/dev/null 2>&1 || true
  fi
}

mini_mesh_resolve_input() {
  local input="$1"

  [[ -e "$input" ]] || mini_mesh_die "Input path does not exist: $input"
  mini_mesh_input_path="$(realpath "$input")"
  mini_mesh_input_mount="$(dirname "$mini_mesh_input_path")"
  # shellcheck disable=SC2034  # Used by scripts that source this helper.
  mini_mesh_container_input="/data/$(basename "$mini_mesh_input_path")"
}

mini_mesh_select_image() {
  if [[ -n "${MINI_MESH_IMAGE:-}" ]]; then
    printf '%s\n' "$MINI_MESH_IMAGE"
    return
  fi

  case "${MINI_MESH_USE_LOCAL_IMAGE:-off}" in
    on|true|1)
      if docker image inspect hummat/mini-mesh:local >/dev/null 2>&1; then
        echo "Using local Docker image: hummat/mini-mesh:local" >&2
        printf '%s\n' "hummat/mini-mesh:local"
      else
        mini_mesh_die "MINI_MESH_USE_LOCAL_IMAGE is set, but hummat/mini-mesh:local does not exist"
      fi
      ;;
    off|false|0|"")
      printf '%s\n' "hummat/mini-mesh:latest"
      ;;
    *)
      mini_mesh_die "MINI_MESH_USE_LOCAL_IMAGE must be one of: on, off"
      ;;
  esac
}

mini_mesh_add_tty_args() {
  local default_mode="$1"
  local mode="${MINI_MESH_DOCKER_TTY:-$default_mode}"
  case "$mode" in
    auto)
      if [[ -t 0 && -t 1 ]]; then
        docker_args+=("-it")
      fi
      ;;
    on|true|1)
      docker_args+=("-it")
      ;;
    off|false|0)
      ;;
    *)
      mini_mesh_die "MINI_MESH_DOCKER_TTY must be one of: auto, on, off"
      ;;
  esac
}

# X11 is off unless MINI_MESH_DOCKER_X11 enables it or the command asks for the COLMAP GUI (--show).
mini_mesh_add_x11_args() {
  local default_mode=off
  local arg
  for arg in "$@"; do
    if [[ "$arg" = --show ]]; then
      default_mode=on
    fi
  done
  local mode="${MINI_MESH_DOCKER_X11:-$default_mode}"
  case "$mode" in
    off|false|0|none)
      return
      ;;
    auto|on|true|1)
      ;;
    *)
      mini_mesh_die "MINI_MESH_DOCKER_X11 must be one of: auto, on, off"
      ;;
  esac

  if [[ -z "${DISPLAY:-}" ]] || [[ ! -d /tmp/.X11-unix ]] || ! command -v xhost >/dev/null 2>&1; then
    if [[ "$mode" = on || "$mode" = true || "$mode" = 1 ]]; then
      mini_mesh_die "X11 requested, but DISPLAY, /tmp/.X11-unix, or xhost is unavailable"
    fi
    return
  fi

  # Authorize only this user's processes; the container runs with the same uid (-u).
  mini_mesh_xhost_user="$(id -un)"
  xhost +SI:localuser:"$mini_mesh_xhost_user" >/dev/null
  trap mini_mesh_cleanup_xhost EXIT

  docker_args+=(
    -e QT_XCB_GL_INTEGRATION=xcb_egl
    -e "DISPLAY=$DISPLAY"
    -e XDG_RUNTIME_DIR=/tmp/runtime
    -v /tmp/.X11-unix:/tmp/.X11-unix
  )
}

# MINI_MESH_DOCKER_PORT: a host port bound on 127.0.0.1, ADDRESS:PORT to bind another interface
# (0.0.0.0:7007 for all), or none.
mini_mesh_add_port_args() {
  local port="${MINI_MESH_DOCKER_PORT:-7007}"
  case "$port" in
    ""|none|off|0)
      ;;
    *:*)
      docker_args+=(-p "$port:7007")
      ;;
    *[!0-9]*)
      mini_mesh_die "MINI_MESH_DOCKER_PORT must be a port, ADDRESS:PORT, or none"
      ;;
    *)
      docker_args+=(-p "127.0.0.1:$port:7007")
      ;;
  esac
}

# Persistent model caches under the host's ~/.cache, mounted one by one so the container sees no
# other cached files or credentials. Hugging Face holds SAM 3, IDArb and a stored `hf auth login`;
# torch holds torch.hub weights (hloc, LightGlue); u2net holds the rembg models.
mini_mesh_add_cache_args() {
  local cache
  for cache in huggingface torch u2net; do
    # Docker would create a missing mount source owned by root.
    mkdir -p "$HOME/.cache/$cache"
    docker_args+=(-v "$HOME/.cache/$cache:/.cache/$cache")
  done
}

# Tokens reach the container only when the command uses the feature that needs them:
# HF_TOKEN for the gated SAM 3 weights (--mask sam3, scripts/sam3_masks.py), WANDB_API_KEY for Weights & Biases
# logging (--vis wandb or viewer+wandb). `-e NAME` passes the host value without putting it on
# the command line.
mini_mesh_add_secret_args() {
  local hf_token=false
  local wandb_key=false
  local arg
  for arg in "$@"; do
    case "$arg" in
      *sam3*) hf_token=true ;;
      *wandb*) wandb_key=true ;;
    esac
  done
  if [[ "$hf_token" = true ]]; then
    docker_args+=(-e HF_TOKEN)
  fi
  if [[ "$wandb_key" = true ]]; then
    docker_args+=(-e WANDB_API_KEY)
  fi
}

mini_mesh_set_app_entrypoint() {
  local app_mode="${MINI_MESH_DOCKER_APP:-repo}"
  case "$app_mode" in
    repo)
      docker_args+=(-v "$mini_mesh_repo_root:/app")
      # shellcheck disable=SC2034  # Used by scripts that source this helper.
      mini_mesh_app_entrypoint="/app/scripts/run.sh"
      ;;
    image)
      # shellcheck disable=SC2034  # Used by scripts that source this helper.
      mini_mesh_app_entrypoint="/opt/mini-mesh/scripts/run.sh"
      ;;
    *)
      mini_mesh_die "MINI_MESH_DOCKER_APP must be one of: repo, image"
      ;;
  esac
}

# MINI_MESH_SDFSTUDIO_SRC: an sdfstudio checkout whose `sdfstudio` and `scripts` packages replace the
# image's installed copies (read-only), to try fork changes without rebuilding the image.
mini_mesh_add_sdfstudio_src_args() {
  local src="${MINI_MESH_SDFSTUDIO_SRC:-}"
  local site=/opt/venv/lib/python3.11/site-packages
  [[ -n "$src" ]] || return 0
  [[ -d "$src/sdfstudio" && -d "$src/scripts" ]] ||
    mini_mesh_die "MINI_MESH_SDFSTUDIO_SRC must be an sdfstudio checkout (no sdfstudio/ and scripts/ in $src)"
  src="$(cd "$src" && pwd)"
  docker_args+=(-v "$src/sdfstudio:$site/sdfstudio:ro" -v "$src/scripts:$site/scripts:ro")
}

# MINI_MESH_DOCKER_ARGS: more `docker run` options, split at blanks, such as memory limits.
mini_mesh_add_extra_args() {
  local extra=()
  read -r -a extra <<<"${MINI_MESH_DOCKER_ARGS:-}"
  docker_args+=("${extra[@]}")
}

# For the viewer's supervisor (viewer/backend/mini_mesh_viewer/supervise.py): the attempt's
# directory, which lies in the dataset, as the container sees it, and the ID file and label by which
# the supervisor finds the container again to stop it. The trainer's preview socket goes into
# MINI_MESH_LIVE_DIR.
mini_mesh_add_attempt_args() {
  [[ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]] || return 0
  [[ "$MINI_MESH_ATTEMPT_DIR" = "$mini_mesh_input_mount"/* ]] ||
    mini_mesh_die "MINI_MESH_ATTEMPT_DIR must lie under $mini_mesh_input_mount"
  docker_args+=(
    -e "MINI_MESH_ATTEMPT_DIR=/data${MINI_MESH_ATTEMPT_DIR#"$mini_mesh_input_mount"}"
    -e PYTHONUNBUFFERED=1
    --cidfile "$MINI_MESH_DOCKER_CIDFILE"
    --label "$MINI_MESH_DOCKER_LABEL"
  )
  if [[ -n "${MINI_MESH_LIVE_DIR:-}" ]]; then
    docker_args+=(-v "$MINI_MESH_LIVE_DIR:/run/mini-mesh" -e MINI_MESH_LIVE_DIR=/run/mini-mesh)
  fi
}

# Usage: mini_mesh_build_docker_args <tty default> [container command args...]
# The command args decide X11 (--show) and which tokens to forward.
mini_mesh_build_docker_args() {
  local default_tty="$1"
  shift
  docker_args=(run --rm)
  mini_mesh_add_tty_args "$default_tty"
  docker_args+=(
    --gpus all
    --ipc=host
    --ulimit memlock=-1
    --ulimit stack=67108864
    -u "$(id -u):$(id -g)"
  )
  mini_mesh_add_port_args
  docker_args+=(
    -e HOME=/tmp
    -e HF_HOME=/.cache/huggingface
    -e LOGNAME=mini-mesh
    -e MINI_MESH_VENV_BIN=/opt/venv/bin
    -e MINI_MESH_LOCAL_PREFIX=/usr/local
    -e PYTORCH_CUDA_ALLOC_CONF
    -e TORCH_HOME=/.cache/torch
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
    -e U2NET_HOME=/.cache/u2net
    -e USER=mini-mesh
    -e WANDB_MODE
    -e WANDB_PROJECT
  )
  mini_mesh_add_secret_args "$@"
  mini_mesh_add_x11_args "$@"
  mini_mesh_add_cache_args
  docker_args+=(-v "$mini_mesh_input_mount:/data")
  mini_mesh_add_attempt_args
  mini_mesh_add_sdfstudio_src_args
  mini_mesh_add_extra_args
}
