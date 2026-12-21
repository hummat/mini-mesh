#!/usr/bin/env bash
# Records for the viewer, sourced by the stage scripts; events.py describes them. Without
# MINI_MESH_ATTEMPT_DIR, which the viewer's supervisor sets, every function here does nothing
# (`watched` only runs its command). A record that fails never fails the stage.

mini_mesh_events_py="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/events.py"

mini_mesh_event() {
  [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ] || return 0
  local command="$1"
  shift
  python3 "$mini_mesh_events_py" "$command" "$(basename "$0")" "$$" "$@" || true
}

# emit TYPE [key=text | key:=json]...
emit() {
  mini_mesh_event emit "$@"
}

# offer ROLE [--key K] [--meta JSON] FILE...: the files that exist become one artifact.
offer() {
  mini_mesh_event offer "$@"
}

# watched KIND [args...] -- COMMAND...: COMMAND, under events.py's watch-KIND when the viewer listens.
watched() {
  if [ -n "${MINI_MESH_ATTEMPT_DIR:-}" ]; then
    python3 "$mini_mesh_events_py" "watch-$1" "${@:2}"
    return
  fi
  while [ "$1" != -- ]; do
    shift
  done
  shift
  "$@"
}
