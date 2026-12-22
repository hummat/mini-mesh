#!/usr/bin/env bash
# Generate the JSON schemas and the TypeScript types from protocol.py.
#
#   viewer/protocol/generate.sh           rewrite them
#   viewer/protocol/generate.sh --check   fail when they are stale; writes nothing into the checkout
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

types=viewer/web/src/protocol.gen.ts
json2ts=viewer/web/node_modules/.bin/json2ts
if [ ! -x "$json2ts" ]; then
  echo "error: $json2ts not found; run 'npm ci --prefix viewer/web'" >&2
  exit 1
fi

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
uv run --frozen python -m mini_mesh_viewer.protocol "$out"
"$json2ts" --no-additionalProperties \
  --bannerComment "// Generated from protocol.py by 'make protocol'. Do not edit." \
  "$out/schema.json" "$out/protocol.gen.ts"

if [ "${1:-}" = --check ]; then
  status=0
  for name in schema.json producer.schema.json; do
    diff -u "viewer/protocol/$name" "$out/$name" || status=1
  done
  diff -u "$types" "$out/protocol.gen.ts" || status=1
  [ "$status" -eq 0 ] || echo "error: the generated protocol files are stale; run 'make protocol'" >&2
  exit "$status"
fi
cp "$out/schema.json" "$out/producer.schema.json" viewer/protocol/
mkdir -p "$(dirname "$types")"
cp "$out/protocol.gen.ts" "$types"
