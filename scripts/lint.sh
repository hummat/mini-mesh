#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

status=0

echo "== shellcheck =="
# SC2034: noisy for intentionally-set but externally-used env vars
# Note: shellcheck is not a Python package and must be system-installed
if ! command -v shellcheck >/dev/null 2>&1; then
  echo "WARNING: shellcheck not found, skipping shell linting"
else
  shellcheck -x -P SCRIPTDIR -e SC2034 scripts/*.sh scripts/generators/*/*.sh docker/*.sh || status=$?
fi

echo
echo "== ruff (Python lint) =="
uv run ruff check . || status=$?

echo
echo "== pyright (type checking) =="
uv run pyright || status=$?

echo
echo "== pytest (all tests, with coverage) =="
uv run pytest -n auto --cov=mini_mesh_viewer --cov-report=term-missing --cov-report=html || status=$?

exit "$status"
