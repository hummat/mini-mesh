#!/usr/bin/env bash
# Build the wheel, install it into an empty environment and open the viewer's test data with it.
# Run `make web` first: the wheel ships the built web app.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
server=""
cleanup() {
  if [ -n "$server" ]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT

uv build --quiet --wheel --out-dir "$work" "$repo_root"
uv venv --quiet "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" "$work"/*.whl

# Away from the checkout, so that nothing is imported from it.
cd "$work"
export XDG_CACHE_HOME="$work/cache"
port="$(venv/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
venv/bin/mini-mesh-viewer --root "$repo_root/viewer/fixture/data" --repo "$repo_root" \
  --port "$port" >log.txt 2>&1 &
server=$!

if ! venv/bin/python - log.txt <<'EOF'; then
"""Open the start-up address as a browser would, and fetch the app and one mesh."""

import json
import re
import sys
import time
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

for _ in range(300):
    if match := re.search(r"(http://\S+)/\?token=(\S+)", Path(sys.argv[1]).read_text()):
        break
    time.sleep(0.1)
else:
    sys.exit("the viewer did not print its address")
address, token = match.groups()
browser = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))


def get(path: str) -> bytes:
    for _ in range(100):
        try:
            with browser.open(address + path) as response:
                return response.read()
        except ConnectionRefusedError:
            pass
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ConnectionRefusedError):
                raise
        time.sleep(0.1)
    sys.exit("the viewer does not answer")


page = get("/").decode()
scripts = re.findall(r'src="\.(/[^"]+\.js)"', page)
assert scripts and all(get(script) for script in scripts), "the page has no scripts"
get(f"/api/session?token={token}")
(run,) = json.loads(get("/api/runs"))["runs"]
artifacts = json.loads(get(f"/api/runs/{run['id']}"))["state"]["artifacts"]
mesh = next(a for a in artifacts if a["meta"].get("preferred"))
name = mesh["resources"][0]["name"]
assert get(f"/artifacts/{mesh['id']}/{mesh['rev']}/{name}").startswith(b"glTF")
EOF
  cat log.txt >&2
  exit 1
fi

dataset="$repo_root/viewer/fixture/data/statue"
venv/bin/mini-mesh-viewer export "$dataset" --repo "$repo_root" -o export.html
echo "[INFO]: the wheel installs, serves the test data and exports it"
