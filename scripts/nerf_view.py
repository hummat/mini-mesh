#!/usr/bin/env python3
"""Show a finished NeRF from any side: answers the app's camera with pictures, over a Unix socket.

The app starts it for a run of its own (viewer/backend/mini_mesh_viewer/nerf.py) and stops it when a
training needs the graphics card. It ends by itself once no browser has been there for a while.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from render_nerfstudio_orbit import _override_portable_paths

ALONE_S = 30.0  # without a browser, before the memory of the graphics card is given back


def serve(load_config: Path, data: Path, socket: Path) -> None:
    from nerfstudio.engine.live_preview import Budget, Preview
    from nerfstudio.utils.eval_utils import eval_setup

    config, pipeline, _, step = eval_setup(
        load_config,
        test_mode="inference",
        update_config_callback=lambda config: _override_portable_paths(config, load_config, data),
    )
    # There is no training that the pictures could take time from.
    preview = Preview(socket, pipeline.model, Budget(train_share=0.0), config.mixed_precision)
    link = preview.link
    print(f"[INFO]: showing step {step}", flush=True)
    try:
        seen = time.monotonic()
        while time.monotonic() - seen < ALONE_S:
            if link.client is None:
                with link.changed:
                    link.changed.wait(1.0)
                continue
            # Returns when the browser has left, or no longer asks for pictures of this quality.
            with preview.budget.spending():
                preview.after_step(step)
            seen = time.monotonic()
            time.sleep(0.01)
    finally:
        preview.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--socket", required=True, type=Path)
    args = parser.parse_args()
    # The first process of a container is not ended by a signal that it does not handle.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    serve(args.load_config, args.data, args.socket)


if __name__ == "__main__":
    main()
