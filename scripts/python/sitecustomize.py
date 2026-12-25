"""Mini-mesh Python process defaults."""

from __future__ import annotations

import os
import sys

# train.sh reads this exit code; see _exit_on_fog.
FOG_EXIT_CODE = 86


def _configure_float32_matmul_precision() -> None:
    precision = os.environ.get("MINI_MESH_FLOAT32_MATMUL_PRECISION", "high")
    if precision == "default":
        return
    if precision not in {"highest", "high", "medium"}:
        print(
            "[mini-mesh] Ignoring invalid MINI_MESH_FLOAT32_MATMUL_PRECISION="
            f"{precision!r}; expected highest, high, medium, or default.",
            file=sys.stderr,
        )
        return

    try:
        import torch
    except ModuleNotFoundError:
        return

    torch.set_float32_matmul_precision(precision)


def _exit_on_fog() -> None:
    """With MINI_MESH_EXIT_ON_FOG (train.sh), end the training with FOG_EXIT_CODE once sdfstudio
    has logged that the surface is still a soft fog. Watching the log call here leaves the trainer's
    terminal, progress display and Ctrl-C as they are, which reading its output through a pipe
    would not."""
    if not os.environ.get("MINI_MESH_EXIT_ON_FOG"):
        return
    import multiprocessing

    from rich.console import Console

    log = Console.log

    def log_then_exit(self, *objects, _stack_offset: int = 1, **kwargs) -> None:
        # One frame further up, so the log line still names its caller.
        log(self, *objects, _stack_offset=_stack_offset + 1, **kwargs)
        # A worker of a multi-GPU run cannot hand its exit code to train.sh, so it goes on.
        if multiprocessing.parent_process() is None and any(
            "still a soft fog" in str(item) for item in objects
        ):
            sys.exit(FOG_EXIT_CODE)

    Console.log = log_then_exit


_configure_float32_matmul_precision()
_exit_on_fog()
