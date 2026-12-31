"""A finished NeRF to turn: one process at a time (scripts/nerf_view.py) that renders it on request.

It takes memory of the graphics card, so it goes as soon as any run starts, and none starts while a
run goes on. It also ends by itself once no browser is connected, whatever became of this service.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

from starlette.concurrency import run_in_threadpool

from . import runs
from .service import Service

POLL = 0.2  # seconds between looks for the socket while the model loads
WATCH = 2.0  # seconds between looks for a run that needs the graphics card
GRACE = 10.0  # seconds the process gets to end by itself

log = logging.getLogger("mini_mesh_viewer")


class NerfView:
    def __init__(self, service: Service) -> None:
        self.service = service
        self.run: str | None = None
        self.shown: runs.Shown | None = None
        self.lock = asyncio.Lock()  # held while a process is started or ended
        self.watcher: asyncio.Task[None] | None = None

    async def open(self, run: str) -> Path:
        """The socket that shows the NeRF of RUN, once its model is loaded; runs.Refused or
        service.Problem when that cannot be."""
        async with self.lock:
            if self.run != run or self.shown is None or self.shown.process.poll() is not None:
                await self._end()
                run_dir = await run_in_threadpool(self.service.run_dir, run)
                service = self.service
                self.shown = await run_in_threadpool(
                    runs.show_nerf, run_dir, service.repo, service.catalogue
                )
                self.run = run
                self.watcher = asyncio.create_task(self._watch())
            shown = self.shown
        while not shown.socket.exists():
            if shown.process.poll() is not None:
                raise runs.Refused(await run_in_threadpool(shown.problem))
            await asyncio.sleep(POLL)
        return shown.socket

    async def close(self) -> None:
        async with self.lock:
            await self._end()

    async def _watch(self) -> None:
        """Give the graphics card to the first run that starts."""
        while True:
            await asyncio.sleep(WATCH)
            try:
                busy = await run_in_threadpool(runs.gpu_in_use)
            except Exception:
                log.exception("could not check whether a run needs the graphics card")
                continue
            if busy:
                self.watcher = None  # so that closing does not cancel this task
                return await self.close()

    async def _end(self) -> None:
        if self.watcher is not None:
            self.watcher.cancel()
            self.watcher = None
        if self.shown is None:
            return
        shown, self.shown, self.run = self.shown, None, None
        await run_in_threadpool(_stop, shown.process)
        shutil.rmtree(shown.socket.parent, ignore_errors=True)


def _stop(process: subprocess.Popen[bytes]) -> None:
    """End PROCESS and its group, in which the Docker client passes the signal on."""
    for number in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, number)
        with suppress(subprocess.TimeoutExpired):
            process.wait(GRACE)
            return
