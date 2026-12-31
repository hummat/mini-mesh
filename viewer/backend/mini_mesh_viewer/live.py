"""The relay between a browser's WebSocket and the socket of the process that trains.

The live hook in the trainer listens on `live.sock` in the attempt's live directory (see
runs.live_dir). To the trainer goes one command per line, as the browser sent it; from the trainer
come messages of protocol.LiveMessage, each after its length as a little-endian u32. The hook
sends a frame only on a credit from the browser, so nothing piles up here.
"""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path

from starlette.websockets import WebSocket, WebSocketDisconnect

from .protocol import dump, parse_command

MESSAGE_LIMIT = (16 << 20) + (4 << 10)  # bytes of a frame's payload and header
# Close codes. 1000: training ended or another window took over, as the last message says.
BAD_COMMAND, NOT_LIVE, REFUSED = 4400, 4404, 4409


async def _to_browser(reader: asyncio.StreamReader, websocket: WebSocket) -> tuple[int, str]:
    while True:
        try:
            (size,) = struct.unpack("<I", await reader.readexactly(4))
            if size > MESSAGE_LIMIT:
                return 1011, "the trainer sent too much"
            message = await reader.readexactly(size)
        except (asyncio.IncompleteReadError, ConnectionError):
            return 1000, "the trainer closed the connection"
        await websocket.send_bytes(message)


async def _to_trainer(websocket: WebSocket, writer: asyncio.StreamWriter) -> tuple[int, str]:
    while True:
        try:
            command = parse_command(await websocket.receive_text())
        except (KeyError, ValueError):  # KeyError: a binary message
            return BAD_COMMAND, "not a live command"
        writer.write(dump(command).encode() + b"\n")
        await writer.drain()


async def relay(websocket: WebSocket, path: Path | None) -> None:
    """Connect the accepted WEBSOCKET with the trainer listening at PATH until either leaves."""
    try:
        if path is None:
            raise FileNotFoundError
        reader, writer = await asyncio.open_unix_connection(path)
    except OSError:
        await websocket.close(NOT_LIVE, "nothing trains with a live preview here")
        return
    ways = [
        asyncio.create_task(_to_browser(reader, websocket)),
        asyncio.create_task(_to_trainer(websocket, writer)),
    ]
    try:
        done, _ = await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
        # What the trainer said last must arrive also when it hung up on a command.
        try:
            code, reason = (ways[0] if ways[0] in done else done.pop()).result()
        except ConnectionError:
            code, reason = await ways[0]
        await websocket.close(code, reason)
    except (WebSocketDisconnect, RuntimeError):  # the browser left; RuntimeError: while sending
        pass
    finally:
        for way in ways:
            way.cancel()
        await asyncio.gather(*ways, return_exceptions=True)
        writer.close()
