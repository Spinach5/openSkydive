"""Keeps stdout for protocol events alone."""

import asyncio
import codecs
import io
import os
import sys
from typing import Awaitable, Callable, TextIO


def claim_stdout() -> TextIO:
    """Return the only stream that reaches the real stdout.

    Everything else that writes to stdout afterwards, including libraries and
    child processes, lands on stderr, so stray text cannot corrupt the events.
    """
    sys.stdout.flush()
    events = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return events


def stdin_reader() -> Callable[[], Awaitable[str]]:
    """Return the coroutine that reads the next command line from stdin; ``""`` is the end of input.

    Commands are UTF-8, as the app writes them, whatever code page or locale this process started with.

    On Windows a thread blocked in ``ReadFile`` on the stdin pipe stalls every other call that asks about that
    handle. Loading a DLL that brings its own C runtime does ask (the runtime checks each standard handle while it
    starts), so the first ``import numpy`` in any thread hung until the app sent another line, and the first task
    sat at Thinking. There the pipe is polled with ``PeekNamedPipe`` and read only when bytes are waiting, so no
    read is ever left pending. Elsewhere, and when stdin is not a pipe, a thread reads lines as before.
    """
    sys.stdin.reconfigure(encoding="utf-8", errors="strict")
    if sys.platform == "win32":
        lines = _WindowsPipeLines.open(sys.stdin)
        if lines is not None:
            return lines.read_line
    return _thread_read_line


async def _thread_read_line() -> str:
    return await asyncio.to_thread(sys.stdin.readline)


class _WindowsPipeLines:
    """Lines from a Windows pipe, read without ever blocking in ``ReadFile``."""

    POLL_SECONDS = 0.01  # at most this much later than a blocking read; a stop is two key presses apart anyway
    _FILE_TYPE_PIPE = 3
    _ERROR_BROKEN_PIPE = 109

    def __init__(self, fd: int, handle: int, kernel32, decoder) -> None:
        self._fd = fd
        self._handle = handle
        self._kernel32 = kernel32
        self._decoder = decoder
        self._text = ""
        self._ended = False

    @classmethod
    def open(cls, stream: TextIO) -> "_WindowsPipeLines | None":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        try:
            fd = stream.fileno()
        except (AttributeError, OSError, ValueError):
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileType.argtypes = [wintypes.HANDLE]
        kernel32.GetFileType.restype = wintypes.DWORD
        kernel32.PeekNamedPipe.argtypes = [
            wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD,
        ]
        kernel32.PeekNamedPipe.restype = wintypes.BOOL
        handle = msvcrt.get_osfhandle(fd)
        if kernel32.GetFileType(handle) != cls._FILE_TYPE_PIPE:
            return None
        # Commands are UTF-8, as the app writes them; universal newlines as sys.stdin.readline.
        decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8")("strict"), translate=True,
        )
        return cls(fd, handle, kernel32, decoder)

    async def read_line(self) -> str:
        while True:
            end = self._text.find("\n")
            if end >= 0:
                line, self._text = self._text[: end + 1], self._text[end + 1:]
                return line
            if self._ended:
                line, self._text = self._text, ""
                return line
            waiting = self._waiting()
            if waiting is None:
                self._text += self._decoder.decode(b"", final=True)
                self._ended = True
            elif waiting:
                data = os.read(self._fd, waiting)  # returns at once: the bytes are already there
                if data:
                    self._text += self._decoder.decode(data)
                else:
                    self._text += self._decoder.decode(b"", final=True)
                    self._ended = True
            else:
                await asyncio.sleep(self.POLL_SECONDS)

    def _waiting(self) -> int | None:
        """Bytes waiting in the pipe, or None once the writer has closed it."""
        import ctypes
        from ctypes import wintypes

        available = wintypes.DWORD(0)
        if self._kernel32.PeekNamedPipe(self._handle, None, 0, None, ctypes.byref(available), None):
            return available.value
        if ctypes.get_last_error() == self._ERROR_BROKEN_PIPE:
            return None
        raise ctypes.WinError(ctypes.get_last_error())
