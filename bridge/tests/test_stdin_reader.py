"""The bridge reads commands from a stdin pipe without stalling the rest of the process.

On Windows a thread blocked in ``ReadFile`` on the stdin pipe made the first ``import numpy`` hang until the app
sent another line, so the first task sat at Thinking (``stdin_reader``). These tests run the bridge's reader in a
child process whose stdin is a pipe, as the app starts it.
"""

import json
import os
import subprocess
import sys

import pytest

# Reads lines with the bridge's reader and echoes each one back as repr(), then "EOF" at the end of input.
# The echo is UTF-8, as the tests decode it: a Windows code page has no "✓" to print.
ECHO = """
import asyncio, sys
from openskydive_bridge.stdio import stdin_reader

sys.stdout.reconfigure(encoding="utf-8")

async def main():
    read_line = stdin_reader()
    while line := await read_line():
        print(repr(line), flush=True)
    print("EOF", flush=True)

asyncio.run(main())
"""

# While the reader waits for a line, a worker thread imports numpy, as the agent's first build does.
IMPORT_WHILE_READING = """
import asyncio, importlib, sys
from openskydive_bridge.stdio import stdin_reader

async def main():
    read_line = stdin_reader()
    reading = asyncio.ensure_future(read_line())
    await asyncio.sleep(0.5)
    await asyncio.to_thread(importlib.import_module, "numpy")
    print("imported", flush=True)
    print(repr(await reading), flush=True)

asyncio.run(main())
"""


# Turns one finish command from stdin into the done event the bridge writes back.
FINISH_UTF8 = """
import asyncio
from openskydive_bridge.protocol import Event, encode_event, parse_command
from openskydive_bridge.stdio import claim_stdout, stdin_reader

async def main():
    events = claim_stdout()
    read_line = stdin_reader()
    command = parse_command(await read_line())
    done = Event("done", {"task": command.task, "summary": command.summary, "steps": 0})
    print(encode_event(done, lambda text: text), file=events, flush=True)

asyncio.run(main())
"""


def _child(program, **env):
    return subprocess.Popen(
        [sys.executable, "-c", program],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONUTF8": "0", **env},
    )


def test_lines_come_through_whole_and_the_end_of_input_is_empty():
    child = _child(ECHO)
    out, err = child.communicate("start ✓\r\nsecond\nlast without newline".encode(), timeout=30)
    assert child.returncode == 0, err.decode(errors="replace")
    # As sys.stdin.readline: Windows translates "\r\n", macOS and Linux keep it.
    first = "'start ✓\\n'" if sys.platform == "win32" else "'start ✓\\r\\n'"
    assert out.decode().splitlines() == [first, "'second\\n'", "'last without newline'", "EOF"]


def test_commands_are_read_as_utf8_whatever_the_process_code_page():
    # Windows starts Python on the system code page; the app writes commands as UTF-8. A surrogate left by
    # decoding it as GBK also fails to write the done event, leaving the task in working.
    summary = "链路验证通过（begin/finish）"
    command = {"dir": "command", "type": "finish", "task": "t1", "summary": summary}
    # Raw UTF-8, as the app sends it: escaped to ASCII the line reads the same on every code page.
    line = json.dumps(command, ensure_ascii=False) + "\n"
    child = _child(FINISH_UTF8, PYTHONIOENCODING="gbk:surrogateescape")
    out, err = child.communicate(line.encode("utf-8"), timeout=30)
    assert child.returncode == 0, err.decode(errors="replace")
    assert json.loads(out.decode("utf-8")) == {
        "dir": "event", "type": "done", "task": "t1", "summary": summary, "steps": 0,
    }


def test_a_line_written_in_pieces_is_read_once_it_is_complete():
    child = _child(ECHO)
    try:
        for piece in (b'{"type": ', "\"stop\"}\n".encode()[:3], "\"stop\"}\n".encode()[3:]):
            child.stdin.write(piece)
            child.stdin.flush()
        assert child.stdout.readline().decode().strip() == repr('{"type": "stop"}\n')
    finally:
        child.stdin.close()
        child.wait(timeout=30)


def test_importing_numpy_while_the_reader_waits_does_not_hang():
    pytest.importorskip("numpy")
    child = _child(IMPORT_WHILE_READING)
    try:
        # Before the fix this read never returned on Windows: the import waited for a line nobody sent.
        first = _read_line_within(child, seconds=120)
        assert first == "imported", child.stderr.read().decode(errors="replace") if not first else first
        child.stdin.write(b"go\n")
        child.stdin.flush()
        assert _read_line_within(child, seconds=30) == repr("go\n")
    finally:
        child.kill()
        child.wait(timeout=30)


@pytest.mark.skipif(sys.platform != "win32", reason="the hang is Windows only")
def test_the_old_thread_reader_still_hangs_here_so_the_test_above_means_something():
    """If this runner stops showing the hang, the test above passes without proving the fix."""
    pytest.importorskip("numpy")
    old = IMPORT_WHILE_READING.replace(
        "from openskydive_bridge.stdio import stdin_reader", "",
    ).replace("read_line = stdin_reader()", "read_line = lambda: asyncio.to_thread(sys.stdin.readline)")
    child = _child(old)
    try:
        assert _read_line_within(child, seconds=15) == ""
    finally:
        child.kill()
        child.wait(timeout=30)


def _read_line_within(child, seconds):
    """One line of the child's output, or "" when none comes in time."""
    import threading

    got = []
    reader = threading.Thread(target=lambda: got.append(child.stdout.readline()), daemon=True)
    reader.start()
    reader.join(seconds)
    return got[0].decode().strip() if got else ""


@pytest.mark.skipif(sys.platform != "win32", reason="the pipe reader is the Windows path")
def test_windows_reads_a_pipe_by_peeking_and_a_console_or_file_with_a_thread(tmp_path):
    from openskydive_bridge import stdio

    program = (
        "import sys; from openskydive_bridge import stdio; "
        "print(stdio.stdin_reader() is stdio._thread_read_line)"
    )
    piped = subprocess.run([sys.executable, "-c", program], input=b"", capture_output=True, timeout=30)
    assert piped.stdout.decode().strip() == "False"
    source = tmp_path / "commands.txt"
    source.write_bytes(b"")
    with source.open("rb") as file:
        from_file = subprocess.run([sys.executable, "-c", program], stdin=file, capture_output=True, timeout=30)
    assert from_file.stdout.decode().strip() == "True"
    assert stdio._WindowsPipeLines.POLL_SECONDS <= 0.05
