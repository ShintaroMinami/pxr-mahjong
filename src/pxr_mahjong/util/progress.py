"""Timestamped progress lines, printed and appended to a log file."""
from __future__ import annotations

import time
from pathlib import Path


def log_line(msg: str, path: str | Path | None = None) -> str:
    """Print the message with the local date and time, append it to `path` if given, and return the line."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with open(path, "a") as f:
            f.write(line + "\n")
    return line
