"""Exclusive file lock that works on Linux and Windows (Claude, 2026-12-03).

Drop-in for ``from fcntl import LOCK_EX, flock``: ``flock(f, LOCK_EX)`` blocks until ``f`` is locked,
and the lock is released when ``f`` is closed. ``fcntl`` does not exist on Windows; there the first
byte of the file is locked with ``msvcrt.locking``.
"""
from __future__ import annotations

try:
    from fcntl import LOCK_EX, flock
except ImportError:  # Windows
    import msvcrt
    import time

    LOCK_EX = 2

    def flock(f, _operation: int = LOCK_EX) -> None:
        while True:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.5)

__all__ = ["LOCK_EX", "flock"]
