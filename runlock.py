"""
Exclusive lock on the weights folder: one run at a time.

Two conductors on the same `weights/` folder would both write `metrics.csv`,
`train_state.pkl`, `champion.pt`, `ladder.json` and the same temporary files of
the C++ engine.

It is an operating-system lock: the kernel releases it when the process ends,
however it ends.

Usage:

    with acquire(weights_dir):
        ...   # the only run on this folder

Raises RunLockError if another run already holds the folder; the message says
who holds it (PID, machine, start time).
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from typing import Iterator, TextIO

LOCK_NAME = ".run.lock"


class RunLockError(RuntimeError):
    """The weights folder is already in use by another run."""


# --- lock primitives, one per platform ---------------------------------------
# Both are NON-blocking: they fail at once, with a message.
try:                                    # POSIX (Linux, macOS)
    import fcntl

    def _try_lock(fh: TextIO) -> bool:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fh: TextIO) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

except ImportError:                     # Windows
    import msvcrt

    # Windows locks BYTE RANGES, and the lock is mandatory: nobody can even
    # READ the locked bytes. So a byte at a very high offset is locked, far
    # beyond the data: every contender asks for the same byte, and the JSON at
    # the start of the file stays readable. Locking beyond the end of the file
    # does not make it grow.
    _LOCK_OFFSET = 1 << 30

    def _try_lock(fh: TextIO) -> bool:
        try:
            fh.seek(_LOCK_OFFSET)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fh: TextIO) -> None:
        with contextlib.suppress(OSError):
            fh.seek(_LOCK_OFFSET)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _read_holder(path: str) -> str:
    """Who holds the lock, in readable form. It never raises: it is called
    while already failing."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return (f"PID {d.get('pid', '?')} on {d.get('host', '?')}, "
                f"started at {d.get('started', '?')}")
    except Exception:
        return "unknown process (the lock file is not readable)"


@contextlib.contextmanager
def acquire(weights_dir: str) -> Iterator[str]:
    """Takes the exclusive lock on `weights_dir` for the duration of the block."""
    os.makedirs(weights_dir, exist_ok=True)
    path = os.path.join(weights_dir, LOCK_NAME)

    # "a+" and not "w": "w" would truncate the file, and with it the data of the
    # run that holds the lock.
    fh = open(path, "a+", encoding="utf-8")
    if not _try_lock(fh):
        holder = _read_holder(path)
        fh.close()
        raise RunLockError(
            f"the weights folder '{weights_dir}' is already in use by another "
            f"run ({holder}).\n"
            "      Two runs on the same folder overwrite each other's weights, "
            "state and metrics.\n"
            "      Stop the other run, or use a different folder: "
            "DAMA_WEIGHTS_DIR=weights2 ...")

    try:
        fh.seek(0)
        fh.truncate()
        json.dump({"pid": os.getpid(), "host": socket.gethostname(),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
        fh.flush()
        yield path
    finally:
        _unlock(fh)
        fh.close()
        # The file stays on disk: removing it would open a race in which another
        # process has already opened the same path and ends up locking an
        # unlinked inode.
