"""Start the processes of the check lanes, and stop all that they leave behind.

The system can give the number of a stopped process to a different program. So this module
never sends a signal to a number only. It keeps each number with a time, and the process with
that number must be older. psutil compares the start time again directly before each signal.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

import psutil

T = TypeVar("T")


def _process(pid: int, started_before: float) -> psutil.Process | None:
    """Return the process if it runs and is old enough. In case of doubt, return None."""
    with contextlib.suppress(psutil.Error):
        process = psutil.Process(pid)
        if process.create_time() <= started_before and process.status() != psutil.STATUS_ZOMBIE:
            return process
    return None


def _group_of(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _members(group: int, started_before: float) -> set[psutil.Process]:
    try:
        pids = [pid for pid in psutil.pids() if _group_of(pid) == group]
    except (OSError, psutil.Error):  # A sandbox can hide the list. The records of the hook still apply.
        return set()
    return {process for pid in pids if (process := _process(pid, started_before))}


def _stop(find_running: Callable[[], set[psutil.Process]], *, grace_seconds: float) -> None:
    """Ask the processes to stop. After the grace time, stop them by force."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        asked: set[psutil.Process] = set()
        deadline = time.monotonic() + grace_seconds
        while (running := find_running()) and time.monotonic() < deadline:
            for process in running - asked:
                with contextlib.suppress(psutil.Error):
                    process.send_signal(sig)
            asked |= running
            time.sleep(0.05)


class _ProcessRegistry:
    """The processes of one check run.

    Each lane has its own process group. A process that leaves the group is found by its
    record: for each process that Python starts in the run, the hook writes `<pid>.pid`.
    """

    def __init__(self, pid_dir: Path) -> None:
        # The signal handler can interrupt the thread that holds the lock.
        self._lock = threading.RLock()
        self._lanes: dict[int, float] = {}  # The number of each running lane, and the time after its start.
        self._pid_dir = pid_dir
        self.interrupted = threading.Event()

    def run(self, command: Sequence[str], at_exit: Callable[[int], T] = int, **options: Any) -> T:
        """Run one lane to its end, and return the result of `at_exit(exit_code)`.

        Then stop the rest of its group. A report from that time comes too late for `at_exit`.
        """
        with self._lock:
            if self.interrupted.is_set():
                raise RuntimeError("The run stops. No new lane can start.")
            process = subprocess.Popen(command, start_new_session=True, **options)
            self._lanes[process.pid] = time.time()
        try:
            try:
                exit_code = process.wait()
            finally:
                ended = time.time()
                del self._lanes[process.pid]
            return at_exit(exit_code)
        finally:
            _stop(lambda: _members(process.pid, ended), grace_seconds=1.0)

    def _running(self) -> set[psutil.Process]:
        """Return the lanes and the recorded processes that still run, and the groups that they lead."""
        records = {int(record.stem): record.stat().st_mtime for record in self._pid_dir.glob("*.pid")}
        found = {process for item in (records | self._lanes).items() if (process := _process(*item))}
        leaders = [process.pid for process in found if _group_of(process.pid) == process.pid]
        return found.union(*(_members(leader, time.time()) for leader in leaders))

    def stop_running(self) -> None:
        """Stop all processes of the run, also those in a different process group."""
        with self._lock:
            _stop(self._running, grace_seconds=2.0)

    def stop_all(self) -> None:
        """Stop all processes, and let no new lane start."""
        self.interrupted.set()
        self.stop_running()
