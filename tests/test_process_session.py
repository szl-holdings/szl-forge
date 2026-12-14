"""Real-process proof that a session kills its whole tree, on POSIX and Windows.

The mocked tests in tests/test_minicpm5_matched_cleanup.py assert the cleanup
contract; this module asserts the observable outcome against real processes,
including a negative control so a passing result cannot be vacuous.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from inference.process_session import IS_WINDOWS, ProcessSession, job_objects_supported

GRANDCHILD_SCRIPT = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "open(sys.argv[1], 'w').write(str(child.pid))\n"
    "time.sleep(120)\n"
)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _alive(pid: int) -> bool:
    """Whether pid is still running, treating a reaped zombie as gone."""
    if IS_WINDOWS:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().split(") ", 1)[1].split(" ", 1)[0] != "Z"
        except (IndexError, OSError):
            return True
    return True


def _force_kill(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _wait_for_pid(path: Path, timeout: float = 20.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text().strip()
            if text:
                return int(text)
        time.sleep(0.05)
    raise AssertionError("the grandchild never reported its pid")


class ProcessSessionTests(unittest.TestCase):
    def test_terminate_tree_kills_grandchild(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "grandchild.pid"
            session = ProcessSession([sys.executable, "-c", GRANDCHILD_SCRIPT, str(pidfile)])
            grandchild = 0
            try:
                session.spawn()
                grandchild = _wait_for_pid(pidfile)
                self.assertTrue(_alive(grandchild), "fixture grandchild did not start")
                session.terminate_tree()
            finally:
                session.close()
            self.assertFalse(_alive(grandchild), "grandchild survived terminate_tree")

    def test_close_leaves_no_survivor(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "grandchild.pid"
            with ProcessSession([sys.executable, "-c", GRANDCHILD_SCRIPT, str(pidfile)]):
                grandchild = _wait_for_pid(pidfile)
                self.assertTrue(_alive(grandchild), "fixture grandchild did not start")
            self.assertFalse(_alive(grandchild), "grandchild survived the session context")

    def test_normal_exit_returns_code(self):
        with ProcessSession([sys.executable, "-c", "import sys; sys.exit(3)"]) as session:
            self.assertEqual(session.wait(timeout=60), 3)

    def test_control_killing_only_the_child_leaves_the_grandchild_alive(self):
        """Negative control: without containment the grandchild outlives its parent.

        If this ever fails, the kill-tree tests above prove nothing, because the
        descendant would be dying on its own.
        """
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "grandchild.pid"
            child = subprocess.Popen(
                [sys.executable, "-c", GRANDCHILD_SCRIPT, str(pidfile)],
                stdout=subprocess.DEVNULL,
            )
            grandchild = _wait_for_pid(pidfile)
            try:
                child.kill()
                child.wait(timeout=30)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not _alive(grandchild):
                    time.sleep(0.05)
                self.assertTrue(
                    _alive(grandchild),
                    "control invalid: the grandchild died without a tree kill",
                )
            finally:
                _force_kill(grandchild)


@unittest.skipUnless(IS_WINDOWS, "Job Objects are a Windows mechanism")
class JobContainmentTests(unittest.TestCase):
    def test_spawned_child_is_contained_in_a_job(self):
        self.assertTrue(job_objects_supported(), "kernel32 job APIs unavailable on this host")
        with ProcessSession([sys.executable, "-c", "import time; time.sleep(30)"]) as session:
            self.assertTrue(session.contained, "child was not assigned to a job")


if __name__ == "__main__":
    unittest.main()
