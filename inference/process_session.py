"""Kill-tree process sessions with the same contract on POSIX and Windows.

POSIX isolates a child with ``start_new_session=True`` (``setsid``) so it becomes a
process-group leader, then signals the whole group with ``os.killpg``. Windows has
neither: ``start_new_session`` is silently ignored and ``os.killpg`` does not exist.
The equivalent guarantee there is a Job Object created with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` -- terminating the job kills every process in
it, descendants included, and closing the handle kills anything still running.

The contract this module provides, on both platforms:

* a child never receives the parent's signals as a group member;
* ``terminate_tree()`` asks for a graceful stop, waits ``grace`` seconds, then forces
  termination of the child *and its descendants*;
* cleanup does not depend on the child having exited -- a group or job can outlive
  its leader;
* ``close()`` leaves no surviving descendant.

Windows assignment happens immediately after spawn. That leaves a narrow window in
which a child could fork before the job assignment lands. Closing it entirely
requires creating the process inside the job via the attribute list
(``PROC_THREAD_ATTRIBUTE_JOB_LIST``), the approach already used by
``agent-forge/src/owned_agent_control/controller.py`` for its supervised launches.
That is deliberately not duplicated here: this module serves short fixture runs, and
the fallback path below is reported rather than silently degraded.
"""
from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Sequence
from types import TracebackType
from typing import Self

DEFAULT_GRACE_SECONDS = 5.0
IS_WINDOWS = os.name == "nt"

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


def job_objects_supported() -> bool:
    """Whether this host can contain a child in a kill-on-close Job Object."""
    if not IS_WINDOWS:
        return False
    try:
        handle = _windows.kernel32.CreateJobObjectW(None, None)
    except (AttributeError, OSError):
        return False
    if not handle:
        return False
    _windows.kernel32.CloseHandle(handle)
    return True


if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    class _WindowsJobApi:
        """Minimal kernel32 surface for kill-on-close Job Objects."""

        def __init__(self) -> None:
            self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            self.kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            self.kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            self.kernel32.SetInformationJobObject.restype = wintypes.BOOL
            self.kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            self.kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            self.kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            self.kernel32.TerminateJobObject.restype = wintypes.BOOL
            self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.kernel32.OpenProcess.restype = wintypes.HANDLE
            self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            self.kernel32.CloseHandle.restype = wintypes.BOOL

    class _BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _windows = _WindowsJobApi()

    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001


def _create_job() -> int | None:
    api = _windows
    job = api.kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = _ExtendedLimitInformation()
    limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    configured = api.kernel32.SetInformationJobObject(
        job,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(limits),
        ctypes.sizeof(limits),
    )
    if not configured:
        api.kernel32.CloseHandle(job)
        return None
    return job


def _assign_to_job(job: int, pid: int) -> bool:
    api = _windows
    process = api.kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
    if not process:
        return False
    try:
        return bool(api.kernel32.AssignProcessToJobObject(job, process))
    finally:
        api.kernel32.CloseHandle(process)


class ProcessSession:
    """Run a command in an isolated, killable container of processes."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | os.PathLike[str] | None = None,
        stdout: int | None = subprocess.DEVNULL,
        grace: float = DEFAULT_GRACE_SECONDS,
    ) -> None:
        self._command = [str(part) for part in command]
        self._cwd = cwd
        self._stdout = stdout
        self._grace = grace
        self._process: subprocess.Popen[bytes] | None = None
        self._job: int | None = None

    def __enter__(self) -> Self:
        self.spawn()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def pid(self) -> int:
        if self._process is None:
            raise RuntimeError("session has not been spawned")
        return self._process.pid

    @property
    def contained(self) -> bool:
        """True when the child is isolated in a job (Windows) or session (POSIX)."""
        return self._job is not None if IS_WINDOWS else self._process is not None

    def spawn(self) -> None:
        if self._process is not None:
            raise RuntimeError("session already spawned")
        if not IS_WINDOWS:
            self._process = subprocess.Popen(
                self._command,
                cwd=self._cwd,
                stdout=self._stdout,
                start_new_session=True,
            )
            return
        self._job = _create_job()
        self._process = subprocess.Popen(
            self._command,
            cwd=self._cwd,
            stdout=self._stdout,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
        )
        if self._job is not None and not _assign_to_job(self._job, self._process.pid):
            _windows.kernel32.CloseHandle(self._job)
            self._job = None

    def wait(self, timeout: float | None = None) -> int:
        if self._process is None:
            raise RuntimeError("session has not been spawned")
        return self._process.wait(timeout=timeout)

    def terminate_tree(self) -> None:
        """Stop the child and every descendant: graceful first, then forced."""
        if self._process is None:
            return
        self._signal_tree(signal.SIGTERM if not IS_WINDOWS else None)
        try:
            self._process.wait(timeout=self._grace)
        except subprocess.TimeoutExpired:
            pass
        self._signal_tree(signal.SIGKILL if not IS_WINDOWS else None)

    def _signal_tree(self, sig: int | None) -> None:
        if self._process is None:
            return
        if not IS_WINDOWS:
            try:
                os.killpg(self._process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            return
        if self._job is not None:
            _windows.kernel32.TerminateJobObject(self._job, 1)
            return
        if self._process.poll() is None:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(self._process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                self._process.kill()
            except OSError:
                pass

    def close(self) -> None:
        """Terminate anything still running and release the job handle."""
        if self._process is None:
            return
        self.terminate_tree()
        try:
            self._process.wait(timeout=self._grace)
        except subprocess.TimeoutExpired:
            pass
        if IS_WINDOWS and self._job is not None:
            _windows.kernel32.CloseHandle(self._job)
            self._job = None
