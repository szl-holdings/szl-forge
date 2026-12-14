"""Host capability probe for tests whose fixtures require symbolic links.

Windows only allows ``os.symlink`` when the calling process holds
``SeCreateSymbolicLinkPrivilege``. Enabling Developer Mode grants it to a
non-elevated user; otherwise it is admin-only, and ``os.symlink`` raises
``OSError`` with ``WinError 1314``.

Tests that build a symlink to prove the runtime refuses symlinked targets and
parents raise in setup on such a host. They never reach the invariant they
assert, so failing them reports a missing OS privilege as a product defect.
Gating on the probe keeps the result honest: the invariant runs where the host
can construct the fixture, and is reported as SKIPPED with the reason where it
cannot. Skipping is not permission to drop coverage -- enable Developer Mode or
run elevated to exercise these tests on Windows.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

PRIVILEGE_ERROR = 1314


def _probe_symlink_support() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="szl-symlink-probe-") as directory:
        root = Path(directory)
        target = root / "target"
        target.write_text("probe", encoding="utf-8")
        try:
            os.symlink(target, root / "link")
        except OSError as error:
            if error.winerror == PRIVILEGE_ERROR:
                return False, (
                    "host cannot create symbolic links: WinError 1314, "
                    "SeCreateSymbolicLinkPrivilege is not held. Enable Windows "
                    "Developer Mode or run elevated to exercise this invariant."
                )
            return False, f"host cannot create symbolic links: {error}"
        except NotImplementedError as error:
            return False, f"host cannot create symbolic links: {error}"
    return True, "symbolic links are supported"


SYMLINK_SUPPORTED, SYMLINK_SKIP_REASON = _probe_symlink_support()
