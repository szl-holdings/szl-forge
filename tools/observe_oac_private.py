# SPDX-License-Identifier: Apache-2.0
"""Observe the fixed private v1 inventory. Never load PR code, model code or data rows."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from tools import publish_oac_hub as hub

REPO = "szl-holdings/szl-forge"
PROFILE = hub.PROFILES["oac-v1-model"]
OBSERVED_PARENT = "8e0a1224790299b099965035eff9415a4b78d366"
OBSERVED_DIGEST = "44d5058359ac01fb220192bcf44f6f4d684d14086a966ff95f94a5e6176b4d2c"
SCOPE = "szl.oac-private-observation/v1"


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode("ascii")).hexdigest()


def identity(number: str, head: str, base: str, pull: dict) -> None:
    if (not re.fullmatch("[1-9][0-9]{0,8}", number)
            or not all(re.fullmatch("[a-f0-9]{40}", sha) for sha in (head, base))
            or pull["number"] != int(number) or pull["state"] != "open"
            or pull["base"]["ref"] != "main"
            or pull["head"]["sha"] != head or pull["base"]["sha"] != base
            or any(pull[k]["repo"]["full_name"] != REPO for k in ("base", "head"))):
        raise ValueError("untrusted or stale pull request")


def observe(api, read_file, *, required=OBSERVED_DIGEST) -> None:
    def confirm():
        info = api.repo_info(PROFILE.repo_id, repo_type="model", revision="main")
        if (getattr(info, "private", None) is not True
                or hub.check_identity_dry_run(info, PROFILE) != OBSERVED_PARENT):
            raise ValueError("private identity or parent differs")

    confirm()
    listing, data = hub.hub_snapshot(api, PROFILE, OBSERVED_PARENT, read_file)
    evidence = hub.evidence_for(data)
    observed = {
        "profile": PROFILE.key, "target": PROFILE.repo_id, "revision": OBSERVED_PARENT,
        "inventory": sorted(listing),
        "files": [[path, ev["bytes"], ev["sha256"]] for path, ev in sorted(evidence.items())],
    }
    if set(data) != PROFILE.files or digest(observed) != required:
        raise ValueError("unreviewed snapshot")
    confirm()


def pull_request(number: str) -> dict:
    if not re.fullmatch("[1-9][0-9]{0,8}", number):
        raise ValueError("invalid pull request")
    result = subprocess.run(
        ["gh", "api", f"repos/{REPO}/pulls/{number}",
         "--jq", "{number,state,head:{sha:.head.sha,repo:{full_name:.head.repo.full_name}},"
                 "base:{ref:.base.ref,sha:.base.sha,repo:{full_name:.base.repo.full_name}}}"],
        env={"PATH": os.environ["PATH"], "HOME": os.environ["HOME"],
             "GH_TOKEN": os.environ["GH_TOKEN"]},
        check=True, capture_output=True, timeout=20,
    )
    return json.loads(result.stdout)


def measure() -> str:
    env = os.environ
    if (env["GITHUB_REPOSITORY"] != REPO or env["GITHUB_EVENT_NAME"] != "workflow_dispatch"
            or env["GITHUB_REF"] != "refs/heads/main" or env["GITHUB_REF_PROTECTED"] != "true"
            or env["GITHUB_WORKFLOW_REF"] != REPO + "/.github/workflows/oac-private-observation.yml@refs/heads/main"):
        raise ValueError("protected workflow required")
    number, head, base = env["PULL_NUMBER"], env["PR_HEAD"], env["GITHUB_SHA"]
    identity(number, head, base, pull_request(number))
    hub.assert_checkout(base, git=hub._git)
    token = env["OAC_V1_READ_TOKEN"].strip()
    if not token:
        raise ValueError("reader unavailable")
    # Use a dedicated repository-scoped reader. Never try a publisher credential.
    with tempfile.TemporaryDirectory(prefix="private-oac-") as tmp:
        clients = hub.hub_clients(token, Path(tmp))
        if clients["version"] != hub.REVIEWED_HUB_CLIENT:
            raise ValueError("unreviewed client")
        observe(clients["api"], clients["read_file"])
    identity(number, head, base, pull_request(number))
    return digest([SCOPE, REPO, number, head, base, OBSERVED_DIGEST, int(time.time()) // 300])


if __name__ == "__main__":
    try:
        result = measure()
    except Exception:
        raise SystemExit("Private observation refused. No evidence signed.") from None
    print("subject=" + result)
