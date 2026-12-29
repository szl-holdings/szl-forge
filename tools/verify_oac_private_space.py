# SPDX-License-Identifier: Apache-2.0
"""Read-only private Space verification for the protected OAC workflow."""
from __future__ import annotations

import functools
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "spaces/oac-system-health-lab"
sys.path[:0] = [str(SPACE), str(ROOT / "tools")]
import verify_live as live
from publish_space import TARGET, verify_head_and_bytes
from publish_hf_space import build_plan

REPO = "szl-holdings/szl-forge"
WORKFLOW = REPO + "/.github/workflows/oac-private-preview.yml@refs/heads/main"


def require(ok):
    if not ok:
        raise ValueError("private observation refused")


def reader(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,512}", value))
    return "Bearer " + value


class ReaderTransport(live.Transport):
    private_observation = True

    def __init__(self, token):
        super().__init__(live.DEFAULT_ORIGIN)
        self._reader = reader(token)

    def _headers(self):
        require((self.scheme, self.host, self.port) == ("https", live.PUBLIC_HOST, 443))
        return {**super()._headers(), "Authorization": self._reader}


class Hub:
    """Only the canonical Space metadata and immutable, bounded raw files."""

    def __init__(self, token, parent):
        require(re.fullmatch(r"[a-f0-9]{40}", parent))
        self._reader = reader(token)
        self._parent = parent

    def _get(self, path, limit):
        connection = http.client.HTTPSConnection("huggingface.co", timeout=live.REQUEST_SECONDS)
        deadline = time.monotonic() + live.REQUEST_SECONDS
        connection.response_class = functools.partial(live._DeadlineResponse, deadline=deadline,
                                                       byte_limit=limit)
        try:
            connection.request("GET", path, headers={"Authorization": self._reader,
                               "Connection": "close", "Cache-Control": "no-cache"})
            with connection.getresponse() as response:
                require(response.status == 200)
                raw = response.read(limit + 1)
                require(len(raw) <= limit and time.monotonic() <= deadline)
                return raw
        finally:
            connection.close()

    def info(self):
        raw = self._get("/api/spaces/" + TARGET, 256 * 1024)
        return live.strict_json(raw, limit=256 * 1024)

    def read(self, name):
        require(all(p not in ("", ".", "..") for p in name.split("/")))
        path = "/spaces/" + TARGET + "/raw/" + self._parent + "/" + quote(name, safe="/")
        return self._get(path, 2 * 1024 * 1024)


def expected_files(source):
    plan = build_plan(SPACE, TARGET, source, static=False)
    files = verify_head_and_bytes(source, plan)
    require({"app.py", "Dockerfile", "release.json", "release_v2.json",
             "artifacts/model.json", "artifacts/v2/model.json"} <= files.keys())
    return files


def confirm(info, parent, files):
    require(info["id"] == TARGET and info["host"] == live.DEFAULT_ORIGIN
            and info["sdk"] == "docker" and info["private"] is True
            and info["visibility"] == "private" and info["sha"] == parent
            and info.get("disabled") is False)
    runtime = info["runtime"]
    require(runtime["stage"] == "RUNNING" and runtime["sha"] == parent
            and runtime.get("devMode") is False and not runtime.get("volumes")
            and runtime.get("storage") is None
            and runtime["hardware"].get("current") == "cpu-basic"
            and runtime["hardware"].get("requested") == "cpu-basic")
    names = [item["rfilename"] for item in info["siblings"]]
    require(len(names) == len(set(names)) and set(names) in (set(files), set(files) | {".gitattributes"}))


def expected_checks():
    for path in ("/healthz", "/readyz", "/api/build-info", "/api/v1/identity", "/health"):
        yield path, "GET", 200
    for label, _ in live.CASES:
        yield label, "POST", 200
    yield "clinical_like_extra_field_refused_without_echo", "POST", 400
    for path in ("/api/v2/readyz", "/api/v2/identity"):
        yield path, "GET", 200
    for label, _ in live.V2_CASES:
        yield "v2_" + label, "POST", 200
    yield "v2_clinical_like_extra_field_refused_without_echo", "POST", 400


def summary(status):
    return {"schema": "szl.oac-private-preview/v1", "status": status,
            "observed_at": live.utc_now(), "receipt_minted": False,
            "visibility_change_authorized": False, "publication_authorized": False,
            "production_promotion_allowed": False, "clinical_use_authorized": False}


def check(source, parent, hub, transport):
    return observe_files(source, parent, hub, transport, expected_files(source))


def observe_files(source, parent, hub, transport, files):
    """Check immutable checkout bytes and require the actual deployed source in responses."""
    confirm(hub.info(), parent, files)
    for name, raw in sorted(files.items()):
        require(hub.read(name) == raw)
    confirm(hub.info(), parent, files)
    anonymous = live.Transport(live.DEFAULT_ORIGIN)
    for path in ("/health", "/readyz", "/api/v2/readyz", "/api/build-info"):
        require(anonymous.request("GET", path).status in (401, 403, 404))
    result = live.verify_live(origin=live.DEFAULT_ORIGIN, expected_source_sha=source,
                              space_root=SPACE, repository_root=ROOT,
                              transport=transport, verify_v2=True)
    require(result.get("complete") is True and result.get("status") == "PASS"
            and result.get("observation_scope") == "PRIVATE_SYNTHETIC_PROBE"
            and result.get("expected_application_source_sha") == source
            and result.get("synthetic_case_count") == 2
            and result.get("v2_synthetic_case_count") == 3
            and all(result.get(k) is False for k in
                    ("clinical_use_authorized", "receipt_minted", "production_promotion_allowed")))
    checks = result["checks"]
    require(all(i["status"] == "PASS" for i in checks)
            and [(i["name"], i["method"], i["http_status"]) for i in checks] == list(expected_checks()))
    confirm(hub.info(), parent, files)
    return {**summary("VERIFIED_PRIVATE_PREVIEW"), "synthetic_checks": len(checks),
            "matched_files": len(files), "anonymous_routes_denied": 4}


def measure():
    env = os.environ
    require(env.get("GITHUB_REPOSITORY") == REPO and env.get("GITHUB_REF_PROTECTED") == "true"
            and env.get("GITHUB_REF") == "refs/heads/main"
            and env.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and env.get("GITHUB_WORKFLOW_REF") == WORKFLOW)
    source, parent = env.get("GITHUB_SHA", ""), env.get("REVIEWED_SPACE_PARENT", "")
    require(re.fullmatch("[a-f0-9]{40}", source) and env.get("REVIEWED_SOURCE") == source)
    token = env.pop("OAC_SPACE_READ_TOKEN", "")
    return check(source, parent, Hub(token, parent), ReaderTransport(token))


def main():
    try:
        result = measure()
    except Exception:
        # Never print a provider error, a private inventory, headers or raw responses.
        print(json.dumps(summary("HOLD"), sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

