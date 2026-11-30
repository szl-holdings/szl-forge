"""Refresh the two curated UI assets in the existing Docker-backed Forge Space."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SPACE = "SZLHOLDINGS/szl-forge-lab"
ORIGIN = "https://szlholdings-szl-forge-lab.hf.space"
SUBTREE = "spaces/szl-forge-lab"
PATHS = ("index.html", "model_portfolio.json")
WRAPPERS = {"Dockerfile": "90387ca53721e5fc757bd4588ac4a1ef10e43360",
            "default.conf": "d873d1a61240e3964e81e610cecc24ad508e6c17"}
ARCHIVE = "foundation/data/release.zip"
ARCHIVE_SHA = "869e318dd5f328205dd181ee836ef267bd2ae278f6430a9e8ddc661fbc689d03"
SHA = re.compile(r"[0-9a-f]{40}")
SMOKE = {"/": "index.html", "/index.html": "index.html", "/model_portfolio.json": "model_portfolio.json",
         "/foundation/index.html": "foundation/index.html", "/foundation/data/catalog.json": "foundation/data/catalog.json"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def tree(api, revision):
    from huggingface_hub.hf_api import RepoFile
    entries = api.list_repo_tree(SPACE, repo_type="space", revision=revision, recursive=True)
    return {x.path: (x.blob_id, x.lfs.sha256 if x.lfs else None) for x in entries if isinstance(x, RepoFile)}


def change_plan(sdk, files, assets):
    if sdk != "docker" or any(files.get(name) != (oid, None) for name, oid in WRAPPERS.items()):
        raise ValueError("Forge Docker runtime wrapper changed")
    if ARCHIVE not in files or files[ARCHIVE][1] != ARCHIVE_SHA:
        raise ValueError("Frozen release digest differs")
    if set(assets) != set(PATHS) or any(p not in files or files[p][1] is not None for p in PATHS):
        raise ValueError("Expected two existing regular console assets")
    return {p: data for p, data in assets.items() if files[p][0] != blob(data)}


def verify_tree(before, after, changes):
    expected = dict(before)
    expected.update({path: (blob(data), None) for path, data in changes.items()})
    if expected != after:
        raise ValueError("Hub tree differs from exact two-asset projection")


def main():
    from huggingface_hub import CommitOperationAdd, HfApi
    import requests
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, choices=[SPACE])
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    rev = args.source_revision
    if not SHA.fullmatch(rev) or git("rev-parse", "HEAD").decode().strip() != rev:
        raise ValueError("Source revision must match checkout")
    assets = {p: git("show", f"{rev}:{SUBTREE}/{p}") for p in PATHS}
    if assets["model_portfolio.json"] != git("show", rev + ":portfolio/model_portfolio.json"):
        raise ValueError("Portfolio differs from canonical catalog")
    expected = {url: git("show", f"{rev}:{SUBTREE}/{p}") for url, p in SMOKE.items()}
    api = HfApi()
    info = api.space_info(SPACE)
    if info.id != SPACE or info.private is not False or not SHA.fullmatch(info.sha):
        raise ValueError("Cannot bind an existing public Space revision")
    before = tree(api, info.sha)
    changes = change_plan(info.sdk, before, assets)
    for url, path in SMOKE.items():
        if path not in PATHS and before.get(path) != (blob(expected[url]), None):
            raise ValueError("Retained smoke target differs from source: " + path)
    out = {"source": rev, "space": SPACE, "parent": info.sha, "files_before": len(before),
           "changed": sorted(changes), "publish_requested": args.publish}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    def record():
        args.report.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    record()
    if not args.publish:
        return
    target = info.sha
    if changes:
        target = api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=info.sha,
                                   operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=data)
                                               for p, data in changes.items()],
                                   commit_message="Refresh curated Forge console from " + rev).oid
    out["target"] = target
    record()
    verify_tree(before, tree(api, target), changes)
    out["unchanged_files"] = len(before) - len(changes)
    record()
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        current = api.space_info(SPACE, timeout=30)
        if current.sha != target:
            raise ValueError("Hub head moved before serving verification")
        runtime = current.runtime
        out["stage"] = str(runtime.stage) if runtime else None
        if runtime and str(runtime.stage) == "RUNNING":
            results = {}
            for url, data in expected.items():
                try:
                    response = requests.get(ORIGIN + url, headers={"Cache-Control": "no-cache"},
                                            params={"rev": target}, timeout=15, allow_redirects=False)
                    results[url] = {"status": response.status_code, "match": response.status_code == 200
                                    and response.content == data, "sha256": hashlib.sha256(response.content).hexdigest()}
                except requests.RequestException as e:
                    results[url] = {"match": False, "error": type(e).__name__}
            out["http"] = results
            if all(value["match"] for value in results.values()):
                if api.space_info(SPACE, timeout=30).sha != target:
                    raise ValueError("Hub head changed during serving verification")
                record()
                return
        record()
        time.sleep(12)
    raise RuntimeError("Live bytes or runtime failed to converge within 20 minutes")


if __name__ == "__main__":
    main()
