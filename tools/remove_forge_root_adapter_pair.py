#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Remove the unqualified w33d-r16 root adapter pair from the public Forge model.

Fail-closed custody tool for ``SZLHOLDINGS/SZL-Forge-1.5B-ReceiptAgent``.
The 2026-11-26 w33d-r16 experimental run (documented by the repository's own
``model_receipt.json``: 200 steps, loss 13.9 -> 13.2, never converged)
deposited ``adapter_config.json`` and ``adapter_model.safetensors`` at the
repository root. The root pair shadows PEFT root loading and is not part of
the CPU-qualified fa73dc1b candidate, whose adapter pair lives under
``adapter/``.

The tool verifies the exact pinned parent revision, confirms that both root
files and the qualified ``adapter/`` pair are present, deletes only the two
root files in one compare-and-swap commit, then reads back the resulting
revision and file set. It persists no credentials and writes a secret-free
receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

REPO_ID = "SZLHOLDINGS/SZL-Forge-1.5B-ReceiptAgent"
RECEIPT_SCHEMA = "szl.forge-root-adapter-custody/v1"
ROOT_PAIR = ("adapter_config.json", "adapter_model.safetensors")
QUALIFIED_PAIR = ("adapter/adapter_config.json", "adapter/adapter_model.safetensors")
QUALIFIED_ADAPTER_BYTES = 147_770_496
HEX40 = re.compile(r"^[0-9a-f]{40}$")
COMMIT_MESSAGE = (
    "estate custody 2026-11-29: remove the unqualified w33d-r16 root adapter "
    "pair (experimental run documented by model_receipt.json; the root pair "
    "shadowed PEFT root loading while the qualified adapter remains adapter/)"
)


def _write_receipt(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _base_receipt(expected_parent: str, observed_parent: str, sizes: dict) -> dict:
    return {
        "schema": RECEIPT_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository": REPO_ID,
        "expected_parent_revision": expected_parent,
        "observed_parent_revision": observed_parent,
        "root_pair_present": sorted(name for name in ROOT_PAIR if name in sizes),
        "qualified_pair_present": sorted(name for name in QUALIFIED_PAIR if name in sizes),
        "qualified_adapter_bytes": sizes.get("adapter/adapter_model.safetensors"),
        "removed_paths": [],
        "resulting_revision": None,
        "commit_url": None,
        "token_persisted": False,
        "token_logged": False,
    }


def _fail(path: Path, receipt: dict, state: str, message: str) -> int:
    receipt["state"] = state
    receipt["error"] = message
    _write_receipt(path, receipt)
    print(f"::error::{message}")
    return 1


def _file_sizes(api, repo_id: str) -> tuple[str, dict]:
    info = api.model_info(repo_id, files_metadata=True)
    sizes = {
        sibling.rfilename: sibling.size
        for sibling in (info.siblings or [])
    }
    head = str(info.sha or "")
    if not HEX40.fullmatch(head):
        raise ValueError("Hub model API did not return a lowercase 40-hex revision")
    return head, sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-parent-commit",
        required=True,
        help="Pinned public Hub revision this custody action was reviewed against",
    )
    parser.add_argument(
        "--receipt-file",
        required=True,
        type=Path,
        help="Where to write the secret-free custody receipt",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the pinned state without deleting anything",
    )
    args = parser.parse_args(argv)

    if not HEX40.fullmatch(args.expected_parent_commit):
        print("::error::--expected-parent-commit must be a lowercase 40-hex revision")
        return 2

    from huggingface_hub import HfApi

    token = str(os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        print("::error::HF_TOKEN is not set; run the credential acquisition step first")
        return 2
    api = HfApi(token=token)

    try:
        head, sizes = _file_sizes(api, REPO_ID)
    except Exception as error:  # no repository access at all
        return _fail(
            args.receipt_file,
            {
                "schema": RECEIPT_SCHEMA,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "repository": REPO_ID,
                "expected_parent_revision": args.expected_parent_commit,
                "observed_parent_revision": None,
            },
            "HUB_UNREACHABLE",
            f"could not observe the target repository: {type(error).__name__}",
        )

    receipt = _base_receipt(args.expected_parent_commit, head, sizes)
    root_present = receipt["root_pair_present"]
    qualified_present = receipt["qualified_pair_present"]

    if head != args.expected_parent_commit:
        if len(root_present) == 0 and len(qualified_present) == 2:
            receipt["state"] = "ALREADY_CLEAN"
            _write_receipt(args.receipt_file, receipt)
            print("Root adapter pair already absent; qualified adapter pair intact.")
            return 0
        return _fail(
            args.receipt_file,
            receipt,
            "PARENT_DRIFT",
            f"live revision {head} does not match the pinned parent "
            f"{args.expected_parent_commit}; a new reviewed candidate is required",
        )

    if len(root_present) != 2:
        return _fail(
            args.receipt_file,
            receipt,
            "ROOT_PAIR_NOT_INTACT",
            "the pinned revision does not contain both root adapter files",
        )
    if len(qualified_present) != 2:
        return _fail(
            args.receipt_file,
            receipt,
            "QUALIFIED_PAIR_MISSING",
            "the qualified adapter/ pair is not intact at the pinned revision",
        )
    if receipt["qualified_adapter_bytes"] != QUALIFIED_ADAPTER_BYTES:
        return _fail(
            args.receipt_file,
            receipt,
            "QUALIFIED_BYTES_MISMATCH",
            "adapter/adapter_model.safetensors does not carry the qualified "
            f"byte count (expected {QUALIFIED_ADAPTER_BYTES})",
        )

    if args.dry_run:
        receipt["state"] = "DRY_RUN_OK"
        _write_receipt(args.receipt_file, receipt)
        print("Pinned parent, root pair, and qualified adapter verified; no deletion performed.")
        return 0

    from huggingface_hub import CommitOperationDelete

    operations = [CommitOperationDelete(path_in_repo=name) for name in ROOT_PAIR]
    commit = api.create_commit(
        repo_id=REPO_ID,
        operations=operations,
        commit_message=COMMIT_MESSAGE,
        repo_type="model",
        revision="main",
        parent_commit=head,
    )
    receipt["removed_paths"] = sorted(ROOT_PAIR)
    receipt["resulting_revision"] = str(commit.oid)

    after_head, after_sizes = _file_sizes(api, REPO_ID)
    receipt["readback_revision"] = after_head
    if after_head != str(commit.oid):
        return _fail(
            args.receipt_file,
            receipt,
            "READBACK_DRIFT",
            f"readback revision {after_head} does not match the custody commit",
        )
    if any(name in after_sizes for name in ROOT_PAIR):
        return _fail(
            args.receipt_file,
            receipt,
            "ROOT_PAIR_SURVIVED",
            "a root adapter file is still present after the custody commit",
        )
    if any(name not in after_sizes for name in QUALIFIED_PAIR):
        return _fail(
            args.receipt_file,
            receipt,
            "QUALIFIED_PAIR_HARMED",
            "the qualified adapter/ pair lost a file in the custody commit",
        )
    if after_sizes.get("adapter/adapter_model.safetensors") != QUALIFIED_ADAPTER_BYTES:
        return _fail(
            args.receipt_file,
            receipt,
            "QUALIFIED_BYTES_CHANGED",
            "the qualified adapter byte count changed in the custody commit",
        )

    receipt["state"] = "REMOVED"
    receipt["commit_url"] = f"https://huggingface.co/{REPO_ID}/commit/{commit.oid}"
    _write_receipt(args.receipt_file, receipt)
    print(f"Root adapter pair removed; public Hub revision is now {commit.oid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
