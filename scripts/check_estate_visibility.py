#!/usr/bin/env python3
"""Fail-closed private-by-default check for the Hugging Face artifact estate.

`scripts/check_estate_drift.py` compares an *anonymous* collection against the
committed baseline and decides loss and movement. An anonymous collection cannot
see private assets, so it can never decide visibility. This reads an
authenticated collection and enforces the declared visibility policy: an asset
is private unless the policy names the public contract it serves.

A pass means only that every observed public asset is declared. It is not
qualification, promotion, source/artifact equivalence or production readiness.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys

POLICY_SCHEMA = "szl.estate-visibility-policy/v1"
RECEIPT_SCHEMA = "szl.estate-visibility-receipt/v1"
TYPES = {"model", "dataset", "space", "kernel"}
KEY_PATTERN = re.compile(
    r"(?:model|dataset|space|kernel)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z"
)
ASSET_LIMIT = 100


def load_json(path, label):
    try:
        data = Path(path).read_bytes()
        return json.loads(data.decode("utf-8")), hashlib.sha256(data).hexdigest()
    except OSError as error:
        raise SystemExit(f"{label}: UNREADABLE ({type(error).__name__})")
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise SystemExit(f"{label}: NOT_JSON")


def _deadline(value):
    if not isinstance(value, str):
        raise SystemExit("policy: REVIEW_DEADLINE_MUST_BE_ISO_8601")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SystemExit("policy: REVIEW_DEADLINE_MUST_BE_ISO_8601")
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def load_policy(policy):
    """Return the declared public surface; nothing here defaults to public."""
    if not isinstance(policy, dict) or policy.get("schema") != POLICY_SCHEMA:
        raise SystemExit("policy: UNRECOGNIZED_SCHEMA")
    declared = policy.get("public_allowlist")
    if not isinstance(declared, list):
        raise SystemExit("policy: PUBLIC_ALLOWLIST_REQUIRED")
    allow = set()
    for entry in declared:
        if not isinstance(entry, dict):
            raise SystemExit("policy: ALLOWLIST_ENTRIES_MUST_DECLARE_A_CONTRACT")
        key, contract = entry.get("asset"), entry.get("contract")
        if not isinstance(key, str) or not KEY_PATTERN.match(key):
            raise SystemExit("policy: ALLOWLIST_ENTRIES_MUST_BE_TYPED_ASSET_KEYS")
        if not isinstance(contract, str) or len(contract.strip()) < 12:
            raise SystemExit("policy: ALLOWLIST_ENTRY_NEEDS_A_NAMED_CONTRACT")
        if key in allow:
            raise SystemExit("policy: DUPLICATE_ALLOWLIST_ENTRY")
        allow.add(key)
    pending = policy.get("public_pending_review", [])
    if not isinstance(pending, list):
        raise SystemExit("policy: PENDING_REVIEW_MUST_BE_A_LIST")
    deadlines = {}
    for entry in pending:
        if not isinstance(entry, dict) or not set(entry) >= {"asset", "review_by"}:
            raise SystemExit("policy: MALFORMED_PENDING_REVIEW_ENTRY")
        asset = entry["asset"]
        if not isinstance(asset, str) or not KEY_PATTERN.match(asset):
            raise SystemExit("policy: PENDING_REVIEW_ENTRY_NEEDS_TYPED_ASSET_KEY")
        owner = entry.get("owner")
        if not isinstance(owner, str) or not owner.strip():
            raise SystemExit("policy: PENDING_REVIEW_ENTRY_NEEDS_OWNER")
        if asset in deadlines:
            raise SystemExit("policy: DUPLICATE_PENDING_REVIEW_ENTRY")
        if asset in allow:
            raise SystemExit("policy: ASSET_BOTH_ALLOWLISTED_AND_PENDING")
        deadlines[asset] = _deadline(entry["review_by"])
    return allow, deadlines


def observe(manifest):
    """Read visibility from an authenticated collection; unknown is fatal."""
    if not isinstance(manifest, dict):
        raise SystemExit("manifest: NOT_AN_OBJECT")
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise SystemExit("manifest: ROW_LIST_REQUIRED")
    observed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise SystemExit("manifest: MALFORMED_ROW")
        kind, asset, private = row.get("type"), row.get("asset"), row.get("private")
        if (
            not isinstance(kind, str)
            or kind not in TYPES
            or not isinstance(asset, str)
            or not re.fullmatch(r"SZLHOLDINGS/[A-Za-z0-9_.-]+", asset)
        ):
            raise SystemExit("manifest: MALFORMED_ROW_IDENTITY")
        if not isinstance(private, bool):
            raise SystemExit("manifest: UNKNOWN_VISIBILITY")
        key = f"{kind}/{asset}"
        if key in observed:
            raise SystemExit("manifest: DUPLICATE_ASSET_IDENTITY")
        observed[key] = private
    return observed, manifest.get("inventory_state"), manifest.get("collection_scope")


def complete_inventory(manifest):
    """Cross-check the producer's v2 coverage against the actual typed rows."""
    rows = manifest["rows"]  # observe() already checked identities and visibility
    counts = manifest.get("counts")
    coverage = manifest.get("collection")
    if (
        manifest.get("schema") != "szl.estate-alignment-manifest/v2"
        or manifest.get("artifact_estate") != "huggingface.co/SZLHOLDINGS"
        or manifest.get("inventory_state") != "COMPLETE_OBSERVED_SCOPE"
        or not rows
        or not isinstance(counts, dict)
        or not isinstance(coverage, dict)
        or set(coverage) != TYPES
    ):
        return False

    def exact(value, expected):
        return type(value) is int and value == expected

    by_type = counts.get("by_type")
    if (
        not isinstance(by_type, dict)
        or set(by_type) != TYPES
        or not exact(counts.get("total"), len(rows))
        or not exact(counts.get("metadata_unavailable"), 0)
        or not exact(counts.get("revision_unavailable"), 0)
    ):
        return False
    for kind in TYPES:
        section = coverage[kind]
        size = sum(row["type"] == kind for row in rows)
        if (
            not isinstance(section, dict)
            or section.get("state") != "COMPLETE"
            or type(section.get("pages")) is not int
            or section["pages"] < 1
            or not exact(section.get("observed_rows"), size)
            or not exact(by_type[kind], size)
            or (kind == "kernel" and not exact(section.get("detail_failures"), 0))
        ):
            return False
    return all(
        row.get("metadata_state") == "AVAILABLE"
        and row.get("unavailable_fields") == []
        and row.get("revision_state") == "PINNED"
        and isinstance(row.get("hub_revision"), str)
        and re.fullmatch(r"[0-9a-fA-F]{40}", row["hub_revision"])
        for row in rows
    )


def check(observed, allow, deadlines, now):
    """Every public asset needs a declared contract or a live review deadline."""
    undeclared, expired, allowlisted_but_private = [], [], []
    public = [asset for asset, private in observed.items() if not private]
    for asset in sorted(public):
        deadline = deadlines.get(asset)
        if asset in allow:
            continue
        if deadline is not None and deadline >= now:
            continue
        reason = (
            "review deadline passed"
            if deadline is not None
            else "no declared public contract"
        )
        (expired if deadline is not None else undeclared).append(f"{asset} ({reason})")
    for asset in sorted(allow):
        if observed.get(asset) is True:
            allowlisted_but_private.append(asset)
    return {
        "undeclared_public": undeclared,
        "expired_public_review": expired,
        "allowlisted_but_private": allowlisted_but_private,
        "public": sorted(public),
    }


def private_batch_counts(action, rollback, pending, observed):
    """Check the Dec 20 remediation separately from public contract deadlines."""
    expected = "b1baf976f40f0fda7232a782b0bf5f926e787ae8"
    if (
        not isinstance(action, dict)
        or not isinstance(rollback, dict)
        or action.get("schema") != "szl.forge.hf-visibility-bulk/v1"
        or rollback.get("schema") != "szl.forge.hf-visibility-rollback/v1"
        or action.get("action") != "PRIVATE_UNDECLARED_PUBLIC"
        or rollback.get("restore_visibility") != "public"
        or action.get("policy_commit") != expected
        or rollback.get("policy_commit") != expected
        or action.get("policy_path") != "publishing/estate-visibility-policy.json"
        or rollback.get("policy_path") != action["policy_path"]
    ):
        raise SystemExit("batch: WRONG_DOCUMENT_OR_POLICY")
    targets = action.get("assets")
    if (
        not isinstance(targets, list)
        or len(targets) != 386
        or targets != rollback.get("assets")
        or not all(isinstance(key, str) and key in pending for key in targets)
        or targets != sorted(set(targets))
    ):
        raise SystemExit("batch: REVIEWED_TARGETS_MISMATCH")
    missing = set(targets) - observed.keys()
    public = {key for key in targets if observed.get(key) is False}
    counts = {
        "batch_targets": len(targets),
        "batch_private": sum(observed.get(key) is True for key in targets),
        "batch_public": len(public),
        "batch_unobserved": len(missing),
    }
    for kind in sorted(TYPES):
        prefix = kind + "/"
        counts[f"batch_unobserved_{kind}"] = sum(key.startswith(prefix) for key in missing)
        counts[f"batch_public_{kind}"] = sum(key.startswith(prefix) for key in public)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--policy", default="publishing/estate-visibility-policy.json")
    ap.add_argument(
        "--output", required=True, help="new visibility receipt; never overwritten"
    )
    ap.add_argument(
        "--counts-only", action="store_true", help="omit asset identities from CI receipts"
    )
    ap.add_argument(
        "--verify-private-batch",
        action="store_true",
        help="also require explicit private observations for the reviewed December batch",
    )
    args = ap.parse_args(argv)

    receipt = Path(args.output)
    if receipt.exists():
        ap.error("output already exists; choose a new receipt")

    policy, policy_digest = load_json(args.policy, "policy")
    allow, deadlines = load_policy(policy)
    manifest, manifest_digest = load_json(args.manifest, "manifest")
    observed, inventory_state, scope = observe(manifest)
    result = check(observed, allow, deadlines, dt.datetime.now(dt.timezone.utc))

    violations = len(result["undeclared_public"]) + len(result["expired_public_review"])
    incomplete = not complete_inventory(manifest)
    anonymous = scope != "TOKEN_VISIBLE"
    state = "HOLD" if (violations or incomplete or anonymous) else "PASS"
    document = {
        "schema": RECEIPT_SCHEMA,
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "state": state,
        "collection_scope": scope,
        "inventory_state": inventory_state,
        "complete_inventory": not incomplete,
        "counts_only": args.counts_only,
        "policy_sha256": policy_digest,
        "manifest_sha256": manifest_digest,
        "counts": {
            "observed": len(observed),
            "public": len(result["public"]),
            "private": len(observed) - len(result["public"]),
            "allowlisted": len(allow),
            "pending_review": len(deadlines),
            "pending_public": sum(observed.get(key) is False for key in deadlines),
            "pending_private": sum(observed.get(key) is True for key in deadlines),
            "pending_unobserved": len(deadlines.keys() - observed.keys()),
            "allowlisted_unobserved": len(allow - observed.keys()),
            "undeclared_public": len(result["undeclared_public"]),
            "expired_public_review": len(result["expired_public_review"]),
            "allowlisted_but_private": len(result["allowlisted_but_private"]),
        },
        "undeclared_public": result["undeclared_public"][:ASSET_LIMIT],
        "undeclared_public_truncated": len(result["undeclared_public"]) > ASSET_LIMIT,
        "expired_public_review": result["expired_public_review"][:ASSET_LIMIT],
        "allowlisted_but_private": result["allowlisted_but_private"][:ASSET_LIMIT],
        "policy": {
            "default": "private unless the policy names the public contract it serves",
            "anonymous_collection": "cannot see private assets and is never a pass",
            "review": "a passed review_by deadline is a violation, so exposure cannot be renewed by inaction",
            "authority": "GitHub source and protected CI remain authoritative; visibility is not promotion",
        },
    }
    for kind in sorted(TYPES):
        document["counts"][f"undeclared_public_{kind}"] = sum(
            key.startswith(kind + "/") for key in result["undeclared_public"]
        )
    batch_hold = False
    if args.verify_private_batch:
        root = Path(__file__).resolve().parents[1] / "publishing"
        action, action_digest = load_json(
            root / "hf-visibility-private-bulk-20261220.json", "action"
        )
        rollback, rollback_digest = load_json(
            root / "hf-visibility-private-rollback-20261220.json", "rollback"
        )
        counts = private_batch_counts(action, rollback, deadlines, observed)
        document["counts"].update(counts)
        # The detailed owner report stays off CI and is not a writer input.
        if not (args.counts_only or anonymous or incomplete):
            document["batch_unobserved_assets"] = sorted(
                set(action["assets"]) - observed.keys()
            )
            document["batch_public_assets"] = [
                key for key in action["assets"] if observed.get(key) is False
            ]
        document["action_sha256"] = action_digest
        document["rollback_sha256"] = rollback_digest
        batch_hold = counts["batch_private"] != counts["batch_targets"]
        if batch_hold:
            document["state"] = "HOLD"
    if args.counts_only:
        for field in (
            "undeclared_public",
            "expired_public_review",
            "allowlisted_but_private",
            "undeclared_public_truncated",
        ):
            del document[field]
        if scope not in ("TOKEN_VISIBLE", "ANONYMOUS_PUBLIC"):
            document["collection_scope"] = "UNKNOWN"
        if inventory_state not in ("COMPLETE_OBSERVED_SCOPE", "INCOMPLETE"):
            document["inventory_state"] = "UNKNOWN"
    # Limit access before the first byte is written. Preserve exclusive creation
    # and the caller's umask. On Windows the enclosing directory must restrict ACLs.
    mode = 0o600 if not args.counts_only else 0o666
    with open(
        receipt, "x", encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, mode),
    ) as handle:
        handle.write(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps(document["counts"], indent=1))
    print(f"visibility receipt -> {receipt}")

    if anonymous:
        print(
            "::error::collection is not TOKEN_VISIBLE; private assets are invisible, so visibility is undecidable"
        )
        return 2
    if incomplete:
        print("::error::estate collection incomplete or metadata unavailable")
        return 2
    if violations:
        print(f"::error::{violations} public assets have no declared public contract")
    if batch_hold:
        print("::error::reviewed privacy targets are public or unobserved")
    return 2 if violations or batch_hold else 0


if __name__ == "__main__":
    sys.exit(main())
