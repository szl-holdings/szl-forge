#!/usr/bin/env python3
"""Apply the reviewed private-by-default HF visibility bulk action.

This tool is intentionally phase-separated. The preflight consumes the
authenticated estate manifest produced by the repository collector. The apply
phase performs one serial writer-lane mutation per exact asset. The verify
phase consumes a fresh authenticated collection and writes the final receipt.
No token bytes are persisted or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status

ACTION_SCHEMA = "szl.forge.hf-visibility-bulk/v1"
ROLLBACK_SCHEMA = "szl.forge.hf-visibility-rollback/v1"
RECEIPT_SCHEMA = "szl.forge.hf-visibility-receipt/v1"
KEY_PATTERN = re.compile(r"(model|dataset|space|kernel)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
TARGET_COUNT = 386


class VisibilityError(RuntimeError):
    """A fail-closed visibility contract error."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VisibilityError(f"unreadable JSON: {path}") from exc


def write_json_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as exc:
        raise VisibilityError(f"receipt already exists: {path}") from exc


def load_bundle(action_path: Path, rollback_path: Path, expected_policy: str) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    action = read_json(action_path)
    rollback = read_json(rollback_path)
    if not isinstance(action, dict) or action.get("schema") != ACTION_SCHEMA:
        raise VisibilityError("action manifest schema mismatch")
    if not isinstance(rollback, dict) or rollback.get("schema") != ROLLBACK_SCHEMA:
        raise VisibilityError("rollback manifest schema mismatch")
    if action.get("policy_commit") != expected_policy or rollback.get("policy_commit") != expected_policy:
        raise VisibilityError("policy commit mismatch")
    assets = action.get("assets")
    rollback_assets = rollback.get("assets")
    if not isinstance(assets, list) or not isinstance(rollback_assets, list):
        raise VisibilityError("asset lists are required")
    if assets != rollback_assets or len(assets) != TARGET_COUNT:
        raise VisibilityError("action and rollback lists must match the exact 386-asset list")
    if assets != sorted(assets) or len(set(assets)) != len(assets):
        raise VisibilityError("asset list must be sorted and unique")
    for asset in assets:
        if not isinstance(asset, str) or not KEY_PATTERN.fullmatch(asset):
            raise VisibilityError(f"invalid typed asset: {asset!r}")
    if rollback.get("restore_visibility") != "public":
        raise VisibilityError("rollback must restore public visibility")
    return action, rollback, assets


def token_or_fail(env_name: str) -> str:
    token = str(os.environ.get(env_name) or "").strip()
    if not token or any(char.isspace() for char in token):
        raise VisibilityError(f"{env_name} is unavailable")
    return token


def token_id(token: str) -> dict[str, str]:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return {"token_id": f"sha256:{digest}", "token_id_kind": "secret_hash"}


def rows_by_asset(manifest: dict[str, Any], assets: list[str], *, expected_private: bool | None) -> list[dict[str, Any]]:
    if manifest.get("collection_scope") != "TOKEN_VISIBLE":
        raise VisibilityError("estate manifest is not TOKEN_VISIBLE")
    if manifest.get("inventory_state") != "COMPLETE_OBSERVED_SCOPE":
        raise VisibilityError("estate manifest is incomplete")
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise VisibilityError("estate manifest rows are missing")
    observed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise VisibilityError("estate manifest contains a malformed row")
        kind, asset, private = row.get("type"), row.get("asset"), row.get("private")
        if kind not in {"model", "dataset", "space", "kernel"} or not isinstance(asset, str):
            raise VisibilityError("estate manifest row identity is malformed")
        if not isinstance(private, bool):
            raise VisibilityError(f"visibility is unavailable for {kind}/{asset}")
        key = f"{kind}/{asset}"
        if key in observed:
            raise VisibilityError(f"duplicate estate row: {key}")
        observed[key] = row
    if len(observed) == 0:
        raise VisibilityError("estate manifest is empty")
    missing = [asset for asset in assets if asset not in observed]
    if missing:
        raise VisibilityError(f"target asset missing from live manifest: {missing[0]}")
    if expected_private is not None:
        wrong = [asset for asset in assets if observed[asset]["private"] is not expected_private]
        if wrong:
            state = "private" if expected_private else "public"
            raise VisibilityError(f"target is not {state} in the live manifest: {wrong[0]}")
    return [observed[asset] for asset in assets]


def repo_parts(asset: str) -> tuple[str, str, str]:
    kind, namespace, name = asset.split("/", 2)
    return kind, f"{namespace}/{name}", ("model" if kind == "kernel" else kind)


def api_info(api: HfApi, kind: str, repo_id: str, repo_type: str) -> Any:
    # Kernel rows are collected from /api/kernels but their settings endpoint is
    # the model-style repository settings endpoint for the same Hub identity.
    if repo_type == "dataset":
        return api.dataset_info(repo_id)
    if repo_type == "space":
        return api.space_info(repo_id)
    return api.model_info(repo_id)


def preflight(args: argparse.Namespace) -> int:
    action, rollback, assets = load_bundle(Path(args.action), Path(args.rollback), args.policy_commit)
    token = token_or_fail(args.token_env)
    manifest = read_json(Path(args.manifest))
    before = rows_by_asset(manifest, assets, expected_private=None if args.allow_already_private else False)
    api = HfApi(token=token)
    identity = api.whoami() or {}
    actor = str(identity.get("name") or "").strip()
    if not actor:
        raise VisibilityError("Hub identity is unavailable")
    result = {
        "schema": RECEIPT_SCHEMA,
        "phase": "PREFLIGHT",
        "status": "PASS",
        "checked_at": now(),
        "actor": actor,
        **token_id(token),
        "policy_commit": args.policy_commit,
        "action_manifest": action,
        "rollback_manifest": rollback,
        "collection_scope": manifest["collection_scope"],
        "inventory_state": manifest["inventory_state"],
        "target_count": len(assets),
        "allow_already_private": bool(args.allow_already_private),
        "before": [
            {"asset": f"{row['type']}/{row['asset']}", "type": row["type"], "private": row["private"], "hub_revision": row.get("hub_revision")}
            for row in before
        ],
    }
    write_json_once(Path(args.receipt), result)
    print(json.dumps({"phase": "PREFLIGHT", "status": "PASS", "targets": len(assets)}))
    return 0


def set_visibility_private(api: HfApi, token: str, kind: str, repo_id: str, repo_type: str) -> None:
    if kind == "kernel":
        response = get_session().put(
            url=f"{api.endpoint}/api/kernels/{repo_id}/settings",
            headers=build_hf_headers(token=token),
            json={"visibility": "private"},
        )
        hf_raise_for_status(response)
        return
    api.update_repo_settings(repo_id=repo_id, private=True, token=token, repo_type=repo_type)

def apply(args: argparse.Namespace) -> int:
    action, rollback, assets = load_bundle(Path(args.action), Path(args.rollback), args.policy_commit)
    token = token_or_fail(args.token_env)
    pre = read_json(Path(args.preflight))
    if not isinstance(pre, dict) or pre.get("schema") != RECEIPT_SCHEMA or pre.get("phase") != "PREFLIGHT" or pre.get("status") != "PASS":
        raise VisibilityError("a passing preflight receipt is required")
    before_rows = pre.get("before", [])
    if [row.get("asset") for row in before_rows] != assets:
        raise VisibilityError("preflight receipt does not bind the exact action list")
    before_by_asset = {row["asset"]: row for row in before_rows}
    api = HfApi(token=token)
    applied: list[str] = []
    already_private: list[str] = []
    try:
        for asset in assets:
            if before_by_asset[asset].get("private") is True:
                already_private.append(asset)
                continue
            if before_by_asset[asset].get("private") is not False:
                raise VisibilityError(f"preflight visibility is unavailable for {asset}")
            kind, repo_id, repo_type = repo_parts(asset)
            set_visibility_private(api, token, kind, repo_id, repo_type)
            applied.append(asset)
    except Exception as exc:
        failure = {
            "schema": RECEIPT_SCHEMA,
            "phase": "APPLY",
            "status": "FAIL",
            "checked_at": now(),
            "policy_commit": args.policy_commit,
            "action_manifest": action,
            "rollback_manifest": rollback,
            "applied": applied,
            "already_private": already_private,
            "failure_type": type(exc).__name__,
            "failure_sha256": hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
            **token_id(token),
        }
        write_json_once(Path(args.receipt), failure)
        raise VisibilityError(f"Hub visibility write failed after {len(applied)} assets") from exc
    result = {
        "schema": RECEIPT_SCHEMA,
        "phase": "APPLY",
        "status": "PASS",
        "checked_at": now(),
        "policy_commit": args.policy_commit,
        "action_manifest": action,
        "rollback_manifest": rollback,
        "applied": applied,
        "already_private": already_private,
        "target_count": len(assets),
        "written_count": len(applied),
        **token_id(token),
    }
    write_json_once(Path(args.receipt), result)
    print(json.dumps({"phase": "APPLY", "status": "PASS", "targets": len(applied)}))
    return 0


def verify(args: argparse.Namespace) -> int:
    action, rollback, assets = load_bundle(Path(args.action), Path(args.rollback), args.policy_commit)
    token = token_or_fail(args.token_env)
    pre = read_json(Path(args.preflight))
    applied = read_json(Path(args.applied))
    if pre.get("status") != "PASS" or applied.get("status") != "PASS":
        raise VisibilityError("preflight and apply receipts must both pass")
    manifest = read_json(Path(args.manifest))
    after = rows_by_asset(manifest, assets, expected_private=True)
    api = HfApi(token=token)
    identity = api.whoami() or {}
    actor = str(identity.get("name") or "").strip()
    if not actor:
        raise VisibilityError("Hub identity is unavailable")
    result = {
        "schema": RECEIPT_SCHEMA,
        "phase": "VERIFY",
        "status": "PASS",
        "checked_at": now(),
        "actor": actor,
        **token_id(token),
        "policy_commit": args.policy_commit,
        "action_manifest": action,
        "rollback_manifest": rollback,
        "collection_scope": manifest["collection_scope"],
        "inventory_state": manifest["inventory_state"],
        "target_count": len(assets),
        "before": pre["before"],
        "after": [
            {"asset": f"{row['type']}/{row['asset']}", "type": row["type"], "private": row["private"], "hub_revision": row.get("hub_revision")}
            for row in after
        ],
    }
    write_json_once(Path(args.receipt), result)
    print(json.dumps({"phase": "VERIFY", "status": "PASS", "targets": len(assets)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "apply", "verify"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--action", required=True)
    parser.add_argument("--rollback", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--preflight")
    parser.add_argument("--applied")
    parser.add_argument("--policy-commit", required=True)
    parser.add_argument("--token-env", default="HF_ORG_TOKEN")
    parser.add_argument("--allow-already-private", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.phase == "preflight":
            return preflight(args)
        if args.phase == "apply":
            if not args.preflight:
                raise VisibilityError("--preflight is required for apply")
            return apply(args)
        if not args.preflight or not args.applied:
            raise VisibilityError("--preflight and --applied are required for verify")
        return verify(args)
    except VisibilityError as exc:
        print(f"::error::{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
