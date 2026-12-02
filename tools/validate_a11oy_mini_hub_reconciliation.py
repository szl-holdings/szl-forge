#!/usr/bin/env python3
"""Offline, fail-closed readback of the current A11OY-MINI Hub-card discrepancy.

Source-only. No network requests, Hugging Face writes, training, promotion or inference.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SCHEMA = "szl.a11oy-mini.hub-reconciliation/v1"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
# Frozen source readback: accepting merely well-formed strings would allow
# a changed Hub revision or LFS identity to masquerade as this observation.
PINNED_HUB_REVISION = "42a9f0c4c7e7d3aa78d768628d15330064a0587e"
PINNED_ADAPTER_SIZE = 4331744
PINNED_LFS_SHA256 = "e654424ceb114f7e4e602de644537ffcf415ca7e47183d5bd18ade53a546c315"


def validate(snapshot: dict) -> list[str]:
    """Return bounded errors; lack of errors NEVER constitutes model admission."""
    errs: list[str] = []
    if snapshot.get("schema") != SCHEMA:
        errs.append("SCHEMA_MISMATCH")
    hub = snapshot.get("hub") or {}
    artifact = snapshot.get("current_artifact") or {}
    evaluation = snapshot.get("bounded_observation") or {}
    gpu = snapshot.get("gpu_environment") or {}
    owner = snapshot.get("source_owner") or {}
    admission = snapshot.get("admission") or {}
    if hub.get("repository") != "SZLHOLDINGS/A11OY-MINI":
        errs.append("HUB_IDENTITY_MISMATCH")
    if not HEX40.fullmatch(str(hub.get("revision", ""))):
        errs.append("HUB_REVISION_UNAVAILABLE")
    if hub.get("revision") != PINNED_HUB_REVISION:
        errs.append("HUB_REVISION_PIN_MISMATCH")
    if not hub.get("root_card_says_no_weights") or not hub.get("root_card_says_no_evaluation"):
        errs.append("ROOT_CARD_OBSERVATION_CHANGED_RECHECK_REQUIRED")
    if hub.get("standard_benchmarks") != "NOT_RUN":
        errs.append("BENCHMARK_STATUS_UNSUPPORTED")
    if artifact.get("artifact_kind") != "PEFT_ADAPTER_ONLY_AT_THIS_REVISION":
        errs.append("ARTIFACT_TYPE_UNSUPPORTED")
    if artifact.get("path") != "final/adapter_model.safetensors" or artifact.get("config_path") != "final/adapter_config.json":
        errs.append("ADAPTER_PATH_UNAVAILABLE")
    if not isinstance(artifact.get("size_bytes"), int) or artifact["size_bytes"] <= 0:
        errs.append("ADAPTER_SIZE_UNAVAILABLE")
    if artifact.get("size_bytes") != PINNED_ADAPTER_SIZE:
        errs.append("ADAPTER_SIZE_PIN_MISMATCH")
    if not HEX64.fullmatch(str(artifact.get("hub_lfs_sha256", ""))):
        errs.append("ADAPTER_DIGEST_UNAVAILABLE")
    if artifact.get("hub_lfs_sha256") != PINNED_LFS_SHA256:
        errs.append("ADAPTER_DIGEST_PIN_MISMATCH")
    if artifact.get("identity_evidence") != "PINNED_HUB_LFS_SHA256_MATCHES_LOCAL_REHASH":
        errs.append("ADAPTER_HASH_CUSTODY_OVERCLAIM")
    if evaluation.get("path") != "eval/gg-v1/summary.json" or evaluation.get("kind") != "OWNER_REPORTED_HELDOUT_LOSS":
        errs.append("BOUNDED_EVAL_UNAVAILABLE")
    if evaluation.get("n_heldout") != 7 or evaluation.get("standard_benchmark_claim") != "NONE":
        errs.append("EVAL_QUALIFICATION_OVERCLAIM")
    if gpu.get("kind") != "ENVIRONMENT_METADATA_ONLY" or gpu.get("serving_benchmark") != "UNAVAILABLE":
        errs.append("GPU_PERFORMANCE_OVERCLAIM")
    if owner.get("repository") != "szl-holdings/szl-forge" or owner.get("publisher_route") != "HISTORICAL_SOURCE_REQUIRES_RECONCILIATION":
        errs.append("PUBLISHER_OWNER_NOT_ADMITTED")
    if owner.get("current_hub_writable_from_this_path") is not False:
        errs.append("UNAUTHORIZED_PUBLISHER_EFFECT")
    if owner.get("card_supersession") != "NONE_PUBLISHER_NOT_ADMITTED":
        errs.append("UNAUTHORIZED_CARD_SUPERSESSION")
    if owner.get("observation_status") != "PINNED_HUB_REVISION_OWNER_OBSERVATION_NOT_THIRD_PARTY_QUALIFICATION":
        errs.append("OBSERVATION_AUTHORITY_OVERCLAIM")
    if admission.get("state") != "HOLD" or admission.get("external_effect") != "NONE":
        errs.append("PROMOTION_EFFECT_FORBIDDEN")
    for field in ("standalone_loadable_verified", "live_gpu_inference_verified", "independently_qualified"):
        if admission.get(field) is not False:
            errs.append("UNQUALIFIED_" + field.upper())
    for field in ("portal_shipping", "portal_gpu_accelerated"):
        if admission.get(field) != "DECLARED_UNVERIFIED":
            errs.append("PORTAL_ASSERTION_NOT_ADMITTED_" + field.upper())
    return sorted(set(errs))


def summarize(snapshot: dict) -> dict:
    errors = validate(snapshot)
    return {
        "state": "UNAVAILABLE" if errors else "HOLD",
        "model": "SZLHOLDINGS/A11OY-MINI",
        "hub_revision": (snapshot.get("hub") or {}).get("revision"),
        "findings": errors or [
            "ROOT_CARD_UNDERREPORTS_NESTED_ADAPTER",
            "ROOT_CARD_UNDERREPORTS_BOUNDED_EVALUATION",
            "HISTORICAL_GGUF_NOT_CURRENT_ADAPTER",
            "MODEL_QUALIFICATION_NOT_ESTABLISHED",
            "HUB_CARD_PUBLISHER_UNQUALIFIED",
        ],
        "external_effect": "NONE",
        "production_approved": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path,
        default=Path(__file__).resolve().parents[1] / "publishing" / "a11oy-mini-hub-reconciliation.v1.json",
    )
    args = parser.parse_args()
    try:
        data = json.loads(args.snapshot.read_text(encoding="utf-8"))
        result = summarize(data)
    except (OSError, ValueError) as exc:
        result = {"state": "UNAVAILABLE", "findings": ["INPUT_UNAVAILABLE_" + type(exc).__name__],
                  "external_effect": "NONE", "production_approved": False}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["state"] == "HOLD" else 2


if __name__ == "__main__":
    raise SystemExit(main())
