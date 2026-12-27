#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Separate model-card promotion dimensions (FORGE-04).

Artifact integrity, signer authentication, authorization, quality, and serving
readiness are distinct. A repository-declared public key is continuity, not an
independent key authority. This module does not promote a model and does not
rewrite publishing/model-source-bindings.json.
"""
from __future__ import annotations

DIMENSIONS = (
    "artifact_integrity",
    "signer_authentication",
    "authorization",
    "quality",
    "serving_readiness",
)


def decide(observation: dict) -> dict:
    reasons = {name: [] for name in DIMENSIONS}
    status = {name: "HOLD" for name in DIMENSIONS}

    if observation.get("weight_sha256_matches") is True and observation.get("hub_revision_immutable") is True:
        status["artifact_integrity"] = "PASS"
    else:
        if observation.get("weight_sha256_matches") is not True:
            reasons["artifact_integrity"].append("WEIGHT_DIGEST_MISMATCH_OR_MISSING")
        if observation.get("hub_revision_immutable") is not True:
            reasons["artifact_integrity"].append("HUB_REVISION_NOT_IMMUTABLE")

    if observation.get("signer_in_external_registry") is True and observation.get("signature_valid") is True:
        if observation.get("signer_revoked") is True:
            reasons["signer_authentication"].append("SIGNER_REVOKED")
        elif observation.get("signer_within_validity") is not True:
            reasons["signer_authentication"].append("SIGNER_OUTSIDE_VALIDITY_WINDOW")
        else:
            status["signer_authentication"] = "PASS"
    else:
        if observation.get("repository_declared_key_only") is True:
            reasons["signer_authentication"].append("REPOSITORY_DECLARED_KEY_IS_NOT_INDEPENDENT_AUTHORITY")
        else:
            reasons["signer_authentication"].append("SIGNER_UNKNOWN_OR_SIGNATURE_INVALID")

    if observation.get("authorization") == "ALLOW":
        status["authorization"] = "PASS"
    else:
        reasons["authorization"].append("AUTHORIZATION_NOT_ALLOW")

    if observation.get("training_receipt_present") is not True:
        reasons["quality"].append("TRAINING_RECEIPT_MISSING")
    elif observation.get("evaluation_training_digest_matches") is not True:
        reasons["quality"].append("EVALUATION_REFERS_TO_DIFFERENT_TRAINING_DIGEST")
    elif observation.get("quality_independently_measured") is True:
        status["quality"] = "PASS"
    else:
        status["quality"] = "NOT_RUN"
        reasons["quality"].append("QUALITY_NOT_INDEPENDENTLY_MEASURED")

    if observation.get("serving_revision_matches") is True and observation.get("visibility_authorized") is True:
        status["serving_readiness"] = "PASS"
    else:
        if observation.get("serving_revision_matches") is not True:
            reasons["serving_readiness"].append("SERVING_REVISION_MISMATCH_OR_STALE")
        if observation.get("visibility_authorized") is not True:
            reasons["serving_readiness"].append("VISIBILITY_PRIVATE_OR_UNAUTHORIZED")

    promotion = "HOLD"
    if all(status[name] == "PASS" for name in DIMENSIONS):
        promotion = "ELIGIBLE_FOR_OWNER_PROMOTION_REVIEW"
    return {
        "schema": "szl.forge.promotion-dimensions/v1",
        "dimensions": {name: {"status": status[name], "reasons": reasons[name]} for name in DIMENSIONS},
        "promotion": promotion,
        "note": "Dimensions are independent. Integrity or a valid signature is not quality, authorization, or serving readiness.",
    }
