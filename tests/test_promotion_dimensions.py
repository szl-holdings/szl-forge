# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("promotion_dimensions", ROOT / "tools/promotion_dimensions.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def good():
    return {
        "weight_sha256_matches": True,
        "hub_revision_immutable": True,
        "signer_in_external_registry": True,
        "signature_valid": True,
        "signer_revoked": False,
        "signer_within_validity": True,
        "authorization": "ALLOW",
        "training_receipt_present": True,
        "evaluation_training_digest_matches": True,
        "quality_independently_measured": True,
        "serving_revision_matches": True,
        "visibility_authorized": True,
    }


def test_all_dimensions_pass_is_only_eligible_for_review():
    result = mod.decide(good())
    assert result["promotion"] == "ELIGIBLE_FOR_OWNER_PROMOTION_REVIEW"
    assert all(result["dimensions"][name]["status"] == "PASS" for name in mod.DIMENSIONS)


def test_repository_declared_key_does_not_authenticate_signer():
    obs = good()
    obs["signer_in_external_registry"] = False
    obs["repository_declared_key_only"] = True
    result = mod.decide(obs)
    assert result["dimensions"]["signer_authentication"]["status"] == "HOLD"
    assert "REPOSITORY_DECLARED_KEY_IS_NOT_INDEPENDENT_AUTHORITY" in result["dimensions"]["signer_authentication"]["reasons"]
    assert result["dimensions"]["artifact_integrity"]["status"] == "PASS"
    assert result["promotion"] == "HOLD"


def test_each_negative_holds_only_its_dimension():
    cases = [
        ({"weight_sha256_matches": False}, "artifact_integrity"),
        ({"hub_revision_immutable": False}, "artifact_integrity"),
        ({"signer_revoked": True}, "signer_authentication"),
        ({"authorization": "DENY"}, "authorization"),
        ({"training_receipt_present": False}, "quality"),
        ({"evaluation_training_digest_matches": False}, "quality"),
        ({"serving_revision_matches": False}, "serving_readiness"),
        ({"visibility_authorized": False}, "serving_readiness"),
    ]
    for change, dimension in cases:
        obs = good()
        obs.update(change)
        result = mod.decide(obs)
        assert result["dimensions"][dimension]["status"] != "PASS", dimension
        assert result["promotion"] == "HOLD"
