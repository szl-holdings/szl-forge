# SPDX-License-Identifier: Apache-2.0
"""Release gates for one candidate in one lane. Independent dimensions, fail-closed.

Each dimension is PASS, HOLD or NOT_RUN on its own evidence. Green CI is one
dimension and advances nothing by itself. The best outcome is
ELIGIBLE_FOR_OWNER_RELEASE_REVIEW: this module never releases, serves, deploys,
trains or publishes. Serving and deployment are reported as their own states and
are never implied by a release-review outcome.

Vocabulary (PASS / HOLD / NOT_RUN, ELIGIBLE_FOR_OWNER_..._REVIEW) follows
``tools/promotion_dimensions.py``, which is unchanged and still governs model
card promotion.
"""
from __future__ import annotations

import hashlib
import json
import re

SCHEMA = "szl.forge.release-gates/v1"
SHA40 = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SLUG = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")

# Required before an owner release review, in the order they are checked.
RELEASE_DIMENSIONS = (
    "source_candidate",
    "exact_ci",
    "independent_review",
    "protected_admission",
    "artifact_existence",
    "independent_evaluation",
    "runtime_compatibility",
    "rollback_plan",
)
# Reported separately. A release-review outcome says nothing about these.
POST_RELEASE_DIMENSIONS = ("serving", "deployment")
DIMENSIONS = RELEASE_DIMENSIONS + POST_RELEASE_DIMENSIONS

NEXT_ACTIONS = {
    "source_candidate": "Name one source commit for this lane and withdraw any other open "
                        "candidate in it.",
    "exact_ci": "Run the required checks on this exact head, with the branch up to date.",
    "independent_review": "Obtain approval of this exact commit from a reviewer who is not "
                          "its author.",
    "protected_admission": "Obtain a protected admission decision that names this candidate.",
    "artifact_existence": "Retain the release artifact and record its SHA-256. Ephemeral job "
                          "output does not count.",
    "independent_evaluation": "Have an independent evaluator measure this exact artifact on "
                              "the frozen held-out commitment.",
    "runtime_compatibility": "Load and run this exact artifact in the declared runtime and "
                             "record the evidence.",
    "rollback_plan": "Record the incumbent artifact digest and a rollback plan digest.",
}


def _sha(value):
    return isinstance(value, str) and bool(SHA256.fullmatch(value))


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False)
                          .encode("ascii")).hexdigest()


def canonical_bytes(record):
    return (json.dumps(record, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def decide(observation):
    """Decide every dimension from ``observation``. Missing evidence is never a PASS."""
    obs = observation if isinstance(observation, dict) else {}
    status = {name: "HOLD" for name in DIMENSIONS}
    reasons = {name: [] for name in DIMENSIONS}
    evidence = {name: None for name in DIMENSIONS}

    def part(name):
        value = obs.get(name)
        return value if isinstance(value, dict) else {}

    def bind(name, digest):
        if _sha(digest):
            evidence[name] = digest
            return True
        reasons[name].append("EVIDENCE_DIGEST_MISSING")
        return False

    lane, candidate = obs.get("lane"), obs.get("candidate_id")
    source = part("source_candidate")
    commit = source.get("commit")
    commit_ok = isinstance(commit, str) and bool(SHA40.fullmatch(commit))
    open_in_lane = source.get("open_candidates_in_lane")
    if not (isinstance(lane, str) and SLUG.fullmatch(lane)
            and isinstance(candidate, str) and SLUG.fullmatch(candidate)):
        reasons["source_candidate"].append("LANE_OR_CANDIDATE_NOT_NAMED")
    if not commit_ok:
        reasons["source_candidate"].append("SOURCE_COMMIT_NOT_IMMUTABLE")
    if not isinstance(open_in_lane, list) or open_in_lane != [candidate]:
        reasons["source_candidate"].append("NOT_EXACTLY_ONE_CANDIDATE_IN_LANE")
    if not reasons["source_candidate"]:
        status["source_candidate"] = "PASS"

    ci = part("exact_ci")
    if not ci:
        status["exact_ci"] = "NOT_RUN"
        reasons["exact_ci"].append("CI_NOT_OBSERVED")
    else:
        if not commit_ok or ci.get("head_sha") != commit:
            reasons["exact_ci"].append("CI_RAN_ON_A_DIFFERENT_HEAD")
        if ci.get("all_required_passed") is not True:
            reasons["exact_ci"].append("REQUIRED_CHECK_NOT_PASSED")
        if ci.get("branch_up_to_date") is not True:
            reasons["exact_ci"].append("BRANCH_NOT_UP_TO_DATE")
        if bind("exact_ci", ci.get("evidence_sha256")) and not reasons["exact_ci"]:
            status["exact_ci"] = "PASS"

    review = part("independent_review")
    if not review:
        status["independent_review"] = "NOT_RUN"
        reasons["independent_review"].append("REVIEW_NOT_OBSERVED")
    else:
        reviewer, author = review.get("reviewer"), review.get("author")
        if not (isinstance(reviewer, str) and reviewer and isinstance(author, str) and author):
            reasons["independent_review"].append("REVIEWER_OR_AUTHOR_UNKNOWN")
        elif reviewer.casefold() == author.casefold():
            reasons["independent_review"].append("REVIEWER_IS_AUTHOR")
        if review.get("decision") != "APPROVED":
            reasons["independent_review"].append("REVIEW_NOT_APPROVED")
        if not commit_ok or review.get("reviewed_sha") != commit:
            reasons["independent_review"].append("REVIEW_OF_A_DIFFERENT_COMMIT")
        if bind("independent_review", review.get("evidence_sha256")) \
                and not reasons["independent_review"]:
            status["independent_review"] = "PASS"

    admission = part("protected_admission")
    if admission.get("decision") != "ALLOW":
        reasons["protected_admission"].append("ADMISSION_NOT_ALLOW")
    if admission.get("self_authorized") is not False:
        reasons["protected_admission"].append("ADMISSION_SELF_AUTHORIZED_OR_UNSTATED")
    if admission.get("candidate_id") != candidate or admission.get("commit") != commit:
        reasons["protected_admission"].append("ADMISSION_NAMES_A_DIFFERENT_CANDIDATE")
    if bind("protected_admission", admission.get("evidence_sha256")) \
            and not reasons["protected_admission"]:
        status["protected_admission"] = "PASS"

    artifact = part("artifact_existence")
    artifact_sha = artifact.get("artifact_sha256")
    artifact_ok = _sha(artifact_sha)
    if not artifact_ok:
        reasons["artifact_existence"].append("ARTIFACT_DIGEST_MISSING")
    if artifact.get("retained") is not True:
        reasons["artifact_existence"].append("EPHEMERAL_OUTPUT_NOT_RETAINED")
    if artifact.get("digest_verified_by_read") is not True:
        reasons["artifact_existence"].append("ARTIFACT_NOT_READ_BACK")
    if not reasons["artifact_existence"]:
        status["artifact_existence"] = "PASS"
        evidence["artifact_existence"] = artifact_sha

    def measured(name, flag, missing):
        block = part(name)
        if not block or block.get("status") == "NOT_RUN":
            status[name] = "NOT_RUN"
            reasons[name].append(missing)
            return block
        if not artifact_ok or block.get("artifact_sha256") != artifact_sha:
            reasons[name].append("MEASURED_ON_A_DIFFERENT_ARTIFACT")
        if flag is not None and block.get(flag) is not True:
            reasons[name].append(flag.upper() + "_NOT_TRUE")
        return block

    evaluation = measured("independent_evaluation", "independently_measured",
                          "EVALUATION_NOT_RUN")
    if status["independent_evaluation"] != "NOT_RUN":
        if not _sha(evaluation.get("heldout_commitment_sha256")):
            reasons["independent_evaluation"].append("HELDOUT_COMMITMENT_MISSING")
        elif evaluation["heldout_commitment_sha256"] != obs.get("frozen_heldout_commitment_sha256"):
            reasons["independent_evaluation"].append("NOT_THE_FROZEN_HELDOUT_COMMITMENT")
        if evaluation.get("meets_declared_thresholds") is not True:
            reasons["independent_evaluation"].append("DECLARED_THRESHOLDS_NOT_MET")
        if bind("independent_evaluation", evaluation.get("evidence_sha256")) \
                and not reasons["independent_evaluation"]:
            status["independent_evaluation"] = "PASS"

    for name, flag in (("runtime_compatibility", "loaded_and_ran"),
                       ("serving", "serving_revision_matches"),
                       ("deployment", "deployment_approved_by_owner")):
        block = measured(name, flag, name.upper() + "_NOT_RUN")
        if status[name] != "NOT_RUN" and bind(name, block.get("evidence_sha256")) \
                and not reasons[name]:
            status[name] = "PASS"

    rollback = part("rollback_plan")
    if not _sha(rollback.get("incumbent_artifact_sha256")):
        reasons["rollback_plan"].append("INCUMBENT_ARTIFACT_NOT_RECORDED")
    elif rollback.get("incumbent_artifact_sha256") == artifact_sha:
        reasons["rollback_plan"].append("INCUMBENT_IS_THE_CANDIDATE")
    if bind("rollback_plan", rollback.get("plan_sha256")) and not reasons["rollback_plan"]:
        status["rollback_plan"] = "PASS"

    eligible = all(status[name] == "PASS" for name in RELEASE_DIMENSIONS)
    first = next((name for name in RELEASE_DIMENSIONS if status[name] != "PASS"), None)
    record = {
        "schema": SCHEMA,
        "lane": lane if isinstance(lane, str) else None,
        "candidate_id": candidate if isinstance(candidate, str) else None,
        "source_commit": commit if commit_ok else None,
        "dimensions": {name: {"status": status[name], "reasons": reasons[name],
                              "evidence_sha256": evidence[name]} for name in DIMENSIONS},
        "release": "ELIGIBLE_FOR_OWNER_RELEASE_REVIEW" if eligible else "HOLD",
        "next_action": {"code": "OWNER_RELEASE_REVIEW" if eligible else first.upper(),
                        "text": "Request owner release review of this exact record. Nothing is "
                                "released, served or deployed by this record."
                                if eligible else NEXT_ACTIONS[first]},
        "release_authorized": False,
        "serving_state": status["serving"],
        "deployment_state": status["deployment"],
        "note": "Dimensions are independent. Passing CI, or any other single dimension, is not "
                "a release, a quality measurement, serving readiness or deployment.",
    }
    record["gates_sha256"] = _digest(record)
    return record
