#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish the staged OAC Hub packages as exact-source, parent-pinned commits.

A closed profile registry binds each Hub repository to one staged szl-forge
directory, its exact file set and an explicit replace list (HF upgrade plan D1
and P9: one committed writer per asset). A create-enabled profile may only add
its complete package to an empty target or accept a byte-identical target. Without
``--publish`` the run is a dry-run that reads the Hub anonymously and writes
nothing. With ``--publish`` the run must own current protected ``main``; it
makes at most one ``create_commit`` whose ``parent_commit`` is the Hub head it
inspected, then reads every file back. It never deletes a Hub file, never
changes visibility, and never records a credential.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPOSITORY = "szl-holdings/szl-forge"
SOURCE_URL = "https://github.com/" + SOURCE_REPOSITORY
CANONICAL_REMOTE = SOURCE_URL + ".git"
FULL_SHA = re.compile(r"[0-9a-f]{40}")
HUB_ID = re.compile(r"SZLHOLDINGS/[A-Za-z0-9][A-Za-z0-9._-]*")
HUB_METADATA = frozenset({".gitattributes"})
CARD_PATHS = frozenset({"README.md"})
MAX_FILE_BYTES = 2 * 1024 * 1024
REVIEWED_HUB_CLIENT = "1.23.0"
REPORT_SCHEMA = "szl.oac-hub-publication/v1"
REVIEWED_V1_CARD_APPROVAL_SHA256 = "81f1ec4d4905ab78c1b523b999efd69ab673a58354307de4f8e66a94c69c119c"
REVIEWED_CARD_APPROVAL_SHA256 = "029b3b24b7aa5a2f463d8145cd48421ab585f66ce3ad0b808479c890d89d24e2"
REVIEWED_DATASET_ADOPTION_SHA256 = "f6589ff5cf5316fd4b421811a67162d0d65e3c88d8d026f711168b5cb06322d4"
REVIEWED_APPROVAL_DOCS = {
    "docs/oac-v1-card-parent-2026-12-20.json": REVIEWED_V1_CARD_APPROVAL_SHA256,
    "docs/oac-v2-card-parent-2026-10-13.json": REVIEWED_CARD_APPROVAL_SHA256,
    "docs/oac-v1-dataset-holo-adoption-2026-11-30.json": REVIEWED_DATASET_ADOPTION_SHA256,
}


@dataclass(frozen=True)
class HubProfile:
    """Immutable publication contract for one OAC Hub repository."""

    key: str
    repo_id: str
    repo_type: str
    staged_dir: str
    files: frozenset[str]
    replace_paths: frozenset[str]
    allow_create: bool

    @property
    def job_id(self) -> str:
        return "publish-" + self.key

    @property
    def lock_group(self) -> str:
        return f"hf-write/{self.repo_type}/{self.repo_id}"


PROFILES: Mapping[str, HubProfile] = {
    "oac-v1-model": HubProfile(
        key="oac-v1-model",
        repo_id="SZLHOLDINGS/oac-system-health-v1",
        repo_type="model",
        staged_dir="clinical-gateway/huggingface/model/oac-system-health-v1",
        files=frozenset(
            {
                "LICENSE",
                "README.md",
                "artifact_receipt.json",
                "example_input.json",
                "model.json",
                "oac_operational_health.py",
            }
        ),
        # The 2026-11-15 hardened-v1 rotation: the kernel and receipt are
        # declared rotation paths, so the one committed writer may publish
        # them. Every other artifact stays pinned; model.json is not here.
        replace_paths=frozenset(
            {"README.md", "artifact_receipt.json", "oac_operational_health.py"}
        ),
        allow_create=False,
    ),
    "oac-v2-model": HubProfile(
        key="oac-v2-model",
        repo_id="SZLHOLDINGS/oac-ops-health-v2",
        repo_type="model",
        staged_dir="publishing/oac-ops-health-v2",
        files=frozenset(
            {
                "LICENSE",
                "README.md",
                "artifact_receipt.json",
                "example_input.json",
                "model.json",
                "ops_health.py",
            }
        ),
        replace_paths=frozenset({"README.md"}),
        allow_create=False,
    ),
    "oac-v1-dataset": HubProfile(
        key="oac-v1-dataset",
        repo_id="SZLHOLDINGS/oac-clinical-transport-observability-synthetic",
        repo_type="dataset",
        staged_dir=(
            "clinical-gateway/huggingface/dataset/"
            "oac-clinical-transport-observability-synthetic"
        ),
        files=frozenset(
            {
                "LICENSE",
                "README.md",
                "data/test.jsonl",
                "data/train.jsonl",
                "data/validation.jsonl",
                "dataset_receipt.json",
                "schema.json",
                "training_source_snapshot.py",
                "croissant.json",
                # Estate holo/card decorations adopted into the closed
                # package 2026-11-30: the writer refuses to delete them and
                # the live holo card program links them; adopting keeps the
                # Hub target byte-identical and the contract verifiable.
                "assets/holo_stats_3d.svg",
                "assets/szl-card/mesh-receipts.svg",
                "assets/szl-card/org-context.svg",
                "holo/banner.svg",
                "holo/chain.svg",
                "holo/holo-manifest-v1-1.json",
                "holo/holo-manifest-v1-1.json.sig",
                "holo/metrics.svg",
                "holo/receipt-chain-3d-v1-1.svg",
            }
        ),
        replace_paths=frozenset({"dataset_receipt.json", "training_source_snapshot.py"}),
        allow_create=False,
    ),
}


class PublicationRefused(RuntimeError):
    """A fail-closed publication contract did not hold."""


def _check_registry(profiles: Mapping[str, HubProfile]) -> None:
    for key, profile in profiles.items():
        if (
            key != profile.key
            or profile.repo_type not in {"model", "dataset"}
            or not HUB_ID.fullmatch(profile.repo_id)
            or not profile.files
            or not profile.replace_paths <= profile.files
            or profile.files & HUB_METADATA
            or (profile.allow_create and profile.replace_paths)
        ):
            raise PublicationRefused(f"closed profile registry is inconsistent: {key}")


_check_registry(PROFILES)


def resolve_profile(key: str) -> HubProfile:
    try:
        return PROFILES[str(key)]
    except KeyError as error:
        raise PublicationRefused(f"unknown OAC Hub profile: {key}") from error


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def evidence_for(files: Mapping[str, bytes]) -> dict[str, dict[str, Any]]:
    return {
        path: {"bytes": len(value), "sha256": sha256_bytes(value)}
        for path, value in sorted(files.items())
    }


def require_sha(value: str, what: str = "revision") -> str:
    if not isinstance(value, str) or not FULL_SHA.fullmatch(value):
        raise PublicationRefused(f"{what} must be a full lowercase 40-character commit SHA")
    return value


# --- Git source -------------------------------------------------------------


def _git(args: list[str]) -> bytes:
    """Run one fixed Git read in the repository root, never through a shell."""
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", *args],
            cwd=ROOT,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PublicationRefused("Git object read failed") from error
    if result.returncode:
        raise PublicationRefused("Git object read failed")
    return result.stdout


def _read_tree(
    revision: str, directory: str, git: Callable[[list[str]], bytes]
) -> dict[str, bytes]:
    prefix = directory + "/"
    listing = git(["ls-tree", "-r", "-l", "-z", revision, "--", prefix])
    entries: dict[str, tuple[str, int]] = {}
    for record in listing.split(b"\0"):
        if not record:
            continue
        header, separator, name = record.partition(b"\t")
        fields = header.split()
        if not separator or len(fields) != 4:
            raise PublicationRefused("unexpected Git tree entry")
        mode, kind, oid, size = fields
        path = name.decode("utf-8")
        if not path.startswith(prefix):
            raise PublicationRefused("Git tree entry outside the staged directory")
        if (
            mode != b"100644"
            or kind != b"blob"
            or not re.fullmatch(rb"[0-9a-f]{40}", oid)
            or not size.isdigit()
        ):
            raise PublicationRefused("staged file must be a regular non-executable blob")
        if int(size) > MAX_FILE_BYTES:
            raise PublicationRefused("staged file exceeds the bounded publication size")
        entries[path[len(prefix):]] = (oid.decode("ascii"), int(size))
    files: dict[str, bytes] = {}
    for relative, (oid, size) in sorted(entries.items()):
        raw = git(["cat-file", "blob", oid])
        if len(raw) != size:
            raise PublicationRefused("Git blob size mismatch")
        files[relative] = raw
    return files


def validate_card(raw: bytes, *, allow_crlf: bool = False) -> None:
    """A card must be UTF-8 and open with a YAML mapping.

    The dataset adoption receipt pins the live Hub card byte-for-byte. That
    accepted asset uses CRLF in part of its existing content, so the dataset
    profile may parse CRLF while all other profiles retain the LF-only guard.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise PublicationRefused("card must be UTF-8") from error
    if "\r" in text:
        if not allow_crlf:
            raise PublicationRefused("card must use LF line endings")
        if "\r" in text.replace("\r\n", ""):
            raise PublicationRefused("card must use CRLF or LF line endings")
        text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise PublicationRefused("card front matter is missing")
    end = text.find("\n---\n", 3)
    if end < 0:
        raise PublicationRefused("card front matter is not closed")
    import yaml

    try:
        metadata = yaml.safe_load(text[4:end])
    except yaml.YAMLError as error:
        raise PublicationRefused("card front matter is not valid YAML") from error
    if not isinstance(metadata, dict):
        raise PublicationRefused("card front matter must be a mapping")


def staged_package(
    profile: HubProfile,
    revision: str,
    *,
    git: Callable[[list[str]], bytes] | None = None,
) -> dict[str, bytes]:
    """Return the exact staged bytes at ``revision`` for the closed file set."""
    require_sha(revision, "source revision")
    files = _read_tree(revision, profile.staged_dir, git or _git)
    if set(files) != set(profile.files):
        raise PublicationRefused("staged package file set drifted from the closed profile")
    for path in sorted(CARD_PATHS & set(files)):
        validate_card(files[path], allow_crlf=profile.key == "oac-v1-dataset")
    return files


def staged_change_since(
    profile: HubProfile,
    base_revision: str,
    head_revision: str,
    *,
    git: Callable[[list[str]], bytes] | None = None,
) -> list[str]:
    """Staged paths whose bytes differ between ``base_revision`` and ``head_revision``.

    When the Hub equals the base's staged bytes, this is the exact delta a
    publication of ``head_revision`` must produce.
    """
    require_sha(base_revision, "base revision")
    base = _read_tree(base_revision, profile.staged_dir, git or _git)
    head = staged_package(profile, head_revision, git=git)
    return sorted(path for path in head if base.get(path) != head[path])


def assert_expected_delta(
    profile: HubProfile,
    base_revision: str,
    source_revision: str,
    report: dict[str, Any],
    *,
    git: Callable[[list[str]], bytes] | None = None,
    reviewed_parent: dict[str, Any] | None = None,
) -> None:
    """Dry-run assertion of source delta and, when visible, Hub/base parity.

    A visible Hub snapshot must equal the base revision's staged bytes and the
    dry-run delta must equal the staged source change. A create-enabled target
    that returns RepositoryNotFoundError is unobservable: only an empty base
    and the source delta can be checked, while ``hub_equals_base`` stays null.
    The parent sha itself is not derivable from Git; ``--expect-parent`` pins it.
    """
    require_sha(base_revision, "base revision")
    base = evidence_for(_read_tree(base_revision, profile.staged_dir, git or _git))
    expected = staged_change_since(profile, base_revision, source_revision, git=git)
    if report.get("target_observation") == "UNRESOLVED_PRIVATE_OR_MISSING":
        report["expected_delta_since"] = {
            "base_revision": base_revision,
            "parent_revision": None,
            "hub_equals_base": None,
            "hub_drift": None,
            "delta": expected,
            "verification": "UNAVAILABLE",
        }
        if base:
            raise PublicationRefused("Hub target is unresolved while the base has staged files")
        if report.get("delta") != expected:
            raise PublicationRefused(
                "dry-run delta differs from the staged change since the base revision"
            )
        return
    hub = report.get("hub_before")
    if not isinstance(hub, dict):
        raise PublicationRefused("Hub snapshot is unavailable for expected-delta verification")
    drift = sorted(path for path in set(base) | set(hub) if base.get(path) != hub.get(path))
    report["expected_delta_since"] = {
        "base_revision": base_revision,
        "parent_revision": report.get("parent_revision"),
        "hub_equals_base": not drift,
        "hub_drift": drift,
        "delta": expected,
    }
    if drift:
        if reviewed_parent is not None:
            if profile in (PROFILES["oac-v1-model"], PROFILES["oac-v2-model"]):
                assert_reviewed_card_reconciliation(profile, base, expected, report, reviewed_parent)
                return
            if profile == PROFILES["oac-v1-dataset"]:
                assert_reviewed_holo_adoption(profile, base, expected, report, reviewed_parent)
                return
            raise PublicationRefused("reviewed-parent approval is not scoped to this profile")
        raise PublicationRefused(
            "Hub bytes at the inspected parent differ from the base revision's staged "
            "bytes: " + ", ".join(drift)
        )
    if report.get("delta") != expected:
        raise PublicationRefused(
            "dry-run delta differs from the staged change since the base revision"
        )


def assert_reviewed_card_reconciliation(
    profile: HubProfile, base: dict[str, Any], expected: list[str],
    report: dict[str, Any], approval: dict[str, Any],
) -> None:
    """Verify the reviewed live card, protected base and staged candidate separately.

    An unchanged package uses the prior two-way check. A card edit also
    requires the independently pinned prior card. Neither a caller-supplied
    parent nor an unreviewed README is sufficient.
    """
    if report.get("mode") != "dry_run":
        raise PublicationRefused("reviewed card reconciliation is outside its closed scope")
    state = "EXACT_PRIOR_ACCEPTED_CARD_VERIFIED"
    if expected:
        prior = approval.get("prior_source_card")
        private_v1 = (
            profile == PROFILES["oac-v1-model"]
            and report.get("lookup") == "protected-main-attestation"
            and report.get("target_observation") == "PRIVATE_ATTESTED"
        )
        public_v2 = (
            profile == PROFILES["oac-v2-model"]
            and report.get("lookup") == "anonymous"
            and report.get("target_observation") == "PUBLIC"
            and report.get("resolved_repo_id") == profile.repo_id
            and report.get("owner_notices_removed") is False
        )
        if (not (private_v1 or public_v2) or expected != ["README.md"]
                or not isinstance(prior, dict)
                or set(prior) != {"bytes", "sha256", "revision"}
                or base.get("README.md") != {"bytes": prior["bytes"], "sha256": prior["sha256"]}):
            raise PublicationRefused("reviewed card reconciliation is outside its closed scope")
        require_sha(prior["revision"], "prior source revision")
        # Compare the five unchanged paths to the protected base AND the live
        # parent. The staged README must separately match the pinned source.
        staged = report.get("staged", {})
        if "README.md" not in staged or staged["README.md"] == base["README.md"]:
            raise PublicationRefused("reviewed candidate card is missing or unchanged")
        if set(base) != profile.files or set(staged) != profile.files:
            raise PublicationRefused("reviewed transition requires both closed packages")
        if any(staged[p] != base[p] for p in profile.files if p != "README.md"):
            raise PublicationRefused("reviewed candidate has non-card drift")
        # The owner-approved record must describe the exact staged target.
        # Neither the release check nor the immutable Hub snapshot is relaxed.
        assert_card_evidence(profile, staged, report, approval)
        state = ("EXACT_V1_CARD_TRANSITION_VERIFIED" if private_v1
                 else "EXACT_V2_CARD_TRANSITION_VERIFIED")
    else:
        assert_card_evidence(profile, base, report, approval)
    report["expected_delta_since"]["reviewed_reconciliation"] = {
        "state": state,
        "source_revision": approval["source_revision"],
        "parent_revision": approval["reviewed_parent"],
        "delta": ["README.md"],
    }


def assert_card_evidence(
    profile: HubProfile, base: dict[str, Any],
    report: dict[str, Any], approval: dict[str, Any],
) -> None:
    """Bind identity, inventory and both byte sets before a card-only change."""
    schemas = {
        "oac-v1-model": "szl.oac-v1-reviewed-card-parent/v1",
        "oac-v2-model": "szl.oac-v2-reviewed-card-parent/v1",
    }
    if (profile.key not in schemas
            or approval.get("schema") != schemas[profile.key]
            or approval.get("profile") != profile.key
            or approval.get("target") != profile.repo_id
            or approval.get("permitted_delta") != ["README.md"]
            or report.get("delta") != ["README.md"]):
        raise PublicationRefused("reviewed card reconciliation is outside its closed scope")
    require_sha(approval.get("source_revision", ""), "reviewed source revision")
    parent = approval.get("reviewed_parent", "")
    require_sha(parent, "reviewed parent revision")
    assert_expected_parent(parent, report)
    rows = approval.get("files")
    if not isinstance(rows, list):
        raise PublicationRefused("reviewed card evidence is malformed")
    evidence = {}
    for kind, revision in (("live", parent), ("source", approval["source_revision"])):
        selected = [row for row in rows if isinstance(row, dict) and row.get("kind") == kind]
        if (len(selected) != len(profile.files)
                or {row.get("path") for row in selected} != set(profile.files)
                or any(row.get("revision") != revision for row in selected)):
            raise PublicationRefused("reviewed card evidence has a different closed file set")
        evidence[kind] = {
            row["path"]: {"bytes": row.get("bytes"), "sha256": row.get("sha256")}
            for row in selected
        }
    if (evidence["live"] != report.get("hub_before")
            or evidence["source"] != base or evidence["source"] != report.get("staged")
            or any(evidence["live"][path] != evidence["source"][path]
                   for path in profile.files if path != "README.md")
            or sorted(approval.get("live_inventory", [])) != report.get("hub_files")):
        raise PublicationRefused("reviewed card parent or accepted source bytes differ")


def parse_reviewed_adoption_approval(raw: bytes) -> dict[str, Any]:
    """Pin the independently inspected adoption evidence, not its candidate path."""
    if len(raw) > 32768 or sha256_bytes(raw) != REVIEWED_DATASET_ADOPTION_SHA256:
        raise PublicationRefused("reviewed-parent approval differs from its reviewed digest")
    approval = json.loads(raw)
    if not isinstance(approval, dict):
        raise PublicationRefused("reviewed-parent approval must be an object")
    return approval


def assert_reviewed_holo_adoption(
    profile: HubProfile, base: dict[str, Any], expected: list[str],
    report: dict[str, Any], approval: dict[str, Any],
) -> None:
    """Prove the exact reviewed adoption of live holo/card bytes pending rotation.

    This dry-run exception cannot admit an unreviewed package change. It binds
    every live, base and candidate file byte-exactly, covers exactly the
    observed Hub drift, and honestly retains hub_equals_base=False. Publication
    still uses the ordinary fixed-parent CAS on the explicit main dispatch.
    """
    permitted = ["dataset_receipt.json", "training_source_snapshot.py"]
    if (profile != PROFILES["oac-v1-dataset"]
            or report.get("mode") != "dry_run"
            or approval.get("schema") != "szl.oac-v1-dataset-reviewed-holo-adoption/v1"
            or approval.get("profile") != profile.key
            or approval.get("target") != profile.repo_id
            or approval.get("permitted_delta") != permitted):
        raise PublicationRefused("reviewed holo adoption is outside its closed scope")
    adopted = approval.get("adopted_paths")
    drift = report["expected_delta_since"]["hub_drift"]
    actual_delta = report.get("delta")
    if (not isinstance(adopted, list) or sorted(adopted) != drift
            or actual_delta not in ([], permitted)
            or sorted(expected) != sorted(adopted + actual_delta)):
        raise PublicationRefused("reviewed adoption does not cover the observed drift and staged change")
    parent = approval.get("reviewed_parent", "")
    require_sha(parent, "reviewed parent revision")
    assert_expected_parent(parent, report)
    require_sha(approval.get("source_base_revision", ""), "reviewed base revision")
    rows = approval.get("files")
    if not isinstance(rows, list):
        raise PublicationRefused("reviewed adoption evidence is malformed")
    evidence = {}
    for kind in ("live", "base", "candidate"):
        selected = [row for row in rows if isinstance(row, dict) and row.get("kind") == kind]
        if kind == "candidate":
            wanted = set(permitted)
        elif kind == "base":
            wanted = set(base)
        else:
            wanted = set(profile.files)
        if (len(selected) != len(wanted)
                or {row.get("path") for row in selected} != wanted):
            raise PublicationRefused("reviewed adoption evidence has a different closed file set")
        evidence[kind] = {
            row["path"]: {"bytes": row.get("bytes"), "sha256": row.get("sha256")}
            for row in selected
        }
    staged = report.get("staged")
    if (evidence["live"] != report.get("hub_before")
            or evidence["base"] != base
            or evidence["candidate"] != {p: staged[p] for p in permitted}
            or any(evidence["live"][path] != staged[path]
                   for path in profile.files if path not in permitted)
            or sorted(approval.get("live_inventory", [])) != report.get("hub_files")):
        raise PublicationRefused("reviewed adoption parent or accepted source bytes differ")
    report["expected_delta_since"]["reviewed_reconciliation"] = {
        "state": "EXACT_REVIEWED_HOLO_ADOPTION_VERIFIED",
        "source_base_revision": approval["source_base_revision"],
        "parent_revision": parent,
        "adopted_paths": sorted(adopted),
        "delta": actual_delta,
    }


def parse_reviewed_card_approval(raw: bytes) -> dict[str, Any]:
    """Pin one of the fixed reviewed card receipts, then validate its schema."""
    if len(raw) > 16384:
        raise PublicationRefused("reviewed-parent approval differs from its reviewed digest")
    actual = sha256_bytes(raw)
    if actual not in {REVIEWED_CARD_APPROVAL_SHA256, REVIEWED_V1_CARD_APPROVAL_SHA256}:
        raise PublicationRefused("reviewed-parent approval differs from its reviewed digest")
    try:
        approval = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise PublicationRefused("reviewed-parent approval must be valid JSON") from error
    if not isinstance(approval, dict):
        raise PublicationRefused("reviewed-parent approval must be an object")
    expected = (
        REVIEWED_V1_CARD_APPROVAL_SHA256
        if approval.get("schema") == "szl.oac-v1-reviewed-card-parent/v1"
        else REVIEWED_CARD_APPROVAL_SHA256
    )
    if actual != expected:
        raise PublicationRefused("reviewed-parent approval differs from its reviewed digest")
    return approval


def confirm_reviewed_parent(api: Any, profile: HubProfile, report: dict[str, Any],
                            *, not_found: type[BaseException],
                            allow_private: bool = False,
                            ) -> None:
    """Confirm the mutable head still names the reviewed immutable snapshot."""
    info = lookup_target(api, profile, not_found=not_found)
    if info is None:
        raise PublicationRefused("target disappeared before reviewed-parent confirmation")
    head = (
        check_identity_dry_run(info, profile) if allow_private else check_identity(info, profile)
    )
    report["head_after"] = head
    if head != report["parent_revision"]:
        raise PublicationRefused("Hub head moved before reviewed-parent confirmation")
    report["expected_delta_since"]["reviewed_reconciliation"]["live_head_reconfirmed"] = head


def assert_expected_parent(expected_parent: str, report: dict[str, Any]) -> None:
    """Dry-run assertion that the Hub head read is exactly ``expected_parent``."""
    require_sha(expected_parent, "expected parent")
    observed = report.get("parent_revision")
    report["expected_parent"] = {
        "revision": expected_parent,
        "observed": observed,
        "matches": observed == expected_parent,
    }
    if observed != expected_parent:
        raise PublicationRefused("Hub head differs from the expected parent revision")


def assert_checkout(
    source_revision: str, *, git: Callable[[list[str]], bytes] | None = None
) -> None:
    observed = (git or _git)(["rev-parse", "--verify", "HEAD"]).decode("ascii").strip()
    if observed != source_revision:
        raise PublicationRefused("checkout does not match the exact source revision")


def assert_current_main(source_revision: str) -> None:
    """Check the exact checkout against freshly queried canonical main.

    Runs only for publication, before the Hub lookup and again before the
    write. It does not make GitHub and the Hub one atomic transaction.
    """
    if not FULL_SHA.fullmatch(source_revision or ""):
        raise PublicationRefused("fresh-main guard requires an exact source revision")
    commands = (
        ["git", "rev-parse", "--verify", "HEAD"],
        ["git", "ls-remote", "--exit-code", CANONICAL_REMOTE, "refs/heads/main"],
    )
    outputs = []
    for command in commands:
        try:
            result = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True,
                encoding="utf-8", timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise PublicationRefused("fresh-main lookup failed") from error
        if result.returncode:
            raise PublicationRefused("fresh-main lookup failed")
        outputs.append(result.stdout.strip())
        if len(outputs) == 1 and outputs[0] != source_revision:
            raise PublicationRefused("checkout does not match the exact source revision")
    remote_lines = outputs[1].splitlines()
    if len(remote_lines) != 1:
        raise PublicationRefused("canonical main did not expose one exact revision")
    fields = remote_lines[0].split()
    if (len(fields) != 2 or fields[1] != "refs/heads/main"
            or not FULL_SHA.fullmatch(fields[0])):
        raise PublicationRefused("canonical main did not expose one exact revision")
    if fields[0] != source_revision:
        raise PublicationRefused("publication source no longer owns current main")


def assert_publish_environment(environ: Mapping[str, str]) -> None:
    if (
        environ.get("GITHUB_ACTIONS") != "true"
        or environ.get("GITHUB_REPOSITORY") != SOURCE_REPOSITORY
        or environ.get("GITHUB_REF") != "refs/heads/main"
    ):
        raise PublicationRefused("publication is restricted to the canonical main workflow")


# --- Hub target -------------------------------------------------------------


def validate_hub_paths(paths: Any) -> list[str]:
    if not isinstance(paths, (list, tuple)) or any(not isinstance(p, str) for p in paths):
        raise PublicationRefused("Hub file list must contain strings")
    for path in paths:
        if (
            not path
            or "\\" in path
            or any(ord(character) < 32 for character in path)
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            raise PublicationRefused("unsafe Hub file path")
    if len(paths) != len(set(paths)):
        raise PublicationRefused("duplicate Hub file path")
    return sorted(paths)


def lookup_target(api: Any, profile: HubProfile, *, not_found: type[BaseException]) -> Any | None:
    try:
        return api.repo_info(profile.repo_id, repo_type=profile.repo_type, revision="main")
    except not_found:
        return None


def check_identity(info: Any, profile: HubProfile) -> str:
    """Refuse a renamed, redirected or private target; return its exact head."""
    resolved = str(getattr(info, "id", "") or "")
    if resolved.casefold() != profile.repo_id.casefold():
        raise PublicationRefused(
            "Hub resolved the profile id to a different repository (renamed or redirected)"
        )
    if getattr(info, "private", None) is not False:
        raise PublicationRefused("target repository is private or its visibility is unknown")
    head = str(getattr(info, "sha", "") or "").strip().lower()
    if not FULL_SHA.fullmatch(head):
        raise PublicationRefused("Hub repository did not expose an exact head revision")
    return head


def check_identity_dry_run(info: Any, profile: HubProfile) -> str:
    """Authenticated dry-run identity; a private target the credential resolved counts.

    Publication keeps refusing non-public targets (check_identity). The read-only
    dry-run instead proves the candidate against whatever the Hub actually holds,
    so a private-but-existing target resolved by the fallback credential is
    RESOLVED evidence, not an unresolved one. An id redirect, visibility that
    stays unknown even to the credential, or a missing exact head still refuse.
    """
    resolved = str(getattr(info, "id", "") or "")
    if resolved.casefold() != profile.repo_id.casefold():
        raise PublicationRefused(
            "Hub resolved the profile id to a different repository (renamed or redirected)"
        )
    if getattr(info, "private", None) is None:
        raise PublicationRefused("target repository visibility is unknown to both reads")
    head = str(getattr(info, "sha", "") or "").strip().lower()
    if not FULL_SHA.fullmatch(head):
        raise PublicationRefused("Hub repository did not expose an exact head revision")
    return head


def hub_snapshot(
    api: Any,
    profile: HubProfile,
    revision: str,
    read_file: Callable[[HubProfile, str, str], bytes],
) -> tuple[list[str], dict[str, bytes]]:
    """Return the Hub file list and the bytes of every staged path present."""
    listing = validate_hub_paths(
        list(api.list_repo_files(profile.repo_id, repo_type=profile.repo_type, revision=revision))
    )
    extra = sorted(set(listing) - set(profile.files) - HUB_METADATA)
    if extra:
        raise PublicationRefused(
            "Hub holds files outside the staged package; no deletion is permitted: "
            + ", ".join(extra)
        )
    present = sorted(set(listing) & set(profile.files))
    return listing, {path: read_file(profile, path, revision) for path in present}


RELEASE_EVIDENCE = {
    "oac-v1-model": "docs/oac-v1-card-parent-2026-12-20.json",
    "oac-v2-model": "docs/oac-v2-card-parent-2026-10-13.json",
    "oac-v1-dataset": "docs/oac-v1-dataset-holo-adoption-2026-11-30.json",
}


def release_evidence(profile: HubProfile, source: str) -> dict[str, Any]:
    """Load only the reviewed, digest-pinned record at the protected source."""
    path = RELEASE_EVIDENCE.get(profile.key)
    if path is None:
        raise PublicationRefused("no release evidence for this profile")
    raw = _git(["show", f"{require_sha(source)}:{path}"])
    if profile.key == "oac-v1-dataset":
        return parse_reviewed_adoption_approval(raw)
    return parse_reviewed_card_approval(raw)


def assert_dataset_release(profile: HubProfile, report: dict[str, Any],
                           approval: dict[str, Any]) -> None:
    """Bind every file, including both possible rotation paths, before a write."""
    permitted = sorted(profile.replace_paths)
    if (profile.key != "oac-v1-dataset"
            or approval.get("schema") != "szl.oac-v1-dataset-reviewed-holo-adoption/v1"
            or approval.get("target") != profile.repo_id
            or approval.get("profile") != profile.key
            or approval.get("permitted_delta") != permitted
            or report.get("multiple_metadata_headers") is not False
            or report.get("delta") not in ([], permitted)):
        raise PublicationRefused("dataset release is outside the reviewed scope")
    assert_expected_parent(approval["reviewed_parent"], report)
    require_sha(approval["source_base_revision"], "reviewed base revision")
    live = {}
    candidate = {}
    for row in approval["files"]:
        if row["kind"] in ("live", "candidate"):
            target = live if row["kind"] == "live" else candidate
            if row["path"] in target:
                raise PublicationRefused("duplicate dataset release evidence")
            target[row["path"]] = {"bytes": row["bytes"], "sha256": row["sha256"]}
    if (set(live) != profile.files or sorted(candidate) != permitted
            or live != report.get("hub_before") or {**live, **candidate} != report.get("staged")
            or sorted(approval["live_inventory"]) != report.get("hub_files")):
        raise PublicationRefused("dataset release bytes or inventory differ")


def verify_observation(subject: bytes, base: str) -> bool:
    """Require a GitHub-hosted signature from the exact protected source."""
    workflow = ".github/workflows/oac-private-observation.yml"
    identity = f"https://github.com/{SOURCE_REPOSITORY}/{workflow}@refs/heads/main"
    with tempfile.TemporaryDirectory(prefix="oac-observation-") as root:
        target = Path(root) / "oac-private-observation.json"
        target.write_bytes(subject)
        try:
            result = subprocess.run([
                "gh", "attestation", "verify", str(target), "--repo", SOURCE_REPOSITORY,
                "--cert-identity", identity,
                "--cert-oidc-issuer", "https://token.actions.githubusercontent.com",
                "--source-ref", "refs/heads/main", "--source-digest", require_sha(base),
                "--signer-digest", base, "--deny-self-hosted-runners",
                "--predicate-type", "https://szl-holdings.github.io/oac/private-observation/v1",
                "--format", "json",
            ], cwd=root, capture_output=True, timeout=35, check=False)
            verified = json.loads(result.stdout) if result.returncode == 0 else None
            if not isinstance(verified, list):
                return False
            for record in verified:
                evidence = record["verificationResult"]
                statement = evidence["statement"]
                if (evidence["verifiedTimestamps"]
                        and statement["predicateType"] == "https://szl-holdings.github.io/oac/private-observation/v1"
                        and statement["predicate"].get("scope") == "private-v1-byte-observation-only"
                        and statement["predicate"].get("publication_authorized") is False
                        and len(statement["subject"]) == 1
                        and statement["subject"][0]["digest"]["sha256"] == sha256_bytes(subject)):
                    return True
            return False
        except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.TimeoutExpired):
            return False


def private_observation(profile: HubProfile, source: str, base: str, report: dict[str, Any],
                        approval: dict[str, Any], env: Mapping[str, str]) -> None:
    """Read-only v1 proof for a single pull request. Never an input to a writer."""
    number = env.get("OAC_PULL_NUMBER", "")
    if (profile != PROFILES["oac-v1-model"] or report.get("mode") != "dry_run"
            or env.get("GITHUB_EVENT_NAME") != "pull_request"
            or env.get("GITHUB_REPOSITORY") != SOURCE_REPOSITORY
            or env.get("GITHUB_BASE_REF") != "main"
            or not re.fullmatch("[1-9][0-9]{0,8}", number)
            or env.get("GITHUB_REF") != f"refs/pull/{number}/merge"
            or env.get("BASE_REVISION") != require_sha(base)
            or env.get("SOURCE_REVISION") != require_sha(source)
            or approval.get("profile") != profile.key or approval.get("target") != profile.repo_id):
        raise PublicationRefused("private observation is outside its PR verification scope")
    parent = require_sha(approval["reviewed_parent"], "observed parent")
    rows = [r for r in approval["files"] if r["kind"] == "live"]
    inventory = sorted(approval["live_inventory"])
    before = {r["path"]: {"bytes": r["bytes"], "sha256": r["sha256"]} for r in rows}
    if (set(before) != profile.files or len(rows) != len(before)
            or any(r["revision"] != parent for r in rows)
            or inventory != sorted(profile.files | HUB_METADATA)):
        raise PublicationRefused("private observation has a different closed inventory")
    measured = {
        "profile": profile.key, "target": profile.repo_id, "revision": parent,
        "inventory": inventory,
        "files": [[k, v["bytes"], v["sha256"]] for k, v in sorted(before.items())],
    }
    digest = sha256_bytes(json.dumps(measured, separators=(",", ":")).encode("ascii"))
    now = int(time.time()) // 300
    for period in (now, now - 1):
        subject = ["szl.oac-private-observation/v1", SOURCE_REPOSITORY,
                   number, source, base, digest, period]
        if verify_observation(json.dumps(subject, separators=(",", ":")).encode("ascii"), base):
            if not period <= int(time.time()) // 300 <= period + 1:
                raise PublicationRefused("private observation expired during verification")
            break
    else:
        raise PublicationRefused("fresh protected-main private v1 attestation required")
    staged = report["staged"]
    delta = sorted(p for p in profile.files if staged[p] != before[p])
    if set(delta) - {"README.md"}:
        raise PublicationRefused("private observation includes non-card drift")
    report.update(lookup="protected-main-attestation", target_observation="PRIVATE_ATTESTED",
                  parent_revision=parent, hub_before=before, hub_files=inventory,
                  delta=delta, artifacts_unchanged=True, observation_period=period,
                  state="DELTA" if delta else "NO_CHANGE")


def public_card_changes(
    profile: HubProfile, approval: dict[str, Any], parent: str,
    staged: Mapping[str, bytes], live: Mapping[str, bytes],
) -> list[dict[str, Any]]:
    """Show only pinned public presentation changes. No data rows or arbitrary paths."""
    paths = ["README.md", "assets/szl-card/org-context.svg"]
    if (profile != PROFILES["oac-v1-dataset"]
            or approval.get("profile") != profile.key
            or approval.get("target") != profile.repo_id
            or approval.get("reviewed_parent") != parent
            or approval.get("adopted_paths") != paths):
        return []
    for kind, files in (("base", staged), ("live", live)):
        bound = {r["path"]: {"bytes": r["bytes"], "sha256": r["sha256"]}
                 for r in approval["files"] if r["kind"] == kind}
        if evidence_for(files) != bound or set(files) != profile.files:
            return []
    if sorted(p for p in staged if staged[p] != live[p]) != paths:
        return []
    changes = []
    for path in paths:
        if max(len(staged[path]), len(live[path])) > 16384:
            return []
        before = staged[path].decode("utf-8").splitlines(keepends=True)
        after = live[path].decode("utf-8").splitlines(keepends=True)
        for op, i, j, k, end in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if op != "equal":
                changes.append({"path": path, "start": i, "stop": j, "lines": after[k:end]})
    return changes


def plan_delta(
    profile: HubProfile,
    staged: Mapping[str, bytes],
    hub_files: Mapping[str, bytes],
) -> list[str]:
    """Plan an exact delta, never overwriting a create-enabled target."""
    if profile.allow_create:
        # The creation grant is one-time admission for a new closed package,
        # not permission to repair or overwrite a target someone already wrote.
        # hub_snapshot has already rejected unexpected paths and read every
        # present staged path at the inspected parent revision.
        if not hub_files:
            return sorted(staged)
        if set(hub_files) != set(staged):
            raise PublicationRefused("create-enabled target has a partial staged package")
        mismatched = sorted(path for path in staged if hub_files[path] != staged[path])
        if mismatched:
            raise PublicationRefused(
                "create-enabled target has differing staged bytes: " + ", ".join(mismatched)
            )
        return []
    delta = sorted(path for path in staged if hub_files.get(path) != staged[path])
    outside = [path for path in delta if path not in profile.replace_paths]
    if outside:
        raise PublicationRefused(
            "staged bytes differ from the Hub outside replace_paths: " + ", ".join(outside)
        )
    return delta


def commit_text(
    profile: HubProfile, source_revision: str, parent: str, delta: list[str]
) -> tuple[str, str]:
    message = f"Publish {', '.join(delta)} from szl-forge {source_revision[:12]}"
    lines = [
        f"Source: {SOURCE_URL}/commit/{source_revision}",
        f"Staged directory: {profile.staged_dir}",
        f"Profile: {profile.key}; parent: {parent}",
        "Written by the szl-forge publish-oac-hub workflow from protected main.",
    ]
    if set(delta) <= CARD_PATHS:
        lines.append(
            "Artifacts unchanged: only the card changed; every other file is "
            "byte-identical to the parent revision."
        )
    else:
        lines.append("Changed paths: " + ", ".join(delta))
    return message, "\n".join(lines)


def base_report(profile: HubProfile, source_revision: str, publish: bool) -> dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile.key,
        "mode": "publish" if publish else "dry_run",
        "lookup": "authenticated" if publish else "anonymous",
        "state": "FAILED",
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": source_revision,
            "staged_dir": profile.staged_dir,
        },
        "target": {
            "repo_id": profile.repo_id,
            "repo_type": profile.repo_type,
            "allow_create": profile.allow_create,
            "replace_paths": sorted(profile.replace_paths),
            "lock_group": profile.lock_group,
        },
        "resolved_repo_id": None,
        "target_observation": "UNKNOWN",
        "repository_created": False,
        "parent_revision": None,
        "hub_files": None,
        "staged": None,
        "hub_before": None,
        "delta": None,
        "artifacts_unchanged": None,
        "commit_attempted": False,
        "commit": None,
        "new_revision": None,
        "readback": None,
        "head_after": None,
        "huggingface_hub_version": None,
        "authority": {
            "paths": sorted(profile.files),
            "create": profile.allow_create,
            "delete": False,
            "visibility": False,
        },
        "secret_values_recorded": False,
    }


def execute(
    profile: HubProfile,
    source_revision: str,
    report: dict[str, Any],
    *,
    api: Any,
    read_file: Callable[[HubProfile, str, str], bytes],
    publish: bool,
    not_found: type[BaseException],
    operation_factory: Callable[..., Any],
    allow_create_grant: bool = False,
    expected_parent: str | None = None,
    write_card: dict[str, Any] | None = None,
    write_dataset: dict[str, Any] | None = None,
    release_preflight: bool = False,
    dataset_review: dict[str, Any] | None = None,
    observation: tuple[str, dict[str, Any], Mapping[str, str]] | None = None,
    fresh_main: Callable[[str], None] | None = None,
    git: Callable[[list[str]], bytes] | None = None,
    auth_api: Any = None,
    auth_read_file: Callable[[HubProfile, str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Run one profile; ``report`` keeps partial evidence when a step refuses.

    ``auth_api``/``auth_read_file`` are a read-only fallback credential used only
    by dry-runs: an anonymously unresolved or private-looking target is retried
    with it, and a private target it resolves counts as resolved evidence.
    Publication never touches the fallback.
    """
    require_sha(source_revision, "source revision")
    if observation and (publish or release_preflight or allow_create_grant
                        or auth_api is not None or expected_parent is not None):
        raise PublicationRefused("private observation is restricted to anonymous dry runs")
    if release_preflight:
        if (publish or auth_api is not None or auth_read_file is not None
                or (write_card is None) == (write_dataset is None)):
            raise PublicationRefused("invalid release preflight scope")
        report["release_preflight"] = True
    if write_dataset is not None:
        if (not (publish or release_preflight) or expected_parent is not None
                or allow_create_grant or profile.key != "oac-v1-dataset"):
            raise PublicationRefused("invalid reviewed dataset write scope")
        expected_parent = require_sha(write_dataset.get("reviewed_parent"), "reviewed parent")
    if write_card is not None:
        if (not (publish or release_preflight) or expected_parent is not None or allow_create_grant
                or write_card.get("profile") != profile.key
                or write_card.get("target") != profile.repo_id
                or profile.key not in {"oac-v1-model", "oac-v2-model"}):
            raise PublicationRefused("invalid reviewed card write scope")
        expected_parent = require_sha(write_card.get("reviewed_parent"), "reviewed parent")
    if expected_parent is not None:
        require_sha(expected_parent, "expected parent")
    if allow_create_grant and not profile.allow_create:
        raise PublicationRefused("--allow-create is outside this profile's authority")
    fresh_main = fresh_main or assert_current_main
    git = git or _git
    if publish or release_preflight:
        fresh_main(source_revision)
    else:
        assert_checkout(source_revision, git=git)
    staged = staged_package(profile, source_revision, git=git)
    report["staged"] = evidence_for(staged)
    if profile.key == "oac-v1-dataset":
        # A byte-exact adoption can still hide license and split metadata
        # behind a second YAML header. Preserve the mirror for inspection,
        # but refuse any publication until the owner repairs the source.
        normalized = staged["README.md"].replace(b"\r\n", b"\n")
        body = normalized.partition(b"\n---\n")[2].lstrip()
        duplicate = body.startswith(b"---\n")
        report["multiple_metadata_headers"] = duplicate
        if duplicate and (publish or release_preflight):
            raise PublicationRefused("dataset card has multiple metadata headers")

    target_api = api
    target_read = read_file
    info = lookup_target(api, profile, not_found=not_found)
    if not publish and auth_api is not None:
        retry_authenticated = info is None
        if info is not None:
            try:
                check_identity(info, profile)
            except PublicationRefused as error:
                if "visibility" not in str(error):
                    raise
                retry_authenticated = True
        if retry_authenticated:
            # The Hub reports missing and anonymously inaccessible private
            # repositories identically. Retry once with the read-only fallback
            # credential: a private target it resolves is real evidence for the
            # dry-run, while a truly missing target stays unresolved and the
            # no-create refusal below is unchanged.
            retry = lookup_target(auth_api, profile, not_found=not_found)
            if retry is not None:
                info = retry
                target_api = auth_api
                target_read = auth_read_file or read_file
                report["lookup"] = "authenticated-fallback"
    if info is None and observation is not None:
        base, approved, env = observation
        private_observation(profile, source_revision, base, report, approved, env)
        return report
    if info is None:
        # The Hub uses one not-found exception for missing and inaccessible
        # private repositories. An anonymous read proves neither condition.
        report["target_observation"] = "UNRESOLVED_PRIVATE_OR_MISSING"
        if expected_parent is not None:
            raise PublicationRefused("target is unavailable at the pinned Hub parent")
        if not profile.allow_create:
            raise PublicationRefused(
                "target repository is unresolved and this profile may not create it"
            )
        if not publish:
            report["delta"] = sorted(staged)
            report["artifacts_unchanged"] = False
            report["state"] = "CREATE_CANDIDATE_UNVERIFIED"
            return report
        if not allow_create_grant:
            raise PublicationRefused("create-enabled publication requires --allow-create")
        # This is an external effect. Check protected main immediately before
        # the one atomic create; a hidden target cannot be adopted.
        fresh_main(source_revision)
        try:
            api.create_repo(
                profile.repo_id, repo_type=profile.repo_type, private=False, exist_ok=False
            )
        except Exception as error:
            report["state"] = "BLOCKED"
            report["target_create_failure_type"] = type(error).__name__
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
            if isinstance(status_code, int):
                report["target_create_status_code"] = status_code
            raise PublicationRefused("unresolved target could not be atomically created") from error
        report["repository_created"] = True
        info = lookup_target(api, profile, not_found=not_found)
        if info is None:
            report["state"] = "BLOCKED"
            raise PublicationRefused("created repository is not visible to the lookup")

    authenticated_fallback = report["lookup"] == "authenticated-fallback"
    if authenticated_fallback:
        parent = check_identity_dry_run(info, profile)
    else:
        parent = check_identity(info, profile)
    report["resolved_repo_id"] = str(info.id)
    report["target_observation"] = (
        "PRIVATE_AUTHENTICATED"
        if authenticated_fallback and getattr(info, "private", None) is True
        else "PUBLIC"
    )
    report["parent_revision"] = parent
    if expected_parent is not None:
        assert_expected_parent(expected_parent, report)
    listing, hub_files = hub_snapshot(target_api, profile, parent, target_read)
    report["hub_files"] = listing
    report["hub_before"] = evidence_for(hub_files)
    if (dataset_review is not None and not publish and not authenticated_fallback
            and profile == PROFILES["oac-v1-dataset"]):
        # Print JSON-escaped hunks only after the entire pinned snapshot matches.
        # plan_delta still refuses changes outside the two writer paths.
        for change in public_card_changes(profile, dataset_review, parent, staged, hub_files):
            print("Public card review " + json.dumps(change, ensure_ascii=True))
    delta = plan_delta(profile, staged, hub_files)
    report["delta"] = delta
    report["artifacts_unchanged"] = set(delta) <= CARD_PATHS
    if profile.key == "oac-v2-model" and "README.md" in delta:
        # A digest-pinned observation alone cannot authorize erasing the
        # owner's classification or warnings from the public model card.
        markers = (b"- szl-kind:", b"- szl-audit:", b"> **What this repository is",
                   b"> DISCLAIMER (LAP282, estate policy):")
        notices = {line for line in hub_files.get("README.md", b"").splitlines()
                   if line.lstrip().startswith(markers)}
        missing = notices.difference(staged["README.md"].splitlines())
        report["owner_notices_removed"] = bool(missing)
        if missing and (publish or release_preflight):
            raise PublicationRefused("v2 model card would remove owner notices")
    if write_card is not None:
        assert_card_evidence(profile, report["staged"], report, write_card)
    if write_dataset is not None:
        assert_dataset_release(profile, report, write_dataset)
    if release_preflight:
        # Snapshot reads use the immutable parent. Confirm the mutable head
        # again before permitting any writer to request credentials.
        after = lookup_target(api, profile, not_found=not_found)
        if after is None or check_identity(after, profile) != parent:
            raise PublicationRefused("Hub head moved during release preflight")
        report["head_after"] = parent
        report["state"] = "DELTA" if delta else "NO_CHANGE"
        return report
    if not delta:
        # The byte reads above were pinned to parent. A concurrent Hub writer
        # can move main while those reads run, so confirm the mutable head
        # still names that exact snapshot before reporting NO_CHANGE.
        unchanged_info = lookup_target(target_api, profile, not_found=not_found)
        if unchanged_info is None:
            raise PublicationRefused("target repository disappeared before NO_CHANGE confirmation")
        if authenticated_fallback:
            head = check_identity_dry_run(unchanged_info, profile)
        else:
            head = check_identity(unchanged_info, profile)
        report["head_after"] = head
        if head != parent:
            raise PublicationRefused("Hub head moved before NO_CHANGE confirmation")
        report["state"] = "NO_CHANGE"
        return report
    if not publish:
        report["state"] = "DELTA"
        return report

    if profile.allow_create and not allow_create_grant:
        raise PublicationRefused("create-enabled publication requires --allow-create")

    fresh_main(source_revision)
    operations = [
        operation_factory(path_in_repo=path, path_or_fileobj=staged[path]) for path in delta
    ]
    # The reviewed client marks an addition committed only after a server
    # commit. Without that contract a no-op could hide a skipped parent check.
    if any(getattr(operation, "_is_committed", None) is not False for operation in operations):
        raise PublicationRefused("reviewed client commit-origin contract is unavailable")
    message, description = commit_text(profile, source_revision, parent, delta)
    report["commit"] = {"message": message, "description": description}
    report["commit_attempted"] = True
    commit = api.create_commit(
        repo_id=profile.repo_id,
        repo_type=profile.repo_type,
        revision="main",
        create_pr=False,
        parent_commit=parent,
        operations=operations,
        commit_message=message,
        commit_description=description,
    )
    if not all(getattr(operation, "_is_committed", None) is True for operation in operations):
        raise PublicationRefused("Hub client returned without an expected-parent server commit")
    new_revision = str(getattr(commit, "oid", "") or "").strip().lower()
    if not FULL_SHA.fullmatch(new_revision):
        raise PublicationRefused("Hub commit did not return an exact revision")
    report["new_revision"] = new_revision

    after = validate_hub_paths(
        list(
            api.list_repo_files(
                profile.repo_id, repo_type=profile.repo_type, revision=new_revision
            )
        )
    )
    if set(after) - HUB_METADATA != set(staged):
        raise PublicationRefused("Hub file set after publication differs from the staged package")
    observed = {path: read_file(profile, path, new_revision) for path in sorted(staged)}
    report["readback"] = {
        path: {"sha256": sha256_bytes(observed[path]), "matches": observed[path] == staged[path]}
        for path in sorted(staged)
    }
    mismatched = sorted(path for path in staged if observed[path] != staged[path])
    if mismatched:
        raise PublicationRefused("Hub byte readback mismatch: " + ", ".join(mismatched))
    head_info = lookup_target(api, profile, not_found=not_found)
    if head_info is None:
        raise PublicationRefused("target repository disappeared after publication")
    head = check_identity(head_info, profile)
    report["head_after"] = head
    if head != new_revision:
        raise PublicationRefused("Hub head moved after publication")
    report["state"] = "PUBLISHED"
    return report


# --- Command line -----------------------------------------------------------


def hub_clients(token: str | bool, cache_dir: Path) -> dict[str, Any]:
    """Bind the real client; ``token=False`` keeps every read anonymous."""
    import huggingface_hub
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError

    def read_file(profile: HubProfile, path: str, revision: str) -> bytes:
        local = Path(
            hf_hub_download(
                repo_id=profile.repo_id,
                repo_type=profile.repo_type,
                filename=path,
                revision=revision,
                token=token,
                cache_dir=cache_dir,
                force_download=True,
            )
        )
        if local.stat().st_size > MAX_FILE_BYTES:
            raise PublicationRefused("Hub file exceeds the bounded publication size")
        return local.read_bytes()

    return {
        "version": str(huggingface_hub.__version__),
        "api": HfApi(token=token),
        "read_file": read_file,
        "not_found": RepositoryNotFoundError,
        "operation_factory": CommitOperationAdd,
    }


def _reserve(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("x", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None, *, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--allow-create", action="store_true",
        help="explicitly authorize additions for a create-enabled profile when publishing",
    )
    parser.add_argument(
        "--expect-delta-since",
        metavar="BASE_SHA",
        help=(
            "dry-run only: require the Hub to hold BASE_SHA's staged bytes and the "
            "delta to equal the staged change since BASE_SHA"
        ),
    )
    parser.add_argument(
        "--expect-parent",
        metavar="HUB_SHA",
        help="require the inspected Hub head before publication to be exactly HUB_SHA",
    )
    parser.add_argument(
        "--reviewed-parent-approval",
        help="dry-run only: committed immutable evidence for an already accepted v1 or v2 card",
    )
    parser.add_argument(
        "--expect-reviewed-card",
        choices=("docs/oac-v1-card-parent-2026-12-20.json", "docs/oac-v2-card-parent-2026-10-13.json"),
        help="publish only the exact card transition pinned in the source revision",
    )
    parser.add_argument("--release-preflight", action="store_true",
                        help="check every write precondition without credentials or effects")
    parser.add_argument("--expect-reviewed-dataset", action="store_true",
                        help="bind the dataset writer to the approved rotation")
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    profile = resolve_profile(args.profile)
    source_revision = args.source_revision.strip()

    # Reserve evidence before any provider access; never overwrite a receipt.
    try:
        handle = _reserve(args.report)
    except OSError as error:
        print(json.dumps({"state": "REFUSED_BEFORE_PUBLICATION",
                          "failure_type": type(error).__name__}, sort_keys=True))
        return 1

    report = base_report(profile, source_revision, args.publish)
    exit_code = 1
    try:
        require_sha(source_revision, "source revision")
        approval = None
        write_card = None
        write_dataset = None
        if args.release_preflight:
            if (args.publish or args.allow_create or args.expect_parent or args.expect_delta_since
                    or args.reviewed_parent_approval or args.expect_reviewed_card
                    or args.expect_reviewed_dataset):
                raise PublicationRefused("invalid release preflight scope")
            assert_publish_environment(environ)
            bound = release_evidence(profile, source_revision)
            if profile.key == "oac-v1-dataset":
                write_dataset = bound
            else:
                write_card = bound
        if args.expect_reviewed_dataset:
            if (not args.publish or profile.key != "oac-v1-dataset" or args.expect_reviewed_card
                    or args.expect_parent or args.allow_create):
                raise PublicationRefused("invalid reviewed dataset write scope")
            write_dataset = release_evidence(profile, source_revision)
        if args.expect_reviewed_card:
            if not args.publish or args.expect_parent or args.allow_create:
                raise PublicationRefused("invalid reviewed card write scope")
            raw = _git(["show", f"{source_revision}:{args.expect_reviewed_card}"])
            write_card = parse_reviewed_card_approval(raw)
        if args.reviewed_parent_approval:
            if (args.publish or not args.expect_delta_since
                    or args.reviewed_parent_approval not in REVIEWED_APPROVAL_DOCS):
                raise PublicationRefused("reviewed-parent approval is restricted to the named dry-run evidence")
            raw = _git(["show", f"{source_revision}:{args.reviewed_parent_approval}"])
            if args.reviewed_parent_approval in {
                    "docs/oac-v1-card-parent-2026-12-20.json",
                    "docs/oac-v2-card-parent-2026-10-13.json",
            }:
                approval = parse_reviewed_card_approval(raw)
            else:
                approval = parse_reviewed_adoption_approval(raw)
        if args.allow_create and (not args.publish or not profile.allow_create):
            raise PublicationRefused("--allow-create requires a create-enabled publish profile")
        if args.publish:
            if args.expect_delta_since:
                raise PublicationRefused("--expect-delta-since is a dry-run assertion")
            assert_publish_environment(environ)
            token: str | bool = str(environ.get("HF_TOKEN", "")).strip()
            if not token:
                raise PublicationRefused("HF_TOKEN is required for --publish")
        else:
            # Anonymous first; HF_READONLY_TOKEN is an optional read-only
            # fallback that only retries targets anonymous reads cannot
            # resolve (private-but-existing) and never authorizes a write.
            token = False
        fallback_token = "" if args.publish or args.release_preflight else str(environ.get("HF_READONLY_TOKEN", "")).strip()
        with tempfile.TemporaryDirectory(prefix="oac-hub-") as cache:
            clients = hub_clients(token, Path(cache))
            fallback_clients = (
                hub_clients(fallback_token, Path(cache) / "authenticated-fallback")
                if fallback_token
                else None
            )
            report["huggingface_hub_version"] = clients["version"]
            if (args.publish or args.release_preflight) and clients["version"] != REVIEWED_HUB_CLIENT:
                raise PublicationRefused(
                    "publication requires the reviewed huggingface_hub "
                    f"{REVIEWED_HUB_CLIENT} client"
                )
            if (args.publish and not profile.allow_create and profile.key in RELEASE_EVIDENCE
                    and write_card is None and write_dataset is None):
                # An omitted workflow flag must never drop the reviewed byte check.
                bound = release_evidence(profile, source_revision)
                if args.expect_parent and args.expect_parent.strip() != bound["reviewed_parent"]:
                    raise PublicationRefused("requested parent differs from the reviewed parent")
                if profile.key == "oac-v1-dataset":
                    write_dataset = bound
                else:
                    write_card = bound
            execute(
                profile,
                source_revision,
                report,
                api=clients["api"],
                read_file=clients["read_file"],
                publish=args.publish,
                not_found=clients["not_found"],
                operation_factory=clients["operation_factory"],
                allow_create_grant=args.allow_create,
                expected_parent=(args.expect_parent.strip() if args.publish and args.expect_parent
                                 and write_card is None and write_dataset is None else None),
                write_card=write_card, write_dataset=write_dataset,
                release_preflight=args.release_preflight,
                dataset_review=approval if profile.key == "oac-v1-dataset" else None,
                observation=(args.expect_delta_since.strip(), approval, environ)
                if (profile.key == "oac-v1-model" and approval is not None
                    and args.expect_delta_since and environ.get("GITHUB_EVENT_NAME") == "pull_request"
                    and not args.publish and not args.release_preflight) else None,
                auth_api=None if fallback_clients is None else fallback_clients["api"],
                auth_read_file=None if fallback_clients is None else fallback_clients["read_file"],
            )
        if args.expect_parent and not args.publish:
            assert_expected_parent(args.expect_parent.strip(), report)
        if args.expect_delta_since:
            assert_expected_delta(profile, args.expect_delta_since.strip(), source_revision, report,
                                  reviewed_parent=approval)
            if report.get("lookup") == "protected-main-attestation":
                if not report["observation_period"] <= int(time.time()) // 300 <= report["observation_period"] + 1:
                    raise PublicationRefused("private observation expired during reconciliation")
                report["expected_delta_since"]["verification"] = "SIGNED_PRIVATE_OBSERVATION"
            elif report["expected_delta_since"].get("reviewed_reconciliation"):
                used_fallback = report.get("lookup") == "authenticated-fallback"
                confirm_clients = fallback_clients if used_fallback else clients
                if confirm_clients is None:
                    raise PublicationRefused("authenticated fallback evidence is unavailable")
                confirm_reviewed_parent(
                    confirm_clients["api"], profile, report,
                    not_found=confirm_clients["not_found"], allow_private=used_fallback,
                )
        exit_code = 0
    except PublicationRefused as error:
        if report["state"] != "BLOCKED":
            report["state"] = (
                "FAILED" if report["commit_attempted"] else
                "BLOCKED" if report["repository_created"] else "REFUSED"
            )
        report["refusal"] = str(error)
    except Exception as error:  # evidence only; never reflect provider text
        report["state"] = "FAILED"
        report["failure_type"] = type(error).__name__
        report["failure_sha256"] = sha256_bytes(str(error).encode("utf-8"))
    if report.get("lookup") in {"authenticated-fallback", "protected-main-attestation"}:
        # Both the job log and its artifact are public. Never serialize private
        # file names, hashes, provider details or messages from refusal paths.
        report = {
            "profile": profile.key, "target": {"repo_id": profile.repo_id},
            "state": report["state"], "mode": report["mode"], "lookup": report["lookup"],
            "target_observation": report["target_observation"],
            "parent_revision": None, "new_revision": None, "delta": None,
            "redacted": True,
            "refusal": "authenticated verification failed" if exit_code else None,
        }
    with handle:
        handle.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "profile": profile.key,
                "mode": report["mode"],
                "state": report["state"],
                "repo_id": profile.repo_id,
                "parent_revision": report["parent_revision"],
                "delta": report["delta"],
                "new_revision": report["new_revision"],
                "refusal": report.get("refusal"),
                "failure_type": report.get("failure_type"),
            },
            sort_keys=True,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
