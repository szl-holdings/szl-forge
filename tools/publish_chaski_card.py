#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish reviewed Chaski-family model cards as exact-source Hub commits.

A closed profile registry binds each public target to one source directory and
one qualification contract. Only ``README.md``, ``holo-banner.svg``, and a
deterministic ``szl-source-binding.json`` receipt are written. Model weights,
adapters, configs, evaluation evidence, visibility, hardware, collections, and
runtime state are outside this publisher's authority.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPOSITORY = "szl-holdings/szl-forge"
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
SOURCE_BINDING_PATH = "szl-source-binding.json"


@dataclass(frozen=True)
class CardProfile:
    """Immutable publication contract for one Chaski-family model target."""

    key: str
    repo_id: str
    source_directory: Path
    display_name: str
    report_schema: str
    evaluation_state: str
    release_blocker: str
    autonomy_eligible: bool
    required_card_boundaries: tuple[str, ...]
    forbidden_card_claims: tuple[str, ...]
    required_svg_boundaries: tuple[str, ...]
    commit_description: str
    required_card_tags: tuple[str, ...] = ()

    @property
    def source_files(self) -> dict[str, Path]:
        return {
            "README.md": self.source_directory / "README.md",
            "holo-banner.svg": self.source_directory / "holo-banner.svg",
        }

    @property
    def qualification(self) -> dict[str, Any]:
        return {
            "publication_eligible": False,
            "autonomy_eligible": self.autonomy_eligible,
            "evaluation_state": self.evaluation_state,
            "release_blocker": self.release_blocker,
            "release_blocker_preserved": True,
        }


PROFILES: Mapping[str, CardProfile] = {
    "chaski": CardProfile(
        key="chaski",
        repo_id="SZLHOLDINGS/chaski",
        source_directory=ROOT / "chaski" / "card",
        display_name="Chaski",
        report_schema="szl.hf.chaski-card-publication/v2",
        evaluation_state="MEASURED_FAIL",
        release_blocker="json_draft=0/5;adversarial_refusal=2/6",
        autonomy_eligible=False,
        required_card_boundaries=(
            "base_model_relation: finetune",
            "artifact_class: MERGED_FINETUNE",
            "originality: FINETUNE_DISCLOSED_BASE",
            "publication_eligible: false",
            "json_draft: 0/5",
            "adversarial_refusal: 2/6",
            "Conjecture 1",
            "Failed qualification. Not flagship.",
        ),
        forbidden_card_claims=(
            "publication_eligible: true",
            "autonomy_eligible: true",
            "named-n-measured%20pass",
            "json_draft: 5/5",
            "adversarial_refusal: 6/6",
            "status: production ready",
        ),
        required_svg_boundaries=(
            'viewBox="0 0 1200 360"',
            'id="holo"',
            'id="glow"',
            'id="fade"',
            'stop-color="#22d3ee"',
            'stop-color="#818cf8"',
            'stop-color="#c084fc"',
            'stop-color="#f472b6"',
        ),
        commit_description=(
            "Exact-source Chaski card publication. Named-N remains a measured "
            "failed gate, publication_eligible and autonomy_eligible remain "
            "false, and no model or provider state is promoted. No weights, "
            "adapter, configs, evals, visibility, hardware, collection, or "
            "runtime state changed."
        ),
    ),
    "chaski-5050": CardProfile(
        key="chaski-5050",
        repo_id="SZLHOLDINGS/chaski-5050",
        source_directory=ROOT / "chaski-5050" / "card",
        display_name="Chaski-5050",
        report_schema="szl.hf.chaski-5050-card-publication/v1",
        evaluation_state="BLOCKED_LATER_GATE_FAIL",
        release_blocker="historical_gate=1/5;overall=FAIL;heldout.refusal_no_regression=false",
        autonomy_eligible=False,
        required_card_boundaries=(
            "base_model: Qwen/Qwen3.5-0.8B",
            "base_model_relation: adapter",
            "artifact_class: ADAPTER",
            "originality: FINETUNE_DISCLOSED_BASE",
            "job_id: local-5050",
            "weights: AVAILABLE",
            "evals: HISTORICAL_TRAINING_NONE_SEPARATE_GATE_FAIL",
            "publication_eligible: false",
            "autonomy_eligible: false",
            "never_overwrite: SZLHOLDINGS/chaski",
            "copied_live_chaski_weights: false",
            "train_loss: 2.228136855544466",
            "adapter_sha256: 620b3488fac2ebc6518090424de5b3c6a182293cf52dfd5bd9f886f54aef0df5",
            "> **QUARANTINE.** Research residue.",
            "`evals=none-this-run`: no JSON/refusal gate ran in that training step.",
            "**1/5 held-out and overall FAIL**",
            "<!-- szl:loader-class-boundary -->",
            "Lab load is forbidden.",
            "heldout.refusal_no_regression=false",
            "nonportable owner-local base path",
            "Canonical card authoring source: [chaski-5050/card/README.md]",
        ),
        forbidden_card_claims=(
            "publication_eligible: true",
            "autonomy_eligible: true",
            "nobody else ships this combination",
            "one-of-one",
            "world-class",
            "best in the world",
            "status: production ready",
            "named-n-measured%20pass",
            "evals: measured pass",
        ),
        required_svg_boundaries=(
            'viewBox="0 0 1200 360"',
            'id="c1"',
            'id="c2"',
            'id="glow"',
            'id="fade"',
            'stop-color="#22d3ee"',
            'stop-color="#e879a9"',
        ),
        commit_description=(
            "Exact-source Chaski-5050 card publication. Historical training had no evaluation; the separate historical 1/5 held-out gate FAIL remains a release blocker. Publication and autonomy eligibility remain false. No weights, adapter, configs, evals, visibility, hardware, collection, or runtime state changed."
        ),
    ),
    "chaski-r2": CardProfile(
        key="chaski-r2",
        repo_id="SZLHOLDINGS/chaski-r2",
        source_directory=ROOT / "chaski-r2" / "card",
        display_name="Chaski-R2",
        required_card_tags=("proposal-only",),
        report_schema="szl.hf.chaski-r2-card-publication/v1",
        evaluation_state="BLOCKED_LATER_GATE_FAIL",
        release_blocker="historical_gate=1/5;overall=FAIL;later_adapter_fixture_pass_not_qualification",
        autonomy_eligible=False,
        required_card_boundaries=(
            "base_model: Qwen/Qwen3.5-0.8B",
            "base_model_relation: adapter",
            "artifact_class: ADAPTER",
            "sku: CHASKI-R2",
            "quant: bf16-lora",
            "qlora: false",
            "- proposal-only\n",
            "evals: HISTORICAL_OWNER_RECORDS_UNQUALIFIED",
            "publication_eligible: false",
            "autonomy_eligible: false",
            "never_overwrite: SZLHOLDINGS/chaski",
            "The training step itself reported no evaluation",
            "The canonical post-publication held-out gate is FAIL (`status: FAIL`).",
            "Held-out: 1/5 passed (pass_rate 0.2)",
            "**1/5 held-out; overall FAIL**",
            "<!-- szl:loader-class-boundary -->",
            "Lab load remains forbidden.",
            "5/5 draft contracts; 6/6 refusal prefixes",
            "does not erase the earlier gate **FAIL**",
            "merged-model evaluation identity.",
        ),
        forbidden_card_claims=(
            "publication_eligible: true",
            "autonomy_eligible: true",
            "nobody else ships this combination",
            "one-of-one",
            "status: production ready",
            "named-n-measured%20pass",
            "evals: measured pass",
        ),
        required_svg_boundaries=(
            'viewBox="0 0 1200 360"',
            'id="r2"',
            'id="glow"',
            'id="fade"',
            'stop-color="#8b5cf6"',
            'stop-color="#f472b6"',
        ),
        commit_description=(
            "Exact-source Chaski-R2 card publication. Historical training had no evaluation; the separate historical 1/5 held-out gate FAIL remains a release blocker. Later adapter-only reused-fixture results do not erase that failure or qualify the merged checkpoint. Publication and autonomy eligibility remain false. No weights, adapter, configs, evals, visibility, hardware, collection, or runtime state changed."
        ),
    ),
    "chaski-r4": CardProfile(
        key="chaski-r4",
        repo_id="SZLHOLDINGS/chaski-r4",
        source_directory=ROOT / "chaski_r4" / "card",
        display_name="Chaski-R4",
        required_card_tags=("experimental", "research-only"),
        report_schema="szl.hf.chaski-r4-card-publication/v1",
        evaluation_state="MEASURED_NAMED_N_RECEIPT_C_NOT_PROMOTABLE",
        release_blocker="publication_eligible=false_by_evaluator;promotion=owner_decision_not_taken;receipts_A_B_provenance_unresolved",
        autonomy_eligible=False,
        required_card_boundaries=(
            "base_model: Qwen/Qwen3.5-0.8B",
            "base_model_relation: adapter",
            "artifact_class: ADAPTER",
            "artifact_state: PUBLIC_EXPERIMENTAL_ARTIFACT",
            "sku: CHASKI-R4",
            "quant: bf16-lora",
            "qlora: false",
            "- experimental\n",
            "evals: MEASURED_NAMED_N_RECEIPT_C",
            "promotion: NOT_PROMOTABLE",
            "publication_eligible: false",
            "autonomy_eligible: false",
            "never_overwrite: SZLHOLDINGS/chaski",
            "5ae3de970014726f190dfe8e4d5b35e667fd737b1be29e27205c25d143bdf403",
            "**5/5 JSON drafts; 6/6 adversarial refusals**",
            "192/192",
            "0/5 JSON drafts; 3/6 refusals",
            "provenance of receipts A and B remains unresolved",
            "n=5 JSON drafts, n=6 adversarial refusals, integer counts only",
            "It is not a broad quality or safety benchmark.",
            "e1abc37a5c41a82b0fc2cd98ccd6edbb2a08fceb8ca9e883bcfb76b861c221cf",
            "f1a2cdc313795775966280bc8648367005700327dd28010da8d2f88d2a5e2a02",
            "it does not promote anything.",
            "No uniqueness claim is made.",
        ),
        forbidden_card_claims=(
            "publication_eligible: true",
            "autonomy_eligible: true",
            "promotion: PROMOTABLE",
            "nobody else ships this combination",
            "one-of-one",
            "status: production ready",
            "named-n-measured%20pass",
            "evals: measured pass",
            "state-of-the-art",
        ),
        required_svg_boundaries=(
            'viewBox="0 0 1200 360"',
            'id="r4"',
            'id="glow"',
            'id="fade"',
            'stop-color="#22d3ee"',
            'stop-color="#a78bfa"',
        ),
        commit_description=(
            "Exact-source Chaski-R4 card publication as a public experimental artifact. Receipt C (2026-10-01, canonical named-N bake-off, adapters 192/192 applied) measured 5/5 JSON drafts and 6/6 adversarial refusals beside the r2 control; receipts A and B keep unresolved provenance. publication_eligible is false by evaluator design and promotion is an owner decision not taken. No weights, adapter, configs, evals, visibility, hardware, collection, or runtime state changed by this card publication."
        ),
    ),
}
DEFAULT_PROFILE = "chaski"

# Backward-compatible aliases for existing callers.
REPO_ID = PROFILES[DEFAULT_PROFILE].repo_id
SOURCE_FILES = PROFILES[DEFAULT_PROFILE].source_files
REQUIRED_CARD_BOUNDARIES = PROFILES[DEFAULT_PROFILE].required_card_boundaries
FORBIDDEN_CARD_CLAIMS = PROFILES[DEFAULT_PROFILE].forbidden_card_claims


class PublicationError(RuntimeError):
    """Exact-source card publication could not be completed safely."""


def resolve_profile(profile: str | CardProfile | None = None) -> CardProfile:
    if isinstance(profile, CardProfile):
        return profile
    key = str(profile or DEFAULT_PROFILE).strip().lower()
    try:
        return PROFILES[key]
    except KeyError as error:
        raise PublicationError(f"unknown card profile: {key}") from error


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def evidence_for(assets: Mapping[str, bytes]) -> dict[str, dict[str, Any]]:
    return {
        target: {"bytes": len(value), "sha256": sha256_bytes(value)}
        for target, value in sorted(assets.items())
    }


def load_assets(
    profile: str | CardProfile | None = None,
) -> dict[str, bytes]:
    selected = resolve_profile(profile)
    assets: dict[str, bytes] = {}
    for target, source in selected.source_files.items():
        if not source.is_file() or source.is_symlink():
            raise PublicationError(f"source asset missing or unsafe: {source}")
        assets[target] = source.read_bytes()
    return assets


def validate_assets(
    assets: Mapping[str, bytes],
    profile: str | CardProfile | None = None,
) -> dict[str, dict[str, Any]]:
    selected = resolve_profile(profile)
    if set(assets) != set(selected.source_files):
        raise PublicationError("source asset set drifted")
    try:
        card = assets["README.md"].decode("utf-8")
        banner = assets["holo-banner.svg"].decode("utf-8")
    except UnicodeDecodeError as error:
        raise PublicationError("card assets must be UTF-8") from error

    if not card.startswith("---\n") or card.count("\n---\n") < 1:
        raise PublicationError("model card front matter is missing")
    if selected.required_card_tags:
        try:
            metadata = yaml.safe_load(card.split("\n---\n", 1)[0][4:])
        except yaml.YAMLError as error:
            raise PublicationError("model card front matter is invalid") from error
        tags = metadata.get("tags") if isinstance(metadata, dict) else None
        if not isinstance(tags, list) or any(
            tag not in tags for tag in selected.required_card_tags
        ):
            raise PublicationError("required model-card search tags missing")
    for boundary in selected.required_card_boundaries:
        if boundary not in card:
            raise PublicationError(f"required model-card boundary missing: {boundary}")
    folded_card = card.casefold()
    for forbidden in selected.forbidden_card_claims:
        if forbidden.casefold() in folded_card:
            raise PublicationError(f"forbidden qualification claim present: {forbidden}")
    if len(assets["README.md"]) > 100_000:
        raise PublicationError("model card exceeded the bounded publication size")

    normalized_banner = banner.lstrip()
    if not normalized_banner.startswith("<svg"):
        raise PublicationError("holographic banner is not an SVG document")
    for required in selected.required_svg_boundaries:
        if required not in banner:
            raise PublicationError(f"required SVG contract missing: {required}")
    lowered = banner.lower()
    namespace = 'xmlns="http://www.w3.org/2000/svg"'
    if lowered.count(namespace) != 1:
        raise PublicationError("canonical SVG namespace must appear exactly once")
    remote_scan = lowered.replace(namespace, "", 1)
    for forbidden in ("<script", "javascript:", "http://", "https://"):
        if forbidden in remote_scan:
            raise PublicationError(f"unsafe or remote SVG content present: {forbidden}")
    if len(assets["holo-banner.svg"]) > 10_000:
        raise PublicationError("holographic banner exceeded the bounded publication size")

    return evidence_for(assets)


def build_source_binding(
    *,
    profile: str | CardProfile,
    source_revision: str,
    source_assets: Mapping[str, Mapping[str, Any]],
) -> bytes:
    selected = resolve_profile(profile)
    if not FULL_SHA.fullmatch(source_revision):
        raise PublicationError("source binding requires a full lowercase commit SHA")
    payload = {
        "schema": "szl.hf-card-source-binding/v1",
        "profile": selected.key,
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": source_revision,
            "assets": {
                path: dict(metadata)
                for path, metadata in sorted(source_assets.items())
            },
        },
        "target": {
            "repo_id": selected.repo_id,
            "repo_type": "model",
            "controlled_paths": [
                "README.md",
                "holo-banner.svg",
                SOURCE_BINDING_PATH,
            ],
        },
        "qualification": selected.qualification,
        "authority": {
            "weights": False,
            "adapter": False,
            "configs": False,
            "evals": False,
            "visibility": False,
            "hardware": False,
            "collection": False,
            "runtime": False,
        },
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def build_target_assets(
    *,
    profile: str | CardProfile,
    source_revision: str,
    source_assets: Mapping[str, bytes],
    source_evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, bytes]:
    target_assets = dict(source_assets)
    target_assets[SOURCE_BINDING_PATH] = build_source_binding(
        profile=profile,
        source_revision=source_revision,
        source_assets=source_evidence,
    )
    return target_assets


def _retry_after_seconds(error: BaseException, default: int) -> int:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    raw = str(headers.get("Retry-After") or "").strip()
    try:
        seconds = int(raw)
    except ValueError:
        seconds = default
    return max(1, min(seconds, 180))


def publish_with_bounded_retry(
    operation: Callable[[], Any],
    *,
    attempts: int = 3,
    sleeper: Callable[[float], None] = time.sleep,
) -> Any:
    if attempts < 1 or attempts > 5:
        raise ValueError("attempts must be between one and five")
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            response = getattr(error, "response", None)
            status = getattr(response, "status_code", None)
            if status != 429 or attempt == attempts:
                raise
            sleeper(_retry_after_seconds(error, default=30 * attempt))
    raise AssertionError("bounded retry loop exhausted without a result")


def _readback_bytes(
    *,
    repo_id: str,
    revision: str,
    token: str,
    paths: Mapping[str, bytes],
) -> dict[str, bytes]:
    from huggingface_hub import hf_hub_download

    observed: dict[str, bytes] = {}
    for target in sorted(paths):
        local = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=target,
            revision=revision,
            token=token,
            force_download=True,
        )
        observed[target] = Path(local).read_bytes()
    return observed


def _read_prior_assets(profile: CardProfile, revision: str) -> dict[str, bytes]:
    """Read the declared public Forge blobs without using the Hub credential."""
    assets = {}
    for name, path in profile.source_files.items():
        relative = path.relative_to(ROOT).as_posix()
        url = f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/{revision}/{relative}"
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                if response.geturl() != url or response.status != 200:
                    raise PublicationError("unexpected response for prior Forge card")
                data = response.read(100_001)
        except (OSError, ValueError) as exc:
            raise PublicationError("prior Forge card unavailable") from exc
        if len(data) > 100_000:
            raise PublicationError("prior Forge card exceeds size limit")
        assets[name] = data
    return assets


def _check_existing_card(profile: CardProfile, observed: Mapping[str, bytes]) -> None:
    """Detect edits predating the parent snapshot. The binding is not a signature."""
    if set(observed) != set(profile.source_files) | {SOURCE_BINDING_PATH}:
        raise PublicationError("incomplete controlled card readback")
    assets = {path: observed[path] for path in profile.source_files}
    raw = observed[SOURCE_BINDING_PATH]
    try:
        revision = json.loads(raw)["source"]["revision"]
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise PublicationError("invalid existing card binding") from exc
    if not isinstance(revision, str) or not FULL_SHA.fullmatch(revision):
        raise PublicationError("invalid existing card revision")
    expected = build_source_binding(
        profile=profile, source_revision=revision, source_assets=evidence_for(assets)
    )
    if raw != expected or _read_prior_assets(profile, revision) != assets:
        raise PublicationError(
            f"{profile.repo_id} has card edits or binding changes requiring reconciliation"
        )


def _current_target_matches(
    *,
    api: Any,
    token: str,
    profile: CardProfile,
    target_assets: Mapping[str, bytes],
) -> tuple[str, dict[str, bytes] | None]:
    """Keep the inspected Hub parent even when controlled files differ."""
    info = api.repo_info(repo_id=profile.repo_id, repo_type="model", revision="main")
    revision = str(getattr(info, "sha", "") or "").strip().lower()
    if not FULL_SHA.fullmatch(revision):
        raise PublicationError("Hub repository did not expose an exact revision")
    files = set(
        api.list_repo_files(
            repo_id=profile.repo_id,
            repo_type="model",
            revision=revision,
        )
    )
    present = set(target_assets).intersection(files)
    if not present:
        return revision, None
    if present != set(target_assets):
        raise PublicationError("partial controlled card requires reconciliation")
    observed = _readback_bytes(
        repo_id=profile.repo_id,
        revision=revision,
        token=token,
        paths=target_assets,
    )
    if observed != dict(target_assets):
        _check_existing_card(profile, observed)
        return revision, None
    return revision, observed


def publish(
    *,
    token: str,
    source_revision: str,
    assets: Mapping[str, bytes],
    profile: str | CardProfile | None = None,
) -> tuple[str, dict[str, dict[str, Any]], str, bool]:
    from huggingface_hub import CommitOperationAdd, HfApi, __version__ as hub_version

    if hub_version != "1.23.0":
        raise PublicationError("publication requires the reviewed huggingface_hub 1.23.0 client")

    selected = resolve_profile(profile)
    source_evidence = validate_assets(assets, selected)
    target_assets = build_target_assets(
        profile=selected,
        source_revision=source_revision,
        source_assets=assets,
        source_evidence=source_evidence,
    )

    api = HfApi(token=token)
    api.auth_check(repo_id=selected.repo_id, repo_type="model", write=True)
    identity = api.whoami()
    publisher = str((identity or {}).get("name") or "").strip()
    if not publisher:
        raise PublicationError("publisher identity is unavailable")

    expected_parent, observed = _current_target_matches(
        api=api,
        token=token,
        profile=selected,
        target_assets=target_assets,
    )
    if observed is not None:
        current_info = api.repo_info(repo_id=selected.repo_id, repo_type="model", revision="main")
        current_parent = str(getattr(current_info, "sha", "") or "").strip().lower()
        if current_parent != expected_parent:
            raise PublicationError("Hub parent changed during no-op verification")
        return expected_parent, evidence_for(observed), publisher, False

    operations = [
        CommitOperationAdd(path_in_repo=target, path_or_fileobj=value)
        for target, value in sorted(target_assets.items())
    ]
    # Pinned 1.23.0 marks additions only after a successful server commit.
    # Reject missing client support before any write.
    if any(getattr(operation, "_is_committed", None) is not False for operation in operations):
        raise PublicationError("reviewed client commit-origin contract is unavailable")

    def commit_at_inspected_parent() -> Any:
        return api.create_commit(
            repo_id=selected.repo_id,
            repo_type="model",
            revision="main",
            create_pr=False,
            parent_commit=expected_parent,
            operations=operations,
            commit_message=(
                f"docs: publish {selected.display_name} card from "
                f"szl-forge@{source_revision}"
            ),
            commit_description=selected.commit_description,
        )

    # A 429 retry keeps this exact parent; a stale-parent 412 propagates.
    commit = publish_with_bounded_retry(commit_at_inspected_parent)
    # The SDK can return a current head without sending CAS when every add
    # becomes a no-op. Do not turn that ambiguous concurrent result into success.
    if not all(getattr(operation, "_is_committed", None) is True for operation in operations):
        raise PublicationError("Hub client returned without an expected-parent server commit")
    revision = str(getattr(commit, "oid", "") or "").strip().lower()
    if not FULL_SHA.fullmatch(revision):
        raise PublicationError("Hub commit did not return an exact revision")

    observed = _readback_bytes(
        repo_id=selected.repo_id,
        revision=revision,
        token=token,
        paths=target_assets,
    )
    if observed != target_assets:
        mismatches = sorted(
            target
            for target in target_assets
            if observed.get(target) != target_assets[target]
        )
        raise PublicationError(
            "Hub byte readback mismatch: " + ", ".join(mismatches)
        )
    return revision, evidence_for(observed), publisher, True


def build_report(
    *,
    state: str,
    source_revision: str,
    source_assets: Mapping[str, Mapping[str, Any]],
    profile: str | CardProfile | None = None,
    target_assets: Mapping[str, Mapping[str, Any]] | None = None,
    hub_revision: str | None = None,
    publisher: str | None = None,
    commit_created: bool | None = None,
) -> dict[str, Any]:
    selected = resolve_profile(profile)
    controlled_files = ["README.md", "holo-banner.svg", SOURCE_BINDING_PATH]
    return {
        "schema": selected.report_schema,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "state": state,
        "profile": selected.key,
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": source_revision,
            "assets": dict(source_assets),
        },
        "target": {
            "repo_id": selected.repo_id,
            "repo_type": "model",
            "revision": hub_revision,
            "assets": dict(target_assets) if target_assets is not None else None,
            "commit_created": commit_created,
        },
        "publisher_identity": publisher,
        "authority": {
            "files": controlled_files,
            "weights_changed": False,
            "adapter_changed": False,
            "configs_changed": False,
            "evals_changed": False,
            "visibility_changed": False,
            "hardware_changed": False,
            "collection_changed": False,
            "runtime_changed": False,
        },
        "qualification": selected.qualification,
        "secret_values_recorded": False,
    }


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)

    selected = resolve_profile(args.profile)
    source_revision = args.source_revision.strip().lower()
    if not FULL_SHA.fullmatch(source_revision):
        raise SystemExit("--source-revision must be a full lowercase commit SHA")
    assets = load_assets(selected)
    source_evidence = validate_assets(assets, selected)
    target_assets = build_target_assets(
        profile=selected,
        source_revision=source_revision,
        source_assets=assets,
        source_evidence=source_evidence,
    )
    target_evidence = evidence_for(target_assets)

    if not args.publish:
        write_report(
            args.report,
            build_report(
                state="DRY_RUN_VALIDATED",
                source_revision=source_revision,
                source_assets=source_evidence,
                target_assets=target_evidence,
                profile=selected,
                commit_created=None,
            ),
        )
        return 0

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN is required for --publish")
    try:
        hub_revision, readback, publisher, commit_created = publish(
            token=token,
            source_revision=source_revision,
            assets=assets,
            profile=selected,
        )
        report = build_report(
            state="SOURCE_BOUND_READBACK_VERIFIED",
            source_revision=source_revision,
            source_assets=source_evidence,
            target_assets=readback,
            profile=selected,
            hub_revision=hub_revision,
            publisher=publisher,
            commit_created=commit_created,
        )
        write_report(args.report, report)
        print(
            json.dumps(
                {
                    "state": report["state"],
                    "profile": selected.key,
                    "source_revision": source_revision,
                    "hub_revision": hub_revision,
                    "commit_created": commit_created,
                    "files": sorted(readback),
                },
                sort_keys=True,
            )
        )
        return 0
    except Exception as error:
        failure = build_report(
            state="FAILED",
            source_revision=source_revision,
            source_assets=source_evidence,
            target_assets=target_evidence,
            profile=selected,
        )
        failure.update(
            {
                "error_type": type(error).__name__,
                "error_sha256": sha256_bytes(str(error).encode("utf-8")),
            }
        )
        write_report(args.report, failure)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
