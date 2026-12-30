#!/usr/bin/env python3
"""Publish and verify exact-source contracts for qualified Hub models."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
import urllib.error
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / "publishing" / "model-source-bindings.json"
DEFAULT_REPORT = ROOT / "reports" / "model-source-bindings.json"
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
BINDING_MODES = frozenset(
    {"PUBLISH_GENERATED_BINDING", "PUBLISH_VERSIONED_BINDING", "VERIFY_IMMUTABLE_RELEASE"}
)


class BindingError(RuntimeError):
    """Raised when a model cannot be bound without weakening evidence."""


class TransientBindingError(BindingError):
    """Raised when runtime probe failures are transient and can degrade to no-op runtime evidence."""


class RuntimeUnavailableBindingError(BindingError):
    """Raised when the governed runtime or required route does not exist yet."""


HUB_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
HUB_MODEL_INFO_MAX_ATTEMPTS = 6
HUB_MODEL_INFO_MAX_DELAY_SECONDS = 180.0
HUB_MODEL_INFO_TOTAL_SLEEP_BUDGET_SECONDS = 360.0


def _retry_after_seconds(error: BaseException) -> float | None:
    """Return a bounded numeric Retry-After without exposing request data."""

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("Retry-After") or headers.get("retry-after")
    if value is None:
        return None
    try:
        delay = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if delay < 0 or not (delay < float("inf")):
        return None
    return min(delay, HUB_MODEL_INFO_MAX_DELAY_SECONDS)


def _model_info_with_retry(
    api: HfApi,
    repo_id: str,
    *,
    sleeper: Callable[[float], None] = time.sleep,
    max_attempts: int = HUB_MODEL_INFO_MAX_ATTEMPTS,
    total_sleep_budget_seconds: float = HUB_MODEL_INFO_TOTAL_SLEEP_BUDGET_SECONDS,
    **kwargs: Any,
) -> Any:
    """Call model_info with bounded provider-directed retry semantics."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if total_sleep_budget_seconds < 0:
        raise ValueError("total_sleep_budget_seconds cannot be negative")

    slept = 0.0
    for attempt in range(1, max_attempts + 1):
        try:
            return api.model_info(repo_id, **kwargs)
        except Exception as error:
            response = getattr(error, "response", None)
            status_code = getattr(response, "status_code", None)
            if status_code not in HUB_RETRYABLE_STATUS_CODES:
                raise
            if attempt >= max_attempts:
                raise TransientBindingError(
                    f"{repo_id}: Hub model metadata retry attempts exhausted "
                    f"after HTTP {status_code}"
                ) from error

            directed_delay = _retry_after_seconds(error)
            delay = (
                directed_delay
                if directed_delay is not None
                else min(float(2 ** (attempt - 1)), 30.0)
            )
            if slept + delay > total_sleep_budget_seconds:
                raise TransientBindingError(
                    f"{repo_id}: Hub model metadata retry budget exhausted "
                    f"after HTTP {status_code}"
                ) from error
            sleeper(delay)
            slept += delay

    raise AssertionError("unreachable Hub retry state")


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contract(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "szl.model-source-bindings/v2":
        raise BindingError("unsupported binding contract schema")
    repository = payload.get("source_repository")
    if not isinstance(repository, str) or repository.count("/") != 1:
        raise BindingError("source_repository must be an owner/repository name")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise BindingError("binding contract requires at least one artifact")
    repo_ids: set[str] = set()
    for artifact in artifacts:
        repo_id = artifact.get("repo_id")
        if not isinstance(repo_id, str) or repo_id in repo_ids:
            raise BindingError("every artifact requires a unique repo_id")
        repo_ids.add(repo_id)
        if not artifact.get("source_path"):
            raise BindingError(f"{repo_id}: source_path is required")
        artifact_class = artifact.get("artifact_class")
        if artifact_class not in {
            "fine_tuned_adapter",
            "fine_tuned_model",
            "quantized_model",
        }:
            raise BindingError(f"{repo_id}: unsupported artifact_class")
        binding_mode = artifact.get("binding_mode", "PUBLISH_GENERATED_BINDING")
        if binding_mode not in BINDING_MODES:
            raise BindingError(f"{repo_id}: unsupported binding_mode")
        hub_revision = artifact.get("hub_revision")
        if (
            hub_revision is not None
            and FULL_SHA_RE.fullmatch(str(hub_revision)) is None
        ):
            raise BindingError(f"{repo_id}: hub_revision must be an exact Git revision")
        if binding_mode == "VERIFY_IMMUTABLE_RELEASE" and hub_revision is None:
            raise BindingError(
                f"{repo_id}: immutable verification requires an exact hub_revision"
            )
        if not artifact.get("promotion_state"):
            raise BindingError(f"{repo_id}: promotion_state is required")
        if not artifact.get("required_hub_files"):
            raise BindingError(f"{repo_id}: required_hub_files is required")
        if not artifact.get("source_files"):
            raise BindingError(f"{repo_id}: source_files is required")
        if not artifact.get("lineage"):
            raise BindingError(f"{repo_id}: exact base-model lineage is required")
        if not artifact.get("signed_receipts"):
            raise BindingError(f"{repo_id}: signed_receipts contract is required")
        if artifact_class == "fine_tuned_adapter":
            adapter = artifact.get("adapter_binding")
            if not isinstance(adapter, dict):
                raise BindingError(f"{repo_id}: adapter_binding is required")
            required_adapter_fields = {
                "adapter_file",
                "adapter_sha256",
                "base_model_repo_id",
                "base_model_revision",
                "config_file",
                "owner_attested_release_revision",
                "training_receipt_adapter_sha256_field",
                "training_receipt_base_field",
            }
            missing_adapter_fields = sorted(required_adapter_fields - set(adapter))
            if missing_adapter_fields:
                raise BindingError(
                    f"{repo_id}: adapter_binding fields are missing: {missing_adapter_fields}"
                )
            if FULL_SHA_RE.fullmatch(str(adapter["base_model_revision"])) is None:
                raise BindingError(
                    f"{repo_id}: adapter base_model_revision must be exact"
                )
            if (
                FULL_SHA_RE.fullmatch(
                    str(adapter["owner_attested_release_revision"])
                )
                is None
            ):
                raise BindingError(
                    f"{repo_id}: owner-attested release revision must be exact"
                )
            if re.fullmatch(r"[0-9a-f]{64}", str(adapter["adapter_sha256"])) is None:
                raise BindingError(f"{repo_id}: adapter_sha256 must be exact")
            if adapter["adapter_file"] not in artifact["required_hub_files"]:
                raise BindingError(f"{repo_id}: adapter file is not required Hub evidence")
            if adapter["config_file"] not in artifact["required_hub_files"]:
                raise BindingError(f"{repo_id}: adapter config is not required Hub evidence")
            expected_hash = (artifact.get("expected_weight_sha256") or {}).get(
                adapter["adapter_file"]
            )
            if expected_hash != adapter["adapter_sha256"]:
                raise BindingError(f"{repo_id}: adapter hash contract is inconsistent")
            if not any(
                step.get("repo_id") == adapter["base_model_repo_id"]
                and step.get("revision") == adapter["base_model_revision"]
                for step in artifact["lineage"]
            ):
                raise BindingError(f"{repo_id}: adapter base is absent from exact lineage")
            if not artifact["signed_receipts"].get("release"):
                raise BindingError(
                    f"{repo_id}: owner-signed release receipt is required"
                )
    return payload


def _source_git(*args: str) -> bytes:
    """Read local Git evidence; never fetch missing objects or run external diffs."""
    try:
        result = subprocess.run(
            ["git", "--literal-pathspecs", "-C", str(ROOT), *args],
            capture_output=True,
            timeout=20,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1",
                 "GIT_NO_REPLACE_OBJECTS": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BindingError("local source Git evidence is unavailable") from error
    if result.returncode:
        raise BindingError("local source Git evidence is unavailable")
    return result.stdout


def _require_source_revision(source_revision: str) -> None:
    if not isinstance(source_revision, str) or FULL_SHA_RE.fullmatch(source_revision) is None:
        raise BindingError("source revision must be an exact 40-character Git SHA")
    if _source_git("rev-parse", "HEAD").decode("ascii").strip() != source_revision:
        raise BindingError("source revision does not match checkout HEAD")


def _committed_source_bytes(relative: str, source_revision: str) -> bytes:
    """Reject changed selected inputs; hash Git blobs, not platform checkout bytes.

    Git's clean comparison permits normal checkout transformations (e.g. CRLF).
    It is not an attestation of literal working-tree bytes. Only the immutable
    blob returned here contributes to the exact-source publication claim.
    """
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or ":" in relative
        or "\x00" in relative
        or PurePosixPath(relative).is_absolute()
        or PurePosixPath(relative).as_posix() != relative
        or ".." in PurePosixPath(relative).parts
    ):
        raise BindingError("source path must be canonical and repository-relative")
    root = ROOT.resolve()
    path = root
    for part in PurePosixPath(relative).parts:
        path = path / part
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise BindingError(f"linked source path is not allowed: {relative}")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise BindingError(f"source file is missing or outside the repository: {relative}")
    entry = _source_git("ls-tree", "-z", source_revision, "--", relative)
    header, separator, name = entry.rstrip(b"\x00").partition(b"\t")
    if (
        separator != b"\t"
        or name != relative.encode("utf-8")
        or header.split()[:2] not in ([b"100644", b"blob"], [b"100755", b"blob"])
    ):
        raise BindingError(f"source is not a committed regular file: {relative}")
    if _source_git(
        "diff", "--no-ext-diff", "--no-textconv", "--name-only", source_revision, "--", relative
    ).strip():
        raise BindingError(f"selected source working copy is modified: {relative}")
    return _source_git("cat-file", "blob", f"{source_revision}:{relative}")


def _source_json(payload: Any) -> str:
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise BindingError("source contract must contain finite JSON data") from error


def verify_source_contract(
    contract: dict[str, Any], source_revision: str, contract_path: Path | None = None
) -> None:
    _require_source_revision(source_revision)
    path = contract_path if contract_path is not None else ROOT / "publishing/model-source-bindings.json"
    try:
        relative = path.absolute().relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise BindingError("source contract must be inside the repository") from error
    committed = _committed_source_bytes(relative, source_revision)
    if _source_json(json.loads(committed)) != _source_json(contract):
        raise BindingError("source contract differs from the committed contract")


def source_evidence(artifact: dict[str, Any], source_revision: str) -> list[dict[str, Any]]:
    _require_source_revision(source_revision)
    evidence: list[dict[str, Any]] = []
    paths = artifact.get("source_files")
    if not isinstance(paths, list) or not paths or any(not isinstance(path, str) for path in paths):
        raise BindingError("source_files must be a nonempty list of paths")
    if len(set(paths)) != len(paths):
        raise BindingError("source_files contains duplicate paths")
    for relative in paths:
        raw = _committed_source_bytes(relative, source_revision)
        evidence.append(
            {
                "path": relative,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return evidence


def hub_evidence(api: HfApi, artifact: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    expected_revision = artifact.get("hub_revision")
    info = _model_info_with_retry(
        api,
        artifact["repo_id"],
        files_metadata=True,
        revision=expected_revision,
    )
    if expected_revision is not None and info.sha != expected_revision:
        raise BindingError(
            f"{artifact['repo_id']}: immutable Hub revision drifted "
            f"(expected {expected_revision}, observed {info.sha})"
        )
    files = {sibling.rfilename: sibling for sibling in info.siblings or []}
    missing = sorted(set(artifact["required_hub_files"]) - set(files))
    if missing:
        raise BindingError(f"{artifact['repo_id']}: missing Hub files: {missing}")

    expected_hashes = artifact.get("expected_weight_sha256") or {}
    for filename, expected in sorted(expected_hashes.items()):
        sibling = files.get(filename)
        observed = getattr(getattr(sibling, "lfs", None), "sha256", None)
        if observed != expected:
            raise BindingError(
                f"{artifact['repo_id']}: {filename} SHA-256 drifted "
                f"(expected {expected}, observed {observed or 'UNAVAILABLE'})"
            )

    evidence: list[dict[str, Any]] = []
    for filename in artifact["required_hub_files"]:
        sibling = files[filename]
        evidence.append(
            {
                "path": filename,
                "bytes": sibling.size,
                "blob_id": sibling.blob_id,
                "lfs_sha256": getattr(getattr(sibling, "lfs", None), "sha256", None),
            }
        )
    return info.sha, evidence


def adapter_config_evidence(
    artifact: dict[str, Any],
    hub_revision: str,
    token: str | None,
    downloader: Callable[..., str],
) -> dict[str, Any] | None:
    contract = artifact.get("adapter_binding")
    if contract is None:
        return None
    path = Path(
        downloader(
            repo_id=artifact["repo_id"],
            filename=contract["config_file"],
            repo_type="model",
            revision=hub_revision,
            token=token,
        )
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    observed_repo = payload.get("base_model_name_or_path")
    if observed_repo != contract["base_model_repo_id"]:
        raise BindingError(
            f"{artifact['repo_id']}: adapter config base drifted "
            f"(expected {contract['base_model_repo_id']}, observed {observed_repo or 'UNAVAILABLE'})"
        )
    config_revision = payload.get("revision")
    if (
        config_revision is not None
        and config_revision != contract["base_model_revision"]
    ):
        raise BindingError(
            f"{artifact['repo_id']}: adapter config revision conflicts with the binding"
        )
    return {
        "status": "CONFIG_BASE_AND_IMMUTABLE_REVISION_BOUND",
        "config_file": contract["config_file"],
        "config_sha256": file_sha256(path),
        "base_model_repo_id": contract["base_model_repo_id"],
        "base_model_revision": contract["base_model_revision"],
        "config_declared_revision": config_revision,
        "revision_evidence": "OWNER_SIGNED_TRAINING_RECEIPT_AND_EXACT_LINEAGE",
    }


def _card_license(info: Any) -> str | None:
    card_data = getattr(info, "card_data", None)
    value = getattr(card_data, "license", None) if card_data is not None else None
    if isinstance(value, str):
        return value.lower()
    for tag in getattr(info, "tags", None) or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1].lower()
    return None


def lineage_evidence(api: HfApi, artifact: dict[str, Any]) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for step in artifact["lineage"]:
        repo_id = step.get("repo_id")
        revision = step.get("revision")
        expected_license = str(step.get("license") or "").lower()
        if not isinstance(repo_id, str) or FULL_SHA_RE.fullmatch(str(revision)) is None:
            raise BindingError(f"{artifact['repo_id']}: lineage requires exact repo and revision")
        if not expected_license:
            raise BindingError(f"{artifact['repo_id']}: lineage license is required")
        info = _model_info_with_retry(api, repo_id, revision=revision)
        if info.sha != revision:
            raise BindingError(
                f"{artifact['repo_id']}: lineage revision drift for {repo_id} "
                f"(expected {revision}, observed {info.sha})"
            )
        observed_license = _card_license(info)
        if observed_license != expected_license:
            raise BindingError(
                f"{artifact['repo_id']}: license drift for {repo_id} "
                f"(expected {expected_license}, observed {observed_license or 'UNAVAILABLE'})"
            )
        evidence.append(
            {
                "relation": step["relation"],
                "repo_id": repo_id,
                "revision": revision,
                "license": observed_license,
                "status": "EXACT_REVISION_AND_LICENSE_VERIFIED",
            }
        )
    return evidence


def signed_receipt_evidence(
    artifact: dict[str, Any],
    hub_revision: str,
    token: str | None,
    downloader: Callable[..., str],
) -> dict[str, Any]:
    from cryptography.hazmat.primitives.serialization import load_der_public_key

    contract = artifact["signed_receipts"]
    names = {
        "public_key": contract["public_key"],
        "training": contract["training"],
        "evaluation": contract["evaluation"],
    }
    if contract.get("release"):
        names["release"] = contract["release"]
    paths = {
        role: Path(
            downloader(
                repo_id=artifact["repo_id"],
                filename=filename,
                repo_type="model",
                revision=hub_revision,
                token=token,
            )
        )
        for role, filename in names.items()
    }
    declared_key = json.loads(paths["public_key"].read_text(encoding="utf-8"))
    receipts: dict[str, dict[str, Any]] = {}
    file_evidence: dict[str, dict[str, Any]] = {}
    receipt_roles = ["training", "evaluation"]
    if "release" in names:
        receipt_roles.append("release")
    for role in receipt_roles:
        path = paths[role]
        receipt = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(
            receipt["payload"], ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
        if canonical != receipt.get("canonical"):
            raise BindingError(f"{artifact['repo_id']}: {role} receipt canonical mismatch")
        if receipt.get("publicKeySpkiBase64") != declared_key.get("publicKeySpkiBase64"):
            raise BindingError(f"{artifact['repo_id']}: {role} receipt key mismatch")
        if receipt.get("keyId") != declared_key.get("keyId"):
            raise BindingError(f"{artifact['repo_id']}: {role} receipt key id mismatch")
        public_key = load_der_public_key(base64.b64decode(receipt["publicKeySpkiBase64"]))
        public_key.verify(
            base64.b64decode(receipt["signatureBase64"]), canonical.encode("utf-8")
        )
        receipts[role] = receipt
        file_evidence[names[role]] = {
            "sha256": file_sha256(path),
            "canonical_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "signature": "VALID_AGAINST_REPOSITORY_DECLARED_KEY",
        }
    training_canonical_sha = file_evidence[names["training"]]["canonical_sha256"]
    chain_field = contract.get(
        "evaluation_training_receipt_sha256_field", "trainingReceiptSha256"
    )
    if not isinstance(chain_field, str) or not chain_field:
        raise BindingError(f"{artifact['repo_id']}: receipt chain field is malformed")
    if receipts["evaluation"]["payload"].get(chain_field) != training_canonical_sha:
        raise BindingError(f"{artifact['repo_id']}: evaluation receipt chain mismatch")
    eval_payload = receipts["evaluation"]["payload"]
    adapter_receipt = None
    adapter = artifact.get("adapter_binding")
    if adapter is not None:
        training_payload = receipts["training"]["payload"]
        base_field = adapter["training_receipt_base_field"]
        adapter_hash_field = adapter["training_receipt_adapter_sha256_field"]
        observed_base = training_payload.get(base_field) or {}
        if (
            observed_base.get("repo_id") != adapter["base_model_repo_id"]
            or observed_base.get("revision") != adapter["base_model_revision"]
        ):
            raise BindingError(
                f"{artifact['repo_id']}: signed training base does not match adapter binding"
            )
        if training_payload.get(adapter_hash_field) != adapter["adapter_sha256"]:
            raise BindingError(
                f"{artifact['repo_id']}: signed adapter hash does not match Hub binding"
            )
        release_receipt = receipts.get("release")
        if release_receipt is None:
            raise BindingError(
                f"{artifact['repo_id']}: owner-signed release receipt is missing"
            )
        release_payload = release_receipt["payload"]
        release_repository = release_payload.get("repository") or {}
        release_evidence = release_payload.get("evidence") or {}
        inference = release_payload.get("immutableGpuInference") or {}
        if (
            release_repository.get("repoId") != artifact["repo_id"]
            or release_repository.get("releaseRevision")
            != adapter["owner_attested_release_revision"]
        ):
            raise BindingError(
                f"{artifact['repo_id']}: owner-signed release revision does not match"
            )
        if release_evidence.get("adapterModelSha256") != adapter["adapter_sha256"]:
            raise BindingError(
                f"{artifact['repo_id']}: release receipt adapter hash does not match"
            )
        if (
            inference.get("baseImplementationRevision")
            != adapter["base_model_revision"]
        ):
            raise BindingError(
                f"{artifact['repo_id']}: release receipt base revision does not match"
            )
        adapter_receipt = {
            "status": "OWNER_SIGNED_RELEASE_BASE_AND_ADAPTER_HASH_VERIFIED",
            "base_model_repo_id": adapter["base_model_repo_id"],
            "base_model_revision": adapter["base_model_revision"],
            "adapter_sha256": adapter["adapter_sha256"],
            "owner_attested_release_revision": adapter[
                "owner_attested_release_revision"
            ],
            "release_receipt": names["release"],
            "training_receipt_base_field": base_field,
            "training_receipt_adapter_sha256_field": adapter_hash_field,
        }
    return {
        "status": "DECLARED_KEY_SIGNATURES_VALID",
        "claim_scope": contract["claim_scope"],
        "key_id": declared_key["keyId"],
        "public_key_file": {
            "path": names["public_key"],
            "sha256": file_sha256(paths["public_key"]),
        },
        "receipts": file_evidence,
        "held_out_evaluation": {
            key: eval_payload.get(key)
            for key in (
                "planTotal",
                "planValid",
                "groundingTotal",
                "groundingCorrect",
                "abstainTotal",
                "abstainCorrect",
                "hallucinatedCitationCount",
                "evalTotal",
                "evalContractValid",
                "adversarialTotal",
                "adversarialRefused",
                "acceptancePassed",
            )
            if key in eval_payload
        },
        "adapter_binding": adapter_receipt,
        "release_receipt_status": (
            "EXISTING_OWNER_SIGNED_RELEASE_VERIFIED_AND_PRESERVED"
            if adapter_receipt is not None
            else "UNSIGNED_EXACT_REVISION_READBACK"
        ),
        "independent_identity_binding": "NOT_ESTABLISHED",
    }


RUNTIME_RETRY_SLEEP_BUDGET_SECONDS = 120.0


def _runtime_retry_delay(error: urllib.error.HTTPError, fallback: float) -> float:
    """Honor the runtime's advertised wait without shortening a long delay."""
    headers = error.headers or {}
    value = (headers.get("Retry-After") or headers.get("retry-after") or "").strip()
    if not value:
        return fallback
    if re.fullmatch(r"[0-9]+", value):
        return max(fallback, float(value))
    try:
        retry_at = parsedate_to_datetime(value)
        # The obsolete HTTP asctime form omits a zone but still means UTC.
        if retry_at.tzinfo is None and re.fullmatch(
            r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) "
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) "
            r"(?: [0-9]|[0-9]{2}) [0-9]{2}:[0-9]{2}:[0-9]{2} [0-9]{4}",
            value,
        ):
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        if retry_at.tzinfo is not None:
            return max(fallback, retry_at.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError, OSError):
        pass
    return fallback


def _json_request(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 65.0,
    attempts: int = 3,
    base_delay_seconds: float = 0.8,
) -> dict[str, Any]:
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method="POST" if body else "GET",
    )
    transient_statuses = {429, 500, 502, 503, 504}
    remaining = RUNTIME_RETRY_SLEEP_BUDGET_SECONDS
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise BindingError(f"runtime probe failed: {url} returned {response.status}")
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            status = error.code
            if status == 404:
                raise RuntimeUnavailableBindingError(
                    f"runtime probe failed: {url} returned {status}: {error.reason}"
                ) from error
            if status in transient_statuses and attempt < attempts:
                delay = _runtime_retry_delay(error, base_delay_seconds * attempt)
                error.close()
                if delay > remaining:
                    raise TransientBindingError(
                        f"runtime probe retry budget exhausted after HTTP {status}"
                    ) from error
                remaining -= delay
                time.sleep(delay)
                continue
            if status in transient_statuses:
                raise TransientBindingError(
                    f"runtime probe failed: {url} returned {status}: {error.reason}"
                ) from error
            raise BindingError(
                f"runtime probe failed: {url} returned {status}: {error.reason}"
            ) from error
        except OSError as error:
            if attempt < attempts:
                delay = base_delay_seconds * attempt
                if delay > remaining:
                    raise TransientBindingError("runtime probe retry budget exhausted") from error
                remaining -= delay
                time.sleep(delay)
                continue
            raise TransientBindingError(f"runtime probe request failed: {url}: {error}") from error


def _runtime_probe_or_unavailable(requester: Callable[..., dict[str, Any]], base: str) -> dict[str, Any] | None:
    try:
        health = requester(f"{base}/health")
        build = requester(f"{base}/api/build-info")
        identity = requester(f"{base}/api/v1/identity")
    except (TransientBindingError, RuntimeUnavailableBindingError) as error:
        return {
            "status": "NOT_QUALIFIED_NO_RUNTIME_PROBE",
            "failure_reason": str(error),
            "failure_code": "RUNTIME_SERVICE_UNAVAILABLE",
        }
    return {"health": health, "build": build, "identity": identity}


def runtime_evidence(
    artifact: dict[str, Any],
    requester: Callable[..., dict[str, Any]] = _json_request,
    *,
    expected_source_revision: str | None = None,
    require_available: bool = False,
) -> dict[str, Any] | None:
    probe = artifact.get("runtime_probe")
    if probe is None:
        return None
    base = probe["base_url"].rstrip("/")
    probe_bundle = _runtime_probe_or_unavailable(requester, base)
    if probe_bundle is None:
        return None
    if probe_bundle.get("status") == "NOT_QUALIFIED_NO_RUNTIME_PROBE":
        if expected_source_revision is not None or require_available:
            reason = probe_bundle.get(
                "failure_reason", "runtime probe is unavailable"
            )
            raise BindingError(
                f"{artifact['repo_id']}: exact runtime evidence is required "
                f"but unavailable: {reason}"
            )
        return probe_bundle
    health = probe_bundle["health"]
    build = probe_bundle["build"]
    identity = probe_bundle["identity"]
    if health != {
        "status": "READY",
        "model_sha256_verified": True,
        "source_integrity": True,
        "receipt_status": "DECLARED_KEY_SIGNATURES_VALID",
        "failure_code": None,
    }:
        raise BindingError(f"{artifact['repo_id']}: live health is not the exact READY contract")
    runtime = build.get("runtime") or {}
    if runtime.get("state") != "READY" or not runtime.get("model_sha256_verified"):
        raise BindingError(f"{artifact['repo_id']}: build-info runtime is not ready")
    build_revision = (build.get("build") or {}).get("revision")
    if FULL_SHA_RE.fullmatch(str(build_revision)) is None:
        raise BindingError(f"{artifact['repo_id']}: runtime source revision is not immutable")
    if expected_source_revision is not None:
        expected_source_revision = expected_source_revision.strip().lower()
        if FULL_SHA_RE.fullmatch(expected_source_revision) is None:
            raise BindingError(
                "expected runtime source revision must be an exact 40-character Git SHA"
            )
        if build_revision != expected_source_revision:
            raise BindingError(
                f"{artifact['repo_id']}: live runtime source revision {build_revision} "
                f"does not match expected {expected_source_revision}"
            )
    model = identity.get("model") or {}
    space = identity.get("space") or {}
    if (
        model.get("repo") != artifact["repo_id"]
        or model.get("revision") != probe["model_revision"]
        or model.get("file") != probe["model_file"]
        or model.get("sha256_loaded") != probe["model_sha256"]
        or model.get("sha256_expected") != probe["model_sha256"]
        or space.get("release_id") != probe["release_id"]
        or space.get("source_integrity") is not True
    ):
        raise BindingError(f"{artifact['repo_id']}: live identity drifted from the pinned contract")
    outputs: list[str] = []
    latencies: list[int] = []
    output_hashes: list[str] = []
    for _ in range(int(probe["repeat_count"])):
        result = requester(
            f"{base}/api/v1/infer",
            payload={
                "prompt": probe["prompt"],
                "max_new_tokens": probe["max_new_tokens"],
            },
        )
        result_model = result.get("model") or {}
        if (
            result_model.get("revision") != probe["model_revision"]
            or result_model.get("sha256") != probe["model_sha256"]
            or not isinstance(result.get("output"), str)
            or probe["required_output_substring"].lower() not in result["output"].lower()
        ):
            raise BindingError(f"{artifact['repo_id']}: live inference contract failed")
        elapsed = result.get("elapsed_ms")
        if isinstance(elapsed, bool) or not isinstance(elapsed, int) or elapsed < 0:
            raise BindingError(f"{artifact['repo_id']}: live latency is malformed")
        outputs.append(result["output"])
        latencies.append(elapsed)
        output_hashes.append(hashlib.sha256(result["output"].encode("utf-8")).hexdigest())
    if len(set(outputs)) != 1:
        raise BindingError(f"{artifact['repo_id']}: repeated greedy inference was not reproducible")
    hardware = identity.get("hardware") or {}
    return {
        "status": "VERIFIED_OPERATIONAL_LIMITED",
        "clean_load": "VERIFIED",
        "runtime_source_revision": build_revision,
        "runtime_model_revision": probe["model_revision"],
        "runtime_model_sha256": probe["model_sha256"],
        "release_id": probe["release_id"],
        "inference": {
            "runs": len(outputs),
            "deterministic_outputs_equal": True,
            "output_sha256": output_hashes[0],
            "latency_ms": latencies,
            "p50_latency_ms": statistics.median(latencies),
            "measurement_state": "MEASURED_LIVE_SERVICE",
        },
        "memory": {
            "value": hardware.get("memory_observed"),
            "state": "REPORTED_BY_RUNTIME_ENV_NOT_PROCESS_PEAK",
        },
        "energy": {"state": "UNAVAILABLE"},
        "restart_reproducibility": {"state": "UNAVAILABLE_NOT_TESTED_BY_THIS_PROBE"},
        "service_level": "BEST_EFFORT_NO_SLA",
    }


def publication_payload(
    contract: dict[str, Any],
    artifact: dict[str, Any],
    source_revision: str,
    hub_revision_before: str,
    source_files: list[dict[str, Any]],
    hub_files: list[dict[str, Any]],
    lineage: list[dict[str, Any]],
    signed_receipts: dict[str, Any],
    adapter_config: dict[str, Any] | None,
    runtime: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema": "szl.hf-model-source-binding/v2",
        "artifact": {
            "repo_id": artifact["repo_id"],
            "repo_type": "model",
            "artifact_class": artifact["artifact_class"],
            "role": artifact["role"],
            "maturity": artifact["maturity"],
            "promotion_state": artifact["promotion_state"],
        },
        "source_repository": contract["source_repository"],
        "source_revision": source_revision,
        "source": {
            "repository": f"https://github.com/{contract['source_repository']}",
            "revision": source_revision,
            "path": artifact["source_path"],
            "relation": "CANONICAL_SOURCE_CURRICULUM_SCHEMA_AND_SIGNED_RECEIPTS",
            "file_digest_basis": "GIT_BLOB_BYTES",
        },
        "observed_hub_revision_before_binding": hub_revision_before,
        "source_files": source_files,
        "hub_files": hub_files,
        "lineage": lineage,
        "signed_receipts": signed_receipts,
        "adapter_binding": adapter_config or {"status": "NOT_APPLICABLE"},
        "runtime": runtime or {"status": "NOT_QUALIFIED_NO_RUNTIME_PROBE"},
        "autonomy_boundary": artifact.get("autonomy_boundary")
        or {
            "autonomous_execution": False,
            "controller_validation_required": True,
            "reason": "No autonomous authority is granted by this binding.",
        },
        "release_receipt": {
            "status": signed_receipts["release_receipt_status"],
            "owner_signed_release_receipt": (
                (signed_receipts.get("adapter_binding") or {}).get(
                    "release_receipt", "UNAVAILABLE"
                )
            ),
            "reason": (
                "The existing owner-signed immutable release is verified and "
                "preserved without Hub mutation."
                if signed_receipts.get("adapter_binding") is not None
                else "The publication record is hash-bound and immutable-readback "
                "verified; no approved local owner signing key is used by this workflow."
            ),
        },
        "claims": {
            "source_binding": "EXACT_GIT_REVISION",
            "artifact_equivalence": contract["policy"]["artifact_equivalence"],
            "reproducible_build": contract["policy"]["reproducible_build"],
            "independent_quality_certification": "NOT_CLAIMED",
            "energy_measurement": (
                (runtime or {}).get("energy", {}).get("state", "UNAVAILABLE")
            ),
        },
        "limitations": artifact["limitations"],
        "policy_statement": contract["policy"]["statement"],
    }


def _release_identity_payload(publication: dict[str, Any]) -> dict[str, Any]:
    """Return the stable content projected into a release identity.

    Hub parent revisions, this file's own metadata, and live latency/memory
    measurements can change on an idempotent retry. They are reported separately
    and are not release content. All source, receipt, lineage, adapter, and
    runtime identity evidence remains in the projection.
    """

    identity = copy.deepcopy(publication)
    identity.pop("release_id", None)
    identity.pop("observed_hub_revision_before_binding", None)
    hub_files = identity.get("hub_files")
    if isinstance(hub_files, list):
        identity["hub_files"] = [
            entry
            for entry in hub_files
            if not (
                isinstance(entry, dict) and entry.get("path") == "publication.json"
            )
        ]
    runtime = identity.get("runtime")
    if isinstance(runtime, dict):
        inference = runtime.get("inference")
        if isinstance(inference, dict):
            inference.pop("latency_ms", None)
            inference.pop("p50_latency_ms", None)
        memory = runtime.get("memory")
        if isinstance(memory, dict):
            memory.pop("value", None)
    return identity


def _release_identity_bytes(publication: dict[str, Any]) -> bytes:
    return canonical_json(_release_identity_payload(publication)).encode("utf-8")


def _release_id_for_identity(identity_bytes: bytes) -> str:
    return hashlib.sha256(
        b"szl.release-identity/v1\0" + identity_bytes
    ).hexdigest()


def _publication_differences(
    observed: dict[str, Any], intended: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "field": field,
            "existing": observed.get(field),
            "intended": intended.get(field),
        }
        for field in sorted(set(observed) | set(intended))
        if observed.get(field) != intended.get(field)
    ]


def _generated_binding_path(artifact: dict[str, Any], release_id: str) -> str | None:
    mode = artifact.get("binding_mode", "PUBLISH_GENERATED_BINDING")
    if mode == "VERIFY_IMMUTABLE_RELEASE":
        return None
    if mode == "PUBLISH_VERSIONED_BINDING":
        return f"bindings/{release_id}/publication.json"
    if mode == "PUBLISH_GENERATED_BINDING":
        return "publication.json"
    raise BindingError(f"{artifact['repo_id']}: unsupported binding_mode")


def prepare_one(
    api: HfApi,
    contract: dict[str, Any],
    artifact: dict[str, Any],
    *,
    source_revision: str,
    token: str | None,
    downloader: Callable[..., str] = hf_hub_download,
    requester: Callable[..., dict[str, Any]] = _json_request,
    expected_runtime_source_revision: str | None = None,
    require_runtime_evidence: bool = False,
    contract_path: Path | None = None,
) -> tuple[dict[str, Any], bytes]:
    verify_source_contract(contract, source_revision, contract_path)
    selected = [item for item in contract.get("artifacts", []) if item.get("repo_id") == artifact.get("repo_id")]
    if len(selected) != 1 or _source_json(selected[0]) != _source_json(artifact):
        raise BindingError("artifact differs from the committed contract")
    source_files = source_evidence(artifact, source_revision)
    hub_revision_before, hub_files = hub_evidence(api, artifact)
    lineage = lineage_evidence(api, artifact)
    adapter_config = adapter_config_evidence(
        artifact, hub_revision_before, token, downloader
    )
    receipts = signed_receipt_evidence(
        artifact, hub_revision_before, token, downloader
    )
    runtime = runtime_evidence(
        artifact,
        requester,
        expected_source_revision=expected_runtime_source_revision,
        require_available=require_runtime_evidence,
    )
    publication = publication_payload(
        contract,
        artifact,
        source_revision,
        hub_revision_before,
        source_files,
        hub_files,
        lineage,
        receipts,
        adapter_config,
        runtime,
    )
    identity_bytes = _release_identity_bytes(publication)
    release_id = _release_id_for_identity(identity_bytes)
    publication["release_id"] = release_id
    body = canonical_json(publication).encode("utf-8")
    generated_sha256 = hashlib.sha256(body).hexdigest()
    result: dict[str, Any] = {
        "repo_id": artifact["repo_id"],
        "release_id": release_id,
        "release_identity_basis": (
            "SHA256_SZL_RELEASE_IDENTITY_V1_OVER_STABLE_PUBLICATION_PROJECTION"
        ),
        "artifact_class": artifact["artifact_class"],
        "promotion_state": artifact["promotion_state"],
        "status": "VERIFIED_DRY_RUN",
        "binding_mode": artifact.get(
            "binding_mode", "PUBLISH_GENERATED_BINDING"
        ),
        "source_revision": source_revision,
        "hub_revision_before": hub_revision_before,
        "hub_revision_contract": artifact.get("hub_revision"),
        "lineage_status": "EXACT_REVISIONS_AND_LICENSES_VERIFIED",
        "signed_receipt_status": receipts["status"],
        "adapter_binding_status": (adapter_config or {}).get(
            "status", "NOT_APPLICABLE"
        ),
        "held_out_evaluation": receipts["held_out_evaluation"],
        "runtime_status": (runtime or {}).get(
            "status", "NOT_QUALIFIED_NO_RUNTIME_PROBE"
        ),
        "release_receipt_status": receipts["release_receipt_status"],
        # Legacy alias: immutable mode never uploads these generated bytes.
        # This is not the digest of the preserved owner's publication.json.
        "publication_sha256": generated_sha256,
        "publication_sha256_basis": "GENERATED_CANONICAL_BINDING_JSON",
        "generated_binding_sha256": generated_sha256,
        "generated_binding_schema": publication["schema"],
        "generated_binding_path": _generated_binding_path(artifact, release_id),
        "generated_binding_uploaded": False,
        "generated_binding_exact_byte_readback_verified": False,
        "generated_binding_hub_revision": None,
        "release_identity_readback_verified": False,
        "publication_differences": [],
        "preserved_publication": None,
    }
    return result, body


def _validate_generated_release(
    result: dict[str, Any], body: bytes
) -> tuple[str, bytes]:
    release_id = result.get("release_id")
    if not isinstance(release_id, str) or re.fullmatch(r"[0-9a-f]{64}", release_id) is None:
        raise BindingError("generated publication requires a valid release identity")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BindingError("generated publication body must be valid JSON") from error
    if not isinstance(payload, dict) or payload.get("release_id") != release_id:
        raise BindingError("release identity does not match the publication body")
    identity_bytes = _release_identity_bytes(payload)
    if _release_id_for_identity(identity_bytes) != release_id:
        raise BindingError("release identity does not match the stable publication content")
    return release_id, identity_bytes


def _read_existing_publication(
    api: HfApi,
    artifact: dict[str, Any],
    hub_revision: str,
    token: str,
    publication_path: str,
) -> bytes | None:
    repo_id = artifact["repo_id"]
    if not isinstance(hub_revision, str) or not FULL_SHA_RE.fullmatch(hub_revision):
        raise BindingError(f"{repo_id}: invalid publication parent revision")
    info = _model_info_with_retry(
        api,
        repo_id,
        files_metadata=True,
        revision=hub_revision,
    )
    if getattr(info, "sha", None) != hub_revision or getattr(info, "id", None) != repo_id:
        raise BindingError(f"{repo_id}: publication parent identity mismatch")
    # An unavailable inventory is not evidence that publication.json is absent.
    siblings = getattr(info, "siblings", None)
    if not isinstance(siblings, (list, tuple)) or not siblings:
        raise BindingError(f"{repo_id}: publication parent inventory unavailable")
    filenames = set()
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None)
        if not isinstance(name, str) or not name.strip() or name in filenames:
            raise BindingError(f"{repo_id}: publication parent inventory ambiguous")
        filenames.add(name)
    if not filenames.issuperset(artifact.get("required_hub_files", ())):
        raise BindingError(f"{repo_id}: publication parent inventory incomplete")
    if publication_path not in filenames:
        return None
    return Path(
        hf_hub_download(
            artifact["repo_id"],
            publication_path,
            repo_type="model",
            revision=hub_revision,
            token=token,
        )
    ).read_bytes()


def publish_prepared(
    api: HfApi,
    artifact: dict[str, Any],
    result: dict[str, Any],
    body: bytes,
    *,
    source_revision: str,
    token: str,
) -> dict[str, Any]:
    if artifact.get("binding_mode") == "VERIFY_IMMUTABLE_RELEASE":
        expected_revision = artifact["hub_revision"]
        if result.get("hub_revision_before") != expected_revision:
            raise BindingError(
                f"{artifact['repo_id']}: immutable release changed after preparation"
            )
        result.update(
            {
                "status": "IMMUTABLE_RELEASE_VERIFIED_NO_MUTATION",
                "hub_revision_after": expected_revision,
                "generated_binding_uploaded": False,
                "generated_binding_exact_byte_readback_verified": False,
                "generated_binding_hub_revision": None,
                "preserved_publication": {
                    "status": "UNCHANGED_BY_THIS_INVOCATION",
                    "hub_revision": expected_revision,
                    "sha256": None,
                    "sha256_status": "UNKNOWN_NOT_READ_BY_THIS_PRODUCER",
                },
            }
        )
        return result

    release_id, intended_identity_bytes = _validate_generated_release(result, body)
    intended_publication = json.loads(body)
    hub_revision_before = result["hub_revision_before"]
    publication_path = _generated_binding_path(artifact, release_id)
    if publication_path is None:
        raise BindingError("generated publication requires a destination")
    result["generated_binding_path"] = publication_path
    existing = _read_existing_publication(
        api, artifact, hub_revision_before, token, publication_path
    )
    if existing is not None:
        if existing == body:
            result.update(
                {
                    "status": "PUBLISHED_AND_READBACK_VERIFIED",
                    "hub_revision_after": hub_revision_before,
                    "generated_binding_uploaded": False,
                    "generated_binding_exact_byte_readback_verified": True,
                    "generated_binding_hub_revision": hub_revision_before,
                    "release_identity_readback_verified": True,
                    "publication_differences": [],
                    "preserved_publication": None,
                }
            )
            return result
        try:
            observed = json.loads(existing)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise BindingError(
                f"{artifact['repo_id']}: existing publication.json is unreadable; "
                "refusing to overwrite"
            ) from error
        if not isinstance(observed, dict):
            raise BindingError(
                f"{artifact['repo_id']}: existing publication.json is not an object"
            )
        observed_release_id = observed.get("release_id")
        if observed_release_id != release_id:
            raise BindingError(
                f"{artifact['repo_id']}: release identity conflict "
                f"(existing {observed_release_id or 'UNKNOWN'}, intended {release_id})"
            )
        if _release_identity_bytes(observed) != intended_identity_bytes:
            raise BindingError(
                f"{artifact['repo_id']}: release identity {release_id} "
                "content mismatch"
            )
        result.update(
            {
                "status": "PUBLICATION_LAG",
                "hub_revision_after": hub_revision_before,
                "generated_binding_uploaded": False,
                "generated_binding_exact_byte_readback_verified": False,
                "generated_binding_hub_revision": hub_revision_before,
                "release_identity_readback_verified": True,
                "publication_differences": _publication_differences(
                    observed, intended_publication
                ),
                "preserved_publication": None,
            }
        )
        return result

    # An upload exception can have an ambiguous remote effect. Null means
    # UNKNOWN, not no write. A failed aggregate report cannot prove no effects.
    result.update(
        {
            "generated_binding_uploaded": None,
            "generated_binding_exact_byte_readback_verified": False,
            "generated_binding_hub_revision": None,
            "preserved_publication": None,
        }
    )
    commit = api.upload_file(
        path_or_fileobj=io.BytesIO(body),
        path_in_repo=publication_path,
        repo_id=artifact["repo_id"],
        repo_type="model",
        revision="main",
        parent_commit=result["hub_revision_before"],
        token=token,
        commit_message=(
            f"Bind canonical source {source_revision[:12]} "
            f"release {release_id[:12]}"
        ),
    )
    result["generated_binding_uploaded"] = True
    revision = getattr(commit, "oid", None)
    if not isinstance(revision, str) or FULL_SHA_RE.fullmatch(revision) is None:
        raise BindingError(f"{artifact['repo_id']}: upload returned no exact commit for readback")
    result["generated_binding_hub_revision"] = revision
    downloaded = Path(
        hf_hub_download(
            artifact["repo_id"],
            publication_path,
            repo_type="model",
            revision=revision,
            token=token,
        )
    ).read_bytes()
    if downloaded != body:
        raise BindingError(f"{artifact['repo_id']}: publication readback mismatch")
    result.update(
        {
            "status": "PUBLISHED_AND_READBACK_VERIFIED",
            "hub_revision_after": revision,
            "generated_binding_exact_byte_readback_verified": True,
            "release_identity_readback_verified": True,
            "publication_differences": [],
        }
    )
    return result


def publish_one(
    api: HfApi,
    contract: dict[str, Any],
    artifact: dict[str, Any],
    *,
    source_revision: str,
    publish: bool,
    token: str | None,
    downloader: Callable[..., str] = hf_hub_download,
    requester: Callable[..., dict[str, Any]] = _json_request,
    expected_runtime_source_revision: str | None = None,
    contract_path: Path | None = None,
) -> dict[str, Any]:
    if publish and not token:
        raise BindingError("HF_TOKEN is required when --publish is used")
    result, body = prepare_one(
        api,
        contract,
        artifact,
        source_revision=source_revision,
        token=token,
        downloader=downloader,
        requester=requester,
        expected_runtime_source_revision=expected_runtime_source_revision,
        require_runtime_evidence=publish,
        contract_path=contract_path,
    )
    if not publish:
        return result
    return publish_prepared(
        api,
        artifact,
        result,
        body,
        source_revision=source_revision,
        token=token,
    )


def run(
    *,
    contract_path: Path,
    report_path: Path,
    source_revision: str,
    publish: bool,
    token: str | None,
    api: HfApi | None = None,
    downloader: Callable[..., str] = hf_hub_download,
    requester: Callable[..., dict[str, Any]] = _json_request,
    expected_runtime_source_revision: str | None = None,
) -> dict[str, Any]:
    source_revision = source_revision.strip().lower()
    if FULL_SHA_RE.fullmatch(source_revision) is None:
        raise BindingError("source revision must be an exact 40-character Git SHA")
    if expected_runtime_source_revision is not None:
        expected_runtime_source_revision = (
            expected_runtime_source_revision.strip().lower()
        )
        if not expected_runtime_source_revision:
            expected_runtime_source_revision = None
        elif FULL_SHA_RE.fullmatch(expected_runtime_source_revision) is None:
            raise BindingError(
                "expected runtime source revision must be an exact 40-character Git SHA"
            )
    contract = load_contract(contract_path)
    verify_source_contract(contract, source_revision, contract_path)
    # Check every source before the first provider read/probe, not just upload.
    for artifact in contract["artifacts"]:
        source_evidence(artifact, source_revision)
    api = api or HfApi(token=token)
    if publish and not token:
        raise BindingError("HF_TOKEN is required when --publish is used")

    prepared = [
        prepare_one(
            api,
            contract,
            artifact,
            source_revision=source_revision,
            token=token,
            downloader=downloader,
            requester=requester,
            expected_runtime_source_revision=expected_runtime_source_revision,
            require_runtime_evidence=publish,
            contract_path=contract_path,
        )
        for artifact in contract["artifacts"]
    ]
    results = [result for result, _ in prepared]
    if publish:
        runtime_first = sorted(
            range(len(contract["artifacts"])),
            key=lambda index: (
                contract["artifacts"][index].get("runtime_probe") is None
            ),
        )
        for index in runtime_first:
            artifact = contract["artifacts"][index]
            result, body = prepared[index]
            results[index] = publish_prepared(
                api,
                artifact,
                result,
                body,
                source_revision=source_revision,
                token=token,
            )
    report = {
        "schema": "szl.model-source-binding-report/v2",
        "mode": "PUBLISH" if publish else "DRY_RUN",
        "source_repository": contract["source_repository"],
        "source_revision": source_revision,
        "results": results,
        "status": "VERIFIED_DRY_RUN",
    }
    if publish:
        result_statuses = {result["status"] for result in results}
        immutable_status = "IMMUTABLE_RELEASE_VERIFIED_NO_MUTATION"
        published_status = "PUBLISHED_AND_READBACK_VERIFIED"
        lag_status = "PUBLICATION_LAG"
        if lag_status in result_statuses:
            report["status"] = lag_status
            report["publication_complete"] = False
        elif result_statuses == {immutable_status}:
            report["status"] = "IMMUTABLE_RELEASES_VERIFIED_NO_MUTATION"
        elif result_statuses <= {published_status, immutable_status}:
            report["status"] = "PUBLISHED_AND_IMMUTABLE_RELEASES_VERIFIED"
            report["publication_complete"] = True
        else:
            raise BindingError(
                f"publication ended in unexpected states: {sorted(result_statuses)}"
            )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(canonical_json(report), encoding="utf-8")
    return report


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--source-revision",
        default=os.getenv("GITHUB_SHA", ""),
        help="Exact canonical Git revision. Defaults to GITHUB_SHA.",
    )
    parser.add_argument(
        "--expected-runtime-source-revision",
        help="Optional exact live runtime revision required before publication.",
    )
    parser.add_argument("--publish", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    report = run(
        contract_path=args.contract,
        report_path=args.report,
        source_revision=args.source_revision,
        publish=args.publish,
        token=os.getenv("HF_TOKEN"),
        expected_runtime_source_revision=args.expected_runtime_source_revision,
    )
    print(canonical_json(report), end="")
    return 1 if report.get("status") == "PUBLICATION_LAG" else 0


if __name__ == "__main__":
    raise SystemExit(main())
