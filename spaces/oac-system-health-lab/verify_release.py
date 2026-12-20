"""Bounded local integrity and immutable Git-source verification for OAC Health.

The startup helper proves only local hashes. The release verifier additionally
compares each deployed artifact to an immutable object in the canonical Git
repository; a mutable checkout is never used as the source of truth.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import subprocess
from typing import Any


RELEASE_SCHEMA = "szl.oac-health-space-release/v1"
REPORT_SCHEMA = "szl.oac-health-space-release-verification/v1"
SOURCE_REPOSITORY = "szl-holdings/szl-forge"
SOURCE_DIRECTORY = "clinical-gateway/huggingface/model/oac-system-health-v1"
MODEL_REPOSITORY = "SZLHOLDINGS/oac-system-health-v1"
DATASET_REPOSITORY = "SZLHOLDINGS/oac-clinical-transport-observability-synthetic"
DATASET_SOURCE_DIRECTORY = "clinical-gateway/huggingface/dataset/oac-clinical-transport-observability-synthetic"
DATASET_RECEIPT_SCHEMA = "szl-oac/transport-health-dataset-receipt/v1"
DATASET_SCHEMA_ID = "szl-oac/transport-health-observation/v1"
DATASET_PURPOSE = "synthetic_operational_transport_observability_only"
DATASET_AUTHORITY = "advisory_only_no_ack_release_or_clinical_authority"
DATASET_RECEIPT_PATH = f"{DATASET_SOURCE_DIRECTORY}/dataset_receipt.json"
DATASET_SCHEMA_PATH = f"{DATASET_SOURCE_DIRECTORY}/schema.json"
DATASET_GENERATOR_PATH = "clinical-gateway/tools/train_operational_health_model.py"
DATASET_PROVENANCE_FIELDS = {"dataset_receipt_sha256", "generator_sha256", "schema_sha256"}
ARTIFACT_NAMES = ("oac_operational_health.py", "model.json", "artifact_receipt.json")
V2_SOURCE_REVISION = "56a00821858825f529c40c7322c2f1584608d6e5"
V2_SOURCE_DIRECTORY = "ops-health/v2/ops-health"
V2_HUB_REVISION = "a824a32d91a383d33a1e1e595f11b8362d1b4efa"
V2_ARTIFACTS = {
    "ops_health.py": "b0a64ff3f26ea284b0588de351ed7795a6089203b35fded0e7d82cbd4871aed9",
    "model.json": "b830a5edca271d667ab09b378dd5d3ab505d71a7e3451de8d9ca2bacfeed977c",
    "artifact_receipt.json": "442486a3b451f0ad765aac253830cdc5455bad3a34186b4cf73388cf207056f2",
    "example_input.json": "afa7c8e5081c682877ad489259592951f854ba2558d409fdcf071ba845d4fb63",
}
MAX_MANIFEST_BYTES = 16_384
MAX_ARTIFACT_BYTES = 1_048_576
MAX_JSON_DEPTH = 32
SHA1 = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class ReleaseVerificationError(ValueError):
    """An artifact or source contract failed closed."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _closed(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ReleaseVerificationError(f"{label} fields do not match the closed schema")
    return value


def _hash(value: Any, expression: re.Pattern[str], label: str) -> str:
    if not isinstance(value, str) or expression.fullmatch(value) is None:
        raise ReleaseVerificationError(f"{label} is not an exact lowercase digest")
    return value


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReleaseVerificationError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> None:
    raise ReleaseVerificationError("non-finite JSON constant")


def _integer(value: str) -> int:
    if len(value) > 128:
        raise ReleaseVerificationError("JSON numeric literal limit exceeded")
    return int(value)


def _number(value: str) -> float:
    if len(value) > 128:
        raise ReleaseVerificationError("JSON numeric literal limit exceeded")
    result = float(value)
    if not math.isfinite(result):
        raise ReleaseVerificationError("non-finite JSON number")
    return result


def strict_json(raw: bytes, *, limit: int = MAX_MANIFEST_BYTES) -> Any:
    if not isinstance(raw, bytes) or len(raw) > limit:
        raise ReleaseVerificationError("JSON byte limit exceeded")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_invalid_constant,
            parse_int=_integer,
            parse_float=_number,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ReleaseVerificationError("invalid bounded UTF-8 JSON") from exc
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > MAX_JSON_DEPTH:
            raise ReleaseVerificationError("JSON depth limit exceeded")
        if isinstance(item, dict):
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
    return value


def _regular(path: Path) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise ReleaseVerificationError("required release path unavailable") from exc
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ReleaseVerificationError(
            "release paths may not be links or reparse points"
        )


def _read(path: Path, limit: int) -> bytes:
    _regular(path)
    if not path.is_file():
        raise ReleaseVerificationError("release artifact is not a regular file")
    try:
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
    except OSError as exc:
        raise ReleaseVerificationError(
            "unable to read bounded release artifact"
        ) from exc
    if len(raw) > limit:
        raise ReleaseVerificationError("release artifact byte limit exceeded")
    return raw


def validate_manifest(value: Any) -> dict[str, Any]:
    manifest = _closed(
        value,
        {"schema", "artifact_source", "hub_model", "hub_dataset", "dataset_provenance", "artifacts"},
        "release",
    )
    if manifest["schema"] != RELEASE_SCHEMA:
        raise ReleaseVerificationError("release schema mismatch")
    source = _closed(
        manifest["artifact_source"],
        {"repository", "revision", "directory"},
        "artifact_source",
    )
    if (
        source["repository"] != SOURCE_REPOSITORY
        or source["directory"] != SOURCE_DIRECTORY
    ):
        raise ReleaseVerificationError(
            "artifact source is not the canonical repository and directory"
        )
    _hash(source["revision"], SHA1, "artifact source revision")
    for field, repo_id in (
        ("hub_model", MODEL_REPOSITORY),
        ("hub_dataset", DATASET_REPOSITORY),
    ):
        pin = _closed(manifest[field], {"repo_id", "revision"}, field)
        if pin["repo_id"] != repo_id:
            raise ReleaseVerificationError(f"{field} repository mismatch")
        _hash(pin["revision"], SHA1, f"{field} revision")
    provenance = _closed(
        manifest["dataset_provenance"], DATASET_PROVENANCE_FIELDS, "dataset_provenance"
    )
    for name in sorted(DATASET_PROVENANCE_FIELDS):
        _hash(provenance[name], SHA256, f"dataset provenance {name}")
    artifacts = _closed(manifest["artifacts"], set(ARTIFACT_NAMES), "artifacts")
    for name in ARTIFACT_NAMES:
        _hash(artifacts[name], SHA256, f"artifact {name}")
    # Return a detached value, not a caller-owned mutable mapping.
    return json.loads(json.dumps(manifest))


def load_manifest(space_root: Path) -> dict[str, Any]:
    root = Path(space_root).absolute()
    _regular(root)
    return validate_manifest(
        strict_json(_read(root / "release.json", MAX_MANIFEST_BYTES))
    )


def verify_local_artifacts(
    space_root: Path, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Verify local artifacts and the model receipt's provenance bindings."""
    root = Path(space_root).absolute()
    release = load_manifest(root) if manifest is None else validate_manifest(manifest)
    _regular(root)
    _regular(root / "artifacts")
    if not (root / "artifacts").is_dir():
        raise ReleaseVerificationError("artifact directory is unavailable")
    evidence = {}
    raw_artifacts = {}
    for name in ARTIFACT_NAMES:
        raw = _read(root / "artifacts" / name, MAX_ARTIFACT_BYTES)
        observed = hashlib.sha256(raw).hexdigest()
        if observed != release["artifacts"][name]:
            raise ReleaseVerificationError(f"local artifact hash mismatch: {name}")
        raw_artifacts[name] = raw
        evidence[name] = {
            "sha256": observed,
            "bytes": len(raw),
            "local_hash_matched": True,
        }
    receipt = strict_json(raw_artifacts["artifact_receipt.json"], limit=16_384)
    if not isinstance(receipt, dict):
        raise ReleaseVerificationError("model receipt is not an object")
    if (
        receipt.get("schema") != "szl-oac/transport-health-artifact-receipt/v1"
        or receipt.get("kernel_sha256") != release["artifacts"]["oac_operational_health.py"]
        or receipt.get("model_sha256") != release["artifacts"]["model.json"]
        or receipt.get("dataset_receipt_sha256")
        != release["dataset_provenance"]["dataset_receipt_sha256"]
        or receipt.get("generator_sha256")
        != release["dataset_provenance"]["generator_sha256"]
    ):
        raise ReleaseVerificationError("model receipt provenance binding mismatch")
    return {
        "complete": True,
        "status": "PASS",
        "scope": "LOCAL_HASHES_AND_RECEIPT_PROVENANCE",
        "artifacts": evidence,
        "model_receipt": receipt,
    }


def _git(repository_root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository_root), *arguments],
            check=False,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReleaseVerificationError("immutable Git source read unavailable") from exc
    if result.returncode != 0:
        raise ReleaseVerificationError("immutable Git source object unavailable")
    return result.stdout


def _immutable_blob(
    repository_root: Path, revision: str, source_path: str, expected_hash: str
) -> tuple[bytes, int]:
    object_name = f"{revision}:{source_path}"
    try:
        size = int(_git(repository_root, "cat-file", "-s", object_name).strip())
    except ValueError as exc:
        raise ReleaseVerificationError("invalid immutable provenance object size") from exc
    if not 0 < size <= MAX_ARTIFACT_BYTES:
        raise ReleaseVerificationError("immutable provenance byte limit exceeded")
    raw = _git(repository_root, "show", object_name)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ReleaseVerificationError(
            f"immutable Git provenance mismatch: {source_path}"
        )
    return raw, size


def _verify_dataset_provenance(
    repository_root: Path,
    manifest: dict[str, Any],
    model_receipt: dict[str, Any],
) -> dict[str, Any]:
    provenance = manifest["dataset_provenance"]
    if (
        model_receipt.get("dataset_receipt_sha256")
        != provenance["dataset_receipt_sha256"]
        or model_receipt.get("generator_sha256")
        != provenance["generator_sha256"]
    ):
        raise ReleaseVerificationError("model receipt provenance does not match manifest")

    receipt_raw, receipt_size = _immutable_blob(
        repository_root,
        manifest["artifact_source"]["revision"],
        DATASET_RECEIPT_PATH,
        provenance["dataset_receipt_sha256"],
    )
    schema_raw, schema_size = _immutable_blob(
        repository_root,
        manifest["artifact_source"]["revision"],
        DATASET_SCHEMA_PATH,
        provenance["schema_sha256"],
    )
    generator_raw, generator_size = _immutable_blob(
        repository_root,
        manifest["artifact_source"]["revision"],
        DATASET_GENERATOR_PATH,
        provenance["generator_sha256"],
    )

    receipt = _closed(
        strict_json(receipt_raw, limit=MAX_MANIFEST_BYTES),
        {
            "authority",
            "contains_clinical_results",
            "contains_phi",
            "files",
            "generated_data",
            "generator_sha256",
            "purpose",
            "schema",
            "schema_sha256",
            "seed",
            "split_rows",
        },
        "dataset receipt",
    )
    if (
        receipt["schema"] != DATASET_RECEIPT_SCHEMA
        or receipt["purpose"] != DATASET_PURPOSE
        or receipt["authority"] != DATASET_AUTHORITY
        or receipt["generated_data"] != "synthetic_only"
        or type(receipt["contains_phi"]) is not bool
        or receipt["contains_phi"] is not False
        or type(receipt["contains_clinical_results"]) is not bool
        or receipt["contains_clinical_results"] is not False
        or receipt["generator_sha256"] != provenance["generator_sha256"]
        or receipt["schema_sha256"] != provenance["schema_sha256"]
        or receipt["split_rows"] != {"test": 240, "train": 768, "validation": 192}
    ):
        raise ReleaseVerificationError("dataset receipt semantics or provenance mismatch")
    files = _closed(
        receipt["files"],
        {"data/test.jsonl", "data/train.jsonl", "data/validation.jsonl"},
        "dataset receipt files",
    )
    for name, value in files.items():
        _hash(value, SHA256, f"dataset receipt file {name}")

    schema = strict_json(schema_raw, limit=MAX_MANIFEST_BYTES)
    if (
        not isinstance(schema, dict)
        or schema.get("$id") != DATASET_SCHEMA_ID
        or schema.get("additionalProperties") is not False
        or schema.get("type") != "object"
    ):
        raise ReleaseVerificationError("dataset schema provenance mismatch")

    return {
        "dataset_receipt": {
            "sha256": provenance["dataset_receipt_sha256"],
            "bytes": receipt_size,
            "source_path": DATASET_RECEIPT_PATH,
            "immutable_git_blob_matched": True,
            "schema": receipt["schema"],
            "generated_data": receipt["generated_data"],
            "contains_phi": receipt["contains_phi"],
            "contains_clinical_results": receipt["contains_clinical_results"],
            "split_rows": receipt["split_rows"],
        },
        "schema": {
            "sha256": provenance["schema_sha256"],
            "bytes": schema_size,
            "source_path": DATASET_SCHEMA_PATH,
            "immutable_git_blob_matched": True,
            "schema_id": schema["$id"],
        },
        "generator": {
            "sha256": provenance["generator_sha256"],
            "bytes": generator_size,
            "source_path": DATASET_GENERATOR_PATH,
            "immutable_git_blob_matched": True,
        },
    }


def verify_release(space_root: Path, repository_root: Path) -> dict[str, Any]:
    manifest = load_manifest(space_root)
    local = verify_local_artifacts(space_root, manifest)
    remote = (
        _git(repository_root, "config", "--get", "remote.origin.url")
        .decode("utf-8")
        .strip()
    )
    if remote not in {
        "https://github.com/szl-holdings/szl-forge.git",
        "https://github.com/szl-holdings/szl-forge",
        "git@github.com:szl-holdings/szl-forge.git",
        "ssh://git@github.com/szl-holdings/szl-forge.git",
    }:
        raise ReleaseVerificationError(
            "Git origin is not the canonical source repository"
        )
    revision = manifest["artifact_source"]["revision"]
    observed_revision = _git(
        repository_root, "rev-parse", "--verify", f"{revision}^{{commit}}"
    )
    if observed_revision.decode("ascii").strip() != revision:
        raise ReleaseVerificationError("immutable source revision mismatch")
    dataset_provenance = _verify_dataset_provenance(
        repository_root, manifest, local["model_receipt"]
    )

    for name in ARTIFACT_NAMES:
        object_name = f"{revision}:{SOURCE_DIRECTORY}/{name}"
        try:
            size = int(_git(repository_root, "cat-file", "-s", object_name).strip())
        except ValueError as exc:
            raise ReleaseVerificationError("invalid immutable artifact size") from exc
        if not 0 < size <= MAX_ARTIFACT_BYTES:
            raise ReleaseVerificationError("immutable artifact byte limit exceeded")
        canonical = _git(repository_root, "show", object_name)
        if (
            len(canonical) != size
            or hashlib.sha256(canonical).hexdigest() != manifest["artifacts"][name]
        ):
            raise ReleaseVerificationError(f"immutable Git artifact mismatch: {name}")
        local["artifacts"][name]["immutable_git_blob_matched"] = True
        local["artifacts"][name]["source_path"] = f"{SOURCE_DIRECTORY}/{name}"
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": utc_now(),
        "complete": True,
        "status": "PASS",
        "scope": "IMMUTABLE_GIT_ARTIFACT_AND_DATASET_PROVENANCE_PARITY",
        "artifact_source": manifest["artifact_source"],
        "hub_model": manifest["hub_model"],
        "hub_dataset": manifest["hub_dataset"],
        "dataset_provenance": dataset_provenance,
        "artifacts": local["artifacts"],
        "source_parity_count": len(ARTIFACT_NAMES),
        "provenance_parity_count": 3,
        "provider_parity_claimed": False,
        "training_performed": False,
        "clinical_use_authorized": False,
        "receipt_minted": False,
    }


def verify_v2_release(space_root: Path, repository_root: Path) -> dict[str, Any]:
    """Verify the separate synthetic v2 package against literal Git blobs.

    This does not turn a Hub model listing into runtime or quality evidence.
    The Hub revision is a closed release pin; provider readback is a separate
    publication observation.
    """
    root = Path(space_root).absolute()
    _regular(root)
    manifest = strict_json(_read(root / "release_v2.json", MAX_MANIFEST_BYTES))
    expected = {
        "schema": "szl.oac-health-space-release/v2",
        "artifact_source": {
            "repository": SOURCE_REPOSITORY,
            "revision": V2_SOURCE_REVISION,
            "directory": V2_SOURCE_DIRECTORY,
        },
        "hub_model": {
            "repo_id": "SZLHOLDINGS/oac-ops-health-v2",
            "revision": V2_HUB_REVISION,
        },
        "artifacts": V2_ARTIFACTS,
        "synthetic_training_data": True,
        "clinical_use_authorized": False,
        "production_promotion_allowed": False,
    }
    if manifest != expected or any(
        type(manifest.get(key)) is not bool
        for key in (
            "synthetic_training_data",
            "clinical_use_authorized",
            "production_promotion_allowed",
        )
    ):
        raise ReleaseVerificationError("v2 release pin or closed schema mismatch")
    artifact_dir = root / "artifacts" / "v2"
    _regular(artifact_dir)
    if not artifact_dir.is_dir():
        raise ReleaseVerificationError("v2 artifact directory unavailable")
    remote = (
        _git(repository_root, "config", "--get", "remote.origin.url")
        .decode("utf-8")
        .strip()
    )
    if remote not in {
        "https://github.com/szl-holdings/szl-forge.git",
        "https://github.com/szl-holdings/szl-forge",
        "git@github.com:szl-holdings/szl-forge.git",
        "ssh://git@github.com/szl-holdings/szl-forge.git",
    }:
        raise ReleaseVerificationError("v2 Git origin is not canonical")
    resolved = _git(
        repository_root, "rev-parse", "--verify", f"{V2_SOURCE_REVISION}^{{commit}}"
    ).decode("ascii").strip()
    if resolved != V2_SOURCE_REVISION:
        raise ReleaseVerificationError("v2 immutable source revision mismatch")
    evidence = {}
    for name, expected_hash in V2_ARTIFACTS.items():
        local = _read(artifact_dir / name, MAX_ARTIFACT_BYTES)
        if hashlib.sha256(local).hexdigest() != expected_hash:
            raise ReleaseVerificationError(f"v2 local artifact hash mismatch: {name}")
        source_path = f"{V2_SOURCE_DIRECTORY}/{name}"
        object_name = f"{V2_SOURCE_REVISION}:{source_path}"
        try:
            size = int(_git(repository_root, "cat-file", "-s", object_name).strip())
        except ValueError as exc:
            raise ReleaseVerificationError("invalid v2 immutable artifact size") from exc
        if not 0 < size <= MAX_ARTIFACT_BYTES:
            raise ReleaseVerificationError("v2 immutable artifact byte limit exceeded")
        immutable = _git(repository_root, "show", object_name)
        if len(immutable) != size or immutable != local:
            raise ReleaseVerificationError(f"v2 immutable Git artifact mismatch: {name}")
        evidence[name] = {
            "sha256": expected_hash,
            "bytes": size,
            "local_hash_matched": True,
            "immutable_git_blob_matched": True,
            "source_path": source_path,
        }
    receipt = strict_json(_read(artifact_dir / "artifact_receipt.json", 16384))
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "szl-oac/ops-health-artifact-receipt/v2"
        or receipt.get("kernel_sha256") != V2_ARTIFACTS["ops_health.py"]
        or receipt.get("model_sha256") != V2_ARTIFACTS["model.json"]
    ):
        raise ReleaseVerificationError("v2 receipt does not bind the pinned kernel/model")
    return {
        "schema": "szl.oac-health-space-release-verification/v2",
        "generated_at": utc_now(),
        "complete": True,
        "status": "PASS",
        "scope": "IMMUTABLE_GIT_ARTIFACT_PARITY",
        "artifact_source": manifest["artifact_source"],
        "hub_model": manifest["hub_model"],
        "artifacts": evidence,
        "source_parity_count": len(V2_ARTIFACTS),
        "provider_parity_claimed": False,
        "training_performed": False,
        "clinical_use_authorized": False,
        "production_promotion_allowed": False,
        "receipt_minted": False,
    }


def write_report(output: Path, report: dict[str, Any]) -> None:
    """An existing receipt is never overwritten."""
    with Path(output).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(
            report,
            handle,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space-root", type=Path, default=Path(__file__).parent)
    parser.add_argument(
        "--repository-root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = verify_release(args.space_root, args.repository_root)
        report["v2_release"] = verify_v2_release(
            args.space_root, args.repository_root
        )
    except ReleaseVerificationError as exc:
        report = {
            "schema": REPORT_SCHEMA,
            "generated_at": utc_now(),
            "complete": False,
            "status": "FAIL",
            "failure": str(exc),
            "receipt_minted": False,
            "training_performed": False,
            "clinical_use_authorized": False,
        }
    write_report(args.output, report)
    print(
        json.dumps(
            {"complete": report["complete"], "status": report["status"]}, sort_keys=True
        )
    )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
