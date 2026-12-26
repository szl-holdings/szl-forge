# SPDX-License-Identifier: Apache-2.0
"""Verified checkpoint manifests for resume (FORGE-02).

A checkpoint directory name is not evidence. Resume selects the checkpoint named
by the committed pointer only after every recorded file hash matches. The
manifest is written to a staging file and the pointer is replaced only after
the manifest bytes are complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

SCHEMA = "szl.forge.checkpoint-manifest/v1"
POINTER = "resume-checkpoint.json"
MANIFEST = "checkpoint-manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_records(checkpoint: Path) -> dict:
    records = {}
    for path in sorted(checkpoint.rglob("*")):
        if path.is_symlink():
            raise ValueError("CHECKPOINT_SYMLINK")
        if path.is_file() and path.name != MANIFEST:
            rel = path.relative_to(checkpoint).as_posix()
            records[rel] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    return records


def commit_manifest(checkpoint: Path, fields: dict) -> str:
    """Write the manifest inside the checkpoint, then atomically publish the pointer."""
    checkpoint = Path(checkpoint)
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("CHECKPOINT_NOT_DIRECTORY")
    manifest = {
        "schema": SCHEMA,
        "checkpoint": checkpoint.name,
        "step": fields["step"],
        "job_id": fields["job_id"],
        "recipe_sha256": fields["recipe_sha256"],
        "parent_checkpoint_sha256": fields.get("parent_checkpoint_sha256"),
        "files": file_records(checkpoint),
    }
    data = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    target = checkpoint / MANIFEST
    fd, staged_name = tempfile.mkstemp(dir=checkpoint, prefix=".manifest-", suffix=".tmp")
    staged = Path(staged_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    pointer = {
        "schema": "szl.forge.checkpoint-pointer/v1",
        "checkpoint": checkpoint.name,
        "manifest_sha256": digest,
    }
    pdata = (json.dumps(pointer, indent=2, sort_keys=True) + "\n").encode()
    out = checkpoint.parent
    fd, staged_name = tempfile.mkstemp(dir=out, prefix=".pointer-", suffix=".tmp")
    staged = Path(staged_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(pdata)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, out / POINTER)
    finally:
        staged.unlink(missing_ok=True)
    return digest


def verify_checkpoint(checkpoint: Path, *, job_id: str | None = None, recipe_sha256: str | None = None) -> tuple[bool, str]:
    checkpoint = Path(checkpoint)
    if checkpoint.is_symlink():
        return False, "CHECKPOINT_SYMLINK"
    manifest_path = checkpoint / MANIFEST
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return False, "CHECKPOINT_MANIFEST_MISSING"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "CHECKPOINT_MANIFEST_UNREADABLE"
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        return False, "CHECKPOINT_MANIFEST_SCHEMA"
    if manifest.get("checkpoint") != checkpoint.name:
        return False, "CHECKPOINT_NAME_MISMATCH"
    if job_id is not None and manifest.get("job_id") != job_id:
        return False, "CHECKPOINT_JOB_MISMATCH"
    if recipe_sha256 is not None and manifest.get("recipe_sha256") != recipe_sha256:
        return False, "CHECKPOINT_RECIPE_MISMATCH"
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False, "CHECKPOINT_FILES_MISSING"
    try:
        actual = file_records(checkpoint)
    except ValueError as exc:
        return False, str(exc)
    if set(actual) != set(files):
        return False, "CHECKPOINT_FILE_SET_MISMATCH"
    for name, record in files.items():
        if not isinstance(record, dict) or actual[name] != {"bytes": record.get("bytes"), "sha256": record.get("sha256")}:
            return False, "CHECKPOINT_BYTES_MISMATCH"
    return True, "VERIFIED"


def select_verified_resume(out: Path, *, job_id: str | None = None, recipe_sha256: str | None = None) -> tuple[Path | None, str]:
    out = Path(out)
    pointer = out / POINTER
    if pointer.is_symlink():
        return None, "CHECKPOINT_POINTER_SYMLINK"
    if not pointer.is_file():
        if any(out.glob("checkpoint-*")):
            return None, "CHECKPOINT_MANIFEST_MISSING"
        return None, "NO_CHECKPOINT"
    try:
        doc = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "CHECKPOINT_POINTER_UNREADABLE"
    name = doc.get("checkpoint") if isinstance(doc, dict) else None
    if not isinstance(name, str) or "/" in name or name in (".", ".."):
        return None, "CHECKPOINT_POINTER_INVALID"
    checkpoint = out / name
    manifest_path = checkpoint / MANIFEST
    if manifest_path.is_file() and not manifest_path.is_symlink():
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if digest != doc.get("manifest_sha256"):
            return None, "CHECKPOINT_POINTER_DIGEST_MISMATCH"
    ok, reason = verify_checkpoint(checkpoint, job_id=job_id, recipe_sha256=recipe_sha256)
    if not ok:
        return None, reason
    return checkpoint, "VERIFIED"
