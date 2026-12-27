# SPDX-License-Identifier: Apache-2.0
"""Verified checkpoint manifests for resume (FORGE-02).

A checkpoint directory name is not evidence. Resume selects the checkpoint named
by the committed pointer only after every recorded file hash matches. The
manifest is written to a staging file and the pointer is replaced only after
the manifest bytes are complete.

Resume also needs identity and state. A checkpoint is resumable only by the job
and recipe that wrote it, only when its directory name, manifest step and
``trainer_state.global_step`` agree, and only when the optimizer, scheduler and
RNG state are present. Transformers continues with a fresh optimizer when those
files are missing, which is a different run rather than a resumed one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

SCHEMA = "szl.forge.checkpoint-manifest/v1"
POINTER = "resume-checkpoint.json"
MANIFEST = "checkpoint-manifest.json"
CHECKPOINT_NAME = re.compile(r"checkpoint-(0|[1-9][0-9]*)\Z")
WEIGHTS = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
)
REQUIRED_STATE = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
# These lanes run one process, which restores only this file. Transformers
# continues without RNG state when it is absent.
RNG_STATE = "rng_state.pth"
# Settings that do not change what is trained: labels, destinations, save
# cadence, resume choice and file paths (contents are bound by digest). Any key
# not listed here, including an unknown one, is part of the recipe.
NON_RECIPE_KEYS = frozenset(
    {
        "admission",
        "holdout_jsonl",
        "local_only",
        "log_repo_id",
        "name",
        "notes",
        "out",
        "repo_id",
        "resume_from_checkpoint",
        "save_steps",
        "save_strategy",
        "save_total_limit",
        "target_repo",
        "train_jsonl",
        "wave",
    }
)
IDENTITY_KEYS = (
    "student_id",
    "student_revision",
    "dataset_id",
    "dataset_revision",
    "corpus_sha256",
    "holdout_sha256",
)


def _unique(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("DUPLICATE_JSON_KEY")
    return dict(pairs)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def resume_identity(decision: dict, effective: dict) -> str:
    """Digest of the admitted recipe and the exact model and data it trains on.

    *effective* holds the values the trainer will use, after defaults and type
    conversion, plus the precision chosen for this GPU. They replace the raw
    config values, so ``3`` and ``3.0`` or an omitted default are one recipe.
    """
    config = decision.get("config")
    if not isinstance(config, dict):
        raise ValueError("RESUME_IDENTITY_CONFIG_MISSING")
    identity = {key: decision.get(key) for key in IDENTITY_KEYS}
    identity["config"] = {
        k: v for k, v in {**config, **effective}.items() if k not in NON_RECIPE_KEYS
    }
    data = json.dumps(identity, sort_keys=True, default=str, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def state_problem(checkpoint: Path, step: object) -> str | None:
    """Return why a checkpoint cannot be resumed, or None when it can."""
    match = CHECKPOINT_NAME.match(checkpoint.name)
    if match is None:
        return "CHECKPOINT_NAME_INVALID"
    if type(step) is not int or step < 1 or int(match.group(1)) != step:
        return "CHECKPOINT_STEP_MISMATCH"
    if not any((checkpoint / name).is_file() for name in WEIGHTS):
        return "CHECKPOINT_WEIGHTS_MISSING"
    if any(not (checkpoint / name).is_file() for name in REQUIRED_STATE):
        return "CHECKPOINT_STATE_MISSING"
    if not (checkpoint / RNG_STATE).is_file():
        return "CHECKPOINT_RNG_STATE_MISSING"
    try:
        state = _read_json(checkpoint / "trainer_state.json")
    except (OSError, ValueError):
        return "CHECKPOINT_TRAINER_STATE_UNREADABLE"
    recorded = state.get("global_step") if isinstance(state, dict) else None
    if type(recorded) is not int or recorded != step:
        return "CHECKPOINT_STEP_MISMATCH"
    return None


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
        if path.is_file() and path != checkpoint / MANIFEST:
            rel = path.relative_to(checkpoint).as_posix()
            records[rel] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    return records


def commit_manifest(checkpoint: Path, fields: dict) -> str:
    """Write the manifest inside the checkpoint, then atomically publish the pointer."""
    checkpoint = Path(checkpoint)
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("CHECKPOINT_NOT_DIRECTORY")
    problem = state_problem(checkpoint, fields["step"])
    if problem is None and fields.get("fp16") and not (checkpoint / "scaler.pt").is_file():
        problem = "CHECKPOINT_SCALER_MISSING"
    if problem is not None:
        raise ValueError(problem)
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
        manifest = _read_json(manifest_path)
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
    problem = state_problem(checkpoint, manifest.get("step"))
    if problem is not None:
        return False, problem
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
        doc = _read_json(pointer)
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


def track_checkpoints(trainer, out: Path, *, job_id: str, recipe_sha256: str, parent: Path | None) -> None:
    """Commit a manifest after every save, each naming the checkpoint before it."""
    from transformers import TrainerCallback

    previous = None if parent is None else _sha256(Path(parent) / MANIFEST)

    class CheckpointManifestCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            nonlocal previous
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if checkpoint.is_dir() and not checkpoint.is_symlink():
                previous = commit_manifest(
                    checkpoint,
                    {
                        "step": int(state.global_step),
                        "job_id": job_id,
                        "recipe_sha256": recipe_sha256,
                        "fp16": bool(args.fp16),
                        "parent_checkpoint_sha256": previous,
                    },
                )
            return control

    trainer.add_callback(CheckpointManifestCallback())
