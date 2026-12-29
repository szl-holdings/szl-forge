# SPDX-License-Identifier: Apache-2.0
"""Per-model readiness queue built from a supplied inventory snapshot.

The queue classifies what each repository actually contains and says, for every
row, whether training could ever be scheduled for it and the single next action.
It schedules nothing and authorizes nothing: ``training_authorized`` is always
false here.

No inventory is embedded. Without a supplied snapshot the result is UNAVAILABLE;
the list of models is never invented. Declared labels from
``scripts/generate_estate_manifest.py`` (``classify_model``) are accepted as
input and kept separate from the file-presence role computed here.
"""
from __future__ import annotations

import hashlib
import json
import re

SCHEMA = "szl.forge.readiness-queue/v1"
SNAPSHOT_SCHEMA = "szl.forge.model-inventory-snapshot/v1"
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
SHA40 = re.compile(r"[0-9a-f]{40}\Z")
STAMP = re.compile(r"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ\Z")

ROLES = ("TRAINED_ARTIFACT_CANDIDATE", "ADAPTER", "MIXED_ARTIFACT", "QUANTIZED_DERIVATIVE",
         "NUMERIC_ARCHIVE", "NON_MODEL_ARTIFACT", "UNRESOLVED_ROLE")
# Labels classify_model may already have assigned. They are declarations, not measurements.
DECLARED_NON_MODEL = ("SOFTWARE_OR_SPEC_MIRROR", "SYNTHETIC_FIXTURE_OR_PLACEHOLDER")
DECLARED_QUANTIZED = ("QUANTIZED_DERIVATIVE",)

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
QUANTIZED_SUFFIXES = (".gguf", ".ggml")
NUMERIC_SUFFIXES = (".npz", ".npy")
# Files that end in a weight suffix but are trainer by-products, not model weights.
NOT_WEIGHTS = ("training_args.bin", "optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt")
ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")

NEXT_ACTIONS = {
    "CANDIDATE": "Prepare a preflight record for this exact revision. Nothing is scheduled by "
                 "this queue.",
    "ADAPTER_WITH_BASE": "Prepare a preflight record that pins this adapter and its base "
                         "revision. Nothing is scheduled by this queue.",
    "ADAPTER_BASE_UNRESOLVED": "Record the adapter's base model as a repository id and a "
                               "40-hex revision.",
    "MIXED": "Split the roles: record which files are the release artifact and which are "
             "derivatives or adapters.",
    "QUANTIZED": "Bind this derivative to the exact source revision it was converted from. "
                 "Do not train it.",
    "NUMERIC": "Record what the arrays are and which program reads them. This is not a "
               "trainable model.",
    "NON_MODEL": "No training applies. Keep the source owner recorded for this artifact.",
    "WEIGHTS_WITHOUT_CONFIG": "Add or locate the model config for these weights before any "
                              "role is assigned.",
    "FILE_METADATA_UNAVAILABLE": "Read the file listing for this exact revision.",
    "NO_RECOGNIZED_FILES": "No training applies. Confirm what this repository is for.",
}


class QueueError(ValueError):
    """The inventory snapshot is malformed. No queue is produced from it."""


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)
            + "\n").encode("utf-8")


def _sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False)
                          .encode("ascii")).hexdigest()


def classify_files(files, declared=None):
    """Return ``(role, reason)`` from a file listing. ``files`` is None when unreadable."""
    if declared in DECLARED_NON_MODEL:
        return "NON_MODEL_ARTIFACT", "NON_MODEL"
    if files is None:
        return "UNRESOLVED_ROLE", "FILE_METADATA_UNAVAILABLE"
    names = [path.rsplit("/", 1)[-1].lower() for path in files]
    has_adapter = "adapter_config.json" in names and any(n in ADAPTER_WEIGHTS for n in names)
    kinds = set()
    if has_adapter:
        kinds.add("adapter")
    if any(n.endswith(QUANTIZED_SUFFIXES) for n in names):
        kinds.add("quantized")
    if any(n.endswith(NUMERIC_SUFFIXES) for n in names):
        kinds.add("numeric")
    if any(n.endswith(WEIGHT_SUFFIXES) and n not in NOT_WEIGHTS and n not in ADAPTER_WEIGHTS
           for n in names):
        kinds.add("weights")
    if len(kinds) > 1:
        return "MIXED_ARTIFACT", "MIXED"
    if kinds == {"adapter"}:
        return "ADAPTER", "ADAPTER"
    if kinds == {"quantized"} or (not kinds and declared in DECLARED_QUANTIZED):
        return "QUANTIZED_DERIVATIVE", "QUANTIZED"
    if kinds == {"numeric"}:
        return "NUMERIC_ARCHIVE", "NUMERIC"
    if kinds == {"weights"}:
        if "config.json" in names:
            return "TRAINED_ARTIFACT_CANDIDATE", "CANDIDATE"
        return "UNRESOLVED_ROLE", "WEIGHTS_WITHOUT_CONFIG"
    return "NON_MODEL_ARTIFACT", "NO_RECOGNIZED_FILES"


def _row(item):
    keys = {"repo_id", "revision", "visibility", "files", "declared_classification", "base_model"}
    if not isinstance(item, dict) or set(item) != keys:
        raise QueueError("inventory row has unexpected or missing keys")
    if not isinstance(item["repo_id"], str) or not REPO_ID.fullmatch(item["repo_id"]):
        raise QueueError("invalid repository id")
    if not isinstance(item["revision"], str) or not SHA40.fullmatch(item["revision"]):
        raise QueueError("revision must be an immutable 40-hex commit")
    if item["visibility"] not in ("public", "private"):
        raise QueueError("invalid visibility")
    declared = item["declared_classification"]
    if declared is not None and (not isinstance(declared, str) or not declared):
        raise QueueError("invalid declared classification")
    files = item["files"]
    paths = None
    total = None
    if files is not None:
        if not isinstance(files, list) or len(files) > 100_000:
            raise QueueError("invalid file listing")
        paths, total = [], 0
        for entry in files:
            if (not isinstance(entry, dict) or set(entry) != {"path", "bytes"}
                    or not isinstance(entry["path"], str) or not entry["path"]
                    or type(entry["bytes"]) is not int or entry["bytes"] < 0):
                raise QueueError("invalid file entry")
            paths.append(entry["path"])
            total += entry["bytes"]
        if len(paths) != len(set(paths)):
            raise QueueError("duplicate file path")
    base = item["base_model"]
    base_ok = (isinstance(base, dict) and set(base) == {"repo_id", "revision"}
               and isinstance(base["repo_id"], str) and bool(REPO_ID.fullmatch(base["repo_id"]))
               and isinstance(base["revision"], str) and bool(SHA40.fullmatch(base["revision"])))
    if base is not None and not isinstance(base, dict):
        raise QueueError("invalid base model reference")

    role, reason = classify_files(paths, declared)
    schedulable = role == "TRAINED_ARTIFACT_CANDIDATE" or (role == "ADAPTER" and base_ok)
    if role == "ADAPTER":
        reason = "ADAPTER_WITH_BASE" if base_ok else "ADAPTER_BASE_UNRESOLVED"
    return {
        "repo_id": item["repo_id"],
        "revision": item["revision"],
        "visibility": item["visibility"],
        "declared_classification": declared,
        "role": role,
        "role_basis": "DECLARED" if declared in DECLARED_NON_MODEL or (
                          role == "QUANTIZED_DERIVATIVE" and not any(
                              p.lower().endswith(QUANTIZED_SUFFIXES) for p in paths))
                      else ("FILE_PRESENCE" if paths is not None else "UNAVAILABLE"),
        "files": len(paths) if paths is not None else None,
        "bytes": total,
        "base_model": {"repo_id": base["repo_id"], "revision": base["revision"]} if base_ok else None,
        "training_schedulable": schedulable,
        "training_authorized": False,
        "next_action": {"code": reason, "text": NEXT_ACTIONS[reason]},
    }


def build(snapshot):
    """Build the queue. ``snapshot`` is None when no authorized inventory was supplied."""
    if snapshot is None:
        return {"schema": SCHEMA, "status": "UNAVAILABLE", "reason": "NO_INVENTORY_SNAPSHOT",
                "next_action": {"code": "SUPPLY_INVENTORY_SNAPSHOT",
                                "text": "Capture an authorized model listing with exact "
                                        "revisions and file listings, then rebuild."},
                "observed_at": None, "source_snapshot_sha256": None, "counts": {}, "rows": []}
    keys = {"schema", "observed_at", "source", "models"}
    if (not isinstance(snapshot, dict) or set(snapshot) != keys
            or snapshot["schema"] != SNAPSHOT_SCHEMA
            or not isinstance(snapshot["observed_at"], str)
            or not STAMP.fullmatch(snapshot["observed_at"])
            or not isinstance(snapshot["source"], str) or not snapshot["source"]
            or not isinstance(snapshot["models"], list)):
        raise QueueError("invalid inventory snapshot")
    rows = [_row(item) for item in snapshot["models"]]
    identities = [(row["repo_id"].casefold(), row["revision"]) for row in rows]
    if len(identities) != len(set(identities)):
        raise QueueError("duplicate repository revision in snapshot")
    rows.sort(key=lambda row: (row["repo_id"].casefold(), row["revision"]))
    counts = {role: sum(row["role"] == role for row in rows) for role in ROLES}
    return {"schema": SCHEMA, "status": "BUILT", "reason": None, "next_action": None,
            "observed_at": snapshot["observed_at"], "source_snapshot_sha256": _sha(snapshot),
            "counts": counts, "rows": rows}


def project_public(queue):
    """Public projection: private rows are counted by role and never named."""
    if not isinstance(queue, dict) or queue.get("schema") != SCHEMA:
        raise QueueError("not a readiness queue")
    public = [row for row in queue["rows"] if row["visibility"] == "public"]
    private = [row for row in queue["rows"] if row["visibility"] != "public"]
    known = {row["repo_id"].casefold() for row in public}
    out = dict(queue)
    # A base model is named only if this snapshot itself lists it as public.
    out["rows"] = [dict(row, base_model=row["base_model"] if row["base_model"] is None
                        or row["base_model"]["repo_id"].casefold() in known else "WITHHELD")
                   for row in public]
    out["counts"] = {role: sum(row["role"] == role for row in public) for role in ROLES} \
        if queue["status"] == "BUILT" else {}
    out["withheld"] = {"private_rows": len(private),
                       "private_by_role": {role: sum(row["role"] == role for row in private)
                                           for role in ROLES if any(r["role"] == role
                                                                    for r in private)}}
    return out
