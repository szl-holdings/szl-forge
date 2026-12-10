""""Fail-closed lineage registry for the SZL forge frontier adapter ladder.

Evaluation-only bookkeeping for adapter rungs r1..r43 and pending children.
Every entry is validated against szl.forge.lineage/v1 and fails closed with a
reason code. Scores are only ever asserted together with a sha-receipted eval
artifact; entries whose numbers are ledger-cited but not sha-receipted here
carry null scores and cite the ledger in the source field. This module never
loads model weights, never runs evaluations, and never mutates gates.
"""
from __future__ import annotations

import datetime
import json
import re

SCHEMA = "szl.forge.lineage/v1"

KINDS = ("ladder_run", "checkpoint", "incumbent", "pending_child")
VERDICTS = ("PENDING", "RED", "GREEN", "INCOMPLETE")
FIELDS = (
    "rung",
    "parent",
    "kind",
    "recipe_sha256",
    "dataset_sha256",
    "trainer_sha256",
    "eval_receipt",
    "scores",
    "verdict",
    "trained_utc",
    "source",
)
RECEIPT_FIELDS = ("wave_logs_path", "sha256")

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class LineageError(ValueError):
    """Fail-closed reason code; never include generated text in exceptions."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


def _check_sha(entry: dict, field: str) -> None:
    value = entry.get(field)
    if value is None:
        return
    if not isinstance(value, str) or not _SHA_RE.match(value):
        raise LineageError("BAD_SHA", field + " must be null or 64 lowercase hex")


def validate_entry(entry: dict) -> dict:
    """Validate one registry entry and return a normalized copy."""
    if not isinstance(entry, dict):
        raise LineageError("MISSING_RUNG", "entry must be an object")
    unknown = sorted(set(entry) - set(FIELDS))
    if unknown:
        raise LineageError("UNKNOWN_FIELD", "unknown fields: " + ", ".join(unknown))
    missing = sorted(set(FIELDS) - set(entry))
    if missing:
        raise LineageError("UNKNOWN_FIELD", "missing fields: " + ", ".join(missing))

    rung = entry["rung"]
    if not isinstance(rung, str) or not rung:
        raise LineageError("MISSING_RUNG", "rung must be a nonempty string")
    parent = entry["parent"]
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise LineageError("MISSING_RUNG", "parent must be a nonempty string or null")

    if entry["kind"] not in KINDS:
        raise LineageError("BAD_KIND", "kind must be one of " + ", ".join(KINDS))
    if entry["verdict"] not in VERDICTS:
        raise LineageError("BAD_VERDICT", "verdict must be one of " + ", ".join(VERDICTS))

    for field in ("recipe_sha256", "dataset_sha256", "trainer_sha256"):
        _check_sha(entry, field)

    receipt = entry["eval_receipt"]
    if receipt is not None:
        if not isinstance(receipt, dict) or sorted(receipt) != sorted(RECEIPT_FIELDS):
            raise LineageError(
                "BAD_RECEIPT",
                "eval_receipt must have exactly " + ", ".join(RECEIPT_FIELDS),
            )
        path = receipt["wave_logs_path"]
        if not isinstance(path, str) or not path:
            raise LineageError("BAD_RECEIPT", "wave_logs_path must be a nonempty string")
        if not isinstance(receipt["sha256"], str) or not _SHA_RE.match(receipt["sha256"]):
            raise LineageError("BAD_RECEIPT", "receipt sha256 must be 64 lowercase hex")

    scores = entry["scores"]
    if scores is not None:
        if not isinstance(scores, dict):
            raise LineageError("BAD_SCORES", "scores must be null or an object")
        for key, value in scores.items():
            if not isinstance(key, str) or not key:
                raise LineageError("BAD_SCORES", "score keys must be nonempty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LineageError("BAD_SCORES", "score values must be numbers")
            if not 0.0 <= float(value) <= 1.0:
                raise LineageError("BAD_SCORES", "score values must lie in [0, 1]")

    if entry["verdict"] == "PENDING" and (scores is not None or receipt is not None):
        raise LineageError(
            "PENDING_WITH_SCORES", "PENDING entries carry no scores and no receipts"
        )
    if scores is not None and receipt is None:
        raise LineageError(
            "SCORES_WITHOUT_RECEIPT", "non-null scores require an eval_receipt"
        )
    if entry["verdict"] == "GREEN" and scores is None:
        raise LineageError(
            "GREEN_WITHOUT_SCORES", "GREEN requires sha-receipted scores"
        )

    trained = entry["trained_utc"]
    if trained is not None:
        if not isinstance(trained, str):
            raise LineageError("BAD_UTC", "trained_utc must be ISO-8601 or null")
        try:
            datetime.datetime.fromisoformat(trained.replace("Z", "+00:00"))
        except ValueError:
            raise LineageError("BAD_UTC", "trained_utc must be ISO-8601 or null")

    source = entry["source"]
    if not isinstance(source, str) or not source:
        raise LineageError("MISSING_SOURCE", "source must be a nonempty citation string")

    return dict(entry)


def load_registry(path: str) -> list:
    """Load and fully validate a registry JSON file; fail closed on any flaw."""
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise LineageError("SCHEMA_MISMATCH", "registry must declare " + SCHEMA)
    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise LineageError("SCHEMA_MISMATCH", "registry entries must be a list")
    seen = set()
    registry = []
    for entry in entries:
        valid = validate_entry(entry)
        if valid["rung"] in seen:
            raise LineageError("DUP_RUNG", "duplicate rung: " + valid["rung"])
        seen.add(valid["rung"])
        registry.append(valid)
    return registry


def register_entry(registry: list, entry: dict) -> list:
    """Validate and append one entry, enforcing parent existence."""
    valid = validate_entry(entry)
    known = {existing["rung"] for existing in registry}
    if valid["kind"] == "incumbent" and valid["parent"] is not None:
        raise LineageError("INCUMBENT_PARENT", "an incumbent is a root entry")
    if valid["parent"] is not None and valid["parent"] not in known:
        raise LineageError("ORPHAN_PARENT", "parent rung not registered: " + valid["parent"])
    if valid["rung"] in known:
        raise LineageError("DUP_RUNG", "duplicate rung: " + valid["rung"])
    registry.append(valid)
    return registry