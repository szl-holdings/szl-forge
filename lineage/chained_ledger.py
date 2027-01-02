# SPDX-License-Identifier: Apache-2.0
"""Append-only, hash-chained, file-backed lineage ledger (structured wave log).

One JSON line per record. Each entry carries the hash of the entry before it,
so removal, reordering or rewriting is detected and located. The chain proves
the order and integrity of the record stream. It does not prove that what a
record says is true: an evaluation record is as trustworthy as its evaluator.

Local files only. Nothing here uploads, publishes, launches or trains. The
chain follows ``tools/szl_math_edge_admission_ledger.py`` (``prev_hash``,
canonical SHA-256); this module adds typed records and durable storage.

Single writer per file. Two processes appending to one ledger at once are not
supported and would be reported by ``verify`` as a broken chain.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

LEDGER_SCHEMA = "szl.forge.lineage-ledger/v1"
GENESIS = "0" * 64
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
STAMP = re.compile(r"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ\Z")
NAME = re.compile(r"(?!withheld)[a-z0-9][a-z0-9._-]{0,63}\Z")  # "withheld" is reserved for output
CODE = re.compile(r"[A-Z][A-Z0-9_]{0,63}\Z")
# Allowed run transitions. A failed run stays on record and may be resumed from a checkpoint.
RUN_NEXT = {None: ("STARTED",), "STARTED": ("COMPLETED", "FAILED", "ABORTED"),
            "RESUMED": ("COMPLETED", "FAILED", "ABORTED"), "FAILED": ("RESUMED",),
            "ABORTED": ("RESUMED",), "COMPLETED": ()}
RUN_STATES = ("STARTED", "RESUMED", "COMPLETED", "FAILED", "ABORTED")
ACTIVE = ("STARTED", "RESUMED")
SIGNAL_KINDS = ("SCHEDULER_QUEUE", "RESIDENT_INFERENCE", "GPU_IDLE")
REFUSED_SOURCES = ("SIMULATED", "MOCK", "SYNTHETIC")

# Required keys per record type. ``at`` (UTC, supplied by the caller) is required on all.
RECORD_KEYS = {
    "preflight": {"at", "preflight"},
    "run": {"at", "run_id", "preflight_sha256", "status", "scheduler_job_id", "failure"},
    "checkpoint": {"at", "run_id", "step", "manifest_sha256", "parent_checkpoint_sha256",
                   "trainer_state_sha256"},
    "evaluation": {"at", "run_id", "checkpoint_manifest_sha256", "evaluator_id",
                   "evaluator_sha256", "scorer_id", "scorer_sha256",
                   "heldout_commitment_sha256", "independent", "status", "results"},
    "review": {"at", "subject_sha256", "reviewer", "author", "decision"},
    "release_decision": {"at", "lane", "candidate_id", "gates", "decision", "decided_by"},
    "signal": {"at", "kind", "value", "source"},
}
# Must equal RELEASE_DIMENSIONS in training/release_gates.py (checked by a test).
RELEASE_GATES = ("source_candidate", "exact_ci", "independent_review", "protected_admission",
                 "artifact_existence", "independent_evaluation", "runtime_compatibility",
                 "rollback_plan")
RESULT_KEYS = {"metric", "value", "n", "ci_low", "ci_high"}


class LedgerError(ValueError):
    """The record or the ledger file is not acceptable. Nothing was appended."""


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False)
                          .encode("ascii")).hexdigest()


def _embedded(body, digest_key, schema, what):
    """Check an embedded record's own digest, so a made-up digest is not accepted."""
    if not isinstance(body, dict) or body.get("schema") != schema:
        raise LedgerError("not a " + what + " record")
    try:
        digest = canonical_hash({k: v for k, v in body.items() if k != digest_key})
    except (TypeError, ValueError):
        raise LedgerError(what + " record is not canonical JSON") from None
    if body.get(digest_key) != digest:
        raise LedgerError(what + " digest does not match its content")


def _name(value, what):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise LedgerError(what + " must be a short lowercase name")


def _sha(value, what, optional=False):
    if value is None and optional:
        return
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise LedgerError(what + " must be a sha256 digest")


def _text(value, what, optional=False):
    if value is None and optional:
        return
    if not isinstance(value, str) or not value or len(value) > 300:
        raise LedgerError(what + " must be short text")


def _number(value, what, optional=False):
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value \
            or value in (float("inf"), float("-inf")):
        raise LedgerError(what + " must be a finite number")


def validate_record(kind, record, history=()):
    """Check one record against its type and against earlier entries of the same ledger."""
    if kind not in RECORD_KEYS:
        raise LedgerError("unknown record type")
    if not isinstance(record, dict) or set(record) != RECORD_KEYS[kind]:
        raise LedgerError(kind + " record has unexpected or missing keys")
    if not isinstance(record["at"], str) or not STAMP.fullmatch(record["at"]):
        raise LedgerError("record time must be UTC YYYY-MM-DDTHH:MM:SSZ")
    if history and record["at"] < history[-1]["record"]["at"]:
        raise LedgerError("record time is earlier than the previous entry")
    runs = {e["record"]["run_id"]: e["record"] for e in history if e["type"] == "run"}
    preflights = {e["record"]["preflight"]["preflight_sha256"]: e["record"]["preflight"]
                  for e in history if e["type"] == "preflight"}
    checkpoints = [e["record"] for e in history if e["type"] == "checkpoint"]

    if kind == "preflight":
        body = record["preflight"]
        _embedded(body, "preflight_sha256", "szl.forge.preflight/v1", "preflight")
        ready = body.get("state") == "ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW"
        if (body.get("launch_authorized") is not False or body.get("training_started") is not False
                or not isinstance(body.get("reasons"), list) or ready == bool(body["reasons"])
                or not (ready or body.get("state") == "HOLD")):
            raise LedgerError("preflight state does not follow from its reasons")
        if ready and not all(isinstance(body.get(part), dict) for part in (
                "subject", "base", "tokenizer", "code", "dataset_binding", "resource_request",
                "checkpoint_plan", "evaluation_plan")):
            raise LedgerError("a review-ready preflight lacks a required part")
        _name(body.get("lane"), "lane")
        _name(body.get("candidate_id"), "candidate id")
        if body["preflight_sha256"] in preflights:
            raise LedgerError("preflight already recorded")
    elif kind == "run":
        _name(record["run_id"], "run id")
        _sha(record["preflight_sha256"], "preflight digest")
        _text(record["scheduler_job_id"], "scheduler job id", optional=True)
        if record["status"] not in RUN_STATES:
            raise LedgerError("unknown run status")
        if preflights.get(record["preflight_sha256"], {}).get("state") \
                != "ELIGIBLE_FOR_OPERATOR_ALLOCATION_REVIEW":
            raise LedgerError("run names no review-ready preflight in this ledger")
        before = runs.get(record["run_id"])
        if record["status"] not in RUN_NEXT[before["status"] if before else None]:
            raise LedgerError("run status does not follow from its previous status")
        if before and before["preflight_sha256"] != record["preflight_sha256"]:
            raise LedgerError("a run keeps the preflight it started with")
        if record["status"] == "RESUMED" and not any(
                c["run_id"] == record["run_id"] for c in checkpoints):
            raise LedgerError("nothing to resume: this run has no recorded checkpoint")
        if record["status"] in ("FAILED", "ABORTED"):
            # A code, not free text: failure text can carry paths, names or data.
            if not isinstance(record["failure"], str) or not CODE.fullmatch(record["failure"]):
                raise LedgerError("a failed or aborted run records an UPPER_SNAKE failure code")
        elif record["failure"] is not None:
            raise LedgerError("only a failed or aborted run records a failure")
    elif kind == "checkpoint":
        if record["run_id"] not in runs:
            raise LedgerError("checkpoint names an unknown run")
        if runs[record["run_id"]]["status"] not in ACTIVE:
            raise LedgerError("checkpoint names a run that is not active")
        plan = preflights[runs[record["run_id"]]["preflight_sha256"]].get("checkpoint_plan") or {}
        if type(record["step"]) is int and record["step"] > plan.get("max_steps", 0):
            raise LedgerError("checkpoint step is beyond the preflight's planned steps")
        if type(record["step"]) is not int or record["step"] <= 0:
            raise LedgerError("checkpoint step must be a positive integer")
        _sha(record["manifest_sha256"], "checkpoint manifest digest")
        _sha(record["parent_checkpoint_sha256"], "parent checkpoint digest", optional=True)
        _sha(record["trainer_state_sha256"], "trainer state digest", optional=True)
        earlier = [c for c in checkpoints if c["run_id"] == record["run_id"]]
        expected = earlier[-1]["manifest_sha256"] if earlier else None
        if record["parent_checkpoint_sha256"] != expected:
            raise LedgerError("checkpoint parent does not match the previous checkpoint of this run")
        if earlier and record["step"] <= earlier[-1]["step"]:
            raise LedgerError("checkpoint step does not advance")
    elif kind == "evaluation":
        if record["run_id"] not in runs:
            raise LedgerError("evaluation names an unknown run")
        _sha(record["checkpoint_manifest_sha256"], "checkpoint manifest digest")
        if record["checkpoint_manifest_sha256"] not in {
                c["manifest_sha256"] for c in checkpoints if c["run_id"] == record["run_id"]}:
            raise LedgerError("evaluation names a checkpoint this ledger does not hold")
        for field in ("evaluator_id", "scorer_id"):
            _text(record[field], field)
        for field in ("evaluator_sha256", "scorer_sha256", "heldout_commitment_sha256"):
            _sha(record[field], field)
        plan = preflights[runs[record["run_id"]]["preflight_sha256"]].get("evaluation_plan") or {}
        if any(record[field] != plan.get(field)
               for field in ("scorer_id", "scorer_sha256", "heldout_commitment_sha256")):
            raise LedgerError("evaluation does not match the frozen evaluation plan")
        if type(record["independent"]) is not bool or record["status"] not in ("MEASURED", "FAILED"):
            raise LedgerError("invalid evaluation status")
        results = record["results"]
        if not isinstance(results, list) or (record["status"] == "MEASURED" and not results):
            raise LedgerError("a measured evaluation carries results")
        for row in results:
            if not isinstance(row, dict) or set(row) != RESULT_KEYS:
                raise LedgerError("invalid evaluation result")
            _text(row["metric"], "metric")
            _number(row["value"], "value")
            _number(row["ci_low"], "ci_low", optional=True)
            _number(row["ci_high"], "ci_high", optional=True)
            if type(row["n"]) is not int or row["n"] <= 0:
                raise LedgerError("result n must be a positive integer")
            if (row["ci_low"] is None) != (row["ci_high"] is None) or (
                    row["ci_low"] is not None
                    and not row["ci_low"] <= row["value"] <= row["ci_high"]):
                raise LedgerError("invalid confidence interval")
        if record["status"] == "MEASURED" and sorted(r["metric"] for r in results) \
                != plan.get("metrics"):
            raise LedgerError("a measured evaluation reports every planned metric once")
    elif kind == "review":
        _sha(record["subject_sha256"], "review subject")
        _text(record["reviewer"], "reviewer")
        _text(record["author"], "author")
        if record["decision"] not in ("APPROVED", "CHANGES_REQUESTED", "REJECTED"):
            raise LedgerError("unknown review decision")
    elif kind == "release_decision":
        _name(record["lane"], "lane")
        _name(record["candidate_id"], "candidate id")
        gates = record["gates"]
        _embedded(gates, "gates_sha256", "szl.forge.release-gates/v1", "release gates")
        if (gates.get("lane"), gates.get("candidate_id")) != (record["lane"], record["candidate_id"]):
            raise LedgerError("release gates belong to another candidate")
        try:
            passed = all(gates["dimensions"][name]["status"] == "PASS" for name in RELEASE_GATES)
        except (KeyError, TypeError):
            raise LedgerError("release gates record lacks a dimension") from None
        outcome = "ELIGIBLE_FOR_OWNER_RELEASE_REVIEW" if passed else "HOLD"
        if gates.get("release") != outcome or gates.get("release_authorized") is not False:
            raise LedgerError("release outcome does not follow from its gates")
        if record["decision"] == "QUALIFIED_BY_OWNER":
            _text(record["decided_by"], "deciding owner")
            if not any(e["type"] == "release_decision"
                       and e["record"]["decision"] == "ELIGIBLE_FOR_OWNER_RELEASE_REVIEW"
                       and e["record"]["gates"]["gates_sha256"] == gates["gates_sha256"]
                       for e in history):
                raise LedgerError("owner qualification needs an eligible record of the same gates")
        elif record["decision"] != outcome or record["decided_by"] is not None:
            raise LedgerError("release decision does not follow from its gates")
    elif kind == "signal":
        if record["kind"] not in SIGNAL_KINDS:
            raise LedgerError("unknown signal kind")
        _text(record["value"], "signal value")
        _text(record["source"], "signal source")
    if any(isinstance(v, str) and v.upper() in REFUSED_SOURCES for v in record.values()):
        raise LedgerError("simulated or mock sources are refused")


class ChainedLedger:
    """A JSONL ledger at ``path``. ``append`` verifies the whole chain before it writes."""

    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        """Return ``(entries, break_index, reason)``. ``break_index`` is -1 for a sound chain."""
        if self.path.is_symlink():
            return [], 0, "LEDGER_SYMLINK"
        if not self.path.exists():
            return [], -1, "EMPTY"
        entries, head = [], GENESIS
        with self.path.open("rb") as handle:
            lines = handle.read().split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        else:
            return entries, len(lines) - 1 if lines else 0, "TRUNCATED_LAST_LINE"
        for index, line in enumerate(lines):
            try:
                entry = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return entries, index, "UNREADABLE_ENTRY"
            keys = {"ledger_schema", "seq", "prev_hash", "type", "record", "entry_hash"}
            if not isinstance(entry, dict) or set(entry) != keys \
                    or entry["ledger_schema"] != LEDGER_SCHEMA:
                return entries, index, "ENTRY_SHAPE"
            if entry["seq"] != index:
                return entries, index, "SEQUENCE_BREAK"
            if entry["prev_hash"] != head:
                return entries, index, "PREVIOUS_HASH_MISMATCH"
            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            try:
                digest = canonical_hash(body)
            except (TypeError, ValueError):
                return entries, index, "ENTRY_NOT_CANONICAL"
            if digest != entry["entry_hash"]:
                return entries, index, "ENTRY_HASH_MISMATCH"
            try:
                validate_record(entry["type"], entry["record"], entries)
            except (LedgerError, KeyError, TypeError, AttributeError):
                return entries, index, "RECORD_INVALID"
            entries.append(entry)
            head = digest
        return entries, -1, "VERIFIED"

    def verify(self):
        """Return ``(ok, length, break_index, reason)``."""
        entries, index, reason = self.read()
        return index == -1, len(entries), index, reason

    def head(self):
        entries, index, reason = self.read()
        if index != -1:
            raise LedgerError("ledger chain is broken: " + reason)
        return entries[-1]["entry_hash"] if entries else GENESIS

    def append(self, kind, record):
        """Append one record. Refuses if the existing chain does not verify."""
        entries, index, reason = self.read()
        if index != -1:
            raise LedgerError("ledger chain is broken at entry %d: %s" % (index, reason))
        validate_record(kind, record, entries)
        body = {"ledger_schema": LEDGER_SCHEMA, "seq": len(entries),
                "prev_hash": entries[-1]["entry_hash"] if entries else GENESIS,
                "type": kind, "record": record}
        try:
            entry = dict(body, entry_hash=canonical_hash(body))
            line = (json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                               allow_nan=False) + "\n").encode("ascii")
        except (TypeError, ValueError):
            raise LedgerError("record is not canonical JSON") from None
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        fd = os.open(self.path, flags, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        return entry
