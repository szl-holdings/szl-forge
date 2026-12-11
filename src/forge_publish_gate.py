"""Pure decision + receipt layer for governed HuggingFace model publication.

This module NEVER performs network I/O and NEVER uploads anything. It only
decides ALLOW_UPLOAD vs BLOCK_UPLOAD and records hash-chained receipts. The
actual upload is a separate owner-gated step outside this module.

artifact_path is validated only as a nonempty string. Path EXISTENCE is not
checked: this module performs no filesystem access.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

ALLOW_UPLOAD = "ALLOW_UPLOAD"
BLOCK_UPLOAD = "BLOCK_UPLOAD"
REASON_CODES = frozenset({
    "RECEIPT_MISSING", "RECEIPT_MALFORMED", "SCHEMA_VERSION_MISMATCH",
    "FAMILY_UNKNOWN", "FAMILY_MISMATCH", "MODEL_SHA_MALFORMED",
    "MODEL_SHA_MISMATCH", "ARTIFACT_SHA_MISSING", "VERDICT_NOT_PASS",
    "THRESHOLD_MISSING", "METRIC_NON_NUMERIC", "METRIC_BELOW_THRESHOLD",
    "VERSION_MALFORMED", "VERSION_REGRESSION", "DUPLICATE_VERSION",
    "ARTIFACT_PATH_MISSING",
})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FAMILY = re.compile(r"^[a-z0-9-]+$")
_VERSION = re.compile(r"^v([0-9]+)\.([0-9]+)$")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def derive_seed(s: str) -> str:
    return sha256_hex(s)[:8]


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_version(version: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(version, str):
        return None
    match = _VERSION.fullmatch(version)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@dataclass(frozen=True)
class GatePolicy:
    schema_version: int
    min_metrics: Dict[str, float]
    required_verdict: str = "PASS"
    repo_prefix: str = "SZLHOLDINGS/forge-"

    def __post_init__(self) -> None:
        if not isinstance(self.schema_version, int) or isinstance(self.schema_version, bool):
            raise ValueError("schema_version must be an int")
        if not isinstance(self.min_metrics, dict) or not self.min_metrics:
            raise ValueError("min_metrics must contain at least one entry")
        for key, value in self.min_metrics.items():
            if not isinstance(key, str) or not key or not _is_number(value):
                raise ValueError("min_metrics must map nonempty names to finite numbers")
        if not isinstance(self.required_verdict, str) or not self.required_verdict:
            raise ValueError("required_verdict must be a nonempty string")
        if not isinstance(self.repo_prefix, str) or not self.repo_prefix:
            raise ValueError("repo_prefix must be a nonempty string")

    def repo_id_for(self, family: str) -> str:
        return self.repo_prefix + family


@dataclass(frozen=True)
class PublishDecision:
    allowed: bool
    reason: str
    family: Any
    repo_id: Any
    version: Any
    model_sha256: Any
    artifact_sha256: Any
    decision_sha256: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "family": self.family,
            "repo_id": self.repo_id,
            "version": self.version,
            "model_sha256": self.model_sha256,
            "artifact_sha256": self.artifact_sha256,
            "decision_sha256": self.decision_sha256,
            "detail": self.detail,
        }


def _make_decision(
    allowed: bool,
    reason: str,
    family: Any,
    repo_id: Any,
    version: Any,
    model_sha256: Any,
    artifact_sha256: Any,
    detail: str,
) -> PublishDecision:
    body = {
        "allowed": bool(allowed),
        "reason": reason,
        "family": family if isinstance(family, (str, type(None))) else repr(family),
        "repo_id": repo_id if isinstance(repo_id, (str, type(None))) else repr(repo_id),
        "version": version if isinstance(version, (str, type(None))) else repr(version),
        "model_sha256": model_sha256 if isinstance(model_sha256, (str, type(None))) else repr(model_sha256),
        "artifact_sha256": artifact_sha256 if isinstance(artifact_sha256, (str, type(None))) else repr(artifact_sha256),
        "detail": str(detail),
    }
    return PublishDecision(decision_sha256=sha256_hex(canonical_json(body)), **body)


class PublishLedger:
    """Append-only, per-family hash-chained publication receipts."""

    def __init__(self) -> None:
        self._entries: Dict[str, List[Dict[str, Any]]] = {}

    def entries_for(self, family: str) -> List[Dict[str, Any]]:
        return [dict(entry) for entry in self._entries.get(family, [])]

    def append_allow(self, decision: PublishDecision) -> Dict[str, Any]:
        if not isinstance(decision, PublishDecision) or not decision.allowed:
            raise ValueError("only an allowed PublishDecision may be appended")
        if decision.reason != ALLOW_UPLOAD:
            raise ValueError("allowed decision must have ALLOW_UPLOAD reason")
        entries = self._entries.setdefault(decision.family, [])
        body = {
            "entry_index": len(entries),
            "family": decision.family,
            "version": decision.version,
            "model_sha256": decision.model_sha256,
            "artifact_sha256": decision.artifact_sha256,
            "decision_sha256": decision.decision_sha256,
            "prev_entry_sha": entries[-1]["entry_sha"] if entries else sha256_hex(""),
        }
        entry = dict(body)
        entry["entry_sha"] = sha256_hex(canonical_json(body))
        entries.append(entry)
        return dict(entry)

    def verify_ledger_chain(self, expected_lengths: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        families = sorted(set(self._entries) | set(expected_lengths or {}))
        total = 0
        for family in families:
            entries = self._entries.get(family, [])
            expected = (expected_lengths or {}).get(family, len(entries))
            if not isinstance(expected, int) or isinstance(expected, bool) or expected < 0:
                return {"ok": False, "length": total, "first_bad_index": 0, "reason": "EXPECTED_LENGTH_MALFORMED"}
            if len(entries) < expected:
                return {"ok": False, "length": total + len(entries), "first_bad_index": len(entries), "reason": "TRUNCATION"}
            if len(entries) > expected:
                return {"ok": False, "length": total + len(entries), "first_bad_index": expected, "reason": "LENGTH_MISMATCH"}
            previous = sha256_hex("")
            for index, entry in enumerate(entries):
                total_index = index
                if index == 0 and entry.get("prev_entry_sha") != sha256_hex(""):
                    return {"ok": False, "length": total + len(entries), "first_bad_index": 0, "reason": "WRONG_GENESIS"}
                if entry.get("entry_index") != index:
                    return {"ok": False, "length": total + len(entries), "first_bad_index": total_index, "reason": "SEQUENCE_GAP"}
                if entry.get("prev_entry_sha") != previous:
                    return {"ok": False, "length": total + len(entries), "first_bad_index": total_index, "reason": "CHAIN_MISMATCH"}
                body = {key: value for key, value in entry.items() if key != "entry_sha"}
                if entry.get("entry_sha") != sha256_hex(canonical_json(body)):
                    return {"ok": False, "length": total + len(entries), "first_bad_index": total_index, "reason": "HASH_MISMATCH"}
                previous = entry["entry_sha"]
            total += len(entries)
        return {"ok": True, "length": total, "first_bad_index": None, "reason": "OK"}


class ForgePublishGate:
    def __init__(self, policies: Dict[str, GatePolicy], ledger: PublishLedger):
        if not isinstance(policies, dict) or not isinstance(ledger, PublishLedger):
            raise ValueError("policies must be a dict and ledger a PublishLedger")
        self._policies: Dict[str, GatePolicy] = {}
        self._ledger = ledger
        for family, policy in policies.items():
            self.register_family(family, policy)

    def register_family(self, family: str, policy: GatePolicy) -> None:
        if not isinstance(family, str) or _FAMILY.fullmatch(family) is None:
            raise ValueError("family must match lowercase ascii [a-z0-9-]+")
        if family in self._policies:
            raise ValueError("family already registered")
        if not isinstance(policy, GatePolicy):
            raise ValueError("policy must be a GatePolicy")
        self._policies[family] = policy

    def decide(
        self,
        family: Any,
        version: Any,
        artifact_path: Any,
        receipt: Any,
        model_sha256: Any,
        artifact_sha256: Any,
    ) -> PublishDecision:
        try:
            return self._decide(family, version, artifact_path, receipt, model_sha256, artifact_sha256)
        except Exception as exc:
            # Hostile or non-canonicalizable input is always a fail-closed block.
            return _make_decision(False, "RECEIPT_MALFORMED", family, None, version, model_sha256, artifact_sha256, "decision input could not be processed: " + type(exc).__name__)

    def _decide(self, family: Any, version: Any, artifact_path: Any, receipt: Any, model_sha256: Any, artifact_sha256: Any) -> PublishDecision:
        def block(reason: str, detail: str, repo_id: Any = None) -> PublishDecision:
            return _make_decision(False, reason, family, repo_id, version, model_sha256, artifact_sha256, detail)

        if not isinstance(family, str) or family not in self._policies:
            return block("FAMILY_UNKNOWN", "family is not registered")
        policy = self._policies[family]
        repo_id = policy.repo_id_for(family)
        if receipt is None:
            return block("RECEIPT_MISSING", "eval receipt is required", repo_id)
        if not isinstance(receipt, dict):
            return block("RECEIPT_MALFORMED", "eval receipt must be a dict", repo_id)
        required = {"schema_version", "run_id", "family", "model_sha256", "artifact_sha256", "verdict", "metrics", "receipt_sha256"}
        if set(receipt) != required:
            return block("RECEIPT_MALFORMED", "receipt fields do not match the required schema", repo_id)
        if not isinstance(receipt["run_id"], str) or not receipt["run_id"]:
            return block("RECEIPT_MALFORMED", "run_id must be a nonempty string", repo_id)
        if not isinstance(receipt["verdict"], str) or not isinstance(receipt["metrics"], dict):
            return block("RECEIPT_MALFORMED", "verdict and metrics have invalid types", repo_id)
        if not _is_sha(receipt["receipt_sha256"]):
            return block("RECEIPT_MALFORMED", "receipt_sha256 must be 64 lowercase hex characters", repo_id)
        body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        if receipt["receipt_sha256"] != sha256_hex(canonical_json(body)):
            return block("RECEIPT_MALFORMED", "receipt hash does not match its canonical contents", repo_id)
        if receipt["schema_version"] != policy.schema_version or isinstance(receipt["schema_version"], bool):
            return block("SCHEMA_VERSION_MISMATCH", "receipt schema version does not match policy", repo_id)
        if receipt["family"] != family:
            return block("FAMILY_MISMATCH", "receipt family does not match requested family", repo_id)
        if not _is_sha(receipt["model_sha256"]):
            return block("MODEL_SHA_MALFORMED", "receipt model_sha256 is malformed", repo_id)
        if not _is_sha(model_sha256) or model_sha256 != receipt["model_sha256"]:
            return block("MODEL_SHA_MISMATCH", "model hash argument does not match receipt", repo_id)
        if not _is_sha(receipt["artifact_sha256"]) or not _is_sha(artifact_sha256):
            return block("ARTIFACT_SHA_MISSING", "artifact hash is missing or malformed", repo_id)
        if artifact_sha256 != receipt["artifact_sha256"]:
            return block("ARTIFACT_SHA_MISSING", "artifact hash argument does not match receipt", repo_id)
        if receipt["verdict"] != policy.required_verdict:
            return block("VERDICT_NOT_PASS", "receipt verdict does not satisfy policy", repo_id)
        for metric, threshold in sorted(policy.min_metrics.items()):
            if metric not in receipt["metrics"]:
                return block("THRESHOLD_MISSING", "required metric is absent: " + metric, repo_id)
            value = receipt["metrics"][metric]
            if not _is_number(value):
                return block("METRIC_NON_NUMERIC", "metric is not a finite number: " + metric, repo_id)
            if value < threshold:
                return block("METRIC_BELOW_THRESHOLD", "metric is below policy threshold: " + metric, repo_id)
        parsed = _parse_version(version)
        if parsed is None:
            return block("VERSION_MALFORMED", "version must be strict vMAJOR.MINOR", repo_id)
        if not isinstance(artifact_path, str) or not artifact_path:
            return block("ARTIFACT_PATH_MISSING", "artifact_path must be a nonempty string; existence is not checked", repo_id)
        entries = self._ledger.entries_for(family)
        for entry in entries:
            if entry.get("version") == version:
                return block("DUPLICATE_VERSION", "version already exists in the family ledger", repo_id)
        if entries:
            latest = max((_parse_version(entry.get("version")) for entry in entries), default=None)
            if latest is not None and parsed <= latest:
                return block("VERSION_REGRESSION", "version must be greater than the latest ledger version", repo_id)
        return _make_decision(True, ALLOW_UPLOAD, family, repo_id, version, model_sha256, artifact_sha256, "upload allowed; actual upload remains a separate owner-gated step")


if __name__ == "__main__":
    ledger = PublishLedger()
    policy = GatePolicy(schema_version=1, min_metrics={"accuracy": 0.9})
    gate = ForgePublishGate({"demo": policy}, ledger)
    model = "a" * 64
    artifact = "b" * 64
    unsigned = {"schema_version": 1, "run_id": "self-check", "family": "demo", "model_sha256": model, "artifact_sha256": artifact, "verdict": "PASS", "metrics": {"accuracy": 0.95}}
    receipt = dict(unsigned, receipt_sha256=sha256_hex(canonical_json(unsigned)))
    allowed = gate.decide("demo", "v1.0", "artifact.bin", receipt, model, artifact)
    assert allowed.allowed and allowed.reason == ALLOW_UPLOAD
    ledger.append_allow(allowed)
    blocked = gate.decide("demo", "v1.0", "artifact.bin", receipt, model, artifact)
    assert not blocked.allowed and blocked.reason == "DUPLICATE_VERSION"
    assert ledger.verify_ledger_chain()["ok"]
    print("SELF_CHECK_OK")
