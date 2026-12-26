#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trusted per-candidate training admission verifier.

Implements the Amaru specification for szl-forge#942. Offline only.
Trust comes only from an externally pinned trust root, revocation list,
nonce ledger, and expected-context file. Envelope contents, candidate.json,
CLI key literals, and environment variables are never a trust source.

A decision of ADMITTED_FOR_SIGNED_SCOPE is scoped to the signed payload.
It does not enroll a production key, clear the legacy HOLD, or authorize a
training launch. Launch entry points stay fail-closed until independent
review and Stephen's named approval.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

PROFILE = "SZL_LEGACY_PER_CANDIDATE_ADMISSION_V1"
DOMAIN = b"SZL-LEGACY-PER-CANDIDATE-TRAINING-ADMISSION-V1\x00"
SCHEMA_VERSION = "szl.legacy.per-candidate-admission/v1"
RECEIPT_SCHEMA = "szl.legacy.per-candidate-admission-receipt/v1"
CRYPTOGRAPHY_VERSION = "50.0.0"
MAX_BYTES = 65536
MAX_DEPTH = 12
MAX_STRING = 8192
MAX_FIELDS = 128
MAX_ITEMS = 1024
MAX_INTEGER = 9223372036854775807
MIN_INTEGER = -9223372036854775808
MAX_DATASETS = 64
MAX_FILES = 64

REASON_CODES = (
    "BYTES_REQUIRED", "ENVELOPE_TOO_LARGE", "INVALID_UTF8", "BOM_FORBIDDEN",
    "DUPLICATE_KEY", "NONCANONICAL_BYTES", "DEPTH_LIMIT", "OBJECT_FIELD_LIMIT",
    "ARRAY_ITEM_LIMIT", "STRING_LIMIT", "INTEGER_LIMIT", "JSON_SYNTAX",
    "ENVELOPE_FIELDS", "PROFILE_MISMATCH", "ALGORITHM_NOT_ALLOWED",
    "SIGNATURE_MALFORMED", "SCHEMA_FIELDS", "SCHEMA_TYPE", "SCHEMA_ENUM",
    "SCHEMA_CONSTANT", "SCHEMA_STRING_PATTERN", "TRUST_ROOT_UNAVAILABLE",
    "KEY_NOT_PINNED", "KEY_NOT_INDEPENDENTLY_PINNED", "KEY_REVOKED",
    "REVOCATION_STATE_UNAVAILABLE", "SIGNATURE_INVALID", "SIGNATURE_NOT_CHECKED",
    "CRYPTO_BACKEND_UNAVAILABLE", "CRYPTO_BACKEND_VERSION_MISMATCH",
    "CANDIDATE_MISMATCH", "SOURCE_REVISION_MISMATCH", "SOURCE_TREE_MISMATCH",
    "ENTRYPOINT_MISMATCH", "MODE_MISMATCH", "FILE_MISSING", "DIGEST_MISMATCH",
    "DIGEST_NONCANONICAL", "CANDIDATE_MANIFEST_MISMATCH", "REVISION_NOT_IMMUTABLE",
    "RIGHTS_MISSING", "RIGHTS_BASIS_NOT_ACCEPTED", "RIGHTS_USE_NOT_ALLOWED",
    "SPLIT_ASSIGNMENT_MISMATCH", "LEAKAGE_NOT_PASS", "LEAKAGE_CHECK_FAILED",
    "LEAKAGE_ADJUDICATOR_NOT_INDEPENDENT", "LEAKAGE_DIGEST_MISMATCH",
    "MIXED_FAMILY", "NEAR_DUPLICATE", "NOT_YET_VALID", "EXPIRED",
    "ISSUED_IN_FUTURE", "ADMISSION_TOO_OLD", "CLOCK_UNAVAILABLE",
    "COMPUTE_BACKEND_NOT_APPROVED", "RUNTIME_EVIDENCE_MISMATCH",
    "RUNTIME_EVIDENCE_STALE", "NONCE_REPLAYED", "NONCE_LEDGER_UNAVAILABLE",
    "INTERNAL_ERROR",
)

HOLD_EXIT = 3
ERROR_EXIT = 4
ADMIT_EXIT = 0


class Reject(Exception):
    def __init__(self, code, exit_code=HOLD_EXIT, signature_status="SIGNATURE_NOT_CHECKED"):
        if code not in REASON_CODES:
            code = "INTERNAL_ERROR"
            exit_code = ERROR_EXIT
        self.code = code
        self.exit_code = exit_code
        self.signature_status = signature_status
        super().__init__(code)


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


class _Parser:
    def __init__(self, raw):
        if type(raw) is not bytes:
            raise Reject("BYTES_REQUIRED", ERROR_EXIT)
        if len(raw) > MAX_BYTES:
            raise Reject("ENVELOPE_TOO_LARGE")
        if raw.startswith(b"\xef\xbb\xbf"):
            raise Reject("BOM_FORBIDDEN")
        try:
            self.text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            raise Reject("INVALID_UTF8")
        self.i = 0
        self.saw_ws = False

    def parse(self):
        value = self.value(0)
        self.skip_ws()
        if self.i != len(self.text):
            raise Reject("NONCANONICAL_BYTES")
        return value

    def take(self, expected):
        self.skip_ws()
        if self.i >= len(self.text) or self.text[self.i] != expected:
            raise Reject("JSON_SYNTAX")
        self.i += 1

    def skip_ws(self):
        while self.i < len(self.text) and self.text[self.i] in (" ", "\t", "\r", "\n"):
            self.saw_ws = True
            self.i += 1

    def value(self, depth):
        self.skip_ws()
        if self.i >= len(self.text):
            raise Reject("JSON_SYNTAX")
        char = self.text[self.i]
        if char in "{[":
            if depth >= MAX_DEPTH:
                raise Reject("DEPTH_LIMIT")
            return self.object(depth + 1) if char == "{" else self.array(depth + 1)
        if char == '"':
            return self.string()
        if char == "-" or ("0" <= char <= "9"):
            return self.integer()
        for spelling, value in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(spelling, self.i):
                self.i += len(spelling)
                return value
        raise Reject("JSON_SYNTAX")

    def object(self, depth):
        self.take("{")
        result = {}
        if self.i < len(self.text) and self.text[self.i] == "}":
            self.i += 1
            return result
        while True:
            if len(result) >= MAX_FIELDS:
                raise Reject("OBJECT_FIELD_LIMIT")
            if self.i >= len(self.text) or self.text[self.i] != '"':
                raise Reject("JSON_SYNTAX")
            key = self.string()
            if key in result:
                raise Reject("DUPLICATE_KEY")
            self.take(":")
            result[key] = self.value(depth)
            if self.i < len(self.text) and self.text[self.i] == "}":
                self.i += 1
                return result
            self.take(",")

    def array(self, depth):
        self.take("[")
        result = []
        if self.i < len(self.text) and self.text[self.i] == "]":
            self.i += 1
            return result
        while True:
            if len(result) >= MAX_ITEMS:
                raise Reject("ARRAY_ITEM_LIMIT")
            result.append(self.value(depth))
            if self.i < len(self.text) and self.text[self.i] == "]":
                self.i += 1
                return result
            self.take(",")

    def string(self):
        self.take('"')
        result = []
        while self.i < len(self.text):
            char = self.text[self.i]
            self.i += 1
            if char == '"':
                return "".join(result)
            if char == "\\":
                if self.i >= len(self.text):
                    raise Reject("JSON_SYNTAX")
                escape = self.text[self.i]
                self.i += 1
                if escape in ('"', "\\", "/"):
                    char = escape
                elif escape == "u":
                    digits = self.text[self.i:self.i + 4]
                    if len(digits) != 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", digits):
                        raise Reject("JSON_SYNTAX")
                    char = chr(int(digits, 16))
                    self.i += 4
                    if 0xD800 <= ord(char) <= 0xDFFF:
                        raise Reject("INVALID_UTF8")
                else:
                    raise Reject("JSON_SYNTAX")
            if not 32 <= ord(char) <= 126:
                raise Reject("JSON_SYNTAX")
            if len(result) >= MAX_STRING:
                raise Reject("STRING_LIMIT")
            result.append(char)
        raise Reject("JSON_SYNTAX")

    def integer(self):
        negative = False
        if self.i < len(self.text) and self.text[self.i] == "-":
            negative = True
            self.i += 1
        start = self.i
        while self.i < len(self.text) and "0" <= self.text[self.i] <= "9":
            if self.i - start >= 19:
                raise Reject("INTEGER_LIMIT")
            self.i += 1
        token = self.text[start:self.i]
        if token == "":
            raise Reject("JSON_SYNTAX")
        if len(token) > 1 and token[0] == "0":
            raise Reject("NONCANONICAL_BYTES")
        if negative and token == "0":
            raise Reject("NONCANONICAL_BYTES")
        if self.i < len(self.text) and self.text[self.i] in ".eE+":
            raise Reject("JSON_SYNTAX")
        number = int(token)
        if negative:
            number = -number
        if number < MIN_INTEGER or number > MAX_INTEGER:
            raise Reject("INTEGER_LIMIT")
        if len(token) == 19:
            limit = str(MAX_INTEGER) if not negative else str(-MIN_INTEGER)
            if token > limit:
                raise Reject("INTEGER_LIMIT")
        return number


def parse_canonical_bytes(raw):
    value = _Parser(raw).parse()
    try:
        encoded = _canonical(value)
    except (TypeError, ValueError, UnicodeError):
        raise Reject("NONCANONICAL_BYTES")
    if encoded != raw:
        raise Reject("NONCANONICAL_BYTES")
    return value


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _read_bounded(path, limit=MAX_BYTES * 16):
    if path is None:
        raise Reject("FILE_MISSING")
    try:
        p = Path(path)
        if not p.is_file():
            raise Reject("FILE_MISSING")
        size = p.stat().st_size
        if size > limit:
            raise Reject("ENVELOPE_TOO_LARGE")
        return p.read_bytes()
    except Reject:
        raise
    except OSError:
        raise Reject("FILE_MISSING", ERROR_EXIT)


def _is_hex(value, length):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def _require_object(value, fields):
    if type(value) is not dict:
        raise Reject("SCHEMA_TYPE")
    if set(value) != set(fields):
        raise Reject("SCHEMA_FIELDS")


def _require_str(value, pattern=None):
    if type(value) is not str:
        raise Reject("SCHEMA_TYPE")
    if value == "" or len(value.encode("ascii", "strict")) > MAX_STRING:
        raise Reject("SCHEMA_STRING_PATTERN")
    if pattern is not None and re.fullmatch(pattern, value) is None:
        raise Reject("SCHEMA_STRING_PATTERN")
    return value


def _require_int(value, minimum=0):
    if type(value) is not int or type(value) is bool:
        raise Reject("SCHEMA_TYPE")
    if value < minimum or value > MAX_INTEGER:
        raise Reject("SCHEMA_TYPE")
    return value


def _require_bool(value, expected=None):
    if type(value) is not bool:
        raise Reject("SCHEMA_TYPE")
    if expected is not None and value is not expected:
        raise Reject("SCHEMA_CONSTANT")
    return value


def _require_enum(value, allowed):
    if type(value) is not str:
        raise Reject("SCHEMA_TYPE")
    if value not in allowed:
        raise Reject("SCHEMA_ENUM")
    return value


def _require_const(value, expected):
    if type(value) is not type(expected):
        raise Reject("SCHEMA_TYPE")
    if value != expected:
        raise Reject("SCHEMA_CONSTANT")
    return value


ID_RE = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
HEX64 = r"[0-9a-f]{64}"
HEX40 = r"[0-9a-f]{40}"
REL_RE = r"[A-Za-z0-9._][A-Za-z0-9._/-]{0,511}"


def _safe_relative(path):
    if type(path) is not str or path == "" or path.startswith("/") or "\\" in path:
        raise Reject("SCHEMA_STRING_PATTERN")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise Reject("SCHEMA_STRING_PATTERN")
    return path


def _validate_payload(payload):
    _require_object(payload, (
        "identity", "source", "datasets", "rights", "provenance", "splits",
        "leakage", "operator", "compute", "revocation", "replay",
    ))
    identity = payload["identity"]
    _require_object(identity, (
        "schema_version", "profile", "candidate_id", "admission_id", "attempt_nonce",
        "signer_key_id", "mode", "issued_at_epoch", "not_before_epoch",
        "expires_at_epoch", "one_use",
    ))
    _require_const(identity["schema_version"], SCHEMA_VERSION)
    _require_const(identity["profile"], PROFILE)
    _require_str(identity["candidate_id"], ID_RE)
    _require_str(identity["admission_id"], ID_RE)
    _require_str(identity["attempt_nonce"], HEX64)
    _require_str(identity["signer_key_id"], ID_RE)
    _require_enum(identity["mode"], ("SMOKE", "FULL"))
    for name in ("issued_at_epoch", "not_before_epoch", "expires_at_epoch"):
        _require_int(identity[name], 0)
    _require_bool(identity["one_use"], True)

    source = payload["source"]
    _require_object(source, (
        "repository", "revision", "tree", "entrypoint_path", "entrypoint_sha256",
        "code_closure",
    ))
    _require_const(source["repository"], "szl-holdings/szl-forge")
    _require_str(source["revision"], HEX40)
    _require_str(source["tree"], HEX40)
    _safe_relative(_require_str(source["entrypoint_path"]))
    _digest_field(source["entrypoint_sha256"])
    closure = source["code_closure"]
    if type(closure) is not list:
        raise Reject("SCHEMA_TYPE")
    if not 1 <= len(closure) <= 128:
        raise Reject("SCHEMA_TYPE")
    seen = set()
    for item in closure:
        _require_object(item, ("path", "sha256"))
        rel = _safe_relative(_require_str(item["path"]))
        _digest_field(item["sha256"])
        if rel in seen:
            raise Reject("SCHEMA_FIELDS")
        seen.add(rel)

    datasets = payload["datasets"]
    if type(datasets) is not list:
        raise Reject("SCHEMA_TYPE")
    if not 1 <= len(datasets) <= MAX_DATASETS:
        raise Reject("SCHEMA_TYPE")
    dataset_ids = []
    for dataset in datasets:
        _require_object(dataset, ("dataset_id", "source_type", "revision", "files", "family_id"))
        dataset_id = _require_str(dataset["dataset_id"], ID_RE)
        if dataset_id in dataset_ids:
            raise Reject("SCHEMA_FIELDS")
        dataset_ids.append(dataset_id)
        source_type = _require_enum(dataset["source_type"], ("HF_DATASET", "GITHUB", "LOCAL_OWNER_CORPUS"))
        if type(dataset["revision"]) is not str:
            raise Reject("SCHEMA_TYPE")
        if source_type == "LOCAL_OWNER_CORPUS":
            if dataset["revision"] != "CONTENT_ADDRESSED":
                raise Reject("REVISION_NOT_IMMUTABLE")
        elif re.fullmatch(HEX40, dataset["revision"]) is None:
            raise Reject("REVISION_NOT_IMMUTABLE")
        _require_str(dataset["family_id"], ID_RE)
        files = dataset["files"]
        if type(files) is not list:
            raise Reject("SCHEMA_TYPE")
        if not 1 <= len(files) <= MAX_FILES:
            raise Reject("SCHEMA_TYPE")
        for entry in files:
            _require_object(entry, ("split", "path", "sha256", "rows"))
            _require_enum(entry["split"], ("train", "dev", "test"))
            _safe_relative(_require_str(entry["path"]))
            _digest_field(entry["sha256"])
            _require_int(entry["rows"], 0)

    rights = payload["rights"]
    if type(rights) is not list:
        raise Reject("SCHEMA_TYPE")
    for item in rights:
        _require_object(item, (
            "dataset_id", "basis", "license_spdx", "terms_sha256", "allowed_use",
            "rights_evidence_sha256", "reviewed_by",
        ))
        _require_str(item["dataset_id"], ID_RE)
        if type(item["basis"]) is not str:
            raise Reject("SCHEMA_TYPE")
        if item["basis"] not in ("PROJECT_AUTHORED", "LICENSE_DOCUMENTED"):
            raise Reject("RIGHTS_BASIS_NOT_ACCEPTED")
        _require_str(item["license_spdx"], ID_RE)
        _digest_field(item["terms_sha256"])
        uses = item["allowed_use"]
        if type(uses) is not list or any(type(u) is not str for u in uses):
            raise Reject("SCHEMA_TYPE")
        _digest_field(item["rights_evidence_sha256"])
        _require_str(item["reviewed_by"], ID_RE)

    provenance = payload["provenance"]
    _require_object(provenance, ("generation_receipt_sha256", "binding_status_at_generation", "lineage"))
    _digest_field(provenance["generation_receipt_sha256"])
    _require_str(provenance["binding_status_at_generation"], ID_RE)
    lineage = provenance["lineage"]
    if type(lineage) is not list or any(type(x) is not str or x == "" for x in lineage):
        raise Reject("SCHEMA_TYPE")

    splits = payload["splits"]
    _require_object(splits, (
        "assignment_sha256", "train_rows", "dev_rows", "test_rows", "split_policy_sha256",
    ))
    _digest_field(splits["assignment_sha256"])
    for name in ("train_rows", "dev_rows", "test_rows"):
        _require_int(splits[name], 0)
    _digest_field(splits["split_policy_sha256"])

    leakage = payload["leakage"]
    _require_object(leakage, (
        "adjudicator_id", "report_sha256", "verdict", "checks", "curriculum_digests",
        "adjudicated_at_epoch",
    ))
    _require_str(leakage["adjudicator_id"], ID_RE)
    _digest_field(leakage["report_sha256"])
    if type(leakage["verdict"]) is not str:
        raise Reject("SCHEMA_TYPE")
    checks = leakage["checks"]
    _require_object(checks, (
        "exact_duplicates", "near_duplicates", "mixed_families", "heldout_in_train",
        "override_rows",
    ))
    for name in checks:
        if type(checks[name]) is not str:
            raise Reject("SCHEMA_TYPE")
    digests = leakage["curriculum_digests"]
    if type(digests) is not list or any(type(x) is not str for x in digests):
        raise Reject("SCHEMA_TYPE")
    for digest in digests:
        _digest_field(digest)
    _require_int(leakage["adjudicated_at_epoch"], 0)

    operator = payload["operator"]
    _require_object(operator, ("operator_id", "intent", "purpose"))
    _require_str(operator["operator_id"], ID_RE)
    _require_enum(operator["intent"], ("SMOKE", "FULL"))
    _require_str(operator["purpose"])

    compute = payload["compute"]
    _require_object(compute, (
        "admission_id", "backend", "host_id", "device_uuid_sha256",
        "dependency_lock_sha256", "runtime_evidence_sha256",
        "runtime_qualified_at_epoch", "max_runtime_evidence_age_seconds",
        "cost_cap_minor_units", "wall_seconds_cap",
    ))
    _require_str(compute["admission_id"], ID_RE)
    if type(compute["backend"]) is not str:
        raise Reject("SCHEMA_TYPE")
    _require_str(compute["host_id"], ID_RE)
    _digest_field(compute["device_uuid_sha256"])
    _digest_field(compute["dependency_lock_sha256"])
    _digest_field(compute["runtime_evidence_sha256"])
    _require_int(compute["runtime_qualified_at_epoch"], 0)
    _require_int(compute["max_runtime_evidence_age_seconds"], 0)
    _require_int(compute["cost_cap_minor_units"], 0)
    _require_int(compute["wall_seconds_cap"], 0)

    revocation = payload["revocation"]
    _require_object(revocation, ("revocation_list_sha256", "revocation_epoch"))
    _digest_field(revocation["revocation_list_sha256"])
    _require_int(revocation["revocation_epoch"], 0)

    replay = payload["replay"]
    _require_object(replay, ("nonce_ledger_namespace_sha256",))
    _digest_field(replay["nonce_ledger_namespace_sha256"])
    return dataset_ids


def _digest_field(value):
    if type(value) is not str:
        raise Reject("DIGEST_NONCANONICAL")
    if re.fullmatch(HEX64, value) is None:
        raise Reject("DIGEST_NONCANONICAL")
    return value


def _validate_envelope(envelope):
    if type(envelope) is not dict:
        raise Reject("ENVELOPE_FIELDS")
    # An embedded public key is untrusted and ignored; it never becomes a trust root.
    if "public_key" in envelope:
        envelope = dict(envelope)
        envelope.pop("public_key", None)
    if "signature" not in envelope or envelope.get("signature") in ({}, None):
        raise Reject("SIGNATURE_ABSENT" if "SIGNATURE_ABSENT" in REASON_CODES else "ENVELOPE_FIELDS")
    if set(envelope) != {"profile", "payload", "signature"}:
        raise Reject("ENVELOPE_FIELDS")
    if envelope["profile"] != PROFILE:
        raise Reject("PROFILE_MISMATCH")
    signature = envelope["signature"]
    if type(signature) is not dict:
        raise Reject("ENVELOPE_FIELDS")
    if signature == {}:
        raise Reject("ENVELOPE_FIELDS")
    if set(signature) != {"algorithm", "key_id", "value"}:
        if "value" not in signature or signature.get("value") in (None, ""):
            raise Reject("ENVELOPE_FIELDS")
        raise Reject("ENVELOPE_FIELDS")
    if signature["algorithm"] != "Ed25519":
        raise Reject("ALGORITHM_NOT_ALLOWED")
    if type(signature["key_id"]) is not str or re.fullmatch(ID_RE, signature["key_id"]) is None:
        raise Reject("SIGNATURE_MALFORMED")
    if type(signature["value"]) is not str or re.fullmatch(r"[0-9a-f]{128}", signature["value"]) is None:
        raise Reject("SIGNATURE_MALFORMED")
    _validate_payload(envelope["payload"])
    if signature["key_id"] != envelope["payload"]["identity"]["signer_key_id"]:
        raise Reject("SIGNATURE_MALFORMED")
    return envelope


def _load_pinned_json(path, pin, missing_code):
    if path is None or pin is None or not _is_hex(pin, 64):
        raise Reject(missing_code)
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise Reject(missing_code)
    if _sha256(raw) != pin:
        raise Reject(missing_code)
    try:
        return parse_canonical_bytes(raw), raw
    except Reject:
        raise Reject(missing_code)


def _resolve_under(root, relative):
    _safe_relative(relative)
    base = Path(root).resolve()
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise Reject("FILE_MISSING")
    return target


def _file_digest(root, relative):
    target = _resolve_under(root, relative)
    if not target.is_file():
        raise Reject("FILE_MISSING")
    try:
        return _sha256(target.read_bytes())
    except OSError:
        raise Reject("FILE_MISSING", ERROR_EXIT)


def _crypto_verify(public_key, signature_hex, message):
    try:
        from cryptography import __version__
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        raise Reject("CRYPTO_BACKEND_UNAVAILABLE", signature_status="SIGNATURE_NOT_CHECKED")
    if __version__ != CRYPTOGRAPHY_VERSION:
        raise Reject("CRYPTO_BACKEND_VERSION_MISMATCH", signature_status="SIGNATURE_NOT_CHECKED")
    try:
        key = Ed25519PublicKey.from_public_bytes(public_key)
        key.verify(bytes.fromhex(signature_hex), message)
    except InvalidSignature:
        raise Reject("SIGNATURE_INVALID", signature_status="INVALID")
    except (TypeError, ValueError):
        raise Reject("SIGNATURE_INVALID", signature_status="INVALID")
    return True


def _receipt(decision, reasons, signature_status, fields, now, verifier_commit):
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "decision": decision,
        "reason_codes": reasons,
        "signature_status": signature_status,
        "envelope_sha256": fields.get("envelope_sha256"),
        "payload_sha256": fields.get("payload_sha256"),
        "trust_root_sha256": fields.get("trust_root_sha256"),
        "signer_key_id": fields.get("signer_key_id"),
        "candidate_id": fields.get("candidate_id"),
        "source_revision": fields.get("source_revision"),
        "mode": fields.get("mode"),
        "attempt_nonce": fields.get("attempt_nonce"),
        "revocation_list_sha256": fields.get("revocation_list_sha256"),
        "verified_at_epoch": now,
        "verifier_commit": verifier_commit,
        "python_optimize": sys.flags.optimize,
    }
    return receipt


def verify_admission(
    envelope_bytes,
    *,
    trust_root_path,
    trust_root_sha256,
    revocation_path,
    revocation_sha256,
    nonce_ledger_path,
    nonce_ledger_sha256,
    expected_context_path,
    expected_context_sha256,
    now_epoch=None,
    clock_available=True,
    verifier_commit=None,
):
    """Return (exit_code, receipt). Never treats flags or environment as authority."""
    fields = {}
    signature_status = "SIGNATURE_NOT_CHECKED"
    now = None
    try:
        if clock_available is not True:
            raise Reject("CLOCK_UNAVAILABLE", ERROR_EXIT)
        if now_epoch is None:
            try:
                now = int(time.time())
            except Exception:
                raise Reject("CLOCK_UNAVAILABLE", ERROR_EXIT)
        else:
            if type(now_epoch) is not int or type(now_epoch) is bool:
                raise Reject("CLOCK_UNAVAILABLE", ERROR_EXIT)
            now = now_epoch

        if envelope_bytes is None:
            raise Reject("BYTES_REQUIRED", ERROR_EXIT)
        if type(envelope_bytes) is not bytes:
            raise Reject("BYTES_REQUIRED", ERROR_EXIT)
        fields["envelope_sha256"] = _sha256(envelope_bytes)
        envelope = parse_canonical_bytes(envelope_bytes)
        if type(envelope) is dict and (
            "signature" not in envelope or envelope.get("signature") in ({}, None, "")
        ):
            raise Reject("ENVELOPE_FIELDS", signature_status="SIGNATURE_ABSENT")
        _validate_envelope(envelope)
        payload = envelope["payload"]
        fields["payload_sha256"] = _sha256(_canonical(payload))
        fields["signer_key_id"] = envelope["signature"]["key_id"]
        fields["candidate_id"] = payload["identity"]["candidate_id"]
        fields["source_revision"] = payload["source"]["revision"]
        fields["mode"] = payload["identity"]["mode"]
        fields["attempt_nonce"] = payload["identity"]["attempt_nonce"]

        trust, trust_raw = _load_pinned_json(trust_root_path, trust_root_sha256, "TRUST_ROOT_UNAVAILABLE")
        fields["trust_root_sha256"] = _sha256(trust_raw)
        _require_trust_root(trust)

        key_id = envelope["signature"]["key_id"]
        pinned = None
        for key in trust["keys"]:
            if key["key_id"] == key_id:
                pinned = key
                break
        if pinned is None:
            raise Reject("KEY_NOT_PINNED", signature_status="KEY_UNAVAILABLE")
        if pinned["trust"] != "INDEPENDENTLY_PINNED":
            raise Reject("KEY_NOT_INDEPENDENTLY_PINNED", signature_status="KEY_UNAVAILABLE")

        if trust["revocation_list_sha256"] != revocation_sha256:
            raise Reject("REVOCATION_STATE_UNAVAILABLE")
        revocation, revocation_raw = _load_pinned_json(
            revocation_path, revocation_sha256, "REVOCATION_STATE_UNAVAILABLE"
        )
        fields["revocation_list_sha256"] = _sha256(revocation_raw)
        _require_revocation(revocation)
        if payload["revocation"]["revocation_list_sha256"] != fields["revocation_list_sha256"]:
            raise Reject("REVOCATION_STATE_UNAVAILABLE")
        if payload["revocation"]["revocation_epoch"] != revocation["revocation_epoch"]:
            raise Reject("REVOCATION_STATE_UNAVAILABLE")
        if now - revocation["issued_at_epoch"] > revocation["max_age_seconds"] or revocation["issued_at_epoch"] > now + trust["allowed_clock_skew_seconds"]:
            raise Reject("REVOCATION_STATE_UNAVAILABLE")
        if key_id in revocation["revoked_key_ids"]:
            raise Reject("KEY_REVOKED", signature_status="KEY_UNAVAILABLE")

        public_key = bytes.fromhex(pinned["public_key_hex"])
        _crypto_verify(public_key, envelope["signature"]["value"], DOMAIN + _canonical(payload))
        signature_status = "VERIFIED"

        if trust["expected_context_sha256"] != expected_context_sha256:
            raise Reject("TRUST_ROOT_UNAVAILABLE")
        expected, _expected_raw = _load_pinned_json(
            expected_context_path, expected_context_sha256, "TRUST_ROOT_UNAVAILABLE"
        )
        _require_expected(expected)

        identity = payload["identity"]
        source = payload["source"]
        if identity["candidate_id"] != expected["candidate_id"]:
            raise Reject("CANDIDATE_MISMATCH")
        if source["revision"] != expected["source_revision"] or source["revision"] != expected["checked_out_revision"]:
            raise Reject("SOURCE_REVISION_MISMATCH")
        if source["tree"] != expected["source_tree"] or source["tree"] != expected["checked_out_tree"]:
            raise Reject("SOURCE_TREE_MISMATCH")
        if source["entrypoint_path"] != expected["entrypoint_path"]:
            raise Reject("ENTRYPOINT_MISMATCH")
        entry_digest = _file_digest(expected["candidate_root"], source["entrypoint_path"])
        if entry_digest != source["entrypoint_sha256"]:
            raise Reject("ENTRYPOINT_MISMATCH")
        if identity["mode"] != expected["mode"] or payload["operator"]["intent"] != identity["mode"]:
            raise Reject("MODE_MISMATCH")

        root = expected["candidate_root"]
        for item in source["code_closure"]:
            if _file_digest(root, item["path"]) != item["sha256"]:
                raise Reject("DIGEST_MISMATCH")

        manifest_path = _resolve_under(root, "candidate.json")
        if not manifest_path.is_file():
            raise Reject("CANDIDATE_MANIFEST_MISMATCH")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise Reject("CANDIDATE_MANIFEST_MISMATCH")
        if type(manifest) is not dict:
            raise Reject("CANDIDATE_MANIFEST_MISMATCH")
        if manifest.get("candidate_id") not in (None, identity["candidate_id"]):
            raise Reject("CANDIDATE_MISMATCH")

        signed_file_digests = []
        for dataset in payload["datasets"]:
            for entry in dataset["files"]:
                actual = _file_digest(root, entry["path"])
                if actual != entry["sha256"]:
                    raise Reject("DIGEST_MISMATCH")
                signed_file_digests.append(entry["sha256"])
                declared = _manifest_digest(manifest, entry["path"])
                if declared is not None and declared != entry["sha256"]:
                    raise Reject("CANDIDATE_MANIFEST_MISMATCH")

        rights_by_id = {}
        for item in payload["rights"]:
            rights_by_id[item["dataset_id"]] = item
        for dataset in payload["datasets"]:
            item = rights_by_id.get(dataset["dataset_id"])
            if item is None:
                raise Reject("RIGHTS_MISSING")
            if item["basis"] not in ("PROJECT_AUTHORED", "LICENSE_DOCUMENTED"):
                raise Reject("RIGHTS_BASIS_NOT_ACCEPTED")
            if "TRAINING" not in item["allowed_use"]:
                raise Reject("RIGHTS_USE_NOT_ALLOWED")

        assignment = _file_digest(root, expected["split_assignment_path"])
        if assignment != payload["splits"]["assignment_sha256"]:
            raise Reject("SPLIT_ASSIGNMENT_MISMATCH")

        leakage = payload["leakage"]
        if leakage["verdict"] != "PASS":
            raise Reject("LEAKAGE_NOT_PASS")
        checks = leakage["checks"]
        if checks["mixed_families"] != "PASS":
            raise Reject("MIXED_FAMILY")
        if checks["near_duplicates"] != "PASS":
            raise Reject("NEAR_DUPLICATE")
        if checks["exact_duplicates"] != "PASS" or checks["heldout_in_train"] != "PASS" or checks["override_rows"] != "PASS":
            raise Reject("LEAKAGE_CHECK_FAILED")
        reviewers = {item["reviewed_by"] for item in payload["rights"]}
        if leakage["adjudicator_id"] in reviewers or leakage["adjudicator_id"] == payload["operator"]["operator_id"]:
            raise Reject("LEAKAGE_ADJUDICATOR_NOT_INDEPENDENT")
        if sorted(leakage["curriculum_digests"]) != sorted(signed_file_digests):
            raise Reject("LEAKAGE_DIGEST_MISMATCH")

        skew = trust["allowed_clock_skew_seconds"]
        if identity["not_before_epoch"] > now:
            raise Reject("NOT_YET_VALID")
        if now >= identity["expires_at_epoch"]:
            raise Reject("EXPIRED")
        if identity["issued_at_epoch"] > now + skew:
            raise Reject("ISSUED_IN_FUTURE")
        if now - identity["issued_at_epoch"] > trust["max_admission_age_seconds"]:
            raise Reject("ADMISSION_TOO_OLD")

        compute = payload["compute"]
        if compute["backend"] != "LOCAL_BLACKWELL":
            raise Reject("COMPUTE_BACKEND_NOT_APPROVED")
        if compute["admission_id"] != identity["admission_id"]:
            raise Reject("CANDIDATE_MISMATCH")
        runtime_digest = _file_digest(root, expected["runtime_evidence_path"])
        if runtime_digest != compute["runtime_evidence_sha256"]:
            raise Reject("RUNTIME_EVIDENCE_MISMATCH")
        if now - compute["runtime_qualified_at_epoch"] > compute["max_runtime_evidence_age_seconds"]:
            raise Reject("RUNTIME_EVIDENCE_STALE")

        if trust["nonce_ledger_sha256"] != nonce_ledger_sha256:
            raise Reject("NONCE_LEDGER_UNAVAILABLE")
        ledger, _ledger_raw = _load_pinned_json(
            nonce_ledger_path, nonce_ledger_sha256, "NONCE_LEDGER_UNAVAILABLE"
        )
        _require_ledger(ledger)
        if ledger["namespace_sha256"] != payload["replay"]["nonce_ledger_namespace_sha256"]:
            raise Reject("NONCE_LEDGER_UNAVAILABLE")
        if identity["attempt_nonce"] in ledger["consumed_nonces"]:
            raise Reject("NONCE_REPLAYED")

        receipt = _receipt(
            "ADMITTED_FOR_SIGNED_SCOPE",
            ["ADMITTED_FOR_SIGNED_SCOPE"],
            "VERIFIED",
            fields,
            now,
            verifier_commit,
        )
        return ADMIT_EXIT, receipt
    except Reject as exc:
        status = exc.signature_status
        if signature_status == "VERIFIED" and status == "SIGNATURE_NOT_CHECKED":
            status = "VERIFIED"
        receipt = _receipt("HOLD", [exc.code], status, fields, now, verifier_commit)
        return exc.exit_code, receipt
    except Exception:
        receipt = _receipt("HOLD", ["INTERNAL_ERROR"], "SIGNATURE_NOT_CHECKED", fields, now, verifier_commit)
        return ERROR_EXIT, receipt


def _manifest_digest(manifest, relative):
    files = manifest.get("files")
    if type(files) is dict and relative in files:
        value = files[relative]
        if type(value) is str:
            return value
        if type(value) is dict and type(value.get("sha256")) is str:
            return value["sha256"]
    training = manifest.get("training_data")
    if type(training) is dict and type(training.get("files")) is dict and relative in training["files"]:
        value = training["files"][relative]
        if type(value) is dict and type(value.get("sha256")) is str:
            return value["sha256"]
        if type(value) is str:
            return value
    return None


def _require_trust_root(trust):
    if type(trust) is not dict:
        raise Reject("TRUST_ROOT_UNAVAILABLE")
    needed = {
        "schema", "keys", "revocation_list_sha256", "nonce_ledger_sha256",
        "expected_context_sha256", "allowed_clock_skew_seconds", "max_admission_age_seconds",
    }
    if set(trust) != needed or trust.get("schema") != "szl.legacy.per-candidate-admission-trust-root/v1":
        raise Reject("TRUST_ROOT_UNAVAILABLE")
    if type(trust["keys"]) is not list or not trust["keys"]:
        raise Reject("TRUST_ROOT_UNAVAILABLE")
    for key in trust["keys"]:
        if type(key) is not dict or set(key) != {"key_id", "public_key_hex", "trust"}:
            raise Reject("TRUST_ROOT_UNAVAILABLE")
        if type(key["key_id"]) is not str or type(key["trust"]) is not str:
            raise Reject("TRUST_ROOT_UNAVAILABLE")
        if not _is_hex(key["public_key_hex"], 64):
            raise Reject("TRUST_ROOT_UNAVAILABLE")
    for name in ("revocation_list_sha256", "nonce_ledger_sha256", "expected_context_sha256"):
        if not _is_hex(trust[name], 64):
            raise Reject("TRUST_ROOT_UNAVAILABLE")
    for name in ("allowed_clock_skew_seconds", "max_admission_age_seconds"):
        if type(trust[name]) is not int or type(trust[name]) is bool or trust[name] < 0:
            raise Reject("TRUST_ROOT_UNAVAILABLE")


def _require_revocation(revocation):
    if type(revocation) is not dict:
        raise Reject("REVOCATION_STATE_UNAVAILABLE")
    needed = {"schema", "revocation_epoch", "issued_at_epoch", "max_age_seconds", "revoked_key_ids"}
    if set(revocation) != needed or revocation.get("schema") != "szl.legacy.per-candidate-revocation-list/v1":
        raise Reject("REVOCATION_STATE_UNAVAILABLE")
    if type(revocation["revoked_key_ids"]) is not list or any(type(x) is not str for x in revocation["revoked_key_ids"]):
        raise Reject("REVOCATION_STATE_UNAVAILABLE")
    for name in ("revocation_epoch", "issued_at_epoch", "max_age_seconds"):
        if type(revocation[name]) is not int or type(revocation[name]) is bool or revocation[name] < 0:
            raise Reject("REVOCATION_STATE_UNAVAILABLE")


def _require_ledger(ledger):
    if type(ledger) is not dict:
        raise Reject("NONCE_LEDGER_UNAVAILABLE")
    needed = {"schema", "namespace_sha256", "consumed_nonces"}
    if set(ledger) != needed or ledger.get("schema") != "szl.legacy.per-candidate-nonce-ledger/v1":
        raise Reject("NONCE_LEDGER_UNAVAILABLE")
    if not _is_hex(ledger["namespace_sha256"], 64):
        raise Reject("NONCE_LEDGER_UNAVAILABLE")
    if type(ledger["consumed_nonces"]) is not list or any(not _is_hex(x, 64) for x in ledger["consumed_nonces"]):
        raise Reject("NONCE_LEDGER_UNAVAILABLE")


def _require_expected(expected):
    if type(expected) is not dict:
        raise Reject("TRUST_ROOT_UNAVAILABLE")
    needed = {
        "schema", "candidate_id", "source_revision", "source_tree",
        "checked_out_revision", "checked_out_tree", "entrypoint_path", "mode",
        "candidate_root", "split_assignment_path", "runtime_evidence_path",
    }
    if set(expected) != needed or expected.get("schema") != "szl.legacy.per-candidate-admission-expected-context/v1":
        raise Reject("TRUST_ROOT_UNAVAILABLE")
    if expected["mode"] not in ("SMOKE", "FULL"):
        raise Reject("MODE_MISMATCH")
    if type(expected["candidate_root"]) is not str or expected["candidate_root"] == "":
        raise Reject("TRUST_ROOT_UNAVAILABLE")


def enforce_training_entry_hold():
    """Fail closed before candidate, data, model, GPU, or output access.

    A verifier decision is not launch authority while the production trust root
    is unenrolled and this change is unreviewed. confirmed_by_owner,
    --confirm-binding, and SZL_CONFIRM_BINDINGS grant nothing.
    """
    sys.stderr.write("HOLD_PER_CANDIDATE_REVIEW_NOT_WIRED: no smoke or full training\n")
    raise SystemExit(HOLD_EXIT)


def _parse_args(argv):
    args = {
        "envelope": None,
        "trust_root": None,
        "trust_root_sha256": None,
        "revocation_list": None,
        "revocation_list_sha256": None,
        "nonce_ledger": None,
        "nonce_ledger_sha256": None,
        "expected_context": None,
        "expected_context_sha256": None,
        "receipt": None,
        "verifier_commit": None,
    }
    names = {
        "--envelope": "envelope",
        "--trust-root": "trust_root",
        "--trust-root-sha256": "trust_root_sha256",
        "--revocation-list": "revocation_list",
        "--revocation-list-sha256": "revocation_list_sha256",
        "--nonce-ledger": "nonce_ledger",
        "--nonce-ledger-sha256": "nonce_ledger_sha256",
        "--expected-context": "expected_context",
        "--expected-context-sha256": "expected_context_sha256",
        "--receipt": "receipt",
        "--verifier-commit": "verifier_commit",
    }
    i = 0
    while i < len(argv):
        token = argv[i]
        if token not in names or i + 1 >= len(argv):
            raise Reject("INTERNAL_ERROR", ERROR_EXIT)
        args[names[token]] = argv[i + 1]
        i += 2
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    receipt_path = None
    try:
        args = _parse_args(argv)
        receipt_path = args["receipt"]
        if args["envelope"] is None:
            envelope_bytes = None
        else:
            try:
                envelope_bytes = Path(args["envelope"]).read_bytes()
            except OSError:
                envelope_bytes = None
                code, receipt = ERROR_EXIT, _receipt(
                    "HOLD", ["BYTES_REQUIRED"], "SIGNATURE_NOT_CHECKED", {}, None, args["verifier_commit"]
                )
                return _emit(receipt, receipt_path, code)
        code, receipt = verify_admission(
            envelope_bytes,
            trust_root_path=args["trust_root"],
            trust_root_sha256=args["trust_root_sha256"],
            revocation_path=args["revocation_list"],
            revocation_sha256=args["revocation_list_sha256"],
            nonce_ledger_path=args["nonce_ledger"],
            nonce_ledger_sha256=args["nonce_ledger_sha256"],
            expected_context_path=args["expected_context"],
            expected_context_sha256=args["expected_context_sha256"],
            verifier_commit=args["verifier_commit"],
        )
    except Reject as exc:
        code = exc.exit_code
        receipt = _receipt("HOLD", [exc.code], exc.signature_status, {}, None, None)
    except Exception:
        code = ERROR_EXIT
        receipt = _receipt("HOLD", ["INTERNAL_ERROR"], "SIGNATURE_NOT_CHECKED", {}, None, None)
    return _emit(receipt, receipt_path, code)


def _emit(receipt, receipt_path, code):
    rendered = _canonical(receipt) + b"\n"
    if receipt_path:
        try:
            Path(receipt_path).write_bytes(rendered)
        except OSError:
            # A requested receipt that cannot be written is not an admission.
            receipt = _receipt(
                "HOLD",
                ["INTERNAL_ERROR"],
                "SIGNATURE_NOT_CHECKED",
                {},
                None,
                receipt.get("verifier_commit"),
            )
            sys.stdout.buffer.write(_canonical(receipt) + b"\n")
            return ERROR_EXIT
    sys.stdout.buffer.write(rendered)
    return code


if __name__ == "__main__":
    sys.exit(main())
