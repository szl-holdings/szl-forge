#!/usr/bin/env python3
"""Offline tests for the per-candidate admission verifier. Synthetic keys only."""

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

HERE = Path(__file__).resolve().parent
VERIFIER = HERE.parent / "admission_verifier.py"
REPO = HERE.parents[2]

sys.path.insert(0, str(HERE.parent))
import admission_verifier as av  # noqa: E402

NOW = 1_800_000_000
DOMAIN = b"SZL-LEGACY-PER-CANDIDATE-TRAINING-ADMISSION-V1\x00"
V4_DOMAIN = b"SZL-RECEIPTAGENT-V4-SUPERVISED-GPU-SMOKE-V1\x00"
NATIVE_V4_DOMAIN = b"SZL-RECEIPTAGENT-V4-NATIVE-ADMISSION-V1\x00"


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.candidate = self.root / "candidate"
        self.candidate.mkdir()
        self.entry = b"print('synthetic entrypoint')\n"
        self.train = b'{"text":"train"}\n'
        self.dev = b'{"text":"dev"}\n'
        self.assignment = b"row-assignment-v1\n"
        self.runtime = b"runtime-evidence-v1\n"
        (self.candidate / "train_candidate.py").write_bytes(self.entry)
        (self.candidate / "train.jsonl").write_bytes(self.train)
        (self.candidate / "dev.jsonl").write_bytes(self.dev)
        (self.candidate / "assignment.bin").write_bytes(self.assignment)
        (self.candidate / "runtime.json").write_bytes(self.runtime)
        (self.candidate / "candidate.json").write_text(json.dumps({
            "candidate_id": "cand-a",
            "confirmed_by_owner": True,
            "files": {
                "train.jsonl": sha(self.train),
                "dev.jsonl": sha(self.dev),
            },
        }), encoding="utf-8")
        self.private = Ed25519PrivateKey.generate()
        self.public = self.private.public_key().public_bytes_raw()
        self.other = Ed25519PrivateKey.generate()
        self.namespace = sha(b"nonce-namespace")
        self.payload = self._payload()
        self.write_side_files()

    def _payload(self):
        return {
            "identity": {
                "schema_version": "szl.legacy.per-candidate-admission/v1",
                "profile": "SZL_LEGACY_PER_CANDIDATE_ADMISSION_V1",
                "candidate_id": "cand-a",
                "admission_id": "adm-1",
                "attempt_nonce": "ab" * 32,
                "signer_key_id": "test-key-1",
                "mode": "SMOKE",
                "issued_at_epoch": NOW - 10,
                "not_before_epoch": NOW - 10,
                "expires_at_epoch": NOW + 1000,
                "one_use": True,
            },
            "source": {
                "repository": "szl-holdings/szl-forge",
                "revision": "11" * 20,
                "tree": "22" * 20,
                "entrypoint_path": "train_candidate.py",
                "entrypoint_sha256": sha(self.entry),
                "code_closure": [{"path": "train_candidate.py", "sha256": sha(self.entry)}],
            },
            "datasets": [{
                "dataset_id": "ds-1",
                "source_type": "LOCAL_OWNER_CORPUS",
                "revision": "CONTENT_ADDRESSED",
                "family_id": "fam-1",
                "files": [
                    {"split": "train", "path": "train.jsonl", "sha256": sha(self.train), "rows": 1},
                    {"split": "dev", "path": "dev.jsonl", "sha256": sha(self.dev), "rows": 1},
                ],
            }],
            "rights": [{
                "dataset_id": "ds-1",
                "basis": "PROJECT_AUTHORED",
                "license_spdx": "Apache-2.0",
                "terms_sha256": "33" * 32,
                "allowed_use": ["TRAINING"],
                "rights_evidence_sha256": "44" * 32,
                "reviewed_by": "rights-reviewer",
            }],
            "provenance": {
                "generation_receipt_sha256": "55" * 32,
                "binding_status_at_generation": "UNVERIFIED",
                "lineage": ["src-1"],
            },
            "splits": {
                "assignment_sha256": sha(self.assignment),
                "train_rows": 1,
                "dev_rows": 1,
                "test_rows": 0,
                "split_policy_sha256": "66" * 32,
            },
            "leakage": {
                "adjudicator_id": "leakage-adjudicator",
                "report_sha256": "77" * 32,
                "verdict": "PASS",
                "checks": {
                    "exact_duplicates": "PASS",
                    "near_duplicates": "PASS",
                    "mixed_families": "PASS",
                    "heldout_in_train": "PASS",
                    "override_rows": "PASS",
                },
                "curriculum_digests": [sha(self.train), sha(self.dev)],
                "adjudicated_at_epoch": NOW - 20,
            },
            "operator": {"operator_id": "operator-1", "intent": "SMOKE", "purpose": "synthetic admission test"},
            "compute": {
                "admission_id": "adm-1",
                "backend": "LOCAL_BLACKWELL",
                "host_id": "forever-home",
                "device_uuid_sha256": "88" * 32,
                "dependency_lock_sha256": "99" * 32,
                "runtime_evidence_sha256": sha(self.runtime),
                "runtime_qualified_at_epoch": NOW - 30,
                "max_runtime_evidence_age_seconds": 10000,
                "cost_cap_minor_units": 0,
                "wall_seconds_cap": 60,
            },
            "revocation": {"revocation_list_sha256": "00" * 32, "revocation_epoch": 1},
            "replay": {"nonce_ledger_namespace_sha256": self.namespace},
        }

    def write_side_files(self, *, trust_label="INDEPENDENTLY_PINNED", revoked=None, consumed=None, expected_overrides=None, key_id="test-key-1", public=None):
        revocation = {
            "schema": "szl.legacy.per-candidate-revocation-list/v1",
            "revocation_epoch": 1,
            "issued_at_epoch": NOW - 5,
            "max_age_seconds": 100000,
            "revoked_key_ids": list(revoked or []),
        }
        rev_raw = canon(revocation)
        (self.root / "revocation.json").write_bytes(rev_raw)
        self.payload["revocation"]["revocation_list_sha256"] = sha(rev_raw)
        ledger = {
            "schema": "szl.legacy.per-candidate-nonce-ledger/v1",
            "namespace_sha256": self.namespace,
            "consumed_nonces": list(consumed or []),
        }
        led_raw = canon(ledger)
        (self.root / "nonce.json").write_bytes(led_raw)
        expected = {
            "schema": "szl.legacy.per-candidate-admission-expected-context/v1",
            "candidate_id": "cand-a",
            "source_revision": "11" * 20,
            "source_tree": "22" * 20,
            "checked_out_revision": "11" * 20,
            "checked_out_tree": "22" * 20,
            "entrypoint_path": "train_candidate.py",
            "mode": "SMOKE",
            "candidate_root": str(self.candidate),
            "split_assignment_path": "assignment.bin",
            "runtime_evidence_path": "runtime.json",
        }
        if expected_overrides:
            expected.update(expected_overrides)
        exp_raw = canon(expected)
        (self.root / "expected.json").write_bytes(exp_raw)
        pub = public if public is not None else self.public
        trust = {
            "schema": "szl.legacy.per-candidate-admission-trust-root/v1",
            "keys": [{"key_id": key_id, "public_key_hex": pub.hex(), "trust": trust_label}],
            "revocation_list_sha256": sha(rev_raw),
            "nonce_ledger_sha256": sha(led_raw),
            "expected_context_sha256": sha(exp_raw),
            "allowed_clock_skew_seconds": 30,
            "max_admission_age_seconds": 5000,
        }
        trust_raw = canon(trust)
        (self.root / "trust.json").write_bytes(trust_raw)
        self.pins = {
            "trust": sha(trust_raw),
            "revocation": sha(rev_raw),
            "nonce": sha(led_raw),
            "expected": sha(exp_raw),
        }

    def envelope(self, payload=None, *, signer=None, domain=DOMAIN, profile=None, algorithm="Ed25519", drop_signature=False, embed_key=False, key_id="test-key-1"):
        payload = copy.deepcopy(self.payload if payload is None else payload)
        signer = self.private if signer is None else signer
        signature = signer.sign(domain + canon(payload)).hex()
        env = {
            "profile": profile or "SZL_LEGACY_PER_CANDIDATE_ADMISSION_V1",
            "payload": payload,
            "signature": {"algorithm": algorithm, "key_id": key_id, "value": signature},
        }
        if drop_signature:
            env.pop("signature")
        if embed_key:
            env["public_key"] = signer.public_key().public_bytes_raw().hex()
        return canon(env)

    def verify(self, raw, **kwargs):
        params = dict(
            trust_root_path=str(self.root / "trust.json"),
            trust_root_sha256=self.pins["trust"],
            revocation_path=str(self.root / "revocation.json"),
            revocation_sha256=self.pins["revocation"],
            nonce_ledger_path=str(self.root / "nonce.json"),
            nonce_ledger_sha256=self.pins["nonce"],
            expected_context_path=str(self.root / "expected.json"),
            expected_context_sha256=self.pins["expected"],
            now_epoch=NOW,
            verifier_commit="aa" * 20,
        )
        params.update(kwargs)
        return av.verify_admission(raw, **params)


class AdmissionMatrix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def assertHold(self, code, receipt, reason, allowed_exit=(3, 4)):
        self.assertIn(code, allowed_exit, receipt)
        self.assertEqual(receipt["decision"], "HOLD", receipt)
        self.assertIn(reason, receipt["reason_codes"], receipt)
        self.assertNotEqual(code, 0)

    def test_n01_positive(self):
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertEqual(code, 0, receipt)
        self.assertEqual(receipt["decision"], "ADMITTED_FOR_SIGNED_SCOPE")
        self.assertEqual(receipt["signature_status"], "VERIFIED")

    def test_n02_payload_byte_changed(self):
        raw = self.fx.envelope()
        env = json.loads(raw)
        env["payload"]["operator"]["purpose"] = "changed purpose"
        # keep original signature
        original = json.loads(raw)
        env["signature"] = original["signature"]
        code, receipt = self.fx.verify(canon(env))
        self.assertHold(code, receipt, "SIGNATURE_INVALID")

    def test_n03_signature_byte_changed(self):
        env = json.loads(self.fx.envelope())
        sig = env["signature"]["value"]
        env["signature"]["value"] = ("0" if sig[0] != "0" else "1") + sig[1:]
        code, receipt = self.fx.verify(canon(env))
        self.assertHold(code, receipt, "SIGNATURE_INVALID")

    def test_n04_signature_removed(self):
        code, receipt = self.fx.verify(self.fx.envelope(drop_signature=True))
        self.assertIn(code, (3, 4))
        self.assertEqual(receipt["decision"], "HOLD")
        self.assertTrue(set(receipt["reason_codes"]) & {"ENVELOPE_FIELDS", "SIGNATURE_ABSENT"})
        self.assertEqual(receipt["signature_status"], "SIGNATURE_ABSENT")

    def test_n05_algorithm(self):
        for alg in ("EdDSA", "ed25519", "ECDSA-P256"):
            env = json.loads(self.fx.envelope())
            env["signature"]["algorithm"] = alg
            code, receipt = self.fx.verify(canon(env))
            self.assertHold(code, receipt, "ALGORITHM_NOT_ALLOWED")

    def test_n06_unpinned_key(self):
        self.fx.payload["identity"]["signer_key_id"] = "other-key"
        raw = self.fx.envelope(signer=self.fx.other, key_id="other-key")
        code, receipt = self.fx.verify(raw)
        self.assertHold(code, receipt, "KEY_NOT_PINNED")

    def test_n07_embedded_key_ignored(self):
        self.fx.payload["identity"]["signer_key_id"] = "other-key"
        raw = self.fx.envelope(signer=self.fx.other, key_id="other-key", embed_key=True)
        code, receipt = self.fx.verify(raw)
        self.assertHold(code, receipt, "KEY_NOT_PINNED")

    def test_n08_not_independently_pinned(self):
        self.fx.write_side_files(trust_label="CALLER_SUPPLIED")
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "KEY_NOT_INDEPENDENTLY_PINNED")

    def test_n09_revoked(self):
        self.fx.write_side_files(revoked=["test-key-1"])
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "KEY_REVOKED")

    def test_n10_revocation_unavailable(self):
        code, receipt = self.fx.verify(self.fx.envelope(), revocation_path=str(self.fx.root / "missing.json"))
        self.assertHold(code, receipt, "REVOCATION_STATE_UNAVAILABLE")
        code, receipt = self.fx.verify(self.fx.envelope(), revocation_sha256="ff" * 32)
        self.assertHold(code, receipt, "REVOCATION_STATE_UNAVAILABLE")

    def test_n11_trust_root(self):
        code, receipt = self.fx.verify(self.fx.envelope(), trust_root_path=str(self.fx.root / "missing.json"))
        self.assertHold(code, receipt, "TRUST_ROOT_UNAVAILABLE")
        code, receipt = self.fx.verify(self.fx.envelope(), trust_root_sha256="ff" * 32)
        self.assertHold(code, receipt, "TRUST_ROOT_UNAVAILABLE")

    def test_n12_v4_sidecar_domain(self):
        code, receipt = self.fx.verify(self.fx.envelope(domain=V4_DOMAIN))
        self.assertHold(code, receipt, "SIGNATURE_INVALID")

    def test_n13_native_v4_domain(self):
        code, receipt = self.fx.verify(self.fx.envelope(domain=NATIVE_V4_DOMAIN))
        self.assertHold(code, receipt, "SIGNATURE_INVALID")

    def test_n14_profile(self):
        code, receipt = self.fx.verify(self.fx.envelope(profile="SZL_RECEIPTAGENT_V4_ASCII_JSON_V1"))
        self.assertHold(code, receipt, "PROFILE_MISMATCH")

    def test_n15_candidate_mismatch(self):
        self.fx.write_side_files(expected_overrides={"candidate_id": "cand-b"})
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "CANDIDATE_MISMATCH")

    def test_n16_source_revision(self):
        self.fx.write_side_files(expected_overrides={"source_revision": "33" * 20})
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "SOURCE_REVISION_MISMATCH")
        self.fx.write_side_files(expected_overrides={"checked_out_tree": "44" * 20})
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "SOURCE_TREE_MISMATCH")

    def test_n17_entrypoint_changed(self):
        (self.fx.candidate / "train_candidate.py").write_bytes(b"changed\n")
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "ENTRYPOINT_MISMATCH")

    def test_n18_mode_mismatch(self):
        self.fx.write_side_files(expected_overrides={"mode": "FULL"})
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "MODE_MISMATCH")

    def test_n19_nonce_replayed(self):
        self.fx.write_side_files(consumed=["ab" * 32])
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "NONCE_REPLAYED")

    def test_n20_nonce_ledger_missing(self):
        code, receipt = self.fx.verify(self.fx.envelope(), nonce_ledger_path=None, nonce_ledger_sha256=None)
        self.assertHold(code, receipt, "NONCE_LEDGER_UNAVAILABLE")

    def test_n21_expired(self):
        code, receipt = self.fx.verify(self.fx.envelope(), now_epoch=NOW + 5000)
        self.assertHold(code, receipt, "EXPIRED")

    def test_n22_not_before(self):
        self.fx.payload["identity"]["not_before_epoch"] = NOW + 50
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "NOT_YET_VALID")

    def test_n23_issued_future(self):
        self.fx.payload["identity"]["issued_at_epoch"] = NOW + 500
        self.fx.payload["identity"]["not_before_epoch"] = NOW - 10
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "ISSUED_IN_FUTURE")

    def test_n24_too_old(self):
        self.fx.payload["identity"]["issued_at_epoch"] = NOW - 9000
        self.fx.payload["identity"]["not_before_epoch"] = NOW - 9000
        self.fx.payload["identity"]["expires_at_epoch"] = NOW + 1000
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "ADMISSION_TOO_OLD")

    def test_n25_clock(self):
        code, receipt = self.fx.verify(self.fx.envelope(), clock_available=False)
        self.assertHold(code, receipt, "CLOCK_UNAVAILABLE")

    def test_n26_dataset_changed(self):
        (self.fx.candidate / "train.jsonl").write_bytes(b"changed\n")
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "DIGEST_MISMATCH")

    def test_n27_dataset_missing(self):
        (self.fx.candidate / "train.jsonl").unlink()
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "FILE_MISSING")

    def test_n28_digest_noncanonical(self):
        for bad in ("AA" * 32, "ab" * 31, "", None, 1):
            payload = copy.deepcopy(self.fx.payload)
            payload["datasets"][0]["files"][0]["sha256"] = bad
            code, receipt = self.fx.verify(self.fx.envelope(payload))
            self.assertIn(code, (3, 4), receipt)
            self.assertEqual(receipt["decision"], "HOLD")
            self.assertTrue(set(receipt["reason_codes"]) & {"DIGEST_NONCANONICAL", "SCHEMA_TYPE", "SCHEMA_STRING_PATTERN"}, receipt)

    def test_n29_revision_not_immutable(self):
        for rev in ("main", "v1.0", "abc123"):
            payload = copy.deepcopy(self.fx.payload)
            payload["datasets"][0]["source_type"] = "GITHUB"
            payload["datasets"][0]["revision"] = rev
            code, receipt = self.fx.verify(self.fx.envelope(payload))
            self.assertHold(code, receipt, "REVISION_NOT_IMMUTABLE")

    def test_n30_rights_missing(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["rights"] = []
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "RIGHTS_MISSING")

    def test_n31_rights_basis(self):
        for basis in ("OPERATOR_DECLARED", "UNVERIFIED"):
            payload = copy.deepcopy(self.fx.payload)
            payload["rights"][0]["basis"] = basis
            code, receipt = self.fx.verify(self.fx.envelope(payload))
            self.assertHold(code, receipt, "RIGHTS_BASIS_NOT_ACCEPTED")

    def test_n32_rights_use(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["rights"][0]["allowed_use"] = ["EVAL"]
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "RIGHTS_USE_NOT_ALLOWED")

    def test_n33_mixed_family(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["checks"]["mixed_families"] = "FAIL"
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "MIXED_FAMILY")

    def test_n34_near_duplicate(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["checks"]["near_duplicates"] = "FAIL"
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "NEAR_DUPLICATE")

    def test_n35_override(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["checks"]["override_rows"] = "FAIL"
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "LEAKAGE_CHECK_FAILED")

    def test_n36_leakage_verdict(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["verdict"] = "FAIL"
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "LEAKAGE_NOT_PASS")

    def test_n37_adjudicator(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["adjudicator_id"] = "operator-1"
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "LEAKAGE_ADJUDICATOR_NOT_INDEPENDENT")

    def test_n38_leakage_digests(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["leakage"]["curriculum_digests"] = ["12" * 32]
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "LEAKAGE_DIGEST_MISMATCH")

    def test_n39_split_assignment(self):
        (self.fx.candidate / "assignment.bin").write_bytes(b"other\n")
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "SPLIT_ASSIGNMENT_MISMATCH")

    def test_n40_runtime_mismatch(self):
        (self.fx.candidate / "runtime.json").write_bytes(b"other\n")
        code, receipt = self.fx.verify(self.fx.envelope())
        self.assertHold(code, receipt, "RUNTIME_EVIDENCE_MISMATCH")

    def test_n41_runtime_stale(self):
        payload = copy.deepcopy(self.fx.payload)
        payload["compute"]["runtime_qualified_at_epoch"] = NOW - 20000
        code, receipt = self.fx.verify(self.fx.envelope(payload))
        self.assertHold(code, receipt, "RUNTIME_EVIDENCE_STALE")

    def test_n42_backend(self):
        for backend in ("LAPTOP", "BREV"):
            payload = copy.deepcopy(self.fx.payload)
            payload["compute"]["backend"] = backend
            code, receipt = self.fx.verify(self.fx.envelope(payload))
            self.assertHold(code, receipt, "COMPUTE_BACKEND_NOT_APPROVED")

    def test_n43_duplicate_key(self):
        raw = self.fx.envelope()
        raw = raw.replace(b'{"payload":', b'{"profile":"SZL_LEGACY_PER_CANDIDATE_ADMISSION_V1","payload":', 1)
        code, receipt = self.fx.verify(raw)
        self.assertHold(code, receipt, "DUPLICATE_KEY")

    def test_n44_noncanonical_whitespace(self):
        # trailing space is trailing bytes; also insert space after colon
        spaced = self.fx.envelope().replace(b":", b": ", 1)
        code, receipt = self.fx.verify(spaced)
        self.assertHold(code, receipt, "NONCANONICAL_BYTES")

    def test_n45_bom(self):
        code, receipt = self.fx.verify(b"\xef\xbb\xbf" + self.fx.envelope())
        self.assertHold(code, receipt, "BOM_FORBIDDEN")

    def test_n46_invalid_utf8(self):
        code, receipt = self.fx.verify(b"\xff" + self.fx.envelope())
        self.assertHold(code, receipt, "INVALID_UTF8")

    def test_n47_integer_limit(self):
        raw = b'{"n":' + b"9" * 5000 + b"}"
        code, receipt = self.fx.verify(raw)
        self.assertHold(code, receipt, "INTEGER_LIMIT")

    def test_n48_float(self):
        code, receipt = self.fx.verify(b'{"n":1.5}')
        self.assertIn(code, (3, 4))
        self.assertEqual(receipt["decision"], "HOLD")
        self.assertTrue(set(receipt["reason_codes"]) & {"JSON_SYNTAX", "SCHEMA_TYPE"})

    def test_n49_trailing(self):
        code, receipt = self.fx.verify(self.fx.envelope() + b"{}")
        self.assertHold(code, receipt, "NONCANONICAL_BYTES")

    def test_n50_limits(self):
        code, receipt = self.fx.verify(b"{" + b" " * 70000)
        self.assertHold(code, receipt, "ENVELOPE_TOO_LARGE")
        deep = b"[" * 14 + b"0" + b"]" * 14
        code, receipt = self.fx.verify(deep)
        self.assertHold(code, receipt, "DEPTH_LIMIT")

    def test_n51_unknown_field(self):
        env = json.loads(self.fx.envelope())
        env["payload"]["extra"] = "no"
        code, receipt = self.fx.verify(canon(env))
        self.assertHold(code, receipt, "SCHEMA_FIELDS")

    def test_n52_missing_field(self):
        env = json.loads(self.fx.envelope())
        del env["payload"]["operator"]["purpose"]
        code, receipt = self.fx.verify(canon(env))
        self.assertHold(code, receipt, "SCHEMA_FIELDS")

    def test_n53_confirmed_by_owner_without_envelope(self):
        code, receipt = self.fx.verify(None)
        self.assertIn(code, (3, 4))
        self.assertEqual(receipt["decision"], "HOLD")

    def test_n57_no_assert(self):
        tree = ast.parse(VERIFIER.read_text(encoding="utf-8"))
        found = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(found, [])

    def test_n55_crypto_version(self):
        import cryptography
        if cryptography.__version__ != "50.0.0":
            code, receipt = self.fx.verify(self.fx.envelope())
            self.assertHold(code, receipt, "CRYPTO_BACKEND_VERSION_MISMATCH")


ENTRYPOINTS = [
    "tools/estate_payload/kit/train_candidate.py",
    "frontier/brain-navigator-r2-candidate-20261001/train_candidate.py",
    "frontier/szl-triage-qwen3-5-0-8b-lora-candidate-20261001/train_candidate.py",
    "frontier/szl-triage-qwen3-5-0-8b-lora-study5-candidate-20261001/train_candidate.py",
    "frontier/willay-candidate-20261001/train_candidate.py",
    "frontier/qwen35-receiptagent-v2/train_candidate.py",
    "frontier/qwen35-receiptagent-v3/train_candidate.py",
]


class EntryHoldTests(unittest.TestCase):
    def test_n58_entrypoints_hold_before_access(self):
        for rel in ENTRYPOINTS:
            path = REPO / rel
            self.assertTrue(path.is_file(), rel)
            text = path.read_text(encoding="utf-8")
            self.assertIn("enforce_training_entry_hold", text, rel)
            proc = subprocess.run(
                [sys.executable, "-B", str(path), "--smoke"],
                cwd=str(path.parent),
                capture_output=True,
                text=True,
                env={**os.environ, "SZL_CONFIRM_BINDINGS": "1"},
            )
            self.assertEqual(proc.returncode, 3, rel + proc.stderr + proc.stdout)
            combined = proc.stderr + proc.stdout
            self.assertIn("HOLD_PER_CANDIDATE_REVIEW_NOT_WIRED", combined, rel + combined)

    def test_receipt_write_failure_is_hold_exit_4(self):
        fx_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(fx_tmp.cleanup)
        fx = Fixture(fx_tmp.name)
        envelope = fx.root / "envelope.json"
        envelope.write_bytes(fx.envelope())
        blocked = fx.root / "receipt-dir"
        blocked.mkdir()
        cmd = [
            sys.executable, "-B", str(VERIFIER),
            "--envelope", str(envelope),
            "--trust-root", str(fx.root / "trust.json"),
            "--trust-root-sha256", fx.pins["trust"],
            "--revocation-list", str(fx.root / "revocation.json"),
            "--revocation-list-sha256", fx.pins["revocation"],
            "--nonce-ledger", str(fx.root / "nonce.json"),
            "--nonce-ledger-sha256", fx.pins["nonce"],
            "--expected-context", str(fx.root / "expected.json"),
            "--expected-context-sha256", fx.pins["expected"],
            "--verifier-commit", "aa" * 20,
            "--receipt", str(blocked),
        ]
        proc = subprocess.run(cmd, capture_output=True)
        self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
        receipt = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(receipt["decision"], "HOLD")
        self.assertIn("INTERNAL_ERROR", receipt["reason_codes"])
        self.assertTrue(blocked.is_dir())
        self.assertEqual(list(blocked.iterdir()), [])

    def test_entrypoints_enumerated(self):
        found = sorted(str(p.relative_to(REPO)) for p in (REPO / "frontier").glob("*/train_candidate.py"))
        expected = sorted(p for p in ENTRYPOINTS if p.startswith("frontier/"))
        self.assertEqual(found, expected)

    def test_ps1_does_not_enable_confirm_bindings(self):
        text = (REPO / "tools/estate_payload/SZL-PAYLOAD-V4.ps1").read_text(encoding="utf-8")
        self.assertNotIn("$env:SZL_CONFIRM_BINDINGS = $(if ($ConfirmBindings)", text)
        self.assertIn("$env:SZL_CONFIRM_BINDINGS = '0'", text)


if __name__ == "__main__":
    unittest.main()
