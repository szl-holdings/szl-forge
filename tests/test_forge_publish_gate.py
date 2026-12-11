import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forge_publish_gate as gate

MODEL = "a" * 64
ARTIFACT = "b" * 64
OTHER = "c" * 64


def make_receipt(**changes):
    body = {
        "schema_version": 1,
        "run_id": "run-001",
        "family": "vision",
        "model_sha256": MODEL,
        "artifact_sha256": ARTIFACT,
        "verdict": "PASS",
        "metrics": {"accuracy": 0.95, "loss": 0.1},
    }
    body.update(changes)
    body["receipt_sha256"] = gate.sha256_hex(gate.canonical_json({k: v for k, v in body.items() if k != "receipt_sha256"}))
    return body


def make_gate():
    ledger = gate.PublishLedger()
    policy = gate.GatePolicy(schema_version=1, min_metrics={"accuracy": 0.9, "loss": 0.05})
    return gate.ForgePublishGate({"vision": policy}, ledger), ledger


def decide(g, receipt=None, version="v1.0", family="vision", path="model.bin", model=MODEL, artifact=ARTIFACT):
    if receipt is None:
        receipt = make_receipt()
    return g.decide(family, version, path, receipt, model, artifact)


def allow(g, ledger, version="v1.0"):
    decision = decide(g, version=version)
    assert decision.allowed
    ledger.append_allow(decision)
    return decision


def assert_block(decision, reason):
    assert isinstance(decision, gate.PublishDecision)
    assert decision.allowed is False
    assert decision.reason == reason


def test_allow_green_receipt_and_verifiable_decision_hash():
    g, _ = make_gate()
    d = decide(g)
    assert d.allowed is True
    assert d.reason == "ALLOW_UPLOAD"
    assert d.repo_id == "SZLHOLDINGS/forge-vision"
    body = d.to_dict()
    supplied = body.pop("decision_sha256")
    assert supplied == gate.sha256_hex(gate.canonical_json(body))


def test_receipt_missing():
    g, _ = make_gate()
    assert_block(g.decide("vision", "v1.0", "model.bin", None, MODEL, ARTIFACT), "RECEIPT_MISSING")


def test_receipt_malformed_non_dict_and_bad_hash():
    g, _ = make_gate()
    assert_block(decide(g, receipt=[]), "RECEIPT_MALFORMED")
    receipt = make_receipt()
    receipt["receipt_sha256"] = "0" * 64
    assert_block(decide(g, receipt=receipt), "RECEIPT_MALFORMED")


def test_schema_version_mismatch():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(schema_version=2)), "SCHEMA_VERSION_MISMATCH")


def test_family_unknown():
    g, _ = make_gate()
    assert_block(decide(g, family="unknown", receipt=make_receipt(family="unknown")), "FAMILY_UNKNOWN")


def test_family_mismatch():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(family="other")), "FAMILY_MISMATCH")


def test_model_sha_malformed():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(model_sha256="ABC")), "MODEL_SHA_MALFORMED")


def test_model_sha_mismatch():
    g, _ = make_gate()
    assert_block(decide(g, model=OTHER), "MODEL_SHA_MISMATCH")


def test_artifact_sha_missing():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(artifact_sha256="")), "ARTIFACT_SHA_MISSING")
    assert_block(decide(g, artifact=None), "ARTIFACT_SHA_MISSING")


def test_verdict_not_pass():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(verdict="FAIL")), "VERDICT_NOT_PASS")


def test_threshold_missing():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(metrics={"accuracy": 0.95})), "THRESHOLD_MISSING")


def test_metric_non_numeric_and_bool_forbidden():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(metrics={"accuracy": True, "loss": 0.1})), "METRIC_NON_NUMERIC")
    assert_block(decide(g, receipt=make_receipt(metrics={"accuracy": "0.95", "loss": 0.1})), "METRIC_NON_NUMERIC")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_infinite_metrics_rejected(bad):
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(metrics={"accuracy": bad, "loss": 0.1})), "METRIC_NON_NUMERIC")


def test_metric_below_threshold():
    g, _ = make_gate()
    assert_block(decide(g, receipt=make_receipt(metrics={"accuracy": 0.89, "loss": 0.1})), "METRIC_BELOW_THRESHOLD")


@pytest.mark.parametrize("version", ["1.0", "v1", "v1.2.3", "vX.Y", "v1.0 ", "V1.0", None, 1.0])
def test_version_malformed(version):
    g, _ = make_gate()
    assert_block(decide(g, version=version), "VERSION_MALFORMED")


def test_version_regression_via_ledger():
    g, ledger = make_gate()
    allow(g, ledger, "v1.2")
    assert_block(decide(g, version="v1.1"), "VERSION_REGRESSION")
    assert_block(decide(g, version="v1.2"), "DUPLICATE_VERSION")


def test_duplicate_version_via_ledger():
    g, ledger = make_gate()
    allow(g, ledger, "v2.0")
    assert_block(decide(g, version="v2.0"), "DUPLICATE_VERSION")


def test_artifact_path_missing():
    g, _ = make_gate()
    assert_block(decide(g, path=""), "ARTIFACT_PATH_MISSING")
    assert_block(decide(g, path=None), "ARTIFACT_PATH_MISSING")


def test_version_monotonicity_v10_v12_v20():
    g, ledger = make_gate()
    for version in ["v1.0", "v1.2", "v2.0"]:
        d = decide(g, version=version)
        assert d.allowed
        ledger.append_allow(d)
    assert [e["version"] for e in ledger.entries_for("vision")] == ["v1.0", "v1.2", "v2.0"]


def test_hash_chain_verify_ok_and_append_only_indices():
    g, ledger = make_gate()
    first = allow(g, ledger, "v1.0")
    second = allow(g, ledger, "v1.1")
    entries = ledger.entries_for("vision")
    assert [e["entry_index"] for e in entries] == [0, 1]
    assert entries[0]["prev_entry_sha"] == gate.sha256_hex("")
    assert entries[1]["prev_entry_sha"] == entries[0]["entry_sha"]
    assert ledger.verify_ledger_chain() == {"ok": True, "length": 2, "first_bad_index": None, "reason": "OK"}
    snapshot = ledger.entries_for("vision")
    snapshot[0]["version"] = "v9.9"
    assert ledger.entries_for("vision")[0]["version"] == first.version
    assert second.decision_sha256 != first.decision_sha256


def test_tamper_detection_first_bad_index():
    g, ledger = make_gate()
    allow(g, ledger, "v1.0")
    allow(g, ledger, "v1.1")
    ledger._entries["vision"][1]["model_sha256"] = OTHER
    report = ledger.verify_ledger_chain()
    assert report["ok"] is False
    assert report["first_bad_index"] == 1
    assert report["reason"] == "HASH_MISMATCH"


def test_wrong_genesis():
    g, ledger = make_gate()
    allow(g, ledger)
    ledger._entries["vision"][0]["prev_entry_sha"] = "0" * 64
    report = ledger.verify_ledger_chain()
    assert report["ok"] is False
    assert report["first_bad_index"] == 0
    assert report["reason"] == "WRONG_GENESIS"


def test_truncation_detection_via_expected_length():
    g, ledger = make_gate()
    allow(g, ledger, "v1.0")
    allow(g, ledger, "v1.1")
    ledger._entries["vision"].pop()
    report = ledger.verify_ledger_chain(expected_lengths={"vision": 2})
    assert report["ok"] is False
    assert report["first_bad_index"] == 1
    assert report["reason"] == "TRUNCATION"


def test_sequence_gap_detection():
    g, ledger = make_gate()
    allow(g, ledger, "v1.0")
    allow(g, ledger, "v1.1")
    ledger._entries["vision"][1]["entry_index"] = 3
    report = ledger.verify_ledger_chain()
    assert report["ok"] is False
    assert report["first_bad_index"] == 1
    assert report["reason"] == "SEQUENCE_GAP"


@pytest.mark.parametrize("hostile", [None, {}, [], pytest.param("x" * 100000, id="very_long"), pytest.param("\u2603\ud83d\ude00", id="unicode_snowman"), pytest.param({"nested": [[{"junk": None}]]}, id="nested_junk")])
def test_decide_never_raises_on_hostile_receipts(hostile):
    g, _ = make_gate()
    d = g.decide("vision", "v1.0", "model.bin", hostile, MODEL, ARTIFACT)
    assert isinstance(d, gate.PublishDecision)
    assert d.allowed is False
    assert d.reason in gate.REASON_CODES


@pytest.mark.parametrize("hostile", [None, {}, [], pytest.param("x" * 100000, id="very_long"), pytest.param("\u2603\ud83d\ude00", id="unicode_snowman"), pytest.param({"nested": [[{"junk": None}]]}, id="nested_junk")])
def test_decide_never_raises_on_hostile_scalar_inputs(hostile):
    g, _ = make_gate()
    d = g.decide(hostile, hostile, hostile, hostile, hostile, hostile)
    assert isinstance(d, gate.PublishDecision)
    assert d.allowed is False
    assert d.reason in gate.REASON_CODES
    assert len(d.decision_sha256) == 64


def test_family_hygiene_duplicate_uppercase_unknown():
    g, _ = make_gate()
    policy = gate.GatePolicy(schema_version=1, min_metrics={"accuracy": 0.1})
    with pytest.raises(ValueError):
        g.register_family("vision", policy)
    with pytest.raises(ValueError):
        g.register_family("Vision", policy)
    with pytest.raises(ValueError):
        g.register_family("bad_name", policy)
    g.register_family("new-family-2", policy)
    assert_block(decide(g, family="missing"), "FAMILY_UNKNOWN")


def test_determinism_byte_identical_decisions():
    g, _ = make_gate()
    first = decide(g)
    second = decide(g)
    assert gate.canonical_json(first.to_dict()) == gate.canonical_json(second.to_dict())
    assert first.decision_sha256 == second.decision_sha256


def test_canonical_json_sorted_compact_ascii_and_hash_helpers():
    assert gate.canonical_json({"z": 1, "a": "\u2603"}) == '{"a":"\\u2603","z":1}'
    assert " " not in gate.canonical_json({"a": 1, "b": 2})
    assert gate.sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert gate.derive_seed("seed") == gate.sha256_hex("seed")[:8]


def test_policy_derives_repo_and_rejects_empty_metrics():
    policy = gate.GatePolicy(schema_version=3, min_metrics={"score": 1})
    assert policy.repo_id_for("family") == "SZLHOLDINGS/forge-family"
    with pytest.raises(ValueError):
        gate.GatePolicy(schema_version=1, min_metrics={})


def test_ledger_rejects_blocked_append():
    g, ledger = make_gate()
    blocked = decide(g, version="bad")
    with pytest.raises(ValueError):
        ledger.append_allow(blocked)
    assert ledger.verify_ledger_chain()["length"] == 0
