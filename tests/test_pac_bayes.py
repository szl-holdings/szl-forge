"""Synthetic arithmetic, refusal cases, and read-only parsing of existing receipts."""
import base64
import hashlib
import json
import math
import random
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from forge.evaluation import pac_bayes as pb


ROOT = Path(__file__).resolve().parents[1]
A, B, DATA = "a" * 64, "b" * 64, "d" * 64


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def test_hand_computed_dirac_posterior():
    # KL(point A || uniform) = log 2. Maurer slack = sqrt(log(800)/200).
    # Linear Catoni at lambda=2 gives (0.05 + 2 log(40)/100) / 0.75.
    result = pb.bounds(100, 0.05, math.log(2), 0.05, 2)
    assert result["maurer_pinsker"] == pytest.approx(0.2328197435681924)
    assert result["catoni_linear"] == pytest.approx(0.16503678544303832)
    assert pb.bounds(5, 1, 0, 0.05, 2)["maurer_pinsker"] == 1
    assert pb.bounds(6, 1, 0, 0.05, 2)["catoni_linear"] == 1


@pytest.mark.parametrize("n,risk,kl,delta,lam", [
    (0, 0, 0, 0.1, 2), (True, 0, 0, 0.1, 2), (10, 1.1, 0, 0.1, 2),
    (10, 0, -1, 0.1, 2), (10, 0, math.nan, 0.1, 2), (10, 0, 0, False, 2),
    (10, 0, 0, 1, 2), (10, 0, 0, 0.1, 0.5), (10, 0, 0, 0.1, math.inf),
])
def test_invalid_bound_parameters(n, risk, kl, delta, lam):
    with pytest.raises(ValueError):
        pb.bounds(n, risk, kl, delta, lam)


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    # Ephemeral test signer. No production signing credentials.
    signer = Ed25519PrivateKey.generate()
    der = signer.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    key = {
        "algo": "ed25519", "keyId": hashlib.sha256(der).hexdigest()[:16],
        "publicKeySpkiBase64": base64.b64encode(der).decode(),
    }
    owner = tmp_path / "test-owner.json"
    owner.write_bytes(encode(key))
    monkeypatch.setitem(pb.OWNERS, "szl-khipu-eval-receipt", owner)

    def signed(weights, successes, n=100, sample=DATA):
        payload = {
            "v": 1, "kind": "szl-khipu-eval-receipt", "keyId": key["keyId"],
            "trainingReceiptSha256": "c" * 64, "weightsArtifactSha256": weights,
            "datasets": {"adversarial.jsonl": sample},
            "abstainCorrect": successes, "abstainTotal": n,
            "evaluatedAt": "2026-01-03T00:00:00+00:00",
        }
        canonical = encode(payload)
        return encode({
            **key, "payload": payload, "canonical": canonical.decode(),
            "signatureBase64": base64.b64encode(signer.sign(canonical)).decode(),
        })

    plan = encode({
        "schema": "szl.pac-bayes-plan/v1", "metric": "abstain",
        "prior": {A: 1, B: 1}, "delta": 0.05, "lambda": 2,
        "fixed_at": "2026-01-01T00:00:00Z",
    })
    sample = {
        "schema": "szl.pac-bayes-sample/v1",
        "plan_sha256": hashlib.sha256(plan).hexdigest(), "dataset_sha256": DATA,
        "drawn_at": "2026-01-02T00:00:00Z", "iid": True, "independent_prior": True,
    }
    return plan, sample, signed


def test_gibbs_risk_on_shared_sample_and_reproducible_receipt(inputs, tmp_path, capsys):
    plan, sample, signed = inputs
    a, b = signed(A, 95), signed(B, 75)
    args = []
    for i, raw in enumerate([plan, encode(sample), encode({A: 3, B: 1}), a, b]):
        path = tmp_path / f"{i}.json"
        path.write_bytes(raw)
        args.append(str(path))
    assert pb.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["n"] == 100  # no double counting of shared examples
    assert result["empirical_risk"] == pytest.approx(0.10)
    assert result["kl_nats"] == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5))
    assert result["delta_per_bound"] == 0.05
    assert result["sources"][A]["receipt_sha256"] == hashlib.sha256(a).hexdigest()
    assert result["production_disposition"] == "HOLD"
    assert result["signature_status"] == "UNSIGNED_HONEST"
    single = pb.certificate(plan, encode(sample), encode({A: 1}), [a])
    assert single["kl_nats"] == pytest.approx(math.log(2))
    assert single["bounds"]["maurer_pinsker"] == pytest.approx(0.2328197435681924)


def test_do_not_substitute_output_kl_or_assume_provenance(inputs):
    plan, sample, signed = inputs
    a = signed(A, 95)
    for change in ({"iid": False}, {"independent_prior": 1}, {"plan_sha256": B},
                   {"dataset_sha256": A}, {"drawn_at": "2025-12-31T00:00:00Z"},
                   {"drawn_at": "2026-01-04T00:00:00Z"}):
        with pytest.raises(ValueError):
            pb.certificate(plan, encode({**sample, **change}), encode({A: 1}), [a])
    for posterior in ({"output_kl": 0.2}, {B: 1}, {A: True}, {A: 0}, {DATA: 1}):
        with pytest.raises(ValueError):
            pb.certificate(plan, encode(sample), encode(posterior), [a])
    with pytest.raises(ValueError, match="duplicate"):
        pb.certificate(plan, encode(sample), b'{"x": 1, "x": 2}', [a])


def test_reject_inconsistent_counts_duplicates_and_tampering(inputs):
    plan, sample, signed = inputs
    a = signed(A, 95)
    modified = json.loads(a)
    modified["payload"]["abstainCorrect"] = 99
    for b in (signed(B, 101), signed(B, True), signed(B, 1, n=99),
              signed(B, 25, sample=B), a, encode(modified)):
        with pytest.raises(ValueError):
            pb.certificate(plan, encode(sample), encode({A: 1, B: 1}), [a, b])
    modified["canonical"] = encode(modified["payload"]).decode()
    with pytest.raises(ValueError, match="signature"):
        pb.certificate(plan, encode(sample), encode({A: 1}), [encode(modified)])


@pytest.mark.parametrize("folder,metric,n", [
    ("khipu", "abstain", 6), ("receiptagent", "draft", 5),
])
def test_existing_signed_evaluation_format_without_asserting_iid(folder, metric, n):
    raw = (ROOT / folder / "eval_receipt.signed.json").read_bytes()
    assert pb.read_evaluation(raw, metric)["n"] == n
    with pytest.raises(ValueError):
        pb.certificate(b"{}", b"{}", b"{}", [raw])


def test_violation_frequency_for_sample_selected_point_posterior():
    # Two fixed equally likely hypotheses, both with population error 0.4.
    # Q selects the empirical winner. The sample-dependent choice costs log 2.
    delta, n, repeats = 0.05, 100, 1000
    violations = {"maurer_pinsker": 0, "catoni_linear": 0}
    for seed in range(repeats):
        rng = random.Random(seed)
        observed = min(sum(rng.random() < 0.4 for _ in range(n)) for _ in range(2))
        for name, bound in pb.bounds(n, observed / n, math.log(2), delta, 2).items():
            violations[name] += int(bound < 0.4)
    assert all(count / repeats <= delta for count in violations.values())
