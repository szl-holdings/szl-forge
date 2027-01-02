"""Offline PAC-Bayes arithmetic and signed Forge evaluation adapters.

The conditional receipt concerns one frozen binary loss and a finite family
of weight artifacts. No network, model loading, publication or release action.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_der_public_key


ROOT = Path(__file__).resolve().parents[2]
KHIPU = "szl-khipu-eval-receipt"
AGENT = "szl-forge-eval-receipt"
OWNERS = {
    KHIPU: ROOT / "khipu/owner_pubkey.json",
    AGENT: ROOT / "receiptagent/owner_pubkey.json",
}
# A single homogeneous split per bound. Never pool overlapping outcomes.
METRICS = {
    "abstain": (KHIPU, "adversarial.jsonl", "abstainTotal", "abstainCorrect"),
    "grounding": (KHIPU, "eval.jsonl", "groundingTotal", "groundingCorrect"),
    "refusal": (AGENT, "adversarial.jsonl", "adversarialTotal", "adversarialRefused"),
    "draft": (AGENT, "eval.jsonl", "evalTotal", "evalContractValid"),
}


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _small_sample_check(n: int) -> None:
    # Maurer (2004), Theorem 5 uses n >= 8. For the smaller Forge probe
    # counts, check the exact Bernoulli exponential moment C_n <= 2 sqrt(n).
    moment = sum(
        Fraction(math.comb(n, k) * k**k * (n - k)**(n - k), n**n)
        for k in range(n + 1)
    )
    if moment * moment > 4 * n:
        raise ValueError("small-sample moment exceeds the Maurer constant")


def bounds(n: int, risk: float, kl: float, delta: float, lam: float) -> dict:
    """Unit-loss arithmetic only. Delta applies separately to each inequality."""
    if type(n) is not int or not 0 < n <= 2**53:
        raise ValueError("invalid sample size")
    if not _number(risk) or not 0 <= risk <= 1 or not _number(kl) or kl < 0:
        raise ValueError("expected risk in [0,1] and nonnegative hypothesis KL")
    if not _number(delta) or not 0 < delta < 1 or not _number(lam) or lam <= 0.5:
        raise ValueError("expected 0 < delta < 1 and fixed lambda > 1/2")
    if n < 8:
        _small_sample_check(n)
    complexity = kl - math.log(delta)
    maurer = risk + math.sqrt((complexity + math.log(2 * math.sqrt(n))) / (2 * n))
    linear = (risk + lam * complexity / n) / (1 - 0.5 / lam)
    return {"maurer_pinsker": min(1.0, maurer), "catoni_linear": min(1.0, linear)}


def _unique(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError("duplicate JSON key")
        obj[name] = value
    return obj


def _reject_constant(value):
    raise ValueError("non-finite JSON value")


def _object(raw: bytes) -> dict:
    obj = json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _require_hash(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _time(value):
    if not isinstance(value, str):
        raise ValueError("missing time")
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("explicit time zone required")
    return result


def _distribution(masses: dict) -> dict:
    if not isinstance(masses, dict) or not masses:
        raise ValueError("supply positive integer masses over weight artifacts")
    for hypothesis, mass in masses.items():
        _require_hash(hypothesis)
        if type(mass) is not int or not 0 < mass <= 2**53:
            raise ValueError("each mass must be a positive integer")
    total = sum(masses.values())
    return {h: m / total for h, m in masses.items()}


def read_evaluation(raw: bytes, metric: str) -> dict:
    """Verify an existing signed evaluation with the matching repository key."""
    if metric not in METRICS:
        raise ValueError("unsupported binary metric")
    kind, dataset, total, correct = METRICS[metric]
    envelope = _object(raw)
    payload = envelope.get("payload")
    if not isinstance(payload, dict) or payload.get("kind") != kind:
        raise ValueError("receipt kind does not match the chosen loss")
    if type(payload.get("v")) is not int or payload["v"] != 1:
        raise ValueError("unsupported receipt version")
    owner = _object(OWNERS[kind].read_bytes())
    der = base64.b64decode(owner["publicKeySpkiBase64"], validate=True)
    key = load_der_public_key(der)
    if owner["algo"] != "ed25519" or not isinstance(key, Ed25519PublicKey):
        raise ValueError("unsupported owner key")
    if (envelope.get("publicKeySpkiBase64") != owner["publicKeySpkiBase64"]
            or any(obj.get("keyId") != _digest(der)[:16] for obj in (payload, owner, envelope))):
        raise ValueError("unexpected evaluation signer")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                           allow_nan=False, separators=(",", ":"))
    if envelope.get("canonical") != canonical:
        raise ValueError("inconsistent signed payload")
    try:
        key.verify(base64.b64decode(envelope["signatureBase64"], validate=True), canonical.encode())
    except InvalidSignature as exc:
        raise ValueError("invalid evaluation signature") from exc
    n, successes = payload[total], payload[correct]
    if type(n) is not int or type(successes) is not int or n <= 0 or not 0 <= successes <= n:
        raise ValueError("invalid evaluation counts")
    return {
        "receipt_sha256": _digest(raw),
        "key_id": owner["keyId"],
        "weights_sha256": _require_hash(payload["weightsArtifactSha256"]),
        "training_receipt_sha256": _require_hash(payload["trainingReceiptSha256"]),
        "dataset_sha256": _require_hash(payload["datasets"][dataset]),
        "evaluated_at": payload["evaluatedAt"],
        "n": n,
        "errors": n - successes,
    }


def certificate(plan_raw: bytes, sample_raw: bytes, posterior_raw: bytes,
                receipts: list[bytes]) -> dict:
    """Bound Gibbs risk conditional on externally reviewed sampling assertions."""
    plan, sample, posterior = map(_object, (plan_raw, sample_raw, posterior_raw))
    if (plan.get("schema") != "szl.pac-bayes-plan/v1"
            or set(plan) != {"schema", "prior", "metric", "fixed_at", "lambda", "delta"}):
        raise ValueError("supply a fixed hypothesis plan")
    if (sample.get("schema") != "szl.pac-bayes-sample/v1"
            or sample.get("plan_sha256") != _digest(plan_raw)
            or sample.get("iid") is not True or sample.get("independent_prior") is not True):
        raise ValueError("missing independent prior or IID sample declaration for this plan")
    drawn = _time(sample.get("drawn_at"))
    if _time(plan["fixed_at"]) >= drawn:
        raise ValueError("plan must predate the sample")
    dataset = _require_hash(sample.get("dataset_sha256"))
    prior, post = _distribution(plan["prior"]), _distribution(posterior)
    if not post.keys() <= prior.keys():
        raise ValueError("posterior outside prior support")
    sources = {}
    for raw in receipts:
        source = read_evaluation(raw, plan["metric"])
        h = source["weights_sha256"]
        if h in sources or source["dataset_sha256"] != dataset:
            raise ValueError("duplicate hypothesis or mismatched evaluation sample")
        if _time(source["evaluated_at"]) < drawn:
            raise ValueError("evaluation predates sample")
        sources[h] = source
    if sources.keys() != post.keys() or len({s["n"] for s in sources.values()}) != 1:
        raise ValueError("need one evaluation on the same sample per posterior hypothesis")
    n = next(iter(sources.values()))["n"]
    # One common test set, not n times the number of evaluated hypotheses.
    risk = math.fsum(q * sources[h]["errors"] / n for h, q in post.items())
    kl = math.fsum(q * math.log(q / prior[h]) for h, q in post.items())
    kl = max(0.0, kl)  # cancel floating-point noise near identical distributions
    return {
        "schema": "szl.pac-bayes-receipt/v1",
        "status": "CONDITIONAL_ON_DECLARED_SAMPLING",
        "signature_status": "UNSIGNED_HONEST",
        "production_disposition": "HOLD",
        "publication_eligible": False,
        "plan_sha256": _digest(plan_raw),
        "sample_record_sha256": _digest(sample_raw),
        "posterior_sha256": _digest(posterior_raw),
        "plan": plan,
        "posterior": posterior,
        "dataset_sha256": dataset,
        "drawn_at": sample["drawn_at"],
        "sources": sources,
        "n": n,
        "empirical_risk": risk,
        "kl_nats": kl,
        "delta_per_bound": plan["delta"],
        "bounds": bounds(n, risk, kl, plan["delta"], plan["lambda"]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("posterior", type=Path)
    parser.add_argument("evaluations", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        receipt = certificate(args.plan.read_bytes(), args.sample.read_bytes(),
                              args.posterior.read_bytes(),
                              [p.read_bytes() for p in args.evaluations])
        output = json.dumps(receipt, allow_nan=False, sort_keys=True, indent=2)
    except (OSError, ValueError, TypeError, OverflowError, KeyError) as exc:
        parser.error(f"no bound issued: {exc}")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
