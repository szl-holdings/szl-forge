"""SZL's pinned calibration, selective-risk and receipt primitives for handoff review."""
from __future__ import annotations

import json
import math
from pathlib import Path

from vendor.szl_abstention_frontier.selective_risk import summarize_reviewed_risk
from vendor.szl_calibration import metrics
from vendor.szl_evidence_core.canonical import CANON_RECEIPT, UNSIGNED_HONEST, digest, digest_object
from vendor.szl_evidence_core.chain import UnifiedReceiptChain


MODEL_PATH = Path(__file__).resolve().with_name("model.json")


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _document_digest(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return digest_object(value, algorithm="sha256", profile=CANON_RECEIPT)


def review_receipt(record, summary, probability, *, raw_input=None, model_bytes=None):
    """Bind one canonical review and, when supplied, its original uploaded bytes.

    model_bytes is the exact snapshot used for inference. The bundled CLI may
    omit it when loading the immutable, colocated model.json. Each export has
    its own two-entry chain. It carries no signer identity or time attestation.
    """
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability must be a finite number in [0, 1]")
    probability = float(probability)
    record_hash = _document_digest(record)
    summary_hash = _document_digest(summary)
    original_hash = None
    if raw_input is not None:
        if not isinstance(raw_input, bytes):
            raise TypeError("raw_input must contain the original bytes")
        parsed = json.loads(raw_input, object_pairs_hook=_json_object)
        if _document_digest(parsed) != record_hash:
            raise ValueError("original input bytes do not match the reviewed document")
        original_hash = digest(raw_input, algorithm="sha256")
    if model_bytes is None:
        model_bytes = MODEL_PATH.read_bytes()
    if not isinstance(model_bytes, bytes):
        raise TypeError("model_bytes must contain the exact model artifact")
    model = json.loads(model_bytes, object_pairs_hook=_json_object)
    input_fields = {
        "canonicalization": CANON_RECEIPT,
        "input_canonical_sha256": record_hash,
        "input_file_sha256": original_hash,
        "model_canonical_sha256": _document_digest(model),
        "model_file_sha256": digest(model_bytes, algorithm="sha256"),
    }
    output_fields = {
        "scope": "synthetic_handoff_evidence_review",
        "summary_canonical_sha256": summary_hash,
        "probability": probability,
        "probability_target": "first_remote_issue_supported",
        "execution_authorized": False,
    }
    chain = UnifiedReceiptChain()
    chain.emit("robotics-handoff", "input_and_model", input_fields)
    chain.emit("robotics-handoff", "review", output_fields)
    envelope = json.loads(chain.to_envelope())
    # Native emit timestamps are optional and deliberately outside the hash;
    # omit them so identical evidence produces an identical portable export.
    for item in envelope["records"]:
        item.pop("ts", None)
    return {
        "schema": "szl.robotics-handoff.review-receipt/v1",
        "trust": UNSIGNED_HONEST,
        "receipt_digest": envelope["head"],
        **input_fields,
        **output_fields,
        "chain": envelope,
    }


def holdout_metrics(probs, labels):
    """Evaluate the probability of a supported claim against binary oracle labels.

    The selective policy answers only when p >= 0.5. Its denominator is
    answered cases. A negative prediction does not count as a supported claim.
    These diagnostics do not attest who supplied the labels.
    """
    probabilities, observed = list(probs), list(labels)
    brier = metrics.brier_score(probabilities, observed)
    bins = metrics.reliability_bins(probabilities, observed)
    rows = []
    for i, (p, y) in enumerate(zip(probabilities, observed)):
        abstained = p < 0.5
        rows.append({"id": str(i), "abstained": abstained,
                     "answer_correct": None if abstained else y == 1})
    return {
        "n": len(observed),
        "positive_label": "first_remote_issue_supported",
        "brier": brier,
        "log_loss": metrics.log_loss(probabilities, observed),
        "ece": metrics.expected_calibration_error(probabilities, observed),
        "mce": metrics.maximum_calibration_error(probabilities, observed),
        "auroc": metrics.auroc(probabilities, observed) if len(set(observed)) == 2 else None,
        "n_bins": 10,
        "bins": [{"lo": b.lo, "hi": b.hi, "count": b.count,
                  "mean_probability": b.mean_confidence, "observed_rate": b.accuracy} for b in bins],
        "positive_claim_threshold": 0.5,
        "selective_positive_claims": summarize_reviewed_risk(rows),
    }
