"""Offline probability that a declared synthetic journal supports the first-issue claim."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from replay import moment, summarize

MODEL_PATH = Path(__file__).with_name("model.json")
TARGET = "first_remote_issue_supported"
MODEL_SCHEMA = "szl.handoff-support.logistic/v1"
FEATURES = (
    "visible_remote_request_present",
    "visible_remote_issue_count_capped_5",
    "first_timestamp_additional_issues_capped_2",
    "left_context_blind_intervals_capped_3",
    "left_context_blind_time_fraction",
    "time_to_first_visible_fraction",
    "total_blind_time_fraction",
    "post_handoff_receiver_ack_count_capped_5",
)


class ModelUnavailable(ValueError):
    """The packaged weights cannot be loaded or are incompatible."""


def merged_gaps(record):
    gaps = sorted((moment(gap["start"]), moment(gap["end"])) for gap in record["command_audit"]["gaps"])
    result = []
    for start, end in gaps:
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def features(record):
    """Feature extraction from observed events and declared coverage only; validate before calling."""
    transition, = (moment(e["at"]) for e in record["control"]["events"] if e["kind"] == "transition")
    start, end = (moment(record["window"][key]) for key in ("start", "end"))
    events = [(moment(row["at"]), row) for row in record["command_audit"]["events"]]
    issues = sorted(t for t, row in events if t >= transition and row["kind"] == "issued"
                    and row["source"] == record["remote_source"])
    first = issues[0] if issues else end
    gaps = merged_gaps(record)
    earlier_blind = [(max(left, transition), min(right, first)) for left, right in gaps
                     if max(left, transition) < min(right, first)]
    span = (end - start).total_seconds()
    wait = (first - transition).total_seconds()
    # CPython 3.12 changed built-in sum for floats. These features are corpus-hashed.
    hidden = math.fsum((right - left).total_seconds() for left, right in earlier_blind)
    total_hidden = math.fsum((right - left).total_seconds() for left, right in gaps)
    ack_count = sum(t >= transition and row["kind"] == "receipt_ack"
                    and row["source"] == record["receiver"] for t, row in events)
    return (
        float(bool(issues)),
        min(5, len(issues)) / 5,
        min(2, max(0, issues.count(first) - 1)) / 2,
        min(3, len(earlier_blind)) / 3,
        hidden / wait if wait else 0.0,
        wait / span,
        total_hidden / span,
        min(5, ack_count) / 5,
    )


def support_score(vector, intercept, weights):
    log_odds = intercept + math.fsum(value * weight for value, weight in zip(vector, weights, strict=True))
    if log_odds >= 0:
        return 1 / (1 + math.exp(-log_odds))
    exp_value = math.exp(log_odds)
    return exp_value / (1 + exp_value)


def load_model(path=None):
    try:
        raw = (MODEL_PATH if path is None else Path(path)).read_bytes()
        obj = json.loads(raw)
        if (obj["schema"] != MODEL_SCHEMA or obj["target"] != TARGET or
                obj["features"] != list(FEATURES) or len(obj["weights"]) != len(FEATURES)):
            raise ValueError("Incompatible feature schema")
        if not all(type(v) in (float, int) and math.isfinite(v)
                   for v in [obj["intercept"], *obj["weights"]]):
            raise ValueError("Invalid coefficient")
        return obj, hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
        raise ModelUnavailable("Missing or incompatible handoff model artifact") from exc


def model_sha256():
    return load_model()[1]


def predict_with_identity(record):
    """Validate the trace and bind the probability and SHA to identical model bytes."""
    summarize(record)  # validate the input contract; discard the oracle's rulings
    weights, digest = load_model()
    return support_score(features(record), weights["intercept"], weights["weights"]), digest


def predict(record):
    return predict_with_identity(record)[0]
