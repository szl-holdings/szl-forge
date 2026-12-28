"""Compare orders within existing, closed synthetic alert batches only.

This study never creates or suppresses an advisory. It does not load patient,
site, or device records. Ages, deadlines and service times are unknown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_queue_priority as study  # noqa: E402

WEIGHT_SOURCE = study.ROOT / "docs" / "queue-priority-results.json"
REPORT_DIGEST = "121dd2361a1432fd836de3642017d6aca1ebaef0af81ee32ad180ef986de5176"
WINDOW = 100
TRIALS = 200
FIRST_SEED = 285000
BUDGETS = (10, 25, 50)
ORDERS = ("arrival", "urgent_first", "published_score", "refit_score")


def weights():
    raw = WEIGHT_SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != REPORT_DIGEST:
        raise ValueError("Unexpected development source")
    # The fit preceded both evaluations. Do not consume any test rows or decisions.
    return tuple(json.loads(raw)["refit_only"]["weights"])


def order(rows, w, method):
    """Return a stable permutation of published alert indices. Never truncate it."""
    if not 0 < len(rows) <= WINDOW or method not in ORDERS:
        raise ValueError("Unknown order or batch size")
    if len(w) != len(study.NAMES) + 1 or not all(math.isfinite(v) for v in w):
        raise ValueError("Invalid feature weights")
    alerts = []
    for i, row in enumerate(rows):
        if (not math.isfinite(row.score) or not 0 <= row.score <= 1
                or len(row.x) != len(w) or not all(math.isfinite(v) for v in row.x)):
            raise ValueError("Invalid comparison input")
        if row.score >= 0.16:
            alerts.append(i)

    def key(i):
        row = rows[i]
        if method == "arrival":
            return (0, 0)
        if row.urgent:
            return (0, 0)
        score = 0.0
        if method == "published_score":
            score = row.score
        elif method == "refit_score":
            score = study.dot(w, row.x)
        return (1, -score)

    ranked = sorted(alerts, key=key)
    if sorted(ranked) != alerts:
        raise ValueError("Published alert membership changed")
    return ranked


def batch(lane, index, generator, kernel):
    rng = random.Random(FIRST_SEED + study.LANES.index(lane) * 1000 + index)
    _, move, relabel = study.reference._shift_lanes()[lane]
    rows = []
    for _ in range(WINDOW):
        f = move(generator["_generate_features"](rng), rng)
        p = relabel(f, generator["_synthetic_label_probability"](f))
        outcome = int(rng.random() < p)
        result = kernel.score(f)
        if any(result["authority"].values()) or result["decision_threshold"] != 0.16:
            raise ValueError("Changed authority or cutoff")
        urgent = any(not f[k] for k in ("listener_running", "configuration_valid", "ledger_integrity_ok"))
        rows.append(study.Row((1.0, *study.reference.normalize_features(f)), urgent,
                              result["operator_attention_score"], outcome))
    return rows


def trial(rows, w):
    orders = {method: order(rows, w, method) for method in ORDERS}
    baseline = orders["arrival"]
    urgent = [i for i in baseline if rows[i].urgent]
    if any(ids[:len(urgent)] != urgent for name, ids in orders.items() if name != "arrival"):
        raise ValueError("Mandatory priority group lost FIFO order")
    return {
        "alerts": len(baseline),
        "missed_by_published_rule": sum(r.y for r in rows if r.score < 0.16),
        "urgent": len(urgent),
        "positive_alerts": sum(rows[i].y for i in baseline),
        "early": {b: {name: sum(rows[i].y for i in ids[:b]) for name, ids in orders.items()}
                  for b in BUDGETS},
    }


def compare(samples, budget):
    delta = [s["early"][budget]["refit_score"] - s["early"][budget]["published_score"]
             for s in samples]
    rng = random.Random(291000 + budget)
    draws = sorted(sum(rng.choices(delta, k=len(delta))) for _ in range(1000))
    return {
        "slots_used": sum(min(s["alerts"], budget) for s in samples),
        "positive_alerts_reviewed": {
            name: sum(s["early"][budget][name] for s in samples) for name in ORDERS},
        "refit_minus_published_score": sum(delta),
        "paired_batch_interval_95": [draws[24], draws[974]],
        "batches_with_fewer_early_positives_than_published_score": sum(d < 0 for d in delta),
    }


def experiment():
    study.verify_inputs()
    ref = study.reference
    generator = ref._trainer_namespace(ref.read_bounded(study.ROOT / ref.TRAINER_FILE))
    kernel = ref.OperationalHealthKernel(study.ROOT / ref.MODEL_FILE, study.ROOT / ref.MODEL_RECEIPT_FILE)
    w = weights()
    lanes = {}
    for lane in study.LANES:
        samples = [trial(batch(lane, i, generator, kernel), w) for i in range(TRIALS)]
        lanes[lane] = {
            **{k: sum(s[k] for s in samples) for k in ("alerts", "positive_alerts",
                                                       "missed_by_published_rule", "urgent")},
            "prefix_comparison": {b: compare(samples, b) for b in BUDGETS},
        }
    return {
        "schema": "szl-oac/synthetic-alert-order/v1", "production_promotion_allowed": False,
        "clinical_use_authorized": False, "live_decisions_modified": False,
        "source_sha256": REPORT_DIGEST, "first_seed": FIRST_SEED, "rows_per_batch": WINDOW,
        "batches_per_scenario": TRIALS, "scenarios": lanes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new output path")
    result = experiment()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
