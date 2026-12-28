"""Offline synthetic queue priority experiment. No runtime imports this tool.

All queue states and labels are simulated. A priority flag here is a research
comparison only. It cannot suppress an existing advisory or issue an ACK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "tools/evaluate_operational_health_model.py": "298cb0ac4cab577e49d31c7230e52fcef0cedcededfeea770f1cbc9cb2de45aa",
    "tools/train_operational_health_model.py": "b58db16cfae3b338d3cb22ecdc4d61db15e7b6f738651f9bae4ac31f5dccb0b1",
    "src/oac_operational_health.py": "5e06ddffce9615a12c351e9926e24fefa142c920017b9dc844c584c58517202e",
    "operational-model/artifacts/model.json": "f111b7fc65db561c80763b25e538366a19bed18526ca881915777487935d9557",
    "operational-model/artifacts/model-receipt.json": "d38d16799ec65ef9fa1d55535e92577b0d38aade83ffb257522a032404cb7026",
}


def verify_inputs(root=ROOT):
    for path, expected in PINS.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source drift in {path}")


verify_inputs()
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_operational_health_model as reference  # noqa: E402

NAMES = tuple(spec.name for spec in reference.FEATURE_SPECS)
QUEUE = 1 + NAMES.index("queue_utilization")
AGE = 1 + NAMES.index("seconds_since_last_success")
SAT = "covariate_queue_saturation"
LANES = tuple(reference._shift_lanes())
START = {"fit": 281000, "calibrate": 282000, "test": 283000}
SEEDS = {"fit": 6, "calibrate": 8, "test": 20}
ROWS = 1000
# Exploratory design limits, not operational acceptance criteria.
CALIBRATION_MISS = 0.175
TEST_MISS = 0.20
MAX_PRIORITY = 0.85
BANDS = ((0.5, 0.75), (0.75, 0.90), (0.90, 1.0), (1.0, 1.01))


class Row(NamedTuple):
    x: tuple[float, ...]
    urgent: bool
    score: float
    published_alert: bool
    y: int


class Rule(NamedTuple):
    weights: tuple[float, ...]
    cutoff: float
    queue_knee: float = 1.0
    age_floor: float = 1.0


def seed(split, lane, index):
    if not 0 <= index < SEEDS[split]:
        raise ValueError("invalid seed index")
    return START[split] + 100 * LANES.index(lane) + index


def observe(f, kernel, outcome):
    advisory = kernel.score(f)
    # Membership is decided before rounding. The displayed score cannot recover it.
    alert = advisory["operator_attention_required"]
    if (type(alert) is not bool or any(advisory["authority"].values())
            or advisory["decision_threshold"] != 0.16):
        raise ValueError("baseline contract changed")
    x = (1.0, *reference.normalize_features(f))
    urgent = any(not f[k] for k in ("listener_running", "configuration_valid", "ledger_integrity_ok"))
    return Row(x, urgent, advisory["operator_attention_score"], alert, outcome)


def simulate(split, lane, index, generator, kernel):
    rng = random.Random(seed(split, lane, index))
    _, shift, change = reference._shift_lanes()[lane]
    rows = []
    for _ in range(ROWS):
        f = shift(generator["_generate_features"](rng), rng)
        p = change(f, generator["_synthetic_label_probability"](f))
        label = int(rng.random() < p)
        rows.append(observe(f, kernel, label))
    return rows


def dot(w, x):
    return sum(a * b for a, b in zip(w, x, strict=True))


def solve(matrix, target):
    """Solve the small regularized Newton system by pivoted elimination."""
    a = [row + [v] for row, v in zip(matrix, target, strict=True)]
    for i in range(len(a)):
        k = max(range(i, len(a)), key=lambda j: abs(a[j][i]))
        a[i], a[k] = a[k], a[i]
        pivot = a[i][i]
        if not math.isfinite(pivot) or abs(pivot) < 1e-12:
            raise ValueError("unidentified coefficient")
        a[i] = [v / pivot for v in a[i]]
        for j, row in enumerate(a):
            if j != i:
                a[j] = [v - row[i] * b for v, b in zip(row, a[i], strict=True)]
    return [row[-1] for row in a]


def fit(rows):
    """Use features and binary outcomes only. No oracle probabilities or baseline scores."""
    n = len(NAMES) + 1
    w = (0.0,) * n
    for _ in range(15):
        h = [[0.0] * n for _ in range(n)]
        g = [0.0] * n
        for row in rows:
            p = 1 / (1 + math.exp(-dot(w, row.x)))
            for i, x in enumerate(row.x):
                g[i] += (row.y - p) * x
                scale = p * (1 - p) * x
                for j in range(i + 1):
                    h[i][j] += scale * row.x[j]
        for i in range(n):
            for j in range(i):
                h[j][i] = h[i][j]
            if i:
                h[i][i] += 1.0
                g[i] -= w[i]
        step = solve(h, g)
        w = tuple(v + d for v, d in zip(w, step, strict=True))
        if max(map(abs, step)) < 1e-8:
            if not all(math.isfinite(v) for v in w) or w[QUEUE] <= 0:
                raise ValueError("invalid queue coefficient")
            return w
    raise ValueError("fit did not converge")


def rank(row, rule):
    # Only the priority comparison uses this basis. The raw advisory is untouched.
    x = list(row.x)
    load = x[QUEUE]
    x[QUEUE] = min(load, rule.queue_knee)
    x[AGE] *= rule.age_floor + (1.0 - rule.age_floor) * load
    return dot(rule.weights, x)


def priority(row, rule):
    return row.urgent or rank(row, rule) >= rule.cutoff


def threshold(groups, score, budget=CALIBRATION_MISS):
    """Largest common inclusive threshold satisfying each development miss budget."""
    limits = []
    for rows in groups.values():
        positives = sorted(score(r) for r in rows if r.y)
        if len(positives) < 100 or len(rows) - len(positives) < 100:
            raise ValueError("insufficient support")
        limits.append(positives[math.floor(budget * len(positives))])
    return min(limits)


def counts(rows, predict):
    tp = fp = tn = fn = 0
    for r in rows:
        if predict(r):
            if r.y:
                tp += 1
            else:
                fp += 1
        elif r.y:
            fn += 1
        else:
            tn += 1
    return (tp, fp, tn, fn)


def metrics(c):
    tp, fp, tn, fn = c
    if not (tp + fn and tn + fp):
        raise ValueError("both classes required")
    return {"miss_rate": fn / (tp + fn), "false_positive_rate": fp / (tn + fp),
            "priority_rate": (tp + fp) / sum(c)}


def select(groups, w):
    """Bound load alone and preserve a monotone interaction with outage age."""
    if set(groups) != set(LANES):
        raise ValueError("missing development scenario")
    if any(not math.isfinite(v) for v in w) or min(w[AGE], w[QUEUE]) <= 0:
        raise ValueError("invalid monotone weights")
    candidates = []
    ideal = tuple(1.0 if k not in ("consecutive_failures", "seconds_since_last_success") else 0.0
                  for k in NAMES)
    clean = Row((1.0, *ideal), False, 0.0, False, 0)
    bands = {low: [r for r in groups[SAT] if low <= r.x[QUEUE] < high]
             for low, high in BANDS}
    for knee in (0.10, 0.15, 0.20, 0.225, 0.25, 0.275, 0.30):
        for floor in (0.10, 0.25, 0.50, 0.75, 0.90):
            basis = Rule(w, 0.0, knee, floor)
            scores = {r.x: rank(r, basis) for rows in groups.values() for r in rows}
            def score(r):
                return scores[r.x]

            cut = min(threshold(groups, score), threshold(bands, score, budget=0.16))
            rule = basis._replace(cutoff=cut)
            if priority(clean, rule):
                continue

            def important(r):
                return r.urgent or score(r) >= cut

            rates = [metrics(counts(rows, important)) for rows in groups.values()]
            if any(d["priority_rate"] > MAX_PRIORITY or d["miss_rate"] > CALIBRATION_MISS for d in rates):
                continue
            if any(metrics(counts(rows, important))["priority_rate"] >= 0.95 for rows in bands.values()):
                continue
            candidates.append((max(d["false_positive_rate"] for d in rates),
                               sum(d["priority_rate"] for d in rates), -knee, -floor, rule))
    if not candidates:
        raise ValueError("no feasible development candidate")
    return min(candidates)[-1], len(candidates)


def aggregate(batches):
    return tuple(map(sum, zip(*batches, strict=True)))


def summarize(batches):
    """Paired seed-level resampling. Intervals are descriptive, not guarantees."""
    pooled = aggregate(batches)
    point = metrics(pooled)
    rng = random.Random(284000)
    draws = [metrics(aggregate(rng.choices(batches, k=len(batches)))) for _ in range(1000)]
    intervals = {}
    for key in point:
        ordered = sorted(d[key] for d in draws)
        intervals[key] = [ordered[24], ordered[974]]
    return {"tp_fp_tn_fn": pooled, **point, "seed_interval_95": intervals}


def experiment():
    verify_inputs()
    generator = reference._trainer_namespace(reference.read_bounded(ROOT / reference.TRAINER_FILE))
    kernel = reference.OperationalHealthKernel(ROOT / reference.MODEL_FILE, ROOT / reference.MODEL_RECEIPT_FILE)

    def data(split, lane):
        return [simulate(split, lane, i, generator, kernel) for i in range(SEEDS[split])]

    def collect(split):
        return {lane: [r for batch in data(split, lane) for r in batch] for lane in LANES}

    w = fit([r for rows in collect("fit").values() for r in rows])
    development = collect("calibrate")
    original_cut = threshold(development, lambda r: r.score)
    global_rule = Rule(w, threshold(development, lambda r: dot(w, r.x)))
    candidate, feasible = select(development, w)
    del development
    policies = {"published": lambda r: r.published_alert,
                "threshold_only": lambda r: r.score >= original_cut,
                "refit_only": lambda r: priority(r, global_rule),
                "candidate": lambda r: priority(r, candidate)}
    trials = {}
    bands = []
    for lane in LANES:
        batches = data("test", lane)
        trials[lane] = {name: summarize([counts(rows, fn) for rows in batches])
                        for name, fn in policies.items()}
        if lane == SAT:
            for low, high in BANDS:
                subset = [[r for r in rows if low <= r.x[QUEUE] < high] for rows in batches]
                bands.append({"lower": low, "upper_exclusive": high,
                              **summarize([counts(rows, policies["candidate"]) for rows in subset])})
    passed = all(m["candidate"]["seed_interval_95"]["miss_rate"][1] <= TEST_MISS
                 and m["candidate"]["seed_interval_95"]["priority_rate"][1] <= MAX_PRIORITY
                 for m in trials.values())
    passed &= all(min(b["tp_fp_tn_fn"][0] + b["tp_fp_tn_fn"][3],
                      b["tp_fp_tn_fn"][1] + b["tp_fp_tn_fn"][2]) >= 100
                  and b["seed_interval_95"]["miss_rate"][1] <= TEST_MISS
                  and b["seed_interval_95"]["priority_rate"][1] < 0.95 for b in bands)
    return {"scope": "synthetic_only", "production_promotion_allowed": False,
            "clinical_use_authorized": False, "live_decisions_modified": False,
            "schema": "szl-oac/queue-priority-study/v1", "input_sha256": PINS,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed_start": START, "seeds_per_scenario": SEEDS, "rows_per_seed": ROWS,
            "coefficient_order": ["intercept", *NAMES], "threshold_only": original_cut,
            "refit_only": global_rule._asdict(), "candidate": candidate._asdict(),
            "feasible_candidates": feasible, "synthetic_screen_passed": passed,
            "test": trials, "saturation_by_utilization": bands}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output file")
    result = experiment()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps({"synthetic_screen_passed": result["synthetic_screen_passed"],
                      "production_promotion_allowed": False}))
