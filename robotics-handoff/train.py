# SPDX-License-Identifier: Apache-2.0
# The optimizer below is SZL Forge ops-health v2 research/lr.py, unchanged.
# Source revision: 6e15ff9a69ae6d1934e6444c8a54b30ae152754e
# The handoff-specific training program follows columns_from_vectors.
"""L2-regularized binary logistic regression by Newton/IRLS (PREREGISTRATION section 6).

Objective (minimized):
    J(b, w) = mean_i[ softplus(z_i) - y_i z_i ] + (l2 / 2) * ||w||^2,   z_i = b + sum_j w_j x_ij,
with the intercept b unpenalized.  Standard library only.

Deterministic operation order
  * z_i is accumulated exactly like the v1 and v2 kernels: start from b, then add w_j * x_ij
    feature by feature in feature order;
  * every reduction over rows is math.fsum (correctly rounded, so independent of row order);
  * the (d+1)x(d+1) Newton system (9x9 for the eight features) is solved by Cholesky, with a
    fallback to Gaussian elimination with partial pivoting (ties to the lower row) when the
    matrix is not numerically positive definite.
Newton step with step halving: the candidate theta + t*delta (t = 1, 1/2, 1/4, ...) is accepted
when J(candidate) <= J(theta) + 1e-12 * max(1, |J(theta)|).  The 1e-12 allowance only absorbs
floating-point noise in J near the optimum (where a true Newton decrease is below the resolution
of J); any real overshoot is far larger and still triggers halving.  After 60 halvings without
acceptance the fit stops with stop_reason LINE_SEARCH_FAILED.
Convergence: the Newton step of the current iterate satisfies max|delta| < 1e-10 (the step is
then applied and stop_reason is CONVERGED), or the 100-iteration cap is hit (converged False,
stop_reason CAP_REACHED; this must be reported).  Initial point: b = 0, w = 0.
"""

from __future__ import annotations

import math
from itertools import repeat
from operator import add, mul, sub
from typing import Sequence

MAX_ITER = 100
TOL = 1e-10
MAX_HALVINGS = 60
ACCEPT_NOISE = 1e-12


def sigmoid(value: float) -> float:
    """Numerically stable logistic, identical to the v1 and v2 kernels."""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(value, 700.0)))
    exp_value = math.exp(max(value, -700.0))
    return exp_value / (1.0 + exp_value)


def softplus(value: float) -> float:
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def linear_predictor(
    intercept: float, weights: Sequence[float], columns: Sequence[Sequence[float]], n: int
) -> list[float]:
    z = [float(intercept)] * n
    for w, col in zip(weights, columns, strict=True):
        z = list(map(add, z, map(mul, repeat(w), col)))
    return z


def objective(z: Sequence[float], y: Sequence[int], weights: Sequence[float], l2: float) -> float:
    n = len(z)
    data = math.fsum(softplus(zi) - yi * zi for zi, yi in zip(z, y, strict=True)) / n
    return data + 0.5 * l2 * math.fsum(w * w for w in weights)


def gradient(
    z: Sequence[float], y: Sequence[int], weights: Sequence[float], columns, l2: float
) -> list[float]:
    """[dJ/db, dJ/dw_1..d] at the point with linear predictor z."""
    n = len(z)
    r = list(map(sub, map(sigmoid, z), y))
    return [math.fsum(r) / n] + [
        math.fsum(map(mul, r, col)) / n + l2 * w for col, w in zip(columns, weights, strict=True)
    ]


def hessian(z: Sequence[float], columns, l2: float) -> list[list[float]]:
    n = len(z)
    d = len(columns)
    s = [p * (1.0 - p) for p in map(sigmoid, z)]
    full = [[0.0] * (d + 1) for _ in range(d + 1)]
    full[0][0] = math.fsum(s) / n
    s_cols = [list(map(mul, s, col)) for col in columns]
    for j in range(d):
        full[0][j + 1] = full[j + 1][0] = math.fsum(s_cols[j]) / n
        for k in range(j, d):
            value = math.fsum(map(mul, s_cols[j], columns[k])) / n
            if j == k:
                value += l2
            full[j + 1][k + 1] = full[k + 1][j + 1] = value
    return full


def cholesky_solve(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float] | None:
    """Solve A x = rhs for symmetric positive definite A; None if A is not numerically PD."""
    size = len(rhs)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            s = matrix[i][j]
            for k in range(j):
                s -= lower[i][k] * lower[j][k]
            if i == j:
                if not s > 0.0:
                    return None
                lower[i][i] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    forward = [0.0] * size
    for i in range(size):
        s = rhs[i]
        for k in range(i):
            s -= lower[i][k] * forward[k]
        forward[i] = s / lower[i][i]
    out = [0.0] * size
    for i in reversed(range(size)):
        s = forward[i]
        for k in range(i + 1, size):
            s -= lower[k][i] * out[k]
        out[i] = s / lower[i][i]
    return out


def gauss_solve(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (largest |pivot|, ties to the lower row)."""
    size = len(rhs)
    a = [list(map(float, row)) + [float(rhs[i])] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: (abs(a[r][col]), -r))
        if abs(a[pivot][col]) < 1e-300:
            raise ArithmeticError("singular Newton system")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, size):
            factor = a[r][col] / a[col][col]
            if factor != 0.0:
                for c in range(col, size + 1):
                    a[r][c] -= factor * a[col][c]
    out = [0.0] * size
    for i in reversed(range(size)):
        s = a[i][size]
        for k in range(i + 1, size):
            s -= a[i][k] * out[k]
        out[i] = s / a[i][i]
    return out


def solve(matrix, rhs) -> tuple[list[float], str]:
    result = cholesky_solve(matrix, rhs)
    if result is not None:
        return result, "cholesky"
    return gauss_solve(matrix, rhs), "gauss_partial_pivot"


def fit(
    columns: Sequence[Sequence[float]],
    y: Sequence[int],
    l2: float,
    *,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
    max_halvings: int = MAX_HALVINGS,
) -> dict:
    """Fit by Newton/IRLS.  ``columns`` are the d feature columns (no intercept column)."""
    if isinstance(l2, bool) or not isinstance(l2, (int, float)) or not math.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be a finite non-negative number")
    l2 = float(l2)
    columns = [list(map(float, col)) for col in columns]
    y = [int(v) for v in y]
    if any(v not in (0, 1) for v in y):
        raise ValueError("labels must be 0/1")
    n = len(y)
    d = len(columns)
    if n == 0 or any(len(col) != n for col in columns):
        raise ValueError("columns and labels must be non-empty and aligned")
    intercept = 0.0
    weights = [0.0] * d
    z = linear_predictor(intercept, weights, columns, n)
    current = objective(z, y, weights, l2)
    iterations = 0
    converged = False
    stop_reason = "CAP_REACHED"
    halvings_total = 0
    solvers: set[str] = set()
    last_step = None
    while iterations < max_iter:
        iterations += 1
        grad = gradient(z, y, weights, columns, l2)
        delta, method = solve(hessian(z, columns, l2), [-g for g in grad])
        solvers.add(method)
        step = max(abs(v) for v in delta)
        last_step = step
        allowance = ACCEPT_NOISE * max(1.0, abs(current))
        t = 1.0
        halvings = 0
        accepted = False
        while True:
            cand_b = intercept + t * delta[0]
            cand_w = [w + t * dv for w, dv in zip(weights, delta[1:], strict=True)]
            cand_z = linear_predictor(cand_b, cand_w, columns, n)
            cand_obj = objective(cand_z, y, cand_w, l2)
            if cand_obj <= current + allowance or step < tol:
                accepted = True
                break
            if halvings >= max_halvings:
                break
            t *= 0.5
            halvings += 1
        halvings_total += halvings
        if not accepted:
            stop_reason = "LINE_SEARCH_FAILED"
            break
        intercept, weights, z, current = cand_b, cand_w, cand_z, cand_obj
        if step < tol:
            converged = True
            stop_reason = "CONVERGED"
            break
    grad = gradient(z, y, weights, columns, l2)
    return {
        "intercept": intercept,
        "weights": weights,
        "iterations": iterations,
        "converged": converged,
        "stop_reason": stop_reason,
        "objective": current,
        "gradient_max_abs": max(abs(g) for g in grad),
        "last_newton_step_max_abs": last_step,
        "step_halvings": halvings_total,
        "solvers": sorted(solvers),
        "l2": l2,
        "rows": n,
        "max_iter": max_iter,
        "tol": tol,
    }


def columns_from_vectors(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    if not vectors:
        return []
    return [list(col) for col in zip(*vectors, strict=True)]

# Domain-specific training starts here. The optimizer above is pinned in SOURCE.
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from cases import SEED, VARIANTS, records, split_ids
from math_bridge import holdout_metrics
from model import FEATURES, MODEL_SCHEMA, TARGET, features, support_score
from replay import summarize

ROOT = Path(__file__).resolve().parent
SOURCE = "https://github.com/szl-holdings/szl-forge/blob/6e15ff9a69ae6d1934e6444c8a54b30ae152754e/ops-health/v2/research/lr.py"
REGULARIZATION = (0.01, 0.001, 0.0001)


def canonical(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def collect(group_ids):
    vectors, labels, fingerprints = [], [], set()
    trace_digest = hashlib.sha256()
    states = {}
    for group_id in group_ids:
        for record in records(group_id):
            state = summarize(record)["first_remote_issue"]["state"]
            states[state] = states.get(state, 0) + 1
            vector, label = features(record), int(state == "supported")
            vectors.append(vector)
            labels.append(label)
            # A case name/order cannot disguise a duplicate journal across partitions.
            canonical_record = {k: v for k, v in record.items() if k != "case"}
            commands = dict(canonical_record["command_audit"])
            commands["events"] = sorted(commands["events"], key=canonical)
            commands["gaps"] = sorted(commands["gaps"], key=canonical)
            canonical_record["command_audit"] = commands
            record_hash = sha256(canonical(canonical_record))
            fingerprints.add(record_hash)
            trace_digest.update(canonical([group_id, record_hash, vector, label]) + b"\n")
    info = {"groups": len(group_ids), "rows": len(labels), "oracle_states": states,
            "positive": sum(labels), "negative": len(labels) - sum(labels),
            "group_id_sha256": sha256(canonical(sorted(group_ids))),
            "ordered_examples_sha256": trace_digest.hexdigest(),
            "unique_journal_sha256_count": len(fingerprints)}
    return vectors, labels, fingerprints, info


def score(vectors, fitted):
    return [support_score(v, fitted["intercept"], fitted["weights"]) for v in vectors]


def evaluate(probabilities, labels):
    result = holdout_metrics(probabilities, labels)
    tp = sum(p >= 0.5 and y == 1 for p, y in zip(probabilities, labels))
    fp = sum(p >= 0.5 and y == 0 for p, y in zip(probabilities, labels))
    fn = sum(p < 0.5 and y == 1 for p, y in zip(probabilities, labels))
    tn = len(labels) - tp - fp - fn
    result.update({"confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
                   "accuracy": (tp + tn) / len(labels)})
    return result


def output(directory, name, document):
    data = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = directory / name
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.chmod(temp.name, 0o644)
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    return sha256(data)


def run(directory):
    group_ids = split_ids()
    parts = {name: collect(ids) for name, ids in group_ids.items()}
    overlap = {}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        count = len(parts[first][2] & parts[second][2])
        if count or set(group_ids[first]) & set(group_ids[second]):
            raise ValueError("Training/evaluation partitions overlap")
        overlap[first + "_" + second] = count
    x_train, y_train, _, _ = parts["train"]
    x_valid, y_valid, _, _ = parts["validation"]
    columns = columns_from_vectors(x_train)
    candidates = []
    for l2 in REGULARIZATION:
        estimated = fit(columns, y_train, l2=l2)
        if not estimated["converged"]:
            raise RuntimeError(f"Failed to fit candidate at l2={l2}")
        valid = evaluate(score(x_valid, estimated), y_valid)
        candidates.append((valid["log_loss"], l2, estimated, valid))
    _, chosen_l2, fitted, validation = min(candidates, key=lambda row: (row[0], -row[1]))
    # Freeze before touching held-out labels for scoring or comparison.
    artifact = {"schema": MODEL_SCHEMA, "target": TARGET, "features": list(FEATURES),
                "weights": fitted["weights"], "intercept": fitted["intercept"],
                "l2": chosen_l2, "optimizer_source": SOURCE,
                "training_examples_sha256": parts["train"][3]["ordered_examples_sha256"]}
    x_test, y_test, _, _ = parts["test"]
    trained_probs = score(x_test, fitted)
    prior = sum(y_train) / len(y_train)
    # Fixed, intentionally naive visibility rule; its smoothed probabilities keep log loss finite.
    observed = [0.95 if x[0] else 0.05 for x in x_test]
    test = evaluate(trained_probs, y_test)
    baselines = {"training_prevalence": evaluate([prior] * len(y_test), y_test),
                 "visible_request_95pct": evaluate(observed, y_test)}
    fixtures = {}
    for name in ("intact", "gap"):
        path = ROOT / "fixtures" / (name + ".json")
        raw = path.read_bytes()
        record = json.loads(raw)
        fixtures[name] = {"sha256": sha256(raw), "state": summarize(record)["first_remote_issue"]["state"],
                          "probability": score([features(record)], fitted)[0]}
    directory.mkdir(parents=True, exist_ok=True)
    artifact_hash = output(directory, "model.json", artifact)
    sources = ("cases.py", "model.py", "train.py", "replay.py", "math_bridge.py",
               "vendor/szl_calibration/metrics.py", "vendor/szl_abstention_frontier/selective_risk.py")
    report = {
        "schema": "szl.handoff-support.training/v1", "target": TARGET, "model_sha256": artifact_hash,
        "optimizer_source": SOURCE, "sources_sha256": {name: sha256((ROOT / name).read_bytes()) for name in sources},
        "scope": "Synthetic first-observed-request evidence only. Replay is authoritative. No independent physical or partner labels.",
        "label_definition": "1 iff replay.summarize(input)['first_remote_issue']['state'] equals 'supported'; all other valid states are 0.",
        "protocol": {"seed": SEED, "variants_per_group": VARIANTS, "rows": sum(len(p[1]) for p in parts.values()),
                     "groups": sum(len(ids) for ids in group_ids.values()),
                     "partition": "Split base group IDs before generating related capture variants. No deployment or partner data.",
                     "selection": "Select L2 by validation log loss, break ties toward stronger regularization. Evaluate frozen fit on test.",
                     "cross_split_normalized_journal_overlap": overlap},
        "splits": {name: p[3] for name, p in parts.items()}, "features": list(FEATURES),
        "fit": {k: v for k, v in fitted.items() if k not in ("weights", "intercept")},
        "candidates": [{"l2": l2, "validation_log_loss": loss, "iterations": f["iterations"]}
                       for loss, l2, f, _ in candidates],
        "validation": validation, "test": test, "test_baselines": baselines,
        "training_positive_fraction": prior, "published_fixtures_outside_all_splits": fixtures,
        "interpretation": "Metrics describe agreement with the embedded replay rule on this generator. Related variants within each scenario are correlated. Feature primitives closely reflect the replay rule; field accuracy and calibration are unknown.",
    }
    output(directory, "training_report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the synthetic handoff evidence classifier")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    report = run(parser.parse_args().output_dir)
    print(json.dumps({"sha256": report["model_sha256"], "rows": report["protocol"]["rows"],
                      "test_accuracy": report["test"]["accuracy"], "test_brier": report["test"]["brier"]}))
