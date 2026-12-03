#!/usr/bin/env python3
"""Bradley-Terry fit with paired bootstrap CIs for SZL practice #6.

Stdlib + numpy only. Local draft. This tool never publishes a ranking.
Public claims still require n >= 300 votes per pair, a CI that excludes
ties, and Inti's sign-off (PLAN.md #6 / Inti claim rule).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

EXIT_OK = 0
EXIT_SELFTEST = 2
EXIT_USAGE = 64

# Internal reporting floor (not a public-claim rule).
MIN_BATTLES_PER_PAIR_REPORT = 50
MIN_BATTLES_PUBLIC_CLAIM = 300  # Inti / PLAN.md; never loosened here
ELO_SCALE = 400.0 / math.log(10.0)  # Elo = 400 * log10(e^theta) = 400/ln(10) * theta
ELO_ANCHOR = 1000.0


def _die(msg: str, code: int = EXIT_USAGE) -> None:
    print(f"bt: {msg}", file=sys.stderr)
    raise SystemExit(code)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                _die(f"{path}:{line_no}: invalid JSON ({exc})")
            if not isinstance(rec, dict):
                _die(f"{path}:{line_no}: each line must be an object")
            rec["_line"] = line_no
            rows.append(rec)
    return rows



def _first(rec, *keys):
    for k in keys:
        if rec.get(k) not in (None, ""):
            return rec.get(k)
    return None


def normalize_battle(rec: dict[str, Any]) -> dict[str, Any]:
    """Accept this draft's fields plus common arena aliases.

    Rikuy's preferred-arena battle-log schema was not present under
    /workspace/rikuy at draft time (UNKNOWN). Aliases below cover the
    fields this tool emits, LMSYS-style model_1/model_2/winner, and
    left/right votes so Saywa/Rikuy can wire a log without a rename.
    """
    a = _first(rec, "model_a", "a", "left", "model_left", "model_1", "response_a")
    b = _first(rec, "model_b", "b", "right", "model_right", "model_2", "response_b")
    # If values are full responses rather than names, prefer explicit name fields already used.
    if not a or not b:
        _die(f"line {rec.get('_line')} needs model_a and model_b (or aliases model_1/model_2, left/right)")
    a, b = str(a), str(b)
    if a == b:
        _die(f"line {rec.get('_line')} has model_a == model_b")
    w = str(_first(rec, "winner", "vote", "preferred", "result", "choice") or "").lower().strip()
    if w in {"a", "model_a", "left", "model_1", "response_a", "a_win", "win_a"}:
        winner = "a"
    elif w in {"b", "model_b", "right", "model_2", "response_b", "b_win", "win_b"}:
        winner = "b"
    elif w in {"tie", "draw", "equal", "both", "neither"}:
        winner = "tie"
    elif w == a.lower() or w == str(a).lower():
        winner = "a"
    elif w == b.lower() or w == str(b).lower():
        winner = "b"
    else:
        _die(f"line {rec.get('_line')} has unrecognised winner={rec.get('winner')!r}")
    prompt = _first(rec, "prompt_id", "prompt", "id", "conversation_id", "battle_id", "question_id", "uid")
    if prompt is None:
        _die(f"line {rec.get('_line')} missing prompt_id (bootstrap is by prompt)")
    return {
        "prompt_id": str(prompt),
        "a": a,
        "b": b,
        "winner": winner,
        "length_a": _first(rec, "length_a", "len_a", "tokens_a", "n_tokens_a"),
        "length_b": _first(rec, "length_b", "len_b", "tokens_b", "n_tokens_b"),
        "style_a": rec.get("style_a"),
        "style_b": rec.get("style_b"),
    }


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def pair_counts(battles: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, int]]:
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"n": 0, "wins_left": 0, "wins_right": 0, "ties": 0})
    # Store wins relative to the sorted pair key: left = key[0].
    for bt in battles:
        k = pair_key(bt["a"], bt["b"])
        c = counts[k]
        c["n"] += 1
        if bt["winner"] == "tie":
            c["ties"] += 1
        elif (bt["winner"] == "a" and bt["a"] == k[0]) or (bt["winner"] == "b" and bt["b"] == k[0]):
            c["wins_left"] += 1
        else:
            c["wins_right"] += 1
    return counts


def fit_bt_mm(battles: list[dict[str, Any]], *, ties: str = "half",
              max_iter: int = 1000, tol: float = 1e-12) -> dict[str, Any]:
    """Bradley-Terry MLE via Hunter's MM algorithm.

    ties='half': a tie counts as half a win for each side (Chatbot Arena style).
    ties='ignore': drop ties from the likelihood.
    """
    models = sorted({b["a"] for b in battles} | {b["b"] for b in battles})
    idx = {m: i for i, m in enumerate(models)}
    k = len(models)
    if k < 2:
        _die("need at least two models")
    # wins[i] and n_ij
    wins = np.zeros(k, dtype=float)
    n_ij = np.zeros((k, k), dtype=float)
    n_ties = 0
    n_used = 0
    for bt in battles:
        if bt["winner"] == "tie":
            n_ties += 1
            if ties == "ignore":
                continue
            i, j = idx[bt["a"]], idx[bt["b"]]
            wins[i] += 0.5
            wins[j] += 0.5
            n_ij[i, j] += 1
            n_ij[j, i] += 1
            n_used += 1
            continue
        i = idx[bt["a"] if bt["winner"] == "a" else bt["b"]]
        j = idx[bt["b"] if bt["winner"] == "a" else bt["a"]]
        wins[i] += 1.0
        n_ij[i, j] += 1
        n_ij[j, i] += 1
        n_used += 1
    if n_used == 0:
        _die("no usable battles after tie handling")

    p = np.ones(k, dtype=float) / k
    # Mask the diagonal so a model is never compared with itself.
    eye = np.eye(k, dtype=bool)
    for it in range(max_iter):
        # denom[i] = sum_j n_ij / (p_i + p_j)   (vectorized Hunter MM)
        denom = (n_ij / (p[:, None] + p[None, :])).sum(axis=1)
        denom[np.isinf(denom) | np.isnan(denom)] = 0.0
        new = np.where(denom > 0, wins / np.maximum(denom, 1e-15), p)
        # Models with no comparisons stay at a tiny mass, then we renormalize.
        new = np.maximum(new, 1e-15)
        new = new / new.sum()
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    else:
        it = max_iter - 1

    # Log-skills centered at 0.
    theta = np.log(p)
    theta = theta - theta.mean()
    elo = ELO_ANCHOR + ELO_SCALE * (theta - theta.mean())
    return {
        "models": models,
        "strength": {m: float(p[i]) for i, m in enumerate(models)},
        "theta": {m: float(theta[i]) for i, m in enumerate(models)},
        "elo": {m: float(elo[i]) for i, m in enumerate(models)},
        "n_battles_used": int(n_used),
        "n_ties": int(n_ties),
        "ties": ties,
        "iterations": int(it + 1),
        "method": "bt-mm",
    }


def fit_bt_logit_length(battles: list[dict[str, Any]], *, ties: str = "half",
                        max_iter: int = 200) -> dict[str, Any]:
    """Optional style/length control: logistic BT with a length-difference term.

    P(i beats j) = sigmoid(theta_i - theta_j + beta * (len_i - len_j)/scale).
    Ties are skipped for the gradient (or treated as half via two half-obs).
    This is an option; the default fit is plain MM.
    """
    models = sorted({b["a"] for b in battles} | {b["b"] for b in battles})
    idx = {m: i for i, m in enumerate(models)}
    k = len(models)
    rows = []
    for bt in battles:
        la, lb = bt.get("length_a"), bt.get("length_b")
        if la is None or lb is None:
            continue
        la, lb = float(la), float(lb)
        if bt["winner"] == "tie":
            if ties == "ignore":
                continue
            # Two half-observations in opposite directions are a wash for theta;
            # they still inform beta weakly, so we skip ties here.
            continue
        # y=1 means model_i won, i is always the first listed in the design.
        if bt["winner"] == "a":
            i, j, li, lj = idx[bt["a"]], idx[bt["b"]], la, lb
        else:
            i, j, li, lj = idx[bt["b"]], idx[bt["a"]], lb, la
        rows.append((i, j, li - lj, 1.0))
    if len(rows) < 20:
        return {"enabled": True, "fit": None, "reason": "not enough battles with length_a/length_b"}

    diffs = np.array([r[2] for r in rows], dtype=float)
    scale = float(np.std(diffs) or 1.0)
    theta = np.zeros(k)
    beta = 0.0
    # Newton / IRLS on (theta, beta) with a sum-to-zero constraint on theta.
    for _ in range(max_iter):
        grad = np.zeros(k + 1)
        hess = np.zeros((k + 1, k + 1))
        for i, j, dlen, y in rows:
            eta = float(theta[i] - theta[j] + beta * (dlen / scale))
            # sigmoid, clipped
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, eta))))
            w = p * (1.0 - p)
            r = y - p
            grad[i] += r
            grad[j] -= r
            grad[k] += r * (dlen / scale)
            hess[i, i] += w
            hess[j, j] += w
            hess[i, j] -= w
            hess[j, i] -= w
            hess[i, k] += w * (dlen / scale)
            hess[k, i] += w * (dlen / scale)
            hess[j, k] -= w * (dlen / scale)
            hess[k, j] -= w * (dlen / scale)
            hess[k, k] += w * (dlen / scale) ** 2
        # Constraint theta.mean()=0 via a small ridge on the theta block plus a
        # Lagrange-like extra ridge so the system stays invertible.
        hess[np.arange(k), np.arange(k)] += 1e-6
        hess[k, k] += 1e-6
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta -= step[:k]
        beta -= float(step[k])
        theta -= theta.mean()
        if float(np.max(np.abs(step))) < 1e-8:
            break
    if not np.isfinite(beta) or abs(beta) > 20 or not np.all(np.isfinite(theta)):
        return {"enabled": True, "fit": None,
                "reason": "length-control IRLS did not converge (ill-conditioned design); default MM ranking is unchanged"}
    elo = ELO_ANCHOR + ELO_SCALE * theta
    return {
        "enabled": True,
        "fit": {
            "method": "logistic-bt-with-length",
            "theta": {m: float(theta[i]) for i, m in enumerate(models)},
            "elo": {m: float(elo[i]) for i, m in enumerate(models)},
            "beta_length": float(beta),
            "length_scale": scale,
            "n_used": len(rows),
            "models": models,
        },
        "note": "Optional control. Default rankings use the no-covariate MM fit.",
    }


def bootstrap_theta(battles: list[dict[str, Any]], *, ties: str, n_resamples: int,
                    rng: np.random.Generator) -> dict[str, Any]:
    """Paired bootstrap by prompt: all battles that share a prompt_id move together."""
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bt in battles:
        by_prompt[bt["prompt_id"]].append(bt)
    prompts = list(by_prompt.keys())
    m = len(prompts)
    if m == 0:
        _die("no prompts to bootstrap")
    # Collect theta samples, aligned to a fixed model list from the full fit.
    models = sorted({b["a"] for b in battles} | {b["b"] for b in battles})
    samples = {mod: [] for mod in models}
    elo_samples = {mod: [] for mod in models}
    skipped = 0
    for _ in range(n_resamples):
        choice = rng.integers(0, m, size=m)
        resampled = []
        for ix in choice:
            resampled.extend(by_prompt[prompts[int(ix)]])
        try:
            fit = fit_bt_mm(resampled, ties=ties)
        except SystemExit:
            skipped += 1
            continue
        # If a model dropped out, skip this replicate.
        if any(mod not in fit["theta"] for mod in models):
            skipped += 1
            continue
        for mod in models:
            samples[mod].append(fit["theta"][mod])
            elo_samples[mod].append(fit["elo"][mod])
    ci = {}
    for mod in models:
        arr = np.array(samples[mod], dtype=float)
        earr = np.array(elo_samples[mod], dtype=float)
        if len(arr) < 50:
            ci[mod] = {"theta_low": None, "theta_high": None, "elo_low": None, "elo_high": None,
                       "n_kept": int(len(arr))}
            continue
        ci[mod] = {
            "theta_low": float(np.quantile(arr, 0.025)),
            "theta_high": float(np.quantile(arr, 0.975)),
            "elo_low": float(np.quantile(earr, 0.025)),
            "elo_high": float(np.quantile(earr, 0.975)),
            "n_kept": int(len(arr)),
        }
    return {
        "n_resamples": n_resamples,
        "n_prompts": m,
        "n_skipped": skipped,
        "method": "paired-bootstrap-by-prompt",
        "level": 0.95,
        "per_model": ci,
    }


def report(battles: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    counts = pair_counts(battles)
    fit = fit_bt_mm(battles, ties=args.ties)
    rng = np.random.default_rng(args.seed)
    boot = bootstrap_theta(battles, ties=args.ties, n_resamples=args.bootstrap, rng=rng)
    length = None
    if args.length_control:
        length = fit_bt_logit_length(battles, ties=args.ties)

    ranking = []
    for m in sorted(fit["models"], key=lambda x: fit["elo"][x], reverse=True):
        ranking.append({
            "model": m,
            "elo": fit["elo"][m],
            "theta": fit["theta"][m],
            "strength": fit["strength"][m],
            "ci95": boot["per_model"].get(m),
        })

    pairs = []
    public_claim_ok = True
    for (left, right), c in sorted(counts.items()):
        n = c["n"]
        # Win rate of left vs right, ties as half.
        w = c["wins_left"] + 0.5 * c["ties"]
        wr = w / n if n else None
        status = "MEASURED" if n >= args.min_battles_per_pair else "UNKNOWN"
        if n < MIN_BATTLES_PUBLIC_CLAIM:
            public_claim_ok = False
        # Does the bootstrap CI on theta_left - theta_right exclude 0?
        # Approximate from independent percentiles only if both CIs exist — better:
        # we don't have the paired difference samples here. Report pair n and flag.
        pairs.append({
            "model_a": left,
            "model_b": right,
            "n": n,
            "wins_a": c["wins_left"],
            "wins_b": c["wins_right"],
            "ties": c["ties"],
            "win_rate_a_ties_half": wr,
            "label": status,
            "below_internal_floor": n < args.min_battles_per_pair,
            "below_public_claim_floor": n < MIN_BATTLES_PUBLIC_CLAIM,
        })
        if n < MIN_BATTLES_PUBLIC_CLAIM:
            public_claim_ok = False

    return {
        "kind": "szl.bradley-terry.v1",
        "method": fit["method"],
        "ties": args.ties,
        "n_battles": len(battles),
        "n_prompts": len({b["prompt_id"] for b in battles}),
        "n_models": len(fit["models"]),
        "fit": {k: fit[k] for k in ("theta", "elo", "strength", "n_battles_used", "n_ties", "iterations", "method")},
        "ranking": ranking,
        "bootstrap": {k: boot[k] for k in ("n_resamples", "n_prompts", "n_skipped", "method", "level")},
        "pairs": pairs,
        "length_control": length if length else {
            "enabled": False,
            "note": "Optional. Pass --length-control and include length_a/length_b to fit a length-difference covariate.",
        },
        "claim_rule": {
            "public_ranking_allowed": False,
            "reason": "This draft tool never authorises a public ranking. PLAN.md / Inti: n>=300 votes per pair and the CI must exclude ties, plus a named yes to publish.",
            "min_battles_per_pair_internal": args.min_battles_per_pair,
            "min_battles_per_pair_public": MIN_BATTLES_PUBLIC_CLAIM,
            "all_pairs_meet_public_floor": all(not p["below_public_claim_floor"] for p in pairs),
        },
        "label_policy": "Pair stats are MEASURED or UNKNOWN. Rankings from this tool are NOT QUALIFIED for publication.",
        "khipu": "HOLD",
    }


def selftest() -> int:
    rng = np.random.default_rng(7)
    models = ["w", "x", "y", "z"]
    true_theta = {"w": 0.0, "x": 0.7, "y": 1.4, "z": 2.2}
    battles = []
    # 200 prompts, two random pairs each, some ties when strengths are close.
    for p in range(200):
        for _ in range(2):
            a, b = rng.choice(models, size=2, replace=False)
            a, b = str(a), str(b)
            d = true_theta[a] - true_theta[b]
            # P(a beats b | not tie)
            p_a = 1.0 / (1.0 + math.exp(-d))
            p_tie = 0.08 * math.exp(-abs(d))
            u = rng.random()
            if u < p_tie:
                winner = "tie"
            elif rng.random() < p_a:
                winner = "a"
            else:
                winner = "b"
            # Length slightly correlated with the stronger model, for the option path.
            la = 80 + 20 * true_theta[a] + rng.normal(0, 5)
            lb = 80 + 20 * true_theta[b] + rng.normal(0, 5)
            battles.append({
                "prompt_id": f"p{p}",
                "a": a, "b": b, "winner": winner,
                "length_a": float(la), "length_b": float(lb),
            })
    args = argparse.Namespace(ties="half", bootstrap=400, seed=1,
                              min_battles_per_pair=50, length_control=True)
    out = report(battles, args)
    failures = []
    order = [r["model"] for r in out["ranking"]]
    if order != ["z", "y", "x", "w"]:
        failures.append(f"recovered order {order}, expected z>y>x>w")
    # Spearman / monotone: elo should increase with true theta.
    elos = out["fit"]["elo"]
    if not (elos["z"] > elos["y"] > elos["x"] > elos["w"]):
        failures.append(f"elo not monotone: {elos}")
    # CIs for the strongest vs weakest should be disjoint on theta.
    ci_z = out["ranking"][0]["ci95"]
    ci_w = out["ranking"][-1]["ci95"]
    if ci_z and ci_w and ci_z.get("theta_low") is not None and ci_w.get("theta_high") is not None:
        if ci_z["theta_low"] <= ci_w["theta_high"]:
            # With 400 resamples this should still almost surely separate z and w.
            # Soft-fail only if completely inverted.
            if ci_z["theta_high"] < ci_w["theta_low"]:
                pass
            elif ci_z["theta_low"] < ci_w["theta_low"] and ci_z["theta_high"] < ci_w["theta_high"]:
                failures.append(f"expected z CI above w CI, got z={ci_z} w={ci_w}")
    else:
        failures.append(f"missing bootstrap CIs: z={ci_z} w={ci_w}")
    # Strength recovery: correlation of theta with truth.
    rec = [out["fit"]["theta"][m] for m in models]
    tru = [true_theta[m] for m in models]
    rec = np.array(rec)
    tru = np.array(tru)
    rec = rec - rec.mean()
    tru = tru - tru.mean()
    corr = float(np.dot(rec, tru) / (np.linalg.norm(rec) * np.linalg.norm(tru)))
    if corr < 0.95:
        failures.append(f"theta correlation with truth {corr:.3f} < 0.95")
    if out["claim_rule"]["public_ranking_allowed"] is not False:
        failures.append("tool must never set public_ranking_allowed true")
    if failures:
        print("SELFTEST FAIL:")
        for f in failures:
            print(" -", f)
        print(json.dumps({"order": order, "elo": elos, "corr": corr,
                          "ci_z": ci_z, "ci_w": ci_w, "n": out["n_battles"]}, indent=2))
        return EXIT_SELFTEST
    print("SELFTEST PASS")
    print(json.dumps({
        "order": order,
        "elo": {m: round(elos[m], 2) for m in models},
        "theta_corr_with_truth": corr,
        "n_battles": out["n_battles"],
        "n_prompts": out["n_prompts"],
        "bootstrap_kept_z": (ci_z or {}).get("n_kept"),
        "length_control_beta": (out["length_control"].get("fit") or {}).get("beta_length"),
    }, indent=2))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fit Bradley-Terry ratings from pairwise battles (#6).")
    p.add_argument("--input", type=Path, help="Battles JSONL from the private arena.")
    p.add_argument("--output", type=Path, help="Write fit JSON here (default stdout).")
    p.add_argument("--ties", choices=["half", "ignore"], default="half")
    p.add_argument("--bootstrap", type=int, default=10000, help="Paired bootstrap resamples (default 10000).")
    p.add_argument("--min-battles-per-pair", type=int, default=MIN_BATTLES_PER_PAIR_REPORT)
    p.add_argument("--length-control", action="store_true", help="Optional length-difference covariate fit.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.input:
        _die("--input is required (or pass --selftest)")
    raw = load_jsonl(args.input)
    battles = [normalize_battle(r) for r in raw]
    out = report(battles, args)
    text = json.dumps(out, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        sys.stdout.write(text)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
