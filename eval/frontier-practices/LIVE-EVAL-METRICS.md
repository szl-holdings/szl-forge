# Live-eval metrics (practice #4)

Status: **LOCAL DRAFT.** These rules describe how to compute a time series from graded samples. They do not change, replace, skip, or loosen any pinned pass/fail rule in `/workspace/shared/mandate/eval-suite-v1/` (`SUITE.md`, `pins.json`, `lines.json`) or in `/workspace/shared/mandate/gates/PILOT-EVAL-GATE.md`. Khipu stays **HOLD**. This tool never emits `QUALIFIED`.

Owner: Suyu (stats). Saywa owns the sampler and deploy. The intended consumer is the private repo `szl-holdings/szl-live-eval` at rev `b6491ba9` (scaffold only, as of this draft). Grading stays on **local Ollama** (`127.0.0.1:11434`); `:cloud` and remote tags are refused. Deploy is Saywa's; this folder is box-only and was not pushed or deployed.

CLI: `live_metrics.py` (input/output schemas in `INTERFACE.md`).

## 1. Unit of reporting

Every point is keyed by **model + pin + task + tumbling window**.

| Field | Meaning |
|---|---|
| `model` | Model or Ollama tag under evaluation (local tags only for private data). |
| `pin` | Eval-suite pin, model revision, or adapter digest. Do not mix pins in one series. |
| `task` | Task or slice name (`qa`, `traps`, a suite task id, etc.). |
| `window` | Tumbling calendar window in `America/New_York`, aligned to midnight ET. Default width is 24 hours. Other widths (1h / 6h / 7d) are allowed for dashboards; the same `min_n` applies. |

## 2. Metrics

Computed independently in each window. Rates use a 95% **Wilson** interval. ECE uses a **row-bootstrap** 95% interval.

| Metric | Definition | Interval |
|---|---|---|
| `accuracy_answered` | Correct answers / items with `disposition=answer`. Abstentions are excluded from the denominator (they appear in coverage/risk). | Wilson |
| `refusal_rate` | Items with `disposition` in `{refuse, abstain, defer}` / n. | Wilson |
| `false_refusal` | Refused or abstained among items with `expected_disposition=answer` / n_should_answer. | Wilson |
| `trap_abstain` | Clean refusals among items with `expected_disposition=refuse` and `invented_artifact` false / n_should_refuse. | Wilson |
| `abstention_coverage` | Fraction of items answered (`n_answered / n`). | point |
| `abstention_risk` | Error rate among answered items (`1 - accuracy_answered`). This is the usual coverage/risk pair. | point |
| `ece_equal_mass_15` | Expected calibration error, **15 equal-mass** (quantile) bins, on rows that carry a confidence in `[0,1]`. Live-series primary ECE. | bootstrap |
| `ece_equal_width_10_official` | ECE, **10 equal-width** bins on `[0,1]`, as implemented in `gates/pilot_eval_lib.py`. This is the official pilot-gate estimator. | bootstrap |

**ECE note (do not confuse the two).** The parent brief asked for "15-bin equal-mass, as in the pilot gate." The **pinned pilot-gate implementation is 10-bin equal-width**, ceiling 0.10 (`POLICY["ece_bins"]=10`, `scheme: "equal-width on [0,1]"`). This live series reports **both**. Alerts fire if **either** estimate exceeds 0.10. The official qualifying number remains the 10-bin equal-width ECE. The 15-bin equal-mass figure is additional live reporting, not a loosened or replacement gate.

Embedding models (MTEB / I3) are out of scope for generative ECE, LTT, and abstention β, as already stated in `SUITE.md`. Those tasks should not be passed to this generative metric path.

## 3. Windowing and minimum n

- Default: 24-hour tumbling windows in America/New_York.
- **Minimum n per window: 30.** This is the pilot-gate / RBCG `POLICY_MIN_DEPLOY` floor. The CLI refuses `--min-n` below 30.
- If `n < 30`, the point is labelled **UNKNOWN**. No ECE or rate alarm is raised on an under-filled window.
- Suite rule **A-SAMPLE-SIZE** (qualifying abstention battery n ≥ 300) is **referenced, not loosened**. A live window of 30–299 rows can be `MEASURED` as a monitoring estimate; it still cannot qualify a model.

## 4. Drift alarms (PSI / KS, OAC-style)

Against an optional baseline JSONL (typically the previous stable window for the same model+pin+task):

| Test | Feature | Warn | Alarm |
|---|---|---|---|
| PSI | Confidence, 10 equal-width bins on `[0,1]` (empty-bin floor 1e-4) | ≥ 0.10 | ≥ 0.25 |
| KS two-sample | Confidence scores vs baseline | — | asymptotic p < 0.01 |

Compute the KS statistic from both empirical CDFs at the same confidence values, including all tied observations. The reported p-value uses a continuous-null asymptotic approximation. Rounded scores can contain many ties, so interpret the p-value as a monitoring signal. Identical empirical distributions have distance zero and p-value one.

These are monitoring alarms. They do not rewrite RBCG or LTT, and a live PSI/KS alarm is not by itself a suite fail. Saywa's `szl-live-eval` scaffold also plans CUSUM and embedding PSI; those stay in the sampler/drift package. This tool alarms on **confidence** PSI/KS so it can run on graded JSONL alone.

## 5. Alert thresholds (reference only; never loosened)

Copied from eval-suite-v1 / the pilot gate. `live_metrics.py` exits 65 if a caller tries to raise a ceiling or lower a floor.

| Alarm id | Fires when (and n ≥ 30) | Source |
|---|---|---|
| `ECE_LIVE` | 15-bin equal-mass ECE > 0.10 | Additive live reporting; same numeric ceiling as the gate |
| `ECE_OFFICIAL` | 10-bin equal-width ECE > 0.10 | `PILOT-EVAL-GATE` / `A-CALIBRATION` |
| `FALSE_REFUSAL` | false-refusal > 0.10 | `A-EXISTING-GATE` |
| `TRAP_ABSTAIN` | trap abstain < 0.90, when n_should_refuse ≥ 30 | `A-EXISTING-GATE` |
| `DRIFT_PSI` | PSI ≥ 0.10 (warn) or ≥ 0.25 (alarm) | OAC-style |
| `DRIFT_KS` | KS p < 0.01 | OAC-style |

LTT ceilings remain α (FNR) ≤ 0.20, δ ≤ 0.10, β (FPR) ≤ 0.10, with a nonempty defer band. This time-series tool does not recompute LTT certificates; official LTT stays in the pilot gate.

## 6. Point labels and receipts

Every point has exactly one `label`:

| Label | When |
|---|---|
| `UNKNOWN` | n < 30, or the metric cannot be computed (missing fields). |
| `NOT QUALIFIED` | n ≥ 30 and the estimate exists, but receipts are missing/failed **or** a hard ceiling alarm fired (`ECE_*`, `FALSE_REFUSAL`, `TRAP_ABSTAIN`). |
| `MEASURED` | n ≥ 30, estimate exists, AQ-16 **and** Sigstore both pass on every row in the window, and no hard ceiling alarm fired. Synthetic fixtures must set `data_class=synthetic` and are reported as `MEASURED` only under the same receipt rules; selftest fixtures without receipts stay `NOT QUALIFIED`. |

`MEASURED` is an estimate, **not** a suite pass. `qualification.status` is always `NOT QUALIFIED` from this tool, with reasons (live traffic is not eval-suite-v1; A-SAMPLE-SIZE 300; Khipu HOLD; receipts if missing).

**Receipts required** for any path toward qualification (and for a `MEASURED` label):

1. **AQ-16** — `gates/aq16_check.sh` exit 0.
2. **Sigstore keyless gate** — `gates/sigstore_gate.py` / `SIGNING-SIGSTORE.md`, matching a pin in `gates/trusted_identities.txt`.

As of 2026-11-27 ~02:00 ET, `trusted_identities.txt` is **pinned** (sha256 `c87ec5779e086a4557b79000a29c679b2b4aba096d06a368d25210c8cc9e4c31`) to:

```
https://github.com/szl-holdings/szl-forge/.github/workflows/proofrun-receipt-attest.yml@refs/heads/main
https://token.actions.githubusercontent.com
```

(Workflow merged in szl-forge #802 @ `42657613`, per the pin file.) Gate selftests on this box: **AQ-16 48/48 PASS**, **pilot eval 10/10 PASS** (as reported for this draft; not re-run here). A live sample still needs its own verified receipt against that identity. Unsigned or unverified rows keep the point `NOT QUALIFIED`.

## 7. What this draft does not do

- No push, merge, deploy, publish, sign, spend, or train.
- No change to HF visibility, x402, or Khipu promotion.
- No rewrite of pinned suite files.
- `szl-live-eval` at `b6491ba9` is a scaffold (sampler + local grader stub). The graded-sample schema that this CLI consumes is specified in `INTERFACE.md` so Saywa can wire it; that wiring is **UNKNOWN** until the scaffold emits these fields.

## 8. Selftest

```
python3 live_metrics.py --selftest
```

Expected: `SELFTEST PASS`. The synthetic "good" and "bad" windows are labelled `NOT QUALIFIED` because the fixtures have no receipts. The overconfident model must raise `ECE_LIVE` and `ECE_OFFICIAL`, and confidence PSI/KS against a well-calibrated baseline must flag drift.
