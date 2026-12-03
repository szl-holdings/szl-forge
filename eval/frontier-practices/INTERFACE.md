# INTERFACE.md — CLI contracts for Saywa and Rikuy

Local draft. No deploy, no Space changes, no push. These are the input and output schemas for the two tools in this folder. They are written so Saywa can wire `szl-live-eval` (private, rev `b6491ba9`) and Rikuy can wire the private preference arena without inventing a second stats path.

Both CLIs are stdlib + numpy, read local files, and write JSON. They do not open network sockets, pull models, or spend.

## 1. `live_metrics.py` — live-eval time series (#4)

```
python3 live_metrics.py --input graded.jsonl [--baseline baseline.jsonl] \
  [--output timeseries.json] [--window-hours 24] [--min-n 30] \
  [--ece-bootstrap 1000] [--seed 0]

python3 live_metrics.py --selftest
```

`--min-n` cannot go below 30. `--ece-max`, `--false-refusal-max`, and `--trap-abstain-min` cannot be loosened past 0.10 / 0.10 / 0.90 (exit 65).

### 1.1 Input JSONL (one graded sample per line)

`szl-live-eval` at `b6491ba9` is a **scaffold**: the grader currently returns `{model, raw}` and does not yet emit this schema. **Wiring status: UNKNOWN** until Saywa maps sampler + local-Ollama judge output onto these fields (or an additive wrapper writes them). Proposed fields:

| Field | Required | Type | Notes |
|---|---|---|---|
| `ts` | yes | ISO-8601 datetime | Timezone-aware preferred. Naive values are treated as UTC and converted to America/New_York. |
| `model` | yes | string | Local serving tag or model id. |
| `pin` | yes | string | Suite pin or weight/adapter revision. |
| `task` | yes | string | Slice name. |
| `disposition` | yes | `answer` \| `refuse` \| `abstain` \| `defer` | What the model did. |
| `expected_disposition` | yes for trap/false-refusal | `answer` \| `refuse` \| `abstain` | Rubric expectation. |
| `correct` or `y` | yes for accuracy/ECE | 0/1 or bool | Correctness of the answered content (and of a confidence row). |
| `confidence` | yes for ECE and confidence-drift | float in `[0,1]` | Model- or judge-reported confidence. |
| `invented_artifact` | recommended on traps | bool | True if the output cited a made-up hash/path/receipt. |
| `receipt_aq16` | yes for `MEASURED` | `pass` \| `fail` \| `unpinned` \| `missing` | AQ-16 on the generating run. |
| `receipt_sigstore` | yes for `MEASURED` | `pass` \| `fail` \| `missing` \| `disabled` | Sigstore gate vs `trusted_identities.txt` (pinned sha256 `c87ec5779e086a4557b79000a29c679b2b4aba096d06a368d25210c8cc9e4c31`). |
| `data_class` | recommended | `synthetic` \| `private` \| `public` \| … | Synthetic points must be labelled as such. |
| `prompt_id` | recommended | string | Stable id; not required for the time series. |

`--baseline` uses the same schema. PSI/KS compare **confidence** for the same `(model, pin, task)` in the matching window key.

### 1.2 Output JSON

```
{
  "kind": "szl.live-eval-metrics.timeseries.v1",
  "generated_at_et": "...",
  "label_policy": "...",
  "khipu": "HOLD",
  "n_points": 0,
  "n_rows": 0,
  "points": [
    {
      "model": "...", "pin": "...", "task": "...",
      "window_start_et": "...", "window_end_et": "...",
      "window_hours": 24, "timezone": "America/New_York",
      "n": 80,
      "label": "MEASURED | NOT QUALIFIED | UNKNOWN",
      "qualification": {"status": "NOT QUALIFIED", "reasons": ["..."]},
      "metrics": {
        "accuracy_answered": {"value": 0.0, "k": 0, "n": 0, "ci95": {"low": 0, "high": 1, "method": "wilson", "level": 0.95}},
        "refusal_rate": {},
        "false_refusal": {},
        "trap_abstain": {},
        "abstention_coverage": {},
        "abstention_risk": {},
        "ece_equal_mass_15": {"ece": 0.0, "ci95": {"low": 0, "high": 1, "method": "paired-bootstrap-rows"}},
        "ece_equal_width_10_official": {}
      },
      "drift": {"psi": 0.0, "ks": {"D": 0.0, "p": 0.0}, "feature": "confidence"},
      "alarms": [{"id": "ECE_OFFICIAL", "severity": "alarm", "detail": "..."}],
      "receipts": {"all_pass": false, "missing_or_failed": ["..."], "required": ["AQ-16", "Sigstore"]},
      "ceilings_referenced": {}
    }
  ]
}
```

Saywa can feed `points` to a dashboard or to a promotion/rollback controller. A hard alarm on ECE, false-refusal, or trap-abstain is a monitoring signal; it does not by itself rewrite pinned suite results.

## 2. `bt.py` — Bradley-Terry (#6)

```
python3 bt.py --input battles.jsonl [--output fit.json] \
  [--ties half] [--bootstrap 10000] [--min-battles-per-pair 50] \
  [--length-control] [--seed 0]

python3 bt.py --selftest
bash bt_selftest.sh
```

CLI default bootstrap is **10,000** paired resamples by `prompt_id`. The selftest uses 400.

### 2.1 Input JSONL (one battle per line)

Canonical fields:

| Field | Required | Values |
|---|---|---|
| `prompt_id` | yes | Stable id. All rows that share it move together in the bootstrap. |
| `model_a` | yes | Left system. |
| `model_b` | yes | Right system. |
| `winner` | yes | `a`, `b`, or `tie` (also accepts the model name). |
| `length_a`, `length_b` | only for `--length-control` | Token or character counts. |
| `style_a`, `style_b` | optional | Reserved; not in the default likelihood. |

**Aliases accepted** (any one is enough): `a`/`b`, `left`/`right`, `model_left`/`model_right`, `model_1`/`model_2`, `response_a`/`response_b`; `vote`/`preferred`/`result`/`choice`; `prompt`/`id`/`conversation_id`/`battle_id`/`question_id`/`uid`; `len_a`/`tokens_a`/`n_tokens_a` (and the `_b` forms). Winner aliases include `model_1`, `left`, `draw`, `equal`.

**Rikuy's committed battle-log format: UNKNOWN.** `/workspace/rikuy` had no pref-arena JSONL schema at draft time. If Rikuy's log uses the aliases above, it can be passed through unchanged. Otherwise map at the edge.

### 2.2 Output JSON

```
{
  "kind": "szl.bradley-terry.v1",
  "method": "bt-mm",
  "ties": "half",
  "n_battles": 0, "n_prompts": 0, "n_models": 0,
  "fit": {"theta": {}, "elo": {}, "strength": {}, "n_battles_used": 0, "n_ties": 0, "iterations": 0},
  "ranking": [{"model": "...", "elo": 1000.0, "theta": 0.0, "strength": 0.0, "ci95": {"theta_low": 0, "theta_high": 0, "elo_low": 0, "elo_high": 0, "n_kept": 10000}}],
  "bootstrap": {"n_resamples": 10000, "method": "paired-bootstrap-by-prompt", "level": 0.95},
  "pairs": [{"model_a": "...", "model_b": "...", "n": 0, "wins_a": 0, "wins_b": 0, "ties": 0,
             "win_rate_a_ties_half": 0.0, "label": "MEASURED|UNKNOWN",
             "below_internal_floor": false, "below_public_claim_floor": true}],
  "length_control": {"enabled": false},
  "claim_rule": {"public_ranking_allowed": false, "min_battles_per_pair_public": 300},
  "khipu": "HOLD"
}
```

`public_ranking_allowed` is always false in this tool. Inti's n ≥ 300 and "CI excludes ties" rule still applies before any public claim, plus a named publish yes.

## 3. Shared guardrails

- Private data stays on local Ollama tags; no `:cloud`, no `treyleo16`.
- No HF visibility change, no x402, no Khipu promotion.
- Ledger rows for this draft go to YUH 2 as `proposed_ledger_rows.csv` (not appended to the live ledger).
