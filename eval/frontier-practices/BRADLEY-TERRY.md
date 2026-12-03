# Bradley-Terry arena stats (practice #6)

Status: **LOCAL DRAFT.** Fits pairwise battle ratings for the private preference arena. It does not publish a leaderboard, does not change eval-suite-v1 pass/fail pins, and does not promote Khipu (**HOLD**). Public ranking still requires Inti's rule: **n ≥ 300 votes per pair**, a confidence interval that excludes a tie, and Stephen's named yes to publish.

Owner: Suyu (stats). Rikuy owns the arena / rater guide. Saywa deploys the private Space `szl-pref-arena-private` (deploy is not done from this folder).

CLI: `bt.py` and `bt_selftest.sh`. Schemas: `INTERFACE.md`.

## 1. Model

Standard Bradley-Terry. For models i and j,

P(i beats j) = e^{θ_i} / (e^{θ_i} + e^{θ_j}).

**MLE** is computed with **Hunter's MM algorithm** (default). A logistic BT with a length-difference covariate is available as `--length-control` (see §5) and is off by default.

Skills θ are centred at mean 0. **Elo** is reported as

Elo_i = 1000 + (400 / ln 10) · θ_i

so a 400-point Elo gap is a 10:1 odds ratio, as usual.

## 2. Ties

| `--ties` | Treatment |
|---|---|
| `half` (default) | A tie counts as half a win for each side (Chatbot Arena style). Both models are incremented in the comparison counts. |
| `ignore` | Ties are dropped from the likelihood. |

The public-claim rule still requires that the reported interval **exclude a tie** (θ_i − θ_j CI excludes 0) and n ≥ 300 per pair. This tool never sets `public_ranking_allowed` to true.

## 3. Bootstrap CIs

**Paired bootstrap by prompt**, default **10,000** resamples: every battle that shares a `prompt_id` is drawn together. The 2.5 and 97.5 percentiles of θ and Elo are reported per model.

The in-process selftest uses **400** resamples so it finishes in seconds while still checking ranking recovery. Production fits should keep `--bootstrap 10000` (the CLI default).

## 4. Minimum battles

| Floor | Value | Role |
|---|---|---|
| Internal pair report | 50 | Below this, the pair is labelled `UNKNOWN` rather than `MEASURED`. |
| Public claim | 300 | PLAN.md / Inti. Referenced, not loosened. No pair under 300 can support a public ranking. |

A model can appear in the MM fit with fewer than 50 battles against a particular opponent; the pair table still flags the shortfall.

## 5. Style / length control (optional)

`--length-control` fits a logistic BT

P(i beats j) = sigmoid(θ_i − θ_j + β · (len_i − len_j) / s)

when `length_a` and `length_b` (or aliases) are present. If IRLS does not converge, the option is reported as not fitted and the **default MM ranking is left unchanged**. Style covariates (`style_a` / `style_b`) are accepted on the log and reserved for a later fit; they are not in the default likelihood.

## 6. Battle-log format

See `INTERFACE.md`. This CLI accepts `model_a` / `model_b` / `winner` / `prompt_id`, plus common aliases (`model_1`/`model_2`, `left`/`right`, `vote`, `conversation_id`, …).

**Rikuy's arena battle-log schema:** **UNKNOWN** on this box. A search of `/workspace/rikuy` on 2026-11-27 found no committed pref-arena battle JSONL or schema (Rikuy's recent tree has Nemotron baselines and scorecards, not an arena log format). Aliases are in place so a later Rikuy log can be wired without a rename if it uses those fields. If Rikuy's format differs, map it at the edge or extend `normalize_battle`; do not invent a "Rikuy official" schema here.

## 7. Labels and claims

- Pair stats: `MEASURED` or `UNKNOWN`.
- Rankings from this tool are **NOT QUALIFIED** for publication.
- `claim_rule.public_ranking_allowed` is always false here.
- Khipu stays HOLD.

## 8. Selftest

```
bash bt_selftest.sh
# or: python3 bt.py --selftest
```

Synthetic battles are drawn from known strengths θ ∈ {0.0, 0.7, 1.4, 2.2} for models w < x < y < z, 200 prompts × 2 battles, with a small tie probability. The test **passes only if**:

- recovered order is z > y > x > w,
- Elo is monotone in that order,
- Pearson correlation of centred θ with the truth is ≥ 0.95,
- the tool still refuses to authorise a public ranking.

A recorded passing run on this box recovered order z>y>x>w with θ correlation **0.983** (400 battles, 400 bootstrap replicates kept).
