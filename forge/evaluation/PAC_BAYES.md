# Offline PAC-Bayes receipts

Use a fixed binary evaluation metric, a finite prior over complete hypotheses,
and a common IID evaluation sample. A hypothesis here is a weight artifact
under one fixed inference procedure and task. Freeze the prompt, decoding,
scorer and loss before drawing that sample. If a weight digest cannot uniquely
identify the hypothesis under these conditions, do not use this calculator.

## Inputs and use

From a checkout with the repository's test dependencies installed, run

```sh
python -m forge.evaluation.pac_bayes plan.json sample.json posterior.json \
  path/to/eval_receipt.signed.json
```

Supply one signed evaluation per positive posterior mass as additional
positional arguments. Standard output is one JSON receipt. Input errors give
a nonzero exit without a bound.

1. Register the exact bytes of a plan before drawing the sample. The example
   below uses **illustrative** weight digests. Use independently registered
   weights and an externally recorded time. The prior must be independent of
   the evaluation sample, even when training used a separate dataset.
2. Preserve a sampling record with the exact plan file SHA-256, the signed
   dataset file SHA-256 and an explicit sampling declaration. Retain the
   independent evidence for the draw and prior alongside it.
3. Choose posterior masses, which can depend on the sample. Both maps use
   positive integers as relative weights. Omit hypotheses with zero mass.
   A point posterior costs −log P(h). Output probabilities and response
   divergences are not hypothesis weights.

**Plan example**

```json
{
  "schema": "szl.pac-bayes-plan/v1",
  "metric": "abstain",
  "prior": {
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": 1,
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb": 1
  },
  "fixed_at": "2026-01-01T00:00:00Z",
  "delta": 0.05,
  "lambda": 2
}
```

**Sampling record template** (replace both placeholders with lowercase hex digests)

```json
{
  "schema": "szl.pac-bayes-sample/v1",
  "plan_sha256": "<digest of exact plan bytes>",
  "dataset_sha256": "<digest of the selected evaluation split>",
  "drawn_at": "2026-01-02T00:00:00Z",
  "iid": true,
  "independent_prior": true
}
```

**Posterior example**

```json
{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": 1}
```

| Metric | Signed evaluation | Split | Success field |
|---|---|---|---|
| abstain | Khipu | adversarial.jsonl | abstainCorrect |
| grounding | Khipu | eval.jsonl | groundingCorrect |
| refusal | ReceiptAgent | adversarial.jsonl | adversarialRefused |
| draft | ReceiptAgent | eval.jsonl | evalContractValid |

Each failure costs one. No overlapping metrics or splits are pooled. Each
input signature is verified against the matching repository owner key.
The code checks digest agreement, chronology and sample size. The sample
record itself is caller-declared. Neither signatures nor timestamps prove
random sampling, independence, registration, or faithful model execution.
The repository's existing curated probes alone do not establish those
assumptions. Never backfill a prior for them. A result is conditional,
unsigned and on HOLD. It grants no release authority.

## Interpretation

For an example, draw a hypothesis according to Q. Empirical Gibbs risk r
is the Q-weighted mean error fraction on the shared n examples. Complexity
D is the sum of Q(h) log(Q(h)/P(h)) in nats. Bounds are clipped at one.
A value of one is vacuous.

- [Maurer, Theorem 5](https://arxiv.org/abs/cs/0411099), relaxed via Pinsker,
  gives r + sqrt((D + log(2 sqrt(n)/delta))/(2n)). For n below eight the
  code verifies the finite Bernoulli moment inequality by exact enumeration.
- [Catoni's linear corollary, McAllester Theorem 2](https://arxiv.org/abs/1307.2118)
  gives (r + lambda (D + log(1/delta))/n)/(1 − 1/(2 lambda)).
  Lambda must exceed one half and be fixed before sampling.

Delta applies **separately** to each result. To report the smaller bound
with total failure budget d, preregister delta = d/2. More comparisons,
multiple settings or repeated looks require their own error allocation.

Run `python -m pytest -q tests/test_pac_bayes.py` for the synthetic 100-row
worked example, refusal cases, signature checks and a 1,000-seed violation
check. No model inference or external service is involved.
